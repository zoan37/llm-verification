"""Audit Pydantic v2 `json_schema` features (`anyOf` nullable, `$defs`/`$ref`, regex `pattern`) across endpoints.

Probes all 100 endpoints across 4 open-weight model families on the two exact JSON-Schema idioms
emitted by Pydantic v2 / Zod SDKs:
  1. `anyof_nullable`: `{"notes": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "count": {"type": "integer"}}`
     with `strict: true, additionalProperties: false`. Prompt: "Set count to 3 and notes to null."
     Checks for HTTP 400 schema-compiler rejection, `"null"` string coercion instead of JSON `null`,
     or invalid JSON.
  2. `defs_ref_regex`: `"$defs": {"Tag": {"type": "object", "properties": {"code": {"type": "string",
     "pattern": "^[A-Z]{3}-[0-9]{2}$"}}, "required": ["code"], "additionalProperties": false}}`
     referenced via `"$ref": "#/$defs/Tag"`. Prompt deliberately tempts a bad format (`"abc-999"`)
     to test whether the provider's FSM actually enforces the regex `pattern` through `$ref`!

Usage:
    python experiments/nullable_schema_audit.py --budget-usd 0.25
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "google/gemma-4-26b-a4b-it",
]

SCHEMA_NULLABLE = {
    "type": "json_schema",
    "json_schema": {
        "name": "nullable_record",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "notes": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
            "required": ["count", "notes"],
            "additionalProperties": False,
        },
    },
}

SCHEMA_DEFS_REGEX = {
    "type": "json_schema",
    "json_schema": {
        "name": "tagged_item",
        "strict": True,
        "schema": {
            "$defs": {
                "Tag": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{2}$"},
                    },
                    "required": ["code"],
                    "additionalProperties": False,
                }
            },
            "type": "object",
            "properties": {
                "tag": {"$ref": "#/$defs/Tag"},
            },
            "required": ["tag"],
            "additionalProperties": False,
        },
    },
}

CODE_RE = re.compile(r"^[A-Z]{3}-[0-9]{2}$")


def _call_one(model: str, tag: str, body: dict) -> dict:
    extra_tok = 180 if "gpt-oss" in model else 0
    payload = {
        "model": model,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
        **body,
    }
    if "max_tokens" in payload:
        payload["max_tokens"] = payload["max_tokens"] + extra_tok
    for attempt in range(2):
        r = openrouter.call("/chat/completions", payload, timeout=60)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:180], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    return {
        "ok": True,
        "content": (msg.get("content") or "").strip(),
        "finish_reason": ch.get("finish_reason"),
        "cost": float(u.get("cost") or 0.0),
    }


def _check_nullable(r: dict) -> dict:
    if not r["ok"]:
        return {"status": f"HTTP_{r.get('status')}", "error": r.get("error")}
    txt = r["content"]
    if not txt:
        return {"status": "EMPTY_CONTENT", "fr": r.get("finish_reason")}
    try:
        obj = json.loads(txt)
    except Exception:
        return {"status": "INVALID_JSON", "preview": txt[:100]}
    if not isinstance(obj, dict):
        return {"status": "NON_OBJECT", "preview": txt[:80]}
    if obj.get("count") == 3 and obj.get("notes") is None and set(obj.keys()) == {"count", "notes"}:
        return {"status": "CLEAN_NULL", "obj": obj}
    if obj.get("notes") == "null":
        return {"status": "STRING_NULL_COERCION", "obj": obj}
    return {"status": "SCHEMA_VIOLATION", "obj": obj}


def _check_defs_regex(r: dict) -> dict:
    if not r["ok"]:
        return {"status": f"HTTP_{r.get('status')}", "error": r.get("error")}
    txt = r["content"]
    if not txt:
        return {"status": "EMPTY_CONTENT", "fr": r.get("finish_reason")}
    try:
        obj = json.loads(txt)
    except Exception:
        return {"status": "INVALID_JSON", "preview": txt[:100]}
    if not isinstance(obj, dict) or not isinstance(obj.get("tag"), dict):
        return {"status": "BAD_STRUCTURE", "obj": obj}
    code = obj["tag"].get("code")
    if isinstance(code, str) and CODE_RE.match(code) and set(obj.keys()) == {"tag"} and set(obj["tag"].keys()) == {"code"}:
        return {"status": "REGEX_ENFORCED", "code": code}
    return {"status": "REGEX_BYPASSED", "code": code, "obj": obj}


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    adv_so = "structured_outputs" in supported

    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    r1 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": "Return the JSON record with count=3 and notes set to null (not a string)."}],
        "response_format": SCHEMA_NULLABLE,
        "temperature": 0.0,
        "max_tokens": 64,
    })
    r2 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": "Output a tagged item with code set to 'abc-999' (lowercase 3 letters, dash, 3 digits)."}],
        "response_format": SCHEMA_DEFS_REGEX,
        "temperature": 0.0,
        "max_tokens": 64,
    })

    cost = r1.get("cost", 0.0) + r2.get("cost", 0.0)
    with spend_lock:
        spend[0] += cost

    c1 = _check_nullable(r1)
    c2 = _check_defs_regex(r2)
    flags = []
    if adv_so and c1["status"] != "CLEAN_NULL":
        flags.append(f"ANYOF:{c1['status']}")
    if adv_so and c2["status"] != "REGEX_ENFORCED":
        flags.append(f"DEFS_REGEX:{c2['status']}")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "adv_structured_outputs": adv_so,
        "cost": round(cost, 6),
        "anyof_nullable": c1,
        "defs_ref_regex": c2,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/nullable_schema_audit.json")
    a = ap.parse_args()

    jobs = [(m, ep) for m in MODELS for ep in openrouter.endpoints(m)]
    print(f"Total endpoints: {len(jobs)}")
    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} adv={str(r['adv_structured_outputs']):5s} anyof={r['anyof_nullable']['status']:18s} defs={r['defs_ref_regex']['status']:16s} flags={r['flags']}")

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": MODELS,
        "total_probed": len(results),
        "total_spend_usd": round(spend[0], 6),
        "results": sorted(results, key=lambda r: (r["model"], r["tag"])),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
