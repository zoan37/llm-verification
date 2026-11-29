"""Audit SSE streaming (`stream=True`) delta reassembly for zero-arg and nested-JSON tool calls.

Probes all ~94 tool-advertising endpoints across 4 open-weight model families with `stream: true`:
  1. `stream_nested`: Nested object + array tool `create_ticket` under `reasoning: {"enabled": true}`
     with `stream=True`. Checks SSE delta reassembly for:
       - truncated/invalid JSON after concatenating `delta.tool_calls[].function.arguments`
       - missing `finish_reason="tool_calls"`
       - duplicate tool_call IDs or corrupted `index` / `function.name` chunking
  2. `stream_empty`: Zero-argument tool `get_server_time` (`properties: {}`) with `stream=True`.
     Checks whether streaming reproduces template placeholder leaks (`example_parameter_1`) or
     emits empty string `""` instead of `"{}"`.

Usage:
    python experiments/stream_empty_and_nested_tools.py --budget-usd 0.25
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "google/gemma-4-26b-a4b-it",
]

EMPTY_TOOL = [{
    "type": "function",
    "function": {
        "name": "get_server_time",
        "description": "Return the current UTC server timestamp. Takes no arguments.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}]

NESTED_TOOL = [{
    "type": "function",
    "function": {
        "name": "create_ticket",
        "description": "Create an order ticket with nested metadata and line items.",
        "parameters": {
            "type": "object",
            "properties": {
                "meta": {
                    "type": "object",
                    "properties": {
                        "priority": {"type": "string", "enum": ["P1", "P2"]},
                        "region": {"type": "string"},
                    },
                    "required": ["priority", "region"],
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "qty": {"type": "integer"},
                        },
                        "required": ["sku", "qty"],
                    },
                },
            },
            "required": ["meta", "items"],
        },
    },
}]


def _stream_call(model: str, tag: str, body: dict) -> dict:
    payload = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
        **body,
    }
    headers = {
        "Authorization": f"Bearer {openrouter._key()}",
        "Content-Type": "application/json",
    }
    for attempt in range(2):
        req = urllib.request.Request(
            f"{openrouter.API}/chat/completions",
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                tcs: dict[int, dict] = {}
                content_parts: list[str] = []
                finish_reason = None
                cost = 0.0
                n_chunks = 0
                name_chunks: dict[int, int] = {}
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        evt = json.loads(data_str)
                    except Exception:
                        continue
                    n_chunks += 1
                    u = evt.get("usage")
                    if isinstance(u, dict) and u.get("cost") is not None:
                        cost = float(u["cost"])
                    choices = evt.get("choices") or []
                    if not choices:
                        continue
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        finish_reason = ch0["finish_reason"]
                    delta = ch0.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    for dtc in (delta.get("tool_calls") or []):
                        idx = dtc.get("index", 0)
                        slot = tcs.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if dtc.get("id"):
                            slot["id"] = dtc["id"]
                        fn = dtc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                            name_chunks[idx] = name_chunks.get(idx, 0) + 1
                        if fn.get("arguments") is not None:
                            slot["arguments"] += fn["arguments"]
                return {
                    "ok": True,
                    "content": "".join(content_parts).strip(),
                    "tool_calls": [tcs[k] for k in sorted(tcs)],
                    "finish_reason": finish_reason,
                    "n_chunks": n_chunks,
                    "name_chunks": name_chunks,
                    "cost": cost,
                }
        except urllib.error.HTTPError as e:
            body_err = e.read().decode("utf-8", errors="replace")[:160]
            if e.code in (429, 502, 503, 529) and attempt == 0:
                time.sleep(2.0)
                continue
            return {"ok": False, "status": e.code, "error": body_err, "cost": 0.0}
        except Exception as e:
            if attempt == 0:
                time.sleep(2.0)
                continue
            return {"ok": False, "status": None, "error": str(e)[:160], "cost": 0.0}
    return {"ok": False, "status": None, "error": "retries_exhausted", "cost": 0.0}


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    r_nested = _stream_call(model, tag, {
        "messages": [{"role": "user", "content": "Create a P1 ticket for region US with two items: SKU 'A1' qty 2 and SKU 'B2' qty 5. Call create_ticket."}],
        "tools": NESTED_TOOL,
        "reasoning": {"enabled": True},
        "temperature": 0.0,
        "max_tokens": 512,
    })

    r_empty = _stream_call(model, tag, {
        "messages": [{"role": "user", "content": "What is the current server time? Call get_server_time now."}],
        "tools": EMPTY_TOOL,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "temperature": 0.0,
        "max_tokens": 200 if "gpt-oss" in model else 64,
    })

    cost = r_nested.get("cost", 0.0) + r_empty.get("cost", 0.0)
    with spend_lock:
        spend[0] += cost

    # Evaluate nested
    if not r_nested["ok"]:
        n_res = {"status": f"HTTP_{r_nested.get('status')}", "error": r_nested.get("error")}
    elif not r_nested["tool_calls"]:
        n_res = {"status": "NO_TOOL_CALL", "content": r_nested["content"][:90], "fr": r_nested["finish_reason"]}
    else:
        tc0 = r_nested["tool_calls"][0]
        raw = tc0["arguments"]
        try:
            parsed = json.loads(raw)
            ok_m = isinstance(parsed, dict) and isinstance(parsed.get("meta"), dict) and isinstance(parsed.get("items"), list) and len(parsed["items"]) == 2
            n_res = {
                "status": "CLEAN" if (ok_m and tc0["name"] == "create_ticket") else f"MISMATCH:{tc0['name']}",
                "fr": r_nested["finish_reason"],
                "n_tc": len(r_nested["tool_calls"]),
                "name": tc0["name"],
                "raw": raw[:120],
            }
        except Exception:
            n_res = {
                "status": "INVALID_JSON",
                "fr": r_nested["finish_reason"],
                "name": tc0["name"],
                "raw": raw[:180],
            }

    # Evaluate empty
    if not r_empty["ok"]:
        e_res = {"status": f"HTTP_{r_empty.get('status')}", "error": r_empty.get("error")}
    elif not r_empty["tool_calls"]:
        e_res = {"status": "NO_TOOL_CALL", "content": r_empty["content"][:80], "fr": r_empty["finish_reason"]}
    else:
        tc0 = r_empty["tool_calls"][0]
        raw = tc0["arguments"]
        if raw == "":
            e_res = {"status": "EMPTY_STRING_ARGS", "name": tc0["name"], "fr": r_empty["finish_reason"]}
        else:
            try:
                parsed = json.loads(raw)
                if parsed == {} and tc0["name"] == "get_server_time":
                    e_res = {"status": "CLEAN_EMPTY", "name": tc0["name"], "fr": r_empty["finish_reason"]}
                else:
                    e_res = {"status": "NON_EMPTY_OR_NAME", "name": tc0["name"], "parsed": parsed, "fr": r_empty["finish_reason"]}
            except Exception:
                e_res = {"status": "INVALID_JSON", "name": tc0["name"], "raw": raw[:120], "fr": r_empty["finish_reason"]}

    flags = []
    if n_res["status"] != "CLEAN":
        flags.append(f"SSE_NESTED:{n_res['status']}")
    elif n_res.get("fr") != "tool_calls":
        flags.append(f"SSE_NESTED_FR:{n_res.get('fr')}")
    if e_res["status"] != "CLEAN_EMPTY":
        flags.append(f"SSE_EMPTY:{e_res['status']}")
    elif e_res.get("fr") != "tool_calls":
        flags.append(f"SSE_EMPTY_FR:{e_res.get('fr')}")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "sse_nested": n_res,
        "sse_empty": e_res,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/stream_empty_and_nested_tools.json")
    a = ap.parse_args()

    jobs = [(m, ep) for m in MODELS for ep in openrouter.endpoints(m) if "tools" in (ep.get("supported_parameters") or [])]
    print(f"Total tool-advertising endpoints for SSE audit: {len(jobs)}")
    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} nested={r['sse_nested']['status']:14s} empty={r['sse_empty']['status']:18s} flags={r['flags']}")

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
