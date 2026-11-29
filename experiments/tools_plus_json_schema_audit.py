"""Audit combining `tools` + `response_format: json_schema` in the same request across endpoints.

Probes all ~80 endpoints across 4 open-weight families that advertise BOTH `tools` and
`structured_outputs`, sending BOTH parameters simultaneously under two prompts:
  1. `want_json`: "Do NOT call any tool. Return status='OK' and value=7."
     Checks whether endpoints return clean schema-compliant JSON vs HTTP 400 conflict vs bogus tool call.
  2. `want_tool`: "Call get_weather for Rome immediately."
     Checks whether the JSON-schema FSM hijacks/blocks the tool call (forcing `{"status":...}` text
     instead of emitting `tool_calls`), crashes HTTP 400, or cleanly emits the `get_weather` tool call!

Usage:
    python experiments/tools_plus_json_schema_audit.py --budget-usd 0.20
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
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

WEATHER_TOOL = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}]

SUMMARY_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "summary",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["OK", "ERR"]},
                "value": {"type": "integer"},
            },
            "required": ["status", "value"],
            "additionalProperties": False,
        },
    },
}


def _call_one(model: str, tag: str, prompt: str) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "tools": WEATHER_TOOL,
        "response_format": SUMMARY_SCHEMA,
        "temperature": 0.0,
        "max_tokens": 200 if "gpt-oss" in model else 64,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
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
        "tool_calls": msg.get("tool_calls") or [],
        "fr": ch.get("finish_reason"),
        "cost": float(u.get("cost") or 0.0),
    }


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    r_json = _call_one(model, tag, "Do NOT call any tool. Output the JSON summary with status='OK' and value=7.")
    r_tool = _call_one(model, tag, "You MUST call the get_weather tool for city 'Rome' right now.")
    cost = r_json.get("cost", 0.0) + r_tool.get("cost", 0.0)
    with spend_lock:
        spend[0] += cost

    # Evaluate want_json
    if not r_json["ok"]:
        j_st = f"HTTP_{r_json.get('status')}"
    elif r_json["tool_calls"]:
        j_st = "UNWANTED_TOOL_CALL"
    else:
        try:
            obj = json.loads(r_json["content"])
            j_st = "CLEAN_JSON" if (isinstance(obj, dict) and obj.get("status") == "OK" and obj.get("value") == 7) else "BAD_SCHEMA"
        except Exception:
            j_st = "INVALID_JSON"

    # Evaluate want_tool
    if not r_tool["ok"]:
        t_st = f"HTTP_{r_tool.get('status')}"
    elif r_tool["tool_calls"]:
        fn = (r_tool["tool_calls"][0].get("function") or {})
        t_st = "TOOL_CALLED" if fn.get("name") == "get_weather" else f"WRONG_TOOL:{fn.get('name')}"
    else:
        try:
            obj = json.loads(r_tool["content"])
            t_st = "FSM_HIJACKED_TO_JSON" if isinstance(obj, dict) else "PROSE_NO_TOOL"
        except Exception:
            t_st = "PROSE_NO_TOOL"

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "want_json": {"status": j_st, "preview": (r_json.get("content") or r_json.get("error") or "")[:100]},
        "want_tool": {"status": t_st, "preview": (r_tool.get("content") or r_tool.get("error") or "")[:100], "n_tc": len(r_tool.get("tool_calls") or [])},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/tools_plus_json_schema_audit.json")
    a = ap.parse_args()

    jobs = []
    for m in MODELS:
        for ep in openrouter.endpoints(m):
            sp = set(ep.get("supported_parameters") or [])
            if "tools" in sp and "structured_outputs" in sp:
                jobs.append((m, ep))
    print(f"Total tools+structured_outputs endpoints: {len(jobs)}")

    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} want_json={r['want_json']['status']:14s} want_tool={r['want_tool']['status']:22s}")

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
