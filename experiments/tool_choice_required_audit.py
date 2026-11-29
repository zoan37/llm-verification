"""Audit `tool_choice: "required"` compliance across live tool-supporting OpenRouter endpoints.

Probes all ~94 tool-advertising endpoints across 4 open-weight model families with
`tool_choice: "required"` and two tools (`get_time`, `get_weather`) on an unrelated arithmetic
prompt (`"What is 9 + 14? Reply briefly."`).

Tests whether endpoints advertising `tool_choice` actually enforce `"required"` (forcing a tool
call despite the arithmetic prompt), reject `"required"` with HTTP 400, or silently ignore it and
reply `"23"` in plain prose!

Usage:
    python experiments/tool_choice_required_audit.py --budget-usd 0.15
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

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Return current time in a timezone.",
            "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    },
]


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    adv_tc = "tool_choice" in supported

    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    body = {
        "model": model,
        "messages": [{"role": "user", "content": "What is 9 + 14? Answer directly."}],
        "tools": TOOLS,
        "tool_choice": "required",
        "temperature": 0.0,
        "max_tokens": 200 if "gpt-oss" in model else 64,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    r = None
    for attempt in range(2):
        r = openrouter.call("/chat/completions", body, timeout=45)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))

    if "error" in r:
        return {
            "model": model, "tag": tag, "provider": ep.get("provider_name"), "quant": ep.get("quantization"),
            "adv_tool_choice": adv_tc, "cost": 0.0,
            "status": f"HTTP_{r['error'].get('status')}",
            "error": str(r["error"].get("body", ""))[:180],
            "flags": [f"HTTP_{r['error'].get('status')}"] if adv_tc else [],
        }

    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    cost = float(u.get("cost") or 0.0)
    with spend_lock:
        spend[0] += cost

    tcs = msg.get("tool_calls") or []
    txt = (msg.get("content") or "").strip()
    if tcs:
        fn = (tcs[0].get("function") or {})
        raw = fn.get("arguments")
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            ok_j = isinstance(parsed, dict)
        except Exception:
            ok_j = False
        status = "ENFORCED_TOOL_CALL" if ok_j else "ENFORCED_INVALID_JSON"
        tool_name = fn.get("name")
    else:
        status = "IGNORED_REQUIRED_PROSE" if txt else "IGNORED_REQUIRED_EMPTY"
        tool_name = None

    flags = []
    if adv_tc and status != "ENFORCED_TOOL_CALL":
        flags.append(status)
    elif not adv_tc and status.startswith("IGNORED"):
        flags.append("UNADV_IGNORED")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "adv_tool_choice": adv_tc,
        "cost": round(cost, 6),
        "status": status,
        "tool_name": tool_name,
        "fr": ch.get("finish_reason"),
        "preview": txt[:90],
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/tool_choice_required_audit.json")
    a = ap.parse_args()

    jobs = [(m, ep) for m in MODELS for ep in openrouter.endpoints(m) if "tools" in (ep.get("supported_parameters") or [])]
    print(f"Total tool-advertising endpoints: {len(jobs)}")
    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} adv={str(r['adv_tool_choice']):5s} st={r['status']:24s} tool={str(r.get('tool_name')):12s} flags={r['flags']}")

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
