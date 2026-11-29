"""Audit multi-step chained tool-error recovery & parallel `role: "tool"` multi-result fidelity.

Probes all ~94 tool-advertising endpoints across 4 open-weight model families on two critical
multi-turn agent-loop patterns:
  1. `chained_recovery`: Assistant calls `primary_lookup(id="X9")`, `role: "tool"` returns
     `{"error": "rate_limited", "instruction": "Call backup_lookup with id='X9' instead."}`.
     Checks whether the endpoint cleanly emits a second `tool_calls` (`backup_lookup({"id":"X9"})`)
     immediately following a `role: "tool"` message.
  2. `parallel_tool_results`: Assistant emits 2 parallel `tool_calls` (`call_a` Tokyo, `call_b` Paris)
     followed by 2 consecutive `role: "tool"` messages (`12` and `24`), asking for their integer sum
     (`36`). Catches providers that drop the 2nd consecutive `role: "tool"` message (answering `12`)
     or reject back-to-back `role: "tool"` turns with HTTP 400!

Usage:
    python experiments/tool_error_recovery_audit.py --budget-usd 0.25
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

RECOVERY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "primary_lookup",
            "description": "Primary database lookup.",
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "backup_lookup",
            "description": "Backup database lookup when primary_lookup fails.",
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
        },
    },
]

WEATHER_TOOL = [{
    "type": "function",
    "function": {
        "name": "get_temp",
        "description": "Get temperature in Celsius.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}]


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
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": ch.get("finish_reason"),
        "cost": float(u.get("cost") or 0.0),
    }


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    # 1. Chained tool-error recovery
    r_rec = _call_one(model, tag, {
        "messages": [
            {"role": "user", "content": "Look up record X9. If primary_lookup fails, immediately call backup_lookup."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_p1", "type": "function",
                    "function": {"name": "primary_lookup", "arguments": '{"id": "X9"}'},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_p1",
                "content": '{"error": "rate_limited", "retry_with": "backup_lookup"}',
            },
        ],
        "tools": RECOVERY_TOOLS,
        "temperature": 0.0,
        "max_tokens": 96,
    })

    # 2. Parallel 2x role="tool" results sum
    r_par = _call_one(model, tag, {
        "messages": [
            {"role": "user", "content": "Get the temperatures of Tokyo and Paris, then reply with ONLY their integer sum."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_t1", "type": "function", "function": {"name": "get_temp", "arguments": '{"city": "Tokyo"}'}},
                    {"id": "call_t2", "type": "function", "function": {"name": "get_temp", "arguments": '{"city": "Paris"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_t1", "content": '{"city": "Tokyo", "temp_c": 12}'},
            {"role": "tool", "tool_call_id": "call_t2", "content": '{"city": "Paris", "temp_c": 24}'},
        ],
        "tools": WEATHER_TOOL,
        "temperature": 0.0,
        "max_tokens": 32,
    })

    cost = r_rec.get("cost", 0.0) + r_par.get("cost", 0.0)
    with spend_lock:
        spend[0] += cost

    if not r_rec["ok"]:
        rec_res = {"status": f"HTTP_{r_rec.get('status')}", "error": r_rec.get("error")}
    elif not r_rec["tool_calls"]:
        rec_res = {"status": "NO_RECOVERY_CALL", "content": r_rec["content"][:90]}
    else:
        fn = (r_rec["tool_calls"][0].get("function") or {})
        raw = fn.get("arguments")
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
            if fn.get("name") == "backup_lookup" and isinstance(args, dict) and args.get("id") == "X9":
                rec_res = {"status": "CLEAN_CHAIN", "args": args}
            else:
                rec_res = {"status": f"WRONG_CALL:{fn.get('name')}", "args": args}
        except Exception:
            rec_res = {"status": "INVALID_JSON", "name": fn.get("name"), "raw": str(raw)[:100]}

    if not r_par["ok"]:
        par_res = {"status": f"HTTP_{r_par.get('status')}", "error": r_par.get("error")}
    elif "36" in r_par["content"]:
        par_res = {"status": "CLEAN_SUM_36", "content": r_par["content"][:40]}
    else:
        par_res = {"status": "WRONG_SUM", "content": r_par["content"][:80]}

    flags = []
    if rec_res["status"] != "CLEAN_CHAIN":
        flags.append(f"CHAIN:{rec_res['status']}")
    if par_res["status"] != "CLEAN_SUM_36":
        flags.append(f"PAR_TOOL:{par_res['status']}")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "chained_recovery": rec_res,
        "parallel_tool_results": par_res,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/tool_error_recovery_audit.json")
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
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} chain={r['chained_recovery']['status']:16s} par={r['parallel_tool_results']['status']:14s} flags={r['flags']}")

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
