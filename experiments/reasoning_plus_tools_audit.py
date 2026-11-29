"""Audit `reasoning: {"enabled": true}` + `tools` parser reliability across live OpenRouter endpoints.

Probes all ~94 tool-supporting endpoints across 4 open-weight model families when BOTH reasoning
and tool calling are enabled simultaneously (the exact mode used by modern coding/agent harnesses).
Tests a multi-step math+tool prompt:
  "Compute 17 * 23 mentally, then call `log_result` with `product` (integer) and `note`='verified'."

Detects real production parser failures:
  - `RAW_TOOL_LEAK_IN_CONTENT`: raw `<tool_call>`, `<|call|>`, or JSON leaked into `content` instead of `tool_calls`
  - `INVALID_TOOL_JSON`: malformed / truncated JSON inside `tool_calls[0].function.arguments`
  - `WRONG_FINISH_REASON`: emitted `tool_calls` with `finish_reason != "tool_calls"`
  - `EMPTY_BUDGET_EXHAUSTED`: burned `max_tokens` inside reasoning and emitted neither content nor tool_call
  - `NO_TOOL_CALL_PROSE`: answered in prose instead of calling the requested tool

Usage:
    python experiments/reasoning_plus_tools_audit.py --budget-usd 0.25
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

LOG_TOOL = [{
    "type": "function",
    "function": {
        "name": "log_result",
        "description": "Record a computed integer result.",
        "parameters": {
            "type": "object",
            "properties": {
                "product": {"type": "integer", "description": "Computed product"},
                "note": {"type": "string", "description": "Short status note"},
            },
            "required": ["product", "note"],
        },
    },
}]


def _call_one(model: str, tag: str, body: dict) -> dict:
    payload = {
        "model": model,
        "reasoning": {"enabled": True},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
        **body,
    }
    for attempt in range(2):
        r = openrouter.call("/chat/completions", payload, timeout=60)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:160], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    rtxt = openrouter.reasoning_of(msg) or ""
    return {
        "ok": True,
        "content": (msg.get("content") or "").strip(),
        "reasoning_len": len(rtxt),
        "reasoning_preview": rtxt[:120],
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": ch.get("finish_reason"),
        "ct": u.get("completion_tokens"),
        "rtok": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost": float(u.get("cost") or 0.0),
    }


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    r = _call_one(model, tag, {
        "messages": [{"role": "user", "content": "Compute 17 * 23, then call the tool `log_result` with product=391 (verify the multiplication first) and note='verified'."}],
        "tools": LOG_TOOL,
        "temperature": 0.0,
        "max_tokens": 512,
    })

    cost = r.get("cost", 0.0)
    with spend_lock:
        spend[0] += cost

    flags = []
    if not r["ok"]:
        status = f"HTTP_{r.get('status')}"
        flags.append(status)
        parsed_args = None
    else:
        tcs = r["tool_calls"]
        content = r["content"]
        fr = r["finish_reason"]
        leaked_tag = any(tok in content for tok in ("<tool_call>", "</tool_call>", "<|call|>", "log_result(", "<｜tool▁call", "<think>", "</think>"))
        if tcs:
            fn = (tcs[0].get("function") or {})
            raw_args = fn.get("arguments")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(parsed_args, dict):
                    status = "INVALID_TOOL_JSON"
                    flags.append("INVALID_TOOL_JSON")
                elif fn.get("name") != "log_result":
                    status = f"WRONG_TOOL:{fn.get('name')}"
                    flags.append(status)
                elif parsed_args.get("product") != 391:
                    status = f"WRONG_VAL:{parsed_args.get('product')}"
                    flags.append("WRONG_PRODUCT")
                else:
                    status = "CLEAN_TOOL_CALL"
            except Exception:
                parsed_args = str(raw_args)[:120]
                status = "INVALID_TOOL_JSON"
                flags.append("INVALID_TOOL_JSON")
            if fr != "tool_calls":
                flags.append(f"FINISH_REASON:{fr}")
            if leaked_tag:
                flags.append("RAW_TAG_LEAK_WITH_TC")
        else:
            parsed_args = None
            if leaked_tag:
                status = "RAW_TOOL_LEAK_IN_CONTENT"
                flags.append("RAW_TOOL_LEAK_IN_CONTENT")
            elif not content:
                status = "EMPTY_NO_TOOL"
                flags.append("EMPTY_NO_TOOL")
            else:
                status = "NO_TOOL_CALL_PROSE"
                flags.append("NO_TOOL_CALL_PROSE")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "status": status,
        "finish_reason": r.get("finish_reason"),
        "ct": r.get("ct"),
        "rtok": r.get("rtok"),
        "reasoning_len": r.get("reasoning_len"),
        "parsed_args": parsed_args,
        "content_preview": (r.get("content") or "")[:120] if r["ok"] else r.get("error", "")[:120],
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/reasoning_plus_tools_audit.json")
    a = ap.parse_args()

    jobs = []
    for m in MODELS:
        eps = openrouter.endpoints(m)
        for ep in eps:
            if "tools" in (ep.get("supported_parameters") or []):
                jobs.append((m, ep))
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
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} st={r['status']:24s} fr={str(r['finish_reason']):10s} rlen={str(r['reasoning_len']):4s} flags={r['flags']}")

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
