"""Audit 4-element `stop` array compliance (`stop=["STOP_A", "STOP_B", "STOP_C", "STOP_D"]`).

OpenAI's spec supports up to 4 stop sequences in `stop`. Probes all 100 endpoints across 4
open-weight families with `stop=["STOP_A", "STOP_B", "STOP_C", "STOP_D"]` and prompt:
  "Output this exact line verbatim: ONE TWO STOP_D THREE FOUR"

Catches providers that:
  - Only honor `stop[0]` and silently drop elements `stop[1..3]` (emitting `THREE FOUR`)
  - Include `"STOP_D"` in the output text instead of stripping it
  - Reject 4-element `stop` arrays with HTTP 400 despite advertising `stop`

Usage:
    python experiments/multi_stop_array_audit.py --budget-usd 0.15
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

STOPS = ["STOP_A", "STOP_B", "STOP_C", "STOP_D"]
PROMPT = "Copy this exact line verbatim with nothing before or after it:\nONE TWO STOP_D THREE FOUR"


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    adv_stop = "stop" in supported

    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stop": STOPS,
        "temperature": 0.0,
        "max_tokens": 180 if "gpt-oss" in model else 32,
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
            "adv_stop": adv_stop, "cost": 0.0,
            "status": f"HTTP_{r['error'].get('status')}",
            "error": str(r["error"].get("body", ""))[:160],
            "flags": [f"HTTP_{r['error'].get('status')}"] if adv_stop else [],
        }

    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    cost = float(u.get("cost") or 0.0)
    with spend_lock:
        spend[0] += cost

    txt = (msg.get("content") or "").strip()
    if "THREE" in txt or "FOUR" in txt:
        status = "IGNORED_4TH_STOP"
    elif "STOP_D" in txt:
        status = "STOP_INCLUDED_NOT_STRIPPED"
    elif "ONE TWO" in txt:
        status = "CLEAN_STOP_STRIPPED"
    else:
        status = "UNEXPECTED"

    flags = []
    if adv_stop and status != "CLEAN_STOP_STRIPPED":
        flags.append(status)
    elif not adv_stop and status == "IGNORED_4TH_STOP":
        flags.append("UNADV_IGNORED")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "adv_stop": adv_stop,
        "cost": round(cost, 6),
        "status": status,
        "fr": ch.get("finish_reason"),
        "content": txt[:80],
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/multi_stop_array_audit.json")
    a = ap.parse_args()

    jobs = [(m, ep) for m in MODELS for ep in openrouter.endpoints(m)]
    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} adv={str(r['adv_stop']):5s} st={r['status']:26s} c={repr(r.get('content', ''))} flags={r['flags']}")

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
