"""Audit back-to-back greedy (`temperature=0.0`) determinism across 100 live OpenRouter endpoints.

Sends the identical 3-sentence technical explanation prompt 3 times back-to-back at
`temperature=0.0, top_p=1.0, seed=0` across all 100 endpoints (4 open-weight families).
Measures real-world greedy determinism / batch-invariance across commercial cloud endpoints:
  - `DETERMINISTIC_3_OF_3`: all 3 greedy calls returned byte-identical output
  - `NONDET_2_UNIQUE` / `NONDET_3_UNIQUE`: diverged across calls despite `T=0.0`, recording the
    character index of first divergence (`first_diff_char`) and `shared_prefix_ratio`.

Usage:
    python experiments/greedy_determinism_audit.py --budget-usd 0.15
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

PROMPT = "Explain in 3 concise sentences how hash tables resolve collisions using chaining versus open addressing."


def _call_one(model: str, tag: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 0,
        "max_tokens": 260 if "gpt-oss" in model else 96,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    for attempt in range(2):
        r = openrouter.call("/chat/completions", body, timeout=45)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:140], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    return {
        "ok": True,
        "content": (msg.get("content") or "").strip(),
        "ct": u.get("completion_tokens"),
        "cost": float(u.get("cost") or 0.0),
    }


def _first_diff(a: str, b: str) -> int:
    for i, (ca, cb) in enumerate(zip(a, b)):
        if ca != cb:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else -1


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    calls = [_call_one(model, tag) for _ in range(3)]
    cost = sum(c.get("cost", 0.0) for c in calls)
    with spend_lock:
        spend[0] += cost

    if not all(c["ok"] for c in calls):
        errs = [c.get("status") for c in calls if not c["ok"]]
        return {
            "model": model, "tag": tag, "provider": ep.get("provider_name"), "quant": ep.get("quantization"),
            "cost": round(cost, 6), "status": f"HTTP_{errs[0]}", "unique": None, "first_diff_char": None,
        }

    texts = [c["content"] for c in calls]
    uniq = len(set(texts))
    if uniq == 1:
        status = "DETERMINISTIC_3_OF_3"
        first_diff = None
    else:
        status = f"NONDET_{uniq}_UNIQUE"
        diffs = [_first_diff(texts[i], texts[j]) for i in range(3) for j in range(i + 1, 3) if texts[i] != texts[j]]
        first_diff = min(diffs) if diffs else None

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "status": status,
        "unique": uniq,
        "first_diff_char": first_diff,
        "lengths": [len(t) for t in texts],
        "previews": [t[:110] for t in texts],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/greedy_determinism_audit.json")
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
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} st={r['status']:22s} diff_at={r.get('first_diff_char')}")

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
