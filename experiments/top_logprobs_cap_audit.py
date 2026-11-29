"""Audit `top_logprobs=20` (OpenAI max / cooperative `COMMIT_K=20`) readiness across logprob endpoints.

Probes every endpoint across 4 open-weight model families that advertises `logprobs`, requesting
`logprobs=True, top_logprobs=20` at `temperature=0.0, max_tokens=8`. If HTTP 400 is returned, also
probes `top_logprobs=10` and `top_logprobs=5` to fingerprint the exact server `--max-logprobs` cap!

Also checks whether returned top-20 logprobs pass cooperative trace invariants:
  - actual returned `k` (exact 20 vs silently clamped to 5/10/1 vs HTTP 400 cap)
  - `sum(exp(lp)) <= 1.05` (no softmax probability overflow)
  - no `NaN`/`Inf`/positive logprobs (`> 1e-4`)

Usage:
    python experiments/top_logprobs_cap_audit.py --budget-usd 0.15
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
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

PROMPT = "Complete with 4 words: The quick brown fox"


def _call_lp(model: str, tag: str, k: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
        "max_tokens": 120 if "gpt-oss" in model else 8,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "logprobs": True,
        "top_logprobs": k,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    for attempt in range(2):
        r = openrouter.call("/chat/completions", body, timeout=45)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:180], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    u = r.get("usage") or {}
    lp_c = (ch.get("logprobs") or {}).get("content") if isinstance(ch.get("logprobs"), dict) else None
    if not isinstance(lp_c, list) or not lp_c:
        return {"ok": True, "n_steps": 0, "k_returned": 0, "cost": float(u.get("cost") or 0.0)}
    ks = [len(step.get("top_logprobs") or []) for step in lp_c]
    max_prob_sum = 0.0
    pos_lp = 0
    nonfinite = 0
    for step in lp_c:
        tls = step.get("top_logprobs") or []
        s = 0.0
        seen = set()
        for t in tls:
            v = t.get("logprob")
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                nonfinite += 1
                continue
            fv = float(v)
            if fv > 1e-4:
                pos_lp += 1
            tok = str(t.get("token"))
            if tok not in seen:
                seen.add(tok)
                s += math.exp(min(fv, 0.0))
        max_prob_sum = max(max_prob_sum, s)
    return {
        "ok": True,
        "n_steps": len(lp_c),
        "k_min": min(ks),
        "k_max": max(ks),
        "k_returned": max(ks),
        "max_prob_sum": round(max_prob_sum, 5),
        "pos_lp": pos_lp,
        "nonfinite": nonfinite,
        "cost": float(u.get("cost") or 0.0),
    }


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    r20 = _call_lp(model, tag, 20)
    cost = r20.get("cost", 0.0)
    fallback_cap = None
    r5 = None
    if not r20["ok"] and r20.get("status") == 400:
        r10 = _call_lp(model, tag, 10)
        cost += r10.get("cost", 0.0)
        if r10["ok"] and r10.get("k_returned", 0) > 0:
            fallback_cap = r10["k_returned"]
        else:
            r5 = _call_lp(model, tag, 5)
            cost += r5.get("cost", 0.0)
            if r5["ok"] and r5.get("k_returned", 0) > 0:
                fallback_cap = r5["k_returned"]
            else:
                fallback_cap = 0

    with spend_lock:
        spend[0] += cost

    flags = []
    if not r20["ok"]:
        status = f"HTTP_{r20.get('status')}_CAP_{fallback_cap}"
        flags.append(status)
    elif r20["k_returned"] == 0:
        status = "NO_LOGPROBS_RETURNED"
        flags.append(status)
    elif r20["k_returned"] < 20:
        status = f"SILENT_CLAMP_K_{r20['k_returned']}"
        flags.append(status)
    else:
        status = f"FULL_K_{r20['k_returned']}"
    if r20["ok"] and r20.get("max_prob_sum", 0.0) > 1.05:
        flags.append(f"PROB_SUM_OVERFLOW:{r20['max_prob_sum']}")
    if r20["ok"] and r20.get("pos_lp", 0) > 0:
        flags.append(f"POS_LP:{r20['pos_lp']}")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "status": status,
        "r20": r20,
        "fallback_cap": fallback_cap,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/top_logprobs_cap_audit.json")
    a = ap.parse_args()

    jobs = [(m, ep) for m in MODELS for ep in openrouter.endpoints(m) if "logprobs" in (ep.get("supported_parameters") or [])]
    print(f"Total logprob-advertising endpoints: {len(jobs)}")
    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} st={r['status']:22s} psum={r['r20'].get('max_prob_sum')} flags={r['flags']}")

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
