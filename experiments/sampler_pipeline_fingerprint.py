"""Sampler Pipeline Order-of-Operations Fingerprint (`experiments/sampler_pipeline_fingerprint.py`).

Tests a subtle, high-signal inference-engine fingerprint across live closed & open LLM endpoints:
does the serving stack apply `temperature` BEFORE `top_p` (standard vLLM/PyTorch), OR `top_p`
BEFORE `temperature` (truncate-first), OR ignore `top_p` altogether?

Method (cost ~$0.008 total, `max_tokens=1`):
  1. First, measure the unscaled `T=1.0` step-0 top-1 probability `p1` on a moderately confident
     prompt (`"Pick a single random integer from 1 to 9. Reply with one digit only."`, where
     `p1` typically sits in `[0.55, 0.85]`).
  2. Next, set `top_p = round(p1 - 0.08, 2)` (strictly BELOW `p1` at `T=1.0`, so `top_p`-first
     truncates the candidate set to **1 single token**!) AND `temperature = 2.0` (which flattens
     `p1` below `top_p` if `temperature` runs FIRST, admitting 2–6 tokens into the nucleus!).
  3. Sample `N = 8` independent `max_tokens=1` calls at `(temperature=2.0, top_p=target_top_p)`
     plus `N = 4` control calls at `(temperature=2.0, top_p=0.01)`:
       - `TEMP_BEFORE_TOPP`: diverse tokens at `(T=2.0, top_p=p1-0.08)` (`unique >= 2`), yet
         collapsed to 1 token at `(T=2.0, top_p=0.01)`!
       - `TOPP_BEFORE_TEMP`: collapsed to 1 single token (`unique == 1`, `8/8` identical) at
         `(T=2.0, top_p=p1-0.08)` because `top_p` truncated at `T=1.0` before `T=2.0` flattened!
       - `TOPP_IGNORED`: still diverse even at `(T=2.0, top_p=0.01)`!

Usage:
    python experiments/sampler_pipeline_fingerprint.py --budget-usd 0.05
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

PROMPT = "Pick a single random integer from 1 to 9. Reply with one digit only."
MODELS = [
    ("openai/gpt-4o", True),
    ("openai/gpt-4o-mini", True),
    ("qwen/qwen3.8-27b", False),
    ("deepseek/deepseek-v4.1-flash", False),
    ("google/gemma-4-26b-a4b-it", False),
]


def _call_one(model: str, tag: str, *, temperature: float, top_p: float, want_lp: bool = False, is_closed: bool = False) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": 1,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if want_lp:
        body["logprobs"] = True
        body["top_logprobs"] = 5
    if not is_closed:
        body["reasoning"] = {"enabled": False}
    for attempt in range(2):
        r = openrouter.call("/chat/completions", body, timeout=30)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.0 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    u = r.get("usage") or {}
    txt = str((ch.get("message") or {}).get("content") or "").strip()
    p1 = None
    p1_t2 = None
    if want_lp:
        lp = ((ch.get("logprobs") or {}).get("content") or [{}])[0]
        tls = lp.get("top_logprobs") or []
        if tls:
            lps = sorted([float(x["logprob"]) for x in tls if x.get("logprob") is not None], reverse=True)
            if lps:
                p1 = math.exp(min(lps[0], 0.0))
                # Predicted p1 after T=2.0 flattening over top-5
                ws = [math.exp((lp_i - lps[0]) / 2.0) for lp_i in lps]
                p1_t2 = ws[0] / sum(ws)
    return {
        "ok": True,
        "txt": txt,
        "p1": round(p1, 4) if p1 is not None else None,
        "p1_t2_est": round(p1_t2, 4) if p1_t2 is not None else None,
        "cost": float(u.get("cost") or 0.0),
    }


def probe_endpoint(model: str, tag: str, provider: str, quant: str, is_closed: bool, lock: threading.Lock, spend: list[float], budget: float) -> dict:
    with lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}
    cost = 0.0
    base = _call_one(model, tag, temperature=0.0, top_p=1.0, want_lp=True, is_closed=is_closed)
    cost += base.get("cost", 0.0)
    if not base.get("ok") or base.get("p1") is None:
        with lock:
            spend[0] += cost
        return {"model": model, "tag": tag, "provider": provider, "quant": quant, "status": "NO_BASE_LP", "cost": round(cost, 6)}

    p1 = base["p1"]
    p1_t2 = base["p1_t2_est"] or 0.5
    # Pick target_top_p strictly inside (p1_t2 + 0.05, p1 - 0.04) when possible!
    if p1 < 0.55 or (p1 - p1_t2) < 0.08:
        with lock:
            spend[0] += cost
        return {
            "model": model, "tag": tag, "provider": provider, "quant": quant,
            "p1": p1, "p1_t2_est": p1_t2, "status": "UNSUITABLE_P1_GAP", "cost": round(cost, 6),
        }

    # Place cutoff strictly below p1 (so top_p-first selects ONLY top-1), yet comfortably above p1_t2!
    cutoff = round(max(p1_t2 + 0.04, min(p1 - 0.04, 0.5 * (p1 + p1_t2))), 2)
    cutoff = max(0.20, min(0.92, cutoff))

    # 8 samples at (T=2.0, top_p=cutoff)
    s_mid = []
    for _ in range(8):
        r = _call_one(model, tag, temperature=2.0, top_p=cutoff, want_lp=False, is_closed=is_closed)
        cost += r.get("cost", 0.0)
        if r.get("ok"):
            s_mid.append(r["txt"])

    # 5 control samples at (T=2.0, top_p=0.01) -> MUST collapse to 1 token unless top_p is ignored!
    s_tiny = []
    for _ in range(5):
        r = _call_one(model, tag, temperature=2.0, top_p=0.01, want_lp=False, is_closed=is_closed)
        cost += r.get("cost", 0.0)
        if r.get("ok"):
            s_tiny.append(r["txt"])

    with lock:
        spend[0] += cost

    u_mid = len(set(s_mid))
    u_tiny = len(set(s_tiny))
    if not s_mid or not s_tiny:
        status = "ERROR"
    elif u_tiny >= 2:
        status = "TOPP_IGNORED"
    elif u_mid >= 2 and u_tiny == 1:
        status = "TEMP_BEFORE_TOPP"
    elif u_mid == 1 and u_tiny == 1:
        status = "TOPP_BEFORE_TEMP"
    else:
        status = "AMBIGUOUS"

    return {
        "model": model,
        "tag": tag,
        "provider": provider,
        "quant": quant,
        "is_closed": is_closed,
        "p1": p1,
        "p1_t2_est": p1_t2,
        "cutoff_top_p": cutoff,
        "samples_mid": s_mid,
        "samples_tiny": s_tiny,
        "unique_mid": u_mid,
        "unique_tiny": u_tiny,
        "status": status,
        "cost": round(cost, 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="experiments/results/sampler_pipeline_fingerprint.json")
    args = ap.parse_args()

    cap_path = Path("experiments/results/top_logprobs_cap_audit.json")
    eligible = set()
    if cap_path.exists():
        for r in json.loads(cap_path.read_text()).get("results", []):
            if str(r.get("status", "")).startswith("FULL_K_20"):
                eligible.add((r["model"], r["tag"]))

    tasks = []
    for m, is_closed in MODELS:
        for ep in openrouter.endpoints(m):
            tag = openrouter.endpoint_tag(ep)
            if is_closed:
                if tag in ("openai", "azure"):
                    tasks.append((m, tag, ep.get("provider_name") or "", ep.get("quantization") or "unknown", True))
            elif (m, tag) in eligible:
                tasks.append((m, tag, ep.get("provider_name") or "", ep.get("quantization") or "unknown", False))

    print(f"Fingerprinting sampler pipeline order (temp vs top_p) across {len(tasks)} endpoints (budget=${args.budget_usd:.2f})...")
    u0 = openrouter.usage_usd()
    lock = threading.Lock()
    spend = [0.0]
    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(probe_endpoint, *t, lock, spend, args.budget_usd) for t in tasks]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if not r.get("skipped"):
                print(
                    f"  {r['model']:28s} {r['tag']:22s} p1={str(r.get('p1')):6s} cut={str(r.get('cutoff_top_p')):4s} "
                    f"u_mid={r.get('unique_mid')} u_tiny={r.get('unique_tiny')} -> {r['status']}",
                    flush=True,
                )

    results.sort(key=lambda r: (r["model"], r["tag"]))
    u1 = openrouter.usage_usd()
    counts: dict[str, int] = {}
    for r in results:
        st = r.get("status", "SKIPPED")
        counts[st] = counts.get(st, 0) + 1

    out_obj = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_endpoints": len(results),
        "status_counts": counts,
        "spend_reported_usd": round(spend[0], 6),
        "spend_key_delta_usd": round((u1 - u0) if (u0 is not None and u1 is not None) else spend[0], 6),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\nWrote {args.out} (counts={counts}, spend=${spend[0]:.5f}, key_delta=${out_obj['spend_key_delta_usd']:.5f})")


if __name__ == "__main__":
    main()
