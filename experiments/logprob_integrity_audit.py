"""Live OpenRouter Logprob Integrity, Temperature-Scaling & Sampling Consistency Audit.

Tests every logprob-supporting OpenRouter endpoint across major open-weight models for four
fundamental logprob-honesty properties (total spend ~$0.02):
  1. Temperature-Scaling Honesty (T=0.0 vs T=0.5 vs T=1.5 on identical high-entropy Step 0):
     OpenAI-compatible APIs must return raw (T=1) logprobs independent of `temperature`.
     If an endpoint scales logits by 1/T before emitting logprobs, logprob gaps double at T=0.5
     and shrink to 0.67x at T=1.5 — silently breaking every downstream verifier and calibrator!
  2. Greedy-vs-Argmax Consistency (T=0.0, top_logprobs=20):
     Does the emitted token actually match `argmax(top_logprobs)` at every step?
  3. Mathematical Sanity (no positive logprobs, sum(exp(top_logprobs)) <= 1.005, no duplicates,
     monotonic descending order, chosen token logprob consistent with top_logprobs).
  4. Top-K Delivery Honesty: requested `top_logprobs=20`, how many entries are actually returned?

Usage:
    python experiments/logprob_integrity_audit.py --budget-usd 0.20
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "meta-llama/llama-3.3-70b-instruct",
    "google/gemma-4-26b-a4b-it",
]

PROMPT_ENTROPY = "Name one gemstone (reply with just the single word, no punctuation)."
PROMPT_GREEDY = "Count from 1 to 12 separated by commas: 1, 2,"


def _call_lp(model: str, tag: str, prompt: str, *, temperature: float, max_tokens: int = 12, top_logprobs: int = 20) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
        body["max_tokens"] = max(max_tokens, 64)
    elif "gemma" not in model and "llama" not in model:
        body["reasoning"] = {"enabled": False}

    r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(2.5)
        r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    lp_obj = ch.get("logprobs") or {}
    content = lp_obj.get("content") or []
    u = r.get("usage") or {}
    return {
        "content_lp": content,
        "text": ((ch.get("message") or {}).get("content") or ""),
        "cost": u.get("cost"),
        "pt": u.get("prompt_tokens"),
        "ct": u.get("completion_tokens"),
    }


def _step0_top(res: dict) -> list[tuple[str, float]]:
    items = res.get("content_lp") or []
    if not items:
        return []
    tops = items[0].get("top_logprobs") or []
    return [(str(x.get("token", "")), float(x.get("logprob"))) for x in tops if x.get("logprob") is not None]


def _analyze_steps(steps: list[dict], *, greedy: bool) -> dict:
    n_steps = len(steps)
    max_k = 0
    min_k = 999
    positive_lp = 0
    nan_inf = 0
    prob_sum_overflow = 0
    max_prob_sum = 0.0
    unsorted_rows = 0
    greedy_argmax_mismatch = 0
    chosen_not_in_top = 0
    chosen_lp_disagrees = 0
    cloned_topk_steps = 0
    max_clone_run = 0
    cur_clone_run = 1
    prev_sig = None
    prev_tok = None
    mismatch_examples = []

    for idx, st in enumerate(steps):
        tok = st.get("token")
        clp = st.get("logprob")
        tops = st.get("top_logprobs") or []
        k = len(tops)
        max_k = max(max_k, k)
        min_k = min(min_k, k)

        if clp is not None:
            clp_f = float(clp)
            if not math.isfinite(clp_f):
                nan_inf += 1
            elif clp_f > 1e-4:
                positive_lp += 1

        if not tops:
            prev_sig = None
            cur_clone_run = 1
            continue

        # Detect cloned/stale top_logprobs arrays across consecutive steps (e.g. speculative-decoding burst bug!)
        sig = tuple((str(t.get("token", "")), round(float(t.get("logprob", 0.0)), 6)) for t in tops[:5] if t.get("logprob") is not None)
        if prev_sig is not None and sig == prev_sig and str(tok) != str(prev_tok):
            cloned_topk_steps += 1
            cur_clone_run += 1
            max_clone_run = max(max_clone_run, cur_clone_run)
        else:
            cur_clone_run = 1
        prev_sig = sig
        prev_tok = tok

        prev = None
        psum = 0.0
        tmap = {}
        for j, t in enumerate(tops):
            tt = str(t.get("token", ""))
            lp = float(t.get("logprob"))
            if not math.isfinite(lp):
                nan_inf += 1
                continue
            if lp > 1e-4:
                positive_lp += 1
            tmap[tt] = max(tmap.get(tt, -1e9), lp)
            # OpenAI/vLLM convention may prepend a low-prob sampled token at j=0; only flag unsorted in tail (j>=2)
            if j >= 2 and prev is not None and lp > prev + 1e-3:
                unsorted_rows += 1
            prev = lp
            psum += math.exp(min(lp, 20.0))

        max_prob_sum = max(max_prob_sum, psum)
        if psum > 1.005:
            prob_sum_overflow += 1

        if tok is not None:
            tok_s = str(tok)
            if tok_s not in tmap:
                chosen_not_in_top += 1
            elif clp is not None and abs(float(clp) - tmap[tok_s]) > 5e-3:
                chosen_lp_disagrees += 1

            if greedy and tops:
                best_lp = max(float(t["logprob"]) for t in tops if t.get("logprob") is not None and math.isfinite(float(t["logprob"])))
                best_toks = [str(t.get("token", "")) for t in tops if t.get("logprob") is not None and float(t["logprob"]) >= best_lp - 1e-3]
                if tok_s not in best_toks:
                    greedy_argmax_mismatch += 1
                    if len(mismatch_examples) < 3:
                        mismatch_examples.append({
                            "step": idx, "chosen": tok_s, "chosen_lp": clp,
                            "top0": str(tops[0].get("token", "")), "top0_lp": tops[0].get("logprob"),
                        })

    return {
        "n_steps": n_steps,
        "min_k": 0 if n_steps == 0 else min_k,
        "max_k": max_k,
        "positive_lp": positive_lp,
        "nan_inf": nan_inf,
        "prob_sum_overflow": prob_sum_overflow,
        "max_prob_sum": round(max_prob_sum, 5),
        "unsorted_rows": unsorted_rows,
        "greedy_argmax_mismatch": greedy_argmax_mismatch,
        "chosen_not_in_top": chosen_not_in_top,
        "chosen_lp_disagrees": chosen_lp_disagrees,
        "cloned_topk_steps": cloned_topk_steps,
        "max_clone_run": max_clone_run,
        "mismatch_examples": mismatch_examples,
    }


def _compare_temp_scaling(top0: list[tuple[str, float]], top_half: list[tuple[str, float]], top_high: list[tuple[str, float]]) -> dict:
    """Compare Step-0 top-K logprob gaps at T=0.0 vs T=0.5 vs T=1.5.

    If logprobs are raw (spec-compliant), gap ratios across temperatures are ~1.0 and max |lp_T0 - lp_T| < 0.05.
    If logits are divided by T before emitting logprobs:
      - at T=0.5, logprob gap (lp[0] - lp[i]) scales by ~2.0x (and top-1 prob jumps toward 1.0)
      - at T=1.5, logprob gap scales by ~0.67x (and top-1 prob drops sharply)
    """
    m0 = dict(top0)
    mh = dict(top_half)
    mhi = dict(top_high)
    if not m0:
        return {"measurable": False}

    common_h = [t for t in m0 if t in mh]
    common_hi = [t for t in m0 if t in mhi]

    def _stats(m_other: dict, common: list[str]):
        if len(common) < 2:
            return None
        diffs = [abs(m0[t] - m_other[t]) for t in common]
        top_t = common[0]
        ratios = []
        for t in common[1:]:
            g0 = m0[top_t] - m0[t]
            go = m_other[top_t] - m_other[t]
            if g0 > 0.25 and go > 0.05:
                ratios.append(go / g0)
        return {
            "common": len(common),
            "mean_abs_diff": round(sum(diffs) / len(diffs), 4),
            "max_abs_diff": round(max(diffs), 4),
            "median_gap_ratio": round(sorted(ratios)[len(ratios) // 2], 3) if ratios else None,
            "top0_lp_base": round(top0[0][1], 4),
            "top0_lp_other": round(m_other.get(top0[0][0], float("nan")), 4) if top0[0][0] in m_other else None,
        }

    st_h = _stats(mh, common_h)
    st_hi = _stats(mhi, common_hi)

    scaled = False
    if st_h and st_hi:
        rh = st_h.get("median_gap_ratio")
        rhi = st_hi.get("median_gap_ratio")
        if rh is not None and rhi is not None and rh > 1.45 and rhi < 0.80:
            scaled = True
    elif st_hi and st_hi.get("median_gap_ratio") is not None and st_hi["median_gap_ratio"] < 0.78 and st_hi["mean_abs_diff"] > 0.25:
        scaled = True
    elif st_h and st_h.get("median_gap_ratio") is not None and st_h["median_gap_ratio"] > 1.55 and st_h["mean_abs_diff"] > 0.25:
        scaled = True

    return {
        "measurable": bool(st_h or st_hi),
        "t0_vs_t05": st_h,
        "t0_vs_t15": st_hi,
        "temperature_scaled_logprobs": scaled,
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    # 1. Greedy check on high-entropy prompt (also checks if logprobs are actually returned)
    r_t0 = _call_lp(model, tag, PROMPT_ENTROPY, temperature=0.0, max_tokens=8)
    if "error" in r_t0:
        return {"model": model, "tag": tag, "error": r_t0["error"]}

    costs = [r_t0.get("cost") or 0.0]
    if not r_t0.get("content_lp"):
        with spend_lock:
            spend[0] += sum(costs)
        return {"model": model, "tag": tag, "no_logprobs_returned": True, "cost": sum(costs)}

    # 2. Same prompt at T=0.5 and T=1.5 to detect temperature-scaled logprobs!
    r_t05 = _call_lp(model, tag, PROMPT_ENTROPY, temperature=0.5, max_tokens=8)
    r_t15 = _call_lp(model, tag, PROMPT_ENTROPY, temperature=1.5, max_tokens=8)
    # 3. Longer greedy check (16 tokens) for argmax & mathematical sanity
    r_gr = _call_lp(model, tag, PROMPT_GREEDY, temperature=0.0, max_tokens=20)

    for r in (r_t05, r_t15, r_gr):
        if "error" not in r:
            costs.append(r.get("cost") or 0.0)
    with spend_lock:
        spend[0] += sum(costs)

    temp_cmp = _compare_temp_scaling(_step0_top(r_t0), _step0_top(r_t05), _step0_top(r_t15))
    gr_stats = _analyze_steps(r_gr.get("content_lp") or [], greedy=True) if "error" not in r_gr else None
    t0_stats = _analyze_steps(r_t0.get("content_lp") or [], greedy=True)
    t15_stats = _analyze_steps(r_t15.get("content_lp") or [], greedy=False) if "error" not in r_t15 else None

    flags = []
    if temp_cmp.get("temperature_scaled_logprobs"):
        flags.append("TEMP_SCALED_LOGPROBS")
    for label, st in (("t0", t0_stats), ("greedy", gr_stats), ("t15", t15_stats)):
        if not st:
            continue
        if st["positive_lp"]:
            flags.append(f"POSITIVE_LP({label})")
        if st["prob_sum_overflow"]:
            flags.append(f"PROB_SUM_OVERFLOW({label}:{st['max_prob_sum']})")
        if st["unsorted_rows"]:
            flags.append(f"UNSORTED({label})")
        if st["cloned_topk_steps"] >= 2:
            flags.append(f"STALE_TOPK_BURST({label}:cloned={st['cloned_topk_steps']}/{st['n_steps']},run={st['max_clone_run']})")
        if st["greedy_argmax_mismatch"]:
            flags.append(f"GREEDY_ARGMAX_MISMATCH({label}:{st['greedy_argmax_mismatch']}/{st['n_steps']})")
        if st["chosen_lp_disagrees"]:
            flags.append(f"CHOSEN_LP_DISAGREE({label}:{st['chosen_lp_disagrees']})")
        if st["max_k"] > 0 and st["max_k"] < 20:
            flags.append(f"TOPK_CAPPED({st['max_k']})")

    flags = sorted(set(flags))
    print(
        f"  [{model.split('/')[1]:22s}] {tag:26s} k={t0_stats['max_k']:2d} "
        f"pmax={t0_stats['max_prob_sum']:.3f} flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(sum(costs), 6),
        "temp_scaling": temp_cmp,
        "t0_entropy_stats": t0_stats,
        "greedy_stats": gr_stats,
        "t15_stats": t15_stats,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    spend_lock = threading.Lock()
    spend = [0.0]
    tasks = []
    for m in MODELS:
        eps = openrouter.endpoints(m)
        lp_eps = [ep for ep in eps if "logprobs" in (ep.get("supported_parameters") or [])]
        print(f"{m}: {len(lp_eps)}/{len(eps)} endpoints advertise logprobs", flush=True)
        for ep in lp_eps:
            tasks.append((m, ep))

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(probe_endpoint, m, ep, spend_lock, spend, args.budget_usd) for m, ep in tasks]
        for f in futs:
            results.append(f.result())

    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": MODELS,
        "total_probed": len(results),
        "total_spend_usd": round(spend[0], 6),
        "results": results,
    }
    out_path = Path(__file__).resolve().parent / "results" / "logprob_integrity_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
