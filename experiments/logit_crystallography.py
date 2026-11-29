"""LLM Logit Crystallography: Single-Call IEEE-754 Bragg Diffraction & Blind Temperature Recovery.

Exploits an exact mathematical identity of softmax:
    g_i = log_softmax(z)_0 - log_softmax(z)_i = z_0 - z_i

Because subtracting top-1 cancels the partition constant `log Z`, the 19 pairwise logprob gaps
from a single `max_tokens=1, top_logprobs=20` response directly expose the discrete IEEE-754
mantissa lattice of the model's `lm_head`:
  - BF16 (7 mantissa bits): gaps in [8, 32) snap to multiples of Δ = 1/16 or 1/8 -> Bragg peak at f = 8 or 16
  - FP16 (10 mantissa bits): gaps snap to multiples of Δ = 1/128 -> Bragg peak at f = 128 (low at f = 16)
  - FP32 (23 mantissa bits): continuous -> flat noise floor across dyadic frequencies

EVEN WILDER — Blind Single-Call Hidden-Temperature Recovery:
If a BF16-lattice endpoint applies `z / T_hidden` BEFORE `log_softmax` (e.g. `processed_logprobs`
bug or secret temperature lowering), its gaps land on the stretched lattice `Δ / T_hidden`, so
scanning the real-valued Bragg coherence:
    B(f) = (1/m) * sum_i cos(2 * pi * f * g_i)
finds a razor-sharp peak at `f_peak = T_hidden / Δ` -> directly recovering `T_hidden = f_peak * Δ`
to ~3 decimal places from ONE SINGLE TOKEN of output, with ZERO baseline and ZERO local weights!

Probes BOTH:
  1. Closed frontier labs (OpenAI GPT-4o / GPT-4o-mini on OpenAI vs. Azure, xAI Grok-4.7/4.5,
     Mistral Large 4.0)
  2. Live open-weight `top_logprobs=20` fleets (Qwen3.8-27B, DeepSeek-V4.1-Flash, Gemma-4-26B,
     Llama-3.3-70B including Cerebras FP16, Google Vertex TPU, Cloudflare, Wafer, Nebius, etc.)

Usage:
    python experiments/logit_crystallography.py --budget-usd 0.08
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import statistics as st
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

OPEN_MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "google/gemma-4-26b-a4b-it",
    "meta-llama/llama-3.3-70b-instruct",
]

CLOSED_MODELS = [
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "x-ai/grok-4.7",
    "x-ai/grok-4.5",
    "mistralai/mistral-large-4-0",
]

# 2 diverse prompts giving ~36 non-trivial gaps (sufficient for >6-sigma Bragg peaks!)
PROMPTS = [
    "Pick one playing card suit at random. Reply with one word: Hearts, Diamonds, Clubs, or Spades.",
    "Name one European capital city. Reply with one word only.",
]
TEST_TEMP = 0.73  # quirky non-dyadic temperature for blind single-call recovery test


def _call_lp(model: str, tag: str | None, prompt: str, temperature: float) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
        "usage": {"include": True},
    }
    if tag is not None:
        body["provider"] = {"order": [tag], "allow_fallbacks": False}
    if any(k in model for k in ("qwen3.8", "deepseek", "gemma-4")):
        body["reasoning"] = {"enabled": False}

    for attempt in range(2):
        r = openrouter.call("/chat/completions", body, timeout=45)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.2 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "err": str(r["error"].get("message", ""))[:120], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    u = r.get("usage") or {}
    lp_c = (ch.get("logprobs") or {}).get("content") if isinstance(ch.get("logprobs"), dict) else None
    if not isinstance(lp_c, list) or not lp_c:
        return {"ok": False, "status": "NO_LP", "cost": float(u.get("cost") or 0.0)}
    step = lp_c[0]
    tls = step.get("top_logprobs") or []
    dist: dict[str, float] = {}
    for item in tls:
        tok = str(item.get("token"))
        val = item.get("logprob")
        if val is not None and math.isfinite(float(val)) and tok not in dist:
            dist[tok] = float(val)
    return {
        "ok": len(dist) >= 5,
        "chosen": str(step.get("token") or ""),
        "k": len(dist),
        "dist": dist,
        "cost": float(u.get("cost") or 0.0),
    }


def extract_gaps(steps: list[dict], max_per_step: int = 19) -> list[float]:
    gaps: list[float] = []
    for s in steps:
        if not s.get("ok"):
            continue
        vals = sorted(s["dist"].values(), reverse=True)
        if len(vals) < 2:
            continue
        t0 = vals[0]
        for v in vals[1 : 1 + max_per_step]:
            g = t0 - v
            if 0.02 < g < 40.0:
                gaps.append(round(g, 6))
    return gaps


def bragg_coherence(gaps: list[float], freq: float) -> float:
    """Real-part Bragg coherence C(f) = (1/m) * sum cos(2*pi*f*g_i) in [-1, 1].
    Equals +1.0 when every gap g_i is an exact integer multiple of 1/freq."""
    if not gaps:
        return 0.0
    two_pi_f = 2.0 * math.pi * freq
    return sum(math.cos(two_pi_f * g) for g in gaps) / len(gaps)


def analyze_crystallography(gaps_t1: list[float], gaps_t073: list[float]) -> dict:
    # 1. Exact dyadic Bragg peaks at T=1.0: f = 4, 8, 16, 32, 64, 128, 256
    dyadic_freqs = [4, 8, 16, 32, 64, 128, 256]
    dyadic_t1 = {str(f): round(bragg_coherence(gaps_t1, float(f)), 4) for f in dyadic_freqs}
    dyadic_t073 = {str(f): round(bragg_coherence(gaps_t073, float(f)), 4) for f in dyadic_freqs}

    # Classify base lattice at T=1.0
    # Note: for m ~ 30 random gaps, standard error of C(f) is 1/sqrt(2m) ~ 0.13 -> C > 0.65 is > 5 sigma!
    if len(gaps_t1) < 6:
        lattice_class = "insufficient_data"
        base_freq = None
    elif dyadic_t1["8"] >= 0.70:
        lattice_class = "BF16_1/8"
        base_freq = 8.0
    elif dyadic_t1["16"] >= 0.70:
        lattice_class = "BF16_1/16"
        base_freq = 16.0
    elif dyadic_t1["32"] >= 0.70:
        lattice_class = "BF16_1/32"
        base_freq = 32.0
    elif dyadic_t1["64"] >= 0.65:
        lattice_class = "BF16_or_FP16_1/64"
        base_freq = 64.0
    elif dyadic_t1["128"] >= 0.70:
        lattice_class = "FP16_1/128"
        base_freq = 128.0
    elif dyadic_t1["256"] >= 0.70:
        lattice_class = "FP16_1/256"
        base_freq = 256.0
    else:
        lattice_class = "FP32_CONTINUOUS"
        base_freq = None

    # 2. Continuous Bragg spectrum scan over f in [2.0, 20.0] (step 0.05) on T=1.0 and T=0.73
    #    This directly visualizes the diffraction peak AND recovers hidden temperature T = f_peak / base_freq!
    def _scan_peak(gaps: list[float], f_lo: float, f_hi: float, step: float = 0.02) -> tuple[float, float]:
        if len(gaps) < 6:
            return 0.0, 0.0
        best_f, best_c = 0.0, -2.0
        n_steps = int(round((f_hi - f_lo) / step))
        for i in range(n_steps + 1):
            f = f_lo + i * step
            c = bragg_coherence(gaps, f)
            if c > best_c:
                best_c = c
                best_f = f
        return round(best_f, 4), round(best_c, 4)

    # Scan for secret temperature scaling at T=1.0 (if a lattice exists near [4..24])
    # and blind single-call temperature recovery at T=0.73!
    recovered_t_from_073 = None
    recovered_t_coherence = None
    temp_scaling_detected_single_call = False
    peak_f_073, peak_c_073 = (0.0, 0.0)
    if base_freq is not None and base_freq <= 32.0 and len(gaps_t073) >= 6:
        # Scan T in [0.40, 1.35] via f = T * base_freq
        best_t, best_c = 1.0, -2.0
        for i in range(476):  # 0.400 to 1.350 step 0.002
            t_cand = 0.40 + i * 0.002
            c = bragg_coherence(gaps_t073, t_cand * base_freq)
            if c > best_c:
                best_c = c
                best_t = t_cand
        # Avoid harmonic confusion (prefer fundamental T near 1.0 if C(1.0) >= best_c - 0.03)
        c_at_1 = bragg_coherence(gaps_t073, 1.0 * base_freq)
        if c_at_1 >= best_c - 0.04 and c_at_1 >= 0.70:
            best_t, best_c = 1.0, c_at_1
        recovered_t_from_073 = round(best_t, 4)
        recovered_t_coherence = round(best_c, 4)
        peak_f_073 = round(best_t * base_freq, 4)
        peak_c_073 = recovered_t_coherence
        temp_scaling_detected_single_call = bool(best_c >= 0.65 and abs(best_t - 1.0) > 0.05)

    # Check if T=1.0 itself has a non-dyadic peak (would reveal secret temperature != 1.0 on a T=1.0 request!)
    best_f_t1, best_c_t1 = _scan_peak(gaps_t1, 4.0, 20.0, step=0.04)

    # Compact Bragg spectrum trace for visualization (f = 4.0 to 20.0 step 0.1)
    spec_t1 = [round(bragg_coherence(gaps_t1, 4.0 + i * 0.1), 3) for i in range(161)] if len(gaps_t1) >= 6 else []
    spec_t073 = [round(bragg_coherence(gaps_t073, 4.0 + i * 0.1), 3) for i in range(161)] if len(gaps_t073) >= 6 else []

    return {
        "n_gaps_t1": len(gaps_t1),
        "n_gaps_t073": len(gaps_t073),
        "lattice_class": lattice_class,
        "base_freq": base_freq,
        "dyadic_t1": dyadic_t1,
        "dyadic_t073": dyadic_t073,
        "peak_t1_in_4_20": {"f": best_f_t1, "coherence": best_c_t1},
        "blind_t073_recovery": {
            "recovered_T": recovered_t_from_073,
            "coherence": recovered_t_coherence,
            "peak_f": peak_f_073,
            "temp_scaled_single_call": temp_scaling_detected_single_call,
        },
        "sample_gaps_t1": gaps_t1[:8],
        "sample_gaps_t073": gaps_t073[:8],
        "spectrum_4_20_t1": spec_t1,
        "spectrum_4_20_t073": spec_t073,
    }


def probe_target(
    model: str,
    tag: str | None,
    provider: str,
    quant: str,
    is_closed: bool,
    spend_lock: threading.Lock,
    spend: list[float],
    budget: float,
) -> dict:
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag or "default", "skipped": "budget"}
    cost = 0.0
    s_t1 = []
    s_t073 = []
    for p in PROMPTS:
        r1 = _call_lp(model, tag, p, 1.0)
        cost += r1.get("cost", 0.0)
        s_t1.append(r1)
        r2 = _call_lp(model, tag, p, TEST_TEMP)
        cost += r2.get("cost", 0.0)
        s_t073.append(r2)
    with spend_lock:
        spend[0] += cost

    g1 = extract_gaps(s_t1)
    g2 = extract_gaps(s_t073)
    cryst = analyze_crystallography(g1, g2)
    return {
        "model": model,
        "tag": tag or "default",
        "provider": provider,
        "quant": quant,
        "is_closed": is_closed,
        "cost": round(cost, 6),
        "ok_t1": sum(int(x.get("ok", False)) for x in s_t1),
        "ok_t073": sum(int(x.get("ok", False)) for x in s_t073),
        "crystallography": cryst,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.08)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="experiments/results/logit_crystallography.json")
    args = ap.parse_args()

    cap_path = Path("experiments/results/top_logprobs_cap_audit.json")
    eligible = set()
    if cap_path.exists():
        for r in json.loads(cap_path.read_text()).get("results", []):
            if str(r.get("status", "")).startswith("FULL_K_20"):
                eligible.add((r["model"], r["tag"]))

    tasks = []
    # 1. Closed frontier models (probe each logprob-supporting provider separately!)
    for m in CLOSED_MODELS:
        try:
            eps = openrouter.endpoints(m)
            lp_eps = [e for e in eps if "logprobs" in (e.get("supported_parameters") or [])]
            for ep in lp_eps:
                tasks.append((m, openrouter.endpoint_tag(ep), ep.get("provider_name") or "", ep.get("quantization") or "unknown", True))
        except Exception as e:
            print(f"  skip {m}: {e}")

    # 2. Open-weight models
    for m in OPEN_MODELS:
        for ep in openrouter.endpoints(m):
            tag = openrouter.endpoint_tag(ep)
            if "llama-3.3" in m:
                if "logprobs" in (ep.get("supported_parameters") or []):
                    tasks.append((m, tag, ep.get("provider_name") or "", ep.get("quantization") or "unknown", False))
            elif (m, tag) in eligible:
                tasks.append((m, tag, ep.get("provider_name") or "", ep.get("quantization") or "unknown", False))

    print(f"X-raying {len(tasks)} live endpoints (closed + open) at T=1.0 and T={TEST_TEMP} (budget=${args.budget_usd:.2f})...")
    u0 = openrouter.usage_usd()
    spend_lock = threading.Lock()
    spend = [0.0]

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(probe_target, *t, spend_lock, spend, args.budget_usd) for t in tasks]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if not r.get("skipped"):
                c = r["crystallography"]
                bt = c["blind_t073_recovery"]
                d = c["dyadic_t1"]
                print(
                    f"  {r['model']:34s} {r['tag']:22s} class={c['lattice_class']:17s} "
                    f"C(8)={d['8']:+.2f} C(16)={d['16']:+.2f} C(128)={d['128']:+.2f} "
                    f"blind_T={str(bt['recovered_T']):6s} (C={bt['coherence']})",
                    flush=True,
                )

    results.sort(key=lambda r: (not r["is_closed"], r["model"], r["tag"]))
    u1 = openrouter.usage_usd()

    out_obj = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_temperature": TEST_TEMP,
        "total_endpoints": len(results),
        "spend_reported_usd": round(spend[0], 6),
        "spend_key_delta_usd": round((u1 - u0) if (u0 is not None and u1 is not None) else spend[0], 6),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\nWrote {args.out} (spend=${spend[0]:.5f}, key_delta=${out_obj['spend_key_delta_usd']:.5f})")

    print("\n=== SINGLE-CALL BLIND TEMPERATURE RECOVERY AT T=0.73 ===")
    for r in results:
        if r.get("skipped"):
            continue
        bt = r["crystallography"]["blind_t073_recovery"]
        if bt["temp_scaled_single_call"]:
            print(f"  CAUGHT! {r['model']:32s} {r['tag']:22s} -> recovered T = {bt['recovered_T']:.4f} (true={TEST_TEMP}, C={bt['coherence']:.3f})")


if __name__ == "__main__":
    main()
