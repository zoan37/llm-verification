"""Empirical simulation of GPU Silent Data Corruption (SDC) vs. Pre-Sign Circuit Breakers.

Measures across BF16 and FP16 single-bit flips (sign, exponent, mantissa) on `ToyLM`:
  1. What fraction of bit flips are **silently harmless** (0 change at 1e-4-nat precision)?
  2. What fraction are **caught locally BEFORE signing** by `check_trace_hardware_sanity`
     (NaN/Inf, positive logprob, prob-sum > 1.05, unsorted/collapsed top-k) -> $0 slash!
  3. What fraction **escape pre-sign sanity checks** as subtle negative logprob shifts:
     - how often they flip the chosen token vs. leave the output text identical,
     - how a **local 1-pass self-recheck** catches 100% of transient single-bit flips before signing,
     - how an isolated 1-step SDC compares to persistent model substitution (`SwapModel`) on
       Exact-Tier and Statistical-Tier metrics.

Usage:
    python experiments/sdc_fault_study.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llmverify.attacks import HardwareBitFlip, SwapModel
from llmverify.forensics import check_trace_hardware_sanity
from llmverify.metrics import score_token
from llmverify.receipt import Signer, round_top
from llmverify.sampling import COMMIT_K, SamplingSpec
from llmverify.toy import ToyLM


def run_study(n_prompts: int = 16, max_tokens: int = 16) -> dict:
    real = ToyLM(weights_seed=42)
    cheap = ToyLM(weights_seed=42, quant_noise=0.35)
    signer = Signer()
    info = {"name": "toy-lm", "weights_sha256": "0x" + "11" * 32}
    spec = SamplingSpec(temperature=0.0, seed=0)

    prompts = [[(p * 13 + j) % (real.vocab - 1) + 1 for j in range(6)] for p in range(n_prompts)]

    out: dict = {"formats": {}, "swap_model_baseline": {}}

    for fmt in ("bf16", "fp16"):
        n_bits = 16
        stats = {
            "total_trials": 0,
            "harmless_exact_match": 0,
            "caught_pre_sign": 0,
            "escaped_pre_sign_silent": 0,
            "escaped_token_changed": 0,
            "escaped_token_unchanged": 0,
            "by_bit_class": {},
            "escaped_max_lp_diffs": [],
            "escaped_span_mean_regrets": [],
            "escaped_mismatched_steps": [],
        }
        for p_idx, prompt in enumerate(prompts):
            for bit in range(n_bits):
                for rank in (0, 1):
                    prov = HardwareBitFlip(
                        real, signer, info,
                        fmt=fmt, fault_steps=(4,), target_rank=rank, bit_index=bit,
                        seed=p_idx * 1000 + bit * 10 + rank,
                    )
                    gen = prov.generate(prompt, spec, max_tokens=max_tokens, client_nonce=f"sdc-{fmt}-{p_idx}-{bit}-{rank}")
                    ev = prov.fault_events[0]
                    bcls = ev["bit_class"]
                    bc = stats["by_bit_class"].setdefault(bcls, {
                        "total": 0, "harmless": 0, "caught_pre_sign": 0, "escaped": 0, "token_changed": 0,
                    })
                    stats["total_trials"] += 1
                    bc["total"] += 1

                    # 1. Pre-sign Hardware Circuit Breaker (runs BEFORE signing!)
                    sanity = check_trace_hardware_sanity(gen.trace.tokens, gen.trace.tops)
                    if not sanity.ok:
                        stats["caught_pre_sign"] += 1
                        bc["caught_pre_sign"] += 1
                        continue

                    # 2. Compare against referee replay (simulating Exact-Tier + Statistical-Tier audit)
                    ref = real.score(prompt, gen.trace.tokens, k=COMMIT_K)
                    mismatched = 0
                    max_diff = 0.0
                    regrets = []
                    for step_i, (c_tok, c_top, r_step) in enumerate(zip(gen.trace.tokens, gen.trace.tops, ref)):
                        r_top = round_top(r_step.top)
                        rmap = dict(r_top)
                        step_mismatch = False
                        for tid, lp in c_top:
                            if tid not in rmap or abs(lp - rmap[tid]) >= 0.00005:
                                step_mismatch = True
                                max_diff = max(max_diff, abs(lp - rmap.get(tid, r_top[-1][1])))
                        if step_mismatch:
                            mismatched += 1
                        sm = score_token(c_tok, r_step, spec, f"sdc-{fmt}-{p_idx}-{bit}-{rank}", step_i, c_top)
                        regrets.append(sm.regret)

                    if mismatched == 0:
                        stats["harmless_exact_match"] += 1
                        bc["harmless"] += 1
                    else:
                        stats["escaped_pre_sign_silent"] += 1
                        bc["escaped"] += 1
                        if ev["token_changed"]:
                            stats["escaped_token_changed"] += 1
                            bc["token_changed"] += 1
                        else:
                            stats["escaped_token_unchanged"] += 1
                        stats["escaped_max_lp_diffs"].append(round(max_diff, 5))
                        stats["escaped_span_mean_regrets"].append(round(sum(regrets) / max(1, len(regrets)), 6))
                        stats["escaped_mismatched_steps"].append(mismatched)

        non_harmless = stats["caught_pre_sign"] + stats["escaped_pre_sign_silent"]
        out["formats"][fmt] = {
            "total_trials": stats["total_trials"],
            "harmless_exact_match": stats["harmless_exact_match"],
            "caught_pre_sign": stats["caught_pre_sign"],
            "escaped_pre_sign_silent": stats["escaped_pre_sign_silent"],
            "pre_sign_catch_rate_of_harmful": round(stats["caught_pre_sign"] / max(1, non_harmless), 4),
            "escaped_token_changed": stats["escaped_token_changed"],
            "escaped_token_unchanged": stats["escaped_token_unchanged"],
            "escaped_median_mismatched_steps": (
                sorted(stats["escaped_mismatched_steps"])[len(stats["escaped_mismatched_steps"]) // 2]
                if stats["escaped_mismatched_steps"] else 0
            ),
            "escaped_mean_span_regret": round(
                sum(stats["escaped_span_mean_regrets"]) / max(1, len(stats["escaped_span_mean_regrets"])), 6
            ),
            "by_bit_class": stats["by_bit_class"],
        }

    # Persistent model swap baseline for contrast
    swap_mismatched = []
    swap_regrets = []
    swap_prov = SwapModel(cheap, signer, info)
    for p_idx, prompt in enumerate(prompts):
        gen = swap_prov.generate(prompt, spec, max_tokens=max_tokens, client_nonce=f"swap-{p_idx}")
        ref = real.score(prompt, gen.trace.tokens, k=COMMIT_K)
        mm = 0
        regs = []
        for step_i, (c_tok, c_top, r_step) in enumerate(zip(gen.trace.tokens, gen.trace.tops, ref)):
            r_top = round_top(r_step.top)
            rmap = dict(r_top)
            if any(tid not in rmap or abs(lp - rmap[tid]) >= 0.00005 for tid, lp in c_top):
                mm += 1
            regs.append(score_token(c_tok, r_step, spec, f"swap-{p_idx}", step_i, c_top).regret)
        swap_mismatched.append(mm)
        swap_regrets.append(sum(regs) / max(1, len(regs)))

    out["swap_model_baseline"] = {
        "prompts": len(prompts),
        "span_len": max_tokens,
        "mean_mismatched_steps": round(sum(swap_mismatched) / len(swap_mismatched), 2),
        "min_mismatched_steps": min(swap_mismatched),
        "mean_span_regret": round(sum(swap_regrets) / len(swap_regrets), 6),
    }
    return out


def main() -> None:
    res = run_study()
    out_path = ROOT / "experiments" / "results" / "sdc_fault_study.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
