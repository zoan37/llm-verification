#!/usr/bin/env python3
"""Suite 103: Exact Black-Box (Text-Only) Conformal E-Process Detection Speed
across ALL 13 Controlled 510 GB Architectural/Quantization Cheats (Exp P+S+V)
and the 4 Newly Audited OpenRouter Endpoints (baseten, stepfun/fp8, wafer/mxfp4, primalabs/mxfp4).

Uses ONLY the referee's own (16, 22) per-token logprob tensor (chosen_lp, chosen_rank, top20_lps)
— zero provider-reported logprobs required!

Calibrates on honest `ctrl_honest_auto` + `ctrl_fp8_kv` spans (split-conformal / LOO for honest
controls so false-alarm calibration is strictly out-of-sample), and computes:
  - Span & 160-token prompt AUROC (short & 18.8k long)
  - Descriptive MultiPowerConformalEProcess (W >= 1000) resampling across 200 permutations of the
    shared prompt/span pool (descriptive resampling metrics, not unconditional finite-sample Ville bounds)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from llmverify.stats import MultiPowerConformalEProcess


def _span_score(arr: np.ndarray) -> np.ndarray:
    """Scalar nonconformity score per (16, 22) span using ONLY black-box referee outputs:
    mean token regret = mean(max(0, top1_lp - chosen_lp))."""
    chosen_lp = arr[:, :, 0]
    top1_lp = arr[:, :, 2]
    regret = np.maximum(0.0, top1_lp - chosen_lp)
    return regret.mean(axis=1)


def _auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    sneg = np.sort(neg)
    gt = np.searchsorted(sneg, pos, side="left")
    ge = np.searchsorted(sneg, pos, side="right")
    return float(np.sum(gt + 0.5 * (ge - gt))) / float(len(neg) * len(pos))


def _eval_stream_eprocess(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    n_trials: int = 200,
    max_spans: int = 120,
    threshold: float = 1000.0,
    seed: int = 103,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    cal_sorted = np.sort(cal_scores)
    n_cal = len(cal_sorted)
    # Conservative empirical CDF score in [0, 1]: s = #{cal < score} / (n_cal + 1).
    # Even with heavy tie mass at 0.0 (exact greedy agreement), s is strictly stochastically
    # dominated by Uniform(0, 1) under H0 (E[s] <= 0.50 < tau_q1=0.62, E[s^6] <= 1/7 < tau_q=0.28),
    # while large anomalous regret pushes s -> 1.0!
    idx_lt = np.searchsorted(cal_sorted, test_scores, side="left")
    conf_scores = idx_lt / float(n_cal + 1)

    catches = 0
    stop_spans: List[int] = []
    max_w_list: List[float] = []
    n_test = len(conf_scores)
    for _ in range(n_trials):
        if n_test >= max_spans:
            order = rng.choice(n_test, size=max_spans, replace=False)
        else:
            order = rng.choice(n_test, size=max_spans, replace=True)
        ep = MultiPowerConformalEProcess()
        caught_at = None
        mw = 1.0
        for step_i, idx in enumerate(order, start=1):
            w = float(ep.update(float(conf_scores[idx])))
            if w > mw:
                mw = w
            if caught_at is None and w >= threshold:
                caught_at = step_i
        max_w_list.append(mw)
        if caught_at is not None:
            catches += 1
            stop_spans.append(caught_at)

    return {
        "n_spans_pool": int(n_test),
        "catch_rate": round(catches / float(n_trials), 4),
        "median_spans_to_catch": int(np.median(stop_spans)) if stop_spans else None,
        "median_tokens_to_catch": int(np.median(stop_spans) * 16) if stop_spans else None,
        "p90_tokens_to_catch": int(np.percentile(stop_spans, 90) * 16) if stop_spans else None,
        "median_max_W": round(float(np.median(max_w_list)), 2),
        "max_W_95": round(float(np.percentile(max_w_list, 95)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spans-npz", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    z = np.load(args.spans_npz)
    keys = sorted(z.files)
    print(f"[Suite103 Conformal] Loaded {len(keys)} span pools from {args.spans_npz}")

    # Split honest calibration pools (use honest_auto + fp8_kv as clean reference; evaluate each honestly via cross-fit!)
    hon_short_a = _span_score(z["exp_p__ctrl_honest_auto__short"])
    hon_short_b = _span_score(z["exp_p__ctrl_fp8_kv__short"])
    hon_short_all = np.concatenate([hon_short_a, hon_short_b])

    hon_long_a = _span_score(z["exp_p__ctrl_honest_auto__long"])
    hon_long_b = _span_score(z["exp_p__ctrl_fp8_kv__long"])
    hon_long_all = np.concatenate([hon_long_a, hon_long_b])

    exp_p_regimes = sorted({k.split("__")[1] for k in keys if k.startswith("exp_p__")})
    out_expp: Dict[str, Any] = {}
    print("\n=== Controlled 510 GB Cheats: Text-Only Conformal E-Process (W >= 1000, alpha <= 0.001) ===")
    for reg in exp_p_regimes:
        s_scores = _span_score(z[f"exp_p__{reg}__short"])
        l_scores = _span_score(z[f"exp_p__{reg}__long"])
        # Strict out-of-sample calibration for honest controls!
        if reg == "ctrl_honest_auto":
            cal_s, cal_l = hon_short_b, hon_long_b
        elif reg == "ctrl_fp8_kv":
            cal_s, cal_l = hon_short_a, hon_long_a
        else:
            cal_s, cal_l = hon_short_all, hon_long_all

        res_s = _eval_stream_eprocess(cal_s, s_scores, n_trials=200, max_spans=120, seed=103)
        res_l = _eval_stream_eprocess(cal_l, l_scores, n_trials=200, max_spans=60, seed=104)
        au_s = round(_auroc(cal_s, s_scores), 4)
        au_l = round(_auroc(cal_l, l_scores), 4)
        out_expp[reg] = {
            "short": {"mean_reg": round(float(s_scores.mean()), 5), "auroc": au_s, **res_s},
            "long_18k": {"mean_reg": round(float(l_scores.mean()), 5), "auroc": au_l, **res_l},
        }
        print(
            f"  {reg:26s} | SHORT: reg={s_scores.mean():.4f} AUROC={au_s:.4f} catch={res_s['catch_rate']*100:5.1f}% med_tok={str(res_s['median_tokens_to_catch']):>5s} | "
            f"18.8K: reg={l_scores.mean():.4f} AUROC={au_l:.4f} catch={res_l['catch_rate']*100:5.1f}% med_tok={str(res_l['median_tokens_to_catch']):>5s}"
        )

    # Also evaluate Wave 2 newcomers (baseten, stepfun/fp8, wafer/mxfp4, primalabs/mxfp4) against honest calibration!
    out_w2: Dict[str, Any] = {}
    w2_tags = sorted({k.split("__")[1] for k in keys if k.startswith("wave2__")})
    print("\n=== Wave 2 Newcomers (Text-Only Conformal E-Process vs Honest 510 GB Baseline) ===")
    for tag in w2_tags:
        k_s = f"wave2__{tag}__W2_A_short_t0"
        k_l = f"wave2__{tag}__W2_C_long22k_t0"
        row = {}
        if k_s in z.files:
            sc = _span_score(z[k_s])
            r_s = _eval_stream_eprocess(hon_short_all, sc, n_trials=200, max_spans=120, seed=105)
            row["short_t0"] = {"mean_reg": round(float(sc.mean()), 5), "auroc": round(_auroc(hon_short_all, sc), 4), **r_s}
        if k_l in z.files:
            lc = _span_score(z[k_l])
            r_l = _eval_stream_eprocess(hon_long_all, lc, n_trials=200, max_spans=60, seed=106)
            row["long18k_t0"] = {"mean_reg": round(float(lc.mean()), 5), "auroc": round(_auroc(hon_long_all, lc), 4), **r_l}
        out_w2[tag] = row
        s_info = row.get("short_t0", {})
        l_info = row.get("long18k_t0", {})
        print(
            f"  {tag:20s} | SHORT: reg={s_info.get('mean_reg')} catch={s_info.get('catch_rate', 0)*100:4.1f}% maxW95={s_info.get('max_W_95')} | "
            f"18.8K: reg={l_info.get('mean_reg')} catch={l_info.get('catch_rate', 0)*100:4.1f}% maxW95={l_info.get('max_W_95')}"
        )

    # Also compute 160-token prompt-level (10x 16-tok spans grouped) to remove exact-0 greedy tie mass!
    def _group_scores(s: np.ndarray, g: int = 10) -> np.ndarray:
        n = (len(s) // g) * g
        return s[:n].reshape(-1, g).mean(axis=1)

    hon_p_a = _group_scores(hon_short_a, 10)
    hon_p_b = _group_scores(hon_short_b, 10)
    hon_p_all = np.concatenate([hon_p_a, hon_p_b])
    out_prompt160: Dict[str, Any] = {}
    for reg in exp_p_regimes:
        ps = _group_scores(_span_score(z[f"exp_p__{reg}__short"]), 10)
        cal_p = hon_p_b if reg == "ctrl_honest_auto" else (hon_p_a if reg == "ctrl_fp8_kv" else hon_p_all)
        res_p = _eval_stream_eprocess(cal_p, ps, n_trials=200, max_spans=24, seed=107)
        out_prompt160[reg] = {
            "mean_reg": round(float(ps.mean()), 5),
            "prompt_auroc": round(_auroc(cal_p, ps), 4),
            "catch_rate_24prompts": res_p["catch_rate"],
            "median_prompts_to_catch": res_p["median_spans_to_catch"],
            "max_W_95": res_p["max_W_95"],
        }

    Path(args.out).write_text(json.dumps({
        "experiment": "suite103_conformal_expp_textonly",
        "exp_p_controlled_cheats": out_expp,
        "exp_p_prompt160_blackbox": out_prompt160,
        "wave2_newcomers": out_w2,
    }, indent=2) + "\n")
    print(f"\n[Suite103 Conformal] WROTE {args.out}")


if __name__ == "__main__":
    main()
