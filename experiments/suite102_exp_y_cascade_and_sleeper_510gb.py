#!/usr/bin/env python3
"""Suite 102 Experiment Y: 510 GB Frontier Adversarial Red-Team on Real 2x B200 Logprob Spans!

Tests two classic real-world cheating strategies at 510 GB scale using zero-shot `Axial2D v2` (212 KiB)
+ `SixWayVovkWangVerifier` + `MultiPowerConformalEProcess(changepoint=True)` on 1,968 real 16x20 B200 spans:
  Part 1 — Confident-Draft Cascade (`p_draft >= 0.80, 0.90, 0.95, 0.99`):
    A cheating host substitutes a cheaper/older checkpoint (`1017`) or `fp4` step ONLY when the draft
    model's top-1 probability >= tau_draft, falling back to real honest `1214` on uncertain tokens!
    Measures exact cheat-token fraction, spans-to-catch (W >= 1,000), and LOPO honest FA!
  Part 2 — Reputation-Farming Sleeper Attack (after 100 / 500 / 2,000 honest 1214 spans):
    Compares standard `MultiPowerConformalEProcess(changepoint=False)` vs `changepoint=True`
    (`ChangepointEProcess` with O(log t) heavy-tailed start-time prior) when a host farms
    reputation honestly and then silently degrades!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from llmverify.metrics import RefStep
from llmverify.neural import (
    Axial2DScaleTxNumpy,
    EnvelopeConformalCalibrator,
    RankDisplacementCalibrator,
    SpanCoherentDiffCalibrator,
    TailJaccardCalibrator,
    extract_span_raw120,
)
from llmverify.stats import MultiPowerConformalEProcess

CLEAN_EPS = [
    "1214:deepseek",
    "1214:cloudflare",
    "1214:parasail/fp8",
    "1214:primeintellect",
    "1214:makora/fp8",
    "1214:modal",
    "1214:cohere/fp8",
    "1214:inferact-vllm",
    "1214:pareto-inference/fp8",
    "1214:particle-ai/us",
]


def _spans_to_raw120(spans: List[dict]) -> np.ndarray:
    out = []
    for sp in spans:
        steps = sp["steps"]
        w_tops = [[(int(t), float(lp)) for t, lp in st["prov_top"]] for st in steps]
        r_steps = [
            RefStep(top=[(int(t), float(lp)) for t, lp in st["ref_top"]], lp=float(st["ref_lp"]))
            for st in steps
        ]
        out.append(extract_span_raw120(w_tops, r_steps, span_len=16))
    return np.stack(out, axis=0)


def _step_top1_prob(raw120_step: np.ndarray) -> float:
    # Channel 0 is w_lp / 10.0 at rank 0
    w_lp0 = float(raw120_step[0]) * 10.0
    return math.exp(min(0.0, w_lp0))


def _make_cascade_spans(hon_spans: np.ndarray, draft_spans: np.ndarray, p_thresh: float, n_out: int, rng) -> Tuple[np.ndarray, float]:
    """Construct n_out 16-token spans where each token uses draft iff draft top-1 prob >= p_thresh."""
    hon_steps = hon_spans.reshape(-1, 120)
    dr_steps = draft_spans.reshape(-1, 120)
    dr_p0 = np.array([_step_top1_prob(s) for s in dr_steps])
    high_idx = np.where(dr_p0 >= p_thresh)[0]
    frac_draft = float(len(high_idx)) / float(len(dr_steps))
    out = np.zeros((n_out, 16, 120), dtype=np.float32)
    h_idx = rng.integers(0, len(hon_steps), size=(n_out, 16))
    for i in range(n_out):
        for t in range(16):
            if rng.random() < frac_draft and len(high_idx) > 0:
                out[i, t] = dr_steps[rng.choice(high_idx)]
            else:
                out[i, t] = hon_steps[h_idx[i, t]]
    return out, frac_draft


def _run_4way_from_c(c4: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], *, changepoint: bool, threshold: float = 1000.0) -> Tuple[int, float]:
    c_tx, c_rs, c_tj, c_sc = c4
    eps = [MultiPowerConformalEProcess(changepoint=changepoint) for _ in range(4)]
    max_w = 1.0
    hit = -1
    for i in range(len(c_tx)):
        ws = [
            eps[0].update(float(c_tx[i])),
            eps[1].update(float(c_rs[i])),
            eps[2].update(float(c_tj[i])),
            eps[3].update(float(c_sc[i])),
        ]
        w4 = sum(ws) / 4.0
        if w4 > max_w:
            max_w = w4
        if hit < 0 and w4 >= threshold:
            hit = i + 1
    return hit, max_w


def _score_4way(cals, spans: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tx_cal, rs_cal, tj_cal, sc_cal = cals
    _, c_tx = tx_cal.score_raw120(spans)
    _, c_rs = rs_cal.score_raw120(spans)
    _, c_tj = tj_cal.score_raw120(spans)
    _, c_sc = sc_cal.score_raw120(spans)
    return c_tx, c_rs, c_tj, c_sc


def _run_4way_conformal(cals, spans: np.ndarray, *, changepoint: bool, threshold: float = 1000.0) -> Tuple[int, float]:
    """4-way conformal-only Vovk-Wang martingale (Axial2D v2 + rshift + tail_jaccard + span_coherent_diff)."""
    return _run_4way_from_c(_score_4way(cals, spans), changepoint=changepoint, threshold=threshold)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spans", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.spans).read_text())
    ep_raw = {k: _spans_to_raw120(v) for k, v in data.items()}
    ax = Axial2DScaleTxNumpy()
    rng = np.random.default_rng(20261215)

    # Split 10 clean 1214 endpoints: 6 calibration regimes, 4 strictly held-out honest test endpoints!
    cal_eps = CLEAN_EPS[:6]
    test_eps = CLEAN_EPS[6:]
    cal_dict = {e: ep_raw[e] for e in cal_eps}
    test_hon = np.concatenate([ep_raw[e] for e in test_eps], axis=0)
    draft_1017 = np.concatenate([ep_raw["1017:cohere/fp8"], ep_raw["1017:coreweave/fp8"], ep_raw["1017:nebius/fp4"]], axis=0)
    draft_fp4 = np.concatenate([ep_raw["1214:relace/fp4"], ep_raw["1214:relace/prime"]], axis=0)

    cals = (
        EnvelopeConformalCalibrator(ax, cal_dict),
        RankDisplacementCalibrator(cal_dict, eps_zero=ax.eps_zero),
        TailJaccardCalibrator(cal_dict, eps_zero=ax.eps_zero),
        SpanCoherentDiffCalibrator(cal_dict, eps_zero=ax.eps_zero),
    )

    # Precompute 4-way conformal scores ONCE on unique pools (100x faster!)
    c_hon = _score_4way(cals, test_hon)
    c_1017 = _score_4way(cals, draft_1017)
    c_fp4 = _score_4way(cals, draft_fp4)

    def _slice_c(c4, idxs):
        return tuple(a[idxs] for a in c4)

    def _concat_c(a4, b4):
        return tuple(np.concatenate([x, y], axis=0) for x, y in zip(a4, b4))

    # 0. Verify 0 false alarms on held-out honest endpoints (500 shuffled streams of 200 spans each!)
    hon_fa_std, hon_max_std = 0, 1.0
    hon_fa_cp, hon_max_cp = 0, 1.0
    for _ in range(500):
        idx = rng.integers(0, len(test_hon), size=200)
        st_c = _slice_c(c_hon, idx)
        h1, w1 = _run_4way_from_c(st_c, changepoint=False)
        h2, w2 = _run_4way_from_c(st_c, changepoint=True)
        hon_fa_std += int(h1 > 0)
        hon_fa_cp += int(h2 > 0)
        hon_max_std = max(hon_max_std, w1)
        hon_max_cp = max(hon_max_cp, w2)

    print(f"[Exp Y] Held-out honest (500 x 200 spans = 100k spans!): std FA={hon_fa_std}/500 (maxW={hon_max_std:.2f}) | cp FA={hon_fa_cp}/500 (maxW={hon_max_cp:.2f})", flush=True)

    # Part 1: Confident-Draft Cascade (1017 draft & fp4 draft at p >= 0.80, 0.90, 0.95, 0.99)
    cascade_res = {}
    for dname, dpool in (("draft_1017", draft_1017), ("draft_fp4", draft_fp4)):
        for p_thr in (0.80, 0.90, 0.95, 0.99):
            # Score one pool of 400 cascade spans once, then sample 50 streams of 250 spans!
            pool_sp, frac = _make_cascade_spans(test_hon, dpool, p_thr, 400, rng)
            pool_c = _score_4way(cals, pool_sp)
            hits = []
            for _ in range(50):
                idx = rng.integers(0, len(pool_sp), size=250)
                h, _ = _run_4way_from_c(_slice_c(pool_c, idx), changepoint=False)
                if h > 0:
                    hits.append(h)
            key = f"{dname}_p{int(p_thr*100)}"
            cascade_res[key] = {
                "draft_source": dname,
                "p_threshold": p_thr,
                "draft_token_frac": round(float(frac), 4),
                "catch_rate_250sp": round(len(hits) / 50.0, 4),
                "median_spans_to_catch": int(np.median(hits)) if hits else None,
                "median_tokens_to_catch": int(np.median(hits) * 16) if hits else None,
            }
            r = cascade_res[key]
            print(
                f"  [Cascade {key:16s}] draft_frac={r['draft_token_frac']*100:5.1f}% | "
                f"caught={r['catch_rate_250sp']*100:5.1f}% | med_spans={r['median_spans_to_catch']} ({r['median_tokens_to_catch']} tok)",
                flush=True,
            )

    # Part 2: Reputation-Farming Sleeper Attack (honest prefix of N in [100, 500, 2000] spans, then switch!)
    sleeper_res = {}
    for atk_name, ac4 in (("switch_to_1017", c_1017), ("switch_to_fp4", c_fp4)):
        n_a = len(ac4[0])
        for n_hon in (100, 500, 2000):
            std_delays, cp_delays = [], []
            for _ in range(50):
                hon_pfx = _slice_c(c_hon, rng.integers(0, len(test_hon), size=n_hon))
                cht_sfx = _slice_c(ac4, rng.integers(0, n_a, size=200))
                stream_c = _concat_c(hon_pfx, cht_sfx)
                h_std, _ = _run_4way_from_c(stream_c, changepoint=False)
                h_cp, _ = _run_4way_from_c(stream_c, changepoint=True)
                if h_std > n_hon:
                    std_delays.append(h_std - n_hon)
                if h_cp > n_hon:
                    cp_delays.append(h_cp - n_hon)
            key = f"{atk_name}_after_{n_hon}hon"
            sleeper_res[key] = {
                "attack": atk_name,
                "honest_prefix_spans": n_hon,
                "honest_prefix_tokens": n_hon * 16,
                "std_caught_rate": round(len(std_delays) / 50.0, 4),
                "std_median_delay_spans": int(np.median(std_delays)) if std_delays else None,
                "cp_caught_rate": round(len(cp_delays) / 50.0, 4),
                "cp_median_delay_spans": int(np.median(cp_delays)) if cp_delays else None,
                "cp_median_delay_tokens": int(np.median(cp_delays) * 16) if cp_delays else None,
            }
            r = sleeper_res[key]
            print(
                f"  [Sleeper {key:28s}] std: {r['std_caught_rate']*100:5.1f}% (delay={r['std_median_delay_spans']} sp) | "
                f"Changepoint: {r['cp_caught_rate']*100:5.1f}% (delay={r['cp_median_delay_spans']} sp = {r['cp_median_delay_tokens']} tok!)",
                flush=True,
            )

    out_obj = {
        "experiment": "suite102_exp_y_cascade_and_sleeper_510gb",
        "verifier": "4-Way Conformal-Only (Axial2D v2 + rshift + tail_jaccard + span_coherent_diff)",
        "heldout_honest_check": {
            "n_streams": 500, "spans_per_stream": 200,
            "std_fa": hon_fa_std, "std_max_wealth": round(hon_max_std, 3),
            "cp_fa": hon_fa_cp, "cp_max_wealth": round(hon_max_cp, 3),
        },
        "part1_confident_draft_cascade": cascade_res,
        "part2_reputation_farming_sleeper": sleeper_res,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"[Exp Y] WROTE {args.out}")


if __name__ == "__main__":
    main()
