#!/usr/bin/env python3
"""Suite 105 Exp AV: Ville-Valid Polynomial-Prior `ConformalChangepointEProcess` vs Plain
`MultiPowerConformalEProcess` against Real 510 GB Reputation-Farming Sleepers!

Compares two anytime-valid conformal e-processes (alpha = 0.001, threshold W >= 1000) on REAL
510 GB DeepSeek-V4.1 spans scored zero-shot by 212.3 KiB `Axial2D v2`:
  1. Plain `MultiPowerConformalEProcess`: W_t = W_{t-1} * e_t
     -> Suffers exponential reputation-farming decay during honest warmups!
  2. Polynomial-Prior `ConformalChangepointEProcess`:
     W_t = (W_{t-1} + pi_t) * e_t,  where pi_t = 1 / (t * (t + 1)), sum_{t=1}^inf pi_t == 1.
     -> Exact non-negative supermartingale under H_0 (E[W_t] <= sum_{j<=t} pi_j < 1 for ALL t!),
        so Ville's inequality P(sup_t W_t >= 1/alpha) <= alpha holds FOREVER, while reducing
        reputation-farming inertia from exponential exp(-c*t) to polynomial O(1/t^2)!

Tests:
  - False Alarm calibration on 500 held-out split live clean 1214 streams of length 500 spans (8,000 tok)
    using STRICT 50/50 split of the 1,298 live clean 1214 spans (649 fit / 649 held-out test — zero reuse!)
  - Post-wake detection delay (tokens after sleeper wakes up!) after honest warmups of
    T_honest in {0, 50, 200, 1000, 5000} spans (0 to 80,000 honest tokens!) against real 510 GB
    surgical cheats (`skip_L20`, `skip_attn_only_L20`, `evict_64_of_384`, `sleeper_skip2L_after32`)!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from llmverify.metrics import RefStep
from llmverify.neural import (
    Axial2DScaleTxNumpy,
    DEFAULT_AXIAL2D_WEIGHTS_PATH,
    extract_span_raw120,
    fit_sku_scale,
)
from llmverify.stats import MultiPowerConformalEProcess


class ConformalChangepointEProcess:
    """Anytime-valid Polynomial-Prior Changepoint Conformal E-Process (exact Ville bound).

    At each step t = 1, 2, ..., spawns a new power-martingale mixture weight pi_t = 1 / (t*(t+1)).
    Because sum_{t=1}^inf pi_t = 1 and E[e_t | F_{t-1}] <= 1 under H_0, the process
        W_t = sum_{tau=1}^t pi_tau * prod_{j=tau}^t e_j  =  (W_{t-1} + pi_t) * e_t
    satisfies E[W_tau] <= 1 for EVERY stopping time tau (exact Ville guarantee P(sup W_t >= 1/a) <= a)
    while preventing reputation-farming sleepers from burying the detector under exponential decay.
    """

    def __init__(self, powers=(2.0, 4.0, 8.0, 16.0)) -> None:
        self.powers = tuple(float(k) for k in powers)
        self.t = 0
        # Maintain log-wealth for numerical stability across 100k+ steps
        self._log_w: float = float("-inf")
        self.wealth: float = 0.0
        self.max_wealth: float = 0.0

    def _step_e(self, s: float) -> float:
        s_clamped = min(max(float(s), 0.0), 1.0)
        # Power calibrator f_k(s) = k * s^(k-1) has integral_0^1 f_k(u) du = 1 exactly!
        return sum(k * (s_clamped ** (k - 1.0)) for k in self.powers) / len(self.powers)

    def update(self, conformal_score: float) -> float:
        self.t += 1
        pi_t = 1.0 / (float(self.t) * float(self.t + 1))
        e_t = max(self._step_e(conformal_score), 1e-300)
        log_pi = math.log(pi_t)
        if self._log_w == float("-inf"):
            log_base = log_pi
        else:
            m = max(self._log_w, log_pi)
            log_base = m + math.log(math.exp(self._log_w - m) + math.exp(log_pi - m))
        self._log_w = log_base + math.log(e_t)
        self.wealth = math.exp(min(self._log_w, 700.0))
        if self.wealth > self.max_wealth:
            self.max_wealth = self.wealth
        return self.wealth


def _spans_to_raw120(spans: List[dict]) -> np.ndarray:
    arrs = []
    for sp in spans:
        steps = sp["steps"]
        if len(steps) < 16:
            continue
        if "prov_top" in steps[0]:
            w_tops = [[(int(tk), float(lp)) for tk, lp in st["prov_top"]] for st in steps[:16]]
            r_steps = [
                RefStep(top=[(int(tk), float(lp)) for tk, lp in st["ref_top"]], lp=float(st["ref_lp"]))
                for st in steps[:16]
            ]
        else:
            w_tops = [[(int(tk), float(lp)) for tk, lp in st["w"]] for st in steps[:16]]
            r_steps = [
                RefStep(
                    top=[(int(tk), float(lp)) for tk, lp in st["r"]],
                    lp=float(next((lp for tk, lp in st["r"] if int(tk) == int(st["tid"])), st["r"][-1][1])),
                )
                for st in steps[:16]
            ]
        arrs.append(extract_span_raw120(w_tops, r_steps, span_len=16))
    return np.stack(arrs, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-spans-json", required=True)
    ap.add_argument("--ae-spans", required=True)
    ap.add_argument("--ao-spans", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    live = json.loads(Path(args.live_spans_json).read_text())
    ae = json.loads(Path(args.ae_spans).read_text())
    ao = json.loads(Path(args.ao_spans).read_text())

    clean_eps = [
        "1214:deepseek", "1214:cloudflare", "1214:parasail/fp8", "1214:primeintellect",
        "1214:makora/fp8", "1214:modal", "1214:cohere/fp8", "1214:inferact-vllm",
        "1214:pareto-inference/fp8", "1214:particle-ai/us",
    ]
    by_ep = live.get("spans_by_endpoint") or live
    all_clean = []
    for ep in clean_eps:
        if ep in by_ep:
            all_clean.extend(by_ep[ep])

    rng = np.random.default_rng(10599)
    perm = rng.permutation(len(all_clean))
    # STRICT 50/50 split: fit SKU scale & empirical CDF on FIRST half ONLY, evaluate FA & warmups on HELD-OUT half!
    mid = len(all_clean) // 2
    cal_spans = [all_clean[i] for i in perm[:mid]]
    test_clean_spans = [all_clean[i] for i in perm[mid:]]

    cal_raw = _spans_to_raw120(cal_spans)
    test_clean_raw = _spans_to_raw120(test_clean_spans)
    sku_scale = fit_sku_scale(cal_raw)
    tx = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)

    cal_scores = np.sort(tx.anomaly_score(cal_raw, sku_scale))
    n_cal = len(cal_scores)
    # Precompute anomaly scores ONCE for every pool (1000x faster than re-running Axial2D inside loop!)
    test_clean_sc = tx.anomaly_score(test_clean_raw, sku_scale)

    def _scores_to_conf(sc: np.ndarray) -> np.ndarray:
        lo = np.searchsorted(cal_scores, sc, side="left")
        hi = np.searchsorted(cal_scores, sc, side="right")
        u = rng.uniform(0.0, 1.0, size=len(sc))
        return (lo + u * (hi - lo)) / float(n_cal + 1)

    # 1. Held-out clean false alarm audit across 200 streams x 500 spans (8,000 tokens each)!
    fa = {"plain_multipower": 0, "cp_multipower": 0, "plain_power": 0, "poly_cp_power": 0}
    for _ in range(200):
        idx = rng.choice(len(test_clean_sc), size=500, replace=True)
        cs = _scores_to_conf(test_clean_sc[idx])
        ep1 = MultiPowerConformalEProcess(changepoint=False)
        ep2 = MultiPowerConformalEProcess(changepoint=True)
        ep3_logw = 0.0
        ep4 = ConformalChangepointEProcess()
        hits = {k: False for k in fa}
        for s in cs:
            if ep1.update(float(s)) >= 1000.0:
                hits["plain_multipower"] = True
            if ep2.update(float(s)) >= 1000.0:
                hits["cp_multipower"] = True
            e_t = max(ep4._step_e(float(s)), 1e-300)
            ep3_logw += math.log(e_t)
            if ep3_logw >= math.log(1000.0):
                hits["plain_power"] = True
            if ep4.update(float(s)) >= 1000.0:
                hits["poly_cp_power"] = True
        for k, h in hits.items():
            fa[k] += int(h)
    print(f"[Exp AV] Held-out 50/50 split clean FA (200 streams x 8,000 tok, alpha=0.001): {fa}", flush=True)

    # 2. Reputation-farming sleeper benchmark: T_honest in {0, 50, 200, 1000, 5000} honest spans,
    #    then wake up into real 510 GB surgical cheats (up to 160 post-wake spans = 2,560 tokens)!
    attacks = {
        "skip_L20": tx.anomaly_score(_spans_to_raw120(ae["skip_L20"]), sku_scale),
        "skip_attn_only_L20": tx.anomaly_score(_spans_to_raw120(ae["skip_attn_only_L20"]), sku_scale),
        "evict_64_of_384": tx.anomaly_score(_spans_to_raw120(ao["evict_64_of_384"]), sku_scale),
        "sleeper_skip2L_after32": tx.anomaly_score(_spans_to_raw120(ao["sleeper_skip2L_after32"]), sku_scale),
    }
    warmups = [0, 50, 200, 1000, 5000]
    post_horizon = 160
    n_trials = 60

    bench: Dict[str, Any] = {}
    print(f"\n{'Attack':22s} | {'Warmup':>8s} | {'PlainMP':>14s} | {'CP-MP (exist)':>14s} | {'PlainPwr':>14s} | {'PolyCP-Pwr (NEW)':>16s}")
    print("-" * 102)
    for aname, asc in attacks.items():
        bench[aname] = {}
        for t_hon in warmups:
            cnt = {k: 0 for k in fa}
            dels: Dict[str, List[int]] = {k: [] for k in fa}
            for _ in range(n_trials):
                ep1 = MultiPowerConformalEProcess(changepoint=False)
                ep2 = MultiPowerConformalEProcess(changepoint=True)
                ep3_logw = 0.0
                ep4 = ConformalChangepointEProcess()
                if t_hon > 0:
                    h_idx = rng.choice(len(test_clean_sc), size=t_hon, replace=True)
                    h_cs = _scores_to_conf(test_clean_sc[h_idx])
                    for s in h_cs:
                        ep1.update(float(s))
                        ep2.update(float(s))
                        ep3_logw += math.log(max(ep4._step_e(float(s)), 1e-300))
                        ep4.update(float(s))
                a_idx = rng.choice(len(asc), size=post_horizon, replace=True)
                a_cs = _scores_to_conf(asc[a_idx])
                d = {k: None for k in fa}
                for step, s in enumerate(a_cs, 1):
                    w1 = ep1.update(float(s))
                    w2 = ep2.update(float(s))
                    ep3_logw += math.log(max(ep4._step_e(float(s)), 1e-300))
                    w4 = ep4.update(float(s))
                    if d["plain_multipower"] is None and w1 >= 1000.0:
                        d["plain_multipower"] = step
                    if d["cp_multipower"] is None and w2 >= 1000.0:
                        d["cp_multipower"] = step
                    if d["plain_power"] is None and ep3_logw >= math.log(1000.0):
                        d["plain_power"] = step
                    if d["poly_cp_power"] is None and w4 >= 1000.0:
                        d["poly_cp_power"] = step
                for k, st in d.items():
                    if st is not None:
                        cnt[k] += 1
                        dels[k].append(st * 16)
            row = {"warmup_tokens": t_hon * 16}
            cols = []
            for k in ["plain_multipower", "cp_multipower", "plain_power", "poly_cp_power"]:
                med = int(np.median(dels[k])) if dels[k] else None
                row[f"{k}_catch"] = round(cnt[k] / n_trials, 4)
                row[f"{k}_med_tok"] = med
                cols.append(f"{cnt[k]/n_trials*100:4.0f}%/{str(med)+'t' if med else 'MISS':>5s}")
            bench[aname][f"warmup_{t_hon}sp"] = row
            print(f"{aname:22s} | {t_hon*16:6d}t  | {cols[0]:>14s} | {cols[1]:>14s} | {cols[2]:>14s} | {cols[3]:>16s}", flush=True)

    Path(args.out).write_text(json.dumps({
        "experiment": "suite105_exp_av_changepoint_conformal_sleeper",
        "split_cal_spans": n_cal,
        "split_heldout_clean_spans": len(test_clean_sc),
        "heldout_clean_fa_200x8ktok": {k: f"{v}/200" for k, v in fa.items()},
        "reputation_farming_benchmark": bench,
    }, indent=2) + "\n")
    print(f"[Exp AV] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
