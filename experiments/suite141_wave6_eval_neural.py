#!/usr/bin/env python3
"""Suite 141 Phase 3: Evaluate Shipped Zero-Shot Axial2D v2 (212 KiB), Axial2D v3 (394 KiB),
Smoothed-Tie Conformal `mean_regret` (`SmReg`), and 3-Channel `T=1.0` `TriFuse` (`BlackBox1D-Sample`
+ `ComboZ`) across ALL ~48 Wave 6 OpenRouter Endpoints scored on 2x B200!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from llmverify.metrics import RefStep
from llmverify.neural import (
    Axial2DScaleTxNumpy,
    BlackBox1DSampleTxNumpy,
    MultiPowerConformalEProcess,
    extract_span_raw120,
    fit_sku_scale,
    smoothed_conformal_p,
)


def auroc_np(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (len(pos) * len(neg)))


def route_to_spans(recs: List[Dict[str, Any]], span_len: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(raw120_spans, mean_regret_spans)` for a route."""
    raw_spans: List[np.ndarray] = []
    reg_spans: List[float] = []
    for r in recs:
        regs = r.get("regrets") or []
        for s in range(0, len(regs) - span_len + 1, span_len):
            reg_spans.append(float(np.mean(regs[s : s + span_len])))

        w_lps = r.get("worker_top20")
        r_lps = r.get("ref_top20")
        gids = r.get("gen_ids") or []
        if w_lps is None or r_lps is None:
            continue
        n = min(len(gids), len(w_lps), len(r_lps))
        for s in range(0, n - span_len + 1, span_len):
            w_slice = [[(int(t), float(lp)) for t, lp in w_lps[i]] for i in range(s, s + span_len)]
            r_steps: List[RefStep] = []
            ok = True
            for i in range(s, s + span_len):
                r_top = [(int(t), float(lp)) for t, lp in r_lps[i]]
                if not r_top or not w_slice[i - s]:
                    ok = False
                    break
                rmap = dict(r_top)
                top1_lp = r_top[0][1]
                tid = int(gids[i])
                tok_lp = rmap.get(tid, r_top[-1][1] - 1.0)
                r_steps.append(RefStep(top=r_top, lp=tok_lp, lp_t=tok_lp, entropy=0.0, m2=0.0, mass_above=0.0, tail_mass=0.0, rank=0, lp_max=top1_lp))
            if ok:
                raw_spans.append(extract_span_raw120(w_slice, r_steps, span_len=span_len))

    raw_arr = np.stack(raw_spans, axis=0) if raw_spans else np.zeros((0, span_len, 120), dtype=np.float32)
    reg_arr = np.asarray(reg_spans, dtype=np.float64)
    return raw_arr, reg_arr


def sequential_wealth(cal_scores: np.ndarray, test_scores: np.ndarray, seed: int = 141) -> Dict[str, Any]:
    """Run exact sequential MultiPowerConformalEProcess once over the actual route spans + 80-stream bootstrap."""
    if len(cal_scores) == 0 or len(test_scores) == 0:
        return {"wealth": 1.0, "flagged": False, "catch_pct": 0.0, "med_tok": None, "auroc": 0.5}
    cal_s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    rng = np.random.default_rng(seed)
    ep = MultiPowerConformalEProcess()
    first_tok = None
    for idx, x in enumerate(test_scores, 1):
        p = smoothed_conformal_p(float(x), cal_s, smooth_ties=True, rng=rng)
        w = ep.update(1.0 - p)
        if first_tok is None and w >= 1000.0:
            first_tok = idx * 16
    # 80-stream bootstrap over max 80 spans (1,280 tok)
    catches = 0
    ctoks = []
    for _ in range(80):
        ep_b = MultiPowerConformalEProcess()
        idxs = rng.integers(0, len(test_scores), size=80)
        for step, i in enumerate(idxs, 1):
            p = smoothed_conformal_p(float(test_scores[i]), cal_s, smooth_ties=True, rng=rng)
            if ep_b.update(1.0 - p) >= 1000.0:
                catches += 1
                ctoks.append(step * 16)
                break
    return {
        "wealth": float(min(ep.wealth, 1e18)),
        "flagged": bool(ep.wealth >= 1000.0),
        "first_flag_tok": first_tok,
        "catch_pct": round(100.0 * catches / 80.0, 1),
        "med_tok": int(np.median(ctoks)) if ctoks else None,
        "auroc": round(auroc_np(test_scores, cal_scores), 4),
    }


def raw6_seqs_to_windows(seqs: List[List[List[float]]], win_len: int = 64) -> np.ndarray:
    wins = []
    for seq in seqs:
        arr = np.asarray(seq, dtype=np.float32)
        for s in range(0, len(arr) - win_len + 1, win_len):
            wins.append(arr[s : s + win_len])
    return np.stack(wins, axis=0) if wins else np.zeros((0, win_len, 6), dtype=np.float32)


def combo_z(raw6: np.ndarray) -> np.ndarray:
    ce = np.clip(raw6[:, :, 1].astype(np.float64), -15.0, 15.0)
    vl = np.clip(raw6[:, :, 2].astype(np.float64), 0.0, 25.0)
    pit = np.clip(raw6[:, :, 3].astype(np.float64), 0.0, 1.0)
    th = np.clip(raw6[:, :, 4].astype(np.float64), 0.0, 1.0)
    tm = np.clip(raw6[:, :, 5].astype(np.float64), 0.0, 1.0)
    w_len = raw6.shape[1]
    ce_z = np.abs(ce.sum(axis=1) / np.sqrt(np.maximum(vl.sum(axis=1), 1.0)))
    pit_z = np.abs((pit - 0.5).sum(axis=1) / math.sqrt(w_len / 12.0))
    tail_var = np.maximum((tm * (1.0 - tm)).sum(axis=1), 0.25)
    tail_z = np.abs((th - tm).sum(axis=1) / np.sqrt(tail_var))
    return ce_z + pit_z + tail_z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    summary = json.loads(args.summary.read_text())
    traces = json.loads(args.traces.read_text())
    tr_t0 = traces["traces_t0"]

    ax2 = Axial2DScaleTxNumpy(version="v2")
    ax3 = Axial2DScaleTxNumpy(version="v3")

    # Calibrate on local_b200_clean1 (+ honest reference pool from clean1)
    cal_raw, cal_reg = route_to_spans(tr_t0["local_b200_clean1"])
    sku = fit_sku_scale(cal_raw)
    cal_v2 = ax2.anomaly_score(cal_raw, sku)
    cal_v3 = ax3.anomaly_score(cal_raw, sku)
    print(f"Calibrated on local_b200_clean1: {len(cal_raw)} Axial2D spans, {len(cal_reg)} SmReg spans")

    # Also build a realistic live-provider calibration pool using clean FP8 anchor (`local_b200_clean1` + `local_b200_clean2`)
    # so we test BOTH strict local-B200 calibration AND live-clean-peer calibration!
    cal2_raw, cal2_reg = route_to_spans(tr_t0["local_b200_clean2"])
    cal_pool_raw = np.concatenate([cal_raw, cal2_raw], axis=0)
    cal_pool_reg = np.concatenate([cal_reg, cal2_reg], axis=0)
    sku_pool = fit_sku_scale(cal_pool_raw)
    cal_pool_v2 = ax2.anomaly_score(cal_pool_raw, sku_pool)
    cal_pool_v3 = ax3.anomaly_score(cal_pool_raw, sku_pool)

    # Evaluate every T=0 route!
    t0_eval: Dict[str, Any] = {}
    print("\n=== WAVE 6 ZERO-SHOT NEURAL + SMREG VERIFICATION (sorted by mean_regret desc) ===")
    print(f"  {'Route':26s} {'Quant':8s} | {'Regret':>7s} | {'SmReg(AU/C%)':>13s} | {'AxV2(AU/C%)':>13s} | {'AxV3(AU/C%)':>13s} | {'Miss':>7s}")
    print("  " + "-" * 102)

    ordered = sorted(summary["summary_t0"].items(), key=lambda kv: -kv[1]["mean_regret"])
    for route, st in ordered:
        raw, reg = route_to_spans(tr_t0.get(route, []))
        # Use local_b200_clean1 for scoring local_b200_clean2 (disjoint!) and clean1+clean2 pool for all live routes!
        if route == "local_b200_clean1":
            continue
        elif route == "local_b200_clean2":
            c_reg, c_v2, c_v3, c_sku = cal_reg, cal_v2, cal_v3, sku
        else:
            c_reg, c_v2, c_v3, c_sku = cal_pool_reg, cal_pool_v2, cal_pool_v3, sku_pool

        r_sm = sequential_wealth(c_reg, reg, seed=141)
        r_v2 = sequential_wealth(c_v2, ax2.anomaly_score(raw, c_sku), seed=142) if len(raw) >= 16 else None
        r_v3 = sequential_wealth(c_v3, ax3.anomaly_score(raw, c_sku), seed=143) if len(raw) >= 16 else None
        t0_eval[route] = {
            **st,
            "n_spans_reg": int(len(reg)),
            "n_spans_coop": int(len(raw)),
            "smreg": r_sm,
            "axial2d_v2": r_v2,
            "axial2d_v3": r_v3,
        }
        f_sm = f"{r_sm['auroc']:.3f}/{r_sm['catch_pct']:5.1f}%"
        f_v2 = f"{r_v2['auroc']:.3f}/{r_v2['catch_pct']:5.1f}%" if r_v2 else "     n/a     "
        f_v3 = f"{r_v3['auroc']:.3f}/{r_v3['catch_pct']:5.1f}%" if r_v3 else "     n/a     "
        ms = f"{st['argmax_misses']}/{st['n_lp_tokens']}" if st["argmax_misses"] > 0 else "-"
        print(f"  {route:26s} {str(st['quant'])[:8]:8s} | {st['mean_regret']:7.5f} | {f_sm:>13s} | {f_v2:>13s} | {f_v3:>13s} | {ms:>7s}")

    # Evaluate T=1.0 spotlight routes with shipped 71.3 KiB INT8 BlackBox1D-Sample + 3-channel TriFuse!
    tr_t1 = traces.get("traces_t1_raw6", {})
    t1_eval: Dict[str, Any] = {}
    if "local_b200_t1_c1" in tr_t1:
        bb = BlackBox1DSampleTxNumpy()
        w_c1 = raw6_seqs_to_windows(tr_t1["local_b200_t1_c1"])
        w_c2 = raw6_seqs_to_windows(tr_t1.get("local_b200_t1_c2", []))
        w_pool = np.concatenate([w_c1, w_c2], axis=0) if len(w_c2) > 0 else w_c1
        s_c1 = bb.score_raw6(w_c1)
        cz_c1 = combo_z(w_c1)
        s_pool = bb.score_raw6(w_pool)
        cz_pool = combo_z(w_pool)

        print(f"\n=== WAVE 6 LIVE T=1.0 SPOTLIGHT (71.3 KiB BlackBox1D-Sample + 3-Channel TriFuse, n_cal={len(w_pool)} wins) ===")
        for route, seqs in sorted(tr_t1.items()):
            if route == "local_b200_t1_c1":
                continue
            wins = raw6_seqs_to_windows(seqs)
            if len(wins) == 0:
                continue
            s_r = bb.score_raw6(wins)
            cz_r = combo_z(wins)
            cb, cc = (s_c1, cz_c1) if route == "local_b200_t1_c2" else (s_pool, cz_pool)
            au_hi = round(auroc_np(s_r, cb), 4)
            au_lo = round(auroc_np(-s_r, -cb), 4)
            au_cz = round(auroc_np(cz_r, cc), 4)
            # 3-channel TriFuse wealth over actual windows
            rng = np.random.default_rng(141)
            ep_hi, ep_lo, ep_cz = MultiPowerConformalEProcess(), MultiPowerConformalEProcess(), MultiPowerConformalEProcess()
            c_hi_s, c_lo_s, c_cz_s = np.sort(cb), np.sort(-cb), np.sort(cc)
            for sv, cv in zip(s_r, cz_r):
                ep_hi.update(1.0 - smoothed_conformal_p(float(sv), c_hi_s, smooth_ties=True, rng=rng))
                ep_lo.update(1.0 - smoothed_conformal_p(float(-sv), c_lo_s, smooth_ties=True, rng=rng))
                ep_cz.update(1.0 - smoothed_conformal_p(float(cv), c_cz_s, smooth_ties=True, rng=rng))
            w_tri = (ep_hi.wealth + ep_lo.wealth + ep_cz.wealth) / 3.0
            t1_eval[route] = {
                **summary.get("summary_t1", {}).get(route, {}),
                "n_wins": int(len(wins)),
                "auroc_bb_hi": au_hi,
                "auroc_bb_lo": au_lo,
                "auroc_comboz": au_cz,
                "trifuse_wealth": round(float(min(w_tri, 1e12)), 2),
                "flagged": bool(w_tri >= 1000.0),
            }
            print(
                f"  {route:22s} (n={len(wins):2d}): ce_dev={t1_eval[route].get('mean_ce_dev',0):+.4f} "
                f"pit={t1_eval[route].get('mean_pit',0.5):.3f} | AU(hi/lo/CZ)={au_hi:.3f}/{au_lo:.3f}/{au_cz:.3f} | "
                f"TriFuse W={w_tri:8.1f} flag={w_tri >= 1000.0}"
            )

    out_obj = {
        "suite": "suite141_wave6_48ep_neural_and_b200_audit",
        "collected_utc": summary["collected_utc"],
        "scored_utc": summary["scored_utc"],
        "model": summary["model"],
        "n_routes_t0": len(t0_eval),
        "t0_results": t0_eval,
        "t1_results": t1_eval,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved full Wave 6 audit -> {args.out}")


if __name__ == "__main__":
    main()
