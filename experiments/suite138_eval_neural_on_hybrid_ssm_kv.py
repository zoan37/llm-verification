#!/usr/bin/env python3
"""Evaluate shipped zero-PyTorch Axial2D v2 (212 KiB), Axial2D v3 (394 KiB), and 0-parameter
smoothed-tie conformal `mean_regret` ZERO-SHOT on Suite 138's high-power Hybrid Mamba-2 SSM
+ Attention KV-Cache (`fp8_e4m3`) + True `.mixer.A` Decay-Matrix Forensics across short (`~50` tok),
medium (`~2.2k` tok), and long (`~6.0k` tok) contexts!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from llmverify.metrics import RefStep
from llmverify.neural import (
    Axial2DScaleTxNumpy,
    MultiPowerConformalEProcess,
    extract_span_raw120,
    fit_sku_scale,
    smoothed_conformal_p,
)


def auroc_np(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def traces_to_spans(traces: List[Dict[str, Any]], *, bucket: str = "all", span_len: int = 16) -> tuple[np.ndarray, np.ndarray]:
    spans, regs = [], []
    for tr in traces:
        if bucket != "all" and tr.get("bucket") != bucket:
            continue
        gids = tr["gen_ids"]
        w_lps = tr["worker_top20"]
        r_lps = tr["ref_top20"]
        r_vec = tr["regrets"]
        n = min(len(gids), len(w_lps), len(r_lps), len(r_vec))
        for s in range(0, n - span_len + 1, span_len):
            w_slice = [[(int(t), float(lp)) for t, lp in w_lps[i]] for i in range(s, s + span_len)]
            r_steps = []
            ok = True
            for i in range(s, s + span_len):
                r_top = [(int(t), float(lp)) for t, lp in r_lps[i]]
                if not r_top:
                    ok = False
                    break
                rmap = dict(r_top)
                top1_lp = r_top[0][1]
                tid = int(gids[i])
                tok_lp = rmap.get(tid, r_top[-1][1] - 1.0)
                r_steps.append(RefStep(top=r_top, lp=tok_lp, lp_t=tok_lp, entropy=0.0, m2=0.0, mass_above=0.0, tail_mass=0.0, rank=0, lp_max=top1_lp))
            if ok:
                spans.append(extract_span_raw120(w_slice, r_steps, span_len=span_len))
                regs.append(float(np.mean(r_vec[s:s + span_len])))
    if not spans:
        return np.zeros((0, span_len, 120), dtype=np.float32), np.zeros((0,), dtype=np.float64)
    return np.stack(spans, axis=0), np.asarray(regs, dtype=np.float64)


def bootstrap_catch(cal_scores: np.ndarray, test_scores: np.ndarray, *, n_streams: int = 80, max_spans: int = 80, seed: int = 138) -> Dict[str, Any]:
    cal_sorted = np.sort(np.asarray(cal_scores, dtype=np.float64))
    rng = np.random.default_rng(seed)
    n_cross = 0
    toks = []
    for _ in range(n_streams):
        ep = MultiPowerConformalEProcess()
        idxs = rng.integers(0, len(test_scores), size=max_spans)
        hit = None
        for step, idx in enumerate(idxs, 1):
            p = smoothed_conformal_p(float(test_scores[idx]), cal_sorted, smooth_ties=True, rng=rng)
            if ep.update(1.0 - p) >= 1000.0:
                hit = step * 16
                break
        if hit is not None:
            n_cross += 1
            toks.append(hit)
    return {"catch_pct": round(100.0 * n_cross / n_streams, 2), "med_tok": int(np.median(toks)) if toks else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "suite138_neural_zero_shot_hybrid_ssm_kv.json")
    args = ap.parse_args()

    data = json.loads(args.traces.read_text())
    ax2 = Axial2DScaleTxNumpy(version="v2")
    ax3 = Axial2DScaleTxNumpy(version="v3")
    out: Dict[str, Any] = {"suite": "suite138_neural_zero_shot_hybrid_ssm_kv", "model": data["model"], "buckets": {}}

    for bkt in ("all", "short_50", "med_2k", "long_6k"):
        cal_raw, cal_reg = traces_to_spans(data["arms"]["clean_fp32_ref"], bucket=bkt)
        sku = fit_sku_scale(cal_raw)
        cal_v2 = ax2.anomaly_score(cal_raw, sku)
        cal_v3 = ax3.anomaly_score(cal_raw, sku)
        print(f"\n=== Zero-Shot Hybrid Mamba-2 SSM + KV Forensics [{bkt}] (n_cal={len(cal_raw)} spans) ===")
        bres: Dict[str, Any] = {"n_cal_spans": int(len(cal_raw)), "arms": {}}
        for arm, trs in data["arms"].items():
            if arm == "clean_fp32_ref":
                continue
            raw, reg = traces_to_spans(trs, bucket=bkt)
            s_v2 = ax2.anomaly_score(raw, sku)
            s_v3 = ax3.anomaly_score(raw, sku)
            r2 = {"auroc": round(auroc_np(s_v2, cal_v2), 4), **bootstrap_catch(cal_v2, s_v2)}
            r3 = {"auroc": round(auroc_np(s_v3, cal_v3), 4), **bootstrap_catch(cal_v3, s_v3)}
            rr = {"auroc": round(auroc_np(reg, cal_reg), 4), **bootstrap_catch(cal_reg, reg)}
            bres["arms"][arm] = {"n_spans": int(len(raw)), "axial2d_v2": r2, "axial2d_v3": r3, "smoothed_regret": rr}
            print(
                f"  {arm:24s} (n={len(raw):3d}): v2={r2['auroc']:.4f}({r2['catch_pct']:5.1f}%@{str(r2['med_tok']):>4s}t) | "
                f"v3={r3['auroc']:.4f}({r3['catch_pct']:5.1f}%@{str(r3['med_tok']):>4s}t) | "
                f"SmReg={rr['auroc']:.4f}({rr['catch_pct']:5.1f}%@{str(rr['med_tok']):>4s}t)"
            )
        out["buckets"][bkt] = bres

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
