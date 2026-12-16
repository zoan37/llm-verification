#!/usr/bin/env python3
"""Evaluate shipped zero-PyTorch Axial2D v2 (212 KiB), Axial2D v3 (394 KiB), and 0-parameter
smoothed-tie conformal `mean_regret` ZERO-SHOT on Suite 145's Sparse 256-Expert MoE + Gated DeltaNet
(`Qwen3.5-35B-A3B-Q4_K_M`, NVIDIA Blackwell GB10 CUDA referee + AMD Strix Halo Vulkan peer)!
"""
from __future__ import annotations

import argparse
import gzip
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


def bootstrap_catch(cal_scores: np.ndarray, test_scores: np.ndarray, *, n_streams: int = 80, max_spans: int = 80, seed: int = 145) -> Dict[str, Any]:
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


def load_traces(path: Path) -> Dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "suite145_neural_zero_shot_moe_deltanet.json")
    args = ap.parse_args()

    data = load_traces(args.traces)
    ax2 = Axial2DScaleTxNumpy(version="v2")
    ax3 = Axial2DScaleTxNumpy(version="v3")
    out: Dict[str, Any] = {
        "suite": "suite145_neural_zero_shot_moe_deltanet",
        "model": data["model"],
        "cal_arm": "clean_blackwell_ref",
        "buckets": {},
    }

    for bkt in ("all", "short_50", "med_2k", "long_5k"):
        cal_raw, cal_reg = traces_to_spans(data["arms"]["clean_blackwell_ref"], bucket=bkt)
        sku = fit_sku_scale(cal_raw)
        cal_v2 = ax2.anomaly_score(cal_raw, sku)
        cal_v3 = ax3.anomaly_score(cal_raw, sku)
        print(f"\n=== Zero-Shot Sparse MoE Gated DeltaNet (Blackwell CUDA vs AMD Vulkan) [{bkt}] (n_cal={len(cal_raw)} spans) ===")
        bres: Dict[str, Any] = {"n_cal_spans": int(len(cal_raw)), "arms": {}}
        for arm, trs in data["arms"].items():
            if arm == "clean_blackwell_ref":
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

    # Also test cross-silicon calibration: calibrating on AMD Vulkan peer (zero Blackwell bias!)
    out["cross_silicon_cal_amd"] = {}
    for bkt in ("all", "long_5k"):
        cal_raw, cal_reg = traces_to_spans(data["arms"]["clean_amd_vulkan"], bucket=bkt)
        sku = fit_sku_scale(cal_raw)
        cal_v2 = ax2.anomaly_score(cal_raw, sku)
        cal_v3 = ax3.anomaly_score(cal_raw, sku)
        print(f"\n=== Cross-Silicon Calibration (Cal=AMD Vulkan -> Test Blackwell Arms) [{bkt}] ===")
        bres = {}
        for arm in ("clean_blackwell_rep2", "clean_blackwell_ub128", "moe_attn_kv_q8_0", "moe_attn_kv_q4_0", "moe_sampler_reppen110", "moe_sampler_prespen080"):
            raw, reg = traces_to_spans(data["arms"][arm], bucket=bkt)
            s_v2 = ax2.anomaly_score(raw, sku)
            s_v3 = ax3.anomaly_score(raw, sku)
            r2 = {"auroc": round(auroc_np(s_v2, cal_v2), 4), **bootstrap_catch(cal_v2, s_v2)}
            r3 = {"auroc": round(auroc_np(s_v3, cal_v3), 4), **bootstrap_catch(cal_v3, s_v3)}
            rr = {"auroc": round(auroc_np(reg, cal_reg), 4), **bootstrap_catch(cal_reg, reg)}
            bres[arm] = {"axial2d_v2": r2, "axial2d_v3": r3, "smoothed_regret": rr}
            print(
                f"  {arm:24s} (n={len(raw):3d}): v2={r2['auroc']:.4f}({r2['catch_pct']:5.1f}%@{str(r2['med_tok']):>4s}t) | "
                f"v3={r3['auroc']:.4f}({r3['catch_pct']:5.1f}%@{str(r3['med_tok']):>4s}t) | "
                f"SmReg={rr['auroc']:.4f}({rr['catch_pct']:5.1f}%@{str(rr['med_tok']):>4s}t)"
            )
        out["cross_silicon_cal_amd"][bkt] = bres

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
