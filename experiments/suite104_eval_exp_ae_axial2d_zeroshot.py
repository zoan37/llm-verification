#!/usr/bin/env python3
"""Suite 104 Exp AF: Zero-Shot 212.3 KiB `Axial2DScaleTx v2` Evaluation across ALL 14
Surgical 510 GB Layer-Skip, Sub-Block Bypass & Silent Data Corruption (SDC) Interventions!

Calibrates strictly on real live clean 1214 OpenRouter provider spans (10 clean endpoints
from Exp M) so false-alarm calibration reflects real production cross-host noise, then tests
whether the shipped 212.3 KiB pure-NumPy Axial2D v2 (trained ONLY on <=32B models!) catches:
  - Skipping a single 1/40 layer (`skip_L10`, `skip_L20`, `skip_L30`, `skip_L38`)
  - Skipping ONLY MoE or ONLY Attention on Layer 20
  - Tiny hardware Silent Data Corruption (`sdc_gauss_1e-3`, `5e-3`, `2e-2`, `1e-1`, single-lane spike)
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from llmverify.metrics import RefStep
from llmverify.neural import (
    DEFAULT_AXIAL2D_WEIGHTS_PATH,
    Axial2DScaleTxNumpy,
    extract_span_raw120,
    fit_sku_scale,
)
from llmverify.stats import MultiPowerConformalEProcess


def _spans_to_raw120(spans: List[dict]) -> np.ndarray:
    raws = []
    for sp in spans:
        steps = sp["steps"]
        worker_tops = [[(int(t), float(lp)) for t, lp in st["prov_top"]] for st in steps]
        ref_steps = [
            RefStep(top=[(int(t), float(lp)) for t, lp in st["ref_top"]], lp=float(st["ref_lp"]))
            for st in steps
        ]
        raws.append(extract_span_raw120(worker_tops, ref_steps, span_len=16))
    return np.stack(raws, axis=0)


def _auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    sneg = np.sort(neg)
    gt = np.searchsorted(sneg, pos, side="left")
    ge = np.searchsorted(sneg, pos, side="right")
    return float(np.sum(gt + 0.5 * (ge - gt))) / float(len(neg) * len(pos))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-ae-spans", required=True)
    ap.add_argument("--live-spans-json", required=True, help="Exp M live 1214 spans JSON for realistic cross-host calibration")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ae_spans = json.loads(Path(args.exp_ae_spans).read_text())
    live = json.loads(Path(args.live_spans_json).read_text())

    # Build cross-host honest calibration pool from the 10 clean live 1214 endpoints!
    clean_eps = [
        "1214:deepseek", "1214:cloudflare", "1214:parasail/fp8", "1214:primeintellect",
        "1214:makora/fp8", "1214:modal", "1214:cohere/fp8", "1214:inferact-vllm",
        "1214:pareto-inference/fp8", "1214:particle-ai/us",
    ]
    cal_spans = []
    by_ep = live.get("spans_by_endpoint") or live
    for ep in clean_eps:
        if ep in by_ep:
            cal_spans.extend(by_ep[ep])
    cal_raw = _spans_to_raw120(cal_spans)
    sku_scale = fit_sku_scale(cal_raw)

    tx = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)
    cal_scores = tx.anomaly_score(cal_raw, sku_scale)
    cal_sorted = np.sort(cal_scores)
    n_cal = len(cal_sorted)
    print(f"[Exp AF] Calibrated 212 KiB Axial2D v2 on {n_cal} real clean live 1214 spans (mean={cal_scores.mean():.3f}, q95={np.percentile(cal_scores, 95):.3f})")

    rng = np.random.default_rng(104)
    results: Dict[str, Any] = {}
    for mode, spans in ae_spans.items():
        if not spans:
            continue
        raw = _spans_to_raw120(spans)
        sc = tx.anomaly_score(raw, sku_scale)
        au = round(_auroc(cal_scores, sc), 4)
        # Conservative empirical CDF score in [0, 1]
        cs = np.searchsorted(cal_sorted, sc, side="left") / float(n_cal + 1)

        catches, stops, maxws = 0, [], []
        n_trials = 100
        for _ in range(n_trials):
            order = rng.choice(len(cs), size=min(80, len(cs)), replace=False)
            ep = MultiPowerConformalEProcess()
            c_at, mw = None, 1.0
            for step, idx in enumerate(order, 1):
                w = float(ep.update(float(cs[idx])))
                mw = max(mw, w)
                if c_at is None and w >= 1000.0:
                    c_at = step
            maxws.append(mw)
            if c_at is not None:
                catches += 1
                stops.append(c_at)
        med_sp = int(np.median(stops)) if stops else None
        results[mode] = {
            "n_spans": len(sc),
            "mean_axial_logit": round(float(sc.mean()), 4),
            "span_auroc_vs_live_clean": au,
            "catch_rate_80sp": round(catches / float(n_trials), 4),
            "median_spans_to_catch": med_sp,
            "median_tokens_to_catch": med_sp * 16 if med_sp is not None else None,
            "median_max_W": round(float(np.median(maxws)), 2),
        }
        r = results[mode]
        print(
            f"  [Axial2D v2 ZERO-SHOT] {mode:24s} | logit={r['mean_axial_logit']:+6.3f} | "
            f"AUROC={au:.4f} | catch={r['catch_rate_80sp']*100:5.1f}% | "
            f"med_sp={str(med_sp):>4s} ({str(r['median_tokens_to_catch']):>4s} tok) | med_maxW={r['median_max_W']}"
        )

    Path(args.out).write_text(json.dumps({
        "experiment": "suite104_exp_af_axial2d_surgical_zeroshot",
        "n_cal_live_clean_spans": n_cal,
        "interventions": results,
    }, indent=2) + "\n")
    print(f"[Exp AF] WROTE {args.out}")


if __name__ == "__main__":
    main()
