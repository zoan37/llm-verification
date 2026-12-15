#!/usr/bin/env python3
"""Standalone reproducible zero-shot Axial2D v2 neural evaluator for Suite 109 dual-logprob experiments (Exps CC, CD, CE, CF).

Uses the exact same frozen `Axial2DScaleTxNumpy` checkpoint (`axial2d_scale_tx_v2.npz`) and clean-SKU
calibration (`CLEAN_ENDPOINTS` from `exp_m_axial2d_b200_spans.json`, `n_cal=710` spans across 5 clean endpoints) as Suite 108.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from suite108_zeroshot_neural_eval import (
    CLEAN_ENDPOINTS,
    DEFAULT_AXIAL2D_WEIGHTS_PATH,
    Axial2DScaleTxNumpy,
    _auroc,
    _eval_stream,
    _extract_spans,
    fit_sku_scale,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored-dir", required=True)
    args = ap.parse_args()
    sd = Path(args.scored_dir)

    live = json.loads((sd / "exp_m_axial2d_b200_spans.json").read_text())
    by_ep = live.get("spans_by_endpoint") or live
    cal_raw = _extract_spans([sp for ep in CLEAN_ENDPOINTS for sp in by_ep.get(ep, [])])
    sku = fit_sku_scale(cal_raw)
    tx = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)
    cal_sorted = np.sort(tx.anomaly_score(cal_raw, sku))
    nc = int(len(cal_sorted))

    jobs = [
        ("exp_cc_agentic_tool_json_spans_h200.json", "exp_cc_zeroshot_neural_eval.json", "suite109_exp_cc_zeroshot_neural", "tool_honest_full_schema", "auroc_vs_honest_tool", 10910),
        ("exp_cd_bitwidth_sleeper_spans_b200.json", "exp_cd_zeroshot_neural_eval.json", "suite109_exp_cd_zeroshot_neural", "clean", "auroc_vs_clean", 10920),
        ("exp_ce_sys_tamper_spans_h200.json", "exp_ce_zeroshot_neural_eval.json", "suite109_exp_ce_zeroshot_neural", "honest_clean", "auroc_vs_clean", 10930),
        ("exp_cf_multitenant_batch_spans_b200.json", "exp_cf_zeroshot_neural_eval.json", "suite109_exp_cf_zeroshot_neural", "batch_B1_serial", "auroc_vs_B1", 10950),
    ]

    for in_name, out_name, exp_id, ref_key, au_key, base_seed in jobs:
        p = sd / in_name
        if not p.exists():
            continue
        sp_map = json.loads(p.read_text())["spans_by_regime"]
        if ref_key not in sp_map:
            ref_key = next(iter(sp_map.keys()))
        ref_sc = tx.anomaly_score(_extract_spans(sp_map[ref_key]), sku)
        res = {}
        for idx, (k, sps) in enumerate(sp_map.items()):
            if not sps:
                continue
            arr = _extract_spans(sps)
            if len(arr) == 0:
                continue
            sc = tx.anomaly_score(arr, sku)
            row = _eval_stream(cal_sorted, sc, seed=base_seed + idx)
            row[au_key] = round(_auroc(ref_sc, sc), 4)
            row["n_spans"] = int(len(sc))
            res[k] = row
        (sd / out_name).write_text(json.dumps({"experiment": exp_id, "n_cal": nc, "results": res}, indent=2))
        print(f"[Suite 109 Neural] Wrote {out_name} ({len(res)} regimes, n_cal={nc})", flush=True)


if __name__ == "__main__":
    main()
