#!/usr/bin/env python3
"""Standalone reproducible zero-shot Axial2D v2 neural evaluator for Suite 111 dual-logprob experiments (Exps CN, CO, CP).

Uses the exact same frozen `Axial2DScaleTxNumpy` checkpoint (`axial2d_scale_tx_v2.npz`) and clean-SKU
calibration (`CLEAN_ENDPOINTS` from `exp_m_axial2d_b200_spans.json`, `n_cal=710` spans across 5 clean endpoints) as Suites 108-110.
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
    ap.add_argument("--only", default="", help="Optional comma-separated experiment prefixes to run (e.g. exp_de,exp_df,exp_dg)")
    args = ap.parse_args()
    sd = Path(args.scored_dir)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    live = json.loads((sd / "exp_m_axial2d_b200_spans.json").read_text())
    by_ep = live.get("spans_by_endpoint") or live
    cal_raw = _extract_spans([sp for ep in CLEAN_ENDPOINTS for sp in by_ep.get(ep, [])])
    sku = fit_sku_scale(cal_raw)
    tx = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)
    cal_sorted = np.sort(tx.anomaly_score(cal_raw, sku))
    nc = int(len(cal_sorted))

    jobs = [
        ("exp_cn_spans_h200.json", "exp_cn_zeroshot_neural_eval.json", "suite111_exp_cn_zeroshot_neural", "honest_clean_ref", "auroc_vs_clean", 11110),
        ("exp_co_spans_b200.json", "exp_co_zeroshot_neural_eval.json", "suite111_exp_co_zeroshot_neural", "agent_honest_full_14turn", "auroc_vs_honest_agent", 11120),
        ("exp_cp_spans_h200.json", "exp_cp_zeroshot_neural_eval.json", "suite111_exp_cp_zeroshot_neural", "honest_clean_ref", "auroc_vs_clean", 11130),
        ("exp_cq_spans_h200.json", "exp_cq_zeroshot_neural_eval.json", "suite112_exp_cq_zeroshot_neural", "T0_honest_clean", "auroc_vs_clean", 11210),
        ("exp_cr_spans_h200.json", "exp_cr_zeroshot_neural_eval.json", "suite112_exp_cr_zeroshot_neural", "engram_honest_full", "auroc_vs_clean", 11220),
        ("exp_cs_spans_h200.json", "exp_cs_zeroshot_neural_eval.json", "suite113_exp_cs_zeroshot_neural", "honest_clean_ref", "auroc_vs_clean", 11310),
        ("exp_cu_spans_b200.json", "exp_cu_zeroshot_neural_eval.json", "suite113_exp_cu_zeroshot_neural", "ckpt_1214_honest_0pct_swap", "auroc_vs_1214", 11320),
        ("exp_cv_spans_h200.json", "exp_cv_zeroshot_neural_eval.json", "suite114_exp_cv_zeroshot_neural", "nothink_clean", "auroc_vs_matched_clean", 11410),
        ("exp_cx_spans_b200.json", "exp_cx_zeroshot_neural_eval.json", "suite114_exp_cx_zeroshot_neural", "clean_mxfp4_k6", "auroc_vs_clean", 11420),
        ("exp_cy_spans_h200.json", "exp_cy_zeroshot_neural_eval.json", "suite114_exp_cy_zeroshot_neural", "dsa_clean_k512", "auroc_vs_clean", 11430),
        ("exp_cz_spans_b200.json", "exp_cz_zeroshot_neural_eval.json", "suite114_exp_cz_zeroshot_neural", "honest_k6_always", "auroc_vs_clean", 11440),
        ("exp_da_spans_b200.json", "exp_da_zeroshot_neural_eval.json", "suite115_exp_da_zeroshot_neural", "clean_k6", "auroc_vs_clean", 11510),
        ("exp_db_spans_h200.json", "exp_db_zeroshot_neural_eval.json", "suite115_exp_db_zeroshot_neural", "clean_ref", "auroc_vs_clean", 11520),
        ("exp_dc_spans_b200.json", "exp_dc_zeroshot_neural_eval.json", "suite116_exp_dc_zeroshot_neural", "clean_fp32", "auroc_vs_clean", 11610),
        ("exp_dd_spans_h200.json", "exp_dd_zeroshot_neural_eval.json", "suite116_exp_dd_zeroshot_neural", "clean_14k", "auroc_vs_clean", 11620),
        ("exp_de_spans_b200.json", "exp_de_zeroshot_neural_eval.json", "suite117_exp_de_zeroshot_neural", "ctx_0.6k__clean", "auroc_vs_clean", 11710),
        ("exp_df_spans_h200.json", "exp_df_zeroshot_neural_eval.json", "suite117_exp_df_zeroshot_neural", "honest_batch_B16", "auroc_vs_clean", 11720),
        ("exp_dg_spans_b200.json", "exp_dg_zeroshot_neural_eval.json", "suite117_exp_dg_zeroshot_neural", "clean_14k", "auroc_vs_clean", 11730),
        ("exp_dh_spans_h200.json", "exp_dh_zeroshot_neural_eval.json", "suite118_exp_dh_zeroshot_neural", "clean_honest", "auroc_vs_matched_clean", 11810),
        ("exp_di_spans_b200.json", "exp_di_zeroshot_neural_eval.json", "suite118_exp_di_zeroshot_neural", "clean", "auroc_vs_matched_clean", 11820),
        ("exp_dj_spans_h200.json", "exp_dj_zeroshot_neural_eval.json", "suite119_exp_dj_zeroshot_neural", "tool_clean", "auroc_vs_matched_clean", 11910),
        ("exp_dk_spans_b200.json", "exp_dk_zeroshot_neural_eval.json", "suite119_exp_dk_zeroshot_neural", "nvfp4kv_14k_clean", "auroc_vs_matched_clean", 11920),
        ("exp_dl_spans_h200.json", "exp_dl_zeroshot_neural_eval.json", "suite120_exp_dl_zeroshot_neural", "engram_clean", "auroc_vs_matched_clean", 12010),
        ("exp_dm_spans_h200.json", "exp_dm_zeroshot_neural_eval.json", "suite120_exp_dm_zeroshot_neural", "engram_clean", "auroc_vs_matched_clean", 12020),
        ("exp_dn_spans_h200.json", "exp_dn_zeroshot_neural_eval.json", "suite122_exp_dn_zeroshot_neural", "clean_k6", "auroc_vs_clean", 12210),
        ("exp_do_spans_h200.json", "exp_do_zeroshot_neural_eval.json", "suite122_exp_do_zeroshot_neural", "tool_struct_clean", "auroc_vs_clean", 12220),
        ("exp_dp_spans_h200.json", "exp_dp_zeroshot_neural_eval.json", "suite123_exp_dp_zeroshot_neural", "clean_14k", "auroc_vs_matched_clean", 12310),
        ("exp_dr_spans_h200.json", "exp_dr_zeroshot_neural_eval.json", "suite123_exp_dr_zeroshot_neural", "indomain_en_stem__clean", "auroc_vs_matched_clean", 12320),
    ]

    for in_name, out_name, exp_id, ref_key, au_key, base_seed in jobs:
        if only_set and not any(in_name.startswith(pref) for pref in only_set):
            continue
        p = sd / in_name
        if not p.exists():
            continue
        raw_j = json.loads(p.read_text())
        sp_map = raw_j.get("spans_by_regime") or raw_j.get("regimes") or {}
        if ref_key not in sp_map:
            ref_key = next(iter(sp_map.keys()))
        ref_sc = tx.anomaly_score(_extract_spans(sp_map[ref_key]), sku)
        t1_ref_sc = tx.anomaly_score(_extract_spans(sp_map["T1_honest_clean"]), sku) if "T1_honest_clean" in sp_map else None
        think_ref_sc = tx.anomaly_score(_extract_spans(sp_map["think_clean"]), sku) if "think_clean" in sp_map else None
        h200_14k_ref_sc = tx.anomaly_score(_extract_spans(sp_map["h200_fresh_clean_14k"]), sku) if "h200_fresh_clean_14k" in sp_map else None
        mt_ref_sc = tx.anomaly_score(_extract_spans(sp_map["multiturn_clean"]), sku) if "multiturn_clean" in sp_map else None
        tool_th_ref_sc = tx.anomaly_score(_extract_spans(sp_map["tool_think_clean"]), sku) if "tool_think_clean" in sp_map else None
        nvfp4_short_ref_sc = tx.anomaly_score(_extract_spans(sp_map["nvfp4kv_short_clean"]), sku) if "nvfp4kv_short_clean" in sp_map else None
        h200_dl_short_ref = tx.anomaly_score(_extract_spans(sp_map["h200_short_clean"]), sku) if "h200_short_clean" in sp_map else None
        h200_dl_14k_ref = tx.anomaly_score(_extract_spans(sp_map["h200_14k_clean"]), sku) if "h200_14k_clean" in sp_map else None
        mhc_fp32_ref = tx.anomaly_score(_extract_spans(sp_map["mhc_clean_fp32"]), sku) if "mhc_clean_fp32" in sp_map else None
        ctx32_ref = tx.anomaly_score(_extract_spans(sp_map["ctx_32k_clean"]), sku) if "ctx_32k_clean" in sp_map else None
        ctx64_ref = tx.anomaly_score(_extract_spans(sp_map["ctx_64k_clean"]), sku) if "ctx_64k_clean" in sp_map else None
        ctx_refs = {
            k.split("__")[0]: tx.anomaly_score(_extract_spans(sps), sku)
            for k, sps in sp_map.items()
            if k.endswith("__clean") and sps
        }
        res = {}
        for idx, (k, sps) in enumerate(sp_map.items()):
            if not sps:
                continue
            arr = _extract_spans(sps)
            if len(arr) == 0:
                continue
            sc = tx.anomaly_score(arr, sku)
            row = _eval_stream(cal_sorted, sc, seed=base_seed + idx)
            if t1_ref_sc is not None and k.startswith("T1_"):
                cmp_sc = t1_ref_sc
            elif think_ref_sc is not None and k.startswith("think_"):
                cmp_sc = think_ref_sc
            elif h200_14k_ref_sc is not None and k.startswith("h200_fresh_"):
                cmp_sc = h200_14k_ref_sc
            elif mt_ref_sc is not None and k.startswith("multiturn_"):
                cmp_sc = mt_ref_sc
            elif tool_th_ref_sc is not None and k.startswith("tool_think_"):
                cmp_sc = tool_th_ref_sc
            elif nvfp4_short_ref_sc is not None and "_short_" in k:
                cmp_sc = nvfp4_short_ref_sc
            elif h200_dl_short_ref is not None and k.startswith("h200_short_"):
                cmp_sc = h200_dl_short_ref
            elif h200_dl_14k_ref is not None and k.startswith("h200_14k_"):
                cmp_sc = h200_dl_14k_ref
            elif mhc_fp32_ref is not None and k.startswith("mhc_"):
                cmp_sc = mhc_fp32_ref
            elif ctx32_ref is not None and k.startswith("ctx_32k_"):
                cmp_sc = ctx32_ref
            elif ctx64_ref is not None and k.startswith("ctx_64k_"):
                cmp_sc = ctx64_ref
            elif "__" in k and k.split("__")[0] in ctx_refs:
                cmp_sc = ctx_refs[k.split("__")[0]]
            else:
                cmp_sc = ref_sc
            row[au_key] = round(_auroc(cmp_sc, sc), 4)
            row["n_spans"] = int(len(sc))
            res[k] = row
        (sd / out_name).write_text(json.dumps({"experiment": exp_id, "n_cal": nc, "results": res}, indent=2))
        print(f"[Suite 111 Neural] Wrote {out_name} ({len(res)} regimes, n_cal={nc})", flush=True)


if __name__ == "__main__":
    main()
