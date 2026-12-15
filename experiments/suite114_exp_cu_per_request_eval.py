#!/usr/bin/env python3
"""Standalone reproducible producer for Exp CU exploratory per-request Holm-Bonferroni + spike diagnostic.

Explicitly discloses its calibration methodology: draws 5,000 10-span (~160-token) bootstrap blocks
from the 710 live clean spans in `exp_m_axial2d_b200_spans.json` (71 clean requests at T=1.0). Because
those bootstrap blocks are resampled from a smaller T=1.0 pool rather than 2,400+ independent held-out
T=0 requests, results are labeled strictly as an exploratory heuristic diagnostic (separating conformal-
only counts from heuristic spike-union counts).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from llmverify.forensics import detect_intermittent_fleet_swap
from suite108_zeroshot_neural_eval import (
    CLEAN_ENDPOINTS,
    DEFAULT_AXIAL2D_WEIGHTS_PATH,
    Axial2DScaleTxNumpy,
    _extract_spans,
    fit_sku_scale,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored-dir", required=True)
    args = ap.parse_args()
    sd = Path(args.scored_dir)

    cu_sp = json.loads((sd / "exp_cu_spans_b200.json").read_text())["spans_by_regime"]
    live = json.loads((sd / "exp_m_axial2d_b200_spans.json").read_text())
    by_ep = live.get("spans_by_endpoint") or live
    cal_spans = [sp for ep in CLEAN_ENDPOINTS for sp in by_ep.get(ep, [])]
    cal_raw = _extract_spans(cal_spans)
    sku = fit_sku_scale(cal_raw)
    tx = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)
    cal_span_scores = tx.anomaly_score(cal_raw, sku)

    rng = np.random.default_rng(11400)
    cal_req_scores = [
        float(np.mean(cal_span_scores[rng.choice(len(cal_span_scores), size=10, replace=True)]))
        for _ in range(5000)
    ]

    out_cu = {}
    for reg, sps in cu_sp.items():
        groups = [sps[i : i + 10] for i in range(0, len(sps), 10) if len(sps[i : i + 10]) >= 5]
        req_scores, req_max_reg = [], []
        for grp in groups:
            arr = _extract_spans(grp)
            sc = tx.anomaly_score(arr, sku)
            req_scores.append(float(np.mean(sc)))
            mxr = 0.0
            for sp in grp:
                for st in sp.get("steps") or []:
                    rt = st.get("ref_top20", st.get("ref_top")) or []
                    if not rt:
                        continue
                    cid = int(st.get("chosen_id", rt[0][0]))
                    rlp = float(st.get("ref_lp", next((lp for tk, lp in rt if tk == cid), rt[-1][1])))
                    mxr = max(mxr, max(0.0, float(rt[0][1]) - rlp))
            req_max_reg.append(mxr)
        res = detect_intermittent_fleet_swap(
            req_scores,
            cal_req_scores,
            per_request_max_spikes=req_max_reg,
            alpha=0.01,
            spike_threshold=3.0,
            use_heuristic_spike_union=False,
        )
        out_cu[reg] = {
            "status_conformal_only": res.status,
            "n_requests": res.n_requests,
            "n_flagged_conformal": res.n_flagged_conformal,
            "n_flagged_spike": res.n_flagged_spike,
            "n_flagged_union": res.n_flagged_union,
            "flagged_conformal_indices": res.flagged_indices,
            "flagged_spike_indices": res.spike_flagged_indices,
            "flagged_union_indices": res.union_flagged_indices,
            "min_holm_p": res.min_holm_p,
            "max_req_score": round(max(req_scores), 3),
        }

    payload = {
        "experiment": "suite114_exp_cu_per_request_holm",
        "calibration_method": "exploratory_bootstrap_5000x10spans_from_710_live_T1_spans_71_reqs",
        "is_formal_t0_fwer_bound": False,
        "n_cal_req_bootstrap": 5000,
        "n_source_clean_spans": int(len(cal_span_scores)),
        "alpha": 0.01,
        "spike_threshold_heuristic": 3.0,
        "results": out_cu,
    }
    (sd / "exp_cu_per_request_holm_eval.json").write_text(json.dumps(payload, indent=2))
    print(f"[Exp CU Holm] Wrote exp_cu_per_request_holm_eval.json ({len(out_cu)} regimes)")


if __name__ == "__main__":
    main()
