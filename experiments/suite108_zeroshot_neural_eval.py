#!/usr/bin/env python3
"""Suite 108 Standalone Producer: Zero-Shot `Axial2D v2` Evaluations for Exps BV, BX, CA, and CB.

Reproducibly evaluates the shipped unmodified 212.3 KiB `Axial2DScaleTxNumpy` checkpoint
(`TriPowerConformalEProcess`, 80 x 80 bootstrap-resampled streams calibrated on n_cal=710 live
K=20 clean spans from Exp M) on:
  - Exp BV: 384-expert MoE router & shared-expert sabotage (4x H200)
  - Exp BX: architectural component precision-fault atlas (2x B200)
  - Exp CA Part B: prefill-scored Best-of-64 rejection-sampling strategies (2x B200)
  - Exp CB: 40-layer per-token RMS steering S-curve & 11-regime sampler calibration atlas (2x B200)
"""
from __future__ import annotations

import argparse
import json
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
from llmverify.stats import TriPowerConformalEProcess

CLEAN_ENDPOINTS = [
    "1214:deepseek",
    "1214:cloudflare",
    "1214:parasail/fp8",
    "1214:primeintellect",
    "1214:makora/fp8",
]


def _extract_spans(spans: List[dict]) -> np.ndarray:
    arrs = []
    for sp in spans:
        steps = sp.get("steps") or []
        if len(steps) >= 16:
            wt, rs = [], []
            for st in steps[:16]:
                pt = [(int(tk), float(lp)) for tk, lp in st.get("prov_top20", st.get("prov_top"))[:20]]
                rt = [(int(tk), float(lp)) for tk, lp in st.get("ref_top20", st.get("ref_top"))]
                cid = int(st.get("chosen_id", rt[0][0]))
                rlp = float(st.get("ref_lp", next((lp for tk, lp in rt if tk == cid), rt[-1][1])))
                wt.append(pt)
                rs.append(RefStep(top=rt, lp=rlp))
            arrs.append(extract_span_raw120(wt, rs, span_len=16))
        elif len(sp.get("token_ids") or []) >= 16:
            tids = sp["token_ids"][:16]
            pt_list = (sp.get("prov_top20") or sp.get("worker_top20"))[:16]
            rt_list = sp["ref_top20"][:16]
            wt, rs = [], []
            ok_span = True
            for cid, pmap, rmap in zip(tids, pt_list, rt_list):
                pt = sorted(((int(k), float(v)) for k, v in pmap.items()), key=lambda kv: -kv[1])[:20]
                rt = sorted(((int(k), float(v)) for k, v in rmap.items()), key=lambda kv: -kv[1])[:20]
                if not pt or not rt:
                    ok_span = False
                    break
                cid_i = int(cid)
                rlp = float(next((lp for tk, lp in rt if tk == cid_i), rt[-1][1] - 1.0))
                wt.append(pt)
                rs.append(RefStep(top=rt, lp=rlp))
            if ok_span:
                arrs.append(extract_span_raw120(wt, rs, span_len=16))
    return np.stack(arrs, axis=0).astype(np.float32) if arrs else np.zeros((0, 16, 120), dtype=np.float32)


def _auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) == 0 or len(pos) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _eval_stream(cal_sorted: np.ndarray, sc: np.ndarray, n_streams: int = 80, max_spans: int = 80, seed: int = 108) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    nc = len(cal_sorted)
    caught = 0
    delays: List[int] = []
    for _ in range(n_streams):
        s_draw = sc[rng.choice(len(sc), size=max_spans, replace=True)]
        lo = np.searchsorted(cal_sorted, s_draw, side="left")
        hi = np.searchsorted(cal_sorted, s_draw, side="right")
        svals = (lo + rng.uniform(0.0, 1.0, size=max_spans) * (hi - lo + 1.0)) / float(nc + 1)
        ep = TriPowerConformalEProcess(changepoint=True)
        for j, sv in enumerate(svals, start=1):
            if ep.update(float(sv)) >= 1000.0:
                caught += 1
                delays.append(j * 16)
                break
    return {
        "axial2d_catch_rate": round(caught / float(n_streams), 4),
        "axial2d_med_tokens": int(np.median(delays)) if delays else None,
        "mean_score": round(float(np.mean(sc)), 4),
    }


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
        ("exp_bv_moe_router_spans_h200.json", "exp_bv_zeroshot_neural_eval.json", "suite108_exp_bv_zeroshot_neural", "clean", "auroc_vs_clean", 10800),
        ("exp_bx_component_faults_spans_b200.json", "exp_bx_zeroshot_neural_eval.json", "suite108_exp_bx_zeroshot_neural", "clean", "auroc_vs_clean", 10820),
        ("exp_ca_matched_t1_spans_b200.json", "exp_ca_zeroshot_neural_eval.json", "suite108_exp_ca_zeroshot_neural", "partB_honest_N1", "auroc_vs_honest_N1", 10860),
        ("exp_cb_40layer_scurve_sampler_spans_b200.json", "exp_cb_zeroshot_neural_eval.json", "suite108_exp_cb_zeroshot_neural", "steer_honest_T1.0", "auroc_vs_honest", 10900),
    ]
    for in_name, out_name, exp_id, ref_key, au_key, base_seed in jobs:
        p = sd / in_name
        if not p.exists():
            continue
        sp_map = json.loads(p.read_text())["spans_by_regime"]
        ref_sc = tx.anomaly_score(_extract_spans(sp_map[ref_key]), sku)
        ref_sa = tx.anomaly_score(_extract_spans(sp_map["sampler_T1.00_rep"]), sku) if "sampler_T1.00_rep" in sp_map else ref_sc
        res = {}
        for idx, (k, sps) in enumerate(sp_map.items()):
            if exp_id == "suite108_exp_ca_zeroshot_neural" and not k.startswith("partB_"):
                continue
            sc = tx.anomaly_score(_extract_spans(sps), sku)
            row = _eval_stream(cal_sorted, sc, seed=base_seed + idx)
            neg = ref_sa if k.startswith("sampler_") else ref_sc
            row[au_key] = round(_auroc(neg, sc), 4)
            res[k] = row
        (sd / out_name).write_text(json.dumps({"experiment": exp_id, "n_cal": nc, "results": res}, indent=2))
        print(f"[Suite 108 Neural] Wrote {out_name} ({len(res)} regimes, n_cal={nc})", flush=True)


if __name__ == "__main__":
    main()
