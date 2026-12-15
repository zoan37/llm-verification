#!/usr/bin/env python3
"""Suite 107 Standalone Producer: Zero-Shot `Axial2D v2` Evaluations for Exps BN, BQ, and BR!

Evaluates the shipped unmodified 212.3 KiB `Axial2DScaleTxNumpy` checkpoint (`TriPowerConformalEProcess`,
calibrated on 710 clean live spans from Exp M) on:
  - Exp BN Part A: true unit-RMS coherent steering at `T = 1.0` (`eps = 0.03, 0.06, 0.10`)
  - Exp BQ: 6-seed `T = 1.0` honest null + subtle `unit_rms_steer` (`0.003..0.024`) & `ffn_lora` (`0.05..0.20`)
  - Exp BR: subtle `mHC` Sinkhorn-Knopp iteration skimming (`20 -> 18 -> 15 -> 12 -> 10` iters)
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
    "1214:deepseek", "1214:cloudflare", "1214:parasail/fp8", "1214:primeintellect",
    "1214:makora/fp8", "1214:novita/fp8", "1214:together/fp8", "1214:siliconflow/fp8",
    "1214:modal/fast", "1214:inceptron/fp8",
]


def _extract_spans(spans: List[dict]) -> np.ndarray:
    arrs = []
    for sp in spans:
        steps = sp.get("steps") or []
        if len(steps) < 16:
            continue
        wt, rs = [], []
        for st in steps[:16]:
            if "prov_top20" in st:
                pt = [(int(tk), float(lp)) for tk, lp in st["prov_top20"][:20]]
                rt = [(int(tk), float(lp)) for tk, lp in st["ref_top20"]]
                cid = int(st.get("chosen_id", rt[0][0]))
                rlp = float(next((lp for tk, lp in rt if tk == cid), rt[-1][1]))
            else:
                pt = [(int(tk), float(lp)) for tk, lp in st["prov_top"][:20]]
                rt = [(int(tk), float(lp)) for tk, lp in st["ref_top"]]
                rlp = float(st["ref_lp"])
            wt.append(pt)
            rs.append(RefStep(top=rt, lp=rlp))
        arrs.append(extract_span_raw120(wt, rs, span_len=16))
    return np.stack(arrs, axis=0).astype(np.float32) if arrs else np.zeros((0, 16, 120), dtype=np.float32)


def _auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) == 0 or len(pos) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _eval_stream(cal_sorted: np.ndarray, sc: np.ndarray, n_streams: int = 80, max_spans: int = 80, seed: int = 107) -> Dict[str, Any]:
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

    # 1. Exp BN Part A
    bn_p = sd / "exp_bn_t1_steer_spans_b200.json"
    if bn_p.exists():
        sp_map = json.loads(bn_p.read_text())["spans_by_regime"]
        hon_sc = tx.anomaly_score(_extract_spans(sp_map["honest_T1.0"]), sku)
        res = {}
        for idx, (k, sps) in enumerate(sp_map.items()):
            sc = tx.anomaly_score(_extract_spans(sps), sku)
            row = _eval_stream(cal_sorted, sc, seed=10710 + idx)
            row["auroc_vs_honest_t1"] = round(_auroc(hon_sc, sc), 4)
            res[k] = row
            print(f"  [BN] {k:28s} | AUROC={row['auroc_vs_honest_t1']:.4f} | catch={row['axial2d_catch_rate']*100:5.1f}% | med={row['axial2d_med_tokens']}", flush=True)
        (sd / "exp_bn_zeroshot_neural_eval.json").write_text(json.dumps({"experiment": "suite107_exp_bn_zeroshot_neural", "n_cal": nc, "results": res}, indent=2))

    # 2. Exp BQ
    bq_p = sd / "exp_bq_t1_null_subtle_spans_b200.json"
    if bq_p.exists():
        sp_map = json.loads(bq_p.read_text())["spans_by_regime"]
        hon_sc = np.concatenate([tx.anomaly_score(_extract_spans(sp_map[f"honest_T1.0_seed{i}"]), sku) for i in range(1, 7)])
        res = {}
        for idx, (k, sps) in enumerate(sp_map.items()):
            if "engram_off" in k:
                continue  # buggy tuple-zero engram hooks in BQ explicitly excluded
            sc = tx.anomaly_score(_extract_spans(sps), sku)
            row = _eval_stream(cal_sorted, sc, seed=10740 + idx)
            row["auroc_vs_6seed_honest"] = round(_auroc(hon_sc, sc), 4)
            res[k] = row
            print(f"  [BQ] {k:28s} | AUROC={row['auroc_vs_6seed_honest']:.4f} | catch={row['axial2d_catch_rate']*100:5.1f}% | med={row['axial2d_med_tokens']}", flush=True)
        (sd / "exp_bq_zeroshot_neural_eval.json").write_text(json.dumps({"experiment": "suite107_exp_bq_zeroshot_neural", "n_cal": nc, "results": res}, indent=2))

    # 3. Exp BR (subtle mHC Sinkhorn-Knopp skimming 20 -> 18 -> 15 -> 12 -> 10)
    br_p = sd / "exp_br_mhc_spans_b200.json"
    if br_p.exists():
        sp_map = json.loads(br_p.read_text())["spans_by_regime"]
        clean_sc = tx.anomaly_score(_extract_spans(sp_map["clean"]), sku)
        res = {}
        for idx, (k, sps) in enumerate(sp_map.items()):
            sc = tx.anomaly_score(_extract_spans(sps), sku)
            row = _eval_stream(cal_sorted, sc, seed=10770 + idx)
            row["auroc_vs_clean_mhc"] = round(_auroc(clean_sc, sc), 4)
            res[k] = row
            print(f"  [BR] {k:28s} | AUROC={row['auroc_vs_clean_mhc']:.4f} | catch={row['axial2d_catch_rate']*100:5.1f}% | med={row['axial2d_med_tokens']}", flush=True)
        (sd / "exp_br_zeroshot_neural_eval.json").write_text(json.dumps({"experiment": "suite107_exp_br_zeroshot_neural", "n_cal": nc, "results": res}, indent=2))


if __name__ == "__main__":
    main()
