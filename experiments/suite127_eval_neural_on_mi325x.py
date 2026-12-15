#!/usr/bin/env python3
"""Evaluate shipped pure-NumPy Axial2D v2 (212 KiB) & Axial2D v3 (394 KiB) zero-shot
on real 2x AMD Instinct MI325X (gfx942, ROCm 10.0 + vLLM 0.34.0 + AITER) K=20 traces.

Zero AMD ROCm spans existed in either v2 or v3 training data.
Calibrates SKU scale & conformal pool on `clean_mi325x` (20 prompts), evaluates held-out
`clean_mi325x_rep2` for honest AMD false-alarm rate, and tests 5 quantization arms
(fp8_e4m3fnuz_pertensor, int6_g32, int5_g32, int4_g32, nvfp4_g16_rtn) across 80 resampled
streams (within-sample replacement bootstrap, matching Suites 102-124 reporting conventions).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from llmverify.metrics import RefStep
from llmverify.neural import (
    Axial2DScaleTxNumpy,
    MultiPowerConformalEProcess,
    extract_span_raw120,
    fit_sku_scale,
)


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def _traces_to_spans(traces: List[Dict[str, Any]], span_len: int = 16) -> np.ndarray:
    spans = []
    for tr in traces:
        gids = tr["gen_ids"]
        w_lps = tr["worker_top20"]
        r_lps = tr["ref_top20"]
        n = min(len(gids), len(w_lps), len(r_lps))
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
                r_steps.append(
                    RefStep(
                        top=r_top,
                        lp=tok_lp,
                        lp_t=tok_lp,
                        entropy=0.0,
                        m2=0.0,
                        mass_above=0.0,
                        tail_mass=0.0,
                        rank=0,
                        lp_max=top1_lp,
                    )
                )
            if ok:
                spans.append(extract_span_raw120(w_slice, r_steps, span_len=span_len))
    return np.stack(spans, axis=0) if spans else np.zeros((0, span_len, 120), dtype=np.float32)


def _eval_bootstrap(
    cal_scores: np.ndarray, test_scores: np.ndarray, n_streams: int = 80, max_spans: int = 80, seed: int = 127
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_cross = 0
    cross_toks = []
    for _ in range(n_streams):
        ep = MultiPowerConformalEProcess()
        idxs = rng.integers(0, len(test_scores), size=max_spans)
        crossed = None
        for step, idx in enumerate(idxs, 1):
            x = float(test_scores[idx])
            rank = float(np.sum(cal_scores < x)) / (len(cal_scores) + 1.0)
            w = ep.update(rank)
            if w >= 1000.0:
                crossed = step * 16
                break
        if crossed is not None:
            n_cross += 1
            cross_toks.append(crossed)
    return {
        "cross_rate_pct": round(100.0 * n_cross / n_streams, 2),
        "n_crossed": f"{n_cross}/{n_streams}",
        "median_tokens_to_cross": int(np.median(cross_toks)) if cross_toks else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.traces).read_text())
    arms_raw: Dict[str, np.ndarray] = {}
    for arm, traces in data["arms"].items():
        arms_raw[arm] = _traces_to_spans(traces, span_len=16)
        print(f"  spans[{arm:30s}] = {arms_raw[arm].shape}")

    cal_raw = arms_raw["clean_mi325x"]
    out: Dict[str, Any] = {"suite": "suite127_neural_zero_shot_amd_mi325x", "n_cal_spans": int(len(cal_raw)), "models": {}}

    for ver in ("v2", "v3"):
        model = Axial2DScaleTxNumpy(version=ver)
        sku_scale = fit_sku_scale(cal_raw)
        cal_scores = model.anomaly_score(cal_raw, sku_scale)
        ver_res: Dict[str, Any] = {
            "version": ver,
            "c_in": int(model.c_in),
            "params": int(model.param_count),
            "cal_mean": round(float(np.mean(cal_scores)), 4),
            "arms": {},
        }
        print(f"\n=== Axial2D {ver} ({model.param_count} params, c_in={model.c_in}) on Real AMD MI325X ===")
        for arm in [
            "clean_mi325x_rep2",
            "dense_fp8_e4m3fnuz_pertensor",
            "dense_int6_g32",
            "dense_int5_g32",
            "dense_int4_g32",
            "dense_nvfp4_g16_rtn",
        ]:
            sc = model.anomaly_score(arms_raw[arm], sku_scale)
            auroc = round(_auroc(sc, cal_scores), 4)
            bs = _eval_bootstrap(cal_scores, sc)
            ver_res["arms"][arm] = {
                "n_spans": int(len(sc)),
                "mean_score": round(float(np.mean(sc)), 4),
                "span_auroc": auroc,
                **bs,
            }
            print(
                f"  {arm:30s}: AUROC={auroc:.4f} cross={bs['cross_rate_pct']:6.2f}% "
                f"({bs['n_crossed']}) med_tok={bs['median_tokens_to_cross']}"
            )
        out["models"][ver] = ver_res

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
