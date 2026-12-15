#!/usr/bin/env python3
"""Suite 104 Exp AO Zero-Shot Neural Evaluation:
Evaluates BOTH our shipped 212.3 KiB `Axial2D v2` AND 214.6 KiB `SleeperStep2D` ZERO-SHOT
on all 12 adversarial MoE expert-eviction, router-noise, shared-expert theft, and
delayed/intermittent sleeper attacks collected on 510 GB DeepSeek-V4.1 (2x B200)!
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
    DEFAULT_AXIAL2D_WEIGHTS_PATH,
    DEFAULT_SLEEPER_STEP_WEIGHTS_PATH,
    SleeperStep2DTxNumpy,
    extract_span_raw120,
    fit_sku_scale,
)
from llmverify.stats import MultiPowerConformalEProcess


def _spans_to_raw120(spans: List[dict]) -> np.ndarray:
    arrs = []
    for sp in spans:
        steps = sp["steps"]
        if len(steps) < 16:
            continue
        if "prov_top" in steps[0]:
            w_tops = [[(int(tk), float(lp)) for tk, lp in st["prov_top"]] for st in steps[:16]]
            r_steps = [
                RefStep(top=[(int(tk), float(lp)) for tk, lp in st["ref_top"]], lp=float(st["ref_lp"]))
                for st in steps[:16]
            ]
        else:
            w_tops = [[(int(tk), float(lp)) for tk, lp in st["w"]] for st in steps[:16]]
            r_steps = [
                RefStep(
                    top=[(int(tk), float(lp)) for tk, lp in st["r"]],
                    lp=float(next((lp for tk, lp in st["r"] if int(tk) == int(st["tid"])), st["r"][-1][1])),
                )
                for st in steps[:16]
            ]
        arrs.append(extract_span_raw120(w_tops, r_steps, span_len=16))
    return np.stack(arrs, axis=0)


def _auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / max(len(neg) * len(pos), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-ao-spans", required=True)
    ap.add_argument("--live-spans-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ao_spans = json.loads(Path(args.exp_ao_spans).read_text())
    live = json.loads(Path(args.live_spans_json).read_text())

    clean_eps = [
        "1214:deepseek", "1214:cloudflare", "1214:parasail/fp8", "1214:primeintellect",
        "1214:makora/fp8", "1214:modal", "1214:cohere/fp8", "1214:inferact-vllm",
        "1214:pareto-inference/fp8", "1214:particle-ai/us",
    ]
    by_ep = live.get("spans_by_endpoint") or live
    cal_spans = []
    for ep in clean_eps:
        if ep in by_ep:
            cal_spans.extend(by_ep[ep])
    cal_raw = _spans_to_raw120(cal_spans)
    sku_scale = fit_sku_scale(cal_raw)

    ax = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)
    cal_ax = ax.anomaly_score(cal_raw, sku_scale)
    cal_ax_sorted = np.sort(cal_ax)
    n_cal = len(cal_ax_sorted)

    slp = SleeperStep2DTxNumpy(DEFAULT_SLEEPER_STEP_WEIGHTS_PATH)
    cal_slp_tok = slp.token_scores(cal_raw, sku_scale)  # (N, 16)
    cal_slp_max = cal_slp_tok.max(axis=1)
    cal_slp_sorted = np.sort(cal_slp_max)
    print(f"[Exp AO Eval] Calibrated Axial2D v2 & SleeperTokenTx on {n_cal} clean live 1214 spans!", flush=True)

    rng = np.random.default_rng(1049)
    results: Dict[str, Any] = {}
    print(f"{'Attack':24s} | {'Ax AUROC':>8s} | {'Ax Catch':>8s} | {'Ax Tok':>7s} | {'Slp AUROC':>9s} | {'Slp Catch':>9s} | {'Slp Tok':>7s}")
    print("-" * 92)
    for mode, spans in ao_spans.items():
        if not spans:
            continue
        raw = _spans_to_raw120(spans)
        sc_ax = ax.anomaly_score(raw, sku_scale)
        au_ax = round(_auroc(cal_ax, sc_ax), 4)
        cs_ax = np.searchsorted(cal_ax_sorted, sc_ax, side="left") / float(n_cal + 1)

        sc_slp = slp.token_scores(raw, sku_scale).max(axis=1)
        au_slp = round(_auroc(cal_slp_max, sc_slp), 4)
        cs_slp = np.searchsorted(cal_slp_sorted, sc_slp, side="left") / float(n_cal + 1)

        def _eval_eproc(cs):
            catches, stops, maxws = 0, [], []
            for _ in range(100):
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
            return round(catches / 100.0, 4), (med_sp * 16 if med_sp is not None else None), round(float(np.median(maxws)), 2)

        ax_catch, ax_tok, ax_w = _eval_eproc(cs_ax)
        slp_catch, slp_tok, slp_w = _eval_eproc(cs_slp)
        results[mode] = {
            "n_spans": len(sc_ax),
            "axial2d_auroc": au_ax,
            "axial2d_catch_rate": ax_catch,
            "axial2d_med_tokens": ax_tok,
            "axial2d_med_maxW": ax_w,
            "sleeper_auroc": au_slp,
            "sleeper_catch_rate": slp_catch,
            "sleeper_med_tokens": slp_tok,
            "sleeper_med_maxW": slp_w,
        }
        at_s = f"{ax_tok:4d}tok" if ax_tok is not None else "   —   "
        st_s = f"{slp_tok:4d}tok" if slp_tok is not None else "   —   "
        print(f"{mode:24s} | {au_ax:8.4f} | {ax_catch*100:7.1f}% | {at_s:>7s} | {au_slp:9.4f} | {slp_catch*100:8.1f}% | {st_s:>7s}")

    Path(args.out).write_text(json.dumps({
        "experiment": "suite104_exp_ao_zeroshot_neural_eval",
        "n_cal_live_clean_spans": n_cal,
        "results": results,
    }, indent=2) + "\n")
    print(f"[Exp AO Eval] WROTE {args.out}")


if __name__ == "__main__":
    main()
