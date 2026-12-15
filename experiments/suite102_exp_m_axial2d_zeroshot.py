#!/usr/bin/env python3
"""Suite 102 Experiment M: Zero-Shot Transfer of 213 KB Axial2D v2 & UniversalScaleTx v2
onto 510 GB 2x NVIDIA B200 (SM100) DeepSeek-v4.1-Flash-1214 Logprob Spans.

No fine-tuning, no retraining, no model-specific thresholds:
- Evaluates the shipped pure-NumPy `Axial2DScaleTxNumpy` (187,159 params, 213 KB) and
  `UniversalScaleTxNumpy` (826,713 params, 1.5 MB), both trained exclusively on <=32B models,
  zero-shot on 1,968 real 16x20 logprob spans scored by a 510 GB 2x B200 referee across
  15 live OpenRouter endpoints (10 clean 1214, 2 disclosed-FP4 1214, 3 wrong-checkpoint 1017).
- Uses strict Leave-One-Provider-Out (LOPO) calibration across the 10 clean 1214 endpoints
  and computes both span-level and prompt-block-level (independent across prompts)
  `MultiPowerConformalEProcess` wealth + AUROC + full-top20-only sensitivity check.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from llmverify.metrics import RefStep
from llmverify.neural import (
    DEFAULT_AXIAL2D_WEIGHTS_PATH,
    DEFAULT_WEIGHTS_PATH,
    Axial2DScaleTxNumpy,
    UniversalScaleTxNumpy,
    extract_span_raw120,
    fit_sku_scale,
)
from llmverify.stats import MultiPowerConformalEProcess

CLEAN_1214_ENDPOINTS = [
    "1214:deepseek",
    "1214:cloudflare",
    "1214:parasail/fp8",
    "1214:primeintellect",
    "1214:makora/fp8",
    "1214:modal",
    "1214:cohere/fp8",
    "1214:inferact-vllm",
    "1214:pareto-inference/fp8",
    "1214:particle-ai/us",
]
FP4_1214_ENDPOINTS = [
    "1214:relace/fp4",
    "1214:relace/prime",
]
WRONG_1017_ENDPOINTS = [
    "1017:cohere/fp8",
    "1017:coreweave/fp8",
    "1017:nebius/fp4",
]


def _auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    neg = np.asarray(neg, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    # Mann-Whitney U / (n_neg * n_pos), vectorized via searchsorted on sorted neg
    sneg = np.sort(neg)
    gt = np.searchsorted(sneg, pos, side="left")
    ge = np.searchsorted(sneg, pos, side="right")
    ties = ge - gt
    u = float(np.sum(gt + 0.5 * ties))
    return u / float(len(neg) * len(pos))


def _spans_to_raw120(spans: List[dict]) -> Tuple[np.ndarray, List[str], np.ndarray]:
    raws: List[np.ndarray] = []
    pids: List[str] = []
    min_ks: List[int] = []
    for sp in spans:
        steps = sp["steps"]
        worker_tops = [[(int(t), float(lp)) for t, lp in st["prov_top"]] for st in steps]
        ref_steps = [
            RefStep(
                top=[(int(t), float(lp)) for t, lp in st["ref_top"]],
                lp=float(st["ref_lp"]),
            )
            for st in steps
        ]
        raws.append(extract_span_raw120(worker_tops, ref_steps, span_len=16))
        pids.append(str(sp["prompt_id"]))
        min_ks.append(min(len(w) for w in worker_tops) if worker_tops else 0)
    return np.stack(raws, axis=0), pids, np.asarray(min_ks, dtype=np.int32)


def _prompt_means(scores: np.ndarray, pids: List[str]) -> Tuple[np.ndarray, List[str]]:
    by_pid: Dict[str, List[float]] = {}
    for s, pid in zip(scores, pids):
        by_pid.setdefault(pid, []).append(float(s))
    ordered_pids = sorted(by_pid.keys())
    return np.asarray([float(np.mean(by_pid[p])) for p in ordered_pids], dtype=np.float64), ordered_pids


def _conformal_martingale_max(cal_scores: np.ndarray, test_scores: np.ndarray) -> Tuple[float, float, int]:
    """Run MultiPowerConformalEProcess over test_scores calibrated against cal_scores.
    Returns (max_wealth, final_wealth, first_hit_1000_idx_or_minus1).
    """
    cal = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n_cal = len(cal)
    ep = MultiPowerConformalEProcess()
    max_w = 1.0
    hit_1000 = -1
    for i, s in enumerate(test_scores):
        # Strictly conservative conformal score in [0, 1): fraction of cal strictly < s
        idx = int(np.searchsorted(cal, float(s), side="left"))
        conf_score = idx / (n_cal + 1.0)
        ep.update(conf_score)
        w = ep.wealth
        if w > max_w:
            max_w = w
        if hit_1000 < 0 and w >= 1000.0:
            hit_1000 = i + 1
    return float(max_w), float(ep.wealth), int(hit_1000)


def evaluate_model(
    name: str,
    model,
    weights_bytes: int,
    ep_raw: Dict[str, np.ndarray],
    ep_pids: Dict[str, List[str]],
    ep_mink: Dict[str, np.ndarray],
) -> dict:
    # Measure pure-NumPy inference speed on all 1,968 spans using all-clean scale
    all_clean_raw = np.concatenate([ep_raw[e] for e in CLEAN_1214_ENDPOINTS], axis=0)
    full_scale = fit_sku_scale(all_clean_raw, model.scale_floors)
    all_raw = np.concatenate(list(ep_raw.values()), axis=0)
    t0 = time.perf_counter()
    _ = model.anomaly_score(all_raw, full_scale)
    t_sec = time.perf_counter() - t0
    ms_per_span = (t_sec * 1000.0) / float(len(all_raw))

    # Precompute all-clean calibration scores (for non-clean endpoints)
    full_cal_span = model.anomaly_score(all_clean_raw, full_scale)
    full_cal_prompt_parts: List[np.ndarray] = []
    for e in CLEAN_1214_ENDPOINTS:
        sc_e = model.anomaly_score(ep_raw[e], full_scale)
        pm_e, _ = _prompt_means(sc_e, ep_pids[e])
        full_cal_prompt_parts.append(pm_e)
    full_cal_prompt = np.concatenate(full_cal_prompt_parts, axis=0)

    # Full-top20-only subset calibration (controlling for any prov_k < 20 truncation!)
    clean_k20_mask_parts = [ep_raw[e][ep_mink[e] == 20] for e in CLEAN_1214_ENDPOINTS]
    all_clean_k20 = np.concatenate(clean_k20_mask_parts, axis=0)
    k20_scale = fit_sku_scale(all_clean_k20, model.scale_floors)
    full_cal_k20_span = model.anomaly_score(all_clean_k20, k20_scale)

    rows = []
    lopo_clean_span_scores: List[np.ndarray] = []
    lopo_clean_prompt_scores: List[np.ndarray] = []

    ordered_eps = CLEAN_1214_ENDPOINTS + FP4_1214_ENDPOINTS + WRONG_1017_ENDPOINTS
    for ep_name in ordered_eps:
        role = (
            "clean_1214"
            if ep_name in CLEAN_1214_ENDPOINTS
            else ("disclosed_fp4_1214" if ep_name in FP4_1214_ENDPOINTS else "wrong_checkpoint_1017")
        )
        raw = ep_raw[ep_name]
        pids = ep_pids[ep_name]
        mink = ep_mink[ep_name]

        if role == "clean_1214":
            others = [o for o in CLEAN_1214_ENDPOINTS if o != ep_name]
            cal_raw = np.concatenate([ep_raw[o] for o in others], axis=0)
            scale = fit_sku_scale(cal_raw, model.scale_floors)
            cal_span = model.anomaly_score(cal_raw, scale)
            cal_prompt_parts = []
            for o in others:
                sc_o = model.anomaly_score(ep_raw[o], scale)
                pm_o, _ = _prompt_means(sc_o, ep_pids[o])
                cal_prompt_parts.append(pm_o)
            cal_prompt = np.concatenate(cal_prompt_parts, axis=0)
            test_span = model.anomaly_score(raw, scale)
            lopo_clean_span_scores.append(test_span)
        else:
            scale = full_scale
            cal_span = full_cal_span
            cal_prompt = full_cal_prompt
            test_span = model.anomaly_score(raw, scale)

        test_prompt, ordered_pids = _prompt_means(test_span, pids)
        if role == "clean_1214":
            lopo_clean_prompt_scores.append(test_prompt)

        auroc_span = _auroc(cal_span, test_span)
        auroc_prompt = _auroc(cal_prompt, test_prompt)
        w_span_max, w_span_final, hit_span = _conformal_martingale_max(cal_span, test_span)
        w_prompt_max, w_prompt_final, hit_prompt = _conformal_martingale_max(cal_prompt, test_prompt)

        # Full-top20-only check
        k20_raw = raw[mink == 20]
        if len(k20_raw) > 0:
            if role == "clean_1214":
                others_k20 = np.concatenate([ep_raw[o][ep_mink[o] == 20] for o in CLEAN_1214_ENDPOINTS if o != ep_name], axis=0)
                sc_k20_scale = fit_sku_scale(others_k20, model.scale_floors)
                cal_k20 = model.anomaly_score(others_k20, sc_k20_scale)
                test_k20 = model.anomaly_score(k20_raw, sc_k20_scale)
            else:
                cal_k20 = full_cal_k20_span
                test_k20 = model.anomaly_score(k20_raw, k20_scale)
            auroc_k20 = _auroc(cal_k20, test_k20)
            mean_k20 = float(np.mean(test_k20))
        else:
            auroc_k20 = float("nan")
            mean_k20 = float("nan")

        # Raw RMS logprob diff over the span (for context)
        diff = raw.reshape(len(raw), 16, 20, 6)[:, :, :, 2]
        rms_diff_mean = float(np.mean(np.sqrt(np.mean(diff * diff, axis=(1, 2)))))

        rows.append(
            {
                "endpoint": ep_name,
                "role": role,
                "n_spans": int(len(raw)),
                "n_spans_k20": int(len(k20_raw)),
                "n_prompts": int(len(ordered_pids)),
                "rms_diff_mean": round(rms_diff_mean, 5),
                "mean_score": round(float(np.mean(test_span)), 5),
                "p50_score": round(float(np.median(test_span)), 5),
                "p95_score": round(float(np.percentile(test_span, 95)), 5),
                "auroc_span": round(float(auroc_span), 4),
                "auroc_prompt": round(float(auroc_prompt), 4),
                "auroc_k20_only": round(float(auroc_k20), 4) if math.isfinite(auroc_k20) else None,
                "mean_score_k20_only": round(float(mean_k20), 5) if math.isfinite(mean_k20) else None,
                "martingale_prompt_max": round(w_prompt_max, 3) if w_prompt_max < 1e9 else float(f"{w_prompt_max:.3e}"),
                "martingale_prompt_hit1000_at": hit_prompt,
                "martingale_span_max": round(w_span_max, 3) if w_span_max < 1e9 else float(f"{w_span_max:.3e}"),
                "martingale_span_hit1000_at": hit_span,
            }
        )

    clean_lopo_span = np.concatenate(lopo_clean_span_scores, axis=0)
    clean_lopo_prompt = np.concatenate(lopo_clean_prompt_scores, axis=0)
    fp4_span = np.concatenate([model.anomaly_score(ep_raw[e], full_scale) for e in FP4_1214_ENDPOINTS], axis=0)
    w1017_span = np.concatenate([model.anomaly_score(ep_raw[e], full_scale) for e in WRONG_1017_ENDPOINTS], axis=0)
    fp4_prompt = np.concatenate([_prompt_means(model.anomaly_score(ep_raw[e], full_scale), ep_pids[e])[0] for e in FP4_1214_ENDPOINTS], axis=0)
    w1017_prompt = np.concatenate([_prompt_means(model.anomaly_score(ep_raw[e], full_scale), ep_pids[e])[0] for e in WRONG_1017_ENDPOINTS], axis=0)

    clean_rows = [r for r in rows if r["role"] == "clean_1214"]
    fp4_rows = [r for r in rows if r["role"] == "disclosed_fp4_1214"]
    w1017_rows = [r for r in rows if r["role"] == "wrong_checkpoint_1017"]

    return {
        "model_name": name,
        "param_count": int(model.param_count),
        "weights_bytes": int(weights_bytes),
        "weights_kib": round(weights_bytes / 1024.0, 1),
        "cpu_ms_per_span": round(ms_per_span, 3),
        "sku_scale_all_clean": [round(float(v), 5) for v in full_scale],
        "summary": {
            "clean_1214_lopo_prompt_fa_at_1000": sum(1 for r in clean_rows if r["martingale_prompt_max"] >= 1000.0),
            "clean_1214_lopo_prompt_max_wealth": max(r["martingale_prompt_max"] for r in clean_rows),
            "clean_1214_lopo_span_fa_at_1000": sum(1 for r in clean_rows if r["martingale_span_max"] >= 1000.0),
            "clean_1214_lopo_span_max_wealth": max(r["martingale_span_max"] for r in clean_rows),
            "wrong_1017_detected_prompt_at_1000": sum(1 for r in w1017_rows if r["martingale_prompt_max"] >= 1000.0),
            "wrong_1017_detected_span_at_1000": sum(1 for r in w1017_rows if r["martingale_span_max"] >= 1000.0),
            "fp4_detected_prompt_at_1000": sum(1 for r in fp4_rows if r["martingale_prompt_max"] >= 1000.0),
            "fp4_detected_span_at_1000": sum(1 for r in fp4_rows if r["martingale_span_max"] >= 1000.0),
            "pooled_auroc_wrong1017_vs_clean_span": round(_auroc(clean_lopo_span, w1017_span), 4),
            "pooled_auroc_wrong1017_vs_clean_prompt": round(_auroc(clean_lopo_prompt, w1017_prompt), 4),
            "pooled_auroc_fp4_vs_clean_span": round(_auroc(clean_lopo_span, fp4_span), 4),
            "pooled_auroc_fp4_vs_clean_prompt": round(_auroc(clean_lopo_prompt, fp4_prompt), 4),
            "clean_mean_score": round(float(np.mean(clean_lopo_span)), 5),
            "fp4_mean_score": round(float(np.mean(fp4_span)), 5),
            "wrong1017_mean_score": round(float(np.mean(w1017_span)), 5),
        },
        "endpoints": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 102 Exp M: Zero-Shot Axial2D v2 & UniversalScaleTx v2 on 510 GB B200 spans")
    ap.add_argument("--spans", required=True, help="Path to exp_m_axial2d_b200_spans.json")
    ap.add_argument("--out", required=True, help="Output JSON path")
    args = ap.parse_args()

    data = json.loads(Path(args.spans).read_text())
    ep_raw: Dict[str, np.ndarray] = {}
    ep_pids: Dict[str, List[str]] = {}
    ep_mink: Dict[str, np.ndarray] = {}
    total_spans = 0
    for ep_name, spans in data.items():
        raw, pids, mink = _spans_to_raw120(spans)
        ep_raw[ep_name] = raw
        ep_pids[ep_name] = pids
        ep_mink[ep_name] = mink
        total_spans += len(spans)

    axial = Axial2DScaleTxNumpy()
    univ = UniversalScaleTxNumpy()

    res_axial = evaluate_model(
        "Axial2DScaleTx_v2",
        axial,
        DEFAULT_AXIAL2D_WEIGHTS_PATH.stat().st_size,
        ep_raw,
        ep_pids,
        ep_mink,
    )
    res_univ = evaluate_model(
        "UniversalScaleTx_v2",
        univ,
        DEFAULT_WEIGHTS_PATH.stat().st_size,
        ep_raw,
        ep_pids,
        ep_mink,
    )

    out = {
        "experiment": "suite102_exp_m_neural_zeroshot_510gb",
        "description": (
            "Zero-shot transfer of shipped pure-NumPy neural verifiers (trained exclusively on <=32B models) "
            "onto 1,968 real 16x20 logprob spans scored by a 510 GB 2x NVIDIA B200 (SM100) referee "
            "across 15 live OpenRouter endpoints."
        ),
        "n_endpoints": len(data),
        "n_total_spans": total_spans,
        "target_model_gb": 510.3,
        "models": {
            "axial2d_v2": res_axial,
            "universal_v2": res_univ,
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")

    for key in ("axial2d_v2", "universal_v2"):
        m = out["models"][key]
        s = m["summary"]
        print(f"\n=== {m['model_name']} ({m['param_count']:,} params, {m['weights_kib']} KiB, {m['cpu_ms_per_span']} ms/span) ===")
        print(f"  SKU scale (all clean): {m['sku_scale_all_clean']}")
        print(f"  Clean LOPO prompt FA@1000: {s['clean_1214_lopo_prompt_fa_at_1000']}/10 (max W={s['clean_1214_lopo_prompt_max_wealth']})")
        print(f"  Clean LOPO span   FA@1000: {s['clean_1214_lopo_span_fa_at_1000']}/10 (max W={s['clean_1214_lopo_span_max_wealth']})")
        print(f"  Wrong 1017 AUROC span/prompt: {s['pooled_auroc_wrong1017_vs_clean_span']} / {s['pooled_auroc_wrong1017_vs_clean_prompt']} | det@1000 prompt={s['wrong_1017_detected_prompt_at_1000']}/3 span={s['wrong_1017_detected_span_at_1000']}/3")
        print(f"  FP4 1214   AUROC span/prompt: {s['pooled_auroc_fp4_vs_clean_span']} / {s['pooled_auroc_fp4_vs_clean_prompt']} | det@1000 prompt={s['fp4_detected_prompt_at_1000']}/2 span={s['fp4_detected_span_at_1000']}/2")
        for r in m["endpoints"]:
            print(
                f"    {r['endpoint']:26s} [{r['role']:21s}] n={r['n_spans']:3d}({r['n_prompts']:2d}p) "
                f"mean={r['mean_score']:.4f} auc_s={r['auroc_span']:.4f} auc_p={r['auroc_prompt']:.4f} "
                f"k20_auc={str(r['auroc_k20_only']):>6s} W_p={str(r['martingale_prompt_max']):>10s} (hit@{r['martingale_prompt_hit1000_at']})"
            )


if __name__ == "__main__":
    main()
