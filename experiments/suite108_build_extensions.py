#!/usr/bin/env python3
"""Build compact, canonical `suite108_frontier_deep_dives` dictionary from all
Suite 108 overnight 510 GB datacenter experiments (Exps BV through CB), to be merged into
`suite102_deepseek_v41_1214_datacenter_audit.json`.

Strictly strips internal paths and large raw span payloads so the public canonical JSON
stays compact, reproducible, validated, and leak-free.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def _load(scored_dir: Path, name: str) -> Optional[dict]:
    p = scored_dir / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def build_suite108_extensions(scored_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Exp BV: 384-Expert MoE Router & Shared-Expert Sabotage Audit (4x H200 + zero-shot Axial2D)
    bv = _load(scored_dir, "exp_bv_moe_router_h200.json")
    bv_nn = _load(scored_dir, "exp_bv_zeroshot_neural_eval.json")
    if bv:
        regs = {}
        nn_r = (bv_nn or {}).get("results") or {}
        for k, v in (bv.get("regimes") or {}).items():
            row = dict(v)
            if k in nn_r:
                row["neural_zeroshot"] = nn_r[k]
            regs[k] = row
        out["exp_bv_moe_router_and_shared_expert"] = {
            "gpu": bv.get("gpu"),
            "n_prompts": bv.get("n_prompts"),
            "max_tokens": bv.get("max_tokens"),
            "neural_n_cal_k20": (bv_nn or {}).get("n_cal"),
            "regimes": regs,
        }

    # 2. Exp BW: Live Cloud T=1.0, top_p=1.0 Dual-Silicon Sampler-Integrity Audit (B200 + H200)
    bw_b = _load(scored_dir, "exp_bw_live_t1_scored_b200.json")
    bw_h = _load(scored_dir, "exp_bw_live_t1_scored_h200.json")
    if bw_b or bw_h:
        def _clean_bw(d: Optional[dict]) -> Optional[dict]:
            if not d:
                return None
            return {
                "collected_utc": d.get("collected_utc"),
                "referee_gpu": d.get("referee_gpu"),
                "n_total_live_requests": d.get("n_total_live_requests"),
                "n_usable_live_replies": d.get("n_usable_live_replies"),
                "out_of_top20_tokens": d.get("n_missing_tokens"),
                "endpoints": d.get("endpoints"),
            }
        out["exp_bw_live_t1_sampler_audit"] = {
            "b200_sm100": _clean_bw(bw_b),
            "h200_sm90": _clean_bw(bw_h),
        }

    # 3. Exp BX: Architectural Component Precision-Fault Atlas (2x B200 + zero-shot Axial2D)
    bx = _load(scored_dir, "exp_bx_component_faults_b200.json")
    bx_nn = _load(scored_dir, "exp_bx_zeroshot_neural_eval.json")
    if bx:
        regs = {}
        nn_r = (bx_nn or {}).get("results") or {}
        for k, v in (bx.get("regimes") or {}).items():
            row = dict(v)
            if k in nn_r:
                row["neural_zeroshot"] = nn_r[k]
            regs[k] = row
        out["exp_bx_component_fault_atlas"] = {
            "gpu": bx.get("gpu"),
            "n_prompts": bx.get("n_prompts"),
            "max_tokens": bx.get("max_tokens"),
            "neural_n_cal_k20": (bx_nn or {}).get("n_cal"),
            "regimes": regs,
        }

    # 4. Exp BY: Split-Model <think> CoT Cheating & Forced </think> Cap Audit (4x H200)
    by = _load(scored_dir, "exp_by_split_cot_h200.json")
    if by:
        out["exp_by_split_model_cot_cheating"] = {
            "gpu": by.get("gpu"),
            "n_problems": by.get("n_problems"),
            "regimes": by.get("regimes"),
        }

    # 5. Exp BZ + BZ-2: Norm-Matched, Non-Sink Median Norm & Pairwise-Cosine 4-Stream mHC Dissection (4x H200)
    bz = _load(scored_dir, "exp_bz_mhc_norm_readout_h200.json")
    bz2 = _load(scored_dir, "exp_bz2_nonsink_mhc_h200.json")
    if bz:
        out["exp_bz_mhc_norm_and_cosine_anatomy"] = {
            "gpu": bz.get("gpu"),
            "n_prompts": bz.get("n_prompts"),
            "max_tokens": bz.get("max_tokens"),
            "equal_l2_sigma": bz.get("equal_l2_sigma"),
            "live_stream_norms_all40": bz.get("live_stream_norms_all40"),
            "regimes": bz.get("regimes"),
            "nonsink_control_bz2": {
                "nonsink_norms_all40": bz2.get("nonsink_norms_all40"),
                "regimes": bz2.get("regimes"),
            } if bz2 else None,
        }

    # 6. Exps CA & CB: Unified 40-Layer Per-Token RMS S-Curve, 11-Regime Sampler Atlas & Prefill-Scored BoN-64
    # Note: Exp CA Part A (single-layer L20 steering) is intentionally omitted here because Exp CB Part A
    # supersedes it with a full 40-layer per-token RMS ladder across 0.00-0.10.
    ca = _load(scored_dir, "exp_ca_matched_t1_b200.json")
    ca_nn = _load(scored_dir, "exp_ca_zeroshot_neural_eval.json")
    cb = _load(scored_dir, "exp_cb_40layer_scurve_sampler_b200.json")
    cb_nn = _load(scored_dir, "exp_cb_zeroshot_neural_eval.json")
    if ca or cb:
        ca_bon = dict((ca or {}).get("part_b_best_of_64_prefill_scored") or {})
        ca_nn_r = (ca_nn or {}).get("results") or {}
        if "strategies" in ca_bon:
            strats = {}
            for k, v in ca_bon["strategies"].items():
                row = dict(v)
                if f"partB_{k}" in ca_nn_r:
                    row["neural_zeroshot"] = ca_nn_r[f"partB_{k}"]
                strats[k] = row
            ca_bon["strategies"] = strats

        cb_steer = {}
        cb_samp = {}
        cb_nn_r = (cb_nn or {}).get("results") or {}
        for k, v in ((cb or {}).get("part_a_all40_pertok_rms_steer_t1") or {}).items():
            row = dict(v)
            if f"steer_{k}" in cb_nn_r:
                row["neural_zeroshot"] = cb_nn_r[f"steer_{k}"]
            cb_steer[k] = row
        for k, v in ((cb or {}).get("part_b_sampler_calibration_atlas") or {}).items():
            row = dict(v)
            if f"sampler_{k}" in cb_nn_r:
                row["neural_zeroshot"] = cb_nn_r[f"sampler_{k}"]
            cb_samp[k] = row

        out["exp_ca_cb_unified_t1_scurve_sampler_and_bon64"] = {
            "gpu": (cb or ca or {}).get("gpu"),
            "neural_n_cal_k20": (cb_nn or ca_nn or {}).get("n_cal"),
            "exp_cb_all40_pertok_rms_steer_t1": cb_steer,
            "exp_cb_sampler_calibration_atlas": cb_samp,
            "exp_ca_prefill_best_of_64": ca_bon,
        }

    return out
