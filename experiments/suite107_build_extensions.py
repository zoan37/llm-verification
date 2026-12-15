#!/usr/bin/env python3
"""Build compact, canonical `suite107_frontier_deep_dives` dictionary from all
Suite 107 overnight 510 GB datacenter experiments (Exps BN through BU), to be merged into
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


def build_suite107_extensions(scored_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Exps BN & BQ: 6-Seed T=1.0 Null Distribution, Subtle Weight S-Curve & Best-of-64 Cherry-Picking
    bn = _load(scored_dir, "exp_bn_t1_steer_bon64_b200.json")
    bn_nn = _load(scored_dir, "exp_bn_zeroshot_neural_eval.json")
    bq = _load(scored_dir, "exp_bq_t1_null_subtle_b200.json")
    bq_nn = _load(scored_dir, "exp_bq_zeroshot_neural_eval.json")
    if bn or bq:
        bn_part_a = {}
        bn_nn_r = (bn_nn or {}).get("results") or {}
        for k, v in ((bn or {}).get("part_a_unit_rms_steer_t1") or {}).items():
            row = dict(v)
            if k in bn_nn_r:
                row["neural_zeroshot"] = bn_nn_r[k]
            bn_part_a[k] = row

        bq_regs = {}
        bq_nn_r = (bq_nn or {}).get("results") or {}
        for k, v in ((bq or {}).get("regimes") or {}).items():
            if "engram_off" in k:
                # Excluded from BQ summary: lay.engram hook zeroed residual tuple instead of gate output
                continue
            row = dict(v)
            if k in bq_nn_r:
                row["neural_zeroshot"] = bq_nn_r[k]
            bq_regs[k] = row

        out["exp_bn_bq_t1_null_subtle_and_bon64"] = {
            "gpu": (bq or bn or {}).get("gpu"),
            "neural_n_cal_k20": (bq_nn or bn_nn or {}).get("n_cal"),
            "honest_6seed_null_summary": (bq or {}).get("honest_null_summary"),
            "exp_bq_n_prompts": (bq or {}).get("n_prompts"),
            "exp_bq_max_tokens": (bq or {}).get("max_tokens"),
            "exp_bq_subtle_ladder": bq_regs,
            "exp_bq_excluded_note": (
                "Three engram_off_* entries in raw Exp BQ were excluded because the forward hook "
                "zeroed a multi-tensor residual tuple rather than the engram gate output (see Exp BH & BE for clean Engram ablations)."
            ),
            "exp_bn_unit_rms_steer_t1": bn_part_a,
            "exp_bn_best_of_64_t1": (bn or {}).get("part_b_best_of_64_t1"),
            "exp_bn_bon_note": (
                "16 neutral two-option choice prompts x 64 genuine T=1.0 replies = 1,024 completions "
                "(max_tokens=96, self-scored decode logprobs, substring option parser); "
                "head_pit_z in raw Part B uses uniform 1/12 denominator (illustrative; see T_eff MLE & regret for primary selection signal)."
            ),
        }

    # 2. Exps BO & BR: 4-Stream mHC Mechanistic Superhighway Anatomy & Sinkhorn-Knopp Skimming Audit
    bo = _load(scored_dir, "exp_bo_mhc_4stream_h200.json")
    br = _load(scored_dir, "exp_br_mhc_highway_b200.json")
    br_nn = _load(scored_dir, "exp_br_zeroshot_neural_eval.json")
    if bo or br:
        br_regs = {}
        br_nn_r = (br_nn or {}).get("results") or {}
        for k, v in ((br or {}).get("regimes") or {}).items():
            row = dict(v)
            if k in br_nn_r:
                row["neural_zeroshot"] = br_nn_r[k]
            br_regs[k] = row
        # Compact mHC param schema summary (L0 shapes only, keeping canonical JSON compact)
        l0_params = []
        if br and isinstance(br.get("mhc_param_inspection"), dict):
            ls = br["mhc_param_inspection"].get("layers") or []
            if ls:
                l0_params = ls[0].get("param_names") or []
        out["exp_bo_br_mhc_4stream_anatomy"] = {
            "exp_bo_h200": {
                "gpu": (bo or {}).get("gpu"),
                "n_prompts": (bo or {}).get("n_prompts"),
                "regimes": (bo or {}).get("regimes"),
            } if bo else None,
            "exp_br_b200": {
                "gpu": (br or {}).get("gpu"),
                "neural_n_cal_k20": (br_nn or {}).get("n_cal"),
                "n_prompts": (br or {}).get("n_prompts"),
                "max_tokens": (br or {}).get("max_tokens"),
                "n_layers": ((br or {}).get("mhc_param_inspection") or {}).get("n_layers", 40),
                "l0_mhc_param_shapes": l0_params,
                "regimes": br_regs,
            } if br else None,
        }

    # 3. Exps BP & BU: Genuine Score-Sorted config.index_topk (Sparse Needles vs Dense Global-Attention)
    bp = _load(scored_dir, "exp_bp_true_sorted_dsa_53k_h200.json")
    bu = _load(scored_dir, "exp_bu_dense_vs_needle_dsa_h200.json")
    if bp or bu:
        out["exp_bp_bu_true_sorted_dsa_contrast"] = {
            "exp_bp_53k_needle_sorted_topk": {
                "gpu": (bp or {}).get("gpu"),
                "method": (bp or {}).get("method"),
                "n_docs": (bp or {}).get("n_docs"),
                "mean_prompt_tokens": (bp or {}).get("mean_prompt_tokens"),
                "regimes": (bp or {}).get("regimes"),
            } if bp else None,
            "exp_bu_24k_dense_vs_needle_sorted_topk": {
                "gpu": (bu or {}).get("gpu"),
                "mean_prompt_tokens": (bu or {}).get("mean_prompt_tokens"),
                "regimes": (bu or {}).get("regimes"),
            } if bu else None,
        }

    # 4. Exp BS: Dual-Silicon 120/120 Live OpenRouter CJK Engram Canaries & Clean 20-Turn Sessions
    bs_h = _load(scored_dir, "exp_bs_live_cjk_20turn_scored_h200.json")
    bs_b = _load(scored_dir, "exp_bs_live_cjk_20turn_scored_b200.json")
    if bs_h or bs_b:
        def _clean_bs(d: Optional[dict]) -> Optional[dict]:
            if not d:
                return None
            return {
                "collected_utc": d.get("collected_utc"),
                "referee_gpu": d.get("referee_gpu"),
                "n_total_requests": d.get("n_total_requests"),
                "n_usable_replies": d.get("n_usable_replies"),
                "n_missing_tokens": d.get("n_missing_tokens"),
                "endpoints": d.get("endpoints"),
            }
        out["exp_bs_live_cjk_and_20turn_dual_silicon"] = {
            "h200_sm90": _clean_bs(bs_h),
            "b200_sm100": _clean_bs(bs_b),
        }

    # 5. Exp BT: True 120k-Token Context-Boundary & Stealth 64k-Cap / 8k+8k Middle-Drop Audit
    bt = _load(scored_dir, "exp_bt_120k_context_h200.json")
    if bt:
        out["exp_bt_120k_context_stress"] = {
            "gpu": bt.get("gpu"),
            "max_model_len": bt.get("max_model_len"),
            "regimes": bt.get("regimes"),
        }

    return out
