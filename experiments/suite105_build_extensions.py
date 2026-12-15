#!/usr/bin/env python3
"""Build compact, canonical `suite105_frontier_deep_dives` dictionary from all
Suite 105 overnight 510 GB datacenter experiments (Exps AS through BD), to be merged into
`suite102_deepseek_v41_1214_datacenter_audit.json`.

Strictly strips internal paths and large raw span payloads so the public canonical JSON
stays compact, reproducible, and leak-free.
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


def build_suite105_extensions(scored_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Exp AS + AW: Hidden LoRA vs Coherent Steering/Abliteration vs MoE-FFN LoRA vs lm_head Quant
    exp_as = _load(scored_dir, "exp_as_hidden_lora_b200.json")
    exp_as_nn = _load(scored_dir, "exp_as_zeroshot_neural_eval.json")
    exp_aw = _load(scored_dir, "exp_aw_coherent_ffn_lmhead_b200.json")
    exp_aw_nn = _load(scored_dir, "exp_aw_zeroshot_neural_eval.json")
    if exp_as or exp_aw:
        def _merge_nn(src: Optional[dict], nn: Optional[dict]) -> Dict[str, Any]:
            regs = (src or {}).get("regimes") or {}
            nn_r = (nn or {}).get("results") or {}
            merged = {}
            for k, v in regs.items():
                row = {rk: rv for rk, rv in v.items() if rk not in ("preview_p0", "sample_p0")}
                if k in nn_r:
                    row["neural_zeroshot"] = nn_r[k]
                merged[k] = row
            return merged

        out["exp_as_aw_lora_steering_lmhead"] = {
            "n_cal_live_clean_spans": (exp_aw_nn or exp_as_nn or {}).get("n_cal_live_clean_spans"),
            "exp_as_random_attn_lora": _merge_nn(exp_as, exp_as_nn),
            "exp_aw_coherent_ffn_lmhead": _merge_nn(exp_aw, exp_aw_nn),
        }

    # 2. Exp AT: 1k -> 106.4k Context Referee Scaling & Silent 32k Context-Cap Fraud (4x H200 NVL)
    exp_at = _load(scored_dir, "exp_at_100k_context_scaling_h200.json")
    if exp_at:
        out["exp_at_100k_context_scaling"] = {
            k: v for k, v in exp_at.items() if k not in ("model", "path")
        }

    # 3. Exp AV + AV-LOPO: Reputation-Farming Sleeper Benchmark (0..80k Warmup) & 8M-Token Strict LOPO
    exp_av = _load(scored_dir, "exp_av_changepoint_conformal_sleeper.json")
    exp_av_lopo = _load(scored_dir, "exp_av_lopo_ablation.json")
    if exp_av or exp_av_lopo:
        out["exp_av_conformal_changepoint_and_lopo"] = {
            "exchangeable_split": exp_av,
            "strict_lopo_10_live_providers": exp_av_lopo,
        }

    # 4. Exp AX + BA + BB: Microarchitectural Hopper SM90 vs Blackwell SM100 Determinism Discovery
    ax_b200 = _load(scored_dir, "exp_ax_diag_b200.json")
    ax_h200 = _load(scored_dir, "exp_ax_diag_h200.json")
    ax_100k = _load(scored_dir, "exp_ax_vllm64584_100k_h200.json")
    ba_moe = _load(scored_dir, "exp_ba_h200_moe_determinism.json")
    ba_l05 = _load(scored_dir, "exp_ba_marlin_l0_l5.json")
    bb_b200 = _load(scored_dir, "exp_bb_vllm64584_b200.json")
    if ax_b200 or ax_h200 or ba_moe:
        out["exp_ax_ba_bb_silicon_determinism"] = {
            "b200_sm100_512_to_16k": ax_b200,
            "b200_sm100_4k_to_64k": bb_b200,
            "h200_sm90_512_to_16k": ax_h200,
            "h200_sm90_4k_to_100k": ax_100k,
            "h200_sm90_moe_backend_ablation": ba_moe,
            "h200_sm90_marlin_l0_l5_trace": ba_l05,
        }

    # 5. Exp AY: 31st Endpoint (`wafer/us`), `baseten`, `particle-ai/us/fast` & 24-Hr Dual-Silicon Re-Audit
    exp_ay = _load(scored_dir, "exp_ay_dual_silicon.json")
    if exp_ay:
        out["exp_ay_newcomers_and_24h_reaudit"] = {
            "n_endpoints": len(exp_ay),
            "endpoints": exp_ay,
        }

    # 6. Exp AZ: Real 510 GB `1214 <-> 1017` Confidence-Gated Hybrid Cascade (Oracle-Agreed Zero-Regret & Realistic)
    exp_az = _load(scored_dir, "exp_az_confidence_cascade_b200.json")
    exp_az_nn = _load(scored_dir, "exp_az_zeroshot_neural_eval.json")
    if exp_az:
        nn_r = (exp_az_nn or {}).get("results") or {}
        merged_az = {}
        for k, v in (exp_az.get("regimes") or {}).items():
            row = dict(v)
            if k in nn_r:
                row["neural_zeroshot"] = nn_r[k]
            merged_az[k] = row
        out["exp_az_confidence_gated_cascade"] = {
            "n_prompts": exp_az.get("n_prompts"),
            "max_tokens": exp_az.get("max_tokens"),
            "n_cal_live_clean_spans": (exp_az_nn or {}).get("n_cal_live_clean_spans"),
            "regimes": merged_az,
        }

    # 7. Exp BC: DeepSeek-V4.1 94.4 GiB Engram Dictionary Eviction & Attenuation Audit
    exp_bc = _load(scored_dir, "exp_bc_engram_eviction_b200.json")
    exp_bc_nn = _load(scored_dir, "exp_bc_zeroshot_neural_eval.json")
    if exp_bc:
        nn_r = (exp_bc_nn or {}).get("results") or {}
        merged_bc = {}
        for k, v in (exp_bc.get("regimes") or {}).items():
            row = dict(v)
            if k in nn_r:
                row["neural_zeroshot"] = nn_r[k]
            merged_bc[k] = row
        out["exp_bc_engram_eviction"] = {
            "engram_layer_ids": exp_bc.get("engram_layer_ids"),
            "n_cal_live_clean_spans": (exp_bc_nn or {}).get("n_cal_live_clean_spans"),
            "regimes": merged_bc,
        }

    # 8. Exp BD: Commitment Bandwidth vs Security (`COMMIT_K` & `LOGPROB_DECIMALS`) Ablation
    exp_bd = _load(scored_dir, "exp_bd_commit_bandwidth_ablation.json")
    if exp_bd:
        out["exp_bd_commit_bandwidth_ablation"] = exp_bd.get("results")

    return out
