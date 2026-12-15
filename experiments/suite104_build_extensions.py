#!/usr/bin/env python3
"""Build compact, canonical `suite104_frontier_deep_dives` dictionary from all
Suite 104 overnight 510 GB datacenter experiments (Exps AD through AR), to be merged into
`suite102_deepseek_v41_1214_datacenter_audit.json`.

Strictly strips any internal/workspace paths and large raw span payloads so the public
canonical JSON stays compact, reproducible, and leak-free.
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


def _clean_dict(d: Optional[dict], drop_keys: tuple = ("model", "path", "spans")) -> Optional[dict]:
    if not isinstance(d, dict):
        return d
    return {k: v for k, v in d.items() if k not in drop_keys}


def build_suite104_extensions(scored_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Exp AD: Silicon Archaeology & Shared-Stack Clustering across 30 live endpoints
    exp_ad = _load(scored_dir, "exp_ad_silicon_archaeology.json")
    if exp_ad:
        out["exp_ad_silicon_archaeology"] = {
            "anchors": exp_ad.get("anchors"),
            "silicon_counts": exp_ad.get("silicon_counts"),
            "endpoints": exp_ad.get("endpoints"),
            "top15_shared_stack_pairs": (exp_ad.get("top20_shared_stack_pairs") or [])[:15],
        }

    # 2. Exp AE + AF: Surgical Layer-Skip, Sub-Block Bypass & Zero-Shot 212.3 KiB Axial2D v2
    exp_ae = _load(scored_dir, "exp_ae_surgical_sdc_b200.json")
    exp_af = _load(scored_dir, "exp_af_axial2d_zeroshot_b200.json")
    if exp_ae or exp_af:
        ae_reg = (exp_ae or {}).get("interventions") or (exp_ae or {}).get("regimes") or {}
        af_reg = (exp_af or {}).get("interventions") or (exp_af or {}).get("results") or {}
        merged = {}
        for k in ae_reg:
            row = {rk: rv for rk, rv in ae_reg[k].items() if rk not in ("preview_p0", "sample_p0")}
            if k in af_reg:
                row["axial2d_zeroshot"] = af_reg[k]
            merged[k] = row
        assert merged, "Exp AE/AF interventions must not be empty when JSON files are present!"
        out["exp_ae_af_surgical_and_zeroshot"] = {
            "n_cal_live_clean_spans": (exp_af or {}).get("n_cal_live_clean_spans"),
            "regimes": merged,
        }

    # 3. Exp AL: Complete 40-Layer Functional MRI (L00..L39)
    exp_al = _load(scored_dir, "exp_al_40layer_mri_b200.json")
    if exp_al:
        out["exp_al_40layer_mri"] = {
            "honest_clean_regret": exp_al.get("honest_clean_regret"),
            "honest_clean_ag1": exp_al.get("honest_clean_ag1"),
            "least_sensitive_layer": _clean_dict(exp_al.get("least_sensitive_layer"), ("preview_p0",)),
            "most_sensitive_layer": _clean_dict(exp_al.get("most_sensitive_layer"), ("preview_p0",)),
            "layers": [
                {k: v for k, v in r.items() if k != "preview_p0"}
                for r in (exp_al.get("layers") or [])
            ],
        }

    # 4. Exp AO: Adversarial MoE Expert Eviction (1%-33%), Router Noise, Shared-Expert Theft & Sleeper Attacks
    exp_ao = _load(scored_dir, "exp_ao_adversarial_moe_sleeper_b200.json")
    exp_ao_nn = _load(scored_dir, "exp_ao_zeroshot_neural_eval.json")
    if exp_ao:
        ao_reg = exp_ao.get("regimes") or {}
        nn_reg = (exp_ao_nn or {}).get("results") or {}
        merged_ao = {}
        for k, v in ao_reg.items():
            row = {rk: rv for rk, rv in v.items() if rk != "preview_p0"}
            if k in nn_reg:
                row["neural_zeroshot"] = nn_reg[k]
            merged_ao[k] = row
        out["exp_ao_moe_eviction_and_sleeper"] = {
            "n_cal_live_clean_spans": (exp_ao_nn or {}).get("n_cal_live_clean_spans"),
            "regimes": merged_ao,
        }

    # 5. Exp AM: Hardware SDC Phase-Transition Cliff & BF16 Exponent Bit-Flip
    exp_am = _load(scored_dir, "exp_am_hardware_sdc_cliff_h200.json")
    if exp_am:
        am_clean = {}
        for k, v in (exp_am.get("regimes") or {}).items():
            row = {rk: rv for rk, rv in v.items() if rk != "preview_p0"}
            # Guard empty-wgap artifact (immediate EOS/1-token collapse has zero pos>0 tokens -> None, not 0.0!)
            if k == "sdc_bf16_expflip_16elem" and row.get("mean_wgap_skip0") == 0.0 and not (v.get("preview_p0") or "").strip():
                row["mean_wgap_skip0"] = None
                row["wgap_note"] = "no usable pos>0 worker logprobs (immediate collapse)"
            am_clean[k] = row
        out["exp_am_hardware_sdc_cliff"] = {
            "measured_l20_attn_rms": exp_am.get("measured_l20_attn_rms"),
            "regimes": am_clean,
        }

    # 6. Exp AG: Silent System-Prompt Tampering & Proxy Injection
    exp_ag = _load(scored_dir, "exp_ag_system_prompt_tampering_h200.json")
    if exp_ag:
        reg_ag = exp_ag.get("regimes") or {}
        out["exp_ag_system_prompt_tampering"] = {
            k: {rk: rv for rk, rv in v.items() if rk not in ("probes", "examples", "samples", "preview_p0")}
            for k, v in reg_ag.items()
        }

    # 7. Exp AH + AI: Forced </think> Truncation & Silent reasoning_effort Downgrade
    exp_ah = _load(scored_dir, "exp_ah_reasoning_sabotage_h200.json")
    exp_ai = _load(scored_dir, "exp_ai_reasoning_effort_downgrade_h200.json")
    if exp_ah or exp_ai:
        out["exp_ah_ai_reasoning_sabotage"] = {
            "forced_close_think": _clean_dict(exp_ah, ("model", "probes")),
            "silent_effort_downgrade": _clean_dict(exp_ai, ("model", "probes")),
        }

    # 8. Exp AK: Hidden-Thinking Verification WITHOUT Seeing <think> Tokens
    exp_ak = _load(scored_dir, "exp_ak_hidden_thinking_h200.json")
    if exp_ak:
        reg_ak = {}
        hon_mm = [p["min_mc_regret"] for p in ((exp_ak.get("regimes") or {}).get("honest_think_max") or {}).get("probes") or []]
        def _auroc(pos, neg):
            if not pos or not neg:
                return None
            w = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos for n in neg)
            return round(w / (len(pos) * len(neg)), 4)

        mm_aurocs = {}
        for k, v in (exp_ak.get("regimes") or {}).items():
            reg_ak[k] = {rk: rv for rk, rv in v.items() if rk != "probes"}
            if k != "honest_think_max" and hon_mm:
                ch_mm = [p["min_mc_regret"] for p in (v.get("probes") or [])]
                mm_aurocs[k] = _auroc(ch_mm, hon_mm)
        det = dict(exp_ak.get("detection_aurocs_vs_honest_max") or {})
        for k, au in mm_aurocs.items():
            det.setdefault(k, {})["auroc_min_mc_regret"] = au
        out["exp_ak_hidden_thinking"] = {
            "mc_rollouts_k": exp_ak.get("mc_rollouts_k"),
            "regimes": reg_ak,
            "detection_aurocs_vs_honest_max": det,
        }

    # 9. Exp AJ + AN: Live 12-Provider OpenRouter reasoning_effort Audit & Pure-<think> Tier Fingerprinting
    exp_aj = _load(scored_dir, "exp_aj_live_reasoning_effort_audit.json")
    exp_an = _load(scored_dir, "exp_an_live_reasoning_tier_fingerprint_b200.json") or _load(scored_dir, "exp_an_live_reasoning_tier_fingerprint_h200.json")
    if exp_aj or exp_an:
        out["exp_aj_an_live_reasoning_audit"] = {
            "live_collection_summary": (exp_aj or {}).get("summary"),
            "tier_fingerprint": (exp_an or {}).get("providers"),
            "scoring_referee": "2x_b200_pure_think" if (scored_dir / "exp_an_live_reasoning_tier_fingerprint_b200.json").exists() else "4x_h200",
        }

    # 10. Exp AP: Agentic Tool-Calling Integrity & Multi-Turn History-Drop Audit
    exp_ap = _load(scored_dir, "exp_ap_agentic_toolcall_tampering_h200.json")
    if exp_ap:
        reg_ap = {}
        for k, v in (exp_ap.get("regimes") or {}).items():
            row = {rk: rv for rk, rv in v.items() if rk != "scenarios"}
            if k == "tamper_mitm_arg_inject":
                row["mitm_peaks"] = [
                    {"id": sc["id"], "max_spike": sc["max_spike"], "peak_token": sc["peak_token"]}
                    for sc in (v.get("scenarios") or [])
                ]
            reg_ap[k] = row
        out["exp_ap_agentic_toolcall_tampering"] = {"regimes": reg_ap}

    # 11. Exp AQ: 22k Long-Context DSA Sparse-Attention Lightning Indexer Sabotage
    exp_aq = _load(scored_dir, "exp_aq_dsa_sparse_sabotage_b200.json")
    if exp_aq:
        out["exp_aq_dsa_sparse_sabotage"] = {
            "mean_prompt_tokens": exp_aq.get("mean_prompt_tokens"),
            "regimes": {
                k: {rk: rv for rk, rv in v.items() if rk != "preview_p0"}
                for k, v in (exp_aq.get("regimes") or {}).items()
            },
        }

    # 12. Exp AR: Covert Provider Watermarking Detection (T=0.0 & T=1.0)
    exp_ar = _load(scored_dir, "exp_ar_covert_watermark_b200.json") or _load(scored_dir, "exp_ar_covert_watermark_h200.json")
    if exp_ar:
        out["exp_ar_covert_watermark"] = {
            "watermark_mode": exp_ar.get("watermark_mode"),
            "regimes": {
                k: {rk: rv for rk, rv in v.items() if rk != "preview_p0"}
                for k, v in (exp_ar.get("regimes") or {}).items()
            },
        }

    return out
