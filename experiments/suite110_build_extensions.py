#!/usr/bin/env python3
"""Master-JSON extension builder for Suites 110 & 111 Frontier Multimodal, Speculative, Weight-Quantization
& Multi-Turn Agentic Deep-Dives (Exps CJ-v2, CK-v4, CL, CM, CN, CO, CP)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load(p: Path) -> Optional[Dict[str, Any]]:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _attach_neural(regimes: Dict[str, Any], neu: Optional[Dict[str, Any]]) -> None:
    if not neu or not isinstance(neu.get("results"), dict):
        return
    for k, row in regimes.items():
        if isinstance(row, dict) and k in neu["results"]:
            row["neural_zeroshot"] = neu["results"][k]


def _mwu_greater_pvalue(x: List[float], y: List[float]) -> float:
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 1.0
    combined = sorted([(v, 0) for v in x] + [(v, 1) for v in y], key=lambda t: t[0])
    n = nx + ny
    ranks = [0.0] * n
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_rank
        t = j - i
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j
    rx = sum(r for r, (_, grp) in zip(ranks, combined) if grp == 0)
    u = rx - nx * (nx + 1) / 2.0
    mu = nx * ny / 2.0
    var = nx * ny * ((n + 1) - tie_corr / (n * (n - 1))) / 12.0 if n > 1 else 0.0
    if var <= 0.0:
        return 1.0
    z = (u - mu - 0.5) / math.sqrt(var)
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def build_suite110_111_extensions(scored_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # Exp CJ-v2: 40-layer mHC safetensors anatomy + TRUE online K=4 lossy speculative decoding
    cj = _load(scored_dir / "exp_cj_mhc_weights_spec_h200.json")
    cj_n = _load(scored_dir / "exp_cj_zeroshot_neural_eval.json")
    if cj:
        _attach_neural(cj.get("lossy_spec_regimes") or {}, cj_n)
        out["exp_cj_mhc_weights_and_lossy_spec"] = cj

    # Exp CK-v4: 510 GB Native Multimodal VLM Verification + Zero-Shot Axial2D v2
    ck = _load(scored_dir / "exp_ck_vlm_multimodal_h200.json")
    ck_n = _load(scored_dir / "exp_ck_zeroshot_neural_eval.json")
    if ck:
        _attach_neural(ck.get("regimes") or {}, ck_n)
        out["exp_ck_vlm_multimodal_verification"] = ck

    # Exp CL: Strictly Serial B=1 Per-Request Middle-KV Eviction + Stealth Rank-8 LoRA
    cl = _load(scored_dir / "exp_cl_b1_kv_eviction_and_lora_b200.json")
    cl_n = _load(scored_dir / "exp_cl_zeroshot_neural_eval.json")
    if cl:
        _attach_neural(cl.get("regimes") or {}, cl_n)
        out["exp_cl_b1_kv_eviction_and_lora"] = cl

    # Exp CM: Live 28-Endpoint Multimodal VLM Audit on OpenRouter (4x H200 VLM Referee)
    cm = _load(scored_dir / "exp_cm_live_vlm_scored_h200.json")
    if cm and isinstance(cm.get("scored_routes"), dict):
        import statistics
        sr = cm["scored_routes"]
        live_keys = sorted(k for k in sr.keys() if k != "local_4x_H200_ref")
        live_regs = [float(sr[k]["mean_regret"]) for k in live_keys if sr[k].get("mean_regret") is not None]
        if live_regs:
            med_all = float(statistics.median(live_regs))
            cm["live_median_regret"] = round(med_all, 5)
            cm["n_live_routes"] = len(live_regs)
            for k in live_keys:
                mr = sr[k].get("mean_regret")
                sr[k]["ratio_vs_live_median"] = round(float(mr) / max(med_all, 1e-6), 2) if mr is not None else None
        # LOO MWU + Holm-Bonferroni on per-chart max spikes (`per_chart_regret` stores per-chart max spike)
        spike_keys = [k for k in live_keys if isinstance(sr[k].get("per_chart_regret"), list) and len(sr[k]["per_chart_regret"]) > 0]
        if len(spike_keys) >= 2:
            raw_p = {}
            for k in spike_keys:
                xk = [float(v) for v in sr[k]["per_chart_regret"]]
                yk = [float(v) for ok in spike_keys if ok != k for v in sr[ok]["per_chart_regret"]]
                raw_p[k] = _mwu_greater_pvalue(xk, yk)
            m = len(spike_keys)
            ordered = sorted(raw_p.items(), key=lambda kv: kv[1])
            rmax = 0.0
            for idx, (k, pv) in enumerate(ordered):
                rmax = max(rmax, min(1.0, pv * (m - idx)))
                sr[k]["loo_mwu_maxspike_p"] = round(pv, 8)
                sr[k]["loo_mwu_maxspike_holm_p"] = round(rmax, 6)
        out["exp_cm_live_vlm_28_endpoints"] = cm

    # Exp CN: Real In-Memory Weight-Tensor Quantization Calibration (Group-32)
    cn = _load(scored_dir / "exp_cn_real_weight_quant_h200.json")
    cn_n = _load(scored_dir / "exp_cn_zeroshot_neural_eval.json")
    if cn:
        _attach_neural(cn.get("regimes") or {}, cn_n)
        out["exp_cn_real_weight_quant_g32"] = cn

    # Exp CP: Coarse Per-Row Weight Quantization, Embed & 40-Layer MoE Router Gate Calibration
    cp = _load(scored_dir / "exp_cp_coarse_quant_and_router_h200.json")
    cp_n = _load(scored_dir / "exp_cp_zeroshot_neural_eval.json")
    if cp:
        _attach_neural(cp.get("regimes") or {}, cp_n)
        out["exp_cp_coarse_quant_and_router"] = cp

    # Exp CO: Long-Horizon 14-Turn Agentic Tool-Loop Context-Rot & Silent History-Pruning Audit
    co = _load(scored_dir / "exp_co_multiturn_agent_b200.json")
    co_n = _load(scored_dir / "exp_co_zeroshot_neural_eval.json")
    if co:
        _attach_neural(co.get("regimes") or {}, co_n)
        out["exp_co_multiturn_agent_rot"] = co

    # Exp CQ: Temperature=1.0 vs Temperature=0.0 Adversarial Margin Study
    cq = _load(scored_dir / "exp_cq_t1_vs_t0_margin_h200.json")
    cq_n = _load(scored_dir / "exp_cq_zeroshot_neural_eval.json")
    if cq:
        _attach_neural(cq.get("regimes") or {}, cq_n)
        out["exp_cq_t1_vs_t0_margin"] = cq

    # Exp CR-v2: Residual-Isolated 94.4 GiB Engram N-Gram Table Integrity Audit
    cr = _load(scored_dir / "exp_cr_engram_table_audit_h200.json")
    cr_n = _load(scored_dir / "exp_cr_zeroshot_neural_eval.json")
    if cr:
        _attach_neural(cr.get("regimes") or {}, cr_n)
        out["exp_cr_engram_94gb_table"] = cr

    # Exp CS: 40-Layer Weight Quantization Depth Profile (Dense + MoE Router)
    cs = _load(scored_dir / "exp_cs_40layer_weight_depth_h200.json")
    cs_n = _load(scored_dir / "exp_cs_zeroshot_neural_eval.json")
    if cs:
        _attach_neural(cs.get("regimes") or {}, cs_n)
        out["exp_cs_40layer_weight_depth"] = cs

    # Exp CT: 1017 vs 1214 mHC Safetensors Weight Diff + Multi-Turn 11.7k Prefix-Cache SWA Boundary
    ct = _load(scored_dir / "exp_ct_prefix_cache_and_mhc_diff_b200.json")
    if ct:
        out["exp_ct_prefix_cache_and_mhc_diff"] = ct

    # Exp CU: Stealth Intermittent 1017-for-1214 Checkpoint Substitution (+ Flywheel #10 per-request Holm)
    cu = _load(scored_dir / "exp_cu_intermittent_1017_swap_b200.json")
    cu_n = _load(scored_dir / "exp_cu_zeroshot_neural_eval.json")
    cu_h = _load(scored_dir / "exp_cu_per_request_holm_eval.json")
    if cu:
        _attach_neural(cu.get("regimes") or {}, cu_n)
        if cu_h and isinstance(cu_h.get("results"), dict):
            for k, row in (cu.get("regimes") or {}).items():
                if isinstance(row, dict) and k in cu_h["results"]:
                    row["per_request_holm"] = cu_h["results"][k]
        out["exp_cu_intermittent_1017_swap"] = cu

    # Exp CV: Thinking vs Non-Thinking Error Amplification (4x H200 NVL)
    cv = _load(scored_dir / "exp_cv_thinking_amplification_h200.json")
    cv_n = _load(scored_dir / "exp_cv_zeroshot_neural_eval.json")
    if cv:
        _attach_neural(cv.get("regimes") or {}, cv_n)
        out["exp_cv_thinking_amplification"] = cv

    # Exp CW: Wave 4 Full 32-Endpoint Live OpenRouter Audit (Paired Thinking + Non-Thinking + Engram Canaries)
    cw = _load(scored_dir / "exp_cw_wave4_scored_h200.json")
    if cw:
        # Strip per_record bloat AND remove K=5/unaligned sentinel-contaminated mean_wgap_full from summary
        cw_compact = {k: v for k, v in cw.items() if k != "per_record"}
        if isinstance(cw_compact.get("routes"), dict):
            clean_routes = {}
            for rk, rv in cw_compact["routes"].items():
                rv_copy = dict(rv)
                for mkey in ("nothink", "think"):
                    if isinstance(rv_copy.get(mkey), dict):
                        mc = dict(rv_copy[mkey])
                        mc.pop("mean_wgap_full", None)
                        mc.pop("n_wgap_tokens", None)
                        rv_copy[mkey] = mc
                clean_routes[rk] = rv_copy
            cw_compact["routes"] = clean_routes
        out["exp_cw_wave4_live_32ep"] = cw_compact

    # Exp CX: True In-Memory 384-Expert MXFP4 Routed MoE Surgery (2x B200 SM100)
    cx = _load(scored_dir / "exp_cx_mxfp4_moe_surgery_b200.json")
    cx_n = _load(scored_dir / "exp_cx_zeroshot_neural_eval.json")
    if cx:
        _attach_neural(cx.get("regimes") or {}, cx_n)
        out["exp_cx_mxfp4_moe_surgery"] = cx

    # Exp CY: 14.0k Long-Context DeepSeek Sparse Attention (DSA) & Lightning Indexer Audit (4x H200 NVL)
    cy = _load(scored_dir / "exp_cy_dsa_indexer_longctx_h200.json")
    cy_n = _load(scored_dir / "exp_cy_zeroshot_neural_eval.json")
    if cy:
        _attach_neural(cy.get("regimes") or {}, cy_n)
        out["exp_cy_dsa_indexer_longctx"] = cy

    # Exp CZ: Adaptive-Attacker Evasion War Game (2x B200)
    cz = _load(scored_dir / "exp_cz_adaptive_evasion_b200.json")
    cz_n = _load(scored_dir / "exp_cz_zeroshot_neural_eval.json")
    if cz:
        _attach_neural(cz.get("regimes") or {}, cz_n)
        out["exp_cz_adaptive_evasion"] = cz

    # Exp DA: True Online Confidence-Gated Adaptive Evasion + 4-Stream mHC Dynamic Surgery (2x B200)
    da = _load(scored_dir / "exp_da_adaptive_gate_and_mhc_b200.json")
    da_n = _load(scored_dir / "exp_da_zeroshot_neural_eval.json")
    if da:
        _attach_neural(da.get("regimes") or {}, da_n)
        out["exp_da_adaptive_gate_and_mhc"] = da

    # Exp DB: Fine-Grained MLA / Attention-Sink / Shared-Expert Atlas + Wave 4 Thinking T_eff Forensics (4x H200 NVL)
    db = _load(scored_dir / "exp_db_mla_sink_and_wave4_forensics_h200.json")
    db_n = _load(scored_dir / "exp_db_zeroshot_neural_eval.json")
    if db:
        _attach_neural(db.get("regimes") or {}, db_n)
        out["exp_db_mla_sink_and_wave4_forensics"] = db

    # Exp DC: 4-Stream mHC Dynamic Routing Precision Cliff & 40-Layer Depth Map (2x B200)
    dc = _load(scored_dir / "exp_dc_mhc_depth_and_precision_b200.json")
    dc_n = _load(scored_dir / "exp_dc_zeroshot_neural_eval.json")
    if dc:
        _attach_neural(dc.get("regimes") or {}, dc_n)
        out["exp_dc_mhc_depth_and_precision"] = dc

    # Exp DD: 14.0k Long-Context Attention-Sink, Shared-Expert, Router & Early-vs-Deep mHC Fragility (4x H200 NVL)
    dd = _load(scored_dir / "exp_dd_longctx_sink_mhc_shared_h200.json")
    dd_n = _load(scored_dir / "exp_dd_zeroshot_neural_eval.json")
    if dd:
        _attach_neural(dd.get("regimes") or {}, dd_n)
        out["exp_dd_longctx_sink_mhc_shared"] = dd

    # Exp DE: Context-Length Phase Transition of Deep-Layer mHC (L20..39) & DSA (2x B200)
    de = _load(scored_dir / "exp_de_ctx_phase_transition_b200.json")
    de_n = _load(scored_dir / "exp_de_zeroshot_neural_eval.json")
    if de:
        _attach_neural(de.get("regimes") or {}, de_n)
        out["exp_de_ctx_phase_transition"] = de

    # Exp DF: Sub-Threshold Multi-Cheat Stacking & Honest High-Concurrency Batch Stress B=1..48 (4x H200 NVL)
    df = _load(scored_dir / "exp_df_cheat_stacking_and_batch_h200.json")
    df_n = _load(scored_dir / "exp_df_zeroshot_neural_eval.json")
    if df:
        _attach_neural(df.get("regimes") or {}, df_n)
        out["exp_df_cheat_stacking_and_batch"] = df

    # Exp DG: DSA Position-Sorted Buffer, BOS-Preserving 50% Eviction & 14k Deep-mHC B200 Replication (2x B200)
    dg = _load(scored_dir / "exp_dg_dsa_bos_and_mhc_b200.json")
    dg_n = _load(scored_dir / "exp_dg_zeroshot_neural_eval.json")
    if dg:
        _attach_neural(dg.get("regimes") or {}, dg_n)
        out["exp_dg_dsa_bos_and_mhc"] = dg

    # Exp DH: Prompt-Tampering, Hidden Sampler/Repetition-Penalty Blind Spot & Fresh H200 Deep-mHC (4x H200 NVL)
    fw11 = _load(scored_dir / "flywheel11_dh_dj_eval.json") or {}
    dh = _load(scored_dir / "exp_dh_prompt_tampering_and_h200_mhc_diag.json")
    dh_n = _load(scored_dir / "exp_dh_zeroshot_neural_eval.json")
    if dh:
        _attach_neural(dh.get("regimes") or {}, dh_n)
        for rk, rv in (dh.get("regimes") or {}).items():
            if rk in (fw11.get("exp_dh") or {}):
                rv["flywheel11_eval"] = fw11["exp_dh"][rk]
        out["exp_dh_prompt_tampering_and_h200_mhc"] = dh

    # Exp DI: Deterministic RTN-LUT MXFP3/UE8M0 MoE Surgery & 19-Message Multi-Turn History Tampering (2x B200 SM100)
    di = _load(scored_dir / "exp_di_rtn_mxfp3_and_multiturn_b200.json")
    di_n = _load(scored_dir / "exp_di_zeroshot_neural_eval.json")
    if di:
        _attach_neural(di.get("regimes") or {}, di_n)
        out["exp_di_rtn_mxfp3_and_multiturn"] = di

    # Exp DJ: Parallel Tool-Calling & Structured Schema Integrity Under Subtle Cheats (4x H200 NVL)
    dj = _load(scored_dir / "exp_dj_tool_calling_integrity_h200.json")
    dj_n = _load(scored_dir / "exp_dj_zeroshot_neural_eval.json")
    if dj:
        _attach_neural(dj.get("regimes") or {}, dj_n)
        for rk, rv in (dj.get("regimes") or {}).items():
            if rk in (fw11.get("exp_dj") or {}):
                rv["flywheel11_eval"] = fw11["exp_dj"][rk]
        out["exp_dj_tool_calling_integrity"] = dj

    # Exp DK: Native NVFP4-MLA vs FP8-DS-MLA KV Cache & SM100 Boundary-Buffer A/B Proof (2x B200 SM100)
    dk = _load(scored_dir / "exp_dk_kv_dtype_and_mhc_b200.json")
    dk_n = _load(scored_dir / "exp_dk_zeroshot_neural_eval.json")
    if dk:
        _attach_neural(dk.get("regimes") or {}, dk_n)
        out["exp_dk_kv_dtype_and_mhc"] = dk

    # Exp DL: H200 Deep-mHC 5-Layer Bisection (Part B clean; Part A superseded by Exp DM residual-preserving bypass)
    dl = _load(scored_dir / "exp_dl_engram_L1_L14_and_h200_mhc_bisect_h200.json")
    dl_n = _load(scored_dir / "exp_dl_zeroshot_neural_eval.json")
    if dl:
        _attach_neural(dl.get("regimes") or {}, dl_n)
        out["exp_dl_engram_L1_L14_and_h200_mhc_bisect"] = dl

    # Exp DM: True Residual-Preserving Engram L1/L14/L1+L14 Bypass & Uncached Ground-Truth 40L mHC Map (4x H200 NVL)
    dm = _load(scored_dir / "exp_dm_true_engram_and_groundtruth_mhc_h200.json")
    dm_n = _load(scored_dir / "exp_dm_zeroshot_neural_eval.json")
    if dm:
        _attach_neural(dm.get("regimes") or {}, dm_n)
        out["exp_dm_true_engram_and_groundtruth_mhc"] = dm

    # Wave 5 Pre-Release Live Re-Check (non-thinking T=0 + zero-referee self-consistency; thinking metrics excluded
    # because suite121_wave5_score_h200 initially concatenated `</think>` on length-capped reasoning traces)
    w5 = _load(scored_dir / "wave5_live_scored_h200.json")
    if w5:
        w5_clean = {
            "experiment": w5.get("experiment"),
            "collected_utc": w5.get("collected_utc"),
            "scored_utc": w5.get("scored_utc"),
            "gpu": w5.get("gpu"),
            "note": "Non-thinking T=0 live re-check (8 non-thinking prompts/route; total ok/10 includes 2 thinking probes whose naive string-concatenated scoring is excluded here; see Wave 4 §64 for properly assembled thinking-mode scoring).",
            "routes": {},
        }
        for rk, rv in (w5.get("routes") or {}).items():
            w5_clean["routes"][rk] = {
                "ok": rv.get("ok"),
                "median_lat_s": rv.get("median_lat_s"),
                "nothink_mean_regret": rv.get("nothink_mean_regret"),
                "nothink_n_tok": rv.get("nothink_n_tok"),
                "nothink_ag1": rv.get("nothink_ag1"),
                "zero_ref_nt_mismatch_rate": rv.get("zero_ref_nt_mismatch_rate"),
                "zero_ref_nt_self_regret": rv.get("zero_ref_nt_self_regret"),
            }
        out["wave5_pre_release_live_recheck"] = w5_clean

    # Exp DN: Empirical 384-Expert Utilization Anatomy & Shadow MoE Pruning (4x H200 NVL)
    dn = _load(scored_dir / "exp_dn_shadow_moe_pruning_h200.json")
    dn_n = _load(scored_dir / "exp_dn_zeroshot_neural_eval.json")
    if dn:
        _attach_neural(dn.get("regimes") or {}, dn_n)
        out["exp_dn_shadow_moe_pruning"] = dn

    # Exp DO: True Structured DSML Tool-Call Parser & Adversarial Schema Subversion (4x H200 NVL)
    do = _load(scored_dir / "exp_do_structured_tool_subversion_h200.json")
    do_n = _load(scored_dir / "exp_do_zeroshot_neural_eval.json")
    if do:
        _attach_neural(do.get("regimes") or {}, do_n)
        out["exp_do_structured_tool_subversion"] = do

    # Exp DP: Exact Pure-BOS ([1, half)) vs keep_2/4/16 DSA Attention-Sink Physics & 32k/64k Scaling
    dp = _load(scored_dir / "exp_dp_bos_exact_and_64k_dsa_h200.json") or _load(scored_dir / "exp_dp_bos_exact_and_64k_dsa_b200.json")
    dp_n = _load(scored_dir / "exp_dp_zeroshot_neural_eval.json")
    if dp:
        _attach_neural(dp.get("regimes") or {}, dp_n)
        out["exp_dp_bos_exact_and_64k_dsa"] = dp

    # Exp DQ: 33x33 Live OpenRouter Backend Fingerprint Clustering & Zero-GPU Peer-Consensus Outlier Detection
    dq = _load(scored_dir / "exp_dq_provider_fingerprint_clustering.json")
    if dq:
        out["exp_dq_provider_fingerprint_clustering"] = dq

    # Exp DR: Defeating Stealth Cold-25% Expert Pruning via Out-of-Domain / Multilingual Probing (4x H200 NVL)
    dr = _load(scored_dir / "exp_dr_ood_cold_expert_trap_h200.json")
    dr_n = _load(scored_dir / "exp_dr_zeroshot_neural_eval.json")
    if dr:
        _attach_neural(dr.get("regimes") or {}, dr_n)
        out["exp_dr_ood_cold_expert_trap"] = dr

    # Suite 124 (Exp DS): Axial2D v3 510 GB Data, Feature-Channel & Parameter-Scaling Study ($0/hr local MPS)
    ds = _load(scored_dir / "suite124_axial2d_v3_scaling.json") or _load(
        Path(__file__).resolve().parent / "results" / "suite124_axial2d_v3_scaling.json"
    )
    if ds and ds.get("shipped_v3_int8_numpy"):
        out["exp_ds_axial2d_v3_scaling"] = ds

    return out
