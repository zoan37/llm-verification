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

    # Exp CU: Stealth Intermittent 1017-for-1214 Checkpoint Substitution
    cu = _load(scored_dir / "exp_cu_intermittent_1017_swap_b200.json")
    cu_n = _load(scored_dir / "exp_cu_zeroshot_neural_eval.json")
    if cu:
        _attach_neural(cu.get("regimes") or {}, cu_n)
        out["exp_cu_intermittent_1017_swap"] = cu

    return out
