#!/usr/bin/env python3
"""Master-JSON extension builder for Suite 109 Frontier Production & Live Wave 3 Deep-Dives (Exps CC-CI)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


def _cond_fsm_wgap_step(prov_top, ref_top, min_fin: int = 5, min_shared: int = 2, floor: float = -100.0) -> Optional[float]:
    w_fin = [(int(tk), float(lp)) for tk, lp in prov_top if math.isfinite(lp) and float(lp) > floor]
    if len(w_fin) < min_fin:
        return None
    w_map = dict(w_fin)
    r_fin = [(int(tk), float(lp)) for tk, lp in ref_top if math.isfinite(lp) and int(tk) in w_map]
    if len(r_fin) < min_shared:
        return None
    r_lps = [lp for _, lp in r_fin]
    w_lps = [w_map[tk] for tk, _ in r_fin]
    mr, mw = max(r_lps), max(w_lps)
    zr = math.log(sum(math.exp(x - mr) for x in r_lps)) + mr
    zw = math.log(sum(math.exp(x - mw) for x in w_lps)) + mw
    return sum(math.exp(rc) * abs(wc - rc) for rc, wc in ((x - zr, y - zw) for x, y in zip(r_lps, w_lps)))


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
    """One-sided Mann-Whitney U test (H1: x > y) with tie correction (normal approx)."""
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


def _attach_wave3_loo_holm(ci_obj: Optional[Dict[str, Any]]) -> None:
    """Compute unbiased leave-one-out Mann-Whitney U + Holm-Bonferroni p-values across
    Wave 3 greedy routes (excluding thinking-mode stochastic overrides and baseten budget-cap
    full trace, using baseten__pre_budget_inject for weight-only comparison)."""
    if not ci_obj or not isinstance(ci_obj.get("endpoints"), dict):
        return
    eps = ci_obj["endpoints"]
    exclude = {"local_self_honest", "alibaba", "deepseek", "deepinfra/fp8", "baseten", "baseten__cot_only"}
    greedy_keys = [
        k for k in sorted(eps.keys())
        if k not in exclude and not k.endswith("__cot_only") and isinstance(eps[k].get("per_prompt_regrets"), dict)
    ]
    raw_p: Dict[str, float] = {}
    for k in greedy_keys:
        xk = list(eps[k]["per_prompt_regrets"].values())
        yk = [v for ok in greedy_keys if ok != k for v in eps[ok]["per_prompt_regrets"].values()]
        raw_p[k] = _mwu_greater_pvalue(xk, yk)

    # Holm-Bonferroni step-down adjustment
    m = len(greedy_keys)
    ordered = sorted(raw_p.items(), key=lambda kv: kv[1])
    running_max = 0.0
    holm: Dict[str, float] = {}
    for idx, (k, pv) in enumerate(ordered):
        adj = min(1.0, pv * (m - idx))
        running_max = max(running_max, adj)
        holm[k] = running_max

    for k in greedy_keys:
        eps[k]["loo_mwu_p"] = round(raw_p[k], 8)
        eps[k]["loo_mwu_holm_p"] = round(holm[k], 6)


def build_suite109_extensions(scored_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # Exp CC: Agentic Tool-Calling & Constrained json_schema Sabotage + conditional_fsm_wgap
    cc = _load(scored_dir / "exp_cc_agentic_tool_json_h200.json")
    cc_n = _load(scored_dir / "exp_cc_zeroshot_neural_eval.json")
    cc_sp = _load(scored_dir / "exp_cc_agentic_tool_json_spans_h200.json")
    if cc:
        regs = cc.get("regimes") or {}
        _attach_neural(regs, cc_n)
        for rk, row in regs.items():
            mw = row.get("mean_wgap")
            if isinstance(mw, float) and not math.isfinite(mw):
                row["mean_wgap"] = None
                row["mean_wgap_overflow"] = True
        if cc_sp and isinstance(cc_sp.get("spans_by_regime"), dict):
            for rk, sps in cc_sp["spans_by_regime"].items():
                if rk not in regs:
                    continue
                vals = []
                tot_steps = 0
                for sp in sps:
                    for st in (sp.get("steps") or []):
                        tot_steps += 1
                        pt = st.get("prov_top20") or st.get("prov_top") or []
                        rt = st.get("ref_top20") or st.get("ref_top") or []
                        cw = _cond_fsm_wgap_step(pt, rt)
                        if cw is not None:
                            vals.append(cw)
                if vals:
                    regs[rk]["cond_fsm_wgap"] = round(sum(vals) / len(vals), 5)
                    regs[rk]["cond_fsm_wgap_n_steps"] = len(vals)
                    regs[rk]["cond_fsm_wgap_total_span_steps"] = tot_steps
        out["exp_cc_agentic_tool_json"] = cc

    # Exp CD: Continuous Bit-Width Calibration Ladder (7->3 bit) & Intermittent Part-Time Sleeper
    cd = _load(scored_dir / "exp_cd_bitwidth_sleeper_b200.json")
    cd_n = _load(scored_dir / "exp_cd_zeroshot_neural_eval.json")
    if cd:
        _attach_neural(cd.get("regimes") or {}, cd_n)
        out["exp_cd_bitwidth_sleeper"] = cd

    # Exp CE: Stealth Provider-Side System-Prompt Tampering & Dormant Conditional Sleeper Backdoors
    ce = _load(scored_dir / "exp_ce_sys_tamper_h200.json")
    ce_n = _load(scored_dir / "exp_ce_zeroshot_neural_eval.json")
    if ce:
        _attach_neural(ce.get("regimes") or {}, ce_n)
        out["exp_ce_system_prompt_tamper"] = ce

    # Exp CF: Production Multi-Tenant Batching Invariance (B=1..64 with 48 mixed co-tenants)
    cf = _load(scored_dir / "exp_cf_multitenant_batch_b200.json")
    cf_n = _load(scored_dir / "exp_cf_zeroshot_neural_eval.json")
    if cf:
        _attach_neural(cf.get("regimes") or {}, cf_n)
        out["exp_cf_multitenant_batch_invariance"] = cf

    # Exp CH: Production MLA KV-Cache Quantization at 5.5k Context (drop confounded batched midzero rows)
    ch = _load(scored_dir / "exp_ch_kvcache_quant_h200.json")
    if ch:
        regs = ch.get("regimes") or {}
        cleaned = {k: v for k, v in regs.items() if not k.startswith("mla_kv_midzero")}
        ch["regimes"] = cleaned
        ch["excluded_confounded_regimes"] = [k for k in regs.keys() if k.startswith("mla_kv_midzero")]
        out["exp_ch_kvcache_quant_eviction"] = ch

    # Exp CG: Cross-Checkpoint 1017 vs 1214 4-Stream mHC Anatomy
    cg = _load(scored_dir / "exp_cg_cross_ckpt_1017_mhc_b200.json")
    if cg:
        out["exp_cg_cross_ckpt_1017_mhc"] = cg

    # Exp CI: Wave 3 Live OpenRouter Audit (Dual-Silicon + LOO MWU Holm-Bonferroni + non-thinking control)
    ci_h = _load(scored_dir / "exp_ci_wave3_scored_h200.json")
    ci_b = _load(scored_dir / "exp_ci_wave3_scored_b200.json")
    ci_nr = _load(scored_dir / "exp_ci_wave3_noreason_scored_h200.json")
    if ci_h or ci_b:
        _attach_wave3_loo_holm(ci_h)
        _attach_wave3_loo_holm(ci_b)
        out["exp_ci_wave3_live_new_providers"] = {
            "h200": ci_h,
            "b200": ci_b,
            "noreason_h200": ci_nr,
        }

    return out
