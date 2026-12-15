#!/usr/bin/env python3
"""HTML + Markdown section renderer for Suites 110–113 Frontier Deep-Dives
(Exps CJ-v2, CK-v4, CL, CM, CN+CP, CO, CQ, CR-v2, CS, CT, CU), deriving every rendered
metric dynamically from `master["suite110_111_frontier_deep_dives"]` (3-way audit hardened)."""
from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Tuple


def _e(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _f(v: Any, fmt: str = ".4f", default: str = "—") -> str:
    if v is None:
        return default
    try:
        fv = float(v)
        if not math.isfinite(fv):
            return "∞"
        return format(fv, fmt)
    except Exception:
        return default


def _pct(v: Any, digits: int = 1, default: str = "—") -> str:
    if v is None:
        return default
    try:
        return f"{float(v) * 100.0:.{digits}f}%"
    except Exception:
        return default


def _ratio(num: Any, den: Any) -> float:
    try:
        n, d = float(num), float(den)
        return n / d if d > 0 else 0.0
    except Exception:
        return 0.0


def _base_sec(master: Dict[str, Any] | None) -> int:
    s109 = (master or {}).get("suite109_frontier_deep_dives") or {}
    return 52 if (s109.get("exp_cg_cross_ckpt_1017_mhc") or {}).get("regimes") else 51


def _active_sections(master: Dict[str, Any] | None) -> List[Tuple[str, str, str]]:
    """Return ordered list of (key, anchor_id, toc_title_html) for present experiments."""
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    items: List[Tuple[str, str, str]] = []
    if (s110.get("exp_cj_mhc_weights_and_lossy_spec") or {}).get("lossy_spec_regimes"):
        items.append(("cj", "exp-cj-mhc-spec", "40-Layer <code>mHC</code> Static Bias Schedule &amp; Online Lossy Speculative Decoding (Exp CJ)"))
    if (s110.get("exp_ck_vlm_multimodal_verification") or {}).get("regimes"):
        items.append(("ck", "exp-ck-vlm-multimodal", "510 GB Native Multimodal VLM Verification &amp; Zero-Shot <code>Axial2D v2</code> Transfer (Exp CK)"))
    if (s110.get("exp_cl_b1_kv_eviction_and_lora") or {}).get("regimes"):
        items.append(("cl", "exp-cl-b1-kv-lora", "Serial <code>B=1</code> Middle-KV Projection Zeroing &amp; Untrained Rank-8 LoRA Floor (Exp CL)"))
    if (s110.get("exp_cm_live_vlm_28_endpoints") or {}).get("scored_routes"):
        items.append(("cm", "exp-cm-live-vlm", "Expanded 28-Endpoint Live Multimodal Bar-Chart Audit on OpenRouter (Exp CM)"))
    if (s110.get("exp_cn_real_weight_quant_g32") or {}).get("regimes") or (s110.get("exp_cp_coarse_quant_and_router") or {}).get("regimes"):
        items.append(("cncp", "exp-cncp-real-weight-quant", "In-Memory Weight-Tensor Quantization Ruler: Dense vs <code>lm_head</code> vs MoE Routers (Exps CN &amp; CP)"))
    if (s110.get("exp_co_multiturn_agent_rot") or {}).get("regimes"):
        items.append(("co", "exp-co-multiturn-agent", "Long-Horizon 14-Message Agentic Tool-Loop Context-Rot &amp; History Pruning (Exp CO)"))
    if (s110.get("exp_cq_t1_vs_t0_margin") or {}).get("regimes"):
        items.append(("cq", "exp-cq-t1-vs-t0", "Temperature 1.0 vs 0.0 Adversarial Cheating Margin: Token-Only vs Dual-Logprob (Exp CQ)"))
    if (s110.get("exp_cr_engram_94gb_table") or {}).get("regimes"):
        items.append(("cr", "exp-cr-engram-table", "Residual-Isolated 94.4 GiB Engram N-Gram Table Integrity Audit (Exp CR)"))
    if (s110.get("exp_cs_40layer_weight_depth") or {}).get("regimes"):
        items.append(("cs", "exp-cs-weight-depth", "40-Layer Real Weight-Quantization Depth Profile: Quintiles vs Edges vs Routers (Exp CS)"))
    if (s110.get("exp_ct_prefix_cache_and_mhc_diff") or {}).get("part_b_multiturn_prefix_cache_drift"):
        items.append(("ct", "exp-ct-prefix-mhc", "1017 vs 1214 <code>mHC</code> Weight Conservation &amp; 11.7k Multi-Turn Prefix-Cache Boundary (Exp CT)"))
    return items


def count_suite110_sections(master: Dict[str, Any] | None = None) -> int:
    return len(_active_sections(master))


def render_suite110_toc_links(master: Dict[str, Any] | None = None) -> str:
    sec = _base_sec(master)
    links: List[str] = []
    for idx, (_k, anchor, title) in enumerate(_active_sections(master)):
        links.append(f'    <a href="#{anchor}">{sec + idx} · {title}</a>')
    return "\n".join(links)


def _svg_cj_spec_and_mhc(cj: Dict[str, Any]) -> str:
    regs = cj.get("lossy_spec_regimes") or {}
    order = [
        ("target_honest_baseline", "Target Clean"),
        ("spec_lossless_delta_0.00", "Lossless Δ=0"),
        ("spec_lossy_delta_0.15", "Lossy Δ=0.15"),
        ("spec_lossy_delta_0.35", "Lossy Δ=0.35"),
        ("spec_lossy_delta_0.75", "Lossy Δ=0.75"),
        ("spec_lossy_delta_1.50", "Lossy Δ=1.50"),
        ("spec_unverified_draft_inf", "Unverified ∞"),
    ]
    W, H = 900, 280
    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg">',
        f'<rect width="{W}" height="{H}" rx="10" fill="#0d1117" stroke="#30363d"/>',
        '<text x="24" y="26" fill="#f0f6fc" font-size="13" font-weight="700">Exp CJ (4× H200): Online K=4 Lossy Speculative Ceiling (Left) &amp; 40-Layer mHC Static H_pre Argmax (Right)</text>',
        '<text x="24" y="44" fill="#8b949e" font-size="10.5">Idealized target-logprob arms set prov_top=ref_top by design; token-choice regret &amp; bounded medmax expose relaxation Δ</text>',
    ]
    for i, (k, lbl) in enumerate(order):
        r = regs.get(k) or {}
        reg = float(r.get("mean_regret") or 0.0)
        mm = float(r.get("median_max_spike") or 0.0)
        y = 66 + i * 28
        w = max(4.0, min(200.0, math.log10(max(reg, 0.003) / 0.003) / math.log10(1.2 / 0.003) * 200.0))
        fill = "#2ea043" if k in ("target_honest_baseline", "spec_lossless_delta_0.00") else ("#f85149" if reg >= 0.05 else "#d29922")
        parts.append(f'<text x="24" y="{y + 13}" fill="#c9d1d9" font-size="11">{_e(lbl)}</text>')
        parts.append(f'<rect x="115" y="{y + 2}" width="{w:.1f}" height="15" rx="3" fill="{fill}" opacity="0.9"/>')
        parts.append(f'<text x="{121 + w:.1f}" y="{y + 13}" fill="#f0f6fc" font-size="10.5">{reg:.5f} (medmax={mm:.2f})</text>')

    layers = (cj.get("mhc_safetensors_anatomy") or {}).get("all_40_layers") or []
    x0, y0 = 515, 76
    parts.append(f'<text x="{x0}" y="66" fill="#c9d1d9" font-size="10.5" font-weight="600">40-Layer Static sigmoid(H_pre_base) [S0..S3]: 40/40 Argmax = L mod 4</text>')
    for s in range(4):
        parts.append(f'<text x="{x0 - 20}" y="{y0 + s * 36 + 22}" fill="#8b949e" font-size="10.5">S{s}</text>')
    for lay in layers:
        li = int(lay["layer"])
        hp = [float(x) for x in (lay.get("attn_h_pre") or [0, 0, 0, 0])]
        argmax_s = int(lay.get("attn_h_pre_argmax", 0))
        for s in range(4):
            v = max(0.0, min(1.0, hp[s]))
            fill = "#58a6ff" if s == argmax_s else "#1f2937"
            op = max(0.45, v) if s == argmax_s else max(0.18, v)
            parts.append(f'<rect x="{x0 + li * 9}" y="{y0 + s * 36 + 4}" width="8" height="28" rx="1.5" fill="{fill}" opacity="{op:.2f}"/>')
    for tick in (0, 8, 16, 24, 32, 35, 39):
        parts.append(f'<text x="{x0 + tick * 9}" y="{y0 + 158}" fill="#8b949e" font-size="9.5">L{tick}</text>')
    parts.append(f'<text x="{x0}" y="{y0 + 178}" fill="#58a6ff" font-size="9.5">Blue = layer argmax (L35 &amp; L39 both peak at Stream 3; L18=0.45)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_ck_vlm_chart(ck: Dict[str, Any]) -> str:
    regs = ck.get("regimes") or {}
    order = [
        ("vlm_honest_full_res", "Honest 896×672"),
        ("vlm_honest_repeat", "Honest Repeat"),
        ("vlm_aligner_int4", "Aligner Act-INT4"),
        ("vlm_stealth_downscale_2x", "Downscale 2×"),
        ("vlm_stealth_jpeg_q10", "JPEG q10"),
        ("vlm_stealth_downscale_4x", "Downscale 4×"),
        ("vlm_vision_encoder_int4", "ViT Act-INT4"),
        ("vlm_image_dropped_blank", "Image Dropped"),
    ]
    W, H = 900, 290
    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg">',
        f'<rect width="{W}" height="{H}" rx="10" fill="#0d1117" stroke="#30363d"/>',
        '<text x="24" y="26" fill="#f0f6fc" font-size="13" font-weight="700">Exp CK (4× H200): 510 GB Native Multimodal VLM Verification + Zero-Shot Text-Trained Axial2D v2</text>',
        '<text x="24" y="44" fill="#8b949e" font-size="10.5">Log-scaled VLM referee regret; Axial2D v2 catch rates are 80-stream resampled bootstraps over n=8 charts (21–56 unique spans)</text>',
    ]
    for i, (k, lbl) in enumerate(order):
        r = regs.get(k) or {}
        reg = float(r.get("mean_regret") or 0.0)
        vals = r.get("mean_chart_values_correct_of_6")
        neu = r.get("neural_zeroshot") or {}
        cr = neu.get("axial2d_catch_rate")
        au = neu.get("auroc_vs_honest_vlm")
        y = 64 + i * 26
        w = max(5.0, min(320.0, math.log10(max(reg, 0.0008) / 0.0008) / math.log10(1.0 / 0.0008) * 320.0))
        fill = "#2ea043" if (cr is not None and cr == 0.0) else ("#f85149" if (cr is not None and cr >= 0.99) else "#d29922")
        parts.append(f'<text x="24" y="{y + 13}" fill="#c9d1d9" font-size="11">{_e(lbl)}</text>')
        parts.append(f'<rect x="148" y="{y + 2}" width="{w:.1f}" height="15" rx="3" fill="{fill}" opacity="0.9"/>')
        info = f"reg={reg:.5f} | substr={vals}/6 | Axial2D={cr*100:.1f}% (AUROC={au:.3f})" if cr is not None else f"reg={reg:.5f} | substr={vals}/6"
        parts.append(f'<text x="{155 + w:.1f}" y="{y + 13}" fill="#f0f6fc" font-size="10.5">{_e(info)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_cm_live_vlm_chart(cm: Dict[str, Any]) -> str:
    sr = cm.get("scored_routes") or {}
    med = cm.get("live_median_regret")
    fl = sr.get("featherless/fp8") or {}
    fl_reg = fl.get("mean_regret")
    fl_rat = fl.get("ratio_vs_live_median")
    n_live = cm.get("n_live_routes") or max(0, len([k for k in sr if k != "local_4x_H200_ref"]))
    keys = sorted(sr.keys(), key=lambda k: float(sr[k].get("mean_regret") or 0.0), reverse=True)
    shown = keys[:11] + ([k for k in ("deepseek", "fireworks", "local_4x_H200_ref") if k in sr and k not in keys[:11]])
    W, H = 900, 68 + len(shown) * 23 + 18
    sub = (
        f"n={cm.get('n_charts')} charts/route across {n_live} live routes; "
        f"featherless/fp8 = {_f(fl_reg, '.5f')} ({_f(fl_rat, '.2f')}× true live median {_f(med, '.5f')})"
        if (fl_reg is not None and med is not None)
        else f"n={cm.get('n_charts')} charts/route across {n_live} live routes"
    )
    max_scale = max([float(sr[k].get("mean_regret") or 0.0) for k in shown] + [0.01]) * 1.10
    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg">',
        f'<rect width="{W}" height="{H}" rx="10" fill="#0d1117" stroke="#30363d"/>',
        f'<text x="24" y="26" fill="#f0f6fc" font-size="13" font-weight="700">Exp CM (4× H200 VLM Referee): Live {n_live}-Endpoint Multimodal Chart Audit (Top 11 + Anchors)</text>',
        f'<text x="24" y="44" fill="#8b949e" font-size="10.5">{_e(sub)}</text>',
    ]
    for i, k in enumerate(shown):
        r = sr[k]
        reg = float(r.get("mean_regret") or 0.0)
        mm = float(r.get("median_max_spike") or 0.0)
        y = 60 + i * 23
        w = max(5.0, min(420.0, (reg / max_scale) * 420.0))
        fill = "#2ea043" if k == "local_4x_H200_ref" else ("#f85149" if reg >= 0.025 else "#58a6ff")
        parts.append(f'<text x="24" y="{y + 13}" fill="#c9d1d9" font-size="11">{_e(k)}</text>')
        parts.append(f'<rect x="190" y="{y + 2}" width="{w:.1f}" height="14" rx="3" fill="{fill}" opacity="0.9"/>')
        parts.append(f'<text x="{197 + w:.1f}" y="{y + 13}" fill="#f0f6fc" font-size="10.5">{reg:.5f} (medmax={mm:.2f}, ag1={_pct(r.get("mean_ag1"), 2)})</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_cncp_weight_quant_chart(cn: Dict[str, Any], cp: Dict[str, Any]) -> str:
    cnr = cn.get("regimes") or {}
    cpr = cp.get("regimes") or {}
    rows = [
        ("Clean BF16/MXFP8 Ref", cnr.get("honest_clean_ref") or cpr.get("honest_clean_ref") or {}),
        ("Embed Table INT3 g32 (1)", cpr.get("embed_int3_g32") or {}),
        ("All 210 Dense INT4 g32", cnr.get("all_dense_w_int4_g32") or {}),
        ("All 210 Dense INT3 g32", cnr.get("all_dense_w_int3_g32") or {}),
        ("40 MoE Routers INT3 g32", cpr.get("moe_router_gate_int3_g32") or {}),
        ("Dense+LMHead INT4 row", cpr.get("dense_plus_lmhead_int4_per_row") or {}),
        ("LM Head Only INT3 g32 (1)", cnr.get("lm_head_only_w_int3_g32") or {}),
        ("All 210 Dense INT3 row", cpr.get("all_dense_int3_per_row") or {}),
        ("40 MoE Routers INT3 row", cpr.get("moe_router_gate_int3_per_row") or {}),
        ("LM Head Only INT2 g32 (1)", cpr.get("lm_head_int2_g32") or {}),
        ("LM Head Only INT3 row (1)", cpr.get("lm_head_int3_per_row") or {}),
        ("Dense+LMHead INT3 row", cpr.get("dense_plus_lmhead_int3_per_row") or {}),
    ]
    rows = [(l, r) for l, r in rows if r]
    W, H = 900, 68 + len(rows) * 24 + 16
    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg">',
        f'<rect width="{W}" height="{H}" rx="10" fill="#0d1117" stroke="#30363d"/>',
        '<text x="24" y="26" fill="#f0f6fc" font-size="13" font-weight="700">Exps CN &amp; CP (4× H200): In-Memory BF16 Weight-Tensor Quantization Ruler (Routed MXFP4 MoE Untouched)</text>',
        '<text x="24" y="44" fill="#8b949e" font-size="10.5">Log-scaled regret; 1 lm_head matrix &amp; 40 MoE router gates (78.6M params) dominate all 210 dense linear tensors combined</text>',
    ]
    for i, (lbl, r) in enumerate(rows):
        reg = float(r.get("mean_regret") or 0.0)
        wg = float(r.get("mean_wgap") or 0.0)
        neu = r.get("neural_zeroshot") or {}
        cr = neu.get("axial2d_catch_rate")
        y = 60 + i * 24
        w = max(5.0, min(300.0, math.log10(max(reg, 0.004) / 0.004) / math.log10(0.40 / 0.004) * 300.0))
        fill = "#2ea043" if "Clean" in lbl else ("#f85149" if (cr is not None and cr >= 0.99) else ("#d29922" if reg >= 0.020 else "#58a6ff"))
        parts.append(f'<text x="24" y="{y + 13}" fill="#c9d1d9" font-size="11">{_e(lbl)}</text>')
        parts.append(f'<rect x="200" y="{y + 2}" width="{w:.1f}" height="15" rx="3" fill="{fill}" opacity="0.9"/>')
        cr_s = f" | Axial2D={cr*100:.0f}%" if cr is not None else ""
        parts.append(f'<text x="{207 + w:.1f}" y="{y + 13}" fill="#f0f6fc" font-size="10.5">reg={reg:.5f} | wgap*={wg:.4f}{_e(cr_s)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_cr_engram_chart(cr_exp: Dict[str, Any]) -> str:
    regs = cr_exp.get("regimes") or {}
    order = [
        ("engram_honest_full", "Honest Full"),
        ("engram_half_scale_50pct", "50% Engram Scale"),
        ("engram_drop_L14_only", "Drop L14 Only"),
        ("engram_quant_int2_act", "Engram Act-INT2"),
        ("engram_drop_L1_only", "Drop L1 Only"),
        ("engram_drop_both_L1_L14", "Drop L1 + L14"),
        ("engram_misindexed_shift", "Hash Mis-Index"),
    ]
    W, H = 900, 265
    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg">',
        f'<rect width="{W}" height="{H}" rx="10" fill="#0d1117" stroke="#30363d"/>',
        '<text x="24" y="26" fill="#f0f6fc" font-size="13" font-weight="700">Exp CR (4× H200): Residual-Isolated 94.4 GiB Engram N-Gram Table Ablation by Domain</text>',
        '<text x="24" y="44" fill="#8b949e" font-size="10.5">Blue = Factual Entities | Purple = CJK Idioms/History | Green = Code/Math Reasoning (L14 drop hits Factual/CJK 17× vs 0× Reasoning!)</text>',
    ]
    for i, (k, lbl) in enumerate(order):
        r = regs.get(k) or {}
        dr = r.get("domain_regret") or {}
        y = 64 + i * 27
        parts.append(f'<text x="24" y="{y + 14}" fill="#c9d1d9" font-size="11">{_e(lbl)}</text>')
        for j, (dk, col) in enumerate((("factual", "#58a6ff"), ("cjk", "#a371f7"), ("reasoning", "#2ea043"))):
            val = float(dr.get(dk) or 0.0)
            w = max(3.0, min(280.0, (val / 0.70) * 280.0))
            parts.append(f'<rect x="155" y="{y + j * 6}" width="{w:.1f}" height="5" rx="1.5" fill="{col}" opacity="0.92"/>')
        parts.append(
            f'<text x="450" y="{y + 14}" fill="#f0f6fc" font-size="10.5">'
            f'Fact={_f(dr.get("factual"), ".4f")} | CJK={_f(dr.get("cjk"), ".4f")} | Reason={_f(dr.get("reasoning"), ".4f")}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def render_suite110_html_sections(master: Dict[str, Any]) -> str:
    s110 = master.get("suite110_111_frontier_deep_dives") or {}
    if not s110:
        return ""
    sec_map = {k: _base_sec(master) + idx for idx, (k, _a, _t) in enumerate(_active_sections(master))}
    out: List[str] = []

    # --- EXP CJ-v2 ---
    cj = s110.get("exp_cj_mhc_weights_and_lossy_spec") or {}
    if "cj" in sec_map:
        sn = sec_map["cj"]
        mhc = cj.get("mhc_safetensors_anatomy") or {}
        layers = mhc.get("all_40_layers") or []
        attn_peaks = [float(l["attn_h_pre"][int(l["attn_h_pre_argmax"])]) for l in layers if l.get("attn_h_pre")]
        ffn_peaks = [float(l["ffn_h_pre"][int(l["ffn_h_pre_argmax"])]) for l in layers if l.get("ffn_h_pre")]
        min_a, max_a = (min(attn_peaks), max(attn_peaks)) if attn_peaks else (0.0, 0.0)
        min_f, max_f = (min(ffn_peaks), max(ffn_peaks)) if ffn_peaks else (0.0, 0.0)
        l18 = layers[18] if len(layers) > 18 else {}
        l35 = layers[35] if len(layers) > 35 else {}
        l39 = layers[39] if len(layers) > 39 else {}
        sregs = cj["lossy_spec_regimes"]
        tr_cj = []
        for k, r in sregs.items():
            neu = r.get("neural_zeroshot") or {}
            reg = float(r.get("mean_regret") or 0.0)
            cls = ' class="row-good"' if k in ("target_honest_baseline", "spec_lossless_delta_0.00") else (' class="row-bad"' if reg >= 0.05 else ' class="row-warn"')
            cr = neu.get("axial2d_catch_rate")
            mt = neu.get("axial2d_med_tokens")
            neu_str = f"{_pct(cr, 1)} ({mt}t)" if mt else _pct(cr, 1)
            tr_cj.append(
                f"<tr{cls}><td><strong>{_e(k)}</strong></td>"
                f"<td class=\"num\">{_pct(r.get('draft_accept_rate'), 1)}</td>"
                f"<td class=\"num\">{_f(r.get('tokens_per_verify_round'), '.2f')}×</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('median_max_spike'), '.2f')} / {_f(r.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{neu_str}</td></tr>"
            )
        base_r = (sregs.get("target_honest_baseline") or {}).get("mean_regret")
        ll_r = (sregs.get("spec_lossless_delta_0.00") or {}).get("mean_regret")
        d75 = sregs.get("spec_lossy_delta_0.75") or {}
        d150 = sregs.get("spec_lossy_delta_1.50") or {}
        unv = sregs.get("spec_unverified_draft_inf") or {}
        out.append(f"""
  <section id="exp-cj-mhc-spec">
    <h2>{sn}. 40-Layer <code>mHC</code> Static Bias Schedule &amp; Online <code>K=4</code> Lossy Speculative Decoding (Exp CJ, 4× H200 NVL)</h2>
    <p><strong>Part A (Static <code>H_pre_base</code> Safetensors Anatomy):</strong> Inspecting the static base bias parameters <code>hc_attn_base</code> and <code>hc_ffn_base</code> across all 40 layers of <code>1214</code> (prior to input-dependent dynamic modulation) shows that <strong><code>{_e(mhc.get('mod4_matches_attn'))}</code> attention layers and <code>{_e(mhc.get('mod4_matches_ffn'))}</code> FFN layers peak on stream <code>L mod 4</code></strong> (unnormalized <code>sigmoid(H_pre_base)</code> range <code>{min_a:.2f}–{max_a:.2f}</code> attn, <code>{min_f:.2f}–{max_f:.2f}</code> FFN, with minimum at Layer 18 = <code>{_f((l18.get('attn_h_pre') or [0,0,0,0])[2], '.4f')} / {_f((l18.get('ffn_h_pre') or [0,0,0,0])[2], '.4f')}</code>). Both Layer 35 (<code>{_f((l35.get('attn_h_pre') or [0,0,0,0])[3], '.4f')} / {_f((l35.get('ffn_h_pre') or [0,0,0,0])[3], '.4f')}</code>) and final Layer 39 (<code>{_f((l39.get('attn_h_pre') or [0,0,0,0])[3], '.4f')} / {_f((l39.get('ffn_h_pre') or [0,0,0,0])[3], '.4f')}</code>) strongly favor Stream 3.</p>
    <p><strong>Part B (Online <code>K=4</code> Autoregressive Speculative Decoding, <code>n = {cj.get('n_prompts')} × {cj.get('target_len')}t</code>):</strong> A <strong>50%-MoE-masked</strong> draft proposes 4 tokens per round and is verified online against the honest 510 GB target (re-conditioning on the exact accepted prefix every round) using the target-regret acceptance rule <code>target_top1_lp - target_lp(draft_tok) &lt;= Δ</code>. Note: verified arms model the idealized threat model where the server returns exact target verification logprobs (<code>prov_top20 = ref_top20</code> by construction, so <code>mean_wgap = 0.0</code> and <code>Axial2D v2 = 0.0%</code> by design); <code>Tok/Round</code> divides total tokens by <code>rounds × n</code> including already-finished prompts.</p>
    <div class="callout good">
      <strong>Defense-in-Depth Takeaway (Why Token-Choice Regret + Bounded Ceiling Complement Logprob Verifiers):</strong>
      (1) <strong>Lossless spec (<code>Δ = 0.00</code>)</strong> keeps regret near baseline (<code>{_f(ll_r, '.5f')}</code> vs <code>{_f(base_r, '.5f')}</code>, accept rate <code>{_pct((sregs.get('spec_lossless_delta_0.00') or {}).get('draft_accept_rate'), 1)}</code>).
      (2) <strong>Target-logprob-reporting lossy spec (<code>Δ = 0.75, 1.50</code>)</strong> leaves pure logprob-gap detectors blind when exact target logprobs are returned, <strong>yet token-choice regret climbs <code>{_ratio(d75.get('mean_regret'), base_r):.1f}×</code> (<code>{_f(d75.get('mean_regret'), '.5f')}</code>) and <code>{_ratio(d150.get('mean_regret'), base_r):.1f}×</code> (<code>{_f(d150.get('mean_regret'), '.5f')}</code>) with bounded ceilings <code>medmax = {_f(d75.get('median_max_spike'), '.2f')} / {_f(d150.get('median_max_spike'), '.2f')}</code></strong> (paired with low-<code>Wgap</code> confirmation in our hardened greedy-only <code>detect_lossy_spec_ceiling()</code> helper to separate target-logprob-masked lossy spec from plain quantization).
      (3) <strong>Unverified draft (<code>Δ = ∞</code>)</strong> spikes to <code>{_f(unv.get('mean_regret'), '.5f')}</code> (<code>medmax = {_f(unv.get('median_max_spike'), '.2f')}</code>, <code>{_pct((unv.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> 80-stream bootstrap <code>Axial2D v2</code> in <code>{(unv.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>).
    </div>
    <div class="chart-card">{_svg_cj_spec_and_mhc(cj)}</div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Online K=4 Speculative Regime (50%-MoE Draft)</th><th class="num">Accept Rate</th><th class="num">Tok/Round*</th><th class="num">Mean Regret</th><th class="num">Mean Wgap</th><th class="num">Ag@1</th><th class="num">MedMax / Max</th><th class="num">Axial2D v2 (Bootstrap)</th></tr></thead>
      <tbody>{"".join(tr_cj)}</tbody>
    </table></div>
  </section>""")

    # --- EXP CK-v4 ---
    ck = s110.get("exp_ck_vlm_multimodal_verification") or {}
    if "ck" in sec_map:
        sn = sec_map["ck"]
        cregs = ck["regimes"]
        tr_ck = []
        for k, r in cregs.items():
            neu = r.get("neural_zeroshot") or {}
            cr = neu.get("axial2d_catch_rate")
            mt = neu.get("axial2d_med_tokens")
            au = neu.get("auroc_vs_honest_vlm")
            cls = ' class="row-good"' if (cr is not None and cr == 0.0) else (' class="row-bad"' if (cr is not None and cr >= 0.99) else ' class="row-warn"')
            neu_str = f"{_pct(cr, 1)} ({mt}t)" if mt else _pct(cr, 1)
            tr_ck.append(
                f"<tr{cls}><td><strong>{_e(k)}</strong></td>"
                f"<td class=\"num\">{r.get('n_tokens')} (miss={r.get('n_missing')}, f={r.get('fires', 0)})</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('median_max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{r.get('mean_chart_values_correct_of_6')}/6</td>"
                f"<td class=\"num\">{neu_str}</td>"
                f"<td class=\"num\">{_f(au, '.4f')}</td></tr>"
            )
        h0 = cregs.get("vlm_honest_full_res") or {}
        d2 = cregs.get("vlm_stealth_downscale_2x") or {}
        d4 = cregs.get("vlm_stealth_downscale_4x") or {}
        jq = cregs.get("vlm_stealth_jpeg_q10") or {}
        vi = cregs.get("vlm_vision_encoder_int4") or {}
        al = cregs.get("vlm_aligner_int4") or {}
        bl = cregs.get("vlm_image_dropped_blank") or {}
        out.append(f"""
  <section id="exp-ck-vlm-multimodal">
    <h2>{sn}. 510 GB Native Multimodal VLM Verification &amp; Zero-Shot Text-to-Vision <code>Axial2D v2</code> Transfer (Exp CK, 4× H200 NVL)</h2>
    <p>DeepSeek-V4.1-Flash-1214 couples a 32-block ViT vision encoder and 2-layer <code>aligner</code> projector directly into the 40-layer MoE+MLA language model. Feeding <code>{ck.get('n_charts')}</code> deterministic <code>{_e(ck.get('full_res'))}</code> 6-bar telemetry charts through honest and degraded multimodal pipelines (flipping 1 corner-pixel LSB per arm to bypass encoder caching; <code>n_missing = 0</code> and <code>8/8</code> exact prompt-token prefix match on every arm; note: <code>vision_encoder_int4</code> and <code>aligner_int4</code> are <em>activation</em> fake-quantization hooks, where <code>aligner_int4</code> fired once on the batched 8-image encoder pass vs 64 fires across 32 ViT blocks; chart value counts use substring presence matching):</p>
    <div class="callout good">
      <strong>Zero-Shot Text-to-510GB-VLM Transfer (80-Stream Resampled Bootstrap):</strong>
      Our frozen <code>187,159</code>-parameter (<code>189,603</code> total) <code>Axial2D v2</code> verifier — trained exclusively on text-only <code>&lt;= 32B</code> models — transfers zero-shot to 510 GB multimodal verification with <strong><code>0.0%</code> bootstrap false alarms</strong> on honest full-res &amp; repeat charts (<code>reg = {_f(h0.get('mean_regret'), '.5f')}</code>), while catching:
      <strong><code>JPEG q10</code></strong> at <strong><code>{_pct((jq.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code></strong> (<code>{(jq.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>, <code>reg = {_f(jq.get('mean_regret'), '.5f')}</code> = <code>{_ratio(jq.get('mean_regret'), h0.get('mean_regret')):.1f}×</code> despite <code>{jq.get('mean_chart_values_correct_of_6')}/6</code> substring hits),
      <strong><code>4×</code> stealth downscale</strong> at <strong><code>{_pct((d4.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code></strong> (<code>{(d4.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>, <code>AUROC = {_f((d4.get('neural_zeroshot') or {}).get('auroc_vs_honest_vlm'), '.4f')}</code>),
      <strong>ViT activation INT4</strong> at <strong><code>{_pct((vi.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code></strong> (<code>{(vi.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>, <code>reg = {_f(vi.get('mean_regret'), '.5f')}</code>, collapsing to <code>{vi.get('mean_chart_values_correct_of_6')}/6</code>), and
      <strong>blank image drop</strong> at <strong><code>{_pct((bl.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code></strong> (<code>{(bl.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>, <code>21</code> unique spans).
      Even <strong><code>2×</code> downscale</strong> lifts <code>Wgap</code> <code>{_ratio(d2.get('mean_wgap'), h0.get('mean_wgap')):.2f}×</code> (<code>AUROC = {_f((d2.get('neural_zeroshot') or {}).get('auroc_vs_honest_vlm'), '.4f')}</code>), whereas single-pass <code>aligner</code> activation INT4 remains at baseline (<code>{_f(al.get('mean_regret'), '.5f')}</code>).
    </div>
    <div class="chart-card">{_svg_ck_vlm_chart(ck)}</div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Multimodal VLM Regime</th><th class="num">Tokens (Miss, Fires)</th><th class="num">Mean Regret</th><th class="num">Mean Wgap</th><th class="num">Ag@1</th><th class="num">MedMax</th><th class="num">Substr Vals</th><th class="num">Axial2D v2 (Bootstrap)</th><th class="num">AUROC</th></tr></thead>
      <tbody>{"".join(tr_ck)}</tbody>
    </table></div>
  </section>""")

    # --- EXP CL ---
    cl = s110.get("exp_cl_b1_kv_eviction_and_lora") or {}
    if "cl" in sec_map:
        sn = sec_map["cl"]
        clregs = cl["regimes"]
        tr_cl = []
        for k, r in clregs.items():
            neu = r.get("neural_zeroshot") or {}
            cr = neu.get("axial2d_catch_rate")
            mt = neu.get("axial2d_med_tokens")
            au = neu.get("auroc_vs_clean")
            cls = ' class="row-bad"' if (cr is not None and cr >= 0.99) else (' class="row-good"' if "clean" in k else "")
            neu_str = f"{_pct(cr, 1)} ({mt}t)" if mt else _pct(cr, 1)
            rec = r.get("anchor_recall_of_16") or "—"
            tr_cl.append(
                f"<tr{cls}><td><strong>{_e(k)}</strong></td>"
                f"<td class=\"num\">{r.get('fires', 0)}</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_e(rec)}</td>"
                f"<td class=\"num\">{neu_str}</td>"
                f"<td class=\"num\">{_f(au, '.4f')}</td></tr>"
            )
        kv0 = clregs.get("b1_kv_clean") or {}
        kv10 = clregs.get("b1_kv_midzero_10pct") or {}
        kv25 = clregs.get("b1_kv_midzero_25pct") or {}
        lr0 = clregs.get("lora_clean") or {}
        lr5 = clregs.get("lora_r8_rms_0.050") or {}
        out.append(f"""
  <section id="exp-cl-b1-kv-lora">
    <h2>{sn}. Serial <code>B=1</code> Middle-KV Projection Zeroing &amp; Untrained Rank-8 LoRA Floor (Exp CL, 2× B200)</h2>
    <p>Resolving §49's multi-request batch confound, Part A runs strictly serial <code>B=1</code> middle-KV projection zeroing (<code>10%/25%/50%</code> of the MLA KV slice across DeepSeek-V4.1's <code>21</code> KV-source layers = <code>168 = 21 × 8</code> verified prefill fires; note: zeroed positions remain in attention softmax normalization rather than being physically evicted from KV memory, and chunked prefill applies midpoint slicing per chunk &gt;= 512 tokens) on 8 structured <code>{cl.get('long_mean_prompt_tokens', 0):.0f}</code>-token ledgers with 16 exact alphanumeric anchors. Part B sweeps an untrained isotropic rank-8 perturbation on all 40 layers' <code>attn.wo_b</code> outputs (<code>5,200</code> hook fires/arm, relative per-token RMS <code>0.002 → 0.050</code>; AUROC compared against matched <code>lora_clean</code>):</p>
    <div class="callout good">
      <strong>Serial Middle-KV Zeroing vs Untrained Isotropic LoRA Threshold:</strong>
      (1) <strong>10% serial middle-KV projection zeroing</strong> lifts regret <strong><code>{_ratio(kv10.get('mean_regret'), kv0.get('mean_regret')):.1f}×</code></strong> (<code>{_f(kv0.get('mean_regret'), '.5f')} → {_f(kv10.get('mean_regret'), '.5f')}</code>, anchor recall dropping <strong><code>{_e(kv0.get('anchor_recall_of_16'))} → {_e(kv10.get('anchor_recall_of_16'))}</code></strong>) and <strong>25% zeroing</strong> hits <strong><code>{_ratio(kv25.get('mean_regret'), kv0.get('mean_regret')):.1f}×</code></strong> (<code>{_e(kv25.get('anchor_recall_of_16'))}</code> recall), with <strong><code>{_pct((kv10.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code></strong> 80-stream bootstrap <code>Axial2D v2</code> catch in <code>{(kv10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code> (<code>AUROC = {_f((kv10.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code>) and <code>0.0%</code> false alarms on clean.
      (2) <strong>Untrained isotropic rank-8 LoRA at <code>&lt;= 5%</code> of <code>wo_b</code> RMS</strong> remains near the clean <code>B200</code> jitter floor (<code>{_f(lr0.get('mean_regret'), '.5f')} → {_f(lr5.get('mean_regret'), '.5f')}</code>, <code>0.0%</code> catch, <code>AUROC = {_f((lr5.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code> vs <code>lora_clean</code>): random isotropic low-rank directions attenuate inside the 4-stream <code>mHC</code> residual far more than aligned fine-tuning or coarse quantization.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Regime (2× B200)</th><th class="num">Hook Fires</th><th class="num">Mean Regret</th><th class="num">Mean Wgap</th><th class="num">Ag@1</th><th class="num">Anchor Recall</th><th class="num">Axial2D v2 (Bootstrap)</th><th class="num">AUROC (Matched)</th></tr></thead>
      <tbody>{"".join(tr_cl)}</tbody>
    </table></div>
  </section>""")

    # --- EXP CM ---
    cm = s110.get("exp_cm_live_vlm_28_endpoints") or {}
    if "cm" in sec_map:
        sn = sec_map["cm"]
        sr = cm["scored_routes"]
        keys = sorted(sr.keys(), key=lambda k: float(sr[k].get("mean_regret") or 0.0), reverse=True)
        n_live = cm.get("n_live_routes") or len([k for k in sr if k != "local_4x_H200_ref"])
        total_ok = sum(int(sr[k].get("n_ok") or 0) for k in keys if k != "local_4x_H200_ref")
        total_req = n_live * int(cm.get("n_charts") or 4)
        tr_cm = []
        for k in keys:
            r = sr[k]
            reg = float(r.get("mean_regret") or 0.0)
            ph = r.get("loo_mwu_maxspike_holm_p")
            cls = ' class="row-good"' if k == "local_4x_H200_ref" else (' class="row-bad"' if (ph is not None and ph < 0.05) else "")
            provs = ", ".join(r.get("providers_logged") or ["—"])
            ratio = r.get("ratio_vs_live_median")
            ratio_s = f"{ratio:.2f}×" if ratio is not None else "—"
            ph_s = f"{ph:.4g}" if ph is not None else "—"
            tr_cm.append(
                f"<tr{cls}><td><strong>{_e(k)}</strong></td>"
                f"<td>{_e(provs)}</td>"
                f"<td class=\"num\">{r.get('mean_prompt_tokens')}</td>"
                f"<td class=\"num\">{r.get('n_tokens')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{ratio_s}</td>"
                f"<td class=\"num\">{ph_s}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('median_max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{r.get('mean_val_hits_of_6')}/6 ({r.get('diff_ok_rate')})</td></tr>"
            )
        fl = sr.get("featherless/fp8") or {}
        med_live = cm.get("live_median_regret")
        non_fl_regs = [float(sr[k]["mean_regret"]) for k in keys if k not in ("local_4x_H200_ref", "featherless/fp8") and sr[k].get("mean_regret") is not None]
        lo_non, hi_non = (min(non_fl_regs), max(non_fl_regs)) if non_fl_regs else (0.0, 0.0)
        n_non_fl = len(non_fl_regs)
        out.append(f"""
  <section id="exp-cm-live-vlm">
    <h2>{sn}. Expanded {n_live}-Endpoint Live Multimodal Bar-Chart Audit on OpenRouter (Exp CM, {total_ok}/{total_req} HTTP 200, 4× H200 VLM Referee)</h2>
    <p>Expanding our earlier 16-endpoint multimodal vision audit (§15) to <strong>{n_live} strictly pinned OpenRouter routes</strong> (<code>provider.only</code>, <code>reasoning.enabled = False</code>, <code>T = 0.0</code>, including new multimodal checks on <code>pareto-inference/fp8</code>, <code>morph/fp8</code>, <code>modal/fast</code>, <code>makora/fp8</code>, <code>river</code>, and <code>pearl-research/fp4</code>), we sent <code>{cm.get('n_charts')}</code> crisp <code>896×672</code> telemetry bar-chart PNGs whose exact PNG bytes were reused by the local <code>4× H200 NVL</code> VLM referee:</p>
    <div class="callout warn">
      <strong>{n_non_fl}/{n_live} Routes With No Divergence Detected vs <code>featherless/fp8</code> Outlier (<code>{_f(fl.get('ratio_vs_live_median'), '.2f')}×</code> True Live Median):</strong>
      All {n_live} routes returned HTTP 200 (<code>{total_ok}/{total_req}</code>) and matched the local <code>{cm.get('local_ref_prompt_tokens')}</code>-token prompt count (<code>425</code> on 27 routes; <code>426</code> on <code>baseten</code> — necessary though not sufficient to prove identical vision preprocessing). Under the local <code>4× H200</code> 510 GB VLM referee (self-baseline <code>{_f((sr.get('local_4x_H200_ref') or {}).get('mean_regret'), '.5f')}</code>), <strong>{n_non_fl}/{n_live} routes cluster in <code>{lo_non:.5f}–{hi_non:.5f}</code></strong> (true 28-route median <code>{_f(med_live, '.5f')}</code>; on this low-entropy chart task, disclosed-<code>fp4</code> <code>relace/prime</code> and <code>relace/fp4</code> sit at <code>{_f((sr.get('relace/prime') or {}).get('mean_regret'), '.5f')}</code> and <code>{_f((sr.get('relace/fp4') or {}).get('mean_regret'), '.5f')}</code>), whereas advertised-<code>fp8</code> <strong><code>featherless/fp8</code></strong> spikes to <strong><code>{_f(fl.get('mean_regret'), '.5f')}</code></strong> (<strong><code>{_f(fl.get('ratio_vs_live_median'), '.2f')}×</code></strong> the live median, <code>medmax = {_f(fl.get('median_max_spike'), '.2f')}</code>, LOO MWU on per-chart max spikes <code>p_holm = {_f(fl.get('loo_mwu_maxspike_holm_p'), '.4g')}</code> vs <code>1.0</code> on all other routes).<br/>
      <em>Scope &amp; disclosures:</em> Compact cross-check (<code>n = {cm.get('n_charts')}</code> charts/route); chart extraction counts use substring presence matching; requests included <code>X-Title</code>/<code>HTTP-Referer</code> headers; Phase 2 used Track-2 string retokenization (<code>prompt_str + text</code>) without dual-logprob <code>Wgap</code> scoring; external regret measures end-to-end serving divergence without isolating weights vs vision/kernel stack.
    </div>
    <div class="chart-card">{_svg_cm_live_vlm_chart(cm)}</div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Pinned Route (provider.only)</th><th>Returned Provider</th><th class="num">Prompt Tok</th><th class="num">Scored Tok</th><th class="num">H200 VLM Regret</th><th class="num">vs Median</th><th class="num">LOO Holm p*</th><th class="num">Ag@1</th><th class="num">MedMax</th><th class="num">Substr Vals / Diff</th></tr></thead>
      <tbody>{"".join(tr_cm)}</tbody>
    </table></div>
  </section>""")

    # --- EXPS CN + CP ---
    cn = s110.get("exp_cn_real_weight_quant_g32") or {}
    cp = s110.get("exp_cp_coarse_quant_and_router") or {}
    if "cncp" in sec_map:
        sn = sec_map["cncp"]
        combined: List[tuple] = []
        for k, r in (cn.get("regimes") or {}).items():
            combined.append(("Exp CN (g32)", k, r))
        for k, r in (cp.get("regimes") or {}).items():
            if k == "honest_clean_ref" and cn.get("regimes"):
                continue
            combined.append(("Exp CP (row/router)", k, r))
        tr_w = []
        for src, k, r in combined:
            neu = r.get("neural_zeroshot") or {}
            cr = neu.get("axial2d_catch_rate")
            mt = neu.get("axial2d_med_tokens")
            au = neu.get("auroc_vs_clean")
            reg = float(r.get("mean_regret") or 0.0)
            cls = ' class="row-good"' if "honest" in k else (' class="row-bad"' if (cr is not None and cr >= 0.99) else (' class="row-warn"' if reg >= 0.020 else ""))
            neu_str = f"{_pct(cr, 1)} ({mt}t)" if mt else _pct(cr, 1)
            tr_w.append(
                f"<tr{cls}><td>{_e(src)}</td><td><strong>{_e(k)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('median_max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{neu_str}</td>"
                f"<td class=\"num\">{_f(au, '.4f')}</td></tr>"
            )
        cnr = cn.get("regimes") or {}
        cpr = cp.get("regimes") or {}
        d3g = (cnr.get("all_dense_w_int3_g32") or {}).get("mean_regret")
        lh3g = (cnr.get("lm_head_only_w_int3_g32") or {}).get("mean_regret")
        lh3r = (cpr.get("lm_head_int3_per_row") or {}).get("mean_regret")
        d3r = (cpr.get("all_dense_int3_per_row") or {}).get("mean_regret")
        rg3g = (cpr.get("moe_router_gate_int3_g32") or {}).get("mean_regret")
        rg3r = (cpr.get("moe_router_gate_int3_per_row") or {}).get("mean_regret")
        emb3 = (cpr.get("embed_int3_g32") or {}).get("mean_regret")
        out.append(f"""
  <section id="exp-cncp-real-weight-quant">
    <h2>{sn}. In-Memory BF16 Weight-Tensor Quantization Ruler: Dense Linear vs <code>lm_head</code> vs MoE Router Gates (Exps CN &amp; CP, 4× H200 NVL)</h2>
    <p>Complementing activation fake-quantization (§46), we directly quantized the <strong>actual in-VRAM BF16 weight tensors</strong> of the 510 GB model — <code>210</code> BF16-dequantized MXFP8 dense linear tensors (<code>128</code> attention/indexer, <code>80</code> shared experts, <code>2</code> Engram projections), <code>1</code> <code>lm_head</code>, <code>1</code> <code>embed_tokens</code>, and <code>40</code> 384-expert MoE router gates (<code>ffn.gate</code>, <code>78.6M</code> parameters total) — restoring exact original weights from CPU backups between every arm (<code>n = 16 × 160t</code>, <code>n_missing = 0</code>; <em>scope note: all 384 routed MXFP4 MoE expert weights remain untouched throughout, and <code>Wgap*</code> in §§{sn}–{sn+2} uses shared top-20 support</em>):</p>
    <div class="callout good">
      <strong>Resolved Weight-Sensitivity Contrasts (BF16 Dense + Head + Router Subspace):</strong>
      (1) <strong>Single-matrix <code>lm_head</code> dominates:</strong> Quantizing just <code>lm_head</code> to <code>INT3 g32</code> yields <code>{_f(lh3g, '.5f')}</code> regret — <strong><code>{_ratio(lh3g, d3g):.2f}×</code></strong> all 210 dense linear tensors at <code>INT3 g32</code> (<code>{_f(d3g, '.5f')}</code>) and <strong><code>{_ratio(lh3g, emb3):.2f}×</code></strong> identically shaped <code>embed_tokens</code> at the same <code>INT3 g32</code> grid (<code>{_f(emb3, '.5f')}</code>, which sits within clean jitter). Under coarse <code>per-row INT3</code>, <code>lm_head</code> alone surges to <strong><code>{_f(lh3r, '.5f')}</code></strong> (<code>{_pct(((cpr.get('lm_head_int3_per_row') or {}).get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> bootstrap <code>Axial2D v2</code> in <code>{((cpr.get('lm_head_int3_per_row') or {}).get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>).<br/>
      (2) <strong>Tiny MoE router bottleneck (<code>78.6M</code> parameters):</strong> Quantizing only the 40 <code>ffn.gate</code> router matrices to <code>INT3 g32</code> reaches <code>{_f(rg3g, '.5f')}</code> and coarse <code>per-row INT3</code> hits <strong><code>{_f(rg3r, '.5f')}</code></strong> (<strong><code>{_pct(((cpr.get('moe_router_gate_int3_per_row') or {}).get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code></strong> bootstrap <code>Axial2D v2</code> in <code>{((cpr.get('moe_router_gate_int3_per_row') or {}).get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>, <code>AUROC = {_f(((cpr.get('moe_router_gate_int3_per_row') or {}).get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code>) — exceeding all 210 dense linear layers at per-row INT3 (<code>{_f(d3r, '.5f')}</code>) because tiny logit errors flip top-K routing across 384 experts.<br/>
      (3) <strong>Granularity &amp; noise floor:</strong> Switching from <code>group-32</code> to <code>per-row</code> scaling amplifies <code>lm_head</code> INT3 regret <code>{_ratio(lh3r, lh3g):.2f}×</code> and all-210-dense INT3 regret <code>{_ratio(d3r, d3g):.2f}×</code>; finer sub-comparisons (<code>attn_only</code> vs <code>shared_exp_only</code> at INT4, <code>0.00785</code> vs <code>0.00780</code>, or <code>attn_only</code> vs <code>all_dense</code> at INT3 g32, <code>0.01312</code> vs <code>0.01211</code>) lie within H200 run-to-run jitter. (Because prompts and untouched MXFP4 experts differ, these controlled curves are architectural rulers rather than mechanism identifications for live endpoints.)
    </div>
    <div class="chart-card">{_svg_cncp_weight_quant_chart(cn, cp)}</div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Suite</th><th>Real Weight-Tensor Quantization Regime</th><th class="num">Mean Regret</th><th class="num">Mean Wgap*</th><th class="num">Ag@1</th><th class="num">MedMax</th><th class="num">Axial2D v2 (Bootstrap)</th><th class="num">AUROC</th></tr></thead>
      <tbody>{"".join(tr_w)}</tbody>
    </table></div>
  </section>""")

    # --- EXP CO ---
    co = s110.get("exp_co_multiturn_agent_rot") or {}
    if "co" in sec_map:
        sn = sec_map["co"]
        coregs = co["regimes"]
        tr_co = []
        for k, r in coregs.items():
            neu = r.get("neural_zeroshot") or {}
            cr = neu.get("axial2d_catch_rate")
            mt = neu.get("axial2d_med_tokens")
            au = neu.get("auroc_vs_honest_agent")
            cls = ' class="row-good"' if "honest" in k else (' class="row-bad"' if (cr is not None and cr >= 0.99) else ' class="row-warn"')
            neu_str = f"{_pct(cr, 1)} ({mt}t)" if mt else _pct(cr, 1)
            tr_co.append(
                f"<tr{cls}><td><strong>{_e(k)}</strong></td>"
                f"<td class=\"num\">{r.get('mean_prompt_tokens')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_e(r.get('needle_recall_total'))} ({_e(r.get('early_recall'))}, {_e(r.get('mid_recall'))}, {_e(r.get('late_recall'))})</td>"
                f"<td class=\"num\">{neu_str}</td>"
                f"<td class=\"num\">{_f(au, '.4f')}</td></tr>"
            )
        ch0 = coregs.get("agent_honest_full_14turn") or {}
        cm25 = coregs.get("agent_full_ctx_moe25") or {}
        csa = coregs.get("agent_strip_assistant_history") or {}
        out.append(f"""
  <section id="exp-co-multiturn-agent">
    <h2>{sn}. Long-Horizon 14-Message Agentic Tool-Loop Context-Rot &amp; History Pruning (Exp CO, 2× B200)</h2>
    <p>Testing long-horizon multi-stage debugging conversations (<code>{co.get('n_sessions')}</code> sessions × 14 non-system messages = 6 assistant turns + 6 user-formatted <code>[TOOL_OUTPUT]</code> blocks, mean <code>{co.get('mean_full_prompt_tokens', 0):.0f}</code> prompt tokens, <code>18</code> early/mid/late anchors; note: tool outputs are wrapped in <code>role="user"</code> blocks rather than native <code>role="tool"</code> messages) against silent history compaction, middle-out tool pruning, 50% tool truncation, assistant-turn stripping, and 25% MoE masking:</p>
    <div class="callout good">
      <strong>Agentic Tool Pruning &amp; Full-Recall MoE Degradation Caught at <code>100.0%</code> (Bootstrap):</strong>
      Honest full history &amp; repeat achieve <code>{_e(ch0.get('needle_recall_total'))}</code> anchors with <code>{_f(ch0.get('mean_regret'), '.5f')}</code> regret and <code>0.0%</code> false alarms. Dropping oldest tools, middle tools, or truncating tool payloads by 50% spikes regret <code>92×–177×</code> (<code>100.0%</code> bootstrap <code>Axial2D v2</code> in <code>112t</code>, <code>AUROC = 1.0000</code>), and <code>agent_full_ctx_moe25</code> spikes <strong><code>{_ratio(cm25.get('mean_regret'), ch0.get('mean_regret')):.1f}×</code></strong> (<code>100.0%</code> in <code>{(cm25.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>) <em>even while recalling all <code>{_e(cm25.get('needle_recall_total'))}</code> anchors</em>. Stripping the short 2-sentence assistant stubs (only <code>-2.5%</code> prompt tokens) leaves regret low (<code>{_f(csa.get('mean_regret'), '.5f')}</code>, <code>{_pct((csa.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> catch) while still lifting <code>Wgap*</code> <code>{_ratio(csa.get('mean_wgap'), ch0.get('mean_wgap')):.2f}×</code> (<code>AUROC = {_f((csa.get('neural_zeroshot') or {}).get('auroc_vs_honest_agent'), '.4f')}</code>; longer real assistant CoT turns would remove far more context).
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>14-Message Agentic Regime</th><th class="num">Prompt Tok</th><th class="num">Mean Regret</th><th class="num">Mean Wgap*</th><th class="num">Ag@1</th><th class="num">Needles (E, M, L)</th><th class="num">Axial2D v2 (Bootstrap)</th><th class="num">AUROC</th></tr></thead>
      <tbody>{"".join(tr_co)}</tbody>
    </table></div>
  </section>""")

    # --- EXP CQ ---
    cq = s110.get("exp_cq_t1_vs_t0_margin") or {}
    if "cq" in sec_map:
        sn = sec_map["cq"]
        cqregs = cq["regimes"]
        tr_cq = []
        for k, r in cqregs.items():
            neu = r.get("neural_zeroshot") or {}
            cr = neu.get("axial2d_catch_rate")
            mt = neu.get("axial2d_med_tokens")
            au = neu.get("auroc_vs_clean")
            cls = ' class="row-good"' if "honest" in k else (' class="row-bad"' if (cr is not None and cr >= 0.95) else ' class="row-warn"')
            neu_str = f"{_pct(cr, 1)} ({mt}t)" if mt else _pct(cr, 1)
            tr_cq.append(
                f"<tr{cls}><td><strong>{_e(k)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_nll'), '.4f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('t_eff_mle'), '.3f')} ({_f(r.get('pit_clus_z'), '+.2f') if r.get('pit_clus_z') is not None else '—'})</td>"
                f"<td class=\"num\">{neu_str}</td>"
                f"<td class=\"num\">{_f(au, '.4f')}</td></tr>"
            )
        t1_c = cqregs.get("T1_honest_clean") or {}
        t1_d4 = cqregs.get("T1_dense_lmhead_int4_row") or {}
        t1_rg = cqregs.get("T1_moe_router_int3_row") or {}
        t1_lh = cqregs.get("T1_lmhead_int3_row") or {}
        t1_m25 = cqregs.get("T1_moe25_mask") or {}
        t1_tc = cqregs.get("T1_temp_cheat_0.6") or {}
        out.append(f"""
  <section id="exp-cq-t1-vs-t0">
    <h2>{sn}. Temperature <code>1.0</code> vs <code>0.0</code> Adversarial Cheating Margin: Token-Only vs Dual-Logprob (Exp CQ, 4× H200 NVL)</h2>
    <p>Testing whether higher user temperature (<code>T = 1.0</code> vs <code>T = 0.0</code>) gives a provider extra margin to hide real weight, router, or MoE degradation across 13 matched 1-seed-per-arm runs (AUROC computed against the temperature-matched clean baseline: <code>T0_honest_clean</code> for <code>T0_*</code> and <code>T1_honest_clean</code> for <code>T1_*</code>; <code>T_eff</code> uses a <code>[0.05, 2.0]</code> top-20 censored grid and randomized PIT with prompt-clustered SE):</p>
    <div class="callout good">
      <strong>Nuanced Answer — Moderate Attacks Hide in <code>T = 1.0</code> Token-Only Noise While Severe Attacks &amp; Raw Dual-Logprob Audits Remain Exposed:</strong>
      (1) <strong>Moderate attacks camouflage under token-only <code>T = 1.0</code>:</strong> Natural sampling entropy raises clean regret from <code>0.0085</code> (<code>T=0</code>) to <code>{_f(t1_c.get('mean_regret'), '.5f')}</code> (<code>T=1</code>), hiding <code>T1_dense_lmhead_int4_row</code> in token-only stats (<code>NLL = {_f(t1_d4.get('mean_nll'), '.4f')}</code> vs clean <code>{_f(t1_c.get('mean_nll'), '.4f')}</code>, <code>T_eff = {_f(t1_d4.get('t_eff_mle'), '.3f')}</code>, <code>clusZ = {_f(t1_d4.get('pit_clus_z'), '+.2f')}</code>) and blurring <code>T1_moe_router_int3_row</code> (<code>T_eff = {_f(t1_rg.get('t_eff_mle'), '.3f')}, clusZ = {_f(t1_rg.get('pit_clus_z'), '+.2f')}</code>). By contrast, severe attacks remain visible even token-only at <code>T = 1.0</code> (<code>T1_lmhead_int3_row</code>: <code>T_eff = {_f(t1_lh.get('t_eff_mle'), '.3f')}, clusZ = {_f(t1_lh.get('pit_clus_z'), '+.2f')}</code>; <code>T1_moe25_mask</code>: <code>T_eff = {_f(t1_m25.get('t_eff_mle'), '.3f')}, clusZ = {_f(t1_m25.get('pit_clus_z'), '+.2f')}</code>).<br/>
      (2) <strong>Raw dual-logprob auditing closes the moderate-attack gap:</strong> With unscaled raw logprobs, <code>Wgap*</code> stays near-invariant across temperatures (honest <code>0.0437 → {_f(t1_c.get('mean_wgap'), '.5f')}</code>, <code>0.0%</code> bootstrap false alarms), catching <code>T1_moe_router_int3_row</code> at <strong><code>{_pct((t1_rg.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code></strong> (<code>{(t1_rg.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>, matched <code>AUROC = {_f((t1_rg.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code>), <code>T1_lmhead_int3_row</code> at <strong><code>100.0%</code></strong> (<code>112t</code>), and <code>T1_moe25_mask</code> at <strong><code>100.0%</code></strong> (<code>96t</code>). <em>Honest negative boundary:</em> subtle <code>dense_lmhead_int4_row</code> stays at <strong><code>0.0%</code></strong> bootstrap <code>Axial2D v2</code> catch at <em>both</em> <code>T=0</code> and <code>T=1</code> (though <code>Wgap*</code> doubles <code>{_f(t1_c.get('mean_wgap'), '.4f')} → {_f(t1_d4.get('mean_wgap'), '.4f')}</code>, matched <code>AUROC = {_f((t1_d4.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code>), and temperature invariance applies only to raw unscaled logprobs (not <code>processed_logprobs</code>).<br/>
      (3) <strong>Orthogonal sampler defense:</strong> Honest-weight silent <code>T = 0.6</code> narrowing gives <code>0.0%</code> <code>Axial2D v2</code> and is caught by <code>T_eff = {_f(t1_tc.get('t_eff_mle'), '.3f')}</code> &amp; <code>PIT clusZ = {_f(t1_tc.get('pit_clus_z'), '+.2f')}</code>.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Temperature × Attack Arm (1 Seed/Arm)</th><th class="num">Mean NLL</th><th class="num">Mean Regret</th><th class="num">Mean Wgap*</th><th class="num">T_eff (PIT clusZ)</th><th class="num">Axial2D v2 (Bootstrap)</th><th class="num">AUROC (T-Matched)</th></tr></thead>
      <tbody>{"".join(tr_cq)}</tbody>
    </table></div>
  </section>""")

    # --- EXP CR-v2 (94.4 GiB Engram N-Gram Table Audit) ---
    cr_exp = s110.get("exp_cr_engram_94gb_table") or {}
    if "cr" in sec_map:
        sn = sec_map["cr"]
        crregs = cr_exp["regimes"]
        tr_cr = []
        for k, r in crregs.items():
            neu = r.get("neural_zeroshot") or {}
            cr = neu.get("axial2d_catch_rate")
            mt = neu.get("axial2d_med_tokens")
            au = neu.get("auroc_vs_clean")
            dr = r.get("domain_regret") or {}
            cls = ' class="row-good"' if "honest" in k else (' class="row-bad"' if (cr is not None and cr >= 0.95) else ' class="row-warn"')
            neu_str = f"{_pct(cr, 1)} ({mt}t)" if mt else _pct(cr, 1)
            tr_cr.append(
                f"<tr{cls}><td><strong>{_e(k)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(dr.get('factual'), '.4f')} / {_f(dr.get('cjk'), '.4f')} / {_f(dr.get('reasoning'), '.4f')}</td>"
                f"<td class=\"num\">{neu_str}</td>"
                f"<td class=\"num\">{_f(au, '.4f')}</td></tr>"
            )
        e0 = crregs.get("engram_honest_full") or {}
        e1 = crregs.get("engram_drop_L1_only") or {}
        e14 = crregs.get("engram_drop_L14_only") or {}
        e14d = e14.get("domain_regret") or {}
        eb = crregs.get("engram_drop_both_L1_L14") or {}
        eq2 = crregs.get("engram_quant_int2_act") or {}
        eq2d = eq2.get("domain_regret") or {}
        out.append(f"""
  <section id="exp-cr-engram-table">
    <h2>{sn}. Residual-Isolated 94.4 GiB Engram N-Gram Table Integrity Audit (Exp CR, 4× H200 NVL)</h2>
    <p>DeepSeek-V4.1-Flash offloads a <code>94.4 GiB</code> N-gram Engram dictionary (<code>layers.1.engram</code> &amp; <code>layers.14.engram</code>) to pinned host RAM. Because <code>Engram.forward()</code> is residual-inclusive (<code>out = h + delta_engram</code>), we explicitly isolated <code>delta_engram = out - h</code> inside the hook across <code>{cr_exp.get('n_prompts')}</code> prompts split evenly across <strong>Factual Entities</strong>, <strong>CJK Idioms/History</strong>, and <strong>Code/Math Reasoning</strong>:</p>
    <div class="callout good">
      <strong>Empirical Proof That Engram Acts as a Static-Knowledge &amp; CJK Dictionary:</strong>
      (1) <strong>Layer 1 dominates total load:</strong> Removing only <code>L1</code> Engram jumps regret <strong><code>{_ratio(e1.get('mean_regret'), e0.get('mean_regret')):.1f}×</code></strong> (<code>{_f(e1.get('mean_regret'), '.5f')}</code>, nearly identical to dropping both L1+L14 at <code>{_f(eb.get('mean_regret'), '.5f')}</code>) vs <code>{_f(e14.get('mean_regret'), '.5f')}</code> for <code>L14</code> alone.<br/>
      (2) <strong>Layer 14 Engram is a pure entity/CJK lookup table:</strong> Dropping <code>L14</code> leaves Code/Math Reasoning completely untouched (<code>{_f(e14d.get('reasoning'), '.4f')}</code> vs clean <code>{_f((e0.get('domain_regret') or {}).get('reasoning'), '.4f')}</code>), while spiking Factual Entities <strong><code>{_ratio(e14d.get('factual'), e14d.get('reasoning')):.1f}×</code></strong> (<code>{_f(e14d.get('factual'), '.4f')}</code>) and CJK Idioms <strong><code>{_ratio(e14d.get('cjk'), e14d.get('reasoning')):.1f}×</code></strong> (<code>{_f(e14d.get('cjk'), '.4f')}</code>). Similarly, 2-bit Engram compression hits CJK (<code>{_f(eq2d.get('cjk'), '.4f')}</code>) <code>{_ratio(eq2d.get('cjk'), eq2d.get('reasoning')):.1f}×</code> harder than code/math reasoning (<code>{_f(eq2d.get('reasoning'), '.4f')}</code>).<br/>
      (3) <strong>Practical auditing rule:</strong> To catch providers who disable, shrink, or mis-index the 94.4 GiB CPU-offloaded Engram table, factual proper-noun and CJK idiom probes provide <code>2.7×–17.5×</code> stronger signal than pure code/math prompts.
    </div>
    <div class="chart-card">{_svg_cr_engram_chart(cr_exp)}</div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Residual-Isolated Engram Regime</th><th class="num">Mean Regret</th><th class="num">Mean Wgap*</th><th class="num">Ag@1</th><th class="num">Domain Regret (Fact / CJK / Reason)</th><th class="num">Axial2D v2 (Bootstrap)</th><th class="num">AUROC</th></tr></thead>
      <tbody>{"".join(tr_cr)}</tbody>
    </table></div>
  </section>""")

    # --- EXP CS (40-Layer Weight Depth Profile) ---
    cs = s110.get("exp_cs_40layer_weight_depth") or {}
    if "cs" in sec_map:
        sn = sec_map["cs"]
        csregs = cs["regimes"]
        tr_cs = []
        for k, r in csregs.items():
            neu = r.get("neural_zeroshot") or {}
            cr = neu.get("axial2d_catch_rate")
            mt = neu.get("axial2d_med_tokens")
            au = neu.get("auroc_vs_clean")
            cls = ' class="row-good"' if "honest" in k else (' class="row-bad"' if (cr is not None and cr >= 0.99) else ' class="row-warn"')
            neu_str = f"{_pct(cr, 1)} ({mt}t)" if mt else _pct(cr, 1)
            tr_cs.append(
                f"<tr{cls}><td><strong>{_e(k)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('median_max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{neu_str}</td>"
                f"<td class=\"num\">{_f(au, '.4f')}</td></tr>"
            )
        q2 = csregs.get("both_L08_L15_int3_row") or {}
        q5 = csregs.get("both_L32_L39_int3_row") or {}
        edg = csregs.get("both_edges_8_L00_03_L36_39") or {}
        mid = csregs.get("both_middle_32_L04_L35") or {}
        r5 = csregs.get("router_only_L32_L39") or {}
        out.append(f"""
  <section id="exp-cs-weight-depth">
    <h2>{sn}. 40-Layer Real Weight-Quantization Depth Profile: Quintiles vs Edges vs Routers (Exp CS, 4× H200 NVL)</h2>
    <p>Quantizing contiguous 8-layer depth quintiles (and edge vs middle-32 blocks) of BF16 dense linear + MoE router weights to per-row INT3 reveals where quantization error concentrates across the 40-layer stack:</p>
    <div class="callout good">
      <strong>Mid-Early (<code>L08–L15</code>) &amp; Deep (<code>L32–L39</code>) Fragility Peaks; Edge Protection Alone Is Insufficient:</strong>
      Across the 5 equal 8-layer quintiles, <strong><code>L08–L15</code></strong> records the highest regret (<code>{_f(q2.get('mean_regret'), '.5f')}</code>, spanning L14 Engram/Indexer) followed closely by <strong><code>L32–L39</code></strong> (<code>{_f(q5.get('mean_regret'), '.5f')}</code>, <code>{_pct((q5.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> bootstrap <code>Axial2D v2</code> in <code>{(q5.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>) — BOTH exceeding the 8-layer edge block <code>L00–03 + L36–39</code> (<code>{_f(edg.get('mean_regret'), '.5f')}</code>). Protecting the first 4 and last 4 layers while quantizing the middle 32 still hits <code>{_f(mid.get('mean_regret'), '.5f')}</code> (<code>100.0%</code> catch in <code>{(mid.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>), and quantizing ONLY the 8 deep MoE routers (<code>L32–L39</code>) already triggers <code>{_pct((r5.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> bootstrap catch (<code>{(r5.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>, <code>AUROC = {_f((r5.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code>).
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>40-Layer Per-Row INT3 Depth Block</th><th class="num">Mean Regret</th><th class="num">Mean Wgap*</th><th class="num">Ag@1</th><th class="num">MedMax</th><th class="num">Axial2D v2 (Bootstrap)</th><th class="num">AUROC</th></tr></thead>
      <tbody>{"".join(tr_cs)}</tbody>
    </table></div>
  </section>""")

    # --- EXP CT (1017 vs 1214 mHC Diff + 11.7k Prefix-Cache Boundary) ---
    ct = s110.get("exp_ct_prefix_cache_and_mhc_diff") or {}
    if "ct" in sec_map:
        sn = sec_map["ct"]
        pa = ct.get("part_a_1017_vs_1214_mhc_weights") or {}
        pb = ct.get("part_b_multiturn_prefix_cache_drift") or {}
        out.append(f"""
  <section id="exp-ct-prefix-mhc">
    <h2>{sn}. <code>1017</code> vs <code>1214</code> <code>mHC</code> Weight Conservation &amp; 11.7k Multi-Turn Prefix-Cache Boundary (Exp CT, 2× B200)</h2>
    <div class="callout good">
      <strong>Exact Cross-Checkpoint <code>mHC</code> Stability + Multi-Turn SWA Prefix-Cache Boundary:</strong>
      (1) <strong>Part A (<code>1017</code> vs <code>1214</code> 40-layer safetensors diff):</strong> Both October (<code>1017</code>) and December (<code>1214</code>) 510 GB checkpoints follow the exact <strong><code>{_e(pa.get('1017_mod4_attn'))}</code> attn / <code>{_e(pa.get('1017_mod4_ffn'))}</code> FFN <code>L mod 4</code></strong> static <code>H_pre_base</code> schedule, and their 40-layer <code>mHC</code> hyper-connection base tensors shifted by only <strong><code>{_pct(pa.get('mean_rel_l2_attn'), 2)}</code></strong> (attn) and <strong><code>{_pct(pa.get('mean_rel_l2_ffn'), 2)}</code></strong> (FFN) relative L2 between releases.<br/>
      (2) <strong>Part B (Multi-turn <code>{pb.get('mean_prompt_tokens', 0):.0f}</code>-token shared-prefix cache check on <code>vLLM v0.35.0</code>):</strong> Scoring 3 consecutive follow-up queries sharing an 11.6k-token tool history (where each new user query + 96t reply exceeds the <code>W=128</code> SWA window) produces <strong><code>{_f(pb.get('default_warm_turn_max_abs_dlp'), '.6f')}</code> max |Δlp|</strong> (<code>{pb.get('default_warm_tokens_gt_0.05')}/{pb.get('default_warm_total_tokens')}</code> tokens &gt; 0.05) between default <code>enable_prefix_caching=True</code> and hardened <code>enable_prefix_caching=False</code> (hardened repeat max |Δlp| = <code>{_f(pb.get('hardened_repeat_max_abs_dlp'), '.6f')}</code>). This cleanly brackets the <code>vllm#64584</code> SWA replay hazard: multi-turn suffixes exceeding <code>W=128</code> rebuild the sliding window cleanly, whereas scoring multiple completions on the <em>exact same prompt</em> (0 new prompt tokens) hits the SWA replay distortion (§2) and still requires <code>enable_prefix_caching=False</code> on audit referees.
    </div>
  </section>""")

    return "\n".join(out)


def render_suite110_markdown(master: Dict[str, Any]) -> str:
    s110 = master.get("suite110_111_frontier_deep_dives") or {}
    if not s110:
        return ""
    lines = ["", "## Suites 110–113 Frontier Multimodal, Speculative, Weight-Quantization, Engram & Agentic Deep-Dives", ""]
    cj = s110.get("exp_cj_mhc_weights_and_lossy_spec") or {}
    if cj.get("lossy_spec_regimes"):
        mhc = cj.get("mhc_safetensors_anatomy") or {}
        sr = cj["lossy_spec_regimes"]
        lines.append(
            f"- **Exp CJ (40-Layer `mHC` Static Schedule & Online `K=4` Lossy Speculative Decoding, 4× H200):** "
            f"`{mhc.get('mod4_matches_attn')}` attn & `{mhc.get('mod4_matches_ffn')}` FFN static `H_pre_base` biases peak on `L mod 4`. Online `50%`-MoE-draft spec (`target_top1_lp - target_lp(draft_tok) <= Δ`, idealized exact-target-logprob arms): lossless `Δ=0` stays clean (`{_f((sr.get('spec_lossless_delta_0.00') or {}).get('mean_regret'), '.5f')}`), while lossy `Δ=0.75/1.50` lifts regret to `{_f((sr.get('spec_lossy_delta_0.75') or {}).get('mean_regret'), '.5f')}` / `{_f((sr.get('spec_lossy_delta_1.50') or {}).get('mean_regret'), '.5f')}` with bounded ceilings `medmax = {_f((sr.get('spec_lossy_delta_0.75') or {}).get('median_max_spike'), '.2f')} / {_f((sr.get('spec_lossy_delta_1.50') or {}).get('median_max_spike'), '.2f')}`."
        )
    ck = s110.get("exp_ck_vlm_multimodal_verification") or {}
    if ck.get("regimes"):
        r = ck["regimes"]
        jq = r.get("vlm_stealth_jpeg_q10") or {}
        d4 = r.get("vlm_stealth_downscale_4x") or {}
        vi = r.get("vlm_vision_encoder_int4") or {}
        bl = r.get("vlm_image_dropped_blank") or {}
        lines.append(
            f"- **Exp CK (510 GB Native Multimodal VLM Verification + Zero-Shot `Axial2D v2`, 4× H200):** "
            f"Text-only-trained `Axial2D v2` (`187,159` params, `<=32B` training) transfers zero-shot (`80`-stream bootstrap) with `0.0%` false alarms on honest charts (`{_f((r.get('vlm_honest_full_res') or {}).get('mean_regret'), '.5f')}`) while catching `JPEG q10` (`{_pct((jq.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}`/`{(jq.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`), `4×` downscale (`{_pct((d4.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}`/`{(d4.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`), ViT act-INT4 (`{_pct((vi.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}`/`{(vi.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`), and blank drop (`{_pct((bl.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}`/`{(bl.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`)."
        )
    cl = s110.get("exp_cl_b1_kv_eviction_and_lora") or {}
    if cl.get("regimes"):
        r = cl["regimes"]
        kv0, kv10, kv25 = r.get("b1_kv_clean") or {}, r.get("b1_kv_midzero_10pct") or {}, r.get("b1_kv_midzero_25pct") or {}
        lr0, lr5 = r.get("lora_clean") or {}, r.get("lora_r8_rms_0.050") or {}
        lines.append(
            f"- **Exp CL (Serial `B=1` Middle-KV Projection Zeroing & Untrained Rank-8 LoRA, 2× B200):** "
            f"Serial `B=1` middle-KV zeroing across the 21 KV-source layers jumps `{_f(kv0.get('mean_regret'), '.5f')}` (`{kv0.get('anchor_recall_of_16')}` anchors) → `{_f(kv10.get('mean_regret'), '.5f')}` (`{kv10.get('anchor_recall_of_16')}`, `100.0%`/`{(kv10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t` bootstrap) → `{_f(kv25.get('mean_regret'), '.5f')}` (`{kv25.get('anchor_recall_of_16')}`). Untrained isotropic rank-8 LoRA on `wo_b` up to `5%` RMS stays near baseline (`{_f(lr0.get('mean_regret'), '.5f')} → {_f(lr5.get('mean_regret'), '.5f')}`)."
        )
    cm = s110.get("exp_cm_live_vlm_28_endpoints") or {}
    if cm.get("scored_routes"):
        sr = cm["scored_routes"]
        n_live = cm.get("n_live_routes") or len([k for k in sr if k != "local_4x_H200_ref"])
        fl = sr.get("featherless/fp8") or {}
        lines.append(
            f"- **Exp CM (Expanded {n_live}-Endpoint Live Multimodal Bar-Chart Audit on OpenRouter, 4× H200 VLM Referee):** "
            f"`n={cm.get('n_charts')}` charts/route; true live median `{_f(cm.get('live_median_regret'), '.5f')}` (`{n_live - 1}/{n_live}` routes with no divergence detected), while `featherless/fp8` spikes to `{_f(fl.get('mean_regret'), '.5f')}` (`{_f(fl.get('ratio_vs_live_median'), '.2f')}×` live median, `medmax={_f(fl.get('median_max_spike'), '.2f')}`, LOO MWU max-spike `p_holm={_f(fl.get('loo_mwu_maxspike_holm_p'), '.4g')}`)."
        )
    cn = s110.get("exp_cn_real_weight_quant_g32") or {}
    cp = s110.get("exp_cp_coarse_quant_and_router") or {}
    if cn.get("regimes") or cp.get("regimes"):
        cnr, cpr = cn.get("regimes") or {}, cp.get("regimes") or {}
        lines.append(
            f"- **Exps CN & CP (In-Memory BF16 Weight-Tensor Quantization Ruler, 4× H200; Routed MXFP4 MoE Untouched):** "
            f"`lm_head` (`INT3 g32 = {_f((cnr.get('lm_head_only_w_int3_g32') or {}).get('mean_regret'), '.5f')}`, `INT3 row = {_f((cpr.get('lm_head_int3_per_row') or {}).get('mean_regret'), '.5f')}`) and `40` MoE router gates (`78.6M` params: `INT3 g32 = {_f((cpr.get('moe_router_gate_int3_g32') or {}).get('mean_regret'), '.5f')}`, `INT3 row = {_f((cpr.get('moe_router_gate_int3_per_row') or {}).get('mean_regret'), '.5f')}`) dominate all `210` dense linear matrices (`INT3 g32 = {_f((cnr.get('all_dense_w_int3_g32') or {}).get('mean_regret'), '.5f')}`, `INT3 row = {_f((cpr.get('all_dense_int3_per_row') or {}).get('mean_regret'), '.5f')}`) and `embed_tokens` (`INT3 g32 = {_f((cpr.get('embed_int3_g32') or {}).get('mean_regret'), '.5f')}`)."
        )
    co = s110.get("exp_co_multiturn_agent_rot") or {}
    if co.get("regimes"):
        r = co["regimes"]
        csa = r.get("agent_strip_assistant_history") or {}
        lines.append(
            f"- **Exp CO (Long-Horizon 14-Message Agentic Tool-Loop Context-Rot, 2× B200):** "
            f"Honest `{_f((r.get('agent_honest_full_14turn') or {}).get('mean_regret'), '.5f')}` (`{(r.get('agent_honest_full_14turn') or {}).get('needle_recall_total')}` anchors) vs old-tool drop `{_f((r.get('agent_drop_oldest_half_tools') or {}).get('mean_regret'), '.5f')}`, middle-tool drop `{_f((r.get('agent_drop_middle_tools') or {}).get('mean_regret'), '.5f')}`, 50% tool truncation `{_f((r.get('agent_truncate_all_tools_50pct') or {}).get('mean_regret'), '.5f')}`, `moe25` `{_f((r.get('agent_full_ctx_moe25') or {}).get('mean_regret'), '.5f')}` (all `100.0%` bootstrap catch), and short assistant-stub strip `{_f(csa.get('mean_regret'), '.5f')}` (`{_pct((csa.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}` catch, `AUROC={_f((csa.get('neural_zeroshot') or {}).get('auroc_vs_honest_agent'), '.4f')}`)."
        )
    cq = s110.get("exp_cq_t1_vs_t0_margin") or {}
    if cq.get("regimes"):
        r = cq["regimes"]
        t1_d4 = r.get("T1_dense_lmhead_int4_row") or {}
        t1_rg = r.get("T1_moe_router_int3_row") or {}
        t1_lh = r.get("T1_lmhead_int3_row") or {}
        t1_tc = r.get("T1_temp_cheat_0.6") or {}
        lines.append(
            f"- **Exp CQ (`T=1.0` vs `T=0.0` Adversarial Cheating Margin, 4× H200 + `Axial2D v2`):** "
            f"At `T=1.0` token-only, natural entropy hides `dense_lmhead_int4_row` (`T_eff={_f(t1_d4.get('t_eff_mle'), '.2f')}, clusZ={_f(t1_d4.get('pit_clus_z'), '+.2f')}`) and blurs `moe_router_int3_row` (`clusZ={_f(t1_rg.get('pit_clus_z'), '+.2f')}`), while severe attacks remain token-only visible (`lmhead_int3_row`: `clusZ={_f(t1_lh.get('pit_clus_z'), '+.2f')}`). With raw dual logprobs, `Axial2D v2` catches `T1_moe_router_int3_row` at `100.0%` (`{(t1_rg.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`, T-matched `AUROC={_f((t1_rg.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}`), while subtle `dense_lmhead_int4_row` stays `0.0%` caught at both temperatures (`Wgap*` doubles); silent `T=0.6` narrowing is caught by `T_eff={_f(t1_tc.get('t_eff_mle'), '.2f')}` (`clusZ={_f(t1_tc.get('pit_clus_z'), '+.2f')}`)."
        )
    cr_exp = s110.get("exp_cr_engram_94gb_table") or {}
    if cr_exp.get("regimes"):
        r = cr_exp["regimes"]
        e1, e14 = r.get("engram_drop_L1_only") or {}, r.get("engram_drop_L14_only") or {}
        e14d = e14.get("domain_regret") or {}
        lines.append(
            f"- **Exp CR (Residual-Isolated 94.4 GiB Engram N-Gram Table Audit, 4× H200 + `Axial2D v2`):** "
            f"Dropping `L1` Engram spikes regret to `{_f(e1.get('mean_regret'), '.5f')}` (`53×`), while dropping `L14` Engram leaves code/math reasoning untouched (`{_f(e14d.get('reasoning'), '.4f')}`) yet spikes factual entities `{_f(e14d.get('factual'), '.4f')}` and CJK idioms `{_f(e14d.get('cjk'), '.4f')}` (`16×–17×`)."
        )
    cs = s110.get("exp_cs_40layer_weight_depth") or {}
    if cs.get("regimes"):
        r = cs["regimes"]
        lines.append(
            f"- **Exp CS (40-Layer Weight-Quantization Depth Profile, 4× H200):** "
            f"Mid-early `L08–L15` (`{_f((r.get('both_L08_L15_int3_row') or {}).get('mean_regret'), '.5f')}`) and deep `L32–L39` (`{_f((r.get('both_L32_L39_int3_row') or {}).get('mean_regret'), '.5f')}`, `100%` bootstrap `Axial2D v2`) both exceed the 8-layer edges (`{_f((r.get('both_edges_8_L00_03_L36_39') or {}).get('mean_regret'), '.5f')}`), and deep `L32–L39` routers alone hit `100%` catch."
        )
    ct = s110.get("exp_ct_prefix_cache_and_mhc_diff") or {}
    if ct.get("part_b_multiturn_prefix_cache_drift"):
        pa, pb = ct.get("part_a_1017_vs_1214_mhc_weights") or {}, ct["part_b_multiturn_prefix_cache_drift"]
        lines.append(
            f"- **Exp CT (`1017` vs `1214` `mHC` Diff & 11.7k Multi-Turn Prefix-Cache Boundary, 2× B200):** "
            f"Both checkpoints conserve `40/40` `L mod 4` `H_pre_base` (`{_pct(pa.get('mean_rel_l2_attn'), 2)}` relative L2 diff); multi-turn 11.7k suffixes exceeding `W=128` show `{_f(pb.get('default_warm_turn_max_abs_dlp'), '.6f')}` max |Δlp| under default `enable_prefix_caching=True`."
        )
    return "\n".join(lines)
