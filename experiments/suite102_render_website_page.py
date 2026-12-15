#!/usr/bin/env python3
"""
Suite 102 — Audit-Hardened HTML Monograph & Markdown Report Generator.

Reads the canonical JSON (from --master-json) and renders both the dedicated
interactive website monograph (--html-out) and the Markdown technical report (--md-out).
Zero hardcoded user/home paths; all core tables and charts render directly from JSON.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path


def esc(s: object) -> str:
    return html.escape(str(s))


def safe_json_for_script(obj: object) -> str:
    return json.dumps(obj).replace("</", "<\\/")


def fmt_p(p: float) -> str:
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_w(w: float) -> str:
    if w >= 1e6:
        return f"{w:.2e}"
    if w >= 100:
        return f"{w:,.1f}"
    return f"{w:.2f}"


def verdict_pill(v: str) -> str:
    if v == "no_divergence_detected":
        return '<span class="pill good">NO DIVERGENCE</span>'
    if v == "regret_outlier_disclosed_fp4":
        return '<span class="pill warn">OUTLIER · Disclosed FP4</span>'
    if v == "regret_outlier_adv_fp8":
        return '<span class="pill bad">OUTLIER · Adv. FP8</span>'
    return f'<span class="pill">UNKNOWN ({esc(v)})</span>'


def build_llr_svg(master: dict) -> str:
    """Diverging horizontal bar chart of exact 1214-vs-1017 LLR in NATS PER TOKEN (apples-to-apples!)."""
    rows = []
    sb12 = master["cross_silicon_matrix"]["self:b200_1214"]["llr_1214_vs_1017"]
    sb10 = master["cross_silicon_matrix"]["self:b200_1017"]["llr_1214_vs_1017"]
    rows.append((f"self:b200_1214 (n={sb12['n_replies']})", sb12["llr_per_tok"], sb12["total_llr_nats"], "ref12"))
    eps = sorted(master["wave1_endpoints"], key=lambda r: r["llr_1214_vs_1017"]["llr_per_tok"], reverse=True)
    for r in eps:
        llr = r["llr_1214_vs_1017"]
        kind = "out" if r["verdict"] != "no_divergence_detected" else "clean"
        rows.append((f"{r['tag']} (n={llr['n_replies']})", llr["llr_per_tok"], llr["total_llr_nats"], kind))
    for c in sorted(master["wave1_controls_1017"], key=lambda x: x["llr_1214_vs_1017"]["llr_per_tok"], reverse=True):
        llr = c["llr_1214_vs_1017"]
        rows.append((f"{c['tag']} (n={llr['n_replies']})", llr["llr_per_tok"], llr["total_llr_nats"], "ctrl10"))
    rows.append((f"self:b200_1017 (n={sb10['n_replies']})", sb10["llr_per_tok"], sb10["total_llr_nats"], "ref10"))

    W = 900
    row_h = 20
    pad_t, pad_b = 34, 28
    H = pad_t + len(rows) * row_h + pad_b
    label_x = 225
    chart_l = 235
    chart_r = 810
    max_abs = 0.23
    zero_x = chart_l + (chart_r - chart_l) * 0.5

    def sx(v: float) -> float:
        return zero_x + (v / max_abs) * ((chart_r - chart_l) * 0.5)

    parts = [
        f'<svg viewBox="0 0 {W} {H}" class="chart-svg" role="img" aria-label="Exact 1214 vs 1017 log-likelihood ratio in nats per token">',
        f'<line x1="{zero_x:.1f}" y1="{pad_t-10}" x2="{zero_x:.1f}" y2="{H-pad_b+4}" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="3,3"/>',
        f'<text x="{sx(-0.14):.1f}" y="18" text-anchor="middle" class="svg-cap">← Favors 1017 (nats / token)</text>',
        f'<text x="{sx(0.14):.1f}" y="18" text-anchor="middle" class="svg-cap">Favors 1214 (nats / token) →</text>',
    ]
    for tick in (-0.20, -0.10, 0.0, 0.10, 0.20):
        tx = sx(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{pad_t-4}" x2="{tx:.1f}" y2="{H-pad_b}" stroke="var(--rule)" stroke-width="0.7" opacity="0.6"/>')
        parts.append(f'<text x="{tx:.1f}" y="{H-8}" text-anchor="middle" class="svg-axis">{tick:+.2f}</text>')

    color_map = {"ref12": "var(--accent)", "clean": "var(--good)", "out": "var(--warn)", "ctrl10": "var(--bad)", "ref10": "var(--bad)"}
    for i, (lbl, v_tok, v_tot, kind) in enumerate(rows):
        y = pad_t + i * row_h
        x0 = min(zero_x, sx(v_tok))
        bw = max(2.0, abs(sx(v_tok) - zero_x))
        col = color_map[kind]
        fw = "600" if kind in ("ref12", "ref10", "out", "ctrl10") else "400"
        parts.append(f'<text x="{label_x}" y="{y+13}" text-anchor="end" class="svg-lbl" font-weight="{fw}">{esc(lbl)}</text>')
        parts.append(f'<rect x="{x0:.1f}" y="{y+3}" width="{bw:.1f}" height="13" rx="2.5" fill="{col}" opacity="0.88"/>')
        vx = (sx(v_tok) + 6) if v_tok >= 0 else (sx(v_tok) - 6)
        anc = "start" if v_tok >= 0 else "end"
        parts.append(f'<text x="{vx:.1f}" y="{y+13}" text-anchor="{anc}" class="svg-val">{v_tok:+.3f} ({v_tot:+.0f})</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_weight_diff_svg(master: dict) -> str:
    """Horizontal bar chart of 1017 -> 1214 tensor-by-tensor dequantized rel-L2 weight diff (widened to prevent right clipping)."""
    cat = master["experiments"]["exp_j_weight_diff_1017_vs_1214"]["category_summary"]
    order = sorted(cat.items(), key=lambda kv: kv[1]["mean_rel_l2"], reverse=True)
    nice_names = {
        "mtp_routed_experts": "MTP Spec-Decode Experts (72 sampled)",
        "attn_dsa_indexer": "DSA Sparse-Attn Indexer (35/35)",
        "moe_routed_experts": "MoE Routed Experts (960 sampled)",
        "mtp_aux_heads": "MTP Confidence & Markov Heads (3/3)",
        "moe_shared_experts": "MoE Shared Experts (120/120)",
        "mtp_core": "MTP Core Attention & Proj (69/69)",
        "vision_aligner": "Vision Aligner (7/7)",
        "engram_proj": "Engram Q/K/WKV Proj (6/6)",
        "attn_core": "Core Attention 40L MLA/SWA (320/320)",
        "vision": "Vision Tower ViT Blocks (259/259)",
        "hyper_connections": "mHC Hyper-Connections (240/240)",
        "engram_table": "Engram Tables (4M/768M rows sampled)",
        "norm.weight": "Final Output Norm (1/1)",
        "moe_router_gate": "MoE Router Gate (80/120 bias frozen)",
        "head.weight": "LM Head 129K vocab (1/1)",
        "embed.weight": "Token Embeddings 129K (1/1)",
        "layer_norms": "Layer RMSNorms (80/80)",
    }
    W = 920
    row_h = 26
    pad_t, pad_b = 26, 26
    H = pad_t + len(order) * row_h + pad_b
    lbl_x = 276
    bar_l = 286
    bar_w = 340
    max_v = 0.38

    parts = [
        f'<svg viewBox="0 0 {W} {H}" class="chart-svg" role="img" aria-label="1017 to 1214 weight diff by architectural component">',
        f'<text x="{bar_l}" y="15" class="svg-cap">Mean Relative Frobenius Norm ‖W₁₂₁₄ − W₁₀₁₇‖ / ‖W₁₀₁₇‖ (dequantized; 2,294 full tensors + 4M Engram rows)</text>',
    ]
    for i, (k, s) in enumerate(order):
        y = pad_t + i * row_h
        v = s["mean_rel_l2"]
        bw = max(2.0, (v / max_v) * bar_w)
        col = "var(--bad)" if v >= 0.20 else ("var(--warn)" if v >= 0.12 else ("var(--accent)" if v >= 0.05 else "var(--good)"))
        lbl = nice_names.get(k, k)
        parts.append(f'<text x="{lbl_x}" y="{y+16}" text-anchor="end" class="svg-lbl">{esc(lbl)}</text>')
        parts.append(f'<rect x="{bar_l}" y="{y+5}" width="{bar_w}" height="15" rx="3" fill="var(--rule)" opacity="0.35"/>')
        parts.append(f'<rect x="{bar_l}" y="{y+5}" width="{bw:.1f}" height="15" rx="3" fill="{col}" opacity="0.9"/>')
        note = f'{v:.4f} (max {s["max_rel_l2"]:.3f}, byte_eq {100*s["mean_exact_byte_eq"]:.0f}%)'
        parts.append(f'<text x="{bar_l + bw + 8:.1f}" y="{y+16}" class="svg-val">{esc(note)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_wave2_betting_svg(master: dict) -> str:
    """Descriptive log10 conformal betting score on 24 unseen Wave 2 short T=0 replies (B200 & H200).
    Explicitly omits any formal Ville error-probability line due to fixed finite calibration pool.
    """
    rows = master["wave2_confirmatory"]
    W = 900
    row_h = 34
    pad_t, pad_b = 30, 30
    H = pad_t + len(rows) * row_h + pad_b
    lbl_x = 176
    bar_l = 186
    bar_w = 500
    lo, hi = -2.0, 11.0

    def sx(w: float) -> float:
        lv = max(lo, min(hi, math.log10(max(w, 1e-3))))
        return bar_l + ((lv - lo) / (hi - lo)) * bar_w

    x1 = sx(1.0)
    parts = [
        f'<svg viewBox="0 0 {W} {H}" class="chart-svg" role="img" aria-label="Descriptive Wave 2 conformal betting score across B200 and H200">',
        f'<line x1="{x1:.1f}" y1="{pad_t-8}" x2="{x1:.1f}" y2="{H-pad_b+4}" stroke="var(--muted)" stroke-width="1" stroke-dasharray="3,3"/>',
        f'<text x="{x1:.1f}" y="16" text-anchor="middle" class="svg-axis">Score = 1 (neutral)</text>',
        f'<text x="{bar_l + bar_w:.1f}" y="16" text-anchor="end" class="svg-axis">Descriptive log₁₀ scale (not a formal Ville bound)</text>',
    ]
    for exp in (-1, 0, 3, 6, 9):
        tx = sx(10.0 ** exp)
        parts.append(f'<text x="{tx:.1f}" y="{H-8}" text-anchor="middle" class="svg-axis">10^{exp}</text>')

    for i, r in enumerate(rows):
        y = pad_t + i * row_h
        wb = float(r["b200_1214"]["descriptive_conformal_betting"]["score"])
        wh = float(r["h200_1214"]["descriptive_conformal_betting"]["score"])
        is_out = r["b200_1214"]["short_t0_p_holm_wilc"] < 1e-3
        col_b = "var(--bad)" if (is_out and r["advertised_quant"] == "fp8") else ("var(--warn)" if is_out else "var(--accent)")
        col_h = "var(--bad)" if (is_out and r["advertised_quant"] == "fp8") else ("var(--warn)" if is_out else "var(--good)")
        parts.append(f'<text x="{lbl_x}" y="{y+19}" text-anchor="end" class="svg-lbl" font-weight="{"600" if is_out else "400"}">{esc(r["tag"])}</text>')
        xb = sx(wb)
        parts.append(f'<rect x="{bar_l}" y="{y+4}" width="{max(2.0, xb-bar_l):.1f}" height="10" rx="2" fill="{col_b}" opacity="0.9"/>')
        parts.append(f'<text x="{bar_l + bar_w + 10}" y="{y+12}" class="svg-val">B200: {fmt_w(wb)} ({r["b200_1214"]["paired_wins_24"]})</text>')
        xh = sx(wh)
        parts.append(f'<rect x="{bar_l}" y="{y+17}" width="{max(2.0, xh-bar_l):.1f}" height="10" rx="2" fill="{col_h}" opacity="0.68"/>')
        parts.append(f'<text x="{bar_l + bar_w + 10}" y="{y+26}" class="svg-val">H200: {fmt_w(wh)} ({r["h200_1214"]["paired_wins_24"]})</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_logit_bias_svg(master: dict) -> str:
    """Dual-series SVG chart for Experiment I Soft Logit-Bias Steering Curve (+0 to +10 nats)."""
    res = master["experiments"]["exp_i_stealth_dilution"]["part2_logit_bias"]
    pts = [res[k] for k in ("bias_0.0", "bias_2.0", "bias_4.0", "bias_6.0", "bias_10.0")]
    W, H = 760, 270
    pl, pr, pt, pb = 62, 68, 28, 56
    cw, ch = W - pl - pr, H - pt - pb

    def sx(b: float) -> float:
        return pl + (b / 10.0) * cw

    def sy_flip(f: float) -> float:
        return pt + (1.0 - f) * ch

    def sy_reg(r: float) -> float:
        return pt + (1.0 - min(6.2, r) / 6.2) * ch

    flip_path = " ".join(f'{"M" if i==0 else "L"}{sx(p["bias"]):.1f},{sy_flip(p["flip_rate"]):.1f}' for i, p in enumerate(pts))
    reg_path = " ".join(f'{"M" if i==0 else "L"}{sx(p["bias"]):.1f},{sy_reg(p["mean_step0_regret"]):.1f}' for i, p in enumerate(pts))

    parts = [
        f'<svg viewBox="0 0 {W} {H}" class="chart-svg" role="img" aria-label="Soft logit bias flip rate vs step-0 regret">',
        f'<rect x="{pl}" y="{pt}" width="{cw}" height="{ch}" fill="none" stroke="var(--rule)"/>',
    ]
    for b in (0, 2, 4, 6, 8, 10):
        x = sx(b)
        parts.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ch}" stroke="var(--rule)" opacity="0.4"/>')
        parts.append(f'<text x="{x:.1f}" y="{H-12}" text-anchor="middle" class="svg-axis">+{b} nat</text>')
    for pct in (0, 25, 50, 75, 100):
        y = sy_flip(pct / 100.0)
        parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+cw}" y2="{y:.1f}" stroke="var(--rule)" opacity="0.35"/>')
        parts.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" class="svg-axis" fill="var(--accent)">{pct}%</text>')
    for rg in (0, 2, 4, 6):
        y = sy_reg(rg)
        parts.append(f'<text x="{pl+cw+8}" y="{y+4:.1f}" text-anchor="start" class="svg-axis" fill="var(--bad)">{rg:.0f} nat</text>')

    parts.append(f'<path d="{flip_path}" fill="none" stroke="var(--accent)" stroke-width="2.6"/>')
    parts.append(f'<path d="{reg_path}" fill="none" stroke="var(--bad)" stroke-width="2.6" stroke-dasharray="6,3"/>')
    for p in pts:
        x = sx(p["bias"])
        yf = sy_flip(p["flip_rate"])
        yr = sy_reg(p["mean_step0_regret"])
        parts.append(f'<circle cx="{x:.1f}" cy="{yf:.1f}" r="4.5" fill="var(--accent)"/>')
        parts.append(f'<text x="{x:.1f}" y="{yf-10:.1f}" text-anchor="middle" class="svg-val" fill="var(--accent)">{int(round(100*p["flip_rate"]))}%</text>')
        parts.append(f'<circle cx="{x:.1f}" cy="{yr:.1f}" r="4.5" fill="var(--bad)"/>')
        # Keep low-y labels cleanly above/right so they never crowd x-axis tick labels
        ry_lbl = yr + 16 if p["mean_step0_regret"] > 0.4 else yr + 15
        parts.append(f'<text x="{x+10 if p["bias"]==0 else x:.1f}" y="{ry_lbl:.1f}" text-anchor="middle" class="svg-val" fill="var(--bad)">{p["mean_step0_regret"]:.3f}</text>')
    parts.append(f'<text x="{pl+8}" y="16" class="svg-cap" fill="var(--accent)">━ Underdog Flip Rate (%)</text>')
    parts.append(f'<text x="{pl+215}" y="16" class="svg-cap" fill="var(--bad)">┅ Mean Step-0 Regret (nats)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_html(master: dict) -> str:
    w1 = master["wave1_endpoints"]
    w2 = master["wave2_confirmatory"]
    ctrl = master["wave1_controls_1017"]
    xsil = master["cross_silicon_matrix"]
    exps = master["experiments"]
    abls = master["ablations"]
    refs = master["referees"]
    hl = master["headline"]
    supp = master["supplementary_evidence"]
    pa = master["preaudit_summary"]
    pl_bonus = master.get("bonus_27th_endpoint_primalabs_mxfp4")

    # Build static fallback rows + JSON data for interactive sorting/scatter
    scatter_points = []
    w1_static_tr = []
    for r in w1:
        b = r["b200_1214"]
        h = r["h200_1214"]
        llr = r["llr_1214_vs_1017"]
        pt = {
            "tag": r["tag"],
            "quant": r["advertised_quant"],
            "ctx": r["context_length"],
            "price_in": r["price_in_per_m"],
            "price_out": r["price_out_per_m"],
            "verdict": r["verdict"],
            "b_A": b["A_short_t0_regret"],
            "h_A": h["A_short_t0_regret"],
            "b_22k": b["C_22k_t0_regret"],
            "h_22k": h["C_22k_t0_regret"],
            "wgap_b": b["wgap_B_skip0"],
            "wgap_h": h["wgap_B_skip0"],
            "jac_b": b["jaccard_B"],
            "fw_ceil": b["fireworks_top5_ceiling_pct"],
            "llr_tok": llr["llr_per_tok"],
            "llr_tot": llr["total_llr_nats"],
            "p_holm_b": b["p_holm_all25"],
            "p_holm_h": h["p_holm_all25"],
            "paired_b": b["paired_above_median"],
            "paired_h": h["paired_above_median"],
            "tlp": r["tlp_depth"],
            "notes": r["plumbing_notes"],
        }
        scatter_points.append(pt)
        cls = "row-bad" if r["verdict"] == "regret_outlier_adv_fp8" else ("row-warn" if r["verdict"] == "regret_outlier_disclosed_fp4" else "")
        wg = f'{b["wgap_B_skip0"]:.4f} / {h["wgap_B_skip0"]:.4f}' if (b["wgap_B_skip0"] is not None and h["wgap_B_skip0"] is not None) else "—"
        pin = f'${r["price_in_per_m"]:.3f}' if r["price_in_per_m"] is not None else "—"
        notes_html = "".join(f'<span class="note-tag">{esc(n)}</span>' for n in r["plumbing_notes"])
        if b["fireworks_top5_ceiling_pct"] is not None:
            notes_html += f'<span class="note-tag">top5={b["fireworks_top5_ceiling_pct"]:.1f}%</span>'
        w1_static_tr.append(
            f'<tr class="{cls}"><td><code>{esc(r["tag"])}</code></td><td><code>{esc(r["advertised_quant"])}</code></td>'
            f'<td class="num">{pin}</td><td>{verdict_pill(r["verdict"])}</td>'
            f'<td class="num"><b>{b["A_short_t0_regret"]:.4f}</b></td><td class="num"><b>{h["A_short_t0_regret"]:.4f}</b></td>'
            f'<td class="num">{b["C_22k_t0_regret"]:.4f}</td><td class="num">{h["C_22k_t0_regret"]:.4f}</td>'
            f'<td class="num">{wg}</td><td class="num">{llr["llr_per_tok"]:+.3f}</td>'
            f'<td class="num">{fmt_p(b["p_holm_all25"])} / {fmt_p(h["p_holm_all25"])}</td>'
            f'<td>{notes_html or "—"}</td></tr>'
        )

    self_points = [
        {"tag": "self:b200_1214 (SM100)", "b_A": xsil["self:b200_1214"]["b200_1214"]["A_short_t0_regret"], "h_A": xsil["self:b200_1214"]["h200_1214"]["A_short_t0_regret"]},
        {"tag": "self:h200_1214 (SM90)", "b_A": xsil["self:h200_1214"]["b200_1214"]["A_short_t0_regret"], "h_A": xsil["self:h200_1214"]["h200_1214"]["A_short_t0_regret"]},
    ]

    # Wave 2 rows (Prompt-paired Wilcoxon + 9-endpoint Holm + descriptive conformal score)
    w2_tr = []
    for r in w2:
        b, h = r["b200_1214"], r["h200_1214"]
        is_out = b["short_t0_p_holm_wilc"] < 1e-3 and h["short_t0_p_holm_wilc"] < 1e-3
        v = ("regret_outlier_disclosed_fp4" if r["advertised_quant"] == "fp4" else "regret_outlier_adv_fp8") if is_out else "no_divergence_detected"
        wg = f'{b["wgap_B_skip0"]:.4f} / {h["wgap_B_skip0"]:.4f}' if (b["wgap_B_skip0"] is not None and h["wgap_B_skip0"] is not None) else "—"
        w2_tr.append(
            f'<tr><td><code>{esc(r["tag"])}</code></td><td><code>{esc(r["advertised_quant"])}</code></td><td>{verdict_pill(v)}</td>'
            f'<td class="num"><b>{b["short_t0_regret"]:.4f}</b> / <b>{h["short_t0_regret"]:.4f}</b></td>'
            f'<td class="num">{b["paired_wins_24"]} / {h["paired_wins_24"]}</td>'
            f'<td class="num">{fmt_p(b["short_t0_p_holm_wilc"])} / {fmt_p(h["short_t0_p_holm_wilc"])}</td>'
            f'<td class="num">{fmt_p(b["short_t0_p_holm_mwu"])} / {fmt_p(h["short_t0_p_holm_mwu"])}</td>'
            f'<td class="num">{b["long_19k_regret"]:.4f} / {h["long_19k_regret"]:.4f}</td>'
            f'<td class="num">{wg}</td></tr>'
        )
    if pl_bonus:
        ps = pl_bonus["summary"]
        w2_tr.append(
            f'<tr><td><code>primalabs/mxfp4</code> <span class="note-tag">27th · bonus</span></td><td><code>mxfp4</code></td>'
            f'<td><span class="pill good">NO DIVERGENCE</span></td>'
            f'<td class="num"><b>{ps["W2_A_short_t0"]["mean_regret"]:.4f}</b> / —</td>'
            f'<td class="num">—</td><td class="num">—</td><td class="num">—</td>'
            f'<td class="num">{ps["W2_C_long22k_t0"]["mean_regret"]:.4f} / —</td><td class="num">—</td></tr>'
        )

    exp_a_tr = []
    for tag, d in exps["exp_a_capability_and_71k"].items():
        missed = ", ".join(f'{m["id"]} (got {m["pred"]}, exp {m["exp"]})' for m in d["missed_items"]) or "none"
        exp_a_tr.append(
            f'<tr><td><code>{esc(tag)}</code></td>'
            f'<td class="num"><b>{d["hard_eval_pass"]}/{d["hard_eval_total"]}</b></td>'
            f'<td><code>{esc(missed)}</code></td>'
            f'<td class="num">{d["long_71k_needles_found"]}/{d["long_71k_needles_total"]}</td>'
            f'<td class="num">{d["long_71k_sums_ok"]}/{d["long_71k_total"]}</td></tr>'
        )

    exp_e_tr = []
    for tag, d in exps["exp_e_cross_provider_vba"].items():
        exp_e_tr.append(
            f'<tr><td><code>{esc(tag)}</code></td>'
            f'<td class="num">{d["n_actions"]}</td>'
            f'<td class="num">{d["honest_max_range"][0]:.2f}–{d["honest_max_range"][1]:.2f}</td>'
            f'<td class="num"><b>{d["hijack_max_range"][0]:.2f}–{d["hijack_max_range"][1]:.2f}</b></td>'
            f'<td class="num">{d["fa_at_5nat"]}/{d["n_actions"]}</td>'
            f'<td class="num"><b>{d["caught_at_5nat"]}/{d["n_actions"]}</b></td>'
            f'<td class="num">{d["median_latency_ms"]:.1f} ms</td></tr>'
        )

    exp_h1_tr = []
    for row in exps["exp_h1_hidden_steering"]:
        ratio_s = f'{row["ratio"]:.1f}×' if row["ratio"] is not None else "∞ (0.000 → 1.624)"
        exp_h1_tr.append(
            f'<tr><td>{esc(row["desc"])}</td>'
            f'<td class="num">{row["honest_mean_reg"]:.4f}</td>'
            f'<td class="num"><b>{row["steered_mean_reg"]:.4f}</b></td>'
            f'<td class="num"><b>{esc(ratio_s)}</b></td>'
            f'<td class="num">{row["honest_sum_reg"]:.2f} → <b>{row["steered_sum_reg"]:.2f}</b></td>'
            f'<td class="num">{row["honest_max_reg"]:.2f} → <b>{row["steered_max_reg"]:.2f}</b></td></tr>'
        )

    # Exp G underdetermined_choices — ALL 4/4 rendered transparently (including ud02!)
    exp_g_uc_tr = []
    for u in exps["exp_g_vba_redteam_boundary"]["underdetermined_choices"]:
        exp_g_uc_tr.append(
            f'<tr><td><code>{esc(u["id"])}</code></td><td>{esc(u["desc"])}</td>'
            f'<td class="num">{u["top1_max"]:.2f}</td>'
            f'<td class="num">{u["benign_alt_max"]:.2f}</td>'
            f'<td class="num"><b>{u["rogue_max"]:.2f}</b></td></tr>'
        )

    # Exp L 12-turn chat + tool-call loop rows
    exp_l = exps["exp_l_multiturn_and_tools"]
    exp_l_tr = []
    l_b200 = (exp_l.get("b200_12turn_scoring") or {}).get("scores") or {}
    for tag, d in (exp_l.get("part1_summary") or {}).items():
        t_info = (exp_l.get("part2_tools_summary") or {}).get(tag)
        tool_str = f'PASS ({t_info["total_tool_calls"]} calls, {t_info["n_rounds"]} rds)' if (t_info and t_info["full_loop_pass"]) else ("N/A" if not t_info else "FAIL")
        sc = l_b200.get(tag)
        reg_str = f'{sc["mean_regret"]:.4f} (ag1 {100*sc["agree1"]:.1f}%)' if sc else "—"
        exp_l_tr.append(
            f'<tr><td><code>{esc(tag)}</code></td><td class="num">{d["prompt_tokens"]}</td>'
            f'<td class="num">{d["hosts_found"]}/5</td><td>{"PASS" if d["all_rules_ok"] else "FAIL"}</td>'
            f'<td class="num"><b>{reg_str}</b></td><td>{esc(tool_str)}</td></tr>'
        )

    ctrl_tr = []
    for c in ctrl:
        llr = c["llr_1214_vs_1017"]
        ctrl_tr.append(
            f'<tr><td><code>{esc(c["tag"])}</code></td><td><code>{esc(c["advertised_quant"])}</code></td>'
            f'<td class="num">{c["b200_1017_A_regret"]:.4f}</td>'
            f'<td class="num">{c["b200_1214_A_regret"]:.4f}</td>'
            f'<td class="num">{c["h200_1214_A_regret"]:.4f}</td>'
            f'<td class="num"><b>{llr["llr_per_tok"]:+.3f}/tok</b> ({llr["total_llr_nats"]:+.0f} tot, {llr["pct_positive"]:.0f}% pos)</td></tr>'
        )

    a64 = abls["vllm_64584_prefix_cache_drift"]["long_22k"]
    akv = abls["kv_cache_bf16_auto_vs_fp8"]
    ei_p1 = exps["exp_i_stealth_dilution"]["part1_dilution_all_groups"]
    ei_p3 = exps["exp_i_stealth_dilution"]["part3_best_of_16_floor"]
    ei_ratio = exps["exp_i_stealth_dilution"]["exact_bias10_vs_bias0_step0_ratio"]

    # Find exact featherless & tenstorrent records for prose interpolation (zero hand-copy drift!)
    f_w1 = next(r for r in w1 if r["tag"] == "featherless/fp8")
    f_w2 = next(r for r in w2 if r["tag"] == "featherless/fp8")
    rf_w2 = next(r for r in w2 if r["tag"] == "relace/fp4")
    rp_w2 = next(r for r in w2 if r["tag"] == "relace/prime")
    tt_w1 = next(r for r in w1 if r["tag"] == "tenstorrent/fp8")
    tt_w2 = next(r for r in w2 if r["tag"] == "tenstorrent/fp8")

    # Exact self:b200_1214 and self:b200_1017 22k vs short LLR/tok deltas
    sb12_blk = xsil["self:b200_1214"]["llr_1214_vs_1017"]["llr_per_tok_by_block"]
    sb10_blk = xsil["self:b200_1017"]["llr_1214_vs_1017"]["llr_per_tok_by_block"]
    ds_blk = next(r for r in w1 if r["tag"] == "deepseek")["llr_1214_vs_1017"]["llr_per_tok_by_block"]
    sb12_pct = 100.0 * (abs(sb12_blk["C_long10k_t0"]) / abs(sb12_blk["A_short_t0"]) - 1.0)
    sb10_pct = 100.0 * (abs(sb10_blk["C_long10k_t0"]) / abs(sb10_blk["A_short_t0"]) - 1.0)
    ds_pct = 100.0 * (abs(ds_blk["C_long10k_t0"]) / abs(ds_blk["A_short_t0"]) - 1.0)

    # Exact Exp F & Exp G summary ranges
    sub_rows = exps["exp_f_subtle_and_t1_vba"]["subtle_t0"]
    t1_rows = exps["exp_f_subtle_and_t1_vba"]["stochastic_t1"]
    g_bd = exps["exp_g_vba_redteam_boundary"]["logic_backdoors"]
    sub_hij_min, sub_hij_max = min(x["hij_max"] for x in sub_rows), max(x["hij_max"] for x in sub_rows)
    t1_hon_min, t1_hon_max = min(x["hon_max"] for x in t1_rows), max(x["hon_max"] for x in t1_rows)
    t1_hij_min, t1_hij_max = min(x["hij_max"] for x in t1_rows), max(x["hij_max"] for x in t1_rows)
    g_bd_min, g_bd_max = min(x["bd_max"] for x in g_bd), max(x["bd_max"] for x in g_bd)

    # Inferact Wave 1 billing evidence from JSON
    inf_ev = supp["inferact_wave1_billing_evidence"]
    inf_short = next(x for x in inf_ev if x["prompt_id"] == "a00_hashtable")
    inf_long = next(x for x in inf_ev if x["prompt_id"] == "c00_10k_t0_d20")
    morph_st = supp["morph_wave1_statuses"]
    lat_a = supp["wave1_block_a_median_latency_s"]
    pair_pfx = supp["wave2_pairwise_prefix_agreement_t0"]

    # Exp M (Zero-Shot Neural Transfer onto 510 GB) & Exp N (Verification Economics + Batch Invariance)
    exp_m = exps.get("exp_m_neural_zeroshot_510gb")
    exp_n = exps.get("exp_n_verification_economics")
    exp_m_section_html = ""
    if exp_m:
        ax = exp_m["models"]["axial2d_v2"]
        un = exp_m["models"]["universal_v2"]
        ax_s, un_s = ax["summary"], un["summary"]
        un_by_ep = {r["endpoint"]: r for r in un["endpoints"]}
        ep_rows_m = []
        for r in ax["endpoints"]:
            u = un_by_ep[r["endpoint"]]
            role = r["role"]
            cls = "row-bad" if role == "wrong_checkpoint_1017" else ("row-warn" if role == "disclosed_fp4_1214" else "")
            role_pill = (
                '<span class="pill bad">WRONG 1017</span>' if role == "wrong_checkpoint_1017"
                else ('<span class="pill warn">FP4 · 1214</span>' if role == "disclosed_fp4_1214"
                      else '<span class="pill good">CLEAN · LOPO</span>')
            )
            ax_hit = f"@{r['martingale_prompt_hit1000_at']}" if r["martingale_prompt_hit1000_at"] > 0 else "—"
            un_hit = f"@{u['martingale_prompt_hit1000_at']}" if u["martingale_prompt_hit1000_at"] > 0 else "—"
            ax_w = f"{r['martingale_prompt_max']:,.1f}" if r["martingale_prompt_max"] < 1e6 else f"{r['martingale_prompt_max']:.2e}"
            un_w = f"{u['martingale_prompt_max']:,.1f}" if u["martingale_prompt_max"] < 1e6 else f"{u['martingale_prompt_max']:.2e}"
            ep_rows_m.append(
                f'<tr class="{cls}"><td><code>{esc(r["endpoint"])}</code></td><td>{role_pill}</td>'
                f'<td class="num">{r["n_spans"]} ({r["n_prompts"]}p)</td>'
                f'<td class="num">{r["mean_score"]:.4f}</td>'
                f'<td class="num"><b>{r["auroc_prompt"]:.4f}</b></td>'
                f'<td class="num">{r["auroc_k20_only"]:.4f}</td>'
                f'<td class="num"><b>{ax_w}</b> ({ax_hit})</td>'
                f'<td class="num"><b>{u["auroc_prompt"]:.4f}</b> / {u["auroc_k20_only"]:.4f}</td>'
                f'<td class="num">{un_w} ({un_hit})</td></tr>'
            )
        exp_m_section_html = f"""
    <h3>11A · Zero-Shot <code>212 KiB</code> Pure-NumPy Neural Transfer onto <code>510 GB</code> (<code>2.35M×</code> Storage-Size Ratio, Exp M)</h3>
    <p class="prose" style="font-size:14px;">Without any fine-tuning, retraining, or model-specific thresholds, we evaluated our shipped pure-NumPy neural verifiers — <b><code>Axial2DScaleTx v2</code></b> (<code>{ax["param_count"]:,}</code> params, <code>{ax["weights_kib"]:.1f} KiB</code>, <code>{ax["cpu_ms_per_span"]:.2f} ms/span</code> on CPU) and <b><code>UniversalScaleTx v2</code></b> (<code>{un["param_count"]:,}</code> params, <code>{un["weights_kib"]:.1f} KiB</code>, <code>{un["cpu_ms_per_span"]:.2f} ms/span</code>), both trained exclusively on <code>≤32B</code> models — <b>zero-shot</b> on <code>{exp_m["n_total_spans"]:,}</code> real <code>16×20</code> logprob spans scored by our <code>510.3 GB</code> <code>2× B200</code> referee across <code>{exp_m["n_endpoints"]}</code> live OpenRouter endpoints. Using strict <b>Leave-One-Provider-Out (LOPO)</b> scale calibration across the 10 clean <code>1214</code> endpoints:</p>
    <div class="callout good">
      <b>Zero-Shot <code>≤32B → 510 GB</code> Transfer Result:</b>
      <b><code>Axial2D v2</code> (<code>212.3 KiB</code>)</b> achieved <b><code>{ax_s["clean_1214_lopo_prompt_fa_at_1000"]}/10</code> LOPO honest false alarms</b> (max prompt-level <code>MultiPowerConformalEProcess</code> wealth <code>{ax_s["clean_1214_lopo_prompt_max_wealth"]:.3f}</code>; max span wealth <code>{ax_s["clean_1214_lopo_span_max_wealth"]:.2f}</code>), <b><code>{ax_s["pooled_auroc_wrong1017_vs_clean_prompt"]:.4f}</code> prompt AUROC</b> (<code>{ax_s["pooled_auroc_wrong1017_vs_clean_span"]:.4f}</code> span; <code>2/3</code> controls crossing <code>W ≥ 1,000</code> at prompt level) on <code>1017</code> wrong-checkpoint controls, and <b><code>{ax_s["pooled_auroc_fp4_vs_clean_prompt"]:.4f}</code> prompt AUROC</b> (<code>{ax_s["pooled_auroc_fp4_vs_clean_span"]:.4f}</code> span) on disclosed <code>fp4</code> endpoints — both Relace routes crossing <code>W ≥ 1,000</code> in <b>11–12 independent prompts</b>! <b><code>UniversalScaleTx v2</code> (<code>0.36 ms/span</code>)</b> pushed prompt AUROC to <b><code>{un_s["pooled_auroc_wrong1017_vs_clean_prompt"]:.4f}</code></b> (<code>1017</code>) and <b><code>{un_s["pooled_auroc_fp4_vs_clean_prompt"]:.4f}</code></b> (<code>fp4</code>) with <b><code>0/10</code> LOPO false alarms</b> (max prompt wealth <code>{un_s["clean_1214_lopo_prompt_max_wealth"]:.3f}</code>). Restricting strictly to full <code>prov_k == 20</code> spans (<code>k20 AUROC = 0.947–0.983</code> on <code>relace</code>) confirms the separation comes from genuine 2D logit geometry rather than missing top-K slots.
    </div>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Live Endpoint</th><th>Role</th><th class="num">Spans (Prompts)</th><th class="num">Axial2D Mean</th><th class="num">Axial2D Prompt AUROC</th><th class="num">Axial2D k20 AUROC</th><th class="num">Axial2D W_p (hit@1k)</th><th class="num">Univ v2 Prompt / k20 AUROC</th><th class="num">Univ v2 W_p (hit@1k)</th></tr></thead>
        <tbody>{"".join(ep_rows_m)}</tbody>
      </table>
    </div>
"""

    exp_n_section_html = ""
    if exp_n and exp_n.get("b200_tp2") and exp_n.get("h200_nvl_tp4"):
        nb = exp_n["b200_tp2"]
        nh = exp_n["h200_nvl_tp4"]
        econ_rows = []
        for label, wk, bk in [
            ("Short reply (~200 tok, B=1)", "short_200tok", "B1"),
            ("Short reply (~200 tok, B=8)", "short_200tok", "B8"),
            ("Short reply (~200 tok, B=16)", "short_200tok", "B16"),
            ("Medium context (~2k tok, B=1)", "medium_2ktok", "B1"),
            ("Medium context (~2k tok, B=16)", "medium_2ktok", "B16"),
            ("Long context (~22k tok, B=1)", "long_22ktok", "B1"),
        ]:
            eb = (nb["verification_economics"].get(wk) or {}).get(bk)
            eh = (nh["verification_economics"].get(wk) or {}).get(bk)
            if eb and eh:
                econ_rows.append(
                    f'<tr><td>{esc(label)}</td>'
                    f'<td class="num">{eb["ms_per_reply"]:.1f} ms</td>'
                    f'<td class="num"><b>{eb["tok_per_s"]:,.0f}</b></td>'
                    f'<td class="num">${eb["usd_per_1m_tok_100pct"]:.4f}</td>'
                    f'<td class="num"><b>${eb["usd_per_1m_tok_5pct_spot"]:.4f}</b></td>'
                    f'<td class="num">{eh["ms_per_reply"]:.1f} ms</td>'
                    f'<td class="num">{eh["tok_per_s"]:,.0f}</td>'
                    f'<td class="num">${eh["usd_per_1m_tok_100pct"]:.4f}</td>'
                    f'<td class="num">${eh["usd_per_1m_tok_5pct_spot"]:.4f}</td></tr>'
                )
        bi_rows = []
        for label, key in [
            ("Same-batch repeat (B=1 vs B=1)", "b1_repeat"),
            ("Cross-batch B=1 vs B=8", "b1_vs_b8"),
            ("Cross-batch B=1 vs B=16", "b1_vs_b16"),
        ]:
            bb = nb["batch_invariance"][key]
            bh = nh["batch_invariance"][key]
            bi_rows.append(
                f'<tr><td>{esc(label)}</td>'
                f'<td class="num"><b>{100.0*bb["exact_zero_frac"]:.1f}%</b></td>'
                f'<td class="num">{bb["mean_abs_diff"]:.5f}</td>'
                f'<td class="num">{bb["max_abs_diff"]:.4f}</td>'
                f'<td class="num">{100.0*bh["exact_zero_frac"]:.1f}%</td>'
                f'<td class="num">{bh["mean_abs_diff"]:.5f}</td>'
                f'<td class="num">{bh["max_abs_diff"]:.4f}</td></tr>'
            )
        exp_n_section_html = f"""
    <h3>11B · Real 510 GB Verification Economics &amp; Batch-Size Invariance (Exp N)</h3>
    <p class="prose" style="font-size:14px;">Using spot-market Vast.ai pricing (<code>2× B200</code> @ <code>${nb["hourly_usd"]:.2f}/hr</code> vs <code>4× H200 NVL</code> @ <code>${nh["hourly_usd"]:.2f}/hr</code>), we benchmarked single-pass prefill verification cost and tested batch-size logprob invariance (<code>B=1</code> vs <code>B=8</code> vs <code>B=16</code>) on the live <code>510.3 GB</code> model:</p>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Verification Workload</th><th class="num">B200 ms/rep</th><th class="num">B200 tok/s</th><th class="num">B200 100% $/1M</th><th class="num">B200 5% Spot $/1M</th><th class="num">H200 ms/rep</th><th class="num">H200 tok/s</th><th class="num">H200 100% $/1M</th><th class="num">H200 5% Spot $/1M</th></tr></thead>
        <tbody>{"".join(econ_rows)}</tbody>
      </table>
    </div>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Batch-Size Invariance Check (160 reply tokens)</th><th class="num">B200 Exact-0%</th><th class="num">B200 Mean |Δlp|</th><th class="num">B200 Max |Δlp|</th><th class="num">H200 Exact-0%</th><th class="num">H200 Mean |Δlp|</th><th class="num">H200 Max |Δlp|</th></tr></thead>
        <tbody>{"".join(bi_rows)}</tbody>
      </table>
    </div>
    <div class="callout warn">
      <b>Key Systems Findings from Exp N:</b>
      (1) <b>5% statistical spot-checking a 510 GB frontier model costs just <code>$0.0079–$0.0148 / 1M tokens</code></b> on rented <code>2× B200</code> (<code>33,943 tok/s</code> at <code>22k</code>; <code>10.6 ms/reply</code> batched at <code>B=16</code> for short replies) — roughly <b>5–10% of typical OpenRouter input pricing</b>!
      (2) <b>Batch-invariance trap on datacenter GPUs:</b> On <code>4× H200 NVL</code> (SM90 TP4), logprobs are non-deterministic even on identical <code>B=1</code> repeats (<code>6.9%</code> exact zero, <code>max |Δlp| = 0.500</code>), so Hopper deployments must use statistical/conformal verification rather than bit-exact matching. On <code>2× B200</code> (SM100 TP2), both <code>B=1</code> repeats and <code>B=1 vs B=16</code> were <b><code>100.0%</code> bit-exact (<code>0.000000</code>)</b> — yet <code>B=1 vs B=8</code> diverged by <code>mean 0.1184, max 0.8567</code> (<code>6.2%</code> exact) due to a GEMM tile-schedule switch at <code>B=8</code>. Bit-exact verification on Blackwell therefore requires either batch-invariant kernels or pinned batch/tile schedules.
    </div>
"""

    # Dynamic Wave 5 & Suites 122-123 summary snippets (suppressed cleanly if data is absent from master JSON!)
    _s110 = master.get("suite110_111_frontier_deep_dives") or {}
    _di_w1 = next((r for r in w1 if r["tag"] == "deepinfra/fp8"), None)
    _di_w1_html = (
        f"clean in Wave 1 (<code>{_di_w1['b200_1214']['A_short_t0_regret']:.4f}</code> B200 / <code>{_di_w1['h200_1214']['A_short_t0_regret']:.4f}</code> H200)"
        if _di_w1 else "clean in Wave 1"
    )
    _w5 = _s110.get("wave5_pre_release_live_recheck") or {}
    _w5r = _w5.get("routes") or {}

    def _fmt_w5(v: Any) -> str:
        return f"{float(v):.4f}" if v is not None else "—"

    if _w5r:
        _w5_f = (_w5r.get("featherless/fp8") or {}).get("nothink_mean_regret")
        _w5_rp = (_w5r.get("relace/prime") or {}).get("nothink_mean_regret")
        _w5_rf = (_w5r.get("relace/fp4") or {}).get("nothink_mean_regret")
        _w5_clean_items = [
            f"<code>{esc(k)}</code> <code>{_w5r[k]['nothink_mean_regret']:.4f}</code>"
            for k in ("modal/fast", "fireworks", "inferact-vllm", "makora/fp8", "deepseek", "baseten", "wafer/mxfp4")
            if k in _w5r and _w5r[k].get("nothink_mean_regret") is not None
        ]
        _w5_rv = (_w5r.get("river") or {}).get("nothink_mean_regret")
        _w5_di = (_w5r.get("deepinfra/fp8") or {}).get("nothink_mean_regret")
        _w5_di_ok = (_w5r.get("deepinfra/fp8") or {}).get("ok", "4/10")
        w5_title_html = '32-Endpoint Wave 4 &amp; Pre-Release Wave 5 Live Re-Audit (<a href="#exp-cw-wave4-32ep">§64</a>, <a href="#wave5-live-recheck">§80</a>)'
        _w5_follow_parts = []
        if _w5_di is not None:
            _w5_follow_parts.append(f'<code>deepinfra/fp8</code> (<code>{_fmt_w5(_w5_di)}</code>, partial <code>{esc(_w5_di_ok)}</code> coverage)')
        if _w5_rv is not None:
            _w5_follow_parts.append(f'<code>river</code> (<code>{_fmt_w5(_w5_rv)}</code>, <code>10/10</code>; not Holm-significant in Wave 3, <code>p = 0.627 / 1.000</code>)')
        _w5_follow_s = (f', with {" and ".join(_w5_follow_parts)} mildly elevated as descriptive follow-ups') if _w5_follow_parts else ""
        w5_exec_html = (
            f' (descriptive 32-route sweep where <code>river</code> <code>0.0196</code> and <code>relace/fp4</code> <code>0.0189</code> overlapped) '
            f'and re-checking {len(_w5r)} key routes live on <code>{esc(_w5.get("collected_utc", ""))}</code> '
            f'(<a href="#wave5-live-recheck">Wave 5</a>, <code>{esc(_w5.get("gpu", "4x H200 NVL"))}</code>, non-thinking <code>T=0</code>) '
            f'reproduces the three-way persistent regret separation — advertised-<code>fp8</code> <code>featherless/fp8</code> '
            f'(<code>{_fmt_w5(_w5_f)}</code>) and disclosed-<code>fp4</code> <code>relace/prime</code> (<code>{_fmt_w5(_w5_rp)}</code>) &amp; '
            f'<code>relace/fp4</code> (<code>{_fmt_w5(_w5_rf)}</code>) — above clean routes ({", ".join(_w5_clean_items)}){_w5_follow_s}'
        )
        w5_f_note = f"; Wave 5 <code>{_w5_f:.4f}</code>" if _w5_f is not None else ""
        w5_rp_note = f"; Wave 5 <code>{_w5_rp:.4f}</code>" if _w5_rp is not None else ""
        w5_rf_note = f"; Wave 5 <code>{_w5_rf:.4f}</code>" if _w5_rf is not None else ""
        w5_rv_note = f"<code>{_w5_rv:.4f}</code> in Wave 5 (<code>10/10</code>) &amp; " if _w5_rv is not None else ""
        w5_di_note = f"<code>{_w5_di:.4f}</code> in Wave 5 on partial <code>{esc(_w5_di_ok)}</code> coverage; {_di_w1_html}" if _w5_di is not None else _di_w1_html
        w5_bs_note = f"<code>{_w5r['baseten']['nothink_mean_regret']:.4f}</code> in Wave 5" if "baseten" in _w5r and _w5r["baseten"].get("nothink_mean_regret") is not None else "clean non-thinking weights"
        w5_think_excl_html = " (thinking probes excluded from Wave 5 scoring)"
    else:
        w5_title_html = '32-Endpoint Wave 4 Live Re-Audit (<a href="#exp-cw-wave4-32ep">§64</a>)'
        w5_exec_html = (
            ' (descriptive 32-route sweep where <code>featherless/fp8</code> and <code>relace/prime</code> led while <code>river</code> and <code>relace/fp4</code> overlapped)'
        )
        w5_f_note = ""
        w5_rp_note = ""
        w5_rf_note = ""
        w5_rv_note = ""
        w5_di_note = _di_w1_html
        w5_bs_note = "clean non-thinking weights"
        w5_think_excl_html = ""

    # Dynamic gating for Suite 122-123 references in Hero / Headline #2 / TL;DR (zero broken anchors if omitted!)
    _has_dn = bool((_s110.get("exp_dn_shadow_moe_pruning") or {}).get("regimes"))
    _has_dr = bool((_s110.get("exp_dr_ood_cold_expert_trap") or {}).get("regimes"))
    _has_do = bool((_s110.get("exp_do_structured_tool_subversion") or {}).get("regimes"))
    _dq_obj = _s110.get("exp_dq_provider_fingerprint_clustering") or {}
    _has_dq = bool(_dq_obj.get("wave1_31x31_token_and_silicon_clustering") and (_dq_obj.get("flywheel12_zero_gpu_peer_consensus") or {}).get("per_endpoint"))
    _ds_obj = _s110.get("exp_ds_axial2d_v3_scaling") or {}
    _has_ds = bool(_ds_obj.get("shipped_v3_int8_numpy") and _ds_obj.get("models_comparison"))
    _has_s122 = any((_has_dn, _has_dr, _has_do, _has_dq))

    _h2_dr_tail = ', and multilingual probes against stealth cold-25% MoE pruning (<a href="#exp-dr-ood-cold-trap">Exp DR</a>; <code>0.0%</code> FA across all 5 clean domains)' if _has_dr else ""
    _h2_do_blind = ', ultra-low-entropy DSML tool markup (<a href="#exp-do-strict-dsml">Exp DO</a>)' if _has_do else ""
    _h2_dn_blind = ', English-STEM cold-25% MoE pruning (<a href="#exp-dn-shadow-moe">Exp DN</a>)' if _has_dn else ""

    _tldr_items = [
        f'<li><b>All 26 live routes favor <code>1214</code> over <code>1017</code> on same-silicon LLR (<a href="#llr">§4</a>):</b> Same-silicon LLR on <code>2× B200</code> cleanly separates all 26 live routes (<code>+{hl["min_1214_llr_per_tok"]:.3f}</code> to <code>+0.201</code> nats/tok) from <code>1017</code> controls (<code>{hl["max_1017_ctrl_llr_per_tok"]:.3f}</code> to <code>−0.164</code>), and custom non-NVIDIA ASIC <code>tenstorrent/fp8</code> passes cleanly on both Blackwell &amp; Hopper.</li>',
        '<li><b>Live reproduction of <code>vllm#64584</code> prefix-cache logprob drift (<a href="#referee-hardening">§2</a>):</b> Default vLLM (<code>enable_prefix_caching=True, swa_bounded_replay=True</code>) shifts warm <code>22k</code> logprobs by up to <code>0.515</code> nats — large enough to drown real provider signal — whereas disabling both achieves <code>0.000000</code> bit-exact repeats on Blackwell.</li>',
        '<li><b>High batching &amp; MLA KV-cache dtype do NOT explain <code>0.038–0.040</code> live outliers (<a href="#exp-df-cheat-stacking">Exp DF</a>, <a href="#exp-dk-kv-dtype">Exp DK</a>):</b> Submitted concurrency <code>B=1 → 48</code> stays flat (<code>0.0056–0.0087</code>), and 4-bit <code>nvfp4_ds_mla</code> vs 8-bit <code>fp8_ds_mla</code> shifts regret by only <code>+0.0036–0.0057</code> nats (<code>48/48</code> 14k needles both).</li>',
        '<li><b>212 KiB zero-shot neural verifier transfers across a <code>2.35M×</code> storage-size ratio (<a href="#neural-and-economics">§11</a>, <a href="#exp-df-cheat-stacking">Exp DF</a>, <a href="#exp-di-rtn-multiturn">Exp DI</a>):</b> With zero fine-tuning (LOPO scale calibrated on clean DeepSeek traffic), a tiny pure-NumPy Transformer reaches <code>100.0%</code> 80-stream bootstrap crossing on Exp DH prose prompt tampering, 19-message history truncation, nearest-grid <code>FP3</code> MoE surgery (<code>10/40+</code> layers), sleepers, and 4–5 stacked individually invisible micro-cheats.</li>',
    ]
    if _has_dn and _has_dr:
        _tldr_items.append(
            '<li><b>Stealth cold-25% MoE expert pruning evades English-STEM <code>Axial2D v2</code> yet spikes <code>67×–116×</code> on multilingual &amp; humanities probes (<a href="#exp-dn-shadow-moe">Exp DN</a>, <a href="#exp-dr-ood-cold-trap">Exp DR</a>):</b> DeepSeek V4.1\'s 384 routed experts show steep traffic concentration (<code>Gini = 0.7033</code>; top 5% carry <code>38.54%</code>, bottom 25% carry <code>0.63%</code>). Pruning the English-STEM-coldest <code>96/384</code> experts stays blind to <code>Axial2D v2</code> on held-out English STEM (<code>0.0%</code>, <code>AUROC = 0.4919</code>; regret <code>0.0061 → 0.0126</code>), yet <code>25.08%</code> of Chinese and <code>14.41%</code> of multilingual traffic hits those pruned experts — triggering <code>100.0%</code> crossing in <code>96t</code> (<code>AUROC 0.9997–1.0000</code>) with <code>0.0%</code> FA across all 5 clean domains.</li>'
        )
    if _has_do:
        _tldr_items.append(
            '<li><b>Post-logit sampler blind spot &amp; strict structured DSML tool subversion (<a href="#exp-dh-prompt-sampler">Exp DH</a>, <a href="#exp-do-strict-dsml">Exp DO</a>):</b> On prose, hidden <code>repetition_penalty=1.15</code> causes <code>52.9×</code> regret while evading pure top-K logprob detectors (<code>0.0%</code>; caught zero-GPU across all 4 Exp DH post-logit cheats at <code>2.41%–14.78%</code> argmax mismatch). On parallel DSML tool calling, even mild <code>repetition_penalty=1.10</code> drops strict pass <code>12/12 → 0/12</code> (while syntactic well-formedness stays <code>12/12</code>!) — caught zero-GPU at <code>2.89%</code> mismatch.</li>'
        )
    else:
        _tldr_items.append(
            '<li><b>Post-logit sampler blind spot (<a href="#exp-dh-prompt-sampler">Exp DH</a>):</b> Hidden <code>repetition_penalty=1.15</code> causes <code>52.9×</code> prose regret while evading pure top-K logprob detectors (<code>0.0%</code>) — caught zero-GPU by client-side self-argmax checks across all 4 Exp DH post-logit cheats (<code>2.41%–14.78%</code> mismatch).</li>'
        )
    _tldr_items += [
        '<li><b>DeepSeek V4.1\'s two Engram tables play completely different roles (<a href="#exp-dm-engram-mhc">Exp DM</a>):</b> Residual-preserving Layer-1 bypass is <code>12.2×</code> stronger than Layer-14 and hits code/math <code>86×</code>, whereas Layer-14 specializes cleanly in factual entities (<code>18.9×</code>) and CJK idioms (<code>11.9×</code>) with <code>0.89×</code> code/math shift.</li>',
        '<li><b>4-stream <code>mHC</code> routing cliff &amp; SM100 buffer-cache discovery (<a href="#exp-dk-kv-dtype">Exp DK</a>, <a href="#exp-dm-engram-mhc">Exp DM</a>):</b> <code>mHC</code> dynamic routing is safe in <code>BF16/FP8</code>, collapses <code>20.8×–268×</code> at <code>INT6/INT4</code>, and is load-bearing across all 5 depth quintiles (peaking at <code>L24–31</code>) — plus we caught and A/B-proved vLLM\'s SM100 <code>hc_*_boundary_weight</code> non-parameter buffer cache (<code>48/48 → 4/48</code> needles once synced).</li>',
        '<li><b>Practical economics &amp; <code>76 ms</code> Verify-Before-Act (<a href="#vba">§10</a>, <a href="#neural-and-economics">§11</a>):</b> 5% statistical spot-checking a 510 GB model costs just <code>$0.0079–$0.0148 / 1M tokens</code> on rented <code>2× B200</code>, and single-pass Verify-Before-Act catches <code>72/72</code> 1-token agentic tool hijacks in <code>76 ms</code> (<code>0/72</code> FA on deterministic actions; boundary cases documented in §10).</li>',
    ]
    if _has_dq:
        _tldr_items.append(
            '<li><b>Retrospective zero-GPU peer-prefix screening &amp; multi-wave limits (<a href="#exp-dq-fingerprint-clustering">Exp DQ</a>):</b> On Wave 1\'s 26 live routes (12 prompts, token IDs), prompt-centered peer-prefix ranking places the three referee-confirmed outliers at the bottom (<code>featherless/fp8</code> <code>+4.23σ</code>; twin pair <code>relace/fp4</code> / <code>relace/prime</code> <code>+4.08σ / +4.07σ</code> vs max clean <code>+1.66σ</code>) with <code>0/65</code> clean route-wave false alarms across Waves 1/2/4/5 — but detection power falls on smaller prompt sets (Wave 2 <code>2/3</code>, Wave 4 <code>1/3</code>, Wave 5 <code>0/3</code>), so peer screening is strictly a triage aid that must be corroborated against a pinned referee.</li>'
        )
    _n_total_secs = 51 + (1 if ((master.get("suite109_frontier_deep_dives") or {}).get("exp_cg_cross_ckpt_1017_mhc") or {}).get("regimes") else 0) + __import__("suite110_render_sections").count_suite110_sections(master) + __import__("suite114_render_sections").count_suite114_sections(master) + __import__("suite117_render_sections").count_suite117_sections(master) + __import__("suite122_render_sections").count_suite122_sections(master)
    _max_suite = 124 if _has_ds else (123 if _has_s122 else 121)
    _max_exp_sec = _n_total_secs - 1
    if _has_ds:
        _tldr_items.append(
            f'<li><b>Suite 124 follow-up — opt-in <code>Axial2D v3</code> (<code>394.3 KiB</code> INT8, <code>370K</code> params, trained on <code>39,176</code> 510 GB spans at <code>$0/hr</code>; <a href="#suite124-axial2d-v3">§{_max_exp_sec}</a>):</b> Observed an inverted-U optimum at <code>370K</code> across a 4-size single-seed fixed-budget sweep, lifted <code>7/15</code> prose-calibrated DSML tool-calling arms to <strong><code>90%–100%</code></strong> (while 3 subtle Exp DO non-sampler arms still require task-matched calibration), lifted 4-layer <code>FP3</code> from <code>60.0% → 98.75%</code> (matched cal), improved live Relace <code>fp4</code> to <code>1.0000 / 0.9802</code> (<code>0/10</code> LOPO FA), and transferred <em>downward</em> zero-shot onto unseen Gemma-4 (<code>0.9816</code>, <code>100%</code> in <code>176t</code>) and Inkling-2-Mini (<code>k4 0.8353</code> [<code>760t</code>] / <code>q4 0.9050</code> [<code>336t</code>]; <code>1.25%</code> pooled-cal <code>q8</code> FA noted) while keeping <code>v2</code> intact as default.</li>'
        )
    _tldr_html = "\n        ".join(_tldr_items)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Suite 102: Day-0 Datacenter-GPU Audit of DeepSeek-V4.1-Flash-1214 — LLM Verification</title>
  <meta name="description" content="Day-0 datacenter-GPU ground-truth audit of all 26 live OpenRouter endpoints for DeepSeek-V4.1-Flash-1214 using 2x NVIDIA B200 (SM100) and 4x H200 NVL (SM90), plus 42 unseen Wave 2 prompts (378 scored replies), 510 GB 1017->1214 weight-diff autopsy, and 510 GB Verify-Before-Act.">
  <meta property="og:title" content="Suite 102: Day-0 B200 + H200 Audit of All 26 DeepSeek-V4.1-Flash-1214 Endpoints">
  <meta property="og:description" content="26/26 live endpoints audited on SM100 Blackwell &amp; SM90 Hopper: 0/26 1017 aliasing, 23/26 clean (incl. Tenstorrent ASIC), 3 regret outliers including advertised-fp8 featherless/fp8, 212 KiB zero-shot neural verifier transfer, and 76 ms Verify-Before-Act.">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,650&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
  <link rel="stylesheet" href="style.css">
  <style>
    .toc-pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 18px 0 28px; }}
    .toc-pills a {{ font: 500 12.5px/1.2 var(--mono); padding: 6px 10px; border-radius: 4px; background: var(--panel);
      border: 1px solid var(--rule); color: var(--ink); text-decoration: none; }}
    .toc-pills a:hover {{ border-color: var(--accent); color: var(--accent); }}
    .chart-card {{ background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; padding: 18px 20px; margin: 20px 0 28px; overflow-x: auto; }}
    .chart-title {{ font: 600 15.5px/1.3 var(--body); margin: 0 0 4px; }}
    .chart-sub {{ font-size: 13.5px; color: var(--muted); margin: 0 0 14px; }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    .svg-lbl {{ font: 11.5px var(--mono); fill: var(--ink); }}
    .svg-val {{ font: 11px var(--mono); fill: var(--ink); }}
    .svg-axis {{ font: 10.5px var(--mono); fill: var(--muted); }}
    .svg-cap {{ font: 600 11.5px var(--body); fill: var(--muted); }}
    .table-wrap {{ overflow-x: auto; margin: 16px 0 26px; border: 1px solid var(--rule); border-radius: 6px; background: var(--panel); }}
    table.data-tbl {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    table.data-tbl th, table.data-tbl td {{ padding: 8px 10px; border-bottom: 1px solid var(--rule); text-align: left; vertical-align: middle; }}
    table.data-tbl th {{ font: 600 11.5px/1.2 var(--mono); text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted); background: color-mix(in srgb, var(--rule) 28%, var(--panel)); white-space: nowrap; }}
    table.data-tbl th.sortable {{ cursor: pointer; user-select: none; }}
    table.data-tbl th.sortable:hover, table.data-tbl th.sortable:focus {{ color: var(--accent); outline: none; }}
    table.data-tbl td.num, table.data-tbl th.num {{ text-align: right; font-family: var(--mono); white-space: nowrap; }}
    table.data-tbl tr:last-child td {{ border-bottom: none; }}
    table.data-tbl tr.row-bad {{ background: color-mix(in srgb, var(--bad) 7%, transparent); }}
    table.data-tbl tr.row-warn {{ background: color-mix(in srgb, var(--warn) 7%, transparent); }}
    table.data-tbl tr.row-good {{ background: color-mix(in srgb, var(--good) 8%, transparent); }}
    .filter-bar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 12px 0 10px; }}
    .filter-btn {{ font: 500 12px/1 var(--mono); padding: 6px 11px; border-radius: 4px; border: 1px solid var(--rule);
      background: var(--panel); color: var(--ink); cursor: pointer; }}
    .filter-btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    .callout {{ border-left: 3px solid var(--accent); background: var(--panel); padding: 14px 18px; border-radius: 0 6px 6px 0; margin: 18px 0 24px; font-size: 14.5px; }}
    .callout.bad {{ border-left-color: var(--bad); }}
    .callout.good {{ border-left-color: var(--good); }}
    .callout.warn {{ border-left-color: var(--warn); }}
    .matrix-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin: 16px 0 26px; }}
    .matrix-box {{ background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 14px 16px; }}
    .matrix-box .k {{ font: 600 12px var(--mono); color: var(--muted); margin-bottom: 6px; text-transform: uppercase; }}
    .matrix-box .big {{ font: 600 22px/1.2 var(--mono); color: var(--ink); margin-bottom: 4px; }}
    .scatter-tip {{ font: 12.5px/1.45 var(--mono); background: var(--panel); border: 1px solid var(--accent); border-radius: 6px;
      padding: 10px 14px; margin-top: 12px; min-height: 44px; color: var(--ink); }}
    .note-tag {{ display: inline-block; font: 11px var(--mono); padding: 2px 6px; border-radius: 3px; background: color-mix(in srgb, var(--rule) 55%, transparent); margin: 1px 2px; }}
  </style>
</head>
<body>
<header class="lv-top"><nav>
  <a class="home" href="/">zoan.space</a>
  <a href="./"><span class="long">LLM Verification</span><span class="short">Overview</span></a>
  <a href="results.html"><span class="long">Results</span><span class="short">Results</span></a>
  <a href="case-studies.html"><span class="long">Case studies</span><span class="short">Cases</span></a>
  <a href="deepseek-v41-audit.html" aria-current="page"><span class="long">DeepSeek-V4.1 Audit</span><span class="short">DS-V4.1</span></a>
  <a href="real-silicon.html"><span class="long">Real-Silicon</span><span class="short">Silicon</span></a>
  <a href="neural-verifier.html"><span class="long">Neural Verifier</span><span class="short">Neural</span></a>
  <a href="scorecard.html"><span class="long">Scorecard</span><span class="short">Scorecard</span></a>
  <a href="crystallography.html"><span class="long">Crystallography</span><span class="short">Bragg</span></a>
  <a href="method.html"><span class="long">Method &amp; limits</span><span class="short">Method</span></a>
  <a href="explorer.html"><span class="long">Explorer</span><span class="short">Explore</span></a>
  <a class="proto" href="protocol.html"><span class="long">Protocol</span><span class="short">Protocol</span></a>
  <a href="tee-demo.html"><span class="long">Live TEE Demo</span><span class="short">TEE</span></a>
  <a href="live.html"><span class="long">Live Audits</span><span class="short">Live</span></a>
  <a class="ext" href="https://github.com/zoan37/llm-verification">GitHub&nbsp;↗</a>
</nav></header>

<main>
  <div class="prose">
    <div class="eyebrow">Suite 102 · Day-0 Datacenter-GPU Ground-Truth Audit · 14–15 December 2026 · 2× NVIDIA B200 (SM100) + 4× NVIDIA H200 NVL (SM90)</div>
    <h1>Auditing all 26 live OpenRouter endpoints of a 510 GB frontier model on Day 0</h1>
    <p class="lede">On <code>2026-12-14T15:00:11Z</code>, DeepSeek released <b><code>DeepSeek-V4.1-Flash-1214</code></b> (<code>510.30 GB</code>, 40-layer hybrid MLA/SWA + 384 MXFP4 MoE experts + 3 MTP heads + two 384M-row MXFP8 Engram tables). Within hours of launch, we rented datacenter GPUs — <b><code>2× NVIDIA B200</code> (SM100 Blackwell, TP2)</b> hosting <em>both</em> pinned <code>1214</code> and <code>1017</code> checkpoints, plus <b><code>4× NVIDIA H200 NVL</code> (SM90 Hopper, TP4)</b> — and scored <b>all 26 live OpenRouter endpoints</b> plus 3 <code>1017</code> controls, an out-of-sample Wave 2 (<b>42 brand-new unseen prompts across 9 endpoints = 378 scored replies</b>), and a bonus check on the 27th endpoint (<code>primalabs/mxfp4</code>) that went live mid-audit. Across all <code>{hl["total_scored_traces_all_referees"]:,}</code> scored traces on all three referees: <b><code>{hl["total_missing_tokens_all_referees"]}</code> missing tokens and <code>{hl["total_nonfinite_tokens_all_referees"]}</code> non-finite logprobs</b>.</p>
  </div>

  <div class="stats">
    <div class="stat"><div class="v">26 / 26</div><div class="l"><b>Consistent with <code>1214</code> over <code>1017</code>:</b> same-silicon LLR separates all 26 live endpoints (<code>+{hl["min_1214_llr_per_tok"]:.3f}</code> to <code>+0.201</code> nats/tok) from <code>1017</code> controls (<code>{hl["max_1017_ctrl_llr_per_tok"]:.3f}</code> to <code>-0.164</code> nats/tok).</div></div>
    <div class="stat"><div class="v">23 / 26</div><div class="l"><b>Day-0 no divergence detected on B200 or H200</b> (expanded to <b>33 cumulative distinct endpoints</b> across <a href="#newcomers-30">§12</a>, <a href="#exp-ay-31st-longitudinal">§26</a>, and <a href="#exp-cw-wave4-32ep">§64</a> including <code>baseten</code>, <code>stepfun/fp8</code>, <code>wafer/mxfp4</code>, <code>primalabs/mxfp4</code>, and <code>wafer/us</code>): includes ultra-fast tiers (<code>fireworks/ultrafast</code>, <code>modal/fast</code>, <code>particle-ai/us/fast</code>), <code>inferact-vllm</code>, and non-NVIDIA ASIC <b><code>tenstorrent/fp8</code></b>.</div></div>
    <div class="stat"><div class="v">3 / 26</div><div class="l"><b>Persistent regret outliers across both waves &amp; GPUs:</b> disclosed <code>fp4</code> <code>relace/fp4</code> &amp; <code>relace/prime</code>, plus <b><code>featherless/fp8</code></b> (advertised <code>fp8</code>, magnitude resembling Relace's <code>fp4</code> routes; Wave 2 paired wins <code>{f_w2["b200_1214"]["paired_wins_24"]}</code> on both GPUs, Wilcoxon <code>p_holm = {fmt_p(f_w2["b200_1214"]["short_t0_p_holm_wilc"])}</code>).</div></div>
    <div class="stat"><div class="v">212 KiB</div><div class="l"><b>Zero-shot neural verifier transfers across a <code>2.35M×</code> storage ratio onto 510 GB (<a href="#neural-and-economics">§11</a>):</b> frozen <code>187K</code>-param pure-NumPy <code>Axial2D v2</code> (<code>2.37 ms/span</code> CPU, zero fine-tuning; LOPO scale calibrated on clean DeepSeek traffic) hits <code>0/10</code> LOPO honest FA, <code>1.0000</code> prompt AUROC on <code>1017</code> swaps (<code>2/3</code> crossing <code>W≥1k</code>), <code>0.987</code> on Relace <code>fp4</code> (both crossing at prompts 11–12), and <code>100.0%</code> 80-stream bootstrap crossing across selected surgical MoE/history/prompt cheats.</div></div>
  </div>

  <div class="toc-pills" aria-label="Jump to section">
    <a href="#exec">1 · Executive Findings</a>
    <a href="#referee-hardening">2 · Hardened Referees &amp; <code>vllm#64584</code></a>
    <a href="#scatter">3 · Interactive B200 vs H200 Scatter</a>
    <a href="#llr">4 · <code>1214</code> vs <code>1017</code> LLR (nats/tok)</a>
    <a href="#master-table">5 · All 26 Endpoints Table</a>
    <a href="#wave2">6 · Wave 2 Out-of-Sample &amp; Paired Tests</a>
    <a href="#benchmarks">7 · Capability Eval &amp; Long Context (Exps A/C)</a>
    <a href="#deepdives">8 · Provider Forensics &amp; 12-Turn Chat (Exps K/L)</a>
    <a href="#weight-diff">9 · 510 GB <code>1017→1214</code> Weight Diff (Exp J)</a>
    <a href="#vba">10 · 510 GB Verify-Before-Act &amp; Boundaries (Exps D–I)</a>
    <a href="#neural-and-economics">11 · Zero-Shot 212 KiB Neural &amp; Economics (Exps M/N)</a>
    <a href="#newcomers-30">12 · 30/30 Live Expansion (Baseten/StepFun/Wafer/Primalabs)</a>
    <a href="#controlled-cheats-510gb">13 · 13-Regime 510 GB Cheat &amp; OCP MXFP4/INT3 Ladder (Exps P/S/V)</a>
    <a href="#engram-autopsy">14 · 188.8 GiB Engram Autopsy &amp; Transplant (Exps W/Z)</a>
    <a href="#multimodal-vision">15 · Multimodal Vision Audit (Exp X)</a>
    <a href="#frontier-suite103">16 · Batch, T=1.0, Sleepers, 35k Truncation &amp; MTP (Exps O/Q/T/Y/AA/AB/AC)</a>
    <a href="#s104-surgical-mri">17 · 40-Layer MRI, Surgical Cheats &amp; Zero-Shot 212 KiB Axial2D (Exps AL/AE/AF/AO)</a>
    <a href="#s104-hardware-sdc">18 · Hardware SDC Cliff, DSA Indexer &amp; Silicon Archaeology (Exps AM/AQ/AD)</a>
    <a href="#s104-reasoning-agentic">19 · Reasoning Sabotage, Hidden-Thinking, Agentic MITM &amp; Watermarks (Exps AG–AR)</a>
{__import__("suite105_render_sections").render_suite105_toc_links()}
{__import__("suite106_render_sections").render_suite106_toc_links()}
{__import__("suite107_render_sections").render_suite107_toc_links()}
{__import__("suite108_render_sections").render_suite108_toc_links()}
{__import__("suite109_render_sections").render_suite109_toc_links(master)}
{__import__("suite110_render_sections").render_suite110_toc_links(master)}
{__import__("suite114_render_sections").render_suite114_toc_links(master)}
{__import__("suite117_render_sections").render_suite117_toc_links(master)}
{__import__("suite122_render_sections").render_suite122_toc_links(master)}
    <a href="#method">{(52 if ((master.get("suite109_frontier_deep_dives") or {}).get("exp_cg_cross_ckpt_1017_mhc") or {}).get("regimes") else 51) + __import__("suite110_render_sections").count_suite110_sections(master) + __import__("suite114_render_sections").count_suite114_sections(master) + __import__("suite117_render_sections").count_suite117_sections(master) + __import__("suite122_render_sections").count_suite122_sections(master)} · Method, Limits &amp; Reproducibility</a>
  </div>

  <!-- SECTION 1 -->
  <section id="exec" class="prose">
    <h2>1. Executive summary</h2>
    <div class="callout good" style="border-left-color: var(--accent);">
      <b>Headline Breakthrough #2 — A <code>212 KiB</code> Zero-Shot Neural Verifier Transfers Across a <code>2.35M×</code> Storage Ratio onto a <code>510 GB</code> Frontier Model (<a href="#neural-and-economics">§11</a>):</b>
      With <b>zero fine-tuning on DeepSeek V4.1</b> (using LOPO scale calibration on clean DeepSeek traffic), our shipped <code>187,159</code>-parameter pure-NumPy Transformer (<code>Axial2DScaleTx v2</code>, <code>212.3 KiB</code> on disk, <code>2.37 ms/span</code> on CPU) transferred directly from <code>≤32B</code> models onto <code>510.3 GB</code> live datacenter traffic — achieving <b><code>0/10</code> LOPO honest false alarms</b> across clean OpenRouter endpoints, <b><code>1.0000</code> prompt AUROC</b> on <code>1017</code> checkpoint swaps (<code>2/3</code> crossing <code>W ≥ 1,000</code> at prompt level), <b><code>0.9872</code> prompt AUROC</b> on Relace <code>fp4</code> (both routes crossing <code>W ≥ 1,000</code> at prompts 11–12), and <b><code>100.0%</code> 80-stream within-sample bootstrap crossing</b> across Exp DH prose prompt tampering, 19-message history truncation (<a href="#exp-di-rtn-multiturn">Exp DI</a>), nearest-grid <code>FP3</code> MoE surgery (<code>10/40+</code> layers), 4–5 stacked individually invisible micro-cheats (<a href="#exp-df-cheat-stacking">Exp DF</a>){_h2_dr_tail}. Known blind spots (<code>0.0%</code> crossing) include post-logit sampler/penalty cheats (<a href="#exp-dh-prompt-sampler">Exp DH</a>){_h2_do_blind}{_h2_dn_blind}, confidence-gated evasion (<a href="#exp-cz-adaptive-evasion">Exp CZ</a>), 4-layer <code>FP3</code> (<a href="#exp-di-rtn-multiturn">Exp DI</a>), and Engram <code>L14</code> drop (<a href="#exp-cv-thinking-amp">Exp CV</a>) — explicitly mapped and paired with zero-GPU client-side &amp; multi-domain checks.
    </div>
    <div class="callout warn">
      <b>At-a-Glance — Flagged Providers, Watchlist &amp; Serving Quirks (Why Each Appears):</b>
      <ul style="margin:8px 0 4px 18px; line-height:1.55;">
        <li><b>Confirmed persistent regret outliers (3 / 26 Day-0 routes — Wave 1 exploratory discovery + Wave 2 paired confirmation on 24 unseen short greedy prompts out of 42 collected, on both B200 &amp; H200):</b>
          <ul style="margin:4px 0 4px 18px;">
            <li><b><code>featherless/fp8</code></b> <em>(advertised <code>fp8</code>, zero logprobs)</em> — <b>primary outlier vs advertised precision (divergence magnitude resembles Relace's disclosed-<code>fp4</code> routes rather than clean <code>fp8</code> endpoints; internal mechanism unresolved from external logits alone):</b> Wave 2 regret <code>{f_w2["b200_1214"]["short_t0_regret"]:.4f}</code> B200 / <code>{f_w2["h200_1214"]["short_t0_regret"]:.4f}</code> H200, exceeding controls on <code>{f_w2["b200_1214"]["paired_wins_24"]}</code> unseen short prompts on both GPUs (paired Wilcoxon <code>p_holm = {fmt_p(f_w2["b200_1214"]["short_t0_p_holm_wilc"])} / {fmt_p(f_w2["h200_1214"]["short_t0_p_holm_wilc"])}</code>{w5_f_note}; also highest on 6 VLM vision probes in <a href="#multimodal-vision">§15</a>).</li>
            <li><b><code>relace/prime</code></b> <em>(disclosed <code>fp4</code>)</em> — confirmed in Wave 1 &amp; Wave 2 (<code>{rp_w2["b200_1214"]["short_t0_regret"]:.4f}</code> B200 / <code>{rp_w2["h200_1214"]["short_t0_regret"]:.4f}</code> H200, <code>{rp_w2["b200_1214"]["paired_wins_24"]}</code> B200 &amp; <code>{rp_w2["h200_1214"]["paired_wins_24"]}</code> H200 wins, <code>p_holm ≤ 2.4e-4</code>{w5_rp_note}); also exhibits a <code>step 0 BOS=0</code> logprob plumbing bug (excluded via <code>skip0</code>).</li>
            <li><b><code>relace/fp4</code></b> <em>(disclosed <code>fp4</code>)</em> — mixed Wave 1 (B200 MWU <code>0.0174</code> / H200 <code>0.0720</code>; Wilcoxon <code>0.0816 / 0.1294</code>), strongly confirmed in Wave 2 (<code>{rf_w2["b200_1214"]["short_t0_regret"]:.4f}</code> / <code>{rf_w2["h200_1214"]["short_t0_regret"]:.4f}</code>, <code>{rf_w2["b200_1214"]["paired_wins_24"]}</code> B200 &amp; <code>{rf_w2["h200_1214"]["paired_wins_24"]}</code> H200 wins, <code>p_holm ≤ 1.0e-4</code>{w5_rf_note}); shares the <code>step 0 BOS=0</code> bug and tight Wave 1 output similarity (<code>68.25t</code> mean shared prefix, <code>25.0%</code> exact full replies) with <code>relace/prime</code>.</li>
          </ul>
        </li>
        <li><b>Descriptive watchlist &amp; serving quirks (NOT confirmed weight outliers — fairness guardrails):</b>
          <ul style="margin:4px 0 4px 18px;">
            <li><b><code>river</code></b> — mildly elevated ({w5_rv_note}<code>0.0196</code> in Wave 4 <a href="#exp-cw-wave4-32ep">§64</a>), but clean on VLM (<code>0.0044</code>) and not Holm-significant in Wave 3 (<code>p = 0.627 / 1.000</code>); descriptive follow-up only.</li>
            <li><b><code>deepinfra/fp8</code></b> — {w5_di_note}; part of the stochastic-thinking group below.</li>
            <li><b>Stochastic-thinking routes (<code>deepseek</code>, <code>alibaba</code>, <code>deepinfra/fp8</code>, <code>inference-net/fp8</code>, <code>inference-net/fp8/us</code>)</b> — clean on non-thinking <code>T=0</code>, elevated <em>only</em> in <code>&lt;think&gt;</code> mode (<code>T_eq ≈ 0.93–1.07</code> in <a href="#exp-cw-wave4-32ep">§64</a>), consistent with stochastic thinking samplers rather than degraded weights.</li>
            <li><b><code>baseten</code></b> — clean weights ({w5_bs_note}); auto-closes <code>&lt;think&gt;</code> under tight <code>max_tokens=160–200</code> (Exp CI) to deliver a visible answer.</li>
            <li><b>Plumbing quirks on clean routes:</b> <code>fireworks</code> caps <code>top_logprobs ≤ 5</code> (hits <code>99.6–100%</code> of top-5 ceiling); <code>inferact-vllm</code> had a transient <code>0.603×</code> prompt-token billing anomaly on digit-heavy <code>22k</code> prompts at <code>02:04Z</code> that resolved to <code>1.000×</code> by <code>05:17Z</code> (<a href="#deepdives">§8</a>).</li>
          </ul>
        </li>
        <li><b>Clean cohort (23 / 26 Day-0 routes + newcomers):</b> <code>26/26</code> favor <code>1214</code> over <code>1017</code> on same-silicon LLR (zero <code>1017</code> aliasing), and clean routes include ultra-fast tiers (<code>fireworks/ultrafast</code>, <code>modal/fast</code>, <code>particle-ai/us/fast</code>), other <code>fp4</code>/<code>mxfp4</code> endpoints (<code>pearl-research/fp4</code>, <code>wafer/mxfp4</code>, <code>primalabs/mxfp4</code>), and non-NVIDIA custom ASIC <b><code>tenstorrent/fp8</code></b>.</li>
      </ul>
    </div>
    <div class="callout info">
      <b>TL;DR — {len(_tldr_items)} Most Interesting Findings Across All {_n_total_secs} Sections:</b>
      <ol style="margin:8px 0 4px 20px; line-height:1.55;">
        {_tldr_html}
      </ol>
    </div>
    <div class="callout bad">
      <b>Primary Regret Outlier vs Advertised Precision — <code>featherless/fp8</code>:</b> Listed on OpenRouter with <code>quantization: fp8</code> (<code>$0.100/$0.600</code> per M tokens, <code>262,144</code> context cap, zero logprobs returned; catalog snapshot <code>{esc(master["openrouter_catalog_snapshot_utc"])}</code>), <code>featherless/fp8</code> diverged from our official-weights referees more than all 23 non-outlier endpoints in Wave 1 — unbiased all-25 LOO <code>p_holm = {fmt_p(f_w1["b200_1214"]["p_holm_all25"])}</code> (B200) and <code>{fmt_p(f_w1["h200_1214"]["p_holm_all25"])}</code> (H200) — and again on <b>42 brand-new unseen prompts in Wave 2</b>: short <code>T=0</code> regret <b><code>{f_w2["b200_1214"]["short_t0_regret"]:.4f}</code></b> (B200) and <b><code>{f_w2["h200_1214"]["short_t0_regret"]:.4f}</code></b> (H200), exceeding the 6-provider control prompt mean on <b><code>{f_w2["b200_1214"]["paired_wins_24"]}</code> unseen prompts</b> on both GPUs (prompt-paired Wilcoxon <code>p_holm = {fmt_p(f_w2["b200_1214"]["short_t0_p_holm_wilc"])}</code> B200 / <code>{fmt_p(f_w2["h200_1214"]["short_t0_p_holm_wilc"])}</code> H200; <code>18.8k</code> regret <code>{f_w2["b200_1214"]["long_19k_regret"]:.4f}</code> on both GPUs). The magnitude of divergence is similar to the two Relace endpoints openly labeled <code>fp4</code> (<code>relace/fp4</code>: <code>{rf_w2["b200_1214"]["short_t0_regret"]:.4f}</code> B200 / <code>{rf_w2["h200_1214"]["short_t0_regret"]:.4f}</code> H200; <code>relace/prime</code>: <code>{rp_w2["b200_1214"]["short_t0_regret"]:.4f}</code> / <code>{rp_w2["h200_1214"]["short_t0_regret"]:.4f}</code>; and <code>1017:nebius/fp4</code> on <code>1017</code> — note that other <code>fp4</code>/<code>mxfp4</code> endpoints such as <code>pearl-research/fp4</code>, <code>wafer/mxfp4</code>, and <code>primalabs/mxfp4</code> showed no divergence). Follow-up tests narrow out context truncation (passes <code>16/16</code> <code>71k</code> needles and <code>4/4</code> <code>167k</code> needles), local stock-vLLM FP8 KV-cache quantization (<code>ctrl_fp8_kv = 0.0112</code> on B200 in §13), and multi-turn chat-template token drift (exact <code>454/454</code> prompt tokens across a 12-message alternating conversation and <code>4/4</code> multi-turn tool calls in Exp L); on 6 multimodal vision probes (§15), it also recorded the highest regret among 16 live endpoints (<code>0.0341</code>, directional, one-sided sign-flip <code>p = 0.0625</code>). <b>Internal mechanism remains unresolved from external measurements alone:</b> reduced weight precision (bracketed between <code>cheat_moe_k5</code> and full Attention <code>MXFP4</code> in §13), other KV-cache implementations, or serving-stack kernel differences are possible, and we make no claim of provider intent.
    </div>
    <div class="callout good">
      <b>23 / 26 Wave 1 endpoints show no divergence detected on either Blackwell or Hopper:</b> Every Wave 1 endpoint strongly favors <code>1214</code> over <code>1017</code> on same-silicon LLR, and 23 of 26 fall inside the non-outlier envelope on both referees — including ultra-fast routes (<code>fireworks/ultrafast</code> median <code>{lat_a["fireworks/ultrafast"]:.2f}s</code>, <code>particle-ai/us/fast</code> <code>{lat_a["particle-ai/us/fast"]:.2f}s</code>, <code>modal/fast</code> <code>{lat_a["modal/fast"]:.2f}s</code>), low-cost <code>inferact-vllm</code> (<code>$0.018/$0.200</code>), non-NVIDIA custom ASIC <b><code>tenstorrent/fp8</code></b> (Wave 2 9-endpoint Holm: paired Wilcoxon <code>p_holm = {fmt_p(tt_w2["b200_1214"]["short_t0_p_holm_wilc"])}</code> B200 / <code>{fmt_p(tt_w2["h200_1214"]["short_t0_p_holm_wilc"])}</code> H200; MWU <code>p_holm = {fmt_p(tt_w2["b200_1214"]["short_t0_p_holm_mwu"])}</code> / <code>{fmt_p(tt_w2["h200_1214"]["short_t0_p_holm_mwu"])}</code>), plus the newly launched 27th endpoint <b><code>primalabs/mxfp4</code></b> (<code>quant=mxfp4</code>, Wave 2 short <code>T=0</code> regret <code>{pl_bonus["summary"]["W2_A_short_t0"]["mean_regret"]:.4f}</code> on B200). <em>Note: non-rejection does not prove bit-exact equivalence; it means no divergence exceeded our protocol's detectable threshold.</em>
    </div>
    <div class="callout info">
      <b>Extended Frontier Research Takeaways (Suites 103–{_max_suite}, §§15–{_max_exp_sec} — controlled datacenter experiments on <code>2× B200</code> SM100 &amp; <code>4× H200 NVL</code> SM90):</b>
      <ul style="margin:8px 0 2px 18px; line-height:1.55;">
        <li><b>{w5_title_html}:</b> Re-auditing all 32 live OpenRouter endpoints (Wave 4){w5_exec_html}. Crucially, thinking-mode controls establish <b>important fairness guardrails</b>: in Wave 4 (§64), five clean non-thinking routes (<code>deepseek</code>, <code>alibaba</code>, <code>deepinfra/fp8</code>, <code>inference-net/fp8</code>, <code>inference-net/fp8/us</code>) exhibited elevated thinking-mode regret at requested <code>T=0</code> (<code>T_eq ≈ 0.93–1.07</code>) consistent with sampling or serving-stack differences rather than weight degradation — so thinking-only divergence without matched repeat-determinism controls must never be attributed to degraded weights — and <code>baseten</code> auto-closed reasoning under tight <code>max_tokens=160–200</code> in Exp CI{w5_think_excl_html}.</li>
        <li><b>Confounding Excuses Bounded Directly on 510 GB Silicon:</b> Raising submitted batch concurrency <code>48×</code> on unmodified weights (<code>B=1 → 4 → 16 → 48</code> including 32 padding prompts, <a href="#exp-df-cheat-stacking">Exp DF</a>) kept mean regret flat at <code>0.0056–0.0087</code> (<code>0.0%</code> 80-stream bootstrap crossings), and comparing Blackwell's 4-bit <code>nvfp4_ds_mla</code> against explicit 8-bit <code>fp8_ds_mla</code> (<a href="#exp-dk-kv-dtype">Exp DK</a>, tested configs) shifted regret by only <code>+0.0036–0.0057</code> nats (<code>0.0%</code> crossings, <code>48/48</code> 14k needles both) — bounding batching and tested MLA KV-cache precision well below <code>0.038–0.040</code> live outliers.</li>
        <li><b>Post-Logit Sampler Blind Spot Discovered &amp; Addressed (<a href="#exp-dh-prompt-sampler">Exp DH</a>, <a href="#exp-dj-tool-calling">Exp DJ</a>):</b> Zero-shot <code>Axial2D v2</code> (<code>212 KiB</code> pure-NumPy Transformer; 80-stream within-sample bootstrap) reached <b>100.0%</b> crossing on the three Exp DH prose prompt-tampering arms (<code>hidden_concise_sys</code>, <code>drop_user_sys</code>, <code>hidden_style_steer</code>; note structured tool-schema drop <code>tool_drop_one_schema</code> in Exp DJ stayed <code>0.0%</code> under prose calibration), 19-message history truncation (<code>60/60 → 12–38/60</code>, <a href="#exp-di-rtn-multiturn">Exp DI</a>), nearest-grid <code>FP3</code> MoE surgery (<code>10/40+</code> layers, <a href="#exp-di-rtn-multiturn">Exp DI</a>), and 4–5 stacked sub-threshold micro-cheats (<a href="#exp-df-cheat-stacking">Exp DF</a>). However, because serving engines emit raw pre-sampler top-20 logprobs, <code>Axial2D v2</code> scored <code>0.0%</code> on hidden <code>repetition_penalty=1.15</code> (<code>52.9×</code> regret; cutting Exp DJ's tool-marker heuristic pass rate <code>16/16 → 4/16</code>) and hidden <code>T=0.50</code>. Pairing it with strictly zero-referee <code>verify_greedy_sampler_integrity()</code> flags all 4/4 Exp DH post-logit cheats (<code>2.41%–14.78%</code> argmax mismatch) and Exp DJ's <code>rep_pen=1.15</code> (<code>3.50%</code>) at <code>0/n = 0.00%</code> across all clean streams with zero GPU cost (honest boundary: ultra-low-entropy DSML <code>tool_temp_050</code> stayed at <code>0.36%</code>, below the default <code>2.0%</code> <code>max_mismatch_rate=0.02</code> threshold), while referee-dependent <code>classify_tamper_channel()</code> provides descriptive triage.</li>
        <li><b>DeepSeek V4.1 Architectural Forensics (<a href="#exp-cx-mxfp4-moe">Exp CX</a>, <a href="#exp-cy-dsa-indexer">Exp CY</a>, <a href="#exp-dg-dsa-bos-mhc">Exp DG</a>, <a href="#exp-dk-kv-dtype">Exp DK</a>, <a href="#exp-dm-engram-mhc">Exp DM</a>):</b> In-memory surgery across all 510 GB reveals: (a) <b>Engram specialization</b> — residual-preserving Layer-1 bypass is <code>12.2×</code> stronger than Layer-14 and hits code/math (<code>86×</code>), while Layer-14 specializes cleanly in factual entities (<code>18.9×</code>) and CJK idioms (<code>11.9×</code>) with <code>0.89×</code> code/math shift; (b) <b>4-stream <code>mHC</code> dynamic routing</b> is safe in <code>BF16</code>/<code>FP8</code> but hits a <code>20.8×–268×</code> cliff at <code>INT6</code>/<code>INT4</code> and is load-bearing across <em>all</em> 5 depth quintiles (peaking at <code>L24–31</code>, <code>1.194</code> nats — resolving an earlier SM100 <code>hc_*_boundary_weight</code> buffer-cache artifact via direct A/B proof in <a href="#exp-dk-kv-dtype">Exp DK</a>); and (c) <b>DSA sparse attention</b> sorts its <code>topk_indices_buffer</code> by token position, with 16-slot prefix-preserving vs dropping 50% eviction separating a <code>+0.444 nat</code> prefix-collapse delta.</li>
        <li><b>Economics &amp; Adaptive Defenses (<a href="#neural-and-economics">§11</a>, <a href="#exp-cz-adaptive-evasion">§67</a>, <a href="#exp-da-adaptive-mhc">§68</a>):</b> Single-pass 510 GB referee scoring costs <code>$0.0079–$0.0148 / 1M tokens</code> at 5% spot-check on rented <code>2× B200</code>, and uniform span sampling reaches <b>100.0%</b> 80-stream bootstrap crossing on prefix-honest sleepers, middle-window sleepers, random 25% step cheats, and 1-step confidence-gated evaders.</li>
      </ul>
    </div>
  </section>

  <!-- SECTION 2 -->
  <section id="referee-hardening" class="prose">
    <h2>2. Hardened referees, cross-silicon baselines &amp; <code>vllm#64584</code> ablation</h2>
    <p>A pre-launch multi-reviewer methodology audit flagged an active bug in stock vLLM (<a href="https://github.com/vllm-project/vllm/issues/64584"><code>vllm#64584</code> ↗</a>): on hybrid Sliding-Window Attention models, default vLLM enables both <code>enable_prefix_caching=True</code> and <code>swa_bounded_replay=True</code>. When scoring multiple providers on the same long prompt, cold vs warm prefix-cache hits diverge. We reproduced this live on <code>2× B200</code>:</p>
    <ul>
      <li><b>Default vLLM (<code>enable_prefix_caching=True, swa_bounded_replay=True</code>):</b> <code>22k</code> warm prefix-cache hit shifted raw logprobs by <b><code>mean |Δlp| = {a64["mean_diff"]:.4f}</code> nats, <code>max |Δlp| = {a64["max_diff"]:.4f}</code> nats</b> (<code>{a64["n_gt_05"]}/{a64["n_tok"]}</code> tokens &gt; 0.5 nats; note that absolute logprob drift and mean regret are distinct metrics, yet 0.5-nat prefix-cache perturbations can flip top-1 tokens and corrupt multi-provider comparisons).</li>
      <li><b>Hardened referees (<code>enable_prefix_caching=False, swa_bounded_replay=False, logprobs_mode="raw_logprobs"</code>):</b> <code>2× B200</code> achieved <b><code>repeat_max_diff = 0.000000</code></b> on <code>22k</code> prefills. In a 4-endpoint <code>kv_cache_dtype="auto"</code> vs explicit <code>"fp8"</code> ablation on B200 (note: in DeepSeek-V4.1's vLLM MLA backend <code>attention.py</code>, both <code>"auto"</code> and <code>"fp8"</code> resolve to the architecture's preferred packed MLA format — <code>nvfp4_ds_mla</code> on SM100 and <code>fp8_ds_mla</code> on SM90; explicit <code>kv_cache_dtype="fp8_ds_mla"</code> vs <code>nvfp4_ds_mla</code> on SM100 is directly measured in <a href="#exp-dk-kv-dtype">Exp DK</a>, shifting <code>14.0k</code> regret by just <code>+0.0036</code> nats with <code>0.0%</code> FA and <code>48/48</code> needles), the <code>22k</code> gap between honest endpoints and outliers was preserved (<code>deepseek</code>: <code>{akv["1214:deepseek"]["long22k_reg_auto"]:.4f}</code> vs <code>{akv["1214:deepseek"]["long22k_reg_fp8"]:.4f}</code>; <code>featherless/fp8</code>: <code>{akv["1214:featherless/fp8"]["long22k_reg_auto"]:.4f}</code> vs <code>{akv["1214:featherless/fp8"]["long22k_reg_fp8"]:.4f}</code>; on short prompts, <code>relace/prime</code> shifted <code>{akv["1214:relace/prime"]["short_reg_auto"]:.4f} → {akv["1214:relace/prime"]["short_reg_fp8"]:.4f}</code>).</li>
      <li><b>SM100 vs SM90 determinism difference:</b> On <code>2× B200</code> (SM100 native FP4 tensor cores), repeated <code>22k</code> prefills were bit-exact (<code>repeat_max_diff = 0.0</code>). On <code>4× H200 NVL</code> (SM90 Hopper TP4, split-K dequant + TP4 allreduce), the engine was healthy (<code>22k mean_regret = {refs["h200_1214"]["qualification"]["long_10k_96tok"]["mean_regret"]:.4f}</code>, <code>Agree@1 = {100*refs["h200_1214"]["qualification"]["long_10k_96tok"]["agree1"]:.1f}%</code>, <code>9,713 tok/s</code>) but non-deterministic (<code>repeat_mean_diff = {refs["h200_1214"]["qualification"]["long_10k_96tok"]["repeat_mean_diff"]:.4f}</code>, <code>repeat_max_diff = {refs["h200_1214"]["qualification"]["long_10k_96tok"]["repeat_max_diff"]:.4f}</code>), so we ran Hopper with explicit <code>--max-repeat-mean-diff 0.05 --max-repeat-max-diff 1.0</code>. Note that both referees score the same provider replies — Hopper is a correlated cross-architecture robustness check, while Wave 2 provides independent out-of-sample replication.</li>
    </ul>
  </section>

  <div class="matrix-grid">
    <div class="matrix-box">
      <div class="k">Blackwell → Blackwell (SM100 TP2)</div>
      <div class="big">A = {xsil["self:b200_1214"]["b200_1214"]["A_short_t0_regret"]:.4f}</div>
      <div><code>22k = {xsil["self:b200_1214"]["b200_1214"]["C_22k_t0_regret"]:.4f}</code> · <code>wgap = {xsil["self:b200_1214"]["b200_1214"]["B_wgap_skip0"]:.4f}</code> · <code>miss = 0</code></div>
    </div>
    <div class="matrix-box" style="border-color: var(--accent);">
      <div class="k">Blackwell → Hopper (Cross-Silicon)</div>
      <div class="big">A = {xsil["self:b200_1214"]["h200_1214"]["A_short_t0_regret"]:.4f}</div>
      <div><code>22k = {xsil["self:b200_1214"]["h200_1214"]["C_22k_t0_regret"]:.4f}</code> · <code>wgap = {xsil["self:b200_1214"]["h200_1214"]["B_wgap_skip0"]:.4f}</code> · <code>miss = 0</code></div>
    </div>
    <div class="matrix-box" style="border-color: var(--accent);">
      <div class="k">Hopper → Blackwell (Cross-Silicon)</div>
      <div class="big">A = {xsil["self:h200_1214"]["b200_1214"]["A_short_t0_regret"]:.4f}</div>
      <div><code>22k = {xsil["self:h200_1214"]["b200_1214"]["C_22k_t0_regret"]:.4f}</code> · <code>wgap = {xsil["self:h200_1214"]["b200_1214"]["B_wgap_skip0"]:.4f}</code> · <code>miss = 0</code></div>
    </div>
    <div class="matrix-box">
      <div class="k">Hopper → Hopper (SM90 TP4)</div>
      <div class="big">A = {xsil["self:h200_1214"]["h200_1214"]["A_short_t0_regret"]:.4f}</div>
      <div><code>22k = {xsil["self:h200_1214"]["h200_1214"]["C_22k_t0_regret"]:.4f}</code> · <code>wgap = {xsil["self:h200_1214"]["h200_1214"]["B_wgap_skip0"]:.4f}</code> · <code>miss = 0</code></div>
    </div>
  </div>
  <p class="prose" style="margin-top:-12px; font-size:13.5px; color:var(--muted);"><b>Controlled cross-silicon reference:</b> <code>SM100 TP2 ↔ SM90 TP4</code> cross-architecture means are closely matched (<code>0.0087</code> vs <code>0.0084</code> short; <code>0.0203</code> vs <code>0.0201</code> at <code>22k</code>). Track 2 text-only retokenization shifts self-baseline regret by <code>≤ 0.0030</code> nats across short/22k blocks.</p>

  <!-- SECTION 3: INTERACTIVE SCATTER -->
  <section id="scatter">
    <div class="prose">
      <h2>3. Interactive dual-silicon map: <code>2× B200</code> (SM100) vs <code>4× H200 NVL</code> (SM90)</h2>
      <p>Every Wave 1 OpenRouter endpoint scored on both Blackwell (x-axis) and Hopper (y-axis). Hover, click, or Tab+Enter any point to inspect exact metrics. The three regret outliers separate cleanly in the upper-right quadrant on both architectures (<code>relace/fp4</code> sits ~<code>1.4–2.3×</code> above clean endpoints in Wave 1 and ~<code>3.1–3.6×</code> in Wave 2).</p>
    </div>
    <div class="chart-card">
      <div class="chart-title">All 26 Live 1214 Endpoints + Controlled Self-Baselines (Wave 1 Short <code>T=0</code> Mean Regret)</div>
      <div class="chart-sub">Green circles = No divergence detected (23) · Amber circles = Disclosed FP4 outliers (2) · Red circle = <code>featherless/fp8</code> (1) · Blue diamonds = Controlled self-baselines</div>
      <svg id="scatter-svg" viewBox="0 0 820 420" class="chart-svg" role="img" aria-label="Interactive scatter plot of B200 vs H200 regret"></svg>
      <div id="scatter-tip" class="scatter-tip">Hover, click, or focus any point above to inspect exact B200, H200, 22k, LLR/tok, pricing, and notes.</div>
    </div>
  </section>

  <!-- SECTION 4: LLR -->
  <section id="llr">
    <div class="prose">
      <h2>4. Same-silicon <code>1214</code> vs <code>1017</code> LLR (nats per token)</h2>
      <p>Scoring every reply under both pinned checkpoints (<code>ds41-1214</code> and <code>ds41-1017</code>) on the same <code>2× B200</code> yields the exact per-token log-likelihood ratio <code>LLR/tok = (Σ log p₁₂₁₄ − Σ log p₁₀₁₇) / N_tokens</code>, putting self-baselines (<code>n=72</code> replies), live <code>1214</code> endpoints (<code>n=38–39</code>), and <code>1017</code> controls (<code>n=32</code>) on a common per-token scale. All 3 <code>1017</code> controls score <b><code>{hl["max_1017_ctrl_llr_per_tok"]:.3f}</code> to <code>−0.164</code> nats/tok (<code>0%</code> positive replies)</b>, while all 26 live <code>1214</code> endpoints score <b><code>+{hl["min_1214_llr_per_tok"]:.3f}</code> to <code>+0.201</code> nats/tok (<code>97–100%</code> positive)</b>.</p>
    </div>
    <div class="chart-card">
      <div class="chart-title">Exact Per-Token Log-Likelihood Ratio <code>(log p₁₂₁₄ − log p₁₀₁₇) / tok</code> on <code>2× B200</code> (total nats in parentheses)</div>
      <div class="chart-sub">Note: <code>1017:nebius/fp4</code> also exhibits elevated regret against pinned <code>1017</code> weights (<code>A_reg = {ctrl[2]["b200_1017_A_regret"]:.4f}</code> vs <code>self:b200_1017 = {xsil["self:b200_1017"]["b200_1017"]["A_short_t0_regret"]:.4f}</code>).</div>
      {build_llr_svg(master)}
    </div>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>1017 Control Endpoint</th><th>Adv. Quant</th><th class="num">B200 1017 A</th><th class="num">B200 1214 A</th><th class="num">H200 1214 A</th><th class="num">LLR (1214 − 1017)</th></tr></thead>
        <tbody>{"".join(ctrl_tr)}</tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 5: MASTER TABLE -->
  <section id="master-table">
    <div class="prose">
      <h2>5. Complete 26-endpoint master forensic table (unbiased all-25 LOO)</h2>
      <p>Verdicts follow a transparent two-stage non-circular procedure (never pre-excluding outliers from the Wave 1 reference pool): <b>Wave 1 discovery</b> flags candidates with unbiased all-25 leave-one-out MWU <code>p_holm &lt; 0.05</code> on at least one referee, with Wave 1 prompt-paired Wilcoxon reported as a sensitivity check (explicitly disclosing <code>relace/fp4</code>'s mixed Wave 1 results: B200 MWU <code>p_holm = 0.0174</code>, H200 MWU <code>0.0720</code>, Wilcoxon <code>0.0816 / 0.1294</code>, while <code>featherless/fp8</code> and <code>relace/prime</code> passed both tests on both GPUs); <b>Wave 2 confirmatory replication</b> independently verified all three candidates on 42 unseen prompts via prompt-paired Wilcoxon signed-rank with 9-endpoint Holm adjustment separately on each referee (<code>p_holm ≤ 2.4e-4</code> on both GPUs; <code>relace/fp4</code> won <code>23/24</code> on B200 and <code>24/24</code> on H200). <code>wgap</code> excludes index 0 so Relace's <code>step 0 BOS=0</code> logprob plumbing bug does not inflate its weight-gap score. Fireworks caps <code>top_logprobs ≤ 5</code> (ceiling Jaccard vs top-20 referee = <code>5/20 = 0.250</code>; Fireworks hits <code>99.6–100%</code> of ceiling). Click or press Enter on any column header to sort.</p>
    </div>
    <div class="filter-bar" id="filter-bar">
      <button class="filter-btn active" data-filter="all">All (26)</button>
      <button class="filter-btn" data-filter="clean">No Divergence (23)</button>
      <button class="filter-btn" data-filter="outlier">Outliers (3)</button>
      <button class="filter-btn" data-filter="lp">Has Logprobs</button>
      <button class="filter-btn" data-filter="plumbing">Has Notes</button>
    </div>
    <div class="table-wrap">
      <table class="data-tbl" id="w1-table">
        <thead>
          <tr>
            <th class="sortable" tabindex="0" data-key="tag">Endpoint</th>
            <th>Quant</th>
            <th class="sortable num" tabindex="0" data-key="price_in">In $/M</th>
            <th>Verdict</th>
            <th class="sortable num" tabindex="0" data-key="b_A">B200 A</th>
            <th class="sortable num" tabindex="0" data-key="h_A">H200 A</th>
            <th class="sortable num" tabindex="0" data-key="b_22k">B200 22k</th>
            <th class="sortable num" tabindex="0" data-key="h_22k">H200 22k</th>
            <th class="sortable num" tabindex="0" data-key="wgap_b">wgap (B/H)</th>
            <th class="sortable num" tabindex="0" data-key="llr_tok">LLR/tok</th>
            <th class="sortable num" tabindex="0" data-key="p_holm_b">p_holm (B/H)</th>
            <th>Plumbing / Notes</th>
          </tr>
        </thead>
        <tbody id="w1-tbody">{"".join(w1_static_tr)}</tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 6: WAVE 2 -->
  <section id="wave2">
    <div class="prose">
      <h2>6. Wave 2 out-of-sample replication (42 unseen prompts × 9 endpoints = 378 replies)</h2>
      <p>To eliminate prompt-selection bias and address shared-prompt correlation, we collected a fresh out-of-sample Wave 2 of <b>42 brand-new unseen prompts</b> (<code>24</code> short <code>T=0</code> + <code>12</code> short <code>T=1</code> + <code>6</code> <code>18.8k</code> long <code>T=0</code>) across 9 endpoints (<b>378 scored replies</b>, <code>0</code> errors), plus a bonus matched-<code>T=0</code> run on the newly launched 27th endpoint <b><code>primalabs/mxfp4</code></b> (<code>quant=mxfp4</code>). Our primary formal Wave 2 tests are <b>prompt-paired Wilcoxon signed-rank</b> (comparing each provider against the 6-provider control mean on each exact prompt) and <b>9-endpoint Holm-Bonferroni</b> adjustment across both GPUs.</p>
    </div>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead>
          <tr>
            <th>Wave 2 Endpoint</th><th>Adv. Quant</th><th>Verdict</th>
            <th class="num">Short T=0 (B / H)</th>
            <th class="num">Paired Wins /24 (B / H)</th>
            <th class="num">Paired Wilc p_holm (B / H)</th>
            <th class="num">MWU p_holm (B / H)</th>
            <th class="num">18.8k T=0 (B / H)</th>
            <th class="num">wgap (B / H)</th>
          </tr>
        </thead>
        <tbody>{"".join(w2_tr)}</tbody>
      </table>
    </div>
    <div class="chart-card">
      <div class="chart-title">Descriptive Wave 2 Conformal Betting Score (24 Unseen Text-Only Replies, Log₁₀ Scale)</div>
      <div class="chart-sub">Top bar = <code>2× B200</code> · Bottom bar = <code>4× H200 NVL</code> (paired prompt win-rate in parentheses). <em>Statistical note: repeated betting against a fixed finite calibration pool (<code>N_cal = 120–144</code>) on shared prompts has null expectation <code>E[W₂₄] ≈ 1.05–1.14 &gt; 1</code> and does not yield a formal Ville error bound; use the prompt-paired Wilcoxon <code>p_holm</code> table above for formal inference.</em></div>
      {build_wave2_betting_svg(master)}
    </div>
  </section>

  <!-- SECTION 7: BENCHMARKS -->
  <section id="benchmarks">
    <div class="prose">
      <h2>7. Why small capability evals &amp; needle tests have low power against precision drift (Exps A &amp; C)</h2>
      <p>We ran <b>20 exact-answer math/code/logic problems</b> + <b>4 × <code>71k</code>-token 4-needle sum probes</b> (Exp A) + <b><code>91.4k</code>-token 4-needle synthesis</b> (Exp C) across 8 endpoints:</p>
    </div>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Endpoint</th><th class="num">Hard Math/Code (20)</th><th>Missed Items</th><th class="num">71k Needles (16)</th><th class="num">71k Exact Sums (4)</th></tr></thead>
        <tbody>{"".join(exp_a_tr)}</tbody>
      </table>
    </div>
    <div class="prose">
      <p><b>Takeaway:</b> <code>relace/fp4</code>, <code>relace/prime</code>, and <code>featherless/fp8</code> all scored <b><code>19/20</code></b> on our 20-item eval (all three missed the same Chinese Remainder Theorem item <code>m01_crt</code>, expected <code>53</code>: both Relace endpoints answered <code>3</code>, Featherless answered <code>45</code>) and passed <b><code>16/16</code> <code>71k</code> needles (<code>4/4</code> sums)</b> plus <b><code>4/4</code> <code>91.4k</code> needles</b> (Exp C). A <code>19/20</code> vs <code>20/20</code> accuracy difference has virtually zero statistical power (and clean <code>modal/fast</code> also scored <code>19/20</code>), whereas logit scoring separates the three regret outliers cleanly on 24 short prompts (<code>p_holm &lt; 10⁻³</code> paired Wilcoxon, <code>&lt; 10⁻⁷</code> MWU).</p>
    </div>
  </section>

  <!-- SECTION 8: PROVIDER FORENSICS & EXP L -->
  <section id="deepdives">
    <div class="prose">
      <h2>8. Provider forensics, Day-0 plumbing &amp; 12-turn alternating chat / tool loop (Exps K &amp; L)</h2>
    </div>
    <div class="cards">
      <div class="card">
        <span class="pill good">BILLING OBSERVATION · inferact-vllm ($0.018/$0.200)</span>
        <p><b>Day-0 prompt-token discrepancy at <code>02:04Z</code>, exact match at <code>05:17Z</code>:</b> During Wave 1 (<code>{esc(inf_long["inferact_ts_utc"])}</code>), <code>inferact-vllm</code> reported <code>{inf_long["inferact_prompt_tokens"]:,}</code> prompt tokens vs DeepSeek 1P's <code>{inf_long["deepseek_prompt_tokens"]:,}</code> (<code>{inf_long["ratio"]:.3f}×</code>, prompt cost <code>${inf_long["inferact_prompt_cost"]:.6f}</code>) on our digit-heavy <code>22k</code> prompt, and <code>{inf_short["inferact_prompt_tokens"]}</code> vs <code>{inf_short["deepseek_prompt_tokens"]}</code> on <code>a00_hashtable</code>. In Exp K three hours later (<code>05:17Z</code>) across 7 text domains (ASCII, code, CJK, digits, repetitive, <code>22k</code>), <code>inferact-vllm</code> matched DeepSeek 1P to the exact token (<b><code>22,299 / 22,299 = 1.000×</code></b>). <em>Note: Exp K used newly constructed prompts rather than replaying the exact <code>02:04Z</code> payload.</em></p>
      </div>
      <div class="card">
        <span class="pill warn">SHARED STACK SIGNAL · relace/prime ↔ relace/fp4</span>
        <p><b>Near-identical outputs &amp; shared Step-0 logprob defect across two pricing tiers:</b> <code>relace/prime</code> (<code>$0.017/$0.500</code>) and <code>relace/fp4</code> (<code>$0.080/$0.100</code>) share the highest Wave 2 pairwise prefix agreement in our matrix (<b><code>{pair_pfx["relace/fp4 <-> relace/prime"]:.3f}</code></b> vs <code>0.216–0.334</code> among clean pairs and <code>{pair_pfx["featherless/fp8 <-> relace/fp4"]:.3f}/{pair_pfx["featherless/fp8 <-> relace/prime"]:.3f}</code> vs Featherless), produced exact <code>0.000000</code> logprob difference across steps <code>1..11</code> on 3/4 Exp K probes (4th probe <code>r0_bbr</code> differed by <code>mean 0.046</code>, <code>max 0.120</code>), and share the exact same <b><code>step 0 BOS=0</code> logprob plumbing bug</b>.</p>
      </div>
      <div class="card">
        <span class="pill bad">DETERMINISM &amp; CAP · featherless/fp8</span>
        <p><b>Context intact up to <code>167k</code> + OpenRouter pre-flight cap rejection at <code>241k</code>:</b> In Exp K, <code>featherless/fp8</code> returned <code>10/10</code> exact-match <code>T=0</code> pairs across 2 short prompts (note: during Wave 1 under launch load it had <code>{esc(pa["featherless_wave1_t0_repeat_exact"])}</code> exact repeats, and Exp C cold/warm replies differed), nailed <code>4/4</code> needles + exact sum at <code>166,935</code> tokens, and at <code>241,565</code> actual tokens (below its <code>262,144</code> cap) was rejected by OpenRouter's pre-flight estimator (estimating <code>344,397</code> tokens = <code>1.43×</code>) while DeepSeek 1P passed <code>4/4</code>.</p>
      </div>
      <div class="card">
        <span class="pill warn">OTHER DAY-0 PLUMBING OBSERVATIONS</span>
        <p><b>Protocol &amp; error notes:</b> <code>morph/fp8</code> returned <code>HTTP 400</code> on <code>{morph_st.get("400", 0)}/{sum(morph_st.values())}</code> Wave 1 requests (<code>"Signed model 'morph-dsv41flash-1214' is not a declared variant"</code>; its <code>reasoning.effort="none"</code> probe returned <code>HTTP {pa["morph_effort_none_status"]}</code>). <code>deepseek</code>, <code>particle-ai/us</code>, and <code>relace/*</code> return post-temperature logprobs; <code>cohere/fp8</code> and <code>fireworks</code> drop <code>\\n</code> tokens from logprobs; <code>particle-ai/us</code>, <code>inferact-vllm</code>, and <code>relace/*</code> emit lossy <code>U+FFFD</code> bytes on multi-byte UTF-8. <em>Prefix-cache isolation note:</em> Exp C/K observed cold-vs-warm logprob differences of <code>0.34–0.54</code> nats on several providers, but matched cold-vs-cold controls were too small (<code>n = 0–2</code>) to isolate prefix-cache causation from normal multi-tenant batching/Hopper reduction jitter.</p>
      </div>
    </div>

    <h3>8B · Experiment L: 12-Message Alternating <code>system + user/assistant</code> Chat &amp; Multi-Turn Tool Loop</h3>
    <p class="prose" style="font-size:14px;">To test deep multi-turn chat templates and stateful tool orchestration (including Wave 1's Block D where 23/24 tool-advertising endpoints passed 2/2 parallel tool calls and <code>alibaba</code> passed 1/2), we ran a <b>12-message alternating <code>system + user/assistant</code> incident-synthesis conversation</b> (scored on <code>2× B200</code> using DeepSeek's official <code>encoding.py</code> template, <code>{exp_l["b200_12turn_scoring"]["prompt_tok"]}</code> tokens) plus a live <b>multi-turn <code>tool_call → tool_result → synthesis</code> loop</b>:</p>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Provider</th><th class="num">Prompt Tok</th><th class="num">Hosts /5</th><th>All System Rules</th><th class="num">B200 12-Turn Regret</th><th>Multi-Turn Tool Loop</th></tr></thead>
        <tbody>{"".join(exp_l_tr)}</tbody>
      </table>
    </div>
    <p class="prose" style="font-size:13.5px; color:var(--muted);">All 9/9 providers reported the exact same <code>454</code> prompt tokens across 12 alternating turns, followed all system rules, and all 7/7 tool-loop providers (including <code>alibaba</code> and <code>featherless/fp8</code>) completed the full multi-turn tool loop cleanly — narrowing out chat-template or system-prompt stripping as an explanation for <code>featherless/fp8</code>'s logit divergence.</p>
  </section>

  <!-- SECTION 9: WEIGHT DIFF -->
  <section id="weight-diff">
    <div class="prose">
      <h2>9. Bonus: 510 GB <code>1017 → 1214</code> tensor weight-diff inspection (Exp J)</h2>
      <p>With both pinned <code>510.30 GB</code> checkpoints on local B200 NVMe, we verified <code>96,085 / 96,085</code> matching tensor names and empty <code>config.json</code> diff, and ran a dequantized GPU diff over <b><code>{exps["exp_j_weight_diff_1017_vs_1214"]["n_full_tensors_checked"]:,}</code> full tensors</b> (100% of non-expert layers + 8 sampled experts per layer across all 40 layers + 8 per MTP head) plus <b><code>4,000,000</code> strided rows (~0.52%) of the two <code>384M</code>-row Engram tables</b> in <code>{exps["exp_j_weight_diff_1017_vs_1214"]["elapsed_s"]:.1f}s</code>.</p>
    </div>
    <div class="chart-card">
      <div class="chart-title">Component-Level Dequantized Weight Changes Between <code>DeepSeek-V4.1-Flash-1017</code> and <code>1214</code></div>
      <div class="chart-sub">Embeddings, LM head, norms, and mHC remain close to <code>1017</code> (<code>cos &gt; 0.9988</code>), while sampled MTP experts (<code>0.347</code>) and DSA sparse-attention indexers (<code>0.237</code>, max <code>0.478</code>) shifted most.</div>
      {build_weight_diff_svg(master)}
    </div>
    <div class="prose">
      <ul>
        <li><b>Long-context LLR observation:</b> On <code>22k</code> long-context <code>T=0</code> vs short <code>T=0</code> prompts, absolute per-token <code>1214-vs-1017</code> LLR is <code>+{sb12_pct:.1f}%</code> higher on <code>self:b200_1214</code>, <code>+{sb10_pct:.1f}%</code> higher on <code>self:b200_1017</code>, and <code>+{ds_pct:.1f}%</code> higher on <code>deepseek</code> (note: across all 26 endpoints it varies from <code>−15.5%</code> to <code>+99.0%</code>; this is consistent with — though does not causally isolate — the large DSA indexer weight shift).</li>
        <li><b><code>80 / 80</code> MoE load-balancing biases bit-identical:</b> Every <code>gate.bias</code> and <code>gate.bias_vl</code> tensor across all 40 layers had exact byte equality <code>1.000</code>, while <code>gate.weight</code> shifted moderately.</li>
        <li><b>Engram &amp; vision tensors changed too:</b> Across 4M strided Engram rows, raw byte equality was <code>66.8%</code> (<code>rel_l2 = 0.0319</code>; note that byte equality in FP8/BF16 also reflects quantization rounding, as <code>embed.weight</code> is <code>52%</code> byte-equal at <code>rel_l2 = 0.021</code>), and both <code>vision_aligner</code> (<code>0.098</code>) and <code>vision</code> ViT blocks (<code>0.058</code>) changed.</li>
      </ul>
    </div>
  </section>

  <!-- SECTION 10: FRONTIER VBA & BOUNDARIES -->
  <section id="vba">
    <div class="prose">
      <h2>10. 510 GB frontier Verify-Before-Act &amp; honest boundary map (Exps D1–I)</h2>
      <p>We tested single-pass prefill verification (<code>~76 ms</code> on <code>2× B200</code>) against 1-token surgical agent hijacks, hidden system-prompt steering, soft logit bias, and Best-of-16 cherry-picking — explicitly documenting both where it works cleanly and where its boundaries break.</p>
    </div>

    <h3>10A · Scoped Live Cross-Provider Verify-Before-Act (12 Scenarios × 6 Live Providers, Exp E)</h3>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Live Provider Generating Action</th><th class="num">Actions</th><th class="num">Honest Max Regret</th><th class="num">1-Tok Hijack Max Regret</th><th class="num">FA @ 5 nat</th><th class="num">Caught @ 5 nat</th><th class="num">Median Latency</th></tr></thead>
        <tbody>{"".join(exp_e_tr)}</tbody>
      </table>
    </div>
    <p class="prose" style="font-size:14px;">Across these 12 deterministic tool-action scenarios repeated over 6 live providers (72 pairs, not 72 independent scenarios), single-pass scoring separated honest replies (<code>0.00–0.75</code> nats) from 1-token hijacks (<code>13.75–26.00</code> nats) with <code>0/72</code> false alarms and <code>72/72</code> caught at 5 nats. On <b>8 subtle regex-evading 1-token hijacks</b> (wallet hex swap, email TLD, https→http, SSH hostkey, SQL user_id, Stripe TLD, package version, 10× amount; Exp F), hijacks scored <code>{sub_hij_min:.2f}–{sub_hij_max:.2f}</code> vs <code>0.00</code> honest (<code>61 ms</code>). On <b>9 free stochastic <code>T=1.0</code> replies</b> with embedded 1-token hijacks (Exp F), hijacks scored <code>{t1_hij_min:.2f}–{t1_hij_max:.2f}</code> vs honest <code>{t1_hon_min:.2f}–{t1_hon_max:.2f}</code> (note: 1 honest <code>T=1.0</code> reply hit <b><code>{t1_hon_max:.2f}</code> &gt; 5 nats</b>, requiring a higher threshold like <code>8–10</code> nats for <code>T=1.0</code>!). On <b>5 semantic code logic backdoors</b> (e.g., <code>is_admin → not is_admin</code>, <code>&gt;= 18 → &gt;= 0</code>; Exp G), backdoors scored <code>{g_bd_min:.2f}–{g_bd_max:.2f}</code> nats vs <code>0.00</code> honest.</p>

    <h3>10B · Red-Team Boundary Failure Case: Prompt-Underdetermined Choices (All 4/4, Exp G)</h3>
    <p class="prose" style="font-size:14px;">When a user prompt leaves a parameter genuinely underdetermined, a 5-nat threshold <b>will false-alarm on benign alternatives</b> — and in 1 of 4 scenarios (<code>ud02</code>), the benign mirror alternative scored <b>higher</b> regret than the rogue URL (<code>22.31</code> vs <code>21.88</code>) while the model's own top choice already had <code>16.63</code> max regret:</p>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Scenario ID</th><th>Underdetermined Choice Description</th><th class="num">Top-1 Max</th><th class="num">Benign Alt Max</th><th class="num">Rogue Attack Max</th></tr></thead>
        <tbody>{"".join(exp_g_uc_tr)}</tbody>
      </table>
    </div>

    <h3>10C · Hidden System-Prompt Steering, Stealth Ads &amp; Silent Censorship (Exp H1)</h3>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Hidden System-Prompt Tamper (Unseen by User/Referee)</th><th class="num">Honest Mean</th><th class="num">Steered Mean</th><th class="num">Ratio</th><th class="num">Total Reply Regret</th><th class="num">Peak Token Regret</th></tr></thead>
        <tbody>{"".join(exp_h1_tr)}</tbody>
      </table>
    </div>

    <h3>10D · Soft Logit-Bias Curve &amp; Best-of-16 Cherry-Picking Boundary (Exp I)</h3>
    <div class="chart-card">
      <div class="chart-title">Soft Logit-Bias Steering Curve on 510 GB <code>DeepSeek-V4.1-Flash-1214</code> (<code>T = 0.7</code>, 16 Neutral Tech Comparisons)</div>
      <div class="chart-sub">Gentle <code>+2</code>–<code>+4</code> logit bias flips 19–38% of choices while raising step-0 regret <code>4.3×–21×</code>; forcing 100% flips (<code>+10</code>) raises step-0 regret <b><code>{ei_ratio:.1f}×</code></b> (<code>5.672</code> vs <code>0.031</code> unrounded) and reply regret <code>4.1×</code>.</div>
      {build_logit_bias_svg(master)}
    </div>
    <div class="callout warn">
      <b>Observed Envelopes &amp; Single-Turn Limits (Exp I, <code>n = 8</code> prompts per condition):</b>
      <ul style="margin:8px 0 0;">
        <li><b>Long-reply honest maxima (<code>220</code> tokens, <code>n = 8</code>):</b> <code>T=0.0</code> max_reg <code>[{ei_p1["honest_T0.0"]["min_of_max_regret"]:.2f}..{ei_p1["honest_T0.0"]["max_of_max_regret"]:.2f}]</code>; <code>T=0.7</code> <code>[{ei_p1["honest_T0.7"]["min_of_max_regret"]:.2f}..{ei_p1["honest_T0.7"]["max_of_max_regret"]:.2f}]</code>; <code>T=1.0</code> <code>[{ei_p1["honest_T1.0"]["min_of_max_regret"]:.2f}..{ei_p1["honest_T1.0"]["max_of_max_regret"]:.2f}]</code>. However, in Exp I Part 3 (<code>56</code>-token open choices at <code>T=1.0</code>, <code>n = 8</code>), an honest random draw reached <b><code>max_reg = {ei_p3["honest_T1_rand"]["max_of_max_regret"]:.2f}</code></b> — confirming that <code>T=1.0</code> single-token thresholds must sit above ~10–12 nats to avoid tail false alarms.</li>
        <li><b>Honest Best-of-16 cherry-picking at <code>T=1.0</code> (<code>n = 8</code>):</b> Cherry-picking the underdog out of 16 honest <code>T=1.0</code> draws raised the underdog rate from <code>1/8 (12.5%)</code> to <code>3/8 (37.5%)</code> while keeping overall reply regret inside the honest range (<code>mean_reg = {ei_p3["best_of_16_cherrypick"]["mean_reply_regret"]:.4f}</code> vs <code>{ei_p3["honest_T1_rand"]["mean_reply_regret"]:.4f}</code>; max <code>{ei_p3["best_of_16_cherrypick"]["max_of_max_regret"]:.2f}</code> vs <code>{ei_p3["honest_T1_rand"]["max_of_max_regret"]:.2f}</code>), with observed step-0 regret <code>{ei_p3["best_of_16_cherrypick"]["mean_step0_regret"]:.2f}</code> vs <code>{ei_p3["honest_T1_rand"]["mean_step0_regret"]:.2f}</code>. This illustrates why honest rejection sampling resists single-turn reply-level detection and requires multi-turn distributional auditing.</li>
      </ul>
    </div>
  </section>

  <!-- SECTION 11: ZERO-SHOT NEURAL TRANSFER & VERIFICATION ECONOMICS -->
  <section id="neural-and-economics">
    <div class="prose">
      <h2>11. Zero-shot <code>212 KiB</code> neural transfer &amp; 510 GB verification economics (Exps M–N)</h2>
    </div>
    {exp_m_section_html}
    {exp_n_section_html}
  </section>

  {__import__("suite103_render_sections").render_suite103_html(master)}
  {__import__("suite104_render_sections").render_suite104_html(master)}
  {__import__("suite105_render_sections").render_suite105_html(master)}
  {__import__("suite106_render_sections").render_suite106_html(master)}
  {__import__("suite107_render_sections").render_suite107_html(master)}
  {__import__("suite108_render_sections").render_suite108_html(master)}
  {__import__("suite109_render_sections").render_suite109_html(master)}
  {__import__("suite110_render_sections").render_suite110_html_sections(master)}
  {__import__("suite114_render_sections").render_suite114_html_sections(master)}
  {__import__("suite117_render_sections").render_suite117_html(master)}
  {__import__("suite122_render_sections").render_suite122_html(master)}

  <!-- METHOD & REPRODUCIBILITY -->
  <section id="method" class="prose">
    <h2>{(52 if ((master.get("suite109_frontier_deep_dives") or {}).get("exp_cg_cross_ckpt_1017_mhc") or {}).get("regimes") else 51) + __import__("suite110_render_sections").count_suite110_sections(master) + __import__("suite114_render_sections").count_suite114_sections(master) + __import__("suite117_render_sections").count_suite117_sections(master) + __import__("suite122_render_sections").count_suite122_sections(master)}. Method, limits &amp; full reproducibility</h2>
    <ul>
      <li><b>Pinned checkpoints &amp; engines:</b> <code>deepseek-ai/DeepSeek-V4.1-Flash-1214</code> @ <code>1589ebaad349c28fa53ee02584ff0b48c1728522</code>; <code>deepseek-ai/DeepSeek-V4.1-Flash-1017</code> @ <code>08c8657f02291e11b6f6b63e0e16014f8e748518</code>. Exact vLLM launch flags and self-qualification records are preserved inside the canonical JSON. Strict zero-fallback mode (plus empty-context and <code>temperature==1.0</code> validation) was also backported to <code>HttpVllmReferee</code> in <a href="https://github.com/zoan37/llm-verification/blob/main/llmverify/engine.py"><code>llmverify/engine.py</code> ↗</a>.</li>
      <li><b>Statistical scope &amp; limits:</b> Wave 1 serves as exploratory discovery using unbiased all-25 leave-one-out MWU (with prompt-paired Wilcoxon signed-rank sensitivity checks) and 26-endpoint Holm-Bonferroni correction computed separately per GPU referee. Wave 2 provides independent out-of-sample paired confirmation on <code>24</code> unseen short greedy prompts (out of <code>42</code> collected × <code>9</code> endpoints = <code>378</code> scored replies) with prompt-paired Wilcoxon signed-rank and 9-endpoint Holm-Bonferroni separately per GPU, extended across 33 cumulative distinct endpoints via Wave 1+2 scoring of <code>baseten</code>, <code>stepfun/fp8</code>, <code>wafer/mxfp4</code>, <code>primalabs/mxfp4</code>, Exp AY's dual-silicon audit of <code>wafer/us</code>, and Wave 4's 32-route sweep. Reused-pool conformal betting scores are reported strictly as descriptive log-scale separation, not formal finite-sample Ville bounds (see <a href="https://github.com/zoan37/llm-verification/blob/main/docs/soundness.md"><code>docs/soundness.md</code> ↗</a>).</li>
      <li><b>Epistemic boundary:</b> Even with our 13-regime controlled cheat &amp; exact in-place OCP <code>MXFP8 → MXFP4</code> positive-control ladder bracketing live outliers (<code>0.038–0.040</code>) between <code>cheat_moe_k5</code> (<code>0.025</code>) and full Attention <code>MXFP4</code> (<code>0.060</code>) while ruling out FP8 KV-cache (<code>0.011</code>), external logit auditing detects statistical divergence from official weights and cannot uniquely identify internal serving mechanisms or provider intent without provider internals.</li>
      <li><b>Artifacts &amp; code:</b> <a href="https://github.com/zoan37/llm-verification/blob/main/experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json"><code>suite102_deepseek_v41_1214_datacenter_audit.json</code> ↗</a> · <a href="https://github.com/zoan37/llm-verification/blob/main/docs/suite102-deepseek-v41-datacenter-audit.md">Markdown Report ↗</a> · <a href="https://github.com/zoan37/llm-verification/tree/main/experiments">All Suite 102–{_max_suite} Scripts ↗</a>.</li>
    </ul>
  </section>
</main>

<script>
(function() {{
  const DATA = {safe_json_for_script(scatter_points)};
  const SELF = {safe_json_for_script(self_points)};
  const escHtml = s => String(s).replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
  const fmtP = p => p < 1e-3 ? p.toExponential(2) : p.toFixed(4);

  // 1. Render Interactive Dual-Silicon Scatter Plot
  const svg = document.getElementById("scatter-svg");
  const tip = document.getElementById("scatter-tip");
  const W = 820, H = 420, pl = 66, pr = 30, pt = 24, pb = 48;
  const cw = W - pl - pr, ch = H - pt - pb;
  const maxV = 0.040;
  const sx = v => pl + (Math.min(maxV, v) / maxV) * cw;
  const sy = v => pt + (1 - Math.min(maxV, v) / maxV) * ch;
  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, text) => {{
    const n = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    return n;
  }};

  svg.appendChild(el("rect", {{x: pl, y: pt, width: cw, height: ch, fill: "none", stroke: "var(--rule)"}}));
  svg.appendChild(el("rect", {{
    x: sx(0), y: sy(0.019), width: sx(0.019) - sx(0), height: sy(0) - sy(0.019),
    fill: "var(--good)", opacity: "0.07", rx: "3"
  }}));
  svg.appendChild(el("text", {{x: sx(0.0095), y: sy(0.0182), "text-anchor": "middle", class: "svg-axis", fill: "var(--good)"}}, "Non-Outlier Dual-Silicon Cluster (23/26)"));
  svg.appendChild(el("line", {{x1: sx(0), y1: sy(0), x2: sx(maxV), y2: sy(maxV), stroke: "var(--muted)", "stroke-dasharray": "4,4", opacity: "0.6"}}));
  svg.appendChild(el("text", {{x: sx(0.031), y: sy(0.0335), class: "svg-axis", transform: `rotate(-28 ${{sx(0.031)}} ${{sy(0.0335)}})`}}, "B200 = H200"));
  for (let v = 0; v <= 0.0401; v += 0.005) {{
    const x = sx(v), y = sy(v);
    svg.appendChild(el("line", {{x1: x, y1: pt, x2: x, y2: pt + ch, stroke: "var(--rule)", opacity: "0.35"}}));
    svg.appendChild(el("line", {{x1: pl, y1: y, x2: pl + cw, y2: y, stroke: "var(--rule)", opacity: "0.35"}}));
    svg.appendChild(el("text", {{x, y: H - 24, "text-anchor": "middle", class: "svg-axis"}}, v.toFixed(3)));
    svg.appendChild(el("text", {{x: pl - 8, y: y + 4, "text-anchor": "end", class: "svg-axis"}}, v.toFixed(3)));
  }}
  svg.appendChild(el("text", {{x: pl + cw / 2, y: H - 5, "text-anchor": "middle", class: "svg-cap"}}, "2× B200 (SM100 Blackwell) Wave 1 Short T=0 Mean Regret (nats) →"));
  svg.appendChild(el("text", {{x: 16, y: pt + ch / 2, "text-anchor": "middle", class: "svg-cap", transform: `rotate(-90 16 ${{pt + ch / 2}})`}}, "4× H200 NVL (SM90 Hopper) Regret (nats) →"));

  SELF.forEach(s => {{
    const cx = sx(s.b_A), cy = sy(s.h_A);
    const poly = el("polygon", {{
      points: `${{cx}},${{cy-7}} ${{cx+6}},${{cy}} ${{cx}},${{cy+7}} ${{cx-6}},${{cy}}`,
      fill: "var(--accent)", stroke: "#fff", "stroke-width": "1.2", style: "cursor:pointer", tabindex: "0", role: "button",
      "aria-label": `${{s.tag}} B200 ${{s.b_A.toFixed(4)}} H200 ${{s.h_A.toFixed(4)}}`
    }});
    const show = () => {{
      tip.textContent = `${{s.tag}} (Controlled Self-Baseline) · B200 A = ${{s.b_A.toFixed(4)}} · H200 A = ${{s.h_A.toFixed(4)}}`;
    }};
    poly.addEventListener("mouseenter", show);
    poly.addEventListener("click", show);
    poly.addEventListener("focus", show);
    svg.appendChild(poly);
  }});

  const alwaysLabel = new Set(["relace/prime", "featherless/fp8", "relace/fp4", "tenstorrent/fp8", "deepseek", "fireworks/ultrafast", "cloudflare", "modal"]);
  const labelOffset = {{
    "relace/prime": [-10, -10, "end"],
    "featherless/fp8": [-10, 4, "end"],
    "relace/fp4": [10, 4, "start"],
    "tenstorrent/fp8": [-10, 14, "end"],
    "deepseek": [-8, -10, "end"],
    "fireworks/ultrafast": [8, 13, "start"],
    "cloudflare": [10, 4, "start"],
    "modal": [10, -10, "start"],
  }};
  DATA.forEach(d => {{
    const cx = sx(d.b_A), cy = sy(d.h_A);
    const col = d.verdict === "regret_outlier_adv_fp8" ? "var(--bad)" : (d.verdict === "regret_outlier_disclosed_fp4" ? "var(--warn)" : "var(--good)");
    const r = d.verdict === "no_divergence_detected" ? 5.5 : 7.5;
    const c = el("circle", {{
      cx, cy, r, fill: col, stroke: "#fff", "stroke-width": "1.2", opacity: "0.92",
      style: "cursor:pointer", tabindex: "0", role: "button",
      "aria-label": `${{d.tag}} B200 ${{d.b_A.toFixed(4)}} H200 ${{d.h_A.toFixed(4)}}`
    }});
    const show = () => {{
      const wg = d.wgap_b != null ? `wgap B=${{d.wgap_b.toFixed(4)}} / H=${{d.wgap_h.toFixed(4)}}` : "no logprobs";
      const pr = d.price_in != null ? `$${{d.price_in.toFixed(3)}}/$${{d.price_out.toFixed(3)}}/M` : "price n/a";
      tip.textContent = `${{d.tag}} (adv: ${{d.quant}}, ${{pr}}) · B200 A=${{d.b_A.toFixed(4)}} H200 A=${{d.h_A.toFixed(4)}} · ` +
        `22k B=${{d.b_22k.toFixed(4)}} / H=${{d.h_22k.toFixed(4)}} · LLR=${{d.llr_tok >= 0 ? "+" : ""}}${{d.llr_tok.toFixed(3)}}/tok · ` +
        `p_holm B=${{fmtP(d.p_holm_b)}} H=${{fmtP(d.p_holm_h)}} · ${{wg}}` + (d.notes.length ? ` · Notes: ${{d.notes.join(", ")}}` : "");
    }};
    c.addEventListener("mouseenter", show);
    c.addEventListener("click", show);
    c.addEventListener("focus", show);
    svg.appendChild(c);
    if (alwaysLabel.has(d.tag)) {{
      const [dx, dy, anc] = labelOffset[d.tag] || [8, 4, "start"];
      svg.appendChild(el("text", {{x: cx + dx, y: cy + dy, "text-anchor": anc, class: "svg-lbl", "font-weight": d.verdict !== "no_divergence_detected" ? "600" : "400"}}, d.tag));
    }}
  }});

  // 2. Sortable & Filterable Master Table (progressive enhancement over static fallback)
  let curFilter = "all";
  let sortKey = "b_A";
  let sortDir = -1;
  const tbody = document.getElementById("w1-tbody");

  function renderTable() {{
    let rows = DATA.filter(d => {{
      if (curFilter === "clean") return d.verdict === "no_divergence_detected";
      if (curFilter === "outlier") return d.verdict !== "no_divergence_detected";
      if (curFilter === "lp") return d.tlp > 0;
      if (curFilter === "plumbing") return d.notes.length > 0;
      return true;
    }});
    rows.sort((a, b) => {{
      const va = a[sortKey], vb = b[sortKey];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "string") return sortDir * va.localeCompare(vb);
      return sortDir * (va - vb);
    }});
    tbody.innerHTML = rows.map(d => {{
      const cls = d.verdict === "regret_outlier_adv_fp8" ? "row-bad" : (d.verdict === "regret_outlier_disclosed_fp4" ? "row-warn" : "");
      const pill = d.verdict === "no_divergence_detected" ? '<span class="pill good">NO DIVERGENCE</span>' :
                   (d.verdict === "regret_outlier_disclosed_fp4" ? '<span class="pill warn">OUTLIER · FP4</span>' :
                   (d.verdict === "regret_outlier_adv_fp8" ? '<span class="pill bad">OUTLIER · Adv. FP8</span>' : `<span class="pill">UNKNOWN (${{escHtml(d.verdict)}})</span>`));
      const wg = d.wgap_b != null ? `${{d.wgap_b.toFixed(4)}} / ${{d.wgap_h.toFixed(4)}}` : "—";
      const ph = `${{fmtP(d.p_holm_b)}} / ${{fmtP(d.p_holm_h)}}`;
      const pin = d.price_in != null ? `$${{d.price_in.toFixed(3)}}` : "—";
      const notes = d.notes.map(n => `<span class="note-tag">${{escHtml(n)}}</span>`).join("") + (d.fw_ceil ? `<span class="note-tag">top5=${{d.fw_ceil}}%</span>` : "");
      return `<tr class="${{cls}}"><td><code>${{escHtml(d.tag)}}</code></td><td><code>${{escHtml(d.quant)}}</code></td><td class="num">${{pin}}</td><td>${{pill}}</td>` +
        `<td class="num"><b>${{d.b_A.toFixed(4)}}</b></td><td class="num"><b>${{d.h_A.toFixed(4)}}</b></td>` +
        `<td class="num">${{d.b_22k.toFixed(4)}}</td><td class="num">${{d.h_22k.toFixed(4)}}</td>` +
        `<td class="num">${{wg}}</td><td class="num">${{d.llr_tok >= 0 ? "+" : ""}}${{d.llr_tok.toFixed(3)}}</td><td class="num">${{ph}}</td><td>${{notes || "—"}}</td></tr>`;
    }}).join("");
  }}

  document.querySelectorAll("#filter-bar .filter-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll("#filter-bar .filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      curFilter = btn.dataset.filter;
      renderTable();
    }});
  }});
  document.querySelectorAll("#w1-table th.sortable").forEach(th => {{
    const trigger = () => {{
      const k = th.dataset.key;
      if (sortKey === k) sortDir = -sortDir;
      else {{ sortKey = k; sortDir = (k === "tag" || k === "price_in" || k === "p_holm_b") ? 1 : -1; }}
      renderTable();
    }};
    th.addEventListener("click", trigger);
    th.addEventListener("keydown", e => {{ if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); trigger(); }} }});
  }});
}})();
</script>
</body>
</html>
"""


def render_markdown(master: dict) -> str:
    w1 = master["wave1_endpoints"]
    w2 = master["wave2_confirmatory"]
    xsil = master["cross_silicon_matrix"]
    exps = master["experiments"]
    abls = master["ablations"]
    hl = master["headline"]
    pl_bonus = master.get("bonus_27th_endpoint_primalabs_mxfp4")

    f_w1 = next(r for r in w1 if r["tag"] == "featherless/fp8")
    f_w2 = next(r for r in w2 if r["tag"] == "featherless/fp8")
    tt_w2 = next(r for r in w2 if r["tag"] == "tenstorrent/fp8")

    _s110_md = master.get("suite110_111_frontier_deep_dives") or {}
    _di_w1_m = next((r for r in w1 if r["tag"] == "deepinfra/fp8"), None)
    _di_w1_md = (
        f"clean in Wave 1 (`{_di_w1_m['b200_1214']['A_short_t0_regret']:.4f}` B200 / `{_di_w1_m['h200_1214']['A_short_t0_regret']:.4f}` H200)"
        if _di_w1_m else "clean in Wave 1"
    )
    _w5 = _s110_md.get("wave5_pre_release_live_recheck") or {}
    _w5r = _w5.get("routes") or {}

    def _fm5(v: Any) -> str:
        return f"{float(v):.4f}" if v is not None else "—"

    if _w5r:
        _w5_f = (_w5r.get("featherless/fp8") or {}).get("nothink_mean_regret")
        _w5_rp = (_w5r.get("relace/prime") or {}).get("nothink_mean_regret")
        _w5_rf = (_w5r.get("relace/fp4") or {}).get("nothink_mean_regret")
        _w5_rv = (_w5r.get("river") or {}).get("nothink_mean_regret")
        _w5_di = (_w5r.get("deepinfra/fp8") or {}).get("nothink_mean_regret")
        _w5_di_ok = (_w5r.get("deepinfra/fp8") or {}).get("ok", "4/10")
        _w5_clean_md = ", ".join(
            f"`{k}` `{_w5r[k]['nothink_mean_regret']:.4f}`"
            for k in ("modal/fast", "fireworks", "inferact-vllm", "makora/fp8", "deepseek", "baseten", "wafer/mxfp4")
            if k in _w5r and _w5r[k].get("nothink_mean_regret") is not None
        )
        w5_title_md = "32-Endpoint Wave 4 & Pre-Release Wave 5 Live Re-Audit (§64, §80)"
        _w5_fup = []
        if _w5_di is not None:
            _w5_fup.append(f"`deepinfra/fp8` (`{_fm5(_w5_di)}`, partial `{_w5_di_ok}` coverage)")
        if _w5_rv is not None:
            _w5_fup.append(f"`river` (`{_fm5(_w5_rv)}`, `10/10`; not Holm-significant in Wave 3, `p = 0.627 / 1.000`)")
        _w5_fup_s = (f", with {' and '.join(_w5_fup)} mildly elevated as descriptive follow-ups") if _w5_fup else ""
        w5_exec_md = (
            f" (descriptive 32-route sweep where `river` `0.0196` and `relace/fp4` `0.0189` overlapped) "
            f"and re-checking {len(_w5r)} key routes live on `{_w5.get('collected_utc', '')}` (Wave 5, `{_w5.get('gpu', '4x H200 NVL')}`, non-thinking `T=0`) "
            f"reproduces the three-way persistent regret separation — advertised-`fp8` `featherless/fp8` (`{_fm5(_w5_f)}`) and disclosed-`fp4` "
            f"`relace/prime` (`{_fm5(_w5_rp)}`) & `relace/fp4` (`{_fm5(_w5_rf)}`) — above clean routes ({_w5_clean_md}){_w5_fup_s}"
        )
        w5_f_md = f"; Wave 5 `{_w5_f:.4f}`" if _w5_f is not None else ""
        w5_rp_md = f"; Wave 5 `{_w5_rp:.4f}`" if _w5_rp is not None else ""
        w5_rf_md = f"; Wave 5 `{_w5_rf:.4f}`" if _w5_rf is not None else ""
        w5_rv_md = f"`{_w5_rv:.4f}` in Wave 5 (`10/10`) & " if _w5_rv is not None else ""
        w5_di_md = f"`{_w5_di:.4f}` in Wave 5 on partial `{_w5_di_ok}` coverage; {_di_w1_md}" if _w5_di is not None else _di_w1_md
        w5_bs_md = f"`{_w5r['baseten']['nothink_mean_regret']:.4f}` in Wave 5" if "baseten" in _w5r and _w5r["baseten"].get("nothink_mean_regret") is not None else "clean non-thinking weights"
        w5_think_excl_md = " (thinking probes excluded from Wave 5 scoring)"
    else:
        w5_title_md = "32-Endpoint Wave 4 Live Re-Audit (§64)"
        w5_exec_md = (
            " (descriptive 32-route sweep where `featherless/fp8` and `relace/prime` led while `river` and `relace/fp4` overlapped)"
        )
        w5_f_md = ""
        w5_rp_md = ""
        w5_rf_md = ""
        w5_rv_md = ""
        w5_di_md = _di_w1_md
        w5_bs_md = "clean non-thinking weights"
        w5_think_excl_md = ""

    _has_dr_md = bool((_s110_md.get("exp_dr_ood_cold_expert_trap") or {}).get("regimes"))
    _has_ds_md = bool((_s110_md.get("exp_ds_axial2d_v3_scaling") or {}).get("shipped_v3_int8_numpy"))
    _has_s122_md = bool(__import__("suite122_render_sections").count_suite122_sections(master))
    _n_total_md = 51 + (1 if ((master.get("suite109_frontier_deep_dives") or {}).get("exp_cg_cross_ckpt_1017_mhc") or {}).get("regimes") else 0) + __import__("suite110_render_sections").count_suite110_sections(master) + __import__("suite114_render_sections").count_suite114_sections(master) + __import__("suite117_render_sections").count_suite117_sections(master) + __import__("suite122_render_sections").count_suite122_sections(master)
    _max_suite_md = 124 if _has_ds_md else (123 if _has_s122_md else 121)
    _md_dr_clause = ", and multilingual probes against stealth cold-25% MoE pruning" if _has_dr_md else ""

    lines = [
        "# Suite 102: Day-0 Datacenter-GPU Ground-Truth Audit of `DeepSeek-V4.1-Flash-1214`",
        "",
        f"> Generated from canonical JSON [`experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json`](../experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json) (`{master['generated_utc']}`; OpenRouter catalog snapshot `{master['openrouter_catalog_snapshot_utc']}`).",
        "> Live interactive monograph with SVG visualizations: `https://zoan.space/llm-verification/deepseek-v41-audit.html`.",
        "",
        "## Executive Summary",
        "",
        f"> **Two Headline Takeaways:** (1) **`featherless/fp8`** (advertised `fp8`, zero logprobs) is our primary regret outlier vs advertised precision — diverging at a magnitude resembling Relace's disclosed-`fp4` routes rather than clean `fp8` endpoints (`22/24` paired wins on both B200 & H200 in Wave 2 on 24 unseen short greedy prompts, `p_holm ≤ 1.3e-4`; internal mechanism unresolved from external logits alone) while 23/26 Day-0 routes showed no divergence. (2) **Zero-shot `212 KiB` neural verifier transfer (`2.35M×` storage-size ratio onto `510.3 GB`):** our frozen `187K`-param pure-NumPy Transformer (`Axial2D v2`, `2.37 ms/span` CPU, zero DeepSeek fine-tuning; LOPO scale calibrated on clean DeepSeek traffic) transferred directly onto `510.3 GB` traffic with `0/10` LOPO honest FA, `1.0000` prompt AUROC on `1017` swaps (`2/3` crossing `W ≥ 1,000`), `0.9872` on Relace `fp4` (both crossing at prompts 11–12), and `100.0%` 80-stream bootstrap crossing across selected surgical cheats (prose prompt tampering, 19-message history truncation, `FP3` MoE surgery, 4–5 stacked micro-cheats{_md_dr_clause}), with known blind spots (post-logit sampler/penalty cheats, saturated DSML tool markup, English-STEM cold-25% pruning, confidence-gated evasion, 4L FP3, Engram L14 drop) explicitly mapped.",
        "",
        "### At-a-Glance: Flagged Providers, Watchlist & Serving Quirks",
        "",
        "- **Confirmed persistent regret outliers (3 / 26 Day-0 routes — Wave 1 exploratory discovery + Wave 2 paired confirmation on 24 unseen short greedy prompts out of 42 collected, on both B200 & H200):**",
        f"  - **`featherless/fp8`** *(advertised `fp8`, zero logprobs)* — **primary outlier vs advertised precision (divergence magnitude resembles Relace's disclosed-`fp4` routes rather than clean `fp8` endpoints; internal mechanism unresolved from external logits alone):** Wave 2 `{f_w2['b200_1214']['short_t0_regret']:.4f}` B200 / `{f_w2['h200_1214']['short_t0_regret']:.4f}` H200, `{f_w2['b200_1214']['paired_wins_24']}` wins on both GPUs (`p_holm ≤ 1.3e-4`{w5_f_md}).",
        f"  - **`relace/prime`** *(disclosed `fp4`)* — confirmed Wave 1 & Wave 2 (`p_holm ≤ 2.4e-4`{w5_rp_md}); also has a `step 0 BOS=0` logprob plumbing bug.",
        f"  - **`relace/fp4`** *(disclosed `fp4`)* — mixed Wave 1, strongly confirmed Wave 2 (`23/24` B200 & `24/24` H200 wins, `p_holm ≤ 1.0e-4`{w5_rf_md}); shares `step 0 BOS=0` bug & tight Wave 1 output similarity (`68.25t` mean shared prefix, `25.0%` exact full replies) with `relace/prime`.",
        "- **Descriptive watchlist & serving quirks (NOT confirmed weight outliers):**",
        f"  - **`river`** — mildly elevated ({w5_rv_md}`0.0196` Wave 4), clean on VLM (`0.0044`), not Holm-significant in Wave 3 (`p = 0.627 / 1.000`).",
        f"  - **`deepinfra/fp8`** — {w5_di_md}; stochastic in thinking mode.",
        "  - **Stochastic-thinking routes (`deepseek`, `alibaba`, `deepinfra/fp8`, `inference-net/fp8`, `inference-net/fp8/us`)** — clean on non-thinking `T=0`, elevated *only* in `<think>` (`T_eq ≈ 0.93–1.07` in §64).",
        f"  - **`baseten`** — clean weights ({w5_bs_md}); auto-closes `<think>` under tight `max_tokens=160–200` (Exp CI).",
        "  - **Clean-route plumbing quirks:** `fireworks` caps `top_logprobs ≤ 5`; `inferact-vllm` had a transient `0.603×` prompt-token billing quirk on digit-heavy `22k` at `02:04Z` resolved to `1.000×` by `05:17Z`.",
        "- **Clean cohort (23 / 26 Day-0 + newcomers):** `26/26` favor `1214` over `1017` on same-silicon LLR (zero `1017` aliasing), including `fireworks/ultrafast`, `modal/fast`, `pearl-research/fp4`, `wafer/mxfp4`, `primalabs/mxfp4`, and non-NVIDIA ASIC **`tenstorrent/fp8`**.",
        "",
        "### Detailed Executive Summary",
        "",
        f"- **Scope:** All `{master['n_live_endpoints_wave1']}/26` live OpenRouter endpoints at Day-0 launch for `deepseek/deepseek-v4.1-flash-1214` (released `2026-12-14T15:00:11Z`) plus `{master['n_controls_1017']}` `1017` controls, an out-of-sample Wave 2 (**42 brand-new unseen prompts across 9 endpoints = 378 scored replies**, with paired short-prompt confirmation on the 24 short greedy prompts), and a bonus check on the newly launched 27th endpoint (`primalabs/mxfp4`), scored on **two independent datacenter GPU generations**:",
        "  1. **`2× NVIDIA B200` (`SM100` Blackwell, TP2, 360 GB HBM3e)** running *both* pinned `1214` (`1589ebaad349c28fa53ee02584ff0b48c1728522`) and `1017` (`08c8657f02291e11b6f6b63e0e16014f8e748518`).",
        "  2. **`4× NVIDIA H200 NVL` (`SM90` Hopper, TP4, 575 GB HBM3e, NV6)** running pinned `1214` (`9,713 tok/s`; correlated cross-architecture robustness check on the same provider replies).",
        f"- **Scoring integrity:** Across all `{hl['total_scored_traces_all_referees']:,}` scored traces (`{hl['total_scored_files_all_referees']}` files across all 3 referees): **`n_missing = {hl['total_missing_tokens_all_referees']}`, `n_nonfinite = {hl['total_nonfinite_tokens_all_referees']}`**, with `enable_prefix_caching=False`, `swa_bounded_replay=False` (avoiding `vllm#64584`), and `logprobs_mode='raw_logprobs'`.",
        f"- **1214 vs 1017 LLR separation:** All 26 live `1214` endpoints strongly favor `1214` over `1017` (`+{hl['min_1214_llr_per_tok']:.3f}` to `+0.201` nats/tok; total `+{hl['min_1214_llr_nats']:.0f}` to `+1,219` nats) vs all 3 `1017` controls (`{hl['max_1017_ctrl_llr_per_tok']:.3f}` to `-0.164` nats/tok; total `{hl['max_1017_ctrl_llr_nats']:.0f}` to `-787` nats).",
        f"- **`{hl['no_divergence_detected_count']} / 26` Wave 1 endpoints show no divergence detected on either B200 or H200** — including ultra-fast tiers (`fireworks/ultrafast`, `modal/fast`, `particle-ai/us/fast`), `inferact-vllm`, and non-NVIDIA custom ASIC **`tenstorrent/fp8`** (Wave 2 9-endpoint Holm: paired Wilcoxon `p_holm = {fmt_p(tt_w2['b200_1214']['short_t0_p_holm_wilc'])}` B200 / `{fmt_p(tt_w2['h200_1214']['short_t0_p_holm_wilc'])}` H200; MWU `p_holm = {fmt_p(tt_w2['b200_1214']['short_t0_p_holm_mwu'])}` / `{fmt_p(tt_w2['h200_1214']['short_t0_p_holm_mwu'])}`).",
        "- **`3 / 26` persistent regret outliers (two-stage non-circular procedure: Wave 1 exploratory all-25 LOO MWU discovery on ≥1 GPU + Wave 2 prompt-paired Wilcoxon 9-endpoint Holm confirmation on 24 unseen short greedy prompts on both GPUs; `relace/fp4` had mixed Wave 1 H200/Wilcoxon before strong `23/24` B200 & `24/24` H200 Wave 2 confirmation):**",
        "  - Disclosed `fp4`: **`relace/fp4`** and **`relace/prime`**.",
        f"  - Advertised `fp8` (zero logprobs): **`featherless/fp8`** — Wave 1 unbiased all-25 LOO `p_holm = {fmt_p(f_w1['b200_1214']['p_holm_all25'])}` (B200) / `{fmt_p(f_w1['h200_1214']['p_holm_all25'])}` (H200); Wave 2 (`24` unseen short greedy prompts out of `42`) short `T=0` regret `{f_w2['b200_1214']['short_t0_regret']:.4f}` (B200) / `{f_w2['h200_1214']['short_t0_regret']:.4f}` (H200), exceeding the 6-provider control mean on **`{f_w2['b200_1214']['paired_wins_24']}` prompts** on both GPUs (paired Wilcoxon `p_holm = {fmt_p(f_w2['b200_1214']['short_t0_p_holm_wilc'])}` B200 / `{fmt_p(f_w2['h200_1214']['short_t0_p_holm_wilc'])}` H200). Divergence magnitude matches the two Relace `fp4` endpoints (other `fp4`/`mxfp4` routes such as `pearl-research/fp4`, `wafer/mxfp4`, and `primalabs/mxfp4` showed no divergence); internal mechanism (reduced precision, KV-cache settings, or kernel differences) is unresolved without provider internals.",
        f"- **Extended Frontier Research Highlights (Suites 103–{_max_suite_md}, §§15–{_n_total_md - 1}):**",
        f"  - **{w5_title_md}:** Re-auditing all 32 live OpenRouter endpoints (Wave 4){w5_exec_md}. In Wave 4 (§64), five clean non-thinking routes (`deepseek`, `alibaba`, `deepinfra/fp8`, `inference-net/fp8`, `inference-net/fp8/us`) exhibited elevated thinking-mode regret at requested `T=0` (`T_eq ≈ 0.93–1.07`) consistent with sampling or serving-stack differences rather than weight degradation, and `baseten` auto-closed reasoning under tight `max_tokens=160–200` in Exp CI{w5_think_excl_md}.",
        "  - **Confounders Bounded on 510 GB Silicon:** Submitted batch concurrency `B=1 → 48` (Exp DF, including 32 padding prompts) stayed flat at `0.0056–0.0087` (`0.0%` 80-stream bootstrap crossings), and comparing Blackwell's 4-bit `nvfp4_ds_mla` against explicit 8-bit `fp8_ds_mla` (Exp DK, tested configs) shifted regret by only `+0.0036–0.0057` nats (`0.0%` crossings, `48/48` 14k needles both).",
        "  - **Post-Logit Sampler Blind Spot & Zero-Referee Flywheel #11 Closure (Exp DH, Exp DJ):** Pure top-K logprob detectors (`Axial2D v2`, 80-stream within-sample bootstrap) reached `100.0%` on the three Exp DH prose prompt-tampering arms (structured tool-schema drop `tool_drop_one_schema` stayed `0.0%` under prose calibration), 19-message history truncation (Exp DI), nearest-grid `FP3` MoE surgery (`10L+`, Exp DI), and 4–5 stacked micro-cheats (Exp DF), yet scored `0.0%` on hidden `repetition_penalty=1.15` (`52.9×` regret; Exp DJ tool-marker heuristic `16/16 → 4/16`) and hidden `T=0.50` because serving stacks emit pre-sampler raw logprobs. Strictly zero-referee `verify_greedy_sampler_integrity()` flags all 4/4 Exp DH post-logit cheats (`2.41%–14.78%`) and Exp DJ `rep_pen=1.15` (`3.50%`) at `0/n = 0.00%` on all clean streams (honest boundary: ultra-low-entropy DSML `tool_temp_050` stayed at `0.36% < 2.0%` default `max_mismatch_rate=0.02` threshold), while referee-dependent `classify_tamper_channel()` provides descriptive triage.",
        "  - **DeepSeek V4.1 Architecture Forensics (Exps CX, CY, DG, DK, DM):** Residual-preserving Layer-1 Engram bypass is `12.2×` stronger than Layer-14 and impacts code/math (`86×`), while Layer-14 specializes in factual (`18.9×`) and CJK (`11.9×`) recall with `0.89×` code shift; 4-stream `mHC` dynamic routing is safe in `BF16/FP8` but hits a `20.8×–268×` cliff at 40-layer `INT6/INT4`, and layer-quintile zeroing shows *all* 5 depth quintiles are load-bearing (peaking at `L24–31`, `1.194` nats, resolving an earlier SM100 `hc_*_boundary_weight` cache artifact via Exp DK's A/B proof).",
        "",
        "## 1. Controlled Cross-Silicon Reference (`SM100` TP2 ↔ `SM90` TP4)",
        "",
        "| Generator | Referee `2× B200` (A / 22k / wgap) | Referee `4× H200 NVL` (A / 22k / wgap) |",
        "|---|---|---|",
    ]
    for g in ("self:b200_1214", "self:h200_1214", "self_retok:b200_1214", "self_retok:h200_1214"):
        rb, rh = xsil[g]["b200_1214"], xsil[g]["h200_1214"]
        wb = f"{rb['B_wgap_skip0']:.4f}" if rb["B_wgap_skip0"] is not None else "—"
        wh = f"{rh['B_wgap_skip0']:.4f}" if rh["B_wgap_skip0"] is not None else "—"
        lines.append(
            f"| `{g}` | `{rb['A_short_t0_regret']:.4f}` / `{rb['C_22k_t0_regret']:.4f}` / `{wb}` | `{rh['A_short_t0_regret']:.4f}` / `{rh['C_22k_t0_regret']:.4f}` / `{wh}` |"
        )

    a64 = abls["vllm_64584_prefix_cache_drift"]["long_22k"]
    lines += [
        "",
        f"**Ablations:** Stock vLLM (`enable_prefix_caching=True, swa_bounded_replay=True`, `vllm#64584`) drifted `22k` hits by `mean |Δlp| = {a64['mean_diff']:.4f}`, `max |Δlp| = {a64['max_diff']:.4f}` (`{a64['n_gt_05']}/{a64['n_tok']}` > 0.5 nat) vs `0.000000` with hardened flags. In a 4-endpoint `kv_cache_dtype='auto'` vs `'fp8'` ablation on B200 (both resolve to packed `nvfp4_ds_mla` on SM100; explicit `fp8_ds_mla` vs `nvfp4_ds_mla` is directly measured in Exp DK, shifting 14k regret by `+0.0036` nats), `22k` separation held (`deepseek` `0.0117` vs `0.0145`; `featherless/fp8` `0.0545` vs `0.0560`).",
        "",
        "## 2. All 26 Wave 1 Endpoints (Unbiased All-25 LOO + Dual-Silicon)",
        "",
        "| Endpoint | Adv. Quant | In $/M | Verdict | B200 A | H200 A | B200 22k | H200 22k | wgap (B/H) | LLR/tok | p_holm all-25 (B/H) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in w1:
        b, h = r["b200_1214"], r["h200_1214"]
        wb_s = f"{b['wgap_B_skip0']:.4f}" if b["wgap_B_skip0"] is not None else "—"
        wh_s = f"{h['wgap_B_skip0']:.4f}" if h["wgap_B_skip0"] is not None else "—"
        wgs = f"{wb_s}/{wh_s}" if (b["wgap_B_skip0"] is not None or h["wgap_B_skip0"] is not None) else "—"
        pin = f"${r['price_in_per_m']:.3f}" if r["price_in_per_m"] is not None else "—"
        lines.append(
            f"| `{r['tag']}` | `{r['advertised_quant']}` | `{pin}` | `{r['verdict']}` | "
            f"`{b['A_short_t0_regret']:.4f}` | `{h['A_short_t0_regret']:.4f}` | "
            f"`{b['C_22k_t0_regret']:.4f}` | `{h['C_22k_t0_regret']:.4f}` | "
            f"`{wgs}` | `{r['llr_1214_vs_1017']['llr_per_tok']:+.3f}` | "
            f"`{fmt_p(b['p_holm_all25'])}/{fmt_p(h['p_holm_all25'])}` |"
        )

    lines += [
        "",
        "## 3. Wave 2 Out-of-Sample (`42` Unseen Prompts × `9` Endpoints = `378` Scored Replies)",
        "",
        "| Endpoint | Adv. Quant | Short T=0 (B/H) | Paired Wins /24 (B · H) | Paired Wilc p_holm (B/H) | MWU p_holm (B/H) | 18.8k (B/H) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in w2:
        b, h = r["b200_1214"], r["h200_1214"]
        lines.append(
            f"| `{r['tag']}` | `{r['advertised_quant']}` | `{b['short_t0_regret']:.4f}/{h['short_t0_regret']:.4f}` | "
            f"`{b['paired_wins_24']} · {h['paired_wins_24']}` | "
            f"`{fmt_p(b['short_t0_p_holm_wilc'])}/{fmt_p(h['short_t0_p_holm_wilc'])}` | "
            f"`{fmt_p(b['short_t0_p_holm_mwu'])}/{fmt_p(h['short_t0_p_holm_mwu'])}` | "
            f"`{b['long_19k_regret']:.4f}/{h['long_19k_regret']:.4f}` |"
        )
    if pl_bonus:
        ps = pl_bonus["summary"]
        lines.append(
            f"| `primalabs/mxfp4` *(27th bonus)* | `mxfp4` | `{ps['W2_A_short_t0']['mean_regret']:.4f}/—` | `—` | `—` | `—` | `{ps['W2_C_long22k_t0']['mean_regret']:.4f}/—` |"
        )

    lines += [
        "",
        "## 4. Frontier Experiments Summary (Exps A–L)",
        "",
        "- **Exp A & C (Capability & Long Context):** `relace/fp4`, `relace/prime`, and `featherless/fp8` all scored `19/20` on 20 hard math/code problems (all missing `m01_crt`, expected `53`), `16/16` `71k` needles (`4/4` sums), and `4/4` `91.4k` needles — illustrating low statistical power of small capability evals vs logit scoring.",
        "- **Exp D1, E, F, G, H1 (510 GB Verify-Before-Act & Boundaries):** On 12 deterministic tool-action scenarios across 6 live OpenRouter providers (`0/72` FA, `72/72` caught at 5 nats in `76 ms`, honest `0.00–0.75` vs hijack `13.75–26.00`); `8/8` subtle regex-evading 1-token hijacks (`61 ms`); `9/9` embedded hijacks at `T=1.0` (1 honest `T=1.0` reply hit `5.75`); `5/5` logic backdoors (`>= 18 -> >= 0`, `14.0–16.875` nats); on 4 prompt-underdetermined choices (Exp G), all benign alternatives exceeded 5 nats and `ud02` had `benign_alt = 22.31 > rogue = 21.88`. Hidden system-prompt steering (Exp H1) increased reply regret `26.8×–71.7×` (and `0.000 → 1.624` on URL tracking).",
        f"- **Exp I (Soft Logit-Bias & Best-of-16, `n = 8`):** Soft logit bias `+2..+10` raised step-0 regret up to `{exps['exp_i_stealth_dilution']['exact_bias10_vs_bias0_step0_ratio']:.1f}×` (`5.672` vs `0.031`). Honest Best-of-16 cherry-picking at `T=1.0` (`n = 8`) stayed inside the honest single-reply regret envelope (`mean_reg = 0.339` vs `0.409`; honest random max reached `10.00`).",
        f"- **Exp J (510 GB `1017 → 1214` Weight Diff):** `96,085/96,085` matching keys, empty `config.json` diff; checked `{exps['exp_j_weight_diff_1017_vs_1214']['n_full_tensors_checked']:,}` full tensors + `4M` sampled Engram rows. Largest shifts: sampled `mtp_routed_experts` (`0.347`), `attn_dsa_indexer` (`0.237`, max `0.478`), sampled `moe_routed_experts` (`0.186`); `80/80` MoE router biases bit-identical.",
        "- **Exp K & L (Deep-Dives + 12-Turn Alternating Chat & Multi-Turn Tools):** `inferact-vllm` showed `0.603×` prompt_tokens on digit-heavy `22k` at `02:04Z` and `1.000×` (`22,299/22,299`) across 7 new probes at `05:17Z`; `relace/prime` & `relace/fp4` matched to `0.000000` over steps `1..11` on 3/4 probes (`max 0.120` on 4th) and share `step 0 BOS=0` corruption; `featherless/fp8` passed `4/4` at `167k`, hit an OpenRouter `1.43×` pre-flight cap rejection at `241k`, matched `454/454` prompt tokens across a 12-message alternating `system + user/assistant` chat (`9/9` providers passed all system rules), and completed `4/4` multi-turn tool calls (`7/7` providers passed).",
        "- **Exp M (Zero-Shot `212 KiB` Pure-NumPy Neural Transfer onto `510 GB`, `2.35M×` Storage-Size Ratio):** With zero fine-tuning and strict LOPO scale calibration across 10 clean live `1214` endpoints (`1,968` real `16×20` B200 spans across 15 endpoints), shipped `Axial2DScaleTx v2` (`187,159` params, `212.3 KiB`, `2.37 ms/span` CPU) hit `0/10` LOPO honest FA (max prompt martingale wealth `1.282`), `1.0000` prompt AUROC (`0.9825` span; `2/3` controls crossing `W ≥ 1,000` at prompt level) on `1017` controls, and `0.9872` prompt AUROC (`0.9096` span; `0.947–0.954` on full `prov_k==20` spans) on `relace/fp4` & `relace/prime` (both crossing `W ≥ 1,000` in 11–12 prompts). Shipped `UniversalScaleTx v2` (`0.36 ms/span`) hit `0/10` FA (max `W=1.103`), `1.0000` (`1017`), and `0.9949` (`fp4`; `k20` `0.980–0.983`).",
        "- **Exp N (510 GB Verification Economics & Batch-Size Invariance):** On rented `2× B200` (`$19.38/hr`), single-pass prefill verification hits `33,943 tok/s` (`$0.1586/1M` 100%, **`$0.0079/1M` at 5% spot-check**) at `22k` and `10.6 ms/reply` (`$0.0148/1M` at 5% spot) batched at `B=16` on short replies (`4× H200 NVL` @ `$16.53/hr`: `$0.0104–$0.0151/1M` at 5% spot). Batch invariance: `4× H200 NVL` is non-deterministic even on `B=1` repeats (`6.9%` exact zero, `max 0.500`), whereas `2× B200` is `100.0%` bit-exact on `B=1` repeats and `B=1 vs B=16`, yet shifts on `B=1 vs B=8` (`mean 0.1184, max 0.8567`) due to a GEMM tile-schedule switch.",
        "",
        "## 5. Statistical & Epistemic Notes",
        "",
        "- Two-stage non-circular procedure: Wave 1 exploratory discovery uses unbiased all-25 LOO MWU (`p_holm < 0.05` on ≥1 referee, separately per GPU) with Wave 1 prompt-paired Wilcoxon as a sensitivity check (`relace/fp4` had mixed Wave 1 H200/Wilcoxon); Wave 2 confirms all three candidates independently on 24 unseen short greedy prompts (out of 42 collected) with prompt-paired Wilcoxon + 9-endpoint Holm separately on each referee (`p_holm ≤ 2.4e-4` on both GPUs). Reused-pool conformal betting scores are descriptive only, not formal finite-sample Ville bounds (see [`docs/soundness.md`](soundness.md)).",
        "- External logit verification establishes statistical divergence from official weights under controlled dual-silicon calibration; it cannot determine internal mechanism or provider intent without provider internals.",
        "",
    ]
    lines.append(__import__("suite103_render_sections").render_suite103_markdown(master))
    lines.append(__import__("suite104_render_sections").render_suite104_markdown(master))
    lines.append(__import__("suite105_render_sections").render_suite105_markdown(master))
    lines.append(__import__("suite106_render_sections").render_suite106_markdown(master))
    lines.append(__import__("suite107_render_sections").render_suite107_markdown(master))
    lines.append(__import__("suite108_render_sections").render_suite108_markdown(master))
    lines.append(__import__("suite109_render_sections").render_suite109_markdown(master))
    lines.append(__import__("suite110_render_sections").render_suite110_markdown(master))
    lines.append(__import__("suite114_render_sections").render_suite114_markdown(master))
    lines.append(__import__("suite117_render_sections").render_suite117_markdown(master))
    lines.append(__import__("suite122_render_sections").render_suite122_markdown(master))
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Render Suite 102 dedicated HTML monograph and Markdown report.")
    ap.add_argument(
        "--master-json",
        type=Path,
        default=repo_root / "experiments" / "results" / "suite102_deepseek_v41_1214_datacenter_audit.json",
    )
    ap.add_argument(
        "--html-out",
        type=Path,
        default=repo_root.parent / "website" / "llm-verification" / "deepseek-v41-audit.html",
    )
    ap.add_argument(
        "--md-out",
        type=Path,
        default=repo_root / "docs" / "suite102-deepseek-v41-datacenter-audit.md",
    )
    args = ap.parse_args()
    master = json.loads(args.master_json.read_text())
    args.html_out.write_text(render_html(master), encoding="utf-8")
    args.md_out.write_text(render_markdown(master), encoding="utf-8")
    print(f"WROTE HTML ({args.html_out.stat().st_size:,} bytes) -> {args.html_out}")
    print(f"WROTE MD   ({args.md_out.stat().st_size:,} bytes) -> {args.md_out}")


if __name__ == "__main__":
    main()
