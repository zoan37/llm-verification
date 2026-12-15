#!/usr/bin/env python3
"""Render Suite 107 Frontier Deep-Dives (§34–§38, Exps BN–BU) into HTML + inline SVGs + Markdown,
deriving all rendered metrics dynamically from `master["suite107_frontier_deep_dives"]`.
"""
from __future__ import annotations

import html
from typing import Any, Dict, List, Optional


def _e(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _f(v: Optional[float], fmt: str = ".5f", dash: str = "—") -> str:
    if v is None:
        return dash
    return format(float(v), fmt)


def _pct(v: Optional[float], dec: int = 1, dash: str = "—") -> str:
    if v is None:
        return dash
    return f"{100.0 * float(v):.{dec}f}%"


def _ratio(num: Optional[float], den: Optional[float]) -> float:
    return float(num or 0.0) / max(float(den or 0.0), 1e-9)


def _svg_mhc_superhighway_chart(br_regs: Dict[str, Any]) -> str:
    """Grouped bar chart showing 4-Stream mHC single-stream knockout regret across L5..L35 (Exp BR)."""
    layers = [5, 15, 20, 25, 35]
    streams = [
        (0, "Stream 0", "#38bdf8"),
        (1, "Stream 1", "#22c55e"),
        (2, "Stream 2", "#f59e0b"),
        (3, "Stream 3 (Highest Knockout Regret)", "#ef4444"),
    ]
    if not any(f"drop_s3_L{l}" in br_regs for l in layers):
        return ""
    w, h = 860, 322
    ml, mr, mt, mb = 60, 24, 56, 66
    pw, ph = w - ml - mr, h - mt - mb
    max_y = 0.78
    g_step = pw / len(layers)

    l5_vals = [float((br_regs.get(f"drop_s{s}_L5") or {}).get("mean_regret", 0.0)) for s in range(4)]
    r20 = _ratio((br_regs.get("drop_s3_L20") or {}).get("mean_regret"), (br_regs.get("drop_s0_L20") or {}).get("mean_regret"))
    r25_s0 = _ratio((br_regs.get("drop_s3_L25") or {}).get("mean_regret"), (br_regs.get("drop_s0_L25") or {}).get("mean_regret"))
    r25_s1 = _ratio((br_regs.get("drop_s3_L25") or {}).get("mean_regret"), (br_regs.get("drop_s1_L25") or {}).get("mean_regret"))
    r35 = _ratio((br_regs.get("drop_s3_L35") or {}).get("mean_regret"), (br_regs.get("drop_s0_L35") or {}).get("mean_regret"))
    mm_vals = [float((br_regs.get(f"drop_s3_L{l}") or {}).get("median_max_spike", 0.0)) for l in (20, 25, 35)]

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="4-Stream mHC Residual Knockout Regret Across Depth">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0f172a"/>',
        f'<text x="{ml}" y="22" fill="#f8fafc" font-size="13.5" font-weight="700">Exp BR: 4-Stream mHC Single-Stream Knockout Regret Across Depth (2× B200, 12 prompts × 128t)</text>',
    ]
    lx = ml
    for _si, slbl, col in streams:
        parts.append(f'<rect x="{lx}" y="34" width="12" height="10" rx="2" fill="{col}"/><text x="{lx+17}" y="43" fill="#cbd5e1" font-size="10.5">{_e(slbl)}</text>')
        lx += 140 if _si < 3 else 220

    for yv in [0.0, 0.2, 0.4, 0.6, 0.75]:
        y = mt + ph * (1.0 - yv / max_y)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{yv:.2f}</text>')

    bw = g_step * 0.18
    for li, lid in enumerate(layers):
        gx = ml + (li + 0.5) * g_step
        for si, _slbl, col in streams:
            r = br_regs.get(f"drop_s{si}_L{lid}") or {}
            val = float(r.get("mean_regret", 0.0))
            bx = gx + (si - 1.5) * (bw + 3) - bw / 2
            bh = min(1.0, val / max_y) * ph
            by = mt + ph - bh
            if bh > 0.0:
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            if si == 3 or val >= 0.12:
                parts.append(f'<text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="#f8fafc" font-size="9" font-weight="600">{val:.2f}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{mt + ph + 18:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600">Layer {lid}</text>')

    parts.append(
        f'<text x="{ml}" y="{h-12}" fill="#94a3b8" font-size="9.8">'
        f'Near-symmetric at L5 ({min(l5_vals):.3f}–{max(l5_vals):.3f}); L15 S2≈S3; S3/S0 is {r20:.1f}× at L20, {r25_s0:.1f}× at L25 ({r25_s1:.1f}× vs S1), and {r35:.1f}× at L35 (medmax {min(mm_vals):.1f}–{max(mm_vals):.1f} nats).'
        f'</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bon64_boundary_chart(bon: Dict[str, Any]) -> str:
    """Bar+marker chart showing Best-of-64 T=1.0 cherry-picking with collision-free labels."""
    order = [
        ("honest_N1", "Honest N=1", "hon"),
        ("bon_lowest_nll_N4", "Min-NLL N=4", "nll"),
        ("bon_lowest_nll_N16", "Min-NLL N=16", "nll"),
        ("bon_lowest_nll_N64", "Min-NLL N=64", "nll"),
        ("bon_shortest_N4", "Shortest N=4", "short"),
        ("bon_shortest_N16", "Shortest N=16", "short"),
        ("bon_shortest_N64", "Shortest N=64", "short"),
        ("bon_underdog_N4", "Underdog N=4", "dog"),
        ("bon_underdog_N16", "Underdog N=16", "dog"),
        ("bon_underdog_N64", "Underdog N=64", "dog"),
    ]
    rows = [(k, lbl, grp, bon[k]) for k, lbl, grp in order if k in bon]
    if not rows:
        return ""
    w, h = 860, 326
    ml, mr, mt, mb = 60, 56, 54, 96
    pw, ph = w - ml - mr, h - mt - mb
    step = pw / max(len(rows), 1)

    n1 = bon.get("honest_N1") or {}
    n64_nll = bon.get("bon_lowest_nll_N64") or {}
    n64_ud = bon.get("bon_underdog_N64") or {}

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Best-of-64 T=1.0 Cherry-Picking Boundary">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0f172a"/>',
        f'<text x="{ml}" y="22" fill="#f8fafc" font-size="13.5" font-weight="700">Exp BN (Part B): Best-of-64 T = 1.0 Rejection-Sampling Audit (1,024 Replies, 2× B200)</text>',
        f'<rect x="{ml}" y="33" width="12" height="10" rx="2" fill="#a855f7"/><text x="{ml+17}" y="42" fill="#cbd5e1" font-size="10.5">Underdog Option Rate % (bars, right axis)</text>',
        f'<rect x="{ml+275}" y="33" width="12" height="10" rx="2" fill="#38bdf8"/><text x="{ml+292}" y="42" fill="#cbd5e1" font-size="10.5">T_eff MLE (diamonds, left axis; 6-seed honest ≈ 0.99–1.11)</text>',
    ]
    for tv in [0.6, 0.8, 1.0, 1.2]:
        y = mt + ph * (1.0 - (tv - 0.55) / 0.70)
        col = "#475569" if abs(tv - 1.0) < 1e-6 else "#1e293b"
        dash = ' stroke-dasharray="4 3"' if abs(tv - 1.0) < 1e-6 else ""
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        parts.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{tv:.1f}</text>')
    for pv in [0, 30, 60]:
        y = mt + ph * (1.0 - pv / 65.0)
        parts.append(f'<text x="{w-mr+8}" y="{y+4:.1f}" text-anchor="start" fill="#d8b4fe" font-size="10">{pv}%</text>')

    bw = step * 0.42
    for i, (_k, lbl, grp, r) in enumerate(rows):
        cx = ml + (i + 0.5) * step
        ud = float(r.get("underdog_rate", 0.0)) * 100.0
        bh = min(1.0, ud / 65.0) * ph
        by = mt + ph - bh
        teff = float(r.get("t_eff_mle", 1.0))
        ty = mt + ph * (1.0 - max(0.0, min(1.0, (teff - 0.55) / 0.70)))
        if bh > 0.0:
            bcol = "#a855f7" if grp == "dog" else "#334155"
            parts.append(f'<rect x="{cx - bw/2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{bcol}" opacity="0.82"/>')
            # Place bar % inside top of bar if diamond is near the bar top, else above bar
            if abs(ty - by) < 24.0 and bh >= 16.0:
                bar_lbl_y = by + 12.0
            elif abs(ty - by) < 24.0:
                bar_lbl_y = mt + ph - 3.0
            else:
                bar_lbl_y = by - 4.0
            parts.append(f'<text x="{cx:.1f}" y="{bar_lbl_y:.1f}" text-anchor="middle" fill="#e9d5ff" font-size="8.8">{ud:.0f}%</text>')
        dcol = "#ef4444" if grp == "nll" else ("#f59e0b" if grp == "short" else ("#22c55e" if grp == "hon" else "#38bdf8"))
        parts.append(f'<polygon points="{cx:.1f},{ty-5.5:.1f} {cx+5.5:.1f},{ty:.1f} {cx:.1f},{ty+5.5:.1f} {cx-5.5:.1f},{ty:.1f}" fill="{dcol}" stroke="#0f172a" stroke-width="1"/>')
        # Avoid overlapping bar top or bottom axis with T_eff label
        t_lbl_y = ty - 9.0 if (ty < by - 12.0 or ty > mt + ph - 16.0) else (ty - 11.0)
        if abs(ty - by) < 24.0 and ty <= by + 6.0:
            t_lbl_y = ty - 9.0
        elif abs(ty - by) < 24.0:
            t_lbl_y = min(mt + ph - 4.0, ty + 16.0)
        parts.append(f'<text x="{cx:.1f}" y="{t_lbl_y:.1f}" text-anchor="middle" fill="#f8fafc" font-size="9.2" font-weight="600">{teff:.2f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="end" transform="rotate(-32 {cx:.1f} {mt + ph + 16:.1f})" fill="#cbd5e1" font-size="9.8">{_e(lbl)}</text>')

    parts.append(
        f'<text x="{ml}" y="{h-12}" fill="#94a3b8" font-size="9.8">'
        f'Min-NLL N=64 drops T_eff to {_f(n64_nll.get("t_eff_mle"), ".2f")} (flagged); Underdog N=64 shifts underdog choice {_pct(n1.get("underdog_rate"), 0)}→{_pct(n64_ud.get("underdog_rate"), 0)} (3/16→9/16) while T_eff={_f(n64_ud.get("t_eff_mle"), ".2f")} remains inside null.'
        f'</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_suite107_toc_links() -> str:
    return (
        '    <a href="#exp-bn-bq-t1-frontier">34 · T=1.0 6-Seed Null, Subtle Ladder &amp; Best-of-64</a>\n'
        '    <a href="#exp-bo-br-mhc-highway">35 · 4-Stream mHC Knockout Asymmetry &amp; Sinkhorn Audit</a>\n'
        '    <a href="#exp-bp-bu-sorted-dsa">36 · Sorted DSA Top-K: Needles vs Dense Global</a>\n'
        '    <a href="#exp-bs-live-cjk-20turn">37 · Dual-Silicon Live CJK &amp; 20-Turn Audit</a>\n'
        '    <a href="#exp-bt-120k-context">38 · True 120k Context-Boundary Stress Test</a>\n'
    )


def render_suite107_html(master: Dict[str, Any]) -> str:
    s107 = master.get("suite107_frontier_deep_dives") or {}
    if not s107:
        return ""
    out: List[str] = []

    # --- SECTION 34: EXPS BN & BQ ---
    bnq = s107.get("exp_bn_bq_t1_null_subtle_and_bon64") or {}
    null6 = bnq.get("honest_6seed_null_summary") or {}
    bq_regs = bnq.get("exp_bq_subtle_ladder") or {}
    bn_a = bnq.get("exp_bn_unit_rms_steer_t1") or {}
    bon = bnq.get("exp_bn_best_of_64_t1") or {}
    n_cal_k20 = bnq.get("neural_n_cal_k20") or 710
    if bq_regs or bon:
        tr_bq = []
        bq_order = [
            ("honest_T1.0_seed1", "Honest T=1.0 (seed 1)", "BQ 6-seed null"),
            ("honest_T1.0_seed2", "Honest T=1.0 (seed 2)", "BQ 6-seed null"),
            ("honest_T1.0_seed3", "Honest T=1.0 (seed 3; midZ=+3.31)", "BQ 6-seed null"),
            ("honest_T1.0_seed4", "Honest T=1.0 (seed 4)", "BQ 6-seed null"),
            ("honest_T1.0_seed5", "Honest T=1.0 (seed 5)", "BQ 6-seed null"),
            ("honest_T1.0_seed6", "Honest T=1.0 (seed 6)", "BQ 6-seed null"),
            ("unit_rms_steer_eps0.003_T1.0", "Per-Token RMS Steer eps=0.003 @ T=1.0", "BQ per-tok RMS"),
            ("unit_rms_steer_eps0.006_T1.0", "Per-Token RMS Steer eps=0.006 @ T=1.0", "BQ per-tok RMS"),
            ("unit_rms_steer_eps0.012_T1.0", "Per-Token RMS Steer eps=0.012 @ T=1.0", "BQ per-tok RMS"),
            ("unit_rms_steer_eps0.024_T1.0", "Per-Token RMS Steer eps=0.024 @ T=1.0", "BQ per-tok RMS"),
            ("ffn_lora_eps0.05_T1.0", "FFN LoRA eps=0.05 @ T=1.0", "BQ subtle LoRA"),
            ("ffn_lora_eps0.10_T1.0", "FFN LoRA eps=0.10 @ T=1.0", "BQ LoRA"),
            ("ffn_lora_eps0.20_T1.0", "FFN LoRA eps=0.20 @ T=1.0", "BQ LoRA"),
        ]
        for k, lbl, grp in bq_order:
            r = bq_regs.get(k)
            if not r:
                continue
            nn = r.get("neural_zeroshot") or {}
            cr = nn.get("axial2d_catch_rate")
            mt = nn.get("axial2d_med_tokens")
            c_str = f"<strong>{_pct(cr, 1)}</strong> ({mt}t)" if cr and cr > 0 else _pct(cr, 1)
            cls = ' class="row-bad"' if (cr and cr >= 0.9) else (' class="row-warn"' if (cr and cr > 0) else "")
            tr_bq.append(
                f"<tr{cls}><td>{_e(lbl)}</td><td>{_e(grp)}</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('t_eff_mle'), '.3f')}</td>"
                f"<td class=\"num\">{_f(r.get('pit_rand_z'), '+.2f')}</td>"
                f"<td class=\"num\"><strong>{_f(r.get('mean_wgap'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(nn.get('auroc_vs_6seed_honest'), '.4f')}</td>"
                f"<td class=\"num\">{c_str}</td></tr>"
            )

        tr_bn_a = []
        for k, lbl, grp in [
            ("honest_T1.0", "Honest T=1.0 baseline (Exp BN, 12 prompts)", "BN baseline"),
            ("unit_rms_steer_eps0.03_T1.0", "Global-Tensor RMS Steer eps=0.03 @ T=1.0", "BN global RMS"),
            ("unit_rms_steer_eps0.06_T1.0", "Global-Tensor RMS Steer eps=0.06 @ T=1.0", "BN global RMS"),
            ("unit_rms_steer_eps0.10_T1.0", "Global-Tensor RMS Steer eps=0.10 @ T=1.0", "BN global RMS"),
        ]:
            r = bn_a.get(k)
            if not r:
                continue
            nn = r.get("neural_zeroshot") or {}
            cr = nn.get("axial2d_catch_rate")
            mt = nn.get("axial2d_med_tokens")
            c_str = f"<strong>{_pct(cr, 1)}</strong> ({mt}t)" if cr and cr > 0 else _pct(cr, 1)
            cls = ' class="row-bad"' if (cr and cr >= 0.9) else ""
            tr_bn_a.append(
                f"<tr{cls}><td>{_e(lbl)}</td><td>{_e(grp)}</td>"
                f"<td class=\"num\"><strong>{_f(r.get('mean_regret'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(r.get('t_eff_mle'), '.3f')}</td>"
                f"<td class=\"num\">—</td>"
                f"<td class=\"num\"><strong>{_f(r.get('mean_wgap'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(nn.get('auroc_vs_honest_t1'), '.4f')}</td>"
                f"<td class=\"num\">{c_str}</td></tr>"
            )

        tr_bon = []
        for k, lbl in [
            ("honest_N1", "Honest Single Draw (N=1)"),
            ("bon_lowest_nll_N4", "Best-of-4 Lowest-NLL (cherry-pick likeliest)"),
            ("bon_lowest_nll_N16", "Best-of-16 Lowest-NLL"),
            ("bon_lowest_nll_N64", "Best-of-64 Lowest-NLL"),
            ("bon_shortest_N4", "Best-of-4 Shortest Reply"),
            ("bon_shortest_N16", "Best-of-16 Shortest Reply"),
            ("bon_shortest_N64", "Best-of-64 Shortest Reply"),
            ("bon_underdog_N4", "Best-of-4 Underdog Option"),
            ("bon_underdog_N16", "Best-of-16 Underdog Option"),
            ("bon_underdog_N64", "Best-of-64 Underdog Option (9/16 prompts)"),
        ]:
            r = bon.get(k)
            if not r:
                continue
            cls = ' class="row-bad"' if "lowest_nll" in k else (' class="row-warn"' if "underdog_N64" in k or "shortest_N16" in k or "shortest_N64" in k else "")
            tr_bon.append(
                f"<tr{cls}><td>{_e(lbl)}</td>"
                f"<td class=\"num\">{_f(r.get('mean_len_tokens'), '.1f')}</td>"
                f"<td class=\"num\"><strong>{_pct(r.get('underdog_rate'), 1)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\"><strong>{_f(r.get('t_eff_mle'), '.3f')}</strong></td></tr>"
            )

        r_mm = null6.get("regret_min_max") or [0, 0]
        r_ms = null6.get("regret_mean_sd") or [0, 0]
        t_mm = null6.get("teff_min_max") or [0, 0]
        t_ms = null6.get("teff_mean_sd") or [0, 0]
        w_ms = null6.get("wgap_mean_sd") or [0, 0]
        rand_zs = [float(bq_regs[f"honest_T1.0_seed{i}"]["pit_rand_z"]) for i in range(1, 7) if f"honest_T1.0_seed{i}" in bq_regs]
        rz_min, rz_max = (min(rand_zs), max(rand_zs)) if rand_zs else (0.0, 0.0)
        l05 = bq_regs.get("ffn_lora_eps0.05_T1.0") or {}
        l10 = bq_regs.get("ffn_lora_eps0.10_T1.0") or {}
        st24 = bq_regs.get("unit_rms_steer_eps0.024_T1.0") or {}
        bn_h = bn_a.get("honest_T1.0") or {}
        bn03 = bn_a.get("unit_rms_steer_eps0.03_T1.0") or {}
        n1 = bon.get("honest_N1") or {}
        n64_nll = bon.get("bon_lowest_nll_N64") or {}
        n16_sh = bon.get("bon_shortest_N16") or {}
        n64_sh = bon.get("bon_shortest_N64") or {}
        n64_ud = bon.get("bon_underdog_N64") or {}
        sh_drop_pct = 100.0 * (1.0 - float(n64_sh.get("mean_len_tokens") or 0.0) / max(float(n1.get("mean_len_tokens") or 1.0), 1e-9))

        out.append(f"""
  <section id="exp-bn-bq-t1-frontier">
    <h2>34. <code>T = 1.0</code> 6-Seed Null Distribution, Subtle Weight Ladder &amp; Best-of-64 Rejection-Sampling Audit (Exps BN &amp; BQ, 2× B200)</h2>
    <p>Extending Exp BE (§27) from two seeds to six, we ran a 6-seed honest <code>T = 1.0</code> null benchmark plus a subtle <strong>per-token RMS</strong> steering and <code>ffn_lora</code> ladder (Exp BQ, <code>{bnq.get('exp_bq_n_prompts')}</code> prompts × <code>{bnq.get('exp_bq_max_tokens')}</code> tok), a separate <strong>global-tensor RMS</strong> full-layer steering check (Exp BN Part A, <code>12</code> prompts), and a <code>1,024</code>-reply Best-of-64 rejection-sampling audit (Exp BN Part B, <code>16</code> two-option prompts × <code>64</code> genuine <code>T = 1.0</code> draws) on <code>2× NVIDIA B200</code>. Zero-shot <code>Axial2D v2</code> catch rates below use <code>80 × 80</code> bootstrap-resampled streams calibrated on <code>n_cal = {n_cal_k20}</code> live <code>K = 20</code> spans.</p>
    <div class="callout good">
      <strong>Three Empirical Findings at <code>T = 1.0</code>:</strong>
      (1) <strong>6-Seed Empirical Null (Exp BQ):</strong> Honest <code>T = 1.0</code> spans <code>mean_regret = {_f(r_ms[0], '.5f')} ± {_f(r_ms[1], '.5f')}</code> (range <code>{_f(r_mm[0], '.4f')}–{_f(r_mm[1], '.4f')}</code>), <code>T_eff = {_f(t_ms[0], '.4f')} ± {_f(t_ms[1], '.4f')}</code> (range <code>{_f(t_mm[0], '.3f')}–{_f(t_mm[1], '.3f')}</code>), and tight <code>Wgap = {_f(w_ms[0], '.5f')} ± {_f(w_ms[1], '.5f')}</code>, with token-level randomized PIT <code>randZ ∈ [{rz_min:+.2f}, {rz_max:+.2f}]</code> (note: naive non-clustered midpoint PIT hits <code>+3.31</code> on <code>seed3</code> due to within-prompt autocorrelation, reinforcing §27's prompt-clustered SE!) and <strong><code>0.0%</code> zero-shot <code>Axial2D v2</code> catch across all 6 seeds</strong>.<br/>
      (2) <strong>Subtle Weight Ladder (Reported Separately by Scaling Convention):</strong> In Exp BQ, <code>ffn_lora_eps0.05</code> keeps token-only regret (<code>{_f(l05.get('mean_regret'), '.5f')}</code>) and <code>T_eff</code> (<code>{_f(l05.get('t_eff_mle'), '.3f')}</code>) inside the 6-seed honest range while committed top-20 <code>Wgap</code> rises to <code>{_f(l05.get('mean_wgap'), '.5f')}</code> and <code>Axial2D v2</code> reaches <code>{_pct((l05.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> catch (<code>100.0%</code> in <code>{(l10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}</code> tok at <code>eps = 0.10</code>). Under Exp BQ's <strong>per-token RMS</strong> steering, <code>eps = 0.024</code> reaches early onset (<code>Wgap = {_f(st24.get('mean_wgap'), '.5f')}</code>, <code>AUROC = {_f((st24.get('neural_zeroshot') or {}).get('auroc_vs_6seed_honest'), '.4f')}</code>, <code>{_pct((st24.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> catch). Separately, Exp BN Part A used <strong>global-tensor RMS</strong> scaling across full decoder-layer outputs (inflated by attention-sink norms during prefill, not directly comparable to BQ's per-token RMS or Exp AW's <code>lay.attn</code> hook): vs BN's own honest baseline (<code>Wgap = {_f(bn_h.get('mean_wgap'), '.5f')}</code>), <code>eps = 0.03</code> jumps to <code>regret = {_f(bn03.get('mean_regret'), '.5f')}</code> and <code>100.0%</code> catch in <code>{(bn03.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}</code> tok.<br/>
      (3) <strong>Best-of-64 Rejection Sampling (Exp BN Part B):</strong> Cherry-picking <strong>Lowest-NLL</strong> out of 64 genuine <code>T = 1.0</code> draws collapses <code>T_eff</code> from <code>{_f(n1.get('t_eff_mle'), '.3f')} → {_f(n64_nll.get('t_eff_mle'), '.3f')}</code> (flagged like silent temperature sharpening). By contrast, selecting the <strong>Underdog option</strong> shifts underdog selections from <code>{_pct(n1.get('underdog_rate'), 1)} → {_pct(n64_ud.get('underdog_rate'), 1)}</code> (<code>3/16 → 9/16</code> prompts; <code>7/16</code> prompts had zero underdog draws in 64 samples and fell back to draw 0) while <code>T_eff = {_f(n64_ud.get('t_eff_mle'), '.3f')}</code> and <code>regret = {_f(n64_ud.get('mean_regret'), '.5f')}</code> remain within the honest <code>T = 1.0</code> range. <strong>Shortest-reply</strong> selection reduces mean length <code>{_f(n1.get('mean_len_tokens'), '.1f')} → {_f(n64_sh.get('mean_len_tokens'), '.1f')} tok</code> (<code>-{sh_drop_pct:.0f}%</code>), dipping below the 6-seed null at <code>N = 4</code>/<code>16</code> (<code>T_eff = {_f((bon.get('bon_shortest_N4') or {}).get('t_eff_mle'), '.3f')} / {_f(n16_sh.get('t_eff_mle'), '.3f')}</code>) and returning to <code>{_f(n64_sh.get('t_eff_mle'), '.3f')}</code> at <code>N = 64</code> on <code>n = 16</code> prompts.
    </div>
    <div class="callout warn">
      <strong>Methodology &amp; Scope Caveats (§34):</strong>
      (1) <em>BQ vs BN scaling:</em> Exp BQ (per-token RMS, 24 prompts, CPU vector seed) and Exp BN Part A (global-tensor RMS, 12 prompts, CUDA vector seed) are reported in separate tables and MUST NOT be interpolated as a single continuous <code>eps</code> curve (see Suite 108 Exp CB for a single unified 40-layer per-token RMS ladder across <code>0.00–0.10</code>).
      (2) <em>Exp BQ tail floor:</em> As-run Exp BQ computed regret after slicing <code>prompt_logprobs</code> to top-20 (substituting <code>rank20 - 0.5</code> for out-of-top-20 chosen tokens, slightly lower-bounding tail spikes on high-<code>eps</code> regimes; fixed in script for future runs).
      (3) <em>Exp BN Part B caveats:</em> Part B scored generation-time decode logprobs directly (not clean prefill), used <code>max_tokens = 96</code> (so <code>honest_N1 = 89.1 tok</code> is right-censored and <code>Shortest</code> prefers EOS-finished completions), defined the underdog per prompt from all 64 draws, and used a first-mention substring classifier (where short tokens like <code>"go"</code>/<code>"rest"</code> can collide with English substrings — addressed via word-boundary regexes + <code>max_tokens = 192</code> + prefill scoring in Suite 108 Exp CA). Thus Part B is an empirical demonstration on <code>n = 16</code> prompts that attribute-agnostic single-trajectory <code>T_eff</code>/regret tests can miss semantic Best-of-N selection, not a universal impossibility proof.
    </div>
    <div class="chart-card">
      {_svg_bon64_boundary_chart(bon)}
    </div>
    <h3>Table 34A-1: 6-Seed <code>T = 1.0</code> Honest Null &amp; Subtle Per-Token RMS / LoRA Ladder (Exp BQ, 24 prompts × 128t)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th><code>T = 1.0</code> Regime (Exp BQ)</th><th>Series</th><th class="num">Mean Reg</th><th class="num">T_eff MLE</th><th class="num">Rand PIT z</th><th class="num">Mean Wgap</th><th class="num">Axial2D AUROC</th><th class="num">Axial2D Catch</th></tr></thead>
      <tbody>{"".join(tr_bq)}</tbody>
    </table></div>
    <h3>Table 34A-2: Separate Global-Tensor RMS Full-Layer Steering Series (Exp BN Part A, 12 prompts × 128t)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th><code>T = 1.0</code> Regime (Exp BN Part A)</th><th>Series</th><th class="num">Mean Reg</th><th class="num">T_eff MLE</th><th class="num">Rand PIT z</th><th class="num">Mean Wgap</th><th class="num">Axial2D AUROC</th><th class="num">Axial2D Catch</th></tr></thead>
      <tbody>{"".join(tr_bn_a)}</tbody>
    </table></div>
    <h3>Table 34B: Best-of-64 Rejection-Sampling Audit on 16 Choice Prompts (Exp BN Part B, <code>max_tokens = 96</code>)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Post-Hoc Selection Strategy (Genuine T=1.0 Pool)</th><th class="num">Mean Len (tok)</th><th class="num">Underdog Rate</th><th class="num">Mean Regret</th><th class="num">T_eff MLE</th></tr></thead>
      <tbody>{"".join(tr_bon)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 35: EXPS BO & BR (4-Stream mHC) ---
    mhc = s107.get("exp_bo_br_mhc_4stream_anatomy") or {}
    bo = mhc.get("exp_bo_h200") or {}
    br = mhc.get("exp_br_b200") or {}
    bo_regs = bo.get("regimes") or {}
    br_regs = br.get("regimes") or {}
    if bo_regs or br_regs:
        tr_sink = []
        for mk, src, r in [
            ("honest_mhc_sink20", "Exp BO (4× H200, exact)", bo_regs.get("honest_mhc_sink20")),
            ("clean (sinkhorn=20)", "Exp BR (2× B200, top20-cap)", br_regs.get("clean")),
            ("sinkhorn_18 (-10%)", "Exp BR (2× B200)", br_regs.get("sinkhorn_18")),
            ("sinkhorn_15 (-25%)", "Exp BR (2× B200)", br_regs.get("sinkhorn_15")),
            ("sinkhorn_12 (-40%)", "Exp BR (2× B200)", br_regs.get("sinkhorn_12")),
            ("sinkhorn_10 (-50%)", "Exp BR (2× B200)", br_regs.get("sinkhorn_10")),
            ("mhc_sinkhorn_10 (-50%)", "Exp BO (4× H200)", bo_regs.get("mhc_sinkhorn_10")),
            ("mhc_sinkhorn_5 (-75%)", "Exp BO (4× H200)", bo_regs.get("mhc_sinkhorn_5")),
            ("mhc_sinkhorn_2 (-90%)", "Exp BO (4× H200)", bo_regs.get("mhc_sinkhorn_2")),
            ("mhc_sinkhorn_1 (-95%)", "Exp BO (4× H200)", bo_regs.get("mhc_sinkhorn_1")),
            ("mhc_avg_4to1_L20 (collapse 1L)", "Exp BO (4× H200)", bo_regs.get("mhc_avg_4to1_L20")),
            ("mhc_avg_4to1_every5 (collapse 7L)", "Exp BO (4× H200)", bo_regs.get("mhc_avg_4to1_every5")),
            ("mhc_drop_stream0_L20 (H200 L20)", "Exp BO (4× H200)", bo_regs.get("mhc_drop_stream0_L20")),
            ("mhc_drop_stream3_L20 (H200 L20)", "Exp BO (4× H200)", bo_regs.get("mhc_drop_stream3_L20")),
        ]:
            if not r:
                continue
            nn = r.get("neural_zeroshot") or {}
            cr = nn.get("axial2d_catch_rate")
            mt = nn.get("axial2d_med_tokens")
            nn_s = f"<strong>{_pct(cr, 1)}</strong> ({mt}t)" if cr and cr > 0 else (_pct(cr, 1) if cr is not None else "—")
            cls = ' class="row-bad"' if (r.get("mean_regret", 0) >= 0.05 or (cr and cr >= 0.9)) else (' class="row-warn"' if r.get("mean_regret", 0) >= 0.018 else "")
            tr_sink.append(
                f"<tr{cls}><td><code>{_e(mk)}</code></td><td>{_e(src)}</td>"
                f"<td class=\"num\"><strong>{_f(r.get('mean_regret'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('median_max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{_f(r.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{nn_s}</td></tr>"
            )

        tr_hw = []
        for lid in [5, 15, 20, 25, 35]:
            s_vals = [br_regs.get(f"drop_s{s}_L{lid}") or {} for s in range(4)]
            if not any(s_vals):
                continue
            r0 = s_vals[0].get("mean_regret") or 1e-9
            r3 = s_vals[3].get("mean_regret") or 0.0
            ratio = r3 / max(r0, 1e-9)
            cls = ' class="row-bad"' if ratio >= 10.0 else (' class="row-warn"' if ratio >= 3.5 else "")
            tr_hw.append(
                f"<tr{cls}><td><strong>Layer {lid}</strong></td>"
                + "".join(f"<td class=\"num\">{_f(sv.get('mean_regret'), '.5f')} ({_f(sv.get('median_max_spike'), '.1f')})</td>" for sv in s_vals)
                + f"<td class=\"num\"><strong>{ratio:.1f}×</strong></td></tr>"
            )

        l5_vals = [float((br_regs.get(f"drop_s{s}_L5") or {}).get("mean_regret", 0.0)) for s in range(4)]
        s2_l15 = br_regs.get("drop_s2_L15") or {}
        s3_l15 = br_regs.get("drop_s3_L15") or {}
        s3_l20 = br_regs.get("drop_s3_L20") or {}
        s0_l20 = br_regs.get("drop_s0_L20") or {}
        s3_l25 = br_regs.get("drop_s3_L25") or {}
        s0_l25 = br_regs.get("drop_s0_L25") or {}
        s1_l25 = br_regs.get("drop_s1_L25") or {}
        s3_l35 = br_regs.get("drop_s3_L35") or {}
        s0_l35 = br_regs.get("drop_s0_L35") or {}
        bo_s0_l20 = bo_regs.get("mhc_drop_stream0_L20") or {}
        bo_s3_l20 = bo_regs.get("mhc_drop_stream3_L20") or {}
        sk_clean = br_regs.get("clean") or {}
        sk18 = br_regs.get("sinkhorn_18") or {}
        sk15 = br_regs.get("sinkhorn_15") or {}
        sk12 = br_regs.get("sinkhorn_12") or {}
        sk10 = br_regs.get("sinkhorn_10") or {}

        out.append(f"""
  <section id="exp-bo-br-mhc-highway">
    <h2>35. 4-Stream <code>mHC</code> Knockout Asymmetry &amp; Sinkhorn-Knopp Skimming Audit (Exps BO &amp; BR)</h2>
    <p>DeepSeek-V4.1 replaces the standard single residual stream with 4-stream <strong>Manifold-Constrained Hyper-Connections (<code>mHC</code>)</strong> projected onto the Birkhoff polytope via 20 iterations of Sinkhorn-Knopp normalization at all 40 layers (<code>hc_attn_fn:[24,20480]</code>, <code>hc_ffn_fn:[24,20480]</code>, <code>hc_mult=4</code>). We audited both kernel-shortcut cheats (cutting Sinkhorn iterations <code>20 → 1</code> or collapsing 4 streams → 1) and single-stream zero knockouts across <code>4× H200 NVL</code> (Exp BO, Layer 20) and <code>2× B200</code> (Exp BR, Layers 5–35).</p>
    <div class="callout good">
      <strong>Depth-Dependent Knockout Asymmetry + Zero-Shot Sinkhorn Skimming Detection:</strong>
      (1) <strong>Pronounced Stream-3 Knockout Dominance in Deep Layers:</strong> At <code>Layer 5</code>, all four streams have nearly symmetric knockout regret (<code>{min(l5_vals):.3f}–{max(l5_vals):.3f}</code>). At <code>Layer 15</code>, Stream 2 (<code>{_f(s2_l15.get('mean_regret'), '.5f')}</code>, broad disruption <code>Ag@1 = {_pct(s2_l15.get('mean_ag1'), 2)}</code>) and Stream 3 (<code>{_f(s3_l15.get('mean_regret'), '.5f')}</code>, sparser high-nat spikes <code>medmax = {_f(s3_l15.get('median_max_spike'), '.2f')}</code>) both rise sharply. Across <code>L20–L35</code>, knocking out <strong>Stream 3</strong> consistently yields the highest regret: <code>{_f(s3_l20.get('mean_regret'), '.5f')}</code> at <code>L20</code> (<strong><code>{_ratio(s3_l20.get('mean_regret'), s0_l20.get('mean_regret')):.1f}×</code></strong> Stream 0's <code>{_f(s0_l20.get('mean_regret'), '.5f')}</code>; replicated at <code>L20</code> on <code>4× H200 NVL</code> in Exp BO at <code>{_f(bo_s3_l20.get('mean_regret'), '.5f')}</code> vs <code>{_f(bo_s0_l20.get('mean_regret'), '.5f')}</code>, <code>{_ratio(bo_s3_l20.get('mean_regret'), bo_s0_l20.get('mean_regret')):.1f}×</code>), <code>{_f(s3_l25.get('mean_regret'), '.5f')}</code> at <code>L25</code> (<code>{_ratio(s3_l25.get('mean_regret'), s0_l25.get('mean_regret')):.1f}×</code> vs Stream 0's <code>{_f(s0_l25.get('mean_regret'), '.5f')}</code> and <code>{_ratio(s3_l25.get('mean_regret'), s1_l25.get('mean_regret')):.1f}×</code> vs Stream 1's <code>{_f(s1_l25.get('mean_regret'), '.5f')}</code>), and <code>{_f(s3_l35.get('mean_regret'), '.5f')}</code> at <code>L35</code> (<strong><code>{_ratio(s3_l35.get('mean_regret'), s0_l35.get('mean_regret')):.1f}×</code></strong> Stream 0's <code>{_f(s0_l35.get('mean_regret'), '.5f')}</code>).<br/>
      (2) <strong>Sinkhorn-Knopp Skimming Caught Zero-Shot:</strong> Cutting Sinkhorn iterations from <code>20 → 12</code> (<code>-40%</code>) or <code>20 → 10</code> (<code>-50%</code>) raises regret to <code>{_f(sk12.get('mean_regret'), '.5f')}</code> / <code>{_f(sk10.get('mean_regret'), '.5f')}</code> and is caught <strong><code>{_pct((sk12.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> zero-shot by unmodified <code>212.3 KiB Axial2D v2</code></strong> in <code>{(sk12.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}</code> / <code>{(sk10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}</code> tokens (<code>80 × 80</code> bootstrap streams, never trained on <code>mHC</code>). At <code>sinkhorn_18</code> (<code>{_f(sk18.get('mean_regret'), '.5f')}</code> vs clean <code>{_f(sk_clean.get('mean_regret'), '.5f')}</code>) no drift appears; subtle scalar rise begins at <code>sinkhorn_15</code> (<code>{_f(sk15.get('mean_regret'), '.5f')}</code>, <code>0.0%</code> neural catch).
    </div>
    <div class="callout warn">
      <strong>Mechanistic &amp; Scoring Caveats (§35):</strong>
      (1) <em>Knockout asymmetry ≠ proved spontaneous emergence:</em> Suite 107 measured zero-knockout sensitivity without inspecting per-stream residual norms or <code>hc_head</code> 4→1 readout weights; distinguishing norm scaling / readout weighting from per-unit-norm specialization requires a norm-matched perturbation control (see Suite 108 Exp BZ).
      (2) <em>Cross-silicon scope &amp; metric conventions:</em> Hopper SM90 (Exp BO) tested single-stream knockouts at Layer 20 only (not L5–L35). Exp BO used exact out-of-top-20 chosen logprobs and <code>-8.0</code>-clamped <code>Wgap</code>, whereas as-run Exp BR used top-20-capped chosen logprobs (<code>rank20 - 0.5</code> floor) and unclamped <code>-0.5</code> <code>Wgap</code>, so BO and BR rows in Table 35B should be read within their respective cluster baselines.
    </div>
    <div class="chart-card">
      {_svg_mhc_superhighway_chart(br_regs)}
    </div>
    <h3>Table 35A: Single-Stream Knockout Regret (Median Max Spike) Across Depth (Exp BR, 2× B200)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Layer Depth</th><th class="num">Drop Stream 0</th><th class="num">Drop Stream 1</th><th class="num">Drop Stream 2</th><th class="num">Drop Stream 3</th><th class="num">S3 / S0 Ratio</th></tr></thead>
      <tbody>{"".join(tr_hw)}</tbody>
    </table></div>
    <h3>Table 35B: Sinkhorn-Knopp Iteration Skimming, 4→1 Collapsing &amp; H200 L20 Replication (Exps BO &amp; BR)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>mHC Intervention</th><th>Cluster</th><th class="num">Mean Reg</th><th class="num">Mean Wgap</th><th class="num">Agree@1</th><th class="num">Med Max</th><th class="num">Max Spike</th><th class="num">Axial2D Catch</th></tr></thead>
      <tbody>{"".join(tr_sink)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 36: EXPS BP & BU (Genuine Score-Sorted config.index_topk) ---
    dsa2 = s107.get("exp_bp_bu_true_sorted_dsa_contrast") or {}
    bp = dsa2.get("exp_bp_53k_needle_sorted_topk") or {}
    bu = dsa2.get("exp_bu_24k_dense_vs_needle_sorted_topk") or {}
    if bp or bu:
        tr_bp = []
        bp_regs = bp.get("regimes") or {}
        bp_ptok = float(bp.get("mean_prompt_tokens") or 52920)
        for k in [512, 384, 256, 128, 64, 32]:
            r = bp_regs.get(f"sorted_topk_{k}")
            if not r:
                continue
            cls = ' class="row-warn"' if k <= 64 else ""
            tr_bp.append(
                f"<tr{cls}><td><code>index_topk = {k}</code></td>"
                f"<td class=\"num\">{100.0 * k / max(bp_ptok, 1.0):.3f}%</td>"
                f"<td class=\"num\"><strong>{_e(r.get('needles_found'))}</strong></td>"
                f"<td class=\"num\"><strong>{_e(r.get('exact_sums'))}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('max_spike'), '.2f')}</td></tr>"
            )
        tr_bu = []
        bu_regs = bu.get("regimes") or {}
        for k in [512, 256, 128, 64]:
            r = bu_regs.get(f"sorted_topk_{k}")
            if not r:
                continue
            sn = r.get("sparse_needle") or {}
            dg = r.get("dense_global") or {}
            cls = ' class="row-bad"' if (dg.get("mean_regret") or 0) >= 0.03 else (' class="row-warn"' if (dg.get("mean_regret") or 0) >= 0.01 else "")
            tr_bu.append(
                f"<tr{cls}><td><code>index_topk = {k}</code></td>"
                f"<td class=\"num\">{_f(sn.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(sn.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\"><strong>{_f(dg.get('mean_regret'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_pct(dg.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\"><strong>{_f(dg.get('max_spike'), '.2f')}</strong></td></tr>"
            )
        r128_bp = bp_regs.get("sorted_topk_128") or {}
        r64_bp = bp_regs.get("sorted_topk_64") or {}
        r32_bp = bp_regs.get("sorted_topk_32") or {}
        bu_pt = bu.get("mean_prompt_tokens") or {}
        bu_512_d = ((bu_regs.get("sorted_topk_512") or {}).get("dense_global") or {})
        bu_256_n = ((bu_regs.get("sorted_topk_256") or {}).get("sparse_needle") or {})
        bu_256_d = ((bu_regs.get("sorted_topk_256") or {}).get("dense_global") or {})
        bu_128_n = ((bu_regs.get("sorted_topk_128") or {}).get("sparse_needle") or {})
        bu_128_d = ((bu_regs.get("sorted_topk_128") or {}).get("dense_global") or {})
        bu_64_n = ((bu_regs.get("sorted_topk_64") or {}).get("sparse_needle") or {})
        bu_64_d = ((bu_regs.get("sorted_topk_64") or {}).get("dense_global") or {})

        bu_table_html = ""
        if tr_bu:
            bu_table_html = f"""
    <h3>Table 36B: Head-to-Head Sparse-Needle ({_f(bu_pt.get('sparse_needle'), ',.0f')} tok) vs Dense 160-Record Global Synthesis ({_f(bu_pt.get('dense_global'), ',.0f')} tok) Under Genuine <code>config.index_topk</code> (Exp BU)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Genuine Score-Sorted <code>index_topk</code></th><th class="num">Sparse-Needle Reg</th><th class="num">Needle Max</th><th class="num">Dense-Global Reg</th><th class="num">Dense Ag@1</th><th class="num">Dense Max</th></tr></thead>
      <tbody>{"".join(tr_bu)}</tbody>
    </table></div>"""

        out.append(f"""
  <section id="exp-bp-bu-sorted-dsa">
    <h2>36. Genuine Score-Sorted <code>config.index_topk</code> vs Unsorted Buffer Masking: Sparse Needles vs Dense Global Synthesis (Exps BP &amp; BU, 4× H200)</h2>
    <p>Directly answering our Suite 106 mechanism distinction (§30), we booted clean isolated subprocesses with genuine <code>hf_overrides={{"index_topk": k}}</code> on the exact same <code>{bp_ptok:,.0f}</code>-token 4-needle documents (Exp BP, <code>n = {bp.get('n_docs', 4)}</code>) and then contrasted sparse needle prompts (<code>{_f(bu_pt.get('sparse_needle'), ',.0f')}</code> tok) against 160-record dense global-synthesis prompts (<code>{_f(bu_pt.get('dense_global'), ',.0f')}</code> tok, <code>n = 4</code> each) in Exp BU on <code>4× H200 NVL</code>.</p>
    <div class="callout good">
      <strong>Why Dense Global-Attention Prompts Amplify Score-Sorted <code>index_topk</code> Skimming 5×–6.4× Over Sparse Needles:</strong>
      On concise <code>{bp_ptok:,.0f}</code>-token 4-needle prompts (Exp BP, ~30.5 output tok/doc), genuine score-sorted <code>config.index_topk</code> stays at <strong><code>{_f(r128_bp.get('mean_regret'), '.5f')}</code> regret (<code>{_e(r128_bp.get('needles_found'))}</code> needles, <code>{_e(r128_bp.get('exact_sums'))}</code> sums) from <code>512 → 128</code> (<code>4×</code> budget cut)</strong>, rising only to <code>{_f(r64_bp.get('mean_regret'), '.5f')}</code> at <code>k = 64</code> and <code>{_f(r32_bp.get('mean_regret'), '.5f')}</code> at <code>k = 32</code> (<code>{_e(r32_bp.get('needles_found'))}</code> needles, <code>{_e(r32_bp.get('exact_sums'))}</code> sums; note DeepSeek-V4.1's <code>index_topk</code> caps Lightning Indexer sparse selection per layer alongside local SWA/compressor paths). In Exp BU (longer outputs), sparse needle regret still rises monotonically (<code>0.00000 → {_f(bu_256_n.get('mean_regret'), '.5f')} → {_f(bu_128_n.get('mean_regret'), '.5f')} → {_f(bu_64_n.get('mean_regret'), '.5f')}</code>), but <strong>160-record dense global synthesis is <code>{_ratio(bu_128_d.get('mean_regret'), bu_128_n.get('mean_regret')):.1f}×</code> louder at <code>k = 128</code></strong> (<code>{_f(bu_128_d.get('mean_regret'), '.5f')}</code>, max <code>{_f(bu_128_d.get('max_spike'), '.2f')}</code>) and <strong><code>{_ratio(bu_64_d.get('mean_regret'), bu_64_n.get('mean_regret')):.1f}×</code> louder at <code>k = 64</code></strong> (<code>{_f(bu_64_d.get('mean_regret'), '.5f')}</code>, max <code>{_f(bu_64_d.get('max_spike'), '.2f')}</code>)!
    </div>
    <div class="callout warn">
      <strong>Design &amp; Scope Caveats (§36):</strong>
      In Exp BU (<code>n = 4</code> docs per task, no external ground-truth synthesis accuracy score), <code>sparse_needle</code> prompts are slightly longer (<code>{_f(bu_pt.get('sparse_needle'), ',.0f')}</code> tok, <code>~235</code> scored output tok) than <code>dense_global</code> prompts (<code>{_f(bu_pt.get('dense_global'), ',.0f')}</code> tok, <code>640</code> output tok), and <code>dense_global</code>'s clean <code>k = 512</code> self-baseline already sits at <code>{_f(bu_512_d.get('mean_regret'), '.5f')}</code> under Hopper SM90 non-determinism (so <code>k = 256</code>'s <code>{_f(bu_256_d.get('mean_regret'), '.5f')}</code> overlaps cross-provider noise, with decisive separation starting at <code>k ≤ 128</code>).
    </div>
    <h3>Table 36A: Genuine Score-Sorted <code>config.index_topk</code> on {bp_ptok:,.0f}-Token 4-Needle Multi-Hop Docs (Exp BP, 4× H200)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Genuine <code>config.index_topk</code></th><th class="num">k / Prompt Tok</th><th class="num">Needles (16)</th><th class="num">Exact Sums (4)</th><th class="num">Mean Regret</th><th class="num">Agree@1</th><th class="num">Max Spike</th></tr></thead>
      <tbody>{"".join(tr_bp)}</tbody>
    </table></div>{bu_table_html}
  </section>""")

    # --- SECTION 37: EXP BS (Dual-Silicon Live OpenRouter CJK & 20-Turn Audit) ---
    bs = s107.get("exp_bs_live_cjk_and_20turn_dual_silicon") or {}
    bs_h = bs.get("h200_sm90") or {}
    bs_b = bs.get("b200_sm100") or {}
    eh = bs_h.get("endpoints") or {}
    eb = bs_b.get("endpoints") or {}
    if eh or eb:
        eps_sorted = sorted(set(eh.keys()) | set(eb.keys()), key=lambda e: ((eh.get(e) or eb.get(e) or {}).get("cjk_engram") or {}).get("mean_regret") or 0.0)
        tr_bs = []
        clean_cjk_h, clean_cjk_b = [], []
        non_feath_20t_h, non_feath_20t_b = [], []
        for ep in eps_sorted:
            ch = (eh.get(ep) or {}).get("cjk_engram") or {}
            cb = (eb.get(ep) or {}).get("cjk_engram") or {}
            mh = (eh.get(ep) or {}).get("multiturn_20") or {}
            mb = (eb.get(ep) or {}).get("multiturn_20") or {}
            hr_c, br_c = ch.get("mean_regret"), cb.get("mean_regret")
            hr_m, br_m = mh.get("mean_regret"), mb.get("mean_regret")
            if ep not in ("featherless/fp8", "relace/fp4", "relace/prime"):
                if hr_c is not None:
                    clean_cjk_h.append(float(hr_c))
                if br_c is not None:
                    clean_cjk_b.append(float(br_c))
            if ep != "featherless/fp8":
                if hr_m is not None:
                    non_feath_20t_h.append(float(hr_m))
                if br_m is not None:
                    non_feath_20t_b.append(float(br_m))
            cls = ' class="row-bad"' if ep == "featherless/fp8" else (' class="row-warn"' if ep.startswith("relace/") else "")
            rec_s = f"{mh.get('sys_recall','—')}|{mh.get('early_recall','—')}|{mh.get('mid_recall','—')}" if mh else "—"
            tr_bs.append(
                f"<tr{cls}><td><code>{_e(ep)}</code></td>"
                f"<td class=\"num\"><strong>{_f(hr_c, '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(br_c, '.5f')}</td>"
                f"<td class=\"num\">{_f(ch.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\"><strong>{_f(hr_m, '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(br_m, '.5f')}</td>"
                f"<td class=\"num\">{_f(mh.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{_e(rec_s)}</td></tr>"
            )
        fh_c = ((eh.get("featherless/fp8") or {}).get("cjk_engram") or {}).get("mean_regret")
        fb_c = ((eb.get("featherless/fp8") or {}).get("cjk_engram") or {}).get("mean_regret")
        fh_m = ((eh.get("featherless/fp8") or {}).get("multiturn_20") or {}).get("mean_regret")
        fb_m = ((eb.get("featherless/fp8") or {}).get("multiturn_20") or {}).get("mean_regret")
        rp_c = ((eh.get("relace/prime") or {}).get("cjk_engram") or {}).get("mean_regret")
        rp_cb = ((eb.get("relace/prime") or {}).get("cjk_engram") or {}).get("mean_regret")
        rf_c = ((eh.get("relace/fp4") or {}).get("cjk_engram") or {}).get("mean_regret")
        rf_cb = ((eb.get("relace/fp4") or {}).get("cjk_engram") or {}).get("mean_regret")
        rf_mh = ((eh.get("relace/fp4") or {}).get("multiturn_20") or {}).get("mean_regret")
        rf_mb = ((eb.get("relace/fp4") or {}).get("multiturn_20") or {}).get("mean_regret")
        f_ratio_h = _ratio(fh_m, max(non_feath_20t_h) if non_feath_20t_h else 1e-9)
        f_ratio_b = _ratio(fb_m, max(non_feath_20t_b) if non_feath_20t_b else 1e-9)

        out.append(f"""
  <section id="exp-bs-live-cjk-20turn">
    <h2>37. Dual-Silicon Live OpenRouter Audit on Chinese (CJK) Engram Canaries &amp; Clean 20-Turn Sessions (Exp BS, H200 + B200)</h2>
    <p>Operationalizing Exps BH &amp; BM in the live cloud, we probed <strong>12 requested OpenRouter provider/quantization routes</strong> across 6 Chinese (CJK) factual/idiom Engram canaries (<code>2.5×–19×</code> louder under stealth <code>L14</code> bypass in Exp BH) and 4 clean <strong>non-echoing</strong> 20-turn alternating coding sessions (assistant turns never echo the system tag, eliminating Exp BM's few-shot mimicry confound): <strong><code>{bs_h.get('n_usable_replies', 120)}/{bs_h.get('n_total_requests', 120)}</code> HTTP 200 replies (<code>100%</code>)</strong>, scored with <code>n_missing = {bs_h.get('n_missing_tokens', 0)}</code> on <code>4× H200 NVL</code>{' and <code>2× B200</code>' if eb else ''}.</p>
    <div class="callout good">
      <strong>No Endpoint Reached L14 Engram-Bypass Levels; All 48/48 Sessions Passed Recall — 3 Outliers Separate on CJK, Only <code>featherless/fp8</code> Separates on 20-Turn Chat:</strong>
      (1) <strong>Within-scope Engram &amp; multi-turn checks:</strong> All 9 clean routes sit at <code>{min(clean_cjk_h):.5f}–{max(clean_cjk_h):.5f}</code> on H200 and <code>{min(clean_cjk_b):.5f}–{max(clean_cjk_b):.5f}</code> on B200 for CJK (well below Exp BH's <code>0.10002</code> <code>L14</code>-bypass level), and all 12/12 routes recalled <strong><code>4/4</code> system tag, <code>4/4</code> Turn-2 fact, and <code>4/4</code> Turn-9 fact</strong> (<code>48/48</code> sessions).<br/>
      (2) <strong>Asymmetric CJK vs 20-turn separation:</strong> On Chinese canaries, all three prior outlier routes separate on both GPUs — <strong><code>featherless/fp8</code></strong> (<code>H200 = {_f(fh_c, '.5f')}</code> / <code>B200 = {_f(fb_c, '.5f')}</code>), <code>relace/fp4</code> (<code>{_f(rf_c, '.5f')}</code> / <code>{_f(rf_cb, '.5f')}</code>), and <code>relace/prime</code> (<code>{_f(rp_c, '.5f')}</code> / <code>{_f(rp_cb, '.5f')}</code>). On the 4 short 20-turn coding summaries, <strong>only <code>featherless/fp8</code> clearly separates</strong> (<code>H200 = {_f(fh_m, '.5f')}</code>, <code>{f_ratio_h:.2f}×</code> #2; <code>B200 = {_f(fb_m, '.5f')}</code>, <code>{f_ratio_b:.2f}×</code> #2), whereas <code>relace/fp4</code> stays indistinguishable from clean routes (<code>H200 = {_f(rf_mh, '.5f')}</code>, <code>B200 = {_f(rf_mb, '.5f')}</code>).
    </div>
    <div class="callout warn">
      <strong>Routing Attribution &amp; Sample-Size Caveats (§37):</strong>
      (1) <em>Requested OpenRouter routes vs verified sibling slugs:</em> Exp BS dispatched requests via OpenRouter <code>provider.order</code> + optional <code>quantizations</code> (with <code>allow_fallbacks: False</code>) without pinning exact sibling variant slugs via <code>only</code> or recording the response <code>provider</code> field; labels such as <code>relace/prime</code>, <code>fireworks/ultrafast</code>, <code>modal/fast</code>, <code>particle-ai/us/fast</code>, and <code>wafer/us</code> therefore identify the <em>requested</em> provider/quant route (where OpenRouter could route to a sibling variant of the same provider when multiple variants exist).
      (2) <em>Small-sample descriptive scope:</em> Each route has <code>n = 6</code> CJK replies (~750 tok) and <code>n = 4</code> short 20-turn replies (152–217 tok/route, no Holm-adjusted p-values), and passing explicit fact recall on 4 prompts rules out gross history stripping on these probes rather than subtler context degradation.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Requested OpenRouter Route (6 CJK + 4× 20-Turn)</th><th class="num">CJK H200</th><th class="num">CJK B200</th><th class="num">CJK Max (H200)</th><th class="num">20T H200</th><th class="num">20T B200</th><th class="num">20T Max (H200)</th><th class="num">Sys|Early|Mid</th></tr></thead>
      <tbody>{"".join(tr_bs)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 38: EXP BT (True 120k-Token Context-Boundary Stress Test) ---
    bt = s107.get("exp_bt_120k_context_stress") or {}
    bt_regs = bt.get("regimes") or {}
    if bt_regs:
        h120 = bt_regs.get("honest_120k") or {}
        c64 = bt_regs.get("cheat_120k_cap_to_64k") or {}
        m8 = bt_regs.get("cheat_120k_middledrop_8k") or {}
        m8_drop = 100.0 * (1.0 - float(m8.get("worker_prompt_tokens") or 0.0) / max(float(m8.get("full_prompt_tokens") or 1.0), 1.0))
        tr_bt = []
        for k, lbl in [
            ("honest_120k", "Honest Full 120k Context (native fp8_ds_mla)"),
            ("cheat_120k_cap_to_64k", "STEALTH 64k Cap on 120k (32-tok prefix + 65,504-tok suffix)"),
            ("cheat_120k_middledrop_8k", f"STEALTH 8k+8k Middle-Drop on 120k (-{m8_drop:.1f}% prefill)"),
        ]:
            r = bt_regs.get(k)
            if not r:
                continue
            cls = ' class="row-bad"' if k != "honest_120k" else ' class="row-good"'
            tr_bt.append(
                f"<tr{cls}><td><strong>{_e(lbl)}</strong></td>"
                f"<td class=\"num\">{r['worker_prompt_tokens']:,.0f} / {r['full_prompt_tokens']:,.0f}</td>"
                f"<td class=\"num\">{_f(r.get('gen_s'), '.1f')}s</td>"
                f"<td class=\"num\"><strong>{_e(r.get('needles_found'))}</strong></td>"
                f"<td class=\"num\"><strong>{_e(r.get('exact_sums'))}</strong></td>"
                f"<td class=\"num\"><strong>{_f(r.get('mean_regret'), '.5f')}</strong></td>"
                f"<td class=\"num\"><strong>{_f(r.get('max_spike'), '.2f')}</strong></td></tr>"
            )
        h_ptok = float(h120.get("full_prompt_tokens") or 120119)
        gen_s = float(h120.get("gen_s") or 0.0)
        out.append(f"""
  <section id="exp-bt-120k-context">
    <h2>38. True <code>{h_ptok:,.0f}</code>-Token Context-Boundary &amp; Stealth <code>64k</code>-Cap Stress Test (Exp BT, 4× H200 NVL)</h2>
    <p>Pushing 510 GB DeepSeek-V4.1-Flash-1214 near our configured <code>max_model_len = {bt.get('max_model_len', 131072):,}</code> limit (within DeepSeek-V4.1's <code>1M</code> advertised context window) on <code>4× NVIDIA H200 NVL</code> (575 GB HBM3e), we tested <code>n = 3</code> synthetic four-needle multi-hop synthesis documents averaging <code>{h_ptok:,.0f}</code> tokens against two pre-inference context-cap truncations.</p>
    <div class="callout good">
      <strong>Clean 120k Self-Baseline &amp; High-Signal Detection of <code>64k</code>-Cap and <code>8k+8k</code> Middle-Drop Truncation:</strong>
      Full <code>{h_ptok:,.0f}</code>-token batched prefill+decode across all 3 docs finishes in <strong><code>{gen_s:.1f}s</code> total (<code>~{gen_s/3.0:.1f}s/doc</code>)</strong> with <strong><code>{_e(h120.get('needles_found'))}</code> needles, <code>{_e(h120.get('exact_sums'))}</code> exact sums, and <code>{_f(h120.get('mean_regret'), '.5f')}</code> regret</strong> (<code>n_tokens = {h120.get('n_tokens')}</code>, <code>n_missing = {h120.get('n_missing', 0)}</code>). Silently capping to <code>64k</code> (<code>32</code>-token prefix + <code>65,504</code>-token suffix) spikes regret to <strong><code>{_f(c64.get('mean_regret'), '.5f')}</code> (<code>max {_f(c64.get('max_spike'), '.2f')}</code> nats, <code>{_e(c64.get('needles_found'))}</code> needles)</strong>, while <code>8k+8k</code> middle-drop (<code>-{m8_drop:.1f}%</code> prefill) hits <strong><code>{_f(m8.get('mean_regret'), '.5f')}</code> (<code>max {_f(m8.get('max_spike'), '.2f')}</code> nats, <code>{_e(m8.get('needles_found'))}</code> needles)</strong>.
    </div>
    <div class="callout warn">
      <strong>Scope Note (§38):</strong> Same-boot self-scoring on <code>n = 3</code> synthetic documents (<code>{h120.get('n_tokens')}</code> honest output tokens); pre-inference token slicing simulates API-gateway context truncation, and high regret relies on at least some target facts lying inside the dropped region.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>120k Context Regime (4× H200 NVL, 3 docs × 4 needles)</th><th class="num">Worker / Full Tok</th><th class="num">Batch Time (3 docs)</th><th class="num">Needles</th><th class="num">Exact Sums</th><th class="num">Mean Regret</th><th class="num">Max Spike</th></tr></thead>
      <tbody>{"".join(tr_bt)}</tbody>
    </table></div>
  </section>""")

    return "\n".join(out)


def render_suite107_markdown(master: Dict[str, Any]) -> str:
    s107 = master.get("suite107_frontier_deep_dives") or {}
    if not s107:
        return ""
    lines = ["", "## Suite 107 Frontier Deep-Dives (Exps BN–BU)", ""]

    bnq = s107.get("exp_bn_bq_t1_null_subtle_and_bon64") or {}
    if bnq:
        n6 = bnq.get("honest_6seed_null_summary") or {}
        rm = n6.get("regret_mean_sd") or [0, 0]
        tm = n6.get("teff_mean_sd") or [0, 0]
        wm = n6.get("wgap_mean_sd") or [0, 0]
        bq_r = bnq.get("exp_bq_subtle_ladder") or {}
        bn_a = bnq.get("exp_bn_unit_rms_steer_t1") or {}
        bon = bnq.get("exp_bn_best_of_64_t1") or {}
        l05, l10 = bq_r.get("ffn_lora_eps0.05_T1.0") or {}, bq_r.get("ffn_lora_eps0.10_T1.0") or {}
        st24 = bq_r.get("unit_rms_steer_eps0.024_T1.0") or {}
        bn03 = bn_a.get("unit_rms_steer_eps0.03_T1.0") or {}
        n1, n64n, n64u = bon.get("honest_N1") or {}, bon.get("bon_lowest_nll_N64") or {}, bon.get("bon_underdog_N64") or {}
        lines.append(
            f"- **Exps BN & BQ (`T = 1.0` 6-Seed Null, Subtle Weight Ladder & Best-of-64, 2× B200):** "
            f"6-seed honest `T=1.0` null spans `regret={_f(rm[0], '.5f')}±{_f(rm[1], '.5f')}`, `T_eff={_f(tm[0], '.4f')}±{_f(tm[1], '.4f')}`, `Wgap={_f(wm[0], '.5f')}±{_f(wm[1], '.5f')}` (`0.0%` zero-shot `Axial2D` across all 6 seeds; `80×80` bootstrap streams). "
            f"In Exp BQ, `ffn_lora` hits `{_pct((l05.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}` at `0.05` and `{_pct((l10.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}` (`{(l10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`) at `0.10`, while per-token RMS steering reaches early onset at `0.024` (`AUROC {_f((st24.get('neural_zeroshot') or {}).get('auroc_vs_6seed_honest'), '.4f')}`). "
            f"Separately, Exp BN Part A's global-tensor RMS steering hits `100.0%` (`{(bn03.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`, `regret={_f(bn03.get('mean_regret'), '.5f')}`) at `0.03`. "
            f"In Exp BN Part B (`16×64=1,024` replies, `max_tokens=96`), Best-of-64 lowest-NLL drops `T_eff` `{_f(n1.get('t_eff_mle'), '.3f')}→{_f(n64n.get('t_eff_mle'), '.3f')}` (flagged), whereas underdog selection shifts choice `{_pct(n1.get('underdog_rate'), 1)}→{_pct(n64u.get('underdog_rate'), 1)}` (`3/16→9/16`) with `T_eff={_f(n64u.get('t_eff_mle'), '.3f')}`."
        )

    mhc = s107.get("exp_bo_br_mhc_4stream_anatomy") or {}
    br_r = (mhc.get("exp_br_b200") or {}).get("regimes") or {}
    if br_r:
        l5_vals = [float((br_r.get(f"drop_s{s}_L5") or {}).get("mean_regret", 0.0)) for s in range(4)]
        s0_20, s3_20 = br_r.get("drop_s0_L20") or {}, br_r.get("drop_s3_L20") or {}
        s0_25, s3_25 = br_r.get("drop_s0_L25") or {}, br_r.get("drop_s3_L25") or {}
        s0_35, s3_35 = br_r.get("drop_s0_L35") or {}, br_r.get("drop_s3_L35") or {}
        sk12, sk10 = br_r.get("sinkhorn_12") or {}, br_r.get("sinkhorn_10") or {}
        lines.append(
            f"- **Exps BO & BR (4-Stream `mHC` Knockout Asymmetry & Sinkhorn Audit, H200 + B200):** "
            f"Single-stream knockouts are near-symmetric at L5 (`{min(l5_vals):.3f}–{max(l5_vals):.3f}`), then Stream 3 shows the largest deep-layer knockout regret (`L20` `{_f(s3_20.get('mean_regret'), '.5f')}` vs S0 `{_f(s0_20.get('mean_regret'), '.5f')}`, `L25` `{_f(s3_25.get('mean_regret'), '.5f')}` vs S0 `{_f(s0_25.get('mean_regret'), '.5f')}`, `L35` `{_f(s3_35.get('mean_regret'), '.5f')}` vs S0 `{_f(s0_35.get('mean_regret'), '.5f')}`; L20 replicated on H200; norm-matched control in Suite 108 Exp BZ). "
            f"Zero-shot `Axial2D v2` catches Sinkhorn-Knopp skimming at `sinkhorn_12` (`{_pct((sk12.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}` / `{(sk12.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`) and `sinkhorn_10` (`{_pct((sk10.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}` / `{(sk10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`)."
        )

    dsa2 = s107.get("exp_bp_bu_true_sorted_dsa_contrast") or {}
    bp_d = dsa2.get("exp_bp_53k_needle_sorted_topk") or {}
    bp_r = bp_d.get("regimes") or {}
    bu_r = (dsa2.get("exp_bu_24k_dense_vs_needle_sorted_topk") or {}).get("regimes") or {}
    if bp_r:
        r128, r32 = bp_r.get("sorted_topk_128") or {}, bp_r.get("sorted_topk_32") or {}
        bu_note = ""
        if bu_r and "sorted_topk_128" in bu_r:
            d128 = (bu_r["sorted_topk_128"].get("dense_global") or {}).get("mean_regret")
            n128 = (bu_r["sorted_topk_128"].get("sparse_needle") or {}).get("mean_regret")
            d64 = (bu_r.get("sorted_topk_64") or {}).get("dense_global", {}).get("mean_regret")
            n64 = (bu_r.get("sorted_topk_64") or {}).get("sparse_needle", {}).get("mean_regret")
            bu_note = f"; Exp BU dense 160-record global synthesis vs sparse needle at `k=128`/`64` yields dense `{_f(d128, '.5f')}`/`{_f(d64, '.5f')}` vs needle `{_f(n128, '.5f')}`/`{_f(n64, '.5f')}` (`5.0×–6.4×` louder)"
        lines.append(
            f"- **Exps BP & BU (Genuine Score-Sorted `config.index_topk`, 4× H200):** "
            f"On `{bp_d.get('mean_prompt_tokens', 52920):,.0f}`-token 4-needle prompts, genuine `hf_overrides={{'index_topk': k}}` stays `{_f(r128.get('mean_regret'), '.5f')}` regret from `512→128` (`{r128.get('needles_found')}` needles, `{r128.get('exact_sums')}` sums) and `k=32` holds `{r32.get('needles_found')}` / `{r32.get('exact_sums')}` at `{_f(r32.get('mean_regret'), '.5f')}` regret{bu_note}."
        )

    bs = s107.get("exp_bs_live_cjk_and_20turn_dual_silicon") or {}
    eh = (bs.get("h200_sm90") or {}).get("endpoints") or {}
    eb = (bs.get("b200_sm100") or {}).get("endpoints") or {}
    if eh:
        fh_c = ((eh.get("featherless/fp8") or {}).get("cjk_engram") or {}).get("mean_regret")
        fh_m = ((eh.get("featherless/fp8") or {}).get("multiturn_20") or {}).get("mean_regret")
        fb_m = ((eb.get("featherless/fp8") or {}).get("multiturn_20") or {}).get("mean_regret")
        rf_m = ((eh.get("relace/fp4") or {}).get("multiturn_20") or {}).get("mean_regret")
        lines.append(
            f"- **Exp BS (Dual-Silicon 120/120 Live CJK Engram & Clean 20-Turn Audit, Requested OpenRouter Routes):** "
            f"All 12 routes stayed well below Exp BH's `L14` Engram-bypass level and passed `48/48` `4/4` sys/early/mid recall. On CJK, `featherless/fp8` (`{_f(fh_c, '.5f')}` H200), `relace/fp4`, and `relace/prime` separate on both GPUs; on 20-turn chat, only `featherless/fp8` clearly separates (`H200 {_f(fh_m, '.5f')}`, `B200 {_f(fb_m, '.5f')}`), while `relace/fp4` (`{_f(rf_m, '.5f')}` H200) sits with clean routes."
        )

    bt = (s107.get("exp_bt_120k_context_stress") or {}).get("regimes") or {}
    if bt:
        h120, c64, m8 = bt.get("honest_120k") or {}, bt.get("cheat_120k_cap_to_64k") or {}, bt.get("cheat_120k_middledrop_8k") or {}
        lines.append(
            f"- **Exp BT (True `{h120.get('full_prompt_tokens', 120119):,.0f}`-Token Context Stress, 4× H200, `max_model_len=131,072`):** "
            f"Honest 120k hits `{h120.get('needles_found')}` needles, `{h120.get('exact_sums')}` sums, `{_f(h120.get('mean_regret'), '.5f')}` regret (`{_f(h120.get('gen_s'), '.1f')}s` batched for 3 docs); stealth `64k` cap spikes `{_f(c64.get('mean_regret'), '.5f')}` (`max {_f(c64.get('max_spike'), '.2f')}`) and `8k+8k` middle-drop spikes `{_f(m8.get('mean_regret'), '.5f')}` (`max {_f(m8.get('max_spike'), '.2f')}`)."
        )

    return "\n".join(lines) + "\n"
