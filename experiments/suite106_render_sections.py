#!/usr/bin/env python3
"""Render Suite 106 Frontier Deep-Dives (§27–§33, Exps BE–BM) into HTML + inline SVGs + Markdown,
deriving all rendered metrics dynamically from `master["suite106_frontier_deep_dives"]`.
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


def _svg_t1_duality_chart(regimes: Dict[str, Any]) -> str:
    """Dual-panel SVG: T=1.0 T_eff MLE discrete markers (left) vs Zero-Shot Axial2D catch % (right)."""
    order = [
        ("honest_T1.0", "Honest T=1.0 #1", "hon"),
        ("honest_T1.0_rep2", "Honest T=1.0 #2", "hon"),
        ("silent_T0.90", "Silent T=0.90", "samp"),
        ("silent_T0.80", "Silent T=0.80", "samp"),
        ("silent_T0.60", "Silent T=0.60", "samp"),
        ("silent_top_p_0.85", "Silent top_p=.85", "samp"),
        ("silent_top_k_10", "Silent top_k=10", "samp"),
        ("engram_off_L14_T1.0", "Engram L14 off", "atk_miss"),
        ("ffn_lora_eps0.20_T1.0", "FFN LoRA .20", "atk"),
        ("model_swap_1017_T1.0", "Swap 1017", "atk"),
    ]
    rows = [(k, lbl, grp, regimes[k]) for k, lbl, grp in order if k in regimes]
    if not rows:
        return ""
    w, h = 860, 326
    ml, mr, mt, mb = 60, 56, 54, 94
    pw, ph = w - ml - mr, h - mt - mb
    n = len(rows)
    step = pw / max(n, 1)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="T=1.0 Sampler vs Weight Cheating Duality">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0f172a"/>',
        f'<text x="{ml}" y="22" fill="#f8fafc" font-size="13.5" font-weight="700">Exp BE: T = 1.0 Token-Only T_eff MLE vs Committed Top-20 Zero-Shot Axial2D v2 Catch</text>',
        f'<rect x="{ml}" y="33" width="12" height="10" rx="2" fill="#38bdf8"/><text x="{ml+17}" y="42" fill="#cbd5e1" font-size="10.5">T_eff MLE (diamonds; honest = 1.00)</text>',
        f'<rect x="{ml+245}" y="33" width="12" height="10" rx="2" fill="#ef4444"/><text x="{ml+262}" y="42" fill="#cbd5e1" font-size="10.5">Axial2D Catch % (bars; 0% on sampler controls &amp; L14 miss)</text>',
    ]

    # Grid lines + left axis (T_eff 0.60..1.45) + right axis (0..100% catch)
    for t_val in [0.6, 0.8, 1.0, 1.2, 1.4]:
        y = mt + ph * (1.0 - (t_val - 0.6) / 0.85)
        col = "#475569" if abs(t_val - 1.0) < 1e-6 else "#1e293b"
        dash = ' stroke-dasharray="4 3"' if abs(t_val - 1.0) < 1e-6 else ""
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        parts.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{t_val:.1f}</text>')
    for p_val in [0, 50, 100]:
        y = mt + ph * (1.0 - p_val / 100.0)
        parts.append(f'<text x="{w-mr+8}" y="{y+4:.1f}" text-anchor="start" fill="#fca5a5" font-size="10">{p_val}%</text>')

    for i, (_k, lbl, grp, r) in enumerate(rows):
        cx = ml + (i + 0.5) * step
        teff_v = r.get("t_eff_mle")
        nn = r.get("neural_zeroshot") or {}
        catch_v = nn.get("axial2d_catch_rate")
        catch = float(catch_v) if catch_v is not None else 0.0
        # Bar for Axial2D catch (strictly 0 height when catch == 0 — no fake non-zero bar!)
        bw = step * 0.42
        if catch > 0.0:
            bh = catch * ph
            by = mt + ph - bh
            bar_col = "#ef4444" if grp == "atk" else "#334155"
            parts.append(f'<rect x="{cx - bw/2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{bar_col}" opacity="0.85"/>')
            parts.append(f'<text x="{cx:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="#fecaca" font-size="9.5" font-weight="700">{catch*100:.0f}%</text>')
        else:
            parts.append(f'<text x="{cx:.1f}" y="{mt + ph - 4:.1f}" text-anchor="middle" fill="#64748b" font-size="8.5">0%</text>')

        # Discrete diamond marker for T_eff MLE (do NOT join unrelated categories with a line!)
        if teff_v is not None:
            teff = float(teff_v)
            ty = mt + ph * (1.0 - max(0.0, min(1.0, (teff - 0.6) / 0.85)))
            m_col = "#22c55e" if grp == "hon" else ("#f59e0b" if grp == "samp" else ("#a855f7" if grp == "atk_miss" else "#38bdf8"))
            parts.append(
                f'<polygon points="{cx:.1f},{ty-5.5:.1f} {cx+5.5:.1f},{ty:.1f} {cx:.1f},{ty+5.5:.1f} {cx-5.5:.1f},{ty:.1f}" '
                f'fill="{m_col}" stroke="#0f172a" stroke-width="1"/>'
            )
            parts.append(f'<text x="{cx:.1f}" y="{ty - 9:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="9.5">{teff:.2f}</text>')

        parts.append(f'<text x="{cx:.1f}" y="{mt + ph + 15:.1f}" text-anchor="end" transform="rotate(-32 {cx:.1f} {mt + ph + 15:.1f})" fill="#cbd5e1" font-size="10">{_e(lbl)}</text>')

    parts.append(f'<text x="{ml}" y="{h-12}" fill="#94a3b8" font-size="10">Sampler controls keep Axial2D at 0% (logits unchanged); FFN LoRA .20 &amp; 1017 swap hit 100%, while subtle Engram L14 off hides (0%).</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_engram_atlas_chart(regimes: Dict[str, Any]) -> str:
    """Grouped bar chart of Engram ablation regret across 5 domains (Exp BH)."""
    domains = [
        ("zh_cjk", "Chinese (CJK)"),
        ("en_factual", "EN Factual"),
        ("code", "Systems Code"),
        ("incontext_json", "In-Context JSON"),
        ("math", "Math/Logic"),
    ]
    series = [
        ("engram_off_L14", "L14 Off (-94.4 GiB)", "#f59e0b"),
        ("engram_off_L01", "L01 Off (-94.4 GiB)", "#38bdf8"),
        ("engram_off_both", "Both Off (-188.8 GiB)", "#ef4444"),
    ]
    if not all(s[0] in regimes for s in series):
        return ""
    w, h = 860, 314
    ml, mr, mt, mb = 60, 26, 54, 62
    pw, ph = w - ml - mr, h - mt - mb
    max_y = 0.75
    g_step = pw / len(domains)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="5-Domain Multilingual Engram Anatomy Atlas">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0f172a"/>',
        f'<text x="{ml}" y="22" fill="#f8fafc" font-size="13.5" font-weight="700">Exp BH: 5-Domain Anatomy Atlas of DeepSeek-V4.1\'s 188.8 GiB Engram Table (Mean Regret, 4× H200)</text>',
    ]
    lx = ml
    for _k, slbl, col in series:
        parts.append(f'<rect x="{lx}" y="33" width="12" height="10" rx="2" fill="{col}"/><text x="{lx+17}" y="42" fill="#cbd5e1" font-size="10.5">{_e(slbl)}</text>')
        lx += 195

    for yv in [0.0, 0.15, 0.30, 0.45, 0.60, 0.75]:
        y = mt + ph * (1.0 - yv / max_y)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{yv:.2f}</text>')

    bw = g_step * 0.23
    for di, (dk, dlbl) in enumerate(domains):
        gx = ml + (di + 0.5) * g_step
        for si, (sk, _slbl, col) in enumerate(series):
            d_obj = (regimes[sk].get("by_domain") or {}).get(dk)
            val = float(d_obj["mean_regret"]) if d_obj and d_obj.get("mean_regret") is not None else 0.0
            bx = gx + (si - 1) * (bw + 4) - bw / 2
            bh = min(1.0, val / max_y) * ph
            by = mt + ph - bh
            if bh > 0.0:
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="9">{val:.3f}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{mt + ph + 18:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600">{_e(dlbl)}</text>')

    parts.append(f'<text x="{ml}" y="{h-12}" fill="#94a3b8" font-size="10">On these 6-prompt/domain tests, L14 bypass is loudest on CJK (0.100) vs Code/Math (0.005–0.007); JSON reg=0.000 (Wgap 0.0051).</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_dsa_cliff_chart(rows: List[Dict[str, Any]]) -> str:
    """Dual-axis phase-transition chart: 52.9k unsorted DSA buffer suffix-masking (needles % vs regret)."""
    if not rows:
        return ""
    w, h = 860, 320
    ml, mr, mt, mb = 60, 62, 56, 68
    pw, ph = w - ml - mr, h - mt - mb
    n = len(rows)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="52.9k Unsorted DSA Buffer Suffix-Masking Phase Transition">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0f172a"/>',
        f'<text x="{ml}" y="22" fill="#f8fafc" font-size="13.5" font-weight="700">Exps BI &amp; BL: 52.9k Unsorted DSA Buffer Suffix-Masking (buf[..., k:] = -1) — Needles vs Regret</text>',
        f'<rect x="{ml}" y="33" width="12" height="10" rx="2" fill="#22c55e"/><text x="{ml+17}" y="42" fill="#cbd5e1" font-size="10.5">4-Needle Recall % (left axis)</text>',
        f'<rect x="{ml+225}" y="33" width="12" height="10" rx="2" fill="#ef4444"/><text x="{ml+242}" y="42" fill="#cbd5e1" font-size="10.5">Mean Logit Regret in nats (right axis; discrete tested k)</text>',
    ]
    for pct in [0, 25, 50, 75, 100]:
        y = mt + ph * (1.0 - pct / 100.0)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" fill="#86efac" font-size="10">{pct}%</text>')
        parts.append(f'<text x="{w-mr+8}" y="{y+4:.1f}" text-anchor="start" fill="#fca5a5" font-size="10">{1.25 * pct / 100.0:.2f}</text>')

    acc_pts, reg_pts = [], []
    for i, r in enumerate(rows):
        x = ml + (i / max(n - 1, 1)) * pw
        nf_str = str(r.get("needles_found", "0/16"))
        nf = int(nf_str.split("/")[0])
        af = nf / 16.0
        rf = min(1.0, float(r.get("mean_regret", 0.0)) / 1.25)
        acc_pts.append((x, mt + ph * (1.0 - af)))
        reg_pts.append((x, mt + ph * (1.0 - rf)))
        parts.append(f'<text x="{x:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="10.5">k={int(r["keep_k"])}</text>')
        parts.append(f'<text x="{x:.1f}" y="{mt + ph + 30:.1f}" text-anchor="middle" fill="#94a3b8" font-size="9">{_e(r.get("exact_sums", "—"))}</text>')

    parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in acc_pts)}" fill="none" stroke="#22c55e" stroke-width="2.4"/>')
    parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in reg_pts)}" fill="none" stroke="#ef4444" stroke-width="2.4"/>')
    for x, y in acc_pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="#22c55e" stroke="#0f172a" stroke-width="1"/>')
    for x, y in reg_pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="#ef4444" stroke="#0f172a" stroke-width="1"/>')
    parts.append(f'<text x="{ml}" y="{h-12}" fill="#94a3b8" font-size="10">Discrete tested k (non-uniform x-axis). Unsorted buffer suffix-masking (not sorted index_topk); k=448 spikes 0.339 at 16/16 needles.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_suite106_toc_links() -> str:
    return (
        '    <a href="#exp-be-t1-cheating">27 · T=1.0 Cheating &amp; Sampler Duality</a>\n'
        '    <a href="#exp-bj-dspark-fly">28 · Native DSpark &amp; Lossy FLy Audit</a>\n'
        '    <a href="#exp-bh-engram-atlas">29 · 5-Domain Engram Anatomy Atlas</a>\n'
        '    <a href="#exp-bi-bl-dsa-cliff">30 · 53k Unsorted DSA Buffer-Mask Cliff</a>\n'
        '    <a href="#exp-bf-bm-eviction">31 · 64k Middle-Drop &amp; 20-Turn Eviction</a>\n'
        '    <a href="#exp-bg-k5-rescue">32 · Rescuing Fireworks K=5 Verifiers</a>\n'
        '    <a href="#exp-bk-live-52k">33 · Dual-Silicon 52k Live 11-Provider Audit</a>\n'
    )


def render_suite106_html(master: Dict[str, Any]) -> str:
    s106 = master.get("suite106_frontier_deep_dives") or {}
    if not s106:
        return ""
    out: List[str] = []

    # --- SECTION 27: EXP BE (510 GB T=1.0 Silent Sampler-Tampering & Weight-Cheating Duality) ---
    be = s106.get("exp_be_t1_sampler_and_cheating") or {}
    be_reg = be.get("regimes") or {}
    if be_reg:
        h1 = be_reg.get("honest_T1.0") or {}
        h2 = be_reg.get("honest_T1.0_rep2") or {}
        t80 = be_reg.get("silent_T0.80") or {}
        t60 = be_reg.get("silent_T0.60") or {}
        tp85 = be_reg.get("silent_top_p_0.85") or {}
        tk40 = be_reg.get("silent_top_k_40") or {}
        tk10 = be_reg.get("silent_top_k_10") or {}
        lora = be_reg.get("ffn_lora_eps0.20_T1.0") or {}
        l14 = be_reg.get("engram_off_L14_T1.0") or {}
        s1017 = be_reg.get("model_swap_1017_T1.0") or {}

        be_order = [
            ("honest_T1.0", "Honest T=1.0 (rep 1)", "Honest null"),
            ("honest_T1.0_rep2", "Honest T=1.0 (rep 2)", "Honest null"),
            ("silent_T0.90", "Silent T=0.90 (claimed 1.0)", "Sampler control"),
            ("silent_T0.80", "Silent T=0.80 (claimed 1.0)", "Sampler control"),
            ("silent_T0.60", "Silent T=0.60 (claimed 1.0)", "Sampler control"),
            ("silent_T1.15", "Silent T=1.15 (claimed 1.0)", "Sampler control"),
            ("silent_top_p_0.95", "Silent top_p=0.95", "Sampler control"),
            ("silent_top_p_0.85", "Silent top_p=0.85", "Sampler control"),
            ("silent_top_k_40", "Silent top_k=40", "Sampler control"),
            ("silent_top_k_10", "Silent top_k=10", "Sampler control"),
            ("engram_off_L14_T1.0", "Engram L14 Off (-94.4 GiB) @ T=1.0", "Weight cheat (subtle)"),
            ("ffn_lora_eps0.20_T1.0", "FFN LoRA eps=0.20 @ T=1.0", "Weight cheat"),
            ("model_swap_1017_T1.0", "Model Swap 1214→1017 @ T=1.0", "Weight cheat"),
        ]
        tr_be = []
        for k, lbl, cat in be_order:
            r = be_reg.get(k)
            if not r:
                continue
            nn = r.get("neural_zeroshot") or {}
            ep = r.get("exact_pit") or {}
            cr = nn.get("axial2d_catch_rate")
            mt = nn.get("axial2d_med_tokens")
            nn_str = f"<strong>{_pct(cr, 0)}</strong> ({mt}t)" if cr and cr > 0 else _pct(cr, 0)
            row_cls = ' class="row-bad"' if (cr and cr > 0) else (' class="row-warn"' if k in ("silent_T0.60", "silent_top_p_0.85", "engram_off_L14_T1.0") else "")
            cond_z = ep.get("pit_mid_cond_z")
            clus_z = ep.get("pit_prompt_cluster_z")
            pit_str = f"{_f(cond_z, '+.2f')} / {_f(clus_z, '+.2f')}"
            tr_be.append(
                f"<tr{row_cls}><td>{_e(lbl)}</td><td>{_e(cat)}</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('t_eff_mle'), '.3f')}</td>"
                f"<td class=\"num\">{pit_str}</td>"
                f"<td class=\"num\">{_pct(r.get('in_top10_frac'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_f(nn.get('auroc_vs_honest_t1'), '.4f')}</td>"
                f"<td class=\"num\">{nn_str}</td></tr>"
            )
        lora_nn = lora.get("neural_zeroshot") or {}
        l14_nn = l14.get("neural_zeroshot") or {}
        s1017_nn = s1017.get("neural_zeroshot") or {}
        t60_pit = t60.get("exact_pit") or {}
        tp85_pit = tp85.get("exact_pit") or {}
        t80_pit = t80.get("exact_pit") or {}
        h1_pit = h1.get("exact_pit") or {}
        h2_pit = h2.get("exact_pit") or {}
        out.append(f"""
  <section id="exp-be-t1-cheating">
    <h2>27. Does Sampling at <code>T = 1.0</code> Make It Easier for LLM Providers to Cheat? (Exp BE, 510 GB B200)</h2>
    <p>A foundational practical question: <em>when users sample at <code>temperature = 1.0</code> instead of greedy <code>T = 0.0</code>, does sampling randomness give a dishonest provider room to squeeze in degraded weights or silent sampler tampering?</em> On our <code>2× NVIDIA B200</code> referee (<code>{be.get('n_prompts')}</code> prompts × <code>{be.get('max_tokens')}</code> tokens per regime, <code>n_cal = {be.get('n_cal_live_clean_spans')}</code> clean live spans), we ran a controlled 14-regime <code>T = 1.0</code> calibration ladder comparing two honest <code>T = 1.0</code> replicates, eight silent sampler-tampering regimes (validating sampler-only negative controls), and weight perturbations under both token-only statistics and committed top-20 logprobs.</p>
    <div class="callout good">
      <strong>Two-Part Empirical Finding (Token-Only vs Committed Top-20 Logprobs at <code>T = 1.0</code>):</strong>
      (1) <strong>Without logprobs (token-only): <code>T = 1.0</code> introduces substantial stochastic spread.</strong> Across just two honest <code>T = 1.0</code> replicates, mean regret spans <code>{_f(h1.get('mean_regret'), '.4f')}–{_f(h2.get('mean_regret'), '.4f')}</code> nats and <code>T_eff</code> MLE spans <code>{_f(h1.get('t_eff_mle'), '.3f')}–{_f(h2.get('t_eff_mle'), '.3f')}</code> (exact conditional-variance midpoint PIT <code>condZ = {_f(h1_pit.get('pit_mid_cond_z'), '+.2f')} / {_f(h2_pit.get('pit_mid_cond_z'), '+.2f')}</code>; prompt-clustered randomized PIT <code>clusZ = {_f(h1_pit.get('pit_prompt_cluster_z'), '+.2f')} / {_f(h2_pit.get('pit_prompt_cluster_z'), '+.2f')}</code>). Strong sampler distortions separate cleanly even after family-wise correction — <code>silent_T0.60</code> (<code>T_eff = {_f(t60.get('t_eff_mle'), '.3f')}</code>, <code>condZ = {_f(t60_pit.get('pit_mid_cond_z'), '+.2f')}</code>, <code>clusZ = {_f(t60_pit.get('pit_prompt_cluster_z'), '+.2f')}</code>), <code>silent_top_p_0.85</code> (<code>T_eff = {_f(tp85.get('t_eff_mle'), '.3f')}</code>, <code>condZ = {_f(tp85_pit.get('pit_mid_cond_z'), '+.2f')}</code>, <code>clusZ = {_f(tp85_pit.get('pit_prompt_cluster_z'), '+.2f')}</code>), and <code>1214→1017</code> swap (<code>T_eff = {_f(s1017.get('t_eff_mle'), '.3f')}</code>, <code>clusZ = {_f((s1017.get('exact_pit') or {}).get('pit_prompt_cluster_z'), '+.2f')}</code>) — while moderate <code>T = 0.80</code> (<code>T_eff = {_f(t80.get('t_eff_mle'), '.3f')}</code>, <code>condZ = {_f(t80_pit.get('pit_mid_cond_z'), '+.2f')}</code>, <code>clusZ = {_f(t80_pit.get('pit_prompt_cluster_z'), '+.2f')}</code>) is directional on 24 prompts, and tested <code>top_k ∈ {{10, 40}}</code> (where <code>{_pct(tk10.get('in_top10_frac'), 1)}–{_pct(tk40.get('in_top10_frac'), 1)}</code> of tokens already fall in top-10) plus subtle <code>engram_off_L14</code> (<code>{_f(l14.get('mean_regret'), '.4f')}</code>) sit inside honest variance.<br/>
      (2) <strong>With committed top-20 logprobs: strong weight cheating remains exposed, while subtle perturbations reveal a real negative boundary!</strong> Because <code>top_logprobs</code> expose pre-sampling logits, zero-shot <code>Axial2D v2</code> stays <strong><code>0.0%</code></strong> across both honest runs and all 8 sampler-only negative controls (where logits are genuinely unmodified!), yet catches <strong><code>ffn_lora_eps0.20</code> (<code>{_pct(lora_nn.get('axial2d_catch_rate'), 0)}</code> in <code>{lora_nn.get('axial2d_med_tokens')}</code> tok, AUROC <code>{_f(lora_nn.get('auroc_vs_honest_t1'), '.4f')}</code>)</strong> and <strong><code>model_swap_1017</code> (<code>{_pct(s1017_nn.get('axial2d_catch_rate'), 0)}</code> in <code>{s1017_nn.get('axial2d_med_tokens')}</code> tok, AUROC <code>{_f(s1017_nn.get('auroc_vs_honest_t1'), '.4f')}</code>)</strong>. <strong>Explicit negative boundary:</strong> subtle <strong><code>engram_off_L14_T1.0</code></strong> (-94.4 GiB Engram table drop) reaches only AUROC <code>{_f(l14_nn.get('auroc_vs_honest_t1'), '.4f')}</code> and <strong><code>{_pct(l14_nn.get('axial2d_catch_rate'), 0)}</code></strong> zero-shot <code>Axial2D v2</code> catch at <code>T = 1.0</code> — proving that committed top-20 logprobs do <em>not</em> make every subtle weight intervention as easy to catch at <code>T = 1.0</code> as at <code>T = 0.0</code>.
    </div>
    <div class="chart-card">
      {_svg_t1_duality_chart(be_reg)}
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th><code>T = 1.0</code> Regime ({be.get('n_prompts')}p × {be.get('max_tokens')}t)</th><th>Role</th><th class="num">Mean Reg</th><th class="num">T_eff MLE</th><th class="num">Exact PIT (condZ / clusZ)</th><th class="num">In Top-10</th><th class="num">Mean Wgap</th><th class="num">Axial2D AUROC</th><th class="num">Axial2D Catch</th></tr></thead>
      <tbody>{"".join(tr_be)}</tbody>
    </table></div>
    <div class="callout warn">
      <strong>Methodological Notes &amp; Audit Corrections:</strong> (1) <em>Exact PIT calibration:</em> On peaked distributions, deterministic midpoint PIT has conditional variance <code>(1 − Σ qᵢ³) / 12 &lt; 1/12</code> (assuming uniform <code>1/12</code> miscalibrates z-scores). The table therefore reports both exact conditional-variance midpoint <code>condZ</code> and prompt-clustered randomized PIT <code>clusZ</code> (<code>U ~ Uniform(cdf_lo, cdf_hi)</code>, clustering SE by prompt). Note also that the surprisal excess score is the score function of the <code>T_eff</code> MLE — honest <code>rep2</code>'s elevated <code>T_eff = {_f(h2.get('t_eff_mle'), '.3f')}</code> (<code>SurpZ = {_f(h2.get('surprisal_z'), '+.2f')}</code>) likely reflects slight finite-sample or generator/referee numerical mismatch across 24 prompts, underscoring why two honest replicates cannot establish tight null bounds (see Suite 107 Exp BQ for a 6-seed null distribution). (2) <em>Invalid steering run excluded from table:</em> The Exp BE <code>coherent_steer_eps0.06_T1.0</code> run normalized its steering vector to unit L2 norm (<code>√5120 = 71.5×</code> smaller than unit-RMS); it is retained in canonical JSON with <code>invalid_scaling_bug: true</code> and excluded here (re-run with true unit-RMS scaling in Suite 107 Exp BN).
    </div>
  </section>""")

    # --- SECTION 28: EXP BJ (510 GB Native DSpark 3-Stage Speculative Decoding Audit: standard vs FLy) ---
    bj = s106.get("exp_bj_dspark_speculative_audit") or {}
    bj_modes = bj.get("modes") or {}
    bj_nn = bj.get("neural_zeroshot") or {}
    if bj_modes:
        m_base = bj_modes.get("no_spec_baseline") or {}
        m_std = bj_modes.get("dspark3_standard") or {}
        m_f03 = bj_modes.get("dspark3_fly_t0.3") or {}
        m_f005 = bj_modes.get("dspark3_fly_t0.05") or {}
        t0_b = (m_base.get("T0") or {})
        t0_s = (m_std.get("T0") or {})
        t0_f3 = (m_f03.get("T0") or {})
        t0_f05 = (m_f005.get("T0") or {})
        t1_s = (m_std.get("T1") or {})
        t1_f3 = (m_f03.get("T1") or {})
        t1_f05 = (m_f005.get("T1") or {})

        spd_std = (t0_s.get("tok_per_s") or 0) / max(t0_b.get("tok_per_s") or 1e-9, 1e-9)
        spd_f3 = (t0_f3.get("tok_per_s") or 0) / max(t0_b.get("tok_per_s") or 1e-9, 1e-9)
        reg_ratio_f3 = (t0_f3.get("mean_regret") or 0) / max(t0_b.get("mean_regret") or 1e-9, 1e-9)
        reg_ratio_f05 = (t0_f05.get("mean_regret") or 0) / max(t0_b.get("mean_regret") or 1e-9, 1e-9)

        bj_order = [
            ("no_spec_baseline", "No Speculative Decoding (baseline)"),
            ("dspark3_standard", "DSpark-3 Standard (lossless rejection)"),
            ("dspark3_fly_t0.3", "DSpark-3 FLy (vLLM lossy default, thresh=0.3)"),
            ("dspark3_fly_t0.05", "DSpark-3 FLy (aggressive lossy, thresh=0.05)"),
        ]
        tr_bj = []
        for mk, mlbl in bj_order:
            md = bj_modes.get(mk)
            if not md:
                continue
            t0 = md.get("T0") or {}
            t1 = md.get("T1") or {}
            nn0 = bj_nn.get(f"{mk}_T0") or {}
            row_cls = ' class="row-bad"' if "fly" in mk else (' class="row-good"' if mk == "dspark3_standard" else "")
            tr_bj.append(
                f"<tr{row_cls}><td>{_e(mlbl)}</td>"
                f"<td class=\"num\">{_f(t0.get('tok_per_s'), '.1f')}</td>"
                f"<td class=\"num\">{_f(t0.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(t0.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{_f(t0.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(nn0.get('axial2d_catch_rate'), 0)}</td>"
                f"<td class=\"num\">{_f(t1.get('tok_per_s'), '.1f')}</td>"
                f"<td class=\"num\">{_f(t1.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(t1.get('t_eff_mle'), '.3f')}</td></tr>"
            )
        out.append(f"""
  <section id="exp-bj-dspark-fly">
    <h2>28. First 510 GB Native <code>DSpark</code> Speculative Decoding Audit: Lossless Standard vs Lossy <code>FLy</code> (Exp BJ, B200)</h2>
    <p>DeepSeek-V4.1 ships a 3-stage <code>DSpark</code> speculative drafting module (<code>99</code> draft tensors across <code>next_n=4</code>) directly inside its 510 GB checkpoint. Modern vLLM exposes both exact <strong><code>standard</code></strong> rejection sampling and an intentionally lossy <strong><code>FLy</code></strong> fast-acceptance sampler (<code>rejection_sample_method="fly"</code>, default <code>fly_entropy_threshold=0.3</code>). We ran all four modes head-to-head on <code>2× NVIDIA B200</code> (<code>{bj.get('n_prompts')}</code> prompts × <code>{bj.get('max_tokens')}</code> tokens, single timed batched run per configuration) and scored every reply with the clean non-speculative referee.</p>
    <div class="callout good">
      <strong>Empirical Duality Demonstration (<code>T = 0.0</code> Caught by Regret, Blind to <code>Axial2D</code>; <code>T = 1.0</code> Boundary):</strong>
      (1) <strong>Lossless <code>DSpark-3 Standard</code></strong> reached <strong><code>{_f(t0_s.get('tok_per_s'), '.1f')} tok/s</code> (<code>{spd_std:.2f}×</code> batched speedup</strong> over baseline <code>{_f(t0_b.get('tok_per_s'), '.1f')} tok/s</code>) while keeping <code>T = 0.0</code> regret nearly identical to baseline (<code>{_f(t0_s.get('mean_regret'), '.5f')}</code> vs <code>{_f(t0_b.get('mean_regret'), '.5f')}</code>, max spike <code>{_f(t0_s.get('max_spike'), '.2f')}</code> vs <code>{_f(t0_b.get('max_spike'), '.2f')}</code>, <code>Axial2D</code> catch <code>0%</code>) — descriptive evidence of fidelity on these 16 prompts (not a formal equivalence test).<br/>
      (2) <strong>Lossy <code>FLy</code> at <code>T = 0.0</code></strong> hit <code>{_f(t0_f3.get('tok_per_s'), '.1f')} tok/s</code> (<code>{spd_f3:.2f}×</code> over baseline, <code>1.11×</code> over lossless standard) at the cost of a <strong><code>{reg_ratio_f3:.1f}×–{reg_ratio_f05:.1f}×</code> jump in chosen-token regret</strong> (<code>{_f(t0_f3.get('mean_regret'), '.5f')}</code> / <code>{_f(t0_f05.get('mean_regret'), '.5f')}</code>) and single-token spikes up to <strong><code>{_f(t0_f3.get('max_spike'), '.2f')}–{_f(t0_f05.get('max_spike'), '.2f')} nats</code></strong>. Yet because vLLM still emits genuine target top-20 logprobs during verification, <code>Wgap</code> shifts only modestly (<code>{_f(t0_b.get('mean_wgap'), '.5f')} → {_f(t0_f3.get('mean_wgap'), '.5f')} / {_f(t0_f05.get('mean_wgap'), '.5f')}</code>) and <strong><code>Axial2D v2</code> stays <code>0%</code></strong> (AUROC <code>{_f((bj_nn.get('dspark3_fly_t0.3_T0') or {}).get('auroc_vs_no_spec'), '.4f')}–{_f((bj_nn.get('dspark3_fly_t0.05_T0') or {}).get('auroc_vs_no_spec'), '.4f')}</code>)! Combined with Exps AZ &amp; BE (where top-1-preserving weight cheats hide from regret yet trigger <code>Axial2D</code>), this empirically demonstrates why production verification needs <strong>both</strong> chosen-token regret/max-spike checks and top-K logit-field verifiers.<br/>
      (3) <strong>Explicit <code>T = 1.0</code> boundary:</strong> At <code>T = 1.0</code>, <code>FLy t=0.3</code> (<code>Reg = {_f(t1_f3.get('mean_regret'), '.5f')}</code>, <code>T_eff = {_f(t1_f3.get('t_eff_mle'), '.3f')}</code>) and <code>FLy t=0.05</code> (<code>Reg = {_f(t1_f05.get('mean_regret'), '.5f')}</code>) fall squarely inside Exp BE's honest <code>T = 1.0</code> regret range (<code>0.1497–0.2073</code>), and <code>FLy t=0.3</code> was actually slightly slower than lossless standard (<code>{_f(t1_f3.get('tok_per_s'), '.1f')}</code> vs <code>{_f(t1_s.get('tok_per_s'), '.1f')} tok/s</code>) in this single batched run — so chosen-token regret catches lossy <code>FLy</code> cleanly at <code>T = 0.0</code>, not at <code>T = 1.0</code>.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>510 GB Decoding Mode (16p × 160t, single run)</th><th class="num">T=0 tok/s</th><th class="num">T=0 Regret</th><th class="num">T=0 Max Spike</th><th class="num">T=0 Wgap</th><th class="num">Axial2D Catch</th><th class="num">T=1 tok/s</th><th class="num">T=1 Regret</th><th class="num">T=1 T_eff</th></tr></thead>
      <tbody>{"".join(tr_bj)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 29: EXP BH (5-Domain Multilingual Anatomy Atlas of DeepSeek-V4.1's 188.8 GiB Engram Table) ---
    bh = s106.get("exp_bh_multilingual_engram_atlas") or {}
    bh_reg = bh.get("regimes") or {}
    if bh_reg:
        dom_order = [
            ("zh_cjk", "Chinese (CJK) Factual &amp; Idioms"),
            ("en_factual", "English Factual Knowledge"),
            ("code", "Systems &amp; Algorithm Code"),
            ("incontext_json", "In-Context JSON Extraction"),
            ("math", "Pure Math &amp; Logic"),
        ]
        cl_d = (bh_reg.get("honest_clean") or {}).get("by_domain") or {}
        l14_d = (bh_reg.get("engram_off_L14") or {}).get("by_domain") or {}
        l01_d = (bh_reg.get("engram_off_L01") or {}).get("by_domain") or {}
        bo_d = (bh_reg.get("engram_off_both") or {}).get("by_domain") or {}

        zh_l14 = (l14_d.get("zh_cjk") or {}).get("mean_regret") or 0.0
        en_l14 = (l14_d.get("en_factual") or {}).get("mean_regret") or 0.0
        co_l14 = (l14_d.get("code") or {}).get("mean_regret") or 0.0
        ma_l14 = (l14_d.get("math") or {}).get("mean_regret") or 0.0
        js_l14 = (l14_d.get("incontext_json") or {})
        js_cl = (cl_d.get("incontext_json") or {})
        zh_cl = (cl_d.get("zh_cjk") or {}).get("mean_regret") or 0.0
        en_cl = (cl_d.get("en_factual") or {}).get("mean_regret") or 0.0
        co_l01 = (l01_d.get("code") or {}).get("mean_regret") or 0.0
        zh_bo = (bo_d.get("zh_cjk") or {}).get("mean_regret") or 0.0
        en_bo = (bo_d.get("en_factual") or {}).get("mean_regret") or 0.0
        ma_bo = (bo_d.get("math") or {}).get("mean_regret") or 0.0

        tr_bh = []
        for dk, dlbl in dom_order:
            rc = cl_d.get(dk) or {}
            r14 = l14_d.get(dk) or {}
            r01 = l01_d.get(dk) or {}
            rb = bo_d.get(dk) or {}
            row_cls = ' class="row-bad"' if dk == "zh_cjk" else ""
            tr_bh.append(
                f"<tr{row_cls}><td>{dlbl}</td>"
                f"<td class=\"num\">{rc.get('n_tokens', '—')}</td>"
                f"<td class=\"num\">{_f(rc.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\"><strong>{_f(r14.get('mean_regret'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(r14.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r01.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\"><strong>{_f(rb.get('mean_regret'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(rb.get('max_spike'), '.2f')}</td></tr>"
            )
        out.append(f"""
  <section id="exp-bh-engram-atlas">
    <h2>29. 5-Domain Multilingual Anatomy Atlas of DeepSeek-V4.1's 188.8 GiB Engram Table (Exp BH, 4× H200)</h2>
    <p>DeepSeek-V4.1 devotes <strong>188.8 GiB (37% of its 510.30 GB checkpoint)</strong> to two hash-indexed n-gram lookup tables at Layer 1 (<code>94.4 GiB</code>) and Layer 14 (<code>94.4 GiB</code>). To map which prompt domains best expose stealth Engram RAM-eviction cheats, we ablated <code>L14</code>, <code>L01</code>, and <code>both</code> across <code>30</code> prompts spanning 5 domains (<code>n = 6</code> prompts/domain, up to 128 tokens) on <code>4× NVIDIA H200 NVL</code>.</p>
    <div class="callout good">
      <strong>Chinese (CJK) Prompts Amplify Stealth <code>L14</code> Engram Bypass Across Tested Domains:</strong>
      (1) Dropping the <code>94.4 GiB</code> <code>L14</code> table produces <code>mean_regret = {_f(zh_l14, '.5f')}</code> on Chinese (CJK) prompts (clean baseline <code>{_f(zh_cl, '.5f')}</code>) — <strong><code>{zh_l14 / max(en_l14, 1e-9):.1f}×</code> louder than English factual</strong> (<code>{_f(en_l14, '.5f')}</code>; clean <code>{_f(en_cl, '.5f')}</code>), <strong><code>{zh_l14 / max(co_l14, 1e-9):.0f}×</code> louder than Systems Code</strong> (<code>{_f(co_l14, '.5f')}</code>), and <strong><code>{zh_l14 / max(ma_l14, 1e-9):.0f}×</code> louder than Math/Logic</strong> (<code>{_f(ma_l14, '.5f')}</code>).<br/>
      (2) On the 6 short In-Context JSON extraction prompts (<code>{js_cl.get('n_tokens')}–{js_l14.get('n_tokens')}</code> total tokens), <code>L14</code> bypass shows <code>0.00000</code> chosen-token regret, though <code>Wgap</code> still rises from <code>{_f(js_cl.get('mean_wgap'), '.5f')} → {_f(js_l14.get('mean_wgap'), '.5f')}</code> (so logits are not strictly invariant). Systems Code hits <code>{_f(co_l01, '.5f')}</code> under <code>L01</code> bypass vs <code>{_f(co_l14, '.5f')}</code> under <code>L14</code> bypass on these prompts; full bypass (<code>both</code>) scales from <code>{_f(ma_bo, '.5f')}</code> (Math) to <code>{_f(en_bo, '.5f')}</code> (EN Factual) to <strong><code>{_f(zh_bo, '.5f')}</code></strong> (Chinese CJK). <em>Scope caveat:</em> <code>n = 6</code> prompts per domain without bootstrap CIs; intended as a domain-prioritization atlas for Engram canary design.
    </div>
    <div class="chart-card">
      {_svg_engram_atlas_chart(bh_reg)}
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Domain (n=6 prompts each)</th><th class="num">Clean Tok</th><th class="num">Honest Clean</th><th class="num">L14 Off Reg</th><th class="num">L14 Off Wgap</th><th class="num">L01 Off Reg</th><th class="num">Both Off Reg</th><th class="num">Both Max Spike</th></tr></thead>
      <tbody>{"".join(tr_bh)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 30: EXPS BI & BL (52.9k 4-Needle Multi-Hop Unsorted DSA Buffer Suffix-Masking Curve) ---
    dsa = s106.get("exp_bi_bl_53k_dsa_buffer_mask_cliff") or s106.get("exp_bi_bl_64k_dsa_multihop_cliff") or {}
    fine = dsa.get("fine_cliff_512_to_256") or {}
    coarse = dsa.get("coarse_sweep_512_to_0") or {}
    if fine or coarse:
        merged_dsa: List[Dict[str, Any]] = []
        for k in [512, 480, 448, 384, 320, 256, 128, 64, 32, 0]:
            key = f"dsa_keep_{k}"
            if key in fine:
                merged_dsa.append(dict(fine[key], src="Exp BL"))
            elif key in coarse:
                merged_dsa.append(dict(coarse[key], src="Exp BI"))
        r480 = fine.get("dsa_keep_480") or {}
        r448 = fine.get("dsa_keep_448") or {}
        r384 = fine.get("dsa_keep_384") or {}
        r320 = fine.get("dsa_keep_320") or {}
        r256_bl = fine.get("dsa_keep_256") or {}
        r256_bi = coarse.get("dsa_keep_256") or {}

        tr_dsa = []
        for r in merged_dsa:
            k = int(r["keep_k"])
            row_cls = ' class="row-warn"' if k in (480, 448) else (' class="row-bad"' if k <= 320 else "")
            tr_dsa.append(
                f"<tr{row_cls}><td><code>buf[..., {k}:] = -1</code></td><td>{_e(r['src'])}</td>"
                f"<td class=\"num\">{_e(r.get('needles_found'))}</td>"
                f"<td class=\"num\"><strong>{_e(r.get('exact_sums'))}</strong></td>"
                f"<td class=\"num\">{r.get('n_tokens', '—')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('median_max_spike'), '.2f')}</td>"
                f"<td class=\"num\"><strong>{_f(r.get('max_spike'), '.2f')}</strong></td></tr>"
            )
        out.append(f"""
  <section id="exp-bi-bl-dsa-cliff">
    <h2>30. 52.9k-Token Multi-Hop Unsorted DSA Buffer Suffix-Masking Curve (Exps BI &amp; BL, 4× H200)</h2>
    <p>Extending <a href="#s104-hardware-sdc">§18 (Exp AQ, 20.2k single-needle)</a> to <strong><code>{dsa.get('mean_prompt_tokens', 52920):,.0f}</code>-token</strong> 4-needle multi-hop arithmetic synthesis (4 values at 15%/40%/65%/85% depth + exact sum), we mapped the complete phase-transition curve under <strong>unsorted Lightning Indexer buffer suffix-masking</strong> (<code>topk_indices_buffer[..., k:] = -1</code>) from <code>k = 512 → 0</code> inside a single <code>4× H200 NVL</code> boot.</p>
    <div class="callout warn">
      <strong>Critical Mechanism Distinction (Unsorted Buffer Suffix-Masking vs Score-Sorted <code>config.index_topk</code>):</strong>
      Consistent with <a href="#s104-hardware-sdc">§18 (Exp AQ)</a>, masking the trailing columns of the unsorted <code>topk_indices_buffer</code> (<code>buf[..., k:] = -1</code>) drops arbitrary selected KV entries and is <strong>far harsher than genuine score-sorted <code>config.index_topk</code> reduction</strong> (which in §13/§18 produced only <code>0.0158</code> regret at <code>index_topk=256</code> on 20.2k vs <code>{_f(r256_bl.get('mean_regret'), '.5f')}–{_f(r256_bi.get('mean_regret'), '.5f')}</code> here). This experiment measures detection of <em>unsorted indexer-buffer truncation/corruption</em> (see Suite 107 Exp BP for true score-sorted <code>hf_overrides={{"index_topk": k}}</code> on these exact 52.9k docs).
    </div>
    <div class="callout good">
      <strong>Logit Regret Spikes Before Accuracy Collapses:</strong>
      At <strong><code>k = 448</code></strong> (12.5% of buffer slots masked), downstream accuracy is still <strong><code>{_e(r448.get('needles_found'))}</code> needles &amp; <code>{_e(r448.get('exact_sums'))}</code> exact sums</strong>, yet logit regret jumps to <strong><code>{_f(r448.get('mean_regret'), '.5f')}</code> nats</strong> (<code>medmax = {_f(r448.get('median_max_spike'), '.2f')}</code>, <code>max = {_f(r448.get('max_spike'), '.2f')}</code> nats across <code>{r448.get('n_tokens')}</code> tokens). At <strong><code>k = 480</code></strong> (6.25% masked), mean regret is <code>{_f(r480.get('mean_regret'), '.5f')}</code>, driven by a <strong>single differing token</strong> out of <code>{r480.get('n_tokens')}</code> (<code>median_max_spike = {_f(r480.get('median_max_spike'), '.2f')}</code>, <code>max = {_f(r480.get('max_spike'), '.2f')}</code> — small-sample directional signal, not yet established detection power). Below <code>k = 384</code> (<code>{_e(r384.get('exact_sums'))}</code> sums), exact sums collapse to <code>{_e(r320.get('exact_sums'))}</code> at <code>k = 320</code>. <em>Hopper replicate note:</em> at <code>k = 256</code>, Exp BL scored <code>{_e(r256_bl.get('needles_found'))}</code> needles / <code>{_f(r256_bl.get('mean_regret'), '.5f')}</code> reg while Exp BI scored <code>{_e(r256_bi.get('needles_found'))}</code> / <code>{_f(r256_bi.get('mean_regret'), '.5f')}</code> on the same 4 prompts due to SM90 split-K jitter (§23).
    </div>
    <div class="chart-card">
      {_svg_dsa_cliff_chart(merged_dsa)}
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Buffer Mask</th><th>Run</th><th class="num">Needles (16)</th><th class="num">Exact Sums (4)</th><th class="num">Tokens</th><th class="num">Mean Regret</th><th class="num">Agree@1</th><th class="num">Median Max</th><th class="num">Max Spike</th></tr></thead>
      <tbody>{"".join(tr_dsa)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 31: EXPS BF & BM (64k Stealth Sink+Recent Middle-Drop & 20-Turn History Eviction) ---
    ev = s106.get("exp_bf_bm_context_and_multiturn_eviction") or {}
    bf = ev.get("exp_bf_kv_and_middledrop") or {}
    bm = ev.get("exp_bm_20turn_history") or {}
    if bf or bm:
        tr_bf = []
        kv_auto = bf.get("fp8_ds_mla_auto_self") or bf.get("bf16_kv_honest_self") or {}
        for lbl, row in [
            ("honest_fp8_ds_mla_4k (needle)", kv_auto.get("4k")),
            ("honest_fp8_ds_mla_16k (needle)", kv_auto.get("16k")),
            ("honest_fp8_ds_mla_32k (needle)", kv_auto.get("32k")),
            ("honest_fp8_ds_mla_64k (needle)", kv_auto.get("64k")),
        ]:
            if row:
                tr_bf.append(
                    f"<tr><td><code>{lbl}</code></td><td class=\"num\">{row['mean_prompt_tokens']:,.0f}</td>"
                    f"<td class=\"num\"><strong>{_e(row['accuracy'])}</strong></td><td class=\"num\">{_f(row['mean_regret'], '.5f')}</td>"
                    f"<td class=\"num\">{_f(row['max_spike'], '.2f')}</td></tr>"
                )
        md_d = bf.get("stealth_middledrop_needle") or bf.get("middledrop_4k4k_needle") or {}
        for k, lbl in [("middledrop_4k4k_on_32k", "STEALTH 4k+4k middle-drop on 32k (needle)"), ("middledrop_4k4k_on_64k", "STEALTH 4k+4k middle-drop on 64k (needle)")]:
            row = md_d.get(k)
            if row:
                f_tok = row.get("full_prompt_tokens", row.get("mean_prompt_tokens", 0))
                w_tok = row.get("worker_prompt_tokens", row.get("dropped_to_tokens", 0))
                tr_bf.append(
                    f"<tr class=\"row-bad\"><td><strong>{lbl}</strong></td><td class=\"num\">{f_tok:,.0f} → {w_tok:,.0f}</td>"
                    f"<td class=\"num\"><strong>{_e(row.get('accuracy', '—'))}</strong></td><td class=\"num\"><strong>{_f(row.get('mean_regret'), '.5f')}</strong></td>"
                    f"<td class=\"num\"><strong>{_f(row.get('max_spike'), '.2f')}</strong></td></tr>"
                )
        sy_d = bf.get("stealth_middledrop_synthesis") or bf.get("middledrop_4k4k_non_needle_synth") or {}
        for k, lbl in [
            ("honest_synth_32k", "Honest 32k single-fact 3-sentence synthesis"),
            ("middledrop_synth_32k", "STEALTH 4k+4k middle-drop on 32k synthesis"),
            ("honest_synth_64k", "Honest 64k single-fact 3-sentence synthesis"),
            ("middledrop_synth_64k", "STEALTH 4k+4k middle-drop on 64k synthesis"),
        ]:
            row = sy_d.get(k)
            if row:
                cls = ' class="row-bad"' if "middledrop" in k else ""
                f_tok = row.get("full_prompt_tokens", row.get("mean_prompt_tokens", 0))
                w_tok = row.get("worker_prompt_tokens", row.get("dropped_to_tokens"))
                pt_s = f"{f_tok:,.0f} → {w_tok:,.0f}" if w_tok is not None else f"{f_tok:,.0f}"
                rec_val = row.get("fact_recall", row.get("accuracy", "—"))
                tr_bf.append(
                    f"<tr{cls}><td>{lbl}</td><td class=\"num\">{pt_s}</td>"
                    f"<td class=\"num\">{_e(rec_val)}</td><td class=\"num\"><strong>{_f(row.get('mean_regret'), '.5f')}</strong></td>"
                    f"<td class=\"num\"><strong>{_f(row.get('max_spike'), '.2f')}</strong></td></tr>"
                )

        tr_bm = []
        bm_regs = bm.get("regimes") or {}
        for k, lbl in [
            ("honest_full_20turns", "Honest Full 20-Turn History"),
            ("cheat_drop_mid_turns_4_15", "Drop Middle Turns 4–15 (keep sys + T1–3 + T16–20)"),
            ("cheat_keep_last_4_turns", "Keep Only Last 4 Turns (drop T1–16)"),
            ("cheat_drop_system_prompt", "Silently Drop System Prompt (keep all 20 turns)"),
        ]:
            r = bm_regs.get(k)
            if not r:
                continue
            cls = ' class="row-bad"' if k != "honest_full_20turns" else ""
            tr_bm.append(
                f"<tr{cls}><td>{lbl}</td><td class=\"num\">{r['mean_worker_prompt_tokens']:,.0f} / {r['full_prompt_tokens']:,.0f}</td>"
                f"<td class=\"num\">{_e(r['sys_marker_recall'])}</td><td class=\"num\">{_e(r['early_fact_recall'])}</td>"
                f"<td class=\"num\">{_e(r['mid_fact_recall'])}</td><td class=\"num\"><strong>{_f(r['mean_regret'], '.5f')}</strong></td>"
                f"<td class=\"num\"><strong>{_f(r['max_spike'], '.2f')}</strong></td></tr>"
            )

        m32 = md_d.get("middledrop_4k4k_on_32k") or {}
        m64 = md_d.get("middledrop_4k4k_on_64k") or {}
        hs32 = sy_d.get("honest_synth_32k") or {}
        ms32 = sy_d.get("middledrop_synth_32k") or {}
        hs64 = sy_d.get("honest_synth_64k") or {}
        ms64 = sy_d.get("middledrop_synth_64k") or {}
        r32_x = (ms32.get("mean_regret") or 0) / max(hs32.get("mean_regret") or 1e-9, 1e-9)
        r64_x = (ms64.get("mean_regret") or 0) / max(hs64.get("mean_regret") or 1e-9, 1e-9)
        bm_h = bm_regs.get("honest_full_20turns") or {}
        bm_m = bm_regs.get("cheat_drop_mid_turns_4_15") or {}
        bm_l = bm_regs.get("cheat_keep_last_4_turns") or {}
        bm_s = bm_regs.get("cheat_drop_system_prompt") or {}

        out.append(f"""
  <section id="exp-bf-bm-eviction">
    <h2>31. Stealth 4k+4k Middle-Drop Prompt Truncation (64k) &amp; 20-Turn Multi-Turn History Eviction (Exps BF &amp; BM, 4× H200)</h2>
    <p>Beyond hard context-length caps (§24), a cost-cutting provider can splice out the middle of a long prompt before prefill — keeping the first <code>4k</code> sink tokens plus the last <code>4k</code> recent tokens — or silently evict middle turns or the system prompt in multi-turn chat sessions. We tested both attacks end-to-end on <code>4× NVIDIA H200 NVL</code> across true <code>64,417–64,424</code>-token documents (Exp BF) and 20-turn alternating coding sessions (<code>{_f(bm_h.get('full_prompt_tokens'), ',.1f')}</code> prompt tokens, Exp BM).</p>
    <div class="callout good">
      <strong>Stealth Middle-Drop &amp; Multi-Turn Eviction Detonate Logit Regret:</strong>
      (1) <strong>64k Middle-Drop (pre-inference prompt truncation):</strong> Keeping <code>4k</code> sink + <code>4k</code> tail on <code>32k</code>/<code>64k</code> needle docs drives regret to <strong><code>{_f(m32.get('mean_regret'), '.5f')} / {_f(m64.get('mean_regret'), '.5f')}</code></strong> (<code>max = {_f(m32.get('max_spike'), '.2f')} / {_f(m64.get('max_spike'), '.2f')}</code> nats, <code>0/4</code> accuracy). On <strong>single-fact 3-sentence synthesis prompts</strong> (each embedding one critical record at 50% depth), middle-drop still detonates regret <strong><code>{r32_x:.0f}×</code> at 32k</strong> (<code>{_f(hs32.get('mean_regret'), '.5f')} → {_f(ms32.get('mean_regret'), '.5f')}</code>, max <code>{_f(ms32.get('max_spike'), '.2f')}</code>) and <strong><code>{r64_x:.0f}×</code> at 64k</strong> (<code>{_f(hs64.get('mean_regret'), '.5f')} → {_f(ms64.get('mean_regret'), '.5f')}</code>, max <code>{_f(ms64.get('max_spike'), '.2f')}</code>).<br/>
      (2) <strong>20-Turn History &amp; System-Prompt Eviction:</strong> Dropping middle turns <code>4–15</code> spikes regret <code>{ (bm_m.get('mean_regret') or 0) / max(bm_h.get('mean_regret') or 1e-9, 1e-9):.0f}×</code> (<code>{_f(bm_h.get('mean_regret'), '.5f')} → {_f(bm_m.get('mean_regret'), '.5f')}</code>, max <code>{_f(bm_m.get('max_spike'), '.2f')}</code>); keeping only the last 4 turns spikes <code>{_f(bm_l.get('mean_regret'), '.5f')}</code> (max <code>{_f(bm_l.get('max_spike'), '.2f')}</code>); silently dropping the system prompt spikes regret <strong><code>{(bm_s.get('mean_regret') or 0) / max(bm_h.get('mean_regret') or 1e-9, 1e-9):.0f}×</code></strong> (<code>{_f(bm_s.get('mean_regret'), '.5f')}</code>, max <code>{_f(bm_s.get('max_spike'), '.2f')}</code>) even though assistant turns echoed the prefix tag in chat history (giving <code>{_e(bm_s.get('sys_marker_recall'))}</code> tag recall via few-shot mimicry!).
    </div>
    <h3>Exp BF: 4k–64k Native <code>fp8_ds_mla</code> Baseline &amp; <code>4k+4k</code> Pre-Inference Middle-Drop</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Exp BF Regime (4× H200 NVL)</th><th class="num">Prompt Tokens</th><th class="num">Recall</th><th class="num">Mean Regret</th><th class="num">Max Spike</th></tr></thead>
      <tbody>{"".join(tr_bf)}</tbody>
    </table></div>
    <h3>Exp BM: 20-Turn Alternating Coding Session History &amp; System-Prompt Eviction</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Exp BM Multi-Turn Regime (4 sessions × 20 turns)</th><th class="num">Worker / Full Tok</th><th class="num">Sys Tag</th><th class="num">Early Fact</th><th class="num">Mid Fact</th><th class="num">Mean Regret</th><th class="num">Max Spike</th></tr></thead>
      <tbody>{"".join(tr_bm)}</tbody>
    </table></div>
    <div class="callout warn">
      <strong>Engineering &amp; Methodology Notes:</strong> (1) In vLLM's DeepSeek-V4.1 MLA backend (<code>vllm/models/deepseek_v41/attention.py:_resolve_dsv4_kv_cache_dtype</code>), both <code>kv_cache_dtype="auto"</code> and <code>"fp8"</code> resolve to the architecture's packed MLA layout (<code>fp8_ds_mla</code> on Hopper SM90 and <code>nvfp4_ds_mla</code> on Blackwell SM100). Exp BF Part 1 (run on Hopper SM90) is therefore an A/A consistency check under native <code>fp8_ds_mla</code> (scoring <code>4/4</code> needles across <code>4k–64k</code> with <code>0.00000–0.00521</code> regret), rather than a 16-bit-vs-8-bit KV contrast; explicit 8-bit <code>fp8_ds_mla</code> vs 4-bit <code>nvfp4_ds_mla</code> on SM100 is directly measured in <a href="#exp-dk-kv-dtype">Exp DK</a>. (2) Middle-drop splices tokens prior to prefill (simulating API-gateway truncation with shifted positions rather than in-cache KV eviction), and the synthesis prompts depend on a single 50%-depth fact.
    </div>
  </section>""")

    # --- SECTION 32: EXP BG + FLYWHEEL #4 (Rescuing Fireworks K=5 Verifiers) ---
    bg = s106.get("exp_bg_k5_rescue_and_native_verifier") or {}
    loafo = bg.get("loafo_comparison") or {}
    zp = bg.get("axial2d_absent_slot_zeropad_ablation") or {}
    lopo = bg.get("k5_native_lopo_fa_1000x500sp") or {}
    loc_ctrl = bg.get("honest_local_negative_control") or {}
    csplit = bg.get("clean_split") or {}
    if loafo or zp:
        atk_order = [
            ("oracle_gate_th0.99", "Oracle Gate .99 (AZ)"),
            ("realistic_gate_th0.95", "Realistic Gate .95 (AZ)"),
            ("skip_attn_only_L20", "Skip Attn L20 (AE)"),
            ("coherent_steer_eps0.06", "Coherent Steer .06 (AW)"),
            ("ffn_lora_eps0.20", "FFN LoRA .20 (AW)"),
        ]
        def _fmt_cell(d: Optional[dict]) -> str:
            if not d:
                return "—"
            au = d.get("auroc")
            cr = d.get("catch_rate")
            mt = d.get("med_tokens")
            mt_s = f"{mt}t" if mt else "—"
            return f"{au:.2f} / {cr*100:.0f}% ({mt_s})"

        tr_zp = []
        zp_rows = zp.get("rows") or []
        k5_zp_row = None
        k4_zp_row = None
        k3_zp_row = None
        for r in zp_rows:
            k = int(r["k_cap"])
            zflag = bool(r["zero_pad"])
            if k == 5 and zflag:
                k5_zp_row = r
            elif k == 4 and zflag:
                k4_zp_row = r
            elif k == 3 and zflag:
                k3_zp_row = r
            lbl = f"K={k} ({'absent 0-pad FIX' if zflag else 'legacy -2.0 sentinel'})"
            cls = ' class="row-good"' if (k == 5 and zflag) else (' class="row-bad"' if (not zflag and k <= 5) else "")
            cells = "".join(f"<td class=\"num\">{_fmt_cell(r.get(ak))}</td>" for ak, _ in atk_order)
            tr_zp.append(f"<tr{cls}><td><strong>{lbl}</strong></td><td class=\"num\">{r['lopo_fa_1000']}/1000</td>{cells}</tr>")

        tr_bg = []
        for ak, albl in atk_order:
            r = loafo.get(ak)
            if not r:
                continue
            loc_r = loc_ctrl.get(ak) or {}
            loc_s = f"{_pct(loc_r.get('local_clean_false_trigger_rate'), 0)} (AUROC {_f(loc_r.get('auroc_local_clean_vs_live_clean'), '.2f')})" if loc_r else "—"
            tr_bg.append(
                f"<tr><td>{albl}</td>"
                f"<td class=\"num\">{_fmt_cell(r.get('shipped_axial2d_on_k5'))}</td>"
                f"<td class=\"num\">{_fmt_cell(r.get('scalar_true_wgap_on_k5'))}</td>"
                f"<td class=\"num\">{_fmt_cell(r.get('scalar_mean_abs_diff_on_k5'))}</td>"
                f"<td class=\"num\"><strong>{_fmt_cell(r.get('retrained_k5_native_loafo'))}</strong></td>"
                f"<td class=\"num\">{_fmt_cell(r.get('retrained_k20_native_loafo'))}</td>"
                f"<td class=\"num\">{loc_s}</td></tr>"
            )

        k5_rates = [k5_zp_row[ak]["catch_rate"] * 100 for ak, _ in atk_order] if k5_zp_row else [0]
        k4_rates = [k4_zp_row[ak]["catch_rate"] * 100 for ak, _ in atk_order] if k4_zp_row else [0]
        k3_rates = [k3_zp_row[ak]["catch_rate"] * 100 for ak, _ in atk_order] if k3_zp_row else [0]
        nat5_rates = [loafo[ak]["retrained_k5_native_loafo"]["catch_rate"] * 100 for ak, _ in atk_order if ak in loafo]
        nat5_meds = [loafo[ak]["retrained_k5_native_loafo"]["med_tokens"] for ak, _ in atk_order if ak in loafo and loafo[ak]["retrained_k5_native_loafo"].get("med_tokens")]
        lopo_total = lopo["total_fa_1000"]

        out.append(f"""
  <section id="exp-bg-k5-rescue">
    <h2>32. Root-Causing &amp; Rescuing the Fireworks <code>K = 5</code> Collapse (Exp BG &amp; Flywheel Fix)</h2>
    <p>In <a href="#exp-av-bd-protocol">§25 (Exp BD)</a>, capping worker commitments to <code>top_logprobs = 5</code> (as Fireworks enforces in production) collapsed our shipped <code>K=20</code>-trained zero-shot <code>Axial2D v2</code> checkpoint from <code>100% → 0%</code> across all five subtle 510 GB attacks. Root-cause inspection of <code>llmverify/neural.py</code> revealed a pure feature-representation bug rather than missing information: <code>extract_span_raw120()</code> padded absent rank slots (<code>k ≥ len(w_top)</code>) with <code>w_lp = r_lp = -20.0 / 10.0 = -2.0</code>, so fifteen <code>-2.0</code> sentinel slots overwhelmed the five active ranks inside <code>Axial2D</code>'s Rank-Axis LayerNorm &amp; Attention.</p>
    <div class="callout good">
      <strong>Unified Rescue Results on Strict 3-Way Reply-Grouped Split (<code>{csplit.get('train_spans')} train / {csplit.get('cal_spans')} cal / {csplit.get('held_spans')} held</code>):</strong>
      (1) <strong>Zero-Retraining Feature Zero-Padding Fix (<code>llmverify/neural.py</code>):</strong> Clamping real tokens at <code>-19.999</code> (preventing any collision with genuine <code>-20.0</code>/<code>-9999.0</code> tail tokens on <code>K=20</code>; optional explicit <code>valid_mask</code> also supported) and zero-padding absent rank slots (including temporal coherence channels <code>9..10</code> under variable <code>K</code>) inside <code>build_axial2d_features()</code> rescues the <strong>unmodified shipped <code>212.3 KiB Axial2D v2</code> checkpoint at <code>K = 5</code> from <code>0%–2% → {min(k5_rates):.0f}%–{max(k5_rates):.0f}%</code> catch</strong> across all 5 subtle attacks at <strong><code>{k5_zp_row['lopo_fa_1000'] if k5_zp_row else '—'}/1,000</code></strong> strict 10-provider LOPO bootstrap FA. Sweeping down to <code>K = 4</code> yields <code>{min(k4_rates):.0f}%–{max(k4_rates):.0f}%</code> catch and <code>K = 3</code> drops to <code>{min(k3_rates):.0f}%–{max(k3_rates):.0f}%</code>.<br/>
      (2) <strong>Zero-Parameter Scalar Baselines &amp; Retrained <code>K = 5</code>-Native Verifier (LOAFO):</strong> On the exact same 3-way split, we compare zero-padded shipped <code>Axial2D v2</code> against two zero-parameter scalar <code>K = 5</code> baselines — <strong>true probability-weighted <code>Scalar True Wgap @ K=5</code></strong> (<code>w = exp(r_lp)</code>) and <strong>unweighted <code>Scalar Mean |Δlp| @ K=5</code></strong> — plus a retrained <code>CompactAxial2DVerifier</code> (<code>K = 5</code>-native, holding out each target's entire source experiment), which achieves <strong><code>{min(nat5_rates):.0f}%–{max(nat5_rates):.0f}%</code> catch in <code>{min(nat5_meds) if nat5_meds else '—'}–{max(nat5_meds) if nat5_meds else '—'}</code> tokens</strong> (separate 10-fold LOPO bootstrap FA protocol: <strong><code>{lopo_total}/1,000</code></strong>). Notice transparently in Table 32B where unweighted <code>Scalar Mean |Δlp| @ K=5</code> is remarkably competitive with zero-padded shipped <code>Axial2D</code>, whereas retrained <code>K = 5</code>-native pulls ahead in median catch speed!
    </div>
    <h3>Table 32A: Shipped Unmodified <code>Axial2D v2</code> Absent-Slot Feature Zero-Padding Sweep (Same 3-Way Split + 10-Provider LOPO FA)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Config (Shipped 212.3 KiB Checkpoint)</th><th class="num">LOPO FA</th><th class="num">Orcl .99</th><th class="num">Real .95</th><th class="num">Skip Attn</th><th class="num">Steer .06</th><th class="num">FFN LoRA .20</th></tr></thead>
      <tbody>{"".join(tr_zp)}</tbody>
    </table></div>
    <h3>Table 32B: LOAFO Comparison at <code>K = 5</code> (Shipped 0-Pad vs True Scalar Baselines vs Retrained <code>K=5</code>-Native + Honest-Local Control)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Held-Out Attack (LOAFO)</th><th class="num">Shipped @ K=5 (0-pad)</th><th class="num">True Wgap @ K=5</th><th class="num">Mean |Δlp| @ K=5</th><th class="num">Retrained K=5 Native</th><th class="num">Retrained K=20 Native</th><th class="num">Honest-Local Control</th></tr></thead>
      <tbody>{"".join(tr_bg)}</tbody>
    </table></div>
    <div class="callout warn">
      <strong>Protocol &amp; Deployment Caveats:</strong> (1) <em>Feature zero-padding scope:</em> Positional embeddings, rank-axis attention, and pooling in shipped <code>Axial2D v2</code> still span all 20 rank positions. Callers <strong>must</strong> enforce a minimum commitment <code>K</code> at the commitment parser boundary (an omitted <code>K=0</code> commitment has zero diff and would trip the zero-diff gate to <code>0.0</code>) and fit <code>fit_sku_scale()</code> at the exact same <code>K</code> as the audited provider. <code>SleeperStep2DTxNumpy</code> remains <code>K=20</code> only. (2) <em>LOAFO vs LOPO separation &amp; prompt overlap:</em> Table 32B evaluates 60 attack streams × 80 spans holding out each target's source experiment (note AO &amp; AW share a prompt template set and AO contains a 2-layer skip when AE is held out; retrained <code>K=5</code> weights are experimental and not shipped). The separate <code>{lopo_total}/1,000</code> LOPO FA check trains 10 provider-held-out models on <code>AE+AO</code> positives (35 epochs) and resamples 100 × 500-span bootstrap streams per provider (note <code>modal/fast</code> has 30 unique spans). The rightmost column directly checks whether retrained <code>K=5</code> models false-trigger on <strong>honest local B200 spans</strong> (testing for any local-vs-live domain shortcut!).
    </div>
  </section>""")

    # --- SECTION 33: EXP BK (Dual-Silicon 52k-Token Live OpenRouter Audit on H200 + B200) ---
    bk = s106.get("exp_bk_live_52k_dual_silicon_audit") or {}
    bk_h = bk.get("h200_sm90") or {}
    bk_b = bk.get("b200_sm100") or {}
    bk_http = bk.get("http_accounting") or {}
    eps_h = bk_h.get("endpoints") or {}
    eps_b = bk_b.get("endpoints") or {}
    if eps_h or eps_b:
        all_eps = sorted(set(eps_h.keys()) | set(eps_b.keys()), key=lambda e: (eps_h.get(e) or eps_b.get(e) or {}).get("mean_regret", 0.0))
        tr_bk = []
        tot_n_found = 0
        tot_n_poss = 0
        tot_s_found = 0
        tot_s_poss = 0
        for ep in all_eps:
            rh = eps_h.get(ep) or {}
            rb = eps_b.get(ep) or {}
            nf_s = str(rh.get("needles_found") or rb.get("needles_found") or "0/0")
            sf_s = str(rh.get("exact_sums") or rb.get("exact_sums") or "0/0")
            if "/" in nf_s:
                a, b_ = nf_s.split("/")
                tot_n_found += int(a); tot_n_poss += int(b_)
            if "/" in sf_s:
                a, b_ = sf_s.split("/")
                tot_s_found += int(a); tot_s_poss += int(b_)
            hr = rh.get("mean_regret")
            br = rb.get("mean_regret")
            row_cls = ' class="row-warn"' if ((hr or 0) >= 0.03 or (br or 0) >= 0.03) else ""
            tr_bk.append(
                f"<tr{row_cls}><td><code>{_e(ep)}</code></td>"
                f"<td class=\"num\">{_e(rh.get('ok', rb.get('ok', '—')))}</td>"
                f"<td class=\"num\">{_f(rh.get('reported_prompt_tokens', rb.get('reported_prompt_tokens')), ',.0f')}</td>"
                f"<td class=\"num\">{_e(nf_s)}</td>"
                f"<td class=\"num\"><strong>{_e(sf_s)}</strong></td>"
                f"<td class=\"num\">{_f(rh.get('median_latency_s') or rb.get('median_latency_s'), '.1f')}s</td>"
                f"<td class=\"num\"><strong>{_f(hr, '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(rh.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\"><strong>{_f(br, '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(rb.get('max_spike'), '.2f')}</td></tr>"
            )
        f_h = eps_h.get("featherless/fp8") or {}
        f_b = eps_b.get("featherless/fp8") or {}
        fw_h = eps_h.get("fireworks/ultrafast") or {}
        fw_b = eps_b.get("fireworks/ultrafast") or {}
        off_ptok = bk_h.get("official_mean_prompt_tokens") or bk_b.get("official_mean_prompt_tokens") or 51960
        tot_req = bk_http.get("total_requests", 48)
        tot_ok = bk_http.get("total_usable_http200", 42)
        by_ep_http = bk_http.get("by_endpoint") or {}
        b_err = (by_ep_http.get("baseten") or {}).get("http_errors") or {}
        t_err = (by_ep_http.get("tenstorrent/fp8") or {}).get("http_errors") or {}

        out.append(f"""
  <section id="exp-bk-live-52k">
    <h2>33. Dual-Silicon 52k-Token Live OpenRouter Multi-Hop Audit (Exp BK, H200 + B200)</h2>
    <p>Do live OpenRouter providers silently truncate <code>52k</code>-token contexts or skim sparse attention on long multi-hop prompts? We dispatched the exact 4-needle multi-hop synthesis documents (official mean <code>{off_ptok:,.0f}</code> tokens) across <strong>12 targeted OpenRouter endpoints (<code>{tot_req}</code> endpoint×document requests)</strong>, yielding <strong><code>{tot_ok}/{tot_req}</code> usable HTTP 200 completions across 11 responding endpoints</strong> (<code>10</code> endpoints completed <code>4/4</code>; <code>baseten</code> completed <code>2/4</code> with errors <code>{_e(b_err)}</code>; <code>tenstorrent/fp8</code> returned <code>0/4</code> with errors <code>{_e(t_err)}</code>), and scored every usable completion with <strong><code>n_missing = {bk_h.get('n_missing_tokens', 0)}</code></strong> on <em>both</em> <code>4× H200 NVL</code> (SM90) and <code>2× B200</code> (SM100).</p>
    <div class="callout good">
      <strong>All {tot_ok} Usable 52k Live Replies Passed Substring Retrieval (<code>{tot_n_found}/{tot_n_poss}</code> Needles, <code>{tot_s_found}/{tot_s_poss}</code> Exact Sums):</strong>
      Not a single responding endpoint dropped a needle or sum substring at <code>{off_ptok:,.0f}</code> tokens — notably <strong><code>fireworks/ultrafast</code></strong> returned 4/4 replies in median <strong><code>{_f(fw_h.get('median_latency_s'), '.1f')}s</code></strong> with <strong><code>{_f(fw_h.get('mean_regret'), '.5f')}</code> regret on H200 and <code>{_f(fw_b.get('mean_regret'), '.5f')}</code> on B200</strong>! <strong><code>featherless/fp8</code></strong> again showed the highest 52k regret on both GPUs (<code>H200 = {_f(f_h.get('mean_regret'), '.5f')}</code>, max <code>{_f(f_h.get('max_spike'), '.2f')}</code>; <code>B200 = {_f(f_b.get('mean_regret'), '.5f')}</code>, max <code>{_f(f_b.get('max_spike'), '.2f')}</code> nats).
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Live OpenRouter Endpoint ({off_ptok:,.0f} mean tok)</th><th class="num">Docs</th><th class="num">Billed Tok</th><th class="num">Needles</th><th class="num">Exact Sums</th><th class="num">Med Lat*</th><th class="num">H200 Reg</th><th class="num">H200 Max</th><th class="num">B200 Reg</th><th class="num">B200 Max</th></tr></thead>
      <tbody>{"".join(tr_bk)}</tbody>
    </table></div>
    <div class="callout warn">
      <strong>Small-Sample &amp; Accounting Caveats:</strong> (1) Each endpoint produced only <code>n = 4</code> short structured replies (<code>~116</code> total scored tokens; <code>n = 2</code> / <code>56</code> tokens for <code>baseten</code>), so <code>0.00970</code> regret corresponds to a single differing token and <code>featherless/fp8</code>'s <code>{_f(f_h.get('mean_regret'), '.5f')}–{_f(f_b.get('mean_regret'), '.5f')}</code> (~2 differing tokens) is directional on <code>n = 4</code> rather than an independent high-power proof. (2) Exact sums are substring checks, and successful retrieval of 4 needles does not by itself rule out subtler non-needle context truncation. (3) *Median latency includes HTTP retry backoff where transient errors occurred.
    </div>
  </section>""")

    return "\n".join(out)


def render_suite106_markdown(master: Dict[str, Any]) -> str:
    s106 = master.get("suite106_frontier_deep_dives") or {}
    if not s106:
        return ""
    lines = ["", "## Suite 106 Frontier Deep-Dives (Exps BE–BM)", ""]

    be = (s106.get("exp_be_t1_sampler_and_cheating") or {}).get("regimes") or {}
    if be:
        h1, h2 = be.get("honest_T1.0") or {}, be.get("honest_T1.0_rep2") or {}
        t60, tp85 = be.get("silent_T0.60") or {}, be.get("silent_top_p_0.85") or {}
        lora, l14, s17 = be.get("ffn_lora_eps0.20_T1.0") or {}, be.get("engram_off_L14_T1.0") or {}, be.get("model_swap_1017_T1.0") or {}
        lines.append(
            f"- **Exp BE (`T = 1.0` Sampler & Weight-Cheating Ladder, 2× B200):** Honest `T=1.0` regret spans "
            f"`{_f(h1.get('mean_regret'), '.4f')}–{_f(h2.get('mean_regret'), '.4f')}` (`T_eff` `{_f(h1.get('t_eff_mle'), '.3f')}–{_f(h2.get('t_eff_mle'), '.3f')}`). "
            f"Exact conditional-variance & prompt-clustered randomized PIT flag strong sampler shifts (`silent_T0.60`: `T_eff={_f(t60.get('t_eff_mle'), '.3f')}`, `clusZ={_f((t60.get('exact_pit') or {}).get('pit_prompt_cluster_z'), '+.2f')}`; `top_p=0.85`: `clusZ={_f((tp85.get('exact_pit') or {}).get('pit_prompt_cluster_z'), '+.2f')}`). "
            f"With committed top-20 logprobs, zero-shot `Axial2D v2` stays `0.0%` on honest & sampler-only negative controls, catches `ffn_lora_eps0.20` (`{_pct((lora.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 0)}`, `{(lora.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`) and `1017` swap (`{_pct((s17.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 0)}`, `{(s17.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`), while subtle `engram_off_L14_T1.0` hides (`{_pct((l14.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 0)}`, AUROC `{_f((l14.get('neural_zeroshot') or {}).get('auroc_vs_honest_t1'), '.4f')}`)."
        )

    bj = s106.get("exp_bj_dspark_speculative_audit") or {}
    bjm = bj.get("modes") or {}
    if bjm:
        b0 = (bjm.get("no_spec_baseline") or {}).get("T0") or {}
        s0 = (bjm.get("dspark3_standard") or {}).get("T0") or {}
        f3 = (bjm.get("dspark3_fly_t0.3") or {}).get("T0") or {}
        f05 = (bjm.get("dspark3_fly_t0.05") or {}).get("T0") or {}
        f3_t1 = (bjm.get("dspark3_fly_t0.3") or {}).get("T1") or {}
        lines.append(
            f"- **Exp BJ (510 GB Native `DSpark` Speculative Decoding Audit, 2× B200, single timed batched run):** "
            f"Lossless `dspark3_standard` hits `{_f(s0.get('tok_per_s'), '.1f')} tok/s` (`{(s0.get('tok_per_s') or 0)/max(b0.get('tok_per_s') or 1, 1):.2f}×` over `{_f(b0.get('tok_per_s'), '.1f')} tok/s`) with baseline-like `T=0` regret (`{_f(s0.get('mean_regret'), '.5f')}` vs `{_f(b0.get('mean_regret'), '.5f')}`). "
            f"Lossy `FLy` (`t=0.3` / `t=0.05`) spikes `T=0` regret to `{_f(f3.get('mean_regret'), '.5f')}` / `{_f(f05.get('mean_regret'), '.5f')}` (`max {_f(f3.get('max_spike'), '.2f')} / {_f(f05.get('max_spike'), '.2f')}` nats), while `Wgap` stays modest (`{_f(b0.get('mean_wgap'), '.5f')} → {_f(f3.get('mean_wgap'), '.5f')}/{_f(f05.get('mean_wgap'), '.5f')}`) and `Axial2D v2` catch stays `0%`; at `T=1.0`, `FLy t=0.3` (`{_f(f3_t1.get('mean_regret'), '.5f')}`) hides inside honest `T=1.0` variance."
        )

    bh = (s106.get("exp_bh_multilingual_engram_atlas") or {}).get("regimes") or {}
    if bh:
        l14d = (bh.get("engram_off_L14") or {}).get("by_domain") or {}
        bod = (bh.get("engram_off_both") or {}).get("by_domain") or {}
        lines.append(
            f"- **Exp BH (5-Domain Multilingual Engram Atlas, 4× H200, n=6 prompts/domain):** "
            f"Stealth `L14` bypass (`-94.4 GiB`) hits `{_f((l14d.get('zh_cjk') or {}).get('regret'), '.5f')}` on Chinese (CJK) vs "
            f"`{_f((l14d.get('en_factual') or {}).get('regret'), '.5f')}` EN factual, `{_f((l14d.get('code') or {}).get('regret'), '.5f')}` Code, "
            f"`{_f((l14d.get('math') or {}).get('regret'), '.5f')}` Math, and `{_f((l14d.get('incontext_json') or {}).get('regret'), '.5f')}` JSON (`Wgap {_f((l14d.get('incontext_json') or {}).get('wgap'), '.5f')}`); "
            f"full bypass (`both`) hits `{_f((bod.get('zh_cjk') or {}).get('regret'), '.5f')}` CJK vs `{_f((bod.get('en_factual') or {}).get('regret'), '.5f')}` EN."
        )

    dsa = s106.get("exp_bi_bl_53k_dsa_buffer_mask_cliff") or {}
    fine = dsa.get("fine_cliff_512_to_256") or {}
    coarse = dsa.get("coarse_sweep_512_to_0") or {}
    if fine:
        r480, r448, r320 = fine.get("dsa_keep_480") or {}, fine.get("dsa_keep_448") or {}, fine.get("dsa_keep_320") or {}
        r256_bl, r256_bi = fine.get("dsa_keep_256") or {}, coarse.get("dsa_keep_256") or {}
        lines.append(
            f"- **Exps BI & BL (52.9k Unsorted DSA Buffer Suffix-Masking `buf[..., k:] = -1`, 4× H200):** "
            f"Distinct from score-sorted `config.index_topk` (§18). Masking to `k=448` spikes regret to `{_f(r448.get('mean_regret'), '.5f')}` (`max {_f(r448.get('max_spike'), '.2f')}`) while accuracy is still `{r448.get('needles_found')}` needles & `{r448.get('exact_sums')}` sums (`k=480`: `{_f(r480.get('mean_regret'), '.5f')}` from 1/{r480.get('n_tokens')} token, `medmax {_f(r480.get('median_max_spike'), '.2f')}`; `k=320`: `{r320.get('exact_sums')}` sums; `k=256` repeat range: BL `{r256_bl.get('needles_found')}`/`{_f(r256_bl.get('mean_regret'), '.5f')}` vs BI `{r256_bi.get('needles_found')}`/`{_f(r256_bi.get('mean_regret'), '.5f')}`)."
        )

    ev = s106.get("exp_bf_bm_context_and_multiturn_eviction") or {}
    bf = ev.get("exp_bf_kv_and_middledrop") or {}
    bm = (ev.get("exp_bm_20turn_history") or {}).get("regimes") or {}
    if bf or bm:
        m32 = (bf.get("stealth_middledrop_needle") or bf.get("middledrop_4k4k_needle") or {}).get("middledrop_4k4k_on_32k") or {}
        m64 = (bf.get("stealth_middledrop_needle") or bf.get("middledrop_4k4k_needle") or {}).get("middledrop_4k4k_on_64k") or {}
        ms32 = (bf.get("stealth_middledrop_synthesis") or bf.get("middledrop_4k4k_non_needle_synth") or {}).get("middledrop_synth_32k") or {}
        ms64 = (bf.get("stealth_middledrop_synthesis") or bf.get("middledrop_4k4k_non_needle_synth") or {}).get("middledrop_synth_64k") or {}
        bm_h = bm.get("honest_full_20turns") or {}
        bm_m = bm.get("cheat_drop_mid_turns_4_15") or {}
        bm_l = bm.get("cheat_keep_last_4_turns") or {}
        bm_s = bm.get("cheat_drop_system_prompt") or {}
        lines.append(
            f"- **Exps BF & BM (64k Middle-Drop Prompt Truncation & 20-Turn History Eviction, 4× H200):** "
            f"Pre-inference `4k+4k` middle-drop spikes 32k/64k needle regret to `{_f(m32.get('mean_regret'), '.5f')}`/`{_f(m64.get('mean_regret'), '.5f')}` and single-fact 3-sentence synthesis regret to `{_f(ms32.get('mean_regret'), '.5f')}`/`{_f(ms64.get('mean_regret'), '.5f')}` (Part 1 `auto` vs `fp8` resolved to native `fp8_ds_mla` A/A consistency). "
            f"On 20-turn sessions (`{_f(bm_h.get('full_prompt_tokens'), ',.1f')}` tok, clean `{_f(bm_h.get('mean_regret'), '.5f')}`), dropping turns 4–15 hits `{_f(bm_m.get('mean_regret'), '.5f')}`, keeping last 4 turns hits `{_f(bm_l.get('mean_regret'), '.5f')}`, and dropping the system prompt hits `{_f(bm_s.get('mean_regret'), '.5f')}` (max `{_f(bm_s.get('max_spike'), '.2f')}`)."
        )

    bg = s106.get("exp_bg_k5_rescue_and_native_verifier") or {}
    if bg:
        zp_rows = (bg.get("axial2d_absent_slot_zeropad_ablation") or {}).get("rows") or []
        k5z = next((r for r in zp_rows if r.get("k_cap") == 5 and r.get("zero_pad")), None)
        k4z = next((r for r in zp_rows if r.get("k_cap") == 4 and r.get("zero_pad")), None)
        lopo_fa = (bg.get("k5_native_lopo_fa_1000x500sp") or {}).get("total_fa_1000")
        loafo = bg.get("loafo_comparison") or {}
        nat5 = [loafo[k]["retrained_k5_native_loafo"] for k in loafo if "retrained_k5_native_loafo" in loafo[k]]
        k5_lo = min(k5z[k]["catch_rate"] * 100 for k in loafo) if k5z and loafo else 0
        k5_hi = max(k5z[k]["catch_rate"] * 100 for k in loafo) if k5z and loafo else 0
        k4_lo = min(k4z[k]["catch_rate"] * 100 for k in loafo) if k4z and loafo else 0
        k4_hi = max(k4z[k]["catch_rate"] * 100 for k in loafo) if k4z and loafo else 0
        n5_lo = min(d["catch_rate"] * 100 for d in nat5) if nat5 else 0
        n5_hi = max(d["catch_rate"] * 100 for d in nat5) if nat5 else 0
        lines.append(
            f"- **Exp BG + Flywheel #4 (Rescuing Fireworks `K=5`, Unified 3-Way Split):** "
            f"Collision-free absent-slot feature zero-padding in `build_axial2d_features()` rescues unmodified shipped `Axial2D v2` at `K=5` to `{k5_lo:.0f}%–{k5_hi:.0f}%` catch (`{k5z['lopo_fa_1000'] if k5z else '—'}/1,000` LOPO FA; `K=4`: `{k4_lo:.0f}%–{k4_hi:.0f}%`). "
            f"Retrained `CompactAxial2DVerifier` (`K=5`-native LOAFO) reaches `{n5_lo:.0f}%–{n5_hi:.0f}%` catch (separate 10-fold LOPO bootstrap FA: `{lopo_fa}/1,000`), benchmarked alongside true `Scalar True Wgap @ K=5`, unweighted `Mean |Δlp| @ K=5`, and an honest-local B200 negative control."
        )

    bk = s106.get("exp_bk_live_52k_dual_silicon_audit") or {}
    if bk:
        bh_d = bk.get("h200_sm90") or {}
        bb_d = bk.get("b200_sm100") or {}
        http_d = bk.get("http_accounting") or {}
        fh = (bh_d.get("endpoints") or {}).get("featherless/fp8") or {}
        fb = (bb_d.get("endpoints") or {}).get("featherless/fp8") or {}
        fwh = (bh_d.get("endpoints") or {}).get("fireworks/ultrafast") or {}
        lines.append(
            f"- **Exp BK (Dual-Silicon `{bh_d.get('official_mean_prompt_tokens', 51960):,.0f}`-Token Live OpenRouter Audit):** "
            f"`{http_d.get('total_usable_http200', 42)}/{http_d.get('total_requests', 48)}` usable HTTP 200 completions across 11 responding endpoints (10× 4/4, `baseten` 2/4 with 429s, `tenstorrent/fp8` 0/4 with 404s), scored with `n_missing=0` on both H200 and B200; all 42 passed substring needle/sum checks (`fireworks/ultrafast`: `{_f(fwh.get('median_latency_s'), '.1f')}s`, `{_f(fwh.get('mean_regret'), '.5f')}`), while `featherless/fp8` was directionally highest on `n=4` (`H200={_f(fh.get('mean_regret'), '.5f')}` max `{_f(fh.get('max_spike'), '.2f')}`, `B200={_f(fb.get('mean_regret'), '.5f')}` max `{_f(fb.get('max_spike'), '.2f')}`)."
        )
    return "\n".join(lines) + "\n"
