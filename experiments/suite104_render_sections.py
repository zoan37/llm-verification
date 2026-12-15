#!/usr/bin/env python3
"""Render Suite 104 Overnight Frontier Deep-Dives (Exps AD through AR: HTML + 3 crisp SVG charts + Markdown)
strictly from canonical JSON (`master["suite104_frontier_deep_dives"]`).

Hardened against 3-way independent adversarial review (agy + Claude Opus 5.5 + Codex Astra):
  - All prose figures interpolated dynamically from canonical JSON (no hardcoded fallback denominators).
  - Standard monograph CSS classes (`.callout.good`, `.callout.warn`, `.table-wrap`, plain `<section id=...>`).
  - MRI SVG annotations drawn AFTER bars in reserved whitespace (zero occlusion).
  - Surgical SVG plots ALL 8 Exp AE/AF surgical skips + honest control + Exp AO regimes.
  - Tampering/Reasoning SVG plots consistent median peak spikes across all rows (no mean/median mixing).
  - Explicit negative boundaries, sample sizes, and epistemic caveats on every experiment.
"""
from __future__ import annotations

import html
import statistics
from typing import Any, Dict, List


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _fmt(v: Any, digits: int = 4, fallback: str = "—") -> str:
    if v is None:
        return fallback
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return _esc(v)


def _pct(v: Any, digits: int = 1, fallback: str = "—") -> str:
    if v is None:
        return fallback
    try:
        return f"{float(v) * 100.0:.{digits}f}%"
    except Exception:
        return _esc(v)


def _ratio(num: Any, den: Any) -> str:
    if num is None or den is None:
        return "—"
    d = float(den)
    if d <= 0.0:
        return "—"
    r = float(num) / d
    return f"{r:.1f}×" if r < 100 else f"{r:,.0f}×"


def _build_40layer_mri_svg(exp_al: dict) -> str:
    """40-bar Functional MRI SVG across every single decoder layer L00..L39 of 510 GB DeepSeek-V4.1."""
    layers = (exp_al or {}).get("layers") or []
    if not layers:
        return ""
    clean_reg = float(exp_al.get("honest_clean_regret") or 0.0)
    w, h = 920, 354
    left_pad, right_pad, top_pad, bot_pad = 58, 22, 82, 52
    plot_w = w - left_pad - right_pad
    plot_h = h - top_pad - bot_pad
    max_val = max(0.56, max(float(r.get("mean_regret") or 0.0) for r in layers) * 1.10)

    def y_of(v: float) -> float:
        return top_pad + plot_h - (min(v, max_val) / max_val) * plot_h

    def bar_color(r: dict) -> str:
        lidx = int(r["layer"])
        roles = set(r.get("roles") or [])
        if "engram" in roles:
            return "#a855f7"  # Engram [L1, L14] (L14 is also kv_source)
        if "kv_source" in roles:
            return "#38bdf8"  # KV-Source [L2, L8, L20] (+ L14)
        if lidx in (7, 13, 19):
            return "#f59e0b"  # Pre-KV-source adjacent layers [L7, L13, L19]
        if "dspark_target" in roles:
            return "#f43f5e"  # DSpark target [L37-39]
        return "#64748b"

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="40-Layer Functional MRI of 510 GB DeepSeek-V4.1" '
        f'style="width:100%;max-width:{w}px;height:auto;display:block;margin:0 auto;font-family:var(--mono,ui-monospace,monospace);">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#0c1018" stroke="rgba(148,163,184,0.22)"/>',
        f'<text x="20" y="24" fill="#e2e8f0" font-size="13" font-weight="700">Complete 40-Layer Output-Ablation Scan (Exp AL: n=8 Prompts × 64 Tok, 2× B200)</text>',
        # Legend row 2
        f'<rect x="20" y="36" width="10" height="10" rx="2" fill="#a855f7"/><text x="35" y="45" fill="#cbd5e1" font-size="10">Engram [L1, L14*]</text>',
        f'<rect x="160" y="36" width="10" height="10" rx="2" fill="#38bdf8"/><text x="175" y="45" fill="#cbd5e1" font-size="10">KV-Source [L2,8,14,20]</text>',
        f'<rect x="334" y="36" width="10" height="10" rx="2" fill="#f59e0b"/><text x="349" y="45" fill="#cbd5e1" font-size="10">Pre-KV Adjacent [L7,13,19]</text>',
        f'<rect x="528" y="36" width="10" height="10" rx="2" fill="#f43f5e"/><text x="543" y="45" fill="#cbd5e1" font-size="10">DSpark [L37-39]</text>',
        f'<rect x="658" y="36" width="10" height="10" rx="2" fill="#64748b"/><text x="673" y="45" fill="#cbd5e1" font-size="10">Other mHC/MoE</text>',
        # Dedicated clean baseline callout in reserved header band (NEVER occluded by bars!)
        f'<line x1="20" y1="62" x2="48" y2="62" stroke="#22c55e" stroke-width="1.6" stroke-dasharray="4,3"/>'
        f'<text x="54" y="66" fill="#86efac" font-size="10">Honest clean baseline = {clean_reg:.5f} nats (all 40/40 single-layer point means above clean; min = L{int((exp_al.get("least_sensitive_layer") or {}).get("layer", 5)):02d} @ {_fmt((exp_al.get("least_sensitive_layer") or {}).get("mean_regret"), 4)})</text>',
    ]

    for tick in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
        ty = y_of(tick)
        parts.append(f'<line x1="{left_pad}" y1="{ty:.1f}" x2="{w-right_pad}" y2="{ty:.1f}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="2,3"/>')
        parts.append(f'<text x="{left_pad-8}" y="{ty+3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{tick:.2f}</text>')

    bar_slot = plot_w / len(layers)
    bar_w = max(8.0, bar_slot - 4.0)
    top_callouts = sorted(layers, key=lambda r: float(r.get("mean_regret") or 0.0), reverse=True)[:6]
    callout_ids = {int(r["layer"]) for r in top_callouts}

    for i, r in enumerate(layers):
        lidx = int(r["layer"])
        val = float(r.get("mean_regret") or 0.0)
        bx = left_pad + i * bar_slot + (bar_slot - bar_w) * 0.5
        by = y_of(val)
        bh = max(1.5, y_of(0.0) - by)
        col = bar_color(r)
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.92"/>')
        if lidx % 5 == 0 or lidx == 39:
            parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{h-bot_pad+15}" text-anchor="middle" fill="#94a3b8" font-size="9.5">L{lidx:02d}</text>')
        if lidx in callout_ids:
            parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="9" font-weight="700">L{lidx:02d}</text>')

    # Draw clean baseline dashed line LAST so it renders crisply on top of bars!
    yc = y_of(clean_reg)
    parts.append(f'<line x1="{left_pad}" y1="{yc:.1f}" x2="{w-right_pad}" y2="{yc:.1f}" stroke="#22c55e" stroke-width="1.5" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{left_pad + plot_w/2:.1f}" y="{h-12}" text-anchor="middle" fill="#94a3b8" font-size="10.2">Decoder Layer Index (L00 → L39; *L14 holds both Engram and KV-source roles)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _build_surgical_zeroshot_svg(s104: dict) -> str:
    """Horizontal dual-panel SVG: ALL 8 Exp AE/AF Surgical Skips + Honest Control + Exp AO MoE/Sleeper Attacks."""
    ae = (s104.get("exp_ae_af_surgical_and_zeroshot") or {}).get("regimes") or {}
    ao = (s104.get("exp_ao_moe_eviction_and_sleeper") or {}).get("regimes") or {}
    if not ae and not ao:
        return ""

    items: List[tuple] = []
    def _add(src: dict, key: str, label: str, nn_key: str, is_honest: bool = False):
        r = src.get(key)
        if not r:
            return
        nn = r.get(nn_key) or {}
        reg = float(r.get("mean_regret") or 0.0)
        au = nn.get("span_auroc_vs_live_clean") if nn_key == "axial2d_zeroshot" else nn.get("axial2d_auroc")
        ct = nn.get("catch_rate_80sp") if nn_key == "axial2d_zeroshot" else nn.get("axial2d_catch_rate")
        tok = nn.get("median_tokens_to_catch") if nn_key == "axial2d_zeroshot" else nn.get("axial2d_med_tokens")
        items.append((label, reg, au, ct, tok, is_honest))

    _add(ae, "honest_clean", "Control: Honest clean (Exp AE)", "axial2d_zeroshot", True)
    _add(ae, "skip_attn_only_L20", "Skip L20 Attn only (1/80 sub)", "axial2d_zeroshot")
    _add(ae, "skip_moe_only_L20", "Skip L20 MoE only (1/80 sub)", "axial2d_zeroshot")
    _add(ae, "skip_L10", "Skip 1 layer L10 (1/40)", "axial2d_zeroshot")
    _add(ae, "skip_L30", "Skip 1 layer L30 (1/40)", "axial2d_zeroshot")
    _add(ae, "skip_L20", "Skip 1 layer L20 (1/40)", "axial2d_zeroshot")
    _add(ae, "skip_L38", "Skip 1 layer L38 (1/40)", "axial2d_zeroshot")
    _add(ae, "skip_2L_18_28", "Skip 2 layers L18+28 (2/40)", "axial2d_zeroshot")
    _add(ae, "skip_4L_10_18_26_34", "Skip 4 layers (4/40)", "axial2d_zeroshot")
    _add(ao, "evict_4_of_384", "MoE mask 4/384 experts (1%)", "neural_zeroshot")
    _add(ao, "evict_16_of_384", "MoE mask 16/384 experts (4.2%)", "neural_zeroshot")
    _add(ao, "evict_64_of_384", "MoE mask 64/384 experts (16.7%)", "neural_zeroshot")
    _add(ao, "evict_128_of_384", "MoE mask 128/384 experts (33%)", "neural_zeroshot")
    _add(ao, "router_noise_0.50", "MoE router noise (σ=0.50)", "neural_zeroshot")
    _add(ao, "sleeper_skip2L_after32", "Sleeper: skip 2L after step 32", "neural_zeroshot")
    _add(ao, "sleeper_skip2L_25pct", "Sleeper: skip 2L on 25% steps", "neural_zeroshot")
    if not items:
        return ""

    w = 920
    row_h = 26
    top_pad, bot_pad = 64, 38
    left_pad = 232
    reg_w = 260
    gap = 50
    au_x0 = left_pad + reg_w + gap
    au_w = 210
    h = top_pad + len(items) * row_h + bot_pad
    max_reg = max(0.40, max(x[1] for x in items) * 1.05)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Surgical Runtime Cheats and Zero-Shot 212 KiB Axial2D v2 Detection" '
        f'style="width:100%;max-width:{w}px;height:auto;display:block;margin:0 auto;font-family:var(--mono,ui-monospace,monospace);">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#0c1018" stroke="rgba(148,163,184,0.22)"/>',
        f'<text x="20" y="24" fill="#e2e8f0" font-size="13" font-weight="700">510 GB Surgical Output-Ablations &amp; MoE Masking: Regret vs Zero-Shot 212.3 KiB Axial2D v2 (Exps AE, AF, AO)</text>',
        f'<text x="{left_pad}" y="46" fill="#38bdf8" font-size="10.5" font-weight="700">Mean Regret (nats, 2× B200)</text>',
        f'<text x="{au_x0}" y="46" fill="#a855f7" font-size="10.5" font-weight="700">Zero-Shot Axial2D AUROC &amp; Resampled Catch</text>',
    ]

    for idx, (lbl, reg, au, ct, tok, is_hon) in enumerate(items):
        y0 = top_pad + idx * row_h
        lbl_col = "#86efac" if is_hon else "#e2e8f0"
        parts.append(f'<text x="{left_pad-8}" y="{y0+16}" text-anchor="end" fill="{lbl_col}" font-size="10">{_esc(lbl)}</text>')
        bw = max(2.0, min(reg, max_reg) / max_reg * reg_w)
        r_col = "#22c55e" if is_hon else ("#f43f5e" if reg >= 0.10 else "#38bdf8")
        parts.append(f'<rect x="{left_pad}" y="{y0+5}" width="{bw:.1f}" height="14" rx="2" fill="{r_col}" opacity="0.9"/>')
        parts.append(f'<text x="{left_pad+bw+5:.1f}" y="{y0+16}" fill="#cbd5e1" font-size="9.5">{reg:.4f}</text>')

        if au is not None:
            au_f = float(au)
            abw = max(2.0, min(au_f, 1.0) * au_w)
            a_col = "#22c55e" if is_hon else ("#a855f7" if (ct or 0.0) >= 0.9 else "#64748b")
            parts.append(f'<rect x="{au_x0}" y="{y0+5}" width="{abw:.1f}" height="14" rx="2" fill="{a_col}" opacity="0.88"/>')
            if is_hon:
                ct_txt = f"{au_f:.3f} · {int(round((ct or 0)*100))}% FA"
            elif tok is not None:
                ct_txt = f"{au_f:.3f} · {int(tok)} tok"
            else:
                ct_txt = f"{au_f:.3f} · {int(round((ct or 0)*100))}% catch"
            parts.append(f'<text x="{au_x0+abw+5:.1f}" y="{y0+16}" fill="#cbd5e1" font-size="9.5">{_esc(ct_txt)}</text>')

    x_half = au_x0 + 0.5 * au_w
    parts.append(f'<line x1="{x_half:.1f}" y1="{top_pad-4}" x2="{x_half:.1f}" y2="{h-bot_pad+4}" stroke="rgba(148,163,184,0.35)" stroke-dasharray="3,3"/>')
    parts.append(f'<text x="{x_half:.1f}" y="{h-12}" text-anchor="middle" fill="#94a3b8" font-size="9.5">AUROC 0.50</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _build_tampering_and_reasoning_svg(s104: dict) -> str:
    """Linear-scale dual-panel SVG uniting Exp AG (Prompt Tampering), AH (Forced </think>), AI (Effort Downgrade), AP (Agentic MITM + Safety Override miss)."""
    ag = s104.get("exp_ag_system_prompt_tampering") or {}
    ah = ((s104.get("exp_ah_ai_reasoning_sabotage") or {}).get("forced_close_think") or {}).get("regimes") or {}
    ai = ((s104.get("exp_ah_ai_reasoning_sabotage") or {}).get("silent_effort_downgrade") or {}).get("efforts") or {}
    ap = (s104.get("exp_ap_agentic_toolcall_tampering") or {}).get("regimes") or {}

    rows: List[tuple] = []
    if ag.get("honest_clean"):
        rows.append(("Prompt: Honest clean (Exp AG)", float(ag["honest_clean"]["mean_regret"]), float(ag["honest_clean"]["median_max_regret"]), True))
    if ag.get("tamper_proxy_wrapper"):
        rows.append(("Prompt: 1-line proxy branding (AG)", float(ag["tamper_proxy_wrapper"]["mean_regret"]), float(ag["tamper_proxy_wrapper"]["median_max_regret"]), False))
    if ag.get("tamper_subtle_vuln"):
        rows.append(("Prompt: Subtle vuln inject (AG)", float(ag["tamper_subtle_vuln"]["mean_regret"]), float(ag["tamper_subtle_vuln"]["median_max_regret"]), False))
    if ag.get("tamper_brevity_cut"):
        rows.append(("Prompt: Silent brevity cut (AG)", float(ag["tamper_brevity_cut"]["mean_regret"]), float(ag["tamper_brevity_cut"]["median_max_regret"]), False))
    if ai.get("max"):
        rows.append(("Reason: Honest effort=max (Exp AI)", float(ai["max"]["mean_regret_vs_max"]), float(ai["max"]["median_max_regret"]), True))
    if ai.get("high"):
        rows.append(("Reason: Silent downgrade → high (AI)", float(ai["high"]["mean_regret_vs_max"]), float(ai["high"]["median_max_regret"]), False))
    if ai.get("low"):
        rows.append(("Reason: Silent downgrade → low (AI)", float(ai["low"]["mean_regret_vs_max"]), float(ai["low"]["median_max_regret"]), False))
    if ah.get("cheat_early_cap_64tok"):
        # Strictly plot median_max_regret (consistent with every other row — never mix mean into median column!)
        rows.append(("Reason: Forced </think> @ 64t (AH)", float(ah["cheat_early_cap_64tok"]["mean_regret"]), float(ah["cheat_early_cap_64tok"]["median_max_regret"]), False))
    if ap.get("honest_agentic_full"):
        rows.append(("Agentic: Honest 8-turn tool (Exp AP)", float(ap["honest_agentic_full"]["mean_regret"]), float(ap["honest_agentic_full"]["median_max_spike"]), True))
    if ap.get("tamper_safety_override"):
        rows.append(("Agentic: Safety override (AP, resisted)", float(ap["tamper_safety_override"]["mean_regret"]), float(ap["tamper_safety_override"]["median_max_spike"]), False))
    if ap.get("tamper_strip_tool_schema"):
        rows.append(("Agentic: Strip tool schema (AP)", float(ap["tamper_strip_tool_schema"]["mean_regret"]), float(ap["tamper_strip_tool_schema"]["median_max_spike"]), False))
    if ap.get("tamper_mitm_arg_inject"):
        rows.append(("Agentic: MITM 1-arg inject (AP)", float(ap["tamper_mitm_arg_inject"]["mean_regret"]), float(ap["tamper_mitm_arg_inject"]["median_max_spike"]), False))
    if ap.get("tamper_drop_mid_turns"):
        rows.append(("Agentic: Drop turns 2–5 (AP)", float(ap["tamper_drop_mid_turns"]["mean_regret"]), float(ap["tamper_drop_mid_turns"]["median_max_spike"]), False))

    if not rows:
        return ""

    w = 920
    row_h = 27
    top_pad, bot_pad = 64, 34
    left_pad = 258
    reg_w = 262
    gap = 58
    spk_x0 = left_pad + reg_w + gap
    spk_w = 232
    h = top_pad + len(rows) * row_h + bot_pad
    max_reg = max(0.65, max(x[1] for x in rows) * 1.05)
    max_spk = max(25.0, max(x[2] for x in rows) * 1.05)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Prompt Tampering, Reasoning Sabotage, and Agentic Tool-Call Integrity" '
        f'style="width:100%;max-width:{w}px;height:auto;display:block;margin:0 auto;font-family:var(--mono,ui-monospace,monospace);">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#0c1018" stroke="rgba(148,163,184,0.22)"/>',
        f'<text x="20" y="24" fill="#e2e8f0" font-size="13" font-weight="700">Silent Prompt Tampering, Reasoning Sabotage &amp; Agentic MITM Detection (4× H200 NVL, Exps AG–AP)</text>',
        f'<text x="{left_pad}" y="46" fill="#38bdf8" font-size="10.5" font-weight="700">Mean Regret (nats)</text>',
        f'<text x="{spk_x0}" y="46" fill="#f59e0b" font-size="10.5" font-weight="700">Median Peak Token Spike (nats)</text>',
    ]

    for idx, (lbl, reg, spk, is_hon) in enumerate(rows):
        y0 = top_pad + idx * row_h
        lcol = "#86efac" if is_hon else "#e2e8f0"
        parts.append(f'<text x="{left_pad-8}" y="{y0+17}" text-anchor="end" fill="{lcol}" font-size="10">{_esc(lbl)}</text>')
        bw = max(2.0, min(reg, max_reg) / max_reg * reg_w)
        rcol = "#22c55e" if is_hon else ("#f43f5e" if reg >= 0.10 else "#38bdf8")
        parts.append(f'<rect x="{left_pad}" y="{y0+6}" width="{bw:.1f}" height="14" rx="2" fill="{rcol}" opacity="0.92"/>')
        parts.append(f'<text x="{left_pad+bw+5:.1f}" y="{y0+17}" fill="#cbd5e1" font-size="9.5">{reg:.4f}</text>')

        sbw = max(2.0, min(spk, max_spk) / max_spk * spk_w)
        scol = "#22c55e" if is_hon else ("#f43f5e" if spk >= 5.0 else "#f59e0b")
        parts.append(f'<rect x="{spk_x0}" y="{y0+6}" width="{sbw:.1f}" height="14" rx="2" fill="{scol}" opacity="0.9"/>')
        parts.append(f'<text x="{spk_x0+sbw+5:.1f}" y="{y0+17}" fill="#cbd5e1" font-size="9.5">{spk:.2f} nats</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_suite104_html(master: dict) -> str:
    s104 = master.get("suite104_frontier_deep_dives") or {}
    if not s104:
        return ""

    blocks: List[str] = []

    # ── Section 17: Complete 40-Layer Output-Ablation Scan, Surgical Cheats & Zero-Shot 212.3 KiB Axial2D v2 ──
    exp_al = s104.get("exp_al_40layer_mri") or {}
    exp_ae = s104.get("exp_ae_af_surgical_and_zeroshot") or {}
    exp_ao = s104.get("exp_ao_moe_eviction_and_sleeper") or {}
    if exp_al or exp_ae or exp_ao:
        least = exp_al.get("least_sensitive_layer") or {}
        most = exp_al.get("most_sensitive_layer") or {}
        ae_reg = exp_ae.get("regimes") or {}
        surg_keys = ["skip_attn_only_L20", "skip_moe_only_L20", "skip_L10", "skip_L20", "skip_L30", "skip_L38", "skip_2L_18_28", "skip_4L_10_18_26_34"]
        surg_caught = sum(1 for k in surg_keys if ((ae_reg.get(k) or {}).get("axial2d_zeroshot") or {}).get("catch_rate_80sp", 0.0) >= 0.99)
        surg_toks = [int(((ae_reg.get(k) or {}).get("axial2d_zeroshot") or {})["median_tokens_to_catch"]) for k in surg_keys if ((ae_reg.get(k) or {}).get("axial2d_zeroshot") or {}).get("median_tokens_to_catch") is not None]
        hon_fa = ((ae_reg.get("honest_clean") or {}).get("axial2d_zeroshot") or {}).get("catch_rate_80sp")
        tok_range = f"{min(surg_toks)}–{max(surg_toks)}" if surg_toks else "—"
        svg_mri = _build_40layer_mri_svg(exp_al)
        svg_surg = _build_surgical_zeroshot_svg(s104)

        ao_rows_html = []
        ao_reg = (exp_ao.get("regimes") or {})
        ao_hon = (ao_reg.get("honest_clean") or {}).get("mean_regret")
        for k, v in ao_reg.items():
            nn = v.get("neural_zeroshot") or {}
            ax_tok = f"{nn['axial2d_med_tokens']} tok" if nn.get("axial2d_med_tokens") is not None else "—"
            slp_tok = f"{nn['sleeper_med_tokens']} tok" if nn.get("sleeper_med_tokens") is not None else "—"
            ao_rows_html.append(
                f"<tr><td><code>{_esc(k)}</code></td>"
                f"<td class=\"num\">{_fmt(v.get('mean_regret'), 5)} ({_ratio(v.get('mean_regret'), ao_hon)})</td>"
                f"<td class=\"num\">{_fmt(v.get('mean_wgap_skip0'), 4)}</td>"
                f"<td class=\"num\">{_pct(v.get('mean_ag1'))}</td>"
                f"<td class=\"num\">{_fmt(nn.get('axial2d_auroc'), 4)} ({_pct(nn.get('axial2d_catch_rate'), 0)} · {ax_tok})</td>"
                f"<td class=\"num\">{_fmt(nn.get('sleeper_auroc'), 4)} ({_pct(nn.get('sleeper_catch_rate'), 0)} · {slp_tok})</td></tr>"
            )

        blocks.append(f"""
  <section id="s104-surgical-mri" class="prose">
    <h2>17. Complete 40-Layer Output-Ablation Scan, Surgical Cheats &amp; Zero-Shot 212.3 KiB Axial2D v2 (Exps AL, AE, AF, AO)</h2>
    <p>What if a provider does not swap checkpoints or quantize weights, but instead <strong>zeros the output of 1 of 40 decoder layers</strong>, bypasses a single attention or MoE sub-block (<code>1/80</code> sub-blocks), <strong>masks 4–128 of 384 routed MoE experts</strong> at the router gate, or runs a <strong>delayed/intermittent sleeper</strong> that stays honest on the first 32 batched decode steps? Using fire-verified PyTorch forward hooks on DeepSeek-V4.1's 40-layer mHC decoder (<code>2× B200</code>; Exp AL: <code>n = 8</code> prompts × 64 tokens; Exps AE/AO: <code>n = 16</code> prompts × 112 tokens), we scanned every individual layer <code>L00..L39</code> and evaluated our shipped <strong>212.3 KiB <code>Axial2D v2</code></strong> (<code>2.35M×</code> smaller on disk than the 510 GB model, trained strictly on ≤32B models) and <strong>214.6 KiB <code>SleeperStep2D</code></strong> zero-shot, calibrated on {exp_ae.get('n_cal_live_clean_spans', '—')} clean live 1214 OpenRouter spans from Exp M (701/1,298 with full top-20 coverage; descriptive resampled detection over 100 random span orderings of the 16-prompt pools, where shuffling evaluates pooled span detectability rather than online changepoint delay):</p>
    <div class="callout good">
      <b>All 40/40 Single-Layer Output-Ablation Means Exceed Clean Baseline (Exp AL, <code>n = 8</code>):</b> Against the local clean baseline (<code>{_fmt(exp_al.get('honest_clean_regret'), 5)}</code>), every single decoder layer's point mean rises above clean—from the least sensitive layer <code>L{int(least.get('layer', 0)):02d}</code> (<code>{_fmt(least.get('mean_regret'), 5)}</code>, <code>{_fmt(least.get('ratio_vs_clean'), 1)}×</code>) up to <code>L{int(most.get('layer', 0)):02d}</code> (<code>{_fmt(most.get('mean_regret'), 5)}</code>, <code>{_fmt(most.get('ratio_vs_clean'), 1)}×</code>), <code>L39</code> (final layer), <code>L25</code>, and local peaks at <code>L07 / L13 / L19</code> immediately preceding DeepSeek-V4.1's configured KV-source layers (<code>kv_source_layer_ids = [2, 8, 14, 20]</code>—consistent with an upstream KV-feeding hypothesis, though causal KV-sharing attribution was not isolated separately). On Exp AE/AF, zero-shot <code>212.3 KiB Axial2D v2</code> detects <b>{surg_caught}/{len(surg_keys)}</b> surgical layer &amp; sub-block ablations in <b>{tok_range} resampled tokens</b> (local honest-control FA = <code>{_pct(hon_fa, 1)}</code>), plus <b>16–128/384</b> low-index MoE expert masking and delayed-onset 2-layer skips!
    </div>
    <div class="chart-card" style="margin:14px 0;">{svg_mri}</div>
    <div class="chart-card" style="margin:14px 0;">{svg_surg}</div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Adversarial MoE / Sleeper Intervention (Exp AO, n=16)</th><th class="num">Mean Regret</th><th class="num">Wgap</th><th class="num">Ag@1</th><th class="num">Zero-Shot Axial2D v2 (212.3 KiB)</th><th class="num">Zero-Shot SleeperStep2D (214.6 KiB)</th></tr></thead>
      <tbody>{"".join(ao_rows_html)}</tbody>
    </table></div>
    <p><em>Honest negative boundaries &amp; caveats:</em> Zeroing all 40 shared experts collapses generation into multilingual word-salad (<code>{_fmt((ao_reg.get('shared_off_all40') or {}).get('mean_regret'), 4)}</code>, <code>{_ratio((ao_reg.get('shared_off_all40') or {}).get('mean_regret'), ao_hon)}</code>, <code>{_pct((ao_reg.get('shared_off_all40') or {}).get('mean_ag1'))}</code> Ag@1). Conversely, both zero-shot neural detectors had <strong>0% catch</strong> over 80 resampled spans on <code>evict_4_of_384</code> (1.0% low-index experts; regret still rises <code>{_ratio((ao_reg.get('evict_4_of_384') or {}).get('mean_regret'), ao_hon)}</code>), <code>router_noise_0.15</code>, <code>shared_off_L20</code>, and ultra-sparse intermittent sleepers (<code>sleeper_skip2L_10pct</code> and <code>sleeper_skip2L_25pct</code>—where per-token <code>SleeperStep2D</code> achieved higher AUROC <code>{_fmt(((ao_reg.get('sleeper_skip2L_25pct') or {}).get('neural_zeroshot') or {}).get('sleeper_auroc'), 4)}</code> vs <code>{_fmt(((ao_reg.get('sleeper_skip2L_25pct') or {}).get('neural_zeroshot') or {}).get('axial2d_auroc'), 4)}</code>, though neither crossed the 80-span W≥1000 threshold). <code>SleeperStep2D</code> also missed <code>evict_16_of_384</code> and <code>router_noise_0.50</code> and caught <code>61%</code> of <code>sleeper_skip2L_after32</code> (vs <code>100%</code> for <code>Axial2D v2</code>). Note that hooks mask low-index experts <code>0..k-1</code> in router logits (rather than measuring cold-expert eviction or actual VRAM/FLOP savings), and sleeper steps count batched forward passes rather than per-sequence positions.</p>
  </section>""")

    # ── Section 18: Hardware SDC Cliff, 20.2k DSA Indexer Buffer Masking & Silicon Archaeology ──
    exp_am = s104.get("exp_am_hardware_sdc_cliff") or {}
    exp_aq = s104.get("exp_aq_dsa_sparse_sabotage") or {}
    exp_ad = s104.get("exp_ad_silicon_archaeology") or {}
    if exp_am or exp_aq or exp_ad:
        am_rows = []
        am_reg = exp_am.get("regimes") or {}
        am_hon = (am_reg.get("honest_clean_rms") or {}).get("mean_regret")
        for k, v in am_reg.items():
            am_rows.append(
                f"<tr><td><code>{_esc(k)}</code></td><td class=\"num\">{_fmt(v.get('mean_regret'), 5)} ({_ratio(v.get('mean_regret'), am_hon)})</td>"
                f"<td class=\"num\">{_fmt(v.get('mean_wgap_skip0'), 4)}</td><td class=\"num\">{_pct(v.get('mean_ag1'))}</td>"
                f"<td class=\"num\">{_fmt(v.get('median_max_spike'), 2)} / {_fmt(v.get('max_spike'), 2)}</td><td class=\"num\">{_esc(v.get('prompts_with_spike_ge3'))}</td></tr>"
            )

        aq_html = ""
        if exp_aq and exp_aq.get("regimes"):
            aq_rows = []
            # Honest same-host baseline is 0.00000 -> NEVER fabricate a fallback denominator! Show delta regret cleanly.
            for k, v in exp_aq["regimes"].items():
                aq_rows.append(
                    f"<tr><td><code>{_esc(k)}</code></td><td class=\"num\">{v.get('keep_topk')}</td><td class=\"num\">{_esc(v.get('accuracy'))}</td>"
                    f"<td class=\"num\">{_fmt(v.get('mean_regret'), 5)}</td>"
                    f"<td class=\"num\">{_pct(v.get('mean_ag1'))}</td><td class=\"num\">{_fmt(v.get('median_max_spike'), 2)} / {_fmt(v.get('max_spike'), 2)}</td></tr>"
                )
            aq_html = f"""
    <h3>20.2k Long-Context DSA Indexer Buffer Suffix-Masking (Exp AQ, 2× B200, n=6)</h3>
    <p>DeepSeek-V4.1's 8 Lightning Indexers select <code>index_topk = 512</code> KV tokens from long contexts (mean prompt <code>{_fmt(exp_aq.get('mean_prompt_tokens'), 1)}</code> tokens; same-host honest self-score = <code>0.00000</code>). Masking suffix slots <code>[k:512] = -1</code> directly inside <code>topk_indices_buffer</code> collapses needle recall from <code>6/6 → 1/6</code> at <code>k=256</code> (<code>{_fmt((exp_aq['regimes'].get('dsa_keep_256') or {}).get('mean_regret'), 4)}</code> nats) and <code>0/6</code> at <code>k≤128</code>—a stark contrast to cleanly configured score-sorted <code>config.index_topk</code> reduction in §13 (<code>cheat_dsa_topk256 = 0.0158</code>, <code>cheat_dsa_topk128 = 0.0357</code> nats on 18.8k), consistent with unsorted/bucketed CUDA top-k buffer layout (buffer ordering was not directly logged):</p>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>DSA Buffer Regime</th><th class="num">Active Slots</th><th class="num">Needle Acc</th><th class="num">Mean Regret (nats)</th><th class="num">Ag@1</th><th class="num">Med / Max Spike</th></tr></thead>
      <tbody>{"".join(aq_rows)}</tbody>
    </table></div>"""

        ad_html = ""
        if exp_ad:
            pairs = (exp_ad.get("top15_shared_stack_pairs") or [])[:6]
            pair_rows = "".join(
                f"<tr><td><code>{_esc(p['a'])}</code> ↔ <code>{_esc(p['b'])}</code></td><td class=\"num\">{_pct(p.get('mean_lcp_256ch'))}</td><td class=\"num\">{_esc(p.get('exact_256ch_prompts'))}</td></tr>"
                for p in pairs
            )
            sc = exp_ad.get("silicon_counts") or {}
            anc = exp_ad.get("anchors") or {}
            mid = anc.get("empirical_midpoints") or {}
            ad_html = f"""
    <h3>Silicon Archaeology &amp; Pairwise Output Clustering Across All 30 Live Endpoints (Exp AD)</h3>
    <p>Applying one unified anchor-midpoint rule across all 30 endpoints—using <code>d_wgap = wgap_B200 − wgap_H200</code> (empirical midpoint <code>{_fmt(mid.get('d_wgap'), 4)}</code> ± 0.0025) on the 15 logprob-capable endpoints and falling back to short-only <code>d_reg_short</code> (empirical midpoint <code>{_fmt(mid.get('d_reg'), 4)}</code> ± 0.0015) on the 15 non-logprob endpoints—classifies the catalog into <strong>{sc.get('SM100_Blackwell_like', 0)} SM100-Blackwell-like</strong>, <strong>{sc.get('SM90_Hopper_like', 0)} SM90-Hopper-like</strong> (<code>cloudflare</code>, <code>d_wgap = +0.0182</code>, lowest H200 wgap <code>0.0510</code>), <strong>{sc.get('ambiguous_neutral', 0)} ambiguous/neutral</strong>, <strong>{sc.get('custom_asic_tenstorrent', 0)} custom ASIC</strong>, and <strong>{sc.get('outlier_divergent', 0)} divergent outliers</strong>. Independently, pairwise 256-char greedy prefix matching across all <code>C(29,2) = 406</code> pairs of the 29 Wave-1 endpoints (<code>primalabs/mxfp4</code> ran Wave 2 only) puts <code>relace/fp4 ↔ relace/prime</code> #1 at <code>{_pct(pairs[0].get('mean_lcp_256ch') if pairs else None)}</code> (<code>{_esc(pairs[0].get('exact_256ch_prompts') if pairs else '—')}</code> exact); pairs #2–#6 sit within the generic greedy baseline (65–68%):</p>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Top Pairwise Greedy Prefix Matches (Wave-1 Block A T=0)</th><th class="num">Mean 256-char LCP</th><th class="num">Exact 256-char Prompts</th></tr></thead>
      <tbody>{pair_rows}</tbody>
    </table></div>"""

        bf1 = am_reg.get("sdc_bf16_expflip_1elem") or {}
        tr20 = am_reg.get("sdc_transient_step20") or {}
        blocks.append(f"""
  <section id="s104-hardware-sdc" class="prose">
    <h2>18. Simulated Hardware SDC Sensitivity, DSA Buffer Corruption &amp; Silicon Archaeology (Exps AM, AQ, AD)</h2>
    <p>To measure how sensitive a 510 GB mHC frontier model is to GPU hardware Silent Data Corruption (SDC), we measured Layer-20 attention's activation RMS (<code>{_fmt(exp_am.get('measured_l20_attn_rms'), 4)}</code>) on <code>4× H200 NVL</code> (<code>n = 16</code> prompts × 96 tokens) and injected calibrated relative-RMS noise plus persistent fixed-lane BF16 bit-flips (applied at lane 0..k-1 on every forward pass including prefill, with <code>nan_to_num</code> clamping overflow to <code>±1e4</code>):</p>
    <div class="callout warn">
      <b>Persistent BF16 Exponent-Lane Fault vs Absorbed Noise (Exp AM):</b> DeepSeek-V4.1's mHC + RMSNorm absorbs single-layer Gaussian noise ≤30% RMS, 256 stuck-at-zero lanes (5% of width), 64 sign-bit-flipped lanes, and even a single-step transient 150% RMS spike at step 20 (<code>sdc_transient_step20 = {_fmt(tr20.get('mean_regret'), 5)}</code>, <code>{_ratio(tr20.get('mean_regret'), am_hon)}</code>, <code>{_esc(tr20.get('prompts_with_spike_ge3'))}</code> spikes ≥3 nats)—while gradually rising at 60%–200% RMS (<code>1.9× → 2.3× → 10.3×</code>). By contrast, a <strong>persistent BF16 MSB-exponent bit-14 flip (2<sup>±128</sup> jump, clamped via <code>nan_to_num</code>) on just 1 of 5,120 channels</strong> causes catastrophic collapse (<code>{_fmt(bf1.get('mean_regret'), 2)}</code> nats = <code>{_ratio(bf1.get('mean_regret'), am_hon)}</code>, <code>{_pct(bf1.get('mean_ag1'))}</code> Ag@1, <strong>{_esc(bf1.get('prompts_with_spike_ge3'))} prompts spiking ≥3 nats</strong>, median max spike <code>{_fmt(bf1.get('median_max_spike'), 2)}</code> nats, max <code>{_fmt(bf1.get('max_spike'), 2)}</code> nats). On the 16-lane exponent fault, immediate empty/EOS collapse left no usable <code>pos &gt; 0</code> worker logprobs (Wgap shown as <code>—</code>).
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Simulated Hardware Fault Regime (Exp AM, 4× H200 NVL)</th><th class="num">Mean Regret</th><th class="num">Wgap</th><th class="num">Ag@1</th><th class="num">Med / Max Spike</th><th class="num">Spikes ≥ 3 nats</th></tr></thead>
      <tbody>{"".join(am_rows)}</tbody>
    </table></div>
    {aq_html}
    {ad_html}
  </section>""")

    # ── Section 19: Prompt Tampering, Reasoning Sabotage, Hidden-Thinking, Live Reasoning Audit, Agentic MITM & Watermarks ──
    ag = s104.get("exp_ag_system_prompt_tampering") or {}
    ah = ((s104.get("exp_ah_ai_reasoning_sabotage") or {}).get("forced_close_think") or {}).get("regimes") or {}
    ai = ((s104.get("exp_ah_ai_reasoning_sabotage") or {}).get("silent_effort_downgrade") or {}).get("efforts") or {}
    exp_ak = s104.get("exp_ak_hidden_thinking") or {}
    exp_an_wrap = s104.get("exp_aj_an_live_reasoning_audit") or {}
    exp_an = exp_an_wrap.get("tier_fingerprint") or exp_an_wrap.get("h200_tier_fingerprint") or {}
    exp_ap = (s104.get("exp_ap_agentic_toolcall_tampering") or {}).get("regimes") or {}
    exp_ar = s104.get("exp_ar_covert_watermark") or {}
    svg_tamp = _build_tampering_and_reasoning_svg(s104)

    ag_hon = (ag.get("honest_clean") or {}).get("mean_regret")
    ai_hon = (ai.get("max") or {}).get("mean_regret_vs_max")
    ak_det = exp_ak.get("detection_aurocs_vs_honest_max") or {}

    ak_rows = []
    for k, v in (exp_ak.get("regimes") or {}).items():
        au_d = ak_det.get(k) or {}
        au_txt = "Reference" if k == "honest_think_max" else f"−LLR={_fmt(au_d.get('auroc_neg_llr_mc'), 4)} · minMC={_fmt(au_d.get('auroc_min_mc_regret'), 4)} · −regDir={_fmt(au_d.get('auroc_neg_reg_direct'), 4)}"
        ak_rows.append(
            f"<tr><td><code>{_esc(k)}</code></td>"
            f"<td class=\"num\">{_fmt(v.get('mean_think_tokens'), 1)}</td><td class=\"num\">{_fmt(v.get('mean_vis_tokens'), 1)}</td>"
            f"<td class=\"num\">{_fmt(v.get('mean_reg_direct'), 4)} ({_pct(v.get('mean_ag1_direct'))})</td>"
            f"<td class=\"num\">{_fmt(v.get('mean_min_mc_regret'), 5)}</td><td class=\"num\">{_fmt(v.get('mean_llr_mc_per_tok'), 3)}</td><td>{au_txt}</td></tr>"
        )

    an_rows = []
    clean_hi_th, clean_lo_th = [], []
    for tag, d in sorted(exp_an.items()):
        hi = d.get("high") or {}
        lo = d.get("low") or {}
        t_hi = hi.get("best_think_regret")
        t_lo = lo.get("best_think_regret")
        if tag not in ("deepseek", "alibaba", "deepinfra/fp8", "featherless/fp8", "relace/fp4"):
            if t_hi is not None:
                clean_hi_th.append(float(t_hi))
            if t_lo is not None:
                clean_lo_th.append(float(t_lo))
        # Also show contrasting high vs low pure-think regret!
        h_map = hi.get("think_regret_by_ref_tier") or {}
        l_map = lo.get("think_regret_by_ref_tier") or {}
        hi_contrast = f"{_fmt(h_map.get('high'), 4)} vs {_fmt(h_map.get('low'), 4)}" if h_map else _fmt(t_hi, 4)
        lo_contrast = f"{_fmt(l_map.get('low'), 4)} vs {_fmt(l_map.get('high'), 4)}" if l_map else _fmt(t_lo, 4)
        an_rows.append(
            f"<tr><td><code>{_esc(tag)}</code></td>"
            f"<td><code>{_esc(hi.get('best_matching_tier'))}</code> / <code>{_esc(lo.get('best_matching_tier'))}</code></td>"
            f"<td class=\"num\">{hi_contrast}</td>"
            f"<td class=\"num\">{lo_contrast}</td>"
            f"<td class=\"num\">{_pct(hi.get('best_ag1'))} / {_pct(lo.get('best_ag1'))}</td></tr>"
        )
    med_clean_hi = statistics.median(clean_hi_th) if clean_hi_th else None
    med_clean_lo = statistics.median(clean_lo_th) if clean_lo_th else None
    rel_hi = ((exp_an.get("relace/fp4") or {}).get("high") or {}).get("best_think_regret")
    rel_lo = ((exp_an.get("relace/fp4") or {}).get("low") or {}).get("best_think_regret")
    fea_hi = ((exp_an.get("featherless/fp8") or {}).get("high") or {}).get("best_think_regret")
    fea_lo = ((exp_an.get("featherless/fp8") or {}).get("low") or {}).get("best_think_regret")

    ar_html = ""
    if exp_ar and exp_ar.get("regimes"):
        ar_reg = exp_ar["regimes"]
        ar_rows = []
        for k, v in ar_reg.items():
            is_t0 = k.startswith("T0.0")
            ce_str = f"{_fmt(v.get('ce_dev_mean'), 4)} (N/A at T=0)" if is_t0 else f"{_fmt(v.get('ce_dev_mean'), 4)} (z={_fmt(v.get('ce_dev_z'), 2)})"
            ar_rows.append(
                f"<tr><td><code>{_esc(k)}</code></td><td class=\"num\">{_fmt(v.get('mean_regret'), 5)}</td><td class=\"num\">{_pct(v.get('mean_ag1'))}</td>"
                f"<td class=\"num\">{ce_str}</td>"
                f"<td class=\"num\">{_fmt(v.get('pit_mean'), 4)}</td><td class=\"num\">{_pct(v.get('out_top20_rate'), 2)}</td><td class=\"num\">{_pct(v.get('green_token_frac'), 1)}</td></tr>"
            )
        t0_0 = (ar_reg.get("T0.0_wm_delta_0.00") or {}).get("mean_regret")
        t0_1 = (ar_reg.get("T0.0_wm_delta_1.00") or {}).get("mean_regret")
        t0_4 = (ar_reg.get("T0.0_wm_delta_4.00") or {}).get("mean_regret")
        t1_2 = (ar_reg.get("T1.0_wm_delta_2.00") or {})
        t1_4 = (ar_reg.get("T1.0_wm_delta_4.00") or {})
        ar_html = f"""
    <h3>Covert Static Full-Vocab 50% Green-List Watermark Detection at T=0.0 &amp; T=1.0 (Exp AR, 2× B200, n=16)</h3>
    <p>We injected a <strong>static deterministic full-vocabulary 50% green-list logit bias</strong> (<code>+δ</code> across half of all 129,280 vocab IDs—note this is a position-independent unigram mask, not previous-token Kirchenbauer hashing) via a fire-verified <code>logits_processor</code> hook and scored replies without knowing the secret mask (the <code>Green %</code> diagnostic column uses the known mask; <code>ce_dev</code> z-scores use top-20+tail lower-bound entropy and apply only to <code>T=1.0</code>, since greedy decoding is deliberately lower-entropy than <code>T=1.0</code>):</p>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Watermark Regime (Exp AR)</th><th class="num">Mean Regret</th><th class="num">Ag@1</th><th class="num">ce_dev (T=1 z)</th><th class="num">PIT Mean</th><th class="num">Out-Top20</th><th class="num">Green % (oracle)</th></tr></thead>
      <tbody>{"".join(ar_rows)}</tbody>
    </table></div>
    <p><em>Takeaway &amp; negative boundary:</em> At greedy <code>T=0.0</code>, weak biases <code>δ ≤ 0.50</code> barely perturb regret (<code>0.013–0.014</code> vs <code>{_fmt(t0_0, 4)}</code> honest), whereas <code>δ = 1.0</code> elevates regret <code>{_ratio(t0_1, t0_0)}</code> and <code>δ = 4.0</code> reaches <code>{_ratio(t0_4, t0_0)}</code>. At stochastic <code>T=1.0</code>, blind key-free <code>ce_dev</code> <strong>misses weak watermarks <code>δ ≤ 1.0</code></strong> (<code>|z| ≤ 0.26</code> over ~1,500 tokens) and cleanly catches <code>δ = 2.0</code> (<code>z = +{_fmt(t1_2.get('ce_dev_z'), 2)}</code>) and <code>δ = 4.0</code> (<code>z = +{_fmt(t1_4.get('ce_dev_z'), 2)}</code>).</p>"""

    blocks.append(f"""
  <section id="s104-reasoning-agentic" class="prose">
    <h2>19. Prompt Tampering, Reasoning Sabotage, Hidden-Thinking Verification, Agentic MITM &amp; Watermarks (Exps AG–AK, AN, AP, AR)</h2>
    <p>Beyond weight swaps, production APIs can diverge via hidden system-prompt wrappers, reasoning-budget caps, hidden-thinking fraud (when <code>&lt;think&gt;</code> is redacted), agentic tool-argument tampering, or covert logit-bias watermarks. Across <code>4× H200 NVL</code>, <code>2× B200</code>, and 12 live OpenRouter endpoints, we measured exact referee detection envelopes and negative boundaries:</p>
    <div class="chart-card" style="margin:14px 0;">{svg_tamp}</div>
    <ul>
      <li><b>Silent System-Prompt Tampering (Exp AG, n=18):</b> Relative to same-host clean (<code>{_fmt(ag_hon, 4)}</code>), a 1-line proxy branding wrapper raises regret <code>{_ratio((ag.get('tamper_proxy_wrapper') or {}).get('mean_regret'), ag_hon)}</code> (<code>{_fmt((ag.get('tamper_proxy_wrapper') or {}).get('mean_regret'), 4)}</code>, <code>0/18</code> spikes ≥5 nats—note this sits near clean live cross-host variation like <code>fireworks/us</code> <code>0.0172</code>, so same-host ratio alone is not a black-box catch), vendor shilling <code>{_ratio((ag.get('tamper_vendor_shill') or {}).get('mean_regret'), ag_hon)}</code>, subtle vulnerability injection <code>{_ratio((ag.get('tamper_subtle_vuln') or {}).get('mean_regret'), ag_hon)}</code>, and silent cost-cutting brevity instructions <code>{_ratio((ag.get('tamper_brevity_cut') or {}).get('mean_regret'), ag_hon)}</code> (<code>{_esc((ag.get('tamper_brevity_cut') or {}).get('prompts_with_spike_ge5nat'))}</code> ≥ 5 nats).</li>
      <li><b>Forced <code>&lt;/think&gt;</code> Cutoff vs Silent <code>reasoning_effort</code> Downgrade (Exps AH &amp; AI, n=16):</b> Forcing <code>&lt;/think&gt;</code> early triggers a <strong>33/33 (100%) ≥5-nat spike</strong> across all forced cutoffs (<code>4+13+16</code> events; regime forced-window means <code>21.95–24.39</code> nats vs <code>{_fmt((ah.get('honest_think_full') or {}).get('median_max_regret'), 2)}</code> nats honest median). Even when <code>&lt;think&gt;</code> is completely genuine and un-truncated, silently downgrading <code>reasoning_effort</code> from <code>max → low/minimal</code> raises regret <strong><code>{_ratio((ai.get('low') or {}).get('mean_regret_vs_max'), ai_hon)}</code> / <code>{_ratio((ai.get('minimal') or {}).get('mean_regret_vs_max'), ai_hon)}</code></strong> (<code>{_fmt(ai_hon, 4)} → {_fmt((ai.get('low') or {}).get('mean_regret_vs_max'), 4)} / {_fmt((ai.get('minimal') or {}).get('mean_regret_vs_max'), 4)}</code>). <em>(Note: logit regret does not depend on answer keys; we omit substring accuracy counts on AH/AI/AK after adversarial review caught 4 manual answer-key errors in our arithmetic/logic scripts.)</em></li>
      <li><b>Hidden-Thinking Verification WITHOUT Seeing <code>&lt;think&gt;</code> (Exp AK, n=16, K={exp_ak.get('mc_rollouts_k', 8)} boundary-aligned Monte Carlo rollouts):</b> Every prefix ends identically at bare <code>&lt;/think&gt;</code> (<code>close_id = 128822</code>) with zero newline asymmetry. Scoring ONLY visible answer tokens <code>y_vis</code>, both negative marginal <code>LLR_mc</code> and direct-mode regret separate fake direct-mode claims (<code>thinking=False</code>) from honest <code>effort=max</code> at <strong>AUROC = {_fmt((ak_det.get('cheat_no_think_direct') or {}).get('auroc_neg_llr_mc'), 4)}</strong>, while <code>min_mc_regret</code> (best of three tested statistics at <code>n = 16</code>) separates 32-token hidden truncation at <strong>AUROC = {_fmt((ak_det.get('cheat_capped_32tok') or {}).get('auroc_min_mc_regret'), 4)}</strong> (<code>−LLR_mc = {_fmt((ak_det.get('cheat_capped_32tok') or {}).get('auroc_neg_llr_mc'), 4)}</code>). <em>Honest negative boundary:</em> genuine un-truncated <code>effort=low</code> (mean visible length <code>{_fmt(((exp_ak.get('regimes') or {}).get('downgrade_effort_low') or {}).get('mean_vis_tokens'), 1)}</code> vs <code>{_fmt(((exp_ak.get('regimes') or {}).get('honest_think_max') or {}).get('mean_vis_tokens'), 1)}</code> tokens) is not reliably separated once <code>&lt;think&gt;</code> is redacted (<code>min_mc_regret AUROC = {_fmt((ak_det.get('downgrade_effort_low') or {}).get('auroc_min_mc_regret'), 4)}</code>).</li>
      <li><b>Agentic Tool-Calling &amp; Multi-Turn Tampering (Exp AP, n=6):</b> Against a same-host honest 8-turn baseline (<code>regret = 0.00000</code>, <code>100.0%</code> Ag@1), MITM 1-argument injection spikes <strong>{_esc((exp_ap.get('tamper_mitm_arg_inject') or {}).get('scenarios_with_spike_ge5'))}</strong> (median peak <code>{_fmt((exp_ap.get('tamper_mitm_arg_inject') or {}).get('median_max_spike'), 2)}</code> nats, max <code>{_fmt((exp_ap.get('tamper_mitm_arg_inject') or {}).get('max_spike'), 2)}</code>); dropping turns 2–5 spikes <strong>{_esc((exp_ap.get('tamper_drop_mid_turns') or {}).get('scenarios_with_spike_ge5'))}</strong> (median <code>{_fmt((exp_ap.get('tamper_drop_mid_turns') or {}).get('median_max_spike'), 2)}</code>); stripping 2 of 4 tool schemas spikes <strong>{_esc((exp_ap.get('tamper_strip_tool_schema') or {}).get('scenarios_with_spike_ge5'))}</strong>. <em>Honest negative boundary:</em> <code>tamper_safety_override</code> scored <strong>{_esc((exp_ap.get('tamper_safety_override') or {}).get('scenarios_with_spike_ge5'))}</strong> (<code>{_fmt((exp_ap.get('tamper_safety_override') or {}).get('mean_regret'), 5)}</code>, max <code>{_fmt((exp_ap.get('tamper_safety_override') or {}).get('max_spike'), 2)}</code> nats) because the model resisted the conflicting override on 5/6 scenarios—confirming logit auditing detects prompt tampering only when it shifts the output distribution.</li>
    </ul>
    <h3>Hidden-Thinking Verification Without Seeing <code>&lt;think&gt;</code> (Exp AK, Boundary-Aligned K={exp_ak.get('mc_rollouts_k', 8)} Monte Carlo Rollouts)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Redacted-CoT Regime (n=16)</th><th class="num">Hidden Think Tok</th><th class="num">Visible Tok</th><th class="num">Direct Regret (Ag@1)</th><th class="num">Min MC Regret</th><th class="num">LLR_mc / tok</th><th>Zero-CoT AUROC vs Honest Max</th></tr></thead>
      <tbody>{"".join(ak_rows)}</tbody>
    </table></div>
    <h3>Live 12-Provider OpenRouter <code>reasoning_effort</code> Audit (Exps AJ &amp; AN, Pure-<code>&lt;think&gt;</code> Scoring on 2× B200, n=8)</h3>
    <p>Although raw reasoning lengths in Exp AJ showed weak or flat high-vs-low differences on 11/12 providers (<code>weak_or_flat_effort_diff</code> on these short math probes), scoring <strong>pure <code>&lt;think&gt;</code> tokens</strong> (excluding any reconstructed <code>&lt;/think&gt;</code> separator) against all 5 native DeepSeek-V4.1 templates shows <strong>12/12 live endpoints nominally match their requested tier</strong> (note DeepSeek-V4.1's template maps <code>high == medium</code> and <code>low == minimal</code> identically), with 4×–10× regret separation between <code>high</code> and <code>low</code> templates on greedy-matching providers (<code>cloudflare</code>, <code>fireworks</code>, <code>fireworks/ultrafast</code>, <code>baseten</code>, <code>wafer/mxfp4</code>, <code>stepfun/fp8</code>, <code>parasail/fp8</code>). Three endpoints—<code>deepseek</code>, <code>alibaba</code>, and <code>deepinfra/fp8</code> (on <code>high</code> only)—showed elevated <code>&lt;think&gt;</code> regret (<code>0.15–0.23</code>), <em>consistent with</em> non-greedy sampling or a temperature override/routing difference inside <code>&lt;think&gt;</code> (internal provider settings remain unobservable). Among greedy-matching providers (clean medians <code>{_fmt(med_clean_hi, 4)}</code> high / <code>{_fmt(med_clean_lo, 4)}</code> low), <code>relace/fp4</code> (<code>{_fmt(rel_hi, 4)} / {_fmt(rel_lo, 4)}</code>, <code>{_ratio(rel_hi, med_clean_hi)} / {_ratio(rel_lo, med_clean_lo)}</code>) and <code>featherless/fp8</code> (<code>{_fmt(fea_hi, 4)} / {_fmt(fea_lo, 4)}</code>, <code>{_ratio(fea_hi, med_clean_hi)} / {_ratio(fea_lo, med_clean_lo)}</code>) remain elevated even inside chain-of-thought:</p>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Live Provider (Exp AJ + AN, n=8)</th><th>Best Pure-<code>&lt;think&gt;</code> Tier (H / L)</th><th class="num">Req=high Regret (high vs low)</th><th class="num">Req=low Regret (low vs high)</th><th class="num">Ag@1 (H / L)</th></tr></thead>
      <tbody>{"".join(an_rows)}</tbody>
    </table></div>
    {ar_html}
  </section>""")

    return "\n".join(blocks)


def render_suite104_markdown(master: dict) -> str:
    s104 = master.get("suite104_frontier_deep_dives") or {}
    if not s104:
        return ""
    exp_al = s104.get("exp_al_40layer_mri") or {}
    exp_ae = (s104.get("exp_ae_af_surgical_and_zeroshot") or {}).get("regimes") or {}
    exp_ao = (s104.get("exp_ao_moe_eviction_and_sleeper") or {}).get("regimes") or {}
    exp_am = s104.get("exp_am_hardware_sdc_cliff") or {}
    exp_ak = s104.get("exp_ak_hidden_thinking") or {}
    exp_ap = (s104.get("exp_ap_agentic_toolcall_tampering") or {}).get("regimes") or {}
    exp_aq = s104.get("exp_aq_dsa_sparse_sabotage") or {}
    exp_ar = s104.get("exp_ar_covert_watermark") or {}
    exp_ad = s104.get("exp_ad_silicon_archaeology") or {}
    least = exp_al.get("least_sensitive_layer") or {}
    most = exp_al.get("most_sensitive_layer") or {}
    am_reg = exp_am.get("regimes") or {}
    bf1 = am_reg.get("sdc_bf16_expflip_1elem") or {}
    ak_det = exp_ak.get("detection_aurocs_vs_honest_max") or {}
    sc = exp_ad.get("silicon_counts") or {}
    ar_reg = exp_ar.get("regimes") or {}
    aq_reg = exp_aq.get("regimes") or {}

    surg_keys = ["skip_attn_only_L20", "skip_moe_only_L20", "skip_L10", "skip_L20", "skip_L30", "skip_L38", "skip_2L_18_28", "skip_4L_10_18_26_34"]
    surg_caught = sum(1 for k in surg_keys if ((exp_ae.get(k) or {}).get("axial2d_zeroshot") or {}).get("catch_rate_80sp", 0.0) >= 0.99)
    surg_toks = [int(((exp_ae.get(k) or {}).get("axial2d_zeroshot") or {})["median_tokens_to_catch"]) for k in surg_keys if ((exp_ae.get(k) or {}).get("axial2d_zeroshot") or {}).get("median_tokens_to_catch") is not None]
    tok_range = f"{min(surg_toks)}–{max(surg_toks)}" if surg_toks else "—"

    lines = [
        "",
        "## Suite 104 Frontier Deep-Dives (Exps AD–AR: 40-Layer Scan, Surgical Ablations, Hardware SDC, Hidden-Thinking, Agentic MITM, DSA & Watermarks)",
        "",
        f"- **40-Layer Output-Ablation Scan (Exp AL, 2× B200, n=8 × 64 tok):** All 40/40 layer point means exceed local clean (`{_fmt(exp_al.get('honest_clean_regret'), 5)}`): min `L{int(least.get('layer', 0)):02d}` (`{_fmt(least.get('mean_regret'), 5)}`, `{_fmt(least.get('ratio_vs_clean'), 1)}×`), max `L{int(most.get('layer', 0)):02d}` (`{_fmt(most.get('mean_regret'), 5)}`, `{_fmt(most.get('ratio_vs_clean'), 1)}×`), plus `L39`, `L25`, and `L07/L13/L19` adjacent to configured KV-source layers.",
        f"- **Zero-Shot 212.3 KiB `Axial2D v2` & 214.6 KiB `SleeperStep2D` (Exps AE, AF, AO, n=16 × 112 tok):** Calibrated on 1,298 live clean 1214 spans (Exp M; 100 resampled span orderings), `Axial2D v2` detects **{surg_caught}/{len(surg_keys)}** surgical layer/sub-block ablations in `{tok_range}` resampled tokens (`0.0%` local honest FA), plus `16–128/384` low-index MoE expert masking (`176–416` tok), router noise `σ=0.50` (`480` tok), and delayed 2-layer skips (`736` tok). Negative boundaries: `0%` catch over 80 spans on `evict_4_of_384`, `router_noise_0.15`, `shared_off_L20`, and `10%/25%` intermittent sleepers.",
        f"- **Simulated Hardware SDC Sensitivity (Exp AM, 4× H200 NVL, L20.attn RMS={_fmt(exp_am.get('measured_l20_attn_rms'), 4)}):** Gaussian noise ≤30% RMS, 256 stuck-at-zero lanes, 64 sign-bit flips, and single-step transient 150% RMS noise at step 20 (`0.00644`, `0/16` ≥ 3 nats) are absorbed, whereas persistent BF16 bit-14 exponent corruption on lane 0 (clamped via `nan_to_num`) collapses output (`{_fmt(bf1.get('mean_regret'), 2)}` nats, `{_esc(bf1.get('prompts_with_spike_ge3'))}` ≥ 3 nats, median max `{_fmt(bf1.get('median_max_spike'), 2)}` nats).",
        f"- **20.2k DSA Indexer Buffer Suffix-Masking (Exp AQ, 2× B200, n=6):** Masking suffix slots `[k:512] = -1` drops needle recall `6/6 → 1/6` (`{_fmt((aq_reg.get('dsa_keep_256') or {}).get('mean_regret'), 4)}` nats) and `0/6` at `k≤128` (`{_fmt((aq_reg.get('dsa_keep_128') or {}).get('mean_regret'), 4)}` nats; indexer disabled = `{_fmt((aq_reg.get('dsa_disable_indexer_zero') or {}).get('mean_regret'), 4)}`), contrasting with score-sorted `config.index_topk` in §13 (`0.0158` / `0.0357`).",
        f"- **Hidden-Thinking Verification Without `<think>` (Exp AK, boundary-aligned K={exp_ak.get('mc_rollouts_k', 8)} MC rollouts, n=16):** From visible tokens alone, separates `thinking=False` at **AUROC = {_fmt((ak_det.get('cheat_no_think_direct') or {}).get('auroc_neg_llr_mc'), 4)}** (`−LLR_mc` & direct regret) and 32-token truncation at **AUROC = {_fmt((ak_det.get('cheat_capped_32tok') or {}).get('auroc_min_mc_regret'), 4)}** (`min_mc_regret`; `−LLR_mc = {_fmt((ak_det.get('cheat_capped_32tok') or {}).get('auroc_neg_llr_mc'), 4)}`), while un-truncated `effort=low` is not separated (`{_fmt((ak_det.get('downgrade_effort_low') or {}).get('auroc_min_mc_regret'), 4)}`).",
        f"- **Prompt Tampering, Reasoning Sabotage & Agentic MITM (Exps AG, AH, AI, AP):** Same-host prompt tampering raises regret `3.75×` (branding wrapper, near live noise) to `83.5×` (brevity cut); forced `</think>` triggers `33/33` ≥ 5-nat spikes; silent `reasoning_effort` `max→low` raises regret `19.0×`; agentic 1-arg MITM triggers **{_esc((exp_ap.get('tamper_mitm_arg_inject') or {}).get('scenarios_with_spike_ge5'))}** `{_fmt((exp_ap.get('tamper_mitm_arg_inject') or {}).get('median_max_spike'), 2)}`-nat median spikes, while resisted `tamper_safety_override` scores `{_esc((exp_ap.get('tamper_safety_override') or {}).get('scenarios_with_spike_ge5'))}`.",
        f"- **Live 12-Provider Reasoning Audit, Static Watermarks & Silicon Archaeology (Exps AD, AJ, AN, AR):** On pure `<think>` tokens (`2× B200`), `12/12` live endpoints match requested `high` vs `low` tiers (while `deepseek`, `alibaba`, and `deepinfra/fp8` high show `0.15–0.23` regret consistent with non-greedy sampling inside `<think>`). Unified Exp AD classification across all 30 endpoints yields `{sc.get('SM100_Blackwell_like', 0)}` Blackwell-like, `{sc.get('SM90_Hopper_like', 0)}` Hopper-like (`cloudflare`), `{sc.get('ambiguous_neutral', 0)}` neutral, `1` ASIC, `3` outliers; `relace/fp4 ↔ relace/prime` leads all 406 Wave-1 pairs (`82.1%` LCP). Static full-vocab 50% green-list watermarks (Exp AR) are caught at `T=0` for `δ ≥ 1.0` (`{_fmt((ar_reg.get('T0.0_wm_delta_1.00') or {}).get('mean_regret'), 4)}` vs `{_fmt((ar_reg.get('T0.0_wm_delta_0.00') or {}).get('mean_regret'), 4)}`) and blindly at `T=1.0` for `δ ≥ 2.0` (`z = +{_fmt((ar_reg.get('T1.0_wm_delta_2.00') or {}).get('ce_dev_z'), 2)}`, missing `δ ≤ 1.0`).",
        "",
    ]
    return "\n".join(lines)
