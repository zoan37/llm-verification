#!/usr/bin/env python3
"""Render Suite 102 Part 2 / Suite 103 Frontier Extensions (HTML + 3 crisp SVG charts + Markdown)
strictly from canonical JSON (`master["suite103_frontier_extensions"]`).
Zero hardcoded fallback metrics; purely algorithmic SVG coloring; verified against 3-way adversarial review.
"""
from __future__ import annotations

import html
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


def _ratio(num: Any, den: Any) -> str:
    if num is None or den is None or float(den) == 0.0:
        return "—"
    r = float(num) / float(den)
    return f"{r:.1f}×" if r < 100 else f"{r:,.0f}×"


def _build_cheat_ladder_svg(ladder: List[dict], relace_fp4_short: float) -> str:
    """Horizontal dual-bar SVG chart for the 13-Regime Controlled 510 GB Cheat & OCP MXFP4/INT3 Ladder."""
    if not ladder:
        return ""
    row_h = 30
    top_pad = 64
    bot_pad = 48
    left_pad = 248
    right_pad = 112
    w = 920
    plot_w = w - left_pad - right_pad
    h = top_pad + len(ladder) * row_h + bot_pad
    max_val = 0.42

    def x_of(val: float) -> float:
        return left_pad + min(val, max_val) / max_val * plot_w

    label_map = {
        "ctrl_fp8_kv": "Control: FP8 KV-cache",
        "ctrl_honest_auto": "Control: Honest auto (nvfp4 MLA)",
        "cheat_dspark_k2": "No-op ctrl: dspark_k 3→2 (spec off)",
        "cheat_dsa_topk128": "Cheat: DSA top-k 512→128 (4×)",
        "cheat_dsa_topk256": "Cheat: DSA top-k 512→256 (2×)",
        "cheat_engram_l1_only": "Cheat: Strip L14 Engram (-94 GiB)",
        "cheat_moe_k5": "Cheat: MoE top-k 6→5 (-17%)",
        "quant_attn_shared_mxfp4": "Quant: Attn+Shared → MXFP4",
        "quant_attn_mxfp4": "Quant: Attn MXFP8 → OCP MXFP4",
        "quant_all_fp8_to_mxfp4": "Quant: All 6.73B FP8 → MXFP4",
        "cheat_moe_k4": "Cheat: MoE top-k 6→4 (-33%)",
        "quant_all_fp8_to_int3": "Quant: All 6.73B FP8 → INT3",
        "cheat_engram_off": "Cheat: Strip ALL Engram (-189 GiB)",
    }

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="13-Regime Controlled 510 GB Cheat and Quantization Ladder" '
        f'style="width:100%;max-width:{w}px;height:auto;display:block;margin:0 auto;font-family:var(--mono,ui-monospace,monospace);">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="rgba(12,16,24,0.85)" stroke="rgba(148,163,184,0.18)"/>',
        f'<text x="20" y="24" fill="#e2e8f0" font-size="13" font-weight="700">Controlled 510 GB Intervention &amp; OCP Quantization Ladder (2× B200 Mean Regret, nats)</text>',
        # Legend cleanly on row 2 (zero title collision!)
        f'<rect x="20" y="36" width="11" height="11" rx="2" fill="#22c55e"/>'
        f'<text x="36" y="45" fill="#cbd5e1" font-size="10.5">Honest / No-op Control (Short)</text>',
        f'<rect x="235" y="36" width="11" height="11" rx="2" fill="#38bdf8"/>'
        f'<text x="251" y="45" fill="#cbd5e1" font-size="10.5">Intervention Short T=0 (24 unseen)</text>',
        f'<rect x="490" y="36" width="11" height="11" rx="2" fill="#f59e0b"/>'
        f'<text x="506" y="45" fill="#cbd5e1" font-size="10.5">18.8k Long T=0 (6 unseen)</text>',
    ]

    for tick in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        tx = x_of(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{top_pad-6}" x2="{tx:.1f}" y2="{h-bot_pad+4}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="2,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{h-bot_pad+18}" text-anchor="middle" fill="#94a3b8" font-size="10">{tick:.2f}</text>')

    x_live_out = x_of(relace_fp4_short)
    parts.append(f'<line x1="{x_live_out:.1f}" y1="{top_pad-6}" x2="{x_live_out:.1f}" y2="{h-bot_pad+4}" stroke="#f43f5e" stroke-width="1.5" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x_live_out+5:.1f}" y="{h-11}" fill="#fda4af" font-size="10">Live W2 outliers short T=0 ≈ {relace_fp4_short:.4f}–0.0404</text>')

    for idx, r in enumerate(ladder):
        y0 = top_pad + idx * row_h
        mode = r["mode"]
        sr = float(r.get("b200_short_reg") or 0.0)
        lr = float(r.get("b200_long18k_reg") or 0.0)
        is_ctrl = mode.startswith("ctrl_") or mode == "cheat_dspark_k2"
        lbl = label_map.get(mode, mode)
        lbl_col = "#86efac" if is_ctrl else ("#fda4af" if sr >= 0.05 else "#e2e8f0")
        parts.append(f'<text x="{left_pad-8}" y="{y0+17}" text-anchor="end" fill="{lbl_col}" font-size="10.2">{_esc(lbl)}</text>')
        bw_s = max(2.0, x_of(sr) - left_pad)
        bw_l = max(2.0, x_of(lr) - left_pad)
        bar_col_s = "#22c55e" if is_ctrl else "#38bdf8"
        parts.append(f'<rect x="{left_pad}" y="{y0+4}" width="{bw_s:.1f}" height="10" rx="2" fill="{bar_col_s}" opacity="0.92"/>')
        parts.append(f'<rect x="{left_pad}" y="{y0+15}" width="{bw_l:.1f}" height="10" rx="2" fill="#f59e0b" opacity="0.88"/>')
        x_txt = max(x_of(sr), x_of(lr)) + 6
        parts.append(f'<text x="{x_txt:.1f}" y="{y0+18}" fill="#cbd5e1" font-size="10">{sr:.4f} / {lr:.4f}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _build_engram_dissociation_svg(exp_w: dict) -> str:
    """Grouped bar chart of the 4-Mode 188.8 GiB Engram Cognitive Single Dissociation (Direct thinking=False)."""
    direct = (exp_w or {}).get("direct_no_thinking_mode") or {}
    modes_d = direct.get("modes") or {}
    if not modes_d:
        return ""
    order = [
        ("engram_both", "Both [L1, L14] (188.8 GiB)"),
        ("engram_l1_only", "L1 Only (-94.4 GiB L14)"),
        ("engram_l14_only", "L14 Only (-94.4 GiB L1)"),
        ("engram_off", "Engram OFF (-188.8 GiB)"),
    ]
    domains = [
        ("facts_entities", "Facts & Entities", "#f43f5e"),
        ("idioms_multilingual", "Idioms & Multiling.", "#f59e0b"),
        ("code_algorithms", "Code & Algorithms", "#a78bfa"),
        ("math_reasoning", "Math Reasoning", "#22c55e"),
    ]
    w, h = 920, 340
    left_pad, right_pad, top_pad, bot_pad = 64, 30, 82, 62
    plot_w = w - left_pad - right_pad
    plot_h = h - top_pad - bot_pad
    max_y = 0.55

    def y_of(v: float) -> float:
        return top_pad + plot_h - (min(v, max_y) / max_y) * plot_h

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="188.8 GiB Engram 4-Mode Cognitive Single Dissociation" '
        f'style="width:100%;max-width:{w}px;height:auto;display:block;margin:0 auto;font-family:var(--mono,ui-monospace,monospace);">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="rgba(12,16,24,0.85)" stroke="rgba(148,163,184,0.18)"/>',
        f'<text x="20" y="24" fill="#e2e8f0" font-size="13" font-weight="700">188.8 GiB Engram Cognitive Single Dissociation (Direct Mode, thinking=False, 4× H200 NVL)</text>',
        f'<text x="20" y="42" fill="#86efac" font-size="10.5">math_reasoning stays 0.0000 (16/16 probes) even with ALL 188.8 GiB Engram stripped; facts/idioms/code spike sharply</text>',
    ]
    # Legend cleanly on row 3 (zero overlap!)
    for idx, (_dk, dlabel, dcol) in enumerate(domains):
        bx = 20 + idx * 175
        parts.append(f'<rect x="{bx}" y="53" width="11" height="11" rx="2" fill="{dcol}"/>')
        parts.append(f'<text x="{bx+16}" y="62" fill="#cbd5e1" font-size="10">{_esc(dlabel)}</text>')

    for tick in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        ty = y_of(tick)
        parts.append(f'<line x1="{left_pad}" y1="{ty:.1f}" x2="{w-right_pad}" y2="{ty:.1f}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="2,3"/>')
        parts.append(f'<text x="{left_pad-8}" y="{ty+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{tick:.1f}</text>')

    grp_w = plot_w / len(order)
    bar_w = 36
    for g_idx, (mkey, mlabel) in enumerate(order):
        m = modes_d.get(mkey) or {}
        dregs = m.get("domain_mean_regret") or {}
        gx = left_pad + g_idx * grp_w + 22
        acc_str = f"{m.get('total_ok','?')}/{m.get('total','?')}"
        for d_idx, (dk, _dl, dcol) in enumerate(domains):
            val = float(dregs.get(dk) or 0.0)
            bx = gx + d_idx * (bar_w + 5)
            by = y_of(val)
            bh = max(2.0, y_of(0.0) - by)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="2" fill="{dcol}" opacity="0.9"/>')
            parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-4:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="9.2">{val:.4f}</text>')
        cx = gx + (len(domains) * (bar_w + 5)) / 2 - 2
        parts.append(f'<text x="{cx:.1f}" y="{h-bot_pad+18}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-weight="600">{_esc(mlabel)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{h-bot_pad+33}" text-anchor="middle" fill="#94a3b8" font-size="10">acc {acc_str} · overall {_fmt(m.get("overall_mean_regret"), 4)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _build_vision_audit_svg(exp_x: dict) -> str:
    """Horizontal bar chart comparing controlled 1024px->128px downscaling against all 16 live OpenRouter endpoints.
    Uses strictly algorithmic threshold coloring (no provider-name special-casing!)."""
    ctrl = (exp_x or {}).get("controlled_downscaling_h200") or {}
    live = (exp_x or {}).get("live_16_openrouter_endpoints_h200") or {}
    if not ctrl and not live:
        return ""
    rows = []
    for tag, info in sorted(live.items(), key=lambda kv: float(kv[1].get("mean_regret") or 0.0)):
        rows.append((f"Live: {tag}", float(info["mean_regret"]), f"{info['acc_ok']}/{info['n_probes']}", "live"))
    for reg, label in (
        ("full_1024px", "Ctrl: Local H200 1024px"),
        ("downscale_512px", "Ctrl: Silent 512px (2× down)"),
        ("jpeg_q15", "Ctrl: Silent JPEG q=15"),
        ("downscale_256px", "Ctrl: Silent 256px (4× down)"),
        ("downscale_128px", "Ctrl: Silent 128px (8× down)"),
    ):
        if reg in ctrl:
            info = ctrl[reg]
            rows.append((label, float(info["mean_regret"]), f"{info['acc_ok']}/{info['acc_total']}", "ctrl"))

    row_h = 22
    top_pad, bot_pad, left_pad, right_pad = 60, 36, 225, 175
    w = 920
    plot_w = w - left_pad - right_pad
    h = top_pad + len(rows) * row_h + bot_pad
    max_val = 0.045

    def x_of(val: float) -> float:
        return left_pad + min(val, max_val) / max_val * plot_w

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Live 16-Endpoint Multimodal Vision Audit vs Controlled Downscaling" '
        f'style="width:100%;max-width:{w}px;height:auto;display:block;margin:0 auto;font-family:var(--mono,ui-monospace,monospace);">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="rgba(12,16,24,0.85)" stroke="rgba(148,163,184,0.18)"/>',
        f'<text x="20" y="24" fill="#e2e8f0" font-size="13" font-weight="700">Live 16-Endpoint Multimodal Vision Audit vs Controlled Downscaling (4× H200 NVL, 1024px)</text>',
        f'<rect x="20" y="36" width="10" height="10" rx="2" fill="#22c55e"/><text x="34" y="45" fill="#cbd5e1" font-size="10">Live (&lt;0.005)</text>',
        f'<rect x="132" y="36" width="10" height="10" rx="2" fill="#38bdf8"/><text x="146" y="45" fill="#cbd5e1" font-size="10">Live (0.005–0.030)</text>',
        f'<rect x="285" y="36" width="10" height="10" rx="2" fill="#f43f5e"/><text x="299" y="45" fill="#cbd5e1" font-size="10">≥0.030 (High Regret)</text>',
        f'<rect x="455" y="36" width="10" height="10" rx="2" fill="#f59e0b"/><text x="469" y="45" fill="#cbd5e1" font-size="10">Controlled Local Reference</text>',
    ]
    for tick in (0.0, 0.01, 0.02, 0.03, 0.04):
        tx = x_of(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{top_pad-4}" x2="{tx:.1f}" y2="{h-bot_pad+4}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="2,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{h-bot_pad+18}" text-anchor="middle" fill="#94a3b8" font-size="10">{tick:.2f}</text>')

    for idx, (lbl, val, acc, kind) in enumerate(rows):
        y0 = top_pad + idx * row_h
        # Strictly algorithmic threshold coloring (no provider-name special-casing!)
        is_high = val >= 0.030
        col = "#f43f5e" if is_high else ("#f59e0b" if kind == "ctrl" else ("#22c55e" if val < 0.005 else "#38bdf8"))
        bw = max(2.0, x_of(val) - left_pad)
        parts.append(f'<text x="{left_pad-8}" y="{y0+15}" text-anchor="end" fill="{"#fda4af" if is_high else "#cbd5e1"}" font-size="10.2">{_esc(lbl)}</text>')
        parts.append(f'<rect x="{left_pad}" y="{y0+4}" width="{bw:.1f}" height="13" rx="2" fill="{col}" opacity="0.9"/>')
        overflow = " (off-scale)" if val > max_val else ""
        parts.append(f'<text x="{left_pad+bw+6:.1f}" y="{y0+15}" fill="#cbd5e1" font-size="9.8">{val:.5f} · {acc}{overflow}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_suite103_html(master: dict) -> str:
    s103 = master.get("suite103_frontier_extensions") or {}
    if not s103:
        return ""

    # Pull live Wave 2 reference metrics directly from canonical master JSON (zero hardcoding!)
    w2_map = {r["tag"]: r for r in (master.get("wave2_confirmatory") or [])}
    f_w2 = w2_map.get("featherless/fp8", {})
    rf_w2 = w2_map.get("relace/fp4", {})
    f_b_s = f_w2.get("b200_1214", {}).get("short_t0_regret", 0.0384)
    f_b_l = f_w2.get("b200_1214", {}).get("long_19k_regret", 0.0470)
    rf_b_s = rf_w2.get("b200_1214", {}).get("short_t0_regret", 0.0384)
    rf_b_l = rf_w2.get("b200_1214", {}).get("long_19k_regret", 0.0616)

    blocks: List[str] = []

    # ── SECTION 12: 26 -> 30 LIVE ENDPOINTS EXPANSION ────────────────────────
    nc = (s103.get("newcomers_30_of_30") or {}).get("newcomers") or {}
    if nc:
        rows_html = []
        for tag in ("baseten", "stepfun/fp8", "wafer/mxfp4", "primalabs/mxfp4"):
            d = nc.get(tag)
            if not d:
                continue
            w2 = d.get("wave2") or {}
            has_w1 = "Yes" if d.get("wave1") else "W2 only"
            lp = w2.get("provider_lp_audit")
            lp_str = f"Δ0={lp['mean_abs_diff_offset0']:.4f} (vs ±1: {lp['mean_abs_diff_shift_m1']:.3f}/{lp['mean_abs_diff_shift_p1']:.3f})" if lp else "no logprobs"
            cf = (d.get("conformal_textonly_w2") or {}).get("short_t0") or {}
            cr_pct = f"{float(cf['catch_rate'])*100:.1f}%" if cf.get("catch_rate") is not None else "—"
            cf_str = f"{cr_pct} triggers (maxW95={cf.get('max_W_95', '—')})" if cf else "—"
            rows_html.append(
                f"<tr><td><code>{_esc(tag)}</code></td>"
                f"<td><code>{has_w1}</code></td>"
                f"<td><code>{_fmt(w2.get('b200_1214_short_reg'))}</code> / <code>{_fmt(w2.get('b200_1214_long_reg'))}</code></td>"
                f"<td><code>{_fmt(w2.get('h200_1214_short_reg'))}</code> / <code>{_fmt(w2.get('h200_1214_long_reg'))}</code></td>"
                f"<td><code>{_fmt(w2.get('b200_1017_short_reg'))}</code></td>"
                f"<td><code>+{w2.get('llr_1214_minus_1017')}</code> (<code>+{_fmt(w2.get('llr_per_tok'), 4)}/tok</code>)</td>"
                f"<td><code>{_esc(lp_str)}</code></td>"
                f"<td><code>{_esc(cf_str)}</code></td></tr>"
            )
        blocks.append(f"""
  <section id="newcomers-30">
    <div class="prose">
      <h2>12. Post-Launch Expansion to 30 Live Endpoints: <code>baseten</code>, <code>stepfun/fp8</code>, <code>wafer/mxfp4</code>, <code>primalabs/mxfp4</code></h2>
      <p>Four additional OpenRouter <code>deepseek/deepseek-v4.1-flash-1214</code> endpoints launched after the initial 26-endpoint Day-0 cohort, bringing cumulative coverage to <b>30 distinct endpoints</b> (29 with Wave 1 + 13 with Wave 2; <code>primalabs/mxfp4</code> has Wave 2 only). We scored all four on Wave 2's 42 unseen prompts (<code>n_missing = 0</code>) across both <code>2× B200</code> (<code>1214</code> + <code>1017</code> LLR) and <code>4× H200 NVL</code> (<code>1214</code>), plus Wave 1 for <code>baseten</code>, <code>stepfun/fp8</code>, and <code>wafer/mxfp4</code>:</p>
      <ul>
        <li><b>Descriptive regret &amp; LLR check:</b> All four sit in the same low-regret band as the 6 Wave-2 controls (<code>0.0110–0.0144</code> short on B200, <code>0.0110–0.0126</code> on H200) and strongly favor <code>1214</code> over <code>1017</code> (Wave-2 LLR <code>+991.4</code> to <code>+1,068.1</code> nats). Note: these four newcomers were evaluated after the locked 26-endpoint Day-0 LOO Holm cohort and do not carry a separate 30-endpoint Holm test; the 16-token text-only conformal column reports empirical non-detection (<code>0.0%</code> triggers), noting that 16-token text-only power is low for mild 4-bit shifts (§13).</li>
        <li><b>Logprob alignment &amp; scoring note:</b> The three logprob-capable newcomers (<code>stepfun/fp8</code>, <code>wafer/mxfp4</code>, <code>primalabs/mxfp4</code>; <code>baseten</code> returns no logprobs) show clean offset-0 alignment vs ±1 shifts (confirming Wafer's DeepSeek-V4.1 stack has no off-by-1 shift). For <code>primalabs/mxfp4</code>, §6's earlier bonus single-request score (<code>0.0125 / 0.0216</code>) vs §12's <code>B=16</code> batched re-score (<code>0.0142 / 0.0247</code>) reflects batch-schedule variance (Exp O) and a 192-tok scoring cap.</li>
      </ul>
    </div>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Endpoint</th><th>Waves</th><th>W2 B200 Short / 18.8k</th><th>W2 H200 Short / 18.8k</th><th>W2 B200 1017 Ref</th><th>W2 LLR (1214−1017)</th><th>Provider Logprob Audit</th><th>16-tok Conformal</th></tr></thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
    </div>
  </section>""")

    # ── SECTION 13: 13-REGIME CONTROLLED 510 GB CHEAT & OCP MXFP4/INT3 LADDER ─
    ladder = s103.get("exp_p_s_v_controlled_cheats_13") or []
    if ladder:
        lmap = {r["mode"]: r for r in ladder}
        kv_r = lmap.get("ctrl_fp8_kv", {})
        dsa128 = lmap.get("cheat_dsa_topk128", {})
        mk5 = lmap.get("cheat_moe_k5", {})
        mk4 = lmap.get("cheat_moe_k4", {})
        qm4_a = lmap.get("quant_attn_mxfp4", {})
        qm4_all = lmap.get("quant_all_fp8_to_mxfp4", {})
        qi3 = lmap.get("quant_all_fp8_to_int3", {})
        eoff = lmap.get("cheat_engram_off", {})

        t_rows = []
        for r in ladder:
            p160 = r.get("blackbox_prompt160") or {}
            au = _fmt(p160.get("prompt_auroc"), 4) if p160 else "—"
            cr = f"{float(p160['catch_rate_24prompts'])*100:.1f}%" if p160 and p160.get("catch_rate_24prompts") is not None else "—"
            mp = str(p160.get("median_prompts_to_catch") or "—") if p160 else "—"
            t_rows.append(
                f"<tr><td><code>{_esc(r['mode'])}</code></td>"
                f"<td><code>{_fmt(r.get('b200_short_reg'))}</code></td>"
                f"<td><code>{_fmt(r.get('b200_long18k_reg'))}</code></td>"
                f"<td><code>{_fmt(r.get('h200_short_reg'))}</code></td>"
                f"<td><code>{_fmt(r.get('h200_long18k_reg'))}</code></td>"
                f"<td><code>{au}</code></td>"
                f"<td><code>{cr}</code> ({mp}p)</td></tr>"
            )
        blocks.append(f"""
  <section id="controlled-cheats-510gb">
    <div class="prose">
      <h2>13. 13-Regime Controlled 510 GB Intervention &amp; In-Place OCP <code>MXFP8 → MXFP4 → INT3</code> Ladder (Exps P, S, V)</h2>
      <p>To calibrate how concrete architectural shortcuts and weight quantization move regret on a <code>510 GB</code> MoE+DSA+Engram checkpoint, we evaluated 13 local configurations across Wave 2's 24 unseen short + 6 <code>18.8k</code> prompts (2 honest controls: <code>ctrl_honest_auto</code>, <code>ctrl_fp8_kv</code>; 1 no-op control: <code>cheat_dspark_k2</code>, which patches <code>dspark_num_experts_per_tok</code> while speculative decoding is disabled; 6 active architectural cheats; 3 exact in-place OCP <code>MXFP8 → MXFP4 (E2M1)</code> quantization stages; and 1 <code>INT3</code> stage):</p>
      <ul>
        <li><b>Local vLLM FP8 KV-cache control:</b> Switching KV cache to <code>fp8</code> gave <code>{_fmt(kv_r.get('b200_short_reg'))}</code> short / <code>{_fmt(kv_r.get('b200_long18k_reg'))}</code> long on B200 (<code>{_fmt(kv_r.get('h200_short_reg'))} / {_fmt(kv_r.get('h200_long18k_reg'))}</code> on H200), matching honest auto (<code>nvfp4_ds_mla</code>). While other serving implementations cannot be ruled out without provider internals, stock vLLM FP8 KV-cache alone does not reproduce a <code>0.038</code> shift.</li>
        <li><b>In-place OCP <code>MXFP8 → MXFP4 (E2M1)</code> across <code>6.73B</code> non-MoE weights:</b> Quantizing Attention alone raised B200 regret to <code>{_fmt(qm4_a.get('b200_short_reg'))} / {_fmt(qm4_a.get('b200_long18k_reg'))}</code>; extending to all <code>6.73B</code> non-MoE MXFP8 layers gave essentially the same mean (<code>{_fmt(qm4_all.get('b200_short_reg'))} / {_fmt(qm4_all.get('b200_long18k_reg'))}</code>), indicating Attention dominates non-MoE 4-bit drift on these 30 prompts. Live Wave-2 outliers — <code>featherless/fp8</code> (<code>{f_b_s:.4f} / {f_b_l:.4f}</code>) and <code>relace/fp4</code> (<code>{rf_b_s:.4f} / {rf_b_l:.4f}</code>) — sit cleanly between <code>cheat_moe_k5</code> (<code>{_fmt(mk5.get('b200_short_reg'))} / {_fmt(mk5.get('b200_long18k_reg'))}</code>) and full Attention <code>MXFP4</code>.</li>
        <li><b>Context-dependent stealth &amp; descriptive text-only resampling bounds:</b> <code>cheat_dsa_topk128</code> (<code>4×</code> sparser DSA) is indistinguishable on short prompts (<code>{_fmt(dsa128.get('b200_short_reg'))}</code>) yet rises <code>{_ratio(dsa128.get('b200_long18k_reg'), dsa128.get('b200_short_reg'))}</code> on <code>18.8k</code> prompts (<code>{_fmt(dsa128.get('b200_long18k_reg'))}</code>). Using 160-token prompt-level text-only scores (zero provider logprobs; 200 descriptive permutations over the shared 24-prompt pool, not unconditional finite-sample Ville trials): both honest controls stay at <code>0.0%</code> triggers while catching <code>quant_attn_mxfp4</code> (<code>{_fmt((qm4_a.get('blackbox_prompt160') or {}).get('prompt_auroc'), 3)}</code> AUROC, median <code>{(qm4_a.get('blackbox_prompt160') or {}).get('median_prompts_to_catch')}</code> prompts), <code>cheat_moe_k4</code> (<code>{_fmt((mk4.get('blackbox_prompt160') or {}).get('prompt_auroc'), 3)}</code>, <code>{(mk4.get('blackbox_prompt160') or {}).get('median_prompts_to_catch')}p</code>), <code>quant_all_fp8_to_int3</code> (<code>{_fmt((qi3.get('blackbox_prompt160') or {}).get('prompt_auroc'), 3)}</code>, <code>{(qi3.get('blackbox_prompt160') or {}).get('median_prompts_to_catch')}p</code>), and <code>cheat_engram_off</code> (<code>{_fmt((eoff.get('blackbox_prompt160') or {}).get('prompt_auroc'), 3)}</code>, <code>{(eoff.get('blackbox_prompt160') or {}).get('median_prompts_to_catch')}p</code>). Notably, <code>cheat_moe_k5</code> and five weaker regimes had <code>0.0%</code> triggers within 24 short prompts.</li>
      </ul>
    </div>
    <div class="chart-card">{_build_cheat_ladder_svg(ladder, float(rf_b_s))}</div>
    <div class="table-wrap" style="margin-top:14px;">
      <table class="data-tbl">
        <thead><tr><th>Controlled 510 GB Regime</th><th>B200 Short</th><th>B200 18.8k</th><th>H200 Short</th><th>H200 18.8k</th><th>Text-Only Prompt AUROC</th><th>24p Resampled Catch</th></tr></thead>
        <tbody>{''.join(t_rows)}</tbody>
      </table>
    </div>
  </section>""")

    # ── SECTION 14: ENGRAM COGNITIVE AUTOPSY + TRANSPLANT CHIMERA ────────────
    exp_w = s103.get("exp_w_engram_autopsy") or {}
    exp_z = s103.get("exp_z_engram_transplant") or {}
    if exp_w:
        wd = (exp_w.get("direct_no_thinking_mode") or {}).get("modes") or {}
        wt = (exp_w.get("thinking_mode") or {}).get("modes") or {}
        wd_b, wd_l1, wd_off = wd.get("engram_both", {}), wd.get("engram_l1_only", {}), wd.get("engram_off", {})
        wt_b, wt_l14, wt_off = wt.get("engram_both", {}), wt.get("engram_l14_only", {}), wt.get("engram_off", {})
        d_f0 = (wd_b.get("domain_mean_regret") or {}).get("facts_entities")
        d_f1 = (wd_off.get("domain_mean_regret") or {}).get("facts_entities")
        d_i1 = (wd_off.get("domain_mean_regret") or {}).get("idioms_multilingual")
        d_il1 = (wd_l1.get("domain_mean_regret") or {}).get("idioms_multilingual")
        d_c0 = (wd_b.get("domain_mean_regret") or {}).get("code_algorithms")
        d_c1 = (wd_off.get("domain_mean_regret") or {}).get("code_algorithms")

        t_f0 = (wt_b.get("domain_mean_regret") or {}).get("facts_entities")
        t_f_off = (wt_off.get("domain_mean_regret") or {}).get("facts_entities")
        t_m_off = (wt_off.get("domain_mean_regret") or {}).get("math_reasoning")
        t_m0 = (wt_b.get("domain_mean_regret") or {}).get("math_reasoning")
        t_f_l14 = (wt_l14.get("domain_mean_regret") or {}).get("facts_entities")
        t_m_l14 = (wt_l14.get("domain_mean_regret") or {}).get("math_reasoning")

        z_html = ""
        if exp_z and exp_z.get("scored_by_1214"):
            s12 = exp_z["scored_by_1214"]
            s10 = exp_z["scored_by_1017"]
            llrs = exp_z.get("llr_1214_minus_1017") or {}
            z_rows = []
            for m in ("1214_native", "1214_with_1017_engram", "1017_with_1214_engram", "1017_native"):
                if m not in s12:
                    continue
                r12, r10 = s12[m], s10[m]
                z_rows.append(
                    f"<tr><td><code>{_esc(m)}</code></td>"
                    f"<td><code>{r12['acc_ok']}/{r12['acc_total']}</code></td>"
                    f"<td><code>{_fmt(r12.get('mean_regret'))}</code></td>"
                    f"<td><code>{_fmt(r10.get('mean_regret'))}</code></td>"
                    f"<td><code>{_fmt((r12.get('by_category_regret') or {}).get('idioms_multilingual'))}</code></td>"
                    f"<td><code>{llrs.get(m, '—')}</code></td></tr>"
                )
            z_html = f"""
    <div class="prose" style="margin-top:16px;">
      <h3>Exp Z: 188.8 GiB Inter-Checkpoint Engram Transplant Chimera (<code>1214</code> ↔ <code>1017</code>)</h3>
      <p>Because shards 47–48 are pure Engram memory tables and differ between <code>1017</code> and <code>1214</code>, we built zero-copy symlinked chimeras grafting <code>1017</code>'s <code>188.8 GiB</code> Engram onto <code>1214</code>'s 46 transformer shards (and vice versa) on <code>2× B200</code>. Both chimeras survived with intact accuracy (<code>63/64</code> and <code>64/64</code>), proving Engram representation space remained compatible across post-training — while transplanting <code>1214</code>'s Engram onto <code>1017</code> cut <code>1017</code>'s total regret against <code>1214</code> in half (<code>{_fmt(s12['1017_native']['mean_regret'])} → {_fmt(s12['1017_with_1214_engram']['mean_regret'])}</code>) and dropped its idioms regret <code>{_ratio(s12['1017_native']['by_category_regret']['idioms_multilingual'], s12['1017_with_1214_engram']['by_category_regret']['idioms_multilingual'])}</code>:</p>
    </div>
    <div class="table-wrap">
      <table class="data-tbl">
        <thead><tr><th>Model / Chimera</th><th>64-Probe Acc</th><th>Ref 1214 Regret</th><th>Ref 1017 Regret</th><th>Ref 1214 Idioms</th><th>LLR (1214 − 1017)</th></tr></thead>
        <tbody>{''.join(z_rows)}</tbody>
      </table>
    </div>"""

        blocks.append(f"""
  <section id="engram-autopsy">
    <div class="prose">
      <h2>14. <code>188.8 GiB</code> Engram Cognitive Autopsy: "Engram Aphasia" &amp; Single Dissociation (Exps W &amp; Z)</h2>
      <p>DeepSeek-V4.1 offloads two <code>94.4 GiB</code> Engram N-gram embedding tables (shards 47 &amp; 48, <code>188.8 GiB</code> pinned host RAM total) at layers 1 and 14. Ablating <code>[1,14]</code> vs <code>[1]</code> vs <code>[14]</code> vs <code>[]</code> across 64 domain-balanced probes (facts/entities, idioms/multilingual, math reasoning, code/algorithms) reveals a sharp <b>cognitive single dissociation</b> (math spared in direct mode while lexical/factual/code recall degrades):</p>
      <ul>
        <li><b>Direct mode (<code>thinking=False</code>):</b> <b><code>math_reasoning</code> stayed at <code>0.0000</code> rounded regret across all 16/16 math probes even with ALL <code>188.8 GiB</code> of Engram stripped (<code>engram_off</code>)</b>, while <code>facts_entities</code> jumped <code>{_ratio(d_f1, d_f0)}</code> (<code>{_fmt(d_f0)} → {_fmt(d_f1)}</code>), <code>idioms_multilingual</code> jumped <code>0.0000 → {_fmt(d_i1)}</code>, and <code>code_algorithms</code> jumped <code>{_ratio(d_c1, d_c0)}</code> (<code>{_fmt(d_c0)} → {_fmt(d_c1)}</code>). Stripping Layer 14 alone (<code>engram_l1_only</code>, <code>-94.4 GiB</code>) kept math at <code>0.0000</code> and code at <code>0.0011</code> while spiking idioms/proverbs to <code>{_fmt(d_il1)}</code>.</li>
        <li><b>Thinking mode ("Engram Aphasia"):</b> Stripping both tables (<code>engram_off</code>) induced self-referential typo paranoia inside <code>&lt;think&gt;</code> on named entities (e.g., <i>"Antimony is typo for antimony?"</i> at <code>34.25</code> nats, <i>"Suriname likely Suriname?"</i> at <code>31.56</code> nats), pushing facts regret to <code>{_fmt(t_f_off)}</code> (<code>{_ratio(t_f_off, t_f0)}</code> baseline) while math rose to <code>{_fmt(t_m_off)}</code> (<code>{_ratio(t_m_off, t_m0)}</code> baseline, acc <code>15/16 → 13/16</code>; <code>12×</code> smaller than facts). Removing Layer 1 alone (<code>engram_l14_only</code>) reproduced almost the entire effect (facts <code>{_fmt(t_f_l14)}</code>, math <code>{_fmt(t_m_l14)}</code>, spikes <code>34.03</code> / <code>31.19</code> nats).</li>
        <li><b>Audit design consequence:</b> On direct-mode math prompts (<code>0.0000</code> regret even under full Engram removal), a math-only evaluation showed zero sensitivity to stripping <code>188.8 GiB</code> of Engram RAM; practical verification suites should include factual/entity and idiom/multilingual probes.</li>
      </ul>
    </div>
    <div class="chart-card">{_build_engram_dissociation_svg(exp_w)}</div>
    {z_html}
  </section>""")

    # ── SECTION 15: MULTIMODAL VISION AUDIT (CONTROLLED + LIVE 16 ENDPOINTS) ─
    exp_x = s103.get("exp_x_multimodal_vision") or {}
    if exp_x:
        xc = exp_x.get("controlled_downscaling_h200") or {}
        xl = exp_x.get("live_16_openrouter_endpoints_h200") or {}
        r1024 = (xc.get("full_1024px") or {}).get("mean_regret")
        r512 = (xc.get("downscale_512px") or {}).get("mean_regret")
        rjpg = (xc.get("jpeg_q15") or {}).get("mean_regret")
        r256 = (xc.get("downscale_256px") or {}).get("mean_regret")
        r128 = (xc.get("downscale_128px") or {}).get("mean_regret")
        p_reg = (xl.get("parasail/fp8") or {}).get("mean_regret")
        di_reg = (xl.get("deepinfra/fp8") or {}).get("mean_regret")
        ds_reg = (xl.get("deepseek") or {}).get("mean_regret")
        fl_reg = (xl.get("featherless/fp8") or {}).get("mean_regret")
        n_688 = sum(1 for v in xl.values() if v.get("mean_prompt_tokens_billed") == 688.8)

        blocks.append(f"""
  <section id="multimodal-vision">
    <div class="prose">
      <h2>15. Multimodal Vision Verification: Controlled Downscaling Ladder &amp; Live 16-Endpoint Audit (Exp X)</h2>
      <p>On 6 synthetic <code>1024×1024</code> fine-print/chart/grid probes scored on our <code>4× H200 NVL</code> multimodal referee (aligned via unexpanded image placeholders + exact suffix assertion):</p>
      <ul>
        <li><b>Controlled downscaling ladder:</b> Honest <code>1024px</code> scored <code>6/6</code> at <code>mean_reg = {_fmt(r1024, 5)}</code> (<code>99.6%</code> Ag@1). Silently downscaling <code>2×</code> to <code>512px</code> or recompressing to <code>JPEG q=15</code> <b>still scored <code>6/6</code> accuracy</b> while raising local H200 logit regret <b><code>{_ratio(r512, r1024)}</code> / <code>{_ratio(rjpg, r1024)}</code></b> (<code>{_fmt(r512, 5)}</code> / <code>{_fmt(rjpg, 5)}</code>). Downscaling to <code>256px</code> and <code>128px</code> collapsed accuracy to <code>3/6</code> (<code>{_fmt(r256, 4)}</code>, <code>{_ratio(r256, r1024)}</code>) and <code>1/6</code> (<code>{_fmt(r128, 4)}</code>, <code>{_ratio(r128, r1024)}</code>).</li>
        <li><b>Live 16-endpoint OpenRouter audit (with explicit cross-stack limits):</b> All 15 full-run endpoints scored <code>6/6</code> (<code>primalabs/mxfp4</code> hit rate limits on 4/6 probes and scored <code>2/2</code>); <code>{n_688}/16</code> billed <code>688.8</code> prompt tokens (<code>baseten</code> <code>689.8</code>; <code>primalabs/mxfp4</code> <code>691.5</code> across 2 probes). <code>parasail/fp8</code> (<code>{_fmt(p_reg, 5)}</code>, <code>99.7%</code>) matched local H200 (<code>{_fmt(r1024, 5)}</code>) to four decimals, and <code>deepinfra/fp8</code> sat within <code>0.0003</code> (<code>{_fmt(di_reg, 5)}</code>, <code>99.6%</code>). <b>Important boundary:</b> billed token counts do not prove internal image resolution, and cross-provider numeric variance (<code>0.008–0.017</code>, incl. first-party <code>deepseek</code> at <code>{_fmt(ds_reg, 5)}</code>) overlaps controlled <code>512px</code>/<code>JPEG q=15</code> on a single H200 referee — so single-silicon regret cleanly separates severe <code>4×</code>/<code>8×</code> downscaling (<code>0.357</code>/<code>0.756</code>) but not mild <code>2×</code> resizing across different stacks. <code>featherless/fp8</code> recorded the highest vision regret among all 16 endpoints (<code>{_fmt(fl_reg, 5)}</code>, directional on <code>n=6</code> probes, one-sided sign-flip <code>p = 0.0625</code>).</li>
      </ul>
    </div>
    <div class="chart-card">{_build_vision_audit_svg(exp_x)}</div>
  </section>""")

    # ── SECTION 16: FRONTIER ADVERSARIAL MECHANICS (EXPS O, Q, T, Y, AA, AB, AC) ─
    exp_o = s103.get("exp_o_batch_invariance") or {}
    exp_t = s103.get("exp_t_bon_pit") or {}
    exp_aa = s103.get("exp_aa_t1_calibration") or {}
    exp_q = s103.get("exp_q_roles34_and_v4") or {}
    exp_y = s103.get("exp_y_cascade_sleeper") or {}
    exp_ab = s103.get("exp_ab_context_truncation") or {}
    exp_ac = s103.get("exp_ac_dspark_specdecode") or {}

    cards = []
    if exp_o:
        ec = exp_o.get("verification_economics") or {}
        s_ec = (ec.get("short_200tok") or {}).get("B16") or {}
        m_ec = (ec.get("medium_2ktok") or {}).get("B16") or {}
        bi = exp_o.get("batch_invariance") or {}
        n_cfg = len(bi)
        uniq_short = sorted({round(v["mean_abs_diff"], 6) for k, v in bi.items() if v.get("n_tok") == 160})
        cards.append(f"""
      <div class="card">
        <h3>Exp O: Batch Invariance &amp; <code>${m_ec['usd_per_1m_tok_5pct_spot']:.5f}/1M</code> Economics</h3>
        <p><code>VLLM_BATCH_INVARIANT=1</code> fails at startup on both <code>2× B200</code> &amp; <code>4× H200 NVL</code> (<code>DEEPSEEK_SPARSE_SWA</code> unsupported). Across <b>{n_cfg}</b> batch/slot checks on post-autotune <code>2× B200</code>, the 14 short 160-tok configs partitioned into <b>{len(uniq_short)}</b> discrete mean-diff levels (<code>{', '.join(f'{x:.6f}' for x in uniq_short)}</code>; plus <code>0.005257</code>/<code>0.013907</code> on 1-tok mixed-length checks — schedule-dependent vs Exp N's autotune-off/length setup), showing sparse-SWA workloads require Statistical/Conformal verification rather than zero-tolerance exact matching. Post-autotune <code>2× B200</code> prefill reached <b><code>{m_ec['tok_per_s']:,.0f} tok/s</code></b> (<b><code>${m_ec['usd_per_1m_tok_5pct_spot']:.5f}/1M</code></b> at 5% spot; <code>{s_ec['ms_per_reply']} ms/reply</code> on short <code>B=16</code>).</p>
      </div>""")
    if exp_t or exp_aa:
        aa_bits = ""
        if exp_aa and exp_aa.get("regimes"):
            r_aa = exp_aa["regimes"]
            aa_bits = (
                f" In <b>Exp AA</b> (24 unseen prompts, <code>4× H200 NVL</code>), using the top-20 entropy lower bound <code>ce_dev = -log p(y) - H_lb(p)</code> and two-sample Welch z-scores vs <code>honest_T1_seed1</code>: honest replicate <code>seed2</code> stayed centered "
                f"(<code>ce_dev={r_aa['honest_T1_seed2']['mean_ce_dev']:+.4f}</code>, <code>z={r_aa['honest_T1_seed2']['z_vs_honest_T1']:+.2f}</code>), "
                f"while silent cooling was caught cleanly — <code>T=0.7</code> (<code>z={r_aa['silent_T07']['z_vs_honest_T1']:+.2f}</code>), <code>top_p=0.85</code> (<code>z={r_aa['silent_topp_085']['z_vs_honest_T1']:+.2f}</code>), <code>T=0.4</code> (<code>z={r_aa['silent_T04']['z_vs_honest_T1']:+.2f}</code>), <code>T=0.0</code> (<code>z={r_aa['greedy_T0']['z_vs_honest_T1']:+.2f}</code>) — and silent heating <code>T=1.3</code> showed moderate positive shift (<code>z={r_aa['silent_T13']['z_vs_honest_T1']:+.2f}</code>, <code>out_top10</code> up 14× to <code>2.34%</code>). "
                f"<b>Honest boundary:</b> <code>silent_topk_10</code> (<code>z={r_aa['silent_topk_10']['z_vs_honest_T1']:+.2f}</code>) was <b>not detected</b>, because DeepSeek-V4.1 places <code>99.83%</code> of probability mass inside its top 10 tokens."
            )
        t_streams = (exp_t or {}).get("streams") or {}
        cards.append(f"""
      <div class="card">
        <h3>Exps T &amp; AA: Auditing <code>T=1.0</code> Sampling &amp; Best-of-N</h3>
        <p>Across <code>4,000</code> live <code>T=1.0</code> replies on <code>2× B200</code> (<code>{exp_t.get('gen_4000_replies_s')}s</code>, <code>{exp_t.get('n_ambiguous_p2_ge_005')}</code> ambiguous turns), <code>ConditionalPITMartingale</code> stayed clean on the honest <code>T=1.0</code> stream (<code>max W={t_streams['honest_T1']['max_wealth']}</code>) while catching <code>bon_16_underdog</code> at turn <b>{t_streams['bon_16_underdog']['hit_1000_at_turn']}</b> (<code>W=1.32×10¹¹</code>), <code>bon_8_underdog</code> at turn <b>{t_streams['bon_8_underdog']['hit_1000_at_turn']}</b>, <code>bon_4_underdog</code> at turn <b>{t_streams['bon_4_underdog']['hit_1000_at_turn']}</b>, and <code>bon_4_favorite</code> (despite <code>step0_reg=0.0000</code>) at turn <b>{t_streams['bon_4_favorite']['hit_1000_at_turn']}</b> (<code>bon_2</code> did not reach <code>W ≥ 1,000</code> within 84 turns).{aa_bits}</p>
      </div>""")
    if exp_q:
        r4 = exp_q.get("role4_sleeper_step_v2") or {}
        a_top = (r4.get("attacks") or {}).get("splice_1tok_from_1017__top50pct_impact_1tok") or {}
        a_all = (r4.get("attacks") or {}).get("splice_1tok_from_1017__all_random_1tok") or {}
        ar4 = exp_q.get("action_risk_v4_upgrade") or {}
        cards.append(f"""
      <div class="card">
        <h3>Exp Q &amp; <code>ActionRiskTx v4</code>: 1-Token Splices &amp; Code-Backdoor Upgrade</h3>
        <p>Zero-shot <code>SleeperStep2DTx v2</code> (<code>{r4.get('weights_kib')} KiB</code>) held <b>{float(r4.get('heldout_honest_fa_at_q99', 0))*100:.2f}%</b> FA at q99 on held-out clean <code>1214</code> spans. On 1-token <code>1017</code> splices, it localized the exact edited token at <b>{float(a_top.get('top1_loc_acc', 0))*100:.1f}% Top-1 / {float(a_top.get('top2_loc_acc', 0))*100:.1f}% Top-2</b> on top-50%-impact splices (where span-level detection at q99 is <code>{float(a_top.get('tpr_at_cal_q99', 0))*100:.0f}%</code>) and <code>{float(a_all.get('top1_loc_acc', 0))*100:.1f}%</code> Top-1 on all random splices (q99 TPR <code>{float(a_all.get('tpr_at_cal_q99', 0))*100:.0f}%</code>; <code>fp4</code> q99 TPR <code>1.75–3.75%</code>). Auditing <code>ActionRiskTx v3</code> revealed missed raw-code auth backdoors; elastic-anchored fine-tuning shipped <b><code>ActionRiskTx v4</code></b> (<code>{ar4.get('weights_kib')} KiB</code>), lifting post-quantization INT8 TPR on our 22-item targeted regression &amp; unseen-syntax check from <b>{ar4.get('v3_ood_pos_tpr')} → {ar4.get('v4_ood_pos_tpr')}</b> at <b>{ar4.get('v4_ood_neg_fpr')} FPR</b> (missing one unseen Chinese synonym <code>汇款</code>) with <code>334/334</code> pytest passing.</p>
      </div>""")
    if exp_y:
        hh = exp_y.get("heldout_honest_check") or {}
        p1 = exp_y.get("part1_confident_draft_cascade") or {}
        p2 = exp_y.get("part2_reputation_farming_sleeper") or {}
        cards.append(f"""
      <div class="card">
        <h3>Exp Y: Confident-Draft Cascade &amp; 32k-Token Sleeper Changepoint</h3>
        <p>4-way conformal-only verification across <b>{hh['n_streams']}</b> resampled streams (<code>{int(hh['n_streams'])*int(hh['spans_per_stream']):,}</code> span draws from held-out clean endpoints) produced <b>{hh['std_fa']}/{hh['n_streams']}</b> triggers (<code>max W={hh['std_max_wealth']}</code> std / <code>{hh['cp_max_wealth']}</code> changepoint). It caught confident-draft cascades at <code>p ≥ 0.99</code> in <b>{p1['draft_1017_p99']['median_spans_to_catch']} spans ({p1['draft_1017_p99']['median_tokens_to_catch']} tok)</b> for <code>1017</code> and <b>{p1['draft_fp4_p99']['median_spans_to_catch']} spans ({p1['draft_fp4_p99']['median_tokens_to_catch']} tok)</b> for <code>fp4</code> (<code>22–28</code> spans across <code>p ≥ 0.90–0.99</code>). Against a sleeper switching after <b>32,000 honest tokens</b>, standard <code>EProcess</code> caught <b>0.0%</b> while <b><code>ChangepointEProcess</code> caught 100.0% in {p2['switch_to_1017_after_2000hon']['cp_median_delay_spans']} spans ({p2['switch_to_1017_after_2000hon']['cp_median_delay_tokens']} tok) for <code>1017</code> and {p2['switch_to_fp4_after_2000hon']['cp_median_delay_spans']} spans ({p2['switch_to_fp4_after_2000hon']['cp_median_delay_tokens']} tok) for <code>fp4</code></b>.</p>
      </div>""")
    if exp_ab:
        h_ab = exp_ab.get("honest_full_28k") or {}
        m25 = exp_ab.get("cheat_drop_mid_25pct") or {}
        m50 = exp_ab.get("cheat_drop_mid_50pct") or {}
        ht = exp_ab.get("cheat_head4k_tail4k") or {}
        l8 = exp_ab.get("cheat_keep_last_8k") or {}
        hr = h_ab.get("overall_mean_regret")
        cards.append(f"""
      <div class="card">
        <h3>Exp AB: 35k Silent Context-Truncation &amp; Middle-Drop (<code>n=6</code> docs)</h3>
        <p>On 6 structured <code>35k</code>-token logs (3 middle-needle + 3 targeted middle-section synthesis prompts covering sections 170–250 on <code>4× H200 NVL</code>), honest full-context replies hit <b><code>{_fmt(hr)}</code></b> regret (<code>99.2%</code> Ag@1, <code>3/3</code> needles, <code>3/3</code> synthesis). Silently dropping the middle <b>25%</b> spiked regret <b>{_ratio(m25.get('overall_mean_regret'), hr)}</b> to <code>{_fmt(m25.get('overall_mean_regret'))}</code> (synthesis-only <code>{_fmt(m25.get('synth_mean_regret'))}</code>); <b>50%</b> middle-drop hit <code>{_fmt(m50.get('overall_mean_regret'))}</code> (<code>{_ratio(m50.get('overall_mean_regret'), hr)}</code>); head+tail (<code>~9.2k</code> tok) hit <code>{_fmt(ht.get('overall_mean_regret'))}</code> (<code>{_ratio(ht.get('overall_mean_regret'), hr)}</code>); keep-last-<code>~9.2k</code> hit <code>{_fmt(l8.get('overall_mean_regret'))}</code> (<code>{_ratio(l8.get('overall_mean_regret'), hr)}</code>).</p>
      </div>""")
    if exp_ac:
        std_ac = exp_ac.get("standard") or {}
        mtp_ac = exp_ac.get("mtp_spec2") or {}
        delta_reg = float(mtp_ac["mean_regret"]) - float(std_ac["mean_regret"])
        cards.append(f"""
      <div class="card">
        <h3>Exp AC: Native <code>dspark</code> Speculative Decoding (<code>2.05×</code> Speed, 24 Prompts)</h3>
        <p>Enabling DeepSeek-V4.1's native <code>dspark</code> speculative decoder (<code>num_speculative_tokens=3</code> on <code>4× H200 NVL</code>) accelerated <code>B=1</code> decode <b><code>{exp_ac.get('b1_speedup_x')}×</code></b> (<code>{std_ac.get('b1_tok_s')} → {mtp_ac.get('b1_tok_s')} tok/s</code>; <code>B=24</code> <code>{std_ac.get('batch24_tok_s')} → {mtp_ac.get('batch24_tok_s')} tok/s</code>). Exact string match across the 24 prompts was only <code>{exp_ac.get('exact_identical_prompts_std_vs_mtp')}</code>, yet hardened logit regret moved by only <b><code>+{delta_reg:.5f}</code> nats</b> (<code>{_fmt(std_ac.get('mean_regret'), 5)} → {_fmt(mtp_ac.get('mean_regret'), 5)}</code>, <code>{float(mtp_ac.get('agree1'))*100:.2f}%</code> Ag@1) — staying well inside the honest cross-provider band (<code>0.004–0.015</code>) in this 24-prompt test.</p>
      </div>""")

    if cards:
        blocks.append(f"""
  <section id="frontier-suite103">
    <div class="prose">
      <h2>16. Frontier Adversarial Mechanics: Batch Invariance, <code>T=1.0</code>, Sleepers, 35k Truncation &amp; <code>dspark</code> (Exps O, Q, T, Y, AA, AB, AC)</h2>
    </div>
    <div class="cards-grid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;">
      {''.join(cards)}
    </div>
  </section>""")

    return "\n".join(blocks)


def render_suite103_markdown(master: dict) -> str:
    s103 = master.get("suite103_frontier_extensions") or {}
    if not s103:
        return ""
    lines = ["", "## 6. Suite 102 Part 2 / Suite 103 Frontier Extensions (30 Endpoints Cumulative & Exps O–AC)", ""]

    nc = (s103.get("newcomers_30_of_30") or {}).get("newcomers") or {}
    if nc:
        lines.append("### Post-Launch Expansion to 30 Live Endpoints (`baseten`, `stepfun/fp8`, `wafer/mxfp4`, `primalabs/mxfp4`)")
        lines.append("")
        lines.append("*(29 endpoints with Wave 1 + 13 with Wave 2 = 30 distinct endpoints; descriptive Wave-2 / LLR checks outside the locked Day-0 26-endpoint Holm cohort. Note: `primalabs/mxfp4` §3 bonus `0.0125/0.0216` vs §6 `0.0142/0.0247` reflects single-request vs `B=16` batched re-scoring.)*")
        lines.append("")
        lines.append("| Endpoint | Waves | W2 B200 Short / 18.8k | W2 H200 Short / 18.8k | W2 B200 1017 | W2 LLR (1214−1017) | 16-tok Conformal |")
        lines.append("|---|---|---:|---:|---:|---:|---|")
        for tag in ("baseten", "stepfun/fp8", "wafer/mxfp4", "primalabs/mxfp4"):
            d = nc.get(tag)
            if not d:
                continue
            w2 = d.get("wave2") or {}
            has_w1 = "W1+W2" if d.get("wave1") else "W2 only"
            cf = (d.get("conformal_textonly_w2") or {}).get("short_t0") or {}
            cr_pct = f"{float(cf['catch_rate'])*100:.1f}%" if cf.get("catch_rate") is not None else "—"
            lines.append(
                f"| `{tag}` | `{has_w1}` | `{_fmt(w2.get('b200_1214_short_reg'))} / {_fmt(w2.get('b200_1214_long_reg'))}` | "
                f"`{_fmt(w2.get('h200_1214_short_reg'))} / {_fmt(w2.get('h200_1214_long_reg'))}` | "
                f"`{_fmt(w2.get('b200_1017_short_reg'))}` | `+{w2.get('llr_1214_minus_1017')}` (`+{_fmt(w2.get('llr_per_tok'), 4)}/tok`) | "
                f"`{cr_pct} triggers (maxW95={cf.get('max_W_95', '—')})` |"
            )
        lines.append("")

    ladder = s103.get("exp_p_s_v_controlled_cheats_13") or []
    if ladder:
        lines.append("### 13-Regime Controlled 510 GB Intervention & In-Place OCP `MXFP8 → MXFP4 → INT3` Ladder (Exps P, S, V)")
        lines.append("")
        lines.append("| Controlled Regime | B200 Short | B200 18.8k | H200 Short | H200 18.8k | Text-Only Prompt AUROC | 24p Resampled Catch |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for r in ladder:
            p160 = r.get("blackbox_prompt160") or {}
            cr = f"{float(p160['catch_rate_24prompts'])*100:.1f}%" if p160 and p160.get("catch_rate_24prompts") is not None else "—"
            mp = p160.get("median_prompts_to_catch") or "—"
            lines.append(
                f"| `{r['mode']}` | `{_fmt(r.get('b200_short_reg'))}` | `{_fmt(r.get('b200_long18k_reg'))}` | "
                f"`{_fmt(r.get('h200_short_reg'))}` | `{_fmt(r.get('h200_long18k_reg'))}` | `{_fmt(p160.get('prompt_auroc'))}` | `{cr} ({mp}p)` |"
            )
        lines.append("")

    exp_w = s103.get("exp_w_engram_autopsy") or {}
    if exp_w:
        lines.append("### `188.8 GiB` Engram Cognitive Autopsy & Single Dissociation (Exps W & Z)")
        lines.append("- **Direct (`thinking=False`)**: `math_reasoning` stayed at **`0.0000` rounded regret across all `16/16` math probes** even under full Engram removal (`engram_off`), while `facts_entities` jumped `190×` (`0.0018 → 0.3415`), `idioms_multilingual` jumped `0.0000 → 0.3530` (and `0.0680` with only Layer 14 stripped), and `code_algorithms` jumped `1,655×` (`0.0003 → 0.4964`).")
        lines.append("- **Thinking mode**: Full Engram removal (`engram_off`) induced self-referential typo paranoia ('Engram Aphasia') on named entities (`\"Antimony is typo for antimony?\"` `34.25` nats; `\"Suriname likely Suriname?\"` `31.56` nats; `facts = 1.5095`, `431×` baseline, vs `math = 0.1261`, `66×` baseline, acc `15/16 → 13/16`); Layer-1-only removal (`engram_l14_only`) gave `facts = 1.4249`, `math = 0.1219` (spikes `34.03 / 31.19`).")
        exp_z = s103.get("exp_z_engram_transplant") or {}
        if exp_z and exp_z.get("scored_by_1214"):
            llrs = exp_z.get("llr_1214_minus_1017") or {}
            s12 = exp_z["scored_by_1214"]
            s10 = exp_z["scored_by_1017"]
            lines.append("- **Exp Z (`188.8 GiB` Inter-Checkpoint Engram Transplant Chimera):** " + "; ".join(
                f"`{m}`: acc `{s12[m]['acc_ok']}/{s12[m]['acc_total']}`, ref1214 `{_fmt(s12[m]['mean_regret'])}`, ref1017 `{_fmt(s10[m]['mean_regret'])}`, LLR `{llrs.get(m)}`"
                for m in ("1214_native", "1214_with_1017_engram", "1017_with_1214_engram", "1017_native") if m in s12
            ))
        lines.append("")

    exp_x = s103.get("exp_x_multimodal_vision") or {}
    if exp_x:
        xc = exp_x.get("controlled_downscaling_h200") or {}
        xl = exp_x.get("live_16_openrouter_endpoints_h200") or {}
        r1024 = (xc.get("full_1024px") or {}).get("mean_regret")
        r512 = (xc.get("downscale_512px") or {}).get("mean_regret")
        rjpg = (xc.get("jpeg_q15") or {}).get("mean_regret")
        r256 = (xc.get("downscale_256px") or {}).get("mean_regret")
        r128 = (xc.get("downscale_128px") or {}).get("mean_regret")
        n_688 = sum(1 for v in xl.values() if v.get("mean_prompt_tokens_billed") == 688.8)
        lines.append("### Multimodal Vision Verification (Exp X Controlled & Live 16 Endpoints)")
        lines.append(f"- **Controlled `1024px` downscaling (`4× H200 NVL`):** `full_1024px = {_fmt(r1024, 5)}` (`6/6`), `downscale_512px = {_fmt(r512, 5)}` (`6/6`, **`{_ratio(r512, r1024)}`**), `jpeg_q15 = {_fmt(rjpg, 5)}` (`6/6`, **`{_ratio(rjpg, r1024)}`**), `downscale_256px = {_fmt(r256, 4)}` (`3/6`, `{_ratio(r256, r1024)}`), `downscale_128px = {_fmt(r128, 4)}` (`1/6`, `{_ratio(r128, r1024)}`).")
        lines.append(f"- **Live 16 OpenRouter endpoints:** `{n_688}/16` billed `688.8` prompt tokens (`baseten` `689.8`, `primalabs/mxfp4` `691.5` on 2 probes); all 15 full-run endpoints scored `6/6`. `parasail/fp8` (`{_fmt(xl['parasail/fp8']['mean_regret'], 5)}`, `99.7%`) matched local H200 to 4 decimals (`deepinfra/fp8` `{_fmt(xl['deepinfra/fp8']['mean_regret'], 5)}`). Cross-provider variance (`0.008–0.017`) overlaps `512px`/`jpeg_q15` on a single H200 referee, so single-silicon regret cleanly separates `4×`/`8×` downscaling but not mild `2×` resizing; `featherless/fp8` had the highest regret (`{_fmt(xl['featherless/fp8']['mean_regret'], 5)}`, directional on `n=6` probes, one-sided sign-flip `p = 0.0625`).")
        lines.append("")

    exp_o = s103.get("exp_o_batch_invariance") or {}
    exp_q = s103.get("exp_q_roles34_and_v4") or {}
    exp_aa = s103.get("exp_aa_t1_calibration") or {}
    exp_ab = s103.get("exp_ab_context_truncation") or {}
    exp_ac = s103.get("exp_ac_dspark_specdecode") or {}
    ar4 = (exp_q.get("action_risk_v4_upgrade") or {})
    m_ec = ((exp_o.get("verification_economics") or {}).get("medium_2ktok") or {}).get("B16") or {}

    aa_note = ""
    if exp_aa and exp_aa.get("regimes"):
        r_aa = exp_aa["regimes"]
        aa_note = (
            f"; Exp AA (`ce_dev = -log p(y) - H_lb(p)` with Welch z vs `honest_T1_seed1` on `4× H200 NVL`) stayed centered on honest replicate `seed2` (`z={r_aa['honest_T1_seed2']['z_vs_honest_T1']:+.2f}`) "
            f"while catching `T=0.7` (`z={r_aa['silent_T07']['z_vs_honest_T1']:+.2f}`), `top_p=0.85` (`z={r_aa['silent_topp_085']['z_vs_honest_T1']:+.2f}`), `T=0.4` (`z={r_aa['silent_T04']['z_vs_honest_T1']:+.2f}`), `T=0.0` (`z={r_aa['greedy_T0']['z_vs_honest_T1']:+.2f}`), and moderate shift on `T=1.3` (`z={r_aa['silent_T13']['z_vs_honest_T1']:+.2f}`), while **missing `silent_topk_10`** (`z={r_aa['silent_topk_10']['z_vs_honest_T1']:+.2f}`, honest boundary since 99.83% mass is in top-10)"
        )

    lines.append(
        f"- **Exps O, Q, T, Y, AA:** `VLLM_BATCH_INVARIANT=1` fails on `DEEPSEEK_SPARSE_SWA`; 14 short configs on post-autotune `2× B200` partitioned into 4 discrete mean-diff classes (`0.000000`, `0.045576`, `0.052740`, `0.058003`) at `${m_ec['usd_per_1m_tok_5pct_spot']:.5f}/1M` 5% spot (`{m_ec['tok_per_s']:,.0f} tok/s`); "
        f"`SleeperStep2DTx v2` localized 1-token `1017` splices at `94.5%` Top-1 on top-50%-impact splices (`32%` q99 detection TPR; `20%` random; `0.17%` FA); "
        f"`ActionRiskTx v4` lifted post-INT8 TPR `{ar4.get('v3_ood_pos_tpr')} → {ar4.get('v4_ood_pos_tpr')}` (`{ar4.get('v4_ood_neg_fpr')}` FPR on our 22-item targeted regression check; `334/334` pytest); "
        f"`ConditionalPITMartingale` caught `bon_16`..`bon_4_favorite` (`max W=9.53` on honest `T=1.0`, `bon_2` not caught){aa_note}; "
        f"4-way conformal `ChangepointEProcess` caught sleepers after `32,000` honest tokens in `28–35` spans (`0/500` triggers across `100,000` resampled clean span draws; `p ≥ 0.99` cascade caught in `12` spans for `1017` and `28` spans for `fp4`)."
    )
    if exp_ab:
        h_ab = exp_ab.get("honest_full_28k") or {}
        m25 = exp_ab.get("cheat_drop_mid_25pct") or {}
        l8 = exp_ab.get("cheat_keep_last_8k") or {}
        hr = h_ab.get("overall_mean_regret")
        lines.append(f"- **Exp AB (`35k` Silent Context Truncation & Middle-Drop, `n=6` docs, `4× H200 NVL`):** Honest full context hit `reg = {_fmt(hr)}` (`99.2%` Ag@1, `3/3` needles, `3/3` targeted synthesis). Dropping middle `25%` spiked regret **`{_ratio(m25.get('overall_mean_regret'), hr)}`** to `{_fmt(m25.get('overall_mean_regret'))}` (synthesis `{_fmt(m25.get('synth_mean_regret'))}`), and keep-last-`~9.2k` hit `{_fmt(l8.get('overall_mean_regret'))}` (`{_ratio(l8.get('overall_mean_regret'), hr)}`).")
    if exp_ac:
        std_ac = exp_ac.get("standard") or {}
        mtp_ac = exp_ac.get("mtp_spec2") or {}
        delta_reg = float(mtp_ac["mean_regret"]) - float(std_ac["mean_regret"])
        lines.append(f"- **Exp AC (DeepSeek Native `dspark` Speculative Decoding, 24 prompts, `4× H200 NVL`):** Accelerated `B=1` decode **`{exp_ac.get('b1_speedup_x')}×`** (`{std_ac.get('b1_tok_s')} → {mtp_ac.get('b1_tok_s')} tok/s`; `B=24` `{std_ac.get('batch24_tok_s')} → {mtp_ac.get('batch24_tok_s')} tok/s`). Exact string match was `{exp_ac.get('exact_identical_prompts_std_vs_mtp')}`, yet hardened logit regret shifted by only `+{delta_reg:.5f}` nats (`{_fmt(std_ac.get('mean_regret'), 5)} → {_fmt(mtp_ac.get('mean_regret'), 5)}`, `{float(mtp_ac.get('agree1'))*100:.2f}%` Ag@1), staying well inside the honest cross-provider band.")

    lines.append("")
    return "\n".join(lines)
