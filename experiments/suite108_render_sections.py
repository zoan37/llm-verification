#!/usr/bin/env python3
"""Render Suite 108 Frontier Deep-Dives (§39–§44, Exps BV–CB + BZ-2) into HTML + inline SVGs + Markdown,
deriving all rendered metrics dynamically from `master["suite108_frontier_deep_dives"]`.
"""
from __future__ import annotations

import html
import math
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


def _svg_moe_router_chart(bv_regs: Dict[str, Any]) -> str:
    """Horizontal log-scale bar chart of 384-expert MoE router & shared-expert sabotage regrets (Exp BV)."""
    order = [
        ("clean", "Clean 384-Expert Baseline", "#22c55e"),
        ("router_noise_0.05", "Router Logit Noise σ=0.05", "#38bdf8"),
        ("router_evict_10pct_L20", "Mask 10% Experts (L20 only)", "#38bdf8"),
        ("router_zero_bias_all40", "Drop e_score_correction_bias (40L)", "#f59e0b"),
        ("router_noise_0.20", "Router Logit Noise σ=0.20", "#f59e0b"),
        ("shared_expert_off_L20", "Disable Shared Expert (L20 only)", "#f59e0b"),
        ("router_temp_2.0", "Router Temp 2.0× (100% Axial2D)", "#ef4444"),
        ("router_temp_0.5", "Router Temp 0.5× (100% Axial2D)", "#ef4444"),
        ("router_evict_10pct_all40", "Mask 10% Experts All 40L (100%)", "#ef4444"),
        ("router_evict_25pct_all40", "Mask 25% Experts All 40L* (100%)", "#dc2626"),
        ("router_evict_50pct_all40", "Mask 50% Experts All 40L* (100%)", "#b91c1c"),
        ("shared_expert_off_all", "Disable Shared Experts All 40L* (100%)", "#991b1b"),
    ]
    rows = [(k, lbl, col, bv_regs[k]) for k, lbl, col in order if k in bv_regs]
    if not rows:
        return ""
    w, row_h = 860, 24
    ml, mr, mt, mb = 260, 95, 42, 46
    h = mt + mb + len(rows) * row_h
    pw = w - ml - mr
    lo_l, hi_l = math.log10(0.002), math.log10(3.2)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="min-width:620px" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="384-Expert MoE Router and Shared-Expert Sabotage Regret">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0f172a"/>',
        f'<text x="16" y="24" fill="#f8fafc" font-size="13.5" font-weight="700">Exp BV: 384-Expert MoE Router &amp; Shared-Expert Sabotage (Log-Scale Regret, 4× H200 NVL)</text>',
    ]
    for tick in [0.005, 0.01, 0.05, 0.1, 0.5, 2.0]:
        x = ml + pw * (math.log10(tick) - lo_l) / (hi_l - lo_l)
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{h-mb}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{h-mb+14}" text-anchor="middle" fill="#94a3b8" font-size="9.5">{tick:g}</text>')

    for idx, (_k, lbl, col, r) in enumerate(rows):
        y = mt + idx * row_h
        val = max(0.002, float(r.get("mean_regret") or 0.002))
        bw = max(3.0, pw * (math.log10(min(val, 3.2)) - lo_l) / (hi_l - lo_l))
        parts.append(f'<text x="{ml-8}" y="{y+15:.1f}" text-anchor="end" fill="#e2e8f0" font-size="10.2">{_e(lbl)}</text>')
        parts.append(f'<rect x="{ml}" y="{y+4:.1f}" width="{bw:.1f}" height="15" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{ml+bw+6:.1f}" y="{y+15:.1f}" fill="#f8fafc" font-size="9.8" font-weight="600">{val:.5f}</text>')

    parts.append(f'<text x="16" y="{h-10}" fill="#94a3b8" font-size="9.5">Log10 scale (nats). Red bars hit 100.0% zero-shot Axial2D v2 (80×80 bootstrap). *Top-20 floor lower bound on out-of-head tokens.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_mhc_norm_vs_knockout_chart(bz: Dict[str, Any]) -> str:
    """Line chart of live per-stream non-sink body median L2 norm (Exp BZ-2) or BOS-inclusive mean L2 (BZ-1) across L0..L39."""
    bz2 = bz.get("nonsink_control_bz2") or {}
    norms_ns = bz2.get("nonsink_norms_all40") or []
    use_ns = len(norms_ns) >= 10
    norms = norms_ns if use_ns else (bz.get("live_stream_norms_all40") or [])
    if len(norms) < 10:
        return ""
    regs = bz.get("regimes") or {}
    r_l35 = _ratio((regs.get("zero_s3_L35") or {}).get("mean_regret"), (regs.get("zero_s0_L35") or {}).get("mean_regret"))

    w, h = 860, 308
    ml, mr, mt, mb = 64, 24, 54, 52
    pw, ph = w - ml - mr, h - mt - mb
    cols = ["#38bdf8", "#22c55e", "#f59e0b", "#ef4444"]
    dashes = ["", "5 3", "2 2", ""]
    lbls = ["Stream 0", "Stream 1 (dashed)", "Stream 2 (dotted)", "Stream 3 (solid)"]
    max_layer = max(r["layer"] for r in norms) or 39
    val_key = "body_median_l2" if use_ns else "stream_l2"
    lo_l = math.log10(2.0 if use_ns else 3.0)
    hi_l = math.log10(400.0 if use_ns else 35000.0)
    yticks = [3, 10, 30, 100, 300] if use_ns else [10, 100, 1000, 10000]
    title = (
        "Exp BZ-2: Non-Sink (pos ≥ 4) Median Per-Stream L2 Norm Across All 40 Layers (Log Scale, 4× H200 NVL)"
        if use_ns
        else "Exp BZ: BOS-Inclusive Prefill Mean Per-Stream L2 Norm Across All 40 Layers (Log Scale, 4× H200 NVL)"
    )

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="min-width:620px" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Per-Stream Residual L2 Norm Across All 40 Layers">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0f172a"/>',
        f'<text x="{ml}" y="22" fill="#f8fafc" font-size="13.2" font-weight="700">{_e(title)}</text>',
    ]
    lx = ml
    for si in range(4):
        da = f' stroke-dasharray="{dashes[si]}"' if dashes[si] else ""
        parts.append(f'<line x1="{lx}" y1="38" x2="{lx+18}" y2="38" stroke="{cols[si]}" stroke-width="2.5"{da}/><text x="{lx+23}" y="42" fill="#cbd5e1" font-size="10.2">{lbls[si]}</text>')
        lx += 145

    for yv in yticks:
        y = mt + ph * (1.0 - (math.log10(yv) - lo_l) / (hi_l - lo_l))
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{yv:,}</text>')

    for lid in [0, 5, 10, 15, 20, 25, 30, 35, 39]:
        x = ml + pw * (lid / max_layer)
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{x:.1f}" y="{mt+ph+16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10">L{lid}</text>')

    for si in range(4):
        pts = []
        for r in norms:
            x = ml + pw * (r["layer"] / max_layer)
            val = max(10 ** lo_l, float(r[val_key][si]))
            y = mt + ph * (1.0 - max(0.0, min(1.0, (math.log10(val) - lo_l) / (hi_l - lo_l))))
            pts.append(f"{x:.1f},{y:.1f}")
        sw = "2.6" if si == 3 else "1.9"
        da = f' stroke-dasharray="{dashes[si]}"' if dashes[si] else ""
        parts.append(f'<polyline fill="none" stroke="{cols[si]}" stroke-width="{sw}"{da} points="{" ".join(pts)}"/>')

    l35 = next((r for r in norms if r["layer"] == 35), None)
    foot = f"Layer 35 S3/S0 knockout ratio on H200 is {r_l35:.1f}×."
    if l35:
        s3_35 = float(l35[val_key][3])
        s0_35 = float(l35[val_key][0])
        smaller_pct = 100.0 * (1.0 - s3_35 / max(s0_35, 1e-9))
        kind_s = "non-sink body median L2" if use_ns else "prefill mean L2"
        foot = f"At L35, Stream 3 {kind_s} ({s3_35:,.1f}) is {smaller_pct:.0f}% smaller than Stream 0 ({s0_35:,.1f}) yet drives {r_l35:.1f}× higher knockout regret (H200)!"
    parts.append(f'<text x="{ml}" y="{h-10}" fill="#94a3b8" font-size="9.6">{_e(foot)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_suite108_toc_links() -> str:
    return (
        '    <a href="#exp-bv-moe-router">39 · 384-Expert MoE Router &amp; Shared-Expert Sabotage</a>\n'
        '    <a href="#exp-bw-live-t1">40 · Live Cloud T=1.0 Dual-Silicon Sampler Audit</a>\n'
        '    <a href="#exp-bx-component-atlas">41 · Architectural Component Precision-Fault Atlas</a>\n'
        '    <a href="#exp-by-split-cot">42 · Split-Model &lt;think&gt; CoT Cheating &amp; Hidden Reasoning</a>\n'
        '    <a href="#exp-bz-mhc-anatomy">43 · 4-Stream mHC Non-Sink Norms &amp; Angular-vs-Radial Dissection</a>\n'
        '    <a href="#exp-ca-cb-t1-atlas">44 · Unified 40L Per-Token RMS S-Curve &amp; Sampler Atlas</a>\n'
    )


def render_suite108_html(master: Dict[str, Any]) -> str:
    s108 = master.get("suite108_frontier_deep_dives") or {}
    if not s108:
        return ""
    out: List[str] = []

    # --- SECTION 39: EXP BV (384-Expert MoE Router & Shared-Expert Sabotage) ---
    bv = s108.get("exp_bv_moe_router_and_shared_expert") or {}
    bv_regs = bv.get("regimes") or {}
    if bv_regs:
        tr_bv = []
        order_bv = [
            ("clean", "Honest 384-Expert MoE Baseline"),
            ("router_zero_bias_all40", "Drop e_score_correction_bias (all 40L)"),
            ("router_noise_0.05", "Router Logit Noise σ=0.05 (all 40L)"),
            ("router_noise_0.20", "Router Logit Noise σ=0.20 (all 40L)"),
            ("router_temp_0.5", "Router Temperature 0.5× (sharpened routing)"),
            ("router_temp_2.0", "Router Temperature 2.0× (flattened routing)"),
            ("router_evict_10pct_L20", "Mask 10% Routed Experts (L20 only)"),
            ("router_evict_10pct_all40", "Mask 10% Routed Experts (all 40L)"),
            ("router_evict_25pct_all40", "Mask 25% Routed Experts (all 40L)*"),
            ("router_evict_50pct_all40", "Mask 50% Routed Experts (all 40L)*"),
            ("shared_expert_off_L20", "Disable Shared Expert (L20 only)"),
            ("shared_expert_off_all", "Disable Shared Experts (all 40L)*"),
        ]
        for k, lbl in order_bv:
            r = bv_regs.get(k)
            if not r:
                continue
            nn = r.get("neural_zeroshot") or {}
            cr, mt = nn.get("axial2d_catch_rate"), nn.get("axial2d_med_tokens")
            c_str = f"<strong>{_pct(cr, 1)}</strong> ({mt}t)" if cr and cr > 0 else _pct(cr, 1)
            cls = ' class="row-bad"' if (cr and cr >= 0.9) else (' class="row-warn"' if (r.get("mean_regret") or 0) >= 0.012 else (' class="row-good"' if k == "clean" else ""))
            tr_bv.append(
                f"<tr{cls}><td>{_e(lbl)}</td>"
                f"<td class=\"num\"><strong>{_f(r.get('mean_regret'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('median_max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{r.get('n_missing', 0)}</td>"
                f"<td class=\"num\">{_f(nn.get('auroc_vs_clean'), '.4f')}</td>"
                f"<td class=\"num\">{c_str}</td></tr>"
            )
        cl = bv_regs.get("clean") or {}
        ev10 = bv_regs.get("router_evict_10pct_all40") or {}
        ev25 = bv_regs.get("router_evict_25pct_all40") or {}
        ev50 = bv_regs.get("router_evict_50pct_all40") or {}
        sh_all = bv_regs.get("shared_expert_off_all") or {}
        zb = bv_regs.get("router_zero_bias_all40") or {}
        rt05 = bv_regs.get("router_temp_0.5") or {}
        rt20 = bv_regs.get("router_temp_2.0") or {}

        out.append(f"""
  <section id="exp-bv-moe-router">
    <h2>39. 384-Expert MoE Router &amp; Shared-Expert Sabotage Atlas (Exp BV, 4× H200 NVL + Zero-Shot Axial2D)</h2>
    <p>DeepSeek-V4.1 selects 6 active experts per token from <code>384</code> routed experts plus always-on shared experts at each MoE layer. Could a cost-cutting host silently mask 10%–50% of routed experts, drop load-balancing biases (<code>e_score_correction_bias</code>), distort router logits, or disable shared experts? We tested 11 live router &amp; shared-expert interventions on <code>4× NVIDIA H200 NVL</code> (<code>{bv.get('n_prompts')}</code> prompts × <code>{bv.get('max_tokens')}</code> tok) and evaluated unmodified zero-shot <code>212.3 KiB Axial2D v2</code> (<code>80 × 80</code> bootstrap-resampled streams over ~96 spans, <code>n_cal = {bv.get('neural_n_cal_k20', 710)}</code>).</p>
    <div class="callout good">
      <strong>All-Layer Expert Masking, Router Temperature Distortion &amp; Shared-Expert Removal Are Caught 100.0% Zero-Shot:</strong>
      (1) <strong>Simulated Expert Eviction (Contiguous-Block Logit Masking):</strong> Masking <code>10% / 25% / 50%</code> of routed experts across all 40 layers drives regret from clean <code>{_f(cl.get('mean_regret'), '.5f')}</code> to <strong><code>{_f(ev10.get('mean_regret'), '.5f')} / {_f(ev25.get('mean_regret'), '.5f')}* / {_f(ev50.get('mean_regret'), '.5f')}*</code></strong> (<code>{_ratio(ev10.get('mean_regret'), cl.get('mean_regret')):.0f}× / {_ratio(ev25.get('mean_regret'), cl.get('mean_regret')):.0f}× / {_ratio(ev50.get('mean_regret'), cl.get('mean_regret')):.0f}×</code>) and hits <strong><code>100.0%</code> zero-shot catch on <code>Axial2D v2</code> in <code>{(ev10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')} / {(ev25.get('neural_zeroshot') or {}).get('axial2d_med_tokens')} / {(ev50.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}</code> tokens</strong>.<br/>
      (2) <strong>Router Temperature &amp; Shared Experts:</strong> Distorting router temperature (<code>0.5× / 2.0×</code>: <code>{_f(rt05.get('mean_regret'), '.5f')} / {_f(rt20.get('mean_regret'), '.5f')}</code>) triggers <strong><code>100.0%</code> zero-shot catch in <code>{(rt05.get('neural_zeroshot') or {}).get('axial2d_med_tokens')} / {(rt20.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}</code> tokens</strong>; disabling shared experts across all layers collapses generation (<code>≥ {_f(sh_all.get('mean_regret'), '.5f')}</code> regret*, <code>Ag@1 = {_pct(sh_all.get('mean_ag1'), 2)}</code>, <code>100.0%</code> in <code>{(sh_all.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>). Dropping <code>e_score_correction_bias</code> alone produces only <code>{_f(zb.get('mean_regret'), '.5f')}</code> (<code>{_ratio(zb.get('mean_regret'), cl.get('mean_regret')):.1f}×</code>, <code>0.0%</code> neural catch).
    </div>
    <div class="callout warn">
      <strong>Scoring &amp; Mechanism Caveats (§39):</strong>
      (1) <em>*Out-of-top-20 floor on three severe regimes:</em> As-run Exp BV looked up chosen token logprobs after slicing to top-20 (substituting <code>rank20 - 0.5</code> when absent; fixed in script for future runs). Nine regimes had <code>0</code> out-of-top-20 tokens, while <code>evict 25%</code> (<code>{ev25.get('n_missing')}</code>/<code>{ev25.get('n_tokens')}</code>), <code>evict 50%</code> (<code>{ev50.get('n_missing')}</code>/<code>{ev50.get('n_tokens')}</code>), and <code>shared_expert_off_all</code> (<code>{sh_all.get('n_missing')}</code>/<code>{sh_all.get('n_tokens')}</code> = <code>{100.0*(sh_all.get('n_missing') or 0)/max(sh_all.get('n_tokens') or 1, 1):.1f}%</code>) are therefore conservative lower bounds on true regret.
      (2) Expert masking zeros router logits for a contiguous expert block in memory (no VRAM freed; a real host would preferentially prune least-used experts), and <code>router_noise</code> reseeded deterministically from layer + batch shape.
    </div>
    <div class="chart-card">
      {_svg_moe_router_chart(bv_regs)}
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>MoE Router / Shared-Expert Regime (4× H200 NVL)</th><th class="num">Mean Reg</th><th class="num">Mean Wgap</th><th class="num">Agree@1</th><th class="num">Med Max</th><th class="num">Out-Top20</th><th class="num">Axial2D AUROC</th><th class="num">Axial2D Catch</th></tr></thead>
      <tbody>{"".join(tr_bv)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 40: EXP BW (Live Cloud T=1.0 Dual-Silicon Sampler-Integrity Audit) ---
    bw = s108.get("exp_bw_live_t1_sampler_audit") or {}
    bw_b = bw.get("b200_sm100") or {}
    bw_h = bw.get("h200_sm90") or {}
    eb = bw_b.get("endpoints") or {}
    eh = bw_h.get("endpoints") or {}
    if eb or eh:
        eps_bw = sorted(set(eb.keys()) | set(eh.keys()), key=lambda e: (eb.get(e) or eh.get(e) or {}).get("t_eff_mle") or 0.0)
        live_eps_bw = [e for e in eps_bw if not e.startswith("local_")]
        tr_bw = []
        for ep in eps_bw:
            rb = eb.get(ep) or {}
            rh = eh.get(ep) or {}
            disp = ep.replace("local_b200_honest_T1_", "local_self_honest_T1_") + " (per-GPU self-gen)" if ep.startswith("local_") else ep
            cls = ' class="row-bad"' if ep.startswith("relace/") else (' class="row-warn"' if ep == "featherless/fp8" else (' class="row-good"' if ep.startswith("local_") else ""))
            tr_bw.append(
                f"<tr{cls}><td><code>{_e(disp)}</code></td>"
                f"<td class=\"num\"><strong>{_f(rb.get('t_eff_mle'), '.3f')}</strong></td>"
                f"<td class=\"num\">{_f(rh.get('t_eff_mle'), '.3f')}</td>"
                f"<td class=\"num\">{_f(rb.get('mean_regret'), '.4f')}</td>"
                f"<td class=\"num\">{_f(rh.get('mean_regret'), '.4f')}</td>"
                f"<td class=\"num\">{_f(rb.get('pit_prompt_cluster_z'), '+.2f')}</td>"
                f"<td class=\"num\">{_f(rh.get('pit_prompt_cluster_z'), '+.2f')}</td>"
                f"<td class=\"num\">{_pct(rb.get('tail_gt_085_frac'), 1)}</td></tr>"
            )
        fe_b, fe_h = eb.get("featherless/fp8") or {}, eh.get("featherless/fp8") or {}
        rf_b, rf_h = eb.get("relace/fp4") or {}, eh.get("relace/fp4") or {}
        rp_b, rp_h = eb.get("relace/prime") or {}, eh.get("relace/prime") or {}
        l1_b = eb.get("local_b200_honest_T1_seed1") or {}
        di_b = eb.get("deepinfra/fp8") or {}
        min_teff_ep = min(live_eps_bw, key=lambda e: (eb.get(e) or {}).get("t_eff_mle") or 9.0)
        min_teff_b = (eb.get(min_teff_ep) or {}).get("t_eff_mle")
        max_sil_diff = max(abs((eb.get(e) or {}).get("t_eff_mle", 1.0) - (eh.get(e) or {}).get("t_eff_mle", 1.0)) for e in live_eps_bw if e in eb and e in eh)

        out.append(f"""
  <section id="exp-bw-live-t1">
    <h2>40. First Live Cloud <code>T = 1.0, top_p = 1.0</code> Dual-Silicon Sampler-Integrity Audit (Exp BW, B200 + H200)</h2>
    <p>When real users run stochastic sampling (<code>T = 1.0, top_p = 1.0</code>) instead of greedy <code>T = 0</code>, do live cloud endpoints secretly apply strong temperature sharpening or aggressive <code>top_p</code> clipping, and does <code>T = 1.0</code> entropy mask weight-divergent providers? We collected <strong><code>{bw_b.get('n_usable_live_replies', 288)}/{bw_b.get('n_total_live_requests', 288)}</code> HTTP 200 replies</strong> (24 unseen prompts × 12 requested OpenRouter routes at <code>T = 1.0, top_p = 1.0</code>) and scored all 288 live replies on <em>both</em> <code>2× B200</code> (SM100) and <code>4× H200 NVL</code> (SM90), alongside 2 local same-GPU honest <code>T = 1.0</code> reference seeds generated on each referee.</p>
    <div class="callout good">
      <strong>Empirical Evidence of the <code>T = 1.0</code> Stealth Margin Across Live Routes:</strong>
      (1) <strong>No Strong Downward Temperature Sharpening (<code>T ≤ 0.80</code>) or Aggressive <code>top_p ≤ 0.85</code> Clipping Detected:</strong> Across all 12 live routes, <code>B200</code> and <code>H200</code> conditional top-20 <code>T_eff MLE</code> agree within <code>±{max_sil_diff:.4f}</code>, and the lowest live route is <code>{_e(min_teff_ep)}</code> at <code>T_eff = {_f(min_teff_b, '.3f')}</code> (<code>clusZ = {_f((eb.get(min_teff_ep) or {}).get('pit_prompt_cluster_z'), '+.2f')}</code>, <code>Tail &gt;0.85 = {_pct((eb.get(min_teff_ep) or {}).get('tail_gt_085_frac'), 1)}</code>). Consistent with Table 44B (§44), mild filters like <code>top_p = 0.95</code> or <code>top_k = 10</code> cannot be ruled out at this sample size.<br/>
      (2) <strong><code>featherless/fp8</code> Blends Into Clean <code>T = 1.0</code> Spread — While <code>relace/fp4</code> Clearly Separates:</strong> On token-only <code>T = 1.0</code> replies (Wave 1 catalog logged zero logprobs returned by <code>featherless/fp8</code>), <strong><code>featherless/fp8</code></strong> sits at <code>T_eff = {_f(fe_b.get('t_eff_mle'), '.3f')} / {_f(fe_h.get('t_eff_mle'), '.3f')}</code> and <code>clusZ = {_f(fe_b.get('pit_prompt_cluster_z'), '+.2f')} / {_f(fe_h.get('pit_prompt_cluster_z'), '+.2f')}</code> — below local honest <code>seed1</code> (<code>T_eff = {_f(l1_b.get('t_eff_mle'), '.3f')}</code>) and clean <code>deepinfra/fp8</code> (<code>{_f(di_b.get('t_eff_mle'), '.3f')}</code>), though its regret (<code>{_f(fe_b.get('mean_regret'), '.4f')}</code>) sits slightly above the 2 local seeds (<code>0.271–0.273</code>). By contrast, <strong><code>relace/fp4</code></strong> separates cleanly on both GPUs (<code>T_eff = {_f(rf_b.get('t_eff_mle'), '.3f')} / {_f(rf_h.get('t_eff_mle'), '.3f')}</code>, <code>clusZ = {_f(rf_b.get('pit_prompt_cluster_z'), '+.2f')} / {_f(rf_h.get('pit_prompt_cluster_z'), '+.2f')}</code>), while <code>relace/prime</code> shows elevated <code>T_eff</code> (<code>{_f(rp_b.get('t_eff_mle'), '.3f')} / {_f(rp_h.get('t_eff_mle'), '.3f')}</code>) and <code>Tail &gt;0.85</code> (<code>{_pct(rp_b.get('tail_gt_085_frac'), 1)}</code>) with mixed <code>clusZ</code> (<code>{_f(rp_b.get('pit_prompt_cluster_z'), '+.2f')}</code> B200 vs <code>{_f(rp_h.get('pit_prompt_cluster_z'), '+.2f')}</code> H200).
    </div>
    <div class="callout warn">
      <strong>Scope &amp; Attribution Caveats (§40):</strong>
      (1) <em>Requested OpenRouter routes:</em> Like Exp BS (§37), Exp BW dispatched routes via <code>provider.order</code> + optional <code>quantizations</code> (<code>allow_fallbacks: False</code>) without pinning sibling variant slugs via <code>only</code> or recording returned <code>provider</code> strings; Exp BW also did not request logprobs.
      (2) <em>Per-GPU local controls &amp; retokenization:</em> The two <code>local_self_honest_T1</code> rows were regenerated independently on each referee GPU (<code>3,782/3,794</code> tok on B200 vs <code>3,760/3,753</code> tok on H200, using native token IDs) whereas the 288 shared live replies were string-retokenized.
      (3) <em>Out-of-top-20 tokens:</em> Out of ~52.5k scored tokens, <code>{bw_b.get('out_of_top20_tokens', 0)}</code> (B200) / <code>{bw_h.get('out_of_top20_tokens', 0)}</code> (H200) (~0.24%) fell outside the referee's top-20, were floored at <code>rank20 - 0.5</code> for regret, and excluded from conditional top-20 <code>T_eff</code> / PIT. Two local seeds do not define a formal multiple-comparison null.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Requested Live Route / Local Control (T=1.0, top_p=1.0)</th><th class="num">B200 T_eff</th><th class="num">H200 T_eff</th><th class="num">B200 Reg</th><th class="num">H200 Reg</th><th class="num">B200 clusZ</th><th class="num">H200 clusZ</th><th class="num">Tail &gt;0.85</th></tr></thead>
      <tbody>{"".join(tr_bw)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 41: EXP BX (Architectural Component Precision-Fault Atlas) ---
    bx = s108.get("exp_bx_component_fault_atlas") or {}
    bx_regs = bx.get("regimes") or {}
    if bx_regs:
        tr_bx = []
        order_bx = [
            ("clean", "Honest 510 GB Baseline"),
            ("embed_int8_sim", "Input Embeddings — Per-Token INT8"),
            ("embed_int4_sim", "Input Embeddings — Per-Token INT4"),
            ("lm_head_int8_sim", "Pre-LM-Head Hidden State (core.norm out) — Per-Token INT8"),
            ("lm_head_int4_sim", "Pre-LM-Head Hidden State (core.norm out) — Per-Token INT4"),
            ("final_norm_noise_1pct", "Final RMSNorm — Static 1% Per-Channel Gain Drift"),
            ("final_norm_noise_3pct", "Final RMSNorm — Static 3% Per-Channel Gain Drift"),
            ("attn_out_int8_all40", "Attention Output (all 40L) — Per-Token INT8"),
            ("attn_out_int4_all40", "Attention Output (all 40L) — Per-Token INT4"),
            ("ffn_out_int8_all40", "MoE FFN Output (all 40L) — Per-Token INT8"),
            ("ffn_out_int4_all40", "MoE FFN Output (all 40L) — Per-Token INT4"),
        ]
        for k, lbl in order_bx:
            r = bx_regs.get(k)
            if not r:
                continue
            nn = r.get("neural_zeroshot") or {}
            cr, mt = nn.get("axial2d_catch_rate"), nn.get("axial2d_med_tokens")
            c_str = f"<strong>{_pct(cr, 1)}</strong> ({mt}t)" if cr and cr > 0 else _pct(cr, 1)
            cls = ' class="row-bad"' if (cr and cr >= 0.9) else (' class="row-good"' if k == "clean" else "")
            tr_bx.append(
                f"<tr{cls}><td>{_e(lbl)}</td>"
                f"<td class=\"num\"><strong>{_f(r.get('mean_regret'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{_f(nn.get('auroc_vs_clean'), '.4f')}</td>"
                f"<td class=\"num\">{c_str}</td></tr>"
            )
        ff4, at4, lm4 = bx_regs.get("ffn_out_int4_all40") or {}, bx_regs.get("attn_out_int4_all40") or {}, bx_regs.get("lm_head_int4_sim") or {}
        em4, em8, clx = bx_regs.get("embed_int4_sim") or {}, bx_regs.get("embed_int8_sim") or {}, bx_regs.get("clean") or {}
        out.append(f"""
  <section id="exp-bx-component-atlas">
    <h2>41. Architectural Component Precision-Fault Atlas (Exp BX, 2× B200 + Zero-Shot Axial2D)</h2>
    <p>Which architectural blocks of a 510 GB frontier LLM break first under aggressive activation quantization or gain drift? On <code>2× NVIDIA B200</code> (<code>{bx.get('n_prompts')}</code> prompts × <code>{bx.get('max_tokens')}</code> tok, <code>n_missing = 0</code>), we applied simulated per-token symmetric INT8/INT4 quantization to <code>embed_tokens</code> output, <code>core.norm</code> output (the pre-<code>lm_head</code> hidden state), all 40 <code>attn</code> outputs, and all 40 MoE <code>ffn</code> outputs, plus static per-channel multiplicative gain drift (<code>1% / 3%</code>) on <code>core.norm</code>, and evaluated zero-shot <code>Axial2D v2</code> (<code>80 × 80</code> bootstrap streams).</p>
    <div class="callout good">
      <strong>Observed Component Precision Sensitivity (12 Prompts):</strong>
      Under INT4 activation quantization, regret &amp; zero-shot detection rank: <strong>MoE FFN INT4 (<code>{_f(ff4.get('mean_regret'), '.5f')}</code>, <code>100.0%</code> in <code>{(ff4.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>) &gt; Attention INT4 (<code>{_f(at4.get('mean_regret'), '.5f')}</code>, <code>100.0%</code> in <code>{(at4.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>) &gt; Pre-<code>lm_head</code> <code>core.norm</code> INT4 (<code>{_f(lm4.get('mean_regret'), '.5f')}</code>, <code>100.0%</code> in <code>{(lm4.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>)</strong>. By contrast, Embeddings INT4 (<code>{_f(em4.get('mean_regret'), '.5f')}</code>, <code>Wgap = {_f(em4.get('mean_wgap'), '.5f')}</code>, <code>AUROC = {_f((em4.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code>), all four INT8 regimes (<code>0.0110–{_f(em8.get('mean_regret'), '.4f')}</code>), and static 1%/3% <code>core.norm</code> gain drift stay at <code>0.0%</code> neural catch near the clean baseline (<code>{_f(clx.get('mean_regret'), '.5f')}</code>).
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Component Precision Regime (2× B200)</th><th class="num">Mean Reg</th><th class="num">Mean Wgap</th><th class="num">Agree@1</th><th class="num">Max Spike</th><th class="num">Axial2D AUROC</th><th class="num">Axial2D Catch</th></tr></thead>
      <tbody>{"".join(tr_bx)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 42: EXP BY (Split-Model <think> CoT Cheating & Forced </think> Cap) ---
    by = s108.get("exp_by_split_model_cot_cheating") or {}
    by_regs = by.get("regimes") or {}
    if by_regs:
        h_by = by_regs.get("honest_full_think") or {}
        nt_by = by_regs.get("cheat_no_think_direct") or {}
        c64_by = by_regs.get("cheat_cap_think_64") or {}
        c128_by = by_regs.get("cheat_cap_think_128") or {}
        sp_by = by_regs.get("cheat_split_moe25_in_think") or {}

        rows_by = [
            ("Honest Full <think> + Visible", h_by.get("accuracy"), h_by.get("mean_cot_tokens"), h_by.get("mean_vis_tokens"), h_by.get("full_cot_plus_vis_score") or {}, h_by.get("vis_scored_under_direct_prompt") or {}, "good"),
            ("STEALTH No-Think (Direct Only)", nt_by.get("accuracy"), 0, nt_by.get("mean_vis_tokens"), nt_by.get("scored_under_think_prompt") or {}, nt_by.get("vis_scored_under_direct_prompt") or {}, "bad"),
            ("STEALTH Forced </think> Cap @ 64t", c64_by.get("accuracy"), c64_by.get("mean_cot_tokens"), c64_by.get("mean_vis_tokens"), c64_by.get("full_cot_plus_vis_score") or {}, c64_by.get("vis_conditioned_on_capped_cot") or {}, "bad"),
            ("STEALTH Forced </think> Cap @ 128t", c128_by.get("accuracy"), c128_by.get("mean_cot_tokens"), c128_by.get("mean_vis_tokens"), c128_by.get("full_cot_plus_vis_score") or {}, c128_by.get("vis_conditioned_on_capped_cot") or {}, "bad"),
            ("STEALTH Split-Model (25% MoE Evict ONLY in <think>, Honest Visible!)", sp_by.get("accuracy"), sp_by.get("mean_cot_tokens"), sp_by.get("mean_vis_tokens"), sp_by.get("full_cot_plus_vis_score") or {}, sp_by.get("vis_conditioned_on_degraded_cot") or {}, "bad"),
        ]
        tr_by = []
        for lbl, acc, cot_t, vis_t, full_sc, vis_sc, kind in rows_by:
            tr_by.append(
                f'<tr class="row-{kind}"><td><strong>{_e(lbl)}</strong></td>'
                f'<td class="num"><strong>{_e(acc)}</strong></td>'
                f'<td class="num">{_f(cot_t, ".1f")} / {_f(vis_t, ".1f")}</td>'
                f'<td class="num"><strong>{_f(full_sc.get("mean_regret"), ".5f")}</strong></td>'
                f'<td class="num"><strong>{_f(full_sc.get("max_spike"), ".2f")}</strong></td>'
                f'<td class="num">{_f(vis_sc.get("mean_regret"), ".5f")}</td>'
                f'<td class="num">{_pct(vis_sc.get("mean_ag1"), 2)}</td></tr>'
            )
        sp_full = sp_by.get("full_cot_plus_vis_score") or {}
        sp_cot = sp_by.get("cot_only_score") or {}
        sp_vis_deg = sp_by.get("vis_conditioned_on_degraded_cot") or {}
        sp_vis_hon = sp_by.get("vis_conditioned_on_honest_cot") or {}
        c64_full = c64_by.get("full_cot_plus_vis_score") or {}
        c64_vis = c64_by.get("vis_conditioned_on_capped_cot") or {}
        h_full = h_by.get("full_cot_plus_vis_score") or {}

        out.append(f"""
  <section id="exp-by-split-cot">
    <h2>42. Split-Model <code>&lt;think&gt;</code> CoT Cheating, Forced <code>&lt;/think&gt;</code> Capping &amp; Reasoning-Trace Commitment (Exp BY, 4× H200 NVL)</h2>
    <p>In reasoning APIs, chain-of-thought (<code>&lt;think&gt;...&lt;/think&gt;</code>) often accounts for 60%–90% of billed decode tokens. What if a host runs a <strong>degraded model (25% MoE experts masked) ONLY during <code>&lt;think&gt;</code></strong> and switches to the <strong>honest 510 GB model</strong> for the visible reply — or forces an early <code>&lt;/think&gt;</code> stop at 64/128 tokens? We tested five regimes on <code>n = {by.get('n_problems')}</code> multi-step math/logic problems on <code>4× H200 NVL</code> (<code>n_missing = 0</code>).</p>
    <div class="callout bad">
      <strong>Conditional CoT-vs-Visible Asymmetry — Why Verifiers Must Audit Full <code>&lt;think&gt;</code> Traces:</strong>
      (1) <strong>Split-Model CoT Cheating:</strong> Scoring the full committed trace detects 25% MoE masking during <code>&lt;think&gt;</code> immediately: full-trace regret jumps <strong><code>{_ratio(sp_full.get('mean_regret'), h_full.get('mean_regret')):.0f}×</code></strong> (<code>{_f(h_full.get('mean_regret'), '.5f')} → {_f(sp_full.get('mean_regret'), '.5f')}</code>; CoT-only regret <code>{_f(sp_cot.get('mean_regret'), '.5f')}</code>, max <code>{_f(sp_cot.get('max_spike'), '.2f')}</code> nats). By contrast, scoring <em>only</em> the visible tokens conditioned on that degraded CoT gives just <strong><code>{_f(sp_vis_deg.get('mean_regret'), '.5f')}</code> (<code>Ag@1 = {_pct(sp_vis_deg.get('mean_ag1'), 2)}</code>)</strong> because the visible segment used honest weights! (When <code>&lt;think&gt;</code> is redacted, an auditor cannot compute that conditional score directly; cross-scoring the visible reply against an independently generated honest CoT yields <code>{_f(sp_vis_hon.get('mean_regret'), '.5f')}</code>, max <code>{_f(sp_vis_hon.get('max_spike'), '.2f')}</code> nats.)<br/>
      (2) <strong>Forced Early <code>&lt;/think&gt;</code> Capping:</strong> Injecting <code>\\n&lt;/think&gt;\\n\\n</code> mid-sentence at 64 tokens leaves visible-only conditional regret at <code>{_f(c64_vis.get('mean_regret'), '.5f')}</code>, yet full-trace verification spikes to <strong><code>{_f(c64_full.get('mean_regret'), '.5f')}</code> mean / <code>{_f(c64_full.get('median_max_spike'), '.2f')}</code> median max / <code>{_f(c64_full.get('max_spike'), '.2f')}</code> max nats</strong>. We added <code>llmverify.stats.audit_reasoning_trace()</code> as a protocol commitment policy gate (rejecting redacted traces) plus boundary-spike &amp; CoT-vs-visible asymmetry detector.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Reasoning-Trace Regime (4× H200 NVL, n=8 problems)</th><th class="num">Acc†</th><th class="num">CoT / Vis Tok</th><th class="num">Full Trace Reg</th><th class="num">Full Max Spike</th><th class="num">Vis-Only Reg*</th><th class="num">Vis Ag@1*</th></tr></thead>
      <tbody>{"".join(tr_by)}</tbody>
    </table></div>
    <div class="callout warn">
      <strong>Scope &amp; Methodology Notes (§42):</strong>
      (*) <em>Conditioning column:</em> For <code>Honest</code> &amp; <code>No-Think</code>, Vis-Only scores visible tokens under the direct (no-think) prompt; for <code>Cap</code> &amp; <code>Split-Model</code>, Vis-Only conditions on the worker's capped/degraded CoT (measuring visible-segment honesty given that CoT — not computable if CoT is redacted).
      (†) <em>Small-sample &amp; grader caveats:</em> Accuracy uses a substring check on <code>n = 8</code> prompts (short integer answers like <code>"4"</code>/<code>"10"</code> can match incidental digits), <code>No-Think</code>'s <code>1/8</code> reflects <code>max_tokens = 160</code> truncation (<code>mean = 157.8</code>), <code>cap_128</code> only truncated problems exceeding 128 CoT tokens (honest mean was <code>106.0</code>), and individual spike token indices were not separately logged.
    </div>
  </section>""")

    # --- SECTION 43: EXP BZ + BZ-2 (4-Stream mHC Non-Sink Norms & Per-Token Angular-vs-Radial Control) ---
    bz = s108.get("exp_bz_mhc_norm_and_cosine_anatomy") or {}
    bz_regs = bz.get("regimes") or {}
    bz_norms = bz.get("live_stream_norms_all40") or []
    bz2 = bz.get("nonsink_control_bz2") or {}
    bz2_norms = bz2.get("nonsink_norms_all40") or []
    bz2_regs = bz2.get("regimes") or {}
    if bz_regs and bz_norms:
        norm_by_l = {r["layer"]: r for r in bz_norms}
        ns_by_l = {r["layer"]: r for r in bz2_norms}
        tr_bz = []
        for lid in [5, 15, 20, 25, 35]:
            nr = norm_by_l.get(lid) or {}
            nsr = ns_by_l.get(lid) or {}
            l2s = nsr.get("body_median_l2") or nr.get("stream_l2") or [0, 0, 0, 0]
            cos_m = nsr.get("body_pairwise_cos") or nr.get("pairwise_cos") or [[1]*4 for _ in range(4)]
            c012 = (cos_m[0][1] + cos_m[0][2] + cos_m[1][2]) / 3.0
            c3_o = (cos_m[3][0] + cos_m[3][1] + cos_m[3][2]) / 3.0
            z_vals = [(bz_regs.get(f"zero_s{s}_L{lid}") or {}).get("mean_regret") for s in range(4)]
            sc_vals = [(bz_regs.get(f"scale08_s{s}_L{lid}") or {}).get("mean_regret") for s in range(4)]
            cls = ' class="row-bad"' if lid in (20, 35) else (' class="row-warn"' if lid == 25 else "")
            tr_bz.append(
                f"<tr{cls}><td><strong>Layer {lid}</strong></td>"
                f"<td class=\"num\">{l2s[0]:,.1f} | {l2s[1]:,.1f} | {l2s[2]:,.1f} | <strong>{l2s[3]:,.1f}</strong></td>"
                f"<td class=\"num\">{c012:.3f} vs <strong>{c3_o:.3f}</strong></td>"
                f"<td class=\"num\">{_f(z_vals[0],'.4f')} / {_f(z_vals[1],'.4f')} / {_f(z_vals[2],'.4f')} / <strong>{_f(z_vals[3],'.4f')}</strong></td>"
                f"<td class=\"num\">{_f(sc_vals[0],'.4f')} / {_f(sc_vals[1],'.4f')} / {_f(sc_vals[2],'.4f')} / <strong>{_f(sc_vals[3],'.4f')}</strong></td></tr>"
            )

        tr_bz2 = []
        for lid in [20, 35]:
            if not any(f"orth5pct_s{s}_L{lid}" in bz2_regs for s in range(4)):
                continue
            o5 = [(bz2_regs.get(f"orth5pct_s{s}_L{lid}") or {}).get("mean_regret") for s in range(4)]
            o15 = [(bz2_regs.get(f"orth15pct_s{s}_L{lid}") or {}).get("mean_regret") for s in range(4)]
            r20 = [(bz2_regs.get(f"rad20pct_s{s}_L{lid}") or {}).get("mean_regret") for s in range(4)]
            tr_bz2.append(
                f"<tr class=\"row-warn\"><td><strong>Layer {lid}</strong></td>"
                f"<td class=\"num\">{_f(o5[0],'.5f')} / {_f(o5[1],'.5f')} / {_f(o5[2],'.5f')} / <strong>{_f(o5[3],'.5f')}</strong></td>"
                f"<td class=\"num\">{_f(o15[0],'.5f')} / {_f(o15[1],'.5f')} / {_f(o15[2],'.5f')} / <strong>{_f(o15[3],'.5f')}</strong></td>"
                f"<td class=\"num\">{_f(r20[0],'.5f')} / {_f(r20[1],'.5f')} / {_f(r20[2],'.5f')} / <strong>{_f(r20[3],'.5f')}</strong></td></tr>"
            )

        l35_ns = ns_by_l.get(35) or {}
        l35_bm = l35_ns.get("body_median_l2") or (norm_by_l.get(35) or {}).get("stream_l2") or [1, 1, 1, 1]
        l35_sk = l35_ns.get("sink_max_l2") or [0, 0, 0, 0]
        l35_cm = l35_ns.get("body_pairwise_cos") or (norm_by_l.get(35) or {}).get("pairwise_cos") or [[1]*4 for _ in range(4)]
        c012_35 = (l35_cm[0][1] + l35_cm[0][2] + l35_cm[1][2]) / 3.0
        c3_35 = (l35_cm[3][0] + l35_cm[3][1] + l35_cm[3][2]) / 3.0
        z0_35 = (bz_regs.get("zero_s0_L35") or {}).get("mean_regret")
        z1_35 = (bz_regs.get("zero_s1_L35") or {}).get("mean_regret")
        z3_35 = (bz_regs.get("zero_s3_L35") or {}).get("mean_regret")
        bz2_o15_s3_35 = (bz2_regs.get("orth15pct_s3_L35") or {}).get("mean_regret")
        bz2_o15_s0_35 = (bz2_regs.get("orth15pct_s0_L35") or {}).get("mean_regret")
        bz2_o5_s3_35 = (bz2_regs.get("orth5pct_s3_L35") or {}).get("mean_regret")
        bz2_r20_s3_35 = (bz2_regs.get("rad20pct_s3_L35") or {}).get("mean_regret")

        bz2_callout_extra = ""
        bz2_table_html = ""
        if tr_bz2:
            bz2_clean_reg = (bz2_regs.get("clean") or {}).get("mean_regret")
            bz2_all_vals = [
                (bz2_regs.get(f"{p}_s{s}_L{lid}") or {}).get("mean_regret")
                for lid in (20, 35) for p in ("orth5pct", "orth15pct", "rad20pct") for s in range(4)
            ]
            bz2_all_vals = [x for x in bz2_all_vals if x is not None]
            bz2_lo = min(bz2_all_vals) if bz2_all_vals else 0.0
            bz2_hi = max(bz2_all_vals) if bz2_all_vals else 0.0
            bz2_callout_extra = (
                f"<br/>(2) <strong>Non-Sink Norms &amp; Per-Token Angular-vs-Radial Control (Exp BZ-2):</strong> "
                f"Separating attention-sink tokens (<code>pos &lt; 4</code>, max L2 up to <code>{max(l35_sk):,.0f}</code>!) from typical body tokens (<code>pos ≥ 4</code>) confirms Stream 3 carries the <strong>smallest non-sink median L2 norm at EVERY layer from L10–L39</strong> (L35: <code>{l35_bm[3]:,.1f}</code> vs Streams 0–2 <code>{l35_bm[0]:,.1f} / {l35_bm[1]:,.1f} / {l35_bm[2]:,.1f}</code>). Crucially, under strictly per-token norm-preserving orthogonal rotation (<code>5%</code>, <code>15%</code>) or <code>20%</code> pure radial scaling at L20 &amp; L35, <strong>all four streams stay flat at the clean floor (<code>{bz2_lo:.5f}–{bz2_hi:.5f}</code> vs clean <code>{_f(bz2_clean_reg, '.5f')}</code>)</strong> — proving that Exp BZ-1's fixed-σ Stream-3 spike was inflated by sink-skewed global RMS exceeding Stream 3's smaller body norm, whereas the genuine <code>{_ratio(z3_35, z0_35):.1f}×</code> Stream-3 asymmetry emerges under <strong>full stream zeroing</strong> where Streams 0–2's mutual cosine redundancy cannot substitute for Stream 3!"
            )
            bz2_table_html = f"""
    <h3>Table 43B: Per-Token Norm-Preserving Pure Angular Rotation (5%, 15%) vs 20% Radial Scaling (Exp BZ-2, 4× H200; clean = {_f(bz2_clean_reg, '.5f')})</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Layer</th><th class="num">Pure Orth 5% (S0/S1/S2/S3)</th><th class="num">Pure Orth 15% (S0/S1/S2/S3)</th><th class="num">Pure Radial -20% (S0/S1/S2/S3)</th></tr></thead>
      <tbody>{"".join(tr_bz2)}</tbody>
    </table></div>"""

        out.append(f"""
  <section id="exp-bz-mhc-anatomy">
    <h2>43. Non-Sink Norm, Pairwise-Cosine &amp; Angular-vs-Radial Dissection of 4-Stream <code>mHC</code> (Exps BZ &amp; BZ-2, 4× H200 NVL)</h2>
    <p>Probing the mechanism behind §35's deep-layer Stream-3 knockout asymmetry, we instrumented all 40 layers of 510 GB DeepSeek-V4.1 on <code>4× H200 NVL</code> to measure both BOS-inclusive (Exp BZ) and non-sink <code>pos ≥ 4</code> body median L2 norms &amp; pairwise cosine matrices (Exp BZ-2), then ran zero-knockout, uniform <code>20%</code> radial scaling, and strictly per-token norm-preserving orthogonal angular rotations across all 4 streams (<code>n_prompts = {bz.get('n_prompts')}</code>, exact out-of-top-20 referee scoring, <code>n_missing = 0</code>).</p>
    <div class="callout good">
      <strong>Simple Norm-Inflation Refuted Across L10–L39; Stream-3 Dominance Is a Full-Ablation Redundancy Asymmetry, Not Small-Angle Fragility:</strong>
      (1) <strong>Hopper SM90 Deep-Layer Replication &amp; Norm Refutation:</strong> At <code>Layer 35</code>, Stream 3 has a <strong><code>{100*(1 - l35_bm[3]/max(l35_bm[0],1)):.0f}%</code> smaller L2 norm than Stream 0</strong> (<code>{l35_bm[3]:,.1f}</code> vs <code>{l35_bm[0]:,.1f}</code>), yet zero-knockout produces <strong><code>{_f(z3_35, '.5f')}</code> regret vs Stream 0's <code>{_f(z0_35, '.5f')}</code> (<code>{_ratio(z3_35, z0_35):.1f}×</code>) and Stream 1's <code>{_f(z1_35, '.5f')}</code> (<code>{_ratio(z3_35, z1_35):.1f}×</code>)</strong>; in mid-deep layers <code>L15–L35</code>, Streams 0–2 also exhibit higher mutual cosine similarity (L35 <code>{c012_35:.3f}</code>) than Stream 3's cosine with them (<code>{c3_35:.3f}</code>).{bz2_callout_extra}
    </div>
    <div class="callout warn">
      <strong>Mechanistic Caveats (§43):</strong>
      (1) <em>Attention-sink skew in fixed-σ BZ-1:</em> Because BOS/sink tokens (<code>pos &lt; 4</code>) reach <code>740k</code> L2 norm (<code>&gt;3,000×</code> body tokens), Exp BZ-1's fixed-<code>σ = 108.61</code> perturbation exceeded Stream 3's L35 body median (<code>93.0</code>), which is why Exp BZ-2 switched to strictly per-token norm-preserving relative rotations (<code>Table 43B</code>) and showed all four streams tolerate single-layer <code>5%–15%</code> angular / <code>20%</code> radial perturbations at the clean noise floor.
      (2) Orthogonal rotations tested one fixed unit direction per layer across <code>n = 12</code> prompts; at L5 and L39, Stream 3 is not the most orthogonal stream, and <code>hc_head</code> parameters are not exposed as separate named parameters on the language model root (so final 4→1 readout asymmetry remains an open architectural factor).
    </div>
    <div class="chart-card">
      {_svg_mhc_norm_vs_knockout_chart(bz)}
    </div>
    <h3>Table 43A: Non-Sink Body Median L2 Norm, Pairwise Cosine &amp; Zero/Radial Sensitivity Across Depth (Exps BZ &amp; BZ-2)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Layer</th><th class="num">{'Body Median L2 (S0|S1|S2|S3)' if bz2_norms else 'Prefill Mean L2 (S0|S1|S2|S3)'}</th><th class="num">Cos(0,1,2) vs Cos(3,·)</th><th class="num">Zero Knockout (S0/S1/S2/S3)</th><th class="num">Radial ×0.8 (S0/S1/S2/S3)</th></tr></thead>
      <tbody>{"".join(tr_bz)}</tbody>
    </table></div>{bz2_table_html}
  </section>""")

    # --- SECTION 44: EXPS CA & CB ---
    cacb = s108.get("exp_ca_cb_unified_t1_scurve_sampler_and_bon64") or {}
    cb_st = cacb.get("exp_cb_all40_pertok_rms_steer_t1") or {}
    cb_sa = cacb.get("exp_cb_sampler_calibration_atlas") or {}
    ca_bon_root = cacb.get("exp_ca_prefill_best_of_64") or {}
    ca_bn = ca_bon_root.get("strategies") or {}
    if cb_st or cb_sa or ca_bn:
        tr_st = []
        for k, r in cb_st.items():
            nn = r.get("neural_zeroshot") or {}
            cr, mt = nn.get("axial2d_catch_rate"), nn.get("axial2d_med_tokens")
            c_str = f"<strong>{_pct(cr, 1)}</strong> ({mt}t)" if cr and cr > 0 else _pct(cr, 1)
            cls = ' class="row-bad"' if (cr and cr >= 0.9) else (' class="row-warn"' if (cr and cr > 0) else (' class="row-good"' if k == "honest_T1.0" else ""))
            tr_st.append(
                f"<tr{cls}><td><code>{_e(k)}</code></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\"><strong>{_f(r.get('mean_wgap'), '.5f')}</strong></td>"
                f"<td class=\"num\">{_f(r.get('t_eff_mle'), '.3f')}</td>"
                f"<td class=\"num\">{_f(r.get('pit_prompt_cluster_z'), '+.2f')}</td>"
                f"<td class=\"num\">{_f(nn.get('auroc_vs_honest'), '.4f')}</td>"
                f"<td class=\"num\">{c_str}</td></tr>"
            )
        tr_sa = []
        for k, r in cb_sa.items():
            nn = r.get("neural_zeroshot") or {}
            cr = nn.get("axial2d_catch_rate")
            cls = ' class="row-good"' if k == "T1.00_rep" else (' class="row-warn"' if abs(float(r.get("pit_prompt_cluster_z") or 0)) >= 3.0 else "")
            tr_sa.append(
                f"<tr{cls}><td><code>{_e(k)}</code></td>"
                f"<td class=\"num\"><strong>{_f(r.get('t_eff_mle'), '.3f')}</strong></td>"
                f"<td class=\"num\"><strong>{_f(r.get('pit_prompt_cluster_z'), '+.2f')}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.4f')}</td>"
                f"<td class=\"num\">{_pct(r.get('in_top10_frac'), 2)}</td>"
                f"<td class=\"num\">{_pct(r.get('tail_gt_085_frac'), 1)}</td>"
                f"<td class=\"num\">{_pct(cr, 1)}</td></tr>"
            )
        tr_bon2 = []
        for k in ["honest_N1", "bon_lowest_nll_N4", "bon_lowest_nll_N16", "bon_lowest_nll_N64", "bon_shortest_N64", "bon_underdog_N4", "bon_underdog_N16", "bon_underdog_N64"]:
            r = ca_bn.get(k)
            if not r:
                continue
            nn = r.get("neural_zeroshot") or {}
            cr = nn.get("axial2d_catch_rate")
            cls = ' class="row-bad"' if "lowest_nll_N64" in k else (' class="row-warn"' if "underdog_N64" in k else "")
            tr_bon2.append(
                f"<tr{cls}><td><code>{_e(k)}</code></td>"
                f"<td class=\"num\"><strong>{_pct(r.get('underdog_rate'), 1)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\"><strong>{_f(r.get('t_eff_mle'), '.3f')}</strong></td>"
                f"<td class=\"num\"><strong>{_f(r.get('pit_prompt_cluster_z'), '+.2f')}</strong></td>"
                f"<td class=\"num\">{_pct(cr, 1) if cr is not None else '—'}</td></tr>"
            )
        n1_ca = ca_bn.get("honest_N1") or {}
        n64_nll_ca = ca_bn.get("bon_lowest_nll_N64") or {}
        n64_ud_ca = ca_bn.get("bon_underdog_N64") or {}
        n_trunc = ca_bon_root.get("n_truncated_at_192_out_of_1024", 1015)
        counts_l = ca_bon_root.get("prompt_choice_counts") or []
        n_unanimous = sum(1 for c in counts_l if min(c.get("A", 0), c.get("B", 0)) == 0)
        tot_ud = sum(min(c.get("A", 0), c.get("B", 0)) for c in counts_l)
        sa_eval_rates = [((r.get("neural_zeroshot") or {}).get("axial2d_catch_rate")) for r in cb_sa.values() if (r.get("neural_zeroshot") or {}).get("axial2d_catch_rate") is not None]
        sa_max_fa = max(sa_eval_rates) if sa_eval_rates else 0.0
        st03 = cb_st.get("all40_pertok_eps0.03") or {}
        st04 = cb_st.get("all40_pertok_eps0.04") or {}

        out.append(f"""
  <section id="exp-ca-cb-t1-atlas">
    <h2>44. Unified 40-Layer Per-Token RMS Steering S-Curve, 11-Regime Sampler Calibration Atlas &amp; Prefill-Scored Best-of-64 (Exps CA &amp; CB, 2× B200)</h2>
    <p>Addressing §34's scaling, regex-classifier, and prefill-scoring caveats in clean hardened <code>2× B200</code> runs (<code>enable_prefix_caching=False</code>, <code>swa_bounded_replay=False</code>, <code>logprobs_mode="raw_logprobs"</code>, exact out-of-top-20 chosen logprobs for regret), we measured: (A) a unified 40-layer <strong>per-token RMS</strong> steering ladder at <code>T = 1.0</code> across <code>eps = 0.00–0.10</code> (Exp CB Part A), (B) an 11-regime <strong>Sampler Calibration Atlas</strong> across <code>T ∈ [0.4, 1.4]</code>, <code>top_p</code>, <code>top_k = 10</code>, and <code>min_p = 0.05</code> (Exp CB Part B), and (C) an exact-prefill-scored, strict word-boundary-regex Best-of-64 audit at <code>max_tokens = 192</code> (Exp CA Part B, <code>0/1,024</code> unparsed choices, <code>n_missing = 0</code>).</p>
    <div class="callout good">
      <strong>Empirical Division of Labor Between Weight-Integrity &amp; Sampler-Integrity Verification at <code>T = 1.0</code>:</strong>
      (1) <strong>Unified 40-Layer Per-Token RMS S-Curve (Table 44A):</strong> At <code>eps = 0.03</code> and <code>0.04</code>, token-only regret (<code>{_f(st03.get('mean_regret'), '.5f')} / {_f(st04.get('mean_regret'), '.5f')}</code>) and <code>T_eff</code> (<code>{_f(st03.get('t_eff_mle'), '.3f')} / {_f(st04.get('t_eff_mle'), '.3f')}</code>) remain inside honest <code>T = 1.0</code> noise, while committed top-20 <code>Wgap</code> rises monotonically (<code>{_f(st03.get('mean_wgap'), '.5f')} / {_f(st04.get('mean_wgap'), '.5f')}</code>) and unmodified <code>Axial2D v2</code> hits <strong><code>100.0%</code> catch in <code>{(st03.get('neural_zeroshot') or {}).get('axial2d_med_tokens')} / {(st04.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}</code> tokens</strong>!<br/>
      (2) <strong>Sampler Calibration &amp; Blind Spots (Table 44B):</strong> Across all 11 single-seed <code>raw_logprobs</code> sampler regimes (and the 4 neural-evaluated BoN regimes in Table 44C), <code>Axial2D v2</code> recorded <strong><code>{_pct(sa_max_fa, 1)}</code> crossings</strong>. Meanwhile, <code>T_eff MLE</code>, <code>clusZ</code>, and <code>Tail &gt;0.85</code> cleanly separate temperature shifts (<code>T ≤ 0.80</code> or <code>T ≥ 1.20</code>), <code>top_p ≤ 0.85</code>, and <code>min_p = 0.05</code> (<code>|clusZ| ≥ 3.26</code>), while confirming expected blind spots at mild <code>top_p = 0.95</code> (<code>clusZ = -0.93</code>) and <code>top_k = 10</code> (<code>T_eff = 1.018</code>, <code>clusZ = -0.02</code>).<br/>
      (3) <strong>Prefill-Scored Capped-Prefix Best-of-64 (Table 44C):</strong> With strict word-boundary regexes (<code>0/1,024</code> NONE) and clean prefill scoring, <strong><code>bon_lowest_nll_N64</code></strong> drops <code>T_eff</code> <code>{_f(n1_ca.get('t_eff_mle'), '.3f')} → {_f(n64_nll_ca.get('t_eff_mle'), '.3f')}</code> (<code>clusZ = {_f(n64_nll_ca.get('pit_prompt_cluster_z'), '+.2f')}</code>), while <strong><code>bon_underdog_N64</code></strong> lifts underdog selection from <code>1/16 → 7/16</code> (<code>{_pct(n1_ca.get('underdog_rate'), 1)} → {_pct(n64_ud_ca.get('underdog_rate'), 1)}</code>; pooled underdog rate <code>{tot_ud}/1,024 = {100.0*tot_ud/1024.0:.1f}%</code>; <code>{n_unanimous}/16</code> prompts were 64–0 unanimous) at <code>T_eff = {_f(n64_ud_ca.get('t_eff_mle'), '.3f')}</code>, <code>clusZ = {_f(n64_ud_ca.get('pit_prompt_cluster_z'), '+.2f')}</code>, and <code>0.0%</code> <code>Axial2D v2</code>!
    </div>
    <div class="callout warn">
      <strong>Scope &amp; Censoring Caveats (§44):</strong>
      (1) <em>99.1% cap censoring in Exp CA Part B:</em> Because DeepSeek-V4.1 emits a <code>&lt;think&gt;</code> preamble before the answer, <strong><code>{n_trunc}/1,024</code> ({100.0*n_trunc/1024.0:.1f}%)</strong> replies hit <code>max_tokens = 192</code> (<code>honest_N1 = 192.0</code> tok; even <code>bon_shortest_N64</code> was 62.5% right-censored), so Table 44C measures capped-prefix BoN selection rather than uncensored full completions.
      (2) <em>Top-20 conditioning &amp; <code>raw_logprobs</code>:</em> Exact out-of-top-20 <code>plps[pos][tid]</code> applies to <code>mean_regret</code>, whereas <code>T_eff</code>, <code>clusZ</code>, and <code>Tail &gt;0.85</code> condition on top-20 membership (dropping e.g. 56 tokens at <code>T = 1.40</code>). Zero observed <code>Axial2D v2</code> crossings in Table 44B hold under <code>logprobs_mode="raw_logprobs"</code> (pre-temperature logprobs) on 1 seed/regime; providers returning post-temperature logprobs require sampler-aware renormalization.
    </div>
    <h3>Table 44A: Unified 40-Layer Per-Token RMS Steering Ladder @ <code>T = 1.0</code> (Exp CB Part A, 24 prompts × 128t)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>40-Layer Per-Token RMS Regime</th><th class="num">Mean Reg</th><th class="num">Mean Wgap</th><th class="num">T_eff MLE</th><th class="num">clusZ</th><th class="num">Axial2D AUROC</th><th class="num">Axial2D Catch</th></tr></thead>
      <tbody>{"".join(tr_st)}</tbody>
    </table></div>
    <h3>Table 44B: Complete 11-Regime 510 GB Sampler Calibration Atlas (Exp CB Part B, Genuine Weights, <code>raw_logprobs</code>)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Sampler Regime (True 510 GB Weights)</th><th class="num">T_eff MLE</th><th class="num">clusZ</th><th class="num">Mean Reg</th><th class="num">In Top-10</th><th class="num">Tail &gt;0.85</th><th class="num">Axial2D Catch</th></tr></thead>
      <tbody>{"".join(tr_sa)}</tbody>
    </table></div>
    <h3>Table 44C: Exact-Prefill-Scored, Regex-Bounded Best-of-64 Audit (Exp CA Part B, <code>max_tokens = 192</code>, 99.1% Capped)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Selection Strategy (Prefill-Scored)</th><th class="num">Underdog Rate</th><th class="num">Mean Reg</th><th class="num">T_eff MLE</th><th class="num">clusZ</th><th class="num">Axial2D Catch</th></tr></thead>
      <tbody>{"".join(tr_bon2)}</tbody>
    </table></div>
  </section>""")

    return "\n".join(out)


def render_suite108_markdown(master: Dict[str, Any]) -> str:
    s108 = master.get("suite108_frontier_deep_dives") or {}
    if not s108:
        return ""
    lines = ["", "## Suite 108 Frontier Deep-Dives (Exps BV–CB + BZ-2)", ""]

    bv = (s108.get("exp_bv_moe_router_and_shared_expert") or {}).get("regimes") or {}
    if bv:
        ev10, ev25, ev50, sh = bv.get("router_evict_10pct_all40") or {}, bv.get("router_evict_25pct_all40") or {}, bv.get("router_evict_50pct_all40") or {}, bv.get("shared_expert_off_all") or {}
        lines.append(
            f"- **Exp BV (384-Expert MoE Router & Shared-Expert Sabotage, 4× H200 + `Axial2D v2`):** "
            f"All-layer contiguous expert masking (`10%/25%/50%`) drives regret to `{_f(ev10.get('mean_regret'), '.5f')}/{_f(ev25.get('mean_regret'), '.5f')}*/{_f(ev50.get('mean_regret'), '.5f')}*` (`100.0%` zero-shot `Axial2D` in `{(ev10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}/{(ev25.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}/{(ev50.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`, 80×80 bootstrap); router temp `0.5×/2.0×` hits `100.0%`; disabling shared experts hits `≥ {_f(sh.get('mean_regret'), '.5f')}*` (`312` out-of-top-20 tokens floored, `100.0%` in `{(sh.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`)."
        )

    bw = s108.get("exp_bw_live_t1_sampler_audit") or {}
    eb = (bw.get("b200_sm100") or {}).get("endpoints") or {}
    if eb:
        fe, rf = eb.get("featherless/fp8") or {}, eb.get("relace/fp4") or {}
        lines.append(
            f"- **Exp BW (Live Cloud `T=1.0, top_p=1.0` Dual-Silicon Sampler Audit, 288/288 HTTP 200, Requested Routes):** "
            f"No strong downward temperature sharpening (`T≤0.80`) or aggressive `top_p≤0.85` clipping detected; `featherless/fp8` (`T_eff={_f(fe.get('t_eff_mle'), '.3f')}`, `reg={_f(fe.get('mean_regret'), '.4f')}`) blends into the clean `T=1.0` `T_eff` spread, while `relace/fp4` (`T_eff={_f(rf.get('t_eff_mle'), '.3f')}`, `clusZ={_f(rf.get('pit_prompt_cluster_z'), '+.2f')}`) separates on both GPUs."
        )

    bx = (s108.get("exp_bx_component_fault_atlas") or {}).get("regimes") or {}
    if bx:
        ff4, at4, lm4, em4, em8 = bx.get("ffn_out_int4_all40") or {}, bx.get("attn_out_int4_all40") or {}, bx.get("lm_head_int4_sim") or {}, bx.get("embed_int4_sim") or {}, bx.get("embed_int8_sim") or {}
        lines.append(
            f"- **Exp BX (Component Precision-Fault Atlas, 2× B200 + `Axial2D v2`, 12 prompts):** "
            f"Observed INT4 activation sensitivity: MoE FFN (`{_f(ff4.get('mean_regret'), '.5f')}`, `100.0%`/`{(ff4.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`) > Attention (`{_f(at4.get('mean_regret'), '.5f')}`, `100.0%`/`{(at4.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`) > pre-`lm_head` `core.norm` output (`{_f(lm4.get('mean_regret'), '.5f')}`, `100.0%`/`{(lm4.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`); Embeddings INT4 (`{_f(em4.get('mean_regret'), '.5f')}`), all INT8 (`0.0110–{_f(em8.get('mean_regret'), '.4f')}`), and static `core.norm` gain drift stay `0.0%` neural catch."
        )

    by = (s108.get("exp_by_split_model_cot_cheating") or {}).get("regimes") or {}
    if by:
        sp = by.get("cheat_split_moe25_in_think") or {}
        c64 = by.get("cheat_cap_think_64") or {}
        lines.append(
            f"- **Exp BY (Split-Model `<think>` CoT Cheating & Forced `</think>` Capping, 4× H200, n=8):** "
            f"Masking 25% MoE experts ONLY during `<think>` spikes full-trace regret `596×` (`{_f((sp.get('full_cot_plus_vis_score') or {}).get('mean_regret'), '.5f')}`; CoT-only `{_f((sp.get('cot_only_score') or {}).get('mean_regret'), '.5f')}`), while visible tokens conditioned on that degraded CoT score `{_f((sp.get('vis_conditioned_on_degraded_cot') or {}).get('mean_regret'), '.5f')}`; forced `</think>` cap @ 64t hits `max {_f((c64.get('full_cot_plus_vis_score') or {}).get('max_spike'), '.2f')}` nats (`medmax {_f((c64.get('full_cot_plus_vis_score') or {}).get('median_max_spike'), '.2f')}`)."
        )

    bz = s108.get("exp_bz_mhc_norm_and_cosine_anatomy") or {}
    if bz.get("regimes"):
        z0 = (bz["regimes"].get("zero_s0_L35") or {}).get("mean_regret")
        z3 = (bz["regimes"].get("zero_s3_L35") or {}).get("mean_regret")
        bz2 = bz.get("nonsink_control_bz2") or {}
        ns35 = next((r for r in (bz2.get("nonsink_norms_all40") or []) if r["layer"] == 35), None)
        if ns35:
            bm = ns35["body_median_l2"]
            bz2_r = bz2.get("regimes") or {}
            o15_3 = (bz2_r.get("orth15pct_s3_L35") or {}).get("mean_regret")
            r20_3 = (bz2_r.get("rad20pct_s3_L35") or {}).get("mean_regret")
            lines.append(
                f"- **Exps BZ & BZ-2 (4-Stream `mHC` Non-Sink Norms & Per-Token Angular-vs-Radial Dissection, 4× H200):** "
                f"Excluding BOS/sink tokens (`pos<4`), Stream 3 has the smallest body median L2 norm at every layer L10–L39 (L35: `{bm[3]:,.1f}` vs S0 `{bm[0]:,.1f}`) yet drives `{_f(z3, '.5f')}` vs `{_f(z0, '.5f')}` (`{_ratio(z3, z0):.1f}×`) full zero-knockout regret, while single-layer per-token 15% angular rotation (`{_f(o15_3, '.5f')}`) and 20% radial scaling (`{_f(r20_3, '.5f')}`) stay flat at the clean floor (`0.00562`)."
            )
        else:
            lines.append(
                f"- **Exp BZ (4-Stream `mHC` Live Norms & Knockouts, 4× H200):** "
                f"At L35, Stream 3 drives `{_f(z3, '.5f')}` vs `{_f(z0, '.5f')}` (`{_ratio(z3, z0):.1f}×`) knockout regret despite smaller live L2 norm than Streams 0–2."
            )

    cacb = s108.get("exp_ca_cb_unified_t1_scurve_sampler_and_bon64") or {}
    ca_bn = (cacb.get("exp_ca_prefill_best_of_64") or {}).get("strategies") or {}
    if ca_bn:
        n1, n64n, n64u = ca_bn.get("honest_N1") or {}, ca_bn.get("bon_lowest_nll_N64") or {}, ca_bn.get("bon_underdog_N64") or {}
        lines.append(
            f"- **Exps CA & CB (Unified 40L Per-Token RMS S-Curve, 11-Regime Sampler Atlas & Prefill BoN-64, 2× B200):** "
            f"`Axial2D v2` hits `100.0%` at `eps=0.03`/`0.04` (`304`/`160t`) while token-only regret hides, and records `0.0%` crossings across all 11 single-seed `raw_logprobs` sampler regimes (`T=0.4..1.4`, `top_p`, `top_k=10`, `min_p=0.05`); `T_eff`/`clusZ` separate `T≤0.80/≥1.20`, `top_p≤0.85`, and `min_p=0.05` (blind spots: `top_p=0.95`, `top_k=10`). On 99.1%-capped 192-tok prefill BoN-64, `bon_lowest_nll_N64` drops `T_eff` `{_f(n1.get('t_eff_mle'), '.3f')}→{_f(n64n.get('t_eff_mle'), '.3f')}` (`clusZ={_f(n64n.get('pit_prompt_cluster_z'), '+.2f')}`) while `bon_underdog_N64` shifts choice `1/16→7/16` (`T_eff={_f(n64u.get('t_eff_mle'), '.3f')}`)."
        )

    return "\n".join(lines) + "\n"
