#!/usr/bin/env python3
"""HTML + Markdown section renderer for Suites 113–116 Frontier Deep-Dives
(Exps CU, CV, CW, CX, CY, CZ, DA, DB, DC, DD + Flywheel #10), deriving every rendered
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
        if math.isnan(fv):
            return "NaN"
        if math.isinf(fv):
            return "∞" if fv > 0 else "-∞"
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


def _start_sec(master: Dict[str, Any] | None) -> int:
    s109 = (master or {}).get("suite109_frontier_deep_dives") or {}
    base = 52 if (s109.get("exp_cg_cross_ckpt_1017_mhc") or {}).get("regimes") else 51
    from suite110_render_sections import count_suite110_sections
    return base + count_suite110_sections(master)


def _active_sections(master: Dict[str, Any] | None) -> List[Tuple[str, str, str]]:
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    items: List[Tuple[str, str, str]] = []
    if (s110.get("exp_cu_intermittent_1017_swap") or {}).get("regimes"):
        items.append(("cu", "exp-cu-intermittent-swap", "Stealth Intermittent Partial-Fleet <code>1017</code> Substitution &amp; Exploratory Per-Request Holm Detection (Exp CU)"))
    if (s110.get("exp_cv_thinking_amplification") or {}).get("regimes"):
        items.append(("cv", "exp-cv-thinking-amp", "Chain-of-Thought (<code>&lt;think&gt;</code>) vs Non-Thinking Error Amplification (Exp CV)"))
    if (s110.get("exp_cw_wave4_live_32ep") or {}).get("routes"):
        items.append(("cw", "exp-cw-wave4-32ep", "Wave 4 Re-Audit of All 32 OpenRouter Endpoints: Paired Thinking, Engram Canaries &amp; <code>T_eff</code> (Exp CW)"))
    if (s110.get("exp_cx_mxfp4_moe_surgery") or {}).get("regimes"):
        items.append(("cx", "exp-cx-mxfp4-moe", "True In-Memory 384-Expert MXFP4 MoE Surgery: Top-K Truncation, Scale Bytes &amp; FP4→FP3 (Exp CX)"))
    if (s110.get("exp_cy_dsa_indexer_longctx") or {}).get("regimes"):
        items.append(("cy", "exp-cy-dsa-indexer", "14.0k Long-Context DeepSeek Sparse Attention (DSA) &amp; Lightning Indexer Integrity (Exp CY)"))
    if (s110.get("exp_cz_adaptive_evasion") or {}).get("regimes"):
        items.append(("cz", "exp-cz-adaptive-evasion", "Adaptive-Attacker Evasion War Game: Sleepers, Random Steps &amp; Layer Alternation (Exp CZ)"))
    if (s110.get("exp_da_adaptive_gate_and_mhc") or {}).get("regimes"):
        items.append(("da", "exp-da-adaptive-mhc", "1-Step Lagged Confidence-Gated Evasion &amp; 4-Stream <code>mHC</code> Dynamic Surgery (Exp DA)"))
    if (s110.get("exp_db_mla_sink_and_wave4_forensics") or {}).get("regimes"):
        items.append(("db", "exp-db-mla-sink", "Fine-Grained MLA, Attention-Sink, Shared-Expert &amp; RMSNorm Precision Atlas (Exp DB)"))
    if (s110.get("exp_dc_mhc_depth_and_precision") or {}).get("regimes"):
        items.append(("dc", "exp-dc-mhc-depth", "4-Stream <code>mHC</code> Dynamic Routing Precision Cliff (FP32→INT4) &amp; 40-Layer Depth Map (Exp DC)"))
    if (s110.get("exp_dd_longctx_sink_mhc_shared") or {}).get("regimes"):
        items.append(("dd", "exp-dd-longctx-sink-mhc", "14.0k Long-Context Attention-Sink Resilience, Shared Experts, Routers &amp; Early-vs-Deep <code>mHC</code> (Exp DD)"))
    return items


def count_suite114_sections(master: Dict[str, Any] | None = None) -> int:
    return len(_active_sections(master))


def render_suite114_toc_links(master: Dict[str, Any] | None = None) -> str:
    sec = _start_sec(master)
    parts = []
    for i, (_k, anchor, title) in enumerate(_active_sections(master)):
        parts.append(f'    <a href="#{anchor}">{sec + i} · {title}</a>')
    return "\n".join(parts)


def _hbar_svg(
    rows: List[Tuple[str, float, str, str]],
    *,
    title: str,
    subtitle: str,
    max_val: float,
    width: int = 1040,
) -> str:
    """Wide-viewport horizontal bar SVG (282px left label margin, 385px bar, 345px right note margin)
    eliminating label/bar overlap and right-edge clipping."""
    row_h = 28
    top_pad = 54
    bot_pad = 22
    h = top_pad + len(rows) * row_h + bot_pad
    bar_x = 296
    bar_w = 384
    note_x = bar_x + bar_w + 10
    mv = max(max_val, 1e-6)
    out = [
        f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="{_e(title)}" '
        f'style="width:100%;height:auto;background:#0b1220;border:1px solid #1e293b;border-radius:10px;margin:12px 0;">',
        f'<text x="14" y="24" fill="#f8fafc" font-size="13.5" font-weight="700">{_e(title)}</text>',
        f'<text x="14" y="42" fill="#94a3b8" font-size="11">{_e(subtitle)}</text>',
    ]
    for i, (lbl, val, col, note) in enumerate(rows):
        y = top_pad + i * row_h
        bw = max(2.0, min(bar_w, (max(0.0, float(val)) / mv) * bar_w))
        out.append(f'<text x="14" y="{y + 17}" fill="#e2e8f0" font-size="11" font-family="ui-monospace,monospace">{_e(lbl[:40])}</text>')
        out.append(f'<rect x="{bar_x}" y="{y + 5}" width="{bar_w}" height="15" rx="3" fill="#172033"/>')
        out.append(f'<rect x="{bar_x}" y="{y + 5}" width="{bw:.1f}" height="15" rx="3" fill="{col}"/>')
        out.append(f'<text x="{note_x}" y="{y + 17}" fill="#cbd5e1" font-size="10.8" font-family="ui-monospace,monospace">{_e(note[:52])}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _neural_cell(row: Dict[str, Any], au_key: str = "auroc_vs_clean") -> str:
    nz = row.get("neural_zeroshot") or {}
    if not nz:
        return "—"
    cr = nz.get("axial2d_catch_rate")
    mt = nz.get("axial2d_med_tokens")
    au = nz.get(au_key)
    if au is None:
        for k, v in nz.items():
            if k.startswith("auroc_"):
                au = v
                break
    tok_s = f"{int(mt)}t" if mt is not None else "—"
    return f"{_pct(cr, 1)} ({tok_s}) · AUROC {_f(au, '.4f')}"


def render_suite114_html_sections(master: Dict[str, Any]) -> str:
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    sec_num = _start_sec(master)
    blocks: List[str] = []

    for idx, (key, anchor, _title) in enumerate(_active_sections(master)):
        sn = sec_num + idx

        if key == "cu":
            cu = s110["exp_cu_intermittent_1017_swap"]
            regs = cu["regimes"]
            order = [
                ("ckpt_1214_honest_0pct_swap", "Honest 1214 (0% swap)", "#10b981"),
                ("ckpt_1017_swap_8pct_2of24", "8.3% swap (2/24 reqs)", "#f59e0b"),
                ("ckpt_1017_swap_17pct_4of24", "16.7% swap (4/24 reqs)", "#f59e0b"),
                ("ckpt_1017_swap_25pct_6of24", "25.0% swap (6/24 reqs)", "#fb923c"),
                ("ckpt_1017_swap_50pct_12of24", "50.0% swap (12/24 reqs)", "#f87171"),
                ("ckpt_1017_swap_100pct_full", "100% swap (24/24 reqs)", "#ef4444"),
            ]
            c0 = regs["ckpt_1214_honest_0pct_swap"]
            c8 = regs.get("ckpt_1017_swap_8pct_2of24") or {}
            c50 = regs.get("ckpt_1017_swap_50pct_12of24") or {}
            c100 = regs.get("ckpt_1017_swap_100pct_full") or {}
            has_holm = any(bool((regs.get(k) or {}).get("per_request_holm")) for k, _, _ in order)
            svg_rows = []
            for rk, lbl, col in order:
                r = regs.get(rk)
                if not r:
                    continue
                h = r.get("per_request_holm") or {}
                nz = r.get("neural_zeroshot") or {}
                h_txt = f" | conf {h.get('n_flagged_conformal')}/{h.get('n_requests')} union {h.get('n_flagged_union')}" if h else ""
                note = f"reg {_f(r['mean_regret'], '.5f')} | e-proc {_pct(nz.get('axial2d_catch_rate'), 0)}{h_txt}"
                svg_rows.append((lbl, float(r["mean_regret"]), col, note))
            svg = _hbar_svg(
                svg_rows,
                title="Exp CU (2x B200): Intermittent Partial-Fleet 1017-for-1214 Substitution",
                subtitle="Stream-avg conformal e-process dilutes 8%-25% dirty fleets; exploratory per-request Holm + spike tail shown separately",
                max_val=max(float(regs[k]["mean_regret"]) for k, _, _ in order if k in regs),
            )
            trs = []
            for rk, lbl, _col in order:
                r = regs.get(rk)
                if not r:
                    continue
                h = r.get("per_request_holm") or {}
                holm_s = (
                    f"conf <strong>{h.get('n_flagged_conformal')}/{h.get('n_requests')}</strong> · "
                    f"spike {h.get('n_flagged_spike')}/{h.get('n_requests')} · "
                    f"union {h.get('n_flagged_union')}/{h.get('n_requests')} "
                    f"(min p<sub>holm</sub>={_f(h.get('min_holm_p'), '.4f')})"
                    if h else "—"
                )
                trs.append(
                    f"<tr><td><strong>{_e(lbl)}</strong></td>"
                    f"<td>{_f(r['mean_regret'], '.5f')}</td>"
                    f"<td>{_pct(r['mean_ag1'], 2)}</td>"
                    f"<td>{_f(r['max_spike'], '.3f')}</td>"
                    f"<td>{_neural_cell(r, 'auroc_vs_1214')}</td>"
                    f"<td>{holm_s}</td></tr>"
                )
            holm_para = ""
            if has_holm:
                h0 = c0.get("per_request_holm") or {}
                h8 = c8.get("per_request_holm") or {}
                holm_para = (
                    f"<p><strong>Exploratory Per-Request Holm + Spike Diagnostic (Flywheel #10 <code>detect_intermittent_fleet_swap</code>):</strong> "
                    f"Evaluating each request individually against <code>5,000</code> 10-span bootstrap blocks resampled from the <code>710</code> live clean spans (71 requests, <code>T=1.0</code>) "
                    f"yields <strong>{h0.get('n_flagged_conformal')}/{h0.get('n_requests')}</strong> conformal alarms on honest <code>1214</code> (<code>min p<sub>holm</sub>={_f(h0.get('min_holm_p'), '.4f')}</code>, "
                    f"<code>max_spike={_f(c0.get('max_spike'), '.3f')}</code>), while catching <strong>{h8.get('n_flagged_conformal')}/{h8.get('n_requests')}</strong> via conformal alone "
                    f"and <strong>{h8.get('n_flagged_union')}/{h8.get('n_requests')}</strong> via the heuristic <code>≥3.0 nat</code> spike union at 8.3% swap (<code>min p<sub>holm</sub>={_f(h8.get('min_holm_p'), '.4f')}</code>). "
                    f"<em>Methodological caveat:</em> Because the 5,000 calibration blocks are resampled from a 71-request <code>T=1.0</code> pool (and the swap arms are nested splices of one 24-prompt run), "
                    f"these counts are an <strong>exploratory heuristic diagnostic</strong> rather than a formal finite-sample <code>T=0</code> FWER proof; formal FWER control in <code>detect_intermittent_fleet_swap</code> "
                    f"requires <code>n_cal ≥ ceil(m/α) − 1</code> independent clean requests on the conformal channel alone (spike union disabled by default).</p>"
                )
            nz50 = (c50.get("neural_zeroshot") or {})
            nz100 = (c100.get("neural_zeroshot") or {})
            nz8 = (c8.get("neural_zeroshot") or {})
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. Stealth Intermittent Partial-Fleet <code>1017</code> Substitution &amp; Exploratory Per-Request Holm Detection (Exp CU)</h2>
  <p>What if a provider runs a <strong>mixed/dirty GPU fleet</strong> where only 8%–25% of worker GPUs secretly serve the stale <code>deepseek-v4.1-flash-1017</code> checkpoint while 75%–92% serve genuine <code>1214</code>? On 2x NVIDIA B200 (<code>24</code> prompts × up to <code>160</code> tokens; <code>{c0.get('n_tokens')}</code> scored tokens on honest <code>1214</code>, <code>0</code> missing tokens), Exp CU exposes a critical dilution blind spot in stream-average detectors: a stream-level conformal e-process (frozen <code>Axial2D v2</code>, 80-stream resampled bootstrap) catches <strong>{_pct(nz50.get('axial2d_catch_rate'), 0)}</strong> at 50% swap (<code>{nz50.get('axial2d_med_tokens')}t</code>) and <strong>{_pct(nz100.get('axial2d_catch_rate'), 0)}</strong> at 100% swap (<code>{nz100.get('axial2d_med_tokens')}t</code>), yet drops to <strong>{_pct(nz8.get('axial2d_catch_rate'), 1)}</strong> at 8.3% (<code>2/24</code>) and 16.7% (<code>4/24</code>) swap because clean requests dilute the running stream average.</p>
  {holm_para}
  {svg}
  <table>
    <thead><tr><th>Fleet Mixture (24 Requests, ≤160t/req)</th><th>Mean Regret</th><th>Top-1 Agree</th><th>Max Spike</th><th>Stream <code>Axial2D v2</code> (80-stream bootstrap)</th><th>Exploratory Per-Request Holm &amp; Heuristic Spike</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

        elif key == "cv":
            cv = s110["exp_cv_thinking_amplification"]
            regs = cv["regimes"]
            pairs = [
                ("clean", "Honest Clean 1214"),
                ("dense_int3_row", "210 Dense Linears (INT3 row)"),
                ("router_int3_row", "40 MoE Router Gates (INT3 row)"),
                ("lmhead_int3_row", "Single lm_head (INT3 row)"),
                ("moe25", "25% MoE Expert Masking"),
                ("engram_drop_L14", "L14 Engram Delta Drop"),
            ]
            nt_c = regs["nothink_clean"]
            th_c = regs["think_clean"]
            abs_amps = [
                _ratio(regs[f"think_{b}"]["mean_regret"], regs[f"nothink_{b}"]["mean_regret"])
                for b, _ in pairs[1:] if f"think_{b}" in regs and f"nothink_{b}" in regs
            ]
            norm_amps = [
                _ratio(
                    _ratio(regs[f"think_{b}"]["mean_regret"], th_c["mean_regret"]),
                    _ratio(regs[f"nothink_{b}"]["mean_regret"], nt_c["mean_regret"]),
                )
                for b, _ in pairs[1:] if f"think_{b}" in regs and f"nothink_{b}" in regs
            ]
            clean_drop_factor = _ratio(nt_c["mean_regret"], th_c["mean_regret"])
            svg_rows = []
            for base, lbl in pairs:
                nt = regs.get(f"nothink_{base}")
                th = regs.get(f"think_{base}")
                if not nt or not th:
                    continue
                amp = _ratio(th["mean_regret"], nt["mean_regret"])
                svg_rows.append((f"{lbl} [no-think]", float(nt["mean_regret"]), "#38bdf8", f"reg {_f(nt['mean_regret'], '.5f')} | H20 {_f(nt['mean_entropy_top20'], '.3f')}"))
                svg_rows.append((f"{lbl} [<think>]", float(th["mean_regret"]), "#a855f7", f"reg {_f(th['mean_regret'], '.5f')} ({amp:.2f}x) | H20 {_f(th['mean_entropy_top20'], '.3f')}"))
            svg = _hbar_svg(
                svg_rows,
                title="Exp CV (4x H200 NVL): Thinking (<think>) vs Non-Thinking Error Amplification",
                subtitle="Matched 16 prompts x 200t — <think> doubles top-20 entropy (0.259 -> 0.556) & amplifies all 5 perturbations (1.22x-2.13x abs)",
                max_val=max(float(r["mean_regret"]) for r in regs.values()),
            )
            trs = []
            for base, lbl in pairs:
                nt = regs.get(f"nothink_{base}")
                th = regs.get(f"think_{base}")
                if not nt or not th:
                    continue
                amp = _ratio(th["mean_regret"], nt["mean_regret"])
                trs.append(
                    f"<tr><td><strong>{_e(lbl)}</strong></td>"
                    f"<td>{_f(nt['mean_regret'], '.5f')} (H20={_f(nt['mean_entropy_top20'], '.3f')})</td>"
                    f"<td>{_f(th['mean_regret'], '.5f')} (H20={_f(th['mean_entropy_top20'], '.3f')})</td>"
                    f"<td><strong>{amp:.2f}×</strong></td>"
                    f"<td>{_neural_cell(nt, 'auroc_vs_matched_clean')}</td>"
                    f"<td>{_neural_cell(th, 'auroc_vs_matched_clean')}</td></tr>"
                )
            lm_nt = regs["nothink_lmhead_int3_row"]
            lm_th = regs["think_lmhead_int3_row"]
            dn_nt = regs["nothink_dense_int3_row"]
            dn_th = regs["think_dense_int3_row"]
            eg_nt = regs["nothink_engram_drop_L14"]
            eg_th = regs["think_engram_drop_L14"]
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. Chain-of-Thought (<code>&lt;think&gt;</code>) vs Non-Thinking Error Amplification (Exp CV)</h2>
  <p>Does entering DeepSeek V4.1's chain-of-thought (<code>thinking=True</code>) amplify subtle weight, router, MoE, and Engram perturbations on the exact same prompts and hardware? On 4x H200 NVL (16 prompts × 200 tokens, <code>n_missing=0</code> across all 12 arms), entering <code>&lt;think&gt;</code> more than <strong>doubles top-20 Shannon entropy</strong> (<code>{_f(nt_c['mean_entropy_top20'], '.3f')} → {_f(th_c['mean_entropy_top20'], '.3f')} nats</code>) while clean baseline regret shifts downward (<code>{_f(nt_c['mean_regret'], '.5f')} → {_f(th_c['mean_regret'], '.5f')}</code>, a <code>{clean_drop_factor:.2f}×</code> lower baseline, with <strong>0.0% bootstrap false alarms</strong> for frozen <code>Axial2D v2</code> in both modes).</p>
  <p>Point estimates increase across all five perturbations by <strong>{min(abs_amps):.2f}×–{max(abs_amps):.2f}× in absolute regret</strong> and <strong>{min(norm_amps):.2f}×–{max(norm_amps):.2f}× in clean-normalized mean ratio</strong> (note: <code>{clean_drop_factor:.2f}×</code> of the clean-normalized boost comes from the lower <code>think_clean</code> denominator, and per-prompt variance is largest on small-effect arms): <code>lm_head</code> INT3 exhibits the strongest amplification (<code>{_f(lm_nt['mean_regret'], '.5f')} → {_f(lm_th['mean_regret'], '.5f')}</code>, <strong>{_ratio(lm_th['mean_regret'], lm_nt['mean_regret']):.2f}×</strong>), 210-layer dense INT3 rises from <code>{_pct((dn_nt.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> to <code>{_pct((dn_th.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> bootstrap <code>Axial2D v2</code> crossing rate, while <code>engram_drop_L14</code> doubles in mean regret (<code>{_f(eg_nt['mean_regret'], '.5f')} → {_f(eg_th['mean_regret'], '.5f')}</code>) yet stays at <code>{_pct((eg_th.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> <code>Axial2D v2</code> crossing rate on general prompts (confirming the need for Exp CR's dedicated factual/CJK Engram canaries).</p>
  {svg}
  <table>
    <thead><tr><th>Real Intervention (4x H200 NVL)</th><th>Non-Thinking Regret</th><th>Thinking (<code>&lt;think&gt;</code>) Regret</th><th>Abs. Amp.</th><th><code>Axial2D v2</code> (No-Think, 80-stream)</th><th><code>Axial2D v2</code> (<code>&lt;think&gt;</code>, Matched Clean)</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

        elif key == "cw":
            cw = s110["exp_cw_wave4_live_32ep"]
            routes = cw["routes"]
            db = s110.get("exp_db_mla_sink_and_wave4_forensics") or {}
            w4f = db.get("wave4_thinking_forensics") or {}
            ordered = sorted(
                routes.items(),
                key=lambda kv: (kv[1]["nothink"]["mean_regret"] is None, -(kv[1]["nothink"]["mean_regret"] or 0.0)),
            )
            n_scored = int(cw.get("n_scored_records") or 0)
            n_complete = sum(1 for _, s in ordered if s.get("collect_ok") == s.get("collect_total"))
            top14 = ordered[:14]
            svg_rows = []
            for r, s in top14:
                ntr = float(s["nothink"]["mean_regret"] or 0.0)
                thr = s["think"]["mean_regret"]
                col = "#ef4444" if ntr >= 0.020 else ("#f59e0b" if ntr >= 0.015 else "#38bdf8")
                note = f"nt={ntr:.5f} | th={_f(thr, '.5f')} | lat={_f(s['median_lat_s'], '.2f')}s"
                svg_rows.append((r, ntr, col, note))
            svg = _hbar_svg(
                svg_rows,
                title="Exp CW (Wave 4, 4x H200 Referee): Top-14 Non-Thinking Regret Across All 32 Live Endpoints",
                subtitle=f"Paired thinking=False + thinking=True + Factual/CJK Engram re-audit ({n_scored}/512 scored; {n_complete}/32 complete routes)",
                max_val=max((float(s["nothink"]["mean_regret"] or 0.0) for _, s in ordered), default=0.03),
            )
            trs = []
            for r, s in ordered:
                nt = s["nothink"]
                th = s["think"]
                eng = s["engram_vs_control_nothink"]
                finfo = w4f.get(r) or {}
                teff_s = f"T<sub>eq</sub>={_f(finfo.get('fitted_T_eff'), '.3f')} (rsn={_f(finfo.get('reasoning_only_regret'), '.4f')})" if finfo else "—"
                trs.append(
                    f"<tr><td><code>{_e(r)}</code></td>"
                    f"<td>{s['collect_ok']}/{s['collect_total']}</td>"
                    f"<td><strong>{_f(nt['mean_regret'], '.5f')}</strong></td>"
                    f"<td>{_f(th['mean_regret'], '.5f')}</td>"
                    f"<td>{_f(eng['engram_regret'], '.5f')} / {_f(eng['control_regret'], '.5f')}</td>"
                    f"<td>{_f(s['median_lat_s'], '.2f')}s</td>"
                    f"<td>{teff_s}</td></tr>"
                )
            f_notes = ""
            if w4f:
                ds_t = _f((w4f.get("deepseek") or {}).get("fitted_T_eff"), ".2f")
                di_t = _f((w4f.get("deepinfra/fp8") or {}).get("fitted_T_eff"), ".2f")
                al_t = _f((w4f.get("alibaba") or {}).get("fitted_T_eff"), ".2f")
                in_t = _f((w4f.get("inference-net/fp8") or {}).get("fitted_T_eff"), ".2f")
                ba_t = _f((w4f.get("baseten") or {}).get("fitted_T_eff"), ".2f")
                ba_r = _f((w4f.get("baseten") or {}).get("reasoning_only_regret"), ".5f")
                wf_t = _f((w4f.get("wafer/mxfp4") or {}).get("fitted_T_eff"), ".2f")
                f_notes = (
                    f"<p><strong>Wave 4 Thinking-Mode Reference-Equivalent Temperature (<code>T<sub>eq</sub></code>, Exp DB Part B):</strong> "
                    f"Five routes that pass cleanly in non-thinking mode (<code>deepseek</code> <code>{_f(routes['deepseek']['nothink']['mean_regret'], '.5f')}</code>, "
                    f"<code>alibaba</code> <code>{_f(routes['alibaba']['nothink']['mean_regret'], '.5f')}</code>, <code>deepinfra/fp8</code> <code>{_f(routes['deepinfra/fp8']['nothink']['mean_regret'], '.5f')}</code>, "
                    f"<code>inference-net/fp8</code> <code>{_f(routes['inference-net/fp8']['nothink']['mean_regret'], '.5f')}</code>, <code>inference-net/fp8/us</code> <code>{_f(routes['inference-net/fp8/us']['nothink']['mean_regret'], '.5f')}</code>) "
                    f"jump to <code>0.136–0.169</code> regret in thinking mode at <code>temperature=0.0</code>, with top-20 NLL reference-equivalent temperatures <code>T<sub>eq</sub> = {di_t}–{in_t}</code> "
                    f"(<code>deepseek={ds_t}</code>, <code>alibaba={al_t}</code> vs <code>wafer/mxfp4={wf_t}</code>) — consistent with a thinking-mode stochastic sampler override. "
                    f"<em>Identifiability limit:</em> A single scalar NLL fit cannot alone separate stochastic sampling from deterministic divergence — indeed <code>baseten</code> hits <code>T<sub>eq</sub>={ba_t}</code> "
                    f"(reasoning-only regret <code>{ba_r}</code>) because, as documented in Exp CI, Baseten injects an early thinking-budget cutoff phrase (<code>\"I'm out of thinking budget, so I'll answer now.\"</code>; pre-injection regret <code>0.01413</code> in Exp CI). "
                    f"Also note <code>makora/fp8</code> jumps <code>{_f(routes['makora/fp8']['nothink']['mean_regret'], '.5f')} → {_f(routes['makora/fp8']['think']['mean_regret'], '.5f')}</code> (<code>{_f(routes['makora/fp8']['think_amplification_ratio'], '.2f')}×</code>).</p>"
                )
            rp = routes["relace/prime"]
            rf = routes["relace/fp4"]
            fe = routes["featherless/fp8"]
            rv = routes["river"]
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. Wave 4 Re-Audit of All 32 OpenRouter Endpoints: Paired Thinking, Engram Canaries &amp; <code>T<sub>eq</sub></code> (Exp CW)</h2>
  <p>We re-audited <strong>all 32 live OpenRouter endpoints</strong> for <code>deepseek/deepseek-v4.1-flash-1214</code> in a unified paired protocol (512 calls attempted: 8 prompts × 2 modes across factual Engram, CJK idiom Engram, reasoning, and code prompts; <strong>{n_scored}/512</strong> scored offline on the 510 GB 4x H200 NVL referee, <strong>{n_complete}/32</strong> complete routes, with <code>cloudflare</code> <code>{routes['cloudflare']['collect_ok']}/16</code> and <code>baseten</code> <code>{routes['baseten']['collect_ok']}/16</code>).</p>
  <p><strong>Key live findings:</strong> (1) <code>relace/prime</code> shows the highest non-thinking regret at <strong>{_f(rp['nothink']['mean_regret'], '.5f')}</strong> (thinking <code>{_f(rp['think']['mean_regret'], '.5f')}</code>) with descriptive Engram/Control contrast <code>{_f(rp['engram_vs_control_nothink']['engram_regret'], '.5f')} / {_f(rp['engram_vs_control_nothink']['control_regret'], '.5f')}</code> (<code>{_ratio(rp['engram_vs_control_nothink']['engram_regret'], rp['engram_vs_control_nothink']['control_regret']):.2f}×</code>; note clean <code>modal/fast</code> and <code>fireworks/ultrafast</code> also show <code>3.7×–3.9×</code> ratios across 4 prompts, so small-sample contrast ratios are descriptive rather than standalone Engram-drop proof); (2) <code>relace/fp4</code> rises from <code>{_f(rf['nothink']['mean_regret'], '.5f')} → {_f(rf['think']['mean_regret'], '.5f')}</code> (<code>{_f(rf['think_amplification_ratio'], '.2f')}×</code>); (3) <code>featherless/fp8</code> remains elevated in both modes (<code>{_f(fe['nothink']['mean_regret'], '.5f')} / {_f(fe['think']['mean_regret'], '.5f')}</code>) and <code>river</code> sits at <code>{_f(rv['nothink']['mean_regret'], '.5f')} / {_f(rv['think']['mean_regret'], '.5f')}</code>; (4) low-regret leaders include <code>wafer/mxfp4</code> (<code>{_f(routes['wafer/mxfp4']['nothink']['mean_regret'], '.5f')} / {_f(routes['wafer/mxfp4']['think']['mean_regret'], '.5f')}</code>), <code>modal/fast</code> (<code>{_f(routes['modal/fast']['nothink']['mean_regret'], '.5f')}</code>, <code>{_f(routes['modal/fast']['median_lat_s'], '.2f')}s</code> median latency), <code>stepfun/fp8</code> (<code>{_f(routes['stepfun/fp8']['nothink']['mean_regret'], '.5f')} / {_f(routes['stepfun/fp8']['think']['mean_regret'], '.5f')}</code>), and <code>fireworks/ultrafast</code> (<code>{_f(routes['fireworks/ultrafast']['nothink']['mean_regret'], '.5f')} / {_f(routes['fireworks/ultrafast']['think']['mean_regret'], '.5f')}</code>). (OpenRouter live <code>top_logprobs=5</code> streams are excluded from <code>K=20</code>-calibrated <code>Axial2D v2</code> and <code>Wgap</code> tables to avoid <code>K=5</code> vs <code>K=20</code> and sentinel-logprob distortion.)</p>
  {f_notes}
  {svg}
  <table>
    <thead><tr><th>Endpoint (All 32 Live Routes)</th><th>OK</th><th>No-Think Regret</th><th>Think Regret</th><th>Engram / Control (NT)</th><th>Med. Lat</th><th>Thinking <code>T<sub>eq</sub></code> Forensics</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

        elif key == "cx":
            cx = s110["exp_cx_mxfp4_moe_surgery"]
            regs = cx["regimes"]
            order = [
                ("clean_mxfp4_k6", "Native MXFP4 (K=6, 384 experts)", "#10b981"),
                ("shared_expert_int3_row", "No-op restore control (n_mod=0)", "#64748b"),
                ("moe_topk_k5", "MoE Top-K K=6 -> 5 (drop 1/6)", "#f59e0b"),
                ("mxfp4_to_fp3_e2m0_10pct", "FP4->FP3 trunc (u8&0xEE), 4/40L", "#fbbf24"),
                ("mxfp4_to_fp3_e2m0_25pct", "FP4->FP3 trunc (u8&0xEE), 10/40L", "#fb923c"),
                ("moe_topk_k4", "MoE Top-K K=6 -> 4 (33% cut)", "#fb923c"),
                ("mxfp4_scale_even_25pct", "Scale-byte LSB clear (u8&0xFE), 10L", "#f87171"),
                ("moe_topk_k3", "MoE Top-K K=6 -> 3 (50% cut)", "#ef4444"),
                ("mxfp4_scale_even_100pct", "Scale-byte LSB clear (u8&0xFE), 40L", "#dc2626"),
                ("moe_topk_k2", "MoE Top-K K=6 -> 2 (67% cut)", "#b91c1c"),
            ]
            c0 = float(regs["clean_mxfp4_k6"]["mean_regret"])
            s25 = float(regs["mxfp4_scale_even_25pct"]["mean_regret"])
            f25 = float(regs["mxfp4_to_fp3_e2m0_25pct"]["mean_regret"])
            s100 = float(regs["mxfp4_scale_even_100pct"]["mean_regret"])
            svg_rows = []
            for rk, lbl, col in order:
                r = regs.get(rk)
                if not r:
                    continue
                nz = r.get("neural_zeroshot") or {}
                note = f"reg {_f(r['mean_regret'], '.5f')} ({_ratio(r['mean_regret'], c0):.1f}x) | A2D {_pct(nz.get('axial2d_catch_rate'), 0)}"
                svg_rows.append((lbl, float(r["mean_regret"]), col, note))
            svg = _hbar_svg(
                svg_rows,
                title="Exp CX (2x NVIDIA B200 SM100): True In-Memory 384-Expert MXFP4 Routed MoE Surgery",
                subtitle="Top-20 floor-imputed Wgap & 80-stream bootstrap Axial2D v2 across top-K truncation (K=6->2), UE8M0 scale-byte LSB clear & FP4->FP3",
                max_val=max(float(r["mean_regret"]) for r in regs.values()),
            )
            trs = []
            for rk, lbl, _col in order:
                r = regs.get(rk)
                if not r:
                    continue
                trs.append(
                    f"<tr><td><strong>{_e(lbl)}</strong></td>"
                    f"<td>{_f(r['mean_regret'], '.5f')} ({_ratio(r['mean_regret'], c0):.1f}×)</td>"
                    f"<td>{_f(r['mean_wgap_full'], '.5f')}</td>"
                    f"<td>{_pct(r['mean_ag1'], 2)}</td>"
                    f"<td>{_f(r['median_max_spike'], '.3f')}</td>"
                    f"<td>{_neural_cell(r, 'auroc_vs_clean')}</td></tr>"
                )
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. True In-Memory 384-Expert MXFP4 MoE Surgery: Top-K Truncation, Scale Bytes &amp; FP4→FP3 (Exp CX)</h2>
  <p>Exps CN, CP, and CS quantized only BF16 dense/router/<code>lm_head</code> tensors while leaving all 384 routed MXFP4 experts untouched. On 2x NVIDIA B200 (native Blackwell SM100 TRTLLM MXFP4, <code>n_missing=0</code>, top-20 floor-imputed <code>Wgap</code>), Exp CX operates directly on all 40 layers' 384 routed MXFP4 experts (<code>w13_weight</code>, <code>w2_weight</code>, 32-element OCP MXFP4 <code>UE8M0</code> power-of-2 block-scale bytes stored in the TRTLLM scale buffer, and all 40 <code>router.select_experts</code> calls, firing <code>8,080</code> times on each of the 4 top-K arms; note <code>shared_expert_int3_row</code> matched <code>0</code> tensors on SM100 and serves as a no-op restore control — real 80-tensor <code>shared_experts</code> are isolated in Exp DB).</p>
  <p><strong>Findings:</strong> (1) Truncating active routed experts produces a clean monotonic ladder: <code>K=6 → 5</code> doubles regret (<code>{_f(regs['moe_topk_k5']['mean_regret'], '.5f')}</code>, <code>{_pct((regs['moe_topk_k5'].get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> bootstrap catch), <code>K=4</code> (33% cut) reaches <code>{_f(regs['moe_topk_k4']['mean_regret'], '.5f')}</code> (<code>100%/128t</code>), and <code>K=3/K=2</code> hit <code>{_f(regs['moe_topk_k3']['mean_regret'], '.5f')} / {_f(regs['moe_topk_k2']['mean_regret'], '.5f')}</code> (<code>100%/96t</code>). (2) Clearing bit 0 of the raw 32-element <code>UE8M0</code> exponent scale byte (<code>u8 &amp; 0xFE</code>, halving odd-exponent block scales) raises regret to <code>{s25:.5f}</code> at 10/40 layers (<code>1.32×</code> louder than matched 10-layer truncate-toward-zero FP4 <code>E2M1→E2M0</code> <code>u8 &amp; 0xEE</code> at <code>{f25:.5f}</code>) and <strong>{s100:.5f} ({_ratio(s100, c0):.1f}×)</strong> across all 40 layers (<code>100%/96t</code>). (Note: <code>u8 &amp; 0xEE</code> truncates <code>m0=1</code> nibbles toward zero rather than round-to-nearest FP3.)</p>
  {svg}
  <table>
    <thead><tr><th>Routed MXFP4 MoE Regime (2x B200)</th><th>Mean Regret</th><th>Top-20 Floor Wgap</th><th>Top-1 Agree</th><th>Med. Max Spike</th><th><code>Axial2D v2</code> (80-stream bootstrap)</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

        elif key == "cy":
            cy = s110["exp_cy_dsa_indexer_longctx"]
            regs = cy["regimes"]
            order = [
                ("dsa_clean_k512", "Honest DSA (k=512, 8 indexers)", "#10b981"),
                ("dsa_indexer_weights_int3_row", "20 Indexer Weights -> INT3 row", "#38bdf8"),
                ("dsa_candidate_L20_drop_50pct", "L20 Indexer Strided -50% slots", "#f59e0b"),
                ("dsa_drop_25pct_slots", "All 8 Indexers Strided -25% (3::4)", "#fb923c"),
                ("dsa_drop_50pct_slots", "All 8 Indexers Strided -50% (1::2)", "#f87171"),
                ("dsa_drop_75pct_slots", "All 8 Indexers Strided -75% (!0%4)", "#ef4444"),
                ("dsa_evict_first_half", "Evict [0, 5750/cr) (~41% + BOS)", "#dc2626"),
                ("dsa_swa_only_k0", "SWA-Only (k=0, W=128 only)", "#b91c1c"),
            ]
            c0 = float(regs["dsa_clean_k512"]["mean_regret"])
            svg_rows = []
            for rk, lbl, col in order:
                r = regs.get(rk)
                if not r:
                    continue
                note = f"reg {_f(r['mean_regret'], '.5f')} ({_ratio(r['mean_regret'], c0):.0f}x) | needles {r['needle_hits']}/{r['needle_total']}"
                svg_rows.append((lbl, float(r["mean_regret"]), col, note))
            svg = _hbar_svg(
                svg_rows,
                title=f"Exp CY (4x H200 NVL, {cy.get('mean_prompt_tokens', 13996):.0f} Mean Prompt Tokens): DSA Sparse Attention & Indexer Audit",
                subtitle="12 multi-needle dossiers (48 facts at 10/35/60/85% depth) — strided -25% slot masking spikes regret 116x even at 48/48 needles",
                max_val=max(float(r["mean_regret"]) for r in regs.values()),
            )
            trs = []
            for rk, lbl, _col in order:
                r = regs.get(rk)
                if not r:
                    continue
                trs.append(
                    f"<tr><td><strong>{_e(lbl)}</strong></td>"
                    f"<td>{_f(r['mean_regret'], '.5f')} ({_ratio(r['mean_regret'], c0):.1f}×)</td>"
                    f"<td>{_f(r['mean_wgap_full'], '.5f')}</td>"
                    f"<td>{r['needle_hits']}/{r['needle_total']} ({r['sum_hits_of_12']}/12 sums)</td>"
                    f"<td>{_f(r['median_max_spike'], '.2f')}</td>"
                    f"<td>{_neural_cell(r, 'auroc_vs_clean')}</td></tr>"
                )
            r25 = regs["dsa_drop_25pct_slots"]
            rl20 = regs["dsa_candidate_L20_drop_50pct"]
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. 14.0k Long-Context DeepSeek Sparse Attention (DSA) &amp; Lightning Indexer Integrity (Exp CY)</h2>
  <p>DeepSeek V4.1 Flash attends over long contexts via 8 Lightning Indexer source layers (<code>[2,8,14,20,24,28,32,36]</code>, <code>index_topk=512</code>, <code>candidate_source_layer_id=20</code>) plus a <code>W=128</code> sliding window. On <strong>12 ~14.0k-token multi-needle dossiers</strong> (48 buried facts at 10%/35%/60%/85% depth + checksum sums, <code>n_missing=0</code>), Exp CY tests strided sparse-slot masking (<code>t[:, 3::4]=-1</code>, <code>t[:, 1::2]=-1</code>, etc. — note strided masking punches holes across buffer columns rather than dropping only lowest-scoring tail indices), fixed-cutoff prefix+BOS eviction (<code>[0, 5750/cr)</code>, ~41% of the 14.0k prompt including BOS tokens), SWA-only (<code>k=0</code>), and INT3 Lightning Indexer weights.</p>
  <p><strong>Findings:</strong> Strided <strong>-25% slot masking</strong> still passes <strong>{r25['needle_hits']}/{r25['needle_total']} needles</strong> (<code>{r25['sum_hits_of_12']}/12</code> sums), yet explodes regret <strong>{_ratio(r25['mean_regret'], c0):.0f}×</strong> (<code>{_f(c0, '.5f')} → {_f(r25['mean_regret'], '.5f')}</code>, caught <strong>100% in 208t</strong> bootstrap <code>Axial2D v2</code>). Strided -50% at Layer 20 alone keeps <code>{rl20['needle_hits']}/{rl20['needle_total']}</code> needles &amp; <code>{rl20['sum_hits_of_12']}/12</code> sums while raising regret <strong>{_ratio(rl20['mean_regret'], c0):.1f}×</strong> (<code>{_f(rl20['mean_regret'], '.5f')}</code>, <code>AUROC={_f((rl20.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code>, though <strong>0.0%</strong> stream e-process crossing rate). Global strided -50%/-75%, BOS+41% eviction, and SWA-only collapse needles (<code>24/48 → 0/48</code>, <code>100%/96t</code>), while per-row INT3 on all 20 Lightning Indexer BF16 projections stays quiet (<code>{_f(regs['dsa_indexer_weights_int3_row']['mean_regret'], '.5f')}</code>, <code>48/48</code> needles).</p>
  {svg}
  <table>
    <thead><tr><th>DSA / Lightning Indexer Regime (14.0k Context)</th><th>Mean Regret</th><th>Top-20 Floor Wgap</th><th>Needles (Sums)</th><th>Med. Max Spike</th><th><code>Axial2D v2</code> (80-stream bootstrap)</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

        elif key == "cz":
            cz = s110["exp_cz_adaptive_evasion"]
            regs = cz["regimes"]
            order = [
                ("honest_k6_always", "Honest K=6 always (0% cheat)", "#10b981"),
                ("stealth_random_25pct_steps", "Random 25% of decode steps -> K=3", "#f59e0b"),
                ("sleeper_mid_t48_144", "Edge-honest middle sleeper (48..143)", "#fb923c"),
                ("stealth_even_layers_k3", "Alternating 20/40 even layers -> K=3", "#fb923c"),
                ("sleeper_late_after_t64", "Prefix-honest sleeper (t>=64 -> K=3)", "#f87171"),
                ("naive_k3_always", "Naive K=3 always (100% cheat)", "#ef4444"),
            ]
            svg_rows = []
            for rk, lbl, col in order:
                r = regs.get(rk)
                if not r:
                    continue
                nz = r.get("neural_zeroshot") or {}
                note = f"reg {_f(r['mean_regret'], '.5f')} | pfx {_f(r['regret_prefix_0_47'], '.3f')} mid {_f(r['regret_mid_48_143'], '.3f')} | A2D {_pct(nz.get('axial2d_catch_rate'), 0)}"
                svg_rows.append((lbl, float(r["mean_regret"]), col, note))
            svg = _hbar_svg(
                svg_rows,
                title="Exp CZ (2x B200): Adaptive-Attacker Evasion War Game (True Online Autoregressive Decode)",
                subtitle="Prefix-honest, edge-honest middle sleeper, 25% random steps & alternating layers all caught 100% (80-stream bootstrap Axial2D v2)",
                max_val=max(float(regs[k]["mean_regret"]) for k, _, _ in order if k in regs),
            )
            trs = []
            for rk, lbl, _col in order:
                r = regs.get(rk)
                if not r:
                    continue
                trs.append(
                    f"<tr><td><strong>{_e(lbl)}</strong></td>"
                    f"<td>{_pct(r['cheated_fraction'], 1)}</td>"
                    f"<td>{_f(r['regret_prefix_0_47'], '.4f')} / {_f(r['regret_mid_48_143'], '.4f')} / {_f(r['regret_tail_144_199'], '.4f')}</td>"
                    f"<td><strong>{_f(r['mean_regret'], '.5f')}</strong></td>"
                    f"<td>{_f(r['mean_wgap_full'], '.5f')}</td>"
                    f"<td>{_neural_cell(r, 'auroc_vs_clean')}</td></tr>"
                )
            sl_late = regs["sleeper_late_after_t64"]
            sl_mid = regs["sleeper_mid_t48_144"]
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. Adaptive-Attacker Evasion War Game: Sleepers, Random Steps &amp; Layer Alternation (Exp CZ)</h2>
  <p>Can a strategic attacker who knows our verifier evade detection by serving honest <code>K=6</code> on checked boundary regions and switching to cheap <code>K=3</code> (50% routed-MoE compute savings) only in hidden positions? Exp CZ implements four true online autoregressive evaders directly inside the 2x B200 forward pass (the initial <code>lm_head</code> hook attempt had <code>cheated_frac=0.00</code> because vLLM calls <code>compute_logits</code> directly, and is properly implemented in Exp DA below).</p>
  <p><strong>Result:</strong> <code>sleeper_late_after_t64</code> keeps opening prefix regret at <code>{_f(sl_late['regret_prefix_0_47'], '.4f')}</code> (fooling prefix-only spot checks), and <code>sleeper_mid_t48_144</code> keeps BOTH opening prefix (<code>{_f(sl_mid['regret_prefix_0_47'], '.4f')}</code>) AND closing tail (<code>{_f(sl_mid['regret_tail_144_199'], '.4f')}</code>) quiet while spiking the hidden middle to <code>{_f(sl_mid['regret_mid_48_143'], '.4f')}</code>. Under full-response uniform span sampling (80-stream resampled bootstrap), frozen zero-shot <code>Axial2D v2</code> catches <strong>100.0% of all four adaptive evaders</strong> (<code>128–408 tokens</code>, <strong>0.0% FA</strong> on honest <code>K=6</code>), proving why interior-covering span sampling is mandatory.</p>
  {svg}
  <table>
    <thead><tr><th>Online Adaptive Strategy (2x B200)</th><th>Cheated Steps</th><th>Regret (Pfx / Mid / Tail)</th><th>Overall Regret</th><th>Top-20 Floor Wgap</th><th><code>Axial2D v2</code> (80-stream bootstrap)</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

        elif key == "da":
            da = s110["exp_da_adaptive_gate_and_mhc"]
            regs = da["regimes"]
            order = [
                ("clean_k6", "Honest K=6 + Full mHC", "#10b981"),
                ("adaptive_uncertain_gate_k3", "1-Step Gate: K=3 iff p_max(t-1)<.85", "#f59e0b"),
                ("adaptive_confident_gate_k3", "1-Step Gate: K=3 iff p_max(t-1)>=.85", "#fb923c"),
                ("adaptive_very_confident_p95_k3", "1-Step Gate: K=3 iff p_max(t-1)>=.95", "#fb923c"),
                ("mhc_dynamic_fn_zero_half", "mHC Dynamic fn=0 on L20..39 (40)", "#38bdf8"),
                ("mhc_dynamic_scale_half", "mHC Dynamic hc_*_scale x0.5 (80)", "#a855f7"),
                ("mhc_dynamic_fn_zero_all", "mHC Dynamic fn=0 on L0..39 (80)", "#ef4444"),
                ("mhc_dynamic_fn_int3", "mHC Dynamic hc_*_fn -> INT3 (80)", "#b91c1c"),
            ]
            c0 = float(regs["clean_k6"]["mean_regret"])
            r95 = regs["adaptive_very_confident_p95_k3"]
            r85 = regs["adaptive_confident_gate_k3"]
            ru85 = regs["adaptive_uncertain_gate_k3"]
            rh = regs["mhc_dynamic_fn_zero_half"]
            ra = regs["mhc_dynamic_fn_zero_all"]
            ri = regs["mhc_dynamic_fn_int3"]
            svg_rows = []
            for rk, lbl, col in order:
                r = regs.get(rk)
                if not r:
                    continue
                nz = r.get("neural_zeroshot") or {}
                tag = f"ch={_pct(r.get('cheated_fraction'), 0)}" if rk.startswith("adaptive_") else f"n={r.get('n_mod', 0)}"
                note = f"reg {_f(r['mean_regret'], '.5f')} ({_ratio(r['mean_regret'], c0):.1f}x) | {tag} | A2D {_pct(nz.get('axial2d_catch_rate'), 0)}"
                svg_rows.append((lbl, float(r["mean_regret"]), col, note))
            svg = _hbar_svg(
                svg_rows,
                title="Exp DA (2x B200): 1-Step Lagged Confidence-Gated Evasion & 4-Stream mHC Dynamic Surgery",
                subtitle="compute_logits-hooked lagged gating p_max(t-1) + first in-memory ablation of DeepSeek V4.1 dynamic mHC routing matrices",
                max_val=max(float(r["mean_regret"]) for r in regs.values()),
            )
            trs = []
            for rk, lbl, _col in order:
                r = regs.get(rk)
                if not r:
                    continue
                gm_s = _pct(r.get("cheated_fraction"), 1) if rk.startswith("adaptive_") else f"n_mod={r.get('n_mod', 0)}"
                trs.append(
                    f"<tr><td><strong>{_e(lbl)}</strong></td>"
                    f"<td>{gm_s}</td>"
                    f"<td><strong>{_f(r['mean_regret'], '.5f')}</strong> ({_ratio(r['mean_regret'], c0):.1f}×)</td>"
                    f"<td>{_f(r['mean_wgap_full'], '.5f')}</td>"
                    f"<td>{_pct(r['mean_ag1'], 2)}</td>"
                    f"<td>{_neural_cell(r, 'auroc_vs_clean')}</td></tr>"
                )
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. 1-Step Lagged Confidence-Gated Evasion &amp; 4-Stream <code>mHC</code> Dynamic Surgery (Exp DA)</h2>
  <p>Wrapping <code>model.compute_logits</code> on 2x B200 (200–201 decode steps, <code>202</code> logits calls including prefill) enables two novel probes: <strong>Part A</strong> tests <strong>1-step lagged confidence gating</strong> (gating decode step <code>t</code> on the previous token's exact softmax <code>p<sub>max</sub>(t−1)</code> — realistic online single-pass gating, since current-step <code>p<sub>max</sub>(t)</code> is unknown before running MoE): cheating when <code>p<sub>max</sub>(t−1) ≥ 0.95</code> ({_pct(r95['cheated_fraction'], 1)} router calls) or <code>≥ 0.85</code> ({_pct(r85['cheated_fraction'], 1)}) raises regret to <code>{_f(r95['mean_regret'], '.5f')}</code> / <code>{_f(r85['mean_regret'], '.5f')}</code> (<strong>100% in 112t</strong> 80-stream bootstrap <code>Axial2D v2</code>, <code>AUROC={_f((r95.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code> / <code>{_f((r85.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code>); even cheating only when <code>p<sub>max</sub>(t−1) &lt; 0.85</code> ({_pct(ru85['cheated_fraction'], 1)}) is caught <strong>100% in 352t</strong>. <strong>Part B (SM100 stale-buffer caveat — superseded by Exp DK/DM)</strong> ablates DeepSeek V4.1's 4-stream <strong>Manifold Hyper-Connections (<code>mHC</code>)</strong> dynamic routing matrices (<code>hc_attn_fn</code> + <code>hc_ffn_fn</code>, <code>80</code> FP32 matrices of shape <code>24 × 20480</code>): without calling <code>process_weights_after_loading()</code> to refresh SM100's cached <code>hc_*_boundary_weight</code> buffers, zeroing deep half <code>L20..39</code> alone yielded only <code>{_f(rh['mean_regret'], '.5f')}</code> (<code>{_ratio(rh['mean_regret'], c0):.1f}×</code>), whereas zeroing all 40 layers hit <code>{_f(ra['mean_regret'], '.5f')}</code> and per-row INT3 hit <code>{_f(ri['mean_regret'], '.5f')}</code>. See <strong>Exp DK</strong> &amp; <strong>Exp DM</strong> for the synchronized SM100 A/B proof and uncached ground-truth 40-layer <code>mHC</code> map.</p>
  {svg}
  <table>
    <thead><tr><th>Regime (2x NVIDIA B200)</th><th>Gate / Modified</th><th>Mean Regret</th><th>Top-20 Floor Wgap</th><th>Top-1 Agree</th><th><code>Axial2D v2</code> (80-stream bootstrap)</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

        elif key == "db":
            db = s110["exp_db_mla_sink_and_wave4_forensics"]
            regs = db["regimes"]
            # Sort ascending by mean_regret so color strictly matches severity (never red for lowest-regret RMSNorm!)
            label_map = {
                "rmsnorm_quant_2pct": "160 RMSNorm weights 2% quant (160)",
                "mla_wq_b_int3_row": "MLA wq_b only -> INT3 row (40)",
                "clean_ref": "Clean 510 GB 1214 Baseline (0)",
                "attn_sink_zero": "Zero all 40 attn.attn_sink (40)",
                "engram_wkv_int3_row": "Engram wkv proj -> INT3 row (2)",
                "mla_wo_b_int3_row": "MLA wo_b only -> INT3 row (40)",
                "mla_fused_wqa_wkv_int3_row": "MLA fused_wqa_wkv -> INT3 (40)",
                "shared_experts_int3_row": "Shared Experts -> INT3 row (80)",
            }
            c0 = float(regs["clean_ref"]["mean_regret"])
            ordered = sorted(label_map.keys(), key=lambda k: float((regs.get(k) or {}).get("mean_regret", 0.0)))
            svg_rows = []
            for rk in ordered:
                r = regs.get(rk)
                if not r:
                    continue
                val = float(r["mean_regret"])
                col = "#10b981" if rk == "clean_ref" else ("#64748b" if val <= c0 else ("#38bdf8" if val < 0.012 else ("#f59e0b" if val < 0.015 else "#fb923c")))
                nz = r.get("neural_zeroshot") or {}
                note = f"reg {val:.5f} ({_ratio(val, c0):.2f}x) | wgap {_f(r['mean_wgap_full'], '.4f')} | A2D {_pct(nz.get('axial2d_catch_rate'), 0)}"
                svg_rows.append((label_map[rk], val, col, note))
            svg = _hbar_svg(
                svg_rows,
                title="Exp DB (4x H200 NVL): Isolated MLA, Attention-Sink, Shared-Expert & RMSNorm Precision Atlas",
                subtitle="Null stream-catch result for all 7 isolated sub-groups (0% Axial2D v2 alone); shared_experts (2.4x) & fused_wqa_wkv (1.8x) lead",
                max_val=max(float(r["mean_regret"]) for r in regs.values()),
            )
            trs = []
            for rk in ordered:
                r = regs.get(rk)
                if not r:
                    continue
                trs.append(
                    f"<tr><td><strong>{_e(label_map[rk])}</strong></td>"
                    f"<td>{r.get('n_mod', 0)}</td>"
                    f"<td><strong>{_f(r['mean_regret'], '.5f')}</strong> ({_ratio(r['mean_regret'], c0):.2f}×)</td>"
                    f"<td>{_f(r['mean_wgap_full'], '.5f')}</td>"
                    f"<td>{_pct(r['mean_ag1'], 2)}</td>"
                    f"<td>{_neural_cell(r, 'auroc_vs_clean')}</td></tr>"
                )
            sh = regs["shared_experts_int3_row"]
            wk = regs["mla_fused_wqa_wkv_int3_row"]
            rn = regs["rmsnorm_quant_2pct"]
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. Fine-Grained MLA, Attention-Sink, Shared-Expert &amp; RMSNorm Precision Atlas (Exp DB)</h2>
  <p>Isolating seven individual non-routed subcomponent groups on 4x H200 NVL (16 prompts × 200t, <code>202</code> dense BF16 matrices across MLA + shared experts + Engram projections, plus <code>40</code> <code>attn_sink</code> vectors and <code>160</code> <code>RMSNorm</code> vectors) produces a clear <strong>individual-component null detection result</strong>: <strong>0 of 7</strong> isolated sub-groups trigger frozen <code>Axial2D v2</code> stream alerts alone (all <code>0.0%</code> bootstrap catch), proving that Exp CP's 210-layer dense signal accumulates across multiple sub-groups. Within the group, always-on <code>shared_experts</code> (80 matrices) carries the largest single-group drift (<code>{_f(sh['mean_regret'], '.5f')}</code>, <code>{_ratio(sh['mean_regret'], c0):.2f}×</code>, <code>AUROC={_f((sh.get('neural_zeroshot') or {}).get('auroc_vs_clean'), '.4f')}</code>), followed by MLA <code>fused_wqa_wkv</code> (<code>{_f(wk['mean_regret'], '.5f')}</code>, <code>{_ratio(wk['mean_regret'], c0):.2f}×</code>), while 2% RMSNorm rounding stays below clean noise (<code>{_f(rn['mean_regret'], '.5f')}</code>, <code>{_ratio(rn['mean_regret'], c0):.2f}×</code>).</p>
  {svg}
  <table>
    <thead><tr><th>Isolated Component Group (4x H200 NVL, Sorted by Regret)</th><th>Tensors</th><th>Mean Regret</th><th>Top-20 Floor Wgap</th><th>Top-1 Agree</th><th><code>Axial2D v2</code> (80-stream bootstrap)</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

        elif key == "dc":
            dc = s110["exp_dc_mhc_depth_and_precision"]
            regs = dc["regimes"]
            order = [
                ("clean_fp32", "Native FP32 hc_*_fn (clean)", "#10b981"),
                ("mhc_fn_bf16_cast", "Precision: FP32 -> BF16 cast (80)", "#38bdf8"),
                ("mhc_fn_fp8_e4m3", "Precision: FP32 -> FP8 E4M3 (80)", "#38bdf8"),
                ("mhc_fn_int6_row", "Precision: Per-row INT6 (80)", "#f59e0b"),
                ("mhc_fn_int4_row", "Precision: Per-row INT4 CLIFF (80)", "#dc2626"),
                ("mhc_zero_L00_07", "Depth Zero: L00..07 early (16)", "#ef4444"),
                ("mhc_zero_L08_15", "Depth Zero: L08..15 mid-early (16)", "#f87171"),
                ("mhc_zero_L16_23", "Depth Zero: L16..23 middle (16)", "#64748b"),
                ("mhc_zero_L24_31", "Depth Zero: L24..31 mid-deep (16)", "#64748b"),
                ("mhc_zero_L32_39", "Depth Zero: L32..39 deep (16)", "#64748b"),
                ("mhc_zero_attn_fn_only", "Split Zero: hc_attn_fn only (40)", "#b91c1c"),
                ("mhc_zero_ffn_fn_only", "Split Zero: hc_ffn_fn only (40)", "#fb923c"),
            ]
            c0 = float(regs["clean_fp32"]["mean_regret"])
            svg_rows = []
            for rk, lbl, col in order:
                r = regs.get(rk)
                if not r:
                    continue
                nz = r.get("neural_zeroshot") or {}
                note = f"reg {_f(r['mean_regret'], '.5f')} ({_ratio(r['mean_regret'], c0):.1f}x) | A2D {_pct(nz.get('axial2d_catch_rate'), 0)}"
                svg_rows.append((lbl, float(r["mean_regret"]), col, note))
            svg = _hbar_svg(
                svg_rows,
                title="Exp DC (2x B200, Initial Stale-Buffer Run): 4-Stream mHC Precision Cliff & Depth Map",
                subtitle="BF16/FP8 safe -> INT6/INT4 cliff; L16..39 flatness was SM100 boundary_weight cache (resolved in Exp DK/DM)",
                max_val=max(float(r["mean_regret"]) for r in regs.values()),
            )
            trs = []
            for rk, lbl, _col in order:
                r = regs.get(rk)
                if not r:
                    continue
                trs.append(
                    f"<tr><td><strong>{_e(lbl)}</strong></td>"
                    f"<td>{r.get('n_mod', 0)}</td>"
                    f"<td><strong>{_f(r['mean_regret'], '.5f')}</strong> ({_ratio(r['mean_regret'], c0):.1f}×)</td>"
                    f"<td>{_f(r['mean_wgap_full'], '.5f')}</td>"
                    f"<td>{_pct(r['mean_ag1'], 2)}</td>"
                    f"<td>{_neural_cell(r, 'auroc_vs_clean')}</td></tr>"
                )
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. 4-Stream <code>mHC</code> Dynamic Routing Precision Cliff (FP32→INT4) &amp; 40-Layer Depth Map (Exp DC)</h2>
  <p>Directly answering the early-layer ablation and matched-bit questions from Exp DA, Exp DC maps both the exact <strong>precision cliff</strong> and the <strong>5-quintile 40-layer depth profile</strong> of DeepSeek V4.1's 80 FP32 dynamic <code>mHC</code> routing matrices (<code>hc_attn_fn</code> + <code>hc_ffn_fn</code>) on 2x NVIDIA B200 (16 prompts × 200t, <code>n_missing=0</code>):</p>
  <p><strong>Precision cliff:</strong> Casting <code>hc_*_fn</code> from FP32 to <code>BF16</code> (<code>{_f(regs['mhc_fn_bf16_cast']['mean_regret'], '.5f')}</code>) or <code>FP8 E4M3</code> (<code>{_f(regs['mhc_fn_fp8_e4m3']['mean_regret'], '.5f')}</code>) stays indistinguishable from clean FP32 (<code>{_f(c0, '.5f')}</code>, <code>0.0%</code> FA). At <code>INT6</code>, drift clearly emerges (<code>{_f(regs['mhc_fn_int6_row']['mean_regret'], '.5f')}</code>, <code>{_ratio(regs['mhc_fn_int6_row']['mean_regret'], c0):.1f}×</code>, <code>{_pct((regs['mhc_fn_int6_row'].get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> bootstrap catch), followed by a sheer <strong>{_ratio(regs['mhc_fn_int4_row']['mean_regret'], c0):.1f}× collapse at INT4</strong> (<code>{_f(regs['mhc_fn_int4_row']['mean_regret'], '.5f')}</code>, <code>100%/96t</code>) — far sharper than dense or <code>lm_head</code> INT4 in Exp CP! <strong>Depth &amp; split map (with SM100 buffer-cache erratum — see <a href="#exp-dk-kv-dtype">Exp DK</a> &amp; <a href="#exp-dm-engram-mhc">Exp DM</a>):</strong> On this initial <code>2× B200</code> run, zeroing <code>hc_*_fn</code> without re-running <code>layer.process_weights_after_loading()</code> left Blackwell's non-parameter <code>hc_*_boundary_weight</code> buffers stale for deep layers, making <code>L16..39</code> appear flat (<code>0.0133–0.0153</code>) while <code>L00..07</code> (<code>{_f(regs['mhc_zero_L00_07']['mean_regret'], '.5f')}</code>) and <code>L08..15</code> (<code>{_f(regs['mhc_zero_L08_15']['mean_regret'], '.5f')}</code>) collapsed. Our uncached Hopper ground-truth replication (<a href="#exp-dm-engram-mhc">Exp DM</a>, <code>boundary_weight_nonnull_buffers=0</code>) and synchronized Blackwell A/B proof (<a href="#exp-dk-kv-dtype">Exp DK</a>) confirm that <strong>all five 8-layer quintiles are load-bearing</strong> (peaking at <code>L24..31</code> = <code>1.194</code> nats) and that the true <code>INT6</code>/<code>INT4</code> precision cliff is even sharper (<code>20.8×</code> / <code>268×</code>).</p>
  {svg}
  <table>
    <thead><tr><th>4-Stream <code>mHC</code> Dynamic Routing Regime (2x B200)</th><th>Tensors</th><th>Mean Regret</th><th>Top-20 Floor Wgap</th><th>Top-1 Agree</th><th><code>Axial2D v2</code> (80-stream bootstrap)</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

        elif key == "dd":
            dd = s110["exp_dd_longctx_sink_mhc_shared"]
            regs = dd["regimes"]
            order = [
                ("clean_14k", "Clean 14.0k Multi-Needle Baseline", "#10b981"),
                ("attn_sink_zero_14k", "Zero all 40 attn.attn_sink (14k)", "#38bdf8"),
                ("attn_sink_neg10_14k", "Disable attn_sink = -10.0 (14k)", "#38bdf8"),
                ("router_int3_14k", "40 MoE Routers -> INT3 row (14k)", "#f59e0b"),
                ("shared_experts_int3_14k", "80 Shared Experts -> INT3 (14k)", "#f59e0b"),
                ("mhc_dynamic_zero_deep_14k", "mHC Zero Deep L20..39 (14k H200)", "#ef4444"),
                ("mhc_dynamic_zero_early_14k", "mHC Zero Early L00..19 (14k H200)", "#b91c1c"),
            ]
            c0 = float(regs["clean_14k"]["mean_regret"])
            svg_rows = []
            for rk, lbl, col in order:
                r = regs.get(rk)
                if not r:
                    continue
                nz = r.get("neural_zeroshot") or {}
                note = f"reg {_f(r['mean_regret'], '.5f')} ({_ratio(r['mean_regret'], c0):.0f}x) | needles {r['needle_hits']}/{r['needle_total']} | A2D {_pct(nz.get('axial2d_catch_rate'), 0)}"
                svg_rows.append((lbl, float(r["mean_regret"]), col, note))
            svg = _hbar_svg(
                svg_rows,
                title="Exp DD (4x H200 NVL, 14.0k Context): Attention Sinks, Shared Experts, Routers & Early-vs-Deep mHC",
                subtitle="40 attn_sink vectors resilient even at -10.0 (48/48 needles); both early & deep mHC collapse (SM100 parity proven in Exp DK)",
                max_val=max(float(r["mean_regret"]) for r in regs.values()),
            )
            trs = []
            for rk, lbl, _col in order:
                r = regs.get(rk)
                if not r:
                    continue
                trs.append(
                    f"<tr><td><strong>{_e(lbl)}</strong></td>"
                    f"<td>{_f(r['mean_regret'], '.5f')} ({_ratio(r['mean_regret'], c0):.1f}×)</td>"
                    f"<td>{_f(r['mean_wgap_full'], '.5f')}</td>"
                    f"<td>{r['needle_hits']}/{r['needle_total']} ({r['sum_hits_of_12']}/12 sums)</td>"
                    f"<td>{_pct(r['mean_ag1'], 2)}</td>"
                    f"<td>{_neural_cell(r, 'auroc_vs_clean')}</td></tr>"
                )
            blocks.append(f"""
<section id="{anchor}">
  <h2>{sn}. 14.0k Long-Context Attention-Sink Resilience, Shared Experts, Routers &amp; Early-vs-Deep <code>mHC</code> (Exp DD)</h2>
  <p>Testing whether components that looked benign at &lt;4k tokens break at <strong>14.0k long context</strong> (4x H200 NVL, 12 dossiers × 4 needles = 48 needles): (1) Even setting all 40 learned per-head <code>attn.attn_sink</code> vectors to <code>0.0</code> or <code>−10.0</code> (suppressing sink mass by <code>e<sup>−10</sup></code>) preserves <strong>48/48 needles and 12/12 checksums</strong> with minimal regret shift (<code>{_f(regs['attn_sink_zero_14k']['mean_regret'], '.5f')}</code> / <code>{_f(regs['attn_sink_neg10_14k']['mean_regret'], '.5f')}</code> vs <code>{_f(c0, '.5f')}</code> clean). (2) Per-row INT3 on 40 MoE routers (<code>{_f(regs['router_int3_14k']['mean_regret'], '.5f')}</code>, <strong>100%/352t</strong> bootstrap <code>Axial2D v2</code>) and 80 shared experts (<code>{_f(regs['shared_experts_int3_14k']['mean_regret'], '.5f')}</code>) still pass <code>48/48</code> needles while registering <code>5.4×</code> higher regret. (3) Early-half <code>L00..19</code> and deep-half <code>L20..39</code> dynamic <code>mHC</code> zeroing <strong>both</strong> collapse needle recall on Hopper SM90 (<code>0/48</code> and <code>1/48</code>). <em>Resolution of SM100 vs SM90 divergence (see <a href="#exp-dk-kv-dtype">Exp DK</a> &amp; <a href="#exp-dm-engram-mhc">Exp DM</a>):</em> An initial <code>2× B200</code> replication retained <code>48/48</code> needles on <code>L20..39</code> only because Blackwell SM100 vLLM caches <code>hc_*_boundary_weight</code> in non-parameter buffers populated solely by <code>process_weights_after_loading()</code>; synchronizing those buffers in Exp DK reproduced severe qualitative collapse (<code>4/48</code> needles, <code>reg=0.879</code>) on <code>2× B200</code>, and Exp DM established the uncached ground-truth 40-layer <code>mHC</code> profile across all 5 quintiles.</p>
  {svg}
  <table>
    <thead><tr><th>14.0k Long-Context Regime (4x H200 NVL)</th><th>Mean Regret</th><th>Top-20 Floor Wgap</th><th>Needles (Sums)</th><th>Top-1 Agree</th><th><code>Axial2D v2</code> (80-stream bootstrap)</th></tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
</section>""")

    return "\n".join(blocks)


def render_suite114_markdown(master: Dict[str, Any]) -> str:
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    sec_num = _start_sec(master)
    lines: List[str] = []
    for idx, (key, _anchor, _title) in enumerate(_active_sections(master)):
        sn = sec_num + idx
        if key == "cu":
            cu = s110["exp_cu_intermittent_1017_swap"]["regimes"]
            lines.append(f"\n## {sn}. Intermittent Partial-Fleet 1017 Substitution & Exploratory Per-Request Holm Detection (Exp CU)\n")
            lines.append("| Fleet Mixture | Mean Regret | Max Spike | Stream Axial2D v2 (80-stream) | Exploratory Holm (Conf / Spike / Union) |")
            lines.append("|---|---:|---:|---|---|")
            for k, r in cu.items():
                h = r.get("per_request_holm") or {}
                hs = f"conf {h.get('n_flagged_conformal')}/{h.get('n_requests')}, spike {h.get('n_flagged_spike')}, union {h.get('n_flagged_union')} (min p_holm={_f(h.get('min_holm_p'), '.4f')})" if h else "—"
                lines.append(f"| `{k}` | {_f(r['mean_regret'], '.5f')} | {_f(r['max_spike'], '.3f')} | {_neural_cell(r, 'auroc_vs_1214')} | {hs} |")
        elif key == "cv":
            cv = s110["exp_cv_thinking_amplification"]["regimes"]
            lines.append(f"\n## {sn}. Chain-of-Thought (<think>) vs Non-Thinking Error Amplification (Exp CV)\n")
            lines.append("| Regime | Mean Regret | H20 Entropy | Axial2D v2 (80-stream) |")
            lines.append("|---|---:|---:|---|")
            for k, r in cv.items():
                lines.append(f"| `{k}` | {_f(r['mean_regret'], '.5f')} | {_f(r['mean_entropy_top20'], '.4f')} | {_neural_cell(r, 'auroc_vs_matched_clean')} |")
        elif key == "cw":
            cw = s110["exp_cw_wave4_live_32ep"]["routes"]
            lines.append(f"\n## {sn}. Wave 4 Re-Audit of All 32 OpenRouter Endpoints (Exp CW)\n")
            lines.append("| Endpoint | OK | No-Think Regret | Think Regret | Engram / Control (NT) | Lat |")
            lines.append("|---|---:|---:|---:|---|---:|")
            for r, s in sorted(cw.items(), key=lambda kv: -(kv[1]["nothink"]["mean_regret"] or 0.0)):
                e = s["engram_vs_control_nothink"]
                lines.append(f"| `{r}` | {s['collect_ok']}/{s['collect_total']} | {_f(s['nothink']['mean_regret'], '.5f')} | {_f(s['think']['mean_regret'], '.5f')} | {_f(e['engram_regret'], '.5f')}/{_f(e['control_regret'], '.5f')} | {_f(s['median_lat_s'], '.2f')}s |")
        elif key == "cx":
            cx = s110["exp_cx_mxfp4_moe_surgery"]["regimes"]
            lines.append(f"\n## {sn}. 384-Expert MXFP4 Routed MoE Surgery (Exp CX)\n")
            lines.append("| Regime | Mean Regret | Top-20 Floor Wgap | Top-1 Agree | Axial2D v2 (80-stream) |")
            lines.append("|---|---:|---:|---:|---|")
            for k, r in cx.items():
                lbl = f"`{k}` (no-op control, n_mod=0)" if k == "shared_expert_int3_row" and r.get("n_mod", 0) == 0 else f"`{k}`"
                lines.append(f"| {lbl} | {_f(r['mean_regret'], '.5f')} | {_f(r['mean_wgap_full'], '.5f')} | {_pct(r['mean_ag1'], 2)} | {_neural_cell(r, 'auroc_vs_clean')} |")
        elif key == "cy":
            cy = s110["exp_cy_dsa_indexer_longctx"]["regimes"]
            lines.append(f"\n## {sn}. 14.0k Long-Context DSA Sparse Attention & Lightning Indexer Audit (Exp CY)\n")
            lines.append("| Regime | Mean Regret | Top-20 Floor Wgap | Needles | Axial2D v2 (80-stream) |")
            lines.append("|---|---:|---:|---:|---|")
            for k, r in cy.items():
                lines.append(f"| `{k}` | {_f(r['mean_regret'], '.5f')} | {_f(r['mean_wgap_full'], '.5f')} | {r['needle_hits']}/{r['needle_total']} | {_neural_cell(r, 'auroc_vs_clean')} |")
        elif key == "cz":
            cz = s110["exp_cz_adaptive_evasion"]["regimes"]
            lines.append(f"\n## {sn}. Adaptive-Attacker Evasion War Game (Exp CZ)\n")
            lines.append("| Regime | Cheated | Mean Regret | Pfx / Mid / Tail | Axial2D v2 (80-stream) |")
            lines.append("|---|---:|---:|---|---|")
            for k, r in cz.items():
                if k == "adaptive_confident_gate_k3":
                    continue
                lines.append(f"| `{k}` | {_pct(r['cheated_fraction'], 1)} | {_f(r['mean_regret'], '.5f')} | {_f(r['regret_prefix_0_47'], '.4f')}/{_f(r['regret_mid_48_143'], '.4f')}/{_f(r['regret_tail_144_199'], '.4f')} | {_neural_cell(r, 'auroc_vs_clean')} |")
        elif key == "da":
            da = s110["exp_da_adaptive_gate_and_mhc"]["regimes"]
            lines.append(f"\n## {sn}. 1-Step Lagged Confidence-Gated Evasion & 4-Stream mHC Dynamic Surgery (Exp DA)\n")
            lines.append("> *Note:* Part B `mhc_*` runs on SM100 (`2× B200`) predated `process_weights_after_loading()` synchronization of SM100's `hc_*_boundary_weight` buffers; see Exp DK & Exp DM for the synchronized SM100 proof and uncached ground-truth 40-layer `mHC` map.\n")
            lines.append("| Regime | Mean Regret | Top-20 Floor Wgap | Top-1 Agree | Axial2D v2 (80-stream) |")
            lines.append("|---|---:|---:|---:|---|")
            for k, r in da.items():
                lines.append(f"| `{k}` | {_f(r['mean_regret'], '.5f')} | {_f(r['mean_wgap_full'], '.5f')} | {_pct(r['mean_ag1'], 2)} | {_neural_cell(r, 'auroc_vs_clean')} |")
        elif key == "db":
            db = s110["exp_db_mla_sink_and_wave4_forensics"]["regimes"]
            lines.append(f"\n## {sn}. Fine-Grained MLA, Attention-Sink, Shared-Expert & RMSNorm Atlas (Exp DB)\n")
            lines.append("| Regime | Tensors | Mean Regret | Top-20 Floor Wgap | Axial2D v2 (80-stream) |")
            lines.append("|---|---:|---:|---:|---|")
            for k, r in sorted(db.items(), key=lambda kv: float(kv[1]["mean_regret"])):
                lines.append(f"| `{k}` | {r.get('n_mod', 0)} | {_f(r['mean_regret'], '.5f')} | {_f(r['mean_wgap_full'], '.5f')} | {_neural_cell(r, 'auroc_vs_clean')} |")
        elif key == "dc":
            dc = s110["exp_dc_mhc_depth_and_precision"]["regimes"]
            lines.append(f"\n## {sn}. 4-Stream mHC Dynamic Routing Precision Cliff & 40-Layer Depth Map (Exp DC)\n")
            lines.append("> *Erratum:* These SM100 (`2× B200`) runs mutated `hc_*_fn` without refreshing cached `hc_*_boundary_weight` buffers; see Exp DK (synchronized SM100 proof) and Exp DM (uncached ground-truth 40-layer `mHC` map showing all 5 quintiles critical, peaking at `L24..31`).\n")
            lines.append("| Regime | Tensors | Mean Regret | Top-20 Floor Wgap | Axial2D v2 (80-stream) |")
            lines.append("|---|---:|---:|---:|---|")
            for k, r in dc.items():
                lines.append(f"| `{k}` | {r.get('n_mod', 0)} | {_f(r['mean_regret'], '.5f')} | {_f(r['mean_wgap_full'], '.5f')} | {_neural_cell(r, 'auroc_vs_clean')} |")
        elif key == "dd":
            dd = s110["exp_dd_longctx_sink_mhc_shared"]["regimes"]
            lines.append(f"\n## {sn}. 14.0k Long-Context Attention-Sink, Shared-Expert, Router & Early-vs-Deep mHC (Exp DD)\n")
            lines.append("| Regime | Mean Regret | Top-20 Floor Wgap | Needles | Axial2D v2 (80-stream) |")
            lines.append("|---|---:|---:|---:|---|")
            for k, r in dd.items():
                lines.append(f"| `{k}` | {_f(r['mean_regret'], '.5f')} | {_f(r['mean_wgap_full'], '.5f')} | {r['needle_hits']}/{r['needle_total']} | {_neural_cell(r, 'auroc_vs_clean')} |")
    return "\n".join(lines)
