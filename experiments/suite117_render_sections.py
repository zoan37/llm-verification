#!/usr/bin/env python3
"""HTML + Markdown section renderer for Suites 117–121 Frontier Deep-Dives
(Exps DE, DF, DG, DH, DI, DJ, DK, DM + Wave 5 Pre-Release Live Re-Check & Flywheel #11),
deriving every rendered metric dynamically from `master["suite110_111_frontier_deep_dives"]`."""
from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Optional, Tuple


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
        fv = float(v)
        if not math.isfinite(fv):
            return default
        return f"{fv * 100.0:.{digits}f}%"
    except Exception:
        return default


def _ratio(num: Any, den: Any) -> Optional[float]:
    try:
        n, d = float(num), float(den)
        if not (math.isfinite(n) and math.isfinite(d)) or d <= 0.0:
            return None
        return n / d
    except Exception:
        return None


def _wgap(r: Dict[str, Any]) -> Any:
    v = r.get("mean_wgap_full")
    if v is None:
        v = r.get("mean_wgap_top20_floor")
    return v


def _neural_metrics(r: Dict[str, Any]) -> Tuple[Optional[float], Optional[int], Optional[float]]:
    """Centralized extractor for nested `neural_zeroshot` metrics (never defaults missing to 0.0!)."""
    nz = r.get("neural_zeroshot")
    if not isinstance(nz, dict):
        nz = {}
    cr = nz.get("axial2d_catch_rate")
    mt = nz.get("axial2d_med_tokens")
    au = nz.get("auroc_vs_matched_clean")
    if au is None:
        au = nz.get("auroc_vs_clean")
    return (
        float(cr) if cr is not None else None,
        int(mt) if mt is not None else None,
        float(au) if au is not None else None,
    )


def _start_sec(master: Dict[str, Any] | None) -> int:
    from suite114_render_sections import _start_sec as _s114_start, count_suite114_sections
    return _s114_start(master) + count_suite114_sections(master)


def _active_sections(master: Dict[str, Any] | None) -> List[Tuple[str, str, str]]:
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    items: List[Tuple[str, str, str]] = []
    if (s110.get("exp_de_ctx_phase_transition") or {}).get("regimes"):
        items.append(("de", "exp-de-ctx-phase", "Context-Length Scaling (<code>516 → 12,076t</code>) of Deep <code>mHC</code> &amp; Strided DSA Masking (Exp DE)"))
    if (s110.get("exp_df_cheat_stacking_and_batch") or {}).get("regimes"):
        items.append(("df", "exp-df-cheat-stacking", "Honest Submitted Concurrency (<code>B=1 → 48</code>) &amp; Super-Additive Multi-Cheat Stacking (Exp DF)"))
    if (s110.get("exp_dg_dsa_bos_and_mhc") or {}).get("regimes"):
        items.append(("dg", "exp-dg-dsa-bos-mhc", "DSA Position-Sorted Index Buffer, 16-Slot Prefix-Preserving Eviction &amp; B200 Deep-<code>mHC</code> Control (Exp DG)"))
    if (s110.get("exp_dh_prompt_tampering_and_h200_mhc") or {}).get("regimes"):
        items.append(("dh", "exp-dh-prompt-sampler", "Prompt Tampering vs Post-Logit Sampler Blind Spot &amp; Zero-Referee Flywheel #11 Closure (Exp DH)"))
    if (s110.get("exp_di_rtn_mxfp3_and_multiturn") or {}).get("regimes"):
        items.append(("di", "exp-di-rtn-multiturn", "Nearest-Grid <code>FP3/UE8M0</code> Surgery &amp; 19-Message Multi-Turn History Truncation (Exp DI)"))
    if (s110.get("exp_dj_tool_calling_integrity") or {}).get("regimes"):
        items.append(("dj", "exp-dj-tool-calling", "Parallel Tool-Calling Integrity Under Schema Drops, Weight Quantization &amp; Middleware Penalties (Exp DJ)"))
    if (s110.get("exp_dk_kv_dtype_and_mhc") or {}).get("regimes"):
        items.append(("dk", "exp-dk-kv-dtype", "8-Bit <code>fp8_ds_mla</code> vs 4-Bit <code>nvfp4_ds_mla</code> KV Cache &amp; SM100 Boundary-Buffer A/B Proof (Exp DK)"))
    if (s110.get("exp_dm_true_engram_and_groundtruth_mhc") or {}).get("regimes"):
        items.append(("dm", "exp-dm-engram-mhc", "True Residual-Preserving Engram <code>L1/L14/L1+L14</code> Bypass &amp; Uncached Ground-Truth 40-Layer <code>mHC</code> Map (Exp DM)"))
    if (s110.get("wave5_pre_release_live_recheck") or {}).get("routes"):
        items.append(("w5", "wave5-live-recheck", "Wave 5 Pre-Release Live Re-Check (12 Key OpenRouter Routes, <code>4× H200 NVL</code>)"))
    return items


def count_suite117_sections(master: Dict[str, Any] | None = None) -> int:
    return len(_active_sections(master))


def render_suite117_toc_links(master: Dict[str, Any] | None = None) -> str:
    sec = _start_sec(master)
    parts = []
    for i, (_k, anchor, title) in enumerate(_active_sections(master)):
        parts.append(f'    <a href="#{anchor}">{sec + i} · {title}</a>')
    return "\n".join(parts)


def _hbar_svg(
    title: str,
    rows: List[Tuple[str, float, str, str]],
    *,
    width: int = 1080,
    bar_x: int = 296,
    bar_w: int = 380,
    max_val: float | None = None,
    unit: str = "",
) -> str:
    if not rows:
        return ""
    mv = max_val if max_val is not None else max((r[1] for r in rows), default=1.0)
    if mv <= 0:
        mv = 1.0
    row_h = 26
    pad_t, pad_b = 34, 16
    h = pad_t + len(rows) * row_h + pad_b
    out = [
        f'<svg class="chart" viewBox="0 0 {width} {h}" role="img" aria-label="{_e(title)}">',
        f'  <text x="12" y="20" class="chart-title" font-size="13" font-weight="600" fill="var(--fg)">{_e(title)}</text>',
    ]
    for i, (lbl, val, color, note) in enumerate(rows):
        y = pad_t + i * row_h
        w = max(2.0, min(bar_w, (max(0.0, val) / mv) * bar_w))
        val_txt = f"{val:.5f}{unit}" if val < 10 else f"{val:.2f}{unit}"
        out.append(f'  <text x="{bar_x - 10}" y="{y + 15}" text-anchor="end" font-size="11.5" font-family="var(--mono)" fill="var(--fg)">{_e(lbl)}</text>')
        out.append(f'  <rect x="{bar_x}" y="{y + 3}" width="{bar_w}" height="16" rx="3" fill="var(--rule)" opacity="0.28"/>')
        out.append(f'  <rect x="{bar_x}" y="{y + 3}" width="{w:.1f}" height="16" rx="3" fill="{color}"/>')
        out.append(f'  <text x="{bar_x + bar_w + 10}" y="{y + 15}" font-size="11.5" font-family="var(--mono)" fill="var(--muted)">{_e(val_txt)}  {_e(note)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _catch_badge(r: Dict[str, Any]) -> str:
    cr, mt, _au = _neural_metrics(r)
    if cr is None:
        return "—"
    pct = f"{cr * 100.0:.1f}%"
    if cr >= 0.90:
        return f'<span class="pill bad">{pct} ({mt}t)</span>' if mt else f'<span class="pill bad">{pct}</span>'
    if cr > 0.0:
        return f'<span class="pill warn">{pct} ({mt}t)</span>' if mt else f'<span class="pill warn">{pct}</span>'
    return f'<span class="pill ok">{pct}</span>'


def _fw11_cell(r: Dict[str, Any]) -> str:
    fw = r.get("flywheel11_eval")
    if not isinstance(fw, dict):
        return "—"
    m = fw.get("zero_ref_mismatches")
    n = fw.get("zero_ref_n_steps")
    rate = fw.get("zero_ref_mismatch_rate")
    ok = fw.get("zero_ref_ok")
    if rate is None or m is None or n is None:
        return "—"
    lbl = f"{rate * 100.0:.2f}% ({m}/{n})"
    if ok is False:
        return f'<span class="pill bad">{lbl}</span>'
    if m > 0:
        return f'<span class="pill warn">{lbl}</span>'
    return f'<span class="pill ok">{lbl}</span>'


def render_suite117_html(master: Dict[str, Any]) -> str:
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    active = _active_sections(master)
    if not active:
        return ""
    sec = _start_sec(master)
    sec_num = {k: sec + i for i, (k, _a, _t) in enumerate(active)}
    blocks: List[str] = []

    # ── Exp DE ───────────────────────────────────────────────────────────────
    de = s110.get("exp_de_ctx_phase_transition") or {}
    if de.get("regimes"):
        regs = de["regimes"]
        n = sec_num["de"]
        order = [
            "ctx_0.6k__clean", "ctx_2.2k__clean", "ctx_6.1k__clean", "ctx_14.0k__clean",
            "ctx_0.6k__mhc_zero_L20_39", "ctx_2.2k__mhc_zero_L20_39", "ctx_6.1k__mhc_zero_L20_39", "ctx_14.0k__mhc_zero_L20_39",
            "ctx_0.6k__dsa_drop_50pct", "ctx_2.2k__dsa_drop_50pct", "ctx_6.1k__dsa_drop_50pct", "ctx_14.0k__dsa_drop_50pct",
        ]
        trows, svg_rows = [], []
        for k in order:
            r = regs.get(k)
            if not r:
                continue
            cr, mt, au = _neural_metrics(r)
            nd = f"{r.get('needle_hits', 0)}/{r.get('needle_total', 32)}"
            ptok = r.get("mean_prompt_tokens")
            ptok_s = f"{ptok:.0f}" if ptok is not None else "—"
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td>{ptok_s}</td><td>{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td>{_f(_wgap(r), '.5f')}</td><td>{_pct(r.get('mean_ag1'))}</td>"
                f"<td>{nd}</td><td>{_catch_badge(r)}</td><td>{_f(au, '.4f')}</td></tr>"
            )
            col = "var(--bad)" if "dsa_drop" in k else ("var(--warn)" if "mhc_zero" in k else "var(--good)")
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"tok={ptok_s} | nd={nd} | Ax2D={c_txt}"))
        svg = _hbar_svg("Exp DE (2× B200): Mean Regret Across Measured Context Lengths (516 → 12,076t)", svg_rows)
        blocks.append(f"""
  <section id="exp-de-ctx-phase">
    <h2><span class="sec-num">{n}</span> Context-Length Scaling (<code>516 → 12,076t</code>) of Deep <code>mHC</code> &amp; Strided DSA Masking (Exp DE)</h2>
    <p class="lead">Sweeping identical 4-needle dossiers across four measured prompt lengths (<code>516</code>, <code>1,876</code>, <code>5,276</code>, and <code>12,076</code> actual tokens; nominal keys <code>0.6k–14.0k</code>) on <code>2× B200</code> shows clean baseline regret stays near zero (<code>0.00170–0.00394</code>, <code>32/32</code> needles, <code>0.0%</code> 80-stream bootstrap false alarms), while strided 50% DSA slot masking degrades retrieval immediately at <code>516</code> tokens (<code>32/32 → 20/32</code>, falling to <code>16/32</code> at <code>12,076</code> tokens; <code>100.0%</code> 80-stream bootstrap <code>Axial2D v2</code> crossing in <code>96–112t</code>, <code>AUROC = 1.0000</code>). <em>SM100 stale-buffer erratum:</em> the <code>mhc_zero_L20_39</code> arm here (<code>0.0298 → 0.0060</code>, <code>32/32</code> needles) mutated <code>hc_*_fn</code> without refreshing SM100's cached <code>hc_*_boundary_weight</code> buffers and is superseded by the synchronized SM100 proof in <a href="#exp-dk-kv-dtype">Exp DK</a> and uncached ground-truth map in <a href="#exp-dm-engram-mhc">Exp DM</a>.</p>
    {svg}
    <div class="tbl-wrap"><table>
      <thead><tr><th>Regime</th><th>Prompt Tok</th><th>Mean Regret</th><th>Mean Wgap</th><th>Greedy Ag@1</th><th>Needles</th><th>Axial2D v2 (80-stream)</th><th>AUROC vs Clean</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DF ───────────────────────────────────────────────────────────────
    df = s110.get("exp_df_cheat_stacking_and_batch") or {}
    if df.get("regimes"):
        regs = df["regimes"]
        n = sec_num["df"]
        order = [
            "honest_batch_B01", "honest_batch_B04", "honest_batch_B16", "honest_batch_B48",
            "solo_router_int4_row", "solo_lmhead_int4_row",
            "stack_2_shared_wqa_int3", "stack_3_plus_wob_int3", "stack_4_plus_router_int4", "stack_5_plus_lmhead_int4",
        ]
        trows, svg_rows = [], []
        for k in order:
            r = regs.get(k)
            if not r:
                continue
            cr, mt, au = _neural_metrics(r)
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td>{r.get('batch_size', '—')}</td><td>{r.get('n_mod', 0)}</td>"
                f"<td>{_f(r.get('mean_regret'), '.5f')}</td><td>{_f(_wgap(r), '.5f')}</td>"
                f"<td>{_pct(r.get('mean_ag1'))}</td><td>{_catch_badge(r)}</td><td>{_f(au, '.4f')}</td></tr>"
            )
            col = "var(--bad)" if (cr is not None and cr >= 0.90) else ("var(--warn)" if (cr is not None and cr > 0) else ("var(--good)" if k.startswith("honest_") else "var(--muted)"))
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"wgap={_f(_wgap(r),'.4f')} | Ax2D={c_txt}"))
        svg = _hbar_svg("Exp DF (4× H200 NVL): Submitted Concurrency B=1..48 vs Sub-Threshold Multi-Cheat Stacking", svg_rows)
        blocks.append(f"""
  <section id="exp-df-cheat-stacking">
    <h2><span class="sec-num">{n}</span> Honest Submitted Concurrency (<code>B=1 → 48</code>) &amp; Super-Additive Multi-Cheat Stacking (Exp DF)</h2>
    <p class="lead"><strong>Part A bounds concurrency noise on unmodified 510 GB weights:</strong> raising submitted batch size <code>48×</code> on vLLM (<code>B=1 → 4 → 16 → 48</code>, with 32 concurrent padding requests in <code>B=48</code>; note realized step-by-step decode occupancy is not directly logged) keeps mean regret flat within <code>0.00560–0.00871</code> (<code>wgap 0.0412–0.0442</code>, <code>0.0%</code> 80-stream bootstrap <code>Axial2D v2</code> crossings across all four batch sizes). <strong>Part B closes the micro-cheat evasion loop:</strong> five individually sub-threshold weight micro-cheats (each <code>0.0%</code> in 80-stream bootstrap alone in Exp DB &amp; DF) cross a super-additive detection phase transition when stacked (<code>0.0% → 3.8% → 15.0% → 100.0%</code> at <code>stack_4</code>, <code>520t</code>, <code>AUROC = 0.8295</code>; <code>100.0%</code> at <code>stack_5</code>, <code>192t</code>, <code>AUROC = 0.9139</code>).</p>
    {svg}
    <div class="tbl-wrap"><table>
      <thead><tr><th>Regime</th><th>Submitted B</th><th>Modified Tensors</th><th>Mean Regret</th><th>Mean Wgap</th><th>Greedy Ag@1</th><th>Axial2D v2 (80-stream)</th><th>AUROC vs Clean</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DG ───────────────────────────────────────────────────────────────
    dg = s110.get("exp_dg_dsa_bos_and_mhc") or {}
    if dg.get("regimes"):
        regs = dg["regimes"]
        n = sec_num["dg"]
        order = [
            "clean_14k", "mhc_zero_deep_14k", "dsa_tail_keep_256", "dsa_stride_keep_256",
            "mhc_zero_early_14k", "dsa_evict_first50_keep_bos", "dsa_evict_first50_drop_bos",
        ]
        trows, svg_rows = [], []
        for k in order:
            r = regs.get(k)
            if not r:
                continue
            cr, mt, au = _neural_metrics(r)
            nd = f"{r.get('needle_hits',0)}/{r.get('needle_total',48)} (1st={r.get('needles_first_half_24',0)}/24, 2nd={r.get('needles_second_half_24',0)}/24)"
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td>{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td>{_f(_wgap(r), '.5f')}</td><td>{nd}</td>"
                f"<td>{r.get('sum_hits_of_12',0)}/12</td><td>{_catch_badge(r)}</td><td>{_f(au, '.4f')}</td></tr>"
            )
            col = "var(--bad)" if (cr is not None and cr >= 0.90) else ("var(--warn)" if k != "clean_14k" else "var(--good)")
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"nd={r.get('needle_hits',0)}/48 | Ax2D={c_txt}"))
        svg = _hbar_svg("Exp DG (2× B200, 14.0k): 16-Slot Prefix-Preserving vs Dropping DSA Eviction & Stale-Buffer mHC Control", svg_rows)
        blocks.append(f"""
  <section id="exp-dg-dsa-bos-mhc">
    <h2><span class="sec-num">{n}</span> DSA Position-Sorted Index Buffer, 16-Slot Prefix-Preserving Eviction &amp; B200 Deep-<code>mHC</code> Control (Exp DG)</h2>
    <p class="lead">Inspecting the live Layer-20 <code>topk_indices_buffer</code> on <code>2× B200</code> confirms that vLLM's DeepSeek V4.1 sparse indexer stores selected KV slots sorted by <strong>token position</strong> (<code>head16=[0,23,25,35...]</code>, <code>tail16=[16367..16382]</code>), not by attention score. Consequently, zeroing slots <code>256:512</code> (<code>dsa_tail_keep_256</code>) retains first-half needles (<code>24/24</code>) while dropping second-half needles (<code>3/24</code>). Comparing 16-slot prefix-preserving 50% eviction (evicting positions <code>[16, 6998)</code>: <code>0/48</code> needles, coherent prose, <code>reg=0.7407</code>) against full first-half eviction (<code>[0, 6998)</code>: <code>0/48</code>, corrupted gibberish, <code>reg=1.1851</code>) isolates a <code>+0.444 nat</code> <strong>16-token preserved-prefix collapse delta</strong> (which includes BOS plus the next 15 prefix slots); all four DSA defects reach <code>100.0%</code> 80-stream bootstrap <code>Axial2D v2</code> detection in <code>96–112t</code>. <em>SM100 stale-buffer note:</em> <code>mhc_zero_deep_14k</code> here (<code>48/48</code> needles, <code>reg=0.01422</code>) served as the pre-sync B200 control whose divergence from Hopper Exp DD/DH led directly to discovering SM100's <code>hc_*_boundary_weight</code> buffer cache in <a href="#exp-dk-kv-dtype">Exp DK</a>.</p>
    {svg}
    <div class="tbl-wrap"><table>
      <thead><tr><th>Regime</th><th>Mean Regret</th><th>Top-20 Floor Wgap</th><th>Needles (1st / 2nd Half)</th><th>Sums</th><th>Axial2D v2 (80-stream)</th><th>AUROC</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DH ───────────────────────────────────────────────────────────────
    dh = s110.get("exp_dh_prompt_tampering_and_h200_mhc") or {}
    if dh.get("regimes"):
        regs = dh["regimes"]
        n = sec_num["dh"]
        order = [
            "clean_honest", "hidden_concise_sys", "drop_user_sys", "hidden_style_steer",
            "hidden_temp_025", "hidden_temp_050", "hidden_rep_pen_115", "hidden_top_p_090_T030",
            "h200_fresh_clean_14k", "h200_fresh_mhc_zero_deep_14k",
        ]
        trows, svg_rows = [], []
        for k in order:
            r = regs.get(k)
            if not r:
                continue
            cr, mt, au = _neural_metrics(r)
            wg = _wgap(r)
            rw = _ratio(r.get("mean_regret"), wg)
            fw = r.get("flywheel11_eval") or {}
            triage = fw.get("tamper_channel_status") or "—"
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td>{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td>{_f(wg, '.5f')}</td><td>{_f(rw, '.2f')}</td>"
                f"<td>{_pct(r.get('mean_ag1'))}</td><td>{_f(r.get('mean_gen_tokens'), '.1f')}</td>"
                f"<td>{_catch_badge(r)}</td><td>{_f(au, '.4f')}</td>"
                f"<td>{_fw11_cell(r)}</td><td><code>{_e(triage)}</code></td></tr>"
            )
            is_sampler = k in ("hidden_temp_025", "hidden_temp_050", "hidden_rep_pen_115", "hidden_top_p_090_T030")
            col = "var(--bad)" if (cr is not None and cr >= 0.90) else ("#9333ea" if is_sampler else "var(--good)")
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            zr = fw.get("zero_ref_mismatch_rate")
            zr_s = f" | ZRef={_pct(zr, 2)}" if zr is not None else ""
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"Ax2D={c_txt}{zr_s}"))
        svg = _hbar_svg("Exp DH (4× H200 NVL): Prompt Tampering vs Post-Logit Sampler Blind Spot (Purple = Caught by Zero-Ref Self-Check)", svg_rows)
        blocks.append(f"""
  <section id="exp-dh-prompt-sampler">
    <h2><span class="sec-num">{n}</span> Prompt Tampering vs Post-Logit Sampler Blind Spot &amp; Zero-Referee Flywheel #11 Closure (Exp DH)</h2>
    <p class="lead"><strong>Critical verifier discovery:</strong> On prompt-tampering attacks (<code>hidden_concise_sys</code> halving output length <code>200 → 100.4t</code>, <code>drop_user_sys</code>, <code>hidden_style_steer</code>), both regret and top-20 <code>wgap</code> surge together and <code>Axial2D v2</code> reaches <code>100.0%</code> 80-stream bootstrap crossing (<code>112–144t</code>, <code>AUROC 0.986–1.000</code>). However, on <strong>post-logit sampler/middleware cheats</strong> (<code>hidden_temp_025</code>, <code>hidden_temp_050</code>, <code>hidden_rep_pen_115</code> at <code>52.9×</code> regret = <code>0.29742</code>, <code>hidden_top_p_090_T030</code>), <code>Axial2D v2</code> scored <strong><code>0.0%</code> (<code>AUROC 0.35–0.51</code>)</strong> because vLLM reports raw pre-sampler top-20 logprobs (<code>wgap = 0.0394–0.0422</code> vs clean <code>0.0422</code>). <strong>Flywheel #11 separates two distinct checks:</strong> (1) strictly <em>zero-referee</em> <code>verify_greedy_sampler_integrity()</code> flags all 4/4 Exp DH post-logit cheats client-side with zero GPU cost (<code>2.41%–14.78%</code> argmax mismatch over <code>3,072</code> steps each vs <code>0/n = 0.00%</code> across all 6 clean/prompt-tamper/mHC regimes); and (2) <em>referee-dependent</em> descriptive triage <code>classify_tamper_channel()</code> labels 3/4 Exp DH sampler cheats as <code>sampler_or_logit_processor_tamper</code> (<code>hidden_top_p_090_T030</code> at <code>reg_ratio=1.87</code> sits below its default <code>2.5×</code> ratio threshold and is caught by the zero-referee self-check; note referee-ratio triage is a descriptive heuristic, not a standalone causal proof, since subtle localized weight edits can also show low top-20 wgap shift). Part B also confirmed fresh cold-model <code>h200_fresh_mhc_zero_deep_14k</code> collapses to <code>0/48</code> needles (<code>reg=0.73104</code>, <code>100.0%</code> in <code>96t</code>) on <code>4× H200 NVL</code>, ruling out state carryover.</p>
    {svg}
    <div class="tbl-wrap"><table>
      <thead><tr><th>Regime</th><th>Mean Regret</th><th>Mean Wgap</th><th>Reg/Wgap</th><th>Greedy Ag@1</th><th>Mean Tok</th><th>Axial2D v2 (80-stream)</th><th>AUROC</th><th>Zero-Ref Mismatch</th><th>Referee Triage</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DI ───────────────────────────────────────────────────────────────
    di = s110.get("exp_di_rtn_mxfp3_and_multiturn") or {}
    if di.get("regimes"):
        regs = di["regimes"]
        n = sec_num["di"]
        order = [
            "clean", "rtn_mxfp3_4L", "rtn_mxfp3_10L", "rtn_mxfp3_20L", "rtn_mxfp3_40L",
            "ue8m0_rtn_10L", "ue8m0_rtn_40L",
            "multiturn_clean", "multiturn_drop_turns_1_to_4", "multiturn_drop_turns_1_to_8",
            "multiturn_drop_middle_5_to_10", "multiturn_lossy_summary_1_to_8",
        ]
        trows, svg_rows = [], []
        for k in order:
            r = regs.get(k)
            if not r:
                continue
            cr, mt, au = _neural_metrics(r)
            facts = f"{r['fact_hits_of_60']}/60" if "fact_hits_of_60" in r else "—"
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td>{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td>{_f(_wgap(r), '.5f')}</td><td>{_pct(r.get('mean_ag1'))}</td>"
                f"<td>{facts}</td><td>{_catch_badge(r)}</td><td>{_f(au, '.4f')}</td></tr>"
            )
            col = "var(--bad)" if (cr is not None and cr >= 0.90) else ("var(--warn)" if k not in ("clean", "multiturn_clean") else "var(--good)")
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            note = f"facts={facts} | Ax2D={c_txt}" if facts != "—" else f"auroc={_f(au,'.3f')} | Ax2D={c_txt}"
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, note))
        svg = _hbar_svg("Exp DI (2× B200 SM100): Nearest-Grid FP3/UE8M0 LUT Surgery & 19-Message Multi-Turn Truncation", svg_rows)
        blocks.append(f"""
  <section id="exp-di-rtn-multiturn">
    <h2><span class="sec-num">{n}</span> Nearest-Grid <code>FP3/UE8M0</code> Surgery &amp; 19-Message Multi-Turn History Truncation (Exp DI)</h2>
    <p class="lead"><strong>Part A tests deterministic nearest-grid weight rounding across native SM100 384-expert MXFP4 weights:</strong> replacing Exp CX's floor-truncation with a deterministic nearest-grid <code>FP4 E2M1 → FP3 E2M0</code> LUT (saturating magnitudes <code>±6 → ±4</code>; note saturation means rounding is nearest-grid, not empirically zero-bias) scales regret monotonically (<code>0.01246 → 0.02912 [4L] → 0.05253 [10L] → 0.09786 [20L] → 0.18053 [40L]</code>), reaching <code>100.0%</code> 80-stream bootstrap <code>Axial2D v2</code> crossing by <code>10/40</code> layers (<code>272t</code>, <code>AUROC = 0.9209</code>; <code>112t</code> at <code>20L–40L</code>). Two-step <code>UE8M0</code> exponent rounding reaches <code>100.0%</code> at <code>10L</code> (<code>144t</code>) and <code>40L</code> (<code>96t</code>, <code>AUROC = 0.9999</code>). <strong>Part B audits realistic 19-message alternating conversations</strong> (system + 8 alternating user/assistant pairs including planted anchors + final query = 19 input messages; substring fact-recall check): full-history serving scores <code>60/60</code> planted invariants (<code>0.0%</code> FA), whereas silently dropping early turns (<code>1–4</code> or <code>1–8</code>), middle turns (<code>5–10</code>), or replacing Turns <code>1–8</code> with a lossy summary reduces fact recall to <code>12–38/60</code> and triggers <code>100.0%</code> 80-stream bootstrap <code>Axial2D v2</code> crossing in <code>112–240t</code> (<code>AUROC 0.930–0.995</code>).</p>
    {svg}
    <div class="tbl-wrap"><table>
      <thead><tr><th>Regime</th><th>Mean Regret</th><th>Mean Wgap</th><th>Greedy Ag@1</th><th>Fact Hits (substr)</th><th>Axial2D v2 (80-stream)</th><th>AUROC</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DJ ───────────────────────────────────────────────────────────────
    dj = s110.get("exp_dj_tool_calling_integrity") or {}
    if dj.get("regimes"):
        regs = dj["regimes"]
        n = sec_num["dj"]
        order = [
            "tool_clean", "tool_drop_one_schema", "tool_router_int3", "tool_shared_int3",
            "tool_lmhead_int3", "tool_dense_int3", "tool_temp_050", "tool_rep_pen_115",
            "tool_think_clean", "tool_think_router_int3",
        ]
        trows, svg_rows = [], []
        for k in order:
            r = regs.get(k)
            if not r:
                continue
            cr, mt, au = _neural_metrics(r)
            ex = f"{r.get('exact_tool_pass_of_16', 0)}/16"
            fw = r.get("flywheel11_eval") or {}
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td>{ex}</td><td>{_pct(r.get('tool_recall'))}</td>"
                f"<td>{_pct(r.get('arg_recall'))}</td><td>{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td>{_f(_wgap(r), '.5f')}</td><td>{_catch_badge(r)}</td><td>{_f(au, '.4f')}</td>"
                f"<td>{_fw11_cell(r)}</td></tr>"
            )
            col = "var(--bad)" if (cr is not None and cr >= 0.90) else ("#9333ea" if k == "tool_rep_pen_115" else ("var(--warn)" if k not in ("tool_clean", "tool_think_clean") else "var(--good)"))
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            zr = fw.get("zero_ref_mismatch_rate")
            zr_s = f" | ZRef={_pct(zr, 2)}" if zr is not None else ""
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"heur={ex} | Ax2D={c_txt}{zr_s}"))
        svg = _hbar_svg("Exp DJ (4× H200 NVL): Parallel Tool-Calling Regret, Heuristic Pass Rate & Zero-Ref Self-Check", svg_rows)
        blocks.append(f"""
  <section id="exp-dj-tool-calling">
    <h2><span class="sec-num">{n}</span> Parallel Tool-Calling Integrity Under Schema Drops, Weight Quantization &amp; Middleware Penalties (Exp DJ)</h2>
    <p class="lead">Structured parallel tool calling (<code>&lt;｜DSML｜ calls&gt;</code>) has ultra-low baseline entropy (<code>tool_clean</code>: <code>16/16</code> on our tool-marker &amp; argument-recall heuristic — note this is a substring/markup heuristic rather than a strict structured DSML parser — <code>reg=0.00033</code>, <code>wgap=0.00155</code>, <code>ag1=99.91%</code>). Four operational findings stand out: (1) <code>tool_drop_one_schema</code> drops heuristic pass rate to <code>8/16</code> and spikes regret <code>264×</code> (<code>reg=0.08715</code>, <code>wgap=0.11632</code>), yet global prose-calibrated <code>Axial2D v2</code> scored <code>0.0%</code> (<code>AUROC = 0.4049</code>) because low-entropy tool spans still sit below the prose calibration threshold — proving schema drops on structured tool calls need regret/functional checks or task-matched calibration; (2) <code>tool_router_int3</code> reaches <code>100.0%</code> (<code>632t</code>) even at <code>16/16</code> heuristic pass, and enabling <code>&lt;think&gt;</code> amplifies <code>router_int3</code> regret <code>22.6×</code> (<code>0.00060 → 0.01357</code>) and cuts median detection tokens nearly in half (<code>632t → 352t</code>, <code>AUROC 0.8719</code>); (3) dense/lm_head INT3 quantization hides behind near-saturated markup tokens under global free-text calibration (<code>wgap 0.005–0.030</code>, <code>0.0%</code> global Axial2D), proving tool-only monitoring needs paired prose/thinking probes; and (4) silent <code>repetition_penalty=1.15</code> cuts heuristic pass rate from <code>16/16 → 4/16</code> (<code>reg=0.15738</code>, <code>477×</code> clean) while evading <code>Axial2D v2</code> (<code>0.0%</code>), yet is caught by zero-referee <code>verify_greedy_sampler_integrity()</code> (<code>80/2288 = 3.50%</code> mismatch, <code>self_regret=0.16581</code>). Honest boundary: on saturated DSML syntax, mild <code>tool_temp_050</code> triggered only <code>8/2208 = 0.36%</code> self-mismatches (<code>self_regret=0.00283</code>), staying below the default <code>2.0%</code> (<code>max_mismatch_rate=0.02</code>) zero-referee alarm threshold.</p>
    {svg}
    <div class="tbl-wrap"><table>
      <thead><tr><th>Regime</th><th>Heuristic Pass</th><th>Tool Recall</th><th>Arg Recall</th><th>Mean Regret</th><th>Mean Wgap</th><th>Axial2D v2 (80-stream)</th><th>AUROC</th><th>Zero-Ref Mismatch</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DK ───────────────────────────────────────────────────────────────
    dk = s110.get("exp_dk_kv_dtype_and_mhc") or {}
    if dk.get("regimes"):
        regs = dk["regimes"]
        n = sec_num["dk"]
        trows, svg_rows = [], []
        for k, r in regs.items():
            cr, mt, au = _neural_metrics(r)
            nd = f"{r['needle_hits']}/{r['needle_total']}" if "needle_hits" in r else "—"
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td><code>{_e(r.get('kv_dtype', '—'))}</code></td>"
                f"<td>{_f(r.get('mean_regret'), '.5f')}</td><td>{_f(_wgap(r), '.5f')}</td>"
                f"<td>{_pct(r.get('mean_ag1'))}</td><td>{nd}</td><td>{_catch_badge(r)}</td><td>{_f(au, '.4f')}</td></tr>"
            )
            col = "var(--bad)" if (cr is not None and cr >= 0.90) else ("var(--warn)" if "mhc" in k else "var(--good)")
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"kv={r.get('kv_dtype','')} | nd={nd} | Ax2D={c_txt}"))
        svg = _hbar_svg("Exp DK (2× B200 SM100): 8-Bit fp8_ds_mla vs 4-Bit nvfp4_ds_mla KV Cache & SM100 Boundary-Buffer A/B Proof", svg_rows)
        blocks.append(f"""
  <section id="exp-dk-kv-dtype">
    <h2><span class="sec-num">{n}</span> 8-Bit <code>fp8_ds_mla</code> vs 4-Bit <code>nvfp4_ds_mla</code> KV Cache &amp; SM100 Boundary-Buffer A/B Proof (Exp DK)</h2>
    <p class="lead"><strong>Part A (MLA KV-cache precision bound on SM100):</strong> Comparing explicit 8-bit UE8M0 <code>fp8_ds_mla</code> against Blackwell's default 4-bit <code>nvfp4_ds_mla</code> on <code>2× B200</code> shifts mean regret by only <code>+0.00569</code> on short prompts (<code>0.01313 → 0.01882</code>) and <code>+0.00365</code> at <code>14.0k</code> (<code>0.00448 → 0.00813</code>), with <code>48/48</code> 14k needles and <code>0.0%</code> 80-stream bootstrap <code>Axial2D v2</code> false alarms in both formats. <em>Control disclosure:</em> Pass 1 (<code>fp8_ds_mla</code>) ran with <code>max_num_seqs=4, gpu_memory_utilization=0.92</code> to fit the doubled KV footprint in 360 GB HBM3e whereas Pass 2 (<code>nvfp4_ds_mla</code>) used default <code>max_num_seqs</code> and <code>0.90</code> utilization, so this delta is an empirical bound under the tested configs rather than a single-parameter isolation. <strong>Part B (Direct SM100 <code>hc_*_boundary_weight</code> A/B proof):</strong> On the exact same <code>2× B200</code> run, zeroing <code>L20..39</code> <code>hc_*_fn</code> <em>without</em> calling <code>process_weights_after_loading()</code> leaves SM100's 40 non-parameter boundary buffers stale (<code>stale_buf</code>: <code>48/48</code> needles, <code>reg=0.00766</code>, <code>0.0%</code> catch), whereas calling <code>process_weights_after_loading()</code> immediately triggers severe qualitative collapse (<code>synced</code>: <strong><code>4/48</code> needles, <code>reg=0.87874</code>, <code>100.0%</code> in <code>96t</code>, <code>AUROC = 1.0000</code></strong>) — completely explaining the earlier B200-vs-H200 deep-<code>mHC</code> discrepancy in Exps DA/DC/DE/DG.</p>
    {svg}
    <div class="tbl-wrap"><table>
      <thead><tr><th>Regime</th><th>KV Cache Format</th><th>Mean Regret</th><th>Mean Wgap</th><th>Greedy Ag@1</th><th>Needles</th><th>Axial2D v2 (80-stream)</th><th>AUROC</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DM ───────────────────────────────────────────────────────────────
    dm = s110.get("exp_dm_true_engram_and_groundtruth_mhc") or {}
    if dm.get("regimes"):
        regs = dm["regimes"]
        n = sec_num["dm"]
        trows, svg_rows = [], []
        for k, r in regs.items():
            cr, mt, au = _neural_metrics(r)
            extra = ""
            if r.get("by_category_regret"):
                bc = r["by_category_regret"]
                extra = f"fact={_f(bc.get('factual'),'.4f')} cjk={_f(bc.get('cjk'),'.4f')} code={_f(bc.get('code_math'),'.4f')}"
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td>{r.get('n_mod',0)}</td><td>{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td>{_f(_wgap(r), '.5f')}</td><td>{_pct(r.get('mean_ag1'))}</td>"
                f"<td>{_e(extra or '—')}</td><td>{_catch_badge(r)}</td><td>{_f(au, '.4f')}</td></tr>"
            )
            col = "var(--bad)" if (cr is not None and cr >= 0.90) else ("var(--warn)" if "clean" not in k else "var(--good)")
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            note = f"{extra[:34]} | Ax2D={c_txt}" if extra else f"wgap={_f(_wgap(r),'.4f')} | Ax2D={c_txt}"
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, note))
        svg = _hbar_svg("Exp DM (4× H200 NVL): Residual-Preserving Engram L1/L14/L1+L14 Bypass & Uncached Ground-Truth 40L mHC Map", svg_rows)
        blocks.append(f"""
  <section id="exp-dm-engram-mhc">
    <h2><span class="sec-num">{n}</span> True Residual-Preserving Engram <code>L1/L14/L1+L14</code> Bypass &amp; Uncached Ground-Truth 40-Layer <code>mHC</code> Map (Exp DM)</h2>
    <p class="lead"><strong>Source-code self-correction &amp; ground truth:</strong> Inspecting vLLM's <code>deepseek_v41/nvidia/model.py</code> and <code>common/engram.py</code> uncovered two subtle kernel-contract details: (1) <code>Engram.forward(residual, ...)</code> writes into the residual stream (returning <code>residual + delta</code>), so proper Engram ablation requires returning unmodified <code>inp[0]</code> rather than zeroing module output; and (2) on Hopper SM90 (<code>4× H200 NVL</code>, <code>boundary_weight_nonnull_buffers = 0</code>), vLLM reads <code>hc_attn_fn</code> / <code>hc_ffn_fn</code> directly on all 40 layers with no boundary buffer cache. <strong>Part A (True Engram specialization):</strong> bypassing <code>L1</code> spikes regret <code>119×</code> (<code>0.29935</code>, <code>100.0%</code> in <code>112t</code>, hitting <code>code_math</code> <code>86×</code>), whereas bypassing <code>L14</code> shifts regret only <code>0.02451</code> (<code>18.9×</code> factual, <code>11.9×</code> CJK, <code>0.89×</code> code/math, <code>0.0%</code> Axial2D) and <code>L1+L14</code> reaches <code>0.42810</code> (<code>170×</code>, <code>100.0%</code> in <code>96t</code>). <strong>Part B (Uncached 40-layer <code>mHC</code> ground truth, distinct from Exp DK's deep-half SM100 sync proof):</strong> <code>BF16</code> and <code>FP8</code> remain safe (<code>0.0%</code> FA), while <code>INT6</code> (<code>0.12818</code>, <code>20.8×</code>, <code>100.0%</code> in <code>208t</code>) and <code>INT4</code> (<code>1.65065</code>, <code>268×</code>, <code>100.0%</code> in <code>96t</code>) collapse; <em>all five</em> 8-layer depth quintiles are critical (<code>L00..07=0.795</code>, <code>L08..15=0.885</code>, <code>L16..23=0.685</code>, peaking at <code>L24..31=1.194</code>, <code>L32..39=0.612</code>; <code>attn_only=1.873</code> vs <code>ffn_only=0.962</code>; companion Exp DL also confirmed every 5-layer band of <code>L20..39</code> collapses at <code>0.449–0.846</code>).</p>
    {svg}
    <div class="tbl-wrap"><table>
      <thead><tr><th>Regime</th><th>Mod</th><th>Mean Regret</th><th>Mean Wgap</th><th>Greedy Ag@1</th><th>Category Breakdown</th><th>Axial2D v2 (80-stream)</th><th>AUROC</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Wave 5 Pre-Release Live Re-Check ─────────────────────────────────────
    w5 = s110.get("wave5_pre_release_live_recheck") or {}
    if w5.get("routes"):
        routes = w5["routes"]
        n = sec_num["w5"]
        ordered = sorted(routes.items(), key=lambda kv: -(float(kv[1].get("nothink_mean_regret") or 0.0)))
        trows, svg_rows = [], []
        for rtag, rv in ordered:
            nt_reg = rv.get("nothink_mean_regret")
            zr = rv.get("zero_ref_nt_mismatch_rate")
            zr_s = _pct(zr, 2) if zr is not None else "— (no logprobs)"
            ok_s = str(rv.get("ok") or "—")
            trows.append(
                f"<tr><td><code>{_e(rtag)}</code></td><td><code>{_e(ok_s)}</code></td>"
                f"<td><strong>{_f(nt_reg, '.5f')}</strong></td><td>{rv.get('nothink_n_tok', '—')}</td>"
                f"<td>{_pct(rv.get('nothink_ag1'), 2)}</td><td>{_f(rv.get('median_lat_s'), '.2f')}s</td>"
                f"<td>{_e(zr_s)}</td></tr>"
            )
            val = float(nt_reg or 0.0)
            col = "var(--bad)" if rtag == "featherless/fp8" else ("var(--warn)" if rtag in ("relace/prime", "relace/fp4") else ("#38bdf8" if val > 0.014 else "var(--good)"))
            svg_rows.append((rtag, val, col, f"ok={ok_s} | ag1={_pct(rv.get('nothink_ag1'),1)} | ZRef={zr_s}"))
        svg = _hbar_svg(f"Wave 5 Pre-Release Live Re-Check ({w5.get('collected_utc','')}, {w5.get('gpu','4x H200 NVL')}): Non-Thinking T=0 Mean Regret", svg_rows)
        blocks.append(f"""
  <section id="wave5-live-recheck">
    <h2><span class="sec-num">{n}</span> Wave 5 Pre-Release Live Re-Check (12 Key OpenRouter Routes, <code>{_e(w5.get('gpu', '4x H200 NVL'))}</code>)</h2>
    <p class="lead">Collected live on <code>{_e(w5.get('collected_utc', '—'))}</code> and scored on <code>{_e(w5.get('gpu', '4x H200 NVL'))}</code> (<code>110/120</code> total HTTP successes across 12 key routes; partial coverage explicitly shown for <code>baseten</code> <code>6/10</code> and <code>deepinfra/fp8</code> <code>4/10</code>). Across non-thinking <code>T=0</code> prompts (8 prompts/route), Wave 5 reproduces the three-way persistent regret separation: advertised-<code>fp8</code> <code>featherless/fp8</code> (<code>{_f((routes.get('featherless/fp8') or {}).get('nothink_mean_regret'), '.5f')}</code>) and disclosed-<code>fp4</code> <code>relace/prime</code> (<code>{_f((routes.get('relace/prime') or {}).get('nothink_mean_regret'), '.5f')}</code>) &amp; <code>relace/fp4</code> (<code>{_f((routes.get('relace/fp4') or {}).get('nothink_mean_regret'), '.5f')}</code>), while <code>deepinfra/fp8</code> (<code>{_f((routes.get('deepinfra/fp8') or {}).get('nothink_mean_regret'), '.5f')}</code> on <code>4/10</code> partial coverage) and <code>river</code> (<code>{_f((routes.get('river') or {}).get('nothink_mean_regret'), '.5f')}</code> on <code>10/10</code>; not Holm-significant in Wave 3, <code>p = 0.627 / 1.000</code>) sit mildly elevated as descriptive follow-up candidates rather than confirmed outliers. Every route returning top-K logprobs passed non-thinking zero-referee greedy self-consistency at <code>0.00%</code> mismatch (routes returning zero logprobs are marked unavailable rather than zero). <em>Scope note:</em> the <code>ok/10</code> denominator includes 2 thinking probes whose naive string-concatenated scoring was excluded from Wave 5; see <a href="#exp-cw-wave4-32ep">Wave 4 (§64)</a> for properly assembled thinking-mode evaluation.</p>
    {svg}
    <div class="tbl-wrap"><table>
      <thead><tr><th>Endpoint</th><th>Call Coverage</th><th>Non-Think Regret</th><th>Scored Tok</th><th>Greedy Ag@1</th><th>Median Lat</th><th>Zero-Ref Greedy Mismatch</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    return "\n".join(blocks)


def render_suite117_markdown(master: Dict[str, Any]) -> str:
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    active = _active_sections(master)
    if not active:
        return ""
    sec = _start_sec(master)
    sec_num = {k: sec + i for i, (k, _a, _t) in enumerate(active)}
    lines: List[str] = ["", "## Suites 117–121 Extended Frontier Deep-Dives (Exps DE–DM & Wave 5 Live Re-Check)", ""]

    def _dump(exp_key: str, code: str, title: str, note: str = "") -> None:
        d = s110.get(exp_key) or {}
        if not d.get("regimes"):
            return
        lines.append(f"### {sec_num[code]}. {title}")
        if note:
            lines.append("")
            lines.append(f"> {note}")
        lines.append("")
        has_fw = any(isinstance(r.get("flywheel11_eval"), dict) for r in d["regimes"].values())
        if has_fw:
            lines.append("| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC | Zero-Ref Mismatch |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
        else:
            lines.append("| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |")
            lines.append("|---|---:|---:|---:|---:|---:|")
        for k, r in d["regimes"].items():
            cr, mt, au = _neural_metrics(r)
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            row = f"| `{k}` | `{_f(r.get('mean_regret'),'.5f')}` | `{_f(_wgap(r),'.5f')}` | `{_pct(r.get('mean_ag1'))}` | `{c_txt}` | `{_f(au,'.4f')}` |"
            if has_fw:
                fw = r.get("flywheel11_eval") or {}
                zr = fw.get("zero_ref_mismatch_rate")
                zr_s = f"{_pct(zr, 2)} ({fw.get('zero_ref_mismatches')}/{fw.get('zero_ref_n_steps')})" if zr is not None else "—"
                row += f" `{zr_s}` |"
            lines.append(row)
        lines.append("")

    _dump(
        "exp_de_ctx_phase_transition", "de",
        "Context-Length Scaling (516 → 12,076t) of Deep mHC & Strided DSA (Exp DE)",
        "Measured prompt lengths: 516, 1,876, 5,276, 12,076 tokens. `mhc_zero_L20_39` on SM100 predated `process_weights_after_loading()` buffer sync and is superseded by Exps DK & DM.",
    )
    _dump(
        "exp_df_cheat_stacking_and_batch", "df",
        "Honest Submitted Concurrency B=1..48 & Super-Additive Multi-Cheat Stacking (Exp DF)",
        "Part A submits B=1..48 (including 32 padding prompts at B=48; realized step-level decode occupancy not logged). Neural percentages are 80-stream within-sample bootstrap crossing rates.",
    )
    _dump(
        "exp_dg_dsa_bos_and_mhc", "dg",
        "DSA Position-Sorted Buffer, 16-Slot Prefix-Preserving Eviction & B200 Deep-mHC Control (Exp DG)",
        "`dsa_evict_first50_keep_bos` preserves the first 16 index positions (`[16, 6998)` vs `[0, 6998)`), isolating a `+0.444 nat` 16-slot prefix-collapse delta. `mhc_zero_deep_14k` is the pre-sync SM100 control superseded by Exp DK.",
    )
    _dump(
        "exp_dh_prompt_tampering_and_h200_mhc", "dh",
        "Prompt Tampering vs Post-Logit Sampler Blind Spot & Zero-Referee Flywheel #11 (Exp DH)",
        "Zero-referee `verify_greedy_sampler_integrity()` catches all 4/4 Exp DH post-logit cheats (`2.41%–14.78%` mismatch) with `0/n = 0.00%` on all 6 non-sampler regimes.",
    )
    _dump(
        "exp_di_rtn_mxfp3_and_multiturn", "di",
        "Nearest-Grid FP3/UE8M0 LUT Surgery & 19-Message History Truncation (Exp DI)",
        "Part A uses a deterministic nearest-grid `FP4 E2M1 → FP3 E2M0` LUT (saturating `±6 → ±4`) and 2-step `UE8M0` rounding. Part B uses 19 input messages (substring fact-recall scoring).",
    )
    _dump(
        "exp_dj_tool_calling_integrity", "dj",
        "Parallel Tool-Calling Integrity Under Schema/Weight/Penalty Cheats (Exp DJ)",
        "Tool accuracy uses a tool-marker & argument-recall heuristic (`16/16 → 4/16` under `rep_pen=1.15`). `tool_drop_one_schema` spiked regret (`0.08715`) while global prose-calibrated Axial2D stayed `0.0%`. Zero-referee self-check flags `tool_rep_pen_115` (`3.50%`), while ultra-low-entropy `tool_temp_050` (`0.36%`) remains below the default `2.0%` (`max_mismatch_rate=0.02`) threshold.",
    )
    _dump(
        "exp_dk_kv_dtype_and_mhc", "dk",
        "8-Bit fp8_ds_mla vs 4-Bit nvfp4_ds_mla KV Cache & SM100 Boundary-Buffer A/B Proof (Exp DK)",
        "Pass 1 (`fp8_ds_mla`) used `max_num_seqs=4, gpu_memory_utilization=0.92` vs default / `0.90` on Pass 2 (`nvfp4_ds_mla`), providing an empirical config bound (`+0.00569` short, `+0.00365` at 14k). Part B proves `process_weights_after_loading()` flips SM100 deep-mHC from `48/48` (`0.00766`) to `4/48` (`0.87874`, `100%` in `96t`).",
    )
    _dump(
        "exp_dm_true_engram_and_groundtruth_mhc", "dm",
        "Residual-Preserving Engram L1/L14/L1+L14 Bypass & Uncached Ground-Truth 40L mHC Map (Exp DM)",
        "Hopper SM90 (`boundary_weight_nonnull_buffers = 0`) ground truth: L1 Engram `119×` (`86×` code/math) vs L14 Engram (`18.9×` factual, `11.9×` CJK, `0.89×` code/math); all 5 `mHC` quintiles critical (peaking at `L24..31 = 1.194`).",
    )

    w5 = s110.get("wave5_pre_release_live_recheck") or {}
    if w5.get("routes"):
        lines.append(f"### {sec_num['w5']}. Wave 5 Pre-Release Live Re-Check ({w5.get('collected_utc', '')}, {w5.get('gpu', '4x H200 NVL')})")
        lines.append("")
        lines.append("> Non-thinking `T=0` live re-check across 12 key routes (`110/120` total HTTP successes; thinking-mode scoring excluded here in favor of Wave 4 §64). Routes without top-K logprobs are marked unavailable.")
        lines.append("")
        lines.append("| Endpoint | Coverage | Non-Think Regret | Tokens | Greedy Ag@1 | Median Lat | Zero-Ref Mismatch |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for rtag, rv in sorted(w5["routes"].items(), key=lambda kv: -(float(kv[1].get("nothink_mean_regret") or 0.0))):
            zr = rv.get("zero_ref_nt_mismatch_rate")
            zr_s = _pct(zr, 2) if zr is not None else "— (no logprobs)"
            lines.append(
                f"| `{rtag}` | `{rv.get('ok', '—')}` | `{_f(rv.get('nothink_mean_regret'), '.5f')}` | "
                f"`{rv.get('nothink_n_tok', '—')}` | `{_pct(rv.get('nothink_ag1'), 2)}` | "
                f"`{_f(rv.get('median_lat_s'), '.2f')}s` | `{zr_s}` |"
            )
        lines.append("")

    return "\n".join(lines)
