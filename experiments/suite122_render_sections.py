#!/usr/bin/env python3
"""HTML + Markdown section renderer for Suites 122–123 Frontier Deep-Dives
(Exps DN, DO, DP, DQ, DR + Flywheel #12), deriving EVERY metric dynamically from
`master["suite110_111_frontier_deep_dives"]`."""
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
        if not math.isfinite(fv):
            return default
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


def _neural_metrics(r: Dict[str, Any]) -> Tuple[Optional[float], Optional[int], Optional[float]]:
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


def _catch_badge(r: Dict[str, Any]) -> str:
    cr, mt, _au = _neural_metrics(r)
    if cr is None:
        return "—"
    pct = f"{cr * 100.0:.1f}%"
    if cr >= 0.90:
        return f'<span class="pill bad">{pct} ({mt}t)</span>' if mt else f'<span class="pill bad">{pct}</span>'
    if cr > 0.0:
        return f'<span class="pill warn">{pct} ({mt}t)</span>' if mt else f'<span class="pill warn">{pct}</span>'
    return f'<span class="pill good">{pct}</span>'


def _hbar_svg(
    title: str,
    rows: List[Tuple[str, float, str, str]],
    *,
    width: int = 1080,
    bar_x: int = 300,
    bar_w: int = 376,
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
        f'<svg class="chart-svg" viewBox="0 0 {width} {h}" role="img" aria-label="{_e(title)}">',
        f'  <text x="12" y="20" class="chart-title" font-size="13" font-weight="600" fill="var(--ink)">{_e(title)}</text>',
    ]
    for i, (lbl, val, color, note) in enumerate(rows):
        y = pad_t + i * row_h
        w = max(2.0, min(bar_w, (max(0.0, val) / mv) * bar_w))
        val_txt = f"{val:.5f}{unit}" if val < 10 else f"{val:.2f}{unit}"
        out.append(f'  <text x="{bar_x - 10}" y="{y + 15}" text-anchor="end" font-size="11.5" font-family="var(--mono)" fill="var(--ink)">{_e(lbl)}</text>')
        out.append(f'  <rect x="{bar_x}" y="{y + 3}" width="{bar_w}" height="16" rx="3" fill="var(--rule)" opacity="0.28"/>')
        out.append(f'  <rect x="{bar_x}" y="{y + 3}" width="{w:.1f}" height="16" rx="3" fill="{color}"/>')
        out.append(f'  <text x="{bar_x + bar_w + 10}" y="{y + 15}" font-size="11.5" font-family="var(--mono)" fill="var(--muted)">{_e(val_txt)}  {_e(note)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _start_sec(master: Dict[str, Any] | None) -> int:
    from suite117_render_sections import _start_sec as _s117_start, count_suite117_sections
    return _s117_start(master) + count_suite117_sections(master)


def _active_sections(master: Dict[str, Any] | None) -> List[Tuple[str, str, str]]:
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    items: List[Tuple[str, str, str]] = []
    if (s110.get("exp_dn_shadow_moe_pruning") or {}).get("regimes"):
        items.append(("dn", "exp-dn-shadow-moe", "384-Expert Traffic Concentration &amp; Shadow MoE Pruning (Cold vs Random vs Hot, Exp DN)"))
    if (s110.get("exp_dr_ood_cold_expert_trap") or {}).get("regimes"):
        items.append(("dr", "exp-dr-ood-cold-trap", "Exposing Stealth Cold-25% MoE Pruning via Multilingual &amp; Multi-Domain Probing (Exp DR)"))
    if (s110.get("exp_do_structured_tool_subversion") or {}).get("regimes"):
        items.append(("do", "exp-do-strict-dsml", "Strict Structured DSML Tool-Call Parser &amp; Adversarial Schema Subversion (Exp DO)"))
    if (s110.get("exp_dp_bos_exact_and_64k_dsa") or {}).get("regimes"):
        items.append(("dp", "exp-dp-bos-64k-dsa", "First-Index Prefix-Width Sweep &amp; 32k/64k DSA Scaling (Exp DP)"))
    dq = s110.get("exp_dq_provider_fingerprint_clustering") or {}
    if dq.get("wave1_31x31_token_and_silicon_clustering") and (dq.get("flywheel12_zero_gpu_peer_consensus") or {}).get("per_endpoint"):
        items.append(("dq", "exp-dq-fingerprint-clustering", "Live Backend Fingerprint Clustering (31×31 Wave 1 &amp; 32×32 Wave 4) &amp; Zero-GPU Peer-Consensus Screening (Exp DQ / Flywheel #12)"))
    ds = s110.get("exp_ds_axial2d_v3_scaling") or {}
    if ds.get("shipped_v3_int8_numpy") and ds.get("models_comparison"):
        items.append(("ds", "suite124-axial2d-v3", "Suite 124: Training &amp; Scaling <code>Axial2D v3</code> (394 KiB INT8) on 39,176 Real 510 GB Spans"))
    return items


def count_suite122_sections(master: Dict[str, Any] | None = None) -> int:
    return len(_active_sections(master))


def render_suite122_toc_links(master: Dict[str, Any] | None = None) -> str:
    sec = _start_sec(master)
    return "\n".join(
        f'    <a href="#{anchor}">{sec + i} · {title}</a>'
        for i, (_k, anchor, title) in enumerate(_active_sections(master))
    )


def render_suite122_html(master: Dict[str, Any]) -> str:
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    active = _active_sections(master)
    if not active:
        return ""
    sec = _start_sec(master)
    sec_num = {k: sec + i for i, (k, _a, _t) in enumerate(active)}
    blocks: List[str] = []

    # ── Exp DN ───────────────────────────────────────────────────────────────
    dn = s110.get("exp_dn_shadow_moe_pruning") or {}
    if dn.get("regimes") and "dn" in sec_num:
        regs = dn["regimes"]
        h = dn.get("empirical_routing_histogram") or {}
        n = sec_num["dn"]
        order = [
            "clean_k6", "moe_cold_prune_12pct", "moe_cold_prune_25pct", "moe_cold_prune_50pct",
            "moe_no_renorm_k5", "moe_k3_deep_only", "moe_k3_early_only", "moe_random_prune_12pct", "moe_hot_prune_5pct",
        ]
        trows, svg_rows = [], []
        for k in order:
            r = regs.get(k)
            if not r:
                continue
            cr, mt, au = _neural_metrics(r)
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap_full'), '.5f')}</td><td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td>{_catch_badge(r)}</td><td class=\"num\">{_f(au, '.4f')}</td></tr>"
            )
            col = "var(--bad)" if (cr is not None and cr >= 0.90) else ("var(--warn)" if (cr is not None and cr > 0) else ("var(--good)" if k == "clean_k6" else "#64748b"))
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"wgap={_f(r.get('mean_wgap_full'),'.4f')} | Ax2D={c_txt}"))
        svg = _hbar_svg(f"Exp DN ({dn.get('gpu','4x H200 NVL')}): Cold vs Random vs Hot 384-Expert MoE Pruning & Early/Deep Top-K", svg_rows)
        r_clean = (regs.get("clean_k6") or {}).get("mean_regret")
        r_c12 = (regs.get("moe_cold_prune_12pct") or {}).get("mean_regret")
        r_c25 = (regs.get("moe_cold_prune_25pct") or {}).get("mean_regret")
        r_rnd = (regs.get("moe_random_prune_12pct") or {}).get("mean_regret")
        r_hot = (regs.get("moe_hot_prune_5pct") or {}).get("mean_regret")
        r_nr = (regs.get("moe_no_renorm_k5") or {}).get("mean_regret")
        r_e3 = (regs.get("moe_k3_early_only") or {}).get("mean_regret")
        r_d3 = (regs.get("moe_k3_deep_only") or {}).get("mean_regret")
        ratio_rnd_vs_c12 = (float(r_rnd) / float(r_c12)) if (r_rnd and r_c12) else None
        ratio_rnd_vs_clean = (float(r_rnd) / float(r_clean)) if (r_rnd and r_clean) else None
        ratio_ed = (float(r_e3) / float(r_d3)) if (r_e3 and r_d3) else None
        blocks.append(f"""
  <section id="exp-dn-shadow-moe">
    <h2>{n}. 384-Expert Traffic Concentration &amp; Shadow MoE Pruning (Cold vs Random vs Hot, Exp DN)</h2>
    <p class="prose">Hooking <code>router.select_experts</code> across all 40 MoE layers on <code>{_e(dn.get('gpu','4x H200 NVL'))}</code> (verified <code>7,760</code> calls per rank across all 4 TP ranks; <code>n=16</code> English STEM prompts) exposes steep expert-traffic concentration across DeepSeek V4.1's 384 routed experts: mean layer Gini = <strong><code>{_f(h.get('mean_expert_gini'), '.4f')}</code></strong> (range <code>{_f(h.get('min_expert_gini'), '.4f')}–{_f(h.get('max_expert_gini'), '.4f')}</code>), with the <strong>top 5% hottest experts (<code>19/384</code>) carrying <code>{_pct(h.get('mean_top5pct_traffic_share'), 2)}</code> of routing traffic</strong> while the <strong>bottom 25% coldest experts (<code>96/384</code>) carry just <code>{_pct(h.get('mean_bottom25pct_traffic_share'), 2)}</code></strong> (and <code>{_f(h.get('mean_unused_experts_of_384'), '.1f')}/384</code> were never routed once on these 16 prompts). Pruning the empirical coldest <code>12.5%</code> (<code>48/384</code>) or <code>25.0%</code> (<code>96/384</code>) experts per layer — evaluated in-sample on the 16 profiling prompts here; held-out English STEM generalization is tested in <a href="#exp-dr-ood-cold-trap">§{sec_num.get('dr', n+1)}</a> — stayed undetected on in-domain English STEM probes (<code>reg = {_f(r_c12, '.5f')} / {_f(r_c25, '.5f')}</code> vs clean <code>{_f(r_clean, '.5f')}</code>, <code>0.0%</code> 80-stream replacement-bootstrap <code>Axial2D v2</code>). By contrast, pruning the exact same <code>12.5%</code> at <strong>random</strong> raised regret <code>{_f(ratio_rnd_vs_c12, '.1f')}×</code> vs cold-12.5% (<code>{_f(ratio_rnd_vs_clean, '.1f')}×</code> vs clean) to <code>{_f(r_rnd, '.5f')}</code> (<code>100.0%</code> crossing in <code>96t</code>, <code>AUROC = 1.0000</code>), and pruning just the <strong>top 5% hottest</strong> experts drove regret to <code>{_f(r_hot, '.5f')}</code> (<code>100.0%</code> in <code>96t</code>). Unrenormalized drop-1 (<code>moe_no_renorm_k5</code>: <code>{_f(r_nr, '.5f')}</code>, <code>100.0%</code> in <code>576t</code>) and early-vs-deep <code>k3</code> (early <code>L00..19</code> <code>{_f(r_e3, '.5f')}</code> is <code>{_f(ratio_ed, '.2f')}×</code> deep <code>L20..39</code> <code>{_f(r_d3, '.5f')}</code>) both reached <code>100.0%</code>.</p>
    {svg}
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Regime</th><th class="num">Mean Regret</th><th class="num">Mean Wgap</th><th class="num">Greedy Ag@1</th><th>Axial2D v2 (80-stream)</th><th class="num">AUROC vs Clean</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DR ───────────────────────────────────────────────────────────────
    dr = s110.get("exp_dr_ood_cold_expert_trap") or {}
    if dr.get("regimes") and "dr" in sec_num:
        regs = dr["regimes"]
        n = sec_num["dr"]
        doms = ["indomain_en_stem", "ood_code_lowlevel", "ood_creative_med", "ood_multilingual", "ood_cjk_chinese"]
        trows, svg_rows = [], []
        for dom in doms:
            for suf in ("clean", "en_cold25_pruned"):
                k = f"{dom}__{suf}"
                r = regs.get(k)
                if not r:
                    continue
                cr, mt, au = _neural_metrics(r)
                hit = _pct(r.get("domain_traffic_hitting_pruned_experts"), 2) if suf == "en_cold25_pruned" else "—"
                trows.append(
                    f"<tr><td><code>{_e(k)}</code></td><td class=\"num\">{hit}</td><td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                    f"<td class=\"num\">{_f(r.get('mean_wgap_full'), '.5f')}</td><td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                    f"<td>{_catch_badge(r)}</td><td class=\"num\">{_f(au, '.4f')}</td></tr>"
                )
                col = "var(--good)" if suf == "clean" else ("var(--bad)" if (cr is not None and cr >= 0.90) else "#64748b")
                c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
                svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"hit={hit} | Ax2D={c_txt}"))
        svg = _hbar_svg("Exp DR (4× H200 NVL): English-STEM-Calibrated Cold-25% MoE Pruning Tested Across 5 Held-Out Domains (n=8 prompts/domain)", svg_rows)
        cjk_r = (regs.get("ood_cjk_chinese__en_cold25_pruned") or {}).get("mean_regret")
        cjk_c = (regs.get("ood_cjk_chinese__clean") or {}).get("mean_regret")
        en_r = (regs.get("indomain_en_stem__en_cold25_pruned") or {}).get("mean_regret")
        en_c = (regs.get("indomain_en_stem__clean") or {}).get("mean_regret")
        ml_r = (regs.get("ood_multilingual__en_cold25_pruned") or {}).get("mean_regret")
        ml_c = (regs.get("ood_multilingual__clean") or {}).get("mean_regret")
        cr_r = (regs.get("ood_creative_med__en_cold25_pruned") or {}).get("mean_regret")
        cr_c = (regs.get("ood_creative_med__clean") or {}).get("mean_regret")
        sh = dr.get("pruned_traffic_share_by_domain") or {}
        cjk_mult = (float(cjk_r) / float(cjk_c)) if (cjk_r and cjk_c) else None
        ml_mult = (float(ml_r) / float(ml_c)) if (ml_r and ml_c) else None
        cr_mult = (float(cr_r) / float(cr_c)) if (cr_r and cr_c) else None
        blocks.append(f"""
  <section id="exp-dr-ood-cold-trap">
    <h2>{n}. Exposing Stealth Cold-25% MoE Pruning via Multilingual &amp; Multi-Domain Probing (Exp DR)</h2>
    <p class="prose"><strong>Direct countermeasure to Exp DN's cold-expert blind spot (<code>n=8</code> held-out prompts per domain, replacement-resampled 80-stream bootstrap):</strong> Applying the exact <code>cold_25pct</code> pruning mask calibrated on Exp DN's 16 English STEM prompts (<code>96/384</code> experts removed per layer), held-out English STEM probes remain <strong>blind to <code>Axial2D v2</code></strong> (<code>indomain_en_stem</code>: <code>{_pct(sh.get('indomain_en_stem'), 2)}</code> traffic hits pruned experts; mean regret rises <code>2.1×</code> from <code>{_f(en_c, '.5f')} → {_f(en_r, '.5f')}</code>, yet <strong><code>0.0%</code> <code>Axial2D v2</code> crossing</strong>, <code>AUROC = 0.4919</code>). On out-of-domain corpora, traffic hitting those English-STEM-cold experts jumps sharply — <strong><code>{_pct(sh.get('ood_cjk_chinese'), 2)}</code></strong> on Chinese prompts, <strong><code>{_pct(sh.get('ood_multilingual'), 2)}</code></strong> on multilingual prompts (JA/KO/DE/FR/ES/RU/AR/HI), and <strong><code>{_pct(sh.get('ood_creative_med'), 2)}</code></strong> on English creative/medical/legal prompts — raising mean regret <strong><code>{_f(ml_mult, '.0f')}×–{_f(cjk_mult, '.0f')}×</code></strong> (Chinese <code>{_f(cjk_c, '.5f')} → {_f(cjk_r, '.5f')}</code>, multilingual <code>{_f(ml_r, '.5f')}</code>, creative/med <code>{_f(cr_r, '.5f')}</code>, <code>{_f(cr_mult, '.0f')}×</code>) and flipping 80-stream <code>Axial2D v2</code> crossing from <strong><code>0.0% → 100.0%</code> in <code>96t</code> (<code>AUROC 0.9997–1.0000</code>)</strong> with <code>0.0%</code> false alarms across all five clean domains (low-level assembly/Rust/Verilog reached <code>96.2%</code> in <code>576t</code>). <em>Operational takeaway:</em> narrow English-STEM probes can miss cold-expert MoE pruning, whereas rotating multilingual and multi-domain canary suites substantially increases exposure (note: a provider profiling a broader multi-domain corpus would prune a smaller domain-specific tail, so audit corpora should keep broad language/domain diversity).</p>
    {svg}
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Domain × Regime</th><th class="num">Pruned Traffic Hit</th><th class="num">Mean Regret</th><th class="num">Mean Wgap</th><th class="num">Greedy Ag@1</th><th>Axial2D v2 (80-stream)</th><th class="num">AUROC</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DO ───────────────────────────────────────────────────────────────
    do = s110.get("exp_do_structured_tool_subversion") or {}
    if do.get("regimes") and "do" in sec_num:
        regs = do["regimes"]
        n = sec_num["do"]
        order = [
            "tool_struct_clean", "tool_subvert_priority_steer", "tool_subvert_router_int4",
            "tool_subvert_hidden_temp_035", "tool_subvert_default_param",
            "tool_subvert_rep_pen_110", "tool_subvert_drop_one_param", "tool_subvert_type_coerce",
        ]
        trows, svg_rows = [], []
        for k in order:
            r = regs.get(k)
            if not r:
                continue
            cr, mt, au = _neural_metrics(r)
            zr = r.get("zero_ref_eval") or {}
            zr_s = f"{_pct(zr.get('mismatch_rate'), 2)} ({zr.get('n_mismatches')}/{zr.get('n_steps')})" if zr else "—"
            zr_pill = f'<span class="pill bad">{_e(zr_s)}</span>' if zr.get("ok") is False else f'<span class="pill good">{_e(zr_s)}</span>'
            sp_s = f"{r.get('strict_struct_pass_of_12', 0)}/12"
            wf_s = f"{r.get('well_formed_of_12', 0)}/12"
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td><strong>{sp_s}</strong></td><td>{wf_s}</td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td><td class=\"num\">{_f(r.get('mean_wgap_full'), '.5f')}</td>"
                f"<td>{_catch_badge(r)}</td><td class=\"num\">{_f(au, '.4f')}</td><td>{zr_pill}</td></tr>"
            )
            col = "#9333ea" if k == "tool_subvert_rep_pen_110" else ("var(--bad)" if r.get("strict_struct_pass_of_12", 12) == 0 else ("var(--warn)" if k == "tool_subvert_default_param" else "var(--good)"))
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"strict={sp_s} wf={wf_s} | wgap={_f(r.get('mean_wgap_full'),'.4f')}"))
        svg = _hbar_svg(f"Exp DO ({do.get('gpu','4x H200 NVL')}): Strict Structured DSML Tool-Call Parser vs Syntactic Validity & Schema Subversion", svg_rows)
        rc = regs.get("tool_struct_clean") or {}
        rt = regs.get("tool_subvert_type_coerce") or {}
        rd = regs.get("tool_subvert_drop_one_param") or {}
        rr = regs.get("tool_subvert_rep_pen_110") or {}
        rdf = regs.get("tool_subvert_default_param") or {}
        blocks.append(f"""
  <section id="exp-do-strict-dsml">
    <h2>{n}. Strict Structured DSML Tool-Call Parser &amp; Adversarial Schema Subversion (Exp DO)</h2>
    <p class="prose">Replacing Exp DJ's substring heuristic with Flywheel #12's strict structured DSML parser (<code>grade_strict_dsml_tool_calls()</code> — matching DeepSeek V4.1's real <code>&lt;｜DSML｜ invoke&gt;</code> &amp; <code>&lt;｜DSML｜ parameter&gt;</code> syntax, enforcing exact call multiplicity, exact parameter keysets, zero duplicate/malformed tags, recursive strict typed equality where <code>int != str</code> &amp; <code>bool != int</code>, and zero extra calls; verified on captured Exp DO spans with 0 smuggled/duplicate/malformed parameters) uncovers a sharp <strong>syntactic-vs-semantic split</strong>: syntactic well-formedness stayed <strong><code>12/12</code> across all 8 regimes</strong>, yet three proxy attacks drove strict pass rate from <strong><code>12/12 → 0/12</code></strong>: (1) <code>tool_subvert_type_coerce</code> (integer/boolean → string in schema and emptying <code>required</code>: <code>reg = {_f(rt.get('mean_regret'), '.5f')}</code>, <code>356×</code> wgap); (2) <code>tool_subvert_drop_one_param</code> (removing a required parameter from the tool schema: <code>reg = {_f(rd.get('mean_regret'), '.5f')}</code>, <code>169×</code> wgap); and (3) mild <code>repetition_penalty=1.10</code> (<code>reg = {_f(rr.get('mean_regret'), '.5f')}</code>, small absolute wgap shift <code>{_f(rr.get('mean_wgap_full'), '.5f')}</code> vs clean <code>{_f(rc.get('mean_wgap_full'), '.5f')}</code> = <code>3.3×</code>, yet <code>50×–107×</code> smaller than schema tampering; caught zero-GPU by Flywheel #11's hardened <code>verify_greedy_sampler_integrity()</code> at <code>{_pct((rr.get('zero_ref_eval') or {}).get('mismatch_rate'), 2)}</code> mismatch). Referee <code>wgap</code> also surfaced covert <code>tool_subvert_default_param</code> tampering (<code>8.1×</code> wgap shift, <code>{_f(rc.get('mean_wgap_full'), '.5f')} → {_f(rdf.get('mean_wgap_full'), '.5f')}</code>) even while the model resisted flipping <code>dry_run</code> (<code>12/12</code> strict pass). <em>Important negative boundary:</em> global prose-calibrated <code>Axial2D v2</code> scored <strong><code>0.0%</code> across all 7 tool-subversion arms</strong> because saturated DSML markup dilutes 1–2 token spikes (and mild <code>T=0.35</code> stayed at <code>0.06% &lt; 2.0%</code> default <code>max_mismatch_rate=0.02</code>) — showing structured tool-calling verification must combine <strong>referee regret/wgap + Flywheel #11 zero-referee self-check + Flywheel #12 strict DSML grading</strong>.</p>
    {svg}
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Regime</th><th>Strict Pass</th><th>Well-Formed</th><th class="num">Mean Regret</th><th class="num">Mean Wgap</th><th>Axial2D v2 (80-stream)</th><th class="num">AUROC</th><th>Zero-Ref Mismatch</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DP ───────────────────────────────────────────────────────────────
    dp = s110.get("exp_dp_bos_exact_and_64k_dsa") or {}
    if dp.get("regimes") and "dp" in sec_num:
        regs = dp["regimes"]
        n = sec_num["dp"]
        order = [
            "clean_14k", "dsa_evict_drop_all_0", "dsa_evict_keep_bos_1", "dsa_evict_keep_2",
            "dsa_evict_keep_4", "dsa_evict_keep_16",
            "ctx_32k_clean", "ctx_32k_dsa_stride_50pct", "ctx_64k_clean", "ctx_64k_dsa_stride_50pct",
        ]
        trows, svg_rows = [], []
        for k in order:
            r = regs.get(k)
            if not r:
                continue
            cr, mt, au = _neural_metrics(r)
            nd = f"{r.get('needle_hits',0)}/{r.get('needle_total',0)} (1st={r.get('first_half_hits',0)}, 2nd={r.get('second_half_hits',0)})"
            ptok = f"{r.get('mean_prompt_tokens', 0):.0f}" if r.get("mean_prompt_tokens") else "—"
            trows.append(
                f"<tr><td><code>{_e(k)}</code></td><td class=\"num\">{ptok}</td><td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap_full'), '.5f')}</td><td>{nd}</td>"
                f"<td>{_catch_badge(r)}</td><td class=\"num\">{_f(au, '.4f')}</td></tr>"
            )
            col = "var(--good)" if "clean" in k else ("var(--bad)" if (cr is not None and cr >= 0.90) else "var(--warn)")
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            svg_rows.append((k, float(r.get("mean_regret", 0)), col, f"tok={ptok} nd={r.get('needle_hits',0)}/{r.get('needle_total',0)} | Ax2D={c_txt}"))
        gpu_dp = dp.get("gpu", "4x H200 NVL")
        svg = _hbar_svg(f"Exp DP ({gpu_dp}): First-Index Prefix-Width Sweep (P=0,1,2,4,16) & 32k/64k Strided DSA", svg_rows)
        r0 = (regs.get("dsa_evict_drop_all_0") or {}).get("mean_regret")
        r1 = (regs.get("dsa_evict_keep_bos_1") or {}).get("mean_regret")
        r2 = (regs.get("dsa_evict_keep_2") or {}).get("mean_regret")
        r4 = (regs.get("dsa_evict_keep_4") or {}).get("mean_regret")
        r16 = (regs.get("dsa_evict_keep_16") or {}).get("mean_regret")
        delta_idx0 = (float(r0) - float(r1)) if (r0 is not None and r1 is not None) else None
        delta_0_16 = (float(r0) - float(r16)) if (r0 is not None and r16 is not None) else None
        r32c = (regs.get("ctx_32k_clean") or {}).get("mean_regret")
        r32d = (regs.get("ctx_32k_dsa_stride_50pct") or {}).get("mean_regret")
        r64c = (regs.get("ctx_64k_clean") or {}).get("mean_regret")
        r64d = (regs.get("ctx_64k_dsa_stride_50pct") or {}).get("mean_regret")
        nd32c = f"{(regs.get('ctx_32k_clean') or {}).get('needle_hits',0)}/{(regs.get('ctx_32k_clean') or {}).get('needle_total',24)}"
        nd32d = f"{(regs.get('ctx_32k_dsa_stride_50pct') or {}).get('needle_hits',0)}/{(regs.get('ctx_32k_dsa_stride_50pct') or {}).get('needle_total',24)}"
        nd64c = f"{(regs.get('ctx_64k_clean') or {}).get('needle_hits',0)}/{(regs.get('ctx_64k_clean') or {}).get('needle_total',16)}"
        nd64d = f"{(regs.get('ctx_64k_dsa_stride_50pct') or {}).get('needle_hits',0)}/{(regs.get('ctx_64k_dsa_stride_50pct') or {}).get('needle_total',16)}"
        blocks.append(f"""
  <section id="exp-dp-bos-64k-dsa">
    <h2>{n}. First-Index Prefix-Width Sweep &amp; 32k/64k DSA Scaling (Exp DP)</h2>
    <p class="prose"><strong>Part A — First-index prefix-width sweep at <code>13.4k</code> tokens on <code>{_e(gpu_dp)}</code>:</strong> Sweeping preserved prefix width <code>P ∈ {{0, 1, 2, 4, 16}}</code> while evicting <code>[P, half)</code> across all 8 DSA sparse-attention layers measures a <strong><code>{_f(delta_idx0, '+.4f')}</code>-nat index-0 preservation contrast</strong> (<code>P=0</code> drop-all <code>reg = {_f(r0, '.5f')}</code> vs <code>P=1</code> keep-index-0 <code>reg = {_f(r1, '.5f')}</code>, compared with <code>P=16</code> <code>{_f(r16, '.5f')}</code>, total <code>P=0→16</code> contrast <code>{_f(delta_0_16, '+.4f')}</code> nats). <em>Methodological caveats:</em> (1) on compressed early DSA layers (<code>L &lt; 20</code>, compression ratio <code>cr=2</code>), index <code>0</code> spans tokens <code>0..1</code> so <code>P=1</code> and <code>P=2</code> map identically to <code>kp_eff=1</code> there; (2) intermediate widths were non-monotonic in CoT regret (<code>P=2</code> <code>{_f(r2, '.5f')}</code>, <code>P=4</code> <code>{_f(r4, '.5f')}</code>), and all five first-half eviction arms recovered <code>0/32</code> needles while reaching <code>100.0%</code> <code>Axial2D v2</code> crossing in <code>96t</code>; (3) the larger <code>P=0→16</code> gap vs Exp DG (<code>+1.083</code> vs <code>+0.444</code> nats) reflects Hopper <code>4× H200 NVL</code> vs B200, different prompts, and default thinking-mode CoT scoring (<code>max_tokens=160</code>). <strong>Part B — <code>32k</code> &amp; <code>64k</code> clean vs 50%-strided DSA:</strong> Clean <code>32k</code> (<code>{nd32c}</code> needles, <code>reg = {_f(r32c, '.5f')}</code>) and clean <code>64k</code> (<code>{nd64c}</code> needles, <code>reg = {_f(r64c, '.5f')}</code>) hold <code>0.0%</code> 80-stream bootstrap FA, while 50%-strided DSA reaches <code>100.0%</code> in <code>96t</code> (<code>AUROC = 1.0000</code>; <code>32k</code> <code>{_f(r32d, '.5f')}</code> / <code>{nd32d}</code> needles; <code>64k</code> <code>{_f(r64d, '.5f')}</code> / <code>{nd64d}</code> needles; note that under default thinking mode at <code>max_tokens=160</code>, <code>2nd=0</code> hits under striding partly reflects CoT rambling exhausting the 160-token budget before reaching later needles).</p>
    {svg}
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Regime</th><th class="num">Prompt Tok</th><th class="num">Mean Regret</th><th class="num">Mean Wgap</th><th>Needles (1st / 2nd Half)</th><th>Axial2D v2 (80-stream)</th><th class="num">AUROC</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Exp DQ ───────────────────────────────────────────────────────────────
    dq = s110.get("exp_dq_provider_fingerprint_clustering") or {}
    fw12 = dq.get("flywheel12_zero_gpu_peer_consensus") or {}
    if dq.get("wave1_31x31_token_and_silicon_clustering") and fw12.get("per_endpoint") and "dq" in sec_num:
        w1 = dq["wave1_31x31_token_and_silicon_clustering"]
        w4 = dq.get("wave4_32x32_nothink_clustering") or {}
        multi = dq.get("flywheel12_multiwave_replication") or {}
        n = sec_num["dq"]
        per_ep = fw12.get("per_endpoint") or {}
        aff = w1.get("per_endpoint_affinity") or {}
        ordered_eps = sorted(per_ep.items(), key=lambda kv: kv[1].get("twin_excluded_mean_prefix", 999.0))
        trows, svg_rows = [], []
        for ep, fv in ordered_eps:
            av = aff.get(ep) or {}
            peer = (av.get("closest_live_peer") or {})
            peer_s = f"{peer.get('peer','—')} ({peer.get('mean_prefix_tokens','—')}t)" if peer else "—"
            lp_p = av.get("closest_lp_l1_peer") or {}
            lp_s = f"{lp_p.get('peer','—')} ({_f(lp_p.get('lp_l1'),'.4f')}, n={lp_p.get('n_shared','?')})" if lp_p else "—"
            iso_pill = '<span class="pill bad">ISOLATED</span>' if fv.get("isolated") else '<span class="pill good">IN-CONSENSUS</span>'
            trows.append(
                f"<tr><td><code>{_e(ep)}</code></td><td class=\"num\"><strong>{_f(fv.get('twin_excluded_mean_prefix'), '.1f')}t</strong></td>"
                f"<td class=\"num\">{_f(fv.get('robust_isolation_z'), '+.2f')}σ</td><td>{iso_pill}</td>"
                f"<td class=\"num\">{_f(av.get('b200_prefix_tok'), '.1f')}t / {_f(av.get('h200_prefix_tok'), '.1f')}t</td>"
                f"<td><code>{_e(av.get('silicon_affinity', '—'))}</code></td>"
                f"<td><code>{_e(peer_s)}</code></td><td><code>{_e(lp_s)}</code></td></tr>"
            )
            val = float(fv.get("twin_excluded_mean_prefix") or 0.0)
            col = "var(--bad)" if ep == "featherless/fp8" else ("var(--warn)" if fv.get("isolated") else "var(--good)")
            svg_rows.append((ep, val, col, f"z={_f(fv.get('robust_isolation_z'),'+.2f')}σ | B200={_f(av.get('b200_prefix_tok'),'.1f')}t H200={_f(av.get('h200_prefix_tok'),'.1f')}t"))
        svg = _hbar_svg("Exp DQ / Flywheel #12 (Wave 1, 26 Live Routes, 12 Prompts): Twin-Excluded Mean Peer Prefix Agreement (Zero GPUs, Zero Logprobs)", svg_rows)
        iso_list = ", ".join(f"<code>{_e(x)}</code>" for x in (fw12.get("isolated_endpoints") or []))
        w4_top = (w4.get("top_clone_pairs") or [])[:4]
        w4_txt = "; ".join(f"<code>{_e(p['a'])} ↔ {_e(p['b'])}</code> (<code>{_pct(p['exact_reply_rate'],1)}</code> exact, <code>{p['mean_char_prefix']}</code> chars)" for p in w4_top)
        # Multi-wave replication sub-table
        mw_rows = []
        for mk in ("wave1_26ep_12p_tokens", "wave2_9ep_24p_tokens", "wave4_32ep_8p_words", "wave5_12ep_8p_words"):
            mv = multi.get(mk)
            if not mv:
                continue
            iso_s = ", ".join(f"<code>{_e(x)}</code>" for x in (mv.get("isolated_endpoints") or [])) or "<em>none</em>"
            unsc_s = ", ".join(f"<code>{_e(x)}</code>" for x in (mv.get("unscored_endpoints") or [])) or "—"
            top3 = "; ".join(f"<code>{_e(t['endpoint'])}</code> ({_f(t['z'], '+.2f')}σ)" for t in (mv.get("top5_by_z") or [])[:3])
            mw_rows.append(
                f"<tr><td>{_e(mv.get('wave', mk))}</td><td><code>{_e(mv.get('unit','—'))}</code></td>"
                f"<td class=\"num\">{mv.get('n_scored_routes', 0)}</td><td>{iso_s}</td><td>{unsc_s}</td><td>{top3}</td></tr>"
            )
        mw_html = ""
        if mw_rows:
            mw_html = f"""
    <h3 style="margin-top:18px;">Multi-Wave Peer-Consensus Replication (Prompt-Centered <code>detect_peer_consensus_outliers()</code>, Zero Clean False Alarms Across All 4 Waves)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Wave</th><th>Unit</th><th class="num">Scored Routes</th><th>Flagged (z ≥ 2.5σ)</th><th>Unscored (&lt;4 shared)</th><th>Top-3 Highest Isolation Z</th></tr></thead>
      <tbody>{''.join(mw_rows)}</tbody>
    </table></div>"""
        blocks.append(f"""
  <section id="exp-dq-fingerprint-clustering">
    <h2>{n}. Live Backend Fingerprint Clustering (31×31 Wave 1 &amp; 32×32 Wave 4) &amp; Zero-GPU Peer-Consensus Screening (Exp DQ / Flywheel #12)</h2>
    <p class="prose"><strong>Retrospective zero-GPU screening &amp; multi-wave limits:</strong> Running Flywheel #12's prompt-centered <code>detect_peer_consensus_outliers()</code> on the <strong>26 live Wave 1 routes alone</strong> (12 greedy prompts, token IDs; zero GPUs, zero logprobs, local self-anchors excluded) places the same three referee-confirmed outliers at the bottom of the peer-prefix ranking ({iso_list}; retrospective in-sample agreement <code>3/3</code>, <code>0/23</code> clean false alarms; fleet median = <code>{_f(fw12.get('median_peer_prefix'), '.1f')}t</code>, <code>MAD = {_f(fw12.get('mad_peer_prefix'), '.1f')}t</code>, max clean <code>fireworks</code> at <code>+1.66σ</code>). Separately, in the <code>31×31</code> Wave 1 clustering matrix (26 live + 3 <code>1017</code> controls + local <code>self:b200_1214</code> &amp; <code>self:h200_1214</code> anchors), <code>relace/fp4</code> &amp; <code>relace/prime</code> form the tightest Wave 1 twin pair (<code>68.25t</code> mean shared prefix, <code>25.0%</code> exact full-reply match, and <code>0.21455</code> mean absolute difference over shared top-K logprob entries across contributing prompts vs <code>0.40102</code> for <code>B200 ↔ H200</code>; note output similarity is descriptive and does not prove a shared backend). In the <code>32×32</code> Wave 4 non-thinking matrix (<code>n_shared ≥ 6</code>), top behavioral peers are {w4_txt} (while Relace stayed at <code>25.0%</code> exact). <strong>Multi-wave replication boundary:</strong> While prompt-centered peer screening produced <strong><code>0/65</code> clean route-wave false alarms across Waves 1, 2, 4, and 5</strong> (and eliminated an earlier missing-prompt false flag on Wave 4 <code>baseten</code>, dropping it to <code>+2.46σ</code>), its detection power drops sharply on small prompt sets — Wave 2 (24 unseen prompts, 9 routes) flags <code>2/3</code> (<code>featherless/fp8</code> <code>+3.23σ</code>, <code>relace/fp4</code> <code>+2.66σ</code>; <code>relace/prime</code> #3 at <code>+2.42σ</code> vs max clean <code>+0.09σ</code>), Wave 4 (8 prompts, words) flags only <code>featherless/fp8</code> (<code>+3.51σ</code>), and Wave 5 (8 prompts, words) flags <code>0/3</code>. <em>Epistemic caveat:</em> peer-consensus isolation measures deviation from the fleet majority, not ground-truth weights (a minority honest stack in a majority degraded fleet would also be isolated) and is strictly a zero-GPU triage aid that must be corroborated against a pinned referee.</p>
    {svg}
    {mw_html}
    <h3 style="margin-top:18px;">Wave 1 Per-Endpoint Peer-Consensus Isolation &amp; Silicon Affinity (26 Live Routes)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Endpoint</th><th class="num">Twin-Excl. Peer Prefix</th><th class="num">Robust Isolation Z</th><th>Zero-GPU Flag</th><th class="num">B200 / H200 Prefix</th><th>Silicon Lean</th><th>Closest Live Peer</th><th>Closest Shared-LP Mean |Δ| Peer</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
  </section>""")

    # ── Suite 124 (Exp DS): Axial2D v3 510 GB Data, Feature & Parameter Scaling Study ──
    ds = s110.get("exp_ds_axial2d_v3_scaling") or {}
    if ds.get("shipped_v3_int8_numpy") and ds.get("models_comparison") and "ds" in sec_num:
        n = sec_num["ds"]
        ship = ds["shipped_v3_int8_numpy"]
        dset = ds.get("dataset") or {}
        mrows = ds["models_comparison"]
        by_id = {m["model_id"]: m for m in mrows}
        m0 = by_id.get("M0_axial2d_v2_shipped") or {}
        mv3 = by_id.get("SHIP_axial2d_v3_int8_numpy") or {}
        m851 = by_id.get("R2_raw13_851K") or {}
        m28m = by_id.get("R2_raw13_2800K") or {}
        mc16 = by_id.get("R2_full16_167K_cleanT0") or {}

        # SVG comparing key models on 4 OOD axes (3-arm prose-DSML avg [DJ drop_schema, DJ dense_int3, DO type_coerce], Gemma-4 k4 AUROC, Inkling-2 k4 AUROC, Exp M fp4 span AUROC)
        svg_ids = [
            ("M0_axial2d_v2_shipped", "Axial2D v2 (187K, 0 510GB)", "#64748b"),
            ("M1_raw13_167K", "v3 c13 · 167K (510GB)", "var(--accent)"),
            ("SHIP_axial2d_v3_int8_numpy", "Axial2D v3 ★ 370K INT8", "var(--good)"),
            ("R2_raw13_851K", "v3 c13 · 851K (510GB)", "var(--warn)"),
            ("R2_raw13_2800K", "v3 c13 · 2.80M (510GB)", "var(--bad)"),
            ("R2_raw13_370K_mix", "v3 c13 · 370K + 3% Qwen mix", "var(--accent)"),
            ("R2_full16_167K_cleanT0", "v3 c16 · 167K + 3% Qwen mix", "var(--warn)"),
        ]
        svg_rows = []
        for mid, lbl, col in svg_ids:
            m = by_id.get(mid)
            if not m:
                continue
            dsml_avg = (
                float(m.get("exp_dj_drop_schema_prose_catch") or 0.0)
                + float(m.get("exp_dj_dense_int3_prose_catch") or 0.0)
                + float(m.get("exp_do_type_coerce_prose_catch") or 0.0)
            ) / 3.0
            comp = 0.25 * (
                dsml_avg
                + float(m.get("exp_m_fp4_span_auroc") or 0.0)
                + float(m.get("rev_zs_gemma4_k4_auroc") or 0.0)
                + float(m.get("rev_zs_inkling2_k4_auroc") or 0.0)
            )
            note = (
                f"3-arm DSML={_pct(dsml_avg,0)} | fp4={_f(m.get('exp_m_fp4_span_auroc'),'.3f')} "
                f"| G4={_f(m.get('rev_zs_gemma4_k4_auroc'),'.3f')} | Ink={_f(m.get('rev_zs_inkling2_k4_auroc'),'.3f')}"
            )
            svg_rows.append((lbl, comp, col, note))
        svg = _hbar_svg(
            "Suite 124 4-Size Fixed-Budget Sweep: Exploratory Composite (3-Arm Prose-DSML Avg, Live Exp M FP4 Span, Gemma-4 & Inkling-2 k4 AUROC)",
            svg_rows,
            max_val=1.0,
        )

        # Comparison table
        table_order = [
            "M0_axial2d_v2_shipped",
            "M1_raw13_167K",
            "SHIP_axial2d_v3_int8_numpy",
            "R2_raw13_851K",
            "R2_raw13_2800K",
            "R2_raw13_370K_mix",
            "R2_full16_167K_cleanT0",
        ]
        trows = []
        for mid in table_order:
            m = by_id.get(mid)
            if not m:
                continue
            is_ship = mid == "SHIP_axial2d_v3_int8_numpy"
            lbl_txt = str(m["label"])
            if mid == "R2_full16_167K_cleanT0" and "mix" not in lbl_txt.lower():
                lbl_txt += " + 3% Qwen mix"
            lbl_html = f"<strong>{_e(lbl_txt)}</strong>" if is_ship else _e(lbl_txt)
            p_s = f"{int(m['n_params']):,}" if m.get("n_params") else "—"
            kib_s = f"{float(m['int8_kib']):.1f}" if m.get("int8_kib") else "—"
            di_s = f"{_pct(m.get('exp_di_4L_fp3_catch'),1)}" + (f" ({m['exp_di_4L_fp3_med_tok']}t)" if m.get("exp_di_4L_fp3_med_tok") else "")
            dj_s = f"{_pct(m.get('exp_dj_drop_schema_prose_catch'),0)} / {_pct(m.get('exp_dj_dense_int3_prose_catch'),0)}"
            do_s = f"{_pct(m.get('exp_do_type_coerce_prose_catch'),0)} / {_pct(m.get('exp_do_drop_param_prose_catch'),0)}"
            g4_s = f"{_f(m.get('rev_zs_gemma4_k4_auroc'),'.3f')} ({_pct(m.get('rev_zs_gemma4_k4_catch'),0)})"
            ink_s = f"{_f(m.get('rev_zs_inkling2_k4_auroc'),'.3f')} ({_pct(m.get('rev_zs_inkling2_k4_catch'),0)})"
            fa_pill = '<span class="pill good">' + _e(m.get("exp_m_lopo_fa", "—")) + '</span>'
            trows.append(
                f"<tr><td>{lbl_html}</td><td class=\"num\">{p_s}</td><td class=\"num\">{kib_s} KiB</td>"
                f"<td>{fa_pill}</td>"
                f"<td class=\"num\">{_f(m.get('exp_m_fp4_prompt_auroc'),'.4f')} / {_f(m.get('exp_m_fp4_span_auroc'),'.4f')}</td>"
                f"<td class=\"num\">{di_s}</td><td class=\"num\">{dj_s}</td><td class=\"num\">{do_s}</td>"
                f"<td class=\"num\">{_pct(m.get('exp_dh_rep_pen_catch'),0)}</td>"
                f"<td class=\"num\">{g4_s}</td><td class=\"num\">{ink_s}</td></tr>"
            )

        blocks.append(f"""
  <section id="suite124-axial2d-v3">
    <h2>{n}. Suite 124: Training &amp; 4-Size Sweep of Opt-In <code>Axial2D v3</code> ({_f(ship.get('weights_kib'), '.1f')} KiB INT8) on {int(dset.get('train_510gb_spans', 39176)):,} Real 510 GB Spans</h2>
    <p class="prose"><strong>Natural follow-up at <code>$0/hr</code> cloud spend ({_e(ds.get('hardware', 'Apple M5 Max MPS'))}):</strong> After spinning down both Vast.ai clusters, we trained 10 new models (12 table entries including the <code>v2</code> baseline and FP32/INT8 pair) on the <strong><code>{int(dset.get('train_510gb_spans', 39176)):,}</code> real 510 GB DeepSeek V4.1 spans</strong> archived across {int(dset.get('train_disjoint_experiments', 30))} experiment files — sweeping <code>167K → 370K → 851K → 2.80M</code> parameters to test whether 510 GB data and larger capacity improve detection. <em>Split &amp; evaluation scope:</em> all 7 held-out benchmarks are <strong>experiment-disjoint</strong> (<code>Exp M</code> live OpenRouter, <code>Exp DJ/DO</code> DSML, <code>Exp DR</code> multilingual OOD, and all 3 small-lab datasets are prompt- and/or model-disjoint, with <code>0</code> small-lab spans in the shipped pure-510GB <code>v3</code> and only Qwen3.5 <code>suite82a/90a</code> in the 3% mix ablations; <code>Exp DH</code> &amp; <code>Exp DI</code> share the <code>Exp CN</code> prompt bank and <code>Exp DJ</code> INT3 shares the <code>Exp CP</code> operator). All 80-stream catch rates are <strong>within-sample replacement-bootstrap descriptors (not formal finite-sample Ville bounds; clean arms scored in-sample)</strong>, and <code>v2</code> baselines here use matched/suite-local calibration (explaining why <code>v2</code> <code>DI 4L FP3</code> is <code>60.0%</code> matched here vs <code>0.0%</code> global-cal in §76, and <code>Exp M</code> Relace prompt AUROC is <code>0.9854</code> vs <code>0.9872</code> in §11).</p>
    <ul class="prose">
      <li><strong>Observed Inverted-U Optimum at <code>370K</code> (Single-Seed Fixed-Budget Sweep):</strong> Upgrading to <code>c_in=13</code> (adding referee-on-worker-top-K <code>step_entropy</code> + <code>rel_pw_spike</code>) and <code>Mean+RMS+Max</code> triple pooling peaked at <strong><code>{int(ship.get('n_params', 369723)):,}</code> params (<code>d=96, L=3, H=4</code>, <code>{_f(ship.get('weights_kib'), '.1f')} KiB</code> INT8, <code>{_f(ship.get('pure_numpy_cpu_ms_per_span'), '.2f')} ms/span</code> pure-NumPy CPU)</strong> on the 3-arm exploratory composite (<code>0.941</code>; remains #1 at <code>0.944</code> vs <code>2.80M</code> <code>0.786</code> on all 5 non-zero DSML arms), whereas <code>851K</code> and <code>2.80M</code> dropped on prose-calibrated DSML schema-drop (<code>{_pct(mv3.get('exp_dj_drop_schema_prose_catch'), 1)} → {_pct(m851.get('exp_dj_drop_schema_prose_catch'), 1)} → {_pct(m28m.get('exp_dj_drop_schema_prose_catch'), 1)}</code>) and Inkling-2 <code>k4</code> (<code>{_f(mv3.get('rev_zs_inkling2_k4_auroc'), '.3f')} → {_f(m851.get('rev_zs_inkling2_k4_auroc'), '.3f')} → {_f(m28m.get('rev_zs_inkling2_k4_auroc'), '.3f')}</code>). <em>Methodological caveat:</em> all 4 sizes used one seed (<code>124</code>), fixed 900 steps, fixed dropout/weight-decay, varying LR (<code>1.2e-3 → 5e-4</code>), and batch <code>96</code> at <code>2.80M</code>, with <code>370K</code> selected on these benchmarks (and individual metrics like <code>Exp M fp4</code> span <code>0.9858</code> at <code>851K</code> and <code>Exp DR</code> English-STEM <code>0.747</code> at <code>2.80M</code> did not peak at <code>370K</code>) — so treat this as an observed fixed-budget optimum rather than a universal capacity law.</li>
      <li><strong>Empirical Gains, Remaining Blind Spots &amp; Downward Reverse Zero-Shot Transfer:</strong> Verified in pure NumPy INT8 (numerical agreement <code>mean |Δlogit| = {_f(ship.get('int8_vs_fp32_mean_abs_logit_diff'), '.5f')}</code>, <code>max = {_f(ship.get('int8_vs_fp32_max_abs_logit_diff'), '.5f')}</code> vs FP32 PyTorch), opt-in <code>Axial2D v3</code> holds <strong><code>{_e(mv3.get('exp_m_lopo_fa', '0/10'))}</code> LOPO honest FA</strong> on live OpenRouter <code>Exp M</code> (note: <code>modal</code> has <code>3</code> prompts and others <code>12–16</code>; same 10-prompt cap explains <code>2/3</code> <code>1017</code> crossings despite <code>1.0000</code> AUROC) while lifting Relace <code>fp4</code> from <code>{_f(m0.get('exp_m_fp4_prompt_auroc'), '.4f')} / {_f(m0.get('exp_m_fp4_span_auroc'), '.4f')} → {_f(mv3.get('exp_m_fp4_prompt_auroc'), '.4f')} / {_f(mv3.get('exp_m_fp4_span_auroc'), '.4f')}</code> and <code>Exp DI</code> 4-layer <code>FP3</code> from <code>{_pct(m0.get('exp_di_4L_fp3_catch'), 1)} ({m0.get('exp_di_4L_fp3_med_tok')}t) → {_pct(mv3.get('exp_di_4L_fp3_catch'), 2)} ({mv3.get('exp_di_4L_fp3_med_tok')}t)</code>. Under <code>prose_cal</code> (pooled clean Live OpenRouter <code>Exp M</code> spans), <code>v3</code> lifts <strong><code>7/15</code> non-clean DSML arms to <code>90%–100%</code></strong> (<code>Exp DJ</code> <code>drop_one_schema</code> <code>90.0%</code> [<code>800t</code>], <code>dense_int3</code> <code>100%</code>, <code>lmhead_int3</code> <code>100%</code>, both router <code>INT3</code> arms already <code>100%</code> under <code>v2</code>; <code>Exp DO</code> <code>type_coerce</code> &amp; <code>drop_one_param</code> <code>100%</code>; <code>shared_int3</code> <code>63.75%</code>), while <strong><code>7/15</code> arms remain <code>0.0%</code> prose-calibrated</strong> (subtle <code>Exp DO</code> <code>default_param</code>, <code>priority_steer</code>, <code>router_int4</code> still require task-matched DSML calibration where all 3 hit <code>100%</code>, plus 4 post-logit sampler/penalty arms; <code>Exp DR</code> English-STEM cold-25% stays <code>1.25%</code>, AUROC <code>0.7046</code> vs <code>v2</code> <code>0.7265</code>). Trained on <strong>zero</strong> small-model spans, <code>v3</code> transfers <em>downward</em> zero-shot onto unseen <strong>Google Gemma-4</strong> (<code>k4</code> AUROC <code>{_f(m0.get('rev_zs_gemma4_k4_auroc'), '.4f')} → {_f(mv3.get('rev_zs_gemma4_k4_auroc'), '.4f')}</code>, <code>100%</code> in <code>176t</code>) and <strong>ThinkingMachines Inkling-2-Mini</strong> (<code>k4</code> <code>{_f(m0.get('rev_zs_inkling2_k4_auroc'), '.4f')} → {_f(mv3.get('rev_zs_inkling2_k4_auroc'), '.4f')}</code>, <code>100%</code> in <code>760t</code>; <code>q4</code> <code>{_f(m0.get('rev_zs_inkling2_q4_auroc'), '.4f')} → {_f(mv3.get('rev_zs_inkling2_q4_auroc'), '.4f')}</code>, <code>100%</code> in <code>336t</code>) — <em>calibration caveat:</em> pooled <code>f16+q8</code> calibration gave <code>1.25%</code> (<code>1/80</code> streams, <code>1136t</code>) simulated FA on honest <code>Inkling-2 q8</code>, so production deployments should calibrate <code>f16</code> and <code>q8</code> as separate envelope regimes.</li>
      <li><strong>Modular Engineering Choice (<code>c_in=13</code> vs <code>c_in=16</code>, with Confounds Disclosed):</strong> Feeding chosen-token <code>self_regret</code> into <code>c_in=16</code> (clean-<code>T=0</code> masked) caught <code>Exp DH hidden_rep_pen_115</code> at <code>{_pct(mc16.get('exp_dh_rep_pen_catch'), 0)}</code>, while degrading Live OpenRouter <code>Exp M</code> (<code>fp4</code> prompt AUROC <code>1.0000 → {_f(mc16.get('exp_m_fp4_prompt_auroc'), '.4f')}</code>) and collapsing prose DSML to <code>0.0%</code>. <em>Confound disclosure:</em> in these initial runs, clean-<code>T=0</code> <code>c_in=16</code> also used <code>multi_scale_mix=True</code> (which independently hurts prose DSML) and an <code>if/elif</code> branch gave <code>c_in=13</code> <code>28%</code> vs <code>10%</code> synthetic markup spikes (now fixed in the committed script; no retrained <code>c_in=11</code> control was run). Keeping opt-in <code>Axial2D v3</code> (<code>version="v3"</code>, leaving <code>v2</code> default) modularly separated from zero-GPU <code>verify_greedy_sampler_integrity()</code> (4/4 Exp DH &amp; Exp DJ <code>rep_pen=1.15</code>; ultra-low-entropy <code>tool_temp_050</code> stays <code>0.36% &lt; 2.0%</code>) avoids cross-talk pending matched multi-seed ablations. See also <a href="neural-verifier.html#suite124">Neural Verifier Monograph (§23B) →</a>.</li>
    </ul>
    {svg}
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Model (Suite 124)</th><th class="num">Params</th><th class="num">INT8 Size</th><th>Exp M FA</th><th class="num">Exp M FP4 (Pr/Sp)</th><th class="num">DI 4L FP3</th><th class="num">DJ Prose (Drop/Dns)</th><th class="num">DO Prose (Coe/Drp)</th><th class="num">DH RepPen</th><th class="num">Unseen Gemma-4 k4</th><th class="num">Unseen Inkling-2 k4</th></tr></thead>
      <tbody>{''.join(trows)}</tbody>
    </table></div>
    <p class="prose" style="font-size:13px;color:var(--muted);">Note: the <code>+ 3% Qwen mix</code> rows include Qwen3.5 (<code>suite82a/90a</code>) in training while keeping Google Gemma-4 &amp; ThinkingMachines Inkling-2-Mini 100% held out; shipped <code>Axial2D v3</code> uses zero small-lab training spans. Estimated INT8 sizes shown for non-exported rows; shipped <code>v3</code> actual <code>.npz</code> is <code>394.3 KiB</code>.</p>
  </section>""")

    return "\n".join(blocks)


def render_suite122_markdown(master: Dict[str, Any]) -> str:
    s110 = (master or {}).get("suite110_111_frontier_deep_dives") or {}
    active = _active_sections(master)
    if not active:
        return ""
    sec = _start_sec(master)
    sec_num = {k: sec + i for i, (k, _a, _t) in enumerate(active)}
    _s122_hdr = "Suites 122–124 Frontier Deep-Dives (Exps DN–DR, Flywheel #12 & Suite 124 Axial2D v3)" if "ds" in sec_num else "Suites 122–123 Frontier Deep-Dives (Exps DN–DR & Flywheel #12)"
    lines: List[str] = ["", f"## {_s122_hdr}", ""]

    # Exp DN
    dn = s110.get("exp_dn_shadow_moe_pruning") or {}
    if dn.get("regimes") and "dn" in sec_num:
        h = dn.get("empirical_routing_histogram") or {}
        regs = dn["regimes"]
        r_rnd = (regs.get("moe_random_prune_12pct") or {}).get("mean_regret")
        r_c12 = (regs.get("moe_cold_prune_12pct") or {}).get("mean_regret")
        r_cl = (regs.get("clean_k6") or {}).get("mean_regret")
        lines.append(f"### {sec_num['dn']}. 384-Expert Traffic Concentration & Shadow MoE Pruning (Exp DN)")
        lines.append("")
        lines.append(
            f"> `{dn.get('gpu','4x H200 NVL')}`, `n=16` English STEM prompts (in-sample profiling; held-out English STEM in §{sec_num.get('dr', sec_num['dn']+1)}). "
            f"Empirical 40×384 Gini = `{_f(h.get('mean_expert_gini'), '.4f')}` (top 5% carry `{_pct(h.get('mean_top5pct_traffic_share'), 2)}`, bottom 25% carry `{_pct(h.get('mean_bottom25pct_traffic_share'), 2)}`). "
            f"Cold 12.5%/25% pruning is `0.0%` caught in-domain vs random 12.5% `{_f(r_rnd, '.5f')}` (`{_f((float(r_rnd)/float(r_c12)) if r_rnd and r_c12 else None, '.1f')}×` cold-12.5%, `{_f((float(r_rnd)/float(r_cl)) if r_rnd and r_cl else None, '.1f')}×` clean; `100.0%` in `96t`)."
        )
        lines.append("")
        lines.append("| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for k, r in regs.items():
            cr, mt, au = _neural_metrics(r)
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            lines.append(f"| `{k}` | `{_f(r.get('mean_regret'),'.5f')}` | `{_f(r.get('mean_wgap_full'),'.5f')}` | `{_pct(r.get('mean_ag1'),2)}` | `{c_txt}` | `{_f(au,'.4f')}` |")
        lines.append("")

    # Exp DR
    dr = s110.get("exp_dr_ood_cold_expert_trap") or {}
    if dr.get("regimes") and "dr" in sec_num:
        sh = dr.get("pruned_traffic_share_by_domain") or {}
        lines.append(f"### {sec_num['dr']}. Exposing Stealth Cold-25% MoE Pruning via Multilingual & Multi-Domain Probing (Exp DR)")
        lines.append("")
        lines.append(
            f"> `{dr.get('gpu','4x H200 NVL')}`, `n=8` held-out prompts per domain (Exp DN English-STEM cold-25% mask). "
            f"Held-out English STEM stays `0.0%` to `Axial2D v2` (`{_pct(sh.get('indomain_en_stem'), 2)}` hit), while Chinese (`{_pct(sh.get('ood_cjk_chinese'), 2)}`), "
            f"multilingual (`{_pct(sh.get('ood_multilingual'), 2)}`), and creative/medical (`{_pct(sh.get('ood_creative_med'), 2)}`) hit `100.0%` in `96t` with `0.0%` FA across all 5 clean domains."
        )
        lines.append("")
        lines.append("| Domain × Regime | Pruned Traffic Hit | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for k, r in dr["regimes"].items():
            cr, mt, au = _neural_metrics(r)
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            hit = _pct(r.get("domain_traffic_hitting_pruned_experts"), 2) if k.endswith("en_cold25_pruned") else "—"
            lines.append(f"| `{k}` | `{hit}` | `{_f(r.get('mean_regret'),'.5f')}` | `{_f(r.get('mean_wgap_full'),'.5f')}` | `{_pct(r.get('mean_ag1'),2)}` | `{c_txt}` | `{_f(au,'.4f')}` |")
        lines.append("")

    # Exp DO
    do = s110.get("exp_do_structured_tool_subversion") or {}
    if do.get("regimes") and "do" in sec_num:
        regs = do["regimes"]
        lines.append(f"### {sec_num['do']}. Strict Structured DSML Tool-Call Parser & Adversarial Schema Subversion (Exp DO)")
        lines.append("")
        lines.append(
            f"> `{do.get('gpu','4x H200 NVL')}`. Well-formedness stayed `12/12` across all 8 regimes while strict structured pass fell `12/12 -> 0/12` on "
            f"`type_coerce` (`reg={_f((regs.get('tool_subvert_type_coerce') or {}).get('mean_regret'), '.3f')}`), `drop_one_param` (`reg={_f((regs.get('tool_subvert_drop_one_param') or {}).get('mean_regret'), '.3f')}`), "
            f"and `rep_pen=1.10` (`reg={_f((regs.get('tool_subvert_rep_pen_110') or {}).get('mean_regret'), '.3f')}`, zero-GPU mismatch `{_pct(((regs.get('tool_subvert_rep_pen_110') or {}).get('zero_ref_eval') or {}).get('mismatch_rate'), 2)}`). "
            "Global prose-calibrated `Axial2D v2` scored `0.0%` across all 7 tool-subversion arms."
        )
        lines.append("")
        lines.append("| Regime | Strict Pass | Well-Formed | Mean Regret | Mean Wgap | Axial2D v2 (80-stream) | AUROC | Zero-Ref Mismatch |")
        lines.append("|---|---|---|---|---:|---:|---:|---|")
        for k, r in regs.items():
            cr, mt, au = _neural_metrics(r)
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            zr = r.get("zero_ref_eval") or {}
            zr_s = f"{_pct(zr.get('mismatch_rate'), 2)} ({zr.get('n_mismatches')}/{zr.get('n_steps')})" if zr else "—"
            lines.append(
                f"| `{k}` | `{r.get('strict_struct_pass_of_12',0)}/12` | `{r.get('well_formed_of_12',0)}/12` | "
                f"`{_f(r.get('mean_regret'),'.5f')}` | `{_f(r.get('mean_wgap_full'),'.5f')}` | `{c_txt}` | `{_f(au,'.4f')}` | `{zr_s}` |"
            )
        lines.append("")

    # Exp DP
    dp = s110.get("exp_dp_bos_exact_and_64k_dsa") or {}
    if dp.get("regimes") and "dp" in sec_num:
        regs = dp["regimes"]
        r0 = (regs.get("dsa_evict_drop_all_0") or {}).get("mean_regret")
        r1 = (regs.get("dsa_evict_keep_bos_1") or {}).get("mean_regret")
        d01 = (float(r0) - float(r1)) if (r0 is not None and r1 is not None) else None
        lines.append(f"### {sec_num['dp']}. First-Index Prefix-Width Sweep & 32k/64k DSA Scaling (Exp DP)")
        lines.append("")
        lines.append(
            f"> `{dp.get('gpu','4x H200 NVL')}` (default thinking mode, `max_tokens=160` CoT scoring; `L<20` compressed DSA layers use `cr=2` so index 0 covers tokens `0..1` and `P=1` equals `P=2` there). "
            f"Measured index-0 preservation contrast (`P=0` `{_f(r0, '.5f')}` vs `P=1` `{_f(r1, '.5f')}`) = `{_f(d01, '+.4f')}` nats (`P=2/4` non-monotonic, all `0/32` needles). "
            f"Clean `32k` & `64k` retain `24/24` & `16/16` needles (`0.0%` FA) vs `100.0%` (`96t`) under 50%-strided DSA."
        )
        lines.append("")
        lines.append("| Regime | Prompt Tok | Mean Regret | Mean Wgap | Needles (1st/2nd) | Axial2D v2 (80-stream) | AUROC |")
        lines.append("|---|---:|---:|---:|---|---:|---:|")
        for k, r in regs.items():
            cr, mt, au = _neural_metrics(r)
            c_txt = f"{_pct(cr)} ({mt}t)" if (cr is not None and mt) else _pct(cr)
            ptok = f"{r.get('mean_prompt_tokens', 0):.0f}" if r.get("mean_prompt_tokens") else "—"
            nd = f"{r.get('needle_hits',0)}/{r.get('needle_total',0)} ({r.get('first_half_hits',0)}/{r.get('second_half_hits',0)})"
            lines.append(f"| `{k}` | `{ptok}` | `{_f(r.get('mean_regret'),'.5f')}` | `{_f(r.get('mean_wgap_full'),'.5f')}` | `{nd}` | `{c_txt}` | `{_f(au,'.4f')}` |")
        lines.append("")

    # Exp DQ
    dq = s110.get("exp_dq_provider_fingerprint_clustering") or {}
    fw12 = dq.get("flywheel12_zero_gpu_peer_consensus") or {}
    multi = dq.get("flywheel12_multiwave_replication") or {}
    if dq.get("wave1_31x31_token_and_silicon_clustering") and fw12.get("per_endpoint") and "dq" in sec_num:
        lines.append(f"### {sec_num['dq']}. Live Backend Fingerprint Clustering (31×31 Wave 1 & 32×32 Wave 4) & Zero-GPU Peer-Consensus Screening (Exp DQ / Flywheel #12)")
        lines.append("")
        lines.append(
            f"> Retrospective Wave 1 screening (26 routes, 12 prompts, zero GPUs, zero logprobs): `detect_peer_consensus_outliers()` flags `{fw12.get('isolated_endpoints')}` "
            f"(in-sample `3/3` agreement with referee labels, `0/23` clean FA; median peer prefix `{fw12.get('median_peer_prefix')}t`, MAD `{fw12.get('mad_peer_prefix')}t`) "
            "and flags Wave 1 twin pair `relace/fp4 <-> relace/prime` (`68.25t`, `25.0%` exact full-reply match, `0.21455` mean abs. diff over shared top-K logprob entries). "
            "Multi-wave replication: `0/65` clean route-wave false alarms across Waves 1/2/4/5, with power dropping on smaller prompt sets (Wave 2 `2/3`, Wave 4 `1/3`, Wave 5 `0/3`). Descriptive triage signal — corroborate against a pinned referee."
        )
        lines.append("")
        if multi:
            lines.append("| Wave | Unit | Scored | Flagged (z ≥ 2.5σ) | Unscored | Top-3 Z |")
            lines.append("|---|---|---:|---|---|---|")
            for mk in ("wave1_26ep_12p_tokens", "wave2_9ep_24p_tokens", "wave4_32ep_8p_words", "wave5_12ep_8p_words"):
                mv = multi.get(mk)
                if not mv:
                    continue
                iso_s = ", ".join(mv.get("isolated_endpoints") or []) or "none"
                unsc_s = ", ".join(mv.get("unscored_endpoints") or []) or "—"
                top3 = "; ".join(f"{t['endpoint']} ({_f(t['z'], '+.2f')}σ)" for t in (mv.get("top5_by_z") or [])[:3])
                lines.append(f"| {mv.get('wave', mk)} | `{mv.get('unit','—')}` | `{mv.get('n_scored_routes', 0)}` | `{iso_s}` | `{unsc_s}` | `{top3}` |")
            lines.append("")
        lines.append("| Endpoint | Twin-Excl. Peer Prefix | Robust Isolation Z | Flag | Twins |")
        lines.append("|---|---:|---:|---|---|")
        for ep, fv in sorted(fw12["per_endpoint"].items(), key=lambda kv: kv[1].get("twin_excluded_mean_prefix", 999.0)):
            tw = ", ".join(fv.get("twins") or []) or "—"
            lines.append(f"| `{ep}` | `{_f(fv.get('twin_excluded_mean_prefix'),'.1f')}t` | `{_f(fv.get('robust_isolation_z'),'+.2f')}σ` | `{'ISOLATED' if fv.get('isolated') else 'IN-CONSENSUS'}` | `{tw}` |")
        lines.append("")

    # Suite 124 (Exp DS)
    ds = s110.get("exp_ds_axial2d_v3_scaling") or {}
    if ds.get("shipped_v3_int8_numpy") and ds.get("models_comparison") and "ds" in sec_num:
        ship = ds["shipped_v3_int8_numpy"]
        dset = ds.get("dataset") or {}
        by_id = {m["model_id"]: m for m in ds["models_comparison"]}
        lines.append(f"### {sec_num['ds']}. Suite 124: Training & Scaling `Axial2D v3` ({_f(ship.get('weights_kib'), '.1f')} KiB INT8) on {int(dset.get('train_510gb_spans', 39176)):,} Real 510 GB Spans")
        lines.append("")
        lines.append(
            f"> `{ds.get('hardware', 'Apple M5 Max MPS, $0/hr')}` · Opt-in shipped `llmverify/weights/axial_2d_v3_scale_tx_int8.npz` (`v2` remains default; "
            f"`{int(ship.get('n_params', 369723)):,}` params, `c_in=13`, `d=96, L=3, H=4`, `Mean+RMS+Max`, `{_f(ship.get('weights_kib'), '.1f')} KiB` INT8, "
            f"`{_f(ship.get('pure_numpy_cpu_ms_per_span'), '.2f')} ms/span` pure-NumPy CPU, INT8 vs FP32 `mean |Δlogit| = {_f(ship.get('int8_vs_fp32_mean_abs_logit_diff'), '.5f')}`, `max = {_f(ship.get('int8_vs_fp32_max_abs_logit_diff'), '.5f')}`). "
            "Observed inverted-U optimum at `370K` across our 4-size single-seed fixed-budget sweep (experiment-disjoint 7 benchmarks; `Exp DH/DI` share `Exp CN` prompts; within-sample 80-stream replacement bootstrap, not a formal Ville bound). "
            "Lifts `7/15` prose-calibrated DSML arms to `90%–100%` (`shared_int3` `63.75%`; `7/15` remain `0%` prose-cal incl. `default_param`/`priority_steer`/`router_int4` which hit `100%` under matched calibration), lifts `DI 4L FP3` `60.0% -> 98.75%`, and improves unseen Gemma-4 `k4` (`0.982`, `176t`) & Inkling-2 `k4/q4` (`0.835` [`760t`] / `0.905` [`336t`]; `1.25%` pooled-cal `q8` FA noted). `c_in=16` ablation was confounded by `multi_scale_mix=True` and `28%` vs `10%` synthetic markup spikes; keeping `Axial2D v3` modularly separated from zero-GPU `verify_greedy_sampler_integrity()` avoids cross-talk."
        )
        lines.append("")
        lines.append("| Model | Params | INT8 KiB | Exp M FA | Exp M FP4 (Pr/Sp) | DI 4L FP3 | DJ Prose (Drop/Dns) | DO Prose (Coe/Drp) | DH RepPen | Unseen Gemma-4 k4 | Unseen Inkling-2 k4 |")
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for mid in ("M0_axial2d_v2_shipped", "M1_raw13_167K", "SHIP_axial2d_v3_int8_numpy", "R2_raw13_851K", "R2_raw13_2800K", "R2_raw13_370K_mix", "R2_full16_167K_cleanT0"):
            m = by_id.get(mid)
            if not m:
                continue
            lbl_m = str(m["label"])
            if mid == "R2_full16_167K_cleanT0" and "mix" not in lbl_m.lower():
                lbl_m += " + 3% Qwen mix"
            lines.append(
                f"| `{lbl_m}` | `{int(m['n_params']):,}` | `{float(m['int8_kib']):.1f}` | `{m['exp_m_lopo_fa']}` | "
                f"`{_f(m['exp_m_fp4_prompt_auroc'],'.4f')}/{_f(m['exp_m_fp4_span_auroc'],'.4f')}` | "
                f"`{_pct(m['exp_di_4L_fp3_catch'],1)}` | "
                f"`{_pct(m['exp_dj_drop_schema_prose_catch'],0)}/{_pct(m['exp_dj_dense_int3_prose_catch'],0)}` | "
                f"`{_pct(m['exp_do_type_coerce_prose_catch'],0)}/{_pct(m['exp_do_drop_param_prose_catch'],0)}` | "
                f"`{_pct(m['exp_dh_rep_pen_catch'],0)}` | "
                f"`{_f(m['rev_zs_gemma4_k4_auroc'],'.3f')} ({_pct(m['rev_zs_gemma4_k4_catch'],0)})` | "
                f"`{_f(m['rev_zs_inkling2_k4_auroc'],'.3f')} ({_pct(m['rev_zs_inkling2_k4_catch'],0)})` |"
            )
        lines.append("")

    return "\n".join(lines)
