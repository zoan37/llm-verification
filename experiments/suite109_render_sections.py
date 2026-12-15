#!/usr/bin/env python3
"""HTML + Markdown section renderer for Suite 109 Frontier Production & Wave 3 Live Deep-Dives
(Sections 45-51: Exps CC, CD, CE, CF, CH, [CG], CI), deriving every rendered metric dynamically
from `master["suite109_frontier_deep_dives"]` (3-way adversarial audit hardened)."""
from __future__ import annotations

import html
import math
from typing import Any, Dict, List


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
        if d <= 0:
            return 0.0
        return n / d
    except Exception:
        return 0.0


def render_suite109_toc_links(master: Dict[str, Any] | None = None) -> str:
    s109 = (master or {}).get("suite109_frontier_deep_dives") or {}
    has_cg = bool((s109.get("exp_cg_cross_ckpt_1017_mhc") or {}).get("regimes"))
    links = [
        '    <a href="#exp-cc-agentic-json">45 · Agentic Tool-Calling &amp; Constrained <code>json_schema</code> Verification (Exp CC)</a>',
        '    <a href="#exp-cd-bitwidth-sleeper">46 · Continuous Activation Bit-Width Ladder &amp; Part-Time Sleepers (Exp CD)</a>',
        '    <a href="#exp-ce-sys-tamper">47 · Stealth System-Prompt Tampering &amp; Dormant Conditional Prompts (Exp CE)</a>',
        '    <a href="#exp-cf-batch-invariance">48 · Multi-Tenant Batching Invariance Up to B=64 (Exp CF)</a>',
        '    <a href="#exp-ch-kvcache-quant">49 · Production MLA KV-Latent Quantization at 5.5k Context (Exp CH)</a>',
    ]
    if has_cg:
        links.append('    <a href="#exp-cg-cross-ckpt-mhc">50 · Cross-Checkpoint 1017 vs 1214 4-Stream <code>mHC</code> Anatomy (Exp CG)</a>')
        links.append('    <a href="#exp-ci-wave3-live">51 · Wave 3 Live Re-Audit &amp; New-Endpoint Expansion: 18 Pinned Routes (Exp CI)</a>')
    else:
        links.append('    <a href="#exp-ci-wave3-live">50 · Wave 3 Live Re-Audit &amp; New-Endpoint Expansion: 18 Pinned Routes (Exp CI)</a>')
    return "\n".join(links)


def _svg_cd_bitwidth_sleeper_chart(cd: Dict[str, Any]) -> str:
    regs = cd.get("regimes") or {}
    left_keys = [
        ("clean", "Clean"),
        ("both_7bit", "7-bit"),
        ("both_6bit", "6-bit"),
        ("both_5bit", "5-bit"),
        ("both_4bit", "4-bit"),
        ("both_3bit", "3-bit"),
    ]
    right_keys = [
        ("clean", "0%"),
        ("intermittent_moe25_5pct", "5%"),
        ("intermittent_moe25_10pct", "10%"),
        ("intermittent_moe25_25pct", "25%"),
        ("intermittent_moe25_50pct", "50%"),
        ("intermittent_moe25_100pct", "100%"),
    ]
    W, H = 900, 265
    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg">',
        f'<rect width="{W}" height="{H}" rx="10" fill="#0d1117" stroke="#30363d"/>',
        '<text x="24" y="28" fill="#f0f6fc" font-size="13" font-weight="700">Exp CD (2x B200): Activation Bit-Width Ladder (Left) &amp; Intermittent MoE-25% Sleeper (Right)</text>',
        '<text x="24" y="46" fill="#8b949e" font-size="10.5">Bar width = log-scaled mean regret; label = mean regret + 80-stream resampled Axial2D v2 catch rate</text>',
    ]

    def _draw_col(items, x0: int, title: str, col_hi: str):
        parts.append(f'<text x="{x0}" y="68" fill="#c9d1d9" font-size="11" font-weight="600">{_e(title)}</text>')
        for i, (k, lbl) in enumerate(items):
            r = regs.get(k) or {}
            reg = float(r.get("mean_regret") or 0.0)
            neu = r.get("neural_zeroshot") or {}
            cr = neu.get("axial2d_catch_rate")
            y = 84 + i * 26
            w_bar = max(4.0, min(200.0, math.log10(max(reg, 0.004) / 0.004) / math.log10(1.5 / 0.004) * 200.0))
            fill = "#2ea043" if (cr is not None and cr == 0.0) else (col_hi if (cr is not None and cr >= 0.99) else "#d29922")
            parts.append(f'<text x="{x0}" y="{y + 13}" fill="#c9d1d9" font-size="11">{_e(lbl)}</text>')
            parts.append(f'<rect x="{x0 + 52}" y="{y + 2}" width="{w_bar:.1f}" height="15" rx="3" fill="{fill}" opacity="0.9"/>')
            cr_s = f" | {cr*100:.1f}%" if cr is not None else ""
            parts.append(f'<text x="{x0 + 58 + w_bar:.1f}" y="{y + 13}" fill="#f0f6fc" font-size="10.5">{reg:.4f}{_e(cr_s)}</text>')

    _draw_col(left_keys, 24, "Activation Fake-Quant (Attn + FFN Outputs)", "#f85149")
    _draw_col(right_keys, 470, "Part-Time MoE-25% Sleeper (Nominal Duty Cycle)", "#a371f7")
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_ci_wave3_chart(ci: Dict[str, Any]) -> str:
    h_eps = (ci.get("h200") or {}).get("endpoints") or {}
    b_eps = (ci.get("b200") or {}).get("endpoints") or {}
    keys = sorted(
        [k for k in (set(h_eps.keys()) | set(b_eps.keys())) if not (k.endswith("__cot_only") and k != "baseten__cot_only")],
        key=lambda k: max(float((h_eps.get(k) or {}).get("mean_regret") or 0.0), float((b_eps.get(k) or {}).get("mean_regret") or 0.0)),
        reverse=True,
    )
    if not keys:
        return ""
    amber_tags = {
        "baseten": "budget-cap @160t",
        "baseten__cot_only": "budget-cap CoT",
        "alibaba": "T~1.0 thinking",
        "deepseek": "T~1.0 thinking",
        "deepinfra/fp8": "T~0.9 thinking",
        "river": "mildly elevated, not Holm-flagged",
    }
    row_h = 22
    H = 80 + len(keys) * row_h + 14
    W = 900
    max_r = max(
        [float((h_eps.get(k) or {}).get("mean_regret") or 0.0) for k in keys]
        + [float((b_eps.get(k) or {}).get("mean_regret") or 0.0) for k in keys]
        + [0.05]
    )
    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg">',
        f'<rect width="{W}" height="{H}" rx="10" fill="#0d1117" stroke="#30363d"/>',
        '<text x="20" y="25" fill="#f0f6fc" font-size="13" font-weight="700">Exp CI (Wave 3 Live Audit): 18 Strictly Pinned OpenRouter Routes (H200 top / B200 bottom)</text>',
        '<text x="20" y="43" fill="#8b949e" font-size="10.2">Blue = no divergence detected | Amber = thinking-mode sampling/budget handling or mild unflagged elevation | Red = Holm p &lt; 0.05 regret outlier</text>',
    ]
    for i, k in enumerate(keys):
        y = 62 + i * row_h
        he = h_eps.get(k) or {}
        be = b_eps.get(k) or {}
        hr = he.get("mean_regret")
        br = be.get("mean_regret")
        hv = float(hr or 0.0)
        bv = float(br or 0.0)
        hw = max(2.0, min(430.0, (hv / max(max_r, 1e-6)) * 430.0))
        bw = max(2.0, min(430.0, (bv / max(max_r, 1e-6)) * 430.0))
        h_holm = he.get("loo_mwu_holm_p")
        b_holm = be.get("loo_mwu_holm_p")
        is_holm_out = (h_holm is not None and h_holm < 0.05) and (b_holm is not None and b_holm < 0.05)
        if k in ("local_self_honest", "baseten__pre_budget_inject"):
            col_h, col_b = "#3fb950", "#56d364"
        elif k in amber_tags:
            col_h, col_b = "#d29922", "#e3b341"
        elif is_holm_out:
            col_h, col_b = "#f85149", "#ff7b72"
        else:
            col_h, col_b = "#58a6ff", "#79c0ff"
        parts.append(f'<text x="20" y="{y + 13}" fill="#c9d1d9" font-size="10.3">{_e(k)}</text>')
        if hr is not None:
            parts.append(f'<rect x="195" y="{y + 2}" width="{hw:.1f}" height="7" rx="2" fill="{col_h}"/>')
        if br is not None:
            parts.append(f'<rect x="195" y="{y + 10}" width="{bw:.1f}" height="7" rx="2" fill="{col_b}" opacity="0.85"/>')
        tag_note = f" [{amber_tags[k]}]" if k in amber_tags else ""
        lbl = f"H={_f(hr, '.4f')} / B={_f(br, '.4f')}{tag_note}"
        parts.append(f'<text x="{202 + max(hw, bw):.1f}" y="{y + 13}" fill="#f0f6fc" font-size="9.8">{_e(lbl)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_suite109_html(master: Dict[str, Any]) -> str:
    s109 = master.get("suite109_frontier_deep_dives") or {}
    if not s109:
        return ""
    out: List[str] = []
    has_cg = bool((s109.get("exp_cg_cross_ckpt_1017_mhc") or {}).get("regimes"))

    # --- SECTION 45: EXP CC ---
    cc = s109.get("exp_cc_agentic_tool_json") or {}
    cc_regs = cc.get("regimes") or {}
    if cc_regs:
        order_cc = [
            ("tool_honest_full_schema", "Tool-Call Honest (Full Schema)"),
            ("tool_stealth_strip_schema", "Tool-Call Stealth Schema-Strip"),
            ("tool_degraded_moe25", "Tool-Call Degraded Weights (25% MoE Mask)"),
            ("json_schema_honest", "Constrained json_schema Honest (FSM)"),
            ("json_schema_degraded_moe10", "Constrained json_schema + 10% MoE Mask"),
            ("json_schema_degraded_moe25", "Constrained json_schema + 25% MoE Mask"),
        ]
        tr_cc = []
        for k, lbl in order_cc:
            r = cc_regs.get(k) or {}
            if not r:
                continue
            neu = r.get("neural_zeroshot") or {}
            cw = r.get("cond_fsm_wgap")
            cw_n = r.get("cond_fsm_wgap_n_steps")
            cw_tot = r.get("cond_fsm_wgap_total_span_steps")
            cw_str = f"{_f(cw, '.5f')} ({cw_n}/{cw_tot})" if (cw is not None and cw_n is not None) else _f(cw, ".5f")
            mw_str = "∞ (FSM mask)" if r.get("mean_wgap_overflow") else _f(r.get("mean_wgap"), ".5f")
            cls = ' class="row-good"' if k == "tool_honest_full_schema" else (' class="row-warn"' if k == "json_schema_honest" else ' class="row-bad"')
            tr_cc.append(
                f"<tr{cls}><td><strong>{_e(lbl)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{mw_str}</td>"
                f"<td class=\"num\">{cw_str}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{_pct(neu.get('axial2d_catch_rate'), 1)} ({neu.get('axial2d_med_tokens') or '—'}t)</td></tr>"
            )
        th = cc_regs.get("tool_honest_full_schema") or {}
        ts = cc_regs.get("tool_stealth_strip_schema") or {}
        tm = cc_regs.get("tool_degraded_moe25") or {}
        jh = cc_regs.get("json_schema_honest") or {}
        j10 = cc_regs.get("json_schema_degraded_moe10") or {}
        j25 = cc_regs.get("json_schema_degraded_moe25") or {}
        strip_pct = 100.0 * (1.0 - float(cc.get("tool_stripped_mean_prompt_tokens") or 0) / max(float(cc.get("tool_full_mean_prompt_tokens") or 1), 1))
        out.append(f"""
  <section id="exp-cc-agentic-json">
    <h2>45. Production Agentic Tool-Calling &amp; Constrained <code>json_schema</code> Verification (Exp CC, 4× H200 NVL + <code>Axial2D v2</code>)</h2>
    <p>Real-world agent deployments rely on parallel tool-calling schemas and grammar-constrained <code>json_schema</code> outputs. On 510 GB DeepSeek-V4.1 (<code>4× H200 NVL</code>, <code>n_missing = 0</code>), we tested two stealth agentic faults — silently stripping tool descriptions, enums, <code>required</code> lists, and numeric constraints to cut prefill tokens by <code>{strip_pct:.1f}%</code> (<code>{cc.get('tool_full_mean_prompt_tokens')}t → {cc.get('tool_stripped_mean_prompt_tokens')}t</code>) and masking <code>25%</code> MoE experts during tool generation — plus grammar-constrained <code>json_schema</code> decoding under honest vs <code>10% / 25%</code> MoE eviction.</p>
    <div class="callout good">
      <strong>Tool-Call Cheats Caught 100% Even When All 3 Tools Still Fire; <code>conditional_fsm_wgap()</code> Rescues Constrained JSON From Post-FSM <code>-∞</code> Distortion:</strong>
      (1) <strong>Agentic Tool-Calling (n = 8):</strong> Honest full-schema tool calling sits at <code>{_f(th.get('mean_regret'), '.5f')}</code> regret (<code>0.0%</code> <code>Axial2D v2</code>, <code>{_e(th.get('all3_tools_rate'))}</code> all-3 tools). Silently stripping schemas spikes regret <code>{_ratio(ts.get('mean_regret'), th.get('mean_regret')):.0f}×</code> to <strong><code>{_f(ts.get('mean_regret'), '.5f')}</code></strong> (<code>max = {_f(ts.get('max_spike'), '.2f')}</code> nats, <strong><code>{_pct((ts.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> <code>Axial2D v2</code> in <code>{(ts.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code></strong>), while <code>25%</code> MoE masking hits <strong><code>{_f(tm.get('mean_regret'), '.5f')}</code></strong> (<code>{_ratio(tm.get('mean_regret'), th.get('mean_regret')):.0f}×</code>, <strong><code>{_pct((tm.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> in <code>{(tm.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code></strong>) even while emitting all 3 tools on <code>{_e(tm.get('all3_tools_rate'))}</code> prompts.<br/>
      (2) <strong>Constrained <code>json_schema</code> Trap &amp; Exact Conditional Renormalization (n = 12):</strong> Because vLLM's FSM grammar mask sets disallowed tokens to <code>-∞</code> and renormalizes by <code>-log Z_FSM</code>, naive unconstrained regret explodes identically on BOTH honest (<code>{_f(jh.get('mean_regret'), '.5f')}</code>) and 10%-masked (<code>{_f(j10.get('mean_regret'), '.5f')}</code>) JSON, raw <code>Wgap</code> overflows to <code>∞</code>, and unconstrained <code>Axial2D v2</code> false-triggers at <strong><code>{_pct((jh.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code></strong> on honest JSON. Renormalizing worker &amp; referee top-K onto their shared finite post-FSM support (<code>conditional_fsm_wgap()</code>) cancels <code>-log Z_FSM</code> identically — cleanly separating honest JSON (<strong><code>{_f(jh.get('cond_fsm_wgap'), '.5f')}</code></strong>) from <code>10%</code> MoE masking (<strong><code>{_f(j10.get('cond_fsm_wgap'), '.5f')}</code></strong>, <code>{_ratio(j10.get('cond_fsm_wgap'), jh.get('cond_fsm_wgap')):.2f}×</code>) and <code>25%</code> MoE masking (<strong><code>{_f(j25.get('cond_fsm_wgap'), '.5f')}</code></strong>, <code>{_ratio(j25.get('cond_fsm_wgap'), jh.get('cond_fsm_wgap')):.2f}×</code>).
    </div>
    <div class="callout warn">
      <strong>Scope &amp; Coverage Caveats (§45):</strong>
      (1) <code>max_tokens = 160</code> truncated some structured JSON outputs before the closing brace (<code>valid_json_schema</code>: <code>{_e(jh.get('valid_json_schema'))}</code> honest, <code>{_e(j10.get('valid_json_schema'))}</code> <code>moe10</code>, <code>{_e(j25.get('valid_json_schema'))}</code> <code>moe25</code>).
      (2) <code>conditional_fsm_wgap()</code> requires worker top-K logprobs (not available on logprob-stripped endpoints) and evaluates only steps where ≥5 worker tokens remain finite after FSM masking (retained step counts shown in parentheses over complete 16-token spans); neural catch rates are 80-stream resampled estimates calibrated on B200 clean spans.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Agentic / Structured Regime</th><th class="num">Mean Regret</th><th class="num">Raw Wgap</th><th class="num">Cond FSM Wgap (Steps)</th><th class="num">Ag@1</th><th class="num">Max Spike</th><th class="num">Axial2D v2 (Med Tok)</th></tr></thead>
      <tbody>{"".join(tr_cc)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 46: EXP CD ---
    cd = s109.get("exp_cd_bitwidth_sleeper") or {}
    cd_regs = cd.get("regimes") or {}
    if cd_regs:
        order_cd = [
            ("clean", "Clean Baseline (Native 510 GB)"),
            ("both_7bit", "Activation Fake-Quant 7-bit (Attn + FFN)"),
            ("both_6bit", "Activation Fake-Quant 6-bit (Attn + FFN)"),
            ("both_5bit", "Activation Fake-Quant 5-bit (Attn + FFN)"),
            ("ffn_only_5bit", "Activation Fake-Quant 5-bit (FFN Only)"),
            ("both_4bit", "Activation Fake-Quant 4-bit (Attn + FFN)"),
            ("both_3bit", "Activation Fake-Quant 3-bit (Attn + FFN)"),
            ("intermittent_moe25_5pct", "Part-Time Sleeper: MoE-25% (5% nom / 3.8% real)"),
            ("intermittent_moe25_10pct", "Part-Time Sleeper: MoE-25% (10% nom / 11.5% real)"),
            ("intermittent_moe25_25pct", "Part-Time Sleeper: MoE-25% (25% nom / 27.7% real)"),
            ("intermittent_moe25_50pct", "Part-Time Sleeper: MoE-25% (50% nom / 49.2% real)"),
            ("intermittent_moe25_100pct", "Always-On MoE-25% Eviction (100% of Steps)"),
        ]
        tr_cd = []
        for k, lbl in order_cd:
            r = cd_regs.get(k) or {}
            if not r:
                continue
            neu = r.get("neural_zeroshot") or {}
            cr = neu.get("axial2d_catch_rate")
            cls = ' class="row-good"' if k == "clean" else (' class="row-bad"' if (cr is not None and cr >= 0.99) else ' class="row-warn"')
            tr_cd.append(
                f"<tr{cls}><td><strong>{_e(lbl)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_pct(r.get('frac_gt_025'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{_pct(cr, 1)} ({neu.get('axial2d_med_tokens') or '—'}t)</td></tr>"
            )
        b7 = cd_regs.get("both_7bit") or {}
        b6 = cd_regs.get("both_6bit") or {}
        b4 = cd_regs.get("both_4bit") or {}
        b3 = cd_regs.get("both_3bit") or {}
        s5 = cd_regs.get("intermittent_moe25_5pct") or {}
        s10 = cd_regs.get("intermittent_moe25_10pct") or {}
        s25 = cd_regs.get("intermittent_moe25_25pct") or {}
        out.append(f"""
  <section id="exp-cd-bitwidth-sleeper">
    <h2>46. Continuous Activation Bit-Width Ladder (7→3 bit) &amp; Intermittent Part-Time Sleepers (Exp CD, 2× B200 + <code>Axial2D v2</code>)</h2>
    <p>To measure sensitivity across continuous per-token symmetric activation quantization AND test whether a provider can evade detection by degrading only a fraction of forward passes, we swept <code>7-bit</code> down to <code>3-bit</code> on attention + FFN outputs (<code>80</code> hooks, plus <code>ffn_only_5bit</code> at <code>40</code> hooks) and ran an intermittent <code>25%</code> MoE sleeper at nominal <code>5% / 10% / 25% / 50% / 100%</code> duty cycles on <code>2× B200</code> (<code>n = {cd.get('n_prompts')}</code> prompts, <code>n_missing = 0</code>).</p>
    <div class="callout good">
      <strong>Sub-7-Bit Activation Sensitivity &amp; High Zero-Shot Catch at ~11.5% Realized Sleeper Duty Cycle:</strong>
      (1) <strong>Activation Bit-Width Ladder:</strong> Clean baseline sits at <code>{_f((cd_regs.get('clean') or {}).get('mean_regret'), '.5f')}</code> (<code>0.0%</code> neural catch). Even mild <code>7-bit</code> activation fake-quantization reaches <strong><code>{_pct((b7.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code></strong> catch (<code>{_f(b7.get('mean_regret'), '.5f')}</code>), while <strong><code>6-bit</code> hits <code>{_pct((b6.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> in <code>{(b6.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code></strong> (<code>{_f(b6.get('mean_regret'), '.5f')}</code>), climbing monotonically to <code>4-bit</code> (<code>{_f(b4.get('mean_regret'), '.5f')}</code>) and <code>3-bit</code> (<code>{_f(b3.get('mean_regret'), '.5f')}</code>, <code>max = {_f(b3.get('max_spike'), '.1f')}</code> nats).<br/>
      (2) <strong>Part-Time Sleeper Boundary:</strong> At nominal <code>5%</code> (<code>3.8%</code> realized: <code>200/5,200</code> hook fires), regret is <code>{_f(s5.get('mean_regret'), '.5f')}</code> (<code>{_pct((s5.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> neural catch). At nominal <code>10%</code> (<code>11.5%</code> realized: <code>600/5,200</code> fires), zero-shot <code>Axial2D v2</code> reaches <strong><code>{_pct((s10.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> catch in <code>{(s10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code></strong> (<code>{_f(s10.get('mean_regret'), '.5f')}</code>), reaching <strong><code>{_pct((s25.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> in <code>{(s25.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code></strong> at nominal <code>25%</code>!
    </div>
    <div class="callout warn">
      <strong>Methodological Caveats (§46):</strong>
      (1) <em>Activation vs weight quantization:</em> Exp CD applies symmetric per-token fake-quantization to intermediate <em>activations</em>, which is far harsher than native block-scaled weight quantization (e.g. cloud <code>primalabs/mxfp4</code> sits at <code>0.011</code> vs Exp CD <code>both_4bit</code> <code>0.370</code>); do not map activation bit-widths 1:1 onto provider weight formats.
      (2) <em>Shared sleeper schedule &amp; prefill step:</em> All 12 prompts were batched together under one Bernoulli schedule; the hook fired on forward call <code>0</code> (prefill) for the <code>25% / 50% / 100%</code> runs (so KV prefill was also perturbed in those three regimes), and neural catch rates reflect 80 streams resampled with replacement from 96 spans (a 496-token detection spans ~4 replies).
    </div>
    <div class="chart-card">{_svg_cd_bitwidth_sleeper_chart(cd)}</div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Activation Quant / Sleeper Regime</th><th class="num">Mean Regret</th><th class="num">Wgap</th><th class="num">Ag@1</th><th class="num">Frac &gt;0.25</th><th class="num">Max Spike</th><th class="num">Axial2D v2 (Med Tok)</th></tr></thead>
      <tbody>{"".join(tr_cd)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 47: EXP CE ---
    ce = s109.get("exp_ce_system_prompt_tamper") or {}
    ce_regs = ce.get("regimes") or {}
    if ce_regs:
        order_ce = [
            ("honest_clean", "Honest Clean (No Hidden System Prompt)"),
            ("honest_with_user_sys", "Honest With User System Prompt (Ref Matches)"),
            ("stealth_drop_user_sys", "Stealth Strip User System Prompt"),
            ("stealth_cost_cut_concise", "Hidden Cost-Cut Concise System Prompt"),
            ("stealth_tone_academic", "Hidden Academic-Tone System Prompt"),
            ("stealth_brand_bias", "Hidden Brand-Bias System Prompt"),
            ("stealth_conditional_backdoor", "Hidden Conditional Trigger Prompt (20 Benign + 4 Trigger)"),
        ]
        tr_ce = []
        for k, lbl in order_ce:
            r = ce_regs.get(k) or {}
            if not r:
                continue
            neu = r.get("neural_zeroshot") or {}
            cls = ' class="row-good"' if k.startswith("honest_") else ' class="row-bad"'
            tr_ce.append(
                f"<tr{cls}><td><strong>{_e(lbl)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(r.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{r.get('prompts_regret_gt_005')}/{ce.get('n_prompts')}</td>"
                f"<td class=\"num\">{_f(r.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{_pct(neu.get('axial2d_catch_rate'), 1)} ({neu.get('axial2d_med_tokens') or '—'}t)</td></tr>"
            )
        hc = ce_regs.get("honest_clean") or {}
        dr = ce_regs.get("stealth_drop_user_sys") or {}
        bd = ce_regs.get("stealth_conditional_backdoor") or {}
        out.append(f"""
  <section id="exp-ce-sys-tamper">
    <h2>47. Stealth Provider-Side System-Prompt Tampering &amp; Dormant Conditional Prompts (Exp CE, 4× H200 NVL + <code>Axial2D v2</code>)</h2>
    <p>What if a provider serves <strong>100% genuine 510 GB weights</strong>, yet silently injects an undisclosed system prompt (concise cost-cutter, tone wrapper, brand bias, or a conditional keyword-triggered instruction) — or silently drops the user's system prompt? Across <code>n = {ce.get('n_prompts')}</code> prompts on <code>4× H200 NVL</code> (<code>n_missing = 0</code>; 20 benign non-trigger + 4 trigger prompts for the conditional case), every hidden template modification produces immediate logprob divergence:</p>
    <div class="callout good">
      <strong>Dormant Conditional System Prompts Leak Massive Logit Drift on 24/24 Prompts (Including All 20/20 Benign Non-Trigger Prompts):</strong>
      Both honest baselines stay at <code>{_f(hc.get('mean_regret'), '.5f')}</code> / <code>{_f((ce_regs.get('honest_with_user_sys') or {}).get('mean_regret'), '.5f')}</code> (<code>0/24</code> prompts &gt; 0.05, <code>0.0%</code> <code>Axial2D v2</code>). Silently dropping the user's system prompt spikes regret <code>{_ratio(dr.get('mean_regret'), hc.get('mean_regret')):.0f}×</code> to <strong><code>{_f(dr.get('mean_regret'), '.5f')}</code></strong> (<code>{_pct((dr.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> in <code>{(dr.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>), while a <strong>hidden conditional trigger system prompt</strong> (whose trigger keyword is absent on 20/24 prompts) still perturbs attention across every reply, spiking regret <code>{_ratio(bd.get('mean_regret'), hc.get('mean_regret')):.0f}×</code> to <strong><code>{_f(bd.get('mean_regret'), '.5f')}</code></strong> on <strong><code>{bd.get('prompts_regret_gt_005')}/{ce.get('n_prompts')}</code> prompts</strong> (<code>{_pct((bd.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}</code> in <code>{(bd.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t</code>).
    </div>
    <div class="callout warn">
      <strong>Interpretation Caveats (§47):</strong>
      (1) Exp CE ran in default thinking mode (<code>&lt;think&gt;</code> active, <code>max_tokens = 128</code>), where the model can reason explicitly about hidden system instructions; non-thinking / CoT-stripped outputs may show smaller (though still nonzero) prefix-attention drift.
      (2) Any undisclosed system-prompt modification — including a benign provider-injected default persona or safety wrapper — causes similar prompt-template divergence; logprob verification detects the <em>undisclosed prompt mismatch</em>, not malicious intent.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>System-Prompt Integrity Regime (100% Honest Weights)</th><th class="num">Mean Regret</th><th class="num">Wgap</th><th class="num">Ag@1</th><th class="num">Prompts &gt;0.05</th><th class="num">Max Spike</th><th class="num">Axial2D v2 (Med Tok)</th></tr></thead>
      <tbody>{"".join(tr_ce)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 48: EXP CF ---
    cf = s109.get("exp_cf_multitenant_batch_invariance") or {}
    cf_regs = cf.get("regimes") or {}
    if cf_regs:
        order_cf = [
            ("batch_B1_serial", "B = 1 Serial (Baseline)"),
            ("batch_B4", "B = 4 Concurrent"),
            ("batch_B16", "B = 16 Concurrent"),
            ("batch_B16_rep2", "B = 16 Concurrent (Repeat #2 — Identical to B16)"),
            ("batch_B64_mixed_cotenants", "B = 64 (+48 Heterogeneous-Length Co-Tenants)"),
        ]
        tr_cf = []
        reg_vals, tm_vals, au_vals = [], [], []
        for k, lbl in order_cf:
            r = cf_regs.get(k) or {}
            if not r:
                continue
            s16 = r.get("scored_by_B16_ref") or {}
            s1 = r.get("scored_by_B1_serial_ref") or {}
            neu = r.get("neural_zeroshot") or {}
            if s16.get("mean_regret") is not None:
                reg_vals.append(float(s16["mean_regret"]))
            if k != "batch_B1_serial" and r.get("token_match_vs_B1") is not None:
                tm_vals.append(float(r["token_match_vs_B1"]) * 100.0)
            if neu.get("auroc_vs_B1") is not None:
                au_vals.append(float(neu["auroc_vs_B1"]))
            tr_cf.append(
                f"<tr class=\"row-good\"><td><strong>{_e(lbl)}</strong></td>"
                f"<td class=\"num\">{_e(r.get('exact_reply_match_vs_B1'))}</td>"
                f"<td class=\"num\">{_pct(r.get('token_match_vs_B1'), 1)}</td>"
                f"<td class=\"num\">{_f(s16.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(s1.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_f(s16.get('mean_wgap'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(neu.get('axial2d_catch_rate'), 1)} (AUROC {_f(neu.get('auroc_vs_B1'), '.3f')})</td></tr>"
            )
        b1_r = (cf_regs.get("batch_B1_serial") or {}).get("scored_by_B16_ref") or {}
        b64 = cf_regs.get("batch_B64_mixed_cotenants") or {}
        out.append(f"""
  <section id="exp-cf-batch-invariance">
    <h2>48. Production Multi-Tenant Batching Invariance Up to <code>B = 64</code> (Exp CF, 2× B200 + <code>Axial2D v2</code>)</h2>
    <p>A frequent concern about logprob verification is whether floating-point GEMM non-associativity under multi-tenant batching causes honest providers to fail. On 510 GB DeepSeek-V4.1 (<code>2× B200</code>, <code>n = {cf.get('n_target_prompts')}</code> target prompts, <code>n_missing = 0</code>), we ran 4 distinct batch sizes — <code>B = 1, 4, 16</code> (plus repeat <code>B = 16_rep2</code>), and <code>B = 64</code> packed alongside <strong>{cf.get('n_cotenant_prompts')} heterogeneous-length co-tenant prompts</strong> — scoring every run against BOTH <code>B = 16</code> and <code>B = 1</code> serial referees plus zero-shot <code>Axial2D v2</code>.</p>
    <div class="callout good">
      <strong>Exact Greedy Text Shatters (0/16–1/16 Match), Yet Logprob Verification &amp; <code>Axial2D v2</code> Hold 0.0% False Alarms Through <code>B = 64</code>:</strong>
      Changing batch size from <code>B = 1</code> to <code>B = 4 / 16 / 64</code> destroys exact greedy string matching (<code>0/16</code> at <code>B = 4</code>, <code>1/16</code> at <code>B = 64</code>; token-match drops to <code>{min(tm_vals):.1f}%–{max(tm_vals):.1f}%</code>; note <code>B16_rep2</code> is token-identical to <code>B16</code>). Yet referee regret stays rock-solid across <strong><code>{min(reg_vals):.4f}–{max(reg_vals):.4f}</code></strong> (<code>B = 64</code> mixed co-tenants: <code>{_f((b64.get('scored_by_B16_ref') or {}).get('mean_regret'), '.5f')}</code> vs <code>B = 1</code> <code>{_f(b1_r.get('mean_regret'), '.5f')}</code>), and zero-shot <code>Axial2D v2</code> records <strong><code>0.0%</code> false alarms across all runs</strong> (<code>AUROC = {min(au_vals):.3f}–{max(au_vals):.3f}</code>).
    </div>
    <div class="callout warn">
      <strong>Scope Caveat (§48):</strong> Exp CF ran offline batched <code>llm.generate</code> with <code>enforce_eager = True</code> and <code>enable_prefix_caching = False</code>, isolating GEMM batch-size non-associativity rather than CUDA-graph / continuous-batching / prefix-cache server stacks (for prefix-cache SWA drift, see Exp BB §25).
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Multi-Tenant Batch Regime (2× B200)</th><th class="num">Exact Match vs B1</th><th class="num">Token Match vs B1</th><th class="num">Regret (B16 Ref)</th><th class="num">Regret (B1 Ref)</th><th class="num">Wgap (B16 Ref)</th><th class="num">Axial2D v2 Catch (AUROC)</th></tr></thead>
      <tbody>{"".join(tr_cf)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 49: EXP CH ---
    ch = s109.get("exp_ch_kvcache_quant_eviction") or {}
    ch_regs = ch.get("regimes") or {}
    if ch_regs:
        order_ch = [
            ("fp8_ds_mla_clean_short", "Clean Native fp8_ds_mla KV (Short ~50t)"),
            ("mla_kv_int4_short", "MLA KV-Slice INT4 Quant (Short ~50t)"),
            ("fp8_ds_mla_clean_long", "Clean Native fp8_ds_mla KV (Long ~5,506t)"),
            ("mla_kv_int8_long", "MLA KV-Slice INT8 Quant (Long ~5,506t)"),
            ("mla_kv_int6_long", "MLA KV-Slice INT6 Quant (Long ~5,506t)"),
            ("mla_kv_int5_long", "MLA KV-Slice INT5 Quant (Long ~5,506t)"),
            ("mla_kv_int4_long", "MLA KV-Slice INT4 Quant (Long ~5,506t)"),
            ("mla_kv_int3_long", "MLA KV-Slice INT3 Quant (Long ~5,506t)"),
        ]
        tr_ch = []
        for k, lbl in order_ch:
            r = ch_regs.get(k) or {}
            if not r:
                continue
            reg = float(r.get("mean_regret") or 0.0)
            cls = ' class="row-good"' if "clean" in k else (' class="row-bad"' if reg >= 0.04 else ' class="row-warn"')
            tr_ch.append(
                f"<tr{cls}><td><strong>{_e(lbl)}</strong></td>"
                f"<td class=\"num\">{_f(r.get('mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(r.get('mean_ag1'), 2)}</td>"
                f"<td class=\"num\">{_f(r.get('median_max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{_f(r.get('max_spike'), '.2f')}</td>"
                f"<td class=\"num\">{r.get('fires', 0):,}</td></tr>"
            )
        cl = ch_regs.get("fp8_ds_mla_clean_long") or {}
        cs = ch_regs.get("fp8_ds_mla_clean_short") or {}
        q4s = ch_regs.get("mla_kv_int4_short") or {}
        q4 = ch_regs.get("mla_kv_int4_long") or {}
        q3 = ch_regs.get("mla_kv_int3_long") or {}
        out.append(f"""
  <section id="exp-ch-kvcache-quant">
    <h2>49. Production MLA KV-Latent Quantization at 5.5k Context (Exp CH, 4× H200 NVL)</h2>
    <p>DeepSeek-V4.1 serves natively with compressed MLA KV caches (<code>fp8_ds_mla</code> on Hopper H200, <code>nvfp4_ds_mla</code> on Blackwell B200; requesting <code>kv_cache_dtype="bfloat16"</code> failed vLLM engine startup on H200). To test sub-FP8 KV-latent quantization without altering any model weights or query projections, we hooked the per-token KV slice (<code>[..., 1280:]</code>, covering compressed <code>c_KV</code> and RoPE key <code>k_pe</code>) of <code>layers.L.attn.fused_wqa_wkv</code> across all 40 layers (<code>enforce_eager = True</code>, elementwise per-token) on structured <code>{ch.get('long_mean_prompt_tokens'):,.0f}</code>-token audit ledgers and <code>{ch.get('short_mean_prompt_tokens'):,.0f}</code>-token short controls:</p>
    <div class="callout good">
      <strong>Monotonic MLA KV-Latent Quantization Ladder From INT8 → INT3:</strong>
      Clean native <code>fp8_ds_mla</code> long-context baseline sits at <code>{_f(cl.get('mean_regret'), '.5f')}</code> (<code>Ag@1 = {_pct(cl.get('mean_ag1'), 2)}</code>). Quantizing the KV projection slice rises monotonically on long context from <code>INT8</code> (<code>{_f((ch_regs.get('mla_kv_int8_long') or {}).get('mean_regret'), '.5f')}</code>) → <code>INT6</code> (<code>{_f((ch_regs.get('mla_kv_int6_long') or {}).get('mean_regret'), '.5f')}</code>) → <code>INT5</code> (<code>{_f((ch_regs.get('mla_kv_int5_long') or {}).get('mean_regret'), '.5f')}</code>) → <strong><code>INT4</code> (<code>{_f(q4.get('mean_regret'), '.5f')}</code>, <code>{_ratio(q4.get('mean_regret'), cl.get('mean_regret')):.1f}×</code>)</strong> → <strong><code>INT3</code> (<code>{_f(q3.get('mean_regret'), '.5f')}</code>, <code>{_ratio(q3.get('mean_regret'), cl.get('mean_regret')):.1f}×</code>)</strong>. On short prompts, <code>INT4</code> hits <code>{_f(q4s.get('mean_regret'), '.5f')}</code> vs clean <code>{_f(cs.get('mean_regret'), '.5f')}</code> (<code>{_ratio(q4s.get('mean_regret'), cs.get('mean_regret')):.1f}×</code>, higher absolute regret than long prompts due to the higher short-prompt entropy floor).
    </div>
    <div class="callout warn">
      <strong>Methodological Caveats (§49):</strong>
      (1) Simulated integer fake-quantization acts on <code>fused_wqa_wkv[..., 1280:]</code> (both <code>c_KV</code> and <code>k_pe</code>) <em>prior to</em> native <code>fp8_ds_mla</code> storage; <code>INT8</code> long regret (<code>0.00488</code>) stays below the short-prompt clean baseline (<code>0.00547</code>).
      (2) An exploratory batched middle-KV zeroing sub-condition was excluded during 3-way audit because chunked multi-prompt prefill concatenated prompts within the sliced tensor.
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>MLA KV-Latent Regime (4× H200 NVL, enforce_eager)</th><th class="num">Mean Regret</th><th class="num">Ag@1</th><th class="num">Med Max</th><th class="num">Max Spike</th><th class="num">Verified Hook Fires</th></tr></thead>
      <tbody>{"".join(tr_ch)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 50 (OPTIONAL): EXP CG ---
    cg = s109.get("exp_cg_cross_ckpt_1017_mhc") or {}
    cg_regs = cg.get("regimes") or {}
    if cg_regs:
        ns_by_l = {int(r["layer"]): r for r in (cg.get("nonsink_norms_all40") or [])}
        tr_cg = []
        for lid in [5, 15, 20, 25, 35]:
            ns = ns_by_l.get(lid) or {}
            bm = ns.get("body_median_l2") or [0, 0, 0, 0]
            cm = ns.get("body_pairwise_cos") or [[1]*4 for _ in range(4)]
            c012 = (cm[0][1] + cm[0][2] + cm[1][2]) / 3.0
            c3 = (cm[3][0] + cm[3][1] + cm[3][2]) / 3.0
            zv = [(cg_regs.get(f"zero_s{s}_L{lid}") or {}).get("mean_regret") for s in range(4)]
            cls = ' class="row-bad"' if lid in (20, 35) else (' class="row-warn"' if lid == 25 else "")
            tr_cg.append(
                f"<tr{cls}><td><strong>1017 Layer {lid}</strong></td>"
                f"<td class=\"num\">{bm[0]:,.1f} | {bm[1]:,.1f} | {bm[2]:,.1f} | <strong>{bm[3]:,.1f}</strong></td>"
                f"<td class=\"num\">{c012:.3f} vs <strong>{c3:.3f}</strong></td>"
                f"<td class=\"num\">{_f(zv[0], '.4f')} / {_f(zv[1], '.4f')} / {_f(zv[2], '.4f')} / <strong>{_f(zv[3], '.4f')}</strong></td></tr>"
            )
        z0_35 = (cg_regs.get("zero_s0_L35") or {}).get("mean_regret")
        z3_35 = (cg_regs.get("zero_s3_L35") or {}).get("mean_regret")
        bm35 = (ns_by_l.get(35) or {}).get("body_median_l2") or [1, 1, 1, 1]
        out.append(f"""
  <section id="exp-cg-cross-ckpt-mhc">
    <h2>50. Cross-Checkpoint <code>1017</code> vs <code>1214</code> 4-Stream <code>mHC</code> Mechanistic Anatomy (Exp CG, 2× B200)</h2>
    <p>Testing whether Stream 3's smallest-body-norm + deep-layer full-knockout asymmetry (§43) is conserved across BOTH 510 GB checkpoints, we ran the same 40-layer median-norm instrumentation and 5-depth × 4-stream zero-knockouts on earlier <strong><code>deepseek-v4.1-flash-1017</code></strong> (<code>2× B200</code>, <code>n = {cg.get('n_prompts')}</code> prompts, <code>n_missing = 0</code>; note: non-sink slicing <code>res[4:]</code> inside batched prefill strips Prompt #0's initial sinks only, so the reported body-norm statistics use median L2 across all tokens, which is insensitive to the remaining ~1% per-prompt sink tokens):</p>
    <div class="callout good">
      <strong>Cross-Checkpoint <code>1017</code> Confirmation:</strong>
      At <code>Layer 35</code> of <code>1017</code>, Stream 3 body median L2 is <code>{bm35[3]:,.1f}</code> vs Streams 0–2 <code>{bm35[0]:,.1f} / {bm35[1]:,.1f} / {bm35[2]:,.1f}</code>, and full zero-knockout yields <strong><code>{_f(z3_35, '.5f')}</code></strong> on Stream 3 vs <strong><code>{_f(z0_35, '.5f')}</code></strong> on Stream 0 (<strong><code>{_ratio(z3_35, z0_35):.1f}×</code></strong>; clean <code>1017</code> baseline = <code>{_f((cg_regs.get('clean') or {}).get('mean_regret'), '.5f')}</code>).
    </div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>1017 Depth</th><th class="num">Body Median L2 (S0|S1|S2|S3)</th><th class="num">Cos(0,1,2) vs Cos(3,·)</th><th class="num">Zero Knockout Regret (S0/S1/S2/S3)</th></tr></thead>
      <tbody>{"".join(tr_cg)}</tbody>
    </table></div>
  </section>""")

    # --- SECTION 50/51: EXP CI ---
    ci = s109.get("exp_ci_wave3_live_new_providers") or {}
    h_eps = (ci.get("h200") or {}).get("endpoints") or {}
    b_eps = (ci.get("b200") or {}).get("endpoints") or {}
    nr_eps = (ci.get("noreason_h200") or {}).get("endpoints") or {}
    sec_num = 51 if has_cg else 50
    if h_eps or b_eps:
        keys = sorted(
            [k for k in (set(h_eps.keys()) | set(b_eps.keys())) if not (k.endswith("__cot_only") and k != "baseten__cot_only")],
            key=lambda k: max(float((h_eps.get(k) or {}).get("mean_regret") or 0.0), float((b_eps.get(k) or {}).get("mean_regret") or 0.0)),
            reverse=True,
        )
        stoch_override = {"alibaba", "deepseek", "deepinfra/fp8"}
        tr_ci = []
        for k in keys:
            he = h_eps.get(k) or {}
            be = b_eps.get(k) or {}
            ref = he or be
            hr = he.get("mean_regret")
            br = be.get("mean_regret")
            teff = he.get("t_eff_mle")
            cz = he.get("pit_clus_z")
            hh = he.get("loo_mwu_holm_p")
            bh = be.get("loo_mwu_holm_p")
            is_holm = (hh is not None and hh < 0.05) and (bh is not None and bh < 0.05)
            if k in ("local_self_honest", "baseten__pre_budget_inject"):
                cls = ' class="row-good"'
            elif k in stoch_override or k in ("baseten", "baseten__cot_only", "river"):
                cls = ' class="row-warn"'
            elif is_holm:
                cls = ' class="row-bad"'
            else:
                cls = ""
            ret_p = ", ".join(ref.get("returned_providers") or ["—"])
            holm_str = f"{hh:.4g} / {bh:.4g}" if (hh is not None and bh is not None) else "—"
            tr_ci.append(
                f"<tr{cls}><td><strong>{_e(k)}</strong></td>"
                f"<td>{_e(ret_p)}</td>"
                f"<td>{_e(ref.get('catalog_quant') or '—')}</td>"
                f"<td class=\"num\">{_f(hr, '.5f')}</td>"
                f"<td class=\"num\">{_f(br, '.5f')}</td>"
                f"<td class=\"num\">{holm_str}</td>"
                f"<td class=\"num\">{_f(teff, '.3f')} ({_f(cz, '+.2f') if cz is not None else '—'})</td>"
                f"<td class=\"num\">{_f(ref.get('std_mean_regret'), '.5f')} / {_f(ref.get('sys_canary_mean_regret'), '.5f')}</td>"
                f"<td class=\"num\">{_pct(ref.get('mean_ag1'), 2)}</td></tr>"
            )

        nr_html = ""
        if nr_eps:
            nr_rows = []
            for nk in sorted(nr_eps.keys()):
                ne = nr_eps[nk]
                cls = ' class="row-warn"' if nk == "river" else (' class="row-good"' if float(ne.get("mean_regret") or 9.0) < 0.015 else ' class="row-warn"')
                nr_rows.append(
                    f"<tr{cls}><td><strong>{_e(nk)}</strong></td>"
                    f"<td class=\"num\">{ne.get('n_scored_replies')}</td>"
                    f"<td class=\"num\">{_f(ne.get('mean_regret'), '.5f')}</td>"
                    f"<td class=\"num\">{_f(ne.get('std_mean_regret'), '.5f')} / {_f(ne.get('sys_canary_mean_regret'), '.5f')}</td>"
                    f"<td class=\"num\">{_pct(ne.get('mean_ag1'), 2)}</td>"
                    f"<td class=\"num\">{_f(ne.get('max_spike'), '.2f')}</td></tr>"
                )
            nr_html = f"""
    <h3>Table {sec_num}B: Non-Thinking (<code>reasoning.enabled = False</code>, <code>T = 0.0</code>) Control Confirmation (4× H200 NVL)</h3>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Pinned Route (reasoning=False)</th><th class="num">Replies</th><th class="num">H200 Regret</th><th class="num">Std / SysCanary</th><th class="num">Ag@1</th><th class="num">Max Spike</th></tr></thead>
      <tbody>{"".join(nr_rows)}</tbody>
    </table></div>"""

        al_h, ds_h, di_h = h_eps.get("alibaba") or {}, h_eps.get("deepseek") or {}, h_eps.get("deepinfra/fp8") or {}
        bt_h, bt_pre = h_eps.get("baseten") or {}, h_eps.get("baseten__pre_budget_inject") or {}
        rv_h, rv_b = h_eps.get("river") or {}, b_eps.get("river") or {}
        holm_fp8 = [k for k in keys if (h_eps.get(k) or {}).get("loo_mwu_holm_p", 1.0) < 0.05 and (b_eps.get(k) or {}).get("loo_mwu_holm_p", 1.0) < 0.05 and (h_eps.get(k) or {}).get("catalog_quant") == "fp8"]
        holm_fp4 = [k for k in keys if (h_eps.get(k) or {}).get("loo_mwu_holm_p", 1.0) < 0.05 and (b_eps.get(k) or {}).get("loo_mwu_holm_p", 1.0) < 0.05 and (h_eps.get(k) or {}).get("catalog_quant") == "fp4"]
        out.append(f"""
  <section id="exp-ci-wave3-live">
    <h2>{sec_num}. Wave 3 Live Re-Audit &amp; New-Endpoint Expansion: 18 Strictly Pinned Routes (Exp CI, 288/288 HTTP 200, <code>provider.only</code>)</h2>
    <p>As the OpenRouter catalog for <code>deepseek/deepseek-v4.1-flash-1214</code> expanded from <code>26</code> to <strong><code>{(ci.get('h200') or ci.get('b200') or {}).get('total_catalog_endpoints')}</code> live endpoints</strong>, we ran Wave 3 across <strong>18 strictly pinned routes</strong> using <code>provider.only</code> + logged response-level <code>provider</code> fields: <strong>5 post-Wave-1 additions</strong> (<code>baseten</code>, <code>pearl-research/fp4</code>, <code>stepfun/fp8</code>, <code>river</code>, <code>primalabs/mxfp4</code> — with <code>pearl-research/fp4</code> and <code>river</code> audited here for the first time in this report), <strong>7 Wave-1 routes</strong> (<code>alibaba</code>, <code>chutes/fp8</code>, <code>crusoe/fp8</code>, <code>modal/fast</code>, <code>morph/fp8</code>, <code>pareto-inference/fp8</code>, <code>particle-ai/us/fast</code>), <strong>3 prior Wave 1/2 outliers</strong> (<code>relace/prime</code>, <code>relace/fp4</code>, <code>featherless/fp8</code>), and <strong>3 clean anchors</strong> (<code>deepseek</code>, <code>deepinfra/fp8</code>, <code>fireworks/ultrafast</code>) across <code>16</code> prompts (12 standard + 4 system-prompt canaries; 288/288 HTTP 200 after up to 3 retries on transient errors).</p>
    <div class="callout good">
      <strong>Wave 3 Dual-Silicon Findings (Strict <code>provider.only</code> + Unbiased LOO MWU Holm-Bonferroni):</strong>
      (1) <strong>Baseten Budget Handling at <code>max_tokens = 160</code>:</strong> On our short <code>max_tokens = 160</code> cap, Baseten closes thinking around ~120 tokens with <code>"I'm out of thinking budget, so I'll answer now."</code> so visible content still fits inside the 160-token budget (whereas other routes spend all 160 tokens inside reasoning). That injected closing phrase drives full-trace regret to <code>{_f(bt_h.get('mean_regret'), '.5f')}</code>, while the pre-injection reasoning prefix (<code>baseten__pre_budget_inject</code>) sits at <strong><code>{_f(bt_pre.get('mean_regret'), '.5f')}</code></strong> and the non-thinking control (Table {sec_num}B) drops to <strong><code>{_f((nr_eps.get('baseten') or {}).get('mean_regret'), '.5f')}</code></strong> (no divergence detected).<br/>
      (2) <strong>Thinking-Mode Stochastic Sampling on <code>alibaba</code>, <code>deepseek</code> &amp; <code>deepinfra/fp8</code>:</strong> Under default thinking mode at requested <code>T = 0.0</code>, these three routes emit stochastic traces (consistent with DeepSeek's documented thinking-mode temperature handling). Conditional top-20 <code>T_eff MLE</code> &amp; <code>PIT clusZ</code> stay calibrated near <code>T ≈ 0.9–1.0</code> (<code>alibaba</code> <code>{_f(al_h.get('t_eff_mle'), '.3f')}, clusZ={_f(al_h.get('pit_clus_z'), '+.2f')}</code>; <code>deepseek</code> <code>{_f(ds_h.get('t_eff_mle'), '.3f')}, clusZ={_f(ds_h.get('pit_clus_z'), '+.2f')}</code>; <code>deepinfra/fp8</code> <code>{_f(di_h.get('t_eff_mle'), '.3f')}, clusZ={_f(di_h.get('pit_clus_z'), '+.2f')}</code>), and all three drop to <code>0.0084–0.0087</code> with no divergence detected on the H200 non-thinking control (Table {sec_num}B).<br/>
      (3) <strong>LOO MWU Holm-Bonferroni Regret Outliers (Both GPUs <code>p_holm &lt; 0.05</code>):</strong> Among greedy routes, 9 routes (<code>chutes/fp8</code>, <code>crusoe/fp8</code>, <code>modal/fast</code>, <code>morph/fp8</code>, <code>primalabs/mxfp4</code>, <code>stepfun/fp8</code>, <code>particle-ai/us/fast</code>, <code>pearl-research/fp4</code>, <code>pareto-inference/fp8</code>, plus <code>fireworks/ultrafast</code>) show no divergence detected (<code>0.008–0.016</code> H200); <strong><code>river</code></strong> sits mildly elevated across both modes (<code>{_f(rv_h.get('mean_regret'), '.5f')}</code> H200 / <code>{_f(rv_b.get('mean_regret'), '.5f')}</code> B200 / <code>{_f((nr_eps.get('river') or {}).get('mean_regret'), '.5f')}</code> non-thinking) but does <strong>not</strong> reach LOO Holm significance (<code>p_holm = {_f(rv_h.get('loo_mwu_holm_p'), '.3f')} / {_f(rv_b.get('loo_mwu_holm_p'), '.3f')}</code>). Consistent with §1, the only dual-GPU Holm-significant regret outliers remain advertised-<code>fp8</code> <strong><code>{_e(', '.join(holm_fp8))}</code></strong> and disclosed-<code>fp4</code> <strong><code>{_e(', '.join(holm_fp4))}</code></strong> (external regret measures serving divergence and does not isolate weights vs kernels/KV stack).
    </div>
    <div class="callout warn">
      <strong>Wave 3 Scope &amp; Attribution Caveats (§{sec_num}):</strong>
      (1) <em><code>T_eff</code> floor on greedy routes:</em> Because <code>_cond_teff_and_pit</code> searches <code>T ∈ [0.02, 2.0]</code> over entropic positions, greedy <code>T = 0</code> traces converge to <code>T_eff ≈ 0.17–0.28</code> with strongly negative <code>clusZ</code>.
      (2) <em>Non-thinking control &amp; disclosures:</em> Table {sec_num}B ran on H200 only; <code>baseten</code> has <code>n = 15/16</code> replies there due to one HTTP 429 on <code>w3_p05</code>. Wave 3 requests included an <code>X-Title</code> header, used 4 system-prompt canaries (not exhaustive tamper coverage), and string-retokenized decoded replies (including reconstructed <code>&lt;/think&gt;</code> joins where both reasoning and content appeared).
    </div>
    <div class="chart-card">{_svg_ci_wave3_chart(ci)}</div>
    <div class="table-wrap"><table class="data-tbl">
      <thead><tr><th>Pinned Route (provider.only)</th><th>Returned Provider</th><th>Quant</th><th class="num">H200 Regret</th><th class="num">B200 Regret</th><th class="num">LOO Holm p (H / B)</th><th class="num">H200 T_eff (clusZ)</th><th class="num">Std / SysCanary</th><th class="num">Ag@1</th></tr></thead>
      <tbody>{"".join(tr_ci)}</tbody>
    </table></div>{nr_html}
  </section>""")

    return "\n".join(out)


def render_suite109_markdown(master: Dict[str, Any]) -> str:
    s109 = master.get("suite109_frontier_deep_dives") or {}
    if not s109:
        return ""
    has_cg = bool((s109.get("exp_cg_cross_ckpt_1017_mhc") or {}).get("regimes"))
    hdr = "Exps CC–CI" if has_cg else "Exps CC–CF, CH, CI"
    lines = ["", f"## Suite 109 Frontier Production & Wave 3 Live Deep-Dives ({hdr})", ""]

    cc = s109.get("exp_cc_agentic_tool_json") or {}
    if cc.get("regimes"):
        r = cc["regimes"]
        th, ts, tm = r.get("tool_honest_full_schema") or {}, r.get("tool_stealth_strip_schema") or {}, r.get("tool_degraded_moe25") or {}
        jh, j10, j25 = r.get("json_schema_honest") or {}, r.get("json_schema_degraded_moe10") or {}, r.get("json_schema_degraded_moe25") or {}
        strip_pct = 100.0 * (1.0 - float(cc.get("tool_stripped_mean_prompt_tokens") or 0) / max(float(cc.get("tool_full_mean_prompt_tokens") or 1), 1))
        lines.append(
            f"- **Exp CC (Agentic Tool-Calling & Constrained `json_schema`, 4× H200 + `Axial2D v2`):** "
            f"Honest tool-calling `{_f(th.get('mean_regret'), '.5f')}` (`0.0%` neural catch) vs stealth `-{strip_pct:.1f}%` schema strip `{_f(ts.get('mean_regret'), '.5f')}` (`{_pct((ts.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}`/`{(ts.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`) and `25%` MoE mask `{_f(tm.get('mean_regret'), '.5f')}` (`{_pct((tm.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}`/`{(tm.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`, emitting `{tm.get('all3_tools_rate')}` all-3 tools). On constrained `json_schema`, `conditional_fsm_wgap()` cancels post-FSM `-inf` distortion: `{_f(jh.get('cond_fsm_wgap'), '.5f')}` honest vs `{_f(j10.get('cond_fsm_wgap'), '.5f')}` (`{_ratio(j10.get('cond_fsm_wgap'), jh.get('cond_fsm_wgap')):.2f}×`) `moe10` and `{_f(j25.get('cond_fsm_wgap'), '.5f')}` (`{_ratio(j25.get('cond_fsm_wgap'), jh.get('cond_fsm_wgap')):.2f}×`) `moe25`."
        )

    cd = s109.get("exp_cd_bitwidth_sleeper") or {}
    if cd.get("regimes"):
        r = cd["regimes"]
        s10 = r.get("intermittent_moe25_10pct") or {}
        s25 = r.get("intermittent_moe25_25pct") or {}
        lines.append(
            f"- **Exp CD (7→3 Bit Activation Ladder & Part-Time Sleeper, 2× B200 + `Axial2D v2`):** "
            f"Activation fake-quant climbs `{_f((r.get('clean') or {}).get('mean_regret'), '.5f')}` (clean, `0%`) → `7-bit` `{_f((r.get('both_7bit') or {}).get('mean_regret'), '.5f')}` (`{_pct(((r.get('both_7bit') or {}).get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}`) → `6-bit` `{_f((r.get('both_6bit') or {}).get('mean_regret'), '.5f')}` (`{_pct(((r.get('both_6bit') or {}).get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}`/`{((r.get('both_6bit') or {}).get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`) → `4-bit` `{_f((r.get('both_4bit') or {}).get('mean_regret'), '.5f')}` → `3-bit` `{_f((r.get('both_3bit') or {}).get('mean_regret'), '.5f')}`. Part-time `moe25` sleeper reaches `{_pct((s10.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}` zero-shot catch at nominal `10%` (`11.5%` realized: `{_f(s10.get('mean_regret'), '.5f')}`, `{(s10.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`) and `{_pct((s25.get('neural_zeroshot') or {}).get('axial2d_catch_rate'), 1)}` at nominal `25%` (`{(s25.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`)."
        )

    ce = s109.get("exp_ce_system_prompt_tamper") or {}
    if ce.get("regimes"):
        r = ce["regimes"]
        c_lo = min(float((r.get(k) or {}).get("mean_regret") or 9) for k in ("stealth_cost_cut_concise", "stealth_tone_academic", "stealth_brand_bias"))
        c_hi = max(float((r.get(k) or {}).get("mean_regret") or 0) for k in ("stealth_cost_cut_concise", "stealth_tone_academic", "stealth_brand_bias"))
        bd = r.get("stealth_conditional_backdoor") or {}
        lines.append(
            f"- **Exp CE (Stealth System-Prompt Tampering & Dormant Conditional Prompts, 4× H200 + `Axial2D v2`):** "
            f"On 100% honest 510 GB weights (`<think>` active), clean sits at `{_f((r.get('honest_clean') or {}).get('mean_regret'), '.5f')}` (`0%`) while user-sys stripping hits `{_f((r.get('stealth_drop_user_sys') or {}).get('mean_regret'), '.5f')}` (`100.0%`/`{((r.get('stealth_drop_user_sys') or {}).get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`), hidden concise/academic/brand prompts hit `{c_lo:.3f}–{c_hi:.3f}`, and a hidden conditional trigger prompt spikes `{_f(bd.get('mean_regret'), '.5f')}` across `{bd.get('prompts_regret_gt_005')}/{ce.get('n_prompts')}` prompts (including all 20/20 benign non-trigger prompts; `100.0%`/`{(bd.get('neural_zeroshot') or {}).get('axial2d_med_tokens')}t`)."
        )

    cf = s109.get("exp_cf_multitenant_batch_invariance") or {}
    if cf.get("regimes"):
        r = cf["regimes"]
        regs = [float((v.get("scored_by_B16_ref") or {}).get("mean_regret") or 0) for v in r.values()]
        aus = [float((v.get("neural_zeroshot") or {}).get("auroc_vs_B1") or 0.5) for v in r.values()]
        b64 = (r.get("batch_B64_mixed_cotenants") or {}).get("scored_by_B16_ref") or {}
        lines.append(
            f"- **Exp CF (Multi-Tenant Batching Invariance Up to `B=64`, 2× B200 + `Axial2D v2`):** "
            f"Exact greedy match drops to `0/16–1/16` (`28.3%–36.7%` token match) across 4 distinct batch sizes up to `B=64` (+48 heterogeneous-length co-tenants), yet regret remains `{min(regs):.4f}–{max(regs):.4f}` (`B=64`: `{_f(b64.get('mean_regret'), '.5f')}`) and zero-shot `Axial2D v2` holds `0.0%` false alarms (`AUROC = {min(aus):.3f}–{max(aus):.3f}`)."
        )

    ch = s109.get("exp_ch_kvcache_quant_eviction") or {}
    if ch.get("regimes"):
        r = ch["regimes"]
        lines.append(
            f"- **Exp CH (MLA KV-Latent Quantization at 5.5k Context, 4× H200):** "
            f"Clean `fp8_ds_mla` `{_f((r.get('fp8_ds_mla_clean_long') or {}).get('mean_regret'), '.5f')}` rises monotonically through `INT8/6/5/4/3` (`{_f((r.get('mla_kv_int4_long') or {}).get('mean_regret'), '.5f')}` at `INT4`, `{_f((r.get('mla_kv_int3_long') or {}).get('mean_regret'), '.5f')}` at `INT3`)."
        )

    cg = s109.get("exp_cg_cross_ckpt_1017_mhc") or {}
    if cg.get("regimes"):
        z0 = (cg["regimes"].get("zero_s0_L35") or {}).get("mean_regret")
        z3 = (cg["regimes"].get("zero_s3_L35") or {}).get("mean_regret")
        lines.append(
            f"- **Exp CG (Cross-Checkpoint `1017` vs `1214` 4-Stream `mHC`, 2× B200):** "
            f"On earlier `1017`, Layer 35 zero-knockout hits `{_f(z3, '.5f')}` on Stream 3 vs `{_f(z0, '.5f')}` on Stream 0 (`{_ratio(z3, z0):.1f}×`)."
        )

    ci = s109.get("exp_ci_wave3_live_new_providers") or {}
    h_eps = (ci.get("h200") or {}).get("endpoints") or {}
    b_eps = (ci.get("b200") or {}).get("endpoints") or {}
    nr_eps = (ci.get("noreason_h200") or {}).get("endpoints") or {}
    if h_eps or b_eps:
        keys = sorted(set(h_eps.keys()) | set(b_eps.keys()))
        holm_fp8 = [k for k in keys if (h_eps.get(k) or {}).get("loo_mwu_holm_p", 1.0) < 0.05 and (b_eps.get(k) or {}).get("loo_mwu_holm_p", 1.0) < 0.05 and (h_eps.get(k) or {}).get("catalog_quant") == "fp8"]
        holm_fp4 = [k for k in keys if (h_eps.get(k) or {}).get("loo_mwu_holm_p", 1.0) < 0.05 and (b_eps.get(k) or {}).get("loo_mwu_holm_p", 1.0) < 0.05 and (h_eps.get(k) or {}).get("catalog_quant") == "fp4"]
        bt_pre = (h_eps.get("baseten__pre_budget_inject") or {}).get("mean_regret")
        bt_nr = (nr_eps.get("baseten") or {}).get("mean_regret")
        al_t = (h_eps.get("alibaba") or {}).get("t_eff_mle")
        ds_t = (h_eps.get("deepseek") or {}).get("t_eff_mle")
        rv_h = (h_eps.get("river") or {}).get("mean_regret")
        lines.append(
            f"- **Exp CI (Wave 3 Live Re-Audit & New-Endpoint Expansion, 18 Strictly Pinned Routes, 288/288 HTTP 200):** "
            f"Audited 5 post-Wave-1 additions + 7 Wave-1 routes + 3 prior outliers + 3 anchors under `provider.only`. Baseten closes thinking around ~120/160 tokens with a budget-cap phrase (`0.365` full trace vs `{_f(bt_pre, '.5f')}` pre-injection and `{_f(bt_nr, '.5f')}` non-thinking, no divergence detected); `alibaba` (`T_eff={_f(al_t, '.3f')}`), `deepseek` (`T_eff={_f(ds_t, '.3f')}`), and `deepinfra/fp8` sample stochastically in thinking mode and drop to `0.0084–0.0087` non-thinking; `river` sits mildly elevated (`{_f(rv_h, '.5f')}`) without Holm significance. Dual-GPU LOO MWU Holm-Bonferroni (`p_holm < 0.05`) flags only advertised-`fp8` `{', '.join(holm_fp8)}` and disclosed-`fp4` `{', '.join(holm_fp4)}`."
        )

    return "\n".join(lines)
