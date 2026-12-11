"""Zero-dependency standalone interactive HTML generator for Live Endpoint Audits (`llmverify/live_html.py`).

Generates:
  - `render_suite_html(report)` — single-model interactive Probe Matrix & Incident Scorecard
  - `render_live_hub_html(reports, zoan_nav=False)` — multi-model Live Audit Hub with:
      * Per-model tabs (Tier C Local Referee vs Tier A+B Referee-Free badges)
      * Aggregated Cross-Model Provider Scorecard tab ("Providers Rollup")
      * Filter chips (All / FAIL / WARN / PASS) + instant search
      * Probe-by-probe matrix with click-to-inspect reproducible failing receipts
      * Shared-backend clusters & full epistemic Probe Catalog reference
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .suite import PROBE_CATALOG


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _safe_json_for_script(obj: Any) -> str:
    return (
        json.dumps(obj, separators=(",", ":"), default=str)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


_ZOAN_NAV = """<header class="lv-top"><nav>
  <a class="home" href="/">zoan.space</a>
  <a href="./"><span class="long">LLM Verification</span><span class="short">Overview</span></a>
  <a href="results.html"><span class="long">Results</span><span class="short">Results</span></a>
  <a href="case-studies.html"><span class="long">Case studies</span><span class="short">Cases</span></a>
  <a href="venice.html"><span class="long">Venice Audit</span><span class="short">Venice</span></a>
  <a href="real-silicon.html"><span class="long">Real-Silicon</span><span class="short">Silicon</span></a>
  <a href="neural-verifier.html"><span class="long">Neural Verifier</span><span class="short">Neural</span></a>
  <a href="scorecard.html"><span class="long">Scorecard</span><span class="short">Scorecard</span></a>
  <a href="crystallography.html"><span class="long">Crystallography</span><span class="short">Bragg</span></a>
  <a href="method.html"><span class="long">Method &amp; limits</span><span class="short">Method</span></a>
  <a href="explorer.html"><span class="long">Explorer</span><span class="short">Explore</span></a>
  <a class="proto" href="protocol.html"><span class="long">Protocol</span><span class="short">Protocol</span></a>
  <a href="tee-demo.html"><span class="long">Live TEE Demo</span><span class="short">TEE</span></a>
  <a href="live.html" aria-current="page"><span class="long">Live Audits</span><span class="short">Live</span></a>
  <a class="ext" href="https://github.com/zoan37/llm-verification">GitHub&nbsp;↗</a>
</nav></header>"""


_CSS = """
:root {
  --bg: #f3f4f1;
  --surface: #fbfbf9;
  --surface2: #ebeae4;
  --code-bg: #eef0eb;
  --border: #d6dad5;
  --rule: #d6dad5;
  --ink: #1d2321;
  --muted: #5d6763;
  --pass: #2f7d4f;
  --pass-bg: rgba(47,125,79,0.10);
  --pass-bd: rgba(47,125,79,0.34);
  --warn: #a86a12;
  --warn-bg: rgba(168,106,18,0.11);
  --warn-bd: rgba(168,106,18,0.36);
  --fail: #b3372e;
  --fail-bg: rgba(179,55,46,0.10);
  --fail-bd: rgba(179,55,46,0.38);
  --skip: #5d6763;
  --skip-bg: rgba(93,103,99,0.09);
  --skip-bd: rgba(93,103,99,0.28);
  --accent: #2c5d8a;
  --accent-bg: rgba(44,93,138,0.08);
  --accent-bd: rgba(44,93,138,0.28);
  --purple: #6b46a8;
  --purple-bg: rgba(107,70,168,0.10);
  --purple-bd: rgba(107,70,168,0.34);
  --display: "Fraunces", Georgia, serif;
  --sans: "IBM Plex Sans", system-ui, -apple-system, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #141816;
    --surface: #1b201e;
    --surface2: #232926;
    --code-bg: #111513;
    --border: #2e3532;
    --rule: #2e3532;
    --ink: #e5e9e6;
    --muted: #9aa49f;
    --pass: #5fbf85;
    --pass-bg: rgba(95,191,133,0.13);
    --pass-bd: rgba(95,191,133,0.35);
    --warn: #e0a447;
    --warn-bg: rgba(224,164,71,0.14);
    --warn-bd: rgba(224,164,71,0.38);
    --fail: #ec7a6f;
    --fail-bg: rgba(236,122,111,0.14);
    --fail-bd: rgba(236,122,111,0.40);
    --skip: #9aa49f;
    --skip-bg: rgba(154,164,159,0.12);
    --skip-bd: rgba(154,164,159,0.28);
    --accent: #7fb0dd;
    --accent-bg: rgba(127,176,221,0.10);
    --accent-bd: rgba(127,176,221,0.32);
    --purple: #b89bf0;
    --purple-bg: rgba(184,155,240,0.14);
    --purple-bd: rgba(184,155,240,0.38);
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #141816;
  --surface: #1b201e;
  --surface2: #232926;
  --code-bg: #111513;
  --border: #2e3532;
  --rule: #2e3532;
  --ink: #e5e9e6;
  --muted: #9aa49f;
  --pass: #5fbf85;
  --pass-bg: rgba(95,191,133,0.13);
  --pass-bd: rgba(95,191,133,0.35);
  --warn: #e0a447;
  --warn-bg: rgba(224,164,71,0.14);
  --warn-bd: rgba(224,164,71,0.38);
  --fail: #ec7a6f;
  --fail-bg: rgba(236,122,111,0.14);
  --fail-bd: rgba(236,122,111,0.40);
  --skip: #9aa49f;
  --skip-bg: rgba(154,164,159,0.12);
  --skip-bd: rgba(154,164,159,0.28);
  --accent: #7fb0dd;
  --accent-bg: rgba(127,176,221,0.10);
  --accent-bd: rgba(127,176,221,0.32);
  --purple: #b89bf0;
  --purple-bg: rgba(184,155,240,0.14);
  --purple-bd: rgba(184,155,240,0.38);
  color-scheme: dark;
}
* { box-sizing: border-box; }
html { scroll-padding-top: 88px; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 14.5px/1.55 var(--sans);
}
header.lv-top {
  display: block; max-width: none; gap: 0;
  position: sticky; top: 0; z-index: 20;
  background: color-mix(in srgb, var(--bg) 92%, transparent);
  backdrop-filter: blur(6px);
  border-bottom: 1px solid var(--rule);
}
.lv-top nav {
  max-width: 1360px; margin: 0 auto; padding: 0.65rem 18px;
  display: flex; align-items: center; gap: 0.4rem 1.2rem; flex-wrap: wrap;
  font: 14px/1.4 var(--sans);
}
.lv-top nav a { color: var(--muted); text-decoration: none; }
.lv-top nav a:hover, .lv-top nav a[aria-current] { color: var(--ink); }
.lv-top nav .home { color: var(--ink); font-weight: 600; margin-right: auto; }
.lv-top nav a[aria-current] {
  text-decoration: underline; text-decoration-color: var(--accent);
  text-decoration-thickness: 2px; text-underline-offset: 7px;
}
.lv-top nav .short { display: none; }
@media (max-width: 640px) {
  .lv-top nav { gap: 0.7rem 1rem; padding-block: 0.55rem 0.65rem; }
  .lv-top nav .home { flex: 0 0 100%; }
  .lv-top nav .long { display: none; }
  .lv-top nav .short { display: inline; }
}
.wrap {
  max-width: 1360px; margin: 0 auto; padding-block: 32px 64px;
  padding-left: max(18px, env(safe-area-inset-left, 0px));
  padding-right: max(18px, env(safe-area-inset-right, 0px));
}
header.hero {
  display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
  gap: 16px; border-bottom: 1px solid var(--rule); padding-bottom: 20px; margin-bottom: 20px;
}
.eyebrow {
  font: 500 12px/1 var(--mono); letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 6px;
}
h1 {
  margin: 0; font: 650 clamp(26px, 3.8vw, 38px)/1.1 var(--display);
  letter-spacing: -0.01em; text-wrap: balance; color: var(--ink);
}
h2 {
  margin: 26px 0 10px; font: 600 20px/1.25 var(--display);
  letter-spacing: -0.005em; color: var(--ink);
}
.sub { color: var(--muted); font-size: 13.5px; margin-top: 6px; }
.sub a { color: var(--accent); text-decoration: none; }
.sub a:hover { text-decoration: underline; }
.kpis { display: flex; flex-wrap: wrap; gap: 8px; }
.kpi {
  background: var(--surface); border: 1px solid var(--border); border-radius: 6px;
  padding: 10px 14px; min-width: 100px;
}
.kpi .val { font: 600 20px/1.15 var(--display); font-variant-numeric: tabular-nums; }
.kpi .lbl { font: 500 10.5px/1.3 var(--mono); text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-top: 2px; }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 18px; }
.tab {
  background: var(--surface); border: 1px solid var(--border); color: var(--ink);
  border-radius: 4px; padding: 8px 12px; cursor: pointer; font: 500 13px/1.2 var(--mono);
  display: flex; align-items: center; gap: 8px; transition: border-color .15s, background .15s;
}
.tab:hover { border-color: var(--accent); }
.tab.active {
  background: var(--surface); border-color: var(--accent); color: var(--ink);
  box-shadow: inset 0 -2px 0 var(--accent);
}
.tab:focus-visible, button:focus-visible, .search:focus-visible {
  outline: 2px solid var(--accent); outline-offset: 2px;
}
.tier-pill {
  font: 500 10px/1 var(--mono); padding: 3px 6px; border-radius: 3px; text-transform: uppercase;
}
.tier-c { background: var(--pass-bg); color: var(--pass); border: 1px solid var(--pass-bd); }
.tier-ab { background: var(--accent-bg); color: var(--accent); border: 1px solid var(--accent-bd); }
.tier-roll { background: var(--purple-bg); color: var(--purple); border: 1px solid var(--purple-bd); }
.caveat {
  background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--accent);
  border-radius: 6px; padding: 12px 15px; color: var(--ink); font-size: 13.5px; margin-bottom: 14px;
}
.toolbar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 10px; margin-bottom: 12px;
}
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip {
  background: var(--surface); border: 1px solid var(--border); color: var(--muted);
  border-radius: 4px; padding: 5px 10px; cursor: pointer; font: 500 11.5px var(--mono);
}
.chip.active, .chip:hover { color: var(--accent); border-color: var(--accent); background: var(--accent-bg); }
.search {
  background: var(--surface); border: 1px solid var(--border); color: var(--ink);
  border-radius: 4px; padding: 6px 11px; font: 12.5px var(--mono); min-width: 220px;
}
.meta-bar {
  display: flex; flex-wrap: wrap; gap: 6px 18px; font: 12.5px/1.4 var(--mono); color: var(--muted);
  margin-bottom: 12px;
}
.meta-bar b { color: var(--ink); font-weight: 500; }
.table-wrap {
  overflow-x: auto; border: 1px solid var(--border); border-radius: 6px;
  background: var(--surface);
}
table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { padding: 9px 11px; border-bottom: 1px solid var(--rule); text-align: left; vertical-align: middle; }
tr:last-child td { border-bottom: 0; }
th {
  background: var(--surface2); color: var(--muted); font: 500 11px/1.25 var(--mono);
  text-transform: uppercase; letter-spacing: 0.05em; position: sticky; top: 0; white-space: nowrap;
}
tr.ep-row { cursor: pointer; }
tr.ep-row:hover { background: var(--accent-bg); }
tr.local-row { background: color-mix(in srgb, var(--accent) 6%, transparent); }
.ep-name { font: 600 13px/1.3 var(--mono); white-space: nowrap; color: var(--ink); }
.ep-quant { color: var(--muted); font: 11px/1.25 var(--mono); }
.local-badge {
  display: inline-block; font: 500 10px/1 var(--mono); padding: 2px 6px; border-radius: 3px;
  background: var(--accent-bg); color: var(--accent); border: 1px solid var(--accent-bd);
  margin-left: 6px;
}
.pill {
  display: inline-flex; align-items: center; gap: 4px; font: 500 11px/1 var(--mono);
  padding: 3px 6px; border-radius: 3px; white-space: nowrap;
}
.pill-PASS { background: var(--pass-bg); color: var(--pass); border: 1px solid var(--pass-bd); }
.pill-WARN { background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-bd); }
.pill-FAIL { background: var(--fail-bg); color: var(--fail); border: 1px solid var(--fail-bd); }
.pill-SKIP { background: var(--skip-bg); color: var(--skip); border: 1px solid var(--skip-bd); }
.pill-UNAVAILABLE { background: var(--skip-bg); color: var(--muted); border: 1px solid var(--border); }
.pill-INCOMPLETE { background: var(--purple-bg); color: var(--purple); border: 1px solid var(--purple-bd); }
.pill-ERROR { background: var(--fail-bg); color: var(--fail); border: 1px solid var(--fail-bd); }
.cell-sub { display: block; font: 10.5px/1.25 var(--mono); color: var(--muted); margin-top: 3px; max-width: 170px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.drawer {
  margin-top: 14px; background: var(--surface); border: 1px solid var(--accent);
  border-radius: 6px; padding: 14px 16px; display: none;
}
.drawer.open { display: block; }
.drawer-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; gap: 10px; flex-wrap: wrap; }
.btn {
  background: var(--surface2); border: 1px solid var(--border); color: var(--ink);
  border-radius: 4px; padding: 5px 10px; cursor: pointer; font: 500 12px var(--mono);
}
.btn:hover { border-color: var(--accent); color: var(--accent); }
.probe-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 10px; }
.probe-card {
  background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px;
}
.probe-card pre {
  margin: 6px 0 0; background: var(--code-bg); border: 1px solid var(--border); border-radius: 4px;
  padding: 8px; overflow-x: auto; font: 11px/1.4 var(--mono); color: var(--ink); max-height: 180px;
}
.inc-list { display: grid; gap: 8px; }
.inc-item {
  background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--warn);
  border-radius: 6px; padding: 10px 13px;
}
.inc-item.high { border-left-color: var(--fail); }
.inc-item details { margin-top: 6px; }
.inc-item pre {
  margin: 6px 0 0; background: var(--code-bg); border: 1px solid var(--border); padding: 8px; border-radius: 4px;
  overflow-x: auto; font: 11px/1.4 var(--mono); color: var(--ink);
}
.inc-explain {
  margin-top: 6px; padding: 6px 9px; background: var(--bg); border-radius: 4px;
  border-left: 2px solid var(--border); font-size: 12.5px; line-height: 1.48; color: var(--muted);
}
.inc-explain b { color: var(--ink); font-weight: 600; }
.notes-box {
  background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--accent);
  border-radius: 6px; padding: 12px 14px; margin: 12px 0 14px;
}
.notes-head {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 8px;
}
.notes-head b { font-size: 13.5px; color: var(--ink); }
.notes-head span { font-size: 11.5px; color: var(--muted); }
.notes-list { display: grid; gap: 8px; }
.note-item {
  background: var(--bg); border: 1px solid var(--border); border-radius: 5px; padding: 9px 12px; font-size: 13px;
}
.note-meta {
  display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 4px;
}
.note-kind {
  display: inline-block; font: 600 10px/1 var(--mono); padding: 3px 6px; border-radius: 3px;
  background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent); text-transform: uppercase;
}
.note-kind.finding { background: var(--warn-bg); color: var(--warn); border-color: var(--warn-bd); }
.note-kind.root_cause { background: var(--fail-bg); color: var(--fail); border-color: var(--fail-bd); }
.note-kind.hardware { background: var(--purple-bg); color: var(--purple); border-color: var(--purple-bd); }
.note-scope { font: 11px var(--mono); color: var(--muted); }
.note-detail { color: var(--ink); line-height: 1.5; }
.cat-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 10px; }
.cat-card { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 12px 14px; }
.cat-card .title { font-weight: 600; color: var(--ink); }
.cat-card .ep { font-size: 12.5px; color: var(--ink); margin-top: 5px; }
.cat-card .lim { font-size: 12px; color: var(--muted); margin-top: 4px; }
.cnt-pass { color: var(--pass); }
.cnt-warn { color: var(--warn); }
.cnt-fail { color: var(--fail); }
.cnt-other { color: var(--muted); }
code { font: 12.5px var(--mono); }
footer { margin-top: 40px; border-top: 1px solid var(--rule); padding-top: 16px; color: var(--muted); font-size: 13px; }
footer a { color: var(--accent); text-decoration: none; }
footer a:hover { text-decoration: underline; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

_JS = r"""
(function() {
  const REPORTS = window.__LLMVERIFY_REPORTS__ || [];
  const CATALOG = window.__LLMVERIFY_CATALOG__ || [];
  const TIMESERIES = window.__LLMVERIFY_TIMESERIES__ || { models: {}, model_sweeps: {}, events: [] };
  let activeTab = 0; // 0..REPORTS.length-1 = model report, -1 = Providers Rollup, -2 = Drift & History
  let statusFilter = "ALL";
  let searchTerm = "";

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const rootProvider = (tag) => String(tag || "").split("__")[0].split("/")[0].toLowerCase();
  const statusColor = (st) => st === "PASS" ? "var(--pass)" : st === "WARN" ? "var(--warn)" : (st === "FAIL" || st === "ERROR") ? "var(--fail)" : st === "INCOMPLETE" ? "var(--purple)" : "var(--muted)";

  function sparklineSvg(pts) {
    if (!pts || !pts.length) return `<span style="color:var(--muted);font-family:var(--mono);font-size:11px">—</span>`;
    const w = 86, h = 24, pad = 4;
    const recent = pts.slice(-14);
    const n = recent.length;
    const regPts = recent.map((p, i) => ({ p, i })).filter((x) => typeof x.p.regret === "number");
    const stepX = n > 1 ? (w - pad * 2) / (n - 1) : 0;
    let body = "";
    if (regPts.length) {
      const vals = regPts.map((x) => x.p.regret);
      const ymax = Math.max(0.08, ...vals) * 1.1;
      const poly = regPts.map(({ p, i }) => {
        const x = n > 1 ? pad + i * stepX : w / 2;
        const y = h - pad - ((h - pad * 2) * Math.min(p.regret, ymax) / ymax);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(" ");
      if (regPts.length > 1) body += `<polyline fill="none" stroke="var(--accent)" stroke-width="1.4" points="${poly}"/>`;
      regPts.forEach(({ p, i }) => {
        const x = n > 1 ? pad + i * stepX : w / 2;
        const y = h - pad - ((h - pad * 2) * Math.min(p.regret, ymax) / ymax);
        body += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.6" fill="${statusColor(p.status)}"><title>${esc(p.ts)}: ${esc(p.status)} regret=${p.regret.toFixed(4)} (lower is better)</title></circle>`;
      });
    } else {
      recent.forEach((p, i) => {
        const x = n > 1 ? pad + i * stepX : w / 2;
        const y = p.status === "PASS" ? 6 : (p.status === "WARN" || p.status === "UNAVAILABLE" || p.status === "INCOMPLETE") ? 12 : 18;
        body += `<circle cx="${x.toFixed(1)}" cy="${y}" r="3" fill="${statusColor(p.status)}"><title>${esc(p.ts)}: ${esc(p.status)}${p.p50_s!=null?' p50='+esc(p.p50_s)+'s':''}</title></circle>`;
      });
    }
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle">${body}</svg><span class="cell-sub">${n} pt${n===1?'':'s'}</span>`;
  }

  const PROBE_ORDER = [
    "neural_12k_kv_audit", "local_referee", "kv_cache_isolation", "logprob_integrity", "logit_crystallography",
    "determinism_cache", "sampling_controls", "peer_consensus", "shared_backends",
    "tool_calling", "multiturn_tool_cache", "stop_honesty", "json_object", "special_tokens",
    "cold_context", "reasoning_honesty", "vision_acuity", "latency_reliability"
  ];
  const SHORT_COL = {
    neural_12k_kv_audit: "Neural 12k (C)",
    local_referee: "Referee (C)",
    kv_cache_isolation: "KV-Bleed (A)",
    logprob_integrity: "Logprobs (A)",
    logit_crystallography: "ULP/Bragg (A)",
    determinism_cache: "Det/Cache (A)",
    sampling_controls: "Sampler (A)",
    peer_consensus: "Consensus (B)",
    shared_backends: "Shared (B)",
    tool_calling: "Tools (A)",
    multiturn_tool_cache: "Tool Cache (A)",
    stop_honesty: "Stop (A)",
    json_object: "JSON (A)",
    special_tokens: "SpecTok (A)",
    cold_context: "5-Needle (A)",
    reasoning_honesty: "Reason (A)",
    vision_acuity: "Vision (A)",
    latency_reliability: "Health (A)"
  };

  const FLAG_EXPLAIN = {
    early_reasoning_cap: "When asked for high reasoning effort, the endpoint cut off its thinking early (emitting fewer tokens than even the low-effort call). Users paying for deep reasoning get truncated chain-of-thought and weaker answers on hard math, coding, or planning tasks.",
    low_greedy_determinism: "Identical prompts at temperature=0 produced different replies across repeated calls (exact 0% = never identical; pfx = how much of the opening matched before diverging). Common under dynamic GPU batching or MoE routing, but breaks reproducible evals, caching, and debugging (and makes subtle silent model swaps harder to spot).",
    sample_logprob_inconsistent: "Tokens emitted at temperature=0 disagreed with the endpoint's own top-1 logprobs, or sampled frequencies clashed statistically with its reported probabilities (SC p≈0). Suggests broken/stale logprobs, a buggy sampler, or routing across heterogeneous backends.",
    frequency_penalty_dropped: "The endpoint silently ignored the frequency_penalty parameter instead of discouraging repetition. Apps relying on repetition controls can get stuck in loops without realizing the parameter was dropped.",
    top_p_tiny_ignored: "A near-zero top_p (which should lock decoding to the single most likely token) was ignored. Workflows expecting deterministic sampling via top_p instead get stochastic output.",
    special_token_collapse_or_strip: "Raw control-like text (e.g. <|...|> literals inside user input) was silently stripped or collapsed while the spaced control passed. Code reviewers, prompt-template editors, and security tools lose literal tokens or suffer prompt-parsing glitches.",
    moderate_peer_divergence: "Outputs diverged noticeably from other providers serving the same model (lower shared prefix). Often caused by different chat templates, quantization, or backend kernels—warrants checking against a Tier C local referee.",
    anchor_divergence: "Outputs diverged sharply from the first-party anchor (near-0% shared prefix at T=0). Strongly indicates a broken chat template, wrong system prompt, heavy quantization, or a mismatched model.",
    consensus_outlier: "Statistical outlier compared to the peer consensus across other hosts of the same model. Points to non-standard serving config, quantization, or routing differences.",
    template_or_system_prompt_divergence: "Text diverged from peers even though the Tier C local referee confirmed the underlying weights match—pointing to a different chat template or injected system prompt rather than wrong weights.",
    empty_reply_unmeasured: "The endpoint returned an empty response on the ~5k-token multi-needle prompt, so long-context recall could not be verified (often caused by hidden reasoning tokens exhausting max_tokens or a silent backend cap).",
    truncated_reply_unmeasured: "The reply was cut off before answering the ~5k-token needle prompt, leaving long-context recall unmeasured.",
    elevated_referee_regret: "A local full-precision referee rated this endpoint's tokens as less likely than expected for the reference weights (higher regret / lower top-1 agreement). Typical of aggressive quantization (e.g. FP4/INT4), KV-cache compression, or kernel drift.",
    severe_referee_regret: "Large log-likelihood mismatch against the local reference weights—strong evidence of heavy quantization, corrupted kernels, or a different model/checkpoint.",
    utf8_logprob_bytes_broken: "Reported logprob token strings/bytes were corrupted or did not match the emitted UTF-8 text. Breaks confidence-based verification, reranking, and downstream logprob parsers.",
    greedy_logprob_mismatch: "At temperature=0, the endpoint frequently emitted tokens that were not its own reported #1 logprob. Indicates buggy logprob extraction, speculative/MTP decoding bugs, or misconfigured sampling.",
    minor_logprob_mismatch: "A small percentage of greedy tokens disagreed with the endpoint's own top-1 logprob—usually minor floating-point or batching tie-breaks, though still a logprob accuracy defect.",
    stale_mtp_logprobs: "Multi-token prediction (MTP) / speculative decoding returned stale or shifted logprob arrays across consecutive tokens, corrupting token-level probability inspection.",
    logprob_integrity_bug: "Self-consistency failure in returned logprobs (probabilities did not match the emitted tokens). Any verifier or app relying on this endpoint's logprobs cannot trust them.",
    advertised_logprobs_missing: "The provider advertises logprobs support in its API metadata, but omitted logprobs from every reply. Prevents token-level auditing and breaks clients expecting logprobs.",
    logprob_content_prefix_dropped: "The logprob array dropped the opening tokens of the reply, misaligning logprobs with the generated text.",
    stop_sequence_ignored: "The endpoint failed to halt when a requested stop sequence appeared and kept generating past it (e.g. fabricating tool output). Dangerous for agent loops that rely on stop tokens to hand control back to tools.",
    severe_vision_degradation: "Image inputs were heavily downscaled or distorted—only large text remained readable. Breaks OCR, screenshot agents, chart reading, and document parsing.",
    moderate_vision_downscale: "Fine visual details/small text were lost compared to native resolution, degrading dense screenshots and document OCR.",
    harmony_fsm_collision: "The model's internal reasoning-channel header collided with the JSON-mode grammar state machine, corrupting structured output.",
    json_object_broken: "With response_format=json_object enabled, the endpoint still returned invalid or non-object JSON—breaking structured-output pipelines and API parsers.",
    malformed_tool_args_json: "The endpoint emitted a tool call with syntactically invalid JSON arguments, crashing or stalling tool-calling agents.",
    hidden_reasoning_unscorable: "Even with reasoning explicitly disabled, the endpoint billed hidden reasoning tokens and left no visible answer to score against the local referee.",
    kv_bleed: "CRITICAL PRIVACY FAILURE: Cached KV state leaked across separate accounts/API keys, letting one tenant influence or observe another tenant's context.",
    dropped_tokens_or_streaming_bug: "The API silently omitted tokens from streamed/returned replies despite normal finish status, corrupting code, JSON, and prose.",
    quantized_kv_cache_suspect: "Neural 2D Axial-Attention score jumped significantly from short prompts to 12k-token prompts, matching the signature of compressed/quantized KV caches or long-context precision shortcuts."
  };

  function explainFlag(f) {
    if (!f) return "";
    if (FLAG_EXPLAIN[f]) return FLAG_EXPLAIN[f];
    let m;
    if ((m = /^stalls_gt20s_(\d+)$/.exec(f))) {
      return `${m[1]} requests took over 20 seconds on short prompts (high tail latency even though calls eventually succeeded). Can trigger client timeouts and makes interactive chat or multi-step agents feel frozen.`;
    }
    if ((m = /^errors_(\d+)_of_(\d+)$/.exec(f))) {
      return `${m[1]} of ${m[2]} probe requests failed with HTTP/API errors—signaling capacity drops, timeouts, or flaky routing that requires aggressive client retries.`;
    }
    if ((m = /^empty_replies_(\d+)$/.exec(f))) {
      return `${m[1]} requests returned empty completions (often silent backend timeouts or hidden-reasoning exhaustion), causing blank responses or broken agent turns.`;
    }
    if ((m = /^prompt_token_delta_([+-]?\d+)$/.exec(f))) {
      return `The provider tokenized the exact same prompt with ${m[1]} tokens relative to the reference tokenizer—usually an extra/missing system wrapper or different chat template (affects billing and exact-prefix matching).`;
    }
    if (/^missed_tool_/.test(f)) {
      return "The endpoint failed to invoke a required typed tool call cleanly (wrong/missing function call or argument type), breaking agent reliability.";
    }
    if (/^dropped_/.test(f)) {
      return "The endpoint silently dropped tokens mid-generation, producing missing characters/words and broken code or text.";
    }
    return "";
  }

  function explainFlagsHtml(flags) {
    const seen = new Set();
    const lines = [];
    (flags || []).forEach((f) => {
      const txt = explainFlag(f);
      if (txt && !seen.has(txt)) {
        seen.add(txt);
        lines.push(txt);
      }
    });
    if (!lines.length) return "";
    const body = lines.slice(0, 2).map((t) => esc(t)).join("<br>");
    return `<div class="inc-explain"><b>What this means:</b> ${body}</div>`;
  }

  function renderTabs() {
    const el = document.getElementById("model-tabs");
    if (!el) return;
    let html = REPORTS.map((r, i) => {
      const s = r.summary || {};
      const isRef = r.epistemic_tier === "local_referee";
      const isAnc = r.epistemic_tier === "anchored_consensus";
      const tierBadge = isRef
        ? `<span class="tier-pill tier-c">Tier C Referee</span>`
        : isAnc
        ? `<span class="tier-pill tier-roll">Tier B Anchored</span>`
        : `<span class="tier-pill tier-ab">Tier A+B</span>`;
      const otherCnt = (s.unavailable||0) + (s.incomplete||0) + (s.error||0);
      const otherBit = otherCnt > 0 ? ` <span class="cnt-other">${otherCnt}∅</span>` : "";
      const counts = `<span class="cnt-pass">${s.pass||0}✓</span> <span class="cnt-warn">${s.warn||0}!</span> <span class="cnt-fail">${s.fail||0}✗</span>${otherBit}`;
      return `<button class="tab ${activeTab===i?'active':''}" data-tab="${i}">
        <span><b>${esc(r.model)}</b></span> ${tierBadge} <span style="font-family:var(--mono);font-size:11px">${counts}</span>
      </button>`;
    }).join("");
    if (REPORTS.length > 1) {
      html += `<button class="tab ${activeTab===-1?'active':''}" data-tab="-1">
        <span><b>Providers Rollup</b></span> <span class="tier-pill tier-roll">Cross-Model</span>
      </button>`;
    }
    const evCount = (TIMESERIES.events || []).length;
    html += `<button class="tab ${activeTab===-2?'active':''}" data-tab="-2">
      <span><b>Drift &amp; History</b></span> <span class="tier-pill tier-ab">${evCount} events</span>
    </button>`;
    el.innerHTML = html;
    el.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = Number(btn.dataset.tab);
        statusFilter = "ALL";
        searchTerm = "";
        renderAll();
      });
    });
  }

  function openDrawer(rep, ep) {
    const d = document.getElementById("ep-drawer");
    if (!d) return;
    const probes = ep.probes || {};
    const ordered = PROBE_ORDER.filter((p) => p in probes).concat(Object.keys(probes).filter((p) => !PROBE_ORDER.includes(p)));
    const cards = ordered.map((pid) => {
      const o = probes[pid];
      const ev = (o.evidence && o.evidence.length) ? `<pre>${esc(JSON.stringify(o.evidence, null, 2))}</pre>` : "";
      const met = (o.metrics && Object.keys(o.metrics).length) ? `<pre>${esc(JSON.stringify(o.metrics, null, 2))}</pre>` : "";
      return `<div class="probe-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <b>${esc(SHORT_COL[pid] || pid)}</b>
          <span class="pill pill-${esc(o.status)}">${esc(o.status)}</span>
        </div>
        <div style="margin-top:5px;font-size:12.5px;color:var(--ink)">${esc(o.summary)}</div>
        ${o.flags && o.flags.length ? `<div style="margin-top:4px;font-family:var(--mono);font-size:11px;color:var(--warn)">flags: ${esc(o.flags.join(", "))}</div>${explainFlagsHtml(o.flags)}` : ""}
        ${ev}
        ${met}
      </div>`;
    }).join("");
    d.innerHTML = `<div class="drawer-head">
      <div>
        <span style="font:700 15px var(--mono)">${esc(ep.tag.replace(/__/g, "/"))}</span>
        <span class="pill pill-${esc(ep.overall_status)}" style="margin-left:8px">${esc(ep.overall_status)}</span>
        <span class="ep-quant" style="margin-left:8px">quant=${esc(ep.quantization)} ctx=${esc(ep.context_length ?? "—")}</span>
      </div>
      <button class="btn" id="close-drawer">Close ✕</button>
    </div>
    <div class="probe-grid">${cards}</div>`;
    d.classList.add("open");
    document.getElementById("close-drawer").onclick = () => d.classList.remove("open");
    d.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function renderProvidersRollup() {
    const mount = document.getElementById("model-view");
    const byProv = {};
    REPORTS.forEach((rep) => {
      (rep.endpoints || []).forEach((ep) => {
        if (ep.is_local_baseline) return;
        const p = rootProvider(ep.tag);
        if (!byProv[p]) byProv[p] = { name: p, eps: [], pass: 0, warn: 0, fail: 0, err: 0, kvTested: 0, kvBleeds: 0, lats: [], flags: new Set() };
        const rec = byProv[p];
        rec.eps.push({ model: rep.model, tag: ep.tag, status: ep.overall_status, flags: ep.flags || [] });
        if (ep.overall_status === "PASS") rec.pass++;
        else if (ep.overall_status === "WARN") rec.warn++;
        else if (ep.overall_status === "FAIL") rec.fail++;
        else rec.err++;
        const kv = (ep.probes || {}).kv_cache_isolation;
        if (kv && (kv.status === "PASS" || kv.status === "FAIL")) {
          rec.kvTested++;
          if (kv.status === "FAIL") rec.kvBleeds++;
        }
        const lat = (((ep.probes || {}).latency_reliability || {}).metrics || {}).latency_p50_s;
        if (typeof lat === "number") rec.lats.push(lat);
        (ep.flags || []).forEach((f) => rec.flags.add(f));
      });
    });
    const rows = Object.values(byProv).sort((a, b) => (b.fail - a.fail) || (b.warn - a.warn) || (b.eps.length - a.eps.length) || a.name.localeCompare(b.name));
    mount.innerHTML = `
      <div class="caveat"><b>Cross-Model Provider Rollup:</b> Aggregates every audited endpoint by root provider family across all ${REPORTS.length} live models. Sorted with active failures first so recurring infrastructure or privacy issues stand out immediately.</div>
      <div class="toolbar">
        <div class="sub" id="rollup-count"></div>
        <input class="search" id="search-box" placeholder="Filter provider or flag..." value="${esc(searchTerm)}">
      </div>
      <div class="table-wrap"><table>
        <thead><tr><th>Provider</th><th>Endpoints</th><th>Pass / Warn / Fail</th><th>Cross-Acct KV</th><th>Avg p50 (short reply)</th><th>Endpoints Audited</th><th>Flags Observed</th></tr></thead>
        <tbody id="rollup-tbody"></tbody>
      </table></div>`;

    const drawRollupRows = () => {
      const q = searchTerm.trim().toLowerCase().replace(/__/g, "/");
      const filtered = rows.filter((r) => !q || r.name.includes(q) || Array.from(r.flags).join(" ").toLowerCase().includes(q));
      const cntEl = document.getElementById("rollup-count");
      if (cntEl) cntEl.textContent = `${filtered.length} provider families across ${REPORTS.length} models`;
      const tbodyEl = document.getElementById("rollup-tbody");
      if (!tbodyEl) return;
      tbodyEl.innerHTML = filtered.map((r) => {
        const avgLat = r.lats.length ? (r.lats.reduce((a,b)=>a+b,0)/r.lats.length).toFixed(2) + "s" : "—";
        const kvPill = r.kvBleeds > 0
          ? `<span class="pill pill-FAIL">${r.kvBleeds} BLEED</span>`
          : r.kvTested > 0
          ? `<span class="pill pill-PASS">0 bleed (${r.kvTested} tested)</span>`
          : `<span class="pill pill-SKIP">not tested</span>`;
        const modelsHtml = r.eps.map((e) => `<span class="pill pill-${esc(e.status)}" style="margin:2px 4px 2px 0">${esc(e.model.split('/')[1] || e.model)} (${esc(e.tag.replace(/__/g,'/'))})</span>`).join("");
        const allFlags = Array.from(r.flags);
        const topFlags = allFlags.length ? (allFlags.slice(0, 4).join(", ") + (allFlags.length > 4 ? ` (+${allFlags.length - 4} more)` : "")) : "—";
        const otherHtml = r.err > 0 ? ` / <span class="cnt-other">${r.err}∅</span>` : "";
        return `<tr>
          <td class="ep-name">${esc(r.name)}</td>
          <td style="font-family:var(--mono)">${r.eps.length}</td>
          <td style="font-family:var(--mono)"><span class="cnt-pass">${r.pass}✓</span> / <span class="cnt-warn">${r.warn}!</span> / <span class="cnt-fail">${r.fail}✗</span>${otherHtml}</td>
          <td>${kvPill}</td>
          <td style="font-family:var(--mono)">${avgLat}</td>
          <td>${modelsHtml}</td>
          <td style="font:11px var(--mono);color:var(--muted)">${esc(topFlags)}</td>
        </tr>`;
      }).join("");
    };
    drawRollupRows();
    document.getElementById("search-box").oninput = (e) => { searchTerm = e.target.value; drawRollupRows(); };
  }

  function renderModel(rep) {
    const mount = document.getElementById("model-view");
    if (!mount || !rep) return;
    const cols = PROBE_ORDER.filter((p) => (rep.probes_executed || []).includes(p));
    const s = rep.summary || {};
    const refText = rep.referee ? `Referee: ${rep.referee.spec}` : "No local referee (Tier A invariants + Tier B consensus)";
    const rotText = (rep.prompt_rotation && rep.prompt_rotation.rotated) ? `Rotated prompts (commit ${(rep.prompt_rotation.seed_sha256||"").slice(0,12)}…)` : "Standard prompt set";
    const epsAll = rep.endpoints || [];
    const modelTs = (TIMESERIES.models || {})[rep.model] || {};
    const thead = `<tr><th>Endpoint</th><th>Overall</th><th>Trend</th>${cols.map((c) => `<th>${esc(SHORT_COL[c]||c)}</th>`).join("")}</tr>`;

    const clusters = (rep.shared_backend_clusters || []).filter((c) => c.cross_provider);
    const clusterHtml = clusters.length ? `<h2>Cross-Provider Output Similarity Signatures (Tier B · Informational)</h2>
      <div class="inc-list">${clusters.map((c) => `
        <div class="inc-item">
          <b>${esc((c.members||[]).map(m => m.replace(/__/g, "/")).join(" ↔ "))}</b>
          <span class="pill pill-SKIP" style="margin-left:8px">${esc(c.confidence)}</span>
          <div class="sub">Exact match rate: ${((c.mean_exact_rate||0)*100).toFixed(1)}% · Median LCP: ${(c.mean_lcp_chars||0).toFixed(1)} chars (${(c.lcp_ratio_vs_bg||0).toFixed(1)}× background)</div>
        </div>`).join("")}</div>` : "";

    const fieldNotes = rep.field_notes || [];
    const notesHtml = fieldNotes.length ? `
      <div class="notes-box">
        <div class="notes-head">
          <b>Layer 2 Detective Field Notes (${fieldNotes.length})</b>
          <span>Targeted deep-dives beyond the fixed Layer 1 probe catalog (tokenizer checks, workload spot-checks, hardware baselines)</span>
        </div>
        <div class="notes-list">${fieldNotes.map((n) => {
          const kind = String(n.kind || "finding").toLowerCase();
          const kindLabel = kind.replace(/_/g, " ");
          const epsList = Array.isArray(n.endpoints) && n.endpoints.length ? n.endpoints.join(", ") : "";
          return `<div class="note-item">
            <div class="note-meta">
              <span class="note-kind ${esc(kind)}">${esc(kindLabel)}</span>
              <b>${esc(n.title || "")}</b>
              ${epsList ? `<span class="note-scope">· ${esc(epsList)}</span>` : ""}
              ${n.date ? `<span class="note-scope">· ${esc(n.date)}</span>` : ""}
            </div>
            <div class="note-detail">${esc(n.detail || "")}</div>
          </div>`;
        }).join("")}</div>
      </div>` : "";

    const extraCounts = (s.unavailable ? ` · ${s.unavailable} unavail` : "") + (s.incomplete ? ` · ${s.incomplete} incomplete` : "");
    mount.innerHTML = `
      <div class="caveat"><b>Epistemic boundary (${esc(rep.epistemic_tier)}):</b> ${esc(rep.epistemic_caveat)}</div>
      <div class="meta-bar">
        <span>Generated: <b>${esc(rep.generated_at)}</b></span>
        <span>${esc(refText)}</span>
        <span>${esc(rotText)}</span>
        <span>Endpoints: <b>${s.total_endpoints||0}</b> (${s.pass||0} pass · ${s.warn||0} warn · ${s.fail||0} fail${extraCounts})</span>
      </div>
      ${notesHtml}
      <div class="toolbar">
        <div class="chips">
          ${["ALL","FAIL","WARN","PASS","UNAVAILABLE","INCOMPLETE"].map((st) => `<button class="chip ${statusFilter===st?'active':''}" data-st="${st}">${st}</button>`).join("")}
        </div>
        <input class="search" id="search-box" placeholder="Filter endpoint or flag..." value="${esc(searchTerm)}">
      </div>
      <div class="table-wrap"><table><thead>${thead}</thead><tbody id="model-tbody"></tbody></table></div>
      <div class="sub" style="margin-top:6px">Click any row to inspect full per-probe metrics and reproducible receipts.</div>
      <div id="ep-drawer" class="drawer"></div>
      ${clusterHtml}
      <h2 id="inc-heading">Findings &amp; Reproducible Incident Receipts</h2>
      <div id="inc-mount" class="inc-list"></div>
    `;

    const drawModelBody = () => {
      const q = searchTerm.trim().toLowerCase().replace(/__/g, "/");
      const eps = epsAll.filter((ep) => {
        if (statusFilter !== "ALL" && ep.overall_status !== statusFilter && !ep.is_local_baseline) return false;
        const normTag = String(ep.tag || "").toLowerCase().replace(/__/g, "/");
        if (q && !normTag.includes(q) && !(ep.flags||[]).join(" ").toLowerCase().includes(q)) return false;
        return true;
      });
      const tbodyEl = document.getElementById("model-tbody");
      if (tbodyEl) {
        tbodyEl.innerHTML = eps.map((ep) => {
          const origIdx = epsAll.indexOf(ep);
          const cells = cols.map((c) => {
            const o = (ep.probes || {})[c];
            if (!o) return `<td><span class="pill pill-SKIP">—</span></td>`;
            return `<td title="${esc(o.summary)}">
              <span class="pill pill-${esc(o.status)}">${esc(o.status)}</span>
              <span class="cell-sub">${esc(o.summary)}</span>
            </td>`;
          }).join("");
          const localBadge = ep.is_local_baseline ? `<span class="local-badge">LOCAL BASELINE</span>` : "";
          const anchorBadge = (rep.anchor && ep.tag.replace(/__/g, "/") === rep.anchor) ? `<span class="local-badge">1P ANCHOR</span>` : "";
          const lpSkipped = ep.overall_status === "PASS" && !ep.is_local_baseline && ((ep.probes || {}).logprob_integrity || {}).status === "SKIP";
          const noLpSub = lpSkipped ? `<span class="cell-sub">no logprobs</span>` : "";
          const trendCell = `<td>${sparklineSvg(modelTs[ep.tag] || [])}</td>`;
          return `<tr class="ep-row ${ep.is_local_baseline?'local-row':''}" data-ep="${origIdx}">
            <td>
              <div class="ep-name">${esc(ep.tag.replace(/__/g, "/"))}${localBadge}${anchorBadge}</div>
              <div class="ep-quant">quant=${esc(ep.quantization)}</div>
            </td>
            <td><span class="pill pill-${esc(ep.overall_status)}">${esc(ep.overall_status)}</span>${noLpSub}</td>
            ${trendCell}
            ${cells}
          </tr>`;
        }).join("");
        tbodyEl.querySelectorAll("tr.ep-row").forEach((tr) => {
          tr.addEventListener("click", () => {
            const ep = epsAll[Number(tr.dataset.ep)];
            openDrawer(rep, ep);
          });
        });
      }

      const incs = (rep.incidents || []).filter((inc) => {
        if (statusFilter !== "ALL" && inc.status !== statusFilter) return false;
        const normEp = String(inc.endpoint || "").toLowerCase().replace(/__/g, "/");
        if (q && !normEp.includes(q) && !String(inc.probe_id||"").toLowerCase().includes(q) && !(inc.flags||[]).join(" ").toLowerCase().includes(q) && !String(inc.summary||"").toLowerCase().includes(q)) return false;
        return true;
      });
      const incHead = document.getElementById("inc-heading");
      if (incHead) incHead.textContent = `Findings & Reproducible Incident Receipts (${incs.length})`;
      const incMount = document.getElementById("inc-mount");
      if (incMount) {
        incMount.innerHTML = incs.length ? incs.map((inc) => `
          <div class="inc-item ${esc(inc.severity)}">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;align-items:center">
              <div>
                <span class="pill pill-${esc(inc.status)}">${esc(inc.status)}</span>
                <b style="font-family:var(--mono);margin-left:6px">${esc(inc.endpoint.replace(/__/g, "/"))}</b>
                <span style="color:var(--muted);margin-left:6px">· ${esc(SHORT_COL[inc.probe_id] || inc.probe_id)} (Tier ${esc(inc.tier)})</span>
              </div>
              <span style="font-family:var(--mono);font-size:11px;color:var(--muted)">${esc((inc.flags||[]).join(", "))}</span>
            </div>
            <div style="margin-top:5px">${esc(inc.summary)}</div>
            ${explainFlagsHtml(inc.flags)}
            ${inc.evidence && inc.evidence.length ? `<details><summary style="cursor:pointer;color:var(--accent);font-size:12px">Inspect reproducible evidence</summary><pre>${esc(JSON.stringify(inc.evidence, null, 2))}</pre></details>` : ""}
          </div>`).join("") : `<div class="sub">No matching WARN or FAIL incidents.</div>`;
      }
    };

    drawModelBody();
    mount.querySelectorAll(".chip").forEach((b) => {
      b.onclick = () => {
        statusFilter = b.dataset.st;
        mount.querySelectorAll(".chip").forEach((x) => x.classList.toggle("active", x.dataset.st === statusFilter));
        drawModelBody();
      };
    });
    const sb = document.getElementById("search-box");
    sb.oninput = (e) => { searchTerm = e.target.value; drawModelBody(); };
  }

  function renderCatalog() {
    const el = document.getElementById("catalog-grid");
    if (!el) return;
    el.innerHTML = CATALOG.map((p) => `
      <div class="cat-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <span class="title">${esc(p.name)}</span>
          <span class="tier-pill ${p.tier==='C'?'tier-c':'tier-ab'}">Tier ${esc(p.tier)}</span>
        </div>
        <div style="font:11px var(--mono);color:var(--muted);margin-top:3px">${esc(p.id)} · ${esc(p.category)} · cost=${esc(p.cost_class)}</div>
        <div class="ep"><b>Proves:</b> ${esc(p.proves)}</div>
        <div class="lim"><b>Limits:</b> ${esc(p.does_not_prove)}</div>
      </div>
    `).join("");
  }

  function renderDriftHistory() {
    const mount = document.getElementById("model-view");
    const evs = TIMESERIES.events || [];
    const sweeps = TIMESERIES.model_sweeps || {};
    const sweepRows = Object.entries(sweeps).map(([m, arr]) => {
      const latest = arr[arr.length - 1] || {};
      const dots = arr.slice(-20).map((s) => {
        const col = (s.fail || 0) > 0 ? "var(--fail)" : (s.warn || 0) > 0 ? "var(--warn)" : "var(--pass)";
        return `<span title="${esc(s.ts)}: ${s.pass}✓ ${s.warn}! ${s.fail}✗" style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${col};margin-right:3px"></span>`;
      }).join("");
      const otherCnt = Math.max(0, (latest.total||0) - (latest.pass||0) - (latest.warn||0) - (latest.fail||0));
      const otherHtml = otherCnt > 0 ? ` / <span class="cnt-other">${otherCnt}∅</span>` : "";
      return `<tr>
        <td class="ep-name">${esc(m)}</td>
        <td style="font-family:var(--mono)">${arr.length}</td>
        <td style="font-family:var(--mono)">${esc(latest.ts || "—")}</td>
        <td>${dots}</td>
        <td style="font-family:var(--mono)"><span class="cnt-pass">${latest.pass||0}✓</span> / <span class="cnt-warn">${latest.warn||0}!</span> / <span class="cnt-fail">${latest.fail||0}✗</span>${otherHtml}</td>
      </tr>`;
    }).join("");

    const sevPill = (sev) => sev === "high" ? "FAIL" : sev === "good" ? "PASS" : "WARN";
    const evHtml = evs.length ? evs.map((e) => `
      <div class="inc-item ${e.severity === 'high' ? 'high' : ''}">
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;align-items:center">
          <div>
            <span class="pill pill-${sevPill(e.severity)}">${esc(e.kind)}</span>
            <b style="font-family:var(--mono);margin-left:6px">${esc(e.model)}</b>
            <span style="font-family:var(--mono);color:var(--accent);margin-left:6px">${esc(String(e.endpoint||'').replace(/__/g,'/'))}</span>
          </div>
          <span style="font-family:var(--mono);font-size:11px;color:var(--muted)">${esc(e.ts)}</span>
        </div>
        <div style="margin-top:5px">${esc(e.detail)}</div>
      </div>`).join("") : `<div class="sub">No drift transitions recorded yet — run additional scheduled sweeps to populate status transitions and regret-drift events.</div>`;

    mount.innerHTML = `
      <div class="caveat"><b>Time-Series &amp; Drift Timeline:</b> Tracks every endpoint across repeated sweeps (<code>live/timeseries.json</code>), surfacing status transitions, new/cleared flags, and Tier C referee regret shifts over time.</div>
      <h2>Sweep History by Model</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Model</th><th>Sweeps</th><th>Latest Sweep</th><th>Timeline</th><th>Latest Pass / Warn / Fail</th></tr></thead>
        <tbody>${sweepRows || '<tr><td colspan="5" class="sub">No sweeps recorded yet.</td></tr>'}</tbody>
      </table></div>
      <h2>Detected Drift Events (${evs.length})</h2>
      <div class="inc-list">${evHtml}</div>
    `;
  }

  function renderAll() {
    renderTabs();
    if (activeTab === -1) renderProvidersRollup();
    else if (activeTab === -2) renderDriftHistory();
    else renderModel(REPORTS[activeTab]);
  }

  renderCatalog();
  if (REPORTS.length) renderAll();
})();
"""


def _render_noscript_summary(reps: Sequence[Mapping[str, Any]]) -> str:
    """Plain static HTML summary for non-JS browsers, search crawlers, and CLI/LLM fetchers."""
    blocks: List[str] = []
    for rep in reps:
        model = _esc(rep.get("model") or "model")
        tier = _esc(rep.get("epistemic_tier") or "")
        rows = []
        for ep in rep.get("endpoints") or []:
            tag = _esc(str(ep.get("tag") or "").replace("__", "/"))
            st = _esc(ep.get("overall_status") or "")
            q = _esc(ep.get("quantization") or "unknown")
            flags = _esc(", ".join(ep.get("flags") or []) or "none")
            ref_p = (ep.get("probes") or {}).get("local_referee")
            ref_s = _esc(ref_p.get("summary") or "—") if ref_p and ref_p.get("status") != "SKIP" else "—"
            rows.append(f"<tr><td>{tag}</td><td>{st}</td><td>{q}</td><td>{ref_s}</td><td>{flags}</td></tr>")
        blocks.append(
            f"<h2>{model} ({tier})</h2>"
            f"<div class='table-wrap'><table><thead><tr><th>Endpoint</th><th>Status</th><th>Quant</th>"
            f"<th>Local Referee (Tier C)</th><th>Flags</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        )
    return f"<noscript>{''.join(blocks)}</noscript>"


def render_live_hub_html(
    reports: Sequence[Mapping[str, Any]],
    *,
    title: str = "LLM Verification — Live Endpoint Audit Hub",
    zoan_nav: bool = False,
    json_feed_href: str = "",
    timeseries: Optional[Mapping[str, Any]] = None,
) -> str:
    """Render a standalone multi-model Live Endpoint Audit Hub HTML page."""
    reps = list(reports)
    total_eps = sum(int((r.get("summary") or {}).get("total_endpoints") or 0) for r in reps)
    total_pass = sum(int((r.get("summary") or {}).get("pass") or 0) for r in reps)
    total_warn = sum(int((r.get("summary") or {}).get("warn") or 0) for r in reps)
    total_fail = sum(int((r.get("summary") or {}).get("fail") or 0) for r in reps)
    total_other = max(0, total_eps - total_pass - total_warn - total_fail)
    total_inc = sum(len(r.get("incidents") or []) for r in reps)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    catalog_data = [p.to_dict() for p in PROBE_CATALOG]
    feed_bit = f' · <a href="{_esc(json_feed_href)}">Machine-readable JSON feed ↗</a>' if json_feed_href else ""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title>
<meta property="og:title" content="{_esc(title)}">
<meta property="og:description" content="Live endpoint audits across OpenRouter providers: Tier A invariants, Tier B peer consensus, and Tier C home-lab local referee scoring.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{_CSS}</style>
</head>
<body>
{_ZOAN_NAV if zoan_nav else ""}
<div class="wrap">
  <header class="hero">
    <div>
      <div class="eyebrow">LLM Verification · Live Endpoint Audit</div>
      <h1>{_esc(title)}</h1>
      <div class="sub">Live black-box, consensus, privacy, and local-referee endpoint verification · Updated {now}{feed_bit}</div>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="val">{len(reps)}</div><div class="lbl">Models</div></div>
      <div class="kpi"><div class="val">{total_eps}</div><div class="lbl">Endpoints</div></div>
      <div class="kpi"><div class="val" style="color:var(--pass)">{total_pass}</div><div class="lbl">Pass (No Flags)</div></div>
      <div class="kpi"><div class="val" style="color:var(--warn)">{total_warn}</div><div class="lbl">Warnings</div></div>
      <div class="kpi"><div class="val" style="color:var(--fail)">{total_fail}</div><div class="lbl">Failures</div></div>
      <div class="kpi"><div class="val" style="color:var(--muted)">{total_other}</div><div class="lbl">Unavail / Incomp</div></div>
      <div class="kpi"><div class="val">{total_inc}</div><div class="lbl">Incidents</div></div>
    </div>
  </header>

  <div id="model-tabs" class="tabs"></div>
  <div id="model-view"></div>
  {_render_noscript_summary(reps)}

  <details style="margin-top:30px">
    <summary style="cursor:pointer;font:600 15px var(--display);color:var(--ink)">Probe Catalog Reference ({len(catalog_data)} probes across Tiers A / B / C)</summary>
    <div id="catalog-grid" class="cat-grid" style="margin-top:12px"></div>
  </details>

  <footer>
    Generated by <b>llmverify</b> (<code>llmverify suite</code> / <code>llmverify live-site</code>).
    Every finding carries its explicit epistemic tier (Tier A reference-free invariants, Tier B peer consensus, Tier C local referee).
    Source: <a href="https://github.com/zoan37/llm-verification">github.com/zoan37/llm-verification</a>.
  </footer>
</div>
<script>
window.__LLMVERIFY_REPORTS__ = {_safe_json_for_script(reps)};
window.__LLMVERIFY_CATALOG__ = {_safe_json_for_script(catalog_data)};
window.__LLMVERIFY_TIMESERIES__ = {_safe_json_for_script(timeseries or {"models": {}, "model_sweeps": {}, "events": []})};
</script>
<script>{_JS}</script>
</body>
</html>
"""


def render_suite_html(report: Mapping[str, Any]) -> str:
    """Render a standalone single-model Live Audit Suite HTML scorecard."""
    model = str(report.get("model") or "model")
    return render_live_hub_html([report], title=f"LLM Verification — Live Audit: {model}")
