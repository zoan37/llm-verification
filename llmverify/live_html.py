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
from typing import Any, Dict, List, Mapping, Sequence

from .suite import PROBE_CATALOG


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _safe_json_for_script(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), default=str).replace("</", "<\\/")


_ZOAN_NAV = """<header class="lv-top"><nav>
  <a class="home" href="/">zoan.space</a>
  <a href="./"><span class="long">LLM Verification</span><span class="short">Overview</span></a>
  <a href="results.html"><span class="long">Results</span><span class="short">Results</span></a>
  <a href="case-studies.html"><span class="long">Case studies</span><span class="short">Cases</span></a>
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
  --bg: #0b0f17;
  --surface: #111827;
  --surface2: #172033;
  --border: #253047;
  --ink: #e5edf8;
  --muted: #94a3b8;
  --pass: #22c55e;
  --pass-bg: rgba(34,197,94,0.13);
  --warn: #f59e0b;
  --warn-bg: rgba(245,158,11,0.14);
  --fail: #ef4444;
  --fail-bg: rgba(239,68,68,0.15);
  --skip: #64748b;
  --skip-bg: rgba(100,116,139,0.14);
  --accent: #38bdf8;
  --purple: #a855f7;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 14px/1.55 var(--sans);
}
header.lv-top {
  position: sticky; top: 0; z-index: 20;
  background: rgba(11,15,23,0.92); backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border);
}
.lv-top nav {
  max-width: 1360px; margin: 0 auto; padding: 10px 18px;
  display: flex; align-items: center; gap: 6px 16px; flex-wrap: wrap; font-size: 13.5px;
}
.lv-top nav a { color: var(--muted); text-decoration: none; }
.lv-top nav a:hover, .lv-top nav a[aria-current] { color: var(--ink); }
.lv-top nav .home { color: var(--ink); font-weight: 700; margin-right: auto; }
.lv-top nav a[aria-current] { text-decoration: underline; text-decoration-color: var(--accent); text-decoration-thickness: 2px; text-underline-offset: 6px; }
.lv-top nav .short { display: none; }
@media (max-width: 640px) {
  .lv-top nav .long { display: none; }
  .lv-top nav .short { display: inline; }
}
.wrap { max-width: 1360px; margin: 0 auto; padding: 24px 18px 64px; }
header.hero {
  display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
  gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 18px;
}
h1 { margin: 0; font-size: 24px; letter-spacing: -0.02em; }
h2 { margin: 24px 0 10px; font-size: 16px; letter-spacing: -0.01em; color: #f8fafc; }
.sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
.sub a { color: var(--accent); text-decoration: none; }
.sub a:hover { text-decoration: underline; }
.kpis { display: flex; flex-wrap: wrap; gap: 10px; }
.kpi {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 10px 14px; min-width: 104px;
}
.kpi .val { font: 700 20px/1.2 var(--mono); }
.kpi .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 16px; }
.tab {
  background: var(--surface); border: 1px solid var(--border); color: var(--ink);
  border-radius: 9px; padding: 9px 13px; cursor: pointer; font: 500 13px/1.2 var(--sans);
  display: flex; align-items: center; gap: 8px; transition: border-color .15s, background .15s;
}
.tab:hover { border-color: var(--accent); }
.tab.active { background: var(--surface2); border-color: var(--accent); box-shadow: 0 0 0 1px rgba(56,189,248,0.3); }
.tier-pill {
  font: 600 10px/1 var(--mono); padding: 3px 6px; border-radius: 999px; text-transform: uppercase;
}
.tier-c { background: rgba(34,197,94,0.18); color: #86efac; border: 1px solid rgba(34,197,94,0.35); }
.tier-ab { background: rgba(56,189,248,0.16); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.35); }
.tier-roll { background: rgba(168,85,247,0.18); color: #d8b4fe; border: 1px solid rgba(168,85,247,0.4); }
.caveat {
  background: rgba(56,189,248,0.08); border: 1px solid rgba(56,189,248,0.28);
  border-radius: 10px; padding: 11px 14px; color: #cbd5e1; font-size: 13px; margin-bottom: 14px;
}
.toolbar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 10px; margin-bottom: 12px;
}
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip {
  background: var(--surface); border: 1px solid var(--border); color: var(--muted);
  border-radius: 999px; padding: 5px 11px; cursor: pointer; font: 600 11.5px var(--mono);
}
.chip.active, .chip:hover { color: var(--ink); border-color: var(--accent); background: var(--surface2); }
.search {
  background: var(--surface); border: 1px solid var(--border); color: var(--ink);
  border-radius: 8px; padding: 6px 11px; font: 12.5px var(--mono); min-width: 220px;
}
.meta-bar {
  display: flex; flex-wrap: wrap; gap: 14px; font: 12px/1.4 var(--mono); color: var(--muted);
  margin-bottom: 12px;
}
.table-wrap {
  overflow-x: auto; border: 1px solid var(--border); border-radius: 12px;
  background: var(--surface);
}
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th, td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }
th {
  background: var(--surface2); color: #cbd5e1; font: 600 11px/1.3 var(--mono);
  text-transform: uppercase; letter-spacing: 0.04em; position: sticky; top: 0; white-space: nowrap;
}
tr.ep-row { cursor: pointer; }
tr.ep-row:hover { background: rgba(56,189,248,0.06); }
tr.local-row { background: rgba(168,85,247,0.08); }
.ep-name { font: 600 13px/1.3 var(--mono); white-space: nowrap; }
.ep-quant { color: var(--muted); font: 11px/1.2 var(--mono); }
.local-badge {
  display: inline-block; font: 700 10px/1 var(--mono); padding: 2px 6px; border-radius: 999px;
  background: rgba(168,85,247,0.22); color: #d8b4fe; border: 1px solid rgba(168,85,247,0.45);
  margin-left: 6px;
}
.pill {
  display: inline-flex; align-items: center; gap: 4px; font: 600 11px/1 var(--mono);
  padding: 4px 7px; border-radius: 6px; white-space: nowrap;
}
.pill-PASS { background: var(--pass-bg); color: #86efac; border: 1px solid rgba(34,197,94,0.3); }
.pill-WARN { background: var(--warn-bg); color: #fcd34d; border: 1px solid rgba(245,158,11,0.35); }
.pill-FAIL { background: var(--fail-bg); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }
.pill-SKIP { background: var(--skip-bg); color: #94a3b8; border: 1px solid rgba(100,116,139,0.25); }
.pill-UNAVAILABLE { background: rgba(100,116,139,0.18); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.35); }
.pill-INCOMPLETE { background: rgba(168,85,247,0.16); color: #d8b4fe; border: 1px solid rgba(168,85,247,0.35); }
.pill-ERROR { background: var(--fail-bg); color: #fda4af; border: 1px solid rgba(239,68,68,0.35); }
.cell-sub { display: block; font: 10.5px/1.25 var(--mono); color: var(--muted); margin-top: 3px; max-width: 170px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.drawer {
  margin-top: 14px; background: var(--surface); border: 1px solid var(--accent);
  border-radius: 12px; padding: 14px 16px; display: none;
}
.drawer.open { display: block; }
.drawer-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
.btn {
  background: var(--surface2); border: 1px solid var(--border); color: var(--ink);
  border-radius: 7px; padding: 5px 10px; cursor: pointer; font: 12px var(--mono);
}
.btn:hover { border-color: var(--accent); }
.probe-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 10px; }
.probe-card {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
}
.probe-card pre {
  margin: 6px 0 0; background: #090d14; border: 1px solid var(--border); border-radius: 6px;
  padding: 8px; overflow-x: auto; font: 11px/1.4 var(--mono); color: #cbd5e1; max-height: 180px;
}
.inc-list { display: grid; gap: 8px; }
.inc-item {
  background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--warn);
  border-radius: 9px; padding: 10px 13px;
}
.inc-item.high { border-left-color: var(--fail); }
.inc-item details { margin-top: 6px; }
.inc-item pre {
  margin: 6px 0 0; background: #090d14; padding: 8px; border-radius: 6px;
  overflow-x: auto; font: 11px/1.4 var(--mono); color: #cbd5e1;
}
.cat-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 10px; }
.cat-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; }
.cat-card .title { font-weight: 600; color: #f8fafc; }
.cat-card .ep { font-size: 12px; color: #cbd5e1; margin-top: 5px; }
.cat-card .lim { font-size: 11.5px; color: var(--muted); margin-top: 4px; }
footer { margin-top: 40px; border-top: 1px solid var(--border); padding-top: 14px; color: var(--muted); font-size: 12px; }
footer a { color: var(--accent); text-decoration: none; }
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
  const statusColor = (st) => st === "PASS" ? "#22c55e" : st === "WARN" ? "#f59e0b" : (st === "FAIL" || st === "ERROR") ? "#ef4444" : st === "INCOMPLETE" ? "#c084fc" : "#94a3b8";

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
      if (regPts.length > 1) body += `<polyline fill="none" stroke="#38bdf8" stroke-width="1.4" points="${poly}"/>`;
      regPts.forEach(({ p, i }) => {
        const x = n > 1 ? pad + i * stepX : w / 2;
        const y = h - pad - ((h - pad * 2) * Math.min(p.regret, ymax) / ymax);
        body += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.6" fill="${statusColor(p.status)}"><title>${esc(p.ts)}: ${esc(p.status)} regret=${p.regret.toFixed(4)} (lower is better)</title></circle>`;
      });
    } else {
      recent.forEach((p, i) => {
        const x = n > 1 ? pad + i * stepX : w / 2;
        const y = p.status === "PASS" ? 6 : p.status === "WARN" ? 12 : 18;
        body += `<circle cx="${x.toFixed(1)}" cy="${y}" r="3" fill="${statusColor(p.status)}"><title>${esc(p.ts)}: ${esc(p.status)}${p.p50_s!=null?' p50='+p.p50_s+'s':''}</title></circle>`;
      });
    }
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle">${body}</svg><span class="cell-sub">${n} pt${n===1?'':'s'}</span>`;
  }

  const PROBE_ORDER = [
    "local_referee", "kv_cache_isolation", "logprob_integrity", "logit_crystallography",
    "determinism_cache", "sampling_controls", "peer_consensus", "shared_backends",
    "tool_calling", "stop_honesty", "json_object", "special_tokens",
    "cold_context", "reasoning_honesty", "vision_acuity", "latency_reliability"
  ];
  const SHORT_COL = {
    local_referee: "Referee (C)",
    kv_cache_isolation: "KV-Bleed (A)",
    logprob_integrity: "Logprobs (A)",
    logit_crystallography: "ULP/Bragg (A)",
    determinism_cache: "Det/Cache (A)",
    sampling_controls: "Sampler (A)",
    peer_consensus: "Consensus (B)",
    shared_backends: "Shared (B)",
    tool_calling: "Tools (A)",
    stop_honesty: "Stop (A)",
    json_object: "JSON (A)",
    special_tokens: "SpecTok (A)",
    cold_context: "5-Needle (A)",
    reasoning_honesty: "Reason (A)",
    vision_acuity: "Vision (A)",
    latency_reliability: "Health (A)"
  };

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
      const counts = `<span style="color:#86efac">${s.pass||0}✓</span> <span style="color:#fcd34d">${s.warn||0}!</span> <span style="color:#fca5a5">${s.fail||0}✗</span>`;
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
        <div style="margin-top:5px;font-size:12px;color:#e2e8f0">${esc(o.summary)}</div>
        ${o.flags && o.flags.length ? `<div style="margin-top:4px;font-family:var(--mono);font-size:11px;color:#fcd34d">flags: ${esc(o.flags.join(", "))}</div>` : ""}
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
    const filtered = rows.filter((r) => !searchTerm || r.name.includes(searchTerm.toLowerCase()));
    const tbody = filtered.map((r) => {
      const avgLat = r.lats.length ? (r.lats.reduce((a,b)=>a+b,0)/r.lats.length).toFixed(2) + "s" : "—";
      const kvPill = r.kvBleeds > 0
        ? `<span class="pill pill-FAIL">${r.kvBleeds} BLEED</span>`
        : r.kvTested > 0
        ? `<span class="pill pill-PASS">0 bleed (${r.kvTested} tested)</span>`
        : `<span class="pill pill-SKIP">not tested</span>`;
      const modelsHtml = r.eps.map((e) => `<span class="pill pill-${esc(e.status)}" style="margin:2px 4px 2px 0">${esc(e.model.split('/')[1] || e.model)} (${esc(e.tag.replace(/__/g,'/'))})</span>`).join("");
      const allFlags = Array.from(r.flags);
      const topFlags = allFlags.length ? (allFlags.slice(0, 4).join(", ") + (allFlags.length > 4 ? ` (+${allFlags.length - 4} more)` : "")) : "—";
      const otherHtml = r.err > 0 ? ` / <span style="color:#cbd5e1">${r.err}∅</span>` : "";
      return `<tr>
        <td class="ep-name">${esc(r.name)}</td>
        <td style="font-family:var(--mono)">${r.eps.length}</td>
        <td style="font-family:var(--mono)"><span style="color:#86efac">${r.pass}✓</span> / <span style="color:#fcd34d">${r.warn}!</span> / <span style="color:#fca5a5">${r.fail}✗</span>${otherHtml}</td>
        <td>${kvPill}</td>
        <td style="font-family:var(--mono)">${avgLat}</td>
        <td>${modelsHtml}</td>
        <td style="font:11px var(--mono);color:var(--muted)">${esc(topFlags)}</td>
      </tr>`;
    }).join("");

    mount.innerHTML = `
      <div class="caveat"><b>Cross-Model Provider Rollup:</b> Aggregates every audited endpoint by root provider family across all ${REPORTS.length} live models. Sorted with active failures first so recurring infrastructure or privacy issues stand out immediately.</div>
      <div class="toolbar">
        <div class="sub">${filtered.length} provider families across ${REPORTS.length} models</div>
        <input class="search" id="search-box" placeholder="Filter provider..." value="${esc(searchTerm)}">
      </div>
      <div class="table-wrap"><table>
        <thead><tr><th>Provider</th><th>Endpoints</th><th>Pass / Warn / Fail</th><th>Cross-Acct KV</th><th>Avg p50</th><th>Endpoints Audited</th><th>Flags Observed</th></tr></thead>
        <tbody>${tbody}</tbody>
      </table></div>`;
    document.getElementById("search-box").oninput = (e) => { searchTerm = e.target.value; renderProvidersRollup(); };
  }

  function renderModel(rep) {
    const mount = document.getElementById("model-view");
    if (!mount || !rep) return;
    const cols = PROBE_ORDER.filter((p) => (rep.probes_executed || []).includes(p));
    const s = rep.summary || {};
    const refText = rep.referee ? `Referee: ${rep.referee.spec}` : "No local referee (Tier A invariants + Tier B consensus)";
    const rotText = (rep.prompt_rotation && rep.prompt_rotation.rotated) ? `Rotated prompts (commit ${(rep.prompt_rotation.seed_sha256||"").slice(0,12)}…)` : "Standard prompt set";

    const epsAll = rep.endpoints || [];
    const eps = epsAll.filter((ep) => {
      if (statusFilter !== "ALL" && ep.overall_status !== statusFilter && !ep.is_local_baseline) return false;
      if (searchTerm && !ep.tag.toLowerCase().includes(searchTerm.toLowerCase()) && !(ep.flags||[]).join(" ").toLowerCase().includes(searchTerm.toLowerCase())) return false;
      return true;
    });

    let thead = `<tr><th>Endpoint</th><th>Overall</th><th>Trend</th>${cols.map((c) => `<th>${esc(SHORT_COL[c]||c)}</th>`).join("")}</tr>`;
    const modelTs = (TIMESERIES.models || {})[rep.model] || {};
    let tbody = eps.map((ep) => {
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
      const trendCell = `<td>${sparklineSvg(modelTs[ep.tag] || [])}</td>`;
      return `<tr class="ep-row ${ep.is_local_baseline?'local-row':''}" data-ep="${origIdx}">
        <td>
          <div class="ep-name">${esc(ep.tag.replace(/__/g, "/"))}${localBadge}${anchorBadge}</div>
          <div class="ep-quant">quant=${esc(ep.quantization)}</div>
        </td>
        <td><span class="pill pill-${esc(ep.overall_status)}">${esc(ep.overall_status)}</span></td>
        ${trendCell}
        ${cells}
      </tr>`;
    }).join("");

    const incs = (rep.incidents || []).filter((inc) => {
      if (statusFilter !== "ALL" && inc.status !== statusFilter) return false;
      if (searchTerm && !inc.endpoint.toLowerCase().includes(searchTerm.toLowerCase()) && !inc.probe_id.toLowerCase().includes(searchTerm.toLowerCase())) return false;
      return true;
    });
    const incHtml = incs.length ? incs.map((inc) => `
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
        ${inc.evidence && inc.evidence.length ? `<details><summary style="cursor:pointer;color:var(--accent);font-size:12px">Inspect reproducible evidence</summary><pre>${esc(JSON.stringify(inc.evidence, null, 2))}</pre></details>` : ""}
      </div>`).join("") : `<div class="sub">No matching WARN or FAIL incidents.</div>`;

    const clusters = (rep.shared_backend_clusters || []).filter((c) => c.cross_provider);
    const clusterHtml = clusters.length ? `<h2>Cross-Provider Output Similarity Signatures (Tier B)</h2>
      <div class="inc-list">${clusters.map((c) => `
        <div class="inc-item">
          <b>${esc((c.members||[]).map(m => m.replace(/__/g, "/")).join(" ↔ "))}</b>
          <span class="pill pill-WARN" style="margin-left:8px">${esc(c.confidence)}</span>
          <div class="sub">Exact match rate: ${((c.mean_exact_rate||0)*100).toFixed(1)}% · Median LCP: ${(c.mean_lcp_chars||0).toFixed(1)} chars (${(c.lcp_ratio_vs_bg||0).toFixed(1)}× background)</div>
        </div>`).join("")}</div>` : "";

    const extraCounts = (s.unavailable ? ` · ${s.unavailable} unavail` : "") + (s.incomplete ? ` · ${s.incomplete} incomplete` : "");
    mount.innerHTML = `
      <div class="caveat"><b>Epistemic boundary (${esc(rep.epistemic_tier)}):</b> ${esc(rep.epistemic_caveat)}</div>
      <div class="meta-bar">
        <span>Generated: <b>${esc(rep.generated_at)}</b></span>
        <span>${esc(refText)}</span>
        <span>${esc(rotText)}</span>
        <span>Endpoints: <b>${s.total_endpoints||0}</b> (${s.pass||0} pass · ${s.warn||0} warn · ${s.fail||0} fail${extraCounts})</span>
      </div>
      <div class="toolbar">
        <div class="chips">
          ${["ALL","FAIL","WARN","PASS","UNAVAILABLE","INCOMPLETE"].map((st) => `<button class="chip ${statusFilter===st?'active':''}" data-st="${st}">${st}</button>`).join("")}
        </div>
        <input class="search" id="search-box" placeholder="Filter endpoint or flag..." value="${esc(searchTerm)}">
      </div>
      <div class="table-wrap"><table><thead>${thead}</thead><tbody>${tbody}</tbody></table></div>
      <div class="sub" style="margin-top:6px">Click any row to inspect full per-probe metrics and reproducible receipts.</div>
      <div id="ep-drawer" class="drawer"></div>
      ${clusterHtml}
      <h2>Findings &amp; Reproducible Incident Receipts (${incs.length})</h2>
      <div class="inc-list">${incHtml}</div>
    `;
    mount.querySelectorAll(".chip").forEach((b) => {
      b.onclick = () => { statusFilter = b.dataset.st; renderModel(rep); };
    });
    const sb = document.getElementById("search-box");
    sb.oninput = (e) => { searchTerm = e.target.value; renderModel(rep); };
    mount.querySelectorAll("tr.ep-row").forEach((tr) => {
      tr.addEventListener("click", () => {
        const ep = epsAll[Number(tr.dataset.ep)];
        openDrawer(rep, ep);
      });
    });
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
        const col = (s.fail || 0) > 0 ? "#ef4444" : (s.warn || 0) > 0 ? "#f59e0b" : "#22c55e";
        return `<span title="${esc(s.ts)}: ${s.pass}✓ ${s.warn}! ${s.fail}✗" style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${col};margin-right:3px"></span>`;
      }).join("");
      return `<tr>
        <td class="ep-name">${esc(m)}</td>
        <td style="font-family:var(--mono)">${arr.length}</td>
        <td style="font-family:var(--mono)">${esc(latest.ts || "—")}</td>
        <td>${dots}</td>
        <td style="font-family:var(--mono)"><span style="color:#86efac">${latest.pass||0}✓</span> / <span style="color:#fcd34d">${latest.warn||0}!</span> / <span style="color:#fca5a5">${latest.fail||0}✗</span></td>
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
<style>{_CSS}</style>
</head>
<body>
{_ZOAN_NAV if zoan_nav else ""}
<div class="wrap">
  <header class="hero">
    <div>
      <h1>{_esc(title)}</h1>
      <div class="sub">Live black-box, consensus, privacy, and local-referee endpoint verification · Updated {now}{feed_bit}</div>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="val">{len(reps)}</div><div class="lbl">Models</div></div>
      <div class="kpi"><div class="val">{total_eps}</div><div class="lbl">Endpoints</div></div>
      <div class="kpi"><div class="val" style="color:var(--pass)">{total_pass}</div><div class="lbl">Pass (No Flags)</div></div>
      <div class="kpi"><div class="val" style="color:var(--warn)">{total_warn}</div><div class="lbl">Warnings</div></div>
      <div class="kpi"><div class="val" style="color:var(--fail)">{total_fail}</div><div class="lbl">Failures</div></div>
      <div class="kpi"><div class="val">{total_inc}</div><div class="lbl">Incidents</div></div>
    </div>
  </header>

  <div id="model-tabs" class="tabs"></div>
  <div id="model-view"></div>
  {_render_noscript_summary(reps)}

  <details style="margin-top:30px">
    <summary style="cursor:pointer;font-size:15px;font-weight:600;color:#f8fafc">Probe Catalog Reference ({len(catalog_data)} probes across Tiers A / B / C)</summary>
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
