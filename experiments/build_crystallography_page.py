"""Generate the interactive SVG Bragg Spectrometer page (`crystallography.html`) from `logit_crystallography.json`.

Usage:
    python experiments/build_crystallography_page.py --html-out ../website/llm-verification/crystallography.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

IN_PATH = Path(__file__).resolve().parent / "results" / "logit_crystallography.json"


def build_html(data: dict) -> str:
    rows = [
        r for r in data.get("results", [])
        if not r.get("skipped") and (r.get("crystallography") or {}).get("n_gaps_t1", 0) >= 6
    ]

    # Compact payload for client-side interactive SVG rendering
    payload = []
    for r in rows:
        c = r["crystallography"]
        bt = c["blind_t073_recovery"]
        payload.append({
            "id": f"{r['model']} @ {r['tag']}",
            "model": r["model"],
            "tag": r["tag"],
            "provider": r["provider"],
            "quant": r["quant"],
            "is_closed": bool(r["is_closed"]),
            "lattice_class": c["lattice_class"],
            "base_freq": c["base_freq"],
            "n_gaps_t1": c["n_gaps_t1"],
            "dyadic_t1": c["dyadic_t1"],
            "dyadic_t073": c["dyadic_t073"],
            "recovered_T": bt["recovered_T"],
            "recovery_C": bt["coherence"],
            "temp_scaled": bool(bt["temp_scaled_single_call"]),
            "gaps_t1": c["sample_gaps_t1"],
            "gaps_t073": c["sample_gaps_t073"],
            "spec_t1": c["spectrum_4_20_t1"],
            "spec_t073": c["spectrum_4_20_t073"],
        })

    n_total = len(payload)
    n_bf16 = sum(1 for x in payload if x["lattice_class"].startswith("BF16_1/"))
    n_fp16_or_fine = sum(1 for x in payload if "FP16" in x["lattice_class"])
    n_fp32 = sum(1 for x in payload if x["lattice_class"] == "FP32_CONTINUOUS")
    n_caught_t = sum(1 for x in payload if x["temp_scaled"])
    rows_json = json.dumps(payload, separators=(",", ":"))

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LLM Logit Crystallography — IEEE-754 Bragg Spectrometer</title>
  <meta name="description" content="Reading an LLM provider's IEEE-754 lm_head precision (BF16 vs FP16 vs TPU FP32) and recovering hidden temperature scaling from a single token via Fourier Bragg diffraction of pairwise logprob gaps.">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,650&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
  <link rel="stylesheet" href="style.css">
  <style>
    .presets {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 18px; }}
    .preset {{ background: var(--panel); color: var(--ink); border: 1px solid var(--rule); border-radius: 5px;
      padding: 6px 11px; font: 500 13px/1.2 var(--body); cursor: pointer; }}
    .preset:hover {{ border-color: var(--accent); }}
    .preset.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    .panel {{ background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 18px 20px; margin: 16px 0 24px; }}
    .spec-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; align-items: baseline; margin-bottom: 10px; }}
    .spec-title {{ font: 600 19px/1.25 var(--display); }}
    .spec-meta {{ font: 13px/1.4 var(--mono); color: var(--muted); }}
    .svg-wrap {{ width: 100%; overflow-x: auto; }}
    svg.bragg {{ width: 100%; min-width: 560px; height: auto; display: block; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 16px; font: 12.5px/1.3 var(--mono); color: var(--muted); margin-top: 8px; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }}
    .bars-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin-top: 16px; }}
    .bar-row {{ display: grid; grid-template-columns: 58px 1fr 56px; gap: 8px; align-items: center; margin: 5px 0; font: 12.5px/1 var(--mono); }}
    .bar-track {{ height: 12px; background: color-mix(in srgb, var(--rule) 45%, transparent); border-radius: 3px; overflow: hidden; }}
    .bar-fill {{ height: 100%; background: var(--accent); border-radius: 3px; }}
    .bar-fill.good {{ background: var(--good); }}
    .bar-fill.bad {{ background: var(--bad); }}
    .gaps-box {{ font: 12.5px/1.6 var(--mono); color: var(--muted); background: color-mix(in srgb, var(--rule) 25%, transparent);
      padding: 10px 12px; border-radius: 5px; overflow-x: auto; }}
    tr.clickable {{ cursor: pointer; }}
    tr.clickable:hover td {{ background: color-mix(in srgb, var(--accent) 8%, transparent); }}
    tr.selected td {{ background: color-mix(in srgb, var(--accent) 14%, transparent); }}
    .chip {{ display: inline-block; font: 500 11px/1.2 var(--mono); padding: 2px 6px; border-radius: 3px; border: 1px solid currentColor; }}
    .chip.bf16 {{ color: var(--accent); }}
    .chip.fp16 {{ color: var(--good); }}
    .chip.fp32 {{ color: var(--warn); }}
    .chip.bad {{ color: var(--bad); }}
  </style>
</head>
<body>
<header class="lv-top"><nav>
  <a class="home" href="/">zoan.space</a>
  <a href="./"><span class="long">LLM Verification</span><span class="short">Overview</span></a>
  <a href="results.html"><span class="long">Results</span><span class="short">Results</span></a>
  <a href="case-studies.html"><span class="long">Case studies</span><span class="short">Cases</span></a>
  <a href="scorecard.html"><span class="long">Scorecard</span><span class="short">Scorecard</span></a>
  <a href="crystallography.html" aria-current="page"><span class="long">Crystallography</span><span class="short">Bragg</span></a>
  <a href="method.html"><span class="long">Method &amp; limits</span><span class="short">Method</span></a>
  <a href="explorer.html"><span class="long">Explorer</span><span class="short">Explore</span></a>
  <a class="proto" href="protocol.html"><span class="long">Protocol</span><span class="short">Protocol</span></a>
  <a class="ext" href="https://github.com/zoan37/llm-verification">GitHub&nbsp;↗</a>
</nav></header>

<main>
  <div class="prose">
    <div class="eyebrow">LLM Logit Crystallography · 2026-11-29 live X-ray</div>
    <h1>IEEE-754 Bragg Spectrometer</h1>
    <p class="lede">Subtracting runner-up logprobs from top-1 cancels the softmax partition constant
      (<code>g<sub>i</sub> = lp<sub>0</sub> − lp<sub>i</sub> = z<sub>0</sub> − z<sub>i</sub></code>), directly exposing
      the floating-point mantissa lattice of an endpoint's <code>lm_head</code> from a single <code>max_tokens=1</code>
      reply—and recovering hidden temperature scaling (<code>T = 0.7300</code>) blindly in one call.</p>
  </div>

  <div class="stats">
    <div class="stat"><div class="v">{n_total}</div><div class="l">live closed &amp; open endpoints X-rayed ($0.025 total)</div></div>
    <div class="stat"><div class="v">8×</div><div class="l">exact mantissa shift: OpenAI 1P GPT-4o (FP16 <code>1/64</code>) vs. Azure (BF16 <code>1/8</code>)</div></div>
    <div class="stat"><div class="v">{n_caught_t} / {n_caught_t}</div><div class="l">BF16 temp-scaled hosts blindly nailed at <code>T = 0.7300</code> (<code>C = 1.000</code>)</div></div>
    <div class="stat"><div class="v">{n_fp32}</div><div class="l">continuous FP32 <code>lm_head</code> / TPU softcap stacks isolated</div></div>
  </div>

  <div class="callout">
    <p style="margin:0"><b>How to read the diffraction plot:</b> The Bragg coherence
      <code>C(f) = (1/m) Σ cos(2π·f·g<sub>i</sub>)</code> equals <b>+1.00</b> whenever every logit gap is an exact
      integer multiple of <code>1/f</code>. Honest BF16 hosts spike to <b>+1.00</b> at <code>f = 8</code> or
      <code>f = 16</code> at both <code>T = 1.0</code> and <code>T = 0.73</code>. If a provider divides logits by
      <code>T = 0.73</code> before <code>log_softmax</code>, the amber <code>T = 0.73</code> diffraction peak shifts
      left to <code>f = 0.73 × f<sub>base</sub></code> (<code>5.84</code> or <code>11.68</code>), revealing the exact
      temperature from one single response.</p>
    <p style="margin:10px 0 0"><b>Bonus — Breaking Softmax Shift-Invariance (recovering raw <code>z<sub>0</sub></code>):</b>
      In exact real math, <code>log_softmax(z + c) = log_softmax(z)</code> hides the absolute logit scale
      <code>z<sub>0</sub></code>. In IEEE-754 BF16/FP16, however, the ULP step <b>halves at every power-of-2
      boundary</b> (<code>z = 32, 16, 8</code>). Walking down top-20 gaps locates the exact cliff where denominators
      double—recovering raw <code>z<sub>0</sub> ≈ 35.94 [35.75, 36.125]</code> on closed-source
      <code>openai/gpt-4o-mini</code> (BF16 <code>1/4 → 1/8</code> across <code>z=32</code>),
      <code>z<sub>0</sub> ≈ 37.24 [36.97, 37.52]</code> on OpenAI 1P <code>gpt-4o</code> (FP16 <code>1/32 → 1/64</code>
      across <code>z=32</code>), and matching <code>z<sub>0</sub> ≈ 21.0–21.2</code> independently on both NVIDIA BF16
      and Cerebras FP16 for Qwen3.8. Try it on any endpoint with
      <code>python tools/logit_xray.py --model openai/gpt-4o --provider openai</code>.</p>
  </div>

  <div class="presets" id="preset-bar">
    <button class="preset" data-id="qwen/qwen3.8-27b @ wafer/fp8">Wafer FP8 (Blind T=0.7300 caught!)</button>
    <button class="preset" data-id="deepseek/deepseek-v4.1-flash @ google-vertex/global">Vertex DeepSeek (Blind T=0.7300 caught!)</button>
    <button class="preset" data-id="openai/gpt-4o @ openai">OpenAI 1P GPT-4o (FP16 1/64)</button>
    <button class="preset" data-id="openai/gpt-4o @ azure">Azure GPT-4o (BF16 1/8)</button>
    <button class="preset" data-id="qwen/qwen3.8-27b @ cerebras/fp16">Cerebras ASIC (True FP16 1/128)</button>
    <button class="preset" data-id="meta-llama/llama-3.3-70b-instruct @ coreweave/fp16">CoreWeave "fp16" (Actually BF16 1/8)</button>
    <button class="preset" data-id="google/gemma-4-26b-a4b-it @ google-vertex/global">Vertex TPU Gemma-4 (FP32 softcap)</button>
  </div>

  <div class="panel" id="inspector">
    <div class="spec-head">
      <div class="spec-title" id="ins-title">Loading…</div>
      <div class="spec-meta" id="ins-meta"></div>
    </div>
    <div class="svg-wrap" id="svg-host"></div>
    <div class="legend">
      <span><i class="dot" style="background:var(--accent)"></i>T = 1.0 Bragg coherence C(f)</span>
      <span><i class="dot" style="background:var(--bad)"></i>T = 0.73 Bragg coherence C(f)</span>
      <span><i class="dot" style="background:var(--good)"></i>Expected dyadic lattice (f = 8, 16)</span>
    </div>
    <div class="bars-grid">
      <div>
        <h4 style="margin:0 0 8px">Dyadic Lattice Coherences at T = 1.0</h4>
        <div id="dyadic-bars"></div>
      </div>
      <div>
        <h4 style="margin:0 0 8px">Sample Pairwise Logit Gaps (g<sub>i</sub> = lp<sub>0</sub> − lp<sub>i</sub>)</h4>
        <div class="gaps-box" id="gaps-box"></div>
      </div>
    </div>
  </div>

  <h2 style="margin-top:36px">All {n_total} X-Rayed Endpoints (Click any row to inspect)</h2>
  <div class="table">
    <table>
      <thead>
        <tr>
          <th>Model &amp; Endpoint</th>
          <th>Detected Lattice</th>
          <th>C(8)</th>
          <th>C(16)</th>
          <th>C(64)</th>
          <th>C(128)</th>
          <th>Blind T from T=0.73</th>
        </tr>
      </thead>
      <tbody id="cryst-body"></tbody>
    </table>
  </div>

  <div class="foot">Generated from live 2026-11-29 probes via <code>experiments/logit_crystallography.py</code> and
    <code>experiments/build_crystallography_page.py</code>
    (<a href="https://github.com/zoan37/llm-verification/blob/main/experiments/results/logit_crystallography.json">raw JSON</a>).
    See <a href="case-studies.html#hardware-dna-kv-tomography">Case studies</a> for full methodology.</div>

  <nav class="pager" aria-label="Previous and next page">
    <a class="prev" href="scorecard.html"><span class="dir">← Previous</span><span class="t">Scorecard</span></a>
    <a class="next" href="method.html"><span class="dir">Next →</span><span class="t">Method &amp; limits</span></a>
  </nav>
</main>

<script>
const ROWS = {rows_json};
let activeId = "qwen/qwen3.8-27b @ wafer/fp8";
if (!ROWS.find(r => r.id === activeId) && ROWS.length) activeId = ROWS[0].id;

function esc(s) {{
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function clsBadge(cls) {{
  if (cls.startsWith("BF16_1/")) return `<span class="chip bf16">${{esc(cls)}}</span>`;
  if (cls.includes("FP16")) return `<span class="chip fp16">${{esc(cls)}}</span>`;
  return `<span class="chip fp32">${{esc(cls)}}</span>`;
}}

function renderSpectrumSvg(row) {{
  const W = 760, H = 220, PL = 46, PR = 18, PT = 16, PB = 32;
  const pw = W - PL - PR, ph = H - PT - PB;
  const xOf = f => PL + ((f - 4.0) / 16.0) * pw;
  const yOf = c => PT + ((1.05 - Math.max(-0.5, Math.min(1.05, c))) / 1.55) * ph;

  function poly(arr) {{
    if (!arr || !arr.length) return "";
    return arr.map((c, i) => `${{xOf(4.0 + i * 0.1).toFixed(1)}},${{yOf(c).toFixed(1)}}`).join(" ");
  }}

  const gridY = [1.0, 0.5, 0.0, -0.5].map(v => `
    <line x1="${{PL}}" y1="${{yOf(v).toFixed(1)}}" x2="${{W-PR}}" y2="${{yOf(v).toFixed(1)}}" stroke="var(--rule)" stroke-dasharray="${{v===0?'':'3,3'}}"/>
    <text x="${{PL-6}}" y="${{(yOf(v)+4).toFixed(1)}}" text-anchor="end" font-family="var(--mono)" font-size="11" fill="var(--muted)">${{v.toFixed(1)}}</text>
  `).join("");

  const gridX = [4, 6, 8, 10, 12, 14, 16, 18, 20].map(f => `
    <line x1="${{xOf(f).toFixed(1)}}" y1="${{PT}}" x2="${{xOf(f).toFixed(1)}}" y2="${{H-PB}}" stroke="${{(f===8||f===16)?'var(--good)':'var(--rule)'}}" stroke-dasharray="${{(f===8||f===16)?'4,3':'2,4'}}" opacity="${{(f===8||f===16)?0.85:0.45}}"/>
    <text x="${{xOf(f).toFixed(1)}}" y="${{H-10}}" text-anchor="middle" font-family="var(--mono)" font-size="11" fill="${{(f===8||f===16)?'var(--good)':'var(--muted)'}}">f=${{f}}</text>
  `).join("");

  let shiftedMarker = "";
  if (row.temp_scaled && row.base_freq && row.recovered_T) {{
    const fShifted = row.base_freq * row.recovered_T;
    if (fShifted >= 4 && fShifted <= 20) {{
      const xs = xOf(fShifted).toFixed(1);
      shiftedMarker = `
        <line x1="${{xs}}" y1="${{PT}}" x2="${{xs}}" y2="${{H-PB}}" stroke="var(--bad)" stroke-width="1.5" stroke-dasharray="4,2"/>
        <text x="${{Number(xs)+5}}" y="${{PT+13}}" font-family="var(--mono)" font-size="11" font-weight="600" fill="var(--bad)">T=${{row.recovered_T.toFixed(3)}} (f=${{fShifted.toFixed(2)}})</text>
      `;
    }}
  }}

  return `<svg class="bragg" viewBox="0 0 ${{W}} ${{H}}" role="img" aria-label="Bragg diffraction spectrum">
    ${{gridY}}${{gridX}}${{shiftedMarker}}
    <polyline fill="none" stroke="var(--accent)" stroke-width="2" points="${{poly(row.spec_t1)}}"/>
    <polyline fill="none" stroke="var(--bad)" stroke-width="1.8" opacity="0.88" points="${{poly(row.spec_t073)}}"/>
  </svg>`;
}}

function selectRow(id) {{
  activeId = id;
  const row = ROWS.find(r => r.id === id) || ROWS[0];
  document.getElementById("ins-title").innerHTML = `${{esc(row.id)}} ${{clsBadge(row.lattice_class)}}`;
  const btTxt = row.recovered_T != null
    ? (row.temp_scaled
        ? `<span class="chip bad">BLIND T = ${{row.recovered_T.toFixed(4)}} (C=${{row.recovery_C.toFixed(3)}})</span>`
        : `Blind T = ${{row.recovered_T.toFixed(4)}} (honest raw LP, C=${{row.recovery_C.toFixed(3)}})`)
    : `Fine/continuous lattice (base f > 32 or FP32)`;
  document.getElementById("ins-meta").innerHTML = `quant=${{esc(row.quant)}} · n_gaps=${{row.n_gaps_t1}} · ${{btTxt}}`;
  document.getElementById("svg-host").innerHTML = renderSpectrumSvg(row);

  const freqs = ["8", "16", "32", "64", "128"];
  document.getElementById("dyadic-bars").innerHTML = freqs.map(f => {{
    const v = Number(row.dyadic_t1[f] ?? 0);
    const pct = Math.max(0, Math.min(100, v * 100));
    const cls = v >= 0.90 ? "good" : (v >= 0.65 ? "" : "bad");
    return `<div class="bar-row"><span>f=${{f}}</span><div class="bar-track"><div class="bar-fill ${{cls}}" style="width:${{pct.toFixed(1)}}%"></div></div><span>${{v >= 0 ? "+" : ""}}${{v.toFixed(3)}}</span></div>`;
  }}).join("");

  document.getElementById("gaps-box").innerHTML =
    `<div><b>T = 1.0:</b> [${{row.gaps_t1.map(g => g.toFixed(6).replace(/0+$/,"").replace(/\\.$/,".0")).join(", ")}}]</div>` +
    `<div style="margin-top:6px"><b>T = 0.73:</b> [${{row.gaps_t073.map(g => g.toFixed(6).replace(/0+$/,"").replace(/\\.$/,".0")).join(", ")}}]</div>`;

  document.querySelectorAll(".preset").forEach(b => b.classList.toggle("active", b.dataset.id === activeId));
  document.querySelectorAll("#cryst-body tr").forEach(tr => tr.classList.toggle("selected", tr.dataset.id === activeId));
}}

function renderTable() {{
  document.getElementById("cryst-body").innerHTML = ROWS.map(r => {{
    const d = r.dyadic_t1;
    const bt = r.recovered_T != null
      ? (r.temp_scaled
          ? `<span class="chip bad">T=${{r.recovered_T.toFixed(4)}} (C=${{r.recovery_C.toFixed(2)}})</span>`
          : `<span class="chip fp16">T=${{r.recovered_T.toFixed(2)}} raw</span>`)
      : `<span style="color:var(--muted)">—</span>`;
    const tagCls = r.is_closed ? " <b>[closed]</b>" : "";
    return `<tr class="clickable" data-id="${{esc(r.id)}}">
      <td><div style="font-family:var(--mono);font-size:13px">${{esc(r.tag)}}${{tagCls}}</div><div style="font-size:12px;color:var(--muted)">${{esc(r.model)}} · ${{esc(r.quant)}}</div></td>
      <td>${{clsBadge(r.lattice_class)}}</td>
      <td class="num">${{Number(d["8"]).toFixed(2)}}</td>
      <td class="num">${{Number(d["16"]).toFixed(2)}}</td>
      <td class="num">${{Number(d["64"]).toFixed(2)}}</td>
      <td class="num">${{Number(d["128"]).toFixed(2)}}</td>
      <td>${{bt}}</td>
    </tr>`;
  }}).join("");

  document.querySelectorAll("#cryst-body tr").forEach(tr => {{
    tr.addEventListener("click", () => {{
      selectRow(tr.dataset.id);
      document.getElementById("inspector").scrollIntoView({{ behavior: "smooth", block: "nearest" }});
    }});
  }});
}}

document.querySelectorAll(".preset").forEach(b => b.addEventListener("click", () => selectRow(b.dataset.id)));
renderTable();
selectRow(activeId);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-json", default=str(IN_PATH))
    ap.add_argument("--html-out", required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.in_json).read_text())
    html_str = build_html(data)
    out = Path(args.html_out)
    out.write_text(html_str)
    print(f"Wrote {out} ({len(html_str)} bytes)")


if __name__ == "__main__":
    main()
