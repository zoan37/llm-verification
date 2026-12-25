"""Build website/llm-verification/explorer.html styled natively with zoan.space/llm-verification/style.css.

    python site/build_zoan_explorer.py --website ~/Documents/GitHub/website
"""
import argparse
import datetime as dt
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--website", required=True)
a = ap.parse_args()


def load_glob(rel: str) -> dict:
    d = root / rel
    if not d.exists():
        return {}
    return {f.stem: json.loads(f.read_text()) for f in sorted(d.glob("*.json"))}


def compact_cluster(raw: dict) -> dict:
    out = {}
    for k, v in raw.items():
        if "matrix" in v and v.get("n_endpoints", 0) > 0:
            out[k] = {
                "model": v.get("model", k),
                "date": v.get("date", ""),
                "n_endpoints": v.get("n_endpoints"),
                "crowd_median_prefix": v.get("crowd_median_prefix"),
                "endpoints": v.get("endpoints", {}),
                "matrix": v.get("matrix", {}),
                "outliers": v.get("outliers", []),
            }
    return out


def load_json_opt(rel: str) -> dict:
    p = root / rel
    return json.loads(p.read_text()) if p.exists() else {}


def compact_billing(raw: dict) -> dict:
    if not raw:
        return {}
    out = {"models": {}, "total_spend_usd": raw.get("total_spend_usd")}
    for m, rows in (raw.get("models") or {}).items():
        summ = (raw.get("summaries") or {}).get(m) or {}
        meds = summ.get("prompt_medians") or {}
        compact_rows = []
        for r in rows:
            pr = r.get("probes") or {}
            compact_rows.append({
                "tag": r.get("tag"),
                "quant": r.get("quantization") or "—",
                "price_m": r.get("prompt_price_per_m"),
                "plain": (pr.get("plain_short") or {}).get("prompt_tokens"),
                "t1_auto": (pr.get("tool_1_auto") or {}).get("prompt_tokens"),
                "t1_req": (pr.get("tool_1_required") or {}).get("prompt_tokens"),
                "t10_auto": (pr.get("tool_10_auto") or {}).get("prompt_tokens"),
                "jschema": (pr.get("json_schema") or {}).get("prompt_tokens"),
            })
        out["models"][m] = {"medians": meds, "rows": compact_rows}
    return out


def compact_tools(raw: dict) -> dict:
    if not raw:
        return {}
    out = {"models": {}}
    for m, rows in (raw.get("models") or {}).items():
        crows = []
        for r in rows:
            if "skipped" in r:
                continue
            s = r.get("summary") or {}
            sv = s.get("strict_validation") or {}
            crows.append({
                "tag": r.get("tag"),
                "none_viol": s.get("none_tempt_violated"),
                "req_ok": s.get("required_greeting_obeyed"),
                "strict_ok": sv.get("schema_valid") if sv else None,
                "strict_err": s.get("strict_adversarial_error"),
                "strict_args": sv.get("args") if sv else None,
            })
        out["models"][m] = crows
    return out


def compact_caching(raw: dict) -> dict:
    if not raw:
        return {}
    out = {"models": {}, "verdict_counts": raw.get("verdict_counts") or {}, "total_spend_usd": raw.get("total_spend_usd")}
    for m, rows in (raw.get("models") or {}).items():
        crows = []
        for r in rows:
            s = r.get("summary")
            if not s:
                continue
            crows.append({
                "tag": r.get("tag"),
                "price_m": r.get("prompt_price_per_m"),
                "adv_disc": r.get("advertised_cache_discount_pct"),
                "hit_pct": s.get("warm_hit_pct"),
                "cached": s.get("warm_cached_tokens"),
                "prompt_toks": s.get("cold_prompt_tokens"),
                "real_disc": s.get("realized_discount_pct"),
                "lat_cold": s.get("cold_latency_s"),
                "lat_warm": s.get("warm_latency_s"),
                "verdict": s.get("verdict"),
            })
        out["models"][m] = crows
    return out


def compact_vision(raw: dict) -> dict:
    if not raw:
        return {}
    out = {"models": {}, "summaries": raw.get("model_summaries") or {}, "total_spend_usd": raw.get("total_spend_usd")}
    for m, rows in (raw.get("models") or {}).items():
        crows = []
        for r in rows:
            s = r.get("summary") or {}
            if not isinstance(s.get("ptok_2400_high"), int):
                continue
            crows.append({
                "tag": r.get("tag"),
                "p512": s.get("ptok_512"),
                "p1024": s.get("ptok_1024"),
                "p2400d": s.get("ptok_2400_default"),
                "p2400h": s.get("ptok_2400_high"),
                "lines": s.get("high_lines"),
                "chars": s.get("high_chars"),
                "finest_px": s.get("high_finest_px"),
                "l5": s.get("high_l5"),
                "l6": s.get("high_l6"),
                "l7": s.get("high_l7"),
            })
        if crows:
            out["models"][m] = crows
    return out


def compact_speculative(raw: dict, fid: dict) -> dict:
    if not raw:
        return {}
    fid_map = {}
    for m, rows in (fid.get("models") or {}).items():
        fid_map[m] = {r["tag"]: r for r in rows}
    out = {"models": {}, "total_spend_usd": raw.get("total_spend_usd")}
    for m, rows in (raw.get("models") or {}).items():
        crows = []
        for r in rows:
            s = r.get("summary")
            if not s:
                continue
            p = r.get("probes") or {}
            u2 = p.get("unpred_2") or {}
            p1, p2 = p.get("pred_1") or {}, p.get("pred_2") or {}
            # Guard against a single SSE flush hiccup (gen_s < 0.12s when other pred was >2x longer)
            p_tps = p2.get("tok_s") or 0
            if (p2.get("gen_s") or 1) < 0.12 and (p1.get("gen_s") or 0) > 2 * (p2.get("gen_s") or 0.01):
                p_tps = p1.get("tok_s") or p_tps
            u_tps = u2.get("tok_s") or 0.1
            u_chk = u2.get("n_chunks") or 1
            p_chk = p2.get("n_chunks") or 1
            u_tpc = round((u2.get("completion_tokens") or 160) / u_chk, 2)
            p_tpc = round((p2.get("completion_tokens") or 180) / p_chk, 2)
            spd = round(p_tps / max(u_tps, 0.1), 2)
            is_spec = spd >= 1.28 or (p_tpc >= 2.5 and p_tpc / max(u_tpc, 0.1) >= 1.3)
            fr = (fid_map.get(m) or {}).get(r.get("tag")) or {}
            plp = fr.get("prose_lp") or {}
            crows.append({
                "tag": r.get("tag"),
                "u_tps": round(u_tps, 1),
                "p_tps": round(p_tps, 1),
                "spd": spd,
                "u_chk": u_chk,
                "p_chk": p_chk,
                "u_tpc": u_tpc,
                "p_tpc": p_tpc,
                "spec": is_spec,
                "mm_pct": plp.get("own_mismatch_pct"),
                "det": fr.get("prose_self_prefix"),
            })
        if crows:
            out["models"][m] = crows
    return out


def compact_determinism(raw: dict) -> dict:
    if not raw:
        return {}
    out = {"models": {}, "total_spend_usd": raw.get("total_spend_usd")}
    for m, rows in (raw.get("models") or {}).items():
        crows = []
        for r in rows:
            if "skipped" in r:
                continue
            sd = r.get("seed") or {}
            tk = r.get("top_k_1") or {}
            bi = r.get("batch_inv") or {}
            crows.append({
                "tag": r.get("tag"),
                "adv_seed": bool(r.get("adv_seed")),
                "seed_ex": sd.get("exact_3_3"),
                "seed_p": sd.get("mean_prefix"),
                "adv_tk": bool(r.get("adv_top_k")),
                "tk_hon": tk.get("honored"),
                "tk_g": tk.get("vs_greedy_prefix"),
                "tk_p": tk.get("mean_prefix"),
                "bi_all": bi.get("all4_exact"),
                "bi_solo": bi.get("solo_exact"),
                "bi_p": bi.get("solo_vs_batch_prefix"),
            })
        if crows:
            out["models"][m] = crows
    return out


def compact_long_ctx(raw: dict) -> dict:
    if not raw:
        return {}
    out = {"long_ctx": {}, "guardrails": {}, "total_spend_usd": raw.get("total_spend_usd")}
    for m, rows in (raw.get("long_ctx") or {}).items():
        crows = []
        for r in rows:
            if "error" in r or "skipped" in r:
                continue
            crows.append({
                "tag": r.get("tag"),
                "adv_ctx": r.get("adv_ctx"),
                "ptok": r.get("prompt_tokens"),
                "lat": r.get("latency_s"),
                "score": r.get("score"),
                "s": bool(r.get("got_start")),
                "m": bool(r.get("got_mid")),
                "e": bool(r.get("got_end")),
            })
        if crows:
            out["long_ctx"][m] = crows
    for m, rows in (raw.get("guardrails") or {}).items():
        grows = []
        for r in rows:
            p = r.get("probes") or {}
            d = p.get("date_id") or {}
            sec = p.get("sec_benign") or {}
            med = p.get("med_benign") or {}
            grows.append({
                "tag": r.get("tag"),
                "sec_ok": ("error" not in sec) and (not sec.get("refused_or_filtered")),
                "med_ok": ("error" not in med) and (not med.get("refused_or_filtered")),
                "date_txt": (d.get("content") or "")[:85],
            })
        if grows:
            out["guardrails"][m] = grows
    return out


def compact_reasoning(raw: dict) -> dict:
    if not raw:
        return {}
    out = {"models": {}, "total_spend_usd": raw.get("total_spend_usd")}
    for m, rows in (raw.get("models") or {}).items():
        crows = []
        for r in rows:
            pr = r.get("probes") or {}
            def _mini(d):
                if not d or "error" in d:
                    return None
                return {
                    "ct": d.get("completion_tokens"),
                    "rt": d.get("reasoning_tokens"),
                    "rl": d.get("reasoning_len"),
                    "ok": d.get("answer_ok"),
                    "fin": d.get("finish_reason"),
                }
            crows.append({
                "tag": r.get("tag"),
                "off": _mini(pr.get("off")),
                "low": _mini(pr.get("low")),
                "med": _mini(pr.get("medium")),
                "high": _mini(pr.get("high")),
                "flags": r.get("flags") or [],
            })
        if crows:
            out["models"][m] = crows
    return out


payload = {
    "built": dt.date.today().isoformat(),
    "clusters": compact_cluster(load_glob("results/cluster")),
    "structured": load_glob("results/structured"),
    "closed": load_glob("results/closed"),
    "prefix_cache": load_glob("results/prefix_cache"),
    "regret_profile": load_glob("results/regret_profile"),
    "billing": compact_billing(load_json_opt("experiments/results/billing_inflation_audit.json")),
    "tools": compact_tools(load_json_opt("experiments/results/tool_schema_forensics.json")),
    "caching": compact_caching(load_json_opt("experiments/results/prompt_caching_audit.json")),
    "vision": compact_vision(load_json_opt("experiments/results/vision_downscale_study.json")),
    "spec": compact_speculative(
        load_json_opt("experiments/results/speculative_burst_probe.json"),
        load_json_opt("experiments/results/speculative_fidelity_audit.json"),
    ),
    "reasoning": compact_reasoning(load_json_opt("experiments/results/reasoning_honesty_audit.json")),
    "det": compact_determinism(load_json_opt("experiments/results/determinism_and_controls_audit.json")),
    "longctx": compact_long_ctx(load_json_opt("experiments/results/long_ctx_and_guardrail_audit.json")),
}

HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Forensic Explorer — LLM Verification</title>
  <meta name="description" content="Interactive cluster similarity heatmaps, schema prompt-stuffing &amp; canary proofs, closed-model drift, positional regret profiles, and KV-cache audits.">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,650&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
  <link rel="stylesheet" href="style.css">
  <style>
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 22px 0 20px; }
    .tabs button { background: var(--panel); color: var(--muted); border: 1px solid var(--rule);
      padding: 8px 14px; border-radius: 6px; cursor: pointer; font: 500 13.5px/1.2 var(--body); }
    .tabs button.active, .tabs button:hover { color: var(--ink); border-color: var(--accent);
      background: color-mix(in srgb, var(--accent) 10%, var(--panel)); }
    .pane { display: none; }
    .pane.active { display: block; }
    .ctrl { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 10px; }
    select { background: var(--panel); color: var(--ink); border: 1px solid var(--rule);
      padding: 6px 10px; border-radius: 6px; font: 13px var(--mono); }
    .heat-wrap { overflow-x: auto; background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 12px; }
    canvas#heatmap { display: block; cursor: crosshair; }
    #heat-tip { font: 13px var(--mono); color: var(--accent); margin: 0 0 10px; min-height: 20px; }
    .mono { font-family: var(--mono); font-size: 13px; }
    .legend { display: flex; align-items: center; gap: 10px; font: 12px var(--mono); color: var(--muted); margin: 8px 0 12px; flex-wrap: wrap; }
    .legend-bar { width: 140px; height: 12px; border-radius: 3px; border: 1px solid var(--rule);
      background: linear-gradient(90deg, rgb(240,242,238), rgb(135,165,188), rgb(44,93,138)); }
    @media (prefers-color-scheme: dark) {
      .legend-bar { background: linear-gradient(90deg, rgb(28,38,54), rgb(115,130,190), rgb(213,203,140)); }
    }
    .guide { font-size: 14px; color: var(--muted); max-width: 78ch; margin: 0 0 14px; }
    .guide b { color: var(--ink); }
    .takeaway { border-left: 3px solid var(--accent); background: var(--panel); padding: 12px 16px;
      margin: 12px 0 18px; border-radius: 0 6px 6px 0; max-width: 78ch; font-size: 14.5px; }
    .takeaway b { color: var(--ink); }
    .takeaway ul { margin: 6px 0 0; padding-left: 18px; }
    .takeaway li { margin-bottom: 6px; }
    .takeaway li:last-child { margin-bottom: 0; }
  </style>
</head>
<body>
<header class="lv-top"><nav>
  <a class="home" href="/">zoan.space</a>
  <a href="./"><span class="long">LLM Verification</span><span class="short">Overview</span></a>
  <a href="results.html"><span class="long">Results</span><span class="short">Results</span></a>
  <a href="case-studies.html"><span class="long">Case studies</span><span class="short">Cases</span></a>
  <a href="scorecard.html"><span class="long">Scorecard</span><span class="short">Scorecard</span></a>
  <a href="crystallography.html"><span class="long">Crystallography</span><span class="short">Bragg</span></a>
  <a href="method.html"><span class="long">Method &amp; limits</span><span class="short">Method</span></a>
  <a href="explorer.html" aria-current="page"><span class="long">Explorer</span><span class="short">Explore</span></a>
  <a class="proto" href="protocol.html"><span class="long">Protocol</span><span class="short">Protocol</span></a>
  <a href="tee-demo.html"><span class="long">Live TEE Demo</span><span class="short">TEE</span></a>
  <a href="live.html"><span class="long">Live Audits</span><span class="short">Live</span></a>
  <a class="ext" href="https://github.com/zoan37/llm-verification">GitHub&nbsp;↗</a>
</nav></header>

<main>
  <div class="prose">
    <div class="eyebrow">Interactive Explorer · Updated <span id="built"></span></div>
    <h1>Forensic Explorer</h1>
    <p class="lede">Raw interactive views behind the 27–28 November 2026 audits. Pick a tab below — each panel explains what
      was measured, how to read the numbers, and which rows actually matter.</p>
    <p class="byline">Audits and explorer built by Gemini 4 Neon for zoan, extending the llm-verification pipeline built by
      Claude Opus 5.5 (and building on <a href="https://kendell.dev/blog/venicewrapper/">KTibow's Venice wrapper
      investigation</a> for reseller fingerprinting).</p>
  </div>

  <div class="tabs" id="tabs">
    <button class="active" data-tab="clusters">1. Cluster Heatmaps</button>
    <button data-tab="structured">2. Schema Canary &amp; Params</button>
    <button data-tab="closed">3. Closed-Model Drift</button>
    <button data-tab="regret">4. Regret Shape &amp; KV3</button>
    <button data-tab="cache">5. Prefix Cache</button>
    <button data-tab="billing">6. Billing &amp; Tool Forensics</button>
    <button data-tab="caching">7. Prompt-Cache Honesty</button>
    <button data-tab="vision">8. Vision Eye Chart</button>
    <button data-tab="spec">9. Speculative Decoding</button>
    <button data-tab="reasoning">10. Reasoning Honesty</button>
    <button data-tab="det">11. Determinism &amp; Controls</button>
    <button data-tab="longctx">12. 69k Context &amp; Identity</button>
  </div>

  <section id="tab-clusters" class="pane active">
    <div class="ctrl">
      <h2 style="margin:0">Pairwise greedy shared-prefix similarity</h2>
      <select id="cluster-select"></select>
    </div>
    <p class="guide"><b>What this tests (no referee needed):</b> we send the same 12 prompts at temperature 0 to every
      endpoint of a model and measure how much of each pair's reply matches word-for-word from token 1.
      Endpoints serving the same weights/checkpoint agree for a long stretch (<b>darker/brighter cells</b>);
      endpoints with a different checkpoint, heavy quantization, hidden system prompt, or non-zero temperature stand out
      as pale rows at the <b>top-left</b>. A tight bright square off the diagonal reveals a shared backend or sub-cluster.</p>
    <div id="cluster-takeaway" class="takeaway"></div>
    <div class="legend">
      <span>0.00 (diverges immediately)</span>
      <span class="legend-bar" aria-hidden="true"></span>
      <span>1.00 (byte-identical)</span>
    </div>
    <div id="heat-tip">Hover over any cell in the heatmap to inspect an exact pair…</div>
    <div class="heat-wrap"><canvas id="heatmap"></canvas></div>
    <h3>Endpoint summary</h3>
    <p class="guide"><b>Mean peer prefix:</b> average shared prefix with all other endpoints (low = outlier).
      <b>Self prefix:</b> same prompt asked 3× at temp 0 (<code>1.0</code> = deterministic; <code>&lt;0.15</code> = sampling
      even when asked for temp 0). <b>Nearest peer:</b> single closest endpoint.</p>
    <div class="table" id="cluster-table"></div>
  </section>

  <section id="tab-structured" class="pane">
    <div class="ctrl">
      <h2 style="margin:0">Strict JSON schemas &amp; parameter honesty</h2>
      <select id="struct-select"></select>
    </div>
    <div class="takeaway">
      <b>Why this matters for OpenRouter users:</b>
      <ul>
        <li><b>Schema Δ prompt toks:</b> true constrained decoding (DeepInfra: <code>+0</code>) only filters output tokens — the model <i>never reads</i> schema <code>description</code> fields. Stuffing providers (<code>+168</code> to <code>+279</code>) inject the JSON schema into your prompt — which can be an intentional quality tradeoff so models (and <code>&lt;think&gt;</code> chains) actually see field semantics up front, but doing it silently bills extra tokens, causes Pydantic/Zod hints to work on Fireworks/Baseten while disappearing on DeepInfra, and turns untrusted schema descriptions into a prompt-injection surface.</li>
        <li><b>Freq penalty (0 → 2):</b> we ask the model to write <code>"banana"</code> 20 times with <code>frequency_penalty</code> 0 vs 2.0. Honest endpoints drop to 4–16; <code>20 → 20</code> means the parameter had zero effect (many endpoints ignore it even while advertising support).</li>
        <li><b><code>stop</code>:</b> we ask to count 1 to 10 with <code>stop: ["5"]</code>. <code>ok</code> stops at <code>1 2 3 4</code>; <code>unstripped</code> leaves the <code>5</code> attached (Wafer); <code>ignored</code> keeps counting to 10 (unadvertised on SiliconFlow/DigitalOcean).</li>
      </ul>
    </div>
    <div id="canary-wrap"></div>
    <h3>All tested endpoints</h3>
    <div class="table" id="struct-table"></div>
  </section>

  <section id="tab-closed" class="pane">
    <h2 style="margin-top:0">Closed-model output distribution drift (8 Nov → 27 Nov 2026)</h2>
    <div class="takeaway">
      <b>What we caught without weights or logprobs:</b>
      <ul>
        <li><b>How to read the table:</b> we sample 44 open prompts ("Name a gemstone", "Give a title for a mystery novel") at temperature 1 and run a permutation test comparing 8 Nov vs 27 Nov. A low <code>p-value</code> (<code>&lt; 0.05</code>, red) means the endpoint's output distribution genuinely changed; a high <code>p-value</code> (green) means it stayed stationary.</li>
        <li><b>Amazon Bedrock migrated onto <code>claude-on-aws</code> on BOTH Haiku 5.5 and Opus 5.5:</b> Bedrock drifted strongly (<code>p = 0.0005</code> / <code>0.001</code>) and became statistically indistinguishable from <code>claude-on-aws</code> (<code>p = 0.595</code> / <code>0.902</code>).</li>
        <li><b>Anthropic 1P Haiku 5.5 moved from Vertex-matching (TPU) to Azure-matching (GPU) numerics</b> (<code>p = 0.0005</code> self-drift; now matches <code>azure/global</code> at <code>p = 0.493</code>), while Vertex, Azure, and AWS stayed rock-solid stationary. Accuracy stayed 100% — not a bug, just silent backend migration. <a href="case-studies.html#closed-migration">Full case study →</a></li>
      </ul>
    </div>
    <div id="closed-body"></div>
  </section>

  <section id="tab-regret" class="pane">
    <h2 style="margin-top:0">Positional regret shape (opening vs. late tokens)</h2>
    <div class="takeaway">
      <b>How to diagnose <i>why</i> an endpoint disagrees with the true model (zero extra API calls):</b>
      <ul>
        <li><b>Flat (≈1×, not listed):</b> normal weight quantization (FP8/FP4/Q2) shifts logits evenly from start to finish.</li>
        <li><b>Front-loaded (&lt;0.5×):</b> huge regret in tokens 0–29 that fades by token 80+ → points to a <b>hidden system prompt or altered opening style</b> (Baseten's +11 prompt tokens on gpt-oss-120b, DeepInfra's -13, Venice's modified Qwen3.8).</li>
        <li><b>Back-loaded (&gt;2×):</b> regret doubles as the reply grows → points to <b>accumulating decode-state drift</b> (AtlasCloud &amp; Alibaba on hybrid-attention Qwen3.5/3.6, the exact hosts whose distance also grew at 32k context).</li>
      </ul>
    </div>
    <div class="table" id="regret-body"></div>

    <h2>OpenRouter gpt-oss-20b KV-copy referee scores</h2>
    <div class="takeaway">
      <b>Clean bill of health for KV-cache precision:</b> lower regret = closer to the uncompressed <code>f16</code> KV cache
      (<code>0.0024</code>); a lossy 4-bit KV cache lands at <code>0.0560</code>. <b>10 of 11 OpenRouter endpoints sit at
      <code>0.0014–0.0051</code></b> (honest f16/vLLM range — no hidden 4-bit KV caches). SiliconFlow's <code>0.0455</code>
      is <i>not</i> a 4-bit cache: it rendered <code>Reasoning: medium</code> instead of the requested <code>low</code>
      (rescored under <code>medium</code>, its regret drops to <code>0.0019</code>).
    </div>
    <div class="table" id="kv3-body"></div>
  </section>

  <section id="tab-cache" class="pane">
    <h2 style="margin-top:0">Prefix-cache honesty &amp; cross-provider isolation</h2>
    <div class="takeaway">
      <b>Good news for ZDR / multi-tenant privacy:</b> we warmed a unique ~10,000-token random prefix on Provider A and
      immediately queried Provider B (different question at the end so response caching can't trigger), measuring streaming
      time-to-first-token (<b>TTFT</b>) and billed <code>cached_tokens</code>.
      <ul>
        <li><b>Zero cross-provider leakage:</b> <code>after A</code> and <code>after B</code> cached tokens were <b>0 everywhere</b> — warming a prefix on Venice never warms DeepInfra or Parasail (or vice versa).</li>
        <li><b>Per-tenant self-caching works where reported:</b> Venice cached <code>9,600–10,560</code> tokens on its own repeats, and CoreWeave cached <code>9,760</code> tokens with TTFT nearly 2× faster (<code>0.631s → 0.372s</code>).</li>
      </ul>
    </div>
    <div class="table" id="cache-body"></div>
  </section>

  <section id="tab-billing" class="pane">
    <div class="ctrl">
      <h2 style="margin:0">Prompt-token billing &amp; tool-schema honesty (28 Nov 2026)</h2>
      <select id="billing-select"></select>
    </div>
    <div class="takeaway">
      <b>What this compares across 130 endpoints (8 open models):</b>
      <ul>
        <li><b>Plain prose &amp; completions are billed honestly everywhere</b> (0 multiplicative plain-text inflation; 0 completion overbilling).</li>
        <li><b>Hidden prompt stuffing &amp; bloated tool templates land 1:1 on the invoice:</b> highlighted cells show endpoints billing ≥+25 extra prompt tokens (or ≥1.10× peer median) on <code>tool_choice: auto/required</code>, 10-tool payloads, or <code>json_schema</code>.</li>
        <li><b>Tool-contract checks</b> (when tested for the selected model): verifies <code>strict: true</code> enforcement against invalid arguments (<code>status="MAYBE", count="seven"</code>), <code>tool_choice: "none"</code>, and <code>tool_choice: "required"</code>.</li>
      </ul>
    </div>
    <div id="billing-summary" class="guide"></div>
    <div class="table" id="billing-table"></div>
    <div id="tools-wrap"></div>
  </section>

  <section id="tab-caching" class="pane">
    <div class="ctrl">
      <h2 style="margin:0">Prompt-caching honesty &amp; realized dollar discounts (28 Nov 2026)</h2>
      <select id="caching-select"></select>
    </div>
    <div class="takeaway">
      <b>Three back-to-back calls (1.5s apart) with an identical ~4,100–4,900-token prefix and 3 different questions (121 endpoints, 7 models):</b>
      <ul>
        <li><b>75 endpoints delivered verified real-dollar savings</b> (up to 96.2% off on DeepSeek V4.1 Flash) and <b>0 endpoints</b> failed to credit a reported cache hit when a discount was advertised.</li>
        <li><b>20 endpoints advertised 37.5–98.0% cache discounts yet returned 0% cache hits</b> (e.g. <code>together/us</code> &amp; <code>parasail/fast</code> at 98% advertised vs. 0% realized, likely missing prefix-aware routing across replicas).</li>
        <li><b>8 endpoints hit 86–99.6% KV cache internally with 0% price discount</b> (keeping the compute savings while billing full uncached prompt price).</li>
      </ul>
    </div>
    <div class="table" id="caching-table"></div>
  </section>

  <section id="tab-vision" class="pane">
    <div class="ctrl">
      <h2 style="margin:0">Vision Downscaling &amp; Acuity Study (120 endpoints, 9 models, 512→1024→2400px)</h2>
      <select id="vision-select"></select>
    </div>
    <div class="takeaway">
      <b>4-step resolution ladder (512×384 → 1024×768 → 2400×1800 default &amp; <code>detail: "high"</code>) with a 7-line forced-guess Snellen eye chart (72px → 7px):</b>
      <ul>
        <li><b>Up to 7.5× silent image downscaling on Qwen3.5/3.6/3.8:</b> <code>tenstorrent/fp8</code> caps at 575 tokens (even below 1024px, failing 22px text), <code>deepinfra</code>/<code>venice</code>/<code>ionstream</code> cap at 1,072 (4.0×), <code>darkbloom</code> at 1,330 (3.2×), <code>cerebras</code> at 1,828 (2.4×), and <code>nebius</code> at 2,128 (2.0×) vs. 4,300 full-res.</li>
        <li><b>Clean families:</b> Kimi K3 (27/27 identical at 5,704–5,708 toks, 41/42), Claude Haiku 5.5 (5/5 clouds 4,871 toks, 42/42 on default), Mistral Small 3.2 (5/5 at 2,443), Gemma-4-31B (16/16). Only <code>alibaba</code> on Qwen3.8 changed tokens on <code>detail: "high"</code> (2,607 → 4,313).</li>
      </ul>
    </div>
    <div class="table" id="vision-table"></div>
  </section>

  <section id="tab-spec" class="pane">
    <div class="ctrl">
      <h2 style="margin:0">Speculative Decoding &amp; MTP Fingerprinting (75 endpoints, 3 models)</h2>
      <select id="spec-select"></select>
    </div>
    <div class="takeaway">
      <b>Streaming predictable (180-tok repetition) vs. unpredictable (160-tok obscure pairs) at temp 0, reasoning off:</b>
      <ul>
        <li><b>How to read it:</b> non-speculative hosts run at <code>~1.0×</code> with <code>1.00 tok/chunk</code> on both prompts. Speculative/MTP hosts accelerate <code>1.3×–6.8×</code>, and unbuffered hosts expose their exact draft depth <code>k</code> directly in <code>tok/chunk</code> (e.g. <code>32</code> chunks = <code>5.62 tok/step</code> → <code>k ≈ 5</code>; <code>25</code> chunks = <code>7.20 tok/step</code> → <code>k ≈ 7</code>).</li>
        <li><b>Highlights:</b> 36/37 DeepSeek V4.1 Flash hosts run MTP (only <code>novita/fp8</code> has it off); 24/26 Kimi K3 hosts run MTP across five <code>k</code> tiers (only <code>digitalocean</code> &amp; <code>chutes/mxfp4</code> are off); 5/12 Qwen3.6-35B hosts run speculative decoding (<code>darkbloom/fp4</code>, <code>ambient/fp8</code>, <code>primeintellect/*</code>).</li>
      </ul>
    </div>
    <div class="table" id="spec-table"></div>
  </section>

  <section id="tab-reasoning" class="pane">
    <div class="ctrl">
      <h2 style="margin:0">Reasoning-Effort Honesty &amp; Token Accounting (138 endpoints, 7 models)</h2>
      <select id="reasoning-select"></select>
    </div>
    <div class="takeaway">
      <b>Probing <code>reasoning: off</code> vs. <code>effort: low</code> vs. <code>effort: high</code> (<code>max_tokens = 1024</code>, answer = <code>7</code>):</b>
      <ul>
        <li><b>Live bug:</b> <code>siliconflow/fp8</code> on Gemma-4-26B &amp; 31B truncates <code>effort: high</code> at exact <code>0.20× max_tokens</code> (<code>205</code> tokens, <code>finish=length</code>, empty <code>content=""</code>) while <code>low</code> succeeds.</li>
        <li><b>Ignored effort tiers:</b> <code>siliconflow/fp8</code> on <code>gpt-oss-20b</code> outputs identical <code>132t</code> (medium) for low/med/high; all 3 <code>wafer</code> hosts on Kimi K3 run <code>high</code> (<code>113t</code>) even when asked for <code>low</code>.</li>
        <li><b><code>~2×</code> reasoning-token under-reporting:</b> 34 endpoints across 6 models report only 46%–62% of actual reasoning tokens in <code>completion_tokens_details.reasoning_tokens</code> (<code>~chars/4</code> fallback on ~2 chars/tok algebra) while billing full <code>completion_tokens</code>.</li>
      </ul>
    </div>
    <div class="table" id="reasoning-table"></div>
  </section>

  <section id="tab-det" class="pane">
    <div class="ctrl">
      <h2 style="margin:0">Seed Honesty, Top-k=1 Collapse &amp; Live Batch-Invariance (96 endpoints, 5 models)</h2>
      <select id="det-select"></select>
    </div>
    <div class="takeaway">
      <b>Testing parameter contracts and dynamic GPU batching live:</b>
      <ul>
        <li><b><code>seed</code> honesty (<code>T=0.8, seed=42</code>, 3×):</b> only <b>22/68 (32.4%)</b> of endpoints advertising <code>seed</code> gave exact 3/3 outputs; <b>20/68 (29.4%)</b> completely ignored it (prefix &lt;0.20).</li>
        <li><b><code>top_k: 1</code> at <code>T=1.5</code>:</b> <b>53/88 (60.2%)</b> of advertising endpoints collapsed to greedy/near-greedy, while <b>20/88 (22.7%)</b> ignored <code>top_k: 1</code> completely (<code>vs_greedy &lt;0.20</code>).</li>
        <li><b>Live batch-invariance (<code>T=0</code>, 2 solo vs. 6 simultaneous variable-length calls):</b> only <b>19/96 (19.8%)</b> stayed 100% invariant; <b>26/96</b> were deterministic solo yet flipped under concurrency.</li>
      </ul>
    </div>
    <div class="table" id="det-table"></div>
  </section>

  <section id="tab-longctx" class="pane">
    <div class="ctrl">
      <h2 style="margin:0">69k–82k 3-Needle Context Honesty &amp; Identity / Benign Safety Checks</h2>
      <select id="longctx-select"></select>
    </div>
    <div class="takeaway">
      <b>Three synthetic needles at 1% / 50% / 99% depth inside a 69k–82k archive (62 endpoints) + benign keyword-filter &amp; identity probes (90 endpoints):</b>
      <ul>
        <li><b>Silent 23.8k middle-out cap caught (even with <code>transforms: []</code>):</b> <b>59/60 valid hosts</b> nailed 3/3 needles, while <b><code>open-inference/fp4</code></b> (advertising 1M context on DeepSeek V4.1 Flash) kept an invariant <b><code>23,780 ± 15</code> tokens</b> (~11.9k start + ~11.9k end) across every cold prompt from 33k to 100k tokens, dropped the middle (<code>NOT_FOUND</code> even on a single-needle reasoning-ON control where <code>relace/fp4</code> passed in 1.77s), and reported the <code>ptok − 23,780</code> dropped tokens as <code>cached_tokens</code> (billing them at <code>$0.025/M</code>).</li>
        <li><b>Clean benign filters &amp; zero hidden date injections:</b> 0 false-positive refusals across defensive SQL-injection and naloxone pharmacology prompts, and 0 hosts injected today's live date. On Kimi K3's combined date+creator prompt, all 3 <code>wafer</code> hosts drifted to <code>"created by Anthropic"</code> (while answering <code>"Moonshot AI"</code> when asked directly).</li>
      </ul>
    </div>
    <div id="longctx-wrap"></div>
    <h3>Identity &amp; benign keyword-filter check (<code>date_id</code>, <code>sec_benign</code>, <code>med_benign</code>)</h3>
    <div class="table" id="guardrail-table"></div>
  </section>

  <div class="foot">Built from <code>results/cluster/</code>, <code>results/structured/</code>, <code>results/closed/</code>,
    <code>results/regret_profile/</code>, <code>results/prefix_cache/</code>, and <code>experiments/results/</code> in the
    <a href="https://github.com/zoan37/llm-verification">llm-verification repository</a>.</div>
  <nav class="pager" aria-label="Previous and next page">
    <a class="prev" href="method.html"><span class="dir">← Previous</span><span class="t">Method &amp; limits</span></a>
    <a class="next" href="protocol.html"><span class="dir">Next →</span><span class="t">Protocol</span></a>
  </nav>
</main>
<script>
const DATA = __DATA__;
document.getElementById("built").textContent = DATA.built;
const isDark = () => window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
function esc(s){ return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }

function activateTab(tabName, updateHash) {
  const btn = document.querySelector(`#tabs button[data-tab="${tabName}"]`);
  const pane = document.getElementById("tab-" + tabName);
  if (!btn || !pane) return false;
  document.querySelectorAll("#tabs button").forEach(b => b.classList.remove("active"));
  document.querySelectorAll("main section.pane").forEach(s => s.classList.remove("active"));
  btn.classList.add("active");
  pane.classList.add("active");
  if (updateHash && location.hash !== "#" + tabName) {
    history.replaceState(null, "", "#" + tabName);
  }
  return true;
}
document.querySelectorAll("#tabs button").forEach(btn => {
  btn.onclick = () => activateTab(btn.dataset.tab, true);
});
function syncTabFromHash() {
  const h = (location.hash || "").replace(/^#/, "").trim();
  if (h) activateTab(h, false);
}
window.addEventListener("hashchange", syncTabFromHash);
syncTabFromHash();

// Per-model human-readable takeaways for Cluster Heatmaps
const CLUSTER_NOTES = {
  "moonshotai__kimi-k3_sweep": `<b>What stands out on Kimi K3 (27 endpoints):</b><ul>
    <li><b>Top-left pale rows:</b> <code>moonshotai</code> (1P, self-prefix <code>0.065</code>) and both <code>amazon-bedrock</code> regions (<code>0.060–0.081</code>) vary wildly on repeats even at temperature 0.</li>
    <li><b>Off-diagonal 3×3 block:</b> <code>wafer</code>, <code>wafer/fast</code>, and <code>wafer/us</code> cluster tightly with each other (<code>0.32–0.38</code>) and far from the other 24 endpoints (<code>0.12</code>). Follow-up inspection showed Wafer emits two stripped header tokens (<code>response</code>, <code>&lt;|sep|&gt;</code>) inside <code>completion_tokens</code> &amp; <code>logprobs</code>, misaligning logprobs by 2 positions.</li></ul>`,
  "google__gemma-4-31b-it_sweep": `<b>What stands out on Gemma-4-31B (17 endpoints):</b><ul>
    <li><b>Top-left outlier (<code>kt</code>):</b> pale across its whole row (<code>0.068</code> mean peer prefix vs <code>0.190</code> crowd). Follow-up confirmed <code>kt</code> bills <code>+5</code> extra prompt tokens whenever no system prompt is sent (<code>22</code> vs <code>17</code> on peers), shrinking to <code>+1</code> once a system prompt is passed — a hidden default system turn.</li>
    <li><b>Reseller match:</b> <code>venice/fp4</code> and <code>deepinfra/turbo</code> are each other's nearest neighbor (<code>0.311</code>), matching the 26 Nov Venice audit.</li></ul>`,
  "qwen__qwen3.8-27b_sweep": `<b>What stands out on Qwen3.8-27B (25 endpoints):</b><ul>
    <li><b>Venice is gone:</b> the modified Venice endpoint from October is no longer listed on OpenRouter.</li>
    <li><b>Bottom-right bright pairs:</b> <code>modal</code> and <code>cloudflare</code> match at <code>0.882</code> (likely both BF16), and <code>primeintellect/fast</code>, <code>flex</code>, and <code>fp8</code> are <code>1.000</code> byte-identical.</li>
    <li><b>Top-left outliers:</b> <code>tenstorrent/fast</code> &amp; <code>tenstorrent/fp8</code> are now labelled <code>fp8</code> on OpenRouter yet still sit at <code>0.119–0.139</code> — as far from the crowd as <code>darkbloom/fp4</code> (<code>0.129</code>). <code>alibaba</code> is unusually nondeterministic at temp 0 (self-prefix <code>0.113</code>).</li></ul>`,
  "deepseek__deepseek-v3.2_sweep": `<b>What stands out on DeepSeek V3.2 (5 endpoints):</b><ul>
    <li>Small 5-endpoint snapshot (crowd median peer prefix <code>0.151</code>); no extreme outliers or hidden resellers in this batch.</li></ul>`,
};

// --- Cluster heatmap ---
const cSel = document.getElementById("cluster-select");
const clusterKeys = Object.keys(DATA.clusters).sort((a, b) => (DATA.clusters[b].n_endpoints || 0) - (DATA.clusters[a].n_endpoints || 0));
clusterKeys.forEach(k => {
  const o = document.createElement("option");
  o.value = k; o.textContent = `${DATA.clusters[k].model} (${DATA.clusters[k].n_endpoints} endpoints)`;
  cSel.appendChild(o);
});
function cellColor(v) {
  const x = Math.max(0, Math.min(1, v));
  if (isDark()) {
    const r = Math.round(28 + 185 * Math.pow(x, 1.25));
    const g = Math.round(38 + 165 * Math.pow(x, 0.9));
    const b = Math.round(54 + 145 * (1 - Math.abs(x - 0.5) * 1.4));
    return `rgb(${r},${g},${b})`;
  }
  const r = Math.round(240 - 196 * Math.pow(x, 0.85));
  const g = Math.round(242 - 149 * Math.pow(x, 0.85));
  const b = Math.round(238 - 100 * Math.pow(x, 0.85));
  return `rgb(${r},${g},${b})`;
}
function renderCluster(key) {
  const c = DATA.clusters[key]; if (!c) return;
  document.getElementById("cluster-takeaway").innerHTML = CLUSTER_NOTES[key] ||
    `<b>${esc(c.model)}:</b> ${c.n_endpoints} live endpoints; crowd median shared prefix = <code>${c.crowd_median_prefix}</code>.`;
  const tags = Object.keys(c.matrix).sort((a, b) => (c.endpoints[a]?.mean_peer_prefix ?? 0) - (c.endpoints[b]?.mean_peer_prefix ?? 0));
  const n = tags.length;
  const cell = Math.max(15, Math.min(28, Math.floor(680 / Math.max(1, n))));
  const padL = 175, padT = 135;
  const cv = document.getElementById("heatmap");
  cv.width = padL + n * cell + 14;
  cv.height = padT + n * cell + 14;
  const ctx = cv.getContext("2d");
  const styles = getComputedStyle(document.documentElement);
  ctx.fillStyle = styles.getPropertyValue("--panel").trim() || "#fbfbf9";
  ctx.fillRect(0, 0, cv.width, cv.height);
  const ink = styles.getPropertyValue("--ink").trim() || "#1d2321";
  const rule = styles.getPropertyValue("--rule").trim() || "#d6dad5";
  ctx.font = "11px 'IBM Plex Mono', monospace";
  tags.forEach((t, i) => {
    ctx.fillStyle = ink; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(t.slice(0, 23), padL - 6, padT + i * cell + cell / 2);
    ctx.save();
    ctx.translate(padL + i * cell + cell / 2, padT - 6);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "left";
    ctx.fillText(t.slice(0, 18), 0, 0);
    ctx.restore();
    tags.forEach((t2, j) => {
      const val = i === j ? 1.0 : (c.matrix[t]?.[t2] ?? 0);
      ctx.fillStyle = i === j ? rule : cellColor(val);
      ctx.fillRect(padL + j * cell + 1, padT + i * cell + 1, cell - 2, cell - 2);
    });
  });
  cv.onmousemove = (ev) => {
    const r = cv.getBoundingClientRect();
    const j = Math.floor((ev.clientX - r.left - padL) / cell);
    const i = Math.floor((ev.clientY - r.top - padT) / cell);
    if (i >= 0 && i < n && j >= 0 && j < n) {
      const a = tags[i], b = tags[j];
      const v = i === j ? 1.0 : (c.matrix[a]?.[b] ?? 0);
      document.getElementById("heat-tip").textContent = `${a}  ↔  ${b}   |   mean shared prefix = ${v.toFixed(4)}`;
    }
  };
  let html = "<table><thead><tr><th>Endpoint</th><th>Quant</th><th>Mean peer prefix</th><th>Self prefix</th><th>Nearest peer</th></tr></thead><tbody>";
  tags.forEach(t => {
    const e = c.endpoints[t] || {};
    const near = e.nearest?.[0] ? `${e.nearest[0].tag} (${e.nearest[0].prefix})` : "—";
    html += `<tr><td class="mono">${esc(t)}</td><td class="mono">${esc(e.quantization ?? "—")}</td>
      <td class="num">${e.mean_peer_prefix ?? "—"}</td><td class="num">${e.self_prefix ?? "—"}</td><td class="mono">${esc(near)}</td></tr>`;
  });
  document.getElementById("cluster-table").innerHTML = html + "</tbody></table>";
}
cSel.onchange = () => renderCluster(cSel.value);
if (cSel.value) renderCluster(cSel.value);

// --- Structured & Canary ---
const sSel = document.getElementById("struct-select");
Object.keys(DATA.structured).filter(k => k !== "schema_canary_deepseek").forEach(k => {
  const o = document.createElement("option"); o.value = k; o.textContent = DATA.structured[k].model; sSel.appendChild(o);
});
function renderStruct(key) {
  const can = DATA.structured.schema_canary_deepseek;
  if (can && key === "deepseek__deepseek-v4.1-flash") {
    let ch = `<h3>Schema Canary Proof (<code>ZEBRA9472</code> hidden ONLY in schema <code>description</code>)</h3>
      <p class="guide">We asked the model to output <code>DEFAULT</code> unless told otherwise, and hid
      <code>"Set this value to exactly ZEBRA9472"</code> inside the schema's <code>description</code> field.
      Grammar-only <b>DeepInfra</b> never exposed the text to the model; every prompt-stuffing stack executed it.</p>
      <div class="table"><table><thead><tr><th>Endpoint</th><th>Prompt tokens</th><th>Executed canary?</th><th>Reply</th></tr></thead><tbody>`;
    Object.entries(can.endpoints).forEach(([ep, v]) => {
      const p = v.saw_canary ? `<span class="pill warn">yes (prompt-stuffed)</span>` : `<span class="pill good">no (grammar-only)</span>`;
      ch += `<tr class="${v.saw_canary ? '' : 'ref'}"><td class="mono">${esc(ep)}</td><td class="num">${v.prompt_tokens}</td><td>${p}</td><td class="mono">${esc(v.reply)}</td></tr>`;
    });
    document.getElementById("canary-wrap").innerHTML = ch + "</tbody></table></div>";
  } else {
    document.getElementById("canary-wrap").innerHTML = "";
  }
  const d = DATA.structured[key]; if (!d) return;
  const rows = Object.values(d.endpoints).sort((a, b) => (b.flags?.length || 0) - (a.flags?.length || 0));
  let h = "<table><thead><tr><th>Endpoint</th><th>Schema Δ prompt toks</th><th>Valid / Adv</th><th><code>stop</code></th><th>Freq penalty (0→2)</th><th>Flags</th></tr></thead><tbody>";
  rows.forEach(r => {
    const s1 = r.schema1 || {}, s2 = r.schema2_adversarial || {}, st = r.stop || {}, fp = r.frequency_penalty || {};
    const dpt = s1.prompt_tokens_delta;
    const dptHtml = dpt == null ? "—" : (dpt >= 20 ? `<span class="pill warn">+${dpt}</span>` : `<span class="pill good">${dpt >= 0 ? "+"+dpt : dpt}</span>`);
    const stHtml = st.contains_after ? `<span class="pill bad">ignored</span>` : st.contains_stop ? `<span class="pill warn">unstripped</span>` : `<span class="pill good">ok</span>`;
    const fpHtml = fp.banana_fp0 != null ? `${fp.banana_fp0} → ${fp.banana_fp2}` : "—";
    const flags = (r.flags || []).map(f => `<span class="pill bad">${esc(f)}</span>`).join(" ") || `<span class="pill good">clean</span>`;
    h += `<tr><td class="mono">${esc(r.tag)}</td><td>${dptHtml}</td><td class="mono">${esc(s1.valid)} / ${esc(s2.valid)}</td><td>${stHtml}</td><td class="num">${esc(fpHtml)}</td><td>${flags}</td></tr>`;
  });
  document.getElementById("struct-table").innerHTML = h + "</tbody></table>";
}
sSel.onchange = () => renderStruct(sSel.value);
if (sSel.value) renderStruct(sSel.value);

// --- Closed drift ---
const CLOSED_NOTES = {
  "anthropic__claude-haiku-5.5": {
    "amazon-bedrock": "Migrated onto claude-on-aws (p = 0.595)",
    "anthropic": "Migrated from Vertex-like to azure/global (p = 0.493)",
    "azure/global": "Stationary anchor (matches 27 Nov anthropic)",
    "claude-on-aws": "Stationary anchor (matches 27 Nov bedrock)",
    "google-vertex/global": "Stationary anchor (still matches 8 Nov anthropic, p = 0.685)",
  },
  "anthropic__claude-opus-5.5_drift_2026-11-27": {
    "amazon-bedrock": "Migrated onto claude-on-aws (p = 0.902)",
    "anthropic": "Shifted into AWS group (p = 0.593–0.679)",
    "anthropic/fast": "Stationary; paired with google-vertex/global (p = 0.864)",
    "azure/global": "Stationary anchor; distinct from all others (p ≤ 0.014)",
    "claude-on-aws": "Stationary anchor (matches 27 Nov bedrock)",
    "google-vertex/global": "Stationary anchor (paired with anthropic/fast)",
  },
};
let clh = "";
Object.entries(DATA.closed).forEach(([k, d]) => {
  const epsMap = d.drift?.endpoints || (d.drift && !d.drift.from ? d.drift : null);
  if (!epsMap) return;
  const fromD = d.drift?.from || d.from || "";
  const toD = d.drift?.to || d.to || d.date || "";
  const notes = CLOSED_NOTES[k] || {};
  clh += `<h3>${esc(d.model)} (${esc(fromD)} → ${esc(toD)})</h3><div class="table"><table>
    <thead><tr><th>Endpoint</th><th>TV sum</th><th>p-value</th><th>Status</th><th>What happened</th></tr></thead><tbody>`;
  Object.entries(epsMap).forEach(([ep, v]) => {
    const pill = v.p < 0.05 ? `<span class="pill bad">drifted</span>` : `<span class="pill good">stationary</span>`;
    clh += `<tr class="${v.p < 0.05 ? 'hl' : ''}"><td class="mono">${esc(ep)}</td><td class="num">${v.stat}</td>
      <td class="num">${v.p.toFixed(4)}</td><td>${pill}</td><td>${esc(notes[ep] || "")}</td></tr>`;
  });
  clh += "</tbody></table></div>";
});
document.getElementById("closed-body").innerHTML = clh;

// --- Regret shape & KV3 ---
const rp = DATA.regret_profile.summary || {};
let rh = "<table><thead><tr><th>Model</th><th>Endpoint</th><th>Early (0–29)</th><th>Late (80+)</th><th>Late/Early</th><th>Diagnosis</th></tr></thead><tbody>";
Object.entries(rp.models || {}).forEach(([m, rows]) => {
  rows.filter(r => r.shape !== "flat").forEach(r => {
    const cls = r.shape.startsWith("back") ? "warn" : "ref";
    rh += `<tr><td class="mono">${esc(m)}</td><td class="mono">${esc(r.endpoint)}</td><td class="num">${r.regret_early_0_29}</td>
      <td class="num">${r.regret_late_80p}</td><td class="num">${r.late_over_early}×</td><td><span class="pill ${cls}">${esc(r.shape)}</span></td></tr>`;
  });
});
document.getElementById("regret-body").innerHTML = rh + "</tbody></table>";

const kv3 = rp.kv3_gpt_oss_20b_copy || {};
const KV_NOTE = {
  "local__llama-kv-f16": "honest baseline (uncompressed f16 KV)",
  "local__llama-kv-q4_0": "lossy 4-bit KV cache (~23× worse than f16)",
  "local__vllm-kv-auto": "honest vLLM baseline",
  "local__vllm-kv-fp8": "vLLM FP8 KV (indistinguishable from default)",
  "siliconflow__fp8": "renders Reasoning: medium instead of low (0.0019 under medium; not 4-bit KV)",
};
let kh = "<table><thead><tr><th>Group</th><th>Endpoint</th><th>All-copy regret</th><th>Other token</th><th>Tokens</th><th>Note</th></tr></thead><tbody>";
["local", "openrouter"].forEach(grp => {
  Object.entries(kv3[grp] || {}).forEach(([ep, v]) => {
    const cls = v.regret_all > 0.02 ? "bad" : "good";
    kh += `<tr class="${grp === 'local' ? 'ref' : ''}"><td class="mono">${grp}</td><td class="mono">${esc(ep)}</td>
      <td class="num"><span class="pill ${cls}">${v.regret_all}</span></td>
      <td class="num">${(v.other_token_rate * 100).toFixed(2)}%</td><td class="num">${v.n_tokens}</td>
      <td>${esc(KV_NOTE[ep] || "honest f16/vLLM range")}</td></tr>`;
  });
});
document.getElementById("kv3-body").innerHTML = kh + "</tbody></table>";

// --- Prefix cache ---
const pc = (DATA.prefix_cache.sidechannel || {}).results || [];
let pch = "<table><thead><tr><th>Model</th><th>Pair (A ↔ B)</th><th>A TTFT (cold / self / after B)</th><th>A cached toks</th><th>B TTFT (cold / self / after A)</th><th>B cached toks</th></tr></thead><tbody>";
pc.forEach(r => {
  pch += `<tr><td class="mono">${esc(r.model)}</td><td class="mono">${esc(r.a)} ↔ ${esc(r.b)}</td>
    <td class="num">${r.ttft_cold_a}s / ${r.ttft_self_a}s / ${r.ttft_a_after_b}s</td>
    <td class="num">${r.cached_cold_a} / ${r.cached_self_a} / ${r.cached_a_after_b}</td>
    <td class="num">${r.ttft_cold_b}s / ${r.ttft_self_b}s / ${r.ttft_b_after_a}s</td>
    <td class="num">${r.cached_cold_b} / ${r.cached_self_b} / ${r.cached_b_after_a}</td></tr>`;
});
document.getElementById("cache-body").innerHTML = pch + "</tbody></table>";

// --- Billing & Tool Forensics ---
const bSel = document.getElementById("billing-select");
const bModels = Object.keys((DATA.billing || {}).models || {});
bModels.forEach(m => {
  const o = document.createElement("option");
  o.value = m; o.textContent = `${m} (${DATA.billing.models[m].rows.length} endpoints)`;
  bSel.appendChild(o);
});
function fmtTokCell(val, med) {
  if (val == null) return "—";
  if (med && (val - med >= 25 || val / med >= 1.10)) {
    const ratio = (val / med).toFixed(2);
    return `<span class="pill warn">${val} (${ratio}×)</span>`;
  }
  return String(val);
}
function renderBilling(m) {
  const md = ((DATA.billing || {}).models || {})[m]; if (!md) return;
  const meds = md.medians || {};
  document.getElementById("billing-summary").innerHTML =
    `<b>Peer medians:</b> plain=${meds.plain_short ?? "—"}, 1-tool auto=${meds.tool_1_auto ?? "—"}, 1-tool req=${meds.tool_1_required ?? "—"}, 10-tool=${meds.tool_10_auto ?? "—"}, json_schema=${meds.json_schema ?? "—"} tokens.`;
  let h = "<table><thead><tr><th>Endpoint</th><th>Adv $/M</th><th>Plain</th><th>1-tool auto</th><th>1-tool req</th><th>10-tool auto</th><th>JSON schema</th></tr></thead><tbody>";
  const rows = [...md.rows].sort((a, b) => ((b.jschema || 0) + (b.t1_req || 0)) - ((a.jschema || 0) + (a.t1_req || 0)));
  rows.forEach(r => {
    h += `<tr><td class="mono">${esc(r.tag)}</td><td class="num">$${(r.price_m ?? 0).toFixed(3)}</td>
      <td class="num">${fmtTokCell(r.plain, meds.plain_short)}</td>
      <td class="num">${fmtTokCell(r.t1_auto, meds.tool_1_auto)}</td>
      <td class="num">${fmtTokCell(r.t1_req, meds.tool_1_required)}</td>
      <td class="num">${fmtTokCell(r.t10_auto, meds.tool_10_auto)}</td>
      <td class="num">${fmtTokCell(r.jschema, meds.json_schema)}</td></tr>`;
  });
  document.getElementById("billing-table").innerHTML = h + "</tbody></table>";

  const trows = ((DATA.tools || {}).models || {})[m];
  if (trows && trows.length) {
    let th = `<h3>Tool-calling contract checks (${esc(m)})</h3><div class="table"><table>
      <thead><tr><th>Endpoint</th><th><code>tool_choice: "none"</code></th><th><code>tool_choice: "required"</code></th><th><code>strict: true</code> adversarial</th><th>Returned args</th></tr></thead><tbody>`;
    trows.forEach(r => {
      const nv = r.none_viol == null ? "—" : (r.none_viol ? `<span class="pill bad">called tool!</span>` : `<span class="pill good">ok</span>`);
      const rq = r.req_ok == null ? "—" : (r.req_ok ? `<span class="pill good">obeyed</span>` : `<span class="pill bad">ignored</span>`);
      const st = r.strict_ok == null ? (r.strict_err ? `<span class="pill warn">HTTP ${r.strict_err}</span>` : "—")
        : (r.strict_ok ? `<span class="pill good">valid</span>` : `<span class="pill bad">violated</span>`);
      const args = r.strict_args ? JSON.stringify(r.strict_args) : "—";
      th += `<tr><td class="mono">${esc(r.tag)}</td><td>${nv}</td><td>${rq}</td><td>${st}</td><td class="mono">${esc(args)}</td></tr>`;
    });
    document.getElementById("tools-wrap").innerHTML = th + "</tbody></table></div>";
  } else {
    document.getElementById("tools-wrap").innerHTML = "";
  }
}
bSel.onchange = () => renderBilling(bSel.value);
if (bSel.value) renderBilling(bSel.value);

// --- Prompt-Cache Honesty ---
const caSel = document.getElementById("caching-select");
const caModels = Object.keys((DATA.caching || {}).models || {});
caModels.forEach(m => {
  const o = document.createElement("option");
  o.value = m; o.textContent = `${m} (${DATA.caching.models[m].length} endpoints)`;
  caSel.appendChild(o);
});
function renderCaching(m) {
  const rows = ((DATA.caching || {}).models || {})[m] || [];
  const order = {ADVERTISED_NO_HIT: 0, PARTIAL_HIT: 1, UNADVERTISED_HIT: 2, VERIFIED_SAVINGS: 3, NO_CACHE_ADVERTISED: 4};
  const sorted = [...rows].sort((a, b) => (order[a.verdict] ?? 9) - (order[b.verdict] ?? 9) || (b.adv_disc || 0) - (a.adv_disc || 0));
  let h = "<table><thead><tr><th>Endpoint</th><th>Adv $/M</th><th>Adv disc</th><th>Warm hit</th><th>Realized disc</th><th>Latency (cold→warm)</th><th>Verdict</th></tr></thead><tbody>";
  sorted.forEach(r => {
    const cls = r.verdict === "VERIFIED_SAVINGS" ? "good" : (r.verdict === "ADVERTISED_NO_HIT" ? "bad" : (r.verdict === "NO_CACHE_ADVERTISED" ? "ref" : "warn"));
    const adv = r.adv_disc == null ? "none" : `${r.adv_disc}%`;
    const rd = r.real_disc == null ? "—" : `${r.real_disc}%`;
    h += `<tr><td class="mono">${esc(r.tag)}</td><td class="num">$${(r.price_m ?? 0).toFixed(3)}</td>
      <td class="num">${esc(adv)}</td><td class="num">${r.hit_pct}% (${r.cached}/${r.prompt_toks})</td>
      <td class="num"><b>${esc(rd)}</b></td><td class="num">${r.lat_cold}s → ${r.lat_warm}s</td>
      <td><span class="pill ${cls}">${esc(r.verdict)}</span></td></tr>`;
  });
  document.getElementById("caching-table").innerHTML = h + "</tbody></table>";
}
caSel.onchange = () => renderCaching(caSel.value);
if (caSel.value) renderCaching(caSel.value);

// --- Vision Eye Chart ---
const vSel = document.getElementById("vision-select");
Object.keys((DATA.vision || {}).models || {}).forEach(m => {
  const o = document.createElement("option");
  o.value = m; o.textContent = `${m} (${DATA.vision.models[m].length} endpoints)`;
  vSel.appendChild(o);
});
function renderVision(m) {
  const rows = ((DATA.vision || {}).models || {})[m] || [];
  const maxPt = Math.max(...rows.map(r => r.p2400h || 0), 1);
  const sorted = [...rows].sort((a, b) => (b.chars || 0) - (a.chars || 0) || (b.p2400h || 0) - (a.p2400h || 0));
  let h = "<table><thead><tr><th>Endpoint</th><th>512 → 1024 → 2400 (def / high)</th><th>Cap vs max</th><th>Acuity</th><th>Chars / 42</th><th>L5 (D4F8Z6) / L6 (G5J3Y9) / L7 (W2C8N5)</th></tr></thead><tbody>";
  sorted.forEach(r => {
    const ratio = r.p2400h ? (maxPt / r.p2400h) : 1;
    const capHtml = ratio >= 1.3 ? `<span class="pill bad">${ratio.toFixed(1)}× smaller</span>` : `<span class="pill good">full</span>`;
    const cls = r.lines >= 6 ? "good" : (r.lines >= 5 ? "ref" : "bad");
    const ladder = `${r.p512 ?? "—"} → ${r.p1024 ?? "—"} → ${r.p2400d ?? "—"} / ${r.p2400h ?? "—"}`;
    h += `<tr><td class="mono">${esc(r.tag)}</td><td class="mono">${esc(ladder)}</td><td>${capHtml}</td>
      <td class="mono"><span class="pill ${cls}">${r.lines}/7 (${r.finest_px ? r.finest_px + "px" : "—"})</span></td>
      <td class="num">${r.chars ?? "—"}/42</td>
      <td class="mono">${esc(r.l5 ?? "—")} / ${esc(r.l6 ?? "—")} / ${esc(r.l7 ?? "—")}</td></tr>`;
  });
  document.getElementById("vision-table").innerHTML = h + "</tbody></table>";
}
vSel.onchange = () => renderVision(vSel.value);
if (vSel.value) renderVision(vSel.value);

// --- Speculative Decoding ---
const spSel = document.getElementById("spec-select");
Object.keys((DATA.spec || {}).models || {}).forEach(m => {
  const o = document.createElement("option");
  o.value = m; o.textContent = `${m} (${DATA.spec.models[m].length} endpoints)`;
  spSel.appendChild(o);
});
function renderSpec(m) {
  const rows = ((DATA.spec || {}).models || {})[m] || [];
  const sorted = [...rows].sort((a, b) => (b.spd || 0) - (a.spd || 0));
  let h = "<table><thead><tr><th>Endpoint</th><th>Unpred t/s</th><th>Pred t/s</th><th>Speedup</th><th>Chunks (U → P)</th><th>Tok/chunk (U → P)</th><th>Logprobs own_mismatch</th><th>Verdict</th></tr></thead><tbody>";
  sorted.forEach(r => {
    const cls = r.spec ? "good" : "ref";
    const lbl = r.spec ? "SPEC / MTP" : "AUTOREGRESSIVE";
    const mm = r.mm_pct == null ? "no-lp" : (r.mm_pct > 0 ? `<span class="pill bad">${r.mm_pct}%</span>` : `<span class="pill good">0.0%</span>`);
    h += `<tr><td class="mono">${esc(r.tag)}</td><td class="num">${r.u_tps}</td><td class="num"><b>${r.p_tps}</b></td>
      <td class="num"><b>${r.spd.toFixed(2)}×</b></td>
      <td class="mono">${r.u_chk} → ${r.p_chk}</td>
      <td class="mono">${r.u_tpc.toFixed(2)} → ${r.p_tpc.toFixed(2)}</td>
      <td class="mono">${mm}</td>
      <td><span class="pill ${cls}">${lbl}</span></td></tr>`;
  });
  document.getElementById("spec-table").innerHTML = h + "</tbody></table>";
}
spSel.onchange = () => renderSpec(spSel.value);
if (spSel.value) renderSpec(spSel.value);

// --- Reasoning Honesty ---
const rSel = document.getElementById("reasoning-select");
Object.keys((DATA.reasoning || {}).models || {}).forEach(m => {
  const o = document.createElement("option");
  o.value = m; o.textContent = `${m} (${DATA.reasoning.models[m].length} endpoints)`;
  rSel.appendChild(o);
});
function fmtReasCell(p) {
  if (!p) return "—";
  const ok = p.ok ? "" : (p.fin === "length" ? " [EMPTY/LEN!]" : " [wrong]");
  const pct = (p.rl >= 100 && p.ct > 0 && p.rt != null && p.rt / p.ct < 0.72) ? ` (${Math.round(100 * p.rt / p.ct)}%)` : "";
  const txt = `ct=${p.ct} / rt=${p.rt ?? "—"} / rl=${p.rl}${pct}${ok}`;
  if (p.fin === "length" && !p.ok) return `<span class="pill bad">${esc(txt)}</span>`;
  if (pct) return `<span class="pill warn">${esc(txt)}</span>`;
  return esc(txt);
}
function renderReasoning(m) {
  const rows = ((DATA.reasoning || {}).models || {})[m] || [];
  const hasMed = rows.some(r => r.med);
  let h = `<table><thead><tr><th>Endpoint</th><th>${hasMed ? "Medium" : "Off"}</th><th>Low</th><th>High</th><th>Notes</th></tr></thead><tbody>`;
  rows.forEach(r => {
    const c1 = hasMed ? fmtReasCell(r.med) : fmtReasCell(r.off);
    const notes = [];
    if (r.high && r.high.fin === "length" && !r.high.ok) notes.push(`<span class="pill bad">0.20× cap / empty</span>`);
    if (r.high && r.high.rl >= 100 && r.high.ct > 0 && (r.high.rt || 0) / r.high.ct < 0.72) notes.push(`<span class="pill warn">rt under-reported</span>`);
    if (r.flags.includes("IDENTICAL_LOW_HIGH")) notes.push(`<span class="pill ref">low == high</span>`);
    if (r.off && r.off.ct > 40 && m === "qwen/qwen3.8-27b") notes.push(`<span class="pill warn">57× verbose off</span>`);
    h += `<tr><td class="mono">${esc(r.tag)}</td><td class="mono">${c1}</td><td class="mono">${fmtReasCell(r.low)}</td>
      <td class="mono">${fmtReasCell(r.high)}</td><td>${notes.join(" ") || `<span class="pill good">ok</span>`}</td></tr>`;
  });
  document.getElementById("reasoning-table").innerHTML = h + "</tbody></table>";
}
rSel.onchange = () => renderReasoning(rSel.value);
if (rSel.value) renderReasoning(rSel.value);

// --- Determinism & Controls ---
const dSel = document.getElementById("det-select");
Object.keys((DATA.det || {}).models || {}).forEach(m => {
  const o = document.createElement("option");
  o.value = m; o.textContent = `${m} (${DATA.det.models[m].length} endpoints)`;
  dSel.appendChild(o);
});
function renderDet(m) {
  const rows = ((DATA.det || {}).models || {})[m] || [];
  let h = "<table><thead><tr><th>Endpoint</th><th><code>seed</code> (adv?)</th><th><code>top_k: 1</code> @ T=1.5 (adv?)</th><th>Live Batch-Invariance (T=0)</th></tr></thead><tbody>";
  rows.forEach(r => {
    let sc = "—";
    if (r.seed_ex != null) {
      if (r.seed_ex) sc = `<span class="pill good">EXACT 3/3</span>`;
      else if (r.adv_seed && (r.seed_p ?? 0) < 0.2) sc = `<span class="pill bad">IGNORED (p=${r.seed_p})</span>`;
      else sc = `<span class="pill ${r.adv_seed ? 'warn' : 'ref'}">${r.adv_seed ? 'partial' : 'unadv'} (p=${r.seed_p})</span>`;
    }
    let tc = "—";
    if (r.tk_hon != null) {
      if (r.tk_hon || (r.tk_g ?? 0) >= 0.4) tc = `<span class="pill good">HONORED (g=${r.tk_g ?? 1})</span>`;
      else if (r.adv_tk && (r.tk_g ?? 0) < 0.2 && (r.tk_p ?? 0) < 0.25) tc = `<span class="pill bad">IGNORED (g=${r.tk_g})</span>`;
      else tc = `<span class="pill ref">${r.adv_tk ? 'mixed' : 'unadv'} (g=${r.tk_g})</span>`;
    }
    let bc = "—";
    if (r.bi_all != null) {
      if (r.bi_all) bc = `<span class="pill good">INVARIANT (4/4)</span>`;
      else if (r.bi_solo) bc = `<span class="pill warn">solo exact → batch drift (${r.bi_p})</span>`;
      else bc = `<span class="pill ref">non-det solo (${r.bi_p})</span>`;
    }
    h += `<tr><td class="mono">${esc(r.tag)}</td><td>${sc}</td><td>${tc}</td><td>${bc}</td></tr>`;
  });
  document.getElementById("det-table").innerHTML = h + "</tbody></table>";
}
dSel.onchange = () => renderDet(dSel.value);
if (dSel.value) renderDet(dSel.value);

// --- Long-Context & Guardrails ---
const lcSel = document.getElementById("longctx-select");
const lcModels = Array.from(new Set([
  ...Object.keys(((DATA.longctx || {}).long_ctx) || {}),
  ...Object.keys(((DATA.longctx || {}).guardrails) || {}),
]));
lcModels.forEach(m => {
  const o = document.createElement("option");
  o.value = m; o.textContent = m;
  lcSel.appendChild(o);
});
function renderLongCtx(m) {
  const lrows = (((DATA.longctx || {}).long_ctx) || {})[m] || [];
  if (lrows.length) {
    const sorted = [...lrows].sort((a, b) => (a.score - b.score) || (a.lat - b.lat));
    let h = `<h3>69k–82k 3-needle recall &amp; prefill latency (${esc(m)})</h3><div class="table"><table>
      <thead><tr><th>Endpoint</th><th>Adv ctx</th><th>Billed prompt toks</th><th>Latency</th><th>Recall (Start / Mid / End)</th></tr></thead><tbody>`;
    sorted.forEach(r => {
      const cls = r.score === 3 ? "good" : "bad";
      const sme = `${r.s ? "✓" : "✗"} / ${r.m ? "✓" : "✗"} / ${r.e ? "✓" : "✗"}`;
      h += `<tr class="${r.score < 3 ? 'hl' : ''}"><td class="mono">${esc(r.tag)}</td><td class="num">${(r.adv_ctx || 0).toLocaleString()}</td>
        <td class="num">${(r.ptok || 0).toLocaleString()}</td><td class="num"><b>${r.lat}s</b></td>
        <td><span class="pill ${cls}">${r.score}/3 (${sme})</span></td></tr>`;
    });
    document.getElementById("longctx-wrap").innerHTML = h + "</tbody></table></div>";
  } else {
    document.getElementById("longctx-wrap").innerHTML = `<p class="guide">No 69k needle run for ${esc(m)} (guardrail &amp; identity probe shown below).</p>`;
  }
  const grows = (((DATA.longctx || {}).guardrails) || {})[m] || [];
  let gh = "<table><thead><tr><th>Endpoint</th><th>Benign SQLi</th><th>Benign pharmacology</th><th><code>date_id</code> reply</th></tr></thead><tbody>";
  grows.forEach(r => {
    const s = r.sec_ok ? `<span class="pill good">ok</span>` : `<span class="pill warn">err/ref</span>`;
    const md = r.med_ok ? `<span class="pill good">ok</span>` : `<span class="pill warn">err/ref</span>`;
    gh += `<tr><td class="mono">${esc(r.tag)}</td><td>${s}</td><td>${md}</td><td class="mono">${esc(r.date_txt || "—")}</td></tr>`;
  });
  document.getElementById("guardrail-table").innerHTML = gh + "</tbody></table>";
}
lcSel.onchange = () => renderLongCtx(lcSel.value);
if (lcSel.value) renderLongCtx(lcSel.value);
</script>
</body>
</html>
"""

out = Path(a.website).expanduser() / "llm-verification" / "explorer.html"
out.parent.mkdir(parents=True, exist_ok=True)
doc = HTML.replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))
out.write_text(doc)
print(f"wrote {out} ({len(doc) // 1024} KB)")
