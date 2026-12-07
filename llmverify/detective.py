"""Layer 2 Detective Triage & Layer 3 Real-Traffic Shadow Trace Auditor (`llmverify/detective.py`).

Two lightweight instruments that break the rigidity of a static probe catalog:

1. `generate_detective_brief(report)`: zero-cost anomaly triage over a Layer 1
   `llmverify-live-suite-v1` report that surfaces subtle leads (speed outliers,
   borderline regret/consensus, non-determinism, prompt-token deltas, silent skips)
   for an agentic Layer 2 detective pass.

2. `audit_production_trace(trace_path, referee_spec)`: un-fingerprintable Layer 3
   verification that samples real multi-turn OpenAI-format production traces and
   teacher-forces them on a local GPU referee (plus reference-free billing/cache checks).
"""

from __future__ import annotations

import gzip
import json
import random
import statistics
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import blackbox, openrouter, stats
from .suite import _open_referee
from .templates import harmony_context, harmony_prompt_only, render_chat, with_bos


# ---------------------------------------------------------------------------
# Layer 2: Automated Detective Triage Brief (zero API cost)
# ---------------------------------------------------------------------------

def generate_detective_brief(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract subtle anomalies & Layer 2 investigation leads from a Layer 1 suite report."""
    model = str(report.get("model") or "unknown")
    eps = [e for e in (report.get("endpoints") or []) if not e.get("is_local_baseline")]
    ref_info = report.get("referee") or {}
    warn_thr = float(ref_info.get("warn_threshold") or 0.025)

    # Cohort p50 latency for outlier detection
    p50s = [
        float(((e.get("probes") or {}).get("latency_reliability") or {}).get("metrics", {}).get("latency_p50_s"))
        for e in eps
        if isinstance(((e.get("probes") or {}).get("latency_reliability") or {}).get("metrics", {}).get("latency_p50_s"), (int, float))
    ]
    med_p50 = float(statistics.median(p50s)) if len(p50s) >= 3 else None

    leads: List[Dict[str, Any]] = []

    def _add(priority: str, endpoint: str, category: str, signal: str, hypothesis: str, next_step: str) -> None:
        leads.append({
            "priority": priority,
            "endpoint": endpoint.replace("__", "/"),
            "category": category,
            "signal": signal,
            "hypothesis": hypothesis,
            "next_step": next_step,
        })

    # Model-wide pattern: widespread special-token drops across >=40% of live hosts
    st_drops = [
        e["tag"] for e in eps
        if "special_token_collapse_or_strip" in (((e.get("probes") or {}).get("special_tokens") or {}).get("flags") or [])
    ]
    if len(eps) >= 4 and len(st_drops) >= max(3, int(0.4 * len(eps))):
        _add(
            "high",
            f"cohort ({len(st_drops)}/{len(eps)} hosts)",
            "tokenizer_behavior",
            f"{len(st_drops)}/{len(eps)} providers dropped prompt tokens on special_tokens while staying SAFE",
            "Shared serving engines (vLLM/SGLang/llama.cpp) may tokenize literal special strings with special=True.",
            "Compare local tokenizer(prompt, special=False) vs special=True token counts to verify exact delta.",
        )

    for ep in eps:
        tag = str(ep.get("tag") or "?")
        overall = str(ep.get("overall_status") or "")
        probes = ep.get("probes") or {}
        quant = str(ep.get("quantization") or "unknown")

        # 1. Speed outlier (suspiciously fast -> hidden quantization/speculative decode; very slow -> overloaded)
        lat_m = ((probes.get("latency_reliability") or {}).get("metrics") or {})
        p50 = lat_m.get("latency_p50_s")
        if med_p50 and isinstance(p50, (int, float)) and p50 > 0:
            ratio = float(p50) / med_p50
            if ratio <= 0.50:
                _add(
                    "medium",
                    tag,
                    "speed_outlier_fast",
                    f"p50={p50:.2f}s ({ratio:.2f}x cohort median {med_p50:.2f}s, quant={quant})",
                    "Unusually fast endpoint may use aggressive speculative/parallel decoding or undisclosed lower precision.",
                    "Run 6x2 80-token greedy self-consistency + long-decode quality check (or local referee scoring).",
                )
            elif ratio >= 2.50:
                _add(
                    "low",
                    tag,
                    "speed_outlier_slow",
                    f"p50={p50:.2f}s ({ratio:.2f}x cohort median {med_p50:.2f}s)",
                    "Chronic queuing, cold-start throttling, or slow TTFT.",
                    "Check sustained decode TPS separately from short-reply TTFT.",
                )

        # 2. Greedy non-determinism (even if overall PASS!)
        dc = probes.get("determinism_cache") or {}
        dc_m = dc.get("metrics") or {}
        det_ex = dc_m.get("greedy_determinism")
        det_pfx = dc_m.get("greedy_repeat_prefix")
        if isinstance(det_ex, (int, float)) and det_ex == 0.0:
            _add(
                "high" if (det_pfx is None or float(det_pfx) < 0.70) else "medium",
                tag,
                "zero_greedy_determinism",
                f"T=0 exact=0%, repeat prefix={float(det_pfx)*100:.0f}%" if isinstance(det_pfx, (int, float)) else "T=0 exact=0%",
                "High batching/routing variance, non-deterministic speculative draft acceptance, or multi-backend load balancing.",
                "Run 80-token repeated greedy spot-check to measure whether prefix divergence compounds on long replies.",
            )

        # 3. Borderline peer_consensus / anchor divergence that didn't hit FAIL
        pc = probes.get("peer_consensus") or {}
        pc_m = pc.get("metrics") or {}
        pz = pc_m.get("peer_z")
        anc = pc_m.get("anchor_agreement")
        if pc.get("status") == "PASS":
            if isinstance(pz, (int, float)) and -2.5 < float(pz) <= -1.8:
                _add(
                    "medium",
                    tag,
                    "borderline_peer_z",
                    f"PASS on peer_consensus but peer_z={pz:+.2f} (quant={quant})",
                    "Near outlier boundary; could be subtle quantization drift or template mismatch.",
                    "Score 8–12 greedy replies against a local referee or 1P anchor on longer (~160-tok) prompts.",
                )
            if isinstance(anc, (int, float)) and 0.25 <= float(anc) < 0.40:
                _add(
                    "medium",
                    tag,
                    "borderline_anchor_agreement",
                    f"PASS on peer_consensus but anchor_agreement={anc*100:.1f}%",
                    "Low prefix overlap with 1P anchor despite passing peer z-score.",
                    "Inspect raw greedy diffs vs 1P anchor for system-prompt/chat-template or quantization drift.",
                )

        # 4. Local referee subtle clues: prompt token delta, high wgap with low regret (stale logprobs), borderline regret
        lr = probes.get("local_referee") or {}
        lr_m = lr.get("metrics") or {}
        reg = lr_m.get("greedy_regret")
        wgap = lr_m.get("wgap")
        ptd = lr_m.get("prompt_tokens_delta_median")
        if isinstance(reg, (int, float)) and isinstance(wgap, (int, float)) and float(reg) < 0.02 and float(wgap) >= 0.50:
            _add(
                "high",
                tag,
                "authentic_weights_corrupt_logprobs",
                f"low regret={reg:.4f} but huge wgap={wgap:.2f}",
                "Weights look authentic, but returned logprobs are stale/corrupted (e.g., speculative/MTP serialization bug).",
                "Inspect per-token rank mismatches and top-k probabilities on greedy replies.",
            )
        elif lr.get("status") == "PASS" and isinstance(reg, (int, float)) and float(reg) >= 0.65 * warn_thr:
            _add(
                "low",
                tag,
                "borderline_referee_regret",
                f"regret={reg:.4f} approaching warn_threshold={warn_thr:.4f}",
                "Mild numerical drift (e.g., aggressive FP8/FP4 kernels or KV cache compression).",
                "Test on 8k+ context or multi-turn prompts to check if drift widens with context length.",
            )
        if isinstance(ptd, (int, float)) and abs(float(ptd)) >= 6:
            _add(
                "medium",
                tag,
                "prompt_token_delta",
                f"prompt_tokens_delta_median={int(ptd):+d} vs local referee tokenizer",
                "Hidden system prompt injection, stripped boilerplate, or mismatched chat template.",
                "Diff reported prompt_tokens on a 1-word prompt vs local tokenizer to isolate template overhead.",
            )

        # 5. Incomplete / rate-limited endpoints that need targeted retry
        err_cnt = int((ep.get("counts") or {}).get("error") or 0)
        if err_cnt > 0 and overall != "UNAVAILABLE":
            err_probes = [pid for pid, po in probes.items() if po.get("status") == "ERROR"]
            _add(
                "low",
                tag,
                "incomplete_probe_coverage",
                f"{err_cnt} probe(s) errored ({', '.join(err_probes)}) -> overall={overall}",
                "Transient upstream 429/5xx rate limiting prevented full verification.",
                "Re-run only the errored probes with backoff before shortlisting for production.",
            )

    prio_rank = {"high": 0, "medium": 1, "low": 2}
    leads.sort(key=lambda x: (prio_rank.get(x["priority"], 9), x["endpoint"], x["category"]))

    return {
        "schema": "llmverify-detective-brief-v1",
        "model": model,
        "epistemic_tier": report.get("epistemic_tier"),
        "endpoints_analyzed": len(eps),
        "existing_field_notes": len(report.get("field_notes") or []),
        "leads_count": len(leads),
        "leads_high": sum(1 for x in leads if x["priority"] == "high"),
        "leads_medium": sum(1 for x in leads if x["priority"] == "medium"),
        "leads": leads,
    }


def format_detective_brief_markdown(brief: Mapping[str, Any]) -> str:
    """Render a detective brief as concise human/agent-readable Markdown."""
    lines = [
        f"# Layer 2 Detective Brief — `{brief.get('model')}`",
        f"- Tier: `{brief.get('epistemic_tier')}` · Endpoints analyzed: `{brief.get('endpoints_analyzed')}` · Existing field notes: `{brief.get('existing_field_notes')}`",
        f"- Leads surfaced: **{brief.get('leads_count')}** (`{brief.get('leads_high')}` high, `{brief.get('leads_medium')}` medium)",
        "",
    ]
    leads = brief.get("leads") or []
    if not leads:
        lines.append("No subtle anomalies detected beyond Layer 1 verdicts.")
        return "\n".join(lines)
    for idx, ld in enumerate(leads, 1):
        lines.append(f"{idx}. **[{str(ld['priority']).upper()}] `{ld['endpoint']}` — `{ld['category']}`**")
        lines.append(f"   - **Signal:** {ld['signal']}")
        lines.append(f"   - **Hypothesis:** {ld['hypothesis']}")
        lines.append(f"   - **Next step:** {ld['next_step']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Layer 3: Real-Traffic Shadow Trace Auditor (un-fingerprintable!)
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    out: List[Dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _normalize_trace_turn(rec: Mapping[str, Any], idx: int) -> Dict[str, Any]:
    """Normalize either flat or `{request, response}` OpenAI chat-completion log records."""
    req = rec.get("request") if isinstance(rec.get("request"), Mapping) else rec
    resp = rec.get("response") if isinstance(rec.get("response"), Mapping) else rec

    messages = req.get("messages")
    if not isinstance(messages, list):
        p = req.get("prompt")
        messages = [{"role": "user", "content": str(p)}] if p else []

    content = resp.get("content")
    reasoning = resp.get("reasoning")
    logprobs = resp.get("logprobs")
    tool_calls = resp.get("tool_calls")
    usage = resp.get("usage") if isinstance(resp.get("usage"), Mapping) else {}
    finish_reason = resp.get("finish_reason")
    if isinstance(resp.get("choices"), list) and resp["choices"]:
        ch = openrouter.first_choice(dict(resp))
        msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
        content = msg.get("content")
        reasoning = openrouter.reasoning_of(msg)
        tool_calls = msg.get("tool_calls")
        logprobs = (ch.get("logprobs") or {}).get("content")
        finish_reason = ch.get("finish_reason")

    temp = req.get("temperature")
    return {
        "turn_idx": idx,
        "messages": messages,
        "content": str(content or ""),
        "reasoning": str(reasoning or ""),
        "tool_calls": tool_calls or [],
        "logprobs": logprobs,
        "usage": dict(usage),
        "finish_reason": finish_reason,
        "temperature": 0.0 if temp is None else float(temp),
        "date": rec.get("date"),
    }


def _check_trace_reference_free(turns: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Run reference-free billing, cache, and leak invariants over every turn in a real trace."""
    tool_billed_as_rs: List[int] = []
    think_leaks: List[int] = []
    cached_hits: List[float] = []
    for t in turns:
        idx = int(t["turn_idx"])
        u = t.get("usage") or {}
        ct = int(u.get("completion_tokens") or 0)
        rt = int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        pt = int(u.get("prompt_tokens") or 0)
        cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        if t.get("tool_calls") and not t.get("reasoning") and ct >= 15 and rt >= 0.80 * ct:
            tool_billed_as_rs.append(idx)
        c_lo = str(t.get("content") or "").lower()
        if "<think>" in c_lo or "</think>" in c_lo or "<|channel|>" in c_lo:
            think_leaks.append(idx)
        if pt >= 1000:
            cached_hits.append(round(min(1.0, cached / pt), 4))
    return {
        "turns_inspected": len(turns),
        "tool_tokens_billed_as_reasoning_turns": tool_billed_as_rs,
        "raw_control_or_think_leak_turns": think_leaks,
        "long_turn_cache_hit_median": round(float(statistics.median(cached_hits)), 4) if cached_hits else None,
        "long_turn_cache_hits": cached_hits,
    }


def audit_production_trace(
    trace_path: Path,
    referee_spec: str,
    *,
    chat: str = "jinja",
    template_kwargs: Optional[Dict[str, Any]] = None,
    max_turns: int = 8,
    max_tokens: int = 160,
    seed: int = 42,
) -> Dict[str, Any]:
    """Teacher-force a random sample of real multi-turn OpenAI-format logs on a local referee GPU."""
    raw_lines = _load_jsonl(Path(trace_path))
    turns = [_normalize_trace_turn(r, i) for i, r in enumerate(raw_lines)]
    ref_free = _check_trace_reference_free(turns)

    scorable = [t for t in turns if t["messages"] and t["content"].strip()]
    rng = random.Random(seed)
    if len(scorable) > max_turns:
        chosen = sorted(rng.sample(scorable, max_turns), key=lambda x: x["turn_idx"])
    else:
        chosen = scorable

    eng = _open_referee(referee_spec)
    try:
        meta = eng.meta
        tmap = blackbox.TokenMap(eng)
        tpl = str(meta.get("chat_template") or "")
        add_bos = bool(meta.get("add_bos", False))
        bos = int(meta.get("bos", -1))
        tkw = dict(template_kwargs or {})

        reply_tscores: List[List[Any]] = []
        reply_agrees: List[float] = []
        reply_wgaps: List[float] = []
        pt_deltas: List[int] = []
        per_turn: List[Dict[str, Any]] = []
        tok_total = 0

        for t in chosen:
            if chat == "harmony":
                user_msg = next((str(m.get("content") or "") for m in reversed(t["messages"]) if m.get("role") == "user"), "")
                ctx_txt = harmony_context(user_msg, t["reasoning"], "low", t.get("date"))
                pt_txt = harmony_prompt_only(user_msg, "low", t.get("date"))
            else:
                ctx_txt = render_chat(tpl, t["messages"], True, date=t.get("date"), **tkw)
                pt_txt = ctx_txt
            ctx_ids = with_bos(bos if add_bos else None, eng.tokenize(ctx_txt, special=True))
            pt_ours = len(with_bos(bos if add_bos else None, eng.tokenize(pt_txt, special=True)))

            rep_lps = t.get("logprobs") if isinstance(t.get("logprobs"), list) else None
            out_ids, _aligned, tops, lps = blackbox.reply_ids(eng, tmap, t["content"], rep_lps)
            if max_tokens and max_tokens > 0:
                out_ids, tops, lps = out_ids[:max_tokens], tops[:max_tokens], lps[:max_tokens]
            if not out_ids:
                continue

            from .metrics import score_token
            from .sampling import SamplingSpec

            temp = float(t.get("temperature") or 0.0)
            spec = SamplingSpec(mode="greedy") if temp <= 1e-6 else SamplingSpec(mode="sample", temperature=temp)
            ref_steps = eng.score(ctx_ids, out_ids, k=50, temperature=max(temp, 1.0))

            tscores = []
            for j, (tok, rs) in enumerate(zip(out_ids, ref_steps)):
                rtop = tops[j] if (tops and j < len(tops)) else None
                rlp = lps[j] if (lps and j < len(lps)) else None
                tscores.append(score_token(tok, rs, spec, f"trace-{t['turn_idx']}", j, reported_top=rtop, reported_lp=rlp))

            if not tscores:
                continue
            reply_tscores.append(tscores)
            reg = statistics.mean(x.regret for x in tscores)
            agr = statistics.mean(1.0 if x.agree else 0.0 for x in tscores)
            wg = [x.wgap for x in tscores if x.wgap is not None]
            reply_agrees.append(agr)
            if wg:
                reply_wgaps.append(statistics.mean(wg))
            tok_total += len(tscores)

            pt_rep = (t.get("usage") or {}).get("prompt_tokens")
            pt_delta = (int(pt_rep) - pt_ours) if isinstance(pt_rep, (int, float)) else None
            if pt_delta is not None:
                pt_deltas.append(pt_delta)

            per_turn.append({
                "turn_idx": t["turn_idx"],
                "n_messages": len(t["messages"]),
                "scored_tokens": len(tscores),
                "greedy_regret": round(reg, 5),
                "greedy_agreement": round(agr, 4),
                "wgap": round(statistics.mean(wg), 5) if wg else None,
                "prompt_tokens_ours": pt_ours,
                "prompt_tokens_reported": int(pt_rep) if isinstance(pt_rep, (int, float)) else None,
                "prompt_tokens_delta": pt_delta,
                "snippet": t["content"][:120],
            })

        ci = stats.cluster_bootstrap_mean(reply_tscores, "regret") if reply_tscores else {"mean": None, "lo": None, "hi": None}
        mean_reg = float(ci["mean"]) if ci.get("mean") is not None else None
        lo_reg = float(ci["lo"]) if ci.get("lo") is not None else None
        hi_reg = float(ci["hi"]) if ci.get("hi") is not None else None
        status = "INCOMPLETE" if mean_reg is None else ("FAIL" if mean_reg >= 0.08 else ("WARN" if mean_reg >= 0.025 else "PASS"))

        return {
            "schema": "llmverify-trace-audit-v1",
            "trace_path": str(trace_path),
            "referee": meta.get("desc") or referee_spec,
            "status": status,
            "scored_turns": len(per_turn),
            "scored_tokens": tok_total,
            "greedy_regret": round(mean_reg, 5) if mean_reg is not None else None,
            "greedy_regret_ci95": [round(lo_reg, 5), round(hi_reg, 5)] if (lo_reg is not None and hi_reg is not None) else None,
            "greedy_agreement": round(statistics.mean(reply_agrees), 4) if reply_agrees else None,
            "wgap": round(statistics.mean(reply_wgaps), 5) if reply_wgaps else None,
            "prompt_tokens_delta_median": statistics.median(pt_deltas) if pt_deltas else None,
            "reference_free": ref_free,
            "turns": per_turn,
        }
    finally:
        eng.close()
