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
import math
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

def generate_detective_brief(
    report: Mapping[str, Any],
    *,
    raw_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extract subtle anomalies & Layer 2 investigation leads from a Layer 1 suite report.

    When `raw_dir` (the directory containing `<tag>.jsonl.gz` raw captures for this model)
    is provided, also runs per-request Bragg ULP-lattice heterogeneity detection across each
    endpoint's logprobs to catch bimodal multi-backend load balancers.
    """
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

        # 6. Per-request Bragg ULP-lattice bimodal fleet detection & greedy self-argmax forensics over raw logprobs
        if raw_dir is not None:
            raw_base = Path(raw_dir)
            cand = raw_base / f"{tag}.jsonl.gz"
            if not cand.exists():
                cand = raw_base / f"{tag.replace('/', '__')}.jsonl.gz"
            if cand.exists():
                try:
                    raw_recs = _load_jsonl(cand)
                    het = detect_heterogeneous_fleet(raw_recs)
                    gsv = detect_greedy_self_violations(raw_recs)
                except Exception:
                    het = None
                    gsv = None
                if het and het.get("heterogeneous_detected"):
                    _add(
                        "high",
                        tag,
                        "heterogeneous_multi_backend",
                        str(het.get("reason") or "bimodal per-request ULP lattice detected"),
                        "Endpoint load-balances across distinct hardware/precision pools (e.g. FP16-casting vs FP32 backends) behind one API slug.",
                        "Split requests by per-request C(128)/C(16) lattice cluster and compare throughput, latency, and referee regret per pool.",
                    )
                if gsv and gsv.get("violation_detected"):
                    kind = str(gsv["classification"])
                    hyp_map = {
                        "stale_top_logprobs": "Serving engine returns stale/shifted top_logprobs (e.g. speculative/MTP buffer bug) whose entries contradict the emitted token's own logprob.",
                        "hidden_presence_penalty": f"Provider silently injects an unrequested presence/repetition penalty (~{gsv['max_self_regret']:.2f} logits) after computing top_logprobs, causing greedy requests to skip previously seen top-1 tokens.",
                        "hidden_nonzero_temperature": "Provider ignores temperature=0 and samples stochastically (T > 0), skipping novel top-1 tokens even when its own top_logprobs are internally consistent.",
                    }
                    next_map = {
                        "stale_top_logprobs": "Check whether consecutive tokens repeat identical top_logprobs arrays; avoid relying on this endpoint's top_logprobs for audit metrics.",
                        "hidden_presence_penalty": "Send explicit presence_penalty=0.0 and check whether greedy argmax violations drop to 0%.",
                        "hidden_nonzero_temperature": "Verify whether the provider enforces a hidden minimum temperature floor or ignores temperature=0.",
                    }
                    _add(
                        "high",
                        tag,
                        kind,
                        str(gsv["reason"]),
                        hyp_map.get(kind, "Greedy temperature=0 replies violate the endpoint's own reported argmax(top_logprobs)."),
                        next_map.get(kind, "Inspect individual greedy steps where chosen logprob falls below top_logprobs[0]."),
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
    top_p = req.get("top_p")
    top_k = req.get("top_k")
    min_p = req.get("min_p")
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
        "top_p": 1.0 if top_p is None else float(top_p),
        "top_k": 0 if top_k is None else int(top_k),
        "min_p": 0.0 if min_p is None else float(min_p),
        "date": rec.get("date"),
    }


def _stochastic_bucket_stats(
    tokens: Sequence[int],
    ref_tops: Sequence[Sequence[tuple[int, float]]],
    *,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    order: str = "top_p_first",
) -> Dict[str, float]:
    """Accumulate exact (K+1)-collapsed-tail excess-NLL statistics for unseeded stochastic sampling.

    Under an honest model sampling from `q_T` (with optional `top_p`, `min_p`, and `top_k`), each step's
    excess surprise `(-log q_T(y_t) - H(q_T))` is a zero-mean martingale difference with exact
    conditional variance `Var(-log q_T(Y_t))`, yielding an asymptotically N(0, 1) Z-score without
    requiring provider logprobs or RNG seed control.
    """
    T = max(float(temperature), 1e-4)
    mp = max(0.0, min(float(min_p), 0.9999))
    sum_diff = 0.0
    sum_var = 0.0
    sum_ent = 0.0
    n_tok = 0
    n_oob = 0
    for tok, raw in zip(tokens, ref_tops):
        if not raw:
            continue
        cand = list(raw[:top_k]) if (top_k and top_k > 0) else list(raw)
        raw_p = [(int(tid), math.exp(float(lp))) for tid, lp in cand]
        tail_raw = max(0.0, 1.0 - sum(p for _, p in raw_p)) if not (top_k and top_k > 0) else 0.0

        if order == "top_p_first" and (0.0 < top_p < 0.9999 or mp > 0.0):
            filt = list(zip(raw_p, cand))
            if mp > 0.0 and filt:
                p_cut = mp * filt[0][0][1]
                filt = [x for x in filt if x[0][1] >= p_cut] or [filt[0]]
            if 0.0 < top_p < 0.9999:
                kept: List[tuple[int, float]] = []
                cum = 0.0
                for (tid, p), (_, lp) in filt:
                    kept.append((tid, float(lp)))
                    cum += p
                    if cum >= top_p:
                        break
            else:
                kept = [(tid, float(lp)) for (tid, _), (_, lp) in filt]
            ms = max(lp / T for _, lp in kept)
            ws = [math.exp(lp / T - ms) for _, lp in kept]
            z_norm = sum(ws)
            buckets = [(tid, w / z_norm) for (tid, _), w in zip(kept, ws)]
            q_tail = 0.0
        else:
            if abs(T - 1.0) < 1e-6:
                if top_k and top_k > 0:
                    z_norm = sum(p for _, p in raw_p) or 1.0
                    buckets = [(tid, p / z_norm) for tid, p in raw_p]
                    q_tail = 0.0
                else:
                    buckets = raw_p
                    q_tail = tail_raw
            else:
                lp_floor = float(cand[-1][1])
                s_top = [(int(tid), float(lp) / T) for tid, lp in cand]
                has_tail = tail_raw > 1e-12
                tail_s = (math.log(tail_raw) + (1.0 / T - 1.0) * lp_floor) if has_tail else -1e9
                ms = max(max(s for _, s in s_top), tail_s)
                ws = [math.exp(s - ms) for _, s in s_top]
                wt = math.exp(tail_s - ms) if has_tail else 0.0
                z_norm = sum(ws) + wt
                buckets = [(tid, w / z_norm) for (tid, _), w in zip(s_top, ws)]
                q_tail = wt / z_norm
            if mp > 0.0 and buckets:
                p_cut = mp * buckets[0][1]
                kept_m = [(tid, p) for tid, p in buckets if p >= p_cut] or [buckets[0]]
                ks = sum(p for _, p in kept_m) or 1.0
                buckets = [(tid, p / ks) for tid, p in kept_m]
                q_tail = 0.0
            if 0.0 < top_p < 0.9999:
                kept_p: List[tuple[int, float]] = []
                cum = 0.0
                for tid, p in buckets:
                    kept_p.append((tid, p))
                    cum += p
                    if cum >= top_p:
                        break
                ks = sum(p for _, p in kept_p) or 1.0
                buckets = [(tid, p / ks) for tid, p in kept_p]
                q_tail = 0.0

        ps = [p for _, p in buckets if p > 0.0] + ([q_tail] if q_tail > 1e-12 else [])
        ent = -sum(p * math.log(p) for p in ps)
        var = sum(p * (-math.log(p) - ent) ** 2 for p in ps)
        bmap = dict(buckets)
        if int(tok) in bmap:
            nll = -math.log(max(bmap[int(tok)], 1e-12))
        else:
            n_oob += 1
            min_b = min(p for _, p in buckets)
            nll = -math.log(max(q_tail, min_b * 0.5, 1e-8))
        sum_diff += (nll - ent)
        sum_var += var
        sum_ent += ent
        n_tok += 1
    return {
        "sum_diff": sum_diff,
        "sum_var": sum_var,
        "sum_ent": sum_ent,
        "n_tokens": float(n_tok),
        "n_oob": float(n_oob),
    }


def stochastic_excess_nll(
    tokens: Sequence[int],
    ref_tops: Sequence[Sequence[tuple[int, float]]],
    *,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
) -> Dict[str, Any]:
    """Compute conservative Martingale Standardized Excess-NLL Z-score across standard sampler orders.

    Evaluates both `top_p/min_p -> temp` (llama.cpp) and `temp -> min_p/top_p` (vLLM/SGLang) and selects the
    more conservative (closer-to-zero) Z-score so legitimate engine sampler-order differences never
    cause false positives while genuine quantization or temperature-clamping cheats still fail cleanly.
    """
    tp = _stochastic_bucket_stats(tokens, ref_tops, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, order="top_p_first")
    tf = _stochastic_bucket_stats(tokens, ref_tops, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, order="temp_first")
    n = int(tp["n_tokens"])
    z_tp = tp["sum_diff"] / math.sqrt(max(tp["sum_var"], 1e-12)) if n else 0.0
    z_tf = tf["sum_diff"] / math.sqrt(max(tf["sum_var"], 1e-12)) if n else 0.0
    chosen = tp if abs(z_tp) <= abs(z_tf) else tf
    z_cons = z_tp if abs(z_tp) <= abs(z_tf) else z_tf
    return {
        "n_tokens": n,
        "z_stoch": round(z_cons, 3),
        "z_top_p_first": round(z_tp, 3),
        "z_temp_first": round(z_tf, 3),
        "excess_nll": round(chosen["sum_diff"] / max(n, 1), 5),
        "expected_entropy": round(chosen["sum_ent"] / max(n, 1), 5),
        "oob_rate": round(chosen["n_oob"] / max(n, 1), 4),
        "_raw_tp": tp,
        "_raw_tf": tf,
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


def detect_heterogeneous_fleet(
    turns: Sequence[Mapping[str, Any]],
    *,
    min_gaps_per_turn: int = 30,
    min_split_count: int = 2,
) -> Dict[str, Any]:
    """Detect silent multi-backend load balancing via per-request Bragg ULP-lattice bimodality.

    Pooling logprob gaps across an entire run hides heterogeneous fleets (e.g. a load balancer
    splitting traffic between an FP16-casting GPU pool and an FP32 pool behind one endpoint).
    Computing dyadic coherence C(16) and C(128) *per request* exposes bimodal backend routing
    without reference weights or extra API calls.
    """
    per_req: List[Dict[str, Any]] = []
    for t in turns:
        lps = t.get("logprobs")
        if not isinstance(lps, list):
            continue
        gaps: List[float] = []
        for s in lps:
            tops = s.get("top_logprobs") if isinstance(s, dict) else None
            if not isinstance(tops, list) or len(tops) < 2:
                continue
            vals = sorted(
                (float(x["logprob"]) for x in tops if isinstance(x, dict) and x.get("logprob") is not None),
                reverse=True,
            )
            if len(vals) < 2:
                continue
            t0 = vals[0]
            for v in vals[1:10]:
                g = t0 - v
                if 0.05 < g < 30.0:
                    gaps.append(g)
        if len(gaps) < min_gaps_per_turn:
            continue
        n = len(gaps)
        c16 = sum(math.cos(2.0 * math.pi * 16.0 * g) for g in gaps) / n
        c128 = sum(math.cos(2.0 * math.pi * 128.0 * g) for g in gaps) / n
        per_req.append({
            "turn_idx": t.get("turn_idx"),
            "n_gaps": n,
            "c16": round(c16, 4),
            "c128": round(c128, 4),
            "lattice": "bf16" if c16 >= 0.5 else ("fp16" if c128 >= 0.5 else "fp32_or_scaled"),
        })

    if len(per_req) < 2 * min_split_count:
        return {
            "requests_analyzed": len(per_req),
            "heterogeneous_detected": False,
            "lattice_counts": {},
            "reason": "",
        }

    counts: Dict[str, int] = {}
    for r in per_req:
        counts[r["lattice"]] = counts.get(r["lattice"], 0) + 1
    hi128 = sum(1 for r in per_req if r["c128"] >= 0.50)
    lo128 = sum(1 for r in per_req if r["c128"] <= 0.15)
    hi16 = sum(1 for r in per_req if r["c16"] >= 0.50)
    lo16 = sum(1 for r in per_req if r["c16"] <= 0.15)
    bimodal = (hi128 >= min_split_count and lo128 >= min_split_count) or (
        hi16 >= min_split_count and lo16 >= min_split_count
    )
    reason = (
        f"bimodal per-request ULP lattice across {len(per_req)} requests ({counts}; "
        f"C128 hi/lo={hi128}/{lo128}, C16 hi/lo={hi16}/{lo16}) — indicates heterogeneous multi-backend load balancing"
        if bimodal
        else ""
    )
    return {
        "requests_analyzed": len(per_req),
        "heterogeneous_detected": bimodal,
        "lattice_counts": counts,
        "c16_hi_lo": [hi16, lo16],
        "c128_hi_lo": [hi128, lo128],
        "reason": reason,
    }


def detect_greedy_self_violations(
    records: Sequence[Mapping[str, Any]],
    *,
    min_regret: float = 0.05,
    min_violations: int = 5,
) -> Dict[str, Any]:
    """Reference-free forensic classifier for temperature=0 endpoints violating their own `argmax(top_logprobs)`.

    Separates three distinct real-world root causes with zero reference weights:
      1. `stale_top_logprobs`: chosen token's reported `logprob` disagrees with its own `top_logprobs` entry
         (e.g. speculative/MTP stale buffer returning an earlier step's distribution).
      2. `hidden_presence_penalty`: `top_logprobs` is internally consistent, and >=85% of skipped top-1 tokens
         were already emitted earlier in the same reply (e.g. unrequested default `presence_penalty=1.5`).
      3. `hidden_nonzero_temperature`: `top_logprobs` is internally consistent, and skipped top-1 tokens are
         mostly novel (never emitted before), proving the server samples stochastically on `temperature=0`.
    """
    tot_lp = 0
    bad = 0
    stale = 0
    seen_top1 = 0
    novel_top1 = 0
    max_reg = 0.0

    for r in records:
        mode = r.get("mode")
        temp = r.get("temperature")
        if mode is not None and mode != "greedy":
            continue
        if mode is None and temp is not None and float(temp) > 1e-6:
            continue
        lps = r.get("logprobs")
        if not isinstance(lps, list):
            continue
        prev_toks: set[Any] = set()
        for s in lps:
            if not isinstance(s, Mapping):
                continue
            tok = s.get("token")
            lp = s.get("logprob")
            tops = s.get("top_logprobs")
            if isinstance(tops, list) and len(tops) >= 2 and lp is not None:
                valid_tops = [
                    (x.get("token"), float(x["logprob"]))
                    for x in tops
                    if isinstance(x, Mapping) and x.get("logprob") is not None
                ]
                if len(valid_tops) >= 2:
                    best_tok, best_lp = max(valid_tops, key=lambda kv: kv[1])
                    min_top = min(v for _, v in valid_tops)
                    lp_f = float(lp)
                    reg = best_lp - lp_f
                    tot_lp += 1
                    if reg > min_regret:
                        bad += 1
                        if reg > max_reg:
                            max_reg = reg
                        # Multiple distinct token IDs (e.g. partial UTF-8 bytes) can decode to the same string;
                        # match against ANY entry with the same decoded string before calling a stale mismatch.
                        tok_lps = [v for t_str, v in valid_tops if t_str == tok]
                        if (tok_lps and all(abs(v - lp_f) > 0.05 for v in tok_lps)) or (
                            not tok_lps and lp_f > min_top + 0.05
                        ):
                            stale += 1
                        elif best_tok in prev_toks:
                            seen_top1 += 1
                        else:
                            novel_top1 += 1
            prev_toks.add(tok)

    detected = bad >= min_violations and (bad / max(tot_lp, 1)) >= 0.005
    if not detected:
        return {
            "steps_analyzed": tot_lp,
            "violations": bad,
            "violation_detected": False,
            "classification": "clean",
            "stale_count": stale,
            "seen_top1_count": seen_top1,
            "novel_top1_count": novel_top1,
            "max_self_regret": round(max_reg, 4),
            "reason": "",
        }
    if stale / bad >= 0.50:
        cls = "stale_top_logprobs"
    elif seen_top1 / bad >= 0.85:
        cls = "hidden_presence_penalty"
    else:
        cls = "hidden_nonzero_temperature"
    rate_pct = 100.0 * bad / max(tot_lp, 1)
    reason = (
        f"{bad}/{tot_lp} ({rate_pct:.1f}%) greedy steps violate own argmax(top_logprobs) "
        f"(stale={stale}, prev_seen_top1={seen_top1}, novel_top1={novel_top1}, max_gap={max_reg:.3f} nats) -> {cls}"
    )
    return {
        "steps_analyzed": tot_lp,
        "violations": bad,
        "violation_detected": True,
        "classification": cls,
        "stale_count": stale,
        "seen_top1_count": seen_top1,
        "novel_top1_count": novel_top1,
        "max_self_regret": round(max_reg, 4),
        "reason": reason,
    }


def detect_logprob_dna_twins(
    endpoints_records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    nonsat_lp_cutoff: float = -0.10,
    f32_tol: float = 1e-6,
    min_nonsat_steps: int = 15,
    min_top5_exact: int = 5,
    min_f32_exact_rate: float = 0.15,
) -> List[Dict[str, Any]]:
    """Detect cross-provider shared backends or mismatched quantization tags via non-saturated float32 Logprob-DNA.

    Walks shared greedy token prefixes across pairs of endpoints from *different* root providers,
    filtering to non-saturated steps (`top1_lp < nonsat_lp_cutoff`) so trivial `logprob ~ 0.0` tokens
    never cause false matches. Two independent endpoints advertising different quantizations (e.g.
    FP8 vs FP4) or different stacks cannot produce repeated bit-exact IEEE-754 float32 top-5 logprobs
    (`|Δlp| <= 1e-6`) by coincidence.
    """
    parsed: Dict[str, Tuple[str, Dict[Any, List[Mapping[str, Any]]]]] = {}
    for ep_key, recs in endpoints_records.items():
        root = str(ep_key).split("__")[0].split("/")[0].lower()
        greedy: Dict[Any, List[Mapping[str, Any]]] = {}
        for r in recs:
            if r.get("mode") not in (None, "greedy"):
                continue
            toks = r.get("tokens") or r.get("logprobs")
            if isinstance(toks, list) and toks:
                pidx = r.get("prompt_idx", len(greedy))
                greedy[pidx] = toks
        if greedy:
            parsed[ep_key] = (root, greedy)

    keys = sorted(parsed.keys())
    hits: List[Dict[str, Any]] = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ka, kb = keys[i], keys[j]
            ra, ga = parsed[ka]
            rb, gb = parsed[kb]
            if ra == rb:
                continue
            common_p = sorted(set(ga.keys()) & set(gb.keys()))
            n_ns = 0
            ex_f32 = 0
            ex_top5 = 0
            n_top5 = 0
            dls: List[float] = []
            for p in common_p:
                ta, tb = ga[p], gb[p]
                for k in range(min(len(ta), len(tb))):
                    sa, sb = ta[k], tb[k]
                    lpa, lpb = sa.get("logprob"), sb.get("logprob")
                    tka, tkb = sa.get("token"), sb.get("token")
                    if lpa is not None and lpb is not None and float(lpa) < nonsat_lp_cutoff and float(lpb) < nonsat_lp_cutoff:
                        n_ns += 1
                        dl = abs(float(lpa) - float(lpb))
                        dls.append(dl)
                        if dl <= f32_tol:
                            ex_f32 += 1
                        tla = sa.get("top_logprobs") or []
                        tlb = sb.get("top_logprobs") or []
                        if len(tla) >= 5 and len(tlb) >= 5:
                            n_top5 += 1
                            if all(
                                tla[m].get("token") == tlb[m].get("token")
                                and tla[m].get("logprob") is not None
                                and tlb[m].get("logprob") is not None
                                and abs(float(tla[m]["logprob"]) - float(tlb[m]["logprob"])) <= f32_tol
                                for m in range(5)
                            ):
                                ex_top5 += 1
                    if tka != tkb:
                        break
            if n_ns >= min_nonsat_steps and ex_top5 >= min_top5_exact and (ex_f32 / n_ns) >= min_f32_exact_rate:
                hits.append({
                    "endpoint_a": ka,
                    "endpoint_b": kb,
                    "nonsat_steps": n_ns,
                    "nonsat_f32_exact": ex_f32,
                    "nonsat_f32_exact_pct": round(100.0 * ex_f32 / n_ns, 2),
                    "nonsat_top5_f32_exact": ex_top5,
                    "nonsat_top5_f32_exact_pct": round(100.0 * ex_top5 / max(1, n_top5), 2),
                    "median_abs_delta_lp": round(statistics.median(dls), 6),
                })
    hits.sort(key=lambda x: (-x["nonsat_top5_f32_exact_pct"], -x["nonsat_f32_exact_pct"]))
    return hits


def detect_context_drift(
    per_turn: Sequence[Mapping[str, Any]],
    *,
    split_tokens: int = 1500,
) -> Dict[str, Any]:
    """Compare short-context turns (< split_tokens) vs deep/long-context turns (>= split_tokens).

    Catches stealth dual-tier routing (serving honest FP8 on short single-turn prompts while
    quietly swapping to quantized weights, compressed KV cache, or sliding-window truncation on
    long multi-turn agent loops).
    """
    short_t = [t for t in per_turn if int(t.get("prompt_tokens_ours") or 0) < split_tokens]
    long_t = [t for t in per_turn if int(t.get("prompt_tokens_ours") or 0) >= split_tokens]

    s_g = [float(t["greedy_regret"]) for t in short_t if t.get("mode") == "greedy" and t.get("greedy_regret") is not None]
    l_g = [float(t["greedy_regret"]) for t in long_t if t.get("mode") == "greedy" and t.get("greedy_regret") is not None]
    s_w = [float(t["wgap"]) for t in short_t if t.get("wgap") is not None]
    l_w = [float(t["wgap"]) for t in long_t if t.get("wgap") is not None]
    s_z = [float(t["stochastic_z"]) for t in short_t if t.get("mode") == "stochastic" and t.get("stochastic_z") is not None]
    l_z = [float(t["stochastic_z"]) for t in long_t if t.get("mode") == "stochastic" and t.get("stochastic_z") is not None]

    short_reg = round(statistics.mean(s_g), 5) if s_g else None
    long_reg = round(statistics.mean(l_g), 5) if l_g else None
    reg_delta = round(long_reg - short_reg, 5) if (short_reg is not None and long_reg is not None) else None

    short_wg = round(statistics.mean(s_w), 5) if s_w else None
    long_wg = round(statistics.mean(l_w), 5) if l_w else None
    wg_ratio = round(long_wg / max(short_wg, 1e-4), 2) if (short_wg is not None and long_wg is not None) else None

    short_z = round(statistics.mean(s_z), 3) if s_z else None
    long_z = round(statistics.mean(l_z), 3) if l_z else None
    z_delta = round(long_z - short_z, 3) if (short_z is not None and long_z is not None) else None

    reasons: List[str] = []
    if reg_delta is not None and reg_delta >= 0.025:
        reasons.append(f"long-context greedy regret jumped +{reg_delta:.4f} ({short_reg:.4f} -> {long_reg:.4f})")
    if long_wg is not None and wg_ratio is not None and long_wg >= 0.06 and wg_ratio >= 2.5:
        reasons.append(f"long-context wgap amplified {wg_ratio:.1f}x ({short_wg:.4f} -> {long_wg:.4f})")
    if long_z is not None and z_delta is not None and long_z >= 3.5 and z_delta >= 3.0:
        reasons.append(f"long-context stochastic Z-score spiked +{z_delta:.2f} ({short_z:+.2f} -> {long_z:+.2f})")

    return {
        "split_tokens": split_tokens,
        "short_turns": len(short_t),
        "long_turns": len(long_t),
        "short_regret": short_reg,
        "long_regret": long_reg,
        "regret_delta": reg_delta,
        "short_wgap": short_wg,
        "long_wgap": long_wg,
        "wgap_ratio": wg_ratio,
        "short_z_stoch": short_z,
        "long_z_stoch": long_z,
        "z_delta": z_delta,
        "degradation_detected": bool(reasons),
        "reasons": reasons,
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

        greedy_tscores: List[List[Any]] = []
        reply_agrees: List[float] = []
        reply_wgaps: List[float] = []
        pt_deltas: List[int] = []
        per_turn: List[Dict[str, Any]] = []
        tok_total = 0
        stoch_tp = {"sum_diff": 0.0, "sum_var": 0.0, "sum_ent": 0.0, "n_tokens": 0.0, "n_oob": 0.0}
        stoch_tf = {"sum_diff": 0.0, "sum_var": 0.0, "sum_ent": 0.0, "n_tokens": 0.0, "n_oob": 0.0}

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
                out_ids = out_ids[:max_tokens]
                tops = tops[:max_tokens] if tops is not None else None
                lps = lps[:max_tokens] if lps is not None else None
            if not out_ids:
                continue

            from .metrics import score_token
            from .sampling import SamplingSpec

            temp = float(t.get("temperature") or 0.0)
            top_p = float(t.get("top_p") if t.get("top_p") is not None else 1.0)
            top_k = int(t.get("top_k") or 0)
            min_p = float(t.get("min_p") or 0.0)
            is_stoch = temp > 1e-6
            spec = SamplingSpec(mode="greedy")
            ref_steps = eng.score(ctx_ids, out_ids, k=64, temperature=1.0)

            tscores = []
            for j, (tok, rs) in enumerate(zip(out_ids, ref_steps)):
                rtop = tops[j] if (tops and j < len(tops)) else None
                rlp = lps[j] if (lps and j < len(lps)) else None
                tscores.append(score_token(tok, rs, spec, f"trace-{t['turn_idx']}", j, reported_top=rtop, reported_lp=rlp))

            if not tscores:
                continue
            reg = statistics.mean(x.regret for x in tscores)
            agr = statistics.mean(1.0 if x.agree else 0.0 for x in tscores)
            wg = [x.wgap for x in tscores if x.wgap is not None]
            if wg:
                reply_wgaps.append(statistics.mean(wg))
            tok_total += len(tscores)

            turn_stoch: Optional[Dict[str, Any]] = None
            if is_stoch:
                ref_tops_raw = [rs.top for rs in ref_steps]
                turn_stoch = stochastic_excess_nll(
                    out_ids, ref_tops_raw, temperature=temp, top_p=top_p, top_k=top_k, min_p=min_p,
                )
                for k_acc in stoch_tp:
                    stoch_tp[k_acc] += float(turn_stoch["_raw_tp"][k_acc])
                    stoch_tf[k_acc] += float(turn_stoch["_raw_tf"][k_acc])
            else:
                greedy_tscores.append(tscores)
                reply_agrees.append(agr)

            pt_rep = (t.get("usage") or {}).get("prompt_tokens")
            pt_delta = (int(pt_rep) - pt_ours) if isinstance(pt_rep, (int, float)) else None
            if pt_delta is not None:
                pt_deltas.append(pt_delta)

            turn_row: Dict[str, Any] = {
                "turn_idx": t["turn_idx"],
                "mode": "stochastic" if is_stoch else "greedy",
                "temperature": temp,
                "top_p": top_p,
                "n_messages": len(t["messages"]),
                "scored_tokens": len(tscores),
                "greedy_regret": round(reg, 5),
                "greedy_agreement": round(agr, 4),
                "wgap": round(statistics.mean(wg), 5) if wg else None,
                "prompt_tokens_ours": pt_ours,
                "prompt_tokens_reported": int(pt_rep) if isinstance(pt_rep, (int, float)) else None,
                "prompt_tokens_delta": pt_delta,
                "snippet": t["content"][:120],
            }
            if turn_stoch is not None:
                turn_row["stochastic_z"] = turn_stoch["z_stoch"]
                turn_row["stochastic_excess_nll"] = turn_stoch["excess_nll"]
            per_turn.append(turn_row)

        ci = stats.cluster_bootstrap_mean(greedy_tscores, "regret") if greedy_tscores else {"mean": None, "lo": None, "hi": None}
        mean_reg = float(ci["mean"]) if ci.get("mean") is not None else None
        lo_reg = float(ci["lo"]) if ci.get("lo") is not None else None
        hi_reg = float(ci["hi"]) if ci.get("hi") is not None else None

        n_stoch = int(stoch_tp["n_tokens"])
        stoch_summary: Optional[Dict[str, Any]] = None
        stoch_status: Optional[str] = None
        if n_stoch > 0:
            z_tp = stoch_tp["sum_diff"] / math.sqrt(max(stoch_tp["sum_var"], 1e-12))
            z_tf = stoch_tf["sum_diff"] / math.sqrt(max(stoch_tf["sum_var"], 1e-12))
            chosen_s = stoch_tp if abs(z_tp) <= abs(z_tf) else stoch_tf
            z_cons = z_tp if abs(z_tp) <= abs(z_tf) else z_tf
            if n_stoch < 64:
                stoch_status = "INCOMPLETE"
                direction = "insufficient_tokens"
            elif abs(z_cons) >= 4.0:
                stoch_status = "FAIL"
                direction = "excess_surprise" if z_cons > 0 else "under_dispersed_clamped"
            elif abs(z_cons) >= 3.0:
                stoch_status = "WARN"
                direction = "excess_surprise" if z_cons > 0 else "under_dispersed_clamped"
            else:
                stoch_status = "PASS"
                direction = "consistent"
            stoch_summary = {
                "scored_tokens": n_stoch,
                "z_stoch": round(z_cons, 3),
                "z_top_p_first": round(z_tp, 3),
                "z_temp_first": round(z_tf, 3),
                "excess_nll": round(chosen_s["sum_diff"] / n_stoch, 5),
                "expected_entropy": round(chosen_s["sum_ent"] / n_stoch, 5),
                "oob_rate": round(chosen_s["n_oob"] / n_stoch, 4),
                "direction": direction,
                "status": stoch_status,
            }

        ctx_drift = detect_context_drift(per_turn)
        fleet_het = detect_heterogeneous_fleet(turns)
        self_viol = detect_greedy_self_violations(turns)
        greedy_status = None if mean_reg is None else ("FAIL" if mean_reg >= 0.08 else ("WARN" if mean_reg >= 0.025 else "PASS"))
        mode_statuses = [s for s in (greedy_status, stoch_status) if s is not None]
        if not mode_statuses:
            status = "INCOMPLETE"
        elif "FAIL" in mode_statuses:
            status = "FAIL"
        elif "WARN" in mode_statuses or ctx_drift["degradation_detected"] or self_viol["violation_detected"]:
            status = "WARN"
        elif "PASS" in mode_statuses:
            status = "PASS"
        else:
            status = "INCOMPLETE"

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
            "stochastic": stoch_summary,
            "context_drift": ctx_drift,
            "heterogeneous_fleet": fleet_het,
            "greedy_self_violations": self_viol,
            "wgap": round(statistics.mean(reply_wgaps), 5) if reply_wgaps else None,
            "prompt_tokens_delta_median": statistics.median(pt_deltas) if pt_deltas else None,
            "reference_free": ref_free,
            "turns": per_turn,
        }
    finally:
        eng.close()
