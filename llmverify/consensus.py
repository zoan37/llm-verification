"""Referee-free multi-provider consensus, shared-backend forensics & on-demand drift diff.

Designed for models too large to run a local referee (200B-700B+ open models or
closed models) and fast ad-hoc provider vetting.

Epistemic boundary (made explicit in every report):
  - **Tier A — Reference-free absolute invariants** hold even if *every* provider
    is degraded: logprob alignment, temperature-1 logprob self-consistency,
    temperature-0 determinism, response-caching detection, error/stall rates.
  - **Tier B — Peer-consensus & shared-backend forensics** prove *relative
    divergence* (an endpoint serving a different distribution from its peers) and
    *shared hidden deployments* (distinct provider names emitting near-identical
    streams), **but cannot rule out universal degradation shared by all
    providers**. Supplying a trusted ``anchor`` or a local ``--referee`` upgrades
    that claim to ground-truth weight fidelity.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .peer import (
    finite_lp,
    greedy_texts,
    logprob_alignment,
    prefix_agreement,
    self_consistency,
    shared_prefix_chars,
)

EPISTEMIC_CAVEAT_REFEREE_FREE = (
    "Referee-free peer consensus proves relative divergence between providers and "
    "detects reference-free invariant violations, but CANNOT rule out universal "
    "degradation shared across all endpoints. Pair with a local --referee (or pin "
    "a verified --anchor) to establish ground-truth weight fidelity."
)

EPISTEMIC_CAVEAT_ANCHORED = (
    "Anchor-relative consensus measures every endpoint against the pinned anchor "
    "rather than a full local weights referee; weight fidelity is only as strong "
    "as trust in the chosen anchor."
)


def _provider_root(tag: str) -> str:
    """Normalize provider family name (e.g. 'baseten__fp4__us' -> 'baseten')."""
    base = tag.split("__", 1)[0].split("/", 1)[0].strip().lower()
    return base


def _percentile(vals: Sequence[float], pct: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, int(math.ceil(idx)))
    frac = idx - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _greedy_determinism(raw: Sequence[Mapping[str, Any]]) -> Tuple[Optional[float], Optional[float], int]:
    """Check repeatability across greedy + repeat records for identical prompt_idx.

    Returns ``(exact_match_rate, median_prefix_share, n_pairs)``.
    """
    by_prompt: Dict[int, List[str]] = {}
    for r in raw:
        if r.get("mode") in ("greedy", "repeat") and r.get("content"):
            txt = ((r.get("reasoning") or "") + "\n\n" + str(r["content"])).lstrip()
            by_prompt.setdefault(int(r["prompt_idx"]), []).append(txt)
    exacts: List[float] = []
    shares: List[float] = []
    for texts in by_prompt.values():
        if len(texts) < 2:
            continue
        base = texts[0]
        for other in texts[1:]:
            exacts.append(1.0 if base == other else 0.0)
            denom = max(1, min(len(base), len(other), 200))
            shares.append(min(1.0, shared_prefix_chars(base, other) / denom))
    if not exacts:
        return None, None, 0
    return sum(exacts) / len(exacts), statistics.median(shares), len(exacts)


def _sample_cache_suspicion(raw: Sequence[Mapping[str, Any]]) -> Tuple[Optional[float], int]:
    """Detect suspicious verbatim repetition at temperature 1 (response caching or stuck T=0).

    Compares multiple ``sample`` records on the same prompt when present, or checks
    whether ``sample`` replies reproduce long ``greedy`` replies verbatim.
    """
    sample_by_p: Dict[int, List[str]] = {}
    greedy_by_p: Dict[int, str] = {}
    for r in raw:
        txt = (r.get("content") or "").strip()
        if len(txt) < 80:
            continue
        pidx = int(r["prompt_idx"])
        if r.get("mode") == "sample":
            sample_by_p.setdefault(pidx, []).append(txt)
        elif r.get("mode") == "greedy" and pidx not in greedy_by_p:
            greedy_by_p[pidx] = txt

    # Prefer direct repeat sample comparisons if available
    dup_hits = 0
    dup_total = 0
    for texts in sample_by_p.values():
        if len(texts) >= 2:
            for a, b in combinations(texts, 2):
                dup_total += 1
                if a == b:
                    dup_hits += 1
    if dup_total >= 3:
        return dup_hits / dup_total, dup_total

    # Fallback: long (>=120 char) T=1 samples verbatim identical to T=0 greedy
    gs_hits = 0
    gs_total = 0
    for pidx, samples in sample_by_p.items():
        g = greedy_by_p.get(pidx)
        if g and len(g) >= 120:
            gs_total += 1
            if samples[0] == g:
                gs_hits += 1
    if gs_total >= 5:
        return gs_hits / gs_total, gs_total
    return None, 0


def _greedy_token_lps(raw: Sequence[Mapping[str, Any]]) -> Dict[int, List[Tuple[str, float]]]:
    """Extract first greedy reply's ``[(token_str, logprob), ...]`` per prompt when available."""
    out: Dict[int, List[Tuple[str, float]]] = {}
    for r in raw:
        if r.get("mode") != "greedy" or r.get("prompt_idx") in out:
            continue
        lps = r.get("logprobs")
        if not isinstance(lps, list) or len(lps) < 8:
            continue
        seq: List[Tuple[str, float]] = []
        for item in lps:
            if isinstance(item, dict):
                tok = item.get("token")
                lp = finite_lp(item.get("logprob"))
                if isinstance(tok, str) and lp is not None:
                    seq.append((tok, lp))
        if len(seq) >= 8:
            out[int(r["prompt_idx"])] = seq
    return out


def _pairwise_lp_l1(
    seq_a: Mapping[int, List[Tuple[str, float]]],
    seq_b: Mapping[int, List[Tuple[str, float]]],
) -> Optional[float]:
    """Mean |lp_A - lp_B| over matching greedy prefix tokens across shared prompts."""
    diffs: List[float] = []
    for pidx in set(seq_a) & set(seq_b):
        la, lb = seq_a[pidx], seq_b[pidx]
        n = min(len(la), len(lb))
        for i in range(n):
            if la[i][0] != lb[i][0]:
                break
            diffs.append(abs(la[i][1] - lb[i][1]))
    if len(diffs) < 25:
        return None
    return sum(diffs) / len(diffs)


@dataclass
class EndpointConsensus:
    tag: str
    verdict: str  # CONSENSUS_CLEAN | CONSENSUS_OUTLIER | MODERATE_DIVERGENCE | INVARIANT_FAIL | DEGRADED_OR_STALLING | INSUFFICIENT_DATA
    n_records: int
    n_greedy: int
    error_rate: float
    empty_rate: float
    latency_p50_s: Optional[float] = None
    latency_p95_s: Optional[float] = None
    stall_count: int = 0
    quantization: Optional[str] = None
    median_peer_agreement: Optional[float] = None
    peer_ratio: Optional[float] = None
    peer_z: Optional[float] = None
    median_peer_lcp_chars: Optional[float] = None
    anchor_agreement: Optional[float] = None
    median_peer_lp_l1: Optional[float] = None
    greedy_determinism: Optional[float] = None
    greedy_repeat_prefix: Optional[float] = None
    sample_verbatim_rate: Optional[float] = None
    logprob_bad_share: Optional[float] = None
    self_consistency_p: Optional[float] = None
    invariant_flags: List[str] = field(default_factory=list)
    consensus_flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tag": self.tag,
            "verdict": self.verdict,
            "n_records": self.n_records,
            "n_greedy": self.n_greedy,
            "quantization": self.quantization,
            "error_rate": round(self.error_rate, 4),
            "empty_rate": round(self.empty_rate, 4),
            "latency_p50_s": round(self.latency_p50_s, 2) if self.latency_p50_s is not None else None,
            "latency_p95_s": round(self.latency_p95_s, 2) if self.latency_p95_s is not None else None,
            "stall_count": self.stall_count,
            "median_peer_agreement": round(self.median_peer_agreement, 4) if self.median_peer_agreement is not None else None,
            "peer_ratio": round(self.peer_ratio, 3) if self.peer_ratio is not None else None,
            "peer_z": round(self.peer_z, 2) if self.peer_z is not None else None,
            "median_peer_lcp_chars": round(self.median_peer_lcp_chars, 1) if self.median_peer_lcp_chars is not None else None,
            "anchor_agreement": round(self.anchor_agreement, 4) if self.anchor_agreement is not None else None,
            "median_peer_lp_l1": round(self.median_peer_lp_l1, 4) if self.median_peer_lp_l1 is not None else None,
            "greedy_determinism": round(self.greedy_determinism, 3) if self.greedy_determinism is not None else None,
            "greedy_repeat_prefix": round(self.greedy_repeat_prefix, 3) if self.greedy_repeat_prefix is not None else None,
            "sample_verbatim_rate": round(self.sample_verbatim_rate, 3) if self.sample_verbatim_rate is not None else None,
            "logprob_bad_share": round(self.logprob_bad_share, 4) if self.logprob_bad_share is not None else None,
            "self_consistency_p": self.self_consistency_p,
            "invariant_flags": list(self.invariant_flags),
            "consensus_flags": list(self.consensus_flags),
        }


@dataclass
class SharedBackendPair:
    endpoint_a: str
    endpoint_b: str
    exact_match_rate: float
    median_lcp_chars: float
    lcp_ratio_vs_background: float
    n_shared_prompts: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "endpoint_a": self.endpoint_a,
            "endpoint_b": self.endpoint_b,
            "exact_match_rate": round(self.exact_match_rate, 3),
            "median_lcp_chars": round(self.median_lcp_chars, 1),
            "lcp_ratio_vs_background": round(self.lcp_ratio_vs_background, 2),
            "n_shared_prompts": self.n_shared_prompts,
        }


@dataclass
class ConsensusReport:
    model: str
    source: str
    epistemic_mode: str  # "referee_free_peer_consensus" | "anchor_relative"
    epistemic_caveat: str
    anchor: Optional[str]
    cluster_median_agreement: Optional[float]
    cluster_mad_agreement: Optional[float]
    background_median_lcp_chars: Optional[float]
    endpoints: Dict[str, EndpointConsensus] = field(default_factory=dict)
    shared_backends: List[SharedBackendPair] = field(default_factory=list)
    pair_agreement_matrix: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "llmverify-consensus-v1",
            "model": self.model,
            "source": self.source,
            "epistemic_mode": self.epistemic_mode,
            "epistemic_caveat": self.epistemic_caveat,
            "anchor": self.anchor,
            "cluster_median_agreement": (
                round(self.cluster_median_agreement, 4) if self.cluster_median_agreement is not None else None
            ),
            "cluster_mad_agreement": (
                round(self.cluster_mad_agreement, 4) if self.cluster_mad_agreement is not None else None
            ),
            "background_median_lcp_chars": (
                round(self.background_median_lcp_chars, 1) if self.background_median_lcp_chars is not None else None
            ),
            "endpoints": {k: v.to_dict() for k, v in self.endpoints.items()},
            "shared_backends": [s.to_dict() for s in self.shared_backends],
            "pair_agreement_matrix": self.pair_agreement_matrix,
        }

    def summary(self) -> str:
        lines = [
            f"=== Multi-Provider Consensus Audit: {self.model} ({len(self.endpoints)} endpoints) ===",
            f"Mode: {self.epistemic_mode}" + (f" (anchor={self.anchor})" if self.anchor else ""),
            f"Caveat: {self.epistemic_caveat}",
        ]
        if self.cluster_median_agreement is not None:
            lines.append(
                f"Peer cluster median agreement: {self.cluster_median_agreement * 100:.1f}% "
                f"(MAD={((self.cluster_mad_agreement or 0.0) * 100):.1f}%, "
                f"bg median LCP={self.background_median_lcp_chars or 0.0:.0f} chars)"
            )
        order = sorted(
            self.endpoints.values(),
            key=lambda e: (
                0 if e.verdict == "CONSENSUS_CLEAN" else 1 if e.verdict == "MODERATE_DIVERGENCE" else 2,
                -(e.median_peer_agreement if e.median_peer_agreement is not None else -1.0),
                e.tag,
            ),
        )
        lines.append(
            f"{'Endpoint':30s} {'Verdict':21s} {'PeerAgr':8s} {'Ratio':6s} {'LCP':6s} {'p95':6s} {'Flags'}"
        )
        lines.append("-" * 105)
        for e in order:
            pa_s = f"{e.median_peer_agreement * 100:5.1f}%" if e.median_peer_agreement is not None else "   n/a"
            rt_s = f"{e.peer_ratio:5.2f}x" if e.peer_ratio is not None else "  n/a"
            lcp_s = f"{e.median_peer_lcp_chars:5.0f}" if e.median_peer_lcp_chars is not None else "  n/a"
            p95_s = f"{e.latency_p95_s:4.1f}s" if e.latency_p95_s is not None else "  n/a"
            all_f = "; ".join(e.invariant_flags + e.consensus_flags)
            lines.append(f"{e.tag:30s} {e.verdict:21s} {pa_s:8s} {rt_s:6s} {lcp_s:6s} {p95_s:6s} {all_f}")
        if self.shared_backends:
            lines.append("\nSuspected shared upstream backends (distinct provider tags):")
            for sb in self.shared_backends:
                lines.append(
                    f"  - {sb.endpoint_a} <-> {sb.endpoint_b}: "
                    f"exact={sb.exact_match_rate * 100:.1f}%, median_LCP={sb.median_lcp_chars:.0f}ch "
                    f"({sb.lcp_ratio_vs_background:.1f}x background, n={sb.n_shared_prompts})"
                )
        return "\n".join(lines)


def analyze_provider_consensus(
    raw_by_endpoint: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    model: str = "unknown",
    source: str = "memory",
    anchor: Optional[str] = None,
    include_local: bool = False,
    min_prefix_len: int = 200,
    stall_threshold_s: float = 20.0,
) -> ConsensusReport:
    """Analyze multi-provider raw records with strict separation of absolute invariants vs peer consensus."""
    _SYNTHETIC_LOCAL_PREFIXES = ("local__substitute-", "local__cheat-", "local__kv4-")
    filtered: Dict[str, List[Mapping[str, Any]]] = {}
    for tag, recs in raw_by_endpoint.items():
        if tag != anchor and tag.startswith(_SYNTHETIC_LOCAL_PREFIXES):
            continue
        if not include_local and tag.startswith("local__") and tag != anchor:
            continue
        filtered[tag] = list(recs)

    names = sorted(filtered.keys())
    # If some endpoints emit `reasoning` on greedy replies while others do not, compare answer `content`
    # across all endpoints so formatting/reasoning-visibility differences do not create false outliers.
    ep_has_reasoning = [
        any(r.get("mode") == "greedy" and r.get("reasoning") for r in filtered[t])
        for t in names
        if any(r.get("mode") == "greedy" and r.get("content") for r in filtered[t])
    ]
    mixed_reasoning = bool(ep_has_reasoning) and any(ep_has_reasoning) and not all(ep_has_reasoning)
    g_texts: Dict[str, Dict[int, str]] = {
        t: greedy_texts(list(filtered[t]), include_reasoning=not mixed_reasoning)
        for t in names
    }
    # Adapt min_prefix_len if typical replies are shorter than 200 chars so one verbose outlier
    # cannot zero out pairwise comparisons among shorter replies.
    all_lens = [len(txt) for m in g_texts.values() for txt in m.values() if txt]
    eff_min_len = min_prefix_len
    if all_lens:
        med_len = statistics.median(all_lens)
        if med_len < min_prefix_len:
            eff_min_len = max(20, int(med_len * 0.75))

    # Build pairwise prefix agreement, LCP chars, and exact match rates
    pa_raw = prefix_agreement(g_texts, min_len=eff_min_len)
    # Deduplicate peer voting by provider root so a single provider with many endpoints
    # cannot outvote honest peers (neither inside an endpoint's score nor in cluster_med/MAD).
    dedup_med_agr: Dict[str, Optional[float]] = {}
    root_by_tag: Dict[str, str] = {tag: _provider_root(tag) for tag in names}
    distinct_roots_with_greedy = {root_by_tag[t] for t in names if len(g_texts[t]) >= 5}
    for tag in names:
        my_root = root_by_tag[tag]
        by_root: Dict[str, List[float]] = {}
        for other, val in (pa_raw[tag].get("pairs") or {}).items():
            if val is None:
                continue
            oroot = root_by_tag[other]
            if oroot != my_root:
                by_root.setdefault(oroot, []).append(float(val))
        if len(by_root) >= 2:
            dedup_med_agr[tag] = float(statistics.median(statistics.median(vs) for vs in by_root.values()))
        elif len(by_root) == 1:
            only_vs = next(iter(by_root.values()))
            dedup_med_agr[tag] = float(statistics.median(only_vs))
        else:
            dedup_med_agr[tag] = None
    pair_lcp: Dict[Tuple[str, str], float] = {}
    pair_exact: Dict[Tuple[str, str], Tuple[float, int]] = {}
    bg_lcps: List[float] = []

    for a, b in combinations(names, 2):
        common = sorted(set(g_texts[a]) & set(g_texts[b]))
        if len(common) < 5:
            continue
        lcps: List[int] = []
        exacts = 0
        for pidx in common:
            xa, xb = g_texts[a][pidx], g_texts[b][pidx]
            lcps.append(shared_prefix_chars(xa, xb))
            if xa == xb:
                exacts += 1
        med_lcp = float(statistics.median(lcps))
        ex_rate = exacts / len(common)
        pair_lcp[(a, b)] = pair_lcp[(b, a)] = med_lcp
        pair_exact[(a, b)] = pair_exact[(b, a)] = (ex_rate, len(common))
        if _provider_root(a) != _provider_root(b):
            bg_lcps.append(med_lcp)

    bg_median_lcp = float(statistics.median(bg_lcps)) if bg_lcps else None

    # Cross-endpoint logprob divergence (only among endpoints exposing greedy logprobs)
    lp_seqs = {t: _greedy_token_lps(filtered[t]) for t in names}
    pair_lp_l1: Dict[Tuple[str, str], float] = {}
    for a, b in combinations(names, 2):
        if lp_seqs[a] and lp_seqs[b]:
            d = _pairwise_lp_l1(lp_seqs[a], lp_seqs[b])
            if d is not None:
                pair_lp_l1[(a, b)] = pair_lp_l1[(b, a)] = d

    # Peer cluster robust center: ONE median value per distinct provider root (prevents alias outvoting)
    by_root_agrs: Dict[str, List[float]] = {}
    for t in names:
        v = dedup_med_agr.get(t)
        if v is not None:
            by_root_agrs.setdefault(root_by_tag[t], []).append(float(v))
    peer_agrs = [float(statistics.median(vs)) for vs in by_root_agrs.values()]
    cluster_med = float(statistics.median(peer_agrs)) if peer_agrs else None
    cluster_mad = (
        float(statistics.median(abs(x - cluster_med) for x in peer_agrs))
        if (peer_agrs and cluster_med is not None)
        else None
    )
    anchor_agrs_cohort: List[float] = []
    if anchor and anchor in names:
        for t in names:
            if t != anchor:
                av = pa_raw[t]["pairs"].get(anchor)
                if av is not None:
                    anchor_agrs_cohort.append(float(av))
    med_anchor_agr = float(statistics.median(anchor_agrs_cohort)) if anchor_agrs_cohort else None

    # Detect suspected hidden shared backends across distinct provider families.
    # On large cohorts (e.g. 50+ endpoints on a peaked model), independent clean FP8
    # providers can naturally match 25-50% of short greedy prompts; anchor against the
    # 90th-percentile background LCP and reject pairs whose logprobs diverge materially.
    shared_backends: List[SharedBackendPair] = []
    if bg_median_lcp is not None:
        denom_lcp = max(15.0, bg_median_lcp)
        sorted_bg = sorted(bg_lcps)
        bg_p90_lcp = float(sorted_bg[min(len(sorted_bg) - 1, int(0.90 * len(sorted_bg)))]) if sorted_bg else denom_lcp
        for a, b in combinations(names, 2):
            if _provider_root(a) == _provider_root(b):
                continue
            if (a, b) not in pair_exact:
                continue
            lp_dist = pair_lp_l1.get((a, b))
            if lp_dist is not None and lp_dist > 0.008:
                continue
            ex_rate, n_sh = pair_exact[(a, b)]
            med_lcp = pair_lcp[(a, b)]
            ratio = med_lcp / denom_lcp
            high_exact = ex_rate >= 0.75 and med_lcp > bg_median_lcp
            strong_combo = ex_rate >= 0.60 and ratio >= 3.5 and med_lcp >= max(220.0, 2.0 * bg_p90_lcp)
            extreme_lcp = ratio >= 6.0 and med_lcp >= max(280.0, 2.5 * bg_p90_lcp)
            if high_exact or strong_combo or extreme_lcp:
                shared_backends.append(
                    SharedBackendPair(
                        endpoint_a=a,
                        endpoint_b=b,
                        exact_match_rate=ex_rate,
                        median_lcp_chars=med_lcp,
                        lcp_ratio_vs_background=ratio,
                        n_shared_prompts=n_sh,
                    )
                )
    shared_backends.sort(key=lambda s: (-s.exact_match_rate, -s.lcp_ratio_vs_background))

    # Per-endpoint Tier A invariants + Tier B consensus classification
    ep_results: Dict[str, EndpointConsensus] = {}
    for tag in names:
        recs = filtered[tag]
        n_rec = len(recs)
        n_err = sum(1 for r in recs if r.get("error"))
        n_empty = sum(1 for r in recs if not r.get("error") and not (r.get("content") or r.get("reasoning")))
        lats = [float(r["latency_s"]) for r in recs if isinstance(r.get("latency_s"), (int, float)) and not r.get("error")]
        stalls = sum(1 for x in lats if x >= stall_threshold_s)
        quant = next((str(r["quantization"]) for r in recs if r.get("quantization")), None)

        inv_flags: List[str] = []
        cons_flags: List[str] = []

        err_rate = (n_err / n_rec) if n_rec else 1.0
        empty_rate = (n_empty / max(1, n_rec - n_err)) if n_rec else 0.0
        if err_rate >= 0.25:
            inv_flags.append(f"high error rate ({err_rate * 100:.0f}%)")
        if empty_rate >= 0.25:
            inv_flags.append(f"high empty-reply rate ({empty_rate * 100:.0f}%)")

        # Tier A: logprob alignment & self-consistency
        lp_align = logprob_alignment(list(recs))
        lp_bad = lp_align["bad_share"] if lp_align else None
        if lp_bad is not None and lp_bad > 0.02:
            inv_flags.append(f"logprob alignment mismatch ({lp_bad * 100:.1f}% of tokens)")

        sc = self_consistency(list(recs))
        sc_p = sc["p"] if sc else None
        if sc and sc["p"] < 1e-4 and sc["ks"] > 0.12:
            inv_flags.append(f"T=1 logprob self-consistency failed (KS={sc['ks']:.3f}, p={sc['p']:.1e})")

        # Tier A: greedy determinism & T=1 response caching
        # Calibrate against peer cluster agreement when available so MoE batching jitter
        # (where honest peers only share ~25-40% prefix) is not misflagged as T=0 sampling.
        g_det, g_rep_pfx, n_rep_pairs = _greedy_determinism(recs)
        det_pfx_thresh = min(0.15, 0.35 * cluster_med) if (cluster_med is not None and cluster_med > 0.05) else 0.15
        if g_det is not None and n_rep_pairs >= 4 and (g_rep_pfx or 0.0) < det_pfx_thresh and g_det < 0.15:
            inv_flags.append(f"non-deterministic at T=0 (repeat prefix={(g_rep_pfx or 0.0) * 100:.0f}%)")

        s_verb, n_sc_pairs = _sample_cache_suspicion(recs)
        if s_verb is not None and n_sc_pairs >= 5 and s_verb >= 0.75:
            inv_flags.append(f"suspected response caching / stuck T=0 ({s_verb * 100:.0f}% verbatim T=1 repeats)")

        if stalls >= max(3, int(len(lats) * 0.15)) and lats:
            inv_flags.append(f"latency stalls ({stalls}/{len(lats)} requests >= {stall_threshold_s:.0f}s)")

        # Tier B: peer consensus + optional anchor + cross-endpoint logprob divergence
        med_agr = dedup_med_agr.get(tag)
        peer_lcps = [pair_lcp[(tag, other)] for other in names if other != tag and (tag, other) in pair_lcp]
        med_lcp_t = float(statistics.median(peer_lcps)) if peer_lcps else None
        lp_l1s = [pair_lp_l1[(tag, other)] for other in names if other != tag and (tag, other) in pair_lp_l1]
        med_lp_l1 = float(statistics.median(lp_l1s)) if lp_l1s else None

        anchor_agr = None
        if anchor and anchor in names and anchor != tag:
            anchor_agr = pa_raw[tag]["pairs"].get(anchor)
        elif anchor and anchor == tag:
            anchor_agr = 1.0

        peer_ratio = None
        peer_z = None
        if med_agr is not None and cluster_med is not None and cluster_med > 1e-6:
            peer_ratio = med_agr / cluster_med
            scale = max(0.02, 1.4826 * (cluster_mad or 0.0))
            peer_z = (med_agr - cluster_med) / scale

            if tag != anchor and len(distinct_roots_with_greedy) >= 3:
                if peer_ratio < 0.45 or (cluster_med >= 0.20 and med_agr < 0.08):
                    cons_flags.append(
                        f"peer consensus outlier (agreement={med_agr * 100:.1f}% vs cluster {cluster_med * 100:.1f}%, {peer_ratio:.2f}x)"
                    )
                elif peer_ratio < 0.65 and (peer_z is not None and peer_z <= -2.5):
                    cons_flags.append(
                        f"moderate peer divergence (agreement={med_agr * 100:.1f}% vs cluster {cluster_med * 100:.1f}%, z={peer_z:.1f})"
                    )

        if anchor_agr is not None and anchor != tag:
            anc_thr = min(0.15, 0.50 * med_anchor_agr) if (med_anchor_agr is not None and med_anchor_agr >= 0.15) else 0.15
            if anchor_agr < anc_thr:
                cons_flags.append(f"diverges sharply from anchor '{anchor}' ({anchor_agr * 100:.1f}% prefix agreement)")

        if med_lp_l1 is not None and med_lp_l1 > 0.25:
            cons_flags.append(f"elevated cross-endpoint logprob L1 ({med_lp_l1:.3f} nats)")

        # Final verdict assignment (evaluate hard Tier A invariant failures BEFORE INSUFFICIENT_DATA!)
        has_inv_fail = any(
            f.startswith(("high error rate", "high empty-reply", "logprob alignment", "T=1 logprob", "suspected response caching", "non-deterministic"))
            for f in inv_flags
        )
        if any(f.startswith(("peer consensus outlier", "diverges sharply from anchor")) for f in cons_flags):
            verdict = "CONSENSUS_OUTLIER"
        elif has_inv_fail:
            verdict = "INVARIANT_FAIL"
        elif len(g_texts[tag]) < 5:
            verdict = "INSUFFICIENT_DATA"
        elif any(f.startswith("latency stalls") for f in inv_flags):
            verdict = "DEGRADED_OR_STALLING"
        elif cons_flags:
            verdict = "MODERATE_DIVERGENCE"
        else:
            verdict = "CONSENSUS_CLEAN"

        ep_results[tag] = EndpointConsensus(
            tag=tag,
            verdict=verdict,
            n_records=n_rec,
            n_greedy=len(g_texts[tag]),
            error_rate=err_rate,
            empty_rate=empty_rate,
            latency_p50_s=_percentile(lats, 50),
            latency_p95_s=_percentile(lats, 95),
            stall_count=stalls,
            quantization=quant,
            median_peer_agreement=med_agr,
            peer_ratio=peer_ratio,
            peer_z=peer_z,
            median_peer_lcp_chars=med_lcp_t,
            anchor_agreement=anchor_agr,
            median_peer_lp_l1=med_lp_l1,
            greedy_determinism=g_det,
            greedy_repeat_prefix=g_rep_pfx,
            sample_verbatim_rate=s_verb,
            logprob_bad_share=lp_bad,
            self_consistency_p=sc_p,
            invariant_flags=inv_flags,
            consensus_flags=cons_flags,
        )

    matrix = {
        a: {b: (round(pa_raw[a]["pairs"][b], 4) if pa_raw[a]["pairs"].get(b) is not None else None) for b in names if b != a}
        for a in names
    }
    mode = "anchor_relative" if anchor else "referee_free_peer_consensus"
    caveat = EPISTEMIC_CAVEAT_ANCHORED if anchor else EPISTEMIC_CAVEAT_REFEREE_FREE
    return ConsensusReport(
        model=model,
        source=source,
        epistemic_mode=mode,
        epistemic_caveat=caveat,
        anchor=anchor,
        cluster_median_agreement=cluster_med,
        cluster_mad_agreement=cluster_mad,
        background_median_lcp_chars=bg_median_lcp,
        endpoints=ep_results,
        shared_backends=shared_backends,
        pair_agreement_matrix=matrix,
    )


def load_raw_dir(raw_dir: Union[str, Path]) -> Dict[str, List[dict]]:
    """Load all ``*.jsonl.gz`` (or ``*.jsonl``) endpoint files from a collected raw directory."""
    d = Path(raw_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"raw directory not found: {d}")
    out: Dict[str, List[dict]] = {}
    for p in sorted(d.glob("*.jsonl.gz")):
        tag = p.name[: -len(".jsonl.gz")]
        with gzip.open(p, "rt", encoding="utf-8") as f:
            out[tag] = [json.loads(line) for line in f if line.strip()]
    for p in sorted(d.glob("*.jsonl")):
        tag = p.stem
        if tag not in out:
            out[tag] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out


# ---------------------------------------------------------------------------
# On-Demand Ad-Hoc Drift Diff (works on consensus-v1 OR snapshot JSON files)
# ---------------------------------------------------------------------------


def diff_eval_reports(
    old_data: Union[Mapping[str, Any], str, Path],
    new_data: Union[Mapping[str, Any], str, Path],
) -> Dict[str, Any]:
    """Compare two saved ``eval-model`` or ``snapshot`` JSON reports and highlight meaningful drift."""
    old_label = str(old_data) if isinstance(old_data, (str, Path)) else "previous"
    new_label = str(new_data) if isinstance(new_data, (str, Path)) else "current"
    old_d = json.loads(Path(old_data).read_text(encoding="utf-8")) if isinstance(old_data, (str, Path)) else dict(old_data)
    new_d = json.loads(Path(new_data).read_text(encoding="utf-8")) if isinstance(new_data, (str, Path)) else dict(new_data)

    old_eps = old_d.get("endpoints") or {}
    new_eps = new_d.get("endpoints") or {}
    old_keys = {k for k in old_eps if not k.startswith("local__")}
    new_keys = {k for k in new_eps if not k.startswith("local__")}

    added = sorted(new_keys - old_keys)
    removed = sorted(old_keys - new_keys)
    changes: Dict[str, List[str]] = {}
    regressions: List[str] = []
    improvements: List[str] = []

    bad_verdicts = {"CONSENSUS_OUTLIER", "INVARIANT_FAIL", "DEGRADED_OR_STALLING"}
    for tag in sorted(old_keys & new_keys):
        o = old_eps[tag]
        n = new_eps[tag]
        notes: List[str] = []

        # Consensus verdict transitions
        ov, nv = o.get("verdict"), n.get("verdict")
        if ov and nv and ov != nv:
            notes.append(f"verdict {ov} -> {nv}")
            if ov == "CONSENSUS_CLEAN" and nv in bad_verdicts:
                regressions.append(f"{tag}: {ov} -> {nv}")
            elif ov in bad_verdicts and nv == "CONSENSUS_CLEAN":
                improvements.append(f"{tag}: {ov} -> {nv}")

        # Peer agreement shift (>= 10 percentage points and >= 1.4x relative shift)
        oa, na = o.get("median_peer_agreement"), n.get("median_peer_agreement")
        if isinstance(oa, (int, float)) and isinstance(na, (int, float)):
            if abs(na - oa) >= 0.10 and max(na, oa) >= 1.4 * max(0.01, min(na, oa)):
                direction = "dropped" if na < oa else "improved"
                notes.append(f"peer agreement {direction} {oa * 100:.1f}% -> {na * 100:.1f}%")
                if na < oa and tag not in [r.split(":")[0] for r in regressions]:
                    regressions.append(f"{tag}: peer agreement {oa * 100:.1f}% -> {na * 100:.1f}%")
                elif na > oa and tag not in [i.split(":")[0] for i in improvements]:
                    improvements.append(f"{tag}: peer agreement {oa * 100:.1f}% -> {na * 100:.1f}%")

        # Snapshot/referee regret shift (non-overlapping 95% CIs + >= 1.5x ratio)
        or_, nr_ = o.get("regret"), n.get("regret")
        if isinstance(or_, (int, float)) and isinstance(nr_, (int, float)):
            o_lo, o_hi = o.get("lo", or_), o.get("hi", or_)
            n_lo, n_hi = n.get("lo", nr_), n.get("hi", nr_)
            if (n_lo > o_hi or n_hi < o_lo) and max(nr_, or_) >= 1.5 * max(1e-6, min(nr_, or_)):
                notes.append(f"greedy regret {or_:.4f} -> {nr_:.4f}")
                if nr_ > or_:
                    regressions.append(f"{tag}: regret {or_:.4f} -> {nr_:.4f}")
                else:
                    improvements.append(f"{tag}: regret {or_:.4f} -> {nr_:.4f}")

        # Sampler top_k bound shift (snapshot format)
        if "top_k_bound" in o and "top_k_bound" in n and o["top_k_bound"] != n["top_k_bound"]:
            notes.append(f"top_k bound {o['top_k_bound']} -> {n['top_k_bound']}")

        # Error rate jump (>= 20pp)
        oe, ne = o.get("error_rate"), n.get("error_rate")
        if isinstance(oe, (int, float)) and isinstance(ne, (int, float)) and abs(ne - oe) >= 0.20:
            notes.append(f"error rate {oe * 100:.0f}% -> {ne * 100:.0f}%")

        if notes:
            changes[tag] = notes

    return {
        "model": new_d.get("model") or old_d.get("model") or "unknown",
        "old": old_label,
        "new": new_label,
        "added_endpoints": added,
        "removed_endpoints": removed,
        "regressions": regressions,
        "improvements": improvements,
        "changes": changes,
        "has_changes": bool(added or removed or changes),
    }
