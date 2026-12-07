"""Referee-free peer comparison: how long do endpoints' greedy replies to the same prompt stay identical?

Two honest deployments of the same weights at temperature 0 produce the same text until the first near-tie that
their arithmetic resolves differently, often dozens of tokens in. A different model (or a much harsher
quantization) usually diverges within the first few words. So the shared-prefix length between endpoints is a
model-identity signal that needs no reference weights at all, which makes it usable for models too large to run a
referee for (and as a cross-check where a referee exists).

It is weaker than a referee audit: it assumes the majority of endpoints serve the real model (fake peers can
become the majority), it says nothing when an endpoint samples at temperature 0, and it is blind to differences
that only show up after the first divergence. Scores are reported as each endpoint's median shared prefix with
the others, next to the same number for known references.
"""

from __future__ import annotations

import math
from itertools import combinations
from statistics import median
from typing import Dict, List, Optional


def finite_lp(v) -> Optional[float]:
    """A provider-reported logprob as a float, or None when it is missing, not a number, NaN or infinite."""
    return float(v) if type(v) in (int, float) and math.isfinite(v) else None


def valid_top(top) -> List[dict]:
    """The entries of a provider's top_logprobs list that carry a usable logprob. APIs return None and NaN (found
    in review, round 12); finite sentinels such as -9999 are kept, and callers work relative to the largest."""
    return [c for c in (top if isinstance(top, list) else []) if isinstance(c, dict) and finite_lp(c.get("logprob")) is not None]


def shared_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def prefix_agreement(replies: Dict[str, Dict[int, str]], min_len: int = 200) -> Dict[str, dict]:
    """replies: endpoint -> prompt index -> greedy reply text. For each pair of endpoints and each prompt both
    answered with at least `min_len` characters, the shared prefix as a share of `min_len` (capped at 1). Returns,
    per endpoint, the median over its peers of the mean share across prompts, and the full pair matrix."""
    names = sorted(replies)
    pair: Dict[tuple, Optional[float]] = {}
    for a, b in combinations(names, 2):
        shares = []
        for i in set(replies[a]) & set(replies[b]):
            x, y = replies[a][i] or "", replies[b][i] or ""
            if len(x) >= min_len and len(y) >= min_len:
                shares.append(min(1.0, shared_prefix_chars(x, y) / min_len))
        pair[(a, b)] = pair[(b, a)] = sum(shares) / len(shares) if len(shares) >= 5 else None
    out = {}
    for a in names:
        vals = [pair[(a, b)] for b in names if b != a and pair.get((a, b)) is not None]
        out[a] = {"median_peer_agreement": median(vals) if vals else None, "peers": len(vals),
                  "pairs": {b: pair[(a, b)] for b in names if b != a}}
    return out


def greedy_texts(raw: List[dict], *, include_reasoning: bool = True) -> Dict[int, str]:
    """First greedy reply per prompt: reasoning + answer (or answer-only when reasoning presence varies across peers)."""
    out: Dict[int, str] = {}
    for r in raw:
        if r.get("mode") == "greedy" and r.get("content") and r["prompt_idx"] not in out:
            if include_reasoning and r.get("reasoning"):
                out[r["prompt_idx"]] = (str(r["reasoning"]) + "\n\n" + str(r["content"])).lstrip()
            else:
                out[r["prompt_idx"]] = str(r["content"]).lstrip()
    return out


def self_consistency(raw: List[dict], seed: str = "self") -> Optional[dict]:
    """Referee-free check that an endpoint's reported logprobs describe the distribution its temperature-1 samples
    were drawn from. For each sampled token x with reported top-k distribution q (renormalised over the top-k),
    u = q(tokens more likely than x) + V * q(x) is uniform on [0, 1] if x ~ q. Logprobs computed by a different
    model than the one sampling (or fabricated, or post-processed) break this. Truncation to the top-k makes it
    approximate: tokens outside the top-k count as 'less likely' and get u near 1.
    Returns KS statistic/p-value and the mean of u, or None without sampled logprobs."""
    import hashlib
    import math

    from .stats import kolmogorov_sf
    us = []
    for rec_i, r in enumerate(raw):
        if r.get("mode") != "sample" or not r.get("logprobs"):
            continue
        for j, x in enumerate(r["logprobs"]):
            top = valid_top(x.get("top_logprobs"))
            lp = finite_lp(x.get("logprob"))
            if len(top) < 5 or lp is None:
                continue
            # Use unnormalized probabilities (exp(lp)) so honest draws outside top-K map uniformly
            # onto [zk, 1.0] instead of collapsing into a Dirac spike at u ~= 1.0, and break ties
            # deterministically by (-p, token) so tied probabilities don't overlap.
            ps = {c["token"]: math.exp(min(0.0, float(c["logprob"]))) for c in top}
            zk = min(1.0, sum(ps.values()))
            px = math.exp(min(0.0, float(lp)))
            tok = x["token"]
            h = hashlib.sha256(f"{seed}:{rec_i}:{r.get('prompt_idx')}:{j}".encode()).digest()
            v = (int.from_bytes(h[:8], "big") + 0.5) / 2 ** 64
            if tok in ps:
                p_tok = ps[tok]
                above = sum(p for t, p in ps.items() if (p > p_tok) or (p == p_tok and t < tok))
                scale = max(1.0, sum(ps.values()))
                u = min(1.0, (above + v * p_tok) / scale)
            else:
                tail_mass = max(0.0, 1.0 - zk)
                u = min(1.0, zk + v * tail_mass) if tail_mass > 1e-12 else 1.0
            us.append(u)
    if len(us) < 50:
        return None
    us.sort()
    n = len(us)
    d = max(max((i + 1) / n - u, u - i / n) for i, u in enumerate(us))
    return {"ks": d, "p": kolmogorov_sf(d, n), "mean": sum(us) / n, "n_tokens": n}


def logprob_alignment(raw: List[dict], tol: float = 0.05) -> Optional[dict]:
    """Share of positions whose top_logprobs list contradicts the chosen token's own logprob: the token is listed
    with a different logprob, or it is missing although its logprob is higher than the list's lowest entry. Honest
    engines give 0. A list copied from another position (seen with speculative decoding) fails often."""
    bad = n = 0
    for r in raw:
        for x in r.get("logprobs") or []:
            top = valid_top(x.get("top_logprobs"))
            lp = finite_lp(x.get("logprob"))
            if not top or lp is None:
                continue
            n += 1
            listed = {c["token"]: c["logprob"] for c in top}
            if x.get("token") in listed:
                bad += abs(listed[x["token"]] - lp) > tol
            else:
                bad += lp > min(listed.values()) + tol
    return {"bad_share": bad / n, "n_tokens": n} if n else None
