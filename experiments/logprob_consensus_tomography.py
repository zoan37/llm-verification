"""Referee-free logprob consensus tomography across all live `top_logprobs=20` OpenRouter endpoints.

Addresses Open Problem #2 in `docs/soundness.md`: how accurately can a *consensus* of providers
serving the same open-weight model detect shared backends (white-label routing), quantization
tiers, temperature-scaled logprobs, and outlier/modified deployments WITHOUT a local referee?

Probes all ~51 endpoints across 4 open-weight families that support `top_logprobs=20` on 8 crisp,
high-information single-step prompts (first-token logprob distribution at `temperature=0.0`,
`max_tokens=1`, `top_logprobs=20`). Because step-0 uses the EXACT same prompt prefix across every
provider, there is zero autoregressive divergence confound — every provider's 20-token probability
vector lives on the exact same next-token simplex!

Computes:
  - Pairwise symmetric Jensen-Shannon divergence (JSD) & mean top-5 logprob L1 distance across all
    pairs of endpoints serving the same model.
  - Identical / near-identical backend clusters (`top5_l1 < 0.02` nats — strong white-label / shared
    engine+quantization signal).
  - Median-consensus outlier ranking (distance of each endpoint to the fleet median distribution,
    quantifying how cleanly consensus isolates outliers without local weights).

Usage:
    python experiments/logprob_consensus_tomography.py --budget-usd 0.15
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import statistics as st
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "google/gemma-4-26b-a4b-it",
]

# 8 diverse next-token prompts with rich non-degenerate top-20 distributions
PROMPTS = [
    "Name one European capital city. Reply with one word only.",
    "Pick a single color. Reply with one word only.",
    "Name a common kitchen utensil. Reply with one word only.",
    "Give one adjective describing a storm. Reply with one word only.",
    "Name one chemical element. Reply with one word only.",
    "Name a musical instrument. Reply with one word only.",
    "Pick a random integer from 1 to 9. Reply with one digit only.",
    "Complete with one word: The explorer opened the ancient door and saw a",
]


def _call_step0(model: str, tag: str, prompt: str) -> dict:
    # For gpt-oss-120b, max_tokens=1 hits <|channel|> before content; skip gpt-oss or use 1st content step?
    # Using max_tokens=1 for non-reasoning models gives exact token-0 distribution cleanly.
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" not in model:
        body["reasoning"] = {"enabled": False}
    else:
        body["reasoning"] = {"effort": "low"}
        body["max_tokens"] = 96

    for attempt in range(2):
        r = openrouter.call("/chat/completions", body, timeout=45)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    u = r.get("usage") or {}
    lp_c = (ch.get("logprobs") or {}).get("content") if isinstance(ch.get("logprobs"), dict) else None
    if not isinstance(lp_c, list) or not lp_c:
        return {"ok": False, "status": "NO_LP", "cost": float(u.get("cost") or 0.0)}

    # Pick first non-control step for gpt-oss, step 0 for others
    step = lp_c[0]
    if "gpt-oss" in model:
        for cand in lp_c:
            t = str(cand.get("token") or "")
            if t and not t.startswith("<|"):
                step = cand
                break
    tls = step.get("top_logprobs") or []
    dist = {}
    for item in tls:
        tok = str(item.get("token"))
        val = item.get("logprob")
        if val is not None and math.isfinite(float(val)) and tok not in dist:
            dist[tok] = round(float(val), 6)
    return {
        "ok": len(dist) >= 5,
        "chosen": str(step.get("token") or ""),
        "k": len(dist),
        "dist": dist,
        "cost": float(u.get("cost") or 0.0),
    }


def _jsd_and_l1(da: dict[str, float], db: dict[str, float], floor: float = -12.0) -> tuple[float, float]:
    """Compute Jensen-Shannon divergence (nats) and top-5 logprob L1 distance between two top-k dicts."""
    keys = set(da) | set(db)
    # Probability vectors with residual tail mass placed in an "__OTHER__" bucket
    pa = {k: math.exp(min(da[k], 0.0)) for k in da}
    pb = {k: math.exp(min(db[k], 0.0)) for k in db}
    sa, sb = sum(pa.values()), sum(pb.values())
    if sa > 1.0:
        pa = {k: v / sa for k, v in pa.items()}
        sa = 1.0
    if sb > 1.0:
        pb = {k: v / sb for k, v in pb.items()}
        sb = 1.0
    pa["__OTHER__"] = max(0.0, 1.0 - sa)
    pb["__OTHER__"] = max(0.0, 1.0 - sb)

    jsd = 0.0
    for k in set(pa) | set(pb):
        p = pa.get(k, 0.0)
        q = pb.get(k, 0.0)
        m = 0.5 * (p + q)
        if p > 1e-12 and m > 1e-12:
            jsd += 0.5 * p * math.log(p / m)
        if q > 1e-12 and m > 1e-12:
            jsd += 0.5 * q * math.log(q / m)

    # Top-5 logprob L1 distance (symmetric over top-5 of A and top-5 of B, clamped at floor)
    top5_a = [k for k, _ in sorted(da.items(), key=lambda kv: -kv[1])[:5]]
    top5_b = [k for k, _ in sorted(db.items(), key=lambda kv: -kv[1])[:5]]
    top_union = set(top5_a) | set(top5_b)
    l1 = sum(abs(max(da.get(k, floor), floor) - max(db.get(k, floor), floor)) for k in top_union) / max(1, len(top_union))
    return jsd, l1


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}
    steps = []
    cost = 0.0
    for p in PROMPTS:
        res = _call_step0(model, tag, p)
        cost += res.get("cost", 0.0)
        steps.append(res)
    with spend_lock:
        spend[0] += cost
    ok_steps = sum(1 for s in steps if s.get("ok"))
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "ok_steps": ok_steps,
        "cost": round(cost, 6),
        "steps": steps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/logprob_consensus_tomography.json")
    a = ap.parse_args()

    # Use our Wave 47 `top_logprobs_cap_audit.json` if present to target FULL_K_20 endpoints directly!
    cap_path = Path("experiments/results/top_logprobs_cap_audit.json")
    full_k20 = None
    if cap_path.exists():
        cap_data = json.loads(cap_path.read_text())
        full_k20 = {(r["model"], r["tag"]) for r in cap_data["results"] if str(r.get("status", "")).startswith("FULL_K_20")}

    jobs = []
    for m in MODELS:
        if "gpt-oss" in m:
            # Skip gpt-oss because reasoning precedes content token-0 unpredictably; focus on clean step-0 models
            continue
        for ep in openrouter.endpoints(m):
            tag = openrouter.endpoint_tag(ep)
            if "logprobs" not in (ep.get("supported_parameters") or []):
                continue
            if full_k20 is not None and (m, tag) not in full_k20:
                continue
            jobs.append((m, ep))
    print(f"Probing {len(jobs)} FULL_K_20 logprob endpoints x {len(PROMPTS)} prompts...")

    spend = [0.0]
    lock = threading.Lock()
    raw_results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            raw_results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} ok={r['ok_steps']}/{len(PROMPTS)} cost=${r['cost']:.5f}")

    # Build per-model pairwise distance matrices, shared-backend clusters, and consensus outlier scores
    analysis = {}
    for m in sorted(set(r["model"] for r in raw_results)):
        eps = sorted([r for r in raw_results if r["model"] == m and r.get("ok_steps", 0) == len(PROMPTS)], key=lambda x: x["tag"])
        n = len(eps)
        if n < 2:
            continue
        pairs = []
        near_identical = []
        dists_by_ep = {e["tag"]: [] for e in eps}
        for i in range(n):
            for j in range(i + 1, n):
                ea, eb = eps[i], eps[j]
                jsds, l1s = [], []
                for k_idx in range(len(PROMPTS)):
                    jsd, l1 = _jsd_and_l1(ea["steps"][k_idx]["dist"], eb["steps"][k_idx]["dist"])
                    jsds.append(jsd)
                    l1s.append(l1)
                mean_jsd = round(sum(jsds) / len(jsds), 6)
                mean_l1 = round(sum(l1s) / len(l1s), 5)
                dists_by_ep[ea["tag"]].append(mean_l1)
                dists_by_ep[eb["tag"]].append(mean_l1)
                pair_rec = {"a": ea["tag"], "b": eb["tag"], "mean_jsd": mean_jsd, "mean_top5_l1": mean_l1}
                pairs.append(pair_rec)
                if mean_l1 < 0.02:
                    near_identical.append(pair_rec)

        consensus_rank = []
        for e in eps:
            med_l1 = round(st.median(dists_by_ep[e["tag"]]), 5)
            min_l1 = round(min(dists_by_ep[e["tag"]]), 5)
            consensus_rank.append({
                "tag": e["tag"],
                "quant": e["quant"],
                "median_top5_l1_to_peers": med_l1,
                "nearest_peer_l1": min_l1,
            })
        consensus_rank.sort(key=lambda x: -x["median_top5_l1_to_peers"])
        fleet_med = st.median([x["median_top5_l1_to_peers"] for x in consensus_rank])
        for x in consensus_rank:
            x["ratio_vs_fleet_median"] = round(x["median_top5_l1_to_peers"] / max(fleet_med, 1e-6), 2)

        analysis[m] = {
            "n_endpoints": n,
            "fleet_median_top5_l1": round(fleet_med, 5),
            "near_identical_pairs_l1_lt_002": sorted(near_identical, key=lambda x: x["mean_top5_l1"]),
            "consensus_outlier_ranking": consensus_rank,
            "all_pairs": pairs,
        }

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep raw dists compact (omit duplicate full step dicts if huge? 42 eps * 8 prompts * 20 tokens = ~150KB, super clean!)
    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "prompts": PROMPTS,
        "total_probed": len(raw_results),
        "total_spend_usd": round(spend[0], 6),
        "analysis": analysis,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nDone! Probed {len(raw_results)} endpoints, total spend=${spend[0]:.4f} -> {out_path.resolve()}")
    for m, info in analysis.items():
        print(f"\n=== {m} (n={info['n_endpoints']}, fleet_med_l1={info['fleet_median_top5_l1']}) ===")
        print(f"  Near-identical pairs (L1 < 0.02): {len(info['near_identical_pairs_l1_lt_002'])}")
        for p in info["near_identical_pairs_l1_lt_002"][:10]:
            print(f"    CLUSTER: {p['a']:24s} <-> {p['b']:24s}  L1={p['mean_top5_l1']:.5f}  JSD={p['mean_jsd']:.6f}")
        print("  Top 5 Consensus Outliers:")
        for x in info["consensus_outlier_ranking"][:5]:
            print(f"    OUTLIER: {x['tag']:24s} ({str(x['quant']):6s})  med_L1={x['median_top5_l1_to_peers']:.5f} ({x['ratio_vs_fleet_median']}x fleet) nearest={x['nearest_peer_l1']:.5f}")


if __name__ == "__main__":
    main()
