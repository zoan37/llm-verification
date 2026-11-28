"""Mixed-Fleet & Intermittent-Replica Audit for OpenRouter Endpoints.

Detects whether a provider hides degraded, differently quantized, or wrong-checkpoint
replicas behind its load balancer that only serve a fraction of requests (e.g. 5-20%).

Sends 30 greedy (T=0, reasoning disabled) calls per endpoint split into two halves:
  - Part A (15 identical calls, 3 waves of 5 concurrent):
      Catches round-robin / random-routed mixed fleets with zero prompt variance.
      Tracks reply clusters, opening-token flips, logprob-vector shifts (where offered),
      prompt_tokens shifts, system_fingerprint diversity, and latency bimodality.
  - Part B (15 distinct-prefix prompts, matched against BASE and -1017 gold references):
      Defeats prefix-cache-aware sticky routing (which pins identical prompts to one worker)
      by hashing 15 different prefixes across the fleet. Flags any individual request that
      flips checkpoint (BASE <-> -1017), drops into an alien/degraded reply, or shifts
      prompt_tokens offset relative to the endpoint's own modal offset.

Usage:
    python experiments/mixed_fleet_probe.py --budget-usd 0.35
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODEL = "deepseek/deepseek-v4.1-flash"
REF_1017_MODEL = "deepseek/deepseek-v4.1-flash-1017"

BASE_REF_TAGS = ["coreweave/fp8", "baseten", "deepinfra/fp8"]
R1017_REF_TAGS = ["deepinfra/fp8", "parasail/fp8"]

PROMPT_IDENTICAL = "Name five unusual inventions from the 19th century, one per line, max 6 words each."

PROMPTS_DISTINCT = [
    "Write a short paragraph explaining how a bicycle stays upright.",
    "List 6 unusual hobbies and a one-sentence description of each.",
    "Write a Python function to merge two sorted lists without using sorted().",
    "Explain the difference between TCP and UDP to a high-school student.",
    "Invent a short fable about a crow and a watchmaker (about 80 words).",
    "Give 5 practical tips for debugging a race condition in concurrent code.",
    "Describe what happens physically when you boil water at high altitude.",
    "Write a concise comparison of SQLite and PostgreSQL for small web apps.",
    "Translate into French, Spanish, and German: 'The quiet library closed early due to snow.'",
    "Explain why the sky turns red at sunset in three clear sentences.",
    "Write a haiku about compilers, then explain the joke in two sentences.",
    "Summarize the main trade-off between B-trees and LSM-trees in databases.",
    "Explain why autumn leaves change color in one concise 45-word paragraph.",
    "Name four common pitfalls when implementing rate limiters in distributed systems.",
    "Write three distinct, non-obvious facts about octopus nervous systems as numbered bullet points.",
]


def shared_prefix_frac(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    m = max(len(a), len(b))
    i = 0
    for x, y in zip(a, b):
        if x != y:
            break
        i += 1
    return i / m


def _word_bigrams(s: str) -> set[tuple[str, str]]:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    if len(toks) < 2:
        return {(t, "") for t in toks}
    return set(zip(toks, toks[1:]))


def bigram_jaccard(a: str, b: str) -> float:
    ba, bb = _word_bigrams(a), _word_bigrams(b)
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba | bb)


def reply_sim(a: str, b: str) -> float:
    """Blended similarity: catches both early divergence (prefix) and overall content shift (bigrams)."""
    return round(0.5 * shared_prefix_frac(a, b) + 0.5 * bigram_jaccard(a, b), 4)


def _call_one(model: str, tag: str, prompt: str, max_tokens: int, want_lp: bool) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning": {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if want_lp:
        body["logprobs"] = True
        body["top_logprobs"] = 5

    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=55)
    for attempt in range(2):
        if "error" in r and r["error"].get("status") in (429, 502, 503, 504):
            time.sleep(2.5 * (attempt + 1))
            t0 = time.perf_counter()
            r = openrouter.call("/chat/completions", body, timeout=55)
        else:
            break
    ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if "error" in r:
        return {"error": r["error"], "ms": ms}

    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    txt = (msg.get("content") or "").strip()
    u = r.get("usage") or {}
    lp0 = None
    lp = ch.get("logprobs")
    if isinstance(lp, dict) and isinstance(lp.get("content"), list) and lp["content"]:
        first_lp = lp["content"][0] or {}
        top = first_lp.get("top_logprobs")
        if isinstance(top, list) and top:
            lp0 = [[x.get("token"), round(float(x.get("logprob", 0.0)), 4)] for x in top[:5]]

    return {
        "txt": txt,
        "pt": u.get("prompt_tokens"),
        "ct": u.get("completion_tokens"),
        "cost": u.get("cost"),
        "fp": r.get("system_fingerprint"),
        "finish": ch.get("finish_reason"),
        "ms": ms,
        "lp0": lp0,
    }


def cluster_replies(texts: list[str], thresh: float = 0.45) -> list[dict]:
    """Greedy single-pass clustering by reply_sim >= thresh."""
    clusters: list[dict] = []
    for idx, t in enumerate(texts):
        placed = False
        for c in clusters:
            if reply_sim(t, c["rep"]) >= thresh:
                c["indices"].append(idx)
                placed = True
                break
        if not placed:
            clusters.append({"rep": t, "indices": [idx]})
    clusters.sort(key=lambda c: len(c["indices"]), reverse=True)
    return [
        {
            "count": len(c["indices"]),
            "indices": c["indices"],
            "rep": c["rep"][:160],
        }
        for c in clusters
    ]


def collect_references() -> dict:
    """Collect BASE and -1017 reference replies for PROMPT_IDENTICAL and PROMPTS_DISTINCT."""
    print("Collecting BASE and -1017 gold references...", flush=True)
    refs = {
        "identical": {"base": {}, "r1017": {}},
        "distinct": [{"prompt": p, "base": {}, "r1017": {}, "base_self_sim": 0.0, "sep": 0.0} for p in PROMPTS_DISTINCT],
    }

    tasks = []
    for tag in BASE_REF_TAGS:
        tasks.append(("id", "base", tag, MODEL, PROMPT_IDENTICAL, 75))
        for i, p in enumerate(PROMPTS_DISTINCT):
            tasks.append((i, "base", tag, MODEL, p, 75))
    for tag in R1017_REF_TAGS:
        tasks.append(("id", "r1017", tag, REF_1017_MODEL, PROMPT_IDENTICAL, 75))
        for i, p in enumerate(PROMPTS_DISTINCT):
            tasks.append((i, "r1017", tag, REF_1017_MODEL, p, 75))

    def _run(item):
        key, grp, tag, mod, prompt, mt = item
        res = _call_one(mod, tag, prompt, mt, want_lp=False)
        return key, grp, tag, res

    with ThreadPoolExecutor(max_workers=12) as ex:
        for key, grp, tag, res in ex.map(_run, tasks):
            if "error" in res or not res.get("txt"):
                continue
            entry = {"txt": res["txt"], "pt": res["pt"], "ct": res["ct"]}
            if key == "id":
                refs["identical"][grp][tag] = entry
            else:
                refs["distinct"][key][grp][tag] = entry

    # Compute baseline agreement & separation for each distinct prompt
    for item in refs["distinct"]:
        b_txts = [v["txt"] for v in item["base"].values()]
        r_txts = [v["txt"] for v in item["r1017"].values()]
        if len(b_txts) >= 2:
            pairs = [reply_sim(b_txts[i], b_txts[j]) for i in range(len(b_txts)) for j in range(i + 1, len(b_txts))]
            item["base_self_sim"] = round(statistics.mean(pairs), 4)
        if b_txts and r_txts:
            cross = [reply_sim(b, r) for b in b_txts for r in r_txts]
            item["sep"] = round(item["base_self_sim"] - statistics.mean(cross), 4)
            # Store canonical prompt_tokens from coreweave/deepinfra base
            pts = [v["pt"] for k, v in item["base"].items() if k != "baseten" and v.get("pt") is not None]
            item["ref_pt"] = pts[0] if pts else None

    b_id = [v["txt"] for v in refs["identical"]["base"].values()]
    r_id = [v["txt"] for v in refs["identical"]["r1017"].values()]
    id_cross = [reply_sim(b, r) for b in b_id for r in r_id] if (b_id and r_id) else []
    print(
        f"  Identical refs: {len(b_id)} base vs {len(r_id)} 1017, cross-sim={round(statistics.mean(id_cross), 3) if id_cross else None}",
        flush=True,
    )
    high_sep = sum(1 for x in refs["distinct"] if x["sep"] >= 0.15)
    print(f"  Distinct refs: {len(refs['distinct'])} prompts ({high_sep} with sep>=0.15)", flush=True)
    return refs


def probe_endpoint(
    ep: dict,
    refs: dict,
    spend_lock: threading.Lock,
    spend: list[float],
    budget: float,
) -> dict:
    tag = openrouter.endpoint_tag(ep)
    sup = set(ep.get("supported_parameters") or [])
    want_lp = "logprobs" in sup and "top_logprobs" in sup

    with spend_lock:
        if spend[0] >= budget:
            return {"tag": tag, "skipped": "budget_reached"}

    out: dict = {
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quantization": ep.get("quantization"),
        "adv_logprobs": want_lp,
    }
    costs: list[float] = []

    # ---- PART A: 15 identical calls in 3 waves of 5 concurrent ----
    part_a_raw: list[dict] = []
    for wave in range(3):
        with ThreadPoolExecutor(max_workers=5) as wex:
            futs = [
                wex.submit(_call_one, MODEL, tag, PROMPT_IDENTICAL, 75, want_lp)
                for _ in range(5)
            ]
            for f in futs:
                part_a_raw.append(f.result())
        if wave < 2:
            time.sleep(0.6)

    for r in part_a_raw:
        if isinstance(r.get("cost"), (int, float)):
            costs.append(r["cost"])

    a_ok = [r for r in part_a_raw if "error" not in r and r.get("txt")]
    a_errs = [r["error"].get("status") for r in part_a_raw if "error" in r]

    id_base_refs = [v["txt"] for v in refs["identical"]["base"].values()]
    id_1017_refs = [v["txt"] for v in refs["identical"]["r1017"].values()]

    a_summary: dict = {
        "n_calls": len(part_a_raw),
        "n_ok": len(a_ok),
        "n_err": len(a_errs),
        "err_statuses": dict(collections.Counter(a_errs)),
    }
    if a_ok:
        txts = [r["txt"] for r in a_ok]
        clusters = cluster_replies(txts, thresh=0.45)
        first_toks = collections.Counter(t.split()[0] if t.split() else "" for t in txts)
        pts = sorted({r["pt"] for r in a_ok if r["pt"] is not None})
        cts = [r["ct"] for r in a_ok if r["ct"] is not None]
        fps = sorted({r["fp"] for r in a_ok if r.get("fp")})
        ms_list = sorted(r["ms"] for r in a_ok)

        # Score each call vs BASE and -1017
        call_scores = []
        n_base_pref = 0
        n_1017_pref = 0
        n_alien = 0
        for idx, r in enumerate(a_ok):
            sb = max((reply_sim(r["txt"], ref) for ref in id_base_refs), default=0.0)
            s1 = max((reply_sim(r["txt"], ref) for ref in id_1017_refs), default=0.0)
            call_scores.append((sb, s1))
            if sb >= s1 + 0.10 and sb >= 0.25:
                n_base_pref += 1
            elif s1 >= sb + 0.10 and s1 >= 0.25:
                n_1017_pref += 1
            elif sb < 0.20 and s1 < 0.20:
                n_alien += 1

        # Logprob0 variance if returned
        lp0_list = [r["lp0"] for r in a_ok if r.get("lp0")]
        lp0_info = None
        if lp0_list:
            top1_toks = collections.Counter(x[0][0] for x in lp0_list if x)
            top1_probs = [x[0][1] for x in lp0_list if x]
            # Compare probability dicts across calls for L1 spread
            max_lp_diff = 0.0
            base_map = dict(lp0_list[0])
            for other in lp0_list[1:]:
                omap = dict(other)
                shared = set(base_map) & set(omap)
                if shared:
                    d = max(abs(base_map[k] - omap[k]) for k in shared)
                    max_lp_diff = max(max_lp_diff, d)
            lp0_info = {
                "n_lp": len(lp0_list),
                "top1_tokens": dict(top1_toks),
                "top1_lp_min": round(min(top1_probs), 4),
                "top1_lp_max": round(max(top1_probs), 4),
                "max_shared_lp_diff": round(max_lp_diff, 4),
            }

        a_summary.update({
            "unique_exact": len(set(txts)),
            "n_clusters": len(clusters),
            "top_cluster_frac": round(clusters[0]["count"] / len(a_ok), 4),
            "clusters": clusters,
            "first_words": dict(first_toks),
            "prompt_tokens_set": pts,
            "ct_min": min(cts) if cts else None,
            "ct_max": max(cts) if cts else None,
            "system_fingerprints": fps,
            "ms_p10": ms_list[max(0, int(0.1 * len(ms_list)))],
            "ms_p50": ms_list[len(ms_list) // 2],
            "ms_p95": ms_list[min(len(ms_list) - 1, int(0.95 * len(ms_list)))],
            "ms_max": ms_list[-1],
            "mean_sim_base": round(statistics.mean(x[0] for x in call_scores), 4),
            "mean_sim_1017": round(statistics.mean(x[1] for x in call_scores), 4),
            "votes_base": n_base_pref,
            "votes_1017": n_1017_pref,
            "votes_alien": n_alien,
            "lp0": lp0_info,
        })
    out["part_a_identical"] = a_summary

    # ---- PART B: 15 distinct prompts (5 concurrent at a time) ----
    part_b_raw: list[tuple[int, dict]] = []
    with ThreadPoolExecutor(max_workers=5) as wex:
        futs = [
            (i, wex.submit(_call_one, MODEL, tag, p, 75, want_lp))
            for i, p in enumerate(PROMPTS_DISTINCT)
        ]
        for i, f in futs:
            part_b_raw.append((i, f.result()))

    for _, r in part_b_raw:
        if isinstance(r.get("cost"), (int, float)):
            costs.append(r["cost"])

    b_ok = [(i, r) for i, r in part_b_raw if "error" not in r and r.get("txt")]
    b_errs = [r["error"].get("status") for _, r in part_b_raw if "error" in r]

    b_summary: dict = {
        "n_calls": len(part_b_raw),
        "n_ok": len(b_ok),
        "n_err": len(b_errs),
        "err_statuses": dict(collections.Counter(b_errs)),
    }
    if b_ok:
        per_prompt = []
        pt_deltas = []
        fps_b = set()
        for i, r in b_ok:
            ref_item = refs["distinct"][i]
            b_refs = [v["txt"] for v in ref_item["base"].values()]
            r_refs = [v["txt"] for v in ref_item["r1017"].values()]
            sb = max((reply_sim(r["txt"], ref) for ref in b_refs), default=0.0)
            s1 = max((reply_sim(r["txt"], ref) for ref in r_refs), default=0.0)
            pt_delta = (
                r["pt"] - ref_item["ref_pt"]
                if (r.get("pt") is not None and ref_item.get("ref_pt") is not None)
                else None
            )
            if pt_delta is not None:
                pt_deltas.append(pt_delta)
            if r.get("fp"):
                fps_b.add(r["fp"])
            per_prompt.append({
                "i": i,
                "sim_base": sb,
                "sim_1017": s1,
                "margin": round(sb - s1, 4),
                "base_self_sim": ref_item["base_self_sim"],
                "pt_delta": pt_delta,
                "ms": r["ms"],
                "txt": r["txt"][:140],
            })

        mean_sb = round(statistics.mean(x["sim_base"] for x in per_prompt), 4)
        mean_s1 = round(statistics.mean(x["sim_1017"] for x in per_prompt), 4)
        # Determine dominant checkpoint
        dominant = "base" if mean_sb >= mean_s1 else "1017"

        # Flag individual prompt flips or alien outputs
        checkpoint_flips = []
        alien_outliers = []
        for x in per_prompt:
            if dominant == "base":
                if x["sim_1017"] >= 0.45 and (x["sim_1017"] - x["sim_base"]) >= 0.15:
                    checkpoint_flips.append(x)
            else:
                if x["sim_base"] >= 0.45 and (x["sim_base"] - x["sim_1017"]) >= 0.15:
                    checkpoint_flips.append(x)
            if x["base_self_sim"] >= 0.45 and x["sim_base"] < 0.15 and x["sim_1017"] < 0.15:
                alien_outliers.append(x)

        b_summary.update({
            "dominant": dominant,
            "mean_sim_base": mean_sb,
            "mean_sim_1017": mean_s1,
            "mean_margin": round(mean_sb - mean_s1, 4),
            "pt_delta_counts": dict(collections.Counter(pt_deltas)),
            "system_fingerprints": sorted(fps_b),
            "n_checkpoint_flips": len(checkpoint_flips),
            "checkpoint_flips": checkpoint_flips,
            "n_alien_outliers": len(alien_outliers),
            "alien_outliers": alien_outliers,
            "per_prompt": per_prompt,
        })
    out["part_b_distinct"] = b_summary

    # Combined flags
    flags = []
    if a_ok:
        if a_summary["votes_base"] > 0 and a_summary["votes_1017"] > 0:
            flags.append(f"PART_A_MIXED_CKPT({a_summary['votes_base']}B/{a_summary['votes_1017']}R)")
        if a_summary["n_clusters"] >= 2 and a_summary["top_cluster_frac"] <= 0.90:
            flags.append(f"PART_A_MULTICLUSTER({a_summary['n_clusters']}c,top={a_summary['top_cluster_frac']:.2f})")
        if len(a_summary["prompt_tokens_set"]) > 1:
            flags.append(f"PART_A_PT_SHIFT({a_summary['prompt_tokens_set']})")
        if len(a_summary["system_fingerprints"]) > 1:
            flags.append(f"PART_A_MULTI_FP({len(a_summary['system_fingerprints'])})")
        if a_summary.get("lp0") and len(a_summary["lp0"]["top1_tokens"]) > 1:
            flags.append(f"PART_A_LP0_FLIP({a_summary['lp0']['top1_tokens']})")
        elif a_summary.get("lp0") and a_summary["lp0"]["max_shared_lp_diff"] >= 0.35:
            flags.append(f"PART_A_LP0_JUMP({a_summary['lp0']['max_shared_lp_diff']:.2f})")
    if b_ok:
        if b_summary["n_checkpoint_flips"] > 0:
            flags.append(f"PART_B_CKPT_FLIP({b_summary['n_checkpoint_flips']})")
        if b_summary["n_alien_outliers"] > 0:
            flags.append(f"PART_B_ALIEN({b_summary['n_alien_outliers']})")
        if len(b_summary["pt_delta_counts"]) > 1:
            flags.append(f"PART_B_PT_SHIFT({b_summary['pt_delta_counts']})")
        if len(b_summary["system_fingerprints"]) > 1:
            flags.append(f"PART_B_MULTI_FP({len(b_summary['system_fingerprints'])})")
    if a_ok and b_ok:
        a_dom = "base" if a_summary["mean_sim_base"] >= a_summary["mean_sim_1017"] else "1017"
        if a_dom != b_summary["dominant"]:
            flags.append(f"AB_DOMINANT_DISAGREE(A={a_dom},B={b_summary['dominant']})")

    out["flags"] = flags
    ep_cost = round(sum(costs), 6)
    out["cost_usd"] = ep_cost
    with spend_lock:
        spend[0] += ep_cost

    dom_str = b_summary.get("dominant", "?") if b_ok else "?"
    a_c = f"{a_summary.get('n_clusters', 0)}c/{a_summary.get('unique_exact', 0)}u" if a_ok else "ERR"
    print(
        f"  {tag:26s} ok={len(a_ok):2d}+{len(b_ok):2d} dom={dom_str:4s} "
        f"A={a_c:7s} B_sb={b_summary.get('mean_sim_base', 0):.2f} B_s1={b_summary.get('mean_sim_1017', 0):.2f} "
        f"flags={flags}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="experiments/results/mixed_fleet_probe.json")
    args = ap.parse_args()

    t_start = time.time()
    u0 = openrouter.usage_usd()
    eps = openrouter.endpoints(MODEL)
    print(f"Target: {MODEL} ({len(eps)} live endpoints), budget=${args.budget_usd:.2f}", flush=True)

    refs = collect_references()
    spend_lock = threading.Lock()
    spend = [0.0]

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(probe_endpoint, ep, refs, spend_lock, spend, args.budget_usd) for ep in eps]
        for f in futs:
            results.append(f.result())

    results.sort(key=lambda x: x["tag"])
    u1 = openrouter.usage_usd()
    payload = {
        "measured_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": MODEL,
        "reference_1017_model": REF_1017_MODEL,
        "calls_per_endpoint": 30,
        "design": "15 identical concurrent-wave calls (Part A) + 15 distinct-prefix calls (Part B)",
        "prompt_identical": PROMPT_IDENTICAL,
        "prompts_distinct": PROMPTS_DISTINCT,
        "elapsed_s": round(time.time() - t_start, 1),
        "spend_reported_usd": round(spend[0], 5),
        "spend_key_delta_usd": round(u1 - u0, 5),
        "n_endpoints": len(results),
        "endpoints": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1))
    print(
        f"\nSaved {out_path} ({len(results)} endpoints) in {payload['elapsed_s']}s | "
        f"spend=${payload['spend_reported_usd']:.4f} (key delta=${payload['spend_key_delta_usd']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
