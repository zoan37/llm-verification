#!/usr/bin/env python3
"""Suite 108 Exp BW (Part 2 — 2x B200 510 GB Referee Scorer): Score all 288 live OpenRouter
`temperature = 1.0, top_p = 1.0` replies across 12 providers + 2 local B200 honest `T = 1.0`
controls on the EXACT SAME 24 high-entropy prompts!

Computes calibrated `T_eff` MLE, exact conditional-variance midpoint PIT (`condZ`), exact
randomized PIT (`randZ`), prompt-clustered randomized PIT (`clusZ`), `in_top10_frac`,
`tail_gt_085` (nucleus/top_p truncation detector!), and `mean_regret` (logging out-of-top-20 token counts).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _top20(lp_dict: Any) -> List[Tuple[int, float]]:
    if not lp_dict:
        return []
    return sorted(((int(k), float(v.logprob)) for k, v in lp_dict.items()), key=lambda kv: kv[1], reverse=True)[:20]


def _fit_teff_mle(steps: List[Tuple[List[float], float]]) -> float:
    if not steps:
        return 1.0

    def _nll(temp: float) -> float:
        inv_t = 1.0 / temp
        tot = 0.0
        for lps, clp in steps:
            m = lps[0] * inv_t
            s = sum(math.exp(lp * inv_t - m) for lp in lps)
            tot += -(clp * inv_t - (m + math.log(max(s, 1e-30))))
        return tot

    lo, hi = 0.25, 2.50
    best_t, best_v = 1.0, _nll(1.0)
    for i in range(46):
        t = lo + (hi - lo) * i / 45.0
        v = _nll(t)
        if v < best_v:
            best_v, best_t = v, t
    a, b = max(lo, best_t - 0.08), min(hi, best_t + 0.08)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(32):
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        if _nll(c) < _nll(d):
            b = d
        else:
            a = c
    return 0.5 * (a + b)


def _score_batch(
    llm: Any,
    items: List[Tuple[str, int, List[int], List[int]]],
    sp_score: Any,
) -> Tuple[Dict[str, Dict[str, Any]], int]:
    """`items`: list of `(tag, prompt_idx, prompt_ids, comp_ids)`."""
    sc_in = [{"prompt_token_ids": pid + cid} for _, _, pid, cid in items]
    sc_outs = llm.generate(sc_in, sp_score, use_tqdm=False)

    grouped: Dict[str, List[Tuple[int, List[int], Any, int]]] = defaultdict(list)
    for (tag, pidx, pid, cid), out in zip(items, sc_outs):
        grouped[tag].append((pidx, cid, out.prompt_logprobs, len(pid)))

    results: Dict[str, Dict[str, Any]] = {}
    n_missing_total = 0
    for t_idx, (tag, entries) in enumerate(grouped.items()):
        rng = random.Random(108900 + t_idx)
        regs: List[float] = []
        teff_steps: List[Tuple[List[float], float]] = []
        mid_vals: List[float] = []
        mid_vars: List[float] = []
        rand_vals: List[float] = []
        by_prompt_rand: Dict[int, List[float]] = defaultdict(list)
        ag1 = in_t10 = in_t20 = tail85 = tail95 = n_tok = 0

        for pidx, cids, plps, plen in entries:
            for i, tid in enumerate(cids):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    n_missing_total += 1
                    continue
                rtop = _top20(plps[pos])
                if not rtop:
                    continue
                rmap = {tk: lp for tk, lp in rtop}
                best_tid, best_lp = rtop[0]
                if tid in rmap:
                    clp = rmap[tid]
                    in_t20 += 1
                else:
                    n_missing_total += 1
                    clp = rtop[-1][1] - 0.5
                reg = max(0.0, best_lp - clp)
                regs.append(reg)
                if tid == best_tid:
                    ag1 += 1
                if tid in [tk for tk, _ in rtop[:10]]:
                    in_t10 += 1
                n_tok += 1

                # Tail & exact PIT stats on top-20 head
                if tid in rmap:
                    lps = [lp for _, lp in rtop]
                    teff_steps.append((lps, clp))
                    m_lp = lps[0]
                    ps = [math.exp(max(-30.0, lp - m_lp)) for lp in lps]
                    psum = sum(ps)
                    if psum > 1e-12:
                        qs = [p / psum for p in ps]
                        cdf_lo = 0.0
                        q_c = qs[-1]
                        for (tk, _), q in zip(rtop, qs):
                            if tk == tid:
                                q_c = q
                                break
                            cdf_lo += q
                        if cdf_lo >= 0.85:
                            tail85 += 1
                        if cdf_lo >= 0.95:
                            tail95 += 1
                        mid_vals.append(cdf_lo + 0.5 * q_c)
                        mid_vars.append(max(0.0, (1.0 - sum(q * q * q for q in qs)) / 12.0))
                        u = cdf_lo + rng.random() * q_c
                        rand_vals.append(u)
                        by_prompt_rand[pidx].append(u)

        n_p = len(mid_vals)
        mid_mean = statistics.mean(mid_vals) if n_p else 0.5
        mid_se = math.sqrt(sum(mid_vars)) / max(n_p, 1)
        mid_z = (mid_mean - 0.5) / max(mid_se, 1e-12)
        rand_mean = statistics.mean(rand_vals) if n_p else 0.5
        rand_z = (rand_mean - 0.5) / math.sqrt(1.0 / (12.0 * max(n_p, 1)))
        p_means = [statistics.mean(vs) for vs in by_prompt_rand.values() if vs]
        if len(p_means) > 1:
            pm_se = statistics.stdev(p_means) / math.sqrt(len(p_means))
            clus_z = (statistics.mean(p_means) - 0.5) / max(pm_se, 1e-12)
        else:
            clus_z = rand_z

        results[tag] = {
            "n_replies": len(entries),
            "n_tokens": n_tok,
            "mean_regret": round(statistics.mean(regs), 5) if regs else 0.0,
            "agree_at_1": round(ag1 / max(n_tok, 1), 4),
            "in_top10_frac": round(in_t10 / max(n_tok, 1), 4),
            "in_top20_frac": round(in_t20 / max(n_tok, 1), 4),
            "tail_gt_085_frac": round(tail85 / max(n_p, 1), 4),
            "tail_gt_095_frac": round(tail95 / max(n_p, 1), 4),
            "t_eff_mle": round(_fit_teff_mle(teff_steps), 4),
            "pit_mid_mean": round(mid_mean, 4),
            "pit_mid_cond_z": round(mid_z, 2),
            "pit_rand_mean": round(rand_mean, 4),
            "pit_rand_z": round(rand_z, 2),
            "pit_prompt_cluster_z": round(clus_z, 2),
        }
    return results, n_missing_total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--gpu-label", default="2x NVIDIA B200 (SM100)")
    ap.add_argument("--raw-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    raw = json.loads(Path(args.raw_json).read_text())
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    prompts = raw["prompts"]
    pid_to_idx = {p["id"]: idx for idx, p in enumerate(prompts)}
    prompt_ids_map: Dict[str, List[int]] = {}
    for p in prompts:
        s = tok.apply_chat_template([{"role": "user", "content": p["content"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        prompt_ids_map[p["id"]] = tok.encode(s, add_special_tokens=False)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BW Score] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    # Generate 2 local B200 honest T=1.0 controls on the EXACT SAME 24 prompts!
    prompts_in = [{"prompt_token_ids": prompt_ids_map[p["id"]]} for p in prompts]
    items: List[Tuple[str, int, List[int], List[int]]] = []
    for seed_i, seed in [(1, 10811), (2, 10822)]:
        sp_h = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=160, seed=seed)
        outs = llm.generate(prompts_in, sp_h, use_tqdm=False)
        for idx, (p, o) in enumerate(zip(prompts, outs)):
            cids = list(o.outputs[0].token_ids)
            if cids:
                items.append((f"local_b200_honest_T1_seed{seed_i}", idx, prompt_ids_map[p["id"]], cids))

    # Add all usable live OpenRouter T=1.0 replies
    usable = [r for r in raw["records"] if int(r.get("http_status") or 0) == 200 and r.get("reply")]
    for r in usable:
        cids = tok.encode(r["reply"], add_special_tokens=False)
        if cids:
            items.append((r["tag"], pid_to_idx[r["prompt_id"]], prompt_ids_map[r["prompt_id"]], cids))

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    results, n_miss = _score_batch(llm, items, sp_score)

    print(f"\n{'Endpoint (Live T=1.0)':28s} | {'n':4s} {'Tok':5s} {'Regret':8s} {'T_eff':6s} {'condZ':6s} {'clusZ':6s} {'Top10':7s} {'Tail>85':7s} {'Tail>95':7s}")
    print("-" * 98)
    for tag, r in sorted(results.items(), key=lambda kv: kv[1]["t_eff_mle"]):
        print(
            f"{tag:28s} | {r['n_replies']:4d} {r['n_tokens']:5d} {r['mean_regret']:8.5f} "
            f"{r['t_eff_mle']:6.3f} {r['pit_mid_cond_z']:+6.2f} {r['pit_prompt_cluster_z']:+6.2f} "
            f"{r['in_top10_frac']*100:6.2f}% {r['tail_gt_085_frac']*100:6.2f}% {r['tail_gt_095_frac']*100:6.2f}%",
            flush=True,
        )

    payload = {
        "experiment": "suite108_exp_bw_live_t1_sampler_scored",
        "collected_utc": raw.get("collected_utc"),
        "referee_gpu": args.gpu_label,
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_total_live_requests": len(raw["records"]),
        "n_usable_live_replies": len(usable),
        "n_missing_tokens": n_miss,
        "endpoints": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(f"\n[Exp BW Score] WROTE {args.out_json} (n_missing={n_miss})", flush=True)


if __name__ == "__main__":
    main()
