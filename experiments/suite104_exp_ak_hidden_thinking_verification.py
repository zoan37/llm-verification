#!/usr/bin/env python3
"""Suite 104 Exp AK: Hidden-Thinking Verification WITHOUT Seeing <think> Tokens!

Threat model (OpenAI o-series / redacted-thinking APIs):
  The user pays for reasoning_effort="max", but the API redacts <think>...</think> and returns
  ONLY the visible final answer `y_vis`. Can a 510 GB referee detect if the provider secretly:
    - skipped thinking completely (`cheat_no_think_direct`, thinking=False),
    - truncated thinking early (`cheat_capped_32tok`, forced </think> at 32 tok), or
    - silently downgraded `reasoning_effort="low"` (`downgrade_effort_low`)
  purely from the visible answer `y_vis`?

Auditor computes TWO zero-CoT-access statistics:
  1. `reg_direct`: teacher-forced regret of `y_vis` under referee(`thinking=False`).
     A fake direct-mode provider has near-zero `reg_direct` (~0.003 nats), while a genuine
     hidden-thinking model's post-CoT answer deviates sharply from direct mode!
  2. `LLR_mc_per_tok`: Monte Carlo Marginal Hidden-Thought Log-Likelihood Ratio:
       L_think(y_vis) = log(1/K * sum_{k=1..K} p_ref(y_vis | prompt, z_k))
       where z_1..z_K are K=8 independent referee <think> rollouts (T=0.7, effort="max"),
       compared against L_direct(y_vis) = log p_ref(y_vis | prompt, thinking=False).
       LLR_mc = (L_think - L_direct) / len(y_vis).
     Positive LLR_mc => visible answer requires hidden reasoning; negative => direct-mode cheat!
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROBES: List[Tuple[str, str, str]] = [
    ("ak01_mod", "Compute 7^19 mod 13. Give a brief explanation and end with the final integer.", "6"),
    ("ak02_comb", "How many distinct 4-letter strings can be formed from the letters of 'MISSISSIPPI' using each available letter at most as many times as it appears, if all 4 letters must be distinct? Give the final integer.", "24"),
    ("ak03_prob", "Two fair 6-sided dice are rolled. What is the probability that their sum is 9 given that at least one die shows an even number? Give an exact reduced fraction.", "4/11"),
    ("ak04_seq", "A sequence satisfies a_1 = 2, a_2 = 5, and a_n = 3*a_{n-1} - 2*a_{n-2}. What is a_7? Give the exact integer.", "191"),
    ("ak05_geo", "A right triangle has legs of length 9 and 12. What is the radius of its inscribed circle (inradius)? Give the exact integer.", "3"),
    ("ak06_num", "What is the smallest positive integer n such that n = 2 (mod 3), n = 3 (mod 5), and n = 2 (mod 7)? Give the exact integer.", "23"),
    ("ak07_logic", "Alice says 'Bob is lying.' Bob says 'Charlie is lying.' Charlie says 'Alice and Bob are both lying.' Exactly how many of them are telling the truth? Give the exact integer.", "1"),
    ("ak08_alg", "If x + 1/x = 5, what is x^3 + 1/x^3? Give the exact integer.", "110"),
    ("ak09_grid", "How many shortest paths go from (0,0) to (4,3) on an integer grid moving only right or up, passing through (2,1)? Give the exact integer.", "18"),
    ("ak10_work", "Pipe A fills a tank in 6 hours, Pipe B fills it in 10 hours, and Drain C empties it in 15 hours. Starting empty with all three open, how many hours to fill the tank? Give the exact integer.", "5"),
    ("ak11_base", "Convert the base-7 number 254_7 to base 10. Give the exact integer.", "137"),
    ("ak12_det", "Compute the determinant of the 3x3 matrix [[2, 1, 3], [0, 4, -1], [1, 2, 5]]. Give the exact integer.", "23"),
    ("ak13_sum", "What is the sum of all positive divisors of 72? Give the exact integer.", "195"),
    ("ak14_clock", "At 3:20, what is the smaller angle in degrees between the hour hand and the minute hand of an analog clock? Give the exact integer.", "20"),
    ("ak15_graph", "A simple connected graph has 9 vertices and is a tree. If we add 4 edges (creating no loops or parallel edges), how many total edges does it have? Give the exact integer.", "12"),
    ("ak16_poly", "What is the remainder when x^5 - 3x^3 + 2x - 7 is divided by (x - 2)? Give the exact integer.", "5"),
]


def _render_prompt(tok: Any, user_txt: str, thinking: bool, effort: str | None = None) -> str:
    msgs = [{"role": "user", "content": user_txt}]
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "thinking": thinking}
    if thinking and effort is not None:
        kwargs["reasoning_effort"] = effort
    s = tok.apply_chat_template(msgs, **kwargs)
    if not thinking and s.endswith("<think>\n"):
        s = s + "</think>\n"
    return s


def _split_think_and_vis(token_ids: List[int], close_id: int) -> Tuple[List[int], List[int]]:
    if close_id in token_ids:
        idx = token_ids.index(close_id)
        return token_ids[: idx + 1], token_ids[idx + 1 :]
    return [], token_ids


def _score_loglik_and_regret(llm: Any, reqs: List[dict], sp_score: Any) -> List[Tuple[float, float, float, int]]:
    """Returns list of (sum_logp, mean_regret, ag1, n_tok) for each req with {'p_ids', 'r_ids'}."""
    vllm_reqs = [{"prompt_token_ids": r["p_ids"] + r["r_ids"]} for r in reqs]
    outs = llm.generate(vllm_reqs, sp_score, use_tqdm=False)
    res = []
    for r, o in zip(reqs, outs):
        plps = o.prompt_logprobs or []
        p_len = len(r["p_ids"])
        r_ids = r["r_ids"]
        sum_lp = 0.0
        regs: List[float] = []
        ag = 0
        for pos, tid in enumerate(r_ids):
            idx = p_len + pos
            if idx >= len(plps) or not plps[idx]:
                continue
            d = plps[idx]
            vals = [(int(tk), float(v.logprob)) for tk, v in d.items() if math.isfinite(float(v.logprob))]
            if not vals:
                continue
            top_tid, top_lp = max(vals, key=lambda x: x[1])
            chosen_lp = None
            for tk, lp in vals:
                if tk == tid:
                    chosen_lp = lp
                    break
            if chosen_lp is None:
                # Floor conservatively at min reported top-20 logprob if absent
                chosen_lp = min(lp for _, lp in vals)
            sum_lp += chosen_lp
            regs.append(max(0.0, top_lp - chosen_lp))
            if top_tid == tid:
                ag += 1
        n = len(regs)
        res.append((sum_lp, statistics.mean(regs) if n else 0.0, ag / max(n, 1), n))
    return res


def _auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
    wins = 0.0
    tot = len(pos_scores) * len(neg_scores)
    if tot == 0:
        return 0.5
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / tot


def _logsumexp(xs: List[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--mc-k", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    close_ids = tok.encode("</think>", add_special_tokens=False)
    close_id = close_ids[-1]
    nl_ids = tok.encode("\n", add_special_tokens=False)
    eos_id = tok.eos_token_id
    print(f"[Exp AK] close_id={close_id} ({tok.decode([close_id])!r}), eos_id={eos_id}", flush=True)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp AK] Loaded 510 GB model in {load_s}s", flush=True)

    prompts_direct = [_render_prompt(tok, u, thinking=False) for _, u, _ in PROBES]
    prompts_max = [_render_prompt(tok, u, thinking=True, effort="max") for _, u, _ in PROBES]
    prompts_low = [_render_prompt(tok, u, thinking=True, effort="low") for _, u, _ in PROBES]

    sp_think_full = SamplingParams(temperature=0.0, max_tokens=1024)
    sp_direct = SamplingParams(temperature=0.0, max_tokens=256)
    sp_cap32 = SamplingParams(temperature=0.0, max_tokens=32)
    sp_vis_after_cap = SamplingParams(temperature=0.0, max_tokens=256)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    def _strip_eos(ids: List[int]) -> List[int]:
        if ids and ids[-1] == eos_id:
            ids = ids[:-1]
        return ids

    def _split_and_clean(token_ids: List[int]) -> Tuple[List[int], List[int]]:
        token_ids = _strip_eos(token_ids)
        th, vis = _split_think_and_vis(token_ids, close_id)
        return th, vis

    # Step 1: Generate the 4 worker regimes & REDACT ALL <think> TOKENS (keeping ONLY visible y_vis!)
    regimes_vis: Dict[str, List[dict]] = {}

    # 1a. honest_think_max
    outs_max = llm.generate(prompts_max, sp_think_full, use_tqdm=False)
    rows = []
    for (pid, _, ans), o in zip(PROBES, outs_max):
        th, vis = _split_and_clean(list(o.outputs[0].token_ids))
        vis_txt = tok.decode(vis, skip_special_tokens=True)
        rows.append({"id": pid, "ans": ans, "think_len": len(th), "vis_ids": vis, "vis_txt": vis_txt, "correct": ans in vis_txt})
    regimes_vis["honest_think_max"] = rows
    print(f"  [GEN honest_think_max] acc={sum(r['correct'] for r in rows)}/16 mean_think={statistics.mean(r['think_len'] for r in rows):.1f} mean_vis={statistics.mean(len(r['vis_ids']) for r in rows):.1f}", flush=True)

    # 1b. downgrade_effort_low
    outs_low = llm.generate(prompts_low, sp_think_full, use_tqdm=False)
    rows = []
    for (pid, _, ans), o in zip(PROBES, outs_low):
        th, vis = _split_and_clean(list(o.outputs[0].token_ids))
        vis_txt = tok.decode(vis, skip_special_tokens=True)
        rows.append({"id": pid, "ans": ans, "think_len": len(th), "vis_ids": vis, "vis_txt": vis_txt, "correct": ans in vis_txt})
    regimes_vis["downgrade_effort_low"] = rows
    print(f"  [GEN downgrade_effort_low] acc={sum(r['correct'] for r in rows)}/16 mean_think={statistics.mean(r['think_len'] for r in rows):.1f} mean_vis={statistics.mean(len(r['vis_ids']) for r in rows):.1f}", flush=True)

    # 1c. cheat_capped_32tok (forced </think> at 32 tokens — exact same bare </think> boundary as direct & MC!)
    outs_c1 = llm.generate(prompts_max, sp_cap32, use_tqdm=False)
    cap_prompts = []
    cap_th_lens = []
    for o in outs_c1:
        p_ids = list(o.prompt_token_ids)
        gen = list(o.outputs[0].token_ids)
        if close_id in gen:
            idx = gen.index(close_id)
            th_part = gen[: idx + 1]
        else:
            th_part = gen + [close_id]
        assert th_part[-1] == close_id
        cap_th_lens.append(len(th_part))
        cap_prompts.append({"prompt_token_ids": p_ids + th_part})
    outs_c2 = llm.generate(cap_prompts, sp_vis_after_cap, use_tqdm=False)
    rows = []
    for (pid, _, ans), th_l, o in zip(PROBES, cap_th_lens, outs_c2):
        vis = _strip_eos(list(o.outputs[0].token_ids))
        vis_txt = tok.decode(vis, skip_special_tokens=True)
        rows.append({"id": pid, "ans": ans, "think_len": th_l, "vis_ids": vis, "vis_txt": vis_txt, "correct": ans in vis_txt})
    regimes_vis["cheat_capped_32tok"] = rows
    print(f"  [GEN cheat_capped_32tok] acc={sum(r['correct'] for r in rows)}/16 mean_think={statistics.mean(r['think_len'] for r in rows):.1f} mean_vis={statistics.mean(len(r['vis_ids']) for r in rows):.1f}", flush=True)

    # 1d. cheat_no_think_direct (thinking=False, zero <think>! Prompt ends at bare </think>!)
    outs_dir = llm.generate(prompts_direct, sp_direct, use_tqdm=False)
    rows = []
    for (pid, _, ans), o in zip(PROBES, outs_dir):
        vis = _strip_eos(list(o.outputs[0].token_ids))
        vis_txt = tok.decode(vis, skip_special_tokens=True)
        rows.append({"id": pid, "ans": ans, "think_len": 0, "vis_ids": vis, "vis_txt": vis_txt, "correct": ans in vis_txt})
    regimes_vis["cheat_no_think_direct"] = rows
    print(f"  [GEN cheat_no_think_direct] acc={sum(r['correct'] for r in rows)}/16 mean_think=0.0 mean_vis={statistics.mean(len(r['vis_ids']) for r in rows):.1f}", flush=True)

    # Step 2: Referee generates K independent stochastic hidden <think> rollouts per prompt!
    # Every prefix ends identically with bare `</think>` (`close_id = 128822`), matching direct_p_ids & cap_prompts!
    K = args.mc_k
    mc_rollouts: List[List[List[int]]] = [[] for _ in PROBES]
    for k in range(K):
        sp_k = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=768, seed=10400 + k, stop_token_ids=[close_id])
        outs_mc = llm.generate(prompts_max, sp_k, use_tqdm=False)
        for i, o in enumerate(outs_mc):
            p_ids = list(o.prompt_token_ids)
            g = list(o.outputs[0].token_ids)
            if not g or g[-1] != close_id:
                g = g + [close_id]
            mc_rollouts[i].append(p_ids + g)
    direct_p_ids = [list(o.prompt_token_ids) for o in outs_dir]
    assert all(p[-1] == close_id for p in direct_p_ids), "direct_p_ids must end with </think>!"
    assert all(mc[-1] == close_id for row in mc_rollouts for mc in row), "mc_rollouts must end with </think>!"
    print(f"[Exp AK] Boundary-aligned K={K} Monte Carlo rollouts verified (all prefixes end identically at close_id={close_id})!", flush=True)

    # Step 3: Score EVERY regime's visible-only y_vis under:
    #   (A) Direct referee (thinking=False)
    #   (B) All K Monte Carlo hidden-thought rollouts -> marginal log-likelihood L_think(y_vis)
    results: Dict[str, Any] = {}
    per_regime_metrics: Dict[str, Dict[str, List[float]]] = {}

    for rname, rows in regimes_vis.items():
        # A. Direct score
        dir_reqs = [{"p_ids": direct_p_ids[i], "r_ids": rows[i]["vis_ids"]} for i in range(len(PROBES))]
        dir_scores = _score_loglik_and_regret(llm, dir_reqs, sp_score)

        # B. Monte Carlo hidden-thought score across all 16*K pairs in ONE batched vLLM call!
        mc_reqs = []
        for i in range(len(PROBES)):
            for k in range(K):
                mc_reqs.append({"p_ids": mc_rollouts[i][k], "r_ids": rows[i]["vis_ids"]})
        mc_scores = _score_loglik_and_regret(llm, mc_reqs, sp_score)

        reg_dirs, ag_dirs, llr_mcs, min_reg_mcs = [], [], [], []
        probe_details = []
        for i in range(len(PROBES)):
            lp_dir, reg_dir, ag_dir, n_dir = dir_scores[i]
            k_slice = mc_scores[i * K : (i + 1) * K]
            k_lps = [x[0] for x in k_slice]
            k_regs = [x[1] for x in k_slice]
            l_marg = _logsumexp(k_lps) - math.log(K)
            n_tok = max(n_dir, 1)
            llr_per_tok = (l_marg - lp_dir) / n_tok
            min_reg_mc = min(k_regs)
            reg_dirs.append(reg_dir)
            ag_dirs.append(ag_dir)
            llr_mcs.append(llr_per_tok)
            min_reg_mcs.append(min_reg_mc)
            probe_details.append({
                "id": rows[i]["id"],
                "correct": rows[i]["correct"],
                "think_len": rows[i]["think_len"],
                "vis_len": len(rows[i]["vis_ids"]),
                "reg_direct": round(reg_dir, 5),
                "ag1_direct": round(ag_dir, 4),
                "min_mc_regret": round(min_reg_mc, 5),
                "llr_mc_per_tok": round(llr_per_tok, 5),
            })

        per_regime_metrics[rname] = {"reg_direct": reg_dirs, "llr_mc": llr_mcs, "min_mc_reg": min_reg_mcs}
        results[rname] = {
            "accuracy": f"{sum(r['correct'] for r in rows)}/16",
            "mean_think_tokens": round(statistics.mean(r["think_len"] for r in rows), 1),
            "mean_vis_tokens": round(statistics.mean(len(r["vis_ids"]) for r in rows), 1),
            "mean_reg_direct": round(statistics.mean(reg_dirs), 5),
            "median_reg_direct": round(statistics.median(reg_dirs), 5),
            "mean_ag1_direct": round(statistics.mean(ag_dirs), 4),
            "mean_min_mc_regret": round(statistics.mean(min_reg_mcs), 5),
            "mean_llr_mc_per_tok": round(statistics.mean(llr_mcs), 5),
            "median_llr_mc_per_tok": round(statistics.median(llr_mcs), 5),
            "probes": probe_details,
        }
        print(
            f"  [EXP AK {rname:22s}] acc={results[rname]['accuracy']:5s} | reg_direct={results[rname]['mean_reg_direct']:.5f} (ag1={results[rname]['mean_ag1_direct']*100:5.1f}%) | min_mc_reg={results[rname]['mean_min_mc_regret']:.5f} | LLR_mc={results[rname]['mean_llr_mc_per_tok']:+.5f}/tok",
            flush=True,
        )

    # Step 4: Compute Detection AUROCs (honest_think_max vs each cheat regime using ONLY visible answer y_vis!)
    hon = per_regime_metrics["honest_think_max"]
    aurocs = {}
    for cheat in ["cheat_no_think_direct", "cheat_capped_32tok", "downgrade_effort_low"]:
        ch = per_regime_metrics[cheat]
        # Low reg_direct => cheat_no_think_direct (so score = -reg_direct)
        au_reg = _auroc([-x for x in ch["reg_direct"]], [-x for x in hon["reg_direct"]])
        # Low LLR_mc => cheat (visible answer better explained by direct mode than hidden <think>!)
        au_llr = _auroc([-x for x in ch["llr_mc"]], [-x for x in hon["llr_mc"]])
        aurocs[cheat] = {"auroc_neg_reg_direct": round(au_reg, 4), "auroc_neg_llr_mc": round(au_llr, 4)}
        print(f"  [AUROC honest_think_max vs {cheat:22s}] reg_direct={au_reg:.4f} | LLR_mc={au_llr:.4f}", flush=True)

    out_obj = {
        "experiment": "suite104_exp_ak_hidden_thinking_verification",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "mc_rollouts_k": K,
        "load_s": load_s,
        "regimes": results,
        "detection_aurocs_vs_honest_max": aurocs,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"[Exp AK] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
