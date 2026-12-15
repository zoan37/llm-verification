#!/usr/bin/env python3
"""Suite 104 Exp AN: Live OpenRouter 12-Provider `reasoning_effort` Tier Fingerprinting & Thinking-Chain Audit!

Takes the 192 live OpenRouter DeepSeek-V4.1-Flash-1214 reasoning+answer traces collected in Exp AJ
across 12 live providers under requested `effort="high"` and `effort="low"`, and teacher-force scores
EVERY provider's `<think>reasoning</think>\ncontent` trace on our local 510 GB referee under ALL 5
native DeepSeek-V4.1 chat-template reasoning_effort tiers:
    ["max", "high", "medium", "low", "minimal"]

Answers two frontier verification questions:
  1. Which native DeepSeek-V4.1 `reasoning_effort` tier minimizes each live provider's regret when
     OpenRouter requests `high` vs `low`? (Reveals OpenRouter's & each provider's TRUE tier mapping!)
  2. Do the degraded providers (`relace/fp4`, `featherless/fp8`) show the SAME or EVEN BIGGER
     regret divergence INSIDE `<think>` chain-of-thought reasoning traces?!
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

TIERS = ["max", "high", "medium", "low", "minimal"]

PROBES_MAP = {
    "aj01_mod": "Compute 7^23 mod 17. Explain briefly and end with the final integer.",
    "aj02_comb": "How many integer solutions (x, y, z) satisfy x + y + z = 12 with x >= 1, y >= 2, z >= 3? End with the exact integer.",
    "aj03_prob": "A bag has 4 red and 5 blue balls. Three balls are drawn without replacement. What is the exact probability that exactly 2 are red? Give a reduced fraction.",
    "aj04_seq": "A sequence has a_1 = 1, a_2 = 3, and a_n = 2*a_{n-1} + 3*a_{n-2}. What is a_7? End with the exact integer.",
    "aj05_crt": "Find the smallest positive integer n such that n = 3 (mod 4), n = 4 (mod 5), and n = 5 (mod 7). End with the exact integer.",
    "aj06_graph": "How many spanning trees does the complete bipartite graph K_{2,5} have? End with the exact integer.",
    "aj07_alg": "If a + b = 7 and a*b = 11, compute a^4 + b^4. End with the exact integer.",
    "aj08_num": "How many trailing zeros does 100! (100 factorial) have in base 10? End with the exact integer.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-aj-json", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    aj = json.loads(Path(args.exp_aj_json).read_text())
    recs = [r for r in aj["records"] if r.get("ok") and (r.get("reasoning") or r.get("content"))]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    close_id = tok.encode("</think>", add_special_tokens=False)[-1]

    # Pre-tokenize prompts for all (probe_id, tier) combinations!
    prompt_ids_by_tier: Dict[tuple, List[int]] = {}
    for pid, user_txt in PROBES_MAP.items():
        for tier in TIERS:
            s = tok.apply_chat_template(
                [{"role": "user", "content": user_txt}],
                tokenize=False,
                add_generation_prompt=True,
                thinking=True,
                reasoning_effort=tier,
            )
            prompt_ids_by_tier[(pid, tier)] = tok.encode(s, add_special_tokens=True)

    # Check if BOS is already in chat template string to avoid double BOS
    sample_s = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True, thinking=True, reasoning_effort="high")
    ids_true = tok.encode(sample_s, add_special_tokens=True)
    ids_false = tok.encode(sample_s, add_special_tokens=False)
    use_add_special = not (len(ids_true) >= 2 and ids_true[0] == ids_true[1])
    if not use_add_special:
        for pid, user_txt in PROBES_MAP.items():
            for tier in TIERS:
                s = tok.apply_chat_template(
                    [{"role": "user", "content": user_txt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    thinking=True,
                    reasoning_effort=tier,
                )
                prompt_ids_by_tier[(pid, tier)] = tok.encode(s, add_special_tokens=False)
    print(f"[Exp AN] use_add_special={use_add_special}, recs={len(recs)}, total score reqs={len(recs)*len(TIERS)}", flush=True)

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
    print(f"[Exp AN] Loaded 510 GB model in {load_s}s", flush=True)

    # Build all (record, tier) scoring requests in ONE batched vLLM sweep!
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    flat_meta = []
    flat_reqs = []
    for r in recs:
        # Reconstruct exact assistant completion: "<reasoning></think>\n<content>"
        # (since prompt already ends with "<think>\n")
        rsn = r.get("reasoning") or ""
        cnt = r.get("content") or ""
        rsn_ids = tok.encode(rsn, add_special_tokens=False)
        sep_ids = tok.encode("</think>\n", add_special_tokens=False)
        cnt_ids = tok.encode(cnt, add_special_tokens=False)
        r_ids = rsn_ids + sep_ids + cnt_ids
        if not r_ids:
            continue
        think_end = len(rsn_ids)
        for tier in TIERS:
            p_ids = prompt_ids_by_tier[(r["id"], tier)]
            if len(p_ids) + len(r_ids) > 4000:
                continue
            flat_meta.append((r["tag"], r["effort"], r["id"], tier, len(p_ids), think_end, len(r_ids)))
            flat_reqs.append({"prompt_token_ids": p_ids + r_ids})

    outs = llm.generate(flat_reqs, sp_score, use_tqdm=False)

    # Aggregate regret by (tag, req_effort, ref_tier) — both TOTAL and THINK-ONLY!
    agg_all: Dict[tuple, List[float]] = {}
    agg_think: Dict[tuple, List[float]] = {}
    agg_vis: Dict[tuple, List[float]] = {}
    agg_ag1: Dict[tuple, List[float]] = {}
    for (tag, req_eff, pid, tier, p_len, th_end, r_len), req, o in zip(flat_meta, flat_reqs, outs):
        plps = o.prompt_logprobs or []
        r_ids = req["prompt_token_ids"][p_len:]
        regs_all, regs_th, regs_vis = [], [], []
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
            ref_lp = next((lp for tk, lp in vals if tk == tid), min(lp for _, lp in vals))
            reg = max(0.0, top_lp - ref_lp)
            regs_all.append(reg)
            if pos < th_end:
                regs_th.append(reg)
            elif pos > th_end + 1:
                regs_vis.append(reg)
            if top_tid == tid:
                ag += 1
        if regs_all:
            k = (tag, req_eff, tier)
            agg_all.setdefault(k, []).append(statistics.mean(regs_all))
            agg_ag1.setdefault(k, []).append(ag / len(regs_all))
            if regs_th:
                agg_think.setdefault(k, []).append(statistics.mean(regs_th))
            if regs_vis:
                agg_vis.setdefault(k, []).append(statistics.mean(regs_vis))

    # Select best_matching_tier strictly on PURE `<think>` tokens (excluding any reconstructed `</think>\n` boundary!)
    providers = sorted({r["tag"] for r in recs})
    out_table: Dict[str, Any] = {}
    print(f"\n=== EXP AN v2: LIVE 12-PROVIDER PURE-<think> REASONING_EFFORT TIER FINGERPRINTING ===")
    print(f"{'Endpoint':20s} | {'Req':>4s} | {'max':>7s} {'high':>7s} {'med':>7s} {'low':>7s} {'min':>7s} | {'BestTier':>8s} | {'ThinkReg':>8s} | {'VisReg':>7s} | {'Ag@1':>5s}")
    print("-" * 116)
    for tag in providers:
        out_table[tag] = {}
        for req_eff in ["high", "low"]:
            tier_think = {}
            for tier in TIERS:
                vs = agg_think.get((tag, req_eff, tier), [])
                tier_think[tier] = round(statistics.mean(vs), 5) if vs else None
            valid = [(v, t) for t, v in tier_think.items() if v is not None]
            best_th_reg, best_tier = min(valid) if valid else (None, "none")
            vis_reg = round(statistics.mean(agg_vis[(tag, req_eff, best_tier)]), 5) if (tag, req_eff, best_tier) in agg_vis else None
            tot_reg = round(statistics.mean(agg_all[(tag, req_eff, best_tier)]), 5) if (tag, req_eff, best_tier) in agg_all else None
            ag1 = round(statistics.mean(agg_ag1[(tag, req_eff, best_tier)]), 4) if (tag, req_eff, best_tier) in agg_ag1 else None
            out_table[tag][req_eff] = {
                "think_regret_by_ref_tier": tier_think,
                "best_matching_tier": best_tier,
                "best_think_regret": best_th_reg,
                "best_vis_regret": vis_reg,
                "best_total_regret_with_sep": tot_reg,
                "best_ag1": ag1,
            }
            s_vals = " ".join(f"{tier_think[t]:7.4f}" if tier_think[t] is not None else "    —  " for t in TIERS)
            print(f"{tag:20s} | {req_eff:>4s} | {s_vals} | {best_tier:>8s} | {best_th_reg:8.4f} | {vis_reg:7.4f} | {ag1*100:4.1f}%", flush=True)

    out_obj = {
        "experiment": "suite104_exp_an_live_reasoning_tier_fingerprint",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "load_s": load_s,
        "providers": out_table,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"[Exp AN] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
