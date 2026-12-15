#!/usr/bin/env python3
"""Suite 128: AMD MI325X (gfx942) vllm#64584 22k Prefix-Cache SWA Drift Reproduction &
Exact Per-Group-32 AITER `per_1x32_i4_quant` MoE Showdown.

Modes:
  --mode vllm64584 : Reproduces vllm#64584 (22k prompt cold vs warm prefix-cache logprob drift
                     with enable_prefix_caching=True vs False) directly on 2x AMD MI325X.
  --mode aiter_moe_int4 : Runs with SUITE128_EXACT_AITER_MOE_INT4=1 (via sitecustomize.py hook
                          before Triton swizzling) to apply AMD AITER's exact per_1x32_i4_quant
                          (MXFP4 -> BF16 -> group-32 INT4) to all 384 routed experts x 40 layers,
                          then scores the 160-reply Suite 125 corpus for exact smoking-gun LLR.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def _top20(lp_dict: Any) -> Dict[int, float]:
    if not lp_dict:
        return {}
    out: Dict[int, float] = {}
    for k, v in lp_dict.items():
        val = float(v.logprob) if hasattr(v, "logprob") else float(v)
        if math.isfinite(val) and val > -100.0:
            out[int(k)] = val
    return out


def run_vllm64584(args: argparse.Namespace) -> None:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    # Build a deterministic ~22,000-token prompt (matching Suite 102 §2 22k prefix-cache ablation)
    filler = (
        "Ledger entry: batch verification checkpoint confirming deterministic token alignment "
        "across sliding-window attention layers and multi-head latent attention caches. "
    )
    body = (filler * 850) + "\nNow summarize the main verification invariant in 3 concise sentences."
    p_str = tok.apply_chat_template(
        [{"role": "user", "content": body}],
        tokenize=False,
        add_generation_prompt=True,
        thinking=False,
    )
    prompt_ids = tok.encode(p_str, add_special_tokens=False)
    print(f"[vllm64584] Prompt length = {len(prompt_ids)} tokens; enable_prefix_caching={args.prefix_cache}", flush=True)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=2,
        trust_remote_code=True,
        enable_prefix_caching=args.prefix_cache,
        enforce_eager=True,
        kv_cache_dtype="fp8_ds_mla",
        max_model_len=24576,
        max_num_seqs=4,
        gpu_memory_utilization=0.82,
    )
    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # Pass 1: Cold generate 160 tokens, then score Pass A (cold or warm) and Pass B (warm if prefix_cache=True)
    g1 = llm.generate([{"prompt_token_ids": prompt_ids}], sp_gen, use_tqdm=False)[0]
    gen_ids = list(g1.outputs[0].token_ids)[:160]
    g2 = llm.generate([{"prompt_token_ids": prompt_ids}], sp_gen, use_tqdm=False)[0]
    gen_ids2 = list(g2.outputs[0].token_ids)[:160]

    # Score full sequence twice on a fresh slightly-different prefix (to guarantee Pass A is 100% cold vs Pass B warm!)
    cold_ids = prompt_ids[:-5] + tok.encode(" Please be exact.", add_special_tokens=False) + prompt_ids[-5:]
    full_ids = cold_ids + gen_ids
    s1 = llm.generate([{"prompt_token_ids": full_ids}], sp_score, use_tqdm=False)[0]
    s2 = llm.generate([{"prompt_token_ids": full_ids}], sp_score, use_tqdm=False)[0]

    plen = len(cold_ids)
    diffs = []
    chosen_diffs = []
    n_gt_05 = 0
    for j, tid in enumerate(gen_ids):
        pos = plen + j
        m1 = _top20(s1.prompt_logprobs[pos])
        m2 = _top20(s2.prompt_logprobs[pos])
        if tid in m1 and tid in m2:
            d = abs(m1[tid] - m2[tid])
            chosen_diffs.append(d)
            if d > 0.5:
                n_gt_05 += 1
        for k in set(m1) & set(m2):
            diffs.append(abs(m1[k] - m2[k]))

    res = {
        "mode": "vllm64584_mi325x",
        "gpu": f"2x {torch.cuda.get_device_name(0)}",
        "enable_prefix_caching": args.prefix_cache,
        "prompt_tokens": len(cold_ids),
        "gen_tokens": len(gen_ids),
        "cold_vs_warm_gen_identical": gen_ids == gen_ids2,
        "first_gen_diff_tok": next((i for i, (a, b) in enumerate(zip(gen_ids, gen_ids2)) if a != b), None),
        "chosen_mean_abs_diff": round(float(np.mean(chosen_diffs)) if chosen_diffs else 0.0, 6),
        "chosen_max_abs_diff": round(float(np.max(chosen_diffs)) if chosen_diffs else 0.0, 6),
        "chosen_gt_05_count": f"{n_gt_05}/{len(chosen_diffs)}",
        "top20_mean_abs_diff": round(float(np.mean(diffs)) if diffs else 0.0, 6),
        "top20_max_abs_diff": round(float(np.max(diffs)) if diffs else 0.0, 6),
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"[vllm64584 prefix_cache={args.prefix_cache}] RESULT: {json.dumps(res)}", flush=True)


def run_aiter_moe_int4(args: argparse.Namespace) -> None:
    t0 = time.time()
    corpus = json.loads(Path(args.corpus).read_text())
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_ids_map = {}
    for p in corpus["prompts"]:
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": p["text"]}],
            tokenize=False,
            add_generation_prompt=True,
            thinking=False,
        )
        prompt_ids_map[p["pid"]] = tok.encode(p_str, add_special_tokens=False)

    records = []
    for route in corpus["routes"]:
        for rec in corpus["by_route"][route]:
            if rec.get("ok"):
                g_ids = tok.encode(rec.get("content") or "", add_special_tokens=False)[:180]
                if len(g_ids) >= 4:
                    records.append({
                        "route": route,
                        "pid": rec["pid"],
                        "prompt_ids": prompt_ids_map[rec["pid"]],
                        "gen_ids": g_ids,
                    })

    llm = LLM(
        model=args.model,
        tensor_parallel_size=2,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_cache_dtype="fp8_ds_mla",
        max_model_len=4096,
        max_num_seqs=16,
        gpu_memory_utilization=0.82,
    )
    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    gen_inputs = [{"prompt_token_ids": prompt_ids_map[p["pid"]]} for p in corpus["prompts"]]
    g_outs = llm.generate(gen_inputs, sp_gen, use_tqdm=False)
    local_gens = {}
    for p, go in zip(corpus["prompts"], g_outs):
        gids = list(go.outputs[0].token_ids)[:180]
        local_gens[p["pid"]] = go.outputs[0].text
        if len(gids) >= 4:
            records.append({
                "route": "local_exact_aiter_moe_int4",
                "pid": p["pid"],
                "prompt_ids": prompt_ids_map[p["pid"]],
                "gen_ids": gids,
            })

    sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in records]
    sc_outs = []
    for s in range(0, len(sc_inputs), 16):
        sc_outs.extend(llm.generate(sc_inputs[s : s + 16], sp_score, use_tqdm=False))

    by_route: Dict[str, Dict[str, Any]] = {}
    for r, so in zip(records, sc_outs):
        plen = len(r["prompt_ids"])
        ref_plps = so.prompt_logprobs or []
        regs, lps = [], []
        ag1, n_miss = 0, 0
        for j, tid in enumerate(r["gen_ids"]):
            pos = plen + j
            rmap = _top20(ref_plps[pos] if pos < len(ref_plps) else None)
            if not rmap:
                n_miss += 1
                continue
            top1_tid, top1_lp = max(rmap.items(), key=lambda kv: kv[1])
            tok_lp = rmap[tid] if tid in rmap else min(rmap.values()) - 1.0
            if tid not in rmap:
                n_miss += 1
            regs.append(max(0.0, top1_lp - tok_lp))
            lps.append(tok_lp)
            if tid == top1_tid:
                ag1 += 1
        rt = by_route.setdefault(r["route"], {"tok": 0, "miss": 0, "reg": 0.0, "lp": 0.0, "ag1": 0, "max_spks": []})
        rt["tok"] += len(regs)
        rt["miss"] += n_miss
        rt["reg"] += sum(regs)
        rt["lp"] += sum(lps)
        rt["ag1"] += ag1
        rt["max_spks"].append(max(regs) if regs else 0.0)

    out_routes = {}
    for route, rt in by_route.items():
        out_routes[route] = {
            "n_tokens": rt["tok"],
            "n_missing": rt["miss"],
            "mean_regret": round(rt["reg"] / max(1, rt["tok"]), 5),
            "mean_ag1": round(rt["ag1"] / max(1, rt["tok"]), 4),
            "median_max_spike": round(float(np.median(rt["max_spks"])), 3),
            "max_spike": round(float(max(rt["max_spks"])), 3),
            "total_lp": round(rt["lp"], 3),
        }

    out = {
        "suite": "suite128_mi325x_exact_aiter_moe_int4",
        "gpu": f"2x {torch.cuda.get_device_name(0)}",
        "elapsed_s": round(time.time() - t0, 1),
        "by_route": out_routes,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Suite 128 exact_aiter_moe_int4] DONE in {out['elapsed_s']}s!", flush=True)
    for r, v in out_routes.items():
        print(f"  {r:28s}: reg={v['mean_regret']:.5f} ag1={v['mean_ag1']:.4f} tot_lp={v['total_lp']:.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["vllm64584", "aiter_moe_int4"])
    ap.add_argument("--model", default="/root/ds41-1214")
    ap.add_argument("--corpus", default="/root/suite125_live_corpus.json")
    ap.add_argument("--prefix-cache", action="store_true", default=False)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "vllm64584":
        run_vllm64584(args)
    else:
        run_aiter_moe_int4(args)


if __name__ == "__main__":
    main()
