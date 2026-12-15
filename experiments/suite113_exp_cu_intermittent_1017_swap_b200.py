#!/usr/bin/env python3
"""Suite 113 Exp CU: Stealth Checkpoint Aliasing & Intermittent 1017-for-1214 Substitution Audit (2x B200).

When a frontier model releases an updated checkpoint (`1214` replacing `1017`), a provider with
leftover `1017` capacity can silently route 100%, 25%, or 10% of requests (or only `<think>` CoT
vs visible answers) to `1017` while billing for `1214`.

Generates on BOTH real 510 GB checkpoints (`ds41-1017` and `ds41-1214`) across 24 prompts (160t,
`logprobs=20`, `T=0.0`), scores ALL traces under the honest `1214` referee, and evaluates:
  - `1214_honest_clean` (0% swap)
  - `1017_full_swap_100pct` (100% 1017 served as 1214)
  - `1017_intermittent_50pct`, `1017_intermittent_25pct`, `1017_intermittent_10pct` (realistic partial-fleet routing!)
  - Exports 16-token dual-logprob spans for zero-shot `Axial2D v2` catch-rate & median-token evaluation!
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPTS_24 = [
    "Explain why B-tree indexes outperform hash indexes for range queries in relational databases.",
    "Derive the variance of the sample mean for n i.i.d. observations with finite variance sigma^2.",
    "Write a concise Python function to detect cycles in a directed graph using three-color DFS.",
    "Compare TCP Cubic and BBR congestion control algorithms under shallow vs deep router buffers.",
    "Explain the difference between linearizability and serializability with a concrete two-client example.",
    "Summarize how Multi-Head Latent Attention (MLA) compresses KV caches compared to Grouped-Query Attention.",
    "Prove that every finite integral domain is a field.",
    "Describe the mechanism of Raft leader election and how split votes are resolved.",
    "Explain why floating-point addition is not associative and give a concrete IEEE-754 example.",
    "Compare LSM-trees and B+ trees in terms of write amplification, read amplification, and space amplification.",
    "Describe how zero-knowledge SNARKs achieve succinct verification without revealing the witness.",
    "Explain the CAP theorem and how PACELC extends it to normal non-partitioned operation.",
    "Write a short explanation of why transformer positional encodings are required for sequence order.",
    "Contrast optimistic concurrency control with two-phase locking under high contention.",
    "Explain how Huffman coding constructs an optimal prefix-free binary code.",
    "Describe how modern branch predictors use global branch history tables to reduce pipeline stalls.",
    "Explain how CRDTs guarantee strong eventual consistency without distributed locks.",
    "Compare epoll edge-triggered and level-triggered modes in Linux network servers.",
    "Derive the expected number of probes in linear probing hash tables at load factor alpha.",
    "Explain why speculative execution enables Spectre-style microarchitectural side channels.",
    "Compare Reed-Solomon and fountain codes for distributed object storage durability.",
    "Describe how MVCC snapshot isolation avoids read-write locks and what write skew is.",
    "Explain the bias-variance decomposition of mean squared error in supervised learning.",
    "Summarize how QUIC eliminates head-of-line blocking across multiplexed streams compared to HTTP/2 over TCP.",
]


def _top20(sd: Any) -> List[List[float]]:
    if not sd:
        return []
    return sorted([[int(k), float(v.logprob)] for k, v in sd.items()], key=lambda x: -x[1])[:20]


def _wgap(prov_top: List[List[float]], ref_top: List[List[float]]) -> float:
    pm = {int(t): float(lp) for t, lp in prov_top}
    rm = {int(t): float(lp) for t, lp in ref_top}
    common = [t for t in rm if t in pm]
    if not common:
        return 0.0
    ws = [float(np.exp(rm[t])) for t in common]
    s = sum(ws)
    if s <= 1e-12:
        return 0.0
    return float(sum(w * abs(pm[t] - rm[t]) for w, t in zip(ws, common)) / s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-1017", default="/workspace/ds41-1017")
    ap.add_argument("--model-1214", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_cu_intermittent_1017_swap_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cu_spans_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_1214, trust_remote_code=True)
    prompt_strs = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in PROMPTS_24
    ]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=160, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # 1. Generate on 1017
    llm17 = LLM(
        model=args.model_1017,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    outs17 = llm17.generate(prompt_strs, sp_gen, use_tqdm=False)
    recs17 = [
        {
            "prompt_token_ids": list(o.prompt_token_ids),
            "token_ids": list(o.outputs[0].token_ids),
            "prov_lps": [_top20(sd) for sd in o.outputs[0].logprobs],
        }
        for o in outs17
    ]
    print(f"[Exp CU] Generated 1017 traces ({sum(len(r['token_ids']) for r in recs17)} tok) in {time.time()-t0:.1f}s", flush=True)
    del llm17
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load honest 1214 referee: generate clean 1214 traces + score BOTH 1214 & 1017!
    llm14 = LLM(
        model=args.model_1214,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    outs14 = llm14.generate(prompt_strs, sp_gen, use_tqdm=False)
    recs14 = [
        {
            "prompt_token_ids": list(o.prompt_token_ids),
            "token_ids": list(o.outputs[0].token_ids),
            "prov_lps": [_top20(sd) for sd in o.outputs[0].logprobs],
        }
        for o in outs14
    ]

    def _score_recs(recs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
        score_in = [{"prompt_token_ids": r["prompt_token_ids"] + r["token_ids"]} for r in recs]
        outs = llm14.generate(score_in, sp_score, use_tqdm=False)
        per_prompt_stats = []
        per_prompt_spans = []
        for r, o in zip(recs, outs):
            plps = o.prompt_logprobs
            start = len(r["prompt_token_ids"])
            regs, wgaps, ag1s, steps = [], [], [], []
            n_miss = 0
            for idx, tid in enumerate(r["token_ids"]):
                pos = start + idx
                if pos <= 0 or pos >= len(plps):
                    n_miss += 1
                    continue
                d = plps[pos]
                if not d or tid not in d:
                    n_miss += 1
                    continue
                ref_lp = float(d[tid].logprob)
                ref_top = _top20(d)
                reg = max(0.0, ref_top[0][1] - ref_lp)
                prov_top = r["prov_lps"][idx] if idx < len(r["prov_lps"]) else ref_top
                wg = _wgap(prov_top, ref_top)
                regs.append(reg)
                wgaps.append(wg)
                ag1s.append(1.0 if ref_top[0][0] == tid else 0.0)
                steps.append({
                    "chosen_id": int(tid),
                    "ref_lp": round(ref_lp, 5),
                    "prov_top20": prov_top,
                    "ref_top20": ref_top,
                })
            per_prompt_stats.append({
                "regs": regs, "wgaps": wgaps, "ag1s": ag1s, "n_miss": n_miss,
                "max_spike": max(regs) if regs else 0.0,
            })
            sps = [{"steps": steps[i:i + 16]} for i in range(0, len(steps) - 16 + 1, 16)]
            per_prompt_spans.append(sps)
        return per_prompt_stats, per_prompt_spans

    st14, sp14 = _score_recs(recs14)
    st17, sp17 = _score_recs(recs17)

    # Assemble realistic fleet-routing mixtures: 0%, 8.3% (2/24), 16.7% (4/24), 25% (6/24), 50% (12/24), 100% (24/24)
    mix_specs = [
        ("ckpt_1214_honest_0pct_swap", set()),
        ("ckpt_1017_swap_8pct_2of24", {0, 12}),
        ("ckpt_1017_swap_17pct_4of24", {0, 6, 12, 18}),
        ("ckpt_1017_swap_25pct_6of24", {0, 4, 8, 12, 16, 20}),
        ("ckpt_1017_swap_50pct_12of24", set(range(0, 24, 2))),
        ("ckpt_1017_swap_100pct_full", set(range(24))),
    ]

    regimes_out: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}
    for label, swap_idx in mix_specs:
        regs, wgaps, ag1s, maxes, spans = [], [], [], [], []
        n_miss = 0
        for i in range(24):
            src_st = st17[i] if i in swap_idx else st14[i]
            src_sp = sp17[i] if i in swap_idx else sp14[i]
            regs.extend(src_st["regs"])
            wgaps.extend(src_st["wgaps"])
            ag1s.extend(src_st["ag1s"])
            maxes.append(src_st["max_spike"])
            n_miss += src_st["n_miss"]
            spans.extend(src_sp)
        regimes_out[label] = {
            "swap_fraction": round(len(swap_idx) / 24.0, 4),
            "n_tokens": len(regs),
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs)), 5),
            "mean_wgap": round(float(np.mean(wgaps)), 5),
            "mean_ag1": round(float(np.mean(ag1s)), 4),
            "median_max_spike": round(float(np.median(maxes)), 3),
            "max_spike": round(float(np.max(maxes)), 3),
        }
        spans_by_regime[label] = spans
        s = regimes_out[label]
        print(
            f"  [MIX] {label:28s} | reg={s['mean_regret']:.5f} wgap={s['mean_wgap']:.5f} "
            f"ag1={s['mean_ag1']*100:5.2f}% medmax={s['median_max_spike']:5.2f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite113_exp_cu_intermittent_1017_swap",
        "gpu": "2x B200",
        "n_prompts": 24,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CU] Saved {args.out} + {args.spans_out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
