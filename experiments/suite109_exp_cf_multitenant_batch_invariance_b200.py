#!/usr/bin/env python3
"""Suite 109 Exp CF: Production Multi-Tenant Batching Stress Test (B = 1 vs 4 vs 16 vs 64 Co-Tenants)
& Shared-Prefix Cache-Pollution Audit on 510 GB DeepSeek-V4.1-Flash-1214 (2x B200 SM100)!

Answers a critical production fairness question for real-world LLM verification:
  Could an HONEST datacenter host running 510 GB DeepSeek-V4.1 at heavy multi-tenant batch sizes
  (B = 1, 4, 16, 64 mixed with heterogeneous short & long co-tenant prompts of 50-1,500 tokens)
  accumulate enough Blackwell SM100 cuBLAS/FlashInfer split-K batching jitter to trigger a false
  positive on scalar regret, Wgap, or zero-shot Axial2D v2?!

In a single hardened 2x B200 boot (enable_prefix_caching=False, swa_bounded_replay=False,
logprobs_mode="raw_logprobs"):
  1. Generates 16 target probe prompts under:
     - `batch_B1` (serial batch size 1 — gold reference!)
     - `batch_B4` (4 concurrent requests)
     - `batch_B16` (16 concurrent requests)
     - `batch_B64_mixed_cotenants` (16 targets interleaved with 48 heterogeneous co-tenant prompts
       of varying lengths 64-1200 tokens!)
     - `batch_B16_rep2` (independent repeat at B=16 to measure run-to-run jitter)
  2. Scores EVERY batch regime with clean B=1 AND B=16 prefill referees (n_missing = 0), saving
     top-20 spans for zero-shot Axial2D v2 false-alarm verification!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

TARGET_PROMPTS = [
    "Explain why TCP uses a three-way handshake instead of a two-way handshake.",
    "Write a Python function to compute the longest increasing subsequence in O(n log n) time.",
    "Compare B-trees and LSM-trees for write-heavy storage workloads.",
    "Derive the closed-form formula for the sum of squares 1^2 + 2^2 + ... + n^2.",
    "Explain how Raft guarantees leader completeness during network partitions.",
    "Describe the difference between virtual memory page faults and TLB misses on x86-64.",
    "Summarize how ECDHE achieves forward secrecy in TLS 1.3.",
    "Give a concrete IEEE-754 example showing floating-point addition is not associative.",
    "Explain how concurrent garbage collectors use write barriers for tri-color invariants.",
    "Compare MVCC snapshot isolation and strict serializability with a write-skew example.",
    "Explain how dynamic programming solves the 0/1 knapsack problem in O(W) space.",
    "Explain how FlashAttention reduces HBM traffic using tiling and online softmax.",
    "Describe how consistent hashing with virtual nodes balances load in distributed caches.",
    "Explain the CAP theorem and why network partitions force a choice between C and A.",
    "Describe how branch prediction and speculative execution interact with Spectre attacks.",
    "Explain why SHA-256 uses a Merkle-Damgard construction and what length-extension attacks are.",
]


def _make_cotenant_prompts(n: int = 48) -> List[str]:
    out = []
    for i in range(n):
        rep = 2 + (i * 7) % 35  # heterogeneous lengths (~60 to ~1,200 tokens!)
        filler = " ".join(f"telemetry_node_{i:02d}_seq_{j:03d}_ok" for j in range(rep * 6))
        out.append(f"Summarize the following cluster status slice in two sentences: {filler}")
    return out


def _extract_gen_top20(out) -> List[List[Tuple[int, float]]]:
    res = []
    for sd in (out.logprobs or []):
        if not sd:
            res.append([])
            continue
        res.append(sorted(((int(tk), float(v.logprob)) for tk, v in sd.items()), key=lambda kv: kv[1], reverse=True)[:20])
    return res


def _score_against_ref(llm: LLM, pids_list: List[List[int]], gids_list: List[List[int]], ptops_list: List[List[List[Tuple[int, float]]]], serial_ref: bool = False) -> Tuple[Dict[str, Any], List[dict]]:
    seqs = [p + g for p, g in zip(pids_list, gids_list)]
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=20)
    if serial_ref:
        outs = [llm.generate([{"prompt_token_ids": s}], sp, use_tqdm=False)[0] for s in seqs]
    else:
        outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sp, use_tqdm=False)

    regs, wgaps, ag1s, pmaxs = [], [], [], []
    spans = []
    n_missing = 0
    for pi, (out, p_ids, g_ids, ptops) in enumerate(zip(outs, pids_list, gids_list, ptops_list)):
        plps = out.prompt_logprobs
        pm = 0.0
        buf = []
        for j, tid in enumerate(g_ids):
            pos = len(p_ids) + j
            if pos >= len(plps) or plps[pos] is None or tid not in plps[pos]:
                n_missing += 1
                continue
            d = plps[pos]
            clp = float(d[tid].logprob)
            rt20 = sorted(((int(tk), float(v.logprob)) for tk, v in d.items()), key=lambda kv: kv[1], reverse=True)[:20]
            top_id, top_lp = rt20[0]
            reg = max(0.0, top_lp - clp)
            regs.append(reg)
            ag1s.append(1.0 if top_id == tid else 0.0)
            if reg > pm:
                pm = reg

            pt20 = ptops[j][:20] if j < len(ptops) else []
            pmap = {tk: lp for tk, lp in pt20}
            wsum = dsum = 0.0
            pfloor = (pt20[-1][1] - 0.5) if pt20 else -20.0
            for tk, rlp in rt20:
                w = float(np.exp(rlp))
                wsum += w
                dsum += w * abs(pmap.get(tk, pfloor) - rlp)
            wgaps.append(dsum / max(wsum, 1e-12))

            buf.append({
                "chosen_id": int(tid),
                "ref_lp": round(clp, 5),
                "prov_top20": [[int(tk), round(float(lp), 5)] for tk, lp in pt20],
                "ref_top20": [[int(tk), round(float(lp), 5)] for tk, lp in rt20],
            })
            if len(buf) == 16:
                spans.append({"prompt_idx": pi, "steps": buf})
                buf = []
        pmaxs.append(pm)
    return {
        "n_tokens": len(regs),
        "n_missing": n_missing,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs)), 5) if regs else None,
        "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else None,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else None,
        "median_max_spike": round(float(np.median(pmaxs)), 3) if pmaxs else None,
        "max_spike": round(float(np.max(pmaxs)), 3) if pmaxs else None,
    }, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    target_pids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        for p in TARGET_PROMPTS
    ]
    cotenant_pids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        for p in _make_cotenant_prompts(48)
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kv_cache_dtype="fp8",
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CF] Loaded 510 GB 1214 in {load_s}s", flush=True)

    sp_gen = SamplingParams(max_tokens=128, temperature=0.0, logprobs=20)
    gens: Dict[str, Tuple[List[List[int]], List[List[List[Tuple[int, float]]]]]] = {}

    # 1. Serial B=1
    outs_b1 = [llm.generate([{"prompt_token_ids": p}], sp_gen, use_tqdm=False)[0] for p in target_pids]
    gens["batch_B1_serial"] = ([list(o.outputs[0].token_ids) for o in outs_b1], [_extract_gen_top20(o.outputs[0]) for o in outs_b1])
    print("  [GEN] batch_B1_serial done", flush=True)

    # 2. B=4 chunks
    outs_b4 = []
    for i in range(0, 16, 4):
        outs_b4.extend(llm.generate([{"prompt_token_ids": p} for p in target_pids[i:i+4]], sp_gen, use_tqdm=False))
    gens["batch_B4"] = ([list(o.outputs[0].token_ids) for o in outs_b4], [_extract_gen_top20(o.outputs[0]) for o in outs_b4])
    print("  [GEN] batch_B4 done", flush=True)

    # 3. B=16 all targets
    outs_b16 = llm.generate([{"prompt_token_ids": p} for p in target_pids], sp_gen, use_tqdm=False)
    gens["batch_B16"] = ([list(o.outputs[0].token_ids) for o in outs_b16], [_extract_gen_top20(o.outputs[0]) for o in outs_b16])
    print("  [GEN] batch_B16 done", flush=True)

    # 4. B=16 independent repeat
    outs_b16_r2 = llm.generate([{"prompt_token_ids": p} for p in target_pids], sp_gen, use_tqdm=False)
    gens["batch_B16_rep2"] = ([list(o.outputs[0].token_ids) for o in outs_b16_r2], [_extract_gen_top20(o.outputs[0]) for o in outs_b16_r2])
    print("  [GEN] batch_B16_rep2 done", flush=True)

    # 5. B=64 heterogeneous co-tenant mix (interleave 16 targets at positions 0, 4, 8, ..., 60 with 48 varied co-tenants!)
    mixed_64 = []
    target_positions = []
    ci = 0
    for ti in range(16):
        target_positions.append(len(mixed_64))
        mixed_64.append({"prompt_token_ids": target_pids[ti]})
        for _ in range(3):
            mixed_64.append({"prompt_token_ids": cotenant_pids[ci]})
            ci += 1
    outs_b64 = llm.generate(mixed_64, sp_gen, use_tqdm=False)
    outs_b64_targets = [outs_b64[pos] for pos in target_positions]
    gens["batch_B64_mixed_cotenants"] = ([list(o.outputs[0].token_ids) for o in outs_b64_targets], [_extract_gen_top20(o.outputs[0]) for o in outs_b64_targets])
    print("  [GEN] batch_B64_mixed_cotenants done", flush=True)

    # Score all 5 regimes against BOTH B=16 batched referee AND B=1 serial referee!
    results, spans_by_regime = {}, {}
    b1_gids = gens["batch_B1_serial"][0]
    for name, (gids, ptops) in gens.items():
        sc_b16, sps = _score_against_ref(llm, target_pids, gids, ptops, serial_ref=False)
        sc_b1, _ = _score_against_ref(llm, target_pids, gids, ptops, serial_ref=True)
        exact_match_vs_b1 = sum(1 for a, b in zip(gids, b1_gids) if a == b)
        tok_match_vs_b1 = float(np.mean([1.0 if x == y else 0.0 for a, b in zip(gids, b1_gids) for x, y in zip(a, b)]))
        results[name] = {
            "exact_reply_match_vs_B1": f"{exact_match_vs_b1}/16",
            "token_match_vs_B1": round(tok_match_vs_b1, 4),
            "scored_by_B16_ref": sc_b16,
            "scored_by_B1_serial_ref": sc_b1,
        }
        spans_by_regime[name] = sps
        print(f"  [SCORE] {name:26s} | exactB1={exact_match_vs_b1:2d}/16 | reg(B16)={sc_b16['mean_regret']:.5f} wgap={sc_b16['mean_wgap']:.5f} | reg(B1)={sc_b1['mean_regret']:.5f}", flush=True)

    payload = {
        "experiment": "suite109_exp_cf_multitenant_batch_invariance_b200",
        "gpu": "2x NVIDIA B200 (SM100)",
        "n_target_prompts": len(TARGET_PROMPTS),
        "n_cotenant_prompts": len(cotenant_pids),
        "max_tokens": 128,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": "suite109_exp_cf_spans", "spans_by_regime": spans_by_regime}))
    print(f"[Exp CF] Wrote {args.out_json} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
