#!/usr/bin/env python3
"""Suite 102 Experiment O: First 510 GB Frontier Batch-Invariant Exact-Tier Benchmark
(VLLM_BATCH_INVARIANT=1 on 2x NVIDIA B200 SM100 TP2 & 4x NVIDIA H200 NVL SM90 TP4).

Tests:
  1. B=1 repeat determinism (does SM90 H200 drop from 0.500 -> 0.000000?)
  2. Full batch-size ladder: B=1 vs B in [2, 3, 4, 5, 7, 8, 12, 16] (does SM100 B200 kill the B=8 0.857-nat cliff?)
  3. Mixed-length continuous batching: 200-tok reply scored alone vs batched with 2k + 4.5k replies
  4. Long-context 22k repeatability (B=1 repeat) & B=2 batching
  5. Exact throughput & $/1M verified token tax vs Exp N non-batch-invariant baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple


def diff_stats(a: List[float], b: List[float]) -> dict:
    assert len(a) == len(b) and len(a) > 0
    ds = [abs(x - y) for x, y in zip(a, b)]
    ds_sorted = sorted(ds)
    p95 = ds_sorted[min(len(ds_sorted) - 1, int(0.95 * len(ds_sorted)))]
    exact0 = sum(1 for d in ds if d == 0.0) / len(ds)
    return {
        "n_tok": len(ds),
        "mean_abs_diff": round(statistics.mean(ds), 6),
        "p95_abs_diff": round(p95, 6),
        "max_abs_diff": round(max(ds), 6),
        "exact_zero_frac": round(exact0, 4),
    }


def extract_reply_lps(out, p_len: int, r_ids: List[int]) -> List[float]:
    plps = out.prompt_logprobs
    lps = []
    for i, tid in enumerate(r_ids):
        d = plps[p_len + i]
        assert d is not None and tid in d, f"Missing tid {tid} at pos {p_len+i}"
        lps.append(float(d[tid].logprob))
    return lps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hourly-usd", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    ap.add_argument("--max-model-len", type=int, default=28672)
    ap.add_argument("--batch-invariant", type=int, default=0, help="Set 1 to enable VLLM_BATCH_INVARIANT=1")
    args = ap.parse_args()

    # Must be set before importing vllm
    if args.batch_invariant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    else:
        os.environ.pop("VLLM_BATCH_INVARIANT", None)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t_load0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
    )
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f"[{args.tag}] Loaded VLLM_BATCH_INVARIANT=1 in {load_s}s", flush=True)

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)

    # Build deterministic prompts of lengths ~34, ~1900, ~4400, and ~22000 tokens
    base_short = "Explain the difference between a Merkle tree and a Verkle tree in crisp technical prose, covering proof sizes, polynomial commitments, and trade-offs."
    filler = "The quick brown fox jumps over the lazy dog while auditing distributed consensus logs at millisecond precision. "
    p_short_ids = tok.encode(base_short)
    p_2k_ids = tok.encode("Summarize key properties:\n" + filler * 92 + "\nProvide a crisp summary.")
    p_4k_ids = tok.encode("Analyze carefully:\n" + filler * 215 + "\nProvide a concise synthesis.")
    p_22k_ids = tok.encode("Read this log carefully:\n" + filler * 1075 + "\nSummarize the dominant theme.")

    # Generate one deterministic 160-token reply for each prompt (warmup + realistic target)
    gen_short = llm.generate([{"prompt_token_ids": p_short_ids}], sp_gen, use_tqdm=False)[0].outputs[0].token_ids
    gen_2k = llm.generate([{"prompt_token_ids": p_2k_ids}], sp_gen, use_tqdm=False)[0].outputs[0].token_ids
    gen_4k = llm.generate([{"prompt_token_ids": p_4k_ids}], sp_gen, use_tqdm=False)[0].outputs[0].token_ids
    gen_22k = llm.generate([{"prompt_token_ids": p_22k_ids}], sp_gen, use_tqdm=False)[0].outputs[0].token_ids

    r_short = list(gen_short)
    r_2k = list(gen_2k)
    r_4k = list(gen_4k)
    r_22k = list(gen_22k)

    full_short = p_short_ids + r_short
    full_2k = p_2k_ids + r_2k
    full_4k = p_4k_ids + r_4k
    full_22k = p_22k_ids + r_22k

    # Distinct padding items for B>1 batches (so batch items aren't identical clones!)
    alt_items = []
    for k in range(16):
        ap_ids = tok.encode(f"Probe #{k}: Write a technical note about topic {k * 37 + 11} and distributed storage systems." + f" Extra context {k}." * (k % 5))
        alt_items.append(ap_ids + r_short[: max(32, 160 - (k * 7) % 90)])

    # 1. Baseline B=1 & B=1 repeat on short
    out_b1_a = llm.generate([{"prompt_token_ids": full_short}], sp_score, use_tqdm=False)[0]
    lp_b1_a = extract_reply_lps(out_b1_a, len(p_short_ids), r_short)

    out_b1_b = llm.generate([{"prompt_token_ids": full_short}], sp_score, use_tqdm=False)[0]
    lp_b1_b = extract_reply_lps(out_b1_b, len(p_short_ids), r_short)

    batch_inv: Dict[str, dict] = {
        "b1_repeat_short": diff_stats(lp_b1_a, lp_b1_b),
    }
    print(f"[{args.tag}] b1_repeat_short: {batch_inv['b1_repeat_short']}", flush=True)

    # 2. Full batch-size ladder: B in [2, 3, 4, 5, 7, 8, 12, 16] with target at slot 0 AND slot B-1
    for bs in (2, 3, 4, 5, 7, 8, 12, 16):
        batch = [{"prompt_token_ids": full_short}] + [{"prompt_token_ids": alt_items[i]} for i in range(bs - 1)]
        outs = llm.generate(batch, sp_score, use_tqdm=False)
        lp_first = extract_reply_lps(outs[0], len(p_short_ids), r_short)
        batch_inv[f"b1_vs_b{bs}_slot0"] = diff_stats(lp_b1_a, lp_first)
        if bs in (3, 8, 16):
            # Also test target in the LAST slot of the batch!
            batch_last = [{"prompt_token_ids": alt_items[i]} for i in range(bs - 1)] + [{"prompt_token_ids": full_short}]
            outs_last = llm.generate(batch_last, sp_score, use_tqdm=False)
            lp_last = extract_reply_lps(outs_last[-1], len(p_short_ids), r_short)
            batch_inv[f"b1_vs_b{bs}_slotLast"] = diff_stats(lp_b1_a, lp_last)
        print(f"[{args.tag}] b1_vs_b{bs}: {batch_inv[f'b1_vs_b{bs}_slot0']}", flush=True)

    # 3. Mixed-length continuous batching: short (~200) batched with 2k + 4.5k!
    out_2k_b1 = llm.generate([{"prompt_token_ids": full_2k}], sp_score, use_tqdm=False)[0]
    lp_2k_b1 = extract_reply_lps(out_2k_b1, len(p_2k_ids), r_2k)
    mixed_outs = llm.generate(
        [
            {"prompt_token_ids": full_4k},
            {"prompt_token_ids": full_short},
            {"prompt_token_ids": full_2k},
        ],
        sp_score,
        use_tqdm=False,
    )
    lp_short_mixed = extract_reply_lps(mixed_outs[1], len(p_short_ids), r_short)
    lp_2k_mixed = extract_reply_lps(mixed_outs[2], len(p_2k_ids), r_2k)
    batch_inv["mixed_len_short_with_2k_4k"] = diff_stats(lp_b1_a, lp_short_mixed)
    batch_inv["mixed_len_2k_with_short_4k"] = diff_stats(lp_2k_b1, lp_2k_mixed)
    print(f"[{args.tag}] mixed_len_short: {batch_inv['mixed_len_short_with_2k_4k']}", flush=True)
    print(f"[{args.tag}] mixed_len_2k:    {batch_inv['mixed_len_2k_with_short_4k']}", flush=True)

    # 4. Long-context 22k repeatability & B=2 batching
    out_22k_a = llm.generate([{"prompt_token_ids": full_22k}], sp_score, use_tqdm=False)[0]
    lp_22k_a = extract_reply_lps(out_22k_a, len(p_22k_ids), r_22k)
    out_22k_b = llm.generate([{"prompt_token_ids": full_22k}], sp_score, use_tqdm=False)[0]
    lp_22k_b = extract_reply_lps(out_22k_b, len(p_22k_ids), r_22k)
    batch_inv["b1_repeat_22k"] = diff_stats(lp_22k_a, lp_22k_b)

    outs_22k_b2 = llm.generate(
        [{"prompt_token_ids": full_22k}, {"prompt_token_ids": full_short}],
        sp_score,
        use_tqdm=False,
    )
    lp_22k_b2 = extract_reply_lps(outs_22k_b2[0], len(p_22k_ids), r_22k)
    lp_short_with_22k = extract_reply_lps(outs_22k_b2[1], len(p_short_ids), r_short)
    batch_inv["b2_22k_with_short__22k"] = diff_stats(lp_22k_a, lp_22k_b2)
    batch_inv["b2_22k_with_short__short"] = diff_stats(lp_b1_a, lp_short_with_22k)
    print(f"[{args.tag}] 22k repeat: {batch_inv['b1_repeat_22k']} | 22k+short: {batch_inv['b2_22k_with_short__22k']}", flush=True)

    # 5. Exact throughput & $/1M verified token economics with VLLM_BATCH_INVARIANT=1
    econ: Dict[str, Dict[str, dict]] = {}
    workloads = [
        ("short_200tok", full_short, len(r_short), [1, 4, 8, 16]),
        ("medium_2ktok", full_2k, len(r_2k), [1, 8, 16]),
        ("long_22ktok", full_22k, len(r_22k), [1]),
    ]
    for wname, seq, rlen, bss in workloads:
        econ[wname] = {}
        for bs in bss:
            batch = [{"prompt_token_ids": seq} for _ in range(bs)]
            # 1 warmup + 3 timed runs
            _ = llm.generate(batch, sp_score, use_tqdm=False)
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                _ = llm.generate(batch, sp_score, use_tqdm=False)
                times.append(time.perf_counter() - t0)
            med_s = statistics.median(times)
            tot_tok = len(seq) * bs
            tok_s = tot_tok / med_s
            usd_per_s = args.hourly_usd / 3600.0
            usd_1m_100 = (usd_per_s / tok_s) * 1e6
            econ[wname][f"B{bs}"] = {
                "batch_size": bs,
                "total_tokens": tot_tok,
                "reply_tokens": rlen * bs,
                "latency_s": round(med_s, 4),
                "ms_per_reply": round(1000.0 * med_s / bs, 2),
                "tok_per_s": round(tok_s, 1),
                "replies_per_s": round(bs / med_s, 2),
                "usd_per_1m_tok_100pct": round(usd_1m_100, 4),
                "usd_per_1m_tok_5pct_spot": round(usd_1m_100 * 0.05, 5),
            }
            print(
                f"[{args.tag} BI=1] {wname:13s} B={bs:2d}: {econ[wname][f'B{bs}']['ms_per_reply']:6.1f} ms/rep | "
                f"{tok_s:8.1f} tok/s | 100%=${usd_1m_100:.4f}/M | 5%=${usd_1m_100*0.05:.5f}/M",
                flush=True,
            )

    res = {
        "experiment": "suite102_exp_o_batch_invariant_510gb",
        "tag": args.tag,
        "tp": args.tp,
        "hourly_usd": args.hourly_usd,
        "vllm_batch_invariant": bool(args.batch_invariant),
        "engine_load_s": load_s,
        "batch_invariance": batch_inv,
        "verification_economics": econ,
        "b1_short_reply_token_ids": r_short,
        "b1_short_logprobs": [round(x, 6) for x in lp_b1_a],
    }
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{args.tag}] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
