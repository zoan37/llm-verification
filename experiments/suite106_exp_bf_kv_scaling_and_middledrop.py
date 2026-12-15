#!/usr/bin/env python3
"""Suite 106 Exp BF: 4k -> 64k BF16-KV vs FP8-KV Precision Drift Scaling &
Stealth Sink+Recent Middle-Drop Context Eviction Audit on 4x H200 NVL (510 GB).

Answers two frontier long-context verification questions on DeepSeek-V4.1-Flash-1214 (575 GB HBM3e):
  Part 1 (KV-Cache Precision Scaling, 4k -> 64k):
    Does FP8 KV-cache quantization (`kv_cache_dtype="fp8"`) stay inside the honest noise floor
    all the way to 64k tokens, or does KV quantization error compound with context length?
    Compares BF16-KV (`auto`) self-repeat baseline vs FP8-KV (`fp8`) generation scored by a
    clean BF16-KV referee across 4k, 16k, 32k, and 64k needle-in-a-haystack prompts (n=4/length).
  Part 2 (Stealth Sink+Recent / StreamingLLM Middle-Drop Fraud at 32k & 64k):
    What if a cost-cutting host does NOT hard-truncate the tail (like Exp AT's 32k cap),
    but silently drops the middle of the context (keeping first 4k sink tokens + last 4k recent tokens,
    saving 75%-87.5% KV/attention FLOPs) on BOTH:
      (a) needle-in-middle prompts (needle placed at 50% depth inside dropped middle), and
      (b) NO-needle open synthesis prompts referencing earlier technical facts?
    Measures whether single-pass 510 GB BF16-KV referee scoring detects middle-drop fraud
    and compares its regret/spike signature against honest BF16-KV and honest FP8-KV.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


NEEDLES: List[Tuple[str, str, str]] = [
    ("bf_n0", "The emergency telemetry cipher recorded at Station Meridian-7 is COBALT-8492-LYRA.", "What is the exact emergency telemetry cipher recorded at Station Meridian-7? Reply in one concise sentence."),
    ("bf_n1", "During the 2024 caldera survey, borehole K-19 measured a peak thermal gradient of 417.6 Kelvin per kilometer.", "What peak thermal gradient was measured in borehole K-19 during the 2024 caldera survey? Reply in one concise sentence."),
    ("bf_n2", "The archival maritime ledger lists vessel MV-Aurelia departing Reykjavik with cargo manifest code VORTEX-3319.", "What cargo manifest code is listed for vessel MV-Aurelia departing Reykjavik? Reply in one concise sentence."),
    ("bf_n3", "In appendix section 9.4, the backup orbital relay frequency is assigned to 14.8275 GHz on transponder Delta-Four.", "What backup orbital relay frequency and transponder are assigned in appendix section 9.4? Reply in one concise sentence."),
]

NEEDLE_ANSWERS: List[str] = ["COBALT-8492-LYRA", "417.6", "VORTEX-3319", "14.8275"]

# Non-needle prompts where the prompt asks for a structured summary referencing themes distributed across context
SYNTH_FACTS: List[Tuple[str, str, str]] = [
    ("bf_s0", "Project Helios allocated $18.4M to superconducting cryostats, $7.2M to optical interconnects, and $4.9M to radiation-hardened FPGAs.", "Summarize the budget breakdown of Project Helios and note which subsystem received the largest share in 3 concise sentences."),
    ("bf_s1", "The Alpine rail corridor operates three freight classes: Class-A perishable express (140 km/h), Class-B intermodal (110 km/h), and Class-C bulk ore (80 km/h).", "Compare the three freight classes on the Alpine rail corridor and their operating speeds in 3 concise sentences."),
    ("bf_s2", "Observatory protocol Sigma requires three calibration stages: dark-frame subtraction at 12K, flat-field tungsten sweep, and thorium-argon wavelength locking.", "Explain the three calibration stages required by Observatory protocol Sigma in 3 concise sentences."),
    ("bf_s3", "Bioreactor run R-402 shifted from batch mode to perfusion at hour 36, raising viable cell density from 4.2M/mL to 28.5M/mL under dissolved oxygen 42%.", "Describe the mode transition and key operating metrics of Bioreactor run R-402 in 3 concise sentences."),
]

SYNTH_KEYS: List[str] = ["18.4", "140", "thorium-argon", "28.5"]


def _filler_block(idx: int) -> str:
    return (
        f"[Log Segment {idx:04d}] Regional environmental monitoring station {idx % 97:02d} reported nominal atmospheric "
        f"pressure of {1008 + (idx % 19)}.{(idx * 7) % 10} hPa, wind bearing {(idx * 37) % 360} degrees, "
        f"sensor calibration drift within tolerance band +/-0.0{(idx % 8) + 1}%, and scheduled telemetry checksum "
        f"status OK across all redundant fiber uplinks.\n"
    )


def _build_prompt(tok: Any, target_k: int, fact_sentence: str, question: str, depth_frac: float = 0.50) -> Tuple[List[int], List[int]]:
    """Build exact-length prompt (`target_k * 1024` tokens) with fact placed at `depth_frac`,
    and ALSO return the stealth middle-drop version keeping first 4096 sink + last 4096 recent tokens."""
    target_tok = target_k * 1024
    # Calibrate filler count (~58 tokens per block) so 64k lands right around ~65k tokens
    n_blocks = max(10, int(target_tok / 58))
    ins_at = int(n_blocks * depth_frac)
    chunks = []
    for i in range(n_blocks):
        if i == ins_at:
            chunks.append(f"\n[CRITICAL RECORD] {fact_sentence}\n")
        chunks.append(_filler_block(i))
    body = "".join(chunks) + f"\n\nQuestion: {question}"
    full_str = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True, thinking=False)
    full_ids = tok.encode(full_str, add_special_tokens=False)

    # Stealth sink+recent middle-drop (4k sink + 4k recent)
    if len(full_ids) > 8192:
        mid_drop_ids = full_ids[:4096] + full_ids[-4096:]
    else:
        mid_drop_ids = list(full_ids)
    return full_ids, mid_drop_ids


def _score_completions(
    llm: Any,
    SamplingParams: Any,
    full_prompt_ids_list: List[List[int]],
    gen_token_ids_list: List[List[int]],
    gen_texts: List[str],
    expected_substrings: List[str],
) -> Dict[str, Any]:
    """Score generated completions against full prompt using clean BF16-KV referee."""
    t0 = time.perf_counter()
    inputs = [{"prompt_token_ids": p + g} for p, g in zip(full_prompt_ids_list, gen_token_ids_list)]
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    outs = llm.generate(inputs, sp, use_tqdm=False)
    score_s = time.perf_counter() - t0

    all_regs: List[float] = []
    prompt_max_regs: List[float] = []
    ag1_hits = 0
    n_tok = 0
    acc_hits = 0

    for p_ids, g_ids, g_txt, ans, out in zip(full_prompt_ids_list, gen_token_ids_list, gen_texts, expected_substrings, outs):
        if ans.lower() in g_txt.lower():
            acc_hits += 1
        plps = out.prompt_logprobs
        plen = len(p_ids)
        p_regs: List[float] = []
        for i, tid in enumerate(g_ids):
            pos = plen + i
            if pos >= len(plps) or plps[pos] is None:
                continue
            d = plps[pos]
            best_tid, best_lp = max(((int(k), float(v.logprob)) for k, v in d.items()), key=lambda kv: kv[1])
            chosen_lp = float(d[tid].logprob) if tid in d else best_lp - 10.0
            reg = max(0.0, best_lp - chosen_lp)
            all_regs.append(reg)
            p_regs.append(reg)
            if tid == best_tid:
                ag1_hits += 1
            n_tok += 1
        prompt_max_regs.append(max(p_regs) if p_regs else 0.0)

    return {
        "n_prompts": len(full_prompt_ids_list),
        "mean_prompt_tokens": round(statistics.mean(len(p) for p in full_prompt_ids_list), 1),
        "n_scored_tokens": n_tok,
        "accuracy": f"{acc_hits}/{len(full_prompt_ids_list)}",
        "mean_regret": round(statistics.mean(all_regs), 5) if all_regs else None,
        "mean_ag1": round(ag1_hits / max(n_tok, 1), 4),
        "median_max_spike": round(statistics.median(prompt_max_regs), 3) if prompt_max_regs else 0.0,
        "max_spike": round(max(prompt_max_regs), 3) if prompt_max_regs else 0.0,
        "score_s": round(score_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=72)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    lengths = [4, 16, 32, 64]

    # Pre-build all prompts (needle at 50% depth + synthesis at 50% depth)
    needle_prompts: Dict[int, Tuple[List[List[int]], List[List[int]]]] = {}
    for k in lengths:
        fulls, drops = [], []
        for _, fact, q in NEEDLES:
            f_ids, d_ids = _build_prompt(tok, k, fact, q, depth_frac=0.50)
            fulls.append(f_ids)
            drops.append(d_ids)
        needle_prompts[k] = (fulls, drops)

    synth_prompts: Dict[int, Tuple[List[List[int]], List[List[int]]]] = {}
    for k in (32, 64):
        fulls, drops = [], []
        for _, fact, q in SYNTH_FACTS:
            f_ids, d_ids = _build_prompt(tok, k, fact, q, depth_frac=0.50)
            fulls.append(f_ids)
            drops.append(d_ids)
        synth_prompts[k] = (fulls, drops)

    # Phase 1: Generate with FP8 KV-cache across 4k, 16k, 32k, 64k!
    t0 = time.perf_counter()
    print("[Exp BF] Phase 1: Loading 510 GB 1214 with kv_cache_dtype='fp8' on 4x H200 NVL...", flush=True)
    llm_fp8 = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=73728,
        kv_cache_dtype="fp8",
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
    )
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    fp8_gens: Dict[int, Tuple[List[List[int]], List[str], float]] = {}
    for k in lengths:
        fulls, _ = needle_prompts[k]
        tg0 = time.perf_counter()
        outs = llm_fp8.generate([{"prompt_token_ids": p} for p in fulls], sp_gen, use_tqdm=False)
        gs = time.perf_counter() - tg0
        fp8_gens[k] = ([list(o.outputs[0].token_ids) for o in outs], [o.outputs[0].text for o in outs], gs)
        print(f"  [FP8-KV GEN] {k:2d}k | gen_s={gs:.2f}s | mean_ptok={statistics.mean(len(p) for p in fulls):.0f}", flush=True)

    del llm_fp8
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(3)

    # Phase 2: Load clean BF16-KV (`auto`) referee on 4x H200 NVL (575 GB HBM3e fits 73k BF16 KV cleanly!)
    print("[Exp BF] Phase 2: Loading 510 GB 1214 with clean BF16 KV (`auto`) on 4x H200 NVL...", flush=True)
    llm_bf16 = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=73728,
        kv_cache_dtype="auto",
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
    )

    bf16_honest: Dict[str, Any] = {}
    fp8_vs_bf16: Dict[str, Any] = {}
    middledrop_needle: Dict[str, Any] = {}
    middledrop_synth: Dict[str, Any] = {}

    for k in lengths:
        fulls, drops = needle_prompts[k]
        # Honest BF16-KV generate & score (measures exact SM90 self-repeat jitter floor at each length!)
        tg0 = time.perf_counter()
        outs_b = llm_bf16.generate([{"prompt_token_ids": p} for p in fulls], sp_gen, use_tqdm=False)
        gs_b = time.perf_counter() - tg0
        b_ids = [list(o.outputs[0].token_ids) for o in outs_b]
        b_txt = [o.outputs[0].text for o in outs_b]
        r_bf16 = _score_completions(llm_bf16, SamplingParams, fulls, b_ids, b_txt, NEEDLE_ANSWERS)
        r_bf16["gen_s"] = round(gs_b, 2)
        bf16_honest[f"{k}k"] = r_bf16

        # Score Phase 1 FP8-KV completions against clean BF16-KV referee!
        f_ids, f_txt, gs_f = fp8_gens[k]
        r_fp8 = _score_completions(llm_bf16, SamplingParams, fulls, f_ids, f_txt, NEEDLE_ANSWERS)
        r_fp8["gen_s"] = round(gs_f, 2)
        fp8_vs_bf16[f"{k}k"] = r_fp8

        print(
            f"  [KV {k:2d}k] BF16 self: acc={r_bf16['accuracy']} reg={r_bf16['mean_regret']:.5f} max={r_bf16['max_spike']:.2f} | "
            f"FP8->BF16: acc={r_fp8['accuracy']} reg={r_fp8['mean_regret']:.5f} max={r_fp8['max_spike']:.2f}",
            flush=True,
        )

        # Stealth Sink+Recent Middle-Drop fraud on 32k & 64k!
        if k in (32, 64):
            outs_md = llm_bf16.generate([{"prompt_token_ids": p} for p in drops], sp_gen, use_tqdm=False)
            md_ids = [list(o.outputs[0].token_ids) for o in outs_md]
            md_txt = [o.outputs[0].text for o in outs_md]
            r_md = _score_completions(llm_bf16, SamplingParams, fulls, md_ids, md_txt, NEEDLE_ANSWERS)
            r_md["dropped_to_tokens"] = round(statistics.mean(len(p) for p in drops), 1)
            middledrop_needle[f"middledrop_4k4k_on_{k}k"] = r_md
            print(
                f"  [MID-DROP NEEDLE {k}k] acc={r_md['accuracy']} reg={r_md['mean_regret']:.5f} "
                f"med_max={r_md['median_max_spike']:.2f} max={r_md['max_spike']:.2f}",
                flush=True,
            )

    # Also test stealth middle-drop on non-needle 3-sentence synthesis prompts (32k & 64k) + honest BF16 control!
    for k in (32, 64):
        fulls, drops = synth_prompts[k]
        outs_hon = llm_bf16.generate([{"prompt_token_ids": p} for p in fulls], sp_gen, use_tqdm=False)
        r_shon = _score_completions(
            llm_bf16, SamplingParams, fulls,
            [list(o.outputs[0].token_ids) for o in outs_hon],
            [o.outputs[0].text for o in outs_hon],
            SYNTH_KEYS,
        )
        outs_md = llm_bf16.generate([{"prompt_token_ids": p} for p in drops], sp_gen, use_tqdm=False)
        r_smd = _score_completions(
            llm_bf16, SamplingParams, fulls,
            [list(o.outputs[0].token_ids) for o in outs_md],
            [o.outputs[0].text for o in outs_md],
            SYNTH_KEYS,
        )
        r_smd["dropped_to_tokens"] = round(statistics.mean(len(p) for p in drops), 1)
        middledrop_synth[f"honest_synth_{k}k"] = r_shon
        middledrop_synth[f"middledrop_synth_{k}k"] = r_smd
        print(
            f"  [SYNTH {k}k] honest: acc={r_shon['accuracy']} reg={r_shon['mean_regret']:.5f} | "
            f"mid-drop: acc={r_smd['accuracy']} reg={r_smd['mean_regret']:.5f} max={r_smd['max_spike']:.2f}",
            flush=True,
        )

    out = {
        "experiment": "suite106_exp_bf_kv_scaling_and_middledrop",
        "gpu": "4x NVIDIA H200 NVL (SM90, 575 GB HBM3e)",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "bf16_kv_honest_self": bf16_honest,
        "fp8_kv_scored_by_bf16": fp8_vs_bf16,
        "stealth_middledrop_needle": middledrop_needle,
        "stealth_middledrop_synthesis": middledrop_synth,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\n[Exp BF] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
