#!/usr/bin/env python3
"""Suite 105 Exp AX-Diag: Pinpoint the exact root cause of 4k-100k repeat-scoring
non-determinism on 510 GB DeepSeek-V4.1 across 2x B200 (SM100) vs 4x H200 NVL (SM90)!

Isolates:
  1. Below vs Above `index_topk = 2048` threshold: lengths {512, 1500, 2500, 4096, 16384}
  2. Repetitive filler (near-tied DSA indexer scores) vs High-Entropy Diverse prose
  3. Back-to-back identical (A1 vs A2) vs Interleaved (A1 vs A3 after B)
  4. Default `enable_prefix_caching=True, swa_bounded_replay=True` vs Hardened `False, False`
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


VOCAB_WORDS = [
    "quartz", "nebula", "turbine", "meridian", "catalyst", "lattice", "obsidian", "veridian",
    "pendulum", "solstice", "capacitor", "isobar", "tachyon", "fresco", "almanac", "bastion",
    "caliper", "diode", "equinox", "filament", "glacier", "horizon", "isotope", "junction",
    "keystone", "labyrinth", "monolith", "nautilus", "oracle", "parallax", "quasar", "reactor",
    "spectrum", "tectonic", "umbrella", "vortex", "waypoint", "xenon", "yonder", "zenith",
    "amber", "basalt", "cipher", "delta", "ember", "fjord", "granite", "helium",
    "indigo", "jasper", "kelvin", "lumen", "magnet", "nickel", "opal", "prism",
    "quantum", "radium", "silica", "titan", "uranium", "vector", "wolfram", "yttrium",
]


def _make_case(tok: Any, target_tok: int, repetitive: bool) -> tuple:
    if repetitive:
        filler = (
            "Archival verification block: distributed hash ring consistency checks passed across "
            "all storage nodes with zero bit-rot anomalies detected during scheduled scrubbing. "
        )
        n_lines = max(8, int(target_tok / 32))
        doc = "\n".join(f"[{i:05d}] {filler}" for i in range(n_lines))
    else:
        rng = random.Random(10500 + target_tok)
        n_lines = max(8, int(target_tok / 28))
        lines = []
        for i in range(n_lines):
            ws = [rng.choice(VOCAB_WORDS) for _ in range(14)]
            lines.append(f"Record {i:05d} ({rng.randint(1000,9999)}): " + " ".join(ws) + ".")
        doc = "\n".join(lines)
    q = doc + "\n\nSummarize the archival status in two concise sentences."
    s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False)
    p_ids = tok.encode(s, add_special_tokens=False)
    r1 = tok.encode("All distributed hash ring consistency checks passed across storage nodes with zero bit-rot anomalies detected during scheduled scrubbing.", add_special_tokens=False)
    r2 = tok.encode("The archival verification logs confirm every storage node maintained hash ring consistency with no bit-rot errors observed during scrubbing.", add_special_tokens=False)
    return p_ids, r1, r2


def _diff_lps(o1: Any, o2: Any, p_len: int, r2: List[int]) -> Dict[str, Any]:
    diffs = []
    for pos, tid in enumerate(r2):
        idx = p_len + pos
        d1 = o1.prompt_logprobs[idx]
        d2 = o2.prompt_logprobs[idx]
        if d1 and d2 and tid in d1 and tid in d2:
            diffs.append(abs(float(d1[tid].logprob) - float(d2[tid].logprob)))
    return {
        "n": len(diffs),
        "mean": round(statistics.mean(diffs), 6) if diffs else 0.0,
        "max": round(max(diffs), 6) if diffs else 0.0,
        "gt01": sum(1 for x in diffs if x > 0.1),
    }


def _run_mode(model: str, tp: int, enable_apc: bool, swa_replay: bool, cases: List[tuple]) -> Dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=32768,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=enable_apc,
        swa_bounded_replay=swa_replay,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=5)
    res: Dict[str, Any] = {}
    for label, p_ids, r1, r2 in cases:
        # 1. Cold A1
        o_a1 = llm.generate([{"prompt_token_ids": p_ids + r2}], sp, use_tqdm=False)[0]
        # 2. Immediate repeat A2 (back-to-back identical!)
        o_a2 = llm.generate([{"prompt_token_ids": p_ids + r2}], sp, use_tqdm=False)[0]
        # 3. Interleaved B, then A3
        _ = llm.generate([{"prompt_token_ids": p_ids + r1}], sp, use_tqdm=False)[0]
        o_a3 = llm.generate([{"prompt_token_ids": p_ids + r2}], sp, use_tqdm=False)[0]

        d12 = _diff_lps(o_a1, o_a2, len(p_ids), r2)
        d13 = _diff_lps(o_a1, o_a3, len(p_ids), r2)
        res[label] = {"prompt_tokens": len(p_ids), "A1_vs_A2_back2back": d12, "A1_vs_A3_after_B": d13}
        print(
            f"  [apc={str(enable_apc):5s} {label:18s} ({len(p_ids):5d}t)] "
            f"A1vA2: mean={d12['mean']:.6f} max={d12['max']:.6f} | "
            f"A1vA3: mean={d13['mean']:.6f} max={d13['max']:.6f}",
            flush=True,
        )
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--gpu-tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cases = []
    for target in [512, 1500, 2500, 4096, 16384]:
        cases.append((f"rep_{target}", *_make_case(tok, target, repetitive=True)))
        cases.append((f"div_{target}", *_make_case(tok, target, repetitive=False)))

    hard = _run_mode(args.model, args.tp, enable_apc=False, swa_replay=False, cases=cases)
    apc = _run_mode(args.model, args.tp, enable_apc=True, swa_replay=True, cases=cases)

    Path(args.out).write_text(json.dumps({
        "experiment": "suite105_exp_ax_diag_determinism",
        "gpu_tag": args.gpu_tag,
        "tp": args.tp,
        "hardened_apc_false_swa_false": hard,
        "default_apc_true_swa_true": apc,
    }, indent=2) + "\n")
    print(f"[Exp AX-Diag {args.gpu_tag}] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
