#!/usr/bin/env python3
"""Suite 105 Exp BB: Exact Zero-Noise `vllm#64584` Prefix-Cache SWA Bounded-Replay Scaling Curve
(4k -> 16k -> 32k -> 64k) on 2x NVIDIA B200 (SM100) with 3-Way Ablation!

Compares exact `r2` prompt_logprobs across [4k, 16k, 32k, 64k] under:
  (1) Hardened Referee (`enable_prefix_caching=False, swa_bounded_replay=False`) — ground truth + repeat check!
  (2) Default vLLM (`enable_prefix_caching=True, swa_bounded_replay=True`) — warm prefix hit AFTER `p_ids + r1`!
  (3) Ablation (`enable_prefix_caching=True, swa_bounded_replay=False`) — warm prefix hit with SWA replay disabled!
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


VOCAB = [
    "quartz", "nebula", "turbine", "meridian", "catalyst", "lattice", "obsidian", "veridian",
    "pendulum", "solstice", "capacitor", "isobar", "tachyon", "fresco", "almanac", "bastion",
    "caliper", "diode", "equinox", "filament", "glacier", "horizon", "isotope", "junction",
    "keystone", "labyrinth", "monolith", "nautilus", "oracle", "parallax", "quasar", "reactor",
]


def _make_case(tok: Any, target_k: int) -> tuple:
    rng = random.Random(10555 + target_k)
    n_lines = max(20, int(target_k * 1000 / 32))
    doc = "\n".join(
        f"[{i:05d}] Event {rng.randint(10000,99999)}: " + " ".join(rng.choice(VOCAB) for _ in range(14)) + "."
        for i in range(n_lines)
    )
    q = doc + "\n\nSummarize the archival status in two concise sentences."
    s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False)
    p_ids = tok.encode(s, add_special_tokens=False)
    # 160-token distinct replies so suffix spans across block boundaries cleanly
    r1 = tok.encode(
        "The telemetry archive shows all distributed storage clusters remained consistent during scrubbing, "
        "with balanced replication factors across east and west zones and zero checksum mismatches recorded "
        "across the entire inspection interval. All scheduled maintenance checkpoints completed on time without "
        "elevated latency, packet drops, or quorum degradation on any participating replica node.",
        add_special_tokens=False,
    )
    r2 = tok.encode(
        "Independent verification logs confirm every archival partition maintained full Merkle integrity "
        "throughout the verification cycle, with no silent bit flips, corrupted pages, or stalled compaction "
        "threads reported across the storage tier. Throughput and tail response times stayed well inside "
        "nominal operating envelopes from initial ingestion through final digest sign-off.",
        add_special_tokens=False,
    )
    return p_ids, r1, r2


def _extract_lps(out: Any, p_len: int, r2: List[int]) -> List[float]:
    res = []
    for pos, tid in enumerate(r2):
        d = out.prompt_logprobs[p_len + pos]
        res.append(float(d[tid].logprob) if (d and tid in d) else float("nan"))
    return res


def _run_mode(model: str, tp: int, enable_apc: bool, swa_replay: bool, cases: List[tuple]) -> Dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=model,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        kv_cache_dtype="fp8",
        max_model_len=73728,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=enable_apc,
        swa_bounded_replay=swa_replay,
        enforce_eager=True,
        language_model_only=True,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 1)
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=5)

    lps_by_k: Dict[str, List[float]] = {}
    rep_diff_by_k: Dict[str, Dict[str, Any]] = {}
    for k, p_ids, r1, r2 in cases:
        if enable_apc:
            # Prime prefix cache with p_ids + r1 FIRST, then score p_ids + r2 (warm prefix hit!)
            _ = llm.generate([{"prompt_token_ids": p_ids + r1}], sp, use_tqdm=False)[0]
            o_r2 = llm.generate([{"prompt_token_ids": p_ids + r2}], sp, use_tqdm=False)[0]
            lps_by_k[f"{k}k"] = _extract_lps(o_r2, len(p_ids), r2)
        else:
            o1 = llm.generate([{"prompt_token_ids": p_ids + r2}], sp, use_tqdm=False)[0]
            o2 = llm.generate([{"prompt_token_ids": p_ids + r2}], sp, use_tqdm=False)[0]
            v1 = _extract_lps(o1, len(p_ids), r2)
            v2 = _extract_lps(o2, len(p_ids), r2)
            diffs = [abs(a - b) for a, b in zip(v1, v2)]
            lps_by_k[f"{k}k"] = v1
            rep_diff_by_k[f"{k}k"] = {"mean": round(statistics.mean(diffs), 6), "max": round(max(diffs), 6)}
            print(f"  [BB truth {k:2d}k ({len(p_ids):5d}t)] self-repeat mean={statistics.mean(diffs):.6f} max={max(diffs):.6f}", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(3)
    return {"load_s": load_s, "lps": lps_by_k, "self_repeat": rep_diff_by_k}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cases = [(k, *_make_case(tok, k)) for k in [4, 16, 32, 64]]
    print("[Exp BB] Cases:", [(k, len(p), len(r2)) for k, p, _, r2 in cases], flush=True)

    truth = _run_mode(args.model, args.tp, enable_apc=False, swa_replay=False, cases=cases)
    buggy = _run_mode(args.model, args.tp, enable_apc=True, swa_replay=True, cases=cases)
    ablat = _run_mode(args.model, args.tp, enable_apc=True, swa_replay=False, cases=cases)

    summary: Dict[str, Any] = {}
    print("\n=== EXP BB: EXACT vllm#64584 4k->64k SCALING ON 2x B200 (SM100) ===")
    for mode_name, res in [("default_apc_on_swa_on", buggy), ("ablation_apc_on_swa_off", ablat)]:
        summary[mode_name] = {}
        for k, p_ids, _, r2 in cases:
            kk = f"{k}k"
            diffs = [abs(a - b) for a, b in zip(truth["lps"][kk], res["lps"][kk])]
            gt01 = sum(1 for x in diffs if x > 0.1)
            gt05 = sum(1 for x in diffs if x > 0.5)
            row = {
                "prompt_tokens": len(p_ids),
                "n_reply_tokens": len(diffs),
                "mean_abs_lp_diff": round(statistics.mean(diffs), 6),
                "max_abs_lp_diff": round(max(diffs), 6),
                "tokens_gt_0.1": f"{gt01}/{len(diffs)}",
                "tokens_gt_0.5": f"{gt05}/{len(diffs)}",
            }
            summary[mode_name][kk] = row
            print(
                f"  [{mode_name:24s} {kk:3s} ({len(p_ids):5d}t)] "
                f"mean|dlp|={row['mean_abs_lp_diff']:.6f} max|dlp|={row['max_abs_lp_diff']:.6f} "
                f">0.1:{row['tokens_gt_0.1']} >0.5:{row['tokens_gt_0.5']}",
                flush=True,
            )

    Path(args.out).write_text(json.dumps({
        "experiment": "suite105_exp_bb_vllm64584_b200_scaling",
        "gpu": "2x NVIDIA B200 (SM100)",
        "hardened_self_repeat": truth["self_repeat"],
        "modes": summary,
    }, indent=2) + "\n")
    print(f"[Exp BB] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
