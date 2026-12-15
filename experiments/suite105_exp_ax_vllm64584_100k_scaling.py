#!/usr/bin/env python3
"""Suite 105 Exp AX: vllm#64584 Prefix-Cache SWA Bounded-Replay Corruption Scaling Curve
from 4k -> 16k -> 32k -> 64k -> 100k Tokens on 510 GB DeepSeek-V4.1 (4x H200 NVL)!

Compares cold-prefill vs warm-prefix-cache logprobs across sequence lengths [4k, 16k, 32k, 64k, 100k]
under:
  (A) Default vLLM (`enable_prefix_caching=True, swa_bounded_replay=True`)
  (B) Hardened Referee (`enable_prefix_caching=False, swa_bounded_replay=False`)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


def _make_prompt_and_suffix(tok: Any, target_k: int) -> tuple:
    filler = (
        "Archival verification block: distributed hash ring consistency checks passed across "
        "all storage nodes with zero bit-rot anomalies detected during scheduled scrubbing. "
    )
    n_lines = max(20, int(target_k * 1000 / 32))
    doc = "\n".join(f"[{i:05d}] {filler}" for i in range(n_lines))
    q = doc + "\n\nSummarize the archival status in two concise sentences."
    s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False)
    if s.endswith("<think>\n"):
        s = s + "</think>\n"
    p_ids = tok.encode(s, add_special_tokens=False)
    # Two distinct completions sharing the EXACT same 4k-100k prompt prefix!
    r1 = tok.encode("All distributed hash ring consistency checks passed across storage nodes with zero bit-rot anomalies detected during scheduled scrubbing.", add_special_tokens=False)
    r2 = tok.encode("The archival verification logs confirm every storage node maintained hash ring consistency with no bit-rot errors observed during scrubbing.", add_special_tokens=False)
    return p_ids, r1, r2


def _eval_mode(model: str, tp: int, enable_apc: bool, swa_replay: bool, cases: List[tuple]) -> Dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=model,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=114688,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=enable_apc,
        swa_bounded_replay=swa_replay,
        logprobs_mode="raw_logprobs",
    )
    load_s = round(time.perf_counter() - t0, 2)
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=5)

    out: Dict[str, Any] = {"load_s": load_s, "lengths": {}}
    for k, p_ids, r1, r2 in cases:
        # Cold score of r2 alone (after dummy flush? No, score r2 cold FIRST by using distinct prefix?
        # Even cleaner: score r1 FIRST (warms prefix cache for p_ids), then score r2 (HITS prefix cache!).
        # Compare r2 warm vs r2 cold (from hardened or fresh prefix)!)
        # Actually: score r2_cold on p_ids_A (unique copy A), and score r1 then r2_warm on p_ids_B (identical tokens except 1st token? No, exact same p_ids!):
        # Wait: score (p_ids + r2) as request 1 (cold!) -> then score (p_ids + r1) then (p_ids + r2) again (warm cache hit!) -> direct cold-vs-warm diff on IDENTICAL tokens!
        o_cold = llm.generate([{"prompt_token_ids": p_ids + r2}], sp, use_tqdm=False)[0]
        _ = llm.generate([{"prompt_token_ids": p_ids + r1}], sp, use_tqdm=False)[0]
        o_warm = llm.generate([{"prompt_token_ids": p_ids + r2}], sp, use_tqdm=False)[0]

        p_len = len(p_ids)
        diffs = []
        for pos, tid in enumerate(r2):
            idx = p_len + pos
            dc = o_cold.prompt_logprobs[idx]
            dw = o_warm.prompt_logprobs[idx]
            if dc and dw and tid in dc and tid in dw:
                diffs.append(abs(float(dc[tid].logprob) - float(dw[tid].logprob)))
        mean_d = statistics.mean(diffs) if diffs else 0.0
        max_d = max(diffs) if diffs else 0.0
        gt01 = sum(1 for x in diffs if x > 0.1)
        gt05 = sum(1 for x in diffs if x > 0.5)
        out["lengths"][f"{k}k"] = {
            "prompt_tokens": len(p_ids),
            "n_reply_tokens": len(diffs),
            "mean_abs_lp_diff": round(mean_d, 6),
            "max_abs_lp_diff": round(max_d, 6),
            "tokens_gt_0.1": f"{gt01}/{len(diffs)}",
            "tokens_gt_0.5": f"{gt05}/{len(diffs)}",
        }
        print(f"  [AX apc={str(enable_apc):5s} {k:3d}k ({len(p_ids):6d} tok)] mean|dlp|={mean_d:.6f} max|dlp|={max_d:.6f} >0.1:{gt01}/{len(diffs)} >0.5:{gt05}/{len(diffs)}", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cases = [(k, *_make_prompt_and_suffix(tok, k)) for k in [4, 16, 32, 64, 100]]
    print("[Exp AX] Prepared 4k..100k cases:", [(k, len(p)) for k, p, _, _ in cases], flush=True)

    buggy = _eval_mode(args.model, args.tp, enable_apc=True, swa_replay=True, cases=cases)
    hardened = _eval_mode(args.model, args.tp, enable_apc=False, swa_replay=False, cases=cases)

    Path(args.out).write_text(json.dumps({
        "experiment": "suite105_exp_ax_vllm64584_100k_scaling",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "default_vllm_apc_on_swa_replay_on": buggy,
        "hardened_referee_apc_off_swa_replay_off": hardened,
    }, indent=2) + "\n")
    print(f"[Exp AX] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
