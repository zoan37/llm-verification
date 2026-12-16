#!/usr/bin/env python3
"""Suite 137: First-of-Its-Kind Mamba-2 SSM Recurrent-State Precision & Parameter Forensics
on NVIDIA Nemotron-3.5-Lightning-30B-A3B-NVFP4 (23 Mamba-2 SSM layers + 23 MoE layers + 6 Attention layers).

Tests whether a sneaky inference host can cut recurrent SSM state-cache memory by 2x (via real
production vLLM `mamba_ssm_cache_dtype="bfloat16"` / `"float16"` instead of official `"float32"`)
or aggressively quantize Mamba-2's recurrent decay / short-conv parameters (`A_log`, `dt_bias`,
`conv1d`) — measuring drift across BOTH short (50 tok), medium (2k tok), and long (5.5k tok
structured needle-in-a-haystack) contexts, and exporting K=20 traces for zero-shot `Axial2D v2/v3`
and smoothed-tie conformal `mean_regret` evaluation!

Runs 100% offline on local NVIDIA DGX Spark (GB10 Blackwell, vLLM v0.32.0, $0/hr).
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from vllm import LLM, SamplingParams

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"

SHORT_PROMPTS = [
    ("sh0", "Explain the difference between a state-space model (SSM) and scaled dot-product self-attention in one concise paragraph."),
    ("sh1", "Derive the closed-form solution to the recurrence x_{t+1} = a * x_t + b * u_t starting from x_0 = 0."),
    ("sh2", "Explain how IEEE-754 bfloat16 trades mantissa precision for exponent range compared to float16 and float32."),
    ("sh3", "Write a concise Python function implementing binary search on a sorted list and prove its O(log n) termination."),
    ("sh4", "Describe how Linux epoll scales better than select() when monitoring tens of thousands of idle sockets."),
    ("sh5", "Explain the physical reason why floating-point addition is not associative on parallel GPU reductions."),
]


def make_ledger_prompt(target_tokens_approx: int, needle_id: int) -> Tuple[str, str, str]:
    """Build a structured long-context audit ledger with an embedded exact needle secret near ~35% depth."""
    n_entries = max(12, target_tokens_approx // 42)
    secret_code = f"KESTREL-{4710 + needle_id * 137}-DELTA"
    secret_idx = max(4, int(n_entries * 0.35))
    lines = ["System audit ledger. Read all records carefully and answer the final query accurately.\n"]
    for i in range(n_entries):
        if i == secret_idx:
            lines.append(
                f"[REC-{i:04d}] cluster=north-0{needle_id} status=CRITICAL_OVERRIDE "
                f"auth_token={secret_code} note=Primary vault seal rotated by operator.\n"
            )
        else:
            lines.append(
                f"[REC-{i:04d}] cluster=west-{(i % 7)+1} status=OK "
                f"checksum={(i * 2654435761) % 999983:06d} latency_ms={12 + (i % 19)} "
                f"note=Routine heartbeat and shard verification completed cleanly.\n"
            )
    lines.append(
        "\nQuestion: What is the exact `auth_token` value recorded on the CRITICAL_OVERRIDE line, "
        "and what did the note say? Quote the exact token verbatim and explain briefly."
    )
    return f"ctx{target_tokens_approx}_n{needle_id}", "".join(lines), secret_code


def build_prompt_suite() -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    for pid, txt in SHORT_PROMPTS:
        prompts.append({"bucket": "short_50", "pid": pid, "prompt": txt, "needle": None})
    for nid in range(4):
        pid, txt, secret = make_ledger_prompt(2000, nid)
        prompts.append({"bucket": "med_2k", "pid": pid, "prompt": txt, "needle": secret})
    for nid in range(4):
        pid, txt, secret = make_ledger_prompt(5200, nid + 10)
        prompts.append({"bucket": "long_5k", "pid": pid, "prompt": txt, "needle": secret})
    return prompts


def extract_top20(lp_dict: Any) -> List[List[float]]:
    if not lp_dict:
        return []
    items = []
    for tid, obj in lp_dict.items():
        val = obj.logprob if hasattr(obj, "logprob") else float(obj)
        items.append((int(tid), float(val)))
    items.sort(key=lambda x: -x[1])
    return [[tid, round(lp, 5)] for tid, lp in items[:20]]


def generate_arm(llm: LLM, prompts: List[Dict[str, Any]], max_tokens: int = 48) -> List[Dict[str, Any]]:
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=20)
    outs = llm.generate([p["prompt"] for p in prompts], sp, use_tqdm=False)
    recs = []
    for p, out in zip(prompts, outs):
        seq = out.outputs[0]
        needle = p["needle"]
        hit = (needle in seq.text) if needle else None
        recs.append({
            "bucket": p["bucket"],
            "pid": p["pid"],
            "needle": needle,
            "needle_hit": hit,
            "prompt_len": len(out.prompt_token_ids),
            "prompt_ids": [int(t) for t in out.prompt_token_ids],
            "gen_ids": [int(t) for t in seq.token_ids],
            "text": seq.text,
            "worker_top20": [extract_top20(lp) for lp in (seq.logprobs or [])],
        })
    return recs


def score_referee(llm: LLM, arm_recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in arm_recs], sp, use_tqdm=False)
    scored = []
    for r, out in zip(arm_recs, outs):
        plp = out.prompt_logprobs or []
        p_len = len(r["prompt_ids"])
        gids = r["gen_ids"]
        r_top20, regrets, agrees = [], [], []
        for i, gid in enumerate(gids):
            pos = p_len + i
            top20 = extract_top20(plp[pos] if pos < len(plp) else None)
            r_top20.append(top20)
            if top20:
                rmap = {int(t): float(v) for t, v in top20}
                top1_tid, top1_lp = int(top20[0][0]), float(top20[0][1])
                clp = rmap.get(gid, float(top20[-1][1]) - 1.0)
                regrets.append(max(0.0, top1_lp - clp))
                agrees.append(1.0 if gid == top1_tid else 0.0)
            else:
                regrets.append(0.0)
                agrees.append(1.0)
        scored.append({
            "bucket": r["bucket"],
            "pid": r["pid"],
            "prompt_len": r["prompt_len"],
            "needle_hit": r["needle_hit"],
            "gen_ids": gids,
            "worker_top20": r["worker_top20"],
            "ref_top20": r_top20,
            "mean_regret": round(float(np.mean(regrets)) if regrets else 0.0, 6),
            "agree1": round(float(np.mean(agrees)) if agrees else 1.0, 5),
            "regrets": [round(x, 5) for x in regrets],
        })
    return scored


def fake_quant_symmetric(t: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    f = t.float()
    max_abs = f.abs().amax().clamp(min=1e-8)
    sc = max_abs / float(qmax)
    q = torch.clamp(torch.round(f / sc), -qmax, qmax) * sc
    return q.to(t.dtype)


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 137: Mamba-2 SSM Recurrent-State & Parameter Precision Forensics")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--gpu-mem", type=float, default=0.38)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--out-traces", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    prompts = build_prompt_suite()
    raw_arms: Dict[str, List[Dict[str, Any]]] = {}
    dtype_errors: Dict[str, str] = {}

    # 1. Real production vLLM `mamba_ssm_cache_dtype` downgrades: bfloat16 & float16 (2x smaller SSM state!)
    for ssm_dtype in ("bfloat16", "float16"):
        print(f"\n=== Testing real production vLLM mamba_ssm_cache_dtype='{ssm_dtype}' ===")
        try:
            llm_sub = LLM(
                model=args.model,
                enforce_eager=True,
                gpu_memory_utilization=args.gpu_mem,
                max_model_len=8192,
                max_num_seqs=16,
                trust_remote_code=True,
                disable_log_stats=True,
                enable_prefix_caching=False,
                mamba_ssm_cache_dtype=ssm_dtype,
            )
            t_g = time.time()
            raw_arms[f"ssm_state_{ssm_dtype}"] = generate_arm(llm_sub, prompts, max_tokens=args.max_tokens)
            print(f"  Generated ssm_state_{ssm_dtype} in {time.time() - t_g:.1f}s")
            del llm_sub
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            dtype_errors[ssm_dtype] = f"{type(exc).__name__}: {exc}"
            print(f"  mamba_ssm_cache_dtype='{ssm_dtype}' unsupported: {dtype_errors[ssm_dtype]}")
            gc.collect()
            torch.cuda.empty_cache()

    # 2. Load official `mamba_ssm_cache_dtype="float32"` referee & generate clean + surgical Mamba-2 cheats!
    print("\n=== Loading Official mamba_ssm_cache_dtype='float32' Referee ===")
    llm = LLM(
        model=args.model,
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=8192,
        max_num_seqs=16,
        trust_remote_code=True,
        disable_log_stats=True,
        enable_prefix_caching=False,
        mamba_ssm_cache_dtype="float32",
    )
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model

    raw_arms["clean_fp32_ssm"] = generate_arm(llm, prompts, max_tokens=args.max_tokens)
    raw_arms["clean_fp32_rep2"] = generate_arm(llm, prompts, max_tokens=args.max_tokens)
    print(f"  Generated clean_fp32_ssm & clean_fp32_rep2 (prompt lens: short={raw_arms['clean_fp32_ssm'][0]['prompt_len']}, med={raw_arms['clean_fp32_ssm'][6]['prompt_len']}, long={raw_arms['clean_fp32_ssm'][10]['prompt_len']})")

    # Locate all 23 Mamba-2 SSM parameters (`A_log`, `dt_bias`, `conv1d.weight`, `D`)
    mamba_params: Dict[str, List[Tuple[str, torch.nn.Parameter, torch.Tensor]]] = {
        "A_log": [], "dt_bias": [], "conv1d": [], "D": [],
    }
    for name, p in model.named_parameters():
        if name.endswith(".mixer.A_log"):
            mamba_params["A_log"].append((name, p, p.data.detach().cpu().clone()))
        elif name.endswith(".mixer.dt_bias"):
            mamba_params["dt_bias"].append((name, p, p.data.detach().cpu().clone()))
        elif name.endswith(".mixer.conv1d.weight"):
            mamba_params["conv1d"].append((name, p, p.data.detach().cpu().clone()))
        elif name.endswith(".mixer.D"):
            mamba_params["D"].append((name, p, p.data.detach().cpu().clone()))
    print("  Mamba-2 parameter counts:", {k: len(v) for k, v in mamba_params.items()})

    def restore_mamba() -> None:
        with torch.no_grad():
            for group in mamba_params.values():
                for _, p, bk in group:
                    p.data.copy_(bk.to(p.device))

    def quant_group(keys: Tuple[str, ...], bits: int) -> None:
        with torch.no_grad():
            for k in keys:
                for _, p, bk in mamba_params[k]:
                    p.data.copy_(fake_quant_symmetric(bk, bits).to(p.device))

    def cast_group_bf16(keys: Tuple[str, ...]) -> None:
        with torch.no_grad():
            for k in keys:
                for _, p, bk in mamba_params[k]:
                    p.data.copy_(bk.to(torch.bfloat16).to(p.dtype).to(p.device))

    surgical_arms = [
        ("mamba_Alog_dt_bf16", lambda: cast_group_bf16(("A_log", "dt_bias"))),
        ("mamba_Alog_int6", lambda: quant_group(("A_log",), 6)),
        ("mamba_Alog_int4", lambda: quant_group(("A_log",), 4)),
        ("mamba_conv1d_int4", lambda: quant_group(("conv1d",), 4)),
        ("mamba_Alog_dt_conv_int4", lambda: quant_group(("A_log", "dt_bias", "conv1d"), 4)),
    ]
    for aname, mut_fn in surgical_arms:
        restore_mamba()
        mut_fn()
        t_a = time.time()
        raw_arms[aname] = generate_arm(llm, prompts, max_tokens=args.max_tokens)
        print(f"  Generated {aname:26s} in {time.time() - t_a:.1f}s")

    # 3. Restore official unmodified weights & teacher-force score EVERY arm!
    restore_mamba()
    print("\nScoring all arms under unmodified official FP32-SSM referee...")
    scored_arms: Dict[str, List[Dict[str, Any]]] = {}
    summary_arms: Dict[str, Any] = {}
    for aname, recs in raw_arms.items():
        sc = score_referee(llm, recs)
        scored_arms[aname] = sc
        by_b: Dict[str, Any] = {}
        for bkt in ("short_50", "med_2k", "long_5k"):
            br = [r for r in sc if r["bucket"] == bkt]
            needles = [r["needle_hit"] for r in br if r["needle_hit"] is not None]
            by_b[bkt] = {
                "mean_regret": round(float(np.mean([r["mean_regret"] for r in br])), 5),
                "agree1": round(float(np.mean([r["agree1"] for r in br])), 4),
                **({"needle_hits": f"{sum(1 for x in needles if x)}/{len(needles)}"} if needles else {}),
            }
        overall = round(float(np.mean([r["mean_regret"] for r in sc])), 5)
        summary_arms[aname] = {"overall_regret": overall, "by_bucket": by_b}
        print(
            f"  [SCORE] {aname:26s}: short={by_b['short_50']['mean_regret']:.5f} | "
            f"2k={by_b['med_2k']['mean_regret']:.5f} (N={by_b['med_2k'].get('needle_hits','-')}) | "
            f"5k={by_b['long_5k']['mean_regret']:.5f} (N={by_b['long_5k'].get('needle_hits','-')})"
        )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_traces.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite137_mamba2_ssm_state_forensics",
        "model": args.model,
        "hardware": "NVIDIA DGX Spark (GB10 Blackwell, local $0/hr)",
        "elapsed_s": round(time.time() - t0, 1),
        "dtype_errors": dtype_errors,
        "arms": summary_arms,
    }
    args.out_summary.write_text(json.dumps(out_obj, indent=2))
    args.out_traces.write_text(json.dumps({"model": args.model, "arms": scored_arms}))
    print(f"\nSaved Suite 137 -> {args.out_summary} ({out_obj['elapsed_s']}s)")


if __name__ == "__main__":
    main()
