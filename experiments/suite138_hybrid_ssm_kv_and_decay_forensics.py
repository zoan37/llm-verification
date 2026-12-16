#!/usr/bin/env python3
"""Suite 138: High-Power Hybrid Mamba-2 SSM + Attention KV-Cache & Decay-Matrix Forensics
on NVIDIA Nemotron-3.5-Lightning-30B-A3B-NVFP4 (23 Mamba-2 SSM + 23 MoE + 6 GQA Attention layers).

Upgrades Suite 137 in three major ways:
1. High statistical power: 24 prompts x 96 tokens (8 short ~50 tok, 8 medium ~2.2k tok, 8 long ~6.0k tok)
   with TWO distinct embedded vault needles per long prompt (32 needles/arm) and explicit multi-sentence
   reporting (~40-48 16-token spans per arm per context bucket!).
2. Side-by-side Hybrid State-Cache Comparison on the SAME model:
   - Official `mamba_ssm_cache_dtype="float32"` + BF16 Attention KV (`clean_fp32_ref`, `clean_fp32_rep2`)
   - `mamba_ssm_cache_dtype="bfloat16"` (2x smaller SSM state, 8-bit exponent)
   - `mamba_ssm_cache_dtype="float16"` (2x smaller SSM state, 5-bit exponent)
   - `kv_cache_dtype="fp8_e4m3"` (2x smaller Attention KV cache on the 6 hybrid GQA Attention layers!)
3. True Mamba-2 Recurrent Decay Matrix (`.mixer.A`) Sabotage:
   - `mamba_A_logspace_int4`: exact symmetric INT4 quantization of `log(-A)` across all 23 Mamba-2 layers (1,472 scalars).
   - `mamba_A_amnesia_108`: scaling `A *= 1.08` (8% faster exponential memory decay -> "Silent SSM Amnesia").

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
    ("sh0", "Explain the structural difference between a Mamba-2 state-space model and scaled dot-product self-attention, including memory scaling with context length."),
    ("sh1", "Derive the closed-form solution to the linear recurrence h_{t} = a * h_{t-1} + b * u_t starting from h_0 = 0, and explain why |a| < 1 governs stability."),
    ("sh2", "Explain how IEEE-754 bfloat16 trades mantissa precision for dynamic exponent range compared to float16 and float32, and give a concrete numerical overflow example."),
    ("sh3", "Write a clear Python implementation of binary search on a sorted array and explain its loop invariant and O(log n) termination proof."),
    ("sh4", "Describe why Linux epoll scales better than select() and poll() when monitoring tens of thousands of mostly idle TCP sockets."),
    ("sh5", "Explain the physical and architectural reason why floating-point reduction sums are non-associative across parallel GPU thread blocks."),
    ("sh6", "Explain what KV-cache FP8 quantization does in Transformer decoding and why attention sink tokens are particularly sensitive to quantization noise."),
    ("sh7", "Describe how Mixture-of-Experts top-k routing balances compute cost against memory bandwidth during single-request vs batched LLM inference."),
]


def make_dual_needle_ledger(target_tokens_approx: int, needle_id: int) -> Tuple[str, str, List[str]]:
    """Build a structured long-context audit ledger with TWO exact secrets at ~22% and ~62% depth,
    requesting a structured 4-part summary so replies reliably span ~80-96 tokens."""
    n_entries = max(16, target_tokens_approx // 42)
    code_a = f"KESTREL-{4710 + needle_id * 137}-ALPHA"
    code_b = f"FALCON-{8120 + needle_id * 193}-OMEGA"
    idx_a = max(4, int(n_entries * 0.22))
    idx_b = max(idx_a + 6, int(n_entries * 0.62))
    lines = ["System audit ledger. Read every record carefully and produce a complete incident report at the end.\n"]
    for i in range(n_entries):
        if i == idx_a:
            lines.append(
                f"[REC-{i:04d}] cluster=north-{needle_id:02d} status=CRITICAL_OVERRIDE "
                f"auth_token={code_a} note=Primary vault seal rotated after anomalous ingress spike.\n"
            )
        elif i == idx_b:
            lines.append(
                f"[REC-{i:04d}] cluster=south-{needle_id:02d} status=ROTATION_KEY "
                f"seal_code={code_b} note=Secondary backup quorum verified and archived offline.\n"
            )
        else:
            lines.append(
                f"[REC-{i:04d}] cluster=west-{(i % 7)+1} status=OK "
                f"checksum={(i * 2654435761) % 999983:06d} latency_ms={11 + (i % 23)} "
                f"note=Routine heartbeat and shard integrity check completed cleanly.\n"
            )
    lines.append(
        "\nReport instructions: Write a detailed 4-sentence security incident report covering:\n"
        "1) The exact CRITICAL_OVERRIDE `auth_token` verbatim and its cluster.\n"
        "2) The exact ROTATION_KEY `seal_code` verbatim and its cluster.\n"
        "3) The operational actions recorded in both notes.\n"
        "4) A brief assessment of whether routine west-cluster heartbeats showed anomalies."
    )
    return f"ctx{target_tokens_approx}_n{needle_id}", "".join(lines), [code_a, code_b]


def build_prompt_suite() -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    for pid, txt in SHORT_PROMPTS:
        prompts.append({"bucket": "short_50", "pid": pid, "prompt": txt, "needles": []})
    for nid in range(8):
        pid, txt, secrets = make_dual_needle_ledger(2200, nid)
        prompts.append({"bucket": "med_2k", "pid": pid, "prompt": txt, "needles": secrets})
    for nid in range(8):
        pid, txt, secrets = make_dual_needle_ledger(6000, nid + 20)
        prompts.append({"bucket": "long_6k", "pid": pid, "prompt": txt, "needles": secrets})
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


def generate_arm(llm: LLM, prompts: List[Dict[str, Any]], max_tokens: int = 96) -> List[Dict[str, Any]]:
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=20)
    outs = llm.generate([p["prompt"] for p in prompts], sp, use_tqdm=False)
    recs = []
    for p, out in zip(prompts, outs):
        seq = out.outputs[0]
        needles = p["needles"]
        hits = [bool(n in seq.text) for n in needles]
        recs.append({
            "bucket": p["bucket"],
            "pid": p["pid"],
            "needles": needles,
            "needle_hits": hits,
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
            "n_gen": len(gids),
            "needle_hits": r["needle_hits"],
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
    ap = argparse.ArgumentParser(description="Suite 138: High-Power Hybrid Mamba-2 SSM + Attention KV & Decay-Matrix Forensics")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--gpu-mem", type=float, default=0.38)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--out-traces", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    prompts = build_prompt_suite()
    raw_arms: Dict[str, List[Dict[str, Any]]] = {}
    config_errors: Dict[str, str] = {}

    # 1. Production vLLM cache-dtype downgrade arms: SSM bfloat16, SSM float16, and Attention KV fp8_e4m3!
    cache_arms = [
        ("ssm_state_bfloat16", {"mamba_ssm_cache_dtype": "bfloat16", "kv_cache_dtype": "auto"}),
        ("ssm_state_float16", {"mamba_ssm_cache_dtype": "float16", "kv_cache_dtype": "auto"}),
        ("attn_kv_fp8", {"mamba_ssm_cache_dtype": "float32", "kv_cache_dtype": "fp8_e4m3"}),
    ]
    for arm_name, kw in cache_arms:
        print(f"\n=== Testing production vLLM arm '{arm_name}' ({kw}) ===")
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
                **kw,
            )
            t_g = time.time()
            raw_arms[arm_name] = generate_arm(llm_sub, prompts, max_tokens=args.max_tokens)
            n_toks = [len(r["gen_ids"]) for r in raw_arms[arm_name]]
            print(f"  Generated {arm_name} in {time.time() - t_g:.1f}s (mean gen_tok={np.mean(n_toks):.1f})")
            del llm_sub
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            config_errors[arm_name] = f"{type(exc).__name__}: {exc}"
            print(f"  {arm_name} unsupported: {config_errors[arm_name]}")
            gc.collect()
            torch.cuda.empty_cache()

    # 2. Load official FP32-SSM + BF16-KV referee & generate clean + true `.mixer.A` decay-matrix cheats!
    print("\n=== Loading Official FP32-SSM + BF16-KV Referee ===")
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
        kv_cache_dtype="auto",
    )
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model

    raw_arms["clean_fp32_ref"] = generate_arm(llm, prompts, max_tokens=args.max_tokens)
    raw_arms["clean_fp32_rep2"] = generate_arm(llm, prompts, max_tokens=args.max_tokens)
    print(
        f"  Generated clean_fp32_ref & clean_fp32_rep2 "
        f"(prompt lens: short={raw_arms['clean_fp32_ref'][0]['prompt_len']}, "
        f"med={raw_arms['clean_fp32_ref'][8]['prompt_len']}, "
        f"long={raw_arms['clean_fp32_ref'][16]['prompt_len']})"
    )

    # Locate the ACTUAL live precomputed Mamba-2 decay vectors (`*.mixer.A` = -exp(A_log))!
    A_params: List[Tuple[str, torch.nn.Parameter, torch.Tensor]] = []
    for name, p in model.named_parameters():
        if name.endswith(".mixer.A"):
            A_params.append((name, p, p.data.detach().cpu().clone()))
    n_A_scalars = sum(int(bk.numel()) for _, _, bk in A_params)
    print(f"  Located live Mamba-2 `.mixer.A` tensors: {len(A_params)} layers, {n_A_scalars} decay scalars")
    assert len(A_params) > 0, "Failed to find `.mixer.A` parameters!"

    def restore_A() -> None:
        with torch.no_grad():
            for _, p, bk in A_params:
                p.data.copy_(bk.to(p.device))

    def apply_A_logspace_int4() -> None:
        with torch.no_grad():
            for _, p, bk in A_params:
                # A = -exp(A_log) < 0 -> convert to log-space, symmetric INT4 quantize, map back!
                a_neg = (-bk.float()).clamp(min=1e-12)
                a_log = torch.log(a_neg)
                a_log_q = fake_quant_symmetric(a_log, 4)
                a_q = -torch.exp(a_log_q)
                p.data.copy_(a_q.to(p.dtype).to(p.device))

    def apply_A_amnesia(scale: float) -> None:
        with torch.no_grad():
            for _, p, bk in A_params:
                # Since A < 0, multiplying by scale > 1.0 accelerates exponential memory decay!
                p.data.copy_((bk.float() * scale).to(p.dtype).to(p.device))

    decay_arms = [
        ("mamba_A_logspace_int4", apply_A_logspace_int4),
        ("mamba_A_amnesia_108", lambda: apply_A_amnesia(1.08)),
    ]
    for aname, mut_fn in decay_arms:
        restore_A()
        mut_fn()
        t_a = time.time()
        raw_arms[aname] = generate_arm(llm, prompts, max_tokens=args.max_tokens)
        n_toks = [len(r["gen_ids"]) for r in raw_arms[aname]]
        print(f"  Generated {aname:24s} in {time.time() - t_a:.1f}s (mean gen_tok={np.mean(n_toks):.1f})")

    # 3. Restore official unmodified weights & teacher-force score EVERY arm!
    restore_A()
    print("\nScoring all arms under unmodified official FP32-SSM + BF16-KV referee...")
    scored_arms: Dict[str, List[Dict[str, Any]]] = {}
    summary_arms: Dict[str, Any] = {}
    for aname, recs in raw_arms.items():
        sc = score_referee(llm, recs)
        scored_arms[aname] = sc
        by_b: Dict[str, Any] = {}
        for bkt in ("short_50", "med_2k", "long_6k"):
            br = [r for r in sc if r["bucket"] == bkt]
            all_hits = [h for r in br for h in r["needle_hits"]]
            by_b[bkt] = {
                "mean_regret": round(float(np.mean([r["mean_regret"] for r in br])), 5),
                "agree1": round(float(np.mean([r["agree1"] for r in br])), 4),
                "mean_gen_tokens": round(float(np.mean([r["n_gen"] for r in br])), 1),
                **({"needle_hits": f"{sum(1 for x in all_hits if x)}/{len(all_hits)}"} if all_hits else {}),
            }
        overall = round(float(np.mean([r["mean_regret"] for r in sc])), 5)
        summary_arms[aname] = {"overall_regret": overall, "by_bucket": by_b}
        print(
            f"  [SCORE] {aname:24s}: short={by_b['short_50']['mean_regret']:.5f} (tok={by_b['short_50']['mean_gen_tokens']:.0f}) | "
            f"2k={by_b['med_2k']['mean_regret']:.5f} (N={by_b['med_2k'].get('needle_hits','-')}, tok={by_b['med_2k']['mean_gen_tokens']:.0f}) | "
            f"6k={by_b['long_6k']['mean_regret']:.5f} (N={by_b['long_6k'].get('needle_hits','-')}, tok={by_b['long_6k']['mean_gen_tokens']:.0f})"
        )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_traces.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite138_hybrid_ssm_kv_and_decay_forensics",
        "model": args.model,
        "hardware": "NVIDIA DGX Spark (GB10 Blackwell, local $0/hr)",
        "mamba_A_layers": len(A_params),
        "mamba_A_scalars": n_A_scalars,
        "elapsed_s": round(time.time() - t0, 1),
        "config_errors": config_errors,
        "arms": summary_arms,
    }
    args.out_summary.write_text(json.dumps(out_obj, indent=2))
    args.out_traces.write_text(json.dumps({"model": args.model, "arms": scored_arms}))
    print(f"\nSaved Suite 138 -> {args.out_summary} ({out_obj['elapsed_s']}s)")


if __name__ == "__main__":
    main()
