#!/usr/bin/env python3
"""Suite 102 Experiment V: Exact In-Place OCP MXFP4 (E2M1) & INT3 Quantization Positive-Control
Ladder on 510 GB DeepSeek-V4.1-Flash-1214 (closing the featherless/fp8 & relace/fp4 root-cause gap!).

Because every OCP MXFP4 (E2M1: {0, 0.5, 1, 1.5, 2, 3, 4, 6} * 2^k) value is an EXACT subset of
MXFP8 (E4M3), rounding loaded float8_e4m3fn weights onto the per-32-block E2M1 grid in-place
via vLLM's `collective_rpc` produces the exact mathematical effect of re-quantizing MXFP8 layers
to MXFP4 with ZERO disk writes and ONE engine load!

Progressive ladder on Wave 2's 24 unseen short + 6 18.8k prompts:
  1. quant_attn_mxfp4          : MXFP8 attention weights (wq_a/b, wkv, wo_a/b, indexer) -> OCP MXFP4 E2M1
  2. quant_attn_shared_mxfp4   : + shared_experts MXFP8 weights -> OCP MXFP4 E2M1
  3. quant_all_fp8_to_mxfp4    : ALL remaining float8_e4m3fn weights (incl. dspark / dense FFN) -> OCP MXFP4 E2M1
  4. quant_all_fp8_to_int3     : ALL float8_e4m3fn weights -> symmetric per-32-block INT3 ([-3..+3])
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List


def _quantize_worker_weights(worker, mode: str) -> dict:
    """Runs inside each vLLM TP worker via collective_rpc to quantize targeted float8_e4m3fn weights in-place."""
    import torch

    model = worker.model_runner.model
    # Exact OCP FP4 E2M1 positive grid
    e2m1_pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda", dtype=torch.float32)

    def _round_e2m1_block32(t_fp8: torch.Tensor) -> torch.Tensor:
        orig_shape = t_fp8.shape
        orig_dtype = t_fp8.dtype
        flat = t_fp8.reshape(-1, 32)
        out = torch.empty_like(flat)
        chunk = 16384  # ~16 MB peak temp VRAM
        for s0 in range(0, flat.shape[0], chunk):
            x = flat[s0 : s0 + chunk].to(torch.float32)
            sign = torch.sign(x)
            ax = x.abs()
            amax = ax.amax(dim=-1, keepdim=True).clamp(min=1e-12)
            exp = torch.ceil(torch.log2((amax / 6.0).clamp(min=1e-30)))
            scale = torch.pow(2.0, exp)
            scaled = ax / scale
            idx = torch.argmin((scaled.unsqueeze(-1) - e2m1_pos).abs(), dim=-1)
            out[s0 : s0 + chunk] = (e2m1_pos[idx] * scale * sign).to(orig_dtype)
        return out.reshape(orig_shape)

    def _round_int3_block32(t_fp8: torch.Tensor) -> torch.Tensor:
        orig_shape = t_fp8.shape
        orig_dtype = t_fp8.dtype
        flat = t_fp8.reshape(-1, 32)
        out = torch.empty_like(flat)
        chunk = 32768
        for s0 in range(0, flat.shape[0], chunk):
            x = flat[s0 : s0 + chunk].to(torch.float32)
            amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            scale = amax / 3.0
            out[s0 : s0 + chunk] = (torch.clamp(torch.round(x / scale), -3.0, 3.0) * scale).to(orig_dtype)
        return out.reshape(orig_shape)

    n_tensors = 0
    n_elems = 0
    matched_sample = []
    dtype_counts: Dict[str, int] = {}
    sample_all: List[str] = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            dt = str(param.dtype)
            dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
            if len(sample_all) < 25 and ("layers.2." in name or "layers.1." in name):
                sample_all.append(f"{name}:{dt}:{list(param.shape)}")
            if param.dtype not in (torch.float8_e4m3fn, torch.bfloat16, torch.float16):
                continue
            if param.ndim < 2 or param.shape[-1] % 32 != 0:
                continue
            lname = name.lower()
            # Never touch routed experts, engram tables, embeddings, norms, or vision here
            if any(skip in lname for skip in ("engram", "vision", "embed", "norm", "gate", "router", "experts.w", "w13_", "w2_")):
                continue
            is_attn = any(tok in lname for tok in ("attn", "indexer", "q_proj", "kv_", "o_proj", "wq_", "wo_", "wkv", "qkv"))
            is_shared = ("shared" in lname)
            if mode == "quant_attn_mxfp4" and not is_attn:
                continue
            if mode == "quant_attn_shared_mxfp4" and not (is_attn or is_shared):
                continue
            orig_dtype = param.dtype
            if mode == "quant_all_fp8_to_int3":
                new_val = _round_int3_block32(param.data).to(orig_dtype)
            else:
                new_val = _round_e2m1_block32(param.data).to(orig_dtype)
            param.data.copy_(new_val)
            n_tensors += 1
            n_elems += int(param.numel())
            if len(matched_sample) < 8:
                matched_sample.append(f"{name}:{dt}:{list(param.shape)}")
    torch.cuda.synchronize()
    return {
        "mode": mode, "n_tensors": n_tensors, "n_elems_m": round(n_elems / 1e6, 2),
        "sample": matched_sample, "dtype_counts": dtype_counts, "layer2_sample": sample_all[:12],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", default="/workspace/suite102/wave2_scoring_manifest.json")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out-dir", default="/workspace/exp_p")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text())
    pm = manifest["prompt_ids_map"]
    pids_a = sorted(k for k in pm if k.startswith("w2a"))
    pids_c = sorted(k for k in pm if k.startswith("w2c"))

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=28672,
        gpu_memory_utilization=0.88,
        kv_cache_dtype="auto",
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    print(f"[Exp V] Loaded {args.model} in {time.perf_counter() - t0:.1f}s", flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=160)

    # Progressive quantization ladder (each stage is a superset of the prior E2M1 stage, and INT3 runs last!)
    for mode in (
        "quant_attn_mxfp4",
        "quant_attn_shared_mxfp4",
        "quant_all_fp8_to_mxfp4",
        "quant_all_fp8_to_int3",
    ):
        t_q0 = time.perf_counter()
        q_info = llm.collective_rpc(_quantize_worker_weights, args=(mode,))
        q_s = round(time.perf_counter() - t_q0, 2)
        print(f"[Exp V] {mode} quantized in {q_s}s: rank0={q_info[0]}", flush=True)

        t_a0 = time.perf_counter()
        outs_a = llm.generate([{"prompt_token_ids": pm[p]} for p in pids_a], sp, use_tqdm=False)
        t_a = time.perf_counter() - t_a0

        t_c0 = time.perf_counter()
        outs_c = llm.generate([{"prompt_token_ids": pm[p]} for p in pids_c], sp, use_tqdm=False)
        t_c = time.perf_counter() - t_c0

        items = []
        tot_a = 0
        for pid, o in zip(pids_a, outs_a):
            rids = list(o.outputs[0].token_ids)
            tot_a += len(rids)
            items.append({
                "mode": mode, "block": "W2_A_short_t0", "prompt_id": pid,
                "prompt_token_ids": pm[pid], "reply_token_ids": rids, "text": o.outputs[0].text,
            })
        tot_c = 0
        for pid, o in zip(pids_c, outs_c):
            rids = list(o.outputs[0].token_ids)
            tot_c += len(rids)
            items.append({
                "mode": mode, "block": "W2_C_long22k_t0", "prompt_id": pid,
                "prompt_token_ids": pm[pid], "reply_token_ids": rids, "text": o.outputs[0].text,
            })
        out_path = out_dir / f"exp_p_gen_{mode}.json"
        out_path.write_text(json.dumps({
            "mode": mode,
            "kv_cache_dtype": "auto",
            "cfg_patch": {"in_place_quant": q_info[0]},
            "gen_short_s": round(t_a, 3),
            "gen_short_tok_s": round(tot_a / t_a, 1),
            "gen_long19k_s": round(t_c, 3),
            "gen_long19k_tok_s": round(tot_c / t_c, 1),
            "items": items,
        }))
        print(f"[Exp V] {mode} DONE short={t_a:.2f}s 19k={t_c:.2f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
