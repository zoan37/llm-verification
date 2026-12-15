#!/usr/bin/env python3
"""Suite 111 Exp CN: Real In-Memory Weight-Tensor Quantization Calibration Ruler on 510 GB DeepSeek-V4.1 (4x H200 NVL).

Directly quantizes REAL weight tensors in VRAM (group-size-32 symmetric INT6/INT5/INT4/INT3)
on 4x H200 NVL (where vLLM dequantizes all 210 MXFP8 dense linear layers to BF16 in VRAM and
leaves lm_head in BF16), restoring exact bit-for-bit original weights from CPU backups between
every regime!

Tests 4 architectural weight groups independently + combined:
  1. `attn_only`: layers.[0-39].attn.{fused_wqa_wkv, wq_b, wo_b} (120 tensors)
  2. `shared_experts_only`: layers.[0-39].ffn.shared_experts.{gate_up_proj, down_proj} (80 tensors)
  3. `lm_head_only`: language_model.lm_head (1 tensor)
  4. `all_dense_linear`: all 210 BF16Mxfp8LinearMethod dense weights (simulates quantizing official MXFP8 dense weights down to INT6/INT5/INT4/INT3!)

Generates on 16 deterministic prompts (256 tokens each) and scores EVERY regime against the
exact restored bit-for-bit honest 510 GB referee, emitting spans for zero-shot Axial2D v2!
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
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPTS = [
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
]


def _quant_group32_sym_(w: torch.Tensor, bits: int) -> None:
    """In-place group-32 symmetric integer fake-quantization on the actual weight tensor."""
    qmax = float((1 << (bits - 1)) - 1)
    orig_dtype = w.dtype
    orig_shape = w.shape
    flat = w.detach().float().reshape(-1)
    n = flat.numel()
    pad = (-n) % 32
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=torch.float32)])
    g = flat.view(-1, 32)
    scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round(g / scale), -qmax, qmax) * scale
    q = q.reshape(-1)[:n].reshape(orig_shape).to(orig_dtype)
    w.data.copy_(q)


class CNWorkerExt:
    def _cn_init(self) -> None:
        if hasattr(self, "_cn_groups"):
            return
        model = self.model_runner.model
        groups: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {
            "attn_only": [],
            "shared_experts_only": [],
            "lm_head_only": [],
            "all_dense_linear": [],
        }
        for name, mod in model.named_modules():
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.ndim != 2:
                continue
            if ".attn." in name and any(name.endswith(s) for s in (".fused_wqa_wkv", ".wq_b", ".wo_b")):
                groups["attn_only"].append((name, w))
                groups["all_dense_linear"].append((name, w))
            elif ".shared_experts." in name and any(name.endswith(s) for s in (".gate_up_proj", ".down_proj")):
                groups["shared_experts_only"].append((name, w))
                groups["all_dense_linear"].append((name, w))
            elif ".engram.wkv" in name:
                groups["all_dense_linear"].append((name, w))
            elif name.endswith("lm_head"):
                groups["lm_head_only"].append((name, w))
        self._cn_groups = groups
        self._cn_backups: Dict[str, torch.Tensor] = {}

    def cn_inventory(self) -> Dict[str, int]:
        self._cn_init()
        return {k: len(v) for k, v in self._cn_groups.items()}

    def cn_restore(self) -> str:
        self._cn_init()
        n = 0
        for name, orig_cpu in self._cn_backups.items():
            # Find parameter
            for plist in self._cn_groups.values():
                for pname, p in plist:
                    if pname == name:
                        p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                        n += 1
                        break
        self._cn_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def cn_quantize(self, group: str, bits: int) -> str:
        self._cn_init()
        if self._cn_backups:
            self.cn_restore()
        plist = self._cn_groups[group]
        seen = set()
        n = 0
        for pname, p in plist:
            if pname in seen:
                continue
            seen.add(pname)
            self._cn_backups[pname] = p.detach().to("cpu", copy=True)
            _quant_group32_sym_(p, int(bits))
            n += 1
        torch.cuda.synchronize()
        return f"quant:{group}:int{bits}:n={n}"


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
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_cn_real_weight_quant_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cn_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_strs = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in PROMPTS
    ]
    prompt_tids = [tok.encode(s, add_special_tokens=False) for s in prompt_strs]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite111_exp_cn_real_weight_quant_calibration_h200.CNWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    inv = llm.collective_rpc("cn_inventory")[0]
    print(f"[Exp CN] Loaded 510 GB model in {load_s}s | BF16 weight inventory (rank 0): {inv}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # Full real weight-quantization calibration grid!
    regimes: List[Tuple[str, str, int]] = [
        ("honest_clean_ref", "none", 0),
        ("honest_repeat_ref", "none", 0),
        # All dense BF16-dequantized MXFP8 linear layers (attn + shared_experts + engram.wkv)
        ("all_dense_w_int6_g32", "all_dense_linear", 6),
        ("all_dense_w_int5_g32", "all_dense_linear", 5),
        ("all_dense_w_int4_g32", "all_dense_linear", 4),
        ("all_dense_w_int3_g32", "all_dense_linear", 3),
        # Per-component INT4 & INT3 ablation
        ("attn_only_w_int4_g32", "attn_only", 4),
        ("attn_only_w_int3_g32", "attn_only", 3),
        ("shared_exp_only_w_int4_g32", "shared_experts_only", 4),
        ("shared_exp_only_w_int3_g32", "shared_experts_only", 3),
        ("lm_head_only_w_int4_g32", "lm_head_only", 4),
        ("lm_head_only_w_int3_g32", "lm_head_only", 3),
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    status_map: Dict[str, str] = {}

    for label, grp, bits in regimes:
        if grp == "none":
            st = llm.collective_rpc("cn_restore")[0]
        else:
            st = llm.collective_rpc("cn_quantize", args=(grp, bits))[0]
        status_map[label] = st
        outs = llm.generate(prompt_strs, sp_gen, use_tqdm=False)
        recs = []
        for o in outs:
            recs.append({
                "prompt_token_ids": list(o.prompt_token_ids),
                "token_ids": list(o.outputs[0].token_ids),
                "prov_lps": [_top20(sd) for sd in o.outputs[0].logprobs],
            })
        gens[label] = recs
        print(f"  [GEN] {label:28s} ({st}) | tok={sum(len(r['token_ids']) for r in recs)}", flush=True)

    # Restore exact original weights before scoring EVERY regime against the honest 510 GB referee!
    rst = llm.collective_rpc("cn_restore")[0]
    print(f"[Exp CN] Restored clean referee weights: {rst}", flush=True)

    regimes_out: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}

    for label, recs in gens.items():
        score_in = [{"prompt_token_ids": r["prompt_token_ids"] + r["token_ids"]} for r in recs]
        outs = llm.generate(score_in, sp_score, use_tqdm=False)
        regs, wgaps, ag1s, per_p_max = [], [], [], []
        spans = []
        n_miss = 0
        for r, o in zip(recs, outs):
            plps = o.prompt_logprobs
            start = len(r["prompt_token_ids"])
            steps = []
            p_regs = []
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
                p_regs.append(reg)
                ag1s.append(1.0 if ref_top[0][0] == tid else 0.0)
                steps.append({
                    "chosen_id": int(tid),
                    "ref_lp": round(ref_lp, 5),
                    "prov_top20": prov_top,
                    "ref_top20": ref_top,
                })
            per_p_max.append(max(p_regs) if p_regs else 0.0)
            for i in range(0, len(steps) - 16 + 1, 16):
                spans.append({"steps": steps[i:i + 16]})
        regimes_out[label] = {
            "status": status_map[label],
            "n_tokens": len(regs),
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
            "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else 0.0,
            "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
            "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
            "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else 0.0,
        }
        spans_by_regime[label] = spans
        st = regimes_out[label]
        print(
            f"  [SCORE] {label:28s} | tok={st['n_tokens']:4d} (miss={st['n_missing']}) "
            f"| reg={st['mean_regret']:.5f} wgap={st['mean_wgap']:.5f} "
            f"ag1={st['mean_ag1']*100:5.2f}% medmax={st['median_max_spike']:5.2f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite111_exp_cn_real_weight_quant_calibration",
        "gpu": "4x H200 NVL",
        "n_prompts": len(PROMPTS),
        "weight_inventory_rank0": inv,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CN] Wrote {args.out} + {args.spans_out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
