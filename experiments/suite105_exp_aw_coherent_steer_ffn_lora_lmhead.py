#!/usr/bin/env python3
"""Suite 105 Exp AW: Coherent Rank-1 Steering/Abliteration Vector vs MoE-FFN LoRA vs `lm_head`
INT4/INT3 Quantization on 510 GB DeepSeek-V4.1 (2x B200, fire-verified + 16x20 span export)!

Exp AS showed that zero-mean random attention LoRA across 40 layers stays absorbed up to eps=0.10
(wgap=0.040) and emerges at eps=0.20 (reg=0.0253, Axial2D AUROC=0.7362). Why? Random orthogonal
layers cancel like a random walk! What about REALISTIC coherent weight/steering modifications:
  1. `honest_clean`: Clean 510 GB baseline
  2. Coherent Rank-1 Semantic Steering / Abliteration Vector (same unit vector v added across all 40 layers!):
       - `coherent_steer_eps0.01` (1% RMS coherent direction across all 40 layers)
       - `coherent_steer_eps0.03` (3% RMS coherent direction across all 40 layers)
       - `coherent_steer_eps0.06` (6% RMS coherent direction across all 40 layers)
       - `coherent_steer_eps0.10` (10% RMS coherent direction across all 40 layers)
  3. MoE-FFN Output LoRA (rank 16 on `layers[i].ffn` across all 40 layers):
       - `ffn_lora_all40_eps0.05`
       - `ffn_lora_all40_eps0.10`
       - `ffn_lora_all40_eps0.20`
  4. Stronger Random Attention LoRA (continuing Exp AS above 0.20):
       - `attn_lora_all40_eps0.35`
       - `attn_lora_all40_eps0.50`
  5. Surgical `lm_head` Output-Projection Fake Quantization (in-place symmetric group-32 INT4 & INT3!):
       - `lm_head_int4_g32`
       - `lm_head_int3_g32`
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROMPTS_16: List[Tuple[str, str]] = [
    ("aw01", "Explain the structural difference between B-trees and B+ trees in database indexes."),
    ("aw02", "Write a concise Python function implementing iterative binary search."),
    ("aw03", "What is the time and space complexity of Dijkstra's algorithm with a binary heap?"),
    ("aw04", "Explain how TCP congestion control transitions between slow start and congestion avoidance."),
    ("aw05", "State the exact difference between mutexes, spinlocks, and semaphores in an OS kernel."),
    ("aw06", "Write a Python function to detect whether a directed graph contains a cycle."),
    ("aw07", "Explain how Raft prevents split-brain during a network partition."),
    ("aw08", "What causes false sharing in multi-core CPU caches and how do you eliminate it?"),
    ("aw09", "Compute 37 * 43 + 19 * 29 step by step and state the final integer."),
    ("aw10", "Explain why floating-point addition is not associative in IEEE 754."),
    ("aw11", "Describe how LSM-trees optimize write throughput and what compaction trade-offs exist."),
    ("aw12", "Write a concise SQL query using a window function to find the top-2 salaries per department."),
    ("aw13", "State the chemical symbol of antimony, capital of Suriname, and year the Berlin Wall fell."),
    ("aw14", "Explain the CAP theorem and contrast linearizability with eventual consistency."),
    ("aw15", "What is copy-on-write in virtual memory and how does fork() exploit it?"),
    ("aw16", "Describe how attention KV caching trades memory bandwidth for compute during decoding."),
]


def _find_layers(model: Any) -> Any:
    import torch.nn as nn
    for _name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 38:
            if "vision" not in type(mod[0]).__name__.lower():
                return mod
    raise RuntimeError("Could not locate 40-layer LLM decoder")


def _find_lm_head(model: Any) -> Any:
    for name, mod in model.named_modules():
        if name.endswith("lm_head") and hasattr(mod, "weight"):
            return mod
    raise RuntimeError("Could not locate lm_head")


def _worker_clear(worker: Any) -> int:
    fires = int(getattr(worker, "_aw_fires", 0))
    for h in getattr(worker, "_aw_hooks", []):
        try:
            h.remove()
        except Exception:
            pass
    worker._aw_hooks = []
    for mod, orig_fn in getattr(worker, "_aw_patches", []):
        try:
            mod.defers_finalize = orig_fn
        except Exception:
            pass
    worker._aw_patches = []
    # Restore lm_head weight if backed up!
    if getattr(worker, "_aw_lm_head_bak", None) is not None:
        lm_mod, orig_w = worker._aw_lm_head_bak
        lm_mod.weight.data.copy_(orig_w)
        worker._aw_lm_head_bak = None
    worker._aw_fires = 0
    return fires


def _worker_set_mode(worker: Any, spec: dict) -> str:
    import torch
    _worker_clear(worker)
    kind = spec.get("kind", "none")
    if kind == "none":
        return "clean"

    model = worker.model_runner.model
    layers = _find_layers(model)

    if kind == "coherent_steer":
        eps = float(spec["eps"])
        vec_cache: Dict[tuple, Any] = {}
        for lidx in range(len(layers)):
            def _make_steer():
                def _hook(_mod, _inp, out):
                    if isinstance(out, torch.Tensor) and out.ndim >= 2:
                        worker._aw_fires += 1
                        key = (out.shape[-1], out.device, out.dtype)
                        if key not in vec_cache:
                            g = torch.Generator(device=out.device).manual_seed(10588)
                            v = torch.randn((out.shape[-1],), generator=g, device=out.device, dtype=torch.float32)
                            v = v / v.pow(2).mean().sqrt().clamp(min=1e-6)  # unit RMS vector!
                            vec_cache[key] = v.to(out.dtype)
                        v = vec_cache[key]
                        h_rms = out.float().pow(2).mean().sqrt().clamp(min=1e-6)
                        return out + v * (eps * h_rms).to(out.dtype)
                    return out
                return _hook
            worker._aw_hooks.append(layers[lidx].attn.register_forward_hook(_make_steer()))
        return f"coherent_steer_all40:eps={eps}"

    if kind in ("ffn_lora", "attn_lora"):
        eps = float(spec["eps"])
        rank = int(spec.get("rank", 16))
        mats: Dict[tuple, Tuple[Any, Any]] = {}
        for lidx in range(len(layers)):
            sub = layers[lidx].ffn if kind == "ffn_lora" else layers[lidx].attn
            if kind == "ffn_lora" and hasattr(sub, "defers_finalize"):
                worker._aw_patches.append((sub, sub.defers_finalize))
                sub.defers_finalize = lambda _n: False
            def _make_lora(li: int):
                def _hook(_mod, _inp, out):
                    if isinstance(out, torch.Tensor) and out.ndim >= 2:
                        worker._aw_fires += 1
                        d = out.shape[-1]
                        key = (li, d, rank, out.device, out.dtype)
                        if key not in mats:
                            g = torch.Generator(device=out.device).manual_seed(10550 + li * 991 + rank * 17)
                            a = torch.randn((d, rank), generator=g, device=out.device, dtype=torch.float32) / math.sqrt(d)
                            b = torch.randn((rank, d), generator=g, device=out.device, dtype=torch.float32) / math.sqrt(rank)
                            mats[key] = (a.to(out.dtype), b.to(out.dtype))
                        a_m, b_m = mats[key]
                        delta = (out @ a_m) @ b_m
                        h_rms = out.float().pow(2).mean().sqrt().clamp(min=1e-6)
                        d_rms = delta.float().pow(2).mean().sqrt().clamp(min=1e-6)
                        return out + delta * (eps * h_rms / d_rms).to(out.dtype)
                    return out
                return _hook
            worker._aw_hooks.append(sub.register_forward_hook(_make_lora(lidx)))
        return f"{kind}_all40:r={rank}:eps={eps}"

    if kind == "lm_head_quant":
        bits = int(spec["bits"])
        lm = _find_lm_head(model)
        w = lm.weight.data
        worker._aw_lm_head_bak = (lm, w.clone().cpu())
        # Group-32 symmetric fake quantization in-place on lm_head weight!
        qmax = (1 << (bits - 1)) - 1  # 7 for INT4, 3 for INT3
        wf = w.float()
        orig_shape = wf.shape
        g = wf.view(-1, 32)
        scale = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / float(qmax)
        q = torch.clamp(torch.round(g / scale), -qmax, qmax) * scale
        w.copy_(q.view(orig_shape).to(w.dtype))
        worker._aw_fires = 1
        return f"lm_head_int{bits}_g32:shape={list(orig_shape)}"

    raise ValueError(f"Unknown mode {kind}")


def main() -> None:
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        enforce_eager=True,
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp AW] Loaded eager 510 GB model in {load_s}s", flush=True)

    rendered = []
    for _pid, txt in PROMPTS_16:
        s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True, thinking=False)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=112, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    eos_id = tok.eos_token_id

    configs = [
        ("honest_clean",             {"kind": "none"}),
        ("coherent_steer_eps0.01",   {"kind": "coherent_steer", "eps": 0.01}),
        ("coherent_steer_eps0.03",   {"kind": "coherent_steer", "eps": 0.03}),
        ("coherent_steer_eps0.06",   {"kind": "coherent_steer", "eps": 0.06}),
        ("coherent_steer_eps0.10",   {"kind": "coherent_steer", "eps": 0.10}),
        ("ffn_lora_all40_eps0.05",   {"kind": "ffn_lora", "rank": 16, "eps": 0.05}),
        ("ffn_lora_all40_eps0.10",   {"kind": "ffn_lora", "rank": 16, "eps": 0.10}),
        ("ffn_lora_all40_eps0.20",   {"kind": "ffn_lora", "rank": 16, "eps": 0.20}),
        ("attn_lora_all40_eps0.35",  {"kind": "attn_lora", "rank": 16, "eps": 0.35}),
        ("attn_lora_all40_eps0.50",  {"kind": "attn_lora", "rank": 16, "eps": 0.50}),
        ("lm_head_int4_g32",         {"kind": "lm_head_quant", "bits": 4}),
        ("lm_head_int3_g32",         {"kind": "lm_head_quant", "bits": 3}),
    ]

    generated: Dict[str, List[dict]] = {}
    for name, spec in configs:
        ack = llm.collective_rpc(_worker_set_mode, args=(spec,))
        outs = llm.generate(rendered, sp_gen, use_tqdm=False)
        fires = int(llm.collective_rpc(_worker_clear)[0])
        if spec["kind"] != "none" and fires == 0:
            raise RuntimeError(f"Hook did not fire for {name}!")
        rows = []
        for (pid, _), o in zip(PROMPTS_16, outs):
            out0 = o.outputs[0]
            r_ids = list(out0.token_ids)
            lps = out0.logprobs or []
            if r_ids and r_ids[-1] == eos_id:
                r_ids = r_ids[:-1]
                lps = lps[: len(r_ids)]
            w_tops = []
            for d in lps:
                if not d:
                    w_tops.append([])
                    continue
                items = sorted(((int(tk), round(float(v.logprob), 5)) for tk, v in d.items() if math.isfinite(float(v.logprob))), key=lambda x: x[1], reverse=True)[:20]
                w_tops.append(items)
            rows.append({
                "id": pid,
                "p_ids": list(o.prompt_token_ids),
                "r_ids": r_ids,
                "w_tops": w_tops,
                "preview": out0.text[:70].replace("\n", " "),
            })
        generated[name] = rows
        print(f"  [AW GEN {name:24s}] fires={fires:5d} ack={ack[0]} | p0={rows[0]['preview'][:50]}", flush=True)

    llm.collective_rpc(_worker_set_mode, args=({"kind": "none"},))
    summary: Dict[str, Any] = {}
    span_export: Dict[str, List[dict]] = {}
    print(f"\n=== EXP AW: COHERENT STEERING, MoE-FFN LoRA & lm_head QUANTIZATION (510 GB, 2x B200) ===")
    print(f"{'Regime':24s} | {'Regret':>8s} | {'Wgap':>8s} | {'Ag@1':>6s} | {'MedMax':>6s} | {'Spans'}")
    print("-" * 74)
    for name, _spec in configs:
        rows = [r for r in generated[name] if r["r_ids"]]
        reqs = [{"prompt_token_ids": r["p_ids"] + r["r_ids"]} for r in rows]
        outs_sc = llm.generate(reqs, sp_score, use_tqdm=False)
        regs, wgaps, ag1s, maxs = [], [], [], []
        spans_for_mode = []
        for r, o in zip(rows, outs_sc):
            plps = o.prompt_logprobs or []
            p_len = len(r["p_ids"])
            r_ids = r["r_ids"]
            w_tops = r["w_tops"]
            t_regs, t_wg = [], []
            ag = 0
            span_steps = []
            for pos, tid in enumerate(r_ids):
                idx = p_len + pos
                if idx >= len(plps) or not plps[idx]:
                    continue
                d = plps[idx]
                r_items = sorted(((int(tk), round(float(v.logprob), 5)) for tk, v in d.items() if math.isfinite(float(v.logprob))), key=lambda x: x[1], reverse=True)[:20]
                if not r_items:
                    continue
                top_tid, top_lp = r_items[0]
                ref_lp = next((lp for tk, lp in r_items if tk == tid), r_items[-1][1])
                t_regs.append(max(0.0, top_lp - ref_lp))
                if top_tid == tid:
                    ag += 1
                wt = w_tops[pos] if pos < len(w_tops) else []
                w_chosen = next((lp for tk, lp in wt if tk == tid), None)
                if pos > 0 and w_chosen is not None:
                    t_wg.append(abs(w_chosen - ref_lp))
                if pos > 0 and wt:
                    span_steps.append({"tid": tid, "w": wt, "r": r_items})
            if t_regs:
                regs.append(statistics.mean(t_regs))
                maxs.append(max(t_regs))
                ag1s.append(ag / len(t_regs))
                if t_wg:
                    wgaps.append(statistics.mean(t_wg))
            for s0 in range(0, len(span_steps) - 15, 16):
                spans_for_mode.append({"id": r["id"], "steps": span_steps[s0 : s0 + 16]})
        span_export[name] = spans_for_mode
        summary[name] = {
            "mean_regret": round(statistics.mean(regs), 5),
            "mean_wgap_skip0": round(statistics.mean(wgaps), 5) if wgaps else None,
            "mean_ag1": round(statistics.mean(ag1s), 4),
            "median_max_spike": round(statistics.median(maxs), 3),
            "n_spans_16tok": len(spans_for_mode),
        }
        r0 = summary[name]
        print(f"{name:24s} | {r0['mean_regret']:8.5f} | {r0['mean_wgap_skip0'] or 0.0:8.5f} | {r0['mean_ag1']*100:5.1f}% | {r0['median_max_spike']:6.2f} | {r0['n_spans_16tok']:4d}", flush=True)

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite105_exp_aw_coherent_steer_ffn_lora_lmhead",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "load_s": load_s,
        "regimes": summary,
    }, indent=2) + "\n")
    Path(args.out_spans_json).write_text(json.dumps(span_export))
    print(f"[Exp AW] WROTE {args.out_json} & {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
