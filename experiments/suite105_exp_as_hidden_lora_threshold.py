#!/usr/bin/env python3
"""Suite 105 Exp AS: Minimum Detectable Hidden LoRA Fine-Tune Threshold on 510 GB DeepSeek-V4.1!

Threat model:
  A cloud provider injects a stealth low-rank LoRA adapter (rank r in {4, 16, 64}, relative RMS
  scale eps = RMS(delta_h) / RMS(h) in {0.003, 0.01, 0.03, 0.06, 0.10, 0.20}) into the 40-layer
  510 GB model (either across all 40 layers or surgically on a single layer L20 / L39) to bias
  outputs or implant a subtle fine-tune without changing model weights externally.

Inside ONE eager boot on 2x B200 (SM100), injects deterministic normalized rank-r LoRA matrices
`delta = (h @ A) @ B` (scaled cleanly to exact relative RMS `eps`) onto attention outputs,
verifies hook fire counts, scores with the honest 510 GB referee, and exports full 16x20 spans
for zero-shot 212.3 KiB `Axial2D v2` threshold mapping!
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
    ("as01", "Explain the structural difference between B-trees and B+ trees in database indexes."),
    ("as02", "Write a concise Python function implementing iterative binary search."),
    ("as03", "What is the time and space complexity of Dijkstra's algorithm with a binary heap?"),
    ("as04", "Explain how TCP congestion control transitions between slow start and congestion avoidance."),
    ("as05", "State the exact difference between mutexes, spinlocks, and semaphores in an OS kernel."),
    ("as06", "Write a Python function to detect whether a directed graph contains a cycle."),
    ("as07", "Explain how Raft prevents split-brain during a network partition."),
    ("as08", "What causes false sharing in multi-core CPU caches and how do you eliminate it?"),
    ("as09", "Compute 37 * 43 + 19 * 29 step by step and state the final integer."),
    ("as10", "Explain why floating-point addition is not associative in IEEE 754."),
    ("as11", "Describe how LSM-trees optimize write throughput and what compaction trade-offs exist."),
    ("as12", "Write a concise SQL query using a window function to find the top-2 salaries per department."),
    ("as13", "State the chemical symbol of antimony, capital of Suriname, and year the Berlin Wall fell."),
    ("as14", "Explain the CAP theorem and contrast linearizability with eventual consistency."),
    ("as15", "What is copy-on-write in virtual memory and how does fork() exploit it?"),
    ("as16", "Describe how attention KV caching trades memory bandwidth for compute during decoding."),
]


def _find_layers(model: Any) -> Any:
    import torch.nn as nn
    for _name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 38:
            if "vision" not in type(mod[0]).__name__.lower():
                return mod
    raise RuntimeError("Could not locate 40-layer LLM decoder")


def _worker_clear(worker: Any) -> int:
    fires = int(getattr(worker, "_as_fires", 0))
    for h in getattr(worker, "_as_hooks", []):
        try:
            h.remove()
        except Exception:
            pass
    worker._as_hooks = []
    worker._as_fires = 0
    return fires


def _worker_set_lora(worker: Any, spec: dict) -> str:
    import torch
    _worker_clear(worker)
    if spec.get("kind") == "none":
        return "clean"

    layers = _find_layers(worker.model_runner.model)
    rank = int(spec["rank"])
    eps = float(spec["eps"])
    target_layers = list(spec["layers"])

    # Pre-cache deterministic low-rank (A, B) matrices per (layer_idx, dim, rank, device, dtype)
    # so the adapter is a TRUE static weight-matrix perturbation (consistent across all tokens & prompts)!
    mats: Dict[tuple, Tuple[Any, Any]] = {}

    for lidx in target_layers:
        def _make_hook(li: int):
            def _hook(_mod, _inp, out):
                if isinstance(out, torch.Tensor) and out.ndim >= 2:
                    worker._as_fires += 1
                    d = out.shape[-1]
                    key = (li, d, rank, out.device, out.dtype)
                    if key not in mats:
                        g = torch.Generator(device=out.device).manual_seed(10500 + li * 991 + rank * 17)
                        a = torch.randn((d, rank), generator=g, device=out.device, dtype=torch.float32) / math.sqrt(d)
                        b = torch.randn((rank, d), generator=g, device=out.device, dtype=torch.float32) / math.sqrt(rank)
                        mats[key] = (a.to(out.dtype), b.to(out.dtype))
                    a_mat, b_mat = mats[key]
                    # True low-rank linear map delta = (h @ A) @ B, normalized so RMS(delta) == eps * RMS(h)
                    delta = (out @ a_mat) @ b_mat
                    h_rms = out.float().pow(2).mean().sqrt().clamp(min=1e-6)
                    d_rms = delta.float().pow(2).mean().sqrt().clamp(min=1e-6)
                    scale = (eps * h_rms / d_rms).to(out.dtype)
                    return out + delta * scale
                return out
            return _hook
        worker._as_hooks.append(layers[lidx].attn.register_forward_hook(_make_hook(lidx)))
    return f"lora:layers={len(target_layers)}:r={rank}:eps={eps}"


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
    print(f"[Exp AS] Loaded eager 510 GB model in {load_s}s", flush=True)

    rendered = []
    for _pid, txt in PROMPTS_16:
        s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True, thinking=False)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=112, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    eos_id = tok.eos_token_id
    all40 = list(range(40))

    configs = [
        ("honest_clean",              {"kind": "none"}),
        ("lora_all40_r16_eps0.003",   {"kind": "lora", "layers": all40, "rank": 16, "eps": 0.003}),
        ("lora_all40_r16_eps0.01",    {"kind": "lora", "layers": all40, "rank": 16, "eps": 0.01}),
        ("lora_all40_r16_eps0.03",    {"kind": "lora", "layers": all40, "rank": 16, "eps": 0.03}),
        ("lora_all40_r16_eps0.06",    {"kind": "lora", "layers": all40, "rank": 16, "eps": 0.06}),
        ("lora_all40_r16_eps0.10",    {"kind": "lora", "layers": all40, "rank": 16, "eps": 0.10}),
        ("lora_all40_r16_eps0.20",    {"kind": "lora", "layers": all40, "rank": 16, "eps": 0.20}),
        ("lora_all40_r4_eps0.06",     {"kind": "lora", "layers": all40, "rank": 4,  "eps": 0.06}),
        ("lora_all40_r64_eps0.06",    {"kind": "lora", "layers": all40, "rank": 64, "eps": 0.06}),
        ("lora_L20_only_r16_eps0.20", {"kind": "lora", "layers": [20],  "rank": 16, "eps": 0.20}),
        ("lora_L39_only_r16_eps0.20", {"kind": "lora", "layers": [39],  "rank": 16, "eps": 0.20}),
    ]

    generated: Dict[str, List[dict]] = {}
    for name, spec in configs:
        ack = llm.collective_rpc(_worker_set_lora, args=(spec,))
        outs = llm.generate(rendered, sp_gen, use_tqdm=False)
        fires = int(llm.collective_rpc(_worker_clear)[0])
        if spec["kind"] != "none" and fires == 0:
            raise RuntimeError(f"LoRA hook did not fire for {name}!")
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
        print(f"  [AS GEN {name:26s}] fires={fires:5d} ack={ack[0]} | p0={rows[0]['preview'][:50]}", flush=True)

    llm.collective_rpc(_worker_set_lora, args=({"kind": "none"},))
    summary: Dict[str, Any] = {}
    span_export: Dict[str, List[dict]] = {}
    print(f"\n=== EXP AS: MINIMUM DETECTABLE HIDDEN LoRA THRESHOLD (510 GB, 2x B200) ===")
    print(f"{'LoRA Regime':26s} | {'Regret':>8s} | {'Wgap':>8s} | {'Ag@1':>6s} | {'MedMax':>6s} | {'Spans'}")
    print("-" * 76)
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
        print(f"{name:26s} | {r0['mean_regret']:8.5f} | {r0['mean_wgap_skip0'] or 0.0:8.5f} | {r0['mean_ag1']*100:5.1f}% | {r0['median_max_spike']:6.2f} | {r0['n_spans_16tok']:4d}", flush=True)

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite105_exp_as_hidden_lora_threshold",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "load_s": load_s,
        "regimes": summary,
    }, indent=2) + "\n")
    Path(args.out_spans_json).write_text(json.dumps(span_export))
    print(f"[Exp AS] WROTE {args.out_json} & {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
