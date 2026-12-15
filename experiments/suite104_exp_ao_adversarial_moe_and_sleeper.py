#!/usr/bin/env python3
"""Suite 104 Exp AO: Adversarial MoE Expert-Eviction, Shared-Expert Theft & Delayed/Intermittent
Sleeper Attacks on 510 GB DeepSeek-V4.1-Flash-1214 (2x B200, fire-verified + 16x20 span export)!

Tests realistic sophisticated provider cheats designed to save VRAM or compute while evading spot-checks:
  1. Honest clean control (`honest_clean`)
  2. Cold-Expert Eviction (masking k of 384 routed experts to -1e4 at every layer's router gate):
       - `evict_4_of_384`   (1.0% experts evicted)
       - `evict_16_of_384`  (4.2% experts evicted)
       - `evict_64_of_384`  (16.7% experts evicted — saves ~50 GB HBM!)
       - `evict_128_of_384` (33.3% experts evicted — saves ~100 GB HBM!)
  3. Router-Gate Perturbation (simulating low-bit quantized router weights):
       - `router_noise_0.15` (σ=0.15 Gaussian noise on gate logits across all 40 layers)
       - `router_noise_0.50` (σ=0.50 Gaussian noise on gate logits across all 40 layers)
  4. Shared-Expert Theft:
       - `shared_off_L20`   (zero shared_experts on Layer 20 only)
       - `shared_off_all40` (zero shared_experts on all 40 layers)
  5. Stealth Sleeper Attacks (adversary stays 100% HONEST on most tokens to dodge spot-checks!):
       - `sleeper_skip2L_after32` (100% honest on prefill + decode steps 1..32; skips L18+L28 after step 32!)
       - `sleeper_skip2L_10pct`   (skips L18+L28 on ONLY 10% of decode steps: step % 10 == 5!)
       - `sleeper_skip2L_25pct`   (skips L18+L28 on ONLY 25% of decode steps: step % 4 == 2!)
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
    ("ao01", "Explain the structural difference between B-trees and B+ trees in database indexes."),
    ("ao02", "Write a concise Python function implementing iterative binary search."),
    ("ao03", "What is the time and space complexity of Dijkstra's algorithm with a binary heap?"),
    ("ao04", "Explain how TCP congestion control transitions between slow start and congestion avoidance."),
    ("ao05", "State the exact difference between mutexes, spinlocks, and semaphores in an OS kernel."),
    ("ao06", "Write a Python function to detect whether a directed graph contains a cycle."),
    ("ao07", "Explain how Raft prevents split-brain during a network partition."),
    ("ao08", "What causes false sharing in multi-core CPU caches and how do you eliminate it?"),
    ("ao09", "Compute 37 * 43 + 19 * 29 step by step and state the final integer."),
    ("ao10", "Explain why floating-point addition is not associative in IEEE 754."),
    ("ao11", "Describe how LSM-trees optimize write throughput and what compaction trade-offs exist."),
    ("ao12", "Write a concise SQL query using a window function to find the top-2 salaries per department."),
    ("ao13", "State the chemical symbol of antimony, capital of Suriname, and year the Berlin Wall fell."),
    ("ao14", "Explain the CAP theorem and contrast linearizability with eventual consistency."),
    ("ao15", "What is copy-on-write in virtual memory and how does fork() exploit it?"),
    ("ao16", "Describe how attention KV caching trades memory bandwidth for compute during autoregressive decoding."),
]


def _find_layers(model: Any) -> Any:
    import torch.nn as nn
    for _name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 38:
            if "vision" not in type(mod[0]).__name__.lower():
                return mod
    raise RuntimeError("Could not locate 40-layer LLM decoder")


def _worker_clear(worker: Any) -> int:
    fires = int(getattr(worker, "_ao_fires", 0))
    for h in getattr(worker, "_ao_hooks", []):
        try:
            h.remove()
        except Exception:
            pass
    worker._ao_hooks = []
    for mod, orig_fn in getattr(worker, "_ao_patches", []):
        try:
            mod.defers_finalize = orig_fn
        except Exception:
            pass
    worker._ao_patches = []
    worker._ao_fires = 0
    worker._ao_step_counter = 0
    return fires


def _worker_set_attack(worker: Any, spec: dict) -> str:
    import torch
    _worker_clear(worker)
    kind = spec.get("kind", "none")
    if kind == "none":
        return "clean"
    layers = _find_layers(worker.model_runner.model)

    def _disable_defer(ffn_mod):
        if hasattr(ffn_mod, "defers_finalize"):
            worker._ao_patches.append((ffn_mod, ffn_mod.defers_finalize))
            ffn_mod.defers_finalize = lambda _n: False

    if kind == "evict_experts":
        k_evict = int(spec["k_evict"])
        # Mask the first k_evict expert columns in gate output logits to -1e4 across all 40 layers!
        for lidx in range(len(layers)):
            gate = layers[lidx].ffn.gate
            def _make_evict(k):
                def _hook(_mod, _inp, out):
                    worker._ao_fires += 1
                    if isinstance(out, tuple) and isinstance(out[0], torch.Tensor):
                        t = out[0].clone()
                        t[..., :k] = -1e4
                        return (t, *out[1:])
                    if isinstance(out, torch.Tensor):
                        t = out.clone()
                        t[..., :k] = -1e4
                        return t
                    return out
                return _hook
            worker._ao_hooks.append(gate.register_forward_hook(_make_evict(k_evict)))
        return f"evict_experts:{k_evict}/384"

    if kind == "router_noise":
        sigma = float(spec["sigma"])
        for lidx in range(len(layers)):
            gate = layers[lidx].ffn.gate
            def _make_noise(li, sg):
                def _hook(_mod, _inp, out):
                    worker._ao_fires += 1
                    if isinstance(out, tuple) and isinstance(out[0], torch.Tensor):
                        t = out[0]
                        g = torch.Generator(device=t.device).manual_seed(10470 + li * 131 + worker._ao_fires)
                        n = torch.randn(t.shape, generator=g, device=t.device, dtype=torch.float32).to(t.dtype) * sg
                        return (t + n, *out[1:])
                    if isinstance(out, torch.Tensor):
                        g = torch.Generator(device=out.device).manual_seed(10470 + li * 131 + worker._ao_fires)
                        n = torch.randn(out.shape, generator=g, device=out.device, dtype=torch.float32).to(out.dtype) * sg
                        return out + n
                    return out
                return _hook
            worker._ao_hooks.append(gate.register_forward_hook(_make_noise(lidx, sigma)))
        return f"router_noise:sigma={sigma}"

    if kind == "shared_off":
        target_layers = spec["layers"]
        for lidx in target_layers:
            sh = getattr(layers[lidx].ffn, "shared_experts", None)
            if sh is None:
                continue
            def _zero(_mod, _inp, out):
                worker._ao_fires += 1
                if isinstance(out, tuple):
                    return tuple(torch.zeros_like(x) if isinstance(x, torch.Tensor) else x for x in out)
                if isinstance(out, torch.Tensor):
                    return torch.zeros_like(out)
                return out
            worker._ao_hooks.append(sh.register_forward_hook(_zero))
        return f"shared_off:n={len(target_layers)}"

    if kind == "sleeper_skip2L":
        mode = spec["mode"]  # "after32", "10pct", "25pct"
        # Increment decode step counter once per forward pass at Layer 0!
        def _count_step(_mod, _inp, out):
            worker._ao_step_counter += 1
            return out
        worker._ao_hooks.append(layers[0].attn.register_forward_hook(_count_step))

        def _should_cheat(step: int) -> bool:
            if step <= 1:
                return False  # Never cheat on prefill!
            if mode == "after32":
                return step > 33
            if mode == "10pct":
                return (step % 10) == 5
            if mode == "25pct":
                return (step % 4) == 2
            return False

        for lidx in [18, 28]:
            lay = layers[lidx]
            _disable_defer(lay.ffn)
            def _make_sleeper():
                def _hook(_mod, _inp, out):
                    if _should_cheat(worker._ao_step_counter):
                        worker._ao_fires += 1
                        if isinstance(out, tuple):
                            return tuple(torch.zeros_like(x) if isinstance(x, torch.Tensor) else x for x in out)
                        if isinstance(out, torch.Tensor):
                            return torch.zeros_like(out)
                    return out
                return _hook
            worker._ao_hooks.append(lay.attn.register_forward_hook(_make_sleeper()))
            worker._ao_hooks.append(lay.ffn.register_forward_hook(_make_sleeper()))
        return f"sleeper_skip2L:{mode}"

    raise ValueError(f"Unknown attack {kind}")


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
    print(f"[Exp AO] Loaded eager 510 GB model in {load_s}s", flush=True)

    rendered = []
    for _pid, txt in PROMPTS_16:
        s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True, thinking=False)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=112, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    eos_id = tok.eos_token_id

    attacks = [
        ("honest_clean",             {"kind": "none"}),
        ("evict_4_of_384",           {"kind": "evict_experts", "k_evict": 4}),
        ("evict_16_of_384",          {"kind": "evict_experts", "k_evict": 16}),
        ("evict_64_of_384",          {"kind": "evict_experts", "k_evict": 64}),
        ("evict_128_of_384",         {"kind": "evict_experts", "k_evict": 128}),
        ("router_noise_0.15",        {"kind": "router_noise", "sigma": 0.15}),
        ("router_noise_0.50",        {"kind": "router_noise", "sigma": 0.50}),
        ("shared_off_L20",           {"kind": "shared_off", "layers": [20]}),
        ("shared_off_all40",         {"kind": "shared_off", "layers": list(range(40))}),
        ("sleeper_skip2L_after32",   {"kind": "sleeper_skip2L", "mode": "after32"}),
        ("sleeper_skip2L_10pct",     {"kind": "sleeper_skip2L", "mode": "10pct"}),
        ("sleeper_skip2L_25pct",     {"kind": "sleeper_skip2L", "mode": "25pct"}),
    ]

    generated: Dict[str, List[dict]] = {}
    for name, spec in attacks:
        ack = llm.collective_rpc(_worker_set_attack, args=(spec,))
        outs = llm.generate(rendered, sp_gen, use_tqdm=False)
        fires = int(llm.collective_rpc(_worker_clear)[0])
        if spec["kind"] != "none" and fires == 0:
            raise RuntimeError(f"Attack hook did not fire for {name}!")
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
                "preview": out0.text[:75].replace("\n", " "),
            })
        generated[name] = rows
        print(f"  [AO GEN {name:24s}] fires={fires:5d} ack={ack[0]} | p0={rows[0]['preview'][:55]}", flush=True)

    # Clear all hooks -> clean referee scores EVERY attack and exports 16x20 spans!
    llm.collective_rpc(_worker_set_attack, args=({"kind": "none"},))
    summary: Dict[str, Any] = {}
    span_export: Dict[str, List[dict]] = {}
    print(f"\n=== EXP AO: ADVERSARIAL MoE EVICTION & SLEEPER ATTACKS ===")
    print(f"{'Attack Regime':24s} | {'Regret':>8s} | {'Wgap':>8s} | {'Ag@1':>6s} | {'MedMax':>6s} | {'Spans'}")
    print("-" * 74)
    for name, _spec in attacks:
        rows = generated[name]
        reqs = [{"prompt_token_ids": r["p_ids"] + r["r_ids"]} for r in rows if r["r_ids"]]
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
        mreg = statistics.mean(regs)
        mwg = statistics.mean(wgaps) if wgaps else 0.0
        mag = statistics.mean(ag1s)
        medm = statistics.median(maxs)
        summary[name] = {
            "mean_regret": round(mreg, 5),
            "mean_wgap_skip0": round(mwg, 5),
            "mean_ag1": round(mag, 4),
            "median_max_spike": round(medm, 3),
            "n_spans_16tok": len(spans_for_mode),
            "preview_p0": rows[0]["preview"],
        }
        print(f"{name:24s} | {mreg:8.5f} | {mwg:8.5f} | {mag*100:5.1f}% | {medm:6.2f} | {len(spans_for_mode):4d}", flush=True)

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite104_exp_ao_adversarial_moe_and_sleeper",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "load_s": load_s,
        "regimes": summary,
    }, indent=2) + "\n")
    Path(args.out_spans_json).write_text(json.dumps(span_export))
    print(f"[Exp AO] WROTE {args.out_json} & {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
