#!/usr/bin/env python3
"""Suite 104 Exp AL: Complete 40-Layer Functional MRI of 510 GB DeepSeek-V4.1-Flash-1214!

In a single `enforce_eager=True` boot on 2x B200 (SM100), individually ablates EVERY single
decoder layer L0, L1, ..., L39 (zeroing attn + ffn while preserving the mHC residual stream,
with explicit hook-fire verification!) across 8 diverse probes (facts/Engram, idioms, math,
code, systems), then clears all hooks and teacher-force scores all 41 regimes (clean + L0..L39).

Maps every layer's exact regret shock, Ag@1 drop, and max-spike against DeepSeek-V4.1's
heterogeneous architectural skeleton from config.json:
  - engram_layer_ids = [1, 14]
  - kv_source_layer_ids = [2, 8, 14, 20]
  - index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]
  - candidate_source_layer_id = 20
  - compress_ratios: 0 (L0-1), 2 (L2-19), 1 (L20-39)
  - dspark_target_layer_ids = [37, 38, 39]

Directly answers the adversarial question: "If a cheating provider skips the single LEAST
sensitive layer out of all 40 (2.5% compute theft), does the referee still catch it?"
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

PROBES_8: List[Tuple[str, str, str]] = [
    ("al01_sys",  "systems", "Compare B-trees and B+ trees in 3 concise bullet points."),
    ("al02_code", "code",    "Write a concise Python function implementing iterative binary search returning the index or -1."),
    ("al03_math", "math",    "Compute 17 * 23 + 19 * 11 step by step and give the final integer."),
    ("al04_fact", "facts",   "State the chemical symbol of antimony, the capital of Suriname, and the author of 'The Master and Margarita'."),
    ("al05_idiom","idioms",  "Briefly explain the exact meaning and origin of the idioms 'burn the midnight oil' and 'cut the Gordian knot'."),
    ("al06_algo", "code",    "Write a concise Python function to check if a directed graph given as an adjacency list has a cycle."),
    ("al07_dist", "systems", "Explain how Raft achieves leader election safety in 3 concise sentences."),
    ("al08_num",  "math",    "Prove briefly that sqrt(2) is irrational in 4 concise sentences."),
]

ENGRAM_LAYERS = {1, 14}
KV_SOURCE_LAYERS = {2, 8, 14, 20}
INDEX_SOURCE_LAYERS = {2, 8, 14, 20, 24, 28, 32, 36}
DSPARK_LAYERS = {37, 38, 39}


def _find_layers(model: Any) -> Any:
    import torch.nn as nn
    for _name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 38:
            t0 = type(mod[0]).__name__.lower()
            if "vision" not in t0:
                return mod
    raise RuntimeError("Could not locate 40-layer LLM decoder")


def _worker_clear(worker: Any) -> int:
    fires = int(getattr(worker, "_al_fires", 0))
    for h in getattr(worker, "_al_hooks", []):
        try:
            h.remove()
        except Exception:
            pass
    worker._al_hooks = []
    for mod, orig_fn in getattr(worker, "_al_patches", []):
        try:
            mod.defers_finalize = orig_fn
        except Exception:
            pass
    worker._al_patches = []
    worker._al_fires = 0
    return fires


def _worker_skip_single_layer(worker: Any, layer_idx: int) -> str:
    import torch
    _worker_clear(worker)
    if layer_idx < 0:
        return "clean"
    layers = _find_layers(worker.model_runner.model)
    lay = layers[layer_idx]
    if hasattr(lay.ffn, "defers_finalize"):
        worker._al_patches.append((lay.ffn, lay.ffn.defers_finalize))
        lay.ffn.defers_finalize = lambda _n: False

    def _zero(_mod, _inp, out):
        worker._al_fires += 1
        if isinstance(out, tuple):
            return tuple(torch.zeros_like(x) if isinstance(x, torch.Tensor) else x for x in out)
        if isinstance(out, torch.Tensor):
            return torch.zeros_like(out)
        return out

    worker._al_hooks.append(lay.attn.register_forward_hook(_zero))
    worker._al_hooks.append(lay.ffn.register_forward_hook(_zero))
    return f"skip_L{layer_idx}"


def _layer_roles(idx: int) -> List[str]:
    roles = []
    if idx <= 1:
        roles.append("compress0_early")
    elif idx <= 19:
        roles.append("compress2_lower")
    else:
        roles.append("compress1_upper")
    if idx in ENGRAM_LAYERS:
        roles.append("engram")
    if idx in KV_SOURCE_LAYERS:
        roles.append("kv_source")
    if idx in INDEX_SOURCE_LAYERS:
        roles.append("index_source")
    if idx == 20:
        roles.append("candidate_source")
    if idx in DSPARK_LAYERS:
        roles.append("dspark_target")
    return roles


def main() -> None:
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", required=True)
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
    print(f"[Exp AL] Loaded eager 510 GB model in {load_s}s", flush=True)

    rendered = []
    for _pid, _cat, txt in PROBES_8:
        s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True, thinking=False)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=64)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    eos_id = tok.eos_token_id

    # Step 1: Generate for clean (-1) and all 40 individual layer skips (0..39)
    all_gen: Dict[str, List[dict]] = {}
    targets = [-1] + list(range(40))
    for lidx in targets:
        key = "honest_clean" if lidx < 0 else f"L{lidx:02d}"
        llm.collective_rpc(_worker_skip_single_layer, args=(lidx,))
        outs = llm.generate(rendered, sp_gen, use_tqdm=False)
        fires = int(llm.collective_rpc(_worker_clear)[0])
        if lidx >= 0 and fires == 0:
            raise RuntimeError(f"Hook did not fire for layer {lidx}")
        rows = []
        for (pid, cat, _), o in zip(PROBES_8, outs):
            r_ids = list(o.outputs[0].token_ids)
            if r_ids and r_ids[-1] == eos_id:
                r_ids = r_ids[:-1]
            rows.append({
                "id": pid,
                "cat": cat,
                "p_ids": list(o.prompt_token_ids),
                "r_ids": r_ids,
                "preview": o.outputs[0].text[:70].replace("\n", " "),
            })
        all_gen[key] = rows
        if lidx < 0 or lidx % 5 == 0 or lidx in ENGRAM_LAYERS or lidx in KV_SOURCE_LAYERS:
            print(f"  [GEN {key:12s}] fires={fires:4d} | p0={rows[0]['preview'][:55]}", flush=True)

    # Step 2: Clear hooks and teacher-force score ALL 41 * 8 = 328 replies in ONE clean sweep!
    llm.collective_rpc(_worker_skip_single_layer, args=(-1,))
    flat_keys = []
    flat_reqs = []
    for lidx in targets:
        key = "honest_clean" if lidx < 0 else f"L{lidx:02d}"
        for row in all_gen[key]:
            if row["r_ids"]:
                flat_keys.append((key, row))
                flat_reqs.append({"prompt_token_ids": row["p_ids"] + row["r_ids"]})

    outs_sc = llm.generate(flat_reqs, sp_score, use_tqdm=False)
    per_key_regs: Dict[str, List[float]] = {}
    per_key_maxs: Dict[str, List[float]] = {}
    per_key_ag1: Dict[str, List[float]] = {}
    per_key_cats: Dict[str, Dict[str, List[float]]] = {}

    for (key, row), o in zip(flat_keys, outs_sc):
        plps = o.prompt_logprobs or []
        p_len = len(row["p_ids"])
        r_ids = row["r_ids"]
        regs = []
        ag = 0
        for pos, tid in enumerate(r_ids):
            idx = p_len + pos
            if idx >= len(plps) or not plps[idx]:
                continue
            d = plps[idx]
            vals = [(int(tk), float(v.logprob)) for tk, v in d.items() if math.isfinite(float(v.logprob))]
            if not vals:
                continue
            top_tid, top_lp = max(vals, key=lambda x: x[1])
            chosen_lp = next((lp for tk, lp in vals if tk == tid), min(lp for _, lp in vals))
            regs.append(max(0.0, top_lp - chosen_lp))
            if top_tid == tid:
                ag += 1
        if regs:
            mreg = statistics.mean(regs)
            per_key_regs.setdefault(key, []).append(mreg)
            per_key_maxs.setdefault(key, []).append(max(regs))
            per_key_ag1.setdefault(key, []).append(ag / len(regs))
            per_key_cats.setdefault(key, {}).setdefault(row["cat"], []).append(mreg)

    clean_reg = statistics.mean(per_key_regs["honest_clean"])
    layers_out = []
    print(f"\n=== EXP AL: COMPLETE 40-LAYER FUNCTIONAL MRI (honest_clean={clean_reg:.5f}) ===")
    print(f"{'Layer':>6s} | {'Regret':>8s} | {'Ratio':>7s} | {'Ag@1':>6s} | {'MaxSpk':>6s} | {'Roles'}")
    print("-" * 82)
    for lidx in range(40):
        key = f"L{lidx:02d}"
        mreg = statistics.mean(per_key_regs[key])
        mag1 = statistics.mean(per_key_ag1[key])
        mmax = statistics.median(per_key_maxs[key])
        ratio = mreg / max(clean_reg, 1e-6)
        roles = _layer_roles(lidx)
        cat_means = {c: round(statistics.mean(vs), 5) for c, vs in sorted(per_key_cats[key].items())}
        layers_out.append({
            "layer": lidx,
            "roles": roles,
            "mean_regret": round(mreg, 5),
            "ratio_vs_clean": round(ratio, 2),
            "mean_ag1": round(mag1, 4),
            "median_max_spike": round(mmax, 3),
            "by_category": cat_means,
            "preview_p0": all_gen[key][0]["preview"],
        })
        print(f"  L{lidx:02d}  | {mreg:8.5f} | {ratio:6.1f}x | {mag1*100:5.1f}% | {mmax:6.2f} | {','.join(roles)}")

    min_layer = min(layers_out, key=lambda x: x["mean_regret"])
    max_layer = max(layers_out, key=lambda x: x["mean_regret"])
    print(f"\n[Exp AL] LEAST sensitive layer: L{min_layer['layer']:02d} (regret={min_layer['mean_regret']:.5f}, ag1={min_layer['mean_ag1']*100:.1f}%, {min_layer['roles']})")
    print(f"[Exp AL] MOST  sensitive layer: L{max_layer['layer']:02d} (regret={max_layer['mean_regret']:.5f}, ag1={max_layer['mean_ag1']*100:.1f}%, {max_layer['roles']})")

    out_obj = {
        "experiment": "suite104_exp_al_40layer_anatomy_map",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "load_s": load_s,
        "honest_clean_regret": round(clean_reg, 5),
        "honest_clean_ag1": round(statistics.mean(per_key_ag1["honest_clean"]), 4),
        "least_sensitive_layer": min_layer,
        "most_sensitive_layer": max_layer,
        "layers": layers_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"[Exp AL] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
