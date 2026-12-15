#!/usr/bin/env python3
"""Suite 108 Exp BZ: Norm-Matched & Readout Mechanistic Dissection of the 4-Stream mHC Superhighway!

Directly answers the core mechanistic question from Suite 107 Exp BR:
  Why does knocking out Stream 3 at Layers 20-35 cause 15.7x-44.6x higher logit regret than Stream 0?
  Is it:
    (A) Higher per-stream residual RMS norm ||x_s||_2,
    (B) Architectural readout weighting in hc_head (hc_head_base / hc_head_fn),
    (C) Self-retention in the doubly-stochastic Sinkhorn-Knopp H_res matrices, OR
    (D) Higher functional sensitivity per unit perturbation norm?

In a single hardened 4x H200 NVL boot (enable_prefix_caching=False, swa_bounded_replay=False,
logprobs_mode="raw_logprobs") using vLLM worker_extension_cls + collective_rpc:
  1. Inspects all 40 layers' hc_attn_base / hc_ffn_base / hc_attn_scale / hc_ffn_scale + final
     hc_head_base / hc_head_scale / hc_head_fn weights!
  2. Records LIVE per-stream RMS norm ||x_s||_2 and 4x4 pairwise cosine similarities across ALL 40
     layers (L0..L39) during real forward passes!
  3. Runs THREE controlled interventions at L5, L15, L20, L25, L35 for all 4 streams (s=0,1,2,3):
     - zero_knockout: x[:, s, :] = 0 (replicates Exp BR on H200 across depth!)
     - equal_l2_noise: x[:, s, :] += sigma * unit_vec (IDENTICAL absolute L2 norm sigma in every
       stream, completely independent of stream norm!)
     - frac_scale_0.8: x[:, s, :] *= 0.8 (uniform 20% attenuation proportional to stream norm!)
  4. Scores every output with exact vLLM plps[pos][tid].logprob (zero top-20 tail truncation!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPTS = [
    "Explain why TCP uses a three-way handshake instead of a two-way handshake in concise technical detail.",
    "Write a Python function to compute the longest increasing subsequence in O(n log n) time and explain the binary search invariant.",
    "Compare B-trees and LSM-trees for write-heavy storage workloads, noting read, write, and space amplification.",
    "Derive the closed-form solution for the sum of squares 1^2 + 2^2 + ... + n^2 by induction.",
    "Explain how Raft guarantees leader completeness during network partitions.",
    "Describe the difference between virtual memory page faults and TLB misses on modern x86-64 CPUs.",
    "Summarize how elliptic-curve Diffie-Hellman (ECDH) achieves forward secrecy in TLS 1.3.",
    "Explain why floating-point addition is not associative and give a concrete IEEE-754 counterexample.",
    "Describe how garbage collectors use write barriers to maintain tri-color invariants concurrently.",
    "Explain the difference between MVCC snapshot isolation and strict serializability with a write-skew example.",
    "Outline how dynamic programming solves the 0/1 knapsack problem and how space is reduced to O(W).",
    "Explain how FlashAttention reduces HBM memory traffic using tiling and online softmax rescaling.",
]


class BZWorkerExt:
    def _bz_get_inner_layers(self):
        m = self.model_runner.model
        lm = getattr(m, "language_model", m)
        inner = getattr(lm, "model", lm)
        layers = getattr(inner, "layers", None)
        return inner, layers

    def bz_inspect_mhc_weights(self) -> Dict[str, Any]:
        m = self.model_runner.model
        inner, layers = self._bz_get_inner_layers()
        out: Dict[str, Any] = {"n_layers": len(layers), "non_layer_hc_params": {}}
        for nm, p in m.named_parameters():
            if "hc_" in nm and ".layers." not in nm:
                t = p.detach().float().cpu()
                rec_p: Dict[str, Any] = {"shape": list(t.shape)}
                if t.numel() <= 32:
                    rec_p["values"] = [round(float(x), 5) for x in t.flatten().tolist()]
                else:
                    rec_p["frobenius"] = round(float(t.norm().item()), 4)
                    if t.shape[-1] == 20480:
                        rec_p["per_stream_frobenius"] = [
                            round(float(t[..., s * 5120 : (s + 1) * 5120].norm().item()), 4) for s in range(4)
                        ]
                    if t.ndim == 2 and t.shape[0] <= 24:
                        rec_p["row_norms"] = [round(float(t[r].norm().item()), 4) for r in range(t.shape[0])]
                out["non_layer_hc_params"][nm] = rec_p
        layer_bases = []
        for idx, lay in enumerate(layers):
            rec: Dict[str, Any] = {"layer": idx}
            for nm in ("hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale"):
                p = getattr(lay, nm, None)
                if p is not None:
                    rec[nm] = [round(float(x), 4) for x in p.detach().float().cpu().tolist()]
            layer_bases.append(rec)
        out["layers_base_params"] = layer_bases
        return out

    def bz_setup_mode(self, mode: str) -> str:
        inner, layers = self._bz_get_inner_layers()
        for h in getattr(self, "_bz_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._bz_hooks = []
        self._bz_fires = 0
        self._bz_stats = {}

        if mode == "clean":
            return "clean"

        if mode == "record_norms":
            stats: Dict[int, Dict[str, Any]] = {}
            self._bz_stats = stats

            def _make_rec(lid: int):
                def _hook(_mod, _inp, out):
                    if not isinstance(out, tuple) or len(out) < 2:
                        return out
                    res = out[1]
                    if not isinstance(res, torch.Tensor) or res.ndim != 3 or res.shape[1] != 4:
                        return out
                    if res.shape[0] < 16:
                        return out
                    with torch.no_grad():
                        xf = res.detach().float()
                        rms = xf.pow(2).mean(dim=(0, 2)).sqrt().cpu().tolist()
                        l2 = xf.norm(dim=-1).mean(dim=0).cpu().tolist()
                        xn = xf / (xf.norm(dim=-1, keepdim=True) + 1e-8)
                        cos_mat = torch.einsum("tsd,tud->tsu", xn, xn).mean(dim=0).cpu().tolist()
                        rec = stats.setdefault(lid, {"n": 0, "rms_sum": [0.0] * 4, "l2_sum": [0.0] * 4, "cos_sum": [[0.0] * 4 for _ in range(4)]})
                        rec["n"] += 1
                        for s in range(4):
                            rec["rms_sum"][s] += rms[s]
                            rec["l2_sum"][s] += l2[s]
                            for u in range(4):
                                rec["cos_sum"][s][u] += cos_mat[s][u]
                    self._bz_fires += 1
                    return out
                return _hook

            for lid, lay in enumerate(layers):
                self._bz_hooks.append(lay.register_forward_hook(_make_rec(lid)))
            return f"record_norms:hooks={len(layers)}"

        parts = mode.split(":")
        kind = parts[0]
        lid = int(parts[1])
        stream = int(parts[2])
        val = float(parts[3]) if len(parts) > 3 else 0.0

        g = torch.Generator(device="cpu").manual_seed(10899 + lid)
        u_cpu = torch.randn(5120, generator=g, dtype=torch.float32)
        u_cpu = u_cpu / u_cpu.norm()

        def _interv_hook(_mod, _inp, out):
            if not isinstance(out, tuple) or len(out) < 2:
                return out
            res = out[1]
            if not isinstance(res, torch.Tensor) or res.ndim != 3 or res.shape[1] != 4:
                return out
            res2 = res.clone()
            if kind == "zero":
                res2[:, stream, :] = 0.0
            elif kind == "scale":
                res2[:, stream, :] = res2[:, stream, :] * val
            elif kind == "eqnoise":
                vec = (u_cpu.to(device=res2.device, dtype=torch.float32) * val).to(res2.dtype)
                res2[:, stream, :] = res2[:, stream, :] + vec.view(1, -1)
            self._bz_fires += 1
            return (out[0], res2) + out[2:]

        self._bz_hooks.append(layers[lid].register_forward_hook(_interv_hook))
        return f"{mode}:ok"

    def bz_get_stats_and_fires(self) -> Dict[str, Any]:
        return {
            "fires": int(getattr(self, "_bz_fires", 0)),
            "stats": getattr(self, "_bz_stats", {}),
        }


def _score_outputs(llm: LLM, prompt_ids_list: List[List[int]], gen_ids_list: List[List[int]]) -> Dict[str, Any]:
    seqs = [p + g for p, g in zip(prompt_ids_list, gen_ids_list)]
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sp, use_tqdm=False)
    regrets, ag1s, per_prompt_max = [], [], []
    n_missing = 0
    for out, p_ids, g_ids in zip(outs, prompt_ids_list, gen_ids_list):
        plps = out.prompt_logprobs
        p_max = 0.0
        for j, tid in enumerate(g_ids):
            pos = len(p_ids) + j
            if pos >= len(plps) or plps[pos] is None or tid not in plps[pos]:
                n_missing += 1
                continue
            d = plps[pos]
            clp = float(d[tid].logprob)
            top_lp = max(float(v.logprob) for v in d.values())
            top_id = max(d.items(), key=lambda kv: float(kv[1].logprob))[0]
            reg = max(0.0, top_lp - clp)
            regrets.append(reg)
            ag1s.append(1.0 if int(top_id) == int(tid) else 0.0)
            if reg > p_max:
                p_max = reg
        per_prompt_max.append(p_max)
    return {
        "n_tokens": len(regrets),
        "n_missing": n_missing,
        "mean_regret": round(float(np.mean(regrets)), 5) if regrets else None,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else None,
        "median_max_spike": round(float(np.median(per_prompt_max)), 3) if per_prompt_max else None,
        "max_spike": round(float(np.max(per_prompt_max)), 3) if per_prompt_max else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    # Ensure module directory is importable by vLLM worker processes
    mod_dir = str(Path(__file__).resolve().parent)
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_ids_list = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        for p in PROMPTS
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kv_cache_dtype="fp8",
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite108_exp_bz_mhc_norm_and_readout_anatomy.BZWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp BZ] Loaded 510 GB 1214 in {load_s}s", flush=True)

    # 1. Inspect mHC base & hc_head readout weights
    mhc_weights = llm.collective_rpc("bz_inspect_mhc_weights")[0]
    print(f"[Exp BZ] non_layer_hc_params={json.dumps(mhc_weights.get('non_layer_hc_params'))}", flush=True)

    # 2. Record live per-stream RMS norm & pairwise cosine similarity across all 40 layers
    llm.collective_rpc("bz_setup_mode", args=("record_norms",))
    sp_prefill = SamplingParams(max_tokens=1, temperature=0.0)
    llm.generate([{"prompt_token_ids": p} for p in prompt_ids_list], sp_prefill, use_tqdm=False)
    rec0 = llm.collective_rpc("bz_get_stats_and_fires")[0]
    raw_stats = rec0["stats"]
    layer_norms: List[Dict[str, Any]] = []
    for lid in sorted(raw_stats.keys()):
        st = raw_stats[lid]
        n = max(1, st["n"])
        rms = [round(v / n, 4) for v in st["rms_sum"]]
        l2 = [round(v / n, 3) for v in st["l2_sum"]]
        cos = [[round(st["cos_sum"][i][j] / n, 4) for j in range(4)] for i in range(4)]
        layer_norms.append({"layer": lid, "n_calls": n, "stream_rms": rms, "stream_l2": l2, "pairwise_cos": cos})
    print(f"[Exp BZ] Recorded live norms for {len(layer_norms)} layers:", flush=True)
    for rec in layer_norms:
        if rec["layer"] in (0, 5, 15, 20, 25, 35, 39):
            print(f"   L{rec['layer']:02d}: RMS={rec['stream_rms']} L2={rec['stream_l2']}", flush=True)

    l20_rec = next((r for r in layer_norms if r["layer"] == 20), None)
    eq_sigma = round(0.25 * float(np.mean(l20_rec["stream_l2"])), 2) if l20_rec else 20.0
    print(f"[Exp BZ] Using equal-L2 fixed perturbation norm sigma={eq_sigma} across all 4 streams!", flush=True)

    # 3. Generate under clean + controlled interventions (zero, eqnoise, scale_0.8) across L5, L15, L20, L25, L35
    sp_gen = SamplingParams(max_tokens=args.max_tokens, temperature=0.0)
    plan = [("clean", "clean")]
    for lid in (5, 15, 20, 25, 35):
        for s in range(4):
            plan.append((f"zero_s{s}_L{lid}", f"zero:{lid}:{s}"))
            plan.append((f"eqnoise_s{s}_L{lid}", f"eqnoise:{lid}:{s}:{eq_sigma}"))
            plan.append((f"scale08_s{s}_L{lid}", f"scale:{lid}:{s}:0.8"))

    gens: Dict[str, List[List[int]]] = {}
    meta: Dict[str, Any] = {}
    for name, mode in plan:
        rpc = llm.collective_rpc("bz_setup_mode", args=(mode,))[0]
        outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids_list], sp_gen, use_tqdm=False)
        fires = llm.collective_rpc("bz_get_stats_and_fires")[0]["fires"]
        gens[name] = [list(o.outputs[0].token_ids) for o in outs]
        meta[name] = {"rpc": rpc, "fires": fires}
        print(f"  [GEN] {name:20s} | fires={fires:6d}", flush=True)

    # 4. Score all generated traces with clean hardened referee (zero hooks)
    llm.collective_rpc("bz_setup_mode", args=("clean",))
    results: Dict[str, Any] = {}
    for name, gids in gens.items():
        sc = _score_outputs(llm, prompt_ids_list, gids)
        sc.update(meta[name])
        results[name] = sc
        print(f"  [SCORE] {name:20s} | reg={sc['mean_regret']:.5f} | ag1={sc['mean_ag1']*100:5.2f}% | medmax={sc['median_max_spike']:6.2f}", flush=True)

    payload = {
        "experiment": "suite108_exp_bz_mhc_norm_and_readout_anatomy",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "n_prompts": len(PROMPTS),
        "max_tokens": args.max_tokens,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "equal_l2_sigma": eq_sigma,
        "mhc_weights": mhc_weights,
        "live_stream_norms_all40": layer_norms,
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(f"[Exp BZ] Wrote {args.out_json} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
