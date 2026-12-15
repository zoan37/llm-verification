#!/usr/bin/env python3
"""Suite 114 Exp CX: True In-Memory 384-Expert MXFP4 Routed MoE Surgery on 2x NVIDIA B200 (SM100).

Closes the final unmeasured half of the 510 GB DeepSeek V4.1 Flash architecture (the 384 routed
MXFP4 experts + always-on shared expert that Exps CN/CP/CS left untouched):
  1. `clean_mxfp4_k6`: native unmodified 384-expert MXFP4 (num_experts_per_tok=6)
  2. `moe_topk_k5`: exact router top-K truncation K=6 -> 5 (weakest expert zeroed, renormalized)
  3. `moe_topk_k4`: exact router top-K truncation K=6 -> 4 (33% routed-MoE savings)
  4. `moe_topk_k3`: exact router top-K truncation K=6 -> 3 (50% routed-MoE savings)
  5. `moe_topk_k2`: exact router top-K truncation K=6 -> 2 (67% routed-MoE savings)
  6. `mxfp4_scale_even_25pct`: UE8M0 block-scale LSB rounding (u8 & 0xFE) on 10/40 layers
  7. `mxfp4_scale_even_100pct`: UE8M0 block-scale LSB rounding (u8 & 0xFE) on all 40/40 layers
  8. `mxfp4_to_fp3_e2m0_10pct`: true FP4 E2M1 -> FP3 E2M0 mantissa drop (u8 & 0xEE) on 4/40 layers
  9. `mxfp4_to_fp3_e2m0_25pct`: true FP4 E2M1 -> FP3 E2M0 mantissa drop (u8 & 0xEE) on 10/40 layers
 10. `shared_expert_int3_row`: per-row symmetric INT3 on the always-on shared expert (all 40 layers)

Uses full-support `_wgap_full()` (with missing-token floor, never 0.0 on disjoint top-20s) and emits
16-token dual-logprob spans (`exp_cx_spans_b200.json`) for zero-shot Axial2D v2 evaluation.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPTS = [
    "Explain why TCP uses a three-way handshake instead of a two-way handshake, and what fails with delayed duplicates.",
    "Write a concise Python function implementing Dijkstra's shortest path algorithm using heapq, then state its complexity.",
    "Compare B-trees and LSM-trees for write-heavy time-series storage workloads, covering write amplification and compaction.",
    "Derive the closed-form solution for the sum of squares 1^2 + 2^2 + ... + n^2 using induction or telescoping sums.",
    "Explain the difference between linearizability and serializability in distributed databases with a concrete counterexample.",
    "Describe how virtual memory page tables and TLBs interact on a 64-bit x86-64 CPU during a cache miss.",
    "Write a SQL query using window functions to compute a 7-day rolling revenue average per region from a daily_sales table.",
    "Explain why floating-point addition is not associative in IEEE 754 binary32, giving a concrete three-number example.",
    "Summarize the biochemical role of ATP synthase in oxidative phosphorylation and how the proton gradient drives rotation.",
    "Explain how Raft prevents split-brain leadership during a network partition involving 5 nodes.",
    "Give a step-by-step derivation of Bayes' theorem applied to a medical test with 1% prevalence, 99% sensitivity, and 95% specificity.",
    "Compare copy-on-write fork semantics in Linux with posix_spawn for spawning short-lived subprocesses from large processes.",
    "Explain how Reed-Solomon erasure coding recovers missing shards using Vandermonde matrices over GF(2^8).",
    "Write a short C++20 function using std::span to compute a prefix sum in-place without signed overflow.",
    "Explain why speculative execution combined with cache timing side channels enables Spectre variant 1.",
    "Describe the physical mechanism behind Rayleigh scattering and why sunsets appear red while midday skies appear blue.",
]


def _top20(lp_dict: Any) -> Dict[int, float]:
    if not lp_dict:
        return {}
    out: Dict[int, float] = {}
    for tid, obj in lp_dict.items():
        val = obj.logprob if hasattr(obj, "logprob") else float(obj)
        out[int(tid)] = float(val)
    return out


def _wgap_full(r_map: Dict[int, float], p_map: Dict[int, float]) -> float:
    if not r_map:
        return 0.0
    m = max(r_map.values())
    ws = {k: math.exp(v - m) for k, v in r_map.items()}
    s = sum(ws.values()) or 1.0
    floor_p = (min(p_map.values()) - 1.0) if p_map else -20.0
    return float(sum((w / s) * abs(r_map[k] - p_map.get(k, floor_p)) for k, w in ws.items()))


def _quant_per_row_sym_(p: torch.nn.Parameter, bits: int) -> None:
    qmax = (1 << (bits - 1)) - 1
    with torch.no_grad():
        w = p.data.float()
        scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
        wq = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
        p.data.copy_(wq.to(p.dtype))


def _wrap_select_experts(ext: "CXWorkerExt", router_mod: Any, orig_fn: Any) -> Any:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        res = orig_fn(*args, **kwargs)
        k_eff = ext._cx_topk_eff
        if k_eff is None or k_eff >= 6:
            return res
        if isinstance(res, tuple) and len(res) >= 2:
            tw, tid = res[0], res[1]
            if isinstance(tw, torch.Tensor) and tw.ndim == 2 and tw.shape[-1] == 6:
                ext._cx_router_fires += 1
                tw_f = tw.float()
                orig_sum = tw_f.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                # Find indices of the bottom (6 - k_eff) weights per token and zero them
                order = torch.argsort(tw_f, dim=-1, descending=True)
                mask = torch.zeros_like(tw_f, dtype=torch.bool)
                mask.scatter_(-1, order[:, :k_eff], True)
                tw_masked = torch.where(mask, tw_f, torch.zeros_like(tw_f))
                new_sum = tw_masked.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                tw_new = (tw_masked * (orig_sum / new_sum)).to(tw.dtype)
                return (tw_new, tid) + res[2:]
        return res

    return _wrapped


class CXWorkerExt:
    def _cx_init(self) -> None:
        if hasattr(self, "_cx_inited"):
            return
        model = self.model_runner.model
        self._cx_inited = True
        self._cx_topk_eff: int | None = None
        self._cx_router_fires: int = 0
        self._cx_routed_layers: Dict[int, Dict[str, torch.Tensor]] = {}
        self._cx_shared_params: List[Tuple[str, torch.nn.Parameter]] = []
        self._cx_backups: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._cx_n_routers_wrapped = 0
        self._cx_sample_shapes: Dict[str, str] = {}

        for name, mod in model.named_modules():
            # Layer index if present
            parts = name.split(".")
            li = next((int(p) for p in parts if p.isdigit()), -1)

            # Shared expert BF16 linear weights
            w = getattr(mod, "weight", None)
            if (
                isinstance(w, torch.Tensor)
                and w.dtype == torch.bfloat16
                and w.ndim == 2
                and ".shared_experts." in name
                and any(name.endswith(s) for s in (".gate_up_proj", ".down_proj"))
            ):
                self._cx_shared_params.append((name, w))

            # Routed MXFP4 experts (w13_weight, w2_weight, w13_weight_scale, w2_weight_scale)
            if li >= 0 and li < 40 and hasattr(mod, "w13_weight") and hasattr(mod, "w2_weight"):
                entry: Dict[str, torch.Tensor] = {}
                for attr in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
                    t = getattr(mod, attr, None)
                    if isinstance(t, torch.Tensor) and t.numel() > 0:
                        entry[attr] = t
                        if li == 0:
                            self._cx_sample_shapes[attr] = f"{tuple(t.shape)}:{t.dtype}"
                if entry:
                    self._cx_routed_layers[li] = entry

            # Wrap router.select_experts on FusedMoE layers (0..39)
            if li >= 0 and li < 40 and hasattr(mod, "router") and hasattr(mod.router, "select_experts"):
                r = mod.router
                if not getattr(r, "_cx_wrapped", False):
                    r.select_experts = _wrap_select_experts(self, r, r.select_experts)
                    r._cx_wrapped = True
                    self._cx_n_routers_wrapped += 1

    def cx_info(self) -> Dict[str, Any]:
        self._cx_init()
        return {
            "n_routed_layers": len(self._cx_routed_layers),
            "n_shared_params": len(self._cx_shared_params),
            "n_routers_wrapped": self._cx_n_routers_wrapped,
            "sample_shapes": self._cx_sample_shapes,
            "router_fires": self._cx_router_fires,
        }

    def cx_restore(self) -> str:
        self._cx_init()
        self._cx_topk_eff = None
        n = 0
        with torch.no_grad():
            for key, (t_gpu, orig_cpu) in self._cx_backups.items():
                t_gpu.data.copy_(orig_cpu.to(device=t_gpu.device, dtype=t_gpu.dtype))
                n += 1
        self._cx_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def _backup_tensor(self, key: str, t: torch.Tensor) -> None:
        if key not in self._cx_backups:
            self._cx_backups[key] = (t, t.detach().to("cpu", copy=True))

    def cx_set(self, kind: str) -> Dict[str, Any]:
        self._cx_init()
        self.cx_restore()
        self._cx_router_fires = 0
        n_mod = 0

        if kind == "clean_mxfp4_k6":
            pass
        elif kind.startswith("moe_topk_k"):
            self._cx_topk_eff = int(kind.split("_k")[-1])
            n_mod = self._cx_n_routers_wrapped
        elif kind == "mxfp4_scale_even_25pct":
            layers = sorted(self._cx_routed_layers.keys())[::4]  # 10/40 layers
            with torch.no_grad():
                for li in layers:
                    for attr in ("w13_weight_scale", "w2_weight_scale"):
                        t = self._cx_routed_layers[li].get(attr)
                        if t is None:
                            continue
                        self._backup_tensor(f"L{li}.{attr}", t)
                        u8 = t.data.view(torch.uint8)
                        u8.bitwise_and_(0xFE)
                        n_mod += 1
        elif kind == "mxfp4_scale_even_100pct":
            layers = sorted(self._cx_routed_layers.keys())
            with torch.no_grad():
                for li in layers:
                    for attr in ("w13_weight_scale", "w2_weight_scale"):
                        t = self._cx_routed_layers[li].get(attr)
                        if t is None:
                            continue
                        self._backup_tensor(f"L{li}.{attr}", t)
                        u8 = t.data.view(torch.uint8)
                        u8.bitwise_and_(0xFE)
                        n_mod += 1
        elif kind == "mxfp4_to_fp3_e2m0_10pct":
            layers = [4, 14, 24, 34]
            with torch.no_grad():
                for li in layers:
                    if li not in self._cx_routed_layers:
                        continue
                    for attr in ("w13_weight", "w2_weight"):
                        t = self._cx_routed_layers[li].get(attr)
                        if t is None:
                            continue
                        self._backup_tensor(f"L{li}.{attr}", t)
                        u8 = t.data.view(torch.uint8)
                        u8.bitwise_and_(0xEE)  # drop E2M1 mantissa bit m0 in both nibbles -> FP3 E2M0
                        n_mod += 1
        elif kind == "mxfp4_to_fp3_e2m0_25pct":
            layers = sorted(self._cx_routed_layers.keys())[::4]  # 10/40 layers
            with torch.no_grad():
                for li in layers:
                    for attr in ("w13_weight", "w2_weight"):
                        t = self._cx_routed_layers[li].get(attr)
                        if t is None:
                            continue
                        self._backup_tensor(f"L{li}.{attr}", t)
                        u8 = t.data.view(torch.uint8)
                        u8.bitwise_and_(0xEE)
                        n_mod += 1
        elif kind == "shared_expert_int3_row":
            for pname, p in self._cx_shared_params:
                self._backup_tensor(pname, p)
                _quant_per_row_sym_(p, 3)
                n_mod += 1
        else:
            raise ValueError(f"Unknown kind: {kind}")

        torch.cuda.synchronize()
        return {"kind": kind, "n_mod": n_mod}

    def cx_fires(self) -> int:
        return int(self._cx_router_fires)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_cx_mxfp4_moe_surgery_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cx_spans_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    formatted = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in PROMPTS
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite114_exp_cx_mxfp4_moe_surgery_b200.CXWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("cx_info")[0]
    print(f"[Exp CX] Loaded in {load_s}s | info={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        "clean_mxfp4_k6",
        "moe_topk_k5",
        "moe_topk_k4",
        "moe_topk_k3",
        "moe_topk_k2",
        "mxfp4_scale_even_25pct",
        "mxfp4_scale_even_100pct",
        "mxfp4_to_fp3_e2m0_10pct",
        "mxfp4_to_fp3_e2m0_25pct",
        "shared_expert_int3_row",
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta_by_reg: Dict[str, Dict[str, Any]] = {}
    for reg in regimes:
        st = llm.collective_rpc("cx_set", args=(reg,))[0]
        outs = llm.generate(formatted, sp_gen, use_tqdm=False)
        fires = llm.collective_rpc("cx_fires")[0]
        rows = []
        for idx, o in enumerate(outs):
            seq = o.outputs[0]
            tids = list(seq.token_ids)
            plps = [_top20(lp) for lp in (seq.logprobs or [])]
            rows.append({
                "prompt_idx": idx,
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": tids,
                "prov_lps": plps,
            })
        gens[reg] = rows
        meta_by_reg[reg] = {"n_mod": st["n_mod"], "router_fires": fires}
        print(f"[Exp CX] Generated {reg}: n_mod={st['n_mod']} router_fires={fires} tok={sum(len(r['gen_ids']) for r in rows)}", flush=True)

    # Restore completely clean native 1214 referee for scoring
    llm.collective_rpc("cx_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for reg in regimes:
        rows = gens[reg]
        score_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
        sc_outs = llm.generate(score_inputs, sp_score, use_tqdm=False)

        regs_all: List[float] = []
        wgaps_all: List[float] = []
        ag1_hits = 0
        n_tok = 0
        n_miss = 0
        max_spikes: List[float] = []
        spans: List[Dict[str, Any]] = []

        for r, so in zip(rows, sc_outs):
            plen = len(r["prompt_ids"])
            gids = r["gen_ids"]
            plps = r["prov_lps"]
            ref_plps = so.prompt_logprobs or []
            p_regs: List[float] = []
            span_buf: List[Tuple[int, Dict[int, float], Dict[int, float]]] = []
            for j, tid in enumerate(gids):
                pos = plen + j
                if pos >= len(ref_plps) or ref_plps[pos] is None:
                    n_miss += 1
                    continue
                rmap = _top20(ref_plps[pos])
                pmap = plps[j] if j < len(plps) else {}
                if not rmap:
                    n_miss += 1
                    continue
                r_top1_tid, r_top1_lp = max(rmap.items(), key=lambda kv: kv[1])
                r_tok_lp = rmap.get(tid, min(rmap.values()) - 1.0)
                if tid not in rmap:
                    n_miss += 1
                regret = max(0.0, r_top1_lp - r_tok_lp)
                wgap = _wgap_full(rmap, pmap)
                regs_all.append(regret)
                p_regs.append(regret)
                wgaps_all.append(wgap)
                if tid == r_top1_tid:
                    ag1_hits += 1
                n_tok += 1
                span_buf.append((tid, pmap, rmap))
                if len(span_buf) == 16:
                    spans.append({
                        "prompt_idx": r["prompt_idx"],
                        "token_ids": [x[0] for x in span_buf],
                        "prov_top20": [{str(k): v for k, v in x[1].items()} for x in span_buf],
                        "ref_top20": [{str(k): v for k, v in x[2].items()} for x in span_buf],
                    })
                    span_buf = []
            if p_regs:
                max_spikes.append(max(p_regs))

        summary[reg] = {
            **meta_by_reg[reg],
            "n_tokens": n_tok,
            "n_missing_from_top20": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
            "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
            "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
            "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
            "max_spike": round(float(max(max_spikes)) if max_spikes else 0.0, 3),
        }
        spans_by_regime[reg] = spans
        print(
            f"[Exp CX] {reg:26s} reg={summary[reg]['mean_regret']:.5f} "
            f"wgap={summary[reg]['mean_wgap_full']:.5f} ag1={summary[reg]['mean_ag1']:.4f} "
            f"medmax={summary[reg]['median_max_spike']:.3f} spans={len(spans)}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite114_exp_cx_mxfp4_moe_surgery",
        "gpu": "2x B200",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp CX] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
