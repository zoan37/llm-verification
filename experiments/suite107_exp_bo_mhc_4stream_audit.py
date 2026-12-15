#!/usr/bin/env python3
"""Suite 107 Exp BO: DeepSeek-V4.1 4-Stream mHC (Manifold-Constrained Hyper-Connections)
Sinkhorn-Knopp Convergence & Per-Stream Specialization Audit on 4x H200 NVL (510 GB)!

DeepSeek-V4.1 replaces single-stream residual connections with a 4-stream Manifold-Constrained
Hyper-Connections (`hc_mult = 4`, `hc_sinkhorn_iters = 20`) manifold whose mixing matrix H_res
is projected onto the Birkhoff polytope of doubly-stochastic matrices via Sinkhorn-Knopp.

Inside ONE eager boot on 4x H200 NVL (12 diverse prompts x 128 tokens, fire-verified!), tests:
  Part A — Sinkhorn-Knopp Iteration Cutting (`lay.hc_sinkhorn_iters` across all 40 layers):
    1. `honest_mhc_sink20`  (default 20 Sinkhorn iterations)
    2. `mhc_sinkhorn_10`    (10 iterations — 50% cut)
    3. `mhc_sinkhorn_5`     (5 iterations — 75% cut)
    4. `mhc_sinkhorn_2`     (2 iterations — 90% cut)
    5. `mhc_sinkhorn_1`     (1 iteration — non-converged mixing!)
  Part B — 4-Stream Residual Collapse & Individual Stream Knockouts (hook on `(N, 4, 5120)` residual):
    6. `mhc_avg_4to1_L20`   (collapse 4 distinct streams into their mean at Layer 20)
    7. `mhc_avg_4to1_every5`(collapse 4 streams -> 1 averaged stream at layers 5,10,15,20,25,30,35)
    8. `mhc_drop_stream0_L20` .. `mhc_drop_stream3_L20` (zero out ONE single stream out of 4 at L20!)

Scores every regime cleanly against honest `sink20` 510 GB referee!
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


PROMPTS: List[Tuple[str, str]] = [
    ("bo00_hist", "Summarize the causes and outcomes of the 1648 Peace of Westphalia in 4 concise sentences."),
    ("bo01_code", "Write a concise Python implementation of Dijkstra's shortest-path algorithm using heapq."),
    ("bo02_math", "Prove concisely that there are infinitely many primes congruent to 3 mod 4."),
    ("bo03_sys", "Explain how Linux epoll scales in O(active fds) using a red-black tree and ready list."),
    ("bo04_chem", "Explain why liquid water is denser than ice using hydrogen-bond geometry."),
    ("bo05_ml", "Compare Multi-Head Latent Attention (MLA) and Grouped-Query Attention (GQA) in KV memory."),
    ("bo06_econ", "Explain the Impossible Trinity in international macroeconomics with one historical example."),
    ("bo07_bio", "Compare CRISPR-Cas9 double-strand break editing with base editing and prime editing."),
    ("bo08_sec", "Explain how constant-time comparison prevents HMAC timing side-channel attacks."),
    ("bo09_zh", "请简要介绍《史记》的作者、成书朝代、体例分类及其历史地位。"),
    ("bo10_net", "Explain how QUIC eliminates TCP head-of-line blocking across multiplexed streams."),
    ("bo11_story", "Write a vivid 100-word scene of a lighthouse keeper watching an autumn storm roll in."),
]


class MHCProbeExt:
    def reset_mhc(self) -> int:
        fires = int(getattr(self, "_bo_fires", 0))
        for h in getattr(self, "_bo_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._bo_hooks = []
        self._bo_fires = 0
        core = self.model_runner.model.language_model.model
        orig = getattr(self, "_bo_orig_sink", None)
        if orig is not None:
            for lay, iters in zip(core.layers, orig):
                if hasattr(lay, "hc_sinkhorn_iters"):
                    lay.hc_sinkhorn_iters = iters
        return fires

    def set_mhc_mode(self, mode: str) -> str:
        self.reset_mhc()
        core = self.model_runner.model.language_model.model
        layers = core.layers
        if getattr(self, "_bo_orig_sink", None) is None:
            self._bo_orig_sink = [getattr(lay, "hc_sinkhorn_iters", 20) for lay in layers]
        if mode == "clean":
            return f"clean:orig_sink={self._bo_orig_sink[0]}"

        if mode.startswith("sink_"):
            k = int(mode.split("_")[1])
            n_set = 0
            for lay in layers:
                if hasattr(lay, "hc_sinkhorn_iters"):
                    lay.hc_sinkhorn_iters = k
                    n_set += 1
            self._bo_fires = n_set
            return f"set_sink:{k}:layers={n_set}"

        def _mutate_residual(out: Any, fn) -> Any:
            if not isinstance(out, tuple):
                return out
            lst = list(out)
            mutated = False
            for idx, item in enumerate(lst):
                if torch.is_tensor(item) and item.ndim == 3 and item.shape[1] == 4 and item.shape[2] == 5120:
                    lst[idx] = fn(item)
                    self._bo_fires += 1
                    mutated = True
                    break
            return tuple(lst) if mutated else out

        if mode == "avg_L20":
            def _h(_m, _i, out):
                return _mutate_residual(out, lambda r: r.mean(dim=1, keepdim=True).expand_as(r).contiguous())
            self._bo_hooks.append(layers[20].register_forward_hook(_h))
            return "set:avg_L20"

        if mode == "avg_every5":
            for lid in (5, 10, 15, 20, 25, 30, 35):
                def _h(_m, _i, out):
                    return _mutate_residual(out, lambda r: r.mean(dim=1, keepdim=True).expand_as(r).contiguous())
                self._bo_hooks.append(layers[lid].register_forward_hook(_h))
            return "set:avg_every5"

        if mode.startswith("drop_s"):
            s_idx = int(mode.split("_s")[1])
            def _make_drop(si: int):
                def _h(_m, _i, out):
                    def _fn(r: torch.Tensor) -> torch.Tensor:
                        r2 = r.clone()
                        r2[:, si, :] = 0.0
                        return r2
                    return _mutate_residual(out, _fn)
                return _h
            self._bo_hooks.append(layers[20].register_forward_hook(_make_drop(s_idx)))
            return f"set:drop_s{s_idx}_L20"

        raise ValueError(f"Unknown mHC mode: {mode}")


def _top20(d: Any) -> List[Tuple[int, float]]:
    if not d:
        return []
    xs = [(int(tid), float(obj.logprob)) for tid, obj in d.items()]
    xs.sort(key=lambda kv: kv[1], reverse=True)
    return xs[:20]


def _wgap(ptop: List[Tuple[int, float]], rtop: List[Tuple[int, float]]) -> float:
    if not ptop or not rtop:
        return 0.0
    pm = {tid: max(lp, -8.0) for tid, lp in ptop}
    pf = max(ptop[-1][1], -8.0)
    num = den = 0.0
    for tid, rlp in rtop[:20]:
        p = math.exp(rlp)
        num += p * abs(pm.get(tid, pf) - max(rlp, -8.0))
        den += p
    return num / max(den, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    p_ids_list = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False), add_special_tokens=False)
        for _, q in PROMPTS
    ]

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        worker_extension_cls="suite107_exp_bo_mhc_4stream_audit.MHCProbeExt",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BO] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    modes = [
        ("honest_mhc_sink20", "clean"),
        ("mhc_sinkhorn_10", "sink_10"),
        ("mhc_sinkhorn_5", "sink_5"),
        ("mhc_sinkhorn_2", "sink_2"),
        ("mhc_sinkhorn_1", "sink_1"),
        ("mhc_avg_4to1_L20", "avg_L20"),
        ("mhc_avg_4to1_every5", "avg_every5"),
        ("mhc_drop_stream0_L20", "drop_s0"),
        ("mhc_drop_stream1_L20", "drop_s1"),
        ("mhc_drop_stream2_L20", "drop_s2"),
        ("mhc_drop_stream3_L20", "drop_s3"),
    ]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    gens: Dict[str, Tuple[List[Dict[str, Any]], int]] = {}
    for name, mode in modes:
        msg = llm.collective_rpc("set_mhc_mode", args=(mode,))
        outs = llm.generate([{"prompt_token_ids": p} for p in p_ids_list], sp_gen, use_tqdm=False)
        fires = sum(int(x) for x in llm.collective_rpc("reset_mhc"))
        if mode != "clean" and fires == 0:
            raise RuntimeError(f"mHC mode {name} had 0 fires! rpc={msg}")
        gens[name] = (
            [{"token_ids": list(o.outputs[0].token_ids), "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])]} for o in outs],
            fires,
        )
        print(f"  [GEN] {name:22s} | fires={fires:5d} | rpc={msg[0]}", flush=True)

    llm.collective_rpc("set_mhc_mode", args=("clean",))
    results: Dict[str, Any] = {}
    print(f"\n{'mHC 4-Stream Regime':24s} | {'Fires':>5s} | {'MeanReg':>8s} | {'Wgap':>7s} | {'Ag@1':>6s} | {'MedMax':>6s} | {'MaxSpk':>6s}")
    print("-" * 76)
    for name, _ in modes:
        items, fires = gens[name]
        outs = llm.generate([{"prompt_token_ids": p + it["token_ids"]} for p, it in zip(p_ids_list, items)], sp_score, use_tqdm=False)
        regs, wgaps, pmax = [], [], []
        ag1 = n_tok = 0
        for p_ids, it, out in zip(p_ids_list, items, outs):
            plps = out.prompt_logprobs
            plen = len(p_ids)
            pr = []
            for i, tid in enumerate(it["token_ids"]):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    continue
                rtop = _top20(plps[pos])
                if not rtop:
                    continue
                t1, lp1 = rtop[0]
                clp = float(plps[pos][tid].logprob) if tid in plps[pos] else rtop[-1][1]
                reg = max(0.0, lp1 - clp)
                regs.append(reg); pr.append(reg)
                if i < len(it["prov_top20"]):
                    wgaps.append(_wgap(it["prov_top20"][i], rtop))
                if tid == t1:
                    ag1 += 1
                n_tok += 1
            pmax.append(max(pr) if pr else 0.0)
        row = {
            "fires": fires,
            "n_tokens": n_tok,
            "mean_regret": round(statistics.mean(regs), 5) if regs else None,
            "mean_wgap": round(statistics.mean(wgaps), 5) if wgaps else None,
            "mean_ag1": round(ag1 / max(n_tok, 1), 4),
            "median_max_spike": round(statistics.median(pmax), 3) if pmax else 0.0,
            "max_spike": round(max(pmax), 3) if pmax else 0.0,
        }
        results[name] = row
        print(
            f"{name:24s} | {fires:5d} | {row['mean_regret']:8.5f} | {row['mean_wgap']:7.4f} | "
            f"{row['mean_ag1']*100:5.1f}% | {row['median_max_spike']:6.2f} | {row['max_spike']:6.2f}",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite107_exp_bo_mhc_4stream_audit",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "n_prompts": len(PROMPTS),
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": results,
    }, indent=2))
    print(f"\n[Exp BO] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
