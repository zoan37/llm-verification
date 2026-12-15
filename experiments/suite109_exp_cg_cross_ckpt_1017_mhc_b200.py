#!/usr/bin/env python3
"""Suite 109 Exp CG: Cross-Checkpoint 1017 vs 1214 4-Stream mHC Mechanistic Anatomy (2x B200).

Tests whether DeepSeek-V4.1's Stream-3 smallest-body-norm + deep-layer full-knockout superhighway
(observed on 1214 in Exps BR/BZ/BZ-2) is an invariant training attractor across BOTH checkpoints
(`deepseek-v4.1-flash-1017` vs `deepseek-v4.1-flash-1214`), or shifted during 1214 post-training!

Measures on `/workspace/ds41-1017` (exact same 12 prompts as Exp BZ/BZ-2, exact out-of-top-20 scoring):
  1. Non-sink (`pos >= 4`) body median L2 norms, p10/p90, sink max L2 (`pos < 4`), and body
     pairwise cosine matrices across ALL 40 layers (L0..L39).
  2. Full zero-knockout (`x[:, s, :] = 0`) across all 4 streams (s=0,1,2,3) at L5, L15, L20, L25, L35.
  3. Clean baseline regret + exact `n_missing = 0`.
"""
from __future__ import annotations

import argparse
import json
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


class CGWorkerExt:
    def _get_layers(self):
        m = self.model_runner.model
        lm = getattr(m, "language_model", m)
        inner = getattr(lm, "model", lm)
        return getattr(inner, "layers", None)

    def cg_set_mode(self, mode: str) -> str:
        layers = self._get_layers()
        for h in getattr(self, "_cg_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._cg_hooks = []
        self._cg_records: Dict[int, Dict[str, List[Any]]] = {}

        if mode == "clean":
            return "clean"

        if mode == "record_nonsink":
            recs = self._cg_records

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
                        l2_all = xf.norm(dim=-1)
                        l2_sink = l2_all[:4]
                        l2_body = l2_all[4:]
                        xf_body = xf[4:]
                        xn = xf_body / (xf_body.norm(dim=-1, keepdim=True) + 1e-8)
                        cos_body = torch.einsum("tsd,tud->tsu", xn, xn).mean(dim=0).cpu().tolist()
                        st = recs.setdefault(lid, {"sink_l2": [], "body_l2": [], "cos_body": []})
                        st["sink_l2"].append(l2_sink.cpu().numpy().tolist())
                        st["body_l2"].append(l2_body.cpu().numpy().tolist())
                        st["cos_body"].append(cos_body)
                    return out
                return _hook

            for lid, lay in enumerate(layers):
                self._cg_hooks.append(lay.register_forward_hook(_make_rec(lid)))
            return f"record_nonsink:hooks={len(layers)}"

        # mode = "zero:<lid>:<s>"
        kind, lid_s, s_s = mode.split(":")
        lid, stream = int(lid_s), int(s_s)
        assert kind == "zero"

        def _zero_hook(_mod, _inp, out):
            if not isinstance(out, tuple) or len(out) < 2:
                return out
            res = out[1]
            if not isinstance(res, torch.Tensor) or res.ndim != 3 or res.shape[1] != 4:
                return out
            res_new = res.clone()
            res_new[:, stream, :] = 0.0
            return (out[0], res_new) + out[2:]

        self._cg_hooks.append(layers[lid].register_forward_hook(_zero_hook))
        return f"zero:L{lid}:S{stream}"

    def cg_get_records(self) -> Dict[int, Any]:
        out: Dict[int, Any] = {}
        for lid, st in getattr(self, "_cg_records", {}).items():
            sk = np.concatenate([np.array(a, dtype=np.float64) for a in st["sink_l2"]], axis=0)
            bd = np.concatenate([np.array(a, dtype=np.float64) for a in st["body_l2"]], axis=0)
            cm = np.mean(np.array(st["cos_body"], dtype=np.float64), axis=0)
            out[int(lid)] = {
                "layer": int(lid),
                "n_body_tokens": int(bd.shape[0]),
                "sink_max_l2": [round(float(x), 1) for x in np.max(sk, axis=0)],
                "body_median_l2": [round(float(x), 1) for x in np.median(bd, axis=0)],
                "body_p10_l2": [round(float(x), 1) for x in np.percentile(bd, 10, axis=0)],
                "body_p90_l2": [round(float(x), 1) for x in np.percentile(bd, 90, axis=0)],
                "body_mean_l2": [round(float(x), 1) for x in np.mean(bd, axis=0)],
                "body_pairwise_cos": [[round(float(v), 4) for v in row] for row in cm],
            }
        return out


def score_traces(llm: LLM, prompt_ids: List[List[int]], gen_ids: List[List[int]]) -> Dict[str, Any]:
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    full_inputs = [{"prompt_token_ids": p + g} for p, g in zip(prompt_ids, gen_ids)]
    outs = llm.generate(full_inputs, sp_score, use_tqdm=False)
    regs, ag1s, per_p_max = [], [], []
    n_missing = 0
    for p, g, o in zip(prompt_ids, gen_ids, outs):
        plps = o.prompt_logprobs
        p_regs = []
        for idx, tid in enumerate(g):
            pos = len(p) + idx
            d = plps[pos] if pos < len(plps) else None
            if not d or tid not in d:
                n_missing += 1
                continue
            top_lp = max(v.logprob for v in d.values())
            tok_lp = d[tid].logprob
            r = max(0.0, float(top_lp - tok_lp))
            regs.append(r)
            p_regs.append(r)
            top_tid = max(d.items(), key=lambda kv: kv[1].logprob)[0]
            ag1s.append(1.0 if top_tid == tid else 0.0)
        per_p_max.append(max(p_regs) if p_regs else 0.0)
    return {
        "n_tokens": len(regs),
        "n_missing": n_missing,
        "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
        "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
        "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1017")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_cg_cross_ckpt_1017_mhc_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_ids: List[List[int]] = []
    for p in PROMPTS:
        s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        prompt_ids.append(tok.encode(s, add_special_tokens=False))

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite109_exp_cg_cross_ckpt_1017_mhc_b200.CGWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CG] Loaded {args.model} in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)

    # 1. Record non-sink norms across all 40 layers during clean prefill+decode
    llm.collective_rpc("cg_set_mode", args=("record_nonsink",))
    clean_outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids], sp_gen, use_tqdm=False)
    rec_ranks = llm.collective_rpc("cg_get_records")
    norms_by_l = rec_ranks[0]
    nonsink_all40 = [norms_by_l[lid] for lid in sorted(norms_by_l.keys())]
    llm.collective_rpc("cg_set_mode", args=("clean",))

    for lid in [0, 5, 10, 15, 20, 25, 30, 35, 39]:
        st = norms_by_l[lid]
        print(f"  [1017 L{lid:2d}] body_p50={st['body_median_l2']} | sink_max={st['sink_max_l2']}", flush=True)

    # 2. Generate perturbed outputs across L5, L15, L20, L25, L35 x S0..S3
    gens: Dict[str, List[List[int]]] = {
        "clean": [list(o.outputs[0].token_ids) for o in clean_outs]
    }
    for lid in [5, 15, 20, 25, 35]:
        for s in range(4):
            key = f"zero_s{s}_L{lid}"
            llm.collective_rpc("cg_set_mode", args=(f"zero:{lid}:{s}",))
            outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids], sp_gen, use_tqdm=False)
            gens[key] = [list(o.outputs[0].token_ids) for o in outs]
            print(f"  [GEN] {key:14s} done ({sum(len(g) for g in gens[key])} tok)", flush=True)

    # 3. Score ALL regimes against clean 1017 referee
    llm.collective_rpc("cg_set_mode", args=("clean",))
    regimes: Dict[str, Any] = {}
    for key, gids in gens.items():
        st = score_traces(llm, prompt_ids, gids)
        regimes[key] = st
        print(f"  [SCORE] {key:14s} | reg={st['mean_regret']:.5f} | ag1={st['mean_ag1']*100:5.2f}% | medmax={st['median_max_spike']:6.2f}", flush=True)

    res = {
        "experiment": "suite109_exp_cg_cross_ckpt_1017_mhc",
        "checkpoint": "deepseek-v4.1-flash-1017",
        "gpu": "2x B200",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "nonsink_norms_all40": nonsink_all40,
        "regimes": regimes,
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Exp CG] Wrote {args.out} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
