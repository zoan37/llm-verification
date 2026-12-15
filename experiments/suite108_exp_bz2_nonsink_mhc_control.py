#!/usr/bin/env python3
"""Suite 108 Exp BZ-2: Non-Sink Median Norm & Per-Token Relative Angular-vs-Radial Control for
4-Stream mHC Superhighway Dissection (4x H200 NVL).

Directly resolves the attention-sink outlier confound identified in our 3-way adversarial audit of
Exp BZ:
  1. Separately records BOS/sink tokens (pos < 4) vs non-sink tokens (pos >= 4): median, p10, p90,
     and mean per-stream L2 norm across all 40 layers (L0..L39), plus non-sink pairwise cosines!
  2. Tests STRICTLY PER-TOKEN RELATIVE perturbations (scaled to EACH token's own stream L2 norm,
     zero sink-norm contamination!) at L20 & L35 across all 4 streams (s=0,1,2,3):
     - `rel_orth_5pct`: add an orthogonal unit vector scaled to 5% of THAT token's own stream L2 norm
       (pure 2.86-degree angular rotation, norm-matched per token!)
     - `rel_orth_15pct`: pure 8.5-degree angular rotation per token!
     - `rel_rad_20pct`: pure 20% radial scaling (`x *= 0.8`) per token (4x larger L2 change than 5% orth!)
  3. Inspects ALL model parameters matching `hc` or `head` (excluding layers) to verify final 4->1 readout!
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


class BZ2WorkerExt:
    def _get_inner_layers(self):
        m = self.model_runner.model
        lm = getattr(m, "language_model", m)
        inner = getattr(lm, "model", lm)
        return m, inner, getattr(inner, "layers", None)

    def bz2_inspect_readout(self) -> Dict[str, Any]:
        m, _inner, _layers = self._get_inner_layers()
        found = {}
        for nm, p in m.named_parameters():
            if ".layers." not in nm and any(k in nm.lower() for k in ("hc", "head", "norm", "stream")):
                t = p.detach().float().cpu()
                rec: Dict[str, Any] = {"shape": list(t.shape)}
                if t.numel() <= 32:
                    rec["values"] = [round(float(x), 5) for x in t.flatten().tolist()]
                else:
                    rec["frobenius"] = round(float(t.norm().item()), 4)
                    if t.shape[-1] == 20480:
                        rec["per_stream_frobenius"] = [round(float(t[..., s*5120:(s+1)*5120].norm().item()), 4) for s in range(4)]
                found[nm] = rec
        return found

    def bz2_set_mode(self, mode: str) -> str:
        _m, _inner, layers = self._get_inner_layers()
        for h in getattr(self, "_bz2_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._bz2_hooks = []
        self._bz2_fires = 0
        self._bz2_records = {}

        if mode == "clean":
            return "clean"

        if mode == "record_nonsink":
            recs: Dict[int, Dict[str, List[Any]]] = {}
            self._bz2_records = recs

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
                        xf = res.detach().float()  # [T, 4, D]
                        l2_all = xf.norm(dim=-1)  # [T, 4]
                        # Sink tokens (pos < 4) vs non-sink body tokens (pos >= 4)
                        l2_sink = l2_all[:4]
                        l2_body = l2_all[4:]
                        xf_body = xf[4:]
                        xn = xf_body / (xf_body.norm(dim=-1, keepdim=True) + 1e-8)
                        cos_body = torch.einsum("tsd,tud->tsu", xn, xn).mean(dim=0).cpu().tolist()
                        st = recs.setdefault(lid, {"sink_l2": [], "body_l2": [], "cos_body": []})
                        st["sink_l2"].append(l2_sink.cpu().numpy().tolist())
                        st["body_l2"].append(l2_body.cpu().numpy().tolist())
                        st["cos_body"].append(cos_body)
                    self._bz2_fires += 1
                    return out
                return _hook

            for lid, lay in enumerate(layers):
                self._bz2_hooks.append(lay.register_forward_hook(_make_rec(lid)))
            return f"record_nonsink:hooks={len(layers)}"

        # mode = "<kind>:<lid>:<s>:<mag>" where kind in ("orth", "rad")
        parts = mode.split(":")
        kind, lid, stream, mag = parts[0], int(parts[1]), int(parts[2]), float(parts[3])
        g = torch.Generator(device="cpu").manual_seed(10877 + lid)
        u_cpu = torch.randn(5120, generator=g, dtype=torch.float32)
        u_cpu = u_cpu / u_cpu.norm()

        def _hook(_mod, _inp, out):
            if not isinstance(out, tuple) or len(out) < 2:
                return out
            res = out[1]
            if not isinstance(res, torch.Tensor) or res.ndim != 3 or res.shape[1] != 4:
                return out
            res2 = res.clone()
            xs = res2[:, stream, :].float()  # [T, D]
            if kind == "rad":
                # Pure radial scaling by (1 - mag)
                res2[:, stream, :] = (xs * (1.0 - mag)).to(res2.dtype)
            elif kind == "orth":
                # Strictly per-token orthogonal angular rotation of magnitude `mag * ||x_t||_2`
                # Gram-Schmidt u orthogonal to each token vector xs[t], then preserve norm (pure rotation!) or add orth delta!
                u = u_cpu.to(device=xs.device, dtype=torch.float32).view(1, -1)
                x_norm = xs.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                x_hat = xs / x_norm
                u_orth = u - (u * x_hat).sum(dim=-1, keepdim=True) * x_hat
                u_orth = u_orth / u_orth.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                # Pure angular shift of exact L2 size `mag * ||x_t||_2` while preserving exact ||x_t||_2!
                xs_new = xs * float(np.sqrt(max(0.0, 1.0 - mag * mag))) + u_orth * (mag * x_norm)
                res2[:, stream, :] = xs_new.to(res2.dtype)
            self._bz2_fires += 1
            return (out[0], res2) + out[2:]

        self._bz2_hooks.append(layers[lid].register_forward_hook(_hook))
        return f"{mode}:ok"

    def bz2_collect_records(self) -> Dict[str, Any]:
        raw = getattr(self, "_bz2_records", {})
        summary = []
        for lid in sorted(raw.keys()):
            st = raw[lid]
            sink_arr = np.concatenate([np.array(a) for a in st["sink_l2"]], axis=0)  # [N_sink, 4]
            body_arr = np.concatenate([np.array(a) for a in st["body_l2"]], axis=0)  # [N_body, 4]
            cos_mean = np.mean(np.array(st["cos_body"]), axis=0)  # [4, 4]
            summary.append({
                "layer": lid,
                "n_body_tokens": int(body_arr.shape[0]),
                "sink_max_l2": [round(float(x), 1) for x in np.max(sink_arr, axis=0)],
                "body_median_l2": [round(float(x), 1) for x in np.median(body_arr, axis=0)],
                "body_p10_l2": [round(float(x), 1) for x in np.percentile(body_arr, 10, axis=0)],
                "body_p90_l2": [round(float(x), 1) for x in np.percentile(body_arr, 90, axis=0)],
                "body_mean_l2": [round(float(x), 1) for x in np.mean(body_arr, axis=0)],
                "body_pairwise_cos": [[round(float(cos_mean[i, j]), 4) for j in range(4)] for i in range(4)],
            })
        return {"fires": int(getattr(self, "_bz2_fires", 0)), "layers": summary}


def _score(llm: LLM, pids: List[List[int]], gids: List[List[int]]) -> Dict[str, Any]:
    seqs = [p + g for p, g in zip(pids, gids)]
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sp, use_tqdm=False)
    regs, ag1s, pmaxs = [], [], []
    n_missing = 0
    for out, p_ids, g_ids in zip(outs, pids, gids):
        plps = out.prompt_logprobs
        pm = 0.0
        for j, tid in enumerate(g_ids):
            pos = len(p_ids) + j
            if pos >= len(plps) or plps[pos] is None or tid not in plps[pos]:
                n_missing += 1
                continue
            d = plps[pos]
            clp = float(d[tid].logprob)
            top_id, top_lp = max(((int(tk), float(v.logprob)) for tk, v in d.items()), key=lambda kv: kv[1])
            reg = max(0.0, top_lp - clp)
            regs.append(reg)
            ag1s.append(1.0 if top_id == tid else 0.0)
            if reg > pm:
                pm = reg
        pmaxs.append(pm)
    return {
        "n_tokens": len(regs),
        "n_missing": n_missing,
        "mean_regret": round(float(np.mean(regs)), 5) if regs else None,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else None,
        "median_max_spike": round(float(np.median(pmaxs)), 3) if pmaxs else None,
        "max_spike": round(float(np.max(pmaxs)), 3) if pmaxs else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    mod_dir = str(Path(__file__).resolve().parent)
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    pids = [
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
        worker_extension_cls="suite108_exp_bz2_nonsink_mhc_control.BZ2WorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp BZ2] Loaded 510 GB 1214 in {load_s}s", flush=True)

    readout_params = llm.collective_rpc("bz2_inspect_readout")[0]
    print(f"[Exp BZ2] Readout params: {list(readout_params.keys())}", flush=True)

    # Record non-sink (pos >= 4) norms & cosines across all 40 layers using single-prompt prefills so pos[:4] is ALWAYS exact BOS/sink!
    llm.collective_rpc("bz2_set_mode", args=("record_nonsink",))
    sp1 = SamplingParams(max_tokens=1, temperature=0.0)
    for p in pids:
        llm.generate([{"prompt_token_ids": p}], sp1, use_tqdm=False)
    rec = llm.collective_rpc("bz2_collect_records")[0]
    for r in rec["layers"]:
        if r["layer"] in (0, 5, 15, 20, 25, 35, 39):
            print(f"  L{r['layer']:02d} | sink_max={r['sink_max_l2']} | body_med={r['body_median_l2']} | body_p90={r['body_p90_l2']}", flush=True)

    # Per-token norm-preserving pure angular rotation (5%, 15%) vs pure radial 20% scaling at L20 & L35!
    sp_gen = SamplingParams(max_tokens=128, temperature=0.0)
    plan = [("clean", "clean")]
    for lid in (20, 35):
        for s in range(4):
            plan.append((f"orth5pct_s{s}_L{lid}", f"orth:{lid}:{s}:0.05"))
            plan.append((f"orth15pct_s{s}_L{lid}", f"orth:{lid}:{s}:0.15"))
            plan.append((f"rad20pct_s{s}_L{lid}", f"rad:{lid}:{s}:0.20"))

    gens = {}
    for name, mode in plan:
        llm.collective_rpc("bz2_set_mode", args=(mode,))
        outs = llm.generate([{"prompt_token_ids": p} for p in pids], sp_gen, use_tqdm=False)
        gens[name] = [list(o.outputs[0].token_ids) for o in outs]
        print(f"  [GEN] {name:20s} done", flush=True)

    llm.collective_rpc("bz2_set_mode", args=("clean",))
    results = {}
    for name, gids in gens.items():
        sc = _score(llm, pids, gids)
        results[name] = sc
        print(f"  [SCORE] {name:20s} | reg={sc['mean_regret']:.5f} | ag1={sc['mean_ag1']*100:5.2f}% | medmax={sc['median_max_spike']:6.2f}", flush=True)

    payload = {
        "experiment": "suite108_exp_bz2_nonsink_mhc_control",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "readout_params": readout_params,
        "nonsink_norms_all40": rec["layers"],
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(f"[Exp BZ2] Wrote {args.out_json} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
