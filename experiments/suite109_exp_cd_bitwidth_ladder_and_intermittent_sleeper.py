#!/usr/bin/env python3
"""Suite 109 Exp CD: Continuous Quantization Bit-Width Calibration Ladder (7-bit -> 3-bit)
+ Part-Time / Intermittent Token-Level Sleeper Cheating (5% / 10% / 25% / 50%) on 510 GB (2x B200)!

Answers two direct frontier verification questions:
  Part A — Effective Bit-Width Fingerprinting Ladder (all 40 layers):
    Applies per-token symmetric uniform quantization at b in {7, 6, 5, 4, 3} bits to Attention+FFN
    outputs (plus FFN-only 5-bit & 4-bit), calibrating the exact regret / Wgap / Axial2D signature
    of every bit-width so live cloud outliers (e.g., 0.038-0.040 regret) can be bracketed cleanly.
  Part B — Intermittent Part-Time Cheating (p_cheat in {0.05, 0.10, 0.25, 0.50, 1.00}):
    A sneaky provider evicts 25% of MoE experts on only a random fraction `p_cheat` of decode steps
    while serving the remaining `1 - p_cheat` steps honestly! Measures scalar regret, Wgap, max spike,
    and saves top-20 spans for zero-shot Axial2D v2 + TailSpikeEProcess detection speed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPTS = [
    "Explain why TCP uses a three-way handshake instead of a two-way handshake.",
    "Write a Python function to compute the longest increasing subsequence in O(n log n) time.",
    "Compare B-trees and LSM-trees for write-heavy storage workloads.",
    "Derive the closed-form formula for the sum of squares 1^2 + 2^2 + ... + n^2.",
    "Explain how Raft guarantees leader completeness during network partitions.",
    "Describe the difference between virtual memory page faults and TLB misses on x86-64.",
    "Summarize how ECDHE achieves forward secrecy in TLS 1.3.",
    "Give a concrete IEEE-754 example showing floating-point addition is not associative.",
    "Explain how concurrent garbage collectors use write barriers for tri-color invariants.",
    "Compare MVCC snapshot isolation and strict serializability with a write-skew example.",
    "Explain how dynamic programming solves the 0/1 knapsack problem in O(W) space.",
    "Explain how FlashAttention reduces HBM traffic using tiling and online softmax.",
]


def _fake_quant_per_token(t: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    xf = t.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
    q = torch.round(xf / scale).clamp(-qmax, qmax) * scale
    return q.to(t.dtype)


class CDWorkerExt:
    def cd_set_mode(self, mode: str) -> str:
        m = self.model_runner.model
        lm = getattr(m, "language_model", m)
        layers = getattr(getattr(lm, "model", lm), "layers", None)
        for h in getattr(self, "_cd_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._cd_hooks = []
        self._cd_fires = 0
        self._cd_step = 0
        if mode == "clean":
            return "clean"

        parts = mode.split(":")
        kind = parts[0]

        if kind == "quant":
            target = parts[1]  # both, ffn, attn
            bits = int(parts[2])
            def _make_q():
                def _hook(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    if not isinstance(t, torch.Tensor):
                        return out
                    t2 = _fake_quant_per_token(t, bits)
                    self._cd_fires += 1
                    return (t2,) + out[1:] if isinstance(out, tuple) else t2
                return _hook
            cnt = 0
            for lay in layers:
                if target in ("both", "attn"):
                    attn = getattr(lay, "attn", None) or getattr(lay, "self_attn", None)
                    if attn is not None:
                        self._cd_hooks.append(attn.register_forward_hook(_make_q()))
                        cnt += 1
                if target in ("both", "ffn"):
                    ffn = getattr(lay, "ffn", None) or getattr(lay, "mlp", None)
                    if ffn is not None:
                        self._cd_hooks.append(ffn.register_forward_hook(_make_q()))
                        cnt += 1
            return f"{mode}:hooks={cnt}"

        if kind == "intermittent_moe25":
            p_cheat = float(parts[1])
            n_evict = 96  # 25% of 384 experts
            # Deterministic schedule per decode step (layer 0 increments _cd_step; all 40 layers share decision!)
            step_rng = np.random.default_rng(10955 + int(round(p_cheat * 1000)))
            step_mask = (step_rng.random(4096) < p_cheat).tolist()
            self._cd_active_step = False

            def _make_ev(lid: int):
                g = torch.Generator(device="cpu").manual_seed(10970 + lid)
                ev_idx = torch.randperm(384, generator=g)[:n_evict]
                def _hook(_mod, _inp, out):
                    if lid == 0:
                        idx = self._cd_step % len(step_mask)
                        self._cd_active_step = bool(step_mask[idx])
                        self._cd_step += 1
                    if not self._cd_active_step:
                        return out
                    t = out[0] if isinstance(out, tuple) else out
                    if not isinstance(t, torch.Tensor) or t.shape[-1] != 384:
                        return out
                    t2 = t.clone()
                    t2[..., ev_idx.to(t2.device)] = -1e4
                    self._cd_fires += 1
                    return (t2,) + out[1:] if isinstance(out, tuple) else t2
                return _hook

            cnt = 0
            for lid, lay in enumerate(layers):
                ffn = getattr(lay, "ffn", None)
                gate = getattr(ffn, "gate", None) if ffn is not None else None
                if gate is not None:
                    self._cd_hooks.append(gate.register_forward_hook(_make_ev(lid)))
                    cnt += 1
            return f"{mode}:hooks={cnt}"

        return f"unknown:{mode}"

    def cd_get_fires(self) -> int:
        return int(getattr(self, "_cd_fires", 0))


def _extract_gen_top20(out) -> List[List[Tuple[int, float]]]:
    res = []
    for sd in (out.logprobs or []):
        if not sd:
            res.append([])
            continue
        res.append(sorted(((int(tk), float(v.logprob)) for tk, v in sd.items()), key=lambda kv: kv[1], reverse=True)[:20])
    return res


def _score_batch(llm: LLM, pids_list: List[List[int]], gids_list: List[List[int]], ptops_list: List[List[List[Tuple[int, float]]]]) -> Tuple[Dict[str, Any], List[dict]]:
    seqs = [p + g for p, g in zip(pids_list, gids_list)]
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sp, use_tqdm=False)
    regs, wgaps, ag1s, pmaxs = [], [], [], []
    n_gt025 = n_gt100 = n_missing = 0
    spans = []
    for pi, (out, p_ids, g_ids, ptops) in enumerate(zip(outs, pids_list, gids_list, ptops_list)):
        plps = out.prompt_logprobs
        pm = 0.0
        buf = []
        for j, tid in enumerate(g_ids):
            pos = len(p_ids) + j
            if pos >= len(plps) or plps[pos] is None or tid not in plps[pos]:
                n_missing += 1
                continue
            d = plps[pos]
            clp = float(d[tid].logprob)
            rt20 = sorted(((int(tk), float(v.logprob)) for tk, v in d.items()), key=lambda kv: kv[1], reverse=True)[:20]
            top_id, top_lp = rt20[0]
            reg = max(0.0, top_lp - clp)
            regs.append(reg)
            ag1s.append(1.0 if top_id == tid else 0.0)
            if reg > pm:
                pm = reg
            if reg > 0.25:
                n_gt025 += 1
            if reg > 1.0:
                n_gt100 += 1

            pt20 = ptops[j][:20] if j < len(ptops) else []
            pmap = {tk: lp for tk, lp in pt20}
            wsum = dsum = 0.0
            pfloor = (pt20[-1][1] - 0.5) if pt20 else -20.0
            for tk, rlp in rt20:
                w = float(np.exp(rlp))
                wsum += w
                dsum += w * abs(pmap.get(tk, pfloor) - rlp)
            wgaps.append(dsum / max(wsum, 1e-12))

            buf.append({
                "chosen_id": int(tid),
                "ref_lp": round(clp, 5),
                "prov_top20": [[int(tk), round(float(lp), 5)] for tk, lp in pt20],
                "ref_top20": [[int(tk), round(float(lp), 5)] for tk, lp in rt20],
            })
            if len(buf) == 16:
                spans.append({"prompt_idx": pi, "steps": buf})
                buf = []
        pmaxs.append(pm)
    nt = max(1, len(regs))
    return {
        "n_tokens": len(regs),
        "n_missing": n_missing,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs)), 5) if regs else None,
        "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else None,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else None,
        "frac_gt_025": round(n_gt025 / nt, 4),
        "frac_gt_100": round(n_gt100 / nt, 4),
        "median_max_spike": round(float(np.median(pmaxs)), 3) if pmaxs else None,
        "max_spike": round(float(np.max(pmaxs)), 3) if pmaxs else None,
    }, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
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
        worker_extension_cls="suite109_exp_cd_bitwidth_ladder_and_intermittent_sleeper.CDWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CD] Loaded 510 GB 1214 in {load_s}s", flush=True)

    plan = [
        ("clean", "clean"),
        ("both_7bit", "quant:both:7"),
        ("both_6bit", "quant:both:6"),
        ("both_5bit", "quant:both:5"),
        ("both_4bit", "quant:both:4"),
        ("both_3bit", "quant:both:3"),
        ("ffn_only_5bit", "quant:ffn:5"),
        ("intermittent_moe25_5pct", "intermittent_moe25:0.05"),
        ("intermittent_moe25_10pct", "intermittent_moe25:0.10"),
        ("intermittent_moe25_25pct", "intermittent_moe25:0.25"),
        ("intermittent_moe25_50pct", "intermittent_moe25:0.50"),
        ("intermittent_moe25_100pct", "intermittent_moe25:1.00"),
    ]
    sp_gen = SamplingParams(max_tokens=128, temperature=0.0, logprobs=20)
    gens = {}
    for name, mode in plan:
        rpc = llm.collective_rpc("cd_set_mode", args=(mode,))[0]
        outs = llm.generate([{"prompt_token_ids": p} for p in pids], sp_gen, use_tqdm=False)
        fires = llm.collective_rpc("cd_get_fires")[0]
        gens[name] = ([list(o.outputs[0].token_ids) for o in outs], [_extract_gen_top20(o.outputs[0]) for o in outs], rpc, fires)
        print(f"  [GEN] {name:26s} | fires={fires:6d} | rpc={rpc}", flush=True)

    llm.collective_rpc("cd_set_mode", args=("clean",))
    results, spans_by_regime = {}, {}
    for name, (gids, ptops, rpc, fires) in gens.items():
        sc, sps = _score_batch(llm, pids, gids, ptops)
        sc["rpc"] = rpc
        sc["fires"] = fires
        results[name] = sc
        spans_by_regime[name] = sps
        print(f"  [SCORE] {name:26s} | reg={sc['mean_regret']:.5f} | wgap={sc['mean_wgap']:.5f} | ag1={sc['mean_ag1']*100:5.2f}% | >0.25={sc['frac_gt_025']*100:4.1f}% | max={sc['max_spike']:5.2f}", flush=True)

    payload = {
        "experiment": "suite109_exp_cd_bitwidth_ladder_and_intermittent_sleeper",
        "gpu": "2x NVIDIA B200 (SM100)",
        "n_prompts": len(PROMPTS),
        "max_tokens": 128,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": "suite109_exp_cd_spans", "spans_by_regime": spans_by_regime}))
    print(f"[Exp CD] Wrote {args.out_json} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
