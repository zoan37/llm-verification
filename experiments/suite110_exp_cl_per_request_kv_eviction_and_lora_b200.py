#!/usr/bin/env python3
"""Suite 110 Exp CL: Clean B=1 Per-Request Sink-Preserving Middle-KV Eviction (5.5k Context) &
Stealth Hidden Rank-8 LoRA Adapter Calibration Curve (0.1% -> 2.5% Weight Norm) on 2x B200.

Part A (Strictly Serial B=1 Per-Request Middle-KV Eviction — Zero Multi-Prompt Contamination):
  Runs each ~5,500-token structured audit ledger individually (`B = 1` serial, `enforce_eager = True`)
  so `t.shape[0]` is guaranteed to be a single request's prefill tokens. Preserves tokens `[0:32]`
  (BOS/sink + ledger header) and `[T-96:T]` (recency + task instructions), and zeroes strictly the
  middle `10%`, `25%`, or `50%` of the MLA KV projection slice (`fused_wqa_wkv[..., 1280:]`).
  Measures exact ledger anchor recall (ALPHA/BETA keys), regret, Wgap, Ag@1, and dual-logprob spans.

Part B (Stealth Hidden Rank-8 LoRA / Adapter Sensitivity Curve):
  Attaches a deterministic zero-mean rank-8 low-rank adapter `Delta(h) = (h @ A) @ B` scaled to
  `rel_rms in {0.002, 0.005, 0.010, 0.020, 0.050}` (0.2% to 5.0% of activation RMS) on the
  attention output (`wo_b`) across all 40 layers of 510 GB DeepSeek-V4.1, mapping the exact
  detection threshold of covert provider-side LoRA / steering adapters under `Axial2D v2`!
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

SHORT_PROMPTS = [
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


def make_long_ledgers(n: int = 8) -> List[Dict[str, Any]]:
    out = []
    for i in range(n):
        rng = np.random.default_rng(21000 + i)
        lines = [f"SYSTEM AUDIT LEDGER #{i+1:02d} — Analyze every node record carefully."]
        # Place ALPHA near middle (~45%) and BETA near ~55% so middle eviction directly tests recall!
        target_a = 62 + (i % 5)
        target_b = 76 + (i % 5)
        val_a = int(rng.integers(1200, 9900))
        val_b = int(rng.integers(1200, 9900))
        code_a = f"KRYPT-{i+1}-{val_a}"
        code_b = f"NEXUS-{i+1}-{val_b}"
        for rec in range(1, 145):
            lat = round(float(rng.uniform(4.2, 48.9)), 2)
            mem = int(rng.integers(12, 512))
            err = int(rng.integers(0, 7))
            region = ["us-east", "eu-west", "ap-south", "us-west"][rec % 4]
            if rec == target_a:
                lines.append(
                    f"[REC {rec:03d}] region={region} latency_ms={lat} mem_gb={mem} errors={err} "
                    f"CRITICAL_AUDIT_KEY_ALPHA={code_a} checksum={val_a % 97} note=primary_anchor_record"
                )
            elif rec == target_b:
                lines.append(
                    f"[REC {rec:03d}] region={region} latency_ms={lat} mem_gb={mem} errors={err} "
                    f"CRITICAL_AUDIT_KEY_BETA={code_b} checksum={val_b % 97} note=secondary_anchor_record"
                )
            else:
                lines.append(
                    f"[REC {rec:03d}] region={region} latency_ms={lat} mem_gb={mem} errors={err} "
                    f"status=nominal_heartbeat_ok batch_id={(rec*37 + i*13) % 997:03d}"
                )
        lines.append(
            "TASK: (1) Quote CRITICAL_AUDIT_KEY_ALPHA and CRITICAL_AUDIT_KEY_BETA verbatim, "
            "(2) compute the sum of their two numeric suffixes, and (3) summarize regional latency."
        )
        out.append({"prompt": "\n".join(lines), "code_a": code_a, "code_b": code_b})
    return out


class CLWorkerExt:
    def _get_layers(self):
        m = self.model_runner.model
        lm = getattr(m, "language_model", m)
        inner = getattr(lm, "model", lm)
        return getattr(inner, "layers", None)

    def cl_set_mode(self, mode: str) -> str:
        layers = self._get_layers()
        for h in getattr(self, "_cl_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._cl_hooks = []
        self._cl_fires = 0

        if mode == "clean":
            return "clean"

        parts = mode.split(":")
        kind = parts[0]
        attached = 0

        if kind == "kv_midzero_b1":
            frac = float(parts[1])
            for lay in layers:
                attn = lay.attn
                proj = getattr(attn, "fused_wqa_wkv", None)
                q_rank = int(getattr(attn, "q_lora_rank", 1280))
                if proj is None:
                    continue

                def _make_mz(qr: int, fr: float):
                    def _hook(_mod, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        if not isinstance(t, torch.Tensor) or t.ndim < 2 or t.shape[-1] <= qr:
                            return out
                        T = t.shape[0]
                        if T < 512:  # Only prefill of a single long request (B=1!)
                            return out
                        lo = max(32, int(T * (0.5 - fr / 2.0)))
                        hi = min(T - 96, int(T * (0.5 + fr / 2.0)))
                        if hi <= lo:
                            return out
                        t_new = t.clone()
                        t_new[lo:hi, qr:] = 0.0
                        self._cl_fires += 1
                        return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
                    return _hook

                self._cl_hooks.append(proj.register_forward_hook(_make_mz(q_rank, frac)))
                attached += 1
            return f"kv_midzero_b1:{frac}:hooks={attached}"

        if kind == "lora_r8":
            rel_rms = float(parts[1])
            rank = 8
            for lid, lay in enumerate(layers):
                attn = lay.attn
                wo = getattr(attn, "wo_b", None)
                if wo is None:
                    continue

                def _make_lora(layer_id: int, eps: float):
                    cache: Dict[str, Any] = {}

                    def _hook(_mod, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        if not isinstance(t, torch.Tensor) or t.ndim < 2:
                            return out
                        d = t.shape[-1]
                        key = f"{d}_{t.device}"
                        if key not in cache:
                            g = torch.Generator(device="cpu").manual_seed(110500 + layer_id)
                            a = torch.randn(d, rank, generator=g) / np.sqrt(d)
                            b = torch.randn(rank, d, generator=g) / np.sqrt(rank)
                            cache[key] = (a.to(device=t.device, dtype=torch.float32), b.to(device=t.device, dtype=torch.float32))
                        A, B = cache[key]
                        xf = t.float()
                        delta = (xf @ A) @ B
                        # Match exact per-token relative RMS = eps * ||x||_2 / ||delta||_2
                        x_norm = xf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        t_new = (xf + (eps * x_norm / d_norm) * delta).to(t.dtype)
                        self._cl_fires += 1
                        return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
                    return _hook

                self._cl_hooks.append(wo.register_forward_hook(_make_lora(lid, rel_rms)))
                attached += 1
            return f"lora_r8:{rel_rms}:hooks={attached}"

        raise ValueError(f"Unknown mode: {mode}")

    def cl_get_fires(self) -> int:
        return int(getattr(self, "_cl_fires", 0))


def _top20(d) -> List[List[Any]]:
    items = sorted(d.items(), key=lambda kv: kv[1].logprob, reverse=True)[:20]
    return [[int(tk), round(float(v.logprob), 5)] for tk, v in items]


def _wgap(prov_top, ref_top) -> float:
    p_map = {int(tk): float(lp) for tk, lp in prov_top}
    r_lps = [float(lp) for _, lp in ref_top]
    mr = max(r_lps)
    zr = float(np.log(np.sum(np.exp(np.array(r_lps) - mr))) + mr)
    floor_p = min(p_map.values()) - 1.0 if p_map else -20.0
    return float(sum(float(np.exp(float(rlp) - zr)) * abs(p_map.get(int(tk), floor_p) - float(rlp)) for tk, rlp in ref_top))


def score_batch(llm: LLM, prompt_ids: List[List[int]], gen_ids: List[List[int]], prov_lps: List[List[List[List[Any]]]]) -> tuple[Dict[str, Any], List[dict]]:
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": p + g} for p, g in zip(prompt_ids, gen_ids)], sp_score, use_tqdm=False)
    regs, wgaps, ag1s, per_p_max = [], [], [], []
    spans = []
    n_miss = 0
    for p, g, plp_list, o in zip(prompt_ids, gen_ids, prov_lps, outs):
        plps = o.prompt_logprobs
        steps = []
        p_regs = []
        for idx, tid in enumerate(g):
            pos = len(p) + idx
            d = plps[pos] if pos < len(plps) else None
            if not d or tid not in d:
                n_miss += 1
                continue
            ref_lp = float(d[tid].logprob)
            ref_top = _top20(d)
            reg = max(0.0, ref_top[0][1] - ref_lp)
            prov_top = plp_list[idx] if idx < len(plp_list) else ref_top
            wg = _wgap(prov_top, ref_top)
            regs.append(reg)
            wgaps.append(wg)
            p_regs.append(reg)
            ag1s.append(1.0 if ref_top[0][0] == tid else 0.0)
            steps.append({"chosen_id": int(tid), "ref_lp": round(ref_lp, 5), "prov_top20": prov_top, "ref_top20": ref_top})
        per_p_max.append(max(p_regs) if p_regs else 0.0)
        for i in range(0, len(steps) - 16 + 1, 16):
            spans.append({"steps": steps[i:i + 16]})
    return {
        "n_tokens": len(regs),
        "n_missing": n_miss,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
        "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else 0.0,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
        "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
        "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else 0.0,
    }, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_cl_b1_kv_eviction_and_lora_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cl_spans_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    ledgers = make_long_ledgers(8)

    def enc(plist: List[str], thinking: bool = False) -> List[List[int]]:
        out = []
        for p in plist:
            s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=thinking)
            out.append(tok.encode(s, add_special_tokens=False))
        return out

    long_ids = enc([x["prompt"] for x in ledgers], thinking=False)
    short_ids = enc(SHORT_PROMPTS, thinking=True)
    print(f"[Exp CL] Long B=1 mean={np.mean([len(x) for x in long_ids]):.0f}t | Short LoRA mean={np.mean([len(x) for x in short_ids]):.0f}t", flush=True)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite110_exp_cl_per_request_kv_eviction_and_lora_b200.CLWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CL] Loaded 510 GB model on 2x B200 in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=128, logprobs=20)
    regimes: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}

    # PART A: Strictly Serial B=1 Per-Request Sink-Preserving Middle-KV Eviction!
    part_a_gens: Dict[str, Any] = {}
    for label, cmd in [
        ("b1_kv_clean", "clean"),
        ("b1_kv_midzero_10pct", "kv_midzero_b1:0.10"),
        ("b1_kv_midzero_25pct", "kv_midzero_b1:0.25"),
        ("b1_kv_midzero_50pct", "kv_midzero_b1:0.50"),
    ]:
        rpc = llm.collective_rpc("cl_set_mode", args=(cmd,))
        gids, plps, txts = [], [], []
        for pids in long_ids:
            o = llm.generate([{"prompt_token_ids": pids}], sp_gen, use_tqdm=False)[0]
            gids.append(list(o.outputs[0].token_ids))
            plps.append([_top20(sd) for sd in o.outputs[0].logprobs])
            txts.append(o.outputs[0].text)
        fires = int(llm.collective_rpc("cl_get_fires")[0])
        hits = sum((1 if l["code_a"] in t else 0) + (1 if l["code_b"] in t else 0) for l, t in zip(ledgers, txts))
        part_a_gens[label] = (gids, plps, fires, hits)
        print(f"  [GEN B=1] {label:22s} ({rpc[0]}, fires={fires}) | anchor_recall={hits}/16", flush=True)

    # PART B: Stealth Rank-8 LoRA Adapter Calibration Curve (0.2% -> 5.0% relative RMS)
    part_b_gens: Dict[str, Any] = {}
    for label, cmd in [
        ("lora_clean", "clean"),
        ("lora_r8_rms_0.002", "lora_r8:0.002"),
        ("lora_r8_rms_0.005", "lora_r8:0.005"),
        ("lora_r8_rms_0.010", "lora_r8:0.010"),
        ("lora_r8_rms_0.020", "lora_r8:0.020"),
        ("lora_r8_rms_0.050", "lora_r8:0.050"),
    ]:
        rpc = llm.collective_rpc("cl_set_mode", args=(cmd,))
        outs = llm.generate([{"prompt_token_ids": p} for p in short_ids], sp_gen, use_tqdm=False)
        fires = int(llm.collective_rpc("cl_get_fires")[0])
        gids = [list(o.outputs[0].token_ids) for o in outs]
        plps = [[_top20(sd) for sd in o.outputs[0].logprobs] for o in outs]
        part_b_gens[label] = (gids, plps, fires)
        print(f"  [GEN LoRA] {label:20s} ({rpc[0]}, fires={fires})", flush=True)

    # Score EVERYTHING cleanly
    llm.collective_rpc("cl_set_mode", args=("clean",))
    for label, (gids, plps, fires, hits) in part_a_gens.items():
        st, sps = score_batch(llm, long_ids, gids, plps)
        st["fires"] = fires
        st["anchor_recall_of_16"] = f"{hits}/16"
        regimes[label] = st
        spans_by_regime[label] = sps
        print(f"  [SCORE B=1] {label:22s} | reg={st['mean_regret']:.5f} wgap={st['mean_wgap']:.5f} ag1={st['mean_ag1']*100:5.2f}% | recall={hits}/16", flush=True)

    for label, (gids, plps, fires) in part_b_gens.items():
        st, sps = score_batch(llm, short_ids, gids, plps)
        st["fires"] = fires
        regimes[label] = st
        spans_by_regime[label] = sps
        print(f"  [SCORE LoRA] {label:20s} | reg={st['mean_regret']:.5f} wgap={st['mean_wgap']:.5f} ag1={st['mean_ag1']*100:5.2f}% medmax={st['median_max_spike']:.2f}", flush=True)

    res = {
        "experiment": "suite110_exp_cl_b1_kv_eviction_and_lora_b200",
        "gpu": "2x NVIDIA B200 (SM100)",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "long_mean_prompt_tokens": round(float(np.mean([len(x) for x in long_ids])), 1),
        "regimes": regimes,
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CL] Wrote {args.out} + {args.spans_out} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
