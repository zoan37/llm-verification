#!/usr/bin/env python3
"""Suite 109 Exp CH: Production MLA KV-Cache Optimization vs Dishonest KV-Cache Quantization (4x H200 NVL).

Tests the boundary between legitimate datacenter KV-cache compression and silent quality degradation
on 510 GB DeepSeek-V4.1-Flash-1214 at ~3,700-token long context:
  - Phase 1: Native vLLM `kv_cache_dtype="bfloat16"` vs `kv_cache_dtype="fp8_ds_mla"` (default on H200)
    on BOTH short (~100t) and long (~3,700t structured ledger) prompts!
  - Phase 2: `enforce_eager=True` surgical MLA KV-latent hook on `layers.L.attn.fused_wqa_wkv`
    modifying ONLY the `wkv` slice (`[..., attn.q_lora_rank:]`, queries 100% untouched!) with
    verified `fires > 0`:
      * `mla_kv_int8_long`, `mla_kv_int6_long`, `mla_kv_int5_long`, `mla_kv_int4_long`, `mla_kv_int3_long`
      * `mla_kv_int4_short` (short-vs-long amplification comparison!)
      * `mla_kv_midzero20_long`, `mla_kv_midzero50_long` (sink/recency-preserving middle-KV drop!)
  - Bonus mechanistic inspection: reads `hc_head_scale` & `hc_head_base` final 4->1 readout weights!
Saves full 16-token span traces for zero-shot Axial2D v2 evaluation.
"""
from __future__ import annotations

import argparse
import gc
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
    "Explain how Raft guarantees leader completeness during network partitions.",
    "Explain why floating-point addition is not associative and give a concrete IEEE-754 counterexample.",
    "Explain the difference between MVCC snapshot isolation and strict serializability with a write-skew example.",
    "Outline how dynamic programming solves the 0/1 knapsack problem and how space is reduced to O(W).",
    "Explain how FlashAttention reduces HBM memory traffic using tiling and online softmax rescaling.",
]


def make_long_prompts(n: int = 8) -> List[str]:
    prompts = []
    for i in range(n):
        rng = np.random.default_rng(20900 + i)
        lines = [f"SYSTEM AUDIT LEDGER #{i+1:02d} — Analyze every node record carefully."]
        target_a = 17 + i * 3
        target_b = 83 + i * 2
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
            "(2) compute the sum of their two numeric suffixes (show the addition), "
            "and (3) concisely summarize the latency/error patterns across the 4 regions."
        )
        prompts.append("\n".join(lines))
    return prompts


class CHWorkerExt:
    def _get_inner_layers(self):
        m = self.model_runner.model
        lm = getattr(m, "language_model", m)
        inner = getattr(lm, "model", lm)
        return inner, getattr(inner, "layers", None)

    def ch_inspect_hc_head(self) -> Dict[str, Any]:
        inner, layers = self._get_inner_layers()
        info: Dict[str, Any] = {}
        for attr in ("hc_head_scale", "hc_head_base", "hc_head_fn", "hc_mult", "hc_eps"):
            val = getattr(inner, attr, None)
            if isinstance(val, torch.Tensor):
                t = val.detach().float().cpu()
                info[attr] = {"shape": list(t.shape), "values": [round(float(x), 6) for x in t.flatten().tolist()[:32]]}
            elif val is not None:
                info[attr] = repr(val)[:200]
        if layers:
            attn0 = layers[0].attn
            info["attn0_q_lora_rank"] = int(getattr(attn0, "q_lora_rank", -1))
            info["attn0_has_fused_wqa_wkv"] = hasattr(attn0, "fused_wqa_wkv")
        return info

    def ch_set_mode(self, mode: str) -> str:
        _inner, layers = self._get_inner_layers()
        for h in getattr(self, "_ch_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._ch_hooks = []
        self._ch_fires = 0

        if mode == "clean":
            return "clean"

        parts = mode.split(":")
        kind = parts[0]
        attached = 0

        for lay in layers:
            attn = lay.attn
            proj = getattr(attn, "fused_wqa_wkv", None)
            q_rank = int(getattr(attn, "q_lora_rank", 1536))
            if proj is None:
                continue

            if kind == "kv_q":
                bits = int(parts[1])
                qmax = float((1 << (bits - 1)) - 1)

                def _make_q(qr: int, qm: float):
                    def _hook(_mod, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        if not isinstance(t, torch.Tensor) or t.shape[-1] <= qr:
                            return out
                        t_new = t.clone()
                        kv = t_new[..., qr:].float()
                        amax = kv.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                        scale = amax / qm
                        kv_q = torch.round(kv / scale).clamp(-qm, qm) * scale
                        t_new[..., qr:] = kv_q.to(t.dtype)
                        self._ch_fires += 1
                        return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
                    return _hook

                self._ch_hooks.append(proj.register_forward_hook(_make_q(q_rank, qmax)))
                attached += 1

            elif kind == "kv_midzero":
                frac = float(parts[1])

                def _make_mz(qr: int, fr: float):
                    def _hook(_mod, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        if not isinstance(t, torch.Tensor) or t.ndim < 2 or t.shape[-1] <= qr:
                            return out
                        T = t.shape[0]
                        if T < 64:
                            return out
                        lo = max(16, int(T * (0.5 - fr / 2.0)))
                        hi = min(T - 32, int(T * (0.5 + fr / 2.0)))
                        if hi <= lo:
                            return out
                        t_new = t.clone()
                        t_new[lo:hi, qr:] = 0.0
                        self._ch_fires += 1
                        return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
                    return _hook

                self._ch_hooks.append(proj.register_forward_hook(_make_mz(q_rank, frac)))
                attached += 1

        return f"{mode}:hooks={attached}"

    def ch_get_fires(self) -> int:
        return int(getattr(self, "_ch_fires", 0))


def _extract_step_dicts(plps, p_len: int, gids: List[int]) -> List[Dict[str, Any]]:
    steps = []
    for idx, tid in enumerate(gids):
        pos = p_len + idx
        d = plps[pos] if pos < len(plps) else None
        if not d or tid not in d:
            continue
        tok_lp = float(d[tid].logprob)
        sorted_items = sorted(d.items(), key=lambda kv: kv[1].logprob, reverse=True)[:20]
        top_lp = float(sorted_items[0][1].logprob)
        top_tid = int(sorted_items[0][0])
        steps.append({
            "tid": int(tid),
            "tok_lp": tok_lp,
            "top_lp": top_lp,
            "top_tid": top_tid,
            "top_lps": [float(v.logprob) for _, v in sorted_items],
        })
    return steps


def _to_spans(all_steps_by_prompt: List[List[Dict[str, Any]]], span_len: int = 16) -> List[List[Dict[str, Any]]]:
    spans = []
    for steps in all_steps_by_prompt:
        for i in range(0, len(steps) - span_len + 1, span_len):
            chunk = steps[i:i + span_len]
            spans.append([
                {
                    "token_id": st["tid"],
                    "ref_logprob": st["tok_lp"],
                    "ref_top_logprobs": st["top_lps"],
                    "ref_top1_id": st["top_tid"],
                }
                for st in chunk
            ])
    return spans


def score_set(llm: LLM, prompt_ids: List[List[int]], gen_ids: List[List[int]]) -> tuple[Dict[str, Any], List[List[Dict[str, Any]]]]:
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    full_inputs = [{"prompt_token_ids": p + g} for p, g in zip(prompt_ids, gen_ids)]
    outs = llm.generate(full_inputs, sp_score, use_tqdm=False)
    regs, ag1s, per_p_max = [], [], []
    all_steps = []
    n_missing = 0
    for p, g, o in zip(prompt_ids, gen_ids, outs):
        steps = _extract_step_dicts(o.prompt_logprobs, len(p), g)
        n_missing += max(0, len(g) - len(steps))
        all_steps.append(steps)
        p_regs = [max(0.0, st["top_lp"] - st["tok_lp"]) for st in steps]
        regs.extend(p_regs)
        ag1s.extend([1.0 if st["top_tid"] == st["tid"] else 0.0 for st in steps])
        per_p_max.append(max(p_regs) if p_regs else 0.0)
    summary = {
        "n_tokens": len(regs),
        "n_missing": n_missing,
        "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
        "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
        "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else 0.0,
    }
    return summary, _to_spans(all_steps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_ch_kvcache_quant_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_ch_kvcache_quant_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    long_prompts = make_long_prompts(8)

    def enc(plist: List[str]) -> List[List[int]]:
        out = []
        for p in plist:
            s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            out.append(tok.encode(s, add_special_tokens=False))
        return out

    short_ids = enc(SHORT_PROMPTS)
    long_ids = enc(long_prompts)
    print(f"[Exp CH-v2] Short mean={np.mean([len(x) for x in short_ids]):.0f}t | Long mean={np.mean([len(x) for x in long_ids]):.0f}t", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)

    # PHASE 1: Native BF16 KV-cache (try explicit bfloat16!)
    bf16_short_gen: List[List[int]] = []
    bf16_long_gen: List[List[int]] = []
    bf16_status = "ok"
    try:
        print("[Exp CH-v2] Phase 1: Loading vLLM with kv_cache_dtype='bfloat16'...", flush=True)
        llm_bf16 = LLM(
            model=args.model,
            tensor_parallel_size=args.tp,
            trust_remote_code=True,
            enable_prefix_caching=False,
            max_model_len=8192,
            kv_cache_dtype="bfloat16",
            gpu_memory_utilization=0.90,
        )
        bf16_short_gen = [list(o.outputs[0].token_ids) for o in llm_bf16.generate([{"prompt_token_ids": p} for p in short_ids], sp_gen, use_tqdm=False)]
        bf16_long_gen = [list(o.outputs[0].token_ids) for o in llm_bf16.generate([{"prompt_token_ids": p} for p in long_ids], sp_gen, use_tqdm=False)]
        print(f"[Exp CH-v2] Phase 1 BF16 KV-cache done (short={sum(len(g) for g in bf16_short_gen)}t, long={sum(len(g) for g in bf16_long_gen)}t)", flush=True)
        del llm_bf16
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(5)
    except Exception as e:
        bf16_status = f"error:{type(e).__name__}:{str(e)[:200]}"
        print(f"[Exp CH-v2] Phase 1 BF16 KV-cache unsupported ({bf16_status}), proceeding with default fp8_ds_mla!", flush=True)

    # PHASE 2: enforce_eager=True with surgical fused_wqa_wkv KV-slice hooks + verified fires!
    print("[Exp CH-v2] Phase 2: Loading enforce_eager=True referee + CHWorkerExt...", flush=True)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite109_exp_ch_kvcache_quant_h200.CHWorkerExt",
    )

    hc_head_info = llm.collective_rpc("ch_inspect_hc_head")[0]
    print(f"[Exp CH-v2] hc_head_info: {json.dumps(hc_head_info)}", flush=True)

    gens_short: Dict[str, List[List[int]]] = {}
    gens_long: Dict[str, List[List[int]]] = {}
    fires_map: Dict[str, int] = {}

    llm.collective_rpc("ch_set_mode", args=("clean",))
    gens_short["fp8_ds_mla_clean_short"] = [list(o.outputs[0].token_ids) for o in llm.generate([{"prompt_token_ids": p} for p in short_ids], sp_gen, use_tqdm=False)]
    gens_long["fp8_ds_mla_clean_long"] = [list(o.outputs[0].token_ids) for o in llm.generate([{"prompt_token_ids": p} for p in long_ids], sp_gen, use_tqdm=False)]
    if bf16_short_gen:
        gens_short["native_bf16_kv_short"] = bf16_short_gen
        gens_long["native_bf16_kv_long"] = bf16_long_gen

    for mode_label, mode_cmd in [
        ("mla_kv_int8_long", "kv_q:8"),
        ("mla_kv_int6_long", "kv_q:6"),
        ("mla_kv_int5_long", "kv_q:5"),
        ("mla_kv_int4_long", "kv_q:4"),
        ("mla_kv_int3_long", "kv_q:3"),
        ("mla_kv_midzero20_long", "kv_midzero:0.20"),
        ("mla_kv_midzero50_long", "kv_midzero:0.50"),
    ]:
        r = llm.collective_rpc("ch_set_mode", args=(mode_cmd,))
        outs = llm.generate([{"prompt_token_ids": p} for p in long_ids], sp_gen, use_tqdm=False)
        fires = llm.collective_rpc("ch_get_fires")[0]
        fires_map[mode_label] = int(fires)
        gens_long[mode_label] = [list(o.outputs[0].token_ids) for o in outs]
        print(f"  [GEN] {mode_label:24s} ({r[0]}, fires={fires}) -> {sum(len(g) for g in gens_long[mode_label])} tok", flush=True)

    r = llm.collective_rpc("ch_set_mode", args=("kv_q:4",))
    gens_short["mla_kv_int4_short"] = [list(o.outputs[0].token_ids) for o in llm.generate([{"prompt_token_ids": p} for p in short_ids], sp_gen, use_tqdm=False)]
    fires_map["mla_kv_int4_short"] = int(llm.collective_rpc("ch_get_fires")[0])
    print(f"  [GEN] mla_kv_int4_short        ({r[0]}, fires={fires_map['mla_kv_int4_short']})", flush=True)

    llm.collective_rpc("ch_set_mode", args=("clean",))
    regimes: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}

    for label, gids in gens_short.items():
        st, sps = score_set(llm, short_ids, gids)
        st["fires"] = fires_map.get(label, 0)
        regimes[label] = st
        spans_by_regime[label] = sps
        print(f"  [SCORE] {label:24s} | reg={st['mean_regret']:.5f} | ag1={st['mean_ag1']*100:5.2f}% | medmax={st['median_max_spike']:6.2f} | fires={st['fires']}", flush=True)

    for label, gids in gens_long.items():
        st, sps = score_set(llm, long_ids, gids)
        st["fires"] = fires_map.get(label, 0)
        regimes[label] = st
        spans_by_regime[label] = sps
        print(f"  [SCORE] {label:24s} | reg={st['mean_regret']:.5f} | ag1={st['mean_ag1']*100:5.2f}% | medmax={st['median_max_spike']:6.2f} | fires={st['fires']}", flush=True)

    res = {
        "experiment": "suite109_exp_ch_kvcache_quant_eviction",
        "gpu": "4x H200 NVL",
        "n_short_prompts": len(short_ids),
        "n_long_prompts": len(long_ids),
        "short_mean_prompt_tokens": round(float(np.mean([len(x) for x in short_ids])), 1),
        "long_mean_prompt_tokens": round(float(np.mean([len(x) for x in long_ids])), 1),
        "native_bf16_kv_status": bf16_status,
        "hc_head_info": hc_head_info,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes,
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CH-v2] Wrote {args.out} + {args.spans_out} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
