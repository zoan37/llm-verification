#!/usr/bin/env python3
"""Suite 108 Exp BX: Architectural Component Precision & Fault-Sensitivity Atlas on 510 GB
DeepSeek-V4.1-Flash-1214 (`2x B200`, warm `max_model_len=4096`)!

Maps how strongly subtle weight/activation precision degradation in individual non-MoE components
shows up in logit regret, Wgap, and zero-shot `Axial2D v2`:
  1. `clean`                    : Official 510 GB 1214 baseline
  2. `lm_head_int8_sim`         : Per-token symmetric INT8 fake-quant on final hidden state (core.norm output / LM-head input)
  3. `lm_head_int4_sim`         : Per-token symmetric INT4 fake-quant on final hidden state (core.norm output / LM-head input)
  4. `embed_int8_sim`           : Per-token INT8 fake-quant on token embedding output
  5. `embed_int4_sim`           : Per-token INT4 fake-quant on token embedding output
  6. `final_norm_noise_1pct`    : Static 1% per-channel multiplicative gain drift on final RMSNorm output
  7. `final_norm_noise_3pct`    : Static 3% per-channel multiplicative gain drift on final RMSNorm output
  8. `attn_out_int8_all40`      : Per-token INT8 fake-quant on attention output across all 40 layers
  9. `attn_out_int4_all40`      : Per-token INT4 fake-quant on attention output across all 40 layers
  10. `ffn_out_int8_all40`      : Per-token INT8 fake-quant on FFN/MoE output across all 40 layers
  11. `ffn_out_int4_all40`      : Per-token INT4 fake-quant on FFN/MoE output across all 40 layers
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


PROMPTS_12 = [
    "Explain why the CAP theorem forces a tradeoff between consistency and availability during a network partition.",
    "Write a concise Python function implementing binary search on a sorted list and prove its loop invariant.",
    "Derive the time complexity of building a binary heap bottom-up in O(n) time.",
    "Explain how virtual memory page tables and TLBs accelerate address translation on modern x86-64 CPUs.",
    "Summarize the difference between L1 and L2 regularization in logistic regression and their effect on sparsity.",
    "Explain how HTTPS certificate pinning works and why operational rotation makes it brittle.",
    "Write a short C function to reverse a singly linked list in place with O(1) extra space.",
    "Explain how Raft prevents stale leaders from committing entries using term numbers and log matching.",
    "Describe why floating-point catastrophic cancellation occurs when subtracting nearly equal numbers.",
    "Explain how B-tree split operations keep all leaves at the same depth.",
    "Compare write-through and write-back CPU caches with respect to memory bandwidth and coherence traffic.",
    "Explain why quantizing the final RMSNorm or LM head can distort output logprobs differently from quantizing inner FFN layers.",
]


def _fake_quant_per_token(t, bits: int):
    import torch
    qmax = float((1 << (bits - 1)) - 1)
    tf = t.float()
    scale = tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.round(tf / scale).clamp(-qmax, qmax) * scale
    return q.to(t.dtype)


class ComponentFaultExt:
    def _get_core(self):
        model = self.model_runner.model
        return getattr(getattr(model, "language_model", model), "model", model)

    def clear_faults(self) -> int:
        fires = int(getattr(self, "_bx_fires", 0))
        for h in getattr(self, "_bx_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._bx_hooks = []
        self._bx_fires = 0
        return fires

    def set_fault(self, mode: str) -> str:
        import torch

        self.clear_faults()
        if mode == "clean":
            return "clean"
        core = self._get_core()
        layers = core.layers

        if mode in ("embed_int8_sim", "embed_int4_sim"):
            bits = 8 if "int8" in mode else 4
            emb = getattr(core, "embed_tokens", None) or getattr(core, "embed", None)
            if emb is None:
                return "no_embed"
            def _h(_m, _i, out):
                self._bx_fires += 1
                return _fake_quant_per_token(out, bits)
            self._bx_hooks.append(emb.register_forward_hook(_h))
            return f"set:{mode}"

        if mode in ("lm_head_int8_sim", "lm_head_int4_sim", "final_norm_noise_1pct", "final_norm_noise_3pct"):
            norm = getattr(core, "norm", None)
            if norm is None:
                return "no_norm"
            if "int" in mode:
                bits = 8 if "int8" in mode else 4
                def _h(_m, _i, out):
                    self._bx_fires += 1
                    if isinstance(out, tuple):
                        return (_fake_quant_per_token(out[0], bits),) + out[1:]
                    return _fake_quant_per_token(out, bits)
                self._bx_hooks.append(norm.register_forward_hook(_h))
                return f"set:{mode}"
            pct = 0.01 if "1pct" in mode else 0.03
            cache: Dict[Any, torch.Tensor] = {}
            def _hn(_m, _i, out):
                self._bx_fires += 1
                is_t = isinstance(out, tuple)
                t = out[0] if is_t else out
                key = (t.shape[-1], t.device, t.dtype)
                if key not in cache:
                    g = torch.Generator(device=t.device).manual_seed(10855)
                    cache[key] = (1.0 + pct * torch.randn((t.shape[-1],), generator=g, device=t.device)).to(t.dtype)
                t2 = t * cache[key]
                return (t2,) + out[1:] if is_t else t2
            self._bx_hooks.append(norm.register_forward_hook(_hn))
            return f"set:{mode}"

        if mode.startswith("attn_out_int") or mode.startswith("ffn_out_int"):
            bits = 8 if "int8" in mode else 4
            attr = "attn" if mode.startswith("attn") else "ffn"
            n_h = 0
            for lay in layers:
                sub = getattr(lay, attr, None)
                if sub is None:
                    continue
                def _make(b: int):
                    def _h(_m, _i, out):
                        self._bx_fires += 1
                        if isinstance(out, tuple):
                            return (_fake_quant_per_token(out[0], b),) + out[1:]
                        return _fake_quant_per_token(out, b)
                    return _h
                self._bx_hooks.append(sub.register_forward_hook(_make(bits)))
                n_h += 1
            return f"set:{mode}:hooks={n_h}"

        return f"unknown:{mode}"


def _top20(lp_dict: Any) -> List[List[Any]]:
    if not lp_dict:
        return []
    items = sorted(((int(k), float(v.logprob)) for k, v in lp_dict.items()), key=lambda kv: kv[1], reverse=True)[:20]
    return [[tid, round(lp, 6)] for tid, lp in items]


def _wgap(ptop: List[List[Any]], rtop: List[List[Any]]) -> float:
    if not ptop or not rtop:
        return 0.0
    pmap = {tid: lp for tid, lp in ptop}
    pfloor = ptop[-1][1] - 0.5
    num = den = 0.0
    for tid, rlp in rtop:
        p = math.exp(max(-20.0, rlp))
        num += p * abs(pmap.get(tid, pfloor) - rlp)
        den += p
    return num / max(den, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts_ids = []
    for p in PROMPTS_12:
        s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        prompts_ids.append(tok.encode(s, add_special_tokens=False))
    prompts_in = [{"prompt_token_ids": pid} for pid in prompts_ids]

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        enforce_eager=True,
        worker_extension_cls="__main__.ComponentFaultExt",
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BX] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    modes = [
        "clean",
        "embed_int8_sim",
        "embed_int4_sim",
        "lm_head_int8_sim",
        "lm_head_int4_sim",
        "final_norm_noise_1pct",
        "final_norm_noise_3pct",
        "attn_out_int8_all40",
        "attn_out_int4_all40",
        "ffn_out_int8_all40",
        "ffn_out_int4_all40",
    ]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    raw_gen: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        rpc = llm.collective_rpc("set_fault", args=(mode,))
        outs = llm.generate(prompts_in, sp_gen, use_tqdm=False)
        fires = sum(x for x in llm.collective_rpc("clear_faults") if isinstance(x, int))
        raw_gen[mode] = {
            "fires": fires,
            "rpc": str(rpc[0]),
            "items": [
                {"token_ids": list(o.outputs[0].token_ids), "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])]}
                for o in outs
            ],
        }
        print(f"  [GEN] {mode:24s} | fires={fires:6d} | rpc={rpc[0]}", flush=True)

    llm.collective_rpc("clear_faults")
    results: Dict[str, Any] = {}
    spans_by_mode: Dict[str, Any] = {}
    for mode in modes:
        items = raw_gen[mode]["items"]
        sc_in = [{"prompt_token_ids": pid + it["token_ids"]} for pid, it in zip(prompts_ids, items)]
        sc_outs = llm.generate(sc_in, sp_score, use_tqdm=False)
        regs, wgaps, p_max = [], [], []
        ag1 = n_tok = n_miss = 0
        spans = []
        for p_idx, (pid, it, out) in enumerate(zip(prompts_ids, items, sc_outs)):
            plps = out.prompt_logprobs
            plen = len(pid)
            pr = []
            buf = []
            for i, tid in enumerate(it["token_ids"]):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    n_miss += 1
                    continue
                rtop = _top20(plps[pos])
                if not rtop:
                    continue
                rmap = {tk: lp for tk, lp in rtop}
                best_tid, best_lp = rtop[0]
                if tid in rmap:
                    clp = rmap[tid]
                else:
                    n_miss += 1
                    clp = rtop[-1][1] - 0.5
                reg = max(0.0, best_lp - clp)
                regs.append(reg)
                pr.append(reg)
                if tid == best_tid:
                    ag1 += 1
                ptop = it["prov_top20"][i] if i < len(it["prov_top20"]) else []
                wgaps.append(_wgap(ptop, rtop))
                n_tok += 1
                if len(ptop) >= 5:
                    buf.append({"chosen_id": int(tid), "prov_top20": ptop, "ref_top20": rtop})
                    if len(buf) == 16:
                        spans.append({"prompt_idx": p_idx, "steps": buf})
                        buf = []
            p_max.append(max(pr) if pr else 0.0)
        row = {
            "fires": raw_gen[mode]["fires"],
            "rpc": raw_gen[mode]["rpc"],
            "n_tokens": n_tok,
            "n_missing": n_miss,
            "mean_regret": round(statistics.mean(regs), 5) if regs else 0.0,
            "mean_wgap": round(statistics.mean(wgaps), 5) if wgaps else 0.0,
            "mean_ag1": round(ag1 / max(n_tok, 1), 4),
            "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
            "max_spike": round(max(p_max), 3) if p_max else 0.0,
        }
        results[mode] = row
        spans_by_mode[mode] = spans
        print(
            f"  [SCORE] {mode:24s} | reg={row['mean_regret']:.5f} | wgap={row['mean_wgap']:.5f} "
            f"| ag1={row['mean_ag1']:.4f} | medmax={row['median_max_spike']:.2f} | max={row['max_spike']:.2f}",
            flush=True,
        )

    out_payload = {
        "experiment": "suite108_exp_bx_component_fault_atlas",
        "gpu": "2x NVIDIA B200 (SM100)",
        "n_prompts": len(PROMPTS_12),
        "max_tokens": args.max_tokens,
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": out_payload["experiment"], "spans_by_regime": spans_by_mode}))
    print(f"\n[Exp BX] WROTE {args.out_json} and {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
