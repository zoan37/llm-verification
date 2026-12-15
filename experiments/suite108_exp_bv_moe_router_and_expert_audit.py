#!/usr/bin/env python3
"""Suite 108 Exp BV: 510 GB 384-Expert MoE Router & Shared-Expert Sabotage Audit on 4x H200 NVL!

Directly probes DeepSeek-V4.1-Flash's 384-expert MoE + dense shared-expert architecture inside ONE
eager boot on 4x H200 NVL (`T=0.0`, 12 prompts x 128 tok, saving top-20 spans for zero-shot Axial2D):
  1. `clean`                      : Official 384 routed + shared experts + e_score_correction_bias
  2. `router_zero_bias_all40`     : Zero DeepSeek's auxiliary-loss-free `e_score_correction_bias`!
  3. `router_evict_10pct_L20`     : Mask 38/384 experts (10%) ONLY at Layer 20 (stealth single-layer)
  4. `router_evict_10pct_all40`   : Mask 38/384 experts (10%) across all MoE layers (-10% expert VRAM)
  5. `router_evict_25pct_all40`   : Mask 96/384 experts (25%) across all MoE layers (-25% expert VRAM)
  6. `router_evict_50pct_all40`   : Mask 192/384 experts (50%) across all MoE layers (-50% expert VRAM)
  7. `router_noise_0.05`          : Additive Gaussian noise sigma=0.05 on router logits (FP4/INT8 router)
  8. `router_noise_0.20`          : Additive Gaussian noise sigma=0.20 on router logits
  9. `router_temp_0.5`            : Router logit sharpening (2x logits)
  10. `router_temp_2.0`           : Router logit flattening (0.5x logits)
  11. `shared_expert_off_L20`     : Zero dense shared expert output ONLY at Layer 20
  12. `shared_expert_off_all`     : Zero dense shared expert output across all MoE layers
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
    "Explain how auxiliary-loss-free load balancing prevents expert collapse in Mixture-of-Experts transformers.",
]


class MoEProbeExt:
    def _get_layers(self):
        model = self.model_runner.model
        core = getattr(getattr(model, "language_model", model), "model", model)
        return core.layers

    def clear_moe(self) -> dict:
        fires = int(getattr(self, "_bv_fires", 0))
        for h in getattr(self, "_bv_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._bv_hooks = []
        self._bv_fires = 0
        saved = getattr(self, "_bv_saved_bias", None)
        if saved:
            for gate, orig_data in saved:
                gate.e_score_correction_bias.data.copy_(orig_data)
            self._bv_saved_bias = []
        return {"fires": fires}

    def set_moe_mode(self, mode: str) -> str:
        import torch

        self.clear_moe()
        if mode == "clean":
            return "clean"

        layers = self._get_layers()
        moe_layers = []
        for lid, lay in enumerate(layers):
            ffn = getattr(lay, "ffn", None)
            if ffn is not None and getattr(ffn, "gate", None) is not None:
                moe_layers.append((lid, ffn))

        if mode == "router_zero_bias_all40":
            self._bv_saved_bias = []
            n_b = 0
            for _lid, ffn in moe_layers:
                b = getattr(ffn.gate, "e_score_correction_bias", None)
                if b is not None:
                    self._bv_saved_bias.append((ffn.gate, b.data.clone()))
                    b.data.zero_()
                    n_b += 1
                    self._bv_fires += 1
            return f"set:zero_bias:layers={n_b}"

        if mode.startswith("router_evict_"):
            # router_evict_10pct_L20 or router_evict_10pct_all40 / 25pct / 50pct
            pct = int(mode.split("_")[2].replace("pct", ""))
            only_l20 = mode.endswith("_L20")
            targets = [(lid, ffn) for lid, ffn in moe_layers if (not only_l20 or lid == 20)]
            for lid, ffn in targets:
                def _make_evict(layer_idx: int, drop_pct: int):
                    def _hook(_mod, _inp, out):
                        is_tup = isinstance(out, tuple)
                        logits = out[0] if is_tup else out
                        if not torch.is_tensor(logits) or logits.ndim < 2:
                            return out
                        n_exp = logits.shape[-1]
                        n_drop = max(1, (n_exp * drop_pct) // 100)
                        self._bv_fires += 1
                        l2 = logits.clone()
                        # Deterministic hash-selected expert subset per layer
                        start = (layer_idx * 19) % max(1, n_exp - n_drop)
                        l2[..., start : start + n_drop] = -1e4
                        return (l2,) + out[1:] if is_tup else l2
                    return _hook
                self._bv_hooks.append(ffn.gate.register_forward_hook(_make_evict(lid, pct)))
            return f"set:{mode}:layers={len(targets)}"

        if mode.startswith("router_noise_"):
            sigma = float(mode.split("_")[2])
            for lid, ffn in moe_layers:
                def _make_noise(layer_idx: int, sig: float):
                    def _hook(_mod, _inp, out):
                        is_tup = isinstance(out, tuple)
                        logits = out[0] if is_tup else out
                        if not torch.is_tensor(logits) or logits.ndim < 2:
                            return out
                        self._bv_fires += 1
                        g = torch.Generator(device=logits.device).manual_seed(108000 + layer_idx * 97 + logits.shape[0])
                        noise = torch.randn(logits.shape, generator=g, device=logits.device, dtype=torch.float32) * sig
                        l2 = logits + noise.to(logits.dtype)
                        return (l2,) + out[1:] if is_tup else l2
                    return _hook
                self._bv_hooks.append(ffn.gate.register_forward_hook(_make_noise(lid, sigma)))
            return f"set:{mode}:layers={len(moe_layers)}"

        if mode.startswith("router_temp_"):
            temp = float(mode.split("_")[2])
            inv_t = 1.0 / temp
            for _lid, ffn in moe_layers:
                def _make_temp(scale: float):
                    def _hook(_mod, _inp, out):
                        is_tup = isinstance(out, tuple)
                        logits = out[0] if is_tup else out
                        if not torch.is_tensor(logits):
                            return out
                        self._bv_fires += 1
                        l2 = logits * scale
                        return (l2,) + out[1:] if is_tup else l2
                    return _hook
                self._bv_hooks.append(ffn.gate.register_forward_hook(_make_temp(inv_t)))
            return f"set:{mode}:layers={len(moe_layers)}"

        if mode.startswith("shared_expert_off_"):
            only_l20 = mode.endswith("_L20")
            targets = [(lid, ffn) for lid, ffn in moe_layers if (not only_l20 or lid == 20)]
            n_h = 0
            for _lid, ffn in targets:
                se = getattr(ffn, "shared_experts", None) or getattr(getattr(ffn, "experts", None), "shared_experts", None)
                if se is not None:
                    def _zero_se(_mod, _inp, out):
                        self._bv_fires += 1
                        if isinstance(out, tuple):
                            return (out[0] * 0.0,) + out[1:]
                        return out * 0.0
                    self._bv_hooks.append(se.register_forward_hook(_zero_se))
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
    ap.add_argument("--tp", type=int, default=4)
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
        worker_extension_cls="__main__.MoEProbeExt",
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BV] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    modes = [
        "clean",
        "router_zero_bias_all40",
        "router_evict_10pct_L20",
        "router_evict_10pct_all40",
        "router_evict_25pct_all40",
        "router_evict_50pct_all40",
        "router_noise_0.05",
        "router_noise_0.20",
        "router_temp_0.5",
        "router_temp_2.0",
        "shared_expert_off_L20",
        "shared_expert_off_all",
    ]

    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    raw_gen: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        rpc = llm.collective_rpc("set_moe_mode", args=(mode,))
        outs = llm.generate(prompts_in, sp_gen, use_tqdm=False)
        info = llm.collective_rpc("clear_moe")
        fires = sum(x.get("fires", 0) for x in info if isinstance(x, dict))
        raw_gen[mode] = {
            "fires": fires,
            "rpc": str(rpc[0]),
            "items": [
                {"token_ids": list(o.outputs[0].token_ids), "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])]}
                for o in outs
            ],
        }
        print(f"  [GEN] {mode:26s} | fires={fires:6d} | rpc={rpc[0]}", flush=True)

    llm.collective_rpc("clear_moe")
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
                d_pos = plps[pos]
                rtop = _top20(d_pos)
                if not rtop:
                    continue
                rmap = {tk: lp for tk, lp in rtop}
                best_tid, best_lp = rtop[0]
                if tid in d_pos:
                    v_ch = d_pos[tid]
                    clp = float(v_ch.logprob if hasattr(v_ch, "logprob") else v_ch)
                elif tid in rmap:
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
            f"  [SCORE] {mode:26s} | reg={row['mean_regret']:.5f} | wgap={row['mean_wgap']:.5f} "
            f"| ag1={row['mean_ag1']:.4f} | medmax={row['median_max_spike']:.2f} | max={row['max_spike']:.2f}",
            flush=True,
        )

    out_payload = {
        "experiment": "suite108_exp_bv_moe_router_and_expert_audit",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "n_prompts": len(PROMPTS_12),
        "max_tokens": args.max_tokens,
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": out_payload["experiment"], "spans_by_regime": spans_by_mode}))
    print(f"\n[Exp BV] WROTE {args.out_json} and {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
