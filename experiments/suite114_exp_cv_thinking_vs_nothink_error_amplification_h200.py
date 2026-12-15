#!/usr/bin/env python3
"""Suite 114 Exp CV: Does Chain-of-Thought (`thinking=True`) Amplify Real Weight, Router & MoE Degradation vs `thinking=False`? (4x H200 NVL).

Tests the EXACT SAME 16 prompts and 6 real interventions under BOTH `thinking=False` and `thinking=True`
(`temperature=0.0`, `max_tokens=200`, `logprobs=20`):
  - `honest_clean`
  - `dense_int3_row` (all 210 dense linear layers, per-row INT3)
  - `moe_router_int3_row` (40 MoE router gates, per-row INT3)
  - `lmhead_int3_row` (single lm_head matrix, per-row INT3)
  - `moe25_mask` (25% MoE expert masking)
  - `engram_drop_L14` (residual-isolated L14 Engram delta removal)

Directly measures whether `<think>` CoT tokens exhibit systematically higher regret/Wgap/entropy
amplification than direct `thinking=False` answers on the exact same prompts and hardware!
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite111_exp_cn_real_weight_quant_calibration_h200 import PROMPTS, _top20, _wgap
from suite111_exp_cp_coarse_quant_and_router_h200 import _quant_per_row_sym_


class CVWorkerExt:
    def _cv_init(self) -> None:
        if hasattr(self, "_cv_groups"):
            return
        model = self.model_runner.model
        groups: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {
            "all_dense": [],
            "lm_head": [],
            "router": [],
        }
        self._cv_mode = "clean"
        self._cv_hooks = []
        for name, mod in model.named_modules():
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.ndim == 2:
                if ".attn." in name and any(name.endswith(s) for s in (".fused_wqa_wkv", ".wq_b", ".wo_b")):
                    groups["all_dense"].append((name, w))
                elif ".shared_experts." in name and any(name.endswith(s) for s in (".gate_up_proj", ".down_proj")):
                    groups["all_dense"].append((name, w))
                elif ".engram.wkv" in name:
                    groups["all_dense"].append((name, w))
                elif name.endswith("lm_head"):
                    groups["lm_head"].append((name, w))
                elif name.endswith(".ffn.gate"):
                    groups["router"].append((name, w))
            if name.endswith(".ffn.gate") and hasattr(mod, "weight"):
                li = next((int(p) for p in name.split(".") if p.isdigit()), 0)
                def _mk_m(layer_idx: int):
                    def _hk(_m, _inp, out):
                        if self._cv_mode != "moe25":
                            return out
                        logits = out[0] if isinstance(out, tuple) else out
                        if not isinstance(logits, torch.Tensor) or logits.shape[-1] < 64:
                            return out
                        t = logits.clone()
                        n_exp = t.shape[-1]
                        st = (layer_idx * 17) % n_exp
                        idx = [(st + k) % n_exp for k in range(n_exp // 4)]
                        t[..., idx] = -1e4
                        return (t,) + out[1:] if isinstance(out, tuple) else t
                    return _hk
                self._cv_hooks.append(mod.register_forward_hook(_mk_m(li)))
            if name.endswith("layers.14.engram"):
                def _hk_e(_m, inp, out):
                    if self._cv_mode != "engram_drop_L14":
                        return out
                    h = inp[0] if (isinstance(inp, tuple) and len(inp) > 0) else None
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(h, torch.Tensor) and isinstance(t, torch.Tensor) and h.shape == t.shape:
                        return (h,) + out[1:] if isinstance(out, tuple) else h
                    return out
                self._cv_hooks.append(mod.register_forward_hook(_hk_e))
        self._cv_groups = groups
        self._cv_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}

    def cv_restore(self) -> str:
        self._cv_init()
        self._cv_mode = "clean"
        n = 0
        for pname, (p, orig_cpu) in self._cv_backups.items():
            p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
            n += 1
        self._cv_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def cv_set(self, kind: str) -> str:
        self._cv_init()
        self.cv_restore()
        if kind in ("clean", "moe25", "engram_drop_L14"):
            self._cv_mode = kind
            return f"mode={kind}"
        grp = {"dense_int3_row": "all_dense", "router_int3_row": "router", "lmhead_int3_row": "lm_head"}[kind]
        n = 0
        for pname, p in self._cv_groups[grp]:
            if pname in self._cv_backups:
                continue
            self._cv_backups[pname] = (p, p.detach().to("cpu", copy=True))
            _quant_per_row_sym_(p, 3)
            n += 1
        torch.cuda.synchronize()
        return f"quant:{kind}:n={n}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_cv_thinking_amplification_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cv_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    p_nothink = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in PROMPTS
    ]
    p_think = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=True)
        for p in PROMPTS
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite114_exp_cv_thinking_vs_nothink_error_amplification_h200.CVWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CV] Loaded 510 GB model in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    kinds = ["clean", "dense_int3_row", "router_int3_row", "lmhead_int3_row", "moe25", "engram_drop_L14"]
    gens: Dict[str, List[Dict[str, Any]]] = {}
    for kind in kinds:
        st = llm.collective_rpc("cv_set", args=(kind,))[0]
        for mode_tag, p_list in (("nothink", p_nothink), ("think", p_think)):
            label = f"{mode_tag}_{kind}"
            outs = llm.generate(p_list, sp_gen, use_tqdm=False)
            gens[label] = [
                {
                    "prompt_token_ids": list(o.prompt_token_ids),
                    "token_ids": list(o.outputs[0].token_ids),
                    "prov_lps": [_top20(sd) for sd in o.outputs[0].logprobs],
                }
                for o in outs
            ]
            print(f"  [GEN] {label:26s} ({st}) | tok={sum(len(r['token_ids']) for r in gens[label])}", flush=True)

    llm.collective_rpc("cv_restore")
    regimes_out: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}
    for label, recs in gens.items():
        score_in = [{"prompt_token_ids": r["prompt_token_ids"] + r["token_ids"]} for r in recs]
        outs = llm.generate(score_in, sp_score, use_tqdm=False)
        regs, wgaps, ag1s, ents, per_p_max = [], [], [], [], []
        spans = []
        n_miss = 0
        for r, o in zip(recs, outs):
            plps = o.prompt_logprobs
            start = len(r["prompt_token_ids"])
            steps, p_regs = [], []
            for idx, tid in enumerate(r["token_ids"]):
                pos = start + idx
                if pos <= 0 or pos >= len(plps):
                    n_miss += 1
                    continue
                d = plps[pos]
                if not d or tid not in d:
                    n_miss += 1
                    continue
                ref_lp = float(d[tid].logprob)
                ref_top = _top20(d)
                reg = max(0.0, ref_top[0][1] - ref_lp)
                # Top-20 truncated entropy (nats) to measure intrinsic branching!
                lps_arr = np.array([lp for _, lp in ref_top], dtype=np.float64)
                ps_arr = np.exp(lps_arr - np.max(lps_arr))
                ps_arr /= np.sum(ps_arr)
                ent = float(-np.sum(ps_arr * np.log(np.clip(ps_arr, 1e-12, 1.0))))
                prov_top = r["prov_lps"][idx] if idx < len(r["prov_lps"]) else ref_top
                wg = _wgap(prov_top, ref_top)
                regs.append(reg)
                wgaps.append(wg)
                ents.append(ent)
                p_regs.append(reg)
                ag1s.append(1.0 if ref_top[0][0] == tid else 0.0)
                steps.append({
                    "chosen_id": int(tid),
                    "ref_lp": round(ref_lp, 5),
                    "prov_top20": prov_top,
                    "ref_top20": ref_top,
                })
            per_p_max.append(max(p_regs) if p_regs else 0.0)
            for i in range(0, len(steps) - 16 + 1, 16):
                spans.append({"steps": steps[i:i + 16]})
        regimes_out[label] = {
            "n_tokens": len(regs),
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_entropy_top20": round(float(np.mean(ents)), 4) if ents else 0.0,
            "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
            "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else 0.0,
            "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
            "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
        }
        spans_by_regime[label] = spans
        st = regimes_out[label]
        print(
            f"  [SCORE] {label:26s} | H20={st['mean_entropy_top20']:.3f} reg={st['mean_regret']:.5f} "
            f"wgap={st['mean_wgap']:.5f} ag1={st['mean_ag1']*100:5.2f}% medmax={st['median_max_spike']:5.2f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite114_exp_cv_thinking_vs_nothink_amplification",
        "gpu": "4x H200 NVL",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CV] Saved {args.out} + {args.spans_out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
