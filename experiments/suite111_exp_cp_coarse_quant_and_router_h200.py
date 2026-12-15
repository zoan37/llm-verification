#!/usr/bin/env python3
"""Suite 111 Exp CP: Coarse Per-Row Weight Quantization, Embedding Table, LM-Head & MoE Router Gate Calibration (4x H200 NVL).

Extends Exp CN's group-32 dense-weight calibration to answer four frontier questions on 510 GB DeepSeek-V4.1:
  1. Per-row (coarse per-channel) vs group-32 quantization on all 210 dense linear layers (`all_dense_linear`).
  2. `lm_head` per-row INT4/INT3 and group-32 INT2 stress (comparing against Exp CN's single-tensor INT3 = 0.02709!).
  3. Input embedding table (`embed_tokens`) INT4/INT3 group-32 quantization.
  4. 40-layer MoE router gate (`layers.[0-39].ffn.gate`, 384 experts!) INT4/INT3 weight quantization —
     does quantizing the tiny BF16 MoE router weights silently misroute top-K experts?!

Restores exact bit-for-bit original weights from CPU backups between every regime and scores every
regime against the restored honest 510 GB referee, emitting 16-token spans for zero-shot Axial2D v2.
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

from suite111_exp_cn_real_weight_quant_calibration_h200 import PROMPTS, _quant_group32_sym_, _top20, _wgap


def _quant_per_row_sym_(w: torch.Tensor, bits: int) -> None:
    """In-place coarse per-row (per-output-channel) symmetric integer quantization."""
    qmax = float((1 << (bits - 1)) - 1)
    orig_dtype = w.dtype
    wf = w.detach().float()
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round(wf / scale), -qmax, qmax) * scale
    w.data.copy_(q.to(orig_dtype))


class CPWorkerExt:
    def _cp_init(self) -> None:
        if hasattr(self, "_cp_groups"):
            return
        model = self.model_runner.model
        groups: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {
            "all_dense_linear": [],
            "lm_head_only": [],
            "embed_only": [],
            "moe_router_gate": [],
            "dense_plus_lmhead": [],
        }
        for name, mod in model.named_modules():
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.ndim != 2:
                continue
            if ".attn." in name and any(name.endswith(s) for s in (".fused_wqa_wkv", ".wq_b", ".wo_b")):
                groups["all_dense_linear"].append((name, w))
                groups["dense_plus_lmhead"].append((name, w))
            elif ".shared_experts." in name and any(name.endswith(s) for s in (".gate_up_proj", ".down_proj")):
                groups["all_dense_linear"].append((name, w))
                groups["dense_plus_lmhead"].append((name, w))
            elif ".engram.wkv" in name:
                groups["all_dense_linear"].append((name, w))
                groups["dense_plus_lmhead"].append((name, w))
            elif name.endswith("lm_head"):
                groups["lm_head_only"].append((name, w))
                groups["dense_plus_lmhead"].append((name, w))
            elif name.endswith("embed_tokens"):
                groups["embed_only"].append((name, w))
            elif name.endswith(".ffn.gate"):
                groups["moe_router_gate"].append((name, w))
        self._cp_groups = groups
        self._cp_backups: Dict[str, torch.Tensor] = {}

    def cp_inventory(self) -> Dict[str, int]:
        self._cp_init()
        return {k: len(v) for k, v in self._cp_groups.items()}

    def cp_restore(self) -> str:
        self._cp_init()
        n = 0
        for name, orig_cpu in self._cp_backups.items():
            restored = False
            for plist in self._cp_groups.values():
                for pname, p in plist:
                    if pname == name:
                        p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                        n += 1
                        restored = True
                        break
                if restored:
                    break
        self._cp_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def cp_quantize(self, group: str, bits: int, scheme: str) -> str:
        self._cp_init()
        if self._cp_backups:
            self.cp_restore()
        seen = set()
        n = 0
        for pname, p in self._cp_groups[group]:
            if pname in seen:
                continue
            seen.add(pname)
            self._cp_backups[pname] = p.detach().to("cpu", copy=True)
            if scheme == "per_row":
                _quant_per_row_sym_(p, int(bits))
            else:
                _quant_group32_sym_(p, int(bits))
            n += 1
        torch.cuda.synchronize()
        return f"quant:{group}:{scheme}:int{bits}:n={n}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_cp_coarse_quant_and_router_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cp_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_strs = [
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
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite111_exp_cp_coarse_quant_and_router_h200.CPWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    inv = llm.collective_rpc("cp_inventory")[0]
    print(f"[Exp CP] Loaded 510 GB model in {load_s}s | inventory: {inv}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes: List[Tuple[str, str, int, str]] = [
        ("honest_clean_ref", "none", 0, "none"),
        ("all_dense_int4_per_row", "all_dense_linear", 4, "per_row"),
        ("all_dense_int3_per_row", "all_dense_linear", 3, "per_row"),
        ("lm_head_int4_per_row", "lm_head_only", 4, "per_row"),
        ("lm_head_int3_per_row", "lm_head_only", 3, "per_row"),
        ("lm_head_int2_g32", "lm_head_only", 2, "g32"),
        ("dense_plus_lmhead_int4_per_row", "dense_plus_lmhead", 4, "per_row"),
        ("dense_plus_lmhead_int3_per_row", "dense_plus_lmhead", 3, "per_row"),
        ("embed_int4_g32", "embed_only", 4, "g32"),
        ("embed_int3_g32", "embed_only", 3, "g32"),
        ("moe_router_gate_int4_g32", "moe_router_gate", 4, "g32"),
        ("moe_router_gate_int3_g32", "moe_router_gate", 3, "g32"),
        ("moe_router_gate_int3_per_row", "moe_router_gate", 3, "per_row"),
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    status_map: Dict[str, str] = {}

    for label, grp, bits, scheme in regimes:
        if grp == "none":
            st = llm.collective_rpc("cp_restore")[0]
        else:
            st = llm.collective_rpc("cp_quantize", args=(grp, bits, scheme))[0]
        status_map[label] = st
        outs = llm.generate(prompt_strs, sp_gen, use_tqdm=False)
        recs = []
        for o in outs:
            recs.append({
                "prompt_token_ids": list(o.prompt_token_ids),
                "token_ids": list(o.outputs[0].token_ids),
                "prov_lps": [_top20(sd) for sd in o.outputs[0].logprobs],
            })
        gens[label] = recs
        print(f"  [GEN] {label:32s} ({st}) | tok={sum(len(r['token_ids']) for r in recs)}", flush=True)

    rst = llm.collective_rpc("cp_restore")[0]
    print(f"[Exp CP] Restored clean referee weights: {rst}", flush=True)

    regimes_out: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}

    for label, recs in gens.items():
        score_in = [{"prompt_token_ids": r["prompt_token_ids"] + r["token_ids"]} for r in recs]
        outs = llm.generate(score_in, sp_score, use_tqdm=False)
        regs, wgaps, ag1s, per_p_max = [], [], [], []
        spans = []
        n_miss = 0
        for r, o in zip(recs, outs):
            plps = o.prompt_logprobs
            start = len(r["prompt_token_ids"])
            steps = []
            p_regs = []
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
                prov_top = r["prov_lps"][idx] if idx < len(r["prov_lps"]) else ref_top
                wg = _wgap(prov_top, ref_top)
                regs.append(reg)
                wgaps.append(wg)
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
            "status": status_map[label],
            "n_tokens": len(regs),
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
            "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else 0.0,
            "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
            "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
            "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else 0.0,
        }
        spans_by_regime[label] = spans
        st = regimes_out[label]
        print(
            f"  [SCORE] {label:32s} | tok={st['n_tokens']:4d} (miss={st['n_missing']}) "
            f"| reg={st['mean_regret']:.5f} wgap={st['mean_wgap']:.5f} "
            f"ag1={st['mean_ag1']*100:5.2f}% medmax={st['median_max_spike']:5.2f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite111_exp_cp_coarse_quant_and_router",
        "gpu": "4x H200 NVL",
        "n_prompts": len(PROMPTS),
        "weight_inventory_rank0": inv,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CP] Wrote {args.out} + {args.spans_out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
