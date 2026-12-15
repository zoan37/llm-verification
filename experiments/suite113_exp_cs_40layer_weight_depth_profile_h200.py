#!/usr/bin/env python3
"""Suite 113 Exp CS: 40-Layer Depth Profile of Real Weight Quantization (Dense + MoE Router) on 510 GB DeepSeek-V4.1 (4x H200 NVL).

Maps exactly WHICH transformer layers of the 40-layer 510 GB model are most fragile to real in-VRAM
per-row INT3 weight quantization (both dense linear layers AND MoE router gates), restoring exact
bit-for-bit original BF16 weights from CPU backups between every block:
  - 5 contiguous 8-layer depth quintiles (dense + router per-row INT3):
      L00–L07, L08–L15, L16–L23, L24–L31, L32–L39
  - Boundary-protected vs boundary-attacked recipes (classic GGUF/AWQ hypothesis!):
      `middle_32_L04_L35_int3_row` (protects first 4 + last 4 layers in BF16!)
      `edges_8_L00_03_L36_39_int3_row` (quantizes ONLY first 4 + last 4 layers!)
  - Isolated first layer (`L00_only`) & final layer (`L39_only`)
  - Isolated 40-layer MoE router quintiles (`router_L00_L07` vs `router_L16_L23` vs `router_L32_L39`)

Scores every arm against the restored clean 4x H200 510 GB referee and exports 16-token spans for
zero-shot Axial2D v2 evaluation.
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


class CSWorkerExt:
    def _cs_init(self) -> None:
        if hasattr(self, "_cs_by_layer"):
            return
        model = self.model_runner.model
        by_layer_dense: Dict[int, List[Tuple[str, torch.nn.Parameter]]] = {i: [] for i in range(40)}
        by_layer_router: Dict[int, List[Tuple[str, torch.nn.Parameter]]] = {i: [] for i in range(40)}
        for name, mod in model.named_modules():
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.ndim != 2:
                continue
            parts = name.split(".")
            li = next((int(p) for p in parts if p.isdigit()), None)
            if li is None or not (0 <= li < 40):
                continue
            if ".attn." in name and any(name.endswith(s) for s in (".fused_wqa_wkv", ".wq_b", ".wo_b")):
                by_layer_dense[li].append((name, w))
            elif ".shared_experts." in name and any(name.endswith(s) for s in (".gate_up_proj", ".down_proj")):
                by_layer_dense[li].append((name, w))
            elif ".engram.wkv" in name:
                by_layer_dense[li].append((name, w))
            elif name.endswith(".ffn.gate"):
                by_layer_router[li].append((name, w))
        self._cs_by_layer = {"dense": by_layer_dense, "router": by_layer_router}
        self._cs_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}

    def cs_restore(self) -> str:
        self._cs_init()
        n = 0
        for pname, (p, orig_cpu) in self._cs_backups.items():
            p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
            n += 1
        self._cs_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def cs_quant_layers(self, layer_ids: List[int], kinds: List[str], bits: int = 3) -> str:
        self._cs_init()
        if self._cs_backups:
            self.cs_restore()
        n = 0
        for li in layer_ids:
            for kind in kinds:
                for pname, p in self._cs_by_layer[kind].get(int(li), []):
                    if pname in self._cs_backups:
                        continue
                    self._cs_backups[pname] = (p, p.detach().to("cpu", copy=True))
                    _quant_per_row_sym_(p, int(bits))
                    n += 1
        torch.cuda.synchronize()
        return f"quant:L={len(layer_ids)}:kinds={','.join(kinds)}:int{bits}:n={n}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_cs_40layer_weight_depth_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cs_spans_h200.json")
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
        worker_extension_cls="suite113_exp_cs_40layer_weight_depth_profile_h200.CSWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CS] Loaded 510 GB model in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes: List[Tuple[str, List[int], List[str]]] = [
        ("honest_clean_ref", [], []),
        ("both_L00_L07_int3_row", list(range(0, 8)), ["dense", "router"]),
        ("both_L08_L15_int3_row", list(range(8, 16)), ["dense", "router"]),
        ("both_L16_L23_int3_row", list(range(16, 24)), ["dense", "router"]),
        ("both_L24_L31_int3_row", list(range(24, 32)), ["dense", "router"]),
        ("both_L32_L39_int3_row", list(range(32, 40)), ["dense", "router"]),
        ("both_edges_8_L00_03_L36_39", [0, 1, 2, 3, 36, 37, 38, 39], ["dense", "router"]),
        ("both_middle_32_L04_L35", list(range(4, 36)), ["dense", "router"]),
        ("both_L00_only", [0], ["dense", "router"]),
        ("both_L39_only", [39], ["dense", "router"]),
        ("router_only_L00_L07", list(range(0, 8)), ["router"]),
        ("router_only_L16_L23", list(range(16, 24)), ["router"]),
        ("router_only_L32_L39", list(range(32, 40)), ["router"]),
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    status_map: Dict[str, str] = {}
    for label, lids, kinds in regimes:
        if not lids:
            st = llm.collective_rpc("cs_restore")[0]
        else:
            st = llm.collective_rpc("cs_quant_layers", args=(lids, kinds, 3))[0]
        status_map[label] = st
        outs = llm.generate(prompt_strs, sp_gen, use_tqdm=False)
        gens[label] = [
            {
                "prompt_token_ids": list(o.prompt_token_ids),
                "token_ids": list(o.outputs[0].token_ids),
                "prov_lps": [_top20(sd) for sd in o.outputs[0].logprobs],
            }
            for o in outs
        ]
        print(f"  [GEN] {label:30s} ({st}) | tok={sum(len(r['token_ids']) for r in gens[label])}", flush=True)

    rst = llm.collective_rpc("cs_restore")[0]
    print(f"[Exp CS] Restored clean referee: {rst}", flush=True)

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
            f"  [SCORE] {label:30s} | reg={st['mean_regret']:.5f} wgap={st['mean_wgap']:.5f} "
            f"ag1={st['mean_ag1']*100:5.2f}% medmax={st['median_max_spike']:5.2f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite113_exp_cs_40layer_weight_depth_profile",
        "gpu": "4x H200 NVL",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CS] Wrote {args.out} + {args.spans_out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
