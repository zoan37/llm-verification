#!/usr/bin/env python3
"""Suite 116 Exp DC: DeepSeek V4.1 4-Stream mHC Dynamic Routing Precision Cliff & 40-Layer Depth Map (2x NVIDIA B200).

Exp DA revealed that the 80 tiny FP32 dynamic mHC routing matrices (`hc_attn_fn`, `hc_ffn_fn`,
shape 24 x 20480, RMS ~0.0088) are the single most quantization-sensitive tensors in all 510 GB
(83.4x regret explosion under INT3) and that L0..19 carries ~98% of the dynamic mHC signal!

Exp DC maps BOTH:
  Part A — Precision Cliff (all 80 `hc_attn_fn` + `hc_ffn_fn` matrices):
    - `clean_fp32`: Native FP32
    - `mhc_fn_bf16_cast`: Cast FP32 -> BF16 -> FP32 (tests careless BF16 downcasting in custom engines!)
    - `mhc_fn_fp8_e4m3`: Cast FP32 -> FP8 E4M3 -> FP32 (tests aggressive FP8 engine conversion!)
    - `mhc_fn_int6_row`: Per-row symmetric INT6
    - `mhc_fn_int4_row`: Per-row symmetric INT4
  Part B — 40-Layer Depth Quintiles & Attention vs FFN Split (zeroing dynamic `hc_*_fn`):
    - `mhc_zero_L00_07`, `mhc_zero_L08_15`, `mhc_zero_L16_23`, `mhc_zero_L24_31`, `mhc_zero_L32_39`
    - `mhc_zero_attn_fn_only` (40 `hc_attn_fn`) vs `mhc_zero_ffn_fn_only` (40 `hc_ffn_fn`)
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

from suite114_exp_cx_mxfp4_moe_surgery_b200 import PROMPTS, _quant_per_row_sym_, _top20, _wgap_full


class DCWorkerExt:
    def _dc_init(self) -> None:
        if hasattr(self, "_dc_inited"):
            return
        model = self.model_runner.model
        self._dc_inited = True
        self._dc_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._dc_fn: List[Tuple[int, str, str, torch.nn.Parameter]] = []  # (layer, kind, pname, param)
        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if 0 <= li < 40:
                if pname.endswith("hc_attn_fn"):
                    self._dc_fn.append((li, "attn", pname, p))
                elif pname.endswith("hc_ffn_fn"):
                    self._dc_fn.append((li, "ffn", pname, p))

    def dc_info(self) -> Dict[str, Any]:
        self._dc_init()
        return {"n_hc_fn": len(self._dc_fn), "dtypes": sorted({str(p.dtype) for _, _, _, p in self._dc_fn})}

    def dc_restore(self) -> str:
        self._dc_init()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._dc_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._dc_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def _bk(self, pname: str, p: torch.nn.Parameter) -> None:
        if pname not in self._dc_backups:
            self._dc_backups[pname] = (p, p.detach().to("cpu", copy=True))

    def dc_set(self, mode: str) -> Dict[str, Any]:
        self._dc_init()
        self.dc_restore()
        n_mod = 0
        with torch.no_grad():
            if mode == "clean_fp32":
                pass
            elif mode == "mhc_fn_bf16_cast":
                for _, _, pname, p in self._dc_fn:
                    self._bk(pname, p)
                    p.data.copy_(p.data.to(torch.bfloat16).to(p.dtype))
                    n_mod += 1
            elif mode == "mhc_fn_fp8_e4m3":
                for _, _, pname, p in self._dc_fn:
                    self._bk(pname, p)
                    w = p.data.float()
                    scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
                    wq = (w / scale).to(torch.float8_e4m3fn).float() * scale
                    p.data.copy_(wq.to(p.dtype))
                    n_mod += 1
            elif mode == "mhc_fn_int6_row":
                for _, _, pname, p in self._dc_fn:
                    self._bk(pname, p)
                    _quant_per_row_sym_(p, 6)
                    n_mod += 1
            elif mode == "mhc_fn_int4_row":
                for _, _, pname, p in self._dc_fn:
                    self._bk(pname, p)
                    _quant_per_row_sym_(p, 4)
                    n_mod += 1
            elif mode.startswith("mhc_zero_L"):
                lo, hi = [int(x) for x in mode.replace("mhc_zero_L", "").split("_")]
                for li, _, pname, p in self._dc_fn:
                    if lo <= li <= hi:
                        self._bk(pname, p)
                        p.data.zero_()
                        n_mod += 1
            elif mode == "mhc_zero_attn_fn_only":
                for _, kind, pname, p in self._dc_fn:
                    if kind == "attn":
                        self._bk(pname, p)
                        p.data.zero_()
                        n_mod += 1
            elif mode == "mhc_zero_ffn_fn_only":
                for _, kind, pname, p in self._dc_fn:
                    if kind == "ffn":
                        self._bk(pname, p)
                        p.data.zero_()
                        n_mod += 1
            else:
                raise ValueError(f"Unknown mode: {mode}")
        torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_dc_mhc_depth_and_precision_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_dc_spans_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    formatted = [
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
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite116_exp_dc_mhc_depth_and_precision_b200.DCWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("dc_info")[0]
    print(f"[Exp DC] Loaded in {load_s}s | info={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        "clean_fp32",
        "mhc_fn_bf16_cast",
        "mhc_fn_fp8_e4m3",
        "mhc_fn_int6_row",
        "mhc_fn_int4_row",
        "mhc_zero_L00_07",
        "mhc_zero_L08_15",
        "mhc_zero_L16_23",
        "mhc_zero_L24_31",
        "mhc_zero_L32_39",
        "mhc_zero_attn_fn_only",
        "mhc_zero_ffn_fn_only",
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    nmods: Dict[str, int] = {}
    for reg in regimes:
        st = llm.collective_rpc("dc_set", args=(reg,))[0]
        outs = llm.generate(formatted, sp_gen, use_tqdm=False)
        rows = []
        for idx, o in enumerate(outs):
            seq = o.outputs[0]
            rows.append({
                "prompt_idx": idx,
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        gens[reg] = rows
        nmods[reg] = st["n_mod"]
        print(f"[Exp DC] Gen {reg:24s} n_mod={st['n_mod']:2d} tok={sum(len(r['gen_ids']) for r in rows)}", flush=True)

    llm.collective_rpc("dc_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for reg in regimes:
        rows = gens[reg]
        sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
        sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)

        regs_all: List[float] = []
        wgaps_all: List[float] = []
        ag1_hits = 0
        n_tok = 0
        n_miss = 0
        max_spikes: List[float] = []
        spans: List[Dict[str, Any]] = []

        for r, so in zip(rows, sc_outs):
            plen = len(r["prompt_ids"])
            gids = r["gen_ids"]
            plps = r["prov_lps"]
            ref_plps = so.prompt_logprobs or []
            p_regs: List[float] = []
            span_buf: List[Tuple[int, Dict[int, float], Dict[int, float]]] = []
            for j, tid in enumerate(gids):
                pos = plen + j
                if pos >= len(ref_plps) or ref_plps[pos] is None:
                    n_miss += 1
                    continue
                rmap = _top20(ref_plps[pos])
                pmap = plps[j] if j < len(plps) else {}
                if not rmap:
                    n_miss += 1
                    continue
                r_top1_tid, r_top1_lp = max(rmap.items(), key=lambda kv: kv[1])
                r_tok_lp = rmap.get(tid, min(rmap.values()) - 1.0)
                if tid not in rmap:
                    n_miss += 1
                regret = max(0.0, r_top1_lp - r_tok_lp)
                wgap = _wgap_full(rmap, pmap)
                regs_all.append(regret)
                p_regs.append(regret)
                wgaps_all.append(wgap)
                if tid == r_top1_tid:
                    ag1_hits += 1
                n_tok += 1
                span_buf.append((tid, pmap, rmap))
                if len(span_buf) == 16:
                    spans.append({
                        "prompt_idx": r["prompt_idx"],
                        "token_ids": [x[0] for x in span_buf],
                        "prov_top20": [{str(k): v for k, v in x[1].items()} for x in span_buf],
                        "ref_top20": [{str(k): v for k, v in x[2].items()} for x in span_buf],
                    })
                    span_buf = []
            if p_regs:
                max_spikes.append(max(p_regs))

        summary[reg] = {
            "n_mod": nmods[reg],
            "n_tokens": n_tok,
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
            "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
            "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
            "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
            "max_spike": round(float(max(max_spikes)) if max_spikes else 0.0, 3),
        }
        spans_by_regime[reg] = spans
        print(
            f"[Exp DC] {reg:24s} reg={summary[reg]['mean_regret']:.5f} "
            f"wgap={summary[reg]['mean_wgap_full']:.5f} ag1={summary[reg]['mean_ag1']:.4f} medmax={summary[reg]['median_max_spike']:.3f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite116_exp_dc_mhc_depth_and_precision",
        "gpu": "2x B200",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DC] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
