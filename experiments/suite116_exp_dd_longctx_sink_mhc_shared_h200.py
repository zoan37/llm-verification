#!/usr/bin/env python3
"""Suite 116 Exp DD: 14.0k Long-Context Architectural Fragility — Attention Sinks, Shared Experts, MoE Routers & mHC at 14k (4x H200 NVL).

Exp DB showed `attn_sink_zero` barely moved short (<4k) prompts (0.00767 vs 0.00685 clean).
Does zeroing DeepSeek V4.1's 40 learned per-head `attn.attn_sink` vectors break 14.0k long-context
retrieval? And how do `shared_experts`, MoE routers, and `mHC` dynamic routing behave on 14k-token
multi-needle dossiers (48 buried facts + 12 checksums) vs short prompts?
  1. `clean_14k`: Native unmodified 510 GB 1214 on 14.0k multi-needle prompts
  2. `attn_sink_zero_14k`: Zero all 40 learned `attn.attn_sink` (64,) vectors
  3. `attn_sink_neg10_14k`: Set all 40 `attn.attn_sink` to -10.0 (disabling sink mass completely!)
  4. `shared_experts_int3_14k`: Per-row INT3 on all 80 always-on `shared_experts` matrices
  5. `router_int3_14k`: Per-row INT3 on all 40 MoE router gates
  6. `mhc_dynamic_zero_deep_14k`: Zero dynamic `hc_*_fn` on deep half L20..39
  7. `mhc_dynamic_zero_early_14k`: Zero dynamic `hc_*_fn` on early half L0..19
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

from suite114_exp_cy_dsa_indexer_longctx_h200 import _build_long_prompts, _quant_per_row_sym_, _top20, _wgap_full


class DDWorkerExt:
    def _dd_init(self) -> None:
        if hasattr(self, "_dd_inited"):
            return
        model = self.model_runner.model
        self._dd_inited = True
        self._dd_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._dd_sinks: List[Tuple[str, torch.nn.Parameter]] = []
        self._dd_shared: List[Tuple[str, torch.nn.Parameter]] = []
        self._dd_router: List[Tuple[str, torch.nn.Parameter]] = []
        self._dd_hc_fn: List[Tuple[int, str, torch.nn.Parameter]] = []

        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if pname.endswith(".attn.attn_sink"):
                self._dd_sinks.append((pname, p))
            elif p.dtype == torch.bfloat16 and p.ndim == 2:
                if ".shared_experts." in pname and any(s in pname for s in ("gate_up_proj", "down_proj")):
                    self._dd_shared.append((pname, p))
                elif pname.endswith(".ffn.gate.weight"):
                    self._dd_router.append((pname, p))
            elif 0 <= li < 40 and (pname.endswith("hc_attn_fn") or pname.endswith("hc_ffn_fn")):
                self._dd_hc_fn.append((li, pname, p))

    def dd_info(self) -> Dict[str, int]:
        self._dd_init()
        return {
            "sinks": len(self._dd_sinks),
            "shared": len(self._dd_shared),
            "router": len(self._dd_router),
            "hc_fn": len(self._dd_hc_fn),
        }

    def dd_restore(self) -> str:
        self._dd_init()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._dd_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._dd_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def _bk(self, pname: str, p: torch.nn.Parameter) -> None:
        if pname not in self._dd_backups:
            self._dd_backups[pname] = (p, p.detach().to("cpu", copy=True))

    def dd_set(self, mode: str) -> Dict[str, Any]:
        self._dd_init()
        self.dd_restore()
        n_mod = 0
        with torch.no_grad():
            if mode == "clean_14k":
                pass
            elif mode == "attn_sink_zero_14k":
                for pname, p in self._dd_sinks:
                    self._bk(pname, p)
                    p.data.zero_()
                    n_mod += 1
            elif mode == "attn_sink_neg10_14k":
                for pname, p in self._dd_sinks:
                    self._bk(pname, p)
                    p.data.fill_(-10.0)
                    n_mod += 1
            elif mode == "shared_experts_int3_14k":
                for pname, p in self._dd_shared:
                    self._bk(pname, p)
                    _quant_per_row_sym_(p, 3)
                    n_mod += 1
            elif mode == "router_int3_14k":
                for pname, p in self._dd_router:
                    self._bk(pname, p)
                    _quant_per_row_sym_(p, 3)
                    n_mod += 1
            elif mode == "mhc_dynamic_zero_deep_14k":
                for li, pname, p in self._dd_hc_fn:
                    if li >= 20:
                        self._bk(pname, p)
                        p.data.zero_()
                        n_mod += 1
            elif mode == "mhc_dynamic_zero_early_14k":
                for li, pname, p in self._dd_hc_fn:
                    if li < 20:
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
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_dd_longctx_sink_mhc_shared_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_dd_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    items = _build_long_prompts(12)
    formatted = [
        tok.apply_chat_template([{"role": "user", "content": it["text"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        for it in items
    ]
    prompt_lens = [len(tok.encode(fp)) for fp in formatted]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=16384,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite116_exp_dd_longctx_sink_mhc_shared_h200.DDWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("dd_info")[0]
    print(f"[Exp DD] Loaded in {load_s}s | info={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        "clean_14k",
        "attn_sink_zero_14k",
        "attn_sink_neg10_14k",
        "shared_experts_int3_14k",
        "router_int3_14k",
        "mhc_dynamic_zero_deep_14k",
        "mhc_dynamic_zero_early_14k",
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta_by_reg: Dict[str, Dict[str, Any]] = {}
    for reg in regimes:
        st = llm.collective_rpc("dd_set", args=(reg,))[0]
        outs = llm.generate(formatted, sp_gen, use_tqdm=False)
        rows = []
        needle_hits = 0
        needle_total = 0
        sum_hits = 0
        for it, o in zip(items, outs):
            seq = o.outputs[0]
            txt = seq.text
            for nd in it["needles"]:
                needle_total += 1
                if nd["code"] in txt:
                    needle_hits += 1
            if str(it["expected_sum"]) in txt:
                sum_hits += 1
            rows.append({
                "prompt_idx": it["prompt_idx"],
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        gens[reg] = rows
        meta_by_reg[reg] = {
            "n_mod": st["n_mod"],
            "needle_hits": needle_hits,
            "needle_total": needle_total,
            "needle_recall": round(needle_hits / max(1, needle_total), 4),
            "sum_hits_of_12": sum_hits,
        }
        print(f"[Exp DD] Gen {reg:26s} n_mod={st['n_mod']:2d} needles={needle_hits:2d}/{needle_total} sums={sum_hits:2d}/12", flush=True)

    llm.collective_rpc("dd_restore")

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
            **meta_by_reg[reg],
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
            f"[Exp DD] {reg:26s} reg={summary[reg]['mean_regret']:.5f} "
            f"wgap={summary[reg]['mean_wgap_full']:.5f} ag1={summary[reg]['mean_ag1']:.4f} "
            f"needles={summary[reg]['needle_hits']:2d}/{summary[reg]['needle_total']}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite116_exp_dd_longctx_sink_mhc_shared",
        "gpu": "4x H200 NVL",
        "n_prompts": len(items),
        "mean_prompt_tokens": round(float(np.mean(prompt_lens)), 1),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DD] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
