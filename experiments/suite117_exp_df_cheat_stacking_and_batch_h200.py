#!/usr/bin/env python3
"""Suite 117 Exp DF: Sub-Threshold Multi-Cheat Stacking & Honest High-Concurrency Batch Stress (4x H200 NVL).

Part A — Adversarial Multi-Defect Stacking:
  Each individual micro-defect below scored 0.0% caught alone on Axial2D v2 in Exps DB & CY:
    - `shared_experts_int3_row` (reg=0.01652, 0%)
    - `mla_fused_wqa_wkv_int3_row` (reg=0.01256, 0%)
    - `mla_wo_b_int3_row` (reg=0.00999, 0%)
    - `router_int4_row` (per-row INT4 on 40 routers)
    - `lmhead_int4_row` (per-row INT4 on lm_head)
  Tests cumulative stacks (`stack_2` through `stack_5_all_subtle`) to measure super-additive vs
  additive detection amplification when an attacker stacks multiple "invisible" micro-shortcuts!

Part B — Honest Continuous-Batching Concurrency Stress (`B=1` vs `B=4` vs `B=16` vs `B=48` honest 1214):
  Verifies that honest high-concurrency serving up to B=48 keeps near-zero regret & 0.0% Axial2D v2
  false alarms (refuting the excuse that high live batching explains >0.035 regret outliers!).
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

from suite111_exp_cn_real_weight_quant_calibration_h200 import PROMPTS
from suite111_exp_cp_coarse_quant_and_router_h200 import _quant_per_row_sym_
from suite115_exp_db_mla_sink_and_wave4_forensics_h200 import _top20, _wgap_full


class DFWorkerExt:
    def _df_init(self) -> None:
        if hasattr(self, "_df_inited"):
            return
        model = self.model_runner.model
        self._df_inited = True
        self._df_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._df_groups: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {
            "shared": [],
            "mla_wqa_wkv": [],
            "mla_wo_b": [],
            "router": [],
            "lm_head": [],
        }
        for pname, p in model.named_parameters():
            if not (isinstance(p, torch.Tensor) and p.dtype == torch.bfloat16 and p.ndim == 2):
                continue
            if ".shared_experts." in pname and any(s in pname for s in ("gate_up_proj", "down_proj")):
                self._df_groups["shared"].append((pname, p))
            elif ".attn.fused_wqa_wkv." in pname or pname.endswith(".attn.fused_wqa_wkv.weight"):
                self._df_groups["mla_wqa_wkv"].append((pname, p))
            elif ".attn.wo_b." in pname or pname.endswith(".attn.wo_b.weight"):
                self._df_groups["mla_wo_b"].append((pname, p))
            elif pname.endswith(".ffn.gate.weight"):
                self._df_groups["router"].append((pname, p))
            elif pname.endswith("lm_head.weight"):
                self._df_groups["lm_head"].append((pname, p))

    def df_info(self) -> Dict[str, int]:
        self._df_init()
        return {k: len(v) for k, v in self._df_groups.items()}

    def df_restore(self) -> str:
        self._df_init()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._df_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._df_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def _quant_grp(self, gname: str, bits: int) -> int:
        n = 0
        for pname, p in self._df_groups[gname]:
            if pname not in self._df_backups:
                self._df_backups[pname] = (p, p.detach().to("cpu", copy=True))
            _quant_per_row_sym_(p, bits)
            n += 1
        return n

    def df_set(self, mode: str) -> Dict[str, Any]:
        self._df_init()
        self.df_restore()
        n_mod = 0
        if mode == "clean":
            pass
        elif mode == "solo_router_int4_row":
            n_mod += self._quant_grp("router", 4)
        elif mode == "solo_lmhead_int4_row":
            n_mod += self._quant_grp("lm_head", 4)
        elif mode == "stack_2_shared_wqa_int3":
            n_mod += self._quant_grp("shared", 3)
            n_mod += self._quant_grp("mla_wqa_wkv", 3)
        elif mode == "stack_3_plus_wob_int3":
            n_mod += self._quant_grp("shared", 3)
            n_mod += self._quant_grp("mla_wqa_wkv", 3)
            n_mod += self._quant_grp("mla_wo_b", 3)
        elif mode == "stack_4_plus_router_int4":
            n_mod += self._quant_grp("shared", 3)
            n_mod += self._quant_grp("mla_wqa_wkv", 3)
            n_mod += self._quant_grp("mla_wo_b", 3)
            n_mod += self._quant_grp("router", 4)
        elif mode == "stack_5_plus_lmhead_int4":
            n_mod += self._quant_grp("shared", 3)
            n_mod += self._quant_grp("mla_wqa_wkv", 3)
            n_mod += self._quant_grp("mla_wo_b", 3)
            n_mod += self._quant_grp("router", 4)
            n_mod += self._quant_grp("lm_head", 4)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_df_cheat_stacking_and_batch_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_df_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    formatted = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in PROMPTS
    ]
    # 32 extra realistic padding prompts for B=48 honest concurrency stress
    extra_pad = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"In 3 concise sentences, explain practical engineering trade-offs of system design pattern #{k+1} in high-throughput distributed storage."}],
            tokenize=False,
            add_generation_prompt=True,
            thinking=False,
        )
        for k in range(32)
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite117_exp_df_cheat_stacking_and_batch_h200.DFWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("df_info")[0]
    print(f"[Exp DF] Loaded in {load_s}s | info={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}

    # Part B first (clean weights): Honest batch-size stress B=1 (serial), B=4, B=16, B=48
    llm.collective_rpc("df_set", args=("clean",))
    for btag, bsz in (("honest_batch_B01", 1), ("honest_batch_B04", 4), ("honest_batch_B16", 16), ("honest_batch_B48", 48)):
        rows = []
        if bsz == 48:
            # Mix the 16 target prompts with 32 extra concurrent prompts in a single B=48 batch!
            all_outs = llm.generate(formatted + extra_pad, sp_gen, use_tqdm=False)
            outs = all_outs[: len(formatted)]
        else:
            outs = []
            for s in range(0, len(formatted), bsz):
                outs.extend(llm.generate(formatted[s : s + bsz], sp_gen, use_tqdm=False))
        for idx, o in enumerate(outs):
            seq = o.outputs[0]
            rows.append({
                "prompt_idx": idx,
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        gens[btag] = rows
        meta[btag] = {"n_mod": 0, "batch_size": bsz}
        print(f"[Exp DF] Gen {btag:26s} bsz={bsz:2d} tok={sum(len(r['gen_ids']) for r in rows)}", flush=True)

    # Part A: Sub-threshold multi-cheat stacking
    stack_modes = [
        "solo_router_int4_row",
        "solo_lmhead_int4_row",
        "stack_2_shared_wqa_int3",
        "stack_3_plus_wob_int3",
        "stack_4_plus_router_int4",
        "stack_5_plus_lmhead_int4",
    ]
    for mode in stack_modes:
        st = llm.collective_rpc("df_set", args=(mode,))[0]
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
        gens[mode] = rows
        meta[mode] = {"n_mod": st["n_mod"], "batch_size": 16}
        print(f"[Exp DF] Gen {mode:26s} n_mod={st['n_mod']:3d} tok={sum(len(r['gen_ids']) for r in rows)}", flush=True)

    llm.collective_rpc("df_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for reg, rows in gens.items():
        sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
        sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)

        regs_all, wgaps_all, max_spikes = [], [], []
        ag1_hits, n_tok, n_miss = 0, 0, 0
        spans = []
        for r, so in zip(rows, sc_outs):
            plen = len(r["prompt_ids"])
            gids = r["gen_ids"]
            plps = r["prov_lps"]
            ref_plps = so.prompt_logprobs or []
            p_regs = []
            span_buf = []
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
            **meta[reg],
            "n_tokens": n_tok,
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
            "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
            "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
            "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
        }
        spans_by_regime[reg] = spans
        print(
            f"[Exp DF] {reg:26s} reg={summary[reg]['mean_regret']:.5f} "
            f"wgap={summary[reg]['mean_wgap_full']:.5f} ag1={summary[reg]['mean_ag1']:.4f} medmax={summary[reg]['median_max_spike']:.3f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite117_exp_df_cheat_stacking_and_batch",
        "gpu": "4x H200 NVL",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DF] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
