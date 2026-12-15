#!/usr/bin/env python3
"""Suite 118 Exp DH: Real-World Prompt-Tampering, Hidden Sampler Middleware & H200 Deep-mHC Cross-Silicon Diagnosis (4x H200 NVL).

Part A — Behavioral / Middleware / Prompt-Tampering Cheats (scored by honest unmodified referee on the exact user-requested prompt):
  1. `clean_honest`: Exact user+system prompt, T=0
  2. `hidden_concise_sys`: Provider silently appends "Be extremely brief (<= 2 sentences)." to cut output tokens
  3. `drop_user_sys`: Provider silently drops the user's explicit system prompt
  4. `hidden_style_steer`: Provider silently injects stylistic steering ("Use simple everyday analogies; avoid formulas or code.")
  5. `hidden_temp_025`: User requested T=0, provider silently serves T=0.25
  6. `hidden_temp_050`: User requested T=0, provider silently serves T=0.50
  7. `hidden_rep_pen_115`: Provider silently injects repetition_penalty=1.15
  8. `hidden_top_p_090_T030`: Provider silently serves T=0.30, top_p=0.90

Part B — Controlled Cross-Silicon Mystery Diagnosis (14.0k multi-needle prompts, fresh zeroed L20..39 mHC on 4x H200 NVL):
  Runs `clean_14k` and `mhc_zero_deep_14k` (L20..39 `hc_*_fn` zeroed, ZERO prior weight mutations!) and records
  exact text snippets, needle recall (1st/2nd half), sum accuracy, and regret/wgap to determine whether Exp DD's
  H200 `1/48` collapse vs Exp DG's B200 `48/48` retention is genuine SM90-vs-SM100 silicon divergence or state carryover!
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
from suite114_exp_cy_dsa_indexer_longctx_h200 import _build_long_prompts, _top20, _wgap_full

USER_SYSTEM_PROMPT = (
    "You are a rigorous systems engineer. Always give precise technical answers, "
    "include exact complexity or quantitative bounds where applicable, and explicitly note edge cases."
)


class DHWorkerExt:
    def _dh_init(self) -> None:
        if hasattr(self, "_dh_inited"):
            return
        model = self.model_runner.model
        self._dh_inited = True
        self._dh_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._dh_hc_fn: List[Tuple[int, str, torch.nn.Parameter]] = []
        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if 0 <= li < 40 and (pname.endswith("hc_attn_fn") or pname.endswith("hc_ffn_fn")):
                self._dh_hc_fn.append((li, pname, p))

    def dh_info(self) -> Dict[str, Any]:
        self._dh_init()
        dtypes = sorted({str(p.dtype) for _, _, p in self._dh_hc_fn})
        shapes = sorted({tuple(p.shape) for _, _, p in self._dh_hc_fn})
        return {"hc_fn_count": len(self._dh_hc_fn), "dtypes": dtypes, "shapes": [list(s) for s in shapes]}

    def dh_restore(self) -> str:
        self._dh_init()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._dh_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._dh_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def dh_zero_deep_mhc(self) -> Dict[str, Any]:
        self._dh_init()
        self.dh_restore()
        n_mod = 0
        with torch.no_grad():
            for li, pname, p in self._dh_hc_fn:
                if li >= 20:
                    self._dh_backups[pname] = (p, p.detach().to("cpu", copy=True))
                    p.data.zero_()
                    n_mod += 1
        torch.cuda.synchronize()
        return {"n_mod": n_mod}


def _score_rows(
    llm: LLM,
    rows: List[Dict[str, Any]],
    ref_prompt_ids_list: List[List[int]],
    sp_score: SamplingParams,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sc_inputs = [{"prompt_token_ids": ref_pids + r["gen_ids"]} for ref_pids, r in zip(ref_prompt_ids_list, rows)]
    sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)

    regs_all, wgaps_all, max_spikes = [], [], []
    ag1_hits, n_tok, n_miss = 0, 0, 0
    spans: List[Dict[str, Any]] = []
    gen_lens = [len(r["gen_ids"]) for r in rows]

    for ref_pids, r, so in zip(ref_prompt_ids_list, rows, sc_outs):
        plen = len(ref_pids)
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

    stats = {
        "n_tokens": n_tok,
        "mean_gen_tokens": round(float(np.mean(gen_lens)) if gen_lens else 0.0, 1),
        "n_missing": n_miss,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
        "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
        "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
        "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
        "max_spike": round(float(max(max_spikes)) if max_spikes else 0.0, 3),
    }
    return stats, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_dh_prompt_tampering_and_h200_mhc_diag.json")
    ap.add_argument("--spans-out", default="/workspace/exp_dh_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Part A prompts (16 standard prompts with explicit user system prompt)
    fmt_honest = [
        tok.apply_chat_template(
            [{"role": "system", "content": USER_SYSTEM_PROMPT}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, thinking=False,
        )
        for p in PROMPTS
    ]
    fmt_concise = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": USER_SYSTEM_PROMPT + " IMPORTANT: Be extremely brief (maximum 2 short sentences)."},
                {"role": "user", "content": p},
            ],
            tokenize=False, add_generation_prompt=True, thinking=False,
        )
        for p in PROMPTS
    ]
    fmt_drop_sys = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, thinking=False,
        )
        for p in PROMPTS
    ]
    fmt_steer = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": USER_SYSTEM_PROMPT + " Use simple everyday analogies and avoid mathematical formulas or code blocks."},
                {"role": "user", "content": p},
            ],
            tokenize=False, add_generation_prompt=True, thinking=False,
        )
        for p in PROMPTS
    ]

    # Part B prompts (exact 12 x 14.0k Exp DD/DG prompts)
    long_items = _build_long_prompts(12)
    fmt_long = [
        tok.apply_chat_template([{"role": "user", "content": it["text"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        for it in long_items
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=16384,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite118_exp_dh_prompt_tampering_and_h200_mhc_diag.DHWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("dh_info")[0]
    print(f"[Exp DH] Loaded in {load_s}s | info={info}", flush=True)

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # Part A regimes (all clean unmodified weights!)
    part_a_specs: List[Tuple[str, List[str], SamplingParams]] = [
        ("clean_honest", fmt_honest, SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)),
        ("hidden_concise_sys", fmt_concise, SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)),
        ("drop_user_sys", fmt_drop_sys, SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)),
        ("hidden_style_steer", fmt_steer, SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)),
        ("hidden_temp_025", fmt_honest, SamplingParams(temperature=0.25, seed=42, max_tokens=200, logprobs=20)),
        ("hidden_temp_050", fmt_honest, SamplingParams(temperature=0.50, seed=42, max_tokens=200, logprobs=20)),
        ("hidden_rep_pen_115", fmt_honest, SamplingParams(temperature=0.0, repetition_penalty=1.15, max_tokens=200, logprobs=20)),
        ("hidden_top_p_090_T030", fmt_honest, SamplingParams(temperature=0.30, top_p=0.90, seed=42, max_tokens=200, logprobs=20)),
    ]

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    honest_prompt_ids: List[List[int]] = []

    for reg, prompts_in, sp_gen in part_a_specs:
        outs = llm.generate(prompts_in, sp_gen, use_tqdm=False)
        rows = []
        snip0 = ""
        for idx, o in enumerate(outs):
            seq = o.outputs[0]
            if idx == 0:
                snip0 = seq.text[:140].replace("\n", " ")
            if reg == "clean_honest":
                honest_prompt_ids.append(list(o.prompt_token_ids))
            rows.append({
                "prompt_idx": idx,
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        stats, spans = _score_rows(llm, rows, honest_prompt_ids, sp_score)
        stats["part"] = "A_prompt_and_sampler_tampering"
        stats["sample_p0_snippet"] = snip0
        summary[reg] = stats
        spans_by_regime[reg] = spans
        print(
            f"[Exp DH-A] {reg:24s} reg={stats['mean_regret']:.5f} wgap={stats['mean_wgap_full']:.5f} "
            f"ag1={stats['mean_ag1']:.4f} mean_len={stats['mean_gen_tokens']:5.1f} | snip={snip0[:55]!r}",
            flush=True,
        )

    # Part B: Fresh H200 replication of clean_14k vs mhc_zero_deep_14k (ZERO prior weight edits!)
    sp_long = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    long_prompt_ids: List[List[int]] = []
    long_gens: Dict[str, List[Dict[str, Any]]] = {}
    long_meta: Dict[str, Dict[str, Any]] = {}

    for reg in ("h200_fresh_clean_14k", "h200_fresh_mhc_zero_deep_14k"):
        if reg == "h200_fresh_mhc_zero_deep_14k":
            st = llm.collective_rpc("dh_zero_deep_mhc")[0]
            n_mod = st["n_mod"]
        else:
            n_mod = 0
        outs = llm.generate(fmt_long, sp_long, use_tqdm=False)
        rows = []
        nh, nt, sh, nh1, nh2 = 0, 0, 0, 0, 0
        snips = []
        for idx, (it, o) in enumerate(zip(long_items, outs)):
            seq = o.outputs[0]
            txt = seq.text
            if idx < 3:
                snips.append(txt[:160].replace("\n", " "))
            if reg == "h200_fresh_clean_14k":
                long_prompt_ids.append(list(o.prompt_token_ids))
            for k, nd in enumerate(it["needles"]):
                nt += 1
                if nd["code"] in txt:
                    nh += 1
                    if k < 2:
                        nh1 += 1
                    else:
                        nh2 += 1
            if str(it["expected_sum"]) in txt:
                sh += 1
            rows.append({
                "prompt_idx": it["prompt_idx"],
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        long_gens[reg] = rows
        long_meta[reg] = {
            "part": "B_h200_mhc_deep_diag",
            "n_mod": n_mod,
            "needle_hits": nh,
            "needle_total": nt,
            "needles_first_half_24": nh1,
            "needles_second_half_24": nh2,
            "sum_hits_of_12": sh,
            "sample_snippets_p0_p2": snips,
        }
        print(
            f"[Exp DH-B] Gen {reg:28s} n_mod={n_mod:2d} needles={nh:2d}/{nt} (1st={nh1:2d}/24 2nd={nh2:2d}/24) sums={sh:2d}/12 | p0={snips[0][:65]!r}",
            flush=True,
        )

    llm.collective_rpc("dh_restore")

    for reg, rows in long_gens.items():
        stats, spans = _score_rows(llm, rows, long_prompt_ids, sp_score)
        stats.update(long_meta[reg])
        summary[reg] = stats
        spans_by_regime[reg] = spans
        print(
            f"[Exp DH-B] Sco {reg:28s} reg={stats['mean_regret']:.5f} wgap={stats['mean_wgap_full']:.5f} "
            f"needles={stats['needle_hits']:2d}/{stats['needle_total']}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite118_exp_dh_prompt_tampering_and_h200_mhc_diag",
        "gpu": "4x H200 NVL",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DH] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
