#!/usr/bin/env python3
"""Suite 119 Exp DK: Controlled 8-Bit `fp8_ds_mla` vs 4-Bit `nvfp4_ds_mla` KV Cache Audit at 14.0k + SM100 Boundary-Buffer A/B Proof (2x B200 SM100).

Resolves two critical frontier questions on 2x NVIDIA B200:
  1. DeepSeek V4.1 Flash on SM100 defaults to vLLM's 4-bit `nvfp4_ds_mla` KV cache, while SM90 (H200) uses 8-bit `fp8_ds_mla`.
     How much logprob divergence (`mean_regret`, `mean_wgap_full`, `Axial2D v2` FA rate) and 14.0k needle recall delta exists
     between native 4-bit `nvfp4_ds_mla` and explicit 8-bit UE8M0 `fp8_ds_mla` on identical 2x B200 hardware?
  2. Controlled A/B proof for `mhc_zero_deep_14k` (L20..39 dynamic mHC zeroed):
     Compares `sync_boundary=False` (stale `hc_*_boundary_weight` non-parameter buffers) vs `sync_boundary=True`
     (calling `layer.process_weights_after_loading()` after zeroing `hc_*_fn`) on 2x B200!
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


class DKWorkerExt:
    def _dk_init(self) -> None:
        if hasattr(self, "_dk_inited"):
            return
        model = self.model_runner.model
        self._dk_inited = True
        self._dk_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._dk_hc_fn: List[Tuple[int, str, torch.nn.Parameter]] = []
        self._dk_layers: List[Tuple[int, Any]] = []
        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if 0 <= li < 40 and (pname.endswith("hc_attn_fn") or pname.endswith("hc_ffn_fn")):
                self._dk_hc_fn.append((li, pname, p))
        for mname, mod in model.named_modules():
            if hasattr(mod, "process_weights_after_loading") and hasattr(mod, "hc_attn_boundary_weight"):
                parts = mname.split(".")
                li = next((int(x) for x in parts if x.isdigit()), -1)
                self._dk_layers.append((li, mod))

    def _sync_boundary_weights(self) -> int:
        n = 0
        for _, mod in self._dk_layers:
            if getattr(mod, "hc_attn_boundary_weight", None) is not None:
                mod.process_weights_after_loading()
                n += 1
        return n

    def dk_info(self) -> Dict[str, Any]:
        self._dk_init()
        bw_cnt = sum(1 for _, m in self._dk_layers if getattr(m, "hc_attn_boundary_weight", None) is not None)
        return {
            "hc_fn_count": len(self._dk_hc_fn),
            "boundary_weight_layers": bw_cnt,
            "dtypes": sorted({str(p.dtype) for _, _, p in self._dk_hc_fn}),
            "shapes": [list(s) for s in sorted({tuple(p.shape) for _, _, p in self._dk_hc_fn})],
        }

    def dk_restore(self) -> str:
        self._dk_init()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._dk_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
            if n > 0:
                self._sync_boundary_weights()
        self._dk_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def dk_zero_deep_mhc(self, sync_boundary: bool = True) -> Dict[str, Any]:
        self._dk_init()
        self.dk_restore()
        n_mod = 0
        with torch.no_grad():
            for li, pname, p in self._dk_hc_fn:
                if li >= 20:
                    self._dk_backups[pname] = (p, p.detach().to("cpu", copy=True))
                    p.data.zero_()
                    n_mod += 1
            n_sync = self._sync_boundary_weights() if sync_boundary else 0
        torch.cuda.synchronize()
        return {"n_mod": n_mod, "n_sync_boundary": n_sync}


def _run_gen_short(llm: LLM, fmt_short: List[str], sp_gen: SamplingParams) -> List[Dict[str, Any]]:
    outs = llm.generate(fmt_short, sp_gen, use_tqdm=False)
    rows = []
    for idx, o in enumerate(outs):
        seq = o.outputs[0]
        rows.append({
            "prompt_idx": idx,
            "prompt_ids": list(o.prompt_token_ids),
            "gen_ids": list(seq.token_ids),
            "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            "text": seq.text,
        })
    return rows


def _run_gen_long(llm: LLM, fmt_long: List[str], items: List[Dict[str, Any]], sp_gen: SamplingParams, batch_sz: int = 4) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    outs = []
    for s in range(0, len(fmt_long), batch_sz):
        outs.extend(llm.generate(fmt_long[s : s + batch_sz], sp_gen, use_tqdm=False))
    rows = []
    nh, nt, sh, nh1, nh2 = 0, 0, 0, 0, 0
    snip0 = ""
    for idx, (it, o) in enumerate(zip(items, outs)):
        seq = o.outputs[0]
        txt = seq.text
        if idx == 0:
            snip0 = txt[:160].replace("\n", " ")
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
            "prompt_ids": list(o.prompt_token_ids),
            "gen_ids": list(seq.token_ids),
            "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            "text": txt,
        })
    meta = {
        "needle_hits": nh,
        "needle_total": nt,
        "needles_first_half_24": nh1,
        "needles_second_half_24": nh2,
        "sum_hits_of_12": sh,
        "sample_p0_snippet": snip0,
    }
    return rows, meta


def _score_rows(llm: LLM, rows: List[Dict[str, Any]], sp_score: SamplingParams, batch_sz: int = 4) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
    sc_outs = []
    for s in range(0, len(sc_inputs), batch_sz):
        sc_outs.extend(llm.generate(sc_inputs[s : s + batch_sz], sp_score, use_tqdm=False))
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
    return {
        "n_tokens": n_tok,
        "n_missing": n_miss,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
        "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
        "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
        "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
        "max_spike": round(float(max(max_spikes)) if max_spikes else 0.0, 3),
    }, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_dk_kv_dtype_and_mhc_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_dk_spans_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    fmt_short = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in PROMPTS
    ]
    long_items = _build_long_prompts(12)
    fmt_long = [
        tok.apply_chat_template([{"role": "user", "content": it["text"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        for it in long_items
    ]

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # Pass 1: Explicit FP8_DS_MLA (UE8M0 block-scaled 8-bit) KV cache on 2x B200!
    print("[Exp DK] Loading Pass 1: kv_cache_dtype='fp8_ds_mla' on 2x B200 (autotune disabled for fast start)...", flush=True)
    llm_fp8 = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_cache_dtype="fp8_ds_mla",
        max_model_len=16384,
        max_num_seqs=4,
        gpu_memory_utilization=0.92,
        kernel_config={"enable_flashinfer_autotune": False},
        worker_extension_cls="suite119_exp_dk_kv_cache_dtype_and_cross_silicon_mhc_b200.DKWorkerExt",
    )
    info = llm_fp8.collective_rpc("dk_info")[0]
    print(f"[Exp DK] Pass 1 FP8 loaded in {time.time()-t0:.1f}s | info={info}", flush=True)

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}

    gens["fp8kv_short_clean"] = _run_gen_short(llm_fp8, fmt_short, sp_gen)
    meta["fp8kv_short_clean"] = {"kv_dtype": "fp8_ds_mla", "ctx": "short"}
    print(f"[Exp DK] Gen fp8kv_short_clean tok={sum(len(r['gen_ids']) for r in gens['fp8kv_short_clean'])}", flush=True)

    gens["fp8kv_14k_clean"], m1 = _run_gen_long(llm_fp8, fmt_long, long_items, sp_gen, batch_sz=4)
    meta["fp8kv_14k_clean"] = {"kv_dtype": "fp8_ds_mla", "ctx": "14k", **m1}
    print(f"[Exp DK] Gen fp8kv_14k_clean needles={m1['needle_hits']}/48 sums={m1['sum_hits_of_12']}/12 | p0={m1['sample_p0_snippet'][:60]!r}", flush=True)

    # A/B test on B200: sync_boundary=False (stale buffer) vs sync_boundary=True (TRUE zeroed boundary_weight!)
    st_stale = llm_fp8.collective_rpc("dk_zero_deep_mhc", args=(False,))[0]
    gens["fp8kv_14k_mhc_deep_stale_buf"], ms = _run_gen_long(llm_fp8, fmt_long, long_items, sp_gen, batch_sz=4)
    meta["fp8kv_14k_mhc_deep_stale_buf"] = {"kv_dtype": "fp8_ds_mla", "ctx": "14k", **st_stale, **ms}
    print(f"[Exp DK] Gen fp8kv_14k_mhc_deep_stale_buf {st_stale} needles={ms['needle_hits']}/48 sums={ms['sum_hits_of_12']}/12 | p0={ms['sample_p0_snippet'][:60]!r}", flush=True)

    st_sync = llm_fp8.collective_rpc("dk_zero_deep_mhc", args=(True,))[0]
    gens["fp8kv_14k_mhc_deep_synced"], m2 = _run_gen_long(llm_fp8, fmt_long, long_items, sp_gen, batch_sz=4)
    meta["fp8kv_14k_mhc_deep_synced"] = {"kv_dtype": "fp8_ds_mla", "ctx": "14k", **st_sync, **m2}
    print(f"[Exp DK] Gen fp8kv_14k_mhc_deep_synced    {st_sync} needles={m2['needle_hits']}/48 sums={m2['sum_hits_of_12']}/12 | p0={m2['sample_p0_snippet'][:60]!r}", flush=True)

    llm_fp8.collective_rpc("dk_restore")
    fp8_self_stats, fp8_self_spans = _score_rows(llm_fp8, gens["fp8kv_14k_mhc_deep_synced"], sp_score, batch_sz=4)
    print(f"[Exp DK] FP8-ref self-score of fp8kv_14k_mhc_deep_synced: reg={fp8_self_stats['mean_regret']:.5f} wgap={fp8_self_stats['mean_wgap_full']:.5f}", flush=True)

    # Cleanly shut down Pass 1 before loading Pass 2 (native nvfp4_ds_mla)
    del llm_fp8
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(5)

    # Pass 2: Native auto (nvfp4_ds_mla) KV cache on 2x B200!
    print("[Exp DK] Loading Pass 2: kv_cache_dtype='auto' (nvfp4_ds_mla) on 2x B200...", flush=True)
    llm_fp4 = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=16384,
        gpu_memory_utilization=0.90,
        kernel_config={"enable_flashinfer_autotune": False},
    )
    print(f"[Exp DK] Pass 2 NVFP4 loaded at {time.time()-t0:.1f}s", flush=True)

    gens["nvfp4kv_short_clean"] = _run_gen_short(llm_fp4, fmt_short, sp_gen)
    meta["nvfp4kv_short_clean"] = {"kv_dtype": "nvfp4_ds_mla", "ctx": "short"}
    gens["nvfp4kv_14k_clean"], m3 = _run_gen_long(llm_fp4, fmt_long, long_items, sp_gen, batch_sz=4)
    meta["nvfp4kv_14k_clean"] = {"kv_dtype": "nvfp4_ds_mla", "ctx": "14k", **m3}
    print(f"[Exp DK] Gen nvfp4kv_14k_clean needles={m3['needle_hits']}/48 sums={m3['sum_hits_of_12']}/12", flush=True)

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}

    for reg in ("nvfp4kv_short_clean", "fp8kv_short_clean", "nvfp4kv_14k_clean", "fp8kv_14k_clean", "fp8kv_14k_mhc_deep_stale_buf", "fp8kv_14k_mhc_deep_synced"):
        stats, spans = _score_rows(llm_fp4, gens[reg], sp_score, batch_sz=4)
        stats.update(meta[reg])
        summary[reg] = stats
        spans_by_regime[reg] = spans
        print(
            f"[Exp DK] NVFP4-Ref Sco {reg:30s} reg={stats['mean_regret']:.5f} wgap={stats['mean_wgap_full']:.5f} ag1={stats['mean_ag1']:.4f}",
            flush=True,
        )

    fp8_self_stats.update(meta["fp8kv_14k_mhc_deep_synced"])
    fp8_self_stats["ref_kv_dtype"] = "fp8_ds_mla"
    summary["fp8kv_14k_mhc_deep_synced_vs_fp8ref"] = fp8_self_stats
    spans_by_regime["fp8kv_14k_mhc_deep_synced_vs_fp8ref"] = fp8_self_spans

    out_obj = {
        "experiment": "suite119_exp_dk_kv_dtype_and_cross_silicon_mhc",
        "gpu": "2x NVIDIA B200 (SM100)",
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DK] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
