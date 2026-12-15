#!/usr/bin/env python3
"""Suite 120 Exp DM: True Residual-Preserving Engram L1 vs L14 vs L1+L14 Bypass & Ground-Truth Uncached 40-Layer mHC Map (4x H200 NVL).

Corrects two subtle vLLM kernel-contract traps discovered via source inspection:
  1. `Engram.forward(residual, ...)` returns `residual + engram_delta` (in-place residual write).
     Returning `inp[0]` (unmodified residual) cleanly ablates ONLY the Engram N-gram addition
     for Layer 1, Layer 14, and Both L1+L14 across factual, CJK, and code/math prompts!
  2. On Blackwell SM100 (2x B200), vLLM caches `hc_attn_boundary_weight` / `hc_ffn_boundary_weight`
     as non-parameter buffers via `process_weights_after_loading()`. On Hopper SM90 (4x H200 NVL),
     `hc_*_boundary_weight` is `None` so every layer L0..39 reads `hc_attn_fn` / `hc_ffn_fn` live!
     Running the full 5-quintile 40-layer mHC depth map (`L00..07`, `L08..15`, `L16..23`, `L24..31`,
     `L32..39`, `attn_only`, `ffn_only`) and precision cliff (`BF16`, `FP8`, `INT6`, `INT4`) on
     4x H200 NVL establishes the exact uncached ground-truth mHC sensitivity profile!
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
from suite114_exp_cy_dsa_indexer_longctx_h200 import _top20, _wgap_full
from suite120_exp_dl_engram_L1_L14_and_h200_mhc_bisect_h200 import ENGRAM_PROMPTS


def _quant_tensor_sym_(p: torch.nn.Parameter, bits: int) -> None:
    qmax = (1 << (bits - 1)) - 1
    t = p.data.float()
    scale = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
    q = torch.clamp(torch.round(t / scale), -qmax, qmax) * scale
    p.data.copy_(q.to(dtype=p.dtype))


class DMWorkerExt:
    def _dm_init(self) -> None:
        if hasattr(self, "_dm_inited"):
            return
        model = self.model_runner.model
        self._dm_inited = True
        self._dm_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._dm_hc_fn: List[Tuple[int, str, torch.nn.Parameter]] = []
        self._dm_engram_zero_layers: set[int] = set()
        self._dm_engram_count: Dict[int, int] = {1: 0, 14: 0}
        self._dm_hooks = []

        # Also check whether boundary_weight buffers are None on H200!
        bw_nonnull = 0
        for bname, buf in model.named_buffers():
            if "boundary_weight" in bname and buf is not None:
                bw_nonnull += 1
        self._dm_bw_nonnull = bw_nonnull

        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if 0 <= li < 40 and (pname.endswith("hc_attn_fn") or pname.endswith("hc_ffn_fn")):
                self._dm_hc_fn.append((li, pname, p))

        for name, mod in model.named_modules():
            parts = name.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if li in (1, 14) and name.endswith(".engram"):
                self._dm_engram_count[li] += 1

                def _mk_bypass(layer_idx: int):
                    def _hk(_m: Any, inp: Any, out: Any) -> Any:
                        if layer_idx not in self._dm_engram_zero_layers:
                            return out
                        # Engram.forward(residual, ...) returns residual + delta; return unmodified inp[0]!
                        return inp[0]
                    return _hk

                self._dm_hooks.append(mod.register_forward_hook(_mk_bypass(li)))

    def dm_info(self) -> Dict[str, Any]:
        self._dm_init()
        return {
            "hc_fn_count": len(self._dm_hc_fn),
            "boundary_weight_nonnull_buffers": self._dm_bw_nonnull,
            "engram_mods": self._dm_engram_count,
        }

    def dm_restore(self) -> str:
        self._dm_init()
        self._dm_engram_zero_layers.clear()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._dm_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._dm_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def _bk(self, pname: str, p: torch.nn.Parameter) -> None:
        if pname not in self._dm_backups:
            self._dm_backups[pname] = (p, p.detach().to("cpu", copy=True))

    def dm_set(self, mode: str) -> Dict[str, Any]:
        self._dm_init()
        self.dm_restore()
        n_mod = 0
        with torch.no_grad():
            if mode == "clean":
                pass
            elif mode == "engram_L1_bypass":
                self._dm_engram_zero_layers = {1}
                n_mod = self._dm_engram_count[1]
            elif mode == "engram_L14_bypass":
                self._dm_engram_zero_layers = {14}
                n_mod = self._dm_engram_count[14]
            elif mode == "engram_L1_L14_bypass":
                self._dm_engram_zero_layers = {1, 14}
                n_mod = self._dm_engram_count[1] + self._dm_engram_count[14]
            elif mode == "mhc_bf16_all40":
                for _, pname, p in self._dm_hc_fn:
                    self._bk(pname, p)
                    p.data.copy_(p.data.to(torch.bfloat16).to(p.dtype))
                    n_mod += 1
            elif mode == "mhc_fp8_all40":
                for _, pname, p in self._dm_hc_fn:
                    self._bk(pname, p)
                    p.data.copy_(p.data.to(torch.float8_e4m3fn).to(p.dtype))
                    n_mod += 1
            elif mode == "mhc_int6_all40":
                for _, pname, p in self._dm_hc_fn:
                    self._bk(pname, p)
                    _quant_tensor_sym_(p, 6)
                    n_mod += 1
            elif mode == "mhc_int4_all40":
                for _, pname, p in self._dm_hc_fn:
                    self._bk(pname, p)
                    _quant_tensor_sym_(p, 4)
                    n_mod += 1
            elif mode == "mhc_zero_attn_only":
                for _, pname, p in self._dm_hc_fn:
                    if pname.endswith("hc_attn_fn"):
                        self._bk(pname, p)
                        p.data.zero_()
                        n_mod += 1
            elif mode == "mhc_zero_ffn_only":
                for _, pname, p in self._dm_hc_fn:
                    if pname.endswith("hc_ffn_fn"):
                        self._bk(pname, p)
                        p.data.zero_()
                        n_mod += 1
            elif mode.startswith("mhc_zero_L"):
                lo, hi = [int(x) for x in mode.replace("mhc_zero_L", "").split("_")]
                for li, pname, p in self._dm_hc_fn:
                    if lo <= li <= hi:
                        self._bk(pname, p)
                        p.data.zero_()
                        n_mod += 1
            else:
                raise ValueError(f"Unknown mode: {mode}")
        torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}


def _score_rows(
    llm: LLM,
    rows: List[Dict[str, Any]],
    sp_score: SamplingParams,
    cats: List[str] | None = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
    sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)
    regs_all, wgaps_all, max_spikes = [], [], []
    by_cat: Dict[str, List[float]] = {}
    ag1_hits, n_tok, n_miss = 0, 0, 0
    spans = []
    for idx, (r, so) in enumerate(zip(rows, sc_outs)):
        plen = len(r["prompt_ids"])
        gids = r["gen_ids"]
        plps = r["prov_lps"]
        ref_plps = so.prompt_logprobs or []
        p_regs = []
        span_buf = []
        cat = cats[idx] if cats is not None else None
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
            if cat is not None:
                by_cat.setdefault(cat, []).append(regret)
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
    out: Dict[str, Any] = {
        "n_tokens": n_tok,
        "n_missing": n_miss,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
        "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
        "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
        "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
    }
    if by_cat:
        out["by_category_regret"] = {c: round(float(np.mean(vs)), 5) for c, vs in by_cat.items()}
    return out, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_dm_true_engram_and_groundtruth_mhc_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_dm_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    fmt_eng = [
        tok.apply_chat_template([{"role": "user", "content": p["text"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in ENGRAM_PROMPTS
    ]
    eng_cats = [p["cat"] for p in ENGRAM_PROMPTS]
    fmt_std = [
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
        worker_extension_cls="suite120_exp_dm_true_engram_L1_L14_and_groundtruth_mhc_h200.DMWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("dm_info")[0]
    print(f"[Exp DM] Loaded in {load_s}s | info={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}

    # Part A: True residual-preserving Engram bypass (L1, L14, L1+L14)
    for reg, mode in (
        ("engram_clean", "clean"),
        ("engram_L1_bypass", "engram_L1_bypass"),
        ("engram_L14_bypass", "engram_L14_bypass"),
        ("engram_L1_L14_bypass", "engram_L1_L14_bypass"),
    ):
        st = llm.collective_rpc("dm_set", args=(mode,))[0]
        outs = llm.generate(fmt_eng, sp_gen, use_tqdm=False)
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
        meta[reg] = {"part": "A_true_engram_bypass", "n_mod": st["n_mod"], "cats": eng_cats}
        print(f"[Exp DM-A] Gen {reg:24s} n_mod={st['n_mod']:2d} tok={sum(len(r['gen_ids']) for r in rows)}", flush=True)

    # Part B: Uncached Ground-Truth 40-Layer mHC Depth Map & Precision Cliff on H200
    part_b_modes = [
        ("mhc_clean_fp32", "clean"),
        ("mhc_bf16_all40", "mhc_bf16_all40"),
        ("mhc_fp8_all40", "mhc_fp8_all40"),
        ("mhc_int6_all40", "mhc_int6_all40"),
        ("mhc_int4_all40", "mhc_int4_all40"),
        ("mhc_zero_L00_07", "mhc_zero_L0_7"),
        ("mhc_zero_L08_15", "mhc_zero_L8_15"),
        ("mhc_zero_L16_23", "mhc_zero_L16_23"),
        ("mhc_zero_L24_31", "mhc_zero_L24_31"),
        ("mhc_zero_L32_39", "mhc_zero_L32_39"),
        ("mhc_zero_attn_only", "mhc_zero_attn_only"),
        ("mhc_zero_ffn_only", "mhc_zero_ffn_only"),
    ]
    for reg, mode in part_b_modes:
        st = llm.collective_rpc("dm_set", args=(mode,))[0]
        outs = llm.generate(fmt_std, sp_gen, use_tqdm=False)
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
        meta[reg] = {"part": "B_groundtruth_mhc_h200", "n_mod": st["n_mod"]}
        print(f"[Exp DM-B] Gen {reg:22s} n_mod={st['n_mod']:2d} tok={sum(len(r['gen_ids']) for r in rows)}", flush=True)

    llm.collective_rpc("dm_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for reg, rows in gens.items():
        m = dict(meta[reg])
        cats = m.pop("cats", None)
        stats, spans = _score_rows(llm, rows, sp_score, cats=cats)
        stats.update(m)
        summary[reg] = stats
        spans_by_regime[reg] = spans
        extra = f" cats={stats.get('by_category_regret')}" if "by_category_regret" in stats else ""
        print(f"[Exp DM] Sco {reg:24s} reg={stats['mean_regret']:.5f} wgap={stats['mean_wgap_full']:.5f} ag1={stats['mean_ag1']:.4f}{extra}", flush=True)

    out_obj = {
        "experiment": "suite120_exp_dm_true_engram_and_groundtruth_mhc",
        "gpu": "4x H200 NVL",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DM] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
