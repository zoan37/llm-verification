#!/usr/bin/env python3
"""Suite 117 Exp DG: Controlled Audit Follow-Up on 2x B200 — True BOS-Preserving 50% DSA Eviction,
Contiguous vs Strided DSA Slot Masking & Exact 14.0k Deep-mHC Cross-Silicon Replication.

Directly resolves three open questions raised by the 3-way audit and Exp DD vs Exp DE:
  1. Prints live `topk_indices_buffer` order/statistics and compares strided (`1::2`) vs contiguous tail (`256:`) slot masking.
  2. Separates BOS-preserving 50% first-half eviction (`16 <= idx < plen/(2*cr)`) from BOS-dropping eviction (`0 <= idx < plen/(2*cr)`).
  3. Runs Exp DD's exact 13,996-token prompts on 2x B200 for `mhc_dynamic_zero_deep_14k` (L20..39) + `early_14k` (L0..19)
     and logs generated text snippets to resolve the Exp DD (H200) vs Exp DE (B200) deep-mHC divergence!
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

from suite114_exp_cy_dsa_indexer_longctx_h200 import _build_long_prompts, _top20, _wgap_full


class DGWorkerExt:
    def _dg_init(self) -> None:
        if hasattr(self, "_dg_inited"):
            return
        model = self.model_runner.model
        self._dg_inited = True
        self._dg_mode = "clean_14k"
        self._dg_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._dg_hc_fn: List[Tuple[int, str, torch.nn.Parameter]] = []
        self._dg_hooks = []
        self._dg_sample_row: List[int] = []
        self._dg_sample_tail: List[int] = []

        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if 0 <= li < 40 and (pname.endswith("hc_attn_fn") or pname.endswith("hc_ffn_fn")):
                self._dg_hc_fn.append((li, pname, p))

        for name, mod in model.named_modules():
            parts = name.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if name.endswith(".indexer_op") and li >= 0:
                cr = 2 if (2 <= li < 20) else 1

                def _mk_hk(layer_idx: int, comp_r: int):
                    def _hk(_m: Any, _inp: Any, out: Any) -> Any:
                        t = out[0] if isinstance(out, tuple) else out
                        if not isinstance(t, torch.Tensor) or t.ndim != 2:
                            return out
                        if not self._dg_sample_row and layer_idx == 20 and t.shape[0] > 0:
                            # Capture a decode/tail row to verify whether topk_indices_buffer is sorted
                            r0 = t[-1].detach().cpu().tolist()
                            self._dg_sample_row = r0[:16]
                            self._dg_sample_tail = r0[-16:]
                        mode = self._dg_mode
                        if mode == "dsa_tail_keep_256":
                            t[:, 256:] = -1
                        elif mode == "dsa_stride_keep_256":
                            t[:, 1::2] = -1
                        elif mode == "dsa_evict_first50_keep_bos":
                            # Exact 50% of 13,996 = 6,998 tokens, preserving BOS + first 16 tokens!
                            cutoff = 6998 // comp_r
                            t.masked_fill_((t >= 16) & (t < cutoff), -1)
                        elif mode == "dsa_evict_first50_drop_bos":
                            cutoff = 6998 // comp_r
                            t.masked_fill_((t >= 0) & (t < cutoff), -1)
                        return out
                    return _hk

                self._dg_hooks.append(mod.register_forward_hook(_mk_hk(li, cr)))

    def dg_restore(self) -> str:
        self._dg_init()
        self._dg_mode = "clean_14k"
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._dg_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._dg_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def dg_set(self, mode: str) -> Dict[str, Any]:
        self._dg_init()
        self.dg_restore()
        self._dg_mode = mode
        n_mod = 0
        with torch.no_grad():
            if mode == "mhc_zero_deep_14k":
                for li, pname, p in self._dg_hc_fn:
                    if li >= 20:
                        self._dg_backups[pname] = (p, p.detach().to("cpu", copy=True))
                        p.data.zero_()
                        n_mod += 1
            elif mode == "mhc_zero_early_14k":
                for li, pname, p in self._dg_hc_fn:
                    if li < 20:
                        self._dg_backups[pname] = (p, p.detach().to("cpu", copy=True))
                        p.data.zero_()
                        n_mod += 1
        torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}

    def dg_sample(self) -> Dict[str, Any]:
        return {"head16": self._dg_sample_row, "tail16": self._dg_sample_tail}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_dg_dsa_bos_and_mhc_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_dg_spans_b200.json")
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
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite117_exp_dg_dsa_bos_and_mhc_b200.DGWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp DG] Loaded in {load_s}s | mean_prompt_tok={np.mean(prompt_lens):.1f}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        "clean_14k",
        "dsa_tail_keep_256",
        "dsa_stride_keep_256",
        "dsa_evict_first50_keep_bos",
        "dsa_evict_first50_drop_bos",
        "mhc_zero_deep_14k",
        "mhc_zero_early_14k",
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    for reg in regimes:
        st = llm.collective_rpc("dg_set", args=(reg,))[0]
        outs = llm.generate(formatted, sp_gen, use_tqdm=False)
        rows = []
        nh, nt, sh = 0, 0, 0
        nh_early, nh_late = 0, 0
        sample_snip = ""
        for idx, (it, o) in enumerate(zip(items, outs)):
            seq = o.outputs[0]
            txt = seq.text
            if idx == 0:
                sample_snip = txt[:160].replace("\n", " ")
            for k, nd in enumerate(it["needles"]):
                nt += 1
                if nd["code"] in txt:
                    nh += 1
                    if k < 2:
                        nh_early += 1
                    else:
                        nh_late += 1
            if str(it["expected_sum"]) in txt:
                sh += 1
            rows.append({
                "prompt_idx": it["prompt_idx"],
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        gens[reg] = rows
        meta[reg] = {
            "n_mod": st["n_mod"],
            "needle_hits": nh,
            "needle_total": nt,
            "needles_first_half_24": nh_early,
            "needles_second_half_24": nh_late,
            "sum_hits_of_12": sh,
            "sample_p0_snippet": sample_snip,
        }
        print(
            f"[Exp DG] Gen {reg:28s} needles={nh:2d}/{nt} (1st={nh_early:2d}/24 2nd={nh_late:2d}/24) sums={sh:2d}/12 | snip={sample_snip[:65]!r}",
            flush=True,
        )

    idx_sample = llm.collective_rpc("dg_sample")[0]
    print(f"[Exp DG] L20 topk_indices_buffer sample: {idx_sample}", flush=True)
    llm.collective_rpc("dg_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for reg in regimes:
        rows = gens[reg]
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
            "mean_wgap_top20_floor": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
            "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
            "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
        }
        spans_by_regime[reg] = spans
        print(
            f"[Exp DG] {reg:28s} reg={summary[reg]['mean_regret']:.5f} "
            f"wgap={summary[reg]['mean_wgap_top20_floor']:.5f} needles={summary[reg]['needle_hits']:2d}/{summary[reg]['needle_total']} "
            f"(1st={summary[reg]['needles_first_half_24']:2d}/24 2nd={summary[reg]['needles_second_half_24']:2d}/24)",
            flush=True,
        )

    out_obj = {
        "experiment": "suite117_exp_dg_dsa_bos_and_mhc",
        "gpu": "2x B200",
        "mean_prompt_tokens": round(float(np.mean(prompt_lens)), 1),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "l20_topk_buffer_sample": idx_sample,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DG] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
