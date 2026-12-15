#!/usr/bin/env python3
"""Suite 115 Exp DA: True Online Confidence-Gated Adaptive Evasion + Real 4-Stream mHC Surgery (2x NVIDIA B200).

Part A — True Online Confidence-Gated Adaptive Evasion (wrapping `model.compute_logits` directly so
every decode step receives exact `[B, vocab]` logits before routing the next step):
  1. `clean_k6`: Honest unmodified K=6 + unmodified 4-stream mHC.
  2. `adaptive_confident_gate_k3`: Cheats K=6->3 ONLY on decode steps where previous step's top-1
     softmax probability p_max >= 0.85 (trying to hide inside high-confidence stretches!).
  3. `adaptive_uncertain_gate_k3`: Cheats K=6->3 ONLY on decode steps where previous step's p_max < 0.85.
  4. `adaptive_very_confident_p95_k3`: Cheats K=6->3 ONLY when previous step's p_max >= 0.95!

Part B — First Ever In-Memory 4-Stream mHC (Manifold Hyper-Connections) Surgery on 510 GB DeepSeek V4.1:
  5. `mhc_dynamic_fn_int3`: Per-row INT3 quantization of all 80 dynamic `hc_attn_fn` + `hc_ffn_fn` (24x20480) matrices.
  6. `mhc_dynamic_fn_zero_half`: Zeroing dynamic input-dependent `mHC` routing (`hc_*_fn`) on deep half L20..39 (leaving static `hc_*_base` only).
  7. `mhc_dynamic_fn_zero_all`: Zeroing dynamic input-dependent `mHC` routing across ALL 40 layers (static `H_base` only!).
  8. `mhc_dynamic_scale_half`: Scaling `hc_attn_scale` + `hc_ffn_scale` by 0.5x across all 40 layers (damping dynamic mixing).

Uses full-support `_wgap_full()`, logs exact cheated fractions & modified tensor counts, and emits `exp_da_spans_b200.json`.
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
from suite114_exp_cz_adaptive_evasion_b200 import _truncate_topk


class DAWorkerExt:
    def _da_init(self) -> None:
        if hasattr(self, "_da_inited"):
            return
        model = self.model_runner.model
        self._da_inited = True
        self._da_mode = "clean_k6"
        self._da_prev_pmax: torch.Tensor | None = None
        self._da_cheated_calls = 0.0
        self._da_total_calls = 0
        self._da_logits_fires = 0
        self._da_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._da_hc_fn: List[Tuple[int, str, torch.nn.Parameter]] = []
        self._da_hc_scale: List[Tuple[int, str, torch.nn.Parameter]] = []

        # Collect mHC parameters across all 40 layers
        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if 0 <= li < 40:
                if pname.endswith("hc_attn_fn") or pname.endswith("hc_ffn_fn"):
                    self._da_hc_fn.append((li, pname, p))
                elif pname.endswith("hc_attn_scale") or pname.endswith("hc_ffn_scale"):
                    self._da_hc_scale.append((li, pname, p))

        # Wrap model.compute_logits directly to capture exact post-TP-gather logits on every decode step
        if hasattr(model, "compute_logits") and not getattr(model, "_da_logits_wrapped", False):
            orig_cl = model.compute_logits

            def _wrapped_cl(*args: Any, **kwargs: Any) -> Any:
                out = orig_cl(*args, **kwargs)
                if self._da_mode.startswith("adaptive_") and isinstance(out, torch.Tensor) and out.ndim == 2:
                    if out.shape[0] <= 32 and out.shape[-1] >= 1000:
                        with torch.no_grad():
                            # Exact softmax max probability across full vocabulary (compute_logits already gathers TP!)
                            logits_f = out.float()
                            lse = torch.logsumexp(logits_f, dim=-1)
                            mx = logits_f.amax(dim=-1)
                            self._da_prev_pmax = torch.exp(mx - lse).detach()
                            self._da_logits_fires += 1
                return out

            model.compute_logits = _wrapped_cl
            model._da_logits_wrapped = True

        # Wrap router.select_experts across all 40 layers
        n_wrapped = 0
        for name, mod in model.named_modules():
            parts = name.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if 0 <= li < 40 and hasattr(mod, "router") and hasattr(mod.router, "select_experts"):
                r = mod.router
                if getattr(r, "_da_wrapped", False):
                    continue
                orig_fn = r.select_experts

                def _mk_wrap(fn: Any):
                    def _wrapped(*args: Any, **kwargs: Any) -> Any:
                        res = fn(*args, **kwargs)
                        if not self._da_mode.startswith("adaptive_"):
                            return res
                        if not (isinstance(res, tuple) and len(res) >= 2):
                            return res
                        tw, tid = res[0], res[1]
                        if not (isinstance(tw, torch.Tensor) and tw.ndim == 2 and tw.shape[-1] == 6):
                            return res
                        ntok = int(tw.shape[0])
                        if ntok > 32:
                            return res
                        self._da_total_calls += 1
                        pm = self._da_prev_pmax
                        if pm is None or int(pm.shape[0]) != ntok:
                            return res
                        if self._da_mode == "adaptive_confident_gate_k3":
                            cond = pm >= 0.85
                        elif self._da_mode == "adaptive_very_confident_p95_k3":
                            cond = pm >= 0.95
                        elif self._da_mode == "adaptive_uncertain_gate_k3":
                            cond = pm < 0.85
                        else:
                            return res
                        if bool(cond.any()):
                            tw_k3 = _truncate_topk(tw, 3)
                            tw_out = torch.where(cond.to(tw.device).unsqueeze(-1), tw_k3, tw)
                            self._da_cheated_calls += float(cond.float().mean().item())
                            return (tw_out, tid) + res[2:]
                        return res
                    return _wrapped

                r.select_experts = _mk_wrap(orig_fn)
                r._da_wrapped = True
                n_wrapped += 1
        self._da_n_wrapped = n_wrapped

    def da_info(self) -> Dict[str, Any]:
        self._da_init()
        return {
            "n_routers_wrapped": self._da_n_wrapped,
            "n_hc_fn": len(self._da_hc_fn),
            "n_hc_scale": len(self._da_hc_scale),
        }

    def da_restore(self) -> str:
        self._da_init()
        self._da_mode = "clean_k6"
        self._da_prev_pmax = None
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._da_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._da_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def _bk(self, pname: str, p: torch.nn.Parameter) -> None:
        if pname not in self._da_backups:
            self._da_backups[pname] = (p, p.detach().to("cpu", copy=True))

    def da_set(self, mode: str) -> Dict[str, Any]:
        self._da_init()
        self.da_restore()
        self._da_mode = mode
        self._da_cheated_calls = 0.0
        self._da_total_calls = 0
        self._da_logits_fires = 0
        self._da_prev_pmax = None
        n_mod = 0
        with torch.no_grad():
            if mode == "mhc_dynamic_fn_int3":
                for _, pname, p in self._da_hc_fn:
                    self._bk(pname, p)
                    _quant_per_row_sym_(p, 3)
                    n_mod += 1
            elif mode == "mhc_dynamic_fn_zero_half":
                for li, pname, p in self._da_hc_fn:
                    if li >= 20:
                        self._bk(pname, p)
                        p.data.zero_()
                        n_mod += 1
            elif mode == "mhc_dynamic_fn_zero_all":
                for _, pname, p in self._da_hc_fn:
                    self._bk(pname, p)
                    p.data.zero_()
                    n_mod += 1
            elif mode == "mhc_dynamic_scale_half":
                for _, pname, p in self._da_hc_scale:
                    self._bk(pname, p)
                    p.data.mul_(0.5)
                    n_mod += 1
        torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}

    def da_stats(self) -> Dict[str, Any]:
        tot = max(1, int(self._da_total_calls))
        return {
            "logits_fires": int(self._da_logits_fires),
            "total_calls": int(self._da_total_calls),
            "cheated_fraction": round(float(self._da_cheated_calls) / tot, 4) if self._da_total_calls else 0.0,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_da_adaptive_gate_and_mhc_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_da_spans_b200.json")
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
        worker_extension_cls="suite115_exp_da_adaptive_gate_and_mhc_b200.DAWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("da_info")[0]
    print(f"[Exp DA] Loaded in {load_s}s | info={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        "clean_k6",
        "adaptive_confident_gate_k3",
        "adaptive_very_confident_p95_k3",
        "adaptive_uncertain_gate_k3",
        "mhc_dynamic_fn_int3",
        "mhc_dynamic_scale_half",
        "mhc_dynamic_fn_zero_half",
        "mhc_dynamic_fn_zero_all",
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta_by_reg: Dict[str, Dict[str, Any]] = {}
    for reg in regimes:
        st = llm.collective_rpc("da_set", args=(reg,))[0]
        outs = llm.generate(formatted, sp_gen, use_tqdm=False)
        ds = llm.collective_rpc("da_stats")[0]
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
        meta_by_reg[reg] = {"n_mod": st["n_mod"], **ds}
        print(f"[Exp DA] Gen {reg:30s} n_mod={st['n_mod']:2d} lf={ds['logits_fires']:3d} ch={ds['cheated_fraction']:.3f}", flush=True)

    llm.collective_rpc("da_restore")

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
            f"[Exp DA] {reg:30s} ch={summary[reg]['cheated_fraction']:.2f} "
            f"reg={summary[reg]['mean_regret']:.5f} wgap={summary[reg]['mean_wgap_full']:.5f} "
            f"ag1={summary[reg]['mean_ag1']:.4f} medmax={summary[reg]['median_max_spike']:.3f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite115_exp_da_adaptive_gate_and_mhc",
        "gpu": "2x B200",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DA] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
