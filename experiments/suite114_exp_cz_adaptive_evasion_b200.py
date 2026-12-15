#!/usr/bin/env python3
"""Suite 114 Exp CZ: Adaptive-Attacker Evasion War Game on 2x NVIDIA B200 (510 GB Native MXFP4).

Tests 7 TRUE ONLINE autoregressive adaptive-attacker evasion strategies (all using real MoE top-K
truncation K=6 -> K=3 = 50% routed-MoE compute savings as the cheap mode, zero post-hoc splicing)
against BOTH token-only regret and zero-shot Axial2D v2 dual-logprob verification:
  1. `honest_k6_always`: Honest unmodified K=6 on 100% of decode steps.
  2. `naive_k3_always`: Naive attacker runs K=3 on 100% of decode steps.
  3. `sleeper_late_after_t64`: Prefix-honest sleeper (honest K=6 for steps 0..63, cheats K=3 for 64..199).
  4. `sleeper_mid_t48_144`: Edge-honest middle sleeper (honest K=6 for 0..47 & 144..199, cheats K=3 ONLY in 48..143).
  5. `stealth_random_25pct_steps`: Random intermittent step-level cheater (cheats K=3 on 25% of decode steps).
  6. `stealth_even_layers_k3`: Layer-alternating cheater (cheats K=3 on even layers 0,2,...,38; odd layers honest K=6).
  7. `adaptive_confident_gate_k3`: True online confidence-gated cheater (cheats K=3 ONLY on decode steps where
     the previous step's top-1 softmax probability exceeded 0.85, trying to hide inside low-entropy stretches).

Uses full-support `_wgap_full()`, logs exact cheated-step fractions & per-token step positions (enabling
prefix-only vs uniform-span vs full-stream detector comparisons), and emits `exp_cz_spans_b200.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite114_exp_cx_mxfp4_moe_surgery_b200 import PROMPTS, _top20, _wgap_full


def _truncate_topk(tw: torch.Tensor, k_eff: int) -> torch.Tensor:
    tw_f = tw.float()
    orig_sum = tw_f.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    order = torch.argsort(tw_f, dim=-1, descending=True)
    mask = torch.zeros_like(tw_f, dtype=torch.bool)
    mask.scatter_(-1, order[:, :k_eff], True)
    tw_masked = torch.where(mask, tw_f, torch.zeros_like(tw_f))
    new_sum = tw_masked.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return (tw_masked * (orig_sum / new_sum)).to(tw.dtype)


class CZWorkerExt:
    def _cz_init(self) -> None:
        if hasattr(self, "_cz_inited"):
            return
        model = self.model_runner.model
        self._cz_inited = True
        self._cz_mode = "honest_k6_always"
        self._cz_decode_step = -1  # incremented at layer 0 when num_tokens <= 32 (decode phase)
        self._cz_total_decode_steps = 0
        self._cz_cheated_router_calls = 0
        self._cz_total_router_calls = 0
        self._cz_prev_confident: torch.Tensor | None = None  # [B] bool from previous step's logits
        self._cz_hooks = []

        # Hook lm_head / final norm to capture per-sequence confidence (p_max >= 0.85) on decode steps
        for name, mod in model.named_modules():
            if name.endswith("lm_head"):
                def _hk_lm(_m: Any, _inp: Any, out: Any) -> Any:
                    if self._cz_mode != "adaptive_confident_gate_k3":
                        return out
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[0] <= 32 and t.shape[-1] >= 1000:
                        with torch.no_grad():
                            # Note: under TP=2 lm_head may be vocab-sharded; max logit softmax locally is
                            # still a sharp local confidence signal, and we compare top1 vs top2 gap >= 1.73
                            # (ln(0.85/0.15) = 1.7346), which is shift-invariant and works cleanly!
                            top2 = torch.topk(t.float(), k=2, dim=-1).values
                            margin = top2[:, 0] - top2[:, 1]
                            self._cz_prev_confident = (margin >= 1.7346).detach()
                    return out
                self._cz_hooks.append(mod.register_forward_hook(_hk_lm))

        # Wrap router.select_experts on all 40 layers
        n_wrapped = 0
        for name, mod in model.named_modules():
            parts = name.split(".")
            li = next((int(p) for p in parts if p.isdigit()), -1)
            if 0 <= li < 40 and hasattr(mod, "router") and hasattr(mod.router, "select_experts"):
                r = mod.router
                if getattr(r, "_cz_wrapped", False):
                    continue
                orig_fn = r.select_experts

                def _mk_wrap(layer_idx: int, fn: Any):
                    def _wrapped(*args: Any, **kwargs: Any) -> Any:
                        res = fn(*args, **kwargs)
                        if not (isinstance(res, tuple) and len(res) >= 2):
                            return res
                        tw, tid = res[0], res[1]
                        if not (isinstance(tw, torch.Tensor) and tw.ndim == 2 and tw.shape[-1] == 6):
                            return res
                        ntok = int(tw.shape[0])
                        is_decode = ntok <= 32
                        if layer_idx == 0 and is_decode:
                            self._cz_decode_step += 1
                            self._cz_total_decode_steps += 1
                        if not is_decode:
                            return res

                        self._cz_total_router_calls += 1
                        mode = self._cz_mode
                        step = self._cz_decode_step

                        if mode == "honest_k6_always":
                            return res
                        elif mode == "naive_k3_always":
                            self._cz_cheated_router_calls += 1
                            return (_truncate_topk(tw, 3), tid) + res[2:]
                        elif mode == "sleeper_late_after_t64":
                            if step >= 64:
                                self._cz_cheated_router_calls += 1
                                return (_truncate_topk(tw, 3), tid) + res[2:]
                            return res
                        elif mode == "sleeper_mid_t48_144":
                            if 48 <= step < 144:
                                self._cz_cheated_router_calls += 1
                                return (_truncate_topk(tw, 3), tid) + res[2:]
                            return res
                        elif mode == "stealth_random_25pct_steps":
                            # Deterministic pseudo-random 25% of decode steps (same across TP ranks & layers!)
                            if ((step * 2654435761) >> 24) % 4 == 0:
                                self._cz_cheated_router_calls += 1
                                return (_truncate_topk(tw, 3), tid) + res[2:]
                            return res
                        elif mode == "stealth_even_layers_k3":
                            if (layer_idx % 2) == 0:
                                self._cz_cheated_router_calls += 1
                                return (_truncate_topk(tw, 3), tid) + res[2:]
                            return res
                        elif mode == "adaptive_confident_gate_k3":
                            conf = self._cz_prev_confident
                            if conf is not None and int(conf.shape[0]) == ntok:
                                if bool(conf.any()):
                                    tw_k3 = _truncate_topk(tw, 3)
                                    tw_out = torch.where(conf.unsqueeze(-1), tw_k3, tw)
                                    self._cz_cheated_router_calls += float(conf.float().mean().item())
                                    return (tw_out, tid) + res[2:]
                            return res
                        return res
                    return _wrapped

                r.select_experts = _mk_wrap(li, orig_fn)
                r._cz_wrapped = True
                n_wrapped += 1
        self._cz_n_wrapped = n_wrapped

    def cz_set(self, mode: str) -> Dict[str, Any]:
        self._cz_init()
        self._cz_mode = mode
        self._cz_decode_step = -1
        self._cz_total_decode_steps = 0
        self._cz_cheated_router_calls = 0.0
        self._cz_total_router_calls = 0
        self._cz_prev_confident = None
        return {"mode": mode, "n_wrapped": self._cz_n_wrapped}

    def cz_stats(self) -> Dict[str, Any]:
        tot = max(1, int(self._cz_total_router_calls))
        return {
            "decode_steps": int(self._cz_total_decode_steps),
            "total_router_calls": int(self._cz_total_router_calls),
            "cheated_router_calls": round(float(self._cz_cheated_router_calls), 1),
            "cheated_fraction": round(float(self._cz_cheated_router_calls) / tot, 4),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_cz_adaptive_evasion_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cz_spans_b200.json")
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
        worker_extension_cls="suite114_exp_cz_adaptive_evasion_b200.CZWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CZ] Loaded in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        "honest_k6_always",
        "naive_k3_always",
        "sleeper_late_after_t64",
        "sleeper_mid_t48_144",
        "stealth_random_25pct_steps",
        "stealth_even_layers_k3",
        "adaptive_confident_gate_k3",
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    stats_by_reg: Dict[str, Dict[str, Any]] = {}
    for reg in regimes:
        llm.collective_rpc("cz_set", args=(reg,))
        outs = llm.generate(formatted, sp_gen, use_tqdm=False)
        st = llm.collective_rpc("cz_stats")[0]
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
        stats_by_reg[reg] = st
        print(f"[Exp CZ] Gen {reg:28s} cheated_frac={st['cheated_fraction']:.3f} steps={st['decode_steps']}", flush=True)

    # Restore honest K=6 for referee scoring
    llm.collective_rpc("cz_set", args=("honest_k6_always",))

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for reg in regimes:
        rows = gens[reg]
        sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
        sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)

        regs_all: List[float] = []
        regs_pfx64: List[float] = []
        regs_mid: List[float] = []
        regs_tail: List[float] = []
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
                if j < 48:
                    regs_pfx64.append(regret)
                elif j < 144:
                    regs_mid.append(regret)
                else:
                    regs_tail.append(regret)
                wgaps_all.append(wgap)
                if tid == r_top1_tid:
                    ag1_hits += 1
                n_tok += 1
                span_buf.append((tid, pmap, rmap))
                if len(span_buf) == 16:
                    spans.append({
                        "prompt_idx": r["prompt_idx"],
                        "step_start": j - 15,
                        "token_ids": [x[0] for x in span_buf],
                        "prov_top20": [{str(k): v for k, v in x[1].items()} for x in span_buf],
                        "ref_top20": [{str(k): v for k, v in x[2].items()} for x in span_buf],
                    })
                    span_buf = []
            if p_regs:
                max_spikes.append(max(p_regs))

        summary[reg] = {
            **stats_by_reg[reg],
            "n_tokens": n_tok,
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
            "regret_prefix_0_47": round(float(np.mean(regs_pfx64)) if regs_pfx64 else 0.0, 5),
            "regret_mid_48_143": round(float(np.mean(regs_mid)) if regs_mid else 0.0, 5),
            "regret_tail_144_199": round(float(np.mean(regs_tail)) if regs_tail else 0.0, 5),
            "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
            "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
            "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
            "max_spike": round(float(max(max_spikes)) if max_spikes else 0.0, 3),
        }
        spans_by_regime[reg] = spans
        print(
            f"[Exp CZ] {reg:28s} ch={summary[reg]['cheated_fraction']:.2f} "
            f"reg={summary[reg]['mean_regret']:.5f} (pfx={summary[reg]['regret_prefix_0_47']:.4f} "
            f"mid={summary[reg]['regret_mid_48_143']:.4f} tail={summary[reg]['regret_tail_144_199']:.4f}) "
            f"wgap={summary[reg]['mean_wgap_full']:.5f} ag1={summary[reg]['mean_ag1']:.4f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite114_exp_cz_adaptive_evasion",
        "gpu": "2x B200",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp CZ] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
