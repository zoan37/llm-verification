#!/usr/bin/env python3
"""Suite 112 Exp CQ: Temperature=1.0 vs Temperature=0.0 Adversarial Cheating Margin on 510 GB DeepSeek-V4.1 (4x H200 NVL).

Directly measures how much easier it is for a provider to hide REAL weight/router/MoE degradation
when a user requests `T = 1.0` instead of `T = 0.0` — comparing:
  (1) Token-only audits (mean NLL, regret, exact discrete PIT / T_eff MLE) vs
  (2) Dual-logprob audits (`mean_wgap` + zero-shot `Axial2D v2` over top-20 distributions).

Tests 6 matched regimes at BOTH `T = 0.0` and `T = 1.0` (12 arms x 16 prompts x 160 tokens):
  - `honest_clean`: bit-for-bit official 510 GB model
  - `dense_lmhead_int4_row`: all 210 dense linear + lm_head quantized to per-row INT4
  - `lmhead_int3_row`: single-matrix lm_head quantized to per-row INT3
  - `moe_router_int3_row`: 40 MoE router gates (`ffn.gate`) quantized to per-row INT3
  - `moe25_mask`: 25% of routed MoE experts masked across all 40 layers
  - `temp_cheat_0.6` (at T=1.0 arm) / `honest_repeat` (at T=0.0 arm): silent T=0.6 temperature narrowing!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite111_exp_cn_real_weight_quant_calibration_h200 import PROMPTS, _top20, _wgap
from suite111_exp_cp_coarse_quant_and_router_h200 import _quant_per_row_sym_


class CQWorkerExt:
    def _cq_init(self) -> None:
        if hasattr(self, "_cq_groups"):
            return
        model = self.model_runner.model
        groups: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {
            "dense_plus_lmhead": [],
            "lm_head_only": [],
            "moe_router_gate": [],
        }
        self._cq_moe_mode = "clean"
        self._cq_hooks = []
        for name, mod in model.named_modules():
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.ndim == 2:
                if ".attn." in name and any(name.endswith(s) for s in (".fused_wqa_wkv", ".wq_b", ".wo_b")):
                    groups["dense_plus_lmhead"].append((name, w))
                elif ".shared_experts." in name and any(name.endswith(s) for s in (".gate_up_proj", ".down_proj")):
                    groups["dense_plus_lmhead"].append((name, w))
                elif ".engram.wkv" in name:
                    groups["dense_plus_lmhead"].append((name, w))
                elif name.endswith("lm_head"):
                    groups["lm_head_only"].append((name, w))
                    groups["dense_plus_lmhead"].append((name, w))
                elif name.endswith(".ffn.gate"):
                    groups["moe_router_gate"].append((name, w))
            if name.endswith(".ffn.gate") and hasattr(mod, "weight"):
                parts = name.split(".")
                li = next((int(p) for p in parts if p.isdigit()), 0)
                def _mk(layer_idx: int):
                    def _hk(_m, _inp, out):
                        if self._cq_moe_mode != "moe25":
                            return out
                        logits = out[0] if isinstance(out, tuple) else out
                        if not isinstance(logits, torch.Tensor) or logits.shape[-1] < 64:
                            return out
                        t = logits.clone()
                        n_exp = t.shape[-1]
                        st = (layer_idx * 17) % n_exp
                        idx = [(st + k) % n_exp for k in range(n_exp // 4)]
                        t[..., idx] = -1e4
                        return (t,) + out[1:] if isinstance(out, tuple) else t
                    return _hk
                self._cq_hooks.append(mod.register_forward_hook(_mk(li)))
        self._cq_groups = groups
        self._cq_backups: Dict[str, torch.Tensor] = {}

    def cq_restore(self) -> str:
        self._cq_init()
        self._cq_moe_mode = "clean"
        n = 0
        for name, orig_cpu in self._cq_backups.items():
            done = False
            for plist in self._cq_groups.values():
                for pname, p in plist:
                    if pname == name:
                        p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                        n += 1
                        done = True
                        break
                if done:
                    break
        self._cq_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def cq_set_regime(self, kind: str) -> str:
        self._cq_init()
        self.cq_restore()
        if kind == "clean":
            return "clean"
        if kind == "moe25":
            self._cq_moe_mode = "moe25"
            return f"moe25:hooks={len(self._cq_hooks)}"
        spec = {
            "dense_lmhead_int4_row": ("dense_plus_lmhead", 4),
            "lmhead_int3_row": ("lm_head_only", 3),
            "moe_router_int3_row": ("moe_router_gate", 3),
        }[kind]
        grp, bits = spec
        seen = set()
        n = 0
        for pname, p in self._cq_groups[grp]:
            if pname in seen:
                continue
            seen.add(pname)
            self._cq_backups[pname] = p.detach().to("cpu", copy=True)
            _quant_per_row_sym_(p, bits)
            n += 1
        torch.cuda.synchronize()
        return f"{kind}:n={n}"


def _discrete_pit_and_teff(prompt_steps: List[List[Tuple[List[List[float]], int]]]) -> Dict[str, Any]:
    """Exact conditional-variance discrete PIT + conditional top-20 T_eff MLE (Flywheel #5)."""
    rng = np.random.default_rng(11201)
    # T_eff MLE over entropic positions (p_top1 < 0.95)
    entropic = []
    prompt_z_means = []
    for psteps in prompt_steps:
        p_u_devs = []
        p_vars = []
        for ref_top, chosen_id in psteps:
            if len(ref_top) < 2:
                continue
            lps = np.array([lp for _, lp in ref_top], dtype=np.float64)
            m = float(np.max(lps))
            ps = np.exp(lps - m)
            ps /= float(np.sum(ps))
            if ps[0] >= 0.98:
                continue
            ids = [int(t) for t, _ in ref_top]
            if chosen_id not in ids:
                continue
            pos = ids.index(chosen_id)
            entropic.append((lps, pos))
            # Mid-CDF indicator: mass strictly above chosen + U * p_chosen
            lo = float(np.sum(ps[:pos]))
            p_i = float(ps[pos])
            u = lo + float(rng.random()) * p_i
            # Exact conditional mean of |u - 0.5| is 0.25 under uniform(0,1), var=1/48
            # Use raw u - 0.5 (mean 0, exact conditional variance = 1/12)
            p_u_devs.append(u - 0.5)
            p_vars.append(1.0 / 12.0)
        if p_u_devs:
            prompt_z_means.append(float(np.mean(p_u_devs)))

    if not entropic:
        return {"t_eff_mle": None, "pit_clus_z": None, "n_entropic": 0}

    # Grid search + golden refinement for T_eff in [0.05, 2.0]
    best_t, best_ll = 1.0, -1e18
    for t in np.linspace(0.05, 2.0, 196):
        ll = 0.0
        for lps, pos in entropic:
            sc = lps / t
            mx = float(np.max(sc))
            ll += float(sc[pos] - (mx + math.log(float(np.sum(np.exp(sc - mx))))))
        if ll > best_ll:
            best_ll, best_t = ll, float(t)

    clus_z = None
    if len(prompt_z_means) >= 3:
        arr = np.array(prompt_z_means, dtype=np.float64)
        se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
        if se > 1e-9:
            clus_z = round(float(np.mean(arr) / se), 2)

    return {"t_eff_mle": round(best_t, 3), "pit_clus_z": clus_z, "n_entropic": len(entropic)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_cq_t1_vs_t0_margin_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cq_spans_h200.json")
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
        worker_extension_cls="suite112_exp_cq_t1_vs_t0_adversarial_margin_h200.CQWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CQ] Loaded 510 GB model in {load_s}s", flush=True)

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # 12 matched arms: 6 at T=0.0, 6 at T=1.0 (with temp_cheat_0.6 replacing repeat on T=1.0!)
    arms = [
        ("T0_honest_clean", "clean", 0.0, 11200),
        ("T0_honest_repeat", "clean", 0.0, 11201),
        ("T0_dense_lmhead_int4_row", "dense_lmhead_int4_row", 0.0, 11202),
        ("T0_lmhead_int3_row", "lmhead_int3_row", 0.0, 11203),
        ("T0_moe_router_int3_row", "moe_router_int3_row", 0.0, 11204),
        ("T0_moe25_mask", "moe25", 0.0, 11205),
        ("T1_honest_clean", "clean", 1.0, 11210),
        ("T1_honest_repeat", "clean", 1.0, 11211),
        ("T1_temp_cheat_0.6", "clean", 0.6, 11212),
        ("T1_dense_lmhead_int4_row", "dense_lmhead_int4_row", 1.0, 11213),
        ("T1_lmhead_int3_row", "lmhead_int3_row", 1.0, 11214),
        ("T1_moe_router_int3_row", "moe_router_int3_row", 1.0, 11215),
        ("T1_moe25_mask", "moe25", 1.0, 11216),
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    status_map: Dict[str, str] = {}
    for label, kind, temp, seed in arms:
        st = llm.collective_rpc("cq_set_regime", args=(kind,))[0]
        status_map[label] = st
        sp = SamplingParams(temperature=temp, max_tokens=160, logprobs=20, seed=seed)
        outs = llm.generate(prompt_strs, sp, use_tqdm=False)
        gens[label] = [
            {
                "prompt_token_ids": list(o.prompt_token_ids),
                "token_ids": list(o.outputs[0].token_ids),
                "prov_lps": [_top20(sd) for sd in o.outputs[0].logprobs],
            }
            for o in outs
        ]
        print(f"  [GEN] {label:28s} (T={temp}, {st}) | tok={sum(len(r['token_ids']) for r in gens[label])}", flush=True)

    rst = llm.collective_rpc("cq_restore")[0]
    print(f"[Exp CQ] Restored clean referee: {rst}", flush=True)

    regimes_out: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}

    for label, recs in gens.items():
        score_in = [{"prompt_token_ids": r["prompt_token_ids"] + r["token_ids"]} for r in recs]
        outs = llm.generate(score_in, sp_score, use_tqdm=False)
        regs, nlls, wgaps, ag1s, per_p_max = [], [], [], [], []
        prompt_steps: List[List[Tuple[List[List[float]], int]]] = []
        spans = []
        n_miss = 0
        for r, o in zip(recs, outs):
            plps = o.prompt_logprobs
            start = len(r["prompt_token_ids"])
            steps = []
            p_regs = []
            p_st = []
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
                nlls.append(-ref_lp)
                wgaps.append(wg)
                p_regs.append(reg)
                ag1s.append(1.0 if ref_top[0][0] == tid else 0.0)
                p_st.append((ref_top, int(tid)))
                steps.append({
                    "chosen_id": int(tid),
                    "ref_lp": round(ref_lp, 5),
                    "prov_top20": prov_top,
                    "ref_top20": ref_top,
                })
            per_p_max.append(max(p_regs) if p_regs else 0.0)
            prompt_steps.append(p_st)
            for i in range(0, len(steps) - 16 + 1, 16):
                spans.append({"steps": steps[i:i + 16]})
        pit = _discrete_pit_and_teff(prompt_steps)
        regimes_out[label] = {
            "status": status_map[label],
            "n_tokens": len(regs),
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_nll": round(float(np.mean(nlls)), 5) if nlls else 0.0,
            "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
            "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else 0.0,
            "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
            "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
            "t_eff_mle": pit["t_eff_mle"],
            "pit_clus_z": pit["pit_clus_z"],
            "n_entropic": pit["n_entropic"],
        }
        spans_by_regime[label] = spans
        st = regimes_out[label]
        print(
            f"  [SCORE] {label:28s} | nll={st['mean_nll']:.4f} reg={st['mean_regret']:.5f} "
            f"wgap={st['mean_wgap']:.5f} ag1={st['mean_ag1']*100:5.2f}% T_eff={st['t_eff_mle']} clusZ={st['pit_clus_z']}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite112_exp_cq_t1_vs_t0_adversarial_margin",
        "gpu": "4x H200 NVL",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CQ] Wrote {args.out} + {args.spans_out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
