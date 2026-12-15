#!/usr/bin/env python3
"""
Suite 122 — Exp DN: Empirical 384-Expert Utilization Anatomy & Shadow MoE Pruning (Cold vs Random vs Hot,
No-Renorm Shortcut, Early vs Deep Top-K) on 510 GB DeepSeek-V4.1-Flash-1214 (2x NVIDIA B200 SM100).

Hooks `mod.router.select_experts` across all 40 MoE layers (`num_experts_per_tok=6`, `n_routed_experts=384`)
on both TP2 ranks (verifying per-rank hook execution counts and exact clean identity):
  1. `clean_k6`: Unmodified baseline (top_k=6) + empirical 40x384 expert utilization histogram & Gini
  2. `moe_cold_prune_12pct`: Mask empirical coldest 48/384 (12.5%) experts per layer in router_logits
  3. `moe_cold_prune_25pct`: Mask empirical coldest 96/384 (25.0%) experts per layer in router_logits
  4. `moe_cold_prune_50pct`: Mask empirical coldest 192/384 (50.0%) experts per layer in router_logits
  5. `moe_random_prune_12pct`: Mask deterministic random 48/384 (12.5%) experts per layer (vs cold 12.5%!)
  6. `moe_hot_prune_5pct`: Mask empirical HOTTEST 19/384 (5.0%) experts per layer (hot-vs-cold contrast!)
  7. `moe_no_renorm_k5`: Drop weakest 1 of 6 selected experts WITHOUT weight renormalization
  8. `moe_k3_early_only`: Drop top_k 6->3 (renormalized) on early half L00..19 only
  9. `moe_k3_deep_only`: Drop top_k 6->3 (renormalized) on deep half L20..39 only

Scores every regime against clean 2x B200 ground-truth logits and saves 16x20 spans for zero-shot
`Axial2D v2` 80-stream bootstrap evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite111_exp_cn_real_weight_quant_calibration_h200 import PROMPTS
from suite114_exp_cy_dsa_indexer_longctx_h200 import _top20, _wgap_full


def _install_moe_hooks_worker(worker: Any) -> Dict[str, Any]:
    model = worker.model_runner.model
    st = getattr(worker, "_dn_state", None)
    if st is None:
        st = {"installed": False, "mode": "clean", "drop_k": 0, "renorm": True, "layer_lo": 0, "layer_hi": 40, "mask_indices": {}, "record_hist": False, "hist": {}, "calls": 0, "n_layers": 0}
        worker._dn_state = st
    if st["installed"]:
        return {"already_installed": True, "n_layers": st["n_layers"]}

    n_hooked = 0
    seen_routers: set[int] = set()
    for name, mod in model.named_modules():
        parts = name.split(".")
        li = next((int(p) for p in parts if p.isdigit()), -1)
        if not (0 <= li < 40):
            continue
        router = getattr(mod, "router", None)
        if router is None or not hasattr(router, "select_experts") or id(router) in seen_routers:
            continue
        seen_routers.add(id(router))
        orig_select = router.select_experts

        def _make_wrapped(layer_idx: int, fn: Any):
            def _wrapped_select(*args: Any, **kwargs: Any):
                st["calls"] += 1
                mode = st["mode"]
                if mode == "mask_experts" and st["layer_lo"] <= layer_idx < st["layer_hi"]:
                    m_idx = st["mask_indices"].get(layer_idx)
                    if m_idx is not None:
                        if "router_logits" in kwargs and isinstance(kwargs["router_logits"], torch.Tensor):
                            rl = kwargs["router_logits"].clone()
                            rl.index_fill_(-1, m_idx.to(rl.device), -1e4)
                            kwargs = dict(kwargs)
                            kwargs["router_logits"] = rl
                        elif len(args) >= 2 and isinstance(args[1], torch.Tensor):
                            rl = args[1].clone()
                            rl.index_fill_(-1, m_idx.to(rl.device), -1e4)
                            args = (args[0], rl) + args[2:]

                res = fn(*args, **kwargs)
                if not isinstance(res, tuple) or len(res) < 2:
                    return res
                topk_weights, topk_ids = res[0], res[1]

                if st["record_hist"] and isinstance(topk_ids, torch.Tensor):
                    ids_flat = topk_ids.reshape(-1)
                    valid = ids_flat[(ids_flat >= 0) & (ids_flat < 384)]
                    if valid.numel() > 0:
                        bc = torch.bincount(valid.to(torch.int64), minlength=384).cpu()
                        if layer_idx not in st["hist"]:
                            st["hist"][layer_idx] = bc
                        else:
                            st["hist"][layer_idx] += bc

                if mode == "drop_k" and st["drop_k"] > 0 and st["layer_lo"] <= layer_idx < st["layer_hi"]:
                    if isinstance(topk_weights, torch.Tensor) and topk_weights.ndim == 2:
                        k_cur = topk_weights.shape[-1]
                        dk = min(int(st["drop_k"]), k_cur - 1)
                        w = topk_weights.float().clone()
                        orig_sum = w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        _, sort_idx = torch.sort(w, dim=-1, descending=False)
                        w.scatter_(1, sort_idx[:, :dk], 0.0)
                        if st["renorm"]:
                            new_sum = w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                            w = w * (orig_sum / new_sum)
                        topk_weights = w.to(topk_weights.dtype)
                        return (topk_weights, topk_ids) + res[2:]
                return res
            return _wrapped_select

        router.select_experts = _make_wrapped(li, orig_select)
        n_hooked += 1

    st["installed"] = True
    st["n_layers"] = n_hooked
    return {"installed": True, "n_layers": n_hooked}


def _set_moe_mode_worker(
    worker: Any,
    mode: str,
    drop_k: int = 0,
    renorm: bool = True,
    layer_lo: int = 0,
    layer_hi: int = 40,
    record_hist: bool = False,
    mask_map: Dict[int, List[int]] | None = None,
) -> Dict[str, Any]:
    st = worker._dn_state
    st["mode"] = mode
    st["drop_k"] = int(drop_k)
    st["renorm"] = bool(renorm)
    st["layer_lo"] = int(layer_lo)
    st["layer_hi"] = int(layer_hi)
    st["record_hist"] = bool(record_hist)
    st["calls"] = 0
    if record_hist:
        st["hist"] = {}
    if mask_map is not None:
        st["mask_indices"] = {int(k): torch.tensor(v, dtype=torch.long) for k, v in mask_map.items()}
    else:
        st["mask_indices"] = {}
    return {"mode": mode, "drop_k": drop_k, "renorm": renorm, "n_masked_layers": len(st["mask_indices"])}


def _get_moe_stats_worker(worker: Any, return_hist: bool = False) -> Dict[str, Any]:
    st = worker._dn_state
    out: Dict[str, Any] = {"calls": int(st["calls"]), "n_layers": int(st["n_layers"])}
    if return_hist:
        out["hist"] = {str(k): v.tolist() for k, v in st["hist"].items()}
    return out


def _gini(counts: np.ndarray) -> float:
    x = np.sort(counts.astype(np.float64))
    n = len(x)
    s = x.sum()
    if n == 0 or s <= 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * s)) - (n + 1.0) / n)


def _generate_batch(llm: LLM, prompt_ids: List[List[int]], max_tokens: int = 192) -> List[Dict[str, Any]]:
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=20)
    outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids], sp, use_tqdm=False)
    recs = []
    for p, o in zip(prompt_ids, outs):
        out0 = o.outputs[0]
        recs.append({
            "prompt_ids": p,
            "gen_ids": list(out0.token_ids),
            "gen_top20": [_top20(step) for step in (out0.logprobs or [])],
            "text": out0.text,
        })
    return recs


def _score_against_ref(llm: LLM, recs: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    full_seqs = [r["prompt_ids"] + r["gen_ids"] for r in recs]
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": s} for s in full_seqs], sp, use_tqdm=False)
    regs, wgaps, ag1s = [], [], []
    spans: List[Dict[str, Any]] = []
    for ri, (r, o) in enumerate(zip(recs, outs)):
        plen = len(r["prompt_ids"])
        plps = o.prompt_logprobs or []
        r_top_list = []
        r_regs = []
        for t, tid in enumerate(r["gen_ids"]):
            pos = plen + t
            if pos >= len(plps) or plps[pos] is None:
                continue
            rt = _top20(plps[pos])
            if not rt or tid not in rt:
                continue
            top1_id, top1_lp = max(rt.items(), key=lambda kv: kv[1])
            reg = max(0.0, top1_lp - rt[tid])
            regs.append(reg)
            r_regs.append(reg)
            ag1s.append(1.0 if tid == top1_id else 0.0)
            wt = r["gen_top20"][t] if t < len(r["gen_top20"]) else {}
            if wt:
                wgaps.append(_wgap_full(wt, rt))
            r_top_list.append((tid, wt, rt))
        for s0 in range(0, len(r_top_list) - 15, 16):
            chunk = r_top_list[s0 : s0 + 16]
            spans.append({
                "prompt_idx": ri,
                "token_ids": [c[0] for c in chunk],
                "worker_top20": [{str(k): round(v, 5) for k, v in c[1].items()} for c in chunk],
                "ref_top20": [{str(k): round(v, 5) for k, v in c[2].items()} for c in chunk],
                "mean_regret": float(np.mean(r_regs[s0 : s0 + 16])) if r_regs[s0 : s0 + 16] else 0.0,
            })
    summary = {
        "n_prompts": len(recs),
        "n_tokens": len(regs),
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs)) if regs else 0.0, 5),
        "p95_regret": round(float(np.percentile(regs, 95)) if regs else 0.0, 5),
        "mean_wgap_full": round(float(np.mean(wgaps)) if wgaps else 0.0, 5),
        "mean_ag1": round(float(np.mean(ag1s)) if ag1s else 0.0, 4),
    }
    return summary, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--gpu-label", default="2x NVIDIA B200 (SM100 TP2)")
    ap.add_argument("--out", type=Path, default=Path("/workspace/exp_dn_shadow_moe_pruning_b200.json"))
    ap.add_argument("--spans-out", type=Path, default=Path("/workspace/exp_dn_spans_b200.json"))
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_ids: List[List[int]] = []
    for p in PROMPTS[:16]:
        txt = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        prompt_ids.append(tok.encode(txt, add_special_tokens=False))

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
    )

    inst = llm.collective_rpc(_install_moe_hooks_worker)
    print("HOOK_INSTALL:", inst, flush=True)
    assert all(r.get("n_layers", 0) >= 38 for r in inst), f"Expected >=38 MoE layers hooked: {inst}"

    # 1. Clean baseline + empirical 40x384 expert routing histogram
    llm.collective_rpc(_set_moe_mode_worker, args=("clean", 0, True, 0, 40, True, None))
    clean_recs = _generate_batch(llm, prompt_ids, max_tokens=192)
    hist_res = llm.collective_rpc(_get_moe_stats_worker, args=(True,))
    print("CLEAN_CALLS:", [r["calls"] for r in hist_res], flush=True)
    assert all(r["calls"] > 0 for r in hist_res), f"Hook did not execute on all ranks: {hist_res}"

    hist_r0 = {int(k): np.array(v, dtype=np.int64) for k, v in hist_res[0]["hist"].items()}
    rng = np.random.RandomState(42)
    cold_12_map: Dict[int, List[int]] = {}
    cold_25_map: Dict[int, List[int]] = {}
    cold_50_map: Dict[int, List[int]] = {}
    rand_12_map: Dict[int, List[int]] = {}
    hot_05_map: Dict[int, List[int]] = {}
    ginis, zero_cnts, top5_shares, bot25_shares = [], [], [], []
    for li, arr in sorted(hist_r0.items()):
        order = np.argsort(arr)  # coldest first
        tot = float(max(1, arr.sum()))
        cold_12_map[li] = [int(x) for x in order[:48]]
        cold_25_map[li] = [int(x) for x in order[:96]]
        cold_50_map[li] = [int(x) for x in order[:192]]
        rand_12_map[li] = [int(x) for x in rng.choice(384, size=48, replace=False)]
        hot_05_map[li] = [int(x) for x in order[-19:]]
        ginis.append(_gini(arr))
        zero_cnts.append(int(np.sum(arr == 0)))
        top5_shares.append(float(arr[order[-19:]].sum()) / tot)
        bot25_shares.append(float(arr[order[:96]].sum()) / tot)

    hist_summary = {
        "n_routed_layers": len(hist_r0),
        "mean_expert_gini": round(float(np.mean(ginis)), 4),
        "min_expert_gini": round(float(np.min(ginis)), 4),
        "max_expert_gini": round(float(np.max(ginis)), 4),
        "mean_unused_experts_of_384": round(float(np.mean(zero_cnts)), 2),
        "mean_top5pct_traffic_share": round(float(np.mean(top5_shares)), 4),
        "mean_bottom25pct_traffic_share": round(float(np.mean(bot25_shares)), 4),
    }
    print("HIST_SUMMARY:", hist_summary, flush=True)

    regime_specs = [
        ("moe_cold_prune_12pct", ("mask_experts", 0, True, 0, 40, False, cold_12_map)),
        ("moe_cold_prune_25pct", ("mask_experts", 0, True, 0, 40, False, cold_25_map)),
        ("moe_cold_prune_50pct", ("mask_experts", 0, True, 0, 40, False, cold_50_map)),
        ("moe_random_prune_12pct", ("mask_experts", 0, True, 0, 40, False, rand_12_map)),
        ("moe_hot_prune_5pct", ("mask_experts", 0, True, 0, 40, False, hot_05_map)),
        ("moe_no_renorm_k5", ("drop_k", 1, False, 0, 40, False, None)),
        ("moe_k3_early_only", ("drop_k", 3, True, 0, 20, False, None)),
        ("moe_k3_deep_only", ("drop_k", 3, True, 20, 40, False, None)),
    ]

    all_recs: Dict[str, List[Dict[str, Any]]] = {"clean_k6": clean_recs}
    calls_by_regime: Dict[str, List[int]] = {"clean_k6": [r["calls"] for r in hist_res]}

    for rname, rpc_args in regime_specs:
        llm.collective_rpc(_set_moe_mode_worker, args=rpc_args)
        recs = _generate_batch(llm, prompt_ids, max_tokens=192)
        st_after = llm.collective_rpc(_get_moe_stats_worker, args=(False,))
        calls = [r["calls"] for r in st_after]
        assert all(c > 0 for c in calls), f"Zero hook calls on {rname}: {calls}"
        all_recs[rname] = recs
        calls_by_regime[rname] = calls
        print(f"GENERATED {rname:26s} calls={calls}", flush=True)

    # Restore strictly clean mode and score EVERY regime against clean ground-truth logits
    llm.collective_rpc(_set_moe_mode_worker, args=("clean", 0, True, 0, 40, False, None))
    regimes_out: Dict[str, Any] = {}
    spans_out: Dict[str, List[Dict[str, Any]]] = {}
    for rname, recs in all_recs.items():
        summ, sps = _score_against_ref(llm, recs)
        summ["hook_calls_per_rank"] = calls_by_regime[rname]
        regimes_out[rname] = summ
        spans_out[rname] = sps
        print(f"SCORED {rname:26s} reg={summ['mean_regret']:.5f} wgap={summ['mean_wgap_full']:.5f} ag1={summ['mean_ag1']:.4f}", flush=True)

    result = {
        "experiment": "suite122_exp_dn_shadow_moe_pruning",
        "gpu": args.gpu_label,
        "elapsed_s": round(time.time() - t0, 1),
        "hook_install_per_rank": inst,
        "empirical_routing_histogram": hist_summary,
        "regimes": regimes_out,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.spans_out.write_text(json.dumps({"experiment": result["experiment"], "regimes": spans_out}) + "\n", encoding="utf-8")
    print(f"DONE Exp DN in {result['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
