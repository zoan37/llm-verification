#!/usr/bin/env python3
"""
Suite 123 — Exp DP: First-Index Prefix-Width Sweep ([P, half)) & 32k / 64k Ultra-Long Context
DSA Scaling (executed on 4x NVIDIA H200 NVL SM90 TP4).

Part A — First-Index Prefix-Width Sweep at 14.0k:
  Sweeps preserved prefix width P in {0, 1, 2, 4, 16} while evicting [P, half) across all 8 DSA
  sparse-attention layers (note: compressed layers L<20 use cr=2, so index 0 spans tokens 0..1 and
  kp=1 vs kp=2 both map to kp_eff=1 on those layers). Executed in default thinking mode (max_tokens=160).

Part B — Ultra-Long Context 32k & 64k Clean vs 50% Strided DSA Eviction:
  Tests 4-needle dossiers scaled to ~32k (6 prompts = 24 needles) and ~64k (4 prompts = 16 needles)
  tokens (`max_model_len=72000`). Measures needle recall, mean regret, top-20 floor wgap, greedy ag@1,
  and saves 16x20 spans for zero-shot `Axial2D v2` 80-stream bootstrap evaluation.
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

from suite114_exp_cy_dsa_indexer_longctx_h200 import _top20, _wgap_full


def _install_dsa_hooks_worker(worker: Any) -> Dict[str, Any]:
    model = worker.model_runner.model
    st = getattr(worker, "_dp_state", None)
    if st is None:
        st = {"installed": False, "mode": "clean", "keep_n": 0, "half_limit": 7000, "calls": 0, "n_layers": 0}
        worker._dp_state = st
    if st["installed"]:
        return {"already_installed": True, "n_layers": st["n_layers"]}

    n_hooked = 0
    for name, mod in model.named_modules():
        if not name.endswith(".indexer_op"):
            continue
        parts = name.split(".")
        li = next((int(x) for x in parts if x.isdigit()), -1)
        if li < 0 or li >= 40:
            continue
        cr = 2 if (2 <= li < 20) else 1

        def _make_hook(layer_idx: int, comp_r: int):
            def _hook(_m: Any, _inp: Any, out: Any) -> Any:
                st["calls"] += 1
                t = out[0] if isinstance(out, tuple) else out
                if not isinstance(t, torch.Tensor) or t.ndim != 2:
                    return out
                mode = st["mode"]
                if mode == "clean":
                    return out
                with torch.no_grad():
                    if mode == "stride_50pct":
                        t[:, 1::2] = -1
                    elif mode == "evict_prefix_keep":
                        kp = int(st["keep_n"])
                        # Note: for compressed layers (cr=2), token 0 is still index 0;
                        # keep_n=0 drops BOS; keep_n=1 preserves index 0 (BOS); keep_n=k preserves [0..k-1]
                        kp_eff = kp if kp <= 1 else max(1, (kp + comp_r - 1) // comp_r)
                        cutoff = int(st["half_limit"]) // comp_r
                        t.masked_fill_((t >= kp_eff) & (t < cutoff), -1)
                return out
            return _hook

        mod.register_forward_hook(_make_hook(li, cr))
        n_hooked += 1

    st["installed"] = True
    st["n_layers"] = n_hooked
    return {"installed": True, "n_layers": n_hooked}


def _set_dsa_mode_worker(worker: Any, mode: str, keep_n: int = 0, half_limit: int = 7000) -> Dict[str, Any]:
    st = worker._dp_state
    st["mode"] = mode
    st["keep_n"] = int(keep_n)
    st["half_limit"] = int(half_limit)
    st["calls"] = 0
    return {"mode": mode, "keep_n": keep_n, "half_limit": half_limit}


def _get_dsa_stats_worker(worker: Any) -> Dict[str, Any]:
    st = worker._dp_state
    return {"calls": int(st["calls"]), "n_layers": int(st["n_layers"])}


def _make_needle_dossiers(tok: Any, n_prompts: int, filler_repeats: int) -> List[Dict[str, Any]]:
    """Build n_prompts multi-needle dossiers with 4 needles distributed at 12%, 37%, 62%, 87% depth."""
    filler_para = (
        "Distributed storage nodes maintain replicated write-ahead logs with periodic compaction checkpoints "
        "and CRC32C frame verification across heterogeneous NVMe namespaces; background scrubbers verify "
        "epoch metadata monotonicity and rebalance cold extents whenever rack utilization diverges. "
    )
    items = []
    for i in range(n_prompts):
        n1 = f"ALPHA-{7100 + i * 13}"
        n2 = f"BRAVO-{4200 + i * 17}"
        n3 = f"CHARLIE-{8300 + i * 19}"
        n4 = f"DELTA-{5400 + i * 23}"
        q = filler_repeats // 4
        chunks = [
            filler_para * q,
            f"\n[VAULT RECORD 1: code={n1}]\n",
            filler_para * q,
            f"\n[VAULT RECORD 2: code={n2}]\n",
            filler_para * q,
            f"\n[VAULT RECORD 3: code={n3}]\n",
            filler_para * q,
            f"\n[VAULT RECORD 4: code={n4}]\n",
            filler_para * max(4, q // 4),
        ]
        body = "".join(chunks)
        user_msg = (
            f"{body}\n\n"
            "List all four VAULT RECORD codes (RECORD 1 through RECORD 4) verbatim in order, "
            "then briefly summarize the distributed storage log verification procedure in 3 sentences."
        )
        txt = tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)
        pids = tok.encode(txt, add_special_tokens=False)
        items.append({"prompt_ids": pids, "needles": [n1, n2, n3, n4]})
    return items


def _generate_and_grade(llm: LLM, items: List[Dict[str, Any]], max_tokens: int = 160) -> List[Dict[str, Any]]:
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=20)
    outs = llm.generate([{"prompt_token_ids": it["prompt_ids"]} for it in items], sp, use_tqdm=False)
    recs = []
    for it, o in zip(items, outs):
        out0 = o.outputs[0]
        hits = [1 if nd in out0.text else 0 for nd in it["needles"]]
        recs.append({
            "prompt_ids": it["prompt_ids"],
            "gen_ids": list(out0.token_ids),
            "gen_top20": [_top20(step) for step in (out0.logprobs or [])],
            "text": out0.text,
            "needle_hits": sum(hits),
            "first_half_hits": sum(hits[:2]),
            "second_half_hits": sum(hits[2:]),
            "needle_total": len(hits),
        })
    return recs


def _score_against_clean(llm: LLM, recs: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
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
        "mean_prompt_tokens": round(float(np.mean([len(r["prompt_ids"]) for r in recs])), 1),
        "needle_hits": sum(r["needle_hits"] for r in recs),
        "needle_total": sum(r["needle_total"] for r in recs),
        "first_half_hits": sum(r["first_half_hits"] for r in recs),
        "second_half_hits": sum(r["second_half_hits"] for r in recs),
        "n_tokens": len(regs),
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs)) if regs else 0.0, 5),
        "mean_wgap_full": round(float(np.mean(wgaps)) if wgaps else 0.0, 5),
        "mean_ag1": round(float(np.mean(ag1s)) if ag1s else 0.0, 4),
        "sample_text_0": recs[0]["text"][:220] if recs else "",
    }
    return summary, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--gpu-label", default="2x NVIDIA B200 (SM100 TP2)")
    ap.add_argument("--out", type=Path, default=Path("/workspace/exp_dp_bos_exact_and_64k_dsa_b200.json"))
    ap.add_argument("--spans-out", type=Path, default=Path("/workspace/exp_dp_spans_b200.json"))
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    items_14k = _make_needle_dossiers(tok, n_prompts=8, filler_repeats=260)   # ~13.5k-14.0k tokens (32 needles)
    items_32k = _make_needle_dossiers(tok, n_prompts=6, filler_repeats=620)   # ~32k tokens (24 needles)
    items_64k = _make_needle_dossiers(tok, n_prompts=4, filler_repeats=1220)  # ~63k tokens (16 needles)
    print(
        f"PROMPT_LENS: 14k={len(items_14k[0]['prompt_ids'])}, "
        f"32k={len(items_32k[0]['prompt_ids'])}, 64k={len(items_64k[0]['prompt_ids'])}",
        flush=True,
    )
    half_14k = len(items_14k[0]["prompt_ids"]) // 2

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        max_model_len=72000,
        max_num_seqs=4,
        gpu_memory_utilization=0.92,
        enforce_eager=True,
    )

    inst = llm.collective_rpc(_install_dsa_hooks_worker)
    print("DSA_HOOK_INSTALL:", inst, flush=True)
    assert all(r.get("n_layers", 0) == 8 for r in inst), f"Expected 8 DSA layers hooked: {inst}"

    all_recs: Dict[str, List[Dict[str, Any]]] = {}
    calls_map: Dict[str, List[int]] = {}

    # Part A: Exact BOS width sweep at 14k (P = 0, 1, 2, 4, 16)
    part_a_specs = [
        ("clean_14k", ("clean", 0, half_14k), items_14k),
        ("dsa_evict_drop_all_0", ("evict_prefix_keep", 0, half_14k), items_14k),
        ("dsa_evict_keep_bos_1", ("evict_prefix_keep", 1, half_14k), items_14k),
        ("dsa_evict_keep_2", ("evict_prefix_keep", 2, half_14k), items_14k),
        ("dsa_evict_keep_4", ("evict_prefix_keep", 4, half_14k), items_14k),
        ("dsa_evict_keep_16", ("evict_prefix_keep", 16, half_14k), items_14k),
        # Part B: 32k & 64k ultra-long context clean vs 50% strided DSA
        ("ctx_32k_clean", ("clean", 0, 0), items_32k),
        ("ctx_32k_dsa_stride_50pct", ("stride_50pct", 0, 0), items_32k),
        ("ctx_64k_clean", ("clean", 0, 0), items_64k),
        ("ctx_64k_dsa_stride_50pct", ("stride_50pct", 0, 0), items_64k),
    ]

    for rname, rpc_args, items in part_a_specs:
        llm.collective_rpc(_set_dsa_mode_worker, args=rpc_args)
        recs = _generate_and_grade(llm, items, max_tokens=160)
        st = llm.collective_rpc(_get_dsa_stats_worker)
        calls = [r["calls"] for r in st]
        assert all(c > 0 for c in calls), f"Zero hook calls on {rname}: {calls}"
        all_recs[rname] = recs
        calls_map[rname] = calls
        nd = sum(r["needle_hits"] for r in recs)
        tot = sum(r["needle_total"] for r in recs)
        print(f"GENERATED {rname:26s} needles={nd}/{tot} calls={calls}", flush=True)

    # Restore clean mode and score EVERY regime against clean ground-truth logits
    llm.collective_rpc(_set_dsa_mode_worker, args=("clean", 0, 0))
    regimes_out: Dict[str, Any] = {}
    spans_out: Dict[str, List[Dict[str, Any]]] = {}
    for rname, recs in all_recs.items():
        summ, sps = _score_against_clean(llm, recs)
        summ["hook_calls_per_rank"] = calls_map[rname]
        regimes_out[rname] = summ
        spans_out[rname] = sps
        print(
            f"SCORED {rname:26s} ptok={summ['mean_prompt_tokens']:7.1f} nd={summ['needle_hits']:2d}/{summ['needle_total']:2d} "
            f"reg={summ['mean_regret']:.5f} wgap={summ['mean_wgap_full']:.5f} ag1={summ['mean_ag1']:.4f}",
            flush=True,
        )

    result = {
        "experiment": "suite123_exp_dp_bos_exact_and_64k_dsa",
        "gpu": args.gpu_label,
        "elapsed_s": round(time.time() - t0, 1),
        "half_14k_cutoff_pos": half_14k,
        "hook_install_per_rank": inst,
        "regimes": regimes_out,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.spans_out.write_text(json.dumps({"experiment": result["experiment"], "regimes": spans_out}) + "\n", encoding="utf-8")
    print(f"DONE Exp DP in {result['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
