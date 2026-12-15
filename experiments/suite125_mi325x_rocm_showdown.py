#!/usr/bin/env python3
"""Suite 125B: Native AMD Instinct MI325X (gfx942, ROCm 10.0 + vLLM 0.34.0 + AITER) Referee Showdown.

Scores the exact same 160-reply Suite 125 cold live corpus (20 unseen prompts x 8 OpenRouter routes)
with identical tokenization (`apply_chat_template(..., thinking=False)`, `[:180]`) so `total_lp` and
mean regret are 100% directly comparable to our 2x NVIDIA B200 (SM100) `official_fp8kv` referee in
`experiments/results/suite125_featherless_quant_showdown_b200.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def _top20(lp_dict: Any) -> Dict[int, float]:
    if not lp_dict:
        return {}
    out: Dict[int, float] = {}
    for k, v in lp_dict.items():
        val = float(v.logprob) if hasattr(v, "logprob") else float(v)
        if math.isfinite(val) and val > -100.0:
            out[int(k)] = val
    return out


def _lcp_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _score_records(
    llm: LLM, records: List[Dict[str, Any]], sp_score: SamplingParams, batch_sz: int = 16
) -> Dict[str, Dict[str, Any]]:
    sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in records]
    sc_outs = []
    for s in range(0, len(sc_inputs), batch_sz):
        sc_outs.extend(llm.generate(sc_inputs[s : s + batch_sz], sp_score, use_tqdm=False))

    per_item: Dict[str, Dict[str, Any]] = {}
    for r, so in zip(records, sc_outs):
        plen = len(r["prompt_ids"])
        gids = r["gen_ids"]
        ref_plps = so.prompt_logprobs or []
        regs: List[float] = []
        lps: List[float] = []
        ag1 = 0
        n_miss = 0
        for j, tid in enumerate(gids):
            pos = plen + j
            if pos >= len(ref_plps) or ref_plps[pos] is None:
                n_miss += 1
                continue
            rmap = _top20(ref_plps[pos])
            if not rmap:
                n_miss += 1
                continue
            top1_tid, top1_lp = max(rmap.items(), key=lambda kv: kv[1])
            if tid in rmap:
                tok_lp = rmap[tid]
            else:
                tok_lp = min(rmap.values()) - 1.0
                n_miss += 1
            regs.append(max(0.0, top1_lp - tok_lp))
            lps.append(tok_lp)
            if tid == top1_tid:
                ag1 += 1
        key = f"{r['route']}|{r['pid']}"
        per_item[key] = {
            "route": r["route"],
            "pid": r["pid"],
            "n_tok": len(regs),
            "n_miss": n_miss,
            "sum_regret": float(sum(regs)),
            "mean_regret": float(np.mean(regs)) if regs else 0.0,
            "max_regret": float(max(regs)) if regs else 0.0,
            "sum_lp": float(sum(lps)),
            "ag1_hits": ag1,
        }
    return per_item


def _summarize_ref(per_item: Dict[str, Dict[str, Any]], routes: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for r in routes:
        items = [v for v in per_item.values() if v["route"] == r and v["n_tok"] > 0]
        if not items:
            continue
        tot_tok = sum(x["n_tok"] for x in items)
        tot_miss = sum(x["n_miss"] for x in items)
        tot_reg = sum(x["sum_regret"] for x in items)
        tot_lp = sum(x["sum_lp"] for x in items)
        tot_ag1 = sum(x["ag1_hits"] for x in items)
        max_spks = [x["max_regret"] for x in items]
        out[r] = {
            "n_replies": len(items),
            "n_tokens": tot_tok,
            "n_missing": tot_miss,
            "mean_regret": round(tot_reg / max(1, tot_tok), 5),
            "mean_ag1": round(tot_ag1 / max(1, tot_tok), 4),
            "median_max_spike": round(float(np.median(max_spks)) if max_spks else 0.0, 3),
            "max_spike": round(float(max(max_spks)) if max_spks else 0.0, 3),
            "total_lp": round(tot_lp, 3),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pass-name", required=True)
    ap.add_argument("--kv-dtype", default="fp8_ds_mla")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--gpu-mem-util", type=float, default=0.82)
    ap.add_argument("--enforce-eager", action="store_true", default=True)
    ap.add_argument("--no-enforce-eager", dest="enforce_eager", action="store_false")
    ap.add_argument("--quant-config-json", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    corpus = json.loads(Path(args.corpus).read_text())
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts_list = corpus["prompts"]
    prompt_ids_map: Dict[str, List[int]] = {}
    for p in prompts_list:
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": p["text"]}],
            tokenize=False,
            add_generation_prompt=True,
            thinking=False,
        )
        prompt_ids_map[p["pid"]] = tok.encode(p_str, add_special_tokens=False)

    records: List[Dict[str, Any]] = []
    for route in corpus["routes"]:
        for rec in corpus["by_route"][route]:
            if not rec.get("ok"):
                continue
            g_ids = tok.encode(rec.get("content") or "", add_special_tokens=False)[:180]
            if len(g_ids) < 4:
                continue
            records.append(
                {
                    "route": route,
                    "pid": rec["pid"],
                    "content": rec.get("content") or "",
                    "prompt_ids": prompt_ids_map[rec["pid"]],
                    "gen_ids": g_ids,
                }
            )

    kwargs: Dict[str, Any] = dict(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=args.enforce_eager,
        kv_cache_dtype=args.kv_dtype,
        max_model_len=4096,
        max_num_seqs=16,
        gpu_memory_utilization=args.gpu_mem_util,
    )
    if args.quant_config_json:
        kwargs["quantization_config"] = json.loads(args.quant_config_json)

    print(
        f"[{args.pass_name}] Loading {args.model} on {torch.cuda.device_count()}x "
        f"{torch.cuda.get_device_name(0)} (VLLM_ROCM_USE_AITER={os.environ.get('VLLM_ROCM_USE_AITER')}, "
        f"kv={args.kv_dtype}, eager={args.enforce_eager})...",
        flush=True,
    )
    llm = LLM(**kwargs)
    load_s = round(time.time() - t0, 1)
    print(f"[{args.pass_name}] Loaded in {load_s}s; generating 20 local replies...", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    gen_inputs = [{"prompt_token_ids": prompt_ids_map[p["pid"]]} for p in prompts_list]
    g_outs = llm.generate(gen_inputs, sp_gen, use_tqdm=False)

    local_route_name = f"local_{args.pass_name}"
    local_gens: Dict[str, str] = {}
    for p, go in zip(prompts_list, g_outs):
        txt = go.outputs[0].text
        gids = list(go.outputs[0].token_ids)[:180]
        local_gens[p["pid"]] = txt
        if len(gids) >= 4:
            records.append(
                {
                    "route": local_route_name,
                    "pid": p["pid"],
                    "content": txt,
                    "prompt_ids": prompt_ids_map[p["pid"]],
                    "gen_ids": gids,
                }
            )

    print(f"[{args.pass_name}] Scoring {len(records)} replies...", flush=True)
    per_item = _score_records(llm, records, sp_score)
    all_routes = corpus["routes"] + [local_route_name]

    # Mean char LCP between local MI325X greedy replies and each live route
    lcp_vs_live: Dict[str, float] = {}
    for route in corpus["routes"]:
        lcps = []
        for rec in corpus["by_route"][route]:
            if rec.get("ok") and rec["pid"] in local_gens:
                lcps.append(_lcp_chars(local_gens[rec["pid"]], rec.get("content") or ""))
        if lcps:
            lcp_vs_live[route] = round(float(np.mean(lcps)), 1)

    out_obj = {
        "pass_name": args.pass_name,
        "gpu": f"{args.tp}x {torch.cuda.get_device_name(0)}",
        "vllm_rocm_use_aiter": os.environ.get("VLLM_ROCM_USE_AITER"),
        "enforce_eager": args.enforce_eager,
        "local_route_name": local_route_name,
        "model": args.model,
        "kv_cache_dtype": args.kv_dtype,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "by_route": _summarize_ref(per_item, all_routes),
        "lcp_vs_live_chars": lcp_vs_live,
        "per_item": per_item,
        "local_generations": local_gens,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"[{args.pass_name}] DONE in {out_obj['elapsed_s']}s!", flush=True)
    for r, v in out_obj["by_route"].items():
        lcp = lcp_vs_live.get(r, "-")
        print(
            f"  {r:28s}: reg={v['mean_regret']:.5f} ag1={v['mean_ag1']:.4f} "
            f"med_spk={v['median_max_spike']:.3f} max_spk={v['max_spike']:.3f} "
            f"tot_lp={v['total_lp']:.2f} lcp={lcp}",
            flush=True,
        )


if __name__ == "__main__":
    main()
