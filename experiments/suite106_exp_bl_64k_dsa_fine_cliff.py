#!/usr/bin/env python3
"""Suite 106 Exp BL: Fine-Grained 52.9k 4-Needle Multi-Hop Unsorted DSA Buffer Suffix-Masking
Cliff Scan (`topk_indices_buffer[..., k:] = -1`, k: 512 -> 480 -> 448 -> 384 -> 320 -> 256) on 4x H200 NVL.

Pinpoints the phase transition between honest `512` (16/16 needles, 0.00000 regret in Exp BI)
and `256` under unsorted buffer suffix-masking (distinct from score-sorted `config.index_topk`;
see Suite 107 Exp BP for true score-sorted `index_topk`).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from suite106_exp_bi_64k_dsa_multihop import DOCS_SPEC, DSASabotage64kExt, _build_64k_docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    docs = _build_64k_docs(tok)
    mean_ptok = statistics.mean(len(d["prompt_ids"]) for d in docs)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=73728,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        worker_extension_cls="suite106_exp_bi_64k_dsa_multihop.DSASabotage64kExt",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BL] Loaded 510 GB 1214 in {load_s:.1f}s (mean_ptok={mean_ptok:.1f})", flush=True)

    caps = [
        ("honest_dsa_512", 512),
        ("dsa_keep_480", 480),
        ("dsa_keep_448", 448),
        ("dsa_keep_384", 384),
        ("dsa_keep_320", 320),
        ("dsa_keep_256", 256),
    ]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    gens: Dict[str, Tuple[List[List[int]], List[str], int, float]] = {}
    for name, k in caps:
        llm.collective_rpc("set_dsa_keep", args=(k,))
        tg0 = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": d["prompt_ids"]} for d in docs], sp_gen, use_tqdm=False)
        gs = time.perf_counter() - tg0
        info = llm.collective_rpc("clear_dsa")
        fires = sum(int(x["fires"]) for x in info)
        if k < 512 and fires == 0:
            raise RuntimeError(f"DSA cap {name} had 0 fires!")
        gens[name] = ([list(o.outputs[0].token_ids) for o in outs], [o.outputs[0].text for o in outs], fires, gs)
        print(f"  [GEN] {name:16s} | fires={fires:5d} | gen_s={gs:.2f}s", flush=True)

    llm.collective_rpc("set_dsa_keep", args=(512,))
    results: Dict[str, Any] = {}
    print(f"\n{'Regime':16s} | {'Needles':>7s} | {'Sums':>5s} | {'MeanReg':>8s} | {'Ag@1':>6s} | {'MedMax':>6s} | {'MaxSpk':>6s}")
    print("-" * 72)
    for name, k in caps:
        g_ids, g_txts, fires, gs = gens[name]
        outs = llm.generate(
            [{"prompt_token_ids": d["prompt_ids"] + gid} for d, gid in zip(docs, g_ids)],
            sp_score,
            use_tqdm=False,
        )
        needles_ok = sums_ok = ag1_hits = n_tok = 0
        all_regs: List[float] = []
        p_max: List[float] = []
        for d, gid, gtxt, out in zip(docs, g_ids, g_txts, outs):
            needles_ok += sum(1 for _, val in d["pairs"] if str(val) in gtxt)
            sums_ok += 1 if str(d["sum"]) in gtxt else 0
            plps = out.prompt_logprobs
            plen = len(d["prompt_ids"])
            pr = []
            for i, tid in enumerate(gid):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    continue
                mp = plps[pos]
                best_tid, best_lp = max(((int(tk), float(v.logprob)) for tk, v in mp.items()), key=lambda kv: kv[1])
                clp = float(mp[tid].logprob) if tid in mp else best_lp - 10.0
                reg = max(0.0, best_lp - clp)
                all_regs.append(reg); pr.append(reg)
                if tid == best_tid:
                    ag1_hits += 1
                n_tok += 1
            p_max.append(max(pr) if pr else 0.0)
        row = {
            "keep_k": k,
            "fires": fires,
            "gen_s": round(gs, 2),
            "needles_found": f"{needles_ok}/16",
            "exact_sums": f"{sums_ok}/4",
            "n_tokens": n_tok,
            "mean_regret": round(statistics.mean(all_regs), 5) if all_regs else None,
            "mean_ag1": round(ag1_hits / max(n_tok, 1), 4),
            "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
            "max_spike": round(max(p_max), 3) if p_max else 0.0,
        }
        results[name] = row
        print(
            f"{name:16s} | {row['needles_found']:>7s} | {row['exact_sums']:>5s} | "
            f"{row['mean_regret']:8.5f} | {row['mean_ag1']*100:5.1f}% | "
            f"{row['median_max_spike']:6.2f} | {row['max_spike']:6.2f}",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite106_exp_bl_64k_dsa_fine_cliff",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "mean_prompt_tokens": round(mean_ptok, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": results,
    }, indent=2))
    print(f"\n[Exp BL] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
