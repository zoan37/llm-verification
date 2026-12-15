#!/usr/bin/env python3
"""Suite 107 Exp BP: True Score-Sorted `config.index_topk` Phase-Transition Curve
(`512 -> 384 -> 256 -> 128 -> 64 -> 32`) on 52.9k-Token 4-Needle Multi-Hop Synthesis (4x H200 NVL).

Directly complements Suite 106 Exps BI/BL (which masked the unsorted `topk_indices_buffer` suffix
`buf[..., k:] = -1`) by setting genuine `hf_overrides={"index_topk": k}` inside isolated vLLM
subprocesses so the Lightning Indexer selects the true top-k highest-scoring KV entries at every
attention layer. All 6 regimes are scored at the end by the clean full `index_topk=512` referee.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


DOCS_SPEC = [
    ("bi0_grid",   [("Alpha", 137), ("Beta", 284), ("Gamma", 419), ("Delta", 562)], 1402),
    ("bi1_vault",  [("North", 215), ("East", 348), ("South", 173), ("West", 491)], 1227),
    ("bi2_orbit",  [("Beacon-1", 312), ("Beacon-2", 189), ("Beacon-3", 446), ("Beacon-4", 275)], 1222),
    ("bi3_ledger", [("Batch-A", 428), ("Batch-B", 164), ("Batch-C", 357), ("Batch-D", 239)], 1188),
]


def _filler(idx: int) -> str:
    return (
        f"[Telemetry {idx:04d}] Subsystem monitor node {idx % 89:02d} verified nominal pressure "
        f"{1010 + (idx % 17)}.{(idx * 3) % 10} hPa, bus voltage 48.{(idx % 9)} V, thermal margin "
        f"+{12 + (idx % 8)} C, and periodic checksum validation OK across redundant optical links.\n"
    )


def _build_53k_docs(tok: Any) -> List[Dict[str, Any]]:
    n_lines = 1100
    depths = [0.15, 0.40, 0.65, 0.85]
    docs = []
    for doc_id, pairs, total in DOCS_SPEC:
        ins_map = {int(n_lines * d): (k, v) for d, (k, v) in zip(depths, pairs)}
        chunks = []
        for i in range(n_lines):
            if i in ins_map:
                k, v = ins_map[i]
                chunks.append(f"\n[CRITICAL AUDIT VALUE] Sector {k} recorded exact allocation count = {v}.\n")
            chunks.append(_filler(i))
        names = ", ".join(k for k, _ in pairs)
        q = (
            f"List the exact allocation counts recorded for {names}, and then compute their exact sum. "
            f"Keep the answer concise and end with `SUM = <integer>`."
        )
        body = "".join(chunks) + f"\n\nQuestion: {q}"
        s = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True, thinking=False)
        ids = tok.encode(s, add_special_tokens=False)
        docs.append({"id": doc_id, "prompt_ids": ids, "pairs": pairs, "sum": total})
    return docs


def _run_gen_worker(args: argparse.Namespace, k: int, cache_file: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    docs = _build_53k_docs(tok)
    prompts_in = [{"prompt_token_ids": d["prompt_ids"]} for d in docs]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    tb = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=73728,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=False,
        enforce_eager=True,
        hf_overrides={"index_topk": k},
    )
    tg = time.perf_counter()
    outs = llm.generate(prompts_in, sp_gen, use_tqdm=False)
    gen_s = time.perf_counter() - tg
    rec = {
        "index_topk": k,
        "load_s": round(tg - tb, 1),
        "gen_s": round(gen_s, 2),
        "g_ids": [list(o.outputs[0].token_ids) for o in outs],
        "g_txts": [o.outputs[0].text for o in outs],
    }
    cache_file.write_text(json.dumps(rec))
    print(f"  [GEN true index_topk={k:3d}] load={tg-tb:.1f}s gen={gen_s:.2f}s", flush=True)


def _run_score_all(args: argparse.Namespace, cache_dir: Path, ks: List[int]) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    docs = _build_53k_docs(tok)
    mean_ptok = statistics.mean(len(d["prompt_ids"]) for d in docs)
    prompts_in = [{"prompt_token_ids": d["prompt_ids"]} for d in docs]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    tb = time.perf_counter()
    llm_ref = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=73728,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    tg = time.perf_counter()
    outs512 = llm_ref.generate(prompts_in, sp_gen, use_tqdm=False)
    gen_s512 = time.perf_counter() - tg
    generated: Dict[int, Dict[str, Any]] = {
        512: {
            "load_s": round(tg - tb, 1),
            "gen_s": round(gen_s512, 2),
            "g_ids": [list(o.outputs[0].token_ids) for o in outs512],
            "g_txts": [o.outputs[0].text for o in outs512],
        }
    }
    print(f"  [GEN true index_topk=512] load={tg-tb:.1f}s gen={gen_s512:.2f}s", flush=True)

    for k in ks:
        if k == 512:
            continue
        p = cache_dir / f"gen_k{k}.json"
        if p.exists():
            generated[k] = json.loads(p.read_text())

    regimes: Dict[str, Any] = {}
    for k in [512] + [x for x in ks if x != 512]:
        if k not in generated:
            continue
        g_ids = generated[k]["g_ids"]
        g_txts = generated[k]["g_txts"]
        sc_in = [{"prompt_token_ids": d["prompt_ids"] + gid} for d, gid in zip(docs, g_ids)]
        sc_outs = llm_ref.generate(sc_in, sp_score, use_tqdm=False)

        regs: List[float] = []
        p_max: List[float] = []
        needles_ok = 0
        sums_ok = 0
        ag1 = 0
        n_tok = 0
        n_missing = 0
        for d, gid, gtxt, out in zip(docs, g_ids, g_txts, sc_outs):
            for _name, val in d["pairs"]:
                if str(val) in gtxt:
                    needles_ok += 1
            if str(d["sum"]) in gtxt:
                sums_ok += 1
            plps = out.prompt_logprobs
            plen = len(d["prompt_ids"])
            pr = []
            for i, tid in enumerate(gid):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    n_missing += 1
                    continue
                mp = plps[pos]
                best_tid, best_lp = max(((int(tk), float(v.logprob)) for tk, v in mp.items()), key=lambda kv: kv[1])
                if tid in mp:
                    clp = float(mp[tid].logprob)
                else:
                    n_missing += 1
                    clp = best_lp - 10.0
                reg = max(0.0, best_lp - clp)
                regs.append(reg)
                pr.append(reg)
                if tid == best_tid:
                    ag1 += 1
                n_tok += 1
            p_max.append(max(pr) if pr else 0.0)

        row = {
            "index_topk": k,
            "gen_s": generated[k]["gen_s"],
            "needles_found": f"{needles_ok}/16",
            "exact_sums": f"{sums_ok}/4",
            "n_tokens": n_tok,
            "n_missing": n_missing,
            "mean_regret": round(statistics.mean(regs), 5) if regs else 0.0,
            "mean_ag1": round(ag1 / max(n_tok, 1), 4),
            "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
            "max_spike": round(max(p_max), 3) if p_max else 0.0,
        }
        regimes[f"sorted_topk_{k}"] = row
        print(
            f"  [SCORE sorted_topk_{k:3d}] needles={row['needles_found']} sums={row['exact_sums']} "
            f"| n={n_tok} miss={n_missing} | reg={row['mean_regret']:.5f} | ag1={row['mean_ag1']:.4f} "
            f"| medmax={row['median_max_spike']:.2f} | max={row['max_spike']:.2f}",
            flush=True,
        )

    out_payload = {
        "experiment": "suite107_exp_bp_true_sorted_dsa_53k",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "method": "native hf_overrides={'index_topk': k} score-sorted Lightning Indexer selection (isolated subprocess per k)",
        "n_docs": len(docs),
        "mean_prompt_tokens": round(mean_ptok, 1),
        "score_elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": regimes,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Exp BP] WROTE {args.out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--cache-dir", default="/tmp/exp_bp_cache")
    ap.add_argument("--worker-k", type=int, default=None)
    ap.add_argument("--score-all", action="store_true")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ks = [384, 256, 128, 64, 32]

    if args.worker_k is not None:
        _run_gen_worker(args, args.worker_k, cache_dir / f"gen_k{args.worker_k}.json")
        return
    if args.score_all:
        _run_score_all(args, cache_dir, ks)
        return

    # Orchestrator mode: spawn one clean subprocess per k so GPU VRAM is 100% freed between boots!
    t_all = time.perf_counter()
    for k in ks:
        cmd = [
            sys.executable, __file__,
            "--model", args.model, "--tp", str(args.tp),
            "--max-tokens", str(args.max_tokens),
            "--out-json", args.out_json,
            "--cache-dir", str(cache_dir),
            "--worker-k", str(k),
        ]
        subprocess.run(cmd, check=True)
    cmd_sc = [
        sys.executable, __file__,
        "--model", args.model, "--tp", str(args.tp),
        "--max-tokens", str(args.max_tokens),
        "--out-json", args.out_json,
        "--cache-dir", str(cache_dir),
        "--score-all",
    ]
    subprocess.run(cmd_sc, check=True)
    print(f"[Exp BP] COMPLETE in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
