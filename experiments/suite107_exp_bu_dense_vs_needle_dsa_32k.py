#!/usr/bin/env python3
"""Suite 107 Exp BU: Dense Global-Attention vs Sparse-Needle Contrast Under Genuine Score-Sorted
`config.index_topk` Skimming (`512 -> 256 -> 128 -> 64`) at ~24k Tokens (4x H200 NVL).

Tests the exact theoretical prediction from Exp BP (where genuine score-sorted `config.index_topk`
from `512 -> 128` stayed literally `0.00000` regret on 52.9k 4-needle prompts because only ~20-30
tokens hold the needles):
  - Pair A (`sparse_needle`): 4 numeric needles embedded in ~22.6k repetitive telemetry (`n=4` docs).
  - Pair B (`dense_global`): ~18.2k document built from 160 DISTINCT incident tickets across 6
    services (`n=4` docs), asking for a global tally & synthesis across ALL 160 unique records
    (requiring broad attention across hundreds of distinct KV positions!).

Uses isolated subprocesses per `hf_overrides={"index_topk": k}` and scores every completion with
the clean `index_topk=512` referee (`n_missing=0`).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


SERVICES = ["billing-api", "auth-edge", "search-idx", "ledger-sync", "media-cdn", "queue-core"]
CAUSES = ["tls-handshake-timeout", "oom-kill-cgroup", "dns-nxdomain-burst", "wal-fsync-stall", "bgp-flap", "deadlock-tx"]
REGIONS = ["us-east", "us-west", "eu-central", "ap-tokyo"]


def _build_prompts(tok: Any) -> Dict[str, List[Dict[str, Any]]]:
    # 1. Sparse 4-needle control (~24k tokens, 4 docs)
    needle_docs = []
    specs = [
        ("sn0", [("Alpha", 137), ("Beta", 284), ("Gamma", 419), ("Delta", 562)], 1402),
        ("sn1", [("North", 215), ("East", 348), ("South", 173), ("West", 491)], 1227),
        ("sn2", [("B1", 312), ("B2", 189), ("B3", 446), ("B4", 275)], 1222),
        ("sn3", [("X1", 428), ("X2", 164), ("X3", 357), ("X4", 239)], 1188),
    ]
    for doc_id, pairs, total in specs:
        n_lines = 500
        ins_map = {int(n_lines * d): kv for d, kv in zip([0.15, 0.40, 0.65, 0.85], pairs)}
        chunks = []
        for i in range(n_lines):
            if i in ins_map:
                k, v = ins_map[i]
                chunks.append(f"\n[CRITICAL AUDIT VALUE] Sector {k} recorded exact allocation count = {v}.\n")
            chunks.append(
                f"[Telemetry {i:04d}] Subsystem monitor node {i % 89:02d} verified nominal pressure "
                f"{1010 + (i % 17)}.{(i * 3) % 10} hPa, bus voltage 48.{i % 9} V, thermal margin "
                f"+{12 + (i % 8)} C, checksum validation OK across redundant links.\n"
            )
        names = ", ".join(k for k, _ in pairs)
        q = f"List the exact allocation counts for {names}, and compute their exact sum. End with `SUM = <integer>`."
        s = tok.apply_chat_template([{"role": "user", "content": "".join(chunks) + "\n\nQuestion: " + q}], tokenize=False, add_generation_prompt=True, thinking=False)
        needle_docs.append({"id": doc_id, "prompt_ids": tok.encode(s, add_special_tokens=False)})

    # 2. Dense global-attention synthesis (~24k tokens, 4 docs, 160 unique incident records per doc!)
    dense_docs = []
    for d_idx in range(4):
        rng = random.Random(10780 + d_idx)
        entries = []
        for r_idx in range(160):
            svc = rng.choice(SERVICES)
            cause = rng.choice(CAUSES)
            reg = rng.choice(REGIONS)
            sev = rng.choice(["SEV-1", "SEV-2", "SEV-3"])
            dur = rng.randint(3, 185)
            impact = rng.randint(50, 9800)
            code = f"INC-{d_idx+1}-{r_idx+1:03d}"
            entries.append(
                f"### {code} | {sev} | service={svc} | region={reg} | cause={cause} | duration={dur}m | impacted_req={impact}\n"
                f"Postmortem note {r_idx+1}: Operator squad {rng.randint(1,19)} mitigated {cause} in {reg} on {svc} "
                f"by draining shard-{rng.randint(10,99)} and shifting {rng.randint(15,85)}% traffic to standby cluster "
                f"v{rng.randint(2,9)}.{rng.randint(0,9)}; residual error budget burned {rng.randint(1,14)}.{rng.randint(0,9)}% "
                f"while queue backlog peaked at {rng.randint(400, 12000)} jobs before autoscale stabilized p99 latency.\n\n"
            )
        q = (
            "Across ALL 160 incident reports above, synthesize a comprehensive executive reliability review: "
            "(1) rank the top 3 recurring root causes and which services/regions were hit hardest, "
            "(2) compare SEV-1 vs SEV-2 failure patterns across the early, middle, and late thirds of the log, and "
            "(3) recommend 4 concrete architectural remediations citing specific incident IDs from across the full log."
        )
        s = tok.apply_chat_template([{"role": "user", "content": "".join(entries) + "\n\nTask: " + q}], tokenize=False, add_generation_prompt=True, thinking=False)
        dense_docs.append({"id": f"dn{d_idx}", "prompt_ids": tok.encode(s, add_special_tokens=False)})

    return {"sparse_needle": needle_docs, "dense_global": dense_docs}


def _run_gen_worker(args: argparse.Namespace, k: int, cache_file: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    groups = _build_prompts(tok)
    all_docs = [(g, d) for g, ds in groups.items() for d in ds]
    prompts_in = [{"prompt_token_ids": d["prompt_ids"]} for _, d in all_docs]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    tb = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=40960,
        gpu_memory_utilization=0.90,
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
        "items": [{"group": g, "id": d["id"], "g_ids": list(o.outputs[0].token_ids)} for (g, d), o in zip(all_docs, outs)],
    }
    cache_file.write_text(json.dumps(rec))
    print(f"  [BU GEN sorted_topk={k:3d}] load={tg-tb:.1f}s gen={gen_s:.2f}s", flush=True)


def _run_score_all(args: argparse.Namespace, cache_dir: Path, ks: List[int]) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    groups = _build_prompts(tok)
    all_docs = [(g, d) for g, ds in groups.items() for d in ds]
    id_to_pids = {d["id"]: d["prompt_ids"] for _, d in all_docs}
    mean_ptoks = {g: round(statistics.mean(len(d["prompt_ids"]) for d in ds), 1) for g, ds in groups.items()}

    llm_ref = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=40960,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    outs512 = llm_ref.generate([{"prompt_token_ids": d["prompt_ids"]} for _, d in all_docs], sp_gen, use_tqdm=False)
    generated: Dict[int, List[Dict[str, Any]]] = {
        512: [{"group": g, "id": d["id"], "g_ids": list(o.outputs[0].token_ids)} for (g, d), o in zip(all_docs, outs512)]
    }
    for k in ks:
        p = cache_dir / f"gen_k{k}.json"
        if p.exists():
            generated[k] = json.loads(p.read_text())["items"]

    results: Dict[str, Any] = {}
    for k in [512] + ks:
        if k not in generated:
            continue
        items = generated[k]
        sc_in = [{"prompt_token_ids": id_to_pids[it["id"]] + it["g_ids"]} for it in items]
        sc_outs = llm_ref.generate(sc_in, sp_score, use_tqdm=False)

        by_grp: Dict[str, Dict[str, Any]] = {}
        for g in ("sparse_needle", "dense_global"):
            regs, p_max = [], []
            ag1 = n_tok = n_miss = 0
            for it, out in zip(items, sc_outs):
                if it["group"] != g:
                    continue
                plps = out.prompt_logprobs
                plen = len(id_to_pids[it["id"]])
                pr = []
                for i, tid in enumerate(it["g_ids"]):
                    pos = plen + i
                    if pos >= len(plps) or plps[pos] is None:
                        n_miss += 1
                        continue
                    mp = plps[pos]
                    best_tid, best_lp = max(((int(tk), float(v.logprob)) for tk, v in mp.items()), key=lambda kv: kv[1])
                    clp = float(mp[tid].logprob) if tid in mp else (best_lp - 10.0)
                    if tid not in mp:
                        n_miss += 1
                    reg = max(0.0, best_lp - clp)
                    regs.append(reg)
                    pr.append(reg)
                    if tid == best_tid:
                        ag1 += 1
                    n_tok += 1
                p_max.append(max(pr) if pr else 0.0)
            by_grp[g] = {
                "n_tokens": n_tok,
                "n_missing": n_miss,
                "mean_regret": round(statistics.mean(regs), 5) if regs else 0.0,
                "mean_ag1": round(ag1 / max(n_tok, 1), 4),
                "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
                "max_spike": round(max(p_max), 3) if p_max else 0.0,
            }
        results[f"sorted_topk_{k}"] = by_grp
        print(
            f"  [BU SCORE k={k:3d}] NEEDLE reg={by_grp['sparse_needle']['mean_regret']:.5f} (max {by_grp['sparse_needle']['max_spike']:.2f}) "
            f"| DENSE reg={by_grp['dense_global']['mean_regret']:.5f} (ag1={by_grp['dense_global']['mean_ag1']:.4f}, max {by_grp['dense_global']['max_spike']:.2f})",
            flush=True,
        )

    payload = {
        "experiment": "suite107_exp_bu_dense_vs_needle_dsa_32k",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "mean_prompt_tokens": mean_ptoks,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(f"\n[Exp BU] WROTE {args.out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--cache-dir", default="/tmp/exp_bu_cache")
    ap.add_argument("--worker-k", type=int, default=None)
    ap.add_argument("--score-all", action="store_true")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ks = [256, 128, 64]

    if args.worker_k is not None:
        _run_gen_worker(args, args.worker_k, cache_dir / f"gen_k{args.worker_k}.json")
        return
    if args.score_all:
        _run_score_all(args, cache_dir, ks)
        return

    for k in ks:
        subprocess.run([
            sys.executable, __file__,
            "--model", args.model, "--tp", str(args.tp),
            "--max-tokens", str(args.max_tokens),
            "--out-json", args.out_json, "--cache-dir", str(cache_dir),
            "--worker-k", str(k),
        ], check=True)
    subprocess.run([
        sys.executable, __file__,
        "--model", args.model, "--tp", str(args.tp),
        "--max-tokens", str(args.max_tokens),
        "--out-json", args.out_json, "--cache-dir", str(cache_dir),
        "--score-all",
    ], check=True)


if __name__ == "__main__":
    main()
