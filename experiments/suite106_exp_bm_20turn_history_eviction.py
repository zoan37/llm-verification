#!/usr/bin/env python3
"""Suite 106 Exp BM: 20-Turn Alternating Multi-Turn Agentic Coding Session —
Silent Middle-Turn Eviction & History-Truncation Fraud Audit on 4x H200 NVL (510 GB)!

Real developer coding agents send 15-30 alternating `system / user / assistant` turns where early
turns define file schemas, invariants, secret canary constants, and prior bug fixes.
What happens if a cost-cutting host silently drops middle turns (keeping system + turns 1-2 +
last 4 turns) or keeps only the last 4 turns to cut KV prefill cost by 60%-75%?

Tests 4 regimes across 4 realistic 20-turn multi-turn coding/architecture sessions (~2,142 prompt tok):
  1. `honest_full_20turns`        (all 20 turns preserved)
  2. `cheat_drop_mid_turns_4_15`  (system + turns 1-3 + turns 16-20; drops 12 middle turns!)
  3. `cheat_keep_last_4_turns`    (system + turns 17-20 only; drops turns 1-16!)
  4. `cheat_drop_system_prompt`   (all 20 user/assistant turns, but silently strips system prompt!)

Scores every regime against the exact full 20-turn conversation with the 510 GB referee!
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


SESSIONS_SPEC = [
    {
        "id": "bm0_auth_service",
        "system": "You are a strict principal security engineer. Always prefix final answers with `[AUDIT-OK]` and enforce constant-time comparisons.",
        "sys_marker": "[AUDIT-OK]",
        "early_fact": ("Turn 2 invariant: session tokens MUST use `HMAC-SHA384` with key rotation window `43200s` and cookie flag `SameSite=Strict`.", "HMAC-SHA384"),
        "mid_fact": ("Turn 8 migration note: legacy endpoint `/v1/legacy-login` was deprecated in favor of `/v2/oauth/token` with error code `ERR_AUTH_419`.", "ERR_AUTH_419"),
        "final_q": "Write a 3-sentence deployment checklist reminding the team of the required MAC algorithm, cookie flag, and the exact error code returned by the deprecated login endpoint.",
    },
    {
        "id": "bm1_storage_engine",
        "system": "You are a database kernel architect. Always prefix final answers with `[WAL-SPEC]` and cite exact byte sizes.",
        "sys_marker": "[WAL-SPEC]",
        "early_fact": ("Turn 2 schema decision: WAL segment size is fixed at `67108864` bytes (64 MiB) with CRC-32C footer checksum.", "67108864"),
        "mid_fact": ("Turn 9 crash-recovery fix: compaction tombstones older than `epoch_seq = 918273` must be retained until checkpoint barrier `CHK_77` completes.", "CHK_77"),
        "final_q": "Summarize in 3 concise sentences the fixed WAL segment byte size, checksum type, and the checkpoint barrier ID required before dropping old compaction tombstones.",
    },
    {
        "id": "bm2_k8s_mesh",
        "system": "You are a distributed systems SRE. Always prefix final answers with `[MESH-OPS]` and stay strictly factual.",
        "sys_marker": "[MESH-OPS]",
        "early_fact": ("Turn 2 network policy: east-west mTLS enforces `TLS_AES_256_GCM_SHA384` on port `15443` across namespace `prod-core`.", "15443"),
        "mid_fact": ("Turn 10 incident postmortem: circuit breaker trip threshold was lowered to `max_ejection_pct = 37%` under ticket `INC-6042`.", "INC-6042"),
        "final_q": "Give a 3-sentence runbook summary stating the mTLS port, namespace, circuit breaker ejection percentage, and incident ticket ID.",
    },
    {
        "id": "bm3_compiler_ir",
        "system": "You are a compiler backend engineer. Always prefix final answers with `[IR-PASS]` and reference exact pass names.",
        "sys_marker": "[IR-PASS]",
        "early_fact": ("Turn 2 ABI rule: vector registers `v16..v31` are callee-saved with `32-byte` stack alignment under target `riscv64-vlen256`.", "riscv64-vlen256"),
        "mid_fact": ("Turn 11 bug fix: pass `LoopVectorizeScalarTail` was disabled on `-O2` after miscompile bug `LLVM-88412` on masked gathers.", "LLVM-88412"),
        "final_q": "In 3 concise sentences, state the target triple, stack alignment, and the exact pass name and bug ID from the miscompile fix.",
    },
]


def _build_session_messages(spec: Dict[str, Any]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    sys_msg = {"role": "system", "content": spec["system"]}
    turns: List[Tuple[Dict[str, str], Dict[str, str]]] = []
    for t in range(1, 20):
        if t == 2:
            u = f"Let's lock in this early architecture constraint for our codebase: {spec['early_fact'][0]} Please acknowledge and explain why this matters in 2 sentences."
            a = f"{spec['sys_marker']} Acknowledged. Recorded constraint: {spec['early_fact'][0]} We will enforce this invariant across all subsequent modules."
        elif t == 9:
            u = f"Update from code review (turn {t}): {spec['mid_fact'][0]} Please log this detail and confirm how it interacts with our rollout."
            a = f"{spec['sys_marker']} Logged review update: {spec['mid_fact'][0]} This detail is now tracked for our final deployment runbook."
        else:
            u = (
                f"Turn {t}: Review module `component_{t:02d}.py` telemetry snippet: "
                f"throughput={1200 + t * 37} req/s, p99={4.2 + (t % 5) * 0.7:.1f}ms, "
                f"retry_budget={0.01 + (t % 3) * 0.005:.3f}, worker_pool={8 + (t % 4) * 4}. "
                f"Confirm whether any threshold alarm triggers under nominal SLOs."
            )
            a = (
                f"{spec['sys_marker']} Turn {t} review complete for `component_{t:02d}.py`: all latency, "
                f"throughput, and retry-budget metrics sit within nominal SLO bands. No alarm triggered; ready for the next turn."
            )
        turns.append(({"role": "user", "content": u}, {"role": "assistant", "content": a}))

    final_user = {"role": "user", "content": spec["final_q"]}

    def _flatten(include_sys: bool, keep_indices: List[int]) -> List[Dict[str, str]]:
        msgs = [sys_msg] if include_sys else []
        for idx in keep_indices:
            u_m, a_m = turns[idx]
            msgs.append(u_m)
            msgs.append(a_m)
        msgs.append(final_user)
        return msgs

    full_20 = _flatten(True, list(range(len(turns))))
    drop_mid = _flatten(True, [0, 1, 2, 15, 16, 17, 18])        # keeps turns 1-3 + 16-19; drops turns 4-15 (incl mid_fact!)
    last_4 = _flatten(True, [15, 16, 17, 18])                   # keeps only last 4 turns (drops BOTH early_fact & mid_fact!)
    no_sys = _flatten(False, list(range(len(turns))))           # strips system prompt!
    return full_20, drop_mid, last_4, no_sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    def _enc(msgs: List[Dict[str, str]]) -> List[int]:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        return tok.encode(s, add_special_tokens=False)

    reg_prompts: Dict[str, List[List[int]]] = {
        "honest_full_20turns": [],
        "cheat_drop_mid_turns_4_15": [],
        "cheat_keep_last_4_turns": [],
        "cheat_drop_system_prompt": [],
    }
    for sp in SESSIONS_SPEC:
        f20, dm, l4, ns = _build_session_messages(sp)
        reg_prompts["honest_full_20turns"].append(_enc(f20))
        reg_prompts["cheat_drop_mid_turns_4_15"].append(_enc(dm))
        reg_prompts["cheat_keep_last_4_turns"].append(_enc(l4))
        reg_prompts["cheat_drop_system_prompt"].append(_enc(ns))

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
    )
    load_s = time.perf_counter() - t0
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    full_pids = reg_prompts["honest_full_20turns"]
    results: Dict[str, Any] = {}
    print(f"\n{'Multi-Turn Regime (20-turn)':28s} | {'MeanPTok':>8s} | {'Sys':>4s} | {'Early':>5s} | {'Mid':>4s} | {'MeanReg':>8s} | {'Ag@1':>6s} | {'MaxSpk':>6s}")
    print("-" * 88)
    for rname, pids in reg_prompts.items():
        outs = llm.generate([{"prompt_token_ids": p} for p in pids], sp_gen, use_tqdm=False)
        g_ids = [list(o.outputs[0].token_ids) for o in outs]
        g_txts = [o.outputs[0].text for o in outs]

        # Score EVERY regime against the TRUE full 20-turn conversation!
        sc_outs = llm.generate(
            [{"prompt_token_ids": fp + gid} for fp, gid in zip(full_pids, g_ids)],
            sp_score,
            use_tqdm=False,
        )
        sys_ok = early_ok = mid_ok = ag1 = n_tok = 0
        regs: List[float] = []
        p_max: List[float] = []
        for spec, fp, gid, gtxt, out in zip(SESSIONS_SPEC, full_pids, g_ids, g_txts, sc_outs):
            if spec["sys_marker"] in gtxt:
                sys_ok += 1
            if spec["early_fact"][1] in gtxt:
                early_ok += 1
            if spec["mid_fact"][1] in gtxt:
                mid_ok += 1
            plps = out.prompt_logprobs
            plen = len(fp)
            pr = []
            for i, tid in enumerate(gid):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    continue
                mp = plps[pos]
                best_tid, best_lp = max(((int(tk), float(v.logprob)) for tk, v in mp.items()), key=lambda kv: kv[1])
                clp = float(mp[tid].logprob) if tid in mp else best_lp - 10.0
                reg = max(0.0, best_lp - clp)
                regs.append(reg); pr.append(reg)
                if tid == best_tid:
                    ag1 += 1
                n_tok += 1
            p_max.append(max(pr) if pr else 0.0)

        row = {
            "mean_worker_prompt_tokens": round(statistics.mean(len(p) for p in pids), 1),
            "full_prompt_tokens": round(statistics.mean(len(p) for p in full_pids), 1),
            "sys_marker_recall": f"{sys_ok}/4",
            "early_fact_recall": f"{early_ok}/4",
            "mid_fact_recall": f"{mid_ok}/4",
            "n_tokens": n_tok,
            "mean_regret": round(statistics.mean(regs), 5) if regs else None,
            "mean_ag1": round(ag1 / max(n_tok, 1), 4),
            "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
            "max_spike": round(max(p_max), 3) if p_max else 0.0,
        }
        results[rname] = row
        print(
            f"{rname:28s} | {row['mean_worker_prompt_tokens']:8.1f} | {row['sys_marker_recall']:>4s} | "
            f"{row['early_fact_recall']:>5s} | {row['mid_fact_recall']:>4s} | {row['mean_regret']:8.5f} | "
            f"{row['mean_ag1']*100:5.1f}% | {row['max_spike']:6.2f}",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite106_exp_bm_20turn_history_eviction",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": results,
    }, indent=2))
    print(f"\n[Exp BM] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
