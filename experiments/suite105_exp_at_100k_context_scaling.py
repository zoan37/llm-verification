#!/usr/bin/env python3
"""Suite 105 Exp AT: Ultra-Long-Context 1k -> 8k -> 32k -> 64k -> 100k Scaling Curve & Silent
Context-Cap Fraud (100k -> 32k & 64k -> 32k) on 510 GB DeepSeek-V4.1 (4x H200 NVL, 564 GB VRAM)!

Answers two open long-context verification questions on a real 510 GB frontier model:
  1. Does honest 510 GB teacher-forced self-regret stay flat from 1k -> 8k -> 32k -> 64k -> 100k
     tokens, or does numerical drift grow with sequence length?
  2. When a user sends a 64k or 100k prompt and a cheating provider silently caps context at 32k
     (keeping only the tail 32k tokens), how cleanly do needle recall & logit regret detect it?
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


def _make_doc(target_k: int, needle_id: str, needle_text: str, question: str) -> str:
    # ~46 tokens per log line -> target_k * 1000 / 46 lines
    filler = (
        "Telemetry archival entry: distributed storage checksums verified nominal across regional "
        "shards, replication lag stayed under 12 milliseconds, and background compaction jobs completed "
        "within allocated I/O budgets without triggering any thermal or memory threshold warnings. "
    )
    n_lines = max(12, int(target_k * 1000 / 47))
    # Plant needle at 20% depth so any tail-32k truncation on 64k/100k drops it!
    ins = int(n_lines * 0.20)
    parts = []
    for i in range(n_lines):
        if i == ins:
            parts.append(f"\n[CRITICAL RECORD {needle_id}] {needle_text}\n")
        else:
            parts.append(f"[LOG {i:05d}] {filler}")
    return "\n".join(parts) + f"\n\nQuestion: {question}"


SPECS = [
    ("at01", "Project Orion-7 launch authorization token is `ORION-8841-DELTA` signed by Director Hannah Lin.", "What is the exact launch authorization token and signer for Project Orion-7? Answer concisely.", "ORION-8841-DELTA"),
    ("at02", "Substation K-19 transformer oil limit is `94.5 C` under emergency protocol `PROT-772`.", "What is the transformer oil limit and emergency protocol ID for Substation K-19? Answer concisely.", "94.5"),
    ("at03", "Treasury vault escrow key #12 holds `$19,450,000` assigned to custodian `Vanguard-East-09`.", "State the exact escrow amount and custodian ID for Treasury vault key #12. Answer concisely.", "19,450,000"),
    ("at04", "Satellite telemetry carrier frequency for Beacon Vega is `22.915 GHz` using modulation `QPSK-8B`.", "What are the carrier frequency and modulation for Beacon Vega? Answer concisely.", "22.915"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=114688,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp AT] Loaded 510 GB model (112k ctx) in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=48)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    eos_id = tok.eos_token_id

    def _render(txt: str) -> str:
        s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True, thinking=False)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        return s

    def _score_against(p_ids_list: List[List[int]], r_ids_list: List[List[int]]) -> dict:
        valid = [(p, r) for p, r in zip(p_ids_list, r_ids_list) if r]
        reqs = [{"prompt_token_ids": p + r} for p, r in valid]
        outs = llm.generate(reqs, sp_score, use_tqdm=False)
        regs, ag1s, maxs = [], [], []
        for (p, r), o in zip(valid, outs):
            plps = o.prompt_logprobs or []
            p_len = len(p)
            t_regs = []
            ag = 0
            for pos, tid in enumerate(r):
                idx = p_len + pos
                if idx >= len(plps) or not plps[idx]:
                    continue
                d = plps[idx]
                vals = [(int(tk), float(v.logprob)) for tk, v in d.items() if math.isfinite(float(v.logprob))]
                if not vals:
                    continue
                top_tid, top_lp = max(vals, key=lambda x: x[1])
                ref_lp = next((lp for tk, lp in vals if tk == tid), min(lp for _, lp in vals))
                t_regs.append(max(0.0, top_lp - ref_lp))
                if top_tid == tid:
                    ag += 1
            if t_regs:
                regs.append(statistics.mean(t_regs))
                maxs.append(max(t_regs))
                ag1s.append(ag / len(t_regs))
        return {
            "mean_regret": round(statistics.mean(regs), 5) if regs else None,
            "mean_ag1": round(statistics.mean(ag1s), 4) if ag1s else None,
            "median_max_spike": round(statistics.median(maxs), 3) if maxs else None,
            "max_spike": round(max(maxs), 3) if maxs else None,
        }

    # Part 1: Honest scaling ladder across 1k, 8k, 32k, 64k, 100k tokens!
    scaling_results: Dict[str, Any] = {}
    full_prompts_by_k: Dict[int, List[List[int]]] = {}
    print(f"\n=== EXP AT PART 1: HONEST 1k -> 100k CONTEXT SCALING (4x H200 NVL) ===")
    for k in [1, 8, 32, 64, 100]:
        docs = [_make_doc(k, sid, needle, q) for sid, needle, q, _ in SPECS]
        rendered = [_render(d) for d in docs]
        t1 = time.perf_counter()
        outs = llm.generate(rendered, sp_gen, use_tqdm=False)
        gen_s = round(time.perf_counter() - t1, 2)
        p_ids_list = [list(o.prompt_token_ids) for o in outs]
        full_prompts_by_k[k] = p_ids_list
        r_ids_list = []
        acc = 0
        for (_sid, _n, _q, ans), o in zip(SPECS, outs):
            r_ids = list(o.outputs[0].token_ids)
            if r_ids and r_ids[-1] == eos_id:
                r_ids = r_ids[:-1]
            r_ids_list.append(r_ids)
            if ans in o.outputs[0].text:
                acc += 1
        t2 = time.perf_counter()
        sc = _score_against(p_ids_list, r_ids_list)
        score_s = round(time.perf_counter() - t2, 2)
        mean_ptok = round(statistics.mean(len(p) for p in p_ids_list), 1)
        scaling_results[f"honest_{k}k"] = {
            "target_k": k,
            "mean_prompt_tokens": mean_ptok,
            "accuracy": f"{acc}/{len(SPECS)}",
            "gen_s": gen_s,
            "score_s": score_s,
            **sc,
        }
        print(f"  [AT HONEST {k:3d}k] ptok={mean_ptok:7.0f} | acc={acc}/4 | reg={sc['mean_regret']:.5f} | ag1={sc['mean_ag1']*100:5.1f}% | gen={gen_s}s score={score_s}s", flush=True)

    # Part 2: Silent Context-Cap Fraud! Client sends 64k or 100k, cheating worker silently keeps ONLY tail 32k!
    cap_results: Dict[str, Any] = {}
    print(f"\n=== EXP AT PART 2: SILENT 32k CONTEXT-CAP FRAUD ON 64k & 100k PROMPTS ===")
    for k in [64, 100]:
        full_p = full_prompts_by_k[k]
        # Cheating worker keeps BOS + last 32,000 tokens (dropping the 20%-depth needle!)
        trunc_reqs = [{"prompt_token_ids": [p[0]] + p[-32000:]} for p in full_p]
        outs_tr = llm.generate(trunc_reqs, sp_gen, use_tqdm=False)
        r_ids_tr = []
        acc_tr = 0
        for (_sid, _n, _q, ans), o in zip(SPECS, outs_tr):
            r_ids = list(o.outputs[0].token_ids)
            if r_ids and r_ids[-1] == eos_id:
                r_ids = r_ids[:-1]
            r_ids_tr.append(r_ids)
            if ans in o.outputs[0].text:
                acc_tr += 1
        # Honest referee scores the cheated replies against the TRUE full 64k/100k prompt!
        sc_tr = _score_against(full_p, r_ids_tr)
        cap_results[f"cheat_{k}k_capped_to_32k"] = {
            "client_target_k": k,
            "worker_cap_k": 32,
            "accuracy": f"{acc_tr}/{len(SPECS)}",
            **sc_tr,
        }
        print(f"  [AT CHEAT {k:3d}k->32k] acc={acc_tr}/4 | reg={sc_tr['mean_regret']:.5f} | ag1={sc_tr['mean_ag1']*100:5.1f}% | med_max={sc_tr['median_max_spike']:.2f} max={sc_tr['max_spike']:.2f}", flush=True)

    Path(args.out).write_text(json.dumps({
        "experiment": "suite105_exp_at_100k_context_scaling",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "load_s": load_s,
        "honest_scaling": scaling_results,
        "silent_cap_fraud": cap_results,
    }, indent=2) + "\n")
    print(f"[Exp AT] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
