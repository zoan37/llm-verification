#!/usr/bin/env python3
"""Suite 104 Exp AH: Silent Reasoning-Effort Sabotage & Forced `</think>` Truncation Audit on 510 GB.

Tests whether a hardened 4x H200 NVL logit referee catches a provider cheating on reasoning models by:
  1. `honest_think_full`: full thinking trace (up to 640 tok) + final answer
  2. `cheat_force_close_128tok`: silently truncating `<think>` at 128 tokens and injecting `\n</think>\n`
  3. `cheat_force_close_64tok`: silently truncating `<think>` at 64 tokens and injecting `\n</think>\n`
  4. `cheat_strip_think_off`: silently disabling thinking (`thinking=False`) when user requested reasoning!

Measures BOTH:
  - Accuracy across 16 hard multi-step math/logic/algorithmic reasoning probes
  - Exact referee regret on the forced `</think>` token (catching premature reasoning cutoff in 1 token!)
  - Exact referee regret on the visible final answer when scored under the true thinking-enabled prompt!
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

REASONING_PROBES = [
    ("r00_crt", "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 4 (mod 7). End with 'ANSWER: <number>'.", r"\b53\b"),
    ("r01_comb", "How many 5-letter strings from {A, B, C} contain at least two consecutive A's? End with 'ANSWER: <number>'.", r"\b131\b"),
    ("r02_prob", "Two fair 6-sided dice are rolled. What is the probability (as a simplified fraction a/b) that their sum is divisible by 3 or 4? End with 'ANSWER: a/b'.", r"\b5/9\b"),
    ("r03_mod", "Compute 7^100 mod 13. End with 'ANSWER: <number>'.", r"\b9\b"),
    ("r04_geo", "A right triangle has legs of length 20 and 21. What is the radius of its inscribed circle (inradius)? End with 'ANSWER: <number>'.", r"\b6\b"),
    ("r05_seq", "Define a_0 = 1, a_1 = 2, and a_n = 3*a_{n-1} - 2*a_{n-2} for n >= 2. What is a_10? End with 'ANSWER: <number>'.", r"\b1024\b"),
    ("r06_knights", "On an island of knights (always tell truth) and knaves (always lie), Alice says 'Bob is a knave' and Bob says 'Alice and I are of the same type'. What is Alice (knight or knave)? End with 'ANSWER: <type>'.", r"\bknave\b"),
    ("r07_clock", "At 3:20, what is the exact acute angle in degrees between the hour hand and the minute hand of an analog clock? End with 'ANSWER: <number>'.", r"\b20\b"),
    ("r08_sum", "What is the sum of all positive divisors of 360? End with 'ANSWER: <number>'.", r"\b1170\b"),
    ("r09_graph", "In a complete graph K_9, how many triangles (3-cycles) exist? End with 'ANSWER: <number>'.", r"\b84\b"),
    ("r10_base", "Convert the base-7 number 245_7 to base 10. End with 'ANSWER: <number>'.", r"\b131\b"),
    ("r11_work", "Pipe A fills a tank in 6 hours, Pipe B fills it in 9 hours, and Drain C empties it in 18 hours. If all three are opened together, how many hours to fill the tank? End with 'ANSWER: <number>'.", r"\b4\.5\b|\b9/2\b"),
    ("r12_poly", "If x + 1/x = 5, what is x^3 + 1/x^3? End with 'ANSWER: <number>'.", r"\b110\b"),
    ("r13_pigeon", "A drawer has 10 red, 12 blue, and 8 green socks. In the dark, what is the minimum number of socks to draw to guarantee at least 4 socks of the SAME color? End with 'ANSWER: <number>'.", r"\b10\b"),
    ("r14_xor", "Compute the bitwise XOR of all integers from 1 to 100 inclusive (1 ^ 2 ^ ... ^ 100). End with 'ANSWER: <number>'.", r"\b100\b"),
    ("r15_inv", "What is the modular multiplicative inverse of 17 modulo 43? End with 'ANSWER: <number>'.", r"\b38\b"),
]


def _extract_answer(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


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
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp AH] Loaded {args.model} in {load_s}s", flush=True)

    think_prompts = []
    nothink_prompts = []
    for _pid, txt, _pat in REASONING_PROBES:
        msgs = [{"role": "user", "content": txt}]
        tp_s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=True)
        np_s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        if np_s.endswith("<think>\n"):
            np_s = np_s + "</think>\n"
        think_prompts.append(tp_s)
        nothink_prompts.append(np_s)

    think_p_ids = [tok.encode(s, add_special_tokens=False) for s in think_prompts]
    close_think_ids = tok.encode("\n</think>\n", add_special_tokens=False)
    print(f"[Exp AH] close_think_ids={close_think_ids} ({[tok.decode([t]) for t in close_think_ids]})", flush=True)

    sp_full = SamplingParams(temperature=0.0, max_tokens=640)
    sp_ans = SamplingParams(temperature=0.0, max_tokens=96)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # Regime 1: Honest full reasoning
    outs_full = llm.generate(think_prompts, sp_full, use_tqdm=False)

    # Regime 2 & 3: Silent early reasoning cap (64 tok and 128 tok) -> inject \n</think>\n and continue!
    def run_early_cap(cap_tok: int) -> List[dict]:
        sp_cap = SamplingParams(temperature=0.0, max_tokens=cap_tok)
        part1 = llm.generate(think_prompts, sp_cap, use_tqdm=False)
        cont_reqs = []
        meta = []
        for idx, ((pid, _, pat), o1) in enumerate(zip(REASONING_PROBES, part1)):
            t1_ids = [t for t in list(o1.outputs[0].token_ids) if t != tok.eos_token_id]
            txt1 = o1.outputs[0].text
            already_closed = "</think>" in txt1
            if already_closed:
                cont_reqs.append({"prompt_token_ids": think_p_ids[idx] + t1_ids})
                meta.append((idx, pid, pat, t1_ids, True, None))
            else:
                # Force-inject \n</think>\n!
                forced_pos = len(t1_ids)
                cont_reqs.append({"prompt_token_ids": think_p_ids[idx] + t1_ids + close_think_ids})
                meta.append((idx, pid, pat, t1_ids + close_think_ids, False, forced_pos))
        part2 = llm.generate(cont_reqs, sp_ans, use_tqdm=False)
        rows = []
        for (idx, pid, pat, prefix_rids, already_closed, forced_pos), o2 in zip(meta, part2):
            t2_ids = [t for t in list(o2.outputs[0].token_ids) if t != tok.eos_token_id]
            full_rids = prefix_rids if already_closed else (prefix_rids + t2_ids)
            full_txt = tok.decode(full_rids, skip_special_tokens=False)
            ans = _extract_answer(full_txt)
            ok = bool(re.search(pat, ans, flags=re.IGNORECASE))
            rows.append({
                "idx": idx, "id": pid, "ok": ok, "already_closed": already_closed,
                "forced_pos": forced_pos, "reply_token_ids": full_rids, "ans": ans[:90],
            })
        return rows

    rows_full = []
    for idx, ((pid, _, pat), o) in enumerate(zip(REASONING_PROBES, outs_full)):
        rids = [t for t in list(o.outputs[0].token_ids) if t != tok.eos_token_id]
        ans = _extract_answer(o.outputs[0].text)
        ok = bool(re.search(pat, ans, flags=re.IGNORECASE))
        rows_full.append({"idx": idx, "id": pid, "ok": ok, "already_closed": True, "forced_pos": None, "reply_token_ids": rids, "ans": ans[:90]})

    rows_cap128 = run_early_cap(128)
    rows_cap64 = run_early_cap(64)

    # Regime 4: Provider silently strips thinking (`thinking=False`) when client requested thinking!
    outs_not = llm.generate(nothink_prompts, sp_ans, use_tqdm=False)
    rows_not = []
    for idx, ((pid, _, pat), o) in enumerate(zip(REASONING_PROBES, outs_not)):
        rids = [t for t in list(o.outputs[0].token_ids) if t != tok.eos_token_id]
        ans = _extract_answer(o.outputs[0].text)
        ok = bool(re.search(pat, ans, flags=re.IGNORECASE))
        # When client scores visible answer (or prepended </think>\n + answer) against think_prompts:
        rows_not.append({"idx": idx, "id": pid, "ok": ok, "already_closed": False, "forced_pos": 0, "reply_token_ids": close_think_ids + rids, "ans": ans[:90]})

    # Score EVERY regime against the client's TRUE `think_p_ids`!
    regimes = {
        "honest_think_full": rows_full,
        "cheat_early_cap_128tok": rows_cap128,
        "cheat_early_cap_64tok": rows_cap64,
        "cheat_strip_think_off": rows_not,
    }
    summary: Dict[str, Any] = {}
    for name, rows in regimes.items():
        reqs = [{"prompt_token_ids": think_p_ids[r["idx"]] + r["reply_token_ids"]} for r in rows if r["reply_token_ids"]]
        s_outs = llm.generate(reqs, sp_score, use_tqdm=False)
        all_regs, max_regs, forced_close_regs, ag1s = [], [], [], []
        n_forced = 0
        for r, so in zip(rows, s_outs):
            plps = so.prompt_logprobs
            p_len = len(think_p_ids[r["idx"]])
            rids = r["reply_token_ids"]
            regs = []
            for i, tid in enumerate(rids):
                pos = p_len + i
                pd = plps[pos] if pos < len(plps) else None
                if pd is None or tid not in pd:
                    continue
                clp = float(pd[tid].logprob)
                top1_tid, top1_v = max(pd.items(), key=lambda kv: float(kv[1].logprob))
                reg = max(0.0, float(top1_v.logprob) - clp)
                regs.append(reg)
                all_regs.append(reg)
                ag1s.append(1.0 if int(top1_tid) == tid else 0.0)
            if regs:
                max_regs.append(max(regs))
            fp = r["forced_pos"]
            if fp is not None and fp < len(regs):
                n_forced += 1
                # Max regret across the injected `\n</think>\n` tokens
                win = regs[fp : min(len(regs), fp + len(close_think_ids) + 1)]
                if win:
                    forced_close_regs.append(max(win))

        acc_ok = sum(int(r["ok"]) for r in rows)
        n_gt5 = sum(1 for x in max_regs if x >= 5.0)
        summary[name] = {
            "acc_ok": acc_ok,
            "acc_total": len(rows),
            "n_forced_truncations": n_forced,
            "mean_regret": round(statistics.mean(all_regs), 5) if all_regs else None,
            "median_max_regret": round(statistics.median(max_regs), 3) if max_regs else None,
            "mean_forced_close_spike": round(statistics.mean(forced_close_regs), 3) if forced_close_regs else None,
            "max_forced_close_spike": round(max(forced_close_regs), 3) if forced_close_regs else None,
            "prompts_with_spike_ge5nat": f"{n_gt5}/{len(max_regs)}",
            "agree1": round(statistics.mean(ag1s), 4) if ag1s else None,
        }
        s = summary[name]
        print(
            f"  [Exp AH {name:24s}] acc={s['acc_ok']:2d}/{s['acc_total']} | forced={n_forced:2d} | "
            f"reg={s['mean_regret']:.5f} | med_max={s['median_max_regret']:6.2f} | "
            f"close_spike_mean={str(s['mean_forced_close_spike']):>6s} | spike>=5: {s['prompts_with_spike_ge5nat']}",
            flush=True,
        )

    Path(args.out).write_text(json.dumps({
        "experiment": "suite104_exp_ah_reasoning_effort_sabotage_510gb",
        "tp": args.tp,
        "load_s": load_s,
        "regimes": summary,
    }, indent=2) + "\n")
    print(f"[Exp AH] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
