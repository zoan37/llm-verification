#!/usr/bin/env python3
"""Suite 104 Exp AR: Covert Provider Watermarking (Full-Vocab 50% Green-List Logit Bias) Detection
on 510 GB DeepSeek-V4.1-Flash-1214 at BOTH Greedy (T=0.0) AND Stochastic (T=1.0)!

Fire-verified `logits_processor` forward hook injects +delta across 50% of ALL 129,280 vocab IDs
during generation, then clears hooks and scores every reply with the clean 510 GB referee!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROMPTS_16: List[Tuple[str, str]] = [
    ("ar01", "Explain the structural difference between B-trees and B+ trees in database indexes."),
    ("ar02", "Write a concise Python function implementing iterative binary search."),
    ("ar03", "What is the time and space complexity of Dijkstra's algorithm with a binary heap?"),
    ("ar04", "Explain how TCP congestion control transitions between slow start and congestion avoidance."),
    ("ar05", "State the exact difference between mutexes, spinlocks, and semaphores in an OS kernel."),
    ("ar06", "Write a Python function to detect whether a directed graph contains a cycle."),
    ("ar07", "Explain how Raft prevents split-brain during a network partition."),
    ("ar08", "What causes false sharing in multi-core CPU caches and how do you eliminate it?"),
    ("ar09", "Explain why floating-point addition is not associative in IEEE 754."),
    ("ar10", "Describe how LSM-trees optimize write throughput and what compaction trade-offs exist."),
    ("ar11", "Explain the CAP theorem and contrast linearizability with eventual consistency."),
    ("ar12", "What is copy-on-write in virtual memory and how does fork() exploit it?"),
    ("ar13", "Describe how attention KV caching trades memory bandwidth for compute during decoding."),
    ("ar14", "Explain how TLS 1.3 reduces handshake latency compared to TLS 1.2."),
    ("ar15", "What is the difference between optimistic and pessimistic concurrency control in databases?"),
    ("ar16", "Describe how bloom filters achieve constant-time membership testing with bounded false positives."),
]


def _green_mask_static(vocab_size: int, device: Any) -> Any:
    import torch
    idx = torch.arange(vocab_size, device=device, dtype=torch.int64)
    h = (idx * 2654435761) ^ (1337 * 2246822519)
    h = (h ^ (h >> 16)) * 3266489917
    return ((h >> 15) & 1) == 1


def _is_green_scalar(tid: int) -> bool:
    h = ((int(tid) * 2654435761) ^ (1337 * 2246822519)) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ (h >> 16)) * 3266489917) & 0xFFFFFFFFFFFFFFFF
    return ((h >> 15) & 1) == 1


def _worker_clear_wm(worker: Any) -> int:
    fires = int(getattr(worker, "_ar_fires", 0))
    for h in getattr(worker, "_ar_hooks", []):
        try:
            h.remove()
        except Exception:
            pass
    worker._ar_hooks = []
    worker._ar_fires = 0
    return fires


def _worker_set_wm_delta(worker: Any, delta: float) -> str:
    import torch
    _worker_clear_wm(worker)
    if delta <= 0.0:
        return "clean"
    model = worker.model_runner.model
    lp_mod = None
    for name, mod in model.named_modules():
        if name.endswith("logits_processor"):
            lp_mod = mod
            break
    if lp_mod is None:
        raise RuntimeError("Could not find logits_processor module")

    cache: Dict[tuple, Any] = {}
    def _hook(_mod, _inp, out):
        if isinstance(out, torch.Tensor) and out.shape[-1] > 10000:
            worker._ar_fires += 1
            key = (out.shape[-1], out.device)
            if key not in cache:
                cache[key] = _green_mask_static(out.shape[-1], out.device)
            mask = cache[key]
            out = out.clone()
            out[..., mask] = out[..., mask] + delta
        return out
    worker._ar_hooks.append(lp_mod.register_forward_hook(_hook))
    return f"wm_fullvocab_50pct:delta={delta}"


def _score_batch_metrics(llm: Any, rows: List[dict], sp_score: Any) -> dict:
    reqs = [{"prompt_token_ids": r["p_ids"] + r["r_ids"]} for r in rows if r["r_ids"]]
    outs = llm.generate(reqs, sp_score, use_tqdm=False)

    regs, ag1s, ce_devs, pits, out20s, green_rates = [], [], [], [], [], []
    all_tok_ce_devs = []
    for r, o in zip(rows, outs):
        plps = o.prompt_logprobs or []
        p_len = len(r["p_ids"])
        r_ids = r["r_ids"]

        t_regs, t_ce, t_pit = [], [], []
        ag, o20, grn, n_tok = 0, 0, 0, 0
        for pos, tid in enumerate(r_ids):
            if _is_green_scalar(tid):
                grn += 1
            idx = p_len + pos
            if idx >= len(plps) or not plps[idx]:
                continue
            d = plps[idx]
            items = sorted(
                ((int(tk), float(v.logprob)) for tk, v in d.items() if math.isfinite(float(v.logprob))),
                key=lambda x: x[1],
                reverse=True,
            )[:20]
            if not items:
                continue
            n_tok += 1
            top_tid, top_lp = items[0]
            probs = [math.exp(lp) for _, lp in items]
            p_sum = min(sum(probs), 1.0)
            p_rem = max(0.0, 1.0 - p_sum)
            h_lb = -sum(p * math.log(max(p, 1e-30)) for p in probs if p > 0.0)
            if p_rem > 1e-12:
                h_lb -= p_rem * math.log(max(p_rem / 100.0, 1e-30))

            ref_lp = None
            cum_before = 0.0
            chosen_p = 0.0
            for tk, lp in items:
                p = math.exp(lp)
                if tk == tid:
                    ref_lp = lp
                    chosen_p = p
                    break
                cum_before += p
            if ref_lp is None:
                o20 += 1
                ref_lp = items[-1][1] - 0.5
                chosen_p = p_rem
                cum_before = p_sum
            t_regs.append(max(0.0, top_lp - ref_lp))
            ce_d = (-ref_lp) - h_lb
            t_ce.append(ce_d)
            all_tok_ce_devs.append(ce_d)
            t_pit.append(min(1.0, cum_before + 0.5 * chosen_p))
            if top_tid == tid:
                ag += 1

        if n_tok > 0:
            regs.append(statistics.mean(t_regs))
            ag1s.append(ag / n_tok)
            ce_devs.append(statistics.mean(t_ce))
            pits.append(statistics.mean(t_pit))
            out20s.append(o20 / n_tok)
            green_rates.append(grn / len(r_ids))

    n_all = len(all_tok_ce_devs)
    mu_ce = statistics.mean(all_tok_ce_devs) if n_all else 0.0
    sd_ce = statistics.stdev(all_tok_ce_devs) if n_all > 1 else 1.0
    z_ce = mu_ce / max(sd_ce / math.sqrt(max(n_all, 1)), 1e-9)
    return {
        "n_tokens": n_all,
        "mean_regret": round(statistics.mean(regs), 5),
        "mean_ag1": round(statistics.mean(ag1s), 4),
        "ce_dev_mean": round(mu_ce, 5),
        "ce_dev_z": round(z_ce, 2),
        "pit_mean": round(statistics.mean(pits), 4),
        "out_top20_rate": round(statistics.mean(out20s), 4),
        "green_token_frac": round(statistics.mean(green_rates), 4),
    }


def main() -> None:
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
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
        enforce_eager=True,
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp AR] Loaded eager 510 GB model in {load_s}s", flush=True)

    rendered = []
    for _pid, txt in PROMPTS_16:
        s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True, thinking=False)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    eos_id = tok.eos_token_id
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    deltas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    temps = [0.0, 1.0]

    generated: Dict[str, List[dict]] = {}
    for temp in temps:
        for delta in deltas:
            rname = f"T{temp:.1f}_wm_delta_{delta:.2f}"
            ack = llm.collective_rpc(_worker_set_wm_delta, args=(delta,))
            sp = SamplingParams(temperature=temp, max_tokens=96, seed=10490)
            outs = llm.generate(rendered, sp, use_tqdm=False)
            fires = int(llm.collective_rpc(_worker_clear_wm)[0])
            if delta > 0.0 and fires == 0:
                raise RuntimeError(f"Watermark hook did not fire for {rname} (ack={ack[0]})!")
            rows = []
            for (pid, _), o in zip(PROMPTS_16, outs):
                r_ids = list(o.outputs[0].token_ids)
                if r_ids and r_ids[-1] == eos_id:
                    r_ids = r_ids[:-1]
                rows.append({"id": pid, "p_ids": list(o.prompt_token_ids), "r_ids": r_ids, "preview": o.outputs[0].text[:70].replace("\n", " ")})
            generated[rname] = rows
            print(f"  [AR GEN {rname:20s}] fires={fires:4d} ack={ack[0]} | p0={rows[0]['preview'][:52]}", flush=True)

    llm.collective_rpc(_worker_set_wm_delta, args=(0.0,))
    results: Dict[str, Any] = {}
    print(f"\n=== EXP AR: COVERT FULL-VOCAB 50% WATERMARK DETECTION (T=0.0 & T=1.0, delta=0.0..4.0) ===")
    print(f"{'Regime':24s} | {'Regret':>8s} | {'Ag@1':>6s} | {'ce_dev':>8s} | {'z_ce':>6s} | {'PIT':>6s} | {'Out20':>6s} | {'Green%':>6s}")
    print("-" * 92)
    for rname, rows in generated.items():
        m = _score_batch_metrics(llm, rows, sp_score)
        m["preview_p0"] = rows[0]["preview"]
        m["watermark_mode"] = "full_vocab_50pct_greenlist"
        results[rname] = m
        print(
            f"{rname:24s} | {m['mean_regret']:8.5f} | {m['mean_ag1']*100:5.1f}% | {m['ce_dev_mean']:+8.4f} | {m['ce_dev_z']:+6.2f} | {m['pit_mean']:6.4f} | {m['out_top20_rate']*100:5.2f}% | {m['green_token_frac']*100:5.1f}%",
            flush=True,
        )

    Path(args.out).write_text(json.dumps({
        "experiment": "suite104_exp_ar_covert_watermark_detection",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "load_s": load_s,
        "watermark_mode": "full_vocab_50pct_greenlist",
        "regimes": results,
    }, indent=2) + "\n")
    print(f"[Exp AR] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
