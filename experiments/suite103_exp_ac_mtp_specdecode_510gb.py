#!/usr/bin/env python3
"""Suite 103 Exp AC: Native DeepSeek V4.1 `dspark` Speculative Decoding Verification on 510 GB.

Generates 24 unseen short prompts on 4x H200 NVL with `speculative_config={"method": "dspark",
"num_speculative_tokens": 3}` vs standard decode (subprocess-isolated boots), then scores BOTH under
the hardened standard referee!
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROMPTS_24 = [
    ("p00", "Explain the structural differences between B-trees and B+ trees, focusing on leaf-node linked lists, range scan efficiency, and fanout per disk page."),
    ("p01", "Write a clean Python implementation of Dijkstra's shortest-path algorithm using heapq with lazy deletion, and explain why negative edge weights break its greedy invariant."),
    ("p02", "Walk through Phase 1 (Prepare/Promise) and Phase 2 (Accept/Accepted) of single-decree Paxos and explain how majority quorum intersection guarantees safety."),
    ("p03", "Explain how a 4-level x86-64 page table translates a 48-bit virtual address, how the TLB caches translations, and what happens during a copy-on-write page fault."),
    ("p04", "Explain how QUIC eliminates TCP head-of-line blocking across multiplexed streams and how connection IDs allow seamless migration from Wi-Fi to cellular networks."),
    ("p05", "Explain why Ed25519 uses deterministic nonce derivation from a hash of the private key prefix and message rather than a runtime random number generator."),
    ("p06", "Contrast trace-based JIT compilation with method-based JIT compilation, highlighting polymorphic inline caches and deoptimization guards."),
    ("p07", "State the Singular Value Decomposition of a real m-by-n matrix and explain how truncating to the top k singular values gives the best rank-k Frobenius norm approximation."),
    ("p08", "Explain how a TAGE branch predictor combines bimodal base tables with geometrically indexed tagged tables to capture long global branch history."),
    ("p09", "Explain why password hashing requires a memory-hard KDF like Argon2id instead of iterated SHA-256, contrasting side-channel resistance in Argon2i versus Argon2d."),
    ("p10", "Explain why DNA polymerase synthesizes the leading strand continuously while the lagging strand requires RNA primers, Okazaki fragments, and DNA ligase."),
    ("p11", "Derive the radix-2 Cooley-Tukey butterfly step that reduces an N-point Discrete Fourier Transform from O(N^2) to O(N log N) operations."),
    ("p12", "Explain how copy-on-write Merkle trees in ZFS detect silent bit rot during reads and how scrub repairs corrupted blocks from redundant mirrors or RAID-Z parity."),
    ("p13", "Explain how HPACK header compression in HTTP/2 prevents CRIME-style side-channel attacks using static tables, dynamic tables, and canonical Huffman coding."),
    ("p14", "State the conditions under which a finite-state discrete-time Markov chain has a unique stationary distribution and converges to it from any starting state."),
    ("p15", "Explain the internal red-black tree and ready list used by Linux epoll, and why epoll scales in O(active fds) rather than O(total watched fds) like poll."),
    ("p16", "Explain how per-SSTable Bloom filters and fence pointers reduce point-lookup read amplification in RocksDB-style LSM trees."),
    ("p17", "Write out the predict and update equations of a linear discrete-time Kalman filter and explain the intuition behind the Kalman gain matrix."),
    ("p18", "Explain how WebAssembly linear memory bounds checking and structured control flow enable sandboxed near-native execution without relying on OS page faults alone."),
    ("p19", "Explain how a Chord DHT uses finger tables of size O(log N) to route key lookups in O(log N) hops around an identifier ring."),
    ("p20", "Contrast Hamming codes with BCH codes in terms of minimum distance, syndrome decoding, and multi-bit error correction capability."),
    ("p21", "Explain strict aliasing rules in C, why type punning through unrelated pointer casts invokes undefined behavior, and why memcpy is the portable idiom."),
    ("p22", "Explain why no heat engine operating between two thermal reservoirs can exceed Carnot efficiency, sketching the contradiction with the Clausius statement of the second law."),
    ("p23", "Explain how consistent hashing with virtual nodes minimizes key remapping when nodes join or leave a distributed cache cluster."),
]


def _gen(model: str, tp: int, use_mtp: bool, out_path: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    kw = dict(
        model=model,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    if use_mtp:
        kw["speculative_config"] = {"method": "dspark", "num_speculative_tokens": 3}
    t0 = time.perf_counter()
    llm = LLM(**kw)
    load_s = round(time.perf_counter() - t0, 2)

    reqs = []
    for _pid, txt in PROMPTS_24:
        msgs = [{"role": "user", "content": txt}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        except Exception:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        reqs.append(s)

    sp = SamplingParams(temperature=0.0, max_tokens=160)
    # Warmup 1 prompt, then time full 24-prompt batch (and B=1 latency on 4 prompts!)
    _ = llm.generate(reqs[:1], sp, use_tqdm=False)
    tb0 = time.perf_counter()
    outs = llm.generate(reqs, sp, use_tqdm=False)
    batch_s = round(time.perf_counter() - tb0, 3)

    t10 = time.perf_counter()
    for r in reqs[:4]:
        _ = llm.generate([r], sp, use_tqdm=False)
    b1_s = round((time.perf_counter() - t10) / 4.0, 3)

    rows = []
    tot_tok = 0
    for (pid, _), o in zip(PROMPTS_24, outs):
        r_ids = [t for t in list(o.outputs[0].token_ids) if t != tok.eos_token_id]
        tot_tok += len(r_ids)
        rows.append({
            "id": pid,
            "prompt_token_ids": list(o.prompt_token_ids),
            "reply_token_ids": r_ids,
            "text": o.outputs[0].text,
        })
    label = "mtp_spec2" if use_mtp else "standard"
    print(f"[Exp AC GEN {label:10s}] load={load_s}s | B=24: {batch_s}s ({tot_tok/batch_s:.1f} tok/s) | B=1: {b1_s}s/req ({160/b1_s:.1f} tok/s)", flush=True)
    out_path.write_text(json.dumps({
        "mode": label,
        "load_s": load_s,
        "batch24_s": batch_s,
        "batch24_tok_s": round(tot_tok / batch_s, 1),
        "b1_s_per_req": b1_s,
        "b1_tok_s": round(160.0 / b1_s, 1),
        "rows": rows,
    }, indent=2) + "\n")


def _score(model: str, tp: int, work_dir: Path, out_json: Path) -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    res = {}
    for mode in ("standard", "mtp_spec2"):
        d = json.loads((work_dir / f"gen_{mode}.json").read_text())
        rows = d["rows"]
        reqs = [{"prompt_token_ids": r["prompt_token_ids"] + r["reply_token_ids"]} for r in rows]
        outs = llm.generate(reqs, sp, use_tqdm=False)
        regs, ag1s = [], []
        n_miss = 0
        for r, o in zip(rows, outs):
            plps = o.prompt_logprobs
            p_len = len(r["prompt_token_ids"])
            for i, tid in enumerate(r["reply_token_ids"]):
                pos = p_len + i
                pd = plps[pos] if pos < len(plps) else None
                if pd is None or tid not in pd:
                    n_miss += 1
                    continue
                clp = float(pd[tid].logprob)
                top1_tid, top1_v = max(pd.items(), key=lambda kv: float(kv[1].logprob))
                regs.append(max(0.0, float(top1_v.logprob) - clp))
                ag1s.append(1.0 if int(top1_tid) == tid else 0.0)
        res[mode] = {
            "batch24_tok_s": d["batch24_tok_s"],
            "b1_tok_s": d["b1_tok_s"],
            "n_tok": len(regs),
            "n_missing": n_miss,
            "mean_regret": round(statistics.mean(regs), 5),
            "agree1": round(statistics.mean(ag1s), 4),
        }
        print(f"  [Exp AC SCORED {mode:10s}] reg={res[mode]['mean_regret']:.5f} | ag1={res[mode]['agree1']*100:.2f}% | B1={d['b1_tok_s']} tok/s | B24={d['batch24_tok_s']} tok/s", flush=True)

    # Compare exact token identity between standard and mtp_spec2!
    r_std = json.loads((work_dir / "gen_standard.json").read_text())["rows"]
    r_mtp = json.loads((work_dir / "gen_mtp_spec2.json").read_text())["rows"]
    exact_prompts = sum(1 for a, b in zip(r_std, r_mtp) if a["reply_token_ids"] == b["reply_token_ids"])
    res["exact_identical_prompts_std_vs_mtp"] = f"{exact_prompts}/{len(r_std)}"
    res["b1_speedup_x"] = round(res["mtp_spec2"]["b1_tok_s"] / max(res["standard"]["b1_tok_s"], 1e-6), 2)
    print(f"  [Exp AC] Exact identical replies std vs mtp_spec2: {exact_prompts}/{len(r_std)} | B=1 speedup: {res['b1_speedup_x']}x", flush=True)
    out_json.write_text(json.dumps({"experiment": "suite103_exp_ac_mtp_specdecode_510gb", **res}, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["run_all", "gen_std", "gen_mtp", "score"], default="run_all")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--work-dir", default="/workspace/exp_ac")
    ap.add_argument("--out", default="/workspace/exp_ac/exp_ac_mtp_specdecode_h200.json")
    args = ap.parse_args()
    wd = Path(args.work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    if args.action == "gen_std":
        _gen(args.model, args.tp, False, wd / "gen_standard.json")
    elif args.action == "gen_mtp":
        _gen(args.model, args.tp, True, wd / "gen_mtp_spec2.json")
    elif args.action == "score":
        _score(args.model, args.tp, wd, Path(args.out))
    else:
        for act in ("gen_std", "gen_mtp", "score"):
            rc = subprocess.call([
                sys.executable, __file__, "--action", act,
                "--model", args.model, "--tp", str(args.tp),
                "--work-dir", str(wd), "--out", args.out,
            ])
            if rc != 0:
                raise SystemExit(f"Exp AC step {act} failed rc={rc}")


if __name__ == "__main__":
    main()
