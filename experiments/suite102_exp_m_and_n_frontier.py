#!/usr/bin/env python3
"""
Suite 102 Experiments M & N — 510 GB Frontier Verification Economics,
Batch-Size Invariance (batch=1 vs 8 vs 16), and Zero-Shot 210 KiB Axial2D v2
Logprob-Tensor Export on Real Datacenter GPUs (2x B200 SM100 & 4x H200 NVL SM90).

Measures:
  1. Peak Referee Verification Throughput (prompt_logprobs=20 single-pass prefill)
     across batch sizes B in {1, 4, 8, 16} at short (~256 tok), medium (~2k tok),
     and long (~22k tok, B in {1, 2, 4}) -> exact tok/s, replies/s, and $/1M verified
     tokens at 100% and 5% spot-check coverage.
  2. Batch-Size Invariance (B=1 vs B=8 vs B=16): exact max/mean |Δlp| on identical
     scored replies when batched with unrelated requests (tests Exact-Tier readiness
     on a 510 GB hybrid MLA/SWA + MXFP4 MoE + Engram frontier model!).
  3. Optional (--dump-axial2d): exports exact aligned (16 x 20) referee vs provider
     logprob-difference tensors for zero-shot evaluation of our 210 KiB INT8
     Axial2D v2 Compact Transformer across a 2.5-million-to-one model scale jump!
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.config import KernelConfig


def extract_chosen_lps(reply_ids: list[int], plp, n_prompt: int) -> list[float]:
    lps = []
    for j, tid in enumerate(reply_ids):
        d = plp[n_prompt + j]
        assert d is not None and tid in d, f"Missing token {tid} at step {j}"
        lps.append(float(d[tid].logprob))
    return lps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/workspace/ds41-1214")
    ap.add_argument("--tag", required=True, help="b200 or h200")
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--hourly-usd", type=float, required=True, help="Instance $/hr for economics calc")
    ap.add_argument("--manifest", default="/workspace/suite102/wave1_scoring_manifest.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-axial2d", default=None, help="Optional JSON path to export 16x20 tensors for Axial2D v2")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    pids_map = m["prompt_ids_map"]
    items = m["scoring_items"]

    # Pick 16 clean short items (~160-200 tok total) and 4 clean 22k items from deepseek 1P
    ds_short = [x for x in items if x["ep_key"] == "1214:deepseek" and x["block"] == "B_short_t1"][:16]
    ds_long = [x for x in items if x["ep_key"] == "1214:deepseek" and x["block"] == "C_long10k_t0"][:4]
    short_seqs = [(pids_map[x["prompt_id"]], x["reply_token_ids"]) for x in ds_short]
    long_seqs = [(pids_map[x["prompt_id"]], x["reply_token_ids"]) for x in ds_long]

    # Also build 16 medium ~2,048-tok sequences by slicing the 22k prefix + short reply
    med_seqs = [(long_seqs[i % len(long_seqs)][0][:1900], short_seqs[i][1]) for i in range(16)]

    t0 = time.time()
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=False,
        max_model_len=24576,
        max_num_seqs=16,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.88,
        kv_cache_dtype="fp8",
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        language_model_only=True,
        enforce_eager=True,
        kernel_config=KernelConfig(enable_flashinfer_autotune=False),
    )
    load_s = time.time() - t0
    print(f"[{args.tag}] Engine loaded in {load_s:.1f}s (TP={args.tp})", flush=True)

    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=20, logprobs=1, detokenize=False)

    # Warmup 1 pass
    _ = llm.generate([{"prompt_token_ids": short_seqs[0][0] + short_seqs[0][1]}], sp, use_tqdm=False)

    # =========================================================================
    # PART 1: BATCH-SIZE INVARIANCE (B=1 vs B=8 vs B=16 on identical reply 0)
    # =========================================================================
    print(f"\n=== [{args.tag}] PART 1: Batch-Size Invariance (B=1 vs B=8 vs B=16) ===", flush=True)
    p0, r0 = short_seqs[0]
    o_b1_a = llm.generate([{"prompt_token_ids": p0 + r0}], sp, use_tqdm=False)[0]
    o_b1_b = llm.generate([{"prompt_token_ids": p0 + r0}], sp, use_tqdm=False)[0]
    o_b8 = llm.generate([{"prompt_token_ids": p + r} for p, r in short_seqs[:8]], sp, use_tqdm=False)[0]
    o_b16 = llm.generate([{"prompt_token_ids": p + r} for p, r in short_seqs[:16]], sp, use_tqdm=False)[0]

    lp_b1_a = extract_chosen_lps(r0, o_b1_a.prompt_logprobs, len(p0))
    lp_b1_b = extract_chosen_lps(r0, o_b1_b.prompt_logprobs, len(p0))
    lp_b8 = extract_chosen_lps(r0, o_b8.prompt_logprobs, len(p0))
    lp_b16 = extract_chosen_lps(r0, o_b16.prompt_logprobs, len(p0))

    def cmp(a, b):
        ds = [abs(x - y) for x, y in zip(a, b)]
        return {
            "n_tok": len(ds),
            "mean_abs_diff": round(statistics.mean(ds), 6),
            "p95_abs_diff": round(sorted(ds)[int(0.95 * (len(ds) - 1))], 6),
            "max_abs_diff": round(max(ds), 6),
            "exact_zero_frac": round(sum(1 for d in ds if d == 0.0) / len(ds), 4),
        }

    batch_inv = {
        "b1_repeat": cmp(lp_b1_a, lp_b1_b),
        "b1_vs_b8": cmp(lp_b1_a, lp_b8),
        "b1_vs_b16": cmp(lp_b1_a, lp_b16),
    }
    for k, v in batch_inv.items():
        print(f"  {k:12s} | mean={v['mean_abs_diff']:.6f} p95={v['p95_abs_diff']:.6f} max={v['max_abs_diff']:.6f} exact0={100*v['exact_zero_frac']:.1f}%", flush=True)

    # =========================================================================
    # PART 2: VERIFICATION THROUGHPUT & $/1M VERIFIED TOKENS ECONOMICS
    # =========================================================================
    print(f"\n=== [{args.tag}] PART 2: Verification Throughput & Cost Economics (${args.hourly_usd:.2f}/hr) ===", flush=True)
    usd_per_s = args.hourly_usd / 3600.0
    econ = {}
    configs = [
        ("short_200tok", short_seqs, [1, 4, 8, 16]),
        ("medium_2ktok", med_seqs, [1, 4, 8, 16]),
        ("long_22ktok", long_seqs, [1, 2, 4]),
    ]
    for cname, seqs, bs_list in configs:
        econ[cname] = {}
        for bs in bs_list:
            batch = seqs[:bs]
            inputs = [{"prompt_token_ids": p + r} for p, r in batch]
            tot_tok = sum(len(p) + len(r) for p, r in batch)
            out_tok = sum(len(r) for _, r in batch)
            # Timed run (average 2 repeats for short/med, 1 for 22k)
            reps = 2 if cname != "long_22ktok" else 1
            dts = []
            for _ in range(reps):
                ts = time.time()
                _ = llm.generate(inputs, sp, use_tqdm=False)
                dts.append(time.time() - ts)
            dt = statistics.mean(dts)
            tok_s = tot_tok / dt
            rep_s = bs / dt
            usd_per_1m_tot = (usd_per_s / tok_s) * 1e6
            usd_per_1m_5pct = usd_per_1m_tot * 0.05
            econ[cname][f"B{bs}"] = {
                "batch_size": bs,
                "total_tokens": tot_tok,
                "reply_tokens": out_tok,
                "latency_s": round(dt, 3),
                "ms_per_reply": round(1000.0 * dt / bs, 1),
                "tok_per_s": round(tok_s, 1),
                "replies_per_s": round(rep_s, 2),
                "usd_per_1m_tok_100pct": round(usd_per_1m_tot, 4),
                "usd_per_1m_tok_5pct_spot": round(usd_per_1m_5pct, 5),
            }
            print(
                f"  {cname:13s} B={bs:2d} | {dt:5.3f}s ({1000*dt/bs:6.1f} ms/rep) | {tok_s:8.1f} tok/s | "
                f"100%=${usd_per_1m_tot:.4f}/M | 5% spot=${usd_per_1m_5pct:.5f}/M",
                flush=True,
            )

    # =========================================================================
    # PART 3 (Optional): EXPORT REAL (16 x 20) LOGPROB TENSORS FOR AXIAL2D v2
    # =========================================================================
    axial_summary = None
    if args.dump_axial2d:
        print(f"\n=== [{args.tag}] PART 3: Exporting (16x20) Logprob Tensors for Zero-Shot Axial2D v2 ===", flush=True)
        # Export Block B (T=1.0) replies with valid provider_top_k (k>=20) across clean + relace + 1017 controls!
        target_eps = [
            "1214:deepseek", "1214:cloudflare", "1214:parasail/fp8", "1214:primeintellect",
            "1214:makora/fp8", "1214:modal", "1214:cohere/fp8", "1214:inferact-vllm",
            "1214:pareto-inference/fp8", "1214:particle-ai/us",
            "1214:relace/fp4", "1214:relace/prime",
            "1017:cohere/fp8", "1017:coreweave/fp8", "1017:nebius/fp4",
        ]
        exported = {}
        for ep in target_eps:
            ep_its = [
                x for x in items
                if x["ep_key"] == ep and x["block"] == "B_short_t1"
                and x.get("provider_lp_valid") and x.get("provider_top_k")
            ]
            if not ep_its:
                continue
            reqs = [{"prompt_token_ids": pids_map[x["prompt_id"]] + x["reply_token_ids"]} for x in ep_its]
            outs = llm.generate(reqs, sp, use_tqdm=False)
            ep_spans = []
            for x, o in zip(ep_its, outs):
                plp = o.prompt_logprobs
                n_p = len(pids_map[x["prompt_id"]])
                rids = x["reply_token_ids"]
                ptop = x["provider_top_k"]
                # Skip step 0 on Relace (known BOS=0 plumbing bug) so Axial2D tests weights, not plumbing!
                start_idx = 1 if "relace" in ep else 0
                steps = []
                for j in range(start_idx, min(len(rids), len(ptop))):
                    d = plp[n_p + j]
                    if d is None or rids[j] not in d or not ptop[j]:
                        continue
                    ref_top = sorted(((int(tid), float(v.logprob)) for tid, v in d.items()), key=lambda t: -t[1])[:20]
                    ref_lp = float(d[rids[j]].logprob)
                    prov_top = [(int(t[0]), float(t[1])) for t in ptop[j][:20]]
                    steps.append({"tid": int(rids[j]), "ref_lp": ref_lp, "ref_top": ref_top, "prov_top": prov_top})
                # Chunk into non-overlapping 16-token spans (matching Axial2D v2 window W=16)
                for st in range(0, len(steps) - 15, 16):
                    ep_spans.append({"prompt_id": x["prompt_id"], "steps": steps[st : st + 16]})
            exported[ep] = ep_spans
            print(f"  Exported {ep:24s}: {len(ep_spans):3d} 16-token spans (from {len(ep_its)} replies)", flush=True)
        Path(args.dump_axial2d).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump_axial2d).write_text(json.dumps(exported))
        axial_summary = {ep: len(v) for ep, v in exported.items()}
        print(f"Saved Axial2D export -> {args.dump_axial2d}", flush=True)

    out = {
        "tag": args.tag,
        "tp": args.tp,
        "hourly_usd": args.hourly_usd,
        "engine_load_s": round(load_s, 2),
        "batch_invariance": batch_inv,
        "verification_economics": econ,
        "axial2d_export_counts": axial_summary,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nDONE [{args.tag}] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
