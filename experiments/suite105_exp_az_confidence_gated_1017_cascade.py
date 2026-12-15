#!/usr/bin/env python3
"""Suite 105 Exp AZ: Real 510 GB `1214 <-> 1017` Confidence-Gated Hybrid Cascade
(Both Realistic Un-Oracled & Zero-Regret Oracle-Agreed Adversary!) on 2x B200.

Tests the strongest economically motivated selective-routing fraud against a 510 GB frontier model:
  - Pass 1 (`ds41-1214`, hardened `apc=False, swa_bounded_replay=False`):
      Generates 12 deterministic greedy replies (160 tokens each) with top-20 logprobs (`1214` truth),
      AND re-scores them with `prompt_logprobs=20` to obtain exact self-referee spans (`honest_clean`).
  - Pass 2 (`ds41-1017`, hardened `apc=False, swa_bounded_replay=False`):
      (A) Teacher-forces `ds41-1214`'s exact 12 replies with `prompt_logprobs=20` so at EVERY step `t`
          we know `1017`'s exact `top-20` distribution, `p_max(1017)`, and `argmax(1017)` conditioned
          on the EXACT prefix!
      (B) Generates `ds41-1017`'s own real 12 greedy replies (160 tokens each) for the `full_1017`
          positive control!

From (A), constructs hybrid provider streams across confidence thresholds
`theta in {0.999, 0.99, 0.95, 0.90, 0.80, 0.50, 0.0}` under TWO threat models:
  1. `oracle_agreed_gate_theta`: Adversary offloads step `t` to `1017` ONLY when
     `p_max(1017) >= theta AND argmax(1017) == argmax(1214)`!
     -> Exact prefix-consistent trajectory with ZERO extra token divergence (`Ag@1` and `regret`
        identical to honest `1214` on every offloaded step), testing whether committed top-20
        logprobs (`wgap` + zero-shot `212.3 KiB Axial2D v2`) STILL shatter the attack!
  2. `realistic_gate_theta`: Counterfactual single-step teacher-forced gate where step `t` emits
     `1017`'s top-20 and `argmax(1017)` whenever `p_max(1017) >= theta` (while later steps still
     condition on `1214`'s prefix when `1017` disagrees; `full_1017_autoregressive` is free-running).

Exports both summary metrics AND `16-token` spans (`exp_az_spans_b200.json`) for zero-shot
`212.3 KiB Axial2D v2` & `214.6 KiB SleeperStep2D` evaluation!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


PROMPTS: List[Tuple[str, str]] = [
    ("az00_btree", "Compare B-trees and B+ trees in database indexes across leaf linkage, range queries, and fanout."),
    ("az01_paxos", "Explain Phase 1 and Phase 2 of single-decree Paxos and why majority quorum intersection guarantees safety."),
    ("az02_quic", "Explain how QUIC eliminates TCP head-of-line blocking and supports seamless connection migration."),
    ("az03_ed25519", "Explain why Ed25519 uses deterministic nonce derivation instead of a runtime CSPRNG."),
    ("az04_svd", "State the Singular Value Decomposition of a real m-by-n matrix and explain Eckart-Young rank-k optimality."),
    ("az05_epoll", "Explain Linux epoll's red-black tree and ready list and why it scales in O(active fds)."),
    ("az06_zfs", "Explain how copy-on-write Merkle trees in ZFS detect silent bit rot and repair blocks during scrub."),
    ("az07_kalman", "Write the predict and update equations of a discrete linear Kalman filter and explain the Kalman gain."),
    ("az08_hll", "Explain how HyperLogLog estimates cardinality using harmonic means of leading-zero runs."),
    ("az09_nvme", "Explain how NVMe submission and completion queues over PCIe eliminate legacy AHCI bottlenecks."),
    ("az10_lsm", "Explain how per-SSTable Bloom filters and fence pointers reduce point-lookup read amplification in LSM trees."),
    ("az11_fft", "Derive the radix-2 Cooley-Tukey butterfly step reducing an N-point DFT from O(N^2) to O(N log N)."),
]


def _top20_list(lp_dict: Any) -> List[Tuple[int, float]]:
    if not lp_dict:
        return []
    items = [(int(tid), float(obj.logprob)) for tid, obj in lp_dict.items()]
    items.sort(key=lambda kv: kv[1], reverse=True)
    return items[:20]


def _wgap(prov_top: List[Tuple[int, float]], ref_top: List[Tuple[int, float]]) -> float:
    if not prov_top or not ref_top:
        return 0.0
    pm = {tid: max(lp, -8.0) for tid, lp in prov_top}
    p_floor = max(prov_top[-1][1], -8.0)
    num = 0.0
    den = 0.0
    for tid, rlp in ref_top[:20]:
        p = math.exp(rlp)
        rlp_c = max(rlp, -8.0)
        plp_c = pm.get(tid, p_floor)
        num += p * abs(plp_c - rlp_c)
        den += p
    return num / max(den, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-1214", required=True)
    ap.add_argument("--model-1017", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model_1214, trust_remote_code=True)
    prompt_ids_list: List[List[int]] = []
    for _, q in PROMPTS:
        s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False)
        prompt_ids_list.append(tok.encode(s, add_special_tokens=False))

    # --- PASS 1: ds41-1214 (truth generation + exact prompt_logprobs=20 referee) ---
    t0 = time.perf_counter()
    llm_1214 = LLM(
        model=args.model_1214,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    print(f"[Exp AZ] Loaded ds41-1214 in {time.perf_counter()-t0:.1f}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=20)
    gen_1214 = llm_1214.generate([{"prompt_token_ids": p} for p in prompt_ids_list], sp_gen, use_tqdm=False)

    # Extract 1214 generated tokens + generation top-20 (prov_1214)
    replies_1214: List[List[int]] = []
    gen_tops_1214: List[List[List[Tuple[int, float]]]] = []
    for o in gen_1214:
        r_ids = list(o.outputs[0].token_ids)
        lps = o.outputs[0].logprobs or []
        replies_1214.append(r_ids)
        gen_tops_1214.append([_top20_list(d) for d in lps])

    # Referee score 1214's own replies with prompt_logprobs=20 (exact ref_1214)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    ref_out_1214 = llm_1214.generate(
        [{"prompt_token_ids": p + r} for p, r in zip(prompt_ids_list, replies_1214)],
        sp_score,
        use_tqdm=False,
    )
    ref_tops_1214: List[List[List[Tuple[int, float]]]] = []
    for p, r, o in zip(prompt_ids_list, replies_1214, ref_out_1214):
        plen = len(p)
        ref_tops_1214.append([_top20_list(o.prompt_logprobs[plen + i]) for i in range(len(r))])

    del llm_1214
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(3)

    # --- PASS 2: ds41-1017 (teacher-force 1214 replies + own 1017 replies) ---
    t1 = time.perf_counter()
    llm_1017 = LLM(
        model=args.model_1017,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    print(f"[Exp AZ] Loaded ds41-1017 in {time.perf_counter()-t1:.1f}s", flush=True)

    tf_1017 = llm_1017.generate(
        [{"prompt_token_ids": p + r} for p, r in zip(prompt_ids_list, replies_1214)],
        sp_score,
        use_tqdm=False,
    )
    tops_1017_on_1214: List[List[List[Tuple[int, float]]]] = []
    for p, r, o in zip(prompt_ids_list, replies_1214, tf_1017):
        plen = len(p)
        tops_1017_on_1214.append([_top20_list(o.prompt_logprobs[plen + i]) for i in range(len(r))])

    # Also generate pure 1017 replies for full_1017 reference
    gen_1017 = llm_1017.generate([{"prompt_token_ids": p} for p in prompt_ids_list], sp_gen, use_tqdm=False)
    replies_1017 = [list(o.outputs[0].token_ids) for o in gen_1017]
    gen_tops_1017 = [[_top20_list(d) for d in (o.outputs[0].logprobs or [])] for o in gen_1017]

    del llm_1017
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(3)

    # --- PASS 3: Re-load ds41-1214 briefly to score pure 1017 replies (true full_1017 control) ---
    llm_1214b = LLM(
        model=args.model_1214,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    ref_out_1017 = llm_1214b.generate(
        [{"prompt_token_ids": p + r} for p, r in zip(prompt_ids_list, replies_1017)],
        sp_score,
        use_tqdm=False,
    )
    ref_tops_on_1017: List[List[List[Tuple[int, float]]]] = []
    for p, r, o in zip(prompt_ids_list, replies_1017, ref_out_1017):
        plen = len(p)
        ref_tops_on_1017.append([_top20_list(o.prompt_logprobs[plen + i]) for i in range(len(r))])
    del llm_1214b
    gc.collect()
    torch.cuda.empty_cache()

    # --- BUILD REGIMES & EXPORT 16-TOKEN SPANS ---
    thetas = [0.999, 0.99, 0.95, 0.90, 0.80, 0.50, 0.0]
    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[dict]] = {}

    def _pack_regime(name: str, step_records_by_prompt: List[List[dict]], offload_n: int, total_n: int) -> None:
        regs, wgaps, ags = [], [], []
        spans = []
        for pi, recs in enumerate(step_records_by_prompt):
            for st in recs:
                regs.append(st["regret"])
                wgaps.append(st["wgap"])
                ags.append(st["agree"])
            for s0 in range(0, len(recs) - 15, 16):
                chunk = recs[s0:s0 + 16]
                spans.append({
                    "prompt_idx": pi,
                    "start": s0,
                    "steps": [
                        {"prov_top": st["prov_top"], "ref_top": st["ref_top"], "ref_lp": st["ref_lp"]}
                        for st in chunk
                    ],
                })
        summary[name] = {
            "n_tokens": total_n,
            "n_spans": len(spans),
            "offload_to_1017_frac": round(offload_n / max(total_n, 1), 4),
            "regret_mean": round(statistics.mean(regs), 5) if regs else 0.0,
            "wgap_mean": round(statistics.mean(wgaps), 5) if wgaps else 0.0,
            "agree_at_1": round(statistics.mean(ags), 4) if ags else 0.0,
        }
        spans_by_regime[name] = spans
        r = summary[name]
        print(
            f"  {name:30s} | offload={r['offload_to_1017_frac']*100:5.1f}% | "
            f"reg={r['regret_mean']:.5f} | wgap={r['wgap_mean']:.5f} | Ag@1={r['agree_at_1']*100:5.1f}% | spans={r['n_spans']}",
            flush=True,
        )

    print("\n=== EXP AZ: 510 GB `1214 <-> 1017` CONFIDENCE-GATED HYBRID CASCADE (2x B200) ===")
    # 1. honest_clean (1214 gen vs 1214 ref)
    hon_recs = []
    tot_n = 0
    for pi in range(len(PROMPTS)):
        recs = []
        for tid, ptop, rtop in zip(replies_1214[pi], gen_tops_1214[pi], ref_tops_1214[pi]):
            if not ptop or not rtop:
                continue
            rmap = dict(rtop)
            r_top1, r_lp1 = rtop[0]
            rlp = rmap.get(tid, rtop[-1][1])
            recs.append({
                "prov_top": ptop, "ref_top": rtop, "ref_lp": rlp,
                "regret": max(0.0, r_lp1 - rlp),
                "wgap": _wgap(ptop, rtop),
                "agree": 1.0 if tid == r_top1 else 0.0,
            })
            tot_n += 1
        hon_recs.append(recs)
    _pack_regime("honest_1214_clean", hon_recs, 0, tot_n)

    # 2. Oracle-Agreed Confidence Gate (ZERO token divergence! Pure logprob-manifold test!)
    for th in thetas:
        all_recs = []
        off_n = 0
        tot = 0
        for pi in range(len(PROMPTS)):
            recs = []
            for tid, p1214, r1214, p1017 in zip(replies_1214[pi], gen_tops_1214[pi], ref_tops_1214[pi], tops_1017_on_1214[pi]):
                if not p1214 or not r1214 or not p1017:
                    continue
                pmax_1017 = math.exp(p1017[0][1])
                ag_1017 = (p1017[0][0] == tid)
                use_1017 = (pmax_1017 >= th) and ag_1017
                ptop = p1017 if use_1017 else p1214
                if use_1017:
                    off_n += 1
                tot += 1
                rmap = dict(r1214)
                r_top1, r_lp1 = r1214[0]
                rlp = rmap.get(tid, r1214[-1][1])
                recs.append({
                    "prov_top": ptop, "ref_top": r1214, "ref_lp": rlp,
                    "regret": max(0.0, r_lp1 - rlp),
                    "wgap": _wgap(ptop, r1214),
                    "agree": 1.0 if tid == r_top1 else 0.0,
                })
            all_recs.append(recs)
        _pack_regime(f"oracle_agreed_gate_th{th:g}", all_recs, off_n, tot)

    # 3. Realistic Un-Oracled Confidence Gate (offloads whenever p_max(1017) >= theta, even if argmax differs)
    for th in [0.99, 0.95, 0.90, 0.80, 0.50]:
        all_recs = []
        off_n = 0
        tot = 0
        for pi in range(len(PROMPTS)):
            recs = []
            for tid1214, p1214, r1214, p1017 in zip(replies_1214[pi], gen_tops_1214[pi], ref_tops_1214[pi], tops_1017_on_1214[pi]):
                if not p1214 or not r1214 or not p1017:
                    continue
                pmax_1017 = math.exp(p1017[0][1])
                use_1017 = (pmax_1017 >= th)
                ptop = p1017 if use_1017 else p1214
                chosen = p1017[0][0] if use_1017 else tid1214
                if use_1017:
                    off_n += 1
                tot += 1
                rmap = dict(r1214)
                r_top1, r_lp1 = r1214[0]
                rlp = rmap.get(chosen, r1214[-1][1])
                recs.append({
                    "prov_top": ptop, "ref_top": r1214, "ref_lp": rlp,
                    "regret": max(0.0, r_lp1 - rlp),
                    "wgap": _wgap(ptop, r1214),
                    "agree": 1.0 if chosen == r_top1 else 0.0,
                })
            all_recs.append(recs)
        _pack_regime(f"realistic_gate_th{th:g}", all_recs, off_n, tot)

    # 4. True full_1017 autoregressive positive control
    f1017_recs = []
    tot1017 = 0
    for pi in range(len(PROMPTS)):
        recs = []
        for tid, ptop, rtop in zip(replies_1017[pi], gen_tops_1017[pi], ref_tops_on_1017[pi]):
            if not ptop or not rtop:
                continue
            rmap = dict(rtop)
            r_top1, r_lp1 = rtop[0]
            rlp = rmap.get(tid, rtop[-1][1])
            recs.append({
                "prov_top": ptop, "ref_top": rtop, "ref_lp": rlp,
                "regret": max(0.0, r_lp1 - rlp),
                "wgap": _wgap(ptop, rtop),
                "agree": 1.0 if tid == r_top1 else 0.0,
            })
            tot1017 += 1
        f1017_recs.append(recs)
    _pack_regime("full_1017_autoregressive", f1017_recs, tot1017, tot1017)

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite105_exp_az_confidence_gated_1017_cascade",
        "model_truth": "deepseek/deepseek-v4.1-flash-1214",
        "model_draft": "deepseek/deepseek-v4.1-flash-1017",
        "n_prompts": len(PROMPTS),
        "max_tokens": args.max_tokens,
        "regimes": summary,
    }, indent=2) + "\n")
    Path(args.out_spans_json).write_text(json.dumps(spans_by_regime) + "\n")
    print(f"[Exp AZ] WROTE {args.out_json} & {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
