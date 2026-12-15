#!/usr/bin/env python3
"""Suite 106 Exp BJ: 510 GB DeepSeek-V4.1 Native 3-Layer MTP Speculative Decoding Audit —
Lossless `standard` vs Production vLLM Lossy Entropy-Gated `fly` Rejection Sampling (2x B200).

DeepSeek-V4.1-Flash ships 3 native Multi-Token Prediction (MTP) speculative draft layers
(`num_nextn_predict_layers = 3`) inside its 510 GB checkpoint. High-speed cloud tiers rely on
MTP speculative decoding to multiply decode throughput — and vLLM 0.35.0 ships BOTH:
  - `rejection_sample_method = "standard"` (exact lossless rejection sampling)
  - `rejection_sample_method = "fly"` (lossy entropy-gated speculative acceptance with
    `fly_entropy_threshold`, accepting draft tokens on-the-fly to boost tok/s!)

This experiment tests 4 real production serving configs across 16 diverse prompts x 160 tokens
at BOTH greedy `T=0.0` AND stochastic `T=1.0` on 2x B200 (SM100):
  1. `no_spec_baseline`    (non-speculative 510 GB 1214 ground truth + referee!)
  2. `mtp3_standard`       (honest lossless 3-layer MTP, `rejection_sample_method="standard"`)
  3. `mtp3_fly_t0.3`       (lossy FLy default `fly_entropy_threshold=0.3`, `fly_window_size=2`)
  4. `mtp3_fly_t0.05`      (aggressive FLy `fly_entropy_threshold=0.05`, `fly_window_size=2` — note:
                            in vLLM FLy, `entropy >= fly_entropy_threshold` triggers FLy acceptance,
                            so lower threshold = more aggressive lossy acceptance!)
  5. `mtp3_fly_t0.8`       (conservative FLy `fly_entropy_threshold=0.8`, `fly_window_size=2`)

Measures exact wall-clock throughput (`tok/s` & speedup), clean non-speculative referee regret,
`Ag@1`, `max_spike`, `wgap`, `T=1.0` `T_eff` / `PIT`, AND exports 16-token committed top-20 spans
for zero-shot `212.3 KiB Axial2D v2`!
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

import torch


PROMPTS: List[Tuple[str, str]] = [
    ("bj00_code", "Write a clean Python implementation of Dijkstra's shortest path algorithm using `heapq` with type annotations."),
    ("bj01_sys", "Explain how Linux io_uring eliminates syscall overhead via shared submission and completion ring buffers."),
    ("bj02_math", "Prove concisely that sqrt(2) is irrational and explain why the proof fails for sqrt(4)."),
    ("bj03_hist", "Summarize the causes and outcomes of the 1648 Peace of Westphalia in 5 concise sentences."),
    ("bj04_ml", "Compare Multi-Head Attention, Grouped-Query Attention, and Multi-Head Latent Attention (MLA) in KV-cache memory."),
    ("bj05_story", "Write a 150-word atmospheric scene of a submarine crew detecting an unexplained sonar ping beneath Arctic ice."),
    ("bj06_bio", "Explain how mRNA vaccines instruct ribosomes to synthesize spike antigens without altering genomic DNA."),
    ("bj07_rust", "Write a Rust function that merges two sorted `Vec<i32>` slices in O(n+m) time without cloning."),
    ("bj08_econ", "Explain the difference between fiscal policy and monetary policy during a liquidity trap."),
    ("bj09_chem", "Explain why diamond is an electrical insulator while graphite conducts electricity despite both being pure carbon."),
    ("bj10_sec", "Explain how constant-time HMAC comparison prevents timing side-channel attacks in web authentication."),
    ("bj11_astro", "Explain why Type Ia supernovae serve as standardizable candles for measuring cosmic expansion."),
    ("bj12_sql", "Explain the difference between a covering index and a composite index in PostgreSQL query planning."),
    ("bj13_phil", "Contrast utilitarianism and Kantian deontology using the classic trolley dilemma in 4 sentences."),
    ("bj14_net", "Explain how QUIC solves head-of-line blocking compared to TCP+TLS 1.3."),
    ("bj15_json", "Output a concise technical summary of Raft leader election, log replication, and safety guarantees."),
]


def _top20(d: Any) -> List[Tuple[int, float]]:
    if not d:
        return []
    xs = [(int(tid), float(obj.logprob)) for tid, obj in d.items()]
    xs.sort(key=lambda kv: kv[1], reverse=True)
    return xs[:20]


def _wgap(ptop: List[Tuple[int, float]], rtop: List[Tuple[int, float]]) -> float:
    if not ptop or not rtop:
        return 0.0
    pm = {tid: max(lp, -8.0) for tid, lp in ptop}
    pf = max(ptop[-1][1], -8.0)
    num = den = 0.0
    for tid, rlp in rtop[:20]:
        p = math.exp(rlp)
        num += p * abs(pm.get(tid, pf) - max(rlp, -8.0))
        den += p
    return num / max(den, 1e-12)


def _run_gen_mode(
    model_path: str,
    tp: int,
    prompt_ids_list: List[List[int]],
    max_tokens: int,
    spec_cfg: Dict[str, Any] | None,
) -> Dict[str, Any]:
    from vllm import LLM, SamplingParams

    kwargs: Dict[str, Any] = dict(
        model=model_path,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    if spec_cfg is not None:
        kwargs["speculative_config"] = spec_cfg

    t_load0 = time.perf_counter()
    llm = LLM(**kwargs)
    load_s = time.perf_counter() - t_load0

    # Warmup 1 short call so timing reflects steady-state decode
    llm.generate([{"prompt_token_ids": prompt_ids_list[0]}], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)

    out_modes: Dict[str, Any] = {"load_s": round(load_s, 1)}
    for tag, temp, seed in [("T0", 0.0, 10680), ("T1", 1.0, 10681)]:
        sp = SamplingParams(temperature=temp, max_tokens=max_tokens, logprobs=20, seed=seed)
        t0 = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids_list], sp, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        items = [
            {
                "token_ids": list(o.outputs[0].token_ids),
                "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])],
            }
            for o in outs
        ]
        ntok = sum(len(x["token_ids"]) for x in items)
        out_modes[tag] = {
            "gen_s": round(elapsed, 3),
            "n_tokens": ntok,
            "tok_per_s": round(ntok / max(elapsed, 1e-6), 1),
            "items": items,
        }

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(3)
    return out_modes


def _score_items(
    llm_ref: Any,
    SamplingParams: Any,
    prompt_ids_list: List[List[int]],
    items: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    inputs = [{"prompt_token_ids": p + it["token_ids"]} for p, it in zip(prompt_ids_list, items)]
    outs = llm_ref.generate(inputs, SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20), use_tqdm=False)

    regs: List[float] = []
    wgaps: List[float] = []
    p_max: List[float] = []
    ag1_hits = 0
    n_tok = 0
    spans: List[Dict[str, Any]] = []
    t_est_tokens: List[Tuple[float, List[float]]] = []
    head_pits: List[float] = []

    for p_idx, (p_ids, it, out) in enumerate(zip(prompt_ids_list, items, outs)):
        plps = out.prompt_logprobs
        plen = len(p_ids)
        pr = []
        steps_buf = []
        for i, tid in enumerate(it["token_ids"]):
            pos = plen + i
            if pos >= len(plps) or plps[pos] is None:
                continue
            rtop = _top20(plps[pos])
            if not rtop:
                continue
            top1_tid, top1_lp = rtop[0]
            clp = float(plps[pos][tid].logprob) if tid in plps[pos] else rtop[-1][1]
            reg = max(0.0, top1_lp - clp)
            regs.append(reg)
            pr.append(reg)
            if tid == top1_tid:
                ag1_hits += 1
            rank_pos = next((idx for idx, (t, _) in enumerate(rtop) if t == tid), 20)
            if rank_pos < 20:
                probs = [math.exp(lp) for _, lp in rtop]
                ps = sum(probs)
                if ps > 0.50:
                    head_pits.append((sum(probs[:rank_pos]) + 0.5 * probs[rank_pos]) / max(ps, 1e-12))
                t_est_tokens.append((clp, [lp for _, lp in rtop]))
            ptop = it["prov_top20"][i] if i < len(it["prov_top20"]) else []
            if ptop:
                wgaps.append(_wgap(ptop, rtop))
                steps_buf.append({"chosen_id": int(tid), "prov_top20": ptop, "ref_top20": rtop})
            n_tok += 1
        p_max.append(max(pr) if pr else 0.0)
        usable = steps_buf[1:]
        for s0 in range(0, len(usable) - 15, 16):
            spans.append({"prompt_idx": p_idx, "prompt_id": PROMPTS[p_idx][0], "steps": usable[s0:s0 + 16]})

    # T_eff MLE
    def _nll(temp: float) -> float:
        inv_t = 1.0 / temp
        tot = 0.0
        for clp, lps in t_est_tokens:
            m = max(lp * inv_t for lp in lps)
            lse = m + math.log(sum(math.exp(lp * inv_t - m) for lp in lps))
            tot -= (clp * inv_t - lse)
        return tot

    a, b = 0.25, 2.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = _nll(c), _nll(d)
    for _ in range(32):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a); fc = _nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a); fd = _nll(d)
    t_eff = 0.5 * (a + b)

    return {
        "n_tokens": n_tok,
        "n_spans_16tok": len(spans),
        "mean_regret": round(statistics.mean(regs), 5) if regs else None,
        "agree_at_1": round(ag1_hits / max(n_tok, 1), 4),
        "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
        "max_spike": round(max(p_max), 3) if p_max else 0.0,
        "mean_wgap": round(statistics.mean(wgaps), 5) if wgaps else None,
        "head_pit_mean": round(statistics.mean(head_pits), 4) if head_pits else None,
        "t_eff_mle": round(t_eff, 4),
    }, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_ids_list = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False), add_special_tokens=False)
        for _, q in PROMPTS
    ]

    t0 = time.perf_counter()
    spec_modes = [
        ("dspark3_standard", {"method": "dspark", "num_speculative_tokens": 3, "rejection_sample_method": "standard"}),
        ("dspark3_fly_t0.3", {"method": "dspark", "num_speculative_tokens": 3, "rejection_sample_method": "fly", "fly_entropy_threshold": 0.3, "fly_window_size": 2}),
        ("dspark3_fly_t0.05", {"method": "dspark", "num_speculative_tokens": 3, "rejection_sample_method": "fly", "fly_entropy_threshold": 0.05, "fly_window_size": 2}),
    ]

    generated: Dict[str, Any] = {}
    for mname, scfg in spec_modes:
        print(f"[Exp BJ] Running speculative mode: {mname} ...", flush=True)
        try:
            generated[mname] = _run_gen_mode(args.model, args.tp, prompt_ids_list, args.max_tokens, scfg)
            print(
                f"  [GEN] {mname:16s} | T0={generated[mname]['T0']['tok_per_s']} tok/s | T1={generated[mname]['T1']['tok_per_s']} tok/s",
                flush=True,
            )
        except Exception as e:
            print(f"  [ERR] {mname}: {e}", flush=True)
            generated[mname] = {"error": str(e)}

    # Load clean non-speculative 510 GB 1214 ONCE for baseline generation + exact scoring of ALL modes!
    print("[Exp BJ] Loading clean non-speculative 510 GB 1214 referee...", flush=True)
    llm_ref = LLM(
        model=args.model,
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
    llm_ref.generate([{"prompt_token_ids": prompt_ids_list[0]}], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    base_rec: Dict[str, Any] = {}
    for tag, temp, seed in [("T0", 0.0, 10680), ("T1", 1.0, 10681)]:
        tb = time.perf_counter()
        outs = llm_ref.generate([{"prompt_token_ids": p} for p in prompt_ids_list], SamplingParams(temperature=temp, max_tokens=args.max_tokens, logprobs=20, seed=seed), use_tqdm=False)
        el = time.perf_counter() - tb
        items = [
            {"token_ids": list(o.outputs[0].token_ids), "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])]}
            for o in outs
        ]
        ntok = sum(len(x["token_ids"]) for x in items)
        base_rec[tag] = {"gen_s": round(el, 3), "n_tokens": ntok, "tok_per_s": round(ntok / max(el, 1e-6), 1), "items": items}
    generated["no_spec_baseline"] = base_rec
    print(f"  [GEN] no_spec_baseline | T0={base_rec['T0']['tok_per_s']} tok/s | T1={base_rec['T1']['tok_per_s']} tok/s", flush=True)

    results: Dict[str, Any] = {}
    spans_out: Dict[str, List[Dict[str, Any]]] = {}
    order = ["no_spec_baseline"] + [m[0] for m in spec_modes]
    print(f"\n{'Mode':18s} | {'T0 tok/s':>8s} | {'T0 Reg':>7s} | {'T0 Ag1':>6s} | {'T0 Max':>6s} | {'T0 Wgap':>7s} | {'T1 Reg':>7s} | {'T1 Teff':>7s} | {'T1 Wgap':>7s}")
    print("-" * 102)
    for mname in order:
        rec = generated[mname]
        if "error" in rec:
            results[mname] = rec
            continue
        s_t0, sp_t0 = _score_items(llm_ref, SamplingParams, prompt_ids_list, rec["T0"]["items"])
        s_t1, sp_t1 = _score_items(llm_ref, SamplingParams, prompt_ids_list, rec["T1"]["items"])
        s_t0["tok_per_s"] = rec["T0"]["tok_per_s"]
        s_t0["gen_s"] = rec["T0"]["gen_s"]
        s_t1["tok_per_s"] = rec["T1"]["tok_per_s"]
        s_t1["gen_s"] = rec["T1"]["gen_s"]
        results[mname] = {"T0": s_t0, "T1": s_t1}
        spans_out[f"{mname}_T0"] = sp_t0
        spans_out[f"{mname}_T1"] = sp_t1
        print(
            f"{mname:18s} | {s_t0['tok_per_s']:8.1f} | {s_t0['mean_regret']:7.5f} | {s_t0['agree_at_1']*100:5.1f}% | "
            f"{s_t0['max_spike']:6.2f} | {s_t0['mean_wgap']:7.4f} | {s_t1['mean_regret']:7.5f} | "
            f"{s_t1['t_eff_mle']:7.4f} | {s_t1['mean_wgap']:7.4f}",
            flush=True,
        )

    out_payload = {
        "experiment": "suite106_exp_bj_mtp_spec_decode_audit",
        "gpu": "2x NVIDIA B200 (SM100)",
        "n_prompts": len(PROMPTS),
        "max_tokens": args.max_tokens,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "modes": results,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": out_payload["experiment"], "spans_by_mode": spans_out}))
    print(f"\n[Exp BJ] WROTE {args.out_json} and {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
