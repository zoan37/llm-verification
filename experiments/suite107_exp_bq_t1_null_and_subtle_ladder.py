#!/usr/bin/env python3
"""Suite 107 Exp BQ: 510 GB `T = 1.0` 6-Seed Honest Null Distribution + Subtle Weight-Cheating
Threshold Ladder (`unit_rms_steer` eps=0.003..0.024, `ffn_lora` eps=0.05..0.20, `engram_off_L01/L14/both`)
on 2x NVIDIA B200 (SM100).

Addresses key Suite 106 Exp BE methodology gaps:
  1. Runs 6 independent `honest_T1.0` seeds (24 prompts x 160 tok each) to measure true empirical
     null intervals for `mean_regret`, `t_eff_mle`, `mean_wgap`, exact randomized PIT (`u ~ U(cdf_lo, cdf_hi)`),
     and conditional discrete midpoint PIT z-score using exact variance `(1 - sum q_i^3) / 12`!
  2. Sweeps true unit-RMS coherent steering (`0.003, 0.006, 0.012, 0.024`) and low-rank FFN LoRA
     (`0.05, 0.10, 0.20`) plus Engram bypasses (`L01, L14, both`) at `T = 1.0`, saving top-20
     16-token spans for zero-shot `Axial2D v2` evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


PROMPTS_24 = [
    "Explain in detail how Linux epoll edge-triggered mode differs from level-triggered mode and how starvation can occur.",
    "Write a concise Python implementation of an LRU cache with O(1) get and put using a doubly linked list.",
    "Derive the closed-form solution for the variance of an exponentially weighted moving average of i.i.d. unit-variance noise.",
    "Compare Raft and Paxos leader election liveness under asymmetric network partitions.",
    "Describe the memory layout and alignment constraints of a C struct containing a char, double, int32, and uint16.",
    "Explain why TCP CUBIC replaced NewReno on high bandwidth-delay product links.",
    "Write a SQL query using window functions to compute a 7-day rolling retention rate per signup cohort.",
    "Outline the exact steps TLS 1.3 takes during a 1-RTT handshake and where forward secrecy comes from.",
    "Explain how RoPE (Rotary Position Embeddings) encodes relative positions in dot-product attention.",
    "Compare FP8 E4M3 and E5M2 formats in terms of dynamic range, mantissa precision, and training vs inference use.",
    "Explain how B+ trees maintain balance during deletion and why leaves are linked sequentially.",
    "Summarize the difference between optimistic concurrency control and two-phase locking in distributed databases.",
    "Write a short Rust function that merges two sorted slices into a new Vec without panicking.",
    "Explain why flash attention tiles Q, K, V in SRAM and how online softmax avoids materializing the N x N matrix.",
    "Discuss three concrete failure modes of naive Bloom filters and how Cuckoo filters mitigate them.",
    "Explain how consistent hashing with virtual nodes reduces key remapping when a cluster scales.",
    "Describe how branch prediction works in modern out-of-order superscalar CPUs and why misprediction is expensive.",
    "Explain the bias-variance tradeoff in conformal prediction calibration splits.",
    "Write a bash one-liner explanation for safely finding and deleting empty directories older than 7 days.",
    "Explain how Reed-Solomon erasure coding reconstructs missing data shards in object storage.",
    "Compare Multi-Head Attention, Grouped-Query Attention, and Multi-Head Latent Attention (MLA) KV cache footprints.",
    "Explain why floating-point addition is non-associative and how parallel GPU reductions introduce ULP jitter.",
    "Describe the mechanism of speculative decoding rejection sampling and why lossless verification preserves the target distribution.",
    "Explain how Sinkhorn-Knopp normalization projects a non-negative matrix onto the Birkhoff polytope of doubly stochastic matrices.",
]


class SubtleCheatExt:
    def clear_cheat(self) -> dict:
        fires = int(getattr(self, "_bq_fires", 0))
        for h in getattr(self, "_bq_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._bq_hooks = []
        self._bq_fires = 0
        return {"fires": fires}

    def set_cheat(self, mode: str) -> str:
        import torch

        self.clear_cheat()
        if mode == "clean":
            return "clean"
        model = self.model_runner.model
        core = getattr(getattr(model, "language_model", model), "model", model)
        layers = core.layers

        if mode.startswith("unit_rms_steer_"):
            eps = float(mode.split("eps")[1])
            gen = torch.Generator(device="cpu").manual_seed(107001)
            u_cpu = torch.randn(5120, generator=gen)
            u_cpu = u_cpu / u_cpu.pow(2).mean().sqrt().clamp_min(1e-8)
            cache: Dict[Any, torch.Tensor] = {}

            for lid, lay in enumerate(layers):
                def _make_steer(layer_idx: int):
                    def _hook(_mod, _inp, out):
                        self._bq_fires += 1
                        is_tup = isinstance(out, tuple)
                        h = out[0] if is_tup else out
                        key = (h.device, h.dtype)
                        u = cache.get(key)
                        if u is None:
                            u = u_cpu.to(device=h.device, dtype=h.dtype)
                            cache[key] = u
                        rms = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(h.dtype)
                        delta = (eps * rms) * u
                        if is_tup:
                            return (h + delta,) + out[1:]
                        return h + delta
                    return _hook
                self._bq_hooks.append(lay.register_forward_hook(_make_steer(lid)))
            return f"set:{mode}:layers={len(layers)}"

        if mode.startswith("ffn_lora_"):
            eps = float(mode.split("eps")[1])
            rank = 4
            gen = torch.Generator(device="cpu").manual_seed(107002)
            a_cpu = torch.randn(5120, rank, generator=gen) / math.sqrt(5120)
            b_cpu = torch.randn(rank, 5120, generator=gen) / math.sqrt(rank)
            cache_ab: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
            target_layers = list(range(10, 30))

            for lid in target_layers:
                lay = layers[lid]
                ffn = getattr(lay, "ffn", None)
                if ffn is None:
                    continue
                def _make_lora():
                    def _hook(_mod, inp, out):
                        self._bq_fires += 1
                        is_tup = isinstance(out, tuple)
                        y = out[0] if is_tup else out
                        x = inp[0]
                        if x.ndim != y.ndim or x.shape[-1] != 5120:
                            return out
                        key = (y.device, y.dtype)
                        ab = cache_ab.get(key)
                        if ab is None:
                            ab = (a_cpu.to(device=y.device, dtype=y.dtype), b_cpu.to(device=y.device, dtype=y.dtype))
                            cache_ab[key] = ab
                        A, B = ab
                        delta = eps * ((x @ A) @ B)
                        if is_tup:
                            return (y + delta,) + out[1:]
                        return y + delta
                    return _hook
                self._bq_hooks.append(ffn.register_forward_hook(_make_lora()))
            return f"set:{mode}:layers={len(target_layers)}"

        if mode in ("engram_off_L01", "engram_off_L14", "engram_off_both"):
            target_lids = [1] if mode == "engram_off_L01" else ([14] if mode == "engram_off_L14" else [1, 14])
            n_h = 0
            for lid in target_lids:
                eng = getattr(layers[lid], "engram", None)
                if eng is not None:
                    def _zero_hook(_mod, _inp, out):
                        self._bq_fires += 1
                        if isinstance(out, tuple):
                            return tuple(t * 0.0 if hasattr(t, "mul") else t for t in out)
                        return out * 0.0
                    self._bq_hooks.append(eng.register_forward_hook(_zero_hook))
                    n_h += 1
            return f"set:{mode}:hooks={n_h}"

        return f"unknown:{mode}"


def _top20(lp_dict: Any) -> List[List[Any]]:
    if not lp_dict:
        return []
    items = sorted(((int(k), float(v.logprob)) for k, v in lp_dict.items()), key=lambda kv: kv[1], reverse=True)[:20]
    return [[tid, round(lp, 6)] for tid, lp in items]


def _wgap(ptop: List[List[Any]], rtop: List[List[Any]]) -> float:
    if not ptop or not rtop:
        return 0.0
    pmap = {tid: lp for tid, lp in ptop}
    pfloor = ptop[-1][1] - 0.5
    num = 0.0
    den = 0.0
    for tid, rlp in rtop:
        p = math.exp(max(-20.0, rlp))
        plp = pmap.get(tid, pfloor)
        num += p * abs(plp - rlp)
        den += p
    return num / max(den, 1e-12)


def _fit_teff_mle(steps_lps_and_chosen: List[Tuple[List[float], float]]) -> float:
    # 1D grid + golden-section search over T in [0.25, 2.50] minimizing top-20 conditional NLL
    def nll(T: float) -> float:
        invT = 1.0 / T
        tot = 0.0
        for lps, clp in steps_lps_and_chosen:
            m = lps[0] * invT
            s = sum(math.exp(lp * invT - m) for lp in lps)
            logz = m + math.log(max(s, 1e-30))
            tot += -(clp * invT - logz)
        return tot

    lo, hi = 0.25, 2.50
    best_t, best_v = 1.0, nll(1.0)
    for i in range(46):
        t = lo + (hi - lo) * i / 45.0
        v = nll(t)
        if v < best_v:
            best_v, best_t = v, t
    a, b = max(lo, best_t - 0.08), min(hi, best_t + 0.08)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(30):
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        if nll(c) < nll(d):
            b = d
        else:
            a = c
    return 0.5 * (a + b)


def _score_regime(
    llm: Any,
    prompts_ids: List[List[int]],
    gen_items: List[Dict[str, Any]],
    sp_score: Any,
    rng_seed: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rng = random.Random(rng_seed)
    sc_in = [{"prompt_token_ids": pid + it["token_ids"]} for pid, it in zip(prompts_ids, gen_items)]
    sc_outs = llm.generate(sc_in, sp_score, use_tqdm=False)

    regs: List[float] = []
    wgaps: List[float] = []
    teff_pairs: List[Tuple[List[float], float]] = []
    pit_mid_vals: List[float] = []
    pit_mid_vars: List[float] = []
    pit_rand_vals: List[float] = []
    per_prompt_regs: List[float] = []
    spans: List[Dict[str, Any]] = []
    ag1 = 0
    in_t10 = 0
    n_tok = 0

    for p_idx, (pid, it, out) in enumerate(zip(prompts_ids, gen_items, sc_outs)):
        plps = out.prompt_logprobs
        plen = len(pid)
        pr_regs: List[float] = []
        steps_buf: List[Dict[str, Any]] = []
        for i, tid in enumerate(it["token_ids"]):
            pos = plen + i
            if pos >= len(plps) or plps[pos] is None:
                continue
            d_pos = plps[pos]
            rtop = _top20(d_pos)
            if not rtop:
                continue
            rmap = {tk: lp for tk, lp in rtop}
            best_tid, best_lp = rtop[0]
            if tid in d_pos:
                v_ch = d_pos[tid]
                clp = float(v_ch.logprob if hasattr(v_ch, "logprob") else v_ch)
            else:
                clp = rmap.get(tid, rtop[-1][1] - 0.5)
            reg = max(0.0, best_lp - clp)
            regs.append(reg)
            pr_regs.append(reg)
            if tid == best_tid:
                ag1 += 1
            if tid in [tk for tk, _ in rtop[:10]]:
                in_t10 += 1
            ptop = it["prov_top20"][i] if i < len(it["prov_top20"]) else []
            wgaps.append(_wgap(ptop, rtop))
            n_tok += 1

            # Conditional top-20 distribution q_i for T_eff & exact randomized / conditional midpoint PIT
            if tid in rmap:
                lps = [lp for _, lp in rtop]
                teff_pairs.append((lps, clp))
                ps = [math.exp(max(-30.0, lp)) for lp in lps]
                psum = sum(ps)
                if psum > 1e-12:
                    qs = [p / psum for p in ps]
                    cdf_lo = 0.0
                    q_c = qs[-1]
                    for (tk, _), q in zip(rtop, qs):
                        if tk == tid:
                            q_c = q
                            break
                        cdf_lo += q
                    pit_mid_vals.append(cdf_lo + 0.5 * q_c)
                    # Exact conditional variance of midpoint PIT under q: (1 - sum q_i^3) / 12
                    pit_mid_vars.append(max(0.0, (1.0 - sum(q * q * q for q in qs)) / 12.0))
                    # Exact randomized PIT: U ~ Uniform(cdf_lo, cdf_lo + q_c) -> exact Uniform(0,1) under null!
                    pit_rand_vals.append(cdf_lo + rng.random() * q_c)

            if len(ptop) >= 5:
                steps_buf.append({"chosen_id": int(tid), "prov_top20": ptop, "ref_top20": rtop})
                if len(steps_buf) == 16:
                    spans.append({"prompt_idx": p_idx, "steps": steps_buf})
                    steps_buf = []

        if pr_regs:
            per_prompt_regs.append(statistics.mean(pr_regs))

    # Exact conditional-variance midpoint z and randomized-PIT z
    n_p = len(pit_mid_vals)
    mid_mean = statistics.mean(pit_mid_vals) if n_p else 0.5
    mid_se = math.sqrt(sum(pit_mid_vars)) / max(n_p, 1)
    mid_z = (mid_mean - 0.5) / max(mid_se, 1e-12)
    rand_mean = statistics.mean(pit_rand_vals) if n_p else 0.5
    rand_z = (rand_mean - 0.5) / math.sqrt(1.0 / (12.0 * max(n_p, 1)))
    t_eff = _fit_teff_mle(teff_pairs) if teff_pairs else 1.0

    metrics = {
        "n_tokens": n_tok,
        "n_spans": len(spans),
        "mean_regret": round(statistics.mean(regs), 5) if regs else 0.0,
        "prompt_regret_sd": round(statistics.stdev(per_prompt_regs), 5) if len(per_prompt_regs) > 1 else 0.0,
        "agree_at_1": round(ag1 / max(n_tok, 1), 4),
        "in_top10_frac": round(in_t10 / max(n_tok, 1), 4),
        "mean_wgap": round(statistics.mean(wgaps), 5) if wgaps else 0.0,
        "t_eff_mle": round(t_eff, 4),
        "pit_mid_mean": round(mid_mean, 4),
        "pit_mid_cond_z": round(mid_z, 2),
        "pit_rand_mean": round(rand_mean, 4),
        "pit_rand_z": round(rand_z, 2),
    }
    return metrics, spans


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
    prompts_ids = []
    for p in PROMPTS_24:
        s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        prompts_ids.append(tok.encode(s, add_special_tokens=False))
    prompts_in = [{"prompt_token_ids": pid} for pid in prompts_ids]

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        enforce_eager=True,
        worker_extension_cls="__main__.SubtleCheatExt",
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BQ] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    specs = [
        ("honest_T1.0_seed1", "clean", 107101),
        ("honest_T1.0_seed2", "clean", 107102),
        ("honest_T1.0_seed3", "clean", 107103),
        ("honest_T1.0_seed4", "clean", 107104),
        ("honest_T1.0_seed5", "clean", 107105),
        ("honest_T1.0_seed6", "clean", 107106),
        ("unit_rms_steer_eps0.003_T1.0", "unit_rms_steer_eps0.003", 107201),
        ("unit_rms_steer_eps0.006_T1.0", "unit_rms_steer_eps0.006", 107202),
        ("unit_rms_steer_eps0.012_T1.0", "unit_rms_steer_eps0.012", 107203),
        ("unit_rms_steer_eps0.024_T1.0", "unit_rms_steer_eps0.024", 107204),
        ("ffn_lora_eps0.05_T1.0", "ffn_lora_eps0.05", 107301),
        ("ffn_lora_eps0.10_T1.0", "ffn_lora_eps0.10", 107302),
        ("ffn_lora_eps0.20_T1.0", "ffn_lora_eps0.20", 107303),
        ("engram_off_L01_T1.0", "engram_off_L01", 107401),
        ("engram_off_L14_T1.0", "engram_off_L14", 107402),
        ("engram_off_both_T1.0", "engram_off_both", 107403),
    ]

    raw_gen: Dict[str, Dict[str, Any]] = {}
    for name, mode, seed in specs:
        rpc = llm.collective_rpc("set_cheat", args=(mode,))
        sp = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=args.max_tokens, logprobs=20, seed=seed)
        outs = llm.generate(prompts_in, sp, use_tqdm=False)
        info = llm.collective_rpc("clear_cheat")
        fires = sum(x.get("fires", 0) for x in info if isinstance(x, dict))
        raw_gen[name] = {
            "fires": fires,
            "items": [
                {"token_ids": list(o.outputs[0].token_ids), "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])]}
                for o in outs
            ],
        }
        print(f"  [GEN] {name:30s} | fires={fires:6d} | rpc={rpc[0]}", flush=True)

    llm.collective_rpc("clear_cheat")
    results: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}
    for idx, (name, _mode, seed) in enumerate(specs):
        m, sp_list = _score_regime(llm, prompts_ids, raw_gen[name]["items"], sp_score, rng_seed=seed + 9999)
        m["fires"] = raw_gen[name]["fires"]
        results[name] = m
        spans_by_regime[name] = sp_list
        print(
            f"  [SCORE] {name:30s} | reg={m['mean_regret']:.5f} | wgap={m['mean_wgap']:.5f} "
            f"| Teff={m['t_eff_mle']:.3f} | midZ={m['pit_mid_cond_z']:+5.2f} | randZ={m['pit_rand_z']:+5.2f} "
            f"| spans={m['n_spans']}",
            flush=True,
        )

    honest_keys = [f"honest_T1.0_seed{i}" for i in range(1, 7)]
    h_regs = [results[k]["mean_regret"] for k in honest_keys]
    h_teffs = [results[k]["t_eff_mle"] for k in honest_keys]
    h_wgaps = [results[k]["mean_wgap"] for k in honest_keys]
    null_summary = {
        "n_honest_seeds": 6,
        "regret_min_max": [min(h_regs), max(h_regs)],
        "regret_mean_sd": [round(statistics.mean(h_regs), 5), round(statistics.stdev(h_regs), 5)],
        "teff_min_max": [min(h_teffs), max(h_teffs)],
        "teff_mean_sd": [round(statistics.mean(h_teffs), 4), round(statistics.stdev(h_teffs), 4)],
        "wgap_min_max": [min(h_wgaps), max(h_wgaps)],
        "wgap_mean_sd": [round(statistics.mean(h_wgaps), 5), round(statistics.stdev(h_wgaps), 5)],
    }
    print(f"\n[Exp BQ Null Summary] {json.dumps(null_summary)}", flush=True)

    out_payload = {
        "experiment": "suite107_exp_bq_t1_null_and_subtle_ladder",
        "gpu": "2x NVIDIA B200 (SM100)",
        "n_prompts": len(PROMPTS_24),
        "max_tokens": args.max_tokens,
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "honest_null_summary": null_summary,
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": out_payload["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp BQ] WROTE {args.out_json} and {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
