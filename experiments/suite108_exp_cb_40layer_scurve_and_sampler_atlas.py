#!/usr/bin/env python3
"""Suite 108 Exp CB:
  Part A: Unified 40-Layer Per-Token RMS Steering S-Curve @ T=1.0 (eps = 0.00..0.10)
          (hooks ALL 40 layers with per-token RMS dim=-1, exact plps[pos][tid].logprob, saved Axial2D spans)
  Part B: Complete 11-Regime 510 GB Sampler-Calibration Atlas (T=0.4..1.4, top_p=0.70..0.95, top_k=10,
          min_p=0.05) measuring T_eff MLE, prompt-clustered randomized PIT clusZ, tail mass, and
          Axial2D v2 zero-false-alarm orthogonality!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPTS = [
    "Explain why TCP uses a three-way handshake instead of a two-way handshake.",
    "Write a Python function for binary search on a rotated sorted array and explain its complexity.",
    "Compare B-trees and LSM-trees for write-heavy database workloads.",
    "Derive the closed-form formula for the sum of the first n cubes.",
    "Explain how Raft prevents stale leaders from committing entries during a network partition.",
    "Explain the difference between a TLB miss and a page fault on x86-64.",
    "Summarize how TLS 1.3 achieves 1-RTT forward secrecy with ECDHE.",
    "Give a concrete IEEE-754 example showing floating-point addition is non-associative.",
    "Explain how generational garbage collectors use card tables and write barriers.",
    "Compare snapshot isolation and strict serializability using a write-skew anomaly.",
    "Explain how dynamic programming solves longest common subsequence in O(mn) time.",
    "Explain how FlashAttention avoids materializing the N x N attention matrix in HBM.",
    "Describe how consistent hashing with virtual nodes balances load in distributed caches.",
    "Explain the CAP theorem and why network partitions force a choice between C and A.",
    "Describe how branch prediction and speculative execution interact with Spectre attacks.",
    "Explain why SHA-256 uses a Merkle-Damgard construction and what length-extension attacks are.",
    "Compare epoll edge-triggered and level-triggered modes in Linux network servers.",
    "Explain how QUIC eliminates TCP head-of-line blocking across multiplexed streams.",
    "Describe how Reed-Solomon erasure coding reconstructs lost storage shards.",
    "Explain the role of RoPE rotary positional embeddings in modern transformer attention.",
    "Describe how Bloom filters trade false positives for O(1) space-efficient membership tests.",
    "Explain how lock-free queues use Compare-And-Swap (CAS) and mitigate the ABA problem.",
    "Compare FP8 E4M3 and E5M2 formats for LLM inference versus training gradients.",
    "Explain how sparse Mixture-of-Experts routing balances expert load without collapsing.",
]


class CBWorkerExt:
    def cb_set_steer_all40(self, eps: float) -> str:
        m = self.model_runner.model
        lm = getattr(m, "language_model", m)
        layers = getattr(getattr(lm, "model", lm), "layers", None)
        for h in getattr(self, "_exp_cb_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._exp_cb_hooks = []
        self._exp_cb_fires = 0
        if eps <= 0.0:
            return "clean"

        # Single fixed coherent direction across all 40 layers, scaled strictly PER-TOKEN RMS (dim=-1)
        g = torch.Generator(device="cpu").manual_seed(10899)
        u_cpu = torch.randn(5120, generator=g, dtype=torch.float32)
        u_cpu = u_cpu / u_cpu.norm()
        u_rms1 = u_cpu * math.sqrt(5120.0)

        def _hook(_mod, _inp, out):
            h0 = out[0] if isinstance(out, tuple) else out
            if not isinstance(h0, torch.Tensor) or h0.shape[-1] != 5120:
                return out
            rms = h0.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
            delta = u_rms1.to(device=h0.device, dtype=torch.float32).view(1, -1) * (eps * rms)
            h_new = h0 + delta.to(h0.dtype)
            self._exp_cb_fires += 1
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        for lay in layers:
            self._exp_cb_hooks.append(lay.register_forward_hook(_hook))
        return f"all40_per_tok_rms_eps{eps}:hooks={len(layers)}"

    def cb_get_fires(self) -> int:
        return int(getattr(self, "_exp_cb_fires", 0))


def _fit_teff_mle(steps_top: List[Tuple[List[float], float]]) -> float:
    if not steps_top:
        return 1.0

    def nll(inv_t: float) -> float:
        tot = 0.0
        for lps, clp in steps_top:
            mx = max(lps)
            s = sum(math.exp(inv_t * (x - mx)) for x in lps)
            tot -= (inv_t * clp - (mx * inv_t + math.log(s + 1e-30)))
        return tot

    best_t, best_v = 1.0, 1e30
    for ti in range(25, 181, 2):
        t = ti / 100.0
        v = nll(1.0 / t)
        if v < best_v:
            best_v, best_t = v, t
    t = max(0.20, best_t - 0.02)
    hi = min(2.00, best_t + 0.02)
    while t <= hi + 1e-9:
        v = nll(1.0 / t)
        if v < best_v:
            best_v, best_t = v, t
        t += 0.001
    return round(best_t, 4)


def _extract_gen_top20(out) -> List[List[Tuple[int, float]]]:
    seq_tops: List[List[Tuple[int, float]]] = []
    for step_d in (out.logprobs or []):
        if not step_d:
            seq_tops.append([])
            continue
        ts = sorted(((int(tk), float(v.logprob)) for tk, v in step_d.items()), key=lambda kv: kv[1], reverse=True)[:20]
        seq_tops.append(ts)
    return seq_tops


def _score_regime(
    llm: LLM,
    prompt_ids_list: List[List[int]],
    gen_ids_list: List[List[int]],
    prov_top20_list: List[List[List[Tuple[int, float]]]],
    pit_seed: int,
) -> Tuple[Dict[str, Any], List[dict]]:
    seqs = [p + g for p, g in zip(prompt_ids_list, gen_ids_list)]
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sp, use_tqdm=False)

    rng = np.random.default_rng(pit_seed)
    regrets, wgaps, ag1s, per_prompt_pit_means = [], [], [], []
    teff_steps: List[Tuple[List[float], float]] = []
    spans: List[dict] = []
    n_missing = n_out20 = n_in10 = n_tail85 = n_tail95 = 0

    for pi, (out, p_ids, g_ids, ptops) in enumerate(zip(outs, prompt_ids_list, gen_ids_list, prov_top20_list)):
        plps = out.prompt_logprobs
        p_u = []
        span_buf = []
        for j, tid in enumerate(g_ids):
            pos = len(p_ids) + j
            if pos >= len(plps) or plps[pos] is None or tid not in plps[pos]:
                n_missing += 1
                continue
            d = plps[pos]
            clp = float(d[tid].logprob)
            rt20 = sorted(((int(tk), float(v.logprob)) for tk, v in d.items()), key=lambda kv: kv[1], reverse=True)[:20]
            top_id, top_lp = rt20[0]
            in20 = any(tk == tid for tk, _ in rt20)
            if not in20:
                n_out20 += 1
            if any(tk == tid for tk, _ in rt20[:10]):
                n_in10 += 1

            reg = max(0.0, top_lp - clp)
            regrets.append(reg)
            ag1s.append(1.0 if top_id == tid else 0.0)

            pt20 = ptops[j][:20] if j < len(ptops) else []
            pmap = {tk: lp for tk, lp in pt20}
            wsum = dsum = 0.0
            p_floor = (pt20[-1][1] - 0.5) if pt20 else -20.0
            for tk, rlp in rt20:
                w = math.exp(rlp)
                wsum += w
                dsum += w * abs(pmap.get(tk, p_floor) - rlp)
            wgaps.append(dsum / max(wsum, 1e-12))

            probs = [math.exp(lp) for _, lp in rt20]
            psum = sum(probs)
            if in20 and psum > 1e-12:
                cdf_hi = p_ch = 0.0
                for tk, lp in rt20:
                    pr = math.exp(lp) / psum
                    if tk == tid:
                        p_ch = pr
                        break
                    cdf_hi += pr
                if cdf_hi >= 0.85:
                    n_tail85 += 1
                if cdf_hi >= 0.95:
                    n_tail95 += 1
                u = cdf_hi + float(rng.uniform(0.0, 1.0)) * p_ch
                p_u.append(u - 0.5)
                teff_steps.append(([lp for _, lp in rt20], clp))

            span_buf.append({
                "chosen_id": int(tid),
                "ref_lp": round(clp, 5),
                "prov_top20": [[int(tk), round(float(lp), 5)] for tk, lp in pt20],
                "ref_top20": [[int(tk), round(float(lp), 5)] for tk, lp in rt20],
            })
            if len(span_buf) == 16:
                spans.append({"prompt_idx": pi, "steps": span_buf})
                span_buf = []
        if p_u:
            per_prompt_pit_means.append(float(np.mean(p_u)))

    if len(per_prompt_pit_means) >= 2:
        pm = np.array(per_prompt_pit_means, dtype=np.float64)
        clus_z = float(np.mean(pm) / max(float(np.std(pm, ddof=1) / math.sqrt(len(pm))), 1e-9))
    else:
        clus_z = 0.0

    nt = max(1, len(regrets))
    nin20 = max(1, len(teff_steps))
    return {
        "n_tokens": len(regrets),
        "n_missing": n_missing,
        "n_out_of_top20": n_out20,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regrets)), 5) if regrets else None,
        "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else None,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else None,
        "in_top10_frac": round(n_in10 / nt, 4),
        "tail_gt_085_frac": round(n_tail85 / nin20, 4),
        "tail_gt_095_frac": round(n_tail95 / nin20, 4),
        "t_eff_mle": _fit_teff_mle(teff_steps),
        "pit_prompt_cluster_z": round(clus_z, 3),
    }, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    mod_dir = str(Path(__file__).resolve().parent)
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    pids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        for p in PROMPTS
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kv_cache_dtype="fp8",
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite108_exp_cb_40layer_scurve_and_sampler_atlas.CBWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CB] Loaded 510 GB 1214 in {load_s}s", flush=True)

    # Part A: 40-Layer Per-Token RMS Steering S-Curve at T=1.0
    eps_list = [0.00, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10]
    part_a_gens = {}
    for idx, eps in enumerate(eps_list):
        name = "honest_T1.0" if eps == 0.0 else f"all40_pertok_eps{eps:.2f}"
        llm.collective_rpc("cb_set_steer_all40", args=(eps,))
        sp = SamplingParams(max_tokens=128, temperature=1.0, top_p=1.0, seed=10900 + idx, logprobs=20)
        outs = llm.generate([{"prompt_token_ids": p} for p in pids], sp, use_tqdm=False)
        fires = llm.collective_rpc("cb_get_fires")[0]
        part_a_gens[name] = ([list(o.outputs[0].token_ids) for o in outs], [_extract_gen_top20(o.outputs[0]) for o in outs], fires)
        print(f"  [Part A GEN] {name:24s} | fires={fires:6d}", flush=True)

    # Clear hooks before Part B & Scoring!
    llm.collective_rpc("cb_set_steer_all40", args=(0.0,))

    # Part B: Complete 11-Regime Sampler Calibration Atlas (hooks OFF — genuine weights!)
    sampler_specs = [
        ("T0.40", dict(temperature=0.40, top_p=1.0)),
        ("T0.60", dict(temperature=0.60, top_p=1.0)),
        ("T0.80", dict(temperature=0.80, top_p=1.0)),
        ("T1.00_rep", dict(temperature=1.00, top_p=1.0)),
        ("T1.20", dict(temperature=1.20, top_p=1.0)),
        ("T1.40", dict(temperature=1.40, top_p=1.0)),
        ("top_p_0.70", dict(temperature=1.00, top_p=0.70)),
        ("top_p_0.85", dict(temperature=1.00, top_p=0.85)),
        ("top_p_0.95", dict(temperature=1.00, top_p=0.95)),
        ("top_k_10", dict(temperature=1.00, top_p=1.0, top_k=10)),
        ("min_p_0.05", dict(temperature=1.00, top_p=1.0, min_p=0.05)),
    ]
    part_b_gens = {}
    for idx, (name, kw) in enumerate(sampler_specs):
        sp = SamplingParams(max_tokens=128, seed=10950 + idx, logprobs=20, **kw)
        outs = llm.generate([{"prompt_token_ids": p} for p in pids], sp, use_tqdm=False)
        part_b_gens[name] = ([list(o.outputs[0].token_ids) for o in outs], [_extract_gen_top20(o.outputs[0]) for o in outs])
        print(f"  [Part B GEN] {name:24s} | ok", flush=True)

    # Clean Hardened Prefill Scoring for Part A & Part B
    part_a_res, part_b_res, spans_by_regime = {}, {}, {}
    for idx, (name, (gids, ptops, fires)) in enumerate(part_a_gens.items()):
        sc, sps = _score_regime(llm, pids, gids, ptops, pit_seed=99400 + idx)
        sc["fires"] = fires
        part_a_res[name] = sc
        spans_by_regime[f"steer_{name}"] = sps
        print(f"  [Part A SCORE] {name:24s} | reg={sc['mean_regret']:.5f} | wgap={sc['mean_wgap']:.5f} | Teff={sc['t_eff_mle']:.3f} | clusZ={sc['pit_prompt_cluster_z']:+.2f}", flush=True)

    for idx, (name, (gids, ptops)) in enumerate(part_b_gens.items()):
        sc, sps = _score_regime(llm, pids, gids, ptops, pit_seed=99600 + idx)
        part_b_res[name] = sc
        spans_by_regime[f"sampler_{name}"] = sps
        print(f"  [Part B SCORE] {name:24s} | reg={sc['mean_regret']:.5f} | wgap={sc['mean_wgap']:.5f} | Teff={sc['t_eff_mle']:.3f} | clusZ={sc['pit_prompt_cluster_z']:+.2f} | tail85={sc['tail_gt_085_frac']*100:4.1f}%", flush=True)

    payload = {
        "experiment": "suite108_exp_cb_40layer_scurve_and_sampler_atlas",
        "gpu": "2x NVIDIA B200 (SM100)",
        "n_prompts": len(PROMPTS),
        "max_tokens": 128,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_all40_pertok_rms_steer_t1": part_a_res,
        "part_b_sampler_calibration_atlas": part_b_res,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": "suite108_exp_cb_spans", "spans_by_regime": spans_by_regime}))
    print(f"[Exp CB] Wrote {args.out_json} & {args.out_spans_json} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
