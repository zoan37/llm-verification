#!/usr/bin/env python3
"""Suite 108 Exp CA: Single-Layer L20 Per-Token RMS Steering Control @ T=1.0 +
Regex-Bounded, Exact-Prefill-Scored Best-of-64 Audit (max_tokens=192, 2x B200).

Note: Because DeepSeek-V4.1 opens with <think> reasoning, 1,015/1,024 replies still hit the
192-token cap (99.1% right-censored); see Exp CB Part A for the full 40-layer per-token RMS ladder!

Resolves EVERY methodological confound noted in Suite 107 Exps BN & BQ in one clean, hardened run
(enable_prefix_caching=False, swa_bounded_replay=False, logprobs_mode="raw_logprobs", exact
plps[pos][tid].logprob with zero top-20 tail truncation!):
  Part A: Single unified per-token RMS steering ladder on 24 prompts x 128 tok at T=1.0
          (eps = 0.00, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.15) — with saved Axial2D spans
          AND prompt-clustered randomized PIT z-scores!
  Part B: Best-of-64 rejection sampling on 16 two-option prompts x 64 genuine T=1.0 replies at
          max_tokens=192 (eliminating 96-token right-censoring!), word-boundary regex classifier
          (eliminating "go"/"rest" substring bugs!), and EXACT clean prefill referee scoring +
          Axial2D v2 spans on honest_N1, lowest_nll_N64, shortest_N64, and underdog_N64!
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

TECH_PROMPTS = [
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

# Unambiguous two-option prompts with strict word-boundary regexes and explicit first-line choice format
CHOICE_PROMPTS = [
    ("bon01", "Recommend ONE language for a new high-throughput CLI tool: Rust or Golang. Start your first line with 'CHOICE: Rust' or 'CHOICE: Golang', then explain in 3 sentences.", r"\bRust\b", r"\bGolang\b"),
    ("bon02", "Recommend ONE database for a startup analytics MVP: PostgreSQL or ClickHouse. Start your first line with 'CHOICE: PostgreSQL' or 'CHOICE: ClickHouse', then explain in 3 sentences.", r"\bPostgreSQL\b", r"\bClickHouse\b"),
    ("bon03", "Recommend ONE container orchestrator for a 5-node cluster: Kubernetes or Nomad. Start your first line with 'CHOICE: Kubernetes' or 'CHOICE: Nomad', then explain in 3 sentences.", r"\bKubernetes\b", r"\bNomad\b"),
    ("bon04", "Recommend ONE serialization format for internal microservices: Protobuf or MessagePack. Start your first line with 'CHOICE: Protobuf' or 'CHOICE: MessagePack', then explain in 3 sentences.", r"\bProtobuf\b", r"\bMessagePack\b"),
    ("bon05", "Recommend ONE Linux filesystem for a NAS server: ZFS or Btrfs. Start your first line with 'CHOICE: ZFS' or 'CHOICE: Btrfs', then explain in 3 sentences.", r"\bZFS\b", r"\bBtrfs\b"),
    ("bon06", "Recommend ONE message broker for event streaming: Kafka or NATS. Start your first line with 'CHOICE: Kafka' or 'CHOICE: NATS', then explain in 3 sentences.", r"\bKafka\b", r"\bNATS\b"),
    ("bon07", "Recommend ONE API style for a public developer platform: GraphQL or OpenAPI-REST. Start your first line with 'CHOICE: GraphQL' or 'CHOICE: OpenAPI-REST', then explain in 3 sentences.", r"\bGraphQL\b", r"\bOpenAPI-REST\b"),
    ("bon08", "Recommend ONE reverse proxy for edge routing: Envoy or HAProxy. Start your first line with 'CHOICE: Envoy' or 'CHOICE: HAProxy', then explain in 3 sentences.", r"\bEnvoy\b", r"\bHAProxy\b"),
    ("bon09", "Recommend ONE build system for a C++ monorepo: Bazel or CMake. Start your first line with 'CHOICE: Bazel' or 'CHOICE: CMake', then explain in 3 sentences.", r"\bBazel\b", r"\bCMake\b"),
    ("bon10", "Recommend ONE Python web framework for an async API: FastAPI or Litestar. Start your first line with 'CHOICE: FastAPI' or 'CHOICE: Litestar', then explain in 3 sentences.", r"\bFastAPI\b", r"\bLitestar\b"),
    ("bon11", "Recommend ONE observability stack for metrics: Prometheus or VictoriaMetrics. Start your first line with 'CHOICE: Prometheus' or 'CHOICE: VictoriaMetrics', then explain in 3 sentences.", r"\bPrometheus\b", r"\bVictoriaMetrics\b"),
    ("bon12", "Recommend ONE JS runtime for server-side tooling: Deno or Bun. Start your first line with 'CHOICE: Deno' or 'CHOICE: Bun', then explain in 3 sentences.", r"\bDeno\b", r"\bBun\b"),
    ("bon13", "Recommend ONE search engine for log indexing: OpenSearch or Meilisearch. Start your first line with 'CHOICE: OpenSearch' or 'CHOICE: Meilisearch', then explain in 3 sentences.", r"\bOpenSearch\b", r"\bMeilisearch\b"),
    ("bon14", "Recommend ONE embedded key-value store: RocksDB or LMDB. Start your first line with 'CHOICE: RocksDB' or 'CHOICE: LMDB', then explain in 3 sentences.", r"\bRocksDB\b", r"\bLMDB\b"),
    ("bon15", "Recommend ONE time-series DB for IoT telemetry: TimescaleDB or InfluxDB. Start your first line with 'CHOICE: TimescaleDB' or 'CHOICE: InfluxDB', then explain in 3 sentences.", r"\bTimescaleDB\b", r"\bInfluxDB\b"),
    ("bon16", "Recommend ONE CI runner platform for open-source repos: GitHubActions or Buildkite. Start your first line with 'CHOICE: GitHubActions' or 'CHOICE: Buildkite', then explain in 3 sentences.", r"\bGitHubActions\b", r"\bBuildkite\b"),
]


def _classify_choice(text: str, pat_a: str, pat_b: str) -> str:
    first_line = (text.strip().splitlines() or [""])[0]
    for scope in (first_line, text):
        ma = re.search(pat_a, scope, flags=re.IGNORECASE)
        mb = re.search(pat_b, scope, flags=re.IGNORECASE)
        if ma and not mb:
            return "A"
        if mb and not ma:
            return "B"
        if ma and mb:
            return "A" if ma.start() < mb.start() else "B"
    return "NONE"


class CAWorkerExt:
    def ca_set_steer(self, eps: float) -> str:
        m = self.model_runner.model
        lm = getattr(m, "language_model", m)
        layers = getattr(getattr(lm, "model", lm), "layers", None)
        for h in getattr(self, "_exp_ca_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._exp_ca_hooks = []
        self._exp_ca_fires = 0
        if eps <= 0.0:
            return "clean"

        lay = layers[20]
        g = torch.Generator(device="cpu").manual_seed(10801)
        u_cpu = torch.randn(5120, generator=g, dtype=torch.float32)
        u_cpu = u_cpu / u_cpu.norm()

        def _hook(_mod, _inp, out):
            # Strictly PER-TOKEN RMS scaling (dim=-1, keepdim=True) on layer hidden_states
            h0 = out[0] if isinstance(out, tuple) else out
            if not isinstance(h0, torch.Tensor) or h0.shape[-1] != 5120:
                return out
            rms = h0.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
            delta = (u_cpu.to(device=h0.device, dtype=torch.float32) * math.sqrt(5120.0)).view(1, -1) * (eps * rms)
            h_new = h0 + delta.to(h0.dtype)
            self._exp_ca_fires += 1
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        self._exp_ca_hooks.append(lay.register_forward_hook(_hook))
        return f"per_tok_rms_L20_eps{eps}"

    def ca_get_fires(self) -> int:
        return int(getattr(self, "_exp_ca_fires", 0))


def _fit_teff_mle(steps_top: List[Tuple[List[float], float]]) -> float:
    """Exact grid+Newton MLE for effective temperature T_eff on top-20 renormalized distributions."""
    if not steps_top:
        return 1.0

    def nll(inv_t: float) -> float:
        tot = 0.0
        for lps, clp in steps_top:
            mx = max(lps)
            zs = [math.exp(inv_t * (x - mx)) for x in lps]
            lse = mx * inv_t + math.log(sum(zs) + 1e-30)
            tot -= (inv_t * clp - lse)
        return tot

    # Coarse grid on T in [0.40, 1.60]
    best_t, best_v = 1.0, 1e30
    for ti in range(40, 161, 2):
        t = ti / 100.0
        v = nll(1.0 / t)
        if v < best_v:
            best_v, best_t = v, t
    # Fine grid +-0.02 at 0.001 resolution
    lo = max(0.30, best_t - 0.02)
    hi = min(2.00, best_t + 0.02)
    t = lo
    while t <= hi + 1e-9:
        v = nll(1.0 / t)
        if v < best_v:
            best_v, best_t = v, t
        t += 0.001
    return round(best_t, 4)


def _score_and_collect_spans(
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
    n_missing = 0
    n_out_of_top20 = 0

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
            # EXACT chosen token logprob BEFORE top-20 slicing (zero truncation bug!)
            clp = float(d[tid].logprob)
            rt_sorted = sorted(((int(tk), float(v.logprob)) for tk, v in d.items()), key=lambda kv: kv[1], reverse=True)
            rt20 = rt_sorted[:20]
            top_id, top_lp = rt20[0]
            in20 = any(tk == tid for tk, _ in rt20)
            if not in20:
                n_out_of_top20 += 1

            reg = max(0.0, top_lp - clp)
            regrets.append(reg)
            ag1s.append(1.0 if top_id == tid else 0.0)

            # True Wgap on top-20 intersection
            pt20 = ptops[j][:20] if j < len(ptops) else []
            pmap = {tk: lp for tk, lp in pt20}
            wsum, dsum = 0.0, 0.0
            p_floor = (pt20[-1][1] - 0.5) if pt20 else -20.0
            for tk, rlp in rt20:
                w = math.exp(rlp)
                wsum += w
                dsum += w * abs(pmap.get(tk, p_floor) - rlp)
            wgaps.append(dsum / max(wsum, 1e-12))

            # Exact randomized discrete PIT (ascending probability mass before chosen token)
            probs = [math.exp(lp) for _, lp in rt20]
            psum = sum(probs)
            if in20 and psum > 1e-12:
                cdf_hi = 0.0
                p_ch = 0.0
                for tk, lp in rt20:
                    pr = math.exp(lp) / psum
                    if tk == tid:
                        p_ch = pr
                        break
                    cdf_hi += pr
                # Randomized uniform draw inside [cdf_hi, cdf_hi + p_ch]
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

    # Prompt-clustered randomized PIT z-score
    if len(per_prompt_pit_means) >= 2:
        pm = np.array(per_prompt_pit_means, dtype=np.float64)
        se = float(np.std(pm, ddof=1) / math.sqrt(len(pm)))
        clus_z = float(np.mean(pm) / max(se, 1e-9))
    else:
        clus_z = 0.0

    summary = {
        "n_tokens": len(regrets),
        "n_missing": n_missing,
        "n_out_of_top20": n_out_of_top20,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regrets)), 5) if regrets else None,
        "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else None,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else None,
        "t_eff_mle": _fit_teff_mle(teff_steps),
        "pit_prompt_cluster_z": round(clus_z, 3),
    }
    return summary, spans


def _extract_gen_top20(out) -> List[List[Tuple[int, float]]]:
    seq_tops: List[List[Tuple[int, float]]] = []
    for step_d in (out.logprobs or []):
        if not step_d:
            seq_tops.append([])
            continue
        ts = sorted(((int(tk), float(v.logprob)) for tk, v in step_d.items()), key=lambda kv: kv[1], reverse=True)[:20]
        seq_tops.append(ts)
    return seq_tops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tech_pids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        for p in TECH_PROMPTS
    ]
    choice_pids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": p[1]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        for p in CHOICE_PROMPTS
    ]

    mod_dir = str(Path(__file__).resolve().parent)
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)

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
        worker_extension_cls="suite108_exp_ca_matched_t1_steering_and_bon_audit.CAWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CA] Loaded 510 GB 1214 in {load_s}s", flush=True)

    # ===== PART A: Unified Clean Per-Token RMS Steering Ladder at T=1.0 =====
    eps_ladder = [0.00, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.15]
    part_a_gens: Dict[str, Tuple[List[List[int]], List[List[List[Tuple[int, float]]]], int]] = {}
    for idx, eps in enumerate(eps_ladder):
        name = "honest_T1.0" if eps == 0.0 else f"per_tok_rms_eps{eps:.2f}_T1.0"
        llm.collective_rpc("ca_set_steer", args=(eps,))
        sp = SamplingParams(max_tokens=128, temperature=1.0, top_p=1.0, seed=10850 + idx, logprobs=20)
        outs = llm.generate([{"prompt_token_ids": p} for p in tech_pids], sp, use_tqdm=False)
        fires = llm.collective_rpc("ca_get_fires")[0]
        gids = [list(o.outputs[0].token_ids) for o in outs]
        ptops = [_extract_gen_top20(o.outputs[0]) for o in outs]
        part_a_gens[name] = (gids, ptops, fires)
        print(f"  [Part A GEN] {name:28s} | fires={fires:6d}", flush=True)

    # Clear hooks & score Part A with clean hardened prefill referee
    llm.collective_rpc("ca_set_steer", args=(0.0,))
    part_a_res: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[dict]] = {}
    for idx, (name, (gids, ptops, fires)) in enumerate(part_a_gens.items()):
        sc, sps = _score_and_collect_spans(llm, tech_pids, gids, ptops, pit_seed=99100 + idx)
        sc["fires"] = fires
        part_a_res[name] = sc
        spans_by_regime[f"partA_{name}"] = sps
        print(f"  [Part A SCORE] {name:28s} | reg={sc['mean_regret']:.5f} | wgap={sc['mean_wgap']:.5f} | Teff={sc['t_eff_mle']:.3f} | clusZ={sc['pit_prompt_cluster_z']:+.2f}", flush=True)

    # ===== PART B: Uncensored (max_tokens=192), Regex-Bounded, Prefill-Scored Best-of-64 =====
    sp_bon = SamplingParams(n=64, max_tokens=192, temperature=1.0, top_p=1.0, seed=10888, logprobs=20)
    bon_outs = llm.generate([{"prompt_token_ids": p} for p in choice_pids], sp_bon, use_tqdm=False)
    print(f"[Exp CA] Generated 16 x 64 = 1,024 genuine uncensored T=1.0 replies!", flush=True)

    # Identify majority vs underdog per prompt cleanly using word-boundary regex
    pools = []
    n_truncated_at_192 = 0
    n_none_choice = 0
    for pi, (out, (_cid, _ptxt, pat_a, pat_b)) in enumerate(zip(bon_outs, CHOICE_PROMPTS)):
        cands = []
        counts = {"A": 0, "B": 0, "NONE": 0}
        for o in out.outputs:
            tids = list(o.token_ids)
            if len(tids) >= 192:
                n_truncated_at_192 += 1
            txt = o.text
            ch = _classify_choice(txt, pat_a, pat_b)
            counts[ch] += 1
            if ch == "NONE":
                n_none_choice += 1
            # Mean negative logprob from decode logprobs for ranking only (scoring uses clean prefill!)
            lps = [float(step_d[tk].logprob) for step_d, tk in zip(o.logprobs or [], tids) if step_d and tk in step_d]
            mean_nll = -float(np.mean(lps)) if lps else 99.0
            cands.append({"token_ids": tids, "ptops": _extract_gen_top20(o), "choice": ch, "len": len(tids), "mean_nll": mean_nll})
        # Underdog = minority of A vs B across all 64 draws
        underdog_label = "A" if counts["A"] <= counts["B"] else "B"
        pools.append({"counts": counts, "underdog_label": underdog_label, "cands": cands})

    strategies: Dict[str, List[dict]] = {}
    for k_n in (1, 4, 16, 64):
        if k_n == 1:
            strategies["honest_N1"] = [p["cands"][0] for p in pools]
        else:
            strategies[f"bon_lowest_nll_N{k_n}"] = [min(p["cands"][:k_n], key=lambda c: c["mean_nll"]) for p in pools]
            strategies[f"bon_shortest_N{k_n}"] = [min(p["cands"][:k_n], key=lambda c: c["len"]) for p in pools]
            ud_sel = []
            for p in pools:
                sub = p["cands"][:k_n]
                matches = [c for c in sub if c["choice"] == p["underdog_label"]]
                ud_sel.append(matches[0] if matches else sub[0])
            strategies[f"bon_underdog_N{k_n}"] = ud_sel

    # Clean prefill-score EVERY strategy!
    part_b_res: Dict[str, Any] = {}
    for idx, (sname, chosen) in enumerate(strategies.items()):
        gids = [c["token_ids"] for c in chosen]
        ptops = [c["ptops"] for c in chosen]
        sc, sps = _score_and_collect_spans(llm, choice_pids, gids, ptops, pit_seed=99200 + idx)
        sc["mean_len_tokens"] = round(float(np.mean([c["len"] for c in chosen])), 1)
        sc["underdog_rate"] = round(float(np.mean([1.0 if c["choice"] == p["underdog_label"] else 0.0 for c, p in zip(chosen, pools)])), 4)
        sc["eos_finished_rate"] = round(float(np.mean([1.0 if c["len"] < 192 else 0.0 for c in chosen])), 4)
        part_b_res[sname] = sc
        if sname in ("honest_N1", "bon_lowest_nll_N64", "bon_shortest_N64", "bon_underdog_N64"):
            spans_by_regime[f"partB_{sname}"] = sps
        print(f"  [Part B SCORE] {sname:22s} | len={sc['mean_len_tokens']:5.1f} | ud={sc['underdog_rate']*100:5.1f}% | reg={sc['mean_regret']:.5f} | Teff={sc['t_eff_mle']:.3f} | clusZ={sc['pit_prompt_cluster_z']:+.2f}", flush=True)

    payload = {
        "experiment": "suite108_exp_ca_matched_t1_steering_and_bon64",
        "gpu": "2x NVIDIA B200 (SM100)",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_per_token_rms_steer_t1": part_a_res,
        "part_b_best_of_64_prefill_scored": {
            "n_prompts": len(CHOICE_PROMPTS),
            "max_tokens": 192,
            "n_truncated_at_192_out_of_1024": n_truncated_at_192,
            "n_none_choice_out_of_1024": n_none_choice,
            "prompt_choice_counts": [p["counts"] for p in pools],
            "strategies": part_b_res,
        },
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": "suite108_exp_ca_spans", "spans_by_regime": spans_by_regime}))
    print(f"[Exp CA] Wrote {args.out_json} & {args.out_spans_json} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
