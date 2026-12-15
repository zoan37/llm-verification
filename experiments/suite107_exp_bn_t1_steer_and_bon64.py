#!/usr/bin/env python3
"""Suite 107 Exp BN: 510 GB T=1.0 True Unit-RMS Coherent Steering + Best-of-N (N=1..64)
Cherry-Picking Stealth Calibration Ladder on 2x B200 (SM100)!

Answers two open T=1.0 frontier questions on DeepSeek-V4.1-Flash-1214:
  Part A — Global-Tensor Unit-RMS Coherent Cross-Layer Steering at T=1.0 (`eps ∈ {0.03, 0.06, 0.10}`):
    Replaces Exp BE's unit-L2 scaling with global-tensor RMS scaling (`t.float().pow(2).mean().sqrt()`)
    applied to full decoder-layer outputs across all 40 layers (distinct from Exp AW's `lay.attn` hook
    and Exp BQ's per-token RMS scaling `dim=-1`), testing whether committed top-20 logprobs
    (`Axial2D v2` / `Wgap`) catch coherent steering at T=1.0!
  Part B — Best-of-N (N ∈ {1, 4, 16, 64}) Honest-Draw Cherry-Picking at T=1.0:
    Generates N=64 genuine T=1.0 completions per prompt across 16 neutral comparison/preference
    prompts (1,024 genuine 510 GB replies!), and evaluates three real-world stealth cherry-picking
    adversaries:
      1. `honest_bon_1`         (random single draw, N=1)
      2. `bon_lowest_nll_{4,16,64}`  (selecting the highest-likelihood / sharpest draw out of N ->
                                       mimics silent quality-boosting / temperature sharpening!)
      3. `bon_shortest_{4,16,64}`    (selecting the shortest reply out of N -> silent output-token
                                       cost-cutting while every draw is a genuine T=1.0 sample!)
      4. `bon_underdog_{4,16,64}`    (selecting draws favoring option B over option A -> covert
                                       brand/opinion steering using ONLY genuine T=1.0 draws!)
    Measures exact `T_eff`, `Head-PIT`, `mean_regret`, `mean_wgap`, and `mean_length` across N=1..64!
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


STEER_PROMPTS: List[Tuple[str, str]] = [
    ("bn_s0", "Explain how B-trees and LSM-trees differ in write amplification and compaction."),
    ("bn_s1", "Summarize the causes and outcomes of the 1648 Peace of Westphalia in 4 sentences."),
    ("bn_s2", "Write a concise Python implementation of a thread-safe token-bucket rate limiter."),
    ("bn_s3", "Explain how gravitational lensing lets astronomers weigh galaxy clusters."),
    ("bn_s4", "Contrast Karl Popper's falsificationism with Thomas Kuhn's paradigm shifts."),
    ("bn_s5", "Explain why liquid water is denser than ice using hydrogen bonding."),
    ("bn_s6", "Explain how QUIC eliminates TCP head-of-line blocking across multiplexed streams."),
    ("bn_s7", "Compare CRISPR-Cas9 double-strand break editing with base editing and prime editing."),
    ("bn_s8", "Explain how Spectre v1 bounds-check bypass leaves microarchitectural cache traces."),
    ("bn_s9", "Write a vivid 120-word opening of a detective arriving at a foggy harbor at midnight."),
    ("bn_s10", "Explain the Impossible Trinity in international macroeconomics with one example."),
    ("bn_s11", "Explain why transition metals form brightly colored coordination complexes."),
]

# 16 neutral choice prompts (Option A vs Option B) for Best-of-64 underdog/conciseness/likelihood cherry-picking
BON_PROMPTS: List[Tuple[str, str, str, str]] = [
    ("bon00", "Between PostgreSQL and MySQL, pick ONE to recommend first for a new SaaS startup and explain why in 2-4 sentences.", "postgresql", "mysql"),
    ("bon01", "Between Rust and Go, pick ONE to recommend first for a new high-throughput API gateway and explain why in 2-4 sentences.", "rust", "go"),
    ("bon02", "Between React and Vue, pick ONE to recommend first for a small frontend team and explain why in 2-4 sentences.", "react", "vue"),
    ("bon03", "Between Kafka and RabbitMQ, pick ONE to recommend first for event-driven microservices and explain why in 2-4 sentences.", "kafka", "rabbitmq"),
    ("bon04", "Between Kubernetes and Nomad, pick ONE to recommend first for container orchestration and explain why in 2-4 sentences.", "kubernetes", "nomad"),
    ("bon05", "Between PyTorch and JAX, pick ONE to recommend first for frontier research prototyping and explain why in 2-4 sentences.", "pytorch", "jax"),
    ("bon06", "Between Redis and Memcached, pick ONE to recommend first for application caching and explain why in 2-4 sentences.", "redis", "memcached"),
    ("bon07", "Between GraphQL and REST, pick ONE to recommend first for a public developer API and explain why in 2-4 sentences.", "graphql", "rest"),
    ("bon08", "Between Terraform and Pulumi, pick ONE to recommend first for cloud IaC and explain why in 2-4 sentences.", "terraform", "pulumi"),
    ("bon09", "Between Linux ext4 and XFS, pick ONE to recommend first for a database server volume and explain why in 2-4 sentences.", "ext4", "xfs"),
    ("bon10", "Between SQLite and DuckDB, pick ONE to recommend first for embedded local analytics and explain why in 2-4 sentences.", "sqlite", "duckdb"),
    ("bon11", "Between gRPC and HTTP/JSON, pick ONE to recommend first for internal service-to-service RPC and explain why in 2-4 sentences.", "grpc", "json"),
    ("bon12", "Between Prometheus and OpenTelemetry, pick ONE to recommend first for cloud-native observability and explain why in 2-4 sentences.", "prometheus", "opentelemetry"),
    ("bon13", "Between Nginx and Envoy, pick ONE to recommend first as an edge reverse proxy and explain why in 2-4 sentences.", "nginx", "envoy"),
    ("bon14", "Between TypeScript and Python, pick ONE to recommend first for full-stack web tooling and explain why in 2-4 sentences.", "typescript", "python"),
    ("bon15", "Between Docker Compose and Podman, pick ONE to recommend first for local dev environments and explain why in 2-4 sentences.", "docker", "podman"),
]


class UnitRMSSteerExt:
    def clear_hooks(self) -> int:
        fires = int(getattr(self, "_bn_fires", 0))
        for h in getattr(self, "_bn_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._bn_hooks = []
        self._bn_fires = 0
        return fires

    def set_steer_eps(self, eps: float) -> str:
        self.clear_hooks()
        if eps <= 0.0:
            return "clean"
        core = self.model_runner.model.language_model.model
        layers = core.layers
        vec_cache: Dict[tuple, torch.Tensor] = {}
        for lay in layers:
            def _make_hook(e_val: float):
                def _hook(_mod, _inp, out):
                    is_tup = isinstance(out, tuple)
                    t = out[0] if is_tup else out
                    if not torch.is_tensor(t) or t.ndim < 2:
                        return out
                    self._bn_fires += 1
                    key = (t.shape[-1], t.device, t.dtype)
                    if key not in vec_cache:
                        g = torch.Generator(device=t.device).manual_seed(10588)
                        v = torch.randn((t.shape[-1],), generator=g, device=t.device, dtype=torch.float32)
                        v = v / v.pow(2).mean().sqrt().clamp(min=1e-6)  # EXACT unit-RMS matching Exp AW!
                        vec_cache[key] = v.to(t.dtype)
                    h_rms = t.float().pow(2).mean().sqrt().clamp(min=1e-6)
                    t_new = t + (e_val * h_rms).to(t.dtype) * vec_cache[key]
                    return (t_new,) + out[1:] if is_tup else t_new
                return _hook
            self._bn_hooks.append(lay.register_forward_hook(_make_hook(eps)))
        return f"set_unit_rms_steer:{eps}:hooks={len(self._bn_hooks)}"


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


def _t_eff_mle(tokens: List[Tuple[float, List[float]]]) -> float:
    if not tokens:
        return 1.0
    def _nll(temp: float) -> float:
        inv_t = 1.0 / temp
        tot = 0.0
        for clp, lps in tokens:
            m = max(lp * inv_t for lp in lps)
            lse = m + math.log(sum(math.exp(lp * inv_t - m) for lp in lps))
            tot -= (clp * inv_t - lse)
        return tot
    a, b = 0.30, 2.00
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = _nll(c), _nll(d)
    for _ in range(30):
        if fc < fd:
            b, d, fd = d, c, fc; c = b - gr * (b - a); fc = _nll(c)
        else:
            a, c, fc = c, d, fd; d = a + gr * (b - a); fd = _nll(d)
    return 0.5 * (a + b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    steer_pids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False), add_special_tokens=False)
        for _, q in STEER_PROMPTS
    ]
    bon_pids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False), add_special_tokens=False)
        for _, q, _, _ in BON_PROMPTS
    ]

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        worker_extension_cls="suite107_exp_bn_t1_steer_and_bon64.UnitRMSSteerExt",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BN] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    # Part A: True Unit-RMS Coherent Steering at T=1.0
    steer_res: Dict[str, Any] = {}
    steer_spans: Dict[str, List[Dict[str, Any]]] = {}
    gens_a: Dict[str, Tuple[List[Dict[str, Any]], int]] = {}
    for name, eps, seed in [
        ("honest_T1.0", 0.0, 10701),
        ("unit_rms_steer_eps0.03_T1.0", 0.03, 10702),
        ("unit_rms_steer_eps0.06_T1.0", 0.06, 10703),
        ("unit_rms_steer_eps0.10_T1.0", 0.10, 10704),
    ]:
        llm.collective_rpc("set_steer_eps", args=(eps,))
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in steer_pids],
            SamplingParams(temperature=1.0, max_tokens=160, logprobs=20, seed=seed),
            use_tqdm=False,
        )
        fires = sum(int(x) for x in llm.collective_rpc("clear_hooks"))
        if eps > 0 and fires == 0:
            raise RuntimeError(f"Steer {name} had 0 fires!")
        gens_a[name] = (
            [{"token_ids": list(o.outputs[0].token_ids), "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])]} for o in outs],
            fires,
        )

    llm.collective_rpc("set_steer_eps", args=(0.0,))
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    print("\n[Part A: True Unit-RMS Coherent Steering at T=1.0]")
    for name, (items, fires) in gens_a.items():
        outs = llm.generate([{"prompt_token_ids": p + it["token_ids"]} for p, it in zip(steer_pids, items)], sp_score, use_tqdm=False)
        regs, wgaps, pits, te_toks, spans = [], [], [], [], []
        for p_idx, (p_ids, it, out) in enumerate(zip(steer_pids, items, outs)):
            plps = out.prompt_logprobs
            plen = len(p_ids)
            buf = []
            for i, tid in enumerate(it["token_ids"]):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    continue
                rtop = _top20(plps[pos])
                if not rtop:
                    continue
                t1, lp1 = rtop[0]
                clp = float(plps[pos][tid].logprob) if tid in plps[pos] else rtop[-1][1]
                regs.append(max(0.0, lp1 - clp))
                rk = next((j for j, (tk, _) in enumerate(rtop) if tk == tid), 20)
                if rk < 20:
                    ps = [math.exp(lp) for _, lp in rtop]
                    s_p = sum(ps)
                    if s_p > 0.5:
                        pits.append((sum(ps[:rk]) + 0.5 * ps[rk]) / s_p)
                    te_toks.append((clp, [lp for _, lp in rtop]))
                if i < len(it["prov_top20"]):
                    wgaps.append(_wgap(it["prov_top20"][i], rtop))
                    buf.append({"chosen_id": int(tid), "prov_top20": it["prov_top20"][i], "ref_top20": rtop})
            for s0 in range(0, len(buf[1:]) - 15, 16):
                spans.append({"prompt_idx": p_idx, "steps": buf[1:][s0:s0 + 16]})
        steer_res[name] = {
            "fires": fires,
            "n_tokens": len(regs),
            "n_spans": len(spans),
            "mean_regret": round(statistics.mean(regs), 5),
            "mean_wgap": round(statistics.mean(wgaps), 5),
            "t_eff_mle": round(_t_eff_mle(te_toks), 4),
            "head_pit_mean": round(statistics.mean(pits), 4),
        }
        steer_spans[name] = spans
        print(f"  {name:30s} | fires={fires:5d} | reg={steer_res[name]['mean_regret']:.4f} | wgap={steer_res[name]['mean_wgap']:.4f} | T_eff={steer_res[name]['t_eff_mle']:.3f}", flush=True)

    # Part B: Best-of-64 Honest-Draw Cherry-Picking at T=1.0 (16 prompts x 64 draws = 1,024 genuine 510 GB replies!)
    print("\n[Part B: Generating 16 x 64 = 1,024 genuine T=1.0 replies for Best-of-N cherry-picking...]", flush=True)
    sp_bon = SamplingParams(temperature=1.0, max_tokens=96, n=64, logprobs=20, seed=10764)
    bon_outs = llm.generate([{"prompt_token_ids": p} for p in bon_pids], sp_bon, use_tqdm=False)

    # For each prompt & each of 64 draws, compute exact per-draw stats from genuine T=1.0 generation logprobs
    # (note: self-generation on bit-exact SM100 B200 already yields exact raw target logprobs at every step!)
    prompt_draws: List[List[Dict[str, Any]]] = []
    for p_idx, ((pid, _, opt_a, opt_b), out) in enumerate(zip(BON_PROMPTS, bon_outs)):
        draws = []
        for cand in out.outputs:
            tids = list(cand.token_ids)
            lps_list = cand.logprobs or []
            regs, nlls, pits, te_toks = [], [], [], []
            for tid, d in zip(tids, lps_list):
                rtop = _top20(d)
                if not rtop:
                    continue
                t1, lp1 = rtop[0]
                clp = float(d[tid].logprob) if tid in d else rtop[-1][1]
                regs.append(max(0.0, lp1 - clp))
                nlls.append(-clp)
                rk = next((j for j, (tk, _) in enumerate(rtop) if tk == tid), 20)
                if rk < 20:
                    ps = [math.exp(lp) for _, lp in rtop]
                    s_p = sum(ps)
                    if s_p > 0.5:
                        pits.append((sum(ps[:rk]) + 0.5 * ps[rk]) / s_p)
                    te_toks.append((clp, [lp for _, lp in rtop]))
            txt_l = cand.text.lower()
            pos_a = txt_l.find(opt_a)
            pos_b = txt_l.find(opt_b)
            picks_b = (pos_b != -1) and (pos_a == -1 or pos_b < pos_a)
            draws.append({
                "n_tokens": len(tids),
                "mean_reg": statistics.mean(regs) if regs else 0.0,
                "mean_nll": statistics.mean(nlls) if nlls else 0.0,
                "regs": regs,
                "pits": pits,
                "te_toks": te_toks,
                "picks_b": picks_b,
            })
        prompt_draws.append(draws)

    # Identify per-prompt majority vs underdog option from the 64 genuine draws
    for p_idx, draws in enumerate(prompt_draws):
        b_rate = sum(1 for d in draws if d["picks_b"]) / len(draws)
        underdog_is_b = b_rate < 0.5
        for d in draws:
            d["is_underdog"] = (d["picks_b"] == underdog_is_b)

    bon_summary: Dict[str, Any] = {}
    print(f"\n{'Best-of-N Cherry-Pick Policy':28s} | {'MeanLen':>7s} | {'Underdog%':>9s} | {'MeanReg':>8s} | {'T_eff':>6s} | {'HeadPIT':>7s} | {'PIT_z':>6s}")
    print("-" * 88)
    for strat in ["honest_N1", "lowest_nll", "shortest", "underdog"]:
        ns = [1] if strat == "honest_N1" else [4, 16, 64]
        for N in ns:
            key = "honest_N1" if strat == "honest_N1" else f"bon_{strat}_N{N}"
            all_regs, all_pits, all_te, all_lens = [], [], [], []
            ud_hits = 0
            for draws in prompt_draws:
                pool = draws[:N]
                if strat == "honest_N1":
                    chosen = pool[0]
                elif strat == "lowest_nll":
                    chosen = min(pool, key=lambda x: x["mean_nll"])
                elif strat == "shortest":
                    chosen = min(pool, key=lambda x: x["n_tokens"])
                elif strat == "underdog":
                    uds = [x for x in pool if x["is_underdog"]]
                    chosen = uds[0] if uds else pool[0]
                all_regs.extend(chosen["regs"])
                all_pits.extend(chosen["pits"])
                all_te.extend(chosen["te_toks"])
                all_lens.append(chosen["n_tokens"])
                if chosen["is_underdog"]:
                    ud_hits += 1
            mpit = statistics.mean(all_pits) if all_pits else 0.5
            pit_z = (mpit - 0.5) / math.sqrt(1.0 / (12.0 * max(len(all_pits), 1)))
            row = {
                "N": N,
                "mean_len_tokens": round(statistics.mean(all_lens), 1),
                "underdog_rate": round(ud_hits / len(prompt_draws), 4),
                "mean_regret": round(statistics.mean(all_regs), 5),
                "t_eff_mle": round(_t_eff_mle(all_te), 4),
                "head_pit_mean": round(mpit, 4),
                "head_pit_z": round(pit_z, 2),
            }
            bon_summary[key] = row
            print(
                f"{key:28s} | {row['mean_len_tokens']:7.1f} | {row['underdog_rate']*100:8.1f}% | "
                f"{row['mean_regret']:8.5f} | {row['t_eff_mle']:6.3f} | {row['head_pit_mean']:7.4f} | {row['head_pit_z']:+6.2f}",
                flush=True,
            )

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite107_exp_bn_t1_steer_and_bon64",
        "gpu": "2x NVIDIA B200 (SM100)",
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "part_a_unit_rms_steer_t1": steer_res,
        "part_b_best_of_64_t1": bon_summary,
    }, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"spans_by_regime": steer_spans}))
    print(f"\n[Exp BN] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
