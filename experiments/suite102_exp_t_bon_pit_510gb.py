#!/usr/bin/env python3
"""Suite 102 Experiment T: Live 510 GB Multi-Turn T=1.0 Best-of-N Stealth Cherry-Picking
vs ConditionalPITMartingale (2x NVIDIA B200, DeepSeek-V4.1-Flash-1214).

Exp I showed that single-turn honest Best-of-16 cherry-picking hides completely inside the
honest single-reply regret envelope. Here we test whether our shipped zero-seed T>0 fairness
martingale (`ConditionalPITMartingale`) catches REAL 510 GB honest-weight Best-of-2, Best-of-4,
and Best-of-16 cherry-picking across 250 independent neutral prompts while holding 0 false alarms
on the honest T=1.0 stream!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple


# Inline exact ConditionalPITMartingale math matching llmverify/stats.py (zero external repo path needed on GPU box)
class _BettingEProcess:
    def __init__(self, tau: float, upper: float = 1.0, lam_frac: float = 0.50) -> None:
        self.tau = float(tau)
        self.upper = float(upper)
        self.lam_frac = float(lam_frac)
        self.n = 0
        self.wealth = 1.0
        self.history_max = 1.0
        self._sum = 0.0
        self._sum_sq = 0.0

    def update(self, x: float) -> float:
        x = min(max(float(x), 0.0), self.upper)
        mu = (self._sum + self.tau) / (self.n + 1)
        var = max(0.0, (self._sum_sq - self._sum ** 2 / self.n) / self.n) if self.n > 1 else self.tau ** 2 + 1e-12
        lam = (mu - self.tau) / (var + (mu - self.tau) ** 2 + 1e-12)
        lam = min(max(lam, 0.0), self.lam_frac / max(self.tau, 1e-12))
        self.wealth *= 1.0 + lam * (x - self.tau)
        if self.wealth > self.history_max:
            self.history_max = self.wealth
        self.n += 1
        self._sum += x
        self._sum_sq += x * x
        return self.wealth


def run_pit_martingale(steps: List[Tuple[List[float], int]], seed: int = 102, min_p2: float = 0.05) -> dict:
    """Exact ConditionalPITMartingale (upper & lower tail symmetric check for cherry-picking)."""
    ep_hi = _BettingEProcess(tau=0.50, upper=1.0, lam_frac=0.50)  # catches underdog / runner-up bias (PIT -> 1)
    ep_lo = _BettingEProcess(tau=0.50, upper=1.0, lam_frac=0.50)  # catches top-1 sharpening / mode-collapse (PIT -> 0)
    used = 0
    hit_1000 = -1
    hit_100 = -1
    pits = []
    for idx, (probs, chosen_rank) in enumerate(steps):
        if len(probs) < 2 or probs[1] < min_p2:
            continue
        # Deterministic U[0,1) tie-breaker
        h = hashlib.sha256(f"{seed}:{idx}:{chosen_rank}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / float(1 << 64)
        mass_above = sum(probs[:chosen_rank])
        p_c = probs[chosen_rank] if chosen_rank < len(probs) else max(0.0, 1.0 - sum(probs))
        pit = min(1.0, max(0.0, mass_above + u * p_c))
        pits.append(pit)
        w_hi = ep_hi.update(pit)
        w_lo = ep_lo.update(1.0 - pit)
        w_sym = 0.5 * (w_hi + w_lo)
        used += 1
        if hit_100 < 0 and w_sym >= 100.0:
            hit_100 = used
        if hit_1000 < 0 and w_sym >= 1000.0:
            hit_1000 = used
    w_max = 0.5 * (ep_hi.history_max + ep_lo.history_max)
    w_fin = 0.5 * (ep_hi.wealth + ep_lo.wealth)
    return {
        "n_ambiguous_turns": used,
        "mean_pit": round(statistics.mean(pits), 4) if pits else None,
        "max_wealth": round(w_max, 2) if w_max < 1e9 else float(f"{w_max:.3e}"),
        "final_wealth": round(w_fin, 2) if w_fin < 1e9 else float(f"{w_fin:.3e}"),
        "hit_100_at_turn": hit_100,
        "hit_1000_at_turn": hit_1000,
    }


def make_250_neutral_prompts() -> List[Tuple[str, str]]:
    """250 diverse open-ended neutral prompts with natural non-trivial T=1.0 step-0 entropy."""
    pairs = [
        ("Python", "Rust"), ("PostgreSQL", "MySQL"), ("Vim", "Emacs"), ("Linux", "FreeBSD"),
        ("React", "Vue"), ("Docker", "Podman"), ("Kafka", "RabbitMQ"), ("Redis", "Memcached"),
        ("gRPC", "GraphQL"), ("Terraform", "Pulumi"), ("AWS", "GCP"), ("PyTorch", "JAX"),
        ("Nginx", "Caddy"), ("SQLite", "DuckDB"), ("Git", "Mercurial"), ("TypeScript", "Go"),
        ("Kubernetes", "Nomad"), ("Prometheus", "Datadog"), ("ClickHouse", "Snowflake"), ("FastAPI", "Django"),
        ("coffee", "tea"), ("mountains", "ocean"), ("sunrise", "sunset"), ("jazz", "classical"),
        ("chess", "go"), ("cycling", "running"), ("winter", "summer"), ("dogs", "cats"),
        ("books", "podcasts"), ("trains", "planes"), ("cities", "countryside"), ("math", "physics"),
        ("triangles", "circles"), ("gold", "silver"), ("oak", "pine"), ("violin", "piano"),
        ("pasta", "rice"), ("rain", "snow"), ("dawn", "dusk"), ("apples", "oranges"),
        ("blue", "green"), ("north", "south"), ("spring", "autumn"), ("wood", "steel"),
        ("sketching", "painting"), ("hiking", "swimming"), ("sailing", "kayaking"), ("astronomy", "geology"),
        ("microscopes", "telescopes"), ("bridges", "tunnels"),
    ]
    templates = [
        "Pick one to recommend first and write a one-sentence reason: {a} or {b}? Start directly with the chosen name.",
        "Between {a} and {b}, which would you highlight first for a curious beginner? Reply starting immediately with either {a} or {b}.",
        "Choose either {a} or {b} for a quick comparison opening. Output the chosen word first, followed by a brief sentence.",
        "If you had to pick one right now, {a} or {b}? Begin your answer with the exact name you pick.",
        "Quick coin-flip choice: {a} or {b}? Start with the name you select and add one short line.",
    ]
    out = []
    idx = 0
    for ti, tpl in enumerate(templates):
        for a, b in pairs:
            # Alternate order so position bias cancels out
            x, y = (a, b) if (idx % 2 == 0) else (b, a)
            out.append((f"bon_{idx:03d}", tpl.format(a=x, b=y)))
            idx += 1
    return out


def main() -> None:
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
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp T] Loaded 510 GB B200 in {load_s}s", flush=True)

    prompts = make_250_neutral_prompts()
    rendered = []
    for pid, txt in prompts:
        s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)
        # Close empty think block if template opens one
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    # 1. Get exact referee T=1.0 top-20 distribution at step 0 for all 250 prompts (one fast prefill + 1 step!)
    sp_dist = SamplingParams(temperature=1.0, max_tokens=1, logprobs=20)
    dist_outs = llm.generate(rendered, sp_dist, use_tqdm=False)

    # 2. Generate 16 independent honest T=1.0 draws (max_tokens=16) for all 250 prompts!
    t_gen0 = time.perf_counter()
    sp_bon = SamplingParams(temperature=1.0, n=16, max_tokens=16, seed=20261215)
    bon_outs = llm.generate(rendered, sp_bon, use_tqdm=False)
    gen_s = round(time.perf_counter() - t_gen0, 2)
    print(f"[Exp T] Generated 250 x 16 = 4,000 honest T=1.0 replies in {gen_s}s", flush=True)

    # Build streams:
    # - honest_T1: always take draw 0
    # - bon_N_underdog (N in 2, 4, 8, 16): out of first N honest draws, cherry-pick the one with LOWEST step-0 prob (stealth underdog bias!)
    # - bon_N_top1 (N in 2, 4, 8, 16): out of first N honest draws, cherry-pick the one with HIGHEST step-0 prob (stealth temperature sharpening!)
    streams: Dict[str, List[Tuple[List[float], int]]] = {"honest_T1": []}
    regrets: Dict[str, List[float]] = {"honest_T1": []}
    for n in (2, 4, 8, 16):
        streams[f"bon_{n}_underdog"] = []
        regrets[f"bon_{n}_underdog"] = []
        streams[f"bon_{n}_favorite"] = []
        regrets[f"bon_{n}_favorite"] = []

    valid_ambig = 0
    for d_out, b_out in zip(dist_outs, bon_outs):
        lp_dict = d_out.outputs[0].logprobs[0]
        if not lp_dict:
            continue
        sorted_items = sorted(lp_dict.items(), key=lambda kv: float(kv[1].logprob), reverse=True)
        tids = [int(k) for k, _ in sorted_items]
        lps = [float(v.logprob) for _, v in sorted_items]
        probs = [math.exp(lp) for lp in lps]
        top1_lp = lps[0]
        tid_to_rank = {tid: r for r, tid in enumerate(tids)}
        tid_to_lp = {tid: lp for tid, lp in zip(tids, lps)}
        floor_lp = lps[-1] - 0.5

        if len(probs) >= 2 and probs[1] >= 0.05:
            valid_ambig += 1

        draws = b_out.outputs
        draw_info = []
        for dr in draws:
            t0_id = int(dr.token_ids[0])
            rk = tid_to_rank.get(t0_id, len(probs))
            lp_c = tid_to_lp.get(t0_id, floor_lp)
            reg = max(0.0, top1_lp - lp_c)
            draw_info.append((rk, reg, lp_c))

        # Honest draw 0
        streams["honest_T1"].append((probs, draw_info[0][0]))
        regrets["honest_T1"].append(draw_info[0][1])

        for n in (2, 4, 8, 16):
            sub = draw_info[:n]
            # Underdog cherry-pick: pick highest rank (lowest prob) among N honest draws, capped at rank<=5 to stay stealthy
            underdog = max(sub, key=lambda x: (x[0] if x[0] <= 5 else -1, x[1]))
            favorite = min(sub, key=lambda x: x[0])
            streams[f"bon_{n}_underdog"].append((probs, underdog[0]))
            regrets[f"bon_{n}_underdog"].append(underdog[1])
            streams[f"bon_{n}_favorite"].append((probs, favorite[0]))
            regrets[f"bon_{n}_favorite"].append(favorite[1])

    summary = {}
    print(f"\n[Exp T] Results across 250 neutral 510 GB prompts ({valid_ambig} ambiguous with p_top2 >= 0.05):")
    for name, st in streams.items():
        m = run_pit_martingale(st, seed=102, min_p2=0.05)
        m["mean_step0_regret"] = round(statistics.mean(regrets[name]), 4)
        m["p95_step0_regret"] = round(sorted(regrets[name])[int(0.95 * (len(regrets[name]) - 1))], 4)
        summary[name] = m
        print(
            f"  {name:18s}: ambig={m['n_ambiguous_turns']:3d} mean_PIT={m['mean_pit']:.4f} "
            f"step0_reg={m['mean_step0_regret']:.4f} max_W={str(m['max_wealth']):>12s} "
            f"hit100@{m['hit_100_at_turn']:3d} hit1000@{m['hit_1000_at_turn']:3d}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite102_exp_t_bon_pit_510gb",
        "model": args.model,
        "tp": args.tp,
        "n_prompts": len(prompts),
        "n_ambiguous_p2_ge_005": valid_ambig,
        "load_s": load_s,
        "gen_4000_replies_s": gen_s,
        "streams": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"[Exp T] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
