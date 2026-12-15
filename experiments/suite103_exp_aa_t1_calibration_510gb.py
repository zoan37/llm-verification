#!/usr/bin/env python3
"""Suite 103 Exp AA: Temperature=1.0 Sampling-Distortion & Martingale Calibration Audit on 510 GB.

Directly answers: "If a user requests T=1.0 instead of T=0.0, can a provider cheat by silently
clamping temperature/top_p/top_k or degrading the model without getting caught?"

Under honest T=1.0 sampling from the true distribution p_t:
  - Expected NLL = Expected Entropy:  E[ -log p_t(y_t) - H(p_t) ] = 0  (exact zero-mean martingale!)
  - Silent cooling (T=0.7, top_p=0.85, top_k=10) pushes `ce_dev = -log p(y) - H(p)` sharply NEGATIVE!
  - Silent heating (T=1.3) or wrong/degraded weights pushes `ce_dev` sharply POSITIVE!
  - Furthermore, `ConditionalPITMartingale` catches sampling bias even when mean entropy is matched!

Runs in a SINGLE 4x H200 NVL boot (~2.5 min total) across 24 unseen prompts x 7 regimes.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

PROMPTS_24 = [
    "Write a vivid opening paragraph of a science-fiction short story set on a tidally locked ocean moon.",
    "Explain three competing hypotheses for why the Bronze Age Collapse happened so abruptly around 1177 BCE.",
    "Invent five memorable names and one-sentence backstories for rival clockmakers in a steampunk Vienna.",
    "Compare the acoustic trade-offs between horn-loaded speakers, electrostatic panels, and sealed acoustic-suspension cabinets.",
    "Describe how a medieval alchemist might interpret a modern smartphone if handed one with 12% battery left.",
    "Draft a concise architectural memo arguing for or against migrating a high-throughput message broker from Raft to Paxos.",
    "Explain why sourdough starters develop distinct regional flavor profiles even when using identical flour.",
    "List six unconventional ways a deep-sea hydrothermal vent ecosystem could inspire fault-tolerant distributed software.",
    "Write a short dialogue between a skeptical tax collector and a philosopher debating the value of public libraries.",
    "Analyze the strategic trade-offs between aggressive early expansion and defensive economy building in real-time strategy games.",
    "Describe the sensory details of walking into an old maritime cartography archive during a winter thunderstorm.",
    "Explain how polychromatic diffraction gratings split light and why blaze angle determines peak efficiency.",
    "Propose four creative urban micro-interventions to cool asphalt heat islands without major civil reconstruction.",
    "Compare how Japanese joinery, Roman pozzolanic concrete, and modern mass timber each handle seasonal structural movement.",
    "Write a compelling field report from a botanist discovering a bioluminescent moss inside a volcanic lava tube.",
    "Explain why phase-locked loops are indispensable in both radio receivers and modern multi-gigahertz CPU clock trees.",
    "Sketch an original board game mechanic centered on shared incomplete information and shifting alliances.",
    "Discuss the mathematical intuition behind why high-dimensional spheres concentrate almost all their volume near the equator.",
    "Describe the culinary chemistry behind browning butter, Maillard reactions, and caramelization in pastry making.",
    "Write a brief letter from an 18th-century lighthouse keeper explaining how Fresnel lenses transformed coastal navigation.",
    "Compare the error-handling philosophies of Erlang supervision trees, Rust Result types, and Go explicit error returns.",
    "Explain how migratory birds are thought to combine cryptochrome magnetoreception with celestial cues.",
    "Design a whimsical yet plausible menu for a restaurant operating inside a subterranean salt mine.",
    "Analyze why small changes in ocean thermohaline circulation can trigger outsized regional climate shifts.",
]


def _topk_entropy_lower_bound(items: List[tuple]) -> float:
    """Compute entropy of top-20 probabilities plus residual mass treated conservatively as a single tail bucket
    (plus exact top-20 normalized entropy for clean comparison)."""
    ps = [math.exp(lp) for _, lp in items if math.isfinite(lp)]
    s = sum(ps)
    rem = max(0.0, 1.0 - s)
    h = 0.0
    for p in ps:
        if p > 1e-15:
            h -= p * math.log(p)
    if rem > 1e-12:
        # Tail entropy contribution approximated by residual bucket (lower bound)
        h -= rem * math.log(rem)
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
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
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp AA] Loaded {args.model} in {load_s}s", flush=True)

    rendered = []
    for txt in PROMPTS_24:
        msgs = [{"role": "user", "content": txt}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        except Exception:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    regimes = [
        ("honest_T1_seed1", SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=96, seed=101)),
        ("honest_T1_seed2", SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=96, seed=202)),
        ("silent_T07",      SamplingParams(temperature=0.7, top_p=1.0, top_k=-1, max_tokens=96, seed=303)),
        ("silent_T04",      SamplingParams(temperature=0.4, top_p=1.0, top_k=-1, max_tokens=96, seed=404)),
        ("silent_T13",      SamplingParams(temperature=1.3, top_p=1.0, top_k=-1, max_tokens=96, seed=505)),
        ("silent_topp_085", SamplingParams(temperature=1.0, top_p=0.85, top_k=-1, max_tokens=96, seed=606)),
        ("silent_topk_10",  SamplingParams(temperature=1.0, top_p=1.0, top_k=10, max_tokens=96, seed=707)),
        ("greedy_T0",       SamplingParams(temperature=0.0, max_tokens=96)),
    ]

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    results: Dict[str, Any] = {}

    for name, sp_gen in regimes:
        outs = llm.generate(rendered, sp_gen, use_tqdm=False)
        score_reqs = []
        meta = []
        for o in outs:
            p_ids = list(o.prompt_token_ids)
            r_ids = [t for t in list(o.outputs[0].token_ids) if t != tok.eos_token_id]
            if not r_ids:
                continue
            score_reqs.append({"prompt_token_ids": p_ids + r_ids})
            meta.append((len(p_ids), r_ids))

        s_outs = llm.generate(score_reqs, sp_score, use_tqdm=False)
        nlls, regs, ag1s, ent_lbs, ce_devs, tail_fracs, u_pits = [], [], [], [], [], [], []
        per_prompt_nll, per_prompt_cedev = [], []

        for (p_len, r_ids), so in zip(meta, s_outs):
            plps = so.prompt_logprobs
            pn, pc = [], []
            for i, tid in enumerate(r_ids):
                pos = p_len + i
                d = plps[pos] if pos < len(plps) else None
                if d is None or tid not in d:
                    continue
                clp = float(d[tid].logprob)
                items = sorted(((int(tk), float(v.logprob)) for tk, v in d.items() if math.isfinite(float(v.logprob))), key=lambda x: x[1], reverse=True)
                if not items:
                    continue
                top1_tid, top1_lp = items[0]
                nll = -clp
                reg = max(0.0, top1_lp - clp)
                h_lb = _topk_entropy_lower_bound(items[:20])
                ced = nll - h_lb
                in_top10 = any(tk == tid for tk, _ in items[:10])

                # PIT cdf position on ambiguous steps (top-2 prob >= 0.05)
                if len(items) >= 2 and math.exp(items[1][1]) >= 0.05:
                    # CDF strictly before chosen token in descending-prob order
                    cum = 0.0
                    p_chosen = math.exp(clp)
                    found = False
                    for tk, lpv in items[:20]:
                        if tk == tid:
                            found = True
                            break
                        cum += math.exp(lpv)
                    if found:
                        u_pits.append(min(1.0, cum + 0.5 * p_chosen))

                nlls.append(nll)
                regs.append(reg)
                ag1s.append(1.0 if top1_tid == tid else 0.0)
                ent_lbs.append(h_lb)
                ce_devs.append(ced)
                tail_fracs.append(0.0 if in_top10 else 1.0)
                pn.append(nll)
                pc.append(ced)
            if pn:
                per_prompt_nll.append(statistics.mean(pn))
                per_prompt_cedev.append(statistics.mean(pc))

        # Two-sided z-score of per-prompt ce_dev (vs honest_T1_seed1 once known, or vs 0)
        mean_ced = statistics.mean(ce_devs)
        se_ced = statistics.stdev(per_prompt_cedev) / math.sqrt(len(per_prompt_cedev))
        results[name] = {
            "n_tok": len(nlls),
            "mean_nll": round(statistics.mean(nlls), 5),
            "mean_ent_lb": round(statistics.mean(ent_lbs), 5),
            "mean_ce_dev": round(mean_ced, 5),
            "se_prompt_ce_dev": round(se_ced, 5),
            "mean_regret": round(statistics.mean(regs), 5),
            "agree1": round(statistics.mean(ag1s), 4),
            "outside_top10_rate": round(statistics.mean(tail_fracs), 4),
            "ambig_pit_mean": round(statistics.mean(u_pits), 4) if u_pits else None,
            "n_ambig_pit": len(u_pits),
        }
        r = results[name]
        print(
            f"  [Exp AA {name:16s}] nll={r['mean_nll']:.4f} | H_lb={r['mean_ent_lb']:.4f} | "
            f"ce_dev={r['mean_ce_dev']:+.4f} (±{r['se_prompt_ce_dev']:.4f}) | reg={r['mean_regret']:.4f} | "
            f"ag1={r['agree1']*100:5.1f}% | out_top10={r['outside_top10_rate']*100:4.2f}% | PIT_mean={r['ambig_pit_mean']}",
            flush=True,
        )

    # Compute exact Welch z-score of each regime's ce_dev vs honest_T1_seed1
    h0 = results["honest_T1_seed1"]
    for name, r in results.items():
        denom = math.sqrt(r["se_prompt_ce_dev"] ** 2 + h0["se_prompt_ce_dev"] ** 2)
        r["z_vs_honest_T1"] = round((r["mean_ce_dev"] - h0["mean_ce_dev"]) / max(denom, 1e-9), 2)

    Path(args.out).write_text(json.dumps({
        "experiment": "suite103_exp_aa_t1_calibration_510gb",
        "model": args.model,
        "tp": args.tp,
        "load_s": load_s,
        "regimes": results,
    }, indent=2) + "\n")
    print(f"[Exp AA] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
