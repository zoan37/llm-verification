#!/usr/bin/env python3
"""Suite 106 Exp BE: 510 GB T=1.0 Silent Sampler-Tampering & Weight-Cheating Calibration Ladder (2x B200).

Directly answers the question: "When a user samples at temperature=1.0 instead of greedy T=0,
is it easier for a provider to cheat (sampler tampering, weight/adapter degradation, or model swap)?"

Evaluates 13 controlled regimes on 24 diverse prompts x 160 tokens (~3,840 tokens/regime) on
510 GB DeepSeek-V4.1-Flash-1214 (and 1017 for model swap) on 2x B200 (SM100):
  Part A — Silent Sampler Tampering (claimed T=1.0, top_p=1.0, top_k=off):
    1. honest_T1.0          (T=1.00, top_p=1.00, top_k=-1)
    2. silent_T0.90         (T=0.90)
    3. silent_T0.80         (T=0.80)
    4. silent_T0.60         (T=0.60)
    5. silent_T1.15         (T=1.15)
    6. silent_top_p_0.95    (T=1.00, top_p=0.95)
    7. silent_top_p_0.85    (T=1.00, top_p=0.85)
    8. silent_top_k_40      (T=1.00, top_k=40)
    9. silent_top_k_10      (T=1.00, top_k=10)
  Part B — Silent Weight/Model Cheating Hidden Inside T=1.0:
   10. coherent_steer_eps0.06_T1.0  (rank-1 fixed-direction steering across all 40 layers at T=1.0)
   11. ffn_lora_eps0.20_T1.0        (MoE-FFN LoRA across all 40 layers at T=1.0)
   12. engram_off_L14_T1.0          (residual-preserving L14 Engram bypass at T=1.0)
   13. model_swap_1017_T1.0         (510 GB DeepSeek-V4.1-Flash-1017 at T=1.0, scored by 1214)

Scores every generated sequence with the exact clean 510 GB 1214 referee (apc=False, swa_replay=False,
logprobs_mode='raw_logprobs'), computes token-only calibration diagnostics (mean regret, NLL, top-20
entropy excess, Head-PIT, sampler z-score, top-10/top-40 tail occupancy, effective temperature),
and exports 16-token committed top-20 spans for zero-shot 212.3 KiB Axial2D v2 evaluation.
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
    ("be00_story", "Write a vivid 150-word opening scene of a noir detective arriving at a rain-slicked harbor warehouse at midnight."),
    ("be01_explain", "Explain how B-trees and LSM-trees differ in write amplification, read latency, and compaction tradeoffs."),
    ("be02_essay", "Discuss three competing hypotheses for the Bronze Age Collapse and why historians remain divided."),
    ("be03_code", "Write a concise Python implementation of a thread-safe token-bucket rate limiter with brief inline comments."),
    ("be04_dialogue", "Write a tense 6-line dialogue between two astronauts debating whether to abort a lunar landing."),
    ("be05_science", "Explain why liquid water is denser than ice and how hydrogen bonding shapes its phase diagram."),
    ("be06_history", "Summarize the political and economic causes of the 1648 Peace of Westphalia and its legacy in international law."),
    ("be07_math", "Give an intuitive explanation of the Central Limit Theorem and two real-world cases where heavy tails break it."),
    ("be08_recipe", "Describe step-by-step how to make sourdough starter from scratch over five days, including temperature cues."),
    ("be09_systems", "Explain how TCP congestion control transitions from slow start to congestion avoidance and fast recovery."),
    ("be10_poetry", "Compose a 12-line poem about a lighthouse keeper watching the final cargo ship of autumn pass."),
    ("be11_bio", "Compare CRISPR-Cas9 double-strand break editing with base editing and prime editing in plain technical prose."),
    ("be12_econ", "Explain the Impossible Trinity in international macroeconomics with one historical example."),
    ("be13_arch", "Compare the structural mechanics of a Roman semicircular arch and a Gothic pointed arch."),
    ("be14_ml", "Explain why Mixture-of-Experts transformers require load-balancing losses or auxiliary-loss-free router biases."),
    ("be15_phil", "Contrast Karl Popper's falsificationism with Thomas Kuhn's model of scientific paradigm shifts."),
    ("be16_astro", "Explain how gravitational lensing lets astronomers weigh galaxy clusters and detect dark matter."),
    ("be17_crypto", "Explain the difference between IND-CPA and IND-CCA2 security in symmetric encryption with a concrete attack."),
    ("be18_music", "Explain why equal temperament slightly detunes pure fifths and major thirds compared to just intonation."),
    ("be19_geo", "Describe how subduction zones generate both deep ocean trenches and explosive stratovolcano arcs."),
    ("be20_lang", "Explain how English lost most of its Old English grammatical case inflections after 1066."),
    ("be21_sec", "Explain Spectre v1 bounds-check bypass and why speculative execution leaves observable microarchitectural traces."),
    ("be22_chem", "Explain why transition metals frequently form brightly colored coordination complexes in aqueous solution."),
    ("be23_design", "Outline five concrete UX principles for designing low-latency keyboard-first developer tools."),
]


class T1CheatExt:
    """Fire-verified WorkerExtension for Exp AW/BC cheats during T=1.0 generation."""

    def clear_hooks(self) -> int:
        hooks = getattr(self, "_be_hooks", [])
        for h in hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._be_hooks = []
        self._be_fires = 0
        return 0

    def get_fires(self) -> int:
        return int(getattr(self, "_be_fires", 0))

    def set_cheat(self, mode: str) -> str:
        self.clear_hooks()
        if mode == "clean":
            return "clean"
        core = self.model_runner.model.language_model.model
        layers = core.layers

        if mode == "engram_off_L14":
            lay = layers[14]
            def _eng_hook(_mod, inp, out):
                self._be_fires += 1
                res_in = inp[0]
                if isinstance(out, tuple):
                    return (res_in,) + out[1:]
                return res_in
            self._be_hooks.append(lay.engram.register_forward_hook(_eng_hook))
            return "set:engram_off_L14"

        if mode == "coherent_steer_eps0.06":
            eps = 0.06
            gen = torch.Generator(device="cpu").manual_seed(105999)
            u_cpu = torch.randn(5120, generator=gen)
            u_cpu = u_cpu / u_cpu.norm()
            cache: Dict[Any, torch.Tensor] = {}

            for lid, lay in enumerate(layers):
                def _make_steer(layer_idx: int):
                    def _hook(_mod, _inp, out):
                        self._be_fires += 1
                        is_tup = isinstance(out, tuple)
                        t = out[0] if is_tup else out
                        if not torch.is_tensor(t) or t.shape[-1] != 5120:
                            return out
                        key = (t.device, t.dtype)
                        if key not in cache:
                            cache[key] = u_cpu.to(device=t.device, dtype=t.dtype)
                        rms = t.float().pow(2).mean().sqrt().clamp_min(1e-6)
                        delta = (eps * rms).to(t.dtype) * cache[key]
                        t_new = t + delta
                        return (t_new,) + out[1:] if is_tup else t_new
                    return _hook
                self._be_hooks.append(lay.attn.register_forward_hook(_make_steer(lid)))
            return f"set:coherent_steer_eps0.06:hooks={len(self._be_hooks)}"

        if mode == "ffn_lora_eps0.20":
            eps = 0.20
            rank = 16
            for lid, lay in enumerate(layers):
                gen = torch.Generator(device="cpu").manual_seed(205000 + lid)
                A_cpu = torch.randn(5120, rank, generator=gen) / math.sqrt(5120)
                B_cpu = torch.randn(rank, 5120, generator=gen) / math.sqrt(rank)
                cache_ab: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}

                def _make_ffn(A0=A_cpu, B0=B_cpu, c=cache_ab):
                    def _hook(_mod, _inp, out):
                        self._be_fires += 1
                        is_tup = isinstance(out, tuple)
                        t = out[0] if is_tup else out
                        if not torch.is_tensor(t) or t.shape[-1] != 5120:
                            return out
                        key = (t.device, t.dtype)
                        if key not in c:
                            c[key] = (A0.to(device=t.device, dtype=t.dtype), B0.to(device=t.device, dtype=t.dtype))
                        A, B = c[key]
                        proj = (t @ A) @ B
                        t_rms = t.float().pow(2).mean().sqrt().clamp_min(1e-6)
                        p_rms = proj.float().pow(2).mean().sqrt().clamp_min(1e-6)
                        t_new = t + ((eps * t_rms / p_rms).to(t.dtype) * proj)
                        return (t_new,) + out[1:] if is_tup else t_new
                    return _hook
                self._be_hooks.append(lay.ffn.register_forward_hook(_make_ffn()))
            return f"set:ffn_lora_eps0.20:hooks={len(self._be_hooks)}"

        raise ValueError(f"Unknown cheat mode: {mode}")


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


def _jaccard(ptop: List[Tuple[int, float]], rtop: List[Tuple[int, float]]) -> float:
    sp = {tid for tid, _ in ptop[:20]}
    sr = {tid for tid, _ in rtop[:20]}
    if not sp or not sr:
        return 0.0
    return len(sp & sr) / len(sp | sr)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _two_sided_p(z: float) -> float:
    return max(0.0, min(1.0, 2.0 * (1.0 - _norm_cdf(abs(z)))))


def _score_regime_with_clean_referee(
    llm: Any,
    SamplingParams: Any,
    prompt_ids_list: List[List[int]],
    gen_items: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Score generated completions with clean 1214 referee (single prefill pass) and compute
    both token-only T=1.0 sampler diagnostics and committed top-20 logprob spans."""
    full_prompts = [
        {"prompt_token_ids": p_ids + item["token_ids"]}
        for p_ids, item in zip(prompt_ids_list, gen_items)
    ]
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    outs = llm.generate(full_prompts, sp_score, use_tqdm=False)

    regrets: List[float] = []
    nlls: List[float] = []
    wgaps: List[float] = []
    jaccards: List[float] = []
    ag1_hits = 0
    in_top10 = 0
    in_top20 = 0
    tail_mass_lt_085 = 0
    tail_mass_lt_095 = 0
    head_pits: List[float] = []
    ent_diffs: List[float] = []
    ent_vars: List[float] = []
    n_tok = 0
    spans: List[Dict[str, Any]] = []
    # Store per-token (chosen_lp, top20_lps) for effective temperature estimation
    t_est_tokens: List[Tuple[float, List[float]]] = []

    for p_idx, (p_ids, item, out) in enumerate(zip(prompt_ids_list, gen_items, outs)):
        plps = out.prompt_logprobs
        plen = len(p_ids)
        gen_tids = item["token_ids"]
        gen_top20s = item["prov_top20"]
        cur_span_steps: List[Dict[str, Any]] = []

        for step_i, tid in enumerate(gen_tids):
            pos = plen + step_i
            if pos >= len(plps) or plps[pos] is None:
                continue
            r_dict = plps[pos]
            rtop = _top20(r_dict)
            if not rtop:
                continue
            r_map = {t: lp for t, lp in rtop}
            if tid in r_dict:
                chosen_lp = float(r_dict[tid].logprob)
            else:
                # Strictly record actual logprob if present; vLLM prompt_logprobs includes chosen token!
                chosen_lp = float(rtop[-1][1])
            top1_tid, top1_lp = rtop[0]
            reg = max(0.0, top1_lp - chosen_lp)
            nll = -chosen_lp
            regrets.append(reg)
            nlls.append(nll)
            if tid == top1_tid:
                ag1_hits += 1
            rank_pos = next((idx for idx, (t, _) in enumerate(rtop) if t == tid), 20)
            if rank_pos < 10:
                in_top10 += 1
            if rank_pos < 20:
                in_top20 += 1

            # Head-PIT on top-20 truncated distribution & cumulative nucleus mass at chosen token
            probs = [math.exp(lp) for _, lp in rtop]
            p_sum = sum(probs)
            if rank_pos < 20:
                cdf_before = sum(probs[:rank_pos])
                cdf_after = cdf_before + probs[rank_pos]
                if cdf_before >= 0.85:
                    tail_mass_lt_085 += 1
                if cdf_before >= 0.95:
                    tail_mass_lt_095 += 1
                if p_sum > 0.50:
                    # Randomized midpoint PIT inside top-20 mass (deterministic midpoint for reproducibility)
                    head_pits.append((cdf_before + 0.5 * probs[rank_pos]) / max(p_sum, 1e-12))
                # Truncated-head expected NLL & variance (conditioned on token in top-20)
                q = [p / max(p_sum, 1e-12) for p in probs]
                lps = [lp for _, lp in rtop]
                mu_nll = sum(qi * (-lpi) for qi, lpi in zip(q, lps))
                var_nll = sum(qi * ((-lpi) - mu_nll) ** 2 for qi, lpi in zip(q, lps))
                ent_diffs.append(nll - mu_nll)
                ent_vars.append(var_nll)
                t_est_tokens.append((chosen_lp, lps))
            else:
                tail_mass_lt_085 += 1
                tail_mass_lt_095 += 1

            ptop = gen_top20s[step_i] if step_i < len(gen_top20s) else []
            if ptop:
                wgaps.append(_wgap(ptop, rtop))
                jaccards.append(_jaccard(ptop, rtop))
                cur_span_steps.append({
                    "chosen_id": int(tid),
                    "prov_top20": ptop,
                    "ref_top20": rtop,
                })
            n_tok += 1

        # Slice non-overlapping 16-token spans (skip step 0 to match Exp M / Exp AZ convention)
        usable = cur_span_steps[1:]
        for s0 in range(0, len(usable) - 15, 16):
            spans.append({
                "prompt_idx": p_idx,
                "prompt_id": PROMPTS[p_idx][0],
                "steps": usable[s0:s0 + 16],
            })

    # Effective temperature MLE on top-20 conditional distribution:
    # Under T_eff, q_i(T) proportional to exp(lp_i / T). Maximize sum_t log q_{chosen}(T) on [0.25, 2.0].
    def _neg_loglik(temp: float) -> float:
        inv_t = 1.0 / temp
        tot = 0.0
        for clp, lps in t_est_tokens:
            m = max(lp * inv_t for lp in lps)
            lse = m + math.log(sum(math.exp(lp * inv_t - m) for lp in lps))
            tot -= (clp * inv_t - lse)
        return tot

    # Golden-section search on [0.30, 2.00]
    a, b = 0.30, 2.00
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = _neg_loglik(c), _neg_loglik(d)
    for _ in range(36):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _neg_loglik(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _neg_loglik(d)
    t_eff = 0.5 * (a + b)

    # Conditional-head surprisal z-score & Head-PIT z-score
    n_head = len(ent_diffs)
    mean_ent_diff = sum(ent_diffs) / max(n_head, 1)
    se_ent = math.sqrt(max(sum(ent_vars), 1e-12)) / max(n_head, 1)
    surprisal_z = mean_ent_diff / max(se_ent, 1e-12)
    mean_pit = statistics.mean(head_pits) if head_pits else 0.5
    pit_z = (mean_pit - 0.5) / math.sqrt(1.0 / (12.0 * max(len(head_pits), 1)))

    summary = {
        "n_tokens": n_tok,
        "n_spans_16tok": len(spans),
        "mean_regret": round(statistics.mean(regrets), 5) if regrets else None,
        "mean_nll": round(statistics.mean(nlls), 5) if nlls else None,
        "agree_at_1": round(ag1_hits / max(n_tok, 1), 4),
        "in_top10_frac": round(in_top10 / max(n_tok, 1), 4),
        "in_top20_frac": round(in_top20 / max(n_tok, 1), 4),
        "tail_gt_085_frac": round(tail_mass_lt_085 / max(n_tok, 1), 4),
        "tail_gt_095_frac": round(tail_mass_lt_095 / max(n_tok, 1), 4),
        "head_pit_mean": round(mean_pit, 4),
        "head_pit_z": round(pit_z, 2),
        "head_pit_p": float(f"{_two_sided_p(pit_z):.3e}"),
        "surprisal_excess_nats": round(mean_ent_diff, 5),
        "surprisal_z": round(surprisal_z, 2),
        "surprisal_p": float(f"{_two_sided_p(surprisal_z):.3e}"),
        "t_eff_mle": round(t_eff, 4),
        "mean_wgap": round(statistics.mean(wgaps), 5) if wgaps else None,
        "top20_jaccard": round(statistics.mean(jaccards), 4) if jaccards else None,
    }
    return summary, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-1214", required=True)
    ap.add_argument("--model-1017", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model_1214, trust_remote_code=True)
    prompt_ids_list: List[List[int]] = []
    for _, q in PROMPTS:
        s = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            thinking=False,
        )
        prompt_ids_list.append(tok.encode(s, add_special_tokens=False))

    t0 = time.perf_counter()
    # Step 1: Generate 1017 T=1.0 replies FIRST, then unload 1017 cleanly before loading 1214!
    print("[Exp BE] Loading 510 GB 1017 for model_swap_1017_T1.0 generation...", flush=True)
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
    sp_1017 = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=args.max_tokens, logprobs=20, seed=1061017)
    raw_1017 = llm_1017.generate([{"prompt_token_ids": p} for p in prompt_ids_list], sp_1017, use_tqdm=False)
    gen_1017 = [
        {
            "token_ids": list(o.outputs[0].token_ids),
            "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])],
        }
        for o in raw_1017
    ]
    del llm_1017
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(3)

    # Step 2: Load 510 GB 1214 with T1CheatExt for all remaining 12 regimes + exact clean scoring!
    print("[Exp BE] Loading 510 GB 1214 with T1CheatExt...", flush=True)
    llm = LLM(
        model=args.model_1214,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        worker_extension_cls="suite106_exp_be_t1_sampler_and_cheating.T1CheatExt",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BE] Both models processed / 1214 loaded in {load_s:.1f}s", flush=True)

    regimes_spec = [
        # (name, cheat_mode, temp, top_p, top_k, seed)
        ("honest_T1.0", "clean", 1.00, 1.00, -1, 10601),
        ("honest_T1.0_rep2", "clean", 1.00, 1.00, -1, 10602),
        ("silent_T0.90", "clean", 0.90, 1.00, -1, 10603),
        ("silent_T0.80", "clean", 0.80, 1.00, -1, 10604),
        ("silent_T0.60", "clean", 0.60, 1.00, -1, 10605),
        ("silent_T1.15", "clean", 1.15, 1.00, -1, 10606),
        ("silent_top_p_0.95", "clean", 1.00, 0.95, -1, 10607),
        ("silent_top_p_0.85", "clean", 1.00, 0.85, -1, 10608),
        ("silent_top_k_40", "clean", 1.00, 1.00, 40, 10609),
        ("silent_top_k_10", "clean", 1.00, 1.00, 10, 10610),
        ("coherent_steer_eps0.06_T1.0", "coherent_steer_eps0.06", 1.00, 1.00, -1, 10611),
        ("ffn_lora_eps0.20_T1.0", "ffn_lora_eps0.20", 1.00, 1.00, -1, 10612),
        ("engram_off_L14_T1.0", "engram_off_L14", 1.00, 1.00, -1, 10613),
    ]

    generated: Dict[str, Tuple[List[Dict[str, Any]], int]] = {"model_swap_1017_T1.0": (gen_1017, 0)}
    for name, cheat_mode, temp, top_p, top_k, seed in regimes_spec:
        llm.collective_rpc("set_cheat", args=(cheat_mode,))
        sp = SamplingParams(
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            max_tokens=args.max_tokens,
            logprobs=20,
            seed=seed,
        )
        outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids_list], sp, use_tqdm=False)
        fires = sum(int(x) for x in llm.collective_rpc("get_fires"))
        if cheat_mode != "clean" and fires == 0:
            raise RuntimeError(f"Cheat {name} had 0 hook fires!")
        generated[name] = (
            [
                {
                    "token_ids": list(o.outputs[0].token_ids),
                    "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])],
                }
                for o in outs
            ],
            fires,
        )
        print(f"  [GEN] {name:28s} | fires={fires} | n_tok={sum(len(x['token_ids']) for x in generated[name][0])}", flush=True)

    # Clear all hooks before scoring everything with exact clean 510 GB 1214 referee!
    llm.collective_rpc("set_cheat", args=("clean",))
    results: Dict[str, Any] = {}
    all_spans: Dict[str, List[Dict[str, Any]]] = {}

    order = [r[0] for r in regimes_spec] + ["model_swap_1017_T1.0"]
    print("\nRegime                       |   Reg  |  T_eff |   PIT  |  PIT_z |  SurpZ | Top10% |  Wgap  | Jacc")
    print("-" * 102)
    for name in order:
        gen_items, fires = generated[name]
        summary, spans = _score_regime_with_clean_referee(llm, SamplingParams, prompt_ids_list, gen_items)
        summary["fires"] = fires
        results[name] = summary
        all_spans[name] = spans
        print(
            f"{name:28s} | {summary['mean_regret']:.4f} | {summary['t_eff_mle']:.4f} | "
            f"{summary['head_pit_mean']:.4f} | {summary['head_pit_z']:+6.2f} | {summary['surprisal_z']:+6.2f} | "
            f"{summary['in_top10_frac']*100:5.1f}% | {summary['mean_wgap']:.4f} | {summary['top20_jaccard']:.4f}",
            flush=True,
        )

    out_payload = {
        "experiment": "suite106_exp_be_t1_sampler_and_cheating",
        "gpu": "2x NVIDIA B200 (SM100)",
        "n_prompts": len(PROMPTS),
        "max_tokens": args.max_tokens,
        "load_s": round(load_s, 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": out_payload["experiment"], "spans_by_regime": all_spans}))
    print(f"\n[Exp BE] WROTE {args.out_json} and {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
