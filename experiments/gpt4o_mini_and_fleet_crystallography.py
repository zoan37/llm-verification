"""Closed-Model (`gpt-4o-mini`) Triple-Split & 14-Host DeepSeek Crystallography / Sampler Atlas.

1. Tests `openai/gpt-4o-mini` (OpenAI 1P vs. Azure) across all three hardware/pipeline axes that
   previously split `openai/gpt-4o` (FP16 vs. BF16 8x lattice, paired logit-gap regression RMSE/R^2,
   and `top_p`-before-`temperature` vs. `temperature`-before-`top_p` sampler order, n=24).
2. Maps the IEEE-754 `lm_head` Bragg crystal lattice (`BF16_1/8`, `BF16_1/16`, `FP16_1/64`,
   `FP16_1/128`, `FP32_CONTINUOUS`), unshifted `z_0` cliff recovery, and sampler pipeline order
   across 14 distinct `deepseek/deepseek-v4.1-flash-1017` hosts—including DeepSeek 1P, NEAR AI
   (hardware GPU TEE), Google Vertex, Cloudflare, Fireworks, Together, Nebius FP4, Wafer MXFP4,
   Ambient FP4, Parasail, Novita, Modal, DigitalOcean, and Baidu.

Usage:
    python experiments/gpt4o_mini_and_fleet_crystallography.py
"""
from __future__ import annotations

import datetime as dt
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402
from llmverify.forensics import (  # noqa: E402
    bragg_logit_spectrometry,
    estimate_unshifted_top1_logit,
)

OSC_PROMPT = (
    "Explain in one concise technical paragraph how IEEE-754 bfloat16 rounding affects "
    "attention softmax stability during transformer inference."
)

SAMPLER_PROMPT = (
    "Pick ONE single English word describing a natural color (like Blue, Red, Green, Amber, "
    "Silver, Violet, Crimson, Ochre, Indigo, Coral). Output ONLY that single word."
)

DEEPSEEK_HOSTS = [
    "deepseek",
    "near-ai",
    "google-vertex/global",
    "cloudflare",
    "fireworks",
    "together",
    "nebius/fp4",
    "wafer/mxfp4",
    "ambient/fp4",
    "parasail/fp8",
    "novita/fp8",
    "modal",
    "digitalocean",
    "baidu/fp8",
]


def _extract_steps(resp: dict) -> List[Dict[str, float]]:
    choices = resp.get("choices") or []
    if not choices:
        return []
    lp_obj = choices[0].get("logprobs") or {}
    content = lp_obj.get("content") or []
    steps: List[Dict[str, float]] = []
    for tok in content:
        top = tok.get("top_logprobs") or []
        d: Dict[str, float] = {}
        for item in top:
            t = item.get("token")
            v = item.get("logprob")
            if t is not None and v is not None:
                d[str(t)] = float(v)
        if not d and tok.get("token") is not None and tok.get("logprob") is not None:
            d[str(tok["token"])] = float(tok["logprob"])
        if d:
            steps.append(d)
    return steps


def _call_lp(
    model: str,
    tag: str,
    prompt: str,
    *,
    max_tokens: int = 24,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    top_logprobs: int = 20,
    seed: Optional[int] = None,
) -> dict:
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if not model.startswith("openai/"):
        body["reasoning"] = {"enabled": False}
    if top_p is not None:
        body["top_p"] = top_p
    if seed is not None:
        body["seed"] = seed
    return openrouter.call("/chat/completions", body, timeout=45)


def _sampler_order_test(
    model: str,
    tag: str,
    *,
    n_samples: int = 16,
) -> dict:
    """Distinguish `top_p` before `temp` vs. `temp` before `top_p` with exact null p-value.

    At `T=1`, suppose top-1 probability is `p1` (ideally 0.35..0.88). Set `top_p = min(0.95, p1 + 0.01)`
    and `temperature = 2.0`:
      - If `top_p` is applied BEFORE `temperature`: the nucleus at T=1 contains ONLY top-1 (since
        cum_prob(top-1) >= top_p - eps, or at most 1-2 tokens), so 100% of samples collapse to top-1!
      - If `temperature = 2.0` is applied BEFORE `top_p`: dividing logits by 2 flattens `p1(T=2)`
        sharply downward, pulling many runner-up tokens into the nucleus so samples diversify.
    """
    base = _call_lp(model, tag, SAMPLER_PROMPT, max_tokens=2, temperature=0.0, top_logprobs=20)
    cost = float(((base.get("usage") or {}).get("cost")) or 0.0)
    if "error" in base:
        return {"ok": False, "err": base["error"].get("status"), "cost": cost}
    steps = _extract_steps(base)
    if not steps:
        return {"ok": False, "err": "no_logprobs", "cost": cost}
    d0 = steps[0]
    items = sorted(d0.items(), key=lambda kv: kv[1], reverse=True)
    if len(items) < 3:
        return {"ok": False, "err": "too_few_top_logprobs", "cost": cost}

    top1_tok, lp1 = items[0]
    p1_t1 = math.exp(min(0.0, lp1))
    # Compute expected top-1 probability if T=2.0 is applied BEFORE top_p=p_cut
    # Choose p_cut strictly below p1_t1 (e.g. p1_t1 * 0.85, clamped to [0.15, 0.90]) so T=1 nucleus is STRICTLY {top1}
    if p1_t1 < 0.20:
        return {"ok": False, "err": f"p1_too_low({p1_t1:.3f})", "cost": cost}
    p_cut = round(min(0.90, max(0.10, p1_t1 * 0.82)), 3)

    # Under TEMP_BEFORE_TOPP at T=2.0, unnormalized weights on top-K are exp(lp_i / 2.0)
    w_t2 = [(tok, math.exp(lp / 2.0)) for tok, lp in items]
    z_t2 = sum(w for _, w in w_t2)
    probs_t2 = [(tok, w / z_t2) for tok, w in w_t2]
    # Nucleus under TEMP_BEFORE_TOPP: keep tokens until cum >= p_cut
    nuc = []
    cum = 0.0
    for tok, pr in probs_t2:
        nuc.append((tok, pr))
        cum += pr
        if cum >= p_cut:
            break
    nuc_sum = sum(pr for _, pr in nuc)
    p1_under_temp_first = nuc[0][1] / max(1e-12, nuc_sum)

    hits_top1 = 0
    observed: Dict[str, int] = {}
    ok_n = 0
    for i in range(n_samples):
        r = _call_lp(
            model, tag, SAMPLER_PROMPT,
            max_tokens=2, temperature=2.0, top_p=p_cut, top_logprobs=5, seed=1000 + i,
        )
        cost += float(((r.get("usage") or {}).get("cost")) or 0.0)
        if "error" in r:
            continue
        st = _extract_steps(r)
        if st:
            # First returned token
            choices = r.get("choices") or []
            tok_out = (((choices[0].get("logprobs") or {}).get("content") or [{}])[0]).get("token")
            if tok_out is None:
                tok_out = (choices[0].get("message") or {}).get("content") or ""
        else:
            choices = r.get("choices") or []
            tok_out = (choices[0].get("message") or {}).get("content") or ""
        tok_out = str(tok_out)
        ok_n += 1
        observed[tok_out] = observed.get(tok_out, 0) + 1
        if tok_out == top1_tok or tok_out.strip().lower() == top1_tok.strip().lower():
            hits_top1 += 1

    if ok_n < 8:
        return {"ok": False, "err": f"only_{ok_n}_samples", "cost": cost}

    # Exact binomial upper-tail p-value under H0 = TEMP_BEFORE_TOPP (prob = p1_under_temp_first)
    p0 = min(0.9999, max(0.0001, p1_under_temp_first))
    pval_temp_first = sum(
        math.comb(ok_n, k) * (p0 ** k) * ((1.0 - p0) ** (ok_n - k))
        for k in range(hits_top1, ok_n + 1)
    )
    if hits_top1 == ok_n and len(nuc) >= 2 and pval_temp_first < 0.01:
        verdict = "TOPP_BEFORE_TEMP"
    elif hits_top1 < ok_n and len(observed) >= 2:
        verdict = "TEMP_BEFORE_TOPP"
    elif pval_temp_first < 0.01:
        verdict = "LIKELY_TOPP_BEFORE_TEMP"
    else:
        verdict = "INCONCLUSIVE_LOW_ENTROPY"

    return {
        "ok": True,
        "top1_tok": top1_tok,
        "p1_t1": round(p1_t1, 4),
        "p_cut": p_cut,
        "temp_first_nucleus_size": len(nuc),
        "p1_under_temp_first": round(p1_under_temp_first, 4),
        "hits_top1": hits_top1,
        "n_samples": ok_n,
        "n_distinct": len(observed),
        "observed": observed,
        "pval_vs_temp_first": round(pval_temp_first, 6),
        "verdict": verdict,
        "cost": round(cost, 6),
    }


def _paired_gap_regression(steps_a: List[Dict[str, float]], steps_b: List[Dict[str, float]]) -> dict:
    """Compare pairwise top-K logit gaps on shared tokens across aligned steps (teacher-forced prefix match)."""
    xs, ys = [], []
    exact_token_matches = 0
    n_aligned = min(len(steps_a), len(steps_b))
    for i in range(n_aligned):
        da, db = steps_a[i], steps_b[i]
        top_a = max(da, key=da.get)
        top_b = max(db, key=db.get)
        if top_a == top_b:
            exact_token_matches += 1
        else:
            # Stop comparing once autoregressive trajectories diverge!
            break
        la0, lb0 = da[top_a], db[top_b]
        for tok in set(da) & set(db):
            if tok == top_a:
                continue
            ga, gb = la0 - da[tok], lb0 - db[tok]
            if 0.05 < ga < 25.0 and 0.05 < gb < 25.0:
                xs.append(ga)
                ys.append(gb)
    if len(xs) < 4:
        return {"n_shared_gaps": len(xs), "matched_prefix_tokens": exact_token_matches}
    diffs = [x - y for x, y in zip(xs, ys)]
    rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    mx, my = statistics.mean(xs), statistics.mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    r2 = (cov * cov) / (vx * vy) if (vx > 0 and vy > 0) else 0.0
    slope = cov / vx if vx > 0 else 1.0
    return {
        "matched_prefix_tokens": exact_token_matches,
        "n_shared_gaps": len(xs),
        "rmse": round(rmse, 4),
        "r2": round(r2, 5),
        "slope": round(slope, 4),
        "max_abs_diff": round(max(abs(d) for d in diffs), 4),
    }


def _analyze_host(model: str, tag: str, *, max_tokens: int = 24, n_sampler: int = 16) -> Tuple[dict, List[Dict[str, float]]]:
    r = _call_lp(model, tag, OSC_PROMPT, max_tokens=max_tokens, temperature=0.0, top_logprobs=20)
    cost = float(((r.get("usage") or {}).get("cost")) or 0.0)
    if "error" in r:
        return {"tag": tag, "ok": False, "err": r["error"].get("status"), "cost": cost}, []
    steps = _extract_steps(r)
    if not steps:
        return {"tag": tag, "ok": False, "err": "no_logprobs", "cost": cost}, []

    bragg = bragg_logit_spectrometry(steps)
    z0_hits = []
    for idx, st in enumerate(steps):
        est = estimate_unshifted_top1_logit(st)
        if est.detected:
            z0_hits.append({
                "step": idx,
                "dtype": est.dtype,
                "boundary": est.boundary_crossed,
                "z0_mid": est.z0_midpoint,
                "interval": [est.z0_low, est.z0_high],
            })

    sampler = _sampler_order_test(model, tag, n_samples=n_sampler)
    cost += sampler.get("cost", 0.0)
    return {
        "tag": tag,
        "ok": True,
        "n_steps": len(steps),
        "bragg": {
            "n_gaps": bragg.n_gaps,
            "lattice_class": bragg.lattice_class,
            "base_freq": bragg.base_freq,
            "dyadic_coherence": bragg.dyadic_coherence,
        },
        "z0_cliffs_detected": len(z0_hits),
        "z0_median": round(statistics.median([h["z0_mid"] for h in z0_hits]), 3) if z0_hits else None,
        "z0_sample": z0_hits[:5],
        "sampler_pipeline": sampler,
        "cost": round(cost, 6),
    }, steps


def main() -> None:
    u0 = openrouter.usage_usd()
    total_cost = 0.0

    print("=== 1. OpenAI gpt-4o-mini Triple Split (OpenAI 1P vs Azure) ===")
    mini_oai, mini_oai_steps = _analyze_host("openai/gpt-4o-mini", "openai", max_tokens=32, n_sampler=24)
    mini_az, mini_az_steps = _analyze_host("openai/gpt-4o-mini", "azure", max_tokens=32, n_sampler=24)
    total_cost += mini_oai.get("cost", 0.0) + mini_az.get("cost", 0.0)
    mini_reg = _paired_gap_regression(mini_oai_steps, mini_az_steps)
    for rec in (mini_oai, mini_az):
        if rec.get("ok"):
            b = rec["bragg"]
            sp = rec["sampler_pipeline"]
            print(
                f"  gpt-4o-mini @ {rec['tag']:8s} | lattice={b['lattice_class']:15s} "
                f"C8={b['dyadic_coherence']['8']:+.3f} C16={b['dyadic_coherence']['16']:+.3f} "
                f"C64={b['dyadic_coherence']['64']:+.3f} C128={b['dyadic_coherence']['128']:+.3f} | "
                f"z0_cliffs={rec['z0_cliffs_detected']} (med={rec['z0_median']}) | "
                f"sampler={sp.get('verdict')} ({sp.get('hits_top1')}/{sp.get('n_samples')}, p={sp.get('pval_vs_temp_first')})"
            )
    print(f"  gpt-4o-mini paired gap regression (OpenAI vs Azure): {mini_reg}")

    print("\n=== 2. 14-Host DeepSeek V4.1 Flash Crystallography & Sampler Atlas ===")
    ds_results = []
    ds_steps_by_host: Dict[str, List[Dict[str, float]]] = {}
    for tag in DEEPSEEK_HOSTS:
        rec, steps = _analyze_host("deepseek/deepseek-v4.1-flash-1017", tag, max_tokens=16, n_sampler=16)
        total_cost += rec.get("cost", 0.0)
        ds_results.append(rec)
        if steps:
            ds_steps_by_host[tag] = steps
        if rec.get("ok"):
            b = rec["bragg"]
            sp = rec["sampler_pipeline"]
            print(
                f"  {tag:22s} | {b['lattice_class']:15s} "
                f"C8={b['dyadic_coherence']['8']:+.2f} C16={b['dyadic_coherence']['16']:+.2f} "
                f"C64={b['dyadic_coherence']['64']:+.2f} C128={b['dyadic_coherence']['128']:+.2f} | "
                f"z0={str(rec['z0_median']):6s}({rec['z0_cliffs_detected']:2d}) | "
                f"{sp.get('verdict','err'):24s} ({sp.get('hits_top1')}/{sp.get('n_samples')}, p={sp.get('pval_vs_temp_first')})"
            )
        else:
            print(f"  {tag:22s} | ERR({rec.get('err')})")

    # Pairwise gap regression against deepseek 1P reference
    ds_vs_1p = {}
    if "deepseek" in ds_steps_by_host:
        ref = ds_steps_by_host["deepseek"]
        for tag, st in ds_steps_by_host.items():
            if tag != "deepseek":
                ds_vs_1p[tag] = _paired_gap_regression(ref, st)

    u1 = openrouter.usage_usd()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reported_cost_usd": round(total_cost, 5),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "gpt4o_mini_triple_split": {
            "openai": mini_oai,
            "azure": mini_az,
            "paired_gap_regression": mini_reg,
        },
        "deepseek_14host_atlas": ds_results,
        "deepseek_vs_1p_regression": ds_vs_1p,
    }
    out_path = Path(__file__).resolve().parent / "results" / "gpt4o_mini_and_fleet_crystallography.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path.name} (cost=${total_cost:.4f}, OR delta=${(u1-u0) if (u0 and u1) else 0:.4f})")


if __name__ == "__main__":
    main()
