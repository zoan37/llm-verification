"""The z_0(t) Logit Oscilloscope & Paired Logit-Gap Linear Regression (`experiments/logit_oscilloscope.py`).

Two wild, zero-weight-access diagnostic probes over a 48-token greedy generation (`top_logprobs=20`):

  1. Token-by-Token `z_0(t)` Oscilloscope:
     Applies our IEEE-754 Softmax Shift-Invariance Breaker (`estimate_unshifted_top1_logit`) at
     every step `t = 0..47` to plot the hidden raw unshifted top-1 logit waveform `z_0(t)` across
     time — comparing OpenAI 1P (`FP16`) vs. Azure (`BF16`) on `gpt-4o-2024-08-06`, and GPU FP8
     (`akashml/fp8`, `primeintellect/fp8`) vs. Cerebras Wafer-Scale FP16 vs. `wafer/fp8` vs.
     `nebius/fp4` & `darkbloom/fp4` on `qwen/qwen3.8-27b`.

  2. Shared-Prefix Paired Logit-Gap Regression (`g_B = alpha * g_A + beta + eps`):
     Across all steps where two endpoints share the exact same prefix (before any greedy divergence),
     regresses all paired top-K logit gaps `g_i = lp_0 - lp_i` against each other to decompose
     cross-cloud divergence into:
       - Pure scale / effective-temperature factor (`alpha != 1.0`, `R^2 ~ 0.99`)
       - True quantization / kernel / weight divergence (`alpha ~ 1.0`, `R^2 < 0.95`, high RMSE)

Usage:
    python experiments/logit_oscilloscope.py
"""
from __future__ import annotations

import datetime as dt
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402
from llmverify.forensics import bragg_logit_spectrometry, estimate_unshifted_top1_logit  # noqa: E402

# Crisp prompt that keeps greedy prefixes closely aligned for dozens of tokens while exercising rich vocabulary
PROMPT = (
    "List the first 12 elements of the periodic table, one per line, in the format "
    "'1. Hydrogen (H) - brief 4-word fact'. Start immediately with line 1."
)

GROUPS = {
    "openai/gpt-4o": [
        ("openai", False),
        ("azure", False),
    ],
    "openai/gpt-4o-mini": [
        ("openai", False),
        ("azure", False),
    ],
    "qwen/qwen3.8-27b": [
        ("akashml/fp8", True),
        ("primeintellect/fp8", True),
        ("cerebras/fp16", True),
        ("wafer/fp8", True),
        ("nebius/fp4", True),
        ("darkbloom/fp4", True),
    ],
}


def _collect_trace(model: str, tag: str, no_reasoning: bool, max_tokens: int = 48) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 20,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if no_reasoning:
        body["reasoning"] = {"enabled": False}
    r = openrouter.call("/chat/completions", body, timeout=45)
    if "error" in r:
        return {"ok": False, "error": r["error"], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    lp_c = (ch.get("logprobs") or {}).get("content") or []
    steps = []
    z0_series = []
    for t_idx, stp in enumerate(lp_c):
        tok = str(stp.get("token") or "")
        tls = stp.get("top_logprobs") or []
        dist = {}
        for item in tls:
            tk, val = str(item.get("token")), item.get("logprob")
            if val is not None and math.isfinite(float(val)) and tk not in dist:
                dist[tk] = float(val)
        z0 = estimate_unshifted_top1_logit(dist) if len(dist) >= 6 else None
        z0_mid = z0.z0_midpoint if (z0 and z0.detected) else None
        if z0_mid is not None:
            z0_series.append({"t": t_idx, "tok": tok, "z0": z0_mid, "lo": z0.z0_low, "hi": z0.z0_high, "boundary": z0.boundary_crossed, "dtype": z0.dtype})
        steps.append({"t": t_idx, "tok": tok, "dist": dist, "z0": z0_mid})
    br = bragg_logit_spectrometry([s["dist"] for s in steps[:10] if s["dist"]])
    return {
        "ok": len(steps) > 0,
        "model": model,
        "tag": tag,
        "cost": float((r.get("usage") or {}).get("cost") or 0.0),
        "text": (ch.get("message") or {}).get("content") or "",
        "n_steps": len(steps),
        "lattice_class": br.lattice_class,
        "dyadic": br.dyadic_coherence,
        "z0_hits": len(z0_series),
        "z0_median": round(st.median(x["z0"] for x in z0_series), 3) if z0_series else None,
        "z0_series": z0_series,
        "steps": steps,
    }


def _shared_prefix_regression(a: dict, b: dict) -> dict:
    """Regress paired logit gaps g_B = alpha * g_A + beta across all shared-prefix steps!"""
    sa, sb = a["steps"], b["steps"]
    n_shared = 0
    for xa, xb in zip(sa, sb):
        # Step t sees identical prefix if all previous tokens matched!
        n_shared += 1
        if xa["tok"] != xb["tok"]:
            break  # include the divergence step itself (same prefix!), stop after it

    xs: list[float] = []
    ys: list[float] = []
    z0_pairs: list[tuple[float, float]] = []
    for t in range(n_shared):
        da, db = sa[t]["dist"], sb[t]["dist"]
        if not da or not db:
            continue
        top_a = max(da, key=da.get)
        top_b = max(db, key=db.get)
        if top_a != top_b:
            continue
        va0, vb0 = da[top_a], db[top_b]
        for tok in set(da) & set(db):
            if tok == top_a:
                continue
            ga = va0 - da[tok]
            gb = vb0 - db[tok]
            if 0.05 < ga < 20.0 and 0.05 < gb < 20.0:
                xs.append(ga)
                ys.append(gb)
        if sa[t]["z0"] is not None and sb[t]["z0"] is not None:
            z0_pairs.append((sa[t]["z0"], sb[t]["z0"]))

    if len(xs) < 10:
        return {"n_shared_steps": n_shared, "n_pairs": len(xs)}

    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 1e-12 else 0.0
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if (sxx > 1e-12 and syy > 1e-12) else 0.0
    # Zero-intercept scale factor alpha0 = sum(x*y) / sum(x^2)
    alpha0 = sum(x * y for x, y in zip(xs, ys)) / max(1e-12, sum(x * x for x in xs))
    rmse_raw = math.sqrt(sum((y - x) ** 2 for x, y in zip(xs, ys)) / len(xs))
    rmse_scaled = math.sqrt(sum((y - alpha0 * x) ** 2 for x, y in zip(xs, ys)) / len(xs))

    return {
        "n_shared_steps": n_shared,
        "n_pairs": len(xs),
        "alpha0_scale": round(alpha0, 4),
        "ols_slope": round(slope, 4),
        "ols_intercept": round(intercept, 4),
        "r2": round(r2, 5),
        "rmse_raw": round(rmse_raw, 4),
        "rmse_after_scale": round(rmse_scaled, 4),
        "n_z0_pairs": len(z0_pairs),
        "median_z0_diff_B_minus_A": round(st.median(b0 - a0 for a0, b0 in z0_pairs), 3) if z0_pairs else None,
    }


def main() -> None:
    u0 = openrouter.usage_usd()
    all_traces: dict[str, dict[str, dict]] = {}
    total_cost = 0.0

    for model, targets in GROUPS.items():
        all_traces[model] = {}
        print(f"\n=== COLLECTING 48-TOKEN OSCILLOSCOPE: {model} ===")
        for tag, no_r in targets:
            tr = _collect_trace(model, tag, no_r)
            total_cost += tr.get("cost", 0.0)
            all_traces[model][tag] = tr
            if tr.get("ok"):
                print(
                    f"  {tag:20s} lattice={tr['lattice_class']:12s} n={tr['n_steps']:2d} "
                    f"z0_hits={tr['z0_hits']:2d} z0_med={str(tr['z0_median']):7s} cost=${tr['cost']:.5f}"
                )
            else:
                print(f"  {tag:20s} ERR: {tr.get('error')}")

    comparisons = {}
    print("\n=== PAIRED LOGIT-GAP REGRESSION (g_B = alpha * g_A + eps) ===")
    for model, tr_map in all_traces.items():
        tags = [t for t, v in tr_map.items() if v.get("ok")]
        if len(tags) < 2:
            continue
        ref = tags[0]
        comparisons[model] = {}
        for other in tags[1:]:
            reg = _shared_prefix_regression(tr_map[ref], tr_map[other])
            comparisons[model][f"{ref} -> {other}"] = reg
            print(
                f"  {model:20s} {ref:16s} -> {other:16s} shared={reg.get('n_shared_steps',0):2d} "
                f"pairs={reg.get('n_pairs',0):3d} alpha={reg.get('alpha0_scale')} R2={reg.get('r2')} "
                f"rmse={reg.get('rmse_raw')}->{reg.get('rmse_after_scale')} "
                f"d_z0={reg.get('median_z0_diff_B_minus_A')} (n={reg.get('n_z0_pairs')})"
            )

    u1 = openrouter.usage_usd()
    # Save compact traces (keep z0_series & summary, drop bulky per-step 20-token dicts after regression)
    compact = {}
    for m, tr_map in all_traces.items():
        compact[m] = {}
        for tag, tr in tr_map.items():
            c = {k: v for k, v in tr.items() if k != "steps"}
            compact[m][tag] = c

    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "prompt": PROMPT,
        "spend_reported_usd": round(total_cost, 6),
        "spend_key_delta_usd": round((u1 - u0) if (u0 is not None and u1 is not None) else total_cost, 6),
        "traces": compact,
        "regressions": comparisons,
    }
    out_path = Path("experiments/results/logit_oscilloscope.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path} (spend=${total_cost:.5f}, key_delta=${out['spend_key_delta_usd']:.5f})")


if __name__ == "__main__":
    main()
