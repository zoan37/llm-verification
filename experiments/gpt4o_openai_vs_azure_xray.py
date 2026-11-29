"""OpenAI 1P vs. Microsoft Azure GPT-4o / GPT-4o-mini Crystallography & Checkpoint Tomography.

Tests why `openai/gpt-4o` on OpenAI 1P showed FP16 (1/64) and a 2.7188-nat top1-top2 gap while
`openai/gpt-4o` on Azure showed BF16 (1/8) and a 1.7500-nat gap!

Probes ALL live `gpt-4o` / `gpt-4o-mini` aliases & dated snapshots across BOTH OpenAI 1P and Azure
on 6 diverse step-0 prompts (`max_tokens=1, top_logprobs=20, T=0.0`) + checks `system_fingerprint`
and `model` response fields + runs a Logit-Bias Vernier Staircase (`b = 0.0, 0.03, 0.07, 0.15, 0.50`)
to test whether `logit_bias` is applied in FP32 or native BF16/FP16!

Usage:
    python experiments/gpt4o_openai_vs_azure_xray.py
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

MODELS = [
    "openai/gpt-4o",
    "openai/gpt-4o-2024-11-20",
    "openai/gpt-4o-2024-08-06",
    "openai/gpt-4o-2024-05-13",
    "openai/gpt-4o-mini",
    "openai/gpt-4o-mini-2024-07-18",
]

PROMPTS = [
    "Name one European capital city. Reply with one word only.",
    "Choose one random lowercase English letter from a to z. Reply with one letter only.",
    "Pick one playing card suit at random. Reply with one word: Hearts, Diamonds, Clubs, or Spades.",
    "Pick a single color. Reply with one word only.",
    "Name one chemical element. Reply with one word only.",
    "Pick a single random integer from 1 to 9. Reply with one digit only.",
]


def _dist_metrics(da: dict[str, float], db: dict[str, float], floor: float = -8.0) -> tuple[float, float]:
    pa = {k: math.exp(min(v, 0.0)) for k, v in da.items()}
    pb = {k: math.exp(min(v, 0.0)) for k, v in db.items()}
    sa, sb = sum(pa.values()), sum(pb.values())
    if sa > 1.0:
        pa = {k: v / sa for k, v in pa.items()}
    if sb > 1.0:
        pb = {k: v / sb for k, v in pb.items()}
    ks = set(da) | set(db)
    wgap = 0.5 * (
        sum(pa.get(k, 0.0) * abs(max(da.get(k, floor), floor) - max(db.get(k, floor), floor)) for k in ks)
        + sum(pb.get(k, 0.0) * abs(max(da.get(k, floor), floor) - max(db.get(k, floor), floor)) for k in ks)
    )
    t5 = set(sorted(da, key=lambda k: -da[k])[:5]) | set(sorted(db, key=lambda k: -db[k])[:5])
    l1 = sum(abs(max(da.get(k, floor), floor) - max(db.get(k, floor), floor)) for k in t5) / max(1, len(t5))
    return wgap, l1


def main() -> None:
    u0 = openrouter.usage_usd()
    targets = []
    for m in MODELS:
        try:
            eps = openrouter.endpoints(m)
            for ep in eps:
                tag = openrouter.endpoint_tag(ep)
                if tag in ("openai", "azure"):
                    targets.append((m, tag))
        except Exception as e:
            print(f"skip {m}: {e}")

    print(f"X-raying {len(targets)} OpenAI/Azure GPT-4o family endpoints × {len(PROMPTS)} prompts...")
    records = []
    total_cost = 0.0
    for m, tag in targets:
        dists = []
        fps = set()
        resp_models = set()
        cost = 0.0
        for p in PROMPTS:
            r = openrouter.call("/chat/completions", {
                "model": m,
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "max_tokens": 1,
                "logprobs": True,
                "top_logprobs": 20,
                "usage": {"include": True},
                "provider": {"order": [tag], "allow_fallbacks": False},
            }, timeout=30)
            if "error" in r:
                dists.append({})
                continue
            cost += float((r.get("usage") or {}).get("cost") or 0.0)
            if r.get("system_fingerprint"):
                fps.add(r["system_fingerprint"])
            if r.get("model"):
                resp_models.add(r["model"])
            ch = openrouter.first_choice(r) or {}
            tls = ((ch.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or []
            d = {}
            for item in tls:
                t, v = str(item.get("token")), item.get("logprob")
                if v is not None and t not in d:
                    d[t] = float(v)
            dists.append(d)
        total_cost += cost
        valid = [d for d in dists if len(d) >= 5]
        br = bragg_logit_spectrometry(valid)
        z0s = [estimate_unshifted_top1_logit(d) for d in valid]
        z0_hits = [{"p": i, "z0": z.z0_midpoint, "range": [z.z0_low, z.z0_high], "note": z.note} for i, z in enumerate(z0s) if z.detected]
        rec = {
            "id": f"{m} @ {tag}",
            "model": m,
            "tag": tag,
            "cost": round(cost, 6),
            "n_ok": len(valid),
            "system_fingerprints": sorted(fps),
            "response_models": sorted(resp_models),
            "lattice_class": br.lattice_class,
            "dyadic": br.dyadic_coherence,
            "z0_hits": z0_hits,
            "top1_choices": [max(d, key=d.get) if d else None for d in dists],
            "dists": dists,
        }
        records.append(rec)
        print(
            f"  {rec['id']:38s} lattice={br.lattice_class:12s} C(8)={br.dyadic_coherence['8']:+.2f} "
            f"C(64)={br.dyadic_coherence['64']:+.2f} fp={rec['system_fingerprints']} top1={rec['top1_choices']}"
        )

    # Pairwise matrix across all GPT-4o (non-mini) endpoints to reveal exact checkpoint identity!
    g4o = [r for r in records if "mini" not in r["model"] and r["n_ok"] == len(PROMPTS)]
    print("\n=== PAIRWISE WGap MATRIX (GPT-4o variants: OpenAI 1P vs Azure) ===")
    matrix_4o = {}
    for a in g4o:
        row_scores = {}
        for b in g4o:
            ws = [_dist_metrics(da, db)[0] for da, db in zip(a["dists"], b["dists"])]
            row_scores[b["id"]] = round(st.mean(ws), 4)
        matrix_4o[a["id"]] = row_scores
        nearest = sorted([(k, v) for k, v in row_scores.items() if k != a["id"]], key=lambda kv: kv[1])[:3]
        print(f"  {a['id']:36s} ({a['lattice_class']:10s}) -> nearest: {[(k.replace('openai/',''), v) for k, v in nearest]}")

    g4m = [r for r in records if "mini" in r["model"] and r["n_ok"] == len(PROMPTS)]
    print("\n=== PAIRWISE WGap MATRIX (GPT-4o-mini variants: OpenAI 1P vs Azure) ===")
    matrix_mini = {}
    for a in g4m:
        row_scores = {}
        for b in g4m:
            ws = [_dist_metrics(da, db)[0] for da, db in zip(a["dists"], b["dists"])]
            row_scores[b["id"]] = round(st.mean(ws), 4)
        matrix_mini[a["id"]] = row_scores
        nearest = sorted([(k, v) for k, v in row_scores.items() if k != a["id"]], key=lambda kv: kv[1])[:3]
        print(f"  {a['id']:36s} ({a['lattice_class']:10s}) -> nearest: {[(k.replace('openai/',''), v) for k, v in nearest]}")

    # Track 2: Logit-Bias Vernier Staircase on openai/gpt-4o (openai vs azure) & openai/gpt-4o-mini (openai)
    # Token ID for "Paris" in o200k_base: let's discover dynamically or use tiktoken / known IDs?
    # Even simpler: check token "Paris" via tiktoken if installed, else test bias on common digit tokens!
    vernier = {}
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        tok_paris = enc.encode("Paris")[0]
        print(f"\n=== LOGIT-BIAS VERNIER STAIRCASE (o200k_base 'Paris' id={tok_paris}) ===")
        for m, tag in [("openai/gpt-4o", "openai"), ("openai/gpt-4o", "azure"), ("openai/gpt-4o-mini", "openai")]:
            series = []
            for b in (0.0, 0.03, 0.07, 0.15, 0.50):
                body = {
                    "model": m,
                    "messages": [{"role": "user", "content": PROMPTS[0]}],
                    "temperature": 0.0, "max_tokens": 1, "logprobs": True, "top_logprobs": 5,
                    "provider": {"order": [tag], "allow_fallbacks": False},
                }
                if b > 0:
                    body["logit_bias"] = {str(tok_paris): b}
                r = openrouter.call("/chat/completions", body, timeout=30)
                if "error" in r:
                    series.append({"bias": b, "err": r["error"].get("status")})
                    continue
                ch = openrouter.first_choice(r) or {}
                tls = ((ch.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or []
                vals = sorted([float(x["logprob"]) for x in tls], reverse=True)
                gap01 = round(vals[0] - vals[1], 6) if len(vals) >= 2 else None
                series.append({"bias": b, "top1": tls[0]["token"] if tls else None, "gap01": gap01})
            base_g = series[0].get("gap01")
            deltas = [round(x["gap01"] - base_g, 6) if (x.get("gap01") is not None and base_g is not None) else None for x in series]
            vernier[f"{m} @ {tag}"] = {"series": series, "deltas": deltas}
            print(f"  {m:22s} @ {tag:7s} bias=[0, 0.03, 0.07, 0.15, 0.50] -> delta_gap01={deltas}")
    except Exception as e:
        print(f"Vernier skipped ({e})")

    u1 = openrouter.usage_usd()
    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "spend_reported_usd": round(total_cost, 6),
        "spend_key_delta_usd": round((u1 - u0) if (u0 is not None and u1 is not None) else total_cost, 6),
        "records": records,
        "matrix_gpt4o": matrix_4o,
        "matrix_gpt4o_mini": matrix_mini,
        "vernier_staircase": vernier,
    }
    out_path = Path("experiments/results/gpt4o_openai_vs_azure_xray.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path} (spend=${total_cost:.5f}, key_delta=${out['spend_key_delta_usd']:.5f})")


if __name__ == "__main__":
    main()
