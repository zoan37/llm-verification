"""Self-jitter ("Floating-Point Heartbeat"), Razor's-Edge SNR, and Referee-Free 8k KV-Cache Tomography.

Runs three complementary step-0 (`max_tokens=1, top_logprobs=20`) experiments across all live
`FULL_K_20` OpenRouter endpoints (Qwen3.8-27B, DeepSeek-V4.1-Flash, Gemma-4-26B-A4B-it) with ZERO
local reference weights:

  Track 1 — Self-Jitter ("Floating-Point Heartbeat"):
    4 repeats (1 baseline + 3 concurrent calls) of the exact same prompt at T=0.0 to measure each
    endpoint's intrinsic within-host batch-nondeterminism floor `sigma_self` (L1, wgap, JSD, top-1
    flips) vs. inter-endpoint quantization distance.

  Track 2 — Saturated (Low-Entropy) vs. Razor's-Edge (High-Entropy) SNR:
    3 saturated prompts vs. 3 maximum-entropy tie prompts to empirically test which prompt class
    maximizes quantization-tier separation (`int4`/`fp4` vs `fp8` vs `bf16`) per dollar of audit cost.

  Track 3 — Referee-Free ~7k Long-Context KV-Cache Tomography:
    A ~7,000-token uniform-telemetry haystack (past Gemma-4's W=1024 sliding window) querying a
    mid-context (50% depth) entry at `max_tokens=1, top_logprobs=20`. Compares each endpoint's
    peer-consensus distance at 7k vs. short context to catch KV-cache quantization, attention drift,
    or silent truncation with zero local weights.

Usage:
    python experiments/logprob_snr_and_kv_tomography.py --budget-usd 0.15
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import random
import statistics as st
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "google/gemma-4-26b-a4b-it",
]

JITTER_PROMPT = (
    "Pick a single random integer from 1 to 9. Reply with one digit only, no punctuation."
)

SATURATED_PROMPTS = [
    "Complete with one word only: The capital of France is",
    "What is 2 + 2? Reply with one digit only.",
    "Complete the sequence with one word only: Monday, Tuesday, Wednesday,",
]

RAZORS_EDGE_PROMPTS = [
    "Flip a fair coin in your head. Reply with exactly one word: Heads or Tails.",
    "Choose one random lowercase English letter from a to z. Reply with one letter only.",
    "Pick one playing card suit at random. Reply with one word: Hearts, Diamonds, Clubs, or Spades.",
]


def build_7k_kv_prompt(n_lines: int = 230, seed: int = 20261129) -> tuple[str, str, int]:
    """Build a deterministic ~7k-token uniform telemetry log with a mid-context (50%) lookup."""
    rng = random.Random(seed)
    subs = ["scheduler", "kv_pager", "router", "nccl_ring", "tokenizer", "fp8_gemm", "rdma_tx", "healthd"]
    regs = ["us-east", "us-west", "eu-central", "ap-north"]
    target_idx = n_lines // 2
    target_code = None
    lines = ["# Uniform server telemetry ledger. Read carefully; a single lookup question follows at the end."]
    for i in range(1, n_lines + 1):
        code = rng.randint(100, 999)
        h = f"{rng.randrange(16**8):08x}"
        q = rng.randint(1, 256)
        mem = rng.randint(2000, 78000)
        lat = rng.randint(105, 895)
        if i == target_idx:
            target_code = str(code)
        lines.append(
            f"seq={i:05d} reg={rng.choice(regs)} sub={rng.choice(subs)} trace={h} "
            f"lat_us={lat} queue={q} hbm_mb={mem} code={code} status=ok"
        )
    assert target_code is not None
    q = (
        f"\nQuestion: In the ledger above, what is the exact 3-digit `code` value on line `seq={target_idx:05d}`? "
        "Reply with ONLY the digits, nothing else."
    )
    return "\n".join(lines) + q, target_code, target_idx


def _call_step0(model: str, tag: str, prompt: str, timeout: int = 60) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
        "reasoning": {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    for attempt in range(2):
        r = openrouter.call("/chat/completions", body, timeout=timeout)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    u = r.get("usage") or {}
    lp_c = (ch.get("logprobs") or {}).get("content") if isinstance(ch.get("logprobs"), dict) else None
    if not isinstance(lp_c, list) or not lp_c:
        return {"ok": False, "status": "NO_LP", "cost": float(u.get("cost") or 0.0)}
    step = lp_c[0]
    tls = step.get("top_logprobs") or []
    dist: dict[str, float] = {}
    for item in tls:
        tok = str(item.get("token"))
        val = item.get("logprob")
        if val is not None and math.isfinite(float(val)) and tok not in dist:
            dist[tok] = round(float(val), 6)
    # Shannon entropy of the observed top-K distribution (nats)
    probs = [math.exp(min(v, 0.0)) for v in dist.values()]
    ps = sum(probs)
    if ps > 1.0:
        probs = [p / ps for p in probs]
    rem = max(0.0, 1.0 - sum(probs))
    ent = -sum(p * math.log(p) for p in probs if p > 1e-12)
    if rem > 1e-12:
        ent -= rem * math.log(rem)
    return {
        "ok": len(dist) >= 5,
        "chosen": str(step.get("token") or ""),
        "k": len(dist),
        "pt": u.get("prompt_tokens"),
        "entropy": round(ent, 4),
        "dist": dist,
        "cost": float(u.get("cost") or 0.0),
    }


def dist_metrics(da: dict[str, float], db: dict[str, float], floor: float = -8.0) -> dict[str, float]:
    """Compute top-5 L1 (clamped at `floor`), symmetric prob-weighted `wgap`, and JSD (nats)."""
    pa = {k: math.exp(min(da[k], 0.0)) for k in da}
    pb = {k: math.exp(min(db[k], 0.0)) for k in db}
    sa, sb = sum(pa.values()), sum(pb.values())
    if sa > 1.0:
        pa = {k: v / sa for k, v in pa.items()}
        sa = 1.0
    if sb > 1.0:
        pb = {k: v / sb for k, v in pb.items()}
        sb = 1.0

    # Symmetric probability-weighted logprob gap (`wgap`)
    keys = set(da) | set(db)
    wgap_ab = sum(pa.get(k, 0.0) * abs(max(da.get(k, floor), floor) - max(db.get(k, floor), floor)) for k in keys)
    wgap_ba = sum(pb.get(k, 0.0) * abs(max(da.get(k, floor), floor) - max(db.get(k, floor), floor)) for k in keys)
    wgap = 0.5 * (wgap_ab + wgap_ba)

    # JSD with residual tail bucket
    pa_j = dict(pa)
    pb_j = dict(pb)
    pa_j["__OTHER__"] = max(0.0, 1.0 - sa)
    pb_j["__OTHER__"] = max(0.0, 1.0 - sb)
    jsd = 0.0
    for k in set(pa_j) | set(pb_j):
        p = pa_j.get(k, 0.0)
        q = pb_j.get(k, 0.0)
        m = 0.5 * (p + q)
        if p > 1e-12 and m > 1e-12:
            jsd += 0.5 * p * math.log(p / m)
        if q > 1e-12 and m > 1e-12:
            jsd += 0.5 * q * math.log(q / m)

    # Top-5 symmetric L1 (clamped at -8.0 matching Tesseract TOPK_LOGPROB_FLOOR)
    top5_a = [k for k, _ in sorted(da.items(), key=lambda kv: -kv[1])[:5]]
    top5_b = [k for k, _ in sorted(db.items(), key=lambda kv: -kv[1])[:5]]
    top_u = set(top5_a) | set(top5_b)
    l1 = sum(abs(max(da.get(k, floor), floor) - max(db.get(k, floor), floor)) for k in top_u) / max(1, len(top_u))
    return {"l1": l1, "wgap": wgap, "jsd": jsd}


def audit_endpoint(
    model: str,
    ep: dict,
    kv_prompt: str,
    spend_lock: threading.Lock,
    spend: list[float],
    budget: float,
) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}
    cost = 0.0

    # Track 1: 1 sequential + 3 concurrent calls on JITTER_PROMPT
    j_base = _call_step0(model, tag, JITTER_PROMPT)
    cost += j_base.get("cost", 0.0)
    with cf.ThreadPoolExecutor(max_workers=3) as jpool:
        j_conc = [f.result() for f in [jpool.submit(_call_step0, model, tag, JITTER_PROMPT) for _ in range(3)]]
    for r in j_conc:
        cost += r.get("cost", 0.0)
    jitter_calls = [j_base] + j_conc

    # Compute self-jitter statistics across all OK repeat pairs
    ok_j = [c for c in jitter_calls if c.get("ok")]
    self_l1s, self_wgaps, self_jsds = [], [], []
    exact_pairs = 0
    total_pairs = 0
    for i in range(len(ok_j)):
        for j in range(i + 1, len(ok_j)):
            total_pairs += 1
            if ok_j[i]["dist"] == ok_j[j]["dist"]:
                exact_pairs += 1
            dm = dist_metrics(ok_j[i]["dist"], ok_j[j]["dist"])
            self_l1s.append(dm["l1"])
            self_wgaps.append(dm["wgap"])
            self_jsds.append(dm["jsd"])
    chosen_set = {c["chosen"] for c in ok_j}

    # Track 2: 3 saturated + 3 razor's-edge prompts
    sat_steps = []
    for p in SATURATED_PROMPTS:
        r = _call_step0(model, tag, p)
        cost += r.get("cost", 0.0)
        sat_steps.append(r)

    razor_steps = []
    for p in RAZORS_EDGE_PROMPTS:
        r = _call_step0(model, tag, p)
        cost += r.get("cost", 0.0)
        razor_steps.append(r)

    # Track 3: ~7k uniform-telemetry KV prompt
    kv_step = _call_step0(model, tag, kv_prompt, timeout=90)
    cost += kv_step.get("cost", 0.0)

    with spend_lock:
        spend[0] += cost

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization") or "unknown",
        "cost": round(cost, 6),
        "jitter": {
            "n_ok": len(ok_j),
            "exact_pairs": exact_pairs,
            "total_pairs": total_pairs,
            "top1_unique": len(chosen_set),
            "chosen_tokens": [c["chosen"] for c in ok_j],
            "mean_self_l1": round(st.mean(self_l1s), 6) if self_l1s else None,
            "max_self_l1": round(max(self_l1s), 6) if self_l1s else None,
            "mean_self_wgap": round(st.mean(self_wgaps), 6) if self_wgaps else None,
            "mean_self_jsd": round(st.mean(self_jsds), 6) if self_jsds else None,
            "mean_entropy": round(st.mean(c["entropy"] for c in ok_j), 4) if ok_j else None,
            "rep0_dist": ok_j[0]["dist"] if ok_j else {},
        },
        "saturated": sat_steps,
        "razors_edge": razor_steps,
        "kv_7k": kv_step,
    }


def _peer_consensus_table(rows: list[dict], extractor) -> list[dict]:
    """Compute leave-one-out median pairwise distance (L1, wgap, JSD) to peers for a track."""
    # extractor(row) -> list[dict] of OK step dicts (same length across rows)
    valid = []
    for r in rows:
        steps = extractor(r)
        if steps and all(s.get("ok") for s in steps):
            valid.append((r, steps))
    if len(valid) < 3:
        return []

    out = []
    for i, (ri, si) in enumerate(valid):
        l1s, wgaps, jsds = [], [], []
        for j, (rj, sj) in enumerate(valid):
            if i == j:
                continue
            p_l1, p_w, p_j = [], [], []
            for a, b in zip(si, sj):
                dm = dist_metrics(a["dist"], b["dist"])
                p_l1.append(dm["l1"])
                p_w.append(dm["wgap"])
                p_j.append(dm["jsd"])
            l1s.append(st.mean(p_l1))
            wgaps.append(st.mean(p_w))
            jsds.append(st.mean(p_j))
        out.append({
            "tag": ri["tag"],
            "quant": ri["quant"],
            "median_l1": round(st.median(l1s), 5),
            "median_wgap": round(st.median(wgaps), 5),
            "median_jsd": round(st.median(jsds), 6),
            "nearest_l1": round(min(l1s), 5),
            "mean_entropy": round(st.mean(s["entropy"] for s in si), 4),
            "pt": si[0].get("pt"),
            "chosen": si[0].get("chosen"),
        })
    med_l1 = st.median(x["median_l1"] for x in out) or 1e-6
    med_w = st.median(x["median_wgap"] for x in out) or 1e-6
    for x in out:
        x["l1_ratio_x"] = round(x["median_l1"] / med_l1, 2)
        x["wgap_ratio_x"] = round(x["median_wgap"] / med_w, 2)
    out.sort(key=lambda x: -x["median_wgap"])
    return out


def analyze(results: list[dict], target_code: str) -> dict:
    by_model: dict[str, list[dict]] = {}
    for r in results:
        if not r.get("skipped"):
            by_model.setdefault(r["model"], []).append(r)

    summary = {}
    for m, rows in sorted(by_model.items()):
        sat_tbl = _peer_consensus_table(rows, lambda r: r["saturated"])
        raz_tbl = _peer_consensus_table(rows, lambda r: r["razors_edge"])
        kv_tbl = _peer_consensus_table(rows, lambda r: [r["kv_7k"]])

        # Map short (saturated + razor) vs 7k KV shift per endpoint
        short_map = {}
        for x in raz_tbl:
            short_map[x["tag"]] = x
        sat_map = {x["tag"]: x for x in sat_tbl}

        kv_shifts = []
        for x in kv_tbl:
            sh = short_map.get(x["tag"])
            sa = sat_map.get(x["tag"])
            short_w = sh["median_wgap"] if sh else None
            amp = round(x["median_wgap"] / max(short_w, 0.02), 2) if short_w is not None else None
            kv_shifts.append({
                "tag": x["tag"],
                "quant": x["quant"],
                "pt_7k": x["pt"],
                "chosen_digit": x["chosen"],
                "matches_first_digit": str(x["chosen"]).strip().startswith(target_code[0]),
                "kv_wgap": x["median_wgap"],
                "kv_l1": x["median_l1"],
                "kv_wgap_ratio_x": x["wgap_ratio_x"],
                "razor_wgap": short_w,
                "sat_wgap": sa["median_wgap"] if sa else None,
                "kv_vs_razor_amp": amp,
            })
        kv_shifts.sort(key=lambda x: -x["kv_wgap"])

        jitter_rows = []
        for r in rows:
            j = r["jitter"]
            if j["n_ok"] >= 3:
                jitter_rows.append({
                    "tag": r["tag"],
                    "quant": r["quant"],
                    "exact_pairs": f"{j['exact_pairs']}/{j['total_pairs']}",
                    "mean_self_l1": j["mean_self_l1"],
                    "max_self_l1": j["max_self_l1"],
                    "mean_self_wgap": j["mean_self_wgap"],
                    "top1_unique": j["top1_unique"],
                })
        jitter_rows.sort(key=lambda x: -(x["mean_self_l1"] or 0.0))

        summary[m] = {
            "n_endpoints": len(rows),
            "jitter_summary": {
                "n_deterministic_all_pairs": sum(1 for x in jitter_rows if x["mean_self_l1"] == 0.0),
                "n_top1_flipped": sum(1 for x in jitter_rows if x["top1_unique"] > 1),
                "median_self_l1": round(st.median(x["mean_self_l1"] for x in jitter_rows), 6) if jitter_rows else None,
                "max_self_l1": max((x["mean_self_l1"] for x in jitter_rows), default=None),
                "ranking": jitter_rows,
            },
            "saturated_consensus": sat_tbl,
            "razors_edge_consensus": raz_tbl,
            "kv_7k_consensus": kv_shifts,
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--kv-lines", type=int, default=230, help="~7k tokens of uniform telemetry")
    ap.add_argument("--out", default="experiments/results/logprob_snr_and_kv_tomography.json")
    args = ap.parse_args()

    kv_prompt, target_code, target_idx = build_7k_kv_prompt(n_lines=args.kv_lines)
    print(f"KV prompt: {len(kv_prompt)} chars (~{len(kv_prompt)//4} est tok), target seq={target_idx:05d} code={target_code}")

    cap_path = Path("experiments/results/top_logprobs_cap_audit.json")
    eligible: dict[tuple[str, str], bool] = {}
    if cap_path.exists():
        for r in json.loads(cap_path.read_text()).get("results", []):
            if str(r.get("status", "")).startswith("FULL_K_20"):
                eligible[(r["model"], r["tag"])] = True

    tasks: list[tuple[str, dict]] = []
    for m in MODELS:
        for ep in openrouter.endpoints(m):
            tag = openrouter.endpoint_tag(ep)
            if not eligible or eligible.get((m, tag)):
                tasks.append((m, ep))

    print(f"Probing {len(tasks)} FULL_K_20 endpoints across {len(MODELS)} models (budget=${args.budget_usd:.2f})...")
    u0 = openrouter.usage_usd()
    spend_lock = threading.Lock()
    spend = [0.0]

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, kv_prompt, spend_lock, spend, args.budget_usd) for m, ep in tasks]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if not r.get("skipped"):
                j = r["jitter"]
                kv = r["kv_7k"]
                print(
                    f"  {r['model']:30s} {r['tag']:26s} self_L1={str(j['mean_self_l1']):8s} "
                    f"exact={j['exact_pairs']}/{j['total_pairs']} kv_pt={kv.get('pt')} "
                    f"kv_tok={kv.get('chosen')!r:6s} cost=${r['cost']:.5f}",
                    flush=True,
                )

    results.sort(key=lambda r: (r["model"], r["tag"]))
    u1 = openrouter.usage_usd()
    analysis = analyze(results, target_code)

    out_obj = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": MODELS,
        "kv_target": {"seq": target_idx, "code": target_code, "chars": len(kv_prompt)},
        "total_endpoints": len(results),
        "spend_reported_usd": round(spend[0], 6),
        "spend_key_delta_usd": round((u1 - u0) if (u0 is not None and u1 is not None) else spend[0], 6),
        "analysis": analysis,
        "results": results,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\nWrote {args.out} (spend=${spend[0]:.4f}, key_delta=${out_obj['spend_key_delta_usd']:.4f})")

    for m, info in analysis.items():
        js = info["jitter_summary"]
        print(f"\n=== {m} (n={info['n_endpoints']}) ===")
        print(
            f"  Self-jitter: {js['n_deterministic_all_pairs']}/{len(js['ranking'])} 100% bit-exact across 4 repeats, "
            f"{js['n_top1_flipped']} flipped top-1, median self_L1={js['median_self_l1']}, max={js['max_self_l1']}"
        )
        print("  Top 4 Razor's-Edge wgap outliers:")
        for x in info["razors_edge_consensus"][:4]:
            print(f"    {x['tag']:26s} ({x['quant']:7s}) wgap={x['median_wgap']:.4f} ({x['wgap_ratio_x']:4.2f}x) L1={x['median_l1']:.4f} H={x['mean_entropy']:.2f}")
        print("  Top 5 7k KV-Tomography wgap outliers:")
        for x in info["kv_7k_consensus"][:5]:
            print(
                f"    {x['tag']:26s} ({x['quant']:7s}) pt={str(x['pt_7k']):5s} tok={str(x['chosen_digit'])!r:5s} "
                f"kv_wgap={x['kv_wgap']:.4f} ({x['kv_wgap_ratio_x']:4.2f}x) razor_wgap={str(x['razor_wgap']):6s} amp={x['kv_vs_razor_amp']}x"
            )


if __name__ == "__main__":
    main()
