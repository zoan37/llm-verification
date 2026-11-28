"""OpenRouter Prompt-Caching Honesty & Real-Dollar Discount Audit.

Providers on OpenRouter advertise large `input_cache_read` discounts (typically 50-90% off).
This script sends 3 back-to-back requests (1.5s apart) to every endpoint of target models with:
  - an IDENTICAL ~2,200-token document prefix (with a unique per-endpoint run ID in the first line
    so Call 1 is guaranteed cold and cannot accidentally hit another user's or earlier run's cache),
  - followed by 3 DIFFERENT short final questions (testing true KV prefix caching, not exact-reply caching).

For each endpoint, measures:
  - Advertised `input_cache_read` price & advertised discount %
  - Call 1 (cold) vs. Call 2 & Call 3 (warm): `prompt_tokens`, `cached_tokens`, `cache_write_tokens`
  - Real-dollar prompt cost (`cost_details.upstream_inference_prompt_cost`) on cold vs. warm calls
  - Realized dollar discount % vs. advertised discount %
  - Flags:
      * `ADVERTISED_NO_HIT`: advertises an `input_cache_read` discount (>5%) yet delivered 0 cached_tokens on both warm calls
      * `CACHED_NOT_DISCOUNTED`: reported `cached_tokens >= 50%` of prompt yet billed >= 95% of cold dollar cost
      * `VERIFIED_CACHE_SAVINGS`: real warm prompt dollar cost dropped by >= 25% vs. cold call

Usage:
    python experiments/prompt_caching_audit.py --budget-usd 1.5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402


def _build_prefix(seed_key: str) -> str:
    # ~2,150-2,300 tokens of varied operational ledger text with a unique run/endpoint header
    # so Call 1 is always cold while Calls 2 & 3 share 99% of the exact prefix.
    h = hashlib.sha256(seed_key.encode()).hexdigest()[:12]
    lines = [
        f"Audit Document ID: CACHE-{h}. Keep every record below in mind when answering the question at the end.",
        "",
    ]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1", "ap-southeast-1", "sa-east-1"]
    services = ["billing-ledger", "order-router", "inventory-sync", "fraud-scorer", "webhook-relay", "search-index"]
    for i in range(1, 76):
        reg = regions[i % len(regions)]
        svc = services[(i * 3) % len(services)]
        code = hashlib.md5(f"{h}:{i}".encode()).hexdigest()[:8].upper()
        lines.append(
            f"Record {i:03d} | region={reg} | service={svc} | batch={code} | "
            f"throughput={120 + (i * 17) % 400} req/s | p99_ms={18 + (i * 13) % 95} | "
            f"status={'NOMINAL' if i % 9 else 'DEGRADED'} | notes=Routine telemetry checkpoint verified by automated monitor."
        )
    return "\n".join(lines)


QUESTIONS = [
    "Based on the records above, what is the batch code for Record 012? Reply with only the batch code.",
    "Based on the records above, what is the batch code for Record 045? Reply with only the batch code.",
    "Based on the records above, what is the batch code for Record 068? Reply with only the batch code.",
]


def _call_one(model: str, tag: str, prefix: str, question: str) -> dict:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": prefix},
            {"role": "user", "content": question},
        ],
        "max_tokens": 24,
        "temperature": 0,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
    else:
        body["reasoning"] = {"enabled": False}
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=65)
    dt_s = round(time.perf_counter() - t0, 3)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(5)
        t0 = time.perf_counter()
        r = openrouter.call("/chat/completions", body, timeout=65)
        dt_s = round(time.perf_counter() - t0, 3)
    if "error" in r:
        return {"error": r["error"], "latency_s": dt_s}
    u = r.get("usage") or {}
    cd = u.get("cost_details") or {}
    ptd = u.get("prompt_tokens_details") or {}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "cached_tokens": ptd.get("cached_tokens"),
        "cache_write_tokens": ptd.get("cache_write_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "cost": u.get("cost"),
        "prompt_cost": cd.get("upstream_inference_prompt_cost"),
        "latency_s": dt_s,
        "content": (msg.get("content") or "")[:40],
    }


def probe_endpoint(model: str, ep: dict, run_salt: str, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    pricing = ep.get("pricing") or {}
    p_price = float(pricing.get("prompt") or 0)
    cr_raw = pricing.get("input_cache_read")
    cw_raw = pricing.get("input_cache_write")
    cr_price = float(cr_raw) if cr_raw is not None else None
    cw_price = float(cw_raw) if cw_raw is not None else None
    adv_disc = round((1.0 - cr_price / p_price) * 100.0, 1) if (cr_price is not None and p_price > 0) else None

    out = {
        "tag": tag,
        "provider_name": ep.get("provider_name"),
        "quantization": ep.get("quantization"),
        "prompt_price_per_m": round(p_price * 1e6, 6),
        "cache_read_price_per_m": round(cr_price * 1e6, 6) if cr_price is not None else None,
        "cache_write_price_per_m": round(cw_price * 1e6, 6) if cw_price is not None else None,
        "advertised_cache_discount_pct": adv_disc,
        "calls": [],
    }
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out

    prefix = _build_prefix(f"{run_salt}:{model}:{tag}")
    for i, q in enumerate(QUESTIONS):
        res = _call_one(model, tag, prefix, q)
        out["calls"].append(res)
        c = res.get("cost")
        if isinstance(c, (int, float)):
            with spend_lock:
                spend[0] += float(c)
        if "error" in res and i == 0:
            break
        if i < len(QUESTIONS) - 1:
            time.sleep(1.5)

    # Summarize cache behavior across cold (call 0) vs best warm (calls 1, 2).
    ok_calls = [c for c in out["calls"] if "error" not in c and isinstance(c.get("prompt_tokens"), int)]
    if len(ok_calls) >= 2:
        cold = ok_calls[0]
        warms = ok_calls[1:]
        best_warm = max(warms, key=lambda c: int(c.get("cached_tokens") or 0))
        pt = best_warm["prompt_tokens"] or 1
        ct = int(best_warm.get("cached_tokens") or 0)
        hit_pct = round(100.0 * ct / pt, 1)
        cold_pc = cold.get("prompt_cost")
        warm_pc = best_warm.get("prompt_cost")
        real_disc = (
            round((1.0 - warm_pc / cold_pc) * 100.0, 1)
            if isinstance(cold_pc, (int, float)) and isinstance(warm_pc, (int, float)) and cold_pc > 0
            else None
        )
        verdict = "NO_CACHE_ADVERTISED"
        if adv_disc is not None and adv_disc >= 5.0:
            if ct == 0:
                verdict = "ADVERTISED_NO_HIT"
            elif real_disc is not None and real_disc < 5.0 and hit_pct >= 50.0:
                verdict = "CACHED_NOT_DISCOUNTED"
            elif real_disc is not None and real_disc >= 25.0:
                verdict = "VERIFIED_SAVINGS"
            else:
                verdict = "PARTIAL_HIT"
        elif ct > 0:
            verdict = "UNADVERTISED_HIT" if (real_disc is None or real_disc < 5.0) else "UNADVERTISED_SAVINGS"
        out["summary"] = {
            "cold_prompt_tokens": cold["prompt_tokens"],
            "cold_cached_tokens": cold.get("cached_tokens"),
            "warm_cached_tokens": ct,
            "warm_hit_pct": hit_pct,
            "cold_prompt_cost": cold_pc,
            "warm_prompt_cost": warm_pc,
            "realized_discount_pct": real_disc,
            "cold_latency_s": cold["latency_s"],
            "warm_latency_s": best_warm["latency_s"],
            "verdict": verdict,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "google/gemma-4-26b-a4b-it",
            "google/gemma-4-31b-it",
            "qwen/qwen3.8-27b",
            "qwen/qwen3.6-35b-a3b",
            "deepseek/deepseek-v4.1-flash",
            "minimax/minimax-m3",
            "openai/gpt-oss-20b",
        ],
    )
    ap.add_argument("--budget-usd", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/prompt_caching_audit.json")
    a = ap.parse_args()

    run_salt = str(int(time.time()))
    spend = [0.0]
    spend_lock = threading.Lock()
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": {},
        "verdict_counts": {},
    }
    counts: dict[str, int] = {}

    for model in a.models:
        try:
            eps = openrouter.endpoints(model)
        except Exception as e:
            print(f"SKIP {model}: {e}", flush=True)
            continue
        print(f"\n=== {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: probe_endpoint(model, ep, run_salt, spend_lock, spend, a.budget_usd), eps))
        report["models"][model] = rows
        for r in rows:
            s = r.get("summary")
            if not s:
                continue
            v = s["verdict"]
            counts[v] = counts.get(v, 0) + 1
            print(
                f"  {r['tag']:28s} adv={str(r['advertised_cache_discount_pct']):>5s}% "
                f"hit={s['warm_hit_pct']:5.1f}% ({s['warm_cached_tokens']:4}/{s['cold_prompt_tokens']:4}) "
                f"real_disc={str(s['realized_discount_pct']):>5s}% "
                f"lat={s['cold_latency_s']:.2f}s->{s['warm_latency_s']:.2f}s  [{v}]",
                flush=True,
            )

    report["verdict_counts"] = counts
    report["total_spend_usd"] = round(spend[0], 5)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path} (total spend: ${report['total_spend_usd']:.4f}, verdicts={counts})", flush=True)


if __name__ == "__main__":
    main()
