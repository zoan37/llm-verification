"""10-Call Round-Robin vs. Disabled Prefix-Cache Diagnostic.

For endpoints flagged `ADVERTISED_NO_HIT` in `prompt_caching_audit.json`, sends 10 rapid
consecutive requests (1.0s apart) with the exact same ~4k-token prefix and 10 different
questions:
  - If cache hits start appearing on calls 4..10 -> `ROUND_ROBIN_NO_PREFIX_AFFINITY`
    (prefix caching exists on individual replicas, but the load balancer spreads traffic blindly).
  - If cached_tokens remains 0 across all 9 warm calls -> `PREFIX_CACHE_DISABLED_OR_BROKEN`.

Usage:
    python experiments/cache_roundrobin_probe.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.prompt_caching_audit import _build_prefix, _call_one  # noqa: E402

TARGETS = [
    ("deepseek/deepseek-v4.1-flash", "together/us", 98.0),
    ("deepseek/deepseek-v4.1-flash", "parasail/fast", 98.0),
    ("deepseek/deepseek-v4.1-flash", "reka", 93.3),
    ("qwen/qwen3.8-27b", "cloudflare", 88.9),
    ("qwen/qwen3.8-27b", "siliconflow/fp8", 80.0),
    ("qwen/qwen3.8-27b", "primeintellect/fp8", 79.2),
    ("google/gemma-4-26b-a4b-it", "darkbloom/int4", 75.0),
    ("google/gemma-4-26b-a4b-it", "coreweave/bf16", 50.0),
]

QUESTIONS = [
    f"Based on the records above, what is the batch code for Record {idx:03d}? Reply with only the batch code."
    for idx in (5, 12, 19, 26, 33, 40, 47, 54, 61, 68)
]


def probe_one(item: tuple[str, str, float], salt: str) -> dict:
    model, tag, adv = item
    prefix = _build_prefix(f"rr-{salt}:{model}:{tag}")
    calls = []
    spend = 0.0
    for i, q in enumerate(QUESTIONS):
        res = _call_one(model, tag, prefix, q)
        calls.append(res)
        if isinstance(res.get("cost"), (int, float)):
            spend += float(res["cost"])
        if i < len(QUESTIONS) - 1:
            time.sleep(1.0)
    warm = [c for c in calls[1:] if "error" not in c and isinstance(c.get("prompt_tokens"), int)]
    hits = [c for c in warm if (c.get("cached_tokens") or 0) >= 0.5 * (c.get("prompt_tokens") or 1)]
    first_hit_call = next(
        (idx + 1 for idx, c in enumerate(calls) if idx > 0 and "error" not in c and (c.get("cached_tokens") or 0) >= 0.5 * (c.get("prompt_tokens") or 1)),
        None,
    )
    if not warm:
        diagnosis = "ERRORS"
    elif len(hits) == 0:
        diagnosis = "PREFIX_CACHE_DISABLED_OR_BROKEN"
    elif len(hits) < len(warm):
        diagnosis = "ROUND_ROBIN_NO_PREFIX_AFFINITY"
    else:
        diagnosis = "WORKS_ON_RETRY"
    return {
        "model": model,
        "tag": tag,
        "advertised_discount_pct": adv,
        "warm_calls": len(warm),
        "warm_hits": len(hits),
        "hit_rate": round(len(hits) / max(1, len(warm)), 3),
        "first_hit_call_num": first_hit_call,
        "cached_sequence": [c.get("cached_tokens") for c in calls],
        "prompt_cost_sequence": [c.get("prompt_cost") for c in calls],
        "diagnosis": diagnosis,
        "spend_usd": round(spend, 5),
    }


def main():
    salt = str(int(time.time()))
    with ThreadPoolExecutor(max_workers=len(TARGETS)) as pool:
        rows = list(pool.map(lambda it: probe_one(it, salt), TARGETS))
    total_spend = round(sum(r["spend_usd"] for r in rows), 5)
    for r in rows:
        print(
            f"  {r['model']:30s} {r['tag']:20s} adv={r['advertised_discount_pct']:4.1f}% "
            f"hits={r['warm_hits']}/{r['warm_calls']} first_hit={str(r['first_hit_call_num']):>4s} "
            f"[{r['diagnosis']}] cached={r['cached_sequence']}",
            flush=True,
        )
    out = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_spend_usd": total_spend,
        "results": rows,
    }
    p = Path("experiments/results/cache_roundrobin_probe.json")
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {p} (total spend: ${total_spend:.4f})")


if __name__ == "__main__":
    main()
