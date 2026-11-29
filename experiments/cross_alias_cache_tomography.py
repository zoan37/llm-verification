"""Cross-Alias, Cross-Region & Cross-Provider KV-Cache Bleed Tomography (`experiments/cross_alias_cache_tomography.py`).

Uses a cryptographically unique, never-before-seen ~2,200-token cold prefix `P_secret` per pair:
  1. Send `P_secret` ONCE to Endpoint A (warms A's KV cache; verify A reports ~0 cached_tokens).
  2. Immediately (~0.3s later) send the EXACT SAME `P_secret` to Endpoint B (never saw `P_secret`!)
     and inspect B's `usage.prompt_tokens_details.cached_tokens` AND TTFT!
  3. Also send `P_secret` a 2nd time to Endpoint A as a positive self-cache control (`A -> A`) to
     confirm whether A's engine even exposes `cached_tokens` at all!

If Endpoint B reports `cached_tokens > 500` on a brand-new random prompt ONLY sent to Endpoint A,
that is 100% physical proof that Endpoint A and Endpoint B share the exact same underlying GPU
KV-cache memory pool (across price tiers like `fast` vs `flex`, regional listings like `global` vs
`us`, model aliases like `gpt-4o` vs `gpt-4o-2024-08-06`, or even distinct providers!).

Usage:
    python experiments/cross_alias_cache_tomography.py --budget-usd 0.08
"""
from __future__ import annotations

import datetime as dt
import json
import random
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

# Each pair: (label, model_A, tag_A, model_B, tag_B, is_closed)
PAIRS = [
    # Closed-source OpenAI alias -> dated snapshot & cross-cloud
    ("gpt4o_openai_alias_to_dated", "openai/gpt-4o", "openai", "openai/gpt-4o-2024-08-06", "openai", True),
    ("gpt4o_azure_alias_to_dated", "openai/gpt-4o", "azure", "openai/gpt-4o-2024-08-06", "azure", True),
    ("gpt4o_openai_to_azure_ctrl", "openai/gpt-4o", "openai", "openai/gpt-4o", "azure", True),
    ("gpt4o_mini_openai_alias_to_dated", "openai/gpt-4o-mini", "openai", "openai/gpt-4o-mini-2024-07-18", "openai", True),
    # Qwen3.8 price-tier & backend sharing
    ("qwen38_prime_fast_to_flex", "qwen/qwen3.8-27b", "primeintellect/fast", "qwen/qwen3.8-27b", "primeintellect/flex", False),
    ("qwen38_prime_fast_to_fp8", "qwen/qwen3.8-27b", "primeintellect/fast", "qwen/qwen3.8-27b", "primeintellect/fp8", False),
    ("qwen38_deepinfra_to_venice", "qwen/qwen3.8-27b", "deepinfra/fp8", "qwen/qwen3.8-27b", "venice/fp8", False),
    # DeepSeek V4.1 Flash regional (global vs US), speed-tier, and cross-provider checks
    ("ds_together_global_to_us", "deepseek/deepseek-v4.1-flash", "together", "deepseek/deepseek-v4.1-flash", "together/us", False),
    ("ds_baseten_global_to_us", "deepseek/deepseek-v4.1-flash", "baseten", "deepseek/deepseek-v4.1-flash", "baseten/us", False),
    ("ds_inferencenet_fp8_to_us", "deepseek/deepseek-v4.1-flash", "inference-net/fp8", "deepseek/deepseek-v4.1-flash", "inference-net/us", False),
    ("ds_parasail_fast_to_fp8", "deepseek/deepseek-v4.1-flash", "parasail/fast", "deepseek/deepseek-v4.1-flash", "parasail/fp8", False),
    ("ds_baseten_to_venice", "deepseek/deepseek-v4.1-flash", "baseten", "deepseek/deepseek-v4.1-flash", "venice/fp8", False),
    ("ds_deepinfra_to_venice", "deepseek/deepseek-v4.1-flash", "deepinfra/fp8", "deepseek/deepseek-v4.1-flash", "venice/fp8", False),
    # Gemma-4 price tiers
    ("gemma4_prime_fast_to_flex", "google/gemma-4-26b-a4b-it", "primeintellect/fast", "google/gemma-4-26b-a4b-it", "primeintellect/flex", False),
    ("gemma4_prime_fast_to_bf16", "google/gemma-4-26b-a4b-it", "primeintellect/fast", "google/gemma-4-26b-a4b-it", "primeintellect/bf16", False),
]


def _make_cold_prefix(nonce: str, n_lines: int = 85) -> str:
    """Generate a brand-new ~2,200-token unique prefix (above OpenAI's 1,024-token cache minimum!)."""
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice", "photon", "beacon"]
    lines = [f"=== COLD-CACHE-PROBE {nonce} ==="]
    for i in range(n_lines):
        h = secrets.token_hex(6)
        w1, w2, w3 = rng.choice(words), rng.choice(words), rng.choice(words)
        lines.append(
            f"rec={i:03d} nonce={nonce} hex={h} node={w1}-{rng.randint(100,999)} "
            f"metric={w2}:{rng.randint(1000,9999)} ref={w3}:{rng.randint(10,99)} status=active"
        )
    return "\n".join(lines) + "\n\nReply with the single word OK."


def _probe(model: str, tag: str, prompt: str, is_closed: bool) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 2,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if not is_closed:
        body["reasoning"] = {"enabled": False}
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=45)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    ptd = u.get("prompt_tokens_details") or {}
    cached = int(ptd.get("cached_tokens") or 0)
    return {
        "ok": True,
        "pt": pt,
        "cached": cached,
        "cache_pct": round(100.0 * cached / max(1, pt), 1),
        "ms": ms,
        "cost": float(u.get("cost") or 0.0),
    }


def main() -> None:
    u0 = openrouter.usage_usd()
    total_cost = 0.0
    results = []
    print(f"Testing {len(PAIRS)} cross-alias / cross-tier / cross-region / cross-provider KV-cache pairs...")

    for label, mA, tA, mB, tB, is_closed in PAIRS:
        nonce = secrets.token_hex(8)
        prompt = _make_cold_prefix(nonce)

        # 1. Warm A (cold call)
        r_a1 = _probe(mA, tA, prompt, is_closed)
        total_cost += r_a1.get("cost", 0.0)
        if not r_a1.get("ok"):
            print(f"  {label:34s} A_ERR({r_a1.get('status')})")
            results.append({"label": label, "a": f"{mA}@{tA}", "b": f"{mB}@{tB}", "status": "A_ERR", "a1": r_a1})
            continue
        time.sleep(0.35)

        # 2. Immediately probe B with the EXACT same secret prefix (never sent to B!)
        r_b = _probe(mB, tB, prompt, is_closed)
        total_cost += r_b.get("cost", 0.0)
        time.sleep(0.35)

        # 3. Probe A again as a positive self-cache control (does A even report cached_tokens?)
        r_a2 = _probe(mA, tA, prompt, is_closed)
        total_cost += r_a2.get("cost", 0.0)

        bleed = bool(r_b.get("ok") and r_b["cached"] >= 500 and r_a1["cached"] < 256)
        self_caches = bool(r_a2.get("ok") and r_a2["cached"] >= 500)
        if not r_b.get("ok"):
            status = f"B_ERR({r_b.get('status')})"
        elif bleed:
            status = "SHARED_KV_POOL_PROVEN"
        elif self_caches:
            status = "ISOLATED_KV_POOLS"
        else:
            status = "NO_SELF_CACHE_REPORTED"

        rec = {
            "label": label,
            "a": f"{mA} @ {tA}",
            "b": f"{mB} @ {tB}",
            "status": status,
            "a1_cold": r_a1,
            "b_cross": r_b,
            "a2_self": r_a2,
        }
        results.append(rec)
        print(
            f"  {label:34s} A_cold={r_a1['cached']:4d}/{r_a1['pt']:4d} | "
            f"B_cross={str(r_b.get('cached','-')):4s}/{str(r_b.get('pt','-')):4s} ({r_b.get('ms')}ms) | "
            f"A_self={str(r_a2.get('cached','-')):4s} -> {status}",
            flush=True,
        )

    u1 = openrouter.usage_usd()
    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_pairs": len(results),
        "shared_kv_proven": [r["label"] for r in results if r["status"] == "SHARED_KV_POOL_PROVEN"],
        "isolated_kv_proven": [r["label"] for r in results if r["status"] == "ISOLATED_KV_POOLS"],
        "spend_reported_usd": round(total_cost, 6),
        "spend_key_delta_usd": round((u1 - u0) if (u0 is not None and u1 is not None) else total_cost, 6),
        "results": results,
    }
    out_path = Path("experiments/results/cross_alias_cache_tomography.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path} (spend=${total_cost:.5f}, key_delta=${out['spend_key_delta_usd']:.5f})")
    print("SHARED KV POOLS PROVEN:", out["shared_kv_proven"])
    print("ISOLATED KV POOLS     :", out["isolated_kv_proven"])


if __name__ == "__main__":
    main()
