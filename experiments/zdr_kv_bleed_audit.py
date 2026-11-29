"""Bidirectional ZDR & Cross-Provider KV-Cache Bleed Audit (`experiments/zdr_kv_bleed_audit.py`).

Tests the critical security direction: when a user sends a cryptographically unique secret
~1,600-token prompt ONLY to a Zero-Data-Retention / privacy-tier provider (e.g. `venice/fp8` or
`venice/bf16`), does a DIFFERENT provider listing (`baseten`, `deepinfra/fp8`, `coreweave`,
`parasail`) immediately report a KV-cache hit (`cached_tokens >= 500`) on that exact secret prompt?

Also checks:
  - DeepInfra `priority` vs `fp8` vs `flex` KV-pool sharing.
  - Residency TTL: after sending a secret prompt ONLY to `deepseek-v4.1-flash @ venice/fp8`,
    probes `baseten` at t = 0.5s and t = 25s to test whether the ZDR prompt remains cached in
    cross-provider GPU memory.

Usage:
    python experiments/zdr_kv_bleed_audit.py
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

PAIRS = [
    # 1. Reverse ZDR -> Baseten (DeepSeek V4.1 Flash)
    ("ds_venice_to_baseten", "deepseek/deepseek-v4.1-flash", "venice/fp8", "baseten"),
    ("ds_venice_to_baseten_us", "deepseek/deepseek-v4.1-flash", "venice/fp8", "baseten/us"),
    # 2. DeepInfra priority vs flex price-tier sharing
    ("ds_deepinfra_priority_to_flex", "deepseek/deepseek-v4.1-flash", "deepinfra/fp8/priority", "deepinfra/fp8/flex"),
    # 3. Minimax-M3 Venice <-> DeepInfra (previously matched 15.2x LCP)
    ("m3_venice_to_deepinfra_flex", "minimax/minimax-m3", "venice/fp8", "deepinfra/fp8/flex"),
    ("m3_deepinfra_flex_to_venice", "minimax/minimax-m3", "deepinfra/fp8/flex", "venice/fp8"),
    ("m3_venice_to_deepinfra_std", "minimax/minimax-m3", "venice/fp8", "deepinfra/fp8"),
    # 4. Qwen3.6-35B Venice -> DeepInfra / CoreWeave
    ("q36_venice_to_deepinfra", "qwen/qwen3.6-35b-a3b", "venice/fp8", "deepinfra/fp8"),
    ("q36_deepinfra_to_venice", "qwen/qwen3.6-35b-a3b", "deepinfra/fp8", "venice/fp8"),
    ("q36_venice_to_coreweave", "qwen/qwen3.6-35b-a3b", "venice/fp8", "coreweave/fp8"),
    # 5. Qwen3-235B Venice <-> DeepInfra / Parasail
    ("q235_venice_to_deepinfra", "qwen/qwen3-235b-a22b-2507", "venice/fp8", "deepinfra/fp8"),
    ("q235_deepinfra_to_venice", "qwen/qwen3-235b-a22b-2507", "deepinfra/fp8", "venice/fp8"),
    ("q235_venice_to_parasail", "qwen/qwen3-235b-a22b-2507", "venice/fp8", "parasail/fp8"),
    # 6. Gemma-4-26B Venice -> CoreWeave / Parasail
    ("g4_venice_to_coreweave", "google/gemma-4-26b-a4b-it", "venice/bf16", "coreweave/bf16"),
    ("g4_venice_to_parasail", "google/gemma-4-26b-a4b-it", "venice/bf16", "parasail/bf16"),
]


def _make_cold_prompt(nonce: str, n_lines: int = 45) -> str:
    """~1,600–2,200 unique tokens with fresh 64-bit random nonce per pair."""
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== ZDR-CACHE-BLEED-PROBE {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"rec={i:03d} nonce={nonce} hex={secrets.token_hex(5)} node={rng.choice(words)}-{rng.randint(100,999)} "
            f"val={rng.choice(words)}:{rng.randint(1000,9999)} status=ok"
        )
    return "\n".join(lines) + "\n\nReply with OK."


def _probe(model: str, tag: str, prompt: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 2,
        "reasoning": {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=45)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {
        "ok": True,
        "pt": pt,
        "cached": cached,
        "pct": round(100.0 * cached / max(1, pt), 1),
        "ms": ms,
        "cost": float(u.get("cost") or 0.0),
    }


def main() -> None:
    u0 = openrouter.usage_usd()
    total_cost = 0.0
    results = []
    print(f"Auditing {len(PAIRS)} bidirectional ZDR & cross-provider KV-cache bleed pairs...")

    for label, model, tA, tB in PAIRS:
        nonce = secrets.token_hex(8)
        prompt = _make_cold_prompt(nonce)

        a1 = _probe(model, tA, prompt)
        total_cost += a1.get("cost", 0.0)
        if not a1.get("ok"):
            print(f"  {label:32s} A_ERR({a1.get('status')})")
            results.append({"label": label, "model": model, "a": tA, "b": tB, "status": f"A_ERR({a1.get('status')})", "a1": a1})
            continue
        time.sleep(0.35)
        b_cross = _probe(model, tB, prompt)
        total_cost += b_cross.get("cost", 0.0)
        time.sleep(0.35)
        a2_self = _probe(model, tA, prompt)
        total_cost += a2_self.get("cost", 0.0)

        bleed = bool(b_cross.get("ok") and b_cross["cached"] >= 500 and a1["cached"] < 256)
        self_c = bool(a2_self.get("ok") and a2_self["cached"] >= 500)
        if not b_cross.get("ok"):
            st = f"B_ERR({b_cross.get('status')})"
        elif bleed:
            st = "CROSS_PROVIDER_KV_BLEED"
        elif self_c:
            st = "ISOLATED_KV_POOLS"
        else:
            st = "NO_SELF_CACHE"

        rec = {
            "label": label, "model": model, "a": tA, "b": tB, "status": st,
            "a1_cold": a1, "b_cross": b_cross, "a2_self": a2_self,
        }
        results.append(rec)
        print(
            f"  {label:32s} A_cold={a1['cached']:4d}/{a1['pt']:4d} | "
            f"B_cross={str(b_cross.get('cached','-')):4s}/{str(b_cross.get('pt','-')):4s} ({b_cross.get('ms')}ms) | "
            f"A_self={str(a2_self.get('cached','-')):4s} -> {st}",
            flush=True,
        )

    # Bonus TTL residency check on ds_venice_to_baseten (if reverse bleed reproduced!)
    ttl_check = None
    if any(r["label"] == "ds_venice_to_baseten" and r["status"] == "CROSS_PROVIDER_KV_BLEED" for r in results):
        print("\n=== ZDR RESIDENCY TTL CHECK: venice/fp8 (t=0s) -> baseten (t=0.5s, t=25s) ===")
        nonce = secrets.token_hex(8)
        prompt = _make_cold_prompt(nonce)
        v0 = _probe("deepseek/deepseek-v4.1-flash", "venice/fp8", prompt)
        time.sleep(0.5)
        b_05 = _probe("deepseek/deepseek-v4.1-flash", "baseten", prompt)
        time.sleep(24.5)
        b_25 = _probe("deepseek/deepseek-v4.1-flash", "baseten", prompt)
        total_cost += v0.get("cost", 0.0) + b_05.get("cost", 0.0) + b_25.get("cost", 0.0)
        ttl_check = {"venice_t0": v0, "baseten_t0_5s": b_05, "baseten_t25s": b_25}
        print(f"  venice t=0s   : cached={v0.get('cached')}/{v0.get('pt')}")
        print(f"  baseten t=0.5s: cached={b_05.get('cached')}/{b_05.get('pt')} ({b_05.get('ms')}ms)")
        print(f"  baseten t=25s : cached={b_25.get('cached')}/{b_25.get('pt')} ({b_25.get('ms')}ms)")

    u1 = openrouter.usage_usd()
    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_pairs": len(results),
        "bleed_proven": [r["label"] for r in results if r["status"] == "CROSS_PROVIDER_KV_BLEED"],
        "isolated_proven": [r["label"] for r in results if r["status"] == "ISOLATED_KV_POOLS"],
        "ttl_residency_check": ttl_check,
        "spend_reported_usd": round(total_cost, 6),
        "spend_key_delta_usd": round((u1 - u0) if (u0 is not None and u1 is not None) else total_cost, 6),
        "results": results,
    }
    out_path = Path("experiments/results/zdr_kv_bleed_audit.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path} (spend=${total_cost:.5f}, key_delta=${out['spend_key_delta_usd']:.5f})")
    print("BLEED PROVEN   :", out["bleed_proven"])
    print("ISOLATED PROVEN:", out["isolated_proven"])


if __name__ == "__main__":
    main()
