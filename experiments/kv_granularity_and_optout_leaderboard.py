"""18-Provider KV-Cache Block Granularity & Opt-Out Parameter Compliance Audit.

Measures across 18 diverse OpenRouter providers (covering vLLM, SGLang, Fireworks, OpenAI 1P,
Azure, Google Vertex, DeepSeek 1P, Together, DeepInfra, Baseten, Parasail, PrimeIntellect,
Nebius, Chutes, Venice, NEAR AI, Wafer, Sail Research):
1. Exact KV-cache block granularity (`1-2` token sub-block sensitivity vs. `16`, `32`, `64`,
   `128`, `256` token blocks) using `gcd(cached_tokens)` plus benign mid-prompt step probes.
   (Conceptually, finer block granularity increases cross-tenant side-channel exposure whenever
   a shared KV pool lacks per-tenant isolation.)
2. Opt-out & tenant-isolation compliance: tests whether `prompt_cache_key` (OpenAI standard),
   `cache_prompt: false`, and `user` actually isolate two distinct sessions on each provider.
3. Parameter-isolation breakdown: on providers that stayed isolated (plus Azure as a 1P-vs-cloud
   control), tests `prompt_cache_key` alone vs. `cache_prompt: false` alone vs. identical
   `prompt_cache_key` control to pinpoint which exact isolation parameter is honored.

Usage:
    python experiments/kv_granularity_and_optout_leaderboard.py
"""
from __future__ import annotations

import datetime as dt
import json
import math
import random
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

# (label, model, tag, allow_reasoning_disable)
TARGETS = [
    ("sail-research (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "sail-research/fp4", True),
    ("fireworks (qwen-2.4t)", "qwen/qwen3.8-2.4t-a95b", "fireworks", False),
    ("venice (qwen-2.4t)", "qwen/qwen3.8-2.4t-a95b", "venice", False),
    ("fireworks (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "fireworks", True),
    ("deepseek 1P (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "deepseek", True),
    ("near-ai (qwen3.8 TEE)", "qwen/qwen3.8-27b", "near-ai/fp8", True),
    ("near-ai (ds-v4.1 TEE)", "deepseek/deepseek-v4.1-flash-1017", "near-ai", True),
    ("chutes (qwen3.8)", "qwen/qwen3.8-27b", "chutes/fp8", True),
    ("deepinfra (ds-v4.1)", "deepseek/deepseek-v4.1-flash", "deepinfra/fp8", True),
    ("baseten (ds-v4.1)", "deepseek/deepseek-v4.1-flash", "baseten/us", True),
    ("together (ds-v4.1)", "deepseek/deepseek-v4.1-flash", "together", True),
    ("parasail (ds-v4.1)", "deepseek/deepseek-v4.1-flash", "parasail/fp8", True),
    ("primeintellect (qwen3.8)", "qwen/qwen3.8-27b", "primeintellect/fp8", True),
    ("nebius (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "nebius/fp4", True),
    ("wafer (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "wafer/us", True),
    ("openai 1P (gpt-4o-mini)", "openai/gpt-4o-mini", "openai", False),
    ("azure (gpt-4o-mini)", "openai/gpt-4o-mini", "azure", False),
    ("google-vertex (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "google-vertex/global", True),
]


def _make_prefix(nonce: str, n_lines: int) -> str:
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== KV-GRAN {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"r={i:03d} id={nonce} h={rng.getrandbits(32):08x} "
            f"n={rng.choice(words)}-{rng.randint(100,999)} v={rng.choice(words)}:{rng.randint(1000,9999)}"
        )
    return "\n".join(lines)


def _call(model: str, tag: str, prompt: str, allow_no_reason: bool, extra: dict | None = None) -> dict:
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 16 if not allow_no_reason else 2,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if allow_no_reason and not model.startswith("openai/"):
        body["reasoning"] = {"enabled": False}
    if extra:
        body.update(extra)
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=22)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        return {"ok": False, "err": r["error"].get("status"), "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    c = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {"ok": True, "pt": pt, "cached": c, "pct": round(100.0 * c / max(1, pt), 1) if pt else 0.0, "ms": ms, "cost": float(u.get("cost") or 0.0)}


def _classify_granularity(deltas: list[int], cached_vals: list[int]) -> tuple[int | None, str]:
    """Determine KV block granularity from BOTH `gcd(cached_tokens)` and 1-token tail edit deltas."""
    # If adding 1 token to a cached prefix increases cached_tokens by exactly 1 (or 2-3), granularity is 1 token!
    pos_deltas = [d for d in deltas if d > 0]
    if pos_deltas and min(pos_deltas) <= 2:
        return 1, "1-tok (RadixAttention / Token-Exact!)"
    nz = [c for c in cached_vals if c >= 256]
    if not nz:
        return None, "no_cache_reported"
    g = math.gcd(*nz)
    # Snap gcd to power-of-2 bucket <= 256 if multiple probes happened to share a larger factor
    for b in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        if g == b:
            return b, f"{b}-tok blocks"
    if g % 128 == 0:
        return 128, "128-tok (or multiple)"
    if g % 64 == 0:
        return 64, "64-tok (or multiple)"
    if g % 32 == 0:
        return 32, "32-tok (or multiple)"
    if g % 16 == 0:
        return 16, "16-tok (or multiple)"
    return g, f"{g}-tok (sub-block / Radix!)"


def run_optout_parameter_breakdown() -> tuple[list[dict], float]:
    """Isolate which specific parameter (`prompt_cache_key` vs `cache_prompt: false` vs `user`)
    prevents KV sharing on providers that showed 0 bleed in the main scan, plus Azure as control."""
    breakdown_targets = [
        ("openai 1P (gpt-4o-mini)", "openai/gpt-4o-mini", "openai", False),
        ("azure (gpt-4o-mini)", "openai/gpt-4o-mini", "azure", False),
        ("deepseek 1P (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "deepseek", True),
        ("together (ds-v4.1)", "deepseek/deepseek-v4.1-flash", "together", True),
        ("nebius (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "nebius/fp4", True),
    ]
    modes = [
        ("same_cache_key_control", {"prompt_cache_key": "shared-key-001"}, {"prompt_cache_key": "shared-key-001"}),
        ("distinct_prompt_cache_key", {"prompt_cache_key": "tenant-a-111"}, {"prompt_cache_key": "tenant-b-222"}),
        ("cache_prompt_false_only", {"cache_prompt": False}, {"cache_prompt": False}),
        ("distinct_user_only", {"user": "tenant-a-user"}, {"user": "tenant-b-user"}),
    ]
    results = []
    cost = 0.0
    print(f"\n=== 2. Opt-Out Parameter Isolation Breakdown ({len(breakdown_targets)} providers x {len(modes)} modes) ===")
    for label, model, tag, allow_nr in breakdown_targets:
        row: dict = {"label": label, "model": model, "tag": tag, "modes": {}}
        summary_parts = []
        for mode_name, extra_a, extra_b in modes:
            nonce = secrets.token_hex(8)
            prompt = _make_prefix(nonce, 58) + "\nReply OK."
            ra = _call(model, tag, prompt, allow_nr, extra=extra_a)
            time.sleep(0.4)
            rb = _call(model, tag, prompt, allow_nr, extra=extra_b)
            cost += ra.get("cost", 0.0) + rb.get("cost", 0.0)
            bleed = bool(ra.get("ok") and rb.get("ok") and rb["cached"] >= 256 and ra["cached"] < 256)
            row["modes"][mode_name] = {
                "a_cached": ra.get("cached"),
                "b_cached": rb.get("cached"),
                "pt": rb.get("pt"),
                "shared_hit": bleed,
                "ok": bool(ra.get("ok") and rb.get("ok")),
            }
            tag_short = mode_name.split("_")[0] + "_" + mode_name.split("_")[1]
            summary_parts.append(f"{tag_short}={'HIT' if bleed else 'ISO'}({rb.get('cached')})")
            time.sleep(0.25)
        print(f"  {label:28s} | " + " | ".join(summary_parts))
        results.append(row)
    return results, cost


def main() -> None:
    breakdown_only = "--breakdown-only" in sys.argv[1:]
    out_path = Path(__file__).resolve().parent / "results" / "kv_granularity_and_optout_leaderboard.json"
    u0 = openrouter.usage_usd()
    total_cost = 0.0

    if breakdown_only and out_path.exists():
        existing = json.loads(out_path.read_text())
        leaderboard = existing.get("leaderboard", [])
        total_cost = float(existing.get("reported_cost_usd") or 0.0)
    else:
        leaderboard = []
        print(f"=== 1. Scanning {len(TARGETS)} Providers for KV Block Granularity & Opt-Out Honesty ===")
        for label, model, tag, allow_nr in TARGETS:
            nonce = secrets.token_hex(8)
            base = _make_prefix(nonce, 58)  # ~1,900 tokens
            full = base + "\nCode: 7 4 9 2 8 1\nReply OK."
            r_cold = _call(model, tag, full, allow_nr)
            total_cost += r_cold["cost"]
            if not r_cold["ok"]:
                print(f"  {label:28s} | ERR({r_cold.get('err')})")
                leaderboard.append({"label": label, "model": model, "tag": tag, "ok": False, "err": r_cold.get("err")})
                continue
            time.sleep(0.3)

            r_same = _call(model, tag, full, allow_nr)
            total_cost += r_same["cost"]
            time.sleep(0.25)

            p_d1 = base + "\nCode: 7 0 0 0 0 0\nReply OK."
            r_d1 = _call(model, tag, p_d1, allow_nr)
            total_cost += r_d1["cost"]
            time.sleep(0.25)

            p_d2 = base + "\nCode: 7 4 0 0 0 0\nReply OK."
            r_d2 = _call(model, tag, p_d2, allow_nr)
            total_cost += r_d2["cost"]
            time.sleep(0.25)

            p_d3 = base + "\nCode: 7 4 9 0 0 0\nReply OK."
            r_d3 = _call(model, tag, p_d3, allow_nr)
            total_cost += r_d3["cost"]
            time.sleep(0.25)

            n_opt = secrets.token_hex(8)
            p_opt = _make_prefix(n_opt, 55) + "\nReply OK."
            r_oa = _call(model, tag, p_opt, allow_nr, extra={"prompt_cache_key": "alice-opt-111", "cache_prompt": False, "user": "alice"})
            time.sleep(0.3)
            r_ob = _call(model, tag, p_opt, allow_nr, extra={"prompt_cache_key": "bob-opt-999", "cache_prompt": False, "user": "bob"})
            total_cost += r_oa["cost"] + r_ob["cost"]

            deltas = []
            if r_d1["ok"] and r_d2["ok"] and r_d1["cached"] >= 256 and r_d2["cached"] >= 256:
                deltas.append(r_d2["cached"] - r_d1["cached"])
            if r_d2["ok"] and r_d3["ok"] and r_d2["cached"] >= 256 and r_d3["cached"] >= 256:
                deltas.append(r_d3["cached"] - r_d2["cached"])

            cvals = [r["cached"] for r in (r_same, r_d1, r_d2, r_d3) if r.get("ok") and r["cached"] >= 256]
            gran_num, gran_lbl = _classify_granularity(deltas, cvals)
            optout_bleeds = bool(r_oa.get("ok") and r_ob.get("ok") and r_ob["cached"] >= 256 and r_oa["cached"] < 256)
            optout_status = "IGNORED_BLEEDS" if optout_bleeds else ("HONORED_OR_NO_CACHE" if (r_oa.get("ok") and r_ob.get("ok")) else "ERR")

            print(
                f"  {label:28s} | same={r_same.get('cached')}/{r_same.get('pt')} | "
                f"step=[{r_d1.get('cached')},{r_d2.get('cached')},{r_d3.get('cached')}] d={deltas} | "
                f"gran={gran_lbl:34s} | optout={optout_status} ({r_ob.get('cached')})"
            )
            leaderboard.append({
                "label": label,
                "model": model,
                "tag": tag,
                "ok": True,
                "pt": r_same.get("pt"),
                "self_cached": r_same.get("cached"),
                "self_pct": r_same.get("pct"),
                "step_cached": [r_d1.get("cached"), r_d2.get("cached"), r_d3.get("cached")],
                "step_deltas": deltas,
                "granularity_tokens": gran_num,
                "granularity_label": gran_lbl,
                "optout_bleeds": optout_bleeds,
                "optout_bob_cached": r_ob.get("cached"),
                "optout_status": optout_status,
                "cold_ms": r_cold.get("ms"),
                "warm_ms": r_same.get("ms"),
            })

    breakdown, bd_cost = run_optout_parameter_breakdown()
    total_cost += bd_cost

    u1 = openrouter.usage_usd()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reported_cost_usd": round(total_cost, 5),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "leaderboard": leaderboard,
        "optout_parameter_breakdown": breakdown,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path.name} (cost=${total_cost:.4f}, breakdown_cost=${bd_cost:.4f})")


if __name__ == "__main__":
    main()
