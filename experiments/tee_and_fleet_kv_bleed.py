"""TEE, Pricing-Tier & Fleet Cross-Provider KV-Cache Bleed + Timing Side-Channel Audit.

Extends `cross_alias_cache_tomography.py` and `zdr_kv_bleed_audit.py` along three new axes:
1. Hardware GPU TEE audit (`near-ai` on `deepseek-v4.1-flash-1017` and `qwen3.8-27b`):
   - Does a GPU TEE endpoint leave prefix caching enabled across requests (both via
     `cached_tokens` and via streaming TTFT timing drop)?
   - Does `near-ai` bleed KV cache with `venice`, `baseten`, `deepinfra`, or `fireworks`?
2. Expanded Venice reseller & 5x-markup `venice/ultrafast` audit across 5 more models
   (`deepseek-v4.1-flash-1017`, `deepseek-v4-flash-0731`, `deepseek-v4-pro-0813`,
   `deepseek-v3.2`, `qwen3.8-2.4t-a95b`).
3. Major cloud pricing-tier hardware separation audit:
   - OpenAI `gpt-5-mini` (`openai/flex` vs `openai` vs `azure`)
   - OpenAI `gpt-5.4` (`openai/fast` $5/M vs `openai` $2.50/M vs `openai/flex` $1.25/M)
   - Fireworks (`fireworks` vs `fireworks/flex` vs `fireworks/spot` vs `fireworks/us`)
   - Together (`together` vs `together/fast`) & Baseten (`baseten` vs `baseten/fast`,
     `baseten/fp8` vs `baseten/fp32`) & Wafer (`wafer/mxfp4` vs `wafer/us`).

Every probe uses streaming (`stream=True`) so we capture BOTH `cached_tokens` AND exact
time-to-first-token (`ttft_ms`), enabling timing-only KV-cache membership detection even on
endpoints that strip or zero out `cached_tokens`.

Usage:
    python experiments/tee_and_fleet_kv_bleed.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

# (label, category, model, tag_A_cold_write, tag_B_cross_probe, n_lines)
PAIRS = [
    # --- 1. Hardware GPU TEE (near-ai) self-cache & cross-provider isolation ---
    ("tee_nearai_ds_self", "tee_self", "deepseek/deepseek-v4.1-flash-1017", "near-ai", "near-ai", 110),
    ("tee_nearai_q38_self", "tee_self", "qwen/qwen3.8-27b", "near-ai/fp8", "near-ai/fp8", 110),
    ("tee_nearai_to_venice_ds", "tee_cross", "deepseek/deepseek-v4.1-flash-1017", "near-ai", "venice/fp8", 65),
    ("tee_venice_to_nearai_ds", "tee_cross", "deepseek/deepseek-v4.1-flash-1017", "venice/fp8", "near-ai", 65),
    ("tee_nearai_to_baseten_ds", "tee_cross", "deepseek/deepseek-v4.1-flash-1017", "near-ai", "baseten", 65),
    ("tee_nearai_to_deepinfra_q38", "tee_cross", "qwen/qwen3.8-27b", "near-ai/fp8", "deepinfra/fp8", 65),
    ("tee_chutes_q38_self", "tee_self", "qwen/qwen3.8-27b", "chutes/fp8", "chutes/fp8", 110),

    # --- 2. Expanded Venice reseller & 5x venice/ultrafast audit ---
    ("venice_to_baseten_1017", "venice_cross", "deepseek/deepseek-v4.1-flash-1017", "venice/fp8", "baseten", 65),
    ("baseten_to_venice_1017", "venice_cross", "deepseek/deepseek-v4.1-flash-1017", "baseten", "venice/fp8", 65),
    ("venice_ufast_to_baseten_fast", "venice_cross", "deepseek/deepseek-v4.1-flash-1017", "venice/ultrafast", "baseten/fast", 65),
    ("baseten_fast_to_venice_ufast", "venice_cross", "deepseek/deepseek-v4.1-flash-1017", "baseten/fast", "venice/ultrafast", 65),
    ("venice_ufast_to_venice_fp8", "venice_tier", "deepseek/deepseek-v4.1-flash-1017", "venice/ultrafast", "venice/fp8", 65),
    ("venice_ufast_to_together_fast", "venice_cross", "deepseek/deepseek-v4.1-flash-1017", "venice/ultrafast", "together/fast", 65),
    ("venice_to_baseten_0731", "venice_cross", "deepseek/deepseek-v4-flash-0731", "venice", "baseten/fp8", 65),
    ("baseten_to_venice_0731", "venice_cross", "deepseek/deepseek-v4-flash-0731", "baseten/fp8", "venice", 65),
    ("venice_to_baseten_v4pro", "venice_cross", "deepseek/deepseek-v4-pro-0813", "venice", "baseten/fp4", 55),
    ("venice_to_deepinfra_v4pro", "venice_cross", "deepseek/deepseek-v4-pro-0813", "venice", "deepinfra/fp8", 55),
    ("venice_to_deepinfra_v32", "venice_cross", "deepseek/deepseek-v3.2", "venice", "deepinfra/fp4", 65),
    ("venice_to_siliconflow_v32", "venice_cross", "deepseek/deepseek-v3.2", "venice", "siliconflow/fp8", 65),
    ("venice_to_fireworks_q24t", "venice_cross", "qwen/qwen3.8-2.4t-a95b", "venice", "fireworks", 55),
    ("venice_to_alibaba_q24t", "venice_cross", "qwen/qwen3.8-2.4t-a95b", "venice", "alibaba", 55),

    # --- 3. Cloud pricing-tier & regional pool separation ---
    ("oai_gpt5m_flex_to_std", "cloud_tier", "openai/gpt-5-mini", "openai/flex", "openai", 75),
    ("oai_gpt5m_std_to_azure", "cloud_tier", "openai/gpt-5-mini", "openai", "azure", 75),
    ("oai_gpt54_fast_to_std", "cloud_tier", "openai/gpt-5.4", "openai/fast", "openai", 65),
    ("oai_gpt54_flex_to_std", "cloud_tier", "openai/gpt-5.4", "openai/flex", "openai", 65),
    ("fw_std_to_flex_1017", "cloud_tier", "deepseek/deepseek-v4.1-flash-1017", "fireworks", "fireworks/flex", 65),
    ("fw_std_to_spot_1017", "cloud_tier", "deepseek/deepseek-v4.1-flash-1017", "fireworks", "fireworks/spot", 65),
    ("fw_std_to_us_1017", "cloud_tier", "deepseek/deepseek-v4.1-flash-1017", "fireworks", "fireworks/us", 65),
    ("tog_std_to_fast_1017", "cloud_tier", "deepseek/deepseek-v4.1-flash-1017", "together", "together/fast", 65),
    ("baseten_std_to_fast_1017", "cloud_tier", "deepseek/deepseek-v4.1-flash-1017", "baseten", "baseten/fast", 65),
    ("baseten_fp8_to_fp32_0731", "cloud_tier", "deepseek/deepseek-v4-flash-0731", "baseten/fp8", "baseten/fp32", 65),
    ("wafer_mxfp4_to_us_1017", "cloud_tier", "deepseek/deepseek-v4.1-flash-1017", "wafer/mxfp4", "wafer/us", 65),
]


def _make_cold_prompt(nonce: str, n_lines: int) -> str:
    rng = random.Random(nonce)
    words = [
        "quartz", "nebula", "prism", "glacier", "cipher", "vector",
        "meridian", "cobalt", "solstice", "lattice", "basalt", "vermilion",
    ]
    lines = [f"=== KV-TOMOGRAPHY-PROBE {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"row={i:03d} nonce={nonce} hex={secrets.token_hex(6)} "
            f"node={rng.choice(words)}-{rng.randint(100, 999)} "
            f"tag={rng.choice(words)}:{rng.randint(1000, 9999)} state=ok"
        )
    return "\n".join(lines) + "\n\nReply with exactly one word: OK."


def _get_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k.strip()
    p = Path.home() / ".config" / "openrouter" / "api-key"
    return p.read_text().strip()


def _stream_probe(model: str, tag: str, prompt: str, key: str, timeout: int = 50) -> dict:
    """Streaming probe that records both TTFT (first token) and final usage/cached_tokens."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4,
        "stream": True,
        "stream_options": {"include_usage": True},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if not model.startswith("openai/gpt-5"):
        body["temperature"] = 0.0
        body["reasoning"] = {"enabled": False}
    else:
        body["max_tokens"] = 16
        body["reasoning"] = {"effort": "minimal"}

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-kv-audit",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    usage = None
    provider_used = None
    err_msg = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if "error" in ev:
                    err_msg = str(ev["error"])[:140]
                    break
                if ev.get("provider"):
                    provider_used = ev["provider"]
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices and ttft_ms is None:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning"):
                        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    except urllib.error.HTTPError as e:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        body_err = e.read().decode("utf-8", errors="replace")[:140]
        return {"ok": False, "status": e.code, "err": body_err, "total_ms": ms, "cost": 0.0}
    except Exception as e:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": False, "status": type(e).__name__, "err": str(e)[:140], "total_ms": ms, "cost": 0.0}

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if err_msg:
        return {"ok": False, "status": "stream_err", "err": err_msg, "total_ms": total_ms, "cost": 0.0}
    u = usage or {}
    pt = int(u.get("prompt_tokens") or 0)
    cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {
        "ok": True,
        "provider": provider_used,
        "pt": pt,
        "cached": cached,
        "pct": round(100.0 * cached / max(1, pt), 1) if pt else 0.0,
        "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
        "total_ms": total_ms,
        "cost": float(u.get("cost") or 0.0),
    }


def main() -> None:
    key = _get_key()
    u0 = openrouter.usage_usd()
    total_cost = 0.0
    results = []
    print(f"Running TEE, Venice-5x & Cloud-Tier KV-Cache Bleed + TTFT Audit ({len(PAIRS)} pairs)...")

    for label, cat, model, tA, tB, n_lines in PAIRS:
        nonce = secrets.token_hex(8)
        prompt = _make_cold_prompt(nonce, n_lines)

        a1 = _stream_probe(model, tA, prompt, key)
        total_cost += a1.get("cost", 0.0)
        if not a1.get("ok"):
            print(f"  [{cat:12s}] {label:32s} A_ERR({a1.get('status')}) {a1.get('err','')[:60]}")
            results.append({"label": label, "category": cat, "model": model, "a": tA, "b": tB, "status": f"A_ERR({a1.get('status')})", "a1": a1})
            continue

        time.sleep(0.35)
        b_cross = _stream_probe(model, tB, prompt, key)
        total_cost += b_cross.get("cost", 0.0)

        a2_self = None
        if tA != tB:
            time.sleep(0.35)
            a2_self = _stream_probe(model, tA, prompt, key)
            total_cost += a2_self.get("cost", 0.0)
        else:
            # For self-cache pairs (TEE timing oracle), do a 3rd warm probe to confirm TTFT drop stability
            time.sleep(0.35)
            a2_self = _stream_probe(model, tA, prompt, key)
            total_cost += a2_self.get("cost", 0.0)

        # Evaluate both cached_tokens AND TTFT timing drop
        ttft_ratio = (
            round(a1["ttft_ms"] / max(1.0, b_cross["ttft_ms"]), 2)
            if (b_cross.get("ok") and a1.get("ttft_ms"))
            else None
        )
        ttft_drop_ms = (
            round(a1["ttft_ms"] - b_cross["ttft_ms"], 1)
            if (b_cross.get("ok") and a1.get("ttft_ms"))
            else None
        )

        if not b_cross.get("ok"):
            status = f"B_ERR({b_cross.get('status')})"
        elif tA == tB:
            if b_cross["cached"] >= 500 and a1["cached"] < 256:
                status = "TEE_SELF_CACHE_REPORTED"
            elif ttft_ratio and ttft_ratio >= 1.45 and ttft_drop_ms and ttft_drop_ms >= 200:
                status = "TEE_TIMING_CACHE_HIT"
            else:
                status = "NO_SELF_CACHE"
        else:
            bleed = b_cross["cached"] >= 500 and a1["cached"] < 256
            self_c = bool(a2_self and a2_self.get("ok") and a2_self["cached"] >= 500)
            if bleed:
                status = "CROSS_BLEED"
            elif self_c:
                status = "ISOLATED_CONFIRMED"
            else:
                status = "NO_CROSS_HIT"

        a2_str = f"{a2_self['cached']}/{a2_self['pt']}({a2_self['ttft_ms']}ms)" if (a2_self and a2_self.get("ok")) else "err"
        b_str = f"{b_cross['cached']}/{b_cross['pt']}({b_cross['pct']}%, {b_cross['ttft_ms']}ms)" if b_cross.get("ok") else f"ERR({b_cross.get('status')})"
        print(
            f"  [{cat:12s}] {label:32s} A1={a1['cached']}/{a1['pt']}({a1['ttft_ms']}ms) "
            f"-> B={b_str} | A2={a2_str} | ratio={ttft_ratio}x => {status}"
        )
        results.append({
            "label": label,
            "category": cat,
            "model": model,
            "a": tA,
            "b": tB,
            "nonce": nonce,
            "a1": a1,
            "b_cross": b_cross,
            "a2_self": a2_self,
            "ttft_ratio_a1_over_b": ttft_ratio,
            "ttft_drop_ms": ttft_drop_ms,
            "status": status,
        })

    # For any TEE_SELF_CACHE_REPORTED or TEE_TIMING_CACHE_HIT, run a 3-trial paired cold-vs-warm timing confirmation
    tee_timing_trials = {}
    for r in results:
        if r["category"] == "tee_self" and r["a1"].get("ok"):
            model, tag = r["model"], r["a"]
            trials = []
            for trial in range(3):
                nonce = secrets.token_hex(8)
                prompt = _make_cold_prompt(nonce, 120)
                c = _stream_probe(model, tag, prompt, key)
                time.sleep(0.35)
                w = _stream_probe(model, tag, prompt, key)
                total_cost += c.get("cost", 0.0) + w.get("cost", 0.0)
                trials.append({
                    "trial": trial + 1,
                    "cold_ttft_ms": c.get("ttft_ms"),
                    "warm_ttft_ms": w.get("ttft_ms"),
                    "cold_cached": c.get("cached"),
                    "warm_cached": w.get("cached"),
                    "pt": c.get("pt"),
                    "drop_ms": round((c.get("ttft_ms") or 0) - (w.get("ttft_ms") or 0), 1),
                    "speedup": round((c.get("ttft_ms") or 0) / max(1.0, (w.get("ttft_ms") or 1)), 2),
                })
            tee_timing_trials[r["label"]] = trials
            print(f"\n  [TEE 3-trial timing] {r['label']}:")
            for t in trials:
                print(f"    trial {t['trial']}: cold={t['cold_ttft_ms']}ms ({t['cold_cached']}/{t['pt']}) -> warm={t['warm_ttft_ms']}ms ({t['warm_cached']}/{t['pt']}) | drop={t['drop_ms']}ms ({t['speedup']}x)")

    u1 = openrouter.usage_usd()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "n_pairs": len(PAIRS),
        "reported_cost_usd": round(total_cost, 5),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "results": results,
        "tee_timing_trials": tee_timing_trials,
    }
    out_path = Path(__file__).resolve().parent / "results" / "tee_and_fleet_kv_bleed.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path.name} (cost=${total_cost:.4f}, OR delta=${(u1-u0) if (u0 and u1) else 0:.4f})")


if __name__ == "__main__":
    main()
