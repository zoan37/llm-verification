#!/usr/bin/env python3
"""kv-privacy-xray: Black-Box KV-Cache Isolation, Block Granularity & Timing-Oracle Auditor.

Point at ANY OpenAI-compatible or OpenRouter endpoint to audit in ~10 seconds (~$0.005):
  1. Whether persistent prefix caching is active & its exact KV block granularity
     (`1-token` RadixAttention = critical token-by-token extraction surface, vs `16/64/128-tok` blocks)
  2. Whether `user`, `prompt_cache_key`, `cache_salt`, and `cache_prompt: false` are honored
     or silently ignored across requests
  3. Whether streaming TTFT exposes a blind timing-only membership oracle (even if `cached_tokens` is stripped)
  4. Optional cross-provider bleed check (`--provider-b`) to catch wrapper/reseller shared GPU pools

Examples:
    python tools/kv_privacy_xray.py --url https://openrouter.ai/api/v1 --model qwen/qwen3.8-27b --provider near-ai/fp8 --no-reasoning
    python tools/kv_privacy_xray.py --url https://openrouter.ai/api/v1 --model deepseek/deepseek-v4-pro-0813 --provider venice --provider-b deepinfra/fp8 --no-reasoning
    python tools/kv_privacy_xray.py --url http://127.0.0.1:8080/v1 --model local-model --json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify.forensics import check_kv_cache_isolation, check_kv_cache_timing_sidechannel  # noqa: E402


def _resolve_key(url: str, cli_key: str | None) -> str | None:
    if cli_key:
        return cli_key.strip()
    if "openrouter.ai" in url:
        k = os.environ.get("OPENROUTER_API_KEY")
        if k:
            return k.strip()
        p = Path.home() / ".config" / "openrouter" / "api-key"
        if p.exists():
            return p.read_text().strip()
    return os.environ.get("OPENAI_API_KEY")


def _make_prefix(nonce: str, n_lines: int) -> str:
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== KV-PRIVACY-XRAY {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"r={i:03d} id={nonce} h={rng.getrandbits(32):08x} "
            f"n={rng.choice(words)}-{rng.randint(100,999)} v={rng.choice(words)}:{rng.randint(1000,9999)}"
        )
    return "\n".join(lines)


def _stream_call(
    url: str,
    model: str,
    prompt: str,
    *,
    api_key: str | None = None,
    provider: str | None = None,
    disable_reasoning: bool = False,
    extra: dict | None = None,
    timeout: float = 45.0,
) -> dict:
    full = url.rstrip("/")
    if not full.endswith("/chat/completions"):
        full += "/chat/completions"
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 4,
        "stream": True,
        "stream_options": {"include_usage": True},
        "usage": {"include": True},
    }
    if provider:
        body["provider"] = {"order": [provider], "allow_fallbacks": False}
    if disable_reasoning:
        body["reasoning"] = {"enabled": False}
    if extra:
        body.update(extra)

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(full, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")

    t0 = time.perf_counter()
    ttft_ms = None
    usage = None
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
                if ev.get("usage"):
                    usage = ev["usage"]
                ch = ev.get("choices") or []
                if ch and ttft_ms is None:
                    delta = ch[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning"):
                        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:200]}"}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    u = usage or {}
    pt = int(u.get("prompt_tokens") or 0)
    cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {
        "ok": True,
        "pt": pt,
        "cached": cached,
        "pct": round(100.0 * cached / max(1, pt), 1) if pt else 0.0,
        "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
        "total_ms": total_ms,
    }


def run_xray(args: argparse.Namespace) -> dict:
    api_key = _resolve_key(args.url, args.api_key)
    kw = dict(api_key=api_key, provider=args.provider, disable_reasoning=args.no_reasoning, timeout=args.timeout)

    # 1. Granularity + 1-token step test + TTFT cold vs warm
    nonce = secrets.token_hex(8)
    base = _make_prefix(nonce, args.lines)
    p_full = base + "\nCode: 7 4 9 2 8 1\nReply OK."
    r_cold = _stream_call(args.url, args.model, p_full, **kw, extra={"user": "alice-xray"})
    if not r_cold["ok"]:
        return {"ok": False, "error": r_cold["error"]}
    time.sleep(0.35)
    r_warm = _stream_call(args.url, args.model, p_full, **kw, extra={"user": "bob-xray"})
    time.sleep(0.25)
    r_d1 = _stream_call(args.url, args.model, base + "\nCode: 7 0 0 0 0 0\nReply OK.", **kw, extra={"user": "bob-d1"})
    time.sleep(0.25)
    r_d2 = _stream_call(args.url, args.model, base + "\nCode: 7 4 0 0 0 0\nReply OK.", **kw, extra={"user": "bob-d2"})

    # 2. Opt-out honesty (`prompt_cache_key` + `cache_salt` + `cache_prompt: false`)
    n_opt = secrets.token_hex(8)
    p_opt = _make_prefix(n_opt, args.lines) + "\nReply OK."
    r_oa = _stream_call(args.url, args.model, p_opt, **kw, extra={"user": "alice-opt", "prompt_cache_key": "alice-k1", "cache_salt": "alice-s1", "cache_prompt": False})
    time.sleep(0.35)
    r_ob = _stream_call(args.url, args.model, p_opt, **kw, extra={"user": "bob-opt", "prompt_cache_key": "bob-k2", "cache_salt": "bob-s2", "cache_prompt": False})
    optout_bleeds = bool(r_oa.get("ok") and r_ob.get("ok") and r_ob["cached"] >= 256 and r_oa["cached"] < 256)

    deltas = [r_d2["cached"] - r_d1["cached"]] if (r_d1["ok"] and r_d2["ok"] and r_d1["cached"] >= 256 and r_d2["cached"] >= 256) else []
    cvals = [r["cached"] for r in (r_warm, r_d1, r_d2, r_ob) if r.get("ok") and r["cached"] >= 256]
    if deltas and 0 < deltas[0] <= 2:
        gran, risk = 1, "CRITICAL_SUB_BLOCK_GRANULARITY"
    elif cvals:
        g = math.gcd(*cvals)
        # Snap to largest power-of-2 divisor <= 256 if gcd is an unreduced single-sample value
        if g > 256:
            gran = max(b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256) if g % b == 0)
        else:
            gran = g
        risk = "HIGH_FINE_BLOCK" if gran <= 16 else "MODERATE_COARSE_BLOCK"
    else:
        gran, risk = None, "NO_CACHE_REPORTED"

    timing = check_kv_cache_timing_sidechannel(
        [r_cold["ttft_ms"]],
        [r_warm["ttft_ms"]],
        cold_cached_tokens=[r_cold["cached"]],
        warm_cached_tokens=[r_warm["cached"]],
    )

    cross = None
    if args.provider_b:
        n_c = secrets.token_hex(8)
        p_c = _make_prefix(n_c, args.lines) + "\nReply OK."
        ca = _stream_call(args.url, args.model, p_c, **kw)
        time.sleep(0.35)
        cb = _stream_call(args.url, args.model, p_c, api_key=api_key, provider=args.provider_b, disable_reasoning=args.no_reasoning, timeout=args.timeout)
        time.sleep(0.35)
        ca2 = _stream_call(args.url, args.model, p_c, **kw)
        if ca.get("ok") and cb.get("ok"):
            iso = check_kv_cache_isolation(
                a_cold_cached=ca["cached"],
                b_cross_cached=cb["cached"],
                prompt_tokens=ca["pt"],
                a_self_cached=ca2.get("cached") if ca2.get("ok") else None,
            )
            cross = {"provider_a": args.provider, "provider_b": args.provider_b, "a1": ca, "b_cross": cb, "verdict": iso.__dict__}

    return {
        "ok": True,
        "model": args.model,
        "provider": args.provider,
        "cold": r_cold,
        "warm": r_warm,
        "step_delta_1tok": deltas,
        "granularity_tokens": gran,
        "granularity_risk": risk,
        "optout_bleeds_despite_flags": optout_bleeds,
        "optout_bob_cached": r_ob.get("cached"),
        "timing_sidechannel": timing.__dict__,
        "cross_provider": cross,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit KV-cache privacy, block granularity, opt-outs, and timing side-channels.")
    ap.add_argument("--url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", default=None, help="OpenRouter provider tag (e.g. near-ai/fp8)")
    ap.add_argument("--provider-b", default=None, help="Optional second provider tag for cross-provider KV bleed check")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--lines", type=int, default=75, help="Prompt size (~35 tokens/line; default ~2,600 tok)")
    ap.add_argument("--no-reasoning", action="store_true")
    ap.add_argument("--timeout", type=float, default=45.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rep = run_xray(args)
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") else 1

    if not rep.get("ok"):
        print(f"ERROR: {rep.get('error')}", file=sys.stderr)
        return 1
    print(f"kv-privacy-xray — {rep['model']} @ {rep['provider'] or args.url}")
    print(f"  Cold write (alice): {rep['cold']['cached']}/{rep['cold']['pt']} cached · {rep['cold']['ttft_ms']} ms")
    print(f"  Warm probe (bob)  : {rep['warm']['cached']}/{rep['warm']['pt']} ({rep['warm']['pct']}%) · {rep['warm']['ttft_ms']} ms")
    print(f"  Block granularity : {rep['granularity_tokens']} tok [{rep['granularity_risk']}] (1-tok step delta={rep['step_delta_1tok']})")
    print(f"  Opt-outs honored? : {'NO — STILL BLEEDS (' + str(rep['optout_bob_cached']) + ' cached)' if rep['optout_bleeds_despite_flags'] else 'YES (or no cache)'}")
    ts = rep["timing_sidechannel"]
    print(f"  Timing sidechannel: {ts['status']} (drop={ts['median_drop_ms']} ms, {ts['median_speedup_x']}x)")
    if rep["cross_provider"]:
        cv = rep["cross_provider"]["verdict"]
        print(f"  Cross-provider    : {rep['provider']} -> {args.provider_b} => {cv['status']} ({cv['bleed_tokens']} tok, {cv['bleed_pct']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
