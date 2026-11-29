"""Precision-Label Alias, Price-Tier Sharing (Wafer/Morph/Prime/DeepInfra), & GPU-TEE (`near-ai`) TTL Audit.

1. Precision-label alias audit:
   - `deepseek/deepseek-v4-flash-0731`: 3 bidirectional KV-bleed trials + 4 greedy output-parity
     prompts comparing `baseten/fp8` vs. `baseten/fp32` (both $0.13/$0.26).
   - `google/gemma-4-31b-it`: `deepinfra/turbo` (fp4) vs. `deepinfra/fp8` (control).
2. Large price-gap tier audit:
   - `wafer` across 4 DeepSeek models (`1.83x` to `3.73x` input price gaps: `wafer/mxfp4` vs `wafer/us`,
     `wafer/fast` vs `wafer/us`) — bidirectional KV bleed + TTFT & throughput comparison!
   - `morph` `10.17x` price gap (`morph/fp8` $0.059/M vs `morph/fast` $0.600/M).
   - `primeintellect` `4.0x` gap (`flex` $0.06/M vs `fp8` $0.24/M on `qwen3.8-27b`).
3. Hardware GPU TEE (`near-ai`) deep-dive:
   - End-user `user` field isolation test: write under `user="alice-tenant-A"`, probe 350ms later
     under `user="bob-tenant-B"` on both `qwen/qwen3.8-27b @ near-ai/fp8` and
     `deepseek/deepseek-v4.1-flash-1017 @ near-ai`.
   - Uncontaminated idle KV-cache residency TTL inside GPU TEE: write 3 independent fresh-nonce
     prompts at t=0, then probe Prompt 1 at t=15s, Prompt 2 at t=45s, Prompt 3 at t=90s (zero LRU
     refresh contamination!).
   - 5-trial 7k-token paired cold-vs-warm TTFT timing side-channel calibration on `near-ai/fp8`.

Usage:
    python experiments/precision_alias_and_tee_ttl_audit.py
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
from llmverify.forensics import check_kv_cache_timing_sidechannel  # noqa: E402


def _get_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k.strip()
    return (Path.home() / ".config" / "openrouter" / "api-key").read_text().strip()


def _make_prompt(nonce: str, n_lines: int) -> str:
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== KV-AUDIT {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"idx={i:03d} nonce={nonce} hex={secrets.token_hex(6)} "
            f"host={rng.choice(words)}-{rng.randint(100,999)} val={rng.choice(words)}:{rng.randint(1000,9999)}"
        )
    return "\n".join(lines) + "\n\nReply with exactly one word: OK."


def _stream_probe(
    model: str,
    tag: str,
    prompt: str,
    key: str,
    *,
    user_id: str | None = None,
    max_tokens: int = 4,
    timeout: int = 50,
) -> dict:
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning": {"enabled": False},
        "stream": True,
        "stream_options": {"include_usage": True},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if user_id:
        body["user"] = user_id

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-alias-tee-audit",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    usage = None
    out_text = []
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
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning")
                    if tok:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        out_text.append(tok)
    except urllib.error.HTTPError as e:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": False, "status": e.code, "err": e.read().decode("utf-8", errors="replace")[:140], "total_ms": ms, "cost": 0.0}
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
        "pt": pt,
        "cached": cached,
        "pct": round(100.0 * cached / max(1, pt), 1) if pt else 0.0,
        "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
        "total_ms": total_ms,
        "text": "".join(out_text),
        "cost": float(u.get("cost") or 0.0),
    }


def main() -> None:
    key = _get_key()
    u0 = openrouter.usage_usd()
    total_cost = 0.0

    # --- STEP 0: Write 3 independent cold prompts to near-ai/fp8 NOW so their 15s / 45s / 90s idle clocks tick while we run other probes! ---
    print("=== 0. Seeding 3 independent GPU-TEE (near-ai/fp8) TTL prompts at t=0 ===")
    ttl_slots = []
    for target_s in (15, 45, 90):
        nonce = secrets.token_hex(8)
        prompt = _make_prompt(nonce, 120)
        r = _stream_probe("qwen/qwen3.8-27b", "near-ai/fp8", prompt, key, user_id=f"alice-ttl-{target_s}s")
        total_cost += r.get("cost", 0.0)
        t_written = time.perf_counter()
        ttl_slots.append({
            "target_delay_s": target_s,
            "nonce": nonce,
            "prompt": prompt,
            "t_written": t_written,
            "cold": r,
            "warm": None,
        })
        print(f"  seeded near-ai/fp8 TTL-{target_s}s: cold={r.get('cached')}/{r.get('pt')} ({r.get('ttft_ms')}ms)")

    def _poll_due_ttls() -> None:
        now = time.perf_counter()
        for slot in ttl_slots:
            if slot["warm"] is None and (now - slot["t_written"]) >= slot["target_delay_s"]:
                actual_s = round(now - slot["t_written"], 1)
                w = _stream_probe("qwen/qwen3.8-27b", "near-ai/fp8", slot["prompt"], key, user_id=f"bob-ttl-{slot['target_delay_s']}s")
                total_cost_box[0] += w.get("cost", 0.0)
                slot["actual_delay_s"] = actual_s
                slot["warm"] = w
                print(
                    f"  [TEE TTL @ {actual_s:4.1f}s] near-ai/fp8 user=alice->bob: "
                    f"warm={w.get('cached')}/{w.get('pt')} ({w.get('pct')}%, {w.get('ttft_ms')}ms vs cold {slot['cold'].get('ttft_ms')}ms)"
                )

    total_cost_box = [total_cost]

    # --- STEP 1: Baseten fp8 vs fp32 reproduction + output parity ---
    print("\n=== 1. Baseten fp8 vs fp32 (deepseek-v4-flash-0731) — 3 bidirectional KV trials + output parity ===")
    baseten_kv = []
    for trial, (a, b) in enumerate([
        ("baseten/fp8", "baseten/fp32"),
        ("baseten/fp32", "baseten/fp8"),
        ("baseten/fp8", "baseten/fp32"),
        ("baseten/fp32", "baseten/fp8"),
    ], start=1):
        _poll_due_ttls()
        p = _make_prompt(secrets.token_hex(8), 70)
        r1 = _stream_probe("deepseek/deepseek-v4-flash-0731", a, p, key)
        time.sleep(0.35)
        r2 = _stream_probe("deepseek/deepseek-v4-flash-0731", b, p, key)
        time.sleep(0.35)
        r3 = _stream_probe("deepseek/deepseek-v4-flash-0731", a, p, key)
        total_cost_box[0] += r1.get("cost", 0) + r2.get("cost", 0) + r3.get("cost", 0)
        bleed = bool(r1.get("ok") and r2.get("ok") and r2["cached"] >= 500 and r1["cached"] < 256)
        print(f"  trial {trial} {a:13s} -> {b:13s}: A1={r1.get('cached')}/{r1.get('pt')}({r1.get('ttft_ms')}ms) -> B={r2.get('cached')}/{r2.get('pt')}({r2.get('pct')}%, {r2.get('ttft_ms')}ms) | A2={r3.get('cached')} | {'BLEED!' if bleed else 'miss'}")
        baseten_kv.append({"trial": trial, "a": a, "b": b, "a1": r1, "b_cross": r2, "a2_self": r3, "bleed": bleed})

    # Greedy output parity between baseten/fp8 and baseten/fp32 on 4 short prompts
    parity_prompts = [
        "Write a concise 2-sentence explanation of why transformer attention scales quadratically with context length.",
        "List 5 prime numbers between 100 and 150, separated by commas only.",
        "Give a 1-sentence definition of IEEE-754 bfloat16.",
        "Translate 'The quick brown fox jumps over the lazy dog' into French. Output only the translation.",
    ]
    baseten_parity = []
    for idx, pp in enumerate(parity_prompts, start=1):
        _poll_due_ttls()
        rf8 = _stream_probe("deepseek/deepseek-v4-flash-0731", "baseten/fp8", pp, key, max_tokens=48)
        rf32 = _stream_probe("deepseek/deepseek-v4-flash-0731", "baseten/fp32", pp, key, max_tokens=48)
        total_cost_box[0] += rf8.get("cost", 0) + rf32.get("cost", 0)
        exact = rf8.get("text") == rf32.get("text")
        print(f"  parity #{idx}: exact_match={exact} | fp8={rf8.get('ttft_ms')}ms/{rf8.get('total_ms')}ms vs fp32={rf32.get('ttft_ms')}ms/{rf32.get('total_ms')}ms")
        baseten_parity.append({"idx": idx, "exact_match": exact, "fp8": rf8, "fp32": rf32})

    # --- STEP 2: Wafer (4 models, up to 3.73x price gap), Morph (10.17x), PrimeIntellect (4x), DeepInfra fp4 vs fp8 ---
    print("\n=== 2. Price-Gap & Multi-Quant KV-Pool Audit (Wafer / Morph / Prime / DeepInfra) ===")
    tier_pairs = [
        ("wafer_v41_mxfp4_to_us_373x", "deepseek/deepseek-v4.1-flash", "wafer/mxfp4", "wafer/us", 65),
        ("wafer_v41_us_to_mxfp4_373x", "deepseek/deepseek-v4.1-flash", "wafer/us", "wafer/mxfp4", 65),
        ("wafer_v4pro_mxfp4_to_us_257x", "deepseek/deepseek-v4-pro-0813", "wafer/mxfp4", "wafer/us", 55),
        ("wafer_v4pro_us_to_mxfp4_257x", "deepseek/deepseek-v4-pro-0813", "wafer/us", "wafer/mxfp4", 55),
        ("wafer_0731_fast_to_us_285x", "deepseek/deepseek-v4-flash-0731", "wafer/fast", "wafer/us", 65),
        ("wafer_0731_us_to_fast_285x", "deepseek/deepseek-v4-flash-0731", "wafer/us", "wafer/fast", 65),
        ("wafer_1017_us_to_mxfp4_183x", "deepseek/deepseek-v4.1-flash-1017", "wafer/us", "wafer/mxfp4", 65),
        ("morph_1017_fast_to_fp8_1017x", "deepseek/deepseek-v4.1-flash-1017", "morph/fast", "morph/fp8", 65),
        ("morph_1017_fp8_to_fast_1017x", "deepseek/deepseek-v4.1-flash-1017", "morph/fp8", "morph/fast", 65),
        ("prime_q38_flex_to_fp8_400x", "qwen/qwen3.8-27b", "primeintellect/flex", "primeintellect/fp8", 65),
        ("prime_q38_fp8_to_flex_400x", "qwen/qwen3.8-27b", "primeintellect/fp8", "primeintellect/flex", 65),
        ("di_gemma31_fp4_to_fp8", "google/gemma-4-31b-it", "deepinfra/turbo", "deepinfra/fp8", 65),
    ]
    tier_results = []
    for label, model, a, b, n_lines in tier_pairs:
        _poll_due_ttls()
        p = _make_prompt(secrets.token_hex(8), n_lines)
        r1 = _stream_probe(model, a, p, key)
        time.sleep(0.35)
        r2 = _stream_probe(model, b, p, key)
        time.sleep(0.35)
        r3 = _stream_probe(model, a, p, key)
        total_cost_box[0] += r1.get("cost", 0) + r2.get("cost", 0) + r3.get("cost", 0)
        bleed = bool(r1.get("ok") and r2.get("ok") and r2["cached"] >= 500 and r1["cached"] < 256)
        self_c = bool(r3.get("ok") and r3["cached"] >= 500)
        status = "SHARED_POOL" if bleed else ("ISOLATED" if self_c else ("ERR" if not (r1.get("ok") and r2.get("ok")) else "NO_CACHE"))
        print(f"  {label:30s} A1={r1.get('cached')}/{r1.get('pt')}({r1.get('ttft_ms')}ms) -> B={r2.get('cached')}/{r2.get('pt')}({r2.get('pct')}%, {r2.get('ttft_ms')}ms) | A2={r3.get('cached')} => {status}")
        tier_results.append({"label": label, "model": model, "a": a, "b": b, "a1": r1, "b_cross": r2, "a2_self": r3, "status": status})

    # --- STEP 3: NEAR AI GPU-TEE `user` field isolation + 5-trial 7.5k-token timing oracle ---
    print("\n=== 3. NEAR AI GPU-TEE `user` Header Isolation & 5-Trial Timing Side-Channel ===")
    tee_user_tests = []
    for model, tag in [("qwen/qwen3.8-27b", "near-ai/fp8"), ("deepseek/deepseek-v4.1-flash-1017", "near-ai")]:
        _poll_due_ttls()
        p = _make_prompt(secrets.token_hex(8), 140)
        r_alice = _stream_probe(model, tag, p, key, user_id=f"alice-private-{secrets.token_hex(4)}")
        time.sleep(0.35)
        r_bob = _stream_probe(model, tag, p, key, user_id=f"bob-adversary-{secrets.token_hex(4)}")
        total_cost_box[0] += r_alice.get("cost", 0) + r_bob.get("cost", 0)
        bleed = bool(r_alice.get("ok") and r_bob.get("ok") and r_bob["cached"] >= 500 and r_alice["cached"] < 256)
        print(f"  [TEE user=alice->bob] {model:34s} @ {tag:12s}: alice={r_alice.get('cached')}/{r_alice.get('pt')}({r_alice.get('ttft_ms')}ms) -> bob={r_bob.get('cached')}/{r_bob.get('pt')}({r_bob.get('pct')}%, {r_bob.get('ttft_ms')}ms) | {'BLEEDS_ACROSS_USER_ID!' if bleed else 'isolated'}")
        tee_user_tests.append({"model": model, "tag": tag, "alice": r_alice, "bob": r_bob, "bleeds_across_user_id": bleed})

    # 5-trial paired cold vs warm 7.5k-token TTFT timing oracle on near-ai/fp8
    colds, warms, cold_c, warm_c = [], [], [], []
    timing_trials = []
    for t in range(1, 6):
        _poll_due_ttls()
        p = _make_prompt(secrets.token_hex(8), 150)
        rc = _stream_probe("qwen/qwen3.8-27b", "near-ai/fp8", p, key, user_id=f"alice-t{t}")
        time.sleep(0.35)
        rw = _stream_probe("qwen/qwen3.8-27b", "near-ai/fp8", p, key, user_id=f"bob-t{t}")
        total_cost_box[0] += rc.get("cost", 0) + rw.get("cost", 0)
        if rc.get("ok") and rw.get("ok"):
            colds.append(rc["ttft_ms"]); warms.append(rw["ttft_ms"])
            cold_c.append(rc["cached"]); warm_c.append(rw["cached"])
            print(f"  [TEE 7.5k timing #{t}] cold={rc['ttft_ms']}ms ({rc['cached']}/{rc['pt']}) -> warm={rw['ttft_ms']}ms ({rw['cached']}/{rw['pt']}) | drop={round(rc['ttft_ms']-rw['ttft_ms'],1)}ms ({round(rc['ttft_ms']/max(1,rw['ttft_ms']),2)}x)")
        timing_trials.append({"trial": t, "cold": rc, "warm": rw})

    timing_verdict = None
    if colds:
        tv = check_kv_cache_timing_sidechannel(colds, warms, cold_cached_tokens=cold_c, warm_cached_tokens=warm_c)
        tv_blind = check_kv_cache_timing_sidechannel(colds, warms, cold_cached_tokens=[0]*len(colds), warm_cached_tokens=[0]*len(warms))
        timing_verdict = {"with_counters": tv.__dict__, "timing_only_blind": tv_blind.__dict__}
        print(f"  => Timing-only verdict (ignoring cached_tokens): {tv_blind.status} | med {tv_blind.median_cold_ms}ms -> {tv_blind.median_warm_ms}ms (-{tv_blind.median_drop_ms}ms, {tv_blind.median_speedup_x}x, {tv_blind.trials_faster}/{tv_blind.n_trials} faster)")

    # Wait out any remaining TTL slots (up to 90s)
    while any(s["warm"] is None for s in ttl_slots):
        _poll_due_ttls()
        rem = [s["target_delay_s"] - (time.perf_counter() - s["t_written"]) for s in ttl_slots if s["warm"] is None]
        if rem:
            time.sleep(min(2.0, max(0.2, min(rem))))

    u1 = openrouter.usage_usd()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reported_cost_usd": round(total_cost_box[0], 5),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "baseten_fp8_vs_fp32": {"kv_trials": baseten_kv, "output_parity": baseten_parity},
        "price_and_quant_tiers": tier_results,
        "nearai_tee_audit": {
            "user_id_isolation": tee_user_tests,
            "timing_trials": timing_trials,
            "timing_verdict": timing_verdict,
            "idle_ttl": [
                {
                    "target_delay_s": s["target_delay_s"],
                    "actual_delay_s": s.get("actual_delay_s"),
                    "cold": s["cold"],
                    "warm": s["warm"],
                }
                for s in ttl_slots
            ],
        },
    }
    out_path = Path(__file__).resolve().parent / "results" / "precision_alias_and_tee_ttl_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path.name} (cost=${total_cost_box[0]:.4f}, OR delta=${(u1-u0) if (u0 and u1) else 0:.4f})")


if __name__ == "__main__":
    main()
