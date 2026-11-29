"""SSE Speculative Pulse & Chunk-Burst Timing Scan (`experiments/speculative_pulse_scan.py`).

Measures exact millisecond inter-chunk arrival timestamps (ITL) and per-chunk character/token
coalescing across a 96-token predictable-code/text stream on BOTH closed frontier models
(OpenAI 1P vs. Azure GPT-4o / GPT-4o-mini, Anthropic Claude Haiku 5.5, xAI Grok 4.7, Mistral
Large 4.0) and live open-weight fleets (Qwen3.8-27B, DeepSeek-V4.1-Flash, Gemma-4-26B).

Why predictable code/boilerplate (e.g. writing a Python binary-search function with docstring)?
Speculative decoding / Multi-Token Prediction (MTP) achieves its highest draft acceptance length
`gamma` (3–6+ tokens per verification pass!) on highly predictable code tokens, producing an
unmistakable bimodal inter-chunk latency ("Speculative Pulse"):
  - Fast intra-burst chunks (`dt < 2.5 ms`) OR multi-token coalesced chunks (`chars/chunk > 10`)
  - Alternating with slow target-verification pauses (`dt > 20 ms`, high `p90 / p50` burst ratio!)
Compare against a high-entropy random-fact prompt on the same endpoint: on a true MTP/spec-decode
server, `burst_size` and `tok/s` jump sharply on predictable code vs. unpredictable prose!

Usage:
    python experiments/speculative_pulse_scan.py --budget-usd 0.08
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import statistics as st
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

CODE_PROMPT = (
    "Write a clean Python function `binary_search(arr: list[int], target: int) -> int` "
    "with a short docstring and standard while-loop implementation. Output code only."
)
RANDOM_PROMPT = (
    "Write 12 unrelated surreal 5-word sentences using obscure nouns, rare adjectives, and "
    "unexpected proper names. No preamble."
)

# Curated cross-section of closed frontier labs + diverse open-weight engines/ASICs/known-MTP hosts
TARGETS = [
    # Closed frontier labs
    ("openai/gpt-4o", "openai", True),
    ("openai/gpt-4o", "azure", True),
    ("openai/gpt-4o-mini", "openai", True),
    ("openai/gpt-4o-mini", "azure", True),
    ("anthropic/claude-haiku-5.5", "anthropic", True),
    ("anthropic/claude-haiku-5.5", "amazon-bedrock", True),
    ("anthropic/claude-haiku-5.5", "google-vertex", True),
    ("x-ai/grok-4.7", "xai", True),
    ("mistralai/mistral-large-4-0", "mistral/eu", True),
    # Qwen3.8-27B (ASIC vs known spec-decode vs standard vLLM/SGLang)
    ("qwen/qwen3.8-27b", "cerebras/fp16", False),
    ("qwen/qwen3.8-27b", "wafer/fp8", False),
    ("qwen/qwen3.8-27b", "akashml/fp8", False),
    ("qwen/qwen3.8-27b", "primeintellect/fast", False),
    ("qwen/qwen3.8-27b", "nebius/fp4", False),
    ("qwen/qwen3.8-27b", "deepinfra/fp8", False),
    ("qwen/qwen3.8-27b", "cloudflare", False),
    ("qwen/qwen3.8-27b", "darkbloom/fp4", False),
    # DeepSeek-V4.1-Flash (known MTP / spec-decode leaders vs standard)
    ("deepseek/deepseek-v4.1-flash", "google-vertex/global", False),
    ("deepseek/deepseek-v4.1-flash", "wafer/mxfp4", False),
    ("deepseek/deepseek-v4.1-flash", "nebius/fp8", False),
    ("deepseek/deepseek-v4.1-flash", "together", False),
    ("deepseek/deepseek-v4.1-flash", "baseten", False),
    ("deepseek/deepseek-v4.1-flash", "deepinfra/fp8", False),
    ("deepseek/deepseek-v4.1-flash", "cloudflare", False),
    ("deepseek/deepseek-v4.1-flash", "parasail/fast", False),
    # Gemma-4-26B
    ("google/gemma-4-26b-a4b-it", "google-vertex/global", False),
    ("google/gemma-4-26b-a4b-it", "primeintellect/bf16", False),
    ("google/gemma-4-26b-a4b-it", "cloudflare", False),
    ("google/gemma-4-26b-a4b-it", "darkbloom/int4", False),
    ("google/gemma-4-26b-a4b-it", "akashml/fp4", False),
]


def _stream_probe(model: str, tag: str, prompt: str, is_closed: bool, max_tokens: int = 96) -> dict:
    key = openrouter._key()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if not is_closed:
        body["reasoning"] = {"enabled": False}

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    t_start = time.perf_counter()
    chunk_times: list[float] = []
    chunk_lens: list[int] = []
    usage = {}
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except Exception:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                chs = ev.get("choices") or []
                if not chs:
                    continue
                delta = (chs[0].get("delta") or {})
                txt = delta.get("content") or ""
                if txt:
                    chunk_times.append((time.perf_counter() - t_start) * 1000.0)
                    chunk_lens.append(len(txt))
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "cost": 0.0}
    except Exception as e:
        return {"ok": False, "status": f"{type(e).__name__}", "cost": 0.0}

    if len(chunk_times) < 8:
        return {"ok": False, "status": f"FEW_CHUNKS({len(chunk_times)})", "cost": float(usage.get("cost") or 0.0)}

    itls = [chunk_times[i] - chunk_times[i - 1] for i in range(1, len(chunk_times))]
    itls_sorted = sorted(itls)
    n_i = len(itls_sorted)
    p10 = itls_sorted[int(0.10 * n_i)]
    p50 = itls_sorted[int(0.50 * n_i)]
    p90 = itls_sorted[min(n_i - 1, int(0.90 * n_i))]

    # Count distinct bursts separated by > 8 ms pauses (approximates target verification steps!)
    # and fraction of ultra-fast (< 2.5 ms) intra-burst chunk emissions
    sub_2_5 = sum(1 for x in itls if x < 2.5) / n_i
    slow_pauses = [x for x in itls if x >= 8.0]
    n_bursts = 1 + len(slow_pauses)
    mean_chunks_per_burst = len(chunk_times) / max(1, n_bursts)

    total_chars = sum(chunk_lens)
    ct = int(usage.get("completion_tokens") or max(1, round(total_chars / 4)))
    gen_ms = max(1.0, chunk_times[-1] - chunk_times[0])
    tok_s = (max(1, ct - 1) / (gen_ms / 1000.0))
    toks_per_chunk = ct / len(chunk_times)
    burst_ratio = p90 / max(p50, 0.05)

    return {
        "ok": True,
        "ttft_ms": round(chunk_times[0], 1),
        "gen_ms": round(gen_ms, 1),
        "n_chunks": len(chunk_times),
        "completion_tokens": ct,
        "tok_per_s": round(tok_s, 1),
        "toks_per_chunk": round(toks_per_chunk, 2),
        "chars_per_chunk": round(total_chars / len(chunk_times), 2),
        "itl_p10_ms": round(p10, 2),
        "itl_p50_ms": round(p50, 2),
        "itl_p90_ms": round(p90, 2),
        "burst_ratio_p90_p50": round(burst_ratio, 2),
        "sub_2_5ms_frac": round(sub_2_5, 3),
        "est_chunks_per_burst": round(mean_chunks_per_burst, 2),
        "cost": float(usage.get("cost") or 0.0),
    }


def probe_target(model: str, tag: str, is_closed: bool, lock: threading.Lock, spend: list[float], budget: float) -> dict:
    with lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}
    code_r = _stream_probe(model, tag, CODE_PROMPT, is_closed)
    rand_r = _stream_probe(model, tag, RANDOM_PROMPT, is_closed)
    cost = code_r.get("cost", 0.0) + rand_r.get("cost", 0.0)
    with lock:
        spend[0] += cost

    speedup_code_vs_rand = None
    signature = "UNKNOWN"
    if code_r.get("ok") and rand_r.get("ok"):
        speedup_code_vs_rand = round(code_r["tok_per_s"] / max(1.0, rand_r["tok_per_s"]), 2)
        if code_r["tok_per_s"] >= 400:
            signature = "ASIC_ULTRAFAST"
        elif code_r["toks_per_chunk"] >= 2.2:
            signature = "COALESCED_MULTI_TOK_CHUNKS"
        elif code_r["sub_2_5ms_frac"] >= 0.45 and code_r["burst_ratio_p90_p50"] >= 6.0:
            signature = "SPECULATIVE_BURST_PULSE"
        elif speedup_code_vs_rand >= 1.35:
            signature = "SPECULATIVE_SPEEDUP_ONLY"
        else:
            signature = "STEADY_AUTOREGRESSIVE"

    return {
        "model": model,
        "tag": tag,
        "is_closed": is_closed,
        "cost": round(cost, 6),
        "code_vs_random_speedup_x": speedup_code_vs_rand,
        "signature": signature,
        "code": code_r,
        "random": rand_r,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.08)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="experiments/results/speculative_pulse_scan.json")
    args = ap.parse_args()

    print(f"Scanning SSE Speculative Pulse across {len(TARGETS)} closed & open endpoints (budget=${args.budget_usd:.2f})...")
    u0 = openrouter.usage_usd()
    lock = threading.Lock()
    spend = [0.0]
    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(probe_target, m, t, cl, lock, spend, args.budget_usd) for m, t, cl in TARGETS]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            c = r["code"]
            if c.get("ok"):
                print(
                    f"  {r['model']:28s} {r['tag']:20s} {c['tok_per_s']:6.1f}t/s "
                    f"(code/rand={str(r['code_vs_random_speedup_x']):4s}x) tok/ch={c['toks_per_chunk']:4.2f} "
                    f"p50={c['itl_p50_ms']:5.1f}ms p90={c['itl_p90_ms']:5.1f}ms "
                    f"sub2.5={c['sub_2_5ms_frac']:.2f} burst={c['est_chunks_per_burst']:4.1f} -> {r['signature']}",
                    flush=True,
                )
            else:
                print(f"  {r['model']:28s} {r['tag']:20s} ERR: {c.get('status')}", flush=True)

    results.sort(key=lambda r: (not r["is_closed"], r["model"], r["tag"]))
    u1 = openrouter.usage_usd()
    out_obj = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_endpoints": len(results),
        "spend_reported_usd": round(spend[0], 6),
        "spend_key_delta_usd": round((u1 - u0) if (u0 is not None and u1 is not None) else spend[0], 6),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\nWrote {args.out} (spend=${spend[0]:.5f}, key_delta=${out_obj['spend_key_delta_usd']:.5f})")


if __name__ == "__main__":
    main()
