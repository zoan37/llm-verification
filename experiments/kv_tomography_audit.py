"""KV-Cache Tomography: Live TTL Half-Life & Memory-Hierarchy X-Ray.

Measures each provider's real KV-cache retention curve and memory-hierarchy latency
purely from black-box streaming API calls:
  - Sends a unique, brand-new ~16,000-token non-repeating prefix at t = 0s (COLD)
  - Re-probes the exact same prefix (differing only in the final 8-token question)
    at t = +3s, +20s, +60s, and +180s using SSE streaming to measure true TTFT!

Exposes:
  1. Exact cold-prefill TTFT vs. hot-VRAM cache-hit TTFT (prefill speedup factor).
  2. KV-cache eviction half-life / TTL (<20s, <60s, <180s, or >180s retention!).
  3. Multi-tier KV offload signatures (e.g., GPU VRAM -> CPU DRAM / NVMe tier where
     `cached_tokens` remains ~100% at +60s/+180s while TTFT steps up cleanly!).
  4. Real dollar savings vs. reported `cached_tokens` across the retention curve.

Usage:
    python experiments/kv_tomography_audit.py --budget-usd 0.45
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

TARGETS = [
    ("deepseek/deepseek-v4.1-flash", "baseten"),
    ("deepseek/deepseek-v4.1-flash", "baseten/us"),
    ("deepseek/deepseek-v4.1-flash", "fireworks"),
    ("deepseek/deepseek-v4.1-flash", "fireworks/us"),
    ("deepseek/deepseek-v4.1-flash", "together"),
    ("deepseek/deepseek-v4.1-flash", "together/us"),
    ("deepseek/deepseek-v4.1-flash", "coreweave/fp8"),
    ("deepseek/deepseek-v4.1-flash", "deepinfra/fp8"),
    ("deepseek/deepseek-v4.1-flash", "parasail/fast"),
    ("deepseek/deepseek-v4.1-flash", "nebius/fp8"),
    ("deepseek/deepseek-v4.1-flash", "wafer/mxfp4"),
    ("deepseek/deepseek-v4.1-flash", "alibaba"),
    ("deepseek/deepseek-v4.1-flash", "google-vertex/global"),
    ("deepseek/deepseek-v4.1-flash", "cohere/fp8"),
    ("qwen/qwen3.8-27b", "deepinfra/fp8"),
    ("qwen/qwen3.8-27b", "coreweave/fp8"),
    ("qwen/qwen3.8-27b", "nebius/fp4"),
    ("qwen/qwen3.8-27b", "alibaba"),
]

# Probe schedule in seconds after completion of t=0 cold call
DELAYS_S = [0, 3, 20, 60, 180]


def make_unique_corpus(seed_str: str, target_words: int = 10500) -> str:
    """Build a unique ~16k-token non-repeating synthetic engineering telemetry log."""
    rng = random.Random(seed_str)
    subsystems = ["scheduler", "kv_pager", "router", "nccl_ring", "tokenizer", "fp8_gemm", "rdma_tx", "healthd"]
    regions = ["us-east", "us-west", "eu-central", "ap-north"]
    lines = [
        f"# SYNTHETIC ARCHIVE RUN_ID={seed_str} (unique non-repeating telemetry stream)",
        "You will receive a short verification code request at the very end.",
    ]
    words = 20
    idx = 1
    while words < target_words:
        sub = rng.choice(subsystems)
        reg = rng.choice(regions)
        h = f"{rng.randrange(16**8):08x}"
        lat = rng.randint(12, 980)
        q = rng.randint(1, 256)
        mem = rng.randint(1200, 79000)
        line = (
            f"2026-11-28T{idx%24:02d}:{idx%60:02d}:{(idx*7)%60:02d}Z "
            f"seq={idx:05d} reg={reg} sub={sub} trace={h} "
            f"lat_us={lat} queue={q} hbm_mb={mem} status=nominal"
        )
        lines.append(line)
        words += 11
        idx += 1
    return "\n".join(lines)


def stream_call(model: str, tag: str, prefix: str, suffix_code: str) -> dict:
    """Send a streaming chat completion and measure exact TTFT, cached_tokens, and cost."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prefix},
            {"role": "user", "content": f"Reply with ONLY this exact code: {suffix_code}"},
        ],
        "temperature": 0,
        "max_tokens": 16,
        "stream": True,
        "stream_options": {"include_usage": True},
        "usage": {"include": True},
        "reasoning": {"enabled": False},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    headers = {
        "Authorization": f"Bearer {openrouter._key()}",
        "Content-Type": "application/json",
        "X-Title": "llm-verification kv-tomography",
    }
    req = urllib.request.Request(
        openrouter.API + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = []
    usage = {}
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except Exception:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                chs = ev.get("choices") or []
                if chs and isinstance(chs[0], dict):
                    delta = chs[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning") or ""
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        chunks.append(piece)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    except urllib.error.HTTPError as e:
        return {
            "error": {"status": e.code, "body": openrouter.redact(e.read().decode(errors="replace"))[:300]},
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    except Exception as e:
        return {"error": {"status": None, "body": repr(e)[:200]}, "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    pt = usage.get("prompt_tokens")
    ptd = usage.get("prompt_tokens_details") or {}
    cached = ptd.get("cached_tokens", 0) or 0
    cache_frac = round(cached / pt, 4) if (isinstance(pt, int) and pt > 0) else 0.0
    return {
        "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
        "total_ms": total_ms,
        "pt": pt,
        "cached": cached,
        "cache_frac": cache_frac,
        "cost": usage.get("cost"),
        "txt": "".join(chunks).strip()[:40],
    }


def probe_target(model: str, tag: str, run_salt: str, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    seed = f"{run_salt}_{model}_{tag}"
    prefix = make_unique_corpus(seed, target_words=10000)

    steps = []
    costs = []
    t_cold_end = None

    for idx, target_delay in enumerate(DELAYS_S):
        with spend_lock:
            if spend[0] >= budget:
                steps.append({"delay_s": target_delay, "skipped": "budget"})
                break
        if idx > 0 and t_cold_end is not None:
            wait = (t_cold_end + target_delay) - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        actual_elapsed = 0.0 if idx == 0 else round(time.monotonic() - t_cold_end, 1)
        res = stream_call(model, tag, prefix, f"TOMO_{idx}_T{target_delay}")
        if idx == 0:
            t_cold_end = time.monotonic()
        if isinstance(res.get("cost"), (int, float)):
            costs.append(res["cost"])
            with spend_lock:
                spend[0] += res["cost"]
        res["target_delay_s"] = target_delay
        res["actual_delay_s"] = actual_elapsed
        steps.append(res)
        if idx == 0 and "error" in res:
            print(f"  [{model.split('/')[-1]:16s}] {tag:22s} COLD ERR: {res['error'].get('status')}", flush=True)
            break

    # Summarize curve
    summary_parts = []
    for s in steps:
        if "error" in s:
            summary_parts.append(f"t{s['target_delay_s']}=ERR({s['error'].get('status')})")
        elif "skipped" in s:
            summary_parts.append(f"t{s['target_delay_s']}=SKIP")
        else:
            summary_parts.append(f"t{s['target_delay_s']}={int(s['ttft_ms'])}ms/{int(s['cache_frac']*100)}%")

    # Classify retention & tiering
    cold_ms = steps[0].get("ttft_ms") if (steps and "error" not in steps[0]) else None
    hot_ms = steps[1].get("ttft_ms") if (len(steps) > 1 and "error" not in steps[1]) else None
    speedup = round(cold_ms / hot_ms, 2) if (cold_ms and hot_ms and hot_ms > 0) else None
    max_survived_s = None
    for s in steps[1:]:
        if "error" not in s and "skipped" not in s:
            if s.get("cache_frac", 0) >= 0.50 or (cold_ms and s.get("ttft_ms", 99999) < cold_ms * 0.55):
                max_survived_s = s["target_delay_s"]

    print(
        f"  [{model.split('/')[-1]:16s}] {tag:22s} speedup={str(speedup):>5s}x ttl>={str(max_survived_s):>4s}s | "
        + "  ".join(summary_parts),
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "cold_ttft_ms": cold_ms,
        "hot_ttft_ms": hot_ms,
        "speedup_x": speedup,
        "max_survived_s": max_survived_s,
        "cost_usd": round(sum(costs), 6),
        "steps": steps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.50)
    ap.add_argument("--out", default="experiments/results/kv_tomography_audit.json")
    args = ap.parse_args()

    t0 = time.time()
    u0 = openrouter.usage_usd()
    run_salt = f"kvtomo_{int(t0)}"
    spend_lock = threading.Lock()
    spend = [0.0]

    print(f"Launching KV-Cache Tomography across {len(TARGETS)} endpoints in parallel (schedule={DELAYS_S}s)...", flush=True)
    with ThreadPoolExecutor(max_workers=len(TARGETS)) as ex:
        results = list(ex.map(lambda mt: probe_target(mt[0], mt[1], run_salt, spend_lock, spend, args.budget_usd), TARGETS))

    u1 = openrouter.usage_usd()
    payload = {
        "measured_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schedule_s": DELAYS_S,
        "elapsed_s": round(time.time() - t0, 1),
        "spend_reported_usd": round(spend[0], 5),
        "spend_key_delta_usd": round(u1 - u0, 5),
        "targets": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"\nSaved {out} in {payload['elapsed_s']}s | spend=${payload['spend_reported_usd']:.4f} (key delta=${payload['spend_key_delta_usd']:.4f})")


if __name__ == "__main__":
    main()
