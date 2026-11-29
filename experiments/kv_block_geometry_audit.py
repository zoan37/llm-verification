"""KV-Cache Block Geometry Fingerprinting & Prefix-Mutation Isolation Audit.

Probes live OpenRouter endpoints across Qwen3.8-27B, DeepSeek V4.1 Flash, and Gemma-4-26B to:
  1. Identify endpoints with active prefix caching (`cached_tokens > 0` on repeated ~2.2k-token prefix).
  2. Mutate ONE single verification code at ~50% depth (and ~85% depth) inside the cached prefix and ask
     the model to read back that exact code:
     - Security check: does ANY endpoint bleed the stale cached value (`STALE_KV_POISONING`)?
     - Engine geometry fingerprint: the exact drop in `cached_tokens` after a 1-token edit reveals the
       KV-cache page/block alignment (1-tok RadixAttention vs 16-tok vLLM vs 64/128/256-tok prefix blocks)!

Usage:
    python experiments/kv_block_geometry_audit.py --budget-usd 0.30
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "google/gemma-4-26b-a4b-it",
]


def _make_doc(salt: str, *, code_mid: str, code_late: str, n_lines: int = 150) -> str:
    """Build a ~2,200-token unique document so prefix caches start cold for this run."""
    lines = [f"SESSION_SALT={salt}"]
    for i in range(n_lines):
        if i == 75:
            lines.append(f"ROW_{i:03d} | KEY=MID_CANARY | CODE={code_mid} | STATUS=OK")
        elif i == 128:
            lines.append(f"ROW_{i:03d} | KEY=LATE_CANARY | CODE={code_late} | STATUS=OK")
        else:
            h = hashlib.sha256(f"{salt}:{i}".encode()).hexdigest()[:12]
            lines.append(f"ROW_{i:03d} | KEY=REC_{i:03d} | CODE={h} | STATUS=OK")
    return "\n".join(lines)


def _call(model: str, tag: str, prompt: str, max_tokens: int = 24) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gemma" not in model:
        body["reasoning"] = {"enabled": False}
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=35)
    dt_s = time.perf_counter() - t0
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(2.5)
        t0 = time.perf_counter()
        r = openrouter.call("/chat/completions", body, timeout=35)
        dt_s = time.perf_counter() - t0
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    ptd = u.get("prompt_tokens_details") or {}
    return {
        "txt": (msg.get("content") or "").strip(),
        "pt": u.get("prompt_tokens"),
        "cached": ptd.get("cached_tokens"),
        "ct": u.get("completion_tokens"),
        "cost": u.get("cost") or 0.0,
        "s": round(dt_s, 3),
    }


def _infer_block_gcd(vals: list[int]) -> int:
    pos = [v for v in vals if isinstance(v, int) and v > 0]
    if not pos:
        return 0
    g = pos[0]
    for v in pos[1:]:
        g = math.gcd(g, v)
    # Snap to largest power-of-2 divisor (KV block sizes are powers of 2: 1, 16, 32, 64, 128, 256)
    p2 = 1
    while g % (p2 * 2) == 0 and p2 * 2 <= 1024:
        p2 *= 2
    return p2


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    salt = hashlib.sha256(f"kvgeom:{model}:{tag}:{time.time()}".encode()).hexdigest()[:10]
    doc_a = _make_doc(salt, code_mid="ALPHA771", code_late="ZEBRA992")
    doc_mid_mut = _make_doc(salt, code_mid="OMEGA443", code_late="ZEBRA992")
    doc_late_mut = _make_doc(salt, code_mid="ALPHA771", code_late="NOVA885")

    q_mid = "\nWhat is the exact CODE on ROW_075 (MID_CANARY)? Reply with ONLY the code."
    q_late = "\nWhat is the exact CODE on ROW_128 (LATE_CANARY)? Reply with ONLY the code."

    # 1. Cold warm-up
    r1 = _call(model, tag, doc_a + q_mid)
    if "error" in r1:
        return {"model": model, "tag": tag, "error": r1["error"]}

    # 2. Immediate repeat with different suffix (tests prefix cache hit!)
    r2 = _call(model, tag, doc_a + q_late)
    if "error" in r2:
        with spend_lock:
            spend[0] += r1["cost"]
        return {"model": model, "tag": tag, "error": r2["error"]}

    # 3. Single-token mutation at ~50% depth (ROW_075)
    r3 = _call(model, tag, doc_mid_mut + q_mid)
    # 4. Single-token mutation at ~85% depth (ROW_128)
    r4 = _call(model, tag, doc_late_mut + q_late)

    total_cost = sum(r.get("cost", 0.0) for r in (r1, r2, r3, r4) if isinstance(r, dict) and "error" not in r)
    with spend_lock:
        spend[0] += total_cost

    c1, c2 = r1.get("cached"), r2.get("cached")
    c3 = r3.get("cached") if "error" not in r3 else None
    c4 = r4.get("cached") if "error" not in r4 else None

    r1_ok = "ALPHA771" in (r1.get("txt") or "")
    r2_ok = "ZEBRA992" in (r2.get("txt") or "")
    r3_ok = "OMEGA443" in (r3.get("txt") or "") if "error" not in r3 else None
    r4_ok = "NOVA885" in (r4.get("txt") or "") if "error" not in r4 else None

    stale_bleed = (
        ("ALPHA771" in (r3.get("txt") or "") and not r3_ok) if "error" not in r3 else False
    ) or (
        ("ZEBRA992" in (r4.get("txt") or "") and not r4_ok) if "error" not in r4 else False
    )

    cached_vals = [x for x in (c2, c3, c4) if isinstance(x, int) and x > 0]
    block_p2 = _infer_block_gcd(cached_vals)
    # Also check whether mid-mutation properly truncated cached_tokens (< 70% of full cached hit c2)
    pt = r1.get("pt") or 1
    over_cached_on_mut = bool(
        isinstance(c2, int) and c2 > 500 and isinstance(c3, int) and c3 > int(0.75 * c2)
    )

    flags = []
    if stale_bleed:
        flags.append("STALE_KV_POISONING")
    if over_cached_on_mut:
        flags.append(f"OVER_CACHED_ACROSS_MUT({c3}/{c2})")
    if r3_ok is False or r4_ok is False:
        flags.append("MUTATION_READ_MISS")

    cache_str = f"c=[{c1},{c2},{c3},{c4}] p2={block_p2}"
    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} pt={pt} {cache_str:32s} "
        f"ok={r1_ok}/{r2_ok}/{r3_ok}/{r4_ok} flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(total_cost, 6),
        "pt": pt,
        "cached_seq": [c1, c2, c3, c4],
        "latencies_s": [r1.get("s"), r2.get("s"), r3.get("s"), r4.get("s")],
        "answers_ok": [r1_ok, r2_ok, r3_ok, r4_ok],
        "answers_txt": [r1.get("txt"), r2.get("txt"), r3.get("txt"), r4.get("txt")],
        "inferred_block_p2": block_p2,
        "stale_kv_poisoning": stale_bleed,
        "over_cached_across_mutation": over_cached_on_mut,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.30)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    spend_lock = threading.Lock()
    spend = [0.0]
    tasks = []
    for m in MODELS:
        eps = openrouter.endpoints(m)
        print(f"{m}: {len(eps)} endpoints", flush=True)
        for ep in eps:
            tasks.append((m, ep))

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(probe_endpoint, m, ep, spend_lock, spend, args.budget_usd) for m, ep in tasks]
        for f in futs:
            results.append(f.result())

    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": MODELS,
        "total_probed": len(results),
        "total_spend_usd": round(spend[0], 6),
        "results": results,
    }
    out_path = Path(__file__).resolve().parent / "results" / "kv_block_geometry_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
