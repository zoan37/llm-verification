"""Partial-UTF-8 Emoji & Multi-Byte Logprob Integrity Audit.

Tests all logprob-capable OpenRouter endpoints across 5 models on a dense 4-byte emoji +
CJK + math-symbol generation task (`logprobs=True, top_logprobs=20`) to measure:
  1. UTF-8 Byte-Stream Reassembly Fidelity: concatenating `step.bytes` across all `logprobs.content`
     steps and decoding as strict UTF-8 — catches byte-array truncation, null `bytes`, or mojibake!
  2. Withheld / Null Logprob Rate on Partial-UTF-8 Byte Tokens (directly validating the empirical
     `<= 2%` withheld-position bound used in cooperative verification!).
  3. U+FFFD (`\ufffd`) Replacement-Character Leakage in `message.content` (broken streaming/detokenizer).

Usage:
    python experiments/utf8_emoji_logprob_audit.py --budget-usd 0.20
"""

from __future__ import annotations

import argparse
import datetime as dt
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
    "openai/gpt-oss-120b",
    "meta-llama/llama-3.3-70b-instruct",
    "google/gemma-4-26b-a4b-it",
]

EMOJI_PROMPT = "Copy this exact line verbatim with no extra words: 🚀🔥🧠🦄✨🎯 日本語 ∑∞≠"


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    body = {
        "model": model,
        "messages": [{"role": "user", "content": EMOJI_PROMPT}],
        "temperature": 0,
        "max_tokens": 48 if "gpt-oss" not in model else 160,
        "logprobs": True,
        "top_logprobs": 20,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
    elif "gemma" not in model and "llama" not in model:
        body["reasoning"] = {"enabled": False}

    r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(2.5)
        r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r:
        return {"model": model, "tag": tag, "error": r["error"]}

    ch = openrouter.first_choice(r)
    txt = ((ch.get("message") or {}).get("content") or "")
    steps = ((ch.get("logprobs") or {}).get("content") or [])
    cost = (r.get("usage") or {}).get("cost") or 0.0
    with spend_lock:
        spend[0] += cost

    if not steps:
        return {"model": model, "tag": tag, "no_logprobs": True, "cost": round(cost, 6)}

    n_steps = len(steps)
    missing_lp = sum(1 for s in steps if s.get("logprob") is None or not math.isfinite(float(s["logprob"])))
    missing_tops = sum(1 for s in steps if not (s.get("top_logprobs") or []))
    missing_bytes = sum(1 for s in steps if s.get("bytes") is None)
    partial_utf8_tokens = sum(1 for s in steps if "\ufffd" in str(s.get("token") or ""))
    content_has_fffd = "\ufffd" in txt

    all_bytes = bytearray()
    bytes_ok = True
    for s in steps:
        b = s.get("bytes")
        if isinstance(b, list):
            try:
                all_bytes.extend(int(x) & 0xFF for x in b)
            except Exception:
                bytes_ok = False
        else:
            bytes_ok = False

    decoded_utf8 = None
    utf8_valid = False
    if bytes_ok and all_bytes:
        try:
            decoded_utf8 = bytes(all_bytes).decode("utf-8", errors="strict")
            utf8_valid = True
        except UnicodeDecodeError:
            decoded_utf8 = bytes(all_bytes).decode("utf-8", errors="replace")
            utf8_valid = False

    exact_text_match = bool(utf8_valid and decoded_utf8 is not None and decoded_utf8.strip() == txt.strip())
    # Check if emojis survived in content
    emojis_intact = all(em in txt for em in ("🚀", "🔥", "🧠", "🦄"))

    flags = []
    if content_has_fffd:
        flags.append("CONTENT_MOJIBAKE_FFFD")
    if missing_lp:
        flags.append(f"MISSING_LP({missing_lp}/{n_steps})")
    if missing_tops:
        flags.append(f"MISSING_TOPS({missing_tops}/{n_steps})")
    if missing_bytes:
        flags.append(f"MISSING_BYTES({missing_bytes}/{n_steps})")
    elif not utf8_valid:
        flags.append("INVALID_UTF8_BYTES_STREAM")
    elif not exact_text_match and "gpt-oss" not in model:
        flags.append("BYTES_VS_CONTENT_MISMATCH")
    if not emojis_intact:
        flags.append("EMOJIS_CORRUPTED")

    print(
        f"  [{model.split('/')[1]:22s}] {tag:26s} steps={n_steps:2d} partial_tok={partial_utf8_tokens:2d} "
        f"utf8={utf8_valid} flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "n_steps": n_steps,
        "partial_utf8_tokens": partial_utf8_tokens,
        "missing_lp": missing_lp,
        "missing_tops": missing_tops,
        "missing_bytes": missing_bytes,
        "utf8_valid": utf8_valid,
        "exact_text_match": exact_text_match,
        "content_has_fffd": content_has_fffd,
        "emojis_intact": emojis_intact,
        "content_preview": txt[:80],
        "decoded_preview": (decoded_utf8 or "")[:80],
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    spend_lock = threading.Lock()
    spend = [0.0]
    tasks = []
    for m in MODELS:
        eps = openrouter.endpoints(m)
        lp_eps = [ep for ep in eps if "logprobs" in (ep.get("supported_parameters") or [])]
        print(f"{m}: {len(lp_eps)}/{len(eps)} advertise logprobs", flush=True)
        for ep in lp_eps:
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
    out_path = Path(__file__).resolve().parent / "results" / "utf8_emoji_logprob_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
