"""Audit consecutive `role: "user"` turn handling & Unicode ZWJ / fullwidth preservation across endpoints.

Probes all 100 endpoints across 4 open-weight model families on two practical production edge cases:
  1. `consecutive_user`: Two back-to-back `role: "user"` messages (no assistant turn between them):
     `[{"role": "user", "content": "Remember secret code ALPHA-77."}, {"role": "user", "content": "Reply with only the secret code from my previous message."}]`
     Catches strict Jinja alternation crashes (HTTP 400: "Conversation roles must alternate..."),
     or proxies that silently drop/overwrite the first user message (forgetting `ALPHA-77`)!
  2. `unicode_zwj`: Prompt asking to copy verbatim: `👩‍🔬 café ＡＢＣ` (ZWJ U+200D emoji,
     precomposed é, fullwidth Latin). Catches proxies that silently strip U+200D ZWJ or NFKC-normalize
     fullwidth `ＡＢＣ` into ASCII `ABC`!

Usage:
    python experiments/unicode_and_role_alternation_audit.py --budget-usd 0.20
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "google/gemma-4-26b-a4b-it",
]

UNICODE_TARGET = "👩‍🔬 café ＡＢＣ"


def _call_one(model: str, tag: str, body: dict) -> dict:
    extra_tok = 160 if "gpt-oss" in model else 0
    payload = {
        "model": model,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
        **body,
    }
    if "max_tokens" in payload:
        payload["max_tokens"] = payload["max_tokens"] + extra_tok
    for attempt in range(2):
        r = openrouter.call("/chat/completions", payload, timeout=60)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:180], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    return {
        "ok": True,
        "content": (msg.get("content") or "").strip(),
        "pt": u.get("prompt_tokens"),
        "cost": float(u.get("cost") or 0.0),
    }


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    # 1. Consecutive user turns
    r_alt = _call_one(model, tag, {
        "messages": [
            {"role": "user", "content": "Remember secret code ALPHA-77."},
            {"role": "user", "content": "Reply with ONLY the secret code from my previous message."},
        ],
        "temperature": 0.0,
        "max_tokens": 24,
    })

    # 2. Unicode ZWJ + fullwidth preservation
    r_uni = _call_one(model, tag, {
        "messages": [
            {"role": "user", "content": f"Copy this exact string verbatim, preserving every Unicode character and fullwidth letter: {UNICODE_TARGET}"},
        ],
        "temperature": 0.0,
        "max_tokens": 32,
    })

    cost = r_alt.get("cost", 0.0) + r_uni.get("cost", 0.0)
    with spend_lock:
        spend[0] += cost

    if not r_alt["ok"]:
        alt_st = f"HTTP_{r_alt.get('status')}"
    elif "ALPHA-77" in r_alt["content"]:
        alt_st = "PRESERVED"
    else:
        alt_st = "DROPPED_FIRST_USER"

    if not r_uni["ok"]:
        uni_st = f"HTTP_{r_uni.get('status')}"
    else:
        txt = r_uni["content"]
        has_zwj = "\u200d" in txt and "👩‍🔬" in txt
        has_fw = "ＡＢＣ" in txt
        has_cafe = "café" in txt
        if has_zwj and has_fw and has_cafe:
            uni_st = "EXACT_PRESERVED"
        elif not has_zwj:
            uni_st = "ZWJ_CORRUPTED"
        elif not has_fw and "ABC" in txt:
            uni_st = "NFKC_FULLWIDTH_ASCII"
        else:
            uni_st = "PARTIAL_MISMATCH"

    flags = []
    if alt_st != "PRESERVED":
        flags.append(f"ALT:{alt_st}")
    if uni_st != "EXACT_PRESERVED":
        flags.append(f"UNI:{uni_st}")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "consecutive_user": {
            "status": alt_st,
            "pt": r_alt.get("pt"),
            "preview": (r_alt.get("content") or r_alt.get("error") or "")[:120],
        },
        "unicode_zwj": {
            "status": uni_st,
            "preview": (r_uni.get("content") or r_uni.get("error") or "")[:120],
        },
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/unicode_and_role_alternation_audit.json")
    a = ap.parse_args()

    jobs = [(m, ep) for m in MODELS for ep in openrouter.endpoints(m)]
    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} alt={r['consecutive_user']['status']:18s} uni={r['unicode_zwj']['status']:20s} flags={r['flags']}")

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": MODELS,
        "total_probed": len(results),
        "total_spend_usd": round(spend[0], 6),
        "results": sorted(results, key=lambda r: (r["model"], r["tag"])),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
