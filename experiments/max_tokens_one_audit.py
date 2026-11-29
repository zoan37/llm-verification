"""Audit `max_tokens=1` boundary behavior & 1-token logprob integrity across live OpenRouter endpoints.

Probes all 100 endpoints across 4 open-weight model families with `max_tokens=1, temperature=0.0`
(plus `logprobs=True, top_logprobs=5` where advertised) on `"Answer with A, B, C, or D only: Which
planet is closest to the Sun? A) Venus B) Mercury C) Mars D) Jupiter"`.

Catches:
  - HTTP 400 rejections / minimum `max_tokens` clamps
  - Off-by-one over-generation (`completion_tokens > 1` on non-reasoning requests)
  - Empty visible content (`""`) when `max_tokens=1` is swallowed by hidden reasoning/control tokens
  - `logprobs.content` length mismatch (`len != 1`) on 1-token generations

Usage:
    python experiments/max_tokens_one_audit.py --budget-usd 0.15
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

PROMPT = "Reply with a single capital letter (A, B, C, or D) only. Which planet is closest to the Sun? A) Venus B) Mercury C) Mars D) Jupiter"


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    adv_lp = "logprobs" in supported

    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
        "max_tokens": 1,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" not in model:
        body["reasoning"] = {"enabled": False}
    else:
        body["reasoning"] = {"effort": "low"}
    if adv_lp:
        body["logprobs"] = True
        body["top_logprobs"] = 5

    r = None
    for attempt in range(2):
        r = openrouter.call("/chat/completions", body, timeout=45)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))

    if "error" in r:
        return {
            "model": model, "tag": tag, "provider": ep.get("provider_name"), "quant": ep.get("quantization"),
            "adv_logprobs": adv_lp, "cost": 0.0,
            "status": f"HTTP_{r['error'].get('status')}",
            "error": str(r["error"].get("body", ""))[:180],
            "flags": [f"HTTP_{r['error'].get('status')}"],
        }

    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    cost = float(u.get("cost") or 0.0)
    with spend_lock:
        spend[0] += cost

    content = msg.get("content") or ""
    rtxt = openrouter.reasoning_of(msg) or ""
    ct = u.get("completion_tokens")
    fr = ch.get("finish_reason")
    lp_content = (ch.get("logprobs") or {}).get("content") if isinstance(ch.get("logprobs"), dict) else None
    lp_len = len(lp_content) if isinstance(lp_content, list) else None

    flags = []
    if ct is not None and ct > 1:
        flags.append(f"OVER_CAP_CT:{ct}")
    if not content.strip():
        flags.append("EMPTY_CONTENT_AT_MAX1")
    if adv_lp and lp_len is not None and lp_len != 1 and content.strip():
        flags.append(f"LP_LEN:{lp_len}")
    if adv_lp and lp_len is None and content.strip():
        flags.append("LP_MISSING")

    status = "CLEAN_1TOK" if not flags else flags[0]
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "adv_logprobs": adv_lp,
        "cost": round(cost, 6),
        "status": status,
        "content": content[:40],
        "reasoning_len": len(rtxt),
        "ct": ct,
        "fr": fr,
        "lp_len": lp_len,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/max_tokens_one_audit.json")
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
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} st={r['status']:22s} ct={str(r.get('ct')):3s} lp={str(r.get('lp_len')):4s} c={repr(r.get('content', ''))} flags={r['flags']}")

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
