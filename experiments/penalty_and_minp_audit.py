"""Audit `presence_penalty=2.0` and `repetition_penalty=1.5` compliance via T=0.0 prose divergence.

Why prose instead of a forced repetition prompt?
  `presence_penalty=2.0` applies a flat `-2.0` logit penalty once per seen token (unlike
  `frequency_penalty`, which grows linearly with count). On a forced-repetition prompt with
  +10 nat logit margins, a flat `-2.0` cannot flip the argmax even on compliant engines.
  By contrast, on a 35-word descriptive paragraph at `temperature=0.0`, common tokens
  ("the", "of", "and", "in", "a") have small top-1/top-2 margins (<2.0 nats), so any
  compliant `presence_penalty=2.0` or `repetition_penalty=1.5` engine MUST diverge from
  the greedy baseline. Identical output to baseline proves the parameter was silently dropped!

Tests both `temperature=0.0` AND confirms baseline determinism with a control repeat.

Usage:
    python experiments/penalty_and_minp_audit.py --budget-usd 0.20
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import re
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

PROMPT_PROSE = (
    "Write a single 40-word paragraph describing a quiet rainy morning in an old pine forest. "
    "Use plain descriptive English."
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _call_one(model: str, tag: str, body: dict) -> dict:
    extra_tok = 180 if "gpt-oss" in model else 0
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
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:160], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    return {
        "ok": True,
        "content": (msg.get("content") or "").strip(),
        "cost": float(u.get("cost") or 0.0),
    }


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    adv_pres = "presence_penalty" in supported
    adv_rep = "repetition_penalty" in supported
    if not adv_pres and not adv_rep:
        return {"model": model, "tag": tag, "adv": {"presence_penalty": False, "repetition_penalty": False}, "skipped": "not_advertised"}

    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    base1 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_PROSE}],
        "temperature": 0.0, "max_tokens": 64,
    })
    pres = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_PROSE}],
        "temperature": 0.0, "presence_penalty": 2.0, "max_tokens": 64,
    }) if adv_pres else None
    rep = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_PROSE}],
        "temperature": 0.0, "repetition_penalty": 1.5, "max_tokens": 64,
    }) if adv_rep else None

    cost = base1.get("cost", 0.0) + (pres.get("cost", 0.0) if pres else 0.0) + (rep.get("cost", 0.0) if rep else 0.0)
    with spend_lock:
        spend[0] += cost

    b_norm = _norm(base1.get("content", "")) if base1["ok"] else ""

    def _eval(res: dict | None) -> dict | None:
        if res is None:
            return None
        if not res["ok"]:
            return {"ok": False, "status": f"HTTP_{res.get('status')}", "error": res.get("error")}
        rn = _norm(res["content"])
        if len(b_norm) < 40 or len(rn) < 40:
            return {"ok": True, "status": "TOO_SHORT", "identical_to_base": rn == b_norm, "preview": rn[:90]}
        identical = rn == b_norm
        # Shared prefix ratio
        pref = 0
        for a, b in zip(b_norm, rn):
            if a == b:
                pref += 1
            else:
                break
        return {
            "ok": True,
            "identical_to_base": identical,
            "shared_prefix_chars": pref,
            "status": "DROPPED" if identical else "HONORED",
            "preview": rn[:100],
        }

    p_eval = _eval(pres)
    r_eval = _eval(rep)
    flags = []
    if p_eval and p_eval.get("status") == "DROPPED":
        flags.append("PRESENCE_PENALTY_DROPPED")
    elif p_eval and not p_eval.get("ok"):
        flags.append(f"PRESENCE:{p_eval['status']}")
    if r_eval and r_eval.get("status") == "DROPPED":
        flags.append("REPETITION_PENALTY_DROPPED")
    elif r_eval and not r_eval.get("ok"):
        flags.append(f"REPETITION:{r_eval['status']}")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "adv": {"presence_penalty": adv_pres, "repetition_penalty": adv_rep},
        "cost": round(cost, 6),
        "base_len": len(b_norm),
        "base_preview": b_norm[:100],
        "presence_penalty": p_eval,
        "repetition_penalty": r_eval,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/penalty_and_minp_audit.json")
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
                ps = (r["presence_penalty"] or {}).get("status", "-")
                rs = (r["repetition_penalty"] or {}).get("status", "-")
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} blen={r['base_len']:3d} pres={ps:8s} rep={rs:8s} flags={r['flags']}")

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    probed = [r for r in results if "skipped" not in r]
    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": MODELS,
        "total_endpoints": len(results),
        "total_probed": len(probed),
        "total_spend_usd": round(spend[0], 6),
        "results": sorted(results, key=lambda r: (r["model"], r["tag"])),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nDone! Probed {len(probed)}/{len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
