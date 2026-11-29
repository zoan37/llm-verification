"""Audit `top_k=1` and `min_p=0.99` entropy-independent greedy collapse across live endpoints.

Why `top_k=1` and `min_p=0.99` at `temperature=1.5`?
  Unlike `top_p=0.0001`, BOTH `top_k=1` AND `min_p=0.99` are mathematically entropy-independent:
    - `top_k=1` keeps strictly the single top-1 token regardless of how flat softmax is at T=1.5.
    - `min_p=0.99` keeps only tokens with `p_i >= 0.99 * p_max`, collapsing to top-1 even when
      `p_max` is tiny (e.g. 0.005).
  Prompted with `"Pick 1 random English word (a concrete noun). Reply with that single word only."`
  at `temperature=1.5` (3 calls each), compliant engines must repeat the SAME word (<=1 unique,
  allowing at most 2 only on near-exact ties; 3 distinct unrelated nouns proves the parameter was
  silently ignored or clamped!).

Usage:
    python experiments/minp_and_topk_audit.py --budget-usd 0.20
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

PROMPT = "Complete with one word: The capital of Japan is"
PROMPT_NOUN = "Name one concrete noun. Reply with one single word only."


def _word(s: str) -> str:
    m = re.findall(r"[a-z]+", (s or "").lower())
    return m[0] if m else (s or "").strip().lower()[:20]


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
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:140], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    return {"ok": True, "content": (msg.get("content") or "").strip(), "cost": float(u.get("cost") or 0.0)}


def _probe_collapse(model: str, tag: str, extra_param: dict) -> dict:
    outs = []
    cost = 0.0
    for _ in range(3):
        r = _call_one(model, tag, {
            "messages": [{"role": "user", "content": PROMPT_NOUN}],
            "temperature": 1.5,
            "max_tokens": 8,
            **extra_param,
        })
        cost += r.get("cost", 0.0)
        if not r["ok"]:
            return {"ok": False, "status": f"HTTP_{r.get('status')}", "error": r.get("error"), "cost": cost}
        outs.append(r["content"])
    words = [_word(x) for x in outs]
    uniq = len(set(words))
    # 3 distinct words out of 3 calls at T=1.5 proves top_k=1 / min_p=0.99 did NOT collapse to argmax!
    verdict = "COLLAPSED" if uniq == 1 else ("NEAR_TIE_2" if uniq == 2 else "IGNORED_3_DISTINCT")
    return {"ok": True, "status": verdict, "unique": uniq, "outputs": outs, "cost": cost}


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    adv_topk = "top_k" in supported
    adv_minp = "min_p" in supported
    if not adv_topk and not adv_minp:
        return {"model": model, "tag": tag, "skipped": "not_advertised"}

    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    tk = _probe_collapse(model, tag, {"top_k": 1}) if adv_topk else None
    mp = _probe_collapse(model, tag, {"min_p": 0.99}) if adv_minp else None
    cost = (tk.get("cost", 0.0) if tk else 0.0) + (mp.get("cost", 0.0) if mp else 0.0)
    with spend_lock:
        spend[0] += cost

    flags = []
    if tk and tk["status"] == "IGNORED_3_DISTINCT":
        flags.append("TOP_K_1_IGNORED")
    elif tk and not tk["ok"]:
        flags.append(f"TOP_K:{tk['status']}")
    if mp and mp["status"] == "IGNORED_3_DISTINCT":
        flags.append("MIN_P_099_IGNORED")
    elif mp and not mp["ok"]:
        flags.append(f"MIN_P:{mp['status']}")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "adv": {"top_k": adv_topk, "min_p": adv_minp},
        "cost": round(cost, 6),
        "top_k_1": tk,
        "min_p_099": mp,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/minp_and_topk_audit.json")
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
                tks = (r["top_k_1"] or {}).get("status", "-")
                mps = (r["min_p_099"] or {}).get("status", "-")
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} top_k=1:{tks:18s} min_p=.99:{mps:18s} flags={r['flags']}")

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
