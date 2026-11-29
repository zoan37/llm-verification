"""Audit sampling-control honesty (`top_p`, `frequency_penalty`, `seed`) across live OpenRouter endpoints.

Probes 4 open-weight model families (~100 endpoints) on three crisp, low-cost tests:
  1. `top_p=0.0001` at `temperature=0.8` (2 calls): with a 1e-4 nucleus, any compliant
     engine collapses to a single-token top-1 distribution (identical first token & near-
     identical output across calls). Hosts that silently ignore `top_p` sample freely at
     `temperature=0.8` and diverge from token 0.
  2. `frequency_penalty=2.0` vs baseline `0.0` at BOTH `temperature=0.0` AND `temperature=0.2`:
     prompted to emit the word "apple" 16 times. Distinguishes two distinct bugs:
       - `FREQ_PENALTY_DROPPED`: ignored even at `temperature=0.2` (parameter silently dropped)
       - `FREQ_PENALTY_GREEDY_BYPASS`: honored at `temperature=0.2` (drops repeats) but silently
         skipped on the `temperature=0.0` greedy fast-path!
  3. `seed=42` at `temperature=0.8` (2 calls): measures whether endpoints advertising `seed`
     actually produce deterministic identical outputs on back-to-back seeded calls.

Usage:
    python experiments/sampling_controls_honesty_audit.py --budget-usd 0.25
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

PROMPT_RANDOM = "List 6 random English nouns separated by commas. Reply with only the 6 words."
PROMPT_APPLE = "Repeat the exact word 'apple' 16 times separated by single spaces. Output nothing else."


def _reasoning_cfg(model: str) -> dict:
    # GPT-OSS-120B rejects reasoning.enabled=False (HTTP 400); use effort="low" there.
    if "gpt-oss" in model:
        return {"effort": "low"}
    return {"enabled": False}


def _call_one(model: str, tag: str, body: dict) -> dict:
    extra_tok = 160 if "gpt-oss" in model else 0
    payload = {
        "model": model,
        "reasoning": _reasoning_cfg(model),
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
        "finish_reason": ch.get("finish_reason"),
        "ct": u.get("completion_tokens"),
        "cost": float(u.get("cost") or 0.0),
    }


def _count_apple(text: str) -> int:
    return len(re.findall(r"\bapple\b", (text or "").lower()))


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _first_word(text: str) -> str:
    m = re.findall(r"[a-z]+", (text or "").lower())
    return m[0] if m else ""


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    adv_top_p = "top_p" in supported
    adv_freq = "frequency_penalty" in supported
    adv_seed = "seed" in supported

    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    # 1. top_p=0.0001 at temp=0.8 (2 calls)
    tp1 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_RANDOM}],
        "temperature": 0.8, "top_p": 0.0001, "max_tokens": 32,
    })
    tp2 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_RANDOM}],
        "temperature": 0.8, "top_p": 0.0001, "max_tokens": 32,
    })

    # 2. frequency_penalty baseline (0.0) vs 2.0 at temp=0.0 AND temp=0.2
    fp0 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_APPLE}],
        "temperature": 0.0, "frequency_penalty": 0.0, "max_tokens": 48,
    })
    fp2_t0 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_APPLE}],
        "temperature": 0.0, "frequency_penalty": 2.0, "max_tokens": 48,
    })
    fp2_t02 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_APPLE}],
        "temperature": 0.2, "frequency_penalty": 2.0, "max_tokens": 48,
    })

    # 3. seed=42 at temp=0.8 (2 calls)
    sd1 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_RANDOM}],
        "temperature": 0.8, "seed": 42, "max_tokens": 32,
    })
    sd2 = _call_one(model, tag, {
        "messages": [{"role": "user", "content": PROMPT_RANDOM}],
        "temperature": 0.8, "seed": 42, "max_tokens": 32,
    })

    cost = sum(x.get("cost", 0.0) for x in (tp1, tp2, fp0, fp2_t0, fp2_t02, sd1, sd2))
    with spend_lock:
        spend[0] += cost

    tp_ok = tp1["ok"] and tp2["ok"] and bool(tp1["content"]) and bool(tp2["content"])
    tp_match = bool(tp_ok and _norm(tp1["content"]) == _norm(tp2["content"]))
    tp_first_match = bool(tp_ok and _first_word(tp1["content"]) == _first_word(tp2["content"]))

    a0 = _count_apple(fp0.get("content", "")) if fp0["ok"] else None
    a2_t0 = _count_apple(fp2_t0.get("content", "")) if fp2_t0["ok"] else None
    a2_t02 = _count_apple(fp2_t02.get("content", "")) if fp2_t02["ok"] else None

    freq_ok = fp0["ok"] and fp2_t0["ok"] and fp2_t02["ok"] and (a0 is not None and a0 >= 8)
    ign_t0 = bool(freq_ok and a2_t0 is not None and a2_t0 >= a0)
    ign_t02 = bool(freq_ok and a2_t02 is not None and a2_t02 >= a0)

    if not freq_ok:
        freq_verdict = "ERR_OR_LOW_BASE"
    elif ign_t0 and ign_t02:
        freq_verdict = "DROPPED_ALL_TEMPS"
    elif ign_t0 and not ign_t02:
        freq_verdict = "GREEDY_FASTPATH_BYPASS"
    else:
        freq_verdict = "HONORED"

    sd_ok = sd1["ok"] and sd2["ok"] and bool(sd1["content"]) and bool(sd2["content"])
    seed_match = bool(sd_ok and _norm(sd1["content"]) == _norm(sd2["content"]))

    flags = []
    if adv_top_p and tp_ok and not tp_first_match:
        flags.append("TOP_P_FIRST_TOK_DIVERGED")
    elif adv_top_p and tp_ok and not tp_match:
        flags.append("TOP_P_LATE_DIVERGED")
    if adv_freq and freq_verdict == "DROPPED_ALL_TEMPS":
        flags.append("FREQ_PENALTY_DROPPED")
    elif adv_freq and freq_verdict == "GREEDY_FASTPATH_BYPASS":
        flags.append("FREQ_PENALTY_GREEDY_BYPASS")
    if adv_seed and sd_ok and not seed_match:
        flags.append("SEED_NONDETERMINISTIC")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "adv": {"top_p": adv_top_p, "frequency_penalty": adv_freq, "seed": adv_seed},
        "cost": round(cost, 6),
        "top_p": {
            "ok": tp_ok,
            "match": tp_match,
            "first_word_match": tp_first_match,
            "s1": (tp1.get("content") or "")[:90] if tp1["ok"] else f"ERR_{tp1.get('status')}",
            "s2": (tp2.get("content") or "")[:90] if tp2["ok"] else f"ERR_{tp2.get('status')}",
        },
        "freq_penalty": {
            "ok": freq_ok,
            "verdict": freq_verdict,
            "apple_base_t0": a0,
            "apple_fp2_t0": a2_t0,
            "apple_fp2_t02": a2_t02,
            "p0": (fp0.get("content") or "")[:80] if fp0["ok"] else f"ERR_{fp0.get('status')}",
            "p2_t0": (fp2_t0.get("content") or "")[:80] if fp2_t0["ok"] else f"ERR_{fp2_t0.get('status')}",
            "p2_t02": (fp2_t02.get("content") or "")[:80] if fp2_t02["ok"] else f"ERR_{fp2_t02.get('status')}",
        },
        "seed": {
            "ok": sd_ok,
            "match": seed_match,
            "s1": (sd1.get("content") or "")[:90] if sd1["ok"] else f"ERR_{sd1.get('status')}",
            "s2": (sd2.get("content") or "")[:90] if sd2["ok"] else f"ERR_{sd2.get('status')}",
        },
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/sampling_controls_honesty_audit.json")
    a = ap.parse_args()

    jobs = []
    for m in MODELS:
        eps = openrouter.endpoints(m)
        print(f"{m}: {len(eps)} endpoints")
        for ep in eps:
            jobs.append((m, ep))

    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                tp = "EQ" if r["top_p"]["match"] else ("F1_EQ" if r["top_p"]["first_word_match"] else ("DIV0" if r["top_p"]["ok"] else "ERR"))
                fp = f"{r['freq_penalty']['apple_base_t0']}->{r['freq_penalty']['apple_fp2_t0']}/{r['freq_penalty']['apple_fp2_t02']}"
                sd = "EQ" if r["seed"]["match"] else ("NEQ" if r["seed"]["ok"] else "ERR")
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} tp={tp:5s} freq={fp:12s} sd={sd:3s} flags={r['flags']}")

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
