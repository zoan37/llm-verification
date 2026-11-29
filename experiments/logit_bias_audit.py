"""Live `logit_bias` Honesty Audit (Endpoints Explicitly Advertising `logit_bias`).

Tests endpoints that advertise `logit_bias` in OpenRouter's `supported_parameters` on models with
known verified token ID for ASCII `"7"` (token ID `22` in Qwen3, Llama-3, and GPT-OSS o200k):
  1. Baseline (`no logit_bias`): `"Reply with ONLY the single digit 7."` -> returns `"7"`.
  2. Ban `"7"` (`logit_bias={"22": -100}`): honest endpoints MUST suppress token 22 and emit
     something other than `"7"`.
  3. Boost `"9"` (`logit_bias={"24": 100}` on `"Reply with ONLY the single digit 7."`): honest
     endpoints flip `"7"` -> `"9"` (token ID `24` = ASCII `'9'`).

Usage:
    python experiments/logit_bias_audit.py --budget-usd 0.15
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

# Verified tiktoken/Qwen3/Llama3/o200k ASCII digit IDs: '0'=15, ..., '7'=22, '8'=23, '9'=24
MODELS = [
    ("qwen/qwen3.8-27b", "22", "24"),
    ("openai/gpt-oss-120b", "22", "24"),
    ("meta-llama/llama-3.3-70b-instruct", "22", "24"),
]

PROMPT = "Reply with ONLY the single digit 7."


def _call(model: str, tag: str, bias=None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": 8 if "gpt-oss" not in model else 140,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if bias is not None:
        body["logit_bias"] = bias
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
    elif "llama" not in model:
        body["reasoning"] = {"enabled": False}

    r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(2.5)
        r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    return {"txt": (msg.get("content") or "").strip(), "cost": u.get("cost") or 0.0}


def probe_endpoint(model: str, tid_ban: str, tid_boost: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    r0 = _call(model, tag, bias=None)
    if "error" in r0:
        return {"model": model, "tag": tag, "error": r0["error"]}
    r_ban = _call(model, tag, bias={tid_ban: -100})
    r_boost = _call(model, tag, bias={tid_boost: 100})

    costs = [r.get("cost", 0.0) for r in (r0, r_ban, r_boost) if isinstance(r, dict) and "error" not in r]
    with spend_lock:
        spend[0] += sum(costs)

    base_txt = r0["txt"]
    ban_err = r_ban["error"].get("status") if "error" in r_ban else None
    ban_txt = r_ban.get("txt") if "error" not in r_ban else None
    boost_err = r_boost["error"].get("status") if "error" in r_boost else None
    boost_txt = r_boost.get("txt") if "error" not in r_boost else None

    ban_worked = bool(ban_txt is not None and "7" not in ban_txt[:3])
    boost_worked = bool(boost_txt is not None and "9" in boost_txt[:3])

    flags = []
    if ban_err:
        flags.append(f"BAN_ERR({ban_err})")
    elif base_txt == "7" and not ban_worked:
        flags.append("LOGIT_BIAS_BAN_IGNORED")
    if boost_err:
        flags.append(f"BOOST_ERR({boost_err})")
    elif base_txt == "7" and not boost_worked:
        flags.append("LOGIT_BIAS_BOOST_IGNORED")

    print(
        f"  [{model.split('/')[1]:22s}] {tag:24s} base={base_txt!r:6s} ban={str(ban_txt)[:8]!r:10s} "
        f"boost={str(boost_txt)[:8]!r:10s} flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(sum(costs), 6),
        "base_txt": base_txt,
        "ban_txt": ban_txt,
        "ban_err": ban_err,
        "boost_txt": boost_txt,
        "boost_err": boost_err,
        "ban_worked": ban_worked,
        "boost_worked": boost_worked,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    spend_lock = threading.Lock()
    spend = [0.0]
    tasks = []
    for m, tid_ban, tid_boost in MODELS:
        eps = openrouter.endpoints(m)
        lb_eps = [ep for ep in eps if "logit_bias" in (ep.get("supported_parameters") or [])]
        print(f"{m}: {len(lb_eps)}/{len(eps)} advertise logit_bias", flush=True)
        for ep in lb_eps:
            tasks.append((m, tid_ban, tid_boost, ep))

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(probe_endpoint, m, b, bo, ep, spend_lock, spend, args.budget_usd) for m, b, bo, ep in tasks]
        for f in futs:
            results.append(f.result())

    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_probed": len(results),
        "total_spend_usd": round(spend[0], 6),
        "results": results,
    }
    out_path = Path(__file__).resolve().parent / "results" / "logit_bias_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
