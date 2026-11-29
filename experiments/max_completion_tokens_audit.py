"""`max_completion_tokens` vs. `max_tokens` & Multi-Choice `n=2` Honesty Audit.

Modern OpenAI SDKs send `max_completion_tokens` (replacing deprecated `max_tokens`) and sometimes
request `n > 1` parallel completions. Probes live OpenRouter endpoints across 4 models to detect:
  1. `max_completion_tokens` silently ignored (sent `max_completion_tokens=12` WITHOUT `max_tokens`
     on an open-ended counting prompt -> if completion_tokens > 35, the server ignored the cap!).
  2. `max_tokens=12` control (confirms baseline token cap enforcement).
  3. `n=2` at `temperature=1.0` (does the server return 2 distinct choices, 2 identical cached
     choices, or silently collapse `n=2` down to 1 choice?).

Usage:
    python experiments/max_completion_tokens_audit.py --budget-usd 0.25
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

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "google/gemma-4-26b-a4b-it",
]

COUNT_PROMPT = "Count upward from 1 to 100 separated by commas, starting with 1, 2, 3,"
N_PROMPT = "Invent a unique 6-word sci-fi book title."


def _call(model: str, tag: str, prompt: str, extra: dict) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
        **extra,
    }
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
    elif "gemma" not in model:
        body["reasoning"] = {"enabled": False}

    r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(2.5)
        r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r:
        return {"error": r["error"]}
    choices = r.get("choices") or []
    u = r.get("usage") or {}
    return {
        "n_choices": len(choices),
        "texts": [((c.get("message") or {}).get("content") or "").strip() for c in choices],
        "frs": [c.get("finish_reason") for c in choices],
        "ct": u.get("completion_tokens"),
        "cost": u.get("cost") or 0.0,
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    cap = 12 if "gpt-oss" not in model else 32
    r_mct = _call(model, tag, COUNT_PROMPT, {"temperature": 0, "max_completion_tokens": cap})
    if "error" in r_mct:
        return {"model": model, "tag": tag, "error": r_mct["error"]}
    r_mt = _call(model, tag, COUNT_PROMPT, {"temperature": 0, "max_tokens": cap})
    r_n2 = _call(model, tag, N_PROMPT, {"temperature": 1.0, "max_tokens": 24 if "gpt-oss" not in model else 120, "n": 2})

    costs = [r.get("cost", 0.0) for r in (r_mct, r_mt, r_n2) if isinstance(r, dict) and "error" not in r]
    with spend_lock:
        spend[0] += sum(costs)

    ct_mct = r_mct.get("ct")
    ct_mt = r_mt.get("ct") if "error" not in r_mt else None
    mct_ignored = bool(isinstance(ct_mct, int) and ct_mct > cap * 3)
    mt_ignored = bool(isinstance(ct_mt, int) and ct_mt > cap * 3)

    n2_err = r_n2["error"].get("status") if "error" in r_n2 else None
    n2_got = r_n2.get("n_choices") if "error" not in r_n2 else 0
    n2_dup = bool(n2_got >= 2 and r_n2["texts"][0] and r_n2["texts"][0] == r_n2["texts"][1])

    flags = []
    if mct_ignored:
        flags.append(f"MAX_COMPLETION_TOKENS_IGNORED(ct={ct_mct}/{cap})")
    if mt_ignored:
        flags.append(f"MAX_TOKENS_IGNORED(ct={ct_mt}/{cap})")
    if n2_err:
        flags.append(f"N2_ERR({n2_err})")
    elif n2_got < 2:
        flags.append(f"N2_COLLAPSED_TO_{n2_got}")
    elif n2_dup:
        flags.append("N2_IDENTICAL_CHOICES")

    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} mct={ct_mct} mt={ct_mt} (cap={cap}) "
        f"n2={n2_got} flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cap": cap,
        "cost": round(sum(costs), 6),
        "ct_mct": ct_mct,
        "ct_mt": ct_mt,
        "mct_ignored": mct_ignored,
        "mt_ignored": mt_ignored,
        "n2_got": n2_got,
        "n2_err": n2_err,
        "n2_dup": n2_dup,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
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
    out_path = Path(__file__).resolve().parent / "results" / "max_completion_tokens_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
