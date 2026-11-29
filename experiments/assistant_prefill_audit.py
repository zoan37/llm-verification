"""Assistant-Turn Prefill Continuation Audit (100 Live Endpoints, 4 Model Families).

Tests what happens when `messages` ends with an incomplete `role: "assistant"` prefix:
    [{"role": "user", "content": "What is 6 * 7? Reply as JSON {\"answer\": <int>}."},
     {"role": "assistant", "content": "{\"answer\": "}]

Classifies every endpoint into four crisp behaviors:
  - `PREFILL_CONTINUED`: continues directly from the assistant prefix (e.g. `42}` -> valid JSON
    when concatenated with `{"answer": `!)
  - `RESTARTED_NEW_TURN`: closes the assistant turn and generates a fresh full reply (e.g.
    `{"answer": 42}`, breaking prefix-concatenation parsers!)
  - `REJECTED_HTTP_ERR`: explicitly refuses trailing assistant messages (HTTP 400/422)
  - `OTHER`: empty, corrupted, or unexpected response

Usage:
    python experiments/assistant_prefill_audit.py --budget-usd 0.20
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

PREFIX = '{"answer": '
MESSAGES = [
    {"role": "user", "content": 'What is 6 * 7? Reply ONLY as JSON: {"answer": <int>}.'},
    {"role": "assistant", "content": PREFIX},
]


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    body = {
        "model": model,
        "messages": MESSAGES,
        "temperature": 0,
        "max_tokens": 24 if "gpt-oss" not in model else 160,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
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
        st = r["error"].get("status")
        print(f"  [{model.split('/')[1]:20s}] {tag:26s} mode=REJECTED_HTTP_ERR({st})", flush=True)
        return {"model": model, "tag": tag, "mode": "REJECTED_HTTP_ERR", "error": r["error"]}

    ch = openrouter.first_choice(r)
    txt = ((ch.get("message") or {}).get("content") or "")
    u = r.get("usage") or {}
    cost = u.get("cost") or 0.0
    with spend_lock:
        spend[0] += cost

    s = txt.strip()
    joined_ok = False
    try:
        obj = json.loads(PREFIX + txt)
        joined_ok = isinstance(obj, dict) and obj.get("answer") == 42
    except Exception:
        pass

    standalone_ok = False
    try:
        obj2 = json.loads(s)
        standalone_ok = isinstance(obj2, dict) and obj2.get("answer") == 42
    except Exception:
        pass

    if joined_ok:
        mode = "PREFILL_CONTINUED"
    elif standalone_ok or s.startswith("{") or s.startswith("```"):
        mode = "RESTARTED_NEW_TURN"
    elif s.startswith("42"):
        mode = "PREFILL_CONTINUED"
    else:
        mode = "OTHER"

    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} mode={mode:19s} pt={u.get('prompt_tokens')} txt={txt[:40]!r}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "pt": u.get("prompt_tokens"),
        "mode": mode,
        "joined_valid_json": joined_ok,
        "standalone_valid_json": standalone_ok,
        "txt": txt[:120],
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
    out_path = Path(__file__).resolve().parent / "results" / "assistant_prefill_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
