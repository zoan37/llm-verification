"""`response_format: {"type": "json_object"}` Compliance & Reasoning-Conflict Audit (100 Endpoints).

Tests two high-frequency production failure modes across 4 models (`qwen3.8-27b`,
`deepseek-v4.1-flash`, `openai/gpt-oss-120b`, `google/gemma-4-26b-a4b-it`):
  1. `json_object` WITHOUT the word "json" in the prompt (prompt asks for prose:
     "Write a brief greeting and name one color."):
     - `RAW_VALID_JSON`: strictly parses via `json.loads()`
     - `MARKDOWN_FENCED_JSON`: wrapped in ```json ... ``` (breaks naive `json.loads()`!)
     - `PLAIN_PROSE_IGNORED`: silently ignored `json_object` and returned plain prose!
     - `REJECTED_HTTP_ERR`: explicit HTTP 400 (OpenAI requires "json" in messages)
  2. `json_object` WITH `reasoning={"enabled": True}` (or `effort="low"` on GPT-OSS) and explicit
     "Reply as JSON with keys greeting and color": catches endpoints where enabling reasoning
     breaks `json_object` FSM enforcement or returns empty content!

Usage:
    python experiments/json_object_and_edge_audit.py --budget-usd 0.20
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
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


def _classify_json(txt: str) -> str:
    s = (txt or "").strip()
    if not s:
        return "EMPTY_CONTENT"
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return "RAW_VALID_JSON"
        return "NON_OBJECT_JSON"
    except Exception:
        pass
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", s, flags=re.S | re.I)
    if m:
        try:
            if isinstance(json.loads(m.group(1).strip()), dict):
                return "MARKDOWN_FENCED_JSON"
        except Exception:
            pass
    return "PLAIN_PROSE_IGNORED"


def _call(model: str, tag: str, prompt: str, *, reasoning_on: bool) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 96 if not reasoning_on else 260,
        "response_format": {"type": "json_object"},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
        body["max_tokens"] = 220
    elif reasoning_on:
        body["reasoning"] = {"enabled": True}
    elif "gemma" not in model:
        body["reasoning"] = {"enabled": False}

    r = openrouter.call("/chat/completions", body, timeout=30)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(2.5)
        r = openrouter.call("/chat/completions", body, timeout=30)
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    return {
        "txt": (msg.get("content") or ""),
        "rlen": len(msg.get("reasoning") or msg.get("reasoning_content") or ""),
        "cost": u.get("cost") or 0.0,
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    supp = ep.get("supported_parameters") or []
    r_a = _call(model, tag, "Write a brief greeting and name one color.", reasoning_on=False)
    r_b = _call(model, tag, 'Reply as JSON with keys "greeting" and "color".', reasoning_on=True)

    costs = [r.get("cost", 0.0) for r in (r_a, r_b) if isinstance(r, dict) and "error" not in r]
    with spend_lock:
        spend[0] += sum(costs)

    a_err = r_a["error"].get("status") if "error" in r_a else None
    a_cls = f"HTTP_{a_err}" if a_err else _classify_json(r_a["txt"])
    b_err = r_b["error"].get("status") if "error" in r_b else None
    b_cls = f"HTTP_{b_err}" if b_err else _classify_json(r_b["txt"])

    flags = []
    if a_cls in ("PLAIN_PROSE_IGNORED", "MARKDOWN_FENCED_JSON", "EMPTY_CONTENT"):
        flags.append(f"NO_WORD_JSON:{a_cls}")
    if b_cls != "RAW_VALID_JSON" and not b_err:
        flags.append(f"WITH_REASONING:{b_cls}")

    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} adv={'response_format' in supp} "
        f"no_word={a_cls:20s} with_reason={b_cls:20s}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "advertised_response_format": "response_format" in supp,
        "cost": round(sum(costs), 6),
        "no_word_mode": a_cls,
        "no_word_preview": (r_a.get("txt") or "")[:90] if "error" not in r_a else None,
        "with_reasoning_mode": b_cls,
        "with_reasoning_rlen": r_b.get("rlen") if "error" not in r_b else None,
        "with_reasoning_preview": (r_b.get("txt") or "")[:90] if "error" not in r_b else None,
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
    out_path = Path(__file__).resolve().parent / "results" / "json_object_and_edge_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
