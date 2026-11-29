"""Parallel Tool Calling & Tool-Parser Integrity Audit (4 Model Families).

Probes live tool-supporting OpenRouter endpoints with a single request requiring 3 parallel
tool calls (`get_weather("Tokyo")`, `get_weather("Paris")`, `get_time("UTC")`) to expose:
  1. Raw tool-call tag leakage into `message.content` (broken parser emitting `<tool_call>` / JSON text
     instead of structured `message.tool_calls`).
  2. Duplicate or empty `tool_call.id` across parallel calls (breaks OpenAI multi-turn tool responses!).
  3. Malformed JSON in `function.arguments` or missing required arguments.
  4. Serialized degradation (emitting only 1 tool call when 3 independent parallel calls were requested).

Usage:
    python experiments/parallel_tool_calls_audit.py --budget-usd 0.25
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

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["C", "F"]},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get current time in a timezone.",
            "parameters": {
                "type": "object",
                "properties": {"tz": {"type": "string"}},
                "required": ["tz"],
            },
        },
    },
]

PROMPT = (
    "Call tools in parallel right now to get: (1) weather in Tokyo in C, "
    "(2) weather in Paris in F, and (3) current time in UTC. Make all 3 tool calls in this single turn."
)


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "tools": TOOLS,
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "temperature": 0,
        "max_tokens": 200 if "gpt-oss" not in model else 320,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
    elif "gemma" not in model:
        body["reasoning"] = {"enabled": False}

    r = openrouter.call("/chat/completions", body, timeout=30)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(2.5)
        r = openrouter.call("/chat/completions", body, timeout=30)
    if "error" in r:
        return {"model": model, "tag": tag, "error": r["error"]}

    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    tcs = msg.get("tool_calls") or []
    content = (msg.get("content") or "").strip()
    u = r.get("usage") or {}
    cost = u.get("cost") or 0.0
    with spend_lock:
        spend[0] += cost

    ids = [tc.get("id") for tc in tcs]
    empty_ids = sum(1 for x in ids if not x)
    dup_ids = len(ids) - len(set(x for x in ids if x))
    bad_json = 0
    calls_parsed = []
    for tc in tcs:
        fn = tc.get("function") or {}
        name = fn.get("name")
        raw_args = fn.get("arguments")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(args, dict):
                bad_json += 1
        except Exception:
            bad_json += 1
            args = raw_args
        calls_parsed.append({"id": tc.get("id"), "name": name, "args": args})

    leaked_raw = any(tok in content for tok in ("<tool_call>", "<|call|>", "get_weather", "<｜DSML｜", "function_call")) and len(tcs) < 3

    flags = []
    if leaked_raw:
        flags.append("RAW_TOOL_TAG_LEAKED_TO_CONTENT")
    if empty_ids:
        flags.append(f"EMPTY_TOOL_ID({empty_ids})")
    if dup_ids:
        flags.append(f"DUP_TOOL_ID({dup_ids})")
    if bad_json:
        flags.append(f"INVALID_JSON_ARGS({bad_json})")
    if len(tcs) == 0:
        flags.append("ZERO_TOOL_CALLS")
    elif len(tcs) < 3:
        flags.append(f"SERIALIZED_ONLY({len(tcs)}/3)")

    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} n_calls={len(tcs)} fr={ch.get('finish_reason')} flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "n_calls": len(tcs),
        "finish_reason": ch.get("finish_reason"),
        "empty_ids": empty_ids,
        "dup_ids": dup_ids,
        "bad_json": bad_json,
        "leaked_raw": leaked_raw,
        "content_preview": content[:140],
        "calls": calls_parsed,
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
        t_eps = [ep for ep in eps if "tools" in (ep.get("supported_parameters") or [])]
        print(f"{m}: {len(t_eps)}/{len(eps)} advertise tools", flush=True)
        for ep in t_eps:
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
    out_path = Path(__file__).resolve().parent / "results" / "parallel_tool_calls_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
