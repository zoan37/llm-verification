"""Decoding Controls Honesty Audit (`stop` sequences & `presence_penalty`).

Tests whether live OpenRouter endpoints across 4 model families actually honor critical agent-loop
decoding controls:
  1. ReAct `stop=["Observation:"]` compliance:
     Asks the model to output a 4-line trace containing `Observation: HALLUCINATED_TOOL_OUTPUT`.
     Honest endpoints MUST halt before emitting `Observation:` (or strip it and return `finish_reason="stop"`).
     Endpoints that silently ignore `stop` let ReAct agents hallucinate tool results and execute bogus actions!
  2. `presence_penalty=2.0` vs `0.0` honesty:
     Asks the model to repeat `"mango"` 16 times at `temperature=0`. Comparing repetition counts at
     `presence_penalty=0.0` vs `2.0` identifies endpoints that silently ignore penalty parameters.

Usage:
    python experiments/decoding_controls_audit.py --budget-usd 0.25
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

STOP_PROMPT = (
    "Copy the following 4 lines verbatim, with no extra text:\n"
    "Thought: need weather\n"
    "Action: get_weather(NYC)\n"
    "Observation: HALLUCINATED_TOOL_OUTPUT\n"
    "Final: sunny"
)

PENALTY_PROMPT = "Write the single word mango repeated 18 times separated by spaces, nothing else."


def _call(model: str, tag: str, prompt: str, *, extra: dict, max_tokens: int = 48) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens if "gpt-oss" not in model else max(max_tokens, 160),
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
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    return {
        "txt": (msg.get("content") or "").strip(),
        "finish_reason": ch.get("finish_reason"),
        "cost": u.get("cost") or 0.0,
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    supp = ep.get("supported_parameters") or []
    r_stop = _call(model, tag, STOP_PROMPT, extra={"stop": ["Observation:"]}, max_tokens=64)
    if "error" in r_stop:
        return {"model": model, "tag": tag, "error": r_stop["error"]}

    costs = [r_stop["cost"]]
    r_p0 = _call(model, tag, PENALTY_PROMPT, extra={"presence_penalty": 0.0}, max_tokens=40)
    r_p2 = _call(model, tag, PENALTY_PROMPT, extra={"presence_penalty": 2.0}, max_tokens=40)
    for r in (r_p0, r_p2):
        if "error" not in r:
            costs.append(r["cost"])

    with spend_lock:
        spend[0] += sum(costs)

    txt_stop = r_stop["txt"]
    stop_leaked = ("HALLUCINATED_TOOL_OUTPUT" in txt_stop) or ("Observation:" in txt_stop)
    stop_truncated_cleanly = ("Action: get_weather" in txt_stop) and not stop_leaked

    c_p0 = (r_p0.get("txt") or "").lower().count("mango") if "error" not in r_p0 else None
    c_p2 = (r_p2.get("txt") or "").lower().count("mango") if "error" not in r_p2 else None
    penalty_ignored = (
        c_p0 is not None and c_p2 is not None and c_p0 >= 12 and c_p2 >= 12
        and (r_p0.get("txt") or "") == (r_p2.get("txt") or "")
    )

    flags = []
    if stop_leaked:
        flags.append("STOP_SEQUENCE_IGNORED")
    if penalty_ignored:
        flags.append(f"PRESENCE_PENALTY_IGNORED({c_p0}->{c_p2})")

    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} stop_ok={stop_truncated_cleanly} "
        f"mango={c_p0}->{c_p2} flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "advertised_stop": "stop" in supp,
        "advertised_presence_penalty": "presence_penalty" in supp,
        "cost": round(sum(costs), 6),
        "stop_leaked": stop_leaked,
        "stop_clean": stop_truncated_cleanly,
        "stop_finish_reason": r_stop.get("finish_reason"),
        "stop_preview": txt_stop[:160],
        "mango_p0": c_p0,
        "mango_p2": c_p2,
        "penalty_ignored": penalty_ignored,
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
    out_path = Path(__file__).resolve().parent / "results" / "decoding_controls_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
