"""Streaming vs. Non-Streaming Parallel Tool-Call Parity Audit (SSE Chunk Forensics).

Many inference bugs ONLY appear in `stream=True` SSE mode (delta tool-call index collisions,
corrupted JSON argument fragments, wrong `finish_reason`, or raw `<tool_call>` tags leaking
into `delta.content`). Tests live tool-capable OpenRouter endpoints across 3 models
(`qwen3.8-27b`, `deepseek-v4.1-flash`, `gemma-4-26b-a4b-it`) comparing `stream=True` SSE
reassembly against the clean 3-call parallel tool expectation (`2x get_weather + 1x get_time`).

Usage:
    python experiments/stream_tool_schema_parity.py --budget-usd 0.25
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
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


def _stream_chat(api_key: str, body: dict, timeout: int = 35) -> dict:
    req = urllib.request.Request(
        f"{openrouter.API}/chat/completions",
        data=json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "llm-verification-stream-tool-audit/1.0",
        },
        method="POST",
    )
    content_parts: list[str] = []
    by_index: dict[int, dict] = {}
    finish_reason = None
    usage = {}
    n_chunks = 0
    raw_idx_none = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except Exception:
                    continue
                if ev.get("error"):
                    return {"error": ev["error"]}
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                n_chunks += 1
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))
                for tc in (delta.get("tool_calls") or []):
                    idx = tc.get("index")
                    if idx is None:
                        raw_idx_none += 1
                        idx = max(by_index.keys(), default=0)
                    slot = by_index.setdefault(int(idx), {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        # Track if a DIFFERENT id overwrote the same index!
                        if slot["id"] and slot["id"] != tc["id"]:
                            slot.setdefault("id_collisions", []).append(tc["id"])
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        if slot["name"] and fn["name"] not in slot["name"]:
                            slot["name"] += fn["name"]
                        elif not slot["name"]:
                            slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += str(fn["arguments"])
    except urllib.error.HTTPError as e:
        return {"error": {"status": e.code, "body": e.read().decode("utf-8", errors="replace")[:200]}}
    except Exception as e:
        return {"error": {"status": 0, "msg": str(e)[:200]}}

    calls = [by_index[k] for k in sorted(by_index.keys())]
    return {
        "content": "".join(content_parts).strip(),
        "calls": calls,
        "finish_reason": finish_reason,
        "cost": usage.get("cost") or 0.0,
        "n_chunks": n_chunks,
        "raw_idx_none": raw_idx_none,
    }


def probe_endpoint(api_key: str, model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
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
        "max_tokens": 200,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gemma" not in model:
        body["reasoning"] = {"enabled": False}

    res = _stream_chat(api_key, body)
    if "error" in res and res["error"].get("status") == 429:
        time.sleep(2.5)
        res = _stream_chat(api_key, body)
    if "error" in res:
        return {"model": model, "tag": tag, "error": res["error"]}

    with spend_lock:
        spend[0] += res["cost"]

    calls = res["calls"]
    bad_json = 0
    id_collisions = 0
    empty_ids = 0
    parsed_calls = []
    for c in calls:
        if not c["id"]:
            empty_ids += 1
        if c.get("id_collisions"):
            id_collisions += len(c["id_collisions"])
        try:
            args = json.loads(c["arguments"])
            if not isinstance(args, dict):
                bad_json += 1
        except Exception:
            bad_json += 1
            args = c["arguments"]
        parsed_calls.append({"id": c["id"], "name": c["name"], "args": args})

    leaked = any(t in res["content"] for t in ("<tool_call>", "get_weather", "<｜DSML｜", "function_call")) and len(calls) < 3

    flags = []
    if id_collisions:
        flags.append(f"SSE_INDEX_COLLISION({id_collisions})")
    if bad_json:
        flags.append(f"SSE_INVALID_JSON_ARGS({bad_json})")
    if leaked:
        flags.append("SSE_RAW_TOOL_LEAK")
    if empty_ids:
        flags.append(f"SSE_EMPTY_ID({empty_ids})")
    if len(calls) != 3:
        flags.append(f"SSE_CALL_COUNT({len(calls)}/3)")
    if res["finish_reason"] not in ("tool_calls", "function_call", None):
        flags.append(f"SSE_WRONG_FINISH({res['finish_reason']})")

    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} calls={len(calls)} fr={res['finish_reason']} "
        f"chunks={res['n_chunks']:2d} flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(res["cost"], 6),
        "n_calls": len(calls),
        "finish_reason": res["finish_reason"],
        "n_chunks": res["n_chunks"],
        "bad_json": bad_json,
        "id_collisions": id_collisions,
        "empty_ids": empty_ids,
        "leaked_raw": leaked,
        "calls": parsed_calls,
        "content_preview": res["content"][:140],
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    api_key = openrouter._key()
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
        futs = [ex.submit(probe_endpoint, api_key, m, ep, spend_lock, spend, args.budget_usd) for m, ep in tasks]
        for f in futs:
            results.append(f.result())

    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": MODELS,
        "total_probed": len(results),
        "total_spend_usd": round(spend[0], 6),
        "results": results,
    }
    out_path = Path(__file__).resolve().parent / "results" / "stream_tool_schema_parity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
