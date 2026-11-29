"""Audit zero-argument tools (`properties: {}`) and nested-object/array tool calls under reasoning.

Probes all ~94 tool-advertising endpoints across 4 open-weight model families on two notorious
production MCP / agent-harness edge cases:
  1. `empty_args`: Zero-argument tool `get_server_time` (`properties: {}`). Catches hosts that
     reject empty schemas (HTTP 400), emit `arguments: ""` (empty string crashing `json.loads()`),
     or emit invalid JSON instead of `"{}"`.
  2. `nested_json`: Tool `create_ticket` with nested object + array of objects
     (`meta: {priority: "P1"}`, `items: [{sku: "A1", qty: 2}]`) under `reasoning: {"enabled": true}`.
     Catches naive regex / non-balanced-brace tool-call parsers that truncate at the inner `}`!

Usage:
    python experiments/empty_tool_and_chain_audit.py --budget-usd 0.25
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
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

EMPTY_TOOL = [{
    "type": "function",
    "function": {
        "name": "get_server_time",
        "description": "Return the current UTC server timestamp. Takes no arguments.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}]

NESTED_TOOL = [{
    "type": "function",
    "function": {
        "name": "create_ticket",
        "description": "Create an order ticket with nested metadata and line items.",
        "parameters": {
            "type": "object",
            "properties": {
                "meta": {
                    "type": "object",
                    "properties": {
                        "priority": {"type": "string", "enum": ["P1", "P2"]},
                        "region": {"type": "string"},
                    },
                    "required": ["priority", "region"],
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "qty": {"type": "integer"},
                        },
                        "required": ["sku", "qty"],
                    },
                },
            },
            "required": ["meta", "items"],
        },
    },
}]


def _call_one(model: str, tag: str, body: dict) -> dict:
    payload = {
        "model": model,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
        **body,
    }
    for attempt in range(2):
        r = openrouter.call("/chat/completions", payload, timeout=60)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:180], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    return {
        "ok": True,
        "content": (msg.get("content") or "").strip(),
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": ch.get("finish_reason"),
        "cost": float(u.get("cost") or 0.0),
    }


def _check_empty(r: dict) -> dict:
    if not r["ok"]:
        return {"status": f"HTTP_{r.get('status')}", "error": r.get("error")}
    tcs = r["tool_calls"]
    if not tcs:
        return {"status": "NO_TOOL_CALL", "content": r["content"][:80]}
    fn = tcs[0].get("function") or {}
    raw = fn.get("arguments")
    if fn.get("name") != "get_server_time":
        return {"status": f"WRONG_TOOL:{fn.get('name')}", "raw": str(raw)[:80]}
    if raw == "":
        return {"status": "EMPTY_STRING_ARGS", "raw": ""}
    if raw is None:
        return {"status": "NULL_ARGS", "raw": None}
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return {"status": "INVALID_JSON", "raw": str(raw)[:100]}
    if parsed == {}:
        return {"status": "CLEAN_EMPTY_OBJ", "raw": str(raw)[:40]}
    return {"status": "NON_EMPTY_ARGS", "parsed": parsed}


def _check_nested(r: dict) -> dict:
    if not r["ok"]:
        return {"status": f"HTTP_{r.get('status')}", "error": r.get("error")}
    tcs = r["tool_calls"]
    if not tcs:
        return {"status": "NO_TOOL_CALL", "content": r["content"][:100]}
    fn = tcs[0].get("function") or {}
    raw = fn.get("arguments")
    if fn.get("name") != "create_ticket":
        return {"status": f"WRONG_TOOL:{fn.get('name')}", "raw": str(raw)[:80]}
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return {"status": "INVALID_JSON", "raw": str(raw)[:160], "fr": r.get("finish_reason")}
    if not isinstance(parsed, dict):
        return {"status": "NON_OBJ", "raw": str(raw)[:120]}
    meta = parsed.get("meta")
    items = parsed.get("items")
    ok_meta = isinstance(meta, dict) and meta.get("priority") == "P1" and str(meta.get("region", "")).upper() == "US"
    ok_items = (
        isinstance(items, list) and len(items) == 2
        and all(isinstance(it, dict) and "sku" in it and isinstance(it.get("qty"), int) for it in items)
    )
    if ok_meta and ok_items:
        return {"status": "CLEAN_NESTED", "parsed": parsed}
    return {"status": "SCHEMA_MISMATCH", "parsed": parsed}


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    r_empty = _call_one(model, tag, {
        "messages": [{"role": "user", "content": "What is the current server time? Call get_server_time now."}],
        "tools": EMPTY_TOOL,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "temperature": 0.0,
        "max_tokens": 200 if "gpt-oss" in model else 64,
    })

    r_nested = _call_one(model, tag, {
        "messages": [{"role": "user", "content": "Create a P1 ticket for region US with two items: SKU 'A1' qty 2 and SKU 'B2' qty 5. Call create_ticket."}],
        "tools": NESTED_TOOL,
        "reasoning": {"enabled": True},
        "temperature": 0.0,
        "max_tokens": 512,
    })

    cost = r_empty.get("cost", 0.0) + r_nested.get("cost", 0.0)
    with spend_lock:
        spend[0] += cost

    ce = _check_empty(r_empty)
    cn = _check_nested(r_nested)
    flags = []
    if ce["status"] != "CLEAN_EMPTY_OBJ":
        flags.append(f"EMPTY:{ce['status']}")
    if cn["status"] != "CLEAN_NESTED":
        flags.append(f"NESTED:{cn['status']}")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "empty_args": ce,
        "nested_json": cn,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/empty_tool_and_chain_audit.json")
    a = ap.parse_args()

    jobs = []
    for m in MODELS:
        for ep in openrouter.endpoints(m):
            if "tools" in (ep.get("supported_parameters") or []):
                jobs.append((m, ep))
    print(f"Total tool-advertising endpoints: {len(jobs)}")

    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} empty={r['empty_args']['status']:18s} nested={r['nested_json']['status']:16s} flags={r['flags']}")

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
