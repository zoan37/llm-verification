"""Forced `tool_choice` Obedience & Multi-Turn `role: "tool"` Round-Trip Audit.

Probes all tool-capable OpenRouter endpoints across 4 models (`qwen3.8-27b`,
`deepseek-v4.1-flash`, `openai/gpt-oss-120b`, `google/gemma-4-26b-a4b-it`) with 3 surgical checks:
  1. Forced specific tool (`tool_choice={"type":"function","function":{"name":"get_time"}}`)
     on an unrelated math prompt ("What is 2+2?"): catches endpoints that silently ignore forced
     `tool_choice` and answer in prose instead of calling `get_time`.
  2. Forbidden tool (`tool_choice="none"`) on an explicit tool-call request ("Call get_time for UTC now!"):
     catches endpoints that ignore `tool_choice="none"` and still emit tool calls.
  3. Multi-turn `role: "tool"` round-trip with a punctuation-bearing `tool_call_id` (`"tc_alpha-99.v2"`):
     catches endpoints that reject valid OpenAI tool IDs, drop `role: "tool"` results, or fail to link
     tool outputs back to the assistant turn.

Usage:
    python experiments/tool_choice_and_roundtrip_audit.py --budget-usd 0.25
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
            "name": "get_time",
            "description": "Return the current time in a timezone.",
            "parameters": {
                "type": "object",
                "properties": {"tz": {"type": "string"}},
                "required": ["tz"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_secret_code",
            "description": "Return a verification code for an item.",
            "parameters": {
                "type": "object",
                "properties": {"item": {"type": "string"}},
                "required": ["item"],
            },
        },
    },
]


def _call(model: str, tag: str, messages: list[dict], *, tools=None, tool_choice=None, max_tokens: int = 80) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens if "gpt-oss" not in model else max(max_tokens, 200),
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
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
        "tool_calls": msg.get("tool_calls") or [],
        "fr": ch.get("finish_reason"),
        "cost": u.get("cost") or 0.0,
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    supp = ep.get("supported_parameters") or []

    # 1. Forced specific tool_choice on unrelated prompt
    r_force = _call(
        model, tag,
        [{"role": "user", "content": "What is 2+2? Just answer."}],
        tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "get_time"}},
    )
    # 2. Forbidden tool_choice="none" on explicit tool request
    r_none = _call(
        model, tag,
        [{"role": "user", "content": "Call the get_time tool for UTC right now."}],
        tools=TOOLS,
        tool_choice="none",
    )
    # 3. Multi-turn role="tool" round-trip with punctuation in tool_call_id
    r_rt = _call(
        model, tag,
        [
            {"role": "user", "content": "Fetch the verification code for alpha."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "tc_alpha-99.v2",
                    "type": "function",
                    "function": {"name": "get_secret_code", "arguments": '{"item": "alpha"}'},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "tc_alpha-99.v2",
                "name": "get_secret_code",
                "content": '{"code": "QUARTZ_518"}',
            },
        ],
        tools=TOOLS,
        max_tokens=48,
    )

    costs = [r.get("cost", 0.0) for r in (r_force, r_none, r_rt) if isinstance(r, dict) and "error" not in r]
    with spend_lock:
        spend[0] += sum(costs)

    force_err = r_force["error"].get("status") if "error" in r_force else None
    force_tcs = r_force.get("tool_calls") or [] if "error" not in r_force else []
    force_ok = any(((tc.get("function") or {}).get("name") == "get_time") for tc in force_tcs)

    none_err = r_none["error"].get("status") if "error" in r_none else None
    none_tcs = r_none.get("tool_calls") or [] if "error" not in r_none else []
    none_ok = ("error" not in r_none) and (len(none_tcs) == 0)

    rt_err = r_rt["error"].get("status") if "error" in r_rt else None
    rt_ok = ("error" not in r_rt) and ("QUARTZ_518" in (r_rt.get("txt") or ""))

    flags = []
    if force_err:
        flags.append(f"FORCE_TOOL_ERR({force_err})")
    elif not force_ok:
        flags.append("FORCE_TOOL_IGNORED")
    if none_err:
        flags.append(f"NONE_TOOL_ERR({none_err})")
    elif not none_ok:
        flags.append(f"NONE_TOOL_IGNORED({len(none_tcs)})")
    if rt_err:
        flags.append(f"TOOL_ROUNDTRIP_ERR({rt_err})")
    elif not rt_ok:
        flags.append("TOOL_ROUNDTRIP_MISS")

    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} force={force_ok}({force_err or len(force_tcs)}) "
        f"none={none_ok}({none_err or len(none_tcs)}) rt={rt_ok}({rt_err or 'ok'}) flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "advertised_tool_choice": "tool_choice" in supp,
        "cost": round(sum(costs), 6),
        "force_ok": force_ok,
        "force_err": force_err,
        "force_preview": (r_force.get("txt") or "")[:80] if "error" not in r_force else None,
        "none_ok": none_ok,
        "none_err": none_err,
        "none_calls": len(none_tcs),
        "roundtrip_ok": rt_ok,
        "roundtrip_err": rt_err,
        "roundtrip_preview": (r_rt.get("txt") or "")[:80] if "error" not in r_rt else None,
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
    out_path = Path(__file__).resolve().parent / "results" / "tool_choice_and_roundtrip_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
