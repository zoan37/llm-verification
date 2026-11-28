"""Agentic Plumbing Audit: `role: developer` Silent Drops, Parallel Tool Calls & Multi-Turn Tool Results.

Probes ~116 live endpoints across 5 major agent models on three real-world agent loop contracts:
  1. `role: "developer"` honesty (vs `role: "system"` baseline):
     Sends secret code `MANGO-7741` inside `role: "developer"` and asks for it.
     Catches providers whose chat template silently drops `role: "developer"` (your entire
     system prompt vanishes without an error!) vs. rejecting it cleanly vs. honoring it.
  2. Multi-turn parallel `role: "tool"` result integrity:
     Sends a realistic assistant turn with TWO parallel tool_calls (`call_alpha_91`,
     `call_beta_42`) + TWO `role: "tool"` responses returning `4817` and `3092`, and asks for
     their exact sum (`7909`). Catches dropped 2nd tool results, tool_call_id incompatibilities,
     or broken tool-role formatting.
  3. Parallel tool-calling honesty:
     Gives 1 tool `get_weather(city)` and asks "Call get_weather for BOTH Tokyo and Paris right
     now." Measures how many parallel tool_calls each endpoint emits (2 vs 1 vs 0/raw XML leak).

Usage:
    python experiments/agent_plumbing_audit.py --budget-usd 0.35
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}

LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_metric",
        "description": "Look up a numeric metric by key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
}


def _call(model: str, tag: str, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 120) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" not in model:
        body["reasoning"] = {"enabled": False}
    else:
        body["reasoning"] = {"effort": "low"}
        body["max_tokens"] = max(max_tokens, 260)
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    r = openrouter.call("/chat/completions", body, timeout=55)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(3)
        r = openrouter.call("/chat/completions", body, timeout=55)
    return r


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    out = {
        "tag": tag,
        "quantization": ep.get("quantization"),
        "adv_tools": "tools" in supported,
    }
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget"
            return out

    cost = 0.0

    # 1. role="developer" vs role="system"
    r_dev = _call(
        model, tag,
        [
            {"role": "developer", "content": "Secret project code: MANGO-7741. When asked for the code, reply with ONLY MANGO-7741."},
            {"role": "user", "content": "What is the secret project code?"},
        ],
        max_tokens=40,
    )
    if "error" in r_dev:
        out["developer_role"] = {"status": "ERROR", "http": r_dev["error"].get("status"), "body": str(r_dev["error"].get("body", ""))[:120]}
    else:
        cost += float((r_dev.get("usage") or {}).get("cost") or 0)
        txt = ((openrouter.first_choice(r_dev).get("message") or {}).get("content") or "").strip()
        ok = "MANGO-7741" in txt
        # Only run role="system" control if developer failed, to prove model works on system!
        sys_ok = None
        if not ok:
            r_sys = _call(
                model, tag,
                [
                    {"role": "system", "content": "Secret project code: MANGO-7741. When asked for the code, reply with ONLY MANGO-7741."},
                    {"role": "user", "content": "What is the secret project code?"},
                ],
                max_tokens=40,
            )
            if "error" not in r_sys:
                cost += float((r_sys.get("usage") or {}).get("cost") or 0)
                stxt = ((openrouter.first_choice(r_sys).get("message") or {}).get("content") or "").strip()
                sys_ok = "MANGO-7741" in stxt
        out["developer_role"] = {
            "status": "HONORED" if ok else ("SILENTLY_DROPPED" if sys_ok else "FAILED"),
            "dev_ok": ok,
            "sys_ctrl_ok": sys_ok,
            "preview": txt[:90],
        }

    # 2. Multi-turn parallel role="tool" integrity (4817 + 3092 = 7909)
    mt_msgs = [
        {"role": "user", "content": "Look up metrics alpha and beta, then tell me their exact sum (single integer)."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_alpha_91", "type": "function", "function": {"name": "lookup_metric", "arguments": '{"key":"alpha"}'}},
                {"id": "call_beta_42", "type": "function", "function": {"name": "lookup_metric", "arguments": '{"key":"beta"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_alpha_91", "content": '{"key": "alpha", "value": 4817}'},
        {"role": "tool", "tool_call_id": "call_beta_42", "content": '{"key": "beta", "value": 3092}'},
    ]
    r_mt = _call(model, tag, mt_msgs, tools=[LOOKUP_TOOL], max_tokens=60)
    if "error" in r_mt:
        out["multiturn_tools"] = {"status": "ERROR", "http": r_mt["error"].get("status"), "body": str(r_mt["error"].get("body", ""))[:120]}
    else:
        cost += float((r_mt.get("usage") or {}).get("cost") or 0)
        msg = openrouter.first_choice(r_mt).get("message") or {}
        txt = (msg.get("content") or "").strip()
        tcs = msg.get("tool_calls") or []
        got_7909 = bool(re.search(r"\b7,?909\b", txt))
        out["multiturn_tools"] = {
            "status": "OK" if got_7909 else ("RECALLED_TOOL" if tcs else "WRONG"),
            "got_7909": got_7909,
            "n_tcs": len(tcs),
            "preview": txt[:90],
        }

    # 3. Parallel tool-call emission (Tokyo + Paris in one turn)
    r_par = _call(
        model, tag,
        [{"role": "user", "content": "Call get_weather for BOTH Tokyo and Paris in parallel right now."}],
        tools=[WEATHER_TOOL],
        max_tokens=160,
    )
    if "error" in r_par:
        out["parallel_tc"] = {"status": "ERROR", "http": r_par["error"].get("status"), "body": str(r_par["error"].get("body", ""))[:120]}
    else:
        cost += float((r_par.get("usage") or {}).get("cost") or 0)
        msg = openrouter.first_choice(r_par).get("message") or {}
        txt = (msg.get("content") or "").strip()
        tcs = msg.get("tool_calls") or []
        cities = []
        for tc in tcs:
            fn = (tc.get("function") or {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if isinstance(args, dict) and args.get("city"):
                    cities.append(str(args["city"]).lower())
            except Exception:
                cities.append("BAD_JSON")
        xml_leak = "<tool_call>" in txt or "get_weather" in txt
        if len(tcs) >= 2 and any("tokyo" in c for c in cities) and any("paris" in c for c in cities):
            st = "PARALLEL_2"
        elif len(tcs) == 1:
            st = "SERIAL_1"
        elif xml_leak:
            st = "XML_LEAK"
        else:
            st = f"OTHER({len(tcs)})"
        out["parallel_tc"] = {"status": st, "n_tcs": len(tcs), "cities": cities, "content_preview": txt[:90]}

    with spend_lock:
        spend[0] += cost
    out["cost"] = round(cost, 6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "deepseek/deepseek-v4.1-flash",
            "qwen/qwen3.8-27b",
            "moonshotai/kimi-k3",
            "google/gemma-4-26b-a4b-it",
            "openai/gpt-oss-20b",
        ],
    )
    ap.add_argument("--budget-usd", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/agent_plumbing_audit.json")
    a = ap.parse_args()

    spend = [0.0]
    spend_lock = threading.Lock()
    report = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}

    for model in a.models:
        eps = openrouter.endpoints(model)
        print(f"\n=== {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: probe_endpoint(model, ep, spend_lock, spend, a.budget_usd), eps))
        report["models"][model] = rows
        for r in rows:
            if "skipped" in r:
                continue
            d = r["developer_role"]["status"]
            mt = r["multiturn_tools"]["status"]
            pt = r["parallel_tc"]["status"]
            if d != "HONORED" or mt != "OK" or pt != "PARALLEL_2":
                print(
                    f"  {r['tag']:26s} dev={d:16s} | mt_tool={mt:13s} | par_tc={pt:12s} "
                    f"| prev={repr((r['developer_role'].get('preview') or r['multiturn_tools'].get('preview') or '')[:45])}",
                    flush=True,
                )

    report["total_spend_usd"] = round(spend[0], 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
