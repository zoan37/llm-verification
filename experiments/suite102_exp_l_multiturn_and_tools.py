#!/usr/bin/env python3
"""
Suite 102 Experiment L — Deep 12-Turn Alternating System+User/Assistant Chat
& Multi-Turn Tool-Call/Tool-Result Loop Audit Across Live OpenRouter Providers.

Tests:
  Part 1 (12-Turn Alternating System + User/Assistant Trajectory):
    System prompt sets a strict formatting & constraint rule + 5 alternating
    user/assistant pairs plant 5 distinct operational facts across turns 1..10.
    Turn 11 asks the model to synthesize all 5 facts while obeying the system rule.
    Collects exact replies (T=0, reasoning disabled) across 9 live endpoints:
      deepseek, deepinfra/fp8, fireworks/ultrafast, parasail/fp8, inferact-vllm,
      tenstorrent/fp8, alibaba, relace/prime, featherless/fp8
    Saves raw replies AND a scoring manifest ready for our 2x B200 referee!
  Part 2 (Multi-Turn Tool-Call -> Tool-Result -> Second Tool-Call -> Final Answer):
    Tests genuine multi-step agentic tool orchestration across 7 tool-capable endpoints
    (including alibaba, which scored 1/2 in Wave 1 parallel tool calling!).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash-1214"
_KEY_FILE = Path.home() / ".config" / "openrouter" / "api-key"
API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip() or (_KEY_FILE.read_text().strip() if _KEY_FILE.exists() else "")
OUT_PATH = Path.home() / "suite102" / "exp_l_multiturn_and_tools.json"

TARGETS_CHAT = [
    "deepseek",
    "deepinfra/fp8",
    "fireworks/ultrafast",
    "parasail/fp8",
    "inferact-vllm",
    "tenstorrent/fp8",
    "alibaba",
    "relace/prime",
    "featherless/fp8",
]

TARGETS_TOOLS = [
    "deepseek",
    "deepinfra/fp8",
    "fireworks/ultrafast",
    "parasail/fp8",
    "alibaba",
    "relace/prime",
    "featherless/fp8",
]


def call_or(tag: str, messages: list[dict], *, max_tokens: int = 160, temperature: float = 0.0, tools: list[dict] | None = None, timeout: int = 90):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning": {"enabled": False},
        "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
        "usage": {"include": True},
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    t0 = time.time()
    try:
        r = requests.post(
            URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://zoan.space/llm-verification/",
                "X-Title": "llm-verification Suite 102 Exp L",
            },
            json=payload,
            timeout=timeout,
        )
        dt = time.time() - t0
        if r.status_code != 200:
            return {"ok": False, "status": r.status_code, "error": r.text[:300], "dt": round(dt, 3)}
        j = r.json()
        ch = j["choices"][0]
        msg = ch.get("message") or {}
        return {
            "ok": True,
            "status": 200,
            "dt": round(dt, 3),
            "text": msg.get("content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": ch.get("finish_reason"),
            "usage": j.get("usage") or {},
        }
    except Exception as e:
        return {"ok": False, "status": -1, "error": repr(e), "dt": round(time.time() - t0, 3)}


# Part 1: 12-message (system + 5 alternating user/assistant pairs + final user turn) conversation
MULTITURN_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are an incident-response coordinator. Rules: "
            "(1) Always begin your final summary line with the exact prefix `INCIDENT_SUM:` "
            "(2) Never use bullet points; write concise plain sentences. "
            "(3) End every reply with the exact tag `[ACK-7741]`."
        ),
    },
    {"role": "user", "content": "Turn 1: Cluster Alpha in us-west-2 reported 14 dropped frames on shard-03 at 01:12 UTC. Acknowledge briefly."},
    {"role": "assistant", "content": "Logged Cluster Alpha (us-west-2): 14 dropped frames on shard-03 at 01:12 UTC. [ACK-7741]"},
    {"role": "user", "content": "Turn 2: Database replica db-blue-09 experienced a 230 ms failover pause at 01:19 UTC. Note the exact latency."},
    {"role": "assistant", "content": "Recorded replica db-blue-09 failover pause of 230 ms at 01:19 UTC. [ACK-7741]"},
    {"role": "user", "content": "Turn 3: Edge cache node edge-fra-12 hit 87 percent memory utilization and evicted 42 keys at 01:25 UTC."},
    {"role": "assistant", "content": "Noted edge-fra-12 at 87 percent memory with 42 evicted keys at 01:25 UTC. [ACK-7741]"},
    {"role": "user", "content": "Turn 4: Payment queue worker pay-04 retried 9 invoices after a TLS handshake timeout at 01:33 UTC."},
    {"role": "assistant", "content": "Tracked worker pay-04 retrying 9 invoices following a TLS handshake timeout at 01:33 UTC. [ACK-7741]"},
    {"role": "user", "content": "Turn 5: Telemetry collector tel-02 recovered 118 buffered spans from local disk at 01:41 UTC."},
    {"role": "assistant", "content": "Confirmed collector tel-02 recovered 118 buffered spans from disk at 01:41 UTC. [ACK-7741]"},
    {
        "role": "user",
        "content": (
            "Final Turn (Turn 6): Summarize all five incidents in chronological order naming each host/component, "
            "and compute the exact integer sum of the five integer counts (dropped frames + failover ms + evicted keys + retried invoices + recovered spans = 14 + 230 + 42 + 9 + 118). "
            "Follow all rules from your system prompt strictly."
        ),
    },
]
EXPECTED_MULTITURN_SUM = 14 + 230 + 42 + 9 + 118  # = 413

# Part 2: Multi-step tool-calling schema & simulated deterministic tool executor
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_service_metric",
            "description": "Fetch the latest numeric metric value for a service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Service name, e.g. 'billing' or 'search'"},
                    "metric": {"type": "string", "description": "Metric name, e.g. 'p99_ms' or 'error_rate'"},
                },
                "required": ["service", "metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_slo_budget",
            "description": "Fetch the allowed SLO threshold for a service metric.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "metric": {"type": "string"},
                },
                "required": ["service", "metric"],
            },
        },
    },
]

TOOL_DB = {
    ("get_service_metric", "billing", "p99_ms"): {"value": 412, "unit": "ms"},
    ("get_service_metric", "search", "p99_ms"): {"value": 185, "unit": "ms"},
    ("get_slo_budget", "billing", "p99_ms"): {"threshold": 350, "unit": "ms"},
    ("get_slo_budget", "search", "p99_ms"): {"threshold": 250, "unit": "ms"},
}


def run_part1():
    print("\n=== PART 1: 12-Message Alternating System + User/Assistant Chat ===", flush=True)
    out = {}
    for tag in TARGETS_CHAT:
        res = call_or(tag, MULTITURN_MESSAGES, max_tokens=220, temperature=0.0)
        txt = res.get("text", "")
        has_prefix = "INCIDENT_SUM:" in txt
        has_ack = "[ACK-7741]" in txt
        no_bullets = ("\n- " not in txt) and ("\n* " not in txt)
        hosts = ["shard-03", "db-blue-09", "edge-fra-12", "pay-04", "tel-02"]
        hosts_found = sum(1 for h in hosts if h in txt)
        sum_ok = str(EXPECTED_MULTITURN_SUM) in txt
        out[tag] = {
            "ok": res["ok"],
            "dt": res["dt"],
            "prompt_tokens": (res.get("usage") or {}).get("prompt_tokens"),
            "completion_tokens": (res.get("usage") or {}).get("completion_tokens"),
            "has_prefix": has_prefix,
            "has_ack": has_ack,
            "no_bullets": no_bullets,
            "hosts_found": hosts_found,
            "sum_ok": sum_ok,
            "all_rules_ok": bool(res["ok"] and has_prefix and has_ack and no_bullets and hosts_found == 5 and sum_ok),
            "text": txt,
            "error": res.get("error"),
        }
        print(
            f"  {tag:20s} | ok={res['ok']} ptok={out[tag]['prompt_tokens']} dt={res['dt']}s | "
            f"hosts={hosts_found}/5 sum413={sum_ok} pfx={has_prefix} ack={has_ack} nobul={no_bullets} | ALL={out[tag]['all_rules_ok']}",
            flush=True,
        )
    return out


def run_part2():
    print("\n=== PART 2: Multi-Turn Tool-Call -> Tool-Result -> Final Synthesis Loop ===", flush=True)
    out = {}
    for tag in TARGETS_TOOLS:
        msgs = [
            {
                "role": "system",
                "content": "Use the provided tools to check metrics and SLO budgets before answering. Be concise.",
            },
            {
                "role": "user",
                "content": (
                    "Check p99_ms for both 'billing' and 'search', and also fetch the p99_ms SLO threshold for both services. "
                    "Then state which service violated its SLO and by exactly how many milliseconds."
                ),
            },
        ]
        rounds = []
        final_text = ""
        total_tool_calls = 0
        ok = True
        err = None
        for rd in range(4):
            res = call_or(tag, msgs, max_tokens=200, temperature=0.0, tools=TOOLS_SCHEMA)
            if not res["ok"]:
                ok = False
                err = res.get("error")
                break
            tcs = res.get("tool_calls") or []
            rounds.append({"round": rd, "n_tool_calls": len(tcs), "finish_reason": res.get("finish_reason"), "dt": res["dt"]})
            if not tcs:
                final_text = res.get("text", "")
                break
            total_tool_calls += len(tcs)
            # Append assistant message with tool_calls
            msgs.append({"role": "assistant", "content": res.get("text") or None, "tool_calls": tcs})
            # Execute each tool deterministically and append role="tool" responses
            for tc in tcs:
                fn = (tc.get("function") or {}).get("name", "")
                try:
                    args = json.loads((tc.get("function") or {}).get("arguments") or "{}")
                except Exception:
                    args = {}
                key = (fn, str(args.get("service", "")).lower(), str(args.get("metric", "")).lower())
                val = TOOL_DB.get(key, {"error": f"unknown key {key}"})
                msgs.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{rd}"),
                    "content": json.dumps(val),
                })
        # Expected: billing violated SLO (412 vs 350 -> by 62 ms)
        billing_ok = "billing" in final_text.lower()
        diff_ok = "62" in final_text
        out[tag] = {
            "ok": ok,
            "n_rounds": len(rounds),
            "total_tool_calls": total_tool_calls,
            "rounds": rounds,
            "billing_ok": billing_ok,
            "diff_62_ok": diff_ok,
            "full_loop_pass": bool(ok and total_tool_calls >= 2 and billing_ok and diff_ok),
            "final_text": final_text[:300],
            "error": err,
        }
        print(
            f"  {tag:20s} | ok={ok} rounds={len(rounds)} tool_calls={total_tool_calls} | billing={billing_ok} diff62={diff_ok} | PASS={out[tag]['full_loop_pass']} | err={err}",
            flush=True,
        )
    return out


def main():
    assert API_KEY, "Missing OpenRouter API key!"
    t0 = time.time()
    res = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "part1_multiturn_12msg": run_part1(),
        "part2_multiturn_tools": run_part2(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\nDONE Exp L in {res['elapsed_s']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
