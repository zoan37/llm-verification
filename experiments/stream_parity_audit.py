"""Streaming vs. Non-Streaming Parity Audit (`stream: false` vs `stream: true`).

Most apps stream (`stream: true`); most evals don't (`stream: false`). Compares both modes
back-to-back on the exact same reasoning-enabled algebra prompt across DeepSeek V4.1 Flash,
Qwen3.8-27B, and Kimi K3 to catch:
  - Streaming-only `<think>` tag leaks into `delta.content`
  - Streaming-only missing/zero `usage` or token-count discrepancies vs. non-streaming
  - Streaming-only dropped `reasoning` field (provider bills reasoning tokens without streaming them!)
  - Cost mismatches between streaming and non-streaming.

Usage:
    python experiments/stream_parity_audit.py --budget-usd 0.25
"""

from __future__ import annotations

import argparse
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

PROMPT = "What is 19 * 14 - 37? Reply with ONLY the single integer."


def call_nonstream(model: str, tag: str) -> dict:
    r = openrouter.call(
        "/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 300,
            "temperature": 0,
            "usage": {"include": True},
            "reasoning": {"effort": "low"},
            "provider": {"order": [tag], "allow_fallbacks": False},
        },
        timeout=60,
    )
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    content = msg.get("content") or ""
    reas = openrouter.reasoning_of(msg) or ""
    return {
        "ptok": u.get("prompt_tokens"),
        "ctok": u.get("completion_tokens"),
        "rtok": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost": u.get("cost"),
        "clen": len(content),
        "rlen": len(reas),
        "think_leak": "<think>" in content or "</think>" in content,
        "ok": "229" in content,
        "content": content[:80],
    }


def call_stream(model: str, tag: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 300,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning": {"effort": "low"},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    headers = {
        "Authorization": f"Bearer {openrouter._key()}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Title": "llm-verification stream parity",
    }
    req = urllib.request.Request(openrouter.API + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    c_parts, r_parts = [], []
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    ev = json.loads(payload)
                except Exception:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"].get("completion_tokens") is not None:
                    usage = ev["usage"]
                ch = ev.get("choices")
                if isinstance(ch, list) and ch and isinstance(ch[0], dict):
                    delta = ch[0].get("delta") or {}
                    if delta.get("content"):
                        c_parts.append(delta["content"])
                    rp = delta.get("reasoning") or delta.get("reasoning_content")
                    if isinstance(rp, str) and rp:
                        r_parts.append(rp)
    except urllib.error.HTTPError as e:
        return {"error": {"status": e.code}}
    except Exception as e:
        return {"error": {"status": repr(e)[:50]}}

    content = "".join(c_parts)
    reas = "".join(r_parts)
    u = usage or {}
    return {
        "has_usage": usage is not None,
        "ptok": u.get("prompt_tokens"),
        "ctok": u.get("completion_tokens"),
        "rtok": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost": u.get("cost"),
        "clen": len(content),
        "rlen": len(reas),
        "think_leak": "<think>" in content or "</think>" in content,
        "ok": "229" in content,
        "content": content[:80],
    }


def probe_ep(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    out = {"tag": tag}
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget"
            return out
    ns = call_nonstream(model, tag)
    st = call_stream(model, tag)
    for x in (ns, st):
        c = x.get("cost")
        if isinstance(c, (int, float)):
            with spend_lock:
                spend[0] += float(c)
    out["nonstream"] = ns
    out["stream"] = st
    flags = []
    if "error" not in ns and "error" not in st:
        if st.get("think_leak") and not ns.get("think_leak"):
            flags.append("STREAM_ONLY_THINK_LEAK")
        elif st.get("think_leak"):
            flags.append("BOTH_THINK_LEAK")
        if not st.get("has_usage"):
            flags.append("STREAM_NO_USAGE")
        if (ns.get("rlen") or 0) >= 40 and (st.get("rlen") or 0) == 0:
            flags.append("STREAM_DROPPED_REASONING")
        if (st.get("rlen") or 0) >= 40 and (ns.get("rlen") or 0) == 0:
            flags.append("NONSTREAM_DROPPED_REASONING")
        if isinstance(ns.get("ptok"), int) and isinstance(st.get("ptok"), int) and abs(ns["ptok"] - st["ptok"]) >= 5:
            flags.append(f"PTOK_DIFF({ns['ptok']}vs{st['ptok']})")
        if isinstance(ns.get("rtok"), int) and isinstance(st.get("rtok"), int) and abs(ns["rtok"] - st["rtok"]) >= 15 and abs((ns.get("ctok") or 0) - (st.get("ctok") or 0)) <= 5:
            flags.append(f"RTOK_ACCOUNTING_DIFF({ns['rtok']}vs{st['rtok']})")
        if ns.get("ok") and not st.get("ok"):
            flags.append("STREAM_WRONG_ANS")
    out["flags"] = flags
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-27b", "moonshotai/kimi-k3"])
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/stream_parity_audit.json")
    a = ap.parse_args()

    spend = [0.0]
    spend_lock = threading.Lock()
    report = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}

    for model in a.models:
        eps = openrouter.endpoints(model)
        print(f"\n=== {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: probe_ep(model, ep, spend_lock, spend, a.budget_usd), eps))
        report["models"][model] = rows
        for r in rows:
            if r.get("flags"):
                ns, st = r["nonstream"], r["stream"]
                print(
                    f"  {r['tag']:26s} {' '.join(r['flags'])} | NS(pt={ns.get('ptok')},ct={ns.get('ctok')},rt={ns.get('rtok')},rl={ns.get('rlen')}) "
                    f"vs ST(pt={st.get('ptok')},ct={st.get('ctok')},rt={st.get('rtok')},rl={st.get('rlen')})",
                    flush=True,
                )

    report["total_spend_usd"] = round(spend[0], 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
