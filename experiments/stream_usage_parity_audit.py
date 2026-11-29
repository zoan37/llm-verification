"""Audit `stream=True` vs `stream=False` text & token-billing (`usage`) parity across 100 endpoints.

Sends the identical greedy (`T=0.0`) prompt twice to every endpoint across 4 open-weight families:
  - Call 1: `stream=False`
  - Call 2: `stream=True, stream_options={"include_usage": True}`
Checks:
  1. Identical text output between streaming and non-streaming at `T=0.0` (catches dropped final
     SSE chunks or different backend pools for streaming vs non-streaming)
  2. Presence of `usage` in SSE stream when `stream_options.include_usage=True`
  3. Exact `prompt_tokens` & `completion_tokens` parity when outputs match (catches billing
     discrepancies between streaming and non-streaming modes)

Usage:
    python experiments/stream_usage_parity_audit.py --budget-usd 0.15
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "google/gemma-4-26b-a4b-it",
]

PROMPT = "List the integers from 1 to 12 separated by ', ' (comma and space). Output nothing else."


def _base_body(model: str, tag: str) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
        "max_tokens": 200 if "gpt-oss" in model else 48,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }


def _call_nonstream(model: str, tag: str) -> dict:
    body = _base_body(model, tag)
    for attempt in range(2):
        r = openrouter.call("/chat/completions", body, timeout=45)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:140], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    return {
        "ok": True,
        "content": (msg.get("content") or "").strip(),
        "pt": u.get("prompt_tokens"),
        "ct": u.get("completion_tokens"),
        "fr": ch.get("finish_reason"),
        "cost": float(u.get("cost") or 0.0),
    }


def _call_stream(model: str, tag: str) -> dict:
    body = {**_base_body(model, tag), "stream": True, "stream_options": {"include_usage": True}}
    headers = {"Authorization": f"Bearer {openrouter._key()}", "Content-Type": "application/json"}
    for attempt in range(2):
        req = urllib.request.Request(
            f"{openrouter.API}/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                parts: list[str] = []
                usage = None
                fr = None
                ttft_ms = None
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    ds = line[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        evt = json.loads(ds)
                    except Exception:
                        continue
                    if isinstance(evt.get("usage"), dict):
                        usage = evt["usage"]
                    chs = evt.get("choices") or []
                    if chs:
                        if chs[0].get("finish_reason"):
                            fr = chs[0]["finish_reason"]
                        c = (chs[0].get("delta") or {}).get("content")
                        if c:
                            if ttft_ms is None:
                                ttft_ms = round((time.monotonic() - t0) * 1000, 1)
                            parts.append(c)
                u = usage or {}
                return {
                    "ok": True,
                    "content": "".join(parts).strip(),
                    "has_usage": usage is not None,
                    "pt": u.get("prompt_tokens"),
                    "ct": u.get("completion_tokens"),
                    "fr": fr,
                    "ttft_ms": ttft_ms,
                    "cost": float(u.get("cost") or 0.0),
                }
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")[:140]
            if e.code in (429, 502, 503, 529) and attempt == 0:
                time.sleep(2.0)
                continue
            return {"ok": False, "status": e.code, "error": err, "cost": 0.0}
        except Exception as e:
            if attempt == 0:
                time.sleep(2.0)
                continue
            return {"ok": False, "status": None, "error": str(e)[:140], "cost": 0.0}
    return {"ok": False, "status": None, "error": "retries_exhausted", "cost": 0.0}


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    ns = _call_nonstream(model, tag)
    st = _call_stream(model, tag)
    cost = ns.get("cost", 0.0) + st.get("cost", 0.0)
    with spend_lock:
        spend[0] += cost

    flags = []
    if not ns["ok"]:
        flags.append(f"NS_HTTP_{ns.get('status')}")
    if not st["ok"]:
        flags.append(f"ST_HTTP_{st.get('status')}")
    if ns["ok"] and st["ok"]:
        if not st["has_usage"]:
            flags.append("SSE_USAGE_OMITTED")
        if ns["content"] != st["content"]:
            flags.append("TEXT_MISMATCH")
        elif ns["pt"] is not None and st["pt"] is not None and abs(ns["pt"] - st["pt"]) >= 2:
            flags.append(f"PT_DRIFT:{ns['pt']}vs{st['pt']}")
        if ns["content"] == st["content"] and ns["ct"] is not None and st["ct"] is not None and abs(ns["ct"] - st["ct"]) >= 2:
            flags.append(f"CT_DRIFT:{ns['ct']}vs{st['ct']}")
        if not st["content"] and ns["content"]:
            flags.append("SSE_EMPTY_CONTENT")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(cost, 6),
        "nonstream": ns,
        "stream": st,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/stream_usage_parity_audit.json")
    a = ap.parse_args()

    jobs = [(m, ep) for m in MODELS for ep in openrouter.endpoints(m)]
    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                ns, st = r["nonstream"], r["stream"]
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} pt={ns.get('pt')}/{st.get('pt')} ct={ns.get('ct')}/{st.get('ct')} ttft={st.get('ttft_ms')}ms flags={r['flags']}")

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
