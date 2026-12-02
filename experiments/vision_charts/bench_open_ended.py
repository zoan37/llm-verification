#!/usr/bin/env python3
"""Open-ended (unprompted) chart reading benchmark on Chart B (2560x1440 BTCUSDT 1D, 4 drawn lines).

Requires:
    export OPENROUTER_API_KEY="sk-or-..."
    python3 bench_open_ended.py
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / "charts"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT_OPEN = (
    "What do you see on this chart? Identify the ticker, timeframe, current price, "
    "every drawn trendline or horizontal level (color, type, and exact price level), "
    "and what the setup looks like."
)


def call_or(api_key: str, model: str, image_url: str, prompt: str, *, provider=None, detail=None, reasoning=None, max_tokens=8000) -> dict:
    img_obj = {"url": image_url}
    if detail:
        img_obj["detail"] = detail
    body: dict = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "usage": {"include": True},
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": img_obj}]}],
    }
    if provider:
        body["provider"] = {"order": provider, "allow_fallbacks": False}
    if reasoning is not None:
        body["reasoning"] = reasoning
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            d = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "error": e.read().decode("utf-8", errors="replace")[:200], "ms": round((time.perf_counter() - t0) * 1000)}
    except Exception as e:
        return {"ok": False, "status": 0, "error": str(e), "ms": round((time.perf_counter() - t0) * 1000)}
    ms = round((time.perf_counter() - t0) * 1000)
    if "error" in d:
        return {"ok": False, "status": d["error"].get("code"), "error": str(d["error"])[:200], "ms": ms}
    m = (d.get("choices") or [{}])[0].get("message") or {}
    u = d.get("usage") or {}
    return {
        "ok": True,
        "provider": d.get("provider"),
        "content": m.get("content") or "",
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "cost": float(u.get("cost") or 0.0),
        "ms": ms,
    }


def main():
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY in the environment before running.")

    chart_b_b64 = "data:image/png;base64," + base64.b64encode((CHARTS_DIR / "chart_b_btc_2560x1440.png").read_bytes()).decode()
    jobs = [
        ("ds4.1-flash (fireworks)", "deepseek/deepseek-v4.1-flash", ["fireworks"], None, None),
        ("ds4.1-flash (together)", "deepseek/deepseek-v4.1-flash", ["together"], None, None),
        ("ds4.1-flash (coreweave)", "deepseek/deepseek-v4.1-flash", ["coreweave/fp8"], None, None),
        ("claude-haiku-5.5", "anthropic/claude-haiku-5.5", None, None, None),
        ("claude-sonnet-5.5", "anthropic/claude-sonnet-5.5", None, None, None),
        ("gpt-5.6-luna (high)", "openai/gpt-5.6-luna", None, "high", None),
        ("glm-5.3-flash (together, low)", "z-ai/glm-5.3-flash", ["together"], "high", {"enabled": True, "effort": "low"}),
        ("grok-4.20", "x-ai/grok-4.20", None, None, None),
    ]

    total, results = 0.0, []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for label, r in ex.map(lambda j: (j[0], call_or(api_key, j[1], chart_b_b64, PROMPT_OPEN, provider=j[2], detail=j[3], reasoning=j[4])), jobs):
            total += r.get("cost", 0.0)
            results.append({"label": label, **r})
            if not r["ok"]:
                print(f"\n[{label}] ERR: {r['error']}")
                continue
            print(f"\n[{label}] pt={r['prompt_tokens']} ct={r['completion_tokens']} ms={r['ms']} cost=${r['cost']:.4f}")
            print(r["content"][:900].replace("\n", "\n  "))

    out_path = BASE_DIR / "results" / "bench_open_ended_repro.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"total_cost": round(total, 5), "results": results}, indent=2))
    print(f"\nTotal spend: ${total:.4f}. Saved to {out_path}")


if __name__ == "__main__":
    main()
