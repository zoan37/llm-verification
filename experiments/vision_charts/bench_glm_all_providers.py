#!/usr/bin/env python3
"""Sweep ALL live OpenRouter endpoints for z-ai/glm-5.3-flash: vision token count (downscaling), Chart B precision, latency, cost, and OpenRouter stats.

Requires:
    export OPENROUTER_API_KEY="sk-or-..."
    python3 bench_glm_all_providers.py [--llm-verification-json /path/to/results/vision/z-ai__glm-5.3-flash.json]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench_chart_vision import CHARTS_DIR, PROMPT_CHART_B, grade_b, parse_json_reply

BASE_DIR = Path(__file__).resolve().parent
API_URL = "https://openrouter.ai/api/v1/chat/completions"
ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/z-ai/glm-5.3-flash/endpoints"


def fetch_endpoints() -> list[dict]:
    with urllib.request.urlopen(ENDPOINTS_URL, timeout=15) as r:
        return json.loads(r.read().decode())["data"]["endpoints"]


def call_ep(api_key: str, tag: str, img_url: str) -> dict:
    body = {
        "model": "z-ai/glm-5.3-flash",
        "temperature": 0.0,
        "max_tokens": 1600,
        "reasoning": {"enabled": True, "effort": "low"},
        "provider": {"order": [tag], "allow_fallbacks": False},
        "usage": {"include": True},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT_CHART_B},
                    {"type": "image_url", "image_url": {"url": img_url, "detail": "high"}},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            d = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "error": e.read().decode("utf-8", errors="replace")[:180], "ms": round((time.perf_counter() - t0) * 1000)}
    except Exception as e:
        return {"ok": False, "status": 0, "error": f"{type(e).__name__}: {e}", "ms": round((time.perf_counter() - t0) * 1000)}
    ms = round((time.perf_counter() - t0) * 1000)
    if "error" in d:
        return {"ok": False, "status": d["error"].get("code"), "error": str(d["error"])[:180], "ms": ms}
    c0 = (d.get("choices") or [{}])[0]
    m = c0.get("message") or {}
    u = d.get("usage") or {}
    content = m.get("content") or ""
    return {
        "ok": True,
        "provider": d.get("provider"),
        "finish_reason": c0.get("finish_reason"),
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "cost": float(u.get("cost") or 0.0),
        "ms": ms,
        "grade": grade_b(parse_json_reply(content)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-verification-json", type=Path, default=None, help="Optional path to llm-verification results/vision/z-ai__glm-5.3-flash.json")
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY in the environment before running.")

    eps = fetch_endpoints()
    lv = json.loads(args.llm_verification_json.read_text()).get("endpoints", {}) if args.llm_verification_json and args.llm_verification_json.exists() else {}
    url_b = "data:image/png;base64," + base64.b64encode((CHARTS_DIR / "chart_b_btc_2560x1440.png").read_bytes()).decode()

    print(f"Probing {len(eps)} live OpenRouter endpoints for z-ai/glm-5.3-flash on Chart B (2560x1440, detail='high', effort='low')...\n")

    def _run(ep):
        tag = ep["tag"]
        res = call_ep(api_key, tag, url_b)
        p = ep.get("pricing") or {}
        lv_row = lv.get(tag.replace("/", "__")) or lv.get(tag.split("/")[0])
        return {
            "tag": tag,
            "provider_name": ep.get("provider_name"),
            "quantization": ep.get("quantization"),
            "price_in_1m": round(float(p.get("prompt") or 0) * 1e6, 4),
            "price_out_1m": round(float(p.get("completion") or 0) * 1e6, 4),
            "uptime_1d": ep.get("uptime_last_1d"),
            "lv_tok_1536": lv_row.get("prompt_tokens_median") if isinstance(lv_row, dict) and "error" not in lv_row else None,
            "lv_9px": lv_row.get("band_accuracy", {}).get("9") if isinstance(lv_row, dict) and "error" not in lv_row else None,
            "probe": res,
        }

    with ThreadPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(_run, eps))

    total_cost = sum(r["probe"].get("cost", 0.0) for r in rows)
    rows.sort(key=lambda r: (2, 0, 999999, 999999) if not r["probe"].get("ok") else (0, -(r["probe"]["grade"].get("score") or 0), r["probe"]["grade"].get("horiz_mae") or 999999, r["probe"].get("ms", 999999)))

    print(f"{'tag':24s} {'quant':7s} {'$/M in/out':13s} {'up1d':5s} {'pt2560':6s} {'score':7s} {'hMAE':6s} {'dMAE':6s} {'ms':6s} {'cost':8s} status")
    print("-" * 115)
    for r in rows:
        pr = r["probe"]
        pin_out = f"{r['price_in_1m']:.3f}/{r['price_out_1m']:.3f}"
        up = f"{r['uptime_1d']:.0f}%" if r["uptime_1d"] is not None else "  - "
        if not pr.get("ok"):
            print(f"{r['tag']:24s} {str(r['quantization']):7s} {pin_out:13s} {up:5s} {'ERR':>6s} {'-':>7s} {'-':>6s} {'-':>6s} {pr['ms']:6d} {'$0':>8s} ERR({pr['status']})")
        else:
            g = pr["grade"]
            sc = f"{g['score']:.1f}/10" if g.get("valid") else "INVALID"
            hm = f"${g['horiz_mae']:.0f}" if g.get("horiz_mae") is not None else "-"
            dm = f"${g['diag_mae']:.0f}" if g.get("diag_mae") is not None else "-"
            flag = "DOWNSCALED!" if pr["prompt_tokens"] < 4000 else "ok"
            print(f"{r['tag']:24s} {str(r['quantization']):7s} {pin_out:13s} {up:5s} {pr['prompt_tokens']:6d} {sc:>7s} {hm:>6s} {dm:>6s} {pr['ms']:6d} ${pr['cost']:7.5f} {flag}")

    out_path = BASE_DIR / "results" / "glm_all_providers_audit_repro.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"total_cost_usd": round(total_cost, 5), "endpoints": rows}, indent=2))
    print(f"\nTotal spend across {len(rows)} endpoints: ${total_cost:.4f}. Saved to {out_path}")


if __name__ == "__main__":
    main()
