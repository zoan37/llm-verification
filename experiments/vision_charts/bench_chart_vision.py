#!/usr/bin/env python3
"""Head-to-head chart vision benchmark: DeepSeek V4.1 Flash token ceiling, Vertex downscaling, detail param, and frontier/open VLMs.

Requires:
    export OPENROUTER_API_KEY="sk-or-..."
    python3 bench_chart_vision.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / "charts"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT_CHART_A = """Inspect this trading chart carefully and return ONLY valid JSON (no markdown fences) with your exact readings of the chart and the drawn lines:
{
  "ticker": "<symbol>",
  "timeframe": "<timeframe>",
  "current_close": <number>,
  "cyan_horizontal_price": <number>,
  "orange_horizontal_price": <number>,
  "purple_dashed_horizontal_price": <number>,
  "yellow_diagonal_direction": "<ascending|descending>",
  "yellow_diagonal_start_price": <number>,
  "yellow_diagonal_right_edge_price": <number>,
  "price_vs_cyan": "<above|below>",
  "price_vs_yellow": "<above|below>",
  "pattern": "<short pattern name>"
}
Trace each colored line straight across to the right-side price axis for maximum precision."""

PROMPT_CHART_B = """Inspect this trading chart carefully and return ONLY valid JSON (no markdown fences) with your exact readings of the chart and the drawn lines:
{
  "ticker": "<symbol>",
  "timeframe": "<timeframe>",
  "current_close": <number>,
  "sky_blue_horizontal_price": <number>,
  "green_horizontal_price": <number>,
  "white_horizontal_price": <number>,
  "red_diagonal_direction": "<ascending|descending>",
  "red_diagonal_start_price": <number>,
  "red_diagonal_right_edge_price": <number>,
  "price_vs_red_diagonal": "<above|below>"
}
Trace each colored line straight across to the right-side price axis for maximum precision."""


def load_openrouter_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY in the environment before running.")
    return key


def b64_file(path: Path, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def b64_resized(path: Path, size: tuple[int, int]) -> str:
    im = Image.open(path).resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def call_openrouter(
    api_key: str,
    model: str,
    image_url: str,
    prompt: str,
    *,
    provider: list[str] | None = None,
    detail: str | None = None,
    reasoning: dict | None = None,
    max_tokens: int = 2500,
) -> dict:
    img_obj: dict = {"url": image_url}
    if detail is not None:
        img_obj["detail"] = detail
    body: dict = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "usage": {"include": True},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": img_obj},
                ],
            }
        ],
    }
    if provider:
        body["provider"] = {"order": provider, "allow_fallbacks": False}
    if reasoning is not None:
        body["reasoning"] = reasoning

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")[:260]
        return {"ok": False, "status": e.code, "error": msg, "ms": round((time.perf_counter() - t0) * 1000)}
    except Exception as e:
        return {"ok": False, "status": 0, "error": f"{type(e).__name__}: {e}", "ms": round((time.perf_counter() - t0) * 1000)}

    ms = round((time.perf_counter() - t0) * 1000)
    if "error" in data:
        return {"ok": False, "status": data["error"].get("code"), "error": str(data["error"])[:260], "ms": ms}
    msg = ((data.get("choices") or [{}])[0].get("message") or {})
    u = data.get("usage") or {}
    return {
        "ok": True,
        "provider": data.get("provider"),
        "model": data.get("model"),
        "content": msg.get("content") or "",
        "reasoning_chars": len(msg.get("reasoning") or msg.get("reasoning_content") or ""),
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "cost": float(u.get("cost") or 0.0),
        "ms": ms,
    }


def parse_json_reply(text: str) -> dict | None:
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _num(v) -> float | None:
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(re.sub(r"[,$\s]", "", v))
        except Exception:
            return None
    return None


def grade_a(parsed: dict | None) -> dict:
    if not parsed:
        return {"valid": False, "score": 0, "max_score": 11, "horiz_mae": None, "diag_mae": None, "details": {}}
    details, score = {}, 0.0
    if str(parsed.get("ticker", "")).upper().strip() == "NVDA":
        score += 1; details["ticker"] = "OK"
    else:
        details["ticker"] = f"got={parsed.get('ticker')}"
    if str(parsed.get("timeframe", "")).lower().strip() in ("4h", "4hr", "4 hours"):
        score += 1; details["tf"] = "OK"
    else:
        details["tf"] = f"got={parsed.get('timeframe')}"
    cc = _num(parsed.get("current_close"))
    if cc is not None and abs(cc - 145.60) <= 0.10:
        score += 1; details["close"] = "OK"
    else:
        details["close"] = f"got={cc}"
    h_errs = []
    for k, truth in [("cyan_horizontal_price", 148.50), ("orange_horizontal_price", 134.25), ("purple_dashed_horizontal_price", 154.00)]:
        val = _num(parsed.get(k))
        err = abs(val - truth) if val is not None else 99.0
        h_errs.append(err)
        score += 1 if err <= 0.60 else (0.5 if err <= 1.25 else 0)
        details[k.split("_")[0]] = f"{val}(err={err:.2f})"
    d_errs = []
    for k, truth in [("yellow_diagonal_start_price", 126.00), ("yellow_diagonal_right_edge_price", 142.60)]:
        val = _num(parsed.get(k))
        err = abs(val - truth) if val is not None else 99.0
        d_errs.append(err)
        score += 1 if err <= 1.25 else (0.5 if err <= 2.50 else 0)
        details[k.split("_")[2]] = f"{val}(err={err:.2f})"
    if str(parsed.get("yellow_diagonal_direction", "")).lower().startswith("asc"):
        score += 1; details["dir"] = "OK"
    else:
        details["dir"] = f"got={parsed.get('yellow_diagonal_direction')}"
    if str(parsed.get("price_vs_cyan", "")).lower().strip() == "below":
        score += 1; details["vs_cyan"] = "OK"
    else:
        details["vs_cyan"] = f"got={parsed.get('price_vs_cyan')}"
    if str(parsed.get("price_vs_yellow", "")).lower().strip() == "above":
        score += 1; details["vs_yellow"] = "OK"
    else:
        details["vs_yellow"] = f"got={parsed.get('price_vs_yellow')}"
    return {"valid": True, "score": round(score, 2), "max_score": 11, "horiz_mae": round(sum(h_errs) / len(h_errs), 2), "diag_mae": round(sum(d_errs) / len(d_errs), 2), "details": details}


def grade_b(parsed: dict | None) -> dict:
    if not parsed:
        return {"valid": False, "score": 0, "max_score": 10, "horiz_mae": None, "diag_mae": None, "details": {}}
    details, score = {}, 0.0
    if "BTC" in str(parsed.get("ticker", "")).upper():
        score += 1; details["ticker"] = "OK"
    else:
        details["ticker"] = f"got={parsed.get('ticker')}"
    if str(parsed.get("timeframe", "")).lower().strip() in ("1d", "d", "daily", "1 day"):
        score += 1; details["tf"] = "OK"
    else:
        details["tf"] = f"got={parsed.get('timeframe')}"
    cc = _num(parsed.get("current_close"))
    if cc is not None and abs(cc - 97850.0) <= 50:
        score += 1; details["close"] = "OK"
    else:
        details["close"] = f"got={cc}"
    h_errs = []
    for k, truth in [("sky_blue_horizontal_price", 104800.0), ("green_horizontal_price", 91500.0), ("white_horizontal_price", 86200.0)]:
        val = _num(parsed.get(k))
        err = abs(val - truth) if val is not None else 99999.0
        h_errs.append(err)
        score += 1 if err <= 500 else (0.5 if err <= 1000 else 0)
        details[k.split("_")[0]] = f"{val}(err={err:.0f})"
    d_errs = []
    for k, truth in [("red_diagonal_start_price", 108400.0), ("red_diagonal_right_edge_price", 93200.0)]:
        val = _num(parsed.get(k))
        err = abs(val - truth) if val is not None else 99999.0
        d_errs.append(err)
        score += 1 if err <= 1200 else (0.5 if err <= 2500 else 0)
        details[k.split("_")[2]] = f"{val}(err={err:.0f})"
    if str(parsed.get("red_diagonal_direction", "")).lower().startswith("desc"):
        score += 1; details["dir"] = "OK"
    else:
        details["dir"] = f"got={parsed.get('red_diagonal_direction')}"
    if str(parsed.get("price_vs_red_diagonal", "")).lower().strip() == "above":
        score += 1; details["vs_red"] = "OK"
    else:
        details["vs_red"] = f"got={parsed.get('price_vs_red_diagonal')}"
    return {"valid": True, "score": round(score, 2), "max_score": 10, "horiz_mae": round(sum(h_errs) / len(h_errs), 0), "diag_mae": round(sum(d_errs) / len(d_errs), 0), "details": details}


def main():
    api_key = load_openrouter_key()
    chart_a = CHARTS_DIR / "chart_a_nvda_1920x1080.png"
    chart_a_jpg = CHARTS_DIR / "chart_a_nvda_1920x1080_q80.jpg"
    chart_b = CHARTS_DIR / "chart_b_btc_2560x1440.png"

    url_a_512 = b64_resized(chart_a, (512, 288))
    url_a_1024 = b64_resized(chart_a, (1024, 576))
    url_a_1920 = b64_file(chart_a, "image/png")
    url_a_jpg = b64_file(chart_a_jpg, "image/jpeg")
    url_b_2560 = b64_file(chart_b, "image/png")

    total_cost = 0.0
    out = {"ladder": [], "chart_a": [], "chart_b": []}

    print("=== PART 1: DeepSeek V4.1 Flash Resolution & Detail Token Ladder ===")
    ladder_jobs = [
        ("ds4.1 fireworks 512", "deepseek/deepseek-v4.1-flash", ["fireworks"], url_a_512, None),
        ("ds4.1 fireworks 1024", "deepseek/deepseek-v4.1-flash", ["fireworks"], url_a_1024, None),
        ("ds4.1 fireworks 1920 default", "deepseek/deepseek-v4.1-flash", ["fireworks"], url_a_1920, None),
        ("ds4.1 fireworks 1920 high", "deepseek/deepseek-v4.1-flash", ["fireworks"], url_a_1920, "high"),
        ("ds4.1 fireworks 1920 original", "deepseek/deepseek-v4.1-flash", ["fireworks"], url_a_1920, "original"),
        ("ds4.1 fireworks 2560 default", "deepseek/deepseek-v4.1-flash", ["fireworks"], url_b_2560, None),
        ("ds4.1 together 1920 default", "deepseek/deepseek-v4.1-flash", ["together"], url_a_1920, None),
        ("ds4.1 together 1920 high", "deepseek/deepseek-v4.1-flash", ["together"], url_a_1920, "high"),
        ("ds4.1 coreweave 1920 default", "deepseek/deepseek-v4.1-flash", ["coreweave/fp8"], url_a_1920, None),
        ("ds4.1 coreweave 2560 default", "deepseek/deepseek-v4.1-flash", ["coreweave/fp8"], url_b_2560, None),
        ("ds4.1 vertex 1920 default", "deepseek/deepseek-v4.1-flash", ["google-vertex/global"], url_a_1920, None),
        ("ds4.1 deepinfra 1920 default", "deepseek/deepseek-v4.1-flash", ["deepinfra/fp8"], url_a_1920, None),
        ("ds4-vis-exp 1920 default", "deepseek/deepseek-v4-flash-vision-exp", None, url_a_1920, None),
        ("ds4-vis-exp 2560 default", "deepseek/deepseek-v4-flash-vision-exp", None, url_b_2560, None),
    ]

    def _run_ladder(job):
        label, model, prov, img_u, det = job
        return label, call_openrouter(
            api_key, model, img_u, "What ticker symbol is shown? Reply with ONLY the ticker.",
            provider=prov, detail=det, reasoning={"enabled": False}, max_tokens=20,
        )

    with ThreadPoolExecutor(max_workers=6) as ex:
        for label, r in ex.map(_run_ladder, ladder_jobs):
            total_cost += r.get("cost", 0.0)
            out["ladder"].append({"label": label, **r})
            if r["ok"]:
                print(f"  {label:32s} pt={r['prompt_tokens']:5d} prov={str(r['provider']):14s} ans={r['content'].strip()[:20]!r} cost=${r['cost']:.5f}")
            else:
                print(f"  {label:32s} ERR({r['status']}): {r['error'][:80]}")

    candidates = [
        ("ds4.1-flash (fireworks, r=on)", "deepseek/deepseek-v4.1-flash", ["fireworks"], None, {"enabled": True}),
        ("ds4.1-flash (together, r=on)", "deepseek/deepseek-v4.1-flash", ["together"], None, {"enabled": True}),
        ("ds4.1-flash (coreweave, r=on)", "deepseek/deepseek-v4.1-flash", ["coreweave/fp8"], None, {"enabled": True}),
        ("ds4.1-flash (fireworks, r=off)", "deepseek/deepseek-v4.1-flash", ["fireworks"], None, {"enabled": False}),
        ("ds4.1-flash (vertex, r=on)", "deepseek/deepseek-v4.1-flash", ["google-vertex/global"], None, {"enabled": True}),
        ("ds4-flash-vision-exp (r=on)", "deepseek/deepseek-v4-flash-vision-exp", None, None, {"enabled": True}),
        ("kimi-k2.6 (coreweave)", "moonshotai/kimi-k2.6", ["coreweave"], None, None),
        ("kimi-k3", "moonshotai/kimi-k3", None, None, None),
        ("qwen3.8-27b (coreweave)", "qwen/qwen3.8-27b", ["coreweave/fp8"], None, None),
        ("glm-5.3-flash (coreweave, low)", "z-ai/glm-5.3-flash", ["coreweave/nvfp4"], "high", {"enabled": True, "effort": "low"}),
        ("glm-5v-turbo", "z-ai/glm-5v-turbo", None, None, None),
        ("claude-haiku-5.5", "anthropic/claude-haiku-5.5", None, None, None),
        ("claude-sonnet-5.5", "anthropic/claude-sonnet-5.5", None, None, None),
        ("gpt-5.4 (detail=default)", "openai/gpt-5.4", None, None, None),
        ("gpt-5.4 (detail=high)", "openai/gpt-5.4", None, "high", None),
        ("gpt-5.4-mini (detail=high)", "openai/gpt-5.4-mini", None, "high", None),
        ("gpt-5.6-luna (detail=high)", "openai/gpt-5.6-luna", None, "high", None),
        ("gpt-5.6-terra (detail=high)", "openai/gpt-5.6-terra", None, "high", None),
        ("gemini-3.6-flash", "google/gemini-3.6-flash", None, None, None),
        ("grok-4.20", "x-ai/grok-4.20", None, None, None),
    ]

    print("\n=== PART 2: Chart A (NVDA 4h 1920x1080) ===")
    def _run_a(c):
        label, model, prov, det, reas = c
        r = call_openrouter(api_key, model, url_a_1920, PROMPT_CHART_A, provider=prov, detail=det, reasoning=reas, max_tokens=2500)
        parsed = parse_json_reply(r.get("content", "")) if r["ok"] else None
        return label, r, parsed, grade_a(parsed) if r["ok"] else {"valid": False, "score": 0, "max_score": 11}

    with ThreadPoolExecutor(max_workers=6) as ex:
        for label, r, parsed, g in ex.map(_run_a, candidates):
            total_cost += r.get("cost", 0.0)
            out["chart_a"].append({"label": label, "result": r, "parsed": parsed, "grade": g})
            if r["ok"]:
                print(f"  {label:32s} score={g['score']:4.1f}/11 hMAE=${str(g.get('horiz_mae')):>5s} dMAE=${str(g.get('diag_mae')):>5s} pt={r['prompt_tokens']:5d} ms={r['ms']:5d} cost=${r['cost']:.4f}")
            else:
                print(f"  {label:32s} ERR({r['status']}): {r['error'][:80]}")

    print("\n=== PART 2b: JPEG q=80 Control on Chart A ===")
    for label, model, prov, reas in [
        ("ds4.1-flash (fireworks) JPG q80", "deepseek/deepseek-v4.1-flash", ["fireworks"], {"enabled": False}),
        ("claude-haiku-5.5 JPG q80", "anthropic/claude-haiku-5.5", None, None),
    ]:
        r = call_openrouter(api_key, model, url_a_jpg, PROMPT_CHART_A, provider=prov, reasoning=reas, max_tokens=2500)
        total_cost += r.get("cost", 0.0)
        parsed = parse_json_reply(r.get("content", "")) if r["ok"] else None
        g = grade_a(parsed) if r["ok"] else {"valid": False, "score": 0, "max_score": 11}
        out["chart_a"].append({"label": label, "result": r, "parsed": parsed, "grade": g})
        if r["ok"]:
            print(f"  {label:32s} score={g['score']:4.1f}/11 hMAE=${g.get('horiz_mae')} dMAE=${g.get('diag_mae')} pt={r['prompt_tokens']}")

    print("\n=== PART 3: Chart B (BTCUSDT 1D 2560x1440) ===")
    def _run_b(c):
        label, model, prov, det, reas = c
        r = call_openrouter(api_key, model, url_b_2560, PROMPT_CHART_B, provider=prov, detail=det, reasoning=reas, max_tokens=2500)
        parsed = parse_json_reply(r.get("content", "")) if r["ok"] else None
        return label, r, parsed, grade_b(parsed) if r["ok"] else {"valid": False, "score": 0, "max_score": 10}

    with ThreadPoolExecutor(max_workers=6) as ex:
        for label, r, parsed, g in ex.map(_run_b, candidates):
            total_cost += r.get("cost", 0.0)
            out["chart_b"].append({"label": label, "result": r, "parsed": parsed, "grade": g})
            if r["ok"]:
                print(f"  {label:32s} score={g['score']:4.1f}/10 hMAE=${str(g.get('horiz_mae')):>6s} dMAE=${str(g.get('diag_mae')):>6s} pt={r['prompt_tokens']:5d} ms={r['ms']:5d} cost=${r['cost']:.4f}")
            else:
                print(f"  {label:32s} ERR({r['status']}): {r['error'][:80]}")

    out["total_cost_usd"] = round(total_cost, 5)
    out_path = BASE_DIR / "results" / "bench_results_repro.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nTotal spend: ${total_cost:.4f}. Saved to {out_path}")


if __name__ == "__main__":
    main()
