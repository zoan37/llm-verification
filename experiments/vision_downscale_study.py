"""Comprehensive OpenRouter Multimodal Downscaling & Visual Acuity Study.

Tests whether LLM inference providers silently downscale or degrade images across
~160+ endpoints spanning 10 popular multimodal models (6 model families):
  - z-ai/glm-5.3-flash
  - moonshotai/kimi-k3
  - qwen/qwen3.8-27b
  - google/gemma-4-31b-it
  - google/gemma-4-26b-a4b-it
  - qwen/qwen3.6-35b-a3b
  - qwen/qwen3.5-9b
  - qwen/qwen3.5-35b-a3b
  - mistralai/mistral-small-3.2-24b-instruct
  - anthropic/claude-haiku-5.5

Four probes per endpoint (all temperature=0, forced-guess — no `null` escape hatch):
  1. `res_512`          (512x384 PNG, default detail)   -> small-image vision token baseline
  2. `res_1024`         (1024x768 PNG, default detail)  -> medium-image vision token scaling
  3. `res_2400_default` (2400x1800 PNG, default detail) -> 7-line Snellen eye chart (72px down to 7px)
  4. `res_2400_high`    (2400x1800 PNG, detail="high")  -> checks if detail="high" unlocks more tokens / acuity

Comparing `prompt_tokens` across (512 -> 1024 -> 2400_default -> 2400_high) alongside forced-guess
OCR accuracy (out of 42 unambiguous characters across L1..L7) cleanly distinguishes:
  - Silent resolution caps (token count plateaus at <=1024px while peers keep scaling at 2400px)
  - Soft resizing / JPEG re-encoding at the same token count (forced-guess OCR drops vs. peers)
  - `detail: "high"` support vs. silent ignoring
  - Shared-backend fingerprints via identical image-token curves and identical micro-OCR typos.

Usage:
    python experiments/vision_downscale_study.py --budget-usd 2.5
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

FONT_PATH = "/usr/share/fonts/liberation/LiberationMono-Bold.ttf"

# 7 lines on the 2400x1800 master eye chart (unambiguous characters: no O/0/I/1/l).
CHART_2400 = [
    ("L1", 72, "K7M4P9"),
    ("L2", 48, "R3W8X2"),
    ("L3", 32, "H6N5T4"),
    ("L4", 22, "B9V2Q7"),
    ("L5", 15, "D4F8Z6"),
    ("L6", 10, "G5J3Y9"),
    ("L7", 7,  "W2C8N5"),
]

PROMPT_SIMPLE = "Read the 6-character code shown in this image. Reply with ONLY the 6-character code."
PROMPT_CHART = (
    "Read the 6-character code on EVERY labeled line (L1 through L7) of this eye chart image. "
    "Do NOT output null or skip any line—always output your best 6-character reading for every line. "
    'Respond ONLY with valid JSON: {"L1":"...","L2":"...","L3":"...","L4":"...","L5":"...","L6":"...","L7":"..."}.'
)


def _make_simple_png(w: int, h: int, code: str) -> bytes:
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Subtle grid + colored corners so image isn't trivially flat-white compressible.
    for x in range(0, w, max(32, w // 16)):
        draw.line([(x, 0), (x, h)], fill=(242, 244, 247), width=1)
    for y in range(0, h, max(32, h // 12)):
        draw.line([(0, y), (w, y)], fill=(242, 244, 247), width=1)
    cs = max(16, w // 32)
    draw.rectangle([8, 8, 8 + cs, 8 + cs], fill=(200, 35, 35))
    draw.rectangle([w - 8 - cs, 8, w - 8, 8 + cs], fill=(35, 160, 55))
    draw.rectangle([8, h - 8 - cs, 8 + cs, h - 8], fill=(35, 85, 200))
    draw.rectangle([w - 8 - cs, h - 8 - cs, w - 8, h - 8], fill=(220, 150, 20))
    font = ImageFont.truetype(FONT_PATH, max(28, h // 9))
    bb = draw.textbbox((0, 0), code, font=font)
    draw.text(((w - (bb[2] - bb[0])) // 2, (h - (bb[3] - bb[1])) // 2), code, fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _make_chart_2400_png(out_png: Path) -> bytes:
    W, H = 2400, 1800
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 76, 76], fill=(200, 30, 30))
    draw.rectangle([W - 76, 20, W - 20, 76], fill=(30, 160, 50))
    draw.rectangle([20, H - 76, 76, H - 20], fill=(30, 80, 200))
    draw.rectangle([W - 76, H - 76, W - 20, H - 20], fill=(220, 150, 20))

    title_font = ImageFont.truetype(FONT_PATH, 40)
    title = "AI VISION RESOLUTION & ACUITY CHART  (2400 x 1800 px)"
    tb = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((W - (tb[2] - tb[0])) // 2, 56), title, fill=(30, 30, 30), font=title_font)
    draw.line([(160, 128), (W - 160, 128)], fill=(180, 180, 180), width=3)

    y = 195
    for label, px, code in CHART_2400:
        lfont = ImageFont.truetype(FONT_PATH, 32)
        cfont = ImageFont.truetype(FONT_PATH, px)
        draw.text((220, y + max(0, (px - 32) // 2)), f"{label} ({px:2d}px)", fill=(90, 90, 90), font=lfont)
        bb = draw.textbbox((0, 0), code, font=cfont)
        cw = bb[2] - bb[0]
        draw.text(((W - cw) // 2 + 80, y), code, fill=(0, 0, 0), font=cfont)
        y += max(px + 135, 195)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    data = buf.getvalue()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(data)
    return data


def _b64_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _parse_chart(text: str) -> dict[str, str | None]:
    m = re.search(r"\{.*\}", text or "", re.S)
    parsed = {}
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            pass
    out: dict[str, str | None] = {}
    for label, _, _ in CHART_2400:
        val = parsed.get(label)
        if val is None:
            rm = re.search(rf"\b{label}\b[^A-Z0-9\n]{{0,12}}([A-Z0-9]{{6}})", (text or "").upper())
            val = rm.group(1) if rm else None
        else:
            val = re.sub(r"[^A-Z0-9]", "", str(val).upper()) or None
        out[label] = val
    return out


def _score_chart(readings: dict[str, str | None]) -> dict:
    exact_lines = []
    char_hits = 0
    per_line = {}
    for label, px, truth in CHART_2400:
        got = readings.get(label)
        exact = got == truth
        if exact:
            exact_lines.append((label, px))
        if got:
            char_hits += sum(1 for a, b in zip(got, truth) if a == b)
        per_line[label] = {"px": px, "truth": truth, "got": got, "exact": exact}
    finest_px = min((px for _, px in exact_lines), default=None)
    return {
        "exact_lines": len(exact_lines),
        "finest_exact_px": finest_px,
        "char_hits_of_42": char_hits,
        "per_line": per_line,
    }


def _call_img(model: str, tag: str, prompt: str, data_url: str, detail: str | None, max_tokens: int) -> dict:
    img_obj = {"url": data_url}
    if detail is not None:
        img_obj["detail"] = detail
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": img_obj},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if not model.startswith("anthropic/"):
        body["reasoning"] = {"enabled": False}
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=75)
    dt_s = round(time.perf_counter() - t0, 2)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(5)
        t0 = time.perf_counter()
        r = openrouter.call("/chat/completions", body, timeout=75)
        dt_s = round(time.perf_counter() - t0, 2)
    if "error" in r:
        return {"error": r["error"], "latency_s": dt_s}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    cd = u.get("cost_details") or {}
    ptd = u.get("prompt_tokens_details") or {}
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "image_tokens": ptd.get("image_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "cost": u.get("cost"),
        "prompt_cost": cd.get("upstream_inference_prompt_cost"),
        "content": (msg.get("content") or "")[:320],
        "latency_s": dt_s,
    }


def probe_endpoint(model: str, ep: dict, imgs: dict[str, str], spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    pricing = ep.get("pricing") or {}
    p_price = float(pricing.get("prompt") or 0)
    out = {
        "tag": tag,
        "quantization": ep.get("quantization"),
        "prompt_price_per_m": round(p_price * 1e6, 6),
        "probes": {},
    }
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out

    plan = [
        ("res_512", PROMPT_SIMPLE, imgs["512"], None, 24),
        ("res_1024", PROMPT_SIMPLE, imgs["1024"], None, 24),
        ("res_2400_default", PROMPT_CHART, imgs["2400"], None, 220),
        ("res_2400_high", PROMPT_CHART, imgs["2400"], "high", 220),
    ]
    for pname, prompt, url, detail, mt in plan:
        res = _call_img(model, tag, prompt, url, detail, mt)
        c = res.get("cost")
        if isinstance(c, (int, float)):
            with spend_lock:
                spend[0] += float(c)
        if pname.startswith("res_2400") and "error" not in res:
            res.update(_score_chart(_parse_chart(res.get("content") or "")))
        out["probes"][pname] = res
        if pname == "res_512" and "error" in res and res["error"].get("status") == 404:
            # Endpoint doesn't accept image inputs on OpenRouter at all.
            break

    p512 = (out["probes"].get("res_512") or {}).get("prompt_tokens")
    p1024 = (out["probes"].get("res_1024") or {}).get("prompt_tokens")
    p2400d = (out["probes"].get("res_2400_default") or {}).get("prompt_tokens")
    p2400h = (out["probes"].get("res_2400_high") or {}).get("prompt_tokens")
    d_sc = out["probes"].get("res_2400_default") or {}
    h_sc = out["probes"].get("res_2400_high") or {}
    out["summary"] = {
        "ptok_512": p512,
        "ptok_1024": p1024,
        "ptok_2400_default": p2400d,
        "ptok_2400_high": p2400h,
        "detail_high_changed_tokens": (p2400h != p2400d) if (isinstance(p2400h, int) and isinstance(p2400d, int)) else None,
        "default_lines": d_sc.get("exact_lines"),
        "default_chars": d_sc.get("char_hits_of_42"),
        "default_finest_px": d_sc.get("finest_exact_px"),
        "high_lines": h_sc.get("exact_lines"),
        "high_chars": h_sc.get("char_hits_of_42"),
        "high_finest_px": h_sc.get("finest_exact_px"),
        "high_l5": ((h_sc.get("per_line") or {}).get("L5") or {}).get("got"),
        "high_l6": ((h_sc.get("per_line") or {}).get("L6") or {}).get("got"),
        "high_l7": ((h_sc.get("per_line") or {}).get("L7") or {}).get("got"),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "z-ai/glm-5.3-flash",
            "moonshotai/kimi-k3",
            "qwen/qwen3.8-27b",
            "google/gemma-4-31b-it",
            "google/gemma-4-26b-a4b-it",
            "qwen/qwen3.6-35b-a3b",
            "qwen/qwen3.5-9b",
            "qwen/qwen3.5-35b-a3b",
            "mistralai/mistral-small-3.2-24b-instruct",
            "anthropic/claude-haiku-5.5",
        ],
    )
    ap.add_argument("--budget-usd", type=float, default=2.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/vision_downscale_study.json")
    ap.add_argument("--png", default="experiments/results/vision_chart_2400.png")
    a = ap.parse_args()

    png_512 = _make_simple_png(512, 384, "M8K4P2")
    png_1024 = _make_simple_png(1024, 768, "T6N9W3")
    png_2400 = _make_chart_2400_png(Path(a.png))
    imgs = {"512": _b64_url(png_512), "1024": _b64_url(png_1024), "2400": _b64_url(png_2400)}
    print(f"Generated PNGs: 512={len(png_512)}B, 1024={len(png_1024)}B, 2400={len(png_2400)}B", flush=True)

    spend = [0.0]
    spend_lock = threading.Lock()
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "chart_2400": [{"label": l, "px": px, "code": c} for l, px, c in CHART_2400],
        "models": {},
        "model_summaries": {},
    }

    for model in a.models:
        try:
            eps = openrouter.endpoints(model)
        except Exception as e:
            print(f"SKIP {model}: {e}", flush=True)
            continue
        print(f"\n=== {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: probe_endpoint(model, ep, imgs, spend_lock, spend, a.budget_usd), eps))
        report["models"][model] = rows

        valid = [r for r in rows if isinstance(r["summary"].get("ptok_2400_high"), int)]
        pt_vals = [r["summary"]["ptok_2400_high"] for r in valid]
        ch_vals = [r["summary"]["high_chars"] for r in valid if isinstance(r["summary"].get("high_chars"), int)]
        med_pt = statistics.median(pt_vals) if pt_vals else None
        max_pt = max(pt_vals) if pt_vals else None
        min_pt = min(pt_vals) if pt_vals else None
        report["model_summaries"][model] = {
            "n_endpoints": len(eps),
            "n_vision_ok": len(valid),
            "ptok_2400_min": min_pt,
            "ptok_2400_median": med_pt,
            "ptok_2400_max": max_pt,
            "ptok_spread_x": round(max_pt / min_pt, 2) if (min_pt and max_pt and min_pt > 0) else None,
            "chars_min": min(ch_vals) if ch_vals else None,
            "chars_max": max(ch_vals) if ch_vals else None,
        }
        print(
            f"  vision_ok={len(valid)}/{len(eps)} ptok_2400=[{min_pt}..{max_pt}] "
            f"(spread={report['model_summaries'][model]['ptok_spread_x']}x) chars=[{min(ch_vals) if ch_vals else None}..{max(ch_vals) if ch_vals else None}]/42",
            flush=True,
        )
        for r in sorted(valid, key=lambda x: (-(x["summary"]["high_chars"] or 0), -(x["summary"]["ptok_2400_high"] or 0))):
            s = r["summary"]
            print(
                f"  {r['tag']:28s} ptok={str(s['ptok_512']):>4s}->{str(s['ptok_1024']):>4s}->"
                f"{str(s['ptok_2400_default']):>5s}/{str(s['ptok_2400_high']):>5s} "
                f"hi={s['high_lines']}/7 ({s['high_chars']:2d}/42, {str(s['high_finest_px'])+'px':>4s}) "
                f"L5={str(s['high_l5']):6s} L6={str(s['high_l6']):6s} L7={str(s['high_l7']):6s}",
                flush=True,
            )

    report["total_spend_usd"] = round(spend[0], 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
