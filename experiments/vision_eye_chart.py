"""AI Vision Snellen Eye Chart Forensics across OpenRouter Multimodal Endpoints.

Generates a crisp 1600x1200 high-contrast PNG eye chart with 6 lines of unambiguous
alphanumeric codes shrinking from 64px down to 8px:
    L1 (64px): K7M4P9
    L2 (42px): R3W8X2
    L3 (28px): H6N5T4
    L4 (18px): B9V2Q7
    L5 (12px): D4F8Z6
    L6 ( 8px): G5J3Y9

Sends the exact same PNG (`detail: "high"`) to every endpoint of target multimodal models
and measures:
  - Visual acuity: finest font size read accurately (catches silent image downscaling / JPEG crushing)
  - Character accuracy (out of 36)
  - Exact `prompt_tokens` and `prompt_cost` for the identical 1600x1200 image (exposes huge
    image-tiling / image-token billing differences and shared-backend fingerprints!)

Usage:
    python experiments/vision_eye_chart.py --budget-usd 1.0
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

FONT_PATH = "/usr/share/fonts/liberation/LiberationMono-Bold.ttf"

CHART_LINES = [
    ("L1", 64, "K7M4P9"),
    ("L2", 42, "R3W8X2"),
    ("L3", 28, "H6N5T4"),
    ("L4", 18, "B9V2Q7"),
    ("L5", 12, "D4F8Z6"),
    ("L6", 8, "G5J3Y9"),
]

PROMPT = (
    "Read the 6-character code on each labeled line (L1 through L6) of this eye chart image. "
    'Respond ONLY with valid JSON: {"L1":"...","L2":"...","L3":"...","L4":"...","L5":"...","L6":"..."}. '
    "If a line is too blurry or small to read, set its value to null."
)


def make_eye_chart_png(out_png: Path) -> bytes:
    W, H = 1600, 1200
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Colored corner registration squares (40x40) to keep color channels non-trivial.
    draw.rectangle([16, 16, 56, 56], fill=(200, 30, 30))
    draw.rectangle([W - 56, 16, W - 16, 56], fill=(30, 160, 50))
    draw.rectangle([16, H - 56, 56, H - 16], fill=(30, 80, 200))
    draw.rectangle([W - 56, H - 56, W - 16, H - 16], fill=(220, 150, 20))

    title_font = ImageFont.truetype(FONT_PATH, 30)
    title = "AI VISION ACUITY CHART  (1600 x 1200 px)"
    tb = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((W - (tb[2] - tb[0])) // 2, 48), title, fill=(30, 30, 30), font=title_font)
    draw.line([(120, 102), (W - 120, 102)], fill=(180, 180, 180), width=2)

    y = 155
    for label, px, code in CHART_LINES:
        # Draw a crisp 24px label on the left and the target code centered at exact `px`.
        lfont = ImageFont.truetype(FONT_PATH, 24)
        cfont = ImageFont.truetype(FONT_PATH, px)
        draw.text((160, y + max(0, (px - 24) // 2)), f"{label} ({px:2d}px)", fill=(90, 90, 90), font=lfont)
        # Spaced slightly for clean kerning without touching.
        bbox = draw.textbbox((0, 0), code, font=cfont)
        cw = bbox[2] - bbox[0]
        draw.text(((W - cw) // 2 + 60, y), code, fill=(0, 0, 0), font=cfont)
        y += max(px + 95, 135)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(png_bytes)
    return png_bytes


def parse_readings(text: str) -> dict[str, str | None]:
    # Extract JSON object even if wrapped in markdown fences.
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
    for label, _, _ in CHART_LINES:
        val = parsed.get(label)
        if val is None:
            # Regex fallback e.g. L1: K7M4P9
            rm = re.search(rf"\b{label}\b[^A-Z0-9\n]{{0,12}}([A-Z0-9]{{6}})", (text or "").upper())
            val = rm.group(1) if rm else None
        else:
            val = re.sub(r"[^A-Z0-9]", "", str(val).upper()) or None
        out[label] = val
    return out


def score_readings(readings: dict[str, str | None]) -> dict:
    exact_lines = []
    char_hits = 0
    per_line = {}
    for label, px, truth in CHART_LINES:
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
        "char_hits_of_36": char_hits,
        "per_line": per_line,
    }


def probe_endpoint(model: str, ep: dict, data_url: str, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    pricing = ep.get("pricing") or {}
    p_price = float(pricing.get("prompt") or 0)
    out = {
        "tag": tag,
        "quantization": ep.get("quantization"),
        "prompt_price_per_m": round(p_price * 1e6, 6),
    }
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out

    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                ],
            }
        ],
        "max_tokens": 180,
        "temperature": 0,
        "usage": {"include": True},
        "reasoning": {"enabled": False},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    r = openrouter.call("/chat/completions", body, timeout=75)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(5)
        r = openrouter.call("/chat/completions", body, timeout=75)
    if "error" in r:
        out["error"] = r["error"]
        return out

    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    content = msg.get("content") or ""
    u = r.get("usage") or {}
    cd = u.get("cost_details") or {}
    ptd = u.get("prompt_tokens_details") or {}
    c = u.get("cost")
    if isinstance(c, (int, float)):
        with spend_lock:
            spend[0] += float(c)

    readings = parse_readings(content)
    sc = score_readings(readings)
    out.update({
        "prompt_tokens": u.get("prompt_tokens"),
        "image_tokens": ptd.get("image_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "prompt_cost": cd.get("upstream_inference_prompt_cost"),
        "cost": c,
        "raw_content": content[:300],
        **sc,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "google/gemma-4-26b-a4b-it",
            "google/gemma-4-31b-it",
            "qwen/qwen3.8-27b",
            "qwen/qwen3.6-35b-a3b",
        ],
    )
    ap.add_argument("--budget-usd", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/vision_eye_chart.json")
    ap.add_argument("--png", default="experiments/results/vision_eye_chart.png")
    a = ap.parse_args()

    png_bytes = make_eye_chart_png(Path(a.png))
    data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    print(f"Generated {a.png} ({len(png_bytes)} bytes, 1600x1200)", flush=True)

    spend = [0.0]
    spend_lock = threading.Lock()
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "image_size": [1600, 1200],
        "png_bytes": len(png_bytes),
        "chart_lines": [{"label": l, "px": px, "code": c} for l, px, c in CHART_LINES],
        "models": {},
    }

    for model in a.models:
        eps = openrouter.endpoints(model)
        print(f"\n=== {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: probe_endpoint(model, ep, data_url, spend_lock, spend, a.budget_usd), eps))
        report["models"][model] = rows
        for r in sorted(rows, key=lambda x: (-(x.get("exact_lines") or -1), -(x.get("char_hits_of_36") or -1))):
            if "error" in r:
                print(f"  {r['tag']:28s} ERR={r['error'].get('status')} {str(r['error'].get('body'))[:70]}", flush=True)
                continue
            if "skipped" in r:
                continue
            marks = "".join("✓" if r["per_line"][l]["exact"] else "✗" for l, _, _ in CHART_LINES)
            print(
                f"  {r['tag']:28s} lines={r['exact_lines']}/6 [{marks}] "
                f"finest={str(r['finest_exact_px'])+'px':>5s} chars={r['char_hits_of_36']:2d}/36 "
                f"ptok={str(r.get('prompt_tokens')):>5s} imgtok={str(r.get('image_tokens')):>5s}",
                flush=True,
            )

    report["total_spend_usd"] = round(spend[0], 5)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
