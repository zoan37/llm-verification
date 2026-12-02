#!/usr/bin/env python3
"""Generate realistic TradingView-style candlestick charts with drawn TA lines for vision benchmarking.

Outputs:
  - charts/chart_a_nvda_1920x1080.png      (1920x1080 lossless PNG, 4 drawn lines)
  - charts/chart_a_nvda_1920x1080_q80.jpg  (1920x1080 JPEG q=80 compression control)
  - charts/chart_b_btc_2560x1440.png       (2560x1440 lossless PNG, 1px-2px drawn lines + breakout)

Works on both Linux (Arch / Ubuntu) and macOS by locating system monospace and sans fonts.
"""
from __future__ import annotations

import math
import os
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MONO_CANDIDATES = [
    os.environ.get("CHART_FONT_MONO", ""),
    "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]

SANS_CANDIDATES = [
    os.environ.get("CHART_FONT_SANS", ""),
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/SFNS.ttf",
]


def _pick_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        if p and os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def _dashed_line(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    fill,
    width: int = 2,
    dash: int = 10,
    gap: int = 6,
):
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist == 0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def generate_chart_a() -> Path:
    """1920x1080 dark-mode TradingView chart: NVDA 4h ascending triangle with 4 drawn lines."""
    W, H = 1920, 1080
    bg = (19, 23, 34)
    grid = (35, 40, 54)
    axis_text = (168, 174, 190)
    green = (38, 166, 154)
    red = (239, 83, 80)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    left, top, right, bottom = 52, 64, W - 108, H - 56
    plot_w = right - left
    plot_h = bottom - top
    p_min, p_max = 120.0, 160.0

    def py(price: float) -> int:
        return int(round(bottom - (price - p_min) / (p_max - p_min) * plot_h))

    f_axis = _pick_font(MONO_CANDIDATES, 12)
    f_hdr = _pick_font(SANS_CANDIDATES, 16)
    f_sub = _pick_font(MONO_CANDIDATES, 13)

    price = 120.0
    while price <= 160.001:
        y = py(price)
        draw.line([(left, y), (right, y)], fill=grid, width=1)
        draw.text((right + 10, y - 7), f"{price:6.2f}", fill=axis_text, font=f_axis)
        price += 2.5

    dates = ["Oct 08", "Oct 15", "Oct 22", "Oct 29", "Nov 05", "Nov 12", "Nov 19", "Nov 26", "Dec 01"]
    n_candles = 96

    def cx(i: int) -> int:
        return int(round(left + 30 + i * (plot_w - 80) / (n_candles - 1)))

    for k, d in enumerate(dates):
        idx = int(round(k * (n_candles - 1) / (len(dates) - 1)))
        x = cx(idx)
        draw.line([(x, top), (x, bottom)], fill=grid, width=1)
        draw.text((x - 24, bottom + 12), d, fill=axis_text, font=f_axis)

    draw.line([(right, top), (right, bottom)], fill=(54, 60, 78), width=1)
    draw.line([(left, bottom), (right, bottom)], fill=(54, 60, 78), width=1)

    anchors = [
        (0, 132.5), (6, 130.0), (12, 126.8), (19, 138.0), (26, 147.8),
        (34, 134.8), (41, 142.5), (48, 135.6), (56, 144.0), (64, 148.0),
        (72, 140.5), (78, 141.6), (84, 144.3), (90, 147.1), (94, 142.3), (95, 145.60),
    ]

    def interp(i: int) -> float:
        for (a0, v0), (a1, v1) in zip(anchors, anchors[1:]):
            if a0 <= i <= a1:
                t = (i - a0) / max(1, (a1 - a0))
                return v0 + (v1 - v0) * t
        return anchors[-1][1]

    rng = random.Random(42)
    closes, candles = [], []
    prev_c = 132.2
    for i in range(n_candles):
        if i == n_candles - 1:
            o, h, l, c = 142.30, 146.85, 141.10, 145.60
        else:
            target = interp(i)
            o = prev_c
            c = min(target + rng.uniform(-0.85, 0.85), 148.2)
            h = max(o, c) + rng.uniform(0.3, 1.4)
            l = min(o, c) - rng.uniform(0.3, 1.4)
            if i == 12:
                l = 126.00
            elif i == 26:
                h = 148.40
            elif i == 34:
                l = 134.25
            elif i == 48:
                l = 135.00
            elif i == 64:
                h = 148.45
            elif i == 84:
                l = 144.00
            else:
                h = min(h, 148.35)
        candles.append((o, h, l, c))
        closes.append(c)
        prev_c = c

    vol_max_h = int(plot_h * 0.14)
    for i, (o, h, l, c) in enumerate(candles):
        x = cx(i)
        vh = int(rng.uniform(0.25, 0.95) * vol_max_h)
        vcol = (28, 86, 82) if c >= o else (110, 44, 48)
        draw.rectangle([x - 4, bottom - vh, x + 4, bottom - 1], fill=vcol)

    ema, k_ema, cur = [], 2 / 21, closes[0]
    for c in closes:
        cur = c * k_ema + cur * (1 - k_ema)
        ema.append(cur)
    draw.line([(cx(i), py(v)) for i, v in enumerate(ema)], fill=(59, 130, 246), width=2)

    body_w = 5
    for i, (o, h, l, c) in enumerate(candles):
        x = cx(i)
        col = green if c >= o else red
        draw.line([(x, py(h)), (x, py(l))], fill=col, width=2)
        y_top, y_bot = min(py(o), py(c)), max(py(o), py(c))
        if y_bot - y_top < 2:
            y_bot = y_top + 2
        draw.rectangle([x - body_w, y_top, x + body_w, y_bot], fill=col)

    y_cur = py(145.60)
    _dashed_line(draw, left, y_cur, right, y_cur, fill=green, width=1, dash=4, gap=4)
    draw.rectangle([right + 1, y_cur - 10, W - 4, y_cur + 10], fill=green)
    draw.text((right + 10, y_cur - 7), "145.60", fill=(255, 255, 255), font=f_axis)

    # Drawn TA lines (unlabeled so models must trace to the right y-axis):
    draw.line([(left + 20, py(148.50)), (right, py(148.50))], fill=(0, 230, 255), width=2)
    draw.line([(left + 20, py(134.25)), (right, py(134.25))], fill=(255, 152, 0), width=2)
    _dashed_line(draw, left + 20, py(154.00), right, py(154.00), fill=(192, 110, 255), width=2, dash=12, gap=6)
    draw.line([(cx(12), py(126.00)), (cx(95), py(142.60))], fill=(255, 224, 51), width=2)

    draw.text((left + 8, 16), "NVDA · 4h · NASDAQ", fill=(230, 234, 244), font=f_hdr)
    draw.text((left + 210, 18), "O 142.30   H 146.85   L 141.10   C 145.60  +3.30 (+2.32%)", fill=green, font=f_sub)
    draw.text((left + 8, 40), "EMA 20  142.18", fill=(59, 130, 246), font=f_axis)

    out = OUT_DIR / "chart_a_nvda_1920x1080.png"
    img.save(out, format="PNG", optimize=True)
    img.save(OUT_DIR / "chart_a_nvda_1920x1080_q80.jpg", format="JPEG", quality=80)
    return out


def generate_chart_b() -> Path:
    """2560x1440 high-density TradingView chart: BTCUSDT 1D with thin 1px-2px drawn lines & breakout."""
    W, H = 2560, 1440
    bg = (19, 23, 34)
    grid = (33, 38, 52)
    axis_text = (165, 172, 188)
    green = (38, 166, 154)
    red = (239, 83, 80)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    left, top, right, bottom = 58, 72, W - 120, H - 62
    plot_w = right - left
    plot_h = bottom - top
    p_min, p_max = 80000.0, 112000.0

    def py(price: float) -> int:
        return int(round(bottom - (price - p_min) / (p_max - p_min) * plot_h))

    f_axis = _pick_font(MONO_CANDIDATES, 11)
    f_hdr = _pick_font(SANS_CANDIDATES, 18)
    f_sub = _pick_font(MONO_CANDIDATES, 13)

    price = 80000.0
    while price <= 112000.1:
        y = py(price)
        draw.line([(left, y), (right, y)], fill=grid, width=1)
        draw.text((right + 10, y - 6), f"{price:9,.0f}", fill=axis_text, font=f_axis)
        price += 2000.0

    dates = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    n_candles = 140

    def cx(i: int) -> int:
        return int(round(left + 35 + i * (plot_w - 90) / (n_candles - 1)))

    for k, d in enumerate(dates):
        idx = int(round(k * (n_candles - 1) / (len(dates) - 1)))
        x = cx(idx)
        draw.line([(x, top), (x, bottom)], fill=grid, width=1)
        draw.text((x - 14, bottom + 14), d, fill=axis_text, font=f_axis)

    draw.line([(right, top), (right, bottom)], fill=(54, 60, 78), width=1)
    draw.line([(left, bottom), (right, bottom)], fill=(54, 60, 78), width=1)

    anchors = [
        (0, 96000), (15, 108200), (35, 91600), (55, 103200), (75, 89200),
        (95, 98300), (112, 91550), (124, 94800), (132, 96900), (138, 96200), (139, 97850),
    ]

    def interp(i: int) -> float:
        for (a0, v0), (a1, v1) in zip(anchors, anchors[1:]):
            if a0 <= i <= a1:
                t = (i - a0) / max(1, (a1 - a0))
                return v0 + (v1 - v0) * t
        return anchors[-1][1]

    rng = random.Random(108)
    prev_c = 95500.0
    for i in range(n_candles):
        if i == n_candles - 1:
            o, h, l, c = 96200.0, 98450.0, 95800.0, 97850.0
        else:
            target = interp(i)
            o = prev_c
            c = target + rng.uniform(-750, 750)
            h = max(o, c) + rng.uniform(250, 1100)
            l = min(o, c) - rng.uniform(250, 1100)
        x = cx(i)
        col = green if c >= o else red
        draw.line([(x, py(h)), (x, py(l))], fill=col, width=1)
        y_top, y_bot = min(py(o), py(c)), max(py(o), py(c))
        if y_bot - y_top < 2:
            y_bot = y_top + 2
        draw.rectangle([x - 4, y_top, x + 4, y_bot], fill=col)
        prev_c = c

    y_cur = py(97850.0)
    _dashed_line(draw, left, y_cur, right, y_cur, fill=green, width=1, dash=4, gap=4)
    draw.rectangle([right + 1, y_cur - 9, W - 4, y_cur + 9], fill=green)
    draw.text((right + 10, y_cur - 6), "  97,850", fill=(255, 255, 255), font=f_axis)

    # User-drawn thin (1px-2px) TA lines:
    draw.line([(cx(15), py(108400.0)), (cx(139), py(93200.0))], fill=(255, 70, 90), width=2)
    draw.line([(left + 20, py(91500.0)), (right, py(91500.0))], fill=(0, 255, 128), width=2)
    draw.line([(left + 20, py(86200.0)), (right, py(86200.0))], fill=(235, 240, 250), width=1)
    draw.line([(left + 20, py(104800.0)), (right, py(104800.0))], fill=(56, 189, 248), width=1)

    draw.text((left + 10, 18), "BTCUSDT · 1D · BINANCE", fill=(230, 234, 244), font=f_hdr)
    draw.text((left + 275, 21), "O 96,200   H 98,450   L 95,800   C 97,850  +1,650 (+1.72%)", fill=green, font=f_sub)

    out = OUT_DIR / "chart_b_btc_2560x1440.png"
    img.save(out, format="PNG", optimize=True)
    return out


if __name__ == "__main__":
    a = generate_chart_a()
    b = generate_chart_b()
    print("Generated:", a, a.stat().st_size, "bytes")
    print("Generated:", b, b.stat().st_size, "bytes")
