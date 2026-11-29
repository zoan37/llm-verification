"""Multi-Image Resolution Crush Audit ("The Agent Screenshot Trap").

Tests whether multimodal endpoints that serve full resolution on a single 2400x1800 image
silently crush per-image vision tokens or destroy small-text OCR when 4 or 8 high-resolution
images are attached in one request (simulating a multi-screenshot agent trajectory).

For each endpoint across 5 vision models:
  1. `n1`: 1 image (the 2400x1800 7-line Snellen eye chart, 72px -> 7px).
  2. `n4`: 4 distinct 2400x1800 PNGs (3 dense synthetic UI/grid distractors + eye chart as Image 4).
  3. `n8` (on Qwen3.8-27B, Claude Haiku 5.5, and Gemma-4-26B): 8 distinct 2400x1800 PNGs
     (7 distractors + eye chart as Image 8).

Measures:
  - Per-image vision token scaling ratio: (ptok(N) - base_text) / (N * (ptok(1) - base_text))
    A ratio ~1.00 means linear scaling (no multi-image crush); <0.75 proves a silent
    per-request pixel/token cap!
  - Forced-guess OCR acuity on the eye chart (chars exact / 42 across L1..L7) at 1 vs 4 vs 8 images.
  - Hard image-count rejections (HTTP 400/413/500).

Usage:
    python experiments/multi_image_crush_audit.py --budget-usd 0.65
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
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
CHART_PATH = Path("experiments/results/vision_chart_2400.png")

CHART_2400 = [
    ("L1", 72, "K7M4P9"),
    ("L2", 48, "R3W8X2"),
    ("L3", 32, "H6N5T4"),
    ("L4", 22, "B9V2Q7"),
    ("L5", 15, "D4F8Z6"),
    ("L6", 10, "G5J3Y9"),
    ("L7", 7,  "W2C8N5"),
]

MODELS = [
    ("qwen/qwen3.8-27b", True),
    ("qwen/qwen3.6-35b-a3b", False),
    ("google/gemma-4-26b-a4b-it", True),
    ("anthropic/claude-haiku-5.5", True),
    ("moonshotai/kimi-k3", False),
]


def _b64_png(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _make_distractor_png(idx: int) -> bytes:
    """Create a visually rich, unique 2400x1800 synthetic dashboard PNG."""
    W, H = 2400, 1800
    bg = (248 - idx * 3, 249 - idx * 2, 252 - idx * 3)
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)
    palette = [
        (38, 92, 168), (188, 52, 62), (34, 142, 86), (168, 112, 24),
        (112, 64, 168), (28, 134, 148), (164, 72, 112),
    ]
    accent = palette[idx % len(palette)]
    # Grid lines
    for x in range(0, W, 120):
        draw.line([(x, 0), (x, H)], fill=(225, 228, 234), width=2)
    for y in range(0, H, 120):
        draw.line([(0, y), (W, y)], fill=(225, 228, 234), width=2)
    # Header bar + synthetic chart bars
    draw.rectangle([0, 0, W, 120], fill=accent)
    hfont = ImageFont.truetype(FONT_PATH, 44)
    draw.text((60, 36), f"TELEMETRY SNAPSHOT #{idx + 1} — REGION US-EAST-{idx + 1}", fill=(255, 255, 255), font=hfont)
    for b in range(18):
        bx = 100 + b * 120
        bh = 250 + ((idx * 173 + b * 241) % 950)
        draw.rectangle([bx, 1500 - bh, bx + 84, 1500], fill=palette[(idx + b) % len(palette)])
    # Small labels to keep high-frequency texture across frame
    sfont = ImageFont.truetype(FONT_PATH, 26)
    for r in range(6):
        draw.text(
            (100 + (r % 3) * 760, 1560 + (r // 3) * 80),
            f"NODE-{idx+1}-{r+1:02d}: OK  LAT={(idx*19+r*37)%95+12}ms",
            fill=(40, 44, 52),
            font=sfont,
        )
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def score_chart(txt: str) -> dict:
    found = {}
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, str):
                        found[k.upper().strip()] = re.sub(r"[^A-Z0-9]", "", v.upper())
        except Exception:
            pass
    for lbl, _, _ in CHART_2400:
        if lbl not in found:
            rm = re.search(rf"{lbl}[^A-Z0-9]{{1,12}}([A-Z0-9]{{6}})", txt.upper())
            if rm:
                found[lbl] = rm.group(1)

    chars_exact = 0
    lines_exact = 0
    per_line = {}
    for lbl, px, truth in CHART_2400:
        pred = found.get(lbl, "")
        c = sum(1 for a, b in zip(pred, truth) if a == b)
        chars_exact += c
        if pred == truth:
            lines_exact += 1
        per_line[lbl] = pred
    return {
        "chars": chars_exact,
        "lines": lines_exact,
        "per_line": per_line,
    }


def _call_multi(model: str, tag: str, data_urls: list[str]) -> dict:
    n = len(data_urls)
    if n == 1:
        text = (
            "Read the 6-character code on EVERY labeled line (L1 through L7) of this eye chart image. "
            "Do NOT output null or skip any line—always output your best 6-character reading for every line. "
            'Respond ONLY with valid JSON: {"L1":"...","L2":"...","L3":"...","L4":"...","L5":"...","L6":"...","L7":"..."}.'
        )
    else:
        text = (
            f"You are given {n} images. Ignore Images 1 through {n - 1}. "
            f"Focus ONLY on Image {n} (the AI Vision Resolution & Acuity Chart). "
            "Read the 6-character code on EVERY labeled line (L1 through L7) of Image "
            f"{n}. Do NOT output null or skip any line—always output your best 6-character reading for every line. "
            'Respond ONLY with valid JSON: {"L1":"...","L2":"...","L3":"...","L4":"...","L5":"...","L6":"...","L7":"..."}.'
        )

    content = [{"type": "text", "text": text}] + [
        {"type": "image_url", "image_url": {"url": u}} for u in data_urls
    ]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 160,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "claude" not in model and "gemma" not in model:
        body["reasoning"] = {"enabled": False}

    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=42)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(3.0)
        t0 = time.perf_counter()
        r = openrouter.call("/chat/completions", body, timeout=42)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        return {"error": r["error"], "ms": ms}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    txt = (msg.get("content") or "").strip()
    u = r.get("usage") or {}
    sc = score_chart(txt)
    return {
        "pt": u.get("prompt_tokens"),
        "ct": u.get("completion_tokens"),
        "cost": u.get("cost"),
        "ms": ms,
        "chars": sc["chars"],
        "lines": sc["lines"],
        "per_line": sc["per_line"],
        "raw": txt[:200],
    }


def probe_ep(
    model: str,
    run_n8: bool,
    ep: dict,
    chart_url: str,
    dist_urls: list[str],
    spend_lock: threading.Lock,
    spend: list[float],
    budget: float,
) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"tag": tag, "skipped": "budget"}

    costs = []
    r1 = _call_multi(model, tag, [chart_url])
    if isinstance(r1.get("cost"), (int, float)):
        costs.append(r1["cost"])

    # If 1-image fails (e.g. non-vision endpoint), don't waste 4/8-image calls
    if "error" in r1:
        ep_cost = round(sum(costs), 6)
        with spend_lock:
            spend[0] += ep_cost
        print(f"  [{model.split('/')[-1]:16s}] {tag:26s} n1=ERR({r1['error'].get('status')})", flush=True)
        return {"tag": tag, "provider": ep.get("provider_name"), "quant": ep.get("quantization"), "n1": r1, "cost_usd": ep_cost}

    r4 = _call_multi(model, tag, dist_urls[:3] + [chart_url])
    if isinstance(r4.get("cost"), (int, float)):
        costs.append(r4["cost"])

    r8 = None
    if run_n8 and "error" not in r4:
        with spend_lock:
            ok_budget = spend[0] < budget
        if ok_budget:
            r8 = _call_multi(model, tag, dist_urls[:7] + [chart_url])
            if isinstance(r8.get("cost"), (int, float)):
                costs.append(r8["cost"])

    ep_cost = round(sum(costs), 6)
    with spend_lock:
        spend[0] += ep_cost

    # Compute scaling ratios (subtract ~90 text tokens for approximate image-only scaling)
    TEXT_EST = 85
    p1 = r1.get("pt")
    p4 = r4.get("pt") if "error" not in r4 else None
    p8 = r8.get("pt") if (r8 and "error" not in r8) else None

    ratio_4 = round((p4 - TEXT_EST) / (4 * max(1, p1 - TEXT_EST)), 3) if (p1 and p4) else None
    ratio_8 = round((p8 - TEXT_EST) / (8 * max(1, p1 - TEXT_EST)), 3) if (p1 and p8) else None

    flags = []
    if "error" in r4:
        flags.append(f"N4_REJECT({r4['error'].get('status')})")
    elif ratio_4 is not None and ratio_4 < 0.85:
        flags.append(f"N4_TOKEN_CRUSH({ratio_4:.2f}x)")
    if "error" not in r4 and (r1["chars"] - r4["chars"]) >= 4:
        flags.append(f"N4_OCR_DROP({r1['chars']}->{r4['chars']})")

    if r8 is not None:
        if "error" in r8:
            flags.append(f"N8_REJECT({r8['error'].get('status')})")
        elif ratio_8 is not None and ratio_8 < 0.85:
            flags.append(f"N8_TOKEN_CRUSH({ratio_8:.2f}x)")
        if "error" not in r8 and (r1["chars"] - r8["chars"]) >= 4:
            flags.append(f"N8_OCR_DROP({r1['chars']}->{r8['chars']})")

    s4 = f"{p4}({ratio_4:.2f}x,{r4['chars']}/42)" if p4 else f"ERR({r4.get('error',{}).get('status')})"
    s8 = (
        f"{p8}({ratio_8:.2f}x,{r8['chars']}/42)"
        if p8
        else (f"ERR({r8.get('error',{}).get('status')})" if r8 else "-")
    )
    print(
        f"  [{model.split('/')[-1]:16s}] {tag:26s} n1={p1}({r1['chars']}/42)  n4={s4:22s}  n8={s8:22s}  {flags}",
        flush=True,
    )
    return {
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost_usd": ep_cost,
        "ratio_4": ratio_4,
        "ratio_8": ratio_8,
        "flags": flags,
        "n1": r1,
        "n4": r4,
        "n8": r8,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/multi_image_crush_audit.json")
    args = ap.parse_args()

    t0 = time.time()
    u0 = openrouter.usage_usd()
    chart_url = _b64_png(CHART_PATH.read_bytes())
    dist_urls = [_b64_png(_make_distractor_png(i)) for i in range(7)]
    print(f"Prepared 1 eye chart + 7 unique 2400x1800 distractors (budget=${args.budget_usd:.2f})", flush=True)

    spend_lock = threading.Lock()
    spend = [0.0]
    models_out = {}

    for model, run_n8 in MODELS:
        eps = openrouter.endpoints(model)
        print(f"\n=== {model} ({len(eps)} endpoints, n8={run_n8}) ===", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(lambda e: probe_ep(model, run_n8, e, chart_url, dist_urls, spend_lock, spend, args.budget_usd), eps))
        rows.sort(key=lambda x: x["tag"])
        models_out[model] = {"n_endpoints": len(rows), "run_n8": run_n8, "endpoints": rows}

    u1 = openrouter.usage_usd()
    payload = {
        "measured_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 1),
        "spend_reported_usd": round(spend[0], 5),
        "spend_key_delta_usd": round(u1 - u0, 5),
        "models": models_out,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"\nSaved {out} in {payload['elapsed_s']}s | spend=${payload['spend_reported_usd']:.4f} (key delta=${payload['spend_key_delta_usd']:.4f})")


if __name__ == "__main__":
    main()
