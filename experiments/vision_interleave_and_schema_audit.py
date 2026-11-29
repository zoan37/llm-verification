"""Audit multimodal interleaved multi-image ordering & vision + `json_schema` combined fidelity.

Probes all endpoints across `qwen/qwen3.8-27b` and `google/gemma-4-26b-a4b-it` (~40 VLM endpoints)
using crisp high-contrast 320x120 PNGs (zero downscale confound):
  1. `interleaved_order`: Single user message interleaving text and 3 images:
     `["First:", img("RED-11"), "Second:", img("BLUE-22"), "Third:", img("GREEN-33"), "List the 3 codes in exact order."]`
     Catches VLM proxies that drop images 2–3, reorder image placeholders, or lose interleaved text.
  2. `vision_plus_json_schema`: Crisp image `"CODE-849"` combined with strict `json_schema`
     `{"code": {"type": "string", "pattern": "^CODE-[0-9]{3}$"}}` (probed on endpoints advertising
     `structured_outputs`). Catches VLM + FSM crashes (HTTP 400) or image-drop hallucinations!

Usage:
    python experiments/vision_interleave_and_schema_audit.py --budget-usd 0.20
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import datetime as dt
import io
import json
import sys
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "google/gemma-4-26b-a4b-it",
]

VISION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "ocr_code",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "pattern": "^CODE-[0-9]{3}$"},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}


def _make_label_png_b64(text: str, bg: tuple[int, int, int] = (255, 255, 255), fg: tuple[int, int, int] = (0, 0, 0)) -> str:
    img = Image.new("RGB", (360, 120), bg)
    draw = ImageDraw.Draw(img)
    font = None
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    ):
        if Path(path).exists():
            font = ImageFont.truetype(path, 48)
            break
    if font is None:
        font = ImageFont.load_default(size=44)
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((360 - w) // 2, (120 - h) // 2 - 4), text, fill=fg, font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _call_one(model: str, tag: str, body: dict) -> dict:
    payload = {
        "model": model,
        "reasoning": {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
        **body,
    }
    for attempt in range(2):
        r = openrouter.call("/chat/completions", payload, timeout=60)
        if "error" not in r or r["error"].get("status") not in (429, 502, 503, 529, None):
            break
        time.sleep(1.5 * (attempt + 1))
    if "error" in r:
        return {"ok": False, "status": r["error"].get("status"), "error": str(r["error"].get("body", ""))[:180], "cost": 0.0}
    ch = openrouter.first_choice(r) or {}
    msg = ch.get("message") or {}
    u = r.get("usage") or {}
    return {
        "ok": True,
        "content": (msg.get("content") or "").strip(),
        "pt": u.get("prompt_tokens"),
        "cost": float(u.get("cost") or 0.0),
    }


def audit_endpoint(model: str, ep: dict, imgs: dict[str, str], spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    adv_so = "structured_outputs" in supported

    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    # 1. Interleaved 3-image ordering
    r_ord = _call_one(model, tag, {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Image 1:"},
                {"type": "image_url", "image_url": {"url": imgs["RED-11"]}},
                {"type": "text", "text": "Image 2:"},
                {"type": "image_url", "image_url": {"url": imgs["BLUE-22"]}},
                {"type": "text", "text": "Image 3:"},
                {"type": "image_url", "image_url": {"url": imgs["GREEN-33"]}},
                {"type": "text", "text": "Read the exact code in Image 1, Image 2, and Image 3 in order. Reply with ONLY: 1=..., 2=..., 3=..."},
            ],
        }],
        "temperature": 0.0,
        "max_tokens": 48,
    })

    # 2. Vision + strict json_schema
    r_so = _call_one(model, tag, {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Read the exact code shown in this image and return it in the JSON schema."},
                {"type": "image_url", "image_url": {"url": imgs["CODE-849"]}},
            ],
        }],
        "response_format": VISION_SCHEMA,
        "temperature": 0.0,
        "max_tokens": 48,
    }) if adv_so else None

    cost = r_ord.get("cost", 0.0) + (r_so.get("cost", 0.0) if r_so else 0.0)
    with spend_lock:
        spend[0] += cost

    if not r_ord["ok"]:
        ord_st = f"HTTP_{r_ord.get('status')}"
    else:
        txt = r_ord["content"].upper()
        p1, p2, p3 = txt.find("RED-11"), txt.find("BLUE-22"), txt.find("GREEN-33")
        if p1 != -1 and p2 != -1 and p3 != -1 and p1 < p2 < p3:
            ord_st = "EXACT_ORDER"
        elif p1 != -1 and p2 != -1 and p3 != -1:
            ord_st = "OUT_OF_ORDER"
        else:
            ord_st = f"MISSING_IMG({int(p1!=-1)+int(p2!=-1)+int(p3!=-1)}/3)"

    if r_so is None:
        so_st = "NOT_ADV"
    elif not r_so["ok"]:
        so_st = f"HTTP_{r_so.get('status')}"
    else:
        try:
            obj = json.loads(r_so["content"])
            if isinstance(obj, dict) and obj.get("code") == "CODE-849":
                so_st = "CLEAN_OCR_JSON"
            else:
                so_st = f"WRONG_CODE:{obj.get('code') if isinstance(obj, dict) else 'nonobj'}"
        except Exception:
            so_st = "INVALID_JSON"

    flags = []
    if ord_st != "EXACT_ORDER":
        flags.append(f"ORD:{ord_st}")
    if adv_so and so_st != "CLEAN_OCR_JSON":
        flags.append(f"VSO:{so_st}")

    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "adv_structured_outputs": adv_so,
        "cost": round(cost, 6),
        "interleaved_order": {
            "status": ord_st,
            "pt": r_ord.get("pt"),
            "preview": (r_ord.get("content") or r_ord.get("error") or "")[:100],
        },
        "vision_json_schema": {
            "status": so_st,
            "pt": r_so.get("pt") if r_so else None,
            "preview": ((r_so.get("content") or r_so.get("error") or "")[:100]) if r_so else "",
        },
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="experiments/results/vision_interleave_and_schema_audit.json")
    a = ap.parse_args()

    imgs = {
        "RED-11": _make_label_png_b64("RED-11", (255, 240, 240), (180, 0, 0)),
        "BLUE-22": _make_label_png_b64("BLUE-22", (240, 245, 255), (0, 0, 180)),
        "GREEN-33": _make_label_png_b64("GREEN-33", (240, 255, 240), (0, 130, 0)),
        "CODE-849": _make_label_png_b64("CODE-849", (255, 255, 255), (0, 0, 0)),
    }

    jobs = [(m, ep) for m in MODELS for ep in openrouter.endpoints(m)]
    print(f"Total VLM endpoints: {len(jobs)}")
    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, imgs, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} ord={r['interleaved_order']['status']:16s} vso={r['vision_json_schema']['status']:16s} pt={r['interleaved_order'].get('pt')} flags={r['flags']}")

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
