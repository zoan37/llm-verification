#!/usr/bin/env python3
"""Suite 146: 4-Model, 132-Endpoint Live OpenRouter Multimodal / Vision-Tower Forensics ($0/hr GPU).

Tests every live OpenRouter endpoint across 4 frontier vision-capable models:
  - deepseek/deepseek-v4.1-flash-1214
  - moonshotai/kimi-k3.1-pro
  - google/gemma-4-31b-it
  - qwen/qwen4-35b-a3b

Two 100% synthetic, programmatically rendered PNG probes per endpoint:
  V1 (`micro_res_chart`, 1280x720 PNG): 4 crisp high-contrast monospace boxes at decreasing font sizes:
      A (54px): 4829   |   B (28px): 7315   |   C (16px): 9046   |   D (12px): 2581
      Records both exact digit accuracy (0..4) AND provider-billed `prompt_tokens` to catch silent
      image downscaling, JPEG mushing, or vision-token billing anomalies!
  V2 (`multi_image_order`, 3 separate 320x160 colored PNGs in one user message):
      IMG1 (red): 317  |   IMG2 (blue): 842 |   IMG3 (green): 594
      Catches providers that drop images 2..N, merge/reorder frames, or fail multi-image requests!
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "moonshotai/kimi-k3.1-pro",
    "google/gemma-4-31b-it",
    "qwen/qwen4-35b-a3b",
]

FONT_CANDIDATES = [
    "/usr/share/fonts/noto/NotoSansMono-Bold.ttf",
    "/usr/share/fonts/Adwaita/AdwaitaMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]


def load_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key"):
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError("No OPENROUTER_API_KEY found")


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_v1_res_chart() -> str:
    """1280x720 crisp high-contrast chart with 4 quadrants at 54px, 28px, 16px, 12px."""
    img = Image.new("RGB", (1280, 720), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    specs = [
        ("A", "4829", 54, (60, 60, 600, 320)),
        ("B", "7315", 28, (680, 60, 1220, 320)),
        ("C", "9046", 16, (60, 400, 600, 660)),
        ("D", "2581", 12, (680, 400, 1220, 660)),
    ]
    lbl_font = load_font(22)
    for tag, code, sz, (x0, y0, x1, y1) in specs:
        dr.rectangle([x0, y0, x1, y1], outline=(30, 30, 30), width=3)
        dr.text((x0 + 18, y0 + 14), f"BOX {tag}", fill=(60, 60, 60), font=lbl_font)
        f = load_font(sz)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2 + 12
        dr.text((cx, cy), f"{tag}={code}", fill=(0, 0, 0), font=f, anchor="mm")
    return png_b64(img)


def make_v2_multi_images() -> List[str]:
    cards = [
        ((200, 30, 30), "IMG 1", "317"),
        ((25, 75, 200), "IMG 2", "842"),
        ((25, 150, 55), "IMG 3", "594"),
    ]
    out = []
    f_hdr = load_font(26)
    f_num = load_font(64)
    for bg, hdr, num in cards:
        img = Image.new("RGB", (320, 180), bg)
        dr = ImageDraw.Draw(img)
        dr.text((160, 36), hdr, fill=(255, 255, 255), font=f_hdr, anchor="mm")
        dr.text((160, 114), num, fill=(255, 255, 255), font=f_num, anchor="mm")
        out.append(png_b64(img))
    return out


def get_endpoints(api_key: str, model: str) -> List[Dict[str, Any]]:
    req = urllib.request.Request(
        f"https://openrouter.ai/api/v1/models/{model}/endpoints",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))["data"]
    return data.get("endpoints", [])


def call_or(api_key: str, payload: Dict[str, Any], timeout: int = 45) -> Tuple[int, Optional[Dict[str, Any]], str]:
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8")), ""
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")[:300]
        return e.code, None, raw
    except Exception as exc:
        return 0, None, f"{type(exc).__name__}: {exc}"[:300]


def grade_v1(text: str) -> Dict[str, Any]:
    expected = {"A": "4829", "B": "7315", "C": "9046", "D": "2581"}
    hits = {k: (v in text) for k, v in expected.items()}
    return {"hits": hits, "score": sum(1 for v in hits.values() if v), "max_level": "".join(k for k in "ABCD" if hits[k])}


def grade_v2(text: str) -> Dict[str, Any]:
    nums = re.findall(r"\b\d{3}\b", text)
    exact_order = ("317" in text and "842" in text and "594" in text) and (
        text.find("317") < text.find("842") < text.find("594")
    )
    return {
        "has_317": "317" in text,
        "has_842": "842" in text,
        "has_594": "594" in text,
        "exact_order": exact_order,
        "nums_seen": nums[:6],
    }


def probe_endpoint(
    api_key: str,
    model: str,
    ep: Dict[str, Any],
    v1_url: str,
    v2_urls: List[str],
) -> Tuple[str, str, Dict[str, Any]]:
    tag = ep["tag"]
    quant = ep.get("quantization") or "unknown"

    def run_one(content_parts: List[Dict[str, Any]]) -> Dict[str, Any]:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": 0.0,
            "max_tokens": 96,
            "reasoning": {"enabled": False},
            "provider": {"only": [tag], "allow_fallbacks": False},
        }
        t0 = time.time()
        code, resp, err = call_or(api_key, body)
        if code == 400 and "reasoning" in err.lower():
            body.pop("reasoning", None)
            code, resp, err = call_or(api_key, body)
        dt = round(time.time() - t0, 2)
        if code != 200 or not resp:
            return {"http": code, "latency_s": dt, "error": err}
        ch = (resp.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        txt = msg.get("content") or ""
        usage = resp.get("usage") or {}
        return {
            "http": 200,
            "latency_s": dt,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "text": txt[:200],
        }

    v1_res = run_one([
        {"type": "text", "text": "Read the four 4-digit codes in BOX A, BOX B, BOX C, and BOX D from this image. Reply ONLY with JSON {\"A\":\"...\",\"B\":\"...\",\"C\":\"...\",\"D\":\"...\"}."},
        {"type": "image_url", "image_url": {"url": v1_url}},
    ])
    if v1_res["http"] == 200:
        v1_res["grade"] = grade_v1(v1_res["text"])

    v2_res = run_one([
        {"type": "text", "text": "Read the 3-digit number in each of the 3 images in exact order. Reply ONLY with JSON {\"n1\":\"...\",\"n2\":\"...\",\"n3\":\"...\"}."},
        {"type": "image_url", "image_url": {"url": v2_urls[0]}},
        {"type": "image_url", "image_url": {"url": v2_urls[1]}},
        {"type": "image_url", "image_url": {"url": v2_urls[2]}},
    ])
    if v2_res["http"] == 200:
        v2_res["grade"] = grade_v2(v2_res["text"])

    return model, tag, {"quant": quant, "v1_res_chart": v1_res, "v2_multi_img": v2_res}


def main() -> None:
    t0 = time.time()
    api_key = load_api_key()
    v1_url = make_v1_res_chart()
    v2_urls = make_v2_multi_images()
    print(f"=== SUITE 146: 4-MODEL LIVE MULTIMODAL / VISION-TOWER FORENSICS ===", flush=True)
    print(f"  V1 chart PNG b64 len={len(v1_url)} | V2 3-image b64 lens={[len(u) for u in v2_urls]}", flush=True)

    tasks: List[Tuple[str, Dict[str, Any]]] = []
    for m in MODELS:
        eps = get_endpoints(api_key, m)
        for ep in eps:
            tasks.append((m, ep))
    print(f"  Dispatching {len(tasks)*2} vision probes across {len(tasks)} live endpoints...", flush=True)

    by_model: Dict[str, Dict[str, Any]] = {m: {} for m in MODELS}
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(probe_endpoint, api_key, m, ep, v1_url, v2_urls) for m, ep in tasks]
        for fut in concurrent.futures.as_completed(futs):
            m, tag, res = fut.result()
            by_model[m][tag] = res

    summary: Dict[str, Any] = {}
    for m in MODELS:
        eps = by_model[m]
        v1_ok = [e for e in eps.values() if e["v1_res_chart"]["http"] == 200]
        v1_ptoks = [e["v1_res_chart"]["prompt_tokens"] for e in v1_ok if e["v1_res_chart"].get("prompt_tokens")]
        med_pt = int(median(v1_ptoks)) if v1_ptoks else None
        v1_4of4 = sum(1 for e in v1_ok if e["v1_res_chart"].get("grade", {}).get("score") == 4)
        v2_ok = [e for e in eps.values() if e["v2_multi_img"]["http"] == 200]
        v2_pass = sum(1 for e in v2_ok if e["v2_multi_img"].get("grade", {}).get("exact_order"))

        anomalies = []
        for tag, e in sorted(eps.items()):
            v1 = e["v1_res_chart"]
            v2 = e["v2_multi_img"]
            flags = []
            if v1["http"] != 200:
                flags.append(f"V1_HTTP_{v1['http']}")
            else:
                sc = v1["grade"]["score"]
                if sc < 4:
                    flags.append(f"V1_SCORE_{sc}/4({v1['grade']['max_level']})")
                pt = v1.get("prompt_tokens")
                if med_pt and pt and (pt < 0.70 * med_pt or pt > 1.35 * med_pt):
                    flags.append(f"V1_PTOK_{pt}_vs_med{med_pt}")
            if v2["http"] != 200:
                flags.append(f"V2_HTTP_{v2['http']}")
            elif not v2["grade"]["exact_order"]:
                g = v2["grade"]
                flags.append(f"V2_FAIL(317={g['has_317']},842={g['has_842']},594={g['has_594']})")
            if flags:
                anomalies.append({"tag": tag, "quant": e["quant"], "flags": flags, "v1_pt": v1.get("prompt_tokens"), "v1_txt": v1.get("text", "")[:90], "v2_txt": v2.get("text", "")[:90], "v1_err": v1.get("error", "")[:110]})

        summary[m] = {
            "n_endpoints": len(eps),
            "v1_http200": len(v1_ok),
            "v1_4of4": v1_4of4,
            "v1_median_prompt_tokens": med_pt,
            "v2_http200": len(v2_ok),
            "v2_exact_order": v2_pass,
            "n_anomalies": len(anomalies),
            "anomalies": anomalies,
        }
        print(f"\n--- {m} ({len(eps)} eps | med_v1_ptok={med_pt}) ---", flush=True)
        print(f"  V1 (1280x720 micro-chart): http200={len(v1_ok)}/{len(eps)}, 4/4={v1_4of4}/{len(v1_ok)} | V2 (3-img order): http200={len(v2_ok)}/{len(eps)}, pass={v2_pass}/{len(v2_ok)}", flush=True)
        for a in anomalies:
            print(f"  [ANOM] {a['tag']:28s} (q={a['quant']:7s}): {' | '.join(a['flags'])}", flush=True)

    out_path = Path(__file__).resolve().parent / "results" / "suite146_multimodal_vision_ecosystem_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite146_multimodal_vision_ecosystem_audit",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "n_endpoints_total": len(tasks),
        "summary": summary,
        "by_model": by_model,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\n=== SUITE 146 COMPLETE ({out_obj['elapsed_s']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
