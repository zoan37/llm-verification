"""Image Codec/Spatial Pixel Microscopy & Cross-Account `cache_control` Asymmetry Audit.

Part 1 — Vision KV-Cache Microscopy (Anthropic 1P, Amazon Bedrock, Wafer Qwen3.8):
  Sends a fresh synthetic 1280x960 PNG (`compress_level=9`) as Account A, then probes as
  Account B with 5 controlled mutations of the exact same image:
    1. Lossless WebP (`lossless=True` -> completely different codec & container, 100% identical RGB pixels!)
    2. JPEG Quality 100 (`subsampling=0` -> tiny +/-1 LSB chroma quantization)
    3. 1-pixel flip at TOP-LEFT `(0, 0)`
    4. 1-pixel flip at CENTER `(640, 480)`
    5. 1-pixel flip at BOTTOM-RIGHT `(1279, 959)`
  Determines whether decoded-pixel vision caches hash the ENTIRE image atomically vs.
  per-patch/block sequentially, and whether cross-codec lossless WebP hits a PNG cache!

Part 2 — Cross-Account `cache_control` Asymmetry & Free-Rider Billing Audit:
  On Anthropic 1P, Amazon Bedrock, and Azure Claude (`claude-haiku-5.5`):
    - Account A writes a ~3,000-token prompt WITH `cache_control: {"type": "ephemeral"}` (paying +25% write surcharge).
    - Account B sends the exact same prompt with ZERO `cache_control` at all (plain string content!).
    - Measures whether Account B STILL gets a 99.9% cache hit AND the 90% cache-read billing discount
      without ever passing `cache_control`!

Usage:
    python experiments/image_microscopy_and_cache_control_asymmetry.py
"""
from __future__ import annotations

import base64
import datetime as dt
import io
import json
import os
import random
import secrets
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

API_BASE = "https://openrouter.ai/api/v1"


def _load_keys() -> tuple[str, str]:
    ka = (os.environ.get("OPENROUTER_API_KEY") or (Path.home() / ".config" / "openrouter" / "api-key").read_text()).strip()
    kb = (os.environ.get("OPENROUTER_API_KEY_B") or (Path.home() / ".config" / "openrouter" / "api-key-b").read_text()).strip()
    assert ka != kb
    return ka, kb


def _call_key(api_key: str, model: str, tag: str, messages: list[dict], *, disable_reasoning: bool = False) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 12,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if disable_reasoning:
        body["reasoning"] = {"enabled": False}
    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=35) as resp:
            r = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return {"ok": False, "err": e.code, "msg": e.read().decode("utf-8", errors="replace")[:140], "ms": round((time.perf_counter() - t0) * 1000, 1), "cost": 0.0}
    except Exception as e:
        return {"ok": False, "err": 0, "msg": f"{type(e).__name__}: {e}", "ms": round((time.perf_counter() - t0) * 1000, 1), "cost": 0.0}
    ms = round((time.perf_counter() - t0) * 1000, 1)
    if "error" in r:
        return {"ok": False, "err": r["error"].get("code"), "msg": str(r["error"].get("message"))[:140], "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    det = u.get("prompt_tokens_details") or {}
    c = int(det.get("cached_tokens") or 0)
    cw = int(det.get("cache_write_tokens") or 0)
    return {"ok": True, "pt": pt, "cached": c, "cache_write": cw, "pct": round(100.0 * c / max(1, pt), 1) if pt else 0.0, "ms": ms, "cost": float(u.get("cost") or 0.0)}


def _make_microscopy_images(seed_hex: str) -> dict[str, str]:
    w, h = 1280, 960
    rng = random.Random(seed_hex)
    img = Image.new("RGB", (w, h), (rng.randint(20, 50), rng.randint(20, 50), rng.randint(20, 50)))
    draw = ImageDraw.Draw(img)
    for _ in range(180):
        x0, y0 = rng.randint(0, w - 60), rng.randint(0, h - 60)
        draw.rectangle([x0, y0, x0 + rng.randint(25, 160), y0 + rng.randint(25, 160)], fill=(rng.randint(40, 240), rng.randint(40, 240), rng.randint(40, 240)))

    def _to_url(im: Image.Image, fmt: str, mime: str, **kw) -> str:
        buf = io.BytesIO()
        im.save(buf, format=fmt, **kw)
        return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _flip_at(x: int, y: int) -> Image.Image:
        c = img.copy()
        r, g, b = c.getpixel((x, y))
        c.putpixel((x, y), ((r + 127) % 256, (g + 127) % 256, (b + 127) % 256))
        return c

    return {
        "png_base": _to_url(img, "PNG", "image/png", compress_level=9),
        "webp_lossless": _to_url(img, "WEBP", "image/webp", lossless=True),
        "jpeg_q100": _to_url(img, "JPEG", "image/jpeg", quality=100, subsampling=0),
        "flip_top_left": _to_url(_flip_at(0, 0), "PNG", "image/png", compress_level=9),
        "flip_center": _to_url(_flip_at(w // 2, h // 2), "PNG", "image/png", compress_level=9),
        "flip_bottom_right": _to_url(_flip_at(w - 1, h - 1), "PNG", "image/png", compress_level=9),
    }


def _make_prompt(nonce: str, n_lines: int = 74) -> str:
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== CACHE-CTRL-ASYM {nonce} ==="]
    for i in range(n_lines):
        lines.append(f"r={i:03d} id={nonce} h={rng.getrandbits(32):08x} n={rng.choice(words)}-{rng.randint(100,999)} v={rng.choice(words)}:{rng.randint(1000,9999)}")
    return "\n".join(lines) + "\nReply OK."


def main() -> None:
    key_a, key_b = _load_keys()
    cost_a = 0.0
    cost_b = 0.0

    print("=== 1. Cross-Account Vision KV-Cache Microscopy (Codec + Spatial 1-px Flip) ===")
    micro_rows = []
    for label, model, tag, use_cc, dis_r in [
        ("anthropic 1P (haiku-5.5)", "anthropic/claude-haiku-5.5", "anthropic", True, False),
        ("bedrock (haiku-5.5)", "anthropic/claude-haiku-5.5", "amazon-bedrock", True, False),
        ("wafer (qwen3.8-27b)", "qwen/qwen3.8-27b", "wafer/fp8", False, True),
    ]:
        imgs = _make_microscopy_images(secrets.token_hex(8))

        def _msg(img_url: str, txt: str) -> list[dict]:
            parts = [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": txt}]
            if use_cc:
                parts[0]["cache_control"] = {"type": "ephemeral"}
            return [{"role": "user", "content": parts}]

        ra = _call_key(key_a, model, tag, _msg(imgs["png_base"], "Reply OK."), disable_reasoning=dis_r)
        cost_a += ra["cost"]
        time.sleep(0.75)

        res_map = {"base_cold": ra}
        parts_str = [f"cold={ra.get('cached')}/{ra.get('pt')}"]
        for vname in ("webp_lossless", "jpeg_q100", "flip_top_left", "flip_center", "flip_bottom_right"):
            rb = _call_key(key_b, model, tag, _msg(imgs[vname], "Answer YES."), disable_reasoning=dis_r)
            cost_b += rb["cost"]
            res_map[vname] = rb
            c_val = rb.get("cached") if rb.get("ok") else f"ERR({rb.get('err')})"
            parts_str.append(f"{vname}={c_val}")
            time.sleep(0.45)

        print(f"  {label:26s} | " + " | ".join(parts_str))
        micro_rows.append({"label": label, "model": model, "tag": tag, "variants": res_map})

    print("\n=== 2. Cross-Account `cache_control` Asymmetry & Free-Rider Billing Audit ===")
    asym_rows = []
    for label, tag in [
        ("anthropic 1P (haiku-5.5)", "anthropic"),
        ("bedrock (haiku-5.5)", "amazon-bedrock"),
        ("azure (haiku-5.5)", "azure/global"),
    ]:
        p = _make_prompt(secrets.token_hex(8), 74)
        msg_with_cc = [{"role": "user", "content": [{"type": "text", "text": p, "cache_control": {"type": "ephemeral"}}]}]
        msg_no_cc = [{"role": "user", "content": p}]  # ZERO cache_control!

        ra = _call_key(key_a, "anthropic/claude-haiku-5.5", tag, msg_with_cc)
        time.sleep(0.75)
        rb_nocc = _call_key(key_b, "anthropic/claude-haiku-5.5", tag, msg_no_cc)
        time.sleep(0.6)
        rb_withcc = _call_key(key_b, "anthropic/claude-haiku-5.5", tag, msg_with_cc)
        cost_a += ra["cost"]
        cost_b += rb_nocc["cost"] + rb_withcc["cost"]

        disc_nocc = round((1.0 - (rb_nocc["cost"] / max(1e-9, ra["cost"]))) * 100.0, 1) if (ra.get("ok") and rb_nocc.get("ok") and ra["cost"] > 0) else None
        disc_withcc = round((1.0 - (rb_withcc["cost"] / max(1e-9, ra["cost"]))) * 100.0, 1) if (ra.get("ok") and rb_withcc.get("ok") and ra["cost"] > 0) else None

        print(
            f"  {label:26s} | A(write cc)={ra.get('cached')}/{ra.get('pt')} cw={ra.get('cache_write')} ${ra.get('cost'):.6f} | "
            f"B(NO cc!)={rb_nocc.get('cached')} ${rb_nocc.get('cost'):.6f} ({disc_nocc}% vs A) | "
            f"B(with cc)={rb_withcc.get('cached')} ${rb_withcc.get('cost'):.6f} ({disc_withcc}% vs A)"
        )
        asym_rows.append({
            "label": label,
            "tag": tag,
            "account_a_write_cc": ra,
            "account_b_no_cc": rb_nocc,
            "account_b_with_cc": rb_withcc,
            "b_nocc_hits_a_cache": bool(rb_nocc.get("ok") and rb_nocc.get("cached", 0) >= 500),
            "b_nocc_discount_vs_a_pct": disc_nocc,
            "b_withcc_discount_vs_a_pct": disc_withcc,
        })

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cost_a_usd": round(cost_a, 5),
        "cost_b_usd": round(cost_b, 5),
        "vision_microscopy": micro_rows,
        "cache_control_asymmetry": asym_rows,
    }
    out_path = Path(__file__).resolve().parent / "results" / "image_microscopy_and_cache_control_asymmetry.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name} (cost A=${cost_a:.5f}, cost B=${cost_b:.5f})")


if __name__ == "__main__":
    main()
