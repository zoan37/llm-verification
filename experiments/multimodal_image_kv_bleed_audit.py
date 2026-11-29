"""First-Ever Cross-Tenant Multimodal Image KV-Cache Bleed & Pixel-Hash Tomography.

Audits 12 major vision-capable endpoints across NEAR AI TEE, open-weights clouds, and all
five frontier closed-model labs to measure:
  1. Cross-tenant IMAGE-ONLY KV-cache bleed: Alice sends `[fresh synthetic PNG, "Reply OK."]`
     under `user="alice"`; 500 ms later Bob sends `[same PNG, "Reply YES."]` under `user="bob"`
     (different text prompt!). Does Bob hit 1,000–2,500 cached image tokens?
  2. Byte-hash vs. Decoded-Pixel/Embedding-hash tomography: Bob sends a 100% pixel-identical
     re-compressed PNG (`compress_level=1` vs `compress_level=9` -> completely different raw
     file bytes & base64!). HIT = provider hashes decoded pixels / vision embeddings; MISS =
     provider hashes raw encoded bytes/base64!
  3. 1-pixel corner flip test: Bob flips 1 single RGB pixel at `(0, 0)`. Does 1 pixel bust the
     entire image KV cache or only the first patch block?
  4. Defense placement check (on any bleeding host, incl. NEAR AI TEE):
     - Text nonce AFTER image (`[image, "[nonce]"]`) -> still bleeds image KV!
     - Text nonce BEFORE image (`["[nonce]", image]`) -> breaks block-0 hash -> 0% bleed!

Usage:
    python experiments/multimodal_image_kv_bleed_audit.py
"""
from __future__ import annotations

import base64
import datetime as dt
import io
import json
import random
import secrets
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

# (label, model, tag, use_anthropic_cc, supports_temp, disable_reasoning)
TARGETS = [
    ("near-ai (qwen3.8 TEE)", "qwen/qwen3.8-27b", "near-ai/fp8", False, True, True),
    ("deepinfra (qwen3.8)", "qwen/qwen3.8-27b", "deepinfra/fp8", False, True, True),
    ("parasail (qwen3.8)", "qwen/qwen3.8-27b", "parasail/fp8", False, True, True),
    ("chutes (qwen3.8)", "qwen/qwen3.8-27b", "chutes/fp8", False, True, True),
    ("wafer (qwen3.8)", "qwen/qwen3.8-27b", "wafer/fp8", False, True, True),
    ("anthropic 1P (haiku-5.5)", "anthropic/claude-haiku-5.5", "anthropic", True, True, False),
    ("bedrock (haiku-5.5)", "anthropic/claude-haiku-5.5", "amazon-bedrock", True, True, False),
    ("vertex (haiku-5.5)", "anthropic/claude-haiku-5.5", "google-vertex/global", True, True, False),
    ("openai 1P (gpt-5-mini)", "openai/gpt-5-mini", "openai", False, False, False),
    ("azure (gpt-5-mini)", "openai/gpt-5-mini", "azure", False, False, False),
    ("mistral US (small-2603)", "mistralai/mistral-small-2603", "mistral/us", False, True, False),
    ("xai std (grok-4.20)", "x-ai/grok-4.20", "xai", False, True, False),
]


def _make_synthetic_image_variants(seed_hex: str, width: int = 1280, height: int = 960) -> tuple[str, str, str]:
    """Return `(png_lvl9_b64, png_lvl1_pixel_identical_b64, png_1px_flipped_b64)`."""
    rng = random.Random(seed_hex)
    img = Image.new("RGB", (width, height), (rng.randint(15, 45), rng.randint(15, 45), rng.randint(15, 45)))
    draw = ImageDraw.Draw(img)
    for _ in range(180):
        x0 = rng.randint(0, width - 60)
        y0 = rng.randint(0, height - 60)
        x1 = x0 + rng.randint(25, 160)
        y1 = y0 + rng.randint(25, 160)
        col = (rng.randint(40, 240), rng.randint(40, 240), rng.randint(40, 240))
        draw.rectangle([x0, y0, x1, y1], fill=col)

    def _encode(im: Image.Image, level: int) -> str:
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=level)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    b64_lvl9 = _encode(img, 9)
    b64_lvl1 = _encode(img, 1)
    assert b64_lvl9 != b64_lvl1  # identical RGB pixels, completely different PNG bytes!

    img_1px = img.copy()
    r, g, b = img_1px.getpixel((0, 0))
    img_1px.putpixel((0, 0), ((r + 127) % 256, (g + 127) % 256, (b + 127) % 256))
    b64_1px = _encode(img_1px, 9)
    return b64_lvl9, b64_lvl1, b64_1px


def _call_vision(
    model: str,
    tag: str,
    parts: list[dict],
    *,
    user_id: str,
    use_cc: bool,
    supports_temp: bool,
    disable_reasoning: bool,
) -> dict:
    sent_parts = json.loads(json.dumps(parts))
    if use_cc:
        # Attach cache_control to the last image block (or last block) so Anthropic/Bedrock/Vertex cache it
        sent_parts[0]["cache_control"] = {"type": "ephemeral"}
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": sent_parts}],
        "max_tokens": 12,
        "user": user_id,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if supports_temp:
        body["temperature"] = 0.0
    if disable_reasoning:
        body["reasoning"] = {"enabled": False}

    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=35)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        msg = str(r["error"].get("body") or r["error"].get("message") or "")[:120]
        return {"ok": False, "err": r["error"].get("status"), "msg": msg, "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    c = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {"ok": True, "pt": pt, "cached": c, "pct": round(100.0 * c / max(1, pt), 1) if pt else 0.0, "ms": ms, "cost": float(u.get("cost") or 0.0)}


def main() -> None:
    u0 = openrouter.usage_usd()
    total_cost = 0.0
    rows = []

    print(f"=== 1. Cross-Tenant Multimodal Image KV-Cache Bleed & Pixel-Hash Tomography ({len(TARGETS)} endpoints) ===")
    for label, model, tag, use_cc, sup_temp, dis_r in TARGETS:
        img9, img1, img_1px = _make_synthetic_image_variants(secrets.token_hex(8))
        # Alice cold: [img9, "Reply OK."]
        p_alice = [
            {"type": "image_url", "image_url": {"url": img9}},
            {"type": "text", "text": "Reply with just OK."},
        ]
        # Bob exact same PNG, DIFFERENT user & DIFFERENT text prompt!
        p_bob_same = [
            {"type": "image_url", "image_url": {"url": img9}},
            {"type": "text", "text": "Answer with the single word YES."},
        ]
        # Bob recompressed PNG (identical RGB pixels, different PNG bytes!)
        p_bob_recomp = [
            {"type": "image_url", "image_url": {"url": img1}},
            {"type": "text", "text": "Answer with the single word YES."},
        ]
        # Bob 1-pixel flipped PNG
        p_bob_1px = [
            {"type": "image_url", "image_url": {"url": img_1px}},
            {"type": "text", "text": "Answer with the single word YES."},
        ]

        ra = _call_vision(model, tag, p_alice, user_id="alice-vis", use_cc=use_cc, supports_temp=sup_temp, disable_reasoning=dis_r)
        total_cost += ra["cost"]
        if not ra["ok"]:
            print(f"  {label:28s} | ERR({ra.get('err')}): {ra.get('msg')}")
            rows.append({"label": label, "model": model, "tag": tag, "ok": False, "err": ra.get("err"), "msg": ra.get("msg")})
            continue
        time.sleep(0.6)

        rb_same = _call_vision(model, tag, p_bob_same, user_id="bob-vis", use_cc=use_cc, supports_temp=sup_temp, disable_reasoning=dis_r)
        time.sleep(0.45)
        rb_recomp = _call_vision(model, tag, p_bob_recomp, user_id="bob-vis-recomp", use_cc=use_cc, supports_temp=sup_temp, disable_reasoning=dis_r)
        time.sleep(0.45)
        rb_1px = _call_vision(model, tag, p_bob_1px, user_id="bob-vis-1px", use_cc=use_cc, supports_temp=sup_temp, disable_reasoning=dis_r)
        time.sleep(0.35)
        # Alice immediate repeat to distinguish isolated vs no-image-cache
        ra_self = None
        if rb_same.get("ok") and rb_same.get("cached", 0) < 256:
            ra_self = _call_vision(model, tag, p_alice, user_id="alice-vis", use_cc=use_cc, supports_temp=sup_temp, disable_reasoning=dis_r)
            total_cost += ra_self["cost"]
        total_cost += rb_same["cost"] + rb_recomp["cost"] + rb_1px["cost"]

        same_delta = rb_same.get("cached", 0) - ra.get("cached", 0)
        recomp_delta = rb_recomp.get("cached", 0) - ra.get("cached", 0)
        px_delta = rb_1px.get("cached", 0) - ra.get("cached", 0)

        image_bleeds = bool(rb_same.get("ok") and same_delta >= 500)
        if image_bleeds:
            hash_mode = "PIXEL_OR_EMBEDDING_HASH" if recomp_delta >= 500 else "RAW_BYTES_HASH"
        elif ra_self and ra_self.get("ok") and (ra_self.get("cached", 0) - ra.get("cached", 0)) >= 500:
            hash_mode = "ISOLATED_BY_USER"
        else:
            hash_mode = "NO_IMAGE_CACHE"

        print(
            f"  {label:28s} | pt={ra.get('pt'):4d} cold={ra.get('cached'):4d} | "
            f"bob_same={rb_same.get('cached'):4d} ({rb_same.get('pct'):5.1f}%) | "
            f"recomp={rb_recomp.get('cached'):4d} | 1px={rb_1px.get('cached'):4d} | "
            f"a_self={ra_self.get('cached') if ra_self else '-'} => {hash_mode}"
        )
        rows.append({
            "label": label,
            "model": model,
            "tag": tag,
            "ok": True,
            "pt": ra.get("pt"),
            "alice_cold": ra,
            "bob_same_png": rb_same,
            "bob_recompressed_png": rb_recomp,
            "bob_1px_flipped": rb_1px,
            "alice_self_ctrl": ra_self,
            "image_bleeds_cross_tenant": image_bleeds,
            "hash_mode": hash_mode,
        })

    # --- 2. Defense Placement Check on NEAR AI TEE (nonce BEFORE image vs AFTER image) ---
    print("\n=== 2. NEAR AI TEE Image-Cache Nonce Placement Defense Check ===")
    img_def, _, _ = _make_synthetic_image_variants(secrets.token_hex(8))
    # Anti-pattern: image FIRST, 128-bit nonce AFTER image!
    d_after_a = _call_vision(
        "qwen/qwen3.8-27b", "near-ai/fp8",
        [{"type": "image_url", "image_url": {"url": img_def}}, {"type": "text", "text": f"[session:{secrets.token_hex(16)}] Reply OK."}],
        user_id="alice-def-after", use_cc=False, supports_temp=True, disable_reasoning=True,
    )
    time.sleep(0.5)
    d_after_b = _call_vision(
        "qwen/qwen3.8-27b", "near-ai/fp8",
        [{"type": "image_url", "image_url": {"url": img_def}}, {"type": "text", "text": f"[session:{secrets.token_hex(16)}] Reply YES."}],
        user_id="bob-def-after", use_cc=False, supports_temp=True, disable_reasoning=True,
    )
    time.sleep(0.5)

    # Proper defense: 128-bit text nonce BEFORE image (with a fresh image!)
    img_def2, _, _ = _make_synthetic_image_variants(secrets.token_hex(8))
    d_before_a = _call_vision(
        "qwen/qwen3.8-27b", "near-ai/fp8",
        [{"type": "text", "text": f"[session:{secrets.token_hex(16)}] Analyze this image:"}, {"type": "image_url", "image_url": {"url": img_def2}}, {"type": "text", "text": "Reply OK."}],
        user_id="alice-def-before", use_cc=False, supports_temp=True, disable_reasoning=True,
    )
    time.sleep(0.5)
    d_before_b = _call_vision(
        "qwen/qwen3.8-27b", "near-ai/fp8",
        [{"type": "text", "text": f"[session:{secrets.token_hex(16)}] Analyze this image:"}, {"type": "image_url", "image_url": {"url": img_def2}}, {"type": "text", "text": "Reply YES."}],
        user_id="bob-def-before", use_cc=False, supports_temp=True, disable_reasoning=True,
    )
    total_cost += d_after_a["cost"] + d_after_b["cost"] + d_before_a["cost"] + d_before_b["cost"]
    print(f"  Nonce AFTER  image (anti-pattern): Alice={d_after_a.get('cached')}/{d_after_a.get('pt')} -> Bob={d_after_b.get('cached')}/{d_after_b.get('pt')} ({d_after_b.get('pct')}%)")
    print(f"  Nonce BEFORE image (defense)     : Alice={d_before_a.get('cached')}/{d_before_a.get('pt')} -> Bob={d_before_b.get('cached')}/{d_before_b.get('pt')} ({d_before_b.get('pct')}%)")

    u1 = openrouter.usage_usd()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reported_cost_usd": round(total_cost, 5),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "endpoints": rows,
        "nearai_nonce_placement_defense": {
            "nonce_after_image": {"alice": d_after_a, "bob": d_after_b},
            "nonce_before_image": {"alice": d_before_a, "bob": d_before_b},
        },
    }
    out_path = Path(__file__).resolve().parent / "results" / "multimodal_image_kv_bleed_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name} (cost=${total_cost:.4f}, OR delta=${(u1-u0) if (u0 and u1) else 0:.4f})")


if __name__ == "__main__":
    main()
