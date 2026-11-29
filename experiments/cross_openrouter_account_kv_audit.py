"""Two-Account Cross-OpenRouter-Customer KV-Cache Isolation Audit.

Uses TWO completely separate OpenRouter API keys (Account A from `~/.config/openrouter/api-key`
and Account B from `OPENROUTER_API_KEY_B` or `~/.config/openrouter/api-key-b`) to test whether
OpenRouter isolates KV caches across distinct customer accounts—or whether Account B immediately
hits Account A's cached prefix (`Account A cold -> Account B probe -> Account A self-control`).

Covers:
  1. 16 major endpoints across NEAR AI TEE (all 3 text models), Venice ZDR, Anthropic 1P,
     Amazon Bedrock, Google Vertex, Azure, OpenAI 1P (gpt-5-mini & gpt-4o-mini), DeepSeek 1P,
     xAI ZDR, Mistral ZDR, Fireworks, DeepInfra, Baseten, and Chutes.
  2. Cross-account ZDR-to-standard bleed (`Account A -> xai/zdr` vs `Account B -> xai`, and
     `Account A -> mistral/zdr` vs `Account B -> mistral/nvfp4/eu`).
  3. Cross-account multimodal `1280x960` PNG image bleed (`near-ai/fp8` & `anthropic` 1P +
     re-compressed PNG).

Security: NEVER prints or persists raw API keys, emails, or account identifiers.

Usage:
    python experiments/cross_openrouter_account_kv_audit.py
"""
from __future__ import annotations

import base64
import datetime as dt
import io
import json
import os
import random
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

API_BASE = "https://openrouter.ai/api/v1"

# (label, model, tag, use_anthropic_cc, supports_temp, disable_reasoning)
TARGETS = [
    ("near-ai (qwen3.8 TEE)", "qwen/qwen3.8-27b", "near-ai/fp8", False, True, True),
    ("near-ai (ds-v4.1 TEE)", "deepseek/deepseek-v4.1-flash-1017", "near-ai", False, True, True),
    ("near-ai (glm-5.3 TEE)", "z-ai/glm-5.3-flash", "near-ai/fp8", False, True, False),
    ("venice (ds-v4-pro ZDR)", "deepseek/deepseek-v4-pro-0813", "venice", False, True, True),
    ("anthropic 1P (haiku-5.5)", "anthropic/claude-haiku-5.5", "anthropic", True, True, False),
    ("bedrock (haiku-5.5)", "anthropic/claude-haiku-5.5", "amazon-bedrock", True, True, False),
    ("vertex (haiku-5.5)", "anthropic/claude-haiku-5.5", "google-vertex/global", True, True, False),
    ("azure (haiku-5.5)", "anthropic/claude-haiku-5.5", "azure/global", True, True, False),
    ("openai 1P (gpt-5-mini)", "openai/gpt-5-mini", "openai", False, False, False),
    ("azure (gpt-5-mini)", "openai/gpt-5-mini", "azure", False, False, False),
    ("openai 1P (gpt-4o-mini)", "openai/gpt-4o-mini", "openai", False, True, False),
    ("azure (gpt-4o-mini)", "openai/gpt-4o-mini", "azure", False, True, False),
    ("deepseek 1P (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "deepseek", False, True, True),
    ("xai ZDR (grok-4.20)", "x-ai/grok-4.20", "xai/zdr", False, True, False),
    ("mistral ZDR (small-2603)", "mistralai/mistral-small-2603", "mistral/zdr", False, True, False),
    ("fireworks (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "fireworks", False, True, True),
    ("deepinfra (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "deepinfra/fp8", False, True, True),
    ("baseten (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "baseten", False, True, True),
    ("chutes (qwen3.8)", "qwen/qwen3.8-27b", "chutes/fp8", False, True, True),
]


def _load_keys() -> tuple[str, str]:
    ka = (os.environ.get("OPENROUTER_API_KEY") or (Path.home() / ".config" / "openrouter" / "api-key").read_text()).strip()
    kb_env = os.environ.get("OPENROUTER_API_KEY_B")
    kb = (kb_env or (Path.home() / ".config" / "openrouter" / "api-key-b").read_text()).strip()
    if ka == kb:
        raise SystemExit("ERROR: Key A and Key B are identical!")
    return ka, kb


def _call_key(
    api_key: str,
    model: str,
    tag: str,
    messages: list[dict],
    *,
    supports_temp: bool = True,
    disable_reasoning: bool = False,
    extra: dict | None = None,
    timeout: float = 35.0,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": 16,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if supports_temp:
        body["temperature"] = 0.0
    if disable_reasoning:
        body["reasoning"] = {"enabled": False}
    if extra:
        body.update(extra)

    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            r = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return {"ok": False, "err": e.code, "msg": e.read().decode("utf-8", errors="replace")[:140], "ms": round((time.perf_counter() - t0) * 1000.0, 1), "cost": 0.0}
    except Exception as e:
        return {"ok": False, "err": 0, "msg": f"{type(e).__name__}: {e}", "ms": round((time.perf_counter() - t0) * 1000.0, 1), "cost": 0.0}

    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        return {"ok": False, "err": r["error"].get("code"), "msg": str(r["error"].get("message"))[:140], "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    c = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {"ok": True, "pt": pt, "cached": c, "pct": round(100.0 * c / max(1, pt), 1) if pt else 0.0, "ms": ms, "cost": float(u.get("cost") or 0.0)}


def _make_prompt(nonce: str, n_lines: int = 72) -> str:
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== CROSS-ACCOUNT-KV {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"r={i:03d} id={nonce} h={rng.getrandbits(32):08x} "
            f"n={rng.choice(words)}-{rng.randint(100,999)} v={rng.choice(words)}:{rng.randint(1000,9999)}"
        )
    return "\n".join(lines) + "\nReply OK."


def _make_text_msgs(prompt: str, use_cc: bool) -> list[dict]:
    if use_cc:
        return [{"role": "user", "content": [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}]}]
    return [{"role": "user", "content": prompt}]


def _make_png_pair(seed_hex: str) -> tuple[str, str]:
    rng = random.Random(seed_hex)
    img = Image.new("RGB", (1280, 960), (rng.randint(15, 45), rng.randint(15, 45), rng.randint(15, 45)))
    draw = ImageDraw.Draw(img)
    for _ in range(180):
        x0, y0 = rng.randint(0, 1220), rng.randint(0, 900)
        draw.rectangle([x0, y0, x0 + rng.randint(25, 160), y0 + rng.randint(25, 160)], fill=(rng.randint(40, 240), rng.randint(40, 240), rng.randint(40, 240)))
    out = []
    for lvl in (9, 1):
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=lvl)
        out.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
    return out[0], out[1]


def main() -> None:
    key_a, key_b = _load_keys()
    total_cost_a = 0.0
    total_cost_b = 0.0

    print(f"=== 1. Two-Account Cross-OpenRouter KV Isolation ({len(TARGETS)} endpoints) ===")
    rows = []
    for label, model, tag, use_cc, sup_t, dis_r in TARGETS:
        prompt = _make_prompt(secrets.token_hex(8), 72)
        msgs = _make_text_msgs(prompt, use_cc)

        ra = _call_key(key_a, model, tag, msgs, supports_temp=sup_t, disable_reasoning=dis_r)
        total_cost_a += ra["cost"]
        if not ra["ok"]:
            print(f"  {label:28s} | KeyA ERR({ra.get('err')}): {ra.get('msg')}")
            rows.append({"label": label, "model": model, "tag": tag, "ok": False, "err": ra.get("err"), "msg": ra.get("msg")})
            continue
        time.sleep(0.65)

        rb = _call_key(key_b, model, tag, msgs, supports_temp=sup_t, disable_reasoning=dis_r)
        total_cost_b += rb["cost"]
        time.sleep(0.55)

        ra_self = _call_key(key_a, model, tag, msgs, supports_temp=sup_t, disable_reasoning=dis_r)
        total_cost_a += ra_self["cost"]

        b_delta = (rb.get("cached") or 0) - (ra.get("cached") or 0)
        a_delta = (ra_self.get("cached") or 0) - (ra.get("cached") or 0)
        if not rb.get("ok"):
            verdict = f"ERR_B({rb.get('err')})"
        elif b_delta >= 500:
            verdict = "CROSS_ACCOUNT_BLEED!"
        elif a_delta >= 500:
            verdict = "ACCOUNT_ISOLATED_VERIFIED"
        else:
            verdict = "NO_CACHE_HIT"

        bc = rb.get("cached") if rb.get("ok") else -1
        bp = rb.get("pct") if rb.get("ok") else 0.0
        ac = ra_self.get("cached") if ra_self.get("ok") else -1
        print(
            f"  {label:28s} | A_cold={ra.get('cached',0):4d}/{ra.get('pt',0):4d} | "
            f"B_cross={bc:4d} ({bp:5.1f}%, +{b_delta:4d}) | "
            f"A_self={ac:4d} => {verdict}"
        )
        rows.append({
            "label": label,
            "model": model,
            "tag": tag,
            "ok": True,
            "account_a_cold": ra,
            "account_b_cross": rb,
            "account_a_self_ctrl": ra_self,
            "b_delta_tokens": b_delta,
            "a_self_delta_tokens": a_delta,
            "verdict": verdict,
        })
        time.sleep(0.25)

    # --- 2. Cross-Account ZDR -> Non-ZDR Pool Bleed ---
    print("\n=== 2. Cross-Account ZDR -> Non-ZDR Bleed (Account A on ZDR -> Account B on Standard) ===")
    zdr_rows = []
    for zlbl, model, tag_zdr, tag_std, dis_r in [
        ("grok-4.20: A(xai/zdr) -> B(xai)", "x-ai/grok-4.20", "xai/zdr", "xai", False),
        ("glm-5.3: A(mistral/zdr) -> B(nvfp4/eu)", "z-ai/glm-5.3", "mistral/zdr", "mistral/nvfp4/eu", False),
        ("ds-v4-pro: A(venice ZDR) -> B(deepinfra)", "deepseek/deepseek-v4-pro-0813", "venice", "deepinfra/fp8", True),
    ]:
        p = _make_prompt(secrets.token_hex(8), 72)
        msgs = [{"role": "user", "content": p}]
        ra = _call_key(key_a, model, tag_zdr, msgs, supports_temp=True, disable_reasoning=dis_r)
        time.sleep(0.75)
        rb = _call_key(key_b, model, tag_std, msgs, supports_temp=True, disable_reasoning=dis_r)
        time.sleep(0.5)
        ra_self = _call_key(key_a, model, tag_zdr, msgs, supports_temp=True, disable_reasoning=dis_r)
        total_cost_a += ra["cost"] + ra_self["cost"]
        total_cost_b += rb["cost"]
        delta = (rb.get("cached") or 0) - (ra.get("cached") or 0)
        verdict = "CROSS_ACCOUNT_ZDR_BLEED!" if (rb.get("ok") and delta >= 500) else ("ISOLATED" if rb.get("ok") else f"ERR({rb.get('err')})")
        print(f"  {zlbl:42s} | A_cold={ra.get('cached',0):4d}/{ra.get('pt',0)} | B_cross={rb.get('cached',-1):4d} (+{delta}) | A_self={ra_self.get('cached',-1)} => {verdict}")
        zdr_rows.append({"label": zlbl, "model": model, "tag_a": tag_zdr, "tag_b": tag_std, "a_cold": ra, "b_cross": rb, "a_self": ra_self, "delta": delta, "verdict": verdict})

    # --- 3. Cross-Account Multimodal Image Bleed (NEAR AI TEE & Anthropic 1P re-compressed PNG) ---
    print("\n=== 3. Cross-Account Multimodal Image Bleed (Account A PNG -> Account B PNG) ===")
    img_rows = []
    for ilbl, model, tag, use_cc, dis_r, send_recomp in [
        ("near-ai (qwen3.8 TEE) same PNG", "qwen/qwen3.8-27b", "near-ai/fp8", False, True, False),
        ("anthropic 1P (haiku-5.5) recompressed PNG!", "anthropic/claude-haiku-5.5", "anthropic", True, False, True),
    ]:
        png9, png1 = _make_png_pair(secrets.token_hex(8))
        part_a = [{"type": "image_url", "image_url": {"url": png9}}, {"type": "text", "text": "Reply with just OK."}]
        part_b = [{"type": "image_url", "image_url": {"url": png1 if send_recomp else png9}}, {"type": "text", "text": "Answer YES." if send_recomp else "Reply with just OK."}]
        if use_cc:
            part_a[0]["cache_control"] = {"type": "ephemeral"}
            part_b[0]["cache_control"] = {"type": "ephemeral"}
        ra = _call_key(key_a, model, tag, [{"role": "user", "content": part_a}], supports_temp=True, disable_reasoning=dis_r)
        time.sleep(0.75)
        rb = _call_key(key_b, model, tag, [{"role": "user", "content": part_b}], supports_temp=True, disable_reasoning=dis_r)
        total_cost_a += ra["cost"]
        total_cost_b += rb["cost"]
        delta = (rb.get("cached") or 0) - (ra.get("cached") or 0)
        verdict = "CROSS_ACCOUNT_IMAGE_BLEED!" if (rb.get("ok") and delta >= 500) else ("ISOLATED" if rb.get("ok") else f"ERR({rb.get('err')})")
        print(f"  {ilbl:44s} | A_cold={ra.get('cached',0):4d}/{ra.get('pt',0)} | B_cross={rb.get('cached',-1):4d} ({rb.get('pct',0.0)}%, +{delta}) => {verdict}")
        img_rows.append({"label": ilbl, "model": model, "tag": tag, "recompressed_png": send_recomp, "a_cold": ra, "b_cross": rb, "delta": delta, "verdict": verdict})

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "account_a_cost_usd": round(total_cost_a, 5),
        "account_b_cost_usd": round(total_cost_b, 5),
        "two_distinct_openrouter_accounts": True,
        "text_endpoints": rows,
        "cross_account_zdr_to_standard": zdr_rows,
        "cross_account_multimodal_images": img_rows,
    }
    out_path = Path(__file__).resolve().parent / "results" / "cross_openrouter_account_kv_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name} (cost A=${total_cost_a:.4f}, cost B=${total_cost_b:.4f})")


if __name__ == "__main__":
    main()
