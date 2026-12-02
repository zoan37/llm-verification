#!/usr/bin/env python3
"""Verify OpenRouter HTTP image URL vs base64 data URI vision token parity.

Requires:
    export OPENROUTER_API_KEY="sk-or-..."
    python3 bench_url_vs_b64.py
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request

API_URL = "https://openrouter.ai/api/v1/chat/completions"
PUBLIC_PNG_URL = "https://raw.githubusercontent.com/zoan37/llm-verification/main/experiments/results/vision_chart_2400.png"


def main():
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY in the environment before running.")

    png_bytes = urllib.request.urlopen(PUBLIC_PNG_URL, timeout=15).read()
    b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    print(f"Downloaded public PNG ({len(png_bytes)} bytes): {PUBLIC_PNG_URL}")

    for model, prov, reasoning in [
        ("deepseek/deepseek-v4.1-flash", ["fireworks"], {"enabled": False}),
        ("z-ai/glm-5.3-flash", ["together"], {"enabled": True, "effort": "low"}),
        ("anthropic/claude-haiku-5.5", None, {"enabled": False}),
    ]:
        for kind, img in [("http_url", PUBLIC_PNG_URL), ("base64", b64)]:
            body: dict = {
                "model": model,
                "temperature": 0,
                "max_tokens": 16,
                "reasoning": reasoning,
                "usage": {"include": True},
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Reply OK."}, {"type": "image_url", "image_url": {"url": img, "detail": "high"}}]}],
            }
            if prov:
                body["provider"] = {"order": prov, "allow_fallbacks": False}
            req = urllib.request.Request(
                API_URL,
                data=json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as r:
                d = json.loads(r.read().decode())
            u = d.get("usage") or {}
            print(f"  {model:30s} {kind:8s} prov={str(d.get('provider')):22s} pt={u.get('prompt_tokens')} cost=${u.get('cost')}")


if __name__ == "__main__":
    main()
