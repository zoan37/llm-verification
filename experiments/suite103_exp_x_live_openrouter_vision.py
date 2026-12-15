#!/usr/bin/env python3
"""Suite 103 Exp X-Live: Live OpenRouter Multimodal Vision Audit for DeepSeek-V4.1-Flash-1214.

Sends the EXACT 6 synthetic 1024x1024 visual acuity / fine-print / chart / grid probes from
`suite102_exp_x_multimodal_vision_510gb.py` as base64 PNGs to live OpenRouter endpoints,
records accuracy, latency, and replies, so our local 510 GB multimodal referee can detect
silent server-side image downscaling or JPEG re-compression via logit regret!
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

# Import exact synthetic 1024x1024 probe generator from Exp X
sys.path.insert(0, str(Path(__file__).resolve().parent))
from suite102_exp_x_multimodal_vision_510gb import build_vision_probes


def _img_to_data_url(img: Any) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _load_openrouter_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key", Path.home() / ".config/openrouter/key", Path.home() / ".env"):
        if p.exists():
            txt = p.read_text().strip()
            for line in txt.splitlines():
                line = line.strip()
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
                if line.startswith("sk-or-"):
                    return line
    raise RuntimeError("OPENROUTER_API_KEY not found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--targets",
        default="deepseek,cloudflare,deepinfra/fp8,fireworks,baseten,stepfun/fp8,wafer/mxfp4,relace/fp4,featherless/fp8,modal,alibaba,chutes/fp8,parasail/fp8,primalabs/mxfp4,cohere/fp8,inferact-vllm",
    )
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    api_key = _load_openrouter_key()
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    probes = build_vision_probes()
    probe_urls = [(pid, _img_to_data_url(img), prompt, exp) for pid, img, prompt, exp in probes]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://zoan.space/llm-verification",
        "X-Title": "llm-verification-exp-x-live",
    }

    def run_endpoint(tag: str) -> List[dict]:
        rows = []
        ok_cnt = 0
        err_cnt = 0
        for pid, data_url, prompt, exp in probe_urls:
            body = {
                "model": "deepseek/deepseek-v4.1-flash-1214",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 96,
                "reasoning": {"enabled": False},
                "provider": {"order": [tag], "allow_fallbacks": False},
            }
            t0 = time.perf_counter()
            status = None
            err = None
            text = ""
            prov_actual = None
            usage = None
            try:
                r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=body, timeout=90)
                status = r.status_code
                if status == 200:
                    j = r.json()
                    prov_actual = j.get("provider")
                    usage = j.get("usage")
                    choices = j.get("choices") or []
                    if choices:
                        text = str((choices[0].get("message") or {}).get("content") or "").strip()
                else:
                    err = r.text[:240]
                    err_cnt += 1
            except Exception as e:
                err = str(e)[:240]
                err_cnt += 1
            dt = round(time.perf_counter() - t0, 3)
            hit = (exp.lower() in text.lower()) if text else False
            ok_cnt += int(hit)
            rows.append({
                "tag": tag,
                "probe_id": pid,
                "expected": exp,
                "http_status": status,
                "provider_actual": prov_actual,
                "latency_s": dt,
                "usage": usage,
                "error": err,
                "reply_text": text,
                "hit": hit,
            })
            # If first probe clearly returns 400/404 unsupported image/endpoint, stop early for this tag
            if pid == probe_urls[0][0] and status in (400, 404, 422):
                break
        print(f"  [Exp X-Live] {tag:18s} | n={len(rows)} | acc={ok_cnt}/{len(rows)} | err={err_cnt}" + (f" | err0={rows[0]['error'][:70]}" if err_cnt and rows[0]["error"] else ""), flush=True)
        return rows

    all_rows: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(run_endpoint, targets):
            all_rows.extend(res)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"[Exp X-Live] WROTE {out_p} ({len(all_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
