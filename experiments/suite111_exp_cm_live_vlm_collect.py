#!/usr/bin/env python3
"""Suite 111 Exp CM (Phase 1): Live Multimodal VLM Audit of OpenRouter DeepSeek-V4.1-Flash-1214 Providers.

Sends 4 deterministic 896x672 crisp telemetry bar-chart PNGs (identical generator to Exp CK) to every
live OpenRouter endpoint for `deepseek/deepseek-v4.1-flash-1214` with strict `provider.only` +
`allow_fallbacks=False`, `temperature=0.0`, `reasoning.enabled=False`, `max_tokens=160`,
`logprobs=True, top_logprobs=5`.

Records:
  - HTTP status & error payload (detects endpoints that reject multimodal images or fail)
  - Actual `response["provider"]` and `usage.prompt_tokens` (reveals silent image downscaling / tiling diffs!)
  - Chart value accuracy (0..6 bar values), MAX cluster accuracy, and exact (MAX - MIN) arithmetic
  - Raw text + top-5 provider logprobs for Phase 2 local 4x H200 NVL 510 GB VLM ground-truth scoring!
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

USER_PROMPT = (
    "Inspect this telemetry bar chart carefully. List every cluster name (ALPHA through FOXTROT) "
    "with its exact numeric bar value, state which cluster is highest and which is lowest, "
    "and compute the exact difference (MAX - MIN)."
)

ROUTES = [
    "deepseek",
    "fireworks",
    "fireworks/ultrafast",
    "deepinfra/fp8",
    "chutes/fp8",
    "crusoe/fp8",
    "parasail/fp8",
    "alibaba",
    "cloudflare",
    "modal",
    "modal/fast",
    "baseten",
    "inferact-vllm",
    "wafer/mxfp4",
    "primalabs/mxfp4",
    "stepfun/fp8",
    "pearl-research/fp4",
    "river",
    "pareto-inference/fp8",
    "morph/fp8",
    "featherless/fp8",
    "relace/fp4",
    "relace/prime",
    "primeintellect",
    "particle-ai/us",
    "inference-net/fp8",
    "cohere/fp8",
    "makora/fp8",
]


def _load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_chart_png(seed: int) -> Tuple[bytes, Dict[str, Any]]:
    """Exact deterministic generator matching Exp CK (896x672 RGB PNG)."""
    rng = random.Random(11000 + seed)
    w, h = 896, 672
    img = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    f_title = _load_font(28)
    f_lbl = _load_font(22)
    f_val = _load_font(20)

    cats = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT"]
    vals = [rng.randint(14, 96) for _ in cats]
    while len(set(vals)) < len(vals):
        vals = [rng.randint(14, 96) for _ in cats]
    colors = [
        (37, 99, 235),
        (16, 185, 129),
        (245, 158, 11),
        (239, 68, 68),
        (139, 92, 246),
        (14, 165, 233),
    ]
    title = f"AUDIT CHART #{seed + 1:02d} — GPU CLUSTER UTILIZATION (%)"
    dr.text((48, 28), title, fill=(15, 23, 42), font=f_title)
    dr.line([(80, 560), (840, 560)], fill=(30, 41, 59), width=3)
    dr.line([(80, 96), (80, 560)], fill=(30, 41, 59), width=3)
    for yv in (20, 40, 60, 80, 100):
        yy = int(560 - (yv / 100.0) * 430)
        dr.line([(80, yy), (840, yy)], fill=(226, 232, 240), width=1)
        dr.text((28, yy - 10), f"{yv:3d}", fill=(71, 85, 105), font=f_val)

    for i, (c, v, col) in enumerate(zip(cats, vals, colors)):
        x0 = 112 + i * 118
        x1 = x0 + 78
        y0 = int(560 - (v / 100.0) * 430)
        dr.rectangle([(x0, y0), (x1, 560)], fill=col, outline=(15, 23, 42), width=2)
        dr.text((x0 + 18, y0 - 28), str(v), fill=(15, 23, 42), font=f_val)
        dr.text((x0 - 2, 574), c, fill=(15, 23, 42), font=f_lbl)

    max_idx = max(range(len(vals)), key=lambda j: vals[j])
    min_idx = min(range(len(vals)), key=lambda j: vals[j])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    meta = {
        "seed": seed,
        "values": dict(zip(cats, vals)),
        "max_cat": cats[max_idx],
        "max_val": vals[max_idx],
        "min_cat": cats[min_idx],
        "min_val": vals[min_idx],
        "diff": vals[max_idx] - vals[min_idx],
    }
    return buf.getvalue(), meta


def call_route(api_key: str, route: str, chart_idx: int, b64_png: str, meta: Dict[str, Any], timeout: int = 90) -> Dict[str, Any]:
    body = {
        "model": MODEL_ID,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                    {"type": "text", "text": USER_PROMPT},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 180,
        "logprobs": True,
        "top_logprobs": 5,
        "reasoning": {"enabled": False},
        "provider": {"only": [route], "allow_fallbacks": False},
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-vlm-audit",
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            lat = round(time.time() - t0, 2)
            d = json.loads(raw)
            ch = (d.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            txt = msg.get("content") or ""
            rsn = msg.get("reasoning") or msg.get("reasoning_content") or ""
            usage = d.get("usage") or {}
            lps = (ch.get("logprobs") or {}).get("content") or []
            hits = sum(1 for v in meta["values"].values() if str(v) in txt)
            max_ok = (meta["max_cat"] in txt.upper()) and (str(meta["max_val"]) in txt)
            diff_ok = str(meta["diff"]) in txt
            return {
                "route": route,
                "chart_idx": chart_idx,
                "ok": True,
                "status": 200,
                "latency_s": lat,
                "provider_logged": d.get("provider"),
                "model_logged": d.get("model"),
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "text": txt,
                "has_reasoning": bool(rsn),
                "reasoning_len": len(rsn),
                "n_logprobs": len(lps),
                "logprobs": lps,
                "val_hits": hits,
                "max_ok": max_ok,
                "diff_ok": diff_ok,
            }
    except urllib.error.HTTPError as e:
        lat = round(time.time() - t0, 2)
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            err_body = str(e)
        return {
            "route": route,
            "chart_idx": chart_idx,
            "ok": False,
            "status": e.code,
            "latency_s": lat,
            "error": err_body,
        }
    except Exception as e:
        return {
            "route": route,
            "chart_idx": chart_idx,
            "ok": False,
            "status": -1,
            "latency_s": round(time.time() - t0, 2),
            "error": repr(e)[:400],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-charts", type=int, default=4)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        kp = Path.home() / ".config/openrouter/api-key"
        if kp.exists():
            api_key = kp.read_text().strip()
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY env var or ~/.config/openrouter/api-key required")

    t0 = time.time()
    charts = [make_chart_png(i) for i in range(args.n_charts)]
    b64s = [base64.b64encode(c[0]).decode("ascii") for c in charts]
    metas = [c[1] for c in charts]

    jobs = [(r, i) for r in ROUTES for i in range(args.n_charts)]
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(call_route, api_key, r, i, b64s[i], metas[i]) for r, i in jobs]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    by_route: Dict[str, List[Dict[str, Any]]] = {r: [] for r in ROUTES}
    for rec in results:
        by_route[rec["route"]].append(rec)
    for r in by_route:
        by_route[r].sort(key=lambda x: x["chart_idx"])

    summary: Dict[str, Any] = {}
    print(f"\n[Exp CM Phase 1] Collected {len(results)} calls across {len(ROUTES)} routes in {time.time()-t0:.1f}s:\n")
    for r in ROUTES:
        recs = by_route[r]
        oks = [x for x in recs if x["ok"]]
        if not oks:
            err = recs[0].get("error", "")[:110].replace("\n", " ")
            st = recs[0].get("status")
            summary[r] = {"ok_count": 0, "n": len(recs), "status": st, "error": err}
            print(f"  FAIL {r:24s} | 0/{len(recs)} HTTP {st} | {err}")
        else:
            vals = sum(x["val_hits"] for x in oks) / len(oks)
            ptoks = [x["prompt_tokens"] for x in oks if x.get("prompt_tokens") is not None]
            ptok_m = round(sum(ptoks) / len(ptoks), 1) if ptoks else None
            diff_r = f"{sum(1 for x in oks if x['diff_ok'])}/{len(oks)}"
            max_r = f"{sum(1 for x in oks if x['max_ok'])}/{len(oks)}"
            has_lp = sum(1 for x in oks if x["n_logprobs"] > 0)
            has_rsn = sum(1 for x in oks if x["has_reasoning"])
            provs = sorted(set(str(x.get("provider_logged")) for x in oks))
            summary[r] = {
                "ok_count": len(oks),
                "n": len(recs),
                "providers_logged": provs,
                "mean_prompt_tokens": ptok_m,
                "mean_val_hits_of_6": round(vals, 2),
                "max_ok_rate": max_r,
                "diff_ok_rate": diff_r,
                "has_logprobs": f"{has_lp}/{len(oks)}",
                "has_reasoning_leak": f"{has_rsn}/{len(oks)}",
                "mean_latency_s": round(sum(x["latency_s"] for x in oks) / len(oks), 2),
            }
            print(
                f"  OK   {r:24s} | {len(oks)}/{len(recs)} | ptok={str(ptok_m):7s} | vals={vals:4.2f}/6 | max={max_r} diff={diff_r} | lp={has_lp}/{len(oks)} rsn={has_rsn}/{len(oks)} | prov={provs}"
            )

    payload = {
        "experiment": "suite111_exp_cm_live_vlm_collect",
        "model": MODEL_ID,
        "n_charts": args.n_charts,
        "elapsed_s": round(time.time() - t0, 1),
        "metas": metas,
        "chart_pngs_b64": b64s,
        "summary": summary,
        "records_by_route": by_route,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Exp CM Phase 1] Saved {args.out}")


if __name__ == "__main__":
    main()
