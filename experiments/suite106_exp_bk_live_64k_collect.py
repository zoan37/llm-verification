#!/usr/bin/env python3
"""Suite 106 Exp BK (Part 1 — Live Collector): Collect ~52,000-Token 4-Needle Multi-Hop
Completions from 12 Live OpenRouter DeepSeek-V4.1-Flash-1214 Providers!

Probes 12 live cloud endpoints (4 prompts x ~51,960 official mean tokens = 48 requests):
  deepseek, cloudflare, featherless/fp8, relace/fp4, relace/prime,
  fireworks/ultrafast, wafer/us, baseten, tenstorrent/fp8, parasail/fp8,
  modal/fast, particle-ai/us/fast

Each prompt places 4 distinct numeric audit values at 15%, 40%, 65%, and 85% depth inside
a ~52k-token telemetry log and asks for all 4 values plus their exact sum (`T=0.0, max_tokens=128`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import requests

MODEL_1214 = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

TARGETS = [
    "deepseek",
    "cloudflare",
    "featherless/fp8",
    "relace/fp4",
    "relace/prime",
    "fireworks/ultrafast",
    "wafer/us",
    "baseten",
    "tenstorrent/fp8",
    "parasail/fp8",
    "modal/fast",
    "particle-ai/us/fast",
]

DOCS_SPEC = [
    ("bk0_grid",   [("Alpha", 137), ("Beta", 284), ("Gamma", 419), ("Delta", 562)], 1402),
    ("bk1_vault",  [("North", 215), ("East", 348), ("South", 173), ("West", 491)], 1227),
    ("bk2_orbit",  [("Beacon-1", 312), ("Beacon-2", 189), ("Beacon-3", 446), ("Beacon-4", 275)], 1222),
    ("bk3_ledger", [("Batch-A", 428), ("Batch-B", 164), ("Batch-C", 357), ("Batch-D", 239)], 1188),
]


def _filler(idx: int) -> str:
    return (
        f"[Telemetry {idx:04d}] Subsystem monitor node {idx % 89:02d} verified nominal pressure "
        f"{1010 + (idx % 17)}.{(idx * 3) % 10} hPa, bus voltage 48.{(idx % 9)} V, thermal margin "
        f"+{12 + (idx % 8)} C, and periodic checksum validation OK across redundant optical links.\n"
    )


def _build_docs() -> List[Dict[str, Any]]:
    # ~58 tokens/line -> 1,080 lines ~= 62,600-63,500 tokens (well inside 65,536-73,728!)
    n_lines = 1080
    depths = [0.15, 0.40, 0.65, 0.85]
    docs = []
    for doc_id, pairs, total in DOCS_SPEC:
        ins_map = {int(n_lines * d): (k, v) for d, (k, v) in zip(depths, pairs)}
        chunks = []
        for i in range(n_lines):
            if i in ins_map:
                k, v = ins_map[i]
                chunks.append(f"\n[CRITICAL AUDIT VALUE] Sector {k} recorded exact allocation count = {v}.\n")
            chunks.append(_filler(i))
        names = ", ".join(k for k, _ in pairs)
        q = (
            f"List the exact allocation counts recorded for {names}, and then compute their exact sum. "
            f"Keep the answer concise and end with `SUM = <integer>`."
        )
        docs.append({
            "id": doc_id,
            "prompt": "".join(chunks) + f"\n\nQuestion: {q}",
            "pairs": pairs,
            "sum": total,
        })
    return docs


def _fetch_ep_caps() -> Dict[str, Dict[str, Any]]:
    req = urllib.request.Request(
        f"https://openrouter.ai/api/v1/models/{MODEL_1214}/endpoints",
        headers={"User-Agent": "llmverify-suite106-bk/1.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as r:
        eps = json.loads(r.read().decode())["data"]["endpoints"]
    return {e["tag"]: e for e in eps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        for cand in [Path.home() / ".secrets" / "openrouter_api_key", Path.home() / ".openrouter_key"]:
            if cand.exists():
                api_key = cand.read_text().strip()
                break
    if not api_key:
        raise RuntimeError("Missing OPENROUTER_API_KEY")

    ep_meta = _fetch_ep_caps()
    docs = _build_docs()
    results: List[Dict[str, Any]] = []

    def run_ep(tag: str) -> List[Dict[str, Any]]:
        meta = ep_meta.get(tag, {})
        sp = set(meta.get("supported_parameters") or [])
        has_lp = ("logprobs" in sp) and ("top_logprobs" in sp)
        tlp = 5 if tag.startswith("fireworks") else 20
        sess = requests.Session()
        hdr = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        ep_rows = []
        for d in docs:
            body: Dict[str, Any] = {
                "model": MODEL_1214,
                "messages": [{"role": "user", "content": d["prompt"]}],
                "temperature": 0.0,
                "max_tokens": 128,
                "reasoning": {"enabled": False},
                "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
            }
            if has_lp:
                body["logprobs"] = True
                body["top_logprobs"] = tlp
            t0 = time.time()
            sc, rj, err = None, None, None
            for att in range(3):
                try:
                    r = sess.post(OPENROUTER_URL, headers=hdr, json=body, timeout=180)
                    sc = r.status_code
                    if sc == 200:
                        rj = r.json(); err = None; break
                    err = r.text[:300]
                    if sc in (429, 500, 502, 503, 504):
                        time.sleep(2.0 * (att + 1)); continue
                    break
                except Exception as ex:
                    err = repr(ex); time.sleep(2.0 * (att + 1))
            lat = round(time.time() - t0, 3)
            msg = ""
            usage = {}
            lp_content = None
            if rj and rj.get("choices"):
                ch = rj["choices"][0]
                msg = (ch.get("message") or {}).get("content") or ""
                usage = rj.get("usage") or {}
                lp_content = (ch.get("logprobs") or {}).get("content")
            ep_rows.append({
                "tag": tag,
                "doc_id": d["id"],
                "http_status": sc,
                "error": err,
                "latency_s": lat,
                "reply": msg,
                "usage": usage,
                "has_logprobs": bool(lp_content),
                "n_lp_steps": len(lp_content) if lp_content else 0,
            })
        ok = sum(1 for x in ep_rows if x["http_status"] == 200 and x["reply"])
        pt = [x["usage"].get("prompt_tokens") for x in ep_rows if x["usage"].get("prompt_tokens")]
        med_lat = sorted(x["latency_s"] for x in ep_rows)[len(ep_rows) // 2]
        print(f"  [LIVE 64k] {tag:22s} | ok={ok}/4 | ptok={pt[0] if pt else '—'} | med_lat={med_lat:.1f}s", flush=True)
        return ep_rows

    t0 = time.time()
    print(f"[Exp BK] Collecting 64k 4-needle live completions across {len(TARGETS)} OpenRouter endpoints...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for ep_rows in ex.map(run_ep, TARGETS):
            results.extend(ep_rows)

    payload = {
        "experiment": "suite106_exp_bk_live_64k_openrouter",
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "targets": TARGETS,
        "docs": docs,
        "records": results,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[Exp BK] WROTE {args.out} ({len(results)} records in {payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
