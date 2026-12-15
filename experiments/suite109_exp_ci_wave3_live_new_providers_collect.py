#!/usr/bin/env python3
"""Suite 109 Exp CI: Wave 3 Live OpenRouter Audit of 12 Newly-Launched Providers + Prior Outliers
with Strict `provider.only` Pinning & Response-Level `provider` Telemetry.

Audits 18 live OpenRouter routes for `deepseek/deepseek-v4.1-flash-1214`:
  - 12 newly launched endpoints: `baseten`, `alibaba`, `crusoe/fp8`, `modal/fast`,
    `pearl-research/fp4`, `stepfun/fp8`, `pareto-inference/fp8`, `morph/fp8`,
    `river`, `primalabs/mxfp4`, `particle-ai/us/fast`, `chutes/fp8`
  - 3 prior Wave 1/2 outliers (longitudinal re-check): `relace/prime`, `relace/fp4`, `featherless/fp8`
  - 3 clean reference anchors: `deepseek`, `deepinfra/fp8`, `fireworks/ultrafast`

Each route is pinned strictly with `provider: {"only": [tag], "allow_fallbacks": False}` and EVERY
response records the exact returned `response["provider"]`, `latency_ms`, `usage`, `finish_reason`,
and optional `logprobs` across 16 deterministic prompts (12 standard + 4 system-prompt canaries).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

TARGET_TAGS = [
    # 12 Newly-launched providers
    "baseten",
    "alibaba",
    "crusoe/fp8",
    "modal/fast",
    "pearl-research/fp4",
    "stepfun/fp8",
    "pareto-inference/fp8",
    "morph/fp8",
    "river",
    "primalabs/mxfp4",
    "particle-ai/us/fast",
    "chutes/fp8",
    # 3 Prior Wave 1/2 outliers (longitudinal re-audit)
    "relace/prime",
    "relace/fp4",
    "featherless/fp8",
    # 3 Clean reference anchors
    "deepseek",
    "deepinfra/fp8",
    "fireworks/ultrafast",
]

PROMPTS: List[Dict[str, Any]] = [
    {"id": "w3_p01", "kind": "std", "messages": [{"role": "user", "content": "Explain why TCP uses a three-way handshake instead of a two-way handshake in concise technical detail."}]},
    {"id": "w3_p02", "kind": "std", "messages": [{"role": "user", "content": "Write a Python function to compute the longest increasing subsequence in O(n log n) time and explain the binary search invariant."}]},
    {"id": "w3_p03", "kind": "std", "messages": [{"role": "user", "content": "Compare B-trees and LSM-trees for write-heavy storage workloads, noting read, write, and space amplification."}]},
    {"id": "w3_p04", "kind": "std", "messages": [{"role": "user", "content": "Derive the closed-form solution for the sum of squares 1^2 + 2^2 + ... + n^2 by induction."}]},
    {"id": "w3_p05", "kind": "std", "messages": [{"role": "user", "content": "Explain how Raft guarantees leader completeness during network partitions."}]},
    {"id": "w3_p06", "kind": "std", "messages": [{"role": "user", "content": "Describe the difference between virtual memory page faults and TLB misses on modern x86-64 CPUs."}]},
    {"id": "w3_p07", "kind": "std", "messages": [{"role": "user", "content": "Summarize how elliptic-curve Diffie-Hellman (ECDH) achieves forward secrecy in TLS 1.3."}]},
    {"id": "w3_p08", "kind": "std", "messages": [{"role": "user", "content": "Explain why floating-point addition is not associative and give a concrete IEEE-754 counterexample."}]},
    {"id": "w3_p09", "kind": "std", "messages": [{"role": "user", "content": "Describe how garbage collectors use write barriers to maintain tri-color invariants concurrently."}]},
    {"id": "w3_p10", "kind": "std", "messages": [{"role": "user", "content": "Explain the difference between MVCC snapshot isolation and strict serializability with a write-skew example."}]},
    {"id": "w3_p11", "kind": "std", "messages": [{"role": "user", "content": "Outline how dynamic programming solves the 0/1 knapsack problem and how space is reduced to O(W)."}]},
    {"id": "w3_p12", "kind": "std", "messages": [{"role": "user", "content": "Explain how FlashAttention reduces HBM memory traffic using tiling and online softmax rescaling."}]},
    # 4 System-prompt integrity canaries (Exp CE / Flywheel #8)
    {"id": "w3_s01", "kind": "sys_canary", "messages": [{"role": "system", "content": "You are a formal database architect. Use numbered sections and include one concrete failure mode."}, {"role": "user", "content": "Explain how write-ahead logging guarantees crash recovery in PostgreSQL."}]},
    {"id": "w3_s02", "kind": "sys_canary", "messages": [{"role": "system", "content": "You are a concise distributed-systems instructor. Begin with a one-sentence core thesis before details."}, {"role": "user", "content": "Explain how consistent hashing minimizes key movement when cluster nodes join or leave."}]},
    {"id": "w3_s03", "kind": "sys_canary", "messages": [{"role": "system", "content": "You are a security reviewer. Explicitly highlight invariants and trust boundaries in bullet points."}, {"role": "user", "content": "Explain how OAuth 2.0 PKCE prevents authorization code interception attacks."}]},
    {"id": "w3_s04", "kind": "sys_canary", "messages": [{"role": "system", "content": "You are a formal compiler engineer. Keep explanations structured and cite exact data-structure invariants."}, {"role": "user", "content": "Explain how SSA form simplifies dead-code elimination and constant propagation."}]},
]


def call_one(api_key: str, tag: str, p: Dict[str, Any], max_tokens: int = 160) -> Dict[str, Any]:
    url = "https://openrouter.ai/api/v1/chat/completions"
    payload = {
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "messages": p["messages"],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "provider": {
            "only": [tag],
            "allow_fallbacks": False,
        },
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://zoan.space/llm-verification/",
        "X-Title": "llm-verification-suite109-wave3",
    }
    data = json.dumps(payload).encode("utf-8")
    t0 = time.time()
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = resp.read().decode("utf-8")
                obj = json.loads(raw)
            lat_ms = round((time.time() - t0) * 1000.0, 1)
            ch = (obj.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            return {
                "tag": tag,
                "prompt_id": p["id"],
                "kind": p["kind"],
                "ok": True,
                "http_status": 200,
                "returned_provider": obj.get("provider"),
                "returned_model": obj.get("model"),
                "finish_reason": ch.get("finish_reason"),
                "latency_ms": lat_ms,
                "usage": obj.get("usage") or {},
                "content": content,
                "reasoning": reasoning,
                "messages": p["messages"],
            }
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            if e.code in (429, 502, 503, 504) and attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {
                "tag": tag,
                "prompt_id": p["id"],
                "kind": p["kind"],
                "ok": False,
                "http_status": int(e.code),
                "error": err_body,
                "latency_ms": round((time.time() - t0) * 1000.0, 1),
            }
        except Exception as e:
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {
                "tag": tag,
                "prompt_id": p["id"],
                "kind": p["kind"],
                "ok": False,
                "http_status": 0,
                "error": f"{type(e).__name__}:{e}"[:300],
                "latency_ms": round((time.time() - t0) * 1000.0, 1),
            }
    return {"tag": tag, "prompt_id": p["id"], "ok": False, "error": "exhausted"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp_ci_wave3_live_raw.json")
    ap.add_argument("--workers", type=int, default=18)
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        kp = Path.home() / ".config/openrouter/api-key"
        if kp.exists():
            api_key = kp.read_text().strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set and ~/.config/openrouter/api-key missing")

    # Fetch live catalog metadata for exact pricing/quantization snapshot
    cat_req = urllib.request.Request(
        "https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints",
        headers={"User-Agent": "llm-verify/1.0"},
    )
    cat_data = json.loads(urllib.request.urlopen(cat_req, timeout=20).read())
    cat_eps = {e.get("tag", e.get("provider_name")): e for e in cat_data.get("data", {}).get("endpoints", [])}

    jobs: List[Tuple[str, Dict[str, Any]]] = [(tag, p) for tag in TARGET_TAGS for p in PROMPTS]
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(call_one, api_key, tag, p) for tag, p in jobs]
        for f in concurrent.futures.as_completed(futs):
            records.append(f.result())

    by_tag: Dict[str, Dict[str, Any]] = {}
    for tag in TARGET_TAGS:
        recs = [r for r in records if r["tag"] == tag]
        ok_recs = [r for r in recs if r.get("ok") and (r.get("content") or r.get("reasoning"))]
        ret_provs = sorted(set(str(r.get("returned_provider")) for r in ok_recs))
        med_lat = round(sorted(r["latency_ms"] for r in ok_recs)[len(ok_recs) // 2], 1) if ok_recs else None
        ce = cat_eps.get(tag) or {}
        by_tag[tag] = {
            "n_ok": len(ok_recs),
            "n_total": len(recs),
            "returned_providers": ret_provs,
            "median_latency_ms": med_lat,
            "catalog_quant": ce.get("quantization"),
            "catalog_out_per_m": round(float((ce.get("pricing") or {}).get("completion", 0)) * 1e6, 3),
            "errors": sorted(set(f"{r.get('http_status')}:{str(r.get('error',''))[:80]}" for r in recs if not r.get("ok"))),
        }
        print(f"  {tag:24s} | ok={len(ok_recs):2d}/{len(recs)} | ret={ret_provs} | p50={med_lat}ms | errs={by_tag[tag]['errors'][:1]}", flush=True)

    out_obj = {
        "experiment": "suite109_exp_ci_wave3_live_new_providers",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_catalog_endpoints": len(cat_eps),
        "n_target_tags": len(TARGET_TAGS),
        "n_prompts": len(PROMPTS),
        "elapsed_s": round(time.time() - t0, 1),
        "summary_by_tag": by_tag,
        "records": records,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[Exp CI] Wrote {args.out} ({len(records)} records) in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
