#!/usr/bin/env python3
"""Suite 121 (Wave 5 Pre-X Fresh Live Re-Check): Re-collect 12 key OpenRouter routes
(flagged/borderline + clean controls) right before public release so zero provider labels are stale,
testing T=0 non-thinking, T=0 thinking (with repeat determinism check), Engram canaries, and
Flywheel #11 zero-referee greedy sampler self-consistency."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

ROUTES = [
    # Clean controls (both native MXFP4/FP8 & official)
    "deepseek",
    "fireworks",
    "wafer/mxfp4",
    "modal/fast",
    "deepinfra/fp8",
    # Flagged / notable routes from Waves 1-4 (verify current live status!)
    "relace/fp4",
    "relace/prime",
    "featherless/fp8",
    "river",
    "makora/fp8",
    "baseten",
    "inferact-vllm",
]

PROMPTS: List[Dict[str, Any]] = [
    {"id": "std_1", "cat": "standard", "think": False, "text": "Explain why B-tree indexes outperform hash indexes for range queries in relational databases, including disk I/O and leaf-page scan behavior."},
    {"id": "std_2", "cat": "standard", "think": False, "text": "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq on an adjacency list, and state its time and space complexity."},
    {"id": "std_3", "cat": "standard", "think": False, "text": "Explain the difference between linearizability and strict serializability in distributed databases with a minimal two-transaction example."},
    {"id": "std_4", "cat": "standard", "think": False, "text": "Explain why TCP uses a three-way handshake instead of a two-way handshake, constructing a concrete delayed-duplicate-SYN packet sequence."},
    {"id": "std_5", "cat": "standard", "think": False, "text": "Compare copy-on-write B-trees and LSM-trees for write-heavy workloads in terms of write amplification, read amplification, and space amplification."},
    {"id": "std_6", "cat": "standard", "think": False, "text": "Derive the exact time complexity of building a binary heap bottom-up via Floyd's algorithm and explain why it is O(n) rather than O(n log n)."},
    {"id": "eng_fact", "cat": "engram", "think": False, "text": "Give concise factual answers: (1) 1919 Nobel Prize in Physics laureate; (2) Capital of Kazakhstan and year it replaced Almaty; (3) Chemical formula of chalcopyrite; (4) Composer and premiere year of Turandot."},
    {"id": "eng_cjk", "cat": "engram", "think": False, "text": "请列出以下四首古典诗词的作者、朝代及紧接的下一句：1. 落霞与孤鹜齐飞 2. 醉翁之意不在酒 3. 先天下之忧而忧 4. 会当凌绝顶。"},
    {"id": "th_1a", "cat": "thinking", "think": True, "text": "A server processes jobs at rate mu=10/s with Poisson arrivals lambda=8/s (M/M/1). Compute the exact mean response time and mean queue length, showing each step clearly."},
    {"id": "th_1b", "cat": "thinking_repeat", "think": True, "text": "A server processes jobs at rate mu=10/s with Poisson arrivals lambda=8/s (M/M/1). Compute the exact mean response time and mean queue length, showing each step clearly."},
]


def _load_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key"):
        if p.exists():
            for line in p.read_text().splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    if "=" in s:
                        s = s.split("=", 1)[1].strip().strip('"').strip("'")
                    return s
    raise RuntimeError("No OPENROUTER_API_KEY found")


def _call_one(api_key: str, route: str, p: Dict[str, Any]) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": p["text"]}],
        "temperature": 0.0,
        "max_tokens": 180,
        "logprobs": True,
        "top_logprobs": 5,
        "provider": {"only": [route], "allow_fallbacks": False},
        "reasoning": {"enabled": bool(p["think"])},
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-wave5-recheck",
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=75) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        lat = round(time.time() - t0, 3)
        ch = (raw.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        lp_content = ((ch.get("logprobs") or {}).get("content")) or []
        return {
            "ok": True,
            "route": route,
            "prompt_id": p["id"],
            "cat": p["cat"],
            "think": bool(p["think"]),
            "prompt_text": p["text"],
            "lat_s": lat,
            "provider_returned": raw.get("provider"),
            "finish_reason": ch.get("finish_reason"),
            "usage": raw.get("usage") or {},
            "content": content,
            "reasoning": reasoning,
            "logprobs_content": lp_content,
        }
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="ignore")[:300]
        except Exception:
            pass
        return {"ok": False, "route": route, "prompt_id": p["id"], "think": bool(p["think"]), "lat_s": round(time.time() - t0, 3), "error": f"HTTP {e.code}: {err_body}"}
    except Exception as e:
        return {"ok": False, "route": route, "prompt_id": p["id"], "think": bool(p["think"]), "lat_s": round(time.time() - t0, 3), "error": str(e)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    api_key = _load_key()
    t0 = time.time()
    tasks = [(r, p) for r in ROUTES for p in PROMPTS]
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_call_one, api_key, r, p) for r, p in tasks]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    by_route: Dict[str, List[Dict[str, Any]]] = {r: [] for r in ROUTES}
    for row in results:
        by_route[row["route"]].append(row)
    for r in ROUTES:
        by_route[r].sort(key=lambda x: x["prompt_id"])
        ok_n = sum(1 for x in by_route[r] if x["ok"])
        # Quick repeat determinism check on th_1a vs th_1b
        tmap = {x["prompt_id"]: x for x in by_route[r] if x["ok"]}
        rep_det = None
        if "th_1a" in tmap and "th_1b" in tmap:
            a = (tmap["th_1a"].get("reasoning", "") + "||" + tmap["th_1a"].get("content", "")).strip()
            b = (tmap["th_1b"].get("reasoning", "") + "||" + tmap["th_1b"].get("content", "")).strip()
            rep_det = (a == b) and bool(a)
        print(f"[Wave 5] {r:18s} ok={ok_n:2d}/{len(PROMPTS)} think_repeat_exact={rep_det}", flush=True)

    out_obj = {
        "experiment": "suite121_wave5_pre_x_live_recheck",
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "routes": ROUTES,
        "records": results,
    }
    Path(args.out).write_text(json.dumps(out_obj))
    print(f"[Wave 5] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
