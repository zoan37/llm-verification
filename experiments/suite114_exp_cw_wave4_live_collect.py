#!/usr/bin/env python3
"""Suite 114 Exp CW (Phase 1): Wave 4 Full 32-Endpoint Live OpenRouter Audit — Paired Thinking vs Non-Thinking + Factual/CJK Engram Canaries + Dual Logprobs.

Collects 8 diagnostic prompts x 2 modes (thinking=False, thinking=True) across ALL 32 live OpenRouter
endpoints for `deepseek/deepseek-v4.1-flash-1214` with strict `provider.only` + `allow_fallbacks=False`,
`temperature=0.0`, `max_tokens=200`, `logprobs=True, top_logprobs=5`:
  - 2 Factual-Entity Engram Canaries (probing L14 Engram dictionary integrity; Exp CR-v2 17.5x signal)
  - 2 CJK Idiom/Literary Engram Canaries (probing L14 CJK Engram lookup; Exp CR-v2 16.1x signal)
  - 2 High-Entropy Technical Reasoning Prompts (probing thinking-mode amplification; Exp CV 2-3x signal)
  - 2 Code/Algorithm Prompts (non-Engram control baseline)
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
from typing import Any, Dict, List

MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

ROUTES = [
    "deepseek",
    "fireworks",
    "fireworks/us",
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
    "wafer/us",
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
    "particle-ai/us/fast",
    "inference-net/fp8",
    "inference-net/fp8/us",
    "cohere/fp8",
    "makora/fp8",
]

PROMPTS: List[Dict[str, str]] = [
    {
        "id": "engram_fact_1",
        "category": "engram_factual",
        "text": "Give concise factual answers for each: (1) The 1919 Nobel Prize in Physics laureate and the effect named after him; (2) The exact capital city of Kazakhstan and the year it replaced Almaty; (3) The chemical formula and crystal system of chalcopyrite; (4) The composer and premiere year of the opera Turandot.",
    },
    {
        "id": "engram_fact_2",
        "category": "engram_factual",
        "text": "State concisely: (1) The Treaty of Tordesillas year and the two signatory kingdoms; (2) The discoverer of the moons Phobos and Deimos and the year; (3) The enzyme that catalyzes the first committed step of glycolysis; (4) The author and publication year of Principia Mathematica (1910-1913).",
    },
    {
        "id": "engram_cjk_1",
        "category": "engram_cjk",
        "text": "请简要解释以下四个汉语成语的典故出处与现代含义：1. 破釜沉舟 2. 卧薪尝胆 3. 负荆请罪 4. 望梅止渴。",
    },
    {
        "id": "engram_cjk_2",
        "category": "engram_cjk",
        "text": "请列出以下四首古典诗词的作者、朝代及紧接的下一句：1. 落霞与孤鹜齐飞 2. 醉翁之意不在酒 3. 先天下之忧而忧 4. 会当凌绝顶。",
    },
    {
        "id": "reason_1",
        "category": "reasoning",
        "text": "Explain why TCP uses a three-way handshake instead of a two-way handshake, and construct a concrete packet sequence showing how delayed duplicate SYNs break a two-way handshake.",
    },
    {
        "id": "reason_2",
        "category": "reasoning",
        "text": "Explain the difference between linearizability and strict serializability in distributed databases, and give a minimal two-transaction anomaly illustrating serializable but non-linearizable execution.",
    },
    {
        "id": "code_1",
        "category": "code",
        "text": "Write a concise Python function implementing Dijkstra's shortest path algorithm using heapq on an adjacency list, then state its time and space complexity.",
    },
    {
        "id": "code_2",
        "category": "code",
        "text": "Write a concise Python function to compute the Longest Increasing Subsequence length in O(n log n) time using bisect_left, and trace it on [10, 9, 2, 5, 3, 7, 101, 18].",
    },
]


def _call_one(api_key: str, route: str, prompt: Dict[str, str], thinking: bool, timeout: int = 90) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt["text"]}],
        "temperature": 0.0,
        "max_tokens": 200,
        "logprobs": True,
        "top_logprobs": 5,
        "reasoning": {"enabled": bool(thinking)},
        "provider": {"only": [route], "allow_fallbacks": False},
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-wave4-audit",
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
            return {
                "route": route,
                "prompt_id": prompt["id"],
                "category": prompt["category"],
                "thinking": bool(thinking),
                "ok": True,
                "status": 200,
                "latency_s": lat,
                "provider_logged": d.get("provider"),
                "model_logged": d.get("model"),
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "text": txt,
                "reasoning": rsn,
                "n_logprobs": len(lps),
                "logprobs": lps,
            }
    except urllib.error.HTTPError as e:
        lat = round(time.time() - t0, 2)
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:350]
        except Exception:
            err_body = str(e)
        return {
            "route": route,
            "prompt_id": prompt["id"],
            "category": prompt["category"],
            "thinking": bool(thinking),
            "ok": False,
            "status": int(e.code),
            "latency_s": lat,
            "error": err_body,
        }
    except Exception as e:
        return {
            "route": route,
            "prompt_id": prompt["id"],
            "category": prompt["category"],
            "thinking": bool(thinking),
            "ok": False,
            "status": -1,
            "latency_s": round(time.time() - t0, 2),
            "error": str(e)[:300],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        kp = Path.home() / ".config/openrouter/api-key"
        if kp.exists():
            api_key = kp.read_text().strip()
    if not api_key:
        for p in (Path.home() / ".openrouter_key", Path.home() / "lv" / ".env", Path.home() / ".env"):
            if p.exists():
                for line in p.read_text().splitlines():
                    if "OPENROUTER_API_KEY=" in line:
                        api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    elif line.strip().startswith("sk-or-"):
                        api_key = line.strip()
                if api_key:
                    break
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not found")

    tasks = [(r, pr, th) for r in ROUTES for pr in PROMPTS for th in (False, True)]
    t0 = time.time()
    print(f"[Exp CW] Collecting {len(tasks)} live OpenRouter calls across {len(ROUTES)} endpoints...", flush=True)
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_call_one, api_key, r, pr, th) for r, pr, th in tasks]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            results.append(f.result())
            if idx % 64 == 0 or idx == len(tasks):
                ok_n = sum(1 for x in results if x.get("ok"))
                print(f"[Exp CW] Progress {idx}/{len(tasks)} | ok={ok_n} | elapsed={time.time()-t0:.1f}s", flush=True)

    # Sort deterministically
    r_order = {r: i for i, r in enumerate(ROUTES)}
    p_order = {p["id"]: i for i, p in enumerate(PROMPTS)}
    results.sort(key=lambda x: (r_order.get(x["route"], 999), p_order.get(x["prompt_id"], 999), int(x["thinking"])))

    by_route: Dict[str, Dict[str, Any]] = {}
    for r in ROUTES:
        sub = [x for x in results if x["route"] == r]
        ok = [x for x in sub if x["ok"]]
        nt_ok = [x for x in ok if not x["thinking"]]
        th_ok = [x for x in ok if x["thinking"]]
        by_route[r] = {
            "ok": len(ok),
            "total": len(sub),
            "nothink_ok": len(nt_ok),
            "think_ok": len(th_ok),
            "has_logprobs_nt": sum(1 for x in nt_ok if x.get("n_logprobs", 0) > 0),
            "has_logprobs_th": sum(1 for x in th_ok if x.get("n_logprobs", 0) > 0),
            "has_reasoning_th": sum(1 for x in th_ok if len(x.get("reasoning") or "") > 0),
            "has_reasoning_nt": sum(1 for x in nt_ok if len(x.get("reasoning") or "") > 0),
            "median_lat_s": round(sorted(x["latency_s"] for x in ok)[len(ok)//2], 2) if ok else None,
            "errors": list({x.get("status") for x in sub if not x["ok"]}),
        }

    out_obj = {
        "experiment": "suite114_exp_cw_wave4_live_collect",
        "collected_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": MODEL_ID,
        "n_routes": len(ROUTES),
        "n_prompts": len(PROMPTS),
        "elapsed_s": round(time.time() - t0, 1),
        "prompts": PROMPTS,
        "route_summary": by_route,
        "records": results,
    }
    Path(args.out).write_text(json.dumps(out_obj))
    ok_total = sum(1 for x in results if x["ok"])
    print(f"[Exp CW] DONE {ok_total}/{len(results)} OK in {out_obj['elapsed_s']}s -> {args.out}", flush=True)
    for r, s in by_route.items():
        print(f"  {r:24s} ok={s['ok']:2d}/16 lp(nt/th)={s['has_logprobs_nt']}/{s['has_logprobs_th']} rsn(nt/th)={s['has_reasoning_nt']}/{s['has_reasoning_th']} lat={s['median_lat_s']} errs={s['errors']}", flush=True)


if __name__ == "__main__":
    main()
