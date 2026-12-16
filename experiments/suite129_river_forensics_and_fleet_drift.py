#!/usr/bin/env python3
"""Suite 129: Solving the `river` Mystery (Repeat-Determinism, top_k=1 Override, Logprob Self-Check &
Streaming Telemetry) + Live DeepSeek-V4.1-Flash-1214 Fleet Catalog Drift Scan ($0 GPU).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints"

PROMPTS = {
    "p03_raft": "Explain how Raft leader election works in 4 short numbered sentences.",
    "p19_gc": "Compare tri-color mark-and-sweep garbage collection with generational copying collection in 4 concise sentences.",
    "p09_mvcc": "Compare PostgreSQL MVCC vacuuming with MySQL InnoDB undo-log MVCC in 4 short bullet points.",
    "p10_engram": "Give the exact chemical formula and IUPAC name of aspirin, caffeine, and ibuprofen, one per line.",
}

ROUTES = ["river", "featherless/fp8", "wafer/mxfp4", "deepinfra/fp8", "deepseek", "relace/fp4"]


def load_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key"):
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError("No OPENROUTER_API_KEY found")


def fetch_catalog(api_key: str) -> List[Dict[str, Any]]:
    req = urllib.request.Request(
        ENDPOINTS_URL,
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "llmverify-suite129/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("data", {}).get("endpoints", [])


def call_once(
    api_key: str,
    route: str,
    prompt_text: str,
    *,
    extra: Dict[str, Any] | None = None,
    logprobs: bool = True,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0.0,
        "max_tokens": 160,
        "reasoning": {"enabled": False},
        "provider": {"order": [route], "allow_fallbacks": False},
    }
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 20
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "llmverify-suite129/1.0",
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        lp_obj = ch.get("logprobs") or {}
        lp_content = lp_obj.get("content") or []
        argmax_mismatches = 0
        lp_steps = 0
        for step in lp_content:
            tok = step.get("token")
            tops = step.get("top_logprobs") or []
            if tops and tok is not None:
                lp_steps += 1
                best = max(tops, key=lambda x: x.get("logprob", -1e9))
                if best.get("token") != tok and (best.get("logprob", 0.0) - float(step.get("logprob", -1e9))) > 1e-4:
                    argmax_mismatches += 1
        return {
            "ok": True,
            "latency_s": round(time.time() - t0, 2),
            "content": msg.get("content") or "",
            "usage": d.get("usage") or {},
            "n_lp_steps": lp_steps,
            "n_argmax_mismatches": argmax_mismatches,
            "mismatch_rate": round(argmax_mismatches / max(1, lp_steps), 4) if lp_steps else None,
        }
    except Exception as e:
        return {"ok": False, "err": str(e)[:200], "latency_s": round(time.time() - t0, 2)}


def lcp_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def main() -> None:
    api_key = load_api_key()
    t0 = time.time()

    # 1. Live OpenRouter catalog snapshot
    endpoints = fetch_catalog(api_key)
    cat_summary = [
        {
            "tag": e.get("tag"),
            "quant": e.get("quantization"),
            "ctx": e.get("context_length"),
            "pricing": e.get("pricing"),
            "supported_params": [p for p in (e.get("supported_parameters") or []) if p in ("logprobs", "top_logprobs", "seed", "top_k")],
        }
        for e in endpoints
    ]
    print(f"=== LIVE CATALOG ({len(cat_summary)} endpoints) ===")
    for e in sorted(cat_summary, key=lambda x: str(x["tag"])):
        print(f"  {str(e['tag']):24s} quant={str(e['quant']):8s} ctx={str(e['ctx']):8s} params={e['supported_params']}")

    # 2. Repeat-determinism probe: 8x identical T=0 calls on p03_raft & p19_gc across 6 routes
    print("\n=== REPEAT-DETERMINISM PROBE (8x T=0 calls per route x 2 prose prompts) ===")
    rep_jobs: List[Tuple[str, str, int]] = []
    for route in ROUTES:
        for pid in ("p03_raft", "p19_gc"):
            for i in range(8):
                rep_jobs.append((route, pid, i))

    rep_res: Dict[str, Dict[str, List[Dict[str, Any]]]] = {r: {"p03_raft": [], "p19_gc": []} for r in ROUTES}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(call_once, api_key, r, PROMPTS[pid]): (r, pid, i) for r, pid, i in rep_jobs}
        for fut in concurrent.futures.as_completed(futs):
            r, pid, _ = futs[fut]
            rep_res[r][pid].append(fut.result())

    det_summary: Dict[str, Any] = {}
    for r in ROUTES:
        det_summary[r] = {}
        for pid in ("p03_raft", "p19_gc"):
            ok_items = [x for x in rep_res[r][pid] if x["ok"]]
            texts = [x["content"] for x in ok_items]
            uniq = len(set(texts))
            pair_lcps = [lcp_chars(texts[i], texts[j]) for i in range(len(texts)) for j in range(i + 1, len(texts))]
            lp_steps = [x["n_lp_steps"] for x in ok_items]
            mism = [x["n_argmax_mismatches"] for x in ok_items]
            det_summary[r][pid] = {
                "n_ok": len(ok_items),
                "n_unique_replies": uniq,
                "mean_pairwise_lcp": round(sum(pair_lcps) / max(1, len(pair_lcps)), 1) if pair_lcps else 0.0,
                "min_pairwise_lcp": min(pair_lcps) if pair_lcps else 0,
                "total_lp_steps": sum(lp_steps),
                "total_argmax_mismatches": sum(mism),
                "argmax_mismatch_rate": round(sum(mism) / max(1, sum(lp_steps)), 4) if sum(lp_steps) else None,
            }
        s1 = det_summary[r]["p03_raft"]
        s2 = det_summary[r]["p19_gc"]
        print(
            f"  {r:18s} | raft: {s1['n_unique_replies']}/{s1['n_ok']} uniq (lcp={s1['mean_pairwise_lcp']:5.1f}, mism={s1['argmax_mismatch_rate']}) | "
            f"gc: {s2['n_unique_replies']}/{s2['n_ok']} uniq (lcp={s2['mean_pairwise_lcp']:5.1f}, mism={s2['argmax_mismatch_rate']})"
        )

    # 3. Targeted `river` probes: does top_k=1 or seed=42 make river deterministic?
    print("\n=== TARGETED `river` SAMPLER OVERRIDE PROBES ===")
    river_overrides: Dict[str, Any] = {}
    for label, extra in [
        ("top_k_1", {"top_k": 1}),
        ("seed_42", {"seed": 42}),
        ("temp_0_top_p_0001", {"top_p": 0.0001}),
    ]:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            items = list(pool.map(lambda _: call_once(api_key, "river", PROMPTS["p19_gc"], extra=extra), range(6)))
        oks = [x for x in items if x["ok"]]
        texts = [x["content"] for x in oks]
        river_overrides[label] = {
            "n_ok": len(oks),
            "n_unique": len(set(texts)),
            "sample_err": next((x.get("err") for x in items if not x["ok"]), None),
            "sample_prefix_100": [t[:100] for t in list(dict.fromkeys(texts))[:3]],
        }
        print(f"  river[{label:18s}]: {river_overrides[label]['n_unique']}/{river_overrides[label]['n_ok']} unique | err={river_overrides[label]['sample_err']}")

    out = {
        "suite": "suite129_river_forensics_and_fleet_drift",
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "n_live_endpoints": len(cat_summary),
        "live_catalog": cat_summary,
        "repeat_determinism": det_summary,
        "river_overrides": river_overrides,
    }
    dst = Path(__file__).resolve().parent / "results" / "suite129_river_forensics_and_fleet_drift.json"
    dst.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {dst} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
