#!/usr/bin/env python3
"""Suite 141 Phase 1: Collect Fresh Wave 6 Live OpenRouter Corpus Across ALL Live DeepSeek-V4.1-Flash-1214 Endpoints.

Collects BEFORE spinning up any B200 GPU ($0/hr GPU burn during collection):
  - Greedy T=0.0: 16 diverse cold prompts x 144 max_tokens across ALL live OpenRouter endpoints (48 routes!)
    with strict `provider: {"only": [tag], "allow_fallbacks": False}`, per-route concurrency=2 + 429 backoff,
    and automatic `top_logprobs=20 -> 5 -> none` fallback so Fireworks (cap=5) and cooperative top-20 endpoints
    all succeed cleanly!
  - Sampled T=1.0: 8 cold prompts x 144 max_tokens on 12 spotlight routes (including `ionstream`,
    `featherless/fp8`, `relace/fp4`, `together`, `together/spot`, `reka`, `streamlake/fp8`, `modelrun/fp4`,
    `doubleword/fp4/us`, `coreweave/fp8`, `wafer/mxfp4`, `deepseek`) for live 3-channel `TriFuse` scoring.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints"

PROMPTS_T0 = [
    ("p01_dijkstra", "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq on an adjacency list, and state its time and space complexity."),
    ("p02_tarjan", "Write a concise Python function tarjan_scc(graph) returning strongly connected components."),
    ("p03_raft", "Explain how Raft leader election works in 4 short numbered sentences."),
    ("p04_tcp", "Explain the TCP 3-way handshake and why SYN cookies prevent SYN floods in 4 concise sentences."),
    ("p05_sql", "Write a single SQL query finding the top 3 departments by average salary from employees(id, dept_id, salary) and departments(id, name)."),
    ("p06_primes", "Prove concisely why there are infinitely many prime numbers."),
    ("p07_rust", "Write a concise Rust function that reverses words in a &str without extra heap allocations beyond the output String."),
    ("p08_lru", "Implement a concise Python LRUCache class with get and put in O(1) using OrderedDict."),
    ("p09_mvcc", "Compare PostgreSQL MVCC vacuuming with MySQL InnoDB undo-log MVCC in 4 short bullet points."),
    ("p10_engram", "Give the exact chemical formula and IUPAC name of aspirin, caffeine, and ibuprofen, one per line."),
    ("p11_cjk_bloom", "用简明的中文解释什么是布隆过滤器（Bloom Filter），并说明为什么它可能产生假阳性但不会产生假阴性。"),
    ("p12_consistent_hash", "Explain consistent hashing with virtual nodes in 4 short sentences."),
    ("p13_tls", "Summarize the TLS 1.3 handshake in 4 concise numbered steps, highlighting what changed from TLS 1.2."),
    ("p14_lsm", "Explain how an LSM-tree handles writes, memtables, SSTables, and compaction in 4 short sentences."),
    ("p15_bayes", "A disease affects 1% of a population. A test has 95% sensitivity and 90% specificity. Compute the exact posterior probability of disease given a positive test."),
    ("p16_gc", "Compare tri-color mark-and-sweep garbage collection with generational copying collection in 4 concise sentences."),
]

SPOTLIGHT_T1 = [
    "deepseek",
    "streamlake/fp8",
    "together",
    "together/spot",
    "reka",
    "ionstream",
    "featherless/fp8",
    "relace/fp4",
    "modelrun/fp4",
    "doubleword/fp4/us",
    "coreweave/fp8",
    "wafer/mxfp4",
]

PROMPTS_T1 = [
    ("t1_01_story", "Write a vivid 120-word opening paragraph of a sci-fi story set aboard an orbital observatory."),
    ("t1_02_essay", "Explain in one engaging paragraph why coral reefs act as biodiversity engines for the ocean."),
    ("t1_03_code", "Explain three subtle pitfalls when implementing lock-free ring buffers in C++ or Rust."),
    ("t1_04_hist", "Summarize in one lively paragraph how marine chronometers solved the longitude problem at sea."),
    ("t1_05_cjk", "用自然流畅的中文写一段约100字的短文，描述秋雨过后的江南古镇。"),
    ("t1_06_econ", "Explain in one clear paragraph why liquidity freezes can spread rapidly across interbank markets."),
    ("t1_07_bio", "Describe how CRISPR-Cas9 ribonucleoprotein complexes locate a target sequence inside a genome."),
    ("t1_08_math", "Give an intuitive geometric explanation of why singular value decomposition exists for every matrix."),
]


def load_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key"):
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError("No OPENROUTER_API_KEY found")


def fetch_endpoints(api_key: str) -> List[Dict[str, Any]]:
    req = urllib.request.Request(
        ENDPOINTS_URL,
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "llmverify-wave6/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8")).get("data", {}).get("endpoints", [])


def compact_logprobs(lp_steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for st in lp_steps:
        tok = st.get("token")
        lp = st.get("logprob")
        tops = []
        for x in (st.get("top_logprobs") or [])[:20]:
            if x.get("token") is not None and x.get("logprob") is not None:
                tops.append([str(x["token"]), round(float(x["logprob"]), 5)])
        out.append({
            "t": str(tok) if tok is not None else "",
            "lp": round(float(lp), 5) if lp is not None else None,
            "top": tops,
        })
    return out


def call_one(
    api_key: str,
    route: str,
    pid: str,
    text: str,
    *,
    temp: float,
    want_lp: bool,
    sem: threading.Semaphore,
    route_tlp_cap: Dict[str, int],
    lock: threading.Lock,
) -> Dict[str, Any]:
    with sem:
        t0 = time.time()
        last_err = ""
        for attempt in range(4):
            with lock:
                tlp = route_tlp_cap.get(route, 20 if want_lp else 0)
            body: Dict[str, Any] = {
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": text}],
                "temperature": temp,
                "max_tokens": 144,
                "reasoning": {"enabled": False},
                "provider": {"only": [route], "allow_fallbacks": False},
            }
            if tlp > 0 and temp == 0.0:
                body["logprobs"] = True
                body["top_logprobs"] = tlp
            req = urllib.request.Request(
                OPENROUTER_URL,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "llmverify-wave6/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=50) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                ch = (raw.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning") or ""
                lp_steps = ((ch.get("logprobs") or {}).get("content") or [])
                # Greedy sampler self-consistency check (argmax misses!)
                n_lp = len(lp_steps)
                argmax_miss = 0
                max_self_regret = 0.0
                for st in lp_steps:
                    tops = st.get("top_logprobs") or []
                    if tops and st.get("logprob") is not None:
                        b0_tok = tops[0].get("token")
                        b0_lp = float(tops[0].get("logprob", 0.0))
                        c_lp = float(st.get("logprob", 0.0))
                        if st.get("token") != b0_tok and (b0_lp - c_lp) > 1e-4:
                            argmax_miss += 1
                            max_self_regret = max(max_self_regret, b0_lp - c_lp)
                return {
                    "route": route,
                    "pid": pid,
                    "prompt": text,
                    "temp": temp,
                    "ok": True,
                    "dt": round(time.time() - t0, 2),
                    "provider": raw.get("provider"),
                    "usage": raw.get("usage"),
                    "content": content,
                    "has_reasoning_leak": bool(reasoning),
                    "finish_reason": ch.get("finish_reason"),
                    "n_lp": n_lp,
                    "tlp_used": tlp if (tlp > 0 and temp == 0.0) else 0,
                    "argmax_miss": argmax_miss,
                    "max_self_regret": round(max_self_regret, 4),
                    "logprobs": compact_logprobs(lp_steps) if (lp_steps and temp == 0.0) else None,
                }
            except urllib.error.HTTPError as he:
                last_err = f"HTTP {he.code}: {he.reason}"
                if he.code == 400 and tlp > 0:
                    with lock:
                        route_tlp_cap[route] = 5 if tlp == 20 else 0
                    continue
                if he.code in (429, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_err = str(e)[:180]
                time.sleep(1.2 * (attempt + 1))
        return {
            "route": route,
            "pid": pid,
            "prompt": text,
            "temp": temp,
            "ok": False,
            "dt": round(time.time() - t0, 2),
            "err": last_err,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    api_key = load_api_key()
    t0 = time.time()
    eps = fetch_endpoints(api_key)
    tags = sorted(str(e["tag"]) for e in eps)
    meta = {
        str(e["tag"]): {
            "quant": e.get("quantization"),
            "ctx": e.get("context_length"),
            "lp_adv": "logprobs" in (e.get("supported_parameters") or []),
            "price_in": (e.get("pricing") or {}).get("prompt"),
            "price_out": (e.get("pricing") or {}).get("completion"),
        }
        for e in eps
    }
    print(f"Discovered {len(tags)} live OpenRouter endpoints for {MODEL_ID}")

    sems = {t: threading.Semaphore(2) for t in tags}
    route_tlp_cap: Dict[str, int] = {t: (20 if meta[t]["lp_adv"] else 0) for t in tags}
    # Known Fireworks cap=5 saves an immediate 400 roundtrip
    for t in tags:
        if t.startswith("fireworks"):
            route_tlp_cap[t] = 5
    lock = threading.Lock()

    t0_jobs = [(tag, pid, txt, meta[tag]["lp_adv"]) for tag in tags for pid, txt in PROMPTS_T0]
    t1_routes = [r for r in SPOTLIGHT_T1 if r in meta]
    t1_jobs = [(tag, pid, txt, False) for tag in t1_routes for pid, txt in PROMPTS_T1]

    by_route_t0: Dict[str, List[Dict[str, Any]]] = {t: [] for t in tags}
    by_route_t1: Dict[str, List[Dict[str, Any]]] = {t: [] for t in t1_routes}

    with concurrent.futures.ThreadPoolExecutor(max_workers=36) as pool:
        futs_t0 = [
            pool.submit(call_one, api_key, tag, pid, txt, temp=0.0, want_lp=wlp, sem=sems[tag], route_tlp_cap=route_tlp_cap, lock=lock)
            for tag, pid, txt, wlp in t0_jobs
        ]
        futs_t1 = [
            pool.submit(call_one, api_key, tag, pid, txt, temp=1.0, want_lp=False, sem=sems[tag], route_tlp_cap=route_tlp_cap, lock=lock)
            for tag, pid, txt, _ in t1_jobs
        ]
        for f in concurrent.futures.as_completed(futs_t0):
            rec = f.result()
            by_route_t0[rec["route"]].append(rec)
        for f in concurrent.futures.as_completed(futs_t1):
            rec = f.result()
            by_route_t1[rec["route"]].append(rec)

    pid_order_t0 = {p[0]: i for i, p in enumerate(PROMPTS_T0)}
    pid_order_t1 = {p[0]: i for i, p in enumerate(PROMPTS_T1)}
    ok_routes = 0
    for tag in tags:
        by_route_t0[tag].sort(key=lambda r: pid_order_t0[r["pid"]])
        n_ok = sum(1 for r in by_route_t0[tag] if r["ok"] and r.get("content"))
        n_lp = sum(1 for r in by_route_t0[tag] if r["ok"] and r.get("n_lp", 0) > 0)
        n_miss = sum(int(r.get("argmax_miss", 0)) for r in by_route_t0[tag] if r["ok"])
        tot_lp_toks = sum(int(r.get("n_lp", 0)) for r in by_route_t0[tag] if r["ok"])
        if n_ok >= 12:
            ok_routes += 1
        miss_s = f" MISS={n_miss}/{tot_lp_toks}!" if n_miss > 0 else ""
        if n_ok < 16 or n_miss > 0:
            print(f"  {tag:26s}: ok={n_ok:2d}/16 lp={n_lp:2d}/16{miss_s}")
    for tag in t1_routes:
        by_route_t1[tag].sort(key=lambda r: pid_order_t1[r["pid"]])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite141_wave6_48ep_live_corpus",
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": MODEL_ID,
        "elapsed_s": round(time.time() - t0, 1),
        "n_listed": len(tags),
        "n_ok_ge12": ok_routes,
        "meta": meta,
        "prompts_t0": PROMPTS_T0,
        "prompts_t1": PROMPTS_T1,
        "routes_t0": by_route_t0,
        "routes_t1": by_route_t1,
    }
    args.out.write_text(json.dumps(out_obj))
    print(f"\nCollected {ok_routes}/{len(tags)} T=0 routes (>=12/16 ok) + {len(t1_routes)} T=1.0 routes in {out_obj['elapsed_s']}s -> {args.out}")


if __name__ == "__main__":
    main()
