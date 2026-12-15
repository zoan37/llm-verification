#!/usr/bin/env python3
"""Suite 125 Phase 1: Collect fresh 20-prompt live OpenRouter corpus across 8 routes
(featherless/fp8, relace/fp4, relace/prime, river, wafer/mxfp4, primalabs/mxfp4, deepseek, deepinfra/fp8)
to run exact competing-referee LLR attribution (Official FP8/MXFP4 vs FP4-KV vs MI325X MXFP4->INT4 vs Real NVFP4)."""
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
    "featherless/fp8",
    "relace/fp4",
    "relace/prime",
    "river",
    "wafer/mxfp4",
    "primalabs/mxfp4",
    "deepseek",
    "deepinfra/fp8",
]

PROMPTS = [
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
    ("p12_bsearch", "Write a concise Python binary search function returning the index or -1, plus time complexity."),
    ("p13_consistent_hash", "Explain consistent hashing with virtual nodes in 4 short sentences."),
    ("p14_quicksort", "Write a concise in-place Lomuto quicksort in Python and state its worst-case input and complexity."),
    ("p15_tls", "Summarize the TLS 1.3 handshake in 4 concise numbered steps, highlighting what changed from TLS 1.2."),
    ("p16_lsm", "Explain how an LSM-tree handles writes, memtables, SSTables, and compaction in 4 short sentences."),
    ("p17_bayes", "A disease affects 1% of a population. A test has 95% sensitivity and 90% specificity. Compute the exact posterior probability of disease given a positive test."),
    ("p18_avl", "Explain the four rotation cases (LL, RR, LR, RL) used to rebalance an AVL tree in 4 concise bullet points."),
    ("p19_gc", "Compare tri-color mark-and-sweep garbage collection with generational copying collection in 4 concise sentences."),
    ("p20_regex", "Write a concise Python function to validate an IPv4 address without using the ipaddress module, handling leading zeros properly."),
]


def load_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key"):
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError("No OPENROUTER_API_KEY found")


def call_one(api_key: str, route: str, pid: str, text: str) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.0,
        "max_tokens": 160,
        "reasoning": {"effort": "none"},
        "provider": {"only": [route], "allow_fallbacks": False},
    }
    if route in ("deepseek", "relace/fp4", "relace/prime", "wafer/mxfp4", "primalabs/mxfp4"):
        body["logprobs"] = True
        body["top_logprobs"] = 5
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    t0 = time.time()
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            ch = raw["choices"][0]
            msg = ch["message"]
            return {
                "route": route,
                "pid": pid,
                "prompt": text,
                "ok": True,
                "dt": round(time.time() - t0, 2),
                "provider": raw.get("provider"),
                "usage": raw.get("usage"),
                "content": msg.get("content") or "",
                "finish_reason": ch.get("finish_reason"),
            }
        except Exception as e:
            if attempt == 1:
                return {"route": route, "pid": pid, "prompt": text, "ok": False, "err": str(e)[:240]}
            time.sleep(1.5)
    raise AssertionError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results/suite125_live_corpus.json")
    args = ap.parse_args()
    api_key = load_api_key()
    t0 = time.time()
    jobs = [(r, pid, txt) for r in ROUTES for pid, txt in PROMPTS]
    by_route: Dict[str, List[Dict[str, Any]]] = {r: [] for r in ROUTES}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(call_one, api_key, r, pid, txt) for r, pid, txt in jobs]
        for f in concurrent.futures.as_completed(futs):
            rec = f.result()
            by_route[rec["route"]].append(rec)
    for r in ROUTES:
        by_route[r].sort(key=lambda x: x["pid"])
        n_ok = sum(1 for x in by_route[r] if x["ok"])
        print(f"  {r:20s}: {n_ok}/{len(PROMPTS)} ok")
    out = {
        "model": MODEL_ID,
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "routes": ROUTES,
        "prompts": [{"pid": pid, "text": txt} for pid, txt in PROMPTS],
        "by_route": by_route,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out))
    print(f"Saved {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
