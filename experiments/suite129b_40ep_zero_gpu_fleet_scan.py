#!/usr/bin/env python3
"""Suite 129B: Zero-GPU Live 40-Endpoint DeepSeek-V4.1-Flash-1214 Fleet Drift & Newcomer Scan.

Runs zero-GPU peer-consensus prefix screening + pairwise top-5 logprob L1 tomography across
all live OpenRouter endpoints (including the 7 newest launches: coreweave/fp8, doubleword/fp4,
doubleword/fast, io-net/fp8, morph/fast, fireworks/spot, fireworks/us/spot) for ~$0.05 total.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

from llmverify.forensics import detect_peer_consensus_outliers

MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints"

PROMPTS = [
    ("p01_dijkstra", "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq on an adjacency list, and state its time and space complexity."),
    ("p02_raft", "Explain how Raft leader election works in 4 short numbered sentences."),
    ("p03_mvcc", "Compare PostgreSQL MVCC vacuuming with MySQL InnoDB undo-log MVCC in 4 short bullet points."),
    ("p04_consistent", "Explain consistent hashing with virtual nodes in 4 short sentences."),
    ("p05_gc", "Compare tri-color mark-and-sweep garbage collection with generational copying collection in 4 concise sentences."),
    ("p06_tls", "Summarize the TLS 1.3 handshake in 4 concise numbered steps, highlighting what changed from TLS 1.2."),
    ("p07_lsm", "Explain how an LSM-tree handles writes, memtables, SSTables, and compaction in 4 short sentences."),
    ("p08_engram", "Give the exact chemical formula and IUPAC name of aspirin, caffeine, and ibuprofen, one per line."),
    ("p09_cjk", "用简明的中文解释什么是布隆过滤器（Bloom Filter），并说明为什么它可能产生假阳性但不会产生假阴性。"),
    ("p10_tie", "Output a single word, either Heads or Tails, with no punctuation or explanation."),
]


def load_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key"):
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError("No OPENROUTER_API_KEY found")


def fetch_tags(api_key: str) -> List[Dict[str, Any]]:
    req = urllib.request.Request(
        ENDPOINTS_URL,
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "llmverify-suite129b/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8")).get("data", {}).get("endpoints", [])


def call_one(api_key: str, tag: str, pid: str, text: str, want_lp: bool) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.0,
        "max_tokens": 120 if pid != "p10_tie" else 8,
        "reasoning": {"enabled": False},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if want_lp:
        body["logprobs"] = True
        body["top_logprobs"] = 5
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "llmverify-suite129b/1.0",
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        ch = (d.get("choices") or [{}])[0]
        content = (ch.get("message") or {}).get("content") or ""
        lp_steps = ((ch.get("logprobs") or {}).get("content") or [])
        step0 = None
        if lp_steps:
            tops = lp_steps[0].get("top_logprobs") or []
            step0 = {str(x.get("token")): float(x.get("logprob")) for x in tops if x.get("token") is not None}
        return {"ok": True, "tag": tag, "pid": pid, "content": content, "step0": step0, "lat_s": round(time.time() - t0, 2)}
    except Exception as e:
        return {"ok": False, "tag": tag, "pid": pid, "err": str(e)[:160], "lat_s": round(time.time() - t0, 2)}


def main() -> None:
    api_key = load_api_key()
    t0 = time.time()
    eps = fetch_tags(api_key)
    tags = sorted(str(e["tag"]) for e in eps)
    meta = {str(e["tag"]): {"quant": e.get("quantization"), "ctx": e.get("context_length"), "lp_adv": "logprobs" in (e.get("supported_parameters") or [])} for e in eps}

    jobs = [(tag, pid, txt, meta[tag]["lp_adv"]) for tag in tags for pid, txt in PROMPTS]
    by_tag: Dict[str, Dict[str, Dict[str, Any]]] = {t: {} for t in tags}
    with concurrent.futures.ThreadPoolExecutor(max_workers=28) as pool:
        futs = [pool.submit(call_one, api_key, tag, pid, txt, want_lp) for tag, pid, txt, want_lp in jobs]
        for f in concurrent.futures.as_completed(futs):
            rec = f.result()
            by_tag[rec["tag"]][rec["pid"]] = rec

    # 1. Peer-consensus screening on the 9 prose/code prompts (p01..p09) using character-level tokenized words
    prose_pids = [p[0] for p in PROMPTS[:9]]
    seq_map: Dict[str, Dict[str, List[str]]] = {}
    for tag in tags:
        m = {}
        for pid in prose_pids:
            rec = by_tag[tag].get(pid)
            if rec and rec["ok"] and rec["content"]:
                # Use 4-char chunks as tokenizer-free proxy tokens
                c = rec["content"]
                m[pid] = [c[i : i + 4] for i in range(0, len(c), 4)]
        if m:
            seq_map[tag] = m

    peer_res = detect_peer_consensus_outliers(seq_map, min_shared_prompts=7)
    print(f"=== SUITE 129B: 40-ENDPOINT ZERO-GPU PEER-CONSENSUS SCREEN (elapsed {time.time()-t0:.1f}s) ===")
    print(f"Status: {peer_res.status} | Scored: {peer_res.n_endpoints} | Isolated: {peer_res.isolated_endpoints} | Unscored: {peer_res.unscored_endpoints}")
    ranked = sorted(peer_res.per_endpoint.items(), key=lambda kv: -kv[1]["robust_isolation_z"])
    for tag, st in ranked[:15]:
        q = meta[tag]["quant"]
        print(f"  {tag:24s} (adv={str(q):7s}) | z={st['robust_isolation_z']:+6.2f}σ | twin_excl_pref={st['twin_excluded_mean_prefix']:5.1f} | isolated={str(st['isolated']):5s} | twins={st['twins']}")
    print("  ...")
    for tag, st in ranked[-5:]:
        q = meta[tag]["quant"]
        print(f"  {tag:24s} (adv={str(q):7s}) | z={st['robust_isolation_z']:+6.2f}σ | twin_excl_pref={st['twin_excluded_mean_prefix']:5.1f} | isolated={str(st['isolated']):5s} | twins={st['twins']}")

    # 2. Step-0 top-5 logprob L1 tomography on p10_tie (Heads/Tails razor's-edge prompt) + p02_raft
    lp_tags = [t for t in tags if by_tag[t].get("p10_tie", {}).get("step0") and by_tag[t].get("p02_raft", {}).get("step0")]
    lp_dist: Dict[str, float] = {}
    if len(lp_tags) >= 5:
        for t in lp_tags:
            ds = []
            for pid in ("p10_tie", "p02_raft", "p04_consistent", "p05_gc"):
                s_t = by_tag[t].get(pid, {}).get("step0")
                if not s_t:
                    continue
                peer_d = []
                for o in lp_tags:
                    if o == t:
                        continue
                    s_o = by_tag[o].get(pid, {}).get("step0")
                    if not s_o:
                        continue
                    shared = set(s_t) & set(s_o)
                    if len(shared) >= 2:
                        peer_d.append(sum(abs(s_t[k] - s_o[k]) for k in shared) / len(shared))
                if peer_d:
                    peer_d.sort()
                    ds.append(peer_d[len(peer_d) // 2])
            if ds:
                lp_dist[t] = round(sum(ds) / len(ds), 4)
        print(f"\n=== STEP-0 TOP-5 LOGPROB MEDIAN-PEER L1 TOMOGRAPHY ({len(lp_dist)} logprob routes) ===")
        for t, dval in sorted(lp_dist.items(), key=lambda kv: -kv[1]):
            print(f"  {t:24s} (adv={str(meta[t]['quant']):7s}) | median_peer_top5_L1 = {dval:.4f} nats")

    out = {
        "suite": "suite129b_40ep_zero_gpu_fleet_scan",
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "n_live_endpoints": len(tags),
        "meta": meta,
        "peer_consensus": {
            "status": peer_res.status,
            "n_endpoints": peer_res.n_endpoints,
            "median_peer_prefix": peer_res.median_peer_prefix,
            "mad_peer_prefix": peer_res.mad_peer_prefix,
            "isolated_endpoints": peer_res.isolated_endpoints,
            "twin_pairs": peer_res.twin_pairs,
            "unscored_endpoints": peer_res.unscored_endpoints,
            "per_endpoint": peer_res.per_endpoint,
        },
        "step0_top5_l1_tomography": lp_dist,
    }
    dst = Path(__file__).resolve().parent / "results" / "suite129b_40ep_zero_gpu_fleet_scan.json"
    dst.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {dst}")


if __name__ == "__main__":
    main()
