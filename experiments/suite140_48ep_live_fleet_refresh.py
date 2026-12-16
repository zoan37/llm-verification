#!/usr/bin/env python3
"""Suite 140: Zero-GPU Live 48-Endpoint DeepSeek-V4.1-Flash-1214 Fleet Refresh (Dec 16, 2026).

Upgrades Suite 129B (40 endpoints -> 48 endpoints, +10 newcomers: together, together/spot, reka,
streamlake/fp8, ionstream, inferact-vllm/openrouter, modelrun/fp4, baseten/fast, doubleword/fp4/us,
doubleword/us/fast) with:
  1. Byzantine-resistant Peer-Consensus Prefix Screening (Lean 4 Theorems 24-29).
  2. Multi-prompt Step-0 Top-5 Logprob L1 Tomography (both vs peer median AND vs official `deepseek`).
  3. Exact-text twin clustering & drift check against `deepseek` official API (including `featherless/fp8` re-check).

Runs with ZERO GPUs ($0/hr GPU, ~$0.06 OpenRouter tokens).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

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
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "llmverify-suite140/1.0"},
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
            "User-Agent": "llmverify-suite140/1.0",
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or ""
        lp_steps = ((ch.get("logprobs") or {}).get("content") or [])
        step0 = None
        if lp_steps:
            tops = lp_steps[0].get("top_logprobs") or []
            step0 = {str(x.get("token")): float(x.get("logprob")) for x in tops if x.get("token") is not None}
        return {
            "ok": True,
            "tag": tag,
            "pid": pid,
            "provider_reported": d.get("provider"),
            "content": content,
            "has_reasoning_leak": bool(reasoning),
            "step0": step0,
            "n_lp_steps": len(lp_steps),
            "lat_s": round(time.time() - t0, 2),
        }
    except Exception as e:
        return {"ok": False, "tag": tag, "pid": pid, "err": str(e)[:180], "lat_s": round(time.time() - t0, 2)}


def lcp_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main() -> None:
    api_key = load_api_key()
    t0 = time.time()
    eps = fetch_tags(api_key)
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

    jobs = [(tag, pid, txt, meta[tag]["lp_adv"]) for tag in tags for pid, txt in PROMPTS]
    by_tag: Dict[str, Dict[str, Dict[str, Any]]] = {t: {} for t in tags}
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        futs = [pool.submit(call_one, api_key, tag, pid, txt, want_lp) for tag, pid, txt, want_lp in jobs]
        for f in concurrent.futures.as_completed(futs):
            rec = f.result()
            by_tag[rec["tag"]][rec["pid"]] = rec

    # 1. Peer-consensus screening on p01..p09
    prose_pids = [p[0] for p in PROMPTS[:9]]
    seq_map: Dict[str, Dict[str, List[str]]] = {}
    ok_counts: Dict[str, int] = {}
    lp_returned: Dict[str, int] = {}
    reasoning_leaks: Dict[str, int] = {}
    errors: Dict[str, List[str]] = {}
    for tag in tags:
        m = {}
        ok_c, lp_c, rl_c = 0, 0, 0
        errs = []
        for pid, _ in PROMPTS:
            rec = by_tag[tag].get(pid)
            if rec and rec["ok"]:
                ok_c += 1
                if rec.get("step0"):
                    lp_c += 1
                if rec.get("has_reasoning_leak"):
                    rl_c += 1
                if pid in prose_pids and rec["content"]:
                    c = rec["content"]
                    m[pid] = [c[i : i + 4] for i in range(0, len(c), 4)]
            elif rec:
                errs.append(f"{pid}:{rec.get('err','')[:60]}")
        ok_counts[tag] = ok_c
        lp_returned[tag] = lp_c
        reasoning_leaks[tag] = rl_c
        if errs:
            errors[tag] = errs[:3]
        if m:
            seq_map[tag] = m

    peer_res = detect_peer_consensus_outliers(seq_map, min_shared_prompts=7)
    print(f"=== SUITE 140: {len(tags)}-ENDPOINT LIVE ZERO-GPU FLEET REFRESH ({time.time()-t0:.1f}s) ===")
    print(f"Status: {peer_res.status} | Scored: {peer_res.n_endpoints}/{len(tags)} | Isolated: {peer_res.isolated_endpoints}")
    print(f"Unscored: {peer_res.unscored_endpoints}")
    if errors:
        print(f"Endpoints with errors ({len(errors)}):", {k: v[0] for k, v in errors.items()})

    # 2. Compute step-0 logprob L1 distance vs peer median AND vs official `deepseek`
    lp_pids = [p[0] for p in PROMPTS]
    lp_tags = [t for t in tags if lp_returned.get(t, 0) >= 6]
    lp_peer_med: Dict[str, float] = {}
    lp_vs_ds: Dict[str, float] = {}
    for t in lp_tags:
        ds_peer = []
        ds_off = []
        for pid in lp_pids:
            s_t = by_tag[t].get(pid, {}).get("step0")
            if not s_t:
                continue
            # vs peers
            pd = []
            for o in lp_tags:
                if o == t:
                    continue
                s_o = by_tag[o].get(pid, {}).get("step0")
                if not s_o:
                    continue
                sh = set(s_t) & set(s_o)
                if len(sh) >= 2:
                    pd.append(sum(abs(s_t[k] - s_o[k]) for k in sh) / len(sh))
            if pd:
                pd.sort()
                ds_peer.append(pd[len(pd) // 2])
            # vs official deepseek
            s_ds = by_tag.get("deepseek", {}).get(pid, {}).get("step0")
            if s_ds and t != "deepseek":
                sh = set(s_t) & set(s_ds)
                if len(sh) >= 2:
                    ds_off.append(sum(abs(s_t[k] - s_ds[k]) for k in sh) / len(sh))
        if ds_peer:
            lp_peer_med[t] = round(sum(ds_peer) / len(ds_peer), 4)
        if ds_off:
            lp_vs_ds[t] = round(sum(ds_off) / len(ds_off), 4)

    # 3. Direct prefix-match & tie-breaker vs official `deepseek`
    ds_pref: Dict[str, float] = {}
    tie_ans: Dict[str, str] = {}
    for t in tags:
        tie_ans[t] = (by_tag[t].get("p10_tie", {}).get("content") or "").strip()[:12]
        if "deepseek" in by_tag:
            lcps = []
            for pid in prose_pids:
                a = by_tag[t].get(pid, {}).get("content") or ""
                b = by_tag["deepseek"].get(pid, {}).get("content") or ""
                if a and b:
                    lcps.append(lcp_chars(a, b) / 4.0)
            if lcps:
                ds_pref[t] = round(sum(lcps) / len(lcps), 1)

    print("\n--- ALL SCORED ENDPOINTS (sorted by Isolation Z desc) ---")
    ranked = sorted(peer_res.per_endpoint.items(), key=lambda kv: -kv[1]["robust_isolation_z"])
    for tag, st in ranked:
        q = str(meta[tag]["quant"])
        lp_s = f"{lp_peer_med[tag]:.4f}" if tag in lp_peer_med else "  n/a "
        ds_s = f"{lp_vs_ds[tag]:.4f}" if tag in lp_vs_ds else "  n/a "
        rl = "R!" if reasoning_leaks[tag] else "  "
        print(
            f"  {tag:26s} adv={q:7s} | z={st['robust_isolation_z']:+6.2f}σ | "
            f"pref={st['twin_excluded_mean_prefix']:5.1f} ds_p={ds_pref.get(tag, 0.0):5.1f} | "
            f"lpMed={lp_s} lpDS={ds_s} | iso={str(st['isolated']):5s} {rl} | tie={tie_ans[tag]:6s} | twins={st['twins']}"
        )

    out_path = Path(__file__).resolve().parent / "results" / "suite140_48ep_live_fleet_refresh.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite140_48ep_live_fleet_refresh",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": MODEL_ID,
        "elapsed_s": round(time.time() - t0, 1),
        "n_endpoints_listed": len(tags),
        "n_endpoints_scored": peer_res.n_endpoints,
        "isolated_endpoints": peer_res.isolated_endpoints,
        "unscored_endpoints": peer_res.unscored_endpoints,
        "meta": meta,
        "ok_counts": ok_counts,
        "lp_returned_counts": lp_returned,
        "reasoning_leak_counts": reasoning_leaks,
        "errors": errors,
        "peer_consensus": {
            "status": peer_res.status,
            "per_endpoint": peer_res.per_endpoint,
            "twin_pairs": peer_res.twin_pairs,
        },
        "step0_lp_l1_vs_peer_median": lp_peer_med,
        "step0_lp_l1_vs_deepseek": lp_vs_ds,
        "mean_lcp_vs_deepseek": ds_pref,
        "tie_answers": tie_ans,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
