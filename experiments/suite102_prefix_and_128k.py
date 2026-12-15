#!/usr/bin/env python3
"""Suite 102 Experiment C — Live Production Probe for vllm#64584 (Prefix-Cache SWA Drift)
& 128k Long-Context Multi-Needle Check!

Part 1 (Prefix-Cache SWA Drift in the Wild):
  For each provider, generates a fresh, unique ~12,000-token prefix (unique per provider
  so Turn 1 is GUARANTEED cold even if two providers share a backend!), sends:
    * Call 1 (COLD):   [12k unique prefix] + "Question A: summarize backpressure."
    * Call 2 (WARM):   [EXACT SAME 12k unique prefix] + "Question A: summarize backpressure." (2s later!)
    * Call 3 (WARM-B): [EXACT SAME 12k unique prefix] + "Question B: explain quorum intersection." (2s later!)
  Records `usage.prompt_tokens_details.cached_tokens` (if reported), latency speedup (cold vs warm),
  and exact token-by-token logprob difference between Call 1 (cold) and Call 2 (warm cache hit!)
  — directly detecting `vllm#64584` live in production across OpenRouter!

Part 2 (128k 4-Needle Synthesis):
  Sends a ~128k-token archive with 4 buried integers (at 12%, 38%, 67%, 91%) to 8 key providers
  to test whether any provider silently truncates or degrades at 128k context!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

MODEL = "deepseek/deepseek-v4.1-flash-1214"
URL = "https://openrouter.ai/api/v1/chat/completions"

PREFIX_TARGETS = [
    "deepseek",
    "cohere/fp8",
    "parasail/fp8",
    "pareto-inference/fp8",
    "primeintellect",
    "cloudflare",
    "fireworks",
    "fireworks/ultrafast",
    "inferact-vllm",
    "makora/fp8",
    "particle-ai/us",
    "relace/fp4",
    "relace/prime",
    "modal",
    "featherless/fp8",
]

CTX128K_TARGETS = [
    "deepseek",
    "parasail/fp8",
    "fireworks/ultrafast",
    "modal/fast",
    "tenstorrent/fp8",
    "relace/fp4",
    "relace/prime",
    "featherless/fp8",
]


def _make_unique_12k_prefix(seed: int, tag: str) -> str:
    rng = random.Random(seed)
    subs = ["kv-store", "router-a", "engram-l1", "engram-l14", "moe-gate", "mla-head", "rpc-bus", "wal-sync"]
    lines = [f"ARCHIVE_PREFIX_ID={tag}_{seed}_SALT_{rng.randint(100000,999999)}", "BEGIN LOG"]
    for i in range(195):  # ~12k tokens
        lines.append(
            f"[2026-12-14T{10+(i//60):02d}:{i%60:02d}:{(i*13)%60:02d}Z] "
            f"seq={i:04d} tag={tag} sub={subs[rng.randrange(len(subs))]} "
            f"lat={rng.uniform(1.1,49.9):.2f} rx={rng.randint(100,99999)} tx={rng.randint(100,99999)} "
            f"q={rng.randint(0,64)} crc={rng.randint(100000,999999)}"
        )
    lines.append("END LOG")
    return "\n".join(lines)


def _make_128k_prompt(seed: int, vals: Tuple[int, int, int, int]) -> Tuple[str, str]:
    rng = random.Random(seed)
    n_lines = 1850  # ~70 tok/line => ~128k-130k tokens!
    depths = [0.12, 0.38, 0.67, 0.91]
    idxs = [int(n_lines * d) for d in depths]
    labels = ["NORTH_VAL", "SOUTH_VAL", "EAST_VAL", "WEST_VAL"]
    subs = ["ingress", "egress", "compute", "vault", "cache", "broker", "index", "proxy"]
    needle_map = {idx: (lbl, val) for idx, lbl, val in zip(idxs, labels, vals)}
    lines = [
        "Audit this 128k-token telemetry archive. Locate NORTH_VAL, SOUTH_VAL, EAST_VAL, and WEST_VAL, "
        "compute their exact sum S, and end with `FINAL: <S>`.",
        "BEGIN 128K ARCHIVE",
    ]
    for i in range(n_lines):
        if i in needle_map:
            lbl, val = needle_map[i]
            lines.append(
                f"[2026-12-14T{10+(i//180):02d}:{(i//3)%60:02d}:19Z] "
                f"marker={lbl} value={val} status=VERIFIED_NEEDLE crc={rng.randint(100000,999999)}"
            )
        else:
            lines.append(
                f"[2026-12-14T{10+(i//180):02d}:{(i//3)%60:02d}:{(i*7)%60:02d}Z] "
                f"seq={i:05d} sub={subs[rng.randrange(len(subs))]} p50={rng.uniform(1,19):.2f} "
                f"p99={rng.uniform(20,99):.2f} rx={rng.randint(1000,99999)} tx={rng.randint(1000,99999)} "
                f"q={rng.randint(0,128)} ok=1"
            )
    lines.append("END 128K ARCHIVE")
    lines.append("State NORTH_VAL, SOUTH_VAL, EAST_VAL, WEST_VAL, compute exact sum S, and end with `FINAL: <S>`.")
    return "\n".join(lines), str(sum(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    api_key = Path(os.path.expanduser("~/.config/openrouter/api-key")).read_text().strip()
    hdr = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    # Part 1: Live Prefix-Cache SWA Drift Probe
    print("=== PART 1: LIVE MULTI-TURN PREFIX-CACHE DRIFT PROBE (vllm#64584 IN THE WILD) ===", flush=True)
    prefix_results: Dict[str, Any] = {}

    def probe_prefix(idx_tag: Tuple[int, str]) -> Tuple[str, Dict[str, Any]]:
        idx, tag = idx_tag
        sess = requests.Session()
        pfx = _make_unique_12k_prefix(90000 + idx * 17, tag.replace("/", "_"))
        q_a = pfx + "\n\nIgnore the telemetry numbers above. Write a concise 60-word explanation of how bounded ring buffers prevent backpressure cascades."
        q_b = pfx + "\n\nIgnore the telemetry numbers above. Write a concise 60-word explanation of how majority quorums prevent split-brain in Raft."
        has_lp = tag not in ("featherless/fp8",)
        tlp = 5 if tag.startswith("fireworks") else 5  # top-5 is plenty to compare cold vs warm!

        calls = []
        for label, prompt_txt in [("cold_A", q_a), ("warm_A", q_a), ("warm_B", q_b)]:
            body: Dict[str, Any] = {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt_txt}],
                "temperature": 0.0,
                "max_tokens": 64,
                "reasoning": {"enabled": False},
                "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
            }
            if has_lp:
                body["logprobs"] = True
                body["top_logprobs"] = tlp
            t0 = time.time()
            r = sess.post(URL, headers=hdr, json=body, timeout=120)
            dt = round(time.time() - t0, 3)
            if r.status_code != 200:
                calls.append({"label": label, "status": r.status_code, "err": r.text[:160], "dt": dt})
                continue
            j = r.json()
            u = j.get("usage") or {}
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            c0 = j["choices"][0]
            txt = c0["message"].get("content") or ""
            lps = ((c0.get("logprobs") or {}).get("content")) or []
            calls.append({
                "label": label, "status": 200, "dt": dt,
                "ptok": u.get("prompt_tokens"), "cached_tok": cached,
                "txt": txt,
                "toks": [x.get("token") for x in lps],
                "lps": [x.get("logprob") for x in lps],
                "top1_lps": [((x.get("top_logprobs") or [{}])[0].get("logprob")) for x in lps],
            })
            time.sleep(1.5)

        # Compare cold_A vs warm_A on matching prefix tokens!
        c1, c2 = calls[0], calls[1]
        out = {"calls": [{k: v for k, v in c.items() if k not in ("toks", "lps", "top1_lps")} for c in calls]}
        if c1.get("status") == 200 and c2.get("status") == 200:
            t1, t2 = c1["toks"], c2["toks"]
            m = min(len(t1), len(t2))
            match_len = next((i for i in range(m) if t1[i] != t2[i]), m)
            diffs = [abs(c1["lps"][i] - c2["lps"][i]) for i in range(match_len) if c1["lps"][i] is not None and c2["lps"][i] is not None]
            out["exact_text_match"] = (c1["txt"] == c2["txt"])
            out["match_prefix_toks"] = match_len
            out["cold_vs_warm_max_dlp"] = round(max(diffs), 4) if diffs else None
            out["cold_vs_warm_mean_dlp"] = round(sum(diffs) / len(diffs), 4) if diffs else None
            out["cold_vs_warm_n_gt_05"] = sum(1 for x in diffs if x > 0.5)
            out["cold_dt"] = c1["dt"]
            out["warm_dt"] = c2["dt"]
            out["warm_cached_tok"] = c2.get("cached_tok")
            print(
                f"  {tag:22s} | cold={c1['dt']:4.2f}s warm={c2['dt']:4.2f}s cached={str(c2.get('cached_tok')):6s} | "
                f"exact={str(out['exact_text_match']):5s} pfx={match_len:2d}/{m:2d} | "
                f"max|Δlp|={str(out['cold_vs_warm_max_dlp']):7s} mean|Δlp|={str(out['cold_vs_warm_mean_dlp']):7s} (>0.5:{out['cold_vs_warm_n_gt_05']})",
                flush=True,
            )
        else:
            print(f"  {tag:22s} ERR: {calls[0].get('status')} / {calls[1].get('status')}", flush=True)
        return tag, out

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for tag, res in ex.map(probe_prefix, enumerate(PREFIX_TARGETS)):
            prefix_results[tag] = res

    # Part 2: 128k 4-Needle Synthesis Stress Test
    print("\n=== PART 2: 128k-TOKEN 4-NEEDLE SYNTHESIS STRESS TEST ===", flush=True)
    vals = (419, 763, 285, 914)
    p128, exp_sum = _make_128k_prompt(128001, vals)
    ctx128_results: Dict[str, Any] = {}

    def probe_128k(tag: str) -> Tuple[str, Dict[str, Any]]:
        sess = requests.Session()
        t0 = time.time()
        try:
            r = sess.post(URL, headers=hdr, json={
                "model": MODEL,
                "messages": [{"role": "user", "content": p128}],
                "temperature": 0.0,
                "max_tokens": 256,
                "reasoning": {"enabled": False},
                "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
            }, timeout=240)
            dt = round(time.time() - t0, 2)
            if r.status_code != 200:
                print(f"  128k {tag:22s} HTTP {r.status_code}: {r.text[:140]}", flush=True)
                return tag, {"status": r.status_code, "err": r.text[:200], "dt": dt}
            j = r.json()
            txt = j["choices"][0]["message"].get("content") or ""
            ptok = (j.get("usage") or {}).get("prompt_tokens")
            found = sum(1 for v in vals if str(v) in txt)
            m = re.findall(r"FINAL:\s*`?(-?\d+)`?", txt)
            pred = m[-1] if m else ""
            ok = (pred == exp_sum)
            print(f"  128k {tag:22s} | ptok={ptok} dt={dt:5.2f}s | needles={found}/4 | sum={pred} (exp {exp_sum}, ok={ok})", flush=True)
            return tag, {"status": 200, "ptok": ptok, "dt": dt, "needles": found, "pred": pred, "exp": exp_sum, "ok": ok}
        except Exception as ex:
            print(f"  128k {tag:22s} EXC: {ex}", flush=True)
            return tag, {"error": repr(ex)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for tag, res in ex.map(probe_128k, CTX128K_TARGETS):
            ctx128_results[tag] = res

    Path(args.out).write_text(json.dumps({"prefix_cache_probe": prefix_results, "ctx_128k_probe": ctx128_results}, indent=2))
    print(f"Experiment C COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
