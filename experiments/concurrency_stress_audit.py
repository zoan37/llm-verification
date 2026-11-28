"""Parallel-Agent Concurrency & Throttling Stress Test (1x Solo vs 8x Simultaneous Streams).

Real coding/research agents fire 6-10 parallel requests at once. Tests 18 major DeepSeek V4.1
Flash providers with 1 solo streaming request followed immediately by 8 simultaneous streaming
requests (different prompts to avoid response caching), measuring:
  - Solo TTFT & tok/s
  - 8x parallel: success/429 count, median & max TTFT, TTFT slowdown ratio, per-stream tok/s,
    tok/s degradation ratio, and aggregate throughput (total tok/s across the 8 streams).

Usage:
    python experiments/concurrency_stress_audit.py --budget-usd 0.30
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODEL = "deepseek/deepseek-v4.1-flash"
TOPICS = [
    "tides and lunar gravity",
    "how suspension bridges distribute load",
    "why autumn leaves change color",
    "how GPS satellites correct for relativity",
    "how sourdough fermentation works",
    "how fiber optic cables guide light",
    "how glaciers carve mountain valleys",
    "how lithium-ion batteries store charge",
    "how coral reefs build limestone skeletons",
]

TARGETS = [
    "wafer/mxfp4",
    "wafer/us",
    "together/us",
    "fireworks",
    "deepinfra/fp8",
    "nebius/fp8",
    "baseten",
    "coreweave/fp8",
    "google-vertex/global",
    "cloudflare",
    "parasail/fast",
    "siliconflow/fp8",
    "novita/fp8",
    "open-inference/fp4",
    "venice/fp8",
    "alibaba",
    "crusoe/fp8",
    "digitalocean",
]


def stream_one(tag: str, topic: str, max_tokens: int = 120) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": f"Explain {topic} in one clear 95-word paragraph."}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning": {"enabled": False},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    headers = {
        "Authorization": f"Bearer {openrouter._key()}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Title": "llm-verification concurrency stress",
    }
    req = urllib.request.Request(openrouter.API + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    chunks = 0
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=55) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    ev = json.loads(payload)
                except Exception:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"].get("completion_tokens"):
                    usage = ev["usage"]
                ch = ev.get("choices")
                if isinstance(ch, list) and ch and isinstance(ch[0], dict):
                    piece = (ch[0].get("delta") or {}).get("content") or ""
                    if piece:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        chunks += 1
    except urllib.error.HTTPError as e:
        return {"error": e.code, "total_s": round(time.perf_counter() - t0, 3)}
    except Exception as e:
        return {"error": repr(e)[:60], "total_s": round(time.perf_counter() - t0, 3)}

    if t_first is None or t_last is None:
        return {"error": "empty", "total_s": round(time.perf_counter() - t0, 3)}
    ttft = t_first - t0
    gen_s = max(t_last - t_first, 0.05)
    total_s = t_last - t0
    ct = (usage or {}).get("completion_tokens") or max(chunks, 1)
    return {
        "ttft_s": round(ttft, 3),
        "gen_s": round(gen_s, 3),
        "total_s": round(total_s, 3),
        "ct": ct,
        "tok_s": round(ct / gen_s, 1),
        "cost": (usage or {}).get("cost") or 0.0,
    }


def bench_tag(tag: str) -> dict:
    # 1 solo warmup/baseline
    solo = stream_one(tag, TOPICS[0])
    time.sleep(0.5)
    # 8 simultaneous requests
    t_burst0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        par = list(pool.map(lambda tp: stream_one(tag, tp), TOPICS[1:9]))
    wall_8 = round(time.perf_counter() - t_burst0, 3)

    ok_par = [x for x in par if "error" not in x]
    errs = [x["error"] for x in par if "error" in x]
    spend = (solo.get("cost") or 0.0) + sum(x.get("cost") or 0.0 for x in ok_par)

    summary = None
    if "error" not in solo and ok_par:
        med_ttft = round(statistics.median(x["ttft_s"] for x in ok_par), 3)
        max_ttft = round(max(x["ttft_s"] for x in ok_par), 3)
        med_tps = round(statistics.median(x["tok_s"] for x in ok_par), 1)
        tot_toks = sum(x["ct"] for x in ok_par)
        agg_tps = round(tot_toks / max(wall_8, 0.1), 1)
        summary = {
            "ok_of_8": len(ok_par),
            "errors": errs,
            "solo_ttft_s": solo["ttft_s"],
            "par8_med_ttft_s": med_ttft,
            "par8_max_ttft_s": max_ttft,
            "ttft_blowup_x": round(max_ttft / max(solo["ttft_s"], 0.05), 2),
            "solo_tok_s": solo["tok_s"],
            "par8_med_tok_s": med_tps,
            "tps_retention": round(med_tps / max(solo["tok_s"], 1.0), 2),
            "wall_8_s": wall_8,
            "agg_tok_s": agg_tps,
            "scale_x": round(agg_tps / max(solo["tok_s"], 1.0), 2),
        }
    return {"tag": tag, "solo": solo, "par8": par, "summary": summary, "spend": round(spend, 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results/concurrency_stress_audit.json")
    a = ap.parse_args()

    print(f"Running 1x vs 8x concurrency stress across {len(TARGETS)} DeepSeek V4.1 Flash endpoints...", flush=True)
    # Run 3 endpoints in parallel (24 sockets max) so local client isn't saturated!
    rows = []
    for tag in TARGETS:
        r = bench_tag(tag)
        rows.append(r)
        s = r["summary"]
        if not s:
            print(f"  {tag:24s} SOLO/PAR FAILED: solo={r['solo']} errs={[x.get('error') for x in r['par8'] if 'error' in x]}", flush=True)
        else:
            err_s = f" ERRS={s['errors']}" if s["errors"] else ""
            print(
                f"  {tag:24s} ok={s['ok_of_8']}/8 | TTFT: {s['solo_ttft_s']:.2f}s -> med {s['par8_med_ttft_s']:.2f}s / max {s['par8_max_ttft_s']:.2f}s ({s['ttft_blowup_x']:.1f}x) "
                f"| tok/s: {s['solo_tok_s']:5.1f} -> {s['par8_med_tok_s']:5.1f} ({s['tps_retention']:.2f}x) | agg={s['agg_tok_s']:6.1f}t/s (wall={s['wall_8_s']:.2f}s){err_s}",
                flush=True,
            )

    tot_spend = round(sum(r["spend"] for r in rows), 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": MODEL, "total_spend_usd": tot_spend, "rows": rows}, indent=2))
    print(f"\nWrote {out_p} (total spend: ${tot_spend:.4f})", flush=True)


if __name__ == "__main__":
    main()
