"""200k-Token Ultra-Long-Context Cliff Audit on '1M Context' Endpoints.

Sweeps every endpoint of `deepseek/deepseek-v4.1-flash` (38 endpoints, 37 advertising ~1M
context and 1 advertising 262k) at ~200,000 tokens with 5 planted needles (10/25/50/75/90%),
explicit `transforms: []`, and a unique cold random seed per endpoint.

Tests:
  1. Who crashes / 400 / 500 / OOMs past 128k while advertising 1,048,576 context?
  2. Does ANY endpoint besides open-inference/fp4 silently truncate or drop the middle past 128k?
  3. True 200k prefill latency and throughput leaderboard.

Usage:
    python experiments/ultra_200k_context_audit.py --budget-usd 1.5
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402


def make_200k_5needle(n_records: int, seed: int) -> tuple[str, dict[str, str]]:
    rng = random.Random(seed)
    cities = ["Oslo", "Osaka", "Quito", "Perth", "Baku", "Riga", "Lima", "Bern", "Cork", "Hilo", "Ghent", "Tunis"]
    sensors = ["barometer", "hygrometer", "anemometer", "lidar", "sonar", "thermistor"]
    s3 = seed % 1000
    pos_map = {
        int(n_records * 0.10): ("N10", f"MAPLE-{s3}1"),
        int(n_records * 0.25): ("N25", f"CEDAR-{s3}2"),
        int(n_records * 0.50): ("N50", f"BIRCH-{s3}3"),
        int(n_records * 0.75): ("N75", f"ASPEN-{s3}4"),
        int(n_records * 0.90): ("N90", f"WILLOW-{s3}5"),
    }
    expected = {k: v for k, v in pos_map.values()}
    lines = [f"=== ARCHIVE-{seed} START ==="]
    for i in range(n_records):
        if i in pos_map:
            k, v = pos_map[i]
            lines.append(f"SPECIAL-RECORD-{k}: The unique archived code for {k} is {v}.")
        lines.append(
            f"[{i:04d}] sid={seed} station={rng.choice(cities)}-{rng.randint(10,999)} "
            f"sensor={rng.choice(sensors)} reading={rng.randint(100,9999)}.{rng.randint(10,99)} "
            f"status=nominal checksum={rng.getrandbits(32):08x} note=routine telemetry logged"
        )
    lines.append(f"=== ARCHIVE-{seed} END ===")
    lines.append(
        'Extract N10, N25, N50, N75, N90 from the archive above. '
        'Reply ONLY JSON: {"N10":"...","N25":"...","N50":"...","N75":"...","N90":"..."}'
    )
    return "\n".join(lines), expected


def probe_ep(args):
    idx, model, ep, nrec, spend_lock, spend, budget = args
    tag = openrouter.endpoint_tag(ep)
    adv_ctx = ep.get("context_length")
    out = {"tag": tag, "quantization": ep.get("quantization"), "adv_ctx": adv_ctx}
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget"
            return out

    prompt, expected = make_200k_5needle(nrec, 61000 + idx)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 120,
        "temperature": 0,
        "usage": {"include": True},
        "reasoning": {"enabled": False},
        "transforms": [],
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=160)
    dt = round(time.perf_counter() - t0, 2)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(5)
        t0 = time.perf_counter()
        r = openrouter.call("/chat/completions", body, timeout=160)
        dt = round(time.perf_counter() - t0, 2)

    if "error" in r:
        out["error"] = r["error"]
        out["latency_s"] = dt
        return out

    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    ptd = u.get("prompt_tokens_details") or {}
    c = u.get("cost")
    if isinstance(c, (int, float)):
        with spend_lock:
            spend[0] += float(c)

    txt = (msg.get("content") or "").strip()
    hits = {k: (v in txt) for k, v in expected.items()}
    ptok = u.get("prompt_tokens")
    cached = ptd.get("cached_tokens") or 0
    out.update({
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "ptok_minus_cached": (ptok - cached) if isinstance(ptok, int) else None,
        "cost": c,
        "latency_s": dt,
        "score": sum(int(x) for x in hits.values()),
        "hits": hits,
        "content_preview": txt[:140],
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    ap.add_argument("--nrec", type=int, default=4750)  # ~200k tokens
    ap.add_argument("--budget-usd", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="experiments/results/ultra_200k_context_audit.json")
    a = ap.parse_args()

    eps = openrouter.endpoints(a.model)
    print(f"Probing {len(eps)} endpoints of {a.model} at ~200k tokens (nrec={a.nrec})...", flush=True)
    spend = [0.0]
    spend_lock = threading.Lock()
    tasks = [(i, a.model, ep, a.nrec, spend_lock, spend, a.budget_usd) for i, ep in enumerate(eps)]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(probe_ep, tasks))

    for r in sorted(rows, key=lambda x: (x.get("score", -1), -(x.get("latency_s") or 999))):
        if "error" in r:
            b = str(r["error"].get("body", ""))[:90]
            print(f"  {r['tag']:26s} ERR={r['error'].get('status')} lat={r['latency_s']}s adv_ctx={r['adv_ctx']} | {b}", flush=True)
        elif "skipped" in r:
            print(f"  {r['tag']:26s} SKIPPED", flush=True)
        else:
            hs = " ".join(f"{k}={'✓' if v else '✗'}" for k, v in r["hits"].items())
            flag = " << ANOMALY!" if (r["score"] < 5 or (r["cached_tokens"] or 0) > 1000) else ""
            print(
                f"  {r['tag']:26s} {r['score']}/5 ({hs}) ptok={r['prompt_tokens']} cached={r['cached_tokens']} "
                f"diff={r['ptok_minus_cached']} lat={r['latency_s']}s{flag}",
                flush=True,
            )

    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": a.model,
        "nrec": a.nrec,
        "total_spend_usd": round(spend[0], 5),
        "rows": rows,
    }
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
