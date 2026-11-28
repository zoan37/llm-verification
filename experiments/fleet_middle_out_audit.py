"""Fleet-Wide Silent Middle-Out Context Truncation & Cold cached_tokens Audit.

1. Discovers EVERY OpenInference endpoint across the entire OpenRouter catalog and probes each
   at 33k and 64k tokens (5 needles at 10/25/50/75/90%, unique random IDs, transforms=[]).
2. Sweeps ALL endpoints of 5 additional models (z-ai/glm-5.3-flash, deepseek/deepseek-v4.1-flash-1017,
   qwen/qwen3.6-35b-a3b, google/gemma-4-26b-a4b-it, moonshotai/kimi-k3) at ~60k tokens with
   5 planted needles (transforms=[], cold prompt) to catch ANY provider silently truncating
   context or reporting bogus cached_tokens on cold prompts.

Usage:
    python experiments/fleet_middle_out_audit.py --budget-usd 1.3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402


def make_5needle(n_records: int, seed: int) -> tuple[str, dict[str, str]]:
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


def call_needle(model: str, tag: str, prompt: str, expected: dict[str, str], timeout: int = 125) -> dict:
    t0 = time.perf_counter()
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
    r = openrouter.call("/chat/completions", body, timeout=timeout)
    dt = round(time.perf_counter() - t0, 2)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(4)
        t0 = time.perf_counter()
        r = openrouter.call("/chat/completions", body, timeout=timeout)
        dt = round(time.perf_counter() - t0, 2)
    if "error" in r:
        return {"error": r["error"], "latency_s": dt}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    ptd = u.get("prompt_tokens_details") or {}
    txt = (msg.get("content") or "").strip()
    hits = {k: (v in txt) for k, v in expected.items()}
    ptok = u.get("prompt_tokens")
    cached = ptd.get("cached_tokens") or 0
    return {
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "ptok_minus_cached": (ptok - cached) if isinstance(ptok, int) else None,
        "cost": u.get("cost"),
        "latency_s": dt,
        "score": sum(int(x) for x in hits.values()),
        "hits": hits,
        "content_preview": txt[:140],
    }


def discover_all_open_inference() -> list[tuple[str, dict]]:
    req = urllib.request.Request(openrouter.API + "/models", headers={"Authorization": f"Bearer {openrouter._key()}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        models = json.loads(resp.read().decode())["data"]
    cands = [m["id"] for m in models if ":free" not in m["id"] and ":exacto" not in m["id"]]

    def _chk(mid):
        try:
            eps = openrouter.endpoints(mid)
        except Exception:
            return []
        return [(mid, ep) for ep in eps if "open-inference" in openrouter.endpoint_tag(ep).lower()]

    found = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for res in pool.map(_chk, cands):
            found.extend(res)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=1.3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/fleet_middle_out_audit.json")
    a = ap.parse_args()

    spend = [0.0]
    spend_lock = threading.Lock()
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "open_inference_fleet": [],
        "cross_model_sweep": {},
    }

    print("=== 1. Discovering ALL OpenInference endpoints across OpenRouter ===", flush=True)
    oi_eps = discover_all_open_inference()
    print(f"Found {len(oi_eps)} OpenInference endpoints: {[(m, openrouter.endpoint_tag(e)) for m, e in oi_eps]}", flush=True)

    for idx, (model, ep) in enumerate(oi_eps):
        tag = openrouter.endpoint_tag(ep)
        row = {"model": model, "tag": tag, "adv_ctx": ep.get("context_length"), "runs": {}}
        for nrec, s_off in ((800, 10), (1650, 20)):
            prompt, expected = make_5needle(nrec, 92000 + idx * 100 + s_off)
            res = call_needle(model, tag, prompt, expected)
            c = res.get("cost")
            if isinstance(c, (int, float)):
                with spend_lock:
                    spend[0] += float(c)
            row["runs"][f"n{nrec}"] = res
            if "error" in res:
                print(f"  [OI] {model:36s} {tag:20s} n={nrec} ERR={res['error'].get('status')}", flush=True)
            else:
                hs = " ".join(f"{k}={'✓' if v else '✗'}" for k, v in res["hits"].items())
                print(
                    f"  [OI] {model:36s} {tag:20s} n={nrec} ptok={res['prompt_tokens']} cached={res['cached_tokens']} "
                    f"diff={res['ptok_minus_cached']} lat={res['latency_s']}s | {res['score']}/5 ({hs})",
                    flush=True,
                )
        report["open_inference_fleet"].append(row)

    # 2. Sweep 5 other models at ~60k (nrec=1550) with fresh cold prompt per model
    sweep_models = [
        ("z-ai/glm-5.3-flash", 1550, 95101),
        ("deepseek/deepseek-v4.1-flash-1017", 1550, 95102),
        ("qwen/qwen3.6-35b-a3b", 1300, 95103),
        ("google/gemma-4-26b-a4b-it", 1300, 95104),
        ("moonshotai/kimi-k3", 1400, 95105),
    ]
    for model, nrec, base_seed in sweep_models:
        eps = openrouter.endpoints(model)
        print(f"\n=== [60k 5-NEEDLE SWEEP] {model} ({len(eps)} endpoints) ===", flush=True)

        def _probe(args):
            i, ep = args
            tag = openrouter.endpoint_tag(ep)
            with spend_lock:
                if spend[0] >= a.budget_usd:
                    return {"tag": tag, "skipped": "budget"}
            # Unique seed per endpoint so NO shared cross-provider cache can ever exist!
            pr, exp = make_5needle(nrec, base_seed * 100 + i)
            res = call_needle(model, tag, pr, exp)
            c = res.get("cost")
            if isinstance(c, (int, float)):
                with spend_lock:
                    spend[0] += float(c)
            res["tag"] = tag
            res["adv_ctx"] = ep.get("context_length")
            return res

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(_probe, enumerate(eps)))
        report["cross_model_sweep"][model] = rows
        for r in sorted(rows, key=lambda x: (x.get("score", -1), -(x.get("cached_tokens") or 0))):
            if "error" in r:
                print(f"  {r['tag']:26s} ERR={r['error'].get('status')} adv_ctx={r.get('adv_ctx')}", flush=True)
            elif "skipped" in r:
                continue
            else:
                hs = " ".join(f"{k}={'✓' if v else '✗'}" for k, v in r["hits"].items())
                flag = " << ANOMALY!" if (r["score"] < 5 or (r["cached_tokens"] or 0) > 1000) else ""
                print(
                    f"  {r['tag']:26s} {r['score']}/5 ({hs}) ptok={r['prompt_tokens']} cached={r['cached_tokens']} "
                    f"diff={r['ptok_minus_cached']} lat={r['latency_s']}s{flag}",
                    flush=True,
                )

    report["total_spend_usd"] = round(spend[0], 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
