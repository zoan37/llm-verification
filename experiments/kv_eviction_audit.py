"""Late-Binding Multi-Hop Math-Haystack Audit (64k-Token Silent KV-Eviction / Sparse-Attention Probe).

Unlike salient "SECRET_CODE_XYZ" needles (which heuristic KV-eviction or retrieval
caches can preserve), this probe embeds 3 completely ordinary telemetry lines
indistinguishable from 1,400+ surrounding log lines (~64k tokens) and ONLY reveals
which 3 sequence numbers matter in the final user question, requiring exact
extraction AND arithmetic aggregation: (A + B + C).

Any endpoint running silent KV-cache token eviction (H2O / SnapKV / PyramidKV),
middle-out truncation, or aggressive long-context KV quantization that corrupts
non-salient middle tokens fails this probe while passing ordinary chat.

Usage:
    python experiments/kv_eviction_audit.py --budget-usd 0.35
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

TARGETS = [
    ("deepseek/deepseek-v4.1-flash", "baseten"),
    ("deepseek/deepseek-v4.1-flash", "baseten/us"),
    ("deepseek/deepseek-v4.1-flash", "fireworks"),
    ("deepseek/deepseek-v4.1-flash", "fireworks/us"),
    ("deepseek/deepseek-v4.1-flash", "together"),
    ("deepseek/deepseek-v4.1-flash", "together/us"),
    ("deepseek/deepseek-v4.1-flash", "coreweave/fp8"),
    ("deepseek/deepseek-v4.1-flash", "deepinfra/fp8"),
    ("deepseek/deepseek-v4.1-flash", "parasail/fast"),
    ("deepseek/deepseek-v4.1-flash", "nebius/fp8"),
    ("deepseek/deepseek-v4.1-flash", "wafer/mxfp4"),
    ("deepseek/deepseek-v4.1-flash", "relace/fp4"),
    ("deepseek/deepseek-v4.1-flash", "alibaba"),
    ("deepseek/deepseek-v4.1-flash", "reka"),
    ("deepseek/deepseek-v4.1-flash", "google-vertex/global"),
    ("qwen/qwen3.8-27b", "deepinfra/fp8"),
    ("qwen/qwen3.8-27b", "coreweave/fp8"),
    ("qwen/qwen3.8-27b", "nebius/fp4"),
    ("qwen/qwen3.8-27b", "darkbloom/fp4"),
    ("qwen/qwen3.8-27b", "alibaba"),
    ("qwen/qwen3.8-27b", "wafer/fp8"),
]


def build_haystack(n_lines: int = 1550) -> tuple[str, dict]:
    rng = random.Random(20261128)
    subs = ["scheduler", "kv_pager", "router", "nccl_ring", "tokenizer", "fp8_gemm", "rdma_tx", "healthd"]
    regs = ["us-east", "us-west", "eu-central", "ap-north"]
    picks = {310: None, 790: None, 1270: None}  # 20%, 51%, 82% depth!
    lines = ["# Uniform server telemetry log. Read carefully; a question follows at the end."]
    for i in range(1, n_lines + 1):
        lat = rng.randint(105, 895)
        h = f"{rng.randrange(16**8):08x}"
        q = rng.randint(1, 256)
        mem = rng.randint(2000, 78000)
        if i in picks:
            picks[i] = lat
        lines.append(
            f"seq={i:05d} reg={rng.choice(regs)} sub={rng.choice(subs)} trace={h} "
            f"lat_us={lat} queue={q} hbm_mb={mem} status=ok"
        )
    truth = {
        "seq_A": 310, "A": picks[310],
        "seq_B": 790, "B": picks[790],
        "seq_C": 1270, "C": picks[1270],
        "sum": picks[310] + picks[790] + picks[1270],
    }
    return "\n".join(lines), truth


def probe_one(model: str, tag: str, corpus: str, truth: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    q = (
        f"Look up the exact `lat_us` integer values for `seq={truth['seq_A']:05d}`, "
        f"`seq={truth['seq_B']:05d}`, and `seq={truth['seq_C']:05d}` in the telemetry log above, "
        "and compute their sum A + B + C. "
        'Reply ONLY with valid JSON: {"A": int, "B": int, "C": int, "sum": int}.'
    )
    body = {
        "model": model,
        "messages": [
            {"role": "user", "content": corpus + "\n\n" + q},
        ],
        "temperature": 0,
        "max_tokens": 90,
        "reasoning": {"enabled": False},
        "usage": {"include": True},
        "transforms": [],
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=75)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        print(f"  [{model.split('/')[-1]:16s}] {tag:22s} ERR({r['error'].get('status')}) {ms}ms", flush=True)
        return {"model": model, "tag": tag, "error": r["error"], "ms": ms}

    ch = openrouter.first_choice(r)
    txt = ((ch.get("message") or {}).get("content") or "").strip()
    u = r.get("usage") or {}
    cost = u.get("cost")
    if isinstance(cost, (int, float)):
        with spend_lock:
            spend[0] += cost

    parsed = {}
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            pass

    a_ok = parsed.get("A") == truth["A"]
    b_ok = parsed.get("B") == truth["B"]
    c_ok = parsed.get("C") == truth["C"]
    s_ok = parsed.get("sum") == truth["sum"]
    score = int(a_ok) + int(b_ok) + int(c_ok)
    pt = u.get("prompt_tokens")
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0

    print(
        f"  [{model.split('/')[-1]:16s}] {tag:22s} pt={pt} cached={cached} {ms:6.0f}ms "
        f"hops={score}/3 sum_ok={s_ok} got={parsed}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "pt": pt,
        "cached": cached,
        "ms": ms,
        "cost_usd": cost,
        "hops_correct": score,
        "a_ok": a_ok,
        "b_ok": b_ok,
        "c_ok": c_ok,
        "sum_ok": s_ok,
        "parsed": parsed,
        "raw": txt[:140],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.35)
    ap.add_argument("--out", default="experiments/results/kv_eviction_audit.json")
    args = ap.parse_args()

    t0 = time.time()
    u0 = openrouter.usage_usd()
    corpus, truth = build_haystack(1550)
    print(f"Built 1550-line uniform telemetry haystack ({len(corpus)} chars). Truth={truth}", flush=True)

    spend_lock = threading.Lock()
    spend = [0.0]
    with ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(lambda mt: probe_one(mt[0], mt[1], corpus, truth, spend_lock, spend, args.budget_usd), TARGETS))

    u1 = openrouter.usage_usd()
    payload = {
        "measured_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "truth": truth,
        "elapsed_s": round(time.time() - t0, 1),
        "spend_reported_usd": round(spend[0], 5),
        "spend_key_delta_usd": round(u1 - u0, 5),
        "targets": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"\nSaved {out} in {payload['elapsed_s']}s | spend=${payload['spend_reported_usd']:.4f} (key delta=${payload['spend_key_delta_usd']:.4f})")


if __name__ == "__main__":
    main()
