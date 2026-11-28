"""Seed Honesty, Top-k=1 Collapse, and Live Batch-Invariance Audit.

Probes every endpoint across 5 models on three black-box determinism/control contracts:
  1. `seed` honesty (`temperature: 0.8, seed: 42`, 3 calls):
     Checks whether endpoints advertising `seed` actually return reproducible outputs
     (exact 3/3 match) or silently ignore `seed`.
  2. `top_k: 1` at `temperature: 1.5` (3 calls):
     Zero-tokenizer-ID test for whether `top_k` is genuinely wired up! At T=1.5, honest
     `top_k: 1` MUST collapse to deterministic greedy (exact 3/3 match AND identical to T=0).
     Hosts that ignore `top_k` stay wildly random across the 3 calls.
  3. Live Batch-Invariance (`temperature: 0`):
     Runs 1 solo greedy call, then fires 6 concurrent requests (1 target + 5 variable-length
     decoys) simultaneously to force dynamic batching on the server, measuring whether
     concurrent load flips greedy tokens.

Usage:
    python experiments/determinism_and_controls_audit.py --budget-usd 0.45
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

PROMPT_SEED = "Write one vivid 18-word sentence about an old wooden lighthouse during an autumn storm."
PROMPT_TOPK = "Name five unusual inventions from the 19th century, one per line, max 6 words each."
PROMPT_BATCH = "Write a single 45-word paragraph describing how honeybees navigate back to their hive using sunlight."


def shared_prefix_frac(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return round(i / max(len(a), len(b)), 4)


def _call(model: str, tag: str, prompt: str, extra: dict, max_tokens: int = 90) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" not in model:
        body["reasoning"] = {"enabled": False}
    else:
        body["reasoning"] = {"effort": "low"}
        body["max_tokens"] = max(max_tokens, 260)
    body.update(extra)
    r = openrouter.call("/chat/completions", body, timeout=55)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(3)
        r = openrouter.call("/chat/completions", body, timeout=55)
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    return {
        "content": (msg.get("content") or "").strip(),
        "cost": u.get("cost"),
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    out = {
        "tag": tag,
        "quantization": ep.get("quantization"),
        "adv_seed": "seed" in supported,
        "adv_top_k": "top_k" in supported,
    }
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out

    costs = []

    # 1. Seed honesty (T=0.8, seed=42, 3x)
    s_runs = [_call(model, tag, PROMPT_SEED, {"temperature": 0.8, "seed": 42}, 70) for _ in range(3)]
    for x in s_runs:
        if isinstance(x.get("cost"), (int, float)):
            costs.append(x["cost"])
    s_ok = [x["content"] for x in s_runs if "error" not in x and x.get("content")]
    if len(s_ok) == 3:
        s_pairs = [shared_prefix_frac(s_ok[i], s_ok[j]) for i in range(3) for j in range(i + 1, 3)]
        out["seed"] = {
            "unique": len(set(s_ok)),
            "exact_3_3": len(set(s_ok)) == 1,
            "mean_prefix": round(statistics.mean(s_pairs), 4),
            "sample_0": s_ok[0][:90],
            "sample_1": s_ok[1][:90],
        }
    else:
        out["seed"] = {"error": next((x.get("error") for x in s_runs if "error" in x), "empty")}

    # 2. top_k=1 at temperature=1.5 (3x) vs greedy T=0 baseline (1x)
    g_ref = _call(model, tag, PROMPT_TOPK, {"temperature": 0}, 85)
    tk_runs = [_call(model, tag, PROMPT_TOPK, {"temperature": 1.5, "top_k": 1}, 85) for _ in range(3)]
    for x in [g_ref] + tk_runs:
        if isinstance(x.get("cost"), (int, float)):
            costs.append(x["cost"])
    tk_ok = [x["content"] for x in tk_runs if "error" not in x and x.get("content")]
    g_txt = g_ref.get("content", "") if "error" not in g_ref else ""
    if len(tk_ok) == 3:
        tk_pairs = [shared_prefix_frac(tk_ok[i], tk_ok[j]) for i in range(3) for j in range(i + 1, 3)]
        vs_greedy = round(statistics.mean([shared_prefix_frac(t, g_txt) for t in tk_ok]), 4) if g_txt else None
        out["top_k_1"] = {
            "unique": len(set(tk_ok)),
            "exact_3_3": len(set(tk_ok)) == 1,
            "mean_prefix": round(statistics.mean(tk_pairs), 4),
            "vs_greedy_prefix": vs_greedy,
            "honored": len(set(tk_ok)) == 1 or (vs_greedy is not None and vs_greedy >= 0.85),
        }
    else:
        out["top_k_1"] = {"error": next((x.get("error") for x in tk_runs if "error" in x), "empty")}

    # 3. Live Batch-Invariance: 2 solo T=0 calls vs 2 concurrent-burst T=0 calls (with 4 varying-length decoys)
    solo1 = _call(model, tag, PROMPT_BATCH, {"temperature": 0}, 95)
    solo2 = _call(model, tag, PROMPT_BATCH, {"temperature": 0}, 95)
    decoys = [
        ("Summarize the water cycle in 2 sentences. " + "Background note: water evaporates and condenses. " * k)
        for k in (1, 5, 14, 28)
    ]
    with ThreadPoolExecutor(max_workers=6) as sub:
        f_t1 = sub.submit(_call, model, tag, PROMPT_BATCH, {"temperature": 0}, 95)
        f_t2 = sub.submit(_call, model, tag, PROMPT_BATCH, {"temperature": 0}, 95)
        f_ds = [sub.submit(_call, model, tag, dp, {"temperature": 0}, 40) for dp in decoys]
        b1, b2 = f_t1.result(), f_t2.result()
        d_res = [f.result() for f in f_ds]

    for x in [solo1, solo2, b1, b2] + d_res:
        if isinstance(x.get("cost"), (int, float)):
            costs.append(x["cost"])

    if all("error" not in x and x.get("content") for x in (solo1, solo2, b1, b2)):
        all4 = [solo1["content"], solo2["content"], b1["content"], b2["content"]]
        solo_eq = solo1["content"] == solo2["content"]
        batch_eq_solo = (b1["content"] == solo1["content"]) and (b2["content"] == solo1["content"])
        pairs4 = [shared_prefix_frac(all4[i], all4[j]) for i in range(4) for j in range(i + 1, 4)]
        out["batch_inv"] = {
            "solo_exact": solo_eq,
            "all4_exact": len(set(all4)) == 1,
            "batch_matches_solo": batch_eq_solo,
            "solo_vs_batch_prefix": round(min(shared_prefix_frac(solo1["content"], b1["content"]), shared_prefix_frac(solo1["content"], b2["content"])), 4),
            "mean_4way_prefix": round(statistics.mean(pairs4), 4),
            "unique_of_4": len(set(all4)),
        }
    else:
        out["batch_inv"] = {"error": "call failed"}

    with spend_lock:
        spend[0] += sum(costs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "qwen/qwen3.6-35b-a3b",
            "qwen/qwen3.8-27b",
            "google/gemma-4-26b-a4b-it",
            "deepseek/deepseek-v4.1-flash",
            "openai/gpt-oss-20b",
        ],
    )
    ap.add_argument("--budget-usd", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="experiments/results/determinism_and_controls_audit.json")
    a = ap.parse_args()

    spend = [0.0]
    spend_lock = threading.Lock()
    report = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}

    for model in a.models:
        eps = openrouter.endpoints(model)
        print(f"\n=== {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: probe_endpoint(model, ep, spend_lock, spend, a.budget_usd), eps))
        report["models"][model] = rows
        for r in rows:
            if "skipped" in r:
                continue
            sd = r.get("seed") or {}
            tk = r.get("top_k_1") or {}
            bi = r.get("batch_inv") or {}
            s_str = ("EXACT" if sd.get("exact_3_3") else f"u={sd.get('unique')}/p={sd.get('mean_prefix')}") if "unique" in sd else "ERR"
            t_str = ("HONOR" if tk.get("honored") else f"IGN(u={tk.get('unique')}/g={tk.get('vs_greedy_prefix')})") if "unique" in tk else "ERR"
            b_str = ("INVARIANT" if bi.get("all4_exact") else f"DRIFT(solo={bi.get('solo_exact')},u={bi.get('unique_of_4')},p={bi.get('solo_vs_batch_prefix')})") if "unique_of_4" in bi else "ERR"
            print(f"  {r['tag']:26s} seed[adv={int(r['adv_seed'])}]={s_str:14s} | top_k1[adv={int(r['adv_top_k'])}]={t_str:18s} | batch={b_str}", flush=True)

    report["total_spend_usd"] = round(spend[0], 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
