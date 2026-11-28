"""Black-Box Speculative Decoding / MTP Detection via SSE Burstiness & Entropy Speedup.

Distinguishes real speculative decoding (MTP / EAGLE / n-gram / draft-model acceleration)
from ordinary TCP/proxy buffering using TWO orthogonal black-box signals over SSE (`stream: true`):

  1. Entropy-sensitivity speedup (`speedup_x = tps_predictable / tps_unpredictable`):
     - `predictable`: repeating an exact structured phrase 24 times (very high draft acceptance ->
       speculative engines jump 1.4x-3.5x faster in tok/s!).
     - `unpredictable`: inventing 30 unrelated obscure 2-word noun/adjective pairs (low draft
       acceptance -> speculative engines drop back toward base autoregressive speed).
     - Ordinary non-speculative engines and dumb HTTP buffers have `speedup_x ~ 1.0x`!
  2. SSE inter-chunk arrival burstiness:
     - Tracks exact wall-clock arrival timestamps of every non-empty SSE delta chunk and how
       many characters/tokens arrive in rapid bursts (<3ms apart).

Usage:
    python experiments/speculative_burst_probe.py --budget-usd 0.5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

PROMPT_PREDICTABLE = (
    "Output the exact line 'alpha beta gamma delta epsilon zeta' numbered 1 through 24, "
    "one per line, with no extra commentary."
)
PROMPT_UNPREDICTABLE = (
    "List 36 completely unrelated, surprising two-word combinations made from obscure adjectives "
    "and concrete nouns (no repeating words, no explanations, comma-separated)."
)


def stream_probe(model: str, tag: str, prompt: str, max_tokens: int = 180) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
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
        "X-Title": "llm-verification speculative probe",
    }
    req = urllib.request.Request(openrouter.API + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t_start = time.perf_counter()
    times: list[float] = []
    chunk_lens: list[int] = []
    text_parts: list[str] = []
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=65) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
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
                    delta = ch[0].get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        times.append(time.perf_counter())
                        chunk_lens.append(len(piece))
                        text_parts.append(piece)
    except urllib.error.HTTPError as e:
        return {"error": {"status": e.code, "body": openrouter.redact(e.read().decode(errors="replace"))[:300]}}
    except Exception as e:
        return {"error": {"status": None, "body": repr(e)[:200]}}

    if len(times) < 8:
        return {"error": {"status": None, "body": f"too few SSE chunks ({len(times)})"}}

    ttft_s = times[0] - t_start
    gen_s = max(times[-1] - times[0], 1e-6)
    comp_toks = (usage or {}).get("completion_tokens") or len(times)
    tok_s = comp_toks / gen_s

    itls_ms = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
    itls_sorted = sorted(itls_ms)
    n = len(itls_sorted)
    p10 = itls_sorted[int(0.10 * (n - 1))]
    p50 = itls_sorted[int(0.50 * (n - 1))]
    p90 = itls_sorted[int(0.90 * (n - 1))]
    burst_frac = sum(1 for dt in itls_ms if dt < 2.0) / n

    # Group consecutive arrivals < 2.0ms apart into bursts to measure mean chunks/burst.
    bursts = [1]
    for dt in itls_ms:
        if dt < 2.0:
            bursts[-1] += 1
        else:
            bursts.append(1)

    return {
        "n_chunks": len(times),
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 3),
        "gen_s": round(gen_s, 3),
        "tok_s": round(tok_s, 1),
        "mean_chars_per_chunk": round(statistics.mean(chunk_lens), 2),
        "itl_p10_ms": round(p10, 2),
        "itl_p50_ms": round(p50, 2),
        "itl_p90_ms": round(p90, 2),
        "burst_lt2ms_frac": round(burst_frac, 3),
        "mean_chunks_per_burst": round(statistics.mean(bursts), 2),
        "max_burst_chunks": max(bursts),
        "cost": (usage or {}).get("cost"),
        "preview": "".join(text_parts)[:80],
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    out = {"tag": tag, "quantization": ep.get("quantization")}
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out

    # Run unpredictable first, then predictable (plus a 2nd predictable repeat to rule out cold warmup).
    unpred = stream_probe(model, tag, PROMPT_UNPREDICTABLE, max_tokens=160)
    pred1 = stream_probe(model, tag, PROMPT_PREDICTABLE, max_tokens=180)
    pred2 = stream_probe(model, tag, PROMPT_PREDICTABLE, max_tokens=180) if "error" not in pred1 else pred1
    # Also run a 2nd unpredictable repeat so both sides are warm!
    unpred2 = stream_probe(model, tag, PROMPT_UNPREDICTABLE, max_tokens=160) if "error" not in unpred else unpred

    for p in (unpred, pred1, pred2, unpred2):
        c = p.get("cost")
        if isinstance(c, (int, float)):
            with spend_lock:
                spend[0] += float(c)

    out["probes"] = {"unpred_1": unpred, "pred_1": pred1, "pred_2": pred2, "unpred_2": unpred2}
    if "error" not in pred2 and "error" not in unpred2:
        u_tps = max(unpred.get("tok_s", 0), unpred2.get("tok_s", 0))
        p_tps = max(pred1.get("tok_s", 0), pred2.get("tok_s", 0))
        # Use warm pair (pred2 vs unpred2) for the cleanest apples-to-apples ratio.
        warm_ratio = round(pred2["tok_s"] / max(unpred2["tok_s"], 0.1), 2)
        best_ratio = round(p_tps / max(u_tps, 0.1), 2)
        burst_ratio = round(pred2["mean_chunks_per_burst"] / max(unpred2["mean_chunks_per_burst"], 0.1), 2)
        likely_spec = warm_ratio >= 1.35 and best_ratio >= 1.30
        out["summary"] = {
            "unpred_tok_s": unpred2["tok_s"],
            "pred_tok_s": pred2["tok_s"],
            "warm_speedup_x": warm_ratio,
            "best_speedup_x": best_ratio,
            "unpred_burst": unpred2["mean_chunks_per_burst"],
            "pred_burst": pred2["mean_chunks_per_burst"],
            "burst_shift_x": burst_ratio,
            "pred_p10_ms": pred2["itl_p10_ms"],
            "pred_p50_ms": pred2["itl_p50_ms"],
            "pred_p90_ms": pred2["itl_p90_ms"],
            "pred_chars_per_chunk": pred2["mean_chars_per_chunk"],
            "likely_speculative": likely_spec,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "qwen/qwen3.6-35b-a3b",
            "deepseek/deepseek-v4.1-flash",
            "moonshotai/kimi-k3",
        ],
    )
    ap.add_argument("--budget-usd", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="experiments/results/speculative_burst_probe.json")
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
        valid = [r for r in rows if "summary" in r]
        for r in sorted(valid, key=lambda x: -x["summary"]["warm_speedup_x"]):
            s = r["summary"]
            flag = "SPECULATIVE!" if s["likely_speculative"] else ""
            print(
                f"  {r['tag']:28s} unpred={s['unpred_tok_s']:6.1f}t/s -> pred={s['pred_tok_s']:6.1f}t/s "
                f"({s['warm_speedup_x']:4.2f}x) burst={s['unpred_burst']:4.2f}->{s['pred_burst']:4.2f} "
                f"p10/50/90={s['pred_p10_ms']:4.1f}/{s['pred_p50_ms']:4.1f}/{s['pred_p90_ms']:5.1f}ms {flag}",
                flush=True,
            )

    report["total_spend_usd"] = round(spend[0], 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
