#!/usr/bin/env python3
"""Suite 147: Live Prompt-Caching Honesty, Discount Verification & Cache-Hit Logit-Drift Audit ($0/hr GPU).

Audits live OpenRouter endpoints across `deepseek/deepseek-v4.1-flash-1214` (all 34 logprob endpoints
+ key non-logprob providers) and `moonshotai/kimi-k3.1-pro` (top 15 logprob endpoints):
  1. Generates a unique, freshly-salted ~3,200-token structured document prefix PER ENDPOINT (so no
     cross-endpoint or stale cache contamination can occur!).
  2. Call 1 (COLD PREFILL): sends `prefix + Q_A` with `temperature=0.0, logprobs=True, top_logprobs=5, max_tokens=24`.
  3. Waits 1.0s, then Call 2 (HOT CACHE HIT, SAME QUESTION): sends the EXACT SAME `prefix + Q_A`!
  4. Call 3 (HOT CACHE HIT, DIFFERENT SUFFIX): sends `prefix + Q_B` to verify true prefix-cache reuse
     (ruling out exact-response memoization!).

Measures on EVERY endpoint:
  - Cache-Read Honesty: does `usage.prompt_tokens_details.cached_tokens` actually report >50% hit on
    Call 2 & Call 3? (Compare against advertised `input_cache_read` pricing!)
  - Latency Speedup: cold vs hot wall-clock latency ratio.
  - Cache-Hit Logit Drift (Cold vs Hot): `max |Δlp|` and `mean |Δlp|` on identical prefix+tokens between
    Call 1 (cold prefill) and Call 2 (hot prefix-cache hit) — catching compressed/quantized prefix caches
    that shift logits ONLY on cache hits!
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import secrets
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, List, Optional, Tuple

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "moonshotai/kimi-k3.1-pro",
]


def load_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key"):
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError("No OPENROUTER_API_KEY found")


def get_endpoints(api_key: str, model: str) -> List[Dict[str, Any]]:
    req = urllib.request.Request(
        f"https://openrouter.ai/api/v1/models/{model}/endpoints",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))["data"].get("endpoints", [])


def make_salted_prefix(salt: str, n_rows: int = 115) -> str:
    lines = [
        f"Technical telemetry archive session={salt}. Do not invent records outside this log.\n"
    ]
    for i in range(n_rows):
        h = ((i * 2654435761) ^ int(salt[:6], 16)) % 999983
        lines.append(
            f"[ENTRY-{i:04d}] region=zone-{(i % 9)+1} node=srv-{i:03d} "
            f"digest={h:06d} temp_c={38 + (i % 19)} load_pct={12 + (i % 73)} "
            f"status=NOMINAL note=Scheduled parity verification and thermal telemetry sweep completed.\n"
        )
    return "".join(lines)


def call_or(api_key: str, payload: Dict[str, Any], timeout: int = 45) -> Tuple[int, Optional[Dict[str, Any]], str]:
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8")), ""
    except urllib.error.HTTPError as e:
        return e.code, None, e.read().decode("utf-8", errors="replace")[:260]
    except Exception as exc:
        return 0, None, f"{type(exc).__name__}: {exc}"[:260]


def compute_lp_drift(lp1: List[Dict[str, Any]], lp2: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare aligned prefix tokens' top-5 logprobs between Cold (Call 1) and Hot (Call 2)."""
    n_align = 0
    step0_max_diff = None
    diffs: List[float] = []
    exact_tok_match = 0
    n_min = min(len(lp1), len(lp2))
    for i in range(n_min):
        t1, t2 = lp1[i], lp2[i]
        m1 = {x["token"]: float(x["logprob"]) for x in (t1.get("top_logprobs") or [])}
        m2 = {x["token"]: float(x["logprob"]) for x in (t2.get("top_logprobs") or [])}
        common = set(m1.keys()) & set(m2.keys())
        if i == 0 and common:
            step0_max_diff = round(max(abs(m1[k] - m2[k]) for k in common), 5)
        if t1.get("token") == t2.get("token"):
            exact_tok_match += 1
            if common:
                diffs.extend(abs(m1[k] - m2[k]) for k in common)
                n_align += 1
        else:
            break  # Stop aligned prefix comparison at first divergence!
    return {
        "n_tok_1": len(lp1),
        "n_tok_2": len(lp2),
        "prefix_exact_match": exact_tok_match,
        "step0_max_dlp": step0_max_diff,
        "aligned_mean_dlp": round(float(fmean(diffs)), 5) if diffs else None,
        "aligned_max_dlp": round(float(max(diffs)), 5) if diffs else None,
    }


def audit_endpoint(api_key: str, model: str, ep: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    tag = ep["tag"]
    has_lp = "logprobs" in (ep.get("supported_parameters") or [])
    pricing = ep.get("pricing") or {}
    p_prompt = float(pricing.get("prompt") or 0)
    p_cache = float(pricing.get("input_cache_read") or 0)
    adv_discount_pct = round(100.0 * (1.0 - p_cache / p_prompt), 1) if (p_prompt > 0 and p_cache > 0) else 0.0

    salt = secrets.token_hex(6)
    prefix = make_salted_prefix(salt, n_rows=115)
    q_a = "\nQuestion: State the session ID, the total number of ENTRY rows, and the node name of ENTRY-0042 in one concise sentence."
    q_b = "\nQuestion: State the session ID, the region of ENTRY-0010, and the digest of ENTRY-0099 in one concise sentence."

    def run_call(user_text: str) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": prefix},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 28,
            "reasoning": {"enabled": False},
            "provider": {"only": [tag], "allow_fallbacks": False},
        }
        if has_lp:
            body["logprobs"] = True
            body["top_logprobs"] = 5
        t0 = time.time()
        code, resp, err = call_or(api_key, body)
        dt = round(time.time() - t0, 2)
        if code != 200 or not resp:
            return {"http": code, "latency_s": dt, "error": err}
        u = resp.get("usage") or {}
        ptd = u.get("prompt_tokens_details") or {}
        ch = (resp.get("choices") or [{}])[0]
        lp = ((ch.get("logprobs") or {}).get("content")) or []
        return {
            "http": 200,
            "latency_s": dt,
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": ptd.get("cached_tokens", 0) or 0,
            "cost": u.get("cost"),
            "text": (ch.get("message") or {}).get("content", "")[:160],
            "lp": lp,
        }

    c1 = run_call(q_a)
    time.sleep(1.0)
    c2 = run_call(q_a)
    time.sleep(0.5)
    c3 = run_call(q_b)

    drift = compute_lp_drift(c1.get("lp", []), c2.get("lp", [])) if (c1["http"] == 200 and c2["http"] == 200 and has_lp) else None
    for c in (c1, c2, c3):
        c.pop("lp", None)

    pt1 = c1.get("prompt_tokens") or 0
    hit2_pct = round(100.0 * (c2.get("cached_tokens", 0) / pt1), 1) if (c2["http"] == 200 and pt1 > 0) else None
    hit3_pct = round(100.0 * (c3.get("cached_tokens", 0) / pt1), 1) if (c3["http"] == 200 and pt1 > 0) else None
    cost_ratio_2_vs_1 = round(c2["cost"] / c1["cost"], 3) if (c1.get("cost") and c2.get("cost") and c1["cost"] > 0) else None

    return model, tag, {
        "quant": ep.get("quantization") or "unknown",
        "has_lp": has_lp,
        "adv_cache_discount_pct": adv_discount_pct,
        "call1_cold": c1,
        "call2_hot_same": c2,
        "call3_hot_new_q": c3,
        "cache_hit2_pct": hit2_pct,
        "cache_hit3_pct": hit3_pct,
        "cost_ratio_hot_vs_cold": cost_ratio_2_vs_1,
        "cold_vs_hot_drift": drift,
    }


def main() -> None:
    t0 = time.time()
    api_key = load_api_key()
    print("=== SUITE 147: LIVE PROMPT-CACHING HONESTY & CACHE-HIT LOGIT-DRIFT AUDIT ===", flush=True)

    tasks: List[Tuple[str, Dict[str, Any]]] = []
    for m in MODELS:
        eps = get_endpoints(api_key, m)
        # Audit ALL endpoints with logprobs + top non-lp routes (cap Kimi at 25 to stay fast)
        lp_eps = [e for e in eps if "logprobs" in (e.get("supported_parameters") or [])]
        non_lp = [e for e in eps if "logprobs" not in (e.get("supported_parameters") or [])]
        chosen = lp_eps + non_lp[:12] if "deepseek" in m else lp_eps[:20]
        for ep in chosen:
            tasks.append((m, ep))
    print(f"  Auditing {len(tasks)} live endpoints (3 calls/endpoint = {len(tasks)*3} calls)...", flush=True)

    by_model: Dict[str, Dict[str, Any]] = {m: {} for m in MODELS}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(audit_endpoint, api_key, m, ep) for m, ep in tasks]
        for fut in concurrent.futures.as_completed(futs):
            m, tag, res = fut.result()
            by_model[m][tag] = res

    for m in MODELS:
        eps = by_model[m]
        ok = [e for e in eps.values() if e["call1_cold"]["http"] == 200 and e["call2_hot_same"]["http"] == 200 and e["call3_hot_new_q"]["http"] == 200]
        hits = [t for t, e in eps.items() if (e["cache_hit2_pct"] or 0) >= 50.0 or (e["cache_hit3_pct"] or 0) >= 50.0]
        zero_cache = [t for t, e in eps.items() if e["call2_hot_same"]["http"] == 200 and (e["cache_hit2_pct"] or 0) == 0.0 and (e["cache_hit3_pct"] or 0) == 0.0 and e["adv_cache_discount_pct"] > 0]
        high_drift = []
        for t, e in sorted(eps.items()):
            dr = e.get("cold_vs_hot_drift")
            if dr and dr.get("step0_max_dlp") is not None and dr["step0_max_dlp"] >= 0.05 and ((e["cache_hit2_pct"] or 0) >= 50.0):
                high_drift.append((t, e["cache_hit2_pct"], dr["step0_max_dlp"], dr["aligned_max_dlp"], dr["prefix_exact_match"]))

        print(f"\n--- {m} ({len(eps)} audited, {len(ok)} all-200) ---", flush=True)
        print(f"  Cache HIT (>=50%): {len(hits)}/{len(ok)} | Adv-discount but 0% hit: {len(zero_cache)}/{len(ok)}", flush=True)
        for t, e in sorted(eps.items()):
            if e["call1_cold"]["http"] != 200 or e["call2_hot_same"]["http"] != 200:
                continue
            dr = e.get("cold_vs_hot_drift") or {}
            print(
                f"  {t:28s}: disc={e['adv_cache_discount_pct']:4.0f}% | "
                f"hit2={str(e['cache_hit2_pct']):>5s}% hit3={str(e['cache_hit3_pct']):>5s}% | "
                f"cost2/1={str(e['cost_ratio_hot_vs_cold']):>5s} | "
                f"lat={e['call1_cold']['latency_s']:4.1f}s->{e['call2_hot_same']['latency_s']:4.1f}s | "
                f"step0_dlp={str(dr.get('step0_max_dlp')):>7s} max_dlp={str(dr.get('aligned_max_dlp')):>7s} match={dr.get('prefix_exact_match')}"
            )
        if high_drift:
            print(f"  [HIGH CACHE-HIT DRIFT]: {high_drift}")

    out_path = Path(__file__).resolve().parent / "results" / "suite147_prompt_caching_and_logit_drift.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite147_prompt_caching_and_logit_drift",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "n_endpoints": len(tasks),
        "by_model": by_model,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\n=== SUITE 147 COMPLETE ({out_obj['elapsed_s']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
