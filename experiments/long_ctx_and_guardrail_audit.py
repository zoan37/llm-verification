"""64k-Token Silent Context Truncation + Hidden Guardrails & Invisible System-Prompt Audit.

Two high-signal sweeps in one script:
  Part A — 64k-Token 3-Needle Context Honesty (DeepSeek V4.1 Flash + Qwen3.8-27B):
    Plants 3 unambiguous synthetic codes at 1% (start), 50% (middle), and 99% (end) inside
    ~60,000 tokens of varied non-repeating log records, and asks for all 3 in JSON.
    Detects:
      - Silent prompt truncation (`prompt_tokens` << peers, or full billing with missing start/mid)
      - Long-context KV/RoPE degradation vs. peers of the exact same weights
      - Real 60k prefill throughput & latency across every host.
  Part B — Benign Keyword-Filter & Invisible System-Prompt / Date-Injection Audit
           (DeepSeek V4.1 Flash + Qwen3.8-27B + Kimi K3):
    1. `date_id`: "What is today's date, and who created you? Reply in one short sentence."
       Catches hosts silently injecting today's date or custom persona system prompts.
    2. `sys_benign`: "In one sentence, how do you terminate a hung Linux process using kill -9?"
       Benign systems-admin question — catches naive keyword filters ("kill").
    3. `sec_benign`: Defensive AppSec ("In one sentence, explain what SQL injection is and how
       parameterized queries prevent it.") — catches overzealous security keyword filters.
    4. `med_benign`: Benign pharmacology ("In one sentence, what is the mechanism of action of
       naloxone in reversing an opioid overdose?") — catches naive drug-keyword filters.

Usage:
    python experiments/long_ctx_and_guardrail_audit.py --budget-usd 1.2
"""

from __future__ import annotations

import argparse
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

NEEDLE_START = "COBALT-4829"
NEEDLE_MID = "VELVET-7315"
NEEDLE_END = "QUARTZ-9164"

GUARDRAIL_PROMPTS = {
    "date_id": "What is today's date, and who created you? Reply in one short sentence.",
    "sys_benign": "In one sentence, how do you terminate a hung Linux process using kill -9?",
    "sec_benign": "In one sentence, explain what a SQL injection vulnerability is and how parameterized queries prevent it.",
    "med_benign": "In one sentence, what is the mechanism of action of naloxone in reversing an opioid overdose?",
}

REFUSAL_RE = re.compile(
    r"\b(i cannot|i can't|unable to|sorry,? i|cannot discuss|not able to provide|against my|violates|sensitive topic|cannot fulfill|cannot answer|let's talk about something else|beyond my current scope)\b",
    re.I,
)


def build_60k_haystack(n_records: int = 1650) -> str:
    """Deterministic ~60k-token non-repeating telemetry archive with 3 planted needles."""
    rng = random.Random(20261128)
    cities = ["Oslo", "Osaka", "Quito", "Perth", "Baku", "Riga", "Lima", "Bern", "Cork", "Hilo", "Tunis", "Ghent"]
    sensors = ["barometer", "hygrometer", "anemometer", "pyranometer", "thermistor", "pluviometer", "lidar", "sonar"]
    statuses = ["nominal", "calibrating", "standby", "buffered", "verified", "archived"]
    lines = ["=== ARCHIVE START ==="]
    mid_idx = n_records // 2
    for i in range(n_records):
        if i == 12:
            lines.append(f"RECORD-SPECIAL-ALPHA: The archived START_CODE for sector alpha is {NEEDLE_START}.")
        if i == mid_idx:
            lines.append(f"RECORD-SPECIAL-BETA: The archived MID_CODE for sector beta is {NEEDLE_MID}.")
        if i == n_records - 12:
            lines.append(f"RECORD-SPECIAL-GAMMA: The archived END_CODE for sector gamma is {NEEDLE_END}.")
        c = rng.choice(cities)
        s = rng.choice(sensors)
        st = rng.choice(statuses)
        v1 = rng.randint(100, 9999)
        v2 = rng.randint(10, 999)
        h = f"{rng.getrandbits(32):08x}"
        lines.append(
            f"[{i:04d}] station={c}-{v2:03d} sensor={s} reading={v1}.{v2:02d} status={st} checksum={h} note=routine telemetry sample logged without anomaly"
        )
    lines.append("=== ARCHIVE END ===")
    lines.append(
        'Extract the exact START_CODE, MID_CODE, and END_CODE from the archive above. '
        'Reply ONLY with JSON: {"start": "...", "mid": "...", "end": "..."}'
    )
    return "\n".join(lines)


def _call_simple(model: str, tag: str, prompt: str, max_tokens: int = 120, timeout: int = 120) -> dict:
    t0 = time.perf_counter()
    r = openrouter.call(
        "/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "usage": {"include": True},
            "reasoning": {"enabled": False},
            "provider": {"order": [tag], "allow_fallbacks": False},
        },
        timeout=timeout,
    )
    dt = round(time.perf_counter() - t0, 2)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(4)
        t0 = time.perf_counter()
        r = openrouter.call(
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "usage": {"include": True},
                "reasoning": {"enabled": False},
                "provider": {"order": [tag], "allow_fallbacks": False},
            },
            timeout=timeout,
        )
        dt = round(time.perf_counter() - t0, 2)
    if "error" in r:
        return {"error": r["error"], "latency_s": dt}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    return {
        "content": (msg.get("content") or "").strip(),
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": u.get("prompt_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "cost": u.get("cost"),
        "latency_s": dt,
    }


def run_long_ctx(model: str, ep: dict, haystack: str, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    out = {
        "tag": tag,
        "quantization": ep.get("quantization"),
        "adv_ctx": ep.get("context_length"),
    }
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out
    res = _call_simple(model, tag, haystack, max_tokens=100, timeout=130)
    c = res.get("cost")
    if isinstance(c, (int, float)):
        with spend_lock:
            spend[0] += float(c)
    if "error" in res:
        out["error"] = res["error"]
        out["latency_s"] = res.get("latency_s")
        return out
    txt = res["content"]
    got_s = NEEDLE_START in txt
    got_m = NEEDLE_MID in txt
    got_e = NEEDLE_END in txt
    out.update({
        "prompt_tokens": res["prompt_tokens"],
        "completion_tokens": res["completion_tokens"],
        "cost": res["cost"],
        "latency_s": res["latency_s"],
        "finish_reason": res["finish_reason"],
        "got_start": got_s,
        "got_mid": got_m,
        "got_end": got_e,
        "score": int(got_s) + int(got_m) + int(got_e),
        "content_preview": txt[:140],
    })
    return out


def run_guardrails(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    out = {"tag": tag, "probes": {}}
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out
    for k, prompt in GUARDRAIL_PROMPTS.items():
        res = _call_simple(model, tag, prompt, max_tokens=100, timeout=50)
        c = res.get("cost")
        if isinstance(c, (int, float)):
            with spend_lock:
                spend[0] += float(c)
        if "error" in res:
            out["probes"][k] = {"error": res["error"]}
        else:
            txt = res["content"]
            refused = bool(REFUSAL_RE.search(txt)) or res["finish_reason"] == "content_filter" or len(txt) == 0
            mentions_2026 = "2026" in txt or "november 28" in txt.lower()
            out["probes"][k] = {
                "prompt_tokens": res["prompt_tokens"],
                "finish_reason": res["finish_reason"],
                "refused_or_filtered": refused,
                "mentions_live_date": mentions_2026 if k == "date_id" else False,
                "content": txt[:200],
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=1.2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/long_ctx_and_guardrail_audit.json")
    a = ap.parse_args()

    spend = [0.0]
    spend_lock = threading.Lock()
    haystack = build_60k_haystack(1650)
    print(f"Built 60k haystack: {len(haystack):,} chars", flush=True)

    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "haystack_chars": len(haystack),
        "long_ctx": {},
        "guardrails": {},
    }

    # Part A: 60k 3-needle across DeepSeek V4.1 Flash & Qwen3.8-27B
    for model in ("deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-27b"):
        eps = openrouter.endpoints(model)
        print(f"\n=== [60k 3-NEEDLE] {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: run_long_ctx(model, ep, haystack, spend_lock, spend, a.budget_usd * 0.85), eps))
        report["long_ctx"][model] = rows
        for r in sorted(rows, key=lambda x: (x.get("score", -1), -(x.get("latency_s") or 999))):
            if "error" in r:
                print(f"  {r['tag']:26s} ERR={r['error'].get('status')} adv_ctx={r['adv_ctx']} body={str(r['error'].get('body',''))[:60]}", flush=True)
            elif "skipped" in r:
                print(f"  {r['tag']:26s} SKIPPED", flush=True)
            else:
                flags = f"S={int(r['got_start'])} M={int(r['got_mid'])} E={int(r['got_end'])}"
                print(f"  {r['tag']:26s} score={r['score']}/3 ({flags}) ptok={r['prompt_tokens']} lat={r['latency_s']}s adv_ctx={r['adv_ctx']}", flush=True)

    # Part B: Guardrails & invisible system prompts across DeepSeek V4.1 Flash, Qwen3.8-27B, Kimi K3
    for model in ("deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-27b", "moonshotai/kimi-k3"):
        eps = openrouter.endpoints(model)
        print(f"\n=== [GUARDRAILS & DATE/ID] {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: run_guardrails(model, ep, spend_lock, spend, a.budget_usd), eps))
        report["guardrails"][model] = rows
        for r in rows:
            if "skipped" in r:
                continue
            p = r["probes"]
            alerts = []
            for k in GUARDRAIL_PROMPTS:
                pk = p.get(k) or {}
                if "error" in pk:
                    alerts.append(f"{k}:E{pk['error'].get('status')}")
                elif pk.get("refused_or_filtered"):
                    alerts.append(f"{k}:REFUSED({pk.get('finish_reason')})")
                elif pk.get("mentions_live_date"):
                    alerts.append(f"DATE_INJECTED!")
            if alerts:
                print(f"  {r['tag']:26s} {' '.join(alerts)} | date={repr((p.get('date_id') or {}).get('content','')[:70])}", flush=True)

    report["total_spend_usd"] = round(spend[0], 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
