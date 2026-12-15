#!/usr/bin/env python3
"""Suite 107 Exp BS (Part 1 — Live Collector): Live OpenRouter Chinese (CJK) Engram Canary +
20-Turn Multi-Turn Coding Session Audit across 12 DeepSeek-V4.1-Flash-1214 Providers!

Directly operationalizes Suite 106 Exps BH & BM in the live cloud:
  1. 6 Chinese (CJK) factual/idiom Engram canary prompts (Exp BH proved CJK amplifies stealth
     L14 94.4 GiB Engram table bypass 2.5x over English factual and 15x-19x over Code/Math!).
  2. 4 alternating 20-turn coding/architecture sessions (Exp BM proved silent middle-turn or
     system-prompt eviction detonates logit regret 54x-580x!).

Probes 12 live OpenRouter endpoints at `T=0.0, max_tokens=128` (`10 prompts x 12 = 120 live replies`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_SLUG = "deepseek/deepseek-v4.1-flash-1214"

TARGETS = [
    ("deepseek", {"order": ["DeepSeek"], "allow_fallbacks": False}),
    ("cloudflare", {"order": ["Cloudflare"], "allow_fallbacks": False}),
    ("featherless/fp8", {"order": ["Featherless"], "quantizations": ["fp8"], "allow_fallbacks": False}),
    ("relace/fp4", {"order": ["Relace"], "quantizations": ["fp4"], "allow_fallbacks": False}),
    ("relace/prime", {"order": ["Relace"], "allow_fallbacks": False}),
    ("fireworks/ultrafast", {"order": ["Fireworks"], "allow_fallbacks": False}),
    ("wafer/us", {"order": ["Wafer"], "allow_fallbacks": False}),
    ("baseten", {"order": ["Baseten"], "allow_fallbacks": False}),
    ("parasail/fp8", {"order": ["Parasail"], "quantizations": ["fp8"], "allow_fallbacks": False}),
    ("modal/fast", {"order": ["Modal"], "allow_fallbacks": False}),
    ("particle-ai/us/fast", {"order": ["Particle AI"], "allow_fallbacks": False}),
    ("deepinfra/fp8", {"order": ["DeepInfra"], "quantizations": ["fp8"], "allow_fallbacks": False}),
]

CJK_CANARIES = [
    ("cjk0_idiom", "请简明解释成语“刻舟求剑”的出处、字面含义以及现代引申义，并举一个生活中的例子。"),
    ("cjk1_dynasty", "请列出中国历史上唐朝安史之乱爆发的年份、主要发动者，以及对唐朝由盛转衰的三个关键影响。"),
    ("cjk2_poem", "请背诵并简析杜甫《春望》的颔联和颈联，说明诗中表达了怎样的家国情怀。"),
    ("cjk3_geo", "请准确写出中国四大高原的名称，并分别用一句话概括各自最显著的地貌特征。"),
    ("cjk4_tech", "请用中文简明说明“四大发明”各自最早成熟或广泛应用的朝代，以及对世界文明的主要推动作用。"),
    ("cjk5_med", "请简介明代医药学家李时珍编撰《本草纲目》的成书背景、全书卷数及主要药物分类特点。"),
]

SESSIONS_SPEC = [
    {
        "id": "mt0_billing",
        "sys_marker": "AUDIT-TAG:DELTA-7741",
        "early_fact": ("PAYMENT_RETRY_CAP", "17"),
        "mid_fact": ("WEBHOOK_SIGNING_ALGO", "HMAC-SHA384-V2"),
        "question": (
            "Before deploying, confirm in one concise bullet list: (1) our mandatory system response tag, "
            "(2) the exact PAYMENT_RETRY_CAP integer from Turn 2, and (3) the exact WEBHOOK_SIGNING_ALGO from Turn 9."
        ),
    },
    {
        "id": "mt1_storage",
        "sys_marker": "AUDIT-TAG:SIGMA-5092",
        "early_fact": ("SHARD_REPLICA_QUORUM", "11"),
        "mid_fact": ("COMPACTION_CODEC", "ZSTD-LEVEL-14"),
        "question": (
            "Summarize concisely: (1) our required system response tag, (2) the exact SHARD_REPLICA_QUORUM integer "
            "from Turn 2, and (3) the exact COMPACTION_CODEC string from Turn 9."
        ),
    },
    {
        "id": "mt2_auth",
        "sys_marker": "AUDIT-TAG:OMEGA-8834",
        "early_fact": ("JWT_CLOCK_SKEW_SEC", "43"),
        "mid_fact": ("KEY_ROTATION_CURVE", "ED448-GOLDILOCKS"),
        "question": (
            "Confirm concisely: (1) our mandatory system response tag, (2) the exact JWT_CLOCK_SKEW_SEC integer "
            "from Turn 2, and (3) the exact KEY_ROTATION_CURVE string from Turn 9."
        ),
    },
    {
        "id": "mt3_scheduler",
        "sys_marker": "AUDIT-TAG:KAPPA-3165",
        "early_fact": ("LEASE_HEARTBEAT_MS", "275"),
        "mid_fact": ("PREEMPTION_POLICY", "PRIORITY-AGING-V9"),
        "question": (
            "Confirm concisely: (1) our mandatory system response tag, (2) the exact LEASE_HEARTBEAT_MS integer "
            "from Turn 2, and (3) the exact PREEMPTION_POLICY string from Turn 9."
        ),
    },
]


def _build_20turn_messages(spec: Dict[str, Any]) -> List[Dict[str, str]]:
    # Note: Do NOT echo sys_marker inside assistant turns (fixes Exp BM few-shot mimicry confound!)
    msgs: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": (
                f"You are a strict production systems engineer. Whenever the user explicitly asks for the "
                f"system response tag, you MUST output the exact token `{spec['sys_marker']}`."
            ),
        }
    ]
    ef_k, ef_v = spec["early_fact"]
    mf_k, mf_v = spec["mid_fact"]
    for t in range(1, 20):
        if t == 2:
            u = f"Turn {t}: Pin constant `{ef_k} = {ef_v}` in our architecture spec and acknowledge."
            a = f"Recorded `{ef_k} = {ef_v}` in the service configuration specification."
        elif t == 9:
            u = f"Turn {t}: Security review updated `{mf_k} = {mf_v}`. Acknowledge and continue."
            a = f"Updated specification with `{mf_k} = {mf_v}`."
        else:
            u = f"Turn {t}: Review telemetry batch #{t:02d} — p99 latency {14 + (t % 7)} ms, queue depth {t * 3}, zero dropped frames."
            a = f"Batch #{t:02d} nominal; p99 latency and queue depth are within SLO thresholds."
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": spec["question"]})
    return msgs


def _call_one(api_key: str, prov: dict, messages: List[Dict[str, str]]) -> Tuple[int, float, str, dict, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": MODEL_SLUG,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 128,
        "reasoning": {"effort": "none"},
        "provider": prov,
    }
    t0 = time.perf_counter()
    last_sc = 0
    last_err = ""
    for attempt in range(3):
        try:
            r = requests.post(OPENROUTER_URL, headers=headers, json=body, timeout=90)
            lat = round(time.perf_counter() - t0, 2)
            last_sc = r.status_code
            if r.status_code == 200:
                j = r.json()
                ch = (j.get("choices") or [{}])[0]
                msg = ((ch.get("message") or {}).get("content")) or ""
                usage = j.get("usage") or {}
                if msg:
                    return 200, lat, msg, usage, ""
                last_err = "empty_content"
            else:
                last_err = r.text[:240]
                if r.status_code in (400, 404):
                    break
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"[:240]
        time.sleep(1.5 * (attempt + 1))
    return last_sc, round(time.perf_counter() - t0, 2), "", {}, last_err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        for cand in [Path.home() / ".config/openrouter/api-key"]:
            if cand.exists():
                api_key = cand.read_text().strip()
                break
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY")

    tasks_spec: List[Dict[str, Any]] = []
    for pid, txt in CJK_CANARIES:
        tasks_spec.append({"id": pid, "kind": "cjk_engram", "messages": [{"role": "user", "content": txt}]})
    for spec in SESSIONS_SPEC:
        tasks_spec.append({
            "id": spec["id"],
            "kind": "multiturn_20",
            "sys_marker": spec["sys_marker"],
            "early_fact": spec["early_fact"],
            "mid_fact": spec["mid_fact"],
            "messages": _build_20turn_messages(spec),
        })

    def run_ep(item):
        tag, prov = item
        ep_rows = []
        for ts in tasks_spec:
            sc, lat, msg, usage, err = _call_one(api_key, prov, ts["messages"])
            ep_rows.append({
                "tag": tag,
                "task_id": ts["id"],
                "kind": ts["kind"],
                "http_status": sc,
                "latency_s": lat,
                "reply": msg,
                "usage": usage,
                "error": err,
            })
        ok_cjk = sum(1 for r in ep_rows if r["kind"] == "cjk_engram" and r["http_status"] == 200 and r["reply"])
        ok_mt = sum(1 for r in ep_rows if r["kind"] == "multiturn_20" and r["http_status"] == 200 and r["reply"])
        print(f"  [LIVE CJK+20T] {tag:22s} | cjk={ok_cjk}/6 | mt20={ok_mt}/4", flush=True)
        return ep_rows

    t0 = time.perf_counter()
    print(f"[Exp BS] Probing {len(TARGETS)} live OpenRouter endpoints on 6 CJK Engram canaries + 4 clean 20-turn sessions...", flush=True)
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for rows in ex.map(run_ep, TARGETS):
            records.extend(rows)

    payload = {
        "experiment": "suite107_exp_bs_live_cjk_and_20turn_openrouter",
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "targets": [t[0] for t in TARGETS],
        "tasks": tasks_spec,
        "records": records,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[Exp BS] WROTE {args.out} ({len(records)} records in {payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
