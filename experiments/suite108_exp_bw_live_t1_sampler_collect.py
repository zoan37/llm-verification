#!/usr/bin/env python3
"""Suite 108 Exp BW (Part 1 — Live Collector): First Live Cloud `temperature = 1.0, top_p = 1.0`
Sampler-Integrity Audit Across 12 OpenRouter DeepSeek-V4.1-Flash-1214 Providers!

Directly applies our calibrated `fit_teff_mle` + `exact_discrete_pit_audit` (`condZ`, `randZ`,
`clusZ`) to real production APIs: when a user explicitly requests `temperature=1.0, top_p=1.0`,
does any live OpenRouter provider silently clamp temperature, apply hidden `top_p` / `top_k`,
or deviate on weight/logit integrity at `T = 1.0`?

Collects 24 diverse prompts x 160 max_tokens across 12 live providers (= 288 live `T = 1.0` replies).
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

# Higher-entropy creative + analytical prompts where T=1.0 sampling has rich token diversity!
PROMPTS_24 = [
    ("t1_00", "Write a vivid 120-word opening of a detective arriving at a foggy harbor at midnight."),
    ("t1_01", "Invent three unusual fictional board game mechanics and describe how each changes player strategy."),
    ("t1_02", "Describe an alien ecosystem thriving beneath the ice crust of Europa in 120 words."),
    ("t1_03", "Write a short monologue from the perspective of an old lighthouse keeper during a winter storm."),
    ("t1_04", "Brainstorm five creative names and slogans for a nocturnal coffee shop built inside a former observatory."),
    ("t1_05", "Explain how Linux epoll edge-triggered mode differs from level-triggered mode using a fresh analogy."),
    ("t1_06", "Write a playful 100-word fairy tale about a clockmaker who accidentally builds a watch that runs backward."),
    ("t1_07", "Imagine a city built vertically inside a giant canyon; describe its transit system and daily rhythm."),
    ("t1_08", "Write four unconventional interview questions for hiring a distributed-systems architect and why each works."),
    ("t1_09", "Compose a short letter from a 19th-century cartographer describing an island that vanished overnight."),
    ("t1_10", "Compare Raft and Paxos leader election as if narrating a sports broadcast."),
    ("t1_11", "Describe the sights, sounds, and smells of a futuristic floating spice market at dawn."),
    ("t1_12", "Invent a quirky new Olympic winter sport and explain its scoring rules in one paragraph."),
    ("t1_13", "Write a tense 100-word dialogue between two astronauts noticing an unexplained radio echo."),
    ("t1_14", "Give five creative ways to explain floating-point rounding error to a 12-year-old."),
    ("t1_15", "Write a short travel brochure entry for an underwater hotel anchored beside a hydrothermal vent."),
    ("t1_16", "Describe a heist movie opening scene set in an automated library with silent rail carts."),
    ("t1_17", "Create three original proverbs that sound ancient and explain what each warns against."),
    ("t1_18", "Explain why TCP CUBIC replaced NewReno using a highway-traffic story."),
    ("t1_19", "Write a 100-word journal entry of a botanist discovering a bioluminescent moss in a cave."),
    ("t1_20", "Invent three surreal museum exhibits for a 'Museum of Forgotten Everyday Objects'."),
    ("t1_21", "Write a humorous complaint email to a cloud provider whose servers only crash on full moons."),
    ("t1_22", "Describe an acoustic concert hall carved entirely out of glacier ice and how music behaves inside it."),
    ("t1_23", "Summarize the tradeoff between optimistic and pessimistic concurrency control using a restaurant kitchen metaphor."),
]


def _call_one(api_key: str, prov: dict, text: str) -> Tuple[int, float, str, dict, str]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": MODEL_SLUG,
        "messages": [{"role": "user", "content": text}],
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 160,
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
        p = Path.home() / ".config/openrouter/api-key"
        if p.exists():
            api_key = p.read_text().strip()
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY")

    def run_ep(item):
        tag, prov = item
        rows = []
        for pid, txt in PROMPTS_24:
            sc, lat, msg, usage, err = _call_one(api_key, prov, txt)
            rows.append({
                "tag": tag,
                "prompt_id": pid,
                "http_status": sc,
                "latency_s": lat,
                "reply": msg,
                "usage": usage,
                "error": err,
            })
        ok = sum(1 for r in rows if r["http_status"] == 200 and r["reply"])
        print(f"  [LIVE T=1.0] {tag:22s} | ok={ok}/24", flush=True)
        return rows

    t0 = time.perf_counter()
    print(f"[Exp BW] Collecting 24 high-entropy T=1.0 replies across {len(TARGETS)} live OpenRouter endpoints...", flush=True)
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for ep_rows in ex.map(run_ep, TARGETS):
            records.extend(ep_rows)

    payload = {
        "experiment": "suite108_exp_bw_live_t1_sampler_openrouter",
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "targets": [t[0] for t in TARGETS],
        "prompts": [{"id": pid, "content": txt} for pid, txt in PROMPTS_24],
        "records": records,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[Exp BW] WROTE {args.out} ({len(records)} records in {payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
