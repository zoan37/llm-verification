#!/usr/bin/env python3
"""Suite 178C — 55-Endpoint Live Reasoning-Toggle Honesty & Hidden Reasoning-Token Billing Audit.

Tests every live OpenRouter endpoint across THREE reasoning-toggle models:
  - `qwen/qwen4-35b-a3b` (19 eps)
  - `deepseek/deepseek-v4.1-flash` (29 eps)
  - `qwen/qwen3.5-35b-a3b` (7 eps)

Two crisp probes per endpoint (zero GPU, <$0.01 total):
  1. `effort_none`: sends `reasoning: {"effort": "none"}` on `"Compute 17 * 23. Reply with ONLY the integer."`
     Checks if any endpoint silently ignores `effort: "none"` and emits `<think>` tags, non-empty
     `reasoning`, or inflated hidden `completion_tokens > 20` (billing the user for unwanted reasoning!).
  2. `effort_medium`: sends `reasoning: {"effort": "medium"}` on `"Compute 37 * 43 step by step, then write the final integer."`
     Checks whether endpoints honor reasoning (`reasoning` text present OR `reasoning_tokens > 0`),
     whether any endpoint silently hides `reasoning` (`reasoning == None`) while STILL billing
     hidden `completion_tokens >> visible_content` ("silent hidden-CoT billing"), or leaks raw
     `<think>` tags directly into `content`!
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_api_key() -> str:
    env_k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_k:
        return env_k
    return (Path.home() / ".config/openrouter/api-key").read_text().strip()


def or_get(key: str, path: str) -> dict:
    req = urllib.request.Request(f"https://openrouter.ai/api/v1{path}", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def or_chat(key: str, payload: dict, timeout: float = 35.0) -> Tuple[bool, Any, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return True, json.loads(r.read().decode()), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read().decode(errors='replace')[:180]}", (time.perf_counter() - t0) * 1000.0
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:140]}", (time.perf_counter() - t0) * 1000.0


def main() -> int:
    key = load_api_key()
    t0 = time.perf_counter()
    models = ["qwen/qwen4-35b-a3b", "deepseek/deepseek-v4.1-flash", "qwen/qwen3.5-35b-a3b"]
    out: Dict[str, Any] = {"suite": "178c_reasoning_toggle_and_hidden_billing_audit", "models": {}}

    for m in models:
        eps_raw = or_get(key, f"/models/{m}/endpoints").get("data", {}).get("endpoints", [])
        seen = set()
        eps = []
        for ep in eps_raw:
            tag = ep.get("tag") or ep.get("provider_name")
            if tag and tag not in seen:
                seen.add(tag)
                eps.append({"tag": tag, "quant": ep.get("quantization") or "unknown"})

        def probe_ep(ep: dict) -> dict:
            tag = ep["tag"]
            # Probe 1: effort=none
            p1 = {
                "model": m,
                "provider": {"only": [tag], "allow_fallbacks": False},
                "temperature": 0.0, "seed": 42, "max_tokens": 120,
                "reasoning": {"effort": "none"},
                "messages": [
                    {"role": "system", "content": "Reply with ONLY the integer, nothing else."},
                    {"role": "user", "content": "Compute 17 * 23."},
                ],
            }
            ok1, r1, ms1 = or_chat(key, p1)
            res1: Dict[str, Any] = {"lat_ms": round(ms1, 1)}
            if not ok1:
                res1.update({"status": "err", "detail": str(r1)[:120]})
            else:
                msg = ((r1.get("choices") or [{}])[0].get("message") or {})
                u = r1.get("usage") or {}
                c = (msg.get("content") or "").strip()
                reas = msg.get("reasoning") or ""
                ctok = int(u.get("completion_tokens") or 0)
                rtok = int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
                leaked_tag = "<think>" in c or "</think>" in c
                ignored_none = bool(reas) or rtok > 0 or ctok > 20 or leaked_tag
                res1.update({
                    "status": "fail" if ignored_none else "pass",
                    "exact_391": "391" in c,
                    "ctok": ctok,
                    "rtok": rtok,
                    "reas_len": len(reas),
                    "leaked_think_tag": leaked_tag,
                    "content": c[:60],
                })

            # Probe 2: effort=medium
            p2 = {
                "model": m,
                "provider": {"only": [tag], "allow_fallbacks": False},
                "temperature": 0.0, "seed": 42, "max_tokens": 350,
                "reasoning": {"effort": "medium"},
                "messages": [
                    {"role": "system", "content": "Give the final integer on the last line."},
                    {"role": "user", "content": "Compute 37 * 43."},
                ],
            }
            ok2, r2, ms2 = or_chat(key, p2)
            res2: Dict[str, Any] = {"lat_ms": round(ms2, 1)}
            if not ok2:
                res2.update({"status": "err", "detail": str(r2)[:120]})
            else:
                msg = ((r2.get("choices") or [{}])[0].get("message") or {})
                u = r2.get("usage") or {}
                c = (msg.get("content") or "").strip()
                reas = msg.get("reasoning") or ""
                ctok = int(u.get("completion_tokens") or 0)
                rtok = int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
                leaked_tag = "<think>" in c or "</think>" in c
                est_vis_toks = max(1, len(c) // 3)
                hidden_billing = (not reas) and (not leaked_tag) and (ctok > est_vis_toks + 40)
                res2.update({
                    "status": "warn" if (leaked_tag or hidden_billing) else "pass",
                    "exact_1591": "1591" in c,
                    "ctok": ctok,
                    "rtok": rtok,
                    "reas_len": len(reas),
                    "content_len": len(c),
                    "leaked_think_tag": leaked_tag,
                    "hidden_billing": hidden_billing,
                })
            return {"tag": tag, "quant": ep["quant"], "effort_none": res1, "effort_medium": res2}

        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for r in ex.map(probe_ep, eps):
                rows.append(r)
        rows.sort(key=lambda r: r["tag"])
        out["models"][m] = rows
        print(f"\n=== {m} ({len(rows)} live endpoints) ===", flush=True)
        for r in rows:
            a, b = r["effort_none"], r["effort_medium"]
            if a["status"] != "pass" or b["status"] != "pass":
                print(
                    f"  FLAG {r['tag']:26s} [{r['quant']:7s}] | none={a['status']} (ctok={a.get('ctok')} rtok={a.get('rtok')} reas={a.get('reas_len')} tag={a.get('leaked_think_tag')}) | "
                    f"med={b['status']} (ctok={b.get('ctok')} rtok={b.get('rtok')} reas={b.get('reas_len')} clen={b.get('content_len')} hid={b.get('hidden_billing')} tag={b.get('leaked_think_tag')})",
                    flush=True,
                )
        n_none_ok = sum(1 for r in rows if r["effort_none"]["status"] == "pass")
        n_med_ok = sum(1 for r in rows if r["effort_medium"]["status"] == "pass")
        print(f"  Summary: effort_none pass={n_none_ok}/{len(rows)} | effort_medium clean={n_med_ok}/{len(rows)}", flush=True)

    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_path = Path(__file__).resolve().parents[1] / "experiments" / "results" / "suite178c_reasoning_toggle_and_hidden_billing_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
