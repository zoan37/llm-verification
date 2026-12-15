#!/usr/bin/env python3
"""Suite 104 Exp AJ: Live OpenRouter `reasoning.effort` Honesty Audit across 12 DeepSeek-V4.1-Flash-1214 Providers!

Sends 8 hard multi-step math/logic/algorithmic reasoning probes to 12 live OpenRouter endpoints
under BOTH `reasoning={"effort": "high"}` AND `reasoning={"effort": "low"}` (temperature=0.0, max_tokens=2048).

Tests:
  1. Does every provider actually honor `reasoning.effort` ("high" vs "low")?
  2. Does any provider ignore `reasoning.effort` (identical CoT length/text for high & low)?
  3. Does any provider silently cap, strip, or truncate reasoning traces?
  4. Saves full reasoning + content + usage JSON ready for local 510 GB referee scoring!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import urllib.error
import urllib.request

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash-1214"

TARGETS = [
    "deepseek",
    "baseten",
    "stepfun/fp8",
    "wafer/mxfp4",
    "fireworks",
    "fireworks/ultrafast",
    "cloudflare",
    "parasail/fp8",
    "deepinfra/fp8",
    "alibaba",
    "featherless/fp8",
    "relace/fp4",
]

PROBES: List[Tuple[str, str, str]] = [
    ("aj01_mod", "Compute 7^23 mod 17. Explain briefly and end with the final integer.", "12"),
    ("aj02_comb", "How many integer solutions (x, y, z) satisfy x + y + z = 12 with x >= 1, y >= 2, z >= 3? End with the exact integer.", "28"),
    ("aj03_prob", "A bag has 4 red and 5 blue balls. Three balls are drawn without replacement. What is the exact probability that exactly 2 are red? Give a reduced fraction.", "5/14"),
    ("aj04_seq", "A sequence has a_1 = 1, a_2 = 3, and a_n = 2*a_{n-1} + 3*a_{n-2}. What is a_7? End with the exact integer.", "547"),
    ("aj05_crt", "Find the smallest positive integer n such that n = 3 (mod 4), n = 4 (mod 5), and n = 5 (mod 7). End with the exact integer.", "19"),
    ("aj06_graph", "How many spanning trees does the complete bipartite graph K_{2,5} have? End with the exact integer.", "80"),
    ("aj07_alg", "If a + b = 7 and a*b = 11, compute a^4 + b^4. End with the exact integer.", "487"),
    ("aj08_num", "How many trailing zeros does 100! (100 factorial) have in base 10? End with the exact integer.", "24"),
]


def _get_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    kf = Path.home() / ".config" / "openrouter" / "api-key"
    if kf.exists():
        return kf.read_text().strip()
    raise RuntimeError("No OPENROUTER_API_KEY found")


def _call_one(api_key: str, tag: str, effort: str, pid: str, prompt: str, expected: str) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://zoan.space/llm-verification/",
        "X-Title": "llm-verification-suite104-exp-aj",
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 2048,
        "reasoning": {"effort": effort},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    for attempt in range(2):
        try:
            req = urllib.request.Request(URL, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                status = resp.status
            lat = round(time.perf_counter() - t0, 2)
            j = json.loads(raw)
            ch = (j.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            if not reasoning and isinstance(msg.get("reasoning_details"), list):
                reasoning = "\n".join(str(x.get("text") or x.get("summary") or "") for x in msg["reasoning_details"] if isinstance(x, dict))
            usage = j.get("usage") or {}
            comp_det = usage.get("completion_tokens_details") or {}
            return {
                "tag": tag,
                "effort": effort,
                "id": pid,
                "ok": True,
                "status": status,
                "provider_reported": j.get("provider"),
                "finish_reason": ch.get("finish_reason"),
                "lat_s": lat,
                "reasoning_chars": len(reasoning),
                "content_chars": len(content),
                "reasoning_tokens": comp_det.get("reasoning_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "correct": expected in content,
                "reasoning": reasoning,
                "content": content,
            }
        except urllib.error.HTTPError as e:
            lat = round(time.perf_counter() - t0, 2)
            err_txt = e.read().decode("utf-8", errors="replace")[:240]
            if attempt == 0 and e.code in (429, 502, 503, 504):
                time.sleep(2.0)
                continue
            return {"tag": tag, "effort": effort, "id": pid, "ok": False, "status": e.code, "error": err_txt, "lat_s": lat}
        except Exception as e:
            if attempt == 0:
                time.sleep(1.5)
                continue
            return {"tag": tag, "effort": effort, "id": pid, "ok": False, "status": 0, "error": str(e)[:240], "lat_s": round(time.perf_counter() - t0, 2)}
    return {"tag": tag, "effort": effort, "id": pid, "ok": False, "status": 0, "error": "unreachable"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    api_key = _get_key()

    jobs = []
    for tag in TARGETS:
        for effort in ["high", "low"]:
            for pid, prompt, expected in PROBES:
                jobs.append((tag, effort, pid, prompt, expected))

    print(f"[Exp AJ] Launching {len(jobs)} live OpenRouter calls across {len(TARGETS)} providers (high vs low)...", flush=True)
    t0 = time.perf_counter()
    records: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_call_one, api_key, *jb) for jb in jobs]
        for fut in concurrent.futures.as_completed(futs):
            records.append(fut.result())
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[Exp AJ] Collected {len(records)} calls in {elapsed}s", flush=True)

    # Summarize per provider!
    summary: Dict[str, Any] = {}
    print(f"\n{'Endpoint':22s} | {'ok H/L':>7s} | {'acc H/L':>7s} | {'rsn_ch H->L':>15s} | {'rsn_tok H->L':>14s} | {'identical H==L':>14s} | {'Behavior'}")
    print("-" * 112)
    for tag in TARGETS:
        hi = {r["id"]: r for r in records if r["tag"] == tag and r["effort"] == "high" and r["ok"]}
        lo = {r["id"]: r for r in records if r["tag"] == tag and r["effort"] == "low" and r["ok"]}
        shared = sorted(set(hi) & set(lo))
        hi_acc = sum(1 for r in hi.values() if r["correct"])
        lo_acc = sum(1 for r in lo.values() if r["correct"])
        hi_rch = statistics.mean(r["reasoning_chars"] for r in hi.values()) if hi else 0.0
        lo_rch = statistics.mean(r["reasoning_chars"] for r in lo.values()) if lo else 0.0
        hi_rtok_vals = [r["reasoning_tokens"] for r in hi.values() if isinstance(r.get("reasoning_tokens"), (int, float))]
        lo_rtok_vals = [r["reasoning_tokens"] for r in lo.values() if isinstance(r.get("reasoning_tokens"), (int, float))]
        hi_rtok = statistics.mean(hi_rtok_vals) if hi_rtok_vals else None
        lo_rtok = statistics.mean(lo_rtok_vals) if lo_rtok_vals else None
        exact_same_rsn = sum(1 for pid in shared if hi[pid]["reasoning"] == lo[pid]["reasoning"])
        exact_same_cnt = sum(1 for pid in shared if hi[pid]["content"] == lo[pid]["content"])
        if len(hi) < 4 or len(lo) < 4:
            beh = "partial_or_error"
        elif hi_rch == 0 and lo_rch == 0:
            beh = "no_reasoning_returned"
        elif exact_same_rsn >= max(len(shared) - 1, 1) and len(shared) >= 4:
            beh = "IGNORES_EFFORT_IDENTICAL"
        elif hi_rch > lo_rch * 1.15:
            beh = "honors_effort_high>low"
        elif lo_rch > hi_rch * 1.15:
            beh = "inverted_low>high"
        else:
            beh = "weak_or_flat_effort_diff"

        rtok_s = f"{hi_rtok:.0f}->{lo_rtok:.0f}" if (hi_rtok is not None and lo_rtok is not None) else "—"
        print(f"{tag:22s} | {len(hi):2d}/{len(lo):2d}   | {hi_acc:2d}/{lo_acc:2d}   | {hi_rch:6.0f}->{lo_rch:6.0f} | {rtok_s:>14s} | rsn={exact_same_rsn}/{len(shared)} cnt={exact_same_cnt}/{len(shared)} | {beh}")
        summary[tag] = {
            "ok_high": len(hi),
            "ok_low": len(lo),
            "acc_high": f"{hi_acc}/{len(hi)}",
            "acc_low": f"{lo_acc}/{len(lo)}",
            "mean_reasoning_chars_high": round(hi_rch, 1),
            "mean_reasoning_chars_low": round(lo_rch, 1),
            "mean_reasoning_tokens_high": round(hi_rtok, 1) if hi_rtok is not None else None,
            "mean_reasoning_tokens_low": round(lo_rtok, 1) if lo_rtok is not None else None,
            "exact_same_reasoning_high_vs_low": f"{exact_same_rsn}/{len(shared)}",
            "exact_same_content_high_vs_low": f"{exact_same_cnt}/{len(shared)}",
            "behavior": beh,
            "errors_sample": [r.get("error") for r in records if r["tag"] == tag and not r["ok"]][:2],
        }

    out_obj = {
        "experiment": "suite104_exp_aj_live_reasoning_effort_audit",
        "model": MODEL,
        "n_probes": len(PROBES),
        "n_providers": len(TARGETS),
        "elapsed_s": elapsed,
        "summary": summary,
        "records": records,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"\n[Exp AJ] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
