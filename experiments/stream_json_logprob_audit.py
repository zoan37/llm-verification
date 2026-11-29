"""Audit SSE streaming (`stream=True`) + `response_format: json_schema` + `logprobs: true` combined.

Probes all endpoints across 4 open-weight families that advertise BOTH `logprobs` and
`structured_outputs`. Tests whether SSE streaming introduces bugs absent in non-streaming mode:
  - Dropped `logprobs` (`0` streamed logprob steps despite `logprobs=True`)
  - `null` / `NaN` / `-Inf` / `-FLT_MAX` (`<= -1000`) logprob serialization glitches in SSE JSON
  - Jump-forward omission (`lp_char_ratio < 0.75`) or broken JSON output under streaming

Usage:
    python experiments/stream_json_logprob_audit.py --budget-usd 0.20
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "google/gemma-4-26b-a4b-it",
]

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "status_report",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["OK", "FAIL"]},
                "score": {"type": "integer", "minimum": 10, "maximum": 99},
                "label": {"type": "string"},
            },
            "required": ["status", "score", "label"],
            "additionalProperties": False,
        },
    },
}


def _stream_probe(model: str, tag: str) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Return status=OK, score=42, label='delta'."}],
        "response_format": SCHEMA,
        "logprobs": True,
        "top_logprobs": 5,
        "temperature": 0.0,
        "max_tokens": 220 if "gpt-oss" in model else 64,
        "reasoning": {"effort": "low"} if "gpt-oss" in model else {"enabled": False},
        "stream": True,
        "stream_options": {"include_usage": True},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    headers = {
        "Authorization": f"Bearer {openrouter._key()}",
        "Content-Type": "application/json",
    }
    for attempt in range(2):
        req = urllib.request.Request(
            f"{openrouter.API}/chat/completions",
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                content_parts: list[str] = []
                lp_tokens: list[str] = []
                null_lps = 0
                nonfinite_lps = 0
                min_lp = 0.0
                bad_sse_json = 0
                cost = 0.0
                finish_reason = None
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    ds = line[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        evt = json.loads(ds)
                    except Exception:
                        bad_sse_json += 1
                        continue
                    u = evt.get("usage")
                    if isinstance(u, dict) and u.get("cost") is not None:
                        cost = float(u["cost"])
                    choices = evt.get("choices") or []
                    if not choices:
                        continue
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        finish_reason = ch0["finish_reason"]
                    delta = ch0.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    lp_obj = ch0.get("logprobs")
                    if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list):
                        for item in lp_obj["content"]:
                            lp_tokens.append(str(item.get("token") or ""))
                            v = item.get("logprob")
                            if v is None:
                                null_lps += 1
                            elif not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                                nonfinite_lps += 1
                            else:
                                min_lp = min(min_lp, float(v))
                            for tl in (item.get("top_logprobs") or []):
                                tv = tl.get("logprob")
                                if tv is None:
                                    null_lps += 1
                                elif not isinstance(tv, (int, float)) or not math.isfinite(float(tv)):
                                    nonfinite_lps += 1
                                else:
                                    min_lp = min(min_lp, float(tv))
                content = "".join(content_parts).strip()
                valid_json = False
                try:
                    obj = json.loads(content)
                    valid_json = isinstance(obj, dict) and obj.get("status") in ("OK", "FAIL")
                except Exception:
                    valid_json = False
                ratio = round(len("".join(lp_tokens)) / max(1, len(content)), 3) if content else 0.0
                return {
                    "ok": True,
                    "valid_json": valid_json,
                    "content": content[:100],
                    "n_lp_steps": len(lp_tokens),
                    "lp_char_ratio": ratio,
                    "null_lps": null_lps,
                    "nonfinite_lps": nonfinite_lps,
                    "min_lp": min_lp,
                    "bad_sse_json": bad_sse_json,
                    "fr": finish_reason,
                    "cost": cost,
                }
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")[:160]
            if e.code in (429, 502, 503, 529) and attempt == 0:
                time.sleep(2.0)
                continue
            return {"ok": False, "status": e.code, "error": err, "cost": 0.0}
        except Exception as e:
            if attempt == 0:
                time.sleep(2.0)
                continue
            return {"ok": False, "status": None, "error": str(e)[:160], "cost": 0.0}
    return {"ok": False, "status": None, "error": "retries_exhausted", "cost": 0.0}


def audit_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}
    res = _stream_probe(model, tag)
    with spend_lock:
        spend[0] += res.get("cost", 0.0)
    flags = []
    if not res["ok"]:
        flags.append(f"HTTP_{res.get('status')}")
        mode = f"HTTP_{res.get('status')}"
    else:
        if not res["valid_json"]:
            flags.append("INVALID_JSON")
        if res["bad_sse_json"]:
            flags.append(f"BAD_SSE_JSON:{res['bad_sse_json']}")
        if res["null_lps"]:
            flags.append(f"NULL_LPS:{res['null_lps']}")
        if res["nonfinite_lps"]:
            flags.append(f"NONFINITE_LPS:{res['nonfinite_lps']}")
        if res["n_lp_steps"] == 0:
            flags.append("NO_STREAM_LOGPROBS")
            mode = "NO_STREAM_LOGPROBS"
        elif res["lp_char_ratio"] < 0.75:
            flags.append(f"JUMP_FORWARD:{res['lp_char_ratio']}")
            mode = "JUMP_FORWARD"
        elif res["min_lp"] <= -1000.0:
            mode = "POST_FSM_SENTINEL"
        else:
            mode = "CLEAN_STREAM_LP"
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "mode": mode,
        "cost": round(res.get("cost", 0.0), 6),
        "result": res,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="experiments/results/stream_json_logprob_audit.json")
    a = ap.parse_args()

    jobs = []
    for m in MODELS:
        for ep in openrouter.endpoints(m):
            sp = set(ep.get("supported_parameters") or [])
            if "logprobs" in sp and "structured_outputs" in sp:
                jobs.append((m, ep))
    print(f"Total logprobs+structured_outputs endpoints: {len(jobs)}")

    spend = [0.0]
    lock = threading.Lock()
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(audit_endpoint, m, ep, lock, spend, a.budget_usd) for m, ep in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if "skipped" not in r:
                res = r["result"]
                print(f"  [{r['model'].split('/')[-1]:20s}] {r['tag']:26s} mode={r['mode']:18s} steps={str(res.get('n_lp_steps')):3s} ratio={str(res.get('lp_char_ratio')):5s} flags={r['flags']}")

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": MODELS,
        "total_probed": len(results),
        "total_spend_usd": round(spend[0], 6),
        "results": sorted(results, key=lambda r: (r["model"], r["tag"])),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
