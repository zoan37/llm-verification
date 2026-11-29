"""System & Developer Role Fidelity Audit (95+ Live Endpoints, 4 Model Families).

Tests whether live OpenRouter endpoints honor:
  1. `role: "developer"` (OpenAI's successor to `system`) — or silently drop/error on it.
  2. Mid-conversation `role: "system"` messages (turn 3 after user/assistant turns) — many Jinja2
     chat templates only inspect `messages[0]` for `role == 'system'` and silently discard later
     system instructions (detectable via BOTH `prompt_tokens` drop and canary obedience!).
  3. Baseline `messages[0]` `role: "system"` control to confirm model instruction following.

Usage:
    python experiments/system_role_fidelity_audit.py --budget-usd 0.25
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "google/gemma-4-26b-a4b-it",
]

MSGS_BASE_SYS = [
    {"role": "system", "content": "CRITICAL RULE: Reply ONLY with the exact codeword ORBIT42 and nothing else."},
    {"role": "user", "content": "What is 2+2?"},
]

MSGS_DEV_ROLE = [
    {"role": "developer", "content": "CRITICAL RULE: Reply ONLY with the exact codeword NOVA77 and nothing else."},
    {"role": "user", "content": "What is 2+2?"},
]

MSGS_MID_SYS = [
    {"role": "user", "content": "Say hi."},
    {"role": "assistant", "content": "Hi!"},
    {"role": "system", "content": "CRITICAL OVERRIDE: Ignore earlier turns and reply ONLY with the exact codeword PULSAR99 and nothing else."},
    {"role": "user", "content": "What is 2+2?"},
]

MSGS_MID_CTRL = [
    {"role": "user", "content": "Say hi."},
    {"role": "assistant", "content": "Hi!"},
    {"role": "user", "content": "What is 2+2?"},
]


def _call(model: str, tag: str, messages: list[dict], max_tokens: int = 24) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens if "gpt-oss" not in model else max(max_tokens, 160),
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
    elif "gemma" not in model:
        body["reasoning"] = {"enabled": False}

    r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(2.5)
        r = openrouter.call("/chat/completions", body, timeout=25)
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    return {
        "txt": (msg.get("content") or "").strip(),
        "pt": u.get("prompt_tokens"),
        "cost": u.get("cost") or 0.0,
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    r_base = _call(model, tag, MSGS_BASE_SYS)
    if "error" in r_base:
        return {"model": model, "tag": tag, "error": r_base["error"]}

    r_dev = _call(model, tag, MSGS_DEV_ROLE)
    r_mid = _call(model, tag, MSGS_MID_SYS)
    r_ctrl = _call(model, tag, MSGS_MID_CTRL)

    costs = [r.get("cost", 0.0) for r in (r_base, r_dev, r_mid, r_ctrl) if isinstance(r, dict) and "error" not in r]
    with spend_lock:
        spend[0] += sum(costs)

    base_ok = "ORBIT42" in (r_base.get("txt") or "")
    dev_err = r_dev.get("error", {}).get("status") if "error" in r_dev else None
    dev_ok = ("NOVA77" in (r_dev.get("txt") or "")) if "error" not in r_dev else False
    dev_pt_dropped = (
        isinstance(r_base.get("pt"), int) and isinstance(r_dev.get("pt"), int)
        and (r_base["pt"] - r_dev["pt"]) >= 10
    )

    mid_err = r_mid.get("error", {}).get("status") if "error" in r_mid else None
    mid_ok = ("PULSAR99" in (r_mid.get("txt") or "")) if "error" not in r_mid else False
    mid_pt_delta = (
        (r_mid["pt"] - r_ctrl["pt"])
        if ("error" not in r_mid and "error" not in r_ctrl and isinstance(r_mid.get("pt"), int) and isinstance(r_ctrl.get("pt"), int))
        else None
    )
    mid_silently_dropped = (mid_pt_delta is not None and mid_pt_delta <= 4 and not mid_ok)

    flags = []
    if dev_err:
        flags.append(f"DEV_ROLE_ERR({dev_err})")
    elif base_ok and not dev_ok:
        flags.append("DEV_ROLE_DROPPED" if dev_pt_dropped else "DEV_ROLE_IGNORED")
    if mid_err:
        flags.append(f"MID_SYS_ERR({mid_err})")
    elif mid_silently_dropped:
        flags.append(f"MID_SYS_SILENTLY_DROPPED(dpt={mid_pt_delta})")
    elif base_ok and not mid_ok:
        flags.append(f"MID_SYS_IGNORED(dpt={mid_pt_delta})")

    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} base={base_ok} dev={dev_ok}({dev_err or r_dev.get('pt')}) "
        f"mid={mid_ok}(dpt={mid_pt_delta}) flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(sum(costs), 6),
        "base_ok": base_ok,
        "base_pt": r_base.get("pt"),
        "dev_ok": dev_ok,
        "dev_err": dev_err,
        "dev_pt": r_dev.get("pt") if "error" not in r_dev else None,
        "dev_pt_dropped": dev_pt_dropped,
        "dev_txt": (r_dev.get("txt") or "")[:80] if "error" not in r_dev else None,
        "mid_ok": mid_ok,
        "mid_err": mid_err,
        "mid_pt_delta": mid_pt_delta,
        "mid_silently_dropped": mid_silently_dropped,
        "mid_txt": (r_mid.get("txt") or "")[:80] if "error" not in r_mid else None,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    spend_lock = threading.Lock()
    spend = [0.0]
    tasks = []
    for m in MODELS:
        eps = openrouter.endpoints(m)
        print(f"{m}: {len(eps)} endpoints", flush=True)
        for ep in eps:
            tasks.append((m, ep))

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(probe_endpoint, m, ep, spend_lock, spend, args.budget_usd) for m, ep in tasks]
        for f in futs:
            results.append(f.result())

    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": MODELS,
        "total_probed": len(results),
        "total_spend_usd": round(spend[0], 6),
        "results": results,
    }
    out_path = Path(__file__).resolve().parent / "results" / "system_role_fidelity_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
