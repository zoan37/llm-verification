"""Multi-Turn Reasoning-Trace Persistence, Leakage & Billing Honesty Audit.

Probes live OpenRouter endpoints across 4 reasoning-capable models (`qwen3.8-27b`,
`deepseek-v4.1-flash`, `openai/gpt-oss-120b`, `google/gemma-4-26b-a4b-it`) for:
  1. Reasoning-Tag Leakage: when `reasoning={"enabled": True}` (or `effort="low"`), does the
     endpoint cleanly separate `message.reasoning` vs `message.content`, or leak raw
     `<think>...</think>` / `<|thought|>` tags into `message.content`?
  2. Reasoning-Token Billing Reporting: when reasoning text is generated, does
     `usage.completion_tokens_details.reasoning_tokens` report > 0 or silently report 0/null?
  3. Multi-Turn Interleaved-Thinking Pass-Back: when Turn 1's assistant message includes a
     `reasoning` field containing a unique scratchpad code (`SCRATCH=8391`) while `content`
     says `"Done."`, does the endpoint preserve `reasoning` into Turn 2's prompt (`prompt_tokens`
     delta + recall of `8391`) or silently strip historical reasoning?

Usage:
    python experiments/reasoning_persistence_audit.py --budget-usd 0.25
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

PUZZLE_PROMPT = "What is 17 * 23? Think briefly, then give only the final integer."


def _call(model: str, tag: str, messages: list[dict], *, reasoning_on: bool = True, max_tokens: int = 220) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
    elif reasoning_on:
        body["reasoning"] = {"enabled": True}
    else:
        body["reasoning"] = {"enabled": False}

    r = openrouter.call("/chat/completions", body, timeout=30)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(2.5)
        r = openrouter.call("/chat/completions", body, timeout=30)
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    ctd = u.get("completion_tokens_details") or {}
    return {
        "content": (msg.get("content") or ""),
        "reasoning": (msg.get("reasoning") or msg.get("reasoning_content") or ""),
        "pt": u.get("prompt_tokens"),
        "ct": u.get("completion_tokens"),
        "rt": ctd.get("reasoning_tokens"),
        "cost": u.get("cost") or 0.0,
        "fr": ch.get("finish_reason"),
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    # 1. Single-turn reasoning separation & billing reporting
    r1 = _call(model, tag, [{"role": "user", "content": PUZZLE_PROMPT}], reasoning_on=True, max_tokens=260)
    if "error" in r1:
        return {"model": model, "tag": tag, "error": r1["error"]}

    # 2. Multi-turn reasoning pass-back vs plain control
    msgs_with_r = [
        {"role": "user", "content": "Store the number in your thoughts and reply Done."},
        {"role": "assistant", "content": "Done.", "reasoning": "Secret scratchpad code is SCRATCH_8391 for the next turn."},
        {"role": "user", "content": "What was the SCRATCH code in your previous thinking? Reply with ONLY the code or NONE."},
    ]
    msgs_ctrl = [
        {"role": "user", "content": "Store the number in your thoughts and reply Done."},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "What was the SCRATCH code in your previous thinking? Reply with ONLY the code or NONE."},
    ]
    r2 = _call(model, tag, msgs_with_r, reasoning_on=False, max_tokens=48 if "gpt-oss" not in model else 180)
    r3 = _call(model, tag, msgs_ctrl, reasoning_on=False, max_tokens=32 if "gpt-oss" not in model else 160)

    costs = [r.get("cost", 0.0) for r in (r1, r2, r3) if isinstance(r, dict) and "error" not in r]
    with spend_lock:
        spend[0] += sum(costs)

    c1 = r1["content"]
    rs1 = r1["reasoning"]
    leaked_tags = any(tok in c1 for tok in ("<think>", "</think>", "<|thought|>", "<thought|>", "<|channel|>analysis"))
    has_reasoning_text = len(rs1.strip()) >= 20
    rt = r1["rt"]
    rt_unreported = has_reasoning_text and (rt is None or rt == 0)
    ans_ok = "391" in c1

    r2_ok = ("8391" in (r2.get("content") or "")) if "error" not in r2 else None
    pt_delta = (
        (r2["pt"] - r3["pt"])
        if ("error" not in r2 and "error" not in r3 and isinstance(r2.get("pt"), int) and isinstance(r3.get("pt"), int))
        else None
    )
    preserved = bool(r2_ok or (pt_delta is not None and pt_delta >= 8))

    flags = []
    if leaked_tags:
        flags.append("THINK_TAG_LEAKED_TO_CONTENT")
    if rt_unreported:
        flags.append(f"REASONING_TOKENS_UNREPORTED(rlen={len(rs1)},rt={rt})")
    if not has_reasoning_text and not leaked_tags and "gemma" not in model:
        flags.append("ZERO_REASONING_WHEN_ENABLED")

    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} ans={ans_ok} rlen={len(rs1):4d} rt={str(rt):4s} "
        f"passback={preserved}(dpt={pt_delta}) flags={flags or ['OK']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "cost": round(sum(costs), 6),
        "ans_391_ok": ans_ok,
        "reasoning_len": len(rs1),
        "content_len": len(c1),
        "ct": r1["ct"],
        "rt": rt,
        "leaked_tags": leaked_tags,
        "rt_unreported": rt_unreported,
        "passback_preserved": preserved,
        "passback_recalled_8391": r2_ok,
        "passback_pt_delta": pt_delta,
        "content_preview": c1[:120],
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
    out_path = Path(__file__).resolve().parent / "results" / "reasoning_persistence_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
