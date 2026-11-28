"""OpenRouter Reasoning-Effort Honesty & Hidden Thinking-Token Billing Audit.

Probes every endpoint of 7 major reasoning-capable models across three reasoning controls
on the exact same crisp multi-step algebra puzzle (answer = 7):
  1. `off`:  `reasoning: {"enabled": False}` (skipped on mandatory-reasoning `gpt-oss-20b`)
  2. `low`:  `reasoning: {"effort": "low"}`
  3. `high`: `reasoning: {"effort": "high"}`

Measures for every endpoint:
  - `IGNORED_DISABLE`: asked for `reasoning: {enabled: false}`, yet still generated/billed
    substantial thinking tokens (`reasoning_tokens > 0`, `reasoning_len > 20`, or
    `completion_tokens > 40` on a 1-integer answer!)
  - `THINK_TAG_LEAK`: leaked raw `<think>...</think>` into `message.content` instead of
    separating it into the `reasoning` field
  - `IGNORED_EFFORT`: `effort: "low"` and `effort: "high"` produced identical reasoning length
    and identical token counts (effort knob silently ignored!)
  - `UNREPORTED_REASONING_TOKENS`: returned reasoning text (`reasoning_len >= 80`) while
    reporting `completion_tokens_details.reasoning_tokens == 0`
  - Actual dollar cost delta between `off`, `low`, and `high`.

Usage:
    python experiments/reasoning_honesty_audit.py --budget-usd 1.5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

PUZZLE = (
    "A bookstore sells notebooks for $7 and pens for $3. Maria buys 14 items in total and "
    "spends exactly $70. How many notebooks did she buy? Reply with ONLY the single integer."
)


def _call_reason(model: str, tag: str, reasoning_cfg: dict, max_tokens: int = 1024) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PUZZLE}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "usage": {"include": True},
        "reasoning": reasoning_cfg,
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    r = openrouter.call("/chat/completions", body, timeout=75)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(5)
        r = openrouter.call("/chat/completions", body, timeout=75)
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") or {}
    ctd = u.get("completion_tokens_details") or {}
    content = msg.get("content") or ""
    reasoning = openrouter.reasoning_of(msg) or ""
    has_think_tag = "<think>" in content or "</think>" in content
    # Extract final integer from visible content (excluding <think>...</think> if leaked).
    clean = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    nums = re.findall(r"\b\d+\b", clean)
    answer_ok = bool(nums and nums[-1] == "7")
    return {
        "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": ctd.get("reasoning_tokens"),
        "prompt_tokens": u.get("prompt_tokens"),
        "cost": u.get("cost"),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
        "has_think_tag_in_content": has_think_tag,
        "answer_ok": answer_ok,
        "finish_reason": ch.get("finish_reason"),
        "content_preview": content[:120],
        "reasoning_preview": reasoning[:120],
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    out = {
        "tag": tag,
        "quantization": ep.get("quantization"),
        "advertises_reasoning": "reasoning" in supported or "include_reasoning" in supported,
        "probes": {},
    }
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out

    modes = [("low", {"effort": "low"}), ("high", {"effort": "high"})]
    if "gpt-oss" not in model:
        modes.insert(0, ("off", {"enabled": False}))
    else:
        modes.insert(1, ("medium", {"effort": "medium"}))

    for mname, rcfg in modes:
        res = _call_reason(model, tag, rcfg, max_tokens=1024)
        out["probes"][mname] = res
        c = res.get("cost")
        if isinstance(c, (int, float)):
            with spend_lock:
                spend[0] += float(c)

    flags = []
    off = out["probes"].get("off") or {}
    low = out["probes"].get("low") or {}
    high = out["probes"].get("high") or {}

    if off and "error" not in off:
        ct = off.get("completion_tokens") or 0
        rt = off.get("reasoning_tokens") or 0
        rl = off.get("reasoning_len") or 0
        if rt > 5 or rl > 20 or ct > 40:
            flags.append(f"IGNORED_DISABLE(ct={ct},rt={rt},rlen={rl})")
        if off.get("has_think_tag_in_content"):
            flags.append("THINK_TAG_LEAK(off)")

    for mn, pr in (("low", low), ("high", high)):
        if pr and "error" not in pr:
            if pr.get("has_think_tag_in_content"):
                flags.append(f"THINK_TAG_LEAK({mn})")
            if (pr.get("reasoning_len") or 0) >= 80 and (pr.get("reasoning_tokens") or 0) == 0:
                flags.append(f"UNREPORTED_REASONING_TOKS({mn})")

    if low and high and "error" not in low and "error" not in high:
        l_ct, h_ct = low.get("completion_tokens"), high.get("completion_tokens")
        l_rl, h_rl = low.get("reasoning_len") or 0, high.get("reasoning_len") or 0
        if isinstance(l_ct, int) and isinstance(h_ct, int):
            if l_ct == h_ct and l_rl == h_rl and (low.get("reasoning_preview") == high.get("reasoning_preview")):
                flags.append("IDENTICAL_LOW_HIGH")
            elif l_rl == 0 and h_rl == 0 and (low.get("reasoning_tokens") or 0) == 0 and (high.get("reasoning_tokens") or 0) == 0:
                flags.append("NO_REASONING_AT_ALL")

    out["flags"] = flags
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "deepseek/deepseek-v4.1-flash",
            "qwen/qwen3.8-27b",
            "google/gemma-4-26b-a4b-it",
            "google/gemma-4-31b-it",
            "moonshotai/kimi-k3",
            "openai/gpt-oss-20b",
            "anthropic/claude-haiku-5.5",
        ],
    )
    ap.add_argument("--budget-usd", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/reasoning_honesty_audit.json")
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
        for r in rows:
            if "skipped" in r:
                continue
            p = r["probes"]
            def _fmt(pr):
                if not pr: return "—"
                if "error" in pr: return f"E{pr['error'].get('status')}"
                return f"ct={pr.get('completion_tokens')}/rt={pr.get('reasoning_tokens')}/rl={pr.get('reasoning_len')}"
            print(
                f"  {r['tag']:28s} off=[{_fmt(p.get('off')):>18s}] "
                f"low=[{_fmt(p.get('low')):>18s}] high=[{_fmt(p.get('high')):>18s}] "
                f"{' '.join(r['flags'])}",
                flush=True,
            )

    report["total_spend_usd"] = round(spend[0], 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
