"""Is SiliconFlow's 0.20x max_tokens Truncation Bug on effort='high' Fleet-Wide?

Earlier we found siliconflow/fp8 on Gemma-4-26B & Gemma-4-31B truncated effort='high' at exact
0.20 * max_tokens (100/500, 205/1024) with finish_reason='length' and empty content=''.
Here we test 12 SiliconFlow reasoning models at max_tokens=400 (where 0.20x = 80 tokens!)
and max_tokens=1000 (where 0.20x = 200 tokens!) under effort='low' vs effort='high' on a
2-step math word problem that naturally needs ~180-350 reasoning tokens.

Usage:
    python experiments/siliconflow_effort_cap_audit.py --budget-usd 0.2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

PUZZLE = (
    "A train leaves Station A at 60 km/h. Two hours later, a second train leaves Station A "
    "in the same direction at 85 km/h. Meanwhile, a third train leaves Station B (510 km from A) "
    "at the same time as the second train heading toward A at 75 km/h. How many hours after the "
    "second train departs do the second and third trains meet, and how far is the first train "
    "from Station A at that exact moment? Reply with ONLY the two numbers separated by a comma."
)

MODELS = [
    ("google/gemma-4-26b-a4b-it", "siliconflow/fp8"),
    ("google/gemma-4-31b-it", "siliconflow/fp8"),
    ("qwen/qwen3.8-27b", "siliconflow/fp8"),
    ("qwen/qwen3.6-35b-a3b", "siliconflow/fp8"),
    ("qwen/qwen3.5-35b-a3b", "siliconflow/fp8"),
    ("deepseek/deepseek-v4.1-flash", "siliconflow/fp8"),
    ("deepseek/deepseek-v4.1-flash-1017", "siliconflow/fp8"),
    ("deepseek/deepseek-v4-flash", "siliconflow/fp8"),
    ("z-ai/glm-5.3-flash", "siliconflow/fp8"),
    ("z-ai/glm-5.3", "siliconflow/fp8"),
    ("moonshotai/kimi-k2.7-code", "siliconflow/fp8"),
    ("openai/gpt-oss-20b", "siliconflow/fp8"),
]


def probe_one(item):
    model, tag = item
    row = {"model": model, "tag": tag, "probes": {}}
    spend = 0.0
    for mt in (400, 1000):
        for eff in ("low", "high"):
            r = openrouter.call(
                "/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": PUZZLE}],
                    "max_tokens": mt,
                    "temperature": 0,
                    "usage": {"include": True},
                    "reasoning": {"effort": eff},
                    "provider": {"order": [tag], "allow_fallbacks": False},
                },
                timeout=75,
            )
            key = f"mt{mt}_{eff}"
            if "error" in r:
                row["probes"][key] = {"error": r["error"]}
                continue
            ch = openrouter.first_choice(r)
            msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
            u = r.get("usage") or {}
            c = u.get("cost")
            if isinstance(c, (int, float)):
                spend += float(c)
            ct = u.get("completion_tokens")
            rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
            content = (msg.get("content") or "").strip()
            rlen = len(openrouter.reasoning_of(msg) or "")
            row["probes"][key] = {
                "ct": ct,
                "rt": rt,
                "rlen": rlen,
                "fin": ch.get("finish_reason"),
                "content": content[:60],
                "ratio_of_mt": round(ct / mt, 3) if isinstance(ct, int) else None,
            }
    row["spend"] = round(spend, 6)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results/siliconflow_effort_cap_audit.json")
    a = ap.parse_args()

    print(f"Probing {len(MODELS)} SiliconFlow models at max_tokens=400 & 1000 (low vs high)...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(probe_one, MODELS))

    tot_spend = sum(r["spend"] for r in rows)
    for r in rows:
        p = r["probes"]
        def _f(k):
            v = p.get(k) or {}
            if "error" in v:
                return f"E{v['error'].get('status')}"
            empty = "EMPTY!" if not v.get("content") else "ok"
            return f"ct={v['ct']:4d}({v['ratio_of_mt']:.2f}x) {v['fin']:6s} {empty}"
        bug = ""
        h4 = p.get("mt400_high") or {}
        h10 = p.get("mt1000_high") or {}
        if h4.get("fin") == "length" and h4.get("ratio_of_mt", 1) <= 0.25:
            bug = " << 0.20x BUG!"
        elif h10.get("fin") == "length" and h10.get("ratio_of_mt", 1) <= 0.25:
            bug = " << 0.20x BUG!"
        print(
            f"  {r['model']:34s} | 400L:[{_f('mt400_low'):22s}] 400H:[{_f('mt400_high'):22s}] "
            f"| 1000H:[{_f('mt1000_high'):22s}]{bug}",
            flush=True,
        )

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "total_spend_usd": round(tot_spend, 5), "rows": rows}, indent=2))
    print(f"\nWrote {out_p} (total spend: ${tot_spend:.4f})", flush=True)


if __name__ == "__main__":
    main()
