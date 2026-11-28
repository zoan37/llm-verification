"""OpenRouter Token-Billing Inflation & Effective-Price Audit.

Tests whether OpenRouter endpoints inflate billed `prompt_tokens` or `completion_tokens`
(and whether that inflation translates directly into higher real dollar charges via
`usage.cost_details.upstream_inference_prompt_cost` / `upstream_inference_completions_cost`).

Six targeted probes per endpoint (all at temperature=0, `usage: {include: true}`):
  1. `plain_short`:      short prompt ("Reply with the single word OK.") -> baseline offset / hidden system prompt
  2. `plain_long`:       ~900-token plain-text prompt -> distinguishes flat offset vs. multiplicative tokenizer inflation
  3. `tool_1_auto`:      1 tool, `tool_choice: "auto"` -> tool-template prompt overhead
  4. `tool_1_required`:  same 1 tool, `tool_choice: "required"` -> catches hidden prompt-stuffing triggered by `required`
  5. `tool_10_auto`:     10 realistic agent tools, `tool_choice: "auto"` -> tests whether tool inflation scales per-tool
  6. `json_schema`:      `response_format: json_schema` (`strict: true`) -> hidden schema-stuffing dollar tax
  7. `completion_count`: "Count from 1 to 30 separated by single spaces, nothing else." -> completion-token billing honesty

Usage:
    python experiments/billing_inflation_audit.py --budget-usd 2.0
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

SHORT_PROMPT = "Reply with the single word OK."

# ~850-950 tokens of ordinary deterministic English prose (no code/special tokens).
LONG_PROMPT = (
    "Read the following short operational notes and reply with only the single word DONE.\n\n"
    + "\n".join(
        f"Note {i:02d}: The regional warehouse in sector {i % 7 + 1} completed its scheduled morning "
        f"inventory count of standard shipping cartons, pallet wraps, barcode labels, and thermal "
        f"printer rolls without reporting any missing units or delayed freight manifests."
        for i in range(1, 29)
    )
)

COUNT_PROMPT = "Count from 1 to 30 separated by single spaces, nothing else."

def _make_tool(idx: int) -> dict:
    return {
        "type": "function",
        "function": {
            "name": f"service_tool_{idx:02d}",
            "description": f"Query operational metric {idx} for a given region and date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "Region code such as us-east or eu-west."},
                    "limit": {"type": "integer", "description": "Maximum number of rows to return."},
                },
                "required": ["region"],
                "additionalProperties": False,
            },
        },
    }

ONE_TOOL = [_make_tool(1)]
TEN_TOOLS = [_make_tool(i) for i in range(1, 11)]

JSON_SCHEMA = {
    "name": "incident_report",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "severity": {"type": "string", "enum": ["P0", "P1", "P2"]},
            "service": {"type": "string"},
            "affected_users": {"type": "integer"},
            "resolved": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["severity", "service", "affected_users", "resolved", "tags"],
        "additionalProperties": False,
    },
}
JSON_PROMPT = (
    "Extract an incident report: Checkout API went down at 14:02 UTC affecting 4200 users; "
    "resolved in 12 min, severity P0, tags payments and redis."
)


def _call(model: str, tag: str, prompt: str, extra: dict, max_tokens: int = 80) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if "gpt-oss" in model:
        body["reasoning"] = {"effort": "low"}
    else:
        body["reasoning"] = {"enabled": False}
    body.update(extra)
    r = openrouter.call("/chat/completions", body, timeout=65)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(5)
        r = openrouter.call("/chat/completions", body, timeout=65)
    if "error" in r:
        return {"error": r["error"]}
    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    u = r.get("usage") if isinstance(r.get("usage"), dict) else {}
    cd = u.get("cost_details") if isinstance(u.get("cost_details"), dict) else {}
    ptd = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    ctd = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
    content = msg.get("content") or ""
    reasoning = openrouter.reasoning_of(msg) or ""
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "cached_tokens": ptd.get("cached_tokens"),
        "reasoning_tokens": ctd.get("reasoning_tokens"),
        "cost": u.get("cost"),
        "prompt_cost": cd.get("upstream_inference_prompt_cost"),
        "completion_cost": cd.get("upstream_inference_completions_cost"),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
        "content_preview": content[:80],
        "n_tool_calls": len(msg.get("tool_calls") or []),
        "finish_reason": ch.get("finish_reason"),
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    pricing = ep.get("pricing") or {}
    p_price = float(pricing.get("prompt") or 0)
    c_price = float(pricing.get("completion") or 0)
    supported = set(ep.get("supported_parameters") or [])

    out = {
        "tag": tag,
        "provider_name": ep.get("provider_name"),
        "quantization": ep.get("quantization"),
        "prompt_price_per_m": round(p_price * 1e6, 6),
        "completion_price_per_m": round(c_price * 1e6, 6),
        "supports_tools": "tools" in supported,
        "supports_structured": "structured_outputs" in supported or "response_format" in supported,
        "probes": {},
    }
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out

    plan = [
        ("plain_short", SHORT_PROMPT, {}, 16),
        ("plain_long", LONG_PROMPT, {}, 16),
        ("completion_count", COUNT_PROMPT, {}, 120),
    ]
    if out["supports_tools"]:
        plan.extend([
            ("tool_1_auto", SHORT_PROMPT, {"tools": ONE_TOOL, "tool_choice": "auto"}, 32),
            ("tool_1_required", SHORT_PROMPT, {"tools": ONE_TOOL, "tool_choice": "required"}, 48),
            ("tool_10_auto", SHORT_PROMPT, {"tools": TEN_TOOLS, "tool_choice": "auto"}, 32),
        ])
    if out["supports_structured"]:
        plan.append(
            ("json_schema", JSON_PROMPT, {"response_format": {"type": "json_schema", "json_schema": JSON_SCHEMA}}, 120)
        )

    for pname, prompt, extra, mt in plan:
        res = _call(model, tag, prompt, extra, max_tokens=mt)
        if "error" not in res:
            if p_price > 0 and isinstance(res.get("prompt_cost"), (int, float)):
                res["implied_billed_prompt_tokens"] = round(res["prompt_cost"] / p_price, 2)
            if c_price > 0 and isinstance(res.get("completion_cost"), (int, float)):
                res["implied_billed_completion_tokens"] = round(res["completion_cost"] / c_price, 2)
            c = res.get("cost")
            if isinstance(c, (int, float)):
                with spend_lock:
                    spend[0] += float(c)
        out["probes"][pname] = res
    return out


def summarize_model(model: str, rows: list[dict]) -> dict:
    probe_names = [
        "plain_short", "plain_long", "tool_1_auto", "tool_1_required",
        "tool_10_auto", "json_schema", "completion_count",
    ]
    medians = {}
    for pn in probe_names:
        vals = [
            r["probes"][pn]["prompt_tokens"]
            for r in rows
            if pn in r.get("probes", {}) and isinstance(r["probes"][pn].get("prompt_tokens"), int)
        ]
        if vals:
            medians[pn] = statistics.median(vals)
    comp_vals = [
        r["probes"]["completion_count"]["completion_tokens"]
        for r in rows
        if "completion_count" in r.get("probes", {})
        and isinstance(r["probes"]["completion_count"].get("completion_tokens"), int)
        and r["probes"]["completion_count"].get("content_len", 0) >= 60
    ]
    comp_med = statistics.median(comp_vals) if comp_vals else None

    outliers = []
    for r in rows:
        tag = r["tag"]
        for pn in probe_names:
            pr = r.get("probes", {}).get(pn) or {}
            pt = pr.get("prompt_tokens")
            med = medians.get(pn)
            if isinstance(pt, int) and med and med > 0:
                delta = pt - med
                ratio = pt / med
                # Flag any endpoint billing >= +25 extra tokens or >= 1.10x the peer median.
                if delta >= 25 or ratio >= 1.10:
                    outliers.append({
                        "model": model,
                        "tag": tag,
                        "probe": pn,
                        "prompt_tokens": pt,
                        "peer_median": med,
                        "delta_tokens": round(delta, 1),
                        "ratio_x": round(ratio, 2),
                        "implied_billed_tokens": pr.get("implied_billed_prompt_tokens"),
                        "prompt_cost_usd": pr.get("prompt_cost"),
                        "advertised_price_per_m": r["prompt_price_per_m"],
                        "effective_price_per_m": round(r["prompt_price_per_m"] * ratio, 4),
                    })
        # Also flag completion token overbilling on completion_count (>= +20 tokens & >= 1.25x median).
        cc = r.get("probes", {}).get("completion_count") or {}
        ct = cc.get("completion_tokens")
        if isinstance(ct, int) and comp_med and comp_med > 0 and cc.get("content_len", 0) >= 60:
            if (ct - comp_med) >= 20 and (ct / comp_med) >= 1.25:
                outliers.append({
                    "model": model,
                    "tag": tag,
                    "probe": "completion_count (completion_tokens)",
                    "completion_tokens": ct,
                    "peer_median": comp_med,
                    "delta_tokens": round(ct - comp_med, 1),
                    "ratio_x": round(ct / comp_med, 2),
                    "reasoning_tokens": cc.get("reasoning_tokens"),
                    "content_len": cc.get("content_len"),
                    "completion_cost_usd": cc.get("completion_cost"),
                })
    return {"prompt_medians": medians, "completion_count_median": comp_med, "outliers": outliers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "google/gemma-4-26b-a4b-it",
            "google/gemma-4-31b-it",
            "qwen/qwen3.8-27b",
            "qwen/qwen3.6-35b-a3b",
            "deepseek/deepseek-v4.1-flash",
            "minimax/minimax-m3",
            "meta-llama/llama-3.3-70b-instruct",
            "openai/gpt-oss-20b",
        ],
    )
    ap.add_argument("--budget-usd", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/billing_inflation_audit.json")
    a = ap.parse_args()

    spend = [0.0]
    spend_lock = threading.Lock()
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": {},
        "summaries": {},
        "all_outliers": [],
    }

    for model in a.models:
        try:
            eps = openrouter.endpoints(model)
        except Exception as e:
            print(f"SKIP {model}: {e}", flush=True)
            continue
        print(f"\n=== {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: probe_endpoint(model, ep, spend_lock, spend, a.budget_usd), eps))
        report["models"][model] = rows
        summ = summarize_model(model, rows)
        report["summaries"][model] = summ
        report["all_outliers"].extend(summ["outliers"])
        print(f"  medians={summ['prompt_medians']} comp_med={summ['completion_count_median']}", flush=True)
        for o in sorted(summ["outliers"], key=lambda x: -x["ratio_x"]):
            print(
                f"  OUTLIER {o['tag']:26s} [{o['probe']:15s}] "
                f"toks={o.get('prompt_tokens', o.get('completion_tokens'))} vs med={o['peer_median']} "
                f"(+{o['delta_tokens']}, {o['ratio_x']}x) "
                f"billed={o.get('implied_billed_tokens')} adv=${o.get('advertised_price_per_m')}/M -> eff=${o.get('effective_price_per_m')}/M",
                flush=True,
            )

    report["total_spend_usd"] = round(spend[0], 5)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path} (total spend: ${report['total_spend_usd']:.4f}, {len(report['all_outliers'])} outliers)", flush=True)


if __name__ == "__main__":
    main()
