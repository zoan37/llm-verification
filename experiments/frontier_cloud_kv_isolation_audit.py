"""Frontier Closed-Model Cloud KV-Cache Isolation & ZDR Matrix.

Audits 14 frontier closed-model endpoints across all 5 major labs on OpenRouter:
  - Anthropic Claude Haiku 5.5 across 5 clouds: `anthropic` (1P), `amazon-bedrock`,
    `google-vertex/global`, `azure/global`, `claude-on-aws` (with explicit `cache_control: ephemeral`)
  - OpenAI GPT-5-mini: `openai` (1P), `openai/flex`, `azure`
  - Google Gemini 3.5 Flash Lite: `google-ai-studio`, `google-ai-studio/flex`, `google-vertex/global`
  - xAI Grok 4.20: `xai`, `xai/zdr`
  - Mistral Small 2603: `mistral/zdr`, `mistral/us`, `mistral/eu`

Tests:
  1. Per-cloud tenant isolation with self-controls (Alice cold -> Bob distinct param -> Alice immediate repeat):
     - `baseline_same` (confirms caching is active)
     - `distinct_prompt_cache_key`
     - `distinct_user`
     - `cache_prompt_false`
  2. Cross-cloud & ZDR-vs-standard shared KV-cache isolation (fresh 64-bit nonces per pair):
     - `xai` <-> `xai/zdr`
     - `mistral/zdr` <-> `mistral/us` <-> `mistral/eu`
     - `openai` <-> `openai/flex` <-> `azure`
     - `google-ai-studio` <-> `google-vertex/global` & `google-ai-studio` <-> `google-ai-studio/flex`
     - `anthropic` <-> `claude-on-aws` <-> `amazon-bedrock` <-> `google-vertex/global` <-> `azure/global`

Usage:
    python experiments/frontier_cloud_kv_isolation_audit.py
"""
from __future__ import annotations

import datetime as dt
import json
import random
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

# (label, model, tag, use_anthropic_cache_control, disable_reasoning)
CLOUD_TARGETS = [
    ("anthropic 1P (haiku-5.5)", "anthropic/claude-haiku-5.5", "anthropic", True, False),
    ("bedrock (haiku-5.5)", "anthropic/claude-haiku-5.5", "amazon-bedrock", True, False),
    ("vertex (haiku-5.5)", "anthropic/claude-haiku-5.5", "google-vertex/global", True, False),
    ("azure (haiku-5.5)", "anthropic/claude-haiku-5.5", "azure/global", True, False),
    ("claude-on-aws (haiku-5.5)", "anthropic/claude-haiku-5.5", "claude-on-aws", True, False),
    ("openai 1P (gpt-5-mini)", "openai/gpt-5-mini", "openai", False, False),
    ("azure (gpt-5-mini)", "openai/gpt-5-mini", "azure", False, False),
    ("ai-studio (gemini-3.5-lite)", "google/gemini-3.5-flash-lite", "google-ai-studio", False, False),
    ("vertex (gemini-3.5-lite)", "google/gemini-3.5-flash-lite", "google-vertex/global", False, False),
    ("xai std (grok-4.20)", "x-ai/grok-4.20", "xai", False, False),
    ("xai ZDR (grok-4.20)", "x-ai/grok-4.20", "xai/zdr", False, False),
    ("mistral ZDR (small-2603)", "mistralai/mistral-small-2603", "mistral/zdr", False, False),
    ("mistral US (small-2603)", "mistralai/mistral-small-2603", "mistral/us", False, False),
    ("mistral EU (small-2603)", "mistralai/mistral-small-2603", "mistral/eu", False, False),
]

# Cross-cloud & ZDR-vs-standard pairs: (label, model, tag_a, tag_b, use_cc, disable_reasoning)
CROSS_PAIRS = [
    ("xai <-> xai/zdr", "x-ai/grok-4.20", "xai", "xai/zdr", False, False),
    ("mistral/us <-> mistral/zdr", "mistralai/mistral-small-2603", "mistral/us", "mistral/zdr", False, False),
    ("mistral/us <-> mistral/eu", "mistralai/mistral-small-2603", "mistral/us", "mistral/eu", False, False),
    ("openai <-> openai/flex (gpt-5-mini)", "openai/gpt-5-mini", "openai", "openai/flex", False, False),
    ("openai <-> azure (gpt-5-mini)", "openai/gpt-5-mini", "openai", "azure", False, False),
    ("ai-studio <-> ai-studio/flex", "google/gemini-3.5-flash-lite", "google-ai-studio", "google-ai-studio/flex", False, False),
    ("ai-studio <-> vertex (gemini)", "google/gemini-3.5-flash-lite", "google-ai-studio", "google-vertex/global", False, False),
    ("anthropic <-> claude-on-aws", "anthropic/claude-haiku-5.5", "anthropic", "claude-on-aws", True, False),
    ("anthropic <-> bedrock", "anthropic/claude-haiku-5.5", "anthropic", "amazon-bedrock", True, False),
    ("anthropic <-> vertex", "anthropic/claude-haiku-5.5", "anthropic", "google-vertex/global", True, False),
    ("anthropic <-> azure (haiku)", "anthropic/claude-haiku-5.5", "anthropic", "azure/global", True, False),
]


def _make_prompt(nonce: str, n_lines: int = 76) -> str:
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== FRONTIER-KV-AUDIT {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"r={i:03d} id={nonce} h={rng.getrandbits(32):08x} "
            f"n={rng.choice(words)}-{rng.randint(100,999)} v={rng.choice(words)}:{rng.randint(1000,9999)}"
        )
    return "\n".join(lines) + "\nReply with just OK."


def _call(model: str, tag: str, prompt: str, use_cc: bool, disable_reasoning: bool, extra: dict | None = None) -> dict:
    if use_cc:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}},
                ],
            }
        ]
    else:
        messages = [{"role": "user", "content": prompt}]

    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": 16,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if not model.startswith("openai/gpt-5"):
        body["temperature"] = 0.0
    if disable_reasoning:
        body["reasoning"] = {"enabled": False}
    if extra:
        body.update(extra)

    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=30)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        msg = str(r["error"].get("body") or r["error"].get("message") or "")[:140]
        return {"ok": False, "err": r["error"].get("status"), "msg": msg, "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    det = u.get("prompt_tokens_details") or {}
    c_read = int(det.get("cached_tokens") or 0)
    c_write = int(det.get("cache_write_tokens") or 0)
    return {
        "ok": True,
        "pt": pt,
        "cached": c_read,
        "cache_write": c_write,
        "pct": round(100.0 * c_read / max(1, pt), 1) if pt else 0.0,
        "ms": ms,
        "cost": float(u.get("cost") or 0.0),
    }


def _classify_mode(ra: dict, rb: dict, rc: dict | None) -> str:
    if not (ra.get("ok") and rb.get("ok")):
        return f"ERR({ra.get('err') or rb.get('err')})"
    if rb["cached"] >= 500 and ra["cached"] < 256:
        return "BLEEDS"
    if rb["cached"] < 256 and rc and rc.get("ok") and rc["cached"] >= 500:
        return "ISOLATED_VERIFIED"
    if rb["cached"] < 256 and (not rc or rc.get("cached", 0) < 256):
        return "NO_HIT"
    return "UNCLEAR"


def main() -> None:
    u0 = openrouter.usage_usd()
    total_cost = 0.0

    print(f"=== 1. Frontier Closed-Model Cloud Isolation Matrix ({len(CLOUD_TARGETS)} endpoints) ===")
    cloud_rows = []
    for label, model, tag, use_cc, dis_r in CLOUD_TARGETS:
        row: dict = {"label": label, "model": model, "tag": tag, "use_cache_control": use_cc, "modes": {}}

        # Mode 0: baseline_same (Alice -> Alice)
        p0 = _make_prompt(secrets.token_hex(8), 76)
        r0a = _call(model, tag, p0, use_cc, dis_r)
        time.sleep(0.6)
        r0b = _call(model, tag, p0, use_cc, dis_r)
        total_cost += r0a["cost"] + r0b["cost"]
        cache_active = bool(r0a.get("ok") and r0b.get("ok") and r0b["cached"] >= 500)
        row["baseline"] = {"a": r0a, "b": r0b, "cache_active": cache_active}

        if not r0a.get("ok"):
            print(f"  {label:30s} | ERR({r0a.get('err')}): {r0a.get('msg')}")
            cloud_rows.append(row)
            continue

        # Run 3 isolation modes with immediate Alice self-control on distinct_pck and distinct_user!
        modes = [
            ("distinct_pck", {"prompt_cache_key": "tenant-a-111"}, {"prompt_cache_key": "tenant-b-222"}, True),
            ("distinct_user", {"user": "tenant-a-user"}, {"user": "tenant-b-user"}, True),
            ("cache_prompt_false", {"cache_prompt": False}, {"cache_prompt": False}, False),
        ]
        parts = [f"base={r0b.get('cached')}/{r0b.get('pt')}"]
        for mname, ex_a, ex_b, do_self_ctrl in modes:
            pm = _make_prompt(secrets.token_hex(8), 76)
            ra = _call(model, tag, pm, use_cc, dis_r, extra=ex_a)
            time.sleep(0.6)
            rb = _call(model, tag, pm, use_cc, dis_r, extra=ex_b)
            rc = None
            if do_self_ctrl and ra.get("ok") and rb.get("ok") and rb["cached"] < 256:
                time.sleep(0.5)
                rc = _call(model, tag, pm, use_cc, dis_r, extra=ex_a)
            total_cost += ra["cost"] + rb["cost"] + (rc["cost"] if rc else 0.0)
            status = _classify_mode(ra, rb, rc)
            row["modes"][mname] = {"a": ra, "b": rb, "a_ctrl": rc, "status": status}
            short = {"distinct_pck": "pck", "distinct_user": "user", "cache_prompt_false": "cp_false"}[mname]
            ctrl_s = f"/ctrl={rc.get('cached')}" if rc else ""
            parts.append(f"{short}={status}({rb.get('cached')}{ctrl_s})")
            time.sleep(0.3)

        print(f"  {label:30s} | " + " | ".join(parts))
        cloud_rows.append(row)

    print(f"\n=== 2. Cross-Cloud & ZDR-vs-Standard KV Isolation Checks ({len(CROSS_PAIRS)} pairs) ===")
    pair_rows = []
    for plabel, model, tag_a, tag_b, use_cc, dis_r in CROSS_PAIRS:
        # Forward: A -> B -> A_self
        pf = _make_prompt(secrets.token_hex(8), 76)
        ra = _call(model, tag_a, pf, use_cc, dis_r)
        time.sleep(0.6)
        rb = _call(model, tag_b, pf, use_cc, dis_r)
        time.sleep(0.5)
        ra_self = _call(model, tag_a, pf, use_cc, dis_r)
        total_cost += ra["cost"] + rb["cost"] + ra_self["cost"]
        fwd_bleed = bool(ra.get("ok") and rb.get("ok") and rb["cached"] >= 500 and ra["cached"] < 256)

        # Reverse only if forward bled (or always for ZDR pairs!)
        rev = None
        if fwd_bleed or "zdr" in plabel.lower() or "flex" in plabel.lower():
            pr = _make_prompt(secrets.token_hex(8), 76)
            rb2 = _call(model, tag_b, pr, use_cc, dis_r)
            time.sleep(0.6)
            ra2 = _call(model, tag_a, pr, use_cc, dis_r)
            total_cost += rb2["cost"] + ra2["cost"]
            rev_bleed = bool(rb2.get("ok") and ra2.get("ok") and ra2["cached"] >= 500 and rb2["cached"] < 256)
            rev = {"b1": rb2, "a_cross": ra2, "bleed": rev_bleed}

        verdict = "SHARED_KV_POOL!" if (fwd_bleed or (rev and rev["bleed"])) else (
            "ISOLATED" if (ra.get("ok") and rb.get("ok") and ra_self.get("ok")) else "ERR"
        )
        rev_s = f" | rev={rev['a_cross'].get('cached')}/{rev['a_cross'].get('pt')}({'BLEED' if rev['bleed'] else '0'})" if rev else ""
        print(
            f"  {plabel:36s} | fwd={rb.get('cached')}/{rb.get('pt')} (a_self={ra_self.get('cached')}){rev_s} => {verdict}"
        )
        pair_rows.append({
            "label": plabel,
            "model": model,
            "tag_a": tag_a,
            "tag_b": tag_b,
            "fwd": {"a1": ra, "b_cross": rb, "a_self": ra_self, "bleed": fwd_bleed},
            "rev": rev,
            "verdict": verdict,
        })
        time.sleep(0.3)

    u1 = openrouter.usage_usd()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reported_cost_usd": round(total_cost, 5),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "cloud_isolation": cloud_rows,
        "cross_cloud_pairs": pair_rows,
    }
    out_path = Path(__file__).resolve().parent / "results" / "frontier_cloud_kv_isolation_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name} (cost=${total_cost:.4f}, OR delta=${(u1-u0) if (u0 and u1) else 0:.4f})")


if __name__ == "__main__":
    main()
