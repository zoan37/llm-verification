"""All-OpenRouter Explicit `*/zdr` vs. Standard Endpoint KV-Cache Isolation Audit.

Follows up on our discovery that `xai/zdr` <-> `xai` on `x-ai/grok-4.20` bidirectionally
share the exact same KV-cache pool (`96.9%` / `99.1%` bleed), testing EVERY other explicit
`*/zdr` vs. standard/priority twin across OpenRouter:
  - `x-ai/grok-4.20`: `xai/zdr` <-> `xai`, `xai/zdr/priority` <-> `xai/priority`, `xai/zdr` <-> `xai/zdr/priority`
  - `x-ai/grok-4.6`: `xai/zdr` <-> `xai`
  - `x-ai/grok-4.7`: `xai/zdr` <-> `xai`
  - `mistralai/mistral-large-4-0`: `mistral/zdr` <-> `mistral/eu`
  - `z-ai/glm-5.3`: `mistral/zdr` <-> `mistral/nvfp4/eu`

Usage:
    python experiments/all_zdr_vs_standard_kv_audit.py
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

PAIRS = [
    ("grok-4.20: xai/zdr <-> xai", "x-ai/grok-4.20", "xai/zdr", "xai"),
    ("grok-4.20: xai/zdr/prio <-> xai/prio", "x-ai/grok-4.20", "xai/zdr/priority", "xai/priority"),
    ("grok-4.20: xai/zdr <-> xai/zdr/prio", "x-ai/grok-4.20", "xai/zdr", "xai/zdr/priority"),
    ("grok-4.6: xai/zdr <-> xai", "x-ai/grok-4.6", "xai/zdr", "xai"),
    ("grok-4.7: xai/zdr <-> xai", "x-ai/grok-4.7", "xai/zdr", "xai"),
    ("mistral-large-4: mistral/zdr <-> eu", "mistralai/mistral-large-4-0", "mistral/zdr", "mistral/eu"),
    ("glm-5.3: mistral/zdr <-> nvfp4/eu", "z-ai/glm-5.3", "mistral/zdr", "mistral/nvfp4/eu"),
]


def _make_prompt(nonce: str, n_lines: int = 74) -> str:
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== ZDR-TWIN-AUDIT {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"r={i:03d} id={nonce} h={rng.getrandbits(32):08x} "
            f"n={rng.choice(words)}-{rng.randint(100,999)} v={rng.choice(words)}:{rng.randint(1000,9999)}"
        )
    return "\n".join(lines) + "\nReply OK."


def _call(model: str, tag: str, prompt: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 16,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=30)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        return {"ok": False, "err": r["error"].get("status"), "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    c = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {"ok": True, "pt": pt, "cached": c, "pct": round(100.0 * c / max(1, pt), 1) if pt else 0.0, "ms": ms, "cost": float(u.get("cost") or 0.0)}


def main() -> None:
    u0 = openrouter.usage_usd()
    total_cost = 0.0
    rows = []
    print(f"=== All-OpenRouter Explicit */zdr vs. Standard KV Isolation Audit ({len(PAIRS)} pairs) ===")
    for label, model, tag_a, tag_b in PAIRS:
        # Forward: ZDR (A) -> non-ZDR (B) -> ZDR self-control (A)
        pf = _make_prompt(secrets.token_hex(8), 74)
        ra = _call(model, tag_a, pf); time.sleep(0.8)
        rb = _call(model, tag_b, pf); time.sleep(0.6)
        ra_self = _call(model, tag_a, pf)
        total_cost += ra["cost"] + rb["cost"] + ra_self["cost"]
        fwd_delta = rb.get("cached", 0) - ra.get("cached", 0)
        fwd_bleed = bool(ra.get("ok") and rb.get("ok") and fwd_delta >= 1000)

        # Reverse: non-ZDR (B) -> ZDR (A)
        pr = _make_prompt(secrets.token_hex(8), 74)
        rb2 = _call(model, tag_b, pr); time.sleep(0.8)
        ra2 = _call(model, tag_a, pr)
        total_cost += rb2["cost"] + ra2["cost"]
        rev_delta = ra2.get("cached", 0) - rb2.get("cached", 0)
        rev_bleed = bool(rb2.get("ok") and ra2.get("ok") and rev_delta >= 1000)

        verdict = "SHARED_KV_POOL!" if (fwd_bleed or rev_bleed) else (
            "ISOLATED" if (ra.get("ok") and rb.get("ok")) else f"ERR({ra.get('err') or rb.get('err')})"
        )
        print(
            f"  {label:38s} | fwd={rb.get('cached')}/{rb.get('pt')} ({rb.get('pct')}%, self={ra_self.get('cached')}) | "
            f"rev={ra2.get('cached')}/{ra2.get('pt')} ({ra2.get('pct')}%) => {verdict}"
        )
        rows.append({
            "label": label,
            "model": model,
            "tag_a": tag_a,
            "tag_b": tag_b,
            "fwd": {"a1": ra, "b_cross": rb, "a_self": ra_self, "bleed": fwd_bleed},
            "rev": {"b1": rb2, "a_cross": ra2, "bleed": rev_bleed},
            "verdict": verdict,
        })
        time.sleep(0.3)

    u1 = openrouter.usage_usd()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reported_cost_usd": round(total_cost, 5),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "pairs": rows,
    }
    out_path = Path(__file__).resolve().parent / "results" / "all_zdr_vs_standard_kv_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name} (cost=${total_cost:.4f}, OR delta=${(u1-u0) if (u0 and u1) else 0:.4f})")


if __name__ == "__main__":
    main()
