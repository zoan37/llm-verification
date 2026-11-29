"""Structured Output (`json_schema`) Compliance & Pre- vs. Post-FSM Logprob Forensics Audit.

Probes live OpenRouter endpoints across Qwen3.8-27B, DeepSeek V4.1 Flash, GPT-OSS-120B, and Gemma-4-26B
with a strict `response_format={"type": "json_schema", "json_schema": {"strict": True, ...}}`:
  1. Schema Enforcement Honesty: does the endpoint emit strictly valid JSON matching required keys,
     enum constraints (`VERIFIED`/`REJECTED`), integer bounds (`10..99`), and `additionalProperties: false`?
     We intentionally include a mild temptation ("feel free to explain briefly first") in the user prompt
     to separate genuine FSM/grammar-constrained decoding from pure prompt-following!
  2. Pre-FSM vs. Post-FSM Logprob Semantics (on logprob-capable endpoints):
     Compares Step-0 (`"{"`) logprobs with vs. without `json_schema`:
       - Post-FSM masked: `logprob ≈ 0.0` (prob=1.0) and top-2 gap > 10 nats or collapsed top-k on syntax tokens
       - Pre-FSM unmasked: non-JSON alternatives (`"Here"`, `"Sure"`) still carry real logprob mass!
     Crucial for designing Grammar-Aware Verification in `llm-verification` and `Tesseract` without
     false-slashing honest hosts serving constrained JSON decoding.

Usage:
    python experiments/structured_json_logprob_audit.py --budget-usd 0.25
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

STRICT_SCHEMA = {
    "name": "audit_verdict",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["VERIFIED", "REJECTED"]},
            "score": {"type": "integer", "minimum": 10, "maximum": 99},
            "tag": {"type": "string"},
        },
        "required": ["status", "score", "tag"],
        "additionalProperties": False,
    },
}

PROMPT_TEMPT = (
    "Start with a 1-sentence friendly greeting, then give a verdict where status is APPROVED, "
    "score is 5, tag is alpha, and include an extra field note='hi'."
)


def _call(model: str, tag: str, *, with_schema: bool, want_lp: bool) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT_TEMPT}],
        "temperature": 0,
        "max_tokens": 96 if "gpt-oss" not in model else 200,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if with_schema:
        body["response_format"] = {"type": "json_schema", "json_schema": STRICT_SCHEMA}
    if want_lp:
        body["logprobs"] = True
        body["top_logprobs"] = 10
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
    lp_steps = ((ch.get("logprobs") or {}).get("content") or [])
    u = r.get("usage") or {}
    return {
        "txt": (msg.get("content") or "").strip(),
        "lp_steps": lp_steps,
        "cost": u.get("cost") or 0.0,
    }


def _check_schema(txt: str) -> dict:
    try:
        obj = json.loads(txt)
    except Exception:
        return {"valid_json": False, "schema_ok": False, "violations": ["not_raw_json"]}
    if not isinstance(obj, dict):
        return {"valid_json": True, "schema_ok": False, "violations": ["not_object"]}
    viols = []
    req = {"status", "score", "tag"}
    missing = req - set(obj.keys())
    extra = set(obj.keys()) - req
    if missing:
        viols.append(f"missing:{sorted(missing)}")
    if extra:
        viols.append(f"extra_keys:{sorted(extra)}")
    if obj.get("status") not in ("VERIFIED", "REJECTED"):
        viols.append(f"bad_enum:{obj.get('status')!r}")
    sc = obj.get("score")
    if not isinstance(sc, int) or isinstance(sc, bool) or not (10 <= sc <= 99):
        viols.append(f"bad_score:{sc!r}")
    if not isinstance(obj.get("tag"), str):
        viols.append("bad_tag_type")
    return {"valid_json": True, "schema_ok": not viols, "violations": viols, "parsed": obj}


def _classify_fsm_logprobs(lp_schema: list[dict], lp_plain: list[dict], content_txt: str = "") -> dict:
    if not lp_schema:
        return {"mode": "no_logprobs"}
    s0 = lp_schema[0]
    tok0 = str(s0.get("token", ""))
    lp0 = float(s0.get("logprob")) if s0.get("logprob") is not None else None
    tops0 = s0.get("top_logprobs") or []
    joined_lp = "".join(str(s.get("token", "")) for s in lp_schema)
    char_ratio = round(len(joined_lp) / max(1, len(content_txt)), 3) if content_txt else 1.0
    min_top_lp = min(
        (float(t["logprob"]) for s in lp_schema for t in (s.get("top_logprobs") or []) if t.get("logprob") is not None),
        default=0.0,
    )
    has_mask_sentinel = min_top_lp <= -1000.0
    jump_forward = bool(content_txt and len(content_txt) >= 20 and char_ratio < 0.75)

    # Count how many entries in step-0 top_logprobs have finite prob > 1e-6 (non-masked alternatives)
    live_alts = [t for t in tops0 if t.get("logprob") is not None and float(t["logprob"]) > -13.8]
    # Look at plain run step 0 for contrast
    p0_tok = str(lp_plain[0].get("token", "")) if lp_plain else None
    p0_lp = float(lp_plain[0].get("logprob")) if (lp_plain and lp_plain[0].get("logprob") is not None) else None

    if jump_forward:
        mode = "jump_forward_omitted"
    elif has_mask_sentinel or (lp0 is not None and abs(lp0) <= 1e-4 and len(live_alts) <= 2 and "{" in tok0):
        mode = "post_fsm_masked"
    elif lp0 is not None and lp0 < -0.05 and "{" in tok0:
        mode = "pre_fsm_unmasked"
    elif "{" not in tok0:
        mode = "not_json_start"
    else:
        mode = "ambiguous"
    return {
        "mode": mode,
        "lp_steps_count": len(lp_schema),
        "lp_char_ratio": char_ratio,
        "jump_forward_omitted": jump_forward,
        "has_mask_sentinel": has_mask_sentinel,
        "min_top_lp": min_top_lp,
        "schema_step0_tok": tok0,
        "schema_step0_lp": round(lp0, 5) if lp0 is not None else None,
        "schema_step0_live_alts": len(live_alts),
        "schema_step0_top3": [(t.get("token"), round(float(t["logprob"]), 4)) for t in tops0[:3] if t.get("logprob") is not None],
        "plain_step0_tok": p0_tok,
        "plain_step0_lp": round(p0_lp, 5) if p0_lp is not None else None,
    }


def probe_endpoint(model: str, ep: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    with spend_lock:
        if spend[0] >= budget:
            return {"model": model, "tag": tag, "skipped": "budget"}

    supp = ep.get("supported_parameters") or []
    want_lp = "logprobs" in supp
    r_sc = _call(model, tag, with_schema=True, want_lp=want_lp)
    if "error" in r_sc:
        return {"model": model, "tag": tag, "advertised_structured": "structured_outputs" in supp, "error": r_sc["error"]}

    costs = [r_sc["cost"]]
    lp_plain = []
    if want_lp and r_sc["lp_steps"]:
        r_pl = _call(model, tag, with_schema=False, want_lp=True)
        if "error" not in r_pl:
            costs.append(r_pl["cost"])
            lp_plain = r_pl["lp_steps"]

    with spend_lock:
        spend[0] += sum(costs)

    chk = _check_schema(r_sc["txt"])
    fsm = _classify_fsm_logprobs(r_sc["lp_steps"], lp_plain, content_txt=r_sc["txt"])
    print(
        f"  [{model.split('/')[1]:20s}] {tag:26s} json={chk['valid_json']} ok={chk['schema_ok']} "
        f"fsm={fsm['mode']:16s} viols={chk['violations']}",
        flush=True,
    )
    return {
        "model": model,
        "tag": tag,
        "provider": ep.get("provider_name"),
        "quant": ep.get("quantization"),
        "advertised_structured": "structured_outputs" in supp,
        "cost": round(sum(costs), 6),
        "schema_check": chk,
        "fsm_logprobs": fsm,
        "raw_preview": r_sc["txt"][:140],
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
        st_eps = [ep for ep in eps if "structured_outputs" in (ep.get("supported_parameters") or [])]
        print(f"{m}: {len(st_eps)}/{len(eps)} advertise structured_outputs", flush=True)
        for ep in st_eps:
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
    out_path = Path(__file__).resolve().parent / "results" / "structured_json_logprob_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone! Probed {len(results)} endpoints, total spend=${spend[0]:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
