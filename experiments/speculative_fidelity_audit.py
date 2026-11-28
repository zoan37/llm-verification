"""Is Speculative Decoding / MTP Lossy in the Wild?

Tests every endpoint of Qwen3.6-35B-A3B, DeepSeek V4.1 Flash, and Kimi K3 with:
  1. `logprobs: true, top_logprobs: 5, temperature: 0` on two prompts (open prose + predictable repetition):
     measures `own_mismatch_rate` (fraction of emitted tokens where emitted != own top-1 logprob),
     `mean_own_regret`, and `max_own_regret`.
  2. 3-run `temperature: 0` self-determinism on BOTH unpredictable and predictable prompts
     (to check if high-acceptance MTP bursts correlate with non-determinism or token flips).
  3. Cross-joins against `experiments/results/speculative_burst_probe.json` to compare
     speculative ON (and draft depth k) vs. speculative OFF hosts of the exact same weights.

Usage:
    python experiments/speculative_fidelity_audit.py --budget-usd 0.45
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

PROMPT_PROSE = (
    "Explain in one concise paragraph why coastal fog forms when warm humid air moves over a cold ocean current, "
    "and why it often burns off by midday."
)
PROMPT_REPEAT = (
    "Output the exact line 'alpha beta gamma delta epsilon zeta' numbered 1 through 14, "
    "one per line, with no extra commentary."
)


def shared_prefix_frac(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return round(i / max(len(a), len(b)), 4)


def _call_lp(model: str, tag: str, prompt: str, max_tokens: int = 120, want_lp: bool = True) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "usage": {"include": True},
        "reasoning": {"enabled": False},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if want_lp:
        body["logprobs"] = True
        body["top_logprobs"] = 5
    r = openrouter.call("/chat/completions", body, timeout=60)
    if "error" in r and want_lp and r["error"].get("status") in (400, 404, 422):
        # Retry without logprobs so we still measure determinism
        body.pop("logprobs", None)
        body.pop("top_logprobs", None)
        r = openrouter.call("/chat/completions", body, timeout=60)
    if "error" in r and r["error"].get("status") == 429:
        time.sleep(4)
        r = openrouter.call("/chat/completions", body, timeout=60)
    if "error" in r:
        return {"error": r["error"]}

    ch = openrouter.first_choice(r)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    content = msg.get("content") or ""
    u = r.get("usage") or {}

    lp_info = None
    lp_obj = ch.get("logprobs")
    lp_content = lp_obj.get("content") if isinstance(lp_obj, dict) else None
    if isinstance(lp_content, list) and lp_content:
        n_tok = 0
        mismatches = 0
        severe = 0
        regrets = []
        examples = []
        for tok in lp_content:
            if not isinstance(tok, dict):
                continue
            emitted = tok.get("token")
            em_lp = tok.get("logprob")
            tops = tok.get("top_logprobs")
            if not isinstance(em_lp, (int, float)) or not isinstance(tops, list) or not tops:
                continue
            valid_tops = [t for t in tops if isinstance(t, dict) and isinstance(t.get("logprob"), (int, float))]
            if not valid_tops:
                continue
            best = max(valid_tops, key=lambda t: t["logprob"])
            n_tok += 1
            gap = max(0.0, float(best["logprob"]) - float(em_lp))
            regrets.append(gap)
            # Only count mismatch if token differs AND gap > 1e-3 (avoid float tie noise)
            if best.get("token") != emitted and gap > 1e-3:
                mismatches += 1
                if gap >= 0.5:
                    severe += 1
                if len(examples) < 5:
                    examples.append({
                        "emitted": emitted,
                        "em_lp": round(float(em_lp), 3),
                        "top1": best.get("token"),
                        "top1_lp": round(float(best["logprob"]), 3),
                        "gap": round(gap, 3),
                    })
        if n_tok > 0:
            lp_info = {
                "n_tokens": n_tok,
                "own_mismatches": mismatches,
                "own_mismatch_pct": round(100.0 * mismatches / n_tok, 2),
                "severe_ge_0_5": severe,
                "mean_own_regret": round(statistics.mean(regrets), 5),
                "max_own_regret": round(max(regrets), 4),
                "examples": examples,
            }

    return {
        "content": content,
        "completion_tokens": u.get("completion_tokens"),
        "cost": u.get("cost"),
        "lp": lp_info,
    }


def probe_endpoint(model: str, ep: dict, spec_map: dict, spend_lock: threading.Lock, spend: list[float], budget: float) -> dict:
    tag = openrouter.endpoint_tag(ep)
    supported = set(ep.get("supported_parameters") or [])
    want_lp = "logprobs" in supported or "top_logprobs" in supported
    out = {
        "tag": tag,
        "quantization": ep.get("quantization"),
        "advertises_logprobs": want_lp,
        "spec_meta": spec_map.get(tag),
    }
    with spend_lock:
        if spend[0] >= budget:
            out["skipped"] = "budget reached"
            return out

    # 3 runs of prose (first with logprobs if supported), 2 runs of repeat (first with logprobs)
    p1 = _call_lp(model, tag, PROMPT_PROSE, 120, want_lp=want_lp)
    p2 = _call_lp(model, tag, PROMPT_PROSE, 120, want_lp=False) if "error" not in p1 else p1
    p3 = _call_lp(model, tag, PROMPT_PROSE, 120, want_lp=False) if "error" not in p2 else p2
    r1 = _call_lp(model, tag, PROMPT_REPEAT, 110, want_lp=want_lp) if "error" not in p1 else p1
    r2 = _call_lp(model, tag, PROMPT_REPEAT, 110, want_lp=False) if "error" not in r1 else r1

    for res in (p1, p2, p3, r1, r2):
        c = res.get("cost")
        if isinstance(c, (int, float)):
            with spend_lock:
                spend[0] += float(c)

    if "error" in p1:
        out["error"] = p1["error"]
        return out

    prose_texts = [x.get("content", "") for x in (p1, p2, p3) if "error" not in x]
    rep_texts = [x.get("content", "") for x in (r1, r2) if "error" not in x]

    prose_det = None
    if len(prose_texts) >= 2:
        pairs = [shared_prefix_frac(prose_texts[i], prose_texts[j]) for i in range(len(prose_texts)) for j in range(i + 1, len(prose_texts))]
        prose_det = round(statistics.mean(pairs), 4)
    rep_det = shared_prefix_frac(rep_texts[0], rep_texts[1]) if len(rep_texts) == 2 else None

    out["prose_lp"] = p1.get("lp")
    out["repeat_lp"] = r1.get("lp") if "error" not in r1 else None
    out["prose_self_prefix"] = prose_det
    out["prose_exact_3_3"] = len(prose_texts) == 3 and len(set(prose_texts)) == 1
    out["repeat_self_prefix"] = rep_det
    out["repeat_exact_2_2"] = len(rep_texts) == 2 and rep_texts[0] == rep_texts[1]
    out["prose_preview"] = (p1.get("content") or "")[:100]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen/qwen3.6-35b-a3b", "deepseek/deepseek-v4.1-flash", "moonshotai/kimi-k3"])
    ap.add_argument("--budget-usd", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/results/speculative_fidelity_audit.json")
    a = ap.parse_args()

    # Load prior speculative map if available
    spec_path = Path("experiments/results/speculative_burst_probe.json")
    spec_by_model: dict[str, dict] = {}
    if spec_path.exists():
        sp = json.loads(spec_path.read_text())
        for m, rows in (sp.get("models") or {}).items():
            spec_by_model[m] = {}
            for r in rows:
                s = r.get("summary")
                if s:
                    p2 = (r.get("probes") or {}).get("pred_2") or {}
                    u2 = (r.get("probes") or {}).get("unpred_2") or {}
                    p_tpc = round((p2.get("completion_tokens") or 180) / max(p2.get("n_chunks") or 1, 1), 2)
                    u_tpc = round((u2.get("completion_tokens") or 160) / max(u2.get("n_chunks") or 1, 1), 2)
                    spec_by_model[m][r["tag"]] = {
                        "warm_speedup_x": s.get("warm_speedup_x"),
                        "p_chunks": p2.get("n_chunks"),
                        "p_tpc": p_tpc,
                        "u_tpc": u_tpc,
                        "likely_spec": s.get("likely_speculative") or (p_tpc >= 2.5 and p_tpc / max(u_tpc, 0.1) >= 1.3),
                    }

    spend = [0.0]
    spend_lock = threading.Lock()
    report = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}

    for model in a.models:
        eps = openrouter.endpoints(model)
        print(f"\n=== {model} ({len(eps)} endpoints) ===", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(lambda ep: probe_endpoint(model, ep, spec_by_model.get(model, {}), spend_lock, spend, a.budget_usd), eps))
        report["models"][model] = rows
        for r in rows:
            if "error" in r or "skipped" in r:
                continue
            sm = r.get("spec_meta") or {}
            st = "SPEC" if sm.get("likely_spec") else ("OFF " if sm else "—   ")
            plp = r.get("prose_lp")
            rlp = r.get("repeat_lp")
            lp_s = f"prose_mm={plp['own_mismatch_pct']:5.2f}%(reg={plp['mean_own_regret']:.4f})" if plp else "no-lp"
            rlp_s = f"rep_mm={rlp['own_mismatch_pct']:5.2f}%" if rlp else ""
            print(
                f"  {r['tag']:26s} [{st} spd={str(sm.get('warm_speedup_x','—')):>5s} t/c={str(sm.get('p_tpc','—')):>4s}] "
                f"det_prose={str(r['prose_self_prefix']):>6s} det_rep={str(r['repeat_self_prefix']):>6s} | {lp_s} {rlp_s}",
                flush=True,
            )

    report["total_spend_usd"] = round(spend[0], 5)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} (total spend: ${report['total_spend_usd']:.4f})", flush=True)


if __name__ == "__main__":
    main()
