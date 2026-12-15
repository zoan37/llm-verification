#!/usr/bin/env python3
"""Suite 121 (Wave 5 Pre-X Live Re-Check Scorer): Score fresh 12-route live OpenRouter replies
on 4x H200 NVL (unmodified 510 GB 1214) AND evaluate zero-referee greedy self-consistency
(Flywheel #11) and thinking-mode repeat determinism across all 12 endpoints."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def _top20(lp_dict: Any) -> Dict[int, float]:
    if not lp_dict:
        return {}
    out: Dict[int, float] = {}
    for k, v in lp_dict.items():
        val = float(v.logprob) if hasattr(v, "logprob") else float(v)
        if math.isfinite(val) and val > -100.0:
            out[int(k)] = val
    return out


def _greedy_self_consistency(lp_content: List[Dict[str, Any]], tie_tol: float = 1e-4) -> Dict[str, Any]:
    n_valid = 0
    n_mm = 0
    self_regs: List[float] = []
    for step in lp_content or []:
        if not isinstance(step, dict):
            continue
        chosen_tok = step.get("token")
        chosen_lp = step.get("logprob")
        top_lps = step.get("top_logprobs") or []
        if chosen_tok is None or chosen_lp is None or not top_lps:
            continue
        try:
            clp = float(chosen_lp)
            if not math.isfinite(clp) or clp <= -100.0:
                continue
            valid_tops = [
                (str(t.get("token", "")), float(t["logprob"]))
                for t in top_lps
                if isinstance(t, dict) and t.get("logprob") is not None and math.isfinite(float(t["logprob"])) and float(t["logprob"]) > -100.0
            ]
            if not valid_tops:
                continue
        except Exception:
            continue
        top1_tok, top1_lp = max(valid_tops, key=lambda kv: kv[1])
        sr = max(0.0, top1_lp - clp)
        n_valid += 1
        if str(chosen_tok) != top1_tok and sr > tie_tol:
            n_mm += 1
        self_regs.append(sr)
    return {
        "n_steps": n_valid,
        "n_mismatches": n_mm,
        "mismatch_rate": round(n_mm / max(1, n_valid), 4) if n_valid else None,
        "mean_self_regret": round(float(np.mean(self_regs)), 5) if self_regs else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    raw = json.loads(Path(args.raw).read_text())
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Prepare exact prompt + completion token IDs for every ok record
    sc_records: List[Dict[str, Any]] = []
    for rec in raw["records"]:
        if not rec.get("ok"):
            continue
        think = bool(rec.get("think"))
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": rec["prompt_text"]}],
            tokenize=False,
            add_generation_prompt=True,
            thinking=think,
        )
        p_ids = tok.encode(p_str, add_special_tokens=False)
        if think:
            rs = (rec.get("reasoning") or "").strip()
            ct = rec.get("content") or ""
            comp_str = f"{rs}</think>{ct}" if rs else ct
        else:
            comp_str = rec.get("content") or ""
        g_ids = tok.encode(comp_str, add_special_tokens=False)
        if len(g_ids) < 4:
            continue
        sc_records.append({
            **rec,
            "prompt_ids": p_ids,
            "gen_ids": g_ids[:200],
            "greedy_self_check": _greedy_self_consistency(rec.get("logprobs_content") or []),
        })

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
    )
    print(f"[Wave 5 Score] Loaded 1214 on {args.tp}x H200 in {time.time()-t0:.1f}s | scoring {len(sc_records)} replies", flush=True)

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in sc_records]
    sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)

    by_route: Dict[str, Dict[str, Any]] = {}
    for route in raw["routes"]:
        by_route[route] = {
            "ok_count": sum(1 for x in raw["records"] if x["route"] == route and x.get("ok")),
            "total_count": sum(1 for x in raw["records"] if x["route"] == route),
            "nothink_regs": [],
            "engram_regs": [],
            "think_regs": [],
            "nt_ag1": [],
            "th_ag1": [],
            "self_mm_nt": [],
            "self_sr_nt": [],
            "self_mm_th": [],
            "think_texts": {},
            "lats": [x["lat_s"] for x in raw["records"] if x["route"] == route and x.get("ok")],
        }

    for r, so in zip(sc_records, sc_outs):
        plen = len(r["prompt_ids"])
        gids = r["gen_ids"]
        ref_plps = so.prompt_logprobs or []
        regs = []
        ag1s = []
        for j, tid in enumerate(gids):
            pos = plen + j
            if pos >= len(ref_plps) or ref_plps[pos] is None:
                continue
            rmap = _top20(ref_plps[pos])
            if not rmap:
                continue
            top1_tid, top1_lp = max(rmap.items(), key=lambda kv: kv[1])
            tok_lp = rmap.get(tid, min(rmap.values()) - 1.0)
            regs.append(max(0.0, top1_lp - tok_lp))
            ag1s.append(1 if tid == top1_tid else 0)
        if not regs:
            continue
        rb = by_route[r["route"]]
        gsc = r["greedy_self_check"]
        if r["think"]:
            rb["think_regs"].extend(regs)
            rb["th_ag1"].extend(ag1s)
            if gsc.get("mismatch_rate") is not None:
                rb["self_mm_th"].append(gsc["mismatch_rate"])
            rb["think_texts"][r["prompt_id"]] = (r.get("reasoning") or "") + "||" + (r.get("content") or "")
        else:
            rb["nothink_regs"].extend(regs)
            rb["nt_ag1"].extend(ag1s)
            if r["cat"] == "engram":
                rb["engram_regs"].extend(regs)
            if gsc.get("mismatch_rate") is not None:
                rb["self_mm_nt"].append(gsc["mismatch_rate"])
                rb["self_sr_nt"].append(gsc["mean_self_regret"])

    summary: Dict[str, Any] = {}
    for route, rb in by_route.items():
        ta = rb["think_texts"].get("th_1a", "").strip()
        tb = rb["think_texts"].get("th_1b", "").strip()
        th_rep_exact = (ta == tb) and bool(ta) if (ta or tb) else None
        summary[route] = {
            "ok": f"{rb['ok_count']}/{rb['total_count']}",
            "median_lat_s": round(float(np.median(rb["lats"])), 2) if rb["lats"] else None,
            "nothink_mean_regret": round(float(np.mean(rb["nothink_regs"])), 5) if rb["nothink_regs"] else None,
            "nothink_n_tok": len(rb["nothink_regs"]),
            "nothink_ag1": round(float(np.mean(rb["nt_ag1"])), 4) if rb["nt_ag1"] else None,
            "engram_mean_regret": round(float(np.mean(rb["engram_regs"])), 5) if rb["engram_regs"] else None,
            "think_mean_regret": round(float(np.mean(rb["think_regs"])), 5) if rb["think_regs"] else None,
            "think_repeat_exact": th_rep_exact,
            "zero_ref_nt_mismatch_rate": round(float(np.mean(rb["self_mm_nt"])), 4) if rb["self_mm_nt"] else None,
            "zero_ref_nt_self_regret": round(float(np.mean(rb["self_sr_nt"])), 5) if rb["self_sr_nt"] else None,
        }
        s = summary[route]
        print(
            f"[Wave 5] {route:18s} ok={s['ok']:5s} nt_reg={str(s['nothink_mean_regret']):>8s} "
            f"eng={str(s['engram_mean_regret']):>8s} th_reg={str(s['think_mean_regret']):>8s} "
            f"th_det={str(s['think_repeat_exact']):>5s} zref_mm={str(s['zero_ref_nt_mismatch_rate']):>6s}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite121_wave5_pre_x_live_recheck",
        "collected_utc": raw.get("collected_utc"),
        "scored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": "4x H200 NVL",
        "elapsed_s": round(time.time() - t0, 1),
        "routes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"[Wave 5 Score] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
