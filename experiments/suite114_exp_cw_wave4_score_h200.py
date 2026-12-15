#!/usr/bin/env python3
"""Suite 114 Exp CW (Phase 2): 510 GB 4x H200 NVL Ground-Truth Referee Scorer for Wave 4 (32 Live OpenRouter Endpoints).

Scores ALL 32 live OpenRouter endpoints across BOTH `thinking=False` and `thinking=True` and all 4 prompt
categories (`engram_factual`, `engram_cjk`, `reasoning`, `code`) using the hardened offline 510 GB
DeepSeek-V4.1-Flash-1214 referee (`enable_prefix_caching=False`, `prompt_logprobs=20`).

Computes per endpoint:
  - Paired `nothink` vs `think` mean regret, top-1 agreement, median max spike, and thinking amplification ratio
  - Engram-dictionary contrast (`engram_factual` & `engram_cjk` regret vs `code` & `reasoning` control regret)
  - Reasoning-flag compliance (`empty_reasoning_on_think_true`, `unexpected_reasoning_on_think_false`, tag leaks)
  - Byte-aligned live dual-logprob spans (`exp_cw_spans_h200.json`) for zero-shot Axial2D v2 live scoring!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def _top20(lp_dict: Any) -> Dict[int, float]:
    if not lp_dict:
        return {}
    return {int(tid): float(obj.logprob if hasattr(obj, "logprob") else obj) for tid, obj in lp_dict.items()}


def _wgap_full(r_map: Dict[int, float], p_map: Dict[int, float]) -> float:
    if not r_map:
        return 0.0
    m = max(r_map.values())
    ws = {k: math.exp(v - m) for k, v in r_map.items()}
    s = sum(ws.values()) or 1.0
    floor_p = (min(p_map.values()) - 1.0) if p_map else -20.0
    return float(sum((w / s) * abs(r_map[k] - p_map.get(k, floor_p)) for k, w in ws.items()))


def _build_token_lookup(tok: Any) -> Tuple[Dict[bytes, int], Dict[str, int]]:
    """Build exact byte-sequence -> token_id and decoded-string -> token_id maps (unique entries only)."""
    by_bytes: Dict[bytes, List[int]] = {}
    by_str: Dict[str, List[int]] = {}
    vocab_size = int(getattr(tok, "vocab_size", len(tok)))
    for tid in range(vocab_size):
        s = tok.decode([tid], skip_special_tokens=False)
        by_str.setdefault(s, []).append(tid)
        if "\ufffd" not in s:
            by_bytes.setdefault(s.encode("utf-8"), []).append(tid)
    uniq_bytes = {k: v[0] for k, v in by_bytes.items() if len(v) == 1}
    uniq_str = {k: v[0] for k, v in by_str.items() if len(v) == 1}
    return uniq_bytes, uniq_str


def _map_provider_top(
    entry: Dict[str, Any],
    uniq_bytes: Dict[bytes, int],
    uniq_str: Dict[str, int],
) -> Dict[int, float]:
    out: Dict[int, float] = {}
    tops = entry.get("top_logprobs") or []
    if not tops and entry.get("logprob") is not None:
        tops = [entry]
    for cand in tops:
        lp = cand.get("logprob")
        if lp is None or not math.isfinite(float(lp)):
            continue
        tid: Optional[int] = None
        bs = cand.get("bytes")
        if isinstance(bs, list) and bs:
            try:
                b = bytes(int(x) & 0xFF for x in bs)
                if b"\xef\xbf\xbd" not in b:
                    tid = uniq_bytes.get(b)
            except Exception:
                tid = None
        if tid is None:
            tstr = cand.get("token")
            if isinstance(tstr, str) and "\ufffd" not in tstr:
                tid = uniq_str.get(tstr)
        if tid is not None:
            out[tid] = float(lp)
    return out


def _detect_think_close(tok: Any) -> str:
    """Inspect the actual chat template to verify the closing think delimiter."""
    sample = tok.apply_chat_template(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello", "reasoning_content": "Thought"}],
        tokenize=False,
        add_generation_prompt=False,
        thinking=True,
    )
    if "</think>\n" in sample:
        return "</think>\n"
    if "</think>" in sample:
        return "</think>"
    return "</think>\n"


def _assemble_completion(rec: Dict[str, Any], prompt_str: str, think_close: str) -> Tuple[str, str]:
    """Assemble the exact completion text to append to `prompt_str` and classify reasoning compliance."""
    txt = rec.get("text") or ""
    rsn = rec.get("reasoning") or ""
    thinking = bool(rec.get("thinking"))

    if thinking:
        if rsn and txt:
            return rsn + think_close + txt, "ok_think_and_answer"
        if rsn and not txt:
            return rsn, "ok_think_budget_cap"
        if txt:
            if txt.startswith("<think>\n") and prompt_str.endswith("<think>\n"):
                return txt[len("<think>\n"):], "leaked_think_tag_in_content"
            if txt.startswith("<think>") and prompt_str.endswith("<think>\n"):
                return txt[len("<think>"):], "leaked_think_tag_in_content"
            if "</think>" in txt:
                return txt, "inline_think_in_content"
            return think_close + txt, "ignored_thinking_flag"
        return "", "empty"
    else:
        if rsn and not txt:
            return rsn, "unexpected_reasoning_only"
        if rsn and txt:
            return txt, "unexpected_reasoning_plus_content"
        if "<think>" in txt:
            return txt, "leaked_think_tag_nothink"
        return txt, "ok_nothink"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_cw_wave4_scored_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cw_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    raw = json.loads(Path(args.raw).read_text())
    prompts_by_id = {p["id"]: p for p in raw["prompts"]}
    records = raw["records"]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    think_close = _detect_think_close(tok)
    uniq_bytes, uniq_str = _build_token_lookup(tok)
    print(f"[Exp CW Score] think_close={think_close!r} uniq_bytes={len(uniq_bytes)} uniq_str={len(uniq_str)}", flush=True)

    # Precompute prompt strings and token IDs
    prompt_cache: Dict[Tuple[str, bool], Tuple[str, List[int]]] = {}
    for pid, pobj in prompts_by_id.items():
        for th in (False, True):
            pstr = tok.apply_chat_template(
                [{"role": "user", "content": pobj["text"]}],
                tokenize=False,
                add_generation_prompt=True,
                thinking=th,
            )
            pids = tok.encode(pstr, add_special_tokens=False)
            prompt_cache[(pid, th)] = (pstr, pids)

    # Build score jobs for all OK non-empty completions
    score_jobs: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if not rec.get("ok"):
            continue
        pstr, pids = prompt_cache[(rec["prompt_id"], bool(rec["thinking"]))]
        comp_txt, comp_mode = _assemble_completion(rec, pstr, think_close)
        if not comp_txt:
            continue
        full_ids = tok.encode(pstr + comp_txt, add_special_tokens=False)
        # Verify exact prefix alignment
        pfx_ok = (len(full_ids) > len(pids)) and (full_ids[: len(pids)] == pids)
        if not pfx_ok:
            comp_ids = tok.encode(comp_txt, add_special_tokens=False)
            full_ids = pids + comp_ids
        gen_ids = full_ids[len(pids):]
        if len(gen_ids) < 4:
            continue
        score_jobs.append({
            "rec_idx": idx,
            "route": rec["route"],
            "prompt_id": rec["prompt_id"],
            "category": rec["category"],
            "thinking": bool(rec["thinking"]),
            "comp_mode": comp_mode,
            "pfx_ok": pfx_ok,
            "plen": len(pids),
            "full_ids": full_ids,
            "gen_ids": gen_ids,
            "prov_lps_raw": rec.get("logprobs") or [],
            "latency_s": rec.get("latency_s"),
        })

    print(f"[Exp CW Score] Prepared {len(score_jobs)} score jobs across {raw['n_routes']} routes", flush=True)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CW Score] Loaded 510 GB referee in {load_s}s", flush=True)

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    sc_inputs = [{"prompt_token_ids": j["full_ids"]} for j in score_jobs]
    sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)

    per_record: List[Dict[str, Any]] = []
    spans_by_route_nt: Dict[str, List[Dict[str, Any]]] = {}
    spans_by_route_th: Dict[str, List[Dict[str, Any]]] = {}

    for job, so in zip(score_jobs, sc_outs):
        plen = job["plen"]
        gids = job["gen_ids"]
        ref_plps = so.prompt_logprobs or []
        prov_raw = job["prov_lps_raw"]

        # Align provider logprobs to completion tokens when lengths match closely (typical for nothink)
        can_align_lp = (len(prov_raw) > 0) and (not job["thinking"]) and (abs(len(prov_raw) - len(gids)) <= 3)

        regs: List[float] = []
        wgaps: List[float] = []
        ag1 = 0
        n_tok = 0
        n_miss = 0
        span_buf: List[Tuple[int, Dict[int, float], Dict[int, float]]] = []

        for j, tid in enumerate(gids):
            pos = plen + j
            if pos >= len(ref_plps) or ref_plps[pos] is None:
                n_miss += 1
                continue
            rmap = _top20(ref_plps[pos])
            if not rmap:
                n_miss += 1
                continue
            r_top1_tid, r_top1_lp = max(rmap.items(), key=lambda kv: kv[1])
            r_tok_lp = rmap.get(tid, min(rmap.values()) - 1.0)
            if tid not in rmap:
                n_miss += 1
            regret = max(0.0, r_top1_lp - r_tok_lp)
            regs.append(regret)
            if tid == r_top1_tid:
                ag1 += 1
            n_tok += 1

            if can_align_lp and j < len(prov_raw):
                pmap = _map_provider_top(prov_raw[j], uniq_bytes, uniq_str)
                if len(pmap) >= 2:
                    wgaps.append(_wgap_full(rmap, pmap))
                    span_buf.append((tid, pmap, rmap))
                    if len(span_buf) == 16:
                        target_map = spans_by_route_th if job["thinking"] else spans_by_route_nt
                        target_map.setdefault(job["route"], []).append({
                            "prompt_id": job["prompt_id"],
                            "token_ids": [x[0] for x in span_buf],
                            "prov_top20": [{str(k): v for k, v in x[1].items()} for x in span_buf],
                            "ref_top20": [{str(k): v for k, v in x[2].items()} for x in span_buf],
                        })
                        span_buf = []

        per_record.append({
            "route": job["route"],
            "prompt_id": job["prompt_id"],
            "category": job["category"],
            "thinking": job["thinking"],
            "comp_mode": job["comp_mode"],
            "pfx_ok": job["pfx_ok"],
            "n_tokens": n_tok,
            "n_missing": n_miss,
            "mean_regret": round(float(np.mean(regs)) if regs else 0.0, 5),
            "max_spike": round(float(max(regs)) if regs else 0.0, 3),
            "ag1": round(ag1 / max(1, n_tok), 4),
            "mean_wgap_full": round(float(np.mean(wgaps)) if wgaps else -1.0, 5),
            "n_wgap_tokens": len(wgaps),
            "latency_s": job["latency_s"],
        })

    # Aggregate by route
    routes_summary: Dict[str, Any] = {}
    all_routes = list(raw["route_summary"].keys())
    for r in all_routes:
        sub = [x for x in per_record if x["route"] == r]
        nt = [x for x in sub if not x["thinking"]]
        th = [x for x in sub if x["thinking"]]

        def _agg(xs: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not xs:
                return {"n_prompts": 0, "n_tokens": 0, "mean_regret": None, "ag1": None, "median_max_spike": None}
            tot_t = sum(x["n_tokens"] for x in xs)
            w_reg = sum(x["mean_regret"] * x["n_tokens"] for x in xs) / max(1, tot_t)
            w_ag1 = sum(x["ag1"] * x["n_tokens"] for x in xs) / max(1, tot_t)
            wg_tok = sum(x["n_wgap_tokens"] for x in xs)
            w_wg = (
                round(sum(x["mean_wgap_full"] * x["n_wgap_tokens"] for x in xs if x["n_wgap_tokens"] > 0) / wg_tok, 5)
                if wg_tok > 0 else None
            )
            return {
                "n_prompts": len(xs),
                "n_tokens": tot_t,
                "mean_regret": round(w_reg, 5),
                "ag1": round(w_ag1, 4),
                "median_max_spike": round(float(np.median([x["max_spike"] for x in xs])), 3),
                "max_spike": round(float(max(x["max_spike"] for x in xs)), 3),
                "mean_wgap_full": w_wg,
                "n_wgap_tokens": wg_tok,
                "modes": sorted({x["comp_mode"] for x in xs}),
            }

        nt_a = _agg(nt)
        th_a = _agg(th)
        eng_nt = _agg([x for x in nt if x["category"] in ("engram_factual", "engram_cjk")])
        ctl_nt = _agg([x for x in nt if x["category"] in ("code", "reasoning")])
        eng_th = _agg([x for x in th if x["category"] in ("engram_factual", "engram_cjk")])
        ctl_th = _agg([x for x in th if x["category"] in ("code", "reasoning")])

        amp = None
        if nt_a["mean_regret"] is not None and th_a["mean_regret"] is not None:
            amp = round(th_a["mean_regret"] / max(nt_a["mean_regret"], 0.002), 2)

        routes_summary[r] = {
            "collect_ok": raw["route_summary"][r]["ok"],
            "collect_total": raw["route_summary"][r]["total"],
            "errors": raw["route_summary"][r]["errors"],
            "median_lat_s": raw["route_summary"][r]["median_lat_s"],
            "nothink": nt_a,
            "think": th_a,
            "think_amplification_ratio": amp,
            "engram_vs_control_nothink": {
                "engram_regret": eng_nt["mean_regret"],
                "control_regret": ctl_nt["mean_regret"],
            },
            "engram_vs_control_think": {
                "engram_regret": eng_th["mean_regret"],
                "control_regret": ctl_th["mean_regret"],
            },
            "n_axial_spans_nothink": len(spans_by_route_nt.get(r, [])),
        }

    out_obj = {
        "experiment": "suite114_exp_cw_wave4_live_32ep",
        "gpu": "4x H200 NVL",
        "collected_at_utc": raw.get("collected_at_utc"),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "n_routes": len(all_routes),
        "n_scored_records": len(per_record),
        "routes": routes_summary,
        "per_record": per_record,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_route_nt}))
    print(f"\n[Exp CW Score] DONE in {out_obj['elapsed_s']}s -> {args.out}\n", flush=True)
    for r, s in sorted(routes_summary.items(), key=lambda kv: (kv[1]["nothink"]["mean_regret"] is None, -(kv[1]["nothink"]["mean_regret"] or 0.0))):
        ntr = s["nothink"]["mean_regret"]
        thr = s["think"]["mean_regret"]
        enr = s["engram_vs_control_nothink"]["engram_regret"]
        ctr = s["engram_vs_control_nothink"]["control_regret"]
        print(
            f"  {r:24s} ok={s['collect_ok']:2d}/16 | nt={str(ntr):8s} th={str(thr):8s} amp={str(s['think_amplification_ratio']):5s} "
            f"| eng/ctl={str(enr):7s}/{str(ctr):7s} | spans={s['n_axial_spans_nothink']:2d} modes={s['think'].get('modes')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
