#!/usr/bin/env python3
"""Suite 141 Phase 2: Full 48-Endpoint Wave 6 Teacher-Forced B200 Referee Scoring.

Loads official `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`TP=2`, `kv_cache_dtype=fp8_ds_mla`,
`enable_prefix_caching=False`, `enforce_eager=True`) ONCE on 2x NVIDIA B200 (SM100) and scores:
  1. All ~48 live OpenRouter T=0 endpoints + 2 local clean B200 controls (`local_b200_clean1/2`):
     - Exact regret, Agree@1, median/max spike, missing tokens, LCP vs local B200
     - Per-16-tok-span `mean_regret` (for smoothed-tie conformal `SmReg`)
     - Exact aligned `(worker_top20, ref_top20)` traces on all cooperative logprob routes
       (for zero-shot `Axial2D v2` 212 KiB & `Axial2D v3` 394 KiB evaluation!)
  2. All 12 spotlight T=1.0 endpoints + 2 local T=1.0 B200 controls:
     - Exact per-step `raw6` `[regret, ce_dev, var_lp, pit, tail_hit, tail_mass]` for
       shipped 71.3 KiB INT8 `BlackBox1D-Sample` & 3-channel `TriFuse` evaluation!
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


def _top20_sorted(lp_dict: Any) -> List[Tuple[int, float]]:
    if not lp_dict:
        return []
    items: List[Tuple[int, float]] = []
    for k, v in lp_dict.items():
        val = float(v.logprob) if hasattr(v, "logprob") else float(v)
        if math.isfinite(val) and val > -100.0:
            items.append((int(k), val))
    items.sort(key=lambda kv: -kv[1])
    return items[:20]


def _lcp_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _build_token_str_to_id(tok: Any) -> Dict[str, int]:
    """Map decoded single-token strings -> canonical token_id for aligning provider string logprobs."""
    vocab = tok.get_vocab()
    str_to_id: Dict[str, int] = {}
    for _, tid in vocab.items():
        # Fast direct decode only lazily or via decode cache
        pass
    # Build direct mapping for exact vocab tokens + byte-level fallback via tok.encode
    return {k: int(v) for k, v in vocab.items()}


def _tok_str_to_id(tok: Any, cache: Dict[str, int], s: str) -> Optional[int]:
    if s in cache:
        v = cache[s]
        return None if v < 0 else v
    # Try direct convert_tokens_to_ids first, then encode without special tokens
    tid = tok.convert_tokens_to_ids(s)
    if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
        # Verify roundtrip decode matches s closely
        if tok.decode([tid], skip_special_tokens=False) == s:
            cache[s] = tid
            return tid
    ids = tok.encode(s, add_special_tokens=False)
    if len(ids) == 1:
        cache[s] = int(ids[0])
        return int(ids[0])
    cache[s] = -1
    return None


def _align_worker_logprobs(
    tok: Any,
    cache: Dict[str, int],
    w_steps: Optional[List[Dict[str, Any]]],
    gids: List[int],
) -> Optional[List[List[List[float]]]]:
    """Align provider string-keyed top_logprobs to exact integer token_ids matching `gids`."""
    if not w_steps or len(w_steps) < 16:
        return None
    # Check length alignment: provider tokens should match re-tokenized `gids` closely
    if abs(len(w_steps) - len(gids)) > max(3, int(0.08 * len(gids))):
        return None
    n = min(len(w_steps), len(gids))
    aligned: List[List[List[float]]] = []
    valid_steps = 0
    for i in range(n):
        tops = w_steps[i].get("top") or []
        pairs: List[List[float]] = []
        seen = set()
        for tstr, lp in tops:
            if lp is None or not math.isfinite(float(lp)) or float(lp) <= -100.0:
                continue
            tid = _tok_str_to_id(tok, cache, str(tstr))
            if tid is not None and tid not in seen:
                seen.add(tid)
                pairs.append([int(tid), round(float(lp), 5)])
        if len(pairs) >= 3:
            valid_steps += 1
        aligned.append(pairs[:20])
    if valid_steps < max(16, int(0.75 * n)):
        return None
    return aligned


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 141 Wave 6 Full 48-Endpoint B200 Referee Scorer")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--kv-dtype", default="fp8_ds_mla")
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--out-traces", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    corpus = json.loads(args.corpus.read_text())
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    str_id_cache: Dict[str, int] = {}

    def fmt_prompt(text: str) -> List[int]:
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            thinking=False,
        )
        return [int(t) for t in tok.encode(p_str, add_special_tokens=False)]

    p_ids_t0 = {pid: fmt_prompt(txt) for pid, txt in corpus["prompts_t0"]}
    p_ids_t1 = {pid: fmt_prompt(txt) for pid, txt in corpus["prompts_t1"]}

    print(f"[Wave 6 B200] Loading {args.model} (TP={args.tp}, kv={args.kv_dtype})...", flush=True)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_cache_dtype=args.kv_dtype,
        max_model_len=4096,
        max_num_seqs=32,
        gpu_memory_utilization=0.90,
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Wave 6 B200] Model loaded in {load_s}s! Generating local clean controls...", flush=True)

    # 1. Generate TWO local clean T=0 controls (with logprobs=20!) + TWO local T=1.0 controls
    sp_gen_t0 = SamplingParams(temperature=0.0, max_tokens=144, logprobs=20)
    t0_pids = [p[0] for p in corpus["prompts_t0"]]
    t0_inputs = [{"prompt_token_ids": p_ids_t0[pid]} for pid in t0_pids]

    local_t0_gens: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for lname in ("local_b200_clean1", "local_b200_clean2"):
        outs = llm.generate(t0_inputs, sp_gen_t0, use_tqdm=False)
        local_t0_gens[lname] = {}
        for pid, out in zip(t0_pids, outs):
            seq = out.outputs[0]
            w_lps = [[[tid, round(lp, 5)] for tid, lp in _top20_sorted(step_lp)] for step_lp in (seq.logprobs or [])]
            local_t0_gens[lname][pid] = {
                "content": seq.text,
                "gen_ids": [int(t) for t in seq.token_ids][:160],
                "worker_top20": w_lps[:160],
            }

    t1_pids = [p[0] for p in corpus["prompts_t1"]]
    t1_inputs = [{"prompt_token_ids": p_ids_t1[pid]} for pid in t1_pids]
    local_t1_gens: Dict[str, Dict[str, List[int]]] = {}
    for lname, seed in (("local_b200_t1_c1", 101), ("local_b200_t1_c2", 202)):
        sp_t1 = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=144, seed=seed)
        outs = llm.generate(t1_inputs, sp_t1, use_tqdm=False)
        local_t1_gens[lname] = {pid: [int(t) for t in out.outputs[0].token_ids][:160] for pid, out in zip(t1_pids, outs)}

    # 2. Build unified T=0 scoring list (local clean controls + all 48 OpenRouter routes)
    t0_records: List[Dict[str, Any]] = []
    for lname in ("local_b200_clean1", "local_b200_clean2"):
        for pid in t0_pids:
            item = local_t0_gens[lname][pid]
            if len(item["gen_ids"]) >= 4:
                t0_records.append({
                    "route": lname,
                    "pid": pid,
                    "content": item["content"],
                    "prompt_ids": p_ids_t0[pid],
                    "gen_ids": item["gen_ids"],
                    "worker_top20": item["worker_top20"],
                    "argmax_miss": 0,
                    "n_lp": len(item["worker_top20"]),
                    "has_reasoning_leak": False,
                    "dt": 0.0,
                })

    all_routes_t0 = sorted(corpus["routes_t0"].keys())
    for route in all_routes_t0:
        for rec in corpus["routes_t0"][route]:
            if not rec.get("ok"):
                continue
            txt = rec.get("content") or ""
            gids = [int(t) for t in tok.encode(txt, add_special_tokens=False)][:160]
            if len(gids) < 4:
                continue
            w_top20 = _align_worker_logprobs(tok, str_id_cache, rec.get("logprobs"), gids)
            t0_records.append({
                "route": route,
                "pid": rec["pid"],
                "content": txt,
                "prompt_ids": p_ids_t0[rec["pid"]],
                "gen_ids": gids,
                "worker_top20": w_top20,
                "argmax_miss": int(rec.get("argmax_miss", 0)),
                "n_lp": int(rec.get("n_lp", 0)),
                "has_reasoning_leak": bool(rec.get("has_reasoning_leak", False)),
                "dt": float(rec.get("dt", 0.0)),
            })

    print(f"[Wave 6 B200] Teacher-force scoring {len(t0_records)} T=0 replies...", flush=True)
    t_sc = time.time()
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in t0_records]
    sc_outs = []
    for s in range(0, len(sc_inputs), 32):
        sc_outs.extend(llm.generate(sc_inputs[s : s + 32], sp_score, use_tqdm=False))
    print(f"[Wave 6 B200] Scored {len(t0_records)} T=0 replies in {time.time() - t_sc:.1f}s!", flush=True)

    # Aggregate T=0 metrics + compact traces for Axial2D / SmReg
    by_route_items: Dict[str, List[Dict[str, Any]]] = {}
    traces_t0: Dict[str, List[Dict[str, Any]]] = {}
    ref_texts = {pid: local_t0_gens["local_b200_clean1"][pid]["content"] for pid in t0_pids}

    for r, so in zip(t0_records, sc_outs):
        plen = len(r["prompt_ids"])
        gids = r["gen_ids"]
        plps = so.prompt_logprobs or []
        regs: List[float] = []
        ag1 = 0
        n_miss = 0
        r_top20_seq: List[List[List[float]]] = []
        wgaps: List[float] = []
        jaccs: List[float] = []
        w_top20 = r["worker_top20"]

        for j, tid in enumerate(gids):
            pos = plen + j
            r_pairs = _top20_sorted(plps[pos] if pos < len(plps) else None)
            r_top20_seq.append([[t, round(lp, 5)] for t, lp in r_pairs])
            if not r_pairs:
                n_miss += 1
                regs.append(0.0)
                continue
            rmap = {t: lp for t, lp in r_pairs}
            top1_tid, top1_lp = r_pairs[0]
            if tid in rmap:
                tok_lp = rmap[tid]
            else:
                tok_lp = r_pairs[-1][1] - 1.0
                n_miss += 1
            regs.append(max(0.0, top1_lp - tok_lp))
            if tid == top1_tid:
                ag1 += 1
            # Cooperative logprob metrics (wgap & top-20 Jaccard)
            if w_top20 and j < len(w_top20) and w_top20[j]:
                wmap = {int(t): float(lp) for t, lp in w_top20[j]}
                sh = set(rmap) & set(wmap)
                un = set(rmap) | set(wmap)
                if un:
                    jaccs.append(len(sh) / len(un))
                if sh:
                    # Probability-weighted logprob gap on shared support
                    wg = sum(math.exp(rmap[t]) * abs(wmap[t] - rmap[t]) for t in sh)
                    wgaps.append(wg)

        route = r["route"]
        lcp_c = _lcp_chars(r["content"], ref_texts.get(r["pid"], ""))
        by_route_items.setdefault(route, []).append({
            "pid": r["pid"],
            "n_tok": len(regs),
            "n_miss": n_miss,
            "sum_regret": float(sum(regs)),
            "max_regret": float(max(regs)) if regs else 0.0,
            "ag1_hits": ag1,
            "lcp_chars": lcp_c,
            "wgap": float(np.mean(wgaps)) if wgaps else None,
            "jacc": float(np.mean(jaccs)) if jaccs else None,
            "argmax_miss": r["argmax_miss"],
            "n_lp": r["n_lp"],
            "has_reasoning_leak": r["has_reasoning_leak"],
            "dt": r["dt"],
            "span_regrets": [round(float(np.mean(regs[s : s + 16])), 5) for s in range(0, len(regs) - 15, 16)],
        })
        # Save full K=20 traces for routes with aligned worker logprobs (plus all routes' regrets for SmReg)
        traces_t0.setdefault(route, []).append({
            "pid": r["pid"],
            "gen_ids": gids,
            "regrets": [round(x, 5) for x in regs],
            "worker_top20": w_top20 if w_top20 is not None else None,
            "ref_top20": r_top20_seq if w_top20 is not None else None,
        })

    # Summarize T=0 routes
    summary_t0: Dict[str, Any] = {}
    for route, items in by_route_items.items():
        tot_tok = sum(x["n_tok"] for x in items)
        tot_miss = sum(x["n_miss"] for x in items)
        tot_reg = sum(x["sum_regret"] for x in items)
        tot_ag1 = sum(x["ag1_hits"] for x in items)
        tot_amiss = sum(x["argmax_miss"] for x in items)
        tot_nlp = sum(x["n_lp"] for x in items)
        wg_vals = [x["wgap"] for x in items if x["wgap"] is not None]
        jc_vals = [x["jacc"] for x in items if x["jacc"] is not None]
        max_spks = [x["max_regret"] for x in items]
        summary_t0[route] = {
            "quant": corpus["meta"].get(route, {}).get("quant", "official_b200"),
            "lp_adv": corpus["meta"].get(route, {}).get("lp_adv", True),
            "price_in": corpus["meta"].get(route, {}).get("price_in"),
            "price_out": corpus["meta"].get(route, {}).get("price_out"),
            "n_replies": len(items),
            "n_tokens": tot_tok,
            "n_missing": tot_miss,
            "mean_regret": round(tot_reg / max(1, tot_tok), 5),
            "agree1": round(tot_ag1 / max(1, tot_tok), 4),
            "median_max_spike": round(float(np.median(max_spks)) if max_spks else 0.0, 3),
            "max_spike": round(float(max(max_spks)) if max_spks else 0.0, 3),
            "mean_lcp_chars": round(float(np.mean([x["lcp_chars"] for x in items])), 1),
            "mean_wgap": round(float(np.mean(wg_vals)), 4) if wg_vals else None,
            "mean_top20_jacc": round(float(np.mean(jc_vals)), 4) if jc_vals else None,
            "n_coop_replies": len(wg_vals),
            "argmax_misses": tot_amiss,
            "n_lp_tokens": tot_nlp,
            "reasoning_leaks": sum(1 for x in items if x["has_reasoning_leak"]),
            "med_lat_s": round(float(np.median([x["dt"] for x in items])), 2),
        }

    # 3. Score T=1.0 spotlight routes -> exact `raw6` windows for 3-channel `TriFuse`!
    t1_records: List[Dict[str, Any]] = []
    for lname in ("local_b200_t1_c1", "local_b200_t1_c2"):
        for pid in t1_pids:
            gids = local_t1_gens[lname][pid]
            if len(gids) >= 16:
                t1_records.append({"route": lname, "pid": pid, "prompt_ids": p_ids_t1[pid], "gen_ids": gids})
    for route, recs in corpus.get("routes_t1", {}).items():
        for rec in recs:
            if not rec.get("ok"):
                continue
            gids = [int(t) for t in tok.encode(rec.get("content") or "", add_special_tokens=False)][:160]
            if len(gids) >= 16:
                t1_records.append({"route": route, "pid": rec["pid"], "prompt_ids": p_ids_t1[rec["pid"]], "gen_ids": gids})

    print(f"[Wave 6 B200] Teacher-force scoring {len(t1_records)} T=1.0 spotlight replies...", flush=True)
    sc1_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in t1_records]
    sc1_outs = []
    for s in range(0, len(sc1_inputs), 32):
        sc1_outs.extend(llm.generate(sc1_inputs[s : s + 32], sp_score, use_tqdm=False))

    rng = np.random.default_rng(141)
    traces_t1_raw6: Dict[str, List[List[List[float]]]] = {}
    summary_t1: Dict[str, Any] = {}
    for r, so in zip(t1_records, sc1_outs):
        plen = len(r["prompt_ids"])
        gids = r["gen_ids"]
        plps = so.prompt_logprobs or []
        seq_r6: List[List[float]] = []
        for j, tid in enumerate(gids):
            pos = plen + j
            r_pairs = _top20_sorted(plps[pos] if pos < len(plps) else None)
            if not r_pairs:
                continue
            lps = [lp for _, lp in r_pairs]
            ps = [math.exp(lp) for lp in lps]
            s_p = sum(ps)
            if s_p > 1.0:
                ps = [p / s_p for p in ps]
                s_p = 1.0
            tm = max(0.0, 1.0 - s_p)
            floor_lp = lps[-1] - 1.0
            tail_lp = min(floor_lp, math.log(max(tm, 1e-12))) if tm > 1e-12 else floor_lp
            h_ref = sum(p * (-lp) for p, lp in zip(ps, lps)) + (tm * (-tail_lp) if tm > 1e-12 else 0.0)
            e_lp2 = sum(p * (lp * lp) for p, lp in zip(ps, lps)) + (tm * (tail_lp * tail_lp) if tm > 1e-12 else 0.0)
            var_lp = max(0.0, e_lp2 - h_ref * h_ref)

            u = float(rng.random())
            cdf = 0.0
            found = False
            chosen_lp = tail_lp
            pit = (1.0 - tm) + u * tm
            tail_hit = 1.0
            for (t, lp), p in zip(r_pairs, ps):
                if t == tid:
                    chosen_lp = lp
                    pit = cdf + u * p
                    tail_hit = 0.0
                    found = True
                    break
                cdf += p
            regret = max(0.0, lps[0] - chosen_lp)
            ce_dev = (-chosen_lp) - h_ref
            seq_r6.append([round(regret, 5), round(ce_dev, 5), round(var_lp, 5), round(min(1.0, max(0.0, pit)), 5), tail_hit, round(tm, 5)])
        traces_t1_raw6.setdefault(r["route"], []).append(seq_r6)

    for route, seqs in traces_t1_raw6.items():
        flat = [st for s in seqs for st in s]
        if flat:
            arr = np.asarray(flat, dtype=np.float64)
            summary_t1[route] = {
                "n_replies": len(seqs),
                "n_tokens": len(flat),
                "mean_ce_dev": round(float(arr[:, 1].mean()), 4),
                "mean_pit": round(float(arr[:, 3].mean()), 4),
                "tail_hit_rate": round(float(arr[:, 4].mean()), 4),
                "tail_mass_expected": round(float(arr[:, 5].mean()), 4),
            }

    # Print ranked leaderboard!
    print("\n=== WAVE 6 FULL B200 REFEREE LEADERBOARD (sorted by mean_regret desc) ===")
    for route, st in sorted(summary_t0.items(), key=lambda kv: -kv[1]["mean_regret"]):
        wg_s = f"{st['mean_wgap']:.4f}" if st["mean_wgap"] is not None else "  n/a "
        am_s = f" MISS={st['argmax_misses']}/{st['n_lp_tokens']}" if st["argmax_misses"] > 0 else ""
        print(
            f"  {route:26s} q={str(st['quant']):13s} | reg={st['mean_regret']:.5f} ag1={st['agree1']:.4f} "
            f"spk={st['median_max_spike']:5.3f} lcp={st['mean_lcp_chars']:5.1f} wgap={wg_s} n={st['n_tokens']:4d}{am_s}"
        )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_traces.parent.mkdir(parents=True, exist_ok=True)
    out_summary = {
        "suite": "suite141_wave6_48ep_b200_referee",
        "collected_utc": corpus["collected_utc"],
        "scored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "kv_dtype": args.kv_dtype,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "n_routes_scored_t0": len(summary_t0),
        "summary_t0": summary_t0,
        "summary_t1": summary_t1,
    }
    args.out_summary.write_text(json.dumps(out_summary, indent=2))
    args.out_traces.write_text(json.dumps({"model": args.model, "traces_t0": traces_t0, "traces_t1_raw6": traces_t1_raw6}))
    print(f"\nSaved Wave 6 B200 summary -> {args.out_summary} ({out_summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
