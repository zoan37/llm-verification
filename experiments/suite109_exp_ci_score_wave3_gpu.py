#!/usr/bin/env python3
"""Suite 109 Exp CI (Part 2 — Local Datacenter Referee Scorer):
Scores all Wave 3 live OpenRouter replies (`exp_ci_wave3_live_raw.json`, pinned with
`provider.only` + response-level `provider` telemetry) against local 510 GB DeepSeek-V4.1-Flash-1214
on either `4x H200 NVL` (SM90) or `2x B200` (SM100).

Computes per-route (and split by `std` vs `sys_canary` prompts):
  - mean_regret, median_prompt_regret, mean_ag1, median_max_spike, max_spike, exact `n_missing`
  - 16-token span traces for zero-shot `Axial2D v2` evaluation
  - Also generates local self-honest control traces on the exact same 16 prompts!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def _cond_teff_and_pit(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute conditional top-20 T_eff MLE & prompt-clustered randomized discrete PIT Z-score."""
    rng = np.random.default_rng(10999)
    # Collect (top_lps, chosen_idx_in_top20) for tokens in top-20 with nontrivial entropy
    step_lps: List[np.ndarray] = []
    step_idx: List[int] = []
    prompt_u: List[List[float]] = []
    for it in items:
        pu = []
        for st in it["steps"]:
            tids = st["top_tids"]
            lps = np.array(st["top_lps"], dtype=np.float64)
            if st["tid"] not in tids or len(lps) < 2:
                continue
            ci = tids.index(st["tid"])
            # Conditional softmax at T=1.0 over top-20
            m = np.max(lps)
            p = np.exp(lps - m)
            p /= np.sum(p)
            if p[0] < 0.995:
                step_lps.append(lps)
                step_idx.append(ci)
                cdf_lo = float(np.sum(p[:ci]))
                u = cdf_lo + float(rng.uniform()) * float(p[ci])
                pu.append(u)
        if pu:
            prompt_u.append(pu)
    if len(step_lps) < 20:
        return {"t_eff_mle": None, "pit_clus_z": None, "n_entropic": len(step_lps)}
    # Grid + golden refinement for T_eff MLE over [0.05, 2.0]
    def nll(T: float) -> float:
        inv = 1.0 / T
        tot = 0.0
        for lps, ci in zip(step_lps, step_idx):
            s = lps * inv
            ms = float(np.max(s))
            tot -= float(s[ci] - ms - np.log(np.sum(np.exp(s - ms))))
        return tot
    grid = np.linspace(0.05, 1.80, 71)
    best_t = float(min(grid, key=nll))
    lo, hi = max(0.02, best_t - 0.04), min(2.0, best_t + 0.04)
    for _ in range(18):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if nll(m1) < nll(m2):
            hi = m2
        else:
            lo = m1
    teff = round(0.5 * (lo + hi), 3)
    # Prompt-clustered PIT Z-score against Uniform(0,1)
    pmeans = [float(np.mean(u)) - 0.5 for u in prompt_u]
    if len(pmeans) >= 2 and float(np.std(pmeans, ddof=1)) > 1e-9:
        clus_z = round(float(np.mean(pmeans) / (np.std(pmeans, ddof=1) / np.sqrt(len(pmeans)))), 2)
    else:
        clus_z = None
    return {"t_eff_mle": teff, "pit_clus_z": clus_z, "n_entropic": len(step_lps)}


def _extract_steps(plps, p_len: int, gids: List[int]) -> List[Dict[str, Any]]:
    steps = []
    for idx, tid in enumerate(gids):
        pos = p_len + idx
        d = plps[pos] if pos < len(plps) else None
        if not d or tid not in d:
            continue
        tok_lp = float(d[tid].logprob)
        sorted_items = sorted(d.items(), key=lambda kv: kv[1].logprob, reverse=True)[:20]
        top_lp = float(sorted_items[0][1].logprob)
        top_tid = int(sorted_items[0][0])
        steps.append({
            "tid": int(tid),
            "tok_lp": tok_lp,
            "top_lp": top_lp,
            "top_tid": top_tid,
            "top_tids": [int(tk) for tk, _ in sorted_items],
            "top_lps": [float(v.logprob) for _, v in sorted_items],
        })
    return steps


def _to_spans(all_steps_by_prompt: List[List[Dict[str, Any]]], span_len: int = 16) -> List[List[Dict[str, Any]]]:
    spans = []
    for steps in all_steps_by_prompt:
        for i in range(0, len(steps) - span_len + 1, span_len):
            chunk = steps[i:i + span_len]
            spans.append([
                {
                    "token_id": st["tid"],
                    "ref_logprob": st["tok_lp"],
                    "ref_top_logprobs": st["top_lps"],
                    "ref_top1_id": st["top_tid"],
                }
                for st in chunk
            ])
    return spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--gpu-label", default="4x H200 NVL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spans-out", required=True)
    ap.add_argument("--no-thinking", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Deduplicate prompts
    prompt_map: Dict[str, Dict[str, Any]] = {}
    for r in raw["records"]:
        if r.get("ok") and r.get("messages") and r["prompt_id"] not in prompt_map:
            prompt_map[r["prompt_id"]] = {"messages": r["messages"], "kind": r["kind"]}

    prompt_ids_map: Dict[str, List[int]] = {}
    for pid, info in prompt_map.items():
        kw = {"tokenize": False, "add_generation_prompt": True}
        if args.no_thinking:
            kw["thinking"] = False
        s = tok.apply_chat_template(info["messages"], **kw)
        prompt_ids_map[pid] = tok.encode(s, add_special_tokens=False)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CI Score] Loaded {args.model} ({args.gpu_label}) in {load_s}s", flush=True)

    # Generate local honest control on same 16 prompts
    pids_sorted = sorted(prompt_ids_map.keys())
    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)
    local_outs = llm.generate([{"prompt_token_ids": prompt_ids_map[pid]} for pid in pids_sorted], sp_gen, use_tqdm=False)
    local_recs = []
    for pid, o in zip(pids_sorted, local_outs):
        local_recs.append({
            "tag": "local_self_honest",
            "prompt_id": pid,
            "kind": prompt_map[pid]["kind"],
            "ok": True,
            "returned_provider": args.gpu_label,
            "token_ids": list(o.outputs[0].token_ids),
            "content": o.outputs[0].text,
            "reasoning": "",
        })

    # Prepare all scoring jobs (DeepSeek-V4.1 chat template ends with `<think>`, so score
    # reasoning stream + optional `</think>` + content verbatim — and ALSO score reasoning-only
    # so providers that cap/close `<think>` early are separated cleanly from weight drift!)
    score_jobs = []
    for r in raw["records"]:
        if not r.get("ok"):
            continue
        reas = r.get("reasoning") or ""
        cont = r.get("content") or ""
        if reas and cont:
            full_text = reas + "</think>" + cont
        elif reas:
            full_text = reas
        else:
            full_text = cont
        if not full_text:
            continue
        pid = r["prompt_id"]
        if pid not in prompt_ids_map:
            continue
        gids = tok.encode(full_text, add_special_tokens=False)
        if len(gids) < 8:
            continue
        score_jobs.append({
            "tag": r["tag"],
            "prompt_id": pid,
            "kind": r["kind"],
            "returned_provider": r.get("returned_provider"),
            "latency_ms": r.get("latency_ms"),
            "p_ids": prompt_ids_map[pid],
            "g_ids": gids,
        })
        # For providers that emitted BOTH reasoning and content (e.g. baseten), also score
        # reasoning-only AND pre-budget-injection prefix separately to isolate weight fidelity
        # from forced `</think>` / budget-forcer string injection!
        if reas and cont:
            r_gids = tok.encode(reas, add_special_tokens=False)
            if len(r_gids) >= 8:
                score_jobs.append({
                    "tag": f"{r['tag']}__cot_only",
                    "prompt_id": pid,
                    "kind": r["kind"],
                    "returned_provider": r.get("returned_provider"),
                    "latency_ms": r.get("latency_ms"),
                    "p_ids": prompt_ids_map[pid],
                    "g_ids": r_gids,
                })
            marker = "\n\nI'm out of thinking budget"
            if marker in reas:
                pre_txt = reas.split(marker, 1)[0]
                pre_gids = tok.encode(pre_txt, add_special_tokens=False)
                if len(pre_gids) >= 8:
                    score_jobs.append({
                        "tag": f"{r['tag']}__pre_budget_inject",
                        "prompt_id": pid,
                        "kind": r["kind"],
                        "returned_provider": r.get("returned_provider"),
                        "latency_ms": r.get("latency_ms"),
                        "p_ids": prompt_ids_map[pid],
                        "g_ids": pre_gids,
                    })

    for r in local_recs:
        score_jobs.append({
            "tag": "local_self_honest",
            "prompt_id": r["prompt_id"],
            "kind": r["kind"],
            "returned_provider": args.gpu_label,
            "latency_ms": None,
            "p_ids": prompt_ids_map[r["prompt_id"]],
            "g_ids": r["token_ids"],
        })

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": j["p_ids"] + j["g_ids"]} for j in score_jobs], sp_score, use_tqdm=False)

    by_tag_steps: Dict[str, List[Dict[str, Any]]] = {}
    for j, o in zip(score_jobs, outs):
        steps = _extract_steps(o.prompt_logprobs, len(j["p_ids"]), j["g_ids"])
        n_miss = max(0, len(j["g_ids"]) - len(steps))
        by_tag_steps.setdefault(j["tag"], []).append({
            "prompt_id": j["prompt_id"],
            "kind": j["kind"],
            "returned_provider": j["returned_provider"],
            "latency_ms": j["latency_ms"],
            "n_missing": n_miss,
            "steps": steps,
        })

    endpoints_out: Dict[str, Any] = {}
    spans_by_tag: Dict[str, Any] = {}
    summary_raw = raw.get("summary_by_tag") or {}

    for tag in sorted(by_tag_steps.keys()):
        items = by_tag_steps[tag]
        all_regs, std_regs, sys_regs, ag1s, per_p_reg, per_p_max = [], [], [], [], [], []
        n_missing = 0
        for it in items:
            n_missing += it["n_missing"]
            pregs = [max(0.0, st["top_lp"] - st["tok_lp"]) for st in it["steps"]]
            if not pregs:
                continue
            all_regs.extend(pregs)
            if it["kind"] == "sys_canary":
                sys_regs.extend(pregs)
            else:
                std_regs.extend(pregs)
            ag1s.extend([1.0 if st["top_tid"] == st["tid"] else 0.0 for st in it["steps"]])
            per_p_reg.append(float(np.mean(pregs)))
            per_p_max.append(float(np.max(pregs)))

        sps = _to_spans([it["steps"] for it in items])
        spans_by_tag[tag] = sps
        ret_provs = sorted(set(str(it["returned_provider"]) for it in items if it.get("returned_provider")))
        meta = summary_raw.get(tag) or {}
        tp = _cond_teff_and_pit(items)
        endpoints_out[tag] = {
            "n_scored_replies": len(items),
            "n_tokens": len(all_regs),
            "n_missing": n_missing,
            "n_spans": len(sps),
            "returned_providers": ret_provs,
            "catalog_quant": meta.get("catalog_quant"),
            "catalog_out_per_m": meta.get("catalog_out_per_m"),
            "median_latency_ms": meta.get("median_latency_ms"),
            "mean_regret": round(float(np.mean(all_regs)), 5) if all_regs else None,
            "std_mean_regret": round(float(np.mean(std_regs)), 5) if std_regs else None,
            "sys_canary_mean_regret": round(float(np.mean(sys_regs)), 5) if sys_regs else None,
            "median_prompt_regret": round(float(np.median(per_p_reg)), 5) if per_p_reg else None,
            "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else None,
            "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else None,
            "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else None,
            "t_eff_mle": tp["t_eff_mle"],
            "pit_clus_z": tp["pit_clus_z"],
            "n_entropic": tp["n_entropic"],
            "per_prompt_regrets": {it["prompt_id"]: round(float(np.mean([max(0.0, st["top_lp"] - st["tok_lp"]) for st in it["steps"]])), 5) for it in items if it["steps"]},
        }
        ep = endpoints_out[tag]
        s_std = f"{ep['std_mean_regret']:.5f}" if ep["std_mean_regret"] is not None else "n/a"
        s_sys = f"{ep['sys_canary_mean_regret']:.5f}" if ep["sys_canary_mean_regret"] is not None else "n/a"
        s_teff = f"{ep['t_eff_mle']:.3f}" if ep["t_eff_mle"] is not None else "n/a"
        print(
            f"  [WAVE3] {tag:26s} | n={ep['n_scored_replies']:2d} | reg={ep['mean_regret']:.5f} "
            f"(std={s_std}, sys={s_sys}) | ag1={ep['mean_ag1']*100:5.2f}% | Teff={s_teff} clusZ={ep['pit_clus_z']} | ret={ret_provs}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite109_exp_ci_wave3_live_scored",
        "gpu": args.gpu_label,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "total_catalog_endpoints": raw.get("total_catalog_endpoints"),
        "timestamp_utc": raw.get("timestamp_utc"),
        "endpoints": endpoints_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_tag}), encoding="utf-8")
    print(f"[Exp CI Score] Wrote {args.out} + {args.spans_out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
