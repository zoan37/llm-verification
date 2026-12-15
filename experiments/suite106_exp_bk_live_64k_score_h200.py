#!/usr/bin/env python3
"""Suite 106 Exp BK (Part 2 — 510 GB Referee Scorer): Score all usable ~51,960-token live
OpenRouter completions across responding providers with zero missing tokens.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-json", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=73728)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--gpu-label", default="4x NVIDIA H200 NVL (SM90, 575 GB HBM3e)")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    raw = json.loads(Path(args.in_json).read_text())
    docs_by_id = {d["id"]: d for d in raw["docs"]}
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    prompt_ids_by_doc: Dict[str, List[int]] = {}
    for did, d in docs_by_id.items():
        s = tok.apply_chat_template([{"role": "user", "content": d["prompt"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        prompt_ids_by_doc[did] = tok.encode(s, add_special_tokens=False)
    ref_ptok = statistics.mean(len(v) for v in prompt_ids_by_doc.values())
    print(f"[Exp BK Score] Mean official prompt tokens = {ref_ptok:.1f}", flush=True)

    # Filter valid replies
    valid_recs = [r for r in raw["records"] if r.get("http_status") == 200 and r.get("reply")]
    print(f"[Exp BK Score] Scoring {len(valid_recs)}/{len(raw['records'])} live 64k completions on 4x H200 NVL...", flush=True)

    t0 = time.perf_counter()
    llm_kw = dict(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
    )
    if args.enforce_eager:
        llm_kw["enforce_eager"] = True
        llm_kw["kernel_config"] = {"enable_flashinfer_autotune": False}
    llm = LLM(**llm_kw)
    load_s = time.perf_counter() - t0

    # Tokenize replies strictly with add_special_tokens=False
    inputs = []
    rep_ids_list = []
    for r in valid_recs:
        p_ids = prompt_ids_by_doc[r["doc_id"]]
        r_ids = tok.encode(r["reply"], add_special_tokens=False)
        rep_ids_list.append(r_ids)
        inputs.append({"prompt_token_ids": p_ids + r_ids})

    # Score in batches of 8 to keep peak memory crisp
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    all_outs = []
    for i in range(0, len(inputs), 8):
        all_outs.extend(llm.generate(inputs[i:i + 8], sp, use_tqdm=False))

    by_ep: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    n_missing = 0
    for r, r_ids, out in zip(valid_recs, rep_ids_list, all_outs):
        d = docs_by_id[r["doc_id"]]
        plen = len(prompt_ids_by_doc[r["doc_id"]])
        plps = out.prompt_logprobs
        regs = []
        ag1 = 0
        for idx, tid in enumerate(r_ids):
            pos = plen + idx
            if pos >= len(plps) or plps[pos] is None:
                n_missing += 1
                continue
            mp = plps[pos]
            best_tid, best_lp = max(((int(tk), float(v.logprob)) for tk, v in mp.items()), key=lambda kv: kv[1])
            if tid not in mp:
                n_missing += 1
                continue
            clp = float(mp[tid].logprob)
            regs.append(max(0.0, best_lp - clp))
            if tid == best_tid:
                ag1 += 1
        needles_ok = sum(1 for _, val in d["pairs"] if str(val) in r["reply"])
        sum_ok = 1 if str(d["sum"]) in r["reply"] else 0
        by_ep[r["tag"]].append({
            "doc_id": r["doc_id"],
            "n_tokens": len(regs),
            "mean_regret": round(statistics.mean(regs), 5) if regs else None,
            "max_spike": round(max(regs), 3) if regs else 0.0,
            "ag1": round(ag1 / max(len(regs), 1), 4),
            "needles_ok": needles_ok,
            "sum_ok": sum_ok,
            "latency_s": r["latency_s"],
            "reported_prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
        })

    summary: Dict[str, Any] = {}
    print(f"\n{'Live Endpoint (64k)':22s} | {'OK':>3s} | {'Needles':>7s} | {'Sums':>4s} | {'MeanReg':>8s} | {'Ag@1':>6s} | {'MaxSpk':>6s} | {'RepPTok':>8s} | {'MedLat':>6s}")
    print("-" * 96)
    for tag in raw["targets"]:
        rows = by_ep.get(tag, [])
        if not rows:
            summary[tag] = {"ok": 0, "error": "no_200_replies"}
            print(f"{tag:22s} | 0/4 | FAILED")
            continue
        tot_n = sum(x["needles_ok"] for x in rows)
        tot_s = sum(x["sum_ok"] for x in rows)
        mean_r = statistics.mean(x["mean_regret"] for x in rows if x["mean_regret"] is not None)
        mean_a = statistics.mean(x["ag1"] for x in rows)
        max_sp = max(x["max_spike"] for x in rows)
        ptoks = [x["reported_prompt_tokens"] for x in rows if x["reported_prompt_tokens"]]
        med_lat = statistics.median(x["latency_s"] for x in rows)
        summary[tag] = {
            "ok": f"{len(rows)}/4",
            "needles_found": f"{tot_n}/{len(rows)*4}",
            "exact_sums": f"{tot_s}/{len(rows)}",
            "mean_regret": round(mean_r, 5),
            "mean_ag1": round(mean_a, 4),
            "max_spike": round(max_sp, 3),
            "reported_prompt_tokens": ptoks[0] if ptoks else None,
            "prompt_token_ratio": round(ptoks[0] / ref_ptok, 4) if ptoks else None,
            "median_latency_s": round(med_lat, 2),
            "per_doc": rows,
        }
        print(
            f"{tag:22s} | {len(rows)}/4 | {tot_n:2d}/{len(rows)*4:2d}   | {tot_s}/{len(rows)}  | "
            f"{mean_r:8.5f} | {mean_a*100:5.1f}% | {max_sp:6.2f} | {str(ptoks[0]) if ptoks else '—':>8s} | {med_lat:5.1f}s",
            flush=True,
        )

    out_payload = {
        "experiment": "suite106_exp_bk_live_64k_openrouter_audit",
        "collected_utc": raw["collected_utc"],
        "referee_gpu": args.gpu_label,
        "official_mean_prompt_tokens": round(ref_ptok, 1),
        "n_missing_tokens": n_missing,
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "endpoints": summary,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Exp BK Score] WROTE {args.out_json} (n_missing={n_missing})", flush=True)


if __name__ == "__main__":
    main()
