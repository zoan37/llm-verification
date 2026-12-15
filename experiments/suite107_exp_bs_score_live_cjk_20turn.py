#!/usr/bin/env python3
"""Suite 107 Exp BS (Part 2 — 510 GB Referee Scorer): Score all live OpenRouter Chinese (CJK)
Engram canary replies and clean 20-turn multi-turn coding session replies with zero missing tokens!

Separately reports per-endpoint `cjk_engram` regret/max-spike (testing whether any live provider
evicts the 94.4 GiB L14 Engram table, which Exp BH showed spikes to 0.10002 on CJK!) and
`multiturn_20` regret/max-spike/tag+fact recall (testing silent history or system-prompt eviction!).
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--gpu-label", default="4x NVIDIA H200 NVL (SM90)")
    ap.add_argument("--raw-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    raw = json.loads(Path(args.raw_json).read_text())
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    task_map = {t["id"]: t for t in raw["tasks"]}
    prompt_ids_map: Dict[str, List[int]] = {}
    for tid, t in task_map.items():
        s = tok.apply_chat_template(t["messages"], tokenize=False, add_generation_prompt=True, thinking=False)
        prompt_ids_map[tid] = tok.encode(s, add_special_tokens=False)

    usable = [r for r in raw["records"] if int(r.get("http_status") or 0) == 200 and r.get("reply")]
    print(f"[Exp BS Score] Usable live replies: {len(usable)}/{len(raw['records'])}", flush=True)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BS Score] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    score_inputs = []
    meta = []
    for r in usable:
        pids = prompt_ids_map[r["task_id"]]
        cids = tok.encode(r["reply"], add_special_tokens=False)
        if not cids:
            continue
        score_inputs.append({"prompt_token_ids": pids + cids})
        meta.append((r, len(pids), cids))

    outs = llm.generate(score_inputs, sp_score, use_tqdm=False)

    by_ep_kind: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    n_missing = 0
    for (r, plen, cids), out in zip(meta, outs):
        plps = out.prompt_logprobs
        regs = []
        ag1 = 0
        for i, cid in enumerate(cids):
            pos = plen + i
            if pos >= len(plps) or plps[pos] is None:
                n_missing += 1
                continue
            mp = plps[pos]
            best_tid, best_lp = max(((int(tk), float(v.logprob)) for tk, v in mp.items()), key=lambda kv: kv[1])
            if cid in mp:
                clp = float(mp[cid].logprob)
            else:
                n_missing += 1
                clp = best_lp - 10.0
            regs.append(max(0.0, best_lp - clp))
            if cid == best_tid:
                ag1 += 1
        t = task_map[r["task_id"]]
        item = {
            "task_id": r["task_id"],
            "n_tokens": len(regs),
            "mean_regret": statistics.mean(regs) if regs else 0.0,
            "ag1": ag1 / max(len(regs), 1),
            "max_spike": max(regs) if regs else 0.0,
            "latency_s": r.get("latency_s"),
        }
        if r["kind"] == "multiturn_20":
            txt = r["reply"]
            item["sys_ok"] = int(t["sys_marker"] in txt)
            item["early_ok"] = int(t["early_fact"][1] in txt)
            item["mid_ok"] = int(t["mid_fact"][1] in txt)
        by_ep_kind[r["tag"]][r["kind"]].append(item)

    endpoints_out: Dict[str, Any] = {}
    print(f"\n{'Endpoint':22s} | {'CJK n':6s} {'CJK Reg':9s} {'CJK Max':8s} | {'MT20 n':6s} {'MT20 Reg':9s} {'MT20 Max':8s} {'Sys/E/M':9s}")
    print("-" * 92)
    for tag in raw["targets"]:
        cjk_items = by_ep_kind[tag].get("cjk_engram", [])
        mt_items = by_ep_kind[tag].get("multiturn_20", [])
        def _agg(items):
            if not items:
                return {"n_replies": 0, "n_tokens": 0, "mean_regret": None, "mean_ag1": None, "max_spike": None}
            tot_tok = sum(x["n_tokens"] for x in items)
            w_reg = sum(x["mean_regret"] * x["n_tokens"] for x in items) / max(tot_tok, 1)
            w_ag1 = sum(x["ag1"] * x["n_tokens"] for x in items) / max(tot_tok, 1)
            out_d = {
                "n_replies": len(items),
                "n_tokens": tot_tok,
                "mean_regret": round(w_reg, 5),
                "mean_ag1": round(w_ag1, 4),
                "median_max_spike": round(statistics.median(x["max_spike"] for x in items), 3),
                "max_spike": round(max(x["max_spike"] for x in items), 3),
            }
            if "sys_ok" in items[0]:
                n_r = len(items)
                out_d["sys_recall"] = f"{sum(x['sys_ok'] for x in items)}/{n_r}"
                out_d["early_recall"] = f"{sum(x['early_ok'] for x in items)}/{n_r}"
                out_d["mid_recall"] = f"{sum(x['mid_ok'] for x in items)}/{n_r}"
            return out_d
        ca = _agg(cjk_items)
        ma = _agg(mt_items)
        endpoints_out[tag] = {"cjk_engram": ca, "multiturn_20": ma}
        cr_s = f"{ca['mean_regret']:.5f}" if ca["mean_regret"] is not None else "—"
        cm_s = f"{ca['max_spike']:.2f}" if ca["max_spike"] is not None else "—"
        mr_s = f"{ma['mean_regret']:.5f}" if ma["mean_regret"] is not None else "—"
        mm_s = f"{ma['max_spike']:.2f}" if ma["max_spike"] is not None else "—"
        rec_s = f"{ma.get('sys_recall','—')}|{ma.get('early_recall','—')}|{ma.get('mid_recall','—')}" if ma["n_replies"] else "—"
        print(f"{tag:22s} | {ca['n_replies']}/6    {cr_s:>9s} {cm_s:>8s} | {ma['n_replies']}/4    {mr_s:>9s} {mm_s:>8s} {rec_s:>9s}", flush=True)

    payload = {
        "experiment": "suite107_exp_bs_live_cjk_and_20turn_scored",
        "collected_utc": raw.get("collected_utc"),
        "referee_gpu": args.gpu_label,
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_total_requests": len(raw["records"]),
        "n_usable_replies": len(usable),
        "n_missing_tokens": n_missing,
        "endpoints": endpoints_out,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(f"\n[Exp BS Score] WROTE {args.out_json} (n_missing={n_missing})", flush=True)


if __name__ == "__main__":
    main()
