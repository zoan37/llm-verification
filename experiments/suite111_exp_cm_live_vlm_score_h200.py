#!/usr/bin/env python3
"""Suite 111 Exp CM (Phase 2): Local 4x H200 NVL 510 GB VLM Ground-Truth Referee Scoring of Live OpenRouter VLM Providers.

Loads the exact PNG bytes (`chart_pngs_b64`) and live provider completions collected in Phase 1,
generates a local honest 4x H200 NVL baseline on those exact same PNGs, and scores EVERY live
provider's multimodal responses under the honest 510 GB VLM referee (`temperature=0.0`,
`thinking=False`, `enable_prefix_caching=False`, `enforce_eager=True`).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

USER_PROMPT = (
    "Inspect this telemetry bar chart carefully. List every cluster name (ALPHA through FOXTROT) "
    "with its exact numeric bar value, state which cluster is highest and which is lowest, "
    "and compute the exact difference (MAX - MIN)."
)


def _top20(sd: Any) -> List[List[float]]:
    if not sd:
        return []
    return sorted([[int(k), float(v.logprob)] for k, v in sd.items()], key=lambda x: -x[1])[:20]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", default="/workspace/exp_cm_live_vlm_collect.json")
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_cm_live_vlm_scored_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    data = json.loads(Path(args.collect).read_text(encoding="utf-8"))
    metas = data["metas"]
    imgs = [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for b in data["chart_pngs_b64"]]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_PROMPT}]}],
        tokenize=False,
        add_generation_prompt=True,
        thinking=False,
    )

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CM Phase 2] Loaded 510 GB VLM referee in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=180, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # Local honest 4x H200 baseline on the exact same PNG bytes
    local_in = [{"prompt": prompt_str, "multi_modal_data": {"image": im}} for im in imgs]
    local_outs = llm.generate(local_in, sp_gen, use_tqdm=False)
    ref_prompt_tids = [list(o.prompt_token_ids) for o in local_outs]
    local_recs = []
    for i, (o, m) in enumerate(zip(local_outs, metas)):
        txt = o.outputs[0].text
        local_recs.append({
            "chart_idx": i,
            "ok": True,
            "text": txt,
            "prompt_tokens": len(o.prompt_token_ids),
            "val_hits": sum(1 for v in m["values"].values() if str(v) in txt),
            "max_ok": (m["max_cat"] in txt.upper()) and (str(m["max_val"]) in txt),
            "diff_ok": str(m["diff"]) in txt,
            "provider_logged": "local_4x_H200_NVL",
        })
    print(f"[Exp CM Phase 2] Local honest prompt_tokens={len(ref_prompt_tids[0])}, val_hits={np.mean([r['val_hits'] for r in local_recs]):.2f}/6", flush=True)

    # Collect all routes that returned at least 1 HTTP 200 non-empty completion
    routes_to_score: Dict[str, List[Dict[str, Any]]] = {"local_4x_H200_ref": local_recs}
    for route, recs in data["records_by_route"].items():
        oks = [r for r in recs if r.get("ok") and (r.get("text") or "").strip()]
        if oks:
            routes_to_score[route] = oks

    scored: Dict[str, Any] = {}
    for route, recs in routes_to_score.items():
        score_in = [
            {"prompt": prompt_str + r["text"], "multi_modal_data": {"image": imgs[r["chart_idx"]]}}
            for r in recs
        ]
        outs = llm.generate(score_in, sp_score, use_tqdm=False)
        regs, ag1s, per_p_max = [], [], []
        n_miss = 0
        n_pfx_ok = 0
        for r, o in zip(recs, outs):
            rp = ref_prompt_tids[r["chart_idx"]]
            full_tids = list(o.prompt_token_ids)
            plps = o.prompt_logprobs
            start = len(rp)
            if full_tids[:start] == rp:
                n_pfx_ok += 1
            p_regs = []
            for idx, tid in enumerate(full_tids[start:]):
                pos = start + idx
                if pos <= 0 or pos >= len(plps):
                    n_miss += 1
                    continue
                d = plps[pos]
                if not d or tid not in d:
                    n_miss += 1
                    continue
                ref_lp = float(d[tid].logprob)
                ref_top = _top20(d)
                reg = max(0.0, ref_top[0][1] - ref_lp)
                regs.append(reg)
                p_regs.append(reg)
                ag1s.append(1.0 if ref_top[0][0] == tid else 0.0)
            per_p_max.append(max(p_regs) if p_regs else 0.0)

        ptoks = [r.get("prompt_tokens") for r in recs if r.get("prompt_tokens") is not None]
        scored[route] = {
            "n_ok": len(recs),
            "n_tokens": len(regs),
            "n_missing": n_miss,
            "prefix_exact": f"{n_pfx_ok}/{len(recs)}",
            "mean_prompt_tokens": round(float(np.mean(ptoks)), 1) if ptoks else None,
            "mean_regret": round(float(np.mean(regs)), 5) if regs else None,
            "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else None,
            "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else None,
            "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else None,
            "mean_val_hits_of_6": round(float(np.mean([r["val_hits"] for r in recs])), 2),
            "max_ok_rate": f"{sum(1 for r in recs if r['max_ok'])}/{len(recs)}",
            "diff_ok_rate": f"{sum(1 for r in recs if r['diff_ok'])}/{len(recs)}",
            "providers_logged": sorted(set(str(r.get("provider_logged")) for r in recs)),
            "per_chart_regret": [
                round(float(r_max), 3) for r_max in per_p_max
            ],
        }
        st = scored[route]
        print(
            f"  [VLM-LIVE] {route:24s} | ok={st['n_ok']}/4 tok={st['n_tokens']:4d} ptok={str(st['mean_prompt_tokens']):6s} "
            f"| reg={st['mean_regret']:.5f} ag1={st['mean_ag1']*100:5.2f}% medmax={st['median_max_spike']:5.2f} "
            f"| vals={st['mean_val_hits_of_6']:.2f}/6 diff={st['diff_ok_rate']}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite111_exp_cm_live_vlm_scored",
        "gpu": "4x H200 NVL",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "n_charts": len(imgs),
        "local_ref_prompt_tokens": len(ref_prompt_tids[0]),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "collect_summary": data["summary"],
        "scored_routes": scored,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[Exp CM Phase 2] Saved {args.out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
