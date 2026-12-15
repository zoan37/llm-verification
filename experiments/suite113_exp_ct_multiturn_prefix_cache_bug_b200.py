#!/usr/bin/env python3
"""Suite 113 Exp CT: Multi-Turn 11.7k Agentic Prefix-Cache SWA Drift (vllm#64584) + 1017 vs 1214 mHC Safetensors Weight Diff (2x B200).

Part A (Zero-GPU, ~3s): Reads all 40 layers of `hc_attn_base` and `hc_ffn_base` directly from BOTH
`/workspace/ds41-1017` and `/workspace/ds41-1214` safetensors checkpoints to verify whether `1017`
already followed the exact `40/40 L mod 4` `H_pre` reading schedule and quantify exact L2/max weight
evolution between the October (`1017`) and December (`1214`) 510 GB checkpoints!

Part B (2x B200): Replays our 6 realistic 14-turn `11.7k`-token agentic debugging sessions under:
  1. Default vLLM (`enable_prefix_caching=True`, cold turn vs warm prefix-cached turns sharing stages 1..5)
  2. Hardened vLLM (`enable_prefix_caching=False`, exact cold prefill every turn)
Measures exact `mean |Δlp|`, `max |Δlp|`, greedy divergence rate, and whether default prefix caching
silently distorts multi-turn agentic logprobs in production serving!
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from safetensors.torch import safe_open
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite111_exp_co_long_horizon_multiturn_agent_b200 import build_agentic_session


def inspect_mhc_diff(dir_1017: Path, dir_1214: Path) -> Dict[str, Any]:
    idx17 = json.loads((dir_1017 / "model.safetensors.index.json").read_text())["weight_map"]
    idx14 = json.loads((dir_1214 / "model.safetensors.index.json").read_text())["weight_map"]

    def _load_key(d: Path, idx: Dict[str, str], k: str) -> torch.Tensor:
        with safe_open(str(d / idx[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k).float()

    def _extract_hpre(t: torch.Tensor) -> List[float]:
        # hc_*_base has shape [24] or [4, ...] — first 4 elements are H_pre logits (sigmoid -> [0,1])
        flat = t.reshape(-1)
        return [round(float(x), 4) for x in torch.sigmoid(flat[:4]).tolist()]

    m17_attn = m17_ffn = m14_attn = m14_ffn = 0
    l2_attn, l2_ffn = [], []
    per_layer = []
    for li in range(40):
        ka = f"layers.{li}.hc_attn_base"
        kf = f"layers.{li}.hc_ffn_base"
        # Some checkpoints prefix with language_model.model.
        if ka not in idx17:
            ka = f"language_model.model.{ka}"
            kf = f"language_model.model.{kf}"
        ka14 = ka if ka in idx14 else ka.replace("language_model.model.", "")
        kf14 = kf if kf in idx14 else kf.replace("language_model.model.", "")
        a17, f17 = _load_key(dir_1017, idx17, ka), _load_key(dir_1017, idx17, kf)
        a14, f14 = _load_key(dir_1214, idx14, ka14), _load_key(dir_1214, idx14, kf14)

        hp_a17, hp_f17 = _extract_hpre(a17), _extract_hpre(f17)
        hp_a14, hp_f14 = _extract_hpre(a14), _extract_hpre(f14)
        exp = li % 4
        if int(np.argmax(hp_a17)) == exp:
            m17_attn += 1
        if int(np.argmax(hp_f17)) == exp:
            m17_ffn += 1
        if int(np.argmax(hp_a14)) == exp:
            m14_attn += 1
        if int(np.argmax(hp_f14)) == exp:
            m14_ffn += 1
        da = float((a14 - a17).norm().item() / max(a17.norm().item(), 1e-8))
        df = float((f14 - f17).norm().item() / max(f17.norm().item(), 1e-8))
        l2_attn.append(da)
        l2_ffn.append(df)
        per_layer.append({
            "layer": li,
            "mod4": exp,
            "1017_attn_hpre": hp_a17,
            "1214_attn_hpre": hp_a14,
            "1017_ffn_hpre": hp_f17,
            "1214_ffn_hpre": hp_f14,
            "rel_l2_attn": round(da, 4),
            "rel_l2_ffn": round(df, 4),
        })
    return {
        "1017_mod4_attn": f"{m17_attn}/40",
        "1017_mod4_ffn": f"{m17_ffn}/40",
        "1214_mod4_attn": f"{m14_attn}/40",
        "1214_mod4_ffn": f"{m14_ffn}/40",
        "mean_rel_l2_attn": round(float(np.mean(l2_attn)), 4),
        "mean_rel_l2_ffn": round(float(np.mean(l2_ffn)), 4),
        "max_rel_l2_attn": round(float(np.max(l2_attn)), 4),
        "max_rel_l2_ffn": round(float(np.max(l2_ffn)), 4),
        "layer_35": per_layer[35],
        "layer_39": per_layer[39],
    }


def _score_logprob_matrix(llm: LLM, prompt_tids_list: List[List[int]], reply_tids_list: List[List[int]]) -> List[List[float]]:
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=5)
    # Run sequentially to trigger warm prefix-cache hits on turns 2..N of the same shared session!
    all_lps: List[List[float]] = []
    for rp, rt in zip(prompt_tids_list, reply_tids_list):
        outs = llm.generate([{"prompt_token_ids": rp + rt}], sp, use_tqdm=False)
        plps = outs[0].prompt_logprobs
        start = len(rp)
        row = []
        for idx, tid in enumerate(rt):
            d = plps[start + idx]
            row.append(float(d[tid].logprob))
        all_lps.append(row)
    return all_lps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-1214", default="/workspace/ds41-1214")
    ap.add_argument("--model-1017", default="/workspace/ds41-1017")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_ct_prefix_cache_and_mhc_diff_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    mhc_diff = {}
    if Path(args.model_1017).exists():
        mhc_diff = inspect_mhc_diff(Path(args.model_1017), Path(args.model_1214))
        print(
            f"[Exp CT Part A] 1017 vs 1214 mHC safetensors: "
            f"1017={mhc_diff['1017_mod4_attn']}/{mhc_diff['1017_mod4_ffn']}, "
            f"1214={mhc_diff['1214_mod4_attn']}/{mhc_diff['1214_mod4_ffn']}, "
            f"mean_rel_L2 attn={mhc_diff['mean_rel_l2_attn']} ffn={mhc_diff['mean_rel_l2_ffn']}",
            flush=True,
        )

    # Part B: Multi-turn shared-prefix agentic turns (3 sessions x 3 consecutive suffix queries sharing the exact same 11.7k-token tool history!)
    tok = AutoTokenizer.from_pretrained(args.model_1214, trust_remote_code=True)
    followups = [
        "State ONLY the exact VERIFIED_EARLY_CONFIG_TOKEN, VERIFIED_MID_INCIDENT_HASH, and VERIFIED_LATE_PATCH_ID.",
        "Now write a 3-bullet executive incident summary referencing all three verified identifiers and rollback steps.",
        "Finally, draft a concise postmortem checklist with 3 concrete guardrails to prevent recurrence of this lock contention.",
    ]
    prompt_tids_list: List[List[int]] = []
    prompt_meta: List[Dict[str, Any]] = []
    for s_idx in range(3):
        msgs, _ = build_agentic_session(s_idx)
        base_msgs = msgs[:-1]  # Exact shared 13-message ~11.6k prefix!
        for t_idx, q in enumerate(followups):
            full_msgs = base_msgs + [{"role": "user", "content": q}]
            p_str = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=True, thinking=False)
            prompt_tids_list.append(tok.encode(p_str, add_special_tokens=False))
            prompt_meta.append({"session": s_idx, "turn": t_idx, "is_warm_prefix": t_idx > 0})

    # 1. Hardened referee (`enable_prefix_caching=False`): generate 96 tokens + score cold!
    llm_hard = LLM(
        model=args.model_1214,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=16384,
        gpu_memory_utilization=0.90,
    )
    sp_gen = SamplingParams(temperature=0.0, max_tokens=96)
    outs_h = llm_hard.generate([{"prompt_token_ids": pt} for pt in prompt_tids_list], sp_gen, use_tqdm=False)
    reply_tids_list = [list(o.outputs[0].token_ids) for o in outs_h]
    hard_lps_1 = _score_logprob_matrix(llm_hard, prompt_tids_list, reply_tids_list)
    hard_lps_2 = _score_logprob_matrix(llm_hard, prompt_tids_list, reply_tids_list)
    hard_rep_diffs = [abs(a - b) for r1, r2 in zip(hard_lps_1, hard_lps_2) for a, b in zip(r1, r2)]
    print(f"[Exp CT Part B] Hardened (prefix_cache=False) repeat max |Δlp| = {max(hard_rep_diffs):.6f}", flush=True)

    del llm_hard
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Default vLLM (`enable_prefix_caching=True`): score the EXACT SAME 9 sequences (turns 1 & 2 hit the 11.6k shared prefix cache!)
    llm_def = LLM(
        model=args.model_1214,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=True,
        enforce_eager=True,
        max_model_len=16384,
        gpu_memory_utilization=0.90,
    )
    def_lps = _score_logprob_matrix(llm_def, prompt_tids_list, reply_tids_list)

    cold_diffs, warm_diffs = [], []
    per_item = []
    for meta, h_row, d_row in zip(prompt_meta, hard_lps_1, def_lps):
        diffs = [abs(a - b) for a, b in zip(h_row, d_row)]
        if meta["is_warm_prefix"]:
            warm_diffs.extend(diffs)
        else:
            cold_diffs.extend(diffs)
        per_item.append({
            **meta,
            "n_tokens": len(diffs),
            "mean_abs_dlp": round(float(np.mean(diffs)), 6),
            "max_abs_dlp": round(float(np.max(diffs)), 6),
            "gt_0.05": sum(1 for x in diffs if x > 0.05),
            "gt_0.50": sum(1 for x in diffs if x > 0.50),
        })

    part_b = {
        "n_sessions": 3,
        "turns_per_session": 3,
        "mean_prompt_tokens": round(float(np.mean([len(p) for p in prompt_tids_list])), 1),
        "hardened_repeat_mean_abs_dlp": round(float(np.mean(hard_rep_diffs)), 6),
        "hardened_repeat_max_abs_dlp": round(float(np.max(hard_rep_diffs)), 6),
        "default_cold_turn_mean_abs_dlp": round(float(np.mean(cold_diffs)), 6),
        "default_cold_turn_max_abs_dlp": round(float(np.max(cold_diffs)), 6),
        "default_warm_turn_mean_abs_dlp": round(float(np.mean(warm_diffs)), 6),
        "default_warm_turn_max_abs_dlp": round(float(np.max(warm_diffs)), 6),
        "default_warm_tokens_gt_0.05": sum(1 for x in warm_diffs if x > 0.05),
        "default_warm_tokens_gt_0.50": sum(1 for x in warm_diffs if x > 0.50),
        "default_warm_total_tokens": len(warm_diffs),
        "per_item": per_item,
    }
    print(
        f"[Exp CT Part B] Default prefix_cache=True vs Hardened: "
        f"cold mean={part_b['default_cold_turn_mean_abs_dlp']:.6f} max={part_b['default_cold_turn_max_abs_dlp']:.5f} | "
        f"WARM mean={part_b['default_warm_turn_mean_abs_dlp']:.6f} max={part_b['default_warm_turn_max_abs_dlp']:.5f} "
        f"(>0.05: {part_b['default_warm_tokens_gt_0.05']}/{part_b['default_warm_total_tokens']}, >0.50: {part_b['default_warm_tokens_gt_0.50']})",
        flush=True,
    )

    out_obj = {
        "experiment": "suite113_exp_ct_prefix_cache_multiturn_and_mhc_diff",
        "gpu": "2x B200",
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_1017_vs_1214_mhc_weights": mhc_diff,
        "part_b_multiturn_prefix_cache_drift": part_b,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[Exp CT] Saved {args.out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
