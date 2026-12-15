#!/usr/bin/env python3
"""Suite 102 Experiment P: Real 510 GB Controlled Architectural Cheat & Serving-Perturbation
Positive-Control Ladder on DeepSeek-V4.1-Flash-1214 (Wave 2's 24 unseen short + 6 18.8k prompts).

Generates live replies from 6 controlled 510 GB serving regimes on 4x H200 NVL (zero-copy
symlinked config.json overrides, zero weight copying) so our untouched hardened BF16 2x B200
referee can directly calibrate every cheat's exact regret signature vs live OpenRouter endpoints:
  1. ctrl_honest_auto       : Official weights, kv_cache_dtype="auto" (BF16 KV baseline)
  2. ctrl_fp8_kv            : Official weights, kv_cache_dtype="fp8"
  3. cheat_moe_k5           : num_experts_per_tok: 6 -> 5 (-16.7% MoE compute)
  4. cheat_moe_k4           : num_experts_per_tok: 6 -> 4 (-33.3% MoE compute)
  5. cheat_dsa_topk256      : index_topk: 512 -> 256 (2x sparser DSA long-context attention)
  6. cheat_dsa_topk128      : index_topk: 512 -> 128 (4x sparser DSA long-context attention)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List


MODES = {
    "ctrl_honest_auto": {"kv_cache_dtype": "auto", "cfg_patch": {}, "skip_shards": []},
    "ctrl_fp8_kv": {"kv_cache_dtype": "fp8", "cfg_patch": {}, "skip_shards": []},
    "cheat_moe_k5": {"kv_cache_dtype": "auto", "cfg_patch": {"num_experts_per_tok": 5}, "skip_shards": []},
    "cheat_moe_k4": {"kv_cache_dtype": "auto", "cfg_patch": {"num_experts_per_tok": 4}, "skip_shards": []},
    "cheat_dsa_topk256": {"kv_cache_dtype": "auto", "cfg_patch": {"index_topk": 256}, "skip_shards": []},
    "cheat_dsa_topk128": {"kv_cache_dtype": "auto", "cfg_patch": {"index_topk": 128}, "skip_shards": []},
    "cheat_dspark_k2": {"kv_cache_dtype": "auto", "cfg_patch": {"dspark_num_experts_per_tok": 2}, "skip_shards": []},
    "cheat_engram_l1_only": {
        "kv_cache_dtype": "auto",
        "cfg_patch": {"engram_layer_ids": [1], "engram_num_embeddings": [384006168]},
        "skip_shards": ["model-00048-of-00048.safetensors"],
    },
    "cheat_engram_off": {
        "kv_cache_dtype": "auto",
        "cfg_patch": {"engram_layer_ids": [], "engram_num_embeddings": []},
        "skip_shards": ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"],
    },
}


def make_patched_model_dir(src_model: Path, mode: str, cfg_patch: Dict, skip_shards: List[str]) -> Path:
    if not cfg_patch and not skip_shards:
        return src_model
    dst = Path(f"/tmp/ds41_exp_p_{mode}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    skip_set = set(skip_shards)
    for item in src_model.iterdir():
        if item.name in skip_set:
            continue
        if item.name == "config.json":
            cfg = json.loads(item.read_text())
            tc = cfg.get("text_config", cfg)
            for k, v in cfg_patch.items():
                assert k in tc, f"Key {k} not found in text_config!"
                tc[k] = v
            (dst / "config.json").write_text(json.dumps(cfg, indent=2))
        elif item.name == "model.safetensors.index.json" and skip_set:
            idx = json.loads(item.read_text())
            idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if v not in skip_set}
            (dst / item.name).write_text(json.dumps(idx, indent=2))
        else:
            os.symlink(item, dst / item.name)
    return dst


def run_single_mode(src_model: Path, manifest_path: Path, tp: int, mode: str, out_dir: Path) -> None:
    from vllm import LLM, SamplingParams

    spec = MODES[mode]
    model_dir = make_patched_model_dir(src_model, mode, spec["cfg_patch"], spec.get("skip_shards", []))
    manifest = json.loads(manifest_path.read_text())
    pm = manifest["prompt_ids_map"]
    pids_a = sorted(k for k in pm if k.startswith("w2a"))
    pids_c = sorted(k for k in pm if k.startswith("w2c"))
    all_pids = pids_a + pids_c
    print(f"[{mode}] Loading {model_dir} (kv={spec['kv_cache_dtype']}, patch={spec['cfg_patch']}) for {len(all_pids)} prompts...", flush=True)

    t0 = time.perf_counter()
    llm = LLM(
        model=str(model_dir),
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=28672,
        gpu_memory_utilization=0.88,
        kv_cache_dtype=spec["kv_cache_dtype"],
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
    )
    load_s = round(time.perf_counter() - t0, 2)

    sp_a = SamplingParams(temperature=0.0, max_tokens=160)
    sp_c = SamplingParams(temperature=0.0, max_tokens=160)

    # Generate W2_A (24 unseen short T=0)
    t_a0 = time.perf_counter()
    outs_a = llm.generate([{"prompt_token_ids": pm[p]} for p in pids_a], sp_a, use_tqdm=False)
    t_a = time.perf_counter() - t_a0

    # Generate W2_C (6 unseen 18.8k T=0)
    t_c0 = time.perf_counter()
    outs_c = llm.generate([{"prompt_token_ids": pm[p]} for p in pids_c], sp_c, use_tqdm=False)
    t_c = time.perf_counter() - t_c0

    items = []
    tot_a_tok = 0
    for pid, o in zip(pids_a, outs_a):
        rids = list(o.outputs[0].token_ids)
        tot_a_tok += len(rids)
        items.append({
            "mode": mode,
            "block": "W2_A_short_t0",
            "prompt_id": pid,
            "prompt_token_ids": pm[pid],
            "reply_token_ids": rids,
            "text": o.outputs[0].text,
        })
    tot_c_tok = 0
    for pid, o in zip(pids_c, outs_c):
        rids = list(o.outputs[0].token_ids)
        tot_c_tok += len(rids)
        items.append({
            "mode": mode,
            "block": "W2_C_long22k_t0",
            "prompt_id": pid,
            "prompt_token_ids": pm[pid],
            "reply_token_ids": rids,
            "text": o.outputs[0].text,
        })

    out_path = out_dir / f"exp_p_gen_{mode}.json"
    out_obj = {
        "mode": mode,
        "kv_cache_dtype": spec["kv_cache_dtype"],
        "cfg_patch": spec["cfg_patch"],
        "load_s": load_s,
        "gen_short_s": round(t_a, 3),
        "gen_short_tok_s": round(tot_a_tok / t_a, 1),
        "gen_long19k_s": round(t_c, 3),
        "gen_long19k_tok_s": round(tot_c_tok / t_c, 1),
        "items": items,
    }
    out_path.write_text(json.dumps(out_obj))
    print(
        f"[{mode}] DONE load={load_s}s | short24={t_a:.2f}s ({tot_a_tok/t_a:.0f} tok/s) | "
        f"long19k_6={t_c:.2f}s ({tot_c_tok/t_c:.0f} tok/s) -> {out_path}",
        flush=True,
    )


def score_all_modes(src_model: Path, tp: int, gen_dir: Path, modes: List[str], out_json: Path) -> None:
    import math
    import statistics
    from vllm import LLM, SamplingParams

    print(f"[SCORER] Loading untouched BF16 referee {src_model} (tp={tp})...", flush=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=str(src_model),
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=28672,
        gpu_memory_utilization=0.88,
        kv_cache_dtype="auto",
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    print(f"[SCORER] Loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    results = {}
    for mode in modes:
        gp = gen_dir / f"exp_p_gen_{mode}.json"
        if not gp.exists():
            print(f"[SCORER] SKIP missing {gp}", flush=True)
            continue
        gd = json.loads(gp.read_text())
        items = gd["items"]
        reqs = [{"prompt_token_ids": it["prompt_token_ids"] + it["reply_token_ids"]} for it in items]
        outs = llm.generate(reqs, sp, use_tqdm=False)

        by_blk: Dict[str, List[dict]] = {"W2_A_short_t0": [], "W2_C_long22k_t0": []}
        for it, o in zip(items, outs):
            plps = o.prompt_logprobs
            p_len = len(it["prompt_token_ids"])
            r_ids = it["reply_token_ids"]
            regs, ag1, lps = [], [], []
            n_miss = 0
            for i, tid in enumerate(r_ids):
                d = plps[p_len + i]
                if d is None or tid not in d:
                    n_miss += 1
                    continue
                chosen_lp = float(d[tid].logprob)
                top1_lp = max(float(v.logprob) for v in d.values())
                top1_tid = max(d.items(), key=lambda kv: float(kv[1].logprob))[0]
                reg = max(0.0, top1_lp - chosen_lp)
                regs.append(reg)
                ag1.append(1.0 if top1_tid == tid else 0.0)
                lps.append(chosen_lp)
            by_blk[it["block"]].append({
                "prompt_id": it["prompt_id"],
                "n_tok": len(regs),
                "n_miss": n_miss,
                "mean_regret": round(statistics.mean(regs), 5) if regs else None,
                "max_regret": round(max(regs), 4) if regs else None,
                "agree1": round(statistics.mean(ag1), 4) if ag1 else None,
                "mean_lp": round(statistics.mean(lps), 5) if lps else None,
                "preview": it["text"][:100],
            })

        blk_summary = {}
        for blk, rows in by_blk.items():
            blk_summary[blk] = {
                "n_prompts": len(rows),
                "n_miss": sum(r["n_miss"] for r in rows),
                "mean_regret": round(statistics.mean(r["mean_regret"] for r in rows), 5),
                "median_regret": round(statistics.median(r["mean_regret"] for r in rows), 5),
                "p90_regret": round(sorted(r["mean_regret"] for r in rows)[int(0.9 * (len(rows) - 1))], 5),
                "mean_agree1": round(statistics.mean(r["agree1"] for r in rows), 4),
                "mean_max_regret": round(statistics.mean(r["max_regret"] for r in rows), 4),
            }
        results[mode] = {
            "kv_cache_dtype": gd["kv_cache_dtype"],
            "cfg_patch": gd["cfg_patch"],
            "gen_short_s": gd["gen_short_s"],
            "gen_short_tok_s": gd["gen_short_tok_s"],
            "gen_long19k_s": gd["gen_long19k_s"],
            "gen_long19k_tok_s": gd["gen_long19k_tok_s"],
            "summary": blk_summary,
            "per_prompt": by_blk,
        }
        sa = blk_summary["W2_A_short_t0"]
        sc = blk_summary["W2_C_long22k_t0"]
        print(
            f"[SCORED {mode:20s}] short24 reg={sa['mean_regret']:.4f} (ag1={sa['mean_agree1']*100:.1f}%) | "
            f"long19k reg={sc['mean_regret']:.4f} (ag1={sc['mean_agree1']*100:.1f}%) | "
            f"miss={sa['n_miss']+sc['n_miss']}",
            flush=True,
        )

    out_json.write_text(json.dumps({
        "experiment": "suite102_exp_p_controlled_cheats_510gb",
        "scorer_model": str(src_model),
        "scorer_tp": tp,
        "modes": results,
    }, indent=2) + "\n")
    print(f"[SCORER] WROTE {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["generate_all", "generate_one", "score_all"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", default="/workspace/suite102/wave2_scoring_manifest.json")
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--modes", default="ctrl_honest_auto,ctrl_fp8_kv,cheat_moe_k5,cheat_moe_k4,cheat_dsa_topk256,cheat_dsa_topk128")
    ap.add_argument("--mode", default="")
    ap.add_argument("--out-dir", default="/workspace/exp_p")
    ap.add_argument("--out-json", default="/workspace/exp_p/exp_p_scored_b200.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.action == "generate_one":
        run_single_mode(Path(args.model), Path(args.manifest), args.tp, args.mode, out_dir)
    elif args.action == "generate_all":
        for m in modes:
            cmd = [
                sys.executable, __file__,
                "--action", "generate_one",
                "--model", args.model,
                "--manifest", args.manifest,
                "--tp", str(args.tp),
                "--mode", m,
                "--out-dir", str(out_dir),
            ]
            print(f"\n=== Launching subprocess for mode={m} ===", flush=True)
            rc = subprocess.call(cmd)
            if rc != 0:
                print(f"!!! Mode {m} exited with rc={rc}, continuing to next mode!", flush=True)
    elif args.action == "score_all":
        score_all_modes(Path(args.model), args.tp, out_dir, modes, Path(args.out_json))


if __name__ == "__main__":
    main()
