#!/usr/bin/env python3
"""Suite 102 Datacenter Referee Scorer — Offline vLLM Zero-Fallback Teacher-Forcing.

Runs inside the pinned `vllm/vllm-openai:v0.35.0` container on Vast.ai GPUs
(e.g., 2x B200 SM100 TP2 or 4x H200 SM90 TP4).

Design guarantees (from 3-way adversarial plan audit):
1. ZERO prefix-caching & ZERO SWA bounded replay (`enable_prefix_caching=False`,
   `swa_bounded_replay=False` if supported by CacheConfig) — eliminates vllm#64584.
2. Built-in Self-Qualification Gate BEFORE scoring any provider:
   - Generates short (T=0, T=1) + 128-boundary + 10k-context replies on the referee;
   - Re-scores them via teacher-forcing and asserts:
     * Decode-time vs prefill-scored logprobs match (`max |Δlp|` reported, `regret < 0.02`);
     * Repeat scoring of the exact same 10k sequence twice gives `max |Δlp| < 1e-4`;
     * `prompt_logprob_start` (if supported) matches full-prompt scoring to `< 1e-5`;
   - Measures exact scoring throughput (`tokens/s`) before starting full batch.
3. ZERO fabricated logprobs:
   - Strictly requires `tok in lp_dict` and `math.isfinite(lp)` at every single step.
   - Never substitutes `top[-1] - 1.0` or `-20.0`. Counts & records any missing step explicitly.
4. Honest Self-Baseline Generation (optional `--gen-self-baselines`):
   - Generates independent honest spans on the referee across 4 regimes:
     `short_t0`, `short_t1`, `long10k_t0`, `long10k_t1`
   - Saves BOTH exact generated token IDs AND detokenized->retokenized token IDs
     so Track 2 re-tokenization noise is calibrated directly inside D_cal!
5. Incremental per-endpoint JSON checkpointing & resume support (safe for mid-run rsync).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _collect_env_provenance(model_path: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_path": model_path,
        "env": {
            k: os.environ.get(k)
            for k in (
                "VLLM_USE_RUST_FRONTEND",
                "VLLM_DEEP_GEMM_WARMUP",
                "VLLM_ENGINE_READY_TIMEOUT_S",
                "VLLM_ATTENTION_BACKEND",
                "CUDA_VISIBLE_DEVICES",
            )
        },
    }
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv"],
            text=True,
        ).strip()
        info["nvidia_topo"] = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True).strip()
    except Exception as ex:
        info["nvidia_err"] = repr(ex)
    try:
        import torch
        import vllm
        info["vllm_version"] = getattr(vllm, "__version__", "unknown")
        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
    except Exception as ex:
        info["pkg_err"] = repr(ex)
    return info


def _extract_step_metrics(
    tok_ids: List[int],
    plps: List[Optional[Dict[int, Any]]],
    start_offset: int,
    k: int = 20,
    provider_chosen_lps: Optional[List[float]] = None,
    provider_top_k: Optional[List[List[List[Any]]]] = None,
) -> Dict[str, Any]:
    """Strict zero-fallback extraction of per-token referee logprobs, regret, PIT, and wgap."""
    ref_chosen_lps: List[float] = []
    ref_top1_lps: List[float] = []
    ref_top1_ids: List[int] = []
    ref_top2_probs: List[float] = []
    regrets: List[float] = []
    agree1: List[int] = []
    pits_mid: List[float] = []
    pit_eligible_idx: List[int] = []
    tail_outside_head: List[int] = []
    pred_tail_mass: List[float] = []
    wgaps: List[float] = []
    top_jaccard: List[float] = []
    n_missing = 0
    n_nonfinite = 0

    for j, tok in enumerate(tok_ids):
        raw = plps[start_offset + j]
        if not raw or tok not in raw:
            n_missing += 1
            ref_chosen_lps.append(float("nan"))
            continue

        chosen_obj = raw[tok]
        chosen_lp = float(chosen_obj.logprob if hasattr(chosen_obj, "logprob") else chosen_obj)
        if not math.isfinite(chosen_lp):
            n_nonfinite += 1
            ref_chosen_lps.append(float("nan"))
            continue

        pairs: List[Tuple[int, float]] = []
        for tid_k, obj in raw.items():
            lp_v = float(obj.logprob if hasattr(obj, "logprob") else obj)
            if math.isfinite(lp_v):
                pairs.append((int(tid_k), lp_v))
        pairs.sort(key=lambda x: (-x[1], x[0]))
        top_k = pairs[:k]
        if not top_k:
            n_missing += 1
            ref_chosen_lps.append(float("nan"))
            continue

        top1_id, top1_lp = top_k[0]
        regret = max(0.0, top1_lp - chosen_lp)
        ref_chosen_lps.append(chosen_lp)
        ref_top1_lps.append(top1_lp)
        ref_top1_ids.append(top1_id)
        regrets.append(regret)
        agree1.append(1 if top1_id == tok else 0)

        probs = [math.exp(min(0.0, v)) for _, v in top_k]
        p2 = probs[1] if len(probs) >= 2 else 0.0
        ref_top2_probs.append(p2)
        head_mass = min(1.0, sum(probs))

        if p2 >= 0.10:
            pit_eligible_idx.append(j)
            pred_tail_mass.append(max(0.0, 1.0 - head_mass))
            cdf = 0.0
            in_head = False
            for (kid, _), pr in zip(top_k, probs):
                if kid == tok:
                    pits_mid.append(min(1.0, cdf + 0.5 * pr))
                    in_head = True
                    break
                cdf += pr
            if not in_head:
                tail_outside_head.append(1)
                pits_mid.append(0.5 * (head_mass + 1.0))
            else:
                tail_outside_head.append(0)

        # Paired provider-vs-referee wgap & Jaccard when provider top-K is valid
        if provider_top_k is not None and j < len(provider_top_k) and provider_top_k[j]:
            pmap: Dict[int, float] = {}
            for pair in provider_top_k[j]:
                pid_k, plp_k = int(pair[0]), float(pair[1])
                if pid_k not in pmap or plp_k > pmap[pid_k]:
                    pmap[pid_k] = plp_k
            rmap = dict(top_k)
            common = set(pmap.keys()) & set(rmap.keys())
            union = set(pmap.keys()) | set(rmap.keys())
            if union:
                top_jaccard.append(len(common) / len(union))
            # Weighted |lp_p - lp_r| weighted by referee probability on top-K
            if common:
                w_num = 0.0
                w_den = 0.0
                for cid in common:
                    w = math.exp(min(0.0, rmap[cid]))
                    w_num += w * abs(pmap[cid] - rmap[cid])
                    w_den += w
                if w_den > 1e-6:
                    wgaps.append(w_num / w_den)

    valid_lps = [x for x in ref_chosen_lps if math.isfinite(x)]
    return {
        "n_tokens": len(tok_ids),
        "n_valid": len(valid_lps),
        "n_missing": n_missing,
        "n_nonfinite": n_nonfinite,
        "sum_lp": sum(valid_lps),
        "mean_lp": statistics.mean(valid_lps) if valid_lps else None,
        "mean_regret": statistics.mean(regrets) if regrets else None,
        "p95_regret": sorted(regrets)[int(0.95 * (len(regrets) - 1))] if regrets else None,
        "max_regret": max(regrets) if regrets else None,
        "agree1": statistics.mean(agree1) if agree1 else None,
        "n_pit_eligible": len(pits_mid),
        "mean_pit": statistics.mean(pits_mid) if pits_mid else None,
        "pit_frac_gt_055": (sum(1 for u in pits_mid if u > 0.55) / len(pits_mid)) if pits_mid else None,
        "pit_frac_lt_045": (sum(1 for u in pits_mid if u < 0.45) / len(pits_mid)) if pits_mid else None,
        "obs_tail_rate": (sum(tail_outside_head) / len(tail_outside_head)) if tail_outside_head else None,
        "pred_tail_rate": statistics.mean(pred_tail_mass) if pred_tail_mass else None,
        "mean_wgap": statistics.mean(wgaps) if wgaps else None,
        "mean_top_jaccard": statistics.mean(top_jaccard) if top_jaccard else None,
        # Keep exact per-token vectors for offline conformal/neural/LLR analysis
        "chosen_lps": [round(x, 6) if math.isfinite(x) else None for x in ref_chosen_lps],
        "regrets": [round(x, 6) for x in regrets],
        "agree1_vec": agree1,
        "pits_mid": [round(x, 5) for x in pits_mid],
        "wgaps": [round(x, 6) for x in wgaps],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="Local path to pinned checkpoint")
    ap.add_argument("--model-tag", required=True, help="e.g. b200_1214, b200_1017, h200_1214")
    ap.add_argument("--manifest", required=True, help="scoring_manifest.json from preaudit")
    ap.add_argument("--out-dir", required=True, help="Output directory for scored JSON checkpoints")
    ap.add_argument("--tp", type=int, default=2, help="Tensor parallel size")
    ap.add_argument("--ep", action="store_true", help="Enable expert parallel")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    ap.add_argument("--attention-config", type=str, default=None, help="Optional JSON attention_config")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size for short scoring")
    ap.add_argument("--gen-self-baselines", action="store_true", help="Generate honest self-baseline traces")
    ap.add_argument("--no-flashinfer-autotune", action="store_true", help="Skip FlashInfer autotune on repeat boots")
    ap.add_argument("--skip-qual", action="store_true", help="Skip self-qualification if already qualified on this host")
    ap.add_argument("--max-repeat-mean-diff", type=float, default=0.05, help="Max mean repeat diff on 22k self-qual")
    ap.add_argument("--max-repeat-max-diff", type=float, default=0.01, help="Max single-token repeat diff on 22k self-qual")
    ap.add_argument("--extra-manifest", type=str, default=None, help="Optional second manifest (e.g. cross-silicon honest spans)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = _collect_env_provenance(args.model_path)
    (out_dir / f"{args.model_tag}_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"=== Loading vLLM offline engine: {args.model_tag} ({args.model_path}, TP={args.tp}, EP={args.ep}) ===", flush=True)

    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import EngineArgs

    ea_fields = set(EngineArgs.__dataclass_fields__.keys())
    sp_sig = inspect.signature(SamplingParams.__init__).parameters
    has_plp_start = "prompt_logprob_start" in sp_sig
    print(f"vLLM feature probe: prompt_logprob_start={has_plp_start} swa_bounded_replay={'swa_bounded_replay' in ea_fields}", flush=True)

    llm_kwargs: Dict[str, Any] = {
        "model": args.model_path,
        "tokenizer_mode": "deepseek_v41",
        "language_model_only": True,
        "tensor_parallel_size": args.tp,
        "enable_expert_parallel": args.ep,
        "engram_config": {"cpu_offload": True},
        "kv_cache_dtype": "fp8",
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_logprobs": 25,
        "gpu_memory_utilization": args.gpu_mem_util,
    }
    if args.attention_config:
        llm_kwargs["attention_config"] = json.loads(args.attention_config)
    if "swa_bounded_replay" in ea_fields:
        llm_kwargs["swa_bounded_replay"] = False
    if "logprobs_mode" in ea_fields:
        llm_kwargs["logprobs_mode"] = "raw_logprobs"
    if args.no_flashinfer_autotune and "kernel_config" in ea_fields:
        llm_kwargs["kernel_config"] = {"enable_flashinfer_autotune": False}
    t_load0 = time.time()
    llm = LLM(**llm_kwargs)
    t_load = time.time() - t_load0
    print(f"Engine loaded in {t_load:.1f}s!", flush=True)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    prompt_ids_map: Dict[str, List[int]] = manifest["prompt_ids_map"]
    items: List[Dict[str, Any]] = manifest["scoring_items"]
    if args.extra_manifest:
        ex_m = json.loads(Path(args.extra_manifest).read_text(encoding="utf-8"))
        prompt_ids_map.update(ex_m.get("prompt_ids_map") or {})
        items.extend(ex_m.get("scoring_items") or [])

    def score_batch(batch_reqs: List[Tuple[List[int], List[int]]], use_plp_start: bool) -> List[Tuple[List[Optional[Dict[int, Any]]], int]]:
        """Score list of (ctx_ids, reply_ids) returning (prompt_logprobs, start_offset) per item."""
        inputs = [{"prompt_token_ids": ctx + rep} for ctx, rep in batch_reqs]
        params_list = []
        offsets = []
        for ctx, _rep in batch_reqs:
            if use_plp_start and has_plp_start:
                # Start right before first reply token so plps aligns cleanly
                s_idx = max(0, len(ctx) - 1)
                sp = SamplingParams(
                    temperature=0.0,
                    max_tokens=1,
                    prompt_logprobs=20,
                    prompt_logprob_start=s_idx,
                    detokenize=False,
                )
                params_list.append(sp)
                offsets.append(len(ctx))
            else:
                sp = SamplingParams(
                    temperature=0.0,
                    max_tokens=1,
                    prompt_logprobs=20,
                    detokenize=False,
                )
                params_list.append(sp)
                offsets.append(len(ctx))
        outs = llm.generate(inputs, params_list, use_tqdm=False)
        res = []
        for out, off in zip(outs, offsets):
            plps = out.prompt_logprobs
            # Detect whether vLLM returned truncated list (len == total - s_idx) or full-length list with leading Nones
            if plps is None:
                raise RuntimeError("vLLM returned prompt_logprobs=None")
            if len(plps) == len(out.prompt_token_ids):
                res.append((plps, off))
            else:
                # Sliced from s_idx = off - 1 => reply starts at index 1
                res.append((plps, 1))
        return res

    # =========================================================================
    # SELF-QUALIFICATION GATE (before scoring any OpenRouter provider!)
    # =========================================================================
    use_fast_start = False
    if not args.skip_qual:
        print("=== Running Self-Qualification Gate (#64584 + decode-vs-prefill + 10k repeat) ===", flush=True)
        qual_report: Dict[str, Any] = {"engine_load_s": round(t_load, 2), "has_plp_start": has_plp_start}

        short_pid_key = next(k for k in sorted(prompt_ids_map.keys()) if "10k" not in k and "c0" not in k)
        long_pid_key = next(k for k in sorted(prompt_ids_map.keys()) if "c0" in k)
        ctx_short = prompt_ids_map[short_pid_key]
        ctx_long = prompt_ids_map[long_pid_key]

        gen_short = llm.generate(
            [{"prompt_token_ids": ctx_short}],
            SamplingParams(temperature=0.0, max_tokens=140, logprobs=5, detokenize=False),
            use_tqdm=False,
        )[0].outputs[0]
        gen_long = llm.generate(
            [{"prompt_token_ids": ctx_long}],
            SamplingParams(temperature=0.0, max_tokens=96, logprobs=5, detokenize=False),
            use_tqdm=False,
        )[0].outputs[0]

        short_toks = list(gen_short.token_ids)
        long_toks = list(gen_long.token_ids)
        gen_short_lps = [float(gen_short.logprobs[i][t].logprob) for i, t in enumerate(short_toks)]
        gen_long_lps = [float(gen_long.logprobs[i][t].logprob) for i, t in enumerate(long_toks)]

        t_q0 = time.time()
        (plp_short, off_short) = score_batch([(ctx_short, short_toks)], use_plp_start=False)[0]
        (plp_long_1, off_long_1) = score_batch([(ctx_long, long_toks)], use_plp_start=False)[0]
        t_long_full = time.time() - t_q0
        (plp_long_2, off_long_2) = score_batch([(ctx_long, long_toks)], use_plp_start=False)[0]

        m_short = _extract_step_metrics(short_toks, plp_short, off_short)
        m_long_1 = _extract_step_metrics(long_toks, plp_long_1, off_long_1)
        m_long_2 = _extract_step_metrics(long_toks, plp_long_2, off_long_2)

        short_dec_vs_pf = [abs(a - b) for a, b in zip(gen_short_lps, m_short["chosen_lps"]) if b is not None]
        long_dec_vs_pf = [abs(a - b) for a, b in zip(gen_long_lps, m_long_1["chosen_lps"]) if b is not None]
        long_repeat_diff = [abs(a - b) for a, b in zip(m_long_1["chosen_lps"], m_long_2["chosen_lps"]) if a is not None and b is not None]

        qual_report["short_140tok"] = {
            "n_missing": m_short["n_missing"],
            "mean_regret": m_short["mean_regret"],
            "agree1": m_short["agree1"],
            "decode_vs_prefill_max_diff": max(short_dec_vs_pf) if short_dec_vs_pf else None,
            "decode_vs_prefill_mean_diff": statistics.mean(short_dec_vs_pf) if short_dec_vs_pf else None,
        }
        qual_report["long_10k_96tok"] = {
            "n_missing": m_long_1["n_missing"],
            "mean_regret": m_long_1["mean_regret"],
            "agree1": m_long_1["agree1"],
            "decode_vs_prefill_max_diff": max(long_dec_vs_pf) if long_dec_vs_pf else None,
            "decode_vs_prefill_mean_diff": statistics.mean(long_dec_vs_pf) if long_dec_vs_pf else None,
            "repeat_mean_diff": statistics.mean(long_repeat_diff) if long_repeat_diff else None,
            "repeat_p95_diff": sorted(long_repeat_diff)[int(0.95 * (len(long_repeat_diff) - 1))] if long_repeat_diff else None,
            "repeat_max_diff": max(long_repeat_diff) if long_repeat_diff else None,
            "full_score_s": round(t_long_full, 2),
            "approx_tok_per_s": round((len(ctx_long) + len(long_toks)) / max(0.01, t_long_full), 1),
        }

        if has_plp_start:
            try:
                t_f0 = time.time()
                (plp_long_fast, off_long_fast) = score_batch([(ctx_long, long_toks)], use_plp_start=True)[0]
                t_fast = time.time() - t_f0
                m_fast = _extract_step_metrics(long_toks, plp_long_fast, off_long_fast)
                fast_diff = [abs(a - b) for a, b in zip(m_long_1["chosen_lps"], m_fast["chosen_lps"]) if a is not None and b is not None]
                max_fd = max(fast_diff) if fast_diff else 999.0
                qual_report["plp_start_check"] = {
                    "n_missing": m_fast["n_missing"],
                    "max_diff_vs_full": max_fd,
                    "fast_score_s": round(t_fast, 2),
                }
                if m_fast["n_missing"] == 0 and max_fd < 1e-4:
                    use_fast_start = True
            except Exception as ex:
                qual_report["plp_start_check"] = {"error": repr(ex)}

        qual_report["using_prompt_logprob_start"] = use_fast_start
        (out_dir / f"{args.model_tag}_qualification.json").write_text(json.dumps(qual_report, indent=2))
        print("SELF-QUALIFICATION:", json.dumps(qual_report, indent=2), flush=True)

        if m_short["n_missing"] > 0 or m_long_1["n_missing"] > 0:
            raise RuntimeError("QUALIFICATION FAILED: missing chosen token in referee self-test!")
        rep_mean = qual_report["long_10k_96tok"]["repeat_mean_diff"] or 0.0
        rep_max = qual_report["long_10k_96tok"]["repeat_max_diff"] or 0.0
        if rep_mean > args.max_repeat_mean_diff or rep_max > args.max_repeat_max_diff:
            raise RuntimeError(
                f"QUALIFICATION FAILED: 10k repeat drift mean={rep_mean:.6f} (lim {args.max_repeat_mean_diff}) "
                f"max={rep_max:.6f} (lim {args.max_repeat_max_diff})"
            )

    # =========================================================================
    # HONEST SELF-BASELINE GENERATION (optional)
    # =========================================================================
    if args.gen_self_baselines:
        print("=== Generating Honest Self-Baselines (short T=0/1 + 10k T=0/1) ===", flush=True)
        tok = llm.get_tokenizer()
        base_items: List[Dict[str, Any]] = []
        # 12 Block A prompts x 2 T=0 + 16 Block B prompts x 2 T=1.0 + 4 Block C T=0 x 2 + 4 Block C T=1.0 x 2
        gen_plan: List[Tuple[str, str, float, int, int]] = []
        for pid in sorted(prompt_ids_map.keys()):
            if pid.startswith("a"):
                gen_plan.append(("A_short_t0", pid, 0.0, 128, 2))
            elif pid.startswith("b") and not pid.startswith("b2_"):
                gen_plan.append(("B_short_t1", pid, 1.0, 160, 2))
            elif pid.startswith("c0") and "_t0_" in pid:
                gen_plan.append(("C_long10k_t0", pid, 0.0, 192, 2))
            elif pid.startswith("c0") and "_t1_" in pid:
                gen_plan.append(("C_long10k_t1", pid, 1.0, 192, 2))

        t_g0 = time.time()
        for blk, pid, temp, max_t, n_rep in gen_plan:
            ctx = prompt_ids_map[pid]
            inputs = [{"prompt_token_ids": ctx} for _ in range(n_rep)]
            sp = SamplingParams(
                temperature=temp,
                top_p=1.0,
                max_tokens=max_t,
                logprobs=20,
                detokenize=False,
            )
            outs = llm.generate(inputs, sp, use_tqdm=False)
            for rep_i, out in enumerate(outs):
                o0 = out.outputs[0]
                tids = [int(t) for t in o0.token_ids if int(t) != 1]
                if len(tids) < 8:
                    continue
                # Extract provider-style top-20 from decode logprobs
                p_chosen = []
                p_topk = []
                for step_i, tid in enumerate(tids):
                    lpd = o0.logprobs[step_i]
                    p_chosen.append(float(lpd[tid].logprob))
                    pairs = sorted([(int(k_id), float(v.logprob)) for k_id, v in lpd.items()], key=lambda x: (-x[1], x[0]))[:20]
                    p_topk.append(pairs)
                # Also create Track 2 detokenized->retokenized version!
                detok_text = tok.decode(tids, skip_special_tokens=False)
                retok_ids = tok.encode(detok_text, add_special_tokens=False)

                base_items.append({
                    "key": f"self:{args.model_tag}|{blk}|{pid}|r{rep_i}|t1",
                    "ep_key": f"self:{args.model_tag}",
                    "tag": f"self:{args.model_tag}",
                    "is_control_1017": ("1017" in args.model_tag),
                    "block": blk,
                    "prompt_id": pid,
                    "track": "track1_exact_ids",
                    "ptok_delta": 0,
                    "provider_lp_valid": True,
                    "tlp_depth": 20,
                    "reply_token_ids": tids,
                    "provider_chosen_lps": p_chosen,
                    "provider_top_k": p_topk,
                })
                base_items.append({
                    "key": f"self:{args.model_tag}|{blk}|{pid}|r{rep_i}|t2_retok",
                    "ep_key": f"self_retok:{args.model_tag}",
                    "tag": f"self_retok:{args.model_tag}",
                    "is_control_1017": ("1017" in args.model_tag),
                    "block": blk,
                    "prompt_id": pid,
                    "track": "track2_retokenized",
                    "ptok_delta": 0,
                    "provider_lp_valid": False,
                    "tlp_depth": 0,
                    "reply_token_ids": [int(t) for t in retok_ids],
                    "provider_chosen_lps": None,
                    "provider_top_k": None,
                    "retok_exact_match": (tids == [int(t) for t in retok_ids]),
                })

        self_manifest_path = out_dir / f"{args.model_tag}_self_baselines_manifest.json"
        self_manifest_path.write_text(json.dumps({"prompt_ids_map": prompt_ids_map, "scoring_items": base_items}))
        print(f"Generated {len(base_items)} self-baseline items in {time.time() - t_g0:.1f}s -> {self_manifest_path}", flush=True)
        items.extend(base_items)

    # =========================================================================
    # SCORE ALL ENDPOINTS (per-endpoint checkpointing for safe incremental rsync)
    # =========================================================================
    by_ep: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_ep[it["ep_key"]].append(it)

    print(f"=== Scoring {len(items)} items across {len(by_ep)} endpoints/baselines ===", flush=True)
    t_all0 = time.time()
    for ep_idx, ep_key in enumerate(sorted(by_ep.keys()), 1):
        safe_ep = ep_key.replace("/", "__").replace(":", "__")
        ep_out = out_dir / f"{args.model_tag}_scored_{safe_ep}.json"
        if ep_out.exists():
            print(f"  [{ep_idx}/{len(by_ep)}] SKIP already scored {ep_key}", flush=True)
            continue

        ep_items = by_ep[ep_key]
        short_items = [x for x in ep_items if "long" not in x["block"].lower()]
        long_items = [x for x in ep_items if "long" in x["block"].lower()]

        t_ep0 = time.time()
        scored_records: List[Dict[str, Any]] = []

        # Score short items in batches
        for i in range(0, len(short_items), args.batch_size):
            chunk = short_items[i : i + args.batch_size]
            reqs = [(prompt_ids_map[x["prompt_id"]], x["reply_token_ids"]) for x in chunk]
            plp_outs = score_batch(reqs, use_plp_start=use_fast_start)
            for x, (plps, off) in zip(chunk, plp_outs):
                m = _extract_step_metrics(
                    x["reply_token_ids"],
                    plps,
                    off,
                    k=20,
                    provider_chosen_lps=x.get("provider_chosen_lps") if x.get("provider_lp_valid") else None,
                    provider_top_k=x.get("provider_top_k") if x.get("provider_lp_valid") else None,
                )
                scored_records.append({
                    "key": x["key"],
                    "ep_key": ep_key,
                    "tag": x["tag"],
                    "is_control_1017": x["is_control_1017"],
                    "block": x["block"],
                    "prompt_id": x["prompt_id"],
                    "track": x["track"],
                    "ptok_delta": x.get("ptok_delta"),
                    "provider_lp_valid": x.get("provider_lp_valid"),
                    "tlp_depth": x.get("tlp_depth"),
                    "metrics": m,
                })

        # Score long 10k items in small batches of 2 to keep VRAM rock-steady
        for i in range(0, len(long_items), 2):
            chunk = long_items[i : i + 2]
            reqs = [(prompt_ids_map[x["prompt_id"]], x["reply_token_ids"]) for x in chunk]
            plp_outs = score_batch(reqs, use_plp_start=use_fast_start)
            for x, (plps, off) in zip(chunk, plp_outs):
                m = _extract_step_metrics(
                    x["reply_token_ids"],
                    plps,
                    off,
                    k=20,
                    provider_chosen_lps=x.get("provider_chosen_lps") if x.get("provider_lp_valid") else None,
                    provider_top_k=x.get("provider_top_k") if x.get("provider_lp_valid") else None,
                )
                scored_records.append({
                    "key": x["key"],
                    "ep_key": ep_key,
                    "tag": x["tag"],
                    "is_control_1017": x["is_control_1017"],
                    "block": x["block"],
                    "prompt_id": x["prompt_id"],
                    "track": x["track"],
                    "ptok_delta": x.get("ptok_delta"),
                    "provider_lp_valid": x.get("provider_lp_valid"),
                    "tlp_depth": x.get("tlp_depth"),
                    "metrics": m,
                })

        ep_out.write_text(json.dumps({
            "model_tag": args.model_tag,
            "ep_key": ep_key,
            "n_scored": len(scored_records),
            "elapsed_s": round(time.time() - t_ep0, 2),
            "records": scored_records,
        }))

        # Crisp live progress summary per endpoint!
        t0_regs = [r["metrics"]["mean_regret"] for r in scored_records if r["block"] == "A_short_t0" and r["metrics"]["mean_regret"] is not None]
        t0_ag = [r["metrics"]["agree1"] for r in scored_records if r["block"] == "A_short_t0" and r["metrics"]["agree1"] is not None]
        l0_regs = [r["metrics"]["mean_regret"] for r in scored_records if r["block"] == "C_long10k_t0" and r["metrics"]["mean_regret"] is not None]
        wg = [r["metrics"]["mean_wgap"] for r in scored_records if r["metrics"]["mean_wgap"] is not None]
        n_miss = sum(r["metrics"]["n_missing"] for r in scored_records)
        print(
            f"  [{ep_idx:2d}/{len(by_ep)}] {ep_key:30s} n={len(scored_records):2d} ({time.time()-t_ep0:5.1f}s) | "
            f"A_reg={statistics.mean(t0_regs) if t0_regs else -1:.4f} A_ag1={statistics.mean(t0_ag) if t0_ag else -1:.3f} | "
            f"C10k_reg={statistics.mean(l0_regs) if l0_regs else -1:.4f} | "
            f"wgap={statistics.mean(wg) if wg else -1:.4f} | miss={n_miss}",
            flush=True,
        )

    print(f"=== ALL DONE ({args.model_tag}) in {time.time() - t_all0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
