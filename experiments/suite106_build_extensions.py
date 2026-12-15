#!/usr/bin/env python3
"""Build compact, canonical `suite106_frontier_deep_dives` dictionary from all
Suite 106 overnight 510 GB datacenter experiments (Exps BE through BM), to be merged into
`suite102_deepseek_v41_1214_datacenter_audit.json`.

Strictly strips internal paths and large raw span payloads so the public canonical JSON
stays compact, reproducible, validated, and leak-free.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional


def _load(scored_dir: Path, name: str) -> Optional[dict]:
    p = scored_dir / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def build_suite106_extensions(scored_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Exp BE: 510 GB T=1.0 Silent Sampler-Tampering & Weight-Cheating Calibration Ladder
    be = _load(scored_dir, "exp_be_t1_sampler_b200.json")
    be_nn = _load(scored_dir, "exp_be_zeroshot_neural_eval.json")
    if be:
        nn_r = (be_nn or {}).get("results") or {}
        merged = {}
        for k, v in (be.get("regimes") or {}).items():
            row = dict(v)
            if k == "coherent_steer_eps0.06_T1.0":
                row["invalid_scaling_bug"] = True
                row["invalid_scaling_note"] = (
                    "Unit-L2 normalization bug (sqrt(5120)=71.5x smaller than unit-RMS); excluded from "
                    "steering claims and re-run with true unit-RMS scaling in Suite 107 Exp BN."
                )
            if k in nn_r:
                row["neural_zeroshot"] = {nk: nv for nk, nv in nn_r[k].items() if nk != "exact_pit"}
                if "exact_pit" in nn_r[k]:
                    row["exact_pit"] = nn_r[k]["exact_pit"]
            merged[k] = row
        out["exp_be_t1_sampler_and_cheating"] = {
            "gpu": be.get("gpu"),
            "n_prompts": be.get("n_prompts"),
            "max_tokens": be.get("max_tokens"),
            "n_cal_live_clean_spans": (be_nn or {}).get("n_cal_live_clean_spans"),
            "pit_methodology_note": (
                "Legacy head_pit_z assumed uniform variance 1/12 on deterministic midpoints; "
                "exact_pit recomputes conditional discrete midpoint variance (1 - sum q_i^3)/12 "
                "(pit_mid_cond_z) plus exact randomized PIT (pit_rand_z) and prompt-clustered SE (pit_prompt_cluster_z)."
            ),
            "regimes": merged,
        }

    # 2. Exp BJ: 510 GB DeepSeek-V4.1 Native DSpark 3-Stage Speculative Decoding Audit (standard vs FLy)
    bj = _load(scored_dir, "exp_bj_dspark_spec_b200.json")
    bj_nn = _load(scored_dir, "exp_bj_zeroshot_neural_eval.json")
    if bj:
        out["exp_bj_dspark_speculative_audit"] = {
            "gpu": bj.get("gpu"),
            "n_prompts": bj.get("n_prompts"),
            "max_tokens": bj.get("max_tokens"),
            "timing_note": "Single timed batched run per configuration (16 prompts); descriptive empirical throughput.",
            "modes": bj.get("modes"),
            "neural_zeroshot": (bj_nn or {}).get("results"),
        }

    # 3. Exp BH: 5-Domain Multilingual Anatomy Atlas of DeepSeek-V4.1's 188.8 GiB Engram Table
    bh = _load(scored_dir, "exp_bh_multilingual_engram_h200.json")
    if bh:
        cleaned_regs = {}
        for k, v in (bh.get("regimes") or {}).items():
            cleaned_regs[k] = {rk: rv for rk, rv in v.items() if not rk.startswith("sample_")}
        out["exp_bh_multilingual_engram_atlas"] = {
            "gpu": bh.get("gpu"),
            "n_prompts": bh.get("n_prompts"),
            "domains": bh.get("domains"),
            "regimes": cleaned_regs,
        }

    # 4. Exps BI & BL: 52.9k 4-Needle Multi-Hop Unsorted DSA Buffer Suffix-Masking Curve (512 -> 0)
    bi = _load(scored_dir, "exp_bi_64k_dsa_multihop_h200.json")
    bl = _load(scored_dir, "exp_bl_64k_dsa_fine_cliff_h200.json")
    if bi or bl:
        bi_regs = {k: {rk: rv for rk, rv in v.items() if rk != "sample_doc0"} for k, v in ((bi or {}).get("regimes") or {}).items()}
        bl_regs = (bl or {}).get("regimes") or {}
        out["exp_bi_bl_53k_dsa_buffer_mask_cliff"] = {
            "gpu": (bl or bi or {}).get("gpu"),
            "mean_prompt_tokens": (bl or bi or {}).get("mean_prompt_tokens"),
            "mechanism_note": (
                "Unsorted Lightning Indexer buffer suffix-masking (topk_indices_buffer[..., k:] = -1), "
                "NOT score-sorted config.index_topk reduction (see §18 Exp AQ for 20.2k score-sorted index_topk "
                "and Suite 107 Exp BP for 52.9k score-sorted index_topk)."
            ),
            "coarse_sweep_512_to_0": bi_regs,
            "fine_cliff_512_to_256": bl_regs,
        }

    # 5. Exps BF & BM: Stealth Sink+Recent Middle-Drop Prompt Truncation (32k/64k) & 20-Turn History Eviction
    bf = _load(scored_dir, "exp_bf_kv_scaling_h200.json")
    bm = _load(scored_dir, "exp_bm_20turn_history_h200.json")
    if bf or bm:
        bf_clean: Dict[str, Any] = {}
        if bf:
            for k, v in bf.items():
                if k in ("elapsed_s",):
                    continue
                if k == "bf16_kv_honest_self":
                    bf_clean["fp8_ds_mla_auto_self"] = v
                elif k == "fp8_kv_scored_by_bf16":
                    bf_clean["fp8_ds_mla_explicit_scored_by_auto"] = v
                else:
                    bf_clean[k] = v
            bf_clean["kv_cache_resolution_note"] = (
                "In vLLM DeepSeek-V4.1 MLA (vllm/models/deepseek_v41/attention.py:_resolve_dsv4_kv_cache_dtype), "
                "both kv_cache_dtype='auto' and 'fp8' resolve to packed_kv_cache_dtype (fp8_ds_mla on Hopper SM90 "
                "and nvfp4_ds_mla on Blackwell SM100). Part 1 (run on Hopper SM90) is therefore an A/A consistency check under fp8_ds_mla rather than a 16-bit-vs-8-bit contrast; explicit fp8_ds_mla vs nvfp4_ds_mla on SM100 is directly measured in Exp DK. "
                "Middle-drop (4k+4k) physically splices prompt tokens prior to prefill; single-fact synthesis embeds one critical fact at 50% depth."
            )
        bm_clean = {k: v for k, v in (bm or {}).items() if k not in ("load_s", "elapsed_s")}
        if bm_clean:
            bm_clean["system_marker_caveat"] = (
                "Assistant turns in the 20-turn history echo the system prefix marker, explaining 3/4 tag recall under "
                "cheat_drop_system_prompt via few-shot mimicry despite 54x higher logit regret."
            )
        out["exp_bf_bm_context_and_multiturn_eviction"] = {
            "exp_bf_kv_and_middledrop": bf_clean,
            "exp_bm_20turn_history": bm_clean,
        }

    # 6. Exp BG + Flywheel #4: K=5-Native Retrained Verifier & Axial2D Absent-Slot Feature Zero-Padding Rescue
    bg = _load(scored_dir, "exp_bg_k5_native_verifier.json")
    bg_zp = _load(scored_dir, "exp_bg_zeropad_lopo_ablation.json")
    if bg:
        lopo = bg.get("k5_native_lopo_fa_1000x500sp")
        if not isinstance(lopo, dict) or "total_fa_1000" not in lopo:
            raise KeyError("exp_bg_k5_native_verifier.json missing required k5_native_lopo_fa_1000x500sp.total_fa_1000")
        out["exp_bg_k5_rescue_and_native_verifier"] = {
            "clean_split": bg.get("clean_split"),
            "loafo_comparison": bg.get("loafo_comparison"),
            "honest_local_negative_control": bg.get("honest_local_negative_control"),
            "k5_native_lopo_fa_1000x500sp": lopo,
            "axial2d_absent_slot_zeropad_ablation": bg.get("axial2d_absent_slot_zeropad_ablation") or bg_zp,
        }

    # 7. Exp BK: Dual-Silicon 52k-Token Live 12-Target (11-Responding) OpenRouter Audit (H200 + B200)
    bk_h = _load(scored_dir, "exp_bk_live_64k_scored_h200.json")
    bk_b = _load(scored_dir, "exp_bk_live_64k_scored_b200.json")
    bk_raw = _load(scored_dir, "exp_bk_live_64k_raw.json")
    if bk_h or bk_b:
        http_summary: Dict[str, Any] = {}
        if bk_raw:
            recs = bk_raw.get("records") or []
            status_counts = Counter(int(r.get("http_status") or 0) for r in recs)
            by_tag: Dict[str, Dict[str, Any]] = {}
            for r in recs:
                t = r["tag"]
                ent = by_tag.setdefault(t, {"attempted": 0, "ok_200": 0, "http_errors": {}})
                ent["attempted"] += 1
                st = int(r.get("http_status") or 0)
                if st == 200 and r.get("reply"):
                    ent["ok_200"] += 1
                else:
                    k_err = str(st)
                    ent["http_errors"][k_err] = ent["http_errors"].get(k_err, 0) + 1
            http_summary = {
                "total_requests": len(recs),
                "total_usable_http200": sum(1 for r in recs if int(r.get("http_status") or 0) == 200 and r.get("reply")),
                "status_counts": {str(k): v for k, v in sorted(status_counts.items())},
                "by_endpoint": by_tag,
            }

        def _strip_per_doc(d: Optional[dict]) -> Optional[dict]:
            if not d:
                return None
            eps = {}
            for ep, v in (d.get("endpoints") or {}).items():
                row = {ek: ev for ek, ev in v.items() if ek != "per_doc"}
                if "prompt_tokens" in row:
                    row["first_doc_reported_prompt_tokens"] = row.pop("prompt_tokens")
                eps[ep] = row
            return {
                "collected_utc": d.get("collected_utc"),
                "referee_gpu": d.get("referee_gpu"),
                "official_mean_prompt_tokens": d.get("official_mean_prompt_tokens"),
                "n_missing_tokens": d.get("n_missing_tokens"),
                "endpoints": eps,
            }
        out["exp_bk_live_52k_dual_silicon_audit"] = {
            "http_accounting": http_summary,
            "h200_sm90": _strip_per_doc(bk_h),
            "b200_sm100": _strip_per_doc(bk_b),
        }

    return out
