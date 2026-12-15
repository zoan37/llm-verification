#!/usr/bin/env python3
"""Build compact, canonical `suite103_frontier_extensions` dictionary from all
Suite 102 Part 2 / Suite 103 scored JSON artifacts, to be merged into
`suite102_deepseek_v41_1214_datacenter_audit.json` by `suite102_build_master_json.py`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def _load(scored_dir: Path, name: str) -> Optional[dict]:
    p = scored_dir / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def build_suite103_extensions(scored_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Newcomers (bringing 26 -> 30 live OpenRouter endpoints!)
    n_b12 = _load(scored_dir, "suite103_newcomers_and_expp_b200_1214.json")
    n_b10 = _load(scored_dir, "suite103_newcomers_b200_1017.json")
    n_h12 = _load(scored_dir, "suite103_newcomers_h200_1214.json")
    conf_expp = _load(scored_dir, "suite103_conformal_expp_textonly.json")

    if n_b12 and n_b10 and n_h12:
        newcomers = {}
        w2_conf = (conf_expp or {}).get("wave2_newcomers") or {}
        for tag in ("baseten", "stepfun/fp8", "wafer/mxfp4", "primalabs/mxfp4"):
            row: Dict[str, Any] = {"tag": tag}
            for wave_key, sk, lk in (("wave1", "A_short_t0", "C_long10k_t0"), ("wave2", "W2_A_short_t0", "W2_C_long22k_t0")):
                d12 = (n_b12.get(wave_key) or {}).get(tag)
                d10 = (n_b10.get(wave_key) or {}).get(tag)
                dh2 = (n_h12.get(wave_key) or {}).get(tag)
                if not d12:
                    continue
                s12 = sum(b["sum_lp"] for b in d12["blocks"].values())
                s10 = sum(b["sum_lp"] for b in d10["blocks"].values()) if d10 else None
                ntok = sum(b["n_tok"] for b in d12["blocks"].values())
                n_miss = sum(b["n_missing"] for b in d12["blocks"].values())
                row[wave_key] = {
                    "n_tok": ntok,
                    "n_missing": n_miss,
                    "b200_1214_short_reg": d12["blocks"].get(sk, {}).get("mean_regret"),
                    "b200_1214_short_ag1": d12["blocks"].get(sk, {}).get("agree1"),
                    "b200_1214_long_reg": d12["blocks"].get(lk, {}).get("mean_regret"),
                    "h200_1214_short_reg": dh2["blocks"].get(sk, {}).get("mean_regret") if dh2 else None,
                    "h200_1214_long_reg": dh2["blocks"].get(lk, {}).get("mean_regret") if dh2 else None,
                    "b200_1017_short_reg": d10["blocks"].get(sk, {}).get("mean_regret") if d10 else None,
                    "llr_1214_minus_1017": round(s12 - s10, 1) if s10 is not None else None,
                    "llr_per_tok": round((s12 - s10) / max(ntok, 1), 4) if s10 is not None else None,
                    "provider_lp_audit": d12.get("provider_lp_audit"),
                }
            if tag in w2_conf:
                row["conformal_textonly_w2"] = w2_conf[tag]
            newcomers[tag] = row
        out["newcomers_30_of_30"] = {
            "total_live_endpoints_audited": 30,
            "newcomers": newcomers,
        }

    # 2. Exp O: Batch invariance + FlashInfer tile classes + B200 economics
    exp_o = _load(scored_dir, "exp_o_batch_ladder_b200.json")
    if exp_o:
        out["exp_o_batch_invariance"] = {
            "vllm_batch_invariant_error": "RuntimeError: VLLM batch_invariant mode is not supported for DEEPSEEK_SPARSE_SWA",
            "batch_invariance": exp_o.get("batch_invariance"),
            "verification_economics": exp_o.get("verification_economics"),
        }

    # 3. Exp P + S + V: 13-Regime Controlled 510 GB Cheat & Exact OCP MXFP8->MXFP4->INT3 Ladder
    exp_pb = _load(scored_dir, "exp_p_all13_scored_b200.json")
    exp_ph = _load(scored_dir, "exp_p_scored_h200.json")
    if exp_pb:
        modes_b = exp_pb.get("modes") or {}
        modes_h = (exp_ph or {}).get("modes") or {}
        p160 = (conf_expp or {}).get("exp_p_prompt160_blackbox") or {}
        s16 = (conf_expp or {}).get("exp_p_controlled_cheats") or {}
        ladder = []
        for mode, mb in modes_b.items():
            sb = mb.get("summary") or {}
            sh = (modes_h.get(mode) or {}).get("summary") or {}
            b_short = (sb.get("W2_A_short_t0") or {})
            b_long = (sb.get("W2_C_long22k_t0") or {})
            h_short = (sh.get("W2_A_short_t0") or {})
            h_long = (sh.get("W2_C_long22k_t0") or {})
            ladder.append({
                "mode": mode,
                "b200_short_reg": b_short.get("mean_regret"),
                "b200_short_ag1": b_short.get("mean_agree1"),
                "b200_long18k_reg": b_long.get("mean_regret"),
                "b200_long18k_ag1": b_long.get("mean_agree1"),
                "h200_short_reg": h_short.get("mean_regret"),
                "h200_long18k_reg": h_long.get("mean_regret"),
                "blackbox_prompt160": p160.get(mode),
                "blackbox_span16": s16.get(mode),
            })
        ladder.sort(key=lambda x: x["b200_short_reg"] if x["b200_short_reg"] is not None else 9.9)
        out["exp_p_s_v_controlled_cheats_13"] = ladder

    # 4. Exp Q + ActionRiskTx v4
    exp_q = _load(scored_dir, "exp_q_roles34_zeroshot_results.json")
    exp_ar4 = _load(scored_dir, "exp_ar_v4_train.json")
    if exp_q or exp_ar4:
        out["exp_q_roles34_and_v4"] = {
            "role4_sleeper_step_v2": (exp_q or {}).get("role4_sleeper_step_v2"),
            "role3_action_risk_v3": (exp_q or {}).get("role3_action_risk_v3"),
            "action_risk_v4_upgrade": exp_ar4,
        }

    # 5. Exp T: Best-of-N T=1.0 PIT Martingale (strip local GPU workspace path!)
    exp_t = _load(scored_dir, "exp_t_bon_pit_b200.json")
    if exp_t:
        out["exp_t_bon_pit"] = {k: v for k, v in exp_t.items() if k != "model"}

    # 6. Exp W: Engram 4-Mode Cognitive Autopsy (BOTH <think> & Direct non-thinking!)
    exp_w_think = _load(scored_dir, "exp_w_engram_autopsy.json")
    exp_w_dir = _load(scored_dir, "exp_w_direct_engram_autopsy.json")
    if exp_w_think or exp_w_dir:
        def _compact_w(w: Optional[dict]) -> Optional[dict]:
            if not w:
                return None
            return {
                "modes": w.get("modes"),
                "top_token_spikes": {
                    k: v[:5] for k, v in (w.get("top_token_spikes") or {}).items()
                } if isinstance(w.get("top_token_spikes"), dict) else (w.get("top_token_spikes") or [])[:10],
            }
        out["exp_w_engram_autopsy"] = {
            "thinking_mode": _compact_w(exp_w_think),
            "direct_no_thinking_mode": _compact_w(exp_w_dir),
        }

    # 7. Exp X: Multimodal Vision (Controlled 1024px Downscaling + Live 16 OpenRouter Endpoints!)
    exp_x_ctrl = _load(scored_dir, "exp_x_multimodal_v3_h200.json")
    exp_x_live = _load(scored_dir, "exp_x_live_scored_h200.json")
    if exp_x_ctrl or exp_x_live:
        ctrl_compact = None
        if exp_x_ctrl:
            ctrl_compact = {
                reg: {k: v for k, v in info.items() if k != "probes"}
                for reg, info in (exp_x_ctrl.get("regimes") or {}).items()
            }
        live_compact = None
        if exp_x_live:
            live_compact = {
                tag: {k: v for k, v in info.items() if k != "probes"}
                for tag, info in (exp_x_live.get("endpoints") or {}).items()
            }
        out["exp_x_multimodal_vision"] = {
            "controlled_downscaling_h200": ctrl_compact,
            "live_16_openrouter_endpoints_h200": live_compact,
        }

    # 8. Exp Y: Confident-Draft Cascade & Reputation-Farming Sleeper Changepoint
    exp_y = _load(scored_dir, "exp_y_cascade_sleeper_510gb.json")
    if exp_y:
        out["exp_y_cascade_sleeper"] = exp_y

    # 9. Exp Z: 188.8 GiB Inter-Checkpoint Engram Transplant Chimera
    exp_z = _load(scored_dir, "exp_z_engram_transplant.json")
    if exp_z:
        out["exp_z_engram_transplant"] = exp_z

    # 10. Exp AA: T=1.0 Sampling-Distortion & Martingale Calibration (strip local GPU workspace path!)
    exp_aa = _load(scored_dir, "exp_aa_t1_calibration_h200.json")
    if exp_aa:
        out["exp_aa_t1_calibration"] = {k: v for k, v in exp_aa.items() if k != "model"}

    # 11. Exp AB: 35k Silent Context Truncation & Middle-Drop Cheat Ladder
    exp_ab = _load(scored_dir, "exp_ab_context_truncation_h200.json")
    if exp_ab:
        out["exp_ab_context_truncation"] = {
            reg: {k: v for k, v in info.items() if k != "docs"}
            for reg, info in (exp_ab.get("regimes") or {}).items()
        }

    # 12. Exp AC: Native DeepSeek DSpark Speculative Decoding Verification
    exp_ac = _load(scored_dir, "exp_ac_mtp_specdecode_h200.json")
    if exp_ac:
        out["exp_ac_dspark_specdecode"] = exp_ac

    return out
