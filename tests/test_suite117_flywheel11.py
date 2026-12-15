"""Unit tests for Suite 117-121 / Flywheel #11 forensic detectors & Codex audit edge cases."""
from __future__ import annotations

import math

from llmverify.forensics import (
    audit_thinking_amplification_pair,
    classify_tamper_channel,
    make_multiturn_history_canary_spec,
    verify_greedy_sampler_integrity,
    verify_multiturn_history_canary,
)


def test_classify_tamper_channel_quadrants() -> None:
    # 1. Clean honest baseline (Exp DH: reg=0.00562, wgap=0.04223)
    r_clean = classify_tamper_channel(0.00562, 0.04223, clean_regret=0.00562, clean_wgap=0.04223)
    assert r_clean.ok and r_clean.status == "clean_consistent"

    # 2. Hidden repetition_penalty=1.15 (Exp DH: reg=0.29742, wgap=0.03935 -> Axial2D 0% blind spot!)
    r_rep = classify_tamper_channel(0.29742, 0.03935, clean_regret=0.00562, clean_wgap=0.04223)
    assert not r_rep.ok and r_rep.status == "sampler_or_logit_processor_tamper"
    assert r_rep.regret_to_wgap_inflation is not None and r_rep.regret_to_wgap_inflation > 50.0

    # 3. Hidden T=0.50 (Exp DH: reg=0.04723, wgap=0.04143)
    r_t05 = classify_tamper_channel(0.04723, 0.04143, clean_regret=0.00562, clean_wgap=0.04223)
    assert not r_t05.ok and r_t05.status == "sampler_or_logit_processor_tamper"

    # 4. Prompt / weight tamper (Exp DH drop_user_sys: reg=0.15161, wgap=0.48917)
    r_prm = classify_tamper_channel(0.15161, 0.48917, clean_regret=0.00562, clean_wgap=0.04223)
    assert not r_prm.ok and r_prm.status == "weight_or_prompt_tamper"

    # 5. Pure logprob reporting mismatch (low regret, huge wgap)
    r_lp = classify_tamper_channel(0.006, 0.250, clean_regret=0.00562, clean_wgap=0.04223)
    assert not r_lp.ok and r_lp.status == "logprob_reporting_mismatch"


def test_classify_tamper_channel_invalid_inputs_fail_closed() -> None:
    assert classify_tamper_channel(math.nan, 0.04, clean_regret=0.005, clean_wgap=0.04).status == "insufficient_data"
    assert classify_tamper_channel(-0.01, 0.04, clean_regret=0.005, clean_wgap=0.04).status == "insufficient_data"
    assert classify_tamper_channel(0.01, 0.04, clean_regret=0.005, clean_wgap=0.04, regret_ratio_threshold=0.0).status == "insufficient_data"
    assert classify_tamper_channel(True, 0.04, clean_regret=0.005, clean_wgap=0.04).status == "insufficient_data"  # type: ignore[arg-type]


def test_verify_greedy_sampler_integrity_zero_referee() -> None:
    # Honest greedy stream (including an exact tie within tie_tol)
    clean_steps = [(10, {10: -0.05, 11: -3.2, 12: -5.0}) for _ in range(20)]
    clean_steps.append((11, {10: -0.69310, 11: -0.69315, 12: -4.0}))  # within 1e-4 tie_tol
    r_ok = verify_greedy_sampler_integrity(clean_steps)
    assert r_ok.ok and r_ok.status == "greedy_self_consistent"
    assert r_ok.n_argmax_mismatches == 0
    assert r_ok.mean_self_regret == 0.0

    # Hidden rep_pen / T>0 stream: emitted token repeatedly disagrees with provider's own top1!
    tampered = [(10, {10: -0.05, 11: -3.2}) for _ in range(16)] + [
        (11, {10: -0.10, 11: -2.40, 12: -4.0}) for _ in range(4)
    ]
    r_bad = verify_greedy_sampler_integrity(tampered)
    assert not r_bad.ok and r_bad.status == "hidden_post_logit_sampler_or_penalty"
    assert r_bad.n_argmax_mismatches == 4
    assert r_bad.mean_self_regret > 0.4

    # Fail closed on too few steps or invalid thresholds
    assert verify_greedy_sampler_integrity(clean_steps[:5]).status == "insufficient_data"
    assert verify_greedy_sampler_integrity(clean_steps, min_tokens=True).status == "insufficient_data"  # type: ignore[arg-type]


def test_verify_greedy_sampler_integrity_audit_edge_cases() -> None:
    # 1. Codex P0.7: max_mismatch_rate=0 and max_self_regret=0 must NEVER false-flag 0 mismatches!
    perfect = [(1, {1: 0.0, 2: -5.0})] * 16
    r0 = verify_greedy_sampler_integrity(perfect, max_mismatch_rate=0.0, max_self_regret=0.0)
    assert r0.ok and r0.status == "greedy_self_consistent"
    assert r0.n_argmax_mismatches == 0 and r0.mean_self_regret == 0.0

    # 2. Invalid max_mismatch_rate > 1.0 fails closed
    assert verify_greedy_sampler_integrity(perfect, max_mismatch_rate=1.5).status == "insufficient_data"

    # 3. NaN / forged positive logprob fails closed instead of counting as sampler mismatch
    nan_steps = [(1, {1: math.nan, 2: -1.0})] * 16
    assert verify_greedy_sampler_integrity(nan_steps).status == "insufficient_data"
    pos_steps = [(1, {1: 2.5, 2: -1.0})] * 16
    assert verify_greedy_sampler_integrity(pos_steps).status == "insufficient_data"

    # 4. FSM -FLT_MAX sentinel (-9999.0) filtered cleanly while valid finite top-1 passes
    fsm_steps = [(1, {1: -0.01, 2: -9999.0, 3: -1e9})] * 16
    r_fsm = verify_greedy_sampler_integrity(fsm_steps)
    assert r_fsm.ok and r_fsm.status == "greedy_self_consistent"

    # 5. Integer 1 and string "1" key collision fails closed instead of silently overwriting
    collision_steps = [(1, {1: -0.1, "1": -5.0})] * 16
    r_col = verify_greedy_sampler_integrity(collision_steps)
    assert not r_col.ok and r_col.status == "insufficient_data"

    # 6. Difference inside configurable tie_tol does NOT inflate mean_self_regret
    tied_steps = [(2, {1: -0.5, 2: -0.5005})] * 16
    r_tie = verify_greedy_sampler_integrity(tied_steps, tie_tol=1e-3, max_self_regret=1e-4)
    assert r_tie.ok and r_tie.n_argmax_mismatches == 0 and r_tie.mean_self_regret == 0.0

    # 7. Missing chosen token in a TIED or top_logprobs=1 map fails closed as insufficient_data (Claude Opus P1 #7!)
    missing_tied = [(99, {1: -1.0, 2: -1.0, 3: -1.0})] * 16
    r_mt = verify_greedy_sampler_integrity(missing_tied)
    assert not r_mt.ok and r_mt.status == "insufficient_data" and r_mt.n_missing_from_topk == 16

    top1_only_missing = [(99, {1: -0.2})] * 200
    r_t1 = verify_greedy_sampler_integrity(top1_only_missing)
    assert not r_t1.ok and r_t1.status == "insufficient_data"

    # 8. Claude Opus P1 #6: Single FP near-tie in 16 tokens must NEVER false-flag an honest provider!
    single_near_tie = [(1, {1: -0.05, 2: -3.0})] * 15 + [(2, {1: -0.6930, 2: -0.6932})]
    r_snt = verify_greedy_sampler_integrity(single_near_tie)
    assert r_snt.ok and r_snt.status == "greedy_self_consistent"
    single_small_mm = [(1, {1: -0.05, 2: -3.0})] * 15 + [(2, {1: -0.690, 2: -0.695})]
    r_ssm = verify_greedy_sampler_integrity(single_small_mm)
    assert r_ssm.ok and r_ssm.status == "greedy_self_consistent"

    # 9. Claude Opus P1 #7: High malformed fraction (60/200 forged positive logprobs) fails closed!
    forged_mix = [(1, {1: -0.05, 2: -3.0})] * 140 + [(2, {1: 2.0, 2: -1.0})] * 60
    r_fm = verify_greedy_sampler_integrity(forged_mix)
    assert not r_fm.ok and r_fm.status == "insufficient_data"


def test_multiturn_history_canary_localization_and_audit_edge_cases() -> None:
    spec = make_multiturn_history_canary_spec(seed=7)
    assert len(spec["messages"]) == 13
    ba = spec["banded_anchors"]
    e0, e1 = ba["early"]
    m0, m1 = ba["middle"]
    l0 = ba["late"][0]

    # Full history intact
    r_full = verify_multiturn_history_canary(f"Port {e0}, header {e1}, limit {m0}, ttl {m1}, db {l0}.", ba)
    assert r_full.ok and r_full.status == "full_history_intact" and r_full.total_hits == 5

    # Early turns dropped (Exp DI multiturn_drop_turns_1_to_4)
    r_early = verify_multiturn_history_canary(f"Port 8080, header X-Auth, limit {m0}, ttl {m1}, db {l0}.", ba)
    assert not r_early.ok and r_early.status == "early_history_truncated"

    # Middle-out dropped (Exp DI multiturn_drop_middle_5_to_10)
    r_mid = verify_multiturn_history_canary(f"Port {e0}, header {e1}, limit 100, ttl 60, db {l0}.", ba)
    assert not r_mid.ok and r_mid.status == "middle_out_truncated"

    # Lossy summary dropping early+middle
    r_lossy = verify_multiturn_history_canary(f"Port 8080, db {l0}.", ba)
    assert not r_lossy.ok and r_lossy.status == "lossy_history_compression"

    # Codex P1.3: seed 9268 numeric substring collision must NOT pass when middle anchors are omitted!
    spec_9268 = make_multiturn_history_canary_spec(seed=9268)
    ba_9268 = spec_9268["banded_anchors"]
    omit_mid_reply = " ".join(ba_9268["early"] + ba_9268["late"])
    r_9268 = verify_multiturn_history_canary(omit_mid_reply, ba_9268)
    assert not r_9268.ok and r_9268.status == "middle_out_truncated" and r_9268.middle_recall == 0.0

    # Explicit synthetic numeric-boundary check ("785" must NOT match inside "7852"!)
    synth_ba = {"early": ["7852", "X-Zephyr-Key-6824"], "middle": ["785", "82"], "late": ["pg_zephyr_shard_29"]}
    r_bound = verify_multiturn_history_canary("7852 X-Zephyr-Key-6824 pg_zephyr_shard_29", synth_ba)
    assert not r_bound.ok and r_bound.middle_recall == 0.0 and r_bound.status == "middle_out_truncated"

    # Empty / whitespace reply fails closed as insufficient_data (never lossy_history_compression!)
    assert verify_multiturn_history_canary("   ", ba).status == "insufficient_data"

    # Empty band fails closed
    assert verify_multiturn_history_canary("hello", {"early": [], "middle": [m0], "late": [l0]}).status == "insufficient_data"


def test_thinking_amplification_unknown_repeat_not_accused() -> None:
    # Codex P2: when think_repeat_deterministic is None, return unresolved_thinking_anomaly rather than accusing degradation
    r = audit_thinking_amplification_pair(
        nothink_regret=0.008,
        think_regret=0.220,
        think_repeat_deterministic=None,
    )
    assert not r.ok and r.status == "unresolved_thinking_anomaly"
