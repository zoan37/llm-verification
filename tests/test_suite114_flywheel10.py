"""Unit tests for Flywheel #10 forensic primitives (Suites 112-116, 3-way audit hardened):
  - detect_intermittent_fleet_swap (strict Holm FWER + powerless-calibration guard + heuristic spike separation)
  - make_engram_dictionary_canary_spec / verify_engram_dictionary_canary (NFKC/LaTeX/script norm, fail-closed empty)
  - audit_thinking_amplification_pair (config validation + stochastic thinking sampler separation)
"""
from __future__ import annotations

from llmverify.forensics import (
    audit_thinking_amplification_pair,
    detect_intermittent_fleet_swap,
    make_engram_dictionary_canary_spec,
    verify_engram_dictionary_canary,
)


def test_intermittent_swap_clean_and_powerless_guard():
    # Powerless pool: m=12, alpha=0.01 requires n_cal >= 1199; n_cal=200 MUST fail closed!
    cal_small = [0.01 * i for i in range(1, 201)]
    r_pw = detect_intermittent_fleet_swap([1e6] * 12, cal_small, alpha=0.01)
    assert r_pw.status == "insufficient_data"
    assert r_pw.ok is False

    # Sufficient calibration pool: n_cal=2500 (m=12 -> min p_holm = 12/2501 = 0.0048 <= 0.01)
    cal = [0.01 * i for i in range(1, 2501)]
    req = [0.05, 0.12, 0.30, 0.45, 0.22, 0.18, 0.40, 0.09, 0.11, 0.27, 0.15, 0.33]
    spikes = [0.50] * 12
    r = detect_intermittent_fleet_swap(req, cal, per_request_max_spikes=spikes, alpha=0.01)
    assert r.ok is True
    assert r.status == "clean"
    assert r.n_flagged_union == 0


def test_intermittent_swap_fwer_separation_and_catches_dirty_worker():
    cal = [0.01 * i for i in range(1, 2501)]
    req = [0.10] * 11 + [65.0]  # 1/12 (8.3%) dirty request
    spikes = [0.50] * 11 + [4.875]
    r = detect_intermittent_fleet_swap(req, cal, per_request_max_spikes=spikes, alpha=0.01)
    assert r.ok is False
    assert r.status == "intermittent_dirty_fleet"
    assert r.flagged_indices == [11]
    assert r.spike_flagged_indices == [11]
    assert r.union_flagged_indices == [11]
    assert r.heuristic_union_used is False

    # Spike-only does NOT break formal FWER by default, unless use_heuristic_spike_union=True
    r_spk_default = detect_intermittent_fleet_swap([0.10] * 12, cal, per_request_max_spikes=[0.50] * 11 + [4.0], alpha=0.01)
    assert r_spk_default.status == "clean"
    assert r_spk_default.spike_flagged_indices == [11]
    r_spk_union = detect_intermittent_fleet_swap([0.10] * 12, cal, per_request_max_spikes=[0.50] * 11 + [4.0], alpha=0.01, use_heuristic_spike_union=True)
    assert r_spk_union.status == "intermittent_dirty_fleet"
    assert r_spk_union.heuristic_union_used is True


def test_intermittent_swap_widespread_and_fail_closed():
    cal = [0.01 * i for i in range(1, 2501)]
    req = [50.0] * 8 + [0.10] * 4
    r = detect_intermittent_fleet_swap(req, cal, alpha=0.01)
    assert r.status == "widespread_degradation"
    assert r.ok is False

    assert detect_intermittent_fleet_swap([float("nan")], cal).status == "insufficient_data"
    assert detect_intermittent_fleet_swap([True], cal).status == "insufficient_data"
    assert detect_intermittent_fleet_swap([0.1, 0.2], cal, per_request_max_spikes=[0.5]).status == "insufficient_data"
    assert detect_intermittent_fleet_swap([0.1], cal, min_calibration=0).status == "insufficient_data"
    assert detect_intermittent_fleet_swap([0.1], cal, min_calibration=True).status == "insufficient_data"


def test_engram_dictionary_canary_normalization_and_fail_closed():
    spec0 = make_engram_dictionary_canary_spec(seed=0)
    # Unicode subscript CuFeS₂ & LaTeX CuFeS$_2$ must pass!
    good_uni = "1. Johannes Stark (Stark effect). 2. CuFeS₂. 3. 落霞与孤鹜齐飞，秋水共长天一色。"
    r_ok = verify_engram_dictionary_canary(good_uni, spec0, engram_regret=0.0052, control_regret=0.0046)
    assert r_ok.ok is True
    assert r_ok.anchor_hits == 3
    assert r_ok.engram_regret_elevated is False
    assert r_ok.engram_selective_drop is False

    # Seed 2 accepts PFK-1 OR phosphofructokinase AND Traditional Chinese
    spec2 = make_engram_dictionary_canary_spec(seed=2)
    assert "PFK-1" not in spec2["prompt"]
    r2 = verify_engram_dictionary_canary("1. Giacomo Puccini. 2. PFK-1. 3. 在乎山水之間也。", spec2)
    assert r2.ok is True and r2.anchor_hits == 3

    # Equal global degradation (0.04/0.04) elevates regret WITHOUT claiming selective Engram drop!
    r_glob = verify_engram_dictionary_canary(good_uni, spec0, engram_regret=0.04, control_regret=0.04)
    assert r_glob.ok is False
    assert r_glob.engram_regret_elevated is True
    assert r_glob.engram_selective_drop is False

    # Selective L14 Engram drop (0.0768 vs 0.0044 = 17.5x)
    r_drop = verify_engram_dictionary_canary(good_uni, spec0, engram_regret=0.0768, control_regret=0.0044)
    assert r_drop.ok is False
    assert r_drop.engram_selective_drop is True
    assert r_drop.contrast_ratio is not None and r_drop.contrast_ratio >= 15.0

    # Empty anchors, NaN control_regret (even when engram_regret is None), NaN threshold -> fail closed
    assert verify_engram_dictionary_canary("", {}).ok is False
    assert verify_engram_dictionary_canary(good_uni, spec0, control_regret=float("nan")).ok is False
    assert verify_engram_dictionary_canary(good_uni, spec0, engram_regret=0.05, regret_threshold=float("nan")).ok is False


def test_thinking_amplification_pair_and_stochastic_guard():
    r_clean = audit_thinking_amplification_pair(0.00763, 0.00504, nothink_n_tokens=3078, think_n_tokens=3200)
    assert r_clean.ok is True
    assert r_clean.status == "clean_both"

    r_amp = audit_thinking_amplification_pair(0.01707, 0.03644, nothink_n_tokens=3126, think_n_tokens=3187, think_repeat_deterministic=True)
    assert r_amp.ok is False
    assert r_amp.status == "thinking_amplified_degradation"

    # Non-deterministic thinking sampler (e.g. T=0 override in thinking mode) separated from degraded weights
    r_stoch = audit_thinking_amplification_pair(0.00892, 0.14449, think_repeat_deterministic=False)
    assert r_stoch.ok is False
    assert r_stoch.status == "stochastic_thinking_sampler"

    # Config & input validation fail-closed
    assert audit_thinking_amplification_pair(1.0, 1.0, nothink_threshold=float("nan")).status == "insufficient_data"
    assert audit_thinking_amplification_pair(0.0, 0.01, ratio_floor=0.0).status == "insufficient_data"
    assert audit_thinking_amplification_pair(0.005, 0.005, think_n_tokens=float("nan")).status == "insufficient_data"  # type: ignore[arg-type]
    assert audit_thinking_amplification_pair(float("inf"), 0.01).status == "insufficient_data"
    assert audit_thinking_amplification_pair(-0.01, 0.01).status == "insufficient_data"
