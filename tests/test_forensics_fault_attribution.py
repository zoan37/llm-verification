from __future__ import annotations

import math

from llmverify import FaultAttributionResult, classify_fault_signature


def test_clean_batch_jitter():
    regs = [0.0 if i % 5 else 0.015 for i in range(128)]
    res = classify_fault_signature(regs)
    assert isinstance(res, FaultAttributionResult)
    assert res.category == "clean_or_batch_jitter"
    assert res.confidence == "high"


def test_rejects_nonfinite_and_short_traces():
    assert classify_fault_signature([float("nan")] * 32).category == "insufficient_data"
    assert classify_fault_signature([0.08]).category == "insufficient_data"
    assert classify_fault_signature([0.0] * 15).category == "insufficient_data"
    assert classify_fault_signature([0.01] * 20 + [float("inf")]).category == "insufficient_data"


def test_forced_think_truncation():
    regs = [0.0] * 80
    res = classify_fault_signature(regs, boundary_max_spike=23.97)
    assert res.category == "forced_think_truncation"
    assert res.confidence == "high"


def test_split_model_cot():
    regs = [0.0] * 80 + [0.05] * 20
    res = classify_fault_signature(regs, cot_mean_regret=0.357, vis_mean_regret=0.0016)
    assert res.category == "split_model_cot"
    assert res.confidence == "high"


def test_greedy_sparse_token_only_is_ambiguous_not_sleeper():
    # Counterexample from 3-way audit: 90% zero-regret greedy trace (e.g. honest json_schema or 6-bit quant)
    # MUST NOT be misclassified as high-confidence intermittent_sleeper without per-token Wgap!
    regs = [0.0] * 90 + [2.5] * 10
    res = classify_fault_signature(regs)
    assert res.category == "ambiguous_divergence"
    assert res.confidence == "low"


def test_wgap_separates_intermittent_sleeper_from_uniform_quant():
    # Realistic greedy trace (85% zero-regret) WITH per-token Wgap:
    regs = [0.45 if i % 8 == 0 else 0.0 for i in range(160)]
    # 1. Bimodal Wgap (85% clean steps < 0.08, 15% burst spikes >= 0.20) -> intermittent_sleeper
    wg_sleeper = [0.55 if i % 8 == 0 else 0.02 for i in range(160)]
    r_sleep = classify_fault_signature(regs, token_wgaps=wg_sleeper)
    assert r_sleep.category == "intermittent_sleeper"
    assert r_sleep.confidence == "high"

    # 2. Broad elevated Wgap even on Ag@1 zero-regret tokens -> uniform_precision_or_router_degradation
    wg_uniform = [0.22 for _ in range(160)]
    r_unif = classify_fault_signature(regs, token_wgaps=wg_uniform)
    assert r_unif.category == "uniform_precision_or_router_degradation"
    assert r_unif.confidence == "high"


def test_system_prompt_tamper_front_loaded_with_realistic_greedy_zeros():
    # Realistic 80% Ag@1 (zero-regret) trace with front-loaded prefix surge (Exp CE)
    pref = [3.2 if i % 4 == 0 else 0.0 for i in range(32)]
    suff = [0.9 if i % 5 == 0 else 0.0 for i in range(96)]
    res = classify_fault_signature(pref + suff)
    assert res.category == "system_prompt_tamper_or_backdoor"
    assert res.prefix_to_suffix_ratio >= 1.4
