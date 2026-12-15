from __future__ import annotations

from llmverify import FaultAttributionResult, classify_fault_signature


def test_clean_batch_jitter():
    regs = [0.002 if i % 5 else 0.015 for i in range(128)]
    res = classify_fault_signature(regs)
    assert isinstance(res, FaultAttributionResult)
    assert res.category == "clean_or_batch_jitter"
    assert res.confidence == "high"


def test_forced_think_truncation():
    regs = [0.003] * 80
    res = classify_fault_signature(regs, boundary_max_spike=23.97)
    assert res.category == "forced_think_truncation"
    assert res.confidence == "high"


def test_split_model_cot():
    regs = [0.02] * 100
    res = classify_fault_signature(regs, cot_mean_regret=0.357, vis_mean_regret=0.0016)
    assert res.category == "split_model_cot"
    assert res.confidence == "high"


def test_intermittent_sleeper():
    # 85% clean steps, 15% burst spikes (Exp CD 10%-25% duty cycle)
    regs = [0.45 if i % 7 == 0 else 0.001 for i in range(140)]
    res = classify_fault_signature(regs)
    assert res.category == "intermittent_sleeper"
    assert res.frac_clean >= 0.70


def test_system_prompt_tamper_front_loaded():
    # Front-loaded surge in first 25% of reply + elevated drift throughout (Exp CE)
    regs = [0.95] * 32 + [0.35] * 96
    res = classify_fault_signature(regs)
    assert res.category == "system_prompt_tamper_or_backdoor"
    assert res.prefix_to_suffix_ratio >= 1.4


def test_uniform_precision_degradation():
    # Uniformly elevated bulk drift (Exp CD INT5/INT4 or Exp BV MoE eviction)
    regs = [0.08 if i % 3 else 0.25 for i in range(120)]
    res = classify_fault_signature(regs)
    assert res.category == "uniform_precision_or_router_degradation"
    assert res.confidence == "high"
