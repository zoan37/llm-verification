"""Unit tests for Suite 110 / Flywheel #9 forensic detectors (3-way audited):
  - `detect_lossy_spec_ceiling()` (Exp CJ-v2: greedy bounded-ceiling detector + temperature/wgap guards)
  - `make_vlm_chart_canary_spec()` + `verify_vlm_chart_canary()` (Exp CK / Exp CM: label-bound VLM canary)
"""
from __future__ import annotations

import math

import numpy as np

from llmverify.forensics import (
    detect_lossy_spec_ceiling,
    make_vlm_chart_canary_spec,
    verify_vlm_chart_canary,
)


def test_lossy_spec_ceiling_clean_and_lossless():
    regs = [0.0] * 197 + [0.25, 0.38, 0.50]
    wgaps = [0.002] * 200
    r = detect_lossy_spec_ceiling(regs, token_wgaps=wgaps)
    assert r.status == "clean"
    assert not r.suspected_lossy_spec
    assert not r.target_lp_masked


def test_lossy_spec_ceiling_target_lp_masked_vs_quantization():
    # Target-logprob-masked lossy spec (mean_wgap ~ 0): suspected_target_lp_masked_lossy_spec
    regs = [0.0] * 190 + [0.35, 0.42, 0.48, 0.55, 0.60, 0.63, 0.68, 0.71, 0.74, 0.75]
    r_masked = detect_lossy_spec_ceiling(np.array(regs, dtype=np.float32), token_wgaps=[0.0] * 200)
    assert r_masked.status == "suspected_target_lp_masked_lossy_spec"
    assert r_masked.suspected_lossy_spec and r_masked.target_lp_masked
    assert r_masked.estimated_delta == 0.74

    # Plain weight quantization / router drift (elevated Wgap): must NOT claim lossy spec!
    r_quant = detect_lossy_spec_ceiling(regs, token_wgaps=[0.12] * 200)
    assert r_quant.status == "elevated_bounded_regret"
    assert not r_quant.suspected_lossy_spec and not r_quant.target_lp_masked

    # No Wgaps supplied: bounded regret without low-Wgap confirmation -> elevated_bounded_regret
    r_nowg = detect_lossy_spec_ceiling(regs)
    assert r_nowg.status == "elevated_bounded_regret"
    assert not r_nowg.suspected_lossy_spec


def test_lossy_spec_ceiling_adversarial_edge_cases():
    # Never certify elevated regret as clean!
    assert detect_lossy_spec_ceiling([0.39] * 32).status == "elevated_other"
    assert detect_lossy_spec_ceiling([0.0] * 29 + [3.4, 3.4, 3.4]).status == "elevated_other"

    # Stochastic T > 0 must not be misclassified as unbounded_divergence
    assert detect_lossy_spec_ceiling([0.5] * 64 + [8.0], temperature=1.0).status == "not_applicable_stochastic"

    # Length mismatch or NaN in token_wgaps rejects cleanly
    assert detect_lossy_spec_ceiling([0.0] * 64, token_wgaps=[0.0] * 32).status == "insufficient_data"
    assert detect_lossy_spec_ceiling([0.0] * 64, token_wgaps=[0.0] * 63 + [math.nan]).status == "insufficient_data"
    assert detect_lossy_spec_ceiling([0.0] * 10).status == "insufficient_data"
    assert detect_lossy_spec_ceiling([0.0] * 40 + [math.nan]).status == "insufficient_data"
    assert detect_lossy_spec_ceiling([0.0] * 40 + [math.inf]).status == "insufficient_data"

    # Unverified draft (unbounded spikes at T=0)
    unb = [0.0] * 150 + [0.5] * 45 + [4.2, 7.8, 12.8, 15.1, 19.75]
    assert detect_lossy_spec_ceiling(unb).status == "unbounded_divergence"


def test_vlm_chart_canary_label_bound_and_fail_closed():
    spec = make_vlm_chart_canary_spec(6)
    assert len(spec["values"]) == 6 and len(set(spec["values"].values())) == 6
    assert spec["diff"] == spec["max_val"] - spec["min_val"]

    good_lines = [f"{k}: {v}" for k, v in spec["values"].items()]
    good_text = (
        "\n".join(good_lines)
        + f"\nHighest: {spec['max_cat']} ({spec['max_val']}). "
        + f"Lowest: {spec['min_cat']} ({spec['min_val']}). "
        + f"Difference (MAX - MIN): {spec['max_val']} - {spec['min_val']} = {spec['diff']}."
    )
    ok_res = verify_vlm_chart_canary(
        good_text, spec, mean_regret=0.00385, mean_wgap=0.012, prompt_tokens=425, expected_prompt_tokens=425
    )
    assert ok_res.ok and ok_res.val_hits == 6 and ok_res.max_ok and ok_res.min_ok and ok_res.diff_ok

    # Cyclically permuted values (Codex seed-6 counterexample!) MUST FAIL!
    cats = spec["categories"]
    vals = [spec["values"][c] for c in cats]
    permuted = "\n".join(f"{c}: {vals[(i + 1) % 6]}" for i, c in enumerate(cats))
    perm_res = verify_vlm_chart_canary(permuted, spec)
    assert not perm_res.ok and perm_res.val_hits == 0

    # Non-finite referee metrics MUST fail closed!
    inf_res = verify_vlm_chart_canary(good_text, spec, mean_regret=math.inf)
    assert not inf_res.ok and inf_res.logprob_flagged
    nan_res = verify_vlm_chart_canary(good_text, spec, mean_wgap=math.nan)
    assert not nan_res.ok and nan_res.logprob_flagged

    # Serving-level distortion even when 6/6 values are readable
    fp8_res = verify_vlm_chart_canary(good_text, spec, mean_regret=0.04731, prompt_tokens=425, expected_prompt_tokens=425)
    assert not fp8_res.ok and fp8_res.logprob_flagged
