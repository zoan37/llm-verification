"""Unit tests for Suites 133-135: smoothed_conformal_p, BlackBox1DSampleTxNumpy (71.3 KiB INT8)
and ThreeRegimeConformalVerifier / TwoTierVerifier (zero-PyTorch pure NumPy).
"""
from __future__ import annotations

import sys
import numpy as np
import pytest

from llmverify.neural import (
    DEFAULT_BLACKBOX_SAMPLE_WEIGHTS_PATH,
    BlackBox1DSampleTxNumpy,
    ThreeRegimeConformalVerifier,
    TwoTierVerifier,
    build_blackbox_sample_features,
    smoothed_conformal_p,
)


def _realistic_honest_t1_windows(n: int, rng: np.random.Generator) -> np.ndarray:
    """Synthetic realistic T=1.0 LLM windows: mostly low-entropy tokens with variance-scaled ce_dev."""
    hon = np.zeros((n, 64, 6), dtype=np.float32)
    vl = rng.exponential(0.12, size=(n, 64)).astype(np.float32)
    hon[:, :, 2] = vl
    hon[:, :, 1] = rng.normal(0.0, 0.35, size=(n, 64)).astype(np.float32) * np.sqrt(vl)
    hon[:, :, 3] = rng.uniform(0.0, 1.0, size=(n, 64)).astype(np.float32)
    hon[:, :, 5] = 0.0002
    hon[:, :, 4] = (rng.uniform(0.0, 1.0, size=(n, 64)) < 0.0002).astype(np.float32)
    return hon


def test_smoothed_conformal_p_bounds_and_dominance():
    cal = np.sort(np.array([0.0] * 70 + [0.01] * 20 + [0.05] * 10, dtype=np.float64))
    rng = np.random.default_rng(42)
    p_cons = smoothed_conformal_p(0.0, cal, smooth_ties=False)
    assert p_cons == pytest.approx(1.0)
    ps = [smoothed_conformal_p(0.0, cal, smooth_ties=True, rng=rng) for _ in range(500)]
    assert all(1.0 / (len(cal) + 1) <= p <= p_cons <= 1.0 for p in ps)
    # Expected mid-rank on 70 zeros with 30 strictly greater: (1 + 30 + 0.5*70) / 101 = 66/101 ~ 0.653
    assert 0.60 < float(np.mean(ps)) < 0.71
    # Strictly above max calibration score yields exact 1/(m+1)
    assert smoothed_conformal_p(1.0, cal, smooth_ties=True, rng=rng) == pytest.approx(1.0 / (len(cal) + 1))


def test_blackbox1d_sample_int8_loads_zero_pytorch_and_scores():
    assert DEFAULT_BLACKBOX_SAMPLE_WEIGHTS_PATH.exists()
    assert DEFAULT_BLACKBOX_SAMPLE_WEIGHTS_PATH.stat().st_size < 90_000
    mdl = BlackBox1DSampleTxNumpy()
    assert mdl.param_count == 56_065
    assert "torch" not in sys.modules

    rng = np.random.default_rng(7)
    honest = _realistic_honest_t1_windows(32, rng)
    cheat = honest.copy()
    cheat[:, :, 1] -= 0.45 * np.sqrt(cheat[:, :, 2] + 0.1)
    cheat[:, 10, 1] = -6.5
    cheat[:, 10, 3] = 0.99
    cheat[:, 10, 4] = 1.0

    s_h = mdl.score_raw6(honest)
    s_c = mdl.score_raw6(cheat)
    assert s_h.shape == (32,) and np.all(np.isfinite(s_h))
    assert s_c.shape == (32,) and np.all(np.isfinite(s_c))
    assert float(s_c.mean()) > float(s_h.mean()) + 2.0

    bad = honest[:1].copy()
    bad[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        build_blackbox_sample_features(bad)


def test_three_regime_conformal_verifier_honest_and_cheat():
    assert TwoTierVerifier is ThreeRegimeConformalVerifier
    rng = np.random.default_rng(135)
    cal_greedy = np.concatenate([np.zeros(140), rng.exponential(0.02, size=60)])
    cal_sample = _realistic_honest_t1_windows(160, rng)

    # 1. Honest stream stays unflagged
    v_hon = ThreeRegimeConformalVerifier(
        cal_greedy_regrets=cal_greedy,
        cal_sample_raw6=cal_sample,
        smooth_ties=True,
        seed=11,
    )
    hon_test = _realistic_honest_t1_windows(40, np.random.default_rng(99))
    for i in range(40):
        st = v_hon.update_greedy_blackbox(float(cal_greedy[i % len(cal_greedy)]))
        st = v_hon.update_sample_blackbox(hon_test[i])
    assert not st["flagged"]
    assert st["wealth"] < 100.0
    assert st["wealth"] == pytest.approx(sum(st["tiers"].values()) / len(st["tiers"]))

    # 2. Greedy cheat stream flags quickly under smoothed-tie conformal regret
    v_gr = ThreeRegimeConformalVerifier(cal_greedy_regrets=cal_greedy, smooth_ties=True, seed=22)
    flagged_at = None
    for step in range(1, 50):
        st = v_gr.update_greedy_blackbox(float(rng.uniform(0.08, 0.25)))
        if st["flagged"]:
            flagged_at = step
            break
    assert flagged_at is not None and flagged_at <= 25

    # 3. T=1.0 degraded + junk-spike stream flags quickly via BlackBox1D-Sample tier
    v_sa = ThreeRegimeConformalVerifier(cal_sample_raw6=cal_sample, smooth_ties=True, seed=33)
    flagged_sa = None
    cht_stream = _realistic_honest_t1_windows(50, np.random.default_rng(55))
    cht_stream[:, :, 1] -= 0.45 * np.sqrt(cht_stream[:, :, 2] + 0.1)
    cht_stream[:, 10, 1] = -6.5
    cht_stream[:, 10, 3] = 0.99
    cht_stream[:, 10, 4] = 1.0
    for step in range(1, 51):
        st = v_sa.update_sample_blackbox(cht_stream[step - 1])
        if st["flagged"]:
            flagged_sa = step
            break
    assert flagged_sa is not None and flagged_sa <= 25

    # 4. Suite 139 red-team regression: CE-cancelled PIT-shifted stream (`ce_dev == 0`!) still flags via ComboZ!
    v_adv = ThreeRegimeConformalVerifier(cal_sample_raw6=cal_sample, smooth_ties=True, seed=44)
    adv_stream = _realistic_honest_t1_windows(40, np.random.default_rng(77))
    adv_stream[:, :, 1] = 0.0  # Exact zero CE shift (`|ce_z| == 0`!)
    adv_stream[:, :, 3] = np.clip(adv_stream[:, :, 3] * 0.45, 0.0, 1.0)  # Sharpened PIT bias
    flagged_adv = None
    for step in range(1, 41):
        st = v_adv.update_sample_blackbox(adv_stream[step - 1])
        if st["flagged"]:
            flagged_adv = step
            break
    assert flagged_adv is not None and flagged_adv <= 20
    assert "p_sample_bb_lo" in st and "p_sample_combo" in st
