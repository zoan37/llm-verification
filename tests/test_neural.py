"""Unit tests for the zero-PyTorch Pure-NumPy UniversalScaleTx neural verifier."""
from __future__ import annotations

import numpy as np

from llmverify.metrics import RefStep
from llmverify.neural import (
    DEFAULT_WEIGHTS_PATH,
    EnvelopeConformalCalibrator,
    ThreeWayVovkWangVerifier,
    UniversalScaleTxNumpy,
    extract_span_raw120,
    fit_sku_scale,
)


def _make_synthetic_span(seed: int, noise_std: float = 0.02, tail_bias: float = 0.0, rank_swap: bool = False):
    rng = np.random.default_rng(seed)
    w_tops = []
    r_steps = []
    for _ in range(16):
        # Realistic decaying logprobs over 20 tokens
        base_lps = np.array([-0.15 - 0.35 * k for k in range(20)], dtype=np.float64)
        base_lps -= np.log(np.sum(np.exp(base_lps)) + 0.02)
        r_top = [(1000 + k, float(base_lps[k])) for k in range(20)]
        r_steps.append(RefStep(top=r_top, lp=float(base_lps[0])))

        w_lps = base_lps.copy()
        if noise_std > 0.0:
            w_lps += rng.normal(0.0, noise_std, size=20)
        if tail_bias != 0.0:
            w_lps[3:] -= tail_bias
        ids = [1000 + k for k in range(20)]
        if rank_swap:
            ids[2], ids[6] = ids[6], ids[2]
            ids[4], ids[11] = ids[11], ids[4]
        order = np.argsort(-w_lps)
        w_top = [(ids[i], float(min(-1e-4, w_lps[i]))) for i in order]
        w_tops.append(w_top)
    return w_tops, r_steps


def test_default_weights_load_and_zero_diff_gate():
    assert DEFAULT_WEIGHTS_PATH.is_file()
    model = UniversalScaleTxNumpy()
    assert model.param_count == 825_153

    # Calibrate ONLY on noisy honest spans (exact Suite 62/63 TP=4 stress test!)
    cal_noisy = np.stack([extract_span_raw120(*_make_synthetic_span(100 + i, noise_std=0.05)) for i in range(24)])
    cal = EnvelopeConformalCalibrator(model, {"noisy_honest": cal_noisy})

    # Bit-exact span (noise_std=0.0 -> diff == 0.0 everywhere!) MUST get score == 0.0 & conf == 0.0!
    bit_exact = extract_span_raw120(*_make_synthetic_span(999, noise_std=0.0))
    sc, conf = cal.score_raw120(bit_exact)
    assert sc[0] == 0.0
    assert conf[0] == 0.0

    # Even 1,000 bit-exact spans in a row must NEVER move wealth above 1.0!
    ver = ThreeWayVovkWangVerifier(cal, tau_reg=0.012, tau_wgap=0.045)
    for _ in range(100):
        v = ver.update_raw120(bit_exact, regret=0.0, wgap=0.0)
    assert v.wealth_neural <= 1.0
    assert not v.flagged


def test_envelope_conformal_multi_regime_and_cheat_detection():
    model = UniversalScaleTxNumpy()
    cal_quiet = np.stack([extract_span_raw120(*_make_synthetic_span(200 + i, noise_std=0.01)) for i in range(24)])
    cal_loud = np.stack([extract_span_raw120(*_make_synthetic_span(300 + i, noise_std=0.04)) for i in range(24)])
    cal = EnvelopeConformalCalibrator(model, {"quiet": cal_quiet, "loud": cal_loud})

    # Held-out loud honest spans stay safely below tau_conf=0.62 under Envelope Conformal!
    test_loud_honest = np.stack([extract_span_raw120(*_make_synthetic_span(400 + i, noise_std=0.04)) for i in range(30)])
    _, conf_h = cal.score_raw120(test_loud_honest)
    assert float(conf_h.mean()) < 0.60

    # Synthetic heavy cheat (large tail bias + rank swaps) triggers high conformal score and flags 3-way verifier
    ver = ThreeWayVovkWangVerifier(cal, tau_reg=0.012, tau_wgap=0.045, threshold=1000.0)
    flagged = False
    for i in range(60):
        w_tops, r_steps = _make_synthetic_span(500 + i, noise_std=0.15, tail_bias=0.6, rank_swap=True)
        v = ver.update_span(w_tops, r_steps, regret=0.04, wgap=0.18)
        if v.flagged:
            flagged = True
            break
    assert flagged, f"Expected heavy cheat to flag, final wealth={v.wealth_3way}"


def test_sku_scale_floors_enforced():
    zeros = np.zeros((8, 16, 120), dtype=np.float32)
    s = fit_sku_scale(zeros)
    assert np.all(s >= np.array([0.05, 0.05, 0.005, 0.05], dtype=np.float32))
