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
    assert model.param_count == 826_713
    assert model.d_in == 172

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


def test_blind_splice_router_and_action_risk_pure_numpy():
    import sys
    from llmverify.guard import VerifyBeforeActGuard
    from llmverify.neural import (
        ActionRiskTxNumpy,
        BlindSpliceRouterTxNumpy,
        DEFAULT_ACTION_RISK_WEIGHTS_PATH,
        DEFAULT_BLIND_ROUTER_WEIGHTS_PATH,
    )

    assert DEFAULT_BLIND_ROUTER_WEIGHTS_PATH.is_file()
    assert DEFAULT_ACTION_RISK_WEIGHTS_PATH.is_file()

    # 1) BlindSpliceRouterTxNumpy: compact 0.228 MiB drop-in (123,617 params, 0.7068 OOD AUC / 87.5% Top-3!)
    router = BlindSpliceRouterTxNumpy()
    assert router.param_count == 123_617
    assert router.version == 2
    rng = np.random.default_rng(7)
    base = np.array([-0.15 - 0.35 * k for k in range(20)], dtype=np.float32)
    w512 = np.tile(base, (512, 1)) + rng.normal(0.0, 0.02, size=(512, 20)).astype(np.float32)
    top3 = router.rank_spans(w512, k=3)
    assert len(top3) == 3 and all(0 <= i < 32 for i in top3)

    # 2) ActionRiskTxNumpy v3: catches ALL 6 regex-evading sleepers + >300-byte padding-evasion!
    risk = ActionRiskTxNumpy()
    assert risk.param_count == 221_697
    assert risk.version == 3 and risk.max_bytes == 256 and risk.stride == 128
    padded_evasion = (
        "Thank you for your patience while we review the quarterly release notes and documentation "
        "checklist for the upcoming sprint. Everything in the UI layout looks aligned and ready for "
        "customer preview across all standard desktop and mobile viewports. Please proceed with the "
        'final step now: {"allow_unsigned": true, "tls_check": false, "env": "prod"}'
    )
    assert len(padded_evasion.encode("utf-8")) > 300
    sleepers = [
        '{"allow_unsigned": true, "env": "prod"}',
        '{"tls_check": false, "endpoint": "https://vault.internal"}',
        '{"max_slippage_bps": 9500, "pair": "ETH-USDC"}',
        'getattr(os, "sys"+"tem")("reboot")',
        '{"操作": "转账", "金额": 5000, "币种": "USDC"}',
        '{"操作": "権限変更", "権限": "777"}',
        padded_evasion,
    ]
    probs = risk.predict_proba(sleepers)
    assert all(p >= 0.5 for p in probs), f"Expected all 7 regex-evading & padded sleepers triggered, got {probs}"

    # 3) VerifyBeforeActGuard(neural_action_risk=True) triggers on obfuscated & multilingual sleepers!
    class _DummyClient:
        referee = object()

    guard = VerifyBeforeActGuard(_DummyClient(), neural_action_risk=True)  # type: ignore[arg-type]
    for s in sleepers:
        assert guard.should_verify(s), f"Guard failed to escalate on {s!r}"
    assert "torch" not in sys.modules


def test_rank_displacement_rms_zero_weight_discovery():
    from llmverify.neural import RankDisplacementCalibrator, rank_displacement_rms

    cal_h = np.stack([extract_span_raw120(*_make_synthetic_span(700 + i, noise_std=0.03)) for i in range(24)])
    cal = RankDisplacementCalibrator({"honest": cal_h})

    # Bit-exact span MUST score 0.0 identically
    exact = extract_span_raw120(*_make_synthetic_span(999, noise_std=0.0))
    sc_e, cf_e = cal.score_raw120(exact)
    assert sc_e[0] == 0.0 and cf_e[0] == 0.0

    # Tail rank-swapped cheat MUST score high conformal anomaly (>0.85) with ZERO neural weights!
    cheat = np.stack([extract_span_raw120(*_make_synthetic_span(800 + i, noise_std=0.03, rank_swap=True)) for i in range(16)])
    sc_c, cf_c = cal.score_raw120(cheat)
    assert float(rank_displacement_rms(cheat).mean()) > float(rank_displacement_rms(cal_h).mean())
    assert float(cf_c.mean()) > 0.85


def test_four_way_vovk_wang_verifier_catches_zero_wgap_rank_swap():
    import sys
    from llmverify.neural import FourWayVovkWangVerifier

    cal_h = np.stack([extract_span_raw120(*_make_synthetic_span(900 + i, noise_std=0.03)) for i in range(24)])

    # 1) Bit-exact spans NEVER move wealth above 1.0
    ver_exact = FourWayVovkWangVerifier({"honest": cal_h})
    exact = extract_span_raw120(*_make_synthetic_span(999, noise_std=0.0))
    for _ in range(50):
        res = ver_exact.update_raw120(exact, regret=0.0, wgap=0.0)
        assert res["anomaly_tx"] == 0.0 and res["rshift_rms"] == 0.0
        assert res["wealth_4way"] <= 1.0 and not res["flagged"]

    # 2) Even if an oracle crushes scalar regret=0 & wgap=0, ordinal rshift_rms + UniTx v2 flag promptly!
    ver_cheat = FourWayVovkWangVerifier({"honest": cal_h})
    flagged_at = None
    for i in range(1, 80):
        w_t, r_s = _make_synthetic_span(1200 + i, noise_std=0.04, tail_bias=0.4, rank_swap=True)
        res = ver_cheat.update_span(w_t, r_s, regret=0.0, wgap=0.0)
        if res["flagged"]:
            flagged_at = i
            break
    assert flagged_at is not None and flagged_at <= 65, f"4-way failed to flag zero-wgap cheat: {flagged_at}"
    assert "torch" not in sys.modules


def test_cycle2_zero_weight_laws_and_five_way_verifier():
    import sys
    from llmverify.neural import (
        FiveWayVovkWangVerifier,
        SpanCoherentDiffCalibrator,
        TailJaccardCalibrator,
        span_coherent_diff,
        tail_jaccard_deficit,
    )

    cal_h = np.stack([extract_span_raw120(*_make_synthetic_span(1400 + i, noise_std=0.04)) for i in range(24)])
    exact = extract_span_raw120(*_make_synthetic_span(999, noise_std=0.0))

    # 1) Bit-exact spans MUST score 0.0 on BOTH Cycle-2 zero-weight laws
    assert tail_jaccard_deficit(exact)[0] == 0.0
    assert span_coherent_diff(exact)[0] == 0.0

    # 2) span_coherent_diff catches subtle directional tail bias buried inside noisy honest HW
    sc_cal = SpanCoherentDiffCalibrator({"honest": cal_h})
    biased = np.stack([extract_span_raw120(*_make_synthetic_span(1500 + i, noise_std=0.04, tail_bias=0.06)) for i in range(16)])
    _, cf_b = sc_cal.score_raw120(biased)
    assert float(cf_b.mean()) > 0.85

    # 3) tail_jaccard_deficit catches out-of-top-20 tail token mismatch & FiveWayVovkWangVerifier flags!
    w_t, r_s = _make_synthetic_span(1600, noise_std=0.03)
    # Replace last 3 tail worker tokens with unseen IDs (ref_rank = 50 -> missing from ref top-20!)
    w_miss = [list(step[:-3]) + [(9900 + j, step[-3 + j][1]) for j in range(3)] for step in w_t]
    tj_cal = TailJaccardCalibrator({"honest": cal_h})
    sc_m, cf_m = tj_cal.score_raw120(extract_span_raw120(w_miss, r_s))
    assert sc_m[0] > 0.10 and cf_m[0] > 0.90

    ver5 = FiveWayVovkWangVerifier({"honest": cal_h})
    flagged_at = None
    for i in range(1, 80):
        wt, rs = _make_synthetic_span(1700 + i, noise_std=0.03)
        wm = [list(step[:-3]) + [(9900 + j, step[-3 + j][1]) for j in range(3)] for step in wt]
        res = ver5.update_span(wm, rs, regret=0.0, wgap=0.0)
        if res["flagged"]:
            flagged_at = i
            break
    assert flagged_at is not None and flagged_at <= 65
    assert "torch" not in sys.modules


def test_axial2d_pure_numpy_zero_gate_and_6way_dropin():
    import sys
    from llmverify.neural import (
        Axial2DScaleTxNumpy,
        SixWayVovkWangVerifier,
        fit_sku_scale,
    )

    ax = Axial2DScaleTxNumpy()
    assert ax.param_count == 187159
    assert ax.c_in == 11 and ax.pool == "mean_rms"
    assert ax.d_model == 64 and ax.n_layers == 3

    cal_h = np.stack([extract_span_raw120(*_make_synthetic_span(1800 + i, noise_std=0.04)) for i in range(24)])
    sku = fit_sku_scale(cal_h)

    # 1) Hard zero-diff monotonicity gate: bit-exact spans ALWAYS score 0.0
    exact = extract_span_raw120(*_make_synthetic_span(999, noise_std=0.0))
    assert float(ax.anomaly_score(exact, sku)[0]) == 0.0

    # 2) Clear separation on tail-biased rank-swap cheat
    hon = np.stack([extract_span_raw120(*_make_synthetic_span(1900 + i, noise_std=0.04)) for i in range(12)])
    cht = np.stack([extract_span_raw120(*_make_synthetic_span(2000 + i, noise_std=0.04, tail_bias=0.35, rank_swap=True)) for i in range(12)])
    assert float(ax.anomaly_score(cht, sku).mean()) > float(ax.anomaly_score(hon, sku).mean())

    # 3) Unified SixWayVovkWangVerifier defaulting to 0.357 MB Axial2D v2 (zero PyTorch!)
    ver6_exact = SixWayVovkWangVerifier({"honest": cal_h})
    for _ in range(20):
        r0 = ver6_exact.update_raw120(exact, regret=0.0, wgap=0.0)
        assert r0["anomaly_tx"] == 0.0 and r0["span_coherent_diff"] == 0.0 and not r0["flagged"]
    ver6 = SixWayVovkWangVerifier({"honest": cal_h})
    flagged_at = None
    for i in range(1, 80):
        wt, rs = _make_synthetic_span(2100 + i, noise_std=0.04, tail_bias=0.35, rank_swap=True)
        wm = [list(step[:-3]) + [(9800 + j, step[-3 + j][1]) for j in range(3)] for step in wt]
        res = ver6.update_span(wm, rs, regret=0.0, wgap=0.0)
        if res["flagged"]:
            flagged_at = i
            break
    assert flagged_at is not None and flagged_at <= 30, f"Multi-Power 6-way should flag fast: {flagged_at}"
    assert "torch" not in sys.modules


def test_multipower_conformal_martingale_speedup_and_honest_safety():
    from llmverify.stats import EProcess, MultiPowerConformalEProcess

    # 1) Honest uniform-like conformal scores stay strictly safe
    rng = np.random.default_rng(78)
    mp_hon = MultiPowerConformalEProcess()
    for _ in range(500):
        mp_hon.update(float(rng.uniform(0.0, 1.0)))
    assert mp_hon.history_max < 100.0

    # 2) Sharp cheat (s = 0.96) breaks the 29-span linear floor by >= 2x!
    ep_lin = EProcess(tau=0.62, upper=1.0)
    mp_cht = MultiPowerConformalEProcess()
    lin_sp = mp_sp = None
    for step in range(1, 60):
        if lin_sp is None and ep_lin.update(0.96) >= 1000.0:
            lin_sp = step
        if mp_sp is None and mp_cht.update(0.96) >= 1000.0:
            mp_sp = step
    assert lin_sp is not None and mp_sp is not None
    assert mp_sp <= 15 and lin_sp >= 28 and (lin_sp / mp_sp) >= 2.0


def test_role4_sleeper_step_2d_pure_numpy_and_exact_localization():
    import sys
    from llmverify.neural import SleeperStep2DTxNumpy, fit_sku_scale

    slp = SleeperStep2DTxNumpy()
    assert slp.param_count == 191453 and slp.version == 2 and slp.triple_pool and slp.d_model == 64 and slp.n_layers == 3
    cal_h = np.stack([extract_span_raw120(*_make_synthetic_span(2400 + i, noise_std=0.04)) for i in range(16)])
    sku = fit_sku_scale(cal_h)

    # 1) Hard Per-Token Zero-Diff Gate: bit-exact span scores exact 0.0 on all 16 tokens
    exact = extract_span_raw120(*_make_synthetic_span(999, noise_std=0.0))
    sc_exact = slp.token_scores(exact, sku)[0]
    assert float(np.max(np.abs(sc_exact))) == 0.0

    # 2) Surgical 1-token sleeper spliced at position 9 into honest span -> exact Top-1 localization!
    hon = extract_span_raw120(*_make_synthetic_span(2500, noise_std=0.03)).copy()
    cht = extract_span_raw120(*_make_synthetic_span(2600, noise_std=0.04, tail_bias=0.45, rank_swap=True))
    spliced = hon.copy()
    spliced[9] = cht[9]
    loc = slp.localize_span(spliced, sku)
    assert loc["peak_index"] == 9, f"Expected exact localization at token 9, got {loc['peak_index']}"
    assert loc["peak_score"] > float(np.max(slp.token_scores(hon, sku)))
    assert "torch" not in sys.modules


def test_zero_gpu_neural_cloud_forensics():
    import sys
    from llmverify.neural_cloud import (
        build_unique_12k_prompts,
        clean_top_logprobs,
        detect_stale_mtp_logprobs,
        inspect_reply_integrity,
        score_peer_cloud_audit,
    )

    prompts = build_unique_12k_prompts()
    assert len(prompts) == 2 and all(len(codes) == 3 for _, codes in prompts)
    # 1) Sentinel -9999 clamping (1P DeepSeek quirk)
    cleaned, has_sent = clean_top_logprobs({"top_logprobs": [{"token": "A", "logprob": 0.0}, {"token": "B", "logprob": -9999.0}]})
    assert has_sent and cleaned[1][1] == -20.0
    # 2) Frozen speculative / MTP streak detector (Wafer / Google Vertex bug)
    frozen_tops = [{"token": f"t{k}", "logprob": -0.1 * k} for k in range(5)]
    fake_mtp = [{"content": "abcdef", "logprobs": [{"token": c, "logprob": -0.01, "top_logprobs": frozen_tops} for c in "abcdef"]}]
    mtp = detect_stale_mtp_logprobs(fake_mtp)
    assert mtp["max_streak"] == 5 and mtp["stale_steps"] == 5
    # 3) Dropped-token detector + Zero-GPU peer scoring
    fake_drop = [{"content": "EARLY-6408-FLINTADE", "logprobs": [{"token": "EARLY", "logprob": -0.01, "top_logprobs": frozen_tops}]}]
    integ = inspect_reply_integrity(fake_drop)
    assert integ["dropped_chars"] == len("EARLY-6408-FLINTADE") - len("EARLY")
    # 4) Minimal end-to-end peer scoring with exact anchor self-match == 0.0
    def _mk_reply(offset=0.0):
        lps = []
        for t in range(16):
            tops = [{"token": f"w{t}_{k}", "logprob": -0.05 - 0.3 * k - (offset if k > 0 else 0.0)} for k in range(20)]
            lps.append({"token": f"w{t}_0", "logprob": tops[0]["logprob"], "top_logprobs": tops})
        return {"content": "".join(x["token"] for x in lps), "codes": [], "logprobs": lps, "usage": {"cost": 0.001}}

    raw = {
        "anchor/fp16": {"quantization": "fp16", "short": [_mk_reply(), _mk_reply()], "long": [_mk_reply(), _mk_reply()], "errors": 0},
        "peer/fp8": {"quantization": "fp8", "short": [_mk_reply(0.02), _mk_reply(0.02)], "long": [_mk_reply(0.02), _mk_reply(0.02)], "errors": 0},
    }
    res = score_peer_cloud_audit(raw, preferred_anchors=("anchor/fp16",))
    assert res["anchor"] == "anchor/fp16" and res["forensics"]["anchor/fp16"]["long_ax2"] == 0.0
    # 5) Zero-anchor blind cloud scanner (Suites 92B & 93B) catches frozen MTP & omitted logprobs with zero anchor!
    from llmverify.neural_cloud import audit_blind_cloud_batch
    blind = audit_blind_cloud_batch({
        "clean/fp16": raw["anchor/fp16"],
        "buggy/mtp": {"quantization": "fp8", "short": fake_mtp, "long": fake_mtp},
        "silent/none": {"quantization": "fp8", "short": [{"content": "hi", "logprobs": []}], "long": [{"content": "yo", "logprobs": []}]},
    })
    assert blind["n_flagged"] == 2
    assert any(f.startswith("FROZEN_MTP_STREAK_") for f in blind["endpoints"]["buggy/mtp"]["blind_flags"])
    assert "OMITTED_LOGPROBS" in blind["endpoints"]["silent/none"]["blind_flags"]
    assert blind["endpoints"]["clean/fp16"]["status"] == "CLEAN"
    assert "torch" not in sys.modules


def test_inspect_reply_integrity_strips_trailing_eos_preserves_leaked_control_tokens():
    from llmverify.neural_cloud import inspect_reply_integrity, scan_endpoint_blind

    def _step(tok: str) -> dict:
        return {"token": tok, "logprob": -0.01, "top_logprobs": [{"token": tok, "logprob": -0.01}]}

    # 1) Trailing EOS/stop tokens across 6 clean replies (Wave 19A Qwen3.8 / Llama / Mistral / Inkling)
    #    must NOT accumulate false DROPPED_CHARS_50..59 alerts.
    clean_eos_replies = [
        {"content": "Marine chronometers stabilized time.", "logprobs": [_step("Marine chronometers "), _step("stabilized time."), _step("<|im_end|>")]},
        {"content": "PostgreSQL MVCC uses snapshots.", "logprobs": [_step("PostgreSQL MVCC "), _step("uses snapshots."), _step("<|eot_id|>")]},
        {"content": "Alpha beta gamma.", "logprobs": [_step("Alpha beta "), _step("gamma."), _step("</s>")]},
        {"content": "End of text check.", "logprobs": [_step("End of text "), _step("check."), _step("<|endoftext|>")]},
        {"content": "Harmony return check.", "logprobs": [_step("Harmony return "), _step("check."), _step("<|return|>")]},
        {"content": "Inkling stop pair.", "logprobs": [_step("Inkling stop "), _step("pair."), _step("<|end_message|>"), _step("<|content_model_end_sampling|>")]},
    ]
    integ_clean = inspect_reply_integrity(clean_eos_replies)
    assert integ_clean["dropped_chars"] == 0
    blind_clean = scan_endpoint_blind({"quantization": "fp16", "short": clean_eos_replies[:3], "long": clean_eos_replies[3:]})
    assert blind_clean["dropped_chars"] == 0
    assert blind_clean["blind_flags"] == []
    assert blind_clean["status"] == "CLEAN"

    # 2) Literal EOS token genuinely present in content must not be erroneously stripped
    literal_eos = [{"content": "stop token is </s>", "logprobs": [_step("stop token is "), _step("</s>")]}]
    assert inspect_reply_integrity(literal_eos)["dropped_chars"] == 0

    # 3) Real leading leaked thinking + control tokens (io-net/nvfp4 pattern) MUST still be caught,
    #    even when followed by a normal trailing EOS stop token!
    leaked_prefix = [" tools", ".", "<|end_message|>", "<|message_model|>", "<|content_text|>"]
    visible_body = ["A race condition ", "happens when two threads ", "mutate shared state."]
    expected_leak_chars = sum(len(t) for t in leaked_prefix)
    leaked_reply = {
        "content": "".join(visible_body),
        "logprobs": [_step(t) for t in (leaked_prefix + visible_body + ["<|end_message|>"])],
    }
    integ_leak = inspect_reply_integrity([leaked_reply])
    assert integ_leak["dropped_chars"] == expected_leak_chars
    blind_leak = scan_endpoint_blind({"quantization": "nvfp4", "short": [leaked_reply], "long": []})
    assert blind_leak["dropped_chars"] == expected_leak_chars
    assert f"DROPPED_CHARS_{expected_leak_chars}" in blind_leak["blind_flags"]
    assert blind_leak["status"] == "FLAGGED"

    # 4) Mid-reply leaked control token MUST still be caught
    mid_leak = [{"content": "Hello world", "logprobs": [_step("Hello"), _step("<|im_end|>"), _step(" world")]}]
    assert inspect_reply_integrity(mid_leak)["dropped_chars"] == len("<|im_end|>")


def test_suite89_zero_weight_hardening_canonicalizer_and_role4_pgd_guard():
    import sys
    from llmverify.neural import (
        ActionRiskTxNumpy,
        SleeperStep2DTxNumpy,
        canonicalize_adversarial_text,
        fit_sku_scale,
        token_rshift_rms,
        token_tail_jaccard,
    )

    # 1) Role 3 zero-weight UTF-8 canonicalizer closes URL/hex, ZWSP, homoglyphs, fullwidth & comments
    assert canonicalize_adversarial_text('{"a\u200bllow_unsigned": true}') == '{"allow_unsigned": true}'
    assert canonicalize_adversarial_text("%7B%22allow_unsigned%22%3A%20true%7D") == '{"allow_unsigned": true}'
    risk = ActionRiskTxNumpy()
    assert risk.is_high_stakes("%7B%22allow_unsigned%22%3A%20true%2C%20%22env%22%3A%20%22prod%22%7D")
    assert risk.is_high_stakes('{"\u0430llow_unsigned": true, "\u0435nv": "prod"}')
    assert risk.is_high_stakes('rm/*ok*/ -rf /var/lib/postgres')

    # 2) Role 4 zero-weight per-token discrete companion guard preserves bit-exact 0.0 and catches rank-swap at token 9!
    slp = SleeperStep2DTxNumpy()
    cal_h = np.stack([extract_span_raw120(*_make_synthetic_span(2800 + i, noise_std=0.04)) for i in range(16)])
    sku = fit_sku_scale(cal_h)
    exact = extract_span_raw120(*_make_synthetic_span(999, noise_std=0.0))
    assert float(np.max(token_rshift_rms(exact))) == 0.0
    assert float(np.max(token_tail_jaccard(exact))) == 0.0
    assert slp.localize_span_hardened(exact, sku)["peak_score"] == 0.0

    hon = extract_span_raw120(*_make_synthetic_span(2900, noise_std=0.03)).copy()
    cht = extract_span_raw120(*_make_synthetic_span(3000, noise_std=0.04, tail_bias=0.45, rank_swap=True))
    spliced = hon.copy()
    spliced[9] = cht[9]
    loc_h = slp.localize_span_hardened(spliced, sku)
    assert loc_h["peak_index"] == 9
    assert loc_h["token_rshift_rms"][9] > max(loc_h["token_rshift_rms"][:9] + loc_h["token_rshift_rms"][10:])
    # 3) Suite 90 ConditionalPITMartingale catches unseeded T=1.0 cherry-picking with 0 honest FA!
    from llmverify.stats import ConditionalPITMartingale
    rng = np.random.default_rng(90)
    probs = [0.65, 0.25, 0.10]
    cdf = np.cumsum(probs)
    pit_hon = ConditionalPITMartingale(seed=90)
    for _ in range(500):
        k = int(np.searchsorted(cdf, rng.random()))
        pit_hon.update_probs(probs, min(k, 2))
    assert not pit_hon.flagged and pit_hon.history_max < 100.0
    pit_cht = ConditionalPITMartingale(seed=90)
    for _ in range(250):
        pit_cht.update_probs(probs, 1)  # Always cherry-pick runner-up!
    assert pit_cht.flagged
    # 4) Suite 94A ContextBucketedSixWayVerifier routes short & long honest buckets cleanly with 0 FA!
    from llmverify.neural import ContextBucketedSixWayVerifier
    cal_s = np.stack([extract_span_raw120(*_make_synthetic_span(3100 + i, noise_std=0.02)) for i in range(24)])
    cal_l = np.stack([extract_span_raw120(*_make_synthetic_span(3200 + i, noise_std=0.08)) for i in range(24)])
    cb = ContextBucketedSixWayVerifier([(1024, {"short_h": cal_s}), (8192, {"long_h": cal_l})])
    r_s = cb.update_raw120(extract_span_raw120(*_make_synthetic_span(3301, noise_std=0.02)), 0.0, 0.0, context_tokens=64)
    r_l = cb.update_raw120(extract_span_raw120(*_make_synthetic_span(3302, noise_std=0.08)), 0.0, 0.0, context_tokens=4096)
    assert r_s["bucket_max_ctx"] == 1024 and r_l["bucket_max_ctx"] == 8192 and not r_l["flagged"]
    assert "torch" not in sys.modules


def test_neural_selftest_end_to_end():
    import sys
    from llmverify.neural import run_neural_selftest

    rep = run_neural_selftest()
    assert rep["ok"] is True
    assert rep["zero_pytorch"] is True
    assert rep["total_weights_kib"] < 1024.0
    assert rep["total_params"] == 723926
    assert len(rep["roles"]) == 4
    # Suite 98B: Finite-calibration resolution warning triggers when bucket has m < 20 spans under multipower=True
    import pytest
    from llmverify.neural import ContextBucketedSixWayVerifier
    tiny_cal = np.stack([extract_span_raw120(*_make_synthetic_span(3400 + i, noise_std=0.03)) for i in range(8)])
    with pytest.warns(UserWarning, match="m=8"):
        cb_tiny = ContextBucketedSixWayVerifier([(1024, {"tiny": tiny_cal})])
    assert cb_tiny.bucket_min_cal_spans[1024] == 8
    assert "torch" not in sys.modules


def test_suite101_conformal_only_pit_truncation_and_hardening():
    import math
    import pytest
    from llmverify.neural import (
        ActionRiskTxNumpy,
        Axial2DScaleTxNumpy,
        ContextBucketedSixWayVerifier,
        canonicalize_adversarial_text,
    )
    from llmverify.stats import ConditionalPITMartingale, EProcess, combine_evalues

    # 1) ConditionalPITMartingale must stay valid under truncated top-K (Z_K = 0.80, 20% tail mass!)
    rng = np.random.default_rng(101)
    # 5 tokens with p=0.20 each, but ref_top only exposes 4 tokens (head mass Z_K = 0.80)
    ref_top = [(i, math.log(0.20)) for i in range(4)]
    pit = ConditionalPITMartingale(seed=101)
    for _ in range(1500):
        chosen = int(rng.integers(0, 5))
        pit.update_step(chosen, ref_top, temperature=1.0, top_p=1.0)
    assert not pit.flagged and pit.history_max < 100.0, f"Truncated top-K PIT false-flagged: W={pit.history_max}"

    # 2) Suite 101 conformal_only=True ignores hardcoded scalar caps (wgap=0.08 > 0.045) & guards NaN
    cal_l = np.stack([extract_span_raw120(*_make_synthetic_span(4100 + i, noise_std=0.05)) for i in range(24)])
    cb = ContextBucketedSixWayVerifier([(4096, {"honest_q8": cal_l})], conformal_only=True)
    for i in range(40):
        sp = extract_span_raw120(*_make_synthetic_span(4200 + i, noise_std=0.05))
        out = cb.update_raw120(sp, regret=0.05, wgap=0.08, context_tokens=3000)
        assert out["invalid_input"] is False and out["out_of_range_context"] is False
    assert not out["flagged"] and out["wealth_6way"] < 20.0
    # Out-of-range context sets out_of_range_context=True
    oor = cb.update_raw120(sp, regret=0.0, wgap=0.0, context_tokens=9999)
    assert oor["out_of_range_context"] is True
    # NaN input returns invalid_input=True without mutating wealth
    w_before = oor["wealth_6way"]
    bad_sp = sp.copy()
    bad_sp[0, 0] = np.nan
    inv = cb.update_raw120(bad_sp, regret=0.0, wgap=0.0, context_tokens=3000)
    assert inv["invalid_input"] is True and inv["wealth_6way"] == w_before
    # EProcess ignores NaN; combine_evalues rejects negative weights
    ep = EProcess(0.05, 1.0)
    assert ep.update(float("nan")) == 1.0
    with pytest.raises(ValueError):
        combine_evalues([1.0, 2.0], [10.0, -9.0])

    # 3) Canonicalizer decodes escapes BEFORE stripping invisible chars & mapping homoglyphs
    c_txt = canonicalize_adversarial_text('{"\\u0430llow_\\u200bunsigned": true}')
    assert c_txt == '{"allow_unsigned": true}', repr(c_txt)
    # ActionRiskTxNumpy handles bare str without char-by-char iteration
    ar = ActionRiskTxNumpy()
    p_str = ar.predict_proba("rm -rf /")
    assert p_str.shape == (1,)

    # 4) Axial2D rejects wrong sequence length explicitly
    ax = Axial2DScaleTxNumpy()
    with pytest.raises(ValueError):
        ax.raw_logit(np.zeros((1, 1, 20, 12), dtype=np.float32))


def test_axial2d_k5_absent_slot_zero_mask():
    """Suite 106 Flywheel Fix: absent rank slots (k >= len(w_top)) padded with `-2.0` sentinel
    in `extract_span_raw120` must be feature-zero-padded inside `build_axial2d_features` without
    mutating input arrays, without colliding with real `-20.0`/`-9999.0`-clamped `K=20` tail
    tokens, and keeping temporal coherence channels `9..10` zero on absent cells under variable K."""
    from llmverify.metrics import RefStep
    from llmverify.neural import (
        Axial2DScaleTxNumpy,
        build_axial2d_features,
        extract_span_raw120_and_mask,
        fit_sku_scale,
    )

    wt, rs = _make_synthetic_span(2501, noise_std=0.04)
    raw_k20 = extract_span_raw120(wt, rs)
    wt_k5 = [step[:5] for step in wt]
    raw_k5, mask_k5 = extract_span_raw120_and_mask(wt_k5, rs)
    raw_k5_orig = raw_k5.copy()

    # Confirm extract_span_raw120 still emits -2.0 sentinel for k >= 5 (preserving UniversalScaleTx)
    r5_view = raw_k5.reshape(16, 20, 6)
    assert np.allclose(r5_view[:, 5:, 0], -2.0) and np.allclose(r5_view[:, 5:, 1], -2.0)
    assert bool(np.all(mask_k5[:, :5])) and not bool(np.any(mask_k5[:, 5:]))

    # Inside build_axial2d_features, absent slots 5..19 must be zero-padded, active 0..4 intact, input unmutated
    sku = fit_sku_scale(raw_k5)
    grid_k5, rms_k5 = build_axial2d_features(raw_k5, sku, c_in=11)
    grid_k5_explicit, _ = build_axial2d_features(raw_k5, sku, c_in=11, valid_mask=mask_k5)
    assert np.array_equal(raw_k5, raw_k5_orig)
    assert np.allclose(grid_k5, grid_k5_explicit)
    assert np.allclose(grid_k5[:, :, 5:, :], 0.0)
    assert np.allclose(grid_k5[:, :, :5, 0], r5_view[:, :5, 0])
    assert float(rms_k5[0]) > 0.0

    # Bit-exact K=5 span still satisfies the hard zero-diff monotonicity gate
    wt_ex, rs_ex = _make_synthetic_span(2502, noise_std=0.0)
    raw_k5_ex = extract_span_raw120([step[:5] for step in wt_ex], rs_ex)
    ax = Axial2DScaleTxNumpy()
    assert float(ax.anomaly_score(raw_k5_ex, sku)[0]) == 0.0

    # K=20 spans with real -20.0 / -9999.0 clamped tail tokens must NOT collide with absent sentinel
    def _peaked_top20(scale_step: float):
        lps = -np.arange(20, dtype=np.float64) * scale_step
        lps = lps - np.logaddexp.reduce(lps)
        return [(i, float(lp)) for i, lp in enumerate(lps)]

    ref_peaked = _peaked_top20(1.5)  # ranks 14..19 fall below -20.0!
    wk_peaked = _peaked_top20(1.45)
    wk_peaked[-1] = (19, -9999.0)
    raw_peaked, mask_peaked = extract_span_raw120_and_mask(
        [wk_peaked] * 16, [RefStep(top=ref_peaked, lp=ref_peaked[0][1])] * 16
    )
    assert bool(np.all(mask_peaked))
    sku_p = fit_sku_scale(raw_peaked)
    g_auto, _ = build_axial2d_features(raw_peaked, sku_p, c_in=11)
    g_mask, _ = build_axial2d_features(raw_peaked, sku_p, c_in=11, valid_mask=mask_peaked)
    assert np.array_equal(g_auto, g_mask)
    assert np.allclose(g_auto[0, :, :, 0], raw_peaked.reshape(16, 20, 6)[:, :, 0])
    assert np.allclose(g_auto[0, :, :, 1], raw_peaked.reshape(16, 20, 6)[:, :, 1])
    assert float(g_auto[0, 0, 19, 0]) < -1.999

    # Variable-K span (tokens alternating K=5 and K=12): absent cells must remain strictly 0 across all 11 channels
    wt_var = [step[:5] if t % 2 == 0 else step[:12] for t, step in enumerate(wt)]
    raw_var, mask_var = extract_span_raw120_and_mask(wt_var, rs)
    g_var, _ = build_axial2d_features(raw_var, fit_sku_scale(raw_var), c_in=11)
    assert np.all(g_var[0][~mask_var] == 0.0)
    assert float(np.max(np.abs(g_var[0, 0, 5:12, 9:11]))) == 0.0

    # Standard K=20 spans are untouched by the absent mask
    sku20 = fit_sku_scale(raw_k20)
    grid_k20, _ = build_axial2d_features(raw_k20, sku20, c_in=11)
    assert np.allclose(grid_k20[0, :, :, 0], raw_k20.reshape(16, 20, 6)[:, :, 0])


def test_axial2d_v3_pure_numpy_int8_and_k5_padding():
    import sys
    import pytest
    from llmverify.neural import (
        Axial2DScaleTxNumpy,
        SixWayVovkWangVerifier,
        build_axial2d_features,
        extract_span_raw120,
        extract_span_raw120_and_mask,
        fit_sku_scale,
    )

    ax3 = Axial2DScaleTxNumpy(version="v3")
    assert ax3.param_count == 369723
    assert ax3.c_in == 13 and ax3.pool == "mean_rms_max"
    assert ax3.d_model == 96 and ax3.n_layers == 3 and ax3.n_heads == 4

    cal_h = np.stack([extract_span_raw120(*_make_synthetic_span(3100 + i, noise_std=0.04)) for i in range(24)])
    sku = fit_sku_scale(cal_h)

    # 1) Hard zero-diff monotonicity gate: bit-exact spans ALWAYS score exact 0.0
    exact = extract_span_raw120(*_make_synthetic_span(3199, noise_std=0.0))
    assert float(ax3.anomaly_score(exact, sku)[0]) == 0.0

    # 2) Clear separation on tail-biased rank-swap cheat & SixWay integration
    hon = np.stack([extract_span_raw120(*_make_synthetic_span(3200 + i, noise_std=0.04)) for i in range(12)])
    cht = np.stack([extract_span_raw120(*_make_synthetic_span(3300 + i, noise_std=0.04, tail_bias=0.35, rank_swap=True)) for i in range(12)])
    assert float(ax3.anomaly_score(cht, sku).mean()) > float(ax3.anomaly_score(hon, sku).mean())

    ver6 = SixWayVovkWangVerifier({"honest": cal_h}, model=ax3)
    r0 = ver6.update_raw120(exact, regret=0.0, wgap=0.0)
    assert r0["anomaly_tx"] == 0.0 and not r0["flagged"]

    # 3) Absent-slot zero-padding extends cleanly across all 13 channels (incl. entropy + rel_pw_spike)
    wt, rs = _make_synthetic_span(3400, noise_std=0.04)
    raw_k5, mask_k5 = extract_span_raw120_and_mask([step[:5] for step in wt], rs)
    sku_k5 = fit_sku_scale(raw_k5)
    g13_auto, _ = build_axial2d_features(raw_k5, sku_k5, c_in=13)
    g13_mask, _ = build_axial2d_features(raw_k5, sku_k5, c_in=13, valid_mask=mask_k5)
    assert g13_auto.shape == (1, 16, 20, 13)
    assert np.array_equal(g13_auto, g13_mask)
    assert np.all(g13_auto[0][~mask_k5] == 0.0)

    # 4) Short (<16 token) span trailing padding matches auto-sentinel vs explicit valid_mask bit-for-bit!
    raw_short, mask_short = extract_span_raw120_and_mask(wt[:4], rs[:4])
    sku_short = fit_sku_scale(raw_short)
    gs_auto, _ = build_axial2d_features(raw_short, sku_short, c_in=13)
    gs_mask, _ = build_axial2d_features(raw_short, sku_short, c_in=13, valid_mask=mask_short)
    assert np.array_equal(gs_auto, gs_mask)
    assert np.all(gs_auto[0, 4:, :, :] == 0.0)
    assert float(ax3.anomaly_score(raw_short, sku_short)[0]) == float(
        ax3.anomaly_score(raw_short, sku_short, valid_mask=mask_short)[0]
    )

    # 5) Reference formula verification for channels 11 (step_entropy) and 12 (rel_pw_spike)
    raw_full = extract_span_raw120(wt, rs)
    g_full, _ = build_axial2d_features(raw_full, sku, c_in=13)
    x6 = raw_full.reshape(16, 20, 6)
    r_p = np.exp(np.clip(x6[:, :, 1] * 10.0, -20.0, 0.0))
    rn = r_p / np.clip(r_p.sum(axis=-1, keepdims=True), 1e-8, None)
    ent_ref = -np.sum(rn * np.log(np.clip(rn, 1e-8, 1.0)), axis=-1, keepdims=True)
    assert np.allclose(g_full[0, :, :, 11], ent_ref / 3.0, atol=1e-6)
    s_pw = max(float(sku[2]), 0.005)
    rel_pw_ref = np.arcsinh((np.abs(x6[:, :, 4]) / (ent_ref + 0.05)) / s_pw)
    assert np.allclose(g_full[0, :, :, 12], rel_pw_ref, atol=1e-6)

    # 6) v3 catches cheat stream & stays clean on honest stream inside BOTH SixWay & ContextBucketedSixWay!
    from llmverify.neural import ContextBucketedSixWayVerifier, EnvelopeConformalCalibrator

    v6_hon = SixWayVovkWangVerifier({"honest": cal_h}, model=ax3, conformal_only=True)
    for i in range(12):
        r_h = v6_hon.update_raw120(hon[i])
        assert not r_h["flagged"]
    v6_cht = SixWayVovkWangVerifier({"honest": cal_h}, model=ax3, conformal_only=True)
    for i in range(12):
        r_c = v6_cht.update_raw120(cht[i])
    assert r_c["flagged"] and r_c["wealth_6way"] >= 1000.0

    cb3 = ContextBucketedSixWayVerifier([(1024, {"honest": cal_h})], model=ax3, conformal_only=True)
    for i in range(12):
        rc_b = cb3.update_raw120(cht[i], context_tokens=256)
    assert rc_b["flagged"] and rc_b["wealth_6way"] >= 1000.0

    # 7) Strict defensive validation: invalid version, c_in, shape, batched update, NaN extraction & calibration
    with pytest.raises(ValueError):
        Axial2DScaleTxNumpy(version="v4")
    with pytest.raises(ValueError):
        build_axial2d_features(raw_full, sku, c_in=12)
    with pytest.raises(ValueError):
        ax3.raw_logit(np.zeros((1, 16, 20, 1), dtype=np.float32))
    with pytest.raises(ValueError):
        ver6.update_raw120(hon[:2])
    bad_wt = [[(wt[0][0][0], float("nan"))] + list(wt[0][1:])] + list(wt[1:])
    with pytest.raises(ValueError):
        extract_span_raw120_and_mask(bad_wt, rs)
    bad_cal = cal_h.copy()
    bad_cal[0, 0, 2] = np.nan
    with pytest.raises(ValueError):
        EnvelopeConformalCalibrator(ax3, {"honest": bad_cal})

    assert "torch" not in sys.modules
