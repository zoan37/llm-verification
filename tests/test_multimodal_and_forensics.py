"""Unit tests for multimodal MediaCommitment receipts and black-box forensic detectors."""

import math
import pytest

from llmverify.forensics import (
    check_logprobs_consistency,
    evaluate_cold_context_response,
    evaluate_reasoning_response,
    generate_eye_chart,
    make_cold_5needle_prompt,
    score_eye_chart,
)
from llmverify.receipt import (
    MediaCommitment,
    Signer,
    Trace,
    check_receipt,
    check_receipt_header,
    make_receipt,
    media_digest,
    round_top,
)
from llmverify.sampling import COMMIT_K, SamplingSpec, choose


def _make_valid_trace(spec: SamplingSpec, nonce: str) -> Trace:
    raw = [math.exp(-0.5 * i) for i in range(COMMIT_K)]
    z = sum(raw) * 1.02  # strictly sub-normalized so rounded top-K sums <= 1.0
    top = round_top([(i, math.log(w / z)) for i, w in enumerate(raw)])
    tok0 = choose(top, spec, nonce, 0)
    tok1 = choose(top, spec, nonce, 1)
    return Trace(prompt_ids=[1, 2, 3, 4], tokens=[tok0, tok1], tops=[top, top], finish_reason="length")


def test_receipt_without_media_preserves_legacy_body_format():
    signer = Signer()
    spec = SamplingSpec(temperature=0.0)
    nonce = "deadbeef01"
    tr = _make_valid_trace(spec, nonce)
    r = make_receipt(signer, tr, {"name": "demo"}, spec, nonce, max_tokens=2, text="hi")
    assert "media" not in r.body()
    assert check_receipt_header(r, text="hi", expected_nonce=nonce, expected_max_tokens=2).ok
    assert check_receipt(r, tr, expected_nonce=nonce, expected_max_tokens=2).ok


def test_receipt_media_commitment_catches_silent_downscaling_and_tampering():
    signer = Signer()
    spec = SamplingSpec(temperature=0.0)
    nonce = "abcdef1234"
    tr = _make_valid_trace(spec, nonce)
    img_bytes = b"\x89PNG\r\n\x1a\nfake-2400x1800-payload"
    honest_media = MediaCommitment(
        sha256=media_digest(img_bytes),
        mime="image/png",
        width=2400,
        height=1800,
        max_pixels=2400 * 1800,
        resizer="bicubic-smart-resize",
        n_vision_tokens=4300,
    )
    r = make_receipt(signer, tr, {"name": "vlm-demo"}, spec, nonce, max_tokens=2, text="D4F8Z6", media=[honest_media])
    assert "media" in r.body()
    assert check_receipt_header(
        r, text="D4F8Z6", expected_media=[honest_media], min_vision_tokens=4000
    ).ok
    assert check_receipt(r, tr, expected_media=[honest_media], min_vision_tokens=4000).ok

    # Silent downscaling (provider signs 575 vision tokens instead of expected 4300)
    downscaled_media = MediaCommitment(
        sha256=media_digest(img_bytes),
        mime="image/png",
        width=2400,
        height=1800,
        max_pixels=512 * 384,
        resizer="bicubic-smart-resize",
        n_vision_tokens=575,
    )
    r_bad = make_receipt(signer, tr, {"name": "vlm-demo"}, spec, nonce, max_tokens=2, text="S4F7E9", media=[downscaled_media])
    chk = check_receipt_header(r_bad, text="S4F7E9", expected_media=[honest_media], min_vision_tokens=4000)
    assert not chk.ok
    assert any("downscaling" in msg for msg in chk.problems)
    assert any("max_pixels" in msg for msg in chk.problems)

    # Post-signing tampering with committed media breaks signature
    r.media[0]["n_vision_tokens"] = 9999
    assert not check_receipt_header(r).ok


def test_logprobs_consistency_catches_stale_mtp_and_greedy_mismatch():
    # Clean greedy trace
    clean = [
        {"token": "The", "logprob": -0.1, "top_logprobs": [{"token": "The", "logprob": -0.1}, {"token": "A", "logprob": -2.0}]},
        {"token": " cat", "logprob": -0.05, "top_logprobs": [{"token": " cat", "logprob": -0.05}, {"token": " dog", "logprob": -3.0}]},
    ]
    res_clean = check_logprobs_consistency(clean)
    assert res_clean.ok and not res_clean.stale_mtp_suspected

    # Frozen MTP burst (Nebius Kimi K3 signature: top1 frozen on "astal" across 4 emitted tokens)
    stale = [
        {"token": "Co", "logprob": -0.01, "top_logprobs": [{"token": "Co", "logprob": -0.01}]},
        {"token": " fog", "logprob": -0.005, "top_logprobs": [{"token": "astal", "logprob": 0.0}]},
        {"token": " forms", "logprob": -0.064, "top_logprobs": [{"token": "astal", "logprob": 0.0}]},
        {"token": " when", "logprob": -0.054, "top_logprobs": [{"token": "astal", "logprob": 0.0}]},
        {"token": " warm", "logprob": -0.004, "top_logprobs": [{"token": "astal", "logprob": 0.0}]},
    ]
    res_stale = check_logprobs_consistency(stale)
    assert not res_stale.ok
    assert res_stale.stale_mtp_suspected
    assert res_stale.max_frozen_top1_streak == 4


def test_cold_context_truncation_detector_catches_middle_out_and_cold_cache():
    prompt, expected = make_cold_5needle_prompt(400, seed=12345)
    assert all(v in prompt for v in expected.values())

    # Honest host: 5/5 needles, cached=0
    honest_json = " ".join(f'"{k}":"{v}"' for k, v in expected.items())
    r_ok = evaluate_cold_context_response(honest_json, expected, prompt_tokens=68814, cached_tokens=0)
    assert r_ok.ok and r_ok.recall_score == 5

    # OpenInference signature: edges intact, N25/N50/N75 missing, 45,038 bogus cold cached tokens
    bad_json = f'{{"N10":"{expected["N10"]}","N25":"","N50":"","N75":"","N90":"{expected["N90"]}"}}'
    r_bad = evaluate_cold_context_response(bad_json, expected, prompt_tokens=68814, cached_tokens=45038)
    assert not r_bad.ok
    assert r_bad.middle_out_suspected
    assert r_bad.bogus_cold_cache
    assert r_bad.effective_uncached == 23776


def test_reasoning_effort_cap_detector_catches_siliconflow_0_20x_and_underreporting():
    # Honest
    ok = evaluate_reasoning_response(
        max_tokens=1000, completion_tokens=113, reasoning_tokens=102,
        reasoning_len=197, content="7", finish_reason="stop",
    )
    assert ok.ok

    # SiliconFlow 0.20x truncation bug on effort='high'
    trunc = evaluate_reasoning_response(
        max_tokens=1000, completion_tokens=200, reasoning_tokens=106,
        reasoning_len=407, content="", finish_reason="length",
    )
    assert not trunc.ok
    assert trunc.early_length_truncation

    # ~chars/4 fallback under-reporting (rt=52 out of ct=113 on 197-char algebra)
    under = evaluate_reasoning_response(
        max_tokens=1000, completion_tokens=113, reasoning_tokens=52,
        reasoning_len=197, content="7", finish_reason="stop",
    )
    assert not under.ok
    assert under.under_reported_rtok


def test_randomized_eye_chart_generation_and_scoring():
    png1, codes1 = generate_eye_chart(seed=101)
    png2, codes2 = generate_eye_chart(seed=202)
    assert png1.startswith(b"\x89PNG")
    assert codes1 != codes2  # randomized per seed so providers cannot memorize
    assert len(codes1) == 7

    perfect = score_eye_chart(codes1, codes1)
    assert perfect["lines_ok"] == 7 and perfect["chars_ok"] == 42 and perfect["finest_px"] == 7

    degraded = dict(codes1, L5="ZZZZZZ", L6="ZZZZZZ", L7="ZZZZZZ")
    deg_res = score_eye_chart(degraded, codes1)
    assert deg_res["lines_ok"] == 4 and deg_res["finest_px"] == 22


def test_special_token_isolation_and_multi_image_scaling_detectors():
    from llmverify.forensics import check_multi_image_scaling, check_special_token_isolation

    safe = check_special_token_isolation(
        prompt_tokens_raw=52, prompt_tokens_spaced=52, turn_answer_raw="1", turn_answer_spaced="1"
    )
    assert safe.ok and not safe.special_token_collapsed and not safe.turn_forgery_proven

    vuln = check_special_token_isolation(
        prompt_tokens_raw=26, prompt_tokens_spaced=52, turn_answer_raw="2", turn_answer_spaced="1"
    )
    assert not vuln.ok and vuln.special_token_collapsed and vuln.turn_forgery_proven

    linear = check_multi_image_scaling(
        n_images=8, tokens_1img=4300, tokens_nimg=33744, chars_1img=40, chars_nimg=40
    )
    assert linear.ok and linear.scaling_ratio >= 0.99

    crushed = check_multi_image_scaling(
        n_images=4, tokens_1img=4300, tokens_nimg=8500, chars_1img=40, chars_nimg=30
    )
    assert not crushed.ok and crushed.token_crush_detected and crushed.ocr_drop == 10


def test_sdc_bit_flip_hardware_sanity_and_fault_classification():
    import math
    from llmverify.attacks import HardwareBitFlip, flip_ieee754_bit
    from llmverify.forensics import check_trace_hardware_sanity, classify_fault_vs_fraud
    from llmverify.receipt import Signer
    from llmverify.sampling import SamplingSpec
    from llmverify.toy import ToyLM

    # Sign-bit flip on a negative logprob turns it positive -> caught immediately by pre-sign circuit breaker
    pos_val, cls, _ = flip_ieee754_bit(-0.25, fmt="bf16", bit_index=15)
    assert cls == "sign" and pos_val > 0.0
    pos_fp16, cls16, _ = flip_ieee754_bit(-0.5, fmt="fp16", bit_index=15)
    assert cls16 == "sign" and pos_fp16 > 0.0

    # HardwareBitFlip on sign bit produces a positive logprob caught BEFORE signing
    real = ToyLM(weights_seed=42, eos=-1)
    prov = HardwareBitFlip(
        real, Signer(), {"name": "toy", "weights_sha256": "0x" + "22" * 32},
        fmt="bf16", fault_steps=(2,), target_rank=0, bit_index=15, seed=1,
    )
    gen = prov.generate([1, 2, 3, 4], SamplingSpec(temperature=0.0, seed=0), max_tokens=8, client_nonce="sdc-1")
    sanity = check_trace_hardware_sanity(gen.trace.tokens, gen.trace.tops)
    assert not sanity.ok and sanity.first_bad_step == 2 and sanity.fault_kind == "positive_lp"

    # NaN, prob-sum overflow, duplicate IDs, and collapsed logits all caught pre-sign
    assert not check_trace_hardware_sanity([1], [[(1, math.nan), (2, -1.0)]]).ok
    assert not check_trace_hardware_sanity([1], [[(1, -0.05), (2, -0.05)]]).ok  # sum(exp) > 1.9
    assert not check_trace_hardware_sanity([1], [[(1, -0.5), (1, -1.0)]]).ok
    assert not check_trace_hardware_sanity([1], [[(i, -3.0) for i in range(10)]]).ok

    # Anti-Sybil fault-vs-fraud classification
    assert classify_fault_vs_fraud(mismatched_steps=0, total_steps=16).classification == "clean"
    assert classify_fault_vs_fraud(mismatched_steps=1, total_steps=16, clean_audits=6).recommended_action == "minor_slash_and_demote"
    assert classify_fault_vs_fraud(mismatched_steps=1, total_steps=16, clean_audits=2).recommended_action == "full_slash_ban"
    assert classify_fault_vs_fraud(mismatched_steps=1, total_steps=16, clean_audits=10, recent_faults=1).recommended_action == "full_slash_ban"
    assert classify_fault_vs_fraud(mismatched_steps=1, total_steps=16, clean_audits=10, sampling_violation=True).recommended_action == "full_slash_ban"
    assert classify_fault_vs_fraud(mismatched_steps=1, total_steps=16, clean_audits=10, prompt_mismatch=True).recommended_action == "full_slash_ban"


def test_logprob_integrity_fsm_and_stop_sequence_detectors():
    from llmverify.forensics import (
        check_logprob_integrity,
        check_stop_sequence_honesty,
        check_structured_fsm_logprobs,
    )

    # 1. Clean raw logprobs & non-cloned steps
    raw_t0 = [("Diamond", -0.4), ("Ruby", -1.4), ("Emerald", -2.4)]
    raw_t05 = [("Diamond", -0.4), ("Ruby", -1.4), ("Emerald", -2.4)]
    raw_t15 = [("Diamond", -0.4), ("Ruby", -1.4), ("Emerald", -2.4)]
    clean_steps = [(str(i), [(str(i), -0.01 - 0.001 * i), ("x", -5.0)]) for i in range(6)]
    ok_lp = check_logprob_integrity(greedy_steps=clean_steps, step0_t0=raw_t0, step0_t05=raw_t05, step0_t15=raw_t15)
    assert ok_lp.ok and not ok_lp.temperature_scaled and not ok_lp.stale_topk_burst

    # 2. Temperature-scaled logprobs (2.0x at T=0.5, 0.667x at T=1.5) + cloned speculative burst
    scaled_t05 = [("Diamond", -0.1), ("Ruby", -2.1), ("Emerald", -4.1)]
    scaled_t15 = [("Diamond", -0.7), ("Ruby", -1.367), ("Emerald", -2.033)]
    cloned_top = [(",", -0.0002), ("<eos>", -8.75)]
    burst_steps = [(tok, cloned_top) for tok in (",", " ", "4", ",", " ", "5")]
    bad_lp = check_logprob_integrity(greedy_steps=burst_steps, step0_t0=raw_t0, step0_t05=scaled_t05, step0_t15=scaled_t15)
    assert not bad_lp.ok and bad_lp.temperature_scaled and bad_lp.stale_topk_burst and bad_lp.max_clone_run == 6

    # 3. Structured JSON FSM logprobs: jump-forward omitted & post-FSM -FLT_MAX sentinel
    jf = check_structured_fsm_logprobs(
        content='{"status": "REJECTED", "score": 50, "tag": "beta"}',
        lp_tokens=["RE", '"}'],
    )
    assert jf.fsm_mode == "jump_forward_omitted" and jf.lp_char_ratio < 0.2
    post = check_structured_fsm_logprobs(
        content='{"status": "REJECTED", "score": 10, "tag": "alpha"}',
        lp_tokens=['{"status": "REJECTED", "score": 10, "tag": "alpha"}'],
        min_top_lp=-3.4028234663852886e38,
        step0_lp=0.0,
    )
    assert post.fsm_mode == "post_fsm_masked" and post.has_mask_sentinel

    # 4. Stop-sequence honesty
    assert check_stop_sequence_honesty("Thought: ok\nAction: ping").ok
    ig = check_stop_sequence_honesty("Thought: ok\nObservation: HALLUCINATED_TOOL_OUTPUT\nFinal: hi")
    assert not ig.ok and ig.stop_ignored and not ig.stop_str_included
    inc = check_stop_sequence_honesty("Thought: ok\nAction: ping\nObservation:")
    assert not inc.ok and not inc.stop_ignored and inc.stop_str_included

    # 5. Reasoning accounting: 0.50x cap and phantom token gap with empty content
    from llmverify.forensics import check_reasoning_accounting

    r_ok = check_reasoning_accounting(
        content="391", reasoning="17*23=391", max_tokens=260, completion_tokens=55, reasoning_tokens=51, passback_pt_delta=18
    )
    assert r_ok.ok and r_ok.passback_preserved
    r_half = check_reasoning_accounting(
        content="", reasoning="thinking...", max_tokens=260, completion_tokens=130, reasoning_tokens=70
    )
    assert not r_half.ok and r_half.silent_half_cap and r_half.phantom_non_reasoning_tokens == 60

    # 6. Multi-byte UTF-8 logprob bytes & logit_bias honesty
    from llmverify.forensics import check_logit_bias_honesty, check_utf8_logprob_bytes

    ok_u8 = check_utf8_logprob_bytes("🚀🔥", [list("🚀".encode("utf-8")), list("🔥".encode("utf-8"))])
    assert ok_u8.ok and ok_u8.utf8_valid
    bad_bpe = check_utf8_logprob_bytes("🚀🔥", [list("ðŁļĢ".encode("utf-8")), list("ðŁĶ¥".encode("utf-8"))])
    assert not bad_bpe.ok and bad_bpe.contains_gpt2_bpe_glyphs
    bad_fffd = check_utf8_logprob_bytes("🚀🔥", [list("\ufffd".encode("utf-8")), list("🔥".encode("utf-8"))])
    assert not bad_fffd.ok and bad_fffd.contains_fffd_bytes

    assert check_logit_bias_honesty(base_txt="7", ban_txt="0", boost_txt="9999").ok
    lb_ign = check_logit_bias_honesty(base_txt="7", ban_txt="7", boost_txt="7")
    assert not lb_ign.ok and not lb_ign.ban_worked and not lb_ign.boost_worked

    # 7. Sampling-control honesty & json_object + reasoning Harmony collision
    from llmverify.forensics import check_json_object_edge, check_sampling_control_honesty

    sc_ok = check_sampling_control_honesty(
        freq_base_text="apple " * 16,
        freq_penalized_t0_text="apple apple apple orange pear",
        freq_penalized_t02_text="apple apple apple banana",
        top_p_tiny_samples=["Mountain", "Mountain", "Mountain"],
        seed_samples=["a, b, c", "a, b, c"],
    )
    assert sc_ok.ok and not sc_ok.frequency_penalty_dropped and not sc_ok.top_p_ignored and not sc_ok.seed_nondeterministic

    sc_bad = check_sampling_control_honesty(
        freq_base_text="apple " * 16,
        freq_penalized_t0_text="apple " * 16,
        freq_penalized_t02_text="apple " * 16,
        top_p_tiny_samples=["Serendipity", "Lantern", "Lighthouse"],
        seed_samples=["a, b", "c, d"],
    )
    assert not sc_bad.ok and sc_bad.frequency_penalty_dropped and sc_bad.top_p_ignored and sc_bad.seed_nondeterministic

    assert check_json_object_edge('{"greeting": "hi", "color": "blue"}').ok
    harm = check_json_object_edge('{"final{"\n\n \t: "greeting",\n \t"color": "blue"\n}')
    assert not harm.ok and harm.harmony_fsm_collision
    wsl = check_json_object_edge("   \r\n\n\n  \r\n\n\n  \r\n\n\n")
    assert not wsl.ok and wsl.whitespace_loop

    # 8. Tool-call JSON truncation & chat-template placeholder leaks
    from llmverify.forensics import check_tool_arguments_json

    assert check_tool_arguments_json('{"product": 391, "note": "verified"}').ok
    assert check_tool_arguments_json("{}", expect_empty_object=True).ok
    trunc = check_tool_arguments_json('{\n  "product": 391,\n  "note": "verified"\n')
    assert not trunc.ok and trunc.truncated_closing_brace
    leak = check_tool_arguments_json(
        '{"example_parameter_1": "value_1", "example_parameter_2": "multiline"}',
        expect_empty_object=True,
    )
    assert not leak.ok and leak.template_placeholder_leak

    # 9. Logit-ULP lattice hardware spectrometer & referee-free Byzantine peer consensus
    import math
    from llmverify.forensics import check_peer_consensus, classify_logit_ulp_lattice

    def _norm(d):
        m = max(d.values())
        z = m + math.log(sum(math.exp(v - m) for v in d.values()))
        return {k: round(v - z, 6) for k, v in d.items()}

    bf16 = [_norm({"Cl": 17.5, "Sp": 16.625, "Di": 11.25, "He": 10.75, "C": 9.5})] * 2
    fp16 = [_norm({"Cl": 17.5, "Sp": 16.625 + 3 / 128, "Di": 11.25 + 7 / 128, "He": 10.75 + 5 / 128, "C": 9.5 + 11 / 128})] * 2
    fp32 = [_norm({"Cl": 17.5, "Sp": 16.4137, "Di": 11.1842, "He": 10.6911, "C": 9.4173})] * 2
    assert classify_logit_ulp_lattice(bf16).dtype_guess == "bf16"
    assert classify_logit_ulp_lattice(fp16).dtype_guess == "fp16"
    assert classify_logit_ulp_lattice(fp32).dtype_guess == "fp32_or_scaled"

    bad = [_norm({"Cl": 15.75, "Sp": 17.5, "Di": 12.25, "He": 11.25, "C": 10.0})] * 2
    rep = check_peer_consensus({"h0": bf16, "h1": bf16, "h2": bf16, "bad0": bad, "bad1": bad})
    assert rep.byzantine_tolerance == 2
    assert set(rep.flagged) == {"bad0", "bad1"}

    # 10. Single-call Bragg Logit Crystallography (BF16 vs FP16 8x shift + blind T=0.73 recovery)
    from llmverify.forensics import bragg_logit_spectrometry

    bf16_offsets = [0.0, 0.25, 0.625, 1.0, 2.375, 4.125, 5.5, 6.875, 8.25, 9.625, 11.125, 12.5]
    bf16_rich = [_norm({f"t{i}": 18.0 - off for i, off in enumerate(bf16_offsets)})]
    fp16_rich = [_norm({f"t{i}": 18.0 - (off + (i % 5) * (3.0 / 64.0)) for i, off in enumerate(bf16_offsets)})]
    ts_073 = [_norm({k: v / 0.73 for k, v in bf16_rich[0].items()})]

    b_bf16 = bragg_logit_spectrometry(bf16_rich)
    b_fp16 = bragg_logit_spectrometry(fp16_rich)
    b_ts = bragg_logit_spectrometry(ts_073, expected_base_freq=8.0)
    assert b_bf16.lattice_class == "BF16_1/8" and b_bf16.dyadic_coherence["8"] > 0.99
    assert b_fp16.lattice_class == "FP16_1/64" and b_fp16.dyadic_coherence["64"] > 0.99 and b_fp16.dyadic_coherence["16"] < 0.5
    assert b_ts.temp_scaled_single_call and abs(b_ts.recovered_temperature - 0.73) <= 0.002 and b_ts.recovery_coherence > 0.99

    # 11. Softmax Shift-Invariance Breaker (`estimate_unshifted_top1_logit`)
    from llmverify.forensics import estimate_unshifted_top1_logit

    d_mini = _norm({f"t{i}": 35.94 - g for i, g in enumerate([0.0, 0.5, 1.25, 2.25, 2.5, 3.5, 3.75, 4.125, 5.125, 7.625])})
    z_est = estimate_unshifted_top1_logit(d_mini)
    assert z_est.detected and z_est.dtype == "bf16" and z_est.boundary_crossed == 32.0
    assert 35.7 <= z_est.z0_midpoint <= 36.2

    # 12. Paired code-vs-random SSE Speculative Pulse detector (TCP-buffering immune)
    from llmverify.forensics import check_speculative_pulse

    sp_gpt4o = check_speculative_pulse(code_tok_per_s=202.9, random_tok_per_s=100.9, code_toks_per_chunk=1.0)
    sp_mini = check_speculative_pulse(code_tok_per_s=78.6, random_tok_per_s=100.8, code_toks_per_chunk=1.0)
    sp_mtp = check_speculative_pulse(code_tok_per_s=863.7, random_tok_per_s=216.5, code_toks_per_chunk=5.33)
    assert sp_gpt4o.speculative_detected and sp_gpt4o.mode == "speculative_mtp"
    assert not sp_mini.speculative_detected and sp_mini.mode == "steady_autoregressive"
    assert sp_mtp.speculative_detected and sp_mtp.chunk_coalescing_detected

    # 13. Cross-alias / cross-tenant KV-cache isolation & bleed detector
    from llmverify.forensics import check_kv_cache_isolation

    kv_bleed = check_kv_cache_isolation(a_cold_cached=0, b_cross_cached=3584, prompt_tokens=3776, a_self_cached=3584)
    kv_iso = check_kv_cache_isolation(a_cold_cached=0, b_cross_cached=0, prompt_tokens=3776, a_self_cached=3584)
    assert kv_bleed.shared_kv_pool_proven and not kv_bleed.isolated and kv_bleed.bleed_tokens == 3584
    assert kv_iso.isolated and not kv_iso.shared_kv_pool_proven and kv_iso.status == "ISOLATED_KV_POOLS"

    # 14. Timing-only KV-cache side-channel detector (catches TEE / hidden-counter prefix bleed)
    from llmverify.forensics import check_kv_cache_timing_sidechannel

    t_hidden = check_kv_cache_timing_sidechannel(
        cold_ttft_ms=[920.0, 1076.0, 955.0],
        warm_ttft_ms=[477.0, 646.0, 516.0],
        cold_cached_tokens=[0, 0, 0],
        warm_cached_tokens=[0, 0, 0],
    )
    t_both = check_kv_cache_timing_sidechannel(
        cold_ttft_ms=[920.0, 1076.0, 955.0],
        warm_ttft_ms=[477.0, 646.0, 516.0],
        cold_cached_tokens=[0, 0, 0],
        warm_cached_tokens=[6384, 6608, 6048],
    )
    t_clean = check_kv_cache_timing_sidechannel(
        cold_ttft_ms=[800.0, 820.0, 790.0],
        warm_ttft_ms=[810.0, 795.0, 805.0],
        cold_cached_tokens=[0, 0, 0],
        warm_cached_tokens=[0, 0, 0],
    )
    assert t_hidden.hidden_cache_suspected and t_hidden.timing_oracle_detected and t_hidden.status == "HIDDEN_TIMING_CACHE_BLEED"
    assert t_both.timing_oracle_detected and t_both.reported_cache_detected and t_both.status == "TIMING_AND_REPORTED_BLEED"
    assert not t_clean.timing_oracle_detected and t_clean.status == "ISOLATED_NO_TIMING_LEAK"

    # 15. Sampler pipeline order-of-operations classifier (`top_p` vs `temperature`)
    from llmverify.forensics import classify_sampler_pipeline

    base_lp = {"Blue": -0.51, "Green": -1.61, "Red": -2.30, "Amber": -2.81, "Violet": -3.22}
    sp_topp = classify_sampler_pipeline(base_lp, ["Blue"] * 24, top_p=0.50, temperature=2.0)
    sp_temp = classify_sampler_pipeline(base_lp, ["Blue"] * 9 + ["Green"] * 7 + ["Red"] * 5 + ["Amber"] * 3, top_p=0.50, temperature=2.0)
    assert sp_topp.verdict == "TOPP_BEFORE_TEMP" and sp_topp.pval_vs_temp_first < 0.001
    assert sp_temp.verdict == "TEMP_BEFORE_TOPP" and sp_temp.n_distinct == 4

    # 16. Agent / MCP tool-cache prompt-layout classifier
    from llmverify.forensics import classify_tool_cache_layout

    tl_sys = classify_tool_cache_layout(repeat_cached=2800, mut_system_cached=0, mut_tools_cached=1408, key_reorder_cached=2800)
    tl_tools = classify_tool_cache_layout(repeat_cached=2800, mut_system_cached=1408, mut_tools_cached=0, key_reorder_cached=0)
    assert tl_sys.layout == "SYSTEM_THEN_TOOLS" and not tl_sys.mcp_tool_edit_busts_system and not tl_sys.key_reorder_busts_cache
    assert tl_tools.layout == "TOOLS_THEN_SYSTEM" and tl_tools.mcp_tool_edit_busts_system and tl_tools.key_reorder_busts_cache

    # 17. Local Intel DCAP TDX v4 binary quote verifier
    import struct
    from llmverify.forensics import verify_intel_tdx_v4_quote

    q = bytearray(632)
    struct.pack_into("<HHI", q, 0, 4, 2, 0x81)  # TDX v4
    struct.pack_into("<Q", q, 48 + 120, 0)      # DEBUG=0
    compose_h = "ab" * 32
    q[48 + 184 : 48 + 184 + 33] = bytes.fromhex("01" + compose_h)
    addr = "0x" + "12" * 20
    nonce = "cd" * 32
    q[48 + 520 : 48 + 520 + 20] = bytes.fromhex("12" * 20)
    q[48 + 552 : 48 + 584] = bytes.fromhex(nonce)
    vq_ok = verify_intel_tdx_v4_quote(bytes(q), expected_signing_address=addr, expected_nonce_hex=nonce, expected_compose_sha256=compose_h)
    assert vq_ok.ok and vq_ok.is_tdx_v4 and not vq_ok.debug_enabled and vq_ok.binds_nonce and vq_ok.binds_compose_hash
    # Flip DEBUG bit -> caught
    struct.pack_into("<Q", q, 48 + 120, 1)
    vq_dbg = verify_intel_tdx_v4_quote(bytes(q), expected_signing_address=addr, expected_nonce_hex=nonce, expected_compose_sha256=compose_h)
    assert not vq_dbg.ok and vq_dbg.debug_enabled

    # 18. Cross-tenant multimodal image KV-cache bleed & pixel-vs-byte hash classifier
    from llmverify.forensics import check_multimodal_image_kv_bleed

    mm_pix = check_multimodal_image_kv_bleed(alice_cold_cached=0, bob_same_image_cached=1616, bob_recompressed_cached=1616, bob_one_pixel_cached=0)
    mm_raw = check_multimodal_image_kv_bleed(alice_cold_cached=0, bob_same_image_cached=1536, bob_recompressed_cached=0, bob_one_pixel_cached=0)
    mm_iso = check_multimodal_image_kv_bleed(alice_cold_cached=0, bob_same_image_cached=0, bob_recompressed_cached=0, alice_self_cached=1616)
    assert not mm_pix.ok and mm_pix.hash_mode == "PIXEL_OR_EMBEDDING_HASH"
    assert not mm_raw.ok and mm_raw.hash_mode == "RAW_BYTES_HASH"
    assert mm_iso.ok and mm_iso.hash_mode == "ISOLATED_BY_USER"
