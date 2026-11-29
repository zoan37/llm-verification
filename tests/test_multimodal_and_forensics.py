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
