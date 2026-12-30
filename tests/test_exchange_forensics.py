"""Unit tests for llmverify.exchange_forensics (price-jitter, penny-jumper, clearinghouse cap, KV wipe, residency)."""

from __future__ import annotations

import random

from llmverify.exchange_forensics import (
    audit_clearinghouse_settlement,
    audit_parameter_compliance,
    detect_fake_residency_kv,
    detect_penny_jumper,
    detect_prefix_injection_cliff,
    detect_price_jitter_bot,
)


def test_detect_rerolling_uniform_price_jitter_bot():
    rng = random.Random(20261230)
    ref = {f"model-{i}": {"rate_in": 0.10 * (i + 1), "rate_out": 0.40 * (i + 1)} for i in range(120)}
    t1, t2 = [], []
    for m, r in ref.items():
        s1 = 1.0 + rng.uniform(-0.0025, 0.0025)
        s2 = 1.0 + rng.uniform(-0.0025, 0.0025)
        t1.append({"model": m, "rate_in": round(r["rate_in"] * s1, 9), "rate_out": round(r["rate_out"] * s1, 9)})
        t2.append({"model": m, "rate_in": round(r["rate_in"] * s2, 9), "rate_out": round(r["rate_out"] * s2, 9)})

    rep = detect_price_jitter_bot("mirror-prov", t1, ref, offers_t2=t2, eps=0.0025)
    assert rep.verdict == "confirmed_rerolling_jitter_bot"
    assert rep.within_eps_frac == 1.0
    assert rep.reroll_within_2eps_frac == 1.0
    assert rep.reroll_sigma_match is not None and rep.reroll_sigma_match > 0.90
    assert rep.reroll_median_in_out_diff is not None and rep.reroll_median_in_out_diff < 1e-6
    assert not rep.fx_exonerated


def test_fx_conversion_is_exonerated_not_jitter():
    # Constant EUR/USD FX rate = 1.17282 across 4 models -> must NOT trigger jitter bot!
    fx = 1.17282
    ref = {
        "gpt-oss-120b": {"rate_in": 0.08, "rate_out": 0.40},
        "qwen3.5-397b": {"rate_in": 0.60, "rate_out": 3.60},
        "mistral-small": {"rate_in": 0.09, "rate_out": 0.28},
        "qwen3.6-27b": {"rate_in": 0.40, "rate_out": 2.70},
    }
    offers = [
        {"model": m, "rate_in": round(r["rate_in"] * fx, 6), "rate_out": round(r["rate_out"] * fx, 6)}
        for m, r in ref.items()
    ]
    rep = detect_price_jitter_bot("eu-fx-op", offers, ref)
    assert rep.fx_exonerated is True
    assert rep.verdict == "clean_fx_conversion"
    assert rep.fx_constant_ratio is not None and abs(rep.fx_constant_ratio - fx) < 1e-4


def test_detect_penny_jumper_bot():
    book_t1 = [
        {"provider": "boundless", "model": "kimi-k3.1-pro", "rate_in": 0.79, "rate_out": 2.119388},
        {"provider": "shadowbot", "model": "kimi-k3.1-pro", "rate_in": 0.789921, "rate_out": 2.119176061},
        {"provider": "static_op", "model": "kimi-k3.1-pro", "rate_in": 0.85, "rate_out": 2.50},
    ]
    book_t2 = [
        {"provider": "boundless", "model": "kimi-k3.1-pro", "rate_in": 0.797777, "rate_out": 1.60},
        {"provider": "shadowbot", "model": "kimi-k3.1-pro", "rate_in": 0.797697222, "rate_out": 1.59984},
        {"provider": "static_op", "model": "kimi-k3.1-pro", "rate_in": 0.85, "rate_out": 2.50},
    ]
    hits = detect_penny_jumper(book_t1, book_t2)
    assert len(hits) == 1
    h = hits[0]
    assert h.shadow_provider == "shadowbot"
    assert h.target_provider == "boundless"
    assert abs(h.undercut_bps - 1.0) < 0.01
    assert h.coupled_output_match is True


def test_audit_clearinghouse_settlement_fee_and_bytes4_cap():
    obs = [
        # Unclamped control (reveals exact 1.05x fee)
        {
            "label": "unclamped_control",
            "utf8_bytes": 35,
            "prompt_tokens": 38,
            "completion_tokens": 9,
            "max_tokens": 500,
            "rate_in": 0.35,
            "rate_out": 1.40,
            "delta_spent": 0.000027195,
            "cap_header": 0.000738308,
        },
        # 11B English clipped to 3/71 input tokens (4.23%)
        {
            "label": "tiny_11B",
            "utf8_bytes": 11,
            "prompt_tokens": 71,
            "completion_tokens": 32,
            "max_tokens": 32,
            "rate_in": 0.093254,
            "rate_out": 0.466268,
            "delta_spent": 0.000015960,
            "cap_header": 0.000015960,
        },
        # Dense embedding clipped to exact 573/2292 (25.00%)
        {
            "label": "embed_dense",
            "utf8_bytes": 2291,
            "prompt_tokens": 2292,
            "completion_tokens": 0,
            "max_tokens": 0,
            "rate_in": 0.088,
            "rate_out": 0.0,
            "delta_spent": 0.000052945,
            "cap_header": 0.000052945,
        },
    ]
    res = audit_clearinghouse_settlement(obs)
    assert res.estimated_fee_multiplier == 1.05
    assert res.n_cap_clamped == 2
    assert res.n_bytes4_exact_matches == 2
    assert res.worst_input_paid_pct is not None and abs(res.worst_input_paid_pct - 4.23) < 0.1


def test_detect_prefix_injection_cliff_and_fake_residency_and_params():
    cliffs = detect_prefix_injection_cliff(
        [
            {
                "trigger_type": "byte_threshold",
                "before_label": "4092B",
                "after_label": "4093B",
                "pt_before": 1030,
                "pt_after": 1047,
                "expected_token_delta": 1,
                "cached_before": 980,
                "cached_after": 0,
                "cost_before": 1.2e-6,
                "cost_after": 5.61e-6,
            },
            {
                "trigger_type": "clean_control",
                "before_label": "4091B",
                "after_label": "4092B",
                "pt_before": 1029,
                "pt_after": 1030,
                "expected_token_delta": 1,
                "cached_before": 980,
                "cached_after": 980,
            },
        ]
    )
    assert len(cliffs) == 1
    assert cliffs[0].cache_wiped is True
    assert cliffs[0].extra_prompt_tokens == 16

    res_rows = detect_fake_residency_kv(
        [
            {
                "provider": "fake-eu",
                "deployment_global": "fake-eu/glm",
                "deployment_regional": "fake-eu/glm-eu",
                "claimed_region": "eu",
                "prompt_tokens": 3000,
                "regional_cached_tokens": 2958,
                "global_rate_in": 0.11,
                "regional_rate_in": 1.09,
                "global_rate_cache": 0.025,
                "regional_rate_cache": 0.99,
            },
            {
                "provider": "clean-eu",
                "deployment_global": "us/gpt-oss",
                "deployment_regional": "clean-eu/gpt-oss",
                "claimed_region": "eu",
                "prompt_tokens": 3000,
                "regional_cached_tokens": 0,
                "global_rate_in": 0.09,
                "regional_rate_in": 0.093,
            },
        ]
    )
    assert res_rows[0].fake_residency is True
    assert res_rows[0].input_markup_x == 9.909
    assert res_rows[0].cache_markup_x == 39.6
    assert res_rows[1].fake_residency is False

    comp = audit_parameter_compliance(
        [
            {
                "deployment": "overbill-op/model",
                "max_tokens_requested": 5,
                "max_tokens_actual_ct": 654,
                "declared_logprobs": True,
                "logprobs_http": 200,
                "returned_logprobs": False,
                "t99_http": 200,
            },
            {
                "deployment": "clean-op/model",
                "max_tokens_requested": 5,
                "max_tokens_actual_ct": 5,
                "declared_logprobs": False,
                "logprobs_http": 400,
                "returned_logprobs": False,
                "t99_http": 400,
                "reasoning_tokens_low": 83,
                "reasoning_tokens_high": 297,
            },
        ]
    )
    assert comp[0]["clean"] is False
    assert "max_tokens_overbill_130.8x" in comp[0]["defects"]
    assert "silent_logprobs_drop" in comp[0]["defects"]
    assert "accepts_invalid_temp_99" in comp[0]["defects"]
    assert comp[1]["clean"] is True
    assert comp[1]["reasoning_effort_scale_x"] == 3.58
