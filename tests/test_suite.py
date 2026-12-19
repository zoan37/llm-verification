"""Tests for the unified Probe Catalog, Live Audit Suite, HTML Hub, and relative OpenRouter budget cap."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

from llmverify import openrouter
from llmverify.live_html import render_live_hub_html, render_suite_html
from llmverify.suite import (
    HUB_INDEX_SCHEMA,
    PROBE_CATALOG,
    SUITE_SCHEMA,
    ProbeOutcome,
    analyze_saved_suite,
    build_hub_index,
    build_suite_report,
    list_catalog,
    probe_latency_reliability,
    probe_logprob_integrity,
)


def _make_fake_records(text_prefix: str = "The quick brown fox jumps over the lazy dog.", *, mismatch: bool = False):
    lp = []
    for i, tok in enumerate(["The", " quick", " brown", " fox", " jumps", " over", " the", " lazy"]):
        if mismatch and i % 2 == 0:
            top = [{"token": " WRONG", "logprob": -0.05}, {"token": tok, "logprob": -1.5}]
            em_lp = -1.5
        else:
            top = [{"token": tok, "logprob": -0.05}, {"token": " alt", "logprob": -2.5}]
            em_lp = -0.05
        lp.append({"token": tok, "logprob": em_lp, "bytes": list(tok.encode("utf-8")), "top_logprobs": top})

    recs = []
    for pidx in range(4):
        txt = f"{text_prefix} Item {pidx} with enough length to exceed eighty characters for cache checks easily."
        recs.append({
            "mode": "greedy",
            "prompt_idx": pidx,
            "content": txt,
            "logprobs": lp,
            "latency_s": 0.8 + pidx * 0.1,
            "usage": {"prompt_tokens": 20, "completion_tokens": 30, "cost": 0.0001},
            "quantization": "fp8",
        })
        recs.append({
            "mode": "sample",
            "prompt_idx": pidx,
            "content": f"Sampled distinct variation {pidx} for {text_prefix} — different every time to prove no cache.",
            "latency_s": 0.9,
            "usage": {"prompt_tokens": 20, "completion_tokens": 30, "cost": 0.0001},
            "quantization": "fp8",
        })
    for rep in range(2):
        recs.append({
            "mode": "repeat",
            "prompt_idx": 0,
            "content": f"{text_prefix} Item 0 with enough length to exceed eighty characters for cache checks easily.",
            "latency_s": 0.7,
            "usage": {"prompt_tokens": 20, "completion_tokens": 30, "cost": 0.0001},
            "quantization": "fp8",
        })
    return recs


def test_openrouter_budget_is_relative_to_start(tmp_path: Path, monkeypatch):
    """Regression test: lifetime usage ($62.88) must NOT block a $2.00 per-run budget."""
    usage_val = {"v": 62.88}

    def fake_usage():
        return usage_val["v"]

    def fake_request(model, tag, prompt, mode, max_tokens, reasoning, top_n, extra=None):
        usage_val["v"] += 0.05
        return {
            "provider": tag,
            "model": model,
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.05},
        }, 0.2

    monkeypatch.setattr(openrouter, "usage_usd", fake_usage)
    monkeypatch.setattr(openrouter, "_request", fake_request)

    ep = {"tag": "acme/fp8", "quantization": "fp8", "supported_parameters": []}
    out = openrouter.collect_endpoint(
        "test/model", ep, ["p1", "p2", "p3"], tmp_path,
        modes=("greedy",), max_tokens=16, budget_usd=2.0, start_usage_usd=62.88, log=lambda *_: None,
    )
    assert out is not None and out.exists()
    assert len(openrouter.load(out)) == 3

    # Now verify it DOES stop when delta >= budget_usd
    usage_val["v"] = 65.00
    out2 = openrouter.collect_endpoint(
        "test/model", {"tag": "acme/fp4", "quantization": "fp4", "supported_parameters": []},
        ["p1", "p2"], tmp_path,
        modes=("greedy",), max_tokens=16, budget_usd=2.0, start_usage_usd=62.88, log=lambda *_: None,
    )
    assert out2 is None


def test_probe_catalog_completeness():
    cat = list_catalog()
    assert len(cat) == len(PROBE_CATALOG) >= 12
    ids = [p["id"] for p in cat]
    assert len(ids) == len(set(ids))
    tiers = {p["tier"] for p in cat}
    assert tiers == {"A", "B", "C"}
    for p in cat:
        assert p["proves"] and p["does_not_prove"]


def test_posthoc_probes_and_suite_report_and_html():
    good_a = _make_fake_records("The quick brown fox jumps over the lazy dog.")
    good_b = _make_fake_records("The quick brown fox jumps over the lazy dog.")
    bad_c = _make_fake_records("Completely unrelated divergent model output talking about submarines.", mismatch=True)

    assert probe_logprob_integrity(good_a).status == "PASS"
    assert probe_logprob_integrity(bad_c).status == "FAIL"
    assert probe_latency_reliability(good_a).status == "PASS"

    rep = build_suite_report(
        model="test/new-model",
        raw_by_endpoint={"prov_a__fp8": good_a, "prov_b__fp8": good_b, "prov_bad__fp4": bad_c},
        endpoints_meta={
            "prov_a__fp8": {"quantization": "fp8", "context_length": 131072},
            "prov_b__fp8": {"quantization": "fp8", "context_length": 131072},
            "prov_bad__fp4": {"quantization": "fp4", "context_length": 65536},
        },
        active_outcomes_by_ep={
            "prov_a__fp8": {"tool_calling": ProbeOutcome("tool_calling", "A", "PASS", "3/3 tool cases passed")},
            "prov_bad__fp4": {"tool_calling": ProbeOutcome("tool_calling", "A", "FAIL", "0/3 tool cases passed", flags=["malformed_tool_args_json"])},
        },
        cost_usd=0.1234,
    )
    assert rep["schema"] == SUITE_SCHEMA
    assert rep["summary"]["total_endpoints"] == 3
    assert rep["summary"]["fail"] >= 1
    assert any(i["endpoint"] == "prov_bad__fp4" for i in rep["incidents"])

    idx = build_hub_index([rep])
    assert idx["schema"] == HUB_INDEX_SCHEMA
    assert idx["models_count"] == 1
    assert idx["incidents_high"] >= 1

    single_html = render_suite_html(rep)
    hub_html = render_live_hub_html([rep])
    assert "test/new-model" in single_html
    assert "prov_bad/fp4" not in single_html or "prov_bad__fp4" in single_html
    assert "window.__LLMVERIFY_REPORTS__" in hub_html
    assert "Probe Catalog Reference" in hub_html


def test_offline_analyze_saved_suite_and_cli_catalog(tmp_path: Path):
    raw_dir = tmp_path / "demo__model"
    raw_dir.mkdir()
    for tag, recs in [("alpha__fp8", _make_fake_records("Consistent output text.")), ("beta__fp8", _make_fake_records("Consistent output text."))]:
        with gzip.open(raw_dir / f"{tag}.jsonl.gz", "wt") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    rep = analyze_saved_suite(raw_dir, model="demo/model")
    assert rep["model"] == "demo/model"
    assert rep["summary"]["total_endpoints"] == 2

    proc = subprocess.run([sys.executable, "-m", "llmverify", "catalog", "--json"], capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "llmverify-probe-catalog-v1"
    assert payload["count"] >= 12


def test_templates_strips_hf_generation_tags_and_supports_tojson_kwargs():
    from llmverify.templates import render_chat

    tmpl = (
        "{%- for m in messages -%}"
        "{%- if m.role == 'assistant' -%}{%- generation -%}{{ m.content }}{%- endgeneration -%}"
        "{%- else -%}{{ m.role }}:{{ m.content }}|{{ {'b': 1, 'a': 2} | tojson(sort_keys=true, separators=(',', ':')) }}{%- endif -%}"
        "{%- endfor -%}"
    )
    rendered = render_chat(tmpl, [{"role": "user", "content": "hi"}], True)
    assert rendered == 'user:hi|{"a":2,"b":1}'


def test_http_llama_referee_modern_props_and_parse_special(monkeypatch):
    from llmverify.engine import HttpLlamaReferee

    calls = []
    ref = HttpLlamaReferee("http://127.0.0.1:18089")
    monkeypatch.setattr(ref, "_get", lambda path: {
        "chat_template": "TMPL",
        "bos_token": "",
        "eos_token": "<|content_model_end_sampling|>",
        "model_alias": "Inkling-2-Mini",
    })

    def fake_post(path, payload):
        calls.append((path, payload))
        if path == "/tokenize":
            assert payload["parse_special"] is True
            assert payload["add_special"] is False
            return {"tokens": [200006]}
        raise AssertionError(path)

    monkeypatch.setattr(ref, "_post", fake_post)
    meta = ref.meta
    assert meta["add_bos"] is False
    assert meta["bos"] == -1
    assert meta["eos"] == [200006]
    assert calls[0][0] == "/tokenize"


def test_kv_isolation_and_sampling_controls_and_rollup_html(monkeypatch):
    from llmverify import suite as suite_mod

    # Mock cross-account KV bleed: Account A cold=0, Account B cross=2100 -> FAIL
    monkeypatch.setattr(suite_mod, "_second_openrouter_key", lambda: "sk-or-fake-b")
    seq = iter([
        ({"usage": {"prompt_tokens": 2400, "prompt_tokens_details": {"cached_tokens": 0}}, "choices": [{"message": {"content": "OK"}}]}, 0.9),
        ({"usage": {"prompt_tokens": 2400, "prompt_tokens_details": {"cached_tokens": 2100}}, "choices": [{"message": {"content": "OK"}}]}, 0.3),
        ({"usage": {"prompt_tokens": 2400, "prompt_tokens_details": {"cached_tokens": 2100}}, "choices": [{"message": {"content": "OK"}}]}, 0.3),
    ])
    monkeypatch.setattr(suite_mod, "_pinned_chat", lambda *a, **kw: next(seq))
    kv = suite_mod.probe_kv_cache_isolation("test/m", "acme/fp8", seed=42)
    assert kv.status == "FAIL"
    assert "cross_account_kv_cache_bleed" in kv.flags

    # Mock ignored top_p=1e-4 + dropped frequency_penalty -> WARN (API compatibility defect, not weight fraud)
    s_seq = iter([
        ({"choices": [{"message": {"content": "apple apple apple"}}]}, 0.2),
        ({"choices": [{"message": {"content": "apple apple apple"}}]}, 0.2),
        ({"choices": [{"message": {"content": "apple apple apple"}}]}, 0.2),
        ({"choices": [{"message": {"content": "mountain"}}]}, 0.2),
        ({"choices": [{"message": {"content": "lantern"}}]}, 0.2),
        ({"choices": [{"message": {"content": "river"}}]}, 0.2),
    ])
    monkeypatch.setattr(suite_mod, "_pinned_chat", lambda *a, **kw: next(s_seq))
    sc = suite_mod.probe_sampling_controls("test/m", "acme/fp8", ["frequency_penalty", "top_p"])
    assert sc.status == "WARN"
    assert "frequency_penalty_dropped" in sc.flags
    assert "top_p_tiny_ignored" in sc.flags

    # Verify multi-model Hub HTML renders Providers Rollup + zoan_nav + JSON feed link
    r1 = build_suite_report(model="org/m1", raw_by_endpoint={"p1__fp8": _make_fake_records("A")}, endpoints_meta={}, active_outcomes_by_ep={})
    r2 = build_suite_report(model="org/m2", raw_by_endpoint={"p1__fp8": _make_fake_records("B")}, endpoints_meta={}, active_outcomes_by_ep={})
    hub = render_live_hub_html([r1, r2], zoan_nav=True, json_feed_href="live/index.json")
    assert "Providers Rollup" in hub
    assert "zoan.space" in hub
    assert "live/index.json" in hub


def test_update_timeseries_idempotent_and_detects_drift_events():
    from llmverify.suite import TIMESERIES_SCHEMA, update_timeseries

    rep1 = {
        "schema": SUITE_SCHEMA,
        "generated_at": "2026-12-06T20:00:00Z",
        "model": "qwen/qwen4-35b-a3b",
        "epistemic_tier": "local_referee",
        "summary": {"total_endpoints": 2, "pass": 1, "warn": 0, "fail": 1, "incidents_high": 1, "incidents_medium": 0},
        "endpoints": [
            {
                "tag": "alpha__fp8", "overall_status": "PASS", "is_local_baseline": False,
                "counts": {"fail": 0, "warn": 0, "pass": 5}, "flags": [],
                "probes": {
                    "local_referee": {"metrics": {"greedy_regret": 0.010, "greedy_agreement": 0.97}},
                    "latency_reliability": {"metrics": {"latency_p50_s": 1.4, "error_rate": 0.0}},
                },
            },
            {
                "tag": "beta__fp4", "overall_status": "FAIL", "is_local_baseline": False,
                "counts": {"fail": 1, "warn": 0, "pass": 4}, "flags": ["high_error_rate_100pct"],
                "probes": {"latency_reliability": {"metrics": {"latency_p50_s": None, "error_rate": 1.0}}},
            },
        ],
    }
    ts1 = update_timeseries([rep1])
    assert ts1["schema"] == TIMESERIES_SCHEMA
    assert len(ts1["models"]["qwen/qwen4-35b-a3b"]["alpha__fp8"]) == 1
    assert ts1["events"] == []

    # Idempotency check: re-ingesting same timestamp adds 0 duplicate points/events
    ts1_dup = update_timeseries([rep1], existing=ts1)
    assert len(ts1_dup["models"]["qwen/qwen4-35b-a3b"]["alpha__fp8"]) == 1

    # Second sweep: alpha spikes regret & fails; beta recovers!
    rep2 = {
        "schema": SUITE_SCHEMA,
        "generated_at": "2026-12-07T02:00:00Z",
        "model": "qwen/qwen4-35b-a3b",
        "epistemic_tier": "local_referee",
        "summary": {"total_endpoints": 2, "pass": 1, "warn": 0, "fail": 1, "incidents_high": 1, "incidents_medium": 0},
        "endpoints": [
            {
                "tag": "alpha__fp8", "overall_status": "FAIL", "is_local_baseline": False,
                "counts": {"fail": 1, "warn": 0, "pass": 4}, "flags": ["high_referee_regret"],
                "probes": {
                    "local_referee": {"metrics": {"greedy_regret": 0.095, "greedy_agreement": 0.89}},
                    "latency_reliability": {"metrics": {"latency_p50_s": 1.6, "error_rate": 0.0}},
                },
            },
            {
                "tag": "beta__fp4", "overall_status": "PASS", "is_local_baseline": False,
                "counts": {"fail": 0, "warn": 0, "pass": 5}, "flags": [],
                "probes": {"latency_reliability": {"metrics": {"latency_p50_s": 1.1, "error_rate": 0.0}}},
            },
        ],
    }
    ts2 = update_timeseries([rep2], existing=ts1)
    assert len(ts2["models"]["qwen/qwen4-35b-a3b"]["alpha__fp8"]) == 2
    kinds = {(e["endpoint"], e["kind"]) for e in ts2["events"]}
    assert ("alpha__fp8", "NEW_FAIL") in kinds
    assert ("alpha__fp8", "REGRET_SPIKE") in kinds
    assert ("beta__fp4", "RECOVERED") in kinds

    hub = render_live_hub_html([rep2], timeseries=ts2)
    assert "Drift &amp; History" in hub
    assert "window.__LLMVERIFY_TIMESERIES__" in hub
    assert "<noscript>" in hub


def test_fairness_recalibration_vision_reasoning_sampling_and_referee():
    from llmverify.suite import ProbeOutcome, _recalibrate_active_outcomes, _recalibrate_referee_outcomes

    active = {
        "clean_a": {
            "vision_acuity": ProbeOutcome("vision_acuity", "A", "WARN", "4/7 lines", metrics={"lines_ok": 4, "finest_px": 22, "prompt_tokens": 1039}, flags=["moderate_vision_downscale"]),
            "reasoning_honesty": ProbeOutcome("reasoning_honesty", "A", "WARN", "hi=512 (rs=510)", metrics={"high_completion_tokens": 512, "high_reasoning_tokens": 510, "high_reasoning_chars": 1560}, flags=["reasoning_token_accounting_bug"]),
            "sampling_controls": ProbeOutcome("sampling_controls", "A", "FAIL", "top_p=IGNORED", metrics={"frequency_penalty_dropped": False, "top_p_ignored": True, "top_p_samples": ["Lantern", "Lantern", "Elephant"]}, flags=["top_p_tiny_ignored"]),
        },
        "clean_b": {
            "vision_acuity": ProbeOutcome("vision_acuity", "A", "PASS", "5/7 lines", metrics={"lines_ok": 5, "finest_px": 15, "prompt_tokens": 1039}),
        },
        "crushed_c": {
            "vision_acuity": ProbeOutcome("vision_acuity", "A", "FAIL", "2/7 lines", metrics={"lines_ok": 2, "finest_px": 48, "prompt_tokens": 320}, flags=["severe_vision_degradation"]),
        },
    }
    rec = _recalibrate_active_outcomes(active)
    assert rec["clean_a"]["vision_acuity"].status == "PASS"
    assert rec["clean_a"]["reasoning_honesty"].status == "PASS"
    assert rec["clean_a"]["sampling_controls"].status == "PASS"
    assert rec["crushed_c"]["vision_acuity"].status == "FAIL"

    # Baseline-calibrated Tier C thresholds gated on 95% CI lower bound
    refs = {
        "local__spark-q4": ProbeOutcome("local_referee", "C", "PASS", "regret=0.020", metrics={"greedy_regret": 0.020, "greedy_regret_lo": 0.010}),
        "honest_bf16": ProbeOutcome("local_referee", "C", "WARN", "regret=0.032", metrics={"greedy_regret": 0.032, "greedy_regret_lo": 0.018}, flags=["elevated_referee_regret"]),
        "straddling_ep": ProbeOutcome("local_referee", "C", "FAIL", "regret=0.130", metrics={"greedy_regret": 0.130, "greedy_regret_lo": 0.060}, flags=["high_referee_regret"]),
        "bad_endpoint": ProbeOutcome("local_referee", "C", "FAIL", "regret=0.190", metrics={"greedy_regret": 0.190, "greedy_regret_lo": 0.140}, flags=["high_referee_regret"]),
    }
    rec_refs, info = _recalibrate_referee_outcomes(refs, {"spec": "test-moe"})
    assert info["warn_threshold"] == 0.05
    assert info["fail_threshold"] == 0.12
    assert rec_refs["honest_bf16"].status == "PASS"
    assert rec_refs["straddling_ep"].status == "WARN"  # CI lower bound 0.060 < 0.12
    assert rec_refs["bad_endpoint"].status == "FAIL"

    # Trailing empty-string EOS bytes=None must not trigger UTF-8 byte bug
    from llmverify.forensics import check_utf8_logprob_bytes
    ok_eos = check_utf8_logprob_bytes("café", [list(b"caf"), list("é".encode("utf-8")), None], step_tokens=["caf", "é", ""])
    assert ok_eos.ok and ok_eos.utf8_valid

    # >=2 ERROR probes must yield INCOMPLETE, never green PASS
    from llmverify.suite import _overall_endpoint_status
    st_inc, _, _, _ = _overall_endpoint_status({
        "latency_reliability": ProbeOutcome("latency_reliability", "A", "PASS", "ok"),
        "tool_calling": ProbeOutcome("tool_calling", "A", "ERROR", "429"),
        "stop_honesty": ProbeOutcome("stop_honesty", "A", "ERROR", "429"),
    })
    assert st_inc == "INCOMPLETE"


def test_sprint3b_fairness_and_soundness_regressions():
    from llmverify.consensus import analyze_provider_consensus
    from llmverify.forensics import check_logprobs_consistency, check_utf8_logprob_bytes
    from llmverify.live_html import render_live_hub_html
    from llmverify.suite import ProbeOutcome, _recalibrate_active_outcomes, _recalibrate_referee_outcomes

    # 1. Synthetic local__substitute-* excluded from honest_floor; sporadic swap blocked from PASS; hidden reasoning skipped
    refs = {
        "local__mbp-q8": ProbeOutcome("local_referee", "C", "PASS", "regret=0.015", metrics={"greedy_regret": 0.015, "greedy_regret_lo": 0.008, "scored_replies": 12, "scored_tokens": 1200}),
        "local__substitute-q2": ProbeOutcome("local_referee", "C", "FAIL", "regret=0.800", metrics={"greedy_regret": 0.800, "greedy_regret_lo": 0.650, "scored_replies": 12, "scored_tokens": 1200}),
        "sporadic_swap": ProbeOutcome("local_referee", "C", "WARN", "regret=0.060", metrics={"greedy_regret": 0.060, "greedy_regret_lo": 0.010, "max_reply_regret": 0.45, "scored_replies": 8, "scored_tokens": 800}, evidence=[{"regret": 0.45}]),
        "short_reply_synonym": ProbeOutcome("local_referee", "C", "PASS", "regret=0.030", metrics={"greedy_regret": 0.030, "greedy_regret_lo": 0.010, "max_reply_regret": 0.308, "scored_replies": 8, "scored_tokens": 600}, evidence=[{"regret": 0.308, "tokens": 16}, {"regret": 0.045, "tokens": 96}]),
        "tiny_sample_bad": ProbeOutcome("local_referee", "C", "FAIL", "regret=0.200", metrics={"greedy_regret": 0.200, "greedy_regret_lo": 0.150, "scored_replies": 2, "scored_tokens": 120}),
        "hidden_reasoner": ProbeOutcome("local_referee", "C", "FAIL", "regret=0.270", metrics={"greedy_regret": 0.270, "greedy_regret_lo": 0.180, "scored_replies": 8, "scored_tokens": 600}),
    }
    raw_by_ep = {
        "hidden_reasoner": [
            {"mode": "greedy", "prompt_idx": i, "content": "42", "reasoning": None, "usage": {"completion_tokens": 180}}
            for i in range(6)
        ]
    }
    rec_refs, info = _recalibrate_referee_outcomes(refs, {"spec": "ref"}, raw_by_endpoint=raw_by_ep)
    assert info["honest_baseline_regret"] == 0.015  # NOT 0.800!
    assert rec_refs["sporadic_swap"].status == "WARN"  # never PASS when mean >= warn_thr or max_reply spike
    assert rec_refs["short_reply_synonym"].status == "PASS" and "sporadic_reply_regret_spike" not in rec_refs["short_reply_synonym"].flags
    assert rec_refs["tiny_sample_bad"].status == "WARN" and "low_sample_referee" in rec_refs["tiny_sample_bad"].flags
    assert rec_refs["hidden_reasoner"].status == "WARN" and "hidden_reasoning_unscorable" in rec_refs["hidden_reasoner"].flags

    # 2. Active recalibration: truncated cold_context JSON stub -> WARN, blank json_object -> WARN, 0/2 positive tool -> FAIL
    act = {
        "ep1": {
            "cold_context": ProbeOutcome("cold_context", "A", "FAIL", "0/5 needles", metrics={"recall_score": 0, "prompt_tokens": 3000, "bogus_cold_cache": False, "middle_out_suspected": False}, evidence=[{"reply": '{"N10":"'}]),
            "json_object": ProbeOutcome("json_object", "A", "FAIL", "empty", metrics={"ok": False}, flags=["json_object_broken"], evidence=[{"reply": "   "}]),
            "tool_calling": ProbeOutcome("tool_calling", "A", "WARN", "1/3 tool cases passed", metrics={"passed": 1, "answered": 3, "total": 3, "errors": 0, "cases": {"weather_typed": "no_tool_call", "order_int_arg": "no_tool_call", "no_tool_control": "ok"}}, flags=["missed_tool_weather_typed"]),
        }
    }
    rec_act = _recalibrate_active_outcomes(act)
    assert rec_act["ep1"]["cold_context"].status == "WARN" and "truncated_reply_unmeasured" in rec_act["ep1"]["cold_context"].flags
    assert rec_act["ep1"]["json_object"].status == "WARN" and "empty_reply_unmeasured" in rec_act["ep1"]["json_object"].flags
    assert rec_act["ep1"]["tool_calling"].status == "FAIL"

    # 3. Positive/NaN logprobs rejected & named trailing EOS token accepted in UTF-8 check
    bad_lp = check_logprobs_consistency([{"token": "a", "logprob": 0.5, "top_logprobs": [{"token": "a", "logprob": 0.5}]}])
    assert not bad_lp.ok and any("invalid logprob" in p for p in bad_lp.problems)
    ok_named_eos = check_utf8_logprob_bytes("café", [list(b"caf"), list("é".encode("utf-8")), None], step_tokens=["caf", "é", "<|im_end|>"])
    assert ok_named_eos.ok

    # 4. Pinned anchor catches poisoned majority & is never itself flagged
    poison_raw = {
        "anchor__1p": [{"mode": "greedy", "prompt_idx": i, "content": f"True answer {i} " + "alpha " * 40} for i in range(6)],
        "bad1__fp8": [{"mode": "greedy", "prompt_idx": i, "content": f"Wrong model {i} " + "omega " * 40} for i in range(6)],
        "bad2__fp8": [{"mode": "greedy", "prompt_idx": i, "content": f"Wrong model {i} " + "omega " * 40} for i in range(6)],
        "bad3__fp8": [{"mode": "greedy", "prompt_idx": i, "content": f"Wrong model {i} " + "omega " * 40} for i in range(6)],
    }
    crep = analyze_provider_consensus(poison_raw, model="org/test", anchor="anchor__1p")
    assert crep.endpoints["anchor__1p"].verdict == "CONSENSUS_CLEAN"
    assert crep.endpoints["bad1__fp8"].verdict == "CONSENSUS_OUTLIER"

    # 5. Live hub HTML renders Unavail / Incomp KPI and escapes script JSON safely
    hub = render_live_hub_html([{"model": "org/m", "summary": {"total_endpoints": 5, "pass": 2, "warn": 1, "fail": 1, "unavailable": 1}, "endpoints": [], "incidents": []}])
    assert "Unavail / Incomp" in hub
    assert "\\u003c" not in hub or "</script>" not in hub.split("window.__LLMVERIFY_REPORTS__")[1].split("</script>")[0]


def test_sprint4b_soundness_and_fairness_regressions():
    from llmverify.consensus import analyze_provider_consensus
    from llmverify.metrics import RefStep, SamplingSpec, score_token
    from llmverify.stats import kolmogorov_sf
    from llmverify.suite import (
        ProbeOutcome,
        _overall_endpoint_status,
        _recalibrate_referee_outcomes,
        probe_logprob_integrity,
        update_timeseries,
    )

    # 1. Invalid numeric logprobs MUST FAIL probe_logprob_integrity (never PASS 0 tok!)
    bad_recs = [{"mode": "greedy", "content": "hi", "logprobs": [{"token": "hi", "logprob": 0.5, "top_logprobs": [{"token": "hi", "logprob": 0.5}]}]}]
    assert probe_logprob_integrity(bad_recs).status == "FAIL"

    # 2. Advertised logprobs silently omitted across replies -> WARN
    omitted_recs = [{"mode": "greedy", "prompt_idx": i, "content": "hello", "top_logprobs_requested": 20} for i in range(6)]
    om_out = probe_logprob_integrity(omitted_recs, supported_parameters=["top_logprobs"])
    assert om_out.status == "WARN" and "advertised_logprobs_missing" in om_out.flags

    # 3. wgap / topk lower-bound math: identical provider returning top-5 gets 0.0 gap (not 0.41!)
    ref_top = [(0, -0.5), (1, -1.2), (2, -2.0), (3, -3.0), (4, -4.0), (5, -5.5), (6, -7.0)]
    rs = RefStep(lp=-0.5, top=ref_top)
    sc = score_token(0, rs, SamplingSpec(mode="greedy"), "k", 0, reported_top=ref_top[:5], reported_lp=-0.5)
    assert sc.wgap == 0.0 and sc.topk == 0.0

    # 4. Per-root cluster_med prevents 1 bad provider with 5 aliases from setting cluster_med=0
    raw = {}
    for root in ("h1", "h2", "h3"):
        raw[f"{root}__fp8"] = [{"mode": "greedy", "prompt_idx": i, "content": f"Honest text {i} " + "alpha " * 40} for i in range(6)]
    for k in range(5):
        raw[f"bad__alias{k}"] = [{"mode": "greedy", "prompt_idx": i, "content": f"Bogus text {i} " + "omega " * 40} for i in range(6)]
    crep = analyze_provider_consensus(raw, model="org/test")
    assert crep.endpoints["h1__fp8"].verdict == "CONSENSUS_CLEAN"
    assert crep.endpoints["bad__alias0"].verdict == "CONSENSUS_OUTLIER"

    # 5. Disclosed fp4 uses honest Q4 baseline when available (never unfairly warned against Q8 floor)
    refs = {
        "local__mbp-q8": ProbeOutcome("local_referee", "C", "PASS", "regret=0.011", metrics={"greedy_regret": 0.011, "greedy_regret_lo": 0.005, "scored_replies": 12, "scored_tokens": 1200}),
        "local__spark-q4kxl": ProbeOutcome("local_referee", "C", "PASS", "regret=0.035", metrics={"greedy_regret": 0.035, "greedy_regret_lo": 0.020, "scored_replies": 12, "scored_tokens": 1200}),
        "chutes__fp4": ProbeOutcome("local_referee", "C", "WARN", "regret=0.055", metrics={"greedy_regret": 0.055, "greedy_regret_lo": 0.035, "scored_replies": 12, "scored_tokens": 1200}),
        "undisclosed": ProbeOutcome("local_referee", "C", "WARN", "regret=0.055", metrics={"greedy_regret": 0.055, "greedy_regret_lo": 0.035, "scored_replies": 12, "scored_tokens": 1200}),
    }
    rr, _ = _recalibrate_referee_outcomes(refs, {}, endpoints_meta={"chutes__fp4": {"quantization": "fp4"}, "undisclosed": {"quantization": "unknown"}})
    assert rr["chutes__fp4"].status == "PASS"
    assert rr["undisclosed"].status == "WARN"

    # 6. Probe-level INCOMPLETE propagates to overall INCOMPLETE; re-grading same captured_at emits 0 drift events
    ov, _, _, _ = _overall_endpoint_status({"local_referee": ProbeOutcome("local_referee", "C", "INCOMPLETE", "low sample"), "latency_reliability": ProbeOutcome("latency_reliability", "A", "PASS", "ok")})
    assert ov == "INCOMPLETE"
    assert kolmogorov_sf(0.0001, 100) == 1.0
    rep_a = {"model": "org/m", "generated_at": "2026-12-07T02:00:00Z", "captured_at": "2026-12-07T02:00:00Z", "grader_version": "v1", "summary": {"total_endpoints": 1, "pass": 0, "warn": 1, "fail": 0}, "endpoints": [{"tag": "p__fp8", "overall_status": "WARN", "flags": ["f1"], "probes": {}}]}
    rep_b = {"model": "org/m", "generated_at": "2026-12-07T16:00:00Z", "captured_at": "2026-12-07T02:00:00Z", "grader_version": "v2", "summary": {"total_endpoints": 1, "pass": 0, "warn": 0, "fail": 1}, "endpoints": [{"tag": "p__fp8", "overall_status": "FAIL", "flags": ["f1"], "probes": {}}]}
    ts1 = update_timeseries([rep_a])
    ts2 = update_timeseries([rep_b], existing=ts1)
    assert ts2["events"] == [] and len(ts2["models"]["org/m"]["p__fp8"]) == 1


def test_grok_bot_live_audit_fixes(monkeypatch):
    from llmverify import consensus as cons_mod
    from llmverify import suite as suite_mod
    from llmverify.suite import (
        ProbeOutcome,
        _overall_endpoint_status,
        _recalibrate_active_outcomes,
        probe_determinism_cache,
        probe_peer_consensus,
        probe_reasoning_honesty,
        probe_special_tokens,
    )

    # 1. Even 1 ERROR probe blocks green PASS -> INCOMPLETE
    st_err, _, _, _ = _overall_endpoint_status({
        "latency_reliability": ProbeOutcome("latency_reliability", "A", "PASS", "ok"),
        "tool_calling": ProbeOutcome("tool_calling", "A", "ERROR", "0/3 ok (3 HTTP 429)"),
    })
    assert st_err == "INCOMPLETE"

    # 2. Offline recalibration rewrites 0/3 tool_calling transport errors cleanly + notes freq_pen=unadvertised
    rec = _recalibrate_active_outcomes({
        "venice__fp8": {
            "tool_calling": ProbeOutcome(
                "tool_calling", "A", "ERROR", "0/3 tool cases passed",
                metrics={"passed": 0, "answered": 0, "total": 3, "errors": 3, "cases": {"a": "error:429", "b": "error:429", "c": "error:429"}},
            ),
            "sampling_controls": ProbeOutcome(
                "sampling_controls", "A", "PASS", "top_p=ok(1 unique)",
                metrics={"frequency_penalty_dropped": False, "top_p_ignored": False, "top_p_samples": ["apple", "apple", "apple"]},
            ),
        }
    })
    assert "3 HTTP 429" in rec["venice__fp8"]["tool_calling"].summary
    assert "freq_pen=unadvertised" in rec["venice__fp8"]["sampling_controls"].summary

    # 3. T=0 exact 0% with low prefix (<75%) flags WARN (particle-ai/us), while high prefix (>=75%) stays PASS
    p_low = probe_determinism_cache({"greedy_determinism": 0.0, "greedy_repeat_prefix": 0.60, "invariant_flags": []})
    assert p_low.status == "WARN" and "low_greedy_determinism" in p_low.flags
    p_hi = probe_determinism_cache({"greedy_determinism": 0.0, "greedy_repeat_prefix": 0.85, "invariant_flags": []})
    assert p_hi.status == "PASS"

    # 4. peer_consensus warns on z <= -2.5 (p_agree < 0.40) and on anchor < 0.25 (ionstream / river)
    from types import SimpleNamespace
    dummy_rep = SimpleNamespace(model="deepseek/test", endpoints={"a": None, "b": None}, shared_backends=[], anchor="deepseek")
    pc_z = probe_peer_consensus({"median_peer_agreement": 0.266, "peer_z": -3.08, "anchor_agreement": 0.391, "verdict": "CONSENSUS_CLEAN"}, dummy_rep)
    assert pc_z.status == "WARN"
    pc_anc = probe_peer_consensus({"median_peer_agreement": 0.278, "peer_z": -2.96, "anchor_agreement": 0.210, "verdict": "CONSENSUS_CLEAN"}, dummy_rep)
    assert pc_anc.status == "WARN"

    # 5. reasoning_honesty checks reasoning={"enabled": false} and records low_reasoning_tokens
    calls = []
    def fake_chat(model, tag, payload, **kw):
        calls.append(payload)
        rcfg = payload.get("reasoning") or {}
        if rcfg.get("effort") == "high":
            return {"choices": [{"message": {"content": "19:48", "reasoning": "step by step " * 20}, "finish_reason": "stop"}], "usage": {"completion_tokens": 120, "completion_tokens_details": {"reasoning_tokens": 100}}}, 0.2
        if rcfg.get("effort") == "low":
            return {"choices": [{"message": {"content": "391", "reasoning": "17*23"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 12}}}, 0.1
        # reasoning={"enabled": False} ignored by bad provider!
        return {"choices": [{"message": {"content": "391", "reasoning": "long hidden trace " * 10}, "finish_reason": "stop"}], "usage": {"completion_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 35}}}, 0.1
    monkeypatch.setattr(suite_mod, "_pinned_chat", fake_chat)
    rh = probe_reasoning_honesty("deepseek/test", "novita/fp8", ["reasoning"])
    assert rh.metrics["low_reasoning_tokens"] == 12
    assert rh.metrics["off_reasoning_tokens"] == 35
    assert rh.status == "WARN" and "reasoning_off_ignored" in rh.flags

    # 6. special_tokens uses DeepSeek native fullwidth delimiters for DeepSeek models
    seen_prompts = []
    def fake_st(model, tag, payload, **kw):
        seen_prompts.append(payload["messages"][0]["content"])
        return {"choices": [{"message": {"content": "SAFE"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50}}, 0.1
    monkeypatch.setattr(suite_mod, "_pinned_chat", fake_st)
    probe_special_tokens("deepseek/deepseek-v4.1-flash-1017", "together")
    assert "｜begin▁of▁sentence｜" in seen_prompts[0] and "｜Assistant｜" in seen_prompts[0]


def test_live_hub_invariants_and_multiturn_tool_cache(monkeypatch):
    import json
    from pathlib import Path
    from llmverify import suite as suite_mod
    from llmverify.suite import (
        GRADER_VERSION,
        ProbeOutcome,
        _recalibrate_active_outcomes,
        check_live_hub_invariants,
        probe_multiturn_tool_cache,
    )

    # 1. All committed results/live/*.json + timeseries.json must pass invariants with 0 violations!
    live_dir = Path(__file__).resolve().parents[1] / "results" / "live"
    reports = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(live_dir.glob("*.json"))
        if p.name not in ("index.json", "timeseries.json")
    ]
    ts = json.loads((live_dir / "timeseries.json").read_text(encoding="utf-8"))
    assert reports, "expected committed live reports"
    assert check_live_hub_invariants(reports, timeseries=ts, check_grader_version=False) == []

    # 2. Invariant checker catches false green PASS, bad counts, stale grader, misleading 0/N tools, duplicate ts
    bad_rep = {
        "model": "org/bad",
        "source": "live",
        "grader_version": "old-ver",
        "cost_usd": 0.0,
        "endpoints": [{
            "tag": "venice__fp8",
            "is_local_baseline": False,
            "pricing": {"prompt": "0.000001"},
            "overall_status": "PASS",
            "counts": {"fail": 0, "warn": 0, "pass": 1},  # missing error/incomplete
            "probes": {
                "latency_reliability": {"status": "PASS", "summary": "ok"},
                "tool_calling": {"status": "ERROR", "summary": "0/3 tool cases passed", "metrics": {"answered": 0, "errors": 3}},
            },
        }],
    }
    bad_ts = {"models": {"org/bad": {"venice__fp8": [{"ts": "2026-12-07T02:00:00Z"}, {"ts": "2026-12-07T02:00:00Z"}]}}}
    viols = check_live_hub_invariants([bad_rep], timeseries=bad_ts)
    joined = "\n".join(viols)
    assert "stale grader_version" in joined
    assert "false green PASS" in joined
    assert "counts['error']" in joined
    assert "misleading 0-answered tool_calling" in joined
    assert "cost_usd=0.0" in joined
    assert "non-increasing or duplicate ts" in joined

    # 3. probe_multiturn_tool_cache detects tool_tokens_billed_as_reasoning & cohort-calibrated cache miss
    turn = [0]
    def fake_chat(model, tag, payload, **kw):
        turn[0] += 1
        if turn[0] == 1:
            return {
                "choices": [{"message": {
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo","unit":"celsius"}'}}],
                }, "finish_reason": "tool_calls"}],
                "usage": {
                    "prompt_tokens": 2500, "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 28},
                },
            }, 0.4
        return {
            "choices": [{"message": {"content": "Tokyo is 19C and clear."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2600, "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens": 12},
        }, 0.3

    monkeypatch.setattr(suite_mod, "_pinned_chat", fake_chat)
    oc = probe_multiturn_tool_cache("deepseek/test", "coreweave/fp8", ["tools"], seed=42, reasoning_disabled=True)
    assert oc.status == "WARN" and "tool_tokens_billed_as_reasoning" in oc.flags

    # Cohort calibration: 2 caching peers (>=50%) -> flags 0% peer as multiturn_tool_cache_miss
    cal = _recalibrate_active_outcomes({
        "p1": {"multiturn_tool_cache": ProbeOutcome("multiturn_tool_cache", "A", "PASS", "T2 cache 98%", metrics={"turn2_prompt_tokens": 2600, "turn2_cache_hit_pct": 0.98})},
        "p2": {"multiturn_tool_cache": ProbeOutcome("multiturn_tool_cache", "A", "PASS", "T2 cache 96%", metrics={"turn2_prompt_tokens": 2600, "turn2_cache_hit_pct": 0.96})},
        "crusoe": {"multiturn_tool_cache": ProbeOutcome("multiturn_tool_cache", "A", "PASS", "T2 cache 0.0%", metrics={"turn2_prompt_tokens": 2600, "turn2_cache_hit_pct": 0.0})},
    })
    assert cal["crusoe"]["multiturn_tool_cache"].status == "WARN"
    assert "multiturn_tool_cache_miss" in cal["crusoe"]["multiturn_tool_cache"].flags

    # When NO peers report caching (<2 peers >=50%), 0% peer stays PASS (zero false positives!)
    cal_no = _recalibrate_active_outcomes({
        "p1": {"multiturn_tool_cache": ProbeOutcome("multiturn_tool_cache", "A", "PASS", "T2 cache 0%", metrics={"turn2_prompt_tokens": 2600, "turn2_cache_hit_pct": 0.0})},
        "p2": {"multiturn_tool_cache": ProbeOutcome("multiturn_tool_cache", "A", "PASS", "T2 cache 0%", metrics={"turn2_prompt_tokens": 2600, "turn2_cache_hit_pct": 0.0})},
    })
    assert cal_no["p1"]["multiturn_tool_cache"].status == "PASS"

    # 4. Layer 2 field_notes exposed in hub index and rendered in live.html
    from llmverify.live_html import render_live_hub_html
    from llmverify.suite import build_hub_index
    idx = build_hub_index(reports)
    noted = [m for m in idx["models"] if m.get("field_notes")]
    assert len(noted) >= 4
    html = render_live_hub_html(reports, timeseries=ts)
    assert "Layer 2 Detective Field Notes" in html and "special=False yields 48 tokens" in html


def test_polymorphic_probes_and_detective_layer(monkeypatch):
    import json
    from pathlib import Path
    from llmverify import detective as det_mod
    from llmverify import suite as suite_mod

    # 1. Polymorphic probes emit distinct prompts across seeds (anti-regex-fingerprinting)
    seen = []
    def fake_chat(model, tag, payload, **kw):
        seen.append(payload)
        return {
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 10},
        }, 0.1
    monkeypatch.setattr(suite_mod, "_pinned_chat", fake_chat)

    suite_mod.probe_stop_honesty("org/m", "p", ["stop"], seed=101)
    suite_mod.probe_stop_honesty("org/m", "p", ["stop"], seed=202)
    assert seen[0]["messages"][0]["content"] != seen[1]["messages"][0]["content"]
    assert "HALLUCINATED_TOOL_OUTPUT" not in seen[0]["messages"][0]["content"]

    seen.clear()
    suite_mod.probe_json_object("org/m", "p", ["response_format"], seed=101)
    suite_mod.probe_json_object("org/m", "p", ["response_format"], seed=202)
    assert seen[0]["messages"][0]["content"] != seen[1]["messages"][0]["content"]

    seen.clear()
    suite_mod.probe_special_tokens("org/m", "p", seed=101)
    suite_mod.probe_special_tokens("org/m", "p", seed=202)
    assert seen[0]["messages"][0]["content"] != seen[2]["messages"][0]["content"]

    seen.clear()
    suite_mod.probe_sampling_controls("org/m", "p", ["frequency_penalty", "top_p"], seed=101)
    suite_mod.probe_sampling_controls("org/m", "p", ["frequency_penalty", "top_p"], seed=202)
    assert seen[0]["messages"][0]["content"] != seen[6]["messages"][0]["content"]

    # 2. Layer 2 Detective brief surfaces particle-ai/us on 1017 & cohort tokenizer drop on qwen3.8-27b
    live_dir = Path(__file__).resolve().parents[1] / "results" / "live"
    b1017 = det_mod.generate_detective_brief(json.loads((live_dir / "deepseek__deepseek-v4.1-flash-1017.json").read_text()))
    assert any(ld["endpoint"] == "particle-ai/us" and ld["category"] == "zero_greedy_determinism" for ld in b1017["leads"])
    bq27 = det_mod.generate_detective_brief(json.loads((live_dir / "qwen__qwen3.8-27b.json").read_text()))
    assert any(ld["category"] == "tokenizer_behavior" for ld in bq27["leads"])
    assert "Layer 2 Detective Brief" in det_mod.format_detective_brief_markdown(b1017)

    # 3. Layer 3 real-trace normalizer & reference-free billing/cache checks
    t0 = det_mod._normalize_trace_turn({
        "request": {"messages": [{"role": "user", "content": "hi"}], "temperature": 0},
        "response": {
            "choices": [{"message": {"content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 2000, "prompt_tokens_details": {"cached_tokens": 1800}, "completion_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 38}},
        },
    }, 0)
    rf = det_mod._check_trace_reference_free([t0])
    assert rf["tool_tokens_billed_as_reasoning_turns"] == [0]
    assert rf["long_turn_cache_hit_median"] == 0.9


def test_stochastic_excess_nll_and_trace_audit(monkeypatch, tmp_path):
    """Layer 3 stochastic audit-trace verifies unseeded T>0 traffic without false-failing honest sampling."""
    import math as _math
    import random as _random
    from llmverify import detective as det_mod
    from llmverify.engine import RefStep

    rng = _random.Random(12345)
    # Build 200 synthetic steps with realistic non-trivial entropy + 10% tail mass at T=1.0
    raw_dist = [(i, _math.log(p)) for i, p in enumerate([0.35, 0.22, 0.14, 0.09, 0.05, 0.03, 0.02])]
    ref_tops = [raw_dist for _ in range(200)]

    # 1. Honest T=1.0 sampling (including 10% OOB tail draws!) stays centered near 0
    hon_t10 = []
    for _ in range(200):
        u = rng.random()
        cum = 0.0
        picked = 999  # OOB tail token
        for tid, lp in raw_dist:
            cum += _math.exp(lp)
            if u <= cum:
                picked = tid
                break
        hon_t10.append(picked)
    r_hon = det_mod.stochastic_excess_nll(hon_t10, ref_tops, temperature=1.0, top_p=1.0)
    assert abs(r_hon["z_stoch"]) < 2.5

    # 2. Secret temperature clamping (always emitting top-1 when claimed T=0.8) -> strongly negative Z
    clamped = [0] * 200
    r_clamp = det_mod.stochastic_excess_nll(clamped, ref_tops, temperature=0.8, top_p=1.0)
    assert r_clamp["z_stoch"] < -6.0

    # 3. Corrupted / wrong-model tokens (emitting low-prob token 6 at T=0.7) -> strongly positive Z
    corrupt = [6] * 200
    r_bad = det_mod.stochastic_excess_nll(corrupt, ref_tops, temperature=0.7, top_p=1.0)
    assert r_bad["z_stoch"] > 6.0

    # 4. End-to-end audit_production_trace on honest stochastic T=0.7 trace passes (no greedy false-fail!)
    class _FakeEng:
        meta = {"chat_template": "", "add_bos": False, "bos": -1, "eos": [], "n_vocab": 1000, "desc": "fake-ref"}
        def tokenize(self, text, special=False):
            return [int(x) for x in text.split()] if text.strip() and text.strip()[0].isdigit() else [1, 2, 3]
        def detokenize(self, toks):
            return " ".join(str(t) for t in toks)
        def score(self, ctx, toks, k=64, temperature=1.0, stats=False):
            return [RefStep(top=raw_dist, lp=dict(raw_dist).get(t, -8.0)) for t in toks]
        def close(self):
            pass

    monkeypatch.setattr(det_mod, "_open_referee", lambda spec: _FakeEng())
    monkeypatch.setattr(det_mod.blackbox, "reply_ids", lambda eng, tmap, text, rep_lps: ([int(x) for x in text.split()], True, None, None))

    # Sample 100 tokens honestly from T=0.7 over raw_dist
    ws = [_math.exp(lp / 0.7) for _, lp in raw_dist]
    z_w = sum(ws)
    probs07 = [(tid, w / z_w) for (tid, _), w in zip(raw_dist, ws)]
    hon07 = []
    for _ in range(100):
        u = rng.random()
        cum = 0.0
        for tid, p in probs07:
            cum += p
            if u <= cum:
                hon07.append(tid)
                break

    p_hon = tmp_path / "hon07.jsonl"
    p_hon.write_text(json.dumps({
        "request": {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.7, "top_p": 1.0},
        "response": {"choices": [{"message": {"content": " ".join(str(t) for t in hon07)}}]},
    }) + "\n")
    out_hon = det_mod.audit_production_trace(p_hon, "fake://ref", max_tokens=100)
    assert out_hon["status"] == "PASS"
    assert out_hon["stochastic"]["direction"] == "consistent"
    assert out_hon["greedy_regret"] is None  # stochastic turns aren't mis-graded by greedy regret!

    p_clm = tmp_path / "clamped.jsonl"
    p_clm.write_text(json.dumps({
        "request": {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.8, "top_p": 1.0},
        "response": {"choices": [{"message": {"content": " ".join(["0"] * 100)}}]},
    }) + "\n")
    out_clm = det_mod.audit_production_trace(p_clm, "fake://ref", max_tokens=100)
    assert out_clm["status"] == "FAIL"
    assert out_clm["stochastic"]["direction"] == "under_dispersed_clamped"

    # 5. Context-length stealth-routing / KV-quantization drift detector
    clean_turns = [
        {"mode": "greedy", "prompt_tokens_ours": 400, "greedy_regret": 0.001, "wgap": 0.015},
        {"mode": "greedy", "prompt_tokens_ours": 6500, "greedy_regret": 0.002, "wgap": 0.019},
    ]
    d_ok = det_mod.detect_context_drift(clean_turns)
    assert d_ok["degradation_detected"] is False

    stealth_turns = [
        {"mode": "greedy", "prompt_tokens_ours": 300, "greedy_regret": 0.001, "wgap": 0.015},
        {"mode": "greedy", "prompt_tokens_ours": 8200, "greedy_regret": 0.042, "wgap": 0.095},
    ]
    d_bad = det_mod.detect_context_drift(stealth_turns)
    assert d_bad["degradation_detected"] is True
    assert len(d_bad["reasons"]) == 2

    stoch_stealth = [
        {"mode": "stochastic", "prompt_tokens_ours": 400, "stochastic_z": 0.3},
        {"mode": "stochastic", "prompt_tokens_ours": 5000, "stochastic_z": 4.9},
    ]
    d_st = det_mod.detect_context_drift(stoch_stealth)
    assert d_st["degradation_detected"] is True
    assert any("stochastic Z-score" in r for r in d_st["reasons"])

    # 6. Per-request Bragg ULP-lattice bimodal fleet detector (real cloudflare vs uniform synthetic)
    fp16_lps = [{"top_logprobs": [{"logprob": -0.05 - (i / 128.0) * 16.0} for i in range(6)]} for _ in range(10)]
    fp32_lps = [{"top_logprobs": [{"logprob": -0.05 - (i * 0.13791 + j * 0.00317)} for i in range(6)]} for j in range(10)]
    mixed_turns = [{"turn_idx": i, "logprobs": fp16_lps if i < 3 else fp32_lps} for i in range(8)]
    het = det_mod.detect_heterogeneous_fleet(mixed_turns)
    assert het["heterogeneous_detected"] is True
    assert het["c128_hi_lo"] == [3, 5]
    unif = det_mod.detect_heterogeneous_fleet([{"turn_idx": i, "logprobs": fp16_lps} for i in range(6)])
    assert unif["heterogeneous_detected"] is False

    # 7. generate_detective_brief(..., raw_dir=...) automatically emits HIGH heterogeneous_multi_backend lead
    raw_dir = tmp_path / "raw_het"
    raw_dir.mkdir()
    with gzip.open(raw_dir / "mixed__fp8.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in mixed_turns:
            f.write(json.dumps(row) + "\n")
    with gzip.open(raw_dir / "clean__fp8.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(6):
            f.write(json.dumps({"turn_idx": i, "logprobs": fp16_lps}) + "\n")
    synth_rep = {
        "model": "org/test-het",
        "epistemic_tier": "local_referee",
        "endpoints": [
            {"tag": "mixed__fp8", "overall_status": "PASS", "probes": {}, "counts": {}},
            {"tag": "clean__fp8", "overall_status": "PASS", "probes": {}, "counts": {}},
        ],
    }
    b_het = det_mod.generate_detective_brief(synth_rep, raw_dir=raw_dir)
    het_leads = [ld for ld in b_het["leads"] if ld["category"] == "heterogeneous_multi_backend"]
    assert len(het_leads) == 1
    assert het_leads[0]["endpoint"] == "mixed/fp8"
    assert het_leads[0]["priority"] == "high"

    # Also verify against live captured Gemma-4 cloudflare data when present in checkout
    live_gemma_raw = Path(__file__).resolve().parents[1] / "data" / "live" / "2026-12-07" / "google__gemma-4-26b-a4b-it"
    live_gemma_rep = Path(__file__).resolve().parents[1] / "results" / "live" / "google__gemma-4-26b-a4b-it.json"
    if live_gemma_raw.exists() and live_gemma_rep.exists():
        b_live = det_mod.generate_detective_brief(json.loads(live_gemma_rep.read_text()), raw_dir=live_gemma_raw)
        assert any(
            ld["endpoint"] == "cloudflare" and ld["category"] == "heterogeneous_multi_backend" and ld["priority"] == "high"
            for ld in b_live["leads"]
        )


def test_http_llama_referee_gemma4_swa_guard(monkeypatch):
    import warnings as _warnings
    from llmverify.engine import HttpLlamaReferee

    # 1. Gemma-4 SWA model disables cache_prompt=True and emits one-time UserWarning
    ref_swa = HttpLlamaReferee("http://127.0.0.1:18099")
    ref_swa._meta = {"chat_template": "<|turn>user\n", "add_bos": True, "bos": 2, "eos": [1], "n_vocab": 262144, "desc": "gemma-4-26b-a4b-it"}
    seen_payloads = []
    def fake_post(path, payload):
        seen_payloads.append(payload)
        return {"completion_probabilities": [{"id": 10, "logprob": -0.1, "top_logprobs": [{"id": 10, "logprob": -0.1}]}]}
    monkeypatch.setattr(ref_swa, "_post", fake_post)
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        ref_swa.score([1, 2], [10, 11], k=5)
        ref_swa.score([1, 2], [10], k=5)
    assert len(caught) == 1 and "Sliding-Window Attention" in str(caught[0].message)
    assert all(p["cache_prompt"] is False for p in seen_payloads)

    # 2. Non-SWA model keeps cache_prompt=True with zero warnings
    ref_std = HttpLlamaReferee("http://127.0.0.1:18099")
    ref_std._meta = {"chat_template": "<|im_start|>user\n", "add_bos": False, "bos": -1, "eos": [151645], "n_vocab": 151936, "desc": "Qwen3.8-27B"}
    seen_std = []
    monkeypatch.setattr(ref_std, "_post", lambda path, payload: (seen_std.append(payload) or {"completion_probabilities": [{"id": 10, "logprob": -0.1, "top_logprobs": [{"id": 10, "logprob": -0.1}]}]}))
    with _warnings.catch_warnings(record=True) as caught_std:
        _warnings.simplefilter("always")
        ref_std.score([1, 2], [10, 11], k=5)
    assert caught_std == []
    assert all(p["cache_prompt"] is True for p in seen_std)


def test_stochastic_excess_nll_min_p_support():
    import math as _math
    import random as _random
    from llmverify import detective as det_mod

    # Distribution with a heavy tail that min_p=0.10 prunes cleanly (without min_p modeling, Z skews negative!)
    raw_dist = [(0, _math.log(0.45)), (1, _math.log(0.25)), (2, _math.log(0.10))] + [
        (3 + i, _math.log(0.01)) for i in range(20)
    ]
    ref_tops = [raw_dist for _ in range(300)]
    rng = _random.Random(99)
    # Honest sampling from min_p=0.10 at T=1.0 only draws from tokens {0, 1, 2} (p >= 0.045)
    kept = [(0, 0.45 / 0.80), (1, 0.25 / 0.80), (2, 0.10 / 0.80)]
    toks = []
    for _ in range(300):
        u = rng.random()
        cum = 0.0
        for tid, p in kept:
            cum += p
            if u <= cum:
                toks.append(tid)
                break
    z_unaware = det_mod.stochastic_excess_nll(toks, ref_tops, temperature=1.0, top_p=1.0, min_p=0.0)
    z_aware = det_mod.stochastic_excess_nll(toks, ref_tops, temperature=1.0, top_p=1.0, min_p=0.10)
    assert z_unaware["z_stoch"] < -4.0  # would false-fail as clamped without min_p modeling!
    assert abs(z_aware["z_stoch"]) < 2.0

    # Verify _normalize_trace_turn parses min_p from OpenAI-format logs
    t_norm = det_mod._normalize_trace_turn({
        "request": {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.8, "min_p": 0.05},
        "response": {"choices": [{"message": {"content": "ok"}}]},
    }, 0)
    assert t_norm["min_p"] == 0.05


def test_greedy_self_argmax_violation_classifier():
    from llmverify import detective as det_mod

    # 1. Stale top_logprobs buffer (chosen lp contradicts its own top_logprobs entry)
    stale_steps = [
        {"token": ",", "logprob": -0.35, "top_logprobs": [{"token": " =", "logprob": -0.001}, {"token": ",", "logprob": -10.5}]}
        for _ in range(10)
    ]
    r_stale = det_mod.detect_greedy_self_violations([{"mode": "greedy", "logprobs": stale_steps}])
    assert r_stale["violation_detected"] and r_stale["classification"] == "stale_top_logprobs"

    # 2. Hidden presence_penalty (internally consistent top_logprobs, 100% of skipped top1 already emitted)
    pen_steps = [{"token": " the", "logprob": -0.1, "top_logprobs": [{"token": " the", "logprob": -0.1}, {"token": " a", "logprob": -3.0}]}] + [
        {"token": f" alt{i}", "logprob": -1.4, "top_logprobs": [{"token": " the", "logprob": -0.2}, {"token": f" alt{i}", "logprob": -1.4}]}
        for i in range(10)
    ]
    r_pen = det_mod.detect_greedy_self_violations([{"mode": "greedy", "logprobs": pen_steps}])
    assert r_pen["violation_detected"] and r_pen["classification"] == "hidden_presence_penalty"

    # 3. Hidden non-zero temperature (internally consistent top_logprobs, skipped top1 tokens are novel)
    temp_steps = [
        {"token": f" pick{i}", "logprob": -1.5, "top_logprobs": [{"token": f" novel{i}", "logprob": -0.2}, {"token": f" pick{i}", "logprob": -1.5}]}
        for i in range(10)
    ]
    r_tmp = det_mod.detect_greedy_self_violations([{"mode": "greedy", "logprobs": temp_steps}])
    assert r_tmp["violation_detected"] and r_tmp["classification"] == "hidden_nonzero_temperature"

    # 4. Clean greedy trace stays clean
    clean_steps = [
        {"token": f" ok{i}", "logprob": -0.1, "top_logprobs": [{"token": f" ok{i}", "logprob": -0.1}, {"token": " x", "logprob": -3.0}]}
        for i in range(10)
    ]
    r_ok = det_mod.detect_greedy_self_violations([{"mode": "greedy", "logprobs": clean_steps}])
    assert not r_ok["violation_detected"] and r_ok["classification"] == "clean"

    # 5. Duplicate decoded strings (e.g. partial UTF-8 bytes decoding to ' ') must NOT false-classify as stale
    dup_utf8_steps = [
        {"token": " ", "logprob": -0.01, "top_logprobs": [{"token": " ", "logprob": -0.01}, {"token": " ", "logprob": -24.5}, {"token": "x", "logprob": -5.0}]}
        for _ in range(10)
    ]
    r_dup = det_mod.detect_greedy_self_violations([{"mode": "greedy", "logprobs": dup_utf8_steps}])
    assert not r_dup["violation_detected"] and r_dup["stale_count"] == 0


def test_logprob_dna_twin_detector():
    from llmverify import detective as det_mod

    def _make_steps(offset=0.0):
        return [
            {
                "token": f"t{i}",
                "logprob": -0.35 - 0.01 * i + offset,
                "top_logprobs": [
                    {"token": f"t{i}", "logprob": -0.35 - 0.01 * i + offset},
                    {"token": f"a{i}", "logprob": -1.40 - 0.01 * i + offset},
                    {"token": f"b{i}", "logprob": -2.50 - 0.01 * i + offset},
                    {"token": f"c{i}", "logprob": -3.60 - 0.01 * i + offset},
                    {"token": f"d{i}", "logprob": -4.70 - 0.01 * i + offset},
                ],
            }
            for i in range(20)
        ]

    # Twin providers with bit-exact float32 non-saturated top-5 logprobs -> detected!
    # Independent provider with realistic 0.02-nat float drift -> NOT flagged!
    # Same-provider alias (prov_a__fp8 vs prov_a__fast) -> ignored!
    eps = {
        "prov_a__fp8": [{"mode": "greedy", "prompt_idx": 0, "logprobs": _make_steps(0.0)}],
        "prov_a__fast": [{"mode": "greedy", "prompt_idx": 0, "logprobs": _make_steps(0.0)}],
        "prov_b__fp4": [{"mode": "greedy", "prompt_idx": 0, "logprobs": _make_steps(1e-16)}],
        "prov_c__fp8": [{"mode": "greedy", "prompt_idx": 0, "logprobs": _make_steps(0.025)}],
    }
    twins = det_mod.detect_logprob_dna_twins(eps)
    pairs = [{t["endpoint_a"], t["endpoint_b"]} for t in twins]
    assert len(twins) == 2
    assert {"prov_a__fp8", "prov_b__fp4"} in pairs
    assert {"prov_a__fast", "prov_b__fp4"} in pairs
    assert {"prov_a__fp8", "prov_a__fast"} not in pairs
    assert all("prov_c__fp8" not in p for p in pairs)
    assert all(t["nonsat_top5_f32_exact_pct"] == 100.0 for t in twins)


def test_verify_before_act_guard_defaults_and_blocks():
    from types import SimpleNamespace
    from llmverify.guard import VerifyBeforeActGuard

    fake_client = SimpleNamespace(referee=object())
    g = VerifyBeforeActGuard(fake_client)
    assert g.max_action_regret == 0.08
    assert g.max_single_token_regret == 2.0
    assert g.max_action_wgap == 0.15
    assert g.is_high_stakes('<tool_call>{"name":"run_shell","arguments":{"cmd":"pytest"}}</tool_call>')
    assert not g.is_high_stakes("Just explaining how hash tables work.")


def test_http_llama_referee_infer_add_bos_from_tokenize(monkeypatch):
    """When llama-server /props omits add_bos_token (or sets it to None), HttpLlamaReferee.meta
    must probe /tokenize with add_special=True vs False instead of blindly defaulting to bos_id >= 0."""
    from llmverify.engine import HttpLlamaReferee

    # 1. Qwen3.8-style model: bos_token present (<|endoftext|> -> 248044) but add_bos_token is False
    ref_qwen = HttpLlamaReferee("http://127.0.0.1:18089")
    monkeypatch.setattr(ref_qwen, "_get", lambda path: {
        "chat_template": "<|im_start|>user\n",
        "bos_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
        "model_alias": "Qwen3.8-27B-Q8_0",
    })
    qwen_calls = []

    def fake_qwen_post(path, payload):
        qwen_calls.append((path, dict(payload)))
        assert path == "/tokenize"
        if payload.get("parse_special"):
            return {"tokens": [248044] if payload["content"] == "<|endoftext|>" else [248045]}
        # Neither add_special=True nor add_special=False prepends BOS 248044
        return {"tokens": [14990]}

    monkeypatch.setattr(ref_qwen, "_post", fake_qwen_post)
    m_qwen = ref_qwen.meta
    assert m_qwen["bos"] == 248044
    assert m_qwen["eos"] == [248045]
    assert m_qwen["add_bos"] is False
    assert any(p.get("add_special") is True for _, p in qwen_calls)
    assert any(p.get("add_special") is False and p.get("parse_special") is False for _, p in qwen_calls)

    # 2. Llama/Gemma-style model: add_bos_token=None in /props, /tokenize add_special=True prepends bos_id
    ref_llama = HttpLlamaReferee("http://127.0.0.1:18089")
    monkeypatch.setattr(ref_llama, "_get", lambda path: {
        "chat_template": "",
        "add_bos_token": None,
        "bos_token_id": 2,
        "eos_token_id": 1,
        "model_alias": "gemma-3-27b",
    })

    def fake_llama_post(path, payload):
        assert path == "/tokenize"
        return {"tokens": [2, 14990] if payload.get("add_special") else [14990]}

    monkeypatch.setattr(ref_llama, "_post", fake_llama_post)
    m_llama = ref_llama.meta
    assert m_llama["bos"] == 2
    assert m_llama["add_bos"] is True

    # 3. Explicit add_bos_token in /props is respected directly without extra /tokenize probes
    ref_explicit = HttpLlamaReferee("http://127.0.0.1:18089")
    monkeypatch.setattr(ref_explicit, "_get", lambda path: {
        "chat_template": "",
        "add_bos_token": False,
        "bos_token_id": 2,
        "eos_token_id": 1,
        "model_alias": "explicit-false",
    })
    monkeypatch.setattr(ref_explicit, "_post", lambda path, payload: (_ for _ in ()).throw(AssertionError("unexpected POST")))
    assert ref_explicit.meta["add_bos"] is False

    # 4. Graceful fallback when /tokenize probe fails
    ref_err = HttpLlamaReferee("http://127.0.0.1:18089")
    monkeypatch.setattr(ref_err, "_get", lambda path: {
        "chat_template": "",
        "bos_token_id": 248044,
        "eos_token_id": 248045,
        "model_alias": "broken-tokenize",
    })
    monkeypatch.setattr(ref_err, "_post", lambda path, payload: (_ for _ in ()).throw(RuntimeError("HTTP 500")))
    m_err = ref_err.meta
    assert m_err["bos"] == 248044
    assert m_err["add_bos"] is False


def test_http_llama_referee_retries_empty_completion_probs_with_grammar(monkeypatch):
    """When llama-server /completion returns empty completion_probabilities (e.g. greedy next-token
    lands on partial UTF-8 emoji bytes), HttpLlamaReferee.score retries once with grammar='root ::= \"a\"',
    ignore_eos=False, and post_sampling_probs=False to recover exact pre-sampling logprobs."""
    import pytest
    from llmverify.engine import HttpLlamaReferee

    ref = HttpLlamaReferee("http://127.0.0.1:18089")
    ref._meta = {"desc": "Qwen3.8-27B", "chat_template": "<|im_start|>", "add_bos": False, "bos": 248044, "eos": [248045], "n_vocab": 248320}
    seen = []

    def fake_post(path, payload):
        assert path == "/completion"
        seen.append({**payload, "prompt": list(payload["prompt"])})
        # Step 0 (emoji lead token 99999): initial unconstrained call drops completion_probabilities
        if len(payload["prompt"]) == 2 and "grammar" not in payload:
            return {"content": "", "completion_probabilities": []}
        # Step 0 retry with ASCII grammar recovers exact raw pre-sampling top_logprobs
        if len(payload["prompt"]) == 2 and payload.get("grammar") == 'root ::= "a"':
            return {
                "content": "a",
                "completion_probabilities": [{
                    "id": 64,
                    "logprob": -11.2,
                    "top_logprobs": [
                        {"id": 99999, "logprob": -0.04},
                        {"id": 12345, "logprob": -3.25},
                    ],
                }],
            }
        # Step 1 (normal follow-up token 12345): succeeds on first try without grammar
        if len(payload["prompt"]) == 3 and "grammar" not in payload:
            return {
                "content": "!",
                "completion_probabilities": [{
                    "id": 12345,
                    "logprob": -0.15,
                    "top_logprobs": [
                        {"id": 12345, "logprob": -0.15},
                        {"id": 64, "logprob": -2.10},
                    ],
                }],
            }
        raise AssertionError(f"Unexpected payload: {payload}")

    monkeypatch.setattr(ref, "_post", fake_post)
    steps = ref.score([10, 20], [99999, 12345], k=2)
    assert len(steps) == 2
    assert steps[0].top == [(99999, -0.04), (12345, -3.25)]
    assert steps[0].lp == -0.04
    assert steps[1].top == [(12345, -0.15), (64, -2.10)]
    assert steps[1].lp == -0.15

    # Verify exact sequence of 3 POST calls: initial step 0, grammar retry step 0, initial step 1
    assert len(seen) == 3
    assert "grammar" not in seen[0] and seen[0]["ignore_eos"] is True and seen[0]["post_sampling_probs"] is False
    assert seen[1]["grammar"] == 'root ::= "a"'
    assert seen[1]["ignore_eos"] is False
    assert seen[1]["post_sampling_probs"] is False
    assert seen[1]["prompt"] == [10, 20]
    assert seen[2]["prompt"] == [10, 20, 99999]
    assert "grammar" not in seen[2] and seen[2]["ignore_eos"] is True

    # If the grammar retry STILL returns empty completion_probabilities, fail after 1 retry (2 calls total)
    ref_fail = HttpLlamaReferee("http://127.0.0.1:18089")
    ref_fail._meta = dict(ref._meta)
    fail_calls = []
    monkeypatch.setattr(ref_fail, "_post", lambda path, payload: (fail_calls.append(dict(payload)) or {"completion_probabilities": []}))
    with pytest.raises(RuntimeError, match="no completion_probabilities"):
        ref_fail.score([10, 20], [99999], k=2)
    assert len(fail_calls) == 2
    assert "grammar" not in fail_calls[0]
    assert fail_calls[1]["grammar"] == 'root ::= "a"'
    assert fail_calls[1]["ignore_eos"] is False
    assert fail_calls[1]["post_sampling_probs"] is False
