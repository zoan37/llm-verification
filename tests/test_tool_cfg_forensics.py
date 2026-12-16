"""Unit tests for Suite 142 generic tool-schema CFG integrity probes & graders."""
from __future__ import annotations

from llmverify.forensics import (
    build_tool_cfg_probe_payloads,
    grade_tool_cfg_probe_responses,
)


def test_build_tool_cfg_probe_payloads_shape():
    p = build_tool_cfg_probe_payloads(include_logprobs=True)
    assert set(p.keys()) == {
        "sibling_oneof_shadow",
        "outer_union_nested_trap",
        "strict_false_extra_key",
        "preflight_auto",
        "preflight_forced",
    }
    assert p["strict_false_extra_key"]["logprobs"] is True
    assert p["strict_false_extra_key"]["tools"][0]["function"]["strict"] is False
    assert p["preflight_auto"]["tool_choice"] == "auto"
    assert p["preflight_forced"]["tool_choice"]["function"]["name"] == "check_val"


def test_grade_tool_cfg_clean_vs_buggy_provider():
    clean = grade_tool_cfg_probe_responses(
        a1_args={"records": [{"id": "rec_1", "label": "Alpha", "score": 0.6, "delta_pos": 12.0, "delta_neg": -8.0}]},
        a2_args={"records": [{"id": "rec_1", "label": "Alpha", "score": 0.6, "delta_pos": 12.0, "delta_neg": -8.0}]},
        strict_false_args={"zzz_extra": 1, "name": "ok"},
        preflight_auto_http=200,
        preflight_forced_http=200,
    )
    assert clean["status"] == "pass"
    assert clean["flags"] == []

    buggy = grade_tool_cfg_probe_responses(
        a1_args={"records": [{"delta_pos": 12.0, "delta_neg": -8.0}]},
        a2_args={"records": [{"id": "rec_1", "status": "archived", "note": "placeholder"}]},
        strict_false_args={"name": "ok"},
        strict_false_saw_extra_in_top_lp=False,
        preflight_auto_http=200,
        preflight_forced_http=400,
    )
    assert buggy["status"] == "cfg_compiler_bug_detected"
    assert buggy["shadow_bug"] is True
    assert buggy["union_trap"] is True
    assert buggy["asymmetric_preflight"] is True
    assert "schema_sibling_oneof_shadow" in buggy["flags"]
    assert "schema_outer_union_trap" in buggy["flags"]
    assert "asymmetric_tool_schema_enforcement" in buggy["flags"]
    assert "strict_false_cfg_logprob_masked" in buggy["flags"]


def test_tool_cfg_schema_integrity_registered_in_probe_catalog():
    from llmverify.suite import CATALOG_BY_ID, probe_tool_cfg_schema_integrity

    assert "tool_cfg_schema_integrity" in CATALOG_BY_ID
    spec = CATALOG_BY_ID["tool_cfg_schema_integrity"]
    assert spec.category == "tools"
    assert spec.requires == ("tools",)
    skip = probe_tool_cfg_schema_integrity("demo/model", "demo/tag", ["temperature"])
    assert skip.status == "SKIP"

