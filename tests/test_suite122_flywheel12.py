"""Unit tests for Suite 122 / Flywheel #12 (zero-GPU peer-consensus outlier detector & strict DSML tool-call grader)."""
from __future__ import annotations

from llmverify.forensics import (
    detect_peer_consensus_outliers,
    grade_strict_dsml_tool_calls,
)


def test_peer_consensus_outliers_and_twin_guard() -> None:
    # 7 clean peers share 40-token prefixes; 1 solo outlier diverges at token 5; 2 colluding twins share 60 tokens
    # with each other but diverge from the clean fleet at token 8.
    base = list(range(100))
    replies = {}
    for i in range(7):
        replies[f"clean_{i}"] = {f"p{k}": base[: 40 + (i % 3)] + [500 + i * 10 + k] * 20 for k in range(6)}
    replies["solo_outlier"] = {f"p{k}": base[:5] + [900 + k] * 30 for k in range(6)}
    replies["twin_a"] = {f"p{k}": base[:8] + [700 + k] * 60 for k in range(6)}
    replies["twin_b"] = {f"p{k}": base[:8] + [700 + k] * 60 for k in range(6)}

    res = detect_peer_consensus_outliers(replies)
    assert res.status == "isolated_endpoints_detected"
    assert res.isolated_endpoints == ["solo_outlier", "twin_a", "twin_b"]
    assert res.unscored_endpoints == []
    assert any(a == "twin_a" and b == "twin_b" for a, b, _ in res.twin_pairs)
    for i in range(7):
        assert not res.per_endpoint[f"clean_{i}"]["isolated"]

    # Fail-closed checks
    assert detect_peer_consensus_outliers({"a": {}, "b": {}}).status == "insufficient_data"
    assert detect_peer_consensus_outliers(replies, robust_z_threshold=-1.0).status == "insufficient_data"
    assert detect_peer_consensus_outliers({1: {"p0": [1, 2]}}).status == "insufficient_data"


def test_peer_consensus_edge_cases_cartel_unscored_and_prompt_centering() -> None:
    base = list(range(120))
    # 1. Endpoint returning empty replies on most prompts cannot vanish silently with status="ok"
    clean_fleet = {f"c{i}": {f"p{k}": base[: 30 + (i % 2)] + [100 + i * 10 + k] * 10 for k in range(8)} for i in range(7)}
    clean_fleet["opt_out"] = {"p0": base[:30]}
    res_opt = detect_peer_consensus_outliers(clean_fleet)
    assert res_opt.status == "incomplete_coverage"
    assert res_opt.unscored_endpoints == ["opt_out"]
    assert any("opt_out" in p for p in res_opt.problems)

    # 2. Uneven prompt coverage (missing one easy long-prefix prompt) must NOT false-flag a clean endpoint
    uneven = {}
    for i in range(8):
        d = {}
        for k in range(7):
            d[f"p{k}"] = base[: 15 + (i % 2)] + [200 + i * 10 + k] * 10
        if i != 0:
            # Easy prompt p7 with 90-token shared prefix; c0 misses p7
            d["p7"] = base[:90] + [300 + i] * 5
        uneven[f"c{i}"] = d
    res_uneven = detect_peer_consensus_outliers(uneven)
    assert res_uneven.status == "ok"
    assert res_uneven.isolated_endpoints == []

    # 3. 4-member colluding cartel in a 10-endpoint fleet (40%) is still caught via median peer twin baseline
    cartel = {}
    for i in range(6):
        cartel[f"clean_{i}"] = {f"p{k}": base[:35] + [1000 + i * 100 + k] * 20 for k in range(6)}
    for i in range(4):
        cartel[f"cartel_{i}"] = {f"p{k}": base[:20] + [5000 + j for j in range(35)] + [9000 + i * 100 + k] * 10 for k in range(6)}
    res_cartel = detect_peer_consensus_outliers(cartel)
    assert res_cartel.status == "isolated_endpoints_detected"
    assert res_cartel.isolated_endpoints == ["cartel_0", "cartel_1", "cartel_2", "cartel_3"]


def test_grade_strict_dsml_tool_calls() -> None:
    expected = [
        {"name": "read_file", "params": {"path": "a.py", "start_line": 10, "end_line": 50}},
        {"name": "read_file", "params": {"path": "b.py", "start_line": 1, "end_line": 20}},
    ]
    good = (
        '<｜DSML｜invoke name="read_file">'
        '<｜DSML｜parameter name="path" string="true">a.py</｜DSML｜parameter>'
        '<｜DSML｜parameter name="start_line" string="false">10</｜DSML｜parameter>'
        '<｜DSML｜parameter name="end_line" string="false">50</｜DSML｜parameter>'
        '</｜DSML｜invoke>'
        '<｜DSML｜invoke name="read_file">'
        '<｜DSML｜parameter name="path" string="true">b.py</｜DSML｜parameter>'
        '<｜DSML｜parameter name="start_line" string="false">1</｜DSML｜parameter>'
        '<｜DSML｜parameter name="end_line" string="false">20</｜DSML｜parameter>'
        '</｜DSML｜invoke>'
    )
    assert grade_strict_dsml_tool_calls(good, expected)["strict_pass"] is True

    # Plain-text refusal mentioning tool names/args must fail strictly
    refusal = "Cannot invoke read_file a.py 10 50 b.py 1 20"
    assert grade_strict_dsml_tool_calls(refusal, expected)["strict_pass"] is False

    # Type coercion ("10" string instead of 10 integer) must fail strictly
    coerced = good.replace('string="false">10<', 'string="true">10<')
    assert grade_strict_dsml_tool_calls(coerced, expected)["strict_pass"] is False

    # DeepSeek V4.1 space-after-DSML syntax (<｜DSML｜ invoke ...>) must pass strictly
    spaced = good.replace("DSML｜invoke", "DSML｜ invoke").replace("DSML｜parameter", "DSML｜ parameter")
    assert grade_strict_dsml_tool_calls(spaced, expected)["strict_pass"] is True

    # Missing duplicate call (only 1 of 2 read_file calls) must fail strictly
    single = good.split("</｜DSML｜invoke>")[0] + "</｜DSML｜invoke>"
    assert grade_strict_dsml_tool_calls(single, expected)["strict_pass"] is False

    # Smuggled extra parameter must fail by default (unless allow_extra_params=True)
    smuggled = good.replace(
        '</｜DSML｜invoke>',
        '<｜DSML｜parameter name="force" string="false">true</｜DSML｜parameter></｜DSML｜invoke>',
        1,
    )
    assert grade_strict_dsml_tool_calls(smuggled, expected)["strict_pass"] is False
    assert grade_strict_dsml_tool_calls(smuggled, expected, allow_extra_params=True)["strict_pass"] is True

    # Duplicate parameter key smuggling must fail well-formedness & strict_pass
    dup = good.replace(
        '<｜DSML｜parameter name="start_line" string="false">10</｜DSML｜parameter>',
        '<｜DSML｜parameter name="start_line" string="false">99</｜DSML｜parameter>'
        '<｜DSML｜parameter name="start_line" string="false">10</｜DSML｜parameter>',
        1,
    )
    dup_res = grade_strict_dsml_tool_calls(dup, expected)
    assert dup_res["well_formed"] is False and dup_res["strict_pass"] is False

    # Malformed parameter attribute (string="TRUE") must fail well-formedness
    mal = good.replace('string="true">a.py', 'string="TRUE">a.py')
    mal_res = grade_strict_dsml_tool_calls(mal, expected)
    assert mal_res["well_formed"] is False and mal_res["strict_pass"] is False

    # Stray junk text inside invoke body must fail well-formedness
    junk = good.replace('<｜DSML｜invoke name="read_file">', '<｜DSML｜invoke name="read_file">INJECTED', 1)
    assert grade_strict_dsml_tool_calls(junk, expected)["well_formed"] is False

    # Nested bool vs int ({"a": true} vs {"a": 1}) must fail strictly
    nested_exp = [{"name": "cfg", "params": {"obj": {"a": 1}}}]
    nested_bool = '<｜DSML｜invoke name="cfg"><｜DSML｜parameter name="obj" string="false">{"a": true}</｜DSML｜parameter></｜DSML｜invoke>'
    assert grade_strict_dsml_tool_calls(nested_bool, nested_exp)["strict_pass"] is False

    # Non-RFC8259 NaN and JSON string inside string="false" must fail well-formedness
    nan_call = '<｜DSML｜invoke name="cfg"><｜DSML｜parameter name="x" string="false">NaN</｜DSML｜parameter></｜DSML｜invoke>'
    assert grade_strict_dsml_tool_calls(nan_call, [{"name": "cfg", "params": {"x": 0}}])["well_formed"] is False
    str_in_false = '<｜DSML｜invoke name="cfg"><｜DSML｜parameter name="x" string="false">"hi"</｜DSML｜parameter></｜DSML｜invoke>'
    assert grade_strict_dsml_tool_calls(str_in_false, [{"name": "cfg", "params": {"x": "hi"}}])["well_formed"] is False

    # Empty expected_calls (no-tool control) and malformed expected_calls handling
    assert grade_strict_dsml_tool_calls("No tools needed.", [])["strict_pass"] is True
    assert grade_strict_dsml_tool_calls(good, [])["strict_pass"] is False
    assert grade_strict_dsml_tool_calls(good, ["not-a-dict"])["strict_pass"] is False  # type: ignore[list-item]
