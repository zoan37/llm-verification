"""Unit tests for Suite 150 Zero-Logprob Bifurcation Canaries (`llmverify.forensics`)."""
from __future__ import annotations

from llmverify.forensics import mine_bifurcation_canaries, score_blackbox_bifurcation


def test_mine_bifurcation_canaries_margin_sorting_and_spacing():
    tops = [
        [(10, -0.02), (11, -4.50)],  # margin 4.48 -> ignored
        [(20, -0.68), (21, -0.78)],  # margin 0.10
        [(30, -0.69), (31, -0.71)],  # margin 0.02 -> thinnest! picked #1
        [(40, -0.65), (41, -0.70)],  # margin 0.05, spacing 1 from idx 2 -> deduplicated
        [(50, -0.60), (51, -0.72)],  # margin 0.12, spacing 2 from idx 2 -> deduplicated
        [(60, -0.62), (61, -0.70)],  # margin 0.08, spacing 3 from idx 2 -> picked #2
        [(70, -0.01)],               # len < 2 -> safely skipped
    ]
    canaries = mine_bifurcation_canaries(
        [1, 2],
        [10, 20, 30, 40, 50, 60, 70],
        tops,
        margin_threshold=0.25,
        min_spacing=3,
        max_canaries=4,
        source_tag="unit",
    )
    assert len(canaries) == 2
    assert canaries[0]["step_index"] == 2
    assert canaries[0]["margin_nats"] == 0.02
    assert canaries[0]["prefix_ids"] == [1, 2, 10, 20]
    assert canaries[0]["source"] == "unit@2"
    assert canaries[1]["step_index"] == 5
    assert canaries[1]["margin_nats"] == 0.08
    assert canaries[1]["prefix_ids"] == [1, 2, 10, 20, 30, 40, 50]


def test_score_blackbox_bifurcation_honest_vs_flipped():
    ref_tops = [
        [(20, -0.68), (21, -0.70), (22, -4.0)],
        [(30, -0.10), (31, -3.50), (32, -5.0)],
    ]
    hon = score_blackbox_bifurcation([20, 30], ref_tops)
    assert hon["n_tokens"] == 2
    assert not hon["step0_flip"]
    assert hon["flips"] == 0
    assert hon["disagree_rate"] == 0.0
    assert hon["mean_regret"] == 0.0

    flip_near = score_blackbox_bifurcation([21, 30], ref_tops)
    assert flip_near["step0_flip"]
    assert flip_near["flips"] == 1
    assert flip_near["disagree_rate"] == 0.5
    assert abs(flip_near["mean_regret"] - 0.01) < 1e-6

    flip_oob = score_blackbox_bifurcation([999, 30], ref_tops)
    assert flip_oob["step0_flip"]
    assert flip_oob["peak_regret"] > 3.5
