"""Tests for referee-free multi-provider consensus, shared-backend forensics & drift diff."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

from llmverify.consensus import (
    EPISTEMIC_CAVEAT_ANCHORED,
    EPISTEMIC_CAVEAT_REFEREE_FREE,
    analyze_provider_consensus,
    diff_eval_reports,
)
from llmverify.html_report import render_consensus_html


def _make_recs(
    texts: list[str],
    *,
    quant: str = "fp8",
    lat: float = 1.5,
    repeat_texts: list[str] | None = None,
    sample_texts: list[str] | None = None,
    bad_logprobs: bool = False,
) -> list[dict]:
    recs = []
    for i, t in enumerate(texts):
        rec = {
            "mode": "greedy",
            "prompt_idx": i,
            "content": t,
            "quantization": quant,
            "latency_s": lat,
        }
        if bad_logprobs:
            rec["logprobs"] = [
                {
                    "token": "hello",
                    "logprob": -0.05,
                    "top_logprobs": [{"token": "hello", "logprob": -4.5}, {"token": "world", "logprob": -0.1}],
                }
                for _ in range(10)
            ]
        recs.append(rec)
    if repeat_texts is not None:
        for i, t in enumerate(repeat_texts):
            recs.append({"mode": "repeat", "prompt_idx": i, "content": t, "quantization": quant, "latency_s": lat})
    if sample_texts is not None:
        for i, t in enumerate(sample_texts):
            recs.append({"mode": "sample", "prompt_idx": i, "content": t, "quantization": quant, "latency_s": lat})
    return recs


def _honest_texts(suffix: str, n: int = 10) -> list[str]:
    return [
        f"Prompt {i}: The quick brown fox jumps cleanly over the lazy dog in a deterministic sequence of tokens "
        f"that stays aligned for over one hundred and forty characters before diverging slightly at {suffix} #{i}."
        for i in range(n)
    ]


def test_consensus_catches_single_outlier_and_shared_backend():
    raw = {
        "prov_a__fp8": _make_recs(_honest_texts("A")),
        "prov_b__fp8": _make_recs(_honest_texts("B")),
        "prov_c__fp8": _make_recs(_honest_texts("C")),
        # prov_d and prov_e are distinct provider names returning 100% byte-identical text -> shared backend!
        "prov_d__fp8": _make_recs(_honest_texts("SHARED_XYZ")),
        "prov_e__bf16": _make_recs(_honest_texts("SHARED_XYZ")),
        # Same provider family alias must NOT be flagged as cross-provider hidden backend
        "prov_a__fp8__us": _make_recs(_honest_texts("A")),
        # Rogue / wrong-weights endpoint diverges immediately at char 0
        "rogue__fp8": _make_recs([f"Completely different unrelated prose for prompt {i} " + ("x" * 200) for i in range(10)]),
    }
    rep = analyze_provider_consensus(raw, model="test/big-model-700b")
    assert rep.epistemic_mode == "referee_free_peer_consensus"
    assert "CANNOT rule out universal degradation" in rep.epistemic_caveat
    assert rep.endpoints["rogue__fp8"].verdict == "CONSENSUS_OUTLIER"
    assert rep.endpoints["prov_a__fp8"].verdict == "CONSENSUS_CLEAN"
    assert rep.endpoints["prov_b__fp8"].verdict == "CONSENSUS_CLEAN"

    pairs = {(s.endpoint_a, s.endpoint_b) for s in rep.shared_backends}
    assert ("prov_d__fp8", "prov_e__bf16") in pairs
    assert ("prov_a__fp8", "prov_a__fp8__us") not in pairs


def test_universal_degradation_carries_explicit_epistemic_caveat():
    # If ALL 4 providers serve the exact same degraded copy, peer consensus cannot detect it —
    # and the report MUST explicitly surface the epistemic caveat instead of overclaiming honesty!
    degraded = [f"Uniformly degraded 2-bit text for prompt {i}: " + ("blah " * 45) for i in range(8)]
    raw = {f"p{k}": _make_recs(degraded) for k in range(4)}
    rep = analyze_provider_consensus(raw, model="test/universally-degraded")
    assert all(e.verdict == "CONSENSUS_CLEAN" for e in rep.endpoints.values())
    assert rep.epistemic_caveat == EPISTEMIC_CAVEAT_REFEREE_FREE
    assert "CANNOT rule out universal degradation" in rep.summary()


def test_reference_free_invariants_fire_even_without_peer_divergence():
    base = _honest_texts("X", n=8)
    raw = {
        "clean_a": _make_recs(base),
        "clean_b": _make_recs(_honest_texts("Y", n=8)),
        "clean_c": _make_recs(_honest_texts("Z", n=8)),
        # Broken logprob alignment
        "bad_lp": _make_recs(base, bad_logprobs=True),
        # Non-deterministic at T=0 (repeat replies diverge immediately at char 0)
        "nondet_t0": _make_recs(base, repeat_texts=[f"Totally random repeat {i} " + ("q" * 180) for i in range(8)]),
        # Suspected response caching / stuck T=0 (all T=1 samples verbatim equal to T=0)
        "cached_t1": _make_recs(base, sample_texts=base),
        # Latency stalls (>= 20s)
        "stalling": _make_recs(base, lat=28.5),
    }
    rep = analyze_provider_consensus(raw, model="test/invariants")
    assert rep.endpoints["bad_lp"].verdict == "INVARIANT_FAIL"
    assert any("logprob alignment" in f for f in rep.endpoints["bad_lp"].invariant_flags)

    assert rep.endpoints["nondet_t0"].verdict == "INVARIANT_FAIL"
    assert any("non-deterministic at T=0" in f for f in rep.endpoints["nondet_t0"].invariant_flags)

    assert rep.endpoints["cached_t1"].verdict == "INVARIANT_FAIL"
    assert any("response caching" in f for f in rep.endpoints["cached_t1"].invariant_flags)

    assert rep.endpoints["stalling"].verdict == "DEGRADED_OR_STALLING"
    assert any("latency stalls" in f for f in rep.endpoints["stalling"].invariant_flags)


def test_anchor_mode_and_drift_diff_and_html_and_cli(tmp_path: Path):
    raw_dir = tmp_path / "test__model"
    raw_dir.mkdir()
    datasets = {
        "official": _make_recs(_honest_texts("O", n=8)),
        "mirror": _make_recs(_honest_texts("M", n=8)),
        "peer3": _make_recs(_honest_texts("P", n=8)),
        "shady": _make_recs([f"Wrong model answer {i} " + ("z" * 190) for i in range(8)]),
    }
    for tag, recs in datasets.items():
        with gzip.open(raw_dir / f"{tag}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    rep1 = analyze_provider_consensus(datasets, model="test/model", anchor="official")
    assert rep1.epistemic_mode == "anchor_relative"
    assert rep1.epistemic_caveat == EPISTEMIC_CAVEAT_ANCHORED
    assert rep1.endpoints["shady"].verdict == "CONSENSUS_OUTLIER"

    # Simulate a later run where 'shady' got fixed, 'mirror' regressed, and 'newbie' appeared
    old_json = tmp_path / "old.json"
    new_json = tmp_path / "new.json"
    html_out = tmp_path / "scorecard.html"
    old_json.write_text(json.dumps(rep1.to_dict()), encoding="utf-8")

    # Run CLI eval-model --raw-dir --out --html
    proc = subprocess.run(
        [
            sys.executable, "-m", "llmverify", "eval-model",
            "--raw-dir", str(raw_dir),
            "--anchor", "official",
            "--out", str(new_json),
            "--html", str(html_out),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out_d = json.loads(proc.stdout)
    assert out_d["schema"] == "llmverify-consensus-v1"
    assert out_d["endpoints"]["shady"]["verdict"] == "CONSENSUS_OUTLIER"
    html_text = html_out.read_text(encoding="utf-8")
    assert "Multi-Provider Consensus Scorecard" in html_text
    assert "Epistemic Scope:" in html_text
    assert "CONSENSUS_OUTLIER" in html_text

    # Mutate new_json to test diff_eval_reports & CLI `llmverify diff`
    mutated = json.loads(new_json.read_text(encoding="utf-8"))
    mutated["endpoints"]["shady"]["verdict"] = "CONSENSUS_CLEAN"
    mutated["endpoints"]["shady"]["median_peer_agreement"] = 0.85
    mutated["endpoints"]["mirror"]["verdict"] = "CONSENSUS_OUTLIER"
    mutated["endpoints"]["mirror"]["median_peer_agreement"] = 0.05
    mutated["endpoints"]["newbie"] = {"tag": "newbie", "verdict": "CONSENSUS_CLEAN", "median_peer_agreement": 0.9}
    del mutated["endpoints"]["peer3"]
    mut_path = tmp_path / "mutated.json"
    mut_path.write_text(json.dumps(mutated), encoding="utf-8")

    diff = diff_eval_reports(old_json, mut_path)
    assert diff["has_changes"] is True
    assert diff["added_endpoints"] == ["newbie"]
    assert diff["removed_endpoints"] == ["peer3"]
    assert any("mirror" in r for r in diff["regressions"])
    assert any("shady" in imp for imp in diff["improvements"])
    assert "Drift Diff vs" in render_consensus_html(rep1, diff=diff)

    diff_proc = subprocess.run(
        [sys.executable, "-m", "llmverify", "diff", str(old_json), str(mut_path), "--fail-on-regression", "--json"],
        capture_output=True,
        text=True,
    )
    assert diff_proc.returncode == 1
    assert json.loads(diff_proc.stdout)["regressions"]
