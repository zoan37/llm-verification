"""Tests for Universal 4-Root TEE X-Ray and 24-Vector TEE Verifier Gauntlet."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from llmverify.gauntlet import run_gauntlet
from llmverify.xray import xray_attestation

FIXTURES = Path(__file__).parent / "fixtures"


def test_24_vector_tee_verifier_gauntlet_passes_100_percent():
    report = run_gauntlet(FIXTURES)
    assert report.total_count == 24
    failures = [r for r in report.results if not r.passed]
    assert report.ok, f"Gauntlet failures: {failures}"
    assert report.passed_count == 24
    assert "24/24 vectors passed" in report.summary()


def test_xray_auto_detects_all_4_silicon_roots():
    # 1. Raw Intel TDX v5 binary
    r_tdx = xray_attestation((FIXTURES / "tdx_quote_v5_tdx15.dat").read_bytes())
    assert r_tdx.ok, r_tdx.format_passport()
    assert r_tdx.detected_roots == ["intel_tdx"]

    # 2. Raw Intel TDX DEBUG quote fails closed
    r_dbg = xray_attestation((FIXTURES / "tdx_quote_v4_debug.dat").read_bytes())
    assert not r_dbg.ok
    assert r_dbg.detected_roots == ["intel_tdx"]

    # 3. Raw AWS Nitro COSE_Sign1 binary & JSON wrapper
    nitro_raw = (FIXTURES / "nitro_attestation_live.cbor").read_bytes()
    r_nitro = xray_attestation(nitro_raw)
    assert r_nitro.ok, r_nitro.format_passport()
    assert r_nitro.detected_roots == ["aws_nitro"]

    r_nitro_json = xray_attestation({"attestation_document": base64.b64encode(nitro_raw).decode("ascii")})
    assert r_nitro_json.ok
    assert r_nitro_json.detected_roots == ["aws_nitro"]

    # 4. Dual CPU (TDX) + GPU (NVIDIA Blackwell) combined JSON report
    tdx_hex = (FIXTURES / "tdx_quote_v5_tdx15.dat").read_bytes().hex()
    bw = json.loads((FIXTURES / "live_blackwell_gpu0.json").read_text())
    combined = {
        "intel_quote": tdx_hex,
        "nvidia_payload": {
            "nonce": bw["nonce"],
            "arch": "BLACKWELL",
            "evidence_list": [{"evidence": bw["ev0"]["evidence"], "certificate": bw["ev0"]["certificate"]}],
        },
    }
    r_dual = xray_attestation(combined)
    assert r_dual.ok, r_dual.format_passport()
    assert r_dual.detected_roots == ["intel_tdx", "nvidia_gpu"]
    assert "[PASS] intel_tdx" in r_dual.format_passport()
    assert "[PASS] nvidia_gpu" in r_dual.format_passport()
