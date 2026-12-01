"""Tests for Universal 4-Root TEE X-Ray and 24-Vector TEE Verifier Gauntlet."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from llmverify.gauntlet import run_gauntlet
from llmverify.xray import xray_attestation

FIXTURES = Path(__file__).parent / "fixtures"


def test_28_vector_tee_verifier_gauntlet_passes_100_percent():
    report = run_gauntlet(FIXTURES)
    assert report.total_count == 28
    failures = [r for r in report.results if not r.passed]
    assert report.ok, f"Gauntlet failures: {failures}"
    assert report.passed_count == 28
    assert "28/28 vectors passed" in report.summary()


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
    # Unbound CPU+GPU fixture triggers GPU-splice warning and fails when require_gpu_binding=True
    assert r_dual.gpu_cpu_bound is False
    assert any("GPU-splice" in w for w in r_dual.warnings)
    r_strict = xray_attestation(combined, require_gpu_binding=True)
    assert not r_strict.ok
    assert any("GPU-splice" in e for e in r_strict.errors)


def test_cli_xray_and_gauntlet_json_roundtrip():
    import subprocess
    import sys

    res_g = subprocess.run(
        [sys.executable, "-m", "llmverify", "gauntlet", "--json"],
        capture_output=True, text=True, check=True,
    )
    gd = json.loads(res_g.stdout)
    assert gd["ok"] is True
    assert gd["passed"] == 28 and gd["total"] == 28

    res_x = subprocess.run(
        [sys.executable, "-m", "llmverify", "xray", str(FIXTURES / "tdx_quote_v5_tdx15.dat"), "--json"],
        capture_output=True, text=True, check=True,
    )
    xd = json.loads(res_x.stdout)
    assert xd["ok"] is True
    assert xd["detected_roots"] == ["intel_tdx"]

    # Debug TDX quote returns exit code 1
    res_dbg = subprocess.run(
        [sys.executable, "-m", "llmverify", "xray", str(FIXTURES / "tdx_quote_v4_debug.dat"), "--json"],
        capture_output=True, text=True,
    )
    assert res_dbg.returncode == 1
    assert json.loads(res_dbg.stdout)["ok"] is False


def test_engine_privacy_config_and_kv_forensics():
    from llmverify.forensics import (
        check_engine_privacy_config,
        check_kv_block_granularity,
        derive_e2ee_cache_salt,
    )

    # 1. llama-server clean vs leaky
    assert check_engine_privacy_config("llama-server", ["--log-disable"], cache_prompt=False).ok
    bad_llama = check_engine_privacy_config("llama-server", ["--verbose-prompt"], cache_prompt=True)
    assert not bad_llama.ok
    assert bad_llama.log_leak_risks and bad_llama.kv_bleed_risks

    # 2. vLLM clean vs leaky
    assert check_engine_privacy_config("vllm", ["--disable-log-requests"]).ok
    assert not check_engine_privacy_config("vllm", ["--enable-prefix-caching"]).ok

    # 3. SGLang clean vs radix/log leak
    assert check_engine_privacy_config("sglang", ["--disable-radix-cache"]).ok
    bad_sg = check_engine_privacy_config("sglang", ["--log-requests"])
    assert not bad_sg.ok and bad_sg.log_leak_risks and bad_sg.kv_bleed_risks

    # 4. Ollama clean vs OLLAMA_DEBUG=1
    assert check_engine_privacy_config("ollama", env={"GIN_MODE": "release", "OLLAMA_DEBUG": "0"}).ok
    assert not check_engine_privacy_config("ollama", env={"OLLAMA_DEBUG": "1"}).ok

    # 5. E2EE cache salt & 1-token RadixAttention granularity
    s1 = derive_e2ee_cache_salt(tenant_id="alice", session_id="s1", node_epoch_secret=b"k" * 32)
    s2 = derive_e2ee_cache_salt(tenant_id="bob", session_id="s1", node_epoch_secret=b"k" * 32)
    assert len(s1) == 64 and s1 != s2
    rad = check_kv_block_granularity(step_cached_tokens=[512, 513], step_deltas=[1])
    assert not rad.ok and rad.risk == "CRITICAL_1TOK_RADIX"
    blk = check_kv_block_granularity(step_cached_tokens=[512, 576], step_deltas=[64])
    assert blk.ok and blk.granularity_tokens == 64
