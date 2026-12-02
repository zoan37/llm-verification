"""Tests for Universal 4-Root TEE X-Ray and 24-Vector TEE Verifier Gauntlet."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from llmverify.gauntlet import run_gauntlet
from llmverify.xray import xray_attestation

FIXTURES = Path(__file__).parent / "fixtures"


def test_40_vector_tee_verifier_gauntlet_passes_100_percent():
    report = run_gauntlet(FIXTURES)
    assert report.total_count == 40
    failures = [r for r in report.results if not r.passed]
    assert report.ok, f"Gauntlet failures: {failures}"
    assert report.passed_count == 40
    assert "40/40 vectors passed" in report.summary()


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
    assert gd["passed"] == 40 and gd["total"] == 40

    # `llmverify privacy` CLI PASS vs FAIL exit codes
    res_p_ok = subprocess.run(
        [sys.executable, "-m", "llmverify", "privacy", "--engine", "sglang", "--json", "--", "--disable-radix-cache"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(res_p_ok.stdout)["ok"] is True
    res_p_bad = subprocess.run(
        [sys.executable, "-m", "llmverify", "privacy", "--engine", "vllm", "--json", "--", "--enable-prefix-caching"],
        capture_output=True, text=True,
    )
    assert res_p_bad.returncode == 1
    assert json.loads(res_p_bad.stdout)["ok"] is False

    res_x = subprocess.run(
        [sys.executable, "-m", "llmverify", "xray", str(FIXTURES / "tdx_quote_v5_tdx15.dat"), "--json"],
        capture_output=True, text=True, check=True,
    )
    xd = json.loads(res_x.stdout)
    assert xd["ok"] is True
    assert xd["detected_roots"] == ["intel_tdx"]
    real_mrtd = xd["checks"][0]["measurements"]["mrtd"]

    # Pinning matching --expected-mrtd passes; wrong --expected-mrtd fails closed (exit 1)
    res_mrtd_ok = subprocess.run(
        [sys.executable, "-m", "llmverify", "xray", str(FIXTURES / "tdx_quote_v5_tdx15.dat"), "--expected-mrtd", real_mrtd, "--json"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(res_mrtd_ok.stdout)["ok"] is True
    res_mrtd_bad = subprocess.run(
        [sys.executable, "-m", "llmverify", "xray", str(FIXTURES / "tdx_quote_v5_tdx15.dat"), "--expected-mrtd", "aa" * 48, "--json"],
        capture_output=True, text=True,
    )
    assert res_mrtd_bad.returncode == 1
    assert json.loads(res_mrtd_bad.stdout)["ok"] is False

    # Pinning wrong --expected-pcr0 on live AWS Nitro fails closed (exit 1)
    res_pcr_bad = subprocess.run(
        [sys.executable, "-m", "llmverify", "xray", str(FIXTURES / "nitro_attestation_live.cbor"), "--expected-pcr0", "bb" * 48, "--json"],
        capture_output=True, text=True,
    )
    assert res_pcr_bad.returncode == 1
    assert json.loads(res_pcr_bad.stdout)["ok"] is False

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


def test_xray_and_gauntlet_html_export_and_fresh_nonce_replay_defense(tmp_path: Path):
    import subprocess
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from llmverify.xray import xray_url

    # 1. CLI --html export for both xray and gauntlet
    xray_html = tmp_path / "passport.html"
    gaunt_html = tmp_path / "gauntlet.html"
    subprocess.run(
        [sys.executable, "-m", "llmverify", "xray", str(FIXTURES / "tdx_quote_v5_tdx15.dat"), "--html", str(xray_html)],
        capture_output=True, text=True, check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "llmverify", "gauntlet", "--html", str(gaunt_html)],
        capture_output=True, text=True, check=True,
    )
    xh = xray_html.read_text(encoding="utf-8")
    gh = gaunt_html.read_text(encoding="utf-8")
    assert "Confidential AI Hardware X-Ray Passport" in xh and "HARDWARE VERIFIED" in xh and "intel_tdx" in xh
    assert "40/40 VECTORS PASSED" in gh and "TDX-09" in gh and "NITRO-10" in gh and "SNP-06" in gh and "XROOT-07" in gh

    # 2. Fresh-nonce replay defense over real loopback HTTP server:
    #    Server returns a cached static real TDX v5 quote ignoring ?nonce=<fresh> -> MUST FAIL CLOSED!
    static_tdx_json = json.dumps({"intel_quote": (FIXTURES / "tdx_quote_v5_tdx15.dat").read_bytes().hex()}).encode("utf-8")
    seen_queries: list[str] = []

    class ReplayHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_GET(self):
            seen_queries.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(static_tdx_json)))
            self.end_headers()
            self.wfile.write(static_tdx_json)

    srv = HTTPServer(("127.0.0.1", 0), ReplayHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Without fresh_nonce_param: static real TDX quote passes
        rep_static = xray_url(f"http://127.0.0.1:{port}/v1/attestation/report")
        assert rep_static.ok
        # With fresh_nonce_param="nonce": stale cached quote ignores fresh challenge nonce -> REJECTED!
        rep_fresh = xray_url(f"http://127.0.0.1:{port}/v1/attestation/report", fresh_nonce_param="nonce")
        assert not rep_fresh.ok
        assert any("replay" in e.lower() for e in rep_fresh.errors)
        assert any("?nonce=" in q for q in seen_queries)
    finally:
        srv.shutdown()
        srv.server_close()


def test_xray_verifies_tesseract_node_public_binding():
    """Verify `xray_attestation` unwraps Tesseract node_public JSON and enforces report_data & privacy_policy."""
    tdx_bytes = (FIXTURES / "tdx_quote_v5_tdx15.dat").read_bytes()
    # A genuine TDX v5 quote whose report_data does NOT bind this fake node address/enc_pubkey MUST fail closed!
    spoof_node = {
        "node_id": "node_spoof",
        "address": "0x" + "11" * 20,
        "enc_pubkey": base64.b64encode(b"\x22" * 32).decode("ascii"),
        "models": [{"model_sha256": "33" * 32}],
        "tee_attestation": {
            "intel_quote": tdx_bytes.hex(),
            "privacy_policy": {"engine": "llama-server", "argv": ["--log-disable"], "cache_prompt": False},
        },
    }
    rep = xray_attestation(spoof_node)
    assert not rep.ok
    assert rep.detected_roots == ["intel_tdx"]
    assert any("REPORT_DATA" in e or "report_data" in e for c in rep.checks for e in c.errors)

    # Leaky privacy_policy inside Tesseract node_public also caught
    spoof_node["tee_attestation"]["privacy_policy"] = {"engine": "llama-server", "argv": [], "cache_prompt": True}
    rep_leak = xray_attestation(spoof_node)
    assert not rep_leak.ok
    assert any("privacy_policy" in e for e in rep_leak.errors)

    # Genuine live AWS Nitro doc inside Tesseract node_public with unbound enc_pubkey MUST fail closed (user_data check)
    nitro_raw = (FIXTURES / "nitro_attestation_live.cbor").read_bytes()
    spoof_nitro = {
        "node_id": "node_nitro_spoof",
        "address": "0x" + "11" * 20,
        "enc_pubkey": base64.b64encode(b"\x55" * 32).decode("ascii"),
        "models": [{"model_sha256": "33" * 32}],
        "tee_attestation": {
            "attestation_document": base64.b64encode(nitro_raw).decode("ascii"),
            "privacy_policy": {"engine": "llama-server", "argv": ["--log-disable"], "cache_prompt": False},
        },
    }
    rep_nitro_spoof = xray_attestation(spoof_nitro)
    assert not rep_nitro_spoof.ok
    assert rep_nitro_spoof.detected_roots == ["aws_nitro"]
    assert any("user_data" in e for c in rep_nitro_spoof.checks for e in c.errors)

    # Tesseract SEV-SNP bundle missing certs_pem fails closed
    import struct as _struct
    raw_snp = bytearray(1184)
    _struct.pack_into("<I", raw_snp, 0x00, 2)
    _struct.pack_into("<Q", raw_snp, 0x08, (1 << 17))
    _struct.pack_into("<I", raw_snp, 0x34, 1)
    rep_snp_nocerts = xray_attestation({"sev_snp_report_b64": base64.b64encode(bytes(raw_snp)).decode("ascii"), "certs_pem": []})
    assert not rep_snp_nocerts.ok
    assert rep_snp_nocerts.detected_roots == ["amd_sev_snp"]
    assert any("certs_pem" in e for c in rep_snp_nocerts.checks for e in c.errors)
