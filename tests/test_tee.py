"""End-to-end tests for llmverify.tee (E2EE + AMD SEV-SNP / Intel TDX attestation + receipt binding)."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import urllib.request

import pytest

from llmverify.provider import VerifiableProvider
from llmverify.sampling import SamplingSpec
from llmverify.tee import (
    SNP_REPORT_MIN_LEN,
    TDX_QUOTE_V4_MIN_LEN,
    EnclaveIdentity,
    TeeEnclaveServer,
    TeeVerifyingClient,
    open_request,
    parse_sev_snp_report,
    parse_tdx_quote,
    seal_request,
    verify_attestation_document,
)
from llmverify.toy import ToyLM


def _build_synthetic_snp_report(report_data: bytes, measurement: bytes, *, debug: bool = False) -> bytes:
    buf = bytearray(SNP_REPORT_MIN_LEN)
    struct.pack_into("<II", buf, 0x00, 2, 1)  # version=2, guest_svn=1
    policy = (1 << 19) if debug else 0x30000
    struct.pack_into("<Q", buf, 0x08, policy)
    struct.pack_into("<I", buf, 0x34, 1)  # ECDSA P-384 with SHA-384
    buf[0x50:0x90] = report_data
    buf[0x90:0xC0] = measurement
    return bytes(buf)


def _build_synthetic_tdx_quote_v4(
    report_data: bytes,
    mrtd: bytes,
    rtmr3: bytes,
    *,
    debug: bool = False,
) -> bytes:
    buf = bytearray(TDX_QUOTE_V4_MIN_LEN + 64)
    # 48B Quote Header: version=4, att_key_type=2 (ECDSA-256), tee_type=0x81 (TDX)
    struct.pack_into("<HHI", buf, 0, 4, 2, 0x00000081)
    body = 48
    if debug:
        buf[body + 0x78] = 0x01
    buf[body + 0x88 : body + 0xB8] = mrtd
    buf[body + 0x1D8 : body + 0x208] = rtmr3
    buf[body + 0x208 : body + 0x248] = report_data
    return bytes(buf)


def test_fail_closed_without_hardware_tee():
    model_sha = hashlib.sha256(b"toy-weights-v1").hexdigest()
    with pytest.raises(RuntimeError, match="Refusing to boot silently"):
        EnclaveIdentity({"name": "toy-lm"}, model_sha, allow_unattested_dev=False)


def test_client_rejects_unattested_dev_by_default():
    model_sha = hashlib.sha256(b"toy-weights-v1").hexdigest()
    ident = EnclaveIdentity({"name": "toy-lm"}, model_sha, allow_unattested_dev=True)
    doc = ident.attestation_document()
    res = verify_attestation_document(doc, expected_model_sha256=model_sha, allow_unattested_dev=False)
    assert not res.ok
    assert any("NOT hardware attested" in p for p in res.problems)

    res_dev = verify_attestation_document(doc, expected_model_sha256=model_sha, allow_unattested_dev=True)
    assert res_dev.ok
    assert not res_dev.hardware_attested


def test_sev_snp_end_to_end_e2ee_and_quote_bound_receipt():
    model = ToyLM(weights_seed=7)
    model_sha = hashlib.sha256(b"toy-lm-seed-7").hexdigest()
    expected_meas = bytes.fromhex("ab" * 48)

    def snp_quote_provider(rd: bytes):
        return ("sev-snp", _build_synthetic_snp_report(rd, expected_meas, debug=False), b"vcek-cert")

    ident = EnclaveIdentity({"name": "toy-lm", "sha256": model_sha}, model_sha, quote_provider=snp_quote_provider)
    provider = VerifiableProvider(model, ident.signer, {"name": "toy-lm", "sha256": model_sha})
    srv = TeeEnclaveServer(provider, ident).start_background()
    try:
        client = TeeVerifyingClient(
            srv.base_url,
            expected_model_sha256=model_sha,
            expected_snp_measurement_hex=expected_meas.hex(),
        )
        out = client.chat_completion(
            prompt_ids=[3, 5, 7, 11],
            spec=SamplingSpec(mode="gumbel", temperature=0.7, top_k=20, seed=123),
            max_tokens=16,
        )
        assert out["attestation"].ok
        assert out["attestation"].hardware_attested
        assert out["attestation"].tee_type == "sev-snp"
        assert out["receipt_check"].ok
        assert out["receipt"].provider_key == ident.signer.public_hex
        assert len(out["trace"].tokens) >= 1
    finally:
        srv.close()


def test_tdx_quote_parser_and_tamper_rejections():
    model_sha = hashlib.sha256(b"qwen3-4b-q4").hexdigest()
    mrtd = bytes.fromhex("26" * 48)
    rtmr3 = bytes.fromhex("9f" * 48)

    def tdx_quote_provider(rd: bytes):
        return ("intel-tdx", _build_synthetic_tdx_quote_v4(rd, mrtd, rtmr3, debug=False), b"pck-chain")

    ident = EnclaveIdentity({"name": "qwen3-4b"}, model_sha, quote_provider=tdx_quote_provider)
    doc = ident.attestation_document()

    # Valid verification passes
    ok = verify_attestation_document(
        doc,
        expected_model_sha256=model_sha,
        expected_tdx_mrtd_hex=mrtd.hex(),
        expected_tdx_rtmr3_hex=rtmr3.hex(),
    )
    assert ok.ok

    # 1. Tampered RTMR3 (e.g. modified container/image) fails
    bad_rtmr = verify_attestation_document(doc, expected_tdx_rtmr3_hex=("00" * 48))
    assert not bad_rtmr.ok and any("RTMR3 mismatch" in p for p in bad_rtmr.problems)

    # 2. DEBUG=1 enclave fails
    dbg_quote = _build_synthetic_tdx_quote_v4(ident.report_data, mrtd, rtmr3, debug=True)
    doc_dbg = dict(doc, quote_b64=base64.b64encode(dbg_quote).decode("ascii"))
    bad_dbg = verify_attestation_document(doc_dbg)
    assert not bad_dbg.ok and any("DEBUG bit enabled" in p for p in bad_dbg.problems)

    # 3. MITM key swap (proxy replaces hpke_pub without valid quote) fails
    doc_mitm = dict(doc, hpke_pub_hex=("ff" * 32))
    bad_mitm = verify_attestation_document(doc_mitm)
    assert not bad_mitm.ok and any("report_data" in p for p in bad_mitm.problems)

    # 4. Enabling prefix_caching in policy fails (KV-bleed guard)
    bad_pol = dict(doc["policy"], prefix_caching=True)
    doc_kv = dict(doc, policy=bad_pol)
    bad_kv = verify_attestation_document(doc_kv)
    assert not bad_kv.ok and any("prefix_caching" in p for p in bad_kv.problems)


def test_proxy_cannot_read_plaintext_or_redirect_ciphertext():
    model_sha = hashlib.sha256(b"weights").hexdigest()
    e1 = EnclaveIdentity({"name": "m"}, model_sha, allow_unattested_dev=True)
    e2 = EnclaveIdentity({"name": "m"}, model_sha, allow_unattested_dev=True)

    secret_prompt = {"prompt_ids": [1, 2, 3], "secret_note": "ACME-MERGER-CONFIDENTIAL"}
    envelope, _, _ = seal_request(secret_prompt, e1.hpke_pub, e1.report_data)

    # Wire JSON contains zero plaintext leakage
    wire = json.dumps(envelope)
    assert "ACME-MERGER-CONFIDENTIAL" not in wire

    # Legitimate enclave e1 decrypts cleanly
    pt, _, _ = open_request(envelope, e1.hpke_priv, e1.hpke_pub, e1.report_data)
    assert pt["secret_note"] == "ACME-MERGER-CONFIDENTIAL"

    # Redirecting the ciphertext to a second enclave e2 fails AEAD authentication
    with pytest.raises(Exception):
        open_request(envelope, e2.hpke_priv, e2.hpke_pub, e2.report_data)


def test_sev_snp_debug_and_measurement_rejection():
    model_sha = hashlib.sha256(b"m").hexdigest()
    meas = bytes.fromhex("11" * 48)
    ident = EnclaveIdentity(
        {"name": "m"},
        model_sha,
        quote_provider=lambda rd: ("sev-snp", _build_synthetic_snp_report(rd, meas, debug=True), b""),
    )
    res = verify_attestation_document(ident.attestation_document(), expected_snp_measurement_hex=meas.hex())
    assert not res.ok
    assert any("DEBUG bit enabled" in p for p in res.problems)

    # Raw parser sanity check
    parsed_snp = parse_sev_snp_report(_build_synthetic_snp_report(ident.report_data, meas, debug=False))
    assert parsed_snp.measurement == meas and not parsed_snp.debug_allowed

    parsed_tdx = parse_tdx_quote(_build_synthetic_tdx_quote_v4(ident.report_data, meas, meas, debug=False))
    assert parsed_tdx.mrtd == meas and parsed_tdx.rtmr3 == meas and not parsed_tdx.debug_allowed
