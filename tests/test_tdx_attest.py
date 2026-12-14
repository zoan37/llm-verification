"""Adversarial offline tests for Intel TDX DCAP Quote v4 & v5 verifier."""

from __future__ import annotations

import base64
import datetime
from pathlib import Path

import pytest

from llmverify.tdx_attest import (
    INTEL_SGX_ROOT_CA_SHA256,
    INTEL_TD_QE_ISVPRODID,
    INTEL_TD_QE_MRSIGNER,
    parse_tdx_quote,
    verify_tdx_quote,
)

FIXTURES = Path(__file__).parent / "fixtures"
V4_PROD = FIXTURES / "tdx_quote_v4_prod.dat"
V4_DEBUG = FIXTURES / "tdx_quote_v4_debug.dat"
V5_TDX15 = FIXTURES / "tdx_quote_v5_tdx15.dat"

VALID_TIME = datetime.datetime(2026, 12, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)


def test_real_tdx_v4_prod_quote_verifies_offline():
    raw = V4_PROD.read_bytes()
    res = verify_tdx_quote(raw, now=VALID_TIME)
    assert res.ok, res.errors
    assert res.root_ca_sha256 == INTEL_SGX_ROOT_CA_SHA256
    assert res.quote is not None
    assert res.quote.version == 4
    assert res.quote.debug is False
    assert res.quote.qe_debug is False
    assert res.pck_extensions is not None
    assert res.pck_extensions.fmspc_hex == "50806f000000"
    assert res.pck_extensions.pce_svn == 11
    assert len(res.cert_chain_subjects) == 3
    assert all(res.checks.values())


def test_real_tdx_v5_tdx15_quote_verifies_offline():
    raw = V5_TDX15.read_bytes()
    res = verify_tdx_quote(raw, now=VALID_TIME)
    assert res.ok, res.errors
    assert res.quote is not None
    assert res.quote.version == 5
    assert res.quote.body_type == 3
    assert res.quote.debug is False
    assert res.quote.tee_tcb_svn2_hex is not None and len(res.quote.tee_tcb_svn2_hex) == 32
    assert res.quote.mrservicetd_hex is not None and len(res.quote.mrservicetd_hex) == 96
    assert res.pck_extensions is not None
    assert res.pck_extensions.fmspc_hex == "90c06f000000"
    assert res.pck_extensions.pce_svn == 13


def test_real_tdx_v4_debug_quote_rejected_by_default_and_accepted_with_allow_debug():
    raw = V4_DEBUG.read_bytes()
    res_default = verify_tdx_quote(raw, now=VALID_TIME)
    assert not res_default.ok
    assert res_default.checks["td_debug_disabled"] is False
    assert res_default.checks["quote_signature_valid"] is True
    assert res_default.checks["pck_chain_valid"] is True

    res_allow = verify_tdx_quote(raw, allow_debug=True, now=VALID_TIME)
    assert res_allow.ok, res_allow.errors


def test_hex_and_base64_input_formats():
    raw = V5_TDX15.read_bytes()
    res_hex = verify_tdx_quote("0x" + raw.hex(), now=VALID_TIME)
    res_b64 = verify_tdx_quote(base64.b64encode(raw).decode("ascii"), now=VALID_TIME)
    assert res_hex.ok and res_b64.ok
    assert res_hex.quote.mrtd_hex == res_b64.quote.mrtd_hex


def test_optional_measurement_and_report_data_pins():
    raw = V5_TDX15.read_bytes()
    q = parse_tdx_quote(raw)
    ok_res = verify_tdx_quote(
        raw,
        expected_report_data=q.report_data_hex,
        expected_mrtd=q.mrtd_hex,
        expected_rtmr0=q.rtmr0_hex,
        expected_rtmr3=q.rtmr3_hex,
        expected_fmspc="90c06f000000",
        now=VALID_TIME,
    )
    assert ok_res.ok, ok_res.errors

    # 32-byte prefix match for report_data
    ok_prefix = verify_tdx_quote(raw, expected_report_data=q.report_data_hex[:64], now=VALID_TIME)
    assert ok_prefix.ok

    # Mismatches fail closed
    assert not verify_tdx_quote(raw, expected_mrtd="00" * 48, now=VALID_TIME).ok
    assert not verify_tdx_quote(raw, expected_rtmr0="ff" * 48, now=VALID_TIME).ok
    assert not verify_tdx_quote(raw, expected_report_data="aa" * 64, now=VALID_TIME).ok
    assert not verify_tdx_quote(raw, expected_fmspc="000000000000", now=VALID_TIME).ok


def test_tampered_mrtd_fails_quote_signature():
    buf = bytearray(V5_TDX15.read_bytes())
    # v5 body starts at 54; mrtd is at offset 54 + 136 = 190
    buf[190] ^= 0x01
    res = verify_tdx_quote(bytes(buf), now=VALID_TIME)
    assert not res.ok
    assert res.checks["quote_signature_valid"] is False


def test_tampered_report_data_fails_quote_signature():
    buf = bytearray(V4_PROD.read_bytes())
    # v4 body starts at 48; report_data is at offset 48 + 520 = 568
    buf[568] ^= 0x80
    res = verify_tdx_quote(bytes(buf), now=VALID_TIME)
    assert not res.ok
    assert res.checks["quote_signature_valid"] is False


def test_tampered_quote_signature_fails():
    buf = bytearray(V4_PROD.read_bytes())
    # v4 auth starts at 48 + 584 + 4 = 636; quote_sig is 636..700
    buf[640] ^= 0x01
    res = verify_tdx_quote(bytes(buf), now=VALID_TIME)
    assert not res.ok
    assert res.checks["quote_signature_valid"] is False


def test_tampered_qe_report_fails_pck_signature():
    buf = bytearray(V4_PROD.read_bytes())
    # v4 auth starts at 636; outer_cert_hdr 6B at +128; qe_report starts at 636+134 = 770
    buf[770 + 64] ^= 0x01  # flip bit in qe_report mrenclave
    res = verify_tdx_quote(bytes(buf), now=VALID_TIME)
    assert not res.ok
    assert res.checks["qe_report_signature_valid"] is False


def test_tampered_qe_auth_data_fails_qe_binding():
    buf = bytearray(V4_PROD.read_bytes())
    # qe_auth_data starts at 770 + 384 + 64 + 2 = 1220
    buf[1220] ^= 0x01
    res = verify_tdx_quote(bytes(buf), now=VALID_TIME)
    assert not res.ok
    assert res.checks["qe_report_data_bound"] is False


def test_wrong_root_pin_fails():
    raw = V4_PROD.read_bytes()
    res = verify_tdx_quote(raw, expected_root_sha256="00" * 32, now=VALID_TIME)
    assert not res.ok
    assert res.checks["intel_root_pinned"] is False


def test_expired_time_fails_chain_validity():
    raw = V4_PROD.read_bytes()
    future = datetime.datetime(2040, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    res = verify_tdx_quote(raw, now=future)
    assert not res.ok
    assert res.checks["pck_chain_valid"] is False


def test_non_tdx_tee_type_rejected():
    buf = bytearray(V4_PROD.read_bytes())
    buf[4:8] = b"\x00\x00\x00\x00"  # SGX instead of TDX 0x81
    res = verify_tdx_quote(bytes(buf), now=VALID_TIME)
    assert not res.ok
    assert res.checks["quote_parsed"] is False


def test_truncated_and_garbage_inputs_rejected():
    for bad in [b"", b"\x04\x00" * 20, "not-valid-base64!!!"]:
        res = verify_tdx_quote(bad, now=VALID_TIME)
        assert not res.ok
        assert res.checks["quote_parsed"] is False


def test_td_qe_mrsigner_isvprodid_and_isvsvn_enforced():
    raw = V5_TDX15.read_bytes()
    res = verify_tdx_quote(raw, now=VALID_TIME)
    assert res.ok, res.errors
    assert res.quote is not None
    assert res.quote.qe_mrsigner_hex == INTEL_TD_QE_MRSIGNER
    assert res.quote.qe_isvprodid == INTEL_TD_QE_ISVPRODID
    assert res.checks["qe_mrsigner_matches"] is True
    assert res.checks["qe_isvprodid_matches"] is True
    assert res.checks["qe_isvsvn_valid"] is True

    # Wrong MRSIGNER, ISVProdID, or too-high min_qe_isvsvn must fail closed
    bad_ms = verify_tdx_quote(raw, expected_qe_mrsigner="00" * 32, now=VALID_TIME)
    assert not bad_ms.ok and bad_ms.checks["qe_mrsigner_matches"] is False

    bad_prod = verify_tdx_quote(raw, expected_qe_isvprodid=99, now=VALID_TIME)
    assert not bad_prod.ok and bad_prod.checks["qe_isvprodid_matches"] is False

    bad_svn = verify_tdx_quote(raw, min_qe_isvsvn=99, now=VALID_TIME)
    assert not bad_svn.ok and bad_svn.checks["qe_isvsvn_valid"] is False
