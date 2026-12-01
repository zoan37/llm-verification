"""End-to-end & adversarial red-team tests for llmverify.tee (E2EE + AMD SEV-SNP / Intel TDX + receipts)."""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import struct
import urllib.error
import urllib.request

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding as asym_padding, rsa, utils as asym_utils
from cryptography.x509.oid import NameOID

from llmverify.provider import VerifiableProvider
from llmverify.sampling import SamplingSpec
from llmverify.tee import (
    AMD_BL_SPL_OID,
    AMD_HWID_OID,
    AMD_SNP_SPL_OID,
    AMD_TEE_SPL_OID,
    AMD_UCODE_SPL_OID,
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
    verify_sev_snp_cert_chain_and_signature,
)
from llmverify.toy import ToyLM


def _der_uint8(val: int) -> bytes:
    return bytes([0x02, 0x01, val]) if val < 128 else bytes([0x02, 0x02, 0x00, val])


def _make_snp_chain(
    *,
    chip_id: bytes = bytes(range(64)),
    tcb: tuple[int, int, int, int] = (3, 0, 14, 115),
    ask_is_ca: bool = True,
    expired_vcek: bool = False,
):
    now = datetime.datetime.now(datetime.timezone.utc)
    ark_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ask_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    vcek_key = ec.generate_private_key(ec.SECP384R1())
    pss = asym_padding.PSS(mgf=asym_padding.MGF1(hashes.SHA384()), salt_length=hashes.SHA384().digest_size)

    def _name(cn: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    ark = (
        x509.CertificateBuilder()
        .subject_name(_name("AMD-ARK-TEST"))
        .issuer_name(_name("AMD-ARK-TEST"))
        .public_key(ark_key.public_key())
        .serial_number(1)
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=1), critical=True)
        .sign(ark_key, hashes.SHA384(), rsa_padding=pss)
    )
    ask = (
        x509.CertificateBuilder()
        .subject_name(_name("AMD-ASK-TEST"))
        .issuer_name(ark.subject)
        .public_key(ask_key.public_key())
        .serial_number(2)
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=ask_is_ca, path_length=0 if ask_is_ca else None), critical=True)
        .sign(ark_key, hashes.SHA384(), rsa_padding=pss)
    )
    bl, tee, snp, ucode = tcb
    nvb = now - datetime.timedelta(days=10)
    nva = (now - datetime.timedelta(days=1)) if expired_vcek else (now + datetime.timedelta(days=30))
    vcek = (
        x509.CertificateBuilder()
        .subject_name(_name("SEV-VCEK-TEST"))
        .issuer_name(ask.subject)
        .public_key(vcek_key.public_key())
        .serial_number(3)
        .not_valid_before(nvb)
        .not_valid_after(nva)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.UnrecognizedExtension(AMD_HWID_OID, chip_id), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_BL_SPL_OID, _der_uint8(bl)), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_TEE_SPL_OID, _der_uint8(tee)), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_SNP_SPL_OID, _der_uint8(snp)), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_UCODE_SPL_OID, _der_uint8(ucode)), critical=False)
        .sign(ask_key, hashes.SHA384(), rsa_padding=pss)
    )
    return (
        vcek_key,
        vcek.public_bytes(serialization.Encoding.PEM),
        ask.public_bytes(serialization.Encoding.PEM),
        ark.public_bytes(serialization.Encoding.PEM),
        ark.fingerprint(hashes.SHA256()).hex(),
    )


def _build_signed_snp_report(
    report_data: bytes,
    measurement: bytes,
    vcek_key,
    *,
    chip_id: bytes = bytes(range(64)),
    tcb: tuple[int, int, int, int] = (3, 0, 14, 115),
    vmpl: int = 0,
    debug: bool = False,
    migrate_ma: bool = False,
) -> bytes:
    buf = bytearray(SNP_REPORT_MIN_LEN)
    struct.pack_into("<II", buf, 0x00, 2, 1)  # version=2, guest_svn=1
    policy = 0x30000
    if migrate_ma:
        policy |= 1 << 18
    if debug:
        policy |= 1 << 19
    struct.pack_into("<Q", buf, 0x08, policy)
    struct.pack_into("<I", buf, 0x30, vmpl)
    struct.pack_into("<I", buf, 0x34, 1)  # ECDSA P-384 with SHA-384
    bl, tee, snp, ucode = tcb
    buf[0x38] = bl
    buf[0x39] = tee
    buf[0x3E] = snp
    buf[0x3F] = ucode
    buf[0x50:0x90] = report_data
    buf[0x90:0xC0] = measurement
    buf[0x1A0:0x1E0] = chip_id
    der_sig = vcek_key.sign(bytes(buf[0x000:0x2A0]), ec.ECDSA(hashes.SHA384()))
    r_int, s_int = asym_utils.decode_dss_signature(der_sig)
    buf[0x2A0:0x2E8] = r_int.to_bytes(72, "little")
    buf[0x2E8:0x330] = s_int.to_bytes(72, "little")
    return bytes(buf)


def _build_synthetic_tdx_quote_v4(
    report_data: bytes,
    mrtd: bytes,
    rtmr3: bytes,
    *,
    mrconfigid: bytes = b"\x00" * 48,
    debug: bool = False,
) -> bytes:
    buf = bytearray(TDX_QUOTE_V4_MIN_LEN + 64)
    struct.pack_into("<HHI", buf, 0, 4, 2, 0x00000081)
    body = 48
    if debug:
        buf[body + 0x78] = 0x01
    buf[body + 0x88 : body + 0xB8] = mrtd
    buf[body + 0xB8 : body + 0xE8] = mrconfigid
    buf[body + 0x1D8 : body + 0x208] = rtmr3
    buf[body + 0x208 : body + 0x248] = report_data
    return bytes(buf)


def test_fail_closed_without_hardware_tee():
    model_sha = hashlib.sha256(b"toy-weights-v1").hexdigest()
    with pytest.raises(RuntimeError, match="Refusing to boot silently"):
        EnclaveIdentity({"name": "toy-lm"}, model_sha, allow_unattested_dev=False)


def test_client_rejects_unattested_dev_and_missing_signature_verifier():
    model_sha = hashlib.sha256(b"toy-weights-v1").hexdigest()
    ident = EnclaveIdentity({"name": "toy-lm"}, model_sha, allow_unattested_dev=True)
    doc = ident.attestation_document()
    res = verify_attestation_document(doc, expected_model_sha256=model_sha, allow_unattested_dev=False)
    assert not res.ok and any("NOT hardware attested" in p for p in res.problems)

    # Red-team Fix #1: hardware-attested claim WITHOUT signature_verifier MUST fail closed!
    vcek_key, vcek_pem, ask_pem, ark_pem, ark_fp = _make_snp_chain()
    meas = bytes.fromhex("ab" * 48)
    hw_ident = EnclaveIdentity(
        {"name": "toy-lm"},
        model_sha,
        quote_provider=lambda rd: ("sev-snp", _build_signed_snp_report(rd, meas, vcek_key), b""),
    )
    res_nosig = verify_attestation_document(
        hw_ident.attestation_document(),
        expected_model_sha256=model_sha,
        expected_snp_measurement_hex=meas.hex(),
    )
    assert not res_nosig.ok and any("missing hardware signature_verifier" in p for p in res_nosig.problems)


def test_sev_snp_end_to_end_e2ee_signed_chain_and_quote_bound_receipt():
    model = ToyLM(weights_seed=7)
    model_sha = hashlib.sha256(b"toy-lm-seed-7").hexdigest()
    meas = bytes.fromhex("ab" * 48)
    vcek_key, vcek_pem, ask_pem, ark_pem, ark_fp = _make_snp_chain()

    ident = EnclaveIdentity(
        {"name": "toy-lm"},
        model_sha,
        quote_provider=lambda rd: ("sev-snp", _build_signed_snp_report(rd, meas, vcek_key), b""),
    )
    provider = VerifiableProvider(model, ident.signer, ident.model_info)
    srv = TeeEnclaveServer(provider, ident).start_background()
    try:
        # Red-team Fix #5c: OPTIONS CORS preflight must succeed (204)
        opt_req = urllib.request.Request(f"{srv.base_url}/v1/tee/chat/completions", method="OPTIONS")
        with urllib.request.urlopen(opt_req, timeout=5) as opt_resp:
            assert opt_resp.status == 204
            assert opt_resp.headers.get("Access-Control-Allow-Origin") == "*"

        client = TeeVerifyingClient(
            srv.base_url,
            expected_model_sha256=model_sha,
            expected_snp_measurement_hex=meas.hex(),
            signature_verifier=lambda _t, q, _a: verify_sev_snp_cert_chain_and_signature(
                q, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp
            ),
        )
        out = client.chat_completion(
            prompt_ids=[3, 5, 7, 11],
            spec=SamplingSpec(mode="gumbel", temperature=0.7, top_k=20, seed=123),
            max_tokens=16,
        )
        assert out["attestation"].ok and out["attestation"].hardware_attested
        assert out["receipt_check"].ok
        assert out["receipt"].provider_key == ident.signer.public_hex
        assert out["receipt"].model["sha256"] == model_sha

        # Red-team Fix #5a/5b: oversized max_tokens rejected with uniform opaque error
        bad_env, _, _ = seal_request({"prompt_ids": [1, 2], "max_tokens": 999_999}, ident.hpke_pub, ident.report_data)
        bad_req = urllib.request.Request(
            f"{srv.base_url}/v1/tee/chat/completions",
            data=json.dumps(bad_env).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400
        assert json.loads(exc_info.value.read().decode()) == {"error": "bad request"}
    finally:
        srv.close()


def test_sev_snp_redteam_vmpl_migrate_tcb_ca_and_expiry_rejections():
    model_sha = hashlib.sha256(b"m").hexdigest()
    meas = bytes.fromhex("11" * 48)
    vcek_key, vcek_pem, ask_pem, ark_pem, ark_fp = _make_snp_chain()

    # 1. VMPL > 0 rejected (Red-team Fix #3)
    ident_vmpl = EnclaveIdentity(
        {"name": "m"},
        model_sha,
        quote_provider=lambda rd: ("sev-snp", _build_signed_snp_report(rd, meas, vcek_key, vmpl=1), b""),
    )
    res_vmpl = verify_attestation_document(
        ident_vmpl.attestation_document(),
        expected_model_sha256=model_sha,
        expected_snp_measurement_hex=meas.hex(),
        allow_unverified_quote_signature=True,
    )
    assert not res_vmpl.ok and any("VMPL" in p for p in res_vmpl.problems)

    # 2. MIGRATE_MA=1 rejected (Red-team Fix #3)
    ident_mig = EnclaveIdentity(
        {"name": "m"},
        model_sha,
        quote_provider=lambda rd: ("sev-snp", _build_signed_snp_report(rd, meas, vcek_key, migrate_ma=True), b""),
    )
    res_mig = verify_attestation_document(
        ident_mig.attestation_document(),
        expected_model_sha256=model_sha,
        expected_snp_measurement_hex=meas.hex(),
        allow_unverified_quote_signature=True,
    )
    assert not res_mig.ok and any("MIGRATE_MA" in p for p in res_mig.problems)

    # 3. Non-CA ASK rejected (Red-team Fix #2b)
    vk_badca, vp_badca, ap_badca, rkp_badca, fp_badca = _make_snp_chain(ask_is_ca=False)
    rep_badca = _build_signed_snp_report(hashlib.sha512(b"x").digest(), meas, vk_badca)
    err_ca = verify_sev_snp_cert_chain_and_signature(rep_badca, vp_badca, ap_badca, rkp_badca, expected_ark_sha256=fp_badca)
    assert err_ca is not None and "not a CA" in err_ca

    # 4. Expired VCEK rejected (Red-team Fix #2a)
    vk_exp, vp_exp, ap_exp, rkp_exp, fp_exp = _make_snp_chain(expired_vcek=True)
    rep_exp = _build_signed_snp_report(hashlib.sha512(b"x").digest(), meas, vk_exp)
    err_exp = verify_sev_snp_cert_chain_and_signature(rep_exp, vp_exp, ap_exp, rkp_exp, expected_ark_sha256=fp_exp)
    assert err_exp is not None and "expired" in err_exp

    # 5. TCB downgrade / mismatch rejected (Red-team Fix #2c)
    rep_tcb = _build_signed_snp_report(hashlib.sha512(b"x").digest(), meas, vcek_key, tcb=(3, 0, 13, 115))
    err_tcb = verify_sev_snp_cert_chain_and_signature(rep_tcb, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp)
    assert err_tcb is not None and "snpSPL" in err_tcb


def test_tdx_quote_parser_and_tamper_rejections():
    model_sha = hashlib.sha256(b"qwen3-4b-q4").hexdigest()
    mrtd = bytes.fromhex("26" * 48)
    rtmr3 = bytes.fromhex("9f" * 48)
    mrconfigid = bytes.fromhex("77" * 48)

    ident = EnclaveIdentity(
        {"name": "qwen3-4b"},
        model_sha,
        quote_provider=lambda rd: ("intel-tdx", _build_synthetic_tdx_quote_v4(rd, mrtd, rtmr3, mrconfigid=mrconfigid), b""),
    )
    doc = ident.attestation_document()

    # Valid verification passes when pinning model, MRTD, RTMR3/MRCONFIGID, and opting into synthetic sig bypass
    ok = verify_attestation_document(
        doc,
        expected_model_sha256=model_sha,
        expected_tdx_mrtd_hex=mrtd.hex(),
        expected_tdx_rtmr3_hex=rtmr3.hex(),
        expected_tdx_mrconfigid_hex=mrconfigid.hex(),
        allow_unverified_quote_signature=True,
    )
    assert ok.ok

    # Unpinned MRTD/RTMR3 fails closed (Red-team Fix #4a)
    unpinned = verify_attestation_document(doc, expected_model_sha256=model_sha, allow_unverified_quote_signature=True)
    assert not unpinned.ok and any("expected_tdx_mrtd_hex" in p for p in unpinned.problems)

    # DEBUG=1 fails
    dbg_quote = _build_synthetic_tdx_quote_v4(ident.report_data, mrtd, rtmr3, debug=True)
    bad_dbg = verify_attestation_document(
        dict(doc, quote_b64=base64.b64encode(dbg_quote).decode("ascii")),
        expected_model_sha256=model_sha,
        expected_tdx_mrtd_hex=mrtd.hex(),
        expected_tdx_rtmr3_hex=rtmr3.hex(),
        allow_unverified_quote_signature=True,
    )
    assert not bad_dbg.ok and any("DEBUG bit enabled" in p for p in bad_dbg.problems)

    # Quote v5 invalid body_type fails (Red-team Fix #6)
    bad_v5 = bytearray(TDX_QUOTE_V4_MIN_LEN + 64)
    struct.pack_into("<HHI", bad_v5, 0, 5, 2, 0x00000081)
    struct.pack_into("<HI", bad_v5, 48, 99, 584)  # invalid body_type=99
    with pytest.raises(ValueError, match="body_type"):
        parse_tdx_quote(bytes(bad_v5))


def test_proxy_cannot_read_plaintext_or_redirect_ciphertext():
    model_sha = hashlib.sha256(b"weights").hexdigest()
    e1 = EnclaveIdentity({"name": "m"}, model_sha, allow_unattested_dev=True)
    e2 = EnclaveIdentity({"name": "m"}, model_sha, allow_unattested_dev=True)

    secret_prompt = {"prompt_ids": [1, 2, 3], "secret_note": "ACME-MERGER-CONFIDENTIAL"}
    envelope, _, _ = seal_request(secret_prompt, e1.hpke_pub, e1.report_data)
    assert "ACME-MERGER-CONFIDENTIAL" not in json.dumps(envelope)

    pt, _, _ = open_request(envelope, e1.hpke_priv, e1.hpke_pub, e1.report_data)
    assert pt["secret_note"] == "ACME-MERGER-CONFIDENTIAL"

    with pytest.raises(Exception):
        open_request(envelope, e2.hpke_priv, e2.hpke_pub, e2.report_data)
