"""End-to-end & adversarial red-team tests (Rounds 1-3) for llmverify.tee."""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding as asym_padding, rsa, utils as asym_utils
from cryptography.x509.oid import NameOID

from llmverify.provider import VerifiableProvider
from llmverify.sampling import SamplingSpec, choose
from llmverify.tee import (
    AMD_ARK_SHA256,
    AMD_BL_SPL_OID,
    AMD_CERT_GUID_ARK_LE,
    AMD_CERT_GUID_ASK_LE,
    AMD_CERT_GUID_VCEK_LE,
    AMD_FMC_SPL_OID,
    AMD_HWID_OID,
    AMD_SNP_SPL_OID,
    AMD_TEE_SPL_OID,
    AMD_UCODE_SPL_OID,
    MIN_POW2_PAD_BYTES,
    SNP_REPORT_MIN_LEN,
    EnclaveIdentity,
    SnpTcbVersion,
    TeeEnclaveServer,
    TeeVerifyingClient,
    amd_kds_vcek_url,
    fetch_amd_kds_bundle,
    make_amd_sev_snp_verifier,
    open_request,
    open_response,
    open_stream_chunk,
    parse_amd_auxblob_certs,
    parse_amd_cert_chain,
    parse_sev_snp_report,
    parse_tdx_quote,
    seal_request,
    seal_response,
    verify_attestation_document,
    verify_sev_snp_cert_chain_and_signature,
)
from llmverify.toy import ToyLM
from llmverify.upstream import UpstreamLlama, UpstreamProvider


def _der_uint8(val: int) -> bytes:
    return bytes([0x02, 0x01, val]) if val < 128 else bytes([0x02, 0x02, 0x00, val])


def _make_snp_chain(
    *,
    chip_id: bytes | None = None,
    tcb: SnpTcbVersion = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115),
    is_turin: bool = False,
    ask_is_ca: bool = True,
    ask_path_len: int | None = 0,
    expired_vcek: bool = False,
    use_pkcs1v15_on_vcek: bool = False,
    vcek_curve=None,
    omit_vcek_key_usage: bool = True,
    revoke_vcek: bool = False,
    revoke_ask: bool = False,
    expired_crl: bool = False,
    encoding: serialization.Encoding = serialization.Encoding.PEM,
):
    if chip_id is None:
        chip_id = bytes(range(1, 9)) if is_turin else bytes(range(64))
    now = datetime.datetime.now(datetime.timezone.utc)
    ark_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ask_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    vcek_key = ec.generate_private_key(vcek_curve or ec.SECP384R1())
    pss = asym_padding.PSS(mgf=asym_padding.MGF1(hashes.SHA384()), salt_length=48)

    def _name(cn: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    ca_ku = x509.KeyUsage(
        digital_signature=False, content_commitment=False, key_encipherment=False,
        data_encipherment=False, key_agreement=False, key_cert_sign=True, crl_sign=True,
        encipher_only=False, decipher_only=False,
    )
    leaf_ku = x509.KeyUsage(
        digital_signature=True, content_commitment=False, key_encipherment=False,
        data_encipherment=False, key_agreement=False, key_cert_sign=False, crl_sign=False,
        encipher_only=False, decipher_only=False,
    )

    ark = (
        x509.CertificateBuilder()
        .subject_name(_name("AMD-ARK-TEST"))
        .issuer_name(_name("AMD-ARK-TEST"))
        .public_key(ark_key.public_key())
        .serial_number(1)
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(ca_ku, critical=True)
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
        .add_extension(x509.BasicConstraints(ca=ask_is_ca, path_length=ask_path_len if ask_is_ca else None), critical=True)
        .add_extension(ca_ku, critical=True)
        .sign(ark_key, hashes.SHA384(), rsa_padding=pss)
    )
    nvb = now - datetime.timedelta(days=10)
    nva = (now - datetime.timedelta(days=1)) if expired_vcek else (now + datetime.timedelta(days=30))
    vb = (
        x509.CertificateBuilder()
        .subject_name(_name("SEV-VCEK-TEST"))
        .issuer_name(ask.subject)
        .public_key(vcek_key.public_key())
        .serial_number(3)
        .not_valid_before(nvb)
        .not_valid_after(nva)
        .add_extension(x509.UnrecognizedExtension(AMD_HWID_OID, chip_id), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_BL_SPL_OID, _der_uint8(tcb.bl_spl)), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_TEE_SPL_OID, _der_uint8(tcb.tee_spl)), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_SNP_SPL_OID, _der_uint8(tcb.snp_spl)), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_UCODE_SPL_OID, _der_uint8(tcb.ucode_spl)), critical=False)
    )
    if not omit_vcek_key_usage:
        vb = (
            vb.add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(leaf_ku, critical=True)
        )
    if is_turin:
        vb = vb.add_extension(x509.UnrecognizedExtension(AMD_FMC_SPL_OID, _der_uint8(tcb.fmc_spl)), critical=False)
    vcek = vb.sign(ask_key, hashes.SHA384(), rsa_padding=asym_padding.PKCS1v15() if use_pkcs1v15_on_vcek else pss)

    crl_next = (now - datetime.timedelta(minutes=1)) if expired_crl else (now + datetime.timedelta(days=7))
    ask_crl_b = (
        x509.CertificateRevocationListBuilder()
        .issuer_name(ask.subject)
        .last_update(now - datetime.timedelta(hours=1))
        .next_update(crl_next)
    )
    if revoke_vcek:
        ask_crl_b = ask_crl_b.add_revoked_certificate(
            x509.RevokedCertificateBuilder().serial_number(3).revocation_date(now - datetime.timedelta(minutes=5)).build()
        )
    ask_crl = ask_crl_b.sign(ask_key, hashes.SHA384(), rsa_padding=pss)

    ark_crl_b = (
        x509.CertificateRevocationListBuilder()
        .issuer_name(ark.subject)
        .last_update(now - datetime.timedelta(hours=1))
        .next_update(crl_next)
    )
    if revoke_ask:
        ark_crl_b = ark_crl_b.add_revoked_certificate(
            x509.RevokedCertificateBuilder().serial_number(2).revocation_date(now - datetime.timedelta(minutes=5)).build()
        )
    ark_crl = ark_crl_b.sign(ark_key, hashes.SHA384(), rsa_padding=pss)

    return (
        vcek_key,
        vcek.public_bytes(encoding),
        ask.public_bytes(encoding),
        ark.public_bytes(encoding),
        ark.fingerprint(hashes.SHA256()).hex(),
        ask_crl.public_bytes(encoding),
        ark_crl.public_bytes(encoding),
    )


def _encode_tcb(buf: bytearray, off: int, tcb: SnpTcbVersion, *, is_turin: bool = False) -> None:
    if is_turin:
        buf[off + 0] = tcb.fmc_spl
        buf[off + 1] = tcb.bl_spl
        buf[off + 2] = tcb.tee_spl
        buf[off + 3] = tcb.snp_spl
        buf[off + 7] = tcb.ucode_spl
    else:
        buf[off + 0] = tcb.bl_spl
        buf[off + 1] = tcb.tee_spl
        buf[off + 6] = tcb.snp_spl
        buf[off + 7] = tcb.ucode_spl


def _build_signed_snp_report(
    report_data: bytes,
    measurement: bytes,
    vcek_key,
    *,
    chip_id: bytes | None = None,
    reported_tcb: SnpTcbVersion = SnpTcbVersion(3, 0, 14, 115),
    current_tcb: SnpTcbVersion | None = None,
    committed_tcb: SnpTcbVersion | None = None,
    launch_tcb: SnpTcbVersion | None = None,
    version: int | None = None,
    cpuid_fam_id: int | None = None,
    is_turin: bool = False,
    vmpl: int = 0,
    smt: bool = False,
    platform_smt_en: bool = False,
    debug: bool = False,
    migrate_ma: bool = False,
    cxl: bool = False,
    author_key_en: bool = False,
    mask_chip_key: bool = False,
) -> bytes:
    if chip_id is None:
        chip_id = (bytes(range(1, 9)) + b"\x00" * 56) if is_turin else bytes(range(64))
    buf = bytearray(SNP_REPORT_MIN_LEN)
    rep_ver = version if version is not None else (3 if is_turin else 2)
    struct.pack_into("<II", buf, 0x00, rep_ver, 1)
    policy = 1 << 17
    if smt:
        policy |= 1 << 16
    if migrate_ma:
        policy |= 1 << 18
    if debug:
        policy |= 1 << 19
    if cxl:
        policy |= 1 << 21
    struct.pack_into("<Q", buf, 0x08, policy)
    struct.pack_into("<I", buf, 0x30, vmpl)
    struct.pack_into("<I", buf, 0x34, 1)
    struct.pack_into("<Q", buf, 0x40, 1 if platform_smt_en else 0)
    key_info = (1 if author_key_en else 0) | ((1 if mask_chip_key else 0) << 1)
    struct.pack_into("<I", buf, 0x48, key_info)
    _encode_tcb(buf, 0x38, current_tcb or reported_tcb, is_turin=is_turin)
    _encode_tcb(buf, 0x180, reported_tcb, is_turin=is_turin)
    _encode_tcb(buf, 0x1E0, committed_tcb or reported_tcb, is_turin=is_turin)
    _encode_tcb(buf, 0x1F0, launch_tcb or reported_tcb, is_turin=is_turin)
    if cpuid_fam_id is not None:
        buf[0x188] = cpuid_fam_id
    elif is_turin:
        buf[0x188] = 0x1A
    elif rep_ver >= 3:
        buf[0x188] = 0x19
    buf[0x50:0x90] = report_data
    buf[0x90:0xC0] = measurement
    buf[0x1A0:0x1E0] = chip_id
    der_sig = vcek_key.sign(bytes(buf[0x000:0x2A0]), ec.ECDSA(hashes.SHA384()))
    r_int, s_int = asym_utils.decode_dss_signature(der_sig)
    buf[0x2A0:0x2D0] = r_int.to_bytes(48, "little")
    buf[0x2E8:0x318] = s_int.to_bytes(48, "little")
    return bytes(buf)


def _build_synthetic_tdx_quote(
    report_data: bytes,
    mrtd: bytes,
    rtmr0: bytes,
    rtmr1: bytes,
    rtmr2: bytes,
    rtmr3: bytes,
    *,
    version: int = 4,
    body_type: int = 2,
    mrseam: bytes = b"\x11" * 48,
    mrsignerseam: bytes = b"\x00" * 48,
    seam_attributes: int = 0,
    mrconfigid: bytes = b"\x00" * 48,
    mrservicetd: bytes = b"\x00" * 48,
    debug: bool = False,
    sept_ve_disable: bool = True,
    migratable: bool = False,
    perfmon: bool = False,
) -> bytes:
    body_size = 584 if body_type == 2 else 648
    body_off = 48 if version == 4 else 54
    buf = bytearray(body_off + body_size + 64)
    struct.pack_into("<HHI", buf, 0, version, 2, 0x00000081)
    if version == 5:
        struct.pack_into("<HI", buf, 48, body_type, body_size)
    buf[body_off + 0x10 : body_off + 0x40] = mrseam
    buf[body_off + 0x40 : body_off + 0x70] = mrsignerseam
    struct.pack_into("<Q", buf, body_off + 0x70, seam_attributes)
    td_attr = 0
    if debug:
        td_attr |= 1 << 0
    if sept_ve_disable:
        td_attr |= 1 << 28
    if migratable:
        td_attr |= 1 << 29
    if perfmon:
        td_attr |= 1 << 63
    struct.pack_into("<Q", buf, body_off + 0x78, td_attr)
    buf[body_off + 0x88 : body_off + 0xB8] = mrtd
    buf[body_off + 0xB8 : body_off + 0xE8] = mrconfigid
    buf[body_off + 0x148 : body_off + 0x178] = rtmr0
    buf[body_off + 0x178 : body_off + 0x1A8] = rtmr1
    buf[body_off + 0x1A8 : body_off + 0x1D8] = rtmr2
    buf[body_off + 0x1D8 : body_off + 0x208] = rtmr3
    buf[body_off + 0x208 : body_off + 0x248] = report_data
    if body_size >= 648:
        buf[body_off + 0x258 : body_off + 0x288] = mrservicetd
    return bytes(buf)


def test_c1_upstream_llama_kv_isolation_dirty_slot_latch_and_loopback():
    """Round 2+3 C1: fail-closed KV isolation, total_slots=1, id_slot=0, _slot_dirty latch, and loopback check."""
    state = {"total_slots": 1, "fail_erase": False}
    seen_completions: list[dict] = []
    seen_erases: list[bool] = []

    class FakeLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            props = {"chat_template": "", "eos_token": "0"}
            if state["total_slots"] is not None:
                props["total_slots"] = state["total_slots"]
            body = json.dumps(props).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            req = json.loads(raw) if raw else {}
            if self.path == "/slots/0?action=erase":
                if state["fail_erase"]:
                    self.send_response(500)
                    self.end_headers()
                    return
                seen_erases.append(True)
                out = {"id_slot": 0, "n_erased": 1}
            elif self.path == "/tokenize":
                out = {"tokens": [0]}
            elif self.path == "/detokenize":
                out = {"content": "ok"}
            elif self.path == "/completion":
                seen_completions.append(req)
                lv = req["llmverify"]
                spec = SamplingSpec.from_request(lv)
                top = [(i, round(-3.5 - 0.1 * i, 4)) for i in range(1, 21)]
                tok = choose(top, spec, lv["key"], 0)
                out = {
                    "id_slot": 0,
                    "tokens": [tok],
                    "completion_probabilities": [{"id": tok, "top_logprobs": [{"id": i, "logprob": lp} for i, lp in top]}],
                }
            else:
                out = {}
            body = json.dumps(out).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

    fake_srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaHandler)
    threading.Thread(target=fake_srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{fake_srv.server_address[1]}"
        model_sha = hashlib.sha256(b"qwen3-4b").hexdigest()
        ident = EnclaveIdentity({"name": "qwen3-4b"}, model_sha, eos_ids=[0], n_vocab=64, allow_unattested_dev=True)

        # 1. Unsafe default UpstreamLlama rejected
        unsafe_up = UpstreamLlama(base, eos_ids=[0], parallel=1, cache_prompt=True, erase_slot=False)
        with pytest.raises(ValueError, match="ephemeral KV isolation"):
            TeeEnclaveServer(UpstreamProvider(unsafe_up, ident.signer, ident.model_info), ident)

        # 2. total_slots != 1 or missing rejected when erase_slot=True
        for bad_slots in (2, None):
            state["total_slots"] = bad_slots
            with pytest.raises(ValueError, match="total_slots=1"):
                UpstreamLlama(base, eos_ids=[0], parallel=1, cache_prompt=False, erase_slot=True)
        state["total_slots"] = 1

        # 3. Safe UpstreamLlama probes slot-0 erase at boot, pins id_slot=0, and erases after completion
        safe_up = UpstreamLlama(base, eos_ids=[0], parallel=1, cache_prompt=False, erase_slot=True)
        assert len(seen_erases) == 1  # boot-time probe

        # 4. Non-loopback upstream URL rejected fail-closed by TeeEnclaveServer
        orig_base = safe_up.base
        safe_up.base = "http://192.0.2.10:8080"
        with pytest.raises(ValueError, match="non-loopback"):
            TeeEnclaveServer(UpstreamProvider(safe_up, ident.signer, ident.model_info), ident)
        safe_up.base = orig_base

        enclave = TeeEnclaveServer(UpstreamProvider(safe_up, ident.signer, ident.model_info), ident).start_background()
        try:
            client = TeeVerifyingClient(
                enclave.base_url,
                expected_model_sha256=model_sha,
                allow_unattested_dev=True,
                allow_http_local=True,
            )
            res = client.chat_completion(prompt_ids=[1, 2, 3], spec=SamplingSpec(mode="greedy"), max_tokens=1)
            assert res["receipt_check"].ok
            assert seen_completions[-1]["cache_prompt"] is False
            assert seen_completions[-1]["id_slot"] == 0
            assert len(seen_erases) == 2

            # 5. Dirty-slot recovery latch: if post-request erase fails, next request refuses inference until erased!
            state["fail_erase"] = True
            with pytest.raises(urllib.error.HTTPError):
                client.chat_completion(prompt_ids=[1, 2, 3], spec=SamplingSpec(mode="greedy"), max_tokens=1)
            assert safe_up._slot_dirty is True
            before_count = len(seen_completions)
            with pytest.raises(urllib.error.HTTPError):
                client.chat_completion(prompt_ids=[4, 5, 6], spec=SamplingSpec(mode="greedy"), max_tokens=1)
            # Crucial: /completion was NOT called while slot was dirty and un-erasable!
            assert len(seen_completions) == before_count

            # Once erase works again, _slot_dirty clears and inference succeeds cleanly
            state["fail_erase"] = False
            res2 = client.chat_completion(prompt_ids=[4, 5, 6], spec=SamplingSpec(mode="greedy"), max_tokens=1)
            assert res2["receipt_check"].ok and safe_up._slot_dirty is False
        finally:
            enclave.close()
    finally:
        fake_srv.shutdown()
        fake_srv.server_close()


def test_c2_amd_auxblob_uefi_mixed_endian_guids_and_der_certs():
    """Round-3 C2: GHCB UEFI mixed-endian GUID parsing, strict terminator/bounds/dup checks, and DER cert+CRL verification."""
    good_tcb = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115)
    vcek_key, vcek_der, ask_der, ark_der, ark_fp, ask_crl_der, ark_crl_der = _make_snp_chain(
        tcb=good_tcb, encoding=serialization.Encoding.DER
    )

    # Build a valid GHCB Extended Guest Request cert table (3 entries + 24-byte zero terminator = 96B header)
    header_size = 4 * 24
    off_vcek = header_size
    off_ask = off_vcek + len(vcek_der)
    off_ark = off_ask + len(ask_der)
    auxblob = (
        AMD_CERT_GUID_VCEK_LE + struct.pack("<II", off_vcek, len(vcek_der))
        + AMD_CERT_GUID_ASK_LE + struct.pack("<II", off_ask, len(ask_der))
        + AMD_CERT_GUID_ARK_LE + struct.pack("<II", off_ark, len(ark_der))
        + b"\x00" * 24
        + vcek_der + ask_der + ark_der
    )
    parsed = parse_amd_auxblob_certs(auxblob)
    assert parsed == {"vcek": vcek_der, "ask": ask_der, "ark": ark_der}

    # Verify DER certs + DER CRLs directly end-to-end!
    rd = hashlib.sha512(b"der-rd").digest()
    meas = bytes.fromhex("cd" * 48)
    rep = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb)
    assert verify_sev_snp_cert_chain_and_signature(
        rep,
        parsed["vcek"],
        parsed["ask"],
        parsed["ark"],
        expected_ark_sha256=ark_fp,
        min_tcb=good_tcb,
        crls=[ask_crl_der, ark_crl_der],
        min_rsa_bits=2048,
    ) is None

    # Missing 24-byte zero terminator rejected
    no_term = AMD_CERT_GUID_VCEK_LE + struct.pack("<II", 24, len(vcek_der)) + vcek_der
    with pytest.raises(ValueError, match="terminator"):
        parse_amd_auxblob_certs(no_term)

    # Out-of-bounds cert length rejected
    oob = AMD_CERT_GUID_VCEK_LE + struct.pack("<II", 48, 999999) + b"\x00" * 24 + vcek_der
    with pytest.raises(ValueError, match="bounds"):
        parse_amd_auxblob_certs(oob)

    # Offset pointing inside header table rejected
    in_hdr = AMD_CERT_GUID_VCEK_LE + struct.pack("<II", 12, 10) + b"\x00" * 24 + vcek_der
    with pytest.raises(ValueError, match="bounds"):
        parse_amd_auxblob_certs(in_hdr)

    # Duplicate cert GUID rejected
    dup = (
        AMD_CERT_GUID_VCEK_LE + struct.pack("<II", 72, len(vcek_der))
        + AMD_CERT_GUID_VCEK_LE + struct.pack("<II", 72, len(vcek_der))
        + b"\x00" * 24 + vcek_der
    )
    with pytest.raises(ValueError, match="duplicate"):
        parse_amd_auxblob_certs(dup)


def test_c2_h1_h3_tdx_rtmr012_seam_attributes_and_v5_body_types():
    """Round 2+3 TDX checks: RTMR0/1/2 mandatory, SEAMATTRIBUTES=0, MRSIGNERSEAM=0, MRSEAM pin, v5 body_type=4 rejected."""
    model_sha = hashlib.sha256(b"qwen3-4b-q4").hexdigest()
    mrtd, r0, r1, r2, r3 = [bytes.fromhex(h * 48) for h in ("26", "a0", "b1", "c2", "d3")]
    mrseam = b"\x11" * 48

    ident = EnclaveIdentity(
        {"name": "qwen3-4b"},
        model_sha,
        eos_ids=[0],
        quote_provider=lambda rd: ("intel-tdx", _build_synthetic_tdx_quote(rd, mrtd, r0, r1, r2, r3, mrseam=mrseam), b""),
    )
    doc = ident.attestation_document()

    assert verify_attestation_document(
        doc,
        expected_model_sha256=model_sha,
        expected_tdx_mrtd_hex=mrtd.hex(),
        expected_tdx_rtmr0_hex=r0.hex(),
        expected_tdx_rtmr1_hex=r1.hex(),
        expected_tdx_rtmr2_hex=r2.hex(),
        expected_tdx_rtmr3_hex=r3.hex(),
        expected_tdx_mrseam_hex=mrseam.hex(),
        allow_unverified_quote_signature=True,
    ).ok

    # Omitting RTMR1/RTMR2 fails closed
    no_rtmr12 = verify_attestation_document(
        doc, expected_model_sha256=model_sha, expected_tdx_mrtd_hex=mrtd.hex(),
        expected_tdx_rtmr3_hex=r3.hex(), allow_unverified_quote_signature=True,
    )
    assert not no_rtmr12.ok and any("RTMR1 must be pinned" in p for p in no_rtmr12.problems)

    # MIGRATABLE, PERFMON, SEPT_VE_DISABLE=0, non-zero MRSERVICETD, SEAMATTRIBUTES!=0, non-zero MRSIGNERSEAM all rejected
    for label, kw in [
        ("MIGRATABLE", {"migratable": True}),
        ("PERFMON", {"perfmon": True}),
        ("SEPT_VE_DISABLE", {"sept_ve_disable": False}),
        ("MRSERVICETD", {"version": 5, "body_type": 3, "mrservicetd": b"\x99" * 48}),
        ("SEAMATTRIBUTES", {"seam_attributes": 1}),
        ("MRSIGNERSEAM", {"mrsignerseam": b"\xaa" * 48}),
    ]:
        q = _build_synthetic_tdx_quote(ident.report_data, mrtd, r0, r1, r2, r3, **kw)
        res = verify_attestation_document(
            dict(doc, quote_b64=base64.b64encode(q).decode("ascii")),
            expected_model_sha256=model_sha,
            expected_tdx_mrtd_hex=mrtd.hex(),
            expected_tdx_rtmr0_hex=r0.hex(),
            expected_tdx_rtmr1_hex=r1.hex(),
            expected_tdx_rtmr2_hex=r2.hex(),
            allow_unverified_quote_signature=True,
        )
        assert not res.ok and any(label in p for p in res.problems), f"expected {label} rejection, got {res.problems}"

    # Round-3 H3: Quote v5 body_type == 4 (unsupported) MUST be rejected by parse_tdx_quote
    bad_v5 = bytearray(54 + 648 + 64)
    struct.pack_into("<HHI", bad_v5, 0, 5, 2, 0x00000081)
    struct.pack_into("<HI", bad_v5, 48, 4, 648)
    with pytest.raises(ValueError, match="body_type=4"):
        parse_tdx_quote(bytes(bad_v5))


def test_c3_c4_h2_sev_snp_fail_closed_tcb_committed_crl_issuer_rsa4096_and_key_info():
    """Round 2+3 H2: fail-closed min_tcb/crls, committed_tcb, issuer-scoped CRL, RSA-4096 default, KEY_INFO & platform SMT."""
    meas = bytes.fromhex("ab" * 48)
    rd = hashlib.sha512(b"rd").digest()
    good_tcb = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115)
    vcek_key, vcek_pem, ask_pem, ark_pem, ark_fp, ask_crl, ark_crl = _make_snp_chain(tcb=good_tcb)

    # 1. Fail-closed when min_tcb=None or crls=None, and default min_rsa_bits=4096 rejects 2048-bit test keys
    rep = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb)
    assert "min_tcb" in (verify_sev_snp_cert_chain_and_signature(
        rep, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp, crls=[ask_crl], min_rsa_bits=2048
    ) or "")
    assert "CRL" in (verify_sev_snp_cert_chain_and_signature(
        rep, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp, min_tcb=good_tcb, min_rsa_bits=2048
    ) or "")
    assert "4096" in (verify_sev_snp_cert_chain_and_signature(
        rep, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp, min_tcb=good_tcb, crls=[ask_crl]
    ) or "")

    # 2. Valid Milan report (CURRENT_TCB > REPORTED_TCB at 0x180 still passes against REPORTED_TCB)
    higher_cur = SnpTcbVersion(bl_spl=4, tee_spl=0, snp_spl=15, ucode_spl=120)
    rep_hi = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb, current_tcb=higher_cur)
    assert verify_sev_snp_cert_chain_and_signature(
        rep_hi, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp,
        min_tcb=good_tcb, crls=[ask_crl, ark_crl], min_rsa_bits=2048,
    ) is None

    # 3. min_tcb floor enforced across BOTH launch_tcb AND committed_tcb
    low_tcb = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=100)
    for field_name, kw in (("launch_tcb", {"launch_tcb": low_tcb}), ("committed_tcb", {"committed_tcb": low_tcb})):
        r_low = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb, **kw)
        err = verify_sev_snp_cert_chain_and_signature(
            r_low, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp,
            min_tcb=good_tcb, crls=[ask_crl], min_rsa_bits=2048,
        )
        assert err is not None and field_name in err

    # 4. Turin (Family 0x1A, fmcSPL) passes; unknown version=3 CPUID family fails closed!
    turin_tcb = SnpTcbVersion(bl_spl=2, tee_spl=1, snp_spl=5, ucode_spl=42, fmc_spl=7)
    tk, tv, ta, tr, tfp, tcrl, _ = _make_snp_chain(tcb=turin_tcb, is_turin=True)
    rep_turin = _build_signed_snp_report(rd, meas, tk, reported_tcb=turin_tcb, is_turin=True)
    assert parse_sev_snp_report(rep_turin).reported_tcb == turin_tcb
    assert verify_sev_snp_cert_chain_and_signature(
        rep_turin, tv, ta, tr, expected_ark_sha256=tfp, min_tcb=turin_tcb, crls=[tcrl], min_rsa_bits=2048,
    ) is None

    bad_fam_rep = _build_signed_snp_report(rd, meas, vcek_key, version=3, cpuid_fam_id=0x1B)
    with pytest.raises(ValueError, match="CPUID family"):
        parse_sev_snp_report(bad_fam_rep)

    # 5. PKCS#1v1.5, revoked VCEK (ASK CRL), revoked ASK (ARK CRL), expired CRL, MASK_CHIP_KEY, AUTHOR_KEY_EN, all-zero chip_id
    k15, v15, a15, r15, fp15, crl15, _ = _make_snp_chain(use_pkcs1v15_on_vcek=True)
    assert "RSASSA-PSS" in (verify_sev_snp_cert_chain_and_signature(
        _build_signed_snp_report(rd, meas, k15), v15, a15, r15, expected_ark_sha256=fp15,
        min_tcb=good_tcb, crls=[crl15], min_rsa_bits=2048,
    ) or "")

    krev, vrev, arev, rrev, fprev, crl_rev_vcek, _ = _make_snp_chain(revoke_vcek=True)
    assert "VCEK certificate is revoked" in (verify_sev_snp_cert_chain_and_signature(
        _build_signed_snp_report(rd, meas, krev), vrev, arev, rrev, expected_ark_sha256=fprev,
        min_tcb=good_tcb, crls=[crl_rev_vcek], min_rsa_bits=2048,
    ) or "")

    karev, varev, aarev, rarev, fparev, _, crl_rev_ask = _make_snp_chain(revoke_ask=True)
    assert "ASK certificate is revoked" in (verify_sev_snp_cert_chain_and_signature(
        _build_signed_snp_report(rd, meas, karev), varev, aarev, rarev, expected_ark_sha256=fparev,
        min_tcb=good_tcb, crls=[crl_rev_ask], min_rsa_bits=2048,
    ) or "")

    kexp, vexp, aexp, rexp, fpexp, crl_exp, _ = _make_snp_chain(expired_crl=True)
    assert "expired" in (verify_sev_snp_cert_chain_and_signature(
        _build_signed_snp_report(rd, meas, kexp), vexp, aexp, rexp, expected_ark_sha256=fpexp,
        min_tcb=good_tcb, crls=[crl_exp], min_rsa_bits=2048,
    ) or "")

    for needle, kw in (
        ("MASK_CHIP_KEY", {"mask_chip_key": True}),
        ("AUTHOR_KEY_EN", {"author_key_en": True}),
        ("all-zero", {"chip_id": b"\x00" * 64}),
    ):
        err = verify_sev_snp_cert_chain_and_signature(
            _build_signed_snp_report(rd, meas, vcek_key, **kw),
            vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp,
            min_tcb=good_tcb, crls=[ask_crl], min_rsa_bits=2048,
        )
        assert err is not None and needle in err

    # 6. Both policy.SMT=1 AND platform_info.SMT_EN=1 rejected in verify_attestation_document
    for smt_kw in ({"smt": True}, {"platform_smt_en": True}):
        smt_ident = EnclaveIdentity(
            {"name": "m"}, hashlib.sha256(b"m").hexdigest(), eos_ids=[0],
            quote_provider=lambda d, kw=smt_kw: ("sev-snp", _build_signed_snp_report(d, meas, vcek_key, **kw), b""),
        )
        res_smt = verify_attestation_document(
            smt_ident.attestation_document(),
            expected_model_sha256=hashlib.sha256(b"m").hexdigest(),
            expected_snp_measurement_hex=meas.hex(),
            allow_unverified_quote_signature=True,
        )
        assert not res_smt.ok and any("SMT" in p for p in res_smt.problems)


def test_h1_h4_h5_m1_m3_e2ee_replay_eviction_pow2_padding_smuggling_and_eos():
    """Round 2+3 E2EE/HTTP hardening: exact pow2 padding, replay 400-eviction resistance, ts window, smuggling, eos_ids."""
    model = ToyLM(weights_seed=7)
    model_sha = hashlib.sha256(b"toy-lm-seed-7").hexdigest()
    meas = bytes.fromhex("ab" * 48)
    good_tcb = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115)
    vcek_key, vcek_pem, ask_pem, ark_pem, ark_fp, ask_crl, _ = _make_snp_chain(tcb=good_tcb)

    # Fix H4: missing eos_ids on EnclaveIdentity rejected fail-closed at TeeEnclaveServer.__init__
    ident_no_eos = EnclaveIdentity({"name": "toy-lm"}, model_sha, allow_unattested_dev=True)
    with pytest.raises(ValueError, match="eos_ids"):
        TeeEnclaveServer(VerifiableProvider(model, ident_no_eos.signer, ident_no_eos.model_info), ident_no_eos)

    ident = EnclaveIdentity(
        {"name": "toy-lm"},
        model_sha,
        eos_ids=model.eos_ids,
        n_vocab=model.n_vocab,
        quote_provider=lambda rd: ("sev-snp", _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb), b""),
    )
    provider = VerifiableProvider(model, ident.signer, ident.model_info)
    srv = TeeEnclaveServer(provider, ident).start_background()
    try:
        # Plaintext http:// rejected by default
        with pytest.raises(ValueError, match="plaintext http:// rejected"):
            TeeVerifyingClient(srv.base_url, expected_model_sha256=model_sha, expected_snp_measurement_hex=meas.hex())

        client = TeeVerifyingClient(
            srv.base_url,
            expected_model_sha256=model_sha,
            expected_snp_measurement_hex=meas.hex(),
            allow_http_local=True,
            signature_verifier=lambda _t, q, _a: verify_sev_snp_cert_chain_and_signature(
                q, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp,
                min_tcb=good_tcb, crls=[ask_crl], min_rsa_bits=2048,
            ),
        )
        out = client.chat_completion(
            prompt_ids=[3, 5, 7, 11],
            spec=SamplingSpec(mode="gumbel", temperature=0.7, top_k=20, seed=123),
            max_tokens=16,
        )
        assert out["attestation"].ok and out["receipt_check"].ok

        # Fix M3: Exact power-of-2 plaintext length on BOTH request & response!
        now_s = int(time.time())
        env, resp_key, resp_aad = seal_request(
            {"prompt_ids": [3, 5], "max_tokens": 4, "client_nonce": "0123456789abcdef0123456789abcdef", "ts": now_s},
            ident.hpke_pub, ident.report_data,
        )
        assert len(base64.b64decode(env["ciphertext"])) - 16 == MIN_POW2_PAD_BYTES  # exact 4096B!
        big_env, _, _ = seal_request({"prompt_ids": [1] * 2500, "ts": now_s}, ident.hpke_pub, ident.report_data)
        big_pt_len = len(base64.b64decode(big_env["ciphertext"])) - 16
        assert big_pt_len > MIN_POW2_PAD_BYTES and (big_pt_len & (big_pt_len - 1)) == 0

        req1 = urllib.request.Request(
            f"{srv.base_url}/v1/tee/chat/completions", data=json.dumps(env).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req1, timeout=5) as r1:
            sealed = json.loads(r1.read())
            resp_pt_len = len(base64.b64decode(sealed["ciphertext"])) - 16
            assert resp_pt_len >= MIN_POW2_PAD_BYTES and (resp_pt_len & (resp_pt_len - 1)) == 0
            assert open_response(sealed, resp_key, resp_aad)["text"] is not None

        # Exact envelope replay rejected
        req2 = urllib.request.Request(
            f"{srv.base_url}/v1/tee/chat/completions", data=json.dumps(env).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e_rep:
            urllib.request.urlopen(req2, timeout=5)
        assert e_rep.value.code == 400

        # Fix H1: invalid 400 requests (stale ts, bad nonce, bool/neg/oob prompt_ids, nested JSON) DO NOT pollute replay cache!
        cache_before = len(srv._seen_replays)
        for bad_payload in [
            {"prompt_ids": [3, 5], "max_tokens": 4, "ts": now_s - 3600},  # stale ts
            {"prompt_ids": [3, 5], "max_tokens": 4, "client_nonce": "bad:nonce", "ts": now_s},
            {"prompt_ids": [True, 5], "max_tokens": 4, "ts": now_s},
            {"prompt_ids": [-1, 5], "max_tokens": 4, "ts": now_s},
            {"prompt_ids": [model.n_vocab + 5], "max_tokens": 4, "ts": now_s},  # out-of-vocab
            {"prompt_ids": [3, 5], "max_tokens": 4, "ts": now_s, "nest": {"a": {"b": {"c": 1}}}},  # nested JSON
        ]:
            benv, _, _ = seal_request(bad_payload, ident.hpke_pub, ident.report_data)
            breq = urllib.request.Request(
                f"{srv.base_url}/v1/tee/chat/completions", data=json.dumps(benv).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as eb:
                urllib.request.urlopen(breq, timeout=5)
            assert eb.value.code == 400
        assert len(srv._seen_replays) == cache_before

        # Fix H5: HTTP Transfer-Encoding smuggling attempt rejected with 400
        with socket.create_connection((srv.host, srv.port), timeout=5) as sock:
            sock.sendall(
                b"POST /v1/tee/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Content-Length: 2\r\n\r\n{}"
            )
            resp_line = sock.recv(256)
            assert b"400" in resp_line

        # Fix M2: malformed attestation docs, bad policy types, and raising signature_verifier return ok=False (never crash)
        assert not verify_attestation_document({"v": "llmverify-tee-v1"}).ok
        bad_doc = dict(ident.attestation_document())
        bad_doc["policy"] = dict(bad_doc["policy"], disk_persistence=True, eos_ids=["bad"], n_vocab="64")
        res_dp = verify_attestation_document(bad_doc, allow_unattested_dev=True)
        assert not res_dp.ok and any("disk_persistence" in p for p in res_dp.problems)
        assert any("eos_ids" in p for p in res_dp.problems) and any("n_vocab" in p for p in res_dp.problems)

        res_exc = verify_attestation_document(
            ident.attestation_document(),
            expected_model_sha256=model_sha,
            expected_snp_measurement_hex=meas.hex(),
            signature_verifier=lambda _t, _q, _a: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        assert not res_exc.ok and any("boom" in p for p in res_exc.problems)

        # Encrypted prompt_text works cleanly inside E2EE envelope (and braces inside strings pass depth check!)
        txt_env, txt_rk, txt_aad = seal_request(
            {"prompt_text": "1 2 3", "max_tokens": 4, "ts": now_s},
            ident.hpke_pub, ident.report_data,
        )
        txt_req = urllib.request.Request(
            f"{srv.base_url}/v1/tee/chat/completions", data=json.dumps(txt_env).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(txt_req, timeout=5) as rtxt:
            dec_txt = open_response(json.loads(rtxt.read()), txt_rk, txt_aad)
            assert isinstance(dec_txt["text"], str) and dec_txt["trace"]["prompt_ids"] == [1, 2, 3]
        # Verify open_request accepts braces/brackets inside string values while rejecting real nested dicts!
        brace_env, _, _ = seal_request({"prompt_text": "code {a:{b:{c:[1,2]}}}", "ts": now_s}, ident.hpke_pub, ident.report_data)
        dec_brace, _, _, _ = open_request(brace_env, ident.hpke_priv, ident.report_data)
        assert dec_brace["prompt_text"] == "code {a:{b:{c:[1,2]}}}"

        # Sequence-bound E2EE SSE streaming: every chunk authenticated & rejects reordering!
        st_env, st_rk, st_aad = seal_request(
            {"prompt_ids": [3, 5], "max_tokens": 4, "stream": True, "ts": now_s},
            ident.hpke_pub, ident.report_data,
        )
        st_req = urllib.request.Request(
            f"{srv.base_url}/v1/tee/chat/completions", data=json.dumps(st_env).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        chunks = []
        with urllib.request.urlopen(st_req, timeout=5) as rst:
            assert "text/event-stream" in rst.headers.get("Content-Type", "")
            raw_sse = rst.read().decode("utf-8")
        for line in raw_sse.splitlines():
            if line.startswith("data: "):
                chunks.append(json.loads(line[6:]))
        assert len(chunks) >= 2
        # Verify sequence binding rejects out-of-order decryption & invalid seq bounds
        with pytest.raises(ValueError, match="unexpected stream chunk seq"):
            open_stream_chunk(chunks[1], st_rk, st_aad, 0)
        with pytest.raises(ValueError, match="uint32"):
            open_stream_chunk(chunks[0], st_rk, st_aad, -1)
        # Verify unknown keys in decrypted request rejected fail-closed (R6 M1)
        unk_env, _, _ = seal_request({"prompt_ids": [1], "ts": now_s, "evil_blob": [1, 2, 3]}, ident.hpke_pub, ident.report_data)
        with pytest.raises(ValueError, match="unknown keys"):
            open_request(unk_env, ident.hpke_priv, ident.report_data)
        dec_chunks = [open_stream_chunk(c, st_rk, st_aad, idx) for idx, c in enumerate(chunks)]
        assert all(c["type"] == "delta" for c in dec_chunks[:-1])
        assert dec_chunks[-1]["type"] == "done" and isinstance(dec_chunks[-1]["receipt"], dict)

        # Fix L1: open_response rejects malformed schema / extra fields
        with pytest.raises(ValueError, match="malformed"):
            open_response({"v": "llmverify-tee-v1", "nonce": "AA==", "ciphertext": "AA==", "extra": 1}, resp_key, resp_aad)
    finally:
        srv.close()


def test_r4_amd_kds_compat_turin_8b_hwid_heap_replay_eos_pin_and_loopback():
    """Round-4 fixes: live AMD KDS VCEK without KeyUsage, Turin 8B hwID, cert_chain split, min-heap replay, strict pins."""
    # 1. R4 C1 + C2 + Interop-1: Real AMD KDS omits KeyUsage on VCEK, uses 8B hwID on Turin, concatenates ASK+ARK PEM
    turin_tcb = SnpTcbVersion(bl_spl=2, tee_spl=1, snp_spl=5, ucode_spl=42, fmc_spl=7)
    tk, tv, ta, tr, tfp, _, tark_crl = _make_snp_chain(tcb=turin_tcb, is_turin=True, omit_vcek_key_usage=True)
    ask_split, ark_split = parse_amd_cert_chain(ta + tr)
    rd = hashlib.sha512(b"turin-r4").digest()
    meas = bytes.fromhex("ef" * 48)
    rep_turin = _build_signed_snp_report(rd, meas, tk, reported_tcb=turin_tcb, is_turin=True)
    assert verify_sev_snp_cert_chain_and_signature(
        rep_turin, tv, ask_split, ark_split, expected_ark_sha256=tfp,
        min_tcb=turin_tcb, crls=[tark_crl], min_rsa_bits=2048,
    ) is None
    # Non-zero trailing bytes in Turin 64B chip_id rejected
    bad_turin_rep = _build_signed_snp_report(
        rd, meas, tk, chip_id=bytes(range(1, 9)) + b"\x01" + b"\x00" * 55, reported_tcb=turin_tcb, is_turin=True
    )
    assert "trailing" in (verify_sev_snp_cert_chain_and_signature(
        bad_turin_rep, tv, ask_split, ark_split, expected_ark_sha256=tfp,
        min_tcb=turin_tcb, crls=[tark_crl], min_rsa_bits=2048,
    ) or "")

    # 2. R4 H2: Replay min-heap has ZERO head-of-line blocking when req_ts arrives out-of-order
    model = ToyLM(weights_seed=3)
    msha = hashlib.sha256(b"toy-r4").hexdigest()
    ident = EnclaveIdentity({"name": "toy"}, msha, eos_ids=model.eos_ids, n_vocab=model.n_vocab, allow_unattested_dev=True)
    srv = TeeEnclaveServer(VerifiableProvider(model, ident.signer, ident.model_info), ident)
    try:
        t0 = 1_800_000_000
        assert srv._record_replay_token(b"future-head", t0 + 60, t0) is True
        assert srv._record_replay_token(b"older-entry", t0 - 50, t0) is True
        # At t0 + 20, older-entry (expires at t0 + 10) MUST be pruned even though future-head (expires t0+120) was first!
        assert srv._record_replay_token(b"fresh-entry", t0 + 20, t0 + 20) is True
        assert b"older-entry" not in srv._seen_replays and b"future-head" in srv._seen_replays
    finally:
        # R4 Low-2: close() without start_background() must NOT deadlock!
        srv.close()

    # 3. R4 H3: expected_eos_ids / expected_vocab MUST fail closed when omitted from attestation policy
    ident_no_eos = EnclaveIdentity({"name": "toy"}, msha, allow_unattested_dev=True)
    res_omitted = verify_attestation_document(
        ident_no_eos.attestation_document(),
        expected_model_sha256=msha,
        expected_eos_ids=[0],
        expected_vocab=64,
        allow_unattested_dev=True,
    )
    assert not res_omitted.ok
    assert any("missing required eos_ids" in p for p in res_omitted.problems)
    assert any("missing required n_vocab" in p for p in res_omitted.problems)

    # 4. R4 M1: allow_http_local=True MUST still reject non-loopback http:// URLs!
    with pytest.raises(ValueError, match="loopback only"):
        TeeVerifyingClient("http://remote-attacker.example.com:8080", allow_http_local=True)

    # 5. R4 M2: allow_direct_mrtd_only=True MUST still enforce explicitly pinned RTMR0!
    mrtd, r0, r1, r2, r3 = [bytes.fromhex(h * 48) for h in ("26", "a0", "b1", "c2", "d3")]
    tdx_ident = EnclaveIdentity(
        {"name": "m"}, msha, eos_ids=[0],
        quote_provider=lambda d: ("intel-tdx", _build_synthetic_tdx_quote(d, mrtd, r0, r1, r2, r3), b""),
    )
    res_rtmr = verify_attestation_document(
        tdx_ident.attestation_document(),
        expected_model_sha256=msha,
        expected_tdx_mrtd_hex=mrtd.hex(),
        expected_tdx_rtmr0_hex="ff" * 48,
        allow_direct_mrtd_only=True,
        allow_unverified_quote_signature=True,
    )
    assert not res_rtmr.ok and any("RTMR0 mismatch" in p for p in res_rtmr.problems)


def test_amd_kds_url_bundle_and_cached_verifier():
    """Verify AMD KDS VCEK URL construction (Milan 64B & Turin 8B + fmcSPL), auxblob reuse, and cached verifier."""
    assert set(AMD_ARK_SHA256) == {"Milan", "Genoa", "Turin"}
    assert all(len(v) == 64 for v in AMD_ARK_SHA256.values())

    good_tcb = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115)
    vcek_key, vcek_der, ask_pem, ark_pem, ark_fp, _, ark_crl = _make_snp_chain(tcb=good_tcb)
    rd = hashlib.sha512(b"kds-test").digest()
    meas = bytes.fromhex("55" * 48)
    rep_milan = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb)
    parsed_milan = parse_sev_snp_report(rep_milan)

    milan_url = amd_kds_vcek_url(parsed_milan, "Milan")
    assert f"/Milan/{parsed_milan.chip_id.hex()}?blSPL=03&teeSPL=00&snpSPL=14&ucodeSPL=115" in milan_url
    with pytest.raises(ValueError, match="does not match product"):
        amd_kds_vcek_url(parsed_milan, "Turin")

    turin_tcb = SnpTcbVersion(bl_spl=2, tee_spl=1, snp_spl=5, ucode_spl=42, fmc_spl=7)
    tk, _, _, _, _, _, _ = _make_snp_chain(tcb=turin_tcb, is_turin=True)
    rep_turin = _build_signed_snp_report(rd, meas, tk, reported_tcb=turin_tcb, is_turin=True)
    turin_url = amd_kds_vcek_url(parse_sev_snp_report(rep_turin), "Turin")
    assert f"/Turin/{bytes(range(1, 9)).hex()}?fmcSPL=07&blSPL=02&teeSPL=01&snpSPL=05&ucodeSPL=42" in turin_url

    # Mock AMD KDS fetcher and confirm caching + end-to-end verification via make_amd_sev_snp_verifier
    calls: list[str] = []

    def fake_fetch(url: str) -> bytes:
        calls.append(url)
        if url.endswith("/cert_chain"):
            return ask_pem + ark_pem
        if url.endswith("/crl"):
            return ark_crl
        return vcek_der

    bundle = fetch_amd_kds_bundle(rep_milan, product="Milan", fetcher=fake_fetch)
    assert len(bundle) == 4 and len(calls) == 3

    calls.clear()
    verifier = make_amd_sev_snp_verifier(
        product="Milan", min_tcb=good_tcb, expected_ark_sha256=ark_fp, min_rsa_bits=2048, fetcher=fake_fetch
    )
    assert verifier("sev-snp", rep_milan, b"") is None
    assert len(calls) == 3
    # Second call hits TTL cache (0 network fetches!)
    assert verifier("sev-snp", rep_milan, b"") is None
    assert len(calls) == 3
    assert "cannot verify" in (verifier("intel-tdx", rep_milan, b"") or "")

    # Round-5: bad local report invariants (MASK_CHIP_KEY=1) fail BEFORE hitting AMD KDS (0 extra fetches!)
    bad_rep = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb, mask_chip_key=True)
    calls.clear()
    err_pre = verifier("sev-snp", bad_rep, b"")
    assert err_pre is not None and "MASK_CHIP_KEY" in err_pre and len(calls) == 0

    # Round-5: expired CRL nextUpdate forces immediate cache refresh even before cache_ttl_s!
    _, v_exp, a_exp, r_exp, fp_exp, _, expired_ark_crl = _make_snp_chain(tcb=good_tcb, expired_crl=True)
    calls.clear()

    def expiring_fetch(url: str) -> bytes:
        calls.append(url)
        if url.endswith("/cert_chain"):
            return a_exp + r_exp
        if url.endswith("/crl"):
            return expired_ark_crl
        return v_exp

    v_exp_cb = make_amd_sev_snp_verifier(
        product="Milan", min_tcb=good_tcb, expected_ark_sha256=fp_exp,
        cache_ttl_s=3600.0, min_rsa_bits=2048, fetcher=expiring_fetch,
    )
    assert "expired" in (v_exp_cb("sev-snp", rep_milan, b"") or "")
    first_n = len(calls)
    assert "expired" in (v_exp_cb("sev-snp", rep_milan, b"") or "")
    # Because CRL nextUpdate is already in the past, second call MUST re-fetch CRL rather than serving stale cache!
    assert len(calls) > first_n


def test_round7_hardening():
    """Round-7 fixes: H3 tiny-temp floor, H1 bounded HTTP/headers/431, M1 KDS cache poison & aux fallback, M2 model_name, L1/L2/L6."""
    import socket
    from llmverify.tee import STREAM_DELTA_PAD_BYTES, AMD_CERT_GUID_VCEK_LE
    from llmverify.tee_cli import _drop_privileges

    # 1. R7 H3: extreme tiny temperature (1e-320) rejected before lp/t can overflow to -inf
    with pytest.raises(ValueError, match="temperature >= 1e-4"):
        SamplingSpec(mode="gumbel", temperature=1e-320)
    with pytest.raises(ValueError, match="temperature >= 1e-4"):
        SamplingSpec.from_request({"temperature": 1e-320})
    assert SamplingSpec.from_request({"temperature": 1e-4}).mode == "gumbel"
    assert SamplingSpec.from_request({"temperature": 0.0}).mode == "greedy"

    # 2. R7 L3: streaming delta bucket raised to 1024B
    assert STREAM_DELTA_PAD_BYTES == 1024

    # 3. R7 H2: _drop_privileges rejects root (uid=0)
    with pytest.raises(ValueError, match="non-root"):
        _drop_privileges("root")

    # 4. R7 L6: TeeVerifyingClient rejects embedded URL credentials
    with pytest.raises(ValueError, match="credentials"):
        TeeVerifyingClient("https://user:pass@example.com")

    # 5. R7 M2: model_name committed in policy_sha256 -> report_data; spoofing doc.model.name fails!
    model = ToyLM(weights_seed=3)
    msha = hashlib.sha256(b"toy-r7").hexdigest()
    ident = EnclaveIdentity({"name": "real-model-4b"}, msha, eos_ids=model.eos_ids, n_vocab=model.n_vocab, allow_unattested_dev=True)
    doc = ident.attestation_document()
    assert doc["policy"]["model_name"] == "real-model-4b"
    spoofed = dict(doc)
    spoofed["model"] = {"name": "Fake-Frontier-405B", "sha256": msha}
    res_spoof = verify_attestation_document(spoofed, expected_model_sha256=msha, allow_unattested_dev=True)
    assert not res_spoof.ok and any("model_name" in p for p in res_spoof.problems)

    # 6. R7 H1/L1: Server header, Cache-Control, HEAD, 431 header bomb, strict Content-Length
    srv = TeeEnclaveServer(VerifiableProvider(model, ident.signer, ident.model_info), ident, cors_origin="https://zoan.space").start_background()
    try:
        req = urllib.request.Request(f"{srv.base_url}/v1/tee/attestation", method="HEAD")
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
            assert r.headers.get("Server") == "llmverify-tee"
            assert r.headers.get("Cache-Control") == "no-store"
            assert r.headers.get("X-Content-Type-Options") == "nosniff"
            assert r.headers.get("Vary") == "Origin"

        # Header bomb (> 8 KiB) returns 431
        with socket.create_connection((srv.host, srv.port), timeout=5) as sock:
            sock.sendall(b"GET /v1/tee/attestation HTTP/1.1\r\nHost: x\r\nX-Junk: " + (b"A" * 9000) + b"\r\n\r\n")
            resp_raw = sock.recv(4096)
            assert b"431" in resp_raw

        # Malformed Content-Length (+10 or 1_00) rejected with 400
        for bad_cl in (b"+10", b"1_00"):
            with socket.create_connection((srv.host, srv.port), timeout=5) as sock:
                sock.sendall(
                    b"POST /v1/tee/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: "
                    + bad_cl + b"\r\n\r\n" + b"0" * 10
                )
                resp_raw = sock.recv(4096)
                assert b"400" in resp_raw
    finally:
        srv.close()

    # 7. R7 M1: unverified KDS response MUST NOT poison cache, AND stale/corrupt auxblob VCEK falls back to KDS!
    good_tcb = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115)
    vcek_key, vcek_der, ask_pem, ark_pem, ark_fp, _, ark_crl = _make_snp_chain(tcb=good_tcb)
    _, _, bad_ask_pem, bad_ark_pem, _, _, _ = _make_snp_chain(tcb=good_tcb)
    rd = hashlib.sha512(b"r7-kds").digest()
    meas = bytes.fromhex("77" * 48)
    rep_milan = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb)

    poison_once = {"poison": True}

    def flaky_kds(url: str) -> bytes:
        if url.endswith("/cert_chain"):
            if poison_once["poison"]:
                poison_once["poison"] = False
                return bad_ask_pem + bad_ark_pem
            return ask_pem + ark_pem
        if url.endswith("/crl"):
            return ark_crl
        return vcek_der

    ver = make_amd_sev_snp_verifier(
        product="Milan", min_tcb=good_tcb, expected_ark_sha256=ark_fp,
        cache_ttl_s=3600.0, min_rsa_bits=2048, fetcher=flaky_kds,
    )
    # First call gets poisoned ARK -> fails, MUST NOT cache!
    assert "untrusted ARK" in (ver("sev-snp", rep_milan, b"") or "")
    # Second call gets real ARK -> succeeds immediately!
    assert ver("sev-snp", rep_milan, b"") is None

    # Corrupt auxblob VCEK falls back to KDS and succeeds!
    corrupt_vcek = b"\x30\x03\x02\x01\x00"
    aux_hdr = AMD_CERT_GUID_VCEK_LE + struct.pack("<II", 48, len(corrupt_vcek)) + (b"\x00" * 24)
    assert ver("sev-snp", rep_milan, aux_hdr + corrupt_vcek) is None


def test_round8_hardening():
    """Round-8 fixes: M1 _PrefixedReader.close, M2 strict RFC 9112 parser, M3 KDS preflight & cache-on-bad-quote, version allowlist."""
    import io
    import socket
    from llmverify.tee import _PrefixedReader

    # 1. R8 M1: _PrefixedReader supports close(), closed, read(), read1()
    raw_io = io.BytesIO(b"world")
    pr = _PrefixedReader(b"hello ", raw_io)
    assert not pr.closed
    assert pr.read(6) == b"hello "
    assert pr.read() == b"world"
    pr.close()
    assert pr.closed and raw_io.closed

    # 2. R8 M2: strict RFC 9112 parser rejects space-before-colon, obs-fold, bare LF, bad HTTP version, unknown methods
    model = ToyLM(weights_seed=4)
    msha = hashlib.sha256(b"toy-r8").hexdigest()
    ident = EnclaveIdentity({"name": "r8-model"}, msha, eos_ids=model.eos_ids, n_vocab=model.n_vocab, allow_unattested_dev=True)
    srv = TeeEnclaveServer(VerifiableProvider(model, ident.signer, ident.model_info), ident).start_background()
    try:
        bad_reqs = [
            (b"GET /v1/tee/attestation HTTP/1.1\r\nHost: x\r\nX-Bad : val\r\n\r\n", b"400"),
            (b"GET /v1/tee/attestation HTTP/1.1\r\nHost: x\r\nX-Fold: a\r\n b\r\n\r\n", b"400"),
            (b"GET /v1/tee/attestation HTTP/1.1\r\nHost: x\nX-Bare: y\r\n\r\n", b"400"),
            (b"GET /v1/tee/attestation HTTP/1.999\r\nHost: x\r\n\r\n", b"505"),
            (b"DELETE /v1/tee/attestation HTTP/1.1\r\nHost: x\r\n\r\n", b"405"),
        ]
        for payload, exp_code in bad_reqs:
            with socket.create_connection((srv.host, srv.port), timeout=5) as sock:
                sock.sendall(payload)
                resp_raw = sock.recv(4096)
                assert exp_code in resp_raw, f"Expected {exp_code!r} for {payload!r}, got {resp_raw!r}"
    finally:
        srv.close()

    # 3. R8 INFO: unknown SEV-SNP version 99 rejected
    bad_ver_rep = bytearray(1184)
    struct.pack_into("<I", bad_ver_rep, 0, 99)
    with pytest.raises(ValueError, match="unsupported SEV-SNP report version"):
        parse_sev_snp_report(bytes(bad_ver_rep))

    # 4. R8 M3: bad ECDSA padding rejected BEFORE hitting KDS (0 fetches); bad quote sig STILL caches authentic chain+VCEK; broken auxblob falls back!
    good_tcb = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115)
    vcek_key, vcek_der, ask_pem, ark_pem, ark_fp, _, ark_crl = _make_snp_chain(tcb=good_tcb)
    rd = hashlib.sha512(b"r8-kds").digest()
    meas = bytes.fromhex("88" * 48)
    rep_ok = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb)

    # Non-zero ECDSA padding -> rejected locally with 0 KDS fetches
    rep_bad_pad = bytearray(rep_ok)
    rep_bad_pad[0x2D0] = 1
    kds_calls: list[str] = []

    def counting_kds(url: str) -> bytes:
        kds_calls.append(url)
        if url.endswith("/cert_chain"):
            return ask_pem + ark_pem
        if url.endswith("/crl"):
            return ark_crl
        return vcek_der

    ver = make_amd_sev_snp_verifier(
        product="Milan", min_tcb=good_tcb, expected_ark_sha256=ark_fp,
        cache_ttl_s=3600.0, min_rsa_bits=2048, fetcher=counting_kds,
    )
    assert "high-padding" in (ver("sev-snp", bytes(rep_bad_pad), b"") or "")
    assert len(kds_calls) == 0

    # Bad quote ECDSA sig (flipped bit in signature R) -> caches verified chain + VCEK so 2nd bad quote does 0 extra KDS fetches!
    rep_bad_sig = bytearray(rep_ok)
    rep_bad_sig[0x2A0] ^= 0x01
    assert ver("sev-snp", bytes(rep_bad_sig), b"") is not None
    assert len(kds_calls) == 3
    assert ver("sev-snp", bytes(rep_bad_sig), b"") is not None
    assert len(kds_calls) == 3

    # Syntactically broken auxblob (missing zero terminator) falls back to cached KDS VCEK and passes!
    assert ver("sev-snp", rep_ok, b"\xff" * 48) is None
    assert len(kds_calls) == 3





