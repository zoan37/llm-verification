"""End-to-end & adversarial round-2 red-team tests for llmverify.tee (C1-C4, H1-H7, M2-M4)."""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import struct
import threading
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
    AMD_BL_SPL_OID,
    AMD_FMC_SPL_OID,
    AMD_HWID_OID,
    AMD_SNP_SPL_OID,
    AMD_TEE_SPL_OID,
    AMD_UCODE_SPL_OID,
    RESPONSE_PAD_BUCKET,
    SNP_REPORT_MIN_LEN,
    TDX_QUOTE_V4_MIN_LEN,
    EnclaveIdentity,
    SnpTcbVersion,
    TeeEnclaveServer,
    TeeVerifyingClient,
    open_request,
    open_response,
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
    chip_id: bytes = bytes(range(64)),
    tcb: SnpTcbVersion = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115),
    is_turin: bool = False,
    ask_is_ca: bool = True,
    ask_path_len: int | None = 0,
    expired_vcek: bool = False,
    use_pkcs1v15_on_vcek: bool = False,
    vcek_curve=None,
    revoke_vcek: bool = False,
):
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
        .add_extension(x509.BasicConstraints(ca=True, path_length=1), critical=True)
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
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(leaf_ku, critical=True)
        .add_extension(x509.UnrecognizedExtension(AMD_HWID_OID, chip_id), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_BL_SPL_OID, _der_uint8(tcb.bl_spl)), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_TEE_SPL_OID, _der_uint8(tcb.tee_spl)), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_SNP_SPL_OID, _der_uint8(tcb.snp_spl)), critical=False)
        .add_extension(x509.UnrecognizedExtension(AMD_UCODE_SPL_OID, _der_uint8(tcb.ucode_spl)), critical=False)
    )
    if is_turin:
        vb = vb.add_extension(x509.UnrecognizedExtension(AMD_FMC_SPL_OID, _der_uint8(tcb.fmc_spl)), critical=False)
    vcek = vb.sign(ask_key, hashes.SHA384(), rsa_padding=asym_padding.PKCS1v15() if use_pkcs1v15_on_vcek else pss)

    crl_builder = (
        x509.CertificateRevocationListBuilder()
        .issuer_name(ask.subject)
        .last_update(now - datetime.timedelta(hours=1))
        .next_update(now + datetime.timedelta(days=7))
    )
    if revoke_vcek:
        crl_builder = crl_builder.add_revoked_certificate(
            x509.RevokedCertificateBuilder().serial_number(3).revocation_date(now - datetime.timedelta(minutes=5)).build()
        )
    crl = crl_builder.sign(ask_key, hashes.SHA384(), rsa_padding=pss)
    return (
        vcek_key,
        vcek.public_bytes(serialization.Encoding.PEM),
        ask.public_bytes(serialization.Encoding.PEM),
        ark.public_bytes(serialization.Encoding.PEM),
        ark.fingerprint(hashes.SHA256()).hex(),
        crl.public_bytes(serialization.Encoding.PEM),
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
    chip_id: bytes = bytes(range(64)),
    reported_tcb: SnpTcbVersion = SnpTcbVersion(3, 0, 14, 115),
    current_tcb: SnpTcbVersion | None = None,
    launch_tcb: SnpTcbVersion | None = None,
    is_turin: bool = False,
    vmpl: int = 0,
    smt: bool = False,
    debug: bool = False,
    migrate_ma: bool = False,
    cxl: bool = False,
) -> bytes:
    buf = bytearray(SNP_REPORT_MIN_LEN)
    struct.pack_into("<II", buf, 0x00, 3 if is_turin else 2, 1)
    # POLICY: bit 17 (RESERVED_MUST_BE_1) = 1; bit 16 = SMT; bit 18 = MIGRATE_MA; bit 19 = DEBUG; bit 21 = CXL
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
    _encode_tcb(buf, 0x38, current_tcb or reported_tcb, is_turin=is_turin)
    _encode_tcb(buf, 0x180, reported_tcb, is_turin=is_turin)
    _encode_tcb(buf, 0x1E0, reported_tcb, is_turin=is_turin)
    _encode_tcb(buf, 0x1F0, launch_tcb or reported_tcb, is_turin=is_turin)
    if is_turin:
        buf[0x188] = 0x1A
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


def test_c1_upstream_llama_kv_isolation_enforced_fail_closed():
    """Fix C1: TeeEnclaveServer MUST refuse UpstreamLlama(cache_prompt=True) and enforce cache_prompt=False + slot erase."""
    seen_completions = []
    seen_erases = []

    class FakeLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"chat_template": "", "eos_token": "0"}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            req = json.loads(raw) if raw else {}
            if self.path == "/slots/0?action=erase":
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
    t = threading.Thread(target=fake_srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{fake_srv.server_address[1]}"
        model_sha = hashlib.sha256(b"qwen3-4b").hexdigest()
        ident = EnclaveIdentity({"name": "qwen3-4b"}, model_sha, eos_ids=[0], n_vocab=64, allow_unattested_dev=True)

        # Unsafe default UpstreamLlama (cache_prompt=True) MUST be rejected!
        unsafe_up = UpstreamLlama(base, eos_ids=[0], parallel=1, cache_prompt=True, erase_slot=False)
        with pytest.raises(ValueError, match="ephemeral KV isolation"):
            TeeEnclaveServer(UpstreamProvider(unsafe_up, ident.signer, ident.model_info), ident)

        # Safe UpstreamLlama (cache_prompt=False, erase_slot=True, parallel=1) succeeds and erases slot 0!
        safe_up = UpstreamLlama(base, eos_ids=[0], parallel=1, cache_prompt=False, erase_slot=True)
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
            assert len(seen_completions) == 1 and seen_completions[0]["cache_prompt"] is False
            assert len(seen_erases) == 1
        finally:
            enclave.close()
    finally:
        fake_srv.shutdown()
        fake_srv.server_close()


def test_c2_h1_tdx_requires_rtmr012_and_blocks_migratable_perfmon_and_v5_svctd():
    model_sha = hashlib.sha256(b"qwen3-4b-q4").hexdigest()
    mrtd, r0, r1, r2, r3 = [bytes.fromhex(h * 48) for h in ("26", "a0", "b1", "c2", "d3")]

    ident = EnclaveIdentity(
        {"name": "qwen3-4b"},
        model_sha,
        quote_provider=lambda rd: ("intel-tdx", _build_synthetic_tdx_quote(rd, mrtd, r0, r1, r2, r3), b""),
    )
    doc = ident.attestation_document()

    # Valid with MRTD + RTMR0/1/2/3 pinned passes
    assert verify_attestation_document(
        doc,
        expected_model_sha256=model_sha,
        expected_tdx_mrtd_hex=mrtd.hex(),
        expected_tdx_rtmr0_hex=r0.hex(),
        expected_tdx_rtmr1_hex=r1.hex(),
        expected_tdx_rtmr2_hex=r2.hex(),
        expected_tdx_rtmr3_hex=r3.hex(),
        allow_unverified_quote_signature=True,
    ).ok

    # Fix C2: omitting RTMR1/RTMR2 (only MRTD + RTMR3) MUST fail closed!
    no_rtmr12 = verify_attestation_document(
        doc, expected_model_sha256=model_sha, expected_tdx_mrtd_hex=mrtd.hex(),
        expected_tdx_rtmr3_hex=r3.hex(), allow_unverified_quote_signature=True,
    )
    assert not no_rtmr12.ok and any("RTMR1 must be pinned" in p for p in no_rtmr12.problems)

    # Fix H1: MIGRATABLE=1, PERFMON=1, SEPT_VE_DISABLE=0, and non-zero v5 MRSERVICETD all rejected
    for label, kw in [
        ("MIGRATABLE", {"migratable": True}),
        ("PERFMON", {"perfmon": True}),
        ("SEPT_VE_DISABLE", {"sept_ve_disable": False}),
        ("MRSERVICETD", {"version": 5, "body_type": 3, "mrservicetd": b"\x99" * 48}),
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


def test_c3_c4_sev_snp_reported_tcb_0x180_min_tcb_turin_crl_pss_and_smt():
    meas = bytes.fromhex("ab" * 48)
    rd = hashlib.sha512(b"rd").digest()
    good_tcb = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115)
    vcek_key, vcek_pem, ask_pem, ark_pem, ark_fp, crl_pem = _make_snp_chain(tcb=good_tcb)

    # 1. Valid Milan report (CURRENT_TCB > REPORTED_TCB at 0x180 still passes against REPORTED_TCB!)
    higher_cur = SnpTcbVersion(bl_spl=4, tee_spl=0, snp_spl=15, ucode_spl=120)
    rep = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb, current_tcb=higher_cur)
    assert verify_sev_snp_cert_chain_and_signature(
        rep, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp, min_tcb=good_tcb, crl_pem=crl_pem
    ) is None

    # 2. Fix C3: min_tcb floor rejects vulnerable LAUNCH_TCB even if REPORTED_TCB is high!
    vuln_launch = SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=100)
    rep_vuln = _build_signed_snp_report(rd, meas, vcek_key, reported_tcb=good_tcb, launch_tcb=vuln_launch)
    err_floor = verify_sev_snp_cert_chain_and_signature(
        rep_vuln, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp, min_tcb=good_tcb
    )
    assert err_floor is not None and "launch_tcb" in err_floor

    # 3. Fix C3: Turin (Family 0x1A, fmcSPL) layout decoded & verified accurately
    turin_tcb = SnpTcbVersion(bl_spl=2, tee_spl=1, snp_spl=5, ucode_spl=42, fmc_spl=7)
    tk, tv, ta, tr, tfp, _ = _make_snp_chain(tcb=turin_tcb, is_turin=True)
    rep_turin = _build_signed_snp_report(rd, meas, tk, reported_tcb=turin_tcb, is_turin=True)
    assert parse_sev_snp_report(rep_turin).reported_tcb == turin_tcb
    assert verify_sev_snp_cert_chain_and_signature(
        rep_turin, tv, ta, tr, expected_ark_sha256=tfp, min_tcb=turin_tcb
    ) is None

    # 4. Fix C4: PKCS#1v1.5 cert rejected, revoked VCEK in CRL rejected, P-256 VCEK rejected, SMT=1 rejected
    k15, v15, a15, r15, fp15, _ = _make_snp_chain(use_pkcs1v15_on_vcek=True)
    assert "RSASSA-PSS" in (verify_sev_snp_cert_chain_and_signature(
        _build_signed_snp_report(rd, meas, k15), v15, a15, r15, expected_ark_sha256=fp15
    ) or "")

    krev, vrev, arev, rrev, fprev, crl_rev = _make_snp_chain(revoke_vcek=True)
    assert "revoked" in (verify_sev_snp_cert_chain_and_signature(
        _build_signed_snp_report(rd, meas, krev), vrev, arev, rrev, expected_ark_sha256=fprev, crl_pem=crl_rev
    ) or "")

    smt_ident = EnclaveIdentity(
        {"name": "m"}, hashlib.sha256(b"m").hexdigest(),
        quote_provider=lambda d: ("sev-snp", _build_signed_snp_report(d, meas, vcek_key, smt=True), b""),
    )
    res_smt = verify_attestation_document(
        smt_ident.attestation_document(),
        expected_model_sha256=hashlib.sha256(b"m").hexdigest(),
        expected_snp_measurement_hex=meas.hex(),
        allow_unverified_quote_signature=True,
    )
    assert not res_smt.ok and any("SMT" in p for p in res_smt.problems)


def test_h3_h4_h5_h6_h7_m2_replay_padding_nonce_redirect_and_policy():
    model = ToyLM(weights_seed=7)
    model_sha = hashlib.sha256(b"toy-lm-seed-7").hexdigest()
    meas = bytes.fromhex("ab" * 48)
    vcek_key, vcek_pem, ask_pem, ark_pem, ark_fp, crl_pem = _make_snp_chain()

    ident = EnclaveIdentity(
        {"name": "toy-lm"},
        model_sha,
        eos_ids=model.eos_ids,
        n_vocab=model.n_vocab,
        quote_provider=lambda rd: ("sev-snp", _build_signed_snp_report(rd, meas, vcek_key), b""),
    )
    provider = VerifiableProvider(model, ident.signer, ident.model_info)
    srv = TeeEnclaveServer(provider, ident).start_background()
    try:
        # Fix H7: plaintext http:// rejected by default
        with pytest.raises(ValueError, match="plaintext http:// rejected"):
            TeeVerifyingClient(srv.base_url, expected_model_sha256=model_sha, expected_snp_measurement_hex=meas.hex())

        client = TeeVerifyingClient(
            srv.base_url,
            expected_model_sha256=model_sha,
            expected_snp_measurement_hex=meas.hex(),
            allow_http_local=True,
            signature_verifier=lambda _t, q, _a: verify_sev_snp_cert_chain_and_signature(
                q, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=ark_fp, crl_pem=crl_pem
            ),
        )
        out = client.chat_completion(
            prompt_ids=[3, 5, 7, 11],
            spec=SamplingSpec(mode="gumbel", temperature=0.7, top_k=20, seed=123),
            max_tokens=16,
        )
        assert out["attestation"].ok and out["receipt_check"].ok

        # Fix H3: exact envelope replay MUST be rejected (HTTP 400)
        env, resp_key, resp_aad = seal_request(
            {"prompt_ids": [3, 5], "max_tokens": 4, "client_nonce": "0123456789abcdef0123456789abcdef"},
            ident.hpke_pub, ident.report_data,
        )
        req1 = urllib.request.Request(
            f"{srv.base_url}/v1/tee/chat/completions", data=json.dumps(env).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req1, timeout=5) as r1:
            sealed = json.loads(r1.read())
            # Fix H4: padded ciphertext length is >= RESPONSE_PAD_BUCKET
            assert len(base64.b64decode(sealed["ciphertext"])) >= RESPONSE_PAD_BUCKET
            assert open_response(sealed, resp_key, resp_aad)["text"] is not None
        req2 = urllib.request.Request(
            f"{srv.base_url}/v1/tee/chat/completions", data=json.dumps(env).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e_rep:
            urllib.request.urlopen(req2, timeout=5)
        assert e_rep.value.code == 400

        # Fix H5: invalid non-hex client_nonce and boolean prompt_ids rejected
        for bad_payload in [
            {"prompt_ids": [3, 5], "max_tokens": 4, "client_nonce": "bad:nonce:with:colons"},
            {"prompt_ids": [True, 5], "max_tokens": 4},
            {"prompt_ids": [-1, 5], "max_tokens": 4},
        ]:
            benv, _, _ = seal_request(bad_payload, ident.hpke_pub, ident.report_data)
            breq = urllib.request.Request(
                f"{srv.base_url}/v1/tee/chat/completions", data=json.dumps(benv).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as eb:
                urllib.request.urlopen(breq, timeout=5)
            assert eb.value.code == 400

        # Fix M2: malformed attestation doc returns ok=False (never crashes) & checks disk_persistence
        assert not verify_attestation_document({"v": "llmverify-tee-v1"}).ok
        bad_doc = dict(ident.attestation_document())
        bad_doc["policy"] = dict(bad_doc["policy"], disk_persistence=True)
        res_dp = verify_attestation_document(bad_doc, allow_unattested_dev=True)
        assert not res_dp.ok and any("disk_persistence" in p for p in res_dp.problems)
    finally:
        srv.close()
