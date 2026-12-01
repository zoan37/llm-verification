"""Unit and adversarial tests for offline NVIDIA Hopper & Blackwell GPU SPDM attestation verification."""

from __future__ import annotations

import base64
import datetime
import json
import pathlib
import struct

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils as asym_utils
from cryptography.hazmat.primitives.serialization import Encoding

from llmverify.gpu_attest import (
    NVIDIA_CORIM_ROOT_CA_SHA256,
    NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256,
    OPAQUE_DRIVER_VERSION,
    OPAQUE_FWID,
    OPAQUE_GPU_INFO,
    OPAQUE_NVDEC0_STATUS,
    OPAQUE_PROJECT,
    OPAQUE_PROTECTED_PCIE_STATUS,
    OPAQUE_SYS_ENABLE_STATUS,
    OPAQUE_TAMPER_DETECTION,
    OPAQUE_VBIOS_VERSION,
    TCG_DICE_BLACKWELL_OID,
    parse_nvidia_spdm_evidence,
    verify_nvidia_gpu_attestation,
    verify_nvidia_payload,
    verify_nvidia_rim_xml,
)

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _der_tlv(tag: int, val: bytes) -> bytes:
    n = len(val)
    if n < 0x80:
        return bytes([tag, n]) + val
    nb = (n.bit_length() + 7) // 8
    return bytes([tag, 0x80 | nb]) + n.to_bytes(nb, "big") + val


def _make_blackwell_dice_ext(fwid_48b: bytes, *, spoof_vendor_fwid: bytes | None = None) -> bytes:
    sha384_oid = bytes.fromhex("608648016503040202")
    fwid_seq = _der_tlv(0x30, _der_tlv(0x06, sha384_oid) + _der_tlv(0x04, fwid_48b))
    vendor = b"NVIDIA" if spoof_vendor_fwid is None else (bytes.fromhex("06096086480165030402020430") + spoof_vendor_fwid)
    body = _der_tlv(0x80, vendor) + _der_tlv(0xA6, fwid_seq)
    return _der_tlv(0x30, body)


def _make_synthetic_chain_and_quote(
    *,
    leaf_cn: str = "GB110 A01 GSP FMC LF",
    tamper_bytes: bytes | None = None,
    ca_on_leaf: bool = False,
    leaf_key_cert_sign: bool = False,
    ica_path_len: int | None = None,
    root_path_len: int | None = None,
    sign_hash=hashes.SHA384(),
    extra_critical_oid: str | None = None,
    pad_duplicate_root: bool = False,
    spoof_vendor_fwid: bytes | None = None,
    omit_dice: bool = False,
    bad_ppcie: int | None = None,
    zero_sys_enable: bool = False,
):
    """Build a synthetic ECDSA-P384 chain and valid SPDM 1.1 quote to exercise all policy & tamper checks."""
    now = datetime.datetime.now(datetime.timezone.utc)
    root_priv = ec.generate_private_key(ec.SECP384R1())
    ica_priv = ec.generate_private_key(ec.SECP384R1())
    leaf_priv = ec.generate_private_key(ec.SECP384R1())
    fwid = b"\x33" * 48

    def _cert(subj_cn: str, iss_cn: str, pub, sign_priv, *, is_ca: bool, path_len: int | None, key_cert_sign: bool, dig_sig: bool, add_dice: bool = False):
        b = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, subj_cn)]))
            .issuer_name(x509.Name([x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, iss_cn)]))
            .public_key(pub)
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=30))
            .add_extension(x509.BasicConstraints(ca=is_ca, path_length=path_len), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=dig_sig,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=key_cert_sign,
                    crl_sign=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
        )
        if add_dice and not omit_dice:
            b = b.add_extension(
                x509.UnrecognizedExtension(
                    TCG_DICE_BLACKWELL_OID,
                    _make_blackwell_dice_ext(fwid, spoof_vendor_fwid=spoof_vendor_fwid),
                ),
                critical=False,
            )
        if extra_critical_oid and is_ca and subj_cn == "Fake ICA":
            b = b.add_extension(x509.UnrecognizedExtension(x509.ObjectIdentifier(extra_critical_oid), b"\x05\x00"), critical=True)
        return b.sign(sign_priv, sign_hash)

    root_cert = _cert("Fake NVIDIA Root", "Fake NVIDIA Root", root_priv.public_key(), root_priv, is_ca=True, path_len=root_path_len, key_cert_sign=True, dig_sig=False)
    ica_cert = _cert("Fake ICA", "Fake NVIDIA Root", ica_priv.public_key(), root_priv, is_ca=True, path_len=ica_path_len, key_cert_sign=True, dig_sig=False)
    leaf_cert = _cert(leaf_cn, "Fake ICA", leaf_priv.public_key(), ica_priv, is_ca=ca_on_leaf, path_len=None, key_cert_sign=leaf_key_cert_sign, dig_sig=True, add_dice=True)

    chain_list = [leaf_cert, ica_cert, root_cert]
    if pad_duplicate_root:
        chain_list.append(root_cert)
    chain_pem = b"".join(c.public_bytes(Encoding.PEM) for c in chain_list)
    root_sha = root_cert.fingerprint(hashes.SHA256()).hex()

    nonce = bytes.fromhex("ab" * 32)
    req = bytes([0x11, 0xE0, 0x01, 0xFF]) + nonce + b"\x00"
    val = b"\x55" * 48
    dmtf = bytes([0x01]) + struct.pack("<H", len(val)) + val
    block = bytes([1, 0x01]) + struct.pack("<H", len(dmtf)) + dmtf
    meas_len = len(block)
    opaque = (
        struct.pack("<HH", OPAQUE_DRIVER_VERSION, 10) + b"595.91.07\x00"
        + struct.pack("<HH", OPAQUE_VBIOS_VERSION, 8) + bytes.fromhex("006410970c000000")
        + struct.pack("<HH", OPAQUE_PROJECT, 5) + b"G540\x00"
        + struct.pack("<HH", OPAQUE_FWID, 48) + fwid
        + struct.pack("<HH", OPAQUE_GPU_INFO, 8) + bytes.fromhex("a001000003000000")
        + struct.pack("<HH", OPAQUE_NVDEC0_STATUS, 1) + b"\xaa"
    )
    if tamper_bytes is not None:
        opaque += struct.pack("<HH", OPAQUE_TAMPER_DETECTION, len(tamper_bytes)) + tamper_bytes
    if bad_ppcie is not None:
        opaque += struct.pack("<HH", OPAQUE_PROTECTED_PCIE_STATUS, 1) + bytes([bad_ppcie])
    if zero_sys_enable:
        opaque += struct.pack("<HH", OPAQUE_SYS_ENABLE_STATUS, 2) + b"\x00\x00"

    resp_body = (
        bytes([0x11, 0x60, 0x00, 0x00, 1, meas_len & 0xFF, (meas_len >> 8) & 0xFF, (meas_len >> 16) & 0xFF])
        + block
        + (b"\xcd" * 32)
        + struct.pack("<H", len(opaque))
        + opaque
    )
    signed_data = req + resp_body
    der_sig = leaf_priv.sign(signed_data, ec.ECDSA(hashes.SHA384()))
    r, s = asym_utils.decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(48, "big") + s.to_bytes(48, "big")
    ev_b64 = base64.b64encode(signed_data + raw_sig).decode("ascii")
    cert_b64 = base64.b64encode(chain_pem).decode("ascii")
    return ev_b64, cert_b64, nonce.hex(), root_sha


def test_real_blackwell_gb110_quote_verifies_offline():
    fx = _load_fixture("live_blackwell_gpu0.json")
    res = verify_nvidia_gpu_attestation(
        fx["ev0"]["evidence"],
        fx["ev0"]["certificate"],
        arch=fx["arch"],
        expected_nonce_hex=fx["nonce"],
        allowed_driver_versions=["595.91.07"],
        allowed_vbios_versions=["97.10.64.00.0C"],
    )
    assert res.ok, res.problems
    assert res.arch == "BLACKWELL"
    assert res.root_ca_sha256 == NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256
    assert res.chain_len == 5
    assert res.chip_info == "GB110"
    assert res.project == "G540-0216"
    assert res.driver_version == "595.91.07"
    assert res.vbios_version == "97.10.64.00.0C"
    assert res.num_measurements == 64
    assert res.dice_fwid_verified is True
    assert res.sys_enable_status_hex == "0707"
    assert res.feature_flag_hex == "0100"


def test_real_hopper_gh100_quote_verifies_offline_including_dice_fwid():
    fx = _load_fixture("live_hopper_gpu0.json")
    ok, results, probs = verify_nvidia_payload(
        {"nonce": fx["nonce"], "arch": fx["arch"], "evidence_list": [fx["ev0"]]},
        expected_nonce_hex=fx["nonce"],
        allowed_driver_versions=["595.58.03"],
        allowed_vbios_versions=["96.00.CF.00.02"],
    )
    assert ok, probs
    assert len(results) == 1
    r = results[0]
    assert r.arch == "HOPPER"
    assert r.root_ca_sha256 == NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256
    assert r.chain_len == 5
    assert r.project == "G520-0280"
    assert r.num_measurements == 64
    assert r.dice_fwid_verified is True
    assert r.protected_pcie_status == 0xAA
    assert r.nvdec0_status == 0x55
    assert r.feature_flag_hex == "0200"


def test_adversarial_multi_gpu_duplicate_and_arch_spoofing_rejected():
    fx_hop = _load_fixture("live_hopper_gpu0.json")
    # C2: Duplicate quote [ev0, ev0] cannot satisfy min_gpus=2
    ok_dup, _, probs_dup = verify_nvidia_payload(
        {"nonce": fx_hop["nonce"], "arch": "HOPPER", "evidence_list": [fx_hop["ev0"], fx_hop["ev0"]]},
        expected_nonce_hex=fx_hop["nonce"],
        min_gpus=2,
    )
    assert not ok_dup and any("duplicate GPU leaf" in p for p in probs_dup)

    # H3: Claiming Hopper quote is BLACKWELL fails cross-check
    r_arch = verify_nvidia_gpu_attestation(
        fx_hop["ev0"]["evidence"], fx_hop["ev0"]["certificate"], arch="BLACKWELL", expected_nonce_hex=fx_hop["nonce"]
    )
    assert not r_arch.ok and any("disagrees with hardware-attested" in p for p in r_arch.problems)


def test_adversarial_tamper_signature_measurement_nonce_and_trailing_bytes():
    fx = _load_fixture("live_blackwell_gpu0.json")
    ev_raw = bytearray(base64.b64decode(fx["ev0"]["evidence"]))

    bad_sig = bytearray(ev_raw)
    bad_sig[-1] ^= 0x01
    r1 = verify_nvidia_gpu_attestation(base64.b64encode(bad_sig).decode(), fx["ev0"]["certificate"], expected_nonce_hex=fx["nonce"])
    assert not r1.ok and any("signature invalid" in p for p in r1.problems)

    bad_meas = bytearray(ev_raw)
    bad_meas[60] ^= 0x80
    r2 = verify_nvidia_gpu_attestation(base64.b64encode(bad_meas).decode(), fx["ev0"]["certificate"], expected_nonce_hex=fx["nonce"])
    assert not r2.ok and any("signature invalid" in p for p in r2.problems)

    r3 = verify_nvidia_gpu_attestation(fx["ev0"]["evidence"], fx["ev0"]["certificate"], expected_nonce_hex="00" * 32)
    assert not r3.ok and any("nonce mismatch" in p for p in r3.problems)

    r4 = verify_nvidia_gpu_attestation(base64.b64encode(bytes(ev_raw) + b"\x00").decode(), fx["ev0"]["certificate"], expected_nonce_hex=fx["nonce"])
    assert not r4.ok and any("trailing/truncated" in p for p in r4.problems)

    r5 = verify_nvidia_gpu_attestation(fx["ev0"]["evidence"], fx["ev0"]["certificate"], allowed_driver_versions=["550.00.00"])
    assert not r5.ok and any("driver_version" in p for p in r5.problems)
    r6 = verify_nvidia_gpu_attestation(fx["ev0"]["evidence"], fx["ev0"]["certificate"], allowed_vbios_versions=["00.00.00.00.00"])
    assert not r6.ok and any("vbios_version" in p for p in r6.problems)
    r7 = verify_nvidia_gpu_attestation(fx["ev0"]["evidence"], fx["ev0"]["certificate"], expected_measurements={0: "ff" * 48})
    assert not r7.ok and any("measurement[0]" in p for p in r7.problems)


def test_adversarial_red_team_x509_dice_and_cc_posture_hardening():
    # Baseline synthetic passes with pinned synthetic root
    ev, cert, nonce, root = _make_synthetic_chain_and_quote()
    assert not verify_nvidia_gpu_attestation(ev, cert, expected_nonce_hex=nonce).ok
    r_ok = verify_nvidia_gpu_attestation(ev, cert, expected_nonce_hex=nonce, expected_root_ca_sha256=root)
    assert r_ok.ok, r_ok.problems

    # H1: DICE vendor substring spoofing ignored; real [6] fwids verified strictly
    ev_sp, cert_sp, nonce_sp, root_sp = _make_synthetic_chain_and_quote(spoof_vendor_fwid=b"\xee" * 48)
    assert verify_nvidia_gpu_attestation(ev_sp, cert_sp, expected_nonce_hex=nonce_sp, expected_root_ca_sha256=root_sp).ok

    # H1: Missing DICE extension fails closed when require_dice_fwid_match=True
    ev_nd, cert_nd, nonce_nd, root_nd = _make_synthetic_chain_and_quote(omit_dice=True)
    r_nd = verify_nvidia_gpu_attestation(ev_nd, cert_nd, expected_nonce_hex=nonce_nd, expected_root_ca_sha256=root_nd)
    assert not r_nd.ok and any("missing required TCG DICE" in p for p in r_nd.problems)

    # H2: pathLenConstraint=0 on root violated by 1 intermediate CA
    ev_pl, cert_pl, nonce_pl, root_pl = _make_synthetic_chain_and_quote(root_path_len=0)
    r_pl = verify_nvidia_gpu_attestation(ev_pl, cert_pl, expected_nonce_hex=nonce_pl, expected_root_ca_sha256=root_pl)
    assert not r_pl.ok and any("pathLenConstraint" in p for p in r_pl.problems)

    # H2: SHA-256 cert signature algorithm rejected (must be ecdsa-with-SHA384)
    ev_h, cert_h, nonce_h, root_h = _make_synthetic_chain_and_quote(sign_hash=hashes.SHA256())
    r_h = verify_nvidia_gpu_attestation(ev_h, cert_h, expected_nonce_hex=nonce_h, expected_root_ca_sha256=root_h)
    assert not r_h.ok and any("ecdsa-with-SHA384" in p for p in r_h.problems)

    # H2: Unrecognized critical extension rejected
    ev_cr, cert_cr, nonce_cr, root_cr = _make_synthetic_chain_and_quote(extra_critical_oid="1.2.3.4.5.6")
    r_cr = verify_nvidia_gpu_attestation(ev_cr, cert_cr, expected_nonce_hex=nonce_cr, expected_root_ca_sha256=root_cr)
    assert not r_cr.ok and any("unrecognized critical extension" in p for p in r_cr.problems)

    # H2: Leaf keyCertSign=True rejected; leaf cA=True rejected
    ev_ku, cert_ku, nonce_ku, root_ku = _make_synthetic_chain_and_quote(leaf_key_cert_sign=True)
    assert not verify_nvidia_gpu_attestation(ev_ku, cert_ku, expected_nonce_hex=nonce_ku, expected_root_ca_sha256=root_ku).ok
    ev_ca, cert_ca, nonce_ca, root_ca = _make_synthetic_chain_and_quote(ca_on_leaf=True)
    assert not verify_nvidia_gpu_attestation(ev_ca, cert_ca, expected_nonce_hex=nonce_ca, expected_root_ca_sha256=root_ca).ok

    # H3: Padded duplicate root [Leaf, ICA, Root, Root] rejected; non-GPU CN (NVSwitch) rejected
    ev_dr, cert_dr, nonce_dr, root_dr = _make_synthetic_chain_and_quote(pad_duplicate_root=True)
    r_dr = verify_nvidia_gpu_attestation(ev_dr, cert_dr, expected_nonce_hex=nonce_dr, expected_root_ca_sha256=root_dr)
    assert not r_dr.ok and any(("duplicate certificate" in p or "self-signed" in p) for p in r_dr.problems)
    ev_sw, cert_sw, nonce_sw, root_sw = _make_synthetic_chain_and_quote(leaf_cn="LS10 NVSwitch FMC")
    r_sw = verify_nvidia_gpu_attestation(ev_sw, cert_sw, expected_nonce_hex=nonce_sw, expected_root_ca_sha256=root_sw)
    assert not r_sw.ok and any("not an NVIDIA Hopper/Blackwell GPU" in p for p in r_sw.problems)

    # C1: Tamper detection (both non-zero AND empty 0-byte), disabled PPCIe (0x55), and zero SYS_ENABLE rejected
    for kw, substr in [
        ({"tamper_bytes": b"\x01"}, "tamper detection"),
        ({"tamper_bytes": b""}, "tamper detection"),
        ({"bad_ppcie": 0x55}, "PROTECTED_PCIE_STATUS"),
        ({"zero_sys_enable": True}, "SYS_ENABLE_STATUS"),
    ]:
        ev_x, cert_x, nonce_x, root_x = _make_synthetic_chain_and_quote(**kw)
        rx = verify_nvidia_gpu_attestation(ev_x, cert_x, expected_nonce_hex=nonce_x, expected_root_ca_sha256=root_x)
        assert not rx.ok and any(substr in p for p in rx.problems), rx.problems


def test_parse_nvidia_spdm_rejects_empty_and_truncated():
    with pytest.raises(ValueError):
        parse_nvidia_spdm_evidence(b"\x11\xe0" + b"\x00" * 50)
    # C1: 0 blocks + 0 opaque bytes rejected
    empty_ev = bytes([0x11, 0xE0, 0x01, 0xFF]) + (b"\x01" * 32) + b"\x00" + bytes([0x11, 0x60, 0x00, 0x00, 0, 0, 0, 0]) + (b"\x02" * 32) + b"\x00\x00" + (b"\x03" * 96)
    with pytest.raises(ValueError, match="zero measurement blocks"):
        parse_nvidia_spdm_evidence(empty_ev)


def test_real_nvidia_signed_rims_verify_and_match_hopper_and_blackwell_quotes():
    hop_drv = (FIXTURES / "NV_GPU_DRIVER_GH100_595.58.03.swidtag").read_bytes()
    hop_vb = (FIXTURES / "NV_GPU_VBIOS_G520_0280_895_9600CF0002.swidtag").read_bytes()
    blk_vb = (FIXTURES / "NV_GPU_VBIOS_G540_0216_887_971064000C.swidtag").read_bytes()

    r_hd = verify_nvidia_rim_xml(hop_drv)
    assert r_hd.ok, r_hd.problems
    assert r_hd.product == "GH100" and r_hd.colloquial_version == "595.58.03"
    assert r_hd.root_ca_sha256 == NVIDIA_CORIM_ROOT_CA_SHA256
    assert len(r_hd.active_measurements) == 22

    r_hv = verify_nvidia_rim_xml(hop_vb)
    assert r_hv.ok, r_hv.problems
    assert r_hv.product == "GH100" and r_hv.colloquial_version == "96.00.CF.00.02"
    assert len(r_hv.active_measurements) == 12

    r_bv = verify_nvidia_rim_xml(blk_vb)
    assert r_bv.ok, r_bv.problems
    assert r_bv.product == "GB110" and r_bv.colloquial_version == "97.10.64.00.0C"
    assert len(r_bv.active_measurements) == 19

    # End-to-end: real Hopper GH100 quote matches 34/34 signed Driver+VBIOS golden registers!
    hop_q = json.loads((FIXTURES / "live_hopper_gpu0.json").read_text())
    res_h = verify_nvidia_gpu_attestation(
        hop_q["ev0"]["evidence"],
        hop_q["ev0"]["certificate"],
        arch="HOPPER",
        expected_nonce_hex=hop_q["nonce"],
        rim_xmls=[hop_drv, hop_vb],
    )
    assert res_h.ok, res_h.problems
    assert res_h.rim_registers_checked == 34 and res_h.rim_registers_matched == 34

    # End-to-end: real Blackwell GB110 quote matches 19/19 signed VBIOS golden registers!
    blk_q = json.loads((FIXTURES / "live_blackwell_gpu0.json").read_text())
    res_b = verify_nvidia_gpu_attestation(
        blk_q["ev0"]["evidence"],
        blk_q["ev0"]["certificate"],
        arch="BLACKWELL",
        expected_nonce_hex=blk_q["nonce"],
        rim_xmls=[blk_vb],
    )
    assert res_b.ok, res_b.problems
    assert res_b.rim_registers_checked == 19 and res_b.rim_registers_matched == 19


def test_adversarial_nvidia_rim_tamper_xsw_xxe_and_cross_product_rejected():
    blk_vb = (FIXTURES / "NV_GPU_VBIOS_G540_0216_887_971064000C.swidtag").read_bytes()
    hop_vb = (FIXTURES / "NV_GPU_VBIOS_G520_0280_895_9600CF0002.swidtag").read_bytes()

    # 1. Tamper 1 hex char in an active golden measurement -> DigestValue mismatch
    tampered = blk_vb.replace(b'Hash0="013c2f7d', b'Hash0="013c2f7e', 1)
    assert tampered != blk_vb
    rt = verify_nvidia_rim_xml(tampered)
    assert not rt.ok and any("DigestValue mismatch" in p for p in rt.problems)

    # 2. Tamper XML-DSig SignatureValue -> ECDSA verification fails
    s_idx = blk_vb.index(b"<ds:SignatureValue>") + len(b"<ds:SignatureValue>")
    flipped_ch = b"A" if blk_vb[s_idx : s_idx + 1] != b"A" else b"B"
    bad_sig = blk_vb[:s_idx] + flipped_ch + blk_vb[s_idx + 1 :]
    assert not verify_nvidia_rim_xml(bad_sig).ok

    # 3. Wrong pinned CoRIM root CA rejected
    assert not verify_nvidia_rim_xml(blk_vb, expected_root_ca_sha256="00" * 32).ok

    # 4. XXE / DOCTYPE injection rejected
    xxe = b'<!DOCTYPE foo [<!ENTITY xxe "bar">]>' + blk_vb
    rx = verify_nvidia_rim_xml(xxe)
    assert not rx.ok and any("DOCTYPE" in p for p in rx.problems)

    # 5. XML Signature Wrapping (duplicate <ds:Signature>) rejected
    sig_start = blk_vb.index(b"<ds:Signature")
    sig_end = blk_vb.index(b"</ds:Signature>") + len(b"</ds:Signature>")
    dup_sig = blk_vb[:sig_end] + blk_vb[sig_start:sig_end] + blk_vb[sig_end:]
    assert not verify_nvidia_rim_xml(dup_sig).ok

    # 6. Cross-product mismatch (passing Hopper VBIOS RIM to Blackwell quote) rejected
    blk_q = json.loads((FIXTURES / "live_blackwell_gpu0.json").read_text())
    rc = verify_nvidia_gpu_attestation(
        blk_q["ev0"]["evidence"],
        blk_q["ev0"]["certificate"],
        arch="BLACKWELL",
        expected_nonce_hex=blk_q["nonce"],
        rim_xmls=[hop_vb],
    )
    assert not rc.ok and any("product" in p for p in rc.problems)
