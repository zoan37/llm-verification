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
    NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256,
    OPAQUE_DRIVER_VERSION,
    OPAQUE_TAMPER_DETECTION,
    parse_nvidia_spdm_evidence,
    verify_nvidia_gpu_attestation,
    verify_nvidia_payload,
)

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _make_synthetic_chain_and_quote(*, tamper_bytes: bytes | None = None, ca_on_leaf: bool = False):
    """Build a synthetic 3-cert ECDSA-P384 chain and valid SPDM 1.1 quote to test policy/tamper checks."""
    now = datetime.datetime.now(datetime.timezone.utc)
    root_priv = ec.generate_private_key(ec.SECP384R1())
    ica_priv = ec.generate_private_key(ec.SECP384R1())
    leaf_priv = ec.generate_private_key(ec.SECP384R1())

    def _cert(subj_cn: str, iss_cn: str, pub, sign_priv, *, is_ca: bool, key_cert_sign: bool, dig_sig: bool):
        b = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, subj_cn)]))
            .issuer_name(x509.Name([x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, iss_cn)]))
            .public_key(pub)
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=30))
            .add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=True)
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
        return b.sign(sign_priv, hashes.SHA384())

    root_cert = _cert("Fake NVIDIA Root", "Fake NVIDIA Root", root_priv.public_key(), root_priv, is_ca=True, key_cert_sign=True, dig_sig=False)
    ica_cert = _cert("Fake ICA", "Fake NVIDIA Root", ica_priv.public_key(), root_priv, is_ca=True, key_cert_sign=True, dig_sig=False)
    leaf_cert = _cert("GB110 Synthetic", "Fake ICA", leaf_priv.public_key(), ica_priv, is_ca=ca_on_leaf, key_cert_sign=False, dig_sig=True)

    chain_pem = b"".join(c.public_bytes(Encoding.PEM) for c in (leaf_cert, ica_cert, root_cert))
    root_sha = root_cert.fingerprint(hashes.SHA256()).hex()

    nonce = bytes.fromhex("ab" * 32)
    req = bytes([0x11, 0xE0, 0x01, 0xFF]) + nonce + b"\x00"
    # 1 DMTF measurement block (48B SHA-384)
    val = b"\x55" * 48
    dmtf = bytes([0x01]) + struct.pack("<H", len(val)) + val
    block = bytes([1, 0x01]) + struct.pack("<H", len(dmtf)) + dmtf
    meas_len = len(block)
    opaque = struct.pack("<HH", OPAQUE_DRIVER_VERSION, 10) + b"595.91.07\x00"
    if tamper_bytes is not None:
        opaque += struct.pack("<HH", OPAQUE_TAMPER_DETECTION, len(tamper_bytes)) + tamper_bytes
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


def test_real_hopper_gh100_quote_verifies_offline():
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
    assert r.protected_pcie_status == 0xAA
    assert r.nvdec0_status == 0x55


def test_adversarial_tamper_signature_measurement_nonce_and_trailing_bytes():
    fx = _load_fixture("live_blackwell_gpu0.json")
    ev_raw = bytearray(base64.b64decode(fx["ev0"]["evidence"]))

    # 1. Flip 1 bit in hardware ECDSA-P384 signature
    bad_sig = bytearray(ev_raw)
    bad_sig[-1] ^= 0x01
    r1 = verify_nvidia_gpu_attestation(base64.b64encode(bad_sig).decode(), fx["ev0"]["certificate"], expected_nonce_hex=fx["nonce"])
    assert not r1.ok and any("signature invalid" in p for p in r1.problems)

    # 2. Flip 1 bit inside a DMTF measurement block
    bad_meas = bytearray(ev_raw)
    bad_meas[60] ^= 0x80
    r2 = verify_nvidia_gpu_attestation(base64.b64encode(bad_meas).decode(), fx["ev0"]["certificate"], expected_nonce_hex=fx["nonce"])
    assert not r2.ok and any("signature invalid" in p for p in r2.problems)

    # 3. Wrong expected nonce
    r3 = verify_nvidia_gpu_attestation(fx["ev0"]["evidence"], fx["ev0"]["certificate"], expected_nonce_hex="00" * 32)
    assert not r3.ok and any("nonce mismatch" in p for p in r3.problems)

    # 4. Trailing garbage byte appended
    r4 = verify_nvidia_gpu_attestation(base64.b64encode(bytes(ev_raw) + b"\x00").decode(), fx["ev0"]["certificate"], expected_nonce_hex=fx["nonce"])
    assert not r4.ok and any("trailing/truncated" in p for p in r4.problems)

    # 5. Wrong driver / VBIOS / measurement pins
    r5 = verify_nvidia_gpu_attestation(fx["ev0"]["evidence"], fx["ev0"]["certificate"], allowed_driver_versions=["550.00.00"])
    assert not r5.ok and any("driver_version" in p for p in r5.problems)
    r6 = verify_nvidia_gpu_attestation(fx["ev0"]["evidence"], fx["ev0"]["certificate"], allowed_vbios_versions=["00.00.00.00.00"])
    assert not r6.ok and any("vbios_version" in p for p in r6.problems)
    r7 = verify_nvidia_gpu_attestation(fx["ev0"]["evidence"], fx["ev0"]["certificate"], expected_measurements={0: "ff" * 48})
    assert not r7.ok and any("measurement[0]" in p for p in r7.problems)


def test_adversarial_forged_root_ca_tamper_flag_and_leaf_ca_rejected():
    # 1. Forged self-signed root CA rejected against default pinned NVIDIA Device Identity CA
    ev_b64, cert_b64, nonce_hex, fake_root = _make_synthetic_chain_and_quote()
    r_fake = verify_nvidia_gpu_attestation(ev_b64, cert_b64, expected_nonce_hex=nonce_hex)
    assert not r_fake.ok and any("root CA SHA-256 mismatch" in p for p in r_fake.problems)

    # 2. Same synthetic quote passes ONLY when explicitly pinning the synthetic root
    r_ok = verify_nvidia_gpu_attestation(ev_b64, cert_b64, expected_nonce_hex=nonce_hex, expected_root_ca_sha256=fake_root)
    assert r_ok.ok, r_ok.problems

    # 3. Non-zero TAMPER_DETECTION opaque field is rejected fail-closed
    ev_t, cert_t, nonce_t, root_t = _make_synthetic_chain_and_quote(tamper_bytes=b"\x01")
    r_tamper = verify_nvidia_gpu_attestation(ev_t, cert_t, expected_nonce_hex=nonce_t, expected_root_ca_sha256=root_t)
    assert not r_tamper.ok and any("tamper detection" in p for p in r_tamper.problems)

    # 4. Leaf cert with BasicConstraints cA=True is rejected
    ev_ca, cert_ca, nonce_ca, root_ca = _make_synthetic_chain_and_quote(ca_on_leaf=True)
    r_ca = verify_nvidia_gpu_attestation(ev_ca, cert_ca, expected_nonce_hex=nonce_ca, expected_root_ca_sha256=root_ca)
    assert not r_ca.ok and any("cA=True" in p for p in r_ca.problems)


def test_parse_nvidia_spdm_rejects_truncated():
    with pytest.raises(ValueError):
        parse_nvidia_spdm_evidence(b"\x11\xe0" + b"\x00" * 50)
