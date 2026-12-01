"""Unit & adversarial tests for zero-oracle offline AWS Nitro COSE_Sign1 verifier."""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils as asym_utils
from cryptography.hazmat.primitives.serialization import Encoding
from cryptography.x509.oid import NameOID

from llmverify.nitro_attest import (
    AWS_NITRO_ROOT_G1_SHA256,
    COSE_ALG_ES384,
    ZERO_PCR_48,
    _encode_cbor_head,
    encode_cose_sig_structure,
    verify_nitro_attestation,
)

FIXTURES = Path(__file__).parent / "fixtures"
LIVE_NITRO_DOC = FIXTURES / "nitro_attestation_live.cbor"


def _cbor_encode(val) -> bytes:
    """Small CBOR encoder for synthetic adversarial Nitro test vectors."""
    if val is None:
        return b"\xf6"
    if isinstance(val, bool):
        return b"\xf5" if val else b"\xf4"
    if isinstance(val, int):
        if val >= 0:
            return _encode_cbor_head(0, val)
        return _encode_cbor_head(1, -1 - val)
    if isinstance(val, bytes):
        return _encode_cbor_head(2, len(val)) + val
    if isinstance(val, str):
        b = val.encode("utf-8")
        return _encode_cbor_head(3, len(b)) + b
    if isinstance(val, list):
        return _encode_cbor_head(4, len(val)) + b"".join(_cbor_encode(x) for x in val)
    if isinstance(val, dict):
        return _encode_cbor_head(5, len(val)) + b"".join(
            _cbor_encode(k) + _cbor_encode(v) for k, v in val.items()
        )
    raise TypeError(type(val))


def _make_synthetic_nitro(
    *,
    pcr0: bytes = b"\x11" * 48,
    pcr1: bytes = b"\x22" * 48,
    pcr2: bytes = b"\x33" * 48,
    timestamp_ms: int = 1_796_160_000_000,
    inter_ca: bool = True,
    root_path_len: int | None = None,
    unknown_critical_ext: bool = False,
    nonce: bytes | None = b"test-nonce",
):
    now = datetime.datetime.fromtimestamp(timestamp_ms / 1000.0, tz=datetime.timezone.utc)
    nb = now - datetime.timedelta(hours=1)
    na = now + datetime.timedelta(hours=2)

    root_key = ec.generate_private_key(ec.SECP384R1())
    inter_key = ec.generate_private_key(ec.SECP384R1())
    leaf_key = ec.generate_private_key(ec.SECP384R1())

    root_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "synth-nitro-root")])
    inter_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "synth-nitro-inter")])
    leaf_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "synth-nitro-leaf")])

    root_cert = (
        x509.CertificateBuilder()
        .subject_name(root_name)
        .issuer_name(root_name)
        .public_key(root_key.public_key())
        .serial_number(1)
        .not_valid_before(nb)
        .not_valid_after(na)
        .add_extension(x509.BasicConstraints(ca=True, path_length=root_path_len), critical=True)
        .add_extension(
            x509.KeyUsage(True, False, False, False, False, True, True, False, False),
            critical=True,
        )
        .sign(root_key, hashes.SHA384())
    )

    inter_builder = (
        x509.CertificateBuilder()
        .subject_name(inter_name)
        .issuer_name(root_name)
        .public_key(inter_key.public_key())
        .serial_number(2)
        .not_valid_before(nb)
        .not_valid_after(na)
        .add_extension(x509.BasicConstraints(ca=inter_ca, path_length=0 if inter_ca else None), critical=True)
        .add_extension(
            x509.KeyUsage(True, False, False, False, False, True, False, False, False),
            critical=True,
        )
    )
    if unknown_critical_ext:
        inter_builder = inter_builder.add_extension(
            x509.UnrecognizedExtension(x509.ObjectIdentifier("1.3.6.1.4.1.99999.1"), b"\x05\x00"),
            critical=True,
        )
    inter_cert = inter_builder.sign(root_key, hashes.SHA384())

    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(inter_name)
        .public_key(leaf_key.public_key())
        .serial_number(3)
        .not_valid_before(nb)
        .not_valid_after(na)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(True, True, False, False, False, False, False, False, False),
            critical=False,
        )
        .sign(inter_key, hashes.SHA384())
    )

    root_der = root_cert.public_bytes(Encoding.DER)
    inter_der = inter_cert.public_bytes(Encoding.DER)
    leaf_der = leaf_cert.public_bytes(Encoding.DER)
    root_sha = hashlib.sha256(root_der).hexdigest()

    payload = {
        "module_id": "i-synth-enc0001",
        "digest": "SHA384",
        "timestamp": timestamp_ms,
        "pcrs": {0: pcr0, 1: pcr1, 2: pcr2},
        "certificate": leaf_der,
        "cabundle": [root_der, inter_der],
        "public_key": None,
        "user_data": None,
        "nonce": nonce,
    }
    protected_bytes = _cbor_encode({1: COSE_ALG_ES384})
    payload_bytes = _cbor_encode(payload)
    sig_struct = encode_cose_sig_structure(protected_bytes, payload_bytes)
    der_sig = leaf_key.sign(sig_struct, ec.ECDSA(hashes.SHA384()))
    r, s = asym_utils.decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(48, "big") + s.to_bytes(48, "big")
    cose_bytes = _cbor_encode([protected_bytes, {}, payload_bytes, raw_sig])
    return cose_bytes, root_sha


# ── Real Hardware Tests ──────────────────────────────────────────────────────


def test_real_live_nitro_attestation_verifies_offline():
    raw = LIVE_NITRO_DOC.read_bytes()
    res = verify_nitro_attestation(
        raw,
        expected_nonce=b"00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",
    )
    assert res.ok, res.errors
    assert res.cose_sig_ok is True
    assert res.cert_chain_ok is True
    assert res.root_pin_ok is True
    assert res.root_ca_sha256 == AWS_NITRO_ROOT_G1_SHA256
    assert res.digest == "SHA384"
    assert res.chain_len == 5
    assert res.debug_mode is False
    assert len(res.pcrs[0]) == 96


def test_real_nitro_accepts_base64_hex_and_json_wrappers():
    raw = LIVE_NITRO_DOC.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    assert verify_nitro_attestation(b64).ok
    assert verify_nitro_attestation(raw.hex()).ok
    assert verify_nitro_attestation({"attestation_document": b64}).ok
    assert verify_nitro_attestation(json.dumps({"attestation_document": b64})).ok


def test_real_nitro_pcr_pin_match_and_mismatch():
    raw = LIVE_NITRO_DOC.read_bytes()
    res0 = verify_nitro_attestation(raw)
    assert verify_nitro_attestation(raw, expected_pcrs={0: res0.pcrs[0], 2: res0.pcrs[2]}).ok
    bad = verify_nitro_attestation(raw, expected_pcrs={0: "ff" * 48})
    assert not bad.ok
    assert any("PCR0 mismatch" in e for e in bad.errors)


def test_real_nitro_rejects_wrong_nonce():
    raw = LIVE_NITRO_DOC.read_bytes()
    bad = verify_nitro_attestation(raw, expected_nonce=b"wrong-nonce")
    assert not bad.ok
    assert any("nonce mismatch" in e for e in bad.errors)


def test_real_nitro_rejects_tampered_signature_or_payload():
    raw = bytearray(LIVE_NITRO_DOC.read_bytes())
    raw[-5] ^= 0x01
    bad = verify_nitro_attestation(bytes(raw))
    assert not bad.ok
    assert not bad.cose_sig_ok


def test_real_nitro_rejects_wrong_root_pin():
    raw = LIVE_NITRO_DOC.read_bytes()
    bad = verify_nitro_attestation(raw, expected_root_sha256="00" * 32)
    assert not bad.ok
    assert not bad.root_pin_ok


def test_real_nitro_rejects_trailing_bytes():
    raw = LIVE_NITRO_DOC.read_bytes() + b"\x00"
    bad = verify_nitro_attestation(raw)
    assert not bad.ok
    assert any("trailing bytes" in e for e in bad.errors)


# ── Synthetic Adversarial Security Tests ─────────────────────────────────────


def test_synthetic_nitro_rejects_debug_mode_by_default():
    doc, root_sha = _make_synthetic_nitro(pcr0=ZERO_PCR_48)
    bad = verify_nitro_attestation(doc, expected_root_sha256=root_sha)
    assert not bad.ok
    assert bad.debug_mode is True
    assert any("debug mode" in e for e in bad.errors)

    ok = verify_nitro_attestation(doc, expected_root_sha256=root_sha, allow_debug=True)
    assert ok.ok
    assert ok.debug_mode is True


def test_synthetic_nitro_rejects_non_ca_intermediate():
    doc, root_sha = _make_synthetic_nitro(inter_ca=False)
    bad = verify_nitro_attestation(doc, expected_root_sha256=root_sha)
    assert not bad.ok
    assert any("BasicConstraints(ca=True)" in e for e in bad.errors)


def test_synthetic_nitro_rejects_path_len_violation():
    # root has path_length=0, yet has 1 intermediate CA below it
    doc, root_sha = _make_synthetic_nitro(root_path_len=0)
    bad = verify_nitro_attestation(doc, expected_root_sha256=root_sha)
    assert not bad.ok
    assert any("pathLenConstraint" in e for e in bad.errors)


def test_synthetic_nitro_rejects_unknown_critical_extension():
    doc, root_sha = _make_synthetic_nitro(unknown_critical_ext=True)
    bad = verify_nitro_attestation(doc, expected_root_sha256=root_sha)
    assert not bad.ok
    assert any("unrecognized critical" in e for e in bad.errors)


def test_synthetic_nitro_rejects_future_and_expired_timestamps():
    ts = 1_796_160_000_000
    doc, root_sha = _make_synthetic_nitro(timestamp_ms=ts)
    # Valid within freshness window
    assert verify_nitro_attestation(doc, expected_root_sha256=root_sha, now_ms=ts + 10_000, max_age_ms=60_000).ok
    # Future timestamp beyond skew (catches Marlin Oyster future-timestamp bypass!)
    future = verify_nitro_attestation(doc, expected_root_sha256=root_sha, now_ms=ts - 600_000, max_clock_skew_ms=300_000)
    assert not future.ok
    assert any("in the future" in e for e in future.errors)
    # Expired timestamp
    expired = verify_nitro_attestation(doc, expected_root_sha256=root_sha, now_ms=ts + 120_000, max_age_ms=60_000)
    assert not expired.ok
    assert any("expired" in e for e in expired.errors)
