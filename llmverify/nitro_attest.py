"""Zero-oracle offline AWS Nitro Enclaves CBOR/COSE_Sign1 cryptographic verifier.

Verifies raw AWS Nitro Enclave attestation documents (RFC 8152 COSE_Sign1 with
ES384 / ECDSA-P384-SHA384 over an RFC 8949 CBOR payload) 100% locally against
the pinned official AWS Nitro Enclaves Root-G1 CA (`641a0321...f79bb5b`) with
NO external oracle or third-party CBOR library required:

  1. Strict pure-Python RFC 8949 CBOR decoder (definite & indefinite lengths,
     exact byte consumption with trailing-byte rejection, depth limit) and
     canonical RFC 8152 Sig_structure CBOR encoder (`["Signature1", protected,
     b"", payload]`).
  2. Strict COSE_Sign1 envelope validation:
       - 4-element CBOR array (optionally tagged 18)
       - Protected header map `{1: -35}` (`alg == ES384`)
       - 96-byte raw IEEE P1363 signature `(r || s)` with `0 < r, s < n_P384`
  3. Strict AWS Nitro attestation payload validation:
       - Required fields: `module_id` (non-empty str), `digest == "SHA384"`,
         `timestamp` (ms since epoch), `pcrs` (dict of int -> 48-byte SHA-384),
         `certificate` (leaf DER), `cabundle` (root -> ... -> instance CA DERs)
       - Rejects debug-mode enclaves (all-zero `PCR0`, `PCR1`, or `PCR2`)
         fail-closed unless `allow_debug=True`
       - Optional freshness window (`now_ms`, `max_age_ms`, `max_clock_skew_ms`)
         explicitly rejecting future timestamps
       - Optional pinning of `expected_nonce`, `expected_pcrs`,
         `expected_public_key`, and `expected_user_data`
  4. Strict RFC 5280 X.509 ECDSA-P384 chain verification (`AWS Nitro Root-G1`
     -> regional/zonal/instance CAs -> enclave leaf):
       - Root SHA-256 pinned to `AWS_NITRO_ROOT_G1_SHA256` (fail-closed)
       - Exact `subject == issuer` linkage + root self-signature
       - `SECP384R1` keys & `ecdsa-with-SHA384` signature OID on every cert
       - `BasicConstraints(ca=True)` + `path_length` enforcement +
         `KeyUsage(key_cert_sign=True)` on every CA
       - `BasicConstraints(ca=False)` + `KeyUsage(digital_signature=True)` and
         NOT `key_cert_sign` on leaf
       - Validity window checked at attestation `timestamp` (and optional `now_ms`)
       - Rejection of unrecognized critical X.509 extensions
  5. COSE_Sign1 ES384 signature verification against leaf P-384 public key.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils as asym_utils
from cryptography.hazmat.primitives.serialization import Encoding
from cryptography.x509.oid import ExtensionOID, SignatureAlgorithmOID

# Official AWS Nitro Enclaves Root-G1 CA DER SHA-256 fingerprint
# (CN=aws.nitro-enclaves, OU=AWS, O=Amazon, C=US)
AWS_NITRO_ROOT_G1_SHA256 = (
    "641a0321a3e244efe456463195d606317ed7cdcc3c1756e09893f3c68f79bb5b"
)

COSE_ALG_ES384 = -35
COSE_TAG_SIGN1 = 18
PCR_SHA384_LEN = 48
ZERO_PCR_48 = b"\x00" * PCR_SHA384_LEN
P384_ORDER = (
    0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
)

ALLOWED_CRITICAL_EXT_OIDS = frozenset({
    ExtensionOID.BASIC_CONSTRAINTS,
    ExtensionOID.KEY_USAGE,
})

_MAX_CBOR_DEPTH = 32


# ── Minimal strict RFC 8949 CBOR decoder & encoder ───────────────────────────


class CborDecodeError(ValueError):
    """Raised on malformed or unsupported CBOR input."""


def _read_cbor_uint(data: bytes, pos: int, ai: int) -> Tuple[int, int]:
    if ai < 24:
        return ai, pos
    if ai == 24:
        if pos + 1 > len(data):
            raise CborDecodeError("truncated 1-byte uint")
        return data[pos], pos + 1
    if ai == 25:
        if pos + 2 > len(data):
            raise CborDecodeError("truncated 2-byte uint")
        return int.from_bytes(data[pos : pos + 2], "big"), pos + 2
    if ai == 26:
        if pos + 4 > len(data):
            raise CborDecodeError("truncated 4-byte uint")
        return int.from_bytes(data[pos : pos + 4], "big"), pos + 4
    if ai == 27:
        if pos + 8 > len(data):
            raise CborDecodeError("truncated 8-byte uint")
        return int.from_bytes(data[pos : pos + 8], "big"), pos + 8
    raise CborDecodeError(f"invalid CBOR additional info {ai}")


def _decode_cbor_item(data: bytes, pos: int, depth: int = 0) -> Tuple[Any, int]:
    if depth > _MAX_CBOR_DEPTH:
        raise CborDecodeError("CBOR nesting depth exceeded")
    if pos >= len(data):
        raise CborDecodeError("unexpected end of CBOR input")
    initial = data[pos]
    pos += 1
    major = initial >> 5
    ai = initial & 0x1F

    if major == 0:
        return _read_cbor_uint(data, pos, ai)
    if major == 1:
        val, pos = _read_cbor_uint(data, pos, ai)
        return -1 - val, pos
    if major == 2:
        if ai == 31:
            chunks = []
            while True:
                if pos >= len(data):
                    raise CborDecodeError("unterminated indefinite byte string")
                if data[pos] == 0xFF:
                    return b"".join(chunks), pos + 1
                if (data[pos] >> 5) != 2 or (data[pos] & 0x1F) == 31:
                    raise CborDecodeError("invalid chunk in indefinite byte string")
                chunk, pos = _decode_cbor_item(data, pos, depth + 1)
                chunks.append(chunk)
        n, pos = _read_cbor_uint(data, pos, ai)
        if pos + n > len(data):
            raise CborDecodeError("truncated byte string")
        return data[pos : pos + n], pos + n
    if major == 3:
        if ai == 31:
            chunks = []
            while True:
                if pos >= len(data):
                    raise CborDecodeError("unterminated indefinite text string")
                if data[pos] == 0xFF:
                    return "".join(chunks), pos + 1
                if (data[pos] >> 5) != 3 or (data[pos] & 0x1F) == 31:
                    raise CborDecodeError("invalid chunk in indefinite text string")
                chunk, pos = _decode_cbor_item(data, pos, depth + 1)
                chunks.append(chunk)
        n, pos = _read_cbor_uint(data, pos, ai)
        if pos + n > len(data):
            raise CborDecodeError("truncated text string")
        try:
            return data[pos : pos + n].decode("utf-8"), pos + n
        except UnicodeDecodeError as e:
            raise CborDecodeError(f"invalid UTF-8 in text string: {e}") from e
    if major == 4:
        items = []
        if ai == 31:
            while True:
                if pos >= len(data):
                    raise CborDecodeError("unterminated indefinite array")
                if data[pos] == 0xFF:
                    return items, pos + 1
                item, pos = _decode_cbor_item(data, pos, depth + 1)
                items.append(item)
        n, pos = _read_cbor_uint(data, pos, ai)
        for _ in range(n):
            item, pos = _decode_cbor_item(data, pos, depth + 1)
            items.append(item)
        return items, pos
    if major == 5:
        mapping: Dict[Any, Any] = {}
        if ai == 31:
            while True:
                if pos >= len(data):
                    raise CborDecodeError("unterminated indefinite map")
                if data[pos] == 0xFF:
                    return mapping, pos + 1
                k, pos = _decode_cbor_item(data, pos, depth + 1)
                v, pos = _decode_cbor_item(data, pos, depth + 1)
                if k in mapping:
                    raise CborDecodeError(f"duplicate CBOR map key {k!r}")
                mapping[k] = v
        n, pos = _read_cbor_uint(data, pos, ai)
        for _ in range(n):
            k, pos = _decode_cbor_item(data, pos, depth + 1)
            v, pos = _decode_cbor_item(data, pos, depth + 1)
            if k in mapping:
                raise CborDecodeError(f"duplicate CBOR map key {k!r}")
            mapping[k] = v
        return mapping, pos
    if major == 6:
        tag, pos = _read_cbor_uint(data, pos, ai)
        val, pos = _decode_cbor_item(data, pos, depth + 1)
        return ("__cbor_tag__", tag, val), pos
    if major == 7:
        if ai == 20:
            return False, pos
        if ai == 21:
            return True, pos
        if ai == 22 or ai == 23:
            return None, pos
        raise CborDecodeError(f"unsupported CBOR simple/float value ai={ai}")
    raise CborDecodeError(f"unsupported CBOR major type {major}")


def decode_cbor(data: bytes) -> Any:
    """Strictly decode a single CBOR item and reject trailing bytes."""
    val, end = _decode_cbor_item(data, 0, 0)
    if end != len(data):
        raise CborDecodeError(f"trailing bytes after CBOR item ({len(data) - end} bytes)")
    return val


def _encode_cbor_head(major: int, n: int) -> bytes:
    mt = major << 5
    if n < 24:
        return bytes([mt | n])
    if n <= 0xFF:
        return bytes([mt | 24, n])
    if n <= 0xFFFF:
        return bytes([mt | 25]) + n.to_bytes(2, "big")
    if n <= 0xFFFFFFFF:
        return bytes([mt | 26]) + n.to_bytes(4, "big")
    return bytes([mt | 27]) + n.to_bytes(8, "big")


def encode_cose_sig_structure(protected: bytes, payload: bytes, external_aad: bytes = b"") -> bytes:
    """Encode RFC 8152 Sig_structure = ["Signature1", body_protected, external_aad, payload]."""
    ctx = b"Signature1"
    return (
        _encode_cbor_head(4, 4)
        + _encode_cbor_head(3, len(ctx))
        + ctx
        + _encode_cbor_head(2, len(protected))
        + protected
        + _encode_cbor_head(2, len(external_aad))
        + external_aad
        + _encode_cbor_head(2, len(payload))
        + payload
    )


# ── Result dataclass ─────────────────────────────────────────────────────────


@dataclass
class NitroVerificationResult:
    ok: bool
    module_id: str = ""
    digest: str = ""
    timestamp_ms: int = 0
    pcrs: Dict[int, str] = field(default_factory=dict)
    nonce_hex: Optional[str] = None
    public_key_hex: Optional[str] = None
    user_data_hex: Optional[str] = None
    debug_mode: bool = False
    root_ca_sha256: str = ""
    leaf_subject: str = ""
    chain_len: int = 0
    cose_sig_ok: bool = False
    cert_chain_ok: bool = False
    root_pin_ok: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ── Input normalization ──────────────────────────────────────────────────────


def _coerce_nitro_bytes(raw_input: Union[bytes, bytearray, str, Mapping[str, Any]]) -> bytes:
    """Accept raw COSE bytes, JSON wrapper dict/str, hex string, or base64 string."""
    if isinstance(raw_input, Mapping):
        for k in ("attestation_document", "attestation_doc", "document", "cose", "quote"):
            if k in raw_input and isinstance(raw_input[k], (str, bytes, bytearray)):
                return _coerce_nitro_bytes(raw_input[k])
        raise ValueError("mapping missing attestation_document field")
    if isinstance(raw_input, (bytes, bytearray)):
        b = bytes(raw_input)
        stripped = b.strip()
        if stripped.startswith(b"{"):
            return _coerce_nitro_bytes(json.loads(stripped.decode("utf-8")))
        return b
    if isinstance(raw_input, str):
        s = raw_input.strip()
        if s.startswith("{"):
            return _coerce_nitro_bytes(json.loads(s))
        if s.startswith(("0x", "0X")):
            return bytes.fromhex(s[2:])
        # Hex if even length & strictly hex chars
        if len(s) >= 2 and len(s) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in s):
            return bytes.fromhex(s)
        # Base64 / base64url fallback
        pad = "=" * ((4 - len(s) % 4) % 4)
        try:
            return base64.b64decode(s + pad, validate=True)
        except Exception:
            return base64.urlsafe_b64decode(s + pad)
    raise TypeError(f"unsupported Nitro input type: {type(raw_input).__name__}")


def _coerce_expected_bytes(val: Union[bytes, bytearray, str]) -> bytes:
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    if isinstance(val, str):
        s = val.strip()
        if s.startswith(("0x", "0X")):
            return bytes.fromhex(s[2:])
        if len(s) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in s):
            return bytes.fromhex(s)
        return s.encode("utf-8")
    raise TypeError(f"unsupported expected bytes type: {type(val).__name__}")


# ── Strict RFC 5280 P-384 X.509 Chain Verifier ───────────────────────────────


def _check_p384_cert(cert: x509.Certificate, label: str, errors: list[str]) -> Optional[ec.EllipticCurvePublicKey]:
    pub = cert.public_key()
    if not isinstance(pub, ec.EllipticCurvePublicKey) or not isinstance(pub.curve, ec.SECP384R1):
        errors.append(f"{label}: public key is not EC P-384 (secp384r1)")
        return None
    if cert.signature_algorithm_oid != SignatureAlgorithmOID.ECDSA_WITH_SHA384:
        errors.append(f"{label}: unexpected signature algorithm {cert.signature_algorithm_oid.dotted_string}")
    for ext in cert.extensions:
        if ext.critical and ext.oid not in ALLOWED_CRITICAL_EXT_OIDS:
            errors.append(f"{label}: unrecognized critical X.509 extension {ext.oid.dotted_string}")
    return pub


def _verify_nitro_cert_chain(
    cabundle_ders: Sequence[bytes],
    leaf_der: bytes,
    check_time: datetime.datetime,
    expected_root_sha256: str,
) -> Tuple[bool, bool, str, str, list[str]]:
    """Verify AWS Nitro X.509 chain from pinned Root-G1 down to enclave leaf.

    Returns `(chain_ok, root_pin_ok, root_sha256, leaf_subject, errors)`.
    """
    errors: list[str] = []
    if not cabundle_ders:
        return False, False, "", "", ["cabundle is empty"]

    # Parse all certs in root -> ... -> instance_ca -> leaf order
    certs: list[x509.Certificate] = []
    for i, der in enumerate(cabundle_ders):
        if not isinstance(der, (bytes, bytearray)) or not der:
            return False, False, "", "", [f"cabundle[{i}] is not non-empty DER bytes"]
        try:
            certs.append(x509.load_der_x509_certificate(bytes(der)))
        except Exception as e:
            return False, False, "", "", [f"failed to parse cabundle[{i}]: {e}"]

    try:
        leaf = x509.load_der_x509_certificate(bytes(leaf_der))
    except Exception as e:
        return False, False, "", "", [f"failed to parse leaf certificate: {e}"]

    certs.append(leaf)
    root_der = certs[0].public_bytes(Encoding.DER)
    root_sha256 = hashlib.sha256(root_der).hexdigest()
    leaf_subject = leaf.subject.rfc4514_string()

    # 1. Fail-closed root CA pin check
    expected_pin = expected_root_sha256.strip().lower()
    if not expected_pin or len(expected_pin) != 64:
        return False, False, root_sha256, leaf_subject, ["expected_root_sha256 must be a 64-char SHA-256 hex digest"]
    root_pin_ok = root_sha256 == expected_pin
    if not root_pin_ok:
        errors.append(f"root CA SHA-256 mismatch: got {root_sha256}, expected {expected_pin}")

    # 2. Check root self-signed identity & signature
    root = certs[0]
    if root.subject != root.issuer:
        errors.append("cabundle[0] is not self-issued (subject != issuer)")
    root_pub = _check_p384_cert(root, "cabundle[0](root)", errors)
    if root_pub is not None:
        try:
            root_pub.verify(root.signature, root.tbs_certificate_bytes, ec.ECDSA(hashes.SHA384()))
        except Exception as e:
            errors.append(f"root self-signature verification failed: {e}")

    # 3. Validate every CA cert constraints + pathLenConstraint
    num_certs = len(certs)
    for i, cert in enumerate(certs):
        is_leaf = i == num_certs - 1
        label = "leaf" if is_leaf else f"ca[{i}]"

        # Validity window against attestation timestamp
        if check_time < cert.not_valid_before_utc or check_time > cert.not_valid_after_utc:
            errors.append(
                f"{label}: certificate not valid at {check_time.isoformat()} "
                f"(window {cert.not_valid_before_utc.isoformat()} .. {cert.not_valid_after_utc.isoformat()})"
            )

        if i > 0:
            _check_p384_cert(cert, label, errors)

        # BasicConstraints
        try:
            bc = cert.extensions.get_extension_for_oid(ExtensionOID.BASIC_CONSTRAINTS).value
        except x509.ExtensionNotFound:
            bc = None

        if not is_leaf:
            if bc is None or not bc.ca:
                errors.append(f"{label}: missing BasicConstraints(ca=True)")
            else:
                # RFC 5280: pathLenConstraint counts non-self-issued intermediate CAs below this CA
                intermediates_below = (num_certs - 2) - i
                if bc.path_length is not None and intermediates_below > bc.path_length:
                    errors.append(
                        f"{label}: pathLenConstraint={bc.path_length} violated "
                        f"({intermediates_below} intermediate CAs below)"
                    )
            try:
                ku = cert.extensions.get_extension_for_oid(ExtensionOID.KEY_USAGE).value
                if not ku.key_cert_sign:
                    errors.append(f"{label}: KeyUsage lacks key_cert_sign")
            except x509.ExtensionNotFound:
                errors.append(f"{label}: missing KeyUsage extension")
        else:
            if bc is not None and bc.ca:
                errors.append("leaf: BasicConstraints must not have ca=True")
            try:
                ku = cert.extensions.get_extension_for_oid(ExtensionOID.KEY_USAGE).value
                if not ku.digital_signature:
                    errors.append("leaf: KeyUsage lacks digital_signature")
                if ku.key_cert_sign:
                    errors.append("leaf: KeyUsage must not include key_cert_sign")
            except x509.ExtensionNotFound:
                errors.append("leaf: missing KeyUsage extension")

        # Parent-child linkage & signature verification
        if i > 0:
            parent = certs[i - 1]
            if cert.issuer != parent.subject:
                errors.append(f"{label}: issuer != ca[{i - 1}].subject")
            parent_pub = parent.public_key()
            if isinstance(parent_pub, ec.EllipticCurvePublicKey) and isinstance(parent_pub.curve, ec.SECP384R1):
                try:
                    parent_pub.verify(cert.signature, cert.tbs_certificate_bytes, ec.ECDSA(hashes.SHA384()))
                except Exception as e:
                    errors.append(f"{label}: signature by ca[{i - 1}] failed: {e}")

    return len(errors) == 0, root_pin_ok, root_sha256, leaf_subject, errors


# ── Main Public Verifier ─────────────────────────────────────────────────────


def verify_nitro_attestation(
    raw_input: Union[bytes, bytearray, str, Mapping[str, Any]],
    *,
    expected_root_sha256: str = AWS_NITRO_ROOT_G1_SHA256,
    expected_nonce: Optional[Union[bytes, bytearray, str]] = None,
    expected_pcrs: Optional[Mapping[int, str]] = None,
    expected_public_key: Optional[Union[bytes, bytearray, str]] = None,
    expected_user_data: Optional[Union[bytes, bytearray, str]] = None,
    allow_debug: bool = False,
    now_ms: Optional[int] = None,
    max_age_ms: Optional[int] = None,
    max_clock_skew_ms: int = 300_000,
) -> NitroVerificationResult:
    """Verify an AWS Nitro Enclave COSE_Sign1 attestation document 100% offline."""
    res = NitroVerificationResult(ok=False)

    try:
        raw = _coerce_nitro_bytes(raw_input)
    except Exception as e:
        res.errors.append(f"failed to decode input bytes: {e}")
        return res

    try:
        cose = decode_cbor(raw)
    except Exception as e:
        res.errors.append(f"CBOR decode failed: {e}")
        return res

    # Unwrap optional RFC 8152 COSE_Sign1 tag 18
    if isinstance(cose, tuple) and len(cose) == 3 and cose[0] == "__cbor_tag__":
        if cose[1] != COSE_TAG_SIGN1:
            res.errors.append(f"unexpected CBOR tag {cose[1]} (expected {COSE_TAG_SIGN1})")
            return res
        cose = cose[2]

    if not isinstance(cose, list) or len(cose) != 4:
        res.errors.append("COSE_Sign1 must be a 4-element CBOR array")
        return res

    protected_bytes, unprotected, payload_bytes, signature = cose
    if not isinstance(protected_bytes, bytes) or not protected_bytes:
        res.errors.append("COSE_Sign1 protected header must be non-empty bytes")
        return res
    if not isinstance(unprotected, dict):
        res.errors.append("COSE_Sign1 unprotected header must be a map")
        return res
    if not isinstance(payload_bytes, bytes) or not payload_bytes:
        res.errors.append("COSE_Sign1 payload must be non-empty bytes")
        return res
    if not isinstance(signature, bytes) or len(signature) != 96:
        res.errors.append(f"COSE_Sign1 ES384 signature must be 96 bytes (got {len(signature) if isinstance(signature, bytes) else type(signature).__name__})")
        return res

    try:
        protected = decode_cbor(protected_bytes)
    except Exception as e:
        res.errors.append(f"invalid protected header CBOR: {e}")
        return res
    if not isinstance(protected, dict) or protected.get(1) != COSE_ALG_ES384:
        res.errors.append(f"unsupported COSE alg {protected.get(1) if isinstance(protected, dict) else protected!r} (expected ES384=-35)")
        return res

    try:
        payload = decode_cbor(payload_bytes)
    except Exception as e:
        res.errors.append(f"invalid attestation payload CBOR: {e}")
        return res
    if not isinstance(payload, dict):
        res.errors.append("attestation payload must be a CBOR map")
        return res

    # Required Nitro payload fields
    module_id = payload.get("module_id")
    digest = payload.get("digest")
    timestamp_ms = payload.get("timestamp")
    pcrs_raw = payload.get("pcrs")
    leaf_der = payload.get("certificate")
    cabundle = payload.get("cabundle")

    if not isinstance(module_id, str) or not module_id:
        res.errors.append("missing or invalid module_id")
    else:
        res.module_id = module_id

    if digest != "SHA384":
        res.errors.append(f"unsupported digest {digest!r} (expected 'SHA384')")
    else:
        res.digest = digest

    if not isinstance(timestamp_ms, int) or timestamp_ms <= 0:
        res.errors.append(f"invalid timestamp {timestamp_ms!r}")
        return res
    res.timestamp_ms = timestamp_ms

    if not isinstance(pcrs_raw, dict) or not pcrs_raw:
        res.errors.append("missing or invalid pcrs map")
        return res

    for idx, pcr_val in sorted(pcrs_raw.items()):
        if not isinstance(idx, int) or idx < 0 or idx > 31:
            res.errors.append(f"invalid PCR index {idx!r}")
            continue
        if not isinstance(pcr_val, bytes) or len(pcr_val) != PCR_SHA384_LEN:
            res.errors.append(f"PCR{idx} must be 48 bytes")
            continue
        res.pcrs[idx] = pcr_val.hex()

    # AWS Nitro debug-mode detection: --debug-mode zeroes PCR0, PCR1, and PCR2
    for req_pcr in (0, 1, 2):
        if req_pcr not in pcrs_raw:
            res.errors.append(f"missing required PCR{req_pcr}")
    is_debug = any(pcrs_raw.get(i) == ZERO_PCR_48 for i in (0, 1, 2))
    res.debug_mode = is_debug
    if is_debug and not allow_debug:
        res.errors.append("enclave is in AWS Nitro debug mode (all-zero PCR0/PCR1/PCR2)")

    # Optional fields
    nonce = payload.get("nonce")
    if nonce is not None:
        if not isinstance(nonce, bytes):
            res.errors.append("nonce must be bytes or null")
        else:
            res.nonce_hex = nonce.hex()

    public_key = payload.get("public_key")
    if public_key is not None:
        if not isinstance(public_key, bytes):
            res.errors.append("public_key must be bytes or null")
        else:
            res.public_key_hex = public_key.hex()

    user_data = payload.get("user_data")
    if user_data is not None:
        if not isinstance(user_data, bytes):
            res.errors.append("user_data must be bytes or null")
        else:
            res.user_data_hex = user_data.hex()

    # Freshness / future-timestamp check (when caller provides now_ms)
    if now_ms is not None:
        if timestamp_ms > now_ms + max_clock_skew_ms:
            res.errors.append(
                f"attestation timestamp {timestamp_ms} is in the future relative to now_ms={now_ms} "
                f"(skew > {max_clock_skew_ms}ms)"
            )
        if max_age_ms is not None and (now_ms - timestamp_ms) > max_age_ms:
            res.errors.append(
                f"attestation document expired: age {now_ms - timestamp_ms}ms > max_age_ms={max_age_ms}ms"
            )

    # Caller expectation pins
    if expected_nonce is not None:
        exp_n = _coerce_expected_bytes(expected_nonce)
        if nonce != exp_n:
            res.errors.append(
                f"nonce mismatch: got {nonce.hex() if isinstance(nonce, bytes) else None}, expected {exp_n.hex()}"
            )

    if expected_public_key is not None:
        exp_pk = _coerce_expected_bytes(expected_public_key)
        if public_key != exp_pk:
            res.errors.append("public_key mismatch")

    if expected_user_data is not None:
        exp_ud = _coerce_expected_bytes(expected_user_data)
        if user_data != exp_ud:
            res.errors.append("user_data mismatch")

    if expected_pcrs:
        for idx, exp_hex in expected_pcrs.items():
            exp_clean = exp_hex.strip().lower().removeprefix("0x")
            got_hex = res.pcrs.get(idx)
            if got_hex != exp_clean:
                res.errors.append(f"PCR{idx} mismatch: got {got_hex}, expected {exp_clean}")

    # X.509 certificate chain verification
    if not isinstance(leaf_der, bytes) or not leaf_der:
        res.errors.append("missing or invalid leaf certificate")
        return res
    if not isinstance(cabundle, list) or not cabundle:
        res.errors.append("missing or invalid cabundle")
        return res

    res.chain_len = len(cabundle) + 1
    try:
        check_time = datetime.datetime.fromtimestamp(timestamp_ms / 1000.0, tz=datetime.timezone.utc)
    except (OverflowError, OSError, ValueError):
        res.errors.append(f"invalid attestation timestamp_ms={timestamp_ms}")
        return res
    chain_ok, root_pin_ok, root_sha256, leaf_subject, chain_errs = _verify_nitro_cert_chain(
        cabundle, leaf_der, check_time, expected_root_sha256
    )
    res.cert_chain_ok = chain_ok
    res.root_pin_ok = root_pin_ok
    res.root_ca_sha256 = root_sha256
    res.leaf_subject = leaf_subject
    res.errors.extend(chain_errs)

    # Also check validity of the entire certificate chain (cabundle + leaf) at now_ms if supplied
    if now_ms is not None and chain_ok:
        try:
            now_dt = datetime.datetime.fromtimestamp(now_ms / 1000.0, tz=datetime.timezone.utc)
        except (OverflowError, OSError, ValueError):
            res.errors.append(f"invalid now_ms={now_ms}")
            res.cert_chain_ok = False
        else:
            for idx_c, cert_der in enumerate([*cabundle, leaf_der]):
                c_obj = x509.load_der_x509_certificate(cert_der)
                if now_dt < c_obj.not_valid_before_utc or now_dt > c_obj.not_valid_after_utc:
                    label = "leaf certificate" if idx_c == len(cabundle) else f"cabundle[{idx_c}] certificate"
                    res.errors.append(f"{label} not valid at now_ms={now_ms}")
                    res.cert_chain_ok = False

    # Verify COSE_Sign1 ES384 signature against leaf EC P-384 public key
    r = int.from_bytes(signature[:48], "big")
    s = int.from_bytes(signature[48:], "big")
    if not (0 < r < P384_ORDER and 0 < s < P384_ORDER):
        res.errors.append("COSE_Sign1 signature scalar out of P-384 curve order")
    else:
        try:
            leaf_cert = x509.load_der_x509_certificate(leaf_der)
            leaf_pub = leaf_cert.public_key()
            if isinstance(leaf_pub, ec.EllipticCurvePublicKey) and isinstance(leaf_pub.curve, ec.SECP384R1):
                sig_struct = encode_cose_sig_structure(protected_bytes, payload_bytes)
                der_sig = asym_utils.encode_dss_signature(r, s)
                leaf_pub.verify(der_sig, sig_struct, ec.ECDSA(hashes.SHA384()))
                res.cose_sig_ok = True
            else:
                res.errors.append("leaf key is not EC P-384")
        except Exception as e:
            res.errors.append(f"COSE_Sign1 ES384 signature verification failed: {e}")

    res.ok = (
        res.cose_sig_ok
        and res.cert_chain_ok
        and res.root_pin_ok
        and len(res.errors) == 0
    )
    return res
