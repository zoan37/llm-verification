"""Zero-trust E2EE + Hardware TEE (AMD SEV-SNP / Intel TDX) + llmverify-receipt-v2 reference stack.

Hardened across three full adversarial red-team rounds:
  1. Strict per-request KV-cache isolation enforced fail-closed at boot & per-request (loopback-only
     `UpstreamLlama(cache_prompt=False, erase_slot=True, parallel=1)` with `total_slots=1`, `id_slot=0`,
     and fail-closed `_slot_dirty` recovery latch) committed into hardware `report_data`.
  2. Full AMD SEV-SNP ABI Table 21/22/23 parsing (`0x180` REPORTED_TCB, `0x38` CURRENT_TCB,
     `0x1E0` COMMITTED_TCB, `0x1F0` LAUNCH_TCB, Milan/Genoa & Turin Family 0x1A fail-closed family check,
     `VMPL=0`, `MIGRATE_MA=0`, `DEBUG=0`, `SMT=0` + `platform_info.SMT_EN`, `CXL_ALLOW=0`,
     `MASK_CHIP_KEY=0`, `AUTHOR_KEY_EN=0`, `SIGNING_KEY=VCEK`, mandatory `min_tcb` floors & issuer-scoped
     CRL revocation checks, strict 4096-bit RSASSA-PSS-SHA384 + `KeyUsage`/`crl_sign`/`SECP384R1`,
     mixed-endian UEFI GUID `parse_amd_auxblob_certs`, and both PEM & DER cert/CRL loading).
  3. Full Intel TDX DCAP Quote v4/v5 (`body_type` 2=584B / 3=648B) parsing: `MRTD` + mandatory
     `RTMR0/1/2` + `RTMR3`/`MRCONFIGID` + `SEAMATTRIBUTES=0` + `MRSIGNERSEAM=0` + `MRSERVICETD=0` +
     `TD_ATTRIBUTES` (`DEBUG=0`, `MIGRATABLE=0`, `PERFMON=0`, `SEPT_VE_DISABLE=1`, `att_key_type=2`).
  4. Per-request forward-secret E2EE (`X25519 + HKDF-SHA256 + ChaCha20-Poly1305`) with request-response
     transcript AAD binding, exact power-of-2 padding on BOTH requests & responses, timestamp-windowed
     post-validation replay deduplication (resistant to 400-eviction), bounded concurrency semaphore,
     hard wall-clock read deadline (Slowloris-proof), `Transfer-Encoding`/duplicate `Content-Length`
     rejection, strict `check_nonce()` / integer / `eos_ids` / `vocab` validation, and optional CORS.
"""

from __future__ import annotations

import base64
import contextlib
import datetime
import hashlib
import heapq
import json
import os
import pathlib
import re
import secrets
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional, Sequence

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding as asym_padding, rsa, utils as asym_utils
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from cryptography.x509.oid import SignatureAlgorithmOID

from .provider import VerifiableProvider
from .receipt import Receipt, Signer, Trace, canonical, check_nonce, check_receipt, check_receipt_header, new_nonce
from .sampling import SamplingSpec
from .toy import ToyLM

TEE_PROTOCOL_VERSION = "llmverify-tee-v1"
E2EE_REQ_INFO = b"llmverify-e2ee-v1-req"
E2EE_RESP_INFO = b"llmverify-e2ee-v1-resp"
TSM_REPORT_ROOT = pathlib.Path("/sys/kernel/config/tsm/report")

SNP_REPORT_MIN_LEN = 1184
TDX_QUOTE_V4_MIN_LEN = 48 + 584
P384_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973

MAX_REQUEST_BYTES = 2_000_000
MAX_CLIENT_RESPONSE_BYTES = 8_000_000
MAX_PROMPT_TOKENS = 65_536
MAX_OUTPUT_TOKENS = 4_096
MAX_REPLAY_CACHE = 50_000
REQUEST_REPLAY_WINDOW_S = 60
MAX_RECEIPT_CLOCK_SKEW_S = 300
MIN_POW2_PAD_BYTES = 4096
DEFAULT_MAX_CONCURRENT_REQUESTS = 16
HEADER_READ_DEADLINE_S = 5.0
MAX_HTTP_HEADERS = 32
MAX_HTTP_HEADER_BYTES = 8192
REQUEST_READ_DEADLINE_S = 10.0
RESPONSE_WRITE_DEADLINE_S = 10.0
STREAM_WRITE_TIMEOUT_S = 2.0
STREAM_MAX_WRITE_STALL_S = 10.0
ALLOWED_REQUEST_KEYS = frozenset({"prompt_ids", "prompt_text", "sampling", "max_tokens", "client_nonce", "stream", "ts", "_pad"})


def _reject_json_constant(val: str) -> None:
    raise ValueError(f"non-standard JSON constant disallowed: {val!r}")

# AMD SEV-SNP VCEK X.509 extension OIDs (AMD VCEK Certificate & KDS Spec #57230)
AMD_BL_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.1")
AMD_TEE_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.2")
AMD_SNP_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.3")
AMD_UCODE_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.8")
AMD_FMC_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.9")
AMD_HWID_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.4")

# AMD GHCB Extended Guest Request Cert Table UEFI mixed-endian GUIDs (GHCB Spec 4.1.8.1)
AMD_CERT_GUID_VCEK_LE = uuid.UUID("63da758d-e664-4564-adc5-f4b93be8accd").bytes_le
AMD_CERT_GUID_ASK_LE = uuid.UUID("4ab7b379-bbac-4fe4-a02f-05aef327c782").bytes_le
AMD_CERT_GUID_ARK_LE = uuid.UUID("c0b406a4-a803-4952-9743-3fb6014cd0ae").bytes_le
# Big-endian fallback map (only accepted if mixed-endian GUID not present; duplicates rejected)
AMD_CERT_GUID_MAP = {
    AMD_CERT_GUID_VCEK_LE: "vcek",
    AMD_CERT_GUID_ASK_LE: "ask",
    AMD_CERT_GUID_ARK_LE: "ark",
    uuid.UUID("63da758d-e664-4564-adc5-f4b93be8accd").bytes: "vcek",
    uuid.UUID("4ab7b379-bbac-4fe4-a02f-05aef327c782").bytes: "ask",
    uuid.UUID("c0b406a4-a803-4952-9743-3fb6014cd0ae").bytes: "ark",
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"HTTP redirects disabled ({code} -> {newurl})", headers, fp)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _load_x509_cert(blob: bytes) -> x509.Certificate:
    if blob.lstrip().startswith(b"-----BEGIN "):
        return x509.load_pem_x509_certificate(blob)
    return x509.load_der_x509_certificate(blob)


def _load_x509_crl(blob: bytes) -> x509.CertificateRevocationList:
    if blob.lstrip().startswith(b"-----BEGIN "):
        return x509.load_pem_x509_crl(blob)
    return x509.load_der_x509_crl(blob)


def parse_amd_cert_chain(chain_pem: bytes) -> tuple[bytes, bytes]:
    """Split AMD KDS `/vcek/v1/{product}/cert_chain` concatenated PEM bundle into `(ask_pem, ark_pem)`."""
    certs = x509.load_pem_x509_certificates(chain_pem)
    if len(certs) != 2:
        raise ValueError(f"expected exactly 2 certificates (ASK, ARK) in AMD cert_chain, got {len(certs)}")
    c0, c1 = certs
    if c0.subject == c0.issuer and c1.issuer == c0.subject:
        ark, ask = c0, c1
    elif c1.subject == c1.issuer and c0.issuer == c1.subject:
        ask, ark = c0, c1
    else:
        raise ValueError("AMD cert_chain does not form a self-signed ARK -> ASK pair")
    return ask.public_bytes(Encoding.PEM), ark.public_bytes(Encoding.PEM)


def compute_policy_sha256(policy: dict) -> bytes:
    return hashlib.sha256(canonical(policy)).digest()


def compute_report_data(
    hpke_pub: bytes,
    ed25519_pub: bytes,
    model_sha256: bytes,
    policy_sha256: bytes,
) -> bytes:
    """Deterministic 64-byte hardware report_data binding all four enclave roots of trust."""
    if len(hpke_pub) != 32 or len(ed25519_pub) != 32 or len(model_sha256) != 32 or len(policy_sha256) != 32:
        raise ValueError("all report_data binding inputs must be exact 32-byte digests/keys")
    h = hashlib.sha512()
    h.update(TEE_PROTOCOL_VERSION.encode("ascii"))
    h.update(hpke_pub)
    h.update(ed25519_pub)
    h.update(model_sha256)
    h.update(policy_sha256)
    return h.digest()


def _derive_session_keys(shared_secret: bytes, enclave_pub: bytes, client_pub: bytes) -> tuple[bytes, bytes]:
    if shared_secret == b"\x00" * 32:
        raise ValueError("rejected all-zero X25519 shared secret")
    salt = enclave_pub + client_pub
    req_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=E2EE_REQ_INFO).derive(shared_secret)
    resp_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=E2EE_RESP_INFO).derive(shared_secret)
    return req_key, resp_key


def _pad_pow2_json(obj: dict, *, min_bytes: int = MIN_POW2_PAD_BYTES) -> bytes:
    """Serialize `obj` with exact power-of-2 byte length (>= min_bytes) via `_pad` field (Fix M3)."""
    base_obj = {k: v for k, v in obj.items() if k != "_pad"}
    raw_len = len(canonical(base_obj))
    overhead = 9 if len(base_obj) == 0 else 10  # `{"_pad":""}` adds 9B to `{}`; `,"_pad":""` adds 10B otherwise
    needed = raw_len + overhead
    target = min_bytes
    while target < needed:
        target <<= 1
    padded = dict(base_obj)
    padded["_pad"] = "0" * (target - needed)
    out = canonical(padded)
    assert len(out) == target, f"padding invariant violated: {len(out)} != {target}"
    return out


def seal_request(
    plaintext_obj: dict,
    enclave_hpke_pub: bytes,
    report_data: bytes,
) -> tuple[dict, bytes, bytes]:
    """Client-side per-request forward-secret encryption with power-of-2 padding & transcript AAD."""
    if len(enclave_hpke_pub) != 32 or len(report_data) != 64:
        raise ValueError("enclave_hpke_pub must be 32B and report_data must be 64B")
    eph_priv = X25519PrivateKey.generate()
    eph_pub = eph_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    shared = eph_priv.exchange(X25519PublicKey.from_public_bytes(enclave_hpke_pub))
    req_key, resp_key = _derive_session_keys(shared, enclave_hpke_pub, eph_pub)
    nonce = secrets.token_bytes(12)
    req_aad = TEE_PROTOCOL_VERSION.encode("ascii") + report_data + eph_pub
    pt_bytes = _pad_pow2_json(plaintext_obj)
    ct = ChaCha20Poly1305(req_key).encrypt(nonce, pt_bytes, req_aad)
    resp_aad = req_aad + hashlib.sha256(nonce + ct).digest()
    envelope = {
        "v": TEE_PROTOCOL_VERSION,
        "client_pub": base64.b64encode(eph_pub).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }
    return envelope, resp_key, resp_aad


def _check_json_depth(obj, max_depth: int = 1, max_items: int = MAX_PROMPT_TOKENS + 64) -> None:
    """Enforce shallow JSON nesting & total container element cap without rejecting `{`/`[` inside strings (R6 M1)."""
    budget = [max_items]

    def _walk(node, depth: int) -> None:
        if depth < 0:
            raise ValueError("excessive JSON nesting inside decrypted payload")
        if isinstance(node, dict):
            budget[0] -= len(node)
            if budget[0] < 0:
                raise ValueError("excessive container items inside decrypted payload")
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v, depth - 1)
        elif isinstance(node, list):
            budget[0] -= len(node)
            if budget[0] < 0:
                raise ValueError("excessive container items inside decrypted payload")
            for v in node:
                if isinstance(v, (dict, list)):
                    _walk(v, depth - 1)

    _walk(obj, max_depth)


def open_request(
    envelope: dict,
    enclave_hpke_priv: X25519PrivateKey,
    report_data: bytes,
) -> tuple[dict, bytes, bytes, bytes]:
    """Enclave-side decryption of a sealed request with strict schema, depth, and element bounds."""
    if not isinstance(envelope, dict) or set(envelope.keys()) != {"v", "client_pub", "nonce", "ciphertext"}:
        raise ValueError("malformed envelope schema")
    if envelope.get("v") != TEE_PROTOCOL_VERSION:
        raise ValueError("unsupported envelope version")
    if any(not isinstance(envelope[k], str) for k in ("client_pub", "nonce", "ciphertext")):
        raise ValueError("envelope fields must be strings")
    enclave_hpke_pub = enclave_hpke_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    eph_pub = base64.b64decode(envelope["client_pub"], validate=True)
    nonce = base64.b64decode(envelope["nonce"], validate=True)
    ct = base64.b64decode(envelope["ciphertext"], validate=True)
    if len(eph_pub) != 32 or len(nonce) != 12 or len(ct) < 16:
        raise ValueError("invalid ephemeral key, nonce, or ciphertext length")
    shared = enclave_hpke_priv.exchange(X25519PublicKey.from_public_bytes(eph_pub))
    req_key, resp_key = _derive_session_keys(shared, enclave_hpke_pub, eph_pub)
    req_aad = TEE_PROTOCOL_VERSION.encode("ascii") + report_data + eph_pub
    pt = ChaCha20Poly1305(req_key).decrypt(nonce, ct, req_aad)
    try:
        obj = json.loads(pt.decode("utf-8"), parse_constant=_reject_json_constant)
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting inside decrypted payload") from exc
    if not isinstance(obj, dict):
        raise ValueError("decrypted payload must be a JSON object")
    if not set(obj.keys()).issubset(ALLOWED_REQUEST_KEYS):
        raise ValueError("unknown keys in decrypted request payload")
    _check_json_depth(obj, max_depth=1, max_items=MAX_PROMPT_TOKENS + 64)
    obj.pop("_pad", None)
    resp_aad = req_aad + hashlib.sha256(nonce + ct).digest()
    replay_token = hashlib.sha256(eph_pub + nonce).digest()
    return obj, resp_key, resp_aad, replay_token


def seal_response(plaintext_obj: dict, resp_key: bytes, resp_aad: bytes) -> dict:
    nonce = secrets.token_bytes(12)
    pt_bytes = _pad_pow2_json(plaintext_obj)
    ct = ChaCha20Poly1305(resp_key).encrypt(nonce, pt_bytes, resp_aad)
    return {
        "v": TEE_PROTOCOL_VERSION,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }


def open_response(envelope: dict, resp_key: bytes, resp_aad: bytes) -> dict:
    # Fix L1 / R7 L2: strict schema, depth, & parse_constant checks mirroring open_request
    if not isinstance(envelope, dict) or set(envelope.keys()) != {"v", "nonce", "ciphertext"}:
        raise ValueError("malformed response envelope schema")
    if envelope.get("v") != TEE_PROTOCOL_VERSION:
        raise ValueError("unsupported response envelope version")
    if any(not isinstance(envelope[k], str) for k in ("nonce", "ciphertext")):
        raise ValueError("response envelope fields must be strings")
    nonce = base64.b64decode(envelope["nonce"], validate=True)
    ct = base64.b64decode(envelope["ciphertext"], validate=True)
    if len(nonce) != 12 or len(ct) < 16:
        raise ValueError("invalid response nonce or ciphertext length")
    pt = ChaCha20Poly1305(resp_key).decrypt(nonce, ct, resp_aad)
    try:
        obj = json.loads(pt.decode("utf-8"), parse_constant=_reject_json_constant)
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting in decrypted response") from exc
    if not isinstance(obj, dict):
        raise ValueError("decrypted response payload must be a JSON object")
    _check_json_depth(obj, max_depth=5, max_items=500_000)
    obj.pop("_pad", None)
    return obj


STREAM_DELTA_PAD_BYTES = 1024


def seal_stream_chunk(
    plaintext_obj: dict,
    resp_key: bytes,
    resp_aad: bytes,
    seq: int,
    *,
    min_bytes: int = STREAM_DELTA_PAD_BYTES,
) -> dict:
    """Encrypt one sequence-bound SSE chunk (AAD binds request transcript + exact u32 seq index)."""
    if type(seq) is not int or seq < 0 or seq >= (1 << 32):
        raise ValueError("stream seq must be uint32")
    nonce = secrets.token_bytes(12)
    chunk_aad = resp_aad + struct.pack("<I", seq)
    pt_bytes = _pad_pow2_json(plaintext_obj, min_bytes=min_bytes)
    ct = ChaCha20Poly1305(resp_key).encrypt(nonce, pt_bytes, chunk_aad)
    return {
        "v": TEE_PROTOCOL_VERSION,
        "seq": seq,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }


def open_stream_chunk(envelope: dict, resp_key: bytes, resp_aad: bytes, expected_seq: int) -> dict:
    """Decrypt and authenticate one sequence-bound SSE chunk (rejects reordering/drops/duplicates)."""
    if type(expected_seq) is not int or expected_seq < 0 or expected_seq >= (1 << 32):
        raise ValueError("expected_seq must be uint32")
    if not isinstance(envelope, dict) or set(envelope.keys()) != {"v", "seq", "nonce", "ciphertext"}:
        raise ValueError("malformed stream chunk envelope schema")
    if envelope.get("v") != TEE_PROTOCOL_VERSION:
        raise ValueError("unsupported stream chunk version")
    if type(envelope.get("seq")) is not int or envelope["seq"] != expected_seq:
        raise ValueError(f"unexpected stream chunk seq={envelope.get('seq')!r}, expected {expected_seq}")
    if any(not isinstance(envelope[k], str) for k in ("nonce", "ciphertext")):
        raise ValueError("stream chunk fields must be strings")
    nonce = base64.b64decode(envelope["nonce"], validate=True)
    ct = base64.b64decode(envelope["ciphertext"], validate=True)
    if len(nonce) != 12 or len(ct) < 16:
        raise ValueError("invalid stream chunk nonce or ciphertext length")
    chunk_aad = resp_aad + struct.pack("<I", expected_seq)
    pt = ChaCha20Poly1305(resp_key).decrypt(nonce, ct, chunk_aad)
    try:
        obj = json.loads(pt.decode("utf-8"), parse_constant=_reject_json_constant)
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting in decrypted stream chunk") from exc
    if not isinstance(obj, dict):
        raise ValueError("decrypted stream chunk payload must be a JSON object")
    _check_json_depth(obj, max_depth=5, max_items=500_000)
    obj.pop("_pad", None)
    return obj


# ---------------------------------------------------------------------------
# Hardware quote parsing (AMD SEV-SNP ABI Table 21/22/23 & Intel TDX v4/v5)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SnpTcbVersion:
    bl_spl: int
    tee_spl: int
    snp_spl: int
    ucode_spl: int
    fmc_spl: int = 0

    def meets_floor(self, floor: "SnpTcbVersion") -> bool:
        return (
            self.bl_spl >= floor.bl_spl
            and self.tee_spl >= floor.tee_spl
            and self.snp_spl >= floor.snp_spl
            and self.ucode_spl >= floor.ucode_spl
            and self.fmc_spl >= floor.fmc_spl
        )


def _decode_tcb_u64(raw8: bytes, *, is_turin: bool) -> SnpTcbVersion:
    if is_turin:
        return SnpTcbVersion(
            fmc_spl=raw8[0], bl_spl=raw8[1], tee_spl=raw8[2], snp_spl=raw8[3], ucode_spl=raw8[7]
        )
    return SnpTcbVersion(bl_spl=raw8[0], tee_spl=raw8[1], snp_spl=raw8[6], ucode_spl=raw8[7], fmc_spl=0)


@dataclass
class ParsedSnpReport:
    version: int
    guest_svn: int
    policy: int
    vmpl: int
    signature_algo: int
    smt_allowed: bool
    reserved_must_be_1: bool
    migrate_ma_allowed: bool
    debug_allowed: bool
    single_socket: bool
    cxl_allowed: bool
    platform_info: int
    platform_smt_en: bool
    key_info: int
    author_key_en: bool
    mask_chip_key: bool
    signing_key_type: int  # 0=VCEK, 1=VLEK, 7=NONE
    cpuid_fam_id: int
    is_turin: bool
    current_tcb: SnpTcbVersion
    reported_tcb: SnpTcbVersion
    committed_tcb: SnpTcbVersion
    launch_tcb: SnpTcbVersion
    report_data: bytes  # 64B
    measurement: bytes  # 48B
    host_data: bytes    # 32B
    chip_id: bytes      # 64B


def parse_sev_snp_report(raw: bytes) -> ParsedSnpReport:
    """Parse AMD SEV-SNP ATTESTATION_REPORT (Firmware ABI Table 21/22/23, 1,184 bytes)."""
    if len(raw) < SNP_REPORT_MIN_LEN:
        raise ValueError(f"SEV-SNP report too short: {len(raw)} < {SNP_REPORT_MIN_LEN}")
    version, guest_svn = struct.unpack_from("<II", raw, 0x00)
    if version not in (2, 3, 5):
        raise ValueError(f"unsupported SEV-SNP report version: {version}")
    policy = struct.unpack_from("<Q", raw, 0x08)[0]
    vmpl = struct.unpack_from("<I", raw, 0x30)[0]
    sig_algo = struct.unpack_from("<I", raw, 0x34)[0]
    platform_info = struct.unpack_from("<Q", raw, 0x40)[0]
    key_info = struct.unpack_from("<I", raw, 0x48)[0]
    author_key_en = bool(key_info & 0x1)
    mask_chip_key = bool((key_info >> 1) & 0x1)
    signing_key_type = (key_info >> 2) & 0x7

    # Fix H2: fail closed on unrecognized CPU family IDs in Report v3+
    if version >= 3:
        cpuid_fam_id = raw[0x188]
        if cpuid_fam_id not in (0x19, 0x1A):
            raise ValueError(f"unsupported SEV-SNP CPUID family id: 0x{cpuid_fam_id:02x}")
    else:
        cpuid_fam_id = 0x19
    is_turin = cpuid_fam_id == 0x1A

    return ParsedSnpReport(
        version=version,
        guest_svn=guest_svn,
        policy=policy,
        vmpl=vmpl,
        signature_algo=sig_algo,
        smt_allowed=bool((policy >> 16) & 1),
        reserved_must_be_1=bool((policy >> 17) & 1),
        migrate_ma_allowed=bool((policy >> 18) & 1),
        debug_allowed=bool((policy >> 19) & 1),
        single_socket=bool((policy >> 20) & 1),
        cxl_allowed=bool((policy >> 21) & 1),
        platform_info=platform_info,
        platform_smt_en=bool(platform_info & 0x1),
        key_info=key_info,
        author_key_en=author_key_en,
        mask_chip_key=mask_chip_key,
        signing_key_type=signing_key_type,
        cpuid_fam_id=cpuid_fam_id,
        is_turin=is_turin,
        current_tcb=_decode_tcb_u64(raw[0x38:0x40], is_turin=is_turin),
        reported_tcb=_decode_tcb_u64(raw[0x180:0x188], is_turin=is_turin),
        committed_tcb=_decode_tcb_u64(raw[0x1E0:0x1E8], is_turin=is_turin),
        launch_tcb=_decode_tcb_u64(raw[0x1F0:0x1F8], is_turin=is_turin),
        report_data=raw[0x50:0x90],
        measurement=raw[0x90:0xC0],
        host_data=raw[0xC0:0xE0],
        chip_id=raw[0x1A0:0x1E0],
    )


def parse_amd_auxblob_certs(auxblob: bytes) -> dict[str, bytes]:
    """Parse GHCB Extended Attestation Cert Table (UEFI mixed-endian GUIDs, strict terminator & bounds; Fix C2)."""
    if not auxblob:
        return {}
    entries: list[tuple[bytes, int, int]] = []
    off = 0
    terminated = False
    while off + 24 <= len(auxblob):
        guid = auxblob[off : off + 16]
        cert_off, cert_len = struct.unpack_from("<II", auxblob, off + 16)
        off += 24
        if guid == b"\x00" * 16:
            if cert_off != 0 or cert_len != 0:
                raise ValueError("malformed AMD auxblob zero terminator")
            terminated = True
            break
        entries.append((guid, cert_off, cert_len))
    if not terminated:
        raise ValueError("AMD auxblob cert table missing 24-byte all-zero terminator")
    table_end = off
    out: dict[str, bytes] = {}
    for guid, cert_off, cert_len in entries:
        if cert_len == 0 or cert_off < table_end or cert_off + cert_len > len(auxblob):
            raise ValueError(f"invalid cert entry bounds in AMD auxblob (off={cert_off}, len={cert_len}, table_end={table_end})")
        name = AMD_CERT_GUID_MAP.get(guid)
        if name is None:
            continue
        if name in out:
            raise ValueError(f"duplicate {name} certificate GUID in AMD auxblob")
        out[name] = auxblob[cert_off : cert_off + cert_len]
    return out


def _decode_der_uint8_ext(cert: x509.Certificate, oid: x509.ObjectIdentifier) -> Optional[int]:
    try:
        raw = cert.extensions.get_extension_for_oid(oid).value.value
    except x509.ExtensionNotFound:
        return None
    if len(raw) == 3 and raw[0] == 0x02 and raw[1] == 0x01 and not (raw[2] & 0x80):
        return raw[2]
    if len(raw) == 4 and raw[0] == 0x02 and raw[1] == 0x02 and raw[2] == 0x00 and (raw[3] & 0x80):
        return raw[3]
    raise ValueError(f"malformed DER uint8 extension for {oid.dotted_string}")


def _decode_amd_hwid_ext(cert: x509.Certificate, *, expected_len: int = 64) -> bytes:
    """Decode AMD VCEK hwID extension (64B on Milan/Genoa Family 0x19; 8B on Turin Family 0x1A; R4 C2)."""
    raw = cert.extensions.get_extension_for_oid(AMD_HWID_OID).value.value
    if len(raw) == expected_len:
        return raw
    if len(raw) == expected_len + 2 and raw[0] == 0x04 and raw[1] == expected_len:
        return raw[2:]
    raise ValueError(f"malformed VCEK hwID extension length: got {len(raw)}, expected {expected_len}")


def _check_cert_validity(cert: x509.Certificate, now: datetime.datetime, label: str) -> None:
    if now < cert.not_valid_before_utc or now > cert.not_valid_after_utc:
        raise ValueError(f"{label} certificate expired or not yet valid")


def _check_ca_constraints(
    cert: x509.Certificate,
    label: str,
    *,
    max_path_length: Optional[int] = None,
    require_crl_sign: bool = False,
) -> None:
    try:
        bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
    except x509.ExtensionNotFound as exc:
        raise ValueError(f"{label} missing BasicConstraints CA extension") from exc
    if not bc.ca:
        raise ValueError(f"{label} BasicConstraints.ca is False (not a CA)")
    if max_path_length is not None and (bc.path_length is None or bc.path_length > max_path_length):
        raise ValueError(f"{label} BasicConstraints.path_length={bc.path_length} exceeds {max_path_length}")
    try:
        ku = cert.extensions.get_extension_for_class(x509.KeyUsage).value
    except x509.ExtensionNotFound as exc:
        raise ValueError(f"{label} missing KeyUsage extension") from exc
    if not ku.key_cert_sign:
        raise ValueError(f"{label} KeyUsage.key_cert_sign is False")
    if require_crl_sign and not ku.crl_sign:
        raise ValueError(f"{label} KeyUsage.crl_sign is False")


def _verify_amd_rsa_pss_sha384(
    child: x509.Certificate,
    issuer: x509.Certificate,
    label: str,
    *,
    min_rsa_bits: int = 4096,
) -> None:
    """Strictly verify RSASSA-PSS with SHA-384 + MGF1-SHA384 (salt length 48) per AMD VCEK Spec #57230."""
    if child.issuer != issuer.subject:
        raise ValueError(f"{label} issuer DN does not match parent subject DN")
    if child.signature_algorithm_oid != SignatureAlgorithmOID.RSASSA_PSS:
        raise ValueError(f"{label} uses {child.signature_algorithm_oid._name}, expected RSASSA-PSS")
    if not isinstance(child.signature_hash_algorithm, hashes.SHA384):
        raise ValueError(f"{label} signature hash must be SHA-384")
    pub = issuer.public_key()
    if not isinstance(pub, rsa.RSAPublicKey):
        raise ValueError(f"{label} issuer key must be RSA")
    if pub.key_size < min_rsa_bits:
        raise ValueError(f"{label} issuer RSA key size {pub.key_size} < {min_rsa_bits}")
    pub.verify(
        child.signature,
        child.tbs_certificate_bytes,
        asym_padding.PSS(mgf=asym_padding.MGF1(hashes.SHA384()), salt_length=48),
        hashes.SHA384(),
    )


def verify_sev_snp_cert_chain_and_signature(
    raw_report: bytes,
    vcek_cert: bytes,
    ask_cert: bytes,
    ark_cert: bytes,
    *,
    expected_ark_sha256: str,
    min_tcb: Optional[SnpTcbVersion] = None,
    allow_unpinned_tcb: bool = False,
    crls: Optional[Sequence[bytes]] = None,
    allow_no_crl: bool = False,
    min_rsa_bits: int = 4096,
    check_hwid: bool = True,
    check_tcb: bool = True,
    now: Optional[datetime.datetime] = None,
) -> Optional[str]:
    """Verify AMD SEV-SNP ARK -> ASK -> VCEK chain (PEM or DER), CRLs, TCB floors, hwID, and ECDSA-P384 sig."""
    try:
        if not expected_ark_sha256 or len(expected_ark_sha256) != 64:
            return "expected_ark_sha256 must be a pinned 64-char SHA-256 hex fingerprint"
        if min_tcb is None and not allow_unpinned_tcb:
            return "min_tcb must be pinned (fail-closed against vulnerable CPU/microcode TCBs)"
        if not crls and not allow_no_crl:
            return "AMD KDS CRL must be supplied (fail-closed; pass allow_no_crl=True only for offline tests)"

        rep = parse_sev_snp_report(raw_report)
        if rep.signature_algo != 1:
            return f"unsupported SEV-SNP signature_algo={rep.signature_algo} (expected 1 = ECDSA-P384-SHA384)"
        if rep.signing_key_type != 0:
            return f"unexpected SEV-SNP signing_key_type={rep.signing_key_type} (expected 0 = VCEK)"
        if rep.mask_chip_key:
            return "SEV-SNP KEY_INFO has MASK_CHIP_KEY=1"
        if rep.author_key_en:
            return "SEV-SNP KEY_INFO has AUTHOR_KEY_EN=1 (unpinned author key)"

        ark = _load_x509_cert(ark_cert)
        ask = _load_x509_cert(ask_cert)
        vcek = _load_x509_cert(vcek_cert)
        check_now = now or datetime.datetime.now(datetime.timezone.utc)

        got_fp = ark.fingerprint(hashes.SHA256()).hex()
        if got_fp != expected_ark_sha256.lower():
            return f"untrusted ARK root fingerprint: got {got_fp}, expected {expected_ark_sha256.lower()}"

        _check_cert_validity(ark, check_now, "ARK")
        _check_cert_validity(ask, check_now, "ASK")
        _check_cert_validity(vcek, check_now, "VCEK")
        _check_ca_constraints(ark, "ARK", require_crl_sign=bool(crls))
        _check_ca_constraints(ask, "ASK", max_path_length=0)
        try:
            if vcek.extensions.get_extension_for_class(x509.BasicConstraints).value.ca:
                return "VCEK certificate unexpectedly has BasicConstraints.ca=True"
        except x509.ExtensionNotFound:
            pass
        try:
            vcek_ku = vcek.extensions.get_extension_for_class(x509.KeyUsage).value
        except x509.ExtensionNotFound:
            # Live AMD KDS VCEKs (Milan, Genoa, Turin) omit KeyUsage and BasicConstraints (R4 C1)
            vcek_ku = None
        if vcek_ku is not None and (not vcek_ku.digital_signature or vcek_ku.key_cert_sign or vcek_ku.crl_sign):
            return "VCEK KeyUsage must allow digital_signature and forbid key_cert_sign/crl_sign"

        _verify_amd_rsa_pss_sha384(ark, ark, "ARK", min_rsa_bits=min_rsa_bits)
        _verify_amd_rsa_pss_sha384(ask, ark, "ASK", min_rsa_bits=min_rsa_bits)
        _verify_amd_rsa_pss_sha384(vcek, ask, "VCEK", min_rsa_bits=min_rsa_bits)

        # Fix H2: issuer-scoped CRL validation with mandatory nextUpdate, lastUpdate, and crl_sign check
        if crls:
            for crl_blob in crls:
                crl = _load_x509_crl(crl_blob)
                if crl.next_update_utc is None:
                    return "AMD KDS CRL missing nextUpdate"
                if check_now < crl.last_update_utc or check_now > crl.next_update_utc:
                    return "AMD KDS CRL expired or not yet valid"
                for ext in crl.extensions:
                    if isinstance(ext.value, (x509.DeltaCRLIndicator, x509.IssuingDistributionPoint)):
                        return f"unsupported scoped/delta CRL extension: {ext.oid.dotted_string}"
                    if ext.critical:
                        return f"unrecognized critical CRL extension: {ext.oid.dotted_string}"
                if crl.signature_algorithm_oid != SignatureAlgorithmOID.RSASSA_PSS:
                    return f"unexpected CRL signature algorithm OID: {crl.signature_algorithm_oid.dotted_string}"
                if not isinstance(crl.signature_hash_algorithm, hashes.SHA384):
                    return f"unexpected CRL signature hash algorithm: {crl.signature_hash_algorithm!r}"
                if crl.issuer == ark.subject:
                    issuer_cert, scope_label, target_serial = ark, "ARK", ask.serial_number
                elif crl.issuer == ask.subject:
                    issuer_cert, scope_label, target_serial = ask, "ASK", vcek.serial_number
                else:
                    return "CRL issuer does not match ARK or ASK"
                _check_ca_constraints(issuer_cert, f"{scope_label} CRL issuer", require_crl_sign=True)
                issuer_pub = issuer_cert.public_key()
                if not isinstance(issuer_pub, rsa.RSAPublicKey) or issuer_pub.key_size < min_rsa_bits:
                    return f"{scope_label} CRL issuer RSA key invalid"
                issuer_pub.verify(
                    crl.signature,
                    crl.tbs_certlist_bytes,
                    asym_padding.PSS(mgf=asym_padding.MGF1(hashes.SHA384()), salt_length=48),
                    hashes.SHA384(),
                )
                if crl.get_revoked_certificate_by_serial_number(target_serial) is not None:
                    return f"{'ASK' if scope_label == 'ARK' else 'VCEK'} certificate is revoked in {scope_label} CRL"

        if check_hwid:
            if rep.is_turin:
                # AMD Turin (Family 0x1A): 8-byte hwID in chip_id[:8] + 56 zero pad bytes (R4 C2)
                if rep.chip_id[:8] == b"\x00" * 8 or rep.chip_id[8:] != b"\x00" * 56:
                    return "SEV-SNP Turin report chip_id is masked or has non-zero trailing bytes"
                hwid_bytes = _decode_amd_hwid_ext(vcek, expected_len=8)
                if hwid_bytes != rep.chip_id[:8]:
                    return "Turin VCEK 8-byte hwID extension does not match SEV-SNP report chip_id[:8]"
            else:
                if rep.chip_id == b"\x00" * 64:
                    return "SEV-SNP report chip_id is all-zero (masked)"
                hwid_bytes = _decode_amd_hwid_ext(vcek, expected_len=64)
                if hwid_bytes != rep.chip_id:
                    return "VCEK hwID extension does not match SEV-SNP report chip_id"

        if check_tcb:
            tcb_checks = [
                ("blSPL", AMD_BL_SPL_OID, rep.reported_tcb.bl_spl),
                ("teeSPL", AMD_TEE_SPL_OID, rep.reported_tcb.tee_spl),
                ("snpSPL", AMD_SNP_SPL_OID, rep.reported_tcb.snp_spl),
                ("ucodeSPL", AMD_UCODE_SPL_OID, rep.reported_tcb.ucode_spl),
            ]
            if rep.is_turin:
                tcb_checks.append(("fmcSPL", AMD_FMC_SPL_OID, rep.reported_tcb.fmc_spl))
            for label, oid, rep_val in tcb_checks:
                cert_val = _decode_der_uint8_ext(vcek, oid)
                if cert_val is None:
                    return f"VCEK missing AMD TCB extension {label} ({oid.dotted_string})"
                if cert_val != rep_val:
                    return f"VCEK {label}={cert_val} does not match report reported_tcb={rep_val}"

        # Fix H2: enforce min_tcb independently of check_tcb, across ALL 4 TCB fields (incl. committed_tcb)
        if min_tcb is not None:
            for tcb_name, tcb_obj in (
                ("reported_tcb", rep.reported_tcb),
                ("current_tcb", rep.current_tcb),
                ("committed_tcb", rep.committed_tcb),
                ("launch_tcb", rep.launch_tcb),
            ):
                if not tcb_obj.meets_floor(min_tcb):
                    return f"SEV-SNP {tcb_name} ({tcb_obj}) is below required min_tcb ({min_tcb})"

        if raw_report[0x2D0:0x2E8] != b"\x00" * 24 or raw_report[0x318:0x330] != b"\x00" * 24:
            return "non-zero high padding bytes in SEV-SNP ECDSA-P384 signature"
        if raw_report[0x330:0x4A0] != b"\x00" * 368:
            return "non-zero reserved tail (0x330..0x4A0) in SEV-SNP ECDSA-P384 signature"
        r_int = int.from_bytes(raw_report[0x2A0:0x2D0], "little")
        s_int = int.from_bytes(raw_report[0x2E8:0x318], "little")
        if not (1 <= r_int < P384_ORDER and 1 <= s_int < P384_ORDER):
            return "out-of-range ECDSA-P384 signature component in SEV-SNP report"
        der_sig = asym_utils.encode_dss_signature(r_int, s_int)
        vcek_pub = vcek.public_key()
        if not isinstance(vcek_pub, ec.EllipticCurvePublicKey) or not isinstance(vcek_pub.curve, ec.SECP384R1):
            return "VCEK public key must be ECDSA on curve SECP384R1"
        vcek_pub.verify(der_sig, raw_report[0x000:0x2A0], ec.ECDSA(hashes.SHA384()))
        return None
    except Exception as exc:  # noqa: BLE001
        return str(exc)


# Official AMD SEV-SNP ARK root certificate SHA-256 fingerprints (verified live against kdsintf.amd.com)
AMD_KDS_BASE_URL = "https://kdsintf.amd.com/vcek/v1"
MAX_AMD_KDS_BYTES = 65_536
AMD_ARK_SHA256: dict[str, str] = {
    "Milan": "69d063b45344d26a2e94e1f4210de49ef555308287d4c174445c95639a540bcd",
    "Genoa": "4c6598d19c18719c5dfd4a7d335f674e5bfe1d8f800cea2cf270c10d103db2f1",
    "Turin": "1f084161a44bb6d93778a904877d4819cafa5d05ef4193b2ded9dd9c73dd3f6a",
}


def _kds_https_get(url: str, *, timeout: float = 15.0) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "kdsintf.amd.com"
        or parsed.port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(f"refusing non-AMD KDS URL: {url!r}")
    req = urllib.request.Request(url, headers={"User-Agent": f"llmverify/{TEE_PROTOCOL_VERSION}"})
    with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
        data = resp.read(MAX_AMD_KDS_BYTES + 1)
    if len(data) > MAX_AMD_KDS_BYTES:
        raise ValueError(f"AMD KDS response exceeded {MAX_AMD_KDS_BYTES} bytes")
    return data


def _preflight_snp_report_for_kds(
    raw_report: bytes, rep: ParsedSnpReport, product: str, min_tcb: Optional[SnpTcbVersion]
) -> Optional[str]:
    """Validate cheap local report invariants & ECDSA bounds BEFORE hitting AMD KDS (prevents 429 exhaustion; R5 / R8 M3)."""
    if rep.is_turin != (product == "Turin"):
        return f"SEV-SNP report CPU family (is_turin={rep.is_turin}) does not match product={product!r}"
    if rep.signature_algo != 1:
        return f"unsupported SEV-SNP signature_algo={rep.signature_algo} (expected 1 = ECDSA-P384-SHA384)"
    if rep.signing_key_type != 0:
        return f"unexpected SEV-SNP signing_key_type={rep.signing_key_type} (expected 0 = VCEK)"
    if rep.mask_chip_key:
        return "SEV-SNP KEY_INFO has MASK_CHIP_KEY=1"
    if rep.author_key_en:
        return "SEV-SNP KEY_INFO has AUTHOR_KEY_EN=1 (unpinned author key)"
    if rep.is_turin:
        if rep.chip_id[:8] == b"\x00" * 8 or rep.chip_id[8:] != b"\x00" * 56:
            return "SEV-SNP Turin report chip_id is masked or has non-zero trailing bytes"
    elif rep.chip_id == b"\x00" * 64:
        return "SEV-SNP report chip_id is all-zero (masked)"
    if raw_report[0x2D0:0x2E8] != b"\x00" * 24 or raw_report[0x318:0x330] != b"\x00" * 24:
        return "SEV-SNP ECDSA signature high-padding bytes are non-zero"
    if raw_report[0x330:0x4A0] != b"\x00" * 368:
        return "SEV-SNP ECDSA signature reserved tail (0x330..0x4A0) is non-zero"
    sig_r = int.from_bytes(raw_report[0x2A0:0x2D0], "little")
    sig_s = int.from_bytes(raw_report[0x2E8:0x318], "little")
    if not (1 <= sig_r < P384_ORDER and 1 <= sig_s < P384_ORDER):
        return "SEV-SNP ECDSA signature r/s out of P-384 curve order range"
    if min_tcb is not None:
        for tcb_name, tcb_obj in (
            ("reported_tcb", rep.reported_tcb),
            ("current_tcb", rep.current_tcb),
            ("committed_tcb", rep.committed_tcb),
            ("launch_tcb", rep.launch_tcb),
        ):
            if not tcb_obj.meets_floor(min_tcb):
                return f"SEV-SNP {tcb_name} ({tcb_obj}) is below required min_tcb ({min_tcb})"
    return None


def _verify_kds_chain_and_crl(
    ask_b: bytes, ark_b: bytes, crl_b: bytes, pinned_ark: str, check_now: datetime.datetime, min_rsa_bits: int
) -> tuple[Optional[str], Optional[x509.Certificate], Optional[x509.Certificate], Optional[x509.CertificateRevocationList]]:
    """Verify ARK root pin, ASK->ARK chain, and ARK CRL independently so authentic KDS chain can be cached (R8 M3)."""
    try:
        ark = _load_x509_cert(ark_b)
        ask = _load_x509_cert(ask_b)
        crl = _load_x509_crl(crl_b)
        got_fp = ark.fingerprint(hashes.SHA256()).hex()
        if got_fp != pinned_ark:
            return f"untrusted ARK root fingerprint: got {got_fp}, expected {pinned_ark}", None, None, None
        _check_cert_validity(ark, check_now, "ARK")
        _check_cert_validity(ask, check_now, "ASK")
        _check_ca_constraints(ark, "ARK", require_crl_sign=True)
        _check_ca_constraints(ask, "ASK", max_path_length=0)
        _verify_amd_rsa_pss_sha384(ark, ark, "ARK", min_rsa_bits=min_rsa_bits)
        _verify_amd_rsa_pss_sha384(ask, ark, "ASK", min_rsa_bits=min_rsa_bits)
        if crl.next_update_utc is None:
            return "AMD KDS CRL missing nextUpdate", None, None, None
        if check_now < crl.last_update_utc or check_now > crl.next_update_utc:
            return "AMD KDS CRL expired or not yet valid", None, None, None
        for ext in crl.extensions:
            if isinstance(ext.value, (x509.DeltaCRLIndicator, x509.IssuingDistributionPoint)):
                return f"unsupported scoped/delta CRL extension: {ext.oid.dotted_string}", None, None, None
            if ext.critical:
                return f"unrecognized critical CRL extension: {ext.oid.dotted_string}", None, None, None
        if crl.signature_algorithm_oid != SignatureAlgorithmOID.RSASSA_PSS:
            return f"unexpected CRL signature algorithm OID: {crl.signature_algorithm_oid.dotted_string}", None, None, None
        if not isinstance(crl.signature_hash_algorithm, hashes.SHA384):
            return f"unexpected CRL signature hash algorithm: {crl.signature_hash_algorithm!r}", None, None, None
        if crl.issuer != ark.subject:
            return "CRL issuer does not match ARK", None, None, None
        ark_pub = ark.public_key()
        if not isinstance(ark_pub, rsa.RSAPublicKey) or ark_pub.key_size < min_rsa_bits:
            return "ARK CRL issuer RSA key invalid", None, None, None
        ark_pub.verify(
            crl.signature,
            crl.tbs_certlist_bytes,
            asym_padding.PSS(mgf=asym_padding.MGF1(hashes.SHA384()), salt_length=48),
            hashes.SHA384(),
        )
        if crl.get_revoked_certificate_by_serial_number(ask.serial_number) is not None:
            return "ASK certificate is revoked in ARK CRL", None, None, None
        return None, ark, ask, crl
    except Exception as exc:  # noqa: BLE001
        return str(exc), None, None, None


def _verify_kds_vcek(
    vcek_b: bytes, ask: x509.Certificate, rep: ParsedSnpReport, check_now: datetime.datetime, min_rsa_bits: int
) -> Optional[str]:
    """Verify VCEK cert against verified ASK, hwID, and reported_tcb independently of quote signature (R8 M3)."""
    try:
        vcek = _load_x509_cert(vcek_b)
        _check_cert_validity(vcek, check_now, "VCEK")
        try:
            if vcek.extensions.get_extension_for_class(x509.BasicConstraints).value.ca:
                return "VCEK certificate unexpectedly has BasicConstraints.ca=True"
        except x509.ExtensionNotFound:
            pass
        try:
            vcek_ku = vcek.extensions.get_extension_for_class(x509.KeyUsage).value
        except x509.ExtensionNotFound:
            vcek_ku = None
        if vcek_ku is not None and (not vcek_ku.digital_signature or vcek_ku.key_cert_sign or vcek_ku.crl_sign):
            return "VCEK KeyUsage must allow digital_signature and forbid key_cert_sign/crl_sign"
        _verify_amd_rsa_pss_sha384(vcek, ask, "VCEK", min_rsa_bits=min_rsa_bits)
        if rep.is_turin:
            if _decode_amd_hwid_ext(vcek, expected_len=8) != rep.chip_id[:8]:
                return "Turin VCEK 8-byte hwID extension does not match SEV-SNP report chip_id[:8]"
        else:
            if _decode_amd_hwid_ext(vcek, expected_len=64) != rep.chip_id:
                return "VCEK hwID extension does not match SEV-SNP report chip_id"
        tcb_checks = [
            ("blSPL", AMD_BL_SPL_OID, rep.reported_tcb.bl_spl),
            ("teeSPL", AMD_TEE_SPL_OID, rep.reported_tcb.tee_spl),
            ("snpSPL", AMD_SNP_SPL_OID, rep.reported_tcb.snp_spl),
            ("ucodeSPL", AMD_UCODE_SPL_OID, rep.reported_tcb.ucode_spl),
        ]
        if rep.is_turin:
            tcb_checks.append(("fmcSPL", AMD_FMC_SPL_OID, rep.reported_tcb.fmc_spl))
        for label, oid, rep_val in tcb_checks:
            if _decode_der_uint8_ext(vcek, oid) != rep_val:
                return f"VCEK {label} does not match SEV-SNP report reported_tcb"
        return None
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def amd_kds_vcek_url(rep: ParsedSnpReport, product: str) -> str:
    """Build exact AMD KDS VCEK URL (64B chip_id for Milan/Genoa; 8B chip_id + fmcSPL for Turin)."""
    if product not in AMD_ARK_SHA256:
        raise ValueError(f"unsupported AMD SEV-SNP product: {product!r} (expected one of {sorted(AMD_ARK_SHA256)})")
    if rep.is_turin != (product == "Turin"):
        raise ValueError(f"SEV-SNP report CPU family (is_turin={rep.is_turin}) does not match product={product!r}")
    t = rep.reported_tcb
    if rep.is_turin:
        hwid_hex = rep.chip_id[:8].hex()
        q = f"fmcSPL={t.fmc_spl:02d}&blSPL={t.bl_spl:02d}&teeSPL={t.tee_spl:02d}&snpSPL={t.snp_spl:02d}&ucodeSPL={t.ucode_spl:02d}"
    else:
        hwid_hex = rep.chip_id.hex()
        q = f"blSPL={t.bl_spl:02d}&teeSPL={t.tee_spl:02d}&snpSPL={t.snp_spl:02d}&ucodeSPL={t.ucode_spl:02d}"
    return f"{AMD_KDS_BASE_URL}/{product}/{hwid_hex}?{q}"


def fetch_amd_kds_bundle(
    raw_report: bytes,
    *,
    product: str,
    aux_certs: bytes = b"",
    timeout: float = 15.0,
    fetcher: Optional[Callable[[str], bytes]] = None,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Fetch `(vcek_bytes, ask_bytes, ark_bytes, crl_bytes)` from AMD KDS (reusing auxblob VCEK only; R5)."""
    if product not in AMD_ARK_SHA256:
        raise ValueError(f"unsupported AMD SEV-SNP product: {product!r}")
    rep = parse_sev_snp_report(raw_report)
    if rep.is_turin != (product == "Turin"):
        raise ValueError(f"SEV-SNP report CPU family (is_turin={rep.is_turin}) does not match product={product!r}")
    _fetch = fetcher or (lambda u: _kds_https_get(u, timeout=timeout))
    aux = parse_amd_auxblob_certs(aux_certs) if aux_certs else {}
    # Always fetch fresh ASK+ARK cert_chain + CRL from KDS (avoids stale/revoked hypervisor auxblob ASK on Genoa)
    ask_bytes, ark_bytes = parse_amd_cert_chain(_fetch(f"{AMD_KDS_BASE_URL}/{product}/cert_chain"))
    crl_bytes = _fetch(f"{AMD_KDS_BASE_URL}/{product}/crl")
    vcek_bytes = aux["vcek"] if "vcek" in aux else _fetch(amd_kds_vcek_url(rep, product))
    return vcek_bytes, ask_bytes, ark_bytes, crl_bytes


def make_amd_sev_snp_verifier(
    *,
    product: str,
    min_tcb: SnpTcbVersion,
    expected_ark_sha256: Optional[str] = None,
    cache_ttl_s: float = 3600.0,
    timeout: float = 15.0,
    min_rsa_bits: int = 4096,
    fetcher: Optional[Callable[[str], bytes]] = None,
) -> Callable[[str, bytes, bytes], Optional[str]]:
    """Return a ready-to-use `signature_verifier` callback backed by AMD KDS (lock-free I/O + CRL expiry aware; R5)."""
    if product not in AMD_ARK_SHA256:
        raise ValueError(f"unsupported AMD SEV-SNP product: {product!r}")
    if expected_ark_sha256 is None:
        pinned_ark = AMD_ARK_SHA256[product]
    else:
        if not isinstance(expected_ark_sha256, str) or len(expected_ark_sha256) != 64:
            raise ValueError("expected_ark_sha256 must be a 64-char hex SHA-256 fingerprint")
        bytes.fromhex(expected_ark_sha256)
        pinned_ark = expected_ark_sha256.lower()
    _fetch = fetcher or (lambda u: _kds_https_get(u, timeout=timeout))
    lock = threading.Lock()
    # chain_cache[product] = (fetched_mono, crl_next_update_utc, ask_b, ark_b, crl_b)
    chain_cache: dict[str, tuple[float, datetime.datetime, bytes, bytes, bytes]] = {}
    vcek_cache: dict[tuple[bytes, SnpTcbVersion], tuple[float, bytes]] = {}
    max_vcek_entries = 64

    def _verify(tee_type: str, raw_quote: bytes, aux_certs: bytes) -> Optional[str]:
        if tee_type != "sev-snp":
            return f"AMD SEV-SNP verifier cannot verify tee_type={tee_type!r}"
        try:
            rep = parse_sev_snp_report(raw_quote)
            pre_err = _preflight_snp_report_for_kds(raw_quote, rep, product, min_tcb)
            if pre_err is not None:
                return pre_err
            try:
                aux = parse_amd_auxblob_certs(aux_certs) if aux_certs else {}
            except ValueError:
                # R8 M3: malformed untrusted hypervisor auxblob falls back cleanly to AMD KDS
                aux = {}

            # 1. Verify & cache cert_chain + CRL independently (R7 M1 + R8 M3: no poisoning AND no KDS 429 on bad quotes!)
            now_mono = time.monotonic()
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            ask_b = ark_b = crl_b = None
            ask_cert: Optional[x509.Certificate] = None
            with lock:
                cached = chain_cache.get(product)
                if cached is not None and (now_mono - cached[0]) < cache_ttl_s and now_utc < cached[1]:
                    _, _, ask_b, ark_b, crl_b = cached
            if ask_b is None:
                ask_b, ark_b = parse_amd_cert_chain(_fetch(f"{AMD_KDS_BASE_URL}/{product}/cert_chain"))
                crl_b = _fetch(f"{AMD_KDS_BASE_URL}/{product}/crl")
                chain_err, _, ask_cert, crl_obj = _verify_kds_chain_and_crl(
                    ask_b, ark_b, crl_b, pinned_ark, now_utc, min_rsa_bits
                )
                if chain_err is not None or crl_obj is None or crl_obj.next_update_utc is None:
                    return chain_err or "AMD KDS chain/CRL verification failed"
                with lock:
                    chain_cache[product] = (time.monotonic(), crl_obj.next_update_utc, ask_b, ark_b, crl_b)
            else:
                ask_cert = _load_x509_cert(ask_b)

            # 2. Verify VCEK independently; only fall back from auxblob to KDS if aux VCEK itself fails (R8 M3)
            vkey = (rep.chip_id[:8] if rep.is_turin else rep.chip_id, rep.reported_tcb)
            vcek_b: Optional[bytes] = None
            if "vcek" in aux:
                if _verify_kds_vcek(aux["vcek"], ask_cert, rep, now_utc, min_rsa_bits) is None:
                    vcek_b = aux["vcek"]
            if vcek_b is None:
                now_mono = time.monotonic()
                with lock:
                    vc = vcek_cache.get(vkey)
                    if vc is not None and (now_mono - vc[0]) < cache_ttl_s:
                        vcek_b = vc[1]
                if vcek_b is None:
                    cand_vcek = _fetch(amd_kds_vcek_url(rep, product))
                    vcek_err = _verify_kds_vcek(cand_vcek, ask_cert, rep, now_utc, min_rsa_bits)
                    if vcek_err is not None:
                        return vcek_err
                    vcek_b = cand_vcek
                    with lock:
                        vcek_cache.pop(vkey, None)
                        if len(vcek_cache) >= max_vcek_entries:
                            vcek_cache.pop(next(iter(vcek_cache)))
                        vcek_cache[vkey] = (time.monotonic(), vcek_b)

            return verify_sev_snp_cert_chain_and_signature(
                raw_quote,
                vcek_b,
                ask_b,
                ark_b,
                expected_ark_sha256=pinned_ark,
                min_tcb=min_tcb,
                crls=[crl_b],
                min_rsa_bits=min_rsa_bits,
            )
        except Exception as exc:  # noqa: BLE001
            return str(exc)

    return _verify


@dataclass
class ParsedTdxQuote:
    version: int
    att_key_type: int
    tee_type: int
    body_type: int
    tee_tcb_svn: bytes    # 16B
    mrseam: bytes         # 48B
    mrsignerseam: bytes   # 48B
    seam_attributes: int  # u64 LE
    td_attributes: int    # u64 LE
    debug_allowed: bool
    sept_ve_disable: bool
    migratable: bool
    perfmon_allowed: bool
    xfam: bytes           # 8B
    mrtd: bytes           # 48B
    mrconfigid: bytes     # 48B
    mrowner: bytes        # 48B
    mrownerconfig: bytes  # 48B
    rtmr0: bytes          # 48B
    rtmr1: bytes          # 48B
    rtmr2: bytes          # 48B
    rtmr3: bytes          # 48B
    report_data: bytes    # 64B
    mrservicetd: bytes    # 48B


def parse_tdx_quote(raw: bytes) -> ParsedTdxQuote:
    """Parse Intel TDX DCAP Quote v4 or v5 (body_type 2=584B TD1.0, body_type 3=648B TD1.5; Fix H3)."""
    if len(raw) < TDX_QUOTE_V4_MIN_LEN:
        raise ValueError(f"TDX quote too short: {len(raw)} < {TDX_QUOTE_V4_MIN_LEN}")
    version, att_key_type, tee_type = struct.unpack_from("<HHI", raw, 0)
    if version not in (4, 5):
        raise ValueError(f"unsupported TDX quote version: {version}")
    if att_key_type != 2:
        raise ValueError(f"unsupported TDX att_key_type={att_key_type} (expected 2 = ECDSA-P256)")
    if tee_type != 0x00000081:
        raise ValueError(f"not a TDX quote (tee_type=0x{tee_type:08x}, expected 0x00000081)")
    if version == 4:
        body_type, body_size, body_off = 2, 584, 48
    else:
        body_type, body_size = struct.unpack_from("<HI", raw, 48)
        expected_size = 584 if body_type == 2 else (648 if body_type == 3 else None)
        if expected_size is None or body_size != expected_size:
            raise ValueError(f"unsupported TDX v5 body_type={body_type}, body_size={body_size}")
        body_off = 54
    if len(raw) < body_off + body_size:
        raise ValueError("truncated TDX quote body")
    b = raw[body_off : body_off + body_size]
    tee_tcb_svn = b[0x00:0x10]
    mrseam = b[0x10:0x40]
    mrsignerseam = b[0x40:0x70]
    seam_attributes = struct.unpack_from("<Q", b, 0x70)[0]
    td_attr = struct.unpack_from("<Q", b, 0x78)[0]
    xfam = b[0x80:0x88]
    mrtd = b[0x88:0xB8]
    mrconfigid = b[0xB8:0xE8]
    mrowner = b[0xE8:0x118]
    mrownerconfig = b[0x118:0x148]
    rtmr0 = b[0x148:0x178]
    rtmr1 = b[0x178:0x1A8]
    rtmr2 = b[0x1A8:0x1D8]
    rtmr3 = b[0x1D8:0x208]
    report_data = b[0x208:0x248]
    mrservicetd = b[0x258:0x288] if body_size >= 648 else (b"\x00" * 48)
    return ParsedTdxQuote(
        version=version,
        att_key_type=att_key_type,
        tee_type=tee_type,
        body_type=body_type,
        tee_tcb_svn=tee_tcb_svn,
        mrseam=mrseam,
        mrsignerseam=mrsignerseam,
        seam_attributes=seam_attributes,
        td_attributes=td_attr,
        debug_allowed=bool((td_attr >> 0) & 1),
        sept_ve_disable=bool((td_attr >> 28) & 1),
        migratable=bool((td_attr >> 29) & 1),
        perfmon_allowed=bool((td_attr >> 63) & 1),
        xfam=xfam,
        mrtd=mrtd,
        mrconfigid=mrconfigid,
        mrowner=mrowner,
        mrownerconfig=mrownerconfig,
        rtmr0=rtmr0,
        rtmr1=rtmr1,
        rtmr2=rtmr2,
        rtmr3=rtmr3,
        report_data=report_data,
        mrservicetd=mrservicetd,
    )


# ---------------------------------------------------------------------------
# Hardware attestation providers (configfs-tsm on Linux 6.7+ for TDX & SEV-SNP)
# ---------------------------------------------------------------------------

def get_configfs_tsm_quote(report_data: bytes) -> tuple[str, bytes, bytes]:
    """Request a real hardware attestation quote via Linux 6.7+ configfs-tsm with generation tear-check."""
    if len(report_data) != 64:
        raise ValueError("report_data must be 64 bytes")
    if not TSM_REPORT_ROOT.exists():
        raise FileNotFoundError(f"{TSM_REPORT_ROOT} not available (not running inside a Linux TSM Confidential VM)")
    entry = TSM_REPORT_ROOT / f"llmverify-{os.getpid()}-{secrets.token_hex(6)}"
    entry.mkdir()
    try:
        (entry / "inblob").write_bytes(report_data)
        gen_path = entry / "generation"
        gen_before = gen_path.read_text().strip() if gen_path.exists() else None
        provider = (entry / "provider").read_text().strip()
        quote = (entry / "outblob").read_bytes()
        if not quote:
            raise RuntimeError("empty quote returned by configfs-tsm outblob")
        aux_path = entry / "auxblob"
        aux = aux_path.read_bytes() if aux_path.exists() else b""
        gen_after = gen_path.read_text().strip() if gen_path.exists() else None
        if gen_before is not None and gen_before != gen_after:
            raise RuntimeError("torn configfs-tsm read detected (generation changed mid-read)")
        tee_type = "sev-snp" if "sev" in provider.lower() else ("intel-tdx" if "tdx" in provider.lower() else provider)
        return tee_type, quote, aux
    finally:
        try:
            entry.rmdir()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Enclave Identity & Server
# ---------------------------------------------------------------------------

def sha256_file(path: str | os.PathLike) -> str:
    """Compute SHA-256 of a model file directly from an O_RDONLY descriptor (no fd leak; Fix M4)."""
    h = hashlib.sha256()
    fd = os.open(os.fspath(path), os.O_RDONLY)
    try:
        f = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise
    with f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class EnclaveIdentity:
    """RAM-only enclave identity binding X25519 E2EE key, Ed25519 receipt key, model hash, and KV policy."""

    def __init__(
        self,
        model_info: dict,
        model_sha256_hex: str,
        *,
        eos_ids: Optional[Sequence[int]] = None,
        n_vocab: Optional[int] = None,
        allow_unattested_dev: bool = False,
        quote_provider: Optional[Callable[[bytes], tuple[str, bytes, bytes]]] = None,
    ):
        self.hpke_priv = X25519PrivateKey.generate()
        self.hpke_pub = self.hpke_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.signer = Signer()
        self.ed25519_pub = bytes.fromhex(self.signer.public_hex)
        self.model_sha256 = bytes.fromhex(model_sha256_hex)
        if len(self.model_sha256) != 32:
            raise ValueError("model_sha256_hex must be 64 hex chars (32 bytes)")
        self.model_info = dict(model_info)
        if self.model_info.get("sha256") and self.model_info["sha256"].lower() != self.model_sha256.hex():
            raise ValueError("model_info['sha256'] conflicts with model_sha256_hex")
        self.model_info["sha256"] = self.model_sha256.hex()
        self.boot_time = int(time.time())

        self.policy: dict = {
            "prefix_caching": False,
            "kv_isolation": "per-request-ephemeral",
            "disk_persistence": False,
            "dynamic_signing_keys": False,
            "receipt_version": "llmverify-receipt-v2",
            "boot_time": self.boot_time,
        }
        if isinstance(self.model_info.get("name"), str) and self.model_info["name"]:
            # R7 M2: commit model_name into policy_sha256 -> report_data so MITM proxies cannot spoof display name
            self.policy["model_name"] = self.model_info["name"]
        if eos_ids is not None:
            self.policy["eos_ids"] = sorted(int(x) for x in eos_ids)
        if n_vocab is not None:
            self.policy["n_vocab"] = int(n_vocab)
        self.policy_sha256 = compute_policy_sha256(self.policy)
        self.report_data = compute_report_data(self.hpke_pub, self.ed25519_pub, self.model_sha256, self.policy_sha256)

        if quote_provider is not None:
            self.tee_type, self.raw_quote, self.aux_certs = quote_provider(self.report_data)
            self.hardware_attested = True
        elif TSM_REPORT_ROOT.exists() and os.access(TSM_REPORT_ROOT, os.W_OK):
            self.tee_type, self.raw_quote, self.aux_certs = get_configfs_tsm_quote(self.report_data)
            self.hardware_attested = True
        elif allow_unattested_dev:
            self.tee_type = "unattested-dev"
            self.raw_quote = b""
            self.aux_certs = b""
            self.hardware_attested = False
        else:
            raise RuntimeError(
                "No hardware TEE attestation device found (/sys/kernel/config/tsm/report missing). "
                "Refusing to boot silently without attestation; pass allow_unattested_dev=True only for local dev."
            )

    def attestation_document(self) -> dict:
        return {
            "v": TEE_PROTOCOL_VERSION,
            "tee_type": self.tee_type,
            "hardware_attested": self.hardware_attested,
            "boot_time": self.boot_time,
            "hpke_pub_hex": self.hpke_pub.hex(),
            "ed25519_pub_hex": self.ed25519_pub.hex(),
            "model": self.model_info,
            "model_sha256": self.model_sha256.hex(),
            "policy": self.policy,
            "policy_sha256": self.policy_sha256.hex(),
            "report_data_hex": self.report_data.hex(),
            "quote_b64": base64.b64encode(self.raw_quote).decode("ascii"),
            "aux_certs_b64": base64.b64encode(self.aux_certs).decode("ascii"),
        }


def _check_provider_ephemeral_kv(provider: VerifiableProvider) -> None:
    """Fail closed if wrapped inference model is not strictly ephemeral-KV or uses non-loopback HTTP (Fix C1)."""
    model = provider.model
    if isinstance(model, ToyLM):
        return
    if not getattr(model, "ephemeral_kv_enforced", False):
        raise ValueError(
            f"Refusing to serve {type(model).__name__} inside TeeEnclaveServer: model does not enforce per-request "
            "ephemeral KV isolation (set cache_prompt=False, erase_slot=True, parallel=1 on UpstreamLlama)"
        )
    base = getattr(model, "base", None)
    if isinstance(base, str):
        parsed_base = urllib.parse.urlparse(base)
        if parsed_base.scheme not in ("http", "https") or parsed_base.hostname not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError(
                f"Refusing non-loopback upstream {base!r}: decrypted prompts must stay inside enclave loopback"
            )


class _PrefixedReader:
    """Prepends bytes already consumed during wall-clock header parsing ahead of rfile.read1()."""

    def __init__(self, prefix: bytes, rfile):
        self._buf = memoryview(prefix)
        self._rfile = rfile
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed or getattr(self._rfile, "closed", False)

    def read1(self, size: int = -1) -> bytes:
        if len(self._buf) > 0:
            if size < 0 or size >= len(self._buf):
                out = self._buf.tobytes()
                self._buf.release()
                self._buf = memoryview(b"")
                return out
            out = self._buf[:size].tobytes()
            rest = self._buf[size:].tobytes()
            self._buf.release()
            self._buf = memoryview(rest)
            return out
        return self._rfile.read1(size)

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunks = [self.read1(-1)] if len(self._buf) > 0 else []
            chunks.append(self._rfile.read())
            return b"".join(chunks)
        chunks = []
        rem = size
        while rem > 0:
            part = self.read1(rem)
            if not part:
                break
            chunks.append(part)
            rem -= len(part)
        return b"".join(chunks)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._buf.release()
            except Exception:  # noqa: BLE001
                pass
            self._rfile.close()


_RFC9110_HEADER_NAME_RE = re.compile(rb"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_RFC9110_HEADER_CTL_RE = re.compile(rb"[\x00-\x08\x0a-\x1f\x7f]")


class _BoundedTeeHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bounded BEFORE thread creation (R7 H1) with clean shutdown and suppressed tracebacks."""

    daemon_threads = True
    block_on_close = False
    request_queue_size = 64

    def __init__(self, server_address, RequestHandlerClass, *, max_total_connections: int):
        self._total_conn_sem = threading.BoundedSemaphore(max(2, int(max_total_connections)))
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request, client_address):
        if not self._total_conn_sem.acquire(blocking=False):
            # Saturated: refuse immediately WITHOUT spawning a thread (defeats thread/FD exhaustion DoS; R7 H1)
            try:
                request.settimeout(0.5)
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 16\r\n"
                    b"Cache-Control: no-store\r\n"
                    b"Connection: close\r\n\r\n"
                    b'{"error":"busy"}'
                )
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._total_conn_sem.release()
            self.shutdown_request(request)
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._total_conn_sem.release()

    def handle_error(self, request, client_address):
        # R7 L1: never dump internal stack traces/paths to stderr on client socket errors
        pass


class TeeEnclaveServer:
    """Minimal E2EE + hardware-attested HTTP front end wrapping VerifiableProvider."""

    def __init__(
        self,
        provider: VerifiableProvider,
        identity: EnclaveIdentity,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        cors_origin: Optional[str] = None,
        max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
    ):
        if provider.signer.public_hex != identity.signer.public_hex:
            raise ValueError("VerifiableProvider must use the enclave's quote-bound Signer")
        if provider.model_info.get("sha256", "").lower() != identity.model_sha256.hex():
            raise ValueError("VerifiableProvider model_info['sha256'] must match enclave's attested model_sha256")
        pol_eos = identity.policy.get("eos_ids")
        if not isinstance(pol_eos, list) or not pol_eos or sorted(pol_eos) != sorted(provider.eos):
            raise ValueError("EnclaveIdentity policy.eos_ids must be non-empty and match provider.eos (Fix H4)")
        _check_provider_ephemeral_kv(provider)
        self.provider = provider
        self.identity = identity
        self.cors_origin = cors_origin
        self._n_vocab = identity.policy.get("n_vocab")
        self._lock = threading.Lock()
        self._conn_sem = threading.BoundedSemaphore(max(1, int(max_concurrent_requests)))
        self._replay_lock = threading.Lock()
        self._replay_heap: list[tuple[int, bytes]] = []
        self._seen_replays: set[bytes] = set()
        self.httpd = _BoundedTeeHTTPServer(
            (host, port),
            self._make_handler(),
            max_total_connections=max(2, int(max_concurrent_requests)) * 2,
        )
        self.host, self.port = self.httpd.server_address[:2]
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _is_replay_seen(self, token: bytes) -> bool:
        with self._replay_lock:
            return token in self._seen_replays

    def _record_replay_token(self, token: bytes, req_ts: int, now_s: int) -> bool:
        """Min-heap expiration replay check called ONLY after payload validation (R4 H2: zero HoL blocking)."""
        with self._replay_lock:
            if abs(now_s - req_ts) > REQUEST_REPLAY_WINDOW_S:
                return False
            while self._replay_heap and self._replay_heap[0][0] < now_s:
                _, exp_tok = heapq.heappop(self._replay_heap)
                self._seen_replays.discard(exp_tok)
            if token in self._seen_replays:
                return False
            if len(self._seen_replays) >= MAX_REPLAY_CACHE:
                return False
            self._seen_replays.add(token)
            heapq.heappush(self._replay_heap, (req_ts + REQUEST_REPLAY_WINDOW_S, token))
            return True

    def _make_handler(self):
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            timeout = HEADER_READ_DEADLINE_S
            protocol_version = "HTTP/1.1"

            def version_string(self):
                return "llmverify-tee"

            def log_message(self, fmt, *args):  # noqa: A002
                pass

            def _send_cors(self):
                if server_ref.cors_origin is not None:
                    self.send_header("Access-Control-Allow-Origin", server_ref.cors_origin)
                    self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Content-Type")
                    if server_ref.cors_origin != "*":
                        self.send_header("Vary", "Origin")

            def _write_all_with_deadline(self, data: bytes, deadline_s: float = RESPONSE_WRITE_DEADLINE_S) -> None:
                """Hard wall-clock write deadline defeating non-streaming slow-reader DoS (R7 H4)."""
                deadline = time.monotonic() + deadline_s
                view = memoryview(data)
                sent = 0
                total = len(view)
                try:
                    while sent < total:
                        left_s = deadline - time.monotonic()
                        if left_s <= 0:
                            raise TimeoutError("response write exceeded wall-clock deadline")
                        self.connection.settimeout(left_s)
                        n = self.connection.send(view[sent : min(sent + 32768, total)])
                        if n <= 0:
                            raise OSError("socket closed during write")
                        sent += n
                finally:
                    self.connection.settimeout(REQUEST_READ_DEADLINE_S)

            def _send_json(self, code: int, obj: dict, *, head_only: bool = False):
                body = canonical(obj)
                self._headers_sent = True
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                self._send_cors()
                self.end_headers()
                if not head_only:
                    self._write_all_with_deadline(body)

            def _safe_send_json(self, code: int, obj: dict):
                try:
                    self._send_json(code, obj)
                except OSError:
                    pass

            def _read_exact_with_deadline(self, length: int) -> bytes:
                """Hard wall-clock deadline read defeating 1-byte-every-9s Slowloris trickle (Fix H5/R4 H1/R6 C2)."""
                deadline = time.monotonic() + REQUEST_READ_DEADLINE_S
                chunks: list[bytes] = []
                remaining = length
                try:
                    while remaining > 0:
                        left_s = deadline - time.monotonic()
                        if left_s <= 0:
                            raise TimeoutError("request body read exceeded wall-clock deadline")
                        self.connection.settimeout(left_s)
                        # R4 H1: read1() executes at most ONE recv() so wall-clock deadline cannot be reset per byte
                        chunk = self.rfile.read1(min(remaining, 65536))
                        if not chunk:
                            raise ValueError("unexpected EOF reading request body")
                        chunks.append(chunk)
                        remaining -= len(chunk)
                    return b"".join(chunks)
                finally:
                    # R6 C2: always restore socket timeout so slow uploads never poison subsequent writes
                    self.connection.settimeout(REQUEST_READ_DEADLINE_S)

            def handle_one_request(self):
                """Strict RFC 9112 parser with wall-clock header deadline & byte/count caps (R7 H1 / R8 M2)."""
                self.close_connection = True
                self._headers_sent = False
                self.requestline = ""
                self.request_version = "HTTP/1.1"
                deadline = time.monotonic() + HEADER_READ_DEADLINE_S
                buf = bytearray()
                header_end = -1
                try:
                    while header_end < 0:
                        left_s = deadline - time.monotonic()
                        if left_s <= 0:
                            return
                        self.connection.settimeout(left_s)
                        chunk = self.rfile.read1(min(4096, MAX_HTTP_HEADER_BYTES + 16 - len(buf)))
                        if not chunk:
                            return
                        buf.extend(chunk)
                        idx = buf.find(b"\r\n\r\n")
                        if idx >= 0:
                            header_end = idx
                            break
                        if len(buf) > MAX_HTTP_HEADER_BYTES:
                            self._safe_send_json(431, {"error": "request header fields too large"})
                            return
                except OSError:
                    return
                finally:
                    try:
                        self.connection.settimeout(REQUEST_READ_DEADLINE_S)
                    except OSError:
                        pass

                if header_end > MAX_HTTP_HEADER_BYTES:
                    self._safe_send_json(431, {"error": "request header fields too large"})
                    return
                raw_hdr = bytes(buf[:header_end])
                body_prefix = bytes(buf[header_end + 4 :])
                lines = raw_hdr.split(b"\r\n")
                if not lines or len(lines) - 1 > MAX_HTTP_HEADERS:
                    self._safe_send_json(400, {"error": "bad request"})
                    return
                # Reject bare CR or bare LF anywhere inside request line or headers (RFC 9112; R8 M2)
                if any((b"\r" in ln or b"\n" in ln) for ln in lines):
                    self._safe_send_json(400, {"error": "bad request"})
                    return
                req_parts = lines[0].split(b" ")
                if len(req_parts) != 3 or any(not p for p in req_parts):
                    self._safe_send_json(400, {"error": "bad request"})
                    return
                try:
                    command = req_parts[0].decode("ascii")
                    path = req_parts[1].decode("iso-8859-1")
                    version = req_parts[2].decode("ascii")
                except UnicodeDecodeError:
                    self._safe_send_json(400, {"error": "bad request"})
                    return
                if version not in ("HTTP/1.0", "HTTP/1.1"):
                    self._safe_send_json(505, {"error": "unsupported http version"})
                    return
                headers = self.MessageClass()
                for ln in lines[1:]:
                    # Reject empty lines, obs-fold leading SP/HTAB, missing colon, bad tchar name, or CTLs (R8 M2)
                    if not ln or ln[0] in (0x20, 0x09) or b":" not in ln:
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    hname, hval = ln.split(b":", 1)
                    if not _RFC9110_HEADER_NAME_RE.match(hname) or _RFC9110_HEADER_CTL_RE.search(hval):
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    headers.add_header(hname.decode("ascii"), hval.strip(b" \t").decode("iso-8859-1"))
                self.requestline = lines[0].decode("iso-8859-1")
                self.command = command
                self.path = path
                self.request_version = version
                self.headers = headers
                if body_prefix:
                    self.rfile = _PrefixedReader(body_prefix, self.rfile)
                dispatch = {
                    "GET": self.do_GET,
                    "HEAD": self.do_HEAD,
                    "POST": self.do_POST,
                    "OPTIONS": self.do_OPTIONS,
                }
                method = dispatch.get(command)
                if method is None:
                    self._safe_send_json(405, {"error": "method not allowed"})
                    return
                method()

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self._send_cors()
                self.end_headers()

            def do_HEAD(self):
                if self.path == "/v1/tee/attestation":
                    self._send_json(200, server_ref.identity.attestation_document(), head_only=True)
                else:
                    self._send_json(404, {"error": "not found"}, head_only=True)

            def do_GET(self):
                if self.path == "/v1/tee/attestation":
                    self._send_json(200, server_ref.identity.attestation_document())
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self):
                if self.path != "/v1/tee/chat/completions":
                    self._safe_send_json(404, {"error": "not found"})
                    return
                if not server_ref._conn_sem.acquire(blocking=False):
                    self._safe_send_json(503, {"error": "busy"})
                    return
                try:
                    # Fix H5: reject Transfer-Encoding or duplicate/malformed Content-Length (smuggling defense)
                    if self.headers.get("Transfer-Encoding") is not None:
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    cl_vals = self.headers.get_all("Content-Length") or []
                    if len(cl_vals) != 1 or not re.fullmatch(r"[0-9]+", cl_vals[0].strip()):
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    length = int(cl_vals[0].strip())
                    if length <= 0 or length > MAX_REQUEST_BYTES:
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    raw_body = self._read_exact_with_deadline(length)
                    if raw_body.count(b"{") > 2 or raw_body.count(b"[") > 0:
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    envelope = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_json_constant)
                    req, resp_key, resp_aad, replay_tok = open_request(
                        envelope,
                        server_ref.identity.hpke_priv,
                        server_ref.identity.report_data,
                    )
                    # Validate ALL cheap scalar/schema fields BEFORE acquiring _lock, tokenizing, or recording replay (R6 H6 / R7 H5, M3)
                    req_ts = req.get("ts")
                    now_s = int(time.time())
                    if type(req_ts) is not int or abs(now_s - req_ts) > REQUEST_REPLAY_WINDOW_S:
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    max_tokens = req.get("max_tokens", 64)
                    if type(max_tokens) is not int or not (1 <= max_tokens <= MAX_OUTPUT_TOKENS):
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    raw_nonce = req.get("client_nonce")
                    if raw_nonce is None:
                        nonce = new_nonce()
                    else:
                        if not isinstance(raw_nonce, str):
                            self._safe_send_json(400, {"error": "bad request"})
                            return
                        nonce = check_nonce(raw_nonce)
                    raw_sampling = req.get("sampling")
                    if raw_sampling is not None and not isinstance(raw_sampling, dict):
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    spec = SamplingSpec.from_request(raw_sampling or {})
                    want_stream = req.get("stream", False)
                    if type(want_stream) is not bool:
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    if server_ref._is_replay_seen(replay_tok):
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    max_tid = server_ref._n_vocab if isinstance(server_ref._n_vocab, int) else (1 << 31)
                    raw_prompt = req.get("prompt_ids")
                    raw_text = req.get("prompt_text")
                    if (raw_prompt is not None) == (raw_text is not None):
                        self._safe_send_json(400, {"error": "bad request"})
                        return
                    if raw_prompt is None:
                        if not isinstance(raw_text, str) or not (1 <= len(raw_text) <= 16_384):
                            self._safe_send_json(400, {"error": "bad request"})
                            return
                        if not hasattr(server_ref.provider.model, "tokenize"):
                            self._safe_send_json(400, {"error": "bad request"})
                            return
                    else:
                        if (
                            not isinstance(raw_prompt, list)
                            or not (1 <= len(raw_prompt) <= MAX_PROMPT_TOKENS)
                            or any(type(x) is not int or not (0 <= x < max_tid) for x in raw_prompt)
                        ):
                            self._safe_send_json(400, {"error": "bad request"})
                            return

                    def _prepare_prompt_and_record_replay() -> Optional[list[int]]:
                        """Run inside _lock: verify freshness/replay BEFORE tokenize, then record replay (R7 H5/M3 / R8 INFO)."""
                        nonlocal raw_prompt
                        now_locked = int(time.time())
                        if abs(now_locked - req_ts) > REQUEST_REPLAY_WINDOW_S or server_ref._is_replay_seen(replay_tok):
                            return None
                        if raw_prompt is None:
                            model_ref = server_ref.provider.model
                            try:
                                tok_ids = model_ref.tokenize(raw_text, special=True, timeout=5.0)
                            except TypeError:
                                tok_ids = model_ref.tokenize(raw_text)
                            if (
                                not isinstance(tok_ids, list)
                                or not (1 <= len(tok_ids) <= MAX_PROMPT_TOKENS)
                                or any(type(x) is not int or not (0 <= x < max_tid) for x in tok_ids)
                            ):
                                return None
                            raw_prompt = tok_ids
                        if not server_ref._record_replay_token(replay_tok, req_ts, now_locked):
                            return None
                        return raw_prompt

                    if want_stream:
                        write_stall_s = 0.0

                        def _begin_sse_headers() -> None:
                            nonlocal write_stall_s
                            self.connection.settimeout(STREAM_WRITE_TIMEOUT_S)
                            self._headers_sent = True
                            wt0 = time.monotonic()
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream")
                            self.send_header("Cache-Control", "no-store")
                            self.send_header("X-Content-Type-Options", "nosniff")
                            self.send_header("X-Accel-Buffering", "no")
                            self.send_header("Connection", "close")
                            self._send_cors()
                            self.end_headers()
                            write_stall_s += (time.monotonic() - wt0)

                        def _write_sse(chunk_obj: dict) -> None:
                            # R8 H1: enforce wall-clock deadline via _write_all_with_deadline (never blocking sendall!)
                            nonlocal write_stall_s
                            remaining = STREAM_MAX_WRITE_STALL_S - write_stall_s
                            if remaining <= 0:
                                raise TimeoutError("slow SSE reader exceeded cumulative write-stall budget (R8 H1)")
                            frame = b"data: " + canonical(chunk_obj) + b"\n\n"
                            wt0 = time.monotonic()
                            self._write_all_with_deadline(frame, deadline_s=min(STREAM_WRITE_TIMEOUT_S, remaining))
                            write_stall_s += (time.monotonic() - wt0)
                            if write_stall_s > STREAM_MAX_WRITE_STALL_S:
                                raise TimeoutError("slow SSE reader exceeded cumulative write-stall budget (R8 H1)")

                        seq = 0
                        if hasattr(server_ref.provider, "generate_stream"):
                            done_chunk: Optional[dict] = None
                            with server_ref._lock:
                                prompt_ids = _prepare_prompt_and_record_replay()
                                if prompt_ids is None:
                                    self._safe_send_json(400, {"error": "bad request"})
                                    return
                                _begin_sse_headers()
                                with contextlib.closing(
                                    server_ref.provider.generate_stream(prompt_ids, spec, max_tokens, nonce)
                                ) as gen_stream:
                                    for ev in gen_stream:
                                        if ev[0] == "delta":
                                            _, step_i, tok_i, top_i, delta_txt = ev
                                            chunk = seal_stream_chunk(
                                                {"type": "delta", "step": step_i, "token_id": tok_i, "top": top_i, "text": delta_txt},
                                                resp_key, resp_aad, seq, min_bytes=STREAM_DELTA_PAD_BYTES,
                                            )
                                            _write_sse(chunk)
                                            seq += 1
                                        else:
                                            gen = ev[1]
                                            done_chunk = seal_stream_chunk(
                                                {"type": "done", "text": gen.text, "receipt": gen.receipt.to_dict(), "trace": gen.trace.to_dict()},
                                                resp_key, resp_aad, seq, min_bytes=MIN_POW2_PAD_BYTES,
                                            )
                                            seq += 1
                            # R8 H1: write the large final signed-trace done_chunk OUTSIDE global inference _lock!
                            if done_chunk is not None:
                                _write_sse(done_chunk)
                        else:
                            # R6 C2: release _lock immediately after generate() before writing to client socket!
                            with server_ref._lock:
                                prompt_ids = _prepare_prompt_and_record_replay()
                                if prompt_ids is None:
                                    self._safe_send_json(400, {"error": "bad request"})
                                    return
                                gen = server_ref.provider.generate(prompt_ids, spec, max_tokens, nonce)
                            _begin_sse_headers()
                            for step_i, (tok_i, top_i) in enumerate(zip(gen.trace.tokens, gen.trace.tops)):
                                d_txt = "" if tok_i in server_ref.provider.eos else server_ref.provider.model.detokenize([tok_i])
                                chunk = seal_stream_chunk(
                                    {"type": "delta", "step": step_i, "token_id": tok_i, "top": [[i, lp] for i, lp in top_i], "text": d_txt},
                                    resp_key, resp_aad, seq, min_bytes=STREAM_DELTA_PAD_BYTES,
                                )
                                _write_sse(chunk)
                                seq += 1
                            done_chunk = seal_stream_chunk(
                                {"type": "done", "text": gen.text, "receipt": gen.receipt.to_dict(), "trace": gen.trace.to_dict()},
                                resp_key, resp_aad, seq, min_bytes=MIN_POW2_PAD_BYTES,
                            )
                            _write_sse(done_chunk)
                        return

                    with server_ref._lock:
                        prompt_ids = _prepare_prompt_and_record_replay()
                        if prompt_ids is None:
                            self._safe_send_json(400, {"error": "bad request"})
                            return
                        gen = server_ref.provider.generate(prompt_ids, spec, max_tokens, nonce)
                    reply_plain = {
                        "text": gen.text,
                        "receipt": gen.receipt.to_dict(),
                        "trace": gen.trace.to_dict(),
                    }
                    sealed = seal_response(reply_plain, resp_key, resp_aad)
                    self._send_json(200, sealed)
                except Exception:  # noqa: BLE001
                    if not self._headers_sent:
                        self._safe_send_json(400, {"error": "bad request"})
                finally:
                    server_ref._conn_sem.release()

        return Handler

    def start_background(self) -> "TeeEnclaveServer":
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def close(self):
        if self._thread is not None:
            self.httpd.shutdown()
            self._thread = None
        self.httpd.server_close()


# ---------------------------------------------------------------------------
# Zero-Trust Client Verifier
# ---------------------------------------------------------------------------

@dataclass
class AttestationVerification:
    ok: bool
    tee_type: str
    hardware_attested: bool
    hpke_pub: bytes
    ed25519_pub_hex: str
    model_sha256: str
    report_data: bytes
    eos_ids: Optional[list[int]]
    n_vocab: Optional[int]
    verified_at: float
    problems: list[str]
    model_name: Optional[str] = None


def verify_attestation_document(
    doc: dict,
    *,
    expected_model_sha256: Optional[str] = None,
    expected_snp_measurement_hex: Optional[str] = None,
    expected_tdx_mrtd_hex: Optional[str] = None,
    expected_tdx_rtmr0_hex: Optional[str] = None,
    expected_tdx_rtmr1_hex: Optional[str] = None,
    expected_tdx_rtmr2_hex: Optional[str] = None,
    expected_tdx_rtmr3_hex: Optional[str] = None,
    expected_tdx_mrconfigid_hex: Optional[str] = None,
    expected_tdx_mrservicetd_hex: Optional[str] = None,
    expected_tdx_mrsignerseam_hex: Optional[str] = None,
    expected_tdx_mrseam_hex: Optional[str] = None,
    expected_eos_ids: Optional[Sequence[int]] = None,
    expected_vocab: Optional[int] = None,
    allow_smt: bool = False,
    allow_sept_ve: bool = False,
    allow_direct_mrtd_only: bool = False,
    allow_unattested_dev: bool = False,
    allow_unverified_quote_signature: bool = False,
    signature_verifier: Optional[Callable[[str, bytes, bytes], Optional[str]]] = None,
) -> AttestationVerification:
    """Fail-closed client-side verification of an enclave's attestation document & hardware quote."""
    problems: list[str] = []
    now_mono = time.monotonic()

    def _fail(msg: str) -> AttestationVerification:
        return AttestationVerification(
            ok=False,
            tee_type=str(doc.get("tee_type", "")) if isinstance(doc, dict) else "",
            hardware_attested=False,
            hpke_pub=b"",
            ed25519_pub_hex="",
            model_sha256="",
            report_data=b"",
            eos_ids=None,
            n_vocab=None,
            verified_at=now_mono,
            problems=[msg],
        )

    if not isinstance(doc, dict):
        return _fail("attestation document is not a JSON object")

    tee_type = str(doc.get("tee_type", ""))
    raw_hw = doc.get("hardware_attested", False)
    if type(raw_hw) is not bool:
        return _fail("hardware_attested must be a boolean")
    hw = raw_hw

    if doc.get("v") != TEE_PROTOCOL_VERSION:
        problems.append(f"unexpected protocol version: {doc.get('v')!r}")

    try:
        hpke_pub = bytes.fromhex(doc["hpke_pub_hex"])
        ed25519_pub = bytes.fromhex(doc["ed25519_pub_hex"])
        model_sha = bytes.fromhex(doc["model_sha256"])
        policy = doc.get("policy")
        if not isinstance(policy, dict):
            return _fail("attestation policy must be a JSON object")
        policy_sha = compute_policy_sha256(policy)
        recomputed_rd = compute_report_data(hpke_pub, ed25519_pub, model_sha, policy_sha)
        raw_quote = base64.b64decode(doc.get("quote_b64") or "", validate=True)
        aux_certs = base64.b64decode(doc.get("aux_certs_b64") or "", validate=True)
    except Exception as exc:  # noqa: BLE001
        return _fail(f"malformed attestation document: {exc}")

    # Verify ALL policy commitments & strict types (Fixes M1, M2)
    if policy_sha.hex() != doc.get("policy_sha256"):
        problems.append("policy_sha256 mismatch")
    if policy.get("prefix_caching") is not False:
        problems.append("enclave policy does not disable prefix_caching (KV-bleed risk)")
    if policy.get("kv_isolation") != "per-request-ephemeral":
        problems.append(f"enclave policy kv_isolation={policy.get('kv_isolation')!r} is not per-request-ephemeral")
    if policy.get("disk_persistence") is not False:
        problems.append("enclave policy permits disk_persistence")
    if policy.get("dynamic_signing_keys") is not False:
        problems.append("enclave policy permits dynamic runtime signing keys")
    if policy.get("receipt_version") != "llmverify-receipt-v2":
        problems.append(f"unexpected policy receipt_version={policy.get('receipt_version')!r}")
    bt_pol = policy.get("boot_time")
    if type(bt_pol) is not int or bt_pol != doc.get("boot_time"):
        problems.append("boot_time must be an integer matching policy.boot_time")

    # Strict validation of eos_ids & n_vocab inside try-free safe checks (Fix M2 & H4)
    eos_ids: Optional[list[int]] = None
    eos_raw = policy.get("eos_ids")
    if eos_raw is not None:
        if not isinstance(eos_raw, list) or not eos_raw or any(type(x) is not int or x < 0 for x in eos_raw):
            problems.append("policy.eos_ids must be a non-empty list of non-negative integers")
        else:
            eos_ids = sorted(eos_raw)
    if expected_eos_ids is not None:
        if eos_ids is None:
            problems.append("attestation policy missing required eos_ids")
        elif eos_ids != sorted(int(x) for x in expected_eos_ids):
            problems.append("policy.eos_ids does not match expected_eos_ids")

    n_vocab: Optional[int] = None
    nv_raw = policy.get("n_vocab")
    if nv_raw is not None:
        if type(nv_raw) is not int or nv_raw <= 0:
            problems.append("policy.n_vocab must be a positive integer")
        else:
            n_vocab = nv_raw
    if expected_vocab is not None:
        if n_vocab is None:
            problems.append("attestation policy missing required n_vocab")
        elif n_vocab != int(expected_vocab):
            problems.append("policy.n_vocab does not match expected_vocab")

    pol_model_name = policy.get("model_name")
    if pol_model_name is not None:
        doc_model = doc.get("model")
        if not isinstance(pol_model_name, str) or not isinstance(doc_model, dict) or doc_model.get("name") != pol_model_name:
            problems.append("doc.model.name does not match quote-committed policy.model_name")

    if expected_model_sha256 is None and not allow_unattested_dev:
        problems.append("expected_model_sha256 must be pinned in fail-closed mode")
    elif expected_model_sha256 is not None and model_sha.hex() != expected_model_sha256.lower():
        problems.append(f"model_sha256 mismatch: got {model_sha.hex()}, expected {expected_model_sha256.lower()}")

    if recomputed_rd.hex() != doc.get("report_data_hex"):
        problems.append("recomputed report_data does not match document report_data_hex")

    if not hw or tee_type == "unattested-dev":
        if not allow_unattested_dev:
            problems.append("enclave is NOT hardware attested (fail-closed; pass allow_unattested_dev=True only for local dev)")
    elif tee_type == "sev-snp":
        try:
            rep = parse_sev_snp_report(raw_quote)
            if rep.vmpl != 0:
                problems.append(f"SEV-SNP VMPL is {rep.vmpl}, expected 0")
            if not rep.reserved_must_be_1:
                problems.append("SEV-SNP policy reserved bit 17 is 0")
            if rep.migrate_ma_allowed:
                problems.append("SEV-SNP policy allows migration agent (MIGRATE_MA=1)")
            if rep.debug_allowed:
                problems.append("SEV-SNP policy has DEBUG bit enabled")
            if rep.cxl_allowed:
                problems.append("SEV-SNP policy allows CXL (CXL_ALLOW=1)")
            if (rep.smt_allowed or rep.platform_smt_en) and not allow_smt:
                problems.append("SEV-SNP SMT enabled in policy or platform_info (set allow_smt=True only if accepted)")
            if rep.mask_chip_key:
                problems.append("SEV-SNP KEY_INFO has MASK_CHIP_KEY=1")
            if rep.author_key_en:
                problems.append("SEV-SNP KEY_INFO has AUTHOR_KEY_EN=1")
            if rep.signing_key_type != 0:
                problems.append(f"SEV-SNP signing_key_type={rep.signing_key_type}, expected 0 (VCEK)")
            if rep.signature_algo != 1:
                problems.append(f"SEV-SNP signature_algo={rep.signature_algo}, expected 1 (ECDSA-P384-SHA384)")
            if rep.report_data != recomputed_rd:
                problems.append("SEV-SNP hardware quote report_data mismatch (possible MITM key swap)")
            if expected_snp_measurement_hex is None:
                problems.append("expected_snp_measurement_hex must be pinned for SEV-SNP verification")
            elif rep.measurement.hex() != expected_snp_measurement_hex.lower():
                problems.append(f"SEV-SNP measurement mismatch: got {rep.measurement.hex()}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"invalid SEV-SNP report: {exc}")
    elif tee_type == "intel-tdx":
        try:
            q = parse_tdx_quote(raw_quote)
            if q.seam_attributes != 0:
                problems.append(f"Intel TDX SEAMATTRIBUTES is non-zero (0x{q.seam_attributes:x})")
            exp_mrs = expected_tdx_mrsignerseam_hex.lower() if expected_tdx_mrsignerseam_hex else ("00" * 48)
            if q.mrsignerseam.hex() != exp_mrs:
                problems.append(f"Intel TDX MRSIGNERSEAM mismatch: got {q.mrsignerseam.hex()}")
            if expected_tdx_mrseam_hex is not None and q.mrseam.hex() != expected_tdx_mrseam_hex.lower():
                problems.append(f"Intel TDX MRSEAM mismatch: got {q.mrseam.hex()}")
            if q.debug_allowed:
                problems.append("Intel TDX TD_ATTRIBUTES has DEBUG bit enabled")
            if q.migratable:
                problems.append("Intel TDX TD_ATTRIBUTES has MIGRATABLE bit enabled")
            if q.perfmon_allowed:
                problems.append("Intel TDX TD_ATTRIBUTES has PERFMON bit enabled")
            if not q.sept_ve_disable and not allow_sept_ve:
                problems.append("Intel TDX TD_ATTRIBUTES SEPT_VE_DISABLE is 0 (vulnerable to VMM #VE injection)")
            if q.report_data != recomputed_rd:
                problems.append("Intel TDX quote report_data mismatch (possible MITM key swap)")
            if expected_tdx_mrtd_hex is None:
                problems.append("expected_tdx_mrtd_hex must be pinned for Intel TDX verification")
            elif q.mrtd.hex() != expected_tdx_mrtd_hex.lower():
                problems.append(f"Intel TDX MRTD mismatch: got {q.mrtd.hex()}")
            for name, got, exp in (
                ("RTMR0", q.rtmr0, expected_tdx_rtmr0_hex),
                ("RTMR1", q.rtmr1, expected_tdx_rtmr1_hex),
                ("RTMR2", q.rtmr2, expected_tdx_rtmr2_hex),
            ):
                if exp is None:
                    if not allow_direct_mrtd_only:
                        problems.append(f"Intel TDX {name} must be pinned (OVMF MRTD alone does not measure kernel/initrd)")
                elif got.hex() != exp.lower():
                    problems.append(f"Intel TDX {name} mismatch: got {got.hex()}")
            if expected_tdx_rtmr3_hex is not None and q.rtmr3.hex() != expected_tdx_rtmr3_hex.lower():
                problems.append(f"Intel TDX RTMR3 mismatch: got {q.rtmr3.hex()}")
            if expected_tdx_mrconfigid_hex is not None and q.mrconfigid.hex() != expected_tdx_mrconfigid_hex.lower():
                problems.append(f"Intel TDX MRCONFIGID mismatch: got {q.mrconfigid.hex()}")
            exp_svctd = expected_tdx_mrservicetd_hex.lower() if expected_tdx_mrservicetd_hex else ("00" * 48)
            if q.mrservicetd.hex() != exp_svctd:
                problems.append(f"Intel TDX MRSERVICETD mismatch: got {q.mrservicetd.hex()}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"invalid Intel TDX quote: {exc}")
    else:
        problems.append(f"unknown tee_type: {tee_type!r}")

    if hw and tee_type != "unattested-dev":
        if signature_verifier is None:
            if not allow_unverified_quote_signature:
                problems.append(
                    "missing hardware signature_verifier (fail-closed: quote bytes are NOT cryptographically "
                    "verified against AMD/Intel silicon root of trust)"
                )
        else:
            try:
                sig_err = signature_verifier(tee_type, raw_quote, aux_certs)
            except Exception as exc:  # noqa: BLE001
                sig_err = str(exc)
            if sig_err:
                problems.append(f"hardware quote signature verification failed: {sig_err}")

    return AttestationVerification(
        ok=len(problems) == 0,
        tee_type=tee_type,
        hardware_attested=hw,
        hpke_pub=hpke_pub,
        ed25519_pub_hex=ed25519_pub.hex(),
        model_sha256=model_sha.hex(),
        report_data=recomputed_rd,
        eos_ids=eos_ids,
        n_vocab=n_vocab,
        verified_at=now_mono,
        problems=problems,
        model_name=pol_model_name if isinstance(pol_model_name, str) and pol_model_name else None,
    )


class TeeVerifyingClient:
    """Client that verifies hardware attestation (with TTL & no redirects), encrypts E2EE, and verifies receipts."""

    def __init__(
        self,
        base_url: str,
        *,
        expected_model_sha256: Optional[str] = None,
        expected_snp_measurement_hex: Optional[str] = None,
        expected_tdx_mrtd_hex: Optional[str] = None,
        expected_tdx_rtmr0_hex: Optional[str] = None,
        expected_tdx_rtmr1_hex: Optional[str] = None,
        expected_tdx_rtmr2_hex: Optional[str] = None,
        expected_tdx_rtmr3_hex: Optional[str] = None,
        expected_tdx_mrconfigid_hex: Optional[str] = None,
        expected_tdx_mrservicetd_hex: Optional[str] = None,
        expected_tdx_mrsignerseam_hex: Optional[str] = None,
        expected_tdx_mrseam_hex: Optional[str] = None,
        expected_eos_ids: Optional[Sequence[int]] = None,
        expected_vocab: Optional[int] = None,
        attestation_ttl_seconds: float = 300.0,
        allow_smt: bool = False,
        allow_sept_ve: bool = False,
        allow_direct_mrtd_only: bool = False,
        allow_http_local: bool = False,
        allow_unattested_dev: bool = False,
        allow_unverified_quote_signature: bool = False,
        signature_verifier: Optional[Callable[[str, bytes, bytes], Optional[str]]] = None,
    ):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
        if parsed.username or parsed.password:
            raise ValueError("embedded URL credentials disallowed")
        if parsed.scheme == "http":
            is_loopback = parsed.hostname in ("127.0.0.1", "::1", "localhost")
            if not is_loopback or not (allow_unattested_dev or allow_http_local):
                raise ValueError(
                    "plaintext http:// rejected by default (and allow_http_local permits loopback only); use https://"
                )
        self.base_url = base_url.rstrip("/")
        self.expected_model_sha256 = expected_model_sha256
        self.expected_snp_measurement_hex = expected_snp_measurement_hex
        self.expected_tdx_mrtd_hex = expected_tdx_mrtd_hex
        self.expected_tdx_rtmr0_hex = expected_tdx_rtmr0_hex
        self.expected_tdx_rtmr1_hex = expected_tdx_rtmr1_hex
        self.expected_tdx_rtmr2_hex = expected_tdx_rtmr2_hex
        self.expected_tdx_rtmr3_hex = expected_tdx_rtmr3_hex
        self.expected_tdx_mrconfigid_hex = expected_tdx_mrconfigid_hex
        self.expected_tdx_mrservicetd_hex = expected_tdx_mrservicetd_hex
        self.expected_tdx_mrsignerseam_hex = expected_tdx_mrsignerseam_hex
        self.expected_tdx_mrseam_hex = expected_tdx_mrseam_hex
        self.expected_eos_ids = [int(x) for x in expected_eos_ids] if expected_eos_ids is not None else None
        self.expected_vocab = int(expected_vocab) if expected_vocab is not None else None
        self.attestation_ttl_seconds = float(attestation_ttl_seconds)
        self.allow_smt = allow_smt
        self.allow_sept_ve = allow_sept_ve
        self.allow_direct_mrtd_only = allow_direct_mrtd_only
        self.allow_unattested_dev = allow_unattested_dev
        self.allow_unverified_quote_signature = allow_unverified_quote_signature
        self.signature_verifier = signature_verifier
        self.attestation: Optional[AttestationVerification] = None

    def _read_bounded_json(self, req_or_url, timeout: int) -> dict:
        with _NO_REDIRECT_OPENER.open(req_or_url, timeout=timeout) as resp:
            raw = resp.read(MAX_CLIENT_RESPONSE_BYTES + 1)
        if len(raw) > MAX_CLIENT_RESPONSE_BYTES:
            raise ValueError("response exceeded maximum allowed size")
        try:
            obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except RecursionError as exc:
            raise ValueError("excessive JSON nesting in server response") from exc
        if not isinstance(obj, dict):
            raise ValueError("server response must be a JSON object")
        return obj

    def _get_fresh_attestation(self) -> AttestationVerification:
        if (
            self.attestation is not None
            and (time.monotonic() - self.attestation.verified_at) < self.attestation_ttl_seconds
        ):
            return self.attestation
        return self.fetch_and_verify_attestation()

    def fetch_and_verify_attestation(self) -> AttestationVerification:
        doc = self._read_bounded_json(f"{self.base_url}/v1/tee/attestation", timeout=15)
        att = verify_attestation_document(
            doc,
            expected_model_sha256=self.expected_model_sha256,
            expected_snp_measurement_hex=self.expected_snp_measurement_hex,
            expected_tdx_mrtd_hex=self.expected_tdx_mrtd_hex,
            expected_tdx_rtmr0_hex=self.expected_tdx_rtmr0_hex,
            expected_tdx_rtmr1_hex=self.expected_tdx_rtmr1_hex,
            expected_tdx_rtmr2_hex=self.expected_tdx_rtmr2_hex,
            expected_tdx_rtmr3_hex=self.expected_tdx_rtmr3_hex,
            expected_tdx_mrconfigid_hex=self.expected_tdx_mrconfigid_hex,
            expected_tdx_mrservicetd_hex=self.expected_tdx_mrservicetd_hex,
            expected_tdx_mrsignerseam_hex=self.expected_tdx_mrsignerseam_hex,
            expected_tdx_mrseam_hex=self.expected_tdx_mrseam_hex,
            expected_eos_ids=self.expected_eos_ids,
            expected_vocab=self.expected_vocab,
            allow_smt=self.allow_smt,
            allow_sept_ve=self.allow_sept_ve,
            allow_direct_mrtd_only=self.allow_direct_mrtd_only,
            allow_unattested_dev=self.allow_unattested_dev,
            allow_unverified_quote_signature=self.allow_unverified_quote_signature,
            signature_verifier=self.signature_verifier,
        )
        if not att.ok:
            raise ValueError("Attestation verification failed: " + "; ".join(att.problems))
        self.attestation = att
        return att

    def chat_completion(
        self,
        prompt_ids: Sequence[int],
        spec: Optional[SamplingSpec] = None,
        max_tokens: int = 32,
        client_nonce: Optional[str] = None,
    ) -> dict:
        att = self._get_fresh_attestation()
        spec = spec or SamplingSpec()
        nonce = check_nonce(client_nonce) if client_nonce is not None else new_nonce()
        eos_ids = self.expected_eos_ids if self.expected_eos_ids is not None else att.eos_ids
        if not eos_ids:
            raise ValueError("fail-closed: eos_ids must be specified in attested policy or expected_eos_ids (Fix H4)")
        vocab = self.expected_vocab if self.expected_vocab is not None else att.n_vocab
        req_plain = {
            "prompt_ids": [int(x) for x in prompt_ids],
            "sampling": spec.to_dict(),
            "max_tokens": int(max_tokens),
            "client_nonce": nonce,
            "ts": int(time.time()),
        }
        envelope, resp_key, resp_aad = seal_request(req_plain, att.hpke_pub, att.report_data)
        raw_req = urllib.request.Request(
            f"{self.base_url}/v1/tee/chat/completions",
            data=canonical(envelope),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sealed_resp = self._read_bounded_json(raw_req, timeout=60)
        plain = open_response(sealed_resp, resp_key, resp_aad)
        if not isinstance(plain.get("text"), str) or not isinstance(plain.get("receipt"), dict) or not isinstance(plain.get("trace"), dict):
            raise ValueError("decrypted response missing required string 'text' or object 'receipt'/'trace' (R4 M3)")

        receipt = Receipt.from_dict(plain["receipt"])
        trace = Trace.from_dict(plain["trace"])
        if type(receipt.created) is not int or abs(int(time.time()) - receipt.created) > MAX_RECEIPT_CLOCK_SKEW_S:
            raise ValueError(f"receipt.created={receipt.created!r} invalid or outside +/-{MAX_RECEIPT_CLOCK_SKEW_S}s skew")
        expected_model = {"sha256": att.model_sha256}
        if att.model_name:
            expected_model["name"] = att.model_name

        hdr = check_receipt_header(
            receipt,
            text=plain["text"],
            expected_prompt_ids=prompt_ids,
            expected_spec=spec,
            expected_nonce=nonce,
            expected_max_tokens=max_tokens,
            pinned_key=att.ed25519_pub_hex,
            expected_model=expected_model,
        )
        if not hdr.ok:
            raise ValueError("Quote-bound receipt header check failed: " + "; ".join(hdr.problems))
        full = check_receipt(
            receipt,
            trace,
            expected_prompt_ids=prompt_ids,
            expected_spec=spec,
            expected_nonce=nonce,
            expected_max_tokens=max_tokens,
            pinned_key=att.ed25519_pub_hex,
            expected_model=expected_model,
            eos_ids=eos_ids,
            vocab=vocab,
        )
        if not full.ok:
            raise ValueError("Quote-bound receipt/rule check failed: " + "; ".join(full.problems))
        return {
            "text": plain["text"],
            "receipt": receipt,
            "trace": trace,
            "attestation": att,
            "receipt_check": full,
        }
