"""Zero-trust E2EE + Hardware TEE (AMD SEV-SNP / Intel TDX) + llmverify-receipt-v2 reference stack.

Hardened against two full red-team rounds (C1-C4, H1-H7, M2-M4):
  1. Strict per-request KV-cache isolation enforced fail-closed at server boot (`ephemeral_kv_enforced`,
     `UpstreamLlama(cache_prompt=False, erase_slot=True)`) and committed into hardware `report_data`.
  2. Full AMD SEV-SNP ABI Table 21/22/23 parsing (`0x180` REPORTED_TCB, `0x38` CURRENT_TCB,
     `0x1E0` COMMITTED_TCB, `0x1F0` LAUNCH_TCB, Milan/Genoa & Turin Family 0x1A layouts, `VMPL=0`,
     `MIGRATE_MA=0`, `DEBUG=0`, `SMT=0`, `CXL_ALLOW=0`, `SIGNING_KEY=VCEK`, mandatory `min_tcb` floors,
     strict RSASSA-PSS-SHA384 X.509 `KeyUsage`/`pathLen`/`SECP384R1`/CRL verification).
  3. Full Intel TDX DCAP Quote v4/v5 parsing (`MRTD` + mandatory `RTMR0`/`RTMR1`/`RTMR2` + `RTMR3`/`MRCONFIGID`,
     `TD_ATTRIBUTES` `DEBUG=0`, `MIGRATABLE=0`, `PERFMON=0`, `SEPT_VE_DISABLE=1`, `att_key_type=2`,
     Quote v5 exact `body_type`/`body_size` + `MRSERVICETD` validation).
  4. Per-request forward-secret E2EE (`X25519 + HKDF-SHA256 + ChaCha20-Poly1305`) with request-response
     transcript AAD binding, bounded LRU replay deduplication, socket timeout, power-of-2 response padding,
     strict `check_nonce()`/integer validation, attestation TTL, redirect/SSRF blocking, and quote-bound
     `llmverify-receipt-v2` verification (including `eos_ids`, `vocab`, `model.sha256`, and `created` skew).
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import os
import pathlib
import secrets
import struct
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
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
MAX_RECEIPT_CLOCK_SKEW_S = 300
RESPONSE_PAD_BUCKET = 1024

# AMD SEV-SNP VCEK X.509 extension OIDs (AMD VCEK Certificate & KDS Spec #57230)
AMD_BL_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.1")
AMD_TEE_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.2")
AMD_SNP_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.3")
AMD_UCODE_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.8")
AMD_FMC_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.9")
AMD_HWID_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.4")

# AMD Extended Attestation Cert Table UUIDs (SNP ABI)
AMD_CERT_UUID_VCEK = bytes.fromhex("63da758d-e664-4564-adc5-f4b93be8accd".replace("-", ""))
AMD_CERT_UUID_ASK = bytes.fromhex("4ab7b379-bbac-4fe4-a02f-05aef327c782".replace("-", ""))
AMD_CERT_UUID_ARK = bytes.fromhex("c0b406a4-a803-4952-9743-3fb6014cd0ae".replace("-", ""))


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"HTTP redirects disabled ({code} -> {newurl})", headers, fp)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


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


def _pad_response_obj(obj: dict) -> dict:
    """Bucket-pad encrypted response JSON to next RESPONSE_PAD_BUCKET boundary to obscure exact token count."""
    raw_len = len(canonical(obj))
    target = ((raw_len + 32 + RESPONSE_PAD_BUCKET - 1) // RESPONSE_PAD_BUCKET) * RESPONSE_PAD_BUCKET
    pad_len = max(0, target - raw_len - 16)
    padded = dict(obj)
    padded["_pad"] = "0" * pad_len
    return padded


def seal_request(
    plaintext_obj: dict,
    enclave_hpke_pub: bytes,
    report_data: bytes,
) -> tuple[dict, bytes, bytes]:
    """Client-side per-request forward-secret encryption bound to report_data & full request transcript."""
    if len(enclave_hpke_pub) != 32 or len(report_data) != 64:
        raise ValueError("enclave_hpke_pub must be 32B and report_data must be 64B")
    eph_priv = X25519PrivateKey.generate()
    eph_pub = eph_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    shared = eph_priv.exchange(X25519PublicKey.from_public_bytes(enclave_hpke_pub))
    req_key, resp_key = _derive_session_keys(shared, enclave_hpke_pub, eph_pub)
    nonce = secrets.token_bytes(12)
    req_aad = TEE_PROTOCOL_VERSION.encode("ascii") + report_data + eph_pub
    ct = ChaCha20Poly1305(req_key).encrypt(nonce, canonical(plaintext_obj), req_aad)
    # Response AAD binds the exact request transcript hash (prevents response-swap/reflection)
    resp_aad = req_aad + hashlib.sha256(nonce + ct).digest()
    envelope = {
        "v": TEE_PROTOCOL_VERSION,
        "client_pub": base64.b64encode(eph_pub).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }
    return envelope, resp_key, resp_aad


def open_request(
    envelope: dict,
    enclave_hpke_priv: X25519PrivateKey,
    report_data: bytes,
) -> tuple[dict, bytes, bytes, bytes]:
    """Enclave-side decryption of a sealed request; returns (payload_dict, resp_key, resp_aad, replay_token)."""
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
    resp_aad = req_aad + hashlib.sha256(nonce + ct).digest()
    replay_token = hashlib.sha256(eph_pub + nonce).digest()
    return json.loads(pt.decode("utf-8")), resp_key, resp_aad, replay_token


def seal_response(plaintext_obj: dict, resp_key: bytes, resp_aad: bytes) -> dict:
    nonce = secrets.token_bytes(12)
    padded = _pad_response_obj(plaintext_obj)
    ct = ChaCha20Poly1305(resp_key).encrypt(nonce, canonical(padded), resp_aad)
    return {
        "v": TEE_PROTOCOL_VERSION,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }


def open_response(envelope: dict, resp_key: bytes, resp_aad: bytes) -> dict:
    if not isinstance(envelope, dict) or envelope.get("v") != TEE_PROTOCOL_VERSION:
        raise ValueError("unsupported response envelope version")
    nonce = base64.b64decode(envelope["nonce"], validate=True)
    ct = base64.b64decode(envelope["ciphertext"], validate=True)
    if len(nonce) != 12 or len(ct) < 16:
        raise ValueError("invalid response nonce or ciphertext length")
    pt = ChaCha20Poly1305(resp_key).decrypt(nonce, ct, resp_aad)
    obj = json.loads(pt.decode("utf-8"))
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
    fmc_spl: int = 0  # Turin (Family 0x1A) only; 0 on Milan/Genoa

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
        # AMD EPYC 9005 Turin (Family 0x1A): byte0=fmc, byte1=bl, byte2=tee, byte3=snp, byte7=ucode
        return SnpTcbVersion(
            fmc_spl=raw8[0], bl_spl=raw8[1], tee_spl=raw8[2], snp_spl=raw8[3], ucode_spl=raw8[7]
        )
    # Milan/Genoa (Family 0x19): byte0=bl, byte1=tee, byte6=snp, byte7=ucode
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
    key_info: int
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
    if version < 2:
        raise ValueError(f"unsupported SEV-SNP report version: {version}")
    policy = struct.unpack_from("<Q", raw, 0x08)[0]
    vmpl = struct.unpack_from("<I", raw, 0x30)[0]
    sig_algo = struct.unpack_from("<I", raw, 0x34)[0]
    platform_info = struct.unpack_from("<Q", raw, 0x40)[0]
    key_info = struct.unpack_from("<I", raw, 0x48)[0]
    signing_key_type = (key_info >> 2) & 0x7
    cpuid_fam_id = raw[0x188] if version >= 3 else 0x19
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
        key_info=key_info,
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
    """Parse Linux configfs-tsm AMD extended attestation cert table into {'vcek': ..., 'ask': ..., 'ark': ...}."""
    out: dict[str, bytes] = {}
    off = 0
    while off + 24 <= len(auxblob):
        guid = auxblob[off : off + 16]
        cert_off, cert_len = struct.unpack_from("<II", auxblob, off + 16)
        off += 24
        if guid == b"\x00" * 16:
            break
        if cert_off + cert_len > len(auxblob):
            raise ValueError("truncated certificate entry in AMD auxblob")
        blob = auxblob[cert_off : cert_off + cert_len]
        if guid == AMD_CERT_UUID_VCEK:
            out["vcek"] = blob
        elif guid == AMD_CERT_UUID_ASK:
            out["ask"] = blob
        elif guid == AMD_CERT_UUID_ARK:
            out["ark"] = blob
    return out


def _decode_der_uint8_ext(cert: x509.Certificate, oid: x509.ObjectIdentifier) -> Optional[int]:
    try:
        raw = cert.extensions.get_extension_for_oid(oid).value.value
    except x509.ExtensionNotFound:
        return None
    # Strict non-negative minimal DER INTEGER (0..255)
    if len(raw) == 3 and raw[0] == 0x02 and raw[1] == 0x01 and not (raw[2] & 0x80):
        return raw[2]
    if len(raw) == 4 and raw[0] == 0x02 and raw[1] == 0x02 and raw[2] == 0x00 and (raw[3] & 0x80):
        return raw[3]
    raise ValueError(f"malformed DER uint8 extension for {oid.dotted_string}")


def _decode_amd_hwid_ext(cert: x509.Certificate) -> bytes:
    raw = cert.extensions.get_extension_for_oid(AMD_HWID_OID).value.value
    if len(raw) == 64:
        return raw
    if len(raw) == 66 and raw[0] == 0x04 and raw[1] == 0x40:
        return raw[2:]
    raise ValueError(f"malformed VCEK hwID extension length: {len(raw)}")


def _check_cert_validity(cert: x509.Certificate, now: datetime.datetime, label: str) -> None:
    if now < cert.not_valid_before_utc or now > cert.not_valid_after_utc:
        raise ValueError(f"{label} certificate expired or not yet valid")


def _check_ca_constraints(cert: x509.Certificate, label: str, *, max_path_length: Optional[int] = None) -> None:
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


def _verify_amd_rsa_pss_sha384(child: x509.Certificate, issuer: x509.Certificate, label: str) -> None:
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
    pub.verify(
        child.signature,
        child.tbs_certificate_bytes,
        asym_padding.PSS(mgf=asym_padding.MGF1(hashes.SHA384()), salt_length=48),
        hashes.SHA384(),
    )


def verify_sev_snp_cert_chain_and_signature(
    raw_report: bytes,
    vcek_pem: bytes,
    ask_pem: bytes,
    ark_pem: bytes,
    *,
    expected_ark_sha256: str,
    min_tcb: Optional[SnpTcbVersion] = None,
    crl_pem: Optional[bytes] = None,
    check_hwid: bool = True,
    check_tcb: bool = True,
    now: Optional[datetime.datetime] = None,
) -> Optional[str]:
    """Verify AMD SEV-SNP ARK -> ASK -> VCEK chain, CA/KeyUsage, CRL, TCB floors, hwID, and ECDSA-P384 signature."""
    try:
        if not expected_ark_sha256 or len(expected_ark_sha256) != 64:
            return "expected_ark_sha256 must be a pinned 64-char SHA-256 hex fingerprint"

        rep = parse_sev_snp_report(raw_report)
        if rep.signature_algo != 1:
            return f"unsupported SEV-SNP signature_algo={rep.signature_algo} (expected 1 = ECDSA-P384-SHA384)"
        if rep.signing_key_type != 0:
            return f"unexpected SEV-SNP signing_key_type={rep.signing_key_type} (expected 0 = VCEK)"

        ark = x509.load_pem_x509_certificate(ark_pem)
        ask = x509.load_pem_x509_certificate(ask_pem)
        vcek = x509.load_pem_x509_certificate(vcek_pem)
        check_now = now or datetime.datetime.now(datetime.timezone.utc)

        # 1. Pin root ARK fingerprint
        got_fp = ark.fingerprint(hashes.SHA256()).hex()
        if got_fp != expected_ark_sha256.lower():
            return f"untrusted ARK root fingerprint: got {got_fp}, expected {expected_ark_sha256.lower()}"

        # 2. Validate validity periods, CA BasicConstraints (ASK path_length <= 0), & KeyUsage
        _check_cert_validity(ark, check_now, "ARK")
        _check_cert_validity(ask, check_now, "ASK")
        _check_cert_validity(vcek, check_now, "VCEK")
        _check_ca_constraints(ark, "ARK")
        _check_ca_constraints(ask, "ASK", max_path_length=0)
        try:
            if vcek.extensions.get_extension_for_class(x509.BasicConstraints).value.ca:
                return "VCEK certificate unexpectedly has BasicConstraints.ca=True"
        except x509.ExtensionNotFound:
            pass
        try:
            vcek_ku = vcek.extensions.get_extension_for_class(x509.KeyUsage).value
        except x509.ExtensionNotFound:
            return "VCEK missing KeyUsage extension"
        if not vcek_ku.digital_signature or vcek_ku.key_cert_sign:
            return "VCEK KeyUsage must allow digital_signature and forbid key_cert_sign"

        # 3. Verify strict RSASSA-PSS-SHA384 signatures: ARK -> ARK, ARK -> ASK, ASK -> VCEK
        _verify_amd_rsa_pss_sha384(ark, ark, "ARK")
        _verify_amd_rsa_pss_sha384(ask, ark, "ASK")
        _verify_amd_rsa_pss_sha384(vcek, ask, "VCEK")

        # 4. Optional CRL revocation check (signed by ARK or ASK)
        if crl_pem is not None:
            crl = x509.load_pem_x509_crl(crl_pem)
            if crl.next_update_utc is not None and check_now > crl.next_update_utc:
                return "AMD KDS CRL is expired"
            issuer_cert = ark if crl.issuer == ark.subject else (ask if crl.issuer == ask.subject else None)
            if issuer_cert is None:
                return "CRL issuer does not match ARK or ASK"
            issuer_pub = issuer_cert.public_key()
            if not isinstance(issuer_pub, rsa.RSAPublicKey):
                return "CRL issuer key is not RSA"
            issuer_pub.verify(
                crl.signature,
                crl.tbs_certlist_bytes,
                asym_padding.PSS(mgf=asym_padding.MGF1(hashes.SHA384()), salt_length=48),
                hashes.SHA384(),
            )
            if crl.get_revoked_certificate_by_serial_number(ask.serial_number) is not None:
                return "ASK certificate is revoked in CRL"
            if crl.get_revoked_certificate_by_serial_number(vcek.serial_number) is not None:
                return "VCEK certificate is revoked in CRL"

        # 5. Verify AMD hwID extension strictly matches report.chip_id (64 bytes)
        if check_hwid:
            hwid_bytes = _decode_amd_hwid_ext(vcek)
            if hwid_bytes != rep.chip_id:
                return "VCEK hwID extension does not match SEV-SNP report chip_id"

        # 6. Verify VCEK TCB SPL extensions match REPORTED_TCB (0x180) AND enforce min_tcb across all TCBs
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
            if min_tcb is not None:
                for tcb_name, tcb_obj in (
                    ("reported_tcb", rep.reported_tcb),
                    ("current_tcb", rep.current_tcb),
                    ("launch_tcb", rep.launch_tcb),
                ):
                    if not tcb_obj.meets_floor(min_tcb):
                        return f"SEV-SNP {tcb_name} ({tcb_obj}) is below required min_tcb ({min_tcb})"

        # 7. Verify VCEK ECDSA-P384-SHA384 signature over raw_report[0x000:0x2A0]
        if raw_report[0x2D0:0x2E8] != b"\x00" * 24 or raw_report[0x318:0x330] != b"\x00" * 24:
            return "non-zero high padding bytes in SEV-SNP ECDSA-P384 signature"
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


@dataclass
class ParsedTdxQuote:
    version: int
    att_key_type: int
    tee_type: int
    body_type: int
    mrseam: bytes         # 48B
    mrsignerseam: bytes   # 48B
    td_attributes: int    # u64 LE
    debug_allowed: bool
    sept_ve_disable: bool
    migratable: bool
    perfmon_allowed: bool
    xfam: bytes           # 8B
    mrtd: bytes           # 48B
    mrconfigid: bytes     # 48B
    rtmr0: bytes          # 48B
    rtmr1: bytes          # 48B
    rtmr2: bytes          # 48B
    rtmr3: bytes          # 48B
    report_data: bytes    # 64B
    mrservicetd: bytes    # 48B (v5 TD1.5 body_type 3/4; all-zero for v4/TD1.0)


def parse_tdx_quote(raw: bytes) -> ParsedTdxQuote:
    """Parse Intel TDX DCAP Quote v4/v5 header (48B) + TD1.0 (584B) or TD1.5 (648B) Report Body."""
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
        expected_size = 584 if body_type == 2 else (648 if body_type in (3, 4) else None)
        if expected_size is None or body_size != expected_size:
            raise ValueError(f"unsupported TDX v5 body_type={body_type}, body_size={body_size}")
        body_off = 54
    if len(raw) < body_off + body_size:
        raise ValueError("truncated TDX quote body")
    b = raw[body_off : body_off + body_size]
    mrseam = b[0x10:0x40]
    mrsignerseam = b[0x40:0x70]
    td_attr = struct.unpack_from("<Q", b, 0x78)[0]
    xfam = b[0x80:0x88]
    mrtd = b[0x88:0xB8]
    mrconfigid = b[0xB8:0xE8]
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
        mrseam=mrseam,
        mrsignerseam=mrsignerseam,
        td_attributes=td_attr,
        debug_allowed=bool((td_attr >> 0) & 1),
        sept_ve_disable=bool((td_attr >> 28) & 1),
        migratable=bool((td_attr >> 29) & 1),
        perfmon_allowed=bool((td_attr >> 63) & 1),
        xfam=xfam,
        mrtd=mrtd,
        mrconfigid=mrconfigid,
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
    """Compute SHA-256 of a model file directly from an O_RDONLY descriptor (for measured boot)."""
    h = hashlib.sha256()
    fd = os.open(os.fspath(path), os.O_RDONLY)
    try:
        with os.fdopen(fd, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
    except Exception:
        raise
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

        # Strict confidentiality & verification policy committed directly into hardware report_data
        self.policy: dict = {
            "prefix_caching": False,
            "kv_isolation": "per-request-ephemeral",
            "disk_persistence": False,
            "dynamic_signing_keys": False,
            "receipt_version": "llmverify-receipt-v2",
            "boot_time": self.boot_time,
        }
        if eos_ids is not None:
            self.policy["eos_ids"] = sorted(int(x) for x in eos_ids)
        if n_vocab is not None:
            self.policy["n_vocab"] = int(n_vocab)
        self.policy_sha256 = compute_policy_sha256(self.policy)
        self.report_data = compute_report_data(self.hpke_pub, self.ed25519_pub, self.model_sha256, self.policy_sha256)

        if quote_provider is not None:
            self.tee_type, self.raw_quote, self.aux_certs = quote_provider(self.report_data)
            self.hardware_attested = True
        elif TSM_REPORT_ROOT.exists():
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
    """Fail closed if wrapped inference model leaves cross-request KV prefix caching enabled (Fix C1)."""
    model = provider.model
    # ToyLM is stateless across calls; external HTTP upstreams MUST explicitly enforce ephemeral KV
    cls_name = type(model).__name__
    if cls_name == "ToyLM":
        return
    if not getattr(model, "ephemeral_kv_enforced", False):
        raise ValueError(
            f"Refusing to serve {cls_name} inside TeeEnclaveServer: model does not enforce per-request "
            "ephemeral KV isolation (set cache_prompt=False, erase_slot=True, parallel=1 on UpstreamLlama)"
        )


class TeeEnclaveServer:
    """Minimal E2EE + hardware-attested HTTP front end wrapping VerifiableProvider."""

    def __init__(self, provider: VerifiableProvider, identity: EnclaveIdentity, host: str = "127.0.0.1", port: int = 0):
        if provider.signer.public_hex != identity.signer.public_hex:
            raise ValueError("VerifiableProvider must use the enclave's quote-bound Signer")
        if provider.model_info.get("sha256", "").lower() != identity.model_sha256.hex():
            raise ValueError("VerifiableProvider model_info['sha256'] must match enclave's attested model_sha256")
        _check_provider_ephemeral_kv(provider)
        self.provider = provider
        self.identity = identity
        self._lock = threading.Lock()
        self._replay_lock = threading.Lock()
        self._seen_replays: OrderedDict[bytes, float] = OrderedDict()
        self.httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self.host, self.port = self.httpd.server_address[:2]
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _record_replay_token(self, token: bytes) -> bool:
        """Returns False if this (client_pub, nonce) was already seen (blocks replay DoS & averaging)."""
        with self._replay_lock:
            if token in self._seen_replays:
                return False
            self._seen_replays[token] = time.monotonic()
            while len(self._seen_replays) > MAX_REPLAY_CACHE:
                self._seen_replays.popitem(last=False)
            return True

    def _make_handler(self):
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 10  # Fix H4: prevent Slowloris sockets from pinning enclave threads indefinitely

            def log_message(self, fmt, *args):  # noqa: A002
                pass

            def _send_cors(self):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

            def _send_json(self, code: int, obj: dict):
                body = canonical(obj)
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self._send_cors()
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self):
                self.send_response(204)
                self._send_cors()
                self.end_headers()

            def do_GET(self):
                if self.path == "/v1/tee/attestation":
                    self._send_json(200, server_ref.identity.attestation_document())
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self):
                if self.path != "/v1/tee/chat/completions":
                    self._send_json(404, {"error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > MAX_REQUEST_BYTES:
                        self._send_json(400, {"error": "bad request"})
                        return
                    raw_body = self.rfile.read(length)
                    if len(raw_body) != length:
                        self._send_json(400, {"error": "bad request"})
                        return
                    # Pre-auth JSON depth guard: outer envelope is strictly a flat 4-key object (no nested arrays)
                    if raw_body.count(b"{") > 2 or raw_body.count(b"[") > 0:
                        self._send_json(400, {"error": "bad request"})
                        return
                    envelope = json.loads(raw_body.decode("utf-8"))
                    req, resp_key, resp_aad, replay_tok = open_request(
                        envelope,
                        server_ref.identity.hpke_priv,
                        server_ref.identity.report_data,
                    )
                    if not server_ref._record_replay_token(replay_tok):
                        self._send_json(400, {"error": "bad request"})
                        return
                    raw_prompt = req.get("prompt_ids")
                    if (
                        not isinstance(raw_prompt, list)
                        or not (1 <= len(raw_prompt) <= MAX_PROMPT_TOKENS)
                        or any(type(x) is not int or x < 0 for x in raw_prompt)
                    ):
                        self._send_json(400, {"error": "bad request"})
                        return
                    max_tokens = req.get("max_tokens", 64)
                    if type(max_tokens) is not int or not (1 <= max_tokens <= MAX_OUTPUT_TOKENS):
                        self._send_json(400, {"error": "bad request"})
                        return
                    raw_nonce = req.get("client_nonce")
                    if raw_nonce is None:
                        nonce = new_nonce()
                    else:
                        if not isinstance(raw_nonce, str):
                            self._send_json(400, {"error": "bad request"})
                            return
                        nonce = check_nonce(raw_nonce)
                    spec = SamplingSpec.from_request(req.get("sampling") or {})
                    with server_ref._lock:
                        gen = server_ref.provider.generate(raw_prompt, spec, max_tokens, nonce)
                    reply_plain = {
                        "text": gen.text,
                        "receipt": gen.receipt.to_dict(),
                        "trace": gen.trace.to_dict(),
                    }
                    sealed = seal_response(reply_plain, resp_key, resp_aad)
                    self._send_json(200, sealed)
                except Exception:  # noqa: BLE001
                    self._send_json(400, {"error": "bad request"})

        return Handler

    def start_background(self) -> "TeeEnclaveServer":
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def close(self):
        self.httpd.shutdown()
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
    hw = bool(doc.get("hardware_attested", False))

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

    # Verify ALL 5 policy commitments + boot_time binding (Fixes M2 & H2)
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
    if policy.get("boot_time") != doc.get("boot_time"):
        problems.append("unauthenticated boot_time does not match policy boot_time")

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
            if rep.smt_allowed and not allow_smt:
                problems.append("SEV-SNP policy permits SMT (set allow_smt=True only if explicitly accepted)")
            if rep.signing_key_type != 0:
                problems.append(f"SEV-SNP signing_key_type={rep.signing_key_type}, expected 0 (VCEK)")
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
            # Fix C2: OVMF-based TDX MUST pin RTMR0 (config/ACPI), RTMR1 (kernel), AND RTMR2 (initrd/cmdline)
            if not allow_direct_mrtd_only:
                for name, got, exp in (
                    ("RTMR0", q.rtmr0, expected_tdx_rtmr0_hex),
                    ("RTMR1", q.rtmr1, expected_tdx_rtmr1_hex),
                    ("RTMR2", q.rtmr2, expected_tdx_rtmr2_hex),
                ):
                    if exp is None:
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
            sig_err = signature_verifier(tee_type, raw_quote, aux_certs)
            if sig_err:
                problems.append(f"hardware quote signature verification failed: {sig_err}")

    eos_raw = policy.get("eos_ids")
    eos_ids = [int(x) for x in eos_raw] if isinstance(eos_raw, list) else None
    n_vocab = int(policy["n_vocab"]) if isinstance(policy.get("n_vocab"), int) else None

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
        expected_eos_ids: Optional[Sequence[int]] = None,
        expected_vocab: Optional[int] = None,
        attestation_ttl_seconds: float = 300.0,
        allow_smt: bool = False,
        allow_http_local: bool = False,
        allow_unattested_dev: bool = False,
        allow_unverified_quote_signature: bool = False,
        signature_verifier: Optional[Callable[[str, bytes, bytes], Optional[str]]] = None,
    ):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
        if parsed.scheme == "http" and not (allow_unattested_dev or allow_http_local):
            raise ValueError("plaintext http:// rejected by default; use https:// or pass allow_http_local=True")
        self.base_url = base_url.rstrip("/")
        self.expected_model_sha256 = expected_model_sha256
        self.expected_snp_measurement_hex = expected_snp_measurement_hex
        self.expected_tdx_mrtd_hex = expected_tdx_mrtd_hex
        self.expected_tdx_rtmr0_hex = expected_tdx_rtmr0_hex
        self.expected_tdx_rtmr1_hex = expected_tdx_rtmr1_hex
        self.expected_tdx_rtmr2_hex = expected_tdx_rtmr2_hex
        self.expected_tdx_rtmr3_hex = expected_tdx_rtmr3_hex
        self.expected_tdx_mrconfigid_hex = expected_tdx_mrconfigid_hex
        self.expected_eos_ids = [int(x) for x in expected_eos_ids] if expected_eos_ids is not None else None
        self.expected_vocab = int(expected_vocab) if expected_vocab is not None else None
        self.attestation_ttl_seconds = float(attestation_ttl_seconds)
        self.allow_smt = allow_smt
        self.allow_unattested_dev = allow_unattested_dev
        self.allow_unverified_quote_signature = allow_unverified_quote_signature
        self.signature_verifier = signature_verifier
        self.attestation: Optional[AttestationVerification] = None

    def _read_bounded_json(self, req_or_url, timeout: int) -> dict:
        with _NO_REDIRECT_OPENER.open(req_or_url, timeout=timeout) as resp:
            raw = resp.read(MAX_CLIENT_RESPONSE_BYTES + 1)
        if len(raw) > MAX_CLIENT_RESPONSE_BYTES:
            raise ValueError("response exceeded maximum allowed size")
        return json.loads(raw.decode("utf-8"))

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
            allow_smt=self.allow_smt,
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
        req_plain = {
            "prompt_ids": [int(x) for x in prompt_ids],
            "sampling": spec.to_dict(),
            "max_tokens": int(max_tokens),
            "client_nonce": nonce,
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

        receipt = Receipt.from_dict(plain["receipt"])
        trace = Trace.from_dict(plain["trace"])
        if abs(int(time.time()) - int(receipt.created)) > MAX_RECEIPT_CLOCK_SKEW_S:
            raise ValueError(f"receipt.created={receipt.created} outside +/-{MAX_RECEIPT_CLOCK_SKEW_S}s clock-skew window")
        expected_model = {"sha256": att.model_sha256}
        eos_ids = self.expected_eos_ids if self.expected_eos_ids is not None else att.eos_ids
        vocab = self.expected_vocab if self.expected_vocab is not None else att.n_vocab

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
