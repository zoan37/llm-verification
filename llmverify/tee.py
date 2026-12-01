"""Zero-trust E2EE + Hardware TEE (AMD SEV-SNP / Intel TDX) + llmverify-receipt-v2 reference stack.

Addresses all five confidential-LLM failure modes documented in our live audits:
  1. Strict per-request KV-cache isolation (prefix_caching=False committed into report_data policy).
  2. Quote-bound runtime measurements (AMD SEV-SNP MEASUREMENT or Intel TDX MRTD + RTMR3 / MRCONFIGID)
     and pinned model weights SHA-256 bound directly into hardware 64-byte report_data.
  3. Client-side, zero-authority verification of the hardware quote AND ephemeral X25519 E2EE key
     + Ed25519 receipt signing key (both generated RAM-only inside the enclave at boot).
  4. Zero operator backdoors: no disk keys, no dynamic remote signing keys, no LUKS DB;
     ciphertexts bind AAD = report_data || client_ephemeral_pub to prevent proxy redirection.
  5. Fail-closed verification paired with llmverify-receipt-v2 cryptographic execution receipts.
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
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional, Sequence

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding as asym_padding, rsa, utils as asym_utils
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from .provider import VerifiableProvider
from .receipt import Receipt, Signer, Trace, canonical, check_receipt, check_receipt_header, new_nonce
from .sampling import SamplingSpec

TEE_PROTOCOL_VERSION = "llmverify-tee-v1"
E2EE_REQ_INFO = b"llmverify-e2ee-v1-req"
E2EE_RESP_INFO = b"llmverify-e2ee-v1-resp"
TSM_REPORT_ROOT = pathlib.Path("/sys/kernel/config/tsm/report")

SNP_REPORT_MIN_LEN = 1184
TDX_QUOTE_V4_MIN_LEN = 48 + 584  # 48B Quote Header + 584B TD10 Report Body

MAX_REQUEST_BYTES = 2_000_000
MAX_CLIENT_RESPONSE_BYTES = 8_000_000
MAX_PROMPT_TOKENS = 65_536
MAX_OUTPUT_TOKENS = 4_096

# AMD SEV-SNP VCEK X.509 extension OIDs (AMD VCEK Certificate and KDS Specification)
AMD_BL_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.1")
AMD_TEE_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.2")
AMD_SNP_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.3")
AMD_UCODE_SPL_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.3.8")
AMD_HWID_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.4")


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


def seal_request(
    plaintext_obj: dict,
    enclave_hpke_pub: bytes,
    report_data: bytes,
) -> tuple[dict, bytes, bytes]:
    """Client-side per-request forward-secret encryption bound to report_data via AEAD AAD."""
    eph_priv = X25519PrivateKey.generate()
    eph_pub = eph_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    shared = eph_priv.exchange(X25519PublicKey.from_public_bytes(enclave_hpke_pub))
    req_key, resp_key = _derive_session_keys(shared, enclave_hpke_pub, eph_pub)
    nonce = secrets.token_bytes(12)
    aad = report_data + eph_pub
    ct = ChaCha20Poly1305(req_key).encrypt(nonce, canonical(plaintext_obj), aad)
    envelope = {
        "v": TEE_PROTOCOL_VERSION,
        "client_pub": base64.b64encode(eph_pub).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }
    return envelope, resp_key, aad


def open_request(
    envelope: dict,
    enclave_hpke_priv: X25519PrivateKey,
    enclave_hpke_pub: bytes,
    report_data: bytes,
) -> tuple[dict, bytes, bytes]:
    """Enclave-side decryption of a sealed request; returns (payload_dict, resp_key, aad)."""
    if envelope.get("v") != TEE_PROTOCOL_VERSION:
        raise ValueError("unsupported envelope version")
    eph_pub = base64.b64decode(envelope["client_pub"], validate=True)
    nonce = base64.b64decode(envelope["nonce"], validate=True)
    ct = base64.b64decode(envelope["ciphertext"], validate=True)
    if len(eph_pub) != 32 or len(nonce) != 12:
        raise ValueError("invalid ephemeral key or nonce length")
    shared = enclave_hpke_priv.exchange(X25519PublicKey.from_public_bytes(eph_pub))
    req_key, resp_key = _derive_session_keys(shared, enclave_hpke_pub, eph_pub)
    aad = report_data + eph_pub
    pt = ChaCha20Poly1305(req_key).decrypt(nonce, ct, aad)
    return json.loads(pt.decode("utf-8")), resp_key, aad


def seal_response(plaintext_obj: dict, resp_key: bytes, aad: bytes) -> dict:
    nonce = secrets.token_bytes(12)
    ct = ChaCha20Poly1305(resp_key).encrypt(nonce, canonical(plaintext_obj), aad)
    return {
        "v": TEE_PROTOCOL_VERSION,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }


def open_response(envelope: dict, resp_key: bytes, aad: bytes) -> dict:
    if envelope.get("v") != TEE_PROTOCOL_VERSION:
        raise ValueError("unsupported response envelope version")
    nonce = base64.b64decode(envelope["nonce"], validate=True)
    ct = base64.b64decode(envelope["ciphertext"], validate=True)
    if len(nonce) != 12:
        raise ValueError("invalid response nonce length")
    pt = ChaCha20Poly1305(resp_key).decrypt(nonce, ct, aad)
    return json.loads(pt.decode("utf-8"))


# ---------------------------------------------------------------------------
# Hardware quote parsing (AMD SEV-SNP 1,184B report & Intel TDX DCAP Quote v4/v5)
# ---------------------------------------------------------------------------

@dataclass
class ParsedSnpReport:
    version: int
    guest_svn: int
    policy: int
    vmpl: int
    migrate_ma_allowed: bool
    debug_allowed: bool
    reported_tcb_bl: int
    reported_tcb_tee: int
    reported_tcb_snp: int
    reported_tcb_ucode: int
    report_data: bytes  # 64B
    measurement: bytes  # 48B
    host_data: bytes    # 32B
    chip_id: bytes      # 64B
    signature_algo: int


def parse_sev_snp_report(raw: bytes) -> ParsedSnpReport:
    """Parse AMD SEV-SNP ATTESTATION_REPORT (ABI Table 21, 1,184 bytes)."""
    if len(raw) < SNP_REPORT_MIN_LEN:
        raise ValueError(f"SEV-SNP report too short: {len(raw)} < {SNP_REPORT_MIN_LEN}")
    version, guest_svn = struct.unpack_from("<II", raw, 0x00)
    if version < 2:
        raise ValueError(f"unsupported SEV-SNP report version: {version}")
    policy = struct.unpack_from("<Q", raw, 0x08)[0]
    vmpl = struct.unpack_from("<I", raw, 0x30)[0]
    sig_algo = struct.unpack_from("<I", raw, 0x34)[0]
    # REPORTED_TCB at 0x38 (8 bytes): bl_spl(1), tee_spl(1), reserved(4), snp_spl(1), microcode_spl(1)
    tcb_bl = raw[0x38]
    tcb_tee = raw[0x39]
    tcb_snp = raw[0x3E]
    tcb_ucode = raw[0x3F]
    report_data = raw[0x50:0x90]
    measurement = raw[0x90:0xC0]
    host_data = raw[0xC0:0xE0]
    chip_id = raw[0x1A0:0x1E0]
    migrate_ma_allowed = bool((policy >> 18) & 1)
    debug_allowed = bool((policy >> 19) & 1)
    return ParsedSnpReport(
        version=version,
        guest_svn=guest_svn,
        policy=policy,
        vmpl=vmpl,
        migrate_ma_allowed=migrate_ma_allowed,
        debug_allowed=debug_allowed,
        reported_tcb_bl=tcb_bl,
        reported_tcb_tee=tcb_tee,
        reported_tcb_snp=tcb_snp,
        reported_tcb_ucode=tcb_ucode,
        report_data=report_data,
        measurement=measurement,
        host_data=host_data,
        chip_id=chip_id,
        signature_algo=sig_algo,
    )


def _decode_der_uint8_ext(cert: x509.Certificate, oid: x509.ObjectIdentifier) -> Optional[int]:
    try:
        raw = cert.extensions.get_extension_for_oid(oid).value.value
    except x509.ExtensionNotFound:
        return None
    # DER INTEGER: 0x02 <len> <bytes...> (AMD encodes SPL as 1- or 2-byte positive ASN.1 INTEGER)
    if len(raw) >= 3 and raw[0] == 0x02 and raw[1] == len(raw) - 2:
        return int.from_bytes(raw[2:], "big")
    if len(raw) == 1:
        return raw[0]
    raise ValueError(f"malformed DER integer extension for {oid.dotted_string}")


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


def _check_ca_constraints(cert: x509.Certificate, label: str) -> None:
    try:
        bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
    except x509.ExtensionNotFound as exc:
        raise ValueError(f"{label} missing BasicConstraints CA extension") from exc
    if not bc.ca:
        raise ValueError(f"{label} BasicConstraints.ca is False (not a CA)")


def _verify_x509_issued_by(child: x509.Certificate, issuer: x509.Certificate, label: str) -> None:
    if child.issuer != issuer.subject:
        raise ValueError(f"{label} issuer DN does not match parent subject DN")
    pub = issuer.public_key()
    algo = child.signature_hash_algorithm
    if algo is None:
        raise ValueError(f"{label} missing signature hash algorithm")
    if isinstance(pub, rsa.RSAPublicKey):
        try:
            pub.verify(
                child.signature,
                child.tbs_certificate_bytes,
                asym_padding.PSS(mgf=asym_padding.MGF1(algo), salt_length=algo.digest_size),
                algo,
            )
            return
        except InvalidSignature:
            pub.verify(child.signature, child.tbs_certificate_bytes, asym_padding.PKCS1v15(), algo)
    elif isinstance(pub, ec.EllipticCurvePublicKey):
        pub.verify(child.signature, child.tbs_certificate_bytes, ec.ECDSA(algo))
    else:
        raise ValueError(f"unsupported issuer key type: {type(pub).__name__}")


def verify_sev_snp_cert_chain_and_signature(
    raw_report: bytes,
    vcek_pem: bytes,
    ask_pem: bytes,
    ark_pem: bytes,
    *,
    expected_ark_sha256: str,
    check_hwid: bool = True,
    check_tcb: bool = True,
    now: Optional[datetime.datetime] = None,
) -> Optional[str]:
    """Verify AMD SEV-SNP ARK -> ASK -> VCEK X.509 chain, CA constraints, TCB, hwID, and ECDSA-P384 signature.

    Requires an explicit pinned `expected_ark_sha256` (fail-closed against self-signed fake chains).
    Returns None on success or an error string on failure.
    """
    try:
        if not expected_ark_sha256 or len(expected_ark_sha256) != 64:
            return "expected_ark_sha256 must be a pinned 64-char SHA-256 hex fingerprint"

        rep = parse_sev_snp_report(raw_report)
        if rep.signature_algo != 1:
            return f"unsupported SEV-SNP signature_algo={rep.signature_algo} (expected 1 = ECDSA-P384-SHA384)"

        ark = x509.load_pem_x509_certificate(ark_pem)
        ask = x509.load_pem_x509_certificate(ask_pem)
        vcek = x509.load_pem_x509_certificate(vcek_pem)
        check_now = now or datetime.datetime.now(datetime.timezone.utc)

        # 1. Pin root ARK fingerprint
        got_fp = ark.fingerprint(hashes.SHA256()).hex()
        if got_fp != expected_ark_sha256.lower():
            return f"untrusted ARK root fingerprint: got {got_fp}, expected {expected_ark_sha256.lower()}"

        # 2. Validate validity periods & CA BasicConstraints (ARK/ASK must be CAs; VCEK must be leaf)
        _check_cert_validity(ark, check_now, "ARK")
        _check_cert_validity(ask, check_now, "ASK")
        _check_cert_validity(vcek, check_now, "VCEK")
        _check_ca_constraints(ark, "ARK")
        _check_ca_constraints(ask, "ASK")
        try:
            vcek_bc = vcek.extensions.get_extension_for_class(x509.BasicConstraints).value
            if vcek_bc.ca:
                return "VCEK certificate unexpectedly has BasicConstraints.ca=True"
        except x509.ExtensionNotFound:
            pass

        # 3. Verify ARK self-signature, ARK -> ASK, and ASK -> VCEK (including issuer/subject DN match)
        _verify_x509_issued_by(ark, ark, "ARK")
        _verify_x509_issued_by(ask, ark, "ASK")
        _verify_x509_issued_by(vcek, ask, "VCEK")

        # 4. Verify AMD hwID extension strictly matches report.chip_id (64 bytes)
        if check_hwid:
            hwid_bytes = _decode_amd_hwid_ext(vcek)
            if hwid_bytes != rep.chip_id:
                return "VCEK hwID extension does not match SEV-SNP report chip_id"

        # 5. Verify VCEK TCB SPL extensions match report.reported_tcb (blocks TCB downgrade/mismatch)
        if check_tcb:
            tcb_checks = [
                ("blSPL", AMD_BL_SPL_OID, rep.reported_tcb_bl),
                ("teeSPL", AMD_TEE_SPL_OID, rep.reported_tcb_tee),
                ("snpSPL", AMD_SNP_SPL_OID, rep.reported_tcb_snp),
                ("ucodeSPL", AMD_UCODE_SPL_OID, rep.reported_tcb_ucode),
            ]
            for label, oid, rep_val in tcb_checks:
                cert_val = _decode_der_uint8_ext(vcek, oid)
                if cert_val is None:
                    return f"VCEK missing AMD TCB extension {label} ({oid.dotted_string})"
                if cert_val != rep_val:
                    return f"VCEK {label}={cert_val} does not match report reported_tcb={rep_val}"

        # 6. Verify VCEK ECDSA-P384-SHA384 signature over raw_report[0x000:0x2A0]
        r_int = int.from_bytes(raw_report[0x2A0:0x2E8], "little")
        s_int = int.from_bytes(raw_report[0x2E8:0x330], "little")
        if r_int <= 0 or s_int <= 0:
            return "invalid zero ECDSA signature component in SEV-SNP report"
        der_sig = asym_utils.encode_dss_signature(r_int, s_int)
        vcek_pub = vcek.public_key()
        if not isinstance(vcek_pub, ec.EllipticCurvePublicKey):
            return "VCEK public key is not ECDSA"
        vcek_pub.verify(der_sig, raw_report[0x000:0x2A0], ec.ECDSA(hashes.SHA384()))
        return None
    except Exception as exc:  # noqa: BLE001
        return str(exc)


@dataclass
class ParsedTdxQuote:
    version: int
    att_key_type: int
    tee_type: int
    td_attributes: bytes  # 8B
    debug_allowed: bool
    mrtd: bytes           # 48B
    mrconfigid: bytes     # 48B
    rtmr0: bytes          # 48B
    rtmr1: bytes          # 48B
    rtmr2: bytes          # 48B
    rtmr3: bytes          # 48B
    report_data: bytes    # 64B


def parse_tdx_quote(raw: bytes) -> ParsedTdxQuote:
    """Parse Intel TDX DCAP Quote v4/v5 header (48B) + TD10/TD15 Report Body (>=584B)."""
    if len(raw) < TDX_QUOTE_V4_MIN_LEN:
        raise ValueError(f"TDX quote too short: {len(raw)} < {TDX_QUOTE_V4_MIN_LEN}")
    version, att_key_type, tee_type = struct.unpack_from("<HHI", raw, 0)
    if version not in (4, 5):
        raise ValueError(f"unsupported TDX quote version: {version}")
    if tee_type != 0x00000081:
        raise ValueError(f"not a TDX quote (tee_type=0x{tee_type:08x}, expected 0x00000081)")
    if version == 4:
        body_off = 48
    else:
        body_type, body_size = struct.unpack_from("<HI", raw, 48)
        if body_type not in (2, 3) or body_size < 584:
            raise ValueError(f"unsupported TDX v5 body_type={body_type}, body_size={body_size}")
        body_off = 54
    if len(raw) < body_off + 584:
        raise ValueError("truncated TDX quote body")
    b = raw[body_off : body_off + 584]
    td_attributes = b[0x78:0x80]
    debug_allowed = bool(td_attributes[0] & 0x01)
    mrtd = b[0x88:0xB8]
    mrconfigid = b[0xB8:0xE8]
    rtmr0 = b[0x148:0x178]
    rtmr1 = b[0x178:0x1A8]
    rtmr2 = b[0x1A8:0x1D8]
    rtmr3 = b[0x1D8:0x208]
    report_data = b[0x208:0x248]
    return ParsedTdxQuote(
        version=version,
        att_key_type=att_key_type,
        tee_type=tee_type,
        td_attributes=td_attributes,
        debug_allowed=debug_allowed,
        mrtd=mrtd,
        mrconfigid=mrconfigid,
        rtmr0=rtmr0,
        rtmr1=rtmr1,
        rtmr2=rtmr2,
        rtmr3=rtmr3,
        report_data=report_data,
    )


# ---------------------------------------------------------------------------
# Hardware attestation providers (configfs-tsm on Linux 6.7+ for TDX & SEV-SNP)
# ---------------------------------------------------------------------------

def get_configfs_tsm_quote(report_data: bytes) -> tuple[str, bytes, bytes]:
    """Request a real hardware attestation quote via Linux 6.7+ configfs-tsm.

    Works uniformly on GCP/Azure/bare-metal Intel TDX and AMD SEV-SNP guests.
    Returns (tee_type, raw_quote_bytes, aux_certs_bytes).
    """
    if len(report_data) != 64:
        raise ValueError("report_data must be 64 bytes")
    if not TSM_REPORT_ROOT.exists():
        raise FileNotFoundError(f"{TSM_REPORT_ROOT} not available (not running inside a Linux TSM Confidential VM)")
    entry = TSM_REPORT_ROOT / f"llmverify-{os.getpid()}-{secrets.token_hex(6)}"
    entry.mkdir()
    try:
        (entry / "inblob").write_bytes(report_data)
        provider = (entry / "provider").read_text().strip()
        quote = (entry / "outblob").read_bytes()
        aux_path = entry / "auxblob"
        aux = aux_path.read_bytes() if aux_path.exists() else b""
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

class EnclaveIdentity:
    """RAM-only enclave identity binding X25519 E2EE key, Ed25519 receipt key, model hash, and KV policy."""

    def __init__(
        self,
        model_info: dict,
        model_sha256_hex: str,
        *,
        allow_unattested_dev: bool = False,
        quote_provider: Optional[Callable[[bytes], tuple[str, bytes, bytes]]] = None,
    ):
        self.hpke_priv = X25519PrivateKey.generate()
        self.hpke_pub = self.hpke_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.signer = Signer()  # fresh RAM-only Ed25519 key for llmverify-receipt-v2
        self.ed25519_pub = bytes.fromhex(self.signer.public_hex)
        self.model_sha256 = bytes.fromhex(model_sha256_hex)
        if len(self.model_sha256) != 32:
            raise ValueError("model_sha256_hex must be 64 hex chars (32 bytes)")
        self.model_info = dict(model_info)
        # Always pin sha256 into model_info so receipts cryptographically match the attested model hash
        if self.model_info.get("sha256") and self.model_info["sha256"].lower() != self.model_sha256.hex():
            raise ValueError("model_info['sha256'] conflicts with model_sha256_hex")
        self.model_info["sha256"] = self.model_sha256.hex()

        # Hard-coded strict confidentiality policy committed into hardware report_data
        self.policy = {
            "prefix_caching": False,
            "kv_isolation": "per-request-ephemeral",
            "disk_persistence": False,
            "dynamic_signing_keys": False,
            "receipt_version": "llmverify-receipt-v2",
        }
        self.policy_sha256 = compute_policy_sha256(self.policy)
        self.report_data = compute_report_data(self.hpke_pub, self.ed25519_pub, self.model_sha256, self.policy_sha256)
        self.boot_time = int(time.time())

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


class TeeEnclaveServer:
    """Minimal E2EE + hardware-attested HTTP front end wrapping VerifiableProvider."""

    def __init__(self, provider: VerifiableProvider, identity: EnclaveIdentity, host: str = "127.0.0.1", port: int = 0):
        if provider.signer.public_hex != identity.signer.public_hex:
            raise ValueError("VerifiableProvider must use the enclave's quote-bound Signer")
        if provider.model_info.get("sha256", "").lower() != identity.model_sha256.hex():
            raise ValueError("VerifiableProvider model_info['sha256'] must match enclave's attested model_sha256")
        self.provider = provider
        self.identity = identity
        self._lock = threading.Lock()
        self.httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self.host, self.port = self.httpd.server_address[:2]
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _make_handler(self):
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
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
                    envelope = json.loads(self.rfile.read(length).decode("utf-8"))
                    req, resp_key, aad = open_request(
                        envelope,
                        server_ref.identity.hpke_priv,
                        server_ref.identity.hpke_pub,
                        server_ref.identity.report_data,
                    )
                    raw_prompt = req.get("prompt_ids")
                    if not isinstance(raw_prompt, list) or not (1 <= len(raw_prompt) <= MAX_PROMPT_TOKENS):
                        self._send_json(400, {"error": "bad request"})
                        return
                    prompt_ids = [int(x) for x in raw_prompt]
                    max_tokens = int(req.get("max_tokens", 64))
                    if not (1 <= max_tokens <= MAX_OUTPUT_TOKENS):
                        self._send_json(400, {"error": "bad request"})
                        return
                    spec = SamplingSpec.from_request(req.get("sampling") or {})
                    nonce = str(req.get("client_nonce") or new_nonce())
                    # Strict per-request isolation: no cross-request KV cache state retained
                    with server_ref._lock:
                        gen = server_ref.provider.generate(prompt_ids, spec, max_tokens, nonce)
                    reply_plain = {
                        "text": gen.text,
                        "receipt": gen.receipt.to_dict(),
                        "trace": gen.trace.to_dict(),
                    }
                    sealed = seal_response(reply_plain, resp_key, aad)
                    self._send_json(200, sealed)
                except Exception:  # noqa: BLE001
                    # Uniform opaque error prevents decryption / parsing oracle leakage to untrusted proxies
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
    problems: list[str]


def verify_attestation_document(
    doc: dict,
    *,
    expected_model_sha256: Optional[str] = None,
    expected_snp_measurement_hex: Optional[str] = None,
    expected_tdx_mrtd_hex: Optional[str] = None,
    expected_tdx_rtmr3_hex: Optional[str] = None,
    expected_tdx_mrconfigid_hex: Optional[str] = None,
    allow_unattested_dev: bool = False,
    allow_unverified_quote_signature: bool = False,
    signature_verifier: Optional[Callable[[str, bytes, bytes], Optional[str]]] = None,
) -> AttestationVerification:
    """Fail-closed client-side verification of an enclave's attestation document & hardware quote."""
    problems: list[str] = []
    tee_type = str(doc.get("tee_type", ""))
    hw = bool(doc.get("hardware_attested", False))

    if doc.get("v") != TEE_PROTOCOL_VERSION:
        problems.append(f"unexpected protocol version: {doc.get('v')!r}")

    hpke_pub = bytes.fromhex(doc["hpke_pub_hex"])
    ed25519_pub = bytes.fromhex(doc["ed25519_pub_hex"])
    model_sha = bytes.fromhex(doc["model_sha256"])
    policy = doc.get("policy") or {}
    policy_sha = compute_policy_sha256(policy)

    if policy_sha.hex() != doc.get("policy_sha256"):
        problems.append("policy_sha256 mismatch")
    if policy.get("prefix_caching") is not False:
        problems.append("enclave policy does not disable prefix_caching (KV-bleed risk)")
    if policy.get("dynamic_signing_keys") is not False:
        problems.append("enclave policy permits dynamic runtime signing keys")

    if expected_model_sha256 is None and not allow_unattested_dev:
        problems.append("expected_model_sha256 must be pinned in fail-closed mode")
    elif expected_model_sha256 is not None and model_sha.hex() != expected_model_sha256.lower():
        problems.append(f"model_sha256 mismatch: got {model_sha.hex()}, expected {expected_model_sha256.lower()}")

    recomputed_rd = compute_report_data(hpke_pub, ed25519_pub, model_sha, policy_sha)
    if recomputed_rd.hex() != doc.get("report_data_hex"):
        problems.append("recomputed report_data does not match document report_data_hex")

    raw_quote = base64.b64decode(doc.get("quote_b64") or "")
    aux_certs = base64.b64decode(doc.get("aux_certs_b64") or "")

    if not hw or tee_type == "unattested-dev":
        if not allow_unattested_dev:
            problems.append("enclave is NOT hardware attested (fail-closed; pass allow_unattested_dev=True only for local dev)")
    elif tee_type == "sev-snp":
        try:
            rep = parse_sev_snp_report(raw_quote)
            if rep.vmpl != 0:
                problems.append(f"SEV-SNP VMPL is {rep.vmpl}, expected 0 (higher VMPL allows VMPL0 memory inspection)")
            if rep.migrate_ma_allowed:
                problems.append("SEV-SNP policy allows migration agent (MIGRATE_MA=1)")
            if rep.debug_allowed:
                problems.append("SEV-SNP policy has DEBUG bit enabled")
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
            if q.report_data != recomputed_rd:
                problems.append("Intel TDX quote report_data mismatch (possible MITM key swap)")
            if expected_tdx_mrtd_hex is None:
                problems.append("expected_tdx_mrtd_hex must be pinned for Intel TDX verification")
            elif q.mrtd.hex() != expected_tdx_mrtd_hex.lower():
                problems.append(f"Intel TDX MRTD mismatch: got {q.mrtd.hex()}")
            if expected_tdx_rtmr3_hex is None and expected_tdx_mrconfigid_hex is None:
                problems.append("at least one runtime measurement (expected_tdx_rtmr3_hex or expected_tdx_mrconfigid_hex) must be pinned")
            if expected_tdx_rtmr3_hex is not None and q.rtmr3.hex() != expected_tdx_rtmr3_hex.lower():
                problems.append(f"Intel TDX RTMR3 mismatch: got {q.rtmr3.hex()}")
            if expected_tdx_mrconfigid_hex is not None and q.mrconfigid.hex() != expected_tdx_mrconfigid_hex.lower():
                problems.append(f"Intel TDX MRCONFIGID mismatch: got {q.mrconfigid.hex()}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"invalid Intel TDX quote: {exc}")
    else:
        problems.append(f"unknown tee_type: {tee_type!r}")

    # Fail closed on missing hardware signature verification unless explicitly opted out for tests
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

    return AttestationVerification(
        ok=len(problems) == 0,
        tee_type=tee_type,
        hardware_attested=hw,
        hpke_pub=hpke_pub,
        ed25519_pub_hex=ed25519_pub.hex(),
        model_sha256=model_sha.hex(),
        report_data=recomputed_rd,
        problems=problems,
    )


class TeeVerifyingClient:
    """Client that verifies hardware attestation, encrypts prompts E2EE, and verifies llmverify-receipt-v2."""

    def __init__(
        self,
        base_url: str,
        *,
        expected_model_sha256: Optional[str] = None,
        expected_snp_measurement_hex: Optional[str] = None,
        expected_tdx_mrtd_hex: Optional[str] = None,
        expected_tdx_rtmr3_hex: Optional[str] = None,
        expected_tdx_mrconfigid_hex: Optional[str] = None,
        allow_unattested_dev: bool = False,
        allow_unverified_quote_signature: bool = False,
        signature_verifier: Optional[Callable[[str, bytes, bytes], Optional[str]]] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.expected_model_sha256 = expected_model_sha256
        self.expected_snp_measurement_hex = expected_snp_measurement_hex
        self.expected_tdx_mrtd_hex = expected_tdx_mrtd_hex
        self.expected_tdx_rtmr3_hex = expected_tdx_rtmr3_hex
        self.expected_tdx_mrconfigid_hex = expected_tdx_mrconfigid_hex
        self.allow_unattested_dev = allow_unattested_dev
        self.allow_unverified_quote_signature = allow_unverified_quote_signature
        self.signature_verifier = signature_verifier
        self.attestation: Optional[AttestationVerification] = None

    def _read_bounded_json(self, req_or_url, timeout: int) -> dict:
        with urllib.request.urlopen(req_or_url, timeout=timeout) as resp:
            raw = resp.read(MAX_CLIENT_RESPONSE_BYTES + 1)
        if len(raw) > MAX_CLIENT_RESPONSE_BYTES:
            raise ValueError("response exceeded maximum allowed size")
        return json.loads(raw.decode("utf-8"))

    def fetch_and_verify_attestation(self) -> AttestationVerification:
        doc = self._read_bounded_json(f"{self.base_url}/v1/tee/attestation", timeout=15)
        att = verify_attestation_document(
            doc,
            expected_model_sha256=self.expected_model_sha256,
            expected_snp_measurement_hex=self.expected_snp_measurement_hex,
            expected_tdx_mrtd_hex=self.expected_tdx_mrtd_hex,
            expected_tdx_rtmr3_hex=self.expected_tdx_rtmr3_hex,
            expected_tdx_mrconfigid_hex=self.expected_tdx_mrconfigid_hex,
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
        att = self.attestation or self.fetch_and_verify_attestation()
        spec = spec or SamplingSpec()
        nonce = client_nonce or new_nonce()
        req_plain = {
            "prompt_ids": [int(x) for x in prompt_ids],
            "sampling": spec.to_dict(),
            "max_tokens": int(max_tokens),
            "client_nonce": nonce,
        }
        envelope, resp_key, aad = seal_request(req_plain, att.hpke_pub, att.report_data)
        raw_req = urllib.request.Request(
            f"{self.base_url}/v1/tee/chat/completions",
            data=canonical(envelope),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sealed_resp = self._read_bounded_json(raw_req, timeout=60)
        plain = open_response(sealed_resp, resp_key, aad)

        receipt = Receipt.from_dict(plain["receipt"])
        trace = Trace.from_dict(plain["trace"])
        expected_model = {"sha256": att.model_sha256}
        # Verify BOTH receipt header AND sampling rule against quote-bound Ed25519 key AND attested model sha256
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
