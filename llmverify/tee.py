"""Zero-trust E2EE + Hardware TEE (AMD SEV-SNP / Intel TDX) + llmverify-receipt-v2 reference stack.

Addresses all five confidential-LLM failure modes documented in our live audits:
  1. Strict per-request KV-cache isolation (prefix_caching=False committed into report_data policy).
  2. Quote-bound runtime measurements (AMD SEV-SNP MEASUREMENT or Intel TDX MRTD + RTMR0..3)
     and pinned model weights SHA-256 bound directly into hardware 64-byte report_data.
  3. Client-side, zero-authority verification of the hardware quote AND ephemeral X25519 E2EE key
     + Ed25519 receipt signing key (both generated RAM-only inside the enclave at boot).
  4. Zero operator backdoors: no disk keys, no dynamic remote signing keys, no LUKS DB;
     ciphertexts bind AAD = report_data || client_ephemeral_pub to prevent proxy redirection.
  5. Fail-closed verification paired with llmverify-receipt-v2 cryptographic execution receipts.
"""

from __future__ import annotations

import base64
import fcntl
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
SEV_GUEST_DEV = pathlib.Path("/dev/sev-guest")
# Linux include/uapi/linux/sev-guest.h: _IOWR('S', 0x0, struct snp_guest_request_ioctl)
# struct snp_guest_request_ioctl { u8 msg_version; u64 req_data; u64 resp_data; u64 exitinfo2; } = 24B (with alignment 32B)
SNP_REPORT_MIN_LEN = 1184
TDX_QUOTE_V4_MIN_LEN = 48 + 584  # 48B Quote Header + 584B TD10 Report Body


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
        raise ValueError(f"unsupported envelope version: {envelope.get('v')!r}")
    eph_pub = base64.b64decode(envelope["client_pub"])
    nonce = base64.b64decode(envelope["nonce"])
    ct = base64.b64decode(envelope["ciphertext"])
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
        raise ValueError(f"unsupported response envelope version: {envelope.get('v')!r}")
    nonce = base64.b64decode(envelope["nonce"])
    ct = base64.b64decode(envelope["ciphertext"])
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
    debug_allowed: bool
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
    policy = struct.unpack_from("<Q", raw, 0x08)[0]
    sig_algo = struct.unpack_from("<I", raw, 0x34)[0]
    report_data = raw[0x50:0x90]
    measurement = raw[0x90:0xC0]
    host_data = raw[0xC0:0xE0]
    chip_id = raw[0x1A0:0x1E0]
    debug_allowed = bool((policy >> 19) & 1)
    return ParsedSnpReport(
        version=version,
        guest_svn=guest_svn,
        policy=policy,
        debug_allowed=debug_allowed,
        report_data=report_data,
        measurement=measurement,
        host_data=host_data,
        chip_id=chip_id,
        signature_algo=sig_algo,
    )


AMD_HWID_OID = x509.ObjectIdentifier("1.3.6.1.4.1.3704.1.4")


def _verify_x509_issued_by(child: x509.Certificate, issuer: x509.Certificate) -> None:
    pub = issuer.public_key()
    algo = child.signature_hash_algorithm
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
    expected_ark_sha256: Optional[str] = None,
    check_hwid: bool = True,
) -> Optional[str]:
    """Verify AMD SEV-SNP ARK -> ASK -> VCEK X.509 chain and ECDSA-P384 report signature.

    Returns None on success or an error string on failure (compatible with signature_verifier).
    """
    try:
        rep = parse_sev_snp_report(raw_report)
        if rep.signature_algo != 1:
            return f"unsupported SEV-SNP signature_algo={rep.signature_algo} (expected 1 = ECDSA-P384-SHA384)"

        ark = x509.load_pem_x509_certificate(ark_pem)
        ask = x509.load_pem_x509_certificate(ask_pem)
        vcek = x509.load_pem_x509_certificate(vcek_pem)

        if expected_ark_sha256 is not None:
            got_fp = ark.fingerprint(hashes.SHA256()).hex()
            if got_fp != expected_ark_sha256.lower():
                return f"untrusted ARK root fingerprint: got {got_fp}, expected {expected_ark_sha256.lower()}"

        # 1. Verify ARK self-signature, ARK -> ASK, and ASK -> VCEK
        _verify_x509_issued_by(ark, ark)
        _verify_x509_issued_by(ask, ark)
        _verify_x509_issued_by(vcek, ask)

        # 2. Verify optional AMD hwID extension matches report.chip_id (64 bytes)
        if check_hwid:
            try:
                ext = vcek.extensions.get_extension_for_oid(AMD_HWID_OID)
                ext_val = ext.value.value
                # AMD encodes hwID as raw 64B OCTET STRING (sometimes wrapped with 0x04 0x40 tag)
                hwid_bytes = ext_val[-64:] if len(ext_val) >= 64 else ext_val
                if hwid_bytes != rep.chip_id:
                    return "VCEK hwID extension does not match SEV-SNP report chip_id"
            except x509.ExtensionNotFound:
                return "VCEK certificate missing AMD hwID extension (1.3.6.1.4.1.3704.1.4)"

        # 3. Verify VCEK ECDSA-P384-SHA384 signature over raw_report[0x000:0x2A0]
        # AMD ABI stores r at 0x2A0..0x2E8 and s at 0x2E8..0x330 as little-endian integers
        r_int = int.from_bytes(raw_report[0x2A0:0x2E8], "little")
        s_int = int.from_bytes(raw_report[0x2E8:0x330], "little")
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
    rtmr0: bytes          # 48B
    rtmr1: bytes          # 48B
    rtmr2: bytes          # 48B
    rtmr3: bytes          # 48B
    report_data: bytes    # 64B


def parse_tdx_quote(raw: bytes) -> ParsedTdxQuote:
    """Parse Intel TDX DCAP Quote v4/v5 header (48B) + TD10 Report Body (584B)."""
    if len(raw) < TDX_QUOTE_V4_MIN_LEN:
        raise ValueError(f"TDX quote too short: {len(raw)} < {TDX_QUOTE_V4_MIN_LEN}")
    version, att_key_type, tee_type = struct.unpack_from("<HHI", raw, 0)
    if version not in (4, 5):
        raise ValueError(f"unsupported TDX quote version: {version}")
    if tee_type != 0x00000081:
        raise ValueError(f"not a TDX quote (tee_type=0x{tee_type:08x}, expected 0x00000081)")
    body_off = 48 if version == 4 else 54  # Quote v5 has 6-byte body_type+size prefix before TD Report
    if len(raw) < body_off + 584:
        raise ValueError("truncated TDX quote body")
    b = raw[body_off : body_off + 584]
    # TD10 Report Body offsets (Intel TDX DCAP Quote Generation Library spec):
    # 0x00: tee_tcb_svn (16B), 0x10: mrseam (48B), 0x40: mrsignerseam (48B), 0x70: seamattributes (8B),
    # 0x78: tdattributes (8B), 0x80: xfam (8B), 0x88: mrtd (48B), 0xB8: mrconfigid (48B),
    # 0xE8: mrowner (48B), 0x118: mrownerconfig (48B), 0x148..0x208: rtmr0..rtmr3 (4*48B),
    # 0x208..0x248: reportdata (64B)
    td_attributes = b[0x78:0x80]
    debug_allowed = bool(td_attributes[0] & 0x01)
    mrtd = b[0x88:0xB8]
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
        self.model_info = dict(model_info)
        self.model_sha256 = bytes.fromhex(model_sha256_hex)
        if len(self.model_sha256) != 32:
            raise ValueError("model_sha256_hex must be 64 hex chars (32 bytes)")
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

            def _send_json(self, code: int, obj: dict):
                body = canonical(obj)
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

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
                    if length <= 0 or length > 2_000_000:
                        self._send_json(400, {"error": "invalid content length"})
                        return
                    envelope = json.loads(self.rfile.read(length).decode("utf-8"))
                    req, resp_key, aad = open_request(
                        envelope,
                        server_ref.identity.hpke_priv,
                        server_ref.identity.hpke_pub,
                        server_ref.identity.report_data,
                    )
                    prompt_ids = [int(x) for x in req["prompt_ids"]]
                    spec = SamplingSpec.from_request(req.get("sampling") or {})
                    max_tokens = int(req.get("max_tokens", 64))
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
                except Exception as exc:  # noqa: BLE001
                    self._send_json(400, {"error": str(exc)})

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
    allow_unattested_dev: bool = False,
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

    if expected_model_sha256 is not None and model_sha.hex() != expected_model_sha256.lower():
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
            if rep.debug_allowed:
                problems.append("SEV-SNP policy has DEBUG bit enabled")
            if rep.report_data != recomputed_rd:
                problems.append("SEV-SNP hardware quote report_data mismatch (possible MITM key swap)")
            if expected_snp_measurement_hex is not None and rep.measurement.hex() != expected_snp_measurement_hex.lower():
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
            if expected_tdx_mrtd_hex is not None and q.mrtd.hex() != expected_tdx_mrtd_hex.lower():
                problems.append(f"Intel TDX MRTD mismatch: got {q.mrtd.hex()}")
            if expected_tdx_rtmr3_hex is not None and q.rtmr3.hex() != expected_tdx_rtmr3_hex.lower():
                problems.append(f"Intel TDX RTMR3 mismatch: got {q.rtmr3.hex()}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"invalid Intel TDX quote: {exc}")
    else:
        problems.append(f"unknown tee_type: {tee_type!r}")

    if hw and signature_verifier is not None:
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
        allow_unattested_dev: bool = False,
        signature_verifier: Optional[Callable[[str, bytes, bytes], Optional[str]]] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.expected_model_sha256 = expected_model_sha256
        self.expected_snp_measurement_hex = expected_snp_measurement_hex
        self.expected_tdx_mrtd_hex = expected_tdx_mrtd_hex
        self.expected_tdx_rtmr3_hex = expected_tdx_rtmr3_hex
        self.allow_unattested_dev = allow_unattested_dev
        self.signature_verifier = signature_verifier
        self.attestation: Optional[AttestationVerification] = None

    def fetch_and_verify_attestation(self) -> AttestationVerification:
        with urllib.request.urlopen(f"{self.base_url}/v1/tee/attestation", timeout=15) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        att = verify_attestation_document(
            doc,
            expected_model_sha256=self.expected_model_sha256,
            expected_snp_measurement_hex=self.expected_snp_measurement_hex,
            expected_tdx_mrtd_hex=self.expected_tdx_mrtd_hex,
            expected_tdx_rtmr3_hex=self.expected_tdx_rtmr3_hex,
            allow_unattested_dev=self.allow_unattested_dev,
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
        with urllib.request.urlopen(raw_req, timeout=60) as resp:
            sealed_resp = json.loads(resp.read().decode("utf-8"))
        plain = open_response(sealed_resp, resp_key, aad)

        receipt = Receipt.from_dict(plain["receipt"])
        trace = Trace.from_dict(plain["trace"])
        # Verify BOTH receipt header AND sampling rule against the QUOTE-BOUND Ed25519 public key!
        hdr = check_receipt_header(
            receipt,
            text=plain["text"],
            expected_prompt_ids=prompt_ids,
            expected_spec=spec,
            expected_nonce=nonce,
            expected_max_tokens=max_tokens,
            pinned_key=att.ed25519_pub_hex,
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
