"""Zero-dependency offline NVIDIA Hopper (GH100) & Blackwell (GB100/GB110/GB200) SPDM GPU attestation verifier.

Hardened through adversarial red-team review — verifies raw NVIDIA Confidential Computing GPU attestation
payloads (`nvidia_payload` / `evidence_list`) 100% locally against the pinned NVIDIA Device Identity Root CA
with NO NVIDIA NRAS online oracle and NO proprietary NVIDIA Python SDK required:

  1. Strict X.509 ECDSA-P384 chain verification (`GSP FMC LF -> GSP BROM -> Provisioner ICA -> Identity ICA
     -> NVIDIA Device Identity Root CA`): enforces exact issuer==subject, SECP384R1 keys, ECDSA-with-SHA384
     signature OID, validity windows, RFC 5280 BasicConstraints + pathLenConstraint, KeyUsage (digital_signature
     only on leaf, forbidding key_cert_sign/crl_sign; key_cert_sign on CAs), rejection of unrecognized critical
     extensions, rejection of duplicate/self-signed non-root certs, GPU GSP FMC leaf identity, and exact SHA-256
     root pin (`102bf659...167b48`).
  2. Strict SPDM 1.1 GET_MEASUREMENTS (`0x11 0xE0 0x01 0xFF ... slot=0x00`, 37B) + MEASUREMENTS
     (`0x11 0x60 0x00 0x00`) binary parsing: rejects empty quotes (`num_blocks == 0`), trailing bytes,
     invalid indices (`1 <= idx <= 0xFE`), non-DMTF spec, invalid DMTF value types, and zero-length digests.
  3. Exact 32-byte challenge nonce binding and hardware ECDSA-P384-SHA384 verification over `req || resp[:-96]`.
  4. Strict ASN.1 DER parsing of TCG DICE FWID extensions for BOTH Blackwell (`2.23.133.5.4.1.1`) and Hopper
     (`2.23.133.5.4.1`), mandatory opaque fields (`GPU_INFO`, `FWID`, `DRIVER_VERSION`, `VBIOS_VERSION`,
     `PROJECT`, `NVDEC0_STATUS`), tamper-flag rejection (incl. empty `TAMPER_DETECTION`), hardware-derived
     architecture cross-checking, and multi-GPU duplicate-quote rejection across `evidence_list`.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import re
import struct
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils as asym_utils
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from cryptography.x509.oid import ExtensionOID, SignatureAlgorithmOID

# Official NVIDIA Device Identity Root CA SHA-256 fingerprint (Hopper GH100 & Blackwell GB100/GB110/GB200)
NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256 = (
    "102bf659d5419614c9d8e6aecebc80454eb26b1df6a769ac720b9a690b167b48"
)
# Official NVIDIA CoRIM / SWID Reference Integrity Manifest (RIM) Signing Root CA SHA-256 fingerprint
NVIDIA_CORIM_ROOT_CA_SHA256 = (
    "12977b5115acb0381179279fffeb5a8c4d264971ebb32298023a465fa41df5d1"
)
_SWID_NS = "http://standards.iso.org/iso/19770/-2/2015/schema.xsd"
_DS_NS = "http://www.w3.org/2000/09/xmldsig#"
_XMLENC_SHA384_NS = "http://www.w3.org/2001/04/xmlenc#sha384"
_MAX_RIM_XML_BYTES = 2 * 1024 * 1024

P384_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
TCG_DICE_BLACKWELL_OID = x509.ObjectIdentifier("2.23.133.5.4.1.1")
TCG_DICE_HOPPER_OID = x509.ObjectIdentifier("2.23.133.5.4.1")
SHA384_OID_DER = bytes.fromhex("608648016503040202")
ALLOWED_CRITICAL_EXT_OIDS = frozenset({ExtensionOID.BASIC_CONSTRAINTS, ExtensionOID.KEY_USAGE})

SPDM_VERSION_1_1 = 0x11
SPDM_GET_MEASUREMENTS = 0xE0
SPDM_MEASUREMENTS = 0x60
SPDM_GET_MEASUREMENTS_LEN = 37
SPDM_DMTF_SPEC = 0x01
SPDM_P384_SIG_LEN = 96

# NVIDIA SPDM opaque data field IDs (NVIDIA nvtrust local_gpu_verifier)
OPAQUE_DRIVER_VERSION = 0x0003
OPAQUE_GPU_INFO = 0x0004
OPAQUE_VBIOS_VERSION = 0x0006
OPAQUE_TAMPER_DETECTION = 0x0008
OPAQUE_NVDEC0_STATUS = 0x000B
OPAQUE_MSRSCNT = 0x000C
OPAQUE_CPRINFO = 0x000D
OPAQUE_BOARD_ID = 0x000E
OPAQUE_CHIP_SKU = 0x000F
OPAQUE_CHIP_SKU_MOD = 0x0010
OPAQUE_PROJECT = 0x0011
OPAQUE_PROJECT_SKU = 0x0012
OPAQUE_PROJECT_SKU_MOD = 0x0013
OPAQUE_FWID = 0x0014
OPAQUE_PROTECTED_PCIE_STATUS = 0x0015
OPAQUE_SWITCH_PDI = 0x0016
OPAQUE_SYS_ENABLE_STATUS = 0x0021
OPAQUE_DATA_VERSION = 0x0022
OPAQUE_CHIP_INFO = 0x0023
OPAQUE_FEATURE_FLAG = 0x0024

_PEM_BLOCK_RE = re.compile(
    rb"-----BEGIN CERTIFICATE-----\r?\n([A-Za-z0-9+/=\r\n]+)-----END CERTIFICATE-----"
)
_GPU_LEAF_CN_RE = re.compile(r"^(GH1\d{2}|GB[12]\d{2})\b.*\bGSP\s+FMC\b")


@dataclass
class NvidiaGpuReport:
    spdm_version: int
    request_nonce: bytes
    response_nonce: bytes
    num_blocks: int
    measurements: dict[int, bytes]
    opaque_fields: dict[int, bytes]
    signature_raw: bytes
    signed_data: bytes
    driver_version: str
    vbios_version: str
    project: str
    project_sku: str
    chip_sku: str
    chip_info: str
    fwid_hex: str
    gpu_info_hex: str
    feature_flag_hex: Optional[str]
    tamper_detection: Optional[bytes]
    nvdec0_status: Optional[int]
    protected_pcie_status: Optional[int]
    sys_enable_status_hex: Optional[str]


@dataclass
class NvidiaGpuVerification:
    ok: bool
    arch: str
    leaf_cn: str
    leaf_fingerprint_sha256: str
    root_ca_sha256: str
    chain_len: int
    request_nonce_hex: str
    driver_version: str
    vbios_version: str
    chip_info: str
    project: str
    fwid_hex: str
    dice_fwid_verified: bool
    num_measurements: int
    nvdec0_status: Optional[int] = None
    protected_pcie_status: Optional[int] = None
    sys_enable_status_hex: Optional[str] = None
    feature_flag_hex: Optional[str] = None
    rim_registers_matched: int = 0
    rim_registers_checked: int = 0
    problems: list[str] = field(default_factory=list)


@dataclass
class NvidiaRimVerification:
    ok: bool
    product: str
    colloquial_version: str
    root_ca_sha256: str
    signer_cn: str
    chain_len: int
    active_measurements: dict[int, tuple[str, ...]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def _read_der_node(buf: bytes, pos: int, end: int) -> tuple[int, bytes, int]:
    """Minimal strict DER TLV reader returning `(tag, value_bytes, next_pos)`."""
    if pos >= end:
        raise ValueError("truncated DER node")
    tag = buf[pos]
    if (tag & 0x1F) == 0x1F:
        raise ValueError("unsupported high-tag-number DER tag")
    pos += 1
    if pos >= end:
        raise ValueError("truncated DER length")
    b0 = buf[pos]
    pos += 1
    if b0 == 0x80:
        raise ValueError("indefinite DER length forbidden")
    if b0 < 0x80:
        length = b0
    else:
        nbytes = b0 & 0x7F
        if nbytes == 0 or nbytes > 4 or pos + nbytes > end:
            raise ValueError("invalid DER long-form length")
        if buf[pos] == 0x00:
            raise ValueError("non-canonical DER length leading zero")
        length = int.from_bytes(buf[pos : pos + nbytes], "big")
        pos += nbytes
        if length < 0x80:
            raise ValueError("non-canonical DER long-form length < 128")
    if pos + length > end:
        raise ValueError("DER length exceeds bounds")
    return tag, buf[pos : pos + length], pos + length


def _der_children(val: bytes) -> list[tuple[int, bytes]]:
    out: list[tuple[int, bytes]] = []
    pos = 0
    end = len(val)
    while pos < end:
        tag, child, pos = _read_der_node(val, pos, end)
        out.append((tag, child))
    return out


def _opaque_ascii_no_embedded_nul(val: Optional[bytes], field_name: str) -> str:
    if val is None:
        return ""
    stripped = val.rstrip(b"\x00")
    if b"\x00" in stripped:
        raise ValueError(f"embedded NUL byte in NVIDIA opaque field {field_name}")
    try:
        s = stripped.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(f"non-ASCII bytes in NVIDIA opaque field {field_name}") from exc
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in s):
        raise ValueError(f"control character in NVIDIA opaque field {field_name}")
    return s.upper()


def _format_vbios_version(raw: Optional[bytes]) -> str:
    if raw is None:
        return ""
    if len(raw) != 8 or raw[5:] != b"\x00\x00\x00":
        raise ValueError(f"invalid NVIDIA VBIOS_VERSION encoding (len={len(raw)}, hex={raw.hex()})")
    return f"{raw[3]:02X}.{raw[2]:02X}.{raw[1]:02X}.{raw[0]:02X}.{raw[4]:02X}"


def parse_nvidia_spdm_evidence(evidence: bytes) -> NvidiaGpuReport:
    """Strictly parse NVIDIA SPDM 1.1 GET_MEASUREMENTS + MEASUREMENTS binary attestation evidence."""
    if not isinstance(evidence, (bytes, bytearray)):
        raise ValueError("evidence must be bytes")
    buf = bytes(evidence)
    if len(buf) < SPDM_GET_MEASUREMENTS_LEN + 8 + 32 + 2 + SPDM_P384_SIG_LEN:
        raise ValueError(f"NVIDIA SPDM evidence too short: {len(buf)} bytes")

    req = buf[:SPDM_GET_MEASUREMENTS_LEN]
    if req[0] != SPDM_VERSION_1_1 or req[1] != SPDM_GET_MEASUREMENTS:
        raise ValueError(f"unexpected SPDM request header: ver=0x{req[0]:02x} code=0x{req[1]:02x}")
    if req[2] != 0x01 or req[3] != 0xFF or req[36] != 0x00:
        raise ValueError(
            f"unexpected SPDM GET_MEASUREMENTS params: p1=0x{req[2]:02x} p2=0x{req[3]:02x} slot=0x{req[36]:02x}"
        )
    req_nonce = req[4:36]

    resp = buf[SPDM_GET_MEASUREMENTS_LEN:]
    if resp[0] != SPDM_VERSION_1_1 or resp[1] != SPDM_MEASUREMENTS:
        raise ValueError(f"unexpected SPDM response header: ver=0x{resp[0]:02x} code=0x{resp[1]:02x}")
    if resp[2] != 0x00 or resp[3] != 0x00:
        raise ValueError(f"unexpected SPDM MEASUREMENTS params: p1=0x{resp[2]:02x} p2=0x{resp[3]:02x}")
    num_blocks = resp[4]
    if num_blocks < 1:
        raise ValueError("SPDM MEASUREMENTS contains zero measurement blocks")
    meas_len = resp[5] | (resp[6] << 8) | (resp[7] << 16)
    pos = 8
    meas_end = pos + meas_len
    if meas_len == 0 or meas_end + 32 + 2 + SPDM_P384_SIG_LEN > len(resp):
        raise ValueError("SPDM measurement record length invalid or exceeds evidence bounds")

    measurements: dict[int, bytes] = {}
    while pos < meas_end:
        if pos + 4 > meas_end:
            raise ValueError("truncated SPDM measurement block header")
        raw_idx = resp[pos]
        if raw_idx == 0x00 or raw_idx == 0xFF:
            raise ValueError(f"invalid SPDM measurement index 0x{raw_idx:02x}")
        mr_spec = resp[pos + 1]
        mr_len = struct.unpack_from("<H", resp, pos + 2)[0]
        if mr_spec != SPDM_DMTF_SPEC:
            raise ValueError(f"unsupported SPDM measurement spec 0x{mr_spec:02x} (expected 0x01 DMTF)")
        if mr_len < 4 or pos + 4 + mr_len > meas_end:
            raise ValueError("SPDM measurement block exceeds record length")
        dmtf_type = resp[pos + 4]
        # Reject raw bitstreams (bit 7 set) and reserved DMTF value types (> 0x07)
        if (dmtf_type & 0x80) != 0 or dmtf_type > 0x07:
            raise ValueError(f"unsupported DMTF measurement value type 0x{dmtf_type:02x}")
        dmtf_len = struct.unpack_from("<H", resp, pos + 5)[0]
        if dmtf_len == 0 or 3 + dmtf_len != mr_len:
            raise ValueError("SPDM DMTF measurement length mismatch or empty")
        val = resp[pos + 7 : pos + 7 + dmtf_len]
        m_idx = raw_idx - 1
        if m_idx in measurements:
            raise ValueError(f"duplicate SPDM measurement index {m_idx}")
        measurements[m_idx] = val
        pos += 4 + mr_len
    if pos != meas_end:
        raise ValueError("SPDM measurement record parsing misaligned")
    if len(measurements) != num_blocks:
        raise ValueError(f"SPDM block count mismatch: header={num_blocks}, parsed={len(measurements)}")

    resp_nonce = resp[pos : pos + 32]
    pos += 32
    opaque_len = struct.unpack_from("<H", resp, pos)[0]
    pos += 2
    if opaque_len == 0 or pos + opaque_len + SPDM_P384_SIG_LEN != len(resp):
        raise ValueError(
            f"SPDM evidence empty opaque or trailing/truncated bytes: expected {pos + opaque_len + SPDM_P384_SIG_LEN}, got {len(resp)}"
        )
    opaque_raw = resp[pos : pos + opaque_len]
    pos += opaque_len
    sig_raw = resp[pos : pos + SPDM_P384_SIG_LEN]

    opaque_fields: dict[int, bytes] = {}
    op = 0
    while op < len(opaque_raw):
        if op + 4 > len(opaque_raw):
            raise ValueError("truncated NVIDIA SPDM opaque field header")
        ftype, flen = struct.unpack_from("<HH", opaque_raw, op)
        op += 4
        if op + flen > len(opaque_raw):
            raise ValueError(f"truncated NVIDIA SPDM opaque field 0x{ftype:04x}")
        if ftype in opaque_fields:
            raise ValueError(f"duplicate NVIDIA SPDM opaque field 0x{ftype:04x}")
        opaque_fields[ftype] = opaque_raw[op : op + flen]
        op += flen

    fwid = opaque_fields.get(OPAQUE_FWID, b"")
    nvdec0_raw = opaque_fields.get(OPAQUE_NVDEC0_STATUS)
    if nvdec0_raw is not None and len(nvdec0_raw) != 1:
        raise ValueError(f"invalid OPAQUE_NVDEC0_STATUS length: {len(nvdec0_raw)}")
    ppcie_raw = opaque_fields.get(OPAQUE_PROTECTED_PCIE_STATUS)
    if ppcie_raw is not None and len(ppcie_raw) != 1:
        raise ValueError(f"invalid OPAQUE_PROTECTED_PCIE_STATUS length: {len(ppcie_raw)}")
    sys_en_raw = opaque_fields.get(OPAQUE_SYS_ENABLE_STATUS)
    feat_raw = opaque_fields.get(OPAQUE_FEATURE_FLAG)

    return NvidiaGpuReport(
        spdm_version=req[0],
        request_nonce=req_nonce,
        response_nonce=resp_nonce,
        num_blocks=num_blocks,
        measurements=measurements,
        opaque_fields=opaque_fields,
        signature_raw=sig_raw,
        signed_data=buf[:-SPDM_P384_SIG_LEN],
        driver_version=_opaque_ascii_no_embedded_nul(opaque_fields.get(OPAQUE_DRIVER_VERSION), "DRIVER_VERSION"),
        vbios_version=_format_vbios_version(opaque_fields.get(OPAQUE_VBIOS_VERSION)),
        project=_opaque_ascii_no_embedded_nul(opaque_fields.get(OPAQUE_PROJECT), "PROJECT"),
        project_sku=_opaque_ascii_no_embedded_nul(opaque_fields.get(OPAQUE_PROJECT_SKU), "PROJECT_SKU"),
        chip_sku=_opaque_ascii_no_embedded_nul(opaque_fields.get(OPAQUE_CHIP_SKU), "CHIP_SKU"),
        chip_info=_opaque_ascii_no_embedded_nul(opaque_fields.get(OPAQUE_CHIP_INFO), "CHIP_INFO"),
        fwid_hex=fwid.hex(),
        gpu_info_hex=opaque_fields.get(OPAQUE_GPU_INFO, b"").hex(),
        feature_flag_hex=feat_raw.hex() if feat_raw is not None else None,
        tamper_detection=opaque_fields.get(OPAQUE_TAMPER_DETECTION),
        nvdec0_status=nvdec0_raw[0] if nvdec0_raw is not None else None,
        protected_pcie_status=ppcie_raw[0] if ppcie_raw is not None else None,
        sys_enable_status_hex=sys_en_raw.hex() if sys_en_raw is not None else None,
    )


def _parse_strict_pem_chain(cert_pem: bytes) -> list[x509.Certificate]:
    """Strictly parse PEM certificate bundle, rejecting non-whitespace garbage outside PEM blocks."""
    matches = list(_PEM_BLOCK_RE.finditer(cert_pem))
    if not (3 <= len(matches) <= 7):
        raise ValueError(f"unexpected NVIDIA GPU cert chain length: {len(matches)}")
    pos = 0
    certs: list[x509.Certificate] = []
    for m in matches:
        if cert_pem[pos : m.start()].strip():
            raise ValueError("unexpected trailing/interstitial data outside PEM certificate blocks")
        pos = m.end()
        der = base64.b64decode(re.sub(rb"\s+", b"", m.group(1)), validate=True)
        certs.append(x509.load_der_x509_certificate(der))
    if cert_pem[pos:].strip():
        raise ValueError("unexpected trailing data after final PEM certificate block")
    return certs


def _verify_nvidia_x509_certs(
    certs: list[x509.Certificate],
    *,
    expected_root_ca_sha256: str,
    now_utc: Optional[datetime.datetime] = None,
) -> tuple[list[x509.Certificate], str, str]:
    """Verify an NVIDIA ECDSA-P384 X.509 chain up to a pinned Root CA SHA-256."""
    if not (3 <= len(certs) <= 7):
        raise ValueError(f"unexpected NVIDIA cert chain length: {len(certs)}")
    if now_utc is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    else:
        now = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=datetime.timezone.utc)

    seen_ders: set[bytes] = set()
    seen_spkis: set[bytes] = set()
    for idx, cert in enumerate(certs):
        der = cert.public_bytes(Encoding.DER)
        spki = cert.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
        if der in seen_ders or spki in seen_spkis:
            raise ValueError(f"duplicate certificate or public key in NVIDIA cert chain at index {idx}")
        seen_ders.add(der)
        seen_spkis.add(spki)

        if cert.signature_algorithm_oid != SignatureAlgorithmOID.ECDSA_WITH_SHA384:
            raise ValueError(f"NVIDIA cert[{idx}] signature algorithm must be ecdsa-with-SHA384")
        pub = cert.public_key()
        if not isinstance(pub, ec.EllipticCurvePublicKey) or not isinstance(pub.curve, ec.SECP384R1):
            raise ValueError(f"NVIDIA cert[{idx}] must use ECDSA SECP384R1")
        if now < cert.not_valid_before_utc or now > cert.not_valid_after_utc:
            raise ValueError(f"NVIDIA cert[{idx}] outside validity window")

        # RFC 5280 §4.2: fail closed on unrecognized critical extensions
        for ext in cert.extensions:
            if ext.critical and ext.oid not in ALLOWED_CRITICAL_EXT_OIDS:
                raise ValueError(f"NVIDIA cert[{idx}] has unrecognized critical extension {ext.oid.dotted_string}")

        is_leaf = idx == 0
        is_root = idx == len(certs) - 1
        if not is_root and cert.subject == cert.issuer:
            raise ValueError(f"non-root NVIDIA cert[{idx}] must not be self-signed")

        try:
            bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
            if is_leaf and bc.ca:
                raise ValueError("NVIDIA leaf cert must not have BasicConstraints cA=True")
            if not is_leaf:
                if not bc.ca:
                    raise ValueError(f"NVIDIA CA cert[{idx}] must have BasicConstraints cA=True")
                # RFC 5280 §6.1.4(m): pathLenConstraint counts intermediate CAs below this CA (idx - 1)
                if bc.path_length is not None and (idx - 1) > bc.path_length:
                    raise ValueError(
                        f"NVIDIA CA cert[{idx}] pathLenConstraint={bc.path_length} violated (depth={idx - 1})"
                    )
        except x509.ExtensionNotFound:
            if not is_leaf:
                raise ValueError(f"NVIDIA CA cert[{idx}] missing BasicConstraints extension")
        try:
            ku = cert.extensions.get_extension_for_class(x509.KeyUsage).value
            if is_leaf:
                if not ku.digital_signature or ku.key_cert_sign or ku.crl_sign:
                    raise ValueError("NVIDIA leaf cert must have digital_signature=True and key_cert_sign=crl_sign=False")
            else:
                if not ku.key_cert_sign:
                    raise ValueError(f"NVIDIA CA cert[{idx}] missing key_cert_sign KeyUsage")
        except x509.ExtensionNotFound:
            raise ValueError(f"NVIDIA cert[{idx}] missing KeyUsage extension")

    for idx in range(len(certs) - 1):
        child, parent = certs[idx], certs[idx + 1]
        if child.issuer != parent.subject:
            raise ValueError(f"NVIDIA cert chain issuer/subject mismatch at index {idx}")
        parent.public_key().verify(
            child.signature,
            child.tbs_certificate_bytes,
            ec.ECDSA(hashes.SHA384()),
        )

    root = certs[-1]
    if root.subject != root.issuer:
        raise ValueError("NVIDIA root certificate is not self-signed")
    root.public_key().verify(
        root.signature,
        root.tbs_certificate_bytes,
        ec.ECDSA(hashes.SHA384()),
    )
    root_sha = root.fingerprint(hashes.SHA256()).hex()
    if root_sha != expected_root_ca_sha256.lower():
        raise ValueError(f"NVIDIA root CA SHA-256 mismatch: got {root_sha}, expected {expected_root_ca_sha256.lower()}")
    leaf_sha = certs[0].fingerprint(hashes.SHA256()).hex()
    return certs, root_sha, leaf_sha


def _verify_nvidia_cert_chain(
    cert_pem: bytes,
    *,
    expected_root_ca_sha256: str = NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256,
    now_utc: Optional[datetime.datetime] = None,
) -> tuple[list[x509.Certificate], str, str]:
    """Verify NVIDIA GPU PEM X.509 ECDSA-P384 chain up to the pinned NVIDIA Device Identity Root CA."""
    certs = _parse_strict_pem_chain(cert_pem)
    return _verify_nvidia_x509_certs(
        certs,
        expected_root_ca_sha256=expected_root_ca_sha256,
        now_utc=now_utc,
    )


def _xml_c14n11(
    xml_bytes: bytes,
    *,
    skip_direct_child_of_root: Optional[tuple[str, str]] = None,
    extract_tag_ns: Optional[tuple[str, str]] = None,
) -> bytes:
    """Minimal W3C Canonical XML 1.1 (no comments, XXE-hardened) via stdlib xml.parsers.expat."""
    out: list[str] = []
    ns_stack: list[dict[str, str]] = [{}]
    rendered_ns_stack: list[dict[str, str]] = [{}]
    depth = 0
    skip_depth = 0
    extract_depth = 0
    capturing = extract_tag_ns is None

    def _esc_text(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\r", "&#xD;")

    def _esc_attr(s: str) -> str:
        return (
            s.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace('"', "&quot;")
            .replace("\t", "&#x9;")
            .replace("\n", "&#xA;")
            .replace("\r", "&#xD;")
        )

    def _resolve(name: str, cur_ns: dict[str, str]) -> tuple[str, str]:
        if ":" in name:
            p, local = name.split(":", 1)
            return cur_ns.get(p, ""), local
        return cur_ns.get("", ""), name

    def _forbid_dtd(*_args, **_kwargs) -> None:
        raise ValueError("XML DOCTYPE/ENTITY declarations are forbidden")

    def _start_el(name: str, attrs: dict[str, str]) -> None:
        nonlocal depth, skip_depth, extract_depth, capturing
        depth += 1
        cur_ns = dict(ns_stack[-1])
        cur_rendered = dict(rendered_ns_stack[-1])
        new_ns: dict[str, str] = {}
        reg_attrs: list[tuple[str, str]] = []
        for k, v in attrs.items():
            if k == "xmlns":
                cur_ns[""] = v
                new_ns[""] = v
            elif k.startswith("xmlns:"):
                p = k.split(":", 1)[1]
                cur_ns[p] = v
                new_ns[p] = v
            else:
                reg_attrs.append((k, v))
        ns_stack.append(cur_ns)
        qname = _resolve(name, cur_ns)

        if skip_depth > 0:
            skip_depth += 1
            rendered_ns_stack.append(cur_rendered)
            return
        if skip_direct_child_of_root and depth == 2 and qname == skip_direct_child_of_root:
            skip_depth = 1
            rendered_ns_stack.append(cur_rendered)
            return

        if extract_tag_ns:
            if not capturing:
                if qname == extract_tag_ns:
                    capturing = True
                    extract_depth = 1
                    cur_rendered = {}
                    new_ns = dict(cur_ns)
                else:
                    rendered_ns_stack.append(cur_rendered)
                    return
            else:
                extract_depth += 1

        emit_ns: list[tuple[str, str]] = []
        for p in sorted(new_ns.keys()):
            uri = new_ns[p]
            if uri != cur_rendered.get(p, ""):
                emit_ns.append(("xmlns" if p == "" else f"xmlns:{p}", uri))
                cur_rendered[p] = uri
        rendered_ns_stack.append(cur_rendered)

        def _attr_key(kv: tuple[str, str]) -> tuple[str, str]:
            k = kv[0]
            if ":" in k:
                p, local = k.split(":", 1)
                return (cur_ns.get(p, ""), local)
            return ("", k)

        reg_attrs.sort(key=_attr_key)
        parts = ["<" + name]
        for k, v in emit_ns:
            parts.append(f' {k}="{_esc_attr(v)}"')
        for k, v in reg_attrs:
            parts.append(f' {k}="{_esc_attr(v)}"')
        parts.append(">")
        out.append("".join(parts))

    def _end_el(name: str) -> None:
        nonlocal depth, skip_depth, extract_depth, capturing
        depth -= 1
        ns_stack.pop()
        rendered_ns_stack.pop()
        if skip_depth > 0:
            skip_depth -= 1
            return
        if extract_tag_ns:
            if not capturing:
                return
            out.append(f"</{name}>")
            extract_depth -= 1
            if extract_depth == 0:
                capturing = False
            return
        out.append(f"</{name}>")

    def _char_data(data: str) -> None:
        if skip_depth > 0 or not capturing:
            return
        out.append(_esc_text(data))

    parser = expat.ParserCreate()
    parser.buffer_text = True
    parser.StartDoctypeDeclHandler = _forbid_dtd
    parser.EntityDeclHandler = _forbid_dtd
    parser.UnparsedEntityDeclHandler = _forbid_dtd
    parser.NotationDeclHandler = _forbid_dtd
    parser.StartElementHandler = _start_el
    parser.EndElementHandler = _end_el
    parser.CharacterDataHandler = _char_data
    parser.Parse(xml_bytes, True)
    return "".join(out).encode("utf-8")


def verify_nvidia_rim_xml(
    rim_xml: Union[bytes, str],
    *,
    expected_root_ca_sha256: str = NVIDIA_CORIM_ROOT_CA_SHA256,
    now_utc: Optional[datetime.datetime] = None,
) -> NvidiaRimVerification:
    """Offline, zero-xmlsec verification of an NVIDIA signed CoRIM/SWID XML Reference Integrity Manifest.

    Defends against XXE and XML Signature Wrapping (XSW):
      - Rejects DOCTYPE/ENTITY declarations and oversized XML (> 2 MB).
      - Requires root `<SoftwareIdentity>` with EXACTLY ONE `<ds:Signature>` as a direct child.
      - Requires `<ds:Reference URI="">` (whole-document enveloped C14N 1.1 + SHA-384 + ECDSA-P384-SHA384).
      - Verifies embedded X.509 ECDSA-P384 cert chain up to pinned `NVIDIA CoRIM signing Root CA`.
      - Parses golden measurement registers STRICTLY from the verified `doc_c14n` byte stream.
    """
    raw = rim_xml.encode("utf-8") if isinstance(rim_xml, str) else bytes(rim_xml)
    if not raw or len(raw) > _MAX_RIM_XML_BYTES:
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=[f"RIM XML empty or exceeds {_MAX_RIM_XML_BYTES} bytes"],
        )
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=["RIM XML DOCTYPE/ENTITY declarations are forbidden"],
        )

    try:
        root = ET.fromstring(raw)
    except Exception as exc:  # noqa: BLE001
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=[f"RIM XML parse failed: {exc}"],
        )

    if root.tag != f"{{{_SWID_NS}}}SoftwareIdentity":
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=[f"unexpected RIM root element: {root.tag}"],
        )

    all_sigs = root.findall(f".//{{{_DS_NS}}}Signature")
    direct_sigs = [el for el in list(root) if el.tag == f"{{{_DS_NS}}}Signature"]
    if len(all_sigs) != 1 or len(direct_sigs) != 1:
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=["RIM XML must contain exactly one <ds:Signature> as a direct child of <SoftwareIdentity>"],
        )
    sig_el = direct_sigs[0]

    si_els = sig_el.findall(f"{{{_DS_NS}}}SignedInfo")
    sv_els = sig_el.findall(f"{{{_DS_NS}}}SignatureValue")
    ki_els = sig_el.findall(f"{{{_DS_NS}}}KeyInfo")
    if len(si_els) != 1 or len(sv_els) != 1 or len(ki_els) != 1:
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=["malformed <ds:Signature> children (need single SignedInfo, SignatureValue, KeyInfo)"],
        )
    si_el, sv_el, ki_el = si_els[0], sv_els[0], ki_els[0]

    c14n_el = si_el.find(f"{{{_DS_NS}}}CanonicalizationMethod")
    sm_el = si_el.find(f"{{{_DS_NS}}}SignatureMethod")
    refs = si_el.findall(f"{{{_DS_NS}}}Reference")
    c14n_alg = c14n_el.attrib.get("Algorithm", "") if c14n_el is not None else ""
    sm_alg = sm_el.attrib.get("Algorithm", "") if sm_el is not None else ""
    if c14n_alg not in ("http://www.w3.org/2006/12/xml-c14n11", "http://www.w3.org/TR/2001/REC-xml-c14n-20010315"):
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=[f"unsupported XML-DSig CanonicalizationMethod: {c14n_alg!r}"],
        )
    if sm_alg != "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha384":
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=[f"unsupported XML-DSig SignatureMethod: {sm_alg!r}"],
        )
    if len(refs) != 1 or refs[0].attrib.get("URI") != "":
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=["XML-DSig must contain exactly one whole-document Reference with URI=''"],
        )
    ref_el = refs[0]
    transforms = [t.attrib.get("Algorithm", "") for t in ref_el.findall(f"{{{_DS_NS}}}Transforms/{{{_DS_NS}}}Transform")]
    if transforms not in (
        ["http://www.w3.org/2000/09/xmldsig#enveloped-signature", "http://www.w3.org/2006/12/xml-c14n11"],
        ["http://www.w3.org/2000/09/xmldsig#enveloped-signature", "http://www.w3.org/TR/2001/REC-xml-c14n-20010315"],
        ["http://www.w3.org/2000/09/xmldsig#enveloped-signature"],
    ):
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=[f"unsupported XML-DSig Transforms: {transforms!r}"],
        )
    dm_el = ref_el.find(f"{{{_DS_NS}}}DigestMethod")
    dv_el = ref_el.find(f"{{{_DS_NS}}}DigestValue")
    if dm_el is None or dm_el.attrib.get("Algorithm") != "http://www.w3.org/2001/04/xmldsig-more#sha384" or dv_el is None or not dv_el.text:
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=["XML-DSig Reference must use SHA-384 DigestMethod with non-empty DigestValue"],
        )

    try:
        cert_els = ki_el.findall(f"{{{_DS_NS}}}X509Data/{{{_DS_NS}}}X509Certificate")
        certs = [
            x509.load_der_x509_certificate(base64.b64decode(re.sub(r"\s+", "", (el.text or "")), validate=True))
            for el in cert_els
        ]
        certs, root_sha, _leaf_sha = _verify_nvidia_x509_certs(
            certs,
            expected_root_ca_sha256=expected_root_ca_sha256,
            now_utc=now_utc,
        )
        cn_attrs = certs[0].subject.get_attributes_for_oid(x509.oid.NameOID.COMMON_NAME)
        signer_cn = str(cn_attrs[0].value) if cn_attrs else ""
    except Exception as exc:  # noqa: BLE001
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256="", signer_cn="", chain_len=0,
            problems=[f"RIM X.509 chain verification failed: {exc}"],
        )

    try:
        expected_digest = base64.b64decode(re.sub(r"\s+", "", dv_el.text), validate=True)
        if len(expected_digest) != 48:
            raise ValueError("DigestValue must be 48 bytes (SHA-384)")
        doc_c14n = _xml_c14n11(raw, skip_direct_child_of_root=(_DS_NS, "Signature"))
        if hashlib.sha384(doc_c14n).digest() != expected_digest:
            raise ValueError("XML-DSig enveloped document SHA-384 DigestValue mismatch")

        sig_raw = base64.b64decode(re.sub(r"\s+", "", (sv_el.text or "")), validate=True)
        if len(sig_raw) != SPDM_P384_SIG_LEN:
            raise ValueError(f"XML-DSig SignatureValue must be 96 bytes, got {len(sig_raw)}")
        r_int = int.from_bytes(sig_raw[:48], "big")
        s_int = int.from_bytes(sig_raw[48:], "big")
        if not (1 <= r_int < P384_ORDER and 1 <= s_int < P384_ORDER):
            raise ValueError("XML-DSig ECDSA-P384 scalar out of range")
        si_c14n = _xml_c14n11(raw, extract_tag_ns=(_DS_NS, "SignedInfo"))
        certs[0].public_key().verify(
            asym_utils.encode_dss_signature(r_int, s_int),
            si_c14n,
            ec.ECDSA(hashes.SHA384()),
        )
    except Exception as exc:  # noqa: BLE001
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256=root_sha, signer_cn=signer_cn, chain_len=len(certs),
            problems=[f"RIM XML-DSig verification failed: {exc}"],
        )

    # Parse metadata & active measurement registers strictly from the verified canonicalized bytes
    try:
        signed_root = ET.fromstring(doc_c14n)
        meta = signed_root.find(f"{{{_SWID_NS}}}Meta")
        product = (meta.attrib.get("product", "") if meta is not None else "").strip().upper()
        colloquial_version = (meta.attrib.get("colloquialVersion", "") if meta is not None else "").strip().upper()
        active_measurements: dict[int, tuple[str, ...]] = {}
        for res in signed_root.findall(f"{{{_SWID_NS}}}Payload/{{{_SWID_NS}}}Resource"):
            if res.attrib.get("type") != "Measurement":
                continue
            if res.attrib.get("active", "").lower() != "true":
                continue
            idx = int(res.attrib["index"])
            if idx in active_measurements:
                raise ValueError(f"duplicate active measurement index {idx} in RIM")
            alts = int(res.attrib.get("alternatives", "1"))
            if alts < 1 or alts > 32:
                raise ValueError(f"invalid alternatives count {alts} at RIM index {idx}")
            hashes_for_idx: list[str] = []
            for k in range(alts):
                h_hex = res.attrib.get(f"{{{_XMLENC_SHA384_NS}}}Hash{k}", "").strip().lower()
                if not re.fullmatch(r"[0-9a-f]{96}", h_hex):
                    raise ValueError(f"invalid SHA-384 Hash{k} at RIM index {idx}")
                hashes_for_idx.append(h_hex)
            active_measurements[idx] = tuple(hashes_for_idx)
        if not active_measurements:
            raise ValueError("RIM contains zero active measurement registers")
    except Exception as exc:  # noqa: BLE001
        return NvidiaRimVerification(
            ok=False, product="", colloquial_version="", root_ca_sha256=root_sha, signer_cn=signer_cn, chain_len=len(certs),
            problems=[f"RIM measurement extraction failed: {exc}"],
        )

    return NvidiaRimVerification(
        ok=True,
        product=product,
        colloquial_version=colloquial_version,
        root_ca_sha256=root_sha,
        signer_cn=signer_cn,
        chain_len=len(certs),
        active_measurements=active_measurements,
        problems=[],
    )


def _parse_fwid_seq(seq_val: bytes) -> bytes:
    """Strictly parse `FWID ::= SEQUENCE { hashAlg OID(SHA-384), digest OCTET STRING(48B) }`."""
    items = _der_children(seq_val)
    if len(items) != 2 or items[0][0] != 0x06 or items[1][0] != 0x04:
        raise ValueError("malformed TCG DICE FWID SEQUENCE")
    if items[0][1] != SHA384_OID_DER or len(items[1][1]) != 48:
        raise ValueError("TCG DICE FWID must use SHA-384 with 48-byte digest")
    return items[1][1]


def _extract_dice_fwid_sha384(leaf: x509.Certificate) -> tuple[bool, Optional[bytes]]:
    """Strictly DER-parse TCG DICE FWID from Blackwell (2.23.133.5.4.1.1) or Hopper (2.23.133.5.4.1).

    Returns `(extension_present, fwid_48b)`. Raises ValueError if a DICE extension is present but malformed.
    """
    ext_blk = None
    ext_hop = None
    try:
        ext_blk = leaf.extensions.get_extension_for_oid(TCG_DICE_BLACKWELL_OID)
    except x509.ExtensionNotFound:
        pass
    try:
        ext_hop = leaf.extensions.get_extension_for_oid(TCG_DICE_HOPPER_OID)
    except x509.ExtensionNotFound:
        pass

    if ext_blk is not None:
        raw = getattr(ext_blk.value, "value", None)
        if not isinstance(raw, (bytes, bytearray)):
            raise ValueError("malformed Blackwell TCG DICE extension value")
        tag, seq_val, end_pos = _read_der_node(bytes(raw), 0, len(raw))
        if tag != 0x30 or end_pos != len(raw):
            raise ValueError("Blackwell DiceTcbInfo must be a single DER SEQUENCE")
        fwids_val = None
        for c_tag, c_val in _der_children(seq_val):
            if c_tag == 0xA6:  # [6] IMPLICIT fwids SEQUENCE OF FWID
                if fwids_val is not None:
                    raise ValueError("duplicate [6] fwids field in Blackwell DiceTcbInfo")
                fwids_val = c_val
        if fwids_val is None:
            raise ValueError("Blackwell DiceTcbInfo missing [6] fwids")
        fwid_entries = _der_children(fwids_val)
        if not fwid_entries or fwid_entries[0][0] != 0x30:
            raise ValueError("Blackwell DiceTcbInfo [6] fwids empty or non-SEQUENCE")
        return True, _parse_fwid_seq(fwid_entries[0][1])

    if ext_hop is not None:
        raw = getattr(ext_hop.value, "value", None)
        if not isinstance(raw, (bytes, bytearray)):
            raise ValueError("malformed Hopper TCG DICE extension value")
        tag, seq_val, end_pos = _read_der_node(bytes(raw), 0, len(raw))
        if tag != 0x30 or end_pos != len(raw):
            raise ValueError("Hopper TCG DICE extension must be a single DER SEQUENCE")
        kids = _der_children(seq_val)
        # Hopper layout: SEQUENCE { version INTEGER(1), spki SEQUENCE, fwid SEQUENCE }
        if len(kids) != 3 or kids[0][0] != 0x02 or kids[1][0] != 0x30 or kids[2][0] != 0x30:
            raise ValueError("unexpected Hopper TCG DICE extension structure")
        return True, _parse_fwid_seq(kids[2][1])

    return False, None


def _derive_gpu_arch(leaf_cn: str, chip_info: str) -> str:
    if chip_info.startswith(("GB1", "GB2")) or leaf_cn.startswith(("GB1", "GB2")):
        return "BLACKWELL"
    if chip_info.startswith("GH1") or leaf_cn.startswith("GH1"):
        return "HOPPER"
    return "UNKNOWN"


def verify_nvidia_gpu_attestation(
    evidence_b64: str,
    certificate_b64: str,
    *,
    arch: str = "",
    expected_nonce_hex: Optional[str] = None,
    expected_root_ca_sha256: str = NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256,
    allowed_driver_versions: Optional[Sequence[str]] = None,
    allowed_vbios_versions: Optional[Sequence[str]] = None,
    expected_measurements: Optional[dict[int, str]] = None,
    rim_xmls: Optional[Sequence[Union[bytes, str]]] = None,
    expected_rim_root_ca_sha256: str = NVIDIA_CORIM_ROOT_CA_SHA256,
    require_dice_fwid_match: bool = True,
    require_gpu_leaf_cn: bool = True,
    now_utc: Optional[datetime.datetime] = None,
) -> NvidiaGpuVerification:
    """Fail-closed offline verification of one NVIDIA Hopper/Blackwell GPU SPDM attestation quote."""
    problems: list[str] = []
    leaf_cn = ""
    leaf_sha = ""
    root_sha = ""
    chain_len = 0
    dice_fwid_verified = False

    try:
        ev_raw = base64.b64decode(evidence_b64, validate=True)
        cert_pem = base64.b64decode(certificate_b64, validate=True)
    except Exception as exc:  # noqa: BLE001
        return NvidiaGpuVerification(
            ok=False, arch="", leaf_cn="", leaf_fingerprint_sha256="", root_ca_sha256="", chain_len=0,
            request_nonce_hex="", driver_version="", vbios_version="", chip_info="",
            project="", fwid_hex="", dice_fwid_verified=False, num_measurements=0,
            problems=[f"invalid base64 encoding: {exc}"],
        )

    try:
        rep = parse_nvidia_spdm_evidence(ev_raw)
    except Exception as exc:  # noqa: BLE001
        return NvidiaGpuVerification(
            ok=False, arch="", leaf_cn="", leaf_fingerprint_sha256="", root_ca_sha256="", chain_len=0,
            request_nonce_hex="", driver_version="", vbios_version="", chip_info="",
            project="", fwid_hex="", dice_fwid_verified=False, num_measurements=0,
            problems=[f"SPDM parse failed: {exc}"],
        )

    if expected_nonce_hex is not None:
        exp_clean = expected_nonce_hex.lower().removeprefix("0x")
        if not re.fullmatch(r"[0-9a-f]{64}", exp_clean):
            problems.append("expected_nonce_hex must be 64 hex chars (32 bytes)")
        elif rep.request_nonce.hex() != exp_clean:
            problems.append(f"GPU SPDM nonce mismatch: got {rep.request_nonce.hex()}, expected {exp_clean}")

    certs: list[x509.Certificate] = []
    try:
        certs, root_sha, leaf_sha = _verify_nvidia_cert_chain(
            cert_pem,
            expected_root_ca_sha256=expected_root_ca_sha256,
            now_utc=now_utc,
        )
        chain_len = len(certs)
        cn_attrs = certs[0].subject.get_attributes_for_oid(x509.oid.NameOID.COMMON_NAME)
        leaf_cn = str(cn_attrs[0].value) if cn_attrs else ""
        if require_gpu_leaf_cn and not _GPU_LEAF_CN_RE.match(leaf_cn):
            problems.append(f"leaf cert CN {leaf_cn!r} is not an NVIDIA Hopper/Blackwell GPU GSP FMC identity")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"X.509 chain verification failed: {exc}")

    # Verify ECDSA-P384-SHA384 SPDM hardware signature over req || resp[:-96]
    if certs:
        r_int = int.from_bytes(rep.signature_raw[:48], "big")
        s_int = int.from_bytes(rep.signature_raw[48:], "big")
        if not (1 <= r_int < P384_ORDER and 1 <= s_int < P384_ORDER):
            problems.append("GPU SPDM ECDSA signature scalars out of P-384 range")
        else:
            try:
                der_sig = asym_utils.encode_dss_signature(r_int, s_int)
                certs[0].public_key().verify(der_sig, rep.signed_data, ec.ECDSA(hashes.SHA384()))
            except Exception as exc:  # noqa: BLE001
                problems.append(f"GPU SPDM ECDSA-P384 signature invalid: {exc}")

        # Strictly DER-parse TCG DICE FWID for BOTH Blackwell (2.23.133.5.4.1.1) and Hopper (2.23.133.5.4.1)
        try:
            dice_present, dice_fwid = _extract_dice_fwid_sha384(certs[0])
            if dice_present and dice_fwid is not None:
                if len(rep.fwid_hex) == 96 and dice_fwid.hex() == rep.fwid_hex:
                    dice_fwid_verified = True
                elif require_dice_fwid_match:
                    problems.append(
                        f"leaf cert DICE FWID ({dice_fwid.hex()[:16]}...) does not match SPDM opaque FWID ({rep.fwid_hex[:16]}...)"
                    )
            elif require_dice_fwid_match:
                problems.append("leaf cert missing required TCG DICE FWID extension")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"malformed TCG DICE FWID extension: {exc}")

    # Mandatory NVIDIA opaque security & identity fields (fail closed on stripped quotes)
    if not rep.driver_version:
        problems.append("missing mandatory SPDM opaque DRIVER_VERSION")
    if not rep.vbios_version:
        problems.append("missing mandatory SPDM opaque VBIOS_VERSION")
    if not rep.project:
        problems.append("missing mandatory SPDM opaque PROJECT")
    if len(rep.fwid_hex) != 96:
        problems.append("missing or invalid 48-byte SPDM opaque FWID")
    if not rep.gpu_info_hex:
        problems.append("missing mandatory SPDM opaque GPU_INFO")
    if rep.nvdec0_status is None:
        problems.append("missing mandatory SPDM opaque NVDEC0_STATUS")

    # Reject non-zero or malformed empty tamper detection flag
    if rep.tamper_detection is not None:
        if len(rep.tamper_detection) == 0 or any(b != 0 for b in rep.tamper_detection):
            problems.append(f"GPU tamper detection flag non-zero or malformed: 0x{rep.tamper_detection.hex()}")

    # Check Confidential Computing posture signals (non-zero SYS_ENABLE_STATUS on Blackwell, PPCIe != 0x55 when present)
    if rep.protected_pcie_status is not None and rep.protected_pcie_status != 0xAA:
        problems.append(f"GPU PROTECTED_PCIE_STATUS is 0x{rep.protected_pcie_status:02x} (expected 0xaa when present)")
    if rep.sys_enable_status_hex is not None and all(ch == "0" for ch in rep.sys_enable_status_hex):
        problems.append("GPU SYS_ENABLE_STATUS is all-zero (CC not enabled)")

    # Cross-check untrusted claimed arch against hardware-attested leaf CN / chip_info
    hw_arch = _derive_gpu_arch(leaf_cn, rep.chip_info)
    if arch:
        claimed_arch = arch.strip().upper()
        if hw_arch != "UNKNOWN" and claimed_arch != hw_arch:
            problems.append(f"claimed GPU arch {claimed_arch!r} disagrees with hardware-attested {hw_arch!r}")

    if allowed_driver_versions is not None:
        allowed_d = {v.strip().upper() for v in allowed_driver_versions}
        if rep.driver_version.upper() not in allowed_d:
            problems.append(f"GPU driver_version {rep.driver_version!r} not in allowed set")

    if allowed_vbios_versions is not None:
        allowed_v = {v.strip().upper() for v in allowed_vbios_versions}
        if rep.vbios_version.upper() not in allowed_v:
            problems.append(f"GPU vbios_version {rep.vbios_version!r} not in allowed set")

    if expected_measurements is not None:
        for idx, exp_hex in expected_measurements.items():
            got = rep.measurements.get(idx)
            if got is None:
                problems.append(f"missing pinned SPDM measurement block {idx}")
            elif got.hex() != exp_hex.lower():
                problems.append(f"SPDM measurement[{idx}] mismatch")

    rim_registers_matched = 0
    rim_registers_checked = 0
    if rim_xmls is not None:
        if len(rim_xmls) == 0:
            problems.append("rim_xmls was supplied but empty")
        hw_chip = (rep.chip_info or (leaf_cn.split()[0] if leaf_cn else "")).strip().upper()
        for r_i, r_xml in enumerate(rim_xmls):
            rim_res = verify_nvidia_rim_xml(
                r_xml,
                expected_root_ca_sha256=expected_rim_root_ca_sha256,
                now_utc=now_utc,
            )
            if not rim_res.ok:
                problems.extend(f"rim[{r_i}]: {p}" for p in rim_res.problems)
                continue
            if rim_res.product and hw_chip and not hw_chip.startswith(rim_res.product):
                problems.append(f"rim[{r_i}] product {rim_res.product!r} does not match GPU hardware {hw_chip!r}")
            if rim_res.colloquial_version not in (rep.driver_version.upper(), rep.vbios_version.upper()):
                problems.append(
                    f"rim[{r_i}] version {rim_res.colloquial_version!r} matches neither driver {rep.driver_version!r} nor vbios {rep.vbios_version!r}"
                )
            for idx, allowed_hashes in rim_res.active_measurements.items():
                rim_registers_checked += 1
                got = rep.measurements.get(idx)
                if got is None:
                    problems.append(f"rim[{r_i}]: GPU missing active RIM measurement[{idx}]")
                elif got.hex().lower() in allowed_hashes:
                    rim_registers_matched += 1
                else:
                    problems.append(f"rim[{r_i}]: GPU measurement[{idx}] disagrees with signed NVIDIA RIM")

    return NvidiaGpuVerification(
        ok=len(problems) == 0,
        arch=hw_arch,
        leaf_cn=leaf_cn,
        leaf_fingerprint_sha256=leaf_sha,
        root_ca_sha256=root_sha,
        chain_len=chain_len,
        request_nonce_hex=rep.request_nonce.hex(),
        driver_version=rep.driver_version,
        vbios_version=rep.vbios_version,
        chip_info=rep.chip_info,
        project=f"{rep.project}-{rep.project_sku}" if rep.project and rep.project_sku else rep.project,
        fwid_hex=rep.fwid_hex,
        dice_fwid_verified=dice_fwid_verified,
        num_measurements=len(rep.measurements),
        nvdec0_status=rep.nvdec0_status,
        protected_pcie_status=rep.protected_pcie_status,
        sys_enable_status_hex=rep.sys_enable_status_hex,
        feature_flag_hex=rep.feature_flag_hex,
        rim_registers_matched=rim_registers_matched,
        rim_registers_checked=rim_registers_checked,
        problems=problems,
    )


def verify_nvidia_payload(
    payload: dict,
    *,
    expected_nonce_hex: Optional[str] = None,
    expected_root_ca_sha256: str = NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256,
    allowed_driver_versions: Optional[Sequence[str]] = None,
    allowed_vbios_versions: Optional[Sequence[str]] = None,
    expected_measurements: Optional[dict[int, str]] = None,
    rim_xmls: Optional[Sequence[Union[bytes, str]]] = None,
    expected_rim_root_ca_sha256: str = NVIDIA_CORIM_ROOT_CA_SHA256,
    require_dice_fwid_match: bool = True,
    require_gpu_leaf_cn: bool = True,
    min_gpus: int = 1,
    now_utc: Optional[datetime.datetime] = None,
) -> tuple[bool, list[NvidiaGpuVerification], list[str]]:
    """Verify an entire `nvidia_payload` object, enforcing unique GPU identities and uniform nonce."""
    if not isinstance(payload, dict):
        return False, [], ["nvidia_payload must be a JSON object"]
    ev_list = payload.get("evidence_list")
    if not isinstance(ev_list, list) or len(ev_list) < min_gpus:
        return False, [], [f"nvidia_payload.evidence_list must contain at least {min_gpus} GPU entry"]
    top_nonce = payload.get("nonce")
    problems: list[str] = []
    if expected_nonce_hex is not None and isinstance(top_nonce, str):
        if top_nonce.lower().removeprefix("0x") != expected_nonce_hex.lower().removeprefix("0x"):
            problems.append("nvidia_payload.nonce does not match expected_nonce_hex")
    nonce_pin = expected_nonce_hex if expected_nonce_hex is not None else (top_nonce if isinstance(top_nonce, str) else None)
    top_arch = str(payload.get("arch") or "")

    results: list[NvidiaGpuVerification] = []
    seen_leaves: set[str] = set()
    first_nonce: Optional[str] = None
    for i, item in enumerate(ev_list):
        if not isinstance(item, dict) or not isinstance(item.get("evidence"), str) or not isinstance(item.get("certificate"), str):
            problems.append(f"gpu[{i}] missing string evidence/certificate")
            continue
        res = verify_nvidia_gpu_attestation(
            item["evidence"],
            item["certificate"],
            arch=str(item.get("arch") or top_arch),
            expected_nonce_hex=nonce_pin,
            expected_root_ca_sha256=expected_root_ca_sha256,
            allowed_driver_versions=allowed_driver_versions,
            allowed_vbios_versions=allowed_vbios_versions,
            expected_measurements=expected_measurements,
            rim_xmls=rim_xmls,
            expected_rim_root_ca_sha256=expected_rim_root_ca_sha256,
            require_dice_fwid_match=require_dice_fwid_match,
            require_gpu_leaf_cn=require_gpu_leaf_cn,
            now_utc=now_utc,
        )
        results.append(res)
        if not res.ok:
            problems.extend(f"gpu[{i}]: {p}" for p in res.problems)
        if res.leaf_fingerprint_sha256:
            if res.leaf_fingerprint_sha256 in seen_leaves:
                problems.append(f"gpu[{i}]: duplicate GPU leaf certificate in evidence_list (replay/padding)")
            seen_leaves.add(res.leaf_fingerprint_sha256)
        if res.request_nonce_hex:
            if first_nonce is None:
                first_nonce = res.request_nonce_hex
            elif res.request_nonce_hex != first_nonce:
                problems.append(f"gpu[{i}]: inconsistent SPDM request nonce across evidence_list")
    return (len(problems) == 0 and len(results) >= min_gpus), results, problems
