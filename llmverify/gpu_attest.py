"""Zero-dependency offline NVIDIA Hopper (GH100) & Blackwell (GB100/GB110/GB200) SPDM GPU attestation verifier.

Verifies raw NVIDIA Confidential Computing GPU attestation payloads (`nvidia_payload` / `evidence_list`)
100% locally against the pinned NVIDIA Device Identity Root CA — NO NVIDIA NRAS online oracle and NO
proprietary NVIDIA Python SDK required:

  1. Full X.509 ECDSA-P384 certificate chain verification (`Leaf GSP FMC LF -> GSP BROM -> Provisioner ICA
     -> Identity ICA -> NVIDIA Device Identity Root CA`), enforcing exact issuer==subject, SECP384R1 keys,
     validity windows, BasicConstraints (cA=True on CAs, cA=False on leaf), KeyUsage (digital_signature on
     leaf, key_cert_sign on CAs), and exact SHA-256 root pin (`102bf659...167b48`).
  2. Strict SPDM 1.1 GET_MEASUREMENTS (37B, `0x11 0xE0`) + MEASUREMENTS (`0x11 0x60`) binary parsing with
     exact length / zero-trailing-bytes enforcement, DMTF measurement spec `0x01` validation, and all 64
     measurement blocks extracted.
  3. Exact 32-byte challenge nonce binding (matching CPU TEE `report_data` or client challenge) and
     cryptographic ECDSA-P384-SHA384 verification of the 96-byte hardware GPU signature over `req || resp[:-96]`.
  4. NVIDIA opaque field decoding (`DRIVER_VERSION`, `VBIOS_VERSION`, `PROJECT`, `PROJECT_SKU`, `CHIP_SKU`,
     `CHIP_INFO`, `FWID`, `GPU_INFO`, `TAMPER_DETECTION`, `NVDEC0_STATUS`, `PROTECTED_PCIE_STATUS`,
     `SYS_ENABLE_STATUS`), cross-checking opaque `FWID` against the leaf cert TCG DICE TcbInfo extension
     (`2.23.133.5.4.1.1`) when present and rejecting tampered GPUs.
"""

from __future__ import annotations

import base64
import datetime
import re
import struct
from dataclasses import dataclass, field
from typing import Optional, Sequence

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils as asym_utils

# Official NVIDIA Device Identity Root CA SHA-256 fingerprint (Hopper GH100 & Blackwell GB100/GB110/GB200)
NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256 = (
    "102bf659d5419614c9d8e6aecebc80454eb26b1df6a769ac720b9a690b167b48"
)

P384_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
TCG_DICE_TCB_INFO_OID = x509.ObjectIdentifier("2.23.133.5.4.1.1")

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
    tamper_detection: Optional[bytes]
    nvdec0_status: Optional[int]
    protected_pcie_status: Optional[int]
    sys_enable_status_hex: Optional[str]


@dataclass
class NvidiaGpuVerification:
    ok: bool
    arch: str
    leaf_cn: str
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
    problems: list[str] = field(default_factory=list)


def _opaque_str(val: Optional[bytes]) -> str:
    if not val:
        return ""
    return val.rstrip(b"\x00").decode("ascii", errors="replace").strip().upper()


def _format_vbios_version(raw: Optional[bytes]) -> str:
    if not raw or len(raw) < 5:
        return ""
    # NVIDIA encodes VBIOS version in 8-byte little-endian layout formatted as [3].[2].[1].[0].[4]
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
    req_nonce = req[4:36]

    resp = buf[SPDM_GET_MEASUREMENTS_LEN:]
    if resp[0] != SPDM_VERSION_1_1 or resp[1] != SPDM_MEASUREMENTS:
        raise ValueError(f"unexpected SPDM response header: ver=0x{resp[0]:02x} code=0x{resp[1]:02x}")
    num_blocks = resp[4]
    meas_len = resp[5] | (resp[6] << 8) | (resp[7] << 16)
    pos = 8
    meas_end = pos + meas_len
    if meas_end + 32 + 2 + SPDM_P384_SIG_LEN > len(resp):
        raise ValueError("SPDM measurement record length exceeds evidence bounds")

    measurements: dict[int, bytes] = {}
    while pos < meas_end:
        if pos + 4 > meas_end:
            raise ValueError("truncated SPDM measurement block header")
        raw_idx = resp[pos]
        mr_spec = resp[pos + 1]
        mr_len = struct.unpack_from("<H", resp, pos + 2)[0]
        if mr_spec != SPDM_DMTF_SPEC:
            raise ValueError(f"unsupported SPDM measurement spec 0x{mr_spec:02x} (expected 0x01 DMTF)")
        if mr_len < 3 or pos + 4 + mr_len > meas_end:
            raise ValueError("SPDM measurement block exceeds record length")
        dmtf_len = struct.unpack_from("<H", resp, pos + 5)[0]
        if 3 + dmtf_len != mr_len:
            raise ValueError("SPDM DMTF measurement length mismatch")
        val = resp[pos + 7 : pos + 7 + dmtf_len]
        # NVIDIA nvtrust maps 1-based SPDM index to 0-based measurement index (leaving 0 as 0)
        m_idx = raw_idx - 1 if raw_idx != 0 else 0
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
    if pos + opaque_len + SPDM_P384_SIG_LEN != len(resp):
        raise ValueError(
            f"SPDM evidence trailing/truncated bytes: expected {pos + opaque_len + SPDM_P384_SIG_LEN}, got {len(resp)}"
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
    ppcie_raw = opaque_fields.get(OPAQUE_PROTECTED_PCIE_STATUS)
    sys_en_raw = opaque_fields.get(OPAQUE_SYS_ENABLE_STATUS)

    return NvidiaGpuReport(
        spdm_version=req[0],
        request_nonce=req_nonce,
        response_nonce=resp_nonce,
        num_blocks=num_blocks,
        measurements=measurements,
        opaque_fields=opaque_fields,
        signature_raw=sig_raw,
        signed_data=buf[:-SPDM_P384_SIG_LEN],
        driver_version=_opaque_str(opaque_fields.get(OPAQUE_DRIVER_VERSION)),
        vbios_version=_format_vbios_version(opaque_fields.get(OPAQUE_VBIOS_VERSION)),
        project=_opaque_str(opaque_fields.get(OPAQUE_PROJECT)),
        project_sku=_opaque_str(opaque_fields.get(OPAQUE_PROJECT_SKU)),
        chip_sku=_opaque_str(opaque_fields.get(OPAQUE_CHIP_SKU)),
        chip_info=_opaque_str(opaque_fields.get(OPAQUE_CHIP_INFO)),
        fwid_hex=fwid.hex(),
        gpu_info_hex=opaque_fields.get(OPAQUE_GPU_INFO, b"").hex(),
        tamper_detection=opaque_fields.get(OPAQUE_TAMPER_DETECTION),
        nvdec0_status=nvdec0_raw[0] if nvdec0_raw and len(nvdec0_raw) == 1 else None,
        protected_pcie_status=ppcie_raw[0] if ppcie_raw and len(ppcie_raw) == 1 else None,
        sys_enable_status_hex=sys_en_raw.hex() if sys_en_raw else None,
    )


def _verify_nvidia_cert_chain(
    cert_pem: bytes,
    *,
    expected_root_ca_sha256: str = NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256,
    now_utc: Optional[datetime.datetime] = None,
) -> tuple[list[x509.Certificate], str]:
    """Verify NVIDIA GPU X.509 ECDSA-P384 chain up to the pinned NVIDIA Device Identity Root CA."""
    certs = x509.load_pem_x509_certificates(cert_pem)
    if len(certs) < 3 or len(certs) > 7:
        raise ValueError(f"unexpected NVIDIA GPU cert chain length: {len(certs)}")
    now = now_utc or datetime.datetime.now(datetime.timezone.utc)

    for idx, cert in enumerate(certs):
        pub = cert.public_key()
        if not isinstance(pub, ec.EllipticCurvePublicKey) or not isinstance(pub.curve, ec.SECP384R1):
            raise ValueError(f"NVIDIA cert[{idx}] must use ECDSA SECP384R1")
        if now < cert.not_valid_before_utc or now > cert.not_valid_after_utc:
            raise ValueError(f"NVIDIA cert[{idx}] outside validity window")
        is_leaf = idx == 0
        try:
            bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
            if is_leaf and bc.ca:
                raise ValueError("NVIDIA leaf cert must not have BasicConstraints cA=True")
            if not is_leaf and not bc.ca:
                raise ValueError(f"NVIDIA CA cert[{idx}] must have BasicConstraints cA=True")
        except x509.ExtensionNotFound:
            if not is_leaf:
                raise ValueError(f"NVIDIA CA cert[{idx}] missing BasicConstraints extension")
        try:
            ku = cert.extensions.get_extension_for_class(x509.KeyUsage).value
            if is_leaf and not ku.digital_signature:
                raise ValueError("NVIDIA leaf cert missing digital_signature KeyUsage")
            if not is_leaf and not ku.key_cert_sign:
                raise ValueError(f"NVIDIA CA cert[{idx}] missing key_cert_sign KeyUsage")
        except x509.ExtensionNotFound:
            raise ValueError(f"NVIDIA cert[{idx}] missing KeyUsage extension")

    for idx in range(len(certs) - 1):
        child, parent = certs[idx], certs[idx + 1]
        if child.issuer != parent.subject:
            raise ValueError(f"NVIDIA cert chain issuer/subject mismatch at index {idx}")
        if child.signature_hash_algorithm is None:
            raise ValueError(f"NVIDIA cert[{idx}] missing signature hash algorithm")
        parent.public_key().verify(
            child.signature,
            child.tbs_certificate_bytes,
            ec.ECDSA(child.signature_hash_algorithm),
        )

    root = certs[-1]
    if root.subject != root.issuer:
        raise ValueError("NVIDIA root certificate is not self-signed")
    if root.signature_hash_algorithm is None:
        raise ValueError("NVIDIA root certificate missing signature hash algorithm")
    root.public_key().verify(
        root.signature,
        root.tbs_certificate_bytes,
        ec.ECDSA(root.signature_hash_algorithm),
    )
    root_sha = root.fingerprint(hashes.SHA256()).hex()
    if root_sha != expected_root_ca_sha256.lower():
        raise ValueError(f"NVIDIA root CA SHA-256 mismatch: got {root_sha}, expected {expected_root_ca_sha256.lower()}")
    return certs, root_sha


def _extract_dice_fwid_sha384(leaf: x509.Certificate) -> Optional[bytes]:
    """Extract 48-byte SHA-384 FWID from leaf cert TCG DICE TcbInfo extension (2.23.133.5.4.1.1) if present."""
    try:
        ext = leaf.extensions.get_extension_for_oid(TCG_DICE_TCB_INFO_OID)
    except x509.ExtensionNotFound:
        return None
    raw = getattr(ext.value, "value", None)
    if not isinstance(raw, (bytes, bytearray)):
        return None
    # DER sequence for SHA-384 OID (2.16.840.1.101.3.4.2.2) followed by OCTET STRING length 48 (0x04 0x30)
    marker = bytes.fromhex("06096086480165030402020430")
    pos = bytes(raw).find(marker)
    if pos < 0 or pos + len(marker) + 48 > len(raw):
        return None
    return bytes(raw[pos + len(marker) : pos + len(marker) + 48])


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
    require_dice_fwid_match: bool = True,
    now_utc: Optional[datetime.datetime] = None,
) -> NvidiaGpuVerification:
    """Fail-closed offline verification of one NVIDIA Hopper/Blackwell GPU SPDM attestation quote."""
    problems: list[str] = []
    leaf_cn = ""
    root_sha = ""
    chain_len = 0
    dice_fwid_verified = False

    try:
        ev_raw = base64.b64decode(evidence_b64, validate=True)
        cert_pem = base64.b64decode(certificate_b64, validate=True)
    except Exception as exc:  # noqa: BLE001
        return NvidiaGpuVerification(
            ok=False, arch=arch, leaf_cn="", root_ca_sha256="", chain_len=0,
            request_nonce_hex="", driver_version="", vbios_version="", chip_info="",
            project="", fwid_hex="", dice_fwid_verified=False, num_measurements=0,
            problems=[f"invalid base64 encoding: {exc}"],
        )

    try:
        rep = parse_nvidia_spdm_evidence(ev_raw)
    except Exception as exc:  # noqa: BLE001
        return NvidiaGpuVerification(
            ok=False, arch=arch, leaf_cn="", root_ca_sha256="", chain_len=0,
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
        certs, root_sha = _verify_nvidia_cert_chain(
            cert_pem,
            expected_root_ca_sha256=expected_root_ca_sha256,
            now_utc=now_utc,
        )
        chain_len = len(certs)
        cn_attrs = certs[0].subject.get_attributes_for_oid(x509.oid.NameOID.COMMON_NAME)
        leaf_cn = str(cn_attrs[0].value) if cn_attrs else ""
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

        # Cross-check TCG DICE FWID in leaf certificate against SPDM opaque FWID (when present, e.g. Blackwell)
        dice_fwid = _extract_dice_fwid_sha384(certs[0])
        if dice_fwid is not None:
            if rep.fwid_hex and dice_fwid.hex() == rep.fwid_hex:
                dice_fwid_verified = True
            elif require_dice_fwid_match:
                problems.append(
                    f"leaf cert DICE FWID ({dice_fwid.hex()[:16]}...) does not match SPDM opaque FWID ({rep.fwid_hex[:16]}...)"
                )

    # Reject non-zero tamper detection status
    if rep.tamper_detection is not None and any(b != 0 for b in rep.tamper_detection):
        problems.append(f"GPU tamper detection flag non-zero: 0x{rep.tamper_detection.hex()}")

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

    inferred_arch = arch or (
        "BLACKWELL" if rep.chip_info.startswith("GB") or "GB1" in leaf_cn else
        "HOPPER" if "GH1" in leaf_cn else "UNKNOWN"
    )
    return NvidiaGpuVerification(
        ok=len(problems) == 0,
        arch=inferred_arch,
        leaf_cn=leaf_cn,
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
        problems=problems,
    )


def verify_nvidia_payload(
    payload: dict,
    *,
    expected_nonce_hex: Optional[str] = None,
    expected_root_ca_sha256: str = NVIDIA_DEVICE_IDENTITY_ROOT_CA_SHA256,
    allowed_driver_versions: Optional[Sequence[str]] = None,
    allowed_vbios_versions: Optional[Sequence[str]] = None,
    min_gpus: int = 1,
    now_utc: Optional[datetime.datetime] = None,
) -> tuple[bool, list[NvidiaGpuVerification], list[str]]:
    """Verify an entire `nvidia_payload` object (`{"nonce": ..., "arch": ..., "evidence_list": [...]}`)."""
    if not isinstance(payload, dict):
        return False, [], ["nvidia_payload must be a JSON object"]
    ev_list = payload.get("evidence_list")
    if not isinstance(ev_list, list) or len(ev_list) < min_gpus:
        return False, [], [f"nvidia_payload.evidence_list must contain at least {min_gpus} GPU entry"]
    top_nonce = payload.get("nonce")
    nonce_pin = expected_nonce_hex if expected_nonce_hex is not None else (top_nonce if isinstance(top_nonce, str) else None)
    top_arch = str(payload.get("arch") or "")
    results: list[NvidiaGpuVerification] = []
    problems: list[str] = []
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
            now_utc=now_utc,
        )
        results.append(res)
        if not res.ok:
            problems.extend(f"gpu[{i}]: {p}" for p in res.problems)
    return (len(problems) == 0 and len(results) >= min_gpus), results, problems
