"""Zero-oracle offline Intel TDX DCAP Quote v4 & v5 cryptographic verifier.

Verifies raw Intel TDX DCAP binary quotes (v4 with TD Quote Body 1.0, and v5 with
TD Quote Body 1.0 or 1.5 including `tee_tcb_svn2` and `mrservicetd`) 100% locally
against the pinned Intel SGX Root CA (`44a0196b...fab674d3`) with NO online PCS /
PCCS / Google / Azure / Phala verification oracle required:

  1. Strict binary header & TD Quote Body parsing (`version in (4, 5)`,
     `att_key_type == 2 (ECDSA-256-with-P256)`, `tee_type == 0x00000081 (TDX)`,
     official Intel `qe_vendor_id == 939a7233f79c4ca9940a0db3957f0607`).
  2. Hardware ECDSA-P256-SHA256 verification of `quote_sig` over
     `header || [v5_body_hdr ||] td_quote_body` using the quote's `attest_pub_key`.
  3. SGX Quoting Enclave (QE) Report verification:
       - `SHA-256(attest_pub_key || qe_auth_data) == qe_report.reportdata[0:32]`
       - `qe_report.reportdata[32:64] == 0x00 * 32`
       - `qe_report.attributes` bit 1 (`SGX_FLAGS_DEBUG`) == 0
       - `ECDSA-P256-SHA256(pck_leaf_pubkey, qe_report_384B) == qe_report_sig`
  4. Strict RFC 5280 X.509 ECDSA-P256 chain verification (`Intel SGX PCK Certificate`
     -> `Intel SGX PCK Platform/Processor CA` -> pinned `Intel SGX Root CA`):
     exact issuer==subject, SECP256R1 keys, ECDSA-with-SHA256 signature OID,
     validity windows, BasicConstraints + pathLenConstraint, KeyUsage
     (`key_cert_sign` on CAs; `digital_signature` and NOT `key_cert_sign` on leaf),
     rejection of unrecognized critical extensions, and strict ASN.1 DER parsing of
     Intel SGX Extensions (`1.2.840.113741.1.13.1`: `PPID`, `TCB`, `PCEID`, `FMSPC`).
  5. Security policy checks: rejects `TD_ATTRIBUTES.DEBUG != 0` by default, rejects
     nonzero `seamattributes`, and checks optional `expected_report_data`,
     `expected_mrtd`, `expected_rtmr0..3`, and `expected_fmspc`.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import re
import struct
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils as asym_utils
from cryptography.hazmat.primitives.serialization import Encoding
from cryptography.x509.oid import ExtensionOID, SignatureAlgorithmOID

# Official Intel SGX Root CA DER SHA-256 fingerprint (CN=Intel SGX Root CA, O=Intel Corporation)
INTEL_SGX_ROOT_CA_SHA256 = (
    "44a0196b2b99f889b8e149e95b807a350e7424964399e885a7cbb8ccfab674d3"
)

# Intel DCAP QE Vendor ID UUID: 939a7233-f79c-4ca9-940a-0db3957f0607
INTEL_QE_VENDOR_ID = bytes.fromhex("939a7233f79c4ca9940a0db3957f0607")

# Official Intel TDX Quoting Enclave (TD QE) identity from Intel PCS / DCAP QvE Identity:
# Checking MRSIGNER + ISVProdID prevents arbitrary SGX enclaves on the host from forging
# a PCE-signed QE Report.
INTEL_TD_QE_MRSIGNER = (
    "dc9e2a7c6f948f17474e34a7fc43ed030f7c1563f1babddf6340c82e0e54a8c5"
)
INTEL_TD_QE_ISVPRODID = 2

TDX_TEE_TYPE = 0x00000081
ATT_KEY_TYPE_ECDSA_P256 = 2
CERT_DATA_TYPE_PCK_CERT_CHAIN = 5
CERT_DATA_TYPE_QE_REPORT = 6
V5_BODY_TYPE_TDX_1_0 = 2
V5_BODY_TYPE_TDX_1_5 = 3
TD_BODY_1_0_LEN = 584
TD_BODY_1_5_LEN = 648
QE_REPORT_LEN = 384

P256_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551

SGX_EXT_OID = x509.ObjectIdentifier("1.2.840.113741.1.13.1")
SGX_PPID_OID = "1.2.840.113741.1.13.1.1"
SGX_TCB_OID = "1.2.840.113741.1.13.1.2"
SGX_PCEID_OID = "1.2.840.113741.1.13.1.3"
SGX_FMSPC_OID = "1.2.840.113741.1.13.1.4"
SGX_TYPE_OID = "1.2.840.113741.1.13.1.5"

ALLOWED_CRITICAL_EXT_OIDS = frozenset({
    ExtensionOID.BASIC_CONSTRAINTS,
    ExtensionOID.KEY_USAGE,
})

_PEM_BLOCK_RE = re.compile(
    rb"-----BEGIN CERTIFICATE-----\r?\n([A-Za-z0-9+/=\r\n]+)-----END CERTIFICATE-----"
)


@dataclass
class IntelSgxPckExtensions:
    ppid_hex: str
    fmspc_hex: str
    pceid_hex: str
    sgx_type: Optional[int]
    cpu_svn_hex: str
    pce_svn: Optional[int]
    comp_svns: dict[int, int] = field(default_factory=dict)


@dataclass
class IntelTdxQuote:
    version: int
    att_key_type: int
    tee_type: int
    qe_svn: int
    pce_svn: int
    qe_vendor_id_hex: str
    body_type: int
    tee_tcb_svn_hex: str
    tee_tcb_svn2_hex: Optional[str]
    mrseam_hex: str
    mrsignerseam_hex: str
    seamattributes: int
    tdattributes: int
    debug: bool
    sept_ve_disable: bool
    pks: bool
    kl: bool
    xfam_hex: str
    mrtd_hex: str
    mrconfigid_hex: str
    mrowner_hex: str
    mrownerconfig_hex: str
    mrservicetd_hex: Optional[str]
    rtmr0_hex: str
    rtmr1_hex: str
    rtmr2_hex: str
    rtmr3_hex: str
    report_data_hex: str
    signed_quote_bytes: bytes
    quote_sig_raw: bytes
    attest_pub_key_raw: bytes
    qe_report_raw: bytes
    qe_report_sig_raw: bytes
    qe_auth_data: bytes
    qe_mrenclave_hex: str
    qe_mrsigner_hex: str
    qe_isvprodid: int
    qe_isvsvn: int
    qe_debug: bool
    qe_report_data_hex: str
    pck_cert_chain_pem: bytes
    trailing_bytes_len: int


@dataclass
class IntelTdxVerificationResult:
    ok: bool
    quote: Optional[IntelTdxQuote] = None
    pck_extensions: Optional[IntelSgxPckExtensions] = None
    cert_chain_subjects: list[str] = field(default_factory=list)
    root_ca_sha256: str = ""
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _read_der_tlv(data: bytes, offset: int) -> tuple[int, bytes, int]:
    """Read a strict ASN.1 DER TLV (tag, value_bytes, next_offset)."""
    if offset >= len(data):
        raise ValueError("Truncated DER tag")
    tag = data[offset]
    offset += 1
    if (tag & 0x1F) == 0x1F:
        raise ValueError("High-tag-number DER tags not supported here")
    if offset >= len(data):
        raise ValueError("Truncated DER length")
    first = data[offset]
    offset += 1
    if first < 0x80:
        length = first
    elif first == 0x80:
        raise ValueError("Indefinite DER length forbidden")
    else:
        n_len = first & 0x7F
        if n_len > 4 or offset + n_len > len(data):
            raise ValueError("Invalid DER length encoding")
        length = int.from_bytes(data[offset : offset + n_len], "big")
        if length < 0x80 or data[offset] == 0:
            raise ValueError("Non-canonical DER length")
        offset += n_len
    end = offset + length
    if end > len(data):
        raise ValueError("Truncated DER value")
    return tag, data[offset:end], end


def _decode_der_oid(val: bytes) -> str:
    if not val:
        raise ValueError("Empty DER OID")
    first = val[0]
    arcs = [first // 40, first % 40]
    acc = 0
    in_arc = False
    for b in val[1:]:
        if not in_arc and b == 0x80:
            raise ValueError("Non-canonical DER OID subidentifier")
        in_arc = True
        acc = (acc << 7) | (b & 0x7F)
        if not (b & 0x80):
            arcs.append(acc)
            acc = 0
            in_arc = False
    if in_arc:
        raise ValueError("Truncated DER OID")
    return ".".join(str(a) for a in arcs)


def _decode_der_uint(val: bytes) -> int:
    if not val:
        raise ValueError("Empty DER INTEGER")
    if val[0] & 0x80:
        raise ValueError("Unexpected negative DER INTEGER")
    if len(val) > 1 and val[0] == 0 and not (val[1] & 0x80):
        raise ValueError("Non-canonical DER INTEGER")
    return int.from_bytes(val, "big")


def parse_sgx_pck_extensions(cert: x509.Certificate) -> IntelSgxPckExtensions:
    """Strictly parse Intel SGX PCK X.509 extension (OID 1.2.840.113741.1.13.1)."""
    try:
        ext = cert.extensions.get_extension_for_oid(SGX_EXT_OID)
    except x509.ExtensionNotFound as exc:
        raise ValueError("PCK leaf certificate missing Intel SGX extension (1.2.840.113741.1.13.1)") from exc

    raw = ext.value.value  # UnrecognizedExtension.value is raw DER bytes
    tag, seq_body, end = _read_der_tlv(raw, 0)
    if tag != 0x30 or end != len(raw):
        raise ValueError("SGX extension outer structure is not a canonical DER SEQUENCE")

    ppid: Optional[bytes] = None
    fmspc: Optional[bytes] = None
    pceid: Optional[bytes] = None
    sgx_type: Optional[int] = None
    cpu_svn: Optional[bytes] = None
    pce_svn: Optional[int] = None
    comp_svns: dict[int, int] = {}

    off = 0
    while off < len(seq_body):
        itag, ibody, off = _read_der_tlv(seq_body, off)
        if itag != 0x30:
            raise ValueError("SGX extension entry is not a SEQUENCE")
        oid_tag, oid_val, pos = _read_der_tlv(ibody, 0)
        if oid_tag != 0x06:
            raise ValueError("SGX extension entry missing OID")
        oid_str = _decode_der_oid(oid_val)
        vtag, vval, vend = _read_der_tlv(ibody, pos)
        if vend != len(ibody):
            raise ValueError(f"Trailing bytes in SGX extension {oid_str}")

        if oid_str == SGX_PPID_OID:
            if vtag != 0x04 or len(vval) != 16:
                raise ValueError("Invalid SGX PPID")
            ppid = vval
        elif oid_str == SGX_PCEID_OID:
            if vtag != 0x04 or len(vval) != 2:
                raise ValueError("Invalid SGX PCEID")
            pceid = vval
        elif oid_str == SGX_FMSPC_OID:
            if vtag != 0x04 or len(vval) != 6:
                raise ValueError("Invalid SGX FMSPC")
            fmspc = vval
        elif oid_str == SGX_TYPE_OID:
            if vtag != 0x0A:  # ENUMERATED
                raise ValueError("Invalid SGX Type")
            sgx_type = _decode_der_uint(vval)
        elif oid_str == SGX_TCB_OID:
            if vtag != 0x30:
                raise ValueError("Invalid SGX TCB SEQUENCE")
            toff = 0
            while toff < len(vval):
                ttag, tbody, toff = _read_der_tlv(vval, toff)
                if ttag != 0x30:
                    raise ValueError("Invalid SGX TCB entry")
                toid_tag, toid_val, tpos = _read_der_tlv(tbody, 0)
                if toid_tag != 0x06:
                    raise ValueError("SGX TCB entry missing OID")
                toid = _decode_der_oid(toid_val)
                tvtag, tvval, tvend = _read_der_tlv(tbody, tpos)
                if tvend != len(tbody):
                    raise ValueError("Trailing bytes in SGX TCB entry")
                if toid == f"{SGX_TCB_OID}.17":
                    if tvtag != 0x02:
                        raise ValueError("Invalid PCESVN")
                    pce_svn = _decode_der_uint(tvval)
                elif toid == f"{SGX_TCB_OID}.18":
                    if tvtag != 0x04 or len(tvval) != 16:
                        raise ValueError("Invalid CPUSVN")
                    cpu_svn = tvval
                elif toid.startswith(f"{SGX_TCB_OID}."):
                    idx = int(toid.split(".")[-1])
                    if 1 <= idx <= 16:
                        if tvtag != 0x02:
                            raise ValueError(f"Invalid comp_svn[{idx}]")
                        comp_svns[idx - 1] = _decode_der_uint(tvval)

    if ppid is None or fmspc is None or pceid is None or cpu_svn is None:
        raise ValueError("Missing mandatory SGX PCK extension fields (PPID/FMSPC/PCEID/CPUSVN)")

    return IntelSgxPckExtensions(
        ppid_hex=ppid.hex(),
        fmspc_hex=fmspc.hex(),
        pceid_hex=pceid.hex(),
        sgx_type=sgx_type,
        cpu_svn_hex=cpu_svn.hex(),
        pce_svn=pce_svn,
        comp_svns=comp_svns,
    )


def _decode_quote_input(quote: Union[bytes, str]) -> bytes:
    if isinstance(quote, (bytes, bytearray)):
        return bytes(quote)
    s = quote.strip()
    if s.startswith("0x") or s.startswith("0X"):
        s = s[2:]
    if len(s) >= 200 and re.fullmatch(r"[0-9a-fA-F]+", s) and len(s) % 2 == 0:
        return bytes.fromhex(s)
    return base64.b64decode(s, validate=True)


def parse_tdx_quote(quote_input: Union[bytes, str]) -> IntelTdxQuote:
    """Strictly parse a raw Intel TDX DCAP Quote v4 or v5 binary structure."""
    raw = _decode_quote_input(quote_input)
    if len(raw) < 48 + TD_BODY_1_0_LEN + 4 + 134:
        raise ValueError(f"TDX quote too short ({len(raw)} bytes)")

    version, att_key_type, tee_type = struct.unpack_from("<HHI", raw, 0)
    qe_svn, pce_svn = struct.unpack_from("<HH", raw, 8)
    qe_vendor_id = raw[12:28]

    if version not in (4, 5):
        raise ValueError(f"Unsupported TDX quote version: {version} (expected 4 or 5)")
    if att_key_type != ATT_KEY_TYPE_ECDSA_P256:
        raise ValueError(f"Unsupported attestation key type: {att_key_type} (expected 2 / ECDSA-P256)")
    if tee_type != TDX_TEE_TYPE:
        raise ValueError(f"Not an Intel TDX quote: tee_type=0x{tee_type:08x} (expected 0x00000081)")
    if qe_vendor_id != INTEL_QE_VENDOR_ID:
        raise ValueError(f"Unexpected QE vendor ID: {qe_vendor_id.hex()}")

    if version == 4:
        body_type = V5_BODY_TYPE_TDX_1_0
        body_off = 48
        body_len = TD_BODY_1_0_LEN
    else:
        body_type, body_len = struct.unpack_from("<HI", raw, 48)
        body_off = 54
        if body_type == V5_BODY_TYPE_TDX_1_0 and body_len != TD_BODY_1_0_LEN:
            raise ValueError(f"Invalid v5 TDX 1.0 body size: {body_len}")
        if body_type == V5_BODY_TYPE_TDX_1_5 and body_len != TD_BODY_1_5_LEN:
            raise ValueError(f"Invalid v5 TDX 1.5 body size: {body_len}")
        if body_type not in (V5_BODY_TYPE_TDX_1_0, V5_BODY_TYPE_TDX_1_5):
            raise ValueError(f"Unsupported v5 TD quote body_type: {body_type}")

    body_end = body_off + body_len
    if body_end + 4 > len(raw):
        raise ValueError("Truncated TDX quote body")

    body = raw[body_off:body_end]
    signed_quote_bytes = raw[:body_end]

    tee_tcb_svn = body[0:16]
    mrseam = body[16:64]
    mrsignerseam = body[64:112]
    seamattributes = struct.unpack_from("<Q", body, 112)[0]
    tdattributes = struct.unpack_from("<Q", body, 120)[0]
    xfam = body[128:136]
    mrtd = body[136:184]
    mrconfigid = body[184:232]
    mrowner = body[232:280]
    mrownerconfig = body[280:328]
    rtmr0 = body[328:376]
    rtmr1 = body[376:424]
    rtmr2 = body[424:472]
    rtmr3 = body[472:520]
    report_data = body[520:584]

    tee_tcb_svn2_hex: Optional[str] = None
    mrservicetd_hex: Optional[str] = None
    if body_len == TD_BODY_1_5_LEN:
        tee_tcb_svn2_hex = body[584:600].hex()
        mrservicetd_hex = body[600:648].hex()

    sig_data_len = struct.unpack_from("<I", raw, body_end)[0]
    auth_off = body_end + 4
    auth_end = auth_off + sig_data_len
    if auth_end > len(raw):
        raise ValueError(f"Truncated TDX signature data (declared {sig_data_len}B, only {len(raw)-auth_off}B left)")
    trailing_bytes_len = len(raw) - auth_end

    auth = raw[auth_off:auth_end]
    if len(auth) < 134:
        raise ValueError("TDX auth data too short")

    quote_sig_raw = auth[0:64]
    attest_pub_key_raw = auth[64:128]
    outer_cert_type, outer_cert_size = struct.unpack_from("<HI", auth, 128)
    if outer_cert_type != CERT_DATA_TYPE_QE_REPORT:
        raise ValueError(f"Expected outer cert_data_type=6 (QE Report), got {outer_cert_type}")
    if 134 + outer_cert_size != len(auth):
        raise ValueError(f"Outer QE cert data size mismatch ({134 + outer_cert_size} != {len(auth)})")

    qe_blob = auth[134 : 134 + outer_cert_size]
    if len(qe_blob) < QE_REPORT_LEN + 64 + 2 + 6:
        raise ValueError("QE report certification data too short")

    qe_report_raw = qe_blob[0:QE_REPORT_LEN]
    qe_report_sig_raw = qe_blob[QE_REPORT_LEN : QE_REPORT_LEN + 64]
    qe_auth_len = struct.unpack_from("<H", qe_blob, QE_REPORT_LEN + 64)[0]
    qe_auth_off = QE_REPORT_LEN + 66
    qe_auth_end = qe_auth_off + qe_auth_len
    if qe_auth_end + 6 > len(qe_blob):
        raise ValueError("Truncated QE auth data")
    qe_auth_data = qe_blob[qe_auth_off:qe_auth_end]

    inner_cert_type, inner_cert_size = struct.unpack_from("<HI", qe_blob, qe_auth_end)
    if inner_cert_type != CERT_DATA_TYPE_PCK_CERT_CHAIN:
        raise ValueError(f"Expected inner cert_data_type=5 (PCK Cert Chain), got {inner_cert_type}")
    pem_off = qe_auth_end + 6
    if pem_off + inner_cert_size != len(qe_blob):
        raise ValueError("Inner PCK cert chain size mismatch")
    pck_cert_chain_pem = qe_blob[pem_off : pem_off + inner_cert_size]

    # Parse SGX QE Report fields (384 bytes)
    qe_attrs_lo = struct.unpack_from("<Q", qe_report_raw, 48)[0]
    qe_debug = bool(qe_attrs_lo & 0x02)  # SGX_FLAGS_DEBUG = bit 1
    qe_mrenclave_hex = qe_report_raw[64:96].hex()
    qe_mrsigner_hex = qe_report_raw[128:160].hex()
    qe_isvprodid, qe_isvsvn = struct.unpack_from("<HH", qe_report_raw, 256)
    qe_report_data_hex = qe_report_raw[320:384].hex()

    return IntelTdxQuote(
        version=version,
        att_key_type=att_key_type,
        tee_type=tee_type,
        qe_svn=qe_svn,
        pce_svn=pce_svn,
        qe_vendor_id_hex=qe_vendor_id.hex(),
        body_type=body_type,
        tee_tcb_svn_hex=tee_tcb_svn.hex(),
        tee_tcb_svn2_hex=tee_tcb_svn2_hex,
        mrseam_hex=mrseam.hex(),
        mrsignerseam_hex=mrsignerseam.hex(),
        seamattributes=seamattributes,
        tdattributes=tdattributes,
        debug=bool(tdattributes & (1 << 0)),
        sept_ve_disable=bool(tdattributes & (1 << 28)),
        pks=bool(tdattributes & (1 << 30)),
        kl=bool(tdattributes & (1 << 31)),
        xfam_hex=xfam.hex(),
        mrtd_hex=mrtd.hex(),
        mrconfigid_hex=mrconfigid.hex(),
        mrowner_hex=mrowner.hex(),
        mrownerconfig_hex=mrownerconfig.hex(),
        mrservicetd_hex=mrservicetd_hex,
        rtmr0_hex=rtmr0.hex(),
        rtmr1_hex=rtmr1.hex(),
        rtmr2_hex=rtmr2.hex(),
        rtmr3_hex=rtmr3.hex(),
        report_data_hex=report_data.hex(),
        signed_quote_bytes=signed_quote_bytes,
        quote_sig_raw=quote_sig_raw,
        attest_pub_key_raw=attest_pub_key_raw,
        qe_report_raw=qe_report_raw,
        qe_report_sig_raw=qe_report_sig_raw,
        qe_auth_data=qe_auth_data,
        qe_mrenclave_hex=qe_mrenclave_hex,
        qe_mrsigner_hex=qe_mrsigner_hex,
        qe_isvprodid=qe_isvprodid,
        qe_isvsvn=qe_isvsvn,
        qe_debug=qe_debug,
        qe_report_data_hex=qe_report_data_hex,
        pck_cert_chain_pem=pck_cert_chain_pem,
        trailing_bytes_len=trailing_bytes_len,
    )


def _verify_p256_raw_sig(pub: ec.EllipticCurvePublicKey, message: bytes, sig_raw: bytes) -> None:
    if len(sig_raw) != 64:
        raise ValueError(f"Expected 64-byte P-256 raw signature, got {len(sig_raw)}")
    r = int.from_bytes(sig_raw[:32], "big")
    s = int.from_bytes(sig_raw[32:], "big")
    if not (1 <= r < P256_ORDER and 1 <= s < P256_ORDER):
        raise ValueError("ECDSA P-256 signature scalar out of range")
    der_sig = asym_utils.encode_dss_signature(r, s)
    pub.verify(der_sig, message, ec.ECDSA(hashes.SHA256()))


def _verify_intel_pck_chain(
    pem_bytes: bytes,
    *,
    expected_root_sha256: str = INTEL_SGX_ROOT_CA_SHA256,
    now: Optional[datetime.datetime] = None,
) -> tuple[x509.Certificate, list[str], str]:
    """Strictly verify Intel SGX PCK X.509 certificate chain against pinned Root CA."""
    # Trim trailing NUL padding if present in PCK chain bytes
    clean_pem = pem_bytes.rstrip(b"\x00")
    matches = list(_PEM_BLOCK_RE.finditer(clean_pem))
    if len(matches) < 2 or len(matches) > 4:
        raise ValueError(f"Invalid Intel PCK certificate chain length: {len(matches)}")

    certs: list[x509.Certificate] = []
    seen_fps: set[str] = set()
    for m in matches:
        der = base64.b64decode(re.sub(rb"\s+", b"", m.group(1)), validate=True)
        fp = hashlib.sha256(der).hexdigest()
        if fp in seen_fps:
            raise ValueError("Duplicate certificate in PCK chain")
        seen_fps.add(fp)
        certs.append(x509.load_der_x509_certificate(der))

    check_time = now or datetime.datetime.now(datetime.timezone.utc)
    if check_time.tzinfo is None:
        check_time = check_time.replace(tzinfo=datetime.timezone.utc)

    root = certs[-1]
    root_fp = hashlib.sha256(root.public_bytes(Encoding.DER)).hexdigest()
    if root_fp != expected_root_sha256.lower():
        raise ValueError(f"PCK root CA mismatch: {root_fp} != {expected_root_sha256.lower()}")
    if root.issuer != root.subject:
        raise ValueError("Root CA is not self-issued")

    for i, cert in enumerate(certs):
        is_leaf = i == 0
        is_root = i == len(certs) - 1

        if check_time < cert.not_valid_before_utc or check_time > cert.not_valid_after_utc:
            raise ValueError(f"Cert[{i}] ({cert.subject.rfc4514_string()}) expired or not yet valid")

        pub = cert.public_key()
        if not isinstance(pub, ec.EllipticCurvePublicKey) or not isinstance(pub.curve, ec.SECP256R1):
            raise ValueError(f"Cert[{i}] does not use ECDSA P-256")
        if cert.signature_algorithm_oid != SignatureAlgorithmOID.ECDSA_WITH_SHA256:
            raise ValueError(f"Cert[{i}] uses unexpected signature algorithm {cert.signature_algorithm_oid}")

        for ext in cert.extensions:
            if ext.critical and ext.oid not in ALLOWED_CRITICAL_EXT_OIDS:
                raise ValueError(f"Cert[{i}] has unrecognized critical extension {ext.oid.dotted_string}")

        try:
            bc = cert.extensions.get_extension_for_oid(ExtensionOID.BASIC_CONSTRAINTS).value
        except x509.ExtensionNotFound as exc:
            raise ValueError(f"Cert[{i}] missing BasicConstraints") from exc

        try:
            ku = cert.extensions.get_extension_for_oid(ExtensionOID.KEY_USAGE).value
        except x509.ExtensionNotFound as exc:
            raise ValueError(f"Cert[{i}] missing KeyUsage") from exc

        if is_leaf:
            if bc.ca:
                raise ValueError("PCK leaf certificate has CA=TRUE")
            if not ku.digital_signature or ku.key_cert_sign or ku.crl_sign:
                raise ValueError("PCK leaf certificate has invalid KeyUsage")
            if cert.issuer == cert.subject:
                raise ValueError("PCK leaf certificate cannot be self-signed")
        else:
            if not bc.ca:
                raise ValueError(f"CA Cert[{i}] has CA=FALSE")
            if not ku.key_cert_sign:
                raise ValueError(f"CA Cert[{i}] missing keyCertSign")
            if bc.path_length is not None and (i - 1) > bc.path_length:
                raise ValueError(f"CA Cert[{i}] pathLenConstraint violated")
            if not is_root and cert.issuer == cert.subject:
                raise ValueError(f"Intermediate CA Cert[{i}] cannot be self-signed")

        issuer = cert if is_root else certs[i + 1]
        if cert.issuer != issuer.subject:
            raise ValueError(f"Cert[{i}] issuer does not match Cert[{i+1}] subject")
        issuer_pub = issuer.public_key()
        assert isinstance(issuer_pub, ec.EllipticCurvePublicKey)
        issuer_pub.verify(
            cert.signature,
            cert.tbs_certificate_bytes,
            ec.ECDSA(hashes.SHA256()),
        )

    subjects = [c.subject.rfc4514_string() for c in certs]
    return certs[0], subjects, root_fp


def verify_tdx_quote(
    quote_input: Union[bytes, str],
    *,
    expected_report_data: Optional[Union[bytes, str]] = None,
    expected_mrtd: Optional[str] = None,
    expected_rtmr0: Optional[str] = None,
    expected_rtmr1: Optional[str] = None,
    expected_rtmr2: Optional[str] = None,
    expected_rtmr3: Optional[str] = None,
    expected_fmspc: Optional[str] = None,
    expected_qe_mrsigner: Optional[str] = INTEL_TD_QE_MRSIGNER,
    expected_qe_isvprodid: Optional[int] = INTEL_TD_QE_ISVPRODID,
    min_qe_isvsvn: int = 1,
    allow_debug: bool = False,
    require_sept_ve_disable: bool = False,
    require_zero_mrservicetd: bool = False,
    reject_trailing_bytes: bool = False,
    expected_root_sha256: str = INTEL_SGX_ROOT_CA_SHA256,
    now: Optional[datetime.datetime] = None,
) -> IntelTdxVerificationResult:
    """Verify an Intel TDX DCAP Quote v4 or v5 locally against Intel SGX Root CA and TD QE identity.

    Scope note: offline verification checks quote/QE signatures, Intel TD QE MRSIGNER/ISVProdID,
    PCK X.509 chain to the pinned Intel SGX Root CA, debug/attribute flags, and optional
    measurement/report_data pins. It does NOT perform online Intel PCS TCB status / advisory
    or CRL revocation checks unless supplemented externally.
    """
    checks: dict[str, bool] = {}
    errors: list[str] = []

    try:
        q = parse_tdx_quote(quote_input)
        checks["quote_parsed"] = True
    except Exception as exc:
        return IntelTdxVerificationResult(
            ok=False,
            checks={"quote_parsed": False},
            errors=[f"Parse error: {exc}"],
        )

    # 1. Verify TD & QE debug / attribute flags
    td_debug_ok = (not q.debug) or allow_debug
    checks["td_debug_disabled"] = td_debug_ok
    if not td_debug_ok:
        errors.append("TD_ATTRIBUTES.DEBUG bit is set (debuggable TD rejected)")

    migratable = bool(q.tdattributes & (1 << 29))
    mig_ok = (not migratable) or allow_debug
    checks["td_migratable_disabled"] = mig_ok
    if not mig_ok:
        errors.append("TD_ATTRIBUTES.MIGRATABLE (bit 29) is set (migratable TD rejected)")

    perfmon = bool(q.tdattributes & (1 << 63))
    perfmon_ok = (not perfmon) or allow_debug
    checks["td_perfmon_disabled"] = perfmon_ok
    if not perfmon_ok:
        errors.append("TD_ATTRIBUTES.PERFMON (bit 63) is set")

    if require_sept_ve_disable:
        sept_ok = q.sept_ve_disable or allow_debug
        checks["sept_ve_disable_set"] = sept_ok
        if not sept_ok:
            errors.append("TD_ATTRIBUTES.SEPT_VE_DISABLE (bit 28) is not set")

    seam_ok = q.seamattributes == 0
    checks["seam_attributes_zero"] = seam_ok
    if not seam_ok:
        errors.append(f"Nonzero SEAMATTRIBUTES: 0x{q.seamattributes:016x}")

    mrsignerseam_ok = q.mrsignerseam_hex == ("00" * 48)
    checks["mrsignerseam_zero"] = mrsignerseam_ok
    if not mrsignerseam_ok:
        errors.append(f"Nonzero MRSIGNERSEAM: {q.mrsignerseam_hex[:16]}...")

    if require_zero_mrservicetd and q.mrservicetd_hex is not None:
        servtd_ok = q.mrservicetd_hex == ("00" * 48)
        checks["mrservicetd_zero"] = servtd_ok
        if not servtd_ok:
            errors.append(f"Nonzero MRSERVICETD (service/migratable TD): {q.mrservicetd_hex[:16]}...")

    if reject_trailing_bytes:
        trailing_ok = q.trailing_bytes_len == 0
        checks["no_trailing_bytes"] = trailing_ok
        if not trailing_ok:
            errors.append(f"Unexpected trailing bytes after TDX quote: {q.trailing_bytes_len} bytes")

    qe_debug_ok = not q.qe_debug
    checks["qe_debug_disabled"] = qe_debug_ok
    if not qe_debug_ok:
        errors.append("QE Report SGX_FLAGS_DEBUG bit is set")

    if expected_qe_mrsigner is not None:
        qe_ms_ok = q.qe_mrsigner_hex.lower() == expected_qe_mrsigner.lower().removeprefix("0x")
        checks["qe_mrsigner_matches"] = qe_ms_ok
        if not qe_ms_ok:
            errors.append(
                f"QE Report MRSIGNER mismatch: {q.qe_mrsigner_hex} != {expected_qe_mrsigner}"
            )

    if expected_qe_isvprodid is not None:
        qe_prod_ok = q.qe_isvprodid == expected_qe_isvprodid
        checks["qe_isvprodid_matches"] = qe_prod_ok
        if not qe_prod_ok:
            errors.append(
                f"QE Report ISVProdID mismatch: {q.qe_isvprodid} != {expected_qe_isvprodid}"
            )

    qe_svn_ok = q.qe_isvsvn >= min_qe_isvsvn
    checks["qe_isvsvn_valid"] = qe_svn_ok
    if not qe_svn_ok:
        errors.append(f"QE Report ISVSVN too low: {q.qe_isvsvn} < {min_qe_isvsvn}")

    # 2. Verify hardware ECDSA-P256-SHA256 quote signature using attest_pub_key
    try:
        attest_pub = ec.EllipticCurvePublicKey.from_encoded_point(
            ec.SECP256R1(), b"\x04" + q.attest_pub_key_raw
        )
        _verify_p256_raw_sig(attest_pub, q.signed_quote_bytes, q.quote_sig_raw)
        checks["quote_signature_valid"] = True
    except Exception as exc:
        checks["quote_signature_valid"] = False
        errors.append(f"Quote ECDSA-P256 signature failed: {exc}")

    # 3. Verify QE Report binding: SHA-256(attest_pub_key || qe_auth_data) == qe_report.reportdata[0:32]
    expected_qe_rd = hashlib.sha256(q.attest_pub_key_raw + q.qe_auth_data).digest()
    qe_rd_raw = bytes.fromhex(q.qe_report_data_hex)
    qe_bind_ok = (qe_rd_raw[:32] == expected_qe_rd) and (qe_rd_raw[32:64] == b"\x00" * 32)
    checks["qe_report_data_bound"] = qe_bind_ok
    if not qe_bind_ok:
        errors.append("QE Report REPORT_DATA does not match SHA-256(attest_pub_key || qe_auth_data)")

    # 4. Verify X.509 PCK certificate chain -> pinned Intel SGX Root CA
    leaf_cert: Optional[x509.Certificate] = None
    subjects: list[str] = []
    root_fp = ""
    pck_ext: Optional[IntelSgxPckExtensions] = None
    try:
        leaf_cert, subjects, root_fp = _verify_intel_pck_chain(
            q.pck_cert_chain_pem,
            expected_root_sha256=expected_root_sha256,
            now=now,
        )
        checks["pck_chain_valid"] = True
        checks["intel_root_pinned"] = True
    except Exception as exc:
        checks["pck_chain_valid"] = False
        checks["intel_root_pinned"] = False
        errors.append(f"Intel PCK certificate chain verification failed: {exc}")

    # 5. Verify QE Report ECDSA-P256-SHA256 signature under PCK leaf certificate
    if leaf_cert is not None:
        try:
            leaf_pub = leaf_cert.public_key()
            assert isinstance(leaf_pub, ec.EllipticCurvePublicKey)
            _verify_p256_raw_sig(leaf_pub, q.qe_report_raw, q.qe_report_sig_raw)
            checks["qe_report_signature_valid"] = True
        except Exception as exc:
            checks["qe_report_signature_valid"] = False
            errors.append(f"QE Report signature verification failed: {exc}")

        try:
            pck_ext = parse_sgx_pck_extensions(leaf_cert)
            checks["sgx_extensions_parsed"] = True
        except Exception as exc:
            checks["sgx_extensions_parsed"] = False
            errors.append(f"SGX PCK extension parse failed: {exc}")
    else:
        checks["qe_report_signature_valid"] = False
        checks["sgx_extensions_parsed"] = False

    # 6. Optional measurement / report_data / FMSPC pins
    if expected_report_data is not None:
        exp_rd = (
            bytes.fromhex(expected_report_data.removeprefix("0x"))
            if isinstance(expected_report_data, str)
            else bytes(expected_report_data)
        )
        actual_rd = bytes.fromhex(q.report_data_hex)
        if len(exp_rd) == 64:
            rd_ok = actual_rd == exp_rd
        elif len(exp_rd) == 32:
            rd_ok = actual_rd[:32] == exp_rd
        else:
            rd_ok = False
        checks["report_data_matches"] = rd_ok
        if not rd_ok:
            errors.append("TD REPORT_DATA mismatch")

    for label, actual, expected in (
        ("mrtd", q.mrtd_hex, expected_mrtd),
        ("rtmr0", q.rtmr0_hex, expected_rtmr0),
        ("rtmr1", q.rtmr1_hex, expected_rtmr1),
        ("rtmr2", q.rtmr2_hex, expected_rtmr2),
        ("rtmr3", q.rtmr3_hex, expected_rtmr3),
    ):
        if expected is not None:
            m_ok = actual.lower() == expected.lower().removeprefix("0x")
            checks[f"{label}_matches"] = m_ok
            if not m_ok:
                errors.append(f"{label.upper()} mismatch: {actual} != {expected}")

    if expected_fmspc is not None:
        fm_ok = pck_ext is not None and pck_ext.fmspc_hex.lower() == expected_fmspc.lower().removeprefix("0x")
        checks["fmspc_matches"] = fm_ok
        if not fm_ok:
            errors.append("FMSPC mismatch")

    return IntelTdxVerificationResult(
        ok=len(errors) == 0 and all(checks.values()),
        quote=q,
        pck_extensions=pck_ext,
        cert_chain_subjects=subjects,
        root_ca_sha256=root_fp,
        checks=checks,
        errors=errors,
    )


def replay_dstack_rtmrs(
    event_log: Union[str, Sequence[dict]],
    quote: IntelTdxQuote,
) -> dict[int, bool]:
    """Replay Intel TDX SHA-384 RTMR0..3 registers from a dstack/TDX event log.

    For `imr == 3` events carrying an `"event"` name, always recomputes the digest as
    `SHA-384(event_type_le32 || ":" || event || ":" || event_payload)` (rejecting any mismatched
    claimed `"digest"` field) so forged event payloads cannot pass replay.
    """
    import json as _json

    try:
        events = _json.loads(event_log) if isinstance(event_log, str) else list(event_log or [])
    except Exception:
        return {0: False, 1: False, 2: False, 3: False}
    regs = {i: b"\x00" * 48 for i in range(4)}
    for ev in events:
        if not isinstance(ev, dict):
            continue
        imr = ev.get("imr")
        if imr not in regs:
            continue
        digest_hex = str(ev.get("digest") or "")
        if imr == 3 and "event" in ev:
            try:
                ev_type = struct.pack("<I", int(ev.get("event_type", 0)))
                ev_name = str(ev["event"]).encode("utf-8")
                ev_payload = bytes.fromhex(str(ev.get("event_payload") or ""))
            except Exception:
                return {0: False, 1: False, 2: False, 3: False}
            d = hashlib.sha384(ev_type + b":" + ev_name + b":" + ev_payload).digest()
            if digest_hex and d.hex() != digest_hex.lower():
                return {0: False, 1: False, 2: False, 3: False}
        elif len(digest_hex) == 96:
            try:
                d = bytes.fromhex(digest_hex)
            except ValueError:
                return {0: False, 1: False, 2: False, 3: False}
        else:
            continue
        regs[imr] = hashlib.sha384(regs[imr] + d).digest()
    expected = {
        0: quote.rtmr0_hex,
        1: quote.rtmr1_hex,
        2: quote.rtmr2_hex,
        3: quote.rtmr3_hex,
    }
    return {i: regs[i].hex() == expected[i] for i in range(4)}


def verify_dstack_compose_hash(
    info: Union[str, dict],
    *,
    event_log: Optional[Union[str, Sequence[dict]]] = None,
    quote: Optional[IntelTdxQuote] = None,
) -> Optional[bool]:
    """Verify `sha256(tcb_info.app_compose) == info.compose_hash`.

    When `event_log` and `quote` are also supplied, additionally verifies that `compose_hash`
    appears in an `imr == 3` `compose-hash` event whose full log replays cleanly to `quote.rtmr3`.
    """
    import json as _json

    try:
        obj = _json.loads(info) if isinstance(info, str) else info
    except Exception:
        return False
    if not isinstance(obj, dict):
        return None
    expected = obj.get("compose_hash")
    tcb = obj.get("tcb_info")
    if isinstance(tcb, str):
        try:
            tcb = _json.loads(tcb)
        except Exception:
            return False
    if not expected or not isinstance(tcb, dict) or not isinstance(tcb.get("app_compose"), str):
        return None
    exp_norm = str(expected).lower().removeprefix("0x")
    actual = hashlib.sha256(tcb["app_compose"].encode("utf-8")).hexdigest()
    if actual.lower() != exp_norm:
        return False
    if event_log is not None and quote is not None:
        rtmrs = replay_dstack_rtmrs(event_log, quote)
        if not rtmrs.get(3, False):
            return False
        try:
            events = _json.loads(event_log) if isinstance(event_log, str) else list(event_log or [])
        except Exception:
            return False
        found = any(
            isinstance(ev, dict)
            and ev.get("imr") == 3
            and ev.get("event") == "compose-hash"
            and str(ev.get("event_payload") or "").lower() == exp_norm
            for ev in events
        )
        if not found:
            return False
    return True
