"""Zero-dependency reproducible enclave measurement calculators & manifest verifier.

Closes the final trust gap in Confidential AI: hardware attestation proves *some*
image booted inside genuine AMD SEV-SNP, Intel TDX, or AWS Nitro silicon, while
reproducible launch measurements prove *which exact open-source commit, kernel,
engine flags, and model weights* produced that hardware digest.

Implements exact spec-compliant SHA-384 measurement algorithms using only the
Python standard library:

  1. AMD SEV-SNP ``LAUNCH_DIGEST`` (AMD SEV-SNP Firmware ABI Spec Section 7.3,
     112-byte ``PAGE_INFO`` chained SHA-384 over 4 KiB guest pages).
  2. Intel TDX ``MRTD`` (Intel TDX Module v1.5 Spec ``TDH.MEM.PAGE.ADD`` +
     ``TDH.MR.EXTEND`` 256-byte chunks) and ``RTMR`` event-log replay
     (``SHA384(rtmr || SHA384(event))`` for ``RTMR0..3``).
  3. AWS Nitro Enclaves ``PCR0 / PCR1 / PCR2`` SHA-384 extend chain.
  4. Deterministic ``dm-verity``-style 4 KiB SHA-256 Merkle root over weights /
     rootfs images and ``llmverify-enclave-manifest-v1`` schema validation.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

PAGE_SIZE = 4096
ZERO_DIGEST_48 = bytes(48)

# AMD SEV-SNP Firmware ABI Spec Table 68: PAGE_TYPE values
SNP_PAGE_TYPE_NORMAL = 0x01
SNP_PAGE_TYPE_VMSA = 0x02
SNP_PAGE_TYPE_ZERO = 0x03
SNP_PAGE_TYPE_UNMEASURED = 0x04
SNP_PAGE_TYPE_SECRETS = 0x05
SNP_PAGE_TYPE_CPUID = 0x06

SNP_PAGE_INFO_LEN = 0x0070  # 112 bytes

MANIFEST_SCHEMA = "llmverify-enclave-manifest-v1"


def _norm_hex(value: Optional[str], expected_bytes: Optional[int] = None, label: str = "hex") -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip().lower().removeprefix("0x")
    if not s:
        return None
    try:
        raw = bytes.fromhex(s)
    except ValueError as exc:
        raise ValueError(f"invalid {label} hex string: {value!r}") from exc
    if expected_bytes is not None and len(raw) != expected_bytes:
        raise ValueError(f"{label} must be {expected_bytes} bytes ({expected_bytes * 2} hex chars), got {len(raw)} bytes")
    return raw.hex()


# ---------------------------------------------------------------------------
# 1. AMD SEV-SNP LAUNCH_DIGEST (AMD SEV-SNP ABI Spec Section 7.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SnpPage:
    """One 4 KiB guest physical page fed into AMD SEV-SNP SNP_LAUNCH_UPDATE."""

    gpa: int
    page_type: int = SNP_PAGE_TYPE_NORMAL
    data: bytes = b""
    imi_page: int = 0
    vmpl3_perms: int = 0
    vmpl2_perms: int = 0
    vmpl1_perms: int = 0


def snp_page_info_bytes(
    digest_cur: bytes,
    gpa: int,
    page_type: int,
    page_data: Optional[bytes] = None,
    *,
    imi_page: int = 0,
    vmpl3_perms: int = 0,
    vmpl2_perms: int = 0,
    vmpl1_perms: int = 0,
) -> bytes:
    """Build the exact 112-byte AMD SEV-SNP ``PAGE_INFO`` structure (Section 7.3)."""
    if len(digest_cur) != 48:
        raise ValueError(f"digest_cur must be 48 bytes, got {len(digest_cur)}")
    if gpa < 0 or (gpa % PAGE_SIZE) != 0:
        raise ValueError(f"gpa must be non-negative and 4096-byte aligned, got {hex(gpa)}")
    if page_type not in (
        SNP_PAGE_TYPE_NORMAL,
        SNP_PAGE_TYPE_VMSA,
        SNP_PAGE_TYPE_ZERO,
        SNP_PAGE_TYPE_UNMEASURED,
        SNP_PAGE_TYPE_SECRETS,
        SNP_PAGE_TYPE_CPUID,
    ):
        raise ValueError(f"unsupported SEV-SNP page_type: {page_type:#x}")

    if page_type in (SNP_PAGE_TYPE_NORMAL, SNP_PAGE_TYPE_VMSA):
        buf = page_data if page_data is not None else b""
        if len(buf) > PAGE_SIZE:
            raise ValueError(f"page_data exceeds {PAGE_SIZE} bytes: {len(buf)}")
        if len(buf) < PAGE_SIZE:
            buf = buf + bytes(PAGE_SIZE - len(buf))
        contents = hashlib.sha384(buf).digest()
    else:
        contents = ZERO_DIGEST_48

    header = struct.pack(
        "<HBBBBBB Q",
        SNP_PAGE_INFO_LEN,
        page_type & 0xFF,
        imi_page & 0x01,
        vmpl3_perms & 0xFF,
        vmpl2_perms & 0xFF,
        vmpl1_perms & 0xFF,
        0,  # reserved
        gpa,
    )
    info = digest_cur + contents + header
    assert len(info) == SNP_PAGE_INFO_LEN
    return info


def compute_snp_launch_digest(pages: Iterable[SnpPage], initial_digest: bytes = ZERO_DIGEST_48) -> bytes:
    """Compute the 48-byte AMD SEV-SNP ``LAUNCH_DIGEST`` across an ordered sequence of pages."""
    digest = initial_digest
    for page in pages:
        info = snp_page_info_bytes(
            digest,
            page.gpa,
            page.page_type,
            page.data,
            imi_page=page.imi_page,
            vmpl3_perms=page.vmpl3_perms,
            vmpl2_perms=page.vmpl2_perms,
            vmpl1_perms=page.vmpl1_perms,
        )
        digest = hashlib.sha384(info).digest()
    return digest


def compute_snp_image_launch_digest(
    firmware_bytes: bytes,
    *,
    base_gpa: int = 0xFFC00000,
    extra_pages: Sequence[SnpPage] = (),
) -> bytes:
    """Measure a contiguous firmware/OVMF image loaded at ``base_gpa`` plus optional VMSA/meta pages."""
    if not firmware_bytes:
        raise ValueError("firmware_bytes must be non-empty")
    padded_len = ((len(firmware_bytes) + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    buf = firmware_bytes + bytes(padded_len - len(firmware_bytes))
    pages: list[SnpPage] = [
        SnpPage(gpa=base_gpa + off, page_type=SNP_PAGE_TYPE_NORMAL, data=buf[off : off + PAGE_SIZE])
        for off in range(0, padded_len, PAGE_SIZE)
    ]
    pages.extend(extra_pages)
    return compute_snp_launch_digest(pages)


# ---------------------------------------------------------------------------
# 2. Intel TDX MRTD & RTMR (Intel TDX Module v1.5 ABI Spec)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TdxSection:
    """Contiguous TDVF firmware region measured into Intel TDX ``MRTD``."""

    gpa: int
    data: bytes
    extend: bool = True  # True -> MEM.PAGE.ADD + 16x MR.EXTEND; False -> MEM.PAGE.ADD only


def compute_tdx_mrtd(sections: Iterable[TdxSection]) -> bytes:
    """Compute the 48-byte Intel TDX ``MRTD`` build-time measurement per Intel TDX Module Spec.

    For every 4 KiB page in each section:
      1. Feed 128-byte ``MEM.PAGE.ADD`` descriptor (tag + GPA at offset 16) into running SHA-384.
      2. If ``section.extend`` is True, feed 16 x (128-byte ``MR.EXTEND`` descriptor + 256-byte chunk).
    """
    h = hashlib.sha384()
    add_prefix = b"MEM.PAGE.ADD" + bytes(4)  # 16 bytes
    ext_prefix = b"MR.EXTEND" + bytes(7)  # 16 bytes
    zero_104 = bytes(104)

    for sec in sections:
        if sec.gpa < 0 or (sec.gpa % PAGE_SIZE) != 0:
            raise ValueError(f"TDX section GPA must be 4096-byte aligned, got {hex(sec.gpa)}")
        if not sec.data:
            continue
        padded_len = ((len(sec.data) + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        buf = sec.data + bytes(padded_len - len(sec.data))
        for page_off in range(0, padded_len, PAGE_SIZE):
            page_gpa = sec.gpa + page_off
            h.update(add_prefix + struct.pack("<Q", page_gpa) + zero_104)
            if sec.extend:
                for chunk_off in range(0, PAGE_SIZE, 256):
                    h.update(ext_prefix + struct.pack("<Q", page_gpa + chunk_off) + zero_104)
                    h.update(buf[page_off + chunk_off : page_off + chunk_off + 256])
    return h.digest()


def extend_sha384_register(current: bytes, event_or_digest: bytes, *, prehashed: bool = False) -> bytes:
    """Extend a 48-byte SHA-384 register (Intel TDX ``RTMR`` or AWS Nitro ``PCR``).

    ``new = SHA384(current || (digest if prehashed else SHA384(event)))``.
    """
    if len(current) != 48:
        raise ValueError(f"register must be 48 bytes, got {len(current)}")
    if prehashed:
        if len(event_or_digest) != 48:
            raise ValueError(f"prehashed event digest must be 48 bytes, got {len(event_or_digest)}")
        ev_digest = event_or_digest
    else:
        ev_digest = hashlib.sha384(event_or_digest).digest()
    return hashlib.sha384(current + ev_digest).digest()


def replay_rtmr(
    events: Iterable[Union[bytes, str, Mapping[str, Any]]],
    *,
    initial: bytes = ZERO_DIGEST_48,
) -> bytes:
    """Replay an ordered list of Intel TDX RTMR events (raw bytes, strings, or CCEL dicts).

    Dict entries accept either:
      - ``{"digest_hex": "<96-hex-char SHA-384>"}`` (pre-hashed event digest), or
      - ``{"event": "<utf-8 string>"}`` / ``{"data_hex": "<hex>"}`` (hashed via SHA-384 first), or
      - ``{"name": "...", "value": "..."}`` (canonical ``name:value`` UTF-8 bytes hashed via SHA-384).
    """
    reg = initial
    for item in events:
        if isinstance(item, (bytes, bytearray)):
            reg = extend_sha384_register(reg, bytes(item), prehashed=False)
        elif isinstance(item, str):
            reg = extend_sha384_register(reg, item.encode("utf-8"), prehashed=False)
        elif isinstance(item, Mapping):
            if "digest_hex" in item:
                raw_d = bytes.fromhex(str(item["digest_hex"]).strip().removeprefix("0x"))
                reg = extend_sha384_register(reg, raw_d, prehashed=True)
            elif "data_hex" in item:
                raw_b = bytes.fromhex(str(item["data_hex"]).strip().removeprefix("0x"))
                reg = extend_sha384_register(reg, raw_b, prehashed=False)
            elif "event" in item:
                reg = extend_sha384_register(reg, str(item["event"]).encode("utf-8"), prehashed=False)
            elif "name" in item and "value" in item:
                payload = f"{item['name']}:{item['value']}".encode("utf-8")
                reg = extend_sha384_register(reg, payload, prehashed=False)
            else:
                raise ValueError(f"unrecognized RTMR event dict: {dict(item)!r}")
        else:
            raise TypeError(f"unsupported RTMR event type: {type(item).__name__}")
    return reg


# ---------------------------------------------------------------------------
# 3. AWS Nitro Enclaves PCR0 / PCR1 / PCR2 SHA-384 Extender
# ---------------------------------------------------------------------------


def compute_nitro_pcr(sections: Iterable[bytes], *, initial: bytes = ZERO_DIGEST_48) -> bytes:
    """Compute an AWS Nitro Enclaves 48-byte SHA-384 PCR over ordered image/EIF sections.

    Matches the Nitro EIF PCR extension chain: starting from 48 zero bytes, each
    section's SHA-384 digest is extended into the accumulator via
    ``PCR_next = SHA384(PCR_cur || SHA384(section))``.
    """
    pcr = initial
    for sec in sections:
        pcr = extend_sha384_register(pcr, bytes(sec), prehashed=False)
    return pcr


def compute_nitro_eif_pcrs(
    kernel: bytes,
    ramdisks: Sequence[bytes],
    *,
    cmdline: bytes = b"",
    metadata: bytes = b"",
) -> dict[int, str]:
    """Compute deterministic Nitro EIF ``PCR0`` (full image), ``PCR1`` (kernel+boot), ``PCR2`` (app)."""
    # Nitro EIF PCR definitions:
    #   PCR1: kernel + boot/cmdline
    #   PCR2: application ramdisk(s) (first ramdisk is Linux initrd; subsequent are app layers)
    #   PCR0: full EIF (kernel + cmdline + all ramdisks + optional metadata)
    boot_sections = [kernel] + ([cmdline] if cmdline else [])
    app_sections = list(ramdisks)
    all_sections = boot_sections + app_sections + ([metadata] if metadata else [])
    return {
        0: compute_nitro_pcr(all_sections).hex(),
        1: compute_nitro_pcr(boot_sections).hex(),
        2: compute_nitro_pcr(app_sections).hex() if app_sections else ZERO_DIGEST_48.hex(),
    }


# ---------------------------------------------------------------------------
# 4. Deterministic dm-verity-style File Merkle Root & Enclave Manifest v1
# ---------------------------------------------------------------------------


def compute_file_merkle_root(
    path_or_bytes: Union[str, Path, bytes, bytearray],
    *,
    block_size: int = PAGE_SIZE,
    salt: bytes = b"",
) -> tuple[str, str, int]:
    """Compute ``(merkle_root_hex, file_sha256_hex, total_bytes)`` over fixed 4 KiB blocks.

    Uses domain-separated SHA-256 leaf (``0x00 || salt || block``) and internal
    nodes (``0x01 || left || right``) so weights or rootfs images can be pinned
    in an enclave manifest and verified block-by-block like ``dm-verity``.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    file_hasher = hashlib.sha256()
    leaves: list[bytes] = []
    total = 0

    if isinstance(path_or_bytes, (bytes, bytearray)):
        raw = bytes(path_or_bytes)
        file_hasher.update(raw)
        total = len(raw)
        for off in range(0, len(raw), block_size):
            blk = raw[off : off + block_size]
            leaves.append(hashlib.sha256(b"\x00" + salt + blk).digest())
    else:
        with open(path_or_bytes, "rb") as f:
            while True:
                blk = f.read(block_size)
                if not blk:
                    break
                file_hasher.update(blk)
                total += len(blk)
                leaves.append(hashlib.sha256(b"\x00" + salt + blk).digest())

    if not leaves:
        leaves.append(hashlib.sha256(b"\x00" + salt).digest())

    level = leaves
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            nxt.append(hashlib.sha256(b"\x01" + left + right).digest())
        level = nxt

    return level[0].hex(), file_hasher.hexdigest(), total


@dataclass
class EnclaveManifest:
    """Reproducible Confidential AI enclave build manifest (``llmverify-enclave-manifest-v1``)."""

    silicon: str  # "intel_tdx" | "amd_sev_snp" | "aws_nitro"
    expected_mrtd: Optional[str] = None
    expected_rtmr3: Optional[str] = None
    expected_measurement: Optional[str] = None  # AMD SEV-SNP LAUNCH_DIGEST (48B)
    expected_pcr0: Optional[str] = None
    expected_pcrs: dict[int, str] = field(default_factory=dict)
    weights_sha256: Optional[str] = None
    weights_merkle_root: Optional[str] = None
    privacy_policy_sha256: Optional[str] = None
    source_repo: str = ""
    git_commit: str = ""
    build_command: str = ""
    rtmr_events: list[dict[str, Any]] = field(default_factory=list)
    schema: str = MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        self.silicon = str(self.silicon).strip().lower()
        if self.silicon not in ("intel_tdx", "amd_sev_snp", "aws_nitro"):
            raise ValueError(f"unsupported silicon in manifest: {self.silicon!r}")
        self.expected_mrtd = _norm_hex(self.expected_mrtd, 48, "expected_mrtd")
        self.expected_rtmr3 = _norm_hex(self.expected_rtmr3, 48, "expected_rtmr3")
        self.expected_measurement = _norm_hex(self.expected_measurement, 48, "expected_measurement")
        self.expected_pcr0 = _norm_hex(self.expected_pcr0, 48, "expected_pcr0")
        norm_pcrs: dict[int, str] = {}
        for k, v in (self.expected_pcrs or {}).items():
            idx = int(k)
            val = _norm_hex(v, 48, f"expected_pcrs[{idx}]")
            if val:
                norm_pcrs[idx] = val
        if self.expected_pcr0 and 0 not in norm_pcrs:
            norm_pcrs[0] = self.expected_pcr0
        elif 0 in norm_pcrs and not self.expected_pcr0:
            self.expected_pcr0 = norm_pcrs[0]
        self.expected_pcrs = norm_pcrs
        self.weights_sha256 = _norm_hex(self.weights_sha256, 32, "weights_sha256")
        self.weights_merkle_root = _norm_hex(self.weights_merkle_root, 32, "weights_merkle_root")
        self.privacy_policy_sha256 = _norm_hex(self.privacy_policy_sha256, 32, "privacy_policy_sha256")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": self.schema,
            "silicon": self.silicon,
        }
        if self.expected_mrtd:
            out["expected_mrtd"] = self.expected_mrtd
        if self.expected_rtmr3:
            out["expected_rtmr3"] = self.expected_rtmr3
        if self.expected_measurement:
            out["expected_measurement"] = self.expected_measurement
        if self.expected_pcr0:
            out["expected_pcr0"] = self.expected_pcr0
        if self.expected_pcrs:
            out["expected_pcrs"] = {str(k): v for k, v in sorted(self.expected_pcrs.items())}
        if self.weights_sha256:
            out["weights_sha256"] = self.weights_sha256
        if self.weights_merkle_root:
            out["weights_merkle_root"] = self.weights_merkle_root
        if self.privacy_policy_sha256:
            out["privacy_policy_sha256"] = self.privacy_policy_sha256
        if self.source_repo:
            out["source_repo"] = self.source_repo
        if self.git_commit:
            out["git_commit"] = self.git_commit
        if self.build_command:
            out["build_command"] = self.build_command
        if self.rtmr_events:
            out["rtmr_events"] = list(self.rtmr_events)
        return out

    def manifest_sha256(self) -> str:
        canon = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canon).hexdigest()

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EnclaveManifest":
        schema = str(d.get("schema") or MANIFEST_SCHEMA)
        if schema != MANIFEST_SCHEMA:
            raise ValueError(f"unsupported enclave manifest schema: {schema!r} (expected {MANIFEST_SCHEMA!r})")
        return cls(
            silicon=str(d["silicon"]),
            expected_mrtd=d.get("expected_mrtd"),
            expected_rtmr3=d.get("expected_rtmr3"),
            expected_measurement=d.get("expected_measurement"),
            expected_pcr0=d.get("expected_pcr0"),
            expected_pcrs={int(k): str(v) for k, v in (d.get("expected_pcrs") or {}).items()},
            weights_sha256=d.get("weights_sha256"),
            weights_merkle_root=d.get("weights_merkle_root"),
            privacy_policy_sha256=d.get("privacy_policy_sha256"),
            source_repo=str(d.get("source_repo") or ""),
            git_commit=str(d.get("git_commit") or ""),
            build_command=str(d.get("build_command") or ""),
            rtmr_events=list(d.get("rtmr_events") or []),
            schema=schema,
        )

    @classmethod
    def load(cls, source: Union["EnclaveManifest", Mapping[str, Any], str, Path]) -> "EnclaveManifest":
        if isinstance(source, cls):
            return source
        if isinstance(source, Mapping):
            return cls.from_dict(source)
        p = Path(source)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


def verify_manifest_consistency(manifest: EnclaveManifest) -> list[str]:
    """Check internal consistency of a manifest (e.g. replaying ``rtmr_events`` against ``expected_rtmr3``)."""
    errors: list[str] = []
    if manifest.silicon == "intel_tdx":
        if not manifest.expected_mrtd and not manifest.expected_rtmr3:
            errors.append("intel_tdx manifest pins neither expected_mrtd nor expected_rtmr3")
        if manifest.rtmr_events and manifest.expected_rtmr3:
            replayed = replay_rtmr(manifest.rtmr_events).hex()
            if replayed != manifest.expected_rtmr3:
                errors.append(
                    f"manifest rtmr_events replay ({replayed[:16]}...) != expected_rtmr3 ({manifest.expected_rtmr3[:16]}...)"
                )
    elif manifest.silicon == "amd_sev_snp":
        if not manifest.expected_measurement:
            errors.append("amd_sev_snp manifest missing expected_measurement (LAUNCH_DIGEST)")
    elif manifest.silicon == "aws_nitro":
        if not manifest.expected_pcrs:
            errors.append("aws_nitro manifest missing expected_pcr0 / expected_pcrs")
    return errors
