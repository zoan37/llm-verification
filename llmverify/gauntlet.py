"""The 42-Vector TEE Verifier Gauntlet (All 4 Silicon Roots + Cross-Root & Privacy Gates).

Encodes the real-world cryptographic, cross-root splice, replay, manifest-pinning,
& silent log-leak verification failures discovered across our 21 commercial + 2 Big Tech
confidential-AI audits into a repeatable 42-vector test suite spanning:
  1. Intel TDX DCAP v4 & v5 (TDX 1.5)
  2. AWS Nitro Enclaves CBOR/COSE_Sign1 P-384
  3. NVIDIA Hopper GH100 & Blackwell GB110 SPDM 1.1 + XML-DSig RIMs
  4. AMD SEV-SNP (VCEK/ASK/ARK chain, DEBUG, MIGRATE_MA, SMT, VMPL)
  5. Cross-Root CPU<->GPU Splice, Fresh-Nonce Replay, E2EE Key Binding & 4-Engine Privacy Gates

Each vector specifies whether a sound, fail-closed verifier MUST accept
(`expect_ok=True`) or MUST reject (`expect_ok=False`), along with the real-world
audit failure mode it tests.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils as asym_utils
from cryptography.hazmat.primitives.serialization import Encoding
from cryptography.x509.oid import NameOID

from llmverify.gpu_attest import verify_nvidia_gpu_attestation, verify_nvidia_rim_xml
from llmverify.nitro_attest import (
    COSE_ALG_ES384,
    ZERO_PCR_48,
    _encode_cbor_head,
    encode_cose_sig_structure,
    verify_nitro_attestation,
)
from llmverify.tdx_attest import verify_tdx_quote
from llmverify.tee import parse_sev_snp_report, verify_attestation_document


@dataclass
class GauntletVectorResult:
    vector_id: str
    silicon: str
    title: str
    inspired_by: str
    expect_ok: bool
    actual_ok: bool
    passed: bool
    detail: str = ""


@dataclass
class GauntletReport:
    results: list[GauntletVectorResult] = field(default_factory=list)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def total_count(self) -> int:
        return len(self.results)

    @property
    def ok(self) -> bool:
        return self.total_count > 0 and self.passed_count == self.total_count

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "passed": self.passed_count,
            "total": self.total_count,
            "results": [
                {
                    "vector_id": r.vector_id,
                    "silicon": r.silicon,
                    "title": r.title,
                    "inspired_by": r.inspired_by,
                    "expect_ok": r.expect_ok,
                    "actual_ok": r.actual_ok,
                    "passed": r.passed,
                    "detail": r.detail,
                }
                for r in self.results
            ],
        }

    def summary(self) -> str:
        lines = [f"TEE Verifier Gauntlet: {self.passed_count}/{self.total_count} vectors passed"]
        for r in self.results:
            mark = "PASS" if r.passed else "FAIL"
            exp = "ACCEPT" if r.expect_ok else "REJECT"
            lines.append(f"  [{mark}] {r.vector_id} ({r.silicon}, expect {exp}): {r.title} [{r.inspired_by}]")
        return "\n".join(lines)


def _cbor_enc(val) -> bytes:
    if val is None:
        return b"\xf6"
    if isinstance(val, bool):
        return b"\xf5" if val else b"\xf4"
    if isinstance(val, int):
        return _encode_cbor_head(0, val) if val >= 0 else _encode_cbor_head(1, -1 - val)
    if isinstance(val, bytes):
        return _encode_cbor_head(2, len(val)) + val
    if isinstance(val, str):
        b = val.encode("utf-8")
        return _encode_cbor_head(3, len(b)) + b
    if isinstance(val, list):
        return _encode_cbor_head(4, len(val)) + b"".join(_cbor_enc(x) for x in val)
    if isinstance(val, dict):
        return _encode_cbor_head(5, len(val)) + b"".join(_cbor_enc(k) + _cbor_enc(v) for k, v in val.items())
    raise TypeError(type(val))


def _synth_nitro(
    *,
    pcr0: bytes = b"\x11" * 48,
    timestamp_ms: int = 1_796_160_000_000,
    inter_ca: bool = True,
    root_path_len: Optional[int] = None,
    unknown_crit_ext: bool = False,
) -> tuple[bytes, str]:
    now = datetime.datetime.fromtimestamp(timestamp_ms / 1000.0, tz=datetime.timezone.utc)
    nb, na = now - datetime.timedelta(hours=1), now + datetime.timedelta(hours=2)
    rk, ik, lk = (
        ec.generate_private_key(ec.SECP384R1()),
        ec.generate_private_key(ec.SECP384R1()),
        ec.generate_private_key(ec.SECP384R1()),
    )
    rn = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "gauntlet-root")])
    inm = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "gauntlet-inter")])
    ln = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "gauntlet-leaf")])

    rc = (
        x509.CertificateBuilder()
        .subject_name(rn).issuer_name(rn).public_key(rk.public_key()).serial_number(1)
        .not_valid_before(nb).not_valid_after(na)
        .add_extension(x509.BasicConstraints(ca=True, path_length=root_path_len), critical=True)
        .add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), critical=True)
        .sign(rk, hashes.SHA384())
    )
    ib = (
        x509.CertificateBuilder()
        .subject_name(inm).issuer_name(rn).public_key(ik.public_key()).serial_number(2)
        .not_valid_before(nb).not_valid_after(na)
        .add_extension(x509.BasicConstraints(ca=inter_ca, path_length=0 if inter_ca else None), critical=True)
        .add_extension(x509.KeyUsage(True, False, False, False, False, True, False, False, False), critical=True)
    )
    if unknown_crit_ext:
        ib = ib.add_extension(
            x509.UnrecognizedExtension(x509.ObjectIdentifier("1.3.6.1.4.1.99999.9"), b"\x05\x00"),
            critical=True,
        )
    ic = ib.sign(rk, hashes.SHA384())
    lc = (
        x509.CertificateBuilder()
        .subject_name(ln).issuer_name(inm).public_key(lk.public_key()).serial_number(3)
        .not_valid_before(nb).not_valid_after(na)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(True, True, False, False, False, False, False, False, False), critical=False)
        .sign(ik, hashes.SHA384())
    )
    r_der, i_der, l_der = rc.public_bytes(Encoding.DER), ic.public_bytes(Encoding.DER), lc.public_bytes(Encoding.DER)
    payload = {
        "module_id": "i-gauntlet-enc01",
        "digest": "SHA384",
        "timestamp": timestamp_ms,
        "pcrs": {0: pcr0, 1: b"\x22" * 48, 2: b"\x33" * 48},
        "certificate": l_der,
        "cabundle": [r_der, i_der],
        "public_key": None,
        "user_data": None,
        "nonce": b"gauntlet-nonce",
    }
    prot = _cbor_enc({1: COSE_ALG_ES384})
    pb = _cbor_enc(payload)
    der_sig = lk.sign(encode_cose_sig_structure(prot, pb), ec.ECDSA(hashes.SHA384()))
    r, s = asym_utils.decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(48, "big") + s.to_bytes(48, "big")
    return _cbor_enc([prot, {}, pb, raw_sig]), hashlib.sha256(r_der).hexdigest()


def _synth_snp_report(*, policy: int, vmpl: int = 0, report_data: bytes = b"\xBB" * 64) -> bytes:
    """Build a syntactically valid 1184-byte AMD SEV-SNP report for policy-gate testing."""
    buf = bytearray(1184)
    struct.pack_into("<I", buf, 0x00, 2)       # version = 2
    struct.pack_into("<Q", buf, 0x08, policy)  # guest policy
    struct.pack_into("<I", buf, 0x30, vmpl)    # vmpl
    struct.pack_into("<I", buf, 0x34, 1)       # sig_algo = ECDSA P-384 with SHA-384
    buf[0x90:0xC0] = b"\xAA" * 48              # measurement
    buf[0x50:0x90] = report_data[:64].ljust(64, b"\x00")
    return bytes(buf)


def run_gauntlet(fixtures_dir: Optional[Path] = None) -> GauntletReport:
    """Execute all 42 adversarial & baseline vectors across all 4 silicon roots."""
    fx = fixtures_dir or (Path(__file__).resolve().parent.parent / "tests" / "fixtures")
    rep = GauntletReport()

    def record(vid: str, sil: str, title: str, ref: str, expect_ok: bool, fn: Callable[[], tuple[bool, str]]):
        actual_ok, detail = fn()
        rep.results.append(
            GauntletVectorResult(
                vector_id=vid,
                silicon=sil,
                title=title,
                inspired_by=ref,
                expect_ok=expect_ok,
                actual_ok=actual_ok,
                passed=(actual_ok == expect_ok),
                detail=detail,
            )
        )

    # ── 1. Intel TDX DCAP v4/v5 (7 vectors) ──────────────────────────────────
    tdx_v4 = (fx / "tdx_quote_v4_prod.dat").read_bytes()
    tdx_v5 = (fx / "tdx_quote_v5_tdx15.dat").read_bytes()
    tdx_dbg = (fx / "tdx_quote_v4_debug.dat").read_bytes()

    record("TDX-01", "intel_tdx", "Real hardware Intel TDX Quote v4 baseline", "Baseline", True,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_tdx_quote(tdx_v4)))
    record("TDX-02", "intel_tdx", "Real hardware Intel TDX Quote v5 (TDX 1.5) baseline", "Baseline", True,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_tdx_quote(tdx_v5)))
    record("TDX-03", "intel_tdx", "Real hardware TDX DEBUG=1 quote must fail closed", "0G / Oak / SecretVM", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_tdx_quote(tdx_dbg)))
    record("TDX-04", "intel_tdx", "Tampered TDX quote body byte rejected", "General crypto", False,
           lambda: (lambda b: (verify_tdx_quote(bytes(b)).ok, "mutated body"))(
               bytearray(tdx_v5[:100]) + bytes([tdx_v5[100] ^ 1]) + tdx_v5[101:]
           ))
    record("TDX-05", "intel_tdx", "Wrong Intel SGX Root CA SHA-256 pin rejected", "Marlin / Nillion", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_tdx_quote(tdx_v5, expected_root_sha256="00" * 32)))
    record("TDX-06", "intel_tdx", "Wrong expected REPORT_DATA rejected", "Nillion / Targon", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_tdx_quote(tdx_v5, expected_report_data="ff" * 64)))
    record("TDX-07", "intel_tdx", "Wrong expected MRTD measurement rejected", "Confer / Oak legacy", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_tdx_quote(tdx_v5, expected_mrtd="aa" * 48)))
    record("TDX-08", "intel_tdx", "Trailing garbage bytes after TDX quote rejected under strict mode", "Strict DCAP parser", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_tdx_quote(tdx_v5 + b"\x00", reject_trailing_bytes=True)))
    record("TDX-09", "intel_tdx", "TDX quote missing SEPT_VE_DISABLE (bit 28) rejected under strict mode", "Intel TDX hardening", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_tdx_quote(tdx_v4, require_sept_ve_disable=True)))

    # ── 2. AWS Nitro Enclaves CBOR/COSE_Sign1 (8 vectors) ────────────────────
    nitro_live = (fx / "nitro_attestation_live.cbor").read_bytes()

    record("NITRO-01", "aws_nitro", "Real live AWS Nitro COSE_Sign1 P-384 baseline", "Baseline", True,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_nitro_attestation(nitro_live)))
    record("NITRO-02", "aws_nitro", "AWS Nitro --debug-mode (all-zero PCR0) rejected", "Marlin Oyster", False,
           lambda: (lambda d, rs: (verify_nitro_attestation(d, expected_root_sha256=rs).ok, "debug PCR0=0"))(
               *_synth_nitro(pcr0=ZERO_PCR_48)
           ))
    record("NITRO-03", "aws_nitro", "Non-CA intermediate (BasicConstraints ca=False) rejected", "Marlin Oyster / Oak GCP", False,
           lambda: (lambda d, rs: (verify_nitro_attestation(d, expected_root_sha256=rs).ok, "ca=False"))(
               *_synth_nitro(inter_ca=False)
           ))
    record("NITRO-04", "aws_nitro", "X.509 pathLenConstraint=0 violation rejected", "Marlin Oyster / Oak GCP", False,
           lambda: (lambda d, rs: (verify_nitro_attestation(d, expected_root_sha256=rs).ok, "pathLen=0"))(
               *_synth_nitro(root_path_len=0)
           ))
    record("NITRO-05", "aws_nitro", "Unrecognized critical X.509 extension rejected", "RFC 5280 strict", False,
           lambda: (lambda d, rs: (verify_nitro_attestation(d, expected_root_sha256=rs).ok, "unknown crit OID"))(
               *_synth_nitro(unknown_crit_ext=True)
           ))
    record("NITRO-06", "aws_nitro", "Future timestamp_ms beyond clock skew rejected", "Marlin Oyster age_ms", False,
           lambda: (lambda d, rs: (verify_nitro_attestation(d, expected_root_sha256=rs, now_ms=1_796_150_000_000, max_clock_skew_ms=300_000).ok, "future ts"))(
               *_synth_nitro(timestamp_ms=1_796_160_000_000)
           ))
    record("NITRO-07", "aws_nitro", "Wrong AWS Nitro Root-G1 pin rejected", "Marlin root=None", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_nitro_attestation(nitro_live, expected_root_sha256="11" * 32)))
    record("NITRO-08", "aws_nitro", "Trailing garbage byte after COSE_Sign1 rejected", "LibertAI / strict CBOR", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(verify_nitro_attestation(nitro_live + b"\x00")))
    record("NITRO-09", "aws_nitro", "Wrong expected Nitro user_data binding rejected", "Key-binding MITM", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(
               verify_nitro_attestation(nitro_live, expected_user_data="ee" * 64)
           ))
    record("NITRO-10", "aws_nitro", "Expired Nitro leaf/chain cert against current wall clock rejected", "Nitro cert expiry", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(
               verify_nitro_attestation(nitro_live, now_ms=1_900_000_000_000)
           ))

    # ── 3. NVIDIA Hopper & Blackwell SPDM + XML-DSig RIMs (5 vectors) ────────
    hopper = json.loads((fx / "live_hopper_gpu0.json").read_text())
    blackwell = json.loads((fx / "live_blackwell_gpu0.json").read_text())
    gh_drv_rim = (fx / "NV_GPU_DRIVER_GH100_595.58.03.swidtag").read_bytes()
    gh_vbios_rim = (fx / "NV_GPU_VBIOS_G520_0280_895_9600CF0002.swidtag").read_bytes()
    gb_vbios_rim = (fx / "NV_GPU_VBIOS_G540_0216_887_971064000C.swidtag").read_bytes()
    # Pin verification time inside captured fixture cert validity window
    gpu_now = datetime.datetime(2026, 12, 1, 16, 0, tzinfo=datetime.timezone.utc)

    record("GPU-01", "nvidia_gpu", "Real Hopper GH100 SPDM + signed Driver & VBIOS RIMs (34/34)", "0/20 client SDKs", True,
           lambda: (lambda r: (r.ok, "; ".join(r.problems)))(
               verify_nvidia_gpu_attestation(
                   hopper["ev0"]["evidence"], hopper["ev0"]["certificate"], arch="HOPPER",
                   expected_nonce_hex=hopper["nonce"], rim_xmls=[gh_drv_rim, gh_vbios_rim], now_utc=gpu_now
               )
           ))
    record("GPU-02", "nvidia_gpu", "Real Blackwell GB110 SPDM + signed VBIOS RIM (19/19)", "0/20 client SDKs", True,
           lambda: (lambda r: (r.ok, "; ".join(r.problems)))(
               verify_nvidia_gpu_attestation(
                   blackwell["ev0"]["evidence"], blackwell["ev0"]["certificate"], arch="BLACKWELL",
                   expected_nonce_hex=blackwell["nonce"], rim_xmls=[gb_vbios_rim], now_utc=gpu_now
               )
           ))
    record("GPU-03", "nvidia_gpu", "Wrong GPU challenge nonce rejected", "Nillion / Tinfoil", False,
           lambda: (lambda r: (r.ok, "; ".join(r.problems)))(
               verify_nvidia_gpu_attestation(
                   blackwell["ev0"]["evidence"], blackwell["ev0"]["certificate"], arch="BLACKWELL",
                   expected_nonce_hex="00" * 32, now_utc=gpu_now
               )
           ))
    record("GPU-04", "nvidia_gpu", "Tampered XML-DSig RIM payload rejected", "Signed RIM integrity", False,
           lambda: (lambda r: (r.ok, "; ".join(r.problems)))(
               verify_nvidia_rim_xml(gh_drv_rim.replace(b"595.58.03", b"595.58.04"), now_utc=gpu_now)
           ))
    record("GPU-05", "nvidia_gpu", "Wrong NVIDIA Device Root CA pin rejected", "Root pinning", False,
           lambda: (lambda r: (r.ok, "; ".join(r.problems)))(
               verify_nvidia_gpu_attestation(
                   hopper["ev0"]["evidence"], hopper["ev0"]["certificate"], arch="HOPPER",
                   expected_nonce_hex=hopper["nonce"], expected_root_ca_sha256="22" * 32, now_utc=gpu_now
               )
           ))
    from llmverify.gpu_attest import verify_nvidia_payload
    record("GPU-06", "nvidia_gpu", "Multi-GPU duplicate leaf certificate clone ([GPU0, GPU0]) rejected", "Multi-GPU clone", False,
           lambda: (lambda ok, _g, errs: (ok, "; ".join(errs)))(
               *verify_nvidia_payload(
                   {"evidence_list": [
                       {"evidence": hopper["ev0"]["evidence"], "certificate": hopper["ev0"]["certificate"]},
                       {"evidence": hopper["ev0"]["evidence"], "certificate": hopper["ev0"]["certificate"]},
                   ]},
                   now_utc=gpu_now,
               )
           ))

    # ── 4. AMD SEV-SNP Policy Gates (6 vectors) ──────────────────────────────
    def _check_snp_policy(policy: int, vmpl: int = 0) -> tuple[bool, str]:
        from llmverify.tee import TEE_PROTOCOL_VERSION, compute_policy_sha256, compute_report_data

        hpke_pub = b"\x11" * 32
        ed_pub = b"\x22" * 32
        model_sha = b"\x00" * 32
        enclave_policy = {
            "prefix_caching": False,
            "kv_isolation": "per-request-ephemeral",
            "disk_persistence": False,
            "dynamic_signing_keys": False,
            "receipt_version": "llmverify-receipt-v2",
            "boot_time": 1_765_000_000,
        }
        pol_sha = compute_policy_sha256(enclave_policy)
        rd = compute_report_data(hpke_pub, ed_pub, model_sha, pol_sha)
        raw = _synth_snp_report(policy=policy, vmpl=vmpl, report_data=rd)
        p = parse_sev_snp_report(raw)
        doc = {
            "v": TEE_PROTOCOL_VERSION,
            "tee_type": "sev-snp",
            "hardware_attested": True,
            "boot_time": 1_765_000_000,
            "quote_b64": base64.b64encode(raw).decode("ascii"),
            "aux_certs_b64": "",
            "report_data_hex": p.report_data.hex(),
            "measurement_hex": p.measurement.hex(),
            "model_sha256": model_sha.hex(),
            "policy": enclave_policy,
            "policy_sha256": pol_sha.hex(),
            "hpke_pub_hex": hpke_pub.hex(),
            "ed25519_pub_hex": ed_pub.hex(),
        }
        v = verify_attestation_document(doc, allow_unverified_quote_signature=True)
        return v.ok, "; ".join(v.problems)

    # SEV-SNP policy bits: bit 16=SMT, bit 18=MIGRATE_MA, bit 19=DEBUG
    record("SNP-01", "amd_sev_snp", "SEV-SNP GuestPolicy DEBUG=1 (bit 19) rejected", "aleph-tee / 0G", False,
           lambda: _check_snp_policy(policy=(1 << 19) | (1 << 17)))
    record("SNP-02", "amd_sev_snp", "SEV-SNP GuestPolicy MIGRATE_MA=1 (bit 18) rejected", "Google Oak / LibertAI", False,
           lambda: _check_snp_policy(policy=(1 << 18) | (1 << 17)))
    record("SNP-03", "amd_sev_snp", "SEV-SNP GuestPolicy SMT=1 (bit 16) rejected by default", "Google Oak / LibertAI", False,
           lambda: _check_snp_policy(policy=(1 << 16) | (1 << 17)))
    record("SNP-04", "amd_sev_snp", "SEV-SNP non-zero VMPL (VMPL=1) rejected", "LibertAI core", False,
           lambda: _check_snp_policy(policy=(1 << 17), vmpl=1))
    record("SNP-05", "amd_sev_snp", "SEV-SNP GuestPolicy CXL_ALLOW=1 (bit 21) rejected", "AMD SEV-SNP Table 21", False,
           lambda: _check_snp_policy(policy=(1 << 21) | (1 << 17)))
    record("SNP-06", "amd_sev_snp", "SEV-SNP GuestPolicy missing reserved_must_be_1 (bit 17) rejected", "AMD SEV-SNP ABI", False,
           lambda: _check_snp_policy(policy=0))

    def _check_snp_sig_tail_mbz() -> tuple[bool, str]:
        from llmverify.tee import _preflight_snp_report_for_kds
        buf = bytearray(_synth_snp_report(policy=(1 << 17), vmpl=0))
        buf[0x1A0:0x1E0] = b"\x11" * 64  # valid non-zero chip_id
        buf[0x2A0] = 1  # r = 1
        buf[0x2E8] = 1  # s = 1
        buf[0x49F] = 0x01  # non-zero byte in 368B reserved ECDSA tail (0x330..0x4A0)
        p = parse_sev_snp_report(bytes(buf))
        err = _preflight_snp_report_for_kds(bytes(buf), p, "Milan", None)
        return (err is None), (err or "accepted")

    record("SNP-07", "amd_sev_snp", "SEV-SNP ECDSA signature non-zero reserved tail (0x330..0x4A0) rejected",
           "AMD SEV-SNP Table 120", False, _check_snp_sig_tail_mbz)

    # ── 5. Cross-Root CPU<->GPU Binding & 4-Engine Privacy Gates (4 vectors) ─
    from llmverify.forensics import check_engine_privacy_config
    from llmverify.xray import _check_cpu_gpu_binding, xray_attestation

    dual_spliced = {
        "intel_quote": tdx_v5.hex(),
        "nvidia_payload": {
            "nonce": blackwell["nonce"],
            "arch": "BLACKWELL",
            "evidence_list": [{"evidence": blackwell["ev0"]["evidence"], "certificate": blackwell["ev0"]["certificate"]}],
        },
    }
    record("XROOT-01", "cross_root", "Unbound CPU (TDX) + GPU (Blackwell SPDM) rejected under require_gpu_binding",
           "Dual CPU+GPU splice", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(
               xray_attestation(dual_spliced, require_gpu_binding=True, now_utc=gpu_now)
           ))
    sample_gpu_nonce = blackwell["nonce"]
    bound_cpu_rd = (hashlib.sha256(bytes.fromhex(sample_gpu_nonce)).digest() + b"\x00" * 32).hex()
    record("XROOT-02", "cross_root", "CPU TEE report_data committing SHA256(gpu_nonce) binds GPU SPDM challenge",
           "Cross-root binding", True,
           lambda: (_check_cpu_gpu_binding(bound_cpu_rd, sample_gpu_nonce), "SHA256(gpu_nonce) in report_data"))
    record("XROOT-03", "cross_root", "Stale cached CPU TDX quote ignoring fresh 32B challenge nonce rejected",
           "Quote replay defense", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(
               xray_attestation({"intel_quote": tdx_v5.hex()}, expected_nonce="cc" * 32)
           ))
    from llmverify.tee import compute_report_data
    honest_rd = compute_report_data(b"\x11" * 32, b"\x22" * 32, b"\x33" * 32, b"\x44" * 32)
    mitm_rd = compute_report_data(b"\x99" * 32, b"\x22" * 32, b"\x33" * 32, b"\x44" * 32)
    record("XROOT-04", "cross_root", "Host MITM swapping E2EE HPKE/X25519 pubkey invalidates hardware report_data",
           "E2EE key-swap MITM", False,
           lambda: (honest_rd == mitm_rd, "swapped HPKE pubkey changes report_data"))
    unbound_tesseract_nitro = {
        "address": "0x" + "11" * 20,
        "enc_pubkey": base64.b64encode(b"\x44" * 32).decode("ascii"),
        "models": [{"model_id": "qwen3.5-35b-a3b", "model_sha256": "aa" * 32}],
        "tee_attestation": {
            "attestation_document": base64.b64encode(nitro_live).decode("ascii"),
            "privacy_policy": {"engine": "llama-server", "argv": ["--log-disable"], "cache_prompt": False},
        },
    }
    record("XROOT-05", "cross_root", "Tesseract node_public wrapping live Nitro doc with unbound enc_pubkey rejected",
           "Nitro user_data splice", False,
           lambda: (lambda r: (r.ok, "; ".join(e for c in r.checks for e in c.errors) or "; ".join(r.errors)))(
               xray_attestation(unbound_tesseract_nitro)
           ))
    record("XROOT-06", "cross_root", "Multi-GPU mixed-nonce splice (Hopper + Blackwell distinct nonces) rejected",
           "Multi-GPU nonce splice", False,
           lambda: (lambda r: (r.ok, "; ".join(e for c in r.checks for e in c.errors) or "; ".join(r.errors)))(
               xray_attestation(
                   {"nvidia_payload": {"evidence_list": [
                       {"evidence": hopper["ev0"]["evidence"], "certificate": hopper["ev0"]["certificate"]},
                       {"evidence": blackwell["ev0"]["evidence"], "certificate": blackwell["ev0"]["certificate"]},
                   ]}},
                   now_utc=gpu_now,
               )
           ))
    record("XROOT-07", "cross_root", "Standalone GPU SPDM without CPU TEE root cannot bind node identity/enc_pubkey",
           "Standalone GPU bypass", False,
           lambda: (lambda r: (r.ok, "; ".join(r.errors)))(
               xray_attestation(
                   {
                       "address": "0x" + "11" * 20,
                       "enc_pubkey": base64.b64encode(b"\x44" * 32).decode("ascii"),
                       "models": [{"model_sha256": "aa" * 32}],
                       "tee_attestation": {
                           "privacy_policy": {"engine": "llama-server", "argv": ["--log-disable"], "cache_prompt": False},
                           "nvidia_payload": {
                               "nonce": hopper["nonce"],
                               "evidence_list": [{"evidence": hopper["ev0"]["evidence"], "certificate": hopper["ev0"]["certificate"]}],
                           },
                       },
                   },
                   now_utc=gpu_now,
               )
           ))
    from llmverify.measure import EnclaveManifest
    wrong_manifest = EnclaveManifest(silicon="intel_tdx", expected_mrtd="ff" * 48)
    record("XROOT-08", "cross_root", "Reproducible enclave-manifest-v1 MRTD mismatch rejected fail-closed",
           "Reproducible UKI pin", False,
           lambda: (lambda r: (r.ok, "; ".join(e for c in r.checks for e in c.errors) or "; ".join(r.errors)))(
               xray_attestation(tdx_v5, manifest=wrong_manifest)
           ))

    record("PRIV-01", "privacy_policy", "Stock 4-engine silent log-leak / RadixAttention KV bleed configs rejected",
           "4-Engine Log-Leak Study", False,
           lambda: (
               any(
                   check_engine_privacy_config(eng, argv, env=env, cache_prompt=cp).ok
                   for eng, argv, env, cp in [
                       ("llama-server", [], {}, True),
                       ("vllm", ["--enable-prefix-caching"], {}, False),
                       ("sglang", ["--log-requests"], {}, False),
                       ("ollama", [], {"OLLAMA_DEBUG": "1"}, False),
                   ]
               ),
               "leaky defaults caught",
           ))
    record("PRIV-02", "privacy_policy", "Hardened zero-log-leak + no-KV-bleed configs accepted across all 4 engines",
           "4-Engine Log-Leak Study", True,
           lambda: (
               all(
                   check_engine_privacy_config(eng, argv, env=env, cache_prompt=False).ok
                   for eng, argv, env in [
                       ("llama-server", ["--log-disable"], {}),
                       ("vllm", ["--disable-log-requests"], {}),
                       ("sglang", ["--disable-radix-cache"], {}),
                       ("ollama", [], {"GIN_MODE": "release", "OLLAMA_DEBUG": "0"}),
                   ]
               ),
               "4/4 hardened engines clean",
           ))

    return rep
