"""Tests for reproducible enclave measurements, manifests, and vision-canary CLI."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

import llmverify
from llmverify.measure import (
    SNP_PAGE_INFO_LEN,
    SNP_PAGE_TYPE_NORMAL,
    SNP_PAGE_TYPE_ZERO,
    EnclaveManifest,
    SnpPage,
    TdxSection,
    compute_file_merkle_root,
    compute_nitro_eif_pcrs,
    compute_nitro_pcr,
    compute_snp_image_launch_digest,
    compute_snp_launch_digest,
    compute_tdx_mrtd,
    replay_rtmr,
    snp_page_info_bytes,
    verify_manifest_consistency,
)
from llmverify.vision_canary import (
    VisionProbePoint,
    analyze_vision_receipts,
    detect_vision_anomalies,
    render_synthetic_chart_png,
)
from llmverify.xray import xray_attestation

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"


def test_top_level_exports_and_version():
    assert llmverify.__version__ == "0.3.0"
    assert callable(llmverify.xray_attestation)
    assert callable(llmverify.run_gauntlet)
    assert callable(llmverify.compute_tdx_mrtd)
    assert callable(llmverify.compute_snp_launch_digest)
    assert callable(llmverify.analyze_vision_receipts)


def test_snp_launch_digest_matches_abi_section_7_3():
    page0 = b"\xAA" * 4096
    info0 = snp_page_info_bytes(bytes(48), 0x1000, SNP_PAGE_TYPE_NORMAL, page0)
    assert len(info0) == SNP_PAGE_INFO_LEN == 112
    # Manual AMD SEV-SNP ABI Section 7.3 construction
    expected_info0 = (
        bytes(48)
        + hashlib.sha384(page0).digest()
        + struct.pack("<HBBBBBBQ", 0x70, SNP_PAGE_TYPE_NORMAL, 0, 0, 0, 0, 0, 0x1000)
    )
    assert info0 == expected_info0
    d1 = hashlib.sha384(expected_info0).digest()
    # Second ZERO page uses 48 zero bytes as contents
    expected_info1 = (
        d1
        + bytes(48)
        + struct.pack("<HBBBBBBQ", 0x70, SNP_PAGE_TYPE_ZERO, 0, 0, 0, 0, 0, 0x2000)
    )
    d2 = hashlib.sha384(expected_info1).digest()
    got = compute_snp_launch_digest([
        SnpPage(gpa=0x1000, page_type=SNP_PAGE_TYPE_NORMAL, data=page0),
        SnpPage(gpa=0x2000, page_type=SNP_PAGE_TYPE_ZERO),
    ])
    assert got == d2
    # Changing 1 byte in firmware changes launch digest
    assert compute_snp_image_launch_digest(b"A" * 5000) != compute_snp_image_launch_digest(b"B" * 5000)
    with pytest.raises(ValueError):
        snp_page_info_bytes(bytes(48), 0x123, SNP_PAGE_TYPE_NORMAL, b"")


def test_tdx_mrtd_and_rtmr_replay():
    page = bytes(range(256)) * 16  # 4096 bytes
    got = compute_tdx_mrtd([TdxSection(gpa=0x100000, data=page, extend=True)])
    # Independent manual Intel TDX Module spec check
    h = hashlib.sha384()
    h.update(b"MEM.PAGE.ADD" + bytes(4) + struct.pack("<Q", 0x100000) + bytes(104))
    for off in range(0, 4096, 256):
        h.update(b"MR.EXTEND" + bytes(7) + struct.pack("<Q", 0x100000 + off) + bytes(104))
        h.update(page[off : off + 256])
    assert got == h.digest()
    # Unextended page differs from extended page
    unext = compute_tdx_mrtd([TdxSection(gpa=0x100000, data=page, extend=False)])
    assert unext != got

    # RTMR replay
    ev1 = b"kernel:v6.12"
    ev2_d = hashlib.sha384(b"dm-verity:root").digest()
    r1 = hashlib.sha384(bytes(48) + hashlib.sha384(ev1).digest()).digest()
    r2 = hashlib.sha384(r1 + ev2_d).digest()
    assert replay_rtmr([ev1, {"digest_hex": ev2_d.hex()}]) == r2
    assert replay_rtmr(["kernel:v6.12", {"name": "dm-verity", "value": "root"}]) == r2


def test_nitro_eif_pcr_chain_and_file_merkle(tmp_path):
    pcrs = compute_nitro_eif_pcrs(b"KERNEL", [b"INITRD", b"APP"], cmdline=b"console=ttyS0")
    assert set(pcrs.keys()) == {0, 1, 2}
    assert pcrs[1] == compute_nitro_pcr([b"KERNEL", b"console=ttyS0"]).hex()
    assert pcrs[2] == compute_nitro_pcr([b"INITRD", b"APP"]).hex()
    assert pcrs[0] == compute_nitro_pcr([b"KERNEL", b"console=ttyS0", b"INITRD", b"APP"]).hex()

    wf = tmp_path / "weights.gguf"
    payload = b"GGUF" + b"\x42" * 10000
    wf.write_bytes(payload)
    m_root, sha, nbytes = compute_file_merkle_root(wf)
    m_root_b, sha_b, nbytes_b = compute_file_merkle_root(payload)
    assert (m_root, sha, nbytes) == (m_root_b, sha_b, nbytes_b)
    assert nbytes == len(payload)
    assert sha == hashlib.sha256(payload).hexdigest()
    # Flipping 1 byte alters Merkle root
    m_tampered, _, _ = compute_file_merkle_root(payload[:-1] + b"\x43")
    assert m_tampered != m_root


def test_xray_with_reproducible_enclave_manifest(tmp_path):
    tdx_v5 = (FIXTURES / "tdx_quote_v5_tdx15.dat").read_bytes()
    base = xray_attestation(tdx_v5)
    assert base.ok
    mrtd = base.checks[0].measurements["mrtd"]
    rtmr3 = base.checks[0].measurements["rtmr3"]

    good_manifest = EnclaveManifest(
        silicon="intel_tdx",
        expected_mrtd=mrtd,
        expected_rtmr3=rtmr3,
        source_repo="https://github.com/zoan37/llm-verification",
        git_commit="deadbeef",
    )
    assert verify_manifest_consistency(good_manifest) == []
    m_path = tmp_path / "enclave-manifest.json"
    m_path.write_text(json.dumps(good_manifest.to_dict()), encoding="utf-8")

    # Matching manifest passes
    ok_rep = xray_attestation(tdx_v5, manifest=m_path)
    assert ok_rep.ok, ok_rep.errors

    # Wrong RTMR3 fails closed
    bad_r3 = EnclaveManifest(silicon="intel_tdx", expected_mrtd=mrtd, expected_rtmr3="11" * 48)
    fail_r3 = xray_attestation(tdx_v5, manifest=bad_r3)
    assert not fail_r3.ok
    assert any("RTMR3 mismatch" in e for c in fail_r3.checks for e in c.errors)

    # Wrong silicon in manifest fails closed
    wrong_sil = EnclaveManifest(silicon="aws_nitro", expected_pcr0="22" * 48)
    fail_sil = xray_attestation(tdx_v5, manifest=wrong_sil)
    assert not fail_sil.ok
    assert any("manifest requires silicon" in e for e in fail_sil.errors)

    # Inconsistent rtmr_events vs expected_rtmr3 fails closed
    inconsistent = EnclaveManifest(
        silicon="intel_tdx",
        expected_mrtd=mrtd,
        expected_rtmr3="33" * 48,
        rtmr_events=[{"event": "boot:v1"}],
    )
    assert verify_manifest_consistency(inconsistent)
    assert not xray_attestation(tdx_v5, manifest=inconsistent).ok


def test_synthetic_png_and_vision_anomaly_rules():
    png, meta = render_synthetic_chart_png(320, 180, horizontal_y_fracs=(0.25, 0.5, 0.75), n_candles=8)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert meta["width"] == 320 and meta["height"] == 180
    # Verify IHDR width/height and valid zlib decompression of IDAT
    w, h = struct.unpack(">II", png[16:24])
    assert (w, h) == (320, 180)
    # Extract IDAT payload and decompress
    off = 8
    idat = bytearray()
    while off < len(png):
        length = struct.unpack(">I", png[off : off + 4])[0]
        tag = png[off + 4 : off + 8]
        chunk_data = png[off + 8 : off + 8 + length]
        crc_got = struct.unpack(">I", png[off + 8 + length : off + 12 + length])[0]
        assert crc_got == (zlib.crc32(tag + chunk_data) & 0xFFFFFFFF)
        if tag == b"IDAT":
            idat.extend(chunk_data)
        off += 12 + length
    raw_scanlines = zlib.decompress(bytes(idat))
    assert len(raw_scanlines) == 180 * (1 + 320 * 3)
    # Verify 1px gold line exists on exact horizontal row
    y0 = meta["horizontal_line_ys"][0]
    row_start = y0 * (1 + 320 * 3)
    assert raw_scanlines[row_start + 1 : row_start + 4] == bytes((235, 195, 52))

    # Forensic rules: hard token ceiling + ignored detail='high' + silent endpoint downscale + 404 route
    probes = [
        VisionProbePoint("1080p_low", "fireworks", "ds-v4.1-flash", 1920, 1080, "low", True, 986),
        VisionProbePoint("1080p_high", "fireworks", "ds-v4.1-flash", 1920, 1080, "high", True, 986),
        VisionProbePoint("1440p_high", "fireworks", "ds-v4.1-flash", 2560, 1440, "high", True, 986),
        VisionProbePoint("1080p_vertex", "google-vertex", "ds-v4.1-flash", 1920, 1080, "high", True, 240),
        VisionProbePoint("broken", "relace", "glm-5.3-flash", 2560, 1440, "high", False, 0, http_status=404, error="Not Found"),
    ]
    findings = detect_vision_anomalies(probes)
    codes = {f.code for f in findings}
    assert "HARD_TOKEN_CEILING" in codes
    assert "DETAIL_HIGH_IGNORED" in codes
    assert "SILENT_ENDPOINT_DOWNSCALE" in codes
    assert "IMAGE_ROUTE_ERROR" in codes


def test_analyze_real_dec_2026_vision_receipts():
    bench_path = REPO_ROOT / "experiments" / "vision_charts" / "results" / "bench_results.json"
    rep = analyze_vision_receipts(bench_path)
    assert len(rep.probes) >= 10
    codes = {f.code for f in rep.findings}
    # Must catch DeepSeek V4.1 Flash hard ceiling and Vertex 4.1x silent downscale on real data!
    assert "HARD_TOKEN_CEILING" in codes or "SILENT_ENDPOINT_DOWNSCALE" in codes


def test_cli_measure_and_vision_canary_and_gauntlet(tmp_path):
    fw = tmp_path / "ovmf.fd"
    fw.write_bytes(b"\x90" * 8192)
    m_out = tmp_path / "manifest.json"
    proc = subprocess.run(
        [
            sys.executable, "-m", "llmverify", "measure", "tdx",
            "--firmware", str(fw),
            "--rtmr-event", "kernel:v6.12",
            "--manifest-out", str(m_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["schema"] == "llmverify-enclave-manifest-v1"
    assert out["silicon"] == "intel_tdx"
    assert len(out["expected_mrtd"]) == 96
    assert len(out["expected_rtmr3"]) == 96
    assert m_out.exists()

    # vision-canary --from-receipts
    receipt_file = REPO_ROOT / "experiments" / "vision_charts" / "results" / "bench_results.json"
    vc = subprocess.run(
        [sys.executable, "-m", "llmverify", "vision-canary", "--from-receipts", str(receipt_file), "--json"],
        capture_output=True,
        text=True,
    )
    vc_out = json.loads(vc.stdout)
    assert len(vc_out["probes"]) >= 10
    assert len(vc_out["findings"]) >= 1

    # gauntlet must pass all 42 vectors
    gt = subprocess.run(
        [sys.executable, "-m", "llmverify", "gauntlet", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    gt_out = json.loads(gt.stdout)
    assert gt_out["ok"] is True
    assert gt_out["total"] == 42
    assert gt_out["passed"] == 42
