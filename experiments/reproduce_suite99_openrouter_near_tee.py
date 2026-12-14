#!/usr/bin/env python3
"""Suite 99 public reproducibility script: NEAR AI hardware TEE + OpenRouter :tee metadata.

Requires ZERO API keys, ZERO local GPUs, and ZERO PyTorch.
Verifies live public endpoints locally:
  1. NEAR AI TDX v4 Gateway + 3x8=24 Hopper CC GPU SPDM quotes (with Intel TD QE MRSIGNER).
  2. RTMR0..3 event-log replay + sha256(app_compose) == compose_hash.
  3. Fresh-nonce compose_manager_attestation + public GitHub YAML SHA-256 + HF config.json (W4AFP8).
  4. Ed25519-mode OHTTP key config chained directly into gateway TDX report_data.
  5. OpenRouter :tee public endpoint metadata & openrouter.cloud.near.ai 404 check.

Verification scope caveats (explicit):
  - Checks offline root-CA chains, quote/QE/SPDM signatures, Intel TD QE MRSIGNER/ISVProdID,
    fresh nonce consistency, RTMR replay, and Ed25519 OHTTP binding.
  - Does NOT perform online Intel PCS TCB/CRL revocation checks or NVIDIA Driver/VBIOS RIM checks.
  - Shared CPU/GPU client nonce proves freshness consistency, not physical PCIe attachment.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llmverify.gpu_attest import verify_nvidia_payload
from llmverify.tdx_attest import verify_tdx_quote

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
NEAR_BASE = "https://cloud-api.near.ai/v1/attestation/report"
OR_NEAR_404 = "https://openrouter.cloud.near.ai/v1/attestation/report"
OR_TEE_ENDPOINTS = (
    "https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1017:tee/endpoints"
)


def _fetch(url: str, timeout: int = 30) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "llmverify-suite99-repro/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, headers, resp.read()
    except urllib.error.HTTPError as exc:
        headers = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, headers, exc.read()


def _as_json(val):
    if isinstance(val, str):
        return json.loads(val)
    return val


def _replay_rtmrs(event_log, quote) -> dict[int, bool]:
    """Replay TDX SHA-384 RTMR0..3 registers from a dstack event log."""
    events = _as_json(event_log) if event_log else []
    regs = {i: b"\x00" * 48 for i in range(4)}
    for ev in events:
        imr = ev.get("imr")
        if imr not in regs:
            continue
        digest_hex = ev.get("digest", "")
        if len(digest_hex) == 96:
            d = bytes.fromhex(digest_hex)
        elif imr == 3 and "event" in ev:
            ev_type = struct.pack("<I", int(ev.get("event_type", 0)))
            ev_name = str(ev["event"]).encode("utf-8")
            ev_payload = bytes.fromhex(ev.get("event_payload", ""))
            d = hashlib.sha384(ev_type + b":" + ev_name + b":" + ev_payload).digest()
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


def main() -> int:
    nonce_ecdsa = os.urandom(32).hex()
    nonce_ed = os.urandom(32).hex()

    # 1. Fetch live NEAR AI attestation bundles (ECDSA + Ed25519)
    st_ec, _, raw_ec = _fetch(
        f"{NEAR_BASE}?model={MODEL}&signing_algo=ecdsa&nonce={nonce_ecdsa}"
    )
    assert st_ec == 200, f"ECDSA attestation HTTP {st_ec}"
    ec_doc = json.loads(raw_ec)

    st_ed, _, raw_ed = _fetch(
        f"{NEAR_BASE}?model={MODEL}&signing_algo=ed25519&nonce={nonce_ed}"
    )
    assert st_ed == 200, f"Ed25519 attestation HTTP {st_ed}"
    ed_doc = json.loads(raw_ed)

    # 2. Gateway Intel TDX v4 + RTMR replay + compose_hash
    gw = ec_doc["gateway_attestation"]
    gw_res = verify_tdx_quote(gw["intel_quote"])
    assert gw_res.ok, f"Gateway TDX failed: {gw_res.errors}"
    assert gw_res.quote is not None
    assert gw_res.quote.report_data_hex[64:128] == nonce_ecdsa, "Gateway nonce mismatch"
    gw_info = _as_json(gw.get("info", {}))
    gw_tcb = _as_json(gw_info.get("tcb_info", {}))
    gw_rtmr = _replay_rtmrs(gw.get("event_log") or gw_tcb.get("event_log"), gw_res.quote)
    assert all(gw_rtmr.values()), f"Gateway RTMR replay failed: {gw_rtmr}"
    gw_compose = gw_tcb.get("app_compose", "")
    assert (
        hashlib.sha256(gw_compose.encode()).hexdigest() == gw_info.get("compose_hash")
    ), "Gateway compose_hash mismatch"

    # 3. Ed25519 OHTTP key config chained directly into Ed25519-mode gateway & node TDX quotes
    ed_gw = ed_doc["gateway_attestation"]
    ed_gw_res = verify_tdx_quote(ed_gw["intel_quote"])
    assert ed_gw_res.ok and ed_gw_res.quote is not None, ed_gw_res.errors
    assert ed_gw_res.quote.report_data_hex[64:128] == nonce_ed, "Ed25519 gateway nonce mismatch"
    ohttp_att = ed_doc["ohttp_attestation"]
    ohttp_key_hex = ohttp_att["signing_key"]
    assert ed_gw_res.quote.report_data_hex[:64] == ohttp_key_hex, (
        "Gateway OHTTP Ed25519 signing_key not bound in gateway TDX report_data"
    )
    ohttp_raw = bytes.fromhex(ed_doc["ohttp_key_config"])
    ohttp_sig = bytes.fromhex(ohttp_att["signature"])
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(ohttp_key_hex)).verify(ohttp_sig, ohttp_raw)

    for idx, ed_node in enumerate(ed_doc["model_attestations"]):
        en_res = verify_tdx_quote(ed_node["intel_quote"])
        assert en_res.ok and en_res.quote is not None, f"Ed25519 node {idx} TDX failed"
        assert en_res.quote.report_data_hex[64:128] == nonce_ed, f"Ed25519 node {idx} nonce mismatch"
        n_ohttp = ed_node["ohttp_attestation"]
        assert en_res.quote.report_data_hex[:64] == n_ohttp["signing_key"], (
            f"Node {idx} OHTTP Ed25519 signing_key not bound in node TDX report_data"
        )
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(n_ohttp["signing_key"])).verify(
            bytes.fromhex(n_ohttp["signature"]),
            bytes.fromhex(ed_node["ohttp_key_config"]),
        )

    # 4. All GPU model nodes (TDX v4 + NVIDIA SPDM + compose-manager + RTMR replay)
    nodes = ec_doc["model_attestations"]
    total_gpus = 0
    unique_gpu_certs: set[str] = set()
    app_ids: set[str] = set()
    compose_hashes: set[str] = set()
    yaml_commits: set[tuple[str, str, str]] = set()
    hot_swapped_nodes: list[int] = []

    for idx, node in enumerate(nodes):
        tdx_res = verify_tdx_quote(node["intel_quote"])
        assert tdx_res.ok and tdx_res.quote is not None, f"Node {idx} TDX failed: {tdx_res.errors}"
        assert tdx_res.quote.report_data_hex[64:128] == nonce_ecdsa, f"Node {idx} CPU nonce mismatch"
        n_info = _as_json(node.get("info", {}))
        n_tcb = _as_json(n_info.get("tcb_info", {}))
        rtmr = _replay_rtmrs(node.get("event_log") or n_tcb.get("event_log"), tdx_res.quote)
        assert all(rtmr.values()), f"Node {idx} RTMR replay failed: {rtmr}"

        app_ids.add(n_info.get("app_id", ""))
        compose_hashes.add(n_info.get("compose_hash", ""))
        n_compose = n_tcb.get("app_compose", "")
        assert (
            hashlib.sha256(n_compose.encode()).hexdigest() == n_info.get("compose_hash")
        ), f"Node {idx} compose_hash mismatch"

        # NVIDIA SPDM verification (offline root CA + signatures + fresh nonce; no RIMs supplied)
        nv_payload = _as_json(node["nvidia_payload"])
        nv_ok, nv_gpus, nv_probs = verify_nvidia_payload(
            nv_payload, expected_nonce_hex=nonce_ecdsa, rim_xmls=None
        )
        assert nv_ok, f"Node {idx} NVIDIA failed: {nv_probs}"
        total_gpus += len(nv_gpus)
        for g in nv_gpus:
            if g.leaf_fingerprint_sha256:
                unique_gpu_certs.add(g.leaf_fingerprint_sha256)

        # compose_manager_attestation
        cm = node["compose_manager_attestation"]
        cm_res = verify_tdx_quote(cm["quote"])
        assert cm_res.ok and cm_res.quote is not None, f"Node {idx} CM TDX failed: {cm_res.errors}"
        assert cm_res.quote.report_data_hex[:64] == cm["actions_hash"], (
            f"Node {idx} CM actions_hash not in report_data"
        )
        assert cm_res.quote.report_data_hex[64:128] == nonce_ecdsa, (
            f"Node {idx} CM nonce mismatch"
        )

        # Track deploy YAML + check for compose-manager image hot-swap vs boot app_compose
        boot_cm_digests = set(re.findall(r"compose-manager@sha256:([0-9a-f]{64})", n_compose))
        run_cm_digests = set()
        for act in cm["actions"]:
            if "commit" in act and "file" in act and "file_sha256" in act:
                yaml_commits.add((act["commit"], act["file"], act["file_sha256"]))
            img = act.get("image", "")
            m = re.search(r"compose-manager@sha256:([0-9a-f]{64})", img)
            if m:
                run_cm_digests.add(m.group(1))
        if boot_cm_digests and run_cm_digests and not (boot_cm_digests & run_cm_digests):
            hot_swapped_nodes.append(idx)

    # 5. Fetch & verify attested deployment YAML SHA-256 + HF checkpoint config.json
    yaml_verified = []
    hf_quant = None
    for commit, fpath, expected_sha in sorted(yaml_commits):
        raw_url = f"https://raw.githubusercontent.com/nearai/cvm-compose-files/{commit}/{fpath}"
        st_y, _, y_bytes = _fetch(raw_url)
        actual_sha = hashlib.sha256(y_bytes).hexdigest() if st_y == 200 else None
        yaml_verified.append(
            {
                "commit": commit[:12],
                "file": fpath,
                "http": st_y,
                "sha256_match": actual_sha == expected_sha,
            }
        )
        if st_y == 200 and hf_quant is None:
            m_rev = re.search(r"--revision\s+([0-9a-f]{40})", y_bytes.decode("utf-8", "replace"))
            if m_rev:
                rev = m_rev.group(1)
                hf_url = f"https://huggingface.co/{MODEL}/raw/{rev}/config.json"
                st_hf, _, hf_bytes = _fetch(hf_url)
                if st_hf == 200:
                    hf_quant = {
                        "revision": rev,
                        "quantization_config": json.loads(hf_bytes).get("quantization_config"),
                    }

    # 6. Public OpenRouter :tee metadata + standard NEAR gateway 404 check
    st_404, _, _ = _fetch(OR_NEAR_404)
    st_or, or_hdrs, or_body = _fetch(OR_TEE_ENDPOINTS)
    or_ep = json.loads(or_body)["data"]["endpoints"][0] if st_or == 200 else {}

    summary = {
        "bundle_bytes_ecdsa": len(raw_ec),
        "gateway_tdx_ok": gw_res.ok,
        "gateway_qe_mrsigner_ok": gw_res.checks.get("qe_mrsigner_matches"),
        "gateway_fmspc": gw_res.pck_extensions.fmspc_hex if gw_res.pck_extensions else None,
        "ohttp_ed25519_tdx_chained": True,
        "model_nodes": len(nodes),
        "total_hopper_gpus": total_gpus,
        "unique_gpu_certs": len(unique_gpu_certs),
        "shared_app_ids": len(app_ids),
        "distinct_compose_hashes": len(compose_hashes),
        "compose_manager_hotswapped_nodes": hot_swapped_nodes,
        "attested_yaml_verified": yaml_verified,
        "hf_checkpoint_quant": hf_quant,
        "openrouter_cloud_near_ai_attest_http": st_404,
        "openrouter_tee_server_header": or_hdrs.get("server"),
        "openrouter_tee_quantization": or_ep.get("quantization"),
        "openrouter_tee_has_temperature_param": "temperature"
        in (or_ep.get("supported_parameters") or []),
        "openrouter_tee_has_seed_param": "seed" in (or_ep.get("supported_parameters") or []),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
