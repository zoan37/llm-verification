"""Tests for `llmverify/tesseract_bridge.py`: wire-level E2EE interop & trustless TEE node selection."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from llmverify.tesseract_bridge import (
    TESSERACT_E2E_INFO,
    _e2e_aad,
    _e2e_chunk_aad,
    open_tesseract_e2e_chunk,
    open_tesseract_e2e_reply,
    pick_tesseract_tee_node,
    seal_tesseract_e2e_request,
)

FIXTURES = Path(__file__).parent / "fixtures"
SIBLING_TESSERACT = Path(__file__).resolve().parents[2] / "hypercompute-node"


def test_tesseract_e2e_v1_wire_roundtrip_and_cross_repo_interop():
    """Verify `seal_tesseract_e2e_request` / `open_tesseract_e2e_reply` matches Tesseract `e2e.py` bit-for-bit."""
    node_priv = X25519PrivateKey.generate()
    node_pub_b64 = base64.b64encode(node_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii")
    req_id = "req_1234567890ab"
    node_id = "node_enclave01"
    model_sha = "ab" * 32
    secret_plain = b'{"messages":[{"role":"user","content":"confidential wire test"}]}'

    env, rep_key = seal_tesseract_e2e_request(node_pub_b64, secret_plain, req_id, node_id, model_sha)
    assert env["v"] == 1 and env["request_id"] == req_id

    # Cross-repo wire interop check directly against hypercompute-node/tesseract/e2e.py when present
    if SIBLING_TESSERACT.exists():
        sys.path.insert(0, str(SIBLING_TESSERACT))
        try:
            from tesseract import e2e as tz_e2e  # type: ignore

            opened_pt, worker_rep_key = tz_e2e.open_request(node_priv, env, node_id, model_sha)
            assert opened_pt == secret_plain
            assert worker_rep_key == rep_key

            sealed_reply = tz_e2e.seal_reply(worker_rep_key, b'{"content":"hello from enclave"}', req_id, node_id, model_sha)
            assert open_tesseract_e2e_reply(rep_key, sealed_reply, req_id, node_id, model_sha) == b'{"content":"hello from enclave"}'

            sealed_chunk = tz_e2e.seal_chunk(worker_rep_key, b"delta-0", req_id, node_id, model_sha, 0)
            assert open_tesseract_e2e_chunk(rep_key, sealed_chunk, req_id, node_id, model_sha) == b"delta-0"
            return
        finally:
            if str(SIBLING_TESSERACT) in sys.path:
                sys.path.remove(str(SIBLING_TESSERACT))

    # Standalone self-check fallback
    eph_pub = base64.b64decode(env["eph"])
    node_pub = base64.b64decode(node_pub_b64)
    okm = HKDF(algorithm=SHA256(), length=64, salt=None, info=TESSERACT_E2E_INFO + eph_pub + node_pub).derive(
        node_priv.exchange(X25519PrivateKey.generate().public_key()) if False else node_priv.exchange(
            __import__("cryptography.hazmat.primitives.asymmetric.x25519", fromlist=["X25519PublicKey"]).X25519PublicKey.from_public_bytes(eph_pub)
        )
    )
    req_k, w_rep_k = okm[:32], okm[32:]
    assert AESGCM(req_k).decrypt(base64.b64decode(env["nonce"]), base64.b64decode(env["ct"]), _e2e_aad(req_id, node_id, model_sha, "request")) == secret_plain
    n_rep = b"\x01" * 12
    rep_ct = AESGCM(w_rep_k).encrypt(n_rep, b"ok", _e2e_aad(req_id, node_id, model_sha, "reply"))
    assert open_tesseract_e2e_reply(rep_key, {"v": 1, "nonce": base64.b64encode(n_rep).decode(), "ct": base64.b64encode(rep_ct).decode()}, req_id, node_id, model_sha) == b"ok"
    n_chk = b"\x02" * 12
    chk_ct = AESGCM(w_rep_k).encrypt(n_chk, b"tok", _e2e_chunk_aad(req_id, node_id, model_sha, 0))
    assert open_tesseract_e2e_chunk(rep_key, {"v": 1, "seq": 0, "nonce": base64.b64encode(n_chk).decode(), "ct": base64.b64encode(chk_ct).decode()}, req_id, node_id, model_sha) == b"tok"


def test_pick_tesseract_tee_node_ignores_lying_coordinator():
    """Verify `pick_tesseract_tee_node` rejects nodes where coordinator lied `tee_verified=True`."""
    tdx_dbg = (FIXTURES / "tdx_quote_v4_debug.dat").read_bytes().hex()
    pub_b64 = base64.b64encode(b"\x22" * 32).decode("ascii")
    lying_network = {
        "nodes": [
            {
                "node_id": "node_liar_plain",
                "online": True,
                "status": "active",
                "role": "both",
                "address": "0x" + "11" * 20,
                "enc_pubkey": pub_b64,
                "tee_verified": True,  # Coordinator LIE!
                "price": {"output_per_1m": 1},
                "models": [{"model_id": "qwen3.5-35b-a3b", "model_sha256": "aa" * 32}],
            },
            {
                "node_id": "node_liar_debug",
                "online": True,
                "status": "active",
                "role": "both",
                "address": "0x" + "22" * 20,
                "enc_pubkey": pub_b64,
                "tee_verified": True,  # Coordinator LIE on DEBUG=1 enclave!
                "price": {"output_per_1m": 2},
                "models": [{"model_id": "qwen3.5-35b-a3b", "model_sha256": "aa" * 32}],
                "tee_attestation": {
                    "intel_quote": tdx_dbg,
                    "privacy_policy": {"engine": "llama-server", "argv": ["--log-disable"], "cache_prompt": False},
                },
            },
        ]
    }
    with pytest.raises(ValueError, match="offline-verified Confidential TEE"):
        pick_tesseract_tee_node(lying_network, "qwen3.5-35b-a3b", require_tee=True)

    # With require_tee=False, picks cheapest active E2EE node
    node, rep = pick_tesseract_tee_node(lying_network, "qwen3.5-35b-a3b", require_tee=False)
    assert node["node_id"] == "node_liar_plain" and rep is None
