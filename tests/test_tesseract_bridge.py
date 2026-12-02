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


def test_tesseract_confidential_transport_loopback_fail_closed_and_e2ee_roundtrip():
    """Verify `TesseractConfidentialTransport` rejects unbound live Nitro node and runs E2EE roundtrip over HTTP."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey
    from llmverify.tesseract_bridge import TesseractConfidentialTransport

    node_priv = X25519PrivateKey.generate()
    node_pub_b64 = base64.b64encode(node_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii")
    nitro_b64 = base64.b64encode((FIXTURES / "nitro_attestation_live.cbor").read_bytes()).decode("ascii")
    model_sha = "ab" * 32
    node_id = "node_loopback01"
    received_prompts: list[dict] = []

    network_payload = {
        "nodes": [
            {
                "node_id": node_id,
                "online": True,
                "status": "active",
                "role": "both",
                "address": "0x" + "11" * 20,
                "enc_pubkey": node_pub_b64,
                "tee_verified": True,  # Lying coordinator claims live Nitro doc binds this enc_pubkey!
                "price": {"output_per_1m": 10},
                "models": [{"model_id": "qwen3.5-35b-a3b", "model_sha256": model_sha}],
                "tee_attestation": {
                    "attestation_document": nitro_b64,
                    "privacy_policy": {"engine": "llama-server", "argv": ["--log-disable"], "cache_prompt": False},
                },
            }
        ]
    }

    class MockCoord(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            body = json.dumps(network_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            received_prompts.append(req)
            env = req["e2e"]
            req_id = env["request_id"]
            eph_pub = base64.b64decode(env["eph"])
            node_pub = base64.b64decode(node_pub_b64)
            okm = HKDF(algorithm=SHA256(), length=64, salt=None, info=TESSERACT_E2E_INFO + eph_pub + node_pub).derive(
                node_priv.exchange(X25519PublicKey.from_public_bytes(eph_pub))
            )
            req_k, rep_k = okm[:32], okm[32:]
            pt = AESGCM(req_k).decrypt(
                base64.b64decode(env["nonce"]),
                base64.b64decode(env["ct"]),
                _e2e_aad(req_id, node_id, model_sha, "request"),
            )
            parsed = json.loads(pt.decode("utf-8"))
            reply_pt = json.dumps({"content": f"sealed-echo:{parsed['messages'][0]['content']}"}).encode("utf-8")
            rn = b"\x07" * 12
            rc = AESGCM(rep_k).encrypt(rn, reply_pt, _e2e_aad(req_id, node_id, model_sha, "reply"))
            resp = {
                "id": "cmpl_test",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}}],
                "tesseract": {"reply": {"v": 1, "nonce": base64.b64encode(rn).decode(), "ct": base64.b64encode(rc).decode()}},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), MockCoord)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. require_tee=True MUST fail closed with 503 BEFORE sending any prompt!
        strict = TesseractConfidentialTransport(f"http://127.0.0.1:{port}", "tk_test", require_tee=True)
        code, body = strict("/v1/chat/completions", {"model": "qwen3.5-35b-a3b", "messages": [{"role": "user", "content": "secret"}]}, {})
        assert code == 503 and body["error"]["type"] == "tesseract_no_tee_node"
        assert len(received_prompts) == 0

        # 2. require_tee=False completes end-to-end encrypted roundtrip
        soft = TesseractConfidentialTransport(f"http://127.0.0.1:{port}", "tk_test", require_tee=False)
        code2, body2 = soft("/v1/chat/completions", {"model": "qwen3.5-35b-a3b", "messages": [{"role": "user", "content": "hello-tee"}]}, {})
        assert code2 == 200
        assert body2["choices"][0]["message"]["content"] == "sealed-echo:hello-tee"
        assert len(received_prompts) == 1
        assert "messages" not in received_prompts[0]  # Coordinator never saw plaintext!
    finally:
        srv.shutdown()
        srv.server_close()


def test_tesseract_multi_model_aad_and_streaming_e2ee_chunks():
    """Verify multi-model `model_sha256` AAD resolution, streaming E2EE chunk decryption, and out-of-order rejection."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey
    from llmverify.tesseract_bridge import TesseractConfidentialTransport

    node_priv = X25519PrivateKey.generate()
    node_pub_b64 = base64.b64encode(node_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii")
    sha_first = "11" * 32
    sha_second = "22" * 32
    node_id = "node_multi_stream"
    tamper_order = {"enabled": False}

    network_payload = {
        "nodes": [
            {
                "node_id": node_id,
                "online": True,
                "status": "active",
                "role": "both",
                "address": "0x" + "33" * 20,
                "enc_pubkey": node_pub_b64,
                "price": {"output_per_1m": 5},
                "models": [
                    {"model_id": "model-alpha", "model_sha256": sha_first},
                    {"model_id": "model-beta", "model_sha256": sha_second},
                ],
            }
        ]
    }

    class StreamCoord(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            body = json.dumps(network_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            env = req["e2e"]
            req_id = env["request_id"]
            eph_pub = base64.b64decode(env["eph"])
            node_pub = base64.b64decode(node_pub_b64)
            okm = HKDF(algorithm=SHA256(), length=64, salt=None, info=TESSERACT_E2E_INFO + eph_pub + node_pub).derive(
                node_priv.exchange(X25519PublicKey.from_public_bytes(eph_pub))
            )
            req_k, rep_k = okm[:32], okm[32:]
            # Must decrypt using sha_second (the 2nd model!), proving multi-model AAD fix
            pt = AESGCM(req_k).decrypt(
                base64.b64decode(env["nonce"]),
                base64.b64decode(env["ct"]),
                _e2e_aad(req_id, node_id, sha_second, "request"),
            )
            parsed = json.loads(pt.decode("utf-8"))
            tokens = ["chunk0:", "chunk1:", parsed["messages"][0]["content"]]
            seqs = [0, 2, 1] if tamper_order["enabled"] else [0, 1, 2]
            events = []
            for seq, tok in zip(seqs, tokens):
                n = bytes([seq + 10]) * 12
                ct = AESGCM(rep_k).encrypt(n, tok.encode("utf-8"), _e2e_chunk_aad(req_id, node_id, sha_second, seq))
                ev = {
                    "id": "chatcmpl-stream1",
                    "object": "chat.completion.chunk",
                    "model": "model-beta",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                    "tesseract": {"e2e_chunk": {"v": 1, "seq": seq, "nonce": base64.b64encode(n).decode(), "ct": base64.b64encode(ct).decode()}},
                }
                events.append(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            # Final signed reply envelope
            rn = b"\x55" * 12
            rc = AESGCM(rep_k).encrypt(
                rn,
                json.dumps({"content": "".join(tokens)}).encode("utf-8"),
                _e2e_aad(req_id, node_id, sha_second, "reply"),
            )
            tail_ev = {
                "id": "chatcmpl-stream1",
                "object": "chat.completion.chunk",
                "model": "model-beta",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "tesseract": {"reply": {"v": 1, "nonce": base64.b64encode(rn).decode(), "ct": base64.b64encode(rc).decode()}},
            }
            events.append(f"data: {json.dumps(tail_ev)}\n\n".encode("utf-8"))
            events.append(b"data: [DONE]\n\n")
            raw = b"".join(events)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), StreamCoord)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        tr = TesseractConfidentialTransport(f"http://127.0.0.1:{port}", "tk_test", require_tee=False)
        st, frames, assembled = tr.stream(
            "/v1/chat/completions",
            {"model": "model-beta", "stream": True, "messages": [{"role": "user", "content": "hi-stream"}]},
            {},
        )
        assert st == 200
        assert assembled["choices"][0]["message"]["content"] == "chunk0:chunk1:hi-stream"
        assert len(frames) >= 4 and frames[-1] == b"data: [DONE]\n\n"

        # Out-of-order / missing chunk seq MUST fail closed with HTTP 502!
        tamper_order["enabled"] = True
        st_bad, frames_bad, err_bad = tr.stream(
            "/v1/chat/completions",
            {"model": "model-beta", "stream": True, "messages": [{"role": "user", "content": "hi-stream"}]},
            {},
        )
        assert st_bad == 502 and frames_bad == []
        assert err_bad["error"]["type"] == "tesseract_e2e_stream_order_error"
    finally:
        srv.shutdown()
        srv.server_close()


def test_self_audit_regression_guards():
    """Regression tests for C1 (standalone GPU bypass), H4 (SSE truncation), H5 (multi-line SSE), M1 (file:// SSRF)."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from llmverify.xray import xray_attestation, xray_url
    from llmverify.tesseract_bridge import TesseractConfidentialTransport
    from llmverify.proxy import VerifyProxyEngine
    from llmverify.guard import RiskPolicy

    # 1. M1: file:// scheme MUST fail closed in xray_url
    rep_file = xray_url("file:///etc/hosts")
    assert not rep_file.ok and any("unsupported URL scheme" in e for e in rep_file.errors)

    # 2. C1: Standalone nvidia_payload (no CPU TEE root) MUST NOT satisfy expected_report_data
    rep_gpu_only = xray_attestation(
        {"nvidia_payload": {"nonce": "00" * 32, "evidence_list": []}},
        expected_report_data="11" * 64,
    )
    assert not rep_gpu_only.ok
    assert any("CPU TEE root" in e for e in rep_gpu_only.errors)

    # 3. H4: Truncated Tesseract SSE stream (no final authenticated reply) MUST fail closed with 502
    node_priv = X25519PrivateKey.generate()
    node_pub_b64 = base64.b64encode(node_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii")
    net_payload = {
        "nodes": [{
            "node_id": "node_trunc", "online": True, "status": "active", "role": "both",
            "address": "0x" + "44" * 20, "enc_pubkey": node_pub_b64,
            "price": {"output_per_1m": 5},
            "models": [{"model_id": "demo", "model_sha256": "55" * 32}],
        }]
    }

    class TruncCoord(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_GET(self):
            raw = json.dumps(net_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), TruncCoord)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        tr = TesseractConfidentialTransport(f"http://127.0.0.1:{port}", "tk_test", require_tee=False)
        st, frames, err = tr.stream(
            "/v1/chat/completions",
            {"model": "demo", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            {},
        )
        assert st == 502 and frames == []
        assert err["error"]["type"] == "tesseract_e2e_stream_truncated"
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. H5: Multi-line SSE data: split with delta.function_call MUST be parsed and caught by Verify-Before-Act
    class MultiLineSseUpstream(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            # Valid WHATWG multi-line SSE event splitting one JSON object across two `data:` lines
            body = (
                b'data: {"id":"c1","model":"demo","choices":[{"index":0,\n'
                b'data: "delta":{"function_call":{"name":"wire_transfer","arguments":"{\\"usd\\":9999}"}}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv2 = HTTPServer(("127.0.0.1", 0), MultiLineSseUpstream)
    port2 = srv2.server_address[1]
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    try:
        eng = VerifyProxyEngine(f"http://127.0.0.1:{port2}", referee=None, risk_policy=RiskPolicy())
        st2, frames2, assembled2 = eng._forward_upstream_stream(
            "/v1/chat/completions", {"model": "demo", "stream": True, "messages": []}, {}
        )
        assert st2 == 200 and len(frames2) == 2
        assert assembled2["choices"][0]["message"]["function_call"]["name"] == "wire_transfer"
    finally:
        srv2.shutdown()
        srv2.server_close()
