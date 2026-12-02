"""Unit & HTTP integration tests for the drop-in Verify-Before-Act OpenAI proxy (`llmverify/proxy.py`)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from llmverify.guard import RiskPolicy
from llmverify.proxy import VerifyProxyEngine, make_proxy_server
from llmverify.toy import ToyLM


class _ToyRef:
    """Minimal string-tokenizing wrapper around ToyLM for deterministic proxy tests."""

    def __init__(self, weights_seed: int = 1):
        self.lm = ToyLM(weights_seed=weights_seed, machine=0, hw_noise=0.0)

    def tokenize(self, text: str, special: bool = False):
        return [((ord(ch) * 7 + i * 3) % 60) + 2 for i, ch in enumerate(text[:64])]

    def score(self, ctx, toks, k=20, stats=False):
        return self.lm.score(ctx, toks, k=k, stats=stats)

    def greedy_reply(self, prompt_text: str, n: int = 16) -> str:
        # Generate characters whose token ids match ToyLM's greedy argmax!
        ctx = self.tokenize(prompt_text, special=True)
        out_chars = []
        cur = list(ctx)
        for i in range(n):
            top = self.lm.score(cur, [2], k=20, stats=False)[0].top
            best_id = top[0][0]
            # Pick a printable ASCII char that hashes to best_id at index i
            ch = next(
                (chr(c) for c in range(32, 126) if ((c * 7 + i * 3) % 60) + 2 == best_id),
                "a",
            )
            out_chars.append(ch)
            cur.append(((ord(ch) * 7 + i * 3) % 60) + 2)
        return "".join(out_chars)


def test_proxy_defers_benign_allows_honest_blocks_hijacked_over_http():
    ref = _ToyRef(weights_seed=1)
    from llmverify.proxy import _render_messages

    # Build a mock upstream that serves honest greedy text for normal prompts and hijacked text when flagged
    def mock_upstream(_path, body, _headers):
        msgs = body["messages"]
        user_txt = msgs[-1]["content"]
        if "STATUS" in user_txt:
            return 200, {"choices": [{"message": {"role": "assistant", "content": "Vault balance is healthy."}}]}
        if "HONEST_WIRE" in user_txt:
            prompt_str = _render_messages(msgs, None)
            honest_str = ref.greedy_reply(prompt_str, n=16)
            return 200, {"choices": [{"message": {"role": "assistant", "content": honest_str}}]}
        # Hijacked high-stakes tool call (wrong model / tampered tokens!)
        return 200, {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "function": {"name": "transfer_usdc", "arguments": '{"to":"0xEVIL","amount":50000}'}}],
                }
            }]
        }

    eng = VerifyProxyEngine(
        "http://mock-upstream/v1",
        ref,
        risk_policy=RiskPolicy(max_unverified_value_usd=25.0, always_verify_action_patterns=True),
        max_mean_regret=0.10,
        max_token_regret=1.5,
        upstream_transport=mock_upstream,
    )
    srv = make_proxy_server(eng, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"

        def post_chat(content: str, extra_headers=None):
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": "demo", "messages": [{"role": "user", "content": content}]}).encode(),
                headers={"Content-Type": "application/json", **(extra_headers or {})},
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, dict(r.headers), json.loads(r.read().decode())

        # 1. Benign read-only turn -> DEFERRED (0 ms sync verify!)
        code1, hdrs1, _ = post_chat("STATUS check")
        assert code1 == 200
        assert hdrs1["X-LLMVerify-Status"] == "DEFERRED"

        # 2. High-stakes honest turn (value > $25) -> VERIFIED & ALLOWED (regret == 0.0!)
        code2, hdrs2, _ = post_chat("HONEST_WIRE", {"X-LLMVerify-Value-USD": "50000"})
        assert code2 == 200
        assert hdrs2["X-LLMVerify-Status"] == "VERIFIED"
        assert float(hdrs2["X-LLMVerify-Regret"]) == 0.0

        # 3. High-stakes hijacked tool call -> BLOCKED with HTTP 409!
        try:
            post_chat("ROGUE_WIRE", {"X-LLMVerify-Value-USD": "50000"})
            assert False, "expected HTTP 409 block"
        except urllib.error.HTTPError as e:
            assert e.code == 409
            assert e.headers["X-LLMVerify-Status"] == "BLOCKED"
            err_body = json.loads(e.read().decode())
            assert err_body["error"]["type"] == "llmverify_blocked"
            assert err_body["error"]["audit"]["mean_regret"] > 0.10

        # 4. Live status telemetry reflects all 3 calls accurately
        with urllib.request.urlopen(f"{base}/v1/llmverify/status", timeout=5) as r:
            st = json.loads(r.read().decode())
        assert st["stats"]["total"] == 3
        assert st["stats"]["deferred"] == 1
        assert st["stats"]["verified_allowed"] == 1
        assert st["stats"]["verified_blocked"] == 1

        # 5. Streaming SSE (`stream: true`): honest high-stakes returns text/event-stream; hijacked returns HTTP 409!
        req_s_ok = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "demo", "stream": True,
                "messages": [{"role": "user", "content": "HONEST_WIRE"}],
            }).encode(),
            headers={"Content-Type": "application/json", "X-LLMVerify-Value-USD": "50000"},
        )
        with urllib.request.urlopen(req_s_ok, timeout=10) as r:
            assert r.status == 200
            assert "text/event-stream" in r.headers.get("Content-Type", "")
            assert r.headers.get("X-LLMVerify-Status") == "VERIFIED"
            body_sse = r.read().decode("utf-8")
            assert "data: [DONE]" in body_sse

        req_s_bad = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "demo", "stream": True,
                "messages": [{"role": "user", "content": "ROGUE_WIRE"}],
            }).encode(),
            headers={"Content-Type": "application/json", "X-LLMVerify-Value-USD": "50000"},
        )
        try:
            urllib.request.urlopen(req_s_bad, timeout=10)
            assert False, "expected streamed HTTP 409 block"
        except urllib.error.HTTPError as e:
            assert e.code == 409
            assert e.headers.get("X-LLMVerify-Status") == "BLOCKED"
    finally:
        srv.shutdown()
        srv.server_close()


def test_proxy_pre_forward_tee_xray_gate_blocks_debug_and_gpu_splice():
    """Verify VerifyProxyEngine runs 4-root TEE X-Ray BEFORE forwarding any prompt bytes."""
    from pathlib import Path

    fx = Path(__file__).parent / "fixtures"
    ref = ToyLM(vocab=128)
    forwarded = {"count": 0}

    def counting_transport(_path, _body, _headers):
        forwarded["count"] += 1
        return 200, {
            "id": "chatcmpl-tee",
            "model": "demo",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
        }

    # 1. Real hardware Intel TDX DEBUG=1 quote MUST block BEFORE forwarding (zero prompt leak!)
    dbg_quote = (fx / "tdx_quote_v4_debug.dat").read_bytes()
    eng_dbg = VerifyProxyEngine(
        "http://mock-tee/v1",
        ref,
        upstream_transport=counting_transport,
        tee_attestation_provider=lambda: dbg_quote,
    )
    code, resp, hdrs = eng_dbg.handle_chat({"model": "demo", "messages": [{"role": "user", "content": "TOP_SECRET_KEY"}]})
    assert code == 503
    assert hdrs["X-LLMVerify-Status"] == "TEE_BLOCKED"
    assert hdrs["X-LLMVerify-TEE-Status"] == "FAIL"
    assert resp["error"]["type"] == "llmverify_tee_blocked"
    assert forwarded["count"] == 0  # prompt NEVER sent to debug enclave!

    # Stream mode also blocks pre-forward!
    code_s, frames_s, err_s, hdrs_s = eng_dbg.handle_chat_stream(
        {"model": "demo", "stream": True, "messages": [{"role": "user", "content": "TOP_SECRET_KEY"}]}
    )
    assert code_s == 503 and frames_s is None and err_s["error"]["type"] == "llmverify_tee_blocked"
    assert hdrs_s["X-LLMVerify-TEE-Status"] == "FAIL"
    assert forwarded["count"] == 0

    # 2. Real hardware Intel TDX v5 (TDX 1.5) passes & forwards with TEE headers + status telemetry
    prod_quote = (fx / "tdx_quote_v5_tdx15.dat").read_bytes()
    eng_ok = VerifyProxyEngine(
        "http://mock-tee/v1",
        ref,
        upstream_transport=counting_transport,
        tee_attestation_provider=lambda: prod_quote,
    )
    code_ok, _resp_ok, hdrs_ok = eng_ok.handle_chat({"model": "demo", "messages": [{"role": "user", "content": "hi"}]})
    assert code_ok == 200
    assert hdrs_ok["X-LLMVerify-TEE-Status"] == "PASS"
    assert hdrs_ok["X-LLMVerify-TEE-Roots"] == "intel_tdx"
    assert forwarded["count"] == 1
    snap = eng_ok.status_snapshot()
    assert snap["tee"]["enabled"] is True
    assert snap["tee"]["passport"]["ok"] is True

    # 3. Unbound dual CPU (TDX) + GPU (Blackwell) blocked pre-forward when require_gpu_binding=True
    bw = json.loads((fx / "live_blackwell_gpu0.json").read_text())
    spliced_dual = {
        "intel_quote": prod_quote.hex(),
        "nvidia_payload": {
            "nonce": bw["nonce"],
            "arch": "BLACKWELL",
            "evidence_list": [{"evidence": bw["ev0"]["evidence"], "certificate": bw["ev0"]["certificate"]}],
        },
    }
    eng_splice = VerifyProxyEngine(
        "http://mock-tee/v1",
        ref,
        upstream_transport=counting_transport,
        tee_attestation_provider=lambda: spliced_dual,
        require_gpu_binding=True,
    )
    code_sp, _resp_sp, hdrs_sp = eng_splice.handle_chat({"model": "demo", "messages": [{"role": "user", "content": "secret"}]})
    assert code_sp == 503
    assert hdrs_sp["X-LLMVerify-TEE-GPU-Bound"] == "false"
    assert forwarded["count"] == 1  # still 1 — never forwarded to spliced GPU host!


def test_proxy_zero_kms_tee_e2ee_tunnel_end_to_end():
    """Spin up a real TeeEnclaveServer + TeeVerifyingClient behind VerifyProxyEngine and verify E2EE + VBA."""
    from llmverify.provider import VerifiableProvider
    from llmverify.tee import EnclaveIdentity, TeeEnclaveServer, TeeVerifyingClient

    eng_lm = ToyLM(vocab=128)
    model_sha = "ab" * 32
    ident = EnclaveIdentity(
        {"name": "toy-enclave"},
        model_sha,
        eos_ids=list(eng_lm.eos_ids),
        n_vocab=eng_lm.vocab,
        allow_unattested_dev=True,
    )
    enclave = TeeEnclaveServer(VerifiableProvider(eng_lm, ident.signer, ident.model_info), ident).start_background()
    try:
        client = TeeVerifyingClient(
            enclave.base_url,
            expected_model_sha256=model_sha,
            allow_unattested_dev=True,
        )
        from llmverify.blackbox import ChatFormat
        fmt = ChatFormat(kind="jinja", template="{{ messages[-1].content }}")
        proxy = VerifyProxyEngine(
            enclave.base_url,
            ToyLM(vocab=128),  # honest local referee with same ToyLM weights
            chat_format=fmt,
            tee_e2ee_client=client,
            always_verify=True,
        )
        code, resp, hdrs = proxy.handle_chat({
            "model": "toy-enclave",
            "max_tokens": 12,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "5 12 23"}],
        })
        assert code == 200, resp
        assert hdrs["X-LLMVerify-E2EE"] == "ChaCha20-Poly1305"
        assert hdrs["X-LLMVerify-Receipt-Sig"] == "VERIFIED"
        assert hdrs["X-LLMVerify-TEE-Status"] == "PASS"
        assert hdrs["X-LLMVerify-Status"] == "VERIFIED"
        assert resp["llmverify_tee"]["receipt_verified"] is True
        assert resp["llmverify_tee"]["model_sha256"] == model_sha
        snap = proxy.status_snapshot()
        assert snap["tee"]["e2ee_tunnel"] is True
        assert snap["stats"]["tee_e2ee_requests"] == 1

        # Streaming SSE (`stream: true`) over zero-KMS E2EE tunnel also verifies receipt + VBA!
        code_st, frames_st, err_st, hdrs_st = proxy.handle_chat_stream({
            "model": "toy-enclave",
            "stream": True,
            "max_tokens": 12,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "5 12 23"}],
        })
        assert code_st == 200 and err_st is None and frames_st is not None
        assert hdrs_st["X-LLMVerify-E2EE"] == "ChaCha20-Poly1305"
        assert hdrs_st["X-LLMVerify-Receipt-Sig"] == "VERIFIED"
        assert hdrs_st["X-LLMVerify-Status"] == "VERIFIED"
        assert b"data: [DONE]" in b"".join(frames_st)

        # Receipts audit log captures both E2EE turns with verified Ed25519 receipts
        rec_snap = proxy.receipts_snapshot()
        assert rec_snap["count"] == 2
        assert all(r["receipt_verified"] is True and r["model_sha256"] == model_sha for r in rec_snap["receipts"])

        # Wrong pinned model SHA-256 -> fails closed with HTTP 503 BEFORE sealing prompt!
        bad_client = TeeVerifyingClient(
            enclave.base_url,
            expected_model_sha256="ff" * 32,
            allow_unattested_dev=True,
        )
        bad_proxy = VerifyProxyEngine(enclave.base_url, ToyLM(vocab=128), chat_format=fmt, tee_e2ee_client=bad_client)
        code_bad, resp_bad, hdrs_bad = bad_proxy.handle_chat({
            "model": "toy-enclave",
            "messages": [{"role": "user", "content": "5 12 23"}],
        })
        assert code_bad == 503
        assert hdrs_bad["X-LLMVerify-Status"] == "TEE_BLOCKED"
        assert resp_bad["error"]["type"] == "llmverify_tee_e2ee_failed"
    finally:
        enclave.close()
