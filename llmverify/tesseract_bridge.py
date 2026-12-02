"""Zero-Trust E2EE + 4-Root TEE Bridge from `llmverify` to Tesseract (`llmverify/tesseract_bridge.py`).

Allows any `llmverify` client or `VerifyProxyEngine` to route standard OpenAI
`/v1/chat/completions` requests to a staked Tesseract Confidential-TEE / Confidential-Exact
worker over the exact `tesseract-e2e-v1` wire protocol (X25519 + HKDF-SHA256 + AES-256-GCM)
while verifying the worker's raw silicon attestation (TDX, Nitro, SEV-SNP, NVIDIA GPU SPDM)
locally offline via `llmverify.xray` — NEVER trusting the coordinator's `tee_verified` flag!
"""

from __future__ import annotations

import base64
import datetime
import json
import os
import secrets
import urllib.parse
import urllib.request
from typing import Any, Dict, Mapping, Optional, Tuple

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from .tee import _NO_REDIRECT_OPENER
from .xray import XrayReport, xray_attestation

TESSERACT_E2E_VERSION = 1
TESSERACT_E2E_INFO = b"tesseract-e2e-v1"
_MAX_TESSERACT_STREAM_BYTES = 16 * 1024 * 1024


def _b64e(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(text, validate=True)


def _e2e_aad(request_id: str, node_id: str, model_sha256: str, direction: str) -> bytes:
    return json.dumps(
        [TESSERACT_E2E_VERSION, direction, request_id, node_id, model_sha256.lower()],
        separators=(",", ":"),
    ).encode("utf-8")


def _e2e_chunk_aad(request_id: str, node_id: str, model_sha256: str, seq: int) -> bytes:
    return json.dumps(
        [TESSERACT_E2E_VERSION, "chunk", int(seq), request_id, node_id, model_sha256.lower()],
        separators=(",", ":"),
    ).encode("utf-8")


def _derive_keys(shared: bytes, eph_pub: bytes, node_pub: bytes) -> Tuple[bytes, bytes]:
    okm = HKDF(algorithm=SHA256(), length=64, salt=None, info=TESSERACT_E2E_INFO + eph_pub + node_pub).derive(shared)
    return okm[:32], okm[32:]


def seal_tesseract_e2e_request(
    node_pub_b64: str,
    plaintext: bytes,
    request_id: str,
    node_id: str,
    model_sha256: str,
) -> Tuple[Dict[str, Any], bytes]:
    """Seal a prompt payload to a Tesseract worker's X25519 `enc_pubkey` (`tesseract-e2e-v1`)."""
    node_pub = _b64d(node_pub_b64)
    if len(node_pub) != 32:
        raise ValueError("node_pub_b64 must decode to exact 32-byte X25519 public key")
    eph = X25519PrivateKey.generate()
    eph_pub = eph.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    req_key, rep_key = _derive_keys(eph.exchange(X25519PublicKey.from_public_bytes(node_pub)), eph_pub, node_pub)
    nonce = os.urandom(12)
    ct = AESGCM(req_key).encrypt(nonce, plaintext, _e2e_aad(request_id, node_id, model_sha256, "request"))
    env = {
        "v": TESSERACT_E2E_VERSION,
        "request_id": request_id,
        "eph": _b64e(eph_pub),
        "nonce": _b64e(nonce),
        "ct": _b64e(ct),
    }
    return env, rep_key


def open_tesseract_e2e_reply(
    rep_key: bytes,
    env: Mapping[str, Any],
    request_id: str,
    node_id: str,
    model_sha256: str,
) -> bytes:
    """Open an encrypted reply envelope sealed by a Tesseract worker."""
    if env.get("v") is not None and env.get("v") != TESSERACT_E2E_VERSION:
        raise ValueError("unsupported tesseract reply envelope version")
    nonce = _b64d(str(env["nonce"]))
    if len(nonce) != 12:
        raise ValueError("invalid reply nonce length")
    return AESGCM(rep_key).decrypt(nonce, _b64d(str(env["ct"])), _e2e_aad(request_id, node_id, model_sha256, "reply"))


def open_tesseract_e2e_chunk(
    rep_key: bytes,
    env: Mapping[str, Any],
    request_id: str,
    node_id: str,
    model_sha256: str,
) -> bytes:
    """Open one sequence-bound live streamed AES-256-GCM delta chunk from a Tesseract worker."""
    if env.get("v") != TESSERACT_E2E_VERSION:
        raise ValueError("unsupported tesseract chunk envelope version")
    seq = int(env["seq"])
    nonce = _b64d(str(env["nonce"]))
    if len(nonce) != 12:
        raise ValueError("invalid chunk nonce length")
    return AESGCM(rep_key).decrypt(
        nonce,
        _b64d(str(env["ct"])),
        _e2e_chunk_aad(request_id, node_id, model_sha256, seq),
    )


def pick_tesseract_tee_node(
    network_payload: Mapping[str, Any],
    model_query: str,
    *,
    require_tee: bool = True,
    require_gpu_binding: bool = True,
    now_utc: Optional[datetime.datetime] = None,
) -> Tuple[Dict[str, Any], Optional[XrayReport]]:
    """Select the cheapest idle Tesseract worker for `model_query`, verifying TEE hardware offline.

    Completely ignores the coordinator's self-reported `tee_verified` boolean when `require_tee=True`:
    runs `llmverify.xray.xray_attestation(node)` directly on each candidate's raw `tee_attestation`
    and verifies the `tesseract-tee-v1` `report_data` commitment to `(address, enc_pubkey, model_sha256)`.
    """
    q = str(model_query or "").strip().lower()
    candidates = []
    for n in network_payload.get("nodes") or []:
        if not isinstance(n, Mapping):
            continue
        if not n.get("online") or n.get("status") != "active" or (n.get("role") or "both") == "referee":
            continue
        if not n.get("enc_pubkey"):
            continue
        matched_sha = None
        for m in n.get("models") or []:
            mid = str(m.get("model_id") or "").lower()
            msha = str(m.get("model_sha256") or "").lower()
            if q in (mid, msha) or (q and q in mid):
                matched_sha = m.get("model_sha256")
                break
        if not matched_sha:
            continue
        candidates.append((dict(n), str(matched_sha)))

    # Sort idle first, then cheapest output ask
    candidates.sort(
        key=lambda item: (
            1 if item[0].get("busy") else 0,
            int(((item[0].get("price") or {}).get("output_per_1m")) or 10**12),
        )
    )

    eff_now = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    for node, matched_sha in candidates:
        if require_tee:
            rep = xray_attestation(
                node,
                source=f"tesseract:{node.get('node_id')}",
                expected_model_sha256=matched_sha,
                require_gpu_binding=require_gpu_binding,
                now_utc=eff_now,
            )
            if not rep.ok:
                continue
            return node, rep
        rep = (
            xray_attestation(
                node,
                source=f"tesseract:{node.get('node_id')}",
                expected_model_sha256=matched_sha,
                require_gpu_binding=require_gpu_binding,
                now_utc=eff_now,
            )
            if node.get("tee_attestation")
            else None
        )
        return node, (rep if (rep and rep.ok) else None)

    raise ValueError(
        f"no {'offline-verified Confidential TEE ' if require_tee else ''}Tesseract worker online for model {model_query!r}"
    )


def _match_model_sha(node: Mapping[str, Any], model_query: str) -> str:
    """Resolve the exact `model_sha256` matching `model_query` on a (possibly multi-model) Tesseract node."""
    q = str(model_query or "").strip().lower()
    models_list = node.get("models") or []
    for m in models_list:
        if not isinstance(m, Mapping):
            continue
        mid = str(m.get("model_id") or "").lower()
        msha = str(m.get("model_sha256") or "").lower()
        if q in (mid, msha) or (q and q in mid):
            return str(m.get("model_sha256") or "")
    if models_list and isinstance(models_list[0], Mapping):
        return str(models_list[0].get("model_sha256") or "")
    return ""


class TesseractConfidentialTransport:
    """Drop-in `upstream_transport` for `VerifyProxyEngine` routing to Tesseract Confidential TEE nodes."""

    def __init__(
        self,
        coordinator_url: str,
        api_key: str,
        *,
        require_tee: bool = True,
        require_gpu_binding: bool = True,
        timeout_s: float = 120.0,
    ):
        self.coordinator_url = coordinator_url.rstrip("/")
        self.api_key = api_key
        self.require_tee = bool(require_tee)
        self.require_gpu_binding = bool(require_gpu_binding)
        self.timeout_s = float(timeout_s)
        self.last_node_id: Optional[str] = None
        self.last_xray: Optional[XrayReport] = None

    def _http_json(self, path: str, payload: Optional[dict] = None) -> dict:
        full_url = self.coordinator_url + path
        parsed = urllib.parse.urlsplit(full_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"unsupported coordinator URL scheme: {parsed.scheme!r}")
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.api_key}", "User-Agent": "llmverify-tesseract-bridge/1.0"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(full_url, data=data, headers=headers, method="POST" if data else "GET")
        with _NO_REDIRECT_OPENER.open(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read(4_000_000).decode("utf-8"))

    def _prepare_sealed_call(
        self, body: dict, *, stream: bool
    ) -> Tuple[Optional[Tuple[int, dict]], Optional[Tuple[dict, str, str, bytes, dict]]]:
        net = self._http_json("/api/network")
        model = str(body.get("model") or "")
        try:
            node, xray_rep = pick_tesseract_tee_node(
                net,
                model,
                require_tee=self.require_tee,
                require_gpu_binding=self.require_gpu_binding,
            )
        except ValueError as exc:
            return (503, {"error": {"type": "tesseract_no_tee_node", "message": str(exc)}}), None

        self.last_node_id = str(node["node_id"])
        self.last_xray = xray_rep
        model_sha = _match_model_sha(node, model)
        req_id = secrets.token_hex(12)
        plain = json.dumps(
            {"messages": body.get("messages") or [], "enable_thinking": bool(body.get("enable_thinking"))},
            separators=(",", ":"),
        ).encode("utf-8")
        env, rep_key = seal_tesseract_e2e_request(node["enc_pubkey"], plain, req_id, node["node_id"], model_sha)
        call_body = {
            "model": model,
            "node_id": node["node_id"],
            "e2e": env,
            "require_tee": self.require_tee,
            "stream": bool(stream),
            **{k: body[k] for k in ("max_tokens", "temperature", "seed", "top_p", "min_p", "top_k") if body.get(k) is not None},
        }
        return None, (node, model_sha, req_id, rep_key, call_body)

    def __call__(self, _path: str, body: dict, _headers: dict) -> Tuple[int, dict]:
        err, prepared = self._prepare_sealed_call(body, stream=False)
        if err is not None or prepared is None:
            return err or (503, {"error": {"type": "tesseract_no_tee_node", "message": "no node available"}})
        node, model_sha, req_id, rep_key, call_body = prepared
        res = self._http_json("/v1/chat/completions", call_body)
        t = res.get("tesseract") or {}
        trace = json.loads(open_tesseract_e2e_reply(rep_key, t["reply"], req_id, node["node_id"], model_sha).decode("utf-8"))
        res["choices"][0]["message"] = {"role": "assistant", "content": trace.get("content", "")}
        return 200, res

    def stream(self, _path: str, body: dict, _headers: dict) -> Tuple[int, list, dict]:
        """Streaming SSE E2EE transport: decrypts `tesseract.e2e_chunk` frames with monotonic `seq` checking."""
        err, prepared = self._prepare_sealed_call(body, stream=True)
        if err is not None or prepared is None:
            st, payload = err or (503, {"error": {"type": "tesseract_no_tee_node", "message": "no node available"}})
            return st, [], payload
        node, model_sha, req_id, rep_key, call_body = prepared

        data = json.dumps(call_body).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": "llmverify-tesseract-bridge/1.0",
        }
        stream_url = self.coordinator_url + "/v1/chat/completions"
        parsed_u = urllib.parse.urlsplit(stream_url)
        if parsed_u.scheme not in ("http", "https") or not parsed_u.netloc:
            return 502, [], {"error": {"type": "tesseract_invalid_url", "message": f"unsupported scheme {parsed_u.scheme!r}"}}
        req = urllib.request.Request(stream_url, data=data, headers=headers, method="POST")
        frames: list[bytes] = []
        parts: list[str] = []
        seen_nonces: set[bytes] = set()
        expected_seq = 0
        total_bytes = 0
        last_meta: dict[str, Any] = {"id": f"chatcmpl-{req_id}", "model": call_body["model"]}
        final_verified: Optional[str] = None
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=self.timeout_s) as resp:
                for raw_line in resp:
                    total_bytes += len(raw_line)
                    if total_bytes > _MAX_TESSERACT_STREAM_BYTES:
                        return 502, [], {
                            "error": {
                                "type": "tesseract_e2e_stream_too_large",
                                "message": "encrypted SSE stream exceeded maximum size limit",
                            }
                        }
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if not payload or payload == "[DONE]":
                        continue
                    ev = json.loads(payload)
                    if not isinstance(ev, Mapping):
                        return 502, [], {"error": {"type": "tesseract_e2e_stream_error", "message": "non-object SSE event"}}
                    if ev.get("id"):
                        last_meta["id"] = ev["id"]
                    if ev.get("model"):
                        last_meta["model"] = ev["model"]
                    t = ev.get("tesseract") or {}
                    if isinstance(t.get("e2e_chunk"), Mapping):
                        chk = t["e2e_chunk"]
                        seq = int(chk.get("seq", -1))
                        if seq != expected_seq:
                            return 502, [], {
                                "error": {
                                    "type": "tesseract_e2e_stream_order_error",
                                    "message": f"out-of-order or missing E2EE chunk seq={seq} (expected {expected_seq})",
                                }
                            }
                        chk_nonce = _b64d(str(chk["nonce"]))
                        if len(chk_nonce) != 12 or chk_nonce in seen_nonces:
                            return 502, [], {
                                "error": {
                                    "type": "tesseract_e2e_nonce_reuse",
                                    "message": "duplicate or invalid 12-byte chunk nonce",
                                }
                            }
                        seen_nonces.add(chk_nonce)
                        expected_seq += 1
                        pt = open_tesseract_e2e_chunk(rep_key, chk, req_id, node["node_id"], model_sha).decode("utf-8")
                        parts.append(pt)
                        out_chunk = {
                            "id": last_meta["id"],
                            "object": "chat.completion.chunk",
                            "model": last_meta["model"],
                            "choices": [{"index": 0, "delta": {"content": pt}, "finish_reason": None}],
                        }
                        frames.append(f"data: {json.dumps(out_chunk)}\n\n".encode("utf-8"))
                    elif isinstance(t.get("reply"), Mapping):
                        rep_nonce = _b64d(str(t["reply"]["nonce"]))
                        if len(rep_nonce) != 12 or rep_nonce in seen_nonces:
                            return 502, [], {
                                "error": {
                                    "type": "tesseract_e2e_nonce_reuse",
                                    "message": "duplicate or invalid 12-byte reply nonce",
                                }
                            }
                        seen_nonces.add(rep_nonce)
                        trace = json.loads(
                            open_tesseract_e2e_reply(rep_key, t["reply"], req_id, node["node_id"], model_sha).decode("utf-8")
                        )
                        final_verified = str(trace.get("content", ""))
        except Exception as exc:
            return 502, [], {"error": {"type": "tesseract_e2e_stream_error", "message": str(exc)}}

        if final_verified is None:
            return 502, [], {
                "error": {
                    "type": "tesseract_e2e_stream_truncated",
                    "message": "encrypted SSE stream ended before final authenticated E2EE reply envelope",
                }
            }
        streamed_text = "".join(parts)
        if not final_verified.startswith(streamed_text):
            return 502, [], {
                "error": {
                    "type": "tesseract_e2e_stream_mismatch",
                    "message": "decrypted stream chunks do not match final signed E2EE reply",
                }
            }
        tail = final_verified[len(streamed_text):]
        if tail:
            parts.append(tail)
            frames.append(
                f"data: {json.dumps({'id': last_meta['id'], 'object': 'chat.completion.chunk', 'model': last_meta['model'], 'choices': [{'index': 0, 'delta': {'content': tail}, 'finish_reason': None}]})}\n\n".encode("utf-8")
            )
        full_text = "".join(parts)
        frames.append(
            f"data: {json.dumps({'id': last_meta['id'], 'object': 'chat.completion.chunk', 'model': last_meta['model'], 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n".encode("utf-8")
        )
        frames.append(b"data: [DONE]\n\n")
        assembled = {
            **last_meta,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}],
        }
        return 200, frames, assembled
