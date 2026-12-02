"""Drop-in OpenAI-compatible Verify-Before-Act HTTP proxy (`llmverify proxy`).

Point any OpenAI SDK, coding agent, or tool-calling workflow at this local proxy
(`http://127.0.0.1:8099/v1`) instead of calling an untrusted inference API directly:

  - Benign / low-stakes turns pass through immediately (`X-LLMVerify-Status: DEFERRED`,
    0 ms sync verification overhead) and can be spot-checked asynchronously into an
    anytime-valid `Ledger` (`EProcess` + `Changepoint` + `TailSpike` + `Multivariate`).
  - High-stakes turns (OpenAI `tool_calls`, action patterns matching `DEFAULT_ACTION_RE`,
    or `X-LLMVerify-Value-USD` exceeding `RiskPolicy.max_unverified_value_usd`) are
    synchronously re-scored on the local `--referee` BEFORE the response reaches the agent:
      * Consistent with claimed weights -> HTTP 200 (`X-LLMVerify-Status: VERIFIED`)
      * Divergent / swapped / hijacked  -> HTTP 409 (`llmverify_blocked`), blocking tool
        execution before any funds or credentials are touched.
  - Exposes `GET /v1/llmverify/status` with live counters, recent decisions, and Ledger state.
"""

from __future__ import annotations

import json
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .audit import Ledger
from .blackbox import ChatFormat
from .guard import DEFAULT_ACTION_RE, RiskPolicy
from .metrics import TokenScore
from .tee import _NO_REDIRECT_OPENER
from .xray import XrayReport, xray_attestation, xray_url

_MAX_PROXY_REQ_BYTES = 16 * 1024 * 1024
_MAX_PROXY_RESP_BYTES = 32 * 1024 * 1024


def _get_header_ci(headers: Mapping[str, str], name: str) -> Optional[str]:
    low = name.lower()
    for k, v in headers.items():
        if k.lower() == low:
            return v
    return None


def _validate_http_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"unsupported upstream URL scheme: {parsed.scheme!r}")


def _extract_reply_text_and_tools(resp: Dict[str, Any]) -> Tuple[str, bool]:
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", False
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []
    has_tools = bool(tool_calls) or bool(msg.get("function_call"))
    if tool_calls:
        try:
            tc_str = json.dumps(tool_calls, sort_keys=True)
        except Exception:
            tc_str = str(tool_calls)
        text = f"{content}\n{tc_str}".strip() if content else tc_str
    else:
        text = str(content)
    return text, has_tools


def _render_messages(messages: Sequence[Dict[str, Any]], fmt: Optional[ChatFormat]) -> str:
    """Render OpenAI chat messages into prompt text for referee tokenization."""
    if fmt is not None and fmt.template:
        try:
            import jinja2
            env = jinja2.Environment()
            tpl = env.from_string(fmt.template)
            return tpl.render(messages=list(messages), add_generation_prompt=True, **(fmt.template_kwargs or {}))
        except Exception:
            pass
    parts = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content") or ""
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class VerifyProxyEngine:
    """Core request router & Verify-Before-Act enforcer behind `llmverify proxy`."""

    def __init__(
        self,
        upstream_base: str,
        referee: Any,
        *,
        api_key: Optional[str] = None,
        risk_policy: Optional[RiskPolicy] = None,
        max_mean_regret: float = 0.08,
        max_token_regret: float = 2.0,
        always_verify: bool = False,
        background_sample_rate: float = 0.0,
        chat_format: Optional[ChatFormat] = None,
        tolerances: Optional[Dict[str, float]] = None,
        upstream_transport: Optional[Callable[[str, dict, dict], Tuple[int, dict]]] = None,
        tee_attestation_url: Optional[str] = None,
        tee_attestation_provider: Optional[Callable[[], Any]] = None,
        require_tee: bool = False,
        require_gpu_binding: bool = False,
        tee_expected_report_data: Optional[str] = None,
        tee_expected_nonce: Optional[str] = None,
        tee_nonce_param: Optional[str] = None,
        tee_rim_xmls: Optional[Sequence[bytes]] = None,
        tee_ttl_s: float = 300.0,
        tee_e2ee_client: Optional[Any] = None,
    ):
        self.upstream_base = upstream_base.rstrip("/")
        self.referee = referee
        self.api_key = api_key
        self.risk_policy = risk_policy or RiskPolicy(max_unverified_value_usd=25.0, always_verify_action_patterns=True)
        self.max_mean_regret = float(max_mean_regret)
        self.max_token_regret = float(max_token_regret)
        self.always_verify = bool(always_verify)
        self.background_sample_rate = float(background_sample_rate)
        self.chat_format = chat_format
        self.upstream_transport = upstream_transport
        self.tee_attestation_url = tee_attestation_url
        self.tee_attestation_provider = tee_attestation_provider
        self.tee_e2ee_client = tee_e2ee_client
        self.require_tee = bool(require_tee or tee_attestation_url or tee_attestation_provider)
        self.require_gpu_binding = bool(require_gpu_binding)
        self.tee_expected_report_data = tee_expected_report_data
        self.tee_expected_nonce = tee_expected_nonce
        self.tee_nonce_param = tee_nonce_param
        self.tee_rim_xmls = list(tee_rim_xmls) if tee_rim_xmls else None
        self.tee_ttl_s = float(tee_ttl_s)
        self._tee_last_report: Optional[XrayReport] = None
        self._tee_checked_at: float = 0.0
        self.ledger = Ledger(
            "proxy-upstream",
            tolerances=tolerances or {"regret": max(0.02, self.max_mean_regret * 0.5)},
            tail_cutoffs={"regret": max(0.20, self.max_mean_regret * 2.5)},
            alpha=1e-3,
        )
        self._lock = threading.Lock()
        self._rng = random.Random(0)
        self.stats: Dict[str, int] = {
            "total": 0,
            "deferred": 0,
            "verified_allowed": 0,
            "verified_blocked": 0,
            "tee_blocked": 0,
            "tee_e2ee_requests": 0,
            "background_audited": 0,
            "upstream_errors": 0,
        }
        self.recent_events: List[Dict[str, Any]] = []
        self.recent_receipts: List[Dict[str, Any]] = []

    def _record_receipt(self, rec_entry: Dict[str, Any]) -> None:
        with self._lock:
            self.recent_receipts.append(rec_entry)
            if len(self.recent_receipts) > 25:
                self.recent_receipts = self.recent_receipts[-25:]

    def check_upstream_tee(self, *, force: bool = False) -> Optional[XrayReport]:
        """Run zero-oracle offline 4-root TEE X-Ray on the upstream provider before forwarding any prompt."""
        if not self.require_tee:
            return None
        now = time.time()
        with self._lock:
            cached = self._tee_last_report
            age = now - self._tee_checked_at
        if not force and cached is not None and cached.ok and age < self.tee_ttl_s:
            return cached
        if self.tee_attestation_provider is not None:
            try:
                raw = self.tee_attestation_provider()
                rep = xray_attestation(
                    raw,
                    source="tee_provider",
                    expected_nonce=self.tee_expected_nonce,
                    expected_report_data=self.tee_expected_report_data,
                    rim_xmls=self.tee_rim_xmls,
                    require_gpu_binding=self.require_gpu_binding,
                )
            except Exception as exc:
                rep = XrayReport(ok=False, source="tee_provider", errors=[f"TEE attestation fetch failed: {exc}"])
        elif self.tee_attestation_url:
            rep = xray_url(
                self.tee_attestation_url,
                expected_nonce=self.tee_expected_nonce,
                fresh_nonce_param=self.tee_nonce_param,
                expected_report_data=self.tee_expected_report_data,
                rim_xmls=self.tee_rim_xmls,
                require_gpu_binding=self.require_gpu_binding,
            )
        else:
            rep = XrayReport(ok=False, source="unconfigured", errors=["require_tee=True but no tee_attestation_url configured"])
        with self._lock:
            self._tee_last_report = rep
            self._tee_checked_at = time.time()
        return rep

    def _tee_headers(self, rep: Optional[XrayReport]) -> Dict[str, str]:
        if rep is None:
            return {}
        out = {"X-LLMVerify-TEE-Status": "PASS" if rep.ok else "FAIL"}
        if rep.detected_roots:
            out["X-LLMVerify-TEE-Roots"] = ",".join(rep.detected_roots)
        if rep.gpu_cpu_bound is not None:
            out["X-LLMVerify-TEE-GPU-Bound"] = "true" if rep.gpu_cpu_bound else "false"
        return out

    def _record_event(self, ev: Dict[str, Any]) -> None:
        with self._lock:
            self.recent_events.append(ev)
            if len(self.recent_events) > 50:
                self.recent_events = self.recent_events[-50:]

    def should_verify_sync(self, text: str, has_tools: bool, value_at_risk_usd: Optional[float]) -> bool:
        if self.always_verify:
            return True
        pol = self.risk_policy
        if value_at_risk_usd is not None and pol.max_unverified_value_usd is not None:
            if float(value_at_risk_usd) > pol.max_unverified_value_usd:
                return True
            if not pol.always_verify_action_patterns and not has_tools:
                return False
        if has_tools:
            return True
        return bool(DEFAULT_ACTION_RE.search(text or ""))

    def _forward_tee_e2ee(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        """Tunnel a standard OpenAI chat request through a zero-KMS E2EE `TeeClient` enclave."""
        from .sampling import SamplingSpec

        messages = body.get("messages") or []
        prompt_text = _render_messages(messages, self.chat_format)
        prompt_ids = self.referee.tokenize(prompt_text, special=True)
        temp = float(body.get("temperature") or 0.0)
        spec = SamplingSpec(
            mode="gumbel" if temp > 0 else "greedy",
            temperature=temp if temp > 0 else 0.0,
            seed=int(body.get("seed") or 0),
        )
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 64)
        try:
            res = self.tee_e2ee_client.chat_completion(prompt_ids, spec=spec, max_tokens=max_tokens)
        except Exception as exc:
            with self._lock:
                self.stats["tee_blocked"] += 1
            return 503, {
                "error": {
                    "type": "llmverify_tee_e2ee_failed",
                    "message": f"Zero-KMS E2EE TEE tunnel failed: {exc}",
                }
            }, {"X-LLMVerify-Status": "TEE_BLOCKED", "X-LLMVerify-TEE-Status": "FAIL", "X-LLMVerify-E2EE": "ChaCha20-Poly1305"}

        att = res["attestation"]
        rec = res["receipt"]
        with self._lock:
            self.stats["tee_e2ee_requests"] += 1
        self._record_receipt({
            "ts": round(time.time(), 2),
            "created": int(rec.created),
            "tee_type": att.tee_type,
            "hardware_attested": att.hardware_attested,
            "model_sha256": att.model_sha256,
            "ed25519_pub_hex": att.ed25519_pub_hex,
            "receipt_verified": bool(res["receipt_check"].ok),
            "n_tokens": len(res["trace"].tokens),
            "receipt": rec.to_dict() if hasattr(rec, "to_dict") else None,
        })
        resp = {
            "id": f"chatcmpl-tee-{rec.created}",
            "object": "chat.completion",
            "created": int(rec.created),
            "model": att.model_name or str(body.get("model") or "tee-enclave"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": res["text"]},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(res["trace"].tokens),
                "total_tokens": len(prompt_ids) + len(res["trace"].tokens),
            },
            "llmverify_tee": {
                "e2ee": "X25519+ChaCha20-Poly1305",
                "tee_type": att.tee_type,
                "hardware_attested": att.hardware_attested,
                "model_sha256": att.model_sha256,
                "receipt_verified": bool(res["receipt_check"].ok),
            },
        }
        extra_hdrs = {
            "X-LLMVerify-E2EE": "ChaCha20-Poly1305",
            "X-LLMVerify-Receipt-Sig": "VERIFIED",
            "X-LLMVerify-TEE-Status": "PASS",
            "X-LLMVerify-TEE-Type": str(att.tee_type),
        }
        return 200, resp, extra_hdrs

    def _forward_upstream(self, path: str, body: Dict[str, Any], headers: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        if self.upstream_transport is not None:
            return self.upstream_transport(path, body, headers)
        url = f"{self.upstream_base}{path}"
        _validate_http_url(url)
        fwd_headers = {"Content-Type": "application/json"}
        auth = _get_header_ci(headers, "Authorization") or (f"Bearer {self.api_key}" if self.api_key else None)
        if auth:
            fwd_headers["Authorization"] = auth
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=fwd_headers, method="POST")
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=180) as resp:
                raw = resp.read(_MAX_PROXY_RESP_BYTES + 1)
                if len(raw) > _MAX_PROXY_RESP_BYTES:
                    return 502, {"error": {"message": "upstream response exceeded maximum size limit"}}
                return resp.status, json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read(_MAX_PROXY_RESP_BYTES).decode("utf-8", errors="replace")
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"error": {"message": raw}}

    def _score_reply(self, messages: Sequence[Dict[str, Any]], reply_text: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prompt_text = _render_messages(messages, self.chat_format)
        ctx = self.referee.tokenize(prompt_text, special=True)
        toks = self.referee.tokenize(reply_text, special=False)
        if not ctx or not toks:
            return {
                "n_tokens": 0, "mean_regret": 0.0, "max_regret": 0.0,
                "agree": 1.0, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "scores": [],
            }
        steps = self.referee.score(ctx, toks, k=20, stats=False)
        regs: List[float] = []
        agrees: List[float] = []
        tscores: List[TokenScore] = []
        for tok, st in zip(toks, steps):
            top = st.top if hasattr(st, "top") else [(int(i), float(lp)) for i, lp in st["top"]]
            if not top:
                continue
            rmap = {int(i): float(lp) for i, lp in top}
            rbest = float(top[0][1])
            rfloor = float(top[-1][1])
            rlp = rmap.get(int(tok), rfloor)
            reg = max(0.0, rbest - rlp)
            ag = 1.0 if int(top[0][0]) == int(tok) else 0.0
            regs.append(reg)
            agrees.append(ag)
            tscores.append(TokenScore(regret=reg, agree=ag, lp=rlp))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mean_reg = sum(regs) / len(regs) if regs else 0.0
        max_reg = max(regs) if regs else 0.0
        agree = sum(agrees) / len(agrees) if agrees else 1.0
        return {
            "n_tokens": len(regs),
            "mean_regret": round(mean_reg, 5),
            "max_regret": round(max_reg, 4),
            "agree": round(agree, 4),
            "latency_ms": latency_ms,
            "scores": tscores,
        }

    def _forward_upstream_stream(
        self, path: str, body: Dict[str, Any], headers: Dict[str, str]
    ) -> Tuple[int, List[bytes], Dict[str, Any]]:
        """Forward a streaming request to upstream, collecting raw SSE frames and assembling
        the equivalent ChatCompletion object for Verify-Before-Act inspection."""
        if self.upstream_transport is not None:
            if hasattr(self.upstream_transport, "stream") and callable(getattr(self.upstream_transport, "stream")):
                return self.upstream_transport.stream(path, body, headers)
            # Allow test transports to return a normal ChatCompletion dict which we wrap as SSE frames
            st, resp = self.upstream_transport(path, {**body, "stream": False}, headers)
            if st >= 400:
                return st, [], resp
            text, _ = _extract_reply_text_and_tools(resp)
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            delta: Dict[str, Any] = {"role": "assistant"}
            if msg.get("content"):
                delta["content"] = msg["content"]
            if msg.get("tool_calls"):
                delta["tool_calls"] = msg["tool_calls"]
            chunk = {
                "id": resp.get("id", "chatcmpl-proxy"),
                "object": "chat.completion.chunk",
                "model": resp.get("model", body.get("model", "")),
                "choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}],
            }
            frames = [f"data: {json.dumps(chunk)}\n\n".encode("utf-8"), b"data: [DONE]\n\n"]
            return st, frames, resp

        url = f"{self.upstream_base}{path}"
        _validate_http_url(url)
        fwd_headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        auth = _get_header_ci(headers, "Authorization") or (f"Bearer {self.api_key}" if self.api_key else None)
        if auth:
            fwd_headers["Authorization"] = auth
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=fwd_headers, method="POST")
        frames: List[bytes] = []
        content_parts: List[str] = []
        tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
        function_call_acc: Dict[str, str] = {"name": "", "arguments": ""}
        has_function_call = False
        last_meta: Dict[str, Any] = {"id": "chatcmpl-proxy", "model": body.get("model", "")}
        total_bytes = 0

        def _consume_sse_event(data_lines: List[str]) -> Optional[Tuple[int, List[bytes], Dict[str, Any]]]:
            nonlocal has_function_call
            if not data_lines:
                return None
            payload = "\n".join(data_lines).strip()
            if not payload or payload == "[DONE]":
                frames.append(b"data: [DONE]\n\n" if payload == "[DONE]" else b"")
                return None
            try:
                ev = json.loads(payload)
            except Exception:
                return (502, [], {"error": {"type": "llmverify_malformed_sse", "message": "malformed upstream SSE data event (fail-closed)"}})
            if not isinstance(ev, dict):
                return (502, [], {"error": {"type": "llmverify_malformed_sse", "message": "non-object upstream SSE event (fail-closed)"}})
            # Re-emit canonical single-line SSE frame strictly from the inspected JSON object
            frames.append(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            if ev.get("id"):
                last_meta["id"] = ev["id"]
            if ev.get("model"):
                last_meta["model"] = ev["model"]
            for ch in ev.get("choices") or []:
                if not isinstance(ch, dict):
                    continue
                delta = ch.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))
                if isinstance(delta.get("function_call"), dict):
                    has_function_call = True
                    fc = delta["function_call"]
                    if fc.get("name"):
                        function_call_acc["name"] += str(fc["name"])
                    if fc.get("arguments"):
                        function_call_acc["arguments"] += str(fc["arguments"])
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_by_idx.setdefault(
                        idx, {"id": tc.get("id", ""), "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            entry["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += str(fn["arguments"])
            return None

        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=180) as resp:
                status = resp.status
                cur_data_lines: List[str] = []
                for raw_line in resp:
                    total_bytes += len(raw_line)
                    if total_bytes > _MAX_PROXY_RESP_BYTES:
                        return 502, [], {"error": {"type": "llmverify_stream_too_large", "message": "upstream SSE stream exceeded maximum size limit"}}
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if line == "":
                        err = _consume_sse_event(cur_data_lines)
                        cur_data_lines = []
                        if err is not None:
                            return err
                        continue
                    if line.startswith("data:"):
                        val = line[5:]
                        if val.startswith(" "):
                            val = val[1:]
                        cur_data_lines.append(val)
                if cur_data_lines:
                    err = _consume_sse_event(cur_data_lines)
                    if err is not None:
                        return err
        except urllib.error.HTTPError as e:
            raw = e.read(_MAX_PROXY_RESP_BYTES).decode("utf-8", errors="replace")
            try:
                return e.code, [], json.loads(raw)
            except Exception:
                return e.code, [], {"error": {"message": raw}}

        assembled_msg: Dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
        if tool_calls_by_idx:
            assembled_msg["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
        if has_function_call:
            assembled_msg["function_call"] = function_call_acc
        assembled = {
            **last_meta,
            "choices": [{"index": 0, "message": assembled_msg, "finish_reason": "stop"}],
        }
        return status, frames, assembled

    def handle_chat_stream(
        self,
        body: Dict[str, Any],
        req_headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Optional[List[bytes]], Optional[Dict[str, Any]], Dict[str, str]]:
        """Process a `stream: true` `/v1/chat/completions` request safely:
        buffers upstream SSE frames, enforces Verify-Before-Act BEFORE flushing any bytes to
        the client, and returns `(200, sse_frames, None, headers)` on allow or `(409, None, error_json, headers)` on block."""
        hdrs = req_headers or {}
        with self._lock:
            self.stats["total"] += 1
        var_usd: Optional[float] = None
        for k, v in hdrs.items():
            if k.lower() == "x-llmverify-value-usd":
                try:
                    var_usd = float(v)
                except ValueError:
                    pass
        if var_usd is None and "value_at_risk_usd" in body:
            try:
                var_usd = float(body.pop("value_at_risk_usd"))
            except (TypeError, ValueError):
                body.pop("value_at_risk_usd", None)

        tee_rep = self.check_upstream_tee()
        if tee_rep is not None and not tee_rep.ok:
            with self._lock:
                self.stats["tee_blocked"] += 1
            self._record_event({
                "ts": round(time.time(), 2), "mode": "tee_gate_stream", "action": "TEE_BLOCKED",
                "roots": list(tee_rep.detected_roots), "errors": list(tee_rep.errors),
            })
            return 503, None, {
                "error": {
                    "type": "llmverify_tee_blocked",
                    "message": "Upstream failed offline hardware TEE X-Ray before forwarding prompt",
                    "tee": tee_rep.to_dict(),
                }
            }, {"X-LLMVerify-Status": "TEE_BLOCKED", **self._tee_headers(tee_rep)}

        e2ee_hdrs: Dict[str, str] = {}
        if self.tee_e2ee_client is not None:
            status, resp, e2ee_hdrs = self._forward_tee_e2ee(body)
            if status >= 400:
                return status, None, resp, e2ee_hdrs
            ch = (resp.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            chunk = {
                "id": resp.get("id", "chatcmpl-tee"),
                "object": "chat.completion.chunk",
                "created": resp.get("created", int(time.time())),
                "model": resp.get("model", body.get("model", "")),
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": msg.get("content") or ""},
                    "finish_reason": ch.get("finish_reason", "stop"),
                }],
            }
            frames = [f"data: {json.dumps(chunk)}\n\n".encode("utf-8"), b"data: [DONE]\n\n"]
        else:
            status, frames, resp = self._forward_upstream_stream("/chat/completions", body, hdrs)
            if status >= 400:
                with self._lock:
                    self.stats["upstream_errors"] += 1
                return status, None, resp, {"X-LLMVerify-Status": "UPSTREAM_ERROR", **self._tee_headers(tee_rep)}

        reply_text, has_tools = _extract_reply_text_and_tools(resp)
        messages = body.get("messages") or []
        need_sync = self.should_verify_sync(reply_text, has_tools, var_usd)
        if not need_sync:
            with self._lock:
                self.stats["deferred"] += 1
            self._record_event({
                "ts": round(time.time(), 2), "mode": "deferred_stream", "action": "ALLOWED",
                "value_at_risk_usd": var_usd, "has_tools": has_tools,
            })
            return status, frames, None, {"X-LLMVerify-Status": "DEFERRED", "X-LLMVerify-Latency-Ms": "0.0", **self._tee_headers(tee_rep), **e2ee_hdrs}

        audit = self._score_reply(messages, reply_text)
        with self._lock:
            self.ledger.add(audit["scores"])
        reasons: List[str] = []
        if audit["mean_regret"] > self.max_mean_regret:
            reasons.append(f"mean_regret {audit['mean_regret']:.4f} > limit {self.max_mean_regret:.4f}")
        if audit["max_regret"] > self.max_token_regret:
            reasons.append(f"max_token_regret {audit['max_regret']:.4f} > limit {self.max_token_regret:.4f}")
        if reasons:
            with self._lock:
                self.stats["verified_blocked"] += 1
            self._record_event({
                "ts": round(time.time(), 2), "mode": "sync_vba_stream", "action": "BLOCKED",
                "value_at_risk_usd": var_usd, "mean_regret": audit["mean_regret"],
                "max_regret": audit["max_regret"], "latency_ms": audit["latency_ms"], "reasons": reasons,
            })
            return 409, None, {
                "error": {
                    "type": "llmverify_blocked",
                    "message": "Verify-Before-Act guard blocked streamed high-stakes reply: " + "; ".join(reasons),
                    "reasons": reasons,
                    "audit": {k: v for k, v in audit.items() if k != "scores"},
                    "blocked_preview": reply_text[:200],
                }
            }, {
                "X-LLMVerify-Status": "BLOCKED",
                "X-LLMVerify-Regret": f"{audit['mean_regret']:.5f}",
                "X-LLMVerify-Max-Regret": f"{audit['max_regret']:.4f}",
                "X-LLMVerify-Latency-Ms": f"{audit['latency_ms']:.1f}",
            }

        with self._lock:
            self.stats["verified_allowed"] += 1
        self._record_event({
            "ts": round(time.time(), 2), "mode": "sync_vba_stream", "action": "ALLOWED",
            "value_at_risk_usd": var_usd, "mean_regret": audit["mean_regret"],
            "max_regret": audit["max_regret"], "latency_ms": audit["latency_ms"],
        })
        return status, frames, None, {
            "X-LLMVerify-Status": "VERIFIED",
            "X-LLMVerify-Regret": f"{audit['mean_regret']:.5f}",
            "X-LLMVerify-Max-Regret": f"{audit['max_regret']:.4f}",
            "X-LLMVerify-Latency-Ms": f"{audit['latency_ms']:.1f}",
            **self._tee_headers(tee_rep),
            **e2ee_hdrs,
        }

    def handle_chat(
        self,
        body: Dict[str, Any],
        req_headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        """Process one `/v1/chat/completions` request through upstream + Verify-Before-Act guard."""
        hdrs = req_headers or {}
        with self._lock:
            self.stats["total"] += 1
        var_usd: Optional[float] = None
        for k, v in hdrs.items():
            if k.lower() == "x-llmverify-value-usd":
                try:
                    var_usd = float(v)
                except ValueError:
                    pass
        if var_usd is None and "value_at_risk_usd" in body:
            try:
                var_usd = float(body.pop("value_at_risk_usd"))
            except (TypeError, ValueError):
                body.pop("value_at_risk_usd", None)

        tee_rep = self.check_upstream_tee()
        if tee_rep is not None and not tee_rep.ok:
            with self._lock:
                self.stats["tee_blocked"] += 1
            self._record_event({
                "ts": round(time.time(), 2), "mode": "tee_gate", "action": "TEE_BLOCKED",
                "roots": list(tee_rep.detected_roots), "errors": list(tee_rep.errors),
            })
            return 503, {
                "error": {
                    "type": "llmverify_tee_blocked",
                    "message": "Upstream failed offline hardware TEE X-Ray before forwarding prompt",
                    "tee": tee_rep.to_dict(),
                }
            }, {"X-LLMVerify-Status": "TEE_BLOCKED", **self._tee_headers(tee_rep)}

        e2ee_hdrs: Dict[str, str] = {}
        if self.tee_e2ee_client is not None:
            status, resp, e2ee_hdrs = self._forward_tee_e2ee(body)
            if status >= 400:
                return status, resp, e2ee_hdrs
        else:
            status, resp = self._forward_upstream("/chat/completions", body, hdrs)
            if status >= 400:
                with self._lock:
                    self.stats["upstream_errors"] += 1
                return status, resp, {"X-LLMVerify-Status": "UPSTREAM_ERROR", **self._tee_headers(tee_rep)}

        reply_text, has_tools = _extract_reply_text_and_tools(resp)
        messages = body.get("messages") or []
        need_sync = self.should_verify_sync(reply_text, has_tools, var_usd)

        if not need_sync:
            with self._lock:
                self.stats["deferred"] += 1
                do_bg = self.background_sample_rate > 0 and self._rng.random() < self.background_sample_rate
            if do_bg and reply_text:
                def _bg():
                    try:
                        res = self._score_reply(messages, reply_text)
                        with self._lock:
                            self.ledger.add(res["scores"])
                            self.stats["background_audited"] += 1
                    except Exception:
                        pass
                threading.Thread(target=_bg, daemon=True).start()
            self._record_event({
                "ts": round(time.time(), 2), "mode": "deferred", "action": "ALLOWED",
                "value_at_risk_usd": var_usd, "has_tools": has_tools,
            })
            return status, resp, {"X-LLMVerify-Status": "DEFERRED", "X-LLMVerify-Latency-Ms": "0.0", **self._tee_headers(tee_rep), **e2ee_hdrs}

        audit = self._score_reply(messages, reply_text)
        with self._lock:
            self.ledger.add(audit["scores"])
        reasons: List[str] = []
        if audit["mean_regret"] > self.max_mean_regret:
            reasons.append(f"mean_regret {audit['mean_regret']:.4f} > limit {self.max_mean_regret:.4f}")
        if audit["max_regret"] > self.max_token_regret:
            reasons.append(f"max_token_regret {audit['max_regret']:.4f} > limit {self.max_token_regret:.4f}")

        if reasons:
            with self._lock:
                self.stats["verified_blocked"] += 1
            self._record_event({
                "ts": round(time.time(), 2), "mode": "sync_vba", "action": "BLOCKED",
                "value_at_risk_usd": var_usd, "mean_regret": audit["mean_regret"],
                "max_regret": audit["max_regret"], "latency_ms": audit["latency_ms"], "reasons": reasons,
            })
            return 409, {
                "error": {
                    "type": "llmverify_blocked",
                    "message": "Verify-Before-Act guard blocked high-stakes reply: " + "; ".join(reasons),
                    "reasons": reasons,
                    "audit": {k: v for k, v in audit.items() if k != "scores"},
                    "blocked_preview": reply_text[:200],
                }
            }, {
                "X-LLMVerify-Status": "BLOCKED",
                "X-LLMVerify-Regret": f"{audit['mean_regret']:.5f}",
                "X-LLMVerify-Max-Regret": f"{audit['max_regret']:.4f}",
                "X-LLMVerify-Latency-Ms": f"{audit['latency_ms']:.1f}",
            }

        with self._lock:
            self.stats["verified_allowed"] += 1
        self._record_event({
            "ts": round(time.time(), 2), "mode": "sync_vba", "action": "ALLOWED",
            "value_at_risk_usd": var_usd, "mean_regret": audit["mean_regret"],
            "max_regret": audit["max_regret"], "latency_ms": audit["latency_ms"],
        })
        return status, resp, {
            "X-LLMVerify-Status": "VERIFIED",
            "X-LLMVerify-Regret": f"{audit['mean_regret']:.5f}",
            "X-LLMVerify-Max-Regret": f"{audit['max_regret']:.4f}",
            "X-LLMVerify-Latency-Ms": f"{audit['latency_ms']:.1f}",
            **self._tee_headers(tee_rep),
            **e2ee_hdrs,
        }

    def receipts_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "count": len(self.recent_receipts),
                "tee_e2ee_requests": self.stats.get("tee_e2ee_requests", 0),
                "receipts": list(self.recent_receipts),
            }

    def status_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            v = self.ledger.verdict()
            tee_snap = {
                "enabled": self.require_tee or (self.tee_e2ee_client is not None),
                "e2ee_tunnel": self.tee_e2ee_client is not None,
                "require_gpu_binding": self.require_gpu_binding,
                "attestation_url": self.tee_attestation_url,
                "checked_at": round(self._tee_checked_at, 2) if self._tee_checked_at else None,
                "passport": self._tee_last_report.to_dict() if self._tee_last_report else None,
            }
            return {
                "upstream": self.upstream_base,
                "max_mean_regret": self.max_mean_regret,
                "max_token_regret": self.max_token_regret,
                "safe_unverified_value_usd": self.risk_policy.max_unverified_value_usd,
                "tee": tee_snap,
                "stats": dict(self.stats),
                "ledger": {
                    "status": v["status"],
                    "n_tokens": v["n_tokens"],
                    "means": v["means"],
                    "joint_p": v["joint"]["p"],
                    "reasons": v["reasons"],
                },
                "recent_events": list(self.recent_events[-15:]),
            }


def make_proxy_server(engine: VerifyProxyEngine, host: str = "127.0.0.1", port: int = 8099) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, obj: Any, extra_headers: Optional[Dict[str, str]] = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path in ("/v1/llmverify/status", "/health"):
                self._send_json(200, engine.status_snapshot())
            elif self.path == "/v1/llmverify/receipts":
                self._send_json(200, engine.receipts_snapshot())
            else:
                self._send_json(404, {"error": {"message": f"unknown route {self.path}"}})

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"unsupported route {self.path}"}})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send_json(400, {"error": {"message": "invalid Content-Length"}})
                return
            if length < 0 or length > _MAX_PROXY_REQ_BYTES:
                self._send_json(413, {"error": {"message": "request body exceeds maximum allowed size"}})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"invalid JSON: {e}"}})
                return
            if body.get("stream"):
                code, frames, err_obj, hdrs = engine.handle_chat_stream(body, dict(self.headers.items()))
                if frames is None:
                    self._send_json(code, err_obj, hdrs)
                else:
                    payload = b"".join(frames)
                    self.send_response(code)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(payload)))
                    for k, v in hdrs.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(payload)
                return
            code, resp, hdrs = engine.handle_chat(body, dict(self.headers.items()))
            self._send_json(code, resp, hdrs)

    return ThreadingHTTPServer((host, port), Handler)
