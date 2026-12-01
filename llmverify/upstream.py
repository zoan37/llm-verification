"""Cooperative mode on a stock serving stack: llama-server with the small llmverify patch (engine/llama-server,
docs/llama-server.md) or vLLM with the llmverify logits processor (llmverify/vllm_rule.py, docs/vllm.md).

The patched server generates with the public rule itself and reports the top-20 logprobs it chose from; this
provider turns its replies into traces, checks every token against the rule (it never signs a reply the rule does
not reproduce) and signs the receipt. `python -m llmverify serve --upstream http://127.0.0.1:8080` puts the usual
front end (receipts, deferred traces, info) in front of it, so a provider runs llama-server as it already does.
"""

from __future__ import annotations

import contextlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Sequence

from .provider import Generation, VerifiableProvider
from .receipt import Signer, Trace, make_receipt, new_nonce, round_top, top_problem
from .sampling import COMMIT_K, SamplingSpec, choose


class _NoRedirectUpstreamHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"upstream HTTP redirects disabled ({code} -> {newurl})", headers, fp)


# Dedicated direct opener: ignores HTTP_PROXY/HTTPS_PROXY and blocks 30x redirects off loopback (R4 H4)
_DIRECT_UPSTREAM_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectUpstreamHandler())
MAX_UPSTREAM_RESPONSE_BYTES = 16_000_000
MAX_SSE_LINE_BYTES = 262_144


class UpstreamLlama:
    """The parts of the engine interface the front end needs, served by llama-server's HTTP API."""

    def __init__(self, base_url: str, eos_ids: Optional[Sequence[int]] = None, parallel: int = 4, timeout: float = 600,
                 cache_prompt: bool = True, erase_slot: bool = False):
        self.base, self.timeout = base_url.rstrip("/"), timeout
        self.native_generate = parallel  # how many requests the front end may hand over at once
        self.cache_prompt = bool(cache_prompt)
        self.erase_slot = bool(erase_slot)
        self._slot_dirty = False
        props = self.get("/props")
        self._total_slots = props.get("total_slots")
        if self.erase_slot:
            if self.cache_prompt or type(parallel) is not int or parallel != 1:
                raise ValueError("erase_slot=True requires cache_prompt=False and parallel=1")
            if type(self._total_slots) is not int or self._total_slots != 1:
                raise ValueError(f"erase_slot=True requires llama-server total_slots=1, got {self._total_slots!r}")
            self._erase_slot_0()
        self.meta = {"chat_template": props.get("chat_template", ""), "add_bos": False, "bos": -1}
        bos = props.get("bos_token")
        if bos and props.get("add_bos_token", False):  # newer servers report it; otherwise templates add it
            self.meta.update(add_bos=True, bos=self.tokenize(bos, special=True)[0])
        if eos_ids is None:
            eos = props.get("eos_token")
            eos_ids = self.tokenize(eos, special=True)[:1] if eos else []
        self.eos_ids = [int(x) for x in eos_ids]

    @property
    def ephemeral_kv_enforced(self) -> bool:
        return (
            (not self.cache_prompt)
            and self.erase_slot
            and (type(self.native_generate) is int and self.native_generate == 1)
            and (type(self._total_slots) is int and self._total_slots == 1)
        )

    def _erase_slot_0(self) -> None:
        # Bounded retry on transient 400/503 ("slot is processing" right after mid-stream client disconnect; R6 H5 / R7 M2)
        last_exc: Optional[Exception] = None
        deadline = time.monotonic() + 10.0
        delay = 0.12
        for attempt in range(16):
            try:
                resp = self.post("/slots/0?action=erase", {}, timeout=min(self.timeout, 10.0))
                if not isinstance(resp, dict) or type(resp.get("id_slot")) is not int or resp.get("id_slot") != 0:
                    raise RuntimeError(f"llama-server failed to confirm slot 0 erase: {resp!r}")
                self._slot_dirty = False
                return
            except urllib.error.HTTPError as exc:
                last_exc = exc
                remaining = deadline - time.monotonic()
                if exc.code in (400, 503) and attempt < 15 and remaining > 0.05:
                    time.sleep(min(delay, remaining))
                    delay = min(delay * 1.6, 1.5)
                    continue
                raise
        if last_exc is not None:
            raise last_exc

    def post(self, path: str, body: dict, *, timeout: Optional[float] = None) -> dict:
        req = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with _DIRECT_UPSTREAM_OPENER.open(req, timeout=self.timeout if timeout is None else timeout) as r:
            raw = r.read(MAX_UPSTREAM_RESPONSE_BYTES + 1)
        if len(raw) > MAX_UPSTREAM_RESPONSE_BYTES:
            raise RuntimeError("upstream response exceeded maximum allowed size")
        return json.loads(raw)

    def get(self, path: str, *, timeout: Optional[float] = None) -> dict:
        with _DIRECT_UPSTREAM_OPENER.open(self.base + path, timeout=self.timeout if timeout is None else timeout) as r:
            raw = r.read(MAX_UPSTREAM_RESPONSE_BYTES + 1)
        if len(raw) > MAX_UPSTREAM_RESPONSE_BYTES:
            raise RuntimeError("upstream response exceeded maximum allowed size")
        return json.loads(raw)

    def tokenize(self, text: str, special: bool = False, *, timeout: Optional[float] = None) -> List[int]:
        return [int(t) for t in self.post("/tokenize", {"content": text, "add_special": False,
                                                        "parse_special": special}, timeout=timeout)["tokens"]]

    def detokenize(self, tokens: Sequence[int]) -> str:
        return self.post("/detokenize", {"tokens": [int(t) for t in tokens]})["content"]

    def complete(self, prompt_ids: Sequence[int], spec: SamplingSpec, max_tokens: int, nonce: str):
        """Generated token ids and, per step, the top-20 [(id, logprob)] the server committed to."""
        if self.erase_slot and self._slot_dirty:
            # Fail-closed recovery: refuse inference if a prior dirty slot cannot be erased first
            self._erase_slot_0()
        body = {
            "prompt": [int(x) for x in prompt_ids], "n_predict": int(max_tokens), "stream": False,
            "return_tokens": True, "cache_prompt": self.cache_prompt, "stop": [],
            "llmverify": {"key": nonce, "seed": spec.seed, "temperature": spec.temperature, "top_k": spec.top_k,
                          "top_p": spec.top_p, "min_p": spec.min_p},
        }
        if self.erase_slot:
            body["id_slot"] = 0
            self._slot_dirty = True
        try:
            r = self.post("/completion", body)
            if self.erase_slot and (type(r.get("id_slot")) is not int or r.get("id_slot") != 0):
                raise RuntimeError(f"llama-server used unexpected or missing slot {r.get('id_slot')!r} instead of 0")
        finally:
            if self.erase_slot:
                self._erase_slot_0()
        steps = r.get("completion_probabilities") or []
        tokens = [int(s["id"]) for s in steps]
        if [int(t) for t in r.get("tokens", tokens)] != tokens:
            raise RuntimeError("upstream tokens and probabilities disagree")
        return tokens, [[(int(t["id"]), float(t["logprob"])) for t in s["top_logprobs"]] for s in steps]

    def complete_stream(self, prompt_ids: Sequence[int], spec: SamplingSpec, max_tokens: int, nonce: str):
        """Stream `(tok, raw_top, content_delta)` per token from llama-server SSE, enforcing slot-0 erase."""
        if self.erase_slot and self._slot_dirty:
            self._erase_slot_0()
        body = {
            "prompt": [int(x) for x in prompt_ids], "n_predict": int(max_tokens), "stream": True,
            "return_tokens": True, "cache_prompt": self.cache_prompt, "stop": [],
            "llmverify": {"key": nonce, "seed": spec.seed, "temperature": spec.temperature, "top_k": spec.top_k,
                          "top_p": spec.top_p, "min_p": spec.min_p},
        }
        if self.erase_slot:
            body["id_slot"] = 0
            self._slot_dirty = True
        req = urllib.request.Request(
            self.base + "/completion",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        saw_slot_0 = False
        deadline = time.monotonic() + float(self.timeout)
        total_bytes = 0
        try:
            with _DIRECT_UPSTREAM_OPENER.open(req, timeout=self.timeout) as resp:
                while True:
                    if time.monotonic() > deadline:
                        raise TimeoutError("upstream SSE stream exceeded deadline")
                    raw_line = resp.readline(MAX_SSE_LINE_BYTES + 1)
                    if not raw_line:
                        break
                    if len(raw_line) > MAX_SSE_LINE_BYTES:
                        raise RuntimeError("upstream SSE line exceeded maximum allowed size")
                    total_bytes += len(raw_line)
                    if total_bytes > MAX_UPSTREAM_RESPONSE_BYTES:
                        raise RuntimeError("upstream SSE stream exceeded maximum total byte budget")
                    if not raw_line.startswith(b"data:"):
                        continue
                    payload = raw_line[5:].strip()
                    if not payload or payload == b"[DONE]":
                        continue
                    ev = json.loads(payload)
                    if self.erase_slot and "id_slot" in ev:
                        slot_v = ev.get("id_slot")
                        if type(slot_v) is not int or (ev.get("stop") and slot_v != 0) or (not ev.get("stop") and slot_v not in (-1, 0)):
                            raise RuntimeError(f"llama-server streamed on unexpected slot {slot_v!r}")
                    if ev.get("stop") and self.erase_slot:
                        if type(ev.get("id_slot")) is not int or ev.get("id_slot") != 0:
                            raise RuntimeError(f"llama-server stop event missing id_slot=0: {ev.get('id_slot')!r}")
                        saw_slot_0 = True
                    steps = ev.get("completion_probabilities") or []
                    content = ev.get("content", "")
                    ev_tokens = ev.get("tokens")
                    if ev_tokens and not steps:
                        raise RuntimeError("upstream streamed tokens without completion_probabilities")
                    if steps and ev_tokens is not None and [int(t) for t in ev_tokens] != [int(s["id"]) for s in steps]:
                        raise RuntimeError("upstream streamed tokens and probabilities disagree")
                    for idx_s, s in enumerate(steps):
                        tok = int(s["id"])
                        raw_top = [(int(t["id"]), float(t["logprob"])) for t in s["top_logprobs"]]
                        yield tok, raw_top, (content if idx_s == 0 else "")
            if self.erase_slot and not saw_slot_0:
                raise RuntimeError("llama-server stream ended without confirming id_slot=0")
        finally:
            if self.erase_slot:
                self._erase_slot_0()


def vllm_stop_ids(tok, name: str) -> List[int]:
    """Every id vLLM stops on by default: the tokenizer's EOS plus generation_config.json's eos_token_id list
    (Qwen's <|im_end|> and <|endoftext|>, Llama 3's <|eot_id|> and <|end_of_text|>, gpt-oss's <|return|>,
    <|call|> and <|endoftext|>). Missing one made a reply that ended on it look truncated ("length")."""
    ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    try:
        from transformers import GenerationConfig
        g = GenerationConfig.from_pretrained(name).eos_token_id
        ids += [g] if isinstance(g, int) else list(g or [])
    except (OSError, ValueError):
        pass
    return sorted({int(x) for x in ids})


class VllmUpstream(UpstreamLlama):
    """A vLLM server running the llmverify logits processor (llmverify/vllm_rule.py, docs/vllm.md). vLLM's API has
    no chat template or detokenizer for raw ids, so those come from the model's Hugging Face tokenizer."""

    def __init__(self, base_url: str, model: str, tokenizer: str, eos_ids: Optional[Sequence[int]] = None,
                 parallel: int = 8, timeout: float = 600):
        from transformers import AutoTokenizer
        self.base, self.timeout, self.model_name = base_url.rstrip("/"), timeout, model
        self.native_generate = parallel
        self.cache_prompt = True
        self.erase_slot = False
        self._total_slots = None
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        self.meta = {"chat_template": self.tok.chat_template or "", "add_bos": False, "bos": -1}
        # Templates render with an empty bos_token (templates.render_chat), so a model whose tokenizer adds BOS
        # (Llama, Gemma) gets it from here, as llama.cpp's add_bos does.
        bos = self.tok.bos_token_id
        if bos is not None and self.tok.encode("a", add_special_tokens=True)[:1] == [bos]:
            self.meta.update(add_bos=True, bos=int(bos))
        if eos_ids is None:
            eos_ids = vllm_stop_ids(self.tok, tokenizer)
        self.eos_ids = [int(x) for x in eos_ids]

    def tokenize(self, text: str, special: bool = False) -> List[int]:
        return [int(t) for t in self.tok.encode(text, add_special_tokens=False, split_special_tokens=not special)]

    def detokenize(self, tokens: Sequence[int]) -> str:
        return self.tok.decode([int(t) for t in tokens], skip_special_tokens=False)

    def complete(self, prompt_ids: Sequence[int], spec: SamplingSpec, max_tokens: int, nonce: str):
        r = self.post("/v1/completions", {
            "model": self.model_name, "prompt": [int(x) for x in prompt_ids], "max_tokens": int(max_tokens),
            "temperature": 0, "logprobs": COMMIT_K, "return_tokens_as_token_ids": True, "skip_special_tokens": False,
            "vllm_xargs": {"llmverify_key": nonce, "llmverify_seed": spec.seed,
                           "llmverify_temperature": spec.temperature, "llmverify_top_k": spec.top_k,
                           "llmverify_top_p": spec.top_p, "llmverify_min_p": spec.min_p}})
        lp = r["choices"][0]["logprobs"]
        tid = lambda s: int(s.split(":", 1)[1])  # noqa: E731  "token_id:123"
        return ([tid(t) for t in lp["tokens"]],
                [[(tid(k), float(v)) for k, v in top.items()] for top in lp["top_logprobs"]])

    def complete_stream(self, prompt_ids: Sequence[int], spec: SamplingSpec, max_tokens: int, nonce: str):
        raise NotImplementedError(f"{type(self).__name__} does not implement complete_stream")


class SglangUpstream(VllmUpstream):
    """An SGLang server launched with `--enable-custom-logit-processor` (llmverify/sglang_rule.py, docs/sglang.md).

    When `trace_dir` is set (recommended, e.g. `/dev/shm/llmverify-sglang` on the same host), the
    `LlmverifySglangProcessor` writes each step's exact pre-mask rounded top-20 logprobs keyed by
    the request's hex nonce, and this upstream reads + unlinks that trace with zero extra forward
    pass. When `trace_dir` is None (remote SGLang with `--enable-deterministic-inference`), it
    recovers top-20 logprobs via a single `max_new_tokens=0` prefill pass on `/generate`. In both
    modes `UpstreamProvider` verifies `choose(top, spec, nonce, step) == tok` on every step before
    signing a receipt.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        tokenizer: str,
        *,
        trace_dir: Optional[str] = None,
        processor_str: Optional[str] = None,
        eos_ids: Optional[Sequence[int]] = None,
        parallel: int = 8,
        timeout: float = 600,
    ):
        super().__init__(base_url, model, tokenizer, eos_ids=eos_ids, parallel=parallel, timeout=timeout)
        self.trace_dir = trace_dir
        self._processor_str = processor_str

    def _get_processor_str(self) -> str:
        if self._processor_str is None:
            from .sglang_rule import LlmverifySglangProcessor
            self._processor_str = LlmverifySglangProcessor.to_str()
        return self._processor_str

    def complete(self, prompt_ids: Sequence[int], spec: SamplingSpec, max_tokens: int, nonce: str):
        from .engine import HttpSglangReferee
        from .sglang_rule import make_sglang_custom_params, read_sglang_trace

        custom_params = make_sglang_custom_params(spec, nonce, trace_dir=self.trace_dir)
        r = self.post("/generate", {
            "input_ids": [int(x) for x in prompt_ids],
            "sampling_params": {
                "max_new_tokens": int(max_tokens),
                "temperature": 0.0,
                "custom_params": custom_params,
                "skip_special_tokens": False,
                "stop_token_ids": list(self.eos_ids),
            },
            "custom_logit_processor": self._get_processor_str(),
            "return_logprob": True,
        })
        meta_info = r.get("meta_info") or {}
        out_ids = r.get("output_ids")
        if out_ids is None:
            out_lps = meta_info.get("output_token_logprobs") or []
            out_ids = [int(entry[1]) for entry in out_lps if isinstance(entry, (list, tuple)) and len(entry) >= 2]
        tokens = [int(t) for t in out_ids]

        if self.trace_dir:
            trace_tokens, tops = read_sglang_trace(self.trace_dir, nonce, unlink=True)
            if trace_tokens[:len(tokens)] != tokens:
                raise RuntimeError("SGLang returned tokens that differ from its decode trace")
            return tokens, tops[:len(tokens)]

        # Deterministic prefill fallback (no shared trace_dir): recover unmasked top-20 via 1 prefill pass.
        if not tokens:
            return [], []
        pr = self.post("/generate", {
            "input_ids": [int(x) for x in prompt_ids] + tokens,
            "sampling_params": {"max_new_tokens": 0, "temperature": 0.0},
            "return_logprob": True,
            "logprob_start_len": len(prompt_ids) - 1,
            "top_logprobs_num": COMMIT_K,
        })
        pm = pr.get("meta_info") or {}
        in_top = pm.get("input_top_logprobs") or []
        if len(in_top) == len(tokens) + 1:
            in_top = in_top[1:]
        elif len(in_top) == len(prompt_ids) + len(tokens):
            in_top = in_top[len(prompt_ids):]
        if len(in_top) < len(tokens):
            raise RuntimeError(f"SGLang prefill returned {len(in_top)} top_logprobs for {len(tokens)} tokens")
        tops = [HttpSglangReferee._parse_sglang_top(in_top[j], COMMIT_K) for j in range(len(tokens))]
        return tokens, tops


class UpstreamProvider(VerifiableProvider):
    def __init__(self, model: UpstreamLlama, signer: Signer, model_info: dict, eos_ids: Optional[Sequence[int]] = None):
        super().__init__(model, signer, model_info, eos_ids)
        self.pool = ThreadPoolExecutor(max(1, model.native_generate))

    def generate_batch(self, items: Sequence[tuple]) -> List[Generation]:
        return list(self.pool.map(lambda it: self.generate(*it), items))

    def generate(self, prompt_ids: Sequence[int], spec: SamplingSpec, max_tokens: int,
                 client_nonce: Optional[str] = None) -> Generation:
        nonce = client_nonce or new_nonce()
        tokens, raw = self.model.complete(prompt_ids, spec, max_tokens, nonce)
        if len(tokens) != len(raw):
            raise RuntimeError(f"upstream returned {len(tokens)} tokens but {len(raw)} top lists")
        if any(lp != lp for top in raw for _, lp in top):  # NaN would round to -1e4 and hide (-inf is masking)
            raise RuntimeError("upstream returned a NaN logprob")
        if any(t in self.eos for t in tokens[:-1]):
            raise RuntimeError("upstream generated past an end-of-generation token")
        tops = [round_top(t) for t in raw]
        for step, (tok, top) in enumerate(zip(tokens, tops)):
            bad = top_problem(top)
            if bad:  # check_receipt would fail the receipt; never sign one (found in review, round 11)
                raise RuntimeError(f"upstream top list at step {step} is malformed: {bad}")
            if choose(top, spec, nonce, step) != tok:
                # an unpatched server, a request option the patch does not cover, or an arithmetic mismatch: never
                # sign a reply the rule does not reproduce from its own commitments
                raise RuntimeError(f"upstream reply does not follow the rule at step {step}")
        if len(tokens) > max_tokens:
            raise RuntimeError(f"upstream generated {len(tokens)} tokens, exceeding max_tokens={max_tokens}")
        finish = "stop" if tokens and tokens[-1] in self.eos else "length"
        if finish == "length" and len(tokens) != max_tokens:
            # the upstream stopped on a token this front end does not count as end-of-generation; a receipt saying
            # "length" would fail every client's truncation check, so refuse instead of signing it
            raise RuntimeError(f"upstream stopped after {len(tokens)} of {max_tokens} tokens on token "
                               f"{tokens[-1] if tokens else None}, which is not in the eos list {sorted(self.eos)} "
                               "(pass --eos with every end-of-generation id)")
        trace = Trace(prompt_ids=[int(x) for x in prompt_ids], tokens=tokens, tops=tops, finish_reason=finish)
        text = self.model.detokenize([t for t in tokens if t not in self.eos])
        return Generation(trace, make_receipt(self.signer, trace, self.model_info, spec, nonce, max_tokens, text), text)

    def generate_stream(self, prompt_ids: Sequence[int], spec: SamplingSpec, max_tokens: int,
                        client_nonce: Optional[str] = None):
        """Stream rule-verified token deltas `('delta', step, tok, top, content)` then `('done', Generation)`."""
        nonce = client_nonce or new_nonce()
        tokens: List[int] = []
        tops = []
        stopped_eos = False
        with contextlib.closing(self.model.complete_stream(prompt_ids, spec, max_tokens, nonce)) as stream_it:
            for tok, raw_top, content in stream_it:
                if stopped_eos:
                    raise RuntimeError("upstream generated past an end-of-generation token")
                if len(tokens) >= max_tokens:
                    raise RuntimeError(f"upstream exceeded max_tokens={max_tokens} during stream")
                if any(lp != lp for _, lp in raw_top):
                    raise RuntimeError("upstream returned a NaN logprob")
                top = round_top(raw_top)
                bad = top_problem(top)
                if bad:
                    raise RuntimeError(f"upstream top list at step {len(tokens)} is malformed: {bad}")
                step = len(tokens)
                if choose(top, spec, nonce, step) != tok:
                    raise RuntimeError(f"upstream reply does not follow the rule at step {step}")
                tokens.append(tok)
                tops.append(top)
                is_eos = tok in self.eos
                if is_eos:
                    stopped_eos = True
                yield ("delta", step, tok, [[i, lp] for i, lp in top], "" if is_eos else content)
        finish = "stop" if tokens and tokens[-1] in self.eos else "length"
        if finish == "length" and len(tokens) != max_tokens:
            raise RuntimeError(f"upstream stopped after {len(tokens)} of {max_tokens} tokens on token "
                               f"{tokens[-1] if tokens else None}, which is not in the eos list {sorted(self.eos)}")
        trace = Trace(prompt_ids=[int(x) for x in prompt_ids], tokens=tokens, tops=tops, finish_reason=finish)
        text = self.model.detokenize([t for t in tokens if t not in self.eos])
        yield ("done", Generation(trace, make_receipt(self.signer, trace, self.model_info, spec, nonce, max_tokens, text), text))
