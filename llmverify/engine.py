"""Model backends behind one small interface, used both as a referee (scoring replies) and as the cooperative
provider's generator.

`LlamaEngine` drives engine/lv_engine.cpp over a JSON-lines pipe (locally, or on another machine through ssh:
`LlamaEngine(["ssh", "host", "lv-engine", "-m", "model.gguf"])`). `ToyLM` (llmverify/toy.py) implements the same
interface in pure Python for tests.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import threading
import time
import warnings
from typing import List, Optional, Protocol, Sequence

from .metrics import RefStep
from .sampling import TopK


class Model(Protocol):
    eos_ids: Sequence[int]

    def tokenize(self, text: str, special: bool = False) -> List[int]: ...
    def detokenize(self, tokens: Sequence[int]) -> str: ...
    def score(self, context: Sequence[int], tokens: Sequence[int], k: int = 20,
              temperature: float = 1.0, stats: bool = True) -> List[RefStep]: ...
    def start(self, context: Sequence[int], k: int = 20) -> TopK: ...
    def step(self, token: int, k: int = 20) -> TopK: ...


def _top(raw) -> TopK:
    return [(int(i), float(lp)) for i, lp in raw]


BLACKWELL = re.compile(r"GB10|GB20\d|\bB[12]\d\d\b|RTX 50\d\d|Blackwell", re.I)


def fp4_referee_problem(meta: dict) -> Optional[str]:
    """Why this engine should not referee: llama.cpp on Blackwell GPUs runs batches of more than 8 tokens of an
    MXFP4/NVFP4 model with FP4 activations, ~3x less accurate than token-by-token decoding against the reference
    implementation (gpt-oss-20b: a different top-1 token on 7% of positions instead of 2%; docs/soundness.md). Score
    such models with `-ub 8` (micro-batches of 8; `-b` may stay large) or on another GPU. None when there is no
    problem (or the engine does not say)."""
    desc = str(meta.get("desc", "")).upper()
    if "MXFP4" not in desc and "NVFP4" not in desc:
        return None
    gpus = [d for d in meta.get("devices") or [] if BLACKWELL.search(str(d))]
    ubatch = int(meta.get("n_ubatch") or min(int(meta.get("n_batch") or 0), 512))  # the kernels see the micro-batch
    if gpus and ubatch > 8:
        return (f"{meta.get('desc')} on {gpus[0]} with micro-batches of {ubatch}: llama.cpp's FP4 prompt path is "
                "too inaccurate to referee; pass -ub 8 (or -b 8) or use another GPU")
    return None


class LlamaEngine:
    def __init__(self, argv: Sequence[str], stderr=subprocess.DEVNULL):
        self.proc = subprocess.Popen(list(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                     text=True, bufsize=1)
        self.lock = threading.Lock()
        self._meta: Optional[dict] = None

    def call(self, req: dict) -> dict:
        with self.lock:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("lv-engine exited")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp

    @property
    def meta(self) -> dict:
        if self._meta is None:
            self._meta = self.call({"cmd": "meta"})
        return self._meta

    @property
    def eos_ids(self) -> List[int]:
        return [int(x) for x in self.meta["eos"]]

    @property
    def n_vocab(self) -> int:
        return int(self.meta["n_vocab"])

    def tokenize(self, text: str, special: bool = False) -> List[int]:
        return [int(t) for t in self.call({"cmd": "tokenize", "text": text, "special": special})["tokens"]]

    def pieces(self, text: str, special: bool = False):
        r = self.call({"cmd": "tokenize", "text": text, "special": special})
        return [int(t) for t in r["tokens"]], r["pieces"]

    def detokenize(self, tokens: Sequence[int]) -> str:
        return self.call({"cmd": "detokenize", "tokens": [int(t) for t in tokens]})["text"]

    @property
    def native_generate(self) -> int:
        """How many requests the engine's native cooperative generator takes per call (0: not available)."""
        return int(self.meta.get("n_seq_max", 1)) if "generate" in (self.meta.get("features") or []) else 0

    def cb_add(self, requests: Sequence[dict], k: int = 20) -> List[int]:
        """Continuous batching: prefill these requests now; returns their sequence slots."""
        return self.call({"cmd": "cb_add", "requests": list(requests), "k": k})["slots"]

    def cb_step(self, steps: int = 4, k: int = 20) -> dict:
        """Advance every active sequence up to `steps` tokens: {"finished": [result + "slot"], "active", "free_cells"}."""
        return self.call({"cmd": "cb_step", "steps": steps, "k": k})

    def cb_reset(self) -> None:
        """Continuous batching: drop every active sequence (after an error failed them on the Python side)."""
        self.call({"cmd": "cb_reset"})

    def generate(self, requests: Sequence[dict], k: int = 20) -> List[dict]:
        """Native cooperative generation (engine "generate"): each request {"context", "max_tokens", "key", "eos",
        "spec"}; each result {"tokens", "tops": [[[id, q], ...]], "finish_reason"} with q in units of 1e-4 nats."""
        return self.call({"cmd": "generate", "requests": list(requests), "k": k})["results"]

    def score(self, context, tokens, k=20, temperature=1.0, stats=True) -> List[RefStep]:
        r = self.call({"cmd": "score", "context": [int(t) for t in context], "tokens": [int(t) for t in tokens],
                       "k": k, "temperature": temperature, "stats": stats})
        return [RefStep(top=_top(s["top"]), lp=float(s["lp"]), lp_t=s.get("lp_t"), entropy=s.get("entropy"),
                        m2=s.get("m2"), mass_above=s.get("mass_above"), tail_mass=s.get("tail_mass"),
                        rank=s.get("rank"), lp_max=s.get("lp_max"), ex_k=s.get("ex_k"), ex_p=s.get("ex_p"),
                        ex_minp=s.get("ex_minp"))
                for s in r["steps"]]

    def start(self, context, k=20) -> TopK:
        return _top(self.call({"cmd": "start", "context": [int(t) for t in context], "k": k})["top"])

    def step(self, token, k=20) -> TopK:
        return _top(self.call({"cmd": "step", "token": int(token), "k": k})["top"])

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


class HttpLlamaReferee:
    """Zero-compile HTTP referee talking to any stock `llama-server` (no C++ build needed).

    Uses `/tokenize`, `/detokenize`, `/props`, and `/completion` (`n_predict=0, n_probs=k, cache_prompt=False`)
    for single-pass prompt+span teacher-forcing. Slightly slower than native C++ `lv-engine` on long prompts,
    but lets anyone audit endpoints immediately against an existing `llama-server` instance.
    """

    def __init__(self, base_url: str, *, timeout: float = 180.0, retries: int = 3):
        self.base = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.retries = max(1, int(retries))
        self._meta: Optional[dict] = None
        self._conn = None
        self._swa_warned: bool = False

    def _http_req(self, method: str, path: str, payload: Optional[dict] = None) -> dict:
        import http.client
        from urllib.parse import urlparse
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        u = urlparse(self.base)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        port = u.port or (443 if u.scheme == "https" else 80)
        base_path = u.path.rstrip("/")
        last_exc: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                if self._conn is None:
                    self._conn = cls(u.hostname, port, timeout=self.timeout)
                self._conn.request(method, f"{base_path}{path}", body=body, headers=headers)
                resp = self._conn.getresponse()
                raw = resp.read()
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} from {self.base}{path}: {raw[:240]!r}")
                return json.loads(raw)
            except Exception as exc:
                last_exc = exc
                try:
                    if self._conn is not None:
                        self._conn.close()
                except Exception:
                    pass
                self._conn = None
                if attempt + 1 < self.retries:
                    time.sleep(min(4.0, 1.0 * (attempt + 1)))
        raise RuntimeError(f"HttpLlamaReferee {method} {path} failed after {self.retries} tries: {last_exc}")

    def _post(self, path: str, payload: dict) -> dict:
        return self._http_req("POST", path, payload)

    def _get(self, path: str) -> dict:
        return self._http_req("GET", path)

    def _infer_add_bos(self, bos_id: int) -> bool:
        """Infer whether llama-server auto-prepends BOS when `/props` omits `add_bos_token`."""
        if bos_id < 0:
            return False
        try:
            r_sp = self._post("/tokenize", {
                "content": "hello",
                "add_special": True,
                "parse_special": False,
            })
            r_raw = self._post("/tokenize", {
                "content": "hello",
                "add_special": False,
                "parse_special": False,
            })
            toks_sp = [int(t) for t in (r_sp.get("tokens") or [])]
            toks_raw = [int(t) for t in (r_raw.get("tokens") or [])]
            return bool(
                toks_sp
                and toks_sp[0] == bos_id
                and (not toks_raw or toks_raw[0] != bos_id or len(toks_sp) > len(toks_raw))
            )
        except Exception:
            return False

    @property
    def meta(self) -> dict:
        if self._meta is None:
            props = self._get("/props")
            bos_id = int(props["bos_token_id"]) if props.get("bos_token_id") is not None else -1
            if bos_id < 0 and props.get("bos_token"):
                toks = self.tokenize(str(props["bos_token"]), special=True)
                if len(toks) == 1:
                    bos_id = toks[0]
            eos_ids: List[int] = []
            if props.get("eos_token_id") is not None:
                eos_ids = [int(props["eos_token_id"])]
            elif props.get("eos_token"):
                toks = self.tokenize(str(props["eos_token"]), special=True)
                if len(toks) == 1:
                    eos_ids = toks
            if props.get("add_bos_token") is not None:
                add_bos = bool(props["add_bos_token"])
            else:
                add_bos = self._infer_add_bos(bos_id)
            self._meta = {
                "chat_template": props.get("chat_template") or "",
                "add_bos": add_bos,
                "bos": bos_id,
                "eos": eos_ids,
                "n_vocab": int(props.get("n_vocab") or 0),
                "desc": str(props.get("model_alias") or "llama-server"),
            }
        return self._meta

    @property
    def eos_ids(self) -> List[int]:
        return list(self.meta.get("eos") or [])

    @property
    def n_vocab(self) -> Optional[int]:
        v = int(self.meta.get("n_vocab") or 0)
        return v if v > 0 else None

    def tokenize(self, text: str, special: bool = False) -> List[int]:
        r = self._post("/tokenize", {
            "content": text,
            "add_special": False,
            "parse_special": bool(special),
        })
        return [int(t) for t in r.get("tokens") or []]

    def detokenize(self, tokens: Sequence[int]) -> str:
        r = self._post("/detokenize", {"tokens": [int(t) for t in tokens]})
        return str(r.get("content") or "")

    def _is_swa_model(self) -> bool:
        """Detect Sliding-Window Attention models (e.g. Gemma-4) where stock llama-server `/completion`
        with `cache_prompt=True` suffers severe KV self-drift (~0.75 nats)."""
        desc = str(self.meta.get("desc") or "").lower()
        tpl = str(self.meta.get("chat_template") or "")
        return ("gemma-4" in desc) or ("gemma4" in desc) or ("<|turn>" in tpl)

    def score(self, context: Sequence[int], tokens: Sequence[int], k: int = 20,
              temperature: float = 1.0, stats: bool = False) -> List[RefStep]:
        ctx = [int(t) for t in context]
        toks = [int(t) for t in tokens]
        if not toks:
            return []
        use_cache_prompt = not self._is_swa_model()
        if not use_cache_prompt and not self._swa_warned:
            self._swa_warned = True
            warnings.warn(
                "HttpLlamaReferee detected a Sliding-Window Attention model (e.g. Gemma-4): "
                "disabling cache_prompt=True on llama-server /completion to avoid ~0.75-nat KV cache "
                "self-drift. For exact zero-drift scoring on SWA models, use native single-pass `lv-engine`.",
                UserWarning,
                stacklevel=2,
            )
        # Stock llama-server `/completion` with `n_predict=1` returns next-token probabilities for the final
        # prompt position; enabling `cache_prompt=True` reuses the KV cache across positions on non-SWA models
        # so step 0 prefills `ctx` once and steps 1..len(toks)-1 each evaluate a single cached token.
        steps: List[RefStep] = []
        prefix = list(ctx)
        for tok in toks:
            payload = {
                "prompt": prefix,
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": int(k),
                "post_sampling_probs": False,
                "ignore_eos": True,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "cache_prompt": use_cache_prompt,
                "id_slot": 0,
            }
            r = self._post("/completion", payload)
            probs = r.get("completion_probabilities") or r.get("prompt_probabilities") or []
            if not probs:
                # Stock llama-server can buffer/drop completion_probabilities when greedy n_predict=1
                # lands on an incomplete multi-byte UTF-8 token (e.g. leading bytes of an emoji).
                # Retry once with a 1-char ASCII grammar + ignore_eos=False so valid UTF-8 is emitted
                # while post_sampling_probs=False preserves exact raw pre-sampling top_logprobs.
                retry_payload = dict(
                    payload,
                    grammar='root ::= "a"',
                    ignore_eos=False,
                    post_sampling_probs=False,
                )
                r = self._post("/completion", retry_payload)
                probs = r.get("completion_probabilities") or r.get("prompt_probabilities") or []
            if not probs:
                raise RuntimeError("llama-server returned no completion_probabilities")
            entry = probs[0]
            raw_top = entry.get("top_logprobs") or []
            top = sorted(((int(x["id"]), float(x["logprob"])) for x in raw_top), key=lambda x: (-x[1], x[0]))[:k]
            tmap = dict(top)
            if tok in tmap:
                lp = float(tmap[tok])
            elif entry.get("id") == tok and entry.get("logprob") is not None:
                lp = float(entry["logprob"])
            else:
                # Token fell outside top-k; bound conservatively below the k-th logprob.
                lp = float(top[-1][1] - 1.0) if top else -20.0
            steps.append(RefStep(top=top, lp=lp))
            prefix.append(tok)
        return steps


class HttpVllmReferee:
    """Zero-compile HTTP referee talking to any OpenAI-compatible vLLM server (`prompt_logprobs=k`).

    Note: For exact zero-drift scoring on Sliding-Window Attention / hybrid models (e.g., DeepSeek-V4.1,
    Gemma-4), launch the vLLM server with `--no-enable-prefix-caching --no-swa-bounded-replay`
    (avoiding vllm#64584 prefix-cache logprob drift) and `--logprobs-mode raw_logprobs`.
    """

    def __init__(self, base_url: str, model: str, *, timeout: float = 120.0, strict: bool = True):
        self.base = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self.strict = bool(strict)
        self._meta: Optional[dict] = None

    def _post(self, path: str, payload: dict) -> dict:
        import urllib.request
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    @property
    def meta(self) -> dict:
        if self._meta is None:
            self._meta = {"chat_template": "", "add_bos": False, "bos": -1, "eos": [], "n_vocab": 0, "desc": self.model}
        return self._meta

    @property
    def eos_ids(self) -> List[int]:
        return []

    @property
    def n_vocab(self) -> int:
        return 0

    def tokenize(self, text: str, special: bool = False) -> List[int]:
        r = self._post("/tokenize", {"model": self.model, "prompt": text, "add_special_tokens": bool(special)})
        return [int(t) for t in r.get("tokens") or []]

    def detokenize(self, tokens: Sequence[int]) -> str:
        r = self._post("/detokenize", {"model": self.model, "tokens": [int(t) for t in tokens]})
        return str(r.get("prompt") or "")

    def score(self, context: Sequence[int], tokens: Sequence[int], k: int = 20,
              temperature: float = 1.0, stats: bool = False) -> List[RefStep]:
        ctx = [int(t) for t in context]
        toks = [int(t) for t in tokens]
        if not toks:
            return []
        if not ctx:
            raise ValueError("HttpVllmReferee.score requires non-empty context")
        if abs(float(temperature) - 1.0) > 1e-9:
            raise ValueError("HttpVllmReferee.score returns raw unscaled prompt_logprobs (temperature must be 1.0)")
        r = self._post("/v1/completions", {
            "model": self.model,
            "prompt": ctx + toks,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": int(k),
            "return_tokens_as_token_ids": True,
        })
        plps = r.get("prompt_logprobs")
        if plps is None and r.get("choices"):
            c0 = r["choices"][0]
            plps = c0.get("prompt_logprobs") or (c0.get("logprobs") or {}).get("prompt_logprobs")
        start = len(ctx)
        if not plps or len(plps) < start + len(toks):
            raise RuntimeError(f"vLLM returned {0 if not plps else len(plps)} prompt_logprobs, need >= {start + len(toks)}")
        steps: List[RefStep] = []
        for j, tok in enumerate(toks):
            raw = plps[start + j] or {}
            pairs = []
            for raw_k, val in raw.items():
                if isinstance(val, dict):
                    tid_s = str(val.get("token_id", raw_k))
                    tid = int(tid_s.split(":", 1)[1] if tid_s.startswith("token_id:") else tid_s)
                    lp = float(val["logprob"])
                else:
                    tid_s = str(raw_k)
                    tid = int(tid_s.split(":", 1)[1] if tid_s.startswith("token_id:") else tid_s)
                    lp = float(val)
                pairs.append((tid, lp))
            full_map = dict(pairs)
            top = sorted(pairs, key=lambda x: (-x[1], x[0]))[:k]
            if tok in full_map:
                lp = float(full_map[tok])
            elif self.strict:
                raise RuntimeError(
                    f"vLLM prompt_logprobs missing exact token_id={tok} at step {j} "
                    f"(strict=True refuses fabricated fallback logprobs)"
                )
            else:
                lp = float(top[-1][1] - 1.0) if top else -20.0
            if not math.isfinite(lp):
                raise RuntimeError(f"vLLM returned non-finite logprob={lp} for token_id={tok} at step {j}")
            steps.append(RefStep(top=top, lp=lp))
        return steps


class HttpSglangReferee:
    """Zero-compile HTTP referee talking to any stock SGLang server (`/generate` with `return_logprob=True`).

    Scores `context + tokens` in a single prefill pass (`max_new_tokens=0`, `logprob_start_len=len(context)-1`,
    `top_logprobs_num=k`). Uses a Hugging Face tokenizer (defaulting to `model`) for `tokenize`/`detokenize`
    and chat-template metadata.
    """

    def __init__(self, base_url: str, model: str, *, tokenizer: Optional[str] = None, timeout: float = 120.0):
        self.base = base_url.rstrip("/")
        self.model = model
        self.tokenizer_name = tokenizer or model
        self.timeout = float(timeout)
        self._tok: Optional[object] = None
        self._meta: Optional[dict] = None

    def _post(self, path: str, payload: dict) -> dict:
        import urllib.request
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def _ensure_tok(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.tokenizer_name)
        return self._tok

    @property
    def meta(self) -> dict:
        if self._meta is None:
            try:
                tok = self._ensure_tok()
                bos = tok.bos_token_id
                add_bos = bool(bos is not None and tok.encode("a", add_special_tokens=True)[:1] == [bos])
                eos = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
                self._meta = {
                    "chat_template": tok.chat_template or "",
                    "add_bos": add_bos,
                    "bos": int(bos) if bos is not None else -1,
                    "eos": eos,
                    "n_vocab": int(getattr(tok, "vocab_size", 0) or len(tok)),
                    "desc": f"sglang:{self.model}",
                }
            except Exception:
                self._meta = {"chat_template": "", "add_bos": False, "bos": -1, "eos": [], "n_vocab": 0,
                              "desc": f"sglang:{self.model}"}
        return self._meta

    @property
    def eos_ids(self) -> List[int]:
        return list(self.meta.get("eos") or [])

    @property
    def n_vocab(self) -> Optional[int]:
        v = int(self.meta.get("n_vocab") or 0)
        return v if v > 0 else None

    def tokenize(self, text: str, special: bool = False) -> List[int]:
        tok = self._ensure_tok()
        return [int(t) for t in tok.encode(text, add_special_tokens=False, split_special_tokens=not special)]

    def detokenize(self, tokens: Sequence[int]) -> str:
        tok = self._ensure_tok()
        return str(tok.decode([int(t) for t in tokens], skip_special_tokens=False))

    @staticmethod
    def _parse_sglang_top(raw_top, k: int) -> TopK:
        # SGLang returns each entry as [logprob, token_id] or [logprob, token_id, text] (or {token_id, logprob}).
        pairs = []
        for entry in raw_top or []:
            if isinstance(entry, dict):
                pairs.append((int(entry["token_id"]), float(entry["logprob"])))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                pairs.append((int(entry[1]), float(entry[0])))
        return sorted(pairs, key=lambda x: (-x[1], x[0]))[:k]

    def score(self, context: Sequence[int], tokens: Sequence[int], k: int = 20,
              temperature: float = 1.0, stats: bool = False) -> List[RefStep]:
        ctx = [int(t) for t in context]
        toks = [int(t) for t in tokens]
        if not toks:
            return []
        if not ctx:
            raise ValueError("context must be non-empty")
        r = self._post("/generate", {
            "input_ids": ctx + toks,
            "sampling_params": {"max_new_tokens": 0, "temperature": 0.0},
            "return_logprob": True,
            "logprob_start_len": len(ctx) - 1,
            "top_logprobs_num": int(k),
        })
        meta_info = r.get("meta_info") or {}
        in_tok_lps = meta_info.get("input_token_logprobs") or []
        in_top_lps = meta_info.get("input_top_logprobs") or []
        # SGLang returns logprob for input_ids[start_len..end]: index 0 corresponds to ctx[-1] (or toks[0] depending
        # on whether start_len is inclusive of the first predicted token). Align strictly by token_id match.
        if len(in_tok_lps) == len(toks) + 1:
            in_tok_lps = in_tok_lps[1:]
            in_top_lps = in_top_lps[1:]
        elif len(in_tok_lps) == len(ctx) + len(toks):
            in_tok_lps = in_tok_lps[len(ctx):]
            in_top_lps = in_top_lps[len(ctx):]
        if len(in_tok_lps) < len(toks) or len(in_top_lps) < len(toks):
            raise RuntimeError(
                f"SGLang returned {len(in_tok_lps)} input_token_logprobs / {len(in_top_lps)} input_top_logprobs, "
                f"need {len(toks)}"
            )
        steps: List[RefStep] = []
        for j, tok in enumerate(toks):
            top = self._parse_sglang_top(in_top_lps[j], k)
            tok_entry = in_tok_lps[j]
            if isinstance(tok_entry, (list, tuple)) and tok_entry and tok_entry[0] is not None:
                lp = float(tok_entry[0])
            elif isinstance(tok_entry, dict) and tok_entry.get("logprob") is not None:
                lp = float(tok_entry["logprob"])
            else:
                lp = float(dict(top).get(tok, -20.0))
            steps.append(RefStep(top=top, lp=lp))
        return steps


def open_referee(spec: str):
    """Open a referee from a CLI string:
      - `http://host:port` or `https://host:port` -> zero-compile `HttpLlamaReferee` (stock `llama-server`)
      - `vllm://host:port/model_id`               -> zero-compile `HttpVllmReferee` (stock `vLLM`)
      - `sglang://host:port/model_id`             -> zero-compile `HttpSglangReferee` (stock `SGLang`)
      - `mlx://model_path_or_hf_id`               -> native Apple Silicon `MlxEngine` (`mlx-lm`)
      - anything else                             -> `LlamaEngine(shlex.split(spec))` (native C++ `lv-engine`)
    """
    import shlex
    s = spec.strip()
    if s.startswith("vllm://"):
        rest = s[len("vllm://"):]
        host_port, _, model_id = rest.partition("/")
        if not model_id:
            raise ValueError("vllm:// referee requires a model id: vllm://host:port/model_id")
        return HttpVllmReferee(f"http://{host_port}", model_id)
    if s.startswith("sglang://"):
        rest = s[len("sglang://"):]
        host_port, _, model_id = rest.partition("/")
        if not model_id:
            raise ValueError("sglang:// referee requires a model id: sglang://host:port/model_id")
        return HttpSglangReferee(f"http://{host_port}", model_id)
    if s.startswith("mlx://"):
        model_id = s[len("mlx://"):]
        if not model_id:
            raise ValueError("mlx:// referee requires a model path or Hugging Face repo id")
        from .mlx_rule import MlxEngine
        return MlxEngine(model_id)
    if s.startswith("http://") or s.startswith("https://"):
        return HttpLlamaReferee(s)
    return LlamaEngine(shlex.split(s))
