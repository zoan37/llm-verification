"""Cooperative sampling rule and single-pass referee backend for Apple Silicon MLX (`mlx-lm`, docs/mlx.md).

Two ways to use it:

1. Drop-in sampler for `mlx_lm.generate.generate_step`:

    from llmverify.mlx_rule import MlxRuleSampler
    from llmverify.sampling import SamplingSpec

    sampler = MlxRuleSampler(SamplingSpec(mode="gumbel", temperature=0.7, seed=42), key=client_nonce)
    for tok, _ in generate_step(prompt_arr, model, max_tokens=128, sampler=sampler):
        ...
    tops = sampler.committed_tops(len(tokens))  # trims any 1-step async lookahead

2. Full `llmverify` Model + Referee backend (`MlxEngine`):

    # Serve cooperative signed receipts directly on Apple Silicon MLX:
    python -m llmverify serve --mlx-model mlx-community/Qwen3.8-27B-4bit --name qwen3.8-27b --key provider.key

    # Or use any local MLX model as a single-pass referee:
    llmverify verify reply.json --key 9f1c... --referee mlx://mlx-community/Qwen3.8-27B-4bit

Import-light at module level: `mlx` and `mlx_lm` are imported lazily so Linux/CPU hosts and CI
can import and test the sampling logic without Apple Silicon installed.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .metrics import RefStep
from .receipt import check_nonce, round_top
from .sampling import COMMIT_K, SamplingSpec, TopK, choose


def extract_top_k(logprobs: Any, k: int = COMMIT_K, *, renormalize: bool = True) -> TopK:
    """Extract canonical rounded top-k `[(token_id, logprob)]` from a 1D or (1, V) MLX or NumPy logprob array.

    `renormalize=True` (default) re-runs `lp - logsumexp(lp)` in float32 before taking top-k:
    `mlx_lm.generate.generate_step` computes `logits - mx.logsumexp(logits)` in bfloat16, whose
    rounding drift over large vocabularies (~248k tokens on Qwen3.8) can make `sum(exp(top))`
    exceed 1.0 and trip `receipt.top_problem`. Re-normalizing in float32 is shift-invariant and
    recovers exact full-vocabulary log-probabilities.
    """
    # Try native MLX fast path (O(V) argpartition on Apple GPU, transferring only k scalars to host).
    mod = type(logprobs).__module__
    if mod.startswith("mlx"):
        import mlx.core as mx
        lp = logprobs.reshape(-1)
        if lp.dtype != mx.float32:
            lp = lp.astype(mx.float32)
        if renormalize:
            lp = lp - mx.logsumexp(lp, keepdims=True)
        v = int(lp.shape[0])
        kk = min(int(k), v)
        if kk < v:
            idx = mx.argpartition(-lp, kth=kk - 1)[:kk]
            vals = lp[idx]
            mx.eval(idx, vals)
            pairs = [(int(i), float(val)) for i, val in zip(idx.tolist(), vals.tolist())]
        else:
            mx.eval(lp)
            pairs = [(int(i), float(val)) for i, val in enumerate(lp.tolist())]
        return round_top(pairs)

    arr = np.asarray(logprobs, dtype=np.float64).reshape(-1)
    if renormalize:
        m = float(np.max(arr))
        arr = arr - (m + float(np.log(np.sum(np.exp(arr - m)))))
    v = int(arr.shape[0])
    kk = min(int(k), v)
    if kk < v:
        part = np.argpartition(-arr, kk - 1)[:kk]
    else:
        part = np.arange(v)
    pairs = [(int(i), float(arr[i])) for i in part]
    return round_top(pairs)


class MlxRuleSampler:
    """Drop-in `sampler` callable for `mlx_lm.generate.generate_step` enforcing `llmverify-gumbel-v1`.

    `generate_step` computes exact full-vocab `logprobs = logits - logsumexp(logits)` and passes
    them directly to `sampler(logprobs)`. Because `generate_step` asynchronously pipelines one
    lookahead step ahead of the yielded token, callers stopping on EOS should take
    `sampler.committed_tops(len(emitted_tokens))` to discard any unused lookahead step.
    """

    def __init__(self, spec: SamplingSpec, key: str, k: int = COMMIT_K):
        self.spec = spec
        self.key = check_nonce(key)
        self.k = int(k)
        self.step: int = 0
        self.tops: List[TopK] = []
        self.tokens: List[int] = []

    def reset(self) -> None:
        self.step = 0
        self.tops.clear()
        self.tokens.clear()

    def committed_tops(self, n_tokens: int) -> List[TopK]:
        if n_tokens > len(self.tops):
            raise ValueError(f"requested {n_tokens} steps but sampler only recorded {len(self.tops)}")
        return list(self.tops[:n_tokens])

    def __call__(self, logprobs: Any) -> Any:
        top = extract_top_k(logprobs, self.k)
        tok = choose(top, self.spec, self.key, self.step)
        self.tops.append(top)
        self.tokens.append(tok)
        self.step += 1
        if type(logprobs).__module__.startswith("mlx"):
            import mlx.core as mx
            return mx.array([tok], dtype=mx.uint32)
        return np.array([tok], dtype=np.uint32)


def _compute_full_vocab_stats_np(logprobs_1d: np.ndarray, tok: int, temperature: float = 1.0) -> dict:
    """Exact full-vocabulary RefStep statistics (entropy, m2, mass_above, tail_mass, rank, lp_max, lp_t)."""
    lp = np.asarray(logprobs_1d, dtype=np.float64).reshape(-1)
    lp_max = float(np.max(lp))
    lp_tok = float(lp[tok])
    if temperature != 1.0 and temperature > 0.0:
        scaled = lp / float(temperature)
        m = float(np.max(scaled))
        lse = m + float(np.log(np.sum(np.exp(scaled - m))))
        lp_t_vec = scaled - lse
    else:
        lp_t_vec = lp
    lp_t = float(lp_t_vec[tok])
    p = np.exp(lp_t_vec)
    # Use log probabilities directly where p > 0 to avoid 0 * -inf = NaN.
    neg_lp = -lp_t_vec
    entropy = float(np.sum(p * neg_lp))
    m2 = float(np.sum(p * (neg_lp * neg_lp)))
    higher = lp_t_vec > lp_t
    mass_above = float(np.sum(p[higher]))
    rank = int(np.sum(higher))
    tail_mass = float(np.sum(p[p < 1e-4]))
    return {
        "lp": lp_tok,
        "lp_t": lp_t,
        "entropy": entropy,
        "m2": m2,
        "mass_above": mass_above,
        "tail_mass": tail_mass,
        "rank": rank,
        "lp_max": lp_max,
    }


class MlxEngine:
    """Full `llmverify` Model + single-pass Referee backed by Apple Silicon `mlx-lm`.

    Implements `meta`, `eos_ids`, `n_vocab`, `tokenize`, `detokenize`, `start`, `step`, and
    `score`, plus `generate_cooperative` using `mlx_lm.generate.generate_step`.
    """

    def __init__(
        self,
        model_path: str,
        *,
        model: Any = None,
        tokenizer: Any = None,
        eos_ids: Optional[Sequence[int]] = None,
        prefill_step_size: int = 2048,
        kv_bits: Optional[int] = None,
        kv_group_size: int = 64,
        quantized_kv_start: int = 0,
        max_kv_size: Optional[int] = None,
    ):
        self.model_path = str(model_path)
        self.prefill_step_size = int(prefill_step_size)
        self.kv_bits = kv_bits
        self.kv_group_size = int(kv_group_size)
        self.quantized_kv_start = int(quantized_kv_start)
        self.max_kv_size = None if max_kv_size is None else int(max_kv_size)
        if model is None or tokenizer is None:
            import mlx_lm
            loaded_model, loaded_tok = mlx_lm.load(self.model_path)
            self.model = loaded_model if model is None else model
            self.tok = loaded_tok if tokenizer is None else tokenizer
        else:
            self.model = model
            self.tok = tokenizer
        self._cache: Any = None
        self._meta = self._build_meta(eos_ids)

    def _hf_tok(self):
        # mlx_lm wraps HuggingFace tokenizers in TokenizerWrapper (`_tokenizer`).
        return getattr(self.tok, "_tokenizer", self.tok)

    def _build_meta(self, eos_ids: Optional[Sequence[int]]) -> dict:
        ht = self._hf_tok()
        if eos_ids is None:
            eids: List[int] = []
            raw_eos = getattr(self.tok, "eos_token_ids", None)
            if raw_eos:
                eids.extend(int(x) for x in raw_eos)
            elif getattr(ht, "eos_token_id", None) is not None:
                v = ht.eos_token_id
                eids.extend([int(v)] if isinstance(v, int) else [int(x) for x in v])
            eos_list = sorted(set(eids))
        else:
            eos_list = sorted({int(x) for x in eos_ids})
        bos = getattr(ht, "bos_token_id", None)
        add_bos = False
        if bos is not None:
            try:
                enc = ht.encode("a", add_special_tokens=True)
                add_bos = bool(enc and int(enc[0]) == int(bos))
            except Exception:
                add_bos = False
        model_vocab = int(getattr(getattr(self.model, "args", None), "vocab_size", 0) or 0)
        tok_vocab = int(getattr(ht, "vocab_size", 0) or 0)
        tok_len = len(ht) if hasattr(ht, "__len__") else 0
        n_vocab = max(model_vocab, tok_vocab, tok_len)
        return {
            "chat_template": getattr(ht, "chat_template", None) or "",
            "add_bos": add_bos,
            "bos": int(bos) if bos is not None else -1,
            "eos": eos_list,
            "n_vocab": n_vocab,
            "desc": f"mlx:{self.model_path}",
        }

    @property
    def meta(self) -> dict:
        return self._meta

    @property
    def eos_ids(self) -> List[int]:
        return list(self._meta["eos"])

    @property
    def n_vocab(self) -> int:
        return int(self._meta["n_vocab"])

    def tokenize(self, text: str, special: bool = False) -> List[int]:
        ht = self._hf_tok()
        try:
            return [int(t) for t in ht.encode(text, add_special_tokens=False, split_special_tokens=not special)]
        except TypeError:
            return [int(t) for t in ht.encode(text, add_special_tokens=False)]

    def detokenize(self, tokens: Sequence[int]) -> str:
        ht = self._hf_tok()
        return str(ht.decode([int(t) for t in tokens], skip_special_tokens=False))

    def _new_cache(self, max_kv_size: Optional[int] = None) -> Any:
        from mlx_lm.models import cache as mlx_cache
        pc = mlx_cache.make_prompt_cache(self.model, max_kv_size=max_kv_size)
        if max_kv_size is not None:
            # Work around mlx-lm make_prompt_cache silently ignoring max_kv_size on
            # hybrid models that define model.make_cache() (e.g. Qwen3.5/3.8 DeltaNet+Attention).
            pc = [
                mlx_cache.RotatingKVCache(max_size=int(max_kv_size), keep=4)
                if type(c) is mlx_cache.KVCache
                else c
                for c in pc
            ]
        return pc

    def _logits_to_logprobs(self, logits: Any):
        import mlx.core as mx
        f = logits.astype(mx.float32) if logits.dtype != mx.float32 else logits
        return f - mx.logsumexp(f, axis=-1, keepdims=True)

    def start(self, context: Sequence[int], k: int = COMMIT_K) -> TopK:
        import mlx.core as mx
        ctx = [int(t) for t in context]
        if not ctx:
            raise ValueError("context must be non-empty")
        self._cache = self._new_cache()
        arr = mx.array(ctx, dtype=mx.int32)
        pos = 0
        while len(ctx) - pos > self.prefill_step_size:
            chunk = arr[pos:pos + self.prefill_step_size][None]
            self.model(chunk, cache=self._cache)
            mx.eval([c.state for c in self._cache])
            pos += self.prefill_step_size
        logits = self.model(arr[pos:][None], cache=self._cache)[:, -1, :]
        lps = self._logits_to_logprobs(logits)
        return extract_top_k(lps, k)

    def step(self, token: int, k: int = COMMIT_K) -> TopK:
        import mlx.core as mx
        if self._cache is None:
            raise RuntimeError("call start() before step()")
        logits = self.model(mx.array([[int(token)]], dtype=mx.int32), cache=self._cache)[:, -1, :]
        lps = self._logits_to_logprobs(logits)
        return extract_top_k(lps, k)

    def generate_cooperative(
        self,
        prompt_ids: Sequence[int],
        spec: SamplingSpec,
        max_tokens: int,
        nonce: str,
    ) -> Tuple[List[int], List[TopK], str]:
        """Generate up to `max_tokens` tokens using `mlx_lm.generate.generate_step` + `MlxRuleSampler`."""
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        sampler = MlxRuleSampler(spec, nonce, k=COMMIT_K)
        eos_set = set(self.eos_ids)
        prompt_arr = mx.array([int(t) for t in prompt_ids], dtype=mx.int32)
        tokens: List[int] = []
        finish = "length"
        step_kwargs: Dict[str, Any] = {
            "max_tokens": int(max_tokens),
            "sampler": sampler,
            "prefill_step_size": (
                min(self.prefill_step_size, max(64, self.max_kv_size // 2))
                if self.max_kv_size is not None
                else self.prefill_step_size
            ),
            "kv_bits": self.kv_bits,
            "kv_group_size": self.kv_group_size,
            "quantized_kv_start": self.quantized_kv_start,
            "max_kv_size": self.max_kv_size,
        }
        if self.max_kv_size is not None:
            step_kwargs["prompt_cache"] = self._new_cache(max_kv_size=self.max_kv_size)
        for tok, _ in generate_step(prompt_arr, self.model, **step_kwargs):
            tid = int(tok)
            tokens.append(tid)
            if tid in eos_set:
                finish = "stop"
                break
        tops = sampler.committed_tops(len(tokens))
        return tokens, tops, finish

    def score(
        self,
        context: Sequence[int],
        tokens: Sequence[int],
        k: int = COMMIT_K,
        temperature: float = 1.0,
        stats: bool = True,
    ) -> List[RefStep]:
        """Single-pass teacher-forced referee scoring on Apple Silicon MLX (cold KV cache per call)."""
        import mlx.core as mx
        ctx = [int(t) for t in context]
        toks = [int(t) for t in tokens]
        if not toks:
            return []
        if not ctx:
            raise ValueError("context must be non-empty")
        # Full sequence needed to predict toks[0..m-1] is ctx + toks[:-1], read at indices len(ctx)-1 .. end.
        seq = ctx + toks[:-1]
        start_idx = len(ctx) - 1
        cache = self._new_cache()
        arr = mx.array(seq, dtype=mx.int32)
        pos = 0
        steps: List[RefStep] = []
        tok_cursor = 0
        while pos < len(seq):
            end = min(len(seq), pos + self.prefill_step_size)
            chunk = arr[pos:end][None]
            logits = self.model(chunk, cache=cache)[0]  # (chunk_len, V)
            # Only materialize logprobs for positions >= start_idx.
            keep_from = max(0, start_idx - pos)
            if keep_from < (end - pos):
                sub_lps = self._logits_to_logprobs(logits[keep_from:])
                mx.eval(sub_lps)
                for r in range(int(sub_lps.shape[0])):
                    row = sub_lps[r]
                    tok = toks[tok_cursor]
                    tok_cursor += 1
                    top = extract_top_k(row, k)
                    if stats:
                        np_row = np.asarray(row, dtype=np.float64)
                        st = _compute_full_vocab_stats_np(np_row, tok, temperature=temperature)
                        steps.append(RefStep(
                            top=top,
                            lp=st["lp"],
                            lp_t=st["lp_t"],
                            entropy=st["entropy"],
                            m2=st["m2"],
                            mass_above=st["mass_above"],
                            tail_mass=st["tail_mass"],
                            rank=st["rank"],
                            lp_max=st["lp_max"],
                        ))
                    else:
                        lp_val = float(row[tok].item())
                        steps.append(RefStep(top=top, lp=lp_val))
            else:
                mx.eval([c.state for c in cache])
            pos = end
        assert len(steps) == len(toks) and not any(math.isnan(s.lp) for s in steps)
        return steps
