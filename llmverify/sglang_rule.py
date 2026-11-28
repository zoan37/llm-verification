"""The llmverify public sampling rule as an SGLang CustomLogitProcessor (docs/sglang.md).

Launch SGLang with custom logit processors enabled:

    python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000 \
        --enable-custom-logit-processor

And front it with the llmverify signing server:

    python -m llmverify serve --upstream http://127.0.0.1:30000 --sglang-model Qwen/Qwen3-8B \
        --sglang-trace-dir /dev/shm/llmverify-sglang --name qwen3-8b --key provider.key --port 8090

Why the sidecar trace directory (or deterministic prefill fallback) is needed:
Unlike vLLM's `raw_logprobs` (which are captured *before* logits processors), SGLang computes
`output_top_logprobs` *after* `CustomLogitProcessor.__call__`. Masking non-chosen tokens to `-inf`
would collapse SGLang's returned top-logprobs to a single 0.0 entry. Recording the exact pre-mask
rounded top-20 per step in `--sglang-trace-dir` (keyed by the validated hex client nonce, on tmpfs
like `/dev/shm`) captures the exact decode-time commitments with zero extra forward pass. When
running SGLang remotely with `--enable-deterministic-inference` and no shared tmpfs, `SglangUpstream`
can omit `--sglang-trace-dir` and recover the top-20 via a single `max_new_tokens=0` prefill pass,
still refusing to sign unless `choose(top, spec, nonce, step) == token` holds at every step.

Import-light at module level: works cleanly in tests even when `sglang` or `torch` is not installed.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .receipt import check_nonce, round_top
from .sampling import COMMIT_K, SamplingSpec, TopK, choose

PREFIX = "llmverify_"
_SAFE_NONCE_RE = re.compile(r"^[0-9a-fA-F]{16,128}$")

try:
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor as _BaseProcessor
except ImportError:  # pragma: no cover - optional runtime dependency
    class _BaseProcessor:  # type: ignore[no-redef]
        def __call__(self, logits, custom_param_list=None):
            raise NotImplementedError

        @classmethod
        def to_str(cls) -> str:
            raise RuntimeError("sglang is required to serialize CustomLogitProcessor via .to_str()")


def spec_from_params(params: Dict[str, Any]) -> Tuple[SamplingSpec, str]:
    """Strict parsing matching SamplingSpec.from_request and check_nonce."""
    body = {name: params.get(PREFIX + name) for name in ("temperature", "top_k", "top_p", "min_p", "seed")}
    return SamplingSpec.from_request(body), check_nonce(params.get(PREFIX + "key"))


def make_sglang_custom_params(
    spec: SamplingSpec,
    nonce: str,
    *,
    trace_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the per-request `custom_params` dictionary sent to SGLang `/generate`."""
    clean_nonce = check_nonce(nonce)
    params: Dict[str, Any] = {
        PREFIX + "key": clean_nonce,
        PREFIX + "seed": spec.seed,
        PREFIX + "temperature": spec.temperature,
        PREFIX + "top_k": spec.top_k,
        PREFIX + "top_p": spec.top_p,
        PREFIX + "min_p": spec.min_p,
    }
    if trace_dir:
        params[PREFIX + "trace_dir"] = str(trace_dir)
    return params


def _trace_path(trace_dir: str, nonce: str) -> Path:
    if not _SAFE_NONCE_RE.match(nonce):
        raise ValueError("trace nonce must be 16-128 hex characters")
    base = Path(trace_dir).resolve()
    p = (base / f"{nonce}.jsonl").resolve()
    if p.parent != base:
        raise ValueError("unsafe trace path")
    return p


def _append_trace_step(trace_dir: str, nonce: str, step: int, token: int, top: TopK) -> None:
    p = _trace_path(trace_dir, nonce)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"step": int(step), "token": int(token), "top": [[int(i), float(v)] for i, v in top]}) + "\n"
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


def read_sglang_trace(trace_dir: str, nonce: str, *, unlink: bool = True) -> Tuple[List[int], List[TopK]]:
    """Read and validate the per-step decode trace written by `LlmverifySglangProcessor`."""
    p = _trace_path(trace_dir, nonce)
    if not p.exists():
        raise RuntimeError(f"missing SGLang decode trace for nonce {nonce[:12]}... at {p}")
    try:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    finally:
        if unlink:
            try:
                p.unlink()
            except OSError:
                pass
    tokens: List[int] = []
    tops: List[TopK] = []
    for idx, row in enumerate(rows):
        if int(row["step"]) != idx:
            raise RuntimeError(f"non-contiguous SGLang trace step: expected {idx}, got {row['step']}")
        tokens.append(int(row["token"]))
        tops.append([(int(tid), float(lp)) for tid, lp in row["top"]])
    return tokens, tops


def _row_top_k_logprobs(row: Any, k: int = COMMIT_K) -> TopK:
    """Compute exact float32 log_softmax top-k for a 1D torch.Tensor or numpy.ndarray row."""
    try:
        import torch
        if isinstance(row, torch.Tensor):
            f = row.detach().to(torch.float32)
            lse = torch.logsumexp(f, dim=-1, keepdim=True)
            lps = f - lse
            kk = min(k, int(lps.shape[-1]))
            vals, ids = torch.topk(lps, kk, dim=-1)
            return round_top(list(zip(ids.tolist(), vals.tolist())))
    except ImportError:
        pass
    import numpy as np
    arr = np.asarray(row, dtype=np.float64)
    m = float(np.max(arr))
    lse = m + float(np.log(np.sum(np.exp(arr - m))))
    lps = arr - lse
    kk = min(k, arr.shape[-1])
    if kk < arr.shape[-1]:
        part = np.argpartition(-lps, kk - 1)[:kk]
    else:
        part = np.arange(arr.shape[-1])
    pairs = [(int(i), float(lps[i])) for i in part]
    return round_top(pairs)


class LlmverifySglangProcessor(_BaseProcessor):
    """SGLang `CustomLogitProcessor` enforcing `llmverify-gumbel-v1`.

    Works on batched tensors `(B, V)` (or 1D `(V,)`) for both PyTorch tensors and NumPy arrays.
    Requests without `llmverify_key` in their `custom_params` pass through untouched.
    """

    def __call__(self, logits: Any, custom_param_list: Optional[Sequence[Optional[Dict[str, Any]]]] = None) -> Any:
        if not custom_param_list:
            return logits
        is_1d = getattr(logits, "ndim", 2) == 1
        n_rows = 1 if is_1d else int(logits.shape[0])
        if len(custom_param_list) != n_rows:
            raise ValueError(f"custom_param_list length ({len(custom_param_list)}) != batch size ({n_rows})")
        for row_idx, params in enumerate(custom_param_list):
            if not params or (PREFIX + "key") not in params:
                continue
            spec, key = spec_from_params(params)
            step = int(params.get("_step", 0))
            row = logits if is_1d else logits[row_idx]
            top = _row_top_k_logprobs(row, COMMIT_K)
            chosen = choose(top, spec, key, step)
            trace_dir = params.get(PREFIX + "trace_dir")
            if trace_dir:
                _append_trace_step(str(trace_dir), key, step, chosen, top)
            params["_step"] = step + 1
            keep_val = float(row[chosen].item()) if hasattr(row[chosen], "item") else float(row[chosen])
            if is_1d:
                logits[:] = float("-inf")
                logits[chosen] = keep_val
            else:
                logits[row_idx, :] = float("-inf")
                logits[row_idx, chosen] = keep_val
        return logits
