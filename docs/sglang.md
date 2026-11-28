# Cooperative mode & zero-compile referee on SGLang

`llmverify/sglang_rule.py` implements the `llmverify-gumbel-v1` public sampling rule as an SGLang
`CustomLogitProcessor`, and `llmverify/engine.py` (`HttpSglangReferee`) turns any stock SGLang server into a
zero-compile single-pass referee (`sglang://host:port`).

## 1. Zero-compile SGLang referee (works on stock SGLang today)

Any unmodified SGLang server can referee black-box audits, cooperative receipts, or `llmverify proxy` in a single
prefill pass via `/generate` (`max_new_tokens=0`, `return_logprob=true`, `top_logprobs_num=20`,
`logprob_start_len=len(context)-1`):

```bash
python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000

# Verify a cooperative reply, audit an external endpoint, or guard an agent:
llmverify verify reply.json --key 9f1c... --referee sglang://127.0.0.1:30000/Qwen/Qwen3-8B
llmverify proxy --upstream https://provider.example/v1 --referee sglang://127.0.0.1:30000/Qwen/Qwen3-8B --port 8099
```

## 2. Cooperative provider on SGLang

Start SGLang with `--enable-custom-logit-processor` (and optionally `--enable-deterministic-inference` for
batch-invariant execution) and front it with `llmverify serve --sglang-model`:

```bash
PYTHONPATH=/path/to/llm-verification python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3-8B --port 30000 --enable-custom-logit-processor

python -m llmverify keygen --out provider.key
python -m llmverify serve --upstream http://127.0.0.1:30000 \
    --sglang-model Qwen/Qwen3-8B \
    --sglang-trace-dir /dev/shm/llmverify-sglang \
    --name qwen3-8b --key provider.key --port 8090
```

### Why `--sglang-trace-dir`?

Unlike vLLM (whose `raw_logprobs` are captured *before* logits processors), SGLang computes `output_top_logprobs`
*after* `CustomLogitProcessor.__call__`. Masking non-chosen tokens to `-inf` forces SGLang's greedy sampler
(`temperature=0`) to emit the exact `llmverify-gumbel-v1` token, but collapses `output_top_logprobs` to a single
entry.

Passing `--sglang-trace-dir /dev/shm/llmverify-sglang` causes `LlmverifySglangProcessor` to record each step's exact
pre-mask rounded top-20 logprobs to a per-nonce file on tmpfs (`0600` permissions, unlinked immediately after the
front end reads and verifies every step). If `--sglang-trace-dir` is omitted (e.g., remote SGLang running with
`--enable-deterministic-inference`), `SglangUpstream` recovers the top-20 via a single `max_new_tokens=0` prefill pass
and still refuses to sign unless `choose(top, spec, nonce, step) == token` passes at every step.
