# Cooperative mode & single-pass referee on Apple Silicon MLX (`mlx-lm`)

`llmverify/mlx_rule.py` brings both cooperative signed receipts (`llmverify-receipt-v2` + `llmverify-gumbel-v1`) and
single-pass teacher-forced referee scoring directly to Apple Silicon via `mlx-lm`.

## 1. Why MLX fits `llmverify` cleanly

`mlx_lm.generate.generate_step` computes exact full-vocabulary `logprobs = logits - mx.logsumexp(logits, keepdims=True)`
before calling the user-supplied `sampler(logprobs)` callback. `MlxRuleSampler` runs `mx.argpartition` on GPU to pull
only the top-20 `(token_id, logprob)` pairs to host, rounds them to `1e-4` nats, applies `llmverify-gumbel-v1`, records
the exact committed top-20, and returns the chosen token id.

One subtle detail handled automatically: `generate_step` pipelines one asynchronous lookahead step ahead of each yielded
token, so `MlxRuleSampler.committed_tops(len(emitted_tokens))` trims any unused lookahead step on EOS stop.

## 2. Usage

### Cooperative provider (OpenAI-compatible HTTP server with signed receipts)

```bash
python -m llmverify keygen --out provider.key
python -m llmverify serve --mlx-model mlx-community/Qwen3.8-27B-4bit \
    --name qwen3.8-27b-4bit --key provider.key --port 8090
```

### Single-pass MLX referee (black-box audits, receipt verification, or `llmverify proxy`)

```bash
llmverify verify reply.json --key 9f1c... --referee mlx://mlx-community/Qwen3.8-27B-4bit
llmverify proxy --upstream https://provider.example/v1 --referee mlx://mlx-community/Qwen3.8-27B-4bit --port 8099
```

### Direct Python `mlx_lm.generate.generate_step` hook

```python
import mlx.core as mx
import mlx_lm
from mlx_lm.generate import generate_step
from llmverify.mlx_rule import MlxRuleSampler
from llmverify.sampling import SamplingSpec

model, tokenizer = mlx_lm.load("mlx-community/Qwen3.8-27B-4bit")
sampler = MlxRuleSampler(SamplingSpec(mode="gumbel", temperature=0.7, seed=42), key="a" * 32)
tokens = []
for tok, _ in generate_step(mx.array(prompt_ids), model, max_tokens=128, sampler=sampler):
    tokens.append(int(tok))
    if int(tok) in tokenizer.eos_token_ids:
        break
tops = sampler.committed_tops(len(tokens))
```

## 3. Measured on Apple M5 Max (`Qwen3.8-27B-4bit`)

Measured live on an Apple M5 Max (`MLX 0.32.0`, `mlx-lm 0.31.3`, `mlx-community/Qwen3.8-27B-4bit`,
`experiments/results/mlx_m5_max_qwen38_cooperative.json`):

- **Exact receipt & Merkle verification**: 5/5 runs passed every exact check (`greedy T=0`, `gumbel T=0.8 top_p=0.95`,
  both `finish=stop` and `finish=length`, plus `VerifiableProvider` `start`/`step` path); flipping a single token in a
  trace failed immediately on receipt hash, Merkle root, and sampling rule.
- **Throughput**: cooperative generation **24.7–27.9 tok/s**, single-pass prefill referee scoring **185.7–257.5 tok/s**
  (**~9–10× faster than generation**).
- **Decode-vs-prefill agreement**: `regret = 0.00000–0.00262`, `agree = 97.9%–100.0%`, `wgap = 0.0058–0.0246`,
  `topk = 0.038–0.068`.
- **Two real MLX/HF pitfalls handled automatically**:
  1. `mlx_lm.generate.generate_step` computes `logits - mx.logsumexp(logits)` in `bfloat16`, whose rounding error over
     Qwen3.8's 248k vocab can push `sum(exp(top20)) > 1.0`; `extract_top_k(..., renormalize=True)` re-normalizes in
     `float32` on GPU before committing.
  2. Hugging Face `tokenizer.vocab_size` (`248044`) omits added special tokens (`eos = 248046`); `MlxEngine` uses
     `max(model.args.vocab_size, tokenizer.vocab_size, len(tokenizer))` (`248077`).

