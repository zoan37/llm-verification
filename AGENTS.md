# AGENTS.md — Quick Guide for Coding Agents

This repo (`llmverify`) checks whether an LLM endpoint is actually running the weights, samplers, grammars, and privacy guarantees it claims.
Keep claims strictly grounded in [docs/soundness.md](docs/soundness.md): never overclaim what a statistical test proves.
For the concise, portable procedural workflow and Symptom → Root Cause table, see [skills/llm-verification/SKILL.md](skills/llm-verification/SKILL.md) and [docs/detective-playbook.md](docs/detective-playbook.md).

## 1. Fast Setup & Zero-GPU Sanity Check

```bash
uv venv && uv pip install -e ".[dev]"
llmverify doctor                     # checks Python deps, GPU, lv-engine binary, API keys
llmverify demo --html demo.html      # 1-second zero-GPU demo + standalone HTML scorecard
pytest -q                            # full test suite (runs on ToyLM, no GPU required)
```

## 2. Common Tasks

### A. Fast Zero-GPU Provider Vetting (`suite`, `detective`, `eval-model`, `diff`, `vision-canary`, `scorecard`, `exchange_forensics`)
When vetting a new model (including 200B–700B+ models too large to run locally) or multi-provider router/exchange:

```bash
# 1. Unified Tier A + B live probe battery (18 probes, hard USD budget cap, polymorphic prompt rotation)
llmverify catalog
llmverify suite --model qwen/qwen4-35b-a3b --budget-usd 2.0 --rotate-prompts \
  --raw-out data/live --out q4.json --html q4.html
llmverify detective q4.json --raw-dir data/live/<date>/qwen__qwen4-35b-a3b

# 2. Push-button 8-probe A+..F provider integrity scorecard across live OpenRouter endpoints
python tools/provider_integrity_scorecard.py --models openai/gpt-oss-120b google/gemma-4-26b-a4b-it

# 3. Referee-free multi-provider consensus, shared-backend detection & reference-free invariants (zero GPU!)
llmverify eval-model --model deepseek/deepseek-v4.1-flash --n 16 --budget-usd 1.5 \
  --out ds.json --html ds_scorecard.html

# Offline re-analysis of any saved capture directory (supports optional --anchor <tag>)
llmverify eval-model --raw-dir data/raw/qwen__qwen3.8-27b --html qwen38.html

# 4. On-demand drift diff between any two eval-model or snapshot JSON reports
llmverify diff old.json new.json --fail-on-regression

# 5. Vision token-ceiling, silent downscaling & undocumented max_images cap canary (pure stdlib PNGs)
llmverify vision-canary --base-url https://openrouter.ai/api/v1 --model z-ai/glm-5.3-flash --probe-max-images
llmverify vision-canary --from-receipts experiments/vision_charts/results/bench_results.json

# 6. Zero-PyTorch sub-1-MiB neural verifier self-test (all 4 INT8 roles, ~145 ms on CPU)
llmverify neural-selftest
```

- **Exchange & router forensics (`llmverify/exchange_forensics.py`):** pure-Python detectors for `±0.25%` Triangular-PDF price-jitter bots (with constant-FX exoneration), penny-jumper undercut bots, clearinghouse `ceil(bytes/4)` / GPT-4V tile payout haircuts, byte/turn prefix-injection KV wipes, fake-residency cross-region KV collisions, and parameter compliance (`detect_price_jitter_bot`, `detect_penny_jumper`, `audit_clearinghouse_settlement`, `detect_prefix_injection_cliff`, `detect_fake_residency_kv`, `audit_parameter_compliance`).
- **Epistemic note:** `eval-model` / `suite` separate **Tier A reference-free invariants** (logprob alignment, `T=1` self-consistency, MoE-calibrated `T=0` determinism, response-caching, tool-CFG & parser integrity, stalls — which hold even if 100% of providers are degraded) from **Tier B peer consensus** (which has a `<50%` breakdown point and *cannot* rule out universal degradation without a Tier C referee below). Always run the `no_sys` vs `system: ""` + `3×` `T=0, seed=42` disambiguation pair and check BPE `aligned_frac` before attributing divergence to bad weights.

### B. Black-box referee audit of any OpenAI-compatible endpoint
Works with either a **zero-compile HTTP referee** (any stock `llama-server` or `vLLM` you already have running!) or the faster native C++ `lv-engine`:

```bash
# Zero-compile option 1: point directly at an existing stock llama-server (+ interactive HTML scorecard!)
llmverify audit --base-url https://host/v1 --model MODEL_NAME --logprobs \
  --referee http://127.0.0.1:8080 --html audit_report.html

# Zero-compile option 2: point directly at a vLLM server (1-pass prompt_logprobs)
llmverify audit --base-url https://host/v1 --model MODEL_NAME --logprobs \
  --referee vllm://127.0.0.1:8000/MODEL_ID --html audit_report.html

# Fastest option: build native C++ lv-engine against llama.cpp (1-pass prefill)
cmake -S engine -B engine/build -DLLAMA_CPP_DIR=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
llmverify audit --base-url https://host/v1 --model MODEL_NAME --logprobs \
  --referee "engine/build/lv-engine -m /path/to/model.gguf -c 8192" --html audit_report.html
```

To prevent endpoints from memorizing static audit prompts, generate commit-reveal rotating sets with `prompts/generate.py --drand --commit-out commit.json` (or `experiments/snapshot.py --rotate-prompts`).

Compare reported `greedy_regret` against an honest machine scored with the same referee (see [docs/black-box.md](docs/black-box.md)).
Note: on Blackwell GPUs (GB10 / RTX 50xx) with MXFP4/NVFP4 weights, pass `-ub 8` to avoid batched FP4 activation drift (`engine.fp4_referee_guard`).

### C. Cooperative signed receipts, offline Merkle replay & Exact Tier
- Serve signed receipts: `llmverify keygen && llmverify serve --model model.gguf --name my-model` (or wrap vLLM with `VLLM_BATCH_INVARIANT=1`, see [docs/vllm.md](docs/vllm.md) and [docs/exact-tier.md](docs/exact-tier.md)).
- Verify a saved completion offline: `llmverify verify reply.json --key <pubhex> --referee "..."`.
- Verify a signed receipt + compact binary `LVM1` Merkle `SpanProof` offline: `llmverify replay bundle.json --key <pubhex>`.

### D. Protect an AI agent with Verify-Before-Act (`llmverify proxy` & `llmverify/guard.py`)
- **Drop-in HTTP proxy** (supports both JSON and safe buffered `stream: true` SSE!):
  ```bash
  llmverify proxy --upstream https://host/v1 --referee http://127.0.0.1:8080 --port 8099
  ```
  Point any OpenAI SDK / coding agent at `http://127.0.0.1:8099/v1`: benign turns pass through at `0 ms` (`X-LLMVerify-Status: DEFERRED`), while tool calls or high-value turns (`X-LLMVerify-Value-USD > 25`) are synchronously verified before reaching the agent and blocked with `HTTP 409` on rogue/hijacked outputs. Live counters live at `GET /v1/llmverify/status`.
- **Programmatic guard**: wrap `VerifyingClient` with `VerifyBeforeActGuard` + `RiskPolicy.from_audit_economics(...)` and compact binary Merkle span proofs (`merkle.pack_span_proof`, ~2.7 KB) + `guard.verify_merkle_span(...)` (~120 ms on a single GPU).

### E. Statistical detectors, sampling forensics & power analysis (`llmverify/stats.py`, `llmverify/power.py`)
- `Ledger` runs the anytime-valid detector stack merged via `CombinedEProcess` (Vovk–Wang arithmetic merger) and `MultivariateEProcess` (pre-bet linearity-of-expectation vector scalarization, valid under arbitrary correlation):
  - `EProcess` (steady shift), `ChangepointEProcess` (delayed-onset sleeper), `TailSpikeEProcess` (multi-scale 0.5%–30% sporadic cheater).
- Sampling forensics: `effective_temperature` (closed-form Fisher-scoring MLE + 95% CI), `head_pit_test`, and `sampling_diagnosis` disentangle pure `top_p`/`min_p` tail truncation from silent temperature lowering and model/quant drift.
- Estimate required tokens/spans and GPU prefill cost with `llmverify/power.py`.
- Attack generators for red-teaming live in `llmverify/attacks.py` (`SwapModel`, `Launder`, `ConfidentDraft`, `ContextTruncation`, `SamplerSkew`, `ExactSpeculative`, `LossySpeculative`, `ToolHistoryTamper`, `HiddenMessage`, `PartTime`).

### F. 4-Root Offline Hardware TEE X-Ray, Reproducible Measurements, 42-Vector Gauntlet & Zero-KMS E2EE Proxy
- **Reproducible launch measurements & manifests** (`llmverify/measure.py`, `enclave/`): compute deterministic Intel TDX `MRTD` + `RTMR3`, AMD SEV-SNP `LAUNCH_DIGEST` (ABI Section 7.3), AWS Nitro `PCR0/1/2`, and 4 KiB `dm-verity` weights Merkle roots into `llmverify-enclave-manifest-v1`:
  ```bash
  llmverify measure tdx --firmware OVMF_TDVF.fd --weights model.gguf --manifest-out enclave-manifest.json
  ```
- **Zero-oracle 4-root X-Ray** (`llmverify/xray.py`): auto-detects and verifies **AMD SEV-SNP**, **Intel TDX DCAP v4/v5**, **NVIDIA Hopper/Blackwell SPDM + XML-DSig RIMs**, and **AWS Nitro COSE_Sign1 P-384** offline:
  ```bash
  llmverify xray https://host/v1/attestation/report --fresh-nonce-param nonce --require-gpu-binding --manifest enclave-manifest.json --html passport.html
  llmverify gauntlet --html gauntlet.html   # 42-vector adversarial TEE verifier gauntlet (all 4 roots + splice/replay/manifest/privacy)
  llmverify privacy --engine sglang -- --disable-radix-cache   # 4-engine silent log-leak & KV-bleed CI gate
  ```
- **TEE-gated & Zero-KMS E2EE Agent Proxy** (`llmverify/proxy.py`):
  - Pre-forward X-Ray gate (blocks DEBUG/spliced/replayed upstreams with `HTTP 503` before sending prompts): `llmverify proxy --upstream https://host/v1 --referee http://127.0.0.1:8080 --tee-attestation-url https://host/v1/attestation/report --tee-nonce-param nonce --require-gpu-binding`.
  - Full E2EE tunnel (`X25519 + ChaCha20-Poly1305` + quote-bound Ed25519 receipts, JSON & `stream: true` SSE, receipts export at `GET /v1/llmverify/receipts`): `llmverify proxy --upstream https://enclave-host --referee http://127.0.0.1:8080 --tee-e2ee --tee-model-sha256 <HEX>`.
- **Reusable GitHub Action**: `action.yml` runs `gauntlet`, `privacy`, and `xray --manifest` in CI.

## 3. Code & Testing Conventions
- Pure Python stdlib + `numpy`, `cryptography`, `jinja2` — keep dependencies minimal.
- Every new attack or defense should ship with a fast deterministic test in `tests/` (using `ToyLM` so CI needs no GPU) and an honest entry in `docs/soundness.md`.
