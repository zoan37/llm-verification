# llm-verification

**Is this endpoint really serving the model it claims?**

When you call "Qwen3.8-27B" or "gpt-oss-20b" through an API, you are trusting the provider. They might serve a
harsher quantization, a smaller model, skip part of the computation, inject a system prompt, or have a bug in
their output path. This repo checks, as rigorously as the evidence allows, and is explicit about where the
checks stop.

Two modes, the second with a stricter exact tier:

- **Black-box audits** of any OpenAI-compatible endpoint (e.g. every provider of a model on OpenRouter). A
  referee running the true weights replays each reply and measures how well the tokens (and logprobs, when
  offered) fit the real model. Results are published per provider as distances with confidence intervals, a
  0-100 fidelity score, and integrity flags.
- **Cooperative mode** (the llmverify protocol) for providers that opt in by running the llmverify provider (or implementing
  [the receipt spec](docs/receipt-spec.md) in their own engine). Every reply comes with a signed receipt over
  the exact prompt tokens, output tokens and top-20 logprobs, sampled with a public seeded rule the client
  controls. Tampering, hidden prompts, laundered logprobs and grinding become *exact* failures, not statistics,
  and any reply can be re-checked by any referee later.
- **Exact tier**, for cooperative providers on vLLM in batch-invariant mode: a referee on any GPU of the same group
  (Ampere/Ada: RTX 3090/4090, A6000, A100, L40S; Blackwell: RTX 5090, RTX PRO 6000, DGX Spark) reproduces every
  committed number to the last digit in one scoring pass. Measured: 0 false alarms in over 300,000 honest tokens,
  every edited reply caught at the edited token. See [docs/exact-tier.md](docs/exact-tier.md) and [docs/vllm.md](docs/vllm.md).

[What this can and cannot prove](docs/soundness.md) is the most important document here. **Agent / researcher master index:** [`docs/detective-playbook.md`](docs/detective-playbook.md) and [`zoan.space/llm-verification/llms.txt`](https://zoan.space/llm-verification/llms.txt). Results so far:
[experiments/README.md](experiments/README.md), and as a website at
[zoan.space/llm-verification](https://zoan.space/llm-verification/) — including our
[**510 GB `DeepSeek-V4.1-Flash-1214` Datacenter-GPU Audit (Day-0 26 → Wave 6 48 Live Endpoints + 49-Endpoint Tool-Schema CFG Audit)**](https://zoan.space/llm-verification/deepseek-v41-audit.html) ([Markdown report](docs/suite102-deepseek-v41-datacenter-audit.md), [canonical JSON](experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json)),
[**Shipped Sub-1-MiB Zero-PyTorch Neural Verifiers (`Axial2D v2/v3` + `71 KiB` `BlackBox1D-Sample` + 0-Weight White-Box `TailRankCoherence` & Spatial-Moment Regret Torque) & 133 Lean 4 Theorems (28 Modules, 34k Exact-`Q` Fuzz)**](https://zoan.space/llm-verification/neural-verifier.html) ([`lean/README.md`](lean/README.md)),
[21-Provider + Big Tech (Apple PCC & Google Oak) Confidential AI Scorecard](https://zoan.space/llm-verification/confidential-ai.html),
[4-Engine Silent Log-Leak Study](https://zoan.space/llm-verification/engine-leaks.html) (SGLang, vLLM, `llama.cpp`, Ollama),
[Chart-Vision Token Ceilings & `max_images` Study](https://zoan.space/llm-verification/vision-charts.html),
[**Architect Liquid Inference, Asari AI & Marin 320-Wave Ecosystem Audit**](https://zoan.space/llm-verification/architect.html) (31 providers, 6 hardware referees, `±0.25%` Triangular-PDF jitter bot, nanodollar clearinghouse cap bug, `4,092→4,093B` KV wipe, fake-EU residency), and
[4-of-4 Offline Browser WebCrypto TEE Verifier](https://zoan.space/llm-verification/tee-demo.html) (AMD SEV-SNP + Intel TDX DCAP v4/v5 + NVIDIA Hopper/Blackwell SPDM/RIMs + AWS Nitro COSE_Sign1).

Guides: [black-box method](docs/black-box.md), [cooperative mode](docs/cooperative.md),
[receipt spec](docs/receipt-spec.md), [vLLM integration](docs/vllm.md), [SGLang integration](docs/sglang.md),
[Apple Silicon MLX integration](docs/mlx.md), [running an exact tier](docs/exact-tier.md),
[detective playbook](docs/detective-playbook.md), [real-silicon calibration matrix](docs/real-silicon-matrix.md),
[deployment readiness](docs/readiness.md).

## How it works (one paragraph)

At every step a language model assigns probabilities to every possible next token. A referee running the claimed
weights can compute those probabilities for an existing reply in one forward pass (much cheaper than generating
it), then ask: are these the tokens this model would choose (`regret`)? Do the provider's reported probabilities
match (`wgap`)? Is sampled text distributed like this model's samples (PIT and likelihood tests, which need no
calibration)? Different hardware usually computes slightly different numbers (floating-point order differs), so
these verdicts compare against measured honest noise and known cheats run through the same pipeline. Where provider
and referee run batch-invariant kernels on GPUs of one group, the numbers agree exactly and any difference is proof.

## Layout

| Path | What |
|---|---|
| `llmverify/sampling.py` | public decoding rule: greedy or seeded Gumbel-max |
| `llmverify/metrics.py`, `stats.py`, `power.py` | per-token metrics; bootstrap CIs, PIT/likelihood tests, anytime-valid e-process triad (`EProcess`, `ChangepointEProcess`, `TailSpikeEProcess`, `CombinedEProcess`, `MultiPowerConformalEProcess`, `ConditionalPITMartingale`), power & audit-cost calculator |
| `llmverify/neural.py`, `neural_cloud.py`, `weights/` | **Sub-1-MiB Zero-PyTorch Compact Transformer + Closed-Form Invariant Library** (`723,926` params, `809.2 KiB` predominantly-`INT8` `.npz` archives: `Axial2D v2`, `BlindSpliceRouterTx`, `ActionRiskTx v3`, `SleeperStep2DTx v2`, `ContextBucketedSixWayVerifier` with zero-hardcoded-cap `conformal_only=True`, and `llmverify neural-selftest`) |
| `llmverify/receipt.py`, `provider.py`, `server.py`, `client.py` | cooperative mode: signed receipts, generation, OpenAI-compatible server, verifying client |
| `llmverify/merkle.py`, `guard.py`, `forensics.py`, `exchange_forensics.py` | compact binary Merkle span proofs (`LVM1+zlib`), `VerifyBeforeActGuard` (`RiskPolicy`) for pre-execution tool-call verification, zero-GPU API/tool/schema/plain-text risk & spatial-moment regret forensics (`audit_api_response_integrity`, `check_strict_json_schema_compliance`, `scan_text_action_risk`, `compute_regret_spatial_moments`), and multi-provider exchange/router forensics (`detect_price_jitter_bot`, `detect_penny_jumper`, `audit_clearinghouse_settlement`, `detect_prefix_injection_cliff`, `detect_fake_residency_kv`, `audit_parameter_compliance`) |
| `tools/provider_integrity_scorecard.py` | **Push-Button Zero-GPU 8-Probe Live Provider Integrity Scorecard CLI** (grades all OpenRouter endpoints `A+..F` on demand across strict `json_schema`, named `tool_choice`, Ethereum/int64 tool-arg preservation, quote-escape, Turn-2 prompt injection, peer-relative lexical stability, Lean Thm 57 greedy self-argmax, and `max_tokens=1` control-token leaks; validated on 159 live frontier endpoints across 9 models in Suites 174–176A) |
| `llmverify/tee.py`, `gpu_attest.py`, `tdx_attest.py`, `nitro_attest.py` | zero-KMS ephemeral E2EE SEV-SNP demo server + **4-of-4 local offline signature/root-CA silicon verifiers**: AMD SEV-SNP, Intel TDX DCAP v4/v5 (TDX 1.5, TD QE `MRSIGNER`/`ISVProdID=2` + dstack `RTMR0–3` replay), NVIDIA Hopper/Blackwell SPDM + XML-DSig CoRIM/SWID RIMs, and AWS Nitro Enclaves CBOR/COSE_Sign1 P-384 *(note: offline checks verify root CAs, signatures, nonces, and measurements; online TCB/CRL revocation requires fresh vendor collateral)* |
| `llmverify/xray.py`, `gauntlet.py`, `measure.py` | **Universal 4-Root Confidential AI X-Ray** (`llmverify xray`, auto-detecting all 4 silicon roots + CPU↔GPU splice binding + fresh-nonce replay defense + reproducible `--manifest` pinning + HTML passport), **Reproducible Enclave Measurement Engine** (`llmverify measure` + `enclave/` for SEV-SNP `LAUNCH_DIGEST`, TDX `MRTD`/`RTMR`, Nitro `PCR0..2`), **42-Vector TEE Verifier Gauntlet** (`llmverify gauntlet`), and **`llmverify privacy`** CLI |
| `llmverify/consensus.py`, `vision_canary.py` | **Zero-GPU Referee-Free Multi-Provider Consensus & Shared-Backend Forensics** (`llmverify eval-model`, `llmverify diff`, standalone HTML scorecard with explicit epistemic caveat) + **Pure-Stdlib Vision Token-Ceiling & `max_images` Canary** (`llmverify vision-canary`) |
| `llmverify/vllm_rule.py`, `sglang_rule.py`, `mlx_rule.py`, `upstream.py` | the sampling rule for vLLM, SGLang (`CustomLogitProcessor`), and Apple Silicon MLX (`MlxRuleSampler` + `MlxEngine`); signing front end for vLLM, SGLang, llama-server, or MLX |
| `llmverify/audit.py` | challenges, referee audits, multi-referee corroboration, honeypots, per-provider evidence ledger |
| `llmverify/attacks.py` | cheating providers (swap, laundering, confident draft, KV/context truncation, sampler skew, lossy vs lossless speculative decoding, multi-turn tool-history tamper, prompt injection, grinding, tie steering, covert channel, part-time) |
| `llmverify/openrouter.py`, `blackbox.py`, `localgen.py`, `report.py` | black-box audits of OpenRouter endpoints |
| `llmverify/toy.py` | tiny synthetic LM with the engine interface, for tests |
| `engine/lv_engine.cpp` | llama.cpp front end: one-pass scoring with full-vocabulary statistics, step-wise generation |
| `experiments/` | collection/scoring/report scripts and results per model; `vllm_exact_receipts.py`, `calibration_probe.py` for the exact tier; `experiments/vision_charts/` for high-res chart-vision token ceilings, 39-endpoint GLM-5.3 Flash sweep, and undocumented per-endpoint `max_images` / multi-image scaling audits |
| `calibration/` | canonical answers per model and GPU group, for admitting nodes to an exact tier |
| `site/` | static results site generated from `results/` |
| `docs/` | soundness and threat model, receipt spec |

## Quick start

```bash
# Install directly (exposes the `llmverify` CLI)
uv venv && uv pip install -e ".[dev]"
# or from GitHub: pip install git+https://github.com/zoan37/llm-verification

llmverify demo --html demo.html        # 1-second zero-GPU showcase + standalone HTML scorecard
llmverify doctor                       # check Python deps, GPU, lv-engine binary, API keys
llmverify replay bundle.json --key HEX # offline verification of a signed receipt + Merkle SpanProof
pytest -q                              # full test suite on the toy model, no GPU needed

# build the C++ referee engine against a llama.cpp checkout
cmake -S engine -B engine/build -DLLAMA_CPP_DIR=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j

# audit every OpenRouter provider of a model (needs ~/.config/openrouter/api-key)
python experiments/collect.py --model openai/gpt-oss-20b --reasoning-effort low --budget-usd 5
python experiments/score_model.py --model openai/gpt-oss-20b --chat harmony --reasoning \
    --engine "engine/build/lv-engine -m gpt-oss-20b-MXFP4.gguf -c 8192"
python experiments/build_results.py --model openai/gpt-oss-20b --referee "..." --anchor "..."

# or vet all OpenRouter providers of any model with ZERO GPU (consensus + shared backends + invariants + HTML scorecard)
llmverify catalog                                                                              # inspect the 18-probe catalog (Tiers A / B / C)
llmverify neural-selftest                                                                      # 145 ms zero-PyTorch health check of all 4 INT8 neural roles
llmverify suite --model qwen/qwen4-35b-a3b --budget-usd 2.0 --out q4.json --html q4.html       # unified live audit battery (+ optional --referee)
llmverify live-site --reports-dir results/live --html site/live.html                           # multi-model Live Endpoint Audit Hub + index.json
llmverify eval-model --model deepseek/deepseek-v4.1-flash --n 16 --budget-usd 1.5 --out ds.json --html ds.html
llmverify diff old.json new.json --fail-on-regression                                          # on-demand drift diff
llmverify vision-canary --base-url https://openrouter.ai/api/v1 --model z-ai/glm-5.3-flash     # vision ceiling & max_images canary

# or run an ad-hoc zero-GPU 8-probe integrity scorecard (`A+..F`) across every live endpoint of a model
python tools/provider_integrity_scorecard.py --models openai/gpt-oss-120b google/gemma-4-26b-a4b-it qwen/qwen3.5-35b-a3b

# or audit one OpenAI-compatible endpoint directly against a referee (zero C++ build needed with llama-server or vLLM!)
llmverify audit --base-url https://host/v1 --model NAME --logprobs \
    --referee http://127.0.0.1:8080 --html audit_report.html

# or wrap any untrusted / confidential OpenAI API with a drop-in Verify-Before-Act + TEE X-Ray guard proxy!
llmverify proxy --upstream https://host/v1 --referee http://127.0.0.1:8080 --port 8099 \
    --tee-attestation-url https://host/v1/attestation/report --require-gpu-binding
# blocks unattested/DEBUG/GPU-spliced upstreams pre-forward (HTTP 503) & hijacked tool calls (HTTP 409)

llmverify measure tdx --firmware OVMF_TDVF.fd --weights model.gguf --manifest-out manifest.json # reproducible enclave manifest
llmverify xray https://host/v1/attestation/report --manifest manifest.json --require-gpu-binding --html passport.html
llmverify gauntlet --html gauntlet.html                                                        # 42-vector adversarial TEE verifier gauntlet
llmverify privacy --engine sglang -- --disable-radix-cache                                     # 4-engine silent log-leak & KV-bleed CI gate
```

**Using a coding agent (Claude Code, Codex, Grok Build, etc.)?** Point it at this repo — [AGENTS.md](AGENTS.md) gives it the exact setup, auditing, and `VerifyBeforeActGuard` recipes.

## Status

Early and moving fast. Results are snapshots (providers change deployments without notice), prompt sets are small,
and honest baselines cover a handful of machines. Contributions of honest baselines on more hardware, new attacks,
and counterexamples to any claim are especially welcome.

## License

MIT; see [LICENSE](LICENSE).
