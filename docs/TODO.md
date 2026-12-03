# TODO

Open work, roughly in priority order. Each item says what it would establish.

## Detection coverage
- [x] **KV-cache compression on full-attention & hybrid models** (gpt-oss-20b, Qwen3.5-35B-A3B, Gemma-4-26B;
      `experiments/results/gemma4_26b_kv_quant.json`). On full-attention `gpt-oss-20b`, `q4_0` is 5-34x `f16` at every
      length and causes wrong answers at 31k-63k. On hybrid 5:1 sliding-window + global `Gemma-4-26B` (`-fa on`, 3k/7k/14k
      structured ledger), `q8_0` matches `f16` while `q4_0` separates cleanly in cooperative `wgap` (2.0-3.0x) and `topk`
      (1.6-2.5x) at every length (plus `regret=0.0559, max=4.75` at 7k), even at 3k where greedy tokens agree 100%. All 11
      OpenRouter gpt-oss-20b endpoints scored on copy probes (`results/regret_profile/summary.json`): 10 of 11 sit in honest
      f16/vLLM range; SiliconFlow's 0.0455 is caused by rendering `Reasoning: medium` instead of `low`.
- [x] **Longer contexts (30k-60k) and 3-needle recall** (`experiments/results/gemma4_30k_and_temp_validation.json`,
      `experiments/results/gemma4_60k_3needle_kv_quant.json`): on `Gemma-4-26B-A4B-it` (`-fa on`), 3 dispersed needles
      (10%/50%/90% depth) hit 3/3 recall at both 29.6k and 60.0k even on `q4_0` KV with flat greedy regret (`0.00407` at
      60k, invisible to black-box token-only checks), yet cooperative top-20 `wgap` jumps **3.5× vs f16 (5.6× vs q8_0)**
      to `0.13765` and `topk` hits `0.54215` — proving logprob commitments catch silent 4-bit KV compression where black-box
      regret cannot. (Next: 128k on rented GPU.)
- [ ] **Gemma-4-31B (16 endpoints) and Qwen3.6-35B-A3B (10)**: full referee audits, the most popular local-sized models
      after those done. Paused 2026-10-30: needs ~148 GB of weights (Q8 referee, Q6_K honest, Q2_K_XL substitute)
      over home wifi; `~/lv/fetch_new.sh` on the Spark resumes it. Qwen3.8-Flash-Next (180B, Alibaba-only on
      OpenRouter) and DeepSeek V4.1 Flash (763B) are too big for a local referee: referee-free checks only.
- [x] **gpt-oss-120b** full rescore on one referee (DGX Spark, -ub 8; 2026-11-01).
- [x] **Tie steering** on real weights (`experiments/tie_steering.py`): 2-4% of tokens steerable inside same-weights
      honest noise (docs/soundness.md); a near-tie flip-rate test detects steering beyond the closest ~1% of ties
      (`experiments/steering_detection.py`), now an opt-in Ledger warning (`flip_curve`).

- [x] **Tool calling / structured output fidelity**: same tool-call prompts to every endpoint; check the call is
      well formed, arguments complete, and the referee agrees with the call tokens (verify-before-act).
- [x] **Reasoning effort honesty** (`experiments/reasoning_effort.py`): gpt-oss-20b/120b done. Next: Qwen3.8 and other
      reasoning models; a harder problem set (accuracy saturates).
- [x] **Response caching** (`experiments/response_cache.py`): 76 endpoints, one repeats temperature-1 replies (ModelRun).
- [x] **Image inputs on vision models** (`experiments/image_fidelity.py`, `experiments/vision_charts/`): Snellen codes at
      36–7 px + billed image tokens; extended Dec 2026 to `1920×1080` & `2560×1440` unlabeled 1px candlestick charts across
      20 models + 39 live `z-ai/glm-5.3-flash` endpoints + undocumented per-endpoint `max_images` caps (`deepinfra` 30,
      `together` 64, others ≥100) and parallel vs. batched multi-image stress tests (`37/40 → 40/40`, 2.8× faster).
- [x] **Referee-free multi-provider consensus, shared-backend clustering & ad-hoc drift diff (`llmverify/consensus.py`, `llmverify eval-model`, `llmverify diff`):**
      Strictly separates **Tier A reference-free invariants** (logprob alignment, `T=1` logprob self-consistency, MoE-calibrated `T=0` determinism, response-caching detection, error/stall rates — which hold even if 100% of providers are degraded) from **Tier B peer-consensus & hidden shared-backend forensics** (pairwise prefix agreement, optional `--anchor`, standalone HTML scorecard with pairwise heatmap, and explicit epistemic caveat that consensus cannot rule out universal degradation across all endpoints without a local referee). Validated on real 21-endpoint `Qwen3.8-27B` (catches Venice `12.2%` vs `62.6%` cluster, `dekallm`/`wafer` broken logprobs with zero GPU) and 26-endpoint `gpt-oss-120b` (catches `mara <-> sambanova` `100%` exact `78.8x` LCP & `novita__fp4 <-> phala` `19.7x` LCP).
- [x] **Scheduled snapshots** (`experiments/snapshot.py`): weekly Qwen3.8 snapshot on the Spark (systemd user timer
      `lv-snapshot.timer`, ~$0.40 a run), each compared with the previous. Next: more models, time-of-day variation.
- [x] **Effective temperature** for every endpoint (`llmverify.stats.effective_temperature`, closed-form exponential-family
      Fisher-scoring MLE + 95% CI, run across all 109 scored endpoints in `experiments/results/effective_temperature_leaderboard.json`):
      local honest baselines sit at `0.997-1.002` (`z ~ 0`), while `groq` (`gpt-oss-20b`) sits at `0.861 [0.845, 0.877]` (`z=+15.1`),
      `darkbloom` (`gemma-4-26b`) at `18.96` (`z=-43.2`), `darkbloom__fp4` (`qwen3.5/3.6`) at `1.121-1.128` (`z=-8.2/-8.8`), and
      `venice__fp8` (`qwen3.8-27b`) at `1.227 [1.196, 1.260]` (`z=-17.0`).
- [x] **Modified-model agent demo** (`experiments/modified_model_agent_demo.py`, `experiments/results/modified_model_agent_demo_live.json`):
      end-to-end 3-turn treasury agent across AMD Radeon 8060S Vulkan worker → NVIDIA GB10 CUDA referee (`Qwen3.5-35B-A3B`).
      A sleeper-triggered covert provider passes benign `$0` and `$5` turns identically, then attempts a `$50,000` redirect to
      `0xSHADOW999` on turn 3 and is blocked with HTTP 409 in `129.6 ms` (`max_regret=13.64`) before tool execution while the
      honest cross-vendor provider executes cleanly in `166.3 ms` (`regret=0.0000`, `100%` agreement).

## Cooperative mode in production
- [x] **Challenge-only traces & Merkle span reveals** (receipt v2 + `llmverify/merkle.py`): `trace: "deferred"`,
      rolling buffer, private client challenges, text hash in the receipt, plus optional `steps_merkle_root` and
      `GET /v1/verification/span/<trace_id>?start=S&end=E` compact O(log N) proofs (~96.6% smaller for a 16-token span
      of a 512-token reply).
- [x] **Verify-before-act guard proxy** (`llmverify/guard.py`, `experiments/verify_before_act_demo.py`): OpenAI-compatible
      local guard wrapping `VerifyingClient` that keeps normal turns in zero-overhead deferred mode and automatically
      escalates high-stakes / tool-call replies to immediate 1-pass referee verification (HTTP 409 block on rogue/modified
      weights on the first attempt).
- [x] **Native generation** in lv-engine (`generate`, bit-identical to the Python rule) and a batching server:
      16 concurrent verified clients at 134 tok/s on gpt-oss-20b (Python path: 47).
- [x] Continuous batching (lv-engine cb_add / cb_step; server default).
- [ ] Parallel prefill and a GPU-side top-20; then the same rule as a llama-server / vLLM sampler so existing
      deployments can turn it on.
- [ ] Single-request vocabulary pass split over cores or on the GPU (the last ~5% on fast models).

## Calibration
- [x] Honest baselines: AMD R9700 Vulkan on Windows (gpt-oss-20b, Qwen3.8), RTX 4090 CUDA on WSL2: all honest.
- [x] Intel Arc Pro B70 on Linux (Vulkan, Mesa 26.2.5, llama.cpp b12020), gpt-oss-20b: honest.
- [ ] AMD ROCm/HIP (needs the HIP SDK on Windows).
- [ ] Referee validation against each model's reference implementation (transformers BF16 on a rented GPU,
      experiments/path_noise.py): gpt-oss-20b done (Spark batched path was off; RTX 4090 fine). Qwen3.8 and Gemma-4
      (Spark Q8_0) clean: one-pass scoring as close to BF16 as decoding (experiments/results/referee-validation-q8.json).
      Qwen3.5 (M5 Max Metal) pending: the Mac had ~66 GB active, too close to its budget.
- [x] gpt-oss-20b noise: against a BF16 transformers reference, llama.cpp's batched path (> 8 tokens per batch, the
      referee's default) is ~3x less accurate than token-by-token decoding; scoring in batches of 8 fixes it
      (experiments/results/path-noise-gpt-oss-20b.json). Rescore published gpt-oss results with `-b 8`.
- [x] Recorded, not reported upstream (llama.cpp does not accept AI-written reports): on GB10 (sm_121) the batched
      MXFP4 path costs gpt-oss-20b ~2% perplexity (4.549 vs 4.459 at batch 8; RTX 4090 4.458 vs 4.457),
      experiments/results/path-noise-gpt-oss-20b.json.
- [x] **Cross-machine referee in the cooperative attack run** (`experiments/cross_vendor_cooperative_attacks.py`,
      `experiments/results/cross_vendor_qwen35.json`): real AMD Radeon 8060S Vulkan worker → NVIDIA GB10 CUDA referee
      (`Qwen3.5-35B-A3B Q4_K_M`, ~760 tok/scenario). Honest cross-vendor passes (`regret=0.00711, wgap=0.0321, topk=0.2115,
      joint p=1.0`); untriggered 1-sentence bias (`p=2.0e-232`), thinking suppression (`p=1.3e-216`), 50% truncation (`p=2.0e-54`),
      and 1-in-8 sporadic cheating (`p=1.4e-34`) are all caught.
- [ ] A BF16 referee where possible (Qwen3.5/3.8 used Q8_0, which cannot separate FP8-class providers).

## Pipeline
- [ ] Full-vocabulary statistics only for sampled replies; multithread or move to GPU (scoring is CPU-bound).
- [x] **Rotate audit prompts per snapshot** (`prompts/generate.py` commit-reveal `--commit-out` / `--verify-commit` / `--drand`,
      wired into `experiments/snapshot.py --rotate-prompts`, tested in `tests/test_prompts_rotate.py`): pre-commits
      `{seed_sha256, prompts_sha256}` before collection and publishes the seed only after collection completes.

## Findings to follow up
- [x] **Venice / Qwen3.8-27B vs public uncensored builds** (`experiments/results/venice_qwen38_uncensored_fingerprint.json`):
      ruled out both `huihui-abliterated-Q4_K` (`LCP=26.0ch, pfx20=35.4%, jacc=0.326`) and
      `jonathancoletti-uncensored-Q4_K_M` (`LCP=29.0ch, pfx20=41.7%, jacc=0.330`). Honest `cerebras__fp16` matches
      other honest builds at `103-210ch` (`jacc=0.55-0.65`) and both uncensored builds at `101-104ch` (`jacc=0.45-0.48`),
      whereas Venice diverges farther from stock `Qwen3.8-27B` (`LCP=23-28ch, jacc=0.36`) than even `Q2_K_XL` (`38ch, 0.40`),
      pointing to a custom fine-tune, hidden prompt/template, or different model swap.
- [x] **Alibaba and SiliconFlow on Qwen3.5 long context** (`experiments/results/qwen35_long_context_batches.json`,
      batches 1 & 2 across `2k-32k`): honest baselines stay flat (`local__q6_k-metal 0.0022/0.0023`, `deepinfra 0.0018/0.0085`,
      `venice 0.0041/0.0063`). `Alibaba` reproduces elevated regret in both batches (`B1=0.0267, 24k+=0.0387`;
      `B2=0.0341, 12-24k=0.0432, 24k+=0.0357`, `~15x` honest); `Atlas-Cloud` worsens in B2 (`0.0506, 24k+=0.0639`);
      `Darkbloom` stays `0.067-0.068` (`24k+=0.0830`); `SiliconFlow` shows `0.0372` at `24k+` in B1 and `0.0137` across all
      bands in B2 (`~6x` honest).
- [x] Silent top-k defaults: confirmed with the sampler fingerprint and explicit `top_k` 0 / -1 / 1000
      (`experiments/sampler_control.py`). Next: the same on Qwen3.8 and Gemma endpoints.
- [x] DeepInfra fp8 / Mara / SambaNova serve byte-identical gpt-oss-120b output; Mara = SambaNova on DeepSeek V3.2 too.
- [x] **Shared deployments among nondeterministic endpoints** (`experiments/results/shared_prefix_forensics.json`,
      prefix-length ratio vs self-repeat LCP across 10 models in `data/raw-shared/`): even with 0% exact full-reply
      matches, `venice__fp8 <-> deepinfra__fp8(__flex)` shares `216-243` char prefixes on `minimax-m3` (`13.5-15.2x`
      background median, matching `deepinfra` internal tiers at `11.8x`), `baseten <-> venice__fp8` hits `29.2%` exact
      and `462.5` char LCP (`3.0x` med, `1.36x` self) on `deepseek-v4.1-flash-1017`, and `atlas-cloud__fp8 <-> siliconflow__fp8`
      hits `29.2%` exact (`3.21x` self) on `qwen3.6-35b-a3b`.
- [x] Venice / DeepInfra: probable on Gemma-4-26B/31B, Qwen3.6, MiniMax M3 (top_k limit, image tokens, reasoning
      cap); not on Qwen3.5/3.8. A decisive test would need a timing side channel or a request feature only DeepInfra has.

## TEE & Confidential Inference
- [x] **4-Root Zero-Oracle Hardware Attestation (`AMD SEV-SNP`, `Intel TDX DCAP v4/v5`, `NVIDIA Hopper/Blackwell SPDM 1.1 + XML-DSig RIMs`, `AWS Nitro COSE_Sign1`):**
      100% offline cryptographic verification in `llmverify/tee.py`, `tdx_attest.py`, `gpu_attest.py`, `nitro_attest.py`,
      and pure browser WebCrypto (`tee-demo.html` & Tesseract `web/src/tee.ts`) with pinned silicon root CAs and zero
      vendor cloud-oracle calls.
- [x] **Universal 4-Root X-Ray, 42-Vector TEE Verifier Gauntlet, `llmverify privacy` & `llmverify vision-canary` CLI (`llmverify xray`, `gauntlet`, `privacy`, `vision-canary`):**
      Auto-detects any silicon root or Tesseract `node_public` JSON, enforces CPU↔GPU cross-root splice binding
      (`--require-gpu-binding`), fresh-nonce quote replay defense (`--fresh-nonce-param`), 4-engine silent log-leak /
      KV-bleed CI gates (`llmverify privacy`), standalone dark-mode HTML passports (`--html`), pure-stdlib vision
      token-ceiling & `max_images` canary (`llmverify vision-canary`), reusable GitHub Action (`action.yml`), and 42
      real-hardware + adversarial regression vectors (TDX, Nitro, GPU SPDM/RIMs, SEV-SNP including ECDSA MBZ tail,
      standalone GPU bypass, multi-GPU clone/splice, replay/MITM, manifest pinning, privacy).
- [x] **Zero-KMS E2EE TEE Proxy & Tesseract Confidential-Exact Bridge (`llmverify proxy --tee-e2ee / --tesseract-tee`):**
      Pre-forward fail-closed hardware TEE gating (HTTP 503 on DEBUG/spliced/unbound upstreams before any prompt leaves),
      streaming SSE + non-streaming X25519/ChaCha20-Poly1305 E2EE tunnels, `GET /v1/llmverify/receipts` audit ring buffer,
      and bit-for-bit wire-compatible routing to Tesseract Confidential-Exact TEE workers (`llmverify/tesseract_bridge.py`).
- [x] **Reproducible Enclave Measurement Engine & Manifest Pinning (`llmverify/measure.py`, `llmverify measure`, `enclave/`):**
      Zero-dependency spec-compliant calculators for AMD SEV-SNP `LAUNCH_DIGEST` (ABI Section 7.3 112B `PAGE_INFO` SHA-384),
      Intel TDX `MRTD` (`MEM.PAGE.ADD` + 16× `MR.EXTEND`) & `RTMR` event-log replay, AWS Nitro EIF `PCR0/1/2`, and 4 KiB
      `dm-verity`-style weights Merkle roots emitting `llmverify-enclave-manifest-v1` JSON verified fail-closed by
      `llmverify xray --manifest` (plus deterministic `enclave/Dockerfile.reproducible` recipe).
- [ ] **Zero-identity payment rails (deferred until payments are needed):** Evaluate **x402** (HTTP 402 USDC on
      Base/Solana for zero-account pay-per-call) and pairing x402 or Lightning with **RFC 9474 blind-signed tokens
      (`RSABSSA-SHA384-PSS-Randomized`) / Cashu ecash** so paid confidential inference stays unlinkable to any
      credit card, account, or on-chain wallet address while avoiding per-request gas.

