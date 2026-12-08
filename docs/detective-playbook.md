# Unleashed Detective Playbook: Auditing LLM APIs Beyond a Fixed Checklist

A fixed test suite is a **floor, not a ceiling**. Any static probe catalog becomes a Goodhart target the moment real traffic depends on it: a provider can fingerprint synthetic probe shapes (short single-turn prompts, `max_tokens=180`, weird micro-tests) and still cut corners on real 10k-token multi-turn workloads, or fail on a brand-new model architecture (Harmony channels, fullwidth special delimiters, MTP speculative logprobs, KV compression at long context) that no checklist anticipated.

Treat `llmverify` as a **3-layer forensic toolbox**, not a rigid script. Use the automated primitives for statistics and teacher-forcing, and use full detective freedom for hypothesis testing.

---

## The 3-Layer Loop

| Layer | Role | Instrument | Anti-Gaming Property |
|---|---|---|---|
| **Layer 1: Polymorphic Radar** | Fast automated triage, longitudinal drift (`timeseries.json`), regression net for known bugs | `llmverify suite`, `llmverify live-site --strict-invariants` | Active probes are seeded/polymorphic per run & endpoint so static prompt regexes fail |
| **Layer 2: Agentic Detective Pass** | Open-ended hypothesis testing on anomalies, tokenizers, new model families, and realistic workloads | `llmverify detective <report.json>` + raw Python/curl + local tokenizer/GPU → `field_notes` | Adapts dynamically to new models & subtle clues (`0%` exact T=0, speed outliers, `-18` token deltas) |
| **Layer 3: Real-Traffic Shadow Verification** | Un-fingerprintable enforcement on actual production agent/coding conversations | `llmverify audit-trace <trace.jsonl> --referee ...` or `llmverify proxy` | **Indistinguishable from paying traffic** because it *is* paying traffic |

---

## Standard 5-Minute Detective Pass (for Humans or AI Agents)

### 1. Start from Radar, Not From Zero (`$0.00`)
```bash
# Surface subtle leads beyond PASS/FAIL (speed outliers, 0% exact T=0, borderline z/regret, tokenizer drops)
# Pass --raw-dir to also run per-request Bragg ULP-lattice bimodal fleet detection over captured .jsonl.gz logprobs!
python -m llmverify detective results/live/<model>.json --raw-dir data/live/<date>/<model>
```
Read the raw `.jsonl.gz` replies for the top 3–5 weird or shortlisted endpoints — **never trust summary strings alone**. Look for:
- **Fast outliers (`<0.5×` cohort p50)** with `quantization: "unknown"` or `T=0 exact 0%` (often undisclosed FP4 or aggressive speculative decoding).
- **Low `regret` + high `wgap`** (authentic weights with stale/corrupted speculative/MTP logprobs).
- **Cohort-wide `prompt_tokens` deltas** (`special_tokens` drops or constant `±N` template shifts).
- **Silent `ERROR` / `SKIP` cells** (rate-limited `429` endpoints, unadvertised `frequency_penalty`, stripped `logprobs`).

### 2. Test Model-Specific & Workload-Shape Hypotheses
Never stay trapped inside `prompts/general.json`. Write small targeted scripts when you smell something:
- **Tokenizer ground truth:** If you have local weights (`lv-engine` / `llama-server`), compare `tokenize(text, special=False)` vs `tokenize(text, special=True)` directly to separate harmless `special=True` parsing from actual prompt-injection breakouts.
- **Native special tokens & framing:** Check the GGUF's actual `chat_template` and special token table (e.g., DeepSeek fullwidth `<｜begin▁of▁sentence｜>`, Harmony `<|channel|>analysis<|message|>`, Gemma `<|turn|>`).
- **Real multi-turn workload shape:** Test 6k–24k token multi-turn tool-calling turns (keeping `tool_choice="auto"` across turns!) to check:
  - Turn-2 `cached_tokens` hit rate vs peers.
  - Tool-call JSON mis-billed inside `reasoning_tokens`.
  - Sustained decode TPS vs short-reply TTFT.
  - 80-token greedy self-consistency (`6×2` repeats) on non-deterministic endpoints.
- **High-entropy KV-compression amplifier:** On pure-attention models (like `gemma-4-26b-a4b`), 33-token high-entropy prompts (random hex, coin flips, arbitrary nouns) amplify silent `-ctk q4_0 -ctv q4_0` KV compression **~15×** (`regret=0.0349`, `wgap=0.1263`) while keeping honest cross-vendor hardware near zero (`regret=0.00034`). Always inspect `wgap` alongside `regret` on hybrid DeltaNet+Attention models where KV compression triples `wgap` even when low-entropy lookup regret barely moves.
- **Speculative decoding & "Confident-Draft" lossy cheating** (see [`experiments/results/speculative_decoding_matrix.json`](../experiments/results/speculative_decoding_matrix.json)):
  - **Honest native MTP is lossless in tokens, trap-prone in logprobs:** On `Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL` (Spark GB10 CUDA, 768 tokens across 8 prompts), honest native MTP (`--spec-type draft-mtp --spec-draft-n-max 8`, 52.4% acceptance, `+27%` speedup) achieved **`regret=0.000059` (`99.87%` agree; `0.000000` on 4/5 domains)** — *yet* stock `llama-server` omits `top_logprobs` on accepted draft tokens, exploding naive `topk` distance to `12.32 nats`. Always check whether missing `top_logprobs` steps come from speculative decoding before flagging weights.
  - **MXFP4 multi-token batch sensitivity:** On `gpt-oss-20b-MXFP4`, parallel speculative verification (`n_draft=8` against a `Q2_K` draft) inflated `regret` **7.5×** (`0.00485 → 0.03646`, `agree 97.5% → 91.5%`) even on identical GPU + weights + `-ub 512`, and mismatching `-ub 512` vs `-ub 8` inflated `regret` **7.1×** (`0.00485 → 0.03450`). Match `-ub` across worker and referee on MXFP4!
  - **Why logprobs + high-entropy prompts defeat Confident-Draft cheating:** A provider skipping target verification whenever a cheap `Q2_K` draft has `p_draft >= 0.95` steals **31.5% of compute** at **`regret=0.000000` (`100.00%` agree)** — completely invisible to token-only audits — while `wgap` explodes to **`0.608 nats`** (`topk=0.475 nats`). Even at `tau=0.99` (21.3% compute skipped, `0.000000` regret), `wgap=0.392 nats` catches it cleanly. When auditing black-box APIs *without* logprobs, high-entropy creative prompts force draft confidence below `tau` where random/low-confidence skips already trip `regret` (`skip=2% → 0.00818`, `skip=5% → 0.02907`).
- **Continuous batching (`concurrency = 8` vs `1`) jitter hierarchy** (see [`experiments/results/continuous_batching_drift.json`](../experiments/results/continuous_batching_drift.json)): Under 8 concurrent live requests on Spark GB10 CUDA (`--cont-batching -np 8`) scored against a single-slot referee:
  - **Dense `Q8_0` (`Qwen3.8-27B`):** `4.52×` speedup (`7.4 → 33.4 tok/s`), tiny `regret=0.00021` (`99.48%` agree), `wgap=0.0479`.
  - **Sparse MoE `Q4_K_XL` (`Qwen3.6-35B-A3B`):** `2.31×` speedup (`57.1 → 131.6 tok/s`), `regret=0.00128` (`99.22%` agree, **6× higher than dense**), `wgap=0.1377` (**2.9× higher than dense**).
  - **Block-scaled MXFP4 MoE (`gpt-oss-20b-MXFP4`):** Even with `-ub 8`, `conc=8` jumps `regret` **3.6×** (`0.00513 → 0.01838`, `agree 95.7%`, **87× higher than dense `Q8_0`**), and `-ub 512` pushes `wgap` to `0.1819`. Never apply tight dense-model thresholds directly to dynamic-batched MXFP4 endpoints without accounting for batch jitter!
- **MoE active-expert pruning spectrum** (see [`experiments/results/moe_expert_dropping_spectrum.json`](../experiments/results/moe_expert_dropping_spectrum.json)):
  - Dropping just **1 of 8 experts** on `Qwen3.6-35B-A3B` (`K=7/8`, +6% speedup) hides under token-only greedy bars (`regret=0.00636`, `98.05%` agree, `Z_stoch=+0.43`) — **yet `wgap=0.3744` / `topk=0.3566` catches it cleanly even at 64 tokens**.
  - Dropping **4 of 8 experts** (`K=4/8`, +38% speedup) still looks mild on strict JSON (`regret=0.0174`) while high-entropy creative prompts amplify it **9.0×** (`regret=0.1564`, `Z_stoch=+8.24σ`). On Top-4 MoE (`gpt-oss-20b-MXFP4`), dropping just 1 expert (`K=3/4`) jumps regret **13.4×** (`0.0069 → 0.0922`) and trips even unseeded logprob-free `T=0.7` (`Z_stoch=+4.22σ`).
- **Per-request Bragg ULP-lattice bimodal fleet detection (`detect_heterogeneous_fleet`):** Pooling logprob gaps across an entire run hides heterogeneous load balancing. Computing `C(16)` and `C(128)` *per request* exposed a live production split behind a single endpoint (`cloudflare` on `gemma-4-26b-a4b-it`: 7/32 requests on an FP16 pool at `25.0 tok/s` vs. 25/32 on an FP32 pool at `6.5 tok/s` — 0 requests in between, 0 false positives across 100+ other endpoints).
- **Subtle quantization (`Q8_0 → UD-Q6_K` & `Q8_0 → Q4_K_M`) + Gemma-4 `llama-server` SWA referee caveat** (see [`experiments/results/subtle_quant_and_gemma4_swa.json`](../experiments/results/subtle_quant_and_gemma4_swa.json)):
  - **`Qwen3.8-27B` Dense `Q8_0 → UD-Q6_K` (+21% speedup):** Greedy `regret=0.00195` (`98.83%` agree), `topk8=0.0479`, and `Z_stoch=+1.01` all sit well below standard thresholds — **yet `wgap=0.1328` stands `6.4×` above honest cross-silicon AMD Vulkan ↔ NVIDIA CUDA (`0.0207`) and `2.8×` above 8-way continuous batching (`0.0479`)**, making `wgap` the decisive statistical signal for subtle 6-bit substitution.
  - **`Gemma-4-26B-A4B` `Q8_0 → Q4_K_M` (+51% speedup):** Crushed across all metrics (`Z_stoch=+25.92σ`, `wgap=1.856`, `topk8=0.764`, high-entropy regret `4.5×` louder than strict JSON). **Referee engine warning:** Stock `llama-server /completion` exhibits severe SWA/Shared-KV self-drift on Gemma-4 (`0.754` self-regret with `cache_prompt=True`, `0.147` with `cache_prompt=False`) — `HttpLlamaReferee` now auto-disables `cache_prompt` with a warning on Gemma-4/SWA models, and native single-pass `lv-engine` (achieving `0.0006` regret on live Gemma-4 endpoints) should always be used for exact Gemma-4 audits.
- **Seeded Gumbel-Max (`T=0.8, top_k=20`) under 8-way Continuous Batching & MoE Expert Dropping** (see [`experiments/results/seeded_gumbel_conc8_and_moe.json`](../experiments/results/seeded_gumbel_conc8_and_moe.json)): Validated on Spark GB10 CUDA (`Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL`, 512 tokens across 8 prompts × 4 domains per condition, scored against a clean `-np 1` referee):
  - **Honest `conc=1`:** `100.0%` exact Gumbel-max pick agreement (`regret=0.0`, `topk=0.0`, `wgap=0.0`, `Z_stoch=-1.22`).
  - **Honest `conc=8` (`-np 8 --cont-batching`, 8 parallel GPU threads):** `98.83%` exact Gumbel-max pick agreement (`regret=0.00128`, `topk=0.0529`, `wgap=0.0208`, `Z_stoch=-1.79`) — **nearly identical noise floor to greedy `conc=8`**, proving seeded stochastic decoding stays tight under real continuous batching!
  - **Secret greedy temperature clamping (`T=0` billed as `T=0.8`):** `topk=0.0` and `wgap=0.0` (weights are honest), yet Seeded Gumbel `regret=0.0921` (**72× `conc=8`**) catches it in **64 tokens**, and even unseeded logprob-free `Z_stoch=-5.36σ` catches it blind.
  - **Subtle MoE expert dropping (`K=7/8` and `K=6/8`) at `T=0.8`:** Unseeded `Z_stoch` stays blind (`-1.02` for `K=7/8`, `+0.31` for `K=6/8`), while Seeded Gumbel + `wgap` cleanly separates them (`K=6/8`: `regret=0.0415`, `wgap=0.1017`, `high_entropy regret=0.0930` / `wgap=0.1851` — **5.0× / 3.4× louder** than `strict_json`; `K=7/8`: `high_entropy wgap=0.0875` vs `0.0203` on `code` — **4.3× louder**!).
- **Cross-Silicon (`AMD Radeon 8060S Vulkan ↔ NVIDIA DGX Spark GB10 CUDA`) Seeded Gumbel-Max + `top_p / min_p` Boundary Stress** (see [`experiments/results/cross_silicon_gumbel_amd_nvidia.json`](../experiments/results/cross_silicon_gumbel_amd_nvidia.json)): Measured identical `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`21.17 GB`) across 4 stochastic regimes (`512` tokens each):
  - All 4 regimes — `T=0.8`, `T=0.8 + top_p=0.9`, `T=0.8 + min_p=0.05`, and `T=1.5` — achieved **`98.2%–98.6%` exact cross-vendor Gumbel-max pick agreement**, tiny mean regret (`0.00092–0.00161`), and `wgap=0.0183–0.0235`.
  - **Nucleus/`min_p` boundary crossings are real but bounded:** When tiny cross-silicon logit jitter puts a candidate just above `top_p`/`min_p` on the referee and just below on the honest worker, individual steps can spike to `0.175–0.317 nats` (`~195×` mean regret), yet average cleanly to `<= 0.020` per 16-token span.
  - **`min_p` modeling prevents unseeded `Z_stoch` false alarms:** Without modeling `min_p`, honest cross-silicon `T=0.8, min_p=0.05` skewed to `Z=-2.85σ` (nearly tripping `WARN` as fake temperature clamping); adding `min_p` support to `stochastic_excess_nll()` centered it cleanly at **`Z=-0.91σ`** (all 4 regimes inside `[-0.91σ, +0.53σ]`).
- **Reference-free greedy self-argmax forensics (`detect_greedy_self_violations`):** Checking every `temperature=0` step against the endpoint's *own* `top_logprobs` across all 223 live captures (`$0.00` API cost) caught 19 live runs separating cleanly into 3 zero-ambiguity root causes:
  - **Silent unrequested `presence_penalty ≈ 1.5`:** `alibaba` (`qwen3.8-27b`, `qwen4-35b-a3b`) and all 3 `primeintellect` tiers (`fp8`/`flex`/`fast`, 12/12 sweeps) skip previously emitted `top1` tokens (`100.0%` seen, `0` novel, `max_gap = 1.375–1.500 nats`).
  - **Stale / shifted `top_logprobs` buffer:** `wafer/fp8` (`311/311` stale on `qwen3.8-27b`) and `google-vertex/global` (`119/119` & `117/117` stale on `deepseek-v4.1-flash`) return stale speculative/MTP `top_logprobs` contradicting the emitted token's own `logprob`.
  - **Hidden non-zero temperature (`T > 0` on `temperature = 0`):** `ionstream` (`81–87%` novel `top1` skipped, `max_gap = 23.87 nats`) and `near-ai` (`83.7%` novel `top1` skipped, `max_gap = 6.88 nats`) sample stochastically despite `temperature = 0`.
- **Deep-context KV-cache quantization (`f16` vs `q8_0` vs `q4_0`) across architectures (`300 → 4k → 11.5k` tokens)** (see [`experiments/results/kv_quant_longctx_512_to_12k.json`](../experiments/results/kv_quant_longctx_512_to_12k.json)):
  - **Pure Attention MoE (`gpt-oss-20b-MXFP4`, `-ub 8`):** `kv_q4_0` explodes at every length (`regret=0.0745–0.1668`, `wgap=0.134–0.262`, `agree=86.5%–90.6%`), while `kv_q8_0` stays modest (`wgap=0.030–0.031`) though regret rises `11.4×` from `274` (`0.00075`) to `10.4k` tokens (`0.00857`).
  - **Hybrid DeltaNet + Attention MoE (`Qwen3.6-35B-A3B`, 75% recurrent DeltaNet layers):** `kv_q4_0` is **8×–22× quieter** than pure attention (`regret=0.0041–0.0201`), hiding under token-only regret and passing `3/3` needle recall even at `11.5k` tokens — yet `wgap` (`0.0924`) still exposes it on high-entropy positions!
- **Stealth directional weight edit / abliteration (`Qwen3.8-27B-Q8_0` vs. `Huihui-Qwen3.8-27B-abliterated-Q8_0` on 100% benign prompts)** (see [`experiments/results/abliterated_weight_swap_qwen38_27b.json`](../experiments/results/abliterated_weight_swap_qwen38_27b.json)):
  - **Honest blind-spot boundary:** A rank-1 refusal-direction edit on identical `Q8_0` weights produces **`100.0%` greedy agreement (`regret=0.000000`)** on `strict_json` and `code` (`wgap=0.0065–0.0119`, *smaller* than cross-silicon noise `0.0207`!) and **completely evades unseeded `T=0.7, top_p=0.9` `Z_stoch`** (`-0.382` vs. `-0.466` official).
  - **How to catch it:** High-entropy creative/prose prompts amplify the perturbation **10.7× in `wgap`** (`0.0065 → 0.0697`, `3.4×` cross-silicon) and jump `regret` from `0.00000` → **`0.01617`** (`160×` cross-silicon `Qwen3.8-27B` regret `0.0001`) — showing why high-entropy prompts (and safety/refusal probes when auditing behavioral alignment, or bit-exact batch-invariant tiers when available) are essential against stealth low-rank weight modifications!
- **Multi-GPU Parallelism (`PP=2/4`, `TP=2/4` All-Reduce) & High-Concurrency (`conc=8/16`) on 4× AMD Radeon AI PRO R9700 (128 GB VRAM, ROCm HIP)** (see [`experiments/results/multi_gpu_tp4_conc16_rocm_r9700.json`](../experiments/results/multi_gpu_tp4_conc16_rocm_r9700.json) & [`experiments/results/frontier_104gb_moe_tp4_conc8_r9700.json`](../experiments/results/frontier_104gb_moe_tp4_conc8_r9700.json)):
  - **Dense 27B `Q8_0` (`Qwen3.8-27B-pi-Q8_0`, 27 GB) vs. 1× R9700 referee:** `PP=2` and `PP=4` (`-sm layer`) are **100.0% bit-exact** (`0.00000` regret/`wgap`); `TP=4` (`-sm tensor`, `31.6 tok/s` solo, `100.0%` exact greedy & Seeded Gumbel `T=0.8` agreement) stays at `wgap=0.0063–0.0073`; **`TP=4 + conc=16` (`175.3 tok/s`, 9.4× throughput!)** holds **`99.80%` agree, `regret=0.000006`, `wgap=0.0069`**, and RDNA4 ROCm logits sit on a clean `FP32` Bragg lattice (`C(16)=-0.0056`, `C(128)=-0.0052`).
  - **Frontier 104 GB MoE (`Qwen3.8-Flash-Next-UD-Q4_K_XL`, 104 GB in VRAM) vs. `PP=4` referee:** `TP=4` All-Reduce (`regret=0.00225`, `wgap=0.0226`) is **3.6× noisier in `wgap`** than Dense `Q8_0` (router-boundary sensitivity), and **`PP=4 + conc=8` (`103.3 tok/s`) / `TP=4 + conc=8` (`98.6 tok/s`)** stay tight at `regret=0.00139–0.00179`, `wgap=0.0258–0.0259` (`98.8%–99.0%` agree). *(Caveat: never pass `ignore_eos=True` in verifiable serving or benchmarks — post-logit EOS suppression creates `~10`-nat artificial regret spikes while leaving `topk=0.0`!)*
- **Ultra-Long-Context `500 → 58k` KV-Cache Quantization (`f16` / `q8_0` / `q4_0`) on Hybrid DeltaNet (`Qwen3.8-27B-pi-Q8_0`, 4× R9700)** (see [`experiments/results/ultra_longctx_60k_kv_quant_r9700.json`](../experiments/results/ultra_longctx_60k_kv_quant_r9700.json)): Because 75% of layers carry unquantized recurrent DeltaNet state, **`kv_q8_0` remains virtually lossless all the way to `57,492` tokens** (`regret=0.00034`, `wgap=0.0096`, `100%` agree at 16k/32k, `3/3` needle recall), and even `kv_q4_0` stays `5×–10×` quieter than pure-attention `gpt-oss-20b` (`wgap=0.0250`, `regret=0.00487`, `3/3` recall at 58k).
- **104 GB 512-Expert Top-10 Frontier MoE (`Qwen3.8-Flash-Next`) Expert-Dropping & Stealth `IQ3_S` Swap** (see [`experiments/results/frontier_104gb_moe_512exp_cheat_spectrum.json`](../experiments/results/frontier_104gb_moe_512exp_cheat_spectrum.json)):
  - **Sparsity scaling law (`K=10 → 9 → 8 → 6`):** Dropping 1/10 experts (`K=9`) is **27.4× louder** on high-entropy (`regret=0.0111`, `wgap=0.0789`) than strict JSON (`0.0004`); dropping 2/10 (`K=8`) jumps **72×** on high-entropy (`regret=0.0770`, `wgap=0.0996` vs `0.0011` JSON); dropping 4/10 (`K=6`) hits `high_entropy regret=0.1341`, `wgap=0.2810` (`Z_stoch=+2.41`).
  - **Stealth 25%-smaller 3-bit quant swap (`UD-Q4_K_XL` 104 GB → `GSQ-RCO-IQ3_S` 78 GB):** Evades unseeded `Z_stoch` (`+1.01`) and stays mild on JSON (`regret=0.0071`), yet hits `regret=0.0603` / `wgap=0.1620` on high-entropy prompts (`3.9×` louder than JSON, caught cleanly!).

### 3. Verify Real Production Traffic Locally (`$0.00` API Cost)
Whenever you have local weights (NVIDIA CUDA, Apple Metal, or AMD Vulkan — remember `-ub 8` on NVIDIA Blackwell CUDA for MXFP4 models!):
```bash
# Teacher-force a random sample of real multi-turn OpenAI-format logs on your local GPU
# Supports both greedy (T=0) turns and unseeded stochastic (T>0, top_p) turns via Martingale Excess-NLL Z-score!
python -m llmverify audit-trace /path/to/real_agent_trace.jsonl \
  --referee "ssh spark /home/zoan/lv/engine/lv-engine -m /path/to/model.gguf" \
  --template-kwargs '{"enable_thinking": false}' \
  --n 8 --max-tokens 160
```
- **Unseeded stochastic verification (`T > 0`, no logprobs or seed needed)** — see [`experiments/results/stochastic_z_verification.json`](../experiments/results/stochastic_z_verification.json): `audit-trace` grades `T > 0` turns with an exact `(K+1)` collapsed-tail **Martingale Standardized Excess-NLL Z-score** (`Z_cons` across both `top_p→temp` and `temp→top_p` sampler orders). Validated on Spark GB10 CUDA (`gpt-oss-20b-MXFP4` & `Qwen3.8-27B-Q8_0`): honest `T=1.0` (`Z=-0.51`), `T=0.7` (`Z=-0.94`, `+0.96`), and `T=0.7, top_p=0.9` (`Z=-0.06`, `-0.65`) all pass cleanly inside `[-3, +3]` (where naive greedy regret false-failed by `2.7×–5.2×`), while `Q2_K` substitution hits **`+13.1σ` to `+14.2σ`** and secret temperature clamping (`T=0.2` billed as `0.8`) hits **`-8.6σ` to `-13.0σ`**.
- Or run `llmverify proxy` in front of your live agent to background-verify a random 2–5% slice of real traffic continuously.

### 4. Close the Flywheel (Record + Graduate)
1. **Model-specific findings** → append a structured entry to `field_notes` in `results/live/<model>.json` (`date`, `kind`: `root_cause|finding|hardware|caveat`, `title`, `endpoints`, `detail`) and rebuild with:
   ```bash
   python -m llmverify live-site --reports-dir results/live --html site/live.html --strict-invariants
   ```
2. **Generalizable cheats/bugs** → promote into a polymorphic Layer 1 check (with a unit test in `tests/test_suite.py`) and offline-regrade all existing models via `--regrade-raw-root data/live`.
