---
name: llm-verification
description: Audit whether OpenRouter or OpenAI-compatible LLM endpoints serve authentic weights, honest sampling, valid tool-call/CFG grammars, accurate vision resolution, and sound TEE/privacy posture. Use when investigating provider variance, silent quantization, broken reasoning_effort, tool-calling failures, hidden system prompts, KV-cache bleed, or when verifying a newly launched open-weight model across providers.
---

# LLM Verification Skill

Structured workflow for auditing cloud LLM endpoints — from **$0.00 / zero-GPU API forensics** up to **teacher-forced local-GPU referee replay**, **sub-1-MiB neural verifiers**, and **cooperative cryptographic receipts**.

> Repo: `https://github.com/zoan37/llm-verification` (`pip install git+https://github.com/zoan37/llm-verification`)  
> Public site & index: `https://zoan.space/llm-verification/` · `https://zoan.space/llm-verification/llms.txt`

---

## 1. Choose Your Verification Tier First

Pick the lowest-cost tier that answers the question, then escalate only when needed:

| Tier | What You Have | What It Can Prove | Primary Entry Point |
|---|---|---|---|
| **Tier A — Reference-Free Invariants** | API key only (`$0` GPU) | Broken logprobs, non-greedy `T=0`, hidden `presence_penalty`, silent `top_k`/parameter drops (`stop`/`frequency_penalty`/`top_p`), `T=1` response caching, broken `reasoning_effort` & runaway `max_tokens` billing, SSE buffering/hidden-reasoning speed gaming, 5-script tokenizer mismatch, `json_schema` prompt-stuffing, forced-vs-`auto` CFG / parser-delimiter / `finish_reason` bugs, 3-wire & indirect `role: tool` special-token breakout, cold 5-needle truncation, cache-hit drift, cross-account KV bleed, vision downscaling, passive ZDR canaries | `llmverify suite` / `curl` + `echo_upstream_body` |
| **Tier B — Peer / Anchor Consensus** | API key + multiple providers of same model | Outliers vs. cohort or 1P anchor, split checkpoints under one slug, shared upstream backends (byte-identical greedy twins, matching parameter cliffs) | `llmverify eval-model` + `llmverify detective` |
| **Tier C — Teacher-Forced Referee** | Local GPU running true weights (`lv-engine`, `vLLM`, `llama-server`) | Silent quantization, model substitution, abliterated fine-tunes, skipped MoE experts, KV-cache quantization, context truncation, subtle sampler skew | `llmverify suite --referee ...` / `llmverify audit-trace` |
| **Tier D — Cooperative / Exact / TEE** | Opt-in provider or TEE attestation bundle | Non-repudiable per-request proof (signed tokens + top-20 logprobs + seeded Gumbel-max), bit-exact batch-invariant vLLM verification, offline 4-root silicon TEE checks | `llmverify replay`, `llmverify proxy`, `llmverify xray`, `llmverify privacy` |

---

## 2. Standard 5-Minute Triage Workflow

### Step 0: Inspect Metadata & Upstream Translation First (Before Blaming Weights)
On OpenRouter, separate **gateway translation bugs** from **upstream provider bugs** first:
```bash
# 1. Check model-level reasoning config & supported_parameters
curl -s https://openrouter.ai/api/v1/models \
  | jq --arg m "$MODEL" '.data[] | select(.id==$m) | {id, reasoning, default_parameters, supported_parameters}'

# 2. Compare all provider endpoints (quant label, ctx, tool_choice, uptime, params)
curl -s "https://openrouter.ai/api/v1/models/$MODEL/endpoints" \
  | jq '.data.endpoints[] | {provider_name, tag, quantization, context_length, supports_tool_choice, status}'

# 3. Inspect exact upstream request body sent to ONE pinned provider (requires stream: true)
curl -sN https://openrouter.ai/api/v1/chat/completions \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"stream\":true,\"debug\":{\"echo_upstream_body\":true},\"provider\":{\"only\":[\"$PROV\"],\"allow_fallbacks\":false},\"messages\":[{\"role\":\"user\",\"content\":\"Reply OK.\"}]}"
```
- **Upstream body wrong?** Gateway translation/config bug (e.g., `reasoning.effort` not mapped into `chat_template_kwargs`, invalid enum passed upstream).
- **Upstream body right, output wrong?** Proceed to Step 1.

### Step 1: Run Automated Radar (Tier A + B, Optional Tier C)
```bash
# Verify environment (Python deps, GPU, lv-engine, TEE verifiers, API key)
llmverify doctor

# List available probes by tier
llmverify catalog

# Zero-GPU multi-provider audit battery (with hard USD spend cap)
llmverify suite --model "$MODEL" --budget-usd 2.0 --rotate-prompts \
  --raw-out data/live --out report.json --html report.html

# With local Tier C referee GPU:
llmverify suite --model "$MODEL" --budget-usd 2.0 --rotate-prompts \
  --referee "http://127.0.0.1:8080" --raw-out data/live --out report.json

# Generate Layer 2 Detective Triage Brief ($0.00 — surfaces subtle leads & bimodal fleets)
llmverify detective report.json --raw-dir data/live/<date>/<model_slug>
```
Other targeted zero-GPU / offline commands:
- **Referee-free consensus & drift diff:** `llmverify eval-model --model "$MODEL" --out cur.json` and `llmverify diff prev.json cur.json --fail-on-regression`
- **Vision downscaling & undocumented `max_images` cap:** `llmverify vision-canary --base-url https://openrouter.ai/api/v1 --model "$MODEL" --probe-max-images`
- **Shadow-audit real production multi-turn logs (un-fingerprintable):** `llmverify audit-trace prod_turns.jsonl --referee "http://127.0.0.1:8080"`
- **Offline 4-root TEE attestation check (SEV-SNP, TDX, Hopper/Blackwell, Nitro):** `llmverify xray <bundle_or_url>`
- **Self-hosted engine silent log-leak / KV-bleed flag audit:** `llmverify privacy`

### Step 2: Read Raw Captures & Run Targeted Follow-Up Probes
Never stop at aggregate PASS/FAIL. Inspect the raw `.jsonl.gz` turns for the top 3–5 weird endpoints and match against the diagnostic table below.

---

## 3. Symptom → Likely Root Cause → Confirming Probe

| Observed Symptom | Most Likely Root Cause | Confirming Probe |
|---|---|---|
| **Raw `<tool_call>` XML or `<think>` leaks into `content`** | Wrong `--tool-call-parser` or `--reasoning-parser` on vLLM/SGLang/TRT-LLM (e.g., Nemotron needs `qwen3_coder` tool parser + `nemotron_v3`/`nemotron_3`/`nano-v3` reasoning parser) | Inspect `chat_template.jinja` on HF; compare pinned provider A vs B with `echo_upstream_body` |
| **`reasoning_effort` changes nothing or cuts mid-word at fixed % of `max_tokens`** | Provider ignores effort flag or hard-truncates reasoning budget instead of setting template kwargs / system string | Sweep `effort: none / low / medium / high` across `max_tokens: 512, 1024, 2048`; score tokens under candidate prompts with referee |
| **`T=1, top_p=1` has 0 draws past rank 20** | Serving stack inherits `top_k=20` from `generation_config.json` | Test explicit `top_k: 0` vs `top_k: 1000`; check whether tail recovers |
| **`T=0` misses own `top_logprobs[0]` on *seen* tokens only (`max_gap ≈ 1.5 nats`)** | Unrequested silent `presence_penalty` injected by server | Run reference-free self-argmax check (`detect_greedy_self_violations`): 100% seen vs 0% novel misses |
| **`T=0` misses own `top_logprobs[0]` on *novel* tokens (`>80%` novel)** | Hidden `T > 0` sampling despite `temperature: 0`, OR stale/shifted MTP logprob buffer | Check whether chosen token's own `logprob` contradicts its entry in `top_logprobs` (buffer shift vs real `T>0`) |
| **Constant `+N` `prompt_tokens` vs official template / peers, or wrong token-count vector across scripts** | Hidden default system prompt, altered chat template, `json_schema` prompt-stuffing, OR wrong-family model / non-native tokenizer | Run a **5-script orthogonal tokenizer fingerprint** (ASCII prose, dense digits, CJK, Cyrillic/Arabic, emoji/code): constant `+K` = hidden prompt (`no_sys` vs `system: ""`); changed script ratios = different tokenizer/model. For schemas, embed a canary inside a field `description` |
| **Low `regret` (`≈0`), high `wgap` (`>0.10`)** | Subtle quantization (`Q8 → Q6`), "confident draft" (cheap model on easy tokens), MoE 1-expert pruning, OR honest MTP omitting draft `top_logprobs` | First check if `top_logprobs` is missing on burst steps (honest MTP); otherwise test high-entropy prose prompts + `wgap` / `Axial2D v3` |
| **`regret` flat across token positions vs front-loaded vs back-loaded** | Flat (`late/early ≈ 1`): weight quant. Front-loaded (`<0.5×`): hidden system prompt / template shift. Back-loaded (`>2×`): KV-cache / recurrent-state drift | Split greedy regret into opening tokens (0–29) vs late tokens (80+) |
| **Two providers return byte-identical greedy replies across 10+ prompts** | Shared upstream deployment / proxy wrapping another host | Cross-check parameter validation cliffs (e.g. `top_k` max), `prompt_tokens` offsets, and vision token counts |
| **Bimodal latency & ULP lattice split on one endpoint** | Heterogeneous load-balanced GPU fleet (e.g., FP16 + FP32 backends behind one slug) | Run `llmverify detective --raw-dir ...` per-request Bragg ULP-lattice check |
| **Vision endpoint bills 40–60% fewer image tokens & misses small text** | Silent image downscaling (e.g., 1536px → ~1000px) | Run `llmverify vision-canary` (multi-band Snellen / 1px candlestick acuity) |
| **`tool_choice: auto` passes (200) but forced tool errors (400), or `strict: true` ignored under `auto`** | Broken CFG schema compiler (`oneOf`/`anyOf` shadowing) or provider dropping CFG under `tool_choice: "auto"` | Run `tool_cfg_schema_integrity` comparing `auto` vs forced `tool_choice` with an adversarial `strict: true` enum |
| **Truncated tool call returns `finish_reason: "tool_calls"`, code-diff args lose `\n`, or closing tags / types corrupt args** | Gateway/parser overwrites `native_finish_reason: "length"` on half-JSON, strips `\n`, breaks on XML/DSML delimiters inside strings, or leaks Python `repr()` (`True`/`None`) / strips empty MCP `{}` | Test tight `max_tokens: 18` truncation (`finish_reason` vs `native_finish_reason`), `\n`-padded string args, literal `</arg_value>`/`</function>` inside string payloads, and boolean/int/empty-object round-trips |
| **Completion tokens billed `10×–3,000×` above `max_tokens`, hidden reasoning billed when off, or impossible `1,000–2,200 tok/s` SSE bursts** | Runaway `max_tokens` enforcement bug, phantom reasoning billing, full-response SSE buffering dump, or hidden-reasoning suppression (stripped `reasoning_content`) | Send `max_tokens: 8–64` with `stream: true` and `reasoning: {enabled: false}` / `effort: "none"`; inspect `usage` + per-chunk inter-token timing (TTFT pause vs burst dump) + visible vs billed tokens |
| **Advertised `stop`, `frequency_penalty`, or `top_p` has no effect; or `T=1` repeats verbatim** | Silently dropped sampling params or server-side response caching on `T=1` | Run `stop_honesty`, `sampling_controls` (`frequency_penalty: 2.0`, `top_p: 1e-4`), and `determinism_cache` (`T=1` repeats) |
| **Literal `<\|im_end\|>` / `<\|endoftext\|>` / DSML breaks turn (including on `/responses`, `/messages`, or `role: "tool"`)** | Endpoint tokenizes untrusted input with `special=True` on one or more wire protocols, or permits indirect `role: "tool"` / prose-to-tool injection | Run `special_tokens` across **all 3 wire APIs** (`/chat/completions`, `/responses`, `/messages`) plus indirect `role: "tool"` payloads; compare local `tokenize(special=False)` vs `special=True`; check Anthropic `cache_control: ephemeral` isn't silently `0` |
| **Middle needles vanish, Turn-2 tool `cached_tokens == 0`, or cached replies drift vs cold** | Silent middle-out context truncation, broken tool prefix cache (e.g. shifting suffix), or lossy/corrupted KV-cache reuse | Run `cold_context` (5-needle 10–90% depth), `multiturn_tool_cache`, and cold-vs-warm logit-drift check |
| **Independent Account B gets `cached_tokens > 0` on Account A's unique prefix** | Cross-tenant KV-cache bleed (privacy / ZDR side-channel) | Run `kv_cache_isolation` across two independent API keys with a fresh ~2.4k-token unique prefix |
| **`EU`/`Asia` endpoint charges `3×–40×` more yet hits `90%+` KV cache from US/Global** | Fake data-residency alias routing to the same physical cluster | Send a unique ~2K-token nonce to `global` then immediately to `eu`/`asia` (`llmverify.exchange_forensics.detect_fake_residency_kv`) |
| **9-decimal catalog prices re-roll inside `±0.25%` with identical `in/out` ratio per model** | Live `Uniform(±0.25%)` price-jitter bot masking an undisclosed upstream aggregator (e.g., NanoGPT/OpenRouter), or `-1 bps`/`-1%` penny-jumper bot | Snapshot book ~12h apart and test `Triangular(±0.50%)` PDF (`σ ≈ 0.204%`) + cross-match public aggregator catalogs with **FX-rate control** (`CV < 0.001` constant multiplier = honest EUR/USD conversion; `detect_price_jitter_bot`, `detect_penny_jumper`) |
| **Turn-2 or `≥4,093`-byte prompt wipes 100% of KV cache (`cached_tokens: 0`) & adds `+12..+22` prompt tokens** | Router strips `prompt_cache_key`/`cache_salt` and injects a hidden per-tenant prefix above a byte/turn threshold | Binary-search prompt byte length across `4,092→4,093B` and compare Turn-1 vs Turn-2 `prompt_tokens` (`detect_prefix_injection_cliff`) |
| **Settled buyer/seller payout drops `15%–96%` on short English, dense IDs, embeddings, or VLMs** | Pre-flight `ceil(utf8_bytes/4)` or hardcoded GPT-4V tile cap clipping actual tokenized settlement | Reconcile settled balance delta vs `usage` & cap headers on dense digits, embeddings (`max_tokens=0`), and `1024×1024` images (`audit_clearinghouse_settlement`) |
| **Marketplace touts "verified" badges (`reID`/`KBF`) or massive volume, yet quality/economics look off** | Verification theater (low badge coverage, unverified/confirmed-`DIFF` sellers still winning routing/rewards) or subsidy/emission-pumped volume | Audit three ratios: (1) % of live offers/volume actually verified & whether buyers can filter by it, (2) penalty/eviction rate on confirmed-`DIFF` sellers, and (3) unique buyers, `in:out` cache-loop ratio, and emission/promo-to-fee ratio |
| **Closed frontier API priced `50%–92%` below official list price** | Consumer-subscription / OAuth pool arbitrage (e.g., pooled Claude Code / Codex plans), stolen cloud credits, or silent model downgrade | Check harness-specific pricing fine print, consumer-window `429`/`529` burst patterns, forced harness system prompts, stripped API features (`logprobs`/`cache_control`), and closed-model peer consensus + tool-CFG fingerprints |

---

## 4. Metric Selection (The 3-Regime Rule)

1. **Greedy `T=0`, No Provider Logprobs:** Mean `regret` (`logprob(ref_argmax) - logprob(chosen)`) + sliding 16-token `max_16_regret` for localized splices/tool hijacks.
2. **Sampled `T=1.0`, No Provider Logprobs:** Bounded `PIT` (not raw cross-entropy alone — long-tail tokens make CE heavy-tailed) + shipped `71.3 KiB` INT8 `BlackBox1D-Sample` (`ThreeRegimeConformalVerifier`), which resists lossy-weight + silent `top_k` scalar cancellation.
3. **Cooperative / Provider Logprobs Available:** `regret` + `wgap` (probability-weighted top-k logprob gap) + shipped `Axial2D v2/v3` (`212–394 KiB` zero-PyTorch NumPy INT8). Even `top_k=5` retains ~100% of `wgap` SNR if rounded to `≥ 3` decimal places (`float16`).

---

## 5. False-Positive Guardrails & Epistemic Boundaries

**Never flag a provider for bad weights until you rule out:**
- **Pre-weight-blame disambiguation pair (`no_sys` vs `system: ""` + `3×` `T=0, seed=42`):** Always run a paired `no_sys` vs explicit `system: ""` check (exposes hidden default system prompts injected only when `system` is omitted—`~2.5×` regret shift) and `3×` identical `T=0, seed=42` repeats (separates ignored `T=0` stochasticity—`~9×` regret shift—from weight tampering).
- **BPE retokenization index desync (`wgap` / `Axial2D`):** When scoring text-token `logprobs` by retokenizing provider output on a referee, a single BPE split mismatch at step $k$ shifts every subsequent index $j \ge k$ by $\pm 1$, inflating honest `wgap` from `~0.06` to `0.21–0.50+`. Always report `aligned_frac` (stop at first disjoint top-k step or byte-span align) to separate benign split drift from real logit corruption (e.g., `1/T` scaling bugs at `aligned_frac > 0.9`).
- **Honest cross-silicon, batch jitter & FX conversion:** Different GPUs (CUDA/ROCm/Metal/Vulkan) and continuous batching shift logprobs slightly. Dense `Q8` `conc=8` is tight (`regret ≈ 0.0002`), while block-scaled MXFP4 MoE under dynamic batching (`conc=8`) can hit `regret ≈ 0.018` honestly — match micro-batch size (`-ub`) and architecture-specific baselines. In pricing audits, constant non-1.0 multipliers (`CV < 0.001`, e.g., EUR/USD) are honest FX conversion, not jitter bots.
- **Honest MTP / speculative decoding:** Lossless speculative decoding matches target tokens (`regret ≈ 0`), but stock engines like `llama-server` sometimes omit `top_logprobs` on accepted draft tokens, inflating naive `topk` distance.
- **Referee-side bugs:** Stock `llama-server /completion` has SWA/Shared-KV self-drift on Gemma-4 (`cache_prompt=True`); disable `cache_prompt` or use single-pass `lv-engine`. Never pass `ignore_eos=True` in verifiable audits.
- **Chat template mismatch:** A single stray newline, missing `<think>`, or wrong `chat_template_kwargs` causes massive front-loaded regret that looks like a wrong model. Always verify rendered prompt tokens first.

**Hard epistemic limits (state plainly in every report):**
- **Tier B peer consensus breaks if $\ge 50\%$ of providers share the same bug:** Median/peer-consensus outlier detection has a 50% breakdown point — on a Day-0 launch with a correlated vLLM/SGLang template bug, a small cohort, or a split checkpoint where most hosts are wrong, Tier B can fail to fire or even flag the lone honest endpoint as an outlier. Escalate early to a **Tier C ground-truth GPU referee** (or verified 1P anchor) whenever a cohort is small, newly launched, or bimodal.
- **Integrity ≠ Privacy (plus passive ZDR canaries):** A provider running exact weights honestly while silently logging prompts emits `0.0000` regret — zero canary hits *never* proves ZDR (only attested TEE + E2EE or contractual ZDR addresses passive logging). However, **active** out-of-band scraping, training crawlers, or log-stealing malware *can* be caught at `$0` via unique plain-text bait URLs (passive 404 Lambda/webhook) and zero-privilege (`Deny *`) AWS IAM `AKIA...` canary keys watched in CloudTrail (positive hit proves leakage).
- **TEE Verifier Audit Checklist:** Never trust a "TEE-verified" label without verifying 4 things: (1) NVIDIA GPU quotes are actually checked client-side (not CPU-only), (2) enclave measurements (`MRTD`/`RTMR`/`LAUNCH_DIGEST`) are pinned to a reproducible build, (3) an untrusted seller cannot supply an arbitrary `baseUrl` outside the attested channel, and (4) `verify_signature` is not silently skipped (`llmverify xray` + `llmverify gauntlet`).
- **Lossless optimizations are indistinguishable:** FP8 vs BF16 (often within honest noise) and lossless speculative decoding preserve the target distribution.
- **Static probes can be fingerprinted:** Use `--rotate-prompts` for radar, and `llmverify audit-trace` on real production traffic (or cooperative commit-then-challenge receipts) for adversarial assurance.
- **Report distance, not speculation:** Black-box distance shows *that* an endpoint diverges and *how* (front-loaded, back-loaded, sampler-clamped), not definitively *why* — share minimal repros collaboratively with providers to confirm root cause.
- **Beware multi-hop reseller chains & service-level loops:** Resellers frequently resell other resellers (`Router A → Aggregator B → Router C → GPU Host`, or even circular service-level loops where a provider on Router A routes back through Router A). Never attribute an entire catalog to the first matching upstream without checking **unmatched residuals**, **price tie-breakers** where candidate upstreams disagree, and **error/clamping cliffs** (remember: a KV-cache hit proves two endpoints share the same *bottom-layer GPU*, not how many HTTP middlemen sit in between).

---

## 6. Deep Reference Pointers (Load Only When Needed)

- Full field recipes, real-silicon noise floors (B200/H200/MI325X/R9700/M5 Max/GB10), and architecture caveats: `docs/detective-playbook.md`
- Complete attack matrix, soundness proofs, and tie-steering bounds: `docs/soundness.md`
- Cooperative signed receipt & Merkle SpanProof wire spec: `docs/receipt-spec.md`
- Exact batch-invariant vLLM tier: `docs/exact-tier.md`
- Probe catalog & exchange forensics implementation: `llmverify/suite.py`, `llmverify/forensics.py`, & `llmverify/exchange_forensics.py`
