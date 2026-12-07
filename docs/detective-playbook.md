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
python -m llmverify detective results/live/<model>.json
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

### 3. Verify Real Production Traffic Locally (`$0.00` API Cost)
Whenever you have local weights (NVIDIA CUDA, Apple Metal, or AMD Vulkan — remember `-ub 8` on NVIDIA Blackwell CUDA for MXFP4 models!):
```bash
# Teacher-force a random sample of real multi-turn OpenAI-format logs on your local GPU
python -m llmverify audit-trace /path/to/real_agent_trace.jsonl \
  --referee "ssh spark /home/zoan/lv/engine/lv-engine -m /path/to/model.gguf" \
  --template-kwargs '{"enable_thinking": false}' \
  --n 8 --max-tokens 160
```
Or run `llmverify proxy` in front of your live agent to background-verify a random 2–5% slice of real traffic continuously.

### 4. Close the Flywheel (Record + Graduate)
1. **Model-specific findings** → append a structured entry to `field_notes` in `results/live/<model>.json` (`date`, `kind`: `root_cause|finding|hardware|caveat`, `title`, `endpoints`, `detail`) and rebuild with:
   ```bash
   python -m llmverify live-site --reports-dir results/live --html site/live.html --strict-invariants
   ```
2. **Generalizable cheats/bugs** → promote into a polymorphic Layer 1 check (with a unit test in `tests/test_suite.py`) and offline-regrade all existing models via `--regrade-raw-root data/live`.
