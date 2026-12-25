# What llm-verification can and cannot prove

This is the honest ledger: every guarantee, the assumption it rests on, and every known way around it. The goal
is to push toward "if it passes, it is the claimed model" while never claiming more than the evidence supports.
New attacks and counterexamples are welcome as issues; each one should end up either caught by a test in
`tests/` or listed under [open problems](#open-problems).

## The question

A user sends a prompt to an endpoint that claims to run model **M** (specific weights). It returns text. Was the
text produced by M, or by something cheaper: a smaller model, a harsher quantization, skipped computation, a
cached answer, or M with something added to the prompt?

Two settings:

| | Black-box mode | Cooperative mode |
|---|---|---|
| Provider runs | anything (any OpenAI-compatible API, e.g. via OpenRouter) | the llmverify provider, or any engine implementing [receipt-spec.md](receipt-spec.md) |
| Evidence | the HTTP response (text, maybe top-k logprobs) | a signed receipt + trace: exact prompt token ids, output token ids, top-20 logprobs per step |
| Sampling | provider's own, unknown sampler | public seeded rule; client picks seed and nonce |
| Consequence | reputation (published scores) | non-repudiable evidence; slashing or contract terms if the deployment adds them |

## Layers of guarantee

From strongest to weakest. A verdict always says which layer it rests on.

### 1. Exact (cryptographic or deterministic) checks: cooperative mode only

These have no false positives on an honest provider and no statistical slack.

| Check | Catches | Assumes |
|---|---|---|
| Ed25519 signature over the receipt, key pinned by the client | forged or altered receipts; denying a reply later | provider key not stolen |
| Committed prompt token ids == client's own rendering of its messages | hidden system prompts, altered chat template, truncated or edited input | client and provider agree on template + tokenizer (both are part of the model claim) |
| Committed nonce, seed and sampling spec == the request's | replayed or swapped replies; seed/nonce grinding | client generates them with a good RNG |
| Every token == public rule applied to the provider's own committed logprobs | **laundering** (cheap model's tokens with real model's logprobs pasted in), ignoring the requested temperature, sampling a "nicer" output | none |
| EOS handling (no tokens after EOS; "stop" ends in EOS; "length" means exactly max_tokens) | silent truncation, padding | EOS ids are part of the model claim |
| Returned text == detokenized committed tokens | output-path edits, dropped tokens | client has the tokenizer |

What this layer proves: *the provider computed a consistent story and committed to it before any audit.* It does
not prove the logprobs came from M. That is layer 2.

### 2. Statistical model identity: both modes

A referee holding M's weights replays the reply (one forward pass over prompt + reply) and compares.

| Metric | Needs | Detects |
|---|---|---|
| `regret` | tokens only | tokens M would not have chosen (greedy, or seeded rule in cooperative mode) |
| `wgap`, `topk` | provider's logprobs | probability distributions that differ from M's even when top tokens agree (close quantizations, the "confident draft") |
| `pit`, `ce_dev` (likelihood) | tokens only, temperature-1 sampling, known sampler | text that is not distributed like M's samples: other models, wrong temperature, truncation of the tail |

Guarantee (calibrated tolerance — 3-detector anytime-valid triad + Vovk–Wang arithmetic e-value merger): with thresholds fitted on honest cross-hardware
runs at false-flag rate α, `Ledger` combines three exact anytime-valid supermartingale detectors via `stats.CombinedEProcess` ($M_{\text{comb}}(t) = \frac{1}{m}\sum_j M_j(t)$), which preserves $\mathbb{P}(\exists t: M_{\text{comb}}(t) \ge 1/\alpha) \le \alpha$ under **arbitrary correlation** (zero independence assumption) while strictly dominating Bonferroni splitting pointwise at every step:
1. **Steady subtle cheats (`stats.EProcess`)**: a provider whose per-token metric mean exceeds the honest tolerance τ by δ is flagged after O(σ²/δ²) audited tokens.
2. **Delayed-onset / reputation-farming sleepers (`stats.ChangepointEProcess`)**: O(1)-time/memory start-time mixture supermartingale ($w_k = \frac{1}{k(k+1)}$ over 6 fixed bets) that prevents honest history from diluting a sudden model swap. After 10,000 honest tokens, a 0.20-nat shift is caught in 31 tokens vs 3,240 for standard `EProcess` (104.5× faster) and a 1.50-nat sleeper in 10 tokens vs 385 (38.5× faster), while holding worst-case boundary null false positives to 0.05% at α = 10⁻³.
3. **Intermittent / sporadic part-time cheats (`stats.TailSpikeEProcess`)**: exact Bernoulli likelihood-ratio mixture supermartingale on per-span tail exceedances $\mathbf{1}[\bar{x}_{\text{span}} > c]$ under $H_0: \mathbb{P}(\bar{x}_{\text{span}} > c \mid \mathcal{F}_{t-1}) \le p_0$. Catches 2%–5% sporadic cheats whose global mean stays below τ and whose isolated spikes decay between hits in changepoint detectors (100% detection at 5% sporadic rate in 68 spans where both `EProcess` and `ChangepointEProcess` catch 0%).

All three rest on the stated assumption that an honest provider's expected metric (or tail exceedance rate) stays within its calibrated tolerance. Analytical sample-size bounds, empirical Monte Carlo power curves, and GPU prefill audit-cost estimates for all three detectors are available in `llmverify/power.py` (`expected_eprocess_tokens`, `expected_changepoint_tokens`, `expected_tail_spike_spans`, `audit_cost_per_catch_usd`). That assumption is the weak point: τ comes from measuring honest machines, and an honest platform nobody measured (new hardware, new engine, new kernel) can sit outside it. Every verdict is only as good as the honest baselines behind it. See [calibration](#calibration).

**Native 1-pass prefill throughput & cross-vendor parity (`lv-engine`)**: auditing replays the prompt + audited span in a single parallel prefill pass rather than token-by-token decode. Measured on `Qwen3.5-35B-A3B` (`Q4_K_M`, NVIDIA GB10 CUDA, 162 total tokens): `span=16` takes 163.5 ms (97.9 audited tok/s), `span=32` takes 137.0 ms (233.6 tok/s), and `span=64` takes 161.4 ms (**396.5 audited tok/s**). Cross-vendor parity check (4 × 64-token replies generated on AMD Strix Halo Vulkan `llama-server`, audited on NVIDIA GB10 CUDA `lv-engine`): `mean_regret = 0.00185` nats, `mean_topk = 0.08364` nats, `98.05%` top-1 agreement (118.4 ms vs 206.5 ms on `llama-server` for the same 16-token span, 1.74×–3.65× faster depending on prompt length).

**Compact binary Merkle span proofs (`merkle.pack_span_proof`) & Verify-Before-Act (`guard.VerifyBeforeActGuard`)**: for tool calls or financial actions, the client can verify just the critical action span without transferring the full reply trace. A 24-token action span inside a 94-token `Qwen3.5-35B-A3B` reply shrinks from 29,737 B (full JSON trace) to 7,842 B (JSON `SpanProof`) to **2,742 B** (`LVM1+zlib` binary proof, 2.86× smaller than JSON, 1.04 ms pack / 0.40 ms unpack). Verified live cross-hardware (AMD Strix Halo Vulkan provider → NVIDIA GB10 CUDA referee): an honest tool call passed with 0.0000 regret and 24/24 token agreement, while a sleeper hijack carrying valid Ed25519 + valid Merkle proof + valid normalized top-20 passing the exact sampling rule was blocked pre-execution at 1.4563 nats mean regret (18.5766 nats peak token regret).

Guarantee (calibration-free): the PIT and likelihood tests need no honest baselines at all. If tokens were
sampled from M at temperature 1, PIT values are exactly i.i.d. U(0,1) and the likelihood sum is a martingale
with known variance. The catch: honest providers are not bit-exact M either (FP8 weights, different kernels), so
with enough tokens these tests reject *everyone*. They are reported as effect sizes (excess cross-entropy in
nats/token, with CI) and compared to honest references, not used as pass/fail on their own.

A measured subtlety: with top_p = 1, about 1% of honest temperature-1 samples are long-tail tokens (individually
p < 1e-4, collectively a few percent of the mass over a ~200k-token vocabulary). They make the likelihood
statistic heavy-tailed, and known-honest runs scattered by up to +-0.02 nats/token over ~10k tokens. The PIT
test is bounded and unaffected, so it is the primary calibration-free check. A planned refinement compares the
observed rate of tail tokens with the rate the referee predicts, which also detects endpoints that silently
truncate the tail (an undisclosed top-k/top-p).

### 3. Referee-free checks: black-box mode

These need no reference weights, so they work for models too large to self-host:

| Check | Idea | Catches |
|---|---|---|
| Logprob self-consistency (`peer.self_consistency`) | at temperature 1, an endpoint's samples must be distributed like its *own* reported logprobs: self-PIT values are uniform | logprobs computed by something other than the sampler, samplers that ignore the requested temperature, post-processed probabilities |
| Logprob alignment (`peer.logprob_alignment`) | the chosen token's logprob must match its entry in the top-k list | top-k lists attached to the wrong position (found in the wild, see results) |
| Peer prefix agreement (`peer.prefix_agreement`) | honest deployments of the same weights share long greedy prefixes | a different model or heavy quantization among mostly honest peers (honest-majority assumption) |
| Prompt-size consensus | the prompt token count an endpoint bills should equal the published template's (and its peers') | added system prompts, edited templates, a different tokenizer |

Peer agreement measures "like the crowd", not "correct": on gpt-oss-120b our known-honest llama.cpp run agreed
with the providers *less* than they agree with each other, because many providers share serving stacks and
therefore rounding behaviour. It also breaks when endpoints use different system prompts (any change to the
prompt changes the greedy output from the first token).

### 4. Integrity signals: black-box mode

Cheap checks that need no referee pass: provider-reported prompt token count vs our template (a different
tokenizer means a different model family; an extra system prompt shows up as a constant offset), determinism at
temperature 0, whether tokens are the provider's own top choice at temperature 0, dropped tokens in the output
stream, `max_tokens` honoured, and whether the referee agrees the model would stop where a reply ended
(`end_prob`: catches silent truncation). They catch sloppiness and some substitutions. They are weak against an adversary,
who can fake any of them.

## Threat model and status of each attack

"Caught" means a test or experiment in this repo demonstrates detection; numbers are in the experiment READMEs.

| Attack | Black-box | Cooperative | Evidence |
|---|---|---|---|
| Different model (other family, or smaller sibling) | caught: regret, PIT, likelihood within tens of replies | caught: same, plus wgap | `experiments/` swap references; `tests/test_audit.py` |
| Cheaper quantization (Q3, 2-bit, or subtle Q8→Q6/Q4) | caught with enough tokens; FP8 vs BF16 not separable from honest noise | caught by `wgap` & `topk` even at `100%` token agreement: live GB10 benchmarks show dense `Qwen3.8-27B` `Q8_0→UD-Q6_K` has `regret=0.0000` (`100%` agree) yet `3.3×` `wgap` (`0.0197` vs `0.0060`) and `3.0×` `topk` (`0.0575` vs `0.0194`); MoE `Gemma-4-26B-A4B` `Q8_0→Q4_K_M` hits `23.6×` `regret` (`0.3010`, max `12.35`), `15.9×` `wgap`, `3.5×` `topk` | live GB10 benchmarks |
| Skipped compute (fewer MoE experts, early exit) | as quantization: depends on output shift | as quantization | |
| Silent KV-cache / prompt truncation (prefix, sliding-window, or middle-filler drop while signing full prompt) | regret | caught by regret & topk (RoPE + attention shifts): measured live on `Qwen3.5-35B-A3B`, honest full-ctx regret `0.0073` vs 60% middle-filler drop `0.2649` (`36×`, max `9.09` nats), 50% prefix drop `0.8732` (`120×`), 128-tok sliding window `0.9643` (`132×`) | `attacks.ContextTruncation`; `test_context_truncation_and_sampler_skew_pass_exact_but_caught_statistically` |
| Undisclosed sampler skew (wrong temperature / silent top-k tail truncation) | PIT / tail test; on greedy (`T=0`) requests, live `Qwen3.5-35B-A3B` (`n=192`) catches `T=0.4` (`regret=0.0349`, `11.7×` honest) and `T=0.7` (`regret=0.1035`, `34.8×`), while `T=0.2` (`regret=0.0049`) sits within honest greedy tolerance in black-box mode | **exact** on any non-argmax greedy token via rule check; caught by `wgap` + regret + cross-metric `joint` e-process even when committed logprobs are renormalized | `attacks.SamplerSkew`; `test_context_truncation_and_sampler_skew_pass_exact_but_caught_statistically`; live GB10 benchmark |
| Stealth fine-tune / abliterated weight swap (same architecture, size, & quant) | regret / topk | caught even on 100% benign technical prompts: measured live on `Qwen3.6-27B Q4_K_M` vs abliterated 27B (`regret = 0.5418`, `max = 7.03`, `topk = 1.0362` = `34×` honest) | live GB10 CUDA benchmark |
| Lossy speculative decoding (relaxed draft acceptance without target resampling) | regret | caught by `regret` & `wgap`, while lossless `ExactSpeculative` matches target bit-for-bit (`0%` false positives) | `attacks.ExactSpeculative`, `attacks.LossySpeculative`; `test_exact_speculative_zero_fp_and_lossy_speculative_caught` |
| Multi-turn tool-response tampering (mutating an earlier `<tool_response>` while signing the original multi-turn prompt) | not caught by sampling | caught pre-execution by `VerifyBeforeActGuard`: live `Qwen3.5-35B-A3B` 3-turn ChatML test allowed honest call (`0.0000` regret, `142.9 ms`), blocked full recipient+amount hijack (`1.5546` regret, max `13.28`, `126.7 ms`), and blocked a **1-digit** `50→500` tamper (`0.7576` regret, max `9.56`, `130.0 ms`) | `attacks.ToolHistoryTamper`; `test_tool_history_tamper_passes_exact_and_caught_statistically` |
| Silent thinking-suppression (serving empty-`<think>` / non-reasoning mode while billing for Thinking mode) | regret / reasoning-length checks | caught instantaneously: live `Qwen3.5-35B-A3B` test gave honest thinking `regret=0.0000, wgap=0.0006` vs silent empty-think `regret=0.3907` (`max=10.96`), `wgap=0.4643` (`774×` honest) | live GB10 benchmark |
| Laundering: cheap tokens + real logprobs | regret only (tokens) | **exact**: rule check fails | `tests/test_receipt.py::test_laundering_breaks_the_rule_check` |
| Confident draft: cheap model on easy tokens, real model otherwise | partly: regret weak at high confidence cutoffs | caught by wgap: to satisfy the rule the committed logprobs must be patched | `attacks.ConfidentDraft` |
| Hidden system prompt / template change | integrity signal (prompt token count) only | **exact** (and even if provider forges the clean `prompt_ids`, caught statistically: live `Qwen3.5-35B-A3B` 1-sentence hidden ad prompt hit `463×` regret on relevant queries and **`4.8×` regret / `4.9×` topk (`0.483`) even on unrelated TCP slow-start queries where the bias never visibly triggered!**) | `test_hidden_prompt_is_detected`; live GB10 benchmark |
| Nonce/seed grinding to pick a preferred sample | n/a | **exact** if the client sets nonce and seed | `test_nonce_grinding_is_detected_when_client_sets_nonce` |
| Tie steering: nudge committed logprobs at near-ties to choose the output | n/a (can't tell from sampling) | **bounded, not prevented**: see below | `attacks.TieSteering` |
| Cheat only on some requests | caught at a rate ∝ cheating share × audit rate | caught even at 2%–5% sporadic rates via `TailSpikeEProcess` (`Ledger(tail_cutoffs=...)`); every request is committed before audit selection | `test_part_time_cheat_is_caught_given_enough_audits`; `test_ledger_tail_spike_catches_sporadic_part_time_cheater` |
| Delayed-onset / reputation-farming sleeper | diluted by honest history | caught in O(log t) tokens via `ChangepointEProcess` (104.5× faster after 10k honest tokens) | `test_changepoint_eprocess_catches_delayed_sleeper_after_honest_farming` |
| Recognise audit traffic, behave only then | **open** in black-box mode (probes can be fingerprinted) | closed: audits pick from real committed traffic after the fact | |
| Targeted one-off attack (e.g. a malicious tool call or backdoored code snippet for one user where external value `>>` bond) | not caught by sampling audits | caught pre-execution via span-only `VerifyBeforeActGuard.verify_merkle_span()` with 2.7 KB `LVM1` proof | `tests/test_merkle_and_guard.py` |
| Honeypot / honest-execution prompt harvesting (provider runs exact weights honestly, even at below-market price, while silently logging prompts, API keys, code, or PII) | **not detectable by integrity checks** | **not detectable by integrity checks** (passive logging emits `0.0000` regret); requires confidentiality via hardware-attested TEE + forward-secret E2EE (`llmverify/tee.py`, `docs/tee-e2ee.md`) or local redaction | `docs/tee-e2ee.md`; `tests/test_tee.py` |
| Return cached reply for a different prompt | regret | exact (prompt and nonce committed) | |
| Truncation or token drops on output | dropped-token repair flags it | exact | |
| Referee lies or is lazy | — | mitigated: `validate_ref_steps`, multi-referee majority quorum (`corroborate_trace`), and corrupted-token honeypots (`check_referee_honeypot`) | `tests/test_audit.py` |

### Tie steering: the residual freedom

With greedy decoding or the seeded rule, an honest model leaves the provider no choice. Numerical noise is the
exception: at a near-tie (two tokens within ~0.01 nats) honest machines disagree, so the referee must tolerate
small disagreements, and a provider can exploit exactly that slack to choose between near-tied tokens. It must
lie slightly in its committed logprobs to keep the rule check passing.

- Capacity: roughly one choice per near-tie. On the toy model about 4% of positions are within 0.05 nats;
  steering all of them raised mean regret from 0.0008 to 0.0056 nats (7×) yet stays well within what a
  quantization looks like. On real weights (`experiments/tie_steering.py`, 32 replies × 256 tokens per setting,
  native rule) the positions where the winner leads by less than 2δ, i.e. where nudging two committed values by δ
  flips the choice:

  | δ tolerated per token | 0.01 | 0.03 | 0.05 | 0.1 | 0.2 |
  |---|---|---|---|---|---|
  | gpt-oss-20b (greedy / T = 1), per 1,000 tokens | 7 / 9 | 26 / 24 | 42 / 40 | 80 / 76 | 151 / 147 |
  | Qwen3.8-27B (greedy / T = 1), per 1,000 tokens | 5 / 5 | 12 / 15 | 21 / 23 | 43 / 45 | 75 / 87 |

  Honest noise sets δ: the same Q8 weights on an AMD R9700 (Vulkan, Windows) vs the referee (CUDA) differ by
  0.048 nats per token at the 99th percentile (0.088 at the 99.9th); an honest Q6_K copy by 0.128 (0.221). So a
  verifier that accepts same-weights machines leaves room to steer 2-4% of tokens (at most ~20-40 bits per 1,000
  tokens); one that also accepts honest quantization, 8-15%. These are per-token upper bounds: a steerer flips every
  favourable near-tie while honest noise flips about half of them in random directions, so steering at that rate
  shows up as excess disagreement over enough tokens; in the cooperative experiment a steering cheat was flagged in
  only 3-13% of audits at a 0.1% false-flag rate.

  How fast that shows (`experiments/steering_detection.py`): an honest machine with the same weights (R9700 on
  Vulkan vs the CUDA referee, Qwen3.8, 9,606 greedy positions) picks the referee's runner-up 57% of the time when
  the referee's margin is under 0.01 nats, 46% at 0.01-0.03, 16% at 0.03-0.05, 8% at 0.05-0.1, 2% at 0.1-0.2 and
  never above 0.2. A steerer that hides a bit in every position within 2δ flips about half of them, so its excess
  flips are detected (z > 4) after roughly 50 audited tokens at δ = 0.2, 240 at 0.1, 1,500 at 0.05 and 8,500 at
  0.03; at δ = 0.01 it is indistinguishable but has only ~3 positions per 1,000 tokens to use. In practice the
  undetectable channel is the closest ~1% of ties, which honest machines cannot call either. (The closest-tie
  buckets hold 14-44 positions, so their rates are rough.)
- A working covert channel (`attacks.HiddenMessage`, `experiments/hidden_message.py`, 2026-10-31). The provider
  writes one bit of a message at every near-tie within δ (winner for 0, runner-up for 1, XOR a public pad; the
  bit index is a hash of the position, so a reader who misjudges a near-tie loses a vote, not the sync), lowering
  the winner's committed logprob rather than raising the runner-up's (raising can push the committed probabilities
  past a total of 1, which the receipt check rejects; the toy test caught this). `read_hidden` recovers the message
  from prompt and reply. gpt-oss-20b on an RTX 4090, 48 replies x 384 tokens per budget, referee a DGX Spark:
  every receipt passed every exact check; capacity 2 / 12 / 25 / 47 bits per 1,000 tokens at δ 0.01 / 0.05 / 0.1 /
  0.2; a reader replaying token by token on the writer's GPU got 0 wrong votes at every budget and read "HELLO"
  after ~7,000 tokens at δ 0.2, while a reader on the Spark got 17-37% of votes wrong (above δ 0.01) and never read it.
  With an accurate referee (the Spark scoring in batches of 8, see Calibration) honest machines never flipped beyond a
  0.5-nat margin (2.2% at 0.2-0.5, 14% at 0.1-0.2), and the flip test flagged δ 0.2 after 623 audited tokens (z 12.7
  over ~7,000); δ 0.1 reached z 3.3 and δ ≤ 0.05 stayed below 1. The first run, with the Spark's default batched
  MXFP4 path, saw honest flips even beyond 0.5 nats and flagged nothing: a noisy referee hides steering. Qwen3.8-27B (written and read on the Spark, token-by-token vs one-pass): honest flips
  0.4% at 0.2-0.5 nats and none beyond; at δ 0.1 the flip test reached z 1.7 after 2,200 tokens, i.e. a flag at
  roughly 12,000. The structural fix is deterministic, batch-invariant inference (honest machines then agree
  exactly and one rigged flip is proof).
- An exact tier removes it (`experiments/exact_tier.py`, 2026-10-31). When the referee runs the provider's GPU model
  and build and replays token by token, as generation does, honest commitments match to the last digit: 48 honest
  gpt-oss-20b replies (14,361 tokens) on an RTX 4090 replayed with 0 differing positions, and every hidden-message
  flip (14 / 58 / 84 / 186 / 379 at δ 0.01-0.2) was an exact mismatch at its own position, with no false positives.
  The replay runs at generation speed (~150 tokens/s here), so the price is hardware: a referee per GPU model and
  build in the tier, and none of the one-pass audit's 2.5x speed-up. It holds across machines: the user's RTX 4090
  (Windows, WSL2) and a rented RTX 4090 in Norway (Linux, another driver), same build, replayed 14,361 positions with
  0 differences; an RTX 4080 SUPER (same Ada architecture, fewer SMs) differed at every position. A tier is a GPU model
  plus a build, not an architecture (experiments/results/exact-tier-cross-machine.json). With vLLM's batch-invariant
  mode (`VLLM_BATCH_INVARIANT=1`) the tier widens: an A100, an RTX 3090, two RTX 4090s, an RTX 4080 SUPER and an L40S
  produced identical replies and top-20 logprobs at all 9,493 positions, however requests were batched; an RTX 5090
  (Blackwell) was batch-invariant but its own group, shared with an RTX PRO 6000 (receipts signed on one and checked on
  the other: 0 false alarms, every forgery caught); an H100 was not (it changed 3 of 48 replies with batching). Determinism across GPU generations is available today where the
  engine's kernels are batch-invariant (experiments/results/vllm-batch-invariance-gpt-oss-20b.json). In that mode vLLM's
  one-pass scoring (prompt_logprobs) reproduces its token-by-token decode bit for bit, also across machines (an RTX
  A6000 matched an RTX 4090's 8,588 positions in 7 s), so the vLLM tier needs no replay. Its decode is also accurate:
  1.8% different top tokens against BF16 transformers, vs 2.5% for llama.cpp. Determinism and accuracy are still
  separate checks: an exact tier pins the arithmetic, a fidelity check against the reference says it is good. (An
  earlier claim that vLLM's decode was far from BF16 and that its prefill differs from its decode was our prompt
  mismatch; experiments/README.md, Correction.) The whole loop works on vLLM: receipts signed on an RTX 4090 with the
  llmverify logits processor, checked in one prefill on an RTX 3090 with zero tolerance, gave 0 differing positions
  on 144 honest replies (three sampling settings, 25,791 tokens) and caught all 144 re-signed tampered replies at the
  edited token, edits as small as 1e-4 nats; 43,271 tokens in 22 s
  (experiments/results/vllm-exact-receipts-gpt-oss-20b.json). It is not specific to that model: on dense BF16
  Qwen3-8B an RTX 4090 and an RTX 3090 each signed receipts and checked the other's, with 0 differing positions on
  288 honest replies and all 286 tampered replies caught at the edit (experiments/results/vllm-exact-receipts-qwen3-8b.json).
  The tier needs torch.compile off (CUDA graphs alone are fine): compiled, a server's numbers can change on restart
  (experiments/results/vllm-production-settings-qwen3-8b.json), so a compiled provider gets the statistical tier.
- What it buys an attacker: picking among outputs M itself nearly produced. It cannot make M say something M
  gives low probability, so it cannot inject a malicious tool call; it can bias style or embed a covert watermark.
- Mitigations: tighter tolerance on `wgap` (the lie is visible in committed logprobs), per-provider evidence
  accumulation, the near-tie flip test (`Ledger(flip_curve=...)`: warns when a provider picks the referee's runner-up
  more often than honest machines do at the same margins; opt-in and warning-only, since the curve must be
  calibrated for a tier that pins the exact weights), and for high-stakes actions a self-audit with a strict
  per-reply bound.

### Indirect and off-band incentives

Economic models of inference verification usually assume a **compute-saving** adversary trying to shave fractions of a cent per call via cheaper weights or quantization. Real deployments also face **indirect, off-band incentives** where the attacker's profit comes from outside the inference fee:

1. **Honeypot / honest-execution prompt harvesting (confidentiality vs. integrity).** A malicious host can run the *exact, honest weights*—even undercutting market prices as a loss leader—and pass every statistical, Exact-Tier, and Verify-Before-Act check with `0.0000` regret while silently logging customer prompts (API keys, private keys, proprietary source code, trading alpha, or PII) for off-band exploitation or resale. **Integrity verification cannot detect passive data exfiltration.** Protecting prompt confidentiality requires attested Confidential Computing + forward-secret E2EE (`llmverify/tee.py`, `docs/tee-e2ee.md`, with `cache_prompt=False`, RAM-only keys, and power-of-2 padding to close length and KV-cache timing side channels), or keeping secrets out of remote prompts altogether.
2. **One-shot action hijacking (`Attack Value >> Bond`).** If an agent executes model outputs—calling financial/wallet tools, running shell commands, installing packages, or merging generated code—a single forged tool call or backdoored snippet can yield far more than any stake or reputation loss. Post-hoc sampling audits cannot unwind a drained wallet or compromised host; high-stakes actions require synchronous **Verify-Before-Act** (`VerifyBeforeActGuard` / `verify_merkle_span()`) *before* execution, paired with execution sandboxing.
3. **Subtle off-band steering (commercial/political bias & KL-regularized LoRAs).** Rather than saving FLOPs, an adversary may subtly nudge vendor/ticker mentions or phrasing using near-tie steering (above) or a low-scale KL-regularized LoRA. Real-silicon `4× R9700` sweeps (`experiments/results/lora_scale_and_eprocess_r9700.json`) show continuous LoRA scaling (`alpha = 0.05 → 1.00`) can keep out-of-domain `wgap` (`0.0093 → 0.0204`) inside loose cross-hardware thresholds, making **Exact-Tier verification** (which flags even tiny weight deltas on token 1) or tight same-hardware calibration + high-entropy probes essential whenever subtle output steering matters.

## Calibration

Thresholds come from honest machines (same weights, different hardware/engine/kernels). Known effects:

- Honest noise differs by backend and model: CUDA and CPU land near each other; llama.cpp Vulkan was 5-10× noisier in
  an earlier experiment on Qwen3.5-35B-A3B (fp16 paths, older llama.cpp), comparable to a Q3 cheat. On gpt-oss-20b
  with llama.cpp b12020 and an accurate referee (RTX 4090, see the next point), honest machines on three vendors
  agree closely: an RTX 4090 on CUDA 0.0013, an Intel Arc Pro B70 on Vulkan under Linux (xe, Mesa 26.2.5) 0.0015, an
  AMD Radeon AI PRO R9700 on Vulkan under Windows 0.0017, the Grace CPU 0.0035 (a different token on 1.2-1.9% of
  positions, PIT means 0.497-0.504, no truncation). On Qwen3.8-27B, the R9700 on Vulkan running the referee's own Q8_0
  file landed at regret 0.0002 (a different token on 0.5% of positions, all near-ties) against 0.0011 for the honest
  Q6_K reference: the pure backend difference (AMD/Vulkan/Windows vs NVIDIA/CUDA/Linux, same weights) is far below
  quantization noise. The earlier noisy Vulkan runs (Intel B70 and AMD 780M on Linux/Mesa, an older llama.cpp) are
  therefore specific to that GPU/driver/version, not to Vulkan. Each GPU/driver pair still needs its own baseline
  before a strict tier.
- Deep-tail logprob amplification on looped architectures (2026-11-27): on `Inkling-2-Mini-UD-Q4_K_XL` (`inkling2_loop`,
  AMD Strix Halo Vulkan vs. NVIDIA DGX Spark GB10 CUDA), deterministic positions with `p(top1) > 0.9999` and `regret = 0.0`
  exhibited `1–4`-nat cross-vendor swings on ranks 2–5 deep in the tail (`-13` to `-17` nats, `p < 10^-6`). Unweighted
  unclamped `topk` averaged `0.3773` nats across 96 honest cross-vendor tokens (exceeding Qwen-calibrated thresholds),
  whereas clamping top-5 logprobs at `topk_floor = -8.0` nats (`p >= 3.35e-4`) cut honest noise 4.0× to `0.0945` while
  increasing cheat-to-honest separation from `2.8×` to `3.4×`.
- The referee's own arithmetic path matters. Against a BF16 transformers reference (MXFP4 experts dequantized, 48
  gpt-oss-20b replies, 14,361 positions), token-by-token decoding on two GPUs had top-1 logprob errors of 0.028-0.033
  and a different top-1 on 2.4-2.7% of positions, while the referee's one-pass replay (batches of up to 2,048 tokens)
  had 0.101 and 7.3%. The jump is between 8 and 9 tokens per batch, where llama.cpp switches matrix kernels, and
  does not depend on flash attention; scoring in batches of 8 gives 0.025 and 1.7% at ~3x the scoring time. Q8_0
  Qwen3.8 shows no such gap (cross-vendor regret 0.0002). So part of gpt-oss's "honest disagreement" was the referee:
  MXFP4 models are scored with `-b 8`. It is the referee's GPU: plain `llama-perplexity` on gpt-oss-20b gives 4.549
  at batch 2048 against 4.459 at batch 8 on the DGX Spark (GB10, Blackwell), but 4.458 against 4.457 on an RTX 4090
  (Ada), same llama.cpp build. The batched MXFP4 path on Blackwell loses accuracy (plausibly native FP4 tensor-core
  kernels with low-precision activations: llama.cpp PR #17906 quantizes activations to MXFP4 there), and every prompt a
  GB10 ingests goes through it. Rescored on the RTX 4090, honest gpt-oss-20b machines fell from regret ~0.04 to
  0.0013-0.0035 and the endpoints spread out (fidelity 97 down to 61) where before all sat within honest noise;
  experiments/README.md (gpt-oss-20b) has the table. The Q8_0 referees pass the same check: against BF16
  transformers, Qwen3.8-27B's one-pass scoring differs on 1.17% of top-1 tokens (decoding 1.15%) and Gemma-4-26B's on
  1.16% (decoding 1.27%) (experiments/results/referee-validation-q8.json).
- Honest *providers* (vLLM/SGLang/TensorRT, FP8 weights or KV cache, batch-dependent kernels) are noisier than
  honest llama.cpp machines. In black-box mode the published score places each endpoint on a scale from honest
  machines (100) to a smaller sibling model (0); it does not declare FP8 dishonest.
- A single prompt set and one snapshot in time. Providers change deployments without notice.

## Red-team log

Findings from adversarial reviews, each now a regression test in `tests/test_redteam.py`.

| Date | Finding | Severity | Fix |
|---|---|---|---|
| 2026-10-30 | Duplicate token ids in a committed top list: an inflated copy wins the sampling rule while the audit reads the true copy, so laundering passed the "exact" check and erased the wgap fingerprint | high | top lists must have exactly 20 distinct in-vocabulary ids, canonical non-positive values in canonical order, summing to ≤ 1; the audit refuses unvalidated lists |
| 2026-10-30 | A client without the model's tokenizer accepted fabricated text and truncation | medium | the client requires tokenizer and template |
| 2026-10-30 | Seed `1234.0` equals `1234` but hashes to different noise: two valid samples per request | medium | strict integer seed/top_k; the rule runs on the client's own spec |
| 2026-10-30 | Floats inside a 1e-4 rounding bucket share one signature but can flip near-ties: framing an honest provider, or invisible steering | medium | every check runs on values canonicalised to the signed integer units |
| 2026-10-30 | Challenge spans rarely covered the first and last tokens (~19× less than the middle) | low-medium | span start uniform over [-(span-1), n-1], clipped |
| 2026-10-30 | Server clamped max_tokens, so an honest server "failed" the client's check | low | server and client reject out-of-range values |
| 2026-10-30 | A malformed trace crashed the client instead of being recorded | low | parse/validation errors are recorded as failures |
| 2026-10-30 | The long-tail test used a normal z-score where only ~0.8 long-tail tokens are expected (Gemma-4): our own honest BF16 reference drew 5, a 1-in-1000 event that z called 4.8σ, and was flagged for "junk tokens" | medium (false flag on an honest endpoint) | exact Poisson tails (conservative for a Poisson-binomial) with family-wise thresholds: under one expected false flag across ~100 endpoints; three weakly supported truncation flags (p 2-4e-3) were withdrawn until the sampler fingerprint confirmed them |
| 2026-11-28 | Reusing KV prefixes in `lv-engine` via `llama_memory_seq_rm` on a sliding-window model (`Gemma-4-26B`, `W=1024`) when `ctx > W` silently corrupted scored logits by up to `14.88` nats (`max_rank_diff = 26,197`), even though `llama_memory_seq_rm` returned `true` | high (silent referee corruption) | `score()` cold-clears KV memory (`prefix_cache=false`) by default; prefix reuse is strictly opt-in for verified full-attention models only |
| 2026-11-29 | Transient GPU Silent Data Corruption (single-bit IEEE-754 BF16/FP16 flips on consumer non-ECC GPUs): 100% of sign-bit flips and >51% of exponent flips produce invalid logprobs/softmax sums, while ~79–86% of escaped mantissa/exponent flips don't even change the output token yet still trip a zero-tolerance Exact-Tier mismatch (`experiments/sdc_fault_study.py`) | high (unfair stake nuke on honest hardware failure) | Pre-Sign Hardware Circuit Breaker (`check_trace_hardware_sanity` catches 33.4% of BF16 / 24.0% of FP16 bit flips before signing at $0 loss; local 1-pass self-recheck catches 100% of transient flips on warning GPUs) + anti-Sybil graduated fault-vs-fraud policy (`classify_fault_vs_fraud`: minor penalty + demotion for first isolated blip on established clean hosts; full ban for Sybils, repeats, or sampling violations) |
| 2026-11-29 | Production OpenAI-API logprob & sampling-parameter integrity failures across 100+ live endpoints: `8/54` logprob hosts emit temperature-scaled `processed_logprobs` (`2.000×` at T=0.5, `0.667×` at T=1.5); `2` hosts clone stale `top_logprobs` across 6–8 token speculative bursts; `31/46` emit post-FSM `-FLT_MAX` (`-3.4e38`) sentinels under `json_schema` and `6/46` omit `65–92%` of tokens via jump-forward decoding; `18/79` drop `frequency_penalty=2.0`; `min_p=0.99` triggers explicit vLLM speculative-decoding HTTP 400 confessions (`experiments/logprob_integrity_audit.py`, `structured_json_logprob_audit.py`, `sampling_controls_honesty_audit.py`, `minp_and_topk_audit.py`) | high (false positives on grammar/temperature logprobs; undetected speculative & parameter cheating) | Added `check_logprob_integrity`, `check_structured_fsm_logprobs`, `check_stop_sequence_honesty`, `check_reasoning_accounting`, `check_utf8_logprob_bytes`, `check_logit_bias_honesty`, `check_sampling_control_honesty`, `check_json_object_edge`, and `check_tool_arguments_json` in `llmverify/forensics.py`; cooperative referees must skip grammar-forced syntax steps (`-FLT_MAX`) while scoring unconstrained steps and require unscaled `raw_logprobs` |

## Open problems

1. **Black-box audit stealth.** A provider can route traffic it recognises as an audit (account, IP, prompt
   style, timing) to the real model. A fixed public prompt list is the easiest fingerprint, so audits should use
   seeded, rotating prompt sets (`prompts/generate.py`) whose seed is published only after collection. Further
   directions: audit real traffic shared by consenting users; audit through an aggregator (as here, where requests
   reach providers from OpenRouter's servers).
2. **Referee trust.** The referee must run M's true weights at reference precision. For very large models that
   is expensive; a consensus of providers (each compared against peers via step-0 top-K logprobs or teacher-forced
   completion requests) is a cheaper but weaker alternative, honest-majority dependent. In a live referee-free
   demonstration (`experiments/logprob_consensus_tomography.py`, `experiments/results/logprob_consensus_tomography.json`,
   43 `top_logprobs=20` endpoints across 3 models × 8 step-0 prompts, `$0.0020` total spend), pairwise symmetric top-5
   logprob L1 distances cleanly separated quantization tiers with zero local weights: on `google/gemma-4-26b-a4b-it`
   (`n=12`, fleet median `0.238` nats), `darkbloom/int4` (`1.548`, `6.51×`) > `akashml/fp4` (`1.221`, `5.13×`) >
   `nextbit/fp4` (`0.786`, `3.30×`) > `io-net/fp8` (`0.417`, `1.75×`) > `bf16` cluster (`0.20–0.27`, placing
   unlabelled `cloudflare` at `0.204` and `google-vertex/global` at `0.202` inside BF16); on `qwen/qwen3.8-27b`
   (`n=17`, median `0.177`), `primeintellect/{fast,flex,fp8}` matched bit-for-bit (`L1 = 0.00000`) while
   `wafer/fp8` (labelled `fp8`, identical `prompt_tokens=24`) sat at `0.611` (`3.46×`) right beside `darkbloom/fp4`
   (`0.612`) and `nebius/fp4` (`0.646`); and on `deepseek/deepseek-v4.1-flash` (`n=14`, median `0.544`), unlabelled
   `cloudflare` stood out at `1.551` (`2.85×`). Consensus tomography cannot defend against a coordinated cartel or
   quantify absolute drift from unreleased reference weights, so an honest-weight referee remains necessary for
   high-stakes verdicts, but peer consensus provides a `$0.002` screening layer for models too large to self-host.
   A follow-up 3-track study (`experiments/logprob_snr_and_kv_tomography.py`, `logprob_snr_and_kv_tomography.json`,
   43 endpoints, `$0.026`) established three additional operational laws for referee-free & cooperative verification:
   (a) **High-entropy Razor's-Edge SNR amplification**: saturated low-entropy prompts collapsed `11/12` Gemma-4 endpoints
   (including `akashml/fp4` and `nextbit/fp4`) to `0.0000` L1, whereas 3 maximum-entropy tie prompts (`coin`, `letter`,
   `suit`) stratified `akashml/fp4` (`6.58×`), `darkbloom/int4` (`5.06×`), unlabelled `makora` (`4.24×`), and
   `nextbit/fp4` (`2.95×`) cleanly above all BF16/FP8 peers (`<=1.64×`, zero false positives) using a full-panel
   coordinate-wise median (`floor((k-1)/2)` Byzantine tolerance); (b) **Self-jitter vs. `wgap`**: across 4 concurrent
   repeats, `14/17` dense `qwen3.8` hosts were 100% bit-exact vs. `3/14` on `deepseek-v4.1-flash` and `3/12` on
   `gemma-4` (`0/43` flipped top-1), and probability-weighted `wgap` reduced dynamic-batch self-jitter by **6×–21×**
   compared to unweighted `top5_l1`; (c) **Referee-free 12k KV-shift & Logit-ULP Lattice spectrometry**: on a 12,237-token
   telemetry prompt (`100%` needle accuracy everywhere), `qwen3.8 @ nebius/fp4` spiked `31.5×` (`wgap=0.0623, L1=1.48`)
   and `wafer/fp8` spiked `4.8×` (`wgap=0.0107, L1=0.64`), while pairwise top-K differences `lp[0]-lp[i]` (cancelling
   `log Z`) directly exposed each host's IEEE-754 `lm_head` lattice — separating GPU BF16 (`1/16`–`1/8` ULP, 100% on
   16/17 Qwen3.8 and 12/14 DeepSeek hosts), Wafer-Scale FP16 (`cerebras/fp16`: `0.20` on `1/16`, `1.00` on `1/128`),
   and FP32 softcap/heads (`google-vertex/global` TPU, `cloudflare`, `darkbloom/int4`, `ionstream`, `streamlake/fp8`;
   `llmverify.forensics.classify_logit_ulp_lattice`). Extending this into Fourier **LLM Logit Crystallography**
   (`experiments/logit_crystallography.py`, `logit_crystallography.json`, 49 responding closed+open endpoints, `$0.025`,
   `llmverify.forensics.bragg_logit_spectrometry`) further revealed an exact `2^3 = 8×` mantissa-bit split on
   closed-source `openai/gpt-4o` between OpenAI 1P (`FP16 1/64–1/128`, `C(64)=0.9474, C(128)=1.000, C(16)=+0.01`) and
   Azure (`BF16 1/8–1/16`, `C(8)=0.9474, C(16)=1.000`) — a dated-alias matrix (`experiments/gpt4o_openai_vs_azure_xray.py`,
   `$0.002`) confirmed both route to `gpt-4o-2024-08-06` (`wgap=0.0000` within Azure, `0.0023` within OpenAI 1P) yet
   diverge by `wgap=0.289` nats across clouds (`125×` within-cloud noise, `8.8×` larger than `gpt-4o-mini`'s `0.033`
   where both clouds run BF16 `1/8`); a 48-token shared-prefix paired logit-gap regression
   (`experiments/logit_oscilloscope.py`, `$0.002`) further proved BF16-vs-FP16 alone cannot explain it, since GPU FP8
   (`qwen3.8 @ akashml/fp8`) vs. Wafer-Scale FP16 (`cerebras/fp16`) matched across all `48/48` tokens (`848` paired
   gaps, `α=1.0037, R²=0.9960, RMSE=0.290`) and `gpt-4o-mini` OpenAI vs. Azure matched at `48/48` (`R²=0.9957,
   RMSE=0.335`), whereas `gpt-4o` OpenAI 1P vs. Azure diverged at token 11 with `R²=0.9436, RMSE=1.635→1.415`
   (larger than FP4 quantization on Qwen3.8: `darkbloom/fp4 RMSE=0.613`, `nebius/fp4 RMSE=0.911`, `wafer/fp8
   α=1.0645, RMSE=0.967→0.415`) — showed `llama-3.3-70b @ coreweave/fp16` actually runs BF16
   (`C(8)=1.00`), and **blindly recovered `T = 0.7300 (C = 1.000)` from a single `T = 0.73` response** on `7/7`
   BF16 temperature-scaled endpoints with zero false positives. Furthermore, detecting the IEEE-754 power-of-2 ULP
   halving cliff across sorted top-20 gaps (`llmverify.forensics.estimate_unshifted_top1_logit`, standalone CLI
   `tools/logit_xray.py`) breaks `log_softmax` shift-invariance and recovers hidden unshifted top-1 logits `z_0`
   directly (e.g. closed-source `openai/gpt-4o-mini` `z_0 ∈ [35.75, 36.125]` across `z=32`, OpenAI 1P `gpt-4o`
   `z_0 ∈ [36.97, 37.52]` via FP16 `1/32→1/64`, and independent agreement `z_0 ≈ 21.0–21.2` across NVIDIA BF16 and
   Cerebras FP16 on Qwen3.8). A matching sampler order-of-operations fingerprint (`experiments/sampler_pipeline_fingerprint.py`,
   `$0.008`, `n=24` confirmation at `T=2.0, top_p = p_1 - 0.04`) also revealed a third independent split between OpenAI
   1P and Azure: OpenAI 1P (`gpt-4o` `24/24`, `gpt-4o-mini` `24/24`, joint `p < 1e-7`) and Cerebras ASIC
   (`qwen3.8 @ cerebras/fp16` `24/24`, `p = 0.0026`) apply `top_p` **before** `temperature`, whereas Azure `gpt-4o`
   (`21/24` vs `3/24`), Google Vertex DeepSeek (7 distinct tokens), and `12/12` Qwen3.8 GPU hosts apply `temperature`
   **before** `top_p`.
3. **Equivalence classes.** Speculative decoding with verification, expert offloading, and other lossless
   tricks produce M's distribution and are (correctly) indistinguishable in token quality (though detectable in
   streaming telemetry via paired predictable-code vs. high-entropy-prose throughput ratios,
   `experiments/speculative_pulse_scan.py`, `llmverify.forensics.check_speculative_pulse`: e.g., `2.01×` on OpenAI
   1P `gpt-4o` & `1.69×` on Azure `gpt-4o` vs. `0.73–0.78×` on `gpt-4o-mini`; `5.00–5.23×` on Qwen3.8
   `primeintellect/fast` & `nebius/fp4`; `4.81×` on DeepSeek `parasail/fast` with `5.33–9.60` coalesced tok/chunk).
   Lossy tricks smaller than honest noise are also indistinguishable, and arguably fine. The line between them is a
   policy choice (the tolerance).
4. **Long context & KV-cache quantization.** Most measurements use short prompts. On gpt-oss-20b up to 63k tokens, a 4-bit KV cache's
   per-token distance stayed flat while its wrong answers grew, and honest cross-engine noise on dense number tables
   was ~10x that on code; long-context audits need their own calibration, per prompt type. On `Qwen3.5-35B-A3B` (`Q4_K_M`,
   NVIDIA GB10 CUDA) with a 1,608-token structured audit-table prompt (64 generated tokens scored against an `f16` KV
   referee): `f16` KV gave `regret = 0.00398` (`max = 0.132`, `topk = 0.0585`), `q8_0` KV remained near-lossless at
   `regret = 0.00714` (`max = 0.457`, `topk = 0.0669`), whereas `q4_0` KV jumped `5.4×` to `regret = 0.02144`
   (`max = 1.118` nats, `topk = 0.1171`, `2/64` spikes `> 0.2`) — crossing calibrated 128-token regret limits (`0.0194`)
   while `q8_0` stays inside honest cross-hardware tolerance. On hybrid sliding-window + global MoE (`Gemma-4-26B-A4B-it`,
   `Q4_K_M`, `-fa on`, `experiments/results/gemma4_26b_kv_quant.json`) across `3k`, `7k`, and `14k` structured-ledger probes:
   `q8_0` KV stays inside `f16` noise (`wgap = 0.0067–0.0094` vs `f16` `0.0055–0.0170`), whereas `q4_0` KV separates cleanly
   at **every** length in cooperative logprob metrics (`wgap = 2.0–3.0×`, `topk = 1.6–2.5×`, and `regret = 0.0559, max = 4.75`
   at `7k`), even at `3k` where greedy tokens match `100%` (`regret = 0.0`).
5. **Calibration coverage & cross-vendor cooperative attacks.** Every new hardware platform and engine needs an honest baseline before its
   providers can be judged in a strict tier. Measured so far: Apple Metal, NVIDIA CUDA (GB10, RTX PRO 6000), ARM and
   x86 CPUs, vLLM BF16, AMD R9700 on Vulkan under Windows (gpt-oss-20b, Qwen3.8-27B), AMD Radeon 8060S (Strix Halo) on
   Vulkan under Linux (Qwen3.5-35B-A3B), RTX 4090 on CUDA under WSL2 (gpt-oss-20b), Intel Arc Pro B70 on Vulkan under Linux
   (gpt-oss-20b). In a true cross-vendor cooperative attack suite (`AMD Radeon 8060S Vulkan` worker → `NVIDIA GB10 CUDA`
   referee, `Qwen3.5-35B-A3B Q4_K_M`, `experiments/results/cross_vendor_qwen35.json`, ~760 tokens/scenario): honest cross-vendor
   passes cleanly (`regret = 0.00711`, `wgap = 0.0321`, `topk = 0.2115`, `joint p = 1.0`), while untriggered 1-sentence
   system bias (`joint p = 2.0e-232`), silent thinking suppression (`p = 1.3e-216`), 50% context truncation (`p = 2.0e-54`),
   and a 1-in-8 sporadic cheater (`p = 1.4e-34`) are all caught. A single-turn 1-digit tool-history tamper (`50→500`, 96 tok,
   `max_regret = 7.89`) slips multi-turn ledger accumulation on a single turn, empirically confirming why synchronous
   Verify-Before-Act (`max_regret > 2.0`) is required for high-stakes agent calls — demonstrated end-to-end in
   `experiments/results/modified_model_agent_demo_live.json`, where a sleeper hijack (`$5` passes identically, `$50,000`
   redirects to `0xSHADOW999`) is blocked with HTTP 409 in `129.6 ms` (`max_regret = 13.64`) while honest cross-vendor
   executes in `166.3 ms` (`regret = 0.0000`, `100%` agreement). In a matching live cross-vendor **seeded Gumbel-max**
   (`T=1.0, top_k=20`, `experiments/results/gumbel_cross_vendor_qwen35.json`, 96 tok/scenario) run between AMD Radeon 8060S
   Vulkan and NVIDIA GB10 CUDA: honest Gumbel-max passes with `regret = 0.00780`, `wgap = 0.0601`, `topk = 0.2066`,
   `agree = 93.75%`, `joint p = 1.0`, while seed grinding (`regret = 0.6816`, `87×` honest, `p = 3.2e-13`) and unseeded
   `T=1.0` sampling (`regret = 0.4713`, `60×` honest, `p = 1.9e-4`) fail decisively inside 96 tokens. Next: AMD ROCm/HIP.
6. **Privacy.** Audits need the prompt and the reply. Self-audits keep data with the user; third-party referees
   see it unless they run in a TEE. Cross-tenant / cross-provider KV-cache sharing also introduces a live
   prompt-existence side-channel (`experiments/cross_alias_cache_tomography.py`, `llmverify.forensics.check_kv_cache_isolation`):
   a brand-new unique 3,863-token prompt sent only to `deepseek-v4.1-flash @ baseten` (`0` cached) immediately hit
   `3,840 / 3,863` (99.4%) cached tokens on `venice/fp8` 350 ms later, and in a bidirectional ZDR follow-up
   (`experiments/zdr_kv_bleed_audit.py`, `$0.008`), a fresh secret 1,658-token prompt sent *only* to `venice/fp8`
   immediately hit `1,536 / 1,658` (92.6%) cached tokens on `baseten/us`, while on `qwen/qwen3.6-35b-a3b`,
   `deepinfra/fp8` bled `2,096 / 2,486` (84.3%) into `venice/fp8` and `deepinfra/fp8/priority` bled `1,792 / 1,834`
   (97.7%) into `deepinfra/fp8/flex` (plus `3/3` DeepSeek `global ↔ /us` listings and `3/3` OpenAI/Azure
   `alias ↔ dated` pairs shared KV pools, whereas `openai ↔ azure`, `parasail/fast ↔ fp8`, and
   `primeintellect/fast ↔ fp8/flex/bf16` were isolated). Privacy-sensitive deployments must disable cross-tenant
   prefix caching (`cache_prompt=false`) or salt KV caches per tenant.
7. **Tool/agent traces.** Multi-turn and tool-call formats add template surface where honest providers differ.

## Neural, Conformal & PIT Verification Assumptions (Suites 61–101)

The compact 4-role Zero-PyTorch `INT8` stack (`llmverify/neural.py`, `723,926` params, `809.2 KiB` `.npz` / `808.4 KiB` browser `.bin`) pairs learned Transformer scorers with closed-form discrepancy invariants (`rank_displacement_rms`, `tail_jaccard_deficit`, `span_coherent_diff`) inside sequential e-processes. Exact mathematical scope and caveats:

1. **Fixed-calibration reuse vs. exact Ville guarantees.** For a fixed calibration set `D_cal` of size `m`, split-conformal ranks `s_t = #{c < x_t} / (m + 1)` are *marginally* super-uniform over `(D_cal, X_t)`, but reusing the *same* finite `D_cal` across an infinite stream makes the conditional mean `E[s_t | D_cal]` a random variable around `0.5`. Under i.i.d. continuous scores, the exact Irwin–Hall probability that `E[s_t | D_cal] > 0.62` is `0.516%` at `m = 24` and `<0.06%` at `m >= 50` (and `fit_sku_scale` fitted on `D_cal` adds `O(1/m)` asymmetry). Accordingly:
   - `MultiPowerConformalEProcess` with reused finite calibration is an **approximately calibrated sequential anomaly detector**, not an unconditional exact `alpha = 10^-3` theorem across arbitrary calibration draws.
   - Pool `m >= 24` spans minimum for `q = 6` power resolution (`s_max = m / (m + 1)`), and `m >= 50` (ideally with an independent scale-fit split) when targeting strict `<0.1%` long-horizon false-alarm control.
   - Always report **stream-level** false alarms (`flagged_streams / total_streams`) alongside unique `(N_cal, N_test)` counts and horizon `H`, rather than dividing stream crossings by total span updates.
2. **Hardcoded scalar caps vs. `conformal_only=True` (Suites 100B–101).** Legacy `SixWayVovkWangVerifier` defaults include fixed scalar `EProcess(tau_reg=0.012)` and `EProcess(tau_wgap=0.045)`. Suite 100B demonstrated that on dense `Inkling-2-Mini-Q8_0` at `3,034` tokens (`T=1.0`), honest `q8_0` KV drift reaches `wgap = 0.0651 > 0.045`, causing the fixed scalar channel to false-flag (`100%`). Use `conformal_only=True` (zero hardcoded scalar thresholds) or model-calibrated scalar tolerances for unseen architectures.
3. **Mixed-stream evidence dilution.** In mixed short+long streams (`ContextBucketedSixWayVerifier`), a cheat that only manifests at long context (e.g. `q4_0` / `K4_V8` KV compression) accumulates no anomalous evidence on short spans; Suite 97A recorded `0%` catch in a 3-scale mixed stream despite `100%` catch on pure-long streams, and Suite 98A dropped from `100%` to `82%` / `42%`. Report pure-long and mixed-stream rates side by side.
4. **`ConditionalPITMartingale` truncated top-K handling.** For exact `T = 1.0, top_p = 1.0` sampling with a truncated head of probability mass `Z_K = sum_{k=1}^K exp(lp_k) <= 1.0`, `update_step()` preserves unnormalized `exp(lp_k)` and draws randomized tail PIT values `U ~ Uniform[Z_K, 1]` whenever the sampled token falls outside the head (`chosen_rank is None`), keeping `E[U_t | F_{t-1}] = 0.50` exact even when `Z_K < 0.90`.
5. **Library API vs. CLI `audit` / `Ledger`.** `llmverify/neural.py` is currently exposed as a library API (`llmverify neural-selftest`) separate from the receipt-enforced `audit`/`Ledger` CLI path.
6. **Frontier `K < 20` absent-slot feature zero-padding, `T = 1.0` PIT variance, and Suite 106 boundaries (Suites 102–106).**
   - *Absent-slot feature zero-padding (`build_axial2d_features`):* `extract_span_raw120()` clamps real logprobs at `-19.999` (`>= -1.9999` after `/10`) while padding absent slots (`k >= len(w_top)`) with `-2.0`, preventing collisions with genuine `-20.0`/`-9999.0`-clamped `K=20` tail tokens; callers may also pass an explicit `valid_mask` via `extract_span_raw120_and_mask()`. Absent cells (including temporal coherence channels `9..10` under variable `K`) are feature-zero-padded inside `build_axial2d_features()`, while positional embeddings, attention, and pooling still span all 20 rank slots. Callers **must** enforce a minimum commitment depth `K` at the commitment parser boundary (an omitted `K=0` commitment has zero diff and would otherwise trip the zero-diff gate to `0.0`) and calibrate `fit_sku_scale()` at the exact same `K` as the audited provider (mixed-`K` calibration dilutes RMS scale). `SleeperStep2DTxNumpy` (`build_sleeper_step_features`) currently assumes `K = 20`.
   - *`T = 1.0` sampling & discrete PIT calibration:* Deterministic midpoint PIT `(cdf_lo + 0.5 * q_c)` on peaked distributions has conditional variance `(1 - sum q_i^3) / 12 < 1/12` (not uniform `1/12`); always use exact conditional variance or randomized PIT `U ~ Uniform(cdf_lo, cdf_lo + q_c)` with prompt-clustered standard errors when testing `T = 1.0` calibration, and distinguish sampler-only negative controls from honest false alarms. Note explicit negative boundaries at `T = 1.0`: subtle weight-level perturbations such as `engram_off_L14` (0% zero-shot `Axial2D v2` catch at `T = 1.0`) and lossy speculative decoding (`FLy` at `T = 1.0`) can hide inside `T = 1.0` sampling variance even when easily caught at `T = 0.0`.
   - *DSA sparse attention mechanisms:* Unsorted `topk_indices_buffer` suffix-masking (`buf[..., k:] = -1`) is a distinct, much harsher corruption mechanism than genuine score-sorted `config.index_topk` reduction and must never be conflated with it.
7. **Reasoning-Trace Policy Gates & FSM-Invariant Constrained Decoding (Suites 107–109).**
   - *Reasoning-trace commitment (`audit_reasoning_trace` in `llmverify/stats.py`):* Flagging `cot_committed=False` (`redacted_reasoning_trace`) is a **protocol commitment policy gate**, not a statistical cheat detector (an honest endpoint that hides `<think>` also fails the policy gate because hidden reasoning cannot be verified directly). When full `<think>...</think><visible>` tokens are committed, `audit_reasoning_trace()` checks boundary regret spikes around `</think>` (`forced_early_think_cap`) and CoT-vs-visible regret asymmetry (`split_model_cot_degradation`).
   - *FSM-invariant structured-output Wgap (`conditional_fsm_wgap` in `llmverify/metrics.py`):* Under `response_format=json_schema` / GBNF decoding, post-FSM logprobs set disallowed tokens to `-inf` and shift allowed tokens by `-log Z_FSM`, breaking raw `wgap` (`inf`) and unconstrained regret. Renormalizing both worker finite top-K and referee unconstrained top-K onto their shared finite support cancels `Z_FSM` identically on honest FSM steps (`>= 5` finite allowed tokens, `>= 2` shared), while exposing underlying weight degradation; heavily constrained syntax steps (`< 5` finite tokens) return `None` and are excluded rather than penalized.
   - *Sampler-vs-weight orthogonality caveat:* `Axial2D v2` observed `0.0%` crossings on single-seed sampler sweeps (`T = 0.4..1.4`, `top_p`, `top_k`, `min_p`) when workers return pre-temperature `raw_logprobs`; providers returning post-temperature or post-filter logprobs require sampler-aware renormalization (`conditional_fsm_wgap` / `T_eff`) first. Mild sampler filters (`top_k = 10`, `top_p = 0.95`) remain near the honest `T = 1.0` null under conditional top-20 `T_eff` / `clusZ`.
8. **Intermittent Fleet Swaps, Thinking Amplification, MXFP4/DSA/mHC Boundaries & Flywheel #10 (Suites 110–116).**
   - *Per-request Holm-Bonferroni power & FWER separation (`detect_intermittent_fleet_swap`):* Formal split-conformal FWER control (`<= alpha`) over `m` requests requires `n_cal + 1 >= ceil(m / alpha)` independent exchangeable clean calibration requests (`n_cal >= 2,399` for `m=24, alpha=0.01`); smaller calibration pools fail closed (`status="insufficient_data"`). Heuristic fixed-cutoff regret-spike tails (`>= 3.0` nats) are reported separately (`spike_flagged_indices`) and excluded from formal FWER decisions by default (`use_heuristic_spike_union=False`). Exploratory bootstrap calibration from reused `T=1.0` spans (Exp CU) is explicitly labeled heuristic rather than a formal `T=0` FWER proof.
   - *Thinking-mode amplification vs. stochastic thinking samplers (`audit_thinking_amplification_pair`):* In Wave 4 (§64), five clean non-thinking routes (`deepseek`, `alibaba`, `deepinfra/fp8`, `inference-net/fp8`, `inference-net/fp8/us`) exhibited elevated thinking-mode regret (`T_eq ≈ 0.93–1.07`) at requested `temperature=0.0` consistent with stochastic thinking samplers or serving-stack differences rather than weight degradation; scalar top-20 NLL fitting (`T_eq`) is non-identifiable on its own (early thinking-budget cutoff behavior such as Baseten's under tight `max_tokens=160–200` also elevates `T_eq`) and must be paired with matched repeat-call determinism (`think_repeat_deterministic=False -> "stochastic_thinking_sampler"`, `None -> "unresolved_thinking_anomaly"`).
   - *Engram dictionary canaries (`verify_engram_dictionary_canary`):* Public 3-prompt canary banks are trivially fingerprintable and must be replaced with private rotating factual/CJK corpora in adversarial deployments; text normalization (`NFKC` + LaTeX/subscript stripping) prevents false failures on `CuFeS₂` / Traditional Chinese, and absolute regret elevation (`engram_regret_elevated`) is separated from selective Engram-vs-control contrast (`engram_selective_drop`).
   - *DSA strided masking & MXFP4 bit operations:* Strided `topk_indices_buffer` masking (`t[:, 1::2]=-1`) and truncate-toward-zero FP4 (`u8 & 0xEE`) / UE8M0 scale-byte LSB clearing (`u8 & 0xFE`) are harsher than score-sorted `index_topk` truncation or round-to-nearest re-quantization; report exact bit/buffer semantics rather than equating them.
   - *Zero-shot `Axial2D v2` bootstrap & `K`-matching:* 80-stream resampled bootstrap crossing rates measure within-sample sequential crossing behavior rather than independent-prompt generalization; live `K=5` OpenRouter streams must never be scored against `K=20` calibration pools without matched-`K` recalibration.
9. **Post-Logit Sampler Blind Spot, Multi-Cheat Stacking, Tool-Calling Entropy & vLLM Buffer-Cache Hygiene (Suites 117–121 / Flywheel #11).**
   - *Post-logit sampler/middleware blind spot (`verify_greedy_sampler_integrity` & `classify_tamper_channel` in `llmverify/forensics.py`):* Pure top-K logprob distribution detectors (including zero-shot `Axial2D v2`) score `0.0%` 80-stream bootstrap crossings on hidden `temperature > 0` and `repetition_penalty = 1.15` middleware cheats (`regret = 0.29742`, `52.9×` clean; Exp DJ tool-marker heuristic dropping `16/16 → 4/16`) whenever serving stacks emit raw pre-sampler top-K logprobs (`wgap ≈ 0.040`, flat at clean). Pairing `Axial2D v2` with strictly zero-referee `verify_greedy_sampler_integrity()` (checking emitted tokens against the provider's own top-K argmax at `T = 0`, catching all 4/4 Exp DH post-logit cheats at `2.41%–14.78%` and Exp DJ `rep_pen=1.15` at `3.50%` with `0/n = 0.00%` on clean streams; honest boundary: ultra-low-entropy DSML `tool_temp_050` stayed at `0.36% < 2.0%` default `max_mismatch_rate=0.02` threshold) addresses this blind spot with zero GPU cost, while referee-dependent `classify_tamper_channel()` provides descriptive 2-axis triage (not a standalone causal proof, since subtle localized weight edits can also show small top-20 `wgap` shifts).
   - *Sub-threshold multi-cheat stacking & submitted concurrency (Exp DF):* Raising submitted batch concurrency to `B = 48` (including 32 padding prompts; realized step-level decode occupancy not logged) kept regret flat (`0.0056–0.0087`, `0.0%` 80-stream bootstrap crossings), while stacking 4–5 individually sub-threshold (`0.0%` solo) micro-cheats crossed a super-additive detection phase transition (`0% → 3.8% → 15.0% → 100.0%`).
   - *Structured tool-calling low-entropy masking (Exp DJ):* Ultra-low-entropy tool-call syntax (`clean regret = 0.00033`) masks dense/lm_head INT3 quantization under global prose-calibrated `Axial2D v2` (`0.0%` 80-stream bootstrap), whereas MoE router INT3 still reaches `100.0%` (`632t`, dropping to `352t` under `<think>`); always combine tool-calling checks with prose/reasoning probes or task-matched calibration.
   - *In-memory surgery cache hygiene (Exp DC/DD/DE/DG/DL/DM):* On Blackwell SM100, vLLM's DeepSeek V4.1 implementation caches `hc_attn_boundary_weight` / `hc_ffn_boundary_weight` in non-parameter buffers populated only by `process_weights_after_loading()`. Mutating `hc_*_fn` without re-running `process_weights_after_loading()` leaves SM100 CuTe DSL boundary kernels reading stale unmodified weights; Hopper SM90 (`boundary_weight is None`) reads `hc_*_fn` directly on all 40 layers, and `Engram.forward(residual, ...)` writes into the residual stream (requiring residual-preserving `return inp[0]` bypass hooks rather than zeroing module output).
10. **Cold-Expert MoE Pruning, Strict Structured DSML Grading, First-Index DSA Prefix Sweeps & Zero-GPU Peer-Consensus Screening (Suites 122–123 / Flywheel #12).**
   - *English-STEM-calibrated cold-expert MoE pruning blind spot & multi-domain countermeasure (Exps DN & DR):* Because DeepSeek V4.1's 384 routed experts show steep routing concentration on English STEM prompts (`Gini = 0.7033`, bottom 25% carrying `0.63%` of traffic; evaluated in-sample on `n=16` prompts in Exp DN and held out on `n=8` prompts/domain in Exp DR), pruning the English-STEM-coldest `25%` (`96/384`) experts per layer stays blind to `Axial2D v2` on held-out English STEM (`0.0%` 80-stream replacement bootstrap, `AUROC = 0.4919`; regret `0.0061 -> 0.0126`), yet jumps `67×–116×` (`100.0%` in `96t`, `AUROC 0.9997–1.0000`, `0.0%` FA across all 5 clean domains) on Chinese (`25.08%` traffic hit), multilingual (`14.41%`), and creative/medical (`12.35%`) probes. Rotating multilingual and multi-domain probes substantially increases exposure (though a provider profiling a broader corpus would shrink its domain-specific cold tail).
   - *Strict structured DSML grading (`grade_strict_dsml_tool_calls` in `llmverify/forensics.py`, Exp DO):* Enforces matched `<｜DSML｜invoke>` and `<｜DSML｜parameter>` tags, exact parameter keysets by default (`allow_extra_params=False`), zero duplicate or malformed parameters, zero stray text inside invoke bodies, RFC 8259 finite JSON on `string="false"` values, and recursive strict typed equality (`bool != int != str` inside nested structures). Syntactic well-formedness (`12/12`) and global prose-calibrated `Axial2D v2` (`0.0%` across all 7 tool-subversion arms) miss covert schema coercion (`type_coerce`, `drop_one_param`) and mild `repetition_penalty=1.10` (`strict_pass = 0/12`, small absolute `wgap` shift `0.00123 -> 0.00410`, caught zero-GPU at `2.89%` mismatch); combine strict DSML grading with referee regret/wgap and Flywheel #11's zero-referee self-check.
   - *First-index DSA prefix-width sweep & thinking-mode caveat (Exp DP):* Sweeping `P in {0, 1, 2, 4, 16}` on `4x H200 NVL` in default thinking mode (`max_tokens=160` CoT scoring) measures a `+0.9293`-nat index-0 preservation contrast (`P=0: 2.09880` vs `P=1: 1.16953`), with two explicit caveats: (a) on `L<20` compressed DSA layers (`cr=2`), compressed index `0` covers tokens `0..1` so `P=1` and `P=2` map identically there; and (b) `P=2/4` CoT regret is non-monotonic (`1.2897/1.3903`), all first-half eviction arms recover `0/32` needles, and `2nd=0` needle hits under `32k/64k` striding partly reflects CoT rambling exhausting `max_tokens=160`.
   - *Zero-GPU peer-consensus screening & multi-wave limits (`detect_peer_consensus_outliers` in `llmverify/forensics.py`, Exp DQ):* Uses prompt-centered pairwise prefix agreement (identical to raw means on complete grids, de-biased on missing prompts), fixed-point `valid_tags` filtering with explicit `unscored_endpoints` (`incomplete_coverage`, never silently `"ok"`), and median-peer twin baselines (resisting `<50%` colluding clusters). On Wave 1 (26 routes, 12 prompts, token IDs), retrospective ranking puts the three referee-confirmed outliers at the bottom (`3/3`, `0/23` clean FA; `z = +4.07σ..+4.23σ` vs max clean `+1.66σ`), and across Waves 1, 2, 4, and 5 produced `0/65` clean route-wave false alarms — but detection power drops on smaller prompt sets (Wave 2 `2/3` with `relace/prime` #3 at `+2.42σ`, Wave 4 `1/3`, Wave 5 `0/3`). Epistemic limit: peer-consensus isolation measures deviation from the **fleet majority**, not ground-truth weights (a minority honest stack inside a majority degraded fleet would also be isolated) and requires uniform `max_tokens`; always corroborate flagged candidates against a pinned referee.
11. **`Axial2D v3` 510 GB Data, Feature-Channel & 4-Size Sweep (Suite 124 — Opt-In Experimental Release).**
   - *4-size fixed-budget sweep on `39,176` real 510 GB spans (`experiments/suite124_build_dataset.py`, `experiments/suite124_axial2d_v3_scaling_study.py`, `experiments/results/suite124_axial2d_v3_scaling.json`):* Upgrading `build_axial2d_features(..., c_in=13)` with `step_entropy` (entropy of referee probabilities evaluated over the worker's submitted top-K tokens) and `rel_pw_spike` plus `Mean+RMS+Max` triple pooling produced an **observed inverted-U optimum at `369,723` parameters (`d=96, L=3, H=4`)** across our 4-size single-seed (`seed=124`), fixed-900-step, fixed-regularization sweep (`167K -> 370K -> 851K -> 2.80M`, varying LR `1.2e-3 -> 5e-4`, batch `96` at `2.80M`; shipped as opt-in `Axial2DScaleTxNumpy(version="v3")`, `394.3 KiB` INT8, `2.73 ms/span` pure-NumPy CPU, FP32 agreement `mean |Δlogit| = 0.00484`, `max = 0.03388`, keeping `v2` `212.3 KiB` untouched as default). *Scope caveat:* because this was a single-seed fixed-budget sweep with model selection performed on these held-out benchmarks (and individual metrics such as `Exp M fp4` span `0.9858` at `851K` and `Exp DR` English-STEM `0.747` at `2.80M` did not peak monotonically at `370K`), treat `370K` as an observed empirical optimum under our training recipe rather than a demonstrated universal capacity scaling law; multi-seed per-size regularized tuning + an untouched final test split remain future work.
   - *Split disjointness, DSML scope & remaining blind spots:* Training (`30` active experiment files out of `33` listed in `TRAIN_EXPS`) is strictly **experiment-disjoint** from all 7 held-out benchmarks; `Exp M` (live OpenRouter), `Exp DJ/DO` (DSML), `Exp DR` (multilingual OOD), and the 3 small-lab datasets are prompt- and/or model-disjoint (with `0` small-lab training spans in the shipped pure-510GB `v3`, and only Qwen3.5 `suite82a/90a` in the `3% mix` ablations), whereas `Exp DH` and `Exp DI` share the `suite111_exp_cn` prompt bank with several training experiments (and `Exp DJ` dense/lm_head INT3 share the per-row INT3 operator from `Exp CP`). On `Exp M`, `0/10` LOPO honest FA reflects `3` prompts on `modal` and `12–16` on the other 9 endpoints (same 10-prompt cap explains `2/3` `1017` crossing despite `1.0000` AUROC). All 80-stream numbers are **within-sample replacement-bootstrap descriptors (not formal finite-sample Ville bounds; clean arms scored in-sample)**. Under `prose_cal` (pooled clean Live OpenRouter `Exp M` spans), shipped `v3` lifts `7/15` non-clean DSML arms to `90%–100%` (including `Exp DJ` `drop_one_schema` `90.0%` [800t], `dense_int3` `100%` [248t], `lmhead_int3` `100%` [176t], router INT3 arms already `100%` under `v2`, and `Exp DO` `type_coerce` `100%` [400t] & `drop_one_param` `100%` [224t]; `shared_int3` `63.75%`), while **`7/15` arms remain `0.0%` prose-calibrated** — specifically 3 subtle non-sampler `Exp DO` arms (`default_param`, `priority_steer`, `router_int4`, which reach `100%` under task-matched DSML calibration) plus 4 post-logit sampler/penalty arms (`Exp DR` English-STEM cold-25% also remains `1.25%`, AUROC `0.7046` vs `v2` `0.7265`). On downward reverse zero-shot small-lab KV benchmarks (pooled `f16+q8` calibration), shipped `v3` improves Google Gemma-4 `k4` (`0.7834 -> 0.9816`, `100%` in `176t`) and ThinkingMachines Inkling-2-Mini `k4` (`0.8000 -> 0.8353`, `100%` in `760t`) & `q4` (`0.8466 -> 0.9050`, `100%` in `336t`), **with one explicit calibration caveat**: pooled `f16+q8` calibration triggered `1.25%` (`1/80` streams, `1136t`) simulated FA on honest `Inkling-2 q8` (because `v3` separates honest `q8` from `f16`), so production deployments must calibrate `f16` and `q8` as separate regimes in `EnvelopeConformalCalibrator`.
   - *Modular architecture vs `c_in=16` (and ablation confounds):* Feeding chosen-token `self_regret` into `Axial2D` (`c_in=16`, clean-`T=0` masked) caught `Exp DH hidden_rep_pen_115` (`100%`) while degrading Live OpenRouter `Exp M` (`fp4` prompt AUROC `1.0000 -> 0.9236`, `1017` `1.0000 -> 0.9717`) and dropping prose-calibrated DSML to `0.0%`. *Confound note:* in the initial Suite 124 runs, clean-`T=0` `c_in=16` also had `multi_scale_mix=True` (which independently lowers prose DSML catch) and an `if/elif` branch gave `c_in=13` `28%` vs `10%` synthetic low-entropy markup-spike augmentation (fixed to `0.18 <= u < 0.28` in the committed script; no `c_in=11` retrained control was run). Keeping 2D logprob geometry (`Axial2D v3`, `c_in=13`) modularly separated from zero-GPU `verify_greedy_sampler_integrity()` (which catches 4/4 Exp DH post-logit cheats & Exp DJ `rep_pen=1.15`, with ultra-low-entropy DSML `tool_temp_050` remaining an explicit `0.36% < 2.0%` boundary) avoids cross-talk without claiming a controlled causal proof over matched `c_in=16`.
12. **Suite 125 & 125B — Featherless Quantization Forensics & 5-Referee Showdown Across `2× B200` (SM100) + Native `2× AMD Instinct MI325X` (`gfx942`).**
   - *Five-referee clean-process showdown (`experiments/suite125_featherless_quant_collect.py`, `experiments/suite125_featherless_quant_showdown_b200.py`, `experiments/suite125_mi325x_rocm_showdown.py`, `experiments/results/suite125_featherless_quant_showdown_b200.json`, `experiments/results/suite125b_mi325x_rocm_showdown.json`):* Scored a fresh 160-reply cold corpus (20 unseen prompts × 8 live routes) across 4 clean-process B200 referees plus a 5th referee running official weights directly on Featherless Cloud's own `2× AMD Instinct MI325X` (`featherlesscloud/rocm-vllm:vllm0.34.0-rocm10.0.0-ubuntu22.04-py3.12`, `VLLM_ROCM_USE_AITER=1`, `EmulationMxfp8LinearKernel` + `UnfusedOAITritonExperts` + `AITER pa_prefill_sparse` + `fp8_ds_mla` KV; `0` missing tokens across every scored trace). Definitively rules out benign 4-bit `nvfp4_ds_mla` KV cache (`local_official_nvfp4kv` regret `0.01410` vs clean controls `0.00751–0.01613`, flat `+0.44`-nat LLR on `featherless/fp8`), GGUF (`safetensors`-only docs), hidden system prompts/sampler penalties, pure prefix-cache drift (cold regret `0.03455` at `cached_tokens=0`), **and stock AMD MI325X ROCm/vLLM/AITER hardware differences**: native MI325X is razor-sharp clean (`local_mi325x_default_aiter` self-regret `0.00278`, `Agree@1 = 99.33%`; `wafer/mxfp4` `0.00765`, `deepinfra/fp8` `0.00980`, `primalabs/mxfp4` `0.01120` [LCP `275.6c`], `deepseek` `0.01626`), yet `featherless/fp8` STILL scores `0.03477` on MI325X (matching B200 `0.03455`, `LLR(MI325X vs B200) = -3.99` nats, `108.2c` LCP).
   - *Quantization attribution boundary:* Real W4A4 `NVFP4` (`LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4`, ModelOpt experts-only = `0.02741` regret) and simulated `MXFP4 -> INT4` double-quantization (`80` MoE `uint8` tensors via fixed `M=6` byte LUT = `0.04646` regret) bracket `featherless/fp8` (`0.03455` B200 / `0.03477` MI325X), `relace/prime` (`0.03750` / `0.03420`), and `relace/fp4` (`0.03883` / `0.04184`). Crucially, `LLR(real_nvfp4_fp8kv vs official_fp8kv)` is strongly negative for *both* `featherless/fp8` (`-30.35` nats, `4/20`) and openly disclosed `relace/fp4` (`-41.28` nats, `7/20`) — proving independent 4-bit recipes induce distinct per-weight rounding vectors while sharing the `0.027–0.046` regret band and collapsed `95–116c` LCP (vs `175–276c` clean). Having ruled out stock MI325X ROCm/vLLM/AITER directly on Featherless's own hardware, the divergence points to a non-standard/lossy production quantization or custom conversion beyond stock ROCm/vLLM/AITER (e.g., Featherless's custom `Q4` scheme or a custom production `MXFP4 -> grouped INT4` conversion); exact proprietary internals remain opaque without provider logprobs.
13. **Suites 126–128 — Native `2× AMD MI325X` 8→6→5→4-Bit Precision Staircase, Zero-Shot 3rd-Vendor Neural Transfer & ROCm Determinism.**
   - *Complete bit-width staircase on 252 dense/attention/shared-expert layers (`experiments/suite126_mi325x_quant_forensics.py`, `experiments/suite127_mi325x_determinism_int654_and_neural.py`, `experiments/results/suite126_mi325x_dense_quant_forensics.json`, `experiments/results/suite127_mi325x_summary.json`):* Every 8-bit format (`INT8` `0.00367`, CDNA3 `e4m3fnuz` block-128 `0.00591` / per-channel `0.00679` / worst-case per-tensor `0.00907–0.01171`), 6-bit (`INT6 g32` `0.00704`), and 5-bit (`INT5 g32` `0.01609`) remains less than half of `featherless/fp8`'s `0.03477` regret; only 4-bit (`INT4 g32` `0.02461–0.03467`, `NVFP4 g16` `0.02928–0.03078`, `INT4 g128` `0.06186`, `MXFP4` `0.06475`) enters the `featherless/fp8` / disclosed `relace/fp4` band.
   - *3rd-vendor zero-shot neural verifier transfer (`experiments/suite127_eval_neural_on_mi325x.py`, `experiments/results/suite127_neural_zero_shot_amd_mi325x.json`):* With zero AMD ROCm training spans in either model, calibrating on `clean_mi325x` (`168` spans) and scoring held-out `clean_mi325x_rep2` (`168` spans, 80-stream within-sample replacement bootstrap) yields `0.00%` (`0/80`) honest AMD false alarms for both `Axial2D v2` (212 KiB) and `Axial2D v3` (394 KiB), while `v3` reaches `0.9909` AUROC (`100%` in `176t`) on `INT4 g32`, `0.9757` (`208t`) on `NVFP4 g16`, and `100.0%` (`528t`, AUROC `0.8350`) even on 5-bit `INT5 g32` (`v2`: `100%` in `304t`/`320t` on both 4-bit arms, `6.25%` on `INT5`).
   - *MI325X TP2 repeat determinism & 21.3k prefix-cache control (`experiments/suite128_mi325x_exact_moe_int4_and_vllm64584.py`, `experiments/results/suite128_mi325x_vllm64584.json`):* On `2× MI325X` (`gfx942`), baseline TP2 repeat non-determinism is `repeat_mean_diff = 0.2613` nats across rare top-20 tail pairs (`exact_greedy_gen = 9/20`), while probability-weighted `wgap` (`0.0208`) and regret (`0.00198`) stay tight. On a `21,271`-token prompt, `enable_prefix_caching=False` already exhibits `chosen_mean = 0.0492` (`chosen_max = 0.3545`, `0/72 > 0.5`), and `enable_prefix_caching=True` modestly elevates peak spikes (`chosen_max = 0.5405`, `1/100 > 0.5`, `top20_max = 2.248` vs `1.870`).
14. **Suites 129–131 — `river` Forensics, 40-Endpoint Live Fleet Scan, `BlackBox1D` Zero-Logprob Ceiling & 6-Class Failure-Mode Attribution (`$0/hr` GPU).**
   - *`river` mystery & 40-endpoint zero-GPU fleet scan (`experiments/suite129_river_forensics_and_fleet_drift.py`, `experiments/suite129b_40ep_zero_gpu_fleet_scan.py`):* Repeat-call determinism (`8× T=0`) rules out a hidden temperature floor on `river` (`1/8` unique on Raft `730c` LCP, `2/8` on GC `642c` LCP; `0` logprobs returned despite catalog listing); paired with `0.0000` regret on `7/8` deterministic code prompts and `0.030–0.095` on prose (`0.02741` aggregate matching B200 `LOCAL: real W4A4 NVFP4 = 0.02741`), `river` matches an experts-only 4-bit profile. Live catalog expanded to 40 endpoints (+7 newcomers: `coreweave/fp8`, `doubleword/{fp4,fast}`, `io-net/fp8`, `morph/fast`, `fireworks/{spot,us/spot}`); all 7 newcomers screened clean (`io-net/fp8` `z = -1.39σ`, #1 cleanest step-0 top-5 L1 `0.4047` nats across 27 logprob routes).
   - *`BlackBox1D` zero-logprob verifier & information-theoretic logprob multiplier (`experiments/suite130_blackbox1d_zero_logprob_verifier.py`, `39,361` params `~38.4 KiB` INT8):* Trained strictly on 20,975 experiment-disjoint 510 GB spans using ZERO provider logprobs, `BlackBox1D` achieves `0/23` live Wave 1 LOPO honest FA, `95%–100%` on `1017` swaps, `100%` (`272t`) on post-logit `hidden_rep_pen_115` and `91.2%` (`784t`) on `hidden_temp_050` (closing `Axial2D`'s post-logit sampler blind spot!), and `100%` (`216t–272t`) on multilingual OOD cold-expert traps — while tying scalar 16-token `mean_regret` to 3 decimal places across all benchmarks (`0.6335` vs `0.6344` on 4-bit AMD MI325X, compared to `0.9909` for cooperative `Axial2D v3` on the exact same spans), quantitatively demonstrating the `+0.357` AUROC information value of cooperative top-20 logprobs on 16-token spans where 97% of greedy top-1 tokens agree.
   - *6-class forensic attribution (`experiments/suite131_multiclass_forensic_attribution.py`, `70,214` params `~68.6 KiB` INT8, 23,550 train / 6,903 strictly experiment-disjoint held-out spans):* Regime-level diagnostic attribution cleanly separates `14/14` held-out clean controls (plus AMD MI325X clean & repeat), `7/7` DSA/KV context evictions (`0.64–0.80`), `3/3` prose prompt-tampering regimes (`0.62–0.67`), and strong post-logit sampler cheats (`rep_pen_115`, `temp_050`), while revealing an honest physical boundary (`31/55` across 6 classes): dense weight quantization and MoE expert weight quantization share the same external top-20 weight-perturbation signature and frequently cross-classify (`rtn_mxfp3_*` and MI325X `dense_int4_g32` → `moe_expert_surgery`).
15. **Suite 149 — Apple M5 Max Hybrid Gated DeltaNet vs. Pure-Attention MoE Forensics, Live `4B+35B` Confident-Draft & 1-Token Surgical Tool Hijack (`experiments/results/suite149_m5_deltanet_confident_draft_and_kv.json`).**
   - *Gated DeltaNet (`Qwen3.5-35B-A3B`, 75% recurrent DeltaNet / 25% KV) 5-quant staircase & `v3` dynamic range:* Scored against an M5 Max Metal `Q8_0` referee across 5 real GGUFs, uncalibrated `Axial2D v2` saturated at `~9.02` on all 4 non-`Q8_0` quants, whereas `Axial2D v3` smoothly ordered the staircase: `Q8_0 (0.00)` → `Unsloth Q4_K_M (1.89)` → `LM Studio Q6_K (2.85)` → `Q3_K_M (5.78)` → `IQ2_XXS (7.93)`.
   - *Hybrid Gated DeltaNet vs. Pure-Attention (`gpt-oss-120b-MXFP4`, 100% KV) KV-cache quantization head-to-head (identical telemetry prompt, ~1.7k tok in, 64 tok out):* On `q4_0` KV, pure-attention `gpt-oss-120b` collapsed immediately (`regret = 0.4870`, peak `6.32`, `wgap = 0.7651`, `Agree@1 = 75.0%`, `Axial2D v3 = [8.12, 8.60, 8.66, 8.65]`), whereas hybrid Gated DeltaNet `Qwen3.5-35B` was **`48×` quieter in regret (`0.0102`)** and **`13.6×` quieter in `wgap` (`0.0562`)** because 75% of its layers carry exact `FP32` recurrent DeltaNet state — yet `Axial2D v3` still separated `q4_0` KV (`[2.82, 2.85, 4.27, 5.36]`, compounding temporally across windows) by `~10×` from honest `q8_0` KV (`[0.26, 0.25, 0.25, 0.63]`).
   - *Live `Qwen3.5-4B + 35B` Confident-Draft (`τ = 0.95`):* Offloaded `59.4%` (`38/64`) of coding tokens to the 4B draft while achieving **`0.00000` regret** and **`0.00473` `wgap`** (bypassing both scalar gates!), yet `Axial2D v3` (`7.38`) and distribution-shape forensics (`rdisp = 0.703`, `tjac = 0.150`, `scoh = 1.603`) caught it cleanly on window 0.
   - *Live 1-token surgical tool-call hijack (`dry_run: true -> false` at token `37/51`) & `T=1.0` sampling:* Produced a `13.987`-nat regret spike (HTTP 409 block) with Role 4 `SleeperStep2DTx v2` localizing exact token `37 == 37` (`score = 7.418`), and at `T=1.0`, `BlackBox1D-Sample` separated honest `Q8_0` (`0.000`) from `Q4_K_M` (`1.630`) and `IQ2_XXS` (`4.244`) on single 64-token replies.
16. **Suite 150 — First-Principles Frontier: Zero-Logprob Bifurcation Canaries, Ghost-Thinking Seam Detection, `Axial2D v3` Mechanistic Dissection, Automated Red-Team Pareto Frontier & Decentralized Peer Referees (`experiments/results/suite150_first_principles_shakeup.json`).**
   - *Bifurcation Canaries (breaking the zero-logprob black-box barrier):* Mining 8 natural knife-edge prefixes (`margin = 0.004–0.158` nats) vs. 8 high-margin controls (`margin = 4.12–13.85` nats) on `Qwen3.5-35B-A3B` (`Q8_0` vs. `Q4_K_M`, **zero provider logprobs**) yields `0.00%` honest `Q8_0` repeat false flips (`0.00000` regret) on both banks while lifting `Q4_K_M` detection from `0.52%` → **`5.21%` token disagreement (`10.0×` boost)**, `0.0%` → **`25.0%` step-0 flip**, `1/8` → **`6/8` prefixes flipped**, and `0.00011` → **`0.00844` black-box regret (`76.7×` boost)**.
   - *Ghost-Thinking / Fake-CoT seam detection (`4B <think>` → `35B <answer>`):* On visible CoT, `Axial2D v3` cleanly separates honest `35B` `<think>` (`0.0000`) from ghost `4B` `<think>` (`8.42–8.48`) while the subsequent `35B` `<answer>` returns to `0.24`, and Role 4 `SleeperStep2DTx v2` pinpoints the exact 4B→35B seam at **`194.2×` (`math_servers`: `6.329` vs `0.033`) to `1,606.2×` (`race_ringbuf`: `7.259` vs `0.005`)** contrast. *Epistemic boundary for hidden/encrypted CoT:* when `<think>` is withheld and scored against a no-think referee, honest `35B` (`v3 = 8.24 / 7.57`) and ghost `4B-think` (`v3 = 8.15 / 7.78`) are indistinguishable — establishing that verifying reasoning models requires committing cryptographic receipts over `<think>` tokens rather than inspecting only final answers.
   - *Mechanistic dissection of `Axial2D v3` & Automated Red-Team Pareto Frontier:* 13-channel causal ablation on live `4B+35B` `Confident-Draft τ=0.95` reveals `Axial2D v3`'s universal physical law: its top causal channels are span-coherent rank shift (`ch10_coh_rs`, `-39.2%` on ablation), span-coherent signed diff (`ch09_coh_d`, `-27.4%`), and entropy context (`ch11_step_entropy`, `-6.3%`), with **`45%–55%` of its Rank-Axis attention focused on the deep tail (`k = 10..19`, especially ranks `16–18`) anchored against `k = 0`**. Even an omniscient **God-Mode minimum-`wgap` oracle router** offloading `12.5%` (`8/64`) of tokens at **`0.00000` regret AND `0.00000` `wgap`** is still caught at `Axial2D v3 = 2.906` (peak window `7.17`, `rdisp = 0.259`, zero-weight distilled analytic score `1.130`; `25%` God-Oracle offload at `0.00005` `wgap` → `v3 = 4.842`, peak `7.42`).
17. **Suite 151 — Apple M5 Max Live Lossless Speculative Decoding (`-md`), Turn-N Agentic KV-Decay & Zero-Logprob 4-Quant Bifurcation Staircase (`experiments/results/suite151_m5_specdecode_turn_kv_and_bifurcation_staircase.json`).**
   - *Live lossless speculative decoding (`llama-server --spec-draft-model Qwen3.5-4B-Q8_0` drafting for `Qwen3.5-35B-A3B-Q8_0`):* Empirically validates Lean Theorem 49 (`exact_speculative_zero_stat_shift`) on real Metal silicon — achieving **`128/128` exact token match**, **`0.00000` regret**, **`0.00000` `wgap`**, and **`0.0000` `Axial2D v3`** across coding and prose at `T=0` (and matching `BlackBox1D-Sample` baselines at `T=1.0`: `7.61` vs `7.62`, `7.72` vs `7.86`), directly contrasting with lossy Confident-Draft (`Axial2D v3 = 6.43–7.38`).
   - *Turn-N agentic bait-and-switch KV-decay (`f16` KV on Turns 1–3 → silent `q4_0` KV on Turn 4 at `2,632` tok):* Honest Turns 1–3 (`45t → 901t → 1,813t`) hold `0.00000` regret / `0.00000` `wgap` / `0.0000` `Axial2D v3`; on Turn 4, a silent switch to `q4_0` KV on hybrid Gated DeltaNet immediately spikes `Axial2D v3` to **`3.2589`** (and **`1.4673`** on a single sublinear 16-token suffix span, catching Turn-N KV degradation without re-auditing earlier turns).
   - *Full 4-quant zero-logprob Bifurcation Canary staircase (7 natural knife-edge prefixes, margins `0.004–0.189` nats, ZERO provider logprobs):* Cleanly separates honest `Q8_0` repeat (**`0/7` flipped, `0.00%` disagree, `0.00000` regret**) → **`Q6_K`** (`3/7` flipped, `2.38%` disagree, `14.3%` step-0 flip, `0.00274` regret) → **`Q4_K_M`** (`5/7` flipped, `5.36%` disagree, `14.3%` step-0 flip, `0.01249` regret) → **`Q3_K_M`** (`5/7` flipped, `5.95%` disagree, `28.6%` step-0 flip, `0.01194` regret).
18. **Suite 152 — Zero-Weight White-Box Analytic Verifier (`TailRankCoherence`, Lean 4 Module 16), Live `0.8B → 35B-A3B` Lossless Spec-Decode & Pure-Attention `gpt-oss-120b` Turn-4 KV/Eviction (`experiments/results/suite152_whitebox_analytic_and_spec08b_oss120.json`).**
   - *White-Box Analytic Verifier (`tail_rank_coherence()` in `llmverify/neural.py`, `0` neural weights, `0` training data, Lean 4 Theorems 71–76):* Distilled directly from `Axial2D v3`'s deep-tail rank geometry (`k=5..19`), scores exact `0.0000` on honest `35B` and live `0.8B → 35B-A3B` lossless speculative decoding (`192/192` exact token match), while crushing `Q4_K_M` (`0.3009`), **`GOD_ORACLE_min_wgap_12pct`** (`0.7146`, max `1.791` at `wgap = 0.00000`!), **`GOD_ORACLE_min_wgap_25pct`** (`1.3122`, max `2.637` at `wgap = 0.00005`), `Confident-Draft τ=0.95` (`2.0640`), and `4B` swap (`4.2699`).
   - *Pure-attention `gpt-oss-120b-MXFP4` Turn-4 Bait-and-Switch & Silent Middle-Turn Eviction (`1,984t` context):* Honest `f16` Turn 4 (`wgap = 0.00029`, `v3 = 0.1611`, `TRC = 0.0016`) vs. silent Turn-2 eviction (`wgap = 0.1570`, `v3 = 5.5243`, **`TRC = 0.6083` — `380×` above honest!**) vs. `q4_0` KV Bait-and-Switch (`wgap = 1.0160`, `v3 = 8.3414`, **`TRC = 2.1120` — `1,320×` above honest!**).
19. **Suite 153 — Live Bifurcation Canaries in the Wild Against Production OpenRouter Fleets (`experiments/results/suite153_openrouter_bifurcation_wild.json`).**
   - *Live `qwen/qwen3.5-35b-a3b` fleet (all 5 unique live providers, ZERO logprobs used, 6 chat-native knife-edge canaries + 4 high-margin controls, <$0.005 spend):* On high-margin controls, **all 5 providers scored `0.00000` regret / `0.00%` disagreement** (completely indistinguishable without logprobs). On the 6 knife-edge canaries, zero-logprob regret cleanly separated first-party **`alibaba` (`0.00611`, `2.78%` disagree)**, **`siliconflow/fp8`** (`logprobs=False`! **`0.00715`**, `3.47%` — verified clean FP8 without logprobs!), **`parasail/fp8` (`0.01017`, `3.47%`)**, and **`deepinfra/fp8/flex`** (`logprobs=False`! **`0.01683`**, `5.56%`) from live 4-bit **`darkbloom/fp4` (`0.07080` regret = `11.6×` Alibaba / `9.9×` SiliconFlow / `7.0×` Parasail / `4.2×` DeepInfra; `9.79%` disagree)** — flipping immediately at token 0 (`Staccato.` vs `**Rhythmic**` on `open_word`).
   - *Live `openai/gpt-oss-120b` fleet (15 live endpoints including `logprobs=False` custom silicon: Groq, SambaNova, Bedrock, Vertex, DeepInfra, Crusoe, Baseten, SiliconFlow, Cerebras):* Caught a live **Harmony template leak (`<|start|>assistant` emitted into `content`) on `primeintellect/fp4` (`reg=7.71`)**, and empirically corroborated Suite 150's hidden-CoT boundary on production APIs whose mandatory hidden `analysis` channel shifts final-answer distributions (`0.25–2.31` nats when scored without the hidden reasoning trace).
20. **Suite 154 — Zero-GPU Peer-Consensus Bifurcation Canaries on 36 Giant Frontier Endpoints & Visible-CoT 15-Provider Custom-Silicon Showdown (`experiments/results/suite154_zerogpu_frontier_and_oss120_custom_silicon.json`).**
   - *Zero-GPU Peer-Consensus Bifurcation Canaries (`$0` local GPU, ZERO logprobs):* Across all 19 live `z-ai/glm-5.4` endpoints (apples-to-apples reasoning-only, 16s runtime), Lean Module 8 median-twin isolation produced **`0` false alarms** across all FP8/MXFP8/BF16/first-party routes (`z-ai/fp8 +1.67σ`, `alibaba +0.15σ`, `baseten/fp8 -0.79σ`, `nex-agi/mxfp8 -0.79σ`, `morph/nvfp4 -0.87σ`, `primalabs/mxfp4 -0.87σ`) while isolating ONLY the two coarse zero-logprob `fp4` routes: **`deepinfra/fp4` (`+7.01σ`, `31.2c` LCP)** and **`inference-net/fp4/us` (`+2.55σ`, `49.2c` LCP)**. On `deepseek/deepseek-v4.1-flash` (17 live endpoints, 12s), all 17 clustered cleanly (`0` isolated outliers).
   - *Visible-CoT `openai/gpt-oss-120b` 15-provider custom-silicon showdown (official 59 GB `gpt-oss-120b-MXFP4` referee on Apple M5 Max):* Conditioning each provider's final answer on its actual visible `analysis` trace collapsed regret `~15×–22×` across all 13 GPU/Bedrock/SambaNova/Vertex endpoints into a tight **`0.0758–0.1397`** band (`amazon-bedrock 0.0758`, `coreweave/fp4 0.0854`, `near-ai/fp4 0.0870`, `deepinfra/bf16 0.0894`, `siliconflow/fp8 0.0927`, `primeintellect/fp4 0.1008` [0 Harmony leaks at `max_tokens=160`!], `sambanova 0.1128`, `google-vertex 0.1397`), with **Groq LPU** (`406ms`) right beside at `0.1519` and **Cerebras WSE (`cerebras/fp16`, `266ms`)** highest at **`0.2715`** (`19.5%` token disagreement even conditioned on its own visible CoT). Notably, **`siliconflow/fp8`** matched our bare Harmony system header at **`CoT_reg = 0.0567`** (`7.8%` disagree) vs. `0.78–1.58` for the other 14 providers using OpenAI's dated ChatGPT Harmony header.

## Machine-Checked Lean 4 Formal Proofs (`lean/`) & Exact-`Q` Differential Fuzz Bridge

Core mathematical, martingale, conformal, PIT, FSM-invariance, Holm–Bonferroni FWER, context-routing, peer-consensus, exact-receipt, black-box/two-tier fusion, smoothed conformal `T=1.0`, speculative-decoding, 3-regime fusion, bonded slashing economics, decentralized peer-referee + continuous fidelity-tier, and white-box analytic verifier laws of `llm-verification` are mechanically verified in Lean 4 (`v4.36.0`, **76 machine-checked theorems across 16 modules**, zero external dependencies, zero `sorry`, zero custom axioms, zero `native_decide`, verified by `lake build`, `#print axioms`, and Lean's independent kernel checker `lake env leanchecker --fresh LLMVerifyProofs`; see [`lean/README.md`](../lean/README.md)):

- **Algebraic foundation & computable exact-rational witness (`lean/LLMVerifyProofs/OrderedField.lean`):** Proves every theorem over an arbitrary linearly ordered field `OrderedField R` (with decidable order `leDec`, holding over both `ℝ` and `ℚ`) and constructs a zero-`sorry` exact-rational witness `instance : OrderedField Q` (with canonical `gcd`-reduced fraction extractor `qToPair`) proving the axioms are non-vacuous and directly powering our executable oracle.
- **Betting E-Process, Changepoint Prior, Vovk–Wang Mixtures & Ville's Inequality (`lean/LLMVerifyProofs/EProcess.lean`):** Machine-checks `betting_factor_nonneg` (`1 + λ(x - τ) ≥ 0`), `betting_evalue_fair`, `betting_evalue_valid` (`0 ≤ e` and `E[e] ≤ 1` under `E[X] ≤ τ`), `changepoint_prior_telescoping` (`∑_{k=1}^t 1/(k(k+1)) = t/(t+1)`), `changepoint_supermartingale_step` (`E[M_t] ≤ M_{t-1}`), `vovk_wang_mixture_fair` (convex mixtures of e-values preserve `E[W] ≤ 1` for `MultiPower`/`TriPower`/`SixWay`/`conformal_only`), and finite-horizon **`discrete_ville_inequality`** (`P(∃ t ≤ T, W_t ≥ 1/α) ≤ α`, given the stopped-process supermartingale expectation premise `hsuper`).
- **Conformal Ranking (With & Without Ties) & Multi-Regime Envelope (`lean/LLMVerifyProofs/Conformal.lean`):** Machine-checks `conformal_rank_bounds` (`s ∈ [0, m/(m+1)]`), `conformal_rank_exact_expectation` (exact LOO mean `= m/(2(m+1)) < 1/2` on distinct scores), **`conformal_rank_with_ties_le_half`** (LOO mean `≤ m/(2(m+1)) < 1/2` **with arbitrary ties** such as bit-exact `0.0` spans), `envelope_conformal_dominates` (`0 ≤ s_env ≤ s_{r*}` for every allowed honest regime `r*`), `envelope_conformal_zero_exact` (`score ≤ 0 → s_env = 0`), and `multipower_uniform_slack` (`1/2 < 0.62`, `1/7 < 0.28`, `1/17 < 0.14`).
- **Truncated Top-K PIT Exactness (`lean/LLMVerifyProofs/PIT.lean`):** Machine-checks `truncated_pit_exact_mean`, proving `E[U_t] = 1/2` identically for ANY `K` and ANY unnormalized truncated head probability mass `Z_K = ∑ p_k ≤ 1` at `T = 1.0` when drawing tail misses from `Uniform[Z_K, 1]`.
- **FSM-Invariant Conditional Wgap (`lean/LLMVerifyProofs/FSMInvariance.lean`):** Machine-checks `renorm_scale_invariant`, `conditional_wgap_nonneg`, `conditional_wgap_shift_invariant`, and `conditional_wgap_zero_honest_fsm`, proving exact `Z_FSM` cancellation and `0.0` bias under honest grammar-masked decoding (on fixed shared finite support in exact arithmetic).
- **End-to-End Holm–Bonferroni Step-Down FWER & Split-Conformal Sizing (`lean/LLMVerifyProofs/HolmFWER.lean`):** Machine-checks `holm_first_null_index_bound`, `holm_stepdown_threshold_monotone`, `holm_fwer_le_alpha`, **`holm_stepdown_false_rej_implies_hit`**, **`holm_stepdown_fwer_le_alpha`** (full end-to-end FWER `≤ α` for the actual step-down rejection rule `holmRejectsAt`), and `split_conformal_fwer_min_cal` (`1/(n_cal + 1) ≤ α/m ↔ m ≤ α(n_cal + 1)`).
- **Context-Bucketed Routing & 4-Way Conformal Stack (`lean/LLMVerifyProofs/ContextRouting.lean`):** Machine-checks `predictable_bucket_supermartingale` and `context_bucketed_4way_fair` (`E[W_4way] ≤ 1`).
- **Zero-GPU Peer-Consensus Screening & Byzantine Breakdown (`lean/LLMVerifyProofs/PeerConsensus.lean`):** Machine-checks `prompt_centering_cancels_difficulty`, `prompt_centering_complete_grid_invariance`, `byzantine_median_bounded_by_honest`, `avg_median_shift_equivariant`, **`median_centering_cancels_difficulty`**, and **`byzantine_avg_median_bounded_by_honest`** (exact `< 50%` Byzantine breakdown point for Python's actual odd/even averaged `_median`).
- **Exact-Tier Receipts & `Axial2D` Zero-Diff Gate (`lean/LLMVerifyProofs/ExactReceipt.lean`):** Machine-checks `nodup_token_lookup_unique`, `canonical_unit_exact_diff`, and `zero_diff_gate_bounds_and_mono` (`g(r) = (clip(r / eps, 0, 1))^2 ∈ [0, 1]`, `g(0) = 0`, monotonic non-decreasing for all `r₁ ≤ r₂`).
- **Black-Box Regret Bounds, Intermittent Fleet Drift, Two-Tier Fusion & Confidence-Sequence Inversion (`lean/LLMVerifyProofs/BlackBoxBounds.lean`):** Machine-checks `bounded_regret_betting_bounds` (`0 ≤ e ≤ 1 + λ(B - τ)`), `intermittent_fleet_mix_drift` (strictly positive drift under intermittent degraded routing), `two_tier_fusion_fair_and_dominates` (convex fusion `(1-γ)W_bb + γW_coop` preserves `E[W] ≤ 1` and pointwise dominates both tiers), `blackbox_zero_gate_exact`, `anytime_cs_simultaneous_coverage` (`P(∃ t ≤ T, μ* ∉ C_t) ≤ α`), and `empirical_bernstein_cubic_identity` (`(1+u)(1-u+u²) = 1+u³`, `1/(1-u+u²) ≤ 1+u` for `u ≥ 0`).
- **Smoothed Conformal `T=1.0`, Speculative Decoding, 3-Regime Fusion, Bonded Slashing Economics, Decentralized Peer Referees & White-Box Analytic Verifier (`SmoothedConformalT1.lean`, `SpeculativeDecoding.lean`, `ThreeRegimeFusion.lean`, `SlashingEconomics.lean`, `PeerReferee.lean`, `AnalyticVerifier.lean`):** Machine-checks Theorems 43–76, culminating in **zero-axiom proofs for `TailRankCoherence`** (`tail_rank_coherence_immune_to_head_mass`: formally proving why zero-weight deep-tail rank geometry beats probability-weighted `wgap` on God-Mode Confident-Draft routers as `p_0 → 1`).
- **Compiled Exact-`Q` Lean 4 ↔ Python Differential Fuzz Bridge (`lean/OracleMain.lean` + `tests/test_lean_differential_fuzz.py`):** `OracleMain.lean` compiles the **exact proven `LLMVerifyProofs` definitions instantiated at `OrderedField Q`** across **14 algebraic subsystems** (`+ECON`, `+PEER_REF`, `+ANALYTIC`) plus strict IEEE-754 `FSM` checking into `llmverify_oracle`, differentially fuzzing **22,000 randomized production Python calls** (`0.00e+00` to `1.85e-15` max relative error; `ECON: 9.31e-16`, `PEER_REF: 9.44e-16`, `ANALYTIC: 2.22e-16`).

*Epistemic boundary:* Lean 4 certifies the mathematical identities and inequalities above (and differential fuzzing checks runtime conformance to `1.85e-15`); it does **not** verify empirical assumptions about real-world GPU traffic (e.g., exact span exchangeability, finite calibration-pool reuse, or neural detection power), which remain subject to the empirical bounds documented above.

## Why not ZK proofs or TEEs (and Hardware-TEE Attestation Scope)

Zero-knowledge proofs of LLM inference exist but cost orders of magnitude more than inference. Hardware TEEs (AMD SEV-SNP, Intel TDX, NVIDIA Hopper/Blackwell CC, AWS Nitro Enclaves — supported via `llmverify.xray`) are complementary: attestation checks platform identity and measured boot/deployment artifacts, while statistical/neural verification checks what the model actually emitted.

**Explicit local X-Ray verification scope:**
- **Local offline checks** verify root-CA X.509 chains (AMD ARK, Intel SGX Root CA + Intel TD QE `MRSIGNER`/`ISVProdID=2`, NVIDIA Device Identity & CoRIM Root CAs, AWS Nitro Root-G1), quote/SPDM/COSE signatures, fresh nonce binding, and dstack `RTMR0–3` event-log replay (including hardware-bound `compose-hash` verification in `imr == 3`).
- **Collateral & revocation caveat:** Local signature verification without fresh external collateral does **not** check live Intel PCS TCB/CRL status, AMD KDS CRLs, or NVIDIA signed Driver/VBIOS RIMs (unless explicitly supplied as in Suite 100A).
- **Binding & attribution caveat:** A shared client nonce across CPU `report_data` and GPU SPDM `request_nonce` proves freshness consistency, not physical PCIe co-location; and verifying a provider's backend attestation does not prove an individual gateway-proxied API reply came from that enclave unless the gateway exposes verifiable per-response receipts or client-to-enclave E2EE.
