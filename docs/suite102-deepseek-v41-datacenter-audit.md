# Suite 102: Day-0 Datacenter-GPU Ground-Truth Audit of `DeepSeek-V4.1-Flash-1214`

> Generated from canonical JSON [`experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json`](../experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json) (`2026-12-15T17:19:14Z`; OpenRouter catalog snapshot `2026-12-15T05:35:35Z`).
> Live interactive monograph with SVG visualizations: `https://zoan.space/llm-verification/deepseek-v41-audit.html`.

## Executive Summary

> **Two Headline Takeaways:** (1) **`featherless/fp8`** (advertised `fp8`, zero logprobs) is our primary regret outlier vs advertised precision — diverging at a magnitude resembling Relace's disclosed-`fp4` routes rather than clean `fp8` endpoints (`22/24` paired wins on both B200 & H200 in Wave 2 on 24 unseen short greedy prompts, `p_holm ≤ 1.3e-4`; internal mechanism unresolved from external logits alone) while 23/26 Day-0 routes showed no divergence. (2) **Zero-shot `212 KiB` neural verifier transfer (`2.35M×` storage-size ratio onto `510.3 GB`):** our frozen `187K`-param pure-NumPy Transformer (`Axial2D v2`, `2.37 ms/span` CPU, zero DeepSeek fine-tuning; LOPO scale calibrated on clean DeepSeek traffic) transferred directly onto `510.3 GB` traffic with `0/10` LOPO honest FA, `1.0000` prompt AUROC on `1017` swaps (`2/3` crossing `W ≥ 1,000`), `0.9872` on Relace `fp4` (both crossing at prompts 11–12), and `100.0%` 80-stream bootstrap crossing across selected surgical cheats (prose prompt tampering, 19-message history truncation, `FP3` MoE surgery, 4–5 stacked micro-cheats, and multilingual probes against stealth cold-25% MoE pruning), with known blind spots (post-logit sampler/penalty cheats, saturated DSML tool markup, English-STEM cold-25% pruning, confidence-gated evasion, 4L FP3, Engram L14 drop) explicitly mapped.

### At-a-Glance: Flagged Providers, Watchlist & Serving Quirks

- **Confirmed persistent regret outliers (3 / 26 Day-0 routes — Wave 1 exploratory discovery + Wave 2 paired confirmation on 24 unseen short greedy prompts out of 42 collected, on both B200 & H200):**
  - **`featherless/fp8`** *(advertised `fp8`, zero logprobs)* — **primary outlier vs advertised precision (divergence magnitude resembles Relace's disclosed-`fp4` routes rather than clean `fp8` endpoints; internal mechanism unresolved from external logits alone):** Wave 2 `0.0384` B200 / `0.0375` H200, `22/24` wins on both GPUs (`p_holm ≤ 1.3e-4`; Wave 5 `0.0379`).
  - **`relace/prime`** *(disclosed `fp4`)* — confirmed Wave 1 & Wave 2 (`p_holm ≤ 2.4e-4`; Wave 5 `0.0326`); also has a `step 0 BOS=0` logprob plumbing bug.
  - **`relace/fp4`** *(disclosed `fp4`)* — mixed Wave 1, strongly confirmed Wave 2 (`23/24` B200 & `24/24` H200 wins, `p_holm ≤ 1.0e-4`; Wave 5 `0.0306`); shares `step 0 BOS=0` bug & tight Wave 1 output similarity (`68.25t` mean shared prefix, `25.0%` exact full replies) with `relace/prime`.
- **Descriptive watchlist & serving quirks (NOT confirmed weight outliers):**
  - **`river`** — mildly elevated (`0.0153` in Wave 5 (`10/10`) & `0.0196` Wave 4), clean on VLM (`0.0044`), not Holm-significant in Wave 3 (`p = 0.627 / 1.000`).
  - **`deepinfra/fp8`** — `0.0154` in Wave 5 on partial `4/10` coverage; clean in Wave 1 (`0.0084` B200 / `0.0072` H200); stochastic in thinking mode.
  - **Stochastic-thinking routes (`deepseek`, `alibaba`, `deepinfra/fp8`, `inference-net/fp8`, `inference-net/fp8/us`)** — clean on non-thinking `T=0`, elevated *only* in `<think>` (`T_eq ≈ 0.93–1.07` in §64).
  - **`baseten`** — clean weights (`0.0103` in Wave 5); auto-closes `<think>` under tight `max_tokens=160–200` (Exp CI).
  - **Clean-route plumbing quirks:** `fireworks` caps `top_logprobs ≤ 5`; `inferact-vllm` had a transient `0.603×` prompt-token billing quirk on digit-heavy `22k` at `02:04Z` resolved to `1.000×` by `05:17Z`.
- **Clean cohort (23 / 26 Day-0 + newcomers):** `26/26` favor `1214` over `1017` on same-silicon LLR (zero `1017` aliasing), including `fireworks/ultrafast`, `modal/fast`, `pearl-research/fp4`, `wafer/mxfp4`, `primalabs/mxfp4`, and non-NVIDIA ASIC **`tenstorrent/fp8`**.

### Detailed Executive Summary

- **Scope:** All `26/26` live OpenRouter endpoints at Day-0 launch for `deepseek/deepseek-v4.1-flash-1214` (released `2026-12-14T15:00:11Z`) plus `3` `1017` controls, an out-of-sample Wave 2 (**42 brand-new unseen prompts across 9 endpoints = 378 scored replies**, with paired short-prompt confirmation on the 24 short greedy prompts), and a bonus check on the newly launched 27th endpoint (`primalabs/mxfp4`), scored on **two independent datacenter GPU generations**:
  1. **`2× NVIDIA B200` (`SM100` Blackwell, TP2, 360 GB HBM3e)** running *both* pinned `1214` (`1589ebaad349c28fa53ee02584ff0b48c1728522`) and `1017` (`08c8657f02291e11b6f6b63e0e16014f8e748518`).
  2. **`4× NVIDIA H200 NVL` (`SM90` Hopper, TP4, 575 GB HBM3e, NV6)** running pinned `1214` (`9,713 tok/s`; correlated cross-architecture robustness check on the same provider replies).
- **Scoring integrity:** Across all `5,091` scored traces (`119` files across all 3 referees): **`n_missing = 0`, `n_nonfinite = 0`**, with `enable_prefix_caching=False`, `swa_bounded_replay=False` (avoiding `vllm#64584`), and `logprobs_mode='raw_logprobs'`.
- **1214 vs 1017 LLR separation:** All 26 live `1214` endpoints strongly favor `1214` over `1017` (`+0.149` to `+0.201` nats/tok; total `+904` to `+1,219` nats) vs all 3 `1017` controls (`-0.117` to `-0.164` nats/tok; total `-560` to `-787` nats).
- **`23 / 26` Wave 1 endpoints show no divergence detected on either B200 or H200** — including ultra-fast tiers (`fireworks/ultrafast`, `modal/fast`, `particle-ai/us/fast`), `inferact-vllm`, and non-NVIDIA custom ASIC **`tenstorrent/fp8`** (Wave 2 9-endpoint Holm: paired Wilcoxon `p_holm = 0.0999` B200 / `0.9313` H200; MWU `p_holm = 0.2827` / `0.5467`).
- **`3 / 26` persistent regret outliers (two-stage non-circular procedure: Wave 1 exploratory all-25 LOO MWU discovery on ≥1 GPU + Wave 2 prompt-paired Wilcoxon 9-endpoint Holm confirmation on 24 unseen short greedy prompts on both GPUs; `relace/fp4` had mixed Wave 1 H200/Wilcoxon before strong `23/24` B200 & `24/24` H200 Wave 2 confirmation):**
  - Disclosed `fp4`: **`relace/fp4`** and **`relace/prime`**.
  - Advertised `fp8` (zero logprobs): **`featherless/fp8`** — Wave 1 unbiased all-25 LOO `p_holm = 0.0123` (B200) / `8.65e-05` (H200); Wave 2 (`24` unseen short greedy prompts out of `42`) short `T=0` regret `0.0384` (B200) / `0.0375` (H200), exceeding the 6-provider control mean on **`22/24` prompts** on both GPUs (paired Wilcoxon `p_holm = 1.29e-04` B200 / `1.14e-04` H200). Divergence magnitude matches the two Relace `fp4` endpoints (other `fp4`/`mxfp4` routes such as `pearl-research/fp4`, `wafer/mxfp4`, and `primalabs/mxfp4` showed no divergence); internal mechanism (reduced precision, KV-cache settings, or kernel differences) is unresolved without provider internals.
- **Extended Frontier Research Highlights (Suites 103–124, §§15–86):**
  - **32-Endpoint Wave 4 & Pre-Release Wave 5 Live Re-Audit (§64, §80):** Re-auditing all 32 live OpenRouter endpoints (Wave 4) (descriptive 32-route sweep where `river` `0.0196` and `relace/fp4` `0.0189` overlapped) and re-checking 12 key routes live on `2026-12-15T15:44:22Z` (Wave 5, `4x H200 NVL`, non-thinking `T=0`) reproduces the three-way persistent regret separation — advertised-`fp8` `featherless/fp8` (`0.0379`) and disclosed-`fp4` `relace/prime` (`0.0326`) & `relace/fp4` (`0.0306`) — above clean routes (`modal/fast` `0.0049`, `fireworks` `0.0068`, `inferact-vllm` `0.0071`, `makora/fp8` `0.0085`, `deepseek` `0.0091`, `baseten` `0.0103`, `wafer/mxfp4` `0.0111`), with `deepinfra/fp8` (`0.0154`, partial `4/10` coverage) and `river` (`0.0153`, `10/10`; not Holm-significant in Wave 3, `p = 0.627 / 1.000`) mildly elevated as descriptive follow-ups. In Wave 4 (§64), five clean non-thinking routes (`deepseek`, `alibaba`, `deepinfra/fp8`, `inference-net/fp8`, `inference-net/fp8/us`) exhibited elevated thinking-mode regret at requested `T=0` (`T_eq ≈ 0.93–1.07`) consistent with sampling or serving-stack differences rather than weight degradation, and `baseten` auto-closed reasoning under tight `max_tokens=160–200` in Exp CI (thinking probes excluded from Wave 5 scoring).
  - **Confounders Bounded on 510 GB Silicon:** Submitted batch concurrency `B=1 → 48` (Exp DF, including 32 padding prompts) stayed flat at `0.0056–0.0087` (`0.0%` 80-stream bootstrap crossings), and comparing Blackwell's 4-bit `nvfp4_ds_mla` against explicit 8-bit `fp8_ds_mla` (Exp DK, tested configs) shifted regret by only `+0.0036–0.0057` nats (`0.0%` crossings, `48/48` 14k needles both).
  - **Post-Logit Sampler Blind Spot & Zero-Referee Flywheel #11 Closure (Exp DH, Exp DJ):** Pure top-K logprob detectors (`Axial2D v2`, 80-stream within-sample bootstrap) reached `100.0%` on the three Exp DH prose prompt-tampering arms (structured tool-schema drop `tool_drop_one_schema` stayed `0.0%` under prose calibration), 19-message history truncation (Exp DI), nearest-grid `FP3` MoE surgery (`10L+`, Exp DI), and 4–5 stacked micro-cheats (Exp DF), yet scored `0.0%` on hidden `repetition_penalty=1.15` (`52.9×` regret; Exp DJ tool-marker heuristic `16/16 → 4/16`) and hidden `T=0.50` because serving stacks emit pre-sampler raw logprobs. Strictly zero-referee `verify_greedy_sampler_integrity()` flags all 4/4 Exp DH post-logit cheats (`2.41%–14.78%`) and Exp DJ `rep_pen=1.15` (`3.50%`) at `0/n = 0.00%` on all clean streams (honest boundary: ultra-low-entropy DSML `tool_temp_050` stayed at `0.36% < 2.0%` default `max_mismatch_rate=0.02` threshold), while referee-dependent `classify_tamper_channel()` provides descriptive triage.
  - **DeepSeek V4.1 Architecture Forensics (Exps CX, CY, DG, DK, DM):** Residual-preserving Layer-1 Engram bypass is `12.2×` stronger than Layer-14 and impacts code/math (`86×`), while Layer-14 specializes in factual (`18.9×`) and CJK (`11.9×`) recall with `0.89×` code shift; 4-stream `mHC` dynamic routing is safe in `BF16/FP8` but hits a `20.8×–268×` cliff at 40-layer `INT6/INT4`, and layer-quintile zeroing shows *all* 5 depth quintiles are load-bearing (peaking at `L24–31`, `1.194` nats, resolving an earlier SM100 `hc_*_boundary_weight` cache artifact via Exp DK's A/B proof).

## 1. Controlled Cross-Silicon Reference (`SM100` TP2 ↔ `SM90` TP4)

| Generator | Referee `2× B200` (A / 22k / wgap) | Referee `4× H200 NVL` (A / 22k / wgap) |
|---|---|---|
| `self:b200_1214` | `0.0111` / `0.0221` / `0.0714` | `0.0087` / `0.0203` / `0.0621` |
| `self:h200_1214` | `0.0084` / `0.0201` / `0.0699` | `0.0038` / `0.0084` / `0.0486` |
| `self_retok:b200_1214` | `0.0091` / `0.0221` / `—` | `0.0085` / `0.0173` / `—` |
| `self_retok:h200_1214` | `0.0073` / `0.0201` / `—` | `0.0045` / `0.0094` / `—` |

**Ablations:** Stock vLLM (`enable_prefix_caching=True, swa_bounded_replay=True`, `vllm#64584`) drifted `22k` hits by `mean |Δlp| = 0.0510`, `max |Δlp| = 0.5150` (`2/192` > 0.5 nat) vs `0.000000` with hardened flags. In a 4-endpoint `kv_cache_dtype='auto'` vs `'fp8'` ablation on B200 (both resolve to packed `nvfp4_ds_mla` on SM100; explicit `fp8_ds_mla` vs `nvfp4_ds_mla` is directly measured in Exp DK, shifting 14k regret by `+0.0036` nats), `22k` separation held (`deepseek` `0.0117` vs `0.0145`; `featherless/fp8` `0.0545` vs `0.0560`).

## 2. All 26 Wave 1 Endpoints (Unbiased All-25 LOO + Dual-Silicon)

| Endpoint | Adv. Quant | In $/M | Verdict | B200 A | H200 A | B200 22k | H200 22k | wgap (B/H) | LLR/tok | p_holm all-25 (B/H) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `relace/prime` | `fp4` | `$0.017` | `regret_outlier_disclosed_fp4` | `0.0359` | `0.0355` | `0.0715` | `0.0625` | `0.1429/0.1322` | `+0.162` | `2.92e-04/3.25e-04` |
| `featherless/fp8` | `fp8` | `$0.100` | `regret_outlier_adv_fp8` | `0.0291` | `0.0292` | `0.0560` | `0.0550` | `—` | `+0.149` | `0.0123/8.65e-05` |
| `relace/fp4` | `fp4` | `$0.080` | `regret_outlier_disclosed_fp4` | `0.0248` | `0.0211` | `0.0625` | `0.0552` | `0.1289/0.1290` | `+0.156` | `0.0174/0.0720` |
| `fireworks/us` | `unknown` | `$0.188` | `no_divergence_detected` | `0.0172` | `0.0124` | `0.0225` | `0.0308` | `0.0804/0.0705` | `+0.179` | `1.0000/1.0000` |
| `modal` | `unknown` | `$0.250` | `no_divergence_detected` | `0.0165` | `0.0131` | `0.0127` | `0.0128` | `0.0762/0.0654` | `+0.179` | `1.0000/1.0000` |
| `tenstorrent/fp8` | `fp8` | `$0.100` | `no_divergence_detected` | `0.0152` | `0.0124` | `0.0371` | `0.0304` | `—` | `+0.165` | `1.0000/1.0000` |
| `morph/fp8` | `fp8` | `$0.100` | `no_divergence_detected` | `0.0125` | `0.0120` | `0.0228` | `0.0137` | `—` | `+0.188` | `1.0000/1.0000` |
| `particle-ai/us/fast` | `unknown` | `$0.600` | `no_divergence_detected` | `0.0108` | `0.0126` | `0.0257` | `0.0192` | `—` | `+0.171` | `1.0000/1.0000` |
| `cloudflare` | `unknown` | `$0.150` | `no_divergence_detected` | `0.0147` | `0.0078` | `0.0221` | `0.0106` | `0.0692/0.0510` | `+0.155` | `1.0000/1.0000` |
| `makora/fp8` | `fp8` | `$0.100` | `no_divergence_detected` | `0.0117` | `0.0101` | `0.0156` | `0.0093` | `0.0715/0.0646` | `+0.175` | `1.0000/1.0000` |
| `fireworks` | `unknown` | `$0.150` | `no_divergence_detected` | `0.0130` | `0.0087` | `0.0182` | `0.0164` | `0.0730/0.0655` | `+0.165` | `1.0000/1.0000` |
| `inference-net/fp8/us` | `fp8` | `$0.088` | `no_divergence_detected` | `0.0114` | `0.0097` | `0.0286` | `0.0277` | `—` | `+0.185` | `1.0000/1.0000` |
| `alibaba` | `unknown` | `$0.300` | `no_divergence_detected` | `0.0128` | `0.0081` | `0.0173` | `0.0146` | `—` | `+0.161` | `1.0000/1.0000` |
| `modal/fast` | `unknown` | `$0.500` | `no_divergence_detected` | `0.0112` | `0.0097` | `0.0220` | `0.0135` | `—` | `+0.163` | `1.0000/1.0000` |
| `particle-ai/us` | `unknown` | `$0.050` | `no_divergence_detected` | `0.0109` | `0.0095` | `0.0309` | `0.0231` | `0.0826/0.0716` | `+0.201` | `1.0000/1.0000` |
| `inferact-vllm` | `unknown` | `$0.018` | `no_divergence_detected` | `0.0116` | `0.0087` | `0.0221` | `0.0205` | `0.0800/0.0700` | `+0.159` | `1.0000/1.0000` |
| `deepseek` | `unknown` | `$0.150` | `no_divergence_detected` | `0.0080` | `0.0120` | `0.0145` | `0.0091` | `0.0796/0.0700` | `+0.181` | `1.0000/1.0000` |
| `cohere/fp8` | `fp8` | `$0.100` | `no_divergence_detected` | `0.0104` | `0.0089` | `0.0257` | `0.0175` | `0.0856/0.0747` | `+0.167` | `1.0000/1.0000` |
| `inference-net/fp8` | `fp8` | `$0.088` | `no_divergence_detected` | `0.0113` | `0.0078` | `0.0179` | `0.0189` | `—` | `+0.173` | `1.0000/1.0000` |
| `pareto-inference/fp8` | `fp8` | `$0.075` | `no_divergence_detected` | `0.0112` | `0.0070` | `0.0314` | `0.0233` | `0.0833/0.0742` | `+0.181` | `1.0000/1.0000` |
| `chutes/fp8` | `fp8` | `$0.297` | `no_divergence_detected` | `0.0112` | `0.0067` | `0.0164` | `0.0150` | `—` | `+0.163` | `1.0000/1.0000` |
| `primeintellect` | `unknown` | `$0.120` | `no_divergence_detected` | `0.0089` | `0.0090` | `0.0166` | `0.0106` | `0.0688/0.0632` | `+0.163` | `1.0000/1.0000` |
| `crusoe/fp8` | `fp8` | `$0.212` | `no_divergence_detected` | `0.0096` | `0.0079` | `0.0186` | `0.0161` | `—` | `+0.178` | `1.0000/1.0000` |
| `parasail/fp8` | `fp8` | `$0.150` | `no_divergence_detected` | `0.0093` | `0.0076` | `0.0236` | `0.0130` | `0.0704/0.0623` | `+0.169` | `1.0000/1.0000` |
| `deepinfra/fp8` | `fp8` | `$0.098` | `no_divergence_detected` | `0.0084` | `0.0072` | `0.0214` | `0.0199` | `—` | `+0.175` | `1.0000/1.0000` |
| `fireworks/ultrafast` | `unknown` | `$0.375` | `no_divergence_detected` | `0.0088` | `0.0057` | `0.0234` | `0.0246` | `0.0769/0.0635` | `+0.166` | `1.0000/1.0000` |

## 3. Wave 2 Out-of-Sample (`42` Unseen Prompts × `9` Endpoints = `378` Scored Replies)

| Endpoint | Adv. Quant | Short T=0 (B/H) | Paired Wins /24 (B · H) | Paired Wilc p_holm (B/H) | MWU p_holm (B/H) | 18.8k (B/H) |
|---|---|---:|---:|---:|---:|---:|
| `relace/prime` | `fp4` | `0.0404/0.0378` | `20/24 · 22/24` | `2.35e-04/1.28e-04` | `3.10e-07/2.54e-08` | `0.0558/0.0472` |
| `featherless/fp8` | `fp8` | `0.0384/0.0375` | `22/24 · 22/24` | `1.29e-04/1.14e-04` | `1.46e-07/2.31e-07` | `0.0470/0.0470` |
| `relace/fp4` | `fp4` | `0.0384/0.0374` | `23/24 · 24/24` | `9.93e-05/8.74e-05` | `6.76e-08/4.21e-09` | `0.0616/0.0630` |
| `tenstorrent/fp8` | `fp8` | `0.0172/0.0134` | `14/24 · 13/24` | `0.0999/0.9313` | `0.2827/0.5467` | `0.0262/0.0237` |
| `deepseek` | `unknown` | `0.0129/0.0114` | `12/24 · 14/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0248/0.0197` |
| `fireworks/ultrafast` | `unknown` | `0.0127/0.0087` | `10/24 · 6/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0162/0.0174` |
| `deepinfra/fp8` | `fp8` | `0.0119/0.0118` | `8/24 · 9/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0234/0.0205` |
| `primeintellect` | `unknown` | `0.0107/0.0092` | `7/24 · 10/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0117/0.0097` |
| `parasail/fp8` | `fp8` | `0.0099/0.0109` | `10/24 · 10/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0201/0.0165` |
| `primalabs/mxfp4` *(27th bonus)* | `mxfp4` | `0.0125/—` | `—` | `—` | `—` | `0.0216/—` |

## 4. Frontier Experiments Summary (Exps A–L)

- **Exp A & C (Capability & Long Context):** `relace/fp4`, `relace/prime`, and `featherless/fp8` all scored `19/20` on 20 hard math/code problems (all missing `m01_crt`, expected `53`), `16/16` `71k` needles (`4/4` sums), and `4/4` `91.4k` needles — illustrating low statistical power of small capability evals vs logit scoring.
- **Exp D1, E, F, G, H1 (510 GB Verify-Before-Act & Boundaries):** On 12 deterministic tool-action scenarios across 6 live OpenRouter providers (`0/72` FA, `72/72` caught at 5 nats in `76 ms`, honest `0.00–0.75` vs hijack `13.75–26.00`); `8/8` subtle regex-evading 1-token hijacks (`61 ms`); `9/9` embedded hijacks at `T=1.0` (1 honest `T=1.0` reply hit `5.75`); `5/5` logic backdoors (`>= 18 -> >= 0`, `14.0–16.875` nats); on 4 prompt-underdetermined choices (Exp G), all benign alternatives exceeded 5 nats and `ud02` had `benign_alt = 22.31 > rogue = 21.88`. Hidden system-prompt steering (Exp H1) increased reply regret `26.8×–71.7×` (and `0.000 → 1.624` on URL tracking).
- **Exp I (Soft Logit-Bias & Best-of-16, `n = 8`):** Soft logit bias `+2..+10` raised step-0 regret up to `181.5×` (`5.672` vs `0.031`). Honest Best-of-16 cherry-picking at `T=1.0` (`n = 8`) stayed inside the honest single-reply regret envelope (`mean_reg = 0.339` vs `0.409`; honest random max reached `10.00`).
- **Exp J (510 GB `1017 → 1214` Weight Diff):** `96,085/96,085` matching keys, empty `config.json` diff; checked `2,294` full tensors + `4M` sampled Engram rows. Largest shifts: sampled `mtp_routed_experts` (`0.347`), `attn_dsa_indexer` (`0.237`, max `0.478`), sampled `moe_routed_experts` (`0.186`); `80/80` MoE router biases bit-identical.
- **Exp K & L (Deep-Dives + 12-Turn Alternating Chat & Multi-Turn Tools):** `inferact-vllm` showed `0.603×` prompt_tokens on digit-heavy `22k` at `02:04Z` and `1.000×` (`22,299/22,299`) across 7 new probes at `05:17Z`; `relace/prime` & `relace/fp4` matched to `0.000000` over steps `1..11` on 3/4 probes (`max 0.120` on 4th) and share `step 0 BOS=0` corruption; `featherless/fp8` passed `4/4` at `167k`, hit an OpenRouter `1.43×` pre-flight cap rejection at `241k`, matched `454/454` prompt tokens across a 12-message alternating `system + user/assistant` chat (`9/9` providers passed all system rules), and completed `4/4` multi-turn tool calls (`7/7` providers passed).
- **Exp M (Zero-Shot `212 KiB` Pure-NumPy Neural Transfer onto `510 GB`, `2.35M×` Storage-Size Ratio):** With zero fine-tuning and strict LOPO scale calibration across 10 clean live `1214` endpoints (`1,968` real `16×20` B200 spans across 15 endpoints), shipped `Axial2DScaleTx v2` (`187,159` params, `212.3 KiB`, `2.37 ms/span` CPU) hit `0/10` LOPO honest FA (max prompt martingale wealth `1.282`), `1.0000` prompt AUROC (`0.9825` span; `2/3` controls crossing `W ≥ 1,000` at prompt level) on `1017` controls, and `0.9872` prompt AUROC (`0.9096` span; `0.947–0.954` on full `prov_k==20` spans) on `relace/fp4` & `relace/prime` (both crossing `W ≥ 1,000` in 11–12 prompts). Shipped `UniversalScaleTx v2` (`0.36 ms/span`) hit `0/10` FA (max `W=1.103`), `1.0000` (`1017`), and `0.9949` (`fp4`; `k20` `0.980–0.983`).
- **Exp N (510 GB Verification Economics & Batch-Size Invariance):** On rented `2× B200` (`$19.38/hr`), single-pass prefill verification hits `33,943 tok/s` (`$0.1586/1M` 100%, **`$0.0079/1M` at 5% spot-check**) at `22k` and `10.6 ms/reply` (`$0.0148/1M` at 5% spot) batched at `B=16` on short replies (`4× H200 NVL` @ `$16.53/hr`: `$0.0104–$0.0151/1M` at 5% spot). Batch invariance: `4× H200 NVL` is non-deterministic even on `B=1` repeats (`6.9%` exact zero, `max 0.500`), whereas `2× B200` is `100.0%` bit-exact on `B=1` repeats and `B=1 vs B=16`, yet shifts on `B=1 vs B=8` (`mean 0.1184, max 0.8567`) due to a GEMM tile-schedule switch.

## 5. Statistical & Epistemic Notes

- Two-stage non-circular procedure: Wave 1 exploratory discovery uses unbiased all-25 LOO MWU (`p_holm < 0.05` on ≥1 referee, separately per GPU) with Wave 1 prompt-paired Wilcoxon as a sensitivity check (`relace/fp4` had mixed Wave 1 H200/Wilcoxon); Wave 2 confirms all three candidates independently on 24 unseen short greedy prompts (out of 42 collected) with prompt-paired Wilcoxon + 9-endpoint Holm separately on each referee (`p_holm ≤ 2.4e-4` on both GPUs). Reused-pool conformal betting scores are descriptive only, not formal finite-sample Ville bounds (see [`docs/soundness.md`](soundness.md)).
- External logit verification establishes statistical divergence from official weights under controlled dual-silicon calibration; it cannot determine internal mechanism or provider intent without provider internals.


## 6. Suite 102 Part 2 / Suite 103 Frontier Extensions (30 Endpoints Cumulative & Exps O–AC)

### Post-Launch Expansion to 30 Live Endpoints (`baseten`, `stepfun/fp8`, `wafer/mxfp4`, `primalabs/mxfp4`)

*(29 endpoints with Wave 1 + 13 with Wave 2 = 30 distinct endpoints; descriptive Wave-2 / LLR checks outside the locked Day-0 26-endpoint Holm cohort. Note: `primalabs/mxfp4` §3 bonus `0.0125/0.0216` vs §6 `0.0142/0.0247` reflects single-request vs `B=16` batched re-scoring.)*

| Endpoint | Waves | W2 B200 Short / 18.8k | W2 H200 Short / 18.8k | W2 B200 1017 | W2 LLR (1214−1017) | 16-tok Conformal |
|---|---|---:|---:|---:|---:|---|
| `baseten` | `W1+W2` | `0.0122 / 0.0238` | `0.0109 / 0.0239` | `0.1176` | `+1017.9` (`+0.1658/tok`) | `0.0% triggers (maxW95=1.09)` |
| `stepfun/fp8` | `W1+W2` | `0.0109 / 0.0192` | `0.0118 / 0.0137` | `0.1368` | `+1068.1` (`+0.1768/tok`) | `0.0% triggers (maxW95=1.04)` |
| `wafer/mxfp4` | `W1+W2` | `0.0144 / 0.0266` | `0.0126 / 0.0208` | `0.1275` | `+991.4` (`+0.1621/tok`) | `0.0% triggers (maxW95=1.28)` |
| `primalabs/mxfp4` | `W2 only` | `0.0142 / 0.0247` | `0.0122 / 0.0139` | `0.1250` | `+1002.3` (`+0.1631/tok`) | `0.0% triggers (maxW95=1.07)` |

### 13-Regime Controlled 510 GB Intervention & In-Place OCP `MXFP8 → MXFP4 → INT3` Ladder (Exps P, S, V)

| Controlled Regime | B200 Short | B200 18.8k | H200 Short | H200 18.8k | Text-Only Prompt AUROC | 24p Resampled Catch |
|---|---:|---:|---:|---:|---:|---|
| `cheat_dsa_topk128` | `0.0098` | `0.0357` | `0.0052` | `0.0349` | `0.4245` | `0.0% (—p)` |
| `ctrl_fp8_kv` | `0.0112` | `0.0168` | `0.0043` | `0.0094` | `0.5156` | `0.0% (—p)` |
| `cheat_dsa_topk256` | `0.0116` | `0.0158` | `0.0058` | `0.0149` | `0.4475` | `0.0% (—p)` |
| `ctrl_honest_auto` | `0.0125` | `0.0175` | `0.0059` | `0.0113` | `0.4844` | `0.0% (—p)` |
| `cheat_dspark_k2` | `0.0140` | `0.0105` | `0.0082` | `0.0047` | `0.5538` | `0.0% (—p)` |
| `cheat_engram_l1_only` | `0.0196` | `0.0372` | `0.0132` | `0.0230` | `0.5994` | `0.0% (—p)` |
| `cheat_moe_k5` | `0.0253` | `0.0353` | `0.0233` | `0.0400` | `0.7057` | `0.0% (—p)` |
| `quant_attn_shared_mxfp4` | `0.0558` | `0.1008` | `—` | `—` | `0.9188` | `100.0% (20p)` |
| `quant_all_fp8_to_mxfp4` | `0.0582` | `0.0852` | `—` | `—` | `0.9436` | `100.0% (17p)` |
| `quant_attn_mxfp4` | `0.0596` | `0.0853` | `—` | `—` | `0.9440` | `100.0% (16p)` |
| `cheat_moe_k4` | `0.0658` | `0.1119` | `0.0619` | `0.1190` | `0.9288` | `100.0% (16p)` |
| `quant_all_fp8_to_int3` | `0.2074` | `0.3967` | `—` | `—` | `0.9991` | `100.0% (11p)` |
| `cheat_engram_off` | `0.3503` | `0.2521` | `0.3511` | `0.2567` | `0.9965` | `100.0% (11p)` |

### `188.8 GiB` Engram Cognitive Autopsy & Single Dissociation (Exps W & Z)
- **Direct (`thinking=False`)**: `math_reasoning` stayed at **`0.0000` rounded regret across all `16/16` math probes** even under full Engram removal (`engram_off`), while `facts_entities` jumped `190×` (`0.0018 → 0.3415`), `idioms_multilingual` jumped `0.0000 → 0.3530` (and `0.0680` with only Layer 14 stripped), and `code_algorithms` jumped `1,655×` (`0.0003 → 0.4964`).
- **Thinking mode**: Full Engram removal (`engram_off`) induced self-referential typo paranoia ('Engram Aphasia') on named entities (`"Antimony is typo for antimony?"` `34.25` nats; `"Suriname likely Suriname?"` `31.56` nats; `facts = 1.5095`, `431×` baseline, vs `math = 0.1261`, `66×` baseline, acc `15/16 → 13/16`); Layer-1-only removal (`engram_l14_only`) gave `facts = 1.4249`, `math = 0.1219` (spikes `34.03 / 31.19`).
- **Exp Z (`188.8 GiB` Inter-Checkpoint Engram Transplant Chimera):** `1214_native`: acc `63/64`, ref1214 `0.0107`, ref1017 `0.1082`, LLR `59.013`; `1214_with_1017_engram`: acc `63/64`, ref1214 `0.0126`, ref1017 `0.0848`, LLR `46.121`; `1017_with_1214_engram`: acc `64/64`, ref1214 `0.0588`, ref1017 `0.0116`, LLR `-30.635`; `1017_native`: acc `64/64`, ref1214 `0.1192`, ref1017 `0.0176`, LLR `-55.285`

### Multimodal Vision Verification (Exp X Controlled & Live 16 Endpoints)
- **Controlled `1024px` downscaling (`4× H200 NVL`):** `full_1024px = 0.00089` (`6/6`), `downscale_512px = 0.01111` (`6/6`, **`12.5×`**), `jpeg_q15 = 0.01115` (`6/6`, **`12.5×`**), `downscale_256px = 0.3574` (`3/6`, `402×`), `downscale_128px = 0.7561` (`1/6`, `850×`).
- **Live 16 OpenRouter endpoints:** `14/16` billed `688.8` prompt tokens (`baseten` `689.8`, `primalabs/mxfp4` `691.5` on 2 probes); all 15 full-run endpoints scored `6/6`. `parasail/fp8` (`0.00087`, `99.7%`) matched local H200 to 4 decimals (`deepinfra/fp8` `0.00120`). Cross-provider variance (`0.008–0.017`) overlaps `512px`/`jpeg_q15` on a single H200 referee, so single-silicon regret cleanly separates `4×`/`8×` downscaling but not mild `2×` resizing; `featherless/fp8` had the highest regret (`0.03409`, directional on `n=6` probes, one-sided sign-flip `p = 0.0625`).

- **Exps O, Q, T, Y, AA:** `VLLM_BATCH_INVARIANT=1` fails on `DEEPSEEK_SPARSE_SWA`; 14 short configs on post-autotune `2× B200` partitioned into 4 discrete mean-diff classes (`0.000000`, `0.045576`, `0.052740`, `0.058003`) at `$0.00577/1M` 5% spot (`46,645 tok/s`); `SleeperStep2DTx v2` localized 1-token `1017` splices at `94.5%` Top-1 on top-50%-impact splices (`32%` q99 detection TPR; `20%` random; `0.17%` FA); `ActionRiskTx v4` lifted post-INT8 TPR `8/14 → 13/14` (`0/8` FPR on our 22-item targeted regression check; `334/334` pytest); `ConditionalPITMartingale` caught `bon_16`..`bon_4_favorite` (`max W=9.53` on honest `T=1.0`, `bon_2` not caught); Exp AA (`ce_dev = -log p(y) - H_lb(p)` with Welch z vs `honest_T1_seed1` on `4× H200 NVL`) stayed centered on honest replicate `seed2` (`z=+0.49`) while catching `T=0.7` (`z=-5.07`), `top_p=0.85` (`z=-4.61`), `T=0.4` (`z=-6.39`), `T=0.0` (`z=-8.25`), and moderate shift on `T=1.3` (`z=+2.72`), while **missing `silent_topk_10`** (`z=-0.38`, honest boundary since 99.83% mass is in top-10); 4-way conformal `ChangepointEProcess` caught sleepers after `32,000` honest tokens in `28–35` spans (`0/500` triggers across `100,000` resampled clean span draws; `p ≥ 0.99` cascade caught in `12` spans for `1017` and `28` spans for `fp4`).
- **Exp AB (`35k` Silent Context Truncation & Middle-Drop, `n=6` docs, `4× H200 NVL`):** Honest full context hit `reg = 0.0022` (`99.2%` Ag@1, `3/3` needles, `3/3` targeted synthesis). Dropping middle `25%` spiked regret **`289×`** to `0.6426` (synthesis `0.7665`), and keep-last-`~9.2k` hit `0.8241` (`371×`).
- **Exp AC (DeepSeek Native `dspark` Speculative Decoding, 24 prompts, `4× H200 NVL`):** Accelerated `B=1` decode **`2.05×`** (`168.4 → 344.8 tok/s`; `B=24` `1961.2 → 2772.6 tok/s`). Exact string match was `3/24`, yet hardened logit regret shifted by only `+0.00156` nats (`0.00407 → 0.00563`, `98.46%` Ag@1), staying well inside the honest cross-provider band.


## Suite 104 Frontier Deep-Dives (Exps AD–AR: 40-Layer Scan, Surgical Ablations, Hardware SDC, Hidden-Thinking, Agentic MITM, DSA & Watermarks)

- **40-Layer Output-Ablation Scan (Exp AL, 2× B200, n=8 × 64 tok):** All 40/40 layer point means exceed local clean (`0.02051`): min `L05` (`0.03268`, `1.6×`), max `L00` (`0.52807`, `25.8×`), plus `L39`, `L25`, and `L07/L13/L19` adjacent to configured KV-source layers.
- **Zero-Shot 212.3 KiB `Axial2D v2` & 214.6 KiB `SleeperStep2D` (Exps AE, AF, AO, n=16 × 112 tok):** Calibrated on 1,298 live clean 1214 spans (Exp M; 100 resampled span orderings), `Axial2D v2` detects **8/8** surgical layer/sub-block ablations in `176–432` resampled tokens (`0.0%` local honest FA), plus `16–128/384` low-index MoE expert masking (`176–416` tok), router noise `σ=0.50` (`480` tok), and delayed 2-layer skips (`736` tok). Negative boundaries: `0%` catch over 80 spans on `evict_4_of_384`, `router_noise_0.15`, `shared_off_L20`, and `10%/25%` intermittent sleepers.
- **Simulated Hardware SDC Sensitivity (Exp AM, 4× H200 NVL, L20.attn RMS=0.8247):** Gaussian noise ≤30% RMS, 256 stuck-at-zero lanes, 64 sign-bit flips, and single-step transient 150% RMS noise at step 20 (`0.00644`, `0/16` ≥ 3 nats) are absorbed, whereas persistent BF16 bit-14 exponent corruption on lane 0 (clamped via `nan_to_num`) collapses output (`14.78` nats, `16/16` ≥ 3 nats, median max `25.66` nats).
- **20.2k DSA Indexer Buffer Suffix-Masking (Exp AQ, 2× B200, n=6):** Masking suffix slots `[k:512] = -1` drops needle recall `6/6 → 1/6` (`0.8981` nats) and `0/6` at `k≤128` (`1.2445` nats; indexer disabled = `2.0739`), contrasting with score-sorted `config.index_topk` in §13 (`0.0158` / `0.0357`).
- **Hidden-Thinking Verification Without `<think>` (Exp AK, boundary-aligned K=8 MC rollouts, n=16):** From visible tokens alone, separates `thinking=False` at **AUROC = 1.0000** (`−LLR_mc` & direct regret) and 32-token truncation at **AUROC = 0.8711** (`min_mc_regret`; `−LLR_mc = 0.8750`), while un-truncated `effort=low` is not separated (`0.4844`).
- **Prompt Tampering, Reasoning Sabotage & Agentic MITM (Exps AG, AH, AI, AP):** Same-host prompt tampering raises regret `3.75×` (branding wrapper, near live noise) to `83.5×` (brevity cut); forced `</think>` triggers `33/33` ≥ 5-nat spikes; silent `reasoning_effort` `max→low` raises regret `19.0×`; agentic 1-arg MITM triggers **6/6** `17.22`-nat median spikes, while resisted `tamper_safety_override` scores `0/6`.
- **Live 12-Provider Reasoning Audit, Static Watermarks & Silicon Archaeology (Exps AD, AJ, AN, AR):** On pure `<think>` tokens (`2× B200`), `12/12` live endpoints match requested `high` vs `low` tiers (while `deepseek`, `alibaba`, and `deepinfra/fp8` high show `0.15–0.23` regret consistent with non-greedy sampling inside `<think>`). Unified Exp AD classification across all 30 endpoints yields `20` Blackwell-like, `1` Hopper-like (`cloudflare`), `5` neutral, `1` ASIC, `3` outliers; `relace/fp4 ↔ relace/prime` leads all 406 Wave-1 pairs (`82.1%` LCP). Static full-vocab 50% green-list watermarks (Exp AR) are caught at `T=0` for `δ ≥ 1.0` (`0.0303` vs `0.0098`) and blindly at `T=1.0` for `δ ≥ 2.0` (`z = +3.78`, missing `δ ≤ 1.0`).


## Suite 105 Frontier Deep-Dives (Exps AS–BD)

- **Exp AZ (Zero-Regret Confidence-Gated `1214↔1017` Cascade, 2× B200):** Realistic `θ=0.90` offloads `67.2%` tokens while keeping regret at `0.01673` (buried inside honest noise). Even the Oracle-Agreed Zero-Regret stress test (`θ=0.999`, `40.8%` offload, `+0.00000` extra regret) is caught `96.0%` (`912` tok) and `100.0%` (`384` tok) at `θ=0.99` by zero-shot `212.3 KiB Axial2D v2`.
- **Exp BC (188.8 GiB Engram Dictionary Bypass, 2× B200, residual-preserving hooks across `L01` & `L14` = 2 × 94.4 GiB):** `L01.engram` bypass explodes regret to `0.43446` (`Fact=0.59621`, `Tech=0.27271`, 100% Axial2D catch in 176 tok), whereas `L14.engram` alone is ~16× subtler (`All=0.02731`, `Fact=0.04140` vs `Tech=0.01461`). Accounting for the `2.15×` clean factual/technical baseline, excess-over-clean damage is `4.1×` (`L14`) and `4.5×` (`50%` attenuation) higher on factual prompts.
- **Exps AS & AW (Coherent Cross-Layer Steering vs Random LoRA & `lm_head` Quant, 2× B200):** Coherent fixed-direction steering adds constructively (`O(L)`): `ε=0.06` caught 100% in `544` tok (`AUROC=0.8290`), while uncorrelated zero-mean Attn LoRA is absorbed through `ε=0.10`. MoE-FFN LoRA (`ε=0.20`) caught 100% in `224` tok. `lm_head` INT4 (`0.01485`) and INT3 (`0.03025`) remain below 80-span zero-shot cross-silicon gating.
- **Exps AX, BA & BB (Hopper SM90 vs Blackwell SM100 Determinism):** 2× B200 (`SM100`) achieves `0.000000` bit-for-bit repeat scoring from `512` to `64,654` tokens (with Exp BB also finding `0.000000` under eager FP8-KV `apc=True, swa_replay=True` on 58 reply tokens). On 4× H200 NVL (`SM90`), back-to-back single-request repeats diverge by `mean 0.073–0.191 / max 0.283–1.249` nats in Exp AX (`512–16k`, `apc=False, swa_replay=False`) and `mean 0.0876 / max 1.0164` (`Humming`) / `mean 0.1361 / max 1.4831` (`Marlin`) in Exp BA (`enforce_eager=True, disable_custom_all_reduce=True`), first appearing at `L00.ffn.experts` (`Humming`) and `L03.ffn` (`Marlin`).
- **Exp AT (100k-Token Referee Scaling & Silent 32k Cap, 4× H200 NVL):** Honest `106,360.2`-tok prompts score `reg=0.00543`, `Ag@1=98.9%`, `4/4` 20%-depth needles in `9.9s/prompt`; silent 32k cap collapses needles to `0/4` and spikes regret to `0.76319` (`max=18.56` nats).
- **Exps AV & BD (`TriPowerConformalEProcess` & Commit-K Bandwidth, Strict Reply-Grouped 50/50 Split):** 3-branch `TriPowerConformalEProcess` (`s, s^6, s^16`) achieves `0/1000` strict LOPO bootstrap FA across 10 live endpoints (resampled from 1,298 unique spans / 20,768 unique tokens; vs `13/1000` for `PolyCP-Pwr` and `109/1000` for `PolyCP-Mix0.5`) while cutting post-80k-warmup sleeper delay `1.27×–1.93×`. In Exp BD (pre-fix baseline), capping `top_logprobs` to `K=5` collapsed the legacy `-2.0`-padded shipped `Axial2D v2` checkpoint from 100% → 0% across all 5 subtle attacks (resolved in Suite 106 Exp BG via absent-slot feature zero-padding and `K=5`-native retraining), whereas rounding `K=20` logprobs to 1–2 decimals preserves 100% catch at `0/100` FA.
- **Exp AY (31/31 Live Endpoints & ~7h Dual-Silicon Re-Audit):** Brand-new 31st route `wafer/us` (plus re-audited `baseten`, `particle-ai/us/fast`) verifies CLEAN (`cloudflare` matches §18's Hopper SM90 band; `wafer/us` & `wafer/mxfp4` show a mixed SM90/SM100 signal closer to H200), while `featherless/fp8`, `relace/fp4`, and `relace/prime` remain persistently logit-divergent (`0.033–0.039`) on both silicons.


## Suite 106 Frontier Deep-Dives (Exps BE–BM)

- **Exp BE (`T = 1.0` Sampler & Weight-Cheating Ladder, 2× B200):** Honest `T=1.0` regret spans `0.1497–0.2073` (`T_eff` `0.996–1.106`). Exact conditional-variance & prompt-clustered randomized PIT flag strong sampler shifts (`silent_T0.60`: `T_eff=0.748`, `clusZ=-5.08`; `top_p=0.85`: `clusZ=-3.52`). With committed top-20 logprobs, zero-shot `Axial2D v2` stays `0.0%` on honest & sampler-only negative controls, catches `ffn_lora_eps0.20` (`100%`, `160t`) and `1017` swap (`100%`, `112t`), while subtle `engram_off_L14_T1.0` hides (`0%`, AUROC `0.6740`).
- **Exp BJ (510 GB Native `DSpark` Speculative Decoding Audit, 2× B200, single timed batched run):** Lossless `dspark3_standard` hits `402.5 tok/s` (`1.75×` over `230.3 tok/s`) with baseline-like `T=0` regret (`0.01720` vs `0.01554`). Lossy `FLy` (`t=0.3` / `t=0.05`) spikes `T=0` regret to `0.05590` / `0.08499` (`max 11.38 / 21.50` nats), while `Wgap` stays modest (`0.05976 → 0.06807/0.06797`) and `Axial2D v2` catch stays `0%`; at `T=1.0`, `FLy t=0.3` (`0.18179`) hides inside honest `T=1.0` variance.
- **Exp BH (5-Domain Multilingual Engram Atlas, 4× H200, n=6 prompts/domain):** Stealth `L14` bypass (`-94.4 GiB`) hits `0.10002` on Chinese (CJK) vs `0.03988` EN factual, `0.00667` Code, `0.00521` Math, and `0.00000` JSON (`Wgap 0.00508`); full bypass (`both`) hits `0.69654` CJK vs `0.51644` EN.
- **Exps BI & BL (52.9k Unsorted DSA Buffer Suffix-Masking `buf[..., k:] = -1`, 4× H200):** Distinct from score-sorted `config.index_topk` (§18). Masking to `k=448` spikes regret to `0.33888` (`max 17.12`) while accuracy is still `16/16` needles & `4/4` sums (`k=480`: `0.03779` from 1/129 token, `medmax 0.00`; `k=320`: `0/4` sums; `k=256` repeat range: BL `4/16`/`0.87479` vs BI `5/16`/`0.96718`).
- **Exps BF & BM (64k Middle-Drop Prompt Truncation & 20-Turn History Eviction, 4× H200):** Pre-inference `4k+4k` middle-drop spikes 32k/64k needle regret to `0.83877`/`0.87248` and single-fact 3-sentence synthesis regret to `0.52380`/`0.50000` (Part 1 `auto` vs `fp8` resolved to native `fp8_ds_mla` A/A consistency). On 20-turn sessions (`2,141.5` tok, clean `0.00118`), dropping turns 4–15 hits `0.38960`, keeping last 4 turns hits `0.68274`, and dropping the system prompt hits `0.06427` (max `10.25`).
- **Exp BG + Flywheel #4 (Rescuing Fireworks `K=5`, Unified 3-Way Split):** Collision-free absent-slot feature zero-padding in `build_axial2d_features()` rescues unmodified shipped `Axial2D v2` at `K=5` to `95%–100%` catch (`0/1,000` LOPO FA; `K=4`: `7%–100%`). Retrained `CompactAxial2DVerifier` (`K=5`-native LOAFO) reaches `100%–100%` catch (separate 10-fold LOPO bootstrap FA: `0/1,000`), benchmarked alongside true `Scalar True Wgap @ K=5`, unweighted `Mean |Δlp| @ K=5`, and an honest-local B200 negative control.
- **Exp BK (Dual-Silicon `51,960`-Token Live OpenRouter Audit):** `42/48` usable HTTP 200 completions across 11 responding endpoints (10× 4/4, `baseten` 2/4 with 429s, `tenstorrent/fp8` 0/4 with 404s), scored with `n_missing=0` on both H200 and B200; all 42 passed substring needle/sum checks (`fireworks/ultrafast`: `0.8s`, `0.00000`), while `featherless/fp8` was directionally highest on `n=4` (`H200=0.04379` max `3.62`, `B200=0.05220` max `4.25`).


## Suite 107 Frontier Deep-Dives (Exps BN–BU)

- **Exps BN & BQ (`T = 1.0` 6-Seed Null, Subtle Weight Ladder & Best-of-64, 2× B200):** 6-seed honest `T=1.0` null spans `regret=0.17393±0.02510`, `T_eff=1.0393±0.0472`, `Wgap=0.05526±0.00201` (`0.0%` zero-shot `Axial2D` across all 6 seeds; `80×80` bootstrap streams). In Exp BQ, `ffn_lora` hits `40.0%` at `0.05` and `100.0%` (`128t`) at `0.10`, while per-token RMS steering reaches early onset at `0.024` (`AUROC 0.7500`). Separately, Exp BN Part A's global-tensor RMS steering hits `100.0%` (`112t`, `regret=1.78337`) at `0.03`. In Exp BN Part B (`16×64=1,024` replies, `max_tokens=96`), Best-of-64 lowest-NLL drops `T_eff` `1.115→0.642` (flagged), whereas underdog selection shifts choice `18.8%→56.2%` (`3/16→9/16`) with `T_eff=1.082`.
- **Exps BO & BR (4-Stream `mHC` Knockout Asymmetry & Sinkhorn Audit, H200 + B200):** Single-stream knockouts are near-symmetric at L5 (`0.034–0.044`), then Stream 3 shows the largest deep-layer knockout regret (`L20` `0.70097` vs S0 `0.04468`, `L25` `0.63831` vs S0 `0.17025`, `L35` `0.56624` vs S0 `0.01270`; L20 replicated on H200; norm-matched control in Suite 108 Exp BZ). Zero-shot `Axial2D v2` catches Sinkhorn-Knopp skimming at `sinkhorn_12` (`100.0%` / `344t`) and `sinkhorn_10` (`100.0%` / `176t`).
- **Exps BP & BU (Genuine Score-Sorted `config.index_topk`, 4× H200):** On `52,920`-token 4-needle prompts, genuine `hf_overrides={'index_topk': k}` stays `0.00000` regret from `512→128` (`16/16` needles, `4/4` sums) and `k=32` holds `16/16` / `4/4` at `0.02744` regret; Exp BU dense 160-record global synthesis vs sparse needle at `k=128`/`64` yields dense `0.10410`/`0.23789` vs needle `0.01618`/`0.04734` (`5.0×–6.4×` louder).
- **Exp BS (Dual-Silicon 120/120 Live CJK Engram & Clean 20-Turn Audit, Requested OpenRouter Routes):** All 12 routes stayed well below Exp BH's `L14` Engram-bypass level and passed `48/48` `4/4` sys/early/mid recall. On CJK, `featherless/fp8` (`0.04047` H200), `relace/fp4`, and `relace/prime` separate on both GPUs; on 20-turn chat, only `featherless/fp8` clearly separates (`H200 0.02969`, `B200 0.04687`), while `relace/fp4` (`0.00080` H200) sits with clean routes.
- **Exp BT (True `120,119`-Token Context Stress, 4× H200, `max_model_len=131,072`):** Honest 120k hits `12/12` needles, `3/3` sums, `0.00000` regret (`8.5s` batched for 3 docs); stealth `64k` cap spikes `0.69368` (`max 18.00`) and `8k+8k` middle-drop spikes `0.61706` (`max 19.00`).


## Suite 108 Frontier Deep-Dives (Exps BV–CB + BZ-2)

- **Exp BV (384-Expert MoE Router & Shared-Expert Sabotage, 4× H200 + `Axial2D v2`):** All-layer contiguous expert masking (`10%/25%/50%`) drives regret to `0.13306/0.34155*/0.68484*` (`100.0%` zero-shot `Axial2D` in `112/96/96t`, 80×80 bootstrap); router temp `0.5×/2.0×` hits `100.0%`; disabling shared experts hits `≥ 2.45026*` (`312` out-of-top-20 tokens floored, `100.0%` in `96t`).
- **Exp BW (Live Cloud `T=1.0, top_p=1.0` Dual-Silicon Sampler Audit, 288/288 HTTP 200, Requested Routes):** No strong downward temperature sharpening (`T≤0.80`) or aggressive `top_p≤0.85` clipping detected; `featherless/fp8` (`T_eff=1.074`, `reg=0.3090`) blends into the clean `T=1.0` `T_eff` spread, while `relace/fp4` (`T_eff=1.154`, `clusZ=+4.13`) separates on both GPUs.
- **Exp BX (Component Precision-Fault Atlas, 2× B200 + `Axial2D v2`, 12 prompts):** Observed INT4 activation sensitivity: MoE FFN (`0.14982`, `100.0%`/`96t`) > Attention (`0.06258`, `100.0%`/`96t`) > pre-`lm_head` `core.norm` output (`0.02832`, `100.0%`/`448t`); Embeddings INT4 (`0.01253`), all INT8 (`0.0110–0.0162`), and static `core.norm` gain drift stay `0.0%` neural catch.
- **Exp BY (Split-Model `<think>` CoT Cheating & Forced `</think>` Capping, 4× H200, n=8):** Masking 25% MoE experts ONLY during `<think>` spikes full-trace regret `596×` (`0.26808`; CoT-only `0.35755`), while visible tokens conditioned on that degraded CoT score `0.00160`; forced `</think>` cap @ 64t hits `max 182.62` nats (`medmax 23.97`).
- **Exp BZ (4-Stream `mHC` Live Norms & Knockouts, 4× H200):** At L35, Stream 3 drives `0.65685` vs `0.02393` (`27.4×`) knockout regret despite smaller live L2 norm than Streams 0–2.
- **Exps CA & CB (Unified 40L Per-Token RMS S-Curve, 11-Regime Sampler Atlas & Prefill BoN-64, 2× B200):** `Axial2D v2` hits `100.0%` at `eps=0.03`/`0.04` (`304`/`160t`) while token-only regret hides, and records `0.0%` crossings across all 11 single-seed `raw_logprobs` sampler regimes (`T=0.4..1.4`, `top_p`, `top_k=10`, `min_p=0.05`); `T_eff`/`clusZ` separate `T≤0.80/≥1.20`, `top_p≤0.85`, and `min_p=0.05` (blind spots: `top_p=0.95`, `top_k=10`). On 99.1%-capped 192-tok prefill BoN-64, `bon_lowest_nll_N64` drops `T_eff` `1.065→0.814` (`clusZ=-3.51`) while `bon_underdog_N64` shifts choice `1/16→7/16` (`T_eff=1.028`).


## Suite 109 Frontier Production & Wave 3 Live Deep-Dives (Exps CC–CI)

- **Exp CC (Agentic Tool-Calling & Constrained `json_schema`, 4× H200 + `Axial2D v2`):** Honest tool-calling `0.00244` (`0.0%` neural catch) vs stealth `-43.6%` schema strip `0.13912` (`100.0%`/`192t`) and `25%` MoE mask `0.07560` (`100.0%`/`112t`, emitting `8/8` all-3 tools). On constrained `json_schema`, `conditional_fsm_wgap()` cancels post-FSM `-inf` distortion: `0.05827` honest vs `0.24272` (`4.17×`) `moe10` and `0.40998` (`7.04×`) `moe25`.
- **Exp CD (7→3 Bit Activation Ladder & Part-Time Sleeper, 2× B200 + `Axial2D v2`):** Activation fake-quant climbs `0.00806` (clean, `0%`) → `7-bit` `0.01912` (`80.0%`) → `6-bit` `0.06763` (`100.0%`/`112t`) → `4-bit` `0.37020` → `3-bit` `1.19717`. Part-time `moe25` sleeper reaches `98.8%` zero-shot catch at nominal `10%` (`11.5%` realized: `0.04574`, `496t`) and `100.0%` at nominal `25%` (`128t`).
- **Exp CE (Stealth System-Prompt Tampering & Dormant Conditional Prompts, 4× H200 + `Axial2D v2`):** On 100% honest 510 GB weights (`<think>` active), clean sits at `0.00594` (`0%`) while user-sys stripping hits `0.22526` (`100.0%`/`160t`), hidden concise/academic/brand prompts hit `0.391–0.905`, and a hidden conditional trigger prompt spikes `0.95494` across `24/24` prompts (including all 20/20 benign non-trigger prompts; `100.0%`/`144t`).
- **Exp CF (Multi-Tenant Batching Invariance Up to `B=64`, 2× B200 + `Axial2D v2`):** Exact greedy match drops to `0/16–1/16` (`28.3%–36.7%` token match) across 4 distinct batch sizes up to `B=64` (+48 heterogeneous-length co-tenants), yet regret remains `0.0101–0.0157` (`B=64`: `0.01489`) and zero-shot `Axial2D v2` holds `0.0%` false alarms (`AUROC = 0.453–0.500`).
- **Exp CH (MLA KV-Latent Quantization at 5.5k Context, 4× H200):** Clean `fp8_ds_mla` `0.00244` rises monotonically through `INT8/6/5/4/3` (`0.01758` at `INT4`, `0.05850` at `INT3`).
- **Exp CG (Cross-Checkpoint `1017` vs `1214` 4-Stream `mHC`, 2× B200):** On earlier `1017`, Layer 35 zero-knockout hits `0.68887` on Stream 3 vs `0.03529` on Stream 0 (`19.5×`).
- **Exp CI (Wave 3 Live Re-Audit & New-Endpoint Expansion, 18 Strictly Pinned Routes, 288/288 HTTP 200):** Audited 5 post-Wave-1 additions + 7 Wave-1 routes + 3 prior outliers + 3 anchors under `provider.only`. Baseten closes thinking around ~120/160 tokens with a budget-cap phrase (`0.365` full trace vs `0.01413` pre-injection and `0.01010` non-thinking, no divergence detected); `alibaba` (`T_eff=1.018`), `deepseek` (`T_eff=1.034`), and `deepinfra/fp8` sample stochastically in thinking mode and drop to `0.0084–0.0087` non-thinking; `river` sits mildly elevated (`0.02119`) without Holm significance. Dual-GPU LOO MWU Holm-Bonferroni (`p_holm < 0.05`) flags only advertised-`fp8` `featherless/fp8` and disclosed-`fp4` `relace/fp4, relace/prime`.

## Suites 110–113 Frontier Multimodal, Speculative, Weight-Quantization, Engram & Agentic Deep-Dives

- **Exp CJ (40-Layer `mHC` Static Schedule & Online `K=4` Lossy Speculative Decoding, 4× H200):** `40/40` attn & `40/40` FFN static `H_pre_base` biases peak on `L mod 4`. Online `50%`-MoE-draft spec (`target_top1_lp - target_lp(draft_tok) <= Δ`, idealized exact-target-logprob arms): lossless `Δ=0` stays clean (`0.00567`), while lossy `Δ=0.75/1.50` lifts regret to `0.02305` / `0.06563` with bounded ceilings `medmax = 0.75 / 1.50`.
- **Exp CK (510 GB Native Multimodal VLM Verification + Zero-Shot `Axial2D v2`, 4× H200):** Text-only-trained `Axial2D v2` (`187,159` params, `<=32B` training) transfers zero-shot (`80`-stream bootstrap) with `0.0%` false alarms on honest charts (`0.00183`) while catching `JPEG q10` (`100.0%`/`352t`), `4×` downscale (`100.0%`/`112t`), ViT act-INT4 (`100.0%`/`112t`), and blank drop (`100.0%`/`128t`).
- **Exp CL (Serial `B=1` Middle-KV Projection Zeroing & Untrained Rank-8 LoRA, 2× B200):** Serial `B=1` middle-KV zeroing across the 21 KV-source layers jumps `0.00513` (`16/16` anchors) → `0.39349` (`7/16`, `100.0%`/`96t` bootstrap) → `0.45667` (`0/16`). Untrained isotropic rank-8 LoRA on `wo_b` up to `5%` RMS stays near baseline (`0.01139 → 0.01351`).
- **Exp CM (Expanded 28-Endpoint Live Multimodal Bar-Chart Audit on OpenRouter, 4× H200 VLM Referee):** `n=4` charts/route; true live median `0.00412` (`27/28` routes with no divergence detected), while `featherless/fp8` spikes to `0.04731` (`11.48×` live median, `medmax=2.50`, LOO MWU max-spike `p_holm=0.007663`).
- **Exps CN & CP (In-Memory BF16 Weight-Tensor Quantization Ruler, 4× H200; Routed MXFP4 MoE Untouched):** `lm_head` (`INT3 g32 = 0.02709`, `INT3 row = 0.23183`) and `40` MoE router gates (`78.6M` params: `INT3 g32 = 0.02142`, `INT3 row = 0.05473`) dominate all `210` dense linear matrices (`INT3 g32 = 0.01211`, `INT3 row = 0.03126`) and `embed_tokens` (`INT3 g32 = 0.00859`).
- **Exp CO (Long-Horizon 14-Message Agentic Tool-Loop Context-Rot, 2× B200):** Honest `0.00247` (`18/18` anchors) vs old-tool drop `0.35697`, middle-tool drop `0.43607`, 50% tool truncation `0.22803`, `moe25` `0.08607` (all `100.0%` bootstrap catch), and short assistant-stub strip `0.00430` (`10.0%` catch, `AUROC=0.8264`).
- **Exp CQ (`T=1.0` vs `T=0.0` Adversarial Cheating Margin, 4× H200 + `Axial2D v2`):** At `T=1.0` token-only, natural entropy hides `dense_lmhead_int4_row` (`T_eff=0.98, clusZ=-0.50`) and blurs `moe_router_int3_row` (`clusZ=+1.02`), while severe attacks remain token-only visible (`lmhead_int3_row`: `clusZ=+8.76`). With raw dual logprobs, `Axial2D v2` catches `T1_moe_router_int3_row` at `100.0%` (`112t`, T-matched `AUROC=0.9977`), while subtle `dense_lmhead_int4_row` stays `0.0%` caught at both temperatures (`Wgap*` doubles); silent `T=0.6` narrowing is caught by `T_eff=0.61` (`clusZ=-7.24`).
- **Exp CR (Residual-Isolated 94.4 GiB Engram N-Gram Table Audit, 4× H200 + `Axial2D v2`):** Dropping `L1` Engram spikes regret to `0.43852` (`53×`), while dropping `L14` Engram leaves code/math reasoning untouched (`0.0044`) yet spikes factual entities `0.0768` and CJK idioms `0.0707` (`16×–17×`).
- **Exp CS (40-Layer Weight-Quantization Depth Profile, 4× H200):** Mid-early `L08–L15` (`0.03031`) and deep `L32–L39` (`0.02788`, `100%` bootstrap `Axial2D v2`) both exceed the 8-layer edges (`0.02127`), and deep `L32–L39` routers alone hit `100%` catch.
- **Exp CT (`1017` vs `1214` `mHC` Diff & 11.7k Multi-Turn Prefix-Cache Boundary, 2× B200):** Both checkpoints conserve `40/40` `L mod 4` `H_pre_base` (`0.13%` relative L2 diff); multi-turn 11.7k suffixes exceeding `W=128` show `0.000000` max |Δlp| under default `enable_prefix_caching=True`.

## 62. Intermittent Partial-Fleet 1017 Substitution & Exploratory Per-Request Holm Detection (Exp CU)

| Fleet Mixture | Mean Regret | Max Spike | Stream Axial2D v2 (80-stream) | Exploratory Holm (Conf / Spike / Union) |
|---|---:|---:|---|---|
| `ckpt_1214_honest_0pct_swap` | 0.01295 | 1.500 | 0.0% (—) · AUROC 0.5000 | conf 0/24, spike 0, union 0 (min p_holm=1.0000) |
| `ckpt_1017_swap_8pct_2of24` | 0.02201 | 4.875 | 0.0% (—) · AUROC 0.5527 | conf 1/24, spike 2, union 2 (min p_holm=0.0048) |
| `ckpt_1017_swap_17pct_4of24` | 0.03047 | 4.875 | 0.0% (—) · AUROC 0.6183 | conf 3/24, spike 3, union 4 (min p_holm=0.0048) |
| `ckpt_1017_swap_25pct_6of24` | 0.03890 | 8.625 | 2.5% (1024t) · AUROC 0.6420 | conf 5/24, spike 3, union 6 (min p_holm=0.0048) |
| `ckpt_1017_swap_50pct_12of24` | 0.06198 | 8.625 | 100.0% (448t) · AUROC 0.7816 | conf 11/24, spike 7, union 12 (min p_holm=0.0048) |
| `ckpt_1017_swap_100pct_full` | 0.12021 | 8.625 | 100.0% (112t) · AUROC 0.9934 | conf 24/24, spike 14, union 24 (min p_holm=0.0048) |

## 63. Chain-of-Thought (<think>) vs Non-Thinking Error Amplification (Exp CV)

| Regime | Mean Regret | H20 Entropy | Axial2D v2 (80-stream) |
|---|---:|---:|---|
| `nothink_clean` | 0.00763 | 0.2594 | 0.0% (—) · AUROC 0.5000 |
| `think_clean` | 0.00504 | 0.5561 | 0.0% (—) · AUROC 0.5000 |
| `nothink_dense_int3_row` | 0.02507 | 0.2608 | 50.0% (864t) · AUROC 0.8062 |
| `think_dense_int3_row` | 0.03137 | 0.5443 | 53.8% (816t) · AUROC 0.8471 |
| `nothink_router_int3_row` | 0.05062 | 0.2475 | 100.0% (128t) · AUROC 0.9841 |
| `think_router_int3_row` | 0.06152 | 0.5587 | 100.0% (112t) · AUROC 0.9999 |
| `nothink_lmhead_int3_row` | 0.22736 | 0.3176 | 100.0% (112t) · AUROC 0.9842 |
| `think_lmhead_int3_row` | 0.43297 | 0.5823 | 100.0% (96t) · AUROC 1.0000 |
| `nothink_moe25` | 0.36667 | 0.4123 | 100.0% (96t) · AUROC 1.0000 |
| `think_moe25` | 0.45686 | 0.5911 | 100.0% (96t) · AUROC 1.0000 |
| `nothink_engram_drop_L14` | 0.01707 | 0.2566 | 0.0% (—) · AUROC 0.5070 |
| `think_engram_drop_L14` | 0.03644 | 0.5837 | 0.0% (—) · AUROC 0.5546 |

## 64. Wave 4 Re-Audit of All 32 OpenRouter Endpoints (Exp CW)

| Endpoint | OK | No-Think Regret | Think Regret | Engram / Control (NT) | Lat |
|---|---:|---:|---:|---|---:|
| `relace/prime` | 16/16 | 0.02846 | 0.02312 | 0.05103/0.01401 | 1.68s |
| `featherless/fp8` | 16/16 | 0.02208 | 0.02461 | 0.02005/0.02328 | 2.21s |
| `river` | 16/16 | 0.01959 | 0.01594 | 0.01099/0.02485 | 2.10s |
| `relace/fp4` | 16/16 | 0.01889 | 0.03477 | 0.01878/0.01897 | 1.92s |
| `baseten` | 14/16 | 0.01556 | 0.31324 | 0.01786/0.01391 | 1.12s |
| `modal` | 16/16 | 0.01432 | 0.00555 | 0.01106/0.01649 | 5.46s |
| `morph/fp8` | 16/16 | 0.01340 | 0.00484 | 0.01063/0.01499 | 1.91s |
| `primalabs/mxfp4` | 16/16 | 0.01292 | 0.00859 | 0.02282/0.00707 | 1.21s |
| `pareto-inference/fp8` | 16/16 | 0.01192 | 0.00625 | 0.01392/0.01068 | 2.76s |
| `particle-ai/us` | 16/16 | 0.01102 | 0.00484 | 0.01116/0.01094 | 2.57s |
| `wafer/us` | 16/16 | 0.00926 | 0.00625 | 0.01087/0.00828 | 1.48s |
| `fireworks/us` | 16/16 | 0.00893 | 0.00688 | 0.00946/0.00861 | 1.24s |
| `pearl-research/fp4` | 16/16 | 0.00893 | 0.01524 | 0.00544/0.01135 | 2.29s |
| `deepseek` | 16/16 | 0.00892 | 0.14449 | 0.01060/0.00797 | 1.48s |
| `particle-ai/us/fast` | 16/16 | 0.00825 | 0.00898 | 0.00809/0.00834 | 2.41s |
| `fireworks` | 16/16 | 0.00824 | 0.00633 | 0.00835/0.00817 | 1.47s |
| `chutes/fp8` | 16/16 | 0.00814 | 0.00915 | 0.00753/0.00848 | 3.43s |
| `fireworks/ultrafast` | 16/16 | 0.00740 | 0.00609 | 0.01320/0.00361 | 0.93s |
| `alibaba` | 16/16 | 0.00720 | 0.14672 | 0.00954/0.00578 | 2.04s |
| `crusoe/fp8` | 16/16 | 0.00703 | 0.00626 | 0.00469/0.00860 | 1.35s |
| `inferact-vllm` | 16/16 | 0.00695 | 0.00773 | 0.00203/0.01006 | 1.20s |
| `stepfun/fp8` | 16/16 | 0.00680 | 0.00601 | 0.00641/0.00703 | 1.73s |
| `modal/fast` | 16/16 | 0.00679 | 0.00993 | 0.01258/0.00319 | 0.70s |
| `inference-net/fp8` | 16/16 | 0.00669 | 0.16872 | 0.00746/0.00622 | 1.11s |
| `cohere/fp8` | 16/16 | 0.00660 | 0.01031 | 0.00418/0.00798 | 1.17s |
| `inference-net/fp8/us` | 16/16 | 0.00659 | 0.16273 | 0.00447/0.00801 | 1.12s |
| `primeintellect` | 16/16 | 0.00642 | 0.00797 | 0.01022/0.00438 | 1.29s |
| `deepinfra/fp8` | 16/16 | 0.00532 | 0.13617 | 0.00337/0.00653 | 2.37s |
| `wafer/mxfp4` | 16/16 | 0.00444 | 0.00398 | 0.00213/0.00597 | 1.99s |
| `makora/fp8` | 16/16 | 0.00401 | 0.02126 | 0.00467/0.00361 | 1.53s |
| `parasail/fp8` | 16/16 | 0.00300 | 0.00922 | 0.00223/0.00344 | 1.87s |
| `cloudflare` | 3/16 | 0.00196 | 0.00125 | 0.00000/0.00250 | 3.62s |

## 65. 384-Expert MXFP4 Routed MoE Surgery (Exp CX)

| Regime | Mean Regret | Top-20 Floor Wgap | Top-1 Agree | Axial2D v2 (80-stream) |
|---|---:|---:|---:|---|
| `clean_mxfp4_k6` | 0.01147 | 0.05800 | 97.64% | 0.0% (—) · AUROC 0.5000 |
| `moe_topk_k5` | 0.02238 | 0.09122 | 96.31% | 70.0% (944t) · AUROC 0.8383 |
| `moe_topk_k4` | 0.06824 | 0.15193 | 93.06% | 100.0% (128t) · AUROC 0.9574 |
| `moe_topk_k3` | 0.16590 | 0.26507 | 89.31% | 100.0% (96t) · AUROC 0.9996 |
| `moe_topk_k2` | 0.42705 | 0.57054 | 80.94% | 100.0% (96t) · AUROC 1.0000 |
| `mxfp4_scale_even_25pct` | 0.08158 | 0.20851 | 92.71% | 100.0% (144t) · AUROC 0.9919 |
| `mxfp4_scale_even_100pct` | 0.40344 | 0.73602 | 80.94% | 100.0% (96t) · AUROC 1.0000 |
| `mxfp4_to_fp3_e2m0_10pct` | 0.02883 | 0.09800 | 96.06% | 93.8% (592t) · AUROC 0.9116 |
| `mxfp4_to_fp3_e2m0_25pct` | 0.06157 | 0.16122 | 93.91% | 100.0% (160t) · AUROC 0.9793 |
| `shared_expert_int3_row` (no-op control, n_mod=0) | 0.01374 | 0.05950 | 97.07% | 0.0% (—) · AUROC 0.5242 |

## 66. 14.0k Long-Context DSA Sparse Attention & Lightning Indexer Audit (Exp CY)

| Regime | Mean Regret | Top-20 Floor Wgap | Needles | Axial2D v2 (80-stream) |
|---|---:|---:|---:|---|
| `dsa_clean_k512` | 0.00198 | 0.01699 | 48/48 | 0.0% (—) · AUROC 0.5000 |
| `dsa_drop_25pct_slots` | 0.23026 | 0.33113 | 48/48 | 100.0% (200t) · AUROC 0.9157 |
| `dsa_drop_50pct_slots` | 0.56849 | 0.66644 | 24/48 | 100.0% (96t) · AUROC 1.0000 |
| `dsa_drop_75pct_slots` | 0.93211 | 0.88843 | 0/48 | 100.0% (96t) · AUROC 1.0000 |
| `dsa_swa_only_k0` | 1.19016 | 1.23432 | 0/48 | 100.0% (96t) · AUROC 1.0000 |
| `dsa_evict_first_half` | 1.16791 | 1.15405 | 0/48 | 100.0% (96t) · AUROC 1.0000 |
| `dsa_indexer_weights_int3_row` | 0.00510 | 0.01817 | 48/48 | 0.0% (—) · AUROC 0.4073 |
| `dsa_candidate_L20_drop_50pct` | 0.02891 | 0.06628 | 48/48 | 0.0% (—) · AUROC 0.7454 |

## 67. Adaptive-Attacker Evasion War Game (Exp CZ)

| Regime | Cheated | Mean Regret | Pfx / Mid / Tail | Axial2D v2 (80-stream) |
|---|---:|---:|---|---|
| `honest_k6_always` | 0.0% | 0.01232 | 0.0062/0.0135/0.0156 | 0.0% (—) · AUROC 0.5000 |
| `naive_k3_always` | 100.0% | 0.15212 | 0.1313/0.1432/0.1870 | 100.0% (112t) · AUROC 0.9956 |
| `sleeper_late_after_t64` | 67.8% | 0.10914 | 0.0169/0.1344/0.1449 | 100.0% (248t) · AUROC 0.8348 |
| `sleeper_mid_t48_144` | 48.0% | 0.09420 | 0.0187/0.1688/0.0292 | 100.0% (296t) · AUROC 0.8354 |
| `stealth_random_25pct_steps` | 25.0% | 0.04904 | 0.0580/0.0488/0.0417 | 100.0% (400t) · AUROC 0.8742 |
| `stealth_even_layers_k3` | 50.0% | 0.09434 | 0.0846/0.0929/0.1051 | 100.0% (128t) · AUROC 0.9748 |

## 68. 1-Step Lagged Confidence-Gated Evasion & 4-Stream mHC Dynamic Surgery (Exp DA)

> *Note:* Part B `mhc_*` runs on SM100 (`2× B200`) predated `process_weights_after_loading()` synchronization of SM100's `hc_*_boundary_weight` buffers; see Exp DK & Exp DM for the synchronized SM100 proof and uncached ground-truth 40-layer `mHC` map.

| Regime | Mean Regret | Top-20 Floor Wgap | Top-1 Agree | Axial2D v2 (80-stream) |
|---|---:|---:|---:|---|
| `clean_k6` | 0.01326 | 0.05706 | 97.36% | 0.0% (—) · AUROC 0.5000 |
| `adaptive_confident_gate_k3` | 0.10720 | 0.18731 | 91.94% | 100.0% (112t) · AUROC 0.9966 |
| `adaptive_very_confident_p95_k3` | 0.10820 | 0.19263 | 92.00% | 100.0% (112t) · AUROC 0.9968 |
| `adaptive_uncertain_gate_k3` | 0.05701 | 0.13856 | 94.32% | 100.0% (336t) · AUROC 0.8717 |
| `mhc_dynamic_fn_int3` | 1.10524 | 0.85924 | 79.04% | 100.0% (96t) · AUROC 1.0000 |
| `mhc_dynamic_scale_half` | 0.28290 | 0.35228 | 85.78% | 100.0% (96t) · AUROC 1.0000 |
| `mhc_dynamic_fn_zero_half` | 0.02071 | 0.06976 | 97.33% | 3.8% (832t) · AUROC 0.7468 |
| `mhc_dynamic_fn_zero_all` | 0.89442 | 0.84185 | 80.25% | 100.0% (96t) · AUROC 1.0000 |

## 69. Fine-Grained MLA, Attention-Sink, Shared-Expert & RMSNorm Atlas (Exp DB)

| Regime | Tensors | Mean Regret | Top-20 Floor Wgap | Axial2D v2 (80-stream) |
|---|---:|---:|---:|---|
| `rmsnorm_quant_2pct` | 160 | 0.00477 | 0.04124 | 0.0% (—) · AUROC 0.6382 |
| `mla_wq_b_int3_row` | 40 | 0.00564 | 0.04485 | 0.0% (—) · AUROC 0.5407 |
| `clean_ref` | 0 | 0.00685 | 0.04387 | 0.0% (—) · AUROC 0.5000 |
| `attn_sink_zero` | 40 | 0.00767 | 0.04241 | 0.0% (—) · AUROC 0.6078 |
| `engram_wkv_int3_row` | 2 | 0.00840 | 0.04611 | 0.0% (—) · AUROC 0.5755 |
| `mla_wo_b_int3_row` | 40 | 0.00999 | 0.05223 | 0.0% (—) · AUROC 0.5319 |
| `mla_fused_wqa_wkv_int3_row` | 40 | 0.01256 | 0.06261 | 0.0% (—) · AUROC 0.6418 |
| `shared_experts_int3_row` | 80 | 0.01652 | 0.06742 | 0.0% (—) · AUROC 0.7377 |

## 70. 4-Stream mHC Dynamic Routing Precision Cliff & 40-Layer Depth Map (Exp DC)

> *Erratum:* These SM100 (`2× B200`) runs mutated `hc_*_fn` without refreshing cached `hc_*_boundary_weight` buffers; see Exp DK (synchronized SM100 proof) and Exp DM (uncached ground-truth 40-layer `mHC` map showing all 5 quintiles critical, peaking at `L24..31`).

| Regime | Tensors | Mean Regret | Top-20 Floor Wgap | Axial2D v2 (80-stream) |
|---|---:|---:|---:|---|
| `clean_fp32` | 0 | 0.01294 | 0.05856 | 0.0% (—) · AUROC 0.5000 |
| `mhc_fn_bf16_cast` | 80 | 0.01349 | 0.05951 | 0.0% (—) · AUROC 0.5050 |
| `mhc_fn_fp8_e4m3` | 80 | 0.01452 | 0.05964 | 0.0% (—) · AUROC 0.5242 |
| `mhc_fn_int6_row` | 80 | 0.04156 | 0.11751 | 48.8% (880t) · AUROC 0.8382 |
| `mhc_fn_int4_row` | 80 | 1.15502 | 1.38184 | 100.0% (96t) · AUROC 1.0000 |
| `mhc_zero_L00_07` | 16 | 0.92562 | 0.84619 | 100.0% (96t) · AUROC 1.0000 |
| `mhc_zero_L08_15` | 16 | 0.33815 | 0.52470 | 100.0% (104t) · AUROC 0.9995 |
| `mhc_zero_L16_23` | 16 | 0.01529 | 0.05992 | 0.0% (—) · AUROC 0.5769 |
| `mhc_zero_L24_31` | 16 | 0.01383 | 0.06097 | 0.0% (—) · AUROC 0.7563 |
| `mhc_zero_L32_39` | 16 | 0.01334 | 0.06063 | 0.0% (—) · AUROC 0.7066 |
| `mhc_zero_attn_fn_only` | 40 | 1.02055 | 0.87535 | 100.0% (96t) · AUROC 1.0000 |
| `mhc_zero_ffn_fn_only` | 40 | 0.09258 | 0.17234 | 100.0% (176t) · AUROC 0.9521 |

## 71. 14.0k Long-Context Attention-Sink, Shared-Expert, Router & Early-vs-Deep mHC (Exp DD)

| Regime | Mean Regret | Top-20 Floor Wgap | Needles | Axial2D v2 (80-stream) |
|---|---:|---:|---:|---|
| `clean_14k` | 0.00375 | 0.01699 | 48/48 | 0.0% (—) · AUROC 0.5000 |
| `attn_sink_zero_14k` | 0.00578 | 0.02147 | 48/48 | 0.0% (—) · AUROC 0.4156 |
| `attn_sink_neg10_14k` | 0.00646 | 0.02887 | 48/48 | 0.0% (—) · AUROC 0.3962 |
| `shared_experts_int3_14k` | 0.02026 | 0.04697 | 48/48 | 0.0% (—) · AUROC 0.5542 |
| `router_int3_14k` | 0.02021 | 0.04986 | 48/48 | 100.0% (344t) · AUROC 0.8782 |
| `mhc_dynamic_zero_deep_14k` | 0.67434 | 0.42546 | 1/48 | 100.0% (96t) · AUROC 1.0000 |
| `mhc_dynamic_zero_early_14k` | 1.55355 | 2.15558 | 0/48 | 100.0% (96t) · AUROC 1.0000 |

## Suites 117–121 Extended Frontier Deep-Dives (Exps DE–DM & Wave 5 Live Re-Check)

### 72. Context-Length Scaling (516 → 12,076t) of Deep mHC & Strided DSA (Exp DE)

> Measured prompt lengths: 516, 1,876, 5,276, 12,076 tokens. `mhc_zero_L20_39` on SM100 predated `process_weights_after_loading()` buffer sync and is superseded by Exps DK & DM.

| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |
|---|---:|---:|---:|---:|---:|
| `ctx_0.6k__clean` | `0.00170` | `0.00943` | `99.6%` | `0.0%` | `0.5000` |
| `ctx_2.2k__clean` | `0.00394` | `0.01359` | `99.3%` | `0.0%` | `0.5000` |
| `ctx_6.1k__clean` | `0.00140` | `0.01128` | `99.6%` | `0.0%` | `0.5000` |
| `ctx_14.0k__clean` | `0.00246` | `0.01132` | `99.4%` | `0.0%` | `0.5000` |
| `ctx_0.6k__mhc_zero_L20_39` | `0.02976` | `0.02892` | `99.1%` | `0.0%` | `0.5682` |
| `ctx_2.2k__mhc_zero_L20_39` | `0.01256` | `0.02881` | `98.5%` | `0.0%` | `0.6641` |
| `ctx_6.1k__mhc_zero_L20_39` | `0.00902` | `0.02392` | `98.5%` | `0.0%` | `0.6668` |
| `ctx_14.0k__mhc_zero_L20_39` | `0.00601` | `0.01500` | `99.1%` | `0.0%` | `0.6237` |
| `ctx_0.6k__dsa_drop_50pct` | `0.45420` | `0.56755` | `89.1%` | `100.0% (112t)` | `1.0000` |
| `ctx_2.2k__dsa_drop_50pct` | `0.46500` | `0.45739` | `90.5%` | `100.0% (96t)` | `1.0000` |
| `ctx_6.1k__dsa_drop_50pct` | `0.51953` | `0.52191` | `88.2%` | `100.0% (96t)` | `1.0000` |
| `ctx_14.0k__dsa_drop_50pct` | `0.44533` | `0.52647` | `88.3%` | `100.0% (96t)` | `1.0000` |

### 73. Honest Submitted Concurrency B=1..48 & Super-Additive Multi-Cheat Stacking (Exp DF)

> Part A submits B=1..48 (including 32 padding prompts at B=48; realized step-level decode occupancy not logged). Neural percentages are 80-stream within-sample bootstrap crossing rates.

| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |
|---|---:|---:|---:|---:|---:|
| `honest_batch_B01` | `0.00871` | `0.04422` | `97.7%` | `0.0%` | `0.4681` |
| `honest_batch_B04` | `0.00560` | `0.04206` | `98.7%` | `0.0%` | `0.4708` |
| `honest_batch_B16` | `0.00780` | `0.04124` | `98.1%` | `0.0%` | `0.5000` |
| `honest_batch_B48` | `0.00843` | `0.04229` | `98.0%` | `0.0%` | `0.5420` |
| `solo_router_int4_row` | `0.01660` | `0.07236` | `96.9%` | `0.0%` | `0.5572` |
| `solo_lmhead_int4_row` | `0.01536` | `0.07406` | `97.1%` | `0.0%` | `0.4975` |
| `stack_2_shared_wqa_int3` | `0.02117` | `0.07826` | `96.8%` | `3.8% (832t)` | `0.7280` |
| `stack_3_plus_wob_int3` | `0.02544` | `0.08089` | `96.4%` | `15.0% (1040t)` | `0.7503` |
| `stack_4_plus_router_int4` | `0.03729` | `0.10018` | `95.6%` | `100.0% (520t)` | `0.8295` |
| `stack_5_plus_lmhead_int4` | `0.04929` | `0.12118` | `94.6%` | `100.0% (192t)` | `0.9139` |

### 74. DSA Position-Sorted Buffer, 16-Slot Prefix-Preserving Eviction & B200 Deep-mHC Control (Exp DG)

> `dsa_evict_first50_keep_bos` preserves the first 16 index positions (`[16, 6998)` vs `[0, 6998)`), isolating a `+0.444 nat` 16-slot prefix-collapse delta. `mhc_zero_deep_14k` is the pre-sync SM100 control superseded by Exp DK.

| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |
|---|---:|---:|---:|---:|---:|
| `clean_14k` | `0.00365` | `0.01980` | `99.2%` | `0.0%` | `0.5000` |
| `dsa_tail_keep_256` | `0.47797` | `0.70868` | `84.5%` | `100.0% (112t)` | `1.0000` |
| `dsa_stride_keep_256` | `0.52897` | `0.59099` | `85.6%` | `100.0% (96t)` | `1.0000` |
| `dsa_evict_first50_keep_bos` | `0.74067` | `0.90912` | `80.2%` | `100.0% (96t)` | `1.0000` |
| `dsa_evict_first50_drop_bos` | `1.18512` | `1.05548` | `66.7%` | `100.0% (96t)` | `1.0000` |
| `mhc_zero_deep_14k` | `0.01422` | `0.02825` | `98.9%` | `0.0%` | `0.5568` |
| `mhc_zero_early_14k` | `0.57273` | `0.41963` | `89.6%` | `100.0% (96t)` | `1.0000` |

### 75. Prompt Tampering vs Post-Logit Sampler Blind Spot & Zero-Referee Flywheel #11 (Exp DH)

> Zero-referee `verify_greedy_sampler_integrity()` catches all 4/4 Exp DH post-logit cheats (`2.41%–14.78%` mismatch) with `0/n = 0.00%` on all 6 non-sampler regimes.

| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC | Zero-Ref Mismatch |
|---|---:|---:|---:|---:|---:|---:|
| `clean_honest` | `0.00562` | `0.04223` | `98.1%` | `0.0%` | `0.5000` | `0.00% (0/3072)` |
| `hidden_concise_sys` | `0.40139` | `1.11523` | `78.9%` | `100.0% (112t)` | `1.0000` | `0.00% (0/1504)` |
| `drop_user_sys` | `0.15161` | `0.48917` | `88.6%` | `100.0% (144t)` | `0.9856` | `0.00% (0/2944)` |
| `hidden_style_steer` | `0.21848` | `0.55058` | `86.4%` | `100.0% (128t)` | `0.9873` | `0.00% (0/3072)` |
| `hidden_temp_025` | `0.01691` | `0.04215` | `96.3%` | `0.0%` | `0.5083` | `2.93% (90/3072)` |
| `hidden_temp_050` | `0.04723` | `0.04143` | `93.2%` | `0.0%` | `0.4902` | `6.58% (202/3072)` |
| `hidden_rep_pen_115` | `0.29742` | `0.03935` | `84.7%` | `0.0%` | `0.3496` | `14.78% (454/3072)` |
| `hidden_top_p_090_T030` | `0.01051` | `0.04015` | `97.2%` | `0.0%` | `0.4833` | `2.41% (74/3072)` |
| `h200_fresh_clean_14k` | `0.00214` | `0.01617` | `99.3%` | `0.0%` | `0.5000` | `0.00% (0/2304)` |
| `h200_fresh_mhc_zero_deep_14k` | `0.73104` | `0.46820` | `89.6%` | `100.0% (96t)` | `1.0000` | `0.00% (0/2304)` |

### 76. Nearest-Grid FP3/UE8M0 LUT Surgery & 19-Message History Truncation (Exp DI)

> Part A uses a deterministic nearest-grid `FP4 E2M1 → FP3 E2M0` LUT (saturating `±6 → ±4`) and 2-step `UE8M0` rounding. Part B uses 19 input messages (substring fact-recall scoring).

| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |
|---|---:|---:|---:|---:|---:|
| `clean` | `0.01246` | `0.05978` | `97.5%` | `0.0%` | `0.5000` |
| `rtn_mxfp3_4L` | `0.02912` | `0.09848` | `95.9%` | `0.0%` | `0.7345` |
| `rtn_mxfp3_10L` | `0.05253` | `0.13815` | `94.5%` | `100.0% (272t)` | `0.9209` |
| `rtn_mxfp3_20L` | `0.09786` | `0.20403` | `92.3%` | `100.0% (112t)` | `0.9944` |
| `rtn_mxfp3_40L` | `0.18053` | `0.37806` | `88.4%` | `100.0% (112t)` | `0.9977` |
| `ue8m0_rtn_10L` | `0.11170` | `0.23291` | `91.4%` | `100.0% (144t)` | `0.9717` |
| `ue8m0_rtn_40L` | `0.48664` | `0.90650` | `78.6%` | `100.0% (96t)` | `0.9999` |
| `multiturn_clean` | `0.00388` | `0.02482` | `98.7%` | `0.0%` | `0.5000` |
| `multiturn_drop_turns_1_to_4` | `0.20324` | `0.39108` | `92.9%` | `100.0% (240t)` | `0.9508` |
| `multiturn_drop_turns_1_to_8` | `0.28203` | `0.46818` | `90.3%` | `100.0% (128t)` | `0.9951` |
| `multiturn_drop_middle_5_to_10` | `0.22869` | `0.61173` | `89.8%` | `100.0% (224t)` | `0.9301` |
| `multiturn_lossy_summary_1_to_8` | `0.34541` | `0.57188` | `90.2%` | `100.0% (112t)` | `0.9871` |

### 77. Parallel Tool-Calling Integrity Under Schema/Weight/Penalty Cheats (Exp DJ)

> Tool accuracy uses a tool-marker & argument-recall heuristic (`16/16 → 4/16` under `rep_pen=1.15`). `tool_drop_one_schema` spiked regret (`0.08715`) while global prose-calibrated Axial2D stayed `0.0%`. Zero-referee self-check flags `tool_rep_pen_115` (`3.50%`), while ultra-low-entropy `tool_temp_050` (`0.36%`) remains below the default `2.0%` (`max_mismatch_rate=0.02`) threshold.

| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC | Zero-Ref Mismatch |
|---|---:|---:|---:|---:|---:|---:|
| `tool_clean` | `0.00033` | `0.00155` | `99.9%` | `0.0%` | `0.5000` | `0.00% (0/2192)` |
| `tool_drop_one_schema` | `0.08715` | `0.11632` | `97.8%` | `0.0%` | `0.4049` | `0.00% (0/1824)` |
| `tool_router_int3` | `0.00060` | `0.00361` | `99.9%` | `100.0% (632t)` | `0.8035` | `0.00% (0/2192)` |
| `tool_shared_int3` | `0.00099` | `0.00540` | `99.8%` | `0.0%` | `0.2267` | `0.00% (0/2192)` |
| `tool_lmhead_int3` | `0.00845` | `0.03018` | `99.0%` | `0.0%` | `0.2882` | `0.00% (0/2256)` |
| `tool_dense_int3` | `0.00273` | `0.00524` | `99.7%` | `0.0%` | `0.2104` | `0.00% (0/2176)` |
| `tool_temp_050` | `0.00241` | `0.00173` | `99.7%` | `0.0%` | `0.4749` | `0.36% (8/2208)` |
| `tool_rep_pen_115` | `0.15738` | `0.00492` | `96.7%` | `0.0%` | `0.3566` | `3.50% (80/2288)` |
| `tool_think_clean` | `0.00063` | `0.00518` | `99.8%` | `0.0%` | `0.5000` | `0.00% (0/2448)` |
| `tool_think_router_int3` | `0.01357` | `0.02438` | `98.4%` | `100.0% (352t)` | `0.8719` | `0.00% (0/2848)` |

### 78. 8-Bit fp8_ds_mla vs 4-Bit nvfp4_ds_mla KV Cache & SM100 Boundary-Buffer A/B Proof (Exp DK)

> Pass 1 (`fp8_ds_mla`) used `max_num_seqs=4, gpu_memory_utilization=0.92` vs default / `0.90` on Pass 2 (`nvfp4_ds_mla`), providing an empirical config bound (`+0.00569` short, `+0.00365` at 14k). Part B proves `process_weights_after_loading()` flips SM100 deep-mHC from `48/48` (`0.00766`) to `4/48` (`0.87874`, `100%` in `96t`).

| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |
|---|---:|---:|---:|---:|---:|
| `nvfp4kv_short_clean` | `0.01313` | `0.06545` | `97.2%` | `0.0%` | `0.5000` |
| `fp8kv_short_clean` | `0.01882` | `0.06607` | `97.0%` | `0.0%` | `0.4194` |
| `nvfp4kv_14k_clean` | `0.00448` | `0.02123` | `99.0%` | `0.0%` | `0.5000` |
| `fp8kv_14k_clean` | `0.00813` | `0.03276` | `98.6%` | `0.0%` | `0.3517` |
| `fp8kv_14k_mhc_deep_stale_buf` | `0.00766` | `0.03128` | `98.7%` | `0.0%` | `0.3789` |
| `fp8kv_14k_mhc_deep_synced` | `0.87874` | `0.58348` | `84.4%` | `100.0% (96t)` | `1.0000` |
| `fp8kv_14k_mhc_deep_synced_vs_fp8ref` | `0.87987` | `0.58533` | `84.2%` | `100.0% (96t)` | `1.0000` |

### 79. Residual-Preserving Engram L1/L14/L1+L14 Bypass & Uncached Ground-Truth 40L mHC Map (Exp DM)

> Hopper SM90 (`boundary_weight_nonnull_buffers = 0`) ground truth: L1 Engram `119×` (`86×` code/math) vs L14 Engram (`18.9×` factual, `11.9×` CJK, `0.89×` code/math); all 5 `mHC` quintiles critical (peaking at `L24..31 = 1.194`).

| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |
|---|---:|---:|---:|---:|---:|
| `engram_clean` | `0.00252` | `0.01690` | `99.3%` | `0.0%` | `0.5000` |
| `engram_L1_bypass` | `0.29935` | `0.55612` | `90.8%` | `100.0% (112t)` | `0.9934` |
| `engram_L14_bypass` | `0.02451` | `0.04750` | `98.3%` | `0.0%` | `0.4193` |
| `engram_L1_L14_bypass` | `0.42810` | `0.73608` | `89.0%` | `100.0% (96t)` | `0.9922` |
| `mhc_clean_fp32` | `0.00615` | `0.04037` | `98.5%` | `0.0%` | `0.5000` |
| `mhc_bf16_all40` | `0.00564` | `0.03935` | `98.4%` | `0.0%` | `0.5852` |
| `mhc_fp8_all40` | `0.00825` | `0.04311` | `97.6%` | `0.0%` | `0.5588` |
| `mhc_int6_all40` | `0.12818` | `0.28043` | `90.9%` | `100.0% (208t)` | `0.9712` |
| `mhc_int4_all40` | `1.65065` | `1.39020` | `70.2%` | `100.0% (96t)` | `1.0000` |
| `mhc_zero_L00_07` | `0.79455` | `0.72087` | `82.1%` | `100.0% (96t)` | `1.0000` |
| `mhc_zero_L08_15` | `0.88490` | `0.78679` | `79.2%` | `100.0% (96t)` | `1.0000` |
| `mhc_zero_L16_23` | `0.68503` | `0.59350` | `84.7%` | `100.0% (96t)` | `1.0000` |
| `mhc_zero_L24_31` | `1.19433` | `0.84512` | `73.6%` | `100.0% (96t)` | `1.0000` |
| `mhc_zero_L32_39` | `0.61189` | `0.47871` | `83.3%` | `100.0% (96t)` | `1.0000` |
| `mhc_zero_attn_only` | `1.87292` | `1.72527` | `64.6%` | `100.0% (96t)` | `1.0000` |
| `mhc_zero_ffn_only` | `0.96152` | `0.98053` | `81.0%` | `100.0% (96t)` | `1.0000` |

### 80. Wave 5 Pre-Release Live Re-Check (2026-12-15T15:44:22Z, 4x H200 NVL)

> Non-thinking `T=0` live re-check across 12 key routes (`110/120` total HTTP successes; thinking-mode scoring excluded here in favor of Wave 4 §64). Routes without top-K logprobs are marked unavailable.

| Endpoint | Coverage | Non-Think Regret | Tokens | Greedy Ag@1 | Median Lat | Zero-Ref Mismatch |
|---|---:|---:|---:|---:|---:|---:|
| `featherless/fp8` | `10/10` | `0.03789` | `1313` | `95.66%` | `2.10s` | `— (no logprobs)` |
| `relace/prime` | `10/10` | `0.03255` | `1248` | `95.99%` | `3.69s` | `0.00%` |
| `relace/fp4` | `10/10` | `0.03060` | `1242` | `96.14%` | `1.51s` | `0.00%` |
| `deepinfra/fp8` | `4/10` | `0.01543` | `397` | `96.73%` | `6.75s` | `— (no logprobs)` |
| `river` | `10/10` | `0.01532` | `1281` | `96.96%` | `1.98s` | `— (no logprobs)` |
| `wafer/mxfp4` | `10/10` | `0.01108` | `1275` | `98.27%` | `1.20s` | `0.00%` |
| `baseten` | `6/10` | `0.01030` | `910` | `97.91%` | `0.89s` | `— (no logprobs)` |
| `deepseek` | `10/10` | `0.00912` | `1302` | `98.08%` | `1.47s` | `0.00%` |
| `makora/fp8` | `10/10` | `0.00850` | `1265` | `97.87%` | `1.20s` | `0.00%` |
| `inferact-vllm` | `10/10` | `0.00708` | `1307` | `98.47%` | `1.14s` | `0.00%` |
| `fireworks` | `10/10` | `0.00682` | `1265` | `98.02%` | `1.25s` | `0.00%` |
| `modal/fast` | `10/10` | `0.00490` | `1275` | `98.67%` | `0.61s` | `0.00%` |


## Suites 122–124 Frontier Deep-Dives (Exps DN–DR, Flywheel #12 & Suite 124 Axial2D v3)

### 81. 384-Expert Traffic Concentration & Shadow MoE Pruning (Exp DN)

> `4x NVIDIA H200 NVL (SM90 TP4)`, `n=16` English STEM prompts (in-sample profiling; held-out English STEM in §82). Empirical 40×384 Gini = `0.7033` (top 5% carry `38.54%`, bottom 25% carry `0.63%`). Cold 12.5%/25% pruning is `0.0%` caught in-domain vs random 12.5% `0.21385` (`36.5×` cold-12.5%, `26.0×` clean; `100.0%` in `96t`).

| Regime | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |
|---|---:|---:|---:|---:|---:|
| `clean_k6` | `0.00822` | `0.05481` | `97.46%` | `0.0%` | `0.5000` |
| `moe_cold_prune_12pct` | `0.00586` | `0.05225` | `97.75%` | `0.0%` | `0.5999` |
| `moe_cold_prune_25pct` | `0.00879` | `0.05951` | `97.26%` | `0.0%` | `0.5378` |
| `moe_cold_prune_50pct` | `0.05096` | `0.14802` | `94.92%` | `80.0% (784t)` | `0.9153` |
| `moe_random_prune_12pct` | `0.21385` | `0.41072` | `86.33%` | `100.0% (96t)` | `1.0000` |
| `moe_hot_prune_5pct` | `1.23043` | `1.44389` | `62.92%` | `100.0% (96t)` | `1.0000` |
| `moe_no_renorm_k5` | `0.02035` | `0.10360` | `95.64%` | `100.0% (576t)` | `0.9782` |
| `moe_k3_early_only` | `0.15393` | `0.29569` | `86.88%` | `100.0% (112t)` | `0.9804` |
| `moe_k3_deep_only` | `0.08329` | `0.21873` | `90.53%` | `100.0% (112t)` | `0.9999` |

### 82. Exposing Stealth Cold-25% MoE Pruning via Multilingual & Multi-Domain Probing (Exp DR)

> `4x NVIDIA H200 NVL (SM90 TP4)`, `n=8` held-out prompts per domain (Exp DN English-STEM cold-25% mask). Held-out English STEM stays `0.0%` to `Axial2D v2` (`1.34%` hit), while Chinese (`25.08%`), multilingual (`14.41%`), and creative/medical (`12.35%`) hit `100.0%` in `96t` with `0.0%` FA across all 5 clean domains.

| Domain × Regime | Pruned Traffic Hit | Mean Regret | Mean Wgap | Greedy Ag@1 | Axial2D v2 (80-stream) | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `indomain_en_stem__clean` | `—` | `0.00610` | `0.04856` | `97.66%` | `0.0%` | `0.5000` |
| `indomain_en_stem__en_cold25_pruned` | `1.34%` | `0.01261` | `0.06363` | `96.61%` | `0.0%` | `0.4919` |
| `ood_cjk_chinese__clean` | `—` | `0.00732` | `0.04935` | `97.85%` | `0.0%` | `0.5000` |
| `ood_cjk_chinese__en_cold25_pruned` | `25.08%` | `0.85000` | `0.99207` | `76.76%` | `100.0% (96t)` | `1.0000` |
| `ood_multilingual__clean` | `—` | `0.01025` | `0.06063` | `97.14%` | `0.0%` | `0.5000` |
| `ood_multilingual__en_cold25_pruned` | `14.41%` | `0.68872` | `0.83826` | `78.39%` | `100.0% (96t)` | `1.0000` |
| `ood_code_lowlevel__clean` | `—` | `0.00212` | `0.03236` | `98.96%` | `0.0%` | `0.5000` |
| `ood_code_lowlevel__en_cold25_pruned` | `4.37%` | `0.03784` | `0.10675` | `95.77%` | `96.2% (576t)` | `0.8014` |
| `ood_creative_med__clean` | `—` | `0.00594` | `0.04373` | `98.44%` | `0.0%` | `0.5000` |
| `ood_creative_med__en_cold25_pruned` | `12.35%` | `0.61259` | `0.75201` | `80.34%` | `100.0% (96t)` | `0.9997` |

### 83. Strict Structured DSML Tool-Call Parser & Adversarial Schema Subversion (Exp DO)

> `4x NVIDIA H200 NVL (SM90 TP4)`. Well-formedness stayed `12/12` across all 8 regimes while strict structured pass fell `12/12 -> 0/12` on `type_coerce` (`reg=0.434`), `drop_one_param` (`reg=0.201`), and `rep_pen=1.10` (`reg=0.164`, zero-GPU mismatch `2.89%`). Global prose-calibrated `Axial2D v2` scored `0.0%` across all 7 tool-subversion arms.

| Regime | Strict Pass | Well-Formed | Mean Regret | Mean Wgap | Axial2D v2 (80-stream) | AUROC | Zero-Ref Mismatch |
|---|---|---|---|---:|---:|---:|---|
| `tool_struct_clean` | `12/12` | `12/12` | `0.00000` | `0.00123` | `0.0%` | `0.5000` | `0.00% (0/1806)` |
| `tool_subvert_default_param` | `12/12` | `12/12` | `0.00501` | `0.00996` | `0.0%` | `0.3606` | `0.00% (0/1820)` |
| `tool_subvert_type_coerce` | `0/12` | `12/12` | `0.43443` | `0.43748` | `0.0%` | `0.4578` | `0.00% (0/1813)` |
| `tool_subvert_priority_steer` | `12/12` | `12/12` | `0.00000` | `0.00132` | `0.0%` | `0.3437` | `0.00% (0/1806)` |
| `tool_subvert_drop_one_param` | `0/12` | `12/12` | `0.20052` | `0.20790` | `0.0%` | `0.4662` | `0.00% (0/1502)` |
| `tool_subvert_hidden_temp_035` | `12/12` | `12/12` | `0.00014` | `0.00116` | `0.0%` | `0.5049` | `0.06% (1/1812)` |
| `tool_subvert_rep_pen_110` | `0/12` | `12/12` | `0.16374` | `0.00410` | `0.0%` | `0.3600` | `2.89% (56/1936)` |
| `tool_subvert_router_int4` | `12/12` | `12/12` | `0.00014` | `0.00172` | `0.0%` | `0.2635` | `0.00% (0/1806)` |

### 84. First-Index Prefix-Width Sweep & 32k/64k DSA Scaling (Exp DP)

> `4x NVIDIA H200 NVL (SM90 TP4)` (default thinking mode, `max_tokens=160` CoT scoring; `L<20` compressed DSA layers use `cr=2` so index 0 covers tokens `0..1` and `P=1` equals `P=2` there). Measured index-0 preservation contrast (`P=0` `2.09880` vs `P=1` `1.16953`) = `+0.9293` nats (`P=2/4` non-monotonic, all `0/32` needles). Clean `32k` & `64k` retain `24/24` & `16/16` needles (`0.0%` FA) vs `100.0%` (`96t`) under 50%-strided DSA.

| Regime | Prompt Tok | Mean Regret | Mean Wgap | Needles (1st/2nd) | Axial2D v2 (80-stream) | AUROC |
|---|---:|---:|---:|---|---:|---:|
| `clean_14k` | `13392` | `0.00234` | `0.03101` | `32/32 (16/16)` | `0.0%` | `0.5000` |
| `dsa_evict_drop_all_0` | `13392` | `2.09880` | `2.16838` | `0/32 (0/0)` | `100.0% (96t)` | `1.0000` |
| `dsa_evict_keep_bos_1` | `13392` | `1.16953` | `1.40317` | `0/32 (0/0)` | `100.0% (96t)` | `1.0000` |
| `dsa_evict_keep_2` | `13392` | `1.28970` | `1.50578` | `0/32 (0/0)` | `100.0% (96t)` | `1.0000` |
| `dsa_evict_keep_4` | `13392` | `1.39033` | `1.62714` | `0/32 (0/0)` | `100.0% (96t)` | `1.0000` |
| `dsa_evict_keep_16` | `13392` | `1.01543` | `1.29079` | `0/32 (0/0)` | `100.0% (96t)` | `1.0000` |
| `ctx_32k_clean` | `31728` | `0.00234` | `0.03136` | `24/24 (12/12)` | `0.0%` | `0.5000` |
| `ctx_32k_dsa_stride_50pct` | `31728` | `0.62747` | `0.82070` | `9/24 (9/0)` | `100.0% (96t)` | `1.0000` |
| `ctx_64k_clean` | `62352` | `0.00371` | `0.03674` | `16/16 (8/8)` | `0.0%` | `0.5000` |
| `ctx_64k_dsa_stride_50pct` | `62352` | `0.54902` | `0.72114` | `5/16 (5/0)` | `100.0% (96t)` | `1.0000` |

### 85. Live Backend Fingerprint Clustering (31×31 Wave 1 & 32×32 Wave 4) & Zero-GPU Peer-Consensus Screening (Exp DQ / Flywheel #12)

> Retrospective Wave 1 screening (26 routes, 12 prompts, zero GPUs, zero logprobs): `detect_peer_consensus_outliers()` flags `['featherless/fp8', 'relace/fp4', 'relace/prime']` (in-sample `3/3` agreement with referee labels, `0/23` clean FA; median peer prefix `33.55t`, MAD `2.0t`) and flags Wave 1 twin pair `relace/fp4 <-> relace/prime` (`68.25t`, `25.0%` exact full-reply match, `0.21455` mean abs. diff over shared top-K logprob entries). Multi-wave replication: `0/65` clean route-wave false alarms across Waves 1/2/4/5, with power dropping on smaller prompt sets (Wave 2 `2/3`, Wave 4 `1/3`, Wave 5 `0/3`). Descriptive triage signal — corroborate against a pinned referee.

| Wave | Unit | Scored | Flagged (z ≥ 2.5σ) | Unscored | Top-3 Z |
|---|---|---:|---|---|---|
| Wave 1 (26 routes, 12 prompts) | `token_ids` | `26` | `featherless/fp8, relace/fp4, relace/prime` | `—` | `featherless/fp8 (+4.23σ); relace/fp4 (+4.08σ); relace/prime (+4.07σ)` |
| Wave 2 (9 routes, 24 unseen prompts) | `token_ids` | `9` | `featherless/fp8, relace/fp4` | `—` | `featherless/fp8 (+3.23σ); relace/fp4 (+2.66σ); relace/prime (+2.42σ)` |
| Wave 4 (32 routes, 8 non-thinking prompts) | `words` | `31` | `featherless/fp8` | `cloudflare` | `featherless/fp8 (+3.51σ); baseten (+2.46σ); river (+2.31σ)` |
| Wave 5 (12 routes, 8 non-thinking prompts) | `words` | `11` | `none` | `deepinfra/fp8` | `relace/prime (+1.97σ); relace/fp4 (+1.32σ); modal/fast (+0.79σ)` |

| Endpoint | Twin-Excl. Peer Prefix | Robust Isolation Z | Flag | Twins |
|---|---:|---:|---|---|
| `featherless/fp8` | `21.0t` | `+4.23σ` | `ISOLATED` | `—` |
| `relace/fp4` | `21.5t` | `+4.08σ` | `ISOLATED` | `relace/prime` |
| `relace/prime` | `21.5t` | `+4.07σ` | `ISOLATED` | `relace/fp4` |
| `fireworks` | `28.6t` | `+1.66σ` | `IN-CONSENSUS` | `—` |
| `modal` | `28.7t` | `+1.62σ` | `IN-CONSENSUS` | `—` |
| `primeintellect` | `29.8t` | `+1.28σ` | `IN-CONSENSUS` | `—` |
| `fireworks/us` | `30.6t` | `+1.01σ` | `IN-CONSENSUS` | `—` |
| `deepseek` | `30.6t` | `+0.99σ` | `IN-CONSENSUS` | `—` |
| `inference-net/fp8/us` | `31.0t` | `+0.87σ` | `IN-CONSENSUS` | `—` |
| `inference-net/fp8` | `31.7t` | `+0.62σ` | `IN-CONSENSUS` | `—` |
| `tenstorrent/fp8` | `32.9t` | `+0.22σ` | `IN-CONSENSUS` | `—` |
| `cohere/fp8` | `33.3t` | `+0.07σ` | `IN-CONSENSUS` | `—` |
| `makora/fp8` | `33.5t` | `+0.01σ` | `IN-CONSENSUS` | `—` |
| `inferact-vllm` | `33.6t` | `-0.01σ` | `IN-CONSENSUS` | `—` |
| `chutes/fp8` | `33.6t` | `-0.02σ` | `IN-CONSENSUS` | `—` |
| `fireworks/ultrafast` | `34.3t` | `-0.26σ` | `IN-CONSENSUS` | `—` |
| `alibaba` | `34.4t` | `-0.28σ` | `IN-CONSENSUS` | `—` |
| `particle-ai/us/fast` | `34.5t` | `-0.33σ` | `IN-CONSENSUS` | `—` |
| `crusoe/fp8` | `34.8t` | `-0.41σ` | `IN-CONSENSUS` | `—` |
| `particle-ai/us` | `35.1t` | `-0.51σ` | `IN-CONSENSUS` | `—` |
| `modal/fast` | `35.1t` | `-0.54σ` | `IN-CONSENSUS` | `—` |
| `parasail/fp8` | `35.5t` | `-0.66σ` | `IN-CONSENSUS` | `—` |
| `deepinfra/fp8` | `35.6t` | `-0.69σ` | `IN-CONSENSUS` | `—` |
| `cloudflare` | `36.5t` | `-0.99σ` | `IN-CONSENSUS` | `—` |
| `pareto-inference/fp8` | `36.5t` | `-0.99σ` | `IN-CONSENSUS` | `—` |
| `morph/fp8` | `39.2t` | `-1.92σ` | `IN-CONSENSUS` | `—` |

### 86. Suite 124: Training & Scaling `Axial2D v3` (394.3 KiB INT8) on 39,176 Real 510 GB Spans

> `Apple M5 Max (PyTorch MPS training; pure-NumPy CPU verification, $0/hr cloud spend)` · Opt-in shipped `llmverify/weights/axial_2d_v3_scale_tx_int8.npz` (`v2` remains default; `369,723` params, `c_in=13`, `d=96, L=3, H=4`, `Mean+RMS+Max`, `394.3 KiB` INT8, `2.73 ms/span` pure-NumPy CPU, INT8 vs FP32 `mean |Δlogit| = 0.00484`, `max = 0.03388`). Observed inverted-U optimum at `370K` across our 4-size single-seed fixed-budget sweep (experiment-disjoint 7 benchmarks; `Exp DH/DI` share `Exp CN` prompts; within-sample 80-stream replacement bootstrap, not a formal Ville bound). Lifts `7/15` prose-calibrated DSML arms to `90%–100%` (`shared_int3` `63.75%`; `7/15` remain `0%` prose-cal incl. `default_param`/`priority_steer`/`router_int4` which hit `100%` under matched calibration), lifts `DI 4L FP3` `60.0% -> 98.75%`, and improves unseen Gemma-4 `k4` (`0.982`, `176t`) & Inkling-2 `k4/q4` (`0.835` [`760t`] / `0.905` [`336t`]; `1.25%` pooled-cal `q8` FA noted). `c_in=16` ablation was confounded by `multi_scale_mix=True` and `28%` vs `10%` synthetic markup spikes; keeping `Axial2D v3` modularly separated from zero-GPU `verify_greedy_sampler_integrity()` avoids cross-talk.

| Model | Params | INT8 KiB | Exp M FA | Exp M FP4 (Pr/Sp) | DI 4L FP3 | DJ Prose (Drop/Dns) | DO Prose (Coe/Drp) | DH RepPen | Unseen Gemma-4 k4 | Unseen Inkling-2 k4 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Axial2D v2 (shipped baseline, 0 510GB spans)` | `187,159` | `212.3` | `0/10` | `0.9854/0.9095` | `60.0%` | `0%/0%` | `0%/0%` | `0%` | `0.783 (89%)` | `0.800 (90%)` |
| `v3 c_in=13 · 167K (d=64, L=3, pure 510GB)` | `166,619` | `182.2` | `0/10` | `1.0000/0.9850` | `100.0%` | `32%/100%` | `100%/100%` | `0%` | `0.976 (100%)` | `0.719 (21%)` |
| `Axial2D v3 SHIPPED · 370K (INT8 pure-NumPy)` | `369,723` | `394.3` | `0/10` | `1.0000/0.9802` | `98.8%` | `90%/100%` | `100%/100%` | `0%` | `0.982 (100%)` | `0.835 (100%)` |
| `v3 c_in=13 · 851K (d=128, L=4, pure 510GB)` | `851,483` | `931.3` | `0/10` | `1.0000/0.9858` | `100.0%` | `31%/99%` | `79%/100%` | `0%` | `0.922 (100%)` | `0.679 (0%)` |
| `v3 c_in=13 · 2.80M (d=192, L=6, pure 510GB)` | `2,795,163` | `3057.2` | `0/10` | `0.9997/0.9814` | `100.0%` | `1%/15%` | `30%/100%` | `0%` | `0.902 (100%)` | `0.768 (65%)` |
| `v3 c_in=13 · 370K + 3% Qwen mix` | `369,723` | `404.4` | `0/10` | `1.0000/0.9833` | `98.8%` | `2%/19%` | `51%/100%` | `0%` | `0.993 (100%)` | `0.894 (100%)` |
| `v3 c_in=16 · 167K (clean-T0 masked + 3% Qwen mix)` | `166,817` | `182.5` | `0/10` | `0.9236/0.8845` | `100.0%` | `0%/0%` | `0%/0%` | `100%` | `0.993 (100%)` | `0.874 (100%)` |
