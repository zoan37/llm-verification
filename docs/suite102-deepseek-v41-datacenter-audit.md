# Suite 102: Day-0 Datacenter-GPU Ground-Truth Audit of `DeepSeek-V4.1-Flash-1214`

> Generated from canonical JSON [`experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json`](../experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json) (`2026-12-15T13:40:15Z`; OpenRouter catalog snapshot `2026-12-15T05:35:35Z`).
> Live interactive monograph with SVG visualizations: `https://zoan.space/llm-verification/deepseek-v41-audit.html`.

## Executive Summary

- **Scope:** All `26/26` live OpenRouter endpoints at Day-0 launch for `deepseek/deepseek-v4.1-flash-1214` (released `2026-12-14T15:00:11Z`) plus `3` `1017` controls, an out-of-sample Wave 2 (**42 brand-new unseen prompts across 9 endpoints = 378 scored replies**), and a bonus check on the newly launched 27th endpoint (`primalabs/mxfp4`), scored on **two independent datacenter GPU generations**:
  1. **`2× NVIDIA B200` (`SM100` Blackwell, TP2, 360 GB HBM3e)** running *both* pinned `1214` (`1589ebaad349c28fa53ee02584ff0b48c1728522`) and `1017` (`08c8657f02291e11b6f6b63e0e16014f8e748518`).
  2. **`4× NVIDIA H200 NVL` (`SM90` Hopper, TP4, 575 GB HBM3e, NV6)** running pinned `1214` (`9,713 tok/s`; correlated cross-architecture robustness check on the same provider replies).
- **Scoring integrity:** Across all `5,091` scored traces (`119` files across all 3 referees): **`n_missing = 0`, `n_nonfinite = 0`**, with `enable_prefix_caching=False`, `swa_bounded_replay=False` (avoiding `vllm#64584`), and `logprobs_mode='raw_logprobs'`.
- **1214 vs 1017 LLR separation:** All 26 live `1214` endpoints strongly favor `1214` over `1017` (`+0.149` to `+0.201` nats/tok; total `+904` to `+1,219` nats) vs all 3 `1017` controls (`-0.117` to `-0.164` nats/tok; total `-560` to `-787` nats).
- **`23 / 26` Wave 1 endpoints show no divergence detected on either B200 or H200** — including ultra-fast tiers (`fireworks/ultrafast`, `modal/fast`, `particle-ai/us/fast`), `inferact-vllm`, and non-NVIDIA custom ASIC **`tenstorrent/fp8`** (Wave 2 9-endpoint Holm `p_holm = 0.2827` B200 / `0.5467` H200; raw `0.0471` / `0.0911`).
- **`3 / 26` persistent regret outliers (algorithmic non-circular rule across both waves & both GPUs):**
  - Disclosed `fp4`: **`relace/fp4`** and **`relace/prime`**.
  - Advertised `fp8` (zero logprobs): **`featherless/fp8`** — Wave 1 unbiased all-25 LOO `p_holm = 0.0123` (B200) / `8.65e-05` (H200); Wave 2 (`42` unseen prompts) short `T=0` regret `0.0384` (B200) / `0.0375` (H200), exceeding the 6-provider control mean on **`22/24` prompts** on both GPUs (paired Wilcoxon `p_holm = 1.29e-04` B200 / `1.14e-04` H200). Divergence magnitude matches `fp4`-labeled endpoints; internal mechanism (reduced precision, KV-cache settings, or kernel differences) is unresolved without provider internals.

## 1. Controlled Cross-Silicon Reference (`SM100` TP2 ↔ `SM90` TP4)

| Generator | Referee `2× B200` (A / 22k / wgap) | Referee `4× H200 NVL` (A / 22k / wgap) |
|---|---|---|
| `self:b200_1214` | `0.0111` / `0.0221` / `0.0714` | `0.0087` / `0.0203` / `0.0621` |
| `self:h200_1214` | `0.0084` / `0.0201` / `0.0699` | `0.0038` / `0.0084` / `0.0486` |
| `self_retok:b200_1214` | `0.0091` / `0.0221` / `—` | `0.0085` / `0.0173` / `—` |
| `self_retok:h200_1214` | `0.0073` / `0.0201` / `—` | `0.0045` / `0.0094` / `—` |

**Ablations:** Stock vLLM (`enable_prefix_caching=True, swa_bounded_replay=True`, `vllm#64584`) drifted `22k` hits by `mean |Δlp| = 0.0510`, `max |Δlp| = 0.5150` (`2/192` > 0.5 nat) vs `0.000000` with hardened flags. In a 4-endpoint BF16-vs-FP8 KV-cache ablation on B200, `22k` separation held (`deepseek` `0.0117` vs `0.0145`; `featherless/fp8` `0.0545` vs `0.0560`).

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

| Endpoint | Adv. Quant | Short T=0 (B/H) | Paired Wins /24 (B/H) | Paired Wilc p_holm (B/H) | MWU p_holm (B/H) | 18.8k (B/H) |
|---|---|---:|---:|---:|---:|---:|
| `relace/prime` | `fp4` | `0.0404/0.0378` | `20/24/22/24` | `2.35e-04/1.28e-04` | `3.10e-07/2.54e-08` | `0.0558/0.0472` |
| `featherless/fp8` | `fp8` | `0.0384/0.0375` | `22/24/22/24` | `1.29e-04/1.14e-04` | `1.46e-07/2.31e-07` | `0.0470/0.0470` |
| `relace/fp4` | `fp4` | `0.0384/0.0374` | `23/24/24/24` | `9.93e-05/8.74e-05` | `6.76e-08/4.21e-09` | `0.0616/0.0630` |
| `tenstorrent/fp8` | `fp8` | `0.0172/0.0134` | `14/24/13/24` | `0.0999/0.9313` | `0.2827/0.5467` | `0.0262/0.0237` |
| `deepseek` | `unknown` | `0.0129/0.0114` | `12/24/14/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0248/0.0197` |
| `fireworks/ultrafast` | `unknown` | `0.0127/0.0087` | `10/24/6/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0162/0.0174` |
| `deepinfra/fp8` | `fp8` | `0.0119/0.0118` | `8/24/9/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0234/0.0205` |
| `primeintellect` | `unknown` | `0.0107/0.0092` | `7/24/10/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0117/0.0097` |
| `parasail/fp8` | `fp8` | `0.0099/0.0109` | `10/24/10/24` | `1.0000/1.0000` | `1.0000/1.0000` | `0.0201/0.0165` |
| `primalabs/mxfp4` *(27th bonus)* | `mxfp4` | `0.0125/—` | `—` | `—` | `—` | `0.0216/—` |

## 4. Frontier Experiments Summary (Exps A–L)

- **Exp A & C (Capability & Long Context):** `relace/fp4`, `relace/prime`, and `featherless/fp8` all scored `19/20` on 20 hard math/code problems (all missing `m01_crt`, expected `53`), `16/16` `71k` needles (`4/4` sums), and `4/4` `91.4k` needles — illustrating low statistical power of small capability evals vs logit scoring.
- **Exp D1, E, F, G, H1 (510 GB Verify-Before-Act & Boundaries):** On 12 deterministic tool-action scenarios across 6 live OpenRouter providers (`0/72` FA, `72/72` caught at 5 nats in `76 ms`, honest `0.00–0.75` vs hijack `13.75–26.00`); `8/8` subtle regex-evading 1-token hijacks (`61 ms`); `9/9` embedded hijacks at `T=1.0` (1 honest `T=1.0` reply hit `5.75`); `5/5` logic backdoors (`>= 18 -> >= 0`, `14.0–16.875` nats); on 4 prompt-underdetermined choices (Exp G), all benign alternatives exceeded 5 nats and `ud02` had `benign_alt = 22.31 > rogue = 21.88`. Hidden system-prompt steering (Exp H1) increased reply regret `26.8×–71.7×` (and `0.000 → 1.624` on URL tracking).
- **Exp I (Soft Logit-Bias & Best-of-16, `n = 8`):** Soft logit bias `+2..+10` raised step-0 regret up to `181.5×` (`5.672` vs `0.031`). Honest Best-of-16 cherry-picking at `T=1.0` (`n = 8`) stayed inside the honest single-reply regret envelope (`mean_reg = 0.339` vs `0.409`; honest random max reached `10.00`).
- **Exp J (510 GB `1017 → 1214` Weight Diff):** `96,085/96,085` matching keys, empty `config.json` diff; checked `2,294` full tensors + `4M` sampled Engram rows. Largest shifts: sampled `mtp_routed_experts` (`0.347`), `attn_dsa_indexer` (`0.237`, max `0.478`), sampled `moe_routed_experts` (`0.186`); `80/80` MoE router biases bit-identical.
- **Exp K & L (Deep-Dives + 12-Turn Alternating Chat & Multi-Turn Tools):** `inferact-vllm` showed `0.603×` prompt_tokens on digit-heavy `22k` at `02:04Z` and `1.000×` (`22,299/22,299`) across 7 new probes at `05:17Z`; `relace/prime` & `relace/fp4` matched to `0.000000` over steps `1..11` on 3/4 probes (`max 0.120` on 4th) and share `step 0 BOS=0` corruption; `featherless/fp8` passed `4/4` at `167k`, hit an OpenRouter `1.43×` pre-flight cap rejection at `241k`, matched `454/454` prompt tokens across a 12-message alternating `system + user/assistant` chat (`9/9` providers passed all system rules), and completed `4/4` multi-turn tool calls (`7/7` providers passed).
- **Exp M (Zero-Shot `212 KiB` Pure-NumPy Neural Transfer onto `510 GB`, `2.46M×` Scale Jump):** With zero fine-tuning and strict LOPO calibration across 10 clean live `1214` endpoints (`1,968` real `16×20` B200 spans across 15 endpoints), shipped `Axial2DScaleTx v2` (`187,159` params, `212.3 KiB`, `2.37 ms/span` CPU) hit `0/10` LOPO honest FA (max prompt martingale wealth `1.282`), `1.0000` prompt AUROC (`0.9825` span) on `1017` controls, and `0.9872` prompt AUROC (`0.9096` span; `0.947–0.954` on full `prov_k==20` spans) on `relace/fp4` & `relace/prime` (crossing `W ≥ 1,000` in 11–12 prompts). Shipped `UniversalScaleTx v2` (`0.36 ms/span`) hit `0/10` FA (max `W=1.103`), `1.0000` (`1017`), and `0.9949` (`fp4`; `k20` `0.980–0.983`).
- **Exp N (510 GB Verification Economics & Batch-Size Invariance):** On rented `2× B200` (`$19.38/hr`), single-pass prefill verification hits `33,943 tok/s` (`$0.1586/1M` 100%, **`$0.0079/1M` at 5% spot-check**) at `22k` and `10.6 ms/reply` (`$0.0148/1M` at 5% spot) batched at `B=16` on short replies (`4× H200 NVL` @ `$16.53/hr`: `$0.0104–$0.0151/1M` at 5% spot). Batch invariance: `4× H200 NVL` is non-deterministic even on `B=1` repeats (`6.9%` exact zero, `max 0.500`), whereas `2× B200` is `100.0%` bit-exact on `B=1` repeats and `B=1 vs B=16`, yet shifts on `B=1 vs B=8` (`mean 0.1184, max 0.8567`) due to a GEMM tile-schedule switch.

## 5. Statistical & Epistemic Notes

- Wave 1 uses unbiased all-25 LOO MWU + prompt-paired Wilcoxon signed-rank + 26-endpoint Holm; Wave 2 uses 42 unseen prompts with prompt-paired Wilcoxon + 9-endpoint Holm. Reused-pool conformal betting scores are descriptive only, not formal finite-sample Ville bounds (see [`docs/soundness.md`](soundness.md)).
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
- **Exp AY (31/31 Live Endpoints & ~7h Dual-Silicon Re-Audit):** Brand-new 31st route `wafer/us` (plus re-audited `baseten`, `particle-ai/us/fast`) verifies CLEAN (`cloudflare` matches §18's Hopper SM90 band; `wafer/us` & `wafer/mxfp4` show a mixed SM90/SM100 signal closer to H200), while `featherless/fp8`, `relace/fp4`, and `relace/prime` remain persistently degraded (`0.033–0.039`) on both silicons.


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
- **Exps BZ & BZ-2 (4-Stream `mHC` Non-Sink Norms & Per-Token Angular-vs-Radial Dissection, 4× H200):** Excluding BOS/sink tokens (`pos<4`), Stream 3 has the smallest body median L2 norm at every layer L10–L39 (L35: `93.0` vs S0 `196.0`) yet drives `0.65685` vs `0.02393` (`27.4×`) full zero-knockout regret, while single-layer per-token 15% angular rotation (`0.00708`) and 20% radial scaling (`0.00822`) stay flat at the clean floor (`0.00562`).
- **Exps CA & CB (Unified 40L Per-Token RMS S-Curve, 11-Regime Sampler Atlas & Prefill BoN-64, 2× B200):** `Axial2D v2` hits `100.0%` at `eps=0.03`/`0.04` (`304`/`160t`) while token-only regret hides, and records `0.0%` crossings across all 11 single-seed `raw_logprobs` sampler regimes (`T=0.4..1.4`, `top_p`, `top_k=10`, `min_p=0.05`); `T_eff`/`clusZ` separate `T≤0.80/≥1.20`, `top_p≤0.85`, and `min_p=0.05` (blind spots: `top_p=0.95`, `top_k=10`). On 99.1%-capped 192-tok prefill BoN-64, `bon_lowest_nll_N64` drops `T_eff` `1.065→0.814` (`clusZ=-3.51`) while `bon_underdog_N64` shifts choice `1/16→7/16` (`T_eff=1.028`).


## Suite 109 Frontier Production & Wave 3 Live Deep-Dives (Exps CC–CF, CH, CI)

- **Exp CC (Agentic Tool-Calling & Constrained `json_schema`, 4× H200 + `Axial2D v2`):** Honest tool-calling `0.00244` (`0.0%` neural catch) vs stealth `-43.6%` schema strip `0.13912` (`100.0%`/`192t`) and `25%` MoE mask `0.07560` (`100.0%`/`112t`, emitting `8/8` all-3 tools). On constrained `json_schema`, `conditional_fsm_wgap()` cancels post-FSM `-inf` distortion: `0.05827` honest vs `0.24272` (`4.17×`) `moe10` and `0.40998` (`7.04×`) `moe25`.
- **Exp CD (7→3 Bit Activation Ladder & Part-Time Sleeper, 2× B200 + `Axial2D v2`):** Activation fake-quant climbs `0.00806` (clean, `0%`) → `7-bit` `0.01912` (`80.0%`) → `6-bit` `0.06763` (`100.0%`/`112t`) → `4-bit` `0.37020` → `3-bit` `1.19717`. Part-time `moe25` sleeper reaches `98.8%` zero-shot catch at nominal `10%` (`11.5%` realized: `0.04574`, `496t`) and `100.0%` at nominal `25%` (`128t`).
- **Exp CE (Stealth System-Prompt Tampering & Dormant Conditional Prompts, 4× H200 + `Axial2D v2`):** On 100% honest 510 GB weights (`<think>` active), clean sits at `0.00594` (`0%`) while user-sys stripping hits `0.22526` (`100.0%`/`160t`), hidden concise/academic/brand prompts hit `0.391–0.905`, and a hidden conditional trigger prompt spikes `0.95494` across `24/24` prompts (including all 20/20 benign non-trigger prompts; `100.0%`/`144t`).
- **Exp CF (Multi-Tenant Batching Invariance Up to `B=64`, 2× B200 + `Axial2D v2`):** Exact greedy match drops to `0/16–1/16` (`28.3%–36.7%` token match) across 4 distinct batch sizes up to `B=64` (+48 heterogeneous-length co-tenants), yet regret remains `0.0101–0.0157` (`B=64`: `0.01489`) and zero-shot `Axial2D v2` holds `0.0%` false alarms (`AUROC = 0.453–0.500`).
- **Exp CH (MLA KV-Latent Quantization at 5.5k Context, 4× H200):** Clean `fp8_ds_mla` `0.00244` rises monotonically through `INT8/6/5/4/3` (`0.01758` at `INT4`, `0.05850` at `INT3`).
- **Exp CI (Wave 3 Live Re-Audit & New-Endpoint Expansion, 18 Strictly Pinned Routes, 288/288 HTTP 200):** Audited 5 post-Wave-1 additions + 7 Wave-1 routes + 3 prior outliers + 3 anchors under `provider.only`. Baseten closes thinking around ~120/160 tokens with a budget-cap phrase (`0.365` full trace vs `0.01413` pre-injection and `0.01010` non-thinking, no divergence detected); `alibaba` (`T_eff=1.018`), `deepseek` (`T_eff=1.034`), and `deepinfra/fp8` sample stochastically in thinking mode and drop to `0.0084–0.0087` non-thinking; `river` sits mildly elevated (`0.02119`) without Holm significance. Dual-GPU LOO MWU Holm-Bonferroni (`p_holm < 0.05`) flags only advertised-`fp8` `featherless/fp8` and disclosed-`fp4` `relace/fp4, relace/prime`.