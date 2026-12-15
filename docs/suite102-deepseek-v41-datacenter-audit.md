# Suite 102: Day-0 Datacenter-GPU Ground-Truth Audit of `DeepSeek-V4.1-Flash-1214`

> Generated from canonical JSON [`experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json`](../experiments/results/suite102_deepseek_v41_1214_datacenter_audit.json) (`2026-12-15T05:58:45Z`; OpenRouter catalog snapshot `2026-12-15T05:35:35Z`).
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
