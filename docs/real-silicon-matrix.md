# Real-Silicon LLM Verification Calibration Matrix

A unified empirical reference of **honest serving noise floors** vs. **real-world cheating & degradation signals**, measured across discrete multi-GPU ROCm (`4× AMD Radeon AI PRO R9700 32 GB = 128 GB VRAM`), NVIDIA Blackwell CUDA (`DGX Spark GB10 128 GB`), and AMD Vulkan (`Radeon 8060S 128 GB`). Every row links directly to its reproducible JSON dataset in [`experiments/results/`](../experiments/results/).

---

## 1. Honest Serving Noise Floors (Zero-False-Positive Calibration)

| Hardware / Serving Topology | Model | Sampling | Throughput | Agree | Mean `regret` | Mean `wgap` | Dataset |
|---|---|---|---:|---:|---:|---:|---|
| `PP=2` / `PP=4` (`-sm layer`, 4× R9700) | `Qwen3.8-27B-pi-Q8_0` | Greedy | `18.6 tok/s` | `100.0%` | `0.00000` | `0.00000` | [`multi_gpu_tp4_conc16_rocm_r9700.json`](../experiments/results/multi_gpu_tp4_conc16_rocm_r9700.json) |
| `TP=4` All-Reduce (`-sm tensor`, 4× R9700) | `Qwen3.8-27B-pi-Q8_0` | Greedy / Gumbel `T=0.8` | `31.6–36.2 tok/s` | `100.0%` | `0.00000` | `0.0063–0.0073` | [`multi_gpu_tp4_conc16_rocm_r9700.json`](../experiments/results/multi_gpu_tp4_conc16_rocm_r9700.json) |
| `TP=4 + conc=16` (`-np 16`, 4× R9700) | `Qwen3.8-27B-pi-Q8_0` | Greedy | `175.3 tok/s` (`9.4×`) | `99.80%` | `0.000006` | `0.0069` | [`multi_gpu_tp4_conc16_rocm_r9700.json`](../experiments/results/multi_gpu_tp4_conc16_rocm_r9700.json) |
| `TP=4 + draft-mtp n=4` (external MTP, 4× R9700) | `Qwen3.8-27B-pi-Q8_0` | Greedy / `T=0.8` | `67.7 / 64.9 tok/s` (`1.87×`) | `99.54%` | `0.000126` | `0.0075 / 0.0055` | [`mtp_external_draft_27b_and_104gb_r9700.json`](../experiments/results/mtp_external_draft_27b_and_104gb_r9700.json) |
| `TP=4 + draft-mtp n=4 + conc=4` (stacked!) | `Qwen3.8-27B-pi-Q8_0` | Greedy | `118.9 tok/s` (`3.28×`) | `99.51%` | `0.000231` | `0.0084` | [`mtp_external_draft_27b_and_104gb_r9700.json`](../experiments/results/mtp_external_draft_27b_and_104gb_r9700.json) |
| `TP=4 + conc=8` (104 GB 512-Expert MoE) | `Qwen3.8-Flash-Next-Q4_K_XL` | Greedy | `98.6–103.3 tok/s` | `98.8%–99.0%` | `0.0014–0.0018` | `0.0258–0.0259` | [`frontier_104gb_moe_tp4_conc8_r9700.json`](../experiments/results/frontier_104gb_moe_tp4_conc8_r9700.json) |
| Cross-Vendor `AMD Vulkan ↔ NVIDIA CUDA` | `Qwen3.5-35B-A3B-Q4_K_M` | Gumbel `T=0.8–1.5`, `top_p`, `min_p` | — | `98.2%–98.6%` | `0.0009–0.0016` | `0.0183–0.0235` | [`cross_silicon_gumbel_amd_nvidia.json`](../experiments/results/cross_silicon_gumbel_amd_nvidia.json) |
| `conc=8` Continuous Batching (Spark GB10) | `Qwen3.6-35B-A3B-Q4_K_XL` | Gumbel `T=0.8, top_k=20` | `131.6 tok/s` | `98.83%` | `0.00128` | `0.0208` | [`seeded_gumbel_conc8_and_moe.json`](../experiments/results/seeded_gumbel_conc8_and_moe.json) |
| Multimodal VLM `TP=4` vs `PP=4` (lossless PNG) | `Qwen3.8-27B + mmproj-BF16` | Greedy | — | `100%` (OCR/code) | `0.00111` | `0.0173` | [`vlm_multimodal_downscale_jpeg_qwen38_27b_r9700.json`](../experiments/results/vlm_multimodal_downscale_jpeg_qwen38_27b_r9700.json) |
| Datacenter FP8 KV Cache (`f8_e4m3`, 8.5k ctx) | `Qwen3.8-27B-pi-Q8_0` | Greedy | `33.8 tok/s` | — | `0.00126` | `0.0171` | [`fa_and_fp8_kv_cache_r9700.json`](../experiments/results/fa_and_fp8_kv_cache_r9700.json) |
| Pre-FSM `response_format: json_schema` (honest) | `Qwen3.8-27B-pi-Q8_0` | Constrained Greedy | — | — | `0.3192` *(FSM artifact!)* | **`0.0106`** | [`ctx_truncation_16k_and_jsonschema_r9700.json`](../experiments/results/ctx_truncation_16k_and_jsonschema_r9700.json) |

> **Key calibration takeaway:** Across dense, 512-expert MoE, `TP=4`, `conc=16`, external-draft MTP, cross-vendor AMD↔NVIDIA, VLM multimodal, and FP8 KV serving, honest `mean_regret` stays **`≤ 0.0023`** and honest `mean_wgap` stays **`≤ 0.026`**.

---

## 2. Adversarial Cheats, Stealth Substitutions & Exact Detection Signals

| Cheat / Degradation Mode | Compute Stolen / Effect | Token-Only `regret` | Logprob `wgap` | Unseeded `Z_stoch` | Best Catch & Amplification | Dataset |
|---|---|---:|---:|---:|---|---|
| **Subtle 6-bit swap** (`Q8_0 → UD-Q6_K`, 27B) | `+21%` speed | `0.00195` *(hides)* | **`0.1328`** (`6.4×` x-GPU) | `+1.01` *(blind)* | **`wgap`** catches cleanly | [`subtle_quant_and_gemma4_swa.json`](../experiments/results/subtle_quant_and_gemma4_swa.json) |
| **3-bit frontier MoE swap** (`104 GB → 78 GB IQ3_S`) | `-25%` VRAM | `0.0603` (HE) | **`0.1620`** (HE) | `+1.01` *(blind)* | High-entropy **`3.9×–8.5×`** louder than JSON | [`frontier_104gb_moe_512exp_cheat_spectrum.json`](../experiments/results/frontier_104gb_moe_512exp_cheat_spectrum.json) |
| **MoE expert dropping** (`K=9/10`, `8/10`, `6/10` on 512-Exp) | `-10%` to `-40%` FLOPs | `0.011 / 0.077 / 0.134` (HE) | **`0.079 / 0.100 / 0.281`** | `+2.41` at `K=6` | High-entropy **`27×–72×`** louder than JSON | [`frontier_104gb_moe_512exp_cheat_spectrum.json`](../experiments/results/frontier_104gb_moe_512exp_cheat_spectrum.json) |
| **Confident-Draft lossy spec** (`tau = 0.95` / `0.99`) | `31.5%` / `21.3%` skipped | `0.00000` *(100% agree!)* | **`0.608 / 0.392`** | — | **`wgap`** crushes `0`-regret bypass | [`speculative_decoding_matrix.json`](../experiments/results/speculative_decoding_matrix.json) |
| **Pure-attention `kv_q4_0`** (`gpt-oss-20b`, 10.4k ctx) | `-75%` KV VRAM | **`0.1668`** | **`0.262`** | — | Crushed across all metrics | [`kv_quant_longctx_512_to_12k.json`](../experiments/results/kv_quant_longctx_512_to_12k.json) |
| **Hybrid DeltaNet `kv_q4_0`** (`Qwen3.6` 11.5k / `Qwen3.8` 58k) | `-75%` attention KV | `0.0049–0.0201` *(mild)* | **`0.0250–0.0924`** | — | `8×–22×` quieter than pure attention; caught via HE `wgap` | [`ultra_longctx_60k_kv_quant_r9700.json`](../experiments/results/ultra_longctx_60k_kv_quant_r9700.json) |
| **104 GB 512-Exp MoE 16k KV** (`bf16` / `q8_0` / `q4_0`) | `3/3` needle recall on all! | `0.000` (needle) → `0.008` (HE) | `0.051 / 0.053` → **`0.080`** (HE) | — | 512-Exp router amplifies `q4_0` HE `wgap` **`18.5×`** vs needle (`0.0043`) | [`frontier_104gb_moe_16k_fp8_kv_r9700.json`](../experiments/results/frontier_104gb_moe_16k_fp8_kv_r9700.json) |
| **VLM silent image downscale** (`0.75×` / `0.50×` / `0.25×`) | `42% / 72% / 90%` vis tok | **`0.135 / 0.353 / 1.974`** | **`0.258 / 0.332 / 1.223`** | — | **`15×–71×` `wgap`** even while `5/6` Snellen OCR passes! | [`vlm_multimodal_downscale_jpeg_qwen38_27b_r9700.json`](../experiments/results/vlm_multimodal_downscale_jpeg_qwen38_27b_r9700.json) |
| **VLM silent JPEG re-encode** (`q=85` / `q=50` / `q=20`) | `0%` tok delta (`5/6` OCR) | **`0.073 / 0.369 / 0.369`** | **`0.249 / 0.325 / 0.389`** | — | **`14×–23×` `wgap`** despite `96/96` identical code text at `q=85` | [`vlm_multimodal_downscale_jpeg_qwen38_27b_r9700.json`](../experiments/results/vlm_multimodal_downscale_jpeg_qwen38_27b_r9700.json) |
| **Forced early `</think>` truncation** (`16..128` tok) | Cuts CoT compute | **`12.4–26.7`** *(1 token!)* | — | — | Instant `peak_regret` crater on `16/16` points | [`thinking_truncation_and_stealth_sysprompt_r9700.json`](../experiments/results/thinking_truncation_and_stealth_sysprompt_r9700.json) |
| **Silent 15.5k context truncation** (non-needle!) | `10%–87%` prefill saved | `0.000 → 0.731` (4k/2k) | **`0.080 → 0.437`** | — | Sliding-window head drop **`3×–25×`** louder than middle-out | [`ctx_truncation_16k_and_jsonschema_r9700.json`](../experiments/results/ctx_truncation_16k_and_jsonschema_r9700.json) |
| **Stealth system-prompt injection** (`+8 / +20 / +35` tok) | Hidden persona / wrapper | `0.991 / 0.014 / 0.012` | **`0.570 / 0.059 / 0.049`** | — | Even generic safety persona lifts `wgap` `7.1×` `TP=4` | [`thinking_truncation_and_stealth_sysprompt_r9700.json`](../experiments/results/thinking_truncation_and_stealth_sysprompt_r9700.json) |
| **Dishonest sampler knobs** (`T=0.4/0.6/1.2`, `top_p=0.5`, `min_p=0.15`, `presence_penalty=1.5`) | Altered sampling (`wgap=0`) | `0.035` (`pres_pen=1.5`) | `0.0000` *(honest weights)* | **`-5.6σ / -3.6σ / +15.4σ / -6.7σ / -4.2σ`** | Reference-free self-argmax (`T=0`) & unseeded `Z_stoch` (`T>0`) | [`sampler_cheat_matrix_qwen38_27b_r9700.json`](../experiments/results/sampler_cheat_matrix_qwen38_27b_r9700.json) |
| **Rank-1 abliteration** (27B `Q8_0` benign prompts) | `0%` speedup | `0.000` (JSON) → `0.016` (HE) | `0.0065` → **`0.0697`** (HE) | `-0.38` *(blind)* | HE prose `10.7×`; Exact Tier catches token 1 (`203 units`) | [`abliterated_weight_swap_qwen38_27b.json`](../experiments/results/abliterated_weight_swap_qwen38_27b.json) |
| **RL-LoRA swap / sleeper LoRA** (`±305 MB`, `-25.5pt` SWE-bench) | `0%` speedup | `0.000–0.004` *(blind)* | `0.017` OOD → **`0.055–0.058`** in-domain | `+0.49 / +2.43` *(blind)* | In-domain coding `3.6×–4.9×`; Exact Tier catches `alpha=-0.10` token 1 | [`stealth_rl_lora_curve_qwen38_27b_r9700.json`](../experiments/results/stealth_rl_lora_curve_qwen38_27b_r9700.json) |
