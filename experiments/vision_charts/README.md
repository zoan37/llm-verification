# Chart Vision Resolution & Provider Downscaling — Reproduction Kit

Self-contained scripts, synthetic TradingView-style test charts, and raw reference results for reproducing our December 2026 multimodal chart-vision study on OpenRouter.

## Contents

- `charts/chart_a_nvda_1920x1080.png` — 1920×1080 lossless PNG (`NVDA · 4h · NASDAQ`, 4 unlabeled drawn TA lines)
- `charts/chart_a_nvda_1920x1080_q80.jpg` — identical Chart A re-encoded as JPEG `quality=80`
- `charts/chart_b_btc_2560x1440.png` — 2560×1440 lossless PNG (`BTCUSDT · 1D · BINANCE`, 1px–2px unlabeled drawn TA lines + diagonal trendline breakout)
- `generate_charts.py` — deterministic generator for all three chart files (Pillow)
- `bench_chart_vision.py` — Part 1: DeepSeek V4.1 Flash resolution & `detail` token ladder (`512→1024→1920→2560`); Part 2/3: head-to-head JSON grading across 20 models/configs on Chart A & Chart B (~$0.28)
- `bench_open_ended.py` — unprompted open-ended chart reading on Chart B (~$0.05)
- `bench_glm_all_providers.py` — sweeps every live OpenRouter endpoint serving `z-ai/glm-5.3-flash` on Chart B (`detail="high"`, `reasoning={"enabled": true, "effort": "low"}`) (~$0.025)
- `bench_url_vs_b64.py` — verifies OpenRouter HTTP image URL vs. base64 data URI token parity (~$0.002)
- `bench_multi_image.py` — multi-image scaling, per-endpoint max-image ceilings (N=24..100 + binary search), 10-way concurrent burst test, and dense 2560×1440 single-call vs. parallel per-image accuracy stress test (~$0.09)
- `results/` — raw JSON outputs from our December 1–2, 2026 measurements (`bench_results.json`, `bench_open_ended.json`, `glm_all_providers_audit.json`, `multi_image_audit.json`, `multi_image_hard_audit.json`)

## Prerequisites

- Python 3.10+ with `Pillow` (`pip install pillow`)
- An OpenRouter API key exported in the environment (never stored on disk):

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

## Quickstart Commands

```bash
# 0. (Optional) Regenerate synthetic charts from scratch (exact copies are already in charts/)
python3 generate_charts.py

# 1. Sweep all live z-ai/glm-5.3-flash endpoints on Chart B (~$0.025, ~30s)
python3 bench_glm_all_providers.py

#    Optional: cross-reference with local llm-verification vision results
python3 bench_glm_all_providers.py --llm-verification-json /path/to/llm-verification/results/vision/z-ai__glm-5.3-flash.json

# 2. DeepSeek V4.1 Flash token ladder + 20-model head-to-head on Chart A & Chart B (~$0.28, ~90s)
python3 bench_chart_vision.py

# 3. Unprompted open-ended chart reading comparison on Chart B (~$0.05, ~40s)
python3 bench_open_ended.py

# 4. OpenRouter HTTP URL vs. base64 token parity check (~$0.002, ~10s)
python3 bench_url_vs_b64.py

# 5. Multi-image limits, 10-way burst, and dense 2560x1440 single-vs-parallel stress test (~$0.09, ~2-4m)
python3 bench_multi_image.py
```
