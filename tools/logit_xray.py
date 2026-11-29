#!/usr/bin/env python3
"""logit-xray: Single-token IEEE-754 Bragg Spectrometer & Softmax Shift-Invariance Breaker.

Point at ANY OpenAI-compatible endpoint (OpenAI, OpenRouter, vLLM, SGLang, llama-server, etc.)
to read hidden physical properties of its `lm_head` from 2–3 `max_tokens=1, top_logprobs=20` calls:

  1. IEEE-754 `lm_head` mantissa precision (BF16 1/8–1/16 vs. FP16 1/64–1/128 vs. FP32 continuous)
  2. Blind single-call hidden/scaled temperature detection via Bragg coherence at T=0.73
  3. Hidden absolute unshifted top-1 logit `z_0` via IEEE-754 power-of-2 ULP halving cliff

Examples:
    python tools/logit_xray.py --url https://openrouter.ai/api/v1 --model openai/gpt-4o --provider openai
    python tools/logit_xray.py --url https://openrouter.ai/api/v1 --model openai/gpt-4o --provider azure
    python tools/logit_xray.py --url http://127.0.0.1:8080/v1 --model local-model --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify.forensics import bragg_logit_spectrometry, estimate_unshifted_top1_logit  # noqa: E402

PROMPTS = [
    "Choose one random lowercase English letter from a to z. Reply with one letter only.",
    "Name one European capital city. Reply with one word only.",
]


def _post(url: str, payload: dict, api_key: str | None, timeout: float) -> dict:
    full = url.rstrip("/")
    if not full.endswith("/chat/completions"):
        full += "/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(full, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"_error": f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:240]}"}
    except Exception as e:
        return {"_error": f"{type(e).__name__}: {e}"}


def _extract_dist(resp: dict) -> dict[str, float]:
    ch = (resp.get("choices") or [{}])[0]
    lp = ((ch.get("logprobs") or {}).get("content") or [{}])[0]
    out: dict[str, float] = {}
    for item in lp.get("top_logprobs") or []:
        t = str(item.get("token"))
        v = item.get("logprob")
        if v is not None and t not in out:
            out[t] = float(v)
    return out


def xray_endpoint(
    url: str,
    model: str,
    *,
    api_key: str | None = None,
    provider: str | None = None,
    test_temp: float = 0.73,
    disable_reasoning: bool = False,
    timeout: float = 45.0,
) -> dict:
    def _call(prompt: str, temp: float) -> dict:
        body: dict = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 20,
        }
        if provider:
            body["provider"] = {"order": [provider], "allow_fallbacks": False}
        if disable_reasoning:
            body["reasoning"] = {"enabled": False}
        return _post(url, body, api_key, timeout)

    dists_t1 = []
    dists_t_test = []
    errors = []
    for p in PROMPTS:
        r1 = _call(p, 1.0)
        if "_error" in r1:
            errors.append(r1["_error"])
        else:
            d1 = _extract_dist(r1)
            if d1:
                dists_t1.append(d1)
        r2 = _call(p, test_temp)
        if "_error" in r2:
            errors.append(r2["_error"])
        else:
            d2 = _extract_dist(r2)
            if d2:
                dists_t_test.append(d2)

    b_t1 = bragg_logit_spectrometry(dists_t1)
    b_t_test = bragg_logit_spectrometry(dists_t_test, expected_base_freq=b_t1.base_freq)

    z0_estimates = []
    for idx, d in enumerate(dists_t1):
        est = estimate_unshifted_top1_logit(d)
        if est.detected:
            z0_estimates.append({
                "prompt_idx": idx,
                "dtype": est.dtype,
                "boundary": est.boundary_crossed,
                "z0_range": [est.z0_low, est.z0_high],
                "z0_midpoint": est.z0_midpoint,
                "note": est.note,
            })

    return {
        "model": model,
        "provider": provider,
        "url": url,
        "errors": errors,
        "lattice_class": b_t1.lattice_class,
        "base_freq": b_t1.base_freq,
        "n_gaps": b_t1.n_gaps,
        "dyadic_coherence_t1": b_t1.dyadic_coherence,
        "temp_test": {
            "requested_T": test_temp,
            "recovered_T": b_t_test.recovered_temperature,
            "coherence": b_t_test.recovery_coherence,
            "temp_scaled_single_call": b_t_test.temp_scaled_single_call,
        },
        "z0_estimates": z0_estimates,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="logit-xray: IEEE-754 Bragg Spectrometer & z0 Shift-Invariance Breaker")
    ap.add_argument("--url", default="https://openrouter.ai/api/v1", help="OpenAI-compatible base URL")
    ap.add_argument("--model", required=True, help="Model ID")
    ap.add_argument("--provider", default=None, help="Optional OpenRouter provider tag (e.g. openai, azure, wafer/fp8)")
    ap.add_argument("--api-key", default=None, help="Bearer token (defaults to OPENROUTER_API_KEY / OPENAI_API_KEY)")
    ap.add_argument("--temp", type=float, default=0.73, help="Non-dyadic test temperature for single-call detection")
    ap.add_argument("--no-reasoning", action="store_true", help="Pass reasoning.enabled=false (for thinking open models)")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    key = args.api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key and "openrouter.ai" in args.url:
        cfg_key = Path("~/.config/openrouter/api-key").expanduser()
        if cfg_key.exists():
            key = cfg_key.read_text().strip()
    if not key:
        key_file = Path(__file__).resolve().parents[1] / ".env"
        if key_file.exists():
            for ln in key_file.read_text().splitlines():
                if ln.startswith("OPENROUTER_API_KEY="):
                    key = ln.split("=", 1)[1].strip().strip('"').strip("'")
                    break

    rep = xray_endpoint(
        args.url,
        args.model,
        api_key=key,
        provider=args.provider,
        test_temp=args.temp,
        disable_reasoning=args.no_reasoning,
    )
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0

    tag = f" @ {args.provider}" if args.provider else ""
    print(f"logit-xray — {args.model}{tag}")
    print(f"  IEEE-754 Lattice : {rep['lattice_class']} (n_gaps={rep['n_gaps']})")
    d = rep["dyadic_coherence_t1"]
    print(f"  Bragg C(f) @ T=1 : C(8)={d['8']:+.3f}  C(16)={d['16']:+.3f}  C(64)={d['64']:+.3f}  C(128)={d['128']:+.3f}")
    tt = rep["temp_test"]
    if tt["recovered_T"] is not None:
        flag = "TEMP-SCALED LOGPROBS CAUGHT!" if tt["temp_scaled_single_call"] else "honest raw logprobs"
        print(f"  Blind T={tt['requested_T']} Scan : recovered T={tt['recovered_T']:.4f} (C={tt['coherence']:.3f}) -> {flag}")
    if rep["z0_estimates"]:
        for z in rep["z0_estimates"]:
            print(f"  Recovered raw z0 : ~{z['z0_midpoint']:.2f} {z['z0_range']} ({z['note']})")
    else:
        print("  Recovered raw z0 : no power-of-2 ULP cliff crossed in top-20 span")
    if rep["errors"]:
        print(f"  Errors           : {rep['errors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
