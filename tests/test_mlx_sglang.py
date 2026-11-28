"""Unit tests for MLX (`llmverify/mlx_rule.py`) and SGLang (`llmverify/sglang_rule.py`,
`SglangUpstream`, `HttpSglangReferee`) integrations.

Runs on any platform (no Apple Silicon / MLX / SGLang / GPU required); hardware validation on
Apple M5 Max MLX is run separately in experiments.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from llmverify.engine import HttpSglangReferee, open_referee
from llmverify.mlx_rule import MlxRuleSampler, _compute_full_vocab_stats_np, extract_top_k
from llmverify.receipt import Signer, check_receipt, new_nonce, round_top
from llmverify.sampling import COMMIT_K, SamplingSpec, choose
from llmverify.sglang_rule import (
    LlmverifySglangProcessor,
    make_sglang_custom_params,
    read_sglang_trace,
    spec_from_params,
)
from llmverify.upstream import SglangUpstream, UpstreamProvider


def _rand_logprobs(rng: np.random.Generator, vocab: int = 128) -> np.ndarray:
    logits = rng.normal(0.0, 2.0, size=(vocab,))
    m = float(np.max(logits))
    return logits - (m + math.log(float(np.sum(np.exp(logits - m)))))


def test_mlx_rule_sampler_exact_match_and_lookahead_trim():
    rng = np.random.default_rng(7)
    spec = SamplingSpec(mode="gumbel", temperature=0.8, top_k=20, top_p=0.95, min_p=0.01, seed=12345)
    key = new_nonce()
    sampler = MlxRuleSampler(spec, key)

    emitted = []
    for step in range(10):
        lps = _rand_logprobs(rng, 256)
        tok_arr = sampler(lps.reshape(1, -1))
        tok = int(tok_arr[0])
        emitted.append(tok)
        expected_top = extract_top_k(lps, COMMIT_K)
        assert sampler.tops[step] == expected_top
        assert tok == choose(expected_top, spec, key, step)

    # Simulate mlx_lm.generate_step's 1-step async lookahead after EOS at token index 8.
    trimmed = sampler.committed_tops(8)
    assert len(trimmed) == 8
    for step in range(8):
        assert choose(trimmed[step], spec, key, step) == emitted[step]

    with pytest.raises(ValueError):
        sampler.committed_tops(11)

    sampler.reset()
    assert sampler.step == 0 and sampler.tops == []


def test_mlx_extract_top_k_renormalizes_bf16_oversum():
    """Regression test: mlx_lm computes logprobs in bf16, which can drift so sum(exp(top)) > 1.0."""
    from llmverify.receipt import top_problem
    # Simulate a bf16 logprobs vector shifted slightly upward by +0.02 nats (probabilities sum to >1.02).
    raw = np.array([-0.05, -2.5, -4.0] + [-12.0] * 30, dtype=np.float32) + 0.02
    assert float(np.sum(np.exp(raw))) > 1.01
    top = extract_top_k(raw, COMMIT_K, renormalize=True)
    assert top_problem(top) is None


def test_mlx_full_vocab_stats_exactness():
    rng = np.random.default_rng(13)
    lps = _rand_logprobs(rng, 64)
    p = np.exp(lps)
    tok = int(np.argsort(-lps)[3])
    st = _compute_full_vocab_stats_np(lps, tok, temperature=1.0)
    assert st["rank"] == 3
    assert math.isclose(st["lp"], float(lps[tok]), rel_tol=1e-12)
    assert math.isclose(st["lp_max"], float(np.max(lps)), rel_tol=1e-12)
    assert math.isclose(st["mass_above"], float(np.sum(p[lps > lps[tok]])), rel_tol=1e-12)
    expected_h = -float(np.sum(p * lps))
    assert math.isclose(st["entropy"], expected_h, rel_tol=1e-12)
    assert st["m2"] >= st["entropy"] ** 2 - 1e-9


def test_sglang_processor_masks_verifying_rows_and_writes_trace(tmp_path: Path):
    rng = np.random.default_rng(99)
    spec = SamplingSpec(mode="gumbel", temperature=0.7, top_k=20, top_p=1.0, min_p=0.0, seed=42)
    key = new_nonce()
    params = make_sglang_custom_params(spec, key, trace_dir=str(tmp_path))
    assert spec_from_params(params) == (spec, key)

    proc = LlmverifySglangProcessor()
    expected_tokens = []
    for step in range(5):
        logits = rng.normal(0.0, 2.0, size=(2, 128)).astype(np.float32)
        orig_row1 = logits[1].copy()
        # Row 0 is verifying; row 1 is a normal non-verifying request.
        out = proc(logits, [params, None])
        # Non-verifying row must be completely untouched.
        assert np.array_equal(out[1], orig_row1)
        # Verifying row must have exactly one finite entry, equal to the chosen token.
        finite_idx = np.where(np.isfinite(out[0]))[0]
        assert len(finite_idx) == 1
        chosen = int(finite_idx[0])
        expected_tokens.append(chosen)
        assert params["_step"] == step + 1

    toks, tops = read_sglang_trace(str(tmp_path), key, unlink=True)
    assert toks == expected_tokens
    assert not (tmp_path / f"{key}.jsonl").exists()
    for step, (tok, top) in enumerate(zip(toks, tops)):
        assert choose(top, spec, key, step) == tok


def test_sglang_processor_rejects_path_traversal_nonce(tmp_path: Path):
    proc = LlmverifySglangProcessor()
    logits = np.zeros((1, 32), dtype=np.float32)
    bad = {
        "llmverify_key": "../../etc/passwd",
        "llmverify_seed": 1,
        "llmverify_temperature": 0.0,
        "llmverify_top_k": 20,
        "llmverify_top_p": 1.0,
        "llmverify_min_p": 0.0,
        "llmverify_trace_dir": str(tmp_path),
    }
    with pytest.raises(ValueError):
        proc(logits, [bad])


def test_sglang_upstream_provider_sidecar_and_prefill_fallback(tmp_path: Path):
    """End-to-end signed receipt verification for both SGLang modes (sidecar trace + deterministic prefill)."""
    rng = np.random.default_rng(101)
    spec = SamplingSpec(mode="gumbel", temperature=0.6, top_k=20, top_p=1.0, min_p=0.0, seed=7)
    proc = LlmverifySglangProcessor()
    eos_id = 31

    class FakeSglangUpstream(SglangUpstream):
        def __init__(self, trace_dir=None):
            self.base = "http://fake-sglang"
            self.timeout = 10.0
            self.model_name = "fake-qwen"
            self.native_generate = 1
            self.eos_ids = [eos_id]
            self.meta = {"chat_template": "", "add_bos": False, "bos": -1}
            self.trace_dir = trace_dir
            self._processor_str = '{"callable":"fake"}'
            self._last_raw_tops = []

        def detokenize(self, tokens):
            return " ".join(f"t{t}" for t in tokens)

        def post(self, path, body):
            assert path == "/generate"
            sp = body["sampling_params"]
            if sp["max_new_tokens"] == 0:
                # Prefill recovery pass: return the exact unmasked top-20 in SGLang [lp, tid] format.
                return {
                    "meta_info": {
                        "input_top_logprobs": [None] + [
                            [[lp, tid] for tid, lp in top] for top in self._last_raw_tops
                        ],
                    }
                }
            # Decode pass: run LlmverifySglangProcessor step-by-step and emit argmax.
            cp = dict(sp["custom_params"])
            out_ids = []
            self._last_raw_tops = []
            for step in range(sp["max_new_tokens"]):
                logits = rng.normal(0.0, 2.0, size=(1, 64)).astype(np.float32)
                if step == 3:
                    logits[0, eos_id] = 30.0
                # Record raw top before processor for prefill fallback simulation.
                lse = float(np.max(logits[0]) + np.log(np.sum(np.exp(logits[0] - np.max(logits[0])))))
                lps = logits[0] - lse
                raw_top = round_top([(int(i), float(lps[i])) for i in np.argsort(-lps)[:COMMIT_K]])
                self._last_raw_tops.append(raw_top)
                masked = proc(logits, [cp])
                tok = int(np.argmax(masked[0]))
                out_ids.append(tok)
                if tok == eos_id:
                    break
            return {"output_ids": out_ids, "meta_info": {}}

    signer = Signer()
    for mode_dir in (str(tmp_path), None):
        up = FakeSglangUpstream(trace_dir=mode_dir)
        prov = UpstreamProvider(up, signer, {"name": "fake-qwen", "weights_sha256": None})
        nonce = new_nonce()
        gen = prov.generate([1, 2, 3], spec, max_tokens=8, client_nonce=nonce)
        chk = check_receipt(gen.receipt, gen.trace, pinned_key=signer.public_hex, eos_ids=[eos_id], vocab=64)
        assert chk.ok, chk.problems
        assert gen.trace.finish_reason == "stop"
        assert gen.trace.tokens[-1] == eos_id


def test_http_sglang_referee_scoring_and_open_referee():
    class FakeSglangRef(HttpSglangReferee):
        def _post(self, path, payload):
            assert path == "/generate"
            assert payload["sampling_params"]["max_new_tokens"] == 0
            assert payload["return_logprob"] is True
            assert payload["logprob_start_len"] == 2  # len(context) - 1
            return {
                "meta_info": {
                    # Leading entry for context[-1], followed by 2 scored output tokens.
                    "input_token_logprobs": [[None, 3], [-0.1, 10], [-0.5, 20]],
                    "input_top_logprobs": [
                        None,
                        [[-0.1, 10], [-2.3, 11]],
                        [[-0.2, 21], [-0.5, 20]],
                    ],
                }
            }

    ref = FakeSglangRef("http://127.0.0.1:30000", "Qwen/Qwen3-8B")
    steps = ref.score([1, 2, 3], [10, 20], k=2)
    assert len(steps) == 2
    assert steps[0].top == [(10, -0.1), (11, -2.3)]
    assert math.isclose(steps[0].lp, -0.1)
    assert steps[1].top == [(21, -0.2), (20, -0.5)]
    assert math.isclose(steps[1].lp, -0.5)

    r_sg = open_referee("sglang://127.0.0.1:30000/Qwen/Qwen3-8B")
    assert isinstance(r_sg, HttpSglangReferee)
    assert r_sg.base == "http://127.0.0.1:30000"
    assert r_sg.model == "Qwen/Qwen3-8B"
    with pytest.raises(ValueError):
        open_referee("sglang://127.0.0.1:30000")
    with pytest.raises(ValueError):
        open_referee("mlx://")
