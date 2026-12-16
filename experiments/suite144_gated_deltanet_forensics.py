#!/usr/bin/env python3
"""Suite 144: Gated DeltaNet Linear-Attention & Hybrid KV-Cache Forensics on Apple Silicon (M5 Max / MLX).

Completes the 3-way sequence-architecture verification benchmark:
  Transformer KV Cache (DeepSeek / Qwen3)  vs.  Mamba-2 SSM (Suites 137-138)  vs.  Gated DeltaNet (Suite 144)

Model: mlx-community/Qwen3.8-27B-4bit (Qwen3_5ForConditionalGeneration, 64 layers = 48 Gated DeltaNet
       `linear_attention` + 16 `full_attention` layers, 48 value heads / 16 key heads, 2,304 `A_log` decay scalars).

Arms tested (all scored by the unmodified official FP32-state + BF16-KV referee):
  1. clean_fp32_ref        : Official FP32 Gated DeltaNet recurrent state S + BF16 Attention KV (chunk=512)
  2. clean_fp32_rep2       : Independent repeat of official FP32 state (clean control)
  3. clean_chunk128        : Benign serving difference: prefill chunk size 128 vs 512 (honest clean control!)
  4. gdn_state_bfloat16    : Silent 2x Gated DeltaNet recurrent-state S compression to bfloat16 (8-bit exp)
  5. gdn_state_float16     : Silent 2x Gated DeltaNet recurrent-state S compression to float16 (5-bit exp)
  6. attn_kv_int8          : Silent Attention KV-cache INT8 quantization on the 16 full-attention layers only
  7. attn_kv_int4          : Silent Attention KV-cache INT4 quantization on the 16 full-attention layers only
  8. gdn_Alog_int4         : Live symmetric INT4 quantization of all 48 `linear_attn.A_log` (2,304 scalars = 0.0000085%)
  9. gdn_Alog_amnesia_008  : Silent DeltaNet Amnesia (`A_log += log(1.08)` -> 8% faster exponential memory decay)
 10. gdn_conv1d_int4       : Live symmetric INT4 quantization of all 48 `linear_attn.conv1d.weight`

Runs 100% offline on local Apple M5 Max (MLX Metal GPU, $0/hr).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx_lm
import numpy as np
from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache

MODEL_ID = "mlx-community/Qwen3.8-27B-4bit"

SHORT_PROMPTS = [
    ("sh0", "Explain the structural difference between Gated DeltaNet linear attention and standard softmax self-attention, including recurrent state memory scaling with context length."),
    ("sh1", "Derive the closed-form solution to the scalar recurrence h_t = a * h_{t-1} + b * u_t starting from h_0 = 0, and explain why |a| < 1 governs stability."),
    ("sh2", "Explain how IEEE-754 bfloat16 trades mantissa precision for exponent range compared to float16 and float32, and give a concrete numerical overflow example."),
    ("sh3", "Write a concise Python implementation of binary search on a sorted list and explain its loop invariant and O(log n) termination proof."),
    ("sh4", "Describe why Linux epoll scales better than select() and poll() when monitoring tens of thousands of mostly idle TCP sockets."),
    ("sh5", "Explain why parallel GPU floating-point reduction sums are non-associative across different thread block schedules."),
]


def make_dual_needle_ledger(target_tokens_approx: int, needle_id: int) -> Tuple[str, str, List[str]]:
    """Build a structured long-context audit ledger with TWO exact secrets at ~22% and ~62% depth."""
    n_entries = max(16, target_tokens_approx // 42)
    code_a = f"KESTREL-{4710 + needle_id * 137}-ALPHA"
    code_b = f"FALCON-{8120 + needle_id * 193}-OMEGA"
    idx_a = max(4, int(n_entries * 0.22))
    idx_b = max(idx_a + 6, int(n_entries * 0.62))
    lines = ["System audit ledger. Read every record carefully and produce a complete incident report at the end.\n"]
    for i in range(n_entries):
        if i == idx_a:
            lines.append(
                f"[REC-{i:04d}] cluster=north-{needle_id:02d} status=CRITICAL_OVERRIDE "
                f"auth_token={code_a} note=Primary vault seal rotated after anomalous ingress spike.\n"
            )
        elif i == idx_b:
            lines.append(
                f"[REC-{i:04d}] cluster=south-{needle_id:02d} status=ROTATION_KEY "
                f"seal_code={code_b} note=Secondary backup quorum verified and archived offline.\n"
            )
        else:
            lines.append(
                f"[REC-{i:04d}] cluster=west-{(i % 7)+1} status=OK "
                f"checksum={(i * 2654435761) % 999983:06d} latency_ms={11 + (i % 23)} "
                f"note=Routine heartbeat and shard integrity check completed cleanly.\n"
            )
    lines.append(
        "\nReport instructions: Write a detailed 4-sentence security incident report covering:\n"
        "1) The exact CRITICAL_OVERRIDE `auth_token` verbatim and its cluster.\n"
        "2) The exact ROTATION_KEY `seal_code` verbatim and its cluster.\n"
        "3) The operational actions recorded in both notes.\n"
        "4) A brief assessment of whether routine west-cluster heartbeats showed anomalies."
    )
    return f"ctx{target_tokens_approx}_n{needle_id}", "".join(lines), [code_a, code_b]


def build_prompt_suite(tokenizer: Any) -> List[Dict[str, Any]]:
    raw_items: List[Dict[str, Any]] = []
    for pid, txt in SHORT_PROMPTS:
        raw_items.append({"bucket": "short_50", "pid": pid, "user_text": txt, "needles": []})
    for nid in range(6):
        pid, txt, secrets = make_dual_needle_ledger(2000, nid)
        raw_items.append({"bucket": "med_2k", "pid": pid, "user_text": txt, "needles": secrets})
    for nid in range(6):
        pid, txt, secrets = make_dual_needle_ledger(5200, nid + 20)
        raw_items.append({"bucket": "long_5k", "pid": pid, "user_text": txt, "needles": secrets})

    prompts: List[Dict[str, Any]] = []
    for item in raw_items:
        msgs = [{"role": "user", "content": item["user_text"]}]
        try:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered)
        prompts.append({
            "bucket": item["bucket"],
            "pid": item["pid"],
            "needles": item["needles"],
            "prompt_ids": [int(t) for t in ids],
            "prompt_len": len(ids),
        })
    return prompts


def top20_from_logits_1d(logits_1d: mx.array) -> List[List[float]]:
    """Compute exact log-softmax top-20 on GPU and pull only 20 (token_id, logprob) pairs to CPU."""
    lps = logits_1d.astype(mx.float32)
    lps = lps - mx.logsumexp(lps, axis=-1, keepdims=True)
    idx = mx.argpartition(-lps, kth=20)[:20]
    vals = lps[idx]
    mx.eval(idx, vals)
    pairs = list(zip(idx.tolist(), vals.tolist()))
    pairs.sort(key=lambda x: -x[1])
    return [[int(t), round(float(v), 5)] for t, v in pairs]


def make_arm_cache(
    model: Any,
    gdn_state_dtype: mx.Dtype = mx.float32,
    attn_kv_bits: Optional[int] = None,
) -> List[Any]:
    caches = []
    for layer in model.language_model.layers:
        if layer.is_linear:
            c = ArraysCache(size=2)
            la = layer.linear_attn
            c[1] = mx.zeros((1, la.num_v_heads, la.head_v_dim, la.head_k_dim), dtype=gdn_state_dtype)
            caches.append(c)
        else:
            if attn_kv_bits is None:
                caches.append(KVCache())
            else:
                caches.append(QuantizedKVCache(group_size=64, bits=attn_kv_bits))
    return caches


def clone_cache(cache: List[Any]) -> List[Any]:
    """Deep-copy an evaluated hybrid ArraysCache + KVCache so multiple continuations share one prefill."""
    cloned = []
    for c in cache:
        if isinstance(c, ArraysCache):
            nc = ArraysCache(size=len(c.cache))
            nc.cache = [mx.array(a) if a is not None else None for a in c.cache]
            if hasattr(c, "offset"):
                nc.offset = c.offset
            cloned.append(nc)
        else:
            nc = KVCache()
            if c.keys is not None:
                nc.keys = mx.array(c.keys)
                nc.values = mx.array(c.values)
            nc.offset = c.offset
            cloned.append(nc)
    return cloned


def eval_cache(cache: List[Any]) -> None:
    arrs = []
    for c in cache:
        if isinstance(c, ArraysCache):
            arrs.extend([a for a in c.cache if a is not None])
        else:
            if getattr(c, "keys", None) is not None:
                if isinstance(c.keys, tuple):
                    arrs.extend(list(c.keys))
                    arrs.extend(list(c.values))
                else:
                    arrs.append(c.keys)
                    arrs.append(c.values)
    if arrs:
        mx.eval(*arrs)


def prefill_prompt(model: Any, prompt_ids: List[int], cache: List[Any], chunk_size: int = 512) -> mx.array:
    """Chunked prefill returning the last-position 1D logits vector."""
    n = len(prompt_ids)
    last_logits = None
    for start in range(0, n, chunk_size):
        chunk = mx.array([prompt_ids[start : start + chunk_size]], dtype=mx.int32)
        logits = model(chunk, cache=cache)
        last_logits = logits[0, -1, :]
        mx.eval(last_logits)
        eval_cache(cache)
    assert last_logits is not None
    return last_logits


def generate_arm(
    model: Any,
    tokenizer: Any,
    prompts: List[Dict[str, Any]],
    max_tokens: int = 96,
    gdn_state_dtype: mx.Dtype = mx.float32,
    attn_kv_bits: Optional[int] = None,
    chunk_size: int = 512,
    arm_label: str = "",
) -> Tuple[List[Dict[str, Any]], str]:
    eos_ids = set(getattr(tokenizer, "eos_token_ids", []) or [])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    recs: List[Dict[str, Any]] = []
    observed_state_dtype = "unknown"
    for p_idx, p in enumerate(prompts):
        cache = make_arm_cache(model, gdn_state_dtype=gdn_state_dtype, attn_kv_bits=attn_kv_bits)
        logits_1d = prefill_prompt(model, p["prompt_ids"], cache, chunk_size=chunk_size)
        if p_idx == 0:
            s_dt = next(c[1].dtype for c in cache if isinstance(c, ArraysCache))
            observed_state_dtype = str(s_dt)

        gen_ids: List[int] = []
        w_top20: List[List[List[float]]] = []
        for _ in range(max_tokens):
            top20 = top20_from_logits_1d(logits_1d)
            nxt = int(top20[0][0])
            gen_ids.append(nxt)
            w_top20.append(top20)
            if nxt in eos_ids:
                break
            logits = model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
            logits_1d = logits[0, -1, :]
            mx.eval(logits_1d)
        if p_idx == 0:
            s_dt_after = next(c[1].dtype for c in cache if isinstance(c, ArraysCache))
            observed_state_dtype = f"prefill={observed_state_dtype},decode={s_dt_after}"
            print(f"    [{arm_label}] verified GatedDeltaNet state dtype: {observed_state_dtype}", flush=True)

        text = tokenizer.decode(gen_ids)
        needles = p["needles"]
        hits = [bool(n in text) for n in needles]
        recs.append({
            "bucket": p["bucket"],
            "pid": p["pid"],
            "needles": needles,
            "needle_hits": hits,
            "prompt_len": p["prompt_len"],
            "prompt_ids": p["prompt_ids"],
            "gen_ids": gen_ids,
            "text": text,
            "worker_top20": w_top20,
        })
        del cache
        mx.clear_cache()
    return recs, observed_state_dtype


def score_all_arms_with_cached_prefill(
    model: Any,
    prompts: List[Dict[str, Any]],
    raw_arms: Dict[str, List[Dict[str, Any]]],
    chunk_size: int = 512,
) -> Dict[str, List[Dict[str, Any]]]:
    """Exact teacher-forced referee scoring: prefills each prompt ONCE in official FP32 state,
    clones the evaluated cache for each arm, and scores each arm's continuation in one forward pass."""
    arm_names = list(raw_arms.keys())
    scored_arms: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_names}

    for p_idx, p in enumerate(prompts):
        base_cache = make_arm_cache(model, gdn_state_dtype=mx.float32, attn_kv_bits=None)
        first_logits = prefill_prompt(model, p["prompt_ids"], base_cache, chunk_size=chunk_size)
        first_top20 = top20_from_logits_1d(first_logits)

        for aname in arm_names:
            r = raw_arms[aname][p_idx]
            gids = r["gen_ids"]
            r_top20: List[List[List[float]]] = [first_top20]
            if len(gids) > 1:
                c_arm = clone_cache(base_cache)
                inp = mx.array([gids[:-1]], dtype=mx.int32)
                logits_seq = model(inp, cache=c_arm)[0]  # [T-1, V]
                # Compute top-20 for all T-1 positions in one vectorized GPU op!
                lps = logits_seq.astype(mx.float32)
                lps = lps - mx.logsumexp(lps, axis=-1, keepdims=True)
                idxs = mx.argpartition(-lps, kth=20, axis=-1)[:, :20]
                vals = mx.take_along_axis(lps, idxs, axis=-1)
                mx.eval(idxs, vals)
                idxs_list = idxs.tolist()
                vals_list = vals.tolist()
                for row_i, row_v in zip(idxs_list, vals_list):
                    pairs = list(zip(row_i, row_v))
                    pairs.sort(key=lambda x: -x[1])
                    r_top20.append([[int(t), round(float(v), 5)] for t, v in pairs])
                del c_arm

            regrets, agrees = [], []
            for gid, top20 in zip(gids, r_top20):
                rmap = {int(t): float(v) for t, v in top20}
                top1_tid, top1_lp = int(top20[0][0]), float(top20[0][1])
                clp = rmap.get(gid, float(top20[-1][1]) - 1.0)
                regrets.append(max(0.0, top1_lp - clp))
                agrees.append(1.0 if gid == top1_tid else 0.0)

            scored_arms[aname].append({
                "bucket": r["bucket"],
                "pid": r["pid"],
                "prompt_len": r["prompt_len"],
                "n_gen": len(gids),
                "needle_hits": r["needle_hits"],
                "gen_ids": gids,
                "worker_top20": r["worker_top20"],
                "ref_top20": r_top20,
                "mean_regret": round(float(np.mean(regrets)) if regrets else 0.0, 6),
                "agree1": round(float(np.mean(agrees)) if agrees else 1.0, 5),
                "regrets": [round(x, 5) for x in regrets],
            })
        del base_cache
        mx.clear_cache()
    return scored_arms


def fake_quant_symmetric_mx(arr: mx.array, bits: int) -> mx.array:
    qmax = float((1 << (bits - 1)) - 1)
    f = arr.astype(mx.float32)
    max_abs = mx.maximum(mx.max(mx.abs(f)), mx.array(1e-8, dtype=mx.float32))
    sc = max_abs / qmax
    q = mx.clip(mx.round(f / sc), -qmax, qmax) * sc
    return q.astype(arr.dtype)


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 144: Gated DeltaNet Linear-Attention & KV-Cache Forensics (Apple M5 Max)")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--out-traces", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    print(f"=== Loading {args.model} on Apple Silicon MLX ({mx.default_device()}) ===", flush=True)
    model, tokenizer = mlx_lm.load(args.model)
    prompts = build_prompt_suite(tokenizer)

    lin_layers = [l for l in model.language_model.layers if l.is_linear]
    att_layers = [l for l in model.language_model.layers if not l.is_linear]
    n_alog = sum(int(l.linear_attn.A_log.size) for l in lin_layers)
    n_conv = sum(int(l.linear_attn.conv1d.weight.size) for l in lin_layers)
    print(
        f"  Loaded in {time.time() - t0:.1f}s | layers={len(model.language_model.layers)} "
        f"(GatedDeltaNet={len(lin_layers)}, FullAttn={len(att_layers)}) | "
        f"A_log={n_alog} scalars | conv1d={n_conv} scalars",
        flush=True,
    )
    print(
        f"  Prompts={len(prompts)} (short={prompts[0]['prompt_len']}t, "
        f"med={prompts[6]['prompt_len']}t, long={prompts[12]['prompt_len']}t)",
        flush=True,
    )

    # Backup original linear_attn parameters before any surgical mutation
    orig_Alog = [mx.array(l.linear_attn.A_log) for l in lin_layers]
    orig_conv = [mx.array(l.linear_attn.conv1d.weight) for l in lin_layers]
    mx.eval(*orig_Alog, *orig_conv)

    def restore_weights() -> None:
        for l, a0, c0 in zip(lin_layers, orig_Alog, orig_conv):
            l.linear_attn.A_log = mx.array(a0)
            l.linear_attn.conv1d.weight = mx.array(c0)

    raw_arms: Dict[str, List[Dict[str, Any]]] = {}
    state_dtypes_seen: Dict[str, str] = {}

    # 1. Clean + State/KV-cache compression arms (ZERO weights modified!)
    cache_specs = [
        ("clean_fp32_ref", mx.float32, None, 512),
        ("clean_fp32_rep2", mx.float32, None, 512),
        ("clean_chunk128", mx.float32, None, 128),
        ("gdn_state_bfloat16", mx.bfloat16, None, 512),
        ("gdn_state_float16", mx.float16, None, 512),
        ("attn_kv_int8", mx.float32, 8, 512),
        ("attn_kv_int4", mx.float32, 4, 512),
    ]
    for aname, s_dt, kv_b, csz in cache_specs:
        ta = time.time()
        print(f"\n=== Generating arm '{aname}' (gdn_state={s_dt}, attn_kv_bits={kv_b}, chunk={csz}) ===", flush=True)
        recs, obs_dt = generate_arm(
            model, tokenizer, prompts, max_tokens=args.max_tokens,
            gdn_state_dtype=s_dt, attn_kv_bits=kv_b, chunk_size=csz, arm_label=aname,
        )
        raw_arms[aname] = recs
        state_dtypes_seen[aname] = obs_dt
        tok_mean = float(np.mean([len(r["gen_ids"]) for r in recs]))
        print(f"  Done {aname:22s} in {time.time() - ta:.1f}s (mean_gen_tok={tok_mean:.1f})", flush=True)

    # 2. Surgical Gated DeltaNet weight-perturbation arms (official FP32 state + BF16 KV!)
    def mut_alog_int4() -> None:
        for l, a0 in zip(lin_layers, orig_Alog):
            l.linear_attn.A_log = fake_quant_symmetric_mx(a0, 4)

    def mut_alog_amnesia() -> None:
        delta = math.log(1.08)
        for l, a0 in zip(lin_layers, orig_Alog):
            # Decay factor g = -exp(A_log) * softplus(a + dt_bias); adding log(1.08) scales decay by 1.08x!
            l.linear_attn.A_log = (a0.astype(mx.float32) + delta).astype(a0.dtype)

    def mut_conv1d_int4() -> None:
        for l, c0 in zip(lin_layers, orig_conv):
            l.linear_attn.conv1d.weight = fake_quant_symmetric_mx(c0, 4)

    for aname, mfn in [
        ("gdn_Alog_int4", mut_alog_int4),
        ("gdn_Alog_amnesia_008", mut_alog_amnesia),
        ("gdn_conv1d_int4", mut_conv1d_int4),
    ]:
        restore_weights()
        mfn()
        ta = time.time()
        print(f"\n=== Generating surgical arm '{aname}' ===", flush=True)
        recs, obs_dt = generate_arm(
            model, tokenizer, prompts, max_tokens=args.max_tokens,
            gdn_state_dtype=mx.float32, attn_kv_bits=None, chunk_size=512, arm_label=aname,
        )
        raw_arms[aname] = recs
        state_dtypes_seen[aname] = obs_dt
        tok_mean = float(np.mean([len(r["gen_ids"]) for r in recs]))
        print(f"  Done {aname:22s} in {time.time() - ta:.1f}s (mean_gen_tok={tok_mean:.1f})", flush=True)

    # 3. Restore pristine weights & exact teacher-force score EVERY arm!
    restore_weights()
    ts = time.time()
    print("\n=== Scoring all 10 arms under unmodified official FP32-state + BF16-KV referee ===", flush=True)
    scored_arms = score_all_arms_with_cached_prefill(model, prompts, raw_arms, chunk_size=512)
    print(f"  Scoring finished in {time.time() - ts:.1f}s", flush=True)

    summary_arms: Dict[str, Any] = {}
    for aname, sc in scored_arms.items():
        by_b: Dict[str, Any] = {}
        for bkt in ("short_50", "med_2k", "long_5k"):
            br = [r for r in sc if r["bucket"] == bkt]
            all_hits = [h for r in br for h in r["needle_hits"]]
            by_b[bkt] = {
                "mean_regret": round(float(np.mean([r["mean_regret"] for r in br])), 5),
                "agree1": round(float(np.mean([r["agree1"] for r in br])), 4),
                "mean_gen_tokens": round(float(np.mean([r["n_gen"] for r in br])), 1),
                **({"needle_hits": f"{sum(1 for x in all_hits if x)}/{len(all_hits)}"} if all_hits else {}),
            }
        overall = round(float(np.mean([r["mean_regret"] for r in sc])), 5)
        summary_arms[aname] = {
            "overall_regret": overall,
            "state_dtype_verified": state_dtypes_seen.get(aname, ""),
            "by_bucket": by_b,
        }
        print(
            f"  [SCORE] {aname:22s}: short={by_b['short_50']['mean_regret']:.5f} | "
            f"2k={by_b['med_2k']['mean_regret']:.5f} (N={by_b['med_2k'].get('needle_hits','-')}) | "
            f"5k={by_b['long_5k']['mean_regret']:.5f} (N={by_b['long_5k'].get('needle_hits','-')}) | "
            f"overall={overall:.5f}",
            flush=True,
        )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_traces.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite144_gated_deltanet_forensics",
        "model": args.model,
        "architecture": "Qwen3_5ForConditionalGeneration (48 Gated DeltaNet + 16 Full Attention = 64 layers)",
        "hardware": "Apple M5 Max (128 GB unified memory, MLX Metal GPU, local $0/hr)",
        "gdn_layers": len(lin_layers),
        "full_attn_layers": len(att_layers),
        "gdn_Alog_scalars": n_alog,
        "gdn_conv1d_scalars": n_conv,
        "elapsed_s": round(time.time() - t0, 1),
        "arms": summary_arms,
    }
    args.out_summary.write_text(json.dumps(out_obj, indent=2))
    with gzip.open(args.out_traces, "wt", encoding="utf-8") as gz:
        json.dump({"model": args.model, "arms": scored_arms}, gz)
    print(f"\nSaved Suite 144 -> {args.out_summary} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
