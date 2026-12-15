#!/usr/bin/env python3
"""Suite 104 Exp AE+AF: World's First 510 GB Surgical Layer-Skipping, Sub-Block Bypass &
Silent Data Corruption (SDC / Hardware Bit-Flip) Map + Top-20 Logprob Span Export for Zero-Shot Axial2D v2!

Runs inside ONE SINGLE 2x B200 boot (~3 min total) using `VLLM_ALLOW_INSECURE_SERIALIZATION=1`
and `llm.collective_rpc(...)` PyTorch forward hooks on `model.model.layers[idx]`:
  - `honest_clean`: unpatched baseline
  - Layer-skipping cheats (1/40, 2/40, 4/40 layers bypassed via identity residual):
      `skip_L10`, `skip_L20`, `skip_L30`, `skip_L38`, `skip_2L_18_28`, `skip_4L_10_18_26_34`
  - Sub-block bypass on Layer 20:
      `skip_moe_only_L20`, `skip_attn_only_L20`
  - Hardware Silent Data Corruption (SDC) calibration on Layer 20 output:
      `sdc_gauss_1e-3`, `sdc_gauss_5e-3`, `sdc_gauss_2e-2`, `sdc_gauss_1e-1`, `sdc_single_lane_spike5`

Captures BOTH:
  1. Exact T=0 generated replies + worker top-20 logprobs (`logprobs=20`) under each intervention
  2. Clean honest referee top-20 logprobs (`prompt_logprobs=20`) on every reply (after removing hooks!)
  3. Exports exact `(worker_tops, ref_tops)` spans to JSON so shipped `212.3 KiB` `Axial2D v2`
     can score EVERY surgical cheat & SDC fault ZERO-SHOT!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

PROMPTS_16 = [
    ("ae00_bplus", "Explain the structural differences between B-trees and B+ trees, focusing on leaf-node linked lists, range scan efficiency, and fanout per disk page."),
    ("ae01_dijkstra", "Write a clean Python implementation of Dijkstra's shortest-path algorithm using heapq with lazy deletion, and explain why negative edge weights break its greedy invariant."),
    ("ae02_paxos", "Walk through Phase 1 (Prepare/Promise) and Phase 2 (Accept/Accepted) of single-decree Paxos and explain how majority quorum intersection guarantees safety."),
    ("ae03_virtmem", "Explain how a 4-level x86-64 page table translates a 48-bit virtual address, how the TLB caches translations, and what happens during a copy-on-write page fault."),
    ("ae04_quic", "Explain how QUIC eliminates TCP head-of-line blocking across multiplexed streams and how connection IDs allow seamless migration from Wi-Fi to cellular networks."),
    ("ae05_ed25519", "Explain why Ed25519 uses deterministic nonce derivation from a hash of the private key prefix and message rather than a runtime random number generator."),
    ("ae06_jit", "Contrast trace-based JIT compilation with method-based JIT compilation, highlighting polymorphic inline caches and deoptimization guards."),
    ("ae07_svd", "State the Singular Value Decomposition of a real m-by-n matrix and explain how truncating to the top k singular values gives the best rank-k Frobenius norm approximation."),
    ("ae08_tage", "Explain how a TAGE branch predictor combines bimodal base tables with geometrically indexed tagged tables to capture long global branch history."),
    ("ae09_argon2", "Explain why password hashing requires a memory-hard KDF like Argon2id instead of iterated SHA-256, contrasting side-channel resistance in Argon2i versus Argon2d."),
    ("ae10_dna", "Explain why DNA polymerase synthesizes the leading strand continuously while the lagging strand requires RNA primers, Okazaki fragments, and DNA ligase."),
    ("ae11_fft", "Derive the radix-2 Cooley-Tukey butterfly step that reduces an N-point Discrete Fourier Transform from O(N^2) to O(N log N) operations."),
    ("ae12_zfs", "Explain how copy-on-write Merkle trees in ZFS detect silent bit rot during reads and how scrub repairs corrupted blocks from redundant mirrors or RAID-Z parity."),
    ("ae13_hpack", "Explain how HPACK header compression in HTTP/2 prevents CRIME-style side-channel attacks using static tables, dynamic tables, and canonical Huffman coding."),
    ("ae14_markov", "State the conditions under which a finite-state discrete-time Markov chain has a unique stationary distribution and converges to it from any starting state."),
    ("ae15_epoll", "Explain the internal red-black tree and ready list used by Linux epoll, and why epoll scales in O(active fds) rather than O(total watched fds) like poll."),
]


def _find_layers(model: Any) -> Any:
    import torch.nn as nn
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 38:
            t0 = type(mod[0]).__name__.lower()
            if "vision" not in t0 and "vision" not in name.lower():
                return mod
    raise RuntimeError(f"Could not locate 40-layer LLM ModuleList; modulelists={[(n, len(m), type(m[0]).__name__) for n, m in model.named_modules() if isinstance(m, nn.ModuleList)]}")


def _worker_inspect_and_clear(worker: Any) -> dict:
    model = worker.model_runner.model
    handles = getattr(worker, "_ae_hooks", [])
    for h in handles:
        try:
            h.remove()
        except Exception:
            pass
    worker._ae_hooks = []
    layers = _find_layers(model)
    l20 = layers[20]
    attrs = [n for n, _ in l20.named_children()]
    return {"n_layers": len(layers), "l20_type": type(l20).__name__, "l20_children": attrs}


def _worker_clear_and_report(worker: Any) -> dict:
    fires = int(getattr(worker, "_ae_fires", 0))
    for h in getattr(worker, "_ae_hooks", []):
        try:
            h.remove()
        except Exception:
            pass
    worker._ae_hooks = []
    for mod, orig_fn in getattr(worker, "_ae_patches", []):
        try:
            mod.defers_finalize = orig_fn
        except Exception:
            pass
    worker._ae_patches = []
    worker._ae_fires = 0
    return {"fires": fires}


def _worker_set_intervention(worker: Any, spec: dict) -> str:
    import torch

    _worker_clear_and_report(worker)
    model = worker.model_runner.model

    kind = spec.get("kind", "none")
    if kind == "none":
        return "cleared"

    layers = _find_layers(model)

    def _disable_defer(ffn_mod):
        if hasattr(ffn_mod, "defers_finalize"):
            worker._ae_patches.append((ffn_mod, ffn_mod.defers_finalize))
            ffn_mod.defers_finalize = lambda _n: False

    def _make_zero_hook():
        def _zero_hook(_mod, _inp, out):
            worker._ae_fires += 1
            if isinstance(out, tuple):
                return tuple(torch.zeros_like(x) if isinstance(x, torch.Tensor) else x for x in out)
            if isinstance(out, torch.Tensor):
                return torch.zeros_like(out)
            return out
        return _zero_hook

    if kind == "skip_layers":
        # On DeepSeek-V4.1 mHC layers, zeroing BOTH attn and ffn outputs cleanly skips
        # the entire layer computation while preserving the doubly-stochastic mHC residual stream!
        for idx in spec["layers"]:
            lay = layers[idx]
            _disable_defer(lay.ffn)
            worker._ae_hooks.append(lay.attn.register_forward_hook(_make_zero_hook()))
            worker._ae_hooks.append(lay.ffn.register_forward_hook(_make_zero_hook()))
        return f"skip_layers_mhc:{spec['layers']}"

    if kind == "zero_subblock":
        idx = int(spec["layer"])
        sub_name = str(spec["sub"])
        submod = getattr(layers[idx], sub_name)
        if sub_name == "ffn":
            _disable_defer(submod)
        worker._ae_hooks.append(submod.register_forward_hook(_make_zero_hook()))
        return f"zero_subblock:L{idx}.{sub_name}"

    if kind == "sdc_gauss":
        # Inject calibrated Gaussian Silent Data Corruption into L20 attention output tensor
        # (guaranteed torch.Tensor [T, hidden_size] flowing directly into mHC + FFN + downstream!)
        idx = int(spec["layer"])
        sigma = float(spec["sigma"])
        def _noise_hook(_mod, _inp, out):
            worker._ae_fires += 1
            if isinstance(out, torch.Tensor):
                g = torch.Generator(device=out.device).manual_seed(10420)
                noise = torch.randn(out.shape, generator=g, device=out.device, dtype=torch.float32).to(out.dtype) * sigma
                return out + noise
            return out
        worker._ae_hooks.append(layers[idx].attn.register_forward_hook(_noise_hook))
        return f"sdc_gauss:L{idx}.attn:sigma={sigma}"

    if kind == "sdc_lane_spike":
        idx = int(spec["layer"])
        mag = float(spec["mag"])
        col = int(spec.get("col", 42))
        def _spike_hook(_mod, _inp, out):
            worker._ae_fires += 1
            if isinstance(out, torch.Tensor):
                h = out.clone()
                if h.shape[-1] > col:
                    h[..., col] = h[..., col] + mag
                return h
            return out
        worker._ae_hooks.append(layers[idx].attn.register_forward_hook(_spike_hook))
        return f"sdc_lane_spike:L{idx}.attn:col={col}:mag={mag}"

    raise ValueError(f"Unknown kind {kind}")


def main() -> None:
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.perf_counter()
    # enforce_eager=True ensures PyTorch forward hooks ALWAYS fire (CUDA graphs bypass Python hooks!)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        enforce_eager=True,
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    info = llm.collective_rpc(_worker_inspect_and_clear)
    print(f"[Exp AE] Loaded eager 510 GB model in {load_s}s | worker info: {info[0]}", flush=True)

    l20_children = info[0]["l20_children"]
    attn_attr = next((c for c in l20_children if "attn" in c), "attn")
    mlp_attr = next((c for c in l20_children if "ffn" in c or "mlp" in c or "moe" in c), "ffn")

    interventions = [
        ("honest_clean",          {"kind": "none"}),
        ("skip_L10",              {"kind": "skip_layers", "layers": [10]}),
        ("skip_L20",              {"kind": "skip_layers", "layers": [20]}),
        ("skip_L30",              {"kind": "skip_layers", "layers": [30]}),
        ("skip_L38",              {"kind": "skip_layers", "layers": [38]}),
        ("skip_2L_18_28",         {"kind": "skip_layers", "layers": [18, 28]}),
        ("skip_4L_10_18_26_34",   {"kind": "skip_layers", "layers": [10, 18, 26, 34]}),
        ("skip_moe_only_L20",     {"kind": "zero_subblock", "layer": 20, "sub": mlp_attr}),
        ("skip_attn_only_L20",    {"kind": "zero_subblock", "layer": 20, "sub": attn_attr}),
        ("sdc_gauss_1e-3",        {"kind": "sdc_gauss", "layer": 20, "sigma": 1e-3}),
        ("sdc_gauss_5e-3",        {"kind": "sdc_gauss", "layer": 20, "sigma": 5e-3}),
        ("sdc_gauss_2e-2",        {"kind": "sdc_gauss", "layer": 20, "sigma": 2e-2}),
        ("sdc_gauss_1e-1",        {"kind": "sdc_gauss", "layer": 20, "sigma": 1e-1}),
        ("sdc_single_lane_spike5",{"kind": "sdc_lane_spike", "layer": 20, "col": 42, "mag": 5.0}),
    ]

    rendered = []
    for _pid, txt in PROMPTS_16:
        msgs = [{"role": "user", "content": txt}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        except Exception:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=112, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # Step 1: Generate with worker top-20 logprobs under each intervention
    generated: Dict[str, List[dict]] = {}
    fire_counts: Dict[str, int] = {}
    for name, spec in interventions:
        ack = llm.collective_rpc(_worker_set_intervention, args=(spec,))
        outs = llm.generate(rendered, sp_gen, use_tqdm=False)
        rep = llm.collective_rpc(_worker_clear_and_report)
        fires = int(rep[0]["fires"])
        fire_counts[name] = fires
        if spec["kind"] != "none" and fires == 0:
            raise RuntimeError(f"Hook did NOT fire for {name} ({spec})!")
        rows = []
        for (pid, _), o in zip(PROMPTS_16, outs):
            out0 = o.outputs[0]
            r_ids = list(out0.token_ids)
            lps_list = out0.logprobs or []
            # Strip trailing EOS
            if r_ids and r_ids[-1] == tok.eos_token_id:
                r_ids = r_ids[:-1]
                lps_list = lps_list[: len(r_ids)]
            w_tops = []
            for d in lps_list:
                if not d:
                    w_tops.append([])
                    continue
                items = sorted(((int(tk), round(float(v.logprob), 5)) for tk, v in d.items() if math.isfinite(float(v.logprob))), key=lambda x: x[1], reverse=True)[:20]
                w_tops.append(items)
            rows.append({
                "id": pid,
                "prompt_token_ids": list(o.prompt_token_ids),
                "reply_token_ids": r_ids,
                "worker_tops": w_tops,
                "preview": out0.text[:90].replace("\n", " "),
            })
        generated[name] = rows
        print(f"  [Exp AE GEN {name:24s}] fires={fires:4d} ack={ack[0]} | p0={rows[0]['preview'][:60]}", flush=True)

    # Step 2: Clear ALL hooks -> honest clean referee scores EVERY intervention's replies!
    llm.collective_rpc(_worker_set_intervention, args=({"kind": "none"},))
    summary: Dict[str, Any] = {}
    span_export: Dict[str, List[dict]] = {}

    for name, _ in interventions:
        rows = generated[name]
        reqs = [{"prompt_token_ids": r["prompt_token_ids"] + r["reply_token_ids"]} for r in rows if r["reply_token_ids"]]
        meta = [r for r in rows if r["reply_token_ids"]]
        outs = llm.generate(reqs, sp_score, use_tqdm=False)
        regs, ag1s, wgaps = [], [], []
        n_miss = 0
        spans_for_mode = []
        for r, o in zip(meta, outs):
            plps = o.prompt_logprobs
            p_len = len(r["prompt_token_ids"])
            r_ids = r["reply_token_ids"]
            w_tops = r["worker_tops"]
            steps = []
            for i, tid in enumerate(r_ids):
                pos = p_len + i
                pd = plps[pos] if pos < len(plps) else None
                if pd is None or tid not in pd:
                    n_miss += 1
                    continue
                clp = float(pd[tid].logprob)
                ref_items = sorted(((int(tk), round(float(v.logprob), 5)) for tk, v in pd.items() if math.isfinite(float(v.logprob))), key=lambda x: x[1], reverse=True)[:20]
                if not ref_items:
                    continue
                top1_tid, top1_lp = ref_items[0]
                regs.append(max(0.0, top1_lp - clp))
                ag1s.append(1.0 if top1_tid == tid else 0.0)
                wt = w_tops[i] if i < len(w_tops) else []
                # Worker-reported vs referee chosen logprob gap
                wt_map = dict(wt)
                if tid in wt_map:
                    wgaps.append(abs(wt_map[tid] - clp))
                if wt:
                    steps.append({"prov_top": wt, "ref_top": ref_items, "ref_lp": round(clp, 5)})
            # Slice into non-overlapping 16-token spans for Axial2D v2!
            for s0 in range(0, len(steps) - 15, 16):
                spans_for_mode.append({"prompt_id": r["id"], "steps": steps[s0 : s0 + 16]})

        span_export[name] = spans_for_mode
        summary[name] = {
            "n_tok": len(regs),
            "n_missing": n_miss,
            "n_spans_16x20": len(spans_for_mode),
            "mean_regret": round(statistics.mean(regs), 5) if regs else None,
            "agree1": round(statistics.mean(ag1s), 4) if ag1s else None,
            "mean_wgap": round(statistics.mean(wgaps), 5) if wgaps else None,
            "sample_p0": rows[0]["preview"],
        }
        s = summary[name]
        print(
            f"  [Exp AE SCORED {name:24s}] reg={s['mean_regret']:.5f} | wgap={s['mean_wgap']:.5f} | "
            f"ag1={s['agree1']*100:5.1f}% | spans={s['n_spans_16x20']:3d} | p0={s['sample_p0'][:48]}",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite104_exp_ae_surgical_layers_and_sdc_510gb",
        "tp": args.tp,
        "load_s": load_s,
        "l20_children": l20_children,
        "interventions": summary,
    }, indent=2) + "\n")
    Path(args.out_spans_json).write_text(json.dumps(span_export) + "\n")
    print(f"[Exp AE] WROTE {args.out_json} & {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
