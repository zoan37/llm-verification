#!/usr/bin/env python3
"""Suite 107 Exp BR: Full 40-Layer `mHC` 4-Stream Functional Highway Anatomy & Subtle Sinkhorn-Knopp
Skimming Audit (`20 -> 18 -> 15 -> 12 -> 10` iters + Stream 0/1/2/3 Knockouts across Layers 5, 15, 20, 25, 35)
on 2x NVIDIA B200 (SM100).

Motivated by Exp BO's surprise discovery that knocking out `stream 3` at Layer 20 caused 11.8x
higher logit regret (`0.777`, max `47.75` nats) than `stream 0` (`0.066`), this experiment:
  1. Directly measures the trained 4x4 doubly-stochastic `H_res`, `H_pre`, and `H_post` norms/weights
     across all 40 layers (if accessible on the loaded modules).
  2. Knocks out each individual residual stream `s in {0, 1, 2, 3}` at Layers `{5, 15, 20, 25, 35}`
     to test whether DeepSeek-V4.1 evolved a persistent dedicated "main highway" stream or whether
     stream dominance rotates with depth!
  3. Tests subtle Sinkhorn-Knopp iteration skimming (`20 -> 18 -> 15 -> 12 -> 10`), saving top-20
     16-token spans so zero-shot `Axial2D v2` can be evaluated on subtle mHC kernel shortcuts.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


PROMPTS_12 = [
    "Explain why the CAP theorem forces a tradeoff between consistency and availability during a network partition.",
    "Write a concise Python function implementing binary search on a sorted list and prove its loop invariant.",
    "Derive the time complexity of building a binary heap bottom-up in O(n) time.",
    "Explain how virtual memory page tables and TLBs accelerate address translation on modern x86-64 CPUs.",
    "Summarize the difference between L1 and L2 regularization in logistic regression and their effect on sparsity.",
    "Explain how HTTPS certificate pinning works and why operational rotation makes it brittle.",
    "Write a short C function to reverse a singly linked list in place with O(1) extra space.",
    "Explain how Raft prevents stale leaders from committing entries using term numbers and log matching.",
    "Describe why floating-point catastrophic cancellation occurs when subtracting nearly equal numbers.",
    "Explain how B-tree split operations keep all leaves at the same depth.",
    "Compare write-through and write-back CPU caches with respect to memory bandwidth and coherence traffic.",
    "Explain how the Birkhoff-von Neumann theorem relates doubly stochastic matrices to permutation matrices.",
]


class MHCAnatomyExt:
    def clear_mhc(self) -> dict:
        fires = int(getattr(self, "_br_fires", 0))
        for h in getattr(self, "_br_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._br_hooks = []
        self._br_fires = 0
        model = self.model_runner.model
        core = getattr(getattr(model, "language_model", model), "model", model)
        layers = core.layers
        orig_sink = getattr(self, "_br_orig_sink", None)
        if orig_sink is not None:
            for lay in layers:
                if hasattr(lay, "hc_sinkhorn_iters"):
                    lay.hc_sinkhorn_iters = orig_sink
        return {"fires": fires}

    def inspect_mhc_params(self) -> dict:
        """Inspect trained mHC parameter shapes and stream-wise norms across all 40 layers."""
        model = self.model_runner.model
        core = getattr(getattr(model, "language_model", model), "model", model)
        layers = core.layers
        summary = []
        for lid, lay in enumerate(layers):
            entry: Dict[str, Any] = {
                "layer": lid,
                "hc_mult": int(getattr(lay, "hc_mult", -1)),
                "hc_sinkhorn_iters": int(getattr(lay, "hc_sinkhorn_iters", -1)),
                "param_names": [],
            }
            for pname, p in lay.named_parameters(recurse=True):
                if any(tok in pname.lower() for tok in ("hc", "sink", "stream", "h_pre", "h_post", "h_res")):
                    entry["param_names"].append(f"{pname}:{list(p.shape)}")
                    # If 1D length-4 or 2D (4,4) or (..., 4), record per-stream L2 norm
                    if p.ndim == 1 and p.shape[0] == 4:
                        entry[pname] = [round(float(v), 4) for v in p.float().detach().cpu().tolist()]
                    elif p.ndim == 2 and p.shape == (4, 4):
                        entry[pname] = [[round(float(v), 4) for v in row] for row in p.float().detach().cpu().tolist()]
            summary.append(entry)
        return {"n_layers": len(layers), "layers": summary}

    def set_mhc_mode(self, mode: str) -> str:
        self.clear_mhc()
        model = self.model_runner.model
        core = getattr(getattr(model, "language_model", model), "model", model)
        layers = core.layers
        if not hasattr(self, "_br_orig_sink"):
            self._br_orig_sink = int(getattr(layers[0], "hc_sinkhorn_iters", 20))

        if mode == "clean":
            return f"clean:orig_sink={self._br_orig_sink}"

        if mode.startswith("sinkhorn_"):
            k = int(mode.split("_")[1])
            n_set = 0
            for lay in layers:
                if hasattr(lay, "hc_sinkhorn_iters"):
                    lay.hc_sinkhorn_iters = k
                    n_set += 1
                    self._br_fires += 1
            return f"set_sink:{k}:layers={n_set}"

        if mode.startswith("drop_s") and "_L" in mode:
            # Format: drop_s{stream}_L{layer}
            s_part, l_part = mode.split("_L")
            s_idx = int(s_part.replace("drop_s", ""))
            lid = int(l_part)
            lay = layers[lid]

            def _make_drop(stream_idx: int):
                def _hook(_mod, _inp, out):
                    if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                        res = out[1]
                        if res.ndim >= 2 and res.shape[-2] == 4:
                            self._br_fires += 1
                            res2 = res.clone()
                            res2[..., stream_idx, :] = 0.0
                            return (out[0], res2) + out[2:]
                    return out
                return _hook

            self._br_hooks.append(lay.register_forward_hook(_make_drop(s_idx)))
            return f"set:drop_s{s_idx}_L{lid}"

        return f"unknown:{mode}"


def _top20(lp_dict: Any) -> List[List[Any]]:
    if not lp_dict:
        return []
    items = sorted(((int(k), float(v.logprob)) for k, v in lp_dict.items()), key=lambda kv: kv[1], reverse=True)[:20]
    return [[tid, round(lp, 6)] for tid, lp in items]


def _wgap(ptop: List[List[Any]], rtop: List[List[Any]]) -> float:
    if not ptop or not rtop:
        return 0.0
    pmap = {tid: lp for tid, lp in ptop}
    pfloor = ptop[-1][1] - 0.5
    num = den = 0.0
    for tid, rlp in rtop:
        p = math.exp(max(-20.0, rlp))
        num += p * abs(pmap.get(tid, pfloor) - rlp)
        den += p
    return num / max(den, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts_ids = []
    for p in PROMPTS_12:
        s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        prompts_ids.append(tok.encode(s, add_special_tokens=False))
    prompts_in = [{"prompt_token_ids": pid} for pid in prompts_ids]

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        enforce_eager=True,
        worker_extension_cls="__main__.MHCAnatomyExt",
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BR] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    param_info = llm.collective_rpc("inspect_mhc_params")[0]
    print(f"[Exp BR] Inspected mHC params across {param_info.get('n_layers')} layers; L0 params={param_info['layers'][0]['param_names'][:6]}", flush=True)

    modes = [
        "clean",
        "sinkhorn_18",
        "sinkhorn_15",
        "sinkhorn_12",
        "sinkhorn_10",
    ]
    for lid in [5, 15, 20, 25, 35]:
        for s_idx in range(4):
            modes.append(f"drop_s{s_idx}_L{lid}")

    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    raw_gen: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        rpc = llm.collective_rpc("set_mhc_mode", args=(mode,))
        outs = llm.generate(prompts_in, sp_gen, use_tqdm=False)
        info = llm.collective_rpc("clear_mhc")
        fires = sum(x.get("fires", 0) for x in info if isinstance(x, dict))
        raw_gen[mode] = {
            "fires": fires,
            "items": [
                {"token_ids": list(o.outputs[0].token_ids), "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])]}
                for o in outs
            ],
        }
        print(f"  [GEN] {mode:16s} | fires={fires:5d} | rpc={rpc[0]}", flush=True)

    llm.collective_rpc("clear_mhc")
    results: Dict[str, Any] = {}
    spans_by_mode: Dict[str, Any] = {}
    for mode in modes:
        items = raw_gen[mode]["items"]
        sc_in = [{"prompt_token_ids": pid + it["token_ids"]} for pid, it in zip(prompts_ids, items)]
        sc_outs = llm.generate(sc_in, sp_score, use_tqdm=False)
        regs, wgaps, p_max = [], [], []
        ag1 = n_tok = 0
        spans = []
        for p_idx, (pid, it, out) in enumerate(zip(prompts_ids, items, sc_outs)):
            plps = out.prompt_logprobs
            plen = len(pid)
            pr = []
            buf = []
            for i, tid in enumerate(it["token_ids"]):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    continue
                d_pos = plps[pos]
                rtop = _top20(d_pos)
                if not rtop:
                    continue
                rmap = {tk: lp for tk, lp in rtop}
                best_tid, best_lp = rtop[0]
                if tid in d_pos:
                    v_ch = d_pos[tid]
                    clp = float(v_ch.logprob if hasattr(v_ch, "logprob") else v_ch)
                else:
                    clp = rmap.get(tid, rtop[-1][1] - 0.5)
                reg = max(0.0, best_lp - clp)
                regs.append(reg)
                pr.append(reg)
                if tid == best_tid:
                    ag1 += 1
                ptop = it["prov_top20"][i] if i < len(it["prov_top20"]) else []
                wgaps.append(_wgap(ptop, rtop))
                n_tok += 1
                if mode in ("clean", "sinkhorn_18", "sinkhorn_15", "sinkhorn_12", "sinkhorn_10") and len(ptop) >= 5:
                    buf.append({"chosen_id": int(tid), "prov_top20": ptop, "ref_top20": rtop})
                    if len(buf) == 16:
                        spans.append({"prompt_idx": p_idx, "steps": buf})
                        buf = []
            p_max.append(max(pr) if pr else 0.0)

        row = {
            "fires": raw_gen[mode]["fires"],
            "n_tokens": n_tok,
            "mean_regret": round(statistics.mean(regs), 5) if regs else 0.0,
            "mean_wgap": round(statistics.mean(wgaps), 5) if wgaps else 0.0,
            "mean_ag1": round(ag1 / max(n_tok, 1), 4),
            "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
            "max_spike": round(max(p_max), 3) if p_max else 0.0,
        }
        results[mode] = row
        if spans:
            spans_by_mode[mode] = spans
        print(
            f"  [SCORE] {mode:16s} | reg={row['mean_regret']:.5f} | wgap={row['mean_wgap']:.5f} "
            f"| ag1={row['mean_ag1']:.4f} | medmax={row['median_max_spike']:.2f} | max={row['max_spike']:.2f}",
            flush=True,
        )

    out_payload = {
        "experiment": "suite107_exp_br_mhc_4stream_highway_map",
        "gpu": "2x NVIDIA B200 (SM100)",
        "n_prompts": len(PROMPTS_12),
        "max_tokens": args.max_tokens,
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "mhc_param_inspection": param_info,
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": out_payload["experiment"], "spans_by_regime": spans_by_mode}))
    print(f"\n[Exp BR] WROTE {args.out_json} and {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
