#!/usr/bin/env python3
"""Suite 106 Exp BI: 52.9k-Token 4-Needle Multi-Hop Synthesis Unsorted DSA Buffer Suffix-Masking
Curve (`topk_indices_buffer[..., k:] = -1`, k: 512 -> 256 -> 128 -> 64 -> 32 -> 0) on 4x H200 NVL.

Extends Suite 104 Exp AQ (20.2k single-needle) to ~52,920-token 4-needle multi-hop arithmetic
synthesis (4 needles scattered at 15%, 40%, 65%, 85% depth; model must retrieve all 4 numbers AND
compute their exact sum). Note: masks the unsorted `topk_indices_buffer` suffix (distinct from
score-sorted `config.index_topk`; see Suite 107 Exp BP for true score-sorted `index_topk`).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


class DSASabotage64kExt:
    def clear_dsa(self) -> dict:
        fires = int(getattr(self, "_bi_fires", 0))
        n_mods = int(getattr(self, "_bi_n_mods", 0))
        for h in getattr(self, "_bi_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._bi_hooks = []
        self._bi_fires = 0
        return {"fires": fires, "n_mods": n_mods}

    def set_dsa_keep(self, keep_k: int) -> str:
        self.clear_dsa()
        if keep_k >= 512:
            return "honest_512"
        model = self.model_runner.model
        targets = []
        for name, mod in model.named_modules():
            if name.endswith("indexer_op") and getattr(mod, "topk_indices_buffer", None) is not None:
                targets.append((name, mod))
        if not targets:
            for name, mod in model.named_modules():
                if name.endswith(".indexer") and getattr(mod, "topk_indices_buffer", None) is not None:
                    targets.append((name, mod))
        self._bi_n_mods = len(targets)
        for _name, mod in targets:
            def _make(m, k):
                def _hook(_mod, _inp, out):
                    buf = getattr(m, "topk_indices_buffer", None)
                    if buf is not None and buf.ndim >= 2 and k < buf.shape[-1]:
                        self._bi_fires += 1
                        buf[..., k:] = -1
                    return out
                return _hook
            self._bi_hooks.append(mod.register_forward_hook(_make(mod, keep_k)))
        return f"set_dsa_keep:{keep_k}:mods={len(targets)}"


DOCS_SPEC = [
    ("bi0_grid",   [("Alpha", 137), ("Beta", 284), ("Gamma", 419), ("Delta", 562)], 1402),
    ("bi1_vault",  [("North", 215), ("East", 348), ("South", 173), ("West", 491)], 1227),
    ("bi2_orbit",  [("Beacon-1", 312), ("Beacon-2", 189), ("Beacon-3", 446), ("Beacon-4", 275)], 1222),
    ("bi3_ledger", [("Batch-A", 428), ("Batch-B", 164), ("Batch-C", 357), ("Batch-D", 239)], 1188),
]


def _filler(idx: int) -> str:
    return (
        f"[Telemetry {idx:04d}] Subsystem monitor node {idx % 89:02d} verified nominal pressure "
        f"{1010 + (idx % 17)}.{(idx * 3) % 10} hPa, bus voltage 48.{(idx % 9)} V, thermal margin "
        f"+{12 + (idx % 8)} C, and periodic checksum validation OK across redundant optical links.\n"
    )


def _build_64k_docs(tok: Any) -> List[Dict[str, Any]]:
    # ~58 tokens per filler line -> 1,100 lines ~= 63,800 tokens!
    n_lines = 1100
    depths = [0.15, 0.40, 0.65, 0.85]
    docs = []
    for doc_id, pairs, total in DOCS_SPEC:
        ins_map = {int(n_lines * d): (k, v) for d, (k, v) in zip(depths, pairs)}
        chunks = []
        for i in range(n_lines):
            if i in ins_map:
                k, v = ins_map[i]
                chunks.append(f"\n[CRITICAL AUDIT VALUE] Sector {k} recorded exact allocation count = {v}.\n")
            chunks.append(_filler(i))
        names = ", ".join(k for k, _ in pairs)
        q = (
            f"List the exact allocation counts recorded for {names}, and then compute their exact sum. "
            f"Keep the answer concise and end with `SUM = <integer>`."
        )
        body = "".join(chunks) + f"\n\nQuestion: {q}"
        s = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True, thinking=False)
        ids = tok.encode(s, add_special_tokens=False)
        docs.append({"id": doc_id, "prompt_ids": ids, "pairs": pairs, "sum": total})
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    docs = _build_64k_docs(tok)
    mean_ptok = statistics.mean(len(d["prompt_ids"]) for d in docs)
    print(f"[Exp BI] Built {len(docs)} 4-needle docs, mean_prompt_tokens={mean_ptok:.1f}", flush=True)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=73728,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        worker_extension_cls="suite106_exp_bi_64k_dsa_multihop.DSASabotage64kExt",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BI] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    caps = [
        ("honest_dsa_512", 512),
        ("dsa_keep_256", 256),
        ("dsa_keep_128", 128),
        ("dsa_keep_64", 64),
        ("dsa_keep_32", 32),
        ("dsa_disable_0", 0),
    ]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    gens: Dict[str, Tuple[List[List[int]], List[str], int, float]] = {}
    for name, k in caps:
        llm.collective_rpc("set_dsa_keep", args=(k,))
        tg0 = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": d["prompt_ids"]} for d in docs], sp_gen, use_tqdm=False)
        gs = time.perf_counter() - tg0
        info = llm.collective_rpc("clear_dsa")
        fires = sum(int(x["fires"]) for x in info)
        if k < 512 and fires == 0:
            raise RuntimeError(f"DSA sabotage {name} had 0 hook fires!")
        gens[name] = ([list(o.outputs[0].token_ids) for o in outs], [o.outputs[0].text for o in outs], fires, gs)
        print(f"  [GEN] {name:16s} | fires={fires:5d} | gen_s={gs:.2f}s", flush=True)

    # Score all 6 regimes cleanly with full honest_dsa_512 referee!
    llm.collective_rpc("set_dsa_keep", args=(512,))
    results: Dict[str, Any] = {}
    print(f"\n{'Regime':16s} | {'Needles':>7s} | {'Sums':>5s} | {'MeanReg':>8s} | {'Ag@1':>6s} | {'MedMax':>6s} | {'MaxSpk':>6s}")
    print("-" * 72)
    for name, k in caps:
        g_ids, g_txts, fires, gs = gens[name]
        outs = llm.generate(
            [{"prompt_token_ids": d["prompt_ids"] + gid} for d, gid in zip(docs, g_ids)],
            sp_score,
            use_tqdm=False,
        )
        needles_ok = 0
        sums_ok = 0
        all_regs: List[float] = []
        p_max: List[float] = []
        ag1_hits = 0
        n_tok = 0
        for d, gid, gtxt, out in zip(docs, g_ids, g_txts, outs):
            for _, val in d["pairs"]:
                if str(val) in gtxt:
                    needles_ok += 1
            if str(d["sum"]) in gtxt:
                sums_ok += 1
            plps = out.prompt_logprobs
            plen = len(d["prompt_ids"])
            pr = []
            for i, tid in enumerate(gid):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    continue
                mp = plps[pos]
                best_tid, best_lp = max(((int(tk), float(v.logprob)) for tk, v in mp.items()), key=lambda kv: kv[1])
                clp = float(mp[tid].logprob) if tid in mp else best_lp - 10.0
                reg = max(0.0, best_lp - clp)
                all_regs.append(reg)
                pr.append(reg)
                if tid == best_tid:
                    ag1_hits += 1
                n_tok += 1
            p_max.append(max(pr) if pr else 0.0)

        row = {
            "keep_k": k,
            "fires": fires,
            "gen_s": round(gs, 2),
            "needles_found": f"{needles_ok}/16",
            "exact_sums": f"{sums_ok}/4",
            "n_tokens": n_tok,
            "mean_regret": round(statistics.mean(all_regs), 5) if all_regs else None,
            "mean_ag1": round(ag1_hits / max(n_tok, 1), 4),
            "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
            "max_spike": round(max(p_max), 3) if p_max else 0.0,
            "sample_doc0": g_txts[0][:160],
        }
        results[name] = row
        print(
            f"{name:16s} | {row['needles_found']:>7s} | {row['exact_sums']:>5s} | "
            f"{row['mean_regret']:8.5f} | {row['mean_ag1']*100:5.1f}% | "
            f"{row['median_max_spike']:6.2f} | {row['max_spike']:6.2f}",
            flush=True,
        )

    out_payload = {
        "experiment": "suite106_exp_bi_64k_dsa_multihop",
        "gpu": "4x NVIDIA H200 NVL (SM90, 575 GB HBM3e)",
        "mean_prompt_tokens": round(mean_ptok, 1),
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Exp BI] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
