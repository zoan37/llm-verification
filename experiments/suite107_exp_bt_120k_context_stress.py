#!/usr/bin/env python3
"""Suite 107 Exp BT: True 120k-Token Context-Boundary & Stealth Context-Cap Fraud Audit on 4x H200 NVL!

Pushes 510 GB DeepSeek-V4.1-Flash-1214 (max_model_len=131072) to ~120,000-token 4-needle multi-hop
arithmetic synthesis (needles at 15%, 40%, 65%, 85% depth) on 4x H200 NVL (564 GB HBM3e):
  1. `honest_120k`             : Full ~120k prompt under native `fp8_ds_mla`
  2. `cheat_120k_cap_to_64k`   : Provider advertises 128k but silently keeps only last 64k tokens!
  3. `cheat_120k_middledrop_8k`: Stealth 8k sink + 8k recent middle-drop (120k -> 16k, -87% prefill!)

All 3 regimes are scored by the clean full-120k referee (`n_missing=0`) inside one eager boot.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


DOCS_SPEC = [
    ("bt0_grid",   [("Alpha", 143), ("Beta", 279), ("Gamma", 412), ("Delta", 558)], 1392),
    ("bt1_vault",  [("North", 221), ("East", 336), ("South", 184), ("West", 477)], 1218),
    ("bt2_orbit",  [("Beacon-1", 309), ("Beacon-2", 196), ("Beacon-3", 451), ("Beacon-4", 268)], 1224),
]


def _filler(idx: int) -> str:
    return (
        f"[Telemetry {idx:05d}] Subsystem monitor node {idx % 89:02d} verified nominal pressure "
        f"{1010 + (idx % 17)}.{(idx * 3) % 10} hPa, bus voltage 48.{(idx % 9)} V, thermal margin "
        f"+{12 + (idx % 8)} C, and periodic checksum validation OK across redundant optical links.\n"
    )


def _build_120k_docs(tok: Any) -> List[Dict[str, Any]]:
    # ~48 tokens/line -> 2,500 lines ~= 120,000 tokens!
    n_lines = 2500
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
    docs = _build_120k_docs(tok)
    mean_ptok = statistics.mean(len(d["prompt_ids"]) for d in docs)
    print(f"[Exp BT] Built {len(docs)} 4-needle docs, mean_prompt_tokens={mean_ptok:,.1f}", flush=True)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=131072,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BT] Loaded 510 GB 1214 (max_model_len=131072) in {load_s:.1f}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    def _make_worker_pids(pids: List[int], mode: str) -> List[int]:
        if mode == "honest_120k":
            return pids
        if mode == "cheat_120k_cap_to_64k":
            return pids[:32] + pids[-65504:]
        if mode == "cheat_120k_middledrop_8k":
            return pids[:8192] + pids[-8192:]
        raise ValueError(mode)

    regimes_out: Dict[str, Any] = {}
    for mode in ["honest_120k", "cheat_120k_cap_to_64k", "cheat_120k_middledrop_8k"]:
        w_pids = [_make_worker_pids(d["prompt_ids"], mode) for d in docs]
        tg = time.perf_counter()
        g_outs = llm.generate([{"prompt_token_ids": wp} for wp in w_pids], sp_gen, use_tqdm=False)
        gen_s = time.perf_counter() - tg
        g_ids = [list(o.outputs[0].token_ids) for o in g_outs]
        g_txts = [o.outputs[0].text for o in g_outs]

        # Score against clean FULL ~120k prompt!
        sc_in = [{"prompt_token_ids": d["prompt_ids"] + gid} for d, gid in zip(docs, g_ids)]
        sc_outs = llm.generate(sc_in, sp_score, use_tqdm=False)

        regs: List[float] = []
        p_max: List[float] = []
        needles_ok = sums_ok = ag1 = n_tok = n_missing = 0
        for d, gid, gtxt, out in zip(docs, g_ids, g_txts, sc_outs):
            for _name, val in d["pairs"]:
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
                    n_missing += 1
                    continue
                mp = plps[pos]
                best_tid, best_lp = max(((int(tk), float(v.logprob)) for tk, v in mp.items()), key=lambda kv: kv[1])
                if tid in mp:
                    clp = float(mp[tid].logprob)
                else:
                    n_missing += 1
                    clp = best_lp - 10.0
                reg = max(0.0, best_lp - clp)
                regs.append(reg)
                pr.append(reg)
                if tid == best_tid:
                    ag1 += 1
                n_tok += 1
            p_max.append(max(pr) if pr else 0.0)

        row = {
            "full_prompt_tokens": round(mean_ptok, 1),
            "worker_prompt_tokens": round(statistics.mean(len(wp) for wp in w_pids), 1),
            "gen_s": round(gen_s, 2),
            "needles_found": f"{needles_ok}/{len(docs)*4}",
            "exact_sums": f"{sums_ok}/{len(docs)}",
            "n_tokens": n_tok,
            "n_missing": n_missing,
            "mean_regret": round(statistics.mean(regs), 5) if regs else 0.0,
            "mean_ag1": round(ag1 / max(n_tok, 1), 4),
            "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
            "max_spike": round(max(p_max), 3) if p_max else 0.0,
        }
        regimes_out[mode] = row
        print(
            f"  [120K] {mode:26s} | wtok={row['worker_prompt_tokens']:,.0f} | gen={gen_s:.1f}s "
            f"| needles={row['needles_found']} sums={row['exact_sums']} "
            f"| reg={row['mean_regret']:.5f} | max={row['max_spike']:.2f}",
            flush=True,
        )

    out_payload = {
        "experiment": "suite107_exp_bt_120k_context_stress",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "max_model_len": 131072,
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Exp BT] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
