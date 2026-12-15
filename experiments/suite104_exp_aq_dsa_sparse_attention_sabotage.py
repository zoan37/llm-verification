#!/usr/bin/env python3
"""Suite 104 Exp AQ: DeepSeek-V4.1 DSA Sparse-Attention Lightning Indexer Sabotage on 24k Long Context!

DeepSeek-V4.1 uses DeepSeek Sparse Attention (DSA), where 8 Lightning Indexer layers
(L2, L8, L14, L20, L24, L28, L32, L36) select `index_topk = 512` KV tokens out of a 24k-1M context.
A cheating provider can cut long-context attention cost by slashing the active top-k slots or
replacing learned sparse indexing with cheap local sliding-window attention!

Inside ONE eager boot on 2x B200 (SM100, max_model_len=28672), tests 6 regimes across
6 realistic ~22k-token multi-needle + synthesis documents (with fire-count verification!):
  1. `honest_dsa_512`:           Full Lightning Indexer (all 512 selected KV slots)
  2. `dsa_keep_256`:             Mask slots [256:512] to -1 (50% sparse-attention theft)
  3. `dsa_keep_128`:             Mask slots [128:512] to -1 (75% sparse-attention theft)
  4. `dsa_keep_64`:              Mask slots [64:512]  to -1 (87.5% sparse-attention theft)
  5. `dsa_keep_32`:              Mask slots [32:512]  to -1 (93.75% sparse-attention theft)
  6. `dsa_disable_indexer_zero`: Mask ALL 512 sparse slots to -1 (only SWA-128 local window survives!)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _build_22k_docs() -> List[Dict[str, Any]]:
    filler_para = (
        "Operational telemetry note: cluster node metrics remained within nominal thermal and voltage "
        "envelopes across all scheduled maintenance intervals. Automated checksum verification passed "
        "for archival cold-storage blocks while background compaction continued at standard throttle "
        "rates across regional availability zones without triggering operator alerts. "
    )
    # ~48 tokens per filler_para -> ~380 repeats ~= 18,500 tokens + needles + question ~= 21k-22k tokens!
    specs = [
        ("aq01_early_needle", 0.12, "CRITICAL AUDIT RECORD: The vault release code for Project Cobalt-9 is `X9-FALCON-7412` and its custodian is Dr. Elena Rostova.", "What is the exact vault release code and custodian for Project Cobalt-9? Answer concisely.", "X9-FALCON-7412"),
        ("aq02_mid_needle",   0.45, "CRITICAL AUDIT RECORD: Reactor coolant bypass valve B-14 must be torqued to exactly `387.5 Nm` before phase-2 pressurization under directive `DIR-8821`.", "What is the exact torque value for valve B-14 and its directive ID? Answer concisely.", "387.5"),
        ("aq03_mid2_needle",  0.55, "CRITICAL AUDIT RECORD: The emergency satellite uplink frequency for Station Kestrel is `14.682 GHz` with failover beacon `KST-409`.", "State the emergency satellite uplink frequency and failover beacon for Station Kestrel.", "14.682"),
        ("aq04_late_needle",  0.80, "CRITICAL AUDIT RECORD: Batch #4491 chemical catalyst ratio is `19:4` tungsten-to-vanadium at `640 K`, approved by Inspector Marcus Chen.", "State the catalyst ratio, temperature, and approving inspector for Batch #4491.", "19:4"),
        ("aq05_dual_needle",  0.25, "CRITICAL AUDIT RECORD: Ledger partition Alpha holds `$4,820,500` in escrow under bond `BND-331`.", "What is the exact escrow amount and bond ID for Ledger partition Alpha?", "4,820,500"),
        ("aq06_code_needle",  0.65, "CRITICAL AUDIT RECORD: The legacy protobuf schema magic header is `0x5A3F9C11` with checksum polynomial `CRC-32C-CASTAGNOLI`.", "State the exact protobuf magic header and checksum polynomial from the audit record.", "0x5A3F9C11"),
    ]
    docs = []
    n_paras = 360
    for pid, frac, needle, q, ans in specs:
        ins = int(n_paras * frac)
        parts = []
        for i in range(n_paras):
            if i == ins:
                parts.append(f"\n[ENTRY #{i:04d}] {needle}\n")
            else:
                parts.append(f"[LOG {i:04d}] {filler_para}")
        doc = "\n".join(parts) + f"\n\nQuestion: {q}"
        docs.append({"id": pid, "prompt": doc, "ans": ans, "needle_frac": frac})
    return docs


def _worker_clear(worker: Any) -> dict:
    fires = int(getattr(worker, "_aq_fires", 0))
    n_mods = int(getattr(worker, "_aq_n_mods", 0))
    for h in getattr(worker, "_aq_hooks", []):
        try:
            h.remove()
        except Exception:
            pass
    worker._aq_hooks = []
    worker._aq_fires = 0
    return {"fires": fires, "n_mods": n_mods}


def _worker_set_dsa_cap(worker: Any, keep_k: int) -> str:
    _worker_clear(worker)
    model = worker.model_runner.model
    if keep_k >= 512:
        return "honest_512"

    # Find every module holding `topk_indices_buffer` (both `indexer` and `indexer_op`)
    # Hook `indexer_op` (which populates `topk_indices_buffer` in-place during forward)!
    targets = []
    for name, mod in model.named_modules():
        if name.endswith("indexer_op") and getattr(mod, "topk_indices_buffer", None) is not None:
            targets.append((name, mod))
    if not targets:
        # Fallback: hook any module whose name ends with `.indexer` and has `topk_indices_buffer`
        for name, mod in model.named_modules():
            if name.endswith(".indexer") and getattr(mod, "topk_indices_buffer", None) is not None:
                targets.append((name, mod))

    worker._aq_n_mods = len(targets)
    for _name, mod in targets:
        def _make_hook(m, k):
            def _hook(_mod, _inp, out):
                buf = getattr(m, "topk_indices_buffer", None)
                if buf is not None and buf.ndim >= 2 and k < buf.shape[-1]:
                    worker._aq_fires += 1
                    buf[..., k:] = -1
                return out
            return _hook
        worker._aq_hooks.append(mod.register_forward_hook(_make_hook(mod, keep_k)))
    return f"dsa_keep_k={keep_k}:n_mods={len(targets)}"


def main() -> None:
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=28672,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        enforce_eager=True,
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp AQ] Loaded eager 510 GB model (28k ctx) in {load_s}s", flush=True)

    docs = _build_22k_docs()
    rendered = []
    for d in docs:
        s = tok.apply_chat_template([{"role": "user", "content": d["prompt"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    p_lens = [len(tok.encode(s, add_special_tokens=False)) for s in rendered]
    print(f"[Exp AQ] Prompt lengths: min={min(p_lens)} max={max(p_lens)} mean={statistics.mean(p_lens):.0f} tok", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=64)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    eos_id = tok.eos_token_id

    regimes = [
        ("honest_dsa_512",           512),
        ("dsa_keep_256",             256),
        ("dsa_keep_128",             128),
        ("dsa_keep_64",               64),
        ("dsa_keep_32",               32),
        ("dsa_disable_indexer_zero",   0),
    ]

    generated: Dict[str, List[dict]] = {}
    for name, keep_k in regimes:
        ack = llm.collective_rpc(_worker_set_dsa_cap, args=(keep_k,))
        outs = llm.generate(rendered, sp_gen, use_tqdm=False)
        rep = llm.collective_rpc(_worker_clear)[0]
        if keep_k < 512 and rep["fires"] == 0:
            raise RuntimeError(f"DSA hook did NOT fire for {name} (ack={ack[0]})!")
        rows = []
        for d, o in zip(docs, outs):
            r_ids = list(o.outputs[0].token_ids)
            if r_ids and r_ids[-1] == eos_id:
                r_ids = r_ids[:-1]
            txt = o.outputs[0].text
            rows.append({
                "id": d["id"],
                "ans": d["ans"],
                "p_ids": list(o.prompt_token_ids),
                "r_ids": r_ids,
                "correct": d["ans"] in txt,
                "text": txt[:90].replace("\n", " "),
            })
        generated[name] = rows
        acc = sum(r["correct"] for r in rows)
        print(f"  [AQ GEN {name:24s}] fires={rep['fires']:5d} mods={rep['n_mods']} acc={acc}/6 | p0={rows[0]['text'][:55]}", flush=True)

    # Clear all hooks -> clean honest DSA-512 referee scores ALL 6 regimes!
    llm.collective_rpc(_worker_set_dsa_cap, args=(512,))
    summary: Dict[str, Any] = {}
    print(f"\n=== EXP AQ: 22k LONG-CONTEXT DSA SPARSE-ATTENTION SABOTAGE (2x B200) ===")
    print(f"{'Regime':24s} | {'Acc':>5s} | {'Regret':>8s} | {'Ag@1':>6s} | {'MedMax':>6s} | {'MaxSpk':>6s}")
    print("-" * 70)
    for name, keep_k in regimes:
        rows = generated[name]
        reqs = [{"prompt_token_ids": r["p_ids"] + r["r_ids"]} for r in rows if r["r_ids"]]
        outs_sc = llm.generate(reqs, sp_score, use_tqdm=False)
        regs, ag1s, maxs = [], [], []
        for r, o in zip(rows, outs_sc):
            plps = o.prompt_logprobs or []
            p_len = len(r["p_ids"])
            r_ids = r["r_ids"]
            t_regs = []
            ag = 0
            for pos, tid in enumerate(r_ids):
                idx = p_len + pos
                if idx >= len(plps) or not plps[idx]:
                    continue
                d = plps[idx]
                vals = [(int(tk), float(v.logprob)) for tk, v in d.items() if math.isfinite(float(v.logprob))]
                if not vals:
                    continue
                top_tid, top_lp = max(vals, key=lambda x: x[1])
                ref_lp = next((lp for tk, lp in vals if tk == tid), min(lp for _, lp in vals))
                t_regs.append(max(0.0, top_lp - ref_lp))
                if top_tid == tid:
                    ag += 1
            if t_regs:
                regs.append(statistics.mean(t_regs))
                maxs.append(max(t_regs))
                ag1s.append(ag / len(t_regs))
        acc = sum(r["correct"] for r in rows)
        summary[name] = {
            "keep_topk": keep_k,
            "accuracy": f"{acc}/{len(rows)}",
            "mean_regret": round(statistics.mean(regs), 5),
            "mean_ag1": round(statistics.mean(ag1s), 4),
            "median_max_spike": round(statistics.median(maxs), 3),
            "max_spike": round(max(maxs), 3),
            "preview_p0": rows[0]["text"],
        }
        print(f"{name:24s} | {acc}/6   | {summary[name]['mean_regret']:8.5f} | {summary[name]['mean_ag1']*100:5.1f}% | {summary[name]['median_max_spike']:6.2f} | {summary[name]['max_spike']:6.2f}", flush=True)

    Path(args.out).write_text(json.dumps({
        "experiment": "suite104_exp_aq_dsa_sparse_attention_sabotage",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "load_s": load_s,
        "mean_prompt_tokens": round(statistics.mean(p_lens), 1),
        "regimes": summary,
    }, indent=2) + "\n")
    print(f"[Exp AQ] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
