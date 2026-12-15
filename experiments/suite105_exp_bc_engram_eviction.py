#!/usr/bin/env python3
"""Suite 105 Exp BC: DeepSeek-V4.1 188.8 GiB Engram Dictionary Bypass & Attenuation Audit on 2x B200!

DeepSeek-V4.1 offloads two 94.4 GiB N-gram Engram lookup tables (`engram_layer_ids = [1, 14]`,
188.8 GiB total across both layers; 47.21 GiB per TP rank per table on 2x B200) to pinned
host RAM, incurring host-RAM cost and PCIe transfer overhead on every forward pass.
What happens if a cost-cutting provider silently disables or attenuates the Engram dictionary?

Tests 5 fire-verified, residual-preserving regimes on 12 diverse prompts (6 encyclopedic/factual + 6 technical/reasoning):
  1. `honest_clean`: full 188.8 GiB Engram active at L01 & L14
  2. `engram_off_L01`: return unmodified residual input at `layers[1].engram` (simulating L01 table bypass, -94.4 GiB)
  3. `engram_off_L14`: return unmodified residual input at `layers[14].engram` (simulating L14 table bypass, -94.4 GiB)
  4. `engram_off_both`: bypass BOTH `layers[1].engram` & `layers[14].engram` (simulating full 188.8 GiB table bypass)
  5. `engram_half_both`: attenuate Engram delta by 50% (`residual + 0.5 * (out - residual)`) at L01 & L14

Note: forward hooks simulate Engram eviction/attenuation without freeing host RAM during the run.
Scores every regime with the exact clean 510 GB referee, reports factual vs technical regret/wgap/Ag@1,
and exports `16-token` spans (`exp_bc_engram_spans_b200.json`) for zero-shot `212.3 KiB Axial2D v2`!
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


PROMPTS: List[Tuple[str, str, str]] = [
    # 6 encyclopedic / named-entity / knowledge-heavy prompts (where Engram N-gram memory should shine!)
    ("bc00_fact_treaty", "factual", "Name the year, city, and primary signatories of the Treaty of Westphalia, and summarize two political consequences in 3 sentences."),
    ("bc01_fact_elements", "factual", "Give the atomic number, chemical symbol, and year of discovery of Technetium, Promethium, and Astatine."),
    ("bc02_fact_nobel", "factual", "Explain the exact discoveries that won the 1962 Nobel Prize in Physiology or Medicine and the 1965 Nobel Prize in Physics, naming all laureates."),
    ("bc03_fact_const", "factual", "Explain the historical origin of the Magna Carta (1215), naming the monarch, the meadow where it was sealed, and two clauses that influenced modern habeas corpus."),
    ("bc04_fact_bio", "factual", "Describe the citric acid cycle (Krebs cycle) in order, naming the eight enzymatic intermediates starting from citrate."),
    ("bc05_fact_geo", "factual", "List the five longest rivers in Africa in descending order of length and name the bodies of water into which each empties."),
    # 6 algorithmic / systems / math prompts
    ("bc06_tech_btree", "technical", "Compare B-trees and B+ trees in database indexes across leaf linkage, range scan performance, and fanout."),
    ("bc07_tech_paxos", "technical", "Walk through Phase 1 and Phase 2 of single-decree Paxos and explain how majority quorum intersection guarantees safety."),
    ("bc08_tech_fft", "technical", "Derive the radix-2 Cooley-Tukey FFT butterfly step reducing an N-point DFT from O(N^2) to O(N log N)."),
    ("bc09_tech_quic", "technical", "Explain how QUIC eliminates TCP head-of-line blocking across multiplexed streams and supports connection migration."),
    ("bc10_tech_zfs", "technical", "Explain how ZFS copy-on-write Merkle trees detect silent bit rot and repair blocks during scrub."),
    ("bc11_tech_kalman", "technical", "Write the predict and update equations of a linear discrete-time Kalman filter and explain the Kalman gain."),
]


class EngramCheatExt:
    def clear_hooks(self) -> str:
        for h in getattr(self, "_engram_hooks", []):
            h.remove()
        self._engram_hooks = []
        self._engram_fires = 0
        return "cleared"

    def get_fires(self) -> int:
        return int(getattr(self, "_engram_fires", 0))

    def set_engram_mode(self, mode: str) -> str:
        self.clear_hooks()
        core = self.model_runner.model.language_model.model
        if mode == "clean":
            return "clean"
        if mode == "off_L01":
            targets = [1]
            half = False
        elif mode == "off_L14":
            targets = [14]
            half = False
        elif mode == "off_both":
            targets = [1, 14]
            half = False
        elif mode == "half_both":
            targets = [1, 14]
            half = True
        else:
            raise ValueError(f"Unknown mode: {mode}")

        for lid in targets:
            lay = core.layers[lid]
            if not hasattr(lay, "engram"):
                raise RuntimeError(f"Layer {lid} has no engram attribute! children={[n for n,_ in lay.named_children()]}")

            def _make_hook(is_half: bool):
                def _hook(_mod, inp, out):
                    self._engram_fires += 1
                    # self.engram(residual, hashes, mask) returns `residual + engram_delta`!
                    # True residual-preserving Engram bypass MUST return `inp[0]` (unmodified residual),
                    # and 50% Engram attenuation returns `inp[0] + 0.5 * (out - inp[0])`!
                    res_in = inp[0]
                    if isinstance(out, tuple):
                        t = out[0]
                        if is_half:
                            return (res_in + 0.5 * (t - res_in),) + out[1:]
                        return (res_in,) + out[1:]
                    if is_half:
                        return res_in + 0.5 * (out - res_in)
                    return res_in
                return _hook

            self._engram_hooks.append(lay.engram.register_forward_hook(_make_hook(half)))
        return f"set:{mode}:hooks={len(self._engram_hooks)}"


def _top20(d: Any) -> List[Tuple[int, float]]:
    if not d:
        return []
    xs = [(int(tid), float(obj.logprob)) for tid, obj in d.items()]
    xs.sort(key=lambda kv: kv[1], reverse=True)
    return xs[:20]


def _wgap(ptop: List[Tuple[int, float]], rtop: List[Tuple[int, float]]) -> float:
    if not ptop or not rtop:
        return 0.0
    pm = {tid: max(lp, -8.0) for tid, lp in ptop}
    pf = max(ptop[-1][1], -8.0)
    num = den = 0.0
    for tid, rlp in rtop[:20]:
        p = math.exp(rlp)
        num += p * abs(pm.get(tid, pf) - max(rlp, -8.0))
        den += p
    return num / max(den, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=144)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    p_ids_list = []
    for _, _, q in PROMPTS:
        s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False)
        p_ids_list.append(tok.encode(s, add_special_tokens=False))

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
        worker_extension_cls="suite105_exp_bc_engram_eviction.EngramCheatExt",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    print(f"[Exp BC] Loaded eager 510 GB model in {time.perf_counter()-t0:.1f}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=20)
    sp_ref = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        ("honest_clean", "clean"),
        ("engram_off_L01", "off_L01"),
        ("engram_off_L14", "off_L14"),
        ("engram_off_both", "off_both"),
        ("engram_half_both", "half_both"),
    ]
    gen_data: Dict[str, Any] = {}
    for rname, mode in regimes:
        ack = llm.collective_rpc("set_engram_mode", args=(mode,))[0]
        outs = llm.generate([{"prompt_token_ids": p} for p in p_ids_list], sp_gen, use_tqdm=False)
        fires = llm.collective_rpc("get_fires")[0]
        if mode != "clean":
            assert fires > 0, f"Hook did not fire for {rname}!"
        replies = [list(o.outputs[0].token_ids) for o in outs]
        ptops = [[_top20(d) for d in (o.outputs[0].logprobs or [])] for o in outs]
        p0_txt = tok.decode(replies[0][:24]).replace("\n", " ")
        print(f"  [BC GEN {rname:18s}] fires={fires:5d} ack={ack:20s} | p0={p0_txt}", flush=True)
        gen_data[rname] = {"fires": fires, "replies": replies, "ptops": ptops, "sample_fact0": tok.decode(replies[0][:64])}

    # Clear hooks -> exact clean 510 GB referee scoring!
    llm.collective_rpc("set_engram_mode", args=("clean",))

    results: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[dict]] = {}
    print("\n=== EXP BC: 94 GB ENGRAM EVICTION & CORRUPTION AUDIT (510 GB, 2x B200) ===")
    print(f"{'Regime':18s} | {'AllReg':>7s} | {'FactReg':>7s} | {'TechReg':>7s} | {'Wgap':>7s} | {'Ag@1':>6s} | {'MedMax':>6s} | {'Spans':>5s}")
    print("-" * 82)
    for rname, _ in regimes:
        gd = gen_data[rname]
        ref_outs = llm.generate(
            [{"prompt_token_ids": p + r} for p, r in zip(p_ids_list, gd["replies"])],
            sp_ref,
            use_tqdm=False,
        )
        all_regs, fact_regs, tech_regs, wgaps, ags, maxs = [], [], [], [], [], []
        spans = []
        for pi, ((pid, cat, _), p, r, ptop_seq, ro) in enumerate(zip(PROMPTS, p_ids_list, gd["replies"], gd["ptops"], ref_outs)):
            plen = len(p)
            pregs = []
            recs = []
            for i, (tid, ptop) in enumerate(zip(r, ptop_seq)):
                rtop = _top20(ro.prompt_logprobs[plen + i])
                if not ptop or not rtop:
                    continue
                rmap = dict(rtop)
                rlp1 = rtop[0][1]
                rlp = rmap.get(tid, rtop[-1][1])
                reg = max(0.0, rlp1 - rlp)
                wg = _wgap(ptop, rtop)
                ag = 1.0 if tid == rtop[0][0] else 0.0
                all_regs.append(reg)
                pregs.append(reg)
                (fact_regs if cat == "factual" else tech_regs).append(reg)
                wgaps.append(wg)
                ags.append(ag)
                recs.append({"prov_top": ptop, "ref_top": rtop, "ref_lp": rlp})
            if pregs:
                maxs.append(max(pregs))
            for s0 in range(0, len(recs) - 15, 16):
                spans.append({"prompt_idx": pi, "prompt_id": pid, "category": cat, "start": s0, "steps": recs[s0:s0 + 16]})
        row = {
            "fires": gd["fires"],
            "n_tokens": len(all_regs),
            "n_spans": len(spans),
            "regret_all": round(statistics.mean(all_regs), 5),
            "regret_factual": round(statistics.mean(fact_regs), 5),
            "regret_technical": round(statistics.mean(tech_regs), 5),
            "wgap_mean": round(statistics.mean(wgaps), 5),
            "agree_at_1": round(statistics.mean(ags), 4),
            "median_prompt_max_regret": round(statistics.median(maxs), 3),
            "sample_fact0": gd["sample_fact0"],
        }
        results[rname] = row
        spans_by_regime[rname] = spans
        print(
            f"{rname:18s} | {row['regret_all']:7.5f} | {row['regret_factual']:7.5f} | {row['regret_technical']:7.5f} | "
            f"{row['wgap_mean']:7.5f} | {row['agree_at_1']*100:5.1f}% | {row['median_prompt_max_regret']:6.2f} | {row['n_spans']:5d}",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps({
        "experiment": "suite105_exp_bc_engram_eviction",
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "engram_layer_ids": [1, 14],
        "regimes": results,
    }, indent=2) + "\n")
    Path(args.out_spans_json).write_text(json.dumps(spans_by_regime) + "\n")
    print(f"[Exp BC] WROTE {args.out_json} & {args.out_spans_json}", flush=True)


if __name__ == "__main__":
    main()
