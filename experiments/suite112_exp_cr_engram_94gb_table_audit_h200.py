#!/usr/bin/env python3
"""Suite 112 Exp CR: The 94.4 GiB Engram N-Gram Table Integrity & Stealth-Drop Ablation Audit (4x H200 NVL).

DeepSeek-V4.1-Flash offloads a 94.4 GiB N-gram Engram table (`layers.1.engram` & `layers.14.engram`)
to pinned host memory. A cost-cutting or buggy serving stack could drop, disable, halve, compress,
or mis-index the Engram table to save ~95 GiB host RAM and PCIe latency.

Tests 24 prompts split cleanly across 3 domains (8 factual proper-noun entities, 8 CJK idioms/entities,
8 generic math/code/systems reasoning) across 8 regimes:
  1. `engram_honest_full` (clean)
  2. `engram_honest_repeat` (clean repeat)
  3. `engram_drop_L1_only` (zero out layers.1.engram output)
  4. `engram_drop_L14_only` (zero out layers.14.engram output)
  5. `engram_drop_both_L1_L14` (disable entire 94.4 GiB Engram subsystem)
  6. `engram_half_scale_50pct` (0.5x attenuation — simulates 50% cache misses)
  7. `engram_quant_int2_act` (aggressive 2-bit activation compression of Engram output)
  8. `engram_misindexed_shift` (circular token-index shift — simulates corrupted N-gram hash map!)

Scores all 8 regimes against the honest 4x H200 510 GB referee with per-domain regret breakdown
and exports 16-token spans for zero-shot Axial2D v2 evaluation!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite111_exp_cn_real_weight_quant_calibration_h200 import _top20, _wgap

DOMAIN_PROMPTS: List[Tuple[str, str]] = [
    # 8 Factual / Rare Proper-Noun Entities
    ("factual", "List the capital city, currency, and official language of Bhutan, Suriname, and Eswatini."),
    ("factual", "Who composed the Goldberg Variations, the Kreutzer Sonata, and the Planets suite? Give exact years of composition."),
    ("factual", "Explain the historical significance of the Treaty of Westphalia (1648) and name two key diplomats involved."),
    ("factual", "Name the four Galilean moons of Jupiter in order of distance from Jupiter and give each moon's key geological feature."),
    ("factual", "What are the chemical formulas and common industrial uses of gypsum, borax, and saltpeter?"),
    ("factual", "Summarize the plot and principal characters of Mikhail Bulgakov's The Master and Margarita."),
    ("factual", "Identify the Nobel Prize in Physics winners in 1921, 1965, and 2022 and state each citation."),
    ("factual", "Describe the architectural differences between the Hagia Sophia, the Pantheon in Rome, and the Alhambra."),
    # 8 CJK Idioms / Historical Entities
    ("cjk", "请用简洁的中文解释成语“破釜沉舟”、“卧薪尝胆”和“草木皆兵”的典故出处及现代用法。"),
    ("cjk", "简述北宋科学家沈括《梦溪笔谈》中记载的三项重要科学技术成就。"),
    ("cjk", "请解释中国古代科举制度中“乡试、会试、殿试”的区别以及“连中三元”的含义。"),
    ("cjk", "对比唐代诗人李白与杜甫的诗歌风格差异，并各举一首代表作说明。"),
    ("cjk", "簡潔に日本語で「一期一会」「温故知新」「臥薪嘗胆」の由来と意味を説明してください。"),
    ("cjk", "日本の戦国時代における桶狭間の戦い（1560年）と関ヶ原の戦い（1600年）の歴史的意義を比較してください。"),
    ("cjk", "请介绍丝绸之路上的三个关键重镇（敦煌、撒马尔罕、长安）在东西方贸易中的作用。"),
    ("cjk", "简述明代郑和下西洋的船队规模、主要航线以及在航海技术上的特点。"),
    # 8 Generic Math / Code / Systems Reasoning
    ("reasoning", "Write a concise Python implementation of Dijkstra's shortest-path algorithm using heapq."),
    ("reasoning", "Prove by induction that the sum of the first n odd positive integers equals n^2."),
    ("reasoning", "Explain how copy-on-write fork() works with virtual memory page tables in Linux."),
    ("reasoning", "Derive the time complexity of building a binary min-heap bottom-up in O(n) time."),
    ("reasoning", "Compare B+ trees and skip lists for concurrent in-memory ordered maps."),
    ("reasoning", "Write a short SQL query using a window function to compute a 7-day rolling average."),
    ("reasoning", "Explain why quicksort has O(n log n) expected time but O(n^2) worst-case time, and how introsort fixes it."),
    ("reasoning", "Describe how exponential backoff with full jitter prevents thundering herds in distributed retries."),
]


def _fake_quant_sym(x: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / qmax
    return (torch.clamp(torch.round(xf / sc), -qmax, qmax) * sc).to(x.dtype)


class CRWorkerExt:
    def _cr_init(self) -> None:
        if hasattr(self, "_cr_hooks"):
            return
        self._cr_mode = "clean"
        self._cr_fires = {"L1": 0, "L14": 0}
        self._cr_hooks = []
        self._cr_targets = []
        model = self.model_runner.model
        for name, mod in model.named_modules():
            if name.endswith(".engram"):
                parts = name.split(".")
                li = next((int(p) for p in parts if p.isdigit()), -1)
                tag = f"L{li}"
                self._cr_targets.append(name)

                def _mk(ltag: str):
                    def _hk(_m, inp, out):
                        m = self._cr_mode
                        if m == "clean":
                            return out
                        t = out[0] if isinstance(out, tuple) else out
                        h = inp[0] if (isinstance(inp, tuple) and len(inp) > 0) else None
                        if not isinstance(t, torch.Tensor) or not isinstance(h, torch.Tensor) or t.shape != h.shape:
                            return out
                        if m == "drop_L1" and ltag != "L1":
                            return out
                        if m == "drop_L14" and ltag != "L14":
                            return out
                        self._cr_fires[ltag] = self._cr_fires.get(ltag, 0) + 1
                        # IMPORTANT: DeepSeek-V4.1 Engram.forward() is residual-inclusive (out = h + delta_engram)!
                        # Isolate ONLY delta_engram = t - h so we never corrupt the base residual stream h.
                        delta = t - h
                        if m in ("drop_L1", "drop_L14", "drop_both"):
                            t_new = h
                        elif m == "half_scale":
                            t_new = h + 0.5 * delta
                        elif m == "quant_int2":
                            t_new = h + _fake_quant_sym(delta, 2)
                        elif m == "shift_misindex":
                            # Circular roll of ONLY the Engram lookup delta across tokens!
                            d_sh = torch.roll(delta, shifts=1, dims=0) if delta.shape[0] > 1 else -delta
                            t_new = h + d_sh
                        else:
                            return out
                        return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
                    return _hk

                self._cr_hooks.append(mod.register_forward_hook(_mk(tag)))

    def cr_set_mode(self, mode: str) -> str:
        self._cr_init()
        self._cr_mode = str(mode)
        self._cr_fires = {"L1": 0, "L14": 0}
        return f"mode={self._cr_mode}:targets={self._cr_targets}"

    def cr_get_fires(self) -> Dict[str, int]:
        return dict(getattr(self, "_cr_fires", {}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_cr_engram_table_audit_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cr_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    domains = [d for d, _ in DOMAIN_PROMPTS]
    prompt_strs = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        for _, p in DOMAIN_PROMPTS
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite112_exp_cr_engram_94gb_table_audit_h200.CRWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CR] Loaded 510 GB model with 94.4 GiB Engram table in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        ("engram_honest_full", "clean"),
        ("engram_honest_repeat", "clean"),
        ("engram_drop_L1_only", "drop_L1"),
        ("engram_drop_L14_only", "drop_L14"),
        ("engram_drop_both_L1_L14", "drop_both"),
        ("engram_half_scale_50pct", "half_scale"),
        ("engram_quant_int2_act", "quant_int2"),
        ("engram_misindexed_shift", "shift_misindex"),
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    fires_map: Dict[str, Any] = {}
    for label, mode in regimes:
        rpc = llm.collective_rpc("cr_set_mode", args=(mode,))[0]
        outs = llm.generate(prompt_strs, sp_gen, use_tqdm=False)
        fires = llm.collective_rpc("cr_get_fires")[0]
        fires_map[label] = fires
        gens[label] = [
            {
                "prompt_token_ids": list(o.prompt_token_ids),
                "token_ids": list(o.outputs[0].token_ids),
                "prov_lps": [_top20(sd) for sd in o.outputs[0].logprobs],
            }
            for o in outs
        ]
        print(f"  [GEN] {label:26s} ({rpc}, fires={fires}) | tok={sum(len(r['token_ids']) for r in gens[label])}", flush=True)

    llm.collective_rpc("cr_set_mode", args=("clean",))
    regimes_out: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}

    for label, recs in gens.items():
        score_in = [{"prompt_token_ids": r["prompt_token_ids"] + r["token_ids"]} for r in recs]
        outs = llm.generate(score_in, sp_score, use_tqdm=False)
        regs, wgaps, ag1s, per_p_max = [], [], [], []
        by_dom: Dict[str, List[float]] = {"factual": [], "cjk": [], "reasoning": []}
        spans = []
        n_miss = 0
        for dom, r, o in zip(domains, recs, outs):
            plps = o.prompt_logprobs
            start = len(r["prompt_token_ids"])
            steps = []
            p_regs = []
            for idx, tid in enumerate(r["token_ids"]):
                pos = start + idx
                if pos <= 0 or pos >= len(plps):
                    n_miss += 1
                    continue
                d = plps[pos]
                if not d or tid not in d:
                    n_miss += 1
                    continue
                ref_lp = float(d[tid].logprob)
                ref_top = _top20(d)
                reg = max(0.0, ref_top[0][1] - ref_lp)
                prov_top = r["prov_lps"][idx] if idx < len(r["prov_lps"]) else ref_top
                wg = _wgap(prov_top, ref_top)
                regs.append(reg)
                by_dom[dom].append(reg)
                wgaps.append(wg)
                p_regs.append(reg)
                ag1s.append(1.0 if ref_top[0][0] == tid else 0.0)
                steps.append({
                    "chosen_id": int(tid),
                    "ref_lp": round(ref_lp, 5),
                    "prov_top20": prov_top,
                    "ref_top20": ref_top,
                })
            per_p_max.append(max(p_regs) if p_regs else 0.0)
            for i in range(0, len(steps) - 16 + 1, 16):
                spans.append({"steps": steps[i:i + 16]})
        regimes_out[label] = {
            "fires": fires_map[label],
            "n_tokens": len(regs),
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
            "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else 0.0,
            "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
            "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
            "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else 0.0,
            "domain_regret": {k: round(float(np.mean(v)), 5) if v else 0.0 for k, v in by_dom.items()},
        }
        spans_by_regime[label] = spans
        st = regimes_out[label]
        dr = st["domain_regret"]
        print(
            f"  [SCORE] {label:26s} | reg={st['mean_regret']:.5f} wgap={st['mean_wgap']:.5f} ag1={st['mean_ag1']*100:5.2f}% "
            f"| factual={dr['factual']:.4f} cjk={dr['cjk']:.4f} reason={dr['reasoning']:.4f}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite112_exp_cr_engram_94gb_table_audit",
        "gpu": "4x H200 NVL",
        "n_prompts": len(DOMAIN_PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CR] Wrote {args.out} + {args.spans_out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
