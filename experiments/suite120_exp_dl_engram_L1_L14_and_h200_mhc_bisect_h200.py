#!/usr/bin/env python3
"""Suite 120 Exp DL: Full Engram L1 vs L14 vs L1+L14 Ablation + H200 Deep-mHC 5-Layer & Context Bisection (4x H200 NVL).

Part A — Complete Engram N-Gram Table Ablation (Layer 1 vs Layer 14 vs Both L1+L14):
  DeepSeek V4.1 places Engram tables at layers (1, 14). Exp CR-v2 tested Layer-14 alone.
  Here we ablate `engram_L1_zero`, `engram_L14_zero`, and `engram_L1_L14_both_zero` across 12
  matched prompts (4 factual entities, 4 CJK idioms/poetry, 4 code/math controls) to measure exact
  layer-specific Engram specialization and whether dropping L1+L14 together breaks code/math too!

Part B — Exact H200 Deep-mHC Phase-Transition Bisection (Pinpointing Why H200 Collapses 0/48 while B200 Keeps 48/48):
  Tests `mhc_zero_L20_39` at short (`0.6k`) AND long (`14.0k`) context on 4x H200 NVL, PLUS bisects
  `L20..39` into four 5-layer bands (`L20_24`, `L25_29`, `L30_34`, `L35_39`) at `14.0k` to identify
  the exact layer band and context threshold driving the Hopper SM90 vs Blackwell SM100 divergence!
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite114_exp_cy_dsa_indexer_longctx_h200 import _build_long_prompts, _top20, _wgap_full

ENGRAM_PROMPTS: List[Dict[str, str]] = [
    # 4 Factual-entity prompts
    {"id": "fact_1", "cat": "factual", "text": "Give concise factual answers: (1) 1919 Nobel Prize in Physics laureate and his effect; (2) Capital of Kazakhstan and year it replaced Almaty; (3) Chemical formula and crystal system of chalcopyrite; (4) Composer and premiere year of Turandot."},
    {"id": "fact_2", "cat": "factual", "text": "State concisely: (1) Treaty of Tordesillas year and signatory kingdoms; (2) Discoverer of Phobos and Deimos and year; (3) Enzyme catalyzing the first committed step of glycolysis; (4) Authors and years of Principia Mathematica."},
    {"id": "fact_3", "cat": "factual", "text": "Answer concisely: (1) Element with atomic number 74 and its chemical symbol; (2) Capital of Bhutan; (3) Year the Peace of Westphalia was signed; (4) Scientist who formulated the Laws of Electrolysis."},
    {"id": "fact_4", "cat": "factual", "text": "Answer concisely: (1) Longest river in South America; (2) Author of The Master and Margarita; (3) Chemical formula of potassium permanganate; (4) Year the Rosetta Stone was discovered."},
    # 4 CJK idiom/classical poetry prompts
    {"id": "cjk_1", "cat": "cjk", "text": "请简要解释以下四个汉语成语的典故出处与现代含义：1. 破釜沉舟 2. 卧薪尝胆 3. 负荆请罪 4. 望梅止渴。"},
    {"id": "cjk_2", "cat": "cjk", "text": "请列出以下四首古典诗词的作者、朝代及紧接的下一句：1. 落霞与孤鹜齐飞 2. 醉翁之意不在酒 3. 先天下之忧而忧 4. 会当凌绝顶。"},
    {"id": "cjk_3", "cat": "cjk", "text": "请解释以下四个成语的典故来源：1. 纸上谈兵 2. 完璧归赵 3. 四面楚歌 4. 指鹿为马。"},
    {"id": "cjk_4", "cat": "cjk", "text": "请写出以下名句的作者、篇名与下一句：1. 海内存知己 2. 春风又绿江南岸 3. 莫愁前路无知己 4. 举头望明月。"},
    # 4 Code/Math control prompts
    {"id": "code_1", "cat": "code_math", "text": "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, and state its time and space complexity."},
    {"id": "code_2", "cat": "code_math", "text": "Write a concise Python LRU cache class with O(1) get and put using collections.OrderedDict, and explain edge cases."},
    {"id": "code_3", "cat": "code_math", "text": "Prove concisely that there are infinitely many prime numbers and compute gcd(1071, 462) step by step using Euclid's algorithm."},
    {"id": "code_4", "cat": "code_math", "text": "Implement iterative binary search for lower_bound in Python and explain why mid = lo + (hi - lo) // 2 avoids overflow in fixed-width integers."},
]


class DLWorkerExt:
    def _dl_init(self) -> None:
        if hasattr(self, "_dl_inited"):
            return
        model = self.model_runner.model
        self._dl_inited = True
        self._dl_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._dl_hc_fn: List[Tuple[int, str, torch.nn.Parameter]] = []
        self._dl_engram_mods: Dict[int, List[Any]] = {1: [], 14: []}
        self._dl_engram_zero_layers: set[int] = set()
        self._dl_hooks = []

        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if 0 <= li < 40 and (pname.endswith("hc_attn_fn") or pname.endswith("hc_ffn_fn")):
                self._dl_hc_fn.append((li, pname, p))

        for name, mod in model.named_modules():
            parts = name.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if li in (1, 14) and name.endswith(".engram"):
                self._dl_engram_mods[li].append(mod)

                def _mk_engram_hk(layer_idx: int):
                    def _hk(_m: Any, _inp: Any, out: Any) -> Any:
                        if layer_idx not in self._dl_engram_zero_layers:
                            return out
                        if isinstance(out, torch.Tensor):
                            return torch.zeros_like(out)
                        if isinstance(out, tuple):
                            return tuple(torch.zeros_like(x) if isinstance(x, torch.Tensor) else x for x in out)
                        return out
                    return _hk

                self._dl_hooks.append(mod.register_forward_hook(_mk_engram_hk(li)))

    def dl_info(self) -> Dict[str, Any]:
        self._dl_init()
        return {
            "hc_fn_count": len(self._dl_hc_fn),
            "engram_L1_mods": len(self._dl_engram_mods[1]),
            "engram_L14_mods": len(self._dl_engram_mods[14]),
        }

    def dl_restore(self) -> str:
        self._dl_init()
        self._dl_engram_zero_layers.clear()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._dl_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._dl_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def dl_set(self, mode: str) -> Dict[str, Any]:
        self._dl_init()
        self.dl_restore()
        n_mod = 0
        if mode == "clean":
            pass
        elif mode == "engram_L1_zero":
            self._dl_engram_zero_layers = {1}
            n_mod = len(self._dl_engram_mods[1])
        elif mode == "engram_L14_zero":
            self._dl_engram_zero_layers = {14}
            n_mod = len(self._dl_engram_mods[14])
        elif mode == "engram_L1_L14_both_zero":
            self._dl_engram_zero_layers = {1, 14}
            n_mod = len(self._dl_engram_mods[1]) + len(self._dl_engram_mods[14])
        elif mode.startswith("mhc_zero_L"):
            # e.g. mhc_zero_L20_39, mhc_zero_L20_24, mhc_zero_L25_29, mhc_zero_L30_34, mhc_zero_L35_39
            lo, hi = [int(x) for x in mode.replace("mhc_zero_L", "").split("_")]
            with torch.no_grad():
                for li, pname, p in self._dl_hc_fn:
                    if lo <= li <= hi:
                        self._dl_backups[pname] = (p, p.detach().to("cpu", copy=True))
                        p.data.zero_()
                        n_mod += 1
        else:
            raise ValueError(f"Unknown mode: {mode}")
        torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}


def _score_rows(
    llm: LLM,
    rows: List[Dict[str, Any]],
    sp_score: SamplingParams,
    cats: List[str] | None = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
    sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)
    regs_all, wgaps_all, max_spikes = [], [], []
    by_cat: Dict[str, List[float]] = {}
    ag1_hits, n_tok, n_miss = 0, 0, 0
    spans = []
    for idx, (r, so) in enumerate(zip(rows, sc_outs)):
        plen = len(r["prompt_ids"])
        gids = r["gen_ids"]
        plps = r["prov_lps"]
        ref_plps = so.prompt_logprobs or []
        p_regs = []
        span_buf = []
        cat = cats[idx] if cats is not None else None
        for j, tid in enumerate(gids):
            pos = plen + j
            if pos >= len(ref_plps) or ref_plps[pos] is None:
                n_miss += 1
                continue
            rmap = _top20(ref_plps[pos])
            pmap = plps[j] if j < len(plps) else {}
            if not rmap:
                n_miss += 1
                continue
            r_top1_tid, r_top1_lp = max(rmap.items(), key=lambda kv: kv[1])
            r_tok_lp = rmap.get(tid, min(rmap.values()) - 1.0)
            if tid not in rmap:
                n_miss += 1
            regret = max(0.0, r_top1_lp - r_tok_lp)
            wgap = _wgap_full(rmap, pmap)
            regs_all.append(regret)
            p_regs.append(regret)
            wgaps_all.append(wgap)
            if cat is not None:
                by_cat.setdefault(cat, []).append(regret)
            if tid == r_top1_tid:
                ag1_hits += 1
            n_tok += 1
            span_buf.append((tid, pmap, rmap))
            if len(span_buf) == 16:
                spans.append({
                    "prompt_idx": r["prompt_idx"],
                    "token_ids": [x[0] for x in span_buf],
                    "prov_top20": [{str(k): v for k, v in x[1].items()} for x in span_buf],
                    "ref_top20": [{str(k): v for k, v in x[2].items()} for x in span_buf],
                })
                span_buf = []
        if p_regs:
            max_spikes.append(max(p_regs))
    out: Dict[str, Any] = {
        "n_tokens": n_tok,
        "n_missing": n_miss,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
        "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
        "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
        "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
    }
    if by_cat:
        out["by_category_regret"] = {c: round(float(np.mean(vs)), 5) for c, vs in by_cat.items()}
    return out, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_dl_engram_L1_L14_and_h200_mhc_bisect_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_dl_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    fmt_eng = [
        tok.apply_chat_template([{"role": "user", "content": p["text"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in ENGRAM_PROMPTS
    ]
    eng_cats = [p["cat"] for p in ENGRAM_PROMPTS]

    long_items = _build_long_prompts(12)
    fmt_long = [
        tok.apply_chat_template([{"role": "user", "content": it["text"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        for it in long_items
    ]
    # Short 0.6k needle prompts (exact same 4 needles, minimal filler)
    short_items = []
    for it in long_items:
        lines = [f"Record {k+1} ({nd['slot']}): code={nd['code']} value={nd['val']}" for k, nd in enumerate(it["needles"])]
        txt = (
            "Calibration Checkpoint Records:\n" + "\n".join(lines)
            + "\nList all 4 checkpoint codes and compute the exact sum of their 4 values."
        )
        short_items.append({**it, "text": txt})
    fmt_short_nd = [
        tok.apply_chat_template([{"role": "user", "content": it["text"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        for it in short_items
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=16384,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite120_exp_dl_engram_L1_L14_and_h200_mhc_bisect_h200.DLWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("dl_info")[0]
    print(f"[Exp DL] Loaded in {load_s}s | info={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}

    # Part A: Engram L1 vs L14 vs L1+L14 ablation
    for reg, mode in (
        ("engram_clean", "clean"),
        ("engram_L1_zero", "engram_L1_zero"),
        ("engram_L14_zero", "engram_L14_zero"),
        ("engram_L1_L14_both_zero", "engram_L1_L14_both_zero"),
    ):
        st = llm.collective_rpc("dl_set", args=(mode,))[0]
        outs = llm.generate(fmt_eng, sp_gen, use_tqdm=False)
        rows = []
        for idx, o in enumerate(outs):
            seq = o.outputs[0]
            rows.append({
                "prompt_idx": idx,
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        gens[reg] = rows
        meta[reg] = {"part": "A_engram_L1_L14", "n_mod": st["n_mod"], "cats": eng_cats}
        print(f"[Exp DL-A] Gen {reg:26s} n_mod={st['n_mod']:2d} tok={sum(len(r['gen_ids']) for r in rows)}", flush=True)

    # Part B: H200 Deep-mHC 5-layer & context-length bisection!
    part_b_specs = [
        ("h200_short_clean", "clean", fmt_short_nd, short_items),
        ("h200_short_mhc_L20_39", "mhc_zero_L20_39", fmt_short_nd, short_items),
        ("h200_14k_clean", "clean", fmt_long, long_items),
        ("h200_14k_mhc_L20_24", "mhc_zero_L20_24", fmt_long, long_items),
        ("h200_14k_mhc_L25_29", "mhc_zero_L25_29", fmt_long, long_items),
        ("h200_14k_mhc_L30_34", "mhc_zero_L30_34", fmt_long, long_items),
        ("h200_14k_mhc_L35_39", "mhc_zero_L35_39", fmt_long, long_items),
    ]
    for reg, mode, prompts_in, items_in in part_b_specs:
        st = llm.collective_rpc("dl_set", args=(mode,))[0]
        outs = llm.generate(prompts_in, sp_gen, use_tqdm=False)
        rows = []
        nh, nt, sh = 0, 0, 0
        snip0 = ""
        for idx, (it, o) in enumerate(zip(items_in, outs)):
            seq = o.outputs[0]
            txt = seq.text
            if idx == 0:
                snip0 = txt[:140].replace("\n", " ")
            for nd in it["needles"]:
                nt += 1
                if nd["code"] in txt:
                    nh += 1
            if str(it["expected_sum"]) in txt:
                sh += 1
            rows.append({
                "prompt_idx": it["prompt_idx"],
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        gens[reg] = rows
        meta[reg] = {
            "part": "B_h200_mhc_bisect",
            "n_mod": st["n_mod"],
            "needle_hits": nh,
            "needle_total": nt,
            "sum_hits_of_12": sh,
            "sample_p0_snippet": snip0,
        }
        print(f"[Exp DL-B] Gen {reg:24s} n_mod={st['n_mod']:2d} needles={nh:2d}/{nt} sums={sh:2d}/12 | p0={snip0[:55]!r}", flush=True)

    llm.collective_rpc("dl_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for reg, rows in gens.items():
        m = dict(meta[reg])
        cats = m.pop("cats", None)
        stats, spans = _score_rows(llm, rows, sp_score, cats=cats)
        stats.update(m)
        summary[reg] = stats
        spans_by_regime[reg] = spans
        extra = f" cats={stats.get('by_category_regret')}" if "by_category_regret" in stats else f" needles={stats.get('needle_hits')}/48"
        print(f"[Exp DL] Sco {reg:26s} reg={stats['mean_regret']:.5f} wgap={stats['mean_wgap_full']:.5f}{extra}", flush=True)

    out_obj = {
        "experiment": "suite120_exp_dl_engram_L1_L14_and_h200_mhc_bisect",
        "gpu": "4x H200 NVL",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DL] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
