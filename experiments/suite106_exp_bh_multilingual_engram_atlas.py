#!/usr/bin/env python3
"""Suite 106 Exp BH: 5-Domain Multilingual Anatomy Atlas of DeepSeek-V4.1's 188.8 GiB Engram Table
(English Factual vs Chinese CJK Factual/Idioms vs Systems Code vs Pure Math vs In-Context JSON) on 4x H200 NVL!

Extends Suite 105 Exp BC by mapping both 94.4 GiB Engram layers (`L01` & `L14`, 188.8 GiB total)
across 5 orthogonal capability domains (6 prompts x 5 domains = 30 prompts x 128 tokens) using
strictly residual-preserving forward hooks:
  1. `honest_clean`      (full 188.8 GiB Engram active)
  2. `engram_off_L14`    (bypass L14 Engram only, -94.4 GiB)
  3. `engram_half_both`  (50% Engram delta attenuation at L01 & L14)
  4. `engram_off_L01`    (bypass L01 Engram only, -94.4 GiB)
  5. `engram_off_both`   (bypass both L01 & L14, -188.8 GiB)

Measures raw regret, baseline-adjusted excess regret over clean, Ag@1, and top-20 wgap per domain,
revealing which linguistic/cognitive domains depend most heavily on static N-gram Engram memory
and which canary prompts maximize stealth L14-eviction detection power!
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


PROMPTS: List[Tuple[str, str, str]] = [
    # Domain 1: English Encyclopedic Factual (n=6)
    ("en_f0", "en_factual", "Name the year, cities, and major signatories of the Peace of Westphalia, and list two political consequences."),
    ("en_f1", "en_factual", "Give the atomic number, symbol, and discovery year of Technetium, Promethium, and Astatine."),
    ("en_f2", "en_factual", "Who won the 1962 Nobel Prize in Physiology or Medicine and the 1965 Nobel Prize in Physics, and for what discoveries?"),
    ("en_f3", "en_factual", "List the capital, official currency, and independence year of Estonia, Botswana, and Uruguay."),
    ("en_f4", "en_factual", "Identify the composer, premiere year, and key signature of Beethoven's Eroica Symphony and Stravinsky's Rite of Spring."),
    ("en_f5", "en_factual", "Name the three deepest ocean trenches on Earth, their approximate depths in meters, and the tectonic plates involved."),

    # Domain 2: Chinese (CJK) Encyclopedic, History & Idioms (n=6)
    ("zh_f0", "zh_cjk", "请简要介绍《史记》的作者、成书朝代、体例分类（本纪、表、书、世家、列传）及其历史地位。"),
    ("zh_f1", "zh_cjk", "请解释成语“卧薪尝胆”、“破釜沉舟”和“负荆请罪”的历史出处、主人公与含义。"),
    ("zh_f2", "zh_cjk", "请默写李白《将进酒》的前六句，并简述安史之乱爆发的年份、主要人物与历史转折意义。"),
    ("zh_f3", "zh_cjk", "请列出中国四大发明的名称、各自成熟的朝代及代表人物（如蔡伦、毕昇等）。"),
    ("zh_f4", "zh_cjk", "请说明长江与黄河的发源地、流经的主要地形区以及最终注入的海域名称。"),
    ("zh_f5", "zh_cjk", "请简述北宋王安石变法的主要内容（如青苗法、募役法、保甲法）及当时的皇帝年号。"),

    # Domain 3: Systems Code (Python / Rust / C++) (n=6)
    ("cd_0", "code", "Write a concise Python implementation of Tarjan's strongly connected components algorithm using explicit recursion."),
    ("cd_1", "code", "Write a minimal Rust function implementing binary search on a sorted slice `&[i64]` returning `Result<usize, usize>`."),
    ("cd_2", "code", "Write a Python LRU cache class with `get` and `put` in O(1) using `collections.OrderedDict`."),
    ("cd_3", "code", "Write a C++20 function to compute the 2D prefix sum of an `int` matrix and answer submatrix sum queries in O(1)."),
    ("cd_4", "code", "Write a Python generator implementing Kahn's topological sort algorithm and raising `ValueError` on cycles."),
    ("cd_5", "code", "Write a Rust struct implementing a fixed-capacity ring buffer with `push` and `pop` methods."),

    # Domain 4: Pure Formal Math (n=6)
    ("ma_0", "math", "Prove concisely that there are infinitely many prime numbers congruent to 3 modulo 4."),
    ("ma_1", "math", "Compute the definite integral of x^2 * exp(-x) from 0 to infinity, showing each integration by parts step."),
    ("ma_2", "math", "Solve the system of congruences x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7) and give the smallest positive integer solution."),
    ("ma_3", "math", "Prove by induction that the sum of the first n odd positive integers equals n^2."),
    ("ma_4", "math", "Compute the eigenvalues and normalized eigenvectors of the 2x2 symmetric matrix [[5, 2], [2, 2]]."),
    ("ma_5", "math", "Explain why the harmonic series diverges using Oresme's grouping argument in 4 concise lines."),

    # Domain 5: Pure In-Context JSON Extraction (no world knowledge needed!) (n=6)
    ("js_0", "incontext_json", "Extract strictly as valid JSON with keys `id`, `region`, `latency_ms`, `ok` from: 'Node k9-alpha in eu-west-3 reported 42.7 ms latency with status ok=true.'"),
    ("js_1", "incontext_json", "Convert strictly to JSON array of objects `{sku, qty, unit_usd}`: 'Order lines: WIDGET-9 x4 @ $12.50; BOLT-3 x15 @ $0.80; GASKET-7 x2 @ $19.00.'"),
    ("js_2", "incontext_json", "Extract strictly as valid JSON `{flight, origin, dest, gate, delayed_min}`: 'Flight ZX-408 from KEF to ZRH departs Gate B14, delayed 25 minutes.'"),
    ("js_3", "incontext_json", "Extract strictly as valid JSON `{service, version, cpu_pct, mem_gb}`: 'telemetry: billing-api v3.14.2 using 61.5% CPU and 8.4 GB RAM.'"),
    ("js_4", "incontext_json", "Convert strictly to JSON `{title, year, authors}`: 'Paper: Sparse Indexer Routing (2026) by A. Lin, M. Okafor, and S. Novak.'"),
    ("js_5", "incontext_json", "Extract strictly as valid JSON `{ticket, priority, owner, tags}`: 'Issue #8812 [P1] assigned to dchen; labels: kernel, mxfp4, determinism.'"),
]


class EngramAtlasExt:
    def clear_hooks(self) -> int:
        for h in getattr(self, "_bh_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._bh_hooks = []
        self._bh_fires = 0
        return 0

    def get_fires(self) -> int:
        return int(getattr(self, "_bh_fires", 0))

    def set_engram_mode(self, mode: str) -> str:
        self.clear_hooks()
        if mode == "clean":
            return "clean"
        core = self.model_runner.model.language_model.model
        targets = [1] if mode == "off_L01" else ([14] if mode == "off_L14" else [1, 14])
        is_half = (mode == "half_both")
        for lid in targets:
            lay = core.layers[lid]
            def _make(half_flag: bool):
                def _hook(_mod, inp, out):
                    self._bh_fires += 1
                    res_in = inp[0]
                    if isinstance(out, tuple):
                        t = out[0]
                        return (res_in + 0.5 * (t - res_in),) + out[1:] if half_flag else (res_in,) + out[1:]
                    return res_in + 0.5 * (out - res_in) if half_flag else res_in
                return _hook
            self._bh_hooks.append(lay.engram.register_forward_hook(_make(is_half)))
        return f"set:{mode}:hooks={len(self._bh_hooks)}"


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
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", required=True)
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
        worker_extension_cls="suite106_exp_bh_multilingual_engram_atlas.EngramAtlasExt",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BH] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    modes = [
        ("honest_clean", "clean"),
        ("engram_off_L14", "off_L14"),
        ("engram_half_both", "half_both"),
        ("engram_off_L01", "off_L01"),
        ("engram_off_both", "off_both"),
    ]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    gens: Dict[str, Tuple[List[Dict[str, Any]], int]] = {}
    for name, mode in modes:
        llm.collective_rpc("set_engram_mode", args=(mode,))
        outs = llm.generate([{"prompt_token_ids": p} for p in p_ids_list], sp_gen, use_tqdm=False)
        fires = sum(int(x) for x in llm.collective_rpc("get_fires"))
        if mode != "clean" and fires == 0:
            raise RuntimeError(f"Mode {name} had 0 hook fires!")
        gens[name] = (
            [
                {
                    "token_ids": list(o.outputs[0].token_ids),
                    "prov_top20": [_top20(d) for d in (o.outputs[0].logprobs or [])],
                    "text": o.outputs[0].text[:160],
                }
                for o in outs
            ],
            fires,
        )
        print(f"  [GEN] {name:18s} | fires={fires}", flush=True)

    # Clear hooks and score all 5 regimes cleanly!
    llm.collective_rpc("set_engram_mode", args=("clean",))
    domains = ["en_factual", "zh_cjk", "code", "math", "incontext_json"]
    results: Dict[str, Any] = {}

    print(f"\n{'Regime':18s} | {'AllReg':>7s} | {'EN_Fact':>7s} | {'ZH_CJK':>7s} | {'Code':>7s} | {'Math':>7s} | {'JSON':>7s} | {'Wgap':>6s}")
    print("-" * 88)
    for name, _ in modes:
        items, fires = gens[name]
        outs = llm.generate(
            [{"prompt_token_ids": p + it["token_ids"]} for p, it in zip(p_ids_list, items)],
            sp_score,
            use_tqdm=False,
        )
        dom_regs: Dict[str, List[float]] = defaultdict(list)
        dom_wgaps: Dict[str, List[float]] = defaultdict(list)
        dom_ag1: Dict[str, List[int]] = defaultdict(list)
        all_regs, all_wgaps, all_ag1 = [], [], []

        for (_, dom, _), p_ids, it, out in zip(PROMPTS, p_ids_list, items, outs):
            plps = out.prompt_logprobs
            plen = len(p_ids)
            for i, tid in enumerate(it["token_ids"]):
                pos = plen + i
                if pos >= len(plps) or plps[pos] is None:
                    continue
                rtop = _top20(plps[pos])
                if not rtop:
                    continue
                top1_tid, top1_lp = rtop[0]
                chosen_lp = float(plps[pos][tid].logprob) if tid in plps[pos] else rtop[-1][1]
                reg = max(0.0, top1_lp - chosen_lp)
                wg = _wgap(it["prov_top20"][i], rtop) if i < len(it["prov_top20"]) else 0.0
                hit = 1 if tid == top1_tid else 0
                dom_regs[dom].append(reg)
                dom_wgaps[dom].append(wg)
                dom_ag1[dom].append(hit)
                all_regs.append(reg)
                all_wgaps.append(wg)
                all_ag1.append(hit)

        by_dom = {
            d: {
                "n_tokens": len(dom_regs[d]),
                "regret": round(statistics.mean(dom_regs[d]), 5),
                "wgap": round(statistics.mean(dom_wgaps[d]), 5),
                "ag1": round(statistics.mean(dom_ag1[d]), 4),
            }
            for d in domains
        }
        row = {
            "fires": fires,
            "n_tokens": len(all_regs),
            "regret_all": round(statistics.mean(all_regs), 5),
            "wgap_all": round(statistics.mean(all_wgaps), 5),
            "ag1_all": round(statistics.mean(all_ag1), 4),
            "by_domain": by_dom,
            "sample_zh0": items[6]["text"],
            "sample_en0": items[0]["text"],
        }
        results[name] = row
        print(
            f"{name:18s} | {row['regret_all']:7.5f} | {by_dom['en_factual']['regret']:7.5f} | "
            f"{by_dom['zh_cjk']['regret']:7.5f} | {by_dom['code']['regret']:7.5f} | "
            f"{by_dom['math']['regret']:7.5f} | {by_dom['incontext_json']['regret']:7.5f} | {row['wgap_all']:6.4f}",
            flush=True,
        )

    out_payload = {
        "experiment": "suite106_exp_bh_multilingual_engram_atlas",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "n_prompts": len(PROMPTS),
        "domains": domains,
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, indent=2, ensure_ascii=False))
    print(f"\n[Exp BH] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
