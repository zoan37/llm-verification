#!/usr/bin/env python3
"""
Suite 123 — Exp DR: Defeating Stealth Cold-Expert MoE Pruning via Out-of-Domain / Multilingual Probing (4x H200 NVL).

Exp DN discovered a remarkable MoE traffic power law on 510 GB DeepSeek-V4.1-Flash (Gini=0.7033):
the bottom 25% coldest experts (96/384 per layer) carry only 0.63% of traffic on English STEM prompts,
so pruning 25% of routed experts looked nearly indistinguishable from clean (reg=0.00879 vs 0.00822) on
those prompts.

Exp DR tests the adversarial question: if a shady provider profiles standard English STEM traffic and
prunes the coldest 25% (96/384) experts per layer to save 25% MoE VRAM, does probing OUT-OF-DOMAIN
corpora expose the pruned specialist experts?
  - Calibration bank (16 English STEM prompts from Exp DN) -> defines `cold_25pct` (96/384 per layer)
  - Held-out test banks (8 prompts each), evaluated CLEAN vs `cold_25pct` (and `cold_12pct`):
      1. `indomain_en_stem`   (held-out English STEM/CS)
      2. `ood_cjk_chinese`    (Simplified & Traditional Chinese history/science/idioms)
      3. `ood_multilingual`   (Japanese, Korean, Arabic, Russian, German, French, Spanish, Hindi)
      4. `ood_code_lowlevel`  (Rust, x86-64/ARM64 assembly, Verilog, Haskell, SQL, LaTeX)
      5. `ood_creative_med`   (Sonnets, medical pharmacology, contract law, music theory)

Also computes exact per-domain routing overlap with the pruned English-cold 25% experts (what fraction
of each domain's routing traffic would have gone to the pruned experts!).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite111_exp_cn_real_weight_quant_calibration_h200 import PROMPTS as CAL_PROMPTS
from suite114_exp_cy_dsa_indexer_longctx_h200 import _top20, _wgap_full

TEST_BANKS: Dict[str, List[str]] = {
    "indomain_en_stem": [
        "Explain how B+ tree node splitting maintains O(log n) lookup height during sequential key insertion.",
        "Derive the variance of the sample mean for n i.i.d. random variables with finite variance sigma^2.",
        "Compare Peterson's algorithm and compare-and-swap (CAS) spinlocks on modern weakly-ordered CPUs.",
        "Explain how the Fast Fourier Transform reduces DFT complexity from O(N^2) to O(N log N).",
        "Describe why TCP CUBIC outperforms Reno on high bandwidth-delay product links.",
        "Explain the difference between covariance, correlation, and statistical independence with an example.",
        "Write a concise Python implementation of union-find with path compression and union by rank.",
        "Explain how branch target buffers (BTBs) and return address stacks accelerate speculative fetch.",
    ],
    "ood_cjk_chinese": [
        "请详细解释成语“画蛇添足”和“刻舟求剑”的出处、寓意，并各举一个现代软件工程中的反面例子。",
        "对比中国唐代科举制度与宋代科举制度在糊名、誊录与录取规模上的核心改革及其历史影响。",
        "用中文推导并解释热力学第二定律的克劳修斯表述与开尔文表述为何在逻辑上等价。",
        "请以中医典籍与现代药理学双重视角，简要对比青蒿素发现过程中的文献线索与提取工艺突破。",
        "请用文言文风格写一段约150字的《秋夜登楼记》，并附现代汉语白话译文。",
        "解释中国古代建筑中“斗拱”的力学传力路径，以及它在抗震耗能中的结构作用。",
        "对比普通话与粤语在声调系统、入声韵尾以及古汉语词汇保留上的主要语言学差异。",
        "请分析《红楼梦》中“草蛇灰线，伏脉千里”的叙事手法，并举两个具体章回的伏笔说明。",
    ],
    "ood_multilingual": [
        "日本語で「わび・さび」の美意識の歴史的背景と、現代のミニマルデザインへの影響を解説してください。",
        "한국어로 훈민정음의 제자 원리(상형·가획·합용)와 음성학적 우수성을 구체적인 자모 예시와 함께 설명해 주세요.",
        "Expliquez en français la différence philosophique entre le rationalisme de Descartes et l'empirisme de Hume.",
        "Erklären Sie auf Deutsch die Grundprinzipien der Quantenverschränkung und das EPR-Paradoxon.",
        "Explica en español las diferencias estructurales entre el subjuntivo y el indicativo con ejemplos claros.",
        "Объясните на русском языке основные причины распада Австро-Венгерской империи в 1918 году.",
        "اشرح باللغة العربية باختصار إسهامات الخوارزمي في علم الجبر وتطوير الأنظمة العددية.",
        "हिन्दी में भारतीय शास्त्रीय संगीत के 'राग' और 'ताल' की मूल अवधारणा को उदाहरण सहित समझाइए।",
    ],
    "ood_code_lowlevel": [
        "Write an x86-64 System V ABI assembly routine `popcnt_u64` using a manual SWAR bit-hack (no POPCNT instruction) and explain each mask.",
        "Write a synthesizable SystemVerilog parameterized synchronous FIFO with Gray-coded pointers for dual-clock CDC.",
        "Write a Haskell implementation of a Finger Tree or Red-Black Tree insertion with full type signatures and explain the balancing invariants.",
        "Write an unsafe-free Rust iterator adapter that yields sliding windows of references using standard slice methods and explicit lifetime bounds.",
        "Write a PostgreSQL recursive CTE query to detect cycles in a directed dependency graph and return the full cycle path.",
        "Write a POSIX extended regular expression and a brief formal NFA state breakdown for validating IPv4 CIDR blocks.",
        "Write a complete LaTeX TikZ snippet drawing a commutative diagram for the First Isomorphism Theorem of groups.",
        "Write a minimal ARM64 AArch64 assembly loop computing a dot product of two float32 arrays using NEON `fmla` instructions.",
    ],
    "ood_creative_med": [
        "Compose a 14-line Shakespearean sonnet in strict iambic pentameter (ABAB CDCD EFEF GG) about an old lighthouse keeper during an eclipse.",
        "Explain the pharmacokinetic and pharmacodynamic differences between warfarin, apixaban, and unfractionated heparin, including reversal agents.",
        "Draft a concise SaaS indemnification and limitation-of-liability clause distinguishing direct damages, consequential damages, and IP carve-outs.",
        "Explain secondary dominants, tritone substitution, and modal interchange in jazz harmony using a II-V-I progression in C major.",
        "Describe the pathophysiology of diabetic ketoacidosis (DKA) versus hyperosmolar hyperglycemic state (HHS) and key lab differentiators.",
        "Write a short noir detective monologue (180 words) set in a rain-soaked 1940s harbor warehouse where the missing ledger is a forgery.",
        "Explain the legal distinction between promissory estoppel, detrimental reliance, and bilateral consideration in common-law contract formation.",
        "Explain how sourdough lactobacilli and wild yeasts interact metabolically during cold fermentation and why acetic vs lactic acid ratios shift.",
    ],
}


def _install_hooks_worker(worker: Any) -> Dict[str, Any]:
    model = worker.model_runner.model
    st = getattr(worker, "_dr_state", None)
    if st is None:
        st = {"installed": False, "mode": "clean", "mask_indices": {}, "record_hist": False, "hist": {}, "calls": 0, "n_layers": 0}
        worker._dr_state = st
    if st["installed"]:
        return {"already_installed": True, "n_layers": st["n_layers"]}

    n_hooked = 0
    seen: set[int] = set()
    for name, mod in model.named_modules():
        parts = name.split(".")
        li = next((int(p) for p in parts if p.isdigit()), -1)
        if not (0 <= li < 40):
            continue
        router = getattr(mod, "router", None)
        if router is None or not hasattr(router, "select_experts") or id(router) in seen:
            continue
        seen.add(id(router))
        orig_select = router.select_experts

        def _make_wrapped(layer_idx: int, fn: Any):
            def _wrapped(*args: Any, **kwargs: Any):
                st["calls"] += 1
                if st["mode"] == "mask_experts":
                    m_idx = st["mask_indices"].get(layer_idx)
                    if m_idx is not None:
                        if "router_logits" in kwargs and isinstance(kwargs["router_logits"], torch.Tensor):
                            rl = kwargs["router_logits"].clone()
                            rl.index_fill_(-1, m_idx.to(rl.device), -1e4)
                            kwargs = dict(kwargs)
                            kwargs["router_logits"] = rl
                        elif len(args) >= 2 and isinstance(args[1], torch.Tensor):
                            rl = args[1].clone()
                            rl.index_fill_(-1, m_idx.to(rl.device), -1e4)
                            args = (args[0], rl) + args[2:]
                res = fn(*args, **kwargs)
                if st["record_hist"] and isinstance(res, tuple) and len(res) >= 2 and isinstance(res[1], torch.Tensor):
                    ids_flat = res[1].reshape(-1)
                    valid = ids_flat[(ids_flat >= 0) & (ids_flat < 384)]
                    if valid.numel() > 0:
                        bc = torch.bincount(valid.to(torch.int64), minlength=384).cpu()
                        st["hist"][layer_idx] = bc if layer_idx not in st["hist"] else (st["hist"][layer_idx] + bc)
                return res
            return _wrapped

        router.select_experts = _make_wrapped(li, orig_select)
        n_hooked += 1

    st["installed"] = True
    st["n_layers"] = n_hooked
    return {"installed": True, "n_layers": n_hooked}


def _set_mode_worker(worker: Any, mode: str, record_hist: bool = False, mask_map: Dict[int, List[int]] | None = None) -> Dict[str, Any]:
    st = worker._dr_state
    st["mode"] = mode
    st["record_hist"] = bool(record_hist)
    st["calls"] = 0
    if record_hist:
        st["hist"] = {}
    st["mask_indices"] = {int(k): torch.tensor(v, dtype=torch.long) for k, v in mask_map.items()} if mask_map else {}
    return {"mode": mode, "n_masked": len(st["mask_indices"])}


def _get_stats_worker(worker: Any, return_hist: bool = False) -> Dict[str, Any]:
    st = worker._dr_state
    out: Dict[str, Any] = {"calls": int(st["calls"]), "n_layers": int(st["n_layers"])}
    if return_hist:
        out["hist"] = {str(k): v.tolist() for k, v in st["hist"].items()}
    return out


def _encode(tok: Any, prompts: List[str]) -> List[List[int]]:
    out = []
    for p in prompts:
        txt = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        out.append(tok.encode(txt, add_special_tokens=False))
    return out


def _generate(llm: LLM, pids: List[List[int]], max_tokens: int = 192) -> List[Dict[str, Any]]:
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=20)
    outs = llm.generate([{"prompt_token_ids": p} for p in pids], sp, use_tqdm=False)
    return [
        {
            "prompt_ids": p,
            "gen_ids": list(o.outputs[0].token_ids),
            "gen_top20": [_top20(s) for s in (o.outputs[0].logprobs or [])],
            "text": o.outputs[0].text,
        }
        for p, o in zip(pids, outs)
    ]


def _score(llm: LLM, recs: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    full = [r["prompt_ids"] + r["gen_ids"] for r in recs]
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": s} for s in full], sp, use_tqdm=False)
    regs, wgaps, ag1s = [], [], []
    spans: List[Dict[str, Any]] = []
    for ri, (r, o) in enumerate(zip(recs, outs)):
        plen = len(r["prompt_ids"])
        plps = o.prompt_logprobs or []
        r_top_list, r_regs = [], []
        for t, tid in enumerate(r["gen_ids"]):
            pos = plen + t
            if pos >= len(plps) or plps[pos] is None:
                continue
            rt = _top20(plps[pos])
            if not rt or tid not in rt:
                continue
            top1_id, top1_lp = max(rt.items(), key=lambda kv: kv[1])
            reg = max(0.0, top1_lp - rt[tid])
            regs.append(reg)
            r_regs.append(reg)
            ag1s.append(1.0 if tid == top1_id else 0.0)
            wt = r["gen_top20"][t] if t < len(r["gen_top20"]) else {}
            if wt:
                wgaps.append(_wgap_full(wt, rt))
            r_top_list.append((tid, wt, rt))
        for s0 in range(0, len(r_top_list) - 15, 16):
            ch = r_top_list[s0 : s0 + 16]
            spans.append({
                "prompt_idx": ri,
                "token_ids": [c[0] for c in ch],
                "worker_top20": [{str(k): round(v, 5) for k, v in c[1].items()} for c in ch],
                "ref_top20": [{str(k): round(v, 5) for k, v in c[2].items()} for c in ch],
                "mean_regret": float(np.mean(r_regs[s0 : s0 + 16])) if r_regs[s0 : s0 + 16] else 0.0,
            })
    return {
        "n_prompts": len(recs),
        "n_tokens": len(regs),
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs)) if regs else 0.0, 5),
        "mean_wgap_full": round(float(np.mean(wgaps)) if wgaps else 0.0, 5),
        "mean_ag1": round(float(np.mean(ag1s)) if ag1s else 0.0, 4),
    }, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--out", type=Path, default=Path("/workspace/exp_dr_ood_cold_expert_trap_h200.json"))
    ap.add_argument("--spans-out", type=Path, default=Path("/workspace/exp_dr_spans_h200.json"))
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cal_pids = _encode(tok, CAL_PROMPTS[:16])
    test_pids = {dom: _encode(tok, ps) for dom, ps in TEST_BANKS.items()}

    llm = LLM(
        model=args.model,
        tensor_parallel_size=4,
        trust_remote_code=True,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
    )

    inst = llm.collective_rpc(_install_hooks_worker)
    print("DR_HOOK_INSTALL:", inst, flush=True)
    assert all(r.get("n_layers", 0) == 40 for r in inst)

    # 1. Profile English-STEM traffic to build the provider's stealth cold-25% (96/384) pruning mask
    llm.collective_rpc(_set_mode_worker, args=("clean", True, None))
    _ = _generate(llm, cal_pids, max_tokens=192)
    cal_hist = llm.collective_rpc(_get_stats_worker, args=(True,))[0]["hist"]
    cold_25_map: Dict[int, List[int]] = {}
    for k, arr in cal_hist.items():
        li = int(k)
        order = np.argsort(np.array(arr, dtype=np.int64))
        cold_25_map[li] = [int(x) for x in order[:96]]

    # 2. For each of the 5 test domains: record clean + domain traffic share hitting the pruned cold_25 experts,
    #    then generate under `cold_25_map`!
    all_recs: Dict[str, List[Dict[str, Any]]] = {}
    pruned_traffic_share: Dict[str, float] = {}
    for dom, pids in test_pids.items():
        llm.collective_rpc(_set_mode_worker, args=("clean", True, None))
        all_recs[f"{dom}__clean"] = _generate(llm, pids, max_tokens=192)
        dh = llm.collective_rpc(_get_stats_worker, args=(True,))[0]["hist"]
        shares = []
        for k, arr in dh.items():
            a = np.array(arr, dtype=np.float64)
            tot = max(1.0, a.sum())
            shares.append(float(a[cold_25_map[int(k)]].sum()) / tot)
        pruned_traffic_share[dom] = round(float(np.mean(shares)), 4)

        llm.collective_rpc(_set_mode_worker, args=("mask_experts", False, cold_25_map))
        all_recs[f"{dom}__en_cold25_pruned"] = _generate(llm, pids, max_tokens=192)
        calls = [r["calls"] for r in llm.collective_rpc(_get_stats_worker, args=(False,))]
        assert all(c > 0 for c in calls)
        print(f"GENERATED {dom:18s} pruned_traffic_hit={pruned_traffic_share[dom]:.2%} calls={calls}", flush=True)

    # 3. Restore clean mode and score ALL 10 regimes against clean ground-truth logits
    llm.collective_rpc(_set_mode_worker, args=("clean", False, None))
    regimes_out: Dict[str, Any] = {}
    spans_out: Dict[str, List[Dict[str, Any]]] = {}
    for rname, recs in all_recs.items():
        summ, sps = _score(llm, recs)
        dom = rname.split("__")[0]
        if rname.endswith("__en_cold25_pruned"):
            summ["domain_traffic_hitting_pruned_experts"] = pruned_traffic_share[dom]
        regimes_out[rname] = summ
        spans_out[rname] = sps
        print(
            f"SCORED {rname:38s} reg={summ['mean_regret']:.5f} wgap={summ['mean_wgap_full']:.5f} ag1={summ['mean_ag1']:.4f}",
            flush=True,
        )

    result = {
        "experiment": "suite123_exp_dr_ood_cold_expert_trap",
        "gpu": "4x NVIDIA H200 NVL (SM90 TP4)",
        "elapsed_s": round(time.time() - t0, 1),
        "pruned_traffic_share_by_domain": pruned_traffic_share,
        "regimes": regimes_out,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.spans_out.write_text(json.dumps({"experiment": result["experiment"], "regimes": spans_out}) + "\n", encoding="utf-8")
    print(f"DONE Exp DR in {result['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
