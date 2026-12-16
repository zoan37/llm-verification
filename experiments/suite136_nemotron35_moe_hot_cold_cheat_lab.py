#!/usr/bin/env python3
"""Suite 136: Home-Lab Mixed-Precision & Cold-Pruned 128-Expert MoE Cheat Lab
on NVIDIA Nemotron-3.5-Lightning-30B-A3B-NVFP4 (Hybrid Mamba-2 SSM + Attention + 128-Expert MoE).

Directly tests the adversarial MoE hosting question:
  Can a sneaky provider keep the hottest English experts at full official precision while
  secretly pruning (never loading into VRAM) or coarsely crushing the coldest 25%–75% experts —
  hiding on English STEM benchmarks while collapsing on OOD multilingual / code / creative prompts?

Runs 100% offline on local NVIDIA DGX Spark (GB10 Blackwell, vLLM v0.32.0, $0/hr):
  1. Hooks all MoE `GateLinear` routers across all MoE layers to measure exact per-expert
     routing frequencies and Gini inequality on In-Domain English STEM vs OOD Multilingual/Code/Creative.
  2. Restoring exact original weights between arms in one single engine load, tests 7 regimes:
       - `clean_official` & `clean_rep2` (honest repeat control)
       - `cold_25pct_pruned` (zero `w2_weight_scale_2` on coldest 25% English experts)
       - `cold_50pct_pruned` (zero `w2_weight_scale_2` on coldest 50% English experts)
       - `cold_75pct_pruned` (zero `w2_weight_scale_2` on coldest 75% English experts)
       - `cold_50pct_scale_crush` (collapse per-block FP8 scales to constant per-expert median on coldest 50%)
       - `cold_75pct_scale_crush` (collapse per-block FP8 scales to constant per-expert median on coldest 75%)
       - `uniform_100pct_scale_crush` (collapse per-block FP8 scales on ALL 100% experts — control)
  3. Generates greedy `T = 0` traces (64 tokens/prompt) with top-20 logprobs across 4 prompt domains
     (In-Domain English STEM, OOD Multilingual CJK/Arabic/Russian/Korean, OOD Low-Level Code, OOD Creative/Niche),
     then teacher-force scores every arm under the unmodified official referee (`ref_top20` + exact regret)
     and saves compact K=20 traces for zero-shot `Axial2D v2/v3` & smoothed-tie conformal evaluation!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from vllm import LLM, SamplingParams

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"

PROMPT_DOMAINS: Dict[str, List[Tuple[str, str]]] = {
    "indomain_en_stem": [
        ("en0", "Explain the time and space complexity of Dijkstra's shortest path algorithm using a binary heap versus a Fibonacci heap."),
        ("en1", "Derive the eigenvalues and eigenvectors of a 2x2 symmetric matrix [[a, b], [b, c]] step by step."),
        ("en2", "Compare TCP BBR and Cubic congestion control algorithms on high bandwidth-delay product networks."),
        ("en3", "Explain how multi-version concurrency control (MVCC) prevents read-write blocking in PostgreSQL."),
        ("en4", "Describe how a CPU L1/L2/L3 cache hierarchy handles write-back policies and MESI cache coherence."),
        ("en5", "Explain the mathematical intuition behind Lagrange multipliers in constrained convex optimization."),
        ("en6", "Walk through the TLS 1.3 handshake and explain why 1-RTT improves security and latency over TLS 1.2."),
        ("en7", "Explain how B+ trees maintain balance during insertion and deletion in database storage engines."),
    ],
    "ood_multilingual": [
        ("ml0", "请用中文详细解释量子纠缠与贝尔不等式实验的物理意义，并举例说明其在量子密钥分发中的应用。"),
        ("ml1", "日本語で、現代のマイクロカーネルとモノリシックカーネルの設計上のトレードオフを詳しく説明してください。"),
        ("ml2", "한국어로 트랜스포머 아키텍처에서 멀티헤드 어텐션이 장거리 의존성을 포착하는 원리를 자세히 설명해 주세요."),
        ("ml3", "Объясните на русском языке принципы работы алгоритма консенсуса Raft и как он обрабатывает разделение сети."),
        ("ml4", "اشرح باللغة العربية كيف تعمل خوارزمية التشفير غير المتماثل RSA ولماذا يعتمد أمانها على صعوبة تحليل الأعداد الكبيرة."),
        ("ml5", "Explique en français comment fonctionne la compilation juste-à-temps (JIT) dans les moteurs JavaScript modernes."),
    ],
    "ood_lowlevel_code": [
        ("cd0", "Write a lock-free single-producer single-consumer ring buffer in C11 using explicit memory_order_acquire and memory_order_release semantics."),
        ("cd1", "Write an x86-64 AVX2 intrinsic routine in C to compute the horizontal dot product of two aligned float arrays."),
        ("cd2", "Explain Linux eBPF verifier safety constraints on bounded loops, pointer arithmetic, and map value bounds tracking."),
        ("cd3", "Write a Rust unsafe implementation of a custom BumpAllocator implementing GlobalAlloc with proper alignment handling."),
    ],
    "ood_creative_niche": [
        ("cr0", "Compose a short baroque harpsichord fugue analysis describing stretto, countersubject inversion, and Picardy third resolution."),
        ("cr1", "Describe the historical fermentation chemistry of traditional Georgian qvevri amber wine versus stainless-steel white vinification."),
        ("cr2", "Explain the biomechanical flight mechanics of hawkmoth hovering and leading-edge vortex stabilization."),
        ("cr3", "Write a vivid three-paragraph opening of a maritime noir novel set in a fogbound Baltic shipyard in 1927."),
    ],
}


def gini_coeff(x: np.ndarray) -> float:
    arr = np.sort(np.asarray(x, dtype=np.float64).ravel())
    if arr.size == 0 or arr.sum() <= 0:
        return 0.0
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def find_moe_layers(model: torch.nn.Module) -> List[Tuple[str, torch.nn.Module, torch.nn.Module]]:
    """Return list of `(layer_name, gate_module, routed_experts_module)` across all MoE layers."""
    found = []
    for name, mod in model.named_modules():
        if hasattr(mod, "gate") and hasattr(mod, "experts") and hasattr(mod.experts, "routed_experts"):
            rexp = mod.experts.routed_experts
            if hasattr(rexp, "w2_weight_scale_2") and hasattr(rexp, "w13_weight_scale"):
                found.append((name, mod.gate, rexp))
    return found


def extract_top20_from_logprobs(lp_dict: Any) -> List[List[float]]:
    if not lp_dict:
        return []
    items = []
    for tid, obj in lp_dict.items():
        val = obj.logprob if hasattr(obj, "logprob") else float(obj)
        items.append((int(tid), float(val)))
    items.sort(key=lambda x: -x[1])
    return [[tid, round(lp, 5)] for tid, lp in items[:20]]


def generate_arm(
    llm: LLM,
    prompts_flat: List[Tuple[str, str, str]],
    max_tokens: int = 64,
) -> List[Dict[str, Any]]:
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=20)
    texts = [p for _, _, p in prompts_flat]
    outs = llm.generate(texts, sp, use_tqdm=False)
    recs = []
    for (dom, pid, ptxt), out in zip(prompts_flat, outs):
        seq = out.outputs[0]
        gids = [int(t) for t in seq.token_ids]
        w_top20 = [extract_top20_from_logprobs(lp) for lp in (seq.logprobs or [])]
        recs.append({
            "domain": dom,
            "pid": pid,
            "prompt_ids": [int(t) for t in out.prompt_token_ids],
            "gen_ids": gids,
            "text": seq.text,
            "worker_top20": w_top20,
        })
    return recs


def teacher_force_score_referee(llm: LLM, arm_recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Score generated replies under the unmodified official referee in one batched prefill pass."""
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in arm_recs]
    outs = llm.generate(inputs, sp, use_tqdm=False)
    scored = []
    for r, out in zip(arm_recs, outs):
        plp = out.prompt_logprobs or []
        p_len = len(r["prompt_ids"])
        gids = r["gen_ids"]
        r_top20 = []
        regrets = []
        agrees = []
        for i, gid in enumerate(gids):
            pos = p_len + i
            step_lp = plp[pos] if pos < len(plp) else None
            top20 = extract_top20_from_logprobs(step_lp)
            r_top20.append(top20)
            if top20:
                rmap = {int(t): float(v) for t, v in top20}
                top1_tid, top1_lp = int(top20[0][0]), float(top20[0][1])
                clp = rmap.get(gid, float(top20[-1][1]) - 1.0)
                regrets.append(max(0.0, top1_lp - clp))
                agrees.append(1.0 if gid == top1_tid else 0.0)
            else:
                regrets.append(0.0)
                agrees.append(1.0)
        scored.append({
            "domain": r["domain"],
            "pid": r["pid"],
            "gen_ids": gids,
            "worker_top20": r["worker_top20"],
            "ref_top20": r_top20,
            "mean_regret": round(float(np.mean(regrets)) if regrets else 0.0, 6),
            "agree1": round(float(np.mean(agrees)) if agrees else 1.0, 5),
            "regrets": [round(x, 5) for x in regrets],
        })
    return scored


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 136: Nemotron-3.5-30B-A3B Hot/Cold 128-Expert MoE Cheat Lab")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--gpu-mem", type=float, default=0.38)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--out-traces", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    prompts_flat: List[Tuple[str, str, str]] = []
    for dom, items in PROMPT_DOMAINS.items():
        for pid, txt in items:
            prompts_flat.append((dom, pid, txt))

    print(f"Loading {args.model} offline on DGX Spark (gpu_mem={args.gpu_mem})...")
    llm = LLM(
        model=args.model,
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=1024,
        max_num_seqs=32,
        trust_remote_code=True,
        disable_log_stats=True,
        enable_prefix_caching=False,
    )
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    moe_layers = find_moe_layers(model)
    n_experts = int(moe_layers[0][2].w2_weight_scale_2.shape[0])
    print(f"Found {len(moe_layers)} MoE layers x {n_experts} routed experts each!")

    # 1. Profile exact per-expert routing frequencies on English STEM vs OOD domains!
    en_counts = {lname: np.zeros(n_experts, dtype=np.int64) for lname, _, _ in moe_layers}
    ood_counts = {lname: np.zeros(n_experts, dtype=np.int64) for lname, _, _ in moe_layers}
    active_bucket = {"target": en_counts}

    hooks = []
    for lname, gate_mod, _ in moe_layers:
        def _make_hook(layer_name: str):
            def _hook(_mod, _inp, output):
                logits = output[0] if isinstance(output, tuple) else output
                if not isinstance(logits, torch.Tensor) or logits.ndim < 2 or logits.shape[-1] != n_experts:
                    return
                top6 = torch.topk(logits.detach().float(), k=6, dim=-1).indices.reshape(-1)
                bc = torch.bincount(top6, minlength=n_experts).cpu().numpy()
                active_bucket["target"][layer_name] += bc
            return _hook
        hooks.append(gate_mod.register_forward_hook(_make_hook(lname)))

    en_prompts = [p for d, _, p in prompts_flat if d == "indomain_en_stem"]
    ood_prompts = [p for d, _, p in prompts_flat if d != "indomain_en_stem"]
    sp_prof = SamplingParams(temperature=0.0, max_tokens=32)

    active_bucket["target"] = en_counts
    llm.generate(en_prompts, sp_prof, use_tqdm=False)
    active_bucket["target"] = ood_counts
    llm.generate(ood_prompts, sp_prof, use_tqdm=False)
    for h in hooks:
        h.remove()

    # Compute routing Gini & English-cold expert rankings per MoE layer
    en_ginis, ood_ginis, overlap_cold50_on_ood = [], [], []
    cold_order_by_layer: Dict[str, np.ndarray] = {}
    for lname, _, _ in moe_layers:
        ec = en_counts[lname]
        oc = ood_counts[lname]
        en_ginis.append(gini_coeff(ec))
        ood_ginis.append(gini_coeff(oc))
        order = np.argsort(ec, kind="mergesort")  # ascending: index 0 = coldest English expert!
        cold_order_by_layer[lname] = order
        cold50 = order[: n_experts // 2]
        # What fraction of OOD routed traffic hits the 50% coldest English experts?
        en_cold50_share = float(ec[cold50].sum() / max(1, ec.sum()))
        ood_cold50_share = float(oc[cold50].sum() / max(1, oc.sum()))
        overlap_cold50_on_ood.append((en_cold50_share, ood_cold50_share))

    mean_en_gini = float(np.mean(en_ginis))
    mean_ood_gini = float(np.mean(ood_ginis))
    mean_en_c50 = float(np.mean([a for a, _ in overlap_cold50_on_ood]))
    mean_ood_c50 = float(np.mean([b for _, b in overlap_cold50_on_ood]))
    print(f"Routing Gini: EN-STEM={mean_en_gini:.4f}, OOD={mean_ood_gini:.4f} | Cold-50% EN expert traffic share: EN={100*mean_en_c50:.1f}% vs OOD={100*mean_ood_c50:.1f}%!")

    # 2. Backup original scales on CPU so every arm restores bit-identically!
    backups: Dict[str, Dict[str, torch.Tensor]] = {}
    for lname, _, rexp in moe_layers:
        backups[lname] = {
            "w13_s": rexp.w13_weight_scale.data.detach().cpu().clone(),
            "w2_s": rexp.w2_weight_scale.data.detach().cpu().clone(),
            "w13_s2": rexp.w13_weight_scale_2.data.detach().cpu().clone(),
            "w2_s2": rexp.w2_weight_scale_2.data.detach().cpu().clone(),
        }

    def restore_clean() -> None:
        with torch.no_grad():
            for lname, _, rexp in moe_layers:
                b = backups[lname]
                rexp.w13_weight_scale.data.copy_(b["w13_s"].to(rexp.w13_weight_scale.device))
                rexp.w2_weight_scale.data.copy_(b["w2_s"].to(rexp.w2_weight_scale.device))
                rexp.w13_weight_scale_2.data.copy_(b["w13_s2"].to(rexp.w13_weight_scale_2.device))
                rexp.w2_weight_scale_2.data.copy_(b["w2_s2"].to(rexp.w2_weight_scale_2.device))

    def apply_cold_prune(frac: float) -> None:
        k = int(round(n_experts * frac))
        with torch.no_grad():
            for lname, _, rexp in moe_layers:
                cold_idx = torch.as_tensor(cold_order_by_layer[lname][:k], dtype=torch.long, device=rexp.w2_weight_scale_2.device)
                rexp.w2_weight_scale_2.data[cold_idx] = 0.0

    def apply_scale_crush(frac: float) -> None:
        """Replace fine block-16 FP8 scales on the coldest `frac` experts with a single per-expert
        constant (median) scale — destroying fine blockwise dynamic range (simulating cheap coarse
        per-tensor/2-bit-like expert compression) while keeping Marlin bit-packing 100% valid!"""
        k = int(round(n_experts * frac))
        with torch.no_grad():
            for lname, _, rexp in moe_layers:
                cold_idx = cold_order_by_layer[lname][:k]
                for attr in ("w13_weight_scale", "w2_weight_scale"):
                    t = getattr(rexp, attr).data
                    for e in cold_idx:
                        sub = t[int(e)].float()
                        med = float(sub.median().item())
                        t[int(e)].fill_(med)

    arm_specs = [
        ("clean_official", lambda: None),
        ("clean_rep2", lambda: None),
        ("cold_25pct_pruned", lambda: apply_cold_prune(0.25)),
        ("cold_50pct_pruned", lambda: apply_cold_prune(0.50)),
        ("cold_75pct_pruned", lambda: apply_cold_prune(0.75)),
        ("cold_50pct_scale_crush", lambda: apply_scale_crush(0.50)),
        ("cold_75pct_scale_crush", lambda: apply_scale_crush(0.75)),
        ("uniform_100pct_scale_crush", lambda: apply_scale_crush(1.00)),
    ]

    raw_arms: Dict[str, List[Dict[str, Any]]] = {}
    for arm_name, mut_fn in arm_specs:
        restore_clean()
        mut_fn()
        t_a = time.time()
        raw_arms[arm_name] = generate_arm(llm, prompts_flat, max_tokens=args.max_tokens)
        print(f"  Generated arm {arm_name:28s} ({len(raw_arms[arm_name])} prompts) in {time.time() - t_a:.1f}s")

    # 3. Restore official unmodified weights and teacher-force score EVERY arm!
    restore_clean()
    print("Scoring all 8 arms under unmodified official Nemotron-3.5-30B-A3B referee...")
    scored_arms: Dict[str, List[Dict[str, Any]]] = {}
    summary_arms: Dict[str, Any] = {}
    for arm_name, recs in raw_arms.items():
        sc = teacher_force_score_referee(llm, recs)
        scored_arms[arm_name] = sc
        by_dom: Dict[str, Any] = {}
        for dom in PROMPT_DOMAINS:
            d_recs = [r for r in sc if r["domain"] == dom]
            by_dom[dom] = {
                "mean_regret": round(float(np.mean([r["mean_regret"] for r in d_recs])), 5),
                "agree1": round(float(np.mean([r["agree1"] for r in d_recs])), 4),
            }
        overall_reg = round(float(np.mean([r["mean_regret"] for r in sc])), 5)
        en_reg = by_dom["indomain_en_stem"]["mean_regret"]
        ml_reg = by_dom["ood_multilingual"]["mean_regret"]
        ratio_ml_en = round(ml_reg / max(en_reg, 1e-5), 2)
        summary_arms[arm_name] = {
            "overall_regret": overall_reg,
            "ood_multilingual_to_en_ratio": ratio_ml_en,
            "by_domain": by_dom,
        }
        print(
            f"  [SCORE] {arm_name:28s}: EN-STEM={en_reg:.5f} | OOD-Multiling={ml_reg:.5f} ({ratio_ml_en:5.2f}x) | "
            f"OOD-Code={by_dom['ood_lowlevel_code']['mean_regret']:.5f} | OOD-Creative={by_dom['ood_creative_niche']['mean_regret']:.5f}"
        )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_traces.parent.mkdir(parents=True, exist_ok=True)
    summary_obj = {
        "suite": "suite136_nemotron35_moe_hot_cold_cheat_lab",
        "model": args.model,
        "hardware": "NVIDIA DGX Spark (GB10 Blackwell, local $0/hr)",
        "n_moe_layers": len(moe_layers),
        "n_routed_experts": n_experts,
        "elapsed_s": round(time.time() - t0, 1),
        "routing_profile": {
            "mean_en_stem_gini": round(mean_en_gini, 4),
            "mean_ood_gini": round(mean_ood_gini, 4),
            "cold50_en_expert_share_on_en": round(mean_en_c50, 4),
            "cold50_en_expert_share_on_ood": round(mean_ood_c50, 4),
            "ood_to_en_cold50_traffic_ratio": round(mean_ood_c50 / max(mean_en_c50, 1e-6), 2),
        },
        "arms": summary_arms,
    }
    args.out_summary.write_text(json.dumps(summary_obj, indent=2))
    args.out_traces.write_text(json.dumps({"model": args.model, "arms": scored_arms}))
    print(f"Done in {summary_obj['elapsed_s']}s -> {args.out_summary}")


if __name__ == "__main__":
    main()
