#!/usr/bin/env python3
"""Suite 127: AMD MI325X (gfx942) Determinism Audit, INT8->INT6->INT5->INT4 Staircase &
Zero-Shot Cross-Vendor Neural Verifier Trace Collection (K=20).

Single-load multi-arm run on 2x AMD Instinct MI325X (ROCm 10.0 + vLLM 0.34.0 + AITER):
  1. Measures exact repeat-determinism on 2x MI325X (2 identical passes on 20 prompts,
     enable_prefix_caching=False) to compare CDNA3 gfx942 against Blackwell SM100 (0.000000)
     and Hopper SM90 (0.0350 mean / 0.4124 max).
  2. Completes the 8-bit -> 6-bit -> 5-bit -> 4-bit dense quantization staircase
     (clean, fp8_e4m3fnuz_pertensor, int6_g32, int5_g32, int4_g32, nvfp4_g16_rtn).
  3. Collects full K=20 worker top-logprobs + clean MI325X referee top-logprobs on every arm
     so shipped pure-NumPy `Axial2D v2` (212 KiB) and `Axial2D v3` (394 KiB) can be evaluated
     zero-shot on genuine AMD MI325X ROCm traffic (zero AMD training data).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def _quant_fp8_pertensor(w: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    fmax = torch.finfo(dtype).max
    wf = w.float()
    scale = (wf.abs().amax().clamp(min=1e-12)) / fmax
    q = (wf / scale).clamp(-fmax, fmax).to(dtype)
    return (q.float() * scale).to(w.dtype)


def _quant_int_sym(w: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1  # 31 for int6, 15 for int5, 7 for int4
    N, K = w.shape
    wf = w.float()
    if K % group_size != 0:
        scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
        q = (wf / scale).round().clamp(-qmax, qmax)
        return (q * scale).to(w.dtype)
    wg = wf.view(N, K // group_size, group_size)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
    q = (wg / scale).round().clamp(-qmax, qmax)
    return (q * scale).view(N, K).to(w.dtype)


_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _quant_nvfp4_g16(w: torch.Tensor) -> torch.Tensor:
    N, K = w.shape
    if K % 16 != 0:
        return w
    grid = _E2M1_POS.to(w.device)
    wf = w.float().view(N, K // 16, 16)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    t_scale = (amax.amax().clamp(min=1e-12)) / (6.0 * 448.0)
    b_scale = (amax / (6.0 * t_scale)).clamp(0.0, 448.0).to(torch.float8_e4m3fn).float() * t_scale
    scale = b_scale.clamp(min=1e-12)
    scaled = wf / scale
    idx = (scaled.abs().unsqueeze(-1) - grid).abs().argmin(dim=-1)
    q = torch.sign(scaled) * grid[idx]
    return (q * scale).view(N, K).to(w.dtype)


class MI325XSuite127WorkerExt:
    def _target_dense_params(self) -> List[tuple[str, torch.nn.Parameter]]:
        model = self.model_runner.model
        out = []
        for name, p in model.named_parameters():
            if not p.is_floating_point() or p.dtype != torch.bfloat16 or p.ndim != 2:
                continue
            if "layers." not in name or "vision" in name:
                continue
            if any(skip in name for skip in ("embed", "lm_head", "norm", "gate.weight", "engram", "hc_", "e_score")):
                continue
            if min(p.shape) < 128:
                continue
            out.append((name, p))
        return out

    def init_backup(self) -> Dict[str, Any]:
        targets = self._target_dense_params()
        assert len(targets) > 50, f"Expected >50 dense BF16 tensors, got {len(targets)}"
        self._clean_backup = {}
        tot_bytes = 0
        for name, p in targets:
            cpu_copy = p.data.detach().cpu().clone()
            self._clean_backup[name] = cpu_copy
            tot_bytes += cpu_copy.numel() * cpu_copy.element_size()
        return {"n_dense_bf16_tensors": len(targets), "backup_gib": round(tot_bytes / (1024**3), 2)}

    def apply_arm(self, arm_name: str) -> Dict[str, Any]:
        model = self.model_runner.model
        pmap = dict(model.named_parameters())
        n = 0
        rel_errs = []
        with torch.no_grad():
            for name, cpu_t in self._clean_backup.items():
                p = pmap[name]
                w0 = cpu_t.to(p.device)
                if arm_name == "clean_mi325x":
                    wq = w0
                elif arm_name == "dense_fp8_e4m3fnuz_pertensor":
                    wq = _quant_fp8_pertensor(w0, torch.float8_e4m3fnuz)
                elif arm_name == "dense_int6_g32":
                    wq = _quant_int_sym(w0, bits=6, group_size=32)
                elif arm_name == "dense_int5_g32":
                    wq = _quant_int_sym(w0, bits=5, group_size=32)
                elif arm_name == "dense_int4_g32":
                    wq = _quant_int_sym(w0, bits=4, group_size=32)
                elif arm_name == "dense_nvfp4_g16_rtn":
                    wq = _quant_nvfp4_g16(w0)
                else:
                    raise ValueError(f"Unknown arm: {arm_name}")
                if n < 20:
                    rel_errs.append((w0.float() - wq.float()).norm().item() / (w0.float().norm().item() + 1e-12))
                p.data.copy_(wq)
                n += 1
        torch.cuda.synchronize()
        return {"arm": arm_name, "n_modified": n, "mean_rel_l2_err": round(float(np.mean(rel_errs)), 5)}


def _top20_sorted(lp_dict: Any) -> List[List[Any]]:
    if not lp_dict:
        return []
    items = []
    for k, v in lp_dict.items():
        val = float(v.logprob) if hasattr(v, "logprob") else float(v)
        if math.isfinite(val) and val > -100.0:
            items.append((int(k), round(val, 5)))
    items.sort(key=lambda kv: -kv[1])
    return [[tid, lp] for tid, lp in items[:20]]


def _score_live_records(llm: LLM, records: List[Dict[str, Any]], sp_score: SamplingParams) -> Dict[str, Any]:
    sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in records]
    sc_outs = []
    for s in range(0, len(sc_inputs), 16):
        sc_outs.extend(llm.generate(sc_inputs[s : s + 16], sp_score, use_tqdm=False))
    by_route: Dict[str, Dict[str, Any]] = {}
    for r, so in zip(records, sc_outs):
        plen = len(r["prompt_ids"])
        ref_plps = so.prompt_logprobs or []
        regs, lps = [], []
        ag1, n_miss = 0, 0
        for j, tid in enumerate(r["gen_ids"]):
            pos = plen + j
            rmap = {k: v for k, v in _top20_sorted(ref_plps[pos] if pos < len(ref_plps) else None)}
            if not rmap:
                n_miss += 1
                continue
            top1_tid, top1_lp = max(rmap.items(), key=lambda kv: kv[1])
            tok_lp = rmap[tid] if tid in rmap else min(rmap.values()) - 1.0
            if tid not in rmap:
                n_miss += 1
            regs.append(max(0.0, top1_lp - tok_lp))
            lps.append(tok_lp)
            if tid == top1_tid:
                ag1 += 1
        rt = by_route.setdefault(r["route"], {"tok": 0, "miss": 0, "reg": 0.0, "lp": 0.0, "ag1": 0, "max_spks": []})
        rt["tok"] += len(regs)
        rt["miss"] += n_miss
        rt["reg"] += sum(regs)
        rt["lp"] += sum(lps)
        rt["ag1"] += ag1
        rt["max_spks"].append(max(regs) if regs else 0.0)
    out = {}
    for route, rt in by_route.items():
        out[route] = {
            "n_tokens": rt["tok"],
            "n_missing": rt["miss"],
            "mean_regret": round(rt["reg"] / max(1, rt["tok"]), 5),
            "mean_ag1": round(rt["ag1"] / max(1, rt["tok"]), 4),
            "median_max_spike": round(float(np.median(rt["max_spks"])), 3),
            "total_lp": round(rt["lp"], 3),
        }
    return out


ARMS = [
    "clean_mi325x",
    "dense_fp8_e4m3fnuz_pertensor",
    "dense_int6_g32",
    "dense_int5_g32",
    "dense_int4_g32",
    "dense_nvfp4_g16_rtn",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/root/suite125_live_corpus.json")
    ap.add_argument("--model", default="/root/ds41-1214")
    ap.add_argument("--out-summary", default="/root/suite127_mi325x_summary.json")
    ap.add_argument("--out-traces", default="/root/suite127_mi325x_neural_traces.json")
    args = ap.parse_args()

    t0 = time.time()
    corpus = json.loads(Path(args.corpus).read_text())
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_ids_map: Dict[str, List[int]] = {}
    for p in corpus["prompts"]:
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": p["text"]}],
            tokenize=False,
            add_generation_prompt=True,
            thinking=False,
        )
        prompt_ids_map[p["pid"]] = tok.encode(p_str, add_special_tokens=False)

    live_records = []
    for route in corpus["routes"]:
        for rec in corpus["by_route"][route]:
            if rec.get("ok"):
                g_ids = tok.encode(rec.get("content") or "", add_special_tokens=False)[:180]
                if len(g_ids) >= 4:
                    live_records.append({
                        "route": route,
                        "pid": rec["pid"],
                        "prompt_ids": prompt_ids_map[rec["pid"]],
                        "gen_ids": g_ids,
                    })

    llm = LLM(
        model=args.model,
        tensor_parallel_size=2,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_cache_dtype="fp8_ds_mla",
        max_model_len=4096,
        max_num_seqs=16,
        gpu_memory_utilization=0.82,
        worker_extension_cls="suite127_mi325x_determinism_int654_and_neural.MI325XSuite127WorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    binfo = llm.collective_rpc("init_backup")[0]
    print(f"[Suite 127] Loaded in {load_s}s; backup={binfo}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    gen_inputs = [{"prompt_token_ids": prompt_ids_map[p["pid"]]} for p in corpus["prompts"]]

    # 1. Generate K=20 worker traces for all 6 arms (plus a 2nd clean repeat for honest cross-run control!)
    worker_traces: Dict[str, List[Dict[str, Any]]] = {}
    live_scored_extra: Dict[str, Any] = {}
    arm_meta: Dict[str, Any] = {}

    for arm in ARMS:
        ta = time.time()
        ainfo = llm.collective_rpc("apply_arm", args=(arm,))[0]
        arm_meta[arm] = ainfo
        g_outs = llm.generate(gen_inputs, sp_gen, use_tqdm=False)
        traces = []
        for p, go in zip(corpus["prompts"], g_outs):
            o = go.outputs[0]
            gids = list(o.token_ids)[:160]
            w_lps = [_top20_sorted(step_lp) for step_lp in (o.logprobs or [])[: len(gids)]]
            traces.append({
                "pid": p["pid"],
                "prompt_ids": prompt_ids_map[p["pid"]],
                "gen_ids": gids,
                "worker_top20": w_lps,
            })
        worker_traces[arm] = traces
        if arm in ("dense_int6_g32", "dense_int5_g32"):
            live_scored_extra[arm] = _score_live_records(llm, live_records, sp_score)
        print(f"  [gen {arm:28s}] {time.time()-ta:4.1f}s | err={ainfo['mean_rel_l2_err']:.4f} | n={len(traces)}", flush=True)

    # Also generate a second clean repeat (clean_mi325x_rep2) to measure repeat generation + scoring determinism!
    llm.collective_rpc("apply_arm", args=("clean_mi325x",))
    g_rep2 = llm.generate(gen_inputs, sp_gen, use_tqdm=False)
    rep2_traces = []
    exact_gen_matches = 0
    for p, go, orig in zip(corpus["prompts"], g_rep2, worker_traces["clean_mi325x"]):
        o = go.outputs[0]
        gids = list(o.token_ids)[:160]
        if gids == orig["gen_ids"]:
            exact_gen_matches += 1
        w_lps = [_top20_sorted(step_lp) for step_lp in (o.logprobs or [])[: len(gids)]]
        rep2_traces.append({
            "pid": p["pid"],
            "prompt_ids": prompt_ids_map[p["pid"]],
            "gen_ids": gids,
            "worker_top20": w_lps,
        })
    worker_traces["clean_mi325x_rep2"] = rep2_traces

    # 2. Score ALL arms' traces under clean_mi325x referee (with repeat-determinism pass on clean_mi325x!)
    all_trace_refs = []
    for arm, tlist in worker_traces.items():
        for tr in tlist:
            all_trace_refs.append((arm, tr))

    sc_inputs = [{"prompt_token_ids": tr["prompt_ids"] + tr["gen_ids"]} for _, tr in all_trace_refs]
    sc_outs = []
    for s in range(0, len(sc_inputs), 16):
        sc_outs.extend(llm.generate(sc_inputs[s : s + 16], sp_score, use_tqdm=False))

    # Repeat scoring pass on first 20 items (clean_mi325x) to measure exact MI325X repeat_mean_diff / repeat_max_diff!
    clean_inputs = sc_inputs[: len(corpus["prompts"])]
    sc_clean_rep = []
    for s in range(0, len(clean_inputs), 16):
        sc_clean_rep.extend(llm.generate(clean_inputs[s : s + 16], sp_score, use_tqdm=False))

    rep_diffs = []
    for (_, tr), so1, so2 in zip(all_trace_refs[: len(corpus["prompts"])], sc_outs[: len(corpus["prompts"])], sc_clean_rep):
        plen = len(tr["prompt_ids"])
        for j, tid in enumerate(tr["gen_ids"]):
            pos = plen + j
            m1 = {k: v for k, v in _top20_sorted(so1.prompt_logprobs[pos])}
            m2 = {k: v for k, v in _top20_sorted(so2.prompt_logprobs[pos])}
            for k in set(m1) & set(m2):
                rep_diffs.append(abs(m1[k] - m2[k]))

    determinism = {
        "exact_greedy_gen_matches": f"{exact_gen_matches}/{len(corpus['prompts'])}",
        "n_shared_top20_pairs": len(rep_diffs),
        "repeat_mean_diff": round(float(np.mean(rep_diffs)) if rep_diffs else 0.0, 6),
        "repeat_p99_diff": round(float(np.percentile(rep_diffs, 99)) if rep_diffs else 0.0, 6),
        "repeat_max_diff": round(float(np.max(rep_diffs)) if rep_diffs else 0.0, 6),
        "pct_exact_zero": round(100.0 * sum(1 for d in rep_diffs if d == 0.0) / max(1, len(rep_diffs)), 2),
    }
    print(f"[Suite 127] MI325X Repeat Determinism: {determinism}", flush=True)

    # Attach referee top-20 logprobs and compute per-arm regret/wgap stats
    arm_stats: Dict[str, Any] = {}
    for (arm, tr), so in zip(all_trace_refs, sc_outs):
        plen = len(tr["prompt_ids"])
        ref_plps = so.prompt_logprobs or []
        ref_top20 = []
        regs, wgaps = [], []
        ag1 = 0
        for j, tid in enumerate(tr["gen_ids"]):
            pos = plen + j
            r_list = _top20_sorted(ref_plps[pos] if pos < len(ref_plps) else None)
            ref_top20.append(r_list)
            rmap = {k: v for k, v in r_list}
            wmap = {k: v for k, v in (tr["worker_top20"][j] if j < len(tr["worker_top20"]) else [])}
            if rmap:
                top1_tid, top1_lp = max(rmap.items(), key=lambda kv: kv[1])
                tok_lp = rmap[tid] if tid in rmap else min(rmap.values()) - 1.0
                regs.append(max(0.0, top1_lp - tok_lp))
                if tid == top1_tid:
                    ag1 += 1
                if wmap:
                    w_tot = 0.0
                    w_sum = 0.0
                    for k, rlp in rmap.items():
                        p_k = math.exp(rlp)
                        wlp = wmap.get(k, min(wmap.values()) - 1.0)
                        w_tot += p_k * abs(rlp - wlp)
                        w_sum += p_k
                    wgaps.append(w_tot / max(w_sum, 1e-9))
        tr["ref_top20"] = ref_top20
        st = arm_stats.setdefault(arm, {"tok": 0, "reg": 0.0, "wgap": 0.0, "wgap_n": 0, "ag1": 0, "max_spks": []})
        st["tok"] += len(regs)
        st["reg"] += sum(regs)
        st["wgap"] += sum(wgaps)
        st["wgap_n"] += len(wgaps)
        st["ag1"] += ag1
        st["max_spks"].append(max(regs) if regs else 0.0)

    arm_summary = {}
    print("\n=== SUITE 127: MI325X STAIRCASE (REF = CLEAN MI325X) ===", flush=True)
    for arm, st in arm_stats.items():
        arm_summary[arm] = {
            "n_tokens": st["tok"],
            "mean_regret": round(st["reg"] / max(1, st["tok"]), 5),
            "mean_wgap": round(st["wgap"] / max(1, st["wgap_n"]), 5),
            "mean_ag1": round(st["ag1"] / max(1, st["tok"]), 4),
            "median_max_spike": round(float(np.median(st["max_spks"])), 3),
            "max_spike": round(float(max(st["max_spks"])), 3),
        }
        v = arm_summary[arm]
        print(
            f"  {arm:30s}: reg={v['mean_regret']:.5f} wgap={v['mean_wgap']:.5f} "
            f"ag1={v['mean_ag1']:.4f} med_spk={v['median_max_spike']:.3f}",
            flush=True,
        )

    summary = {
        "suite": "suite127_mi325x_determinism_int654_and_neural",
        "gpu": f"2x {torch.cuda.get_device_name(0)}",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "determinism": determinism,
        "arm_meta": arm_meta,
        "arm_summary": arm_summary,
        "live_scored_int6_int5": live_scored_extra,
    }
    Path(args.out_summary).write_text(json.dumps(summary, indent=2) + "\n")
    Path(args.out_traces).write_text(json.dumps({"arms": worker_traces}))
    print(f"[Suite 127] DONE in {summary['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
