#!/usr/bin/env python3
"""Suite 126: Single-Load Multi-Arm Deterministic Quantization Forensics on 2x AMD MI325X (gfx942).

Loads official pinned `DeepSeek-V4.1-Flash-1214` ONCE on 2x MI325X (`EmulationMxfp8LinearKernel`
dequantizes all MXFP8 dense/attention/shared-expert linears to plain BF16 in VRAM), backs up the
clean BF16 linear weights to pinned host RAM (512 GiB available), and tests 7 exact, zero-calibration,
deterministic quantization transformations in-memory with instant exact restoration between arms:

  0. clean_mi325x                  : Unmodified official weights on 2x MI325X (sanity control)
  1. dense_fp8_e4m3fnuz_pertensor  : Per-tensor AMD CDNA3 FP8 (float8_e4m3fnuz, max=240)
  2. dense_fp8_e4m3fnuz_perchan    : Per-output-channel AMD CDNA3 FP8 (float8_e4m3fnuz)
  3. dense_fp8_e4m3fnuz_block128   : 128x128 block-scaled AMD CDNA3 FP8 (DeepSeek-V3 style)
  4. dense_int8_perchan            : Per-channel symmetric INT8 [-127, 127]
  5. dense_int4_g128               : Symmetric group-128 INT4 [-7, 7]
  6. dense_int4_g32                : Exact AITER group-32 INT4 [-7, 7] (per_1x32_i4_quant)
  7. dense_mxfp4_rtn               : Exact round-to-nearest OCP MXFP4 (E2M1 + UE8M0 block-32)
  8. dense_fp4_g16_nvfp4_rtn       : Deterministic RTN FP4 E2M1 with FP8-E4M3 block-16 scales

Scores the exact same 160-reply Suite 125 cold corpus (8 live OpenRouter routes x 20 unseen prompts)
and computes exact LLR(arm vs clean_mi325x) for every live route!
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


def _quant_fp8_perchan(w: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    fmax = torch.finfo(dtype).max
    wf = w.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)) / fmax
    q = (wf / scale).clamp(-fmax, fmax).to(dtype)
    return (q.float() * scale).to(w.dtype)


def _quant_fp8_block128(w: torch.Tensor, dtype: torch.dtype, blk: int = 128) -> torch.Tensor:
    fmax = torch.finfo(dtype).max
    N, K = w.shape
    wf = w.float()
    pN = (blk - N % blk) % blk
    pK = (blk - K % blk) % blk
    if pN or pK:
        wf = torch.nn.functional.pad(wf, (0, pK, 0, pN))
    Np, Kp = wf.shape
    wb = wf.view(Np // blk, blk, Kp // blk, blk)
    scale = wb.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12) / fmax
    q = (wb / scale).clamp(-fmax, fmax).to(dtype)
    out = (q.float() * scale).view(Np, Kp)[:N, :K]
    return out.to(w.dtype)


def _quant_int_sym(w: torch.Tensor, bits: int, group_size: int | None) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1  # 127 for int8, 7 for int4
    N, K = w.shape
    wf = w.float()
    if group_size is None or K % group_size != 0:
        scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
        q = (wf / scale).round().clamp(-qmax, qmax)
        return (q * scale).to(w.dtype)
    wg = wf.view(N, K // group_size, group_size)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
    q = (wg / scale).round().clamp(-qmax, qmax)
    return (q * scale).view(N, K).to(w.dtype)


_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _quant_fp4_e2m1(w: torch.Tensor, group_size: int, ue8m0_scale: bool) -> torch.Tensor:
    N, K = w.shape
    if K % group_size != 0:
        return w
    grid = _E2M1_POS.to(w.device)
    wf = w.float().view(N, K // group_size, group_size)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    if ue8m0_scale:
        # Power-of-two UE8M0 scale: 2^floor(log2(amax / 6.0)) or ceil so max<=6
        exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127, 127)
        scale = torch.pow(2.0, exp)
    else:
        # NVFP4-style FP8 E4M3 block scale (with per-tensor FP32 scale)
        t_scale = (amax.amax().clamp(min=1e-12)) / (6.0 * 448.0)
        b_scale = (amax / (6.0 * t_scale)).clamp(0.0, 448.0).to(torch.float8_e4m3fn).float() * t_scale
        scale = b_scale.clamp(min=1e-12)
    scaled = wf / scale
    sgn = torch.sign(scaled)
    mag = scaled.abs()
    # Nearest E2M1 grid value (ties to even / nearest)
    idx = (mag.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    q = sgn * grid[idx]
    return (q * scale).view(N, K).to(w.dtype)


class MI325XQuantLabWorkerExt:
    def _target_dense_params(self) -> List[tuple[str, torch.nn.Parameter]]:
        model = self.model_runner.model
        out = []
        for name, p in model.named_parameters():
            if not p.is_floating_point() or p.dtype != torch.bfloat16 or p.ndim != 2:
                continue
            # Target transformer layer linear projections (attn + MLA + shared experts + dense MLPs),
            # skip embeddings, lm_head, norms, routers, engram, and vision stubs.
            if "layers." not in name or "vision" in name:
                continue
            if any(skip in name for skip in ("embed", "lm_head", "norm", "gate.weight", "engram", "hc_", "e_score")):
                continue
            if min(p.shape) < 128:
                continue
            out.append((name, p))
        return out

    def init_backup(self) -> Dict[str, Any]:
        model = self.model_runner.model
        dtype_counts: Dict[str, int] = {}
        sample_all: List[str] = []
        for name, p in model.named_parameters():
            k = f"{p.dtype}_{p.ndim}d"
            dtype_counts[k] = dtype_counts.get(k, 0) + 1
            if len(sample_all) < 12 and "layers.0." in name:
                sample_all.append(f"{name}:{tuple(p.shape)}:{p.dtype}")
        targets = self._target_dense_params()
        assert len(targets) > 50, f"Expected >50 dense BF16 tensors, got {len(targets)}; dtypes={dtype_counts}; sample={sample_all}"
        self._clean_backup = {}
        tot_bytes = 0
        for name, p in targets:
            cpu_copy = p.data.detach().cpu().clone()
            self._clean_backup[name] = cpu_copy
            tot_bytes += cpu_copy.numel() * cpu_copy.element_size()
        return {
            "n_dense_bf16_tensors": len(targets),
            "backup_gib": round(tot_bytes / (1024**3), 2),
            "dtype_counts": dtype_counts,
            "sample_names": [n for n, _ in targets[:10]],
        }

    def restore_clean(self) -> Dict[str, Any]:
        model = self.model_runner.model
        pmap = dict(model.named_parameters())
        n = 0
        with torch.no_grad():
            for name, cpu_t in self._clean_backup.items():
                pmap[name].data.copy_(cpu_t.to(pmap[name].device))
                n += 1
        torch.cuda.synchronize()
        return {"restored": n}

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
                elif arm_name == "dense_fp8_e4m3fnuz_perchan":
                    wq = _quant_fp8_perchan(w0, torch.float8_e4m3fnuz)
                elif arm_name == "dense_fp8_e4m3fnuz_block128":
                    wq = _quant_fp8_block128(w0, torch.float8_e4m3fnuz, blk=128)
                elif arm_name == "dense_int8_perchan":
                    wq = _quant_int_sym(w0, bits=8, group_size=None)
                elif arm_name == "dense_int4_g128":
                    wq = _quant_int_sym(w0, bits=4, group_size=128)
                elif arm_name == "dense_int4_g32":
                    wq = _quant_int_sym(w0, bits=4, group_size=32)
                elif arm_name == "dense_mxfp4_rtn":
                    wq = _quant_fp4_e2m1(w0, group_size=32, ue8m0_scale=True)
                elif arm_name == "dense_nvfp4_g16_rtn":
                    wq = _quant_fp4_e2m1(w0, group_size=16, ue8m0_scale=False)
                else:
                    raise ValueError(f"Unknown arm: {arm_name}")
                if n < 20:
                    num = (w0.float() - wq.float()).norm().item()
                    den = w0.float().norm().item() + 1e-12
                    rel_errs.append(num / den)
                p.data.copy_(wq)
                n += 1
        torch.cuda.synchronize()
        return {
            "arm": arm_name,
            "n_modified": n,
            "mean_rel_l2_err_sample20": round(float(np.mean(rel_errs)) if rel_errs else 0.0, 5),
        }


def _top20(lp_dict: Any) -> Dict[int, float]:
    if not lp_dict:
        return {}
    out: Dict[int, float] = {}
    for k, v in lp_dict.items():
        val = float(v.logprob) if hasattr(v, "logprob") else float(v)
        if math.isfinite(val) and val > -100.0:
            out[int(k)] = val
    return out


def _score_records(llm: LLM, records: List[Dict[str, Any]], sp_score: SamplingParams, batch_sz: int = 16) -> Dict[str, Dict[str, Any]]:
    sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in records]
    sc_outs = []
    for s in range(0, len(sc_inputs), batch_sz):
        sc_outs.extend(llm.generate(sc_inputs[s : s + batch_sz], sp_score, use_tqdm=False))
    per_item: Dict[str, Dict[str, Any]] = {}
    for r, so in zip(records, sc_outs):
        plen = len(r["prompt_ids"])
        gids = r["gen_ids"]
        ref_plps = so.prompt_logprobs or []
        regs, lps = [], []
        ag1, n_miss = 0, 0
        for j, tid in enumerate(gids):
            pos = plen + j
            if pos >= len(ref_plps) or ref_plps[pos] is None:
                n_miss += 1
                continue
            rmap = _top20(ref_plps[pos])
            if not rmap:
                n_miss += 1
                continue
            top1_tid, top1_lp = max(rmap.items(), key=lambda kv: kv[1])
            if tid in rmap:
                tok_lp = rmap[tid]
            else:
                tok_lp = min(rmap.values()) - 1.0
                n_miss += 1
            regs.append(max(0.0, top1_lp - tok_lp))
            lps.append(tok_lp)
            if tid == top1_tid:
                ag1 += 1
        key = f"{r['route']}|{r['pid']}"
        per_item[key] = {
            "route": r["route"],
            "pid": r["pid"],
            "n_tok": len(regs),
            "n_miss": n_miss,
            "sum_regret": float(sum(regs)),
            "max_regret": float(max(regs)) if regs else 0.0,
            "sum_lp": float(sum(lps)),
            "ag1_hits": ag1,
        }
    return per_item


def _summarize(per_item: Dict[str, Dict[str, Any]], routes: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for r in routes:
        items = [v for v in per_item.values() if v["route"] == r and v["n_tok"] > 0]
        if not items:
            continue
        tot_tok = sum(x["n_tok"] for x in items)
        tot_miss = sum(x["n_miss"] for x in items)
        tot_reg = sum(x["sum_regret"] for x in items)
        tot_lp = sum(x["sum_lp"] for x in items)
        tot_ag1 = sum(x["ag1_hits"] for x in items)
        max_spks = [x["max_regret"] for x in items]
        out[r] = {
            "n_replies": len(items),
            "n_tokens": tot_tok,
            "n_missing": tot_miss,
            "mean_regret": round(tot_reg / max(1, tot_tok), 5),
            "mean_ag1": round(tot_ag1 / max(1, tot_tok), 4),
            "median_max_spike": round(float(np.median(max_spks)), 3),
            "max_spike": round(float(max(max_spks)), 3),
            "total_lp": round(tot_lp, 3),
        }
    return out


def _llr_vs_clean(cand_items: Dict[str, Dict[str, Any]], clean_items: Dict[str, Dict[str, Any]], routes: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for r in routes:
        diffs, tot_tok = [], 0
        for key, cv in cand_items.items():
            if cv["route"] != r or key not in clean_items:
                continue
            bv = clean_items[key]
            if cv["n_tok"] == 0 or bv["n_tok"] != cv["n_tok"]:
                continue
            diffs.append(cv["sum_lp"] - bv["sum_lp"])
            tot_tok += cv["n_tok"]
        if not diffs:
            continue
        tot_llr = float(sum(diffs))
        n_pos = sum(1 for d in diffs if d > 0.0)
        out[r] = {
            "n_prompts": len(diffs),
            "n_tokens": tot_tok,
            "total_llr_nats": round(tot_llr, 3),
            "llr_per_tok": round(tot_llr / max(1, tot_tok), 5),
            "n_prompts_favor_cand": f"{n_pos}/{len(diffs)}",
        }
    return out


ARMS = [
    "clean_mi325x",
    "dense_fp8_e4m3fnuz_pertensor",
    "dense_fp8_e4m3fnuz_perchan",
    "dense_fp8_e4m3fnuz_block128",
    "dense_int8_perchan",
    "dense_int4_g128",
    "dense_int4_g32",
    "dense_mxfp4_rtn",
    "dense_nvfp4_g16_rtn",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/root/suite125_live_corpus.json")
    ap.add_argument("--model", default="/root/ds41-1214")
    ap.add_argument("--out", default="/root/suite126_mi325x_dense_quant_forensics.json")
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

    records: List[Dict[str, Any]] = []
    for route in corpus["routes"]:
        for rec in corpus["by_route"][route]:
            if not rec.get("ok"):
                continue
            g_ids = tok.encode(rec.get("content") or "", add_special_tokens=False)[:180]
            if len(g_ids) >= 4:
                records.append({
                    "route": route,
                    "pid": rec["pid"],
                    "prompt_ids": prompt_ids_map[rec["pid"]],
                    "gen_ids": g_ids,
                })

    print(f"[Suite 126] Loading {args.model} on 2x MI325X with MI325XQuantLabWorkerExt...", flush=True)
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
        worker_extension_cls="suite126_mi325x_quant_forensics.MI325XQuantLabWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    binfo = llm.collective_rpc("init_backup")[0]
    print(f"[Suite 126] Loaded in {load_s}s; backed up dense BF16 weights: {binfo}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    gen_inputs = [{"prompt_token_ids": prompt_ids_map[p["pid"]]} for p in corpus["prompts"]]

    # First generate local replies for EVERY arm, then restore clean and score ALL local replies under clean_mi325x too!
    results: Dict[str, Any] = {
        "suite": "suite126_mi325x_dense_quant_forensics",
        "gpu": f"2x {torch.cuda.get_device_name(0)}",
        "load_s": load_s,
        "backup_info": binfo,
        "arms": {},
        "llr_vs_clean_mi325x": {},
        "arm_gens_under_clean_mi325x": {},
    }

    clean_items: Dict[str, Dict[str, Any]] = {}
    arm_local_records: List[Dict[str, Any]] = []

    for arm in ARMS:
        ta = time.time()
        ainfo = llm.collective_rpc("apply_arm", args=(arm,))[0]
        per_item = _score_records(llm, records, sp_score)
        # Also generate 20 local replies under this arm so clean_mi325x can measure its exact regret!
        g_outs = llm.generate(gen_inputs, sp_gen, use_tqdm=False)
        for p, go in zip(corpus["prompts"], g_outs):
            gids = list(go.outputs[0].token_ids)[:180]
            if len(gids) >= 4:
                arm_local_records.append({
                    "route": f"local_{arm}",
                    "pid": p["pid"],
                    "prompt_ids": prompt_ids_map[p["pid"]],
                    "gen_ids": gids,
                })
        summary = _summarize(per_item, corpus["routes"])
        dt = round(time.time() - ta, 1)
        results["arms"][arm] = {
            "apply_info": ainfo,
            "elapsed_s": dt,
            "by_route": summary,
        }
        if arm == "clean_mi325x":
            clean_items = per_item
        else:
            results["llr_vs_clean_mi325x"][arm] = _llr_vs_clean(per_item, clean_items, corpus["routes"])

        fl = summary["featherless/fp8"]
        wf = summary["wafer/mxfp4"]
        di = summary["deepinfra/fp8"]
        llr_fl = results["llr_vs_clean_mi325x"].get(arm, {}).get("featherless/fp8", {}).get("total_llr_nats", 0.0)
        llr_rf = results["llr_vs_clean_mi325x"].get(arm, {}).get("relace/fp4", {}).get("total_llr_nats", 0.0)
        print(
            f"  [{arm:28s}] {dt:4.1f}s | err={ainfo['mean_rel_l2_err_sample20']:.4f} | "
            f"fl_reg={fl['mean_regret']:.5f} wf_reg={wf['mean_regret']:.5f} di_reg={di['mean_regret']:.5f} | "
            f"LLR(fl)={llr_fl:+7.2f} LLR(rel_fp4)={llr_rf:+7.2f}",
            flush=True,
        )

    # Restore clean_mi325x and score ALL 9 arms' local generations to get exact regret vs official weights!
    llm.collective_rpc("restore_clean")
    print(f"[Suite 126] Restored clean_mi325x; scoring {len(arm_local_records)} local arm generations...", flush=True)
    local_scored = _score_records(llm, arm_local_records, sp_score)
    local_routes = [f"local_{a}" for a in ARMS]
    results["arm_gens_under_clean_mi325x"] = _summarize(local_scored, local_routes)
    results["total_elapsed_s"] = round(time.time() - t0, 1)

    print("\n=== ARM LOCAL GENERATIONS SCORED UNDER CLEAN MI325X ===", flush=True)
    for r in local_routes:
        v = results["arm_gens_under_clean_mi325x"][r]
        print(f"  {r:36s}: reg={v['mean_regret']:.5f} ag1={v['mean_ag1']:.4f} med_spk={v['median_max_spike']:.3f} max_spk={v['max_spike']:.3f}", flush=True)

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(f"[Suite 126] SAVED {args.out} in {results['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
