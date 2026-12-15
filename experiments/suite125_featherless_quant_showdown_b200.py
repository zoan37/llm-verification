#!/usr/bin/env python3
"""Suite 125: Competing-Referee LLR & Quantization Attribution Showdown on 2x NVIDIA B200 (SM100).

Runs each referee in its own clean Python process (`--mode run_pass`) so vLLM releases 100% of GPU
VRAM cleanly between passes, then merges all passes (`--mode merge`) into a unified LLR & regret report:
  1. `real_nvfp4_fp8kv`:      Real W4A4 NVFP4 (`LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4`, kv=fp8_ds_mla)
  2. `official_fp8kv`:        Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` (kv=fp8_ds_mla, hardened)
  3. `official_nvfp4kv`:      Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` (kv=nvfp4_ds_mla, 4-bit KV)
  4. `mi325x_mxfp4_int4_sim`: Official weights + simulated AMD MI325X load-time MXFP4->INT4 block requantization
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


# Exact FP4 E2M1 nibble values (index 0..15)
_E2M1_VALS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _build_mxfp4_int4_byte_lut() -> List[int]:
    """Simulate symmetric INT4 quantization on a block whose max magnitude is 6.0 (most common full-range
    MXFP4 block: INT4 step = 6/7 = 0.8571 -> 0.5 snaps to 0.8571 -> nearest E2M1 = 1.0; all other levels
    experience uniform-vs-nonuniform grid mismatch). Exact byte-level LUT applied to packed uint8 nibbles."""
    # For M=6.0: grid = {0, 0.857, 1.714, 2.571, 3.429, 4.286, 5.143, 6.0}
    # Quantizing E2M1 {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} -> INT4 -> nearest E2M1:
    #   0.0 -> 0.0 -> 0 (code 0)
    #   0.5 -> 0.857 -> 1.0 (code 2)
    #   1.0 -> 0.857 -> 1.0 (code 2)
    #   1.5 -> 1.714 -> 1.5 (code 3)
    #   2.0 -> 1.714 -> 1.5 (code 3)
    #   3.0 -> 2.571 or 3.429 -> 3.0 (code 5)
    #   4.0 -> 4.286 -> 4.0 (code 6)
    #   6.0 -> 6.0 -> 6.0 (code 7)
    nib_lut = [
        0, 2, 2, 3, 3, 5, 6, 7,
        8, 10, 10, 11, 11, 13, 14, 15,
    ]
    return [(nib_lut[(b >> 4) & 0xF] << 4) | nib_lut[b & 0xF] for b in range(256)]


class MI325XSimWorkerExt:
    def apply_mxfp4_int4_sim(self) -> Dict[str, Any]:
        model = self.model_runner.model
        lut_cpu = torch.tensor(_build_mxfp4_int4_byte_lut(), dtype=torch.uint8)
        n_tensors = 0
        with torch.no_grad():
            for name, p in model.named_parameters():
                if (name.endswith("w13_weight") or name.endswith("w2_weight")) and p.dtype == torch.uint8:
                    lut = lut_cpu.to(p.device)
                    p.data.copy_(lut[p.data.long()])
                    n_tensors += 1
        return {"n_mxfp4_tensors_requantized": n_tensors}


def _top20(lp_dict: Any) -> Dict[int, float]:
    if not lp_dict:
        return {}
    out: Dict[int, float] = {}
    for k, v in lp_dict.items():
        val = float(v.logprob) if hasattr(v, "logprob") else float(v)
        if math.isfinite(val) and val > -100.0:
            out[int(k)] = val
    return out


def _lcp_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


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
        regs: List[float] = []
        lps: List[float] = []
        ag1 = 0
        n_miss = 0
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
            "mean_regret": float(np.mean(regs)) if regs else 0.0,
            "max_regret": float(max(regs)) if regs else 0.0,
            "sum_lp": float(sum(lps)),
            "ag1_hits": ag1,
        }
    return per_item


def _summarize_ref(per_item: Dict[str, Dict[str, Any]], routes: List[str]) -> Dict[str, Any]:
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
            "median_max_spike": round(float(np.median(max_spks)) if max_spks else 0.0, 3),
            "max_spike": round(float(max(max_spks)) if max_spks else 0.0, 3),
            "total_lp": round(tot_lp, 3),
        }
    return out


def _compute_llr(cand_items: Dict[str, Dict[str, Any]], base_items: Dict[str, Dict[str, Any]], routes: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for r in routes:
        diffs = []
        tot_tok = 0
        for key, cv in cand_items.items():
            if cv["route"] != r or key not in base_items:
                continue
            bv = base_items[key]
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
            "pct_prompts_favor_cand": round(100.0 * n_pos / max(1, len(diffs)), 1),
            "n_prompts_favor_cand": f"{n_pos}/{len(diffs)}",
        }
    return out


def run_pass(args: argparse.Namespace) -> None:
    t0 = time.time()
    corpus = json.loads(Path(args.corpus).read_text())
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    prompts_list = corpus["prompts"]
    prompt_ids_map: Dict[str, List[int]] = {}
    for p in prompts_list:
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
            if len(g_ids) < 4:
                continue
            records.append({
                "route": route,
                "pid": rec["pid"],
                "content": rec.get("content") or "",
                "prompt_ids": prompt_ids_map[rec["pid"]],
                "gen_ids": g_ids,
            })

    # Include any extra local-generated replies from prior passes so official_fp8kv scores them too!
    extra_routes: List[str] = []
    for ef in args.extra_gens or []:
        ep = Path(ef)
        if ep.is_file():
            ed = json.loads(ep.read_text())
            lname = ed["local_route_name"]
            extra_routes.append(lname)
            for pid, txt in ed["local_generations"].items():
                g_ids = tok.encode(txt or "", add_special_tokens=False)[:180]
                if len(g_ids) >= 4:
                    records.append({
                        "route": lname,
                        "pid": pid,
                        "content": txt,
                        "prompt_ids": prompt_ids_map[pid],
                        "gen_ids": g_ids,
                    })

    kwargs: Dict[str, Any] = dict(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_cache_dtype=args.kv_dtype,
        max_model_len=4096,
        max_num_seqs=16,
        gpu_memory_utilization=0.90,
        kernel_config={"enable_flashinfer_autotune": False},
    )
    if args.mi325x_sim:
        kwargs["worker_extension_cls"] = "suite125_featherless_quant_showdown_b200.MI325XSimWorkerExt"

    print(f"[{args.pass_name}] Loading {args.model} (kv={args.kv_dtype}, mi325x_sim={args.mi325x_sim})...", flush=True)
    llm = LLM(**kwargs)
    load_s = round(time.time() - t0, 1)
    extra_info: Dict[str, Any] = {}
    if args.mi325x_sim:
        extra_info = llm.collective_rpc("apply_mxfp4_int4_sim")[0]
        print(f"[{args.pass_name}] Applied MI325X MXFP4->INT4 sim: {extra_info}", flush=True)
    print(f"[{args.pass_name}] Loaded in {load_s}s; generating 20 local replies...", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    gen_inputs = [{"prompt_token_ids": prompt_ids_map[p["pid"]]} for p in prompts_list]
    g_outs = llm.generate(gen_inputs, sp_gen, use_tqdm=False)

    local_route_name = f"local_{args.pass_name}"
    local_gens: Dict[str, str] = {}
    for p, go in zip(prompts_list, g_outs):
        txt = go.outputs[0].text
        gids = list(go.outputs[0].token_ids)[:180]
        local_gens[p["pid"]] = txt
        if len(gids) >= 4:
            records.append({
                "route": local_route_name,
                "pid": p["pid"],
                "content": txt,
                "prompt_ids": prompt_ids_map[p["pid"]],
                "gen_ids": gids,
            })

    print(f"[{args.pass_name}] Scoring {len(records)} replies...", flush=True)
    per_item = _score_records(llm, records, sp_score)
    all_routes = corpus["routes"] + extra_routes + [local_route_name]
    out_obj = {
        "pass_name": args.pass_name,
        "local_route_name": local_route_name,
        "model": args.model,
        "kv_cache_dtype": args.kv_dtype,
        "mi325x_sim": args.mi325x_sim,
        "extra_info": extra_info,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "by_route": _summarize_ref(per_item, all_routes),
        "per_item": per_item,
        "local_generations": local_gens,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"[{args.pass_name}] DONE in {out_obj['elapsed_s']}s!", flush=True)
    for r, v in out_obj["by_route"].items():
        print(f"  {r:26s}: reg={v['mean_regret']:.5f} ag1={v['mean_ag1']:.4f} med_spk={v['median_max_spike']:.3f} max_spk={v['max_spike']:.3f}", flush=True)


def merge_passes(args: argparse.Namespace) -> None:
    corpus = json.loads(Path(args.corpus).read_text())
    loaded = [json.loads(Path(p).read_text()) for p in args.passes]
    by_name = {x["pass_name"]: x for x in loaded}
    base = by_name["official_fp8kv"]

    out: Dict[str, Any] = {
        "suite": "suite125_featherless_quant_showdown_b200",
        "gpu": "2x NVIDIA B200 (SM100)",
        "n_prompts": len(corpus["prompts"]),
        "live_routes": corpus["routes"],
        "referees": {},
        "llr_vs_official_fp8kv": {},
        "local_vs_live_mean_char_lcp": {},
    }
    for x in loaded:
        pn = x["pass_name"]
        out["referees"][pn] = {
            "model": x["model"],
            "kv_cache_dtype": x["kv_cache_dtype"],
            "mi325x_sim": x["mi325x_sim"],
            "extra_info": x.get("extra_info"),
            "load_s": x["load_s"],
            "by_route": x["by_route"],
        }
        if pn != "official_fp8kv":
            out["llr_vs_official_fp8kv"][f"{pn}_vs_official_fp8kv"] = _compute_llr(
                x["per_item"], base["per_item"], corpus["routes"] + [x["local_route_name"]]
            )
        # LCP of local generation vs every live route
        loc_map = x["local_generations"]
        lcp_row = {}
        for r in corpus["routes"]:
            vals = [_lcp_chars(loc_map[rec["pid"]], rec["content"]) for rec in corpus["by_route"][r] if rec.get("ok") and rec["pid"] in loc_map]
            lcp_row[r] = round(float(np.mean(vals)) if vals else 0.0, 1)
        out["local_vs_live_mean_char_lcp"][x["local_route_name"]] = lcp_row

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"=== MERGED SUITE 125 REPORT -> {args.out} ===")
    for pn, rv in out["referees"].items():
        print(f"\n--- Referee: {pn} ---")
        for r, v in rv["by_route"].items():
            print(f"  {r:28s}: reg={v['mean_regret']:.5f} ag1={v['mean_ag1']:.4f} med_spk={v['median_max_spike']:.3f} max_spk={v['max_spike']:.3f}")
    for k, tab in out["llr_vs_official_fp8kv"].items():
        print(f"\n--- LLR: {k} (>0 favors candidate, <0 favors official_fp8kv) ---")
        for r, v in tab.items():
            print(f"  {r:28s}: LLR={v['total_llr_nats']:+8.2f} nats ({v['llr_per_tok']:+.5f}/tok) favor_cand={v['n_prompts_favor_cand']}")
    print("\n--- Local vs Live Mean Char LCP ---")
    print(json.dumps(out["local_vs_live_mean_char_lcp"], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run_pass", "merge"], required=True)
    ap.add_argument("--corpus", default="/workspace/suite125_live_corpus.json")
    ap.add_argument("--tokenizer", default="/workspace/ds41-1214")
    ap.add_argument("--pass-name", default="")
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--kv-dtype", default="fp8_ds_mla")
    ap.add_argument("--mi325x-sim", action="store_true")
    ap.add_argument("--extra-gens", nargs="*", default=[])
    ap.add_argument("--passes", nargs="*", default=[])
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "run_pass":
        run_pass(args)
    else:
        merge_passes(args)


if __name__ == "__main__":
    main()
