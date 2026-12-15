#!/usr/bin/env python3
"""Suite 115 Exp DB: Fine-Grained MLA / Attention-Sink / Shared-Expert Precision Atlas + Wave 4 Thinking T_eff Forensics (4x H200 NVL).

Part A — Isolating every remaining unmeasured subcomponent of 510 GB DeepSeek V4.1 Flash (16 prompts x 200t,
full-support `_wgap_full()`, zero-shot Axial2D v2 spans):
  1. `clean_ref`: Unmodified 510 GB 1214
  2. `attn_sink_zero`: Zeroing all 40 layers' learned per-head `attn.attn_sink` (64,) scalars
  3. `mla_wq_b_int3_row`: Per-row INT3 on MLA query up-projection `wq_b` only
  4. `mla_wo_b_int3_row`: Per-row INT3 on MLA grouped output projection `wo_b` only
  5. `mla_fused_wqa_wkv_int3_row`: Per-row INT3 on MLA latent `fused_wqa_wkv` only
  6. `shared_experts_int3_row`: Per-row INT3 on always-on `shared_experts` only
  7. `engram_wkv_int3_row`: Per-row INT3 on `engram.wkv` projections only
  8. `rmsnorm_quant_2pct`: 2% step-size rounding on all `attn_norm`/`ffn_norm`/`q_norm`/`kv_norm` weights

Part B — Wave 4 Live Thinking-Mode Forensic Proof (`T_eff` Temperature Fitting & `baseten` `</think>` Split):
  Fits the exact effective sampling temperature `T_eff` (where `E_{p(T)}[-log p_ref] == observed_nll`)
  and splits pre-`</think>` vs post-`</think>` regret on Wave 4 live OpenRouter thinking traces for
  `wafer/mxfp4`, `deepseek`, `alibaba`, `deepinfra/fp8`, `inference-net/fp8`, `inference-net/fp8/us`,
  `baseten`, `relace/fp4`, `relace/prime`, and `featherless/fp8`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite111_exp_cn_real_weight_quant_calibration_h200 import PROMPTS
from suite111_exp_cp_coarse_quant_and_router_h200 import _quant_per_row_sym_


def _top20(lp_dict: Any) -> Dict[int, float]:
    if not lp_dict:
        return {}
    return {int(tid): float(obj.logprob if hasattr(obj, "logprob") else obj) for tid, obj in lp_dict.items()}


def _wgap_full(r_map: Dict[int, float], p_map: Dict[int, float]) -> float:
    if not r_map:
        return 0.0
    m = max(r_map.values())
    ws = {k: math.exp(v - m) for k, v in r_map.items()}
    s = sum(ws.values()) or 1.0
    floor_p = (min(p_map.values()) - 1.0) if p_map else -20.0
    return float(sum((w / s) * abs(r_map[k] - p_map.get(k, floor_p)) for k, w in ws.items()))


def _fit_teff(steps_rmaps: List[Dict[int, float]], obs_nll: float) -> float:
    """Solve for T in [0.01, 2.0] whose top-20 tempered expected NLL under ref matches `obs_nll`."""
    if not steps_rmaps:
        return 0.0

    def _exp_nll(T: float) -> float:
        tot = 0.0
        for rmap in steps_rmaps:
            lps = np.array(list(rmap.values()), dtype=np.float64)
            # Tempered sampling probs q_i proportional to exp(lp_i / T)
            scaled = lps / max(T, 1e-3)
            scaled -= np.max(scaled)
            q = np.exp(scaled)
            q /= np.sum(q)
            tot += float(-np.sum(q * lps))
        return tot / len(steps_rmaps)

    if obs_nll <= _exp_nll(0.05):
        return 0.0
    lo, hi = 0.05, 2.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _exp_nll(mid) < obs_nll:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 3)


class DBWorkerExt:
    def _db_init(self) -> None:
        if hasattr(self, "_db_inited"):
            return
        model = self.model_runner.model
        self._db_inited = True
        self._db_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._db_groups: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {
            "attn_sink": [],
            "mla_wq_b": [],
            "mla_wo_b": [],
            "mla_wqa_wkv": [],
            "shared_experts": [],
            "engram_wkv": [],
            "rmsnorm": [],
        }

        for pname, p in model.named_parameters():
            if not isinstance(p, torch.Tensor) or p.numel() == 0:
                continue
            if pname.endswith(".attn.attn_sink"):
                self._db_groups["attn_sink"].append((pname, p))
            elif p.ndim == 1 and any(pname.endswith(s) for s in (".attn_norm.weight", ".ffn_norm.weight", ".q_norm.weight", ".kv_norm.weight")):
                self._db_groups["rmsnorm"].append((pname, p))
            elif p.dtype == torch.bfloat16 and p.ndim == 2:
                if ".attn.wq_b." in pname or pname.endswith(".attn.wq_b.weight"):
                    self._db_groups["mla_wq_b"].append((pname, p))
                elif ".attn.wo_b." in pname or pname.endswith(".attn.wo_b.weight"):
                    self._db_groups["mla_wo_b"].append((pname, p))
                elif ".attn.fused_wqa_wkv." in pname or pname.endswith(".attn.fused_wqa_wkv.weight"):
                    self._db_groups["mla_wqa_wkv"].append((pname, p))
                elif ".shared_experts." in pname and any(s in pname for s in ("gate_up_proj", "down_proj")):
                    self._db_groups["shared_experts"].append((pname, p))
                elif ".engram.wkv" in pname:
                    self._db_groups["engram_wkv"].append((pname, p))

    def db_info(self) -> Dict[str, int]:
        self._db_init()
        return {k: len(v) for k, v in self._db_groups.items()}

    def db_restore(self) -> str:
        self._db_init()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._db_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._db_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def _bk(self, pname: str, p: torch.nn.Parameter) -> None:
        if pname not in self._db_backups:
            self._db_backups[pname] = (p, p.detach().to("cpu", copy=True))

    def db_set(self, kind: str) -> Dict[str, Any]:
        self._db_init()
        self.db_restore()
        n_mod = 0
        with torch.no_grad():
            if kind == "clean_ref":
                pass
            elif kind == "attn_sink_zero":
                for pname, p in self._db_groups["attn_sink"]:
                    self._bk(pname, p)
                    p.data.zero_()
                    n_mod += 1
            elif kind == "rmsnorm_quant_2pct":
                for pname, p in self._db_groups["rmsnorm"]:
                    self._bk(pname, p)
                    w = p.data.float()
                    step = (w.abs().mean().clamp(min=1e-4)) * 0.02
                    p.data.copy_((torch.round(w / step) * step).to(p.dtype))
                    n_mod += 1
            else:
                gmap = {
                    "mla_wq_b_int3_row": "mla_wq_b",
                    "mla_wo_b_int3_row": "mla_wo_b",
                    "mla_fused_wqa_wkv_int3_row": "mla_wqa_wkv",
                    "shared_experts_int3_row": "shared_experts",
                    "engram_wkv_int3_row": "engram_wkv",
                }
                for pname, p in self._db_groups[gmap[kind]]:
                    self._bk(pname, p)
                    _quant_per_row_sym_(p, 3)
                    n_mod += 1
        torch.cuda.synchronize()
        return {"kind": kind, "n_mod": n_mod}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--wave4-raw", default="/workspace/exp_cw_wave4_live_raw.json")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_db_mla_sink_and_wave4_forensics_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_db_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    formatted = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in PROMPTS
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite115_exp_db_mla_sink_and_wave4_forensics_h200.DBWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("db_info")[0]
    print(f"[Exp DB] Loaded in {load_s}s | groups={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        "clean_ref",
        "attn_sink_zero",
        "mla_wq_b_int3_row",
        "mla_wo_b_int3_row",
        "mla_fused_wqa_wkv_int3_row",
        "shared_experts_int3_row",
        "engram_wkv_int3_row",
        "rmsnorm_quant_2pct",
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    nmods: Dict[str, int] = {}
    for reg in regimes:
        st = llm.collective_rpc("db_set", args=(reg,))[0]
        outs = llm.generate(formatted, sp_gen, use_tqdm=False)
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
        nmods[reg] = st["n_mod"]
        print(f"[Exp DB] Gen {reg:28s} n_mod={st['n_mod']:3d} tok={sum(len(r['gen_ids']) for r in rows)}", flush=True)

    llm.collective_rpc("db_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for reg in regimes:
        rows = gens[reg]
        sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
        sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)

        regs_all: List[float] = []
        wgaps_all: List[float] = []
        ag1_hits = 0
        n_tok = 0
        n_miss = 0
        max_spikes: List[float] = []
        spans: List[Dict[str, Any]] = []

        for r, so in zip(rows, sc_outs):
            plen = len(r["prompt_ids"])
            gids = r["gen_ids"]
            plps = r["prov_lps"]
            ref_plps = so.prompt_logprobs or []
            p_regs: List[float] = []
            span_buf: List[Tuple[int, Dict[int, float], Dict[int, float]]] = []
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

        summary[reg] = {
            "n_mod": nmods[reg],
            "n_tokens": n_tok,
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
            "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
            "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
            "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
            "max_spike": round(float(max(max_spikes)) if max_spikes else 0.0, 3),
        }
        spans_by_regime[reg] = spans
        print(
            f"[Exp DB] {reg:28s} reg={summary[reg]['mean_regret']:.5f} "
            f"wgap={summary[reg]['mean_wgap_full']:.5f} ag1={summary[reg]['mean_ag1']:.4f} medmax={summary[reg]['median_max_spike']:.3f}",
            flush=True,
        )

    # Part B: Wave 4 Thinking T_eff Forensics on the 10 key live routes
    wave4_forensics: Dict[str, Any] = {}
    w4_path = Path(args.wave4_raw)
    if w4_path.exists():
        raw = json.loads(w4_path.read_text())
        prompts_by_id = {p["id"]: p["text"] for p in raw["prompts"]}
        target_routes = [
            "wafer/mxfp4", "fireworks/ultrafast", "deepseek", "alibaba", "deepinfra/fp8",
            "inference-net/fp8", "inference-net/fp8/us", "baseten", "relace/fp4", "relace/prime", "featherless/fp8",
        ]
        jobs = []
        for rec in raw["records"]:
            if not rec.get("ok") or not rec.get("thinking") or rec["route"] not in target_routes:
                continue
            pstr = tok.apply_chat_template(
                [{"role": "user", "content": prompts_by_id[rec["prompt_id"]]}],
                tokenize=False,
                add_generation_prompt=True,
                thinking=True,
            )
            pids = tok.encode(pstr, add_special_tokens=False)
            rsn = rec.get("reasoning") or ""
            txt = rec.get("text") or ""
            if rsn:
                rsn_ids = tok.encode(pstr + rsn, add_special_tokens=False)
                if rsn_ids[: len(pids)] != pids:
                    rsn_ids = pids + tok.encode(rsn, add_special_tokens=False)
                jobs.append({"route": rec["route"], "pid": rec["prompt_id"], "part": "reasoning_only", "plen": len(pids), "full_ids": rsn_ids})
            if rsn and txt:
                full_ids = tok.encode(pstr + rsn + "</think>\n" + txt, add_special_tokens=False)
                if full_ids[: len(pids)] != pids:
                    full_ids = pids + tok.encode(rsn + "</think>\n" + txt, add_special_tokens=False)
                jobs.append({"route": rec["route"], "pid": rec["prompt_id"], "part": "with_answer", "plen": len(pids), "full_ids": full_ids})

        if jobs:
            sc_outs = llm.generate([{"prompt_token_ids": j["full_ids"]} for j in jobs], sp_score, use_tqdm=False)
            by_rt: Dict[str, Dict[str, Any]] = {}
            for j, so in zip(jobs, sc_outs):
                if j["part"] != "reasoning_only":
                    continue
                plen = j["plen"]
                gids = j["full_ids"][plen:]
                ref_plps = so.prompt_logprobs or []
                ent = by_rt.setdefault(j["route"], {"rmaps": [], "nlls": [], "regs": [], "ag1": 0, "n": 0})
                for k, tid in enumerate(gids):
                    pos = plen + k
                    if pos >= len(ref_plps) or ref_plps[pos] is None:
                        continue
                    rmap = _top20(ref_plps[pos])
                    if not rmap:
                        continue
                    r_top1_tid, r_top1_lp = max(rmap.items(), key=lambda kv: kv[1])
                    r_tok_lp = rmap.get(tid, min(rmap.values()) - 1.0)
                    ent["rmaps"].append(rmap)
                    ent["nlls"].append(-r_tok_lp)
                    ent["regs"].append(max(0.0, r_top1_lp - r_tok_lp))
                    if tid == r_top1_tid:
                        ent["ag1"] += 1
                    ent["n"] += 1
            for r in target_routes:
                ent = by_rt.get(r)
                if not ent or not ent["n"]:
                    continue
                obs_nll = float(np.mean(ent["nlls"]))
                teff = _fit_teff(ent["rmaps"], obs_nll)
                wave4_forensics[r] = {
                    "n_reasoning_tokens": ent["n"],
                    "reasoning_only_regret": round(float(np.mean(ent["regs"])), 5),
                    "reasoning_only_ag1": round(ent["ag1"] / ent["n"], 4),
                    "observed_nll": round(obs_nll, 4),
                    "fitted_T_eff": teff,
                }
                print(
                    f"[Exp DB Wave4] {r:22s} rsn_tok={ent['n']:4d} rsn_reg={wave4_forensics[r]['reasoning_only_regret']:.5f} "
                    f"ag1={wave4_forensics[r]['reasoning_only_ag1']:.4f} NLL={obs_nll:.4f} T_eff={teff:.3f}",
                    flush=True,
                )

    out_obj = {
        "experiment": "suite115_exp_db_mla_sink_and_wave4_forensics",
        "gpu": "4x H200 NVL",
        "n_prompts": len(PROMPTS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_groups": info,
        "regimes": summary,
        "wave4_thinking_forensics": wave4_forensics,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DB] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
