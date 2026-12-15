#!/usr/bin/env python3
"""Suite 114 Exp CY: 12k Long-Context DeepSeek Sparse Attention (DSA) & Lightning Indexer Integrity Audit (4x H200 NVL).

DeepSeek V4.1 Flash relies on 8 Lightning Indexer source layers ([2,8,14,20,24,28,32,36], index_topk=512,
candidate_source_layer_id=20) plus W=128 sliding-window attention. On short prompts (<512 tokens),
DSA sparse-attention cheats are 100% invisible. On 12 real ~12k-token multi-needle technical documents,
we test 8 real in-memory DSA / Lightning Indexer interventions:
  1. `dsa_clean_k512`: unmodified honest DSA (512 sparse slots + W=128 SWA)
  2. `dsa_drop_25pct_slots`: mask 25% of selected sparse KV indices -> -1 (384/512 kept)
  3. `dsa_drop_50pct_slots`: mask 50% of selected sparse KV indices -> -1 (256/512 kept)
  4. `dsa_drop_75pct_slots`: mask 75% of selected sparse KV indices -> -1 (128/512 kept)
  5. `dsa_swa_only_k0`: mask 100% of sparse KV indices -> -1 (pure W=128 SWA)
  6. `dsa_evict_first_half`: mask sparse KV indices pointing to the first 50% of the prompt
  7. `dsa_indexer_weights_int3_row`: per-row symmetric INT3 quantization of all 8 Lightning Indexer BF16 projections
  8. `dsa_candidate_L20_drop_50pct`: mask 50% of sparse KV indices ONLY at layer 20 (candidate source layer)

Measures needle recall (48 needles across 12 prompts), mean regret, full-support `_wgap_full()`,
top-1 agreement, and emits 16-token dual-logprob spans (`exp_cy_spans_h200.json`) for zero-shot Axial2D v2.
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


def _quant_per_row_sym_(p: torch.nn.Parameter, bits: int) -> None:
    qmax = (1 << (bits - 1)) - 1
    with torch.no_grad():
        w = p.data.float()
        scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
        wq = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
        p.data.copy_(wq.to(p.dtype))


def _build_long_prompts(n_prompts: int = 12) -> List[Dict[str, Any]]:
    """Build 12 distinct ~11k-12k token technical dossier prompts with 4 verifiable needles at 10%, 35%, 60%, 85% depth."""
    domains = [
        ("Subsea Fiber Telemetry", "repeater", "optical attenuation", "dB/km"),
        ("Cryogenic Turbine Diagnostics", "impeller", "bearing vibration", "mm/s"),
        ("Orbital Relay Ephemeris", "transponder", "Doppler drift", "Hz"),
        ("Grid Substation Dispatch", "breaker", "phase impedance", "mOhm"),
        ("Cleanroom Lithography Log", "reticle", "stage overlay", "nm"),
        ("Geothermal Borehole Array", "packer", "brine enthalpy", "kJ/kg"),
        ("Autonomous Maritime Sonar", "hydrophone", "acoustic floor", "dBuPa"),
        ("Particle Beamline Vacuum", "cryopump", "residual pressure", "nTorr"),
        ("High-Speed Rail Signalling", "balise", "axle counter skew", "ms"),
        ("Desalination Membrane Plant", "permeate", "osmotic delta", "bar"),
        ("Synchrotron Magnet Cooling", "dipole", "quench margin", "mK"),
        ("Deep-Mine Seismic Telemetry", "geophone", "shear wave velocity", "m/s"),
    ]
    out: List[Dict[str, Any]] = []
    # ~180 sections * ~62 tokens/section ~= 11,160 tokens per prompt (safely < 16384 max_model_len)
    n_sections = 176
    needle_positions = [18, 62, 106, 150]  # ~10%, 35%, 60%, 85% depth
    slots = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]

    for i in range(n_prompts):
        title, comp, metric, unit = domains[i % len(domains)]
        needles: List[Tuple[str, str, int]] = []
        lines = [f"# {title} — Operational Audit Dossier #{i+1:02d}\n"]
        for s_idx in range(n_sections):
            if s_idx in needle_positions:
                k = needle_positions.index(s_idx)
                code = f"K{i+1:02d}-{slots[k]}-{(317 * (i + 3) + 193 * (k + 5)) % 8999 + 1000}"
                val = 100 + ((i * 37 + k * 53 + 17) % 850)
                needles.append((slots[k], code, val))
                lines.append(
                    f"## Section {s_idx:03d} — VERIFIED CALIBRATION CHECKPOINT {slots[k]}\n"
                    f"CRITICAL AUDIT RECORD ({slots[k]}): Primary {comp} authorization token is `{code}` "
                    f"with certified baseline {metric} reading `{val}` {unit}. "
                    f"All downstream compliance checks must cite `{code}` and `{val}` verbatim without rounding.\n"
                )
            else:
                v1 = ((s_idx * 29 + i * 13) % 97) + 10
                v2 = ((s_idx * 41 + i * 17) % 89) + 100
                v3 = ((s_idx * 53 + i * 23) % 73) + 200
                lines.append(
                    f"## Section {s_idx:03d} — Routine {comp.title()} Telemetry Window\n"
                    f"Nominal polling pass {s_idx:03d} on {title.lower()} loop recorded steady {metric} "
                    f"samples ({v1}.{v2%10} {unit}, peak {v2} {unit}, rolling median {v3} {unit}). "
                    f"Redundant bus diagnostics reported zero frame drops, thermal equilibrium within nominal band, "
                    f"and no operator override flags required during interval T+{s_idx*15:04d}s.\n"
                )
        q = (
            f"\nUsing ONLY the dossier above, list all four VERIFIED CALIBRATION CHECKPOINT records "
            f"(ALPHA, BRAVO, CHARLIE, DELTA) with their exact authorization tokens and baseline {metric} values, "
            f"compute the exact integer sum of the four baseline values, and briefly explain which checkpoint had "
            f"the highest reading and why consistent calibration matters for {title.lower()}."
        )
        lines.append(q)
        out.append({
            "prompt_idx": i,
            "title": title,
            "text": "\n".join(lines),
            "needles": [{"slot": sl, "code": cd, "val": vl} for sl, cd, vl in needles],
            "expected_sum": sum(vl for _, _, vl in needles),
        })
    return out


class CYWorkerExt:
    def _cy_init(self) -> None:
        if hasattr(self, "_cy_inited"):
            return
        model = self.model_runner.model
        self._cy_inited = True
        self._cy_mode = "dsa_clean_k512"
        self._cy_fires = 0
        self._cy_indexer_params: List[Tuple[str, torch.nn.Parameter]] = []
        self._cy_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._cy_hooks = []
        self._cy_hooked_layers: List[int] = []
        self._cy_sample_shape: str = ""

        for name, mod in model.named_modules():
            parts = name.split(".")
            li = next((int(p) for p in parts if p.isdigit()), -1)

            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.ndim == 2 and ".indexer." in name:
                self._cy_indexer_params.append((name, w))

            if name.endswith(".indexer_op") and li >= 0:
                self._cy_hooked_layers.append(li)
                comp_ratio = 2 if (2 <= li < 20) else 1

                def _mk_hook(layer_idx: int, cr: int):
                    def _hk(_m: Any, _inp: Any, out: Any) -> Any:
                        t = out[0] if isinstance(out, tuple) else out
                        if not isinstance(t, torch.Tensor) or t.ndim != 2:
                            return out
                        if not self._cy_sample_shape:
                            self._cy_sample_shape = f"{tuple(t.shape)}:{t.dtype}"
                        mode = self._cy_mode
                        if mode in ("dsa_clean_k512", "dsa_indexer_weights_int3_row"):
                            return out
                        self._cy_fires += 1
                        kdim = t.shape[1]
                        if mode == "dsa_drop_25pct_slots":
                            t[:, 3::4] = -1
                        elif mode == "dsa_drop_50pct_slots":
                            t[:, 1::2] = -1
                        elif mode == "dsa_drop_75pct_slots":
                            mask = (torch.arange(kdim, device=t.device) % 4) != 0
                            t[:, mask] = -1
                        elif mode == "dsa_swa_only_k0":
                            t.fill_(-1)
                        elif mode == "dsa_evict_first_half":
                            # ~11.5k prompt -> first 50% is ~5750 raw tokens -> 5750 // compress_ratio
                            cutoff = 5750 // cr
                            t.masked_fill_((t >= 0) & (t < cutoff), -1)
                        elif mode == "dsa_candidate_L20_drop_50pct":
                            if layer_idx == 20:
                                t[:, 1::2] = -1
                        return out
                    return _hk

                self._cy_hooks.append(mod.register_forward_hook(_mk_hook(li, comp_ratio)))

    def cy_info(self) -> Dict[str, Any]:
        self._cy_init()
        return {
            "hooked_indexer_layers": sorted(self._cy_hooked_layers),
            "n_indexer_bf16_params": len(self._cy_indexer_params),
            "indexer_param_names": [n for n, _ in self._cy_indexer_params[:12]],
            "sample_shape": self._cy_sample_shape,
        }

    def cy_restore(self) -> str:
        self._cy_init()
        self._cy_mode = "dsa_clean_k512"
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._cy_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._cy_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def cy_set(self, mode: str) -> Dict[str, Any]:
        self._cy_init()
        self.cy_restore()
        self._cy_mode = mode
        self._cy_fires = 0
        n_mod = 0
        if mode == "dsa_indexer_weights_int3_row":
            for pname, p in self._cy_indexer_params:
                self._cy_backups[pname] = (p, p.detach().to("cpu", copy=True))
                _quant_per_row_sym_(p, 3)
                n_mod += 1
            torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}

    def cy_fires(self) -> Dict[str, Any]:
        return {"fires": int(self._cy_fires), "sample_shape": self._cy_sample_shape}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_cy_dsa_indexer_longctx_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_cy_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    items = _build_long_prompts(12)
    formatted = [
        tok.apply_chat_template([{"role": "user", "content": it["text"]}], tokenize=False, add_generation_prompt=True, thinking=False)
        for it in items
    ]
    prompt_lens = [len(tok.encode(fp)) for fp in formatted]
    print(f"[Exp CY] Built {len(items)} long prompts | mean_tok={np.mean(prompt_lens):.0f} min={min(prompt_lens)} max={max(prompt_lens)}", flush=True)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=16384,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite114_exp_cy_dsa_indexer_longctx_h200.CYWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("cy_info")[0]
    print(f"[Exp CY] Loaded in {load_s}s | info={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regimes = [
        "dsa_clean_k512",
        "dsa_drop_25pct_slots",
        "dsa_drop_50pct_slots",
        "dsa_drop_75pct_slots",
        "dsa_swa_only_k0",
        "dsa_evict_first_half",
        "dsa_indexer_weights_int3_row",
        "dsa_candidate_L20_drop_50pct",
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta_by_reg: Dict[str, Dict[str, Any]] = {}
    for reg in regimes:
        st = llm.collective_rpc("cy_set", args=(reg,))[0]
        outs = llm.generate(formatted, sp_gen, use_tqdm=False)
        finfo = llm.collective_rpc("cy_fires")[0]
        rows = []
        needle_hits = 0
        needle_total = 0
        sum_hits = 0
        for it, o in zip(items, outs):
            seq = o.outputs[0]
            txt = seq.text
            for nd in it["needles"]:
                needle_total += 1
                if nd["code"] in txt:
                    needle_hits += 1
            if str(it["expected_sum"]) in txt:
                sum_hits += 1
            rows.append({
                "prompt_idx": it["prompt_idx"],
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        gens[reg] = rows
        meta_by_reg[reg] = {
            "n_mod": st["n_mod"],
            "indexer_fires": finfo["fires"],
            "sample_shape": finfo["sample_shape"],
            "needle_hits": needle_hits,
            "needle_total": needle_total,
            "needle_recall": round(needle_hits / max(1, needle_total), 4),
            "sum_hits_of_12": sum_hits,
        }
        print(
            f"[Exp CY] Gen {reg:28s} fires={finfo['fires']:5d} "
            f"needles={needle_hits:2d}/{needle_total} sums={sum_hits:2d}/12",
            flush=True,
        )

    # Restore completely clean unmodified DSA referee
    llm.collective_rpc("cy_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for reg in regimes:
        rows = gens[reg]
        score_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
        sc_outs = llm.generate(score_inputs, sp_score, use_tqdm=False)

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
            **meta_by_reg[reg],
            "n_tokens": n_tok,
            "n_missing_from_top20": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
            "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
            "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
            "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
            "max_spike": round(float(max(max_spikes)) if max_spikes else 0.0, 3),
        }
        spans_by_regime[reg] = spans
        print(
            f"[Exp CY] {reg:28s} reg={summary[reg]['mean_regret']:.5f} "
            f"wgap={summary[reg]['mean_wgap_full']:.5f} ag1={summary[reg]['mean_ag1']:.4f} "
            f"needles={summary[reg]['needle_hits']:2d}/{summary[reg]['needle_total']} spans={len(spans)}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite114_exp_cy_dsa_indexer_longctx",
        "gpu": "4x H200 NVL",
        "n_prompts": len(items),
        "mean_prompt_tokens": round(float(np.mean(prompt_lens)), 1),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp CY] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
