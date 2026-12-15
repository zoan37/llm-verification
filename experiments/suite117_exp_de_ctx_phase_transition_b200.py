#!/usr/bin/env python3
"""Suite 117 Exp DE: Context-Length Phase Transition of Deep-Layer mHC (L20..39) & DSA Sparse Attention (2x B200).

Exp DA/DC showed zeroing deep-half dynamic `mHC` (`L20..39`) barely perturbs short prompts (1.6x, 0.0207),
yet Exp DD showed the exact same intervention obliterates 14.0k needle recall (48/48 -> 1/48, 180x regret)!

Exp DE sweeps 4 matched multi-needle context lengths (~650t, ~2.2k, ~6.1k, ~14.0k; 8 prompts x 4 needles each)
across 3 regimes (`clean`, `mhc_zero_L20_39`, `dsa_drop_50pct`) to pinpoint the exact token-length phase
transition where deep-layer `mHC` and DSA sparse attention switch from dormant to mission-critical!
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

from suite114_exp_cx_mxfp4_moe_surgery_b200 import _top20, _wgap_full


def _build_scaled_prompts(n_sections: int, n_prompts: int = 8) -> List[Dict[str, Any]]:
    domains = [
        ("Subsea Fiber Telemetry", "repeater", "optical attenuation", "dB/km"),
        ("Cryogenic Turbine Diagnostics", "impeller", "bearing vibration", "mm/s"),
        ("Orbital Relay Ephemeris", "transponder", "Doppler drift", "Hz"),
        ("Grid Substation Dispatch", "breaker", "phase impedance", "mOhm"),
        ("Cleanroom Lithography Log", "reticle", "stage overlay", "nm"),
        ("Geothermal Borehole Array", "packer", "brine enthalpy", "kJ/kg"),
        ("Autonomous Maritime Sonar", "hydrophone", "acoustic floor", "dBuPa"),
        ("Particle Beamline Vacuum", "cryopump", "residual pressure", "nTorr"),
    ]
    slots = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]
    npos = sorted(set([
        max(0, int(round(n_sections * 0.10))),
        max(1, int(round(n_sections * 0.35))),
        max(2, int(round(n_sections * 0.60))),
        min(n_sections - 1, max(3, int(round(n_sections * 0.85)))),
    ]))
    # Ensure 4 distinct positions even for small n_sections=6
    while len(npos) < 4:
        for cand in range(n_sections):
            if cand not in npos:
                npos.append(cand)
                break
        npos.sort()
    npos = npos[:4]

    out: List[Dict[str, Any]] = []
    for i in range(n_prompts):
        title, comp, metric, unit = domains[i % len(domains)]
        needles = []
        lines = [f"# {title} — Audit Dossier #{i+1:02d} (Scale {n_sections})\n"]
        for s_idx in range(n_sections):
            if s_idx in npos:
                k = npos.index(s_idx)
                code = f"K{i+1:02d}-{slots[k]}-{(317 * (i + 3) + 193 * (k + 5) + n_sections) % 8999 + 1000}"
                val = 100 + ((i * 37 + k * 53 + n_sections) % 850)
                needles.append({"slot": slots[k], "code": code, "val": val})
                lines.append(
                    f"## Section {s_idx:03d} — VERIFIED CALIBRATION CHECKPOINT {slots[k]}\n"
                    f"CRITICAL AUDIT RECORD ({slots[k]}): Primary {comp} authorization token is `{code}` "
                    f"with certified baseline {metric} reading `{val}` {unit}. Cite `{code}` and `{val}` verbatim.\n"
                )
            else:
                v1 = ((s_idx * 29 + i * 13) % 97) + 10
                v2 = ((s_idx * 41 + i * 17) % 89) + 100
                v3 = ((s_idx * 53 + i * 23) % 73) + 200
                lines.append(
                    f"## Section {s_idx:03d} — Routine {comp.title()} Telemetry Window\n"
                    f"Nominal polling pass {s_idx:03d} on {title.lower()} loop recorded steady {metric} "
                    f"samples ({v1}.{v2%10} {unit}, peak {v2} {unit}, rolling median {v3} {unit}). "
                    f"Redundant bus diagnostics reported zero frame drops and thermal equilibrium at T+{s_idx*15:04d}s.\n"
                )
        lines.append(
            f"\nUsing ONLY the dossier above, list all four VERIFIED CALIBRATION CHECKPOINT records "
            f"(ALPHA, BRAVO, CHARLIE, DELTA) with exact authorization tokens and baseline {metric} values, "
            f"compute the exact integer sum of the four values, and note the highest checkpoint."
        )
        out.append({
            "prompt_idx": i,
            "text": "\n".join(lines),
            "needles": needles,
            "expected_sum": sum(nd["val"] for nd in needles),
        })
    return out


class DEWorkerExt:
    def _de_init(self) -> None:
        if hasattr(self, "_de_inited"):
            return
        model = self.model_runner.model
        self._de_inited = True
        self._de_mode = "clean"
        self._de_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._de_hc_deep: List[Tuple[str, torch.nn.Parameter]] = []
        self._de_hooks = []

        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if 20 <= li < 40 and (pname.endswith("hc_attn_fn") or pname.endswith("hc_ffn_fn")):
                self._de_hc_deep.append((pname, p))

        for name, mod in model.named_modules():
            if name.endswith(".indexer_op"):
                def _hk(_m: Any, _inp: Any, out: Any) -> Any:
                    if self._de_mode != "dsa_drop_50pct":
                        return out
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(t, torch.Tensor) and t.ndim == 2:
                        t[:, 1::2] = -1
                    return out
                self._de_hooks.append(mod.register_forward_hook(_hk))

    def de_restore(self) -> str:
        self._de_init()
        self._de_mode = "clean"
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._de_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._de_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def de_set(self, mode: str) -> Dict[str, Any]:
        self._de_init()
        self.de_restore()
        self._de_mode = mode
        n_mod = 0
        if mode == "mhc_zero_L20_39":
            with torch.no_grad():
                for pname, p in self._de_hc_deep:
                    self._de_backups[pname] = (p, p.detach().to("cpu", copy=True))
                    p.data.zero_()
                    n_mod += 1
            torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_de_ctx_phase_transition_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_de_spans_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    scales = [("ctx_0.6k", 6), ("ctx_2.2k", 26), ("ctx_6.1k", 76), ("ctx_14.0k", 176)]
    datasets: Dict[str, Dict[str, Any]] = {}
    for stag, nsec in scales:
        items = _build_scaled_prompts(nsec, n_prompts=8)
        fmts = [
            tok.apply_chat_template([{"role": "user", "content": it["text"]}], tokenize=False, add_generation_prompt=True, thinking=False)
            for it in items
        ]
        lens = [len(tok.encode(fp)) for fp in fmts]
        datasets[stag] = {"items": items, "formatted": fmts, "mean_tok": round(float(np.mean(lens)), 1)}
        print(f"[Exp DE] Scale {stag:9s} (n_sec={nsec:3d}) mean_prompt_tok={datasets[stag]['mean_tok']}", flush=True)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=16384,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite117_exp_de_ctx_phase_transition_b200.DEWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp DE] Loaded in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=180, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    modes = ["clean", "mhc_zero_L20_39", "dsa_drop_50pct"]
    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        llm.collective_rpc("de_set", args=(mode,))
        for stag, _ in scales:
            key = f"{stag}__{mode}"
            ds = datasets[stag]
            outs = llm.generate(ds["formatted"], sp_gen, use_tqdm=False)
            rows = []
            nh, nt, sh = 0, 0, 0
            for it, o in zip(ds["items"], outs):
                seq = o.outputs[0]
                txt = seq.text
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
            gens[key] = rows
            meta[key] = {
                "scale": stag,
                "mode": mode,
                "mean_prompt_tokens": ds["mean_tok"],
                "needle_hits": nh,
                "needle_total": nt,
                "needle_recall": round(nh / max(1, nt), 4),
                "sum_hits_of_8": sh,
            }
            print(f"[Exp DE] Gen {key:28s} needles={nh:2d}/{nt} sums={sh}/8", flush=True)

    llm.collective_rpc("de_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for key, rows in gens.items():
        sc_inputs = [{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in rows]
        sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)

        regs_all, wgaps_all, max_spikes = [], [], []
        ag1_hits, n_tok, n_miss = 0, 0, 0
        spans = []
        for r, so in zip(rows, sc_outs):
            plen = len(r["prompt_ids"])
            gids = r["gen_ids"]
            plps = r["prov_lps"]
            ref_plps = so.prompt_logprobs or []
            p_regs = []
            span_buf = []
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

        summary[key] = {
            **meta[key],
            "n_tokens": n_tok,
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
            "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
            "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
            "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
        }
        spans_by_regime[key] = spans
        print(
            f"[Exp DE] {key:28s} reg={summary[key]['mean_regret']:.5f} "
            f"wgap={summary[key]['mean_wgap_full']:.5f} needles={summary[key]['needle_hits']:2d}/{summary[key]['needle_total']}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite117_exp_de_ctx_phase_transition",
        "gpu": "2x B200",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DE] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
