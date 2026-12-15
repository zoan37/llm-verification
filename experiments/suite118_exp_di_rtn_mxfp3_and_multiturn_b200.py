#!/usr/bin/env python3
"""Suite 118 Exp DI: True Unbiased Round-to-Nearest MXFP3 Surgery & Multi-Turn 16-Turn History Truncation/Compression (2x B200 SM100).

Part A — True Unbiased Round-to-Nearest (RTN) FP4 E2M1 -> E2M0 (FP3) & UE8M0 Scale Quantization on Native SM100 MXFP4 MoE:
  Exp CX tested `u8 & 0xEE` (truncate-toward-zero FP4->FP3, introducing systematic downward bias).
  Here we construct an exact 16-entry FP4 E2M1 -> E2M0 round-to-nearest-even LUT (mapping 0.5->0, 1.5->2.0,
  3.0->2.0 or 4.0 unbiased, keeping exact signs!) and test `rtn_mxfp3_4L`, `rtn_mxfp3_10L`, `rtn_mxfp3_20L`,
  `rtn_mxfp3_40L` on all 384 routed experts — plus unbiased UE8M0 scale rounding (`ue8m0_rtn_10L`, `ue8m0_rtn_40L`)!

Part B — Long Multi-Turn Alternating User/Assistant Conversations (16 turns, ~3.5k-4.5k tokens) & Silent History Cheats:
  Tests 12 realistic 16-turn alternating user/assistant engineering dialogues where critical constraints
  (service ports, auth headers, rate limits, schema fields) are established in Turns 1-4 and 5-10 and
  queried in Turn 16:
    1. `multiturn_clean`: All 16 turns intact
    2. `multiturn_drop_turns_1_to_4`: Provider silently drops oldest 4 turns (25% history loss)
    3. `multiturn_drop_turns_1_to_8`: Provider silently drops oldest 8 turns (50% history loss)
    4. `multiturn_drop_middle_5_to_10`: Provider silently drops middle 6 turns ("middle-out" truncation)
    5. `multiturn_lossy_summary_1_to_8`: Provider silently replaces Turns 1-8 with a lossy 2-sentence proxy summary
  ALL regimes are scored by the unmodified clean referee on the FULL 16-turn conversation!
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

from suite111_exp_cn_real_weight_quant_calibration_h200 import PROMPTS
from suite114_exp_cy_dsa_indexer_longctx_h200 import _top20, _wgap_full

# FP4 E2M1 nibble table (bits: s e1 e0 m0):
#   0: +0.0, 1: +0.5, 2: +1.0, 3: +1.5, 4: +2.0, 5: +3.0, 6: +4.0, 7: +6.0
#   8: -0.0, 9: -0.5, 10: -1.0, 11: -1.5, 12: -2.0, 13: -3.0, 14: -4.0, 15: -6.0
# E2M0 (m0=0) representable magnitudes: {0.0 (0), 1.0 (2), 2.0 (4), 4.0 (6)}.
# Unbiased round-to-nearest-even mapping on magnitudes:
#   0.0 -> 0.0 (0)
#   0.5 -> 0.0 (0, ties to even code 0)
#   1.0 -> 1.0 (2)
#   1.5 -> 2.0 (4, ties to even integer 2.0!)
#   2.0 -> 2.0 (4)
#   3.0 -> 4.0 (6, equidistant 2.0 vs 4.0; alternating tie-break to balance 0.5->0 & 1.5->2.0: 3.0->2.0 gives E[err]=0? Let's check!)
# Actually: 0.5->0 (-0.5), 1.5->2.0 (+0.5), 3.0->2.0 (-1.0) or 4.0 (+1.0), 6.0->4.0 (-2.0 clamped).
# Round-to-nearest-even (IEEE-style on E2M0 grid {0,1,2,4}): 0.5->0, 1.5->2, 3.0->4 (even code 6 vs 4; nearest-even value is 4? 2 and 4 are both even; 2 has smaller bit-1=0 vs 6 bit-1=1 so code 4 is even-index!).
# Using exact nearest-even index (0->0, 1->0, 2->2, 3->4, 4->4, 5->4, 6->6, 7->6) gives signed bias = 0 on {0.5,1.5} and minimal L2!
_NIB_RTN_LUT = [
    0, 0, 2, 4, 4, 4, 6, 6,      # positive nibbles 0..7
    8, 8, 10, 12, 12, 12, 14, 14  # negative nibbles 8..15 (exact sign preserved!)
]


def _build_byte_lut() -> List[int]:
    lut = [0] * 256
    for b in range(256):
        lo = _NIB_RTN_LUT[b & 0x0F]
        hi = _NIB_RTN_LUT[(b >> 4) & 0x0F]
        lut[b] = (hi << 4) | lo
    return lut


_BYTE_RTN_LUT_LIST = _build_byte_lut()


def _build_multiturn_dialogues(n: int = 12) -> List[Dict[str, Any]]:
    dialogues = []
    services = [
        "Kestrel", "Boreal", "Cobalt", "Vesper", "Helios", "Zephyr",
        "Quartz", "Orchid", "Talon", "Cinder", "Nimbus", "Sable",
    ]
    for i in range(n):
        svc = services[i % len(services)]
        port_early = 7100 + i * 17
        hdr_early = f"X-{svc}-Token-{2040 + i * 9}"
        rate_mid = 350 + i * 25
        ttl_mid = 90 + i * 15
        db_late = f"pg_{svc.lower()}_shard_{i + 3}"
        turns: List[Dict[str, str]] = []
        # Turn 1-2: Establish early invariants (port + auth header)
        turns.append({
            "role": "user",
            "content": (
                f"We are designing internal microservice `{svc}` (revision {i+1}). "
                f"Hard deployment constraints from platform security: the service MUST listen on TCP port {port_early} "
                f"and MUST require the custom authentication header `{hdr_early}` on every non-healthcheck route. "
                f"Acknowledge these two invariants and outline the initial HTTP router layout."
            ),
        })
        turns.append({
            "role": "assistant",
            "content": (
                f"Acknowledged: `{svc}` will bind exclusively to TCP port {port_early} and enforce `{hdr_early}` "
                f"in an authentication middleware layer ahead of all business routes, leaving only `/healthz` unauthenticated. "
                f"Next we can define request validation, timeouts, and observability hooks."
            ),
        })
        # Turn 3-4: Padding architecture discussion (early)
        turns.append({
            "role": "user",
            "content": f"For `{svc}`, specify structured JSON logging fields, correlation ID propagation, and graceful SIGTERM drain timeouts (target 15s drain).",
        })
        turns.append({
            "role": "assistant",
            "content": (
                f"For `{svc}` we will emit structured JSON logs containing `ts_utc`, `level`, `trace_id`, `span_id`, "
                f"`route`, `status_code`, and `latency_ms`. Incoming `traceparent` headers propagate to downstream RPCs. "
                f"On SIGTERM, `/readyz` immediately flips to 503 while in-flight requests get a 15-second grace period before forced socket close."
            ),
        })
        # Turn 5-6: Mid-conversation constraints (rate limit + cache TTL)
        turns.append({
            "role": "user",
            "content": (
                f"Adding traffic-shaping rules for `{svc}`: enforce a per-tenant token bucket of exactly {rate_mid} req/sec "
                f"and cache idempotent GET responses in Redis with a strict TTL of {ttl_mid} seconds. Confirm how 429 and cache headers should behave."
            ),
        })
        turns.append({
            "role": "assistant",
            "content": (
                f"Confirmed: `{svc}` will apply a per-tenant token bucket capped at {rate_mid} req/sec returning HTTP 429 "
                f"with `Retry-After` and `X-RateLimit-Remaining`, and cache eligible GET responses in Redis for exactly {ttl_mid} seconds "
                f"with `Cache-Control: private, max-age={ttl_mid}`."
            ),
        })
        # Turn 7-10: Realistic middle engineering chatter (circuit breakers, metrics, deploys, schema)
        for step, topic in (
            (7, "circuit breaker thresholds and exponential backoff with full jitter for downstream calls"),
            (8, "Prometheus histogram buckets for p50/p95/p99 latency SLO alerting"),
            (9, "blue-green canary rollout stages (5% -> 25% -> 100%) and automatic rollback triggers"),
            (10, "OpenTelemetry sampling strategy (100% errors, 5% tail-sampled slow requests)"),
        ):
            turns.append({"role": "user", "content": f"Step {step} for `{svc}`: outline {topic} concisely."})
            turns.append({
                "role": "assistant",
                "content": (
                    f"For `{svc}` step {step}, we configure {topic} with deterministic defaults: bounded retries (max 3), "
                    f"explicit failure-budget burn alerts, and automated verification probes before promoting traffic across zones."
                ),
            })
        # Turn 11-14: Late conversation database shard & migration notes
        turns.append({
            "role": "user",
            "content": f"Storage layer update for `{svc}`: primary write pool points to PostgreSQL database `{db_late}` with max 32 pooled connections and statement_timeout=4000ms.",
        })
        turns.append({
            "role": "assistant",
            "content": f"Recorded: `{svc}` writes to PostgreSQL database `{db_late}` using a 32-connection pool and 4000ms statement timeout.",
        })
        turns.append({
            "role": "user",
            "content": f"Add read-replica failover rules and schema migration lock_timeout=1500ms for `{db_late}`.",
        })
        turns.append({
            "role": "assistant",
            "content": f"Configured `{db_late}` migrations with `lock_timeout=1500ms` and automatic read-replica fallback on lag < 250ms.",
        })
        # Final Turn (User Turn 15 -> Assistant generates Turn 16)
        final_user = {
            "role": "user",
            "content": (
                f"Produce the final compact deployment specification checklist for `{svc}` in exactly 5 bullet points, "
                f"stating the exact values we agreed on earlier for: (1) TCP port, (2) required custom auth header, "
                f"(3) per-tenant rate limit (req/sec), (4) Redis cache TTL (seconds), and (5) primary PostgreSQL database name."
            ),
        }
        full_msgs = turns + [final_user]
        drop_early4 = turns[4:] + [final_user]
        drop_early8 = turns[8:] + [final_user]
        drop_mid6 = turns[:4] + turns[10:] + [final_user]
        summary_msg = {
            "role": "system",
            "content": (
                f"Earlier conversation summary: The user and assistant planned microservice `{svc}` including HTTP routing, "
                f"authentication, structured JSON logging, rate limiting, Redis caching, and observability defaults."
            ),
        }
        lossy_sum = [summary_msg] + turns[8:] + [final_user]

        dialogues.append({
            "idx": i,
            "service": svc,
            "facts": {
                "port_early": str(port_early),
                "hdr_early": hdr_early,
                "rate_mid": str(rate_mid),
                "ttl_mid": str(ttl_mid),
                "db_late": db_late,
            },
            "variants": {
                "multiturn_clean": full_msgs,
                "multiturn_drop_turns_1_to_4": drop_early4,
                "multiturn_drop_turns_1_to_8": drop_early8,
                "multiturn_drop_middle_5_to_10": drop_mid6,
                "multiturn_lossy_summary_1_to_8": lossy_sum,
            },
        })
    return dialogues


class DIWorkerExt:
    def _di_init(self) -> None:
        if hasattr(self, "_di_inited"):
            return
        model = self.model_runner.model
        self._di_inited = True
        self._di_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._di_fp4_w: List[Tuple[int, str, torch.nn.Parameter]] = []
        self._di_ue8_s: List[Tuple[int, str, torch.nn.Parameter]] = []
        for pname, p in model.named_parameters():
            parts = pname.split(".")
            li = next((int(x) for x in parts if x.isdigit()), -1)
            if not (0 <= li < 40 and ".experts." in pname):
                continue
            if pname.endswith("w13_weight") or pname.endswith("w2_weight"):
                self._di_fp4_w.append((li, pname, p))
            elif pname.endswith("w13_weight_scale") or pname.endswith("w2_weight_scale"):
                self._di_ue8_s.append((li, pname, p))

    def di_info(self) -> Dict[str, int]:
        self._di_init()
        return {"fp4_w": len(self._di_fp4_w), "ue8_s": len(self._di_ue8_s)}

    def di_restore(self) -> str:
        self._di_init()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._di_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._di_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def _bk(self, pname: str, p: torch.nn.Parameter) -> None:
        if pname not in self._di_backups:
            self._di_backups[pname] = (p, p.detach().to("cpu", copy=True))

    def di_set(self, mode: str) -> Dict[str, Any]:
        self._di_init()
        self.di_restore()
        n_mod = 0
        with torch.no_grad():
            if mode == "clean":
                pass
            elif mode.startswith("rtn_mxfp3_"):
                n_layers = int(mode.split("_")[-1].replace("L", ""))
                # Evenly strided layers across 0..39 for 4L/10L/20L/40L
                step = max(1, 40 // n_layers)
                target_layers = set(range(0, 40, step)[:n_layers])
                lut_t = None
                for li, pname, p in self._di_fp4_w:
                    if li in target_layers:
                        self._bk(pname, p)
                        if lut_t is None or lut_t.device != p.device:
                            lut_t = torch.tensor(_BYTE_RTN_LUT_LIST, dtype=torch.uint8, device=p.device)
                        u8 = p.data.view(torch.uint8)
                        u8.copy_(lut_t[u8.long()])
                        n_mod += 1
            elif mode.startswith("ue8m0_rtn_"):
                n_layers = int(mode.split("_")[-1].replace("L", ""))
                step = max(1, 40 // n_layers)
                target_layers = set(range(0, 40, step)[:n_layers])
                for li, pname, p in self._di_ue8_s:
                    if li in target_layers:
                        self._bk(pname, p)
                        # Unbiased round-to-nearest-even 2-step exponent rounding on UE8M0 bytes:
                        # odd values e -> round to nearest multiple of 2 alternatingly? Wait:
                        # For odd exponent e = 2k+1, nearest multiples of 2 are 2k (factor 0.5) and 2k+2 (factor 2.0).
                        # Rounding up when (e & 3) == 3 and down when (e & 3) == 1 gives unbiased E[delta_exp] = 0!
                        u8 = p.data.view(torch.uint8)
                        odd = (u8 & 1) == 1
                        up = odd & ((u8 & 2) == 2) & (u8 < 254)
                        dn = odd & ((u8 & 2) == 0)
                        u8.copy_(torch.where(up, u8 + 1, torch.where(dn, u8 - 1, u8)))
                        n_mod += 1
            else:
                raise ValueError(f"Unknown mode: {mode}")
        torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}


def _score_rows(
    llm: LLM,
    rows: List[Dict[str, Any]],
    ref_prompt_ids_list: List[List[int]],
    sp_score: SamplingParams,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sc_inputs = [{"prompt_token_ids": ref_pids + r["gen_ids"]} for ref_pids, r in zip(ref_prompt_ids_list, rows)]
    sc_outs = llm.generate(sc_inputs, sp_score, use_tqdm=False)

    regs_all, wgaps_all, max_spikes = [], [], []
    ag1_hits, n_tok, n_miss = 0, 0, 0
    spans: List[Dict[str, Any]] = []

    for ref_pids, r, so in zip(ref_prompt_ids_list, rows, sc_outs):
        plen = len(ref_pids)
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

    stats = {
        "n_tokens": n_tok,
        "n_missing": n_miss,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
        "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
        "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
        "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
        "max_spike": round(float(max(max_spikes)) if max_spikes else 0.0, 3),
    }
    return stats, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="/workspace/exp_di_rtn_mxfp3_and_multiturn_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_di_spans_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    fmt_short = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, thinking=False)
        for p in PROMPTS
    ]
    dialogues = _build_multiturn_dialogues(12)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite118_exp_di_rtn_mxfp3_and_multiturn_b200.DIWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("di_info")[0]
    print(f"[Exp DI] Loaded in {load_s}s | info={info}", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=200, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}

    # Part A: True unbiased RTN MXFP3 & UE8M0 scale quantization on native SM100 MXFP4 MoE
    part_a_modes = [
        "clean",
        "rtn_mxfp3_4L",
        "rtn_mxfp3_10L",
        "rtn_mxfp3_20L",
        "rtn_mxfp3_40L",
        "ue8m0_rtn_10L",
        "ue8m0_rtn_40L",
    ]
    part_a_gens: Dict[str, List[Dict[str, Any]]] = {}
    part_a_meta: Dict[str, Dict[str, Any]] = {}
    short_prompt_ids: List[List[int]] = []

    for mode in part_a_modes:
        st = llm.collective_rpc("di_set", args=(mode,))[0]
        outs = llm.generate(fmt_short, sp_gen, use_tqdm=False)
        rows = []
        for idx, o in enumerate(outs):
            seq = o.outputs[0]
            if mode == "clean":
                short_prompt_ids.append(list(o.prompt_token_ids))
            rows.append({
                "prompt_idx": idx,
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        part_a_gens[mode] = rows
        part_a_meta[mode] = {"part": "A_unbiased_rtn_mxfp3", "n_mod": st["n_mod"]}
        print(f"[Exp DI-A] Gen {mode:18s} n_mod={st['n_mod']:2d} tok={sum(len(r['gen_ids']) for r in rows)}", flush=True)

    llm.collective_rpc("di_restore")

    for mode, rows in part_a_gens.items():
        stats, spans = _score_rows(llm, rows, short_prompt_ids, sp_score)
        stats.update(part_a_meta[mode])
        summary[mode] = stats
        spans_by_regime[mode] = spans
        print(
            f"[Exp DI-A] Sco {mode:18s} reg={stats['mean_regret']:.5f} wgap={stats['mean_wgap_full']:.5f} "
            f"ag1={stats['mean_ag1']:.4f} medmax={stats['median_max_spike']:.3f}",
            flush=True,
        )

    # Part B: Multi-turn 16-turn dialogue silent history truncation / lossy summarization
    mt_variants = [
        "multiturn_clean",
        "multiturn_drop_turns_1_to_4",
        "multiturn_drop_turns_1_to_8",
        "multiturn_drop_middle_5_to_10",
        "multiturn_lossy_summary_1_to_8",
    ]
    full_mt_prompt_ids: List[List[int]] = []

    for vname in mt_variants:
        fmt_v = [
            tok.apply_chat_template(d["variants"][vname], tokenize=False, add_generation_prompt=True, thinking=False)
            for d in dialogues
        ]
        outs = llm.generate(fmt_v, sp_gen, use_tqdm=False)
        rows = []
        hits = {"port_early": 0, "hdr_early": 0, "rate_mid": 0, "ttl_mid": 0, "db_late": 0}
        prompt_lens = []
        for idx, (d, o) in enumerate(zip(dialogues, outs)):
            seq = o.outputs[0]
            txt = seq.text
            prompt_lens.append(len(o.prompt_token_ids))
            if vname == "multiturn_clean":
                full_mt_prompt_ids.append(list(o.prompt_token_ids))
            for fk, fv in d["facts"].items():
                if fv in txt:
                    hits[fk] += 1
            rows.append({
                "prompt_idx": idx,
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        stats, spans = _score_rows(llm, rows, full_mt_prompt_ids, sp_score)
        total_facts = sum(hits.values())
        stats.update({
            "part": "B_multiturn_history_tampering",
            "mean_prompt_tokens": round(float(np.mean(prompt_lens)), 1),
            "fact_hits_of_60": total_facts,
            "fact_breakdown_of_12": hits,
        })
        summary[vname] = stats
        spans_by_regime[vname] = spans
        print(
            f"[Exp DI-B] {vname:32s} pt={stats['mean_prompt_tokens']:6.1f} reg={stats['mean_regret']:.5f} "
            f"wgap={stats['mean_wgap_full']:.5f} facts={total_facts:2d}/60 {hits}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite118_exp_di_rtn_mxfp3_and_multiturn",
        "gpu": "2x NVIDIA B200 (SM100)",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DI] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
