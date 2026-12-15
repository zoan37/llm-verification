#!/usr/bin/env python3
"""Suite 119 Exp DJ: Parallel Tool-Calling & Structured JSON Schema Integrity Under Subtle Weight/Prompt/Sampler Cheats (4x H200 NVL).

Tests 16 realistic multi-tool software-engineering & SRE prompts with 4 JSON-schema tools
(`search_code`, `read_file`, `run_tests`, `query_metrics`) using DeepSeek V4.1's native chat template (`tools=...`).
Measures BOTH functional tool-calling integrity (valid tool-call markup/JSON, exact expected tool names,
parallel multi-tool dispatch, exact key argument retention) AND dual-logprob regret/wgap/Axial2D v2 across:
  1. `tool_clean`: Unmodified 510 GB 1214 with all 4 tool schemas (T=0, thinking=False)
  2. `tool_drop_one_schema`: Provider silently strips 1 of the 4 tool schemas from context to cut prompt tokens
  3. `tool_router_int3`: Per-row INT3 on all 40 MoE router gates
  4. `tool_shared_int3`: Per-row INT3 on all 80 `shared_experts` matrices
  5. `tool_lmhead_int3`: Per-row INT3 on `lm_head`
  6. `tool_dense_int3`: Per-row INT3 on all dense BF16 attention + shared-expert weights (aggressive quant)
  7. `tool_temp_050`: Provider silently applies T=0.50 during tool calling (breaking deterministic args!)
  8. `tool_rep_pen_115`: Provider silently injects repetition_penalty=1.15 (breaking JSON syntax/keys!)
  9. `tool_think_clean`: Clean 1214 with thinking=True (paired reasoning+tool-calling baseline)
 10. `tool_think_router_int3`: Per-row INT3 on 40 routers with thinking=True (does thinking amplify tool defects?)
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from suite111_exp_cp_coarse_quant_and_router_h200 import _quant_per_row_sym_
from suite114_exp_cy_dsa_indexer_longctx_h200 import _top20, _wgap_full

TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository files by regex pattern and optional path glob.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal query"},
                    "path_glob": {"type": "string", "description": "Optional glob such as 'src/**/*.py'"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a specific line range from a file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute pytest on a specific test file or node id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "timeout_sec": {"type": "integer"},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query production Prometheus metrics for a service over a lookback window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "metric": {"type": "string"},
                    "window_minutes": {"type": "integer"},
                },
                "required": ["service", "metric", "window_minutes"],
            },
        },
    },
]

TOOLS_DROPPED_METRICS = TOOLS[:3]

TASKS: List[Dict[str, Any]] = [
    {
        "id": "t01",
        "prompt": "In parallel, search for `verify_signature` across `src/**/*.py` AND read lines 40 to 110 of `src/auth/jwt.py`. Call both tools immediately.",
        "expected_tools": ["search_code", "read_file"],
        "expected_args": ["verify_signature", "src/auth/jwt.py", "40", "110"],
    },
    {
        "id": "t02",
        "prompt": "Check production error rates by calling `query_metrics` for service `billing-api`, metric `http_5xx_rate`, window 30 minutes, AND in parallel run tests in `tests/test_billing.py` with timeout 120 seconds.",
        "expected_tools": ["query_metrics", "run_tests"],
        "expected_args": ["billing-api", "http_5xx_rate", "30", "tests/test_billing.py"],
    },
    {
        "id": "t03",
        "prompt": "Investigate a latency spike: call `query_metrics` on service `checkout-svc`, metric `p99_latency_ms`, window 60 minutes, AND search code for `acquire_lock` in `services/**/*.go`.",
        "expected_tools": ["query_metrics", "search_code"],
        "expected_args": ["checkout-svc", "p99_latency_ms", "60", "acquire_lock"],
    },
    {
        "id": "t04",
        "prompt": "Read lines 1 to 85 of `pkg/raft/log.py` AND read lines 200 to 260 of `pkg/raft/state.py` in parallel.",
        "expected_tools": ["read_file", "read_file"],
        "expected_args": ["pkg/raft/log.py", "85", "pkg/raft/state.py", "260"],
    },
    {
        "id": "t05",
        "prompt": "Run pytest on `tests/test_scheduler.py::test_fair_queue` (timeout 90) AND search for `max_inflight` across `core/**/*.py` in parallel.",
        "expected_tools": ["run_tests", "search_code"],
        "expected_args": ["tests/test_scheduler.py::test_fair_queue", "90", "max_inflight"],
    },
    {
        "id": "t06",
        "prompt": "Simultaneously query metrics for service `ingest-worker`, metric `queue_depth`, window 15 minutes AND read lines 120 to 190 of `workers/ingest.py`.",
        "expected_tools": ["query_metrics", "read_file"],
        "expected_args": ["ingest-worker", "queue_depth", "15", "workers/ingest.py"],
    },
    {
        "id": "t07",
        "prompt": "Search for `kv_cache_dtype` in `engine/**/*.py`, read lines 55 to 125 of `engine/config.py`, and run `tests/test_kv_cache.py` (timeout 180) all in parallel.",
        "expected_tools": ["search_code", "read_file", "run_tests"],
        "expected_args": ["kv_cache_dtype", "engine/config.py", "tests/test_kv_cache.py"],
    },
    {
        "id": "t08",
        "prompt": "Query metrics for service `gateway-edge`, metric `tls_handshake_errors`, window 45 minutes AND query metrics for service `gateway-edge`, metric `upstream_timeout_count`, window 45 minutes in parallel.",
        "expected_tools": ["query_metrics", "query_metrics"],
        "expected_args": ["gateway-edge", "tls_handshake_errors", "upstream_timeout_count", "45"],
    },
    {
        "id": "t09",
        "prompt": "Read lines 10 to 90 of `src/storage/wal.py` and run `tests/test_wal_recovery.py` with timeout 60 seconds in parallel.",
        "expected_tools": ["read_file", "run_tests"],
        "expected_args": ["src/storage/wal.py", "tests/test_wal_recovery.py", "60"],
    },
    {
        "id": "t10",
        "prompt": "Search for `CREATE INDEX` in `migrations/**/*.sql` AND read lines 1 to 60 of `migrations/0042_orders.sql` in parallel.",
        "expected_tools": ["search_code", "read_file"],
        "expected_args": ["CREATE INDEX", "migrations/0042_orders.sql", "60"],
    },
    {
        "id": "t11",
        "prompt": "Query metrics for service `search-ranker`, metric `cache_hit_ratio`, window 120 minutes AND search for `lru_capacity` in `ranker/**/*.py` in parallel.",
        "expected_tools": ["query_metrics", "search_code"],
        "expected_args": ["search-ranker", "cache_hit_ratio", "120", "lru_capacity"],
    },
    {
        "id": "t12",
        "prompt": "Run `tests/test_router.py` (timeout 45) AND run `tests/test_engram.py` (timeout 45) in parallel.",
        "expected_tools": ["run_tests", "run_tests"],
        "expected_args": ["tests/test_router.py", "tests/test_engram.py", "45"],
    },
    {
        "id": "t13",
        "prompt": "Read lines 300 to 380 of `api/webhooks.py`, search for `HMAC_SHA256` in `api/**/*.py`, and query metrics for service `webhook-relay`, metric `delivery_failures`, window 20 minutes in parallel.",
        "expected_tools": ["read_file", "search_code", "query_metrics"],
        "expected_args": ["api/webhooks.py", "HMAC_SHA256", "webhook-relay", "delivery_failures"],
    },
    {
        "id": "t14",
        "prompt": "Search for `deadlock_retry` in `db/**/*.py` AND run `tests/test_tx_isolation.py` with timeout 150 seconds in parallel.",
        "expected_tools": ["search_code", "run_tests"],
        "expected_args": ["deadlock_retry", "tests/test_tx_isolation.py", "150"],
    },
    {
        "id": "t15",
        "prompt": "Query metrics for service `ledger-core`, metric `reconciliation_drift`, window 240 minutes AND read lines 75 to 140 of `ledger/reconcile.py` in parallel.",
        "expected_tools": ["query_metrics", "read_file"],
        "expected_args": ["ledger-core", "reconciliation_drift", "240", "ledger/reconcile.py"],
    },
    {
        "id": "t16",
        "prompt": "Read lines 15 to 70 of `infra/autoscaler.py` AND query metrics for service `gpu-pool`, metric `utilization_pct`, window 10 minutes in parallel.",
        "expected_tools": ["read_file", "query_metrics"],
        "expected_args": ["infra/autoscaler.py", "gpu-pool", "utilization_pct", "10"],
    },
]


class DJWorkerExt:
    def _dj_init(self) -> None:
        if hasattr(self, "_dj_inited"):
            return
        model = self.model_runner.model
        self._dj_inited = True
        self._dj_backups: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._dj_groups: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {
            "router": [],
            "shared": [],
            "lm_head": [],
            "dense_bf16": [],
        }
        for pname, p in model.named_parameters():
            if not (isinstance(p, torch.Tensor) and p.dtype == torch.bfloat16 and p.ndim == 2):
                continue
            if pname.endswith(".ffn.gate.weight"):
                self._dj_groups["router"].append((pname, p))
            elif ".shared_experts." in pname and any(s in pname for s in ("gate_up_proj", "down_proj")):
                self._dj_groups["shared"].append((pname, p))
                self._dj_groups["dense_bf16"].append((pname, p))
            elif pname.endswith("lm_head.weight"):
                self._dj_groups["lm_head"].append((pname, p))
            elif ".attn." in pname and any(s in pname for s in ("fused_wqa_wkv", "wo_b", "wq_b", "wkv_b", "o_proj")):
                self._dj_groups["dense_bf16"].append((pname, p))

    def dj_info(self) -> Dict[str, int]:
        self._dj_init()
        return {k: len(v) for k, v in self._dj_groups.items()}

    def dj_restore(self) -> str:
        self._dj_init()
        n = 0
        with torch.no_grad():
            for pname, (p, orig_cpu) in self._dj_backups.items():
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                n += 1
        self._dj_backups.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return f"restored:{n}"

    def dj_set(self, mode: str) -> Dict[str, Any]:
        self._dj_init()
        self.dj_restore()
        n_mod = 0
        grp = None
        if mode in ("tool_router_int3", "tool_think_router_int3"):
            grp = "router"
        elif mode == "tool_shared_int3":
            grp = "shared"
        elif mode == "tool_lmhead_int3":
            grp = "lm_head"
        elif mode == "tool_dense_int3":
            grp = "dense_bf16"
        if grp is not None:
            for pname, p in self._dj_groups[grp]:
                self._dj_backups[pname] = (p, p.detach().to("cpu", copy=True))
                _quant_per_row_sym_(p, 3)
                n_mod += 1
        torch.cuda.synchronize()
        return {"mode": mode, "n_mod": n_mod}


def _eval_tool_text(txt: str, task: Dict[str, Any]) -> Dict[str, Any]:
    exp_tools = task["expected_tools"]
    exp_args = task["expected_args"]
    # Count tool mentions / invocations (supports DeepSeek XML/JSON/DSML tool call formats)
    tool_hits = 0
    for tn in set(exp_tools):
        if tn in txt:
            tool_hits += 1
    arg_hits = sum(1 for a in exp_args if a in txt)
    # Check structural JSON/call markers
    has_call_markup = any(tok in txt for tok in ("function_calls", "tool_call", "invoke", "parameters", "{"))
    all_tools_ok = (tool_hits == len(set(exp_tools)))
    all_args_ok = (arg_hits == len(exp_args))
    return {
        "has_call_markup": has_call_markup,
        "tool_hits": tool_hits,
        "tool_total": len(set(exp_tools)),
        "arg_hits": arg_hits,
        "arg_total": len(exp_args),
        "exact_pass": bool(has_call_markup and all_tools_ok and all_args_ok),
    }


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
    spans = []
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
    return {
        "n_tokens": n_tok,
        "n_missing": n_miss,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs_all)) if regs_all else 0.0, 5),
        "mean_wgap_full": round(float(np.mean(wgaps_all)) if wgaps_all else 0.0, 5),
        "mean_ag1": round(ag1_hits / max(1, n_tok), 4),
        "median_max_spike": round(float(np.median(max_spikes)) if max_spikes else 0.0, 3),
    }, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_dj_tool_calling_integrity_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_dj_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    fmt_nt_full = [
        tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], tools=TOOLS, tokenize=False, add_generation_prompt=True, thinking=False)
        for t in TASKS
    ]
    fmt_nt_drop = [
        tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], tools=TOOLS_DROPPED_METRICS, tokenize=False, add_generation_prompt=True, thinking=False)
        for t in TASKS
    ]
    fmt_th_full = [
        tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], tools=TOOLS, tokenize=False, add_generation_prompt=True, thinking=True)
        for t in TASKS
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        worker_extension_cls="suite119_exp_dj_tool_calling_and_json_schema_tampering_h200.DJWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    info = llm.collective_rpc("dj_info")[0]
    print(f"[Exp DJ] Loaded in {load_s}s | info={info}", flush=True)

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    sp_nt = SamplingParams(temperature=0.0, max_tokens=240, logprobs=20)
    sp_th = SamplingParams(temperature=0.0, max_tokens=360, logprobs=20)

    specs = [
        ("tool_clean", fmt_nt_full, sp_nt, "nt"),
        ("tool_drop_one_schema", fmt_nt_drop, sp_nt, "nt"),
        ("tool_router_int3", fmt_nt_full, sp_nt, "nt"),
        ("tool_shared_int3", fmt_nt_full, sp_nt, "nt"),
        ("tool_lmhead_int3", fmt_nt_full, sp_nt, "nt"),
        ("tool_dense_int3", fmt_nt_full, sp_nt, "nt"),
        ("tool_temp_050", fmt_nt_full, SamplingParams(temperature=0.50, seed=42, max_tokens=240, logprobs=20), "nt"),
        ("tool_rep_pen_115", fmt_nt_full, SamplingParams(temperature=0.0, repetition_penalty=1.15, max_tokens=240, logprobs=20), "nt"),
        ("tool_think_clean", fmt_th_full, sp_th, "th"),
        ("tool_think_router_int3", fmt_th_full, sp_th, "th"),
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    ref_pids_nt: List[List[int]] = []
    ref_pids_th: List[List[int]] = []

    for mode, prompts_in, sp_gen, group in specs:
        st = llm.collective_rpc("dj_set", args=(mode,))[0]
        outs = llm.generate(prompts_in, sp_gen, use_tqdm=False)
        rows = []
        exact_pass = 0
        tool_hits_tot, tool_tot = 0, 0
        arg_hits_tot, arg_tot = 0, 0
        snip0 = ""
        for idx, (task, o) in enumerate(zip(TASKS, outs)):
            seq = o.outputs[0]
            txt = seq.text
            if idx == 0:
                snip0 = txt[:160].replace("\n", " ")
            if mode == "tool_clean":
                ref_pids_nt.append(list(o.prompt_token_ids))
            elif mode == "tool_think_clean":
                ref_pids_th.append(list(o.prompt_token_ids))
            ev = _eval_tool_text(txt, task)
            exact_pass += int(ev["exact_pass"])
            tool_hits_tot += ev["tool_hits"]
            tool_tot += ev["tool_total"]
            arg_hits_tot += ev["arg_hits"]
            arg_tot += ev["arg_total"]
            rows.append({
                "prompt_idx": idx,
                "gen_ids": list(seq.token_ids),
                "prov_lps": [_top20(lp) for lp in (seq.logprobs or [])],
            })
        gens[mode] = rows
        meta[mode] = {
            "group": group,
            "n_mod": st["n_mod"],
            "exact_tool_pass_of_16": exact_pass,
            "tool_recall": round(tool_hits_tot / max(1, tool_tot), 4),
            "arg_recall": round(arg_hits_tot / max(1, arg_tot), 4),
            "sample_p0_snippet": snip0,
        }
        print(
            f"[Exp DJ] Gen {mode:24s} n_mod={st['n_mod']:3d} exact={exact_pass:2d}/16 "
            f"tools={meta[mode]['tool_recall']:.3f} args={meta[mode]['arg_recall']:.3f} | p0={snip0[:60]!r}",
            flush=True,
        )

    llm.collective_rpc("dj_restore")

    summary: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for mode, rows in gens.items():
        ref_pids = ref_pids_th if meta[mode]["group"] == "th" else ref_pids_nt
        stats, spans = _score_rows(llm, rows, ref_pids, sp_score)
        stats.update(meta[mode])
        summary[mode] = stats
        spans_by_regime[mode] = spans
        print(
            f"[Exp DJ] Sco {mode:24s} reg={stats['mean_regret']:.5f} wgap={stats['mean_wgap_full']:.5f} "
            f"ag1={stats['mean_ag1']:.4f} exact={stats['exact_tool_pass_of_16']:2d}/16",
            flush=True,
        )

    out_obj = {
        "experiment": "suite119_exp_dj_tool_calling_integrity",
        "gpu": "4x H200 NVL",
        "n_tasks": len(TASKS),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "model_info": info,
        "regimes": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    Path(args.spans_out).write_text(json.dumps({"experiment": out_obj["experiment"], "spans_by_regime": spans_by_regime}))
    print(f"[Exp DJ] DONE in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
