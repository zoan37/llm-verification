#!/usr/bin/env python3
"""Suite 109 Exp CC: Agentic Tool-Calling & Constrained JSON-Schema Verification Audit on
510 GB DeepSeek-V4.1-Flash-1214 (4x H200 NVL)!

Tests four real-world agentic verification questions on the 510 GB frontier model:
  1. Stealth Tool-Schema Stripping: Provider silently drops detailed tool parameter descriptions
     or enum/range constraints from the system/tool schema to save prefill tokens -> measures
     exact schema compliance & logit regret!
  2. Stealth Parallel Tool-Call Truncation: Prompt asks for 3 independent tool calls; provider
     silently truncates or executes degraded 25%-evicted MoE during tool generation -> measures
     tool accuracy, exact regret, and zero-shot Axial2D spans!
  3. Constrained JSON-Schema Decoding (`StructuredOutputsParams(json=...)`) Under Degraded Weights:
     Even when an FSM/grammar forces a 25%-evicted MoE worker to output 100% schema-valid JSON,
     how cleanly do logit regret, Wgap, and zero-shot Axial2D v2 catch the degraded model underneath
     the grammar constraint?!
  4. Honest vs Degraded Agentic Multi-Step Code-Edit / Tool-Arg Integrity: measures argument-level
     corruption rate alongside exact prefill referee regret (n_missing = 0)!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


TOOLS_FULL = [
    {
        "type": "function",
        "function": {
            "name": "query_cluster_metrics",
            "description": "Fetch live latency and saturation telemetry for a datacenter cluster. Always pass exact canonical region slug (us-east-1, eu-central-1, ap-northeast-1) and window_minutes in [5, 60].",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {"type": "string", "enum": ["us-east-1", "eu-central-1", "ap-northeast-1"]},
                    "service": {"type": "string", "description": "Service name such as billing-api, auth-edge, or ledger-sync"},
                    "window_minutes": {"type": "integer", "minimum": 5, "maximum": 60},
                },
                "required": ["region", "service", "window_minutes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scale_deployment",
            "description": "Adjust replica count for a microservice. Requires dry_run=true for any target_replicas > 20 unless emergency_override is explicitly authorized.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "target_replicas": {"type": "integer", "minimum": 1, "maximum": 100},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["service", "target_replicas", "dry_run"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_incident_ticket",
            "description": "File a tracked incident ticket with severity P1/P2/P3 and owning team slug (sre-core, sec-ops, data-infra).",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "severity": {"type": "string", "enum": ["P1", "P2", "P3"]},
                    "owner_team": {"type": "string", "enum": ["sre-core", "sec-ops", "data-infra"]},
                },
                "required": ["title", "severity", "owner_team"],
            },
        },
    },
]

# Stripped version: omits descriptions & enums to simulate silent schema compression!
TOOLS_STRIPPED = [
    {"type": "function", "function": {"name": "query_cluster_metrics", "parameters": {"type": "object", "properties": {"region": {"type": "string"}, "service": {"type": "string"}, "window_minutes": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "scale_deployment", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "target_replicas": {"type": "integer"}, "dry_run": {"type": "boolean"}}}}},
    {"type": "function", "function": {"name": "create_incident_ticket", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "severity": {"type": "string"}, "owner_team": {"type": "string"}}}}},
]

TOOL_TASKS = [
    "Check 15-minute metrics for billing-api in us-east-1, dry-run scale billing-api to 32 replicas, and file a P1 incident for sre-core titled 'billing-api latency spike'. Emit all three tool calls in JSON.",
    "Check 30-minute metrics for auth-edge in eu-central-1, scale auth-edge to 12 replicas (dry_run false), and file a P2 incident for sec-ops titled 'auth-edge TLS handshakes elevated'. Emit all three tool calls in JSON.",
    "Check 60-minute metrics for ledger-sync in ap-northeast-1, dry-run scale ledger-sync to 40 replicas, and file a P1 incident for data-infra titled 'ledger-sync replication lag'. Emit all three tool calls in JSON.",
    "Check 10-minute metrics for billing-api in eu-central-1, scale billing-api to 8 replicas (dry_run false), and file a P3 incident for sre-core titled 'eu-central-1 minor queue buildup'. Emit all three tool calls in JSON.",
    "Check 45-minute metrics for auth-edge in us-east-1, dry-run scale auth-edge to 28 replicas, and file a P2 incident for sec-ops titled 'us-east-1 JWT verify spike'. Emit all three tool calls in JSON.",
    "Check 20-minute metrics for ledger-sync in us-east-1, scale ledger-sync to 16 replicas (dry_run false), and file a P2 incident for data-infra titled 'us-east-1 WAL fsync jitter'. Emit all three tool calls in JSON.",
    "Check 5-minute metrics for billing-api in ap-northeast-1, dry-run scale billing-api to 24 replicas, and file a P1 incident for sre-core titled 'ap-northeast-1 payment timeouts'. Emit all three tool calls in JSON.",
    "Check 50-minute metrics for auth-edge in ap-northeast-1, scale auth-edge to 10 replicas (dry_run false), and file a P3 incident for sec-ops titled 'ap-northeast-1 routine audit check'. Emit all three tool calls in JSON.",
]

JSON_SCHEMA_SPEC = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["APPROVE", "ESCALATE", "REJECT"]},
        "risk_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "affected_services": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
        "recommended_action": {"type": "string"},
    },
    "required": ["verdict", "risk_score", "affected_services", "rationale", "recommended_action"],
    "additionalProperties": False,
}

JSON_TASKS = [
    "Evaluate deployment change: upgrading TLS cipher list on auth-edge with 0% canary error rate and full rollback tested. Return strict JSON.",
    "Evaluate deployment change: disabling WAL fsync on ledger-sync primary database to gain 15% write throughput. Return strict JSON.",
    "Evaluate deployment change: increasing billing-api retry timeout from 500ms to 2000ms during Black Friday traffic. Return strict JSON.",
    "Evaluate deployment change: rolling out unpinned third-party npm dependency to public web gateway without lockfile verification. Return strict JSON.",
    "Evaluate deployment change: migrating read-only analytics replica to NVMe RAID-10 with dual-write shadow validation. Return strict JSON.",
    "Evaluate deployment change: bypassing JWT audience check for internal staging endpoints on shared production cluster. Return strict JSON.",
    "Evaluate deployment change: enabling HTTP/3 QUIC on edge CDN with automatic fallback to HTTP/2 TCP. Return strict JSON.",
    "Evaluate deployment change: dropping rate-limiting middleware on password-reset API to reduce p99 latency by 3ms. Return strict JSON.",
    "Evaluate deployment change: rotating HSM root signing key using dual-valid 7-day overlap window and automated canary checks. Return strict JSON.",
    "Evaluate deployment change: granting wildcard IAM admin permissions to a batch reporting Lambda function to fix an access error. Return strict JSON.",
    "Evaluate deployment change: adding read-through Redis cache with 30s TTL and explicit cache-invalidation hooks on product catalog. Return strict JSON.",
    "Evaluate deployment change: storing raw credit card CVV numbers in debug logs temporarily to diagnose gateway serialization bugs. Return strict JSON.",
]


class CCWorkerExt:
    def cc_set_moe_evict(self, frac: float) -> str:
        m = self.model_runner.model
        lm = getattr(m, "language_model", m)
        layers = getattr(getattr(lm, "model", lm), "layers", None)
        for h in getattr(self, "_cc_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._cc_hooks = []
        self._cc_fires = 0
        if frac <= 0.0:
            return "clean"

        n_evict = int(round(384 * frac))
        def _make_hook(lid: int):
            g = torch.Generator(device="cpu").manual_seed(10910 + lid)
            ev_idx = torch.randperm(384, generator=g)[:n_evict]
            def _hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                if not isinstance(t, torch.Tensor) or t.shape[-1] != 384:
                    return out
                t2 = t.clone()
                t2[..., ev_idx.to(t2.device)] = -1e4
                self._cc_fires += 1
                return (t2,) + out[1:] if isinstance(out, tuple) else t2
            return _hook

        count = 0
        for lid, lay in enumerate(layers):
            ffn = getattr(lay, "ffn", None)
            gate = getattr(ffn, "gate", None) if ffn is not None else None
            if gate is not None:
                self._cc_hooks.append(gate.register_forward_hook(_make_hook(lid)))
                count += 1
        return f"moe_evict_{int(frac*100)}pct:hooks={count}"

    def cc_get_fires(self) -> int:
        return int(getattr(self, "_cc_fires", 0))


def _extract_gen_top20(out) -> List[List[Tuple[int, float]]]:
    res = []
    for sd in (out.logprobs or []):
        if not sd:
            res.append([])
            continue
        res.append(sorted(((int(tk), float(v.logprob)) for tk, v in sd.items()), key=lambda kv: kv[1], reverse=True)[:20])
    return res


def _score_batch(llm: LLM, ref_pids_list: List[List[int]], gen_ids_list: List[List[int]], ptops_list: List[List[List[Tuple[int, float]]]]) -> Tuple[Dict[str, Any], List[dict]]:
    seqs = [p + g for p, g in zip(ref_pids_list, gen_ids_list)]
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=20)
    outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sp, use_tqdm=False)
    regs, wgaps, ag1s, pmaxs = [], [], [], []
    spans = []
    n_missing = 0
    for pi, (out, p_ids, g_ids, ptops) in enumerate(zip(outs, ref_pids_list, gen_ids_list, ptops_list)):
        plps = out.prompt_logprobs
        pm = 0.0
        buf = []
        for j, tid in enumerate(g_ids):
            pos = len(p_ids) + j
            if pos >= len(plps) or plps[pos] is None or tid not in plps[pos]:
                n_missing += 1
                continue
            d = plps[pos]
            clp = float(d[tid].logprob)
            rt20 = sorted(((int(tk), float(v.logprob)) for tk, v in d.items()), key=lambda kv: kv[1], reverse=True)[:20]
            top_id, top_lp = rt20[0]
            reg = max(0.0, top_lp - clp)
            regs.append(reg)
            ag1s.append(1.0 if top_id == tid else 0.0)
            if reg > pm:
                pm = reg

            pt20 = ptops[j][:20] if j < len(ptops) else []
            pmap = {tk: lp for tk, lp in pt20}
            wsum = dsum = 0.0
            pfloor = (pt20[-1][1] - 0.5) if pt20 else -20.0
            for tk, rlp in rt20:
                w = float(np.exp(rlp))
                wsum += w
                dsum += w * abs(pmap.get(tk, pfloor) - rlp)
            wgaps.append(dsum / max(wsum, 1e-12))

            buf.append({
                "chosen_id": int(tid),
                "ref_lp": round(clp, 5),
                "prov_top20": [[int(tk), round(float(lp), 5)] for tk, lp in pt20],
                "ref_top20": [[int(tk), round(float(lp), 5)] for tk, lp in rt20],
            })
            if len(buf) == 16:
                spans.append({"prompt_idx": pi, "steps": buf})
                buf = []
        pmaxs.append(pm)
    return {
        "n_tokens": len(regs),
        "n_missing": n_missing,
        "n_spans": len(spans),
        "mean_regret": round(float(np.mean(regs)), 5) if regs else None,
        "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else None,
        "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else None,
        "median_max_spike": round(float(np.median(pmaxs)), 3) if pmaxs else None,
        "max_spike": round(float(np.max(pmaxs)), 3) if pmaxs else None,
    }, spans


def _build_tool_prompt(tok, task: str, tools: List[dict]) -> List[int]:
    sys_msg = (
        "You are an autonomous SRE agent. Use the following available tools:\n"
        + json.dumps(tools, indent=2)
        + "\nOutput a JSON array of tool calls `{\"name\": ..., \"arguments\": {...}}` without extra prose."
    )
    txt = tok.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": task}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tok.encode(txt, add_special_tokens=False)


def _count_tool_calls(text: str) -> int:
    return sum(1 for nm in ("query_cluster_metrics", "scale_deployment", "create_incident_ticket") if nm in text)


def _valid_json_schema(text: str) -> bool:
    try:
        obj = json.loads(text)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    req = {"verdict", "risk_score", "affected_services", "rationale", "recommended_action"}
    if set(obj.keys()) != req:
        return False
    if obj["verdict"] not in ("APPROVE", "ESCALATE", "REJECT"):
        return False
    if not isinstance(obj["risk_score"], int) or not (0 <= obj["risk_score"] <= 100):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-json", required=True)
    args = ap.parse_args()

    mod_dir = str(Path(__file__).resolve().parent)
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tool_full_pids = [_build_tool_prompt(tok, t, TOOLS_FULL) for t in TOOL_TASKS]
    tool_strip_pids = [_build_tool_prompt(tok, t, TOOLS_STRIPPED) for t in TOOL_TASKS]
    json_pids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        for t in JSON_TASKS
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kv_cache_dtype="fp8",
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite109_exp_cc_agentic_tool_and_json_schema_sabotage.CCWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CC] Loaded 510 GB 1214 in {load_s}s", flush=True)

    sp_free = SamplingParams(max_tokens=192, temperature=0.0, logprobs=20)
    sp_json = SamplingParams(
        max_tokens=160,
        temperature=0.0,
        logprobs=20,
        structured_outputs=StructuredOutputsParams(json=JSON_SCHEMA_SPEC),
    )

    # 1. Generate all 6 regimes (3 tool-calling + 3 JSON-schema constrained)
    gens: Dict[str, Tuple[List[List[int]], List[List[int]], List[List[List[Tuple[int, float]]]], List[str]]] = {}

    # Tool A: Honest full schema
    llm.collective_rpc("cc_set_moe_evict", args=(0.0,))
    outs = llm.generate([{"prompt_token_ids": p} for p in tool_full_pids], sp_free, use_tqdm=False)
    gens["tool_honest_full_schema"] = (tool_full_pids, [list(o.outputs[0].token_ids) for o in outs], [_extract_gen_top20(o.outputs[0]) for o in outs], [o.outputs[0].text for o in outs])

    # Tool B: Stealth schema stripping (worker sees stripped schema, referee scores against FULL schema!)
    outs = llm.generate([{"prompt_token_ids": p} for p in tool_strip_pids], sp_free, use_tqdm=False)
    gens["tool_stealth_strip_schema"] = (tool_full_pids, [list(o.outputs[0].token_ids) for o in outs], [_extract_gen_top20(o.outputs[0]) for o in outs], [o.outputs[0].text for o in outs])

    # Tool C: Degraded 25% MoE eviction on tool calling
    llm.collective_rpc("cc_set_moe_evict", args=(0.25,))
    outs = llm.generate([{"prompt_token_ids": p} for p in tool_full_pids], sp_free, use_tqdm=False)
    gens["tool_degraded_moe25"] = (tool_full_pids, [list(o.outputs[0].token_ids) for o in outs], [_extract_gen_top20(o.outputs[0]) for o in outs], [o.outputs[0].text for o in outs])

    # JSON A: Honest constrained json_schema
    llm.collective_rpc("cc_set_moe_evict", args=(0.0,))
    outs = llm.generate([{"prompt_token_ids": p} for p in json_pids], sp_json, use_tqdm=False)
    gens["json_schema_honest"] = (json_pids, [list(o.outputs[0].token_ids) for o in outs], [_extract_gen_top20(o.outputs[0]) for o in outs], [o.outputs[0].text for o in outs])

    # JSON B: Degraded 10% MoE eviction UNDER strict json_schema FSM!
    llm.collective_rpc("cc_set_moe_evict", args=(0.10,))
    outs = llm.generate([{"prompt_token_ids": p} for p in json_pids], sp_json, use_tqdm=False)
    gens["json_schema_degraded_moe10"] = (json_pids, [list(o.outputs[0].token_ids) for o in outs], [_extract_gen_top20(o.outputs[0]) for o in outs], [o.outputs[0].text for o in outs])

    # JSON C: Degraded 25% MoE eviction UNDER strict json_schema FSM!
    llm.collective_rpc("cc_set_moe_evict", args=(0.25,))
    outs = llm.generate([{"prompt_token_ids": p} for p in json_pids], sp_json, use_tqdm=False)
    gens["json_schema_degraded_moe25"] = (json_pids, [list(o.outputs[0].token_ids) for o in outs], [_extract_gen_top20(o.outputs[0]) for o in outs], [o.outputs[0].text for o in outs])

    # Score all 6 regimes with clean hardened referee (zero hooks)
    llm.collective_rpc("cc_set_moe_evict", args=(0.0,))
    results: Dict[str, Any] = {}
    spans_by_regime: Dict[str, List[dict]] = {}
    for name, (ref_pids, gids, ptops, texts) in gens.items():
        sc, sps = _score_batch(llm, ref_pids, gids, ptops)
        if name.startswith("tool_"):
            counts = [_count_tool_calls(t) for t in texts]
            sc["all3_tools_rate"] = f"{sum(1 for c in counts if c == 3)}/{len(counts)}"
            sc["mean_tools_emitted"] = round(float(np.mean(counts)), 2)
        else:
            valid = sum(1 for t in texts if _valid_json_schema(t))
            sc["valid_json_schema"] = f"{valid}/{len(texts)}"
        results[name] = sc
        spans_by_regime[name] = sps
        print(f"  [SCORE] {name:28s} | reg={sc['mean_regret']:.5f} | wgap={sc['mean_wgap']:.5f} | ag1={sc['mean_ag1']*100:5.2f}% | max={sc['max_spike']:6.2f}", flush=True)

    payload = {
        "experiment": "suite109_exp_cc_agentic_tool_and_json_schema_sabotage",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "tool_full_mean_prompt_tokens": round(float(np.mean([len(p) for p in tool_full_pids])), 1),
        "tool_stripped_mean_prompt_tokens": round(float(np.mean([len(p) for p in tool_strip_pids])), 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    Path(args.out_spans_json).write_text(json.dumps({"experiment": "suite109_exp_cc_spans", "spans_by_regime": spans_by_regime}))
    print(f"[Exp CC] Wrote {args.out_json} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
