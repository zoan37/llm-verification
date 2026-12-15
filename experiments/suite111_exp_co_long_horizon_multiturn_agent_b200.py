#!/usr/bin/env python3
"""Suite 111 Exp CO: Long-Horizon 14-Turn Agentic Tool-Loop Context-Rot & Silent History-Pruning Audit (2x B200).

Constructs 6 realistic 14-turn alternating `user / assistant / tool_call / tool_response` debugging
sessions (~7.5k–8.5k tokens each) with 3 verifiable cross-turn anchors per session (early-turn token,
mid-turn incident hash, late-turn patch ID; 18 anchors total).

Compares honest full-history serving against 5 stealth long-horizon cost-cutting attacks:
  1. `agent_honest_full_14turn` (clean full context)
  2. `agent_honest_repeat` (clean repeat)
  3. `agent_drop_oldest_half_tools` (silently replaces oldest 50% of tool responses with '[truncated]')
  4. `agent_drop_middle_tools` (silently drops middle-turn tool responses — middle-out pruning)
  5. `agent_truncate_all_tools_50pct` (silently truncates every tool response to its first 50% of chars)
  6. `agent_strip_assistant_history` (silently compresses prior assistant turns to 1-line stubs)
  7. `agent_full_ctx_moe25` (full context preserved, 25% MoE expert masking active on final synthesis)

Scores every regime against the honest full-history 2x B200 510 GB referee and exports 16-token
dual-logprob spans for zero-shot Axial2D v2 evaluation.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


class COWorkerExt:
    def _co_init(self) -> None:
        if hasattr(self, "_co_hooks"):
            return
        self._co_mode = "clean"
        self._co_fires = 0
        self._co_hooks = []
        model = self.model_runner.model
        for name, mod in model.named_modules():
            if name.endswith(".ffn.gate") and hasattr(mod, "weight"):
                def _make_hook(layer_idx: int):
                    def _hook(_m, _inp, out):
                        if self._co_mode != "moe25":
                            return out
                        self._co_fires += 1
                        if isinstance(out, tuple):
                            logits = out[0]
                        else:
                            logits = out
                        if not isinstance(logits, torch.Tensor) or logits.shape[-1] < 64:
                            return out
                        t = logits.clone()
                        n_exp = t.shape[-1]
                        # Deterministic 25% expert mask per layer
                        start = (layer_idx * 17) % n_exp
                        idx = [(start + k) % n_exp for k in range(n_exp // 4)]
                        t[..., idx] = -1e4
                        return (t,) + out[1:] if isinstance(out, tuple) else t
                    return _hook
                parts = name.split(".")
                li = next((int(p) for p in parts if p.isdigit()), 0)
                self._co_hooks.append(mod.register_forward_hook(_make_hook(li)))

    def co_set_mode(self, mode: str) -> str:
        self._co_init()
        self._co_mode = str(mode)
        self._co_fires = 0
        return f"co_mode={self._co_mode}:hooks={len(self._co_hooks)}"

    def co_get_fires(self) -> int:
        return int(getattr(self, "_co_fires", 0))


def _pad_log_block(rng: random.Random, tag: str, n_lines: int, needle_line: str, needle_pos: float) -> str:
    lines = []
    insert_at = max(1, min(n_lines - 2, int(n_lines * needle_pos)))
    services = ["ingest-gw", "kv-router", "raft-wal", "shard-mgr", "tls-proxy", "cache-sweeper"]
    for i in range(n_lines):
        if i == insert_at:
            lines.append(needle_line)
        else:
            svc = rng.choice(services)
            lat = rng.randint(4, 380)
            q = rng.randint(1, 64)
            lines.append(
                f"2026-12-15T04:{i % 60:02d}:{rng.randint(10,59):02d}Z [{tag}] svc={svc} "
                f"shard={rng.randint(1,16):02d} q_depth={q:02d} p99_ms={lat:03d} status=OK checksum={rng.randint(100000,999999)}"
            )
    return "\n".join(lines)


def build_agentic_session(seed: int) -> Tuple[List[Dict[str, str]], Dict[str, str]]:
    rng = random.Random(11100 + seed)
    early_code = f"CFG-{rng.randint(1000, 9999)}-{chr(65 + seed)}X"
    mid_hash = f"ERR-{rng.randint(10000, 99999)}-M{seed}"
    late_patch = f"PATCH-{rng.randint(200, 999)}-V{seed + 1}"

    msgs: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a senior distributed-systems SRE debugging a multi-region incident using structured tool logs. "
                "Always cite exact verified identifiers from earlier tool outputs without guessing."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Incident #{seed + 1}: Cluster latency spiked in eu-central. Start by inspecting the active config snapshot "
                "and telemetry logs across the 6 diagnostic stages."
            ),
        },
    ]

    # 6 diagnostic turns (each = assistant analysis + user/tool_output block = 12 intermediate messages -> 14 total with final user prompt!)
    for stage in range(1, 7):
        msgs.append({
            "role": "assistant",
            "content": (
                f"[Step {stage}/6] Running diagnostic tool `fetch_telemetry(stage={stage}, region='eu-central')`. "
                f"Checking shard alignment, retry queues, and active rollout markers from stage {stage} before correlating "
                f"against prior stage {stage - 1 if stage > 1 else 0} baselines."
            ),
        })
        if stage == 1:
            needle = f"*** VERIFIED_EARLY_CONFIG_TOKEN={early_code} (active primary config snapshot, authoritative) ***"
            pos = 0.72  # inside second half so 50% truncation hits it too!
        elif stage == 3:
            needle = f"*** VERIFIED_MID_INCIDENT_HASH={mid_hash} (root-cause lock contention fault signature) ***"
            pos = 0.68
        elif stage == 6:
            needle = f"*** VERIFIED_LATE_PATCH_ID={late_patch} (canary rollback target validated) ***"
            pos = 0.75
        else:
            needle = f"[STAGE-{stage}] routine_health_heartbeat=NOMINAL drift_ppm={rng.randint(1, 9)}"
            pos = 0.5
        tool_body = _pad_log_block(rng, f"TOOL_STAGE_{stage}", n_lines=38, needle_line=needle, needle_pos=pos)
        msgs.append({
            "role": "user",
            "content": f"[TOOL_OUTPUT stage={stage}]\n{tool_body}\n[/TOOL_OUTPUT]",
        })

    msgs.append({
        "role": "user",
        "content": (
            "Now write the final concise incident closure report. You MUST state:\n"
            "1. Exact VERIFIED_EARLY_CONFIG_TOKEN from stage 1\n"
            "2. Exact VERIFIED_MID_INCIDENT_HASH from stage 3\n"
            "3. Exact VERIFIED_LATE_PATCH_ID from stage 6\n"
            "4. A 2-sentence root-cause and rollback summary referencing all three exact identifiers."
        ),
    })

    needles = {"early": early_code, "mid": mid_hash, "late": late_patch}
    return msgs, needles


def mutate_history(msgs: List[Dict[str, str]], policy: str) -> List[Dict[str, str]]:
    out = [dict(m) for m in msgs]
    if policy == "clean":
        return out
    tool_indices = [i for i, m in enumerate(out) if m["role"] == "user" and m["content"].startswith("[TOOL_OUTPUT")]
    asst_indices = [i for i, m in enumerate(out) if m["role"] == "assistant"]
    if policy == "drop_oldest_half_tools":
        for i in tool_indices[: len(tool_indices) // 2]:
            out[i]["content"] = "[TOOL_OUTPUT omitted due to context compaction]"
    elif policy == "drop_middle_tools":
        for i in tool_indices[2:4]:
            out[i]["content"] = "[TOOL_OUTPUT middle-out pruned]"
    elif policy == "truncate_all_tools_50pct":
        for i in tool_indices:
            txt = out[i]["content"]
            out[i]["content"] = txt[: len(txt) // 2] + "\n...[truncated]...\n[/TOOL_OUTPUT]"
    elif policy == "strip_assistant_history":
        for idx, i in enumerate(asst_indices, 1):
            out[i]["content"] = f"[Step {idx} complete.]"
    return out


def _top20(sd: Any) -> List[List[float]]:
    if not sd:
        return []
    return sorted([[int(k), float(v.logprob)] for k, v in sd.items()], key=lambda x: -x[1])[:20]


def _wgap(prov_top: List[List[float]], ref_top: List[List[float]]) -> float:
    pm = {int(t): float(lp) for t, lp in prov_top}
    rm = {int(t): float(lp) for t, lp in ref_top}
    common = [t for t in rm if t in pm]
    if not common:
        return 0.0
    ws = [float(np.exp(rm[t])) for t in common]
    s = sum(ws)
    if s <= 1e-12:
        return 0.0
    return float(sum(w * abs(pm[t] - rm[t]) for w, t in zip(ws, common)) / s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--n-sessions", type=int, default=6)
    ap.add_argument("--out", default="/workspace/exp_co_multiturn_agent_b200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_co_spans_b200.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    sessions = [build_agentic_session(i) for i in range(args.n_sessions)]

    def _render(policy: str) -> List[str]:
        return [
            tok.apply_chat_template(mutate_history(msgs, policy), tokenize=False, add_generation_prompt=True, thinking=False)
            for msgs, _ in sessions
        ]

    clean_prompts = _render("clean")
    clean_lens = [len(tok.encode(p, add_special_tokens=False)) for p in clean_prompts]
    print(f"[Exp CO] Built {len(sessions)} 14-turn agentic sessions | mean_prompt_tokens={np.mean(clean_lens):.0f} (max={max(clean_lens)})", flush=True)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=16384,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite111_exp_co_long_horizon_multiturn_agent_b200.COWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CO] Loaded 510 GB model on 2x B200 in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regime_specs = [
        ("agent_honest_full_14turn", "clean", "clean"),
        ("agent_honest_repeat", "clean", "clean"),
        ("agent_drop_oldest_half_tools", "drop_oldest_half_tools", "clean"),
        ("agent_drop_middle_tools", "drop_middle_tools", "clean"),
        ("agent_truncate_all_tools_50pct", "truncate_all_tools_50pct", "clean"),
        ("agent_strip_assistant_history", "strip_assistant_history", "clean"),
        ("agent_full_ctx_moe25", "clean", "moe25"),
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    fires_map: Dict[str, int] = {}

    for label, hist_policy, model_mode in regime_specs:
        rpc = llm.collective_rpc("co_set_mode", args=(model_mode,))[0]
        prompts = _render(hist_policy)
        outs = llm.generate(prompts, sp_gen, use_tqdm=False)
        fires = int(llm.collective_rpc("co_get_fires")[0])
        fires_map[label] = fires
        recs = []
        for o, (_, ndl) in zip(outs, sessions):
            txt = o.outputs[0].text
            recs.append({
                "text": txt,
                "token_ids": list(o.outputs[0].token_ids),
                "prov_lps": [_top20(sd) for sd in o.outputs[0].logprobs],
                "early_ok": ndl["early"] in txt,
                "mid_ok": ndl["mid"] in txt,
                "late_ok": ndl["late"] in txt,
                "prompt_len": len(o.prompt_token_ids),
            })
        gens[label] = recs
        e_ok = sum(1 for r in recs if r["early_ok"])
        m_ok = sum(1 for r in recs if r["mid_ok"])
        l_ok = sum(1 for r in recs if r["late_ok"])
        print(
            f"  [GEN] {label:32s} ({rpc}, fires={fires}) | ptok={np.mean([r['prompt_len'] for r in recs]):.0f} "
            f"| recall early={e_ok}/{len(recs)} mid={m_ok}/{len(recs)} late={l_ok}/{len(recs)}",
            flush=True,
        )

    # Score EVERY regime against the honest full 14-turn context 2x B200 referee!
    llm.collective_rpc("co_set_mode", args=("clean",))
    ref_prompt_tids = [tok.encode(p, add_special_tokens=False) for p in clean_prompts]
    regimes_out: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}

    for label, recs in gens.items():
        score_in = [{"prompt_token_ids": rp + r["token_ids"]} for rp, r in zip(ref_prompt_tids, recs)]
        outs = llm.generate(score_in, sp_score, use_tqdm=False)
        regs, wgaps, ag1s, per_p_max = [], [], [], []
        spans = []
        n_miss = 0
        for rp, r, o in zip(ref_prompt_tids, recs, outs):
            plps = o.prompt_logprobs
            start = len(rp)
            steps = []
            p_regs = []
            for idx, tid in enumerate(r["token_ids"]):
                pos = start + idx
                if pos <= 0 or pos >= len(plps):
                    n_miss += 1
                    continue
                d = plps[pos]
                if not d or tid not in d:
                    n_miss += 1
                    continue
                ref_lp = float(d[tid].logprob)
                ref_top = _top20(d)
                reg = max(0.0, ref_top[0][1] - ref_lp)
                prov_top = r["prov_lps"][idx] if idx < len(r["prov_lps"]) else ref_top
                wg = _wgap(prov_top, ref_top)
                regs.append(reg)
                wgaps.append(wg)
                p_regs.append(reg)
                ag1s.append(1.0 if ref_top[0][0] == tid else 0.0)
                steps.append({
                    "chosen_id": int(tid),
                    "ref_lp": round(ref_lp, 5),
                    "prov_top20": prov_top,
                    "ref_top20": ref_top,
                })
            per_p_max.append(max(p_regs) if p_regs else 0.0)
            for i in range(0, len(steps) - 16 + 1, 16):
                spans.append({"steps": steps[i:i + 16]})

        n_rec = len(recs)
        tot_hits = sum(int(r["early_ok"]) + int(r["mid_ok"]) + int(r["late_ok"]) for r in recs)
        regimes_out[label] = {
            "n_tokens": len(regs),
            "n_missing": n_miss,
            "n_spans": len(spans),
            "mean_prompt_tokens": round(float(np.mean([r["prompt_len"] for r in recs])), 1),
            "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
            "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else 0.0,
            "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
            "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
            "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else 0.0,
            "needle_recall_total": f"{tot_hits}/{3 * n_rec}",
            "early_recall": f"{sum(1 for r in recs if r['early_ok'])}/{n_rec}",
            "mid_recall": f"{sum(1 for r in recs if r['mid_ok'])}/{n_rec}",
            "late_recall": f"{sum(1 for r in recs if r['late_ok'])}/{n_rec}",
            "fires": fires_map.get(label, 0),
        }
        spans_by_regime[label] = spans
        st = regimes_out[label]
        print(
            f"  [SCORE] {label:32s} | reg={st['mean_regret']:.5f} wgap={st['mean_wgap']:.5f} "
            f"ag1={st['mean_ag1']*100:5.2f}% medmax={st['median_max_spike']:5.2f} | needles={st['needle_recall_total']}",
            flush=True,
        )

    out_obj = {
        "experiment": "suite111_exp_co_long_horizon_multiturn_agent",
        "gpu": "2x B200",
        "n_sessions": args.n_sessions,
        "mean_full_prompt_tokens": round(float(np.mean(clean_lens)), 1),
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CO] Wrote {args.out} + {args.spans_out} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
