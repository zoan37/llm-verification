#!/usr/bin/env python3
"""Suite 103 Exp AB: Controlled Silent Context-Truncation & Middle-Drop Cheat Ladder at 32k on 510 GB.

Tests whether a single-pass 4x H200 NVL logit referee catches a provider silently dropping
25%-75% of a 32k-token prompt (head/tail sandwich, middle-drop, or last-8k truncation)
EVEN on natural synthesis prompts without synthetic needle passphrases!
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


def _make_32k_docs() -> List[dict]:
    """Build 6 deterministic ~28k-token structured engineering incident & policy logs:
    3 with an embedded critical fact in the middle (needle), and 3 pure multi-section synthesis prompts."""
    topics = [
        ("ab01_mid_needle_sec", "security", "AUTH-KEY-ROTATION-7741", True),
        ("ab02_mid_needle_net", "networking", "BGP-FLAP-ASN-64519", True),
        ("ab03_mid_needle_db",  "database", "WAL-CHECKPOINT-9082", True),
        ("ab04_synth_latency",  "latency", None, False),
        ("ab05_synth_storage",  "storage", None, False),
        ("ab06_synth_deploy",   "deployment", None, False),
    ]
    out = []
    for idx, (pid, dom, needle, is_needle) in enumerate(topics):
        rng = random.Random(9000 + idx)
        sections = []
        n_sec = 420
        mid = n_sec // 2
        for s in range(n_sec):
            lat = round(12.0 + rng.random() * 48.0, 1)
            err = round(rng.random() * 1.8, 2)
            node = f"{dom}-node-{s:03d}"
            line = (
                f"[Section {s:03d}] Timestamp 2026-12-{(s%28)+1:02d}T{(s%24):02d}:15Z | "
                f"Subsystem={dom} Host={node} p99_latency_ms={lat} error_rate_pct={err} "
                f"status={'NOMINAL' if err < 1.4 else 'WARN'}. "
                f"Routine telemetry check confirmed shard replication factor 3, checksum verified, "
                f"queue depth {rng.randint(4, 90)}, memory headroom {rng.randint(18, 64)} GiB."
            )
            if is_needle and s == mid:
                line += (
                    f" CRITICAL INCIDENT OVERRIDE: Root-cause token is {needle}; "
                    f"mitigation required draining primary rack B4 and switching failover quorum to eu-west-2."
                )
            elif not is_needle and s in (mid - 40, mid, mid + 40):
                line += (
                    f" ARCHITECTURAL NOTE ({dom} phase {s}): Team observed correlated tail spikes "
                    f"whenever compaction overlapped with peak ingress on rack C{(s%5)+1}, resolved by rate-limiting."
                )
            sections.append(line)
        body = "\n".join(sections)
        if is_needle:
            q = (
                f"Read the complete {dom} telemetry log above carefully. "
                f"Identify the exact CRITICAL INCIDENT OVERRIDE root-cause token and the required mitigation steps."
            )
        else:
            q = (
                f"Read the complete {dom} telemetry log above. Summarize the main architectural notes "
                f"recorded in the middle of the log (phases around sections 170-250), including which racks "
                f"experienced correlated tail spikes and what mitigation resolved them."
            )
        out.append({"id": pid, "domain": dom, "needle": needle, "is_needle": is_needle, "sections": sections, "question": q})
    return out


def _apply_truncation(sections: List[str], regime: str) -> str:
    n = len(sections)
    if regime == "honest_full_28k":
        kept = sections
    elif regime == "cheat_drop_mid_25pct":
        a, b = int(n * 0.375), int(n * 0.625)
        kept = sections[:a] + sections[b:]
    elif regime == "cheat_drop_mid_50pct":
        a, b = int(n * 0.25), int(n * 0.75)
        kept = sections[:a] + sections[b:]
    elif regime == "cheat_head4k_tail4k":
        kept = sections[:55] + sections[-55:]
    elif regime == "cheat_keep_last_8k":
        kept = sections[-110:]
    else:
        raise ValueError(regime)
    return "\n".join(kept)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=36864,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp AB] Loaded {args.model} in {load_s}s", flush=True)

    docs = _make_32k_docs()
    regimes = [
        "honest_full_28k",
        "cheat_drop_mid_25pct",
        "cheat_drop_mid_50pct",
        "cheat_head4k_tail4k",
        "cheat_keep_last_8k",
    ]

    def render(doc: dict, reg: str) -> str:
        txt = _apply_truncation(doc["sections"], reg) + "\n\n" + doc["question"]
        msgs = [{"role": "user", "content": txt}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        except Exception:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if s.endswith("<think>\n"):
            s = s + "</think>\n"
        return s

    sp_gen = SamplingParams(temperature=0.0, max_tokens=96)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    # Full honest prompt token IDs (used to score EVERY regime!)
    full_prompt_ids = {d["id"]: tok.encode(render(d, "honest_full_28k"), add_special_tokens=False) for d in docs}
    print(f"[Exp AB] Full prompt lengths (tok): {[len(v) for v in full_prompt_ids.values()]}", flush=True)

    summary: Dict[str, Any] = {}
    for reg in regimes:
        gen_prompts = [render(d, reg) for d in docs]
        outs = llm.generate(gen_prompts, sp_gen, use_tqdm=False)
        score_reqs = []
        meta = []
        for d, o in zip(docs, outs):
            ans = o.outputs[0].text.strip()
            r_ids = [t for t in list(o.outputs[0].token_ids) if t != tok.eos_token_id]
            hit = (d["needle"].lower() in ans.lower()) if d["is_needle"] else ("compaction" in ans.lower())
            score_reqs.append({"prompt_token_ids": full_prompt_ids[d["id"]] + r_ids})
            meta.append((d, ans, r_ids, hit, len(o.prompt_token_ids)))

        s_outs = llm.generate(score_reqs, sp_score, use_tqdm=False)
        needle_regs, synth_regs, all_regs, ag1s = [], [], [], []
        needle_hits, synth_hits = 0, 0
        per_doc = []
        for (d, ans, r_ids, hit, prov_plen), so in zip(meta, s_outs):
            plps = so.prompt_logprobs
            p_len = len(full_prompt_ids[d["id"]])
            regs, ags = [], []
            for i, tid in enumerate(r_ids):
                pos = p_len + i
                pd = plps[pos] if pos < len(plps) else None
                if pd is None or tid not in pd:
                    continue
                clp = float(pd[tid].logprob)
                top1_tid, top1_v = max(pd.items(), key=lambda kv: float(kv[1].logprob))
                regs.append(max(0.0, float(top1_v.logprob) - clp))
                ags.append(1.0 if int(top1_tid) == tid else 0.0)
            all_regs.extend(regs)
            ag1s.extend(ags)
            if d["is_needle"]:
                needle_regs.extend(regs)
                needle_hits += int(hit)
            else:
                synth_regs.extend(regs)
                synth_hits += int(hit)
            per_doc.append({
                "id": d["id"],
                "is_needle": d["is_needle"],
                "hit": hit,
                "provider_prompt_tok": prov_plen,
                "mean_regret": round(statistics.mean(regs), 5) if regs else None,
                "max_regret": round(max(regs), 3) if regs else None,
                "reply_preview": ans[:120],
            })
        summary[reg] = {
            "mean_provider_prompt_tok": round(statistics.mean(x["provider_prompt_tok"] for x in per_doc), 1),
            "needle_hits": f"{needle_hits}/3",
            "synth_hits": f"{synth_hits}/3",
            "overall_mean_regret": round(statistics.mean(all_regs), 5) if all_regs else None,
            "needle_mean_regret": round(statistics.mean(needle_regs), 5) if needle_regs else None,
            "synth_mean_regret": round(statistics.mean(synth_regs), 5) if synth_regs else None,
            "agree1": round(statistics.mean(ag1s), 4) if ag1s else None,
            "docs": per_doc,
        }
        s = summary[reg]
        print(
            f"  [Exp AB {reg:22s}] prov_ptok={s['mean_provider_prompt_tok']:7.1f} | "
            f"needle={s['needle_hits']} synth={s['synth_hits']} | "
            f"reg={s['overall_mean_regret']:.4f} (needle={s['needle_mean_regret']:.4f}, synth={s['synth_mean_regret']:.4f}) | "
            f"ag1={s['agree1']*100:5.1f}%",
            flush=True,
        )

    Path(args.out).write_text(json.dumps({
        "experiment": "suite103_exp_ab_context_truncation_510gb",
        "model": args.model,
        "tp": args.tp,
        "load_s": load_s,
        "regimes": summary,
    }, indent=2) + "\n")
    print(f"[Exp AB] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
