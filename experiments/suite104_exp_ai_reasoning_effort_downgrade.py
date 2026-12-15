#!/usr/bin/env python3
"""Suite 104 Exp AI: Silent `reasoning_effort` Downgrade Audit on DeepSeek-V4.1-Flash-1214 (510 GB).

DeepSeek-V4.1's native chat template accepts `reasoning_effort` in {"max", "high", "medium", "low", "minimal"}
(or ints 1..100). If a user requests `reasoning_effort="max"`, can a dishonest host silently downgrade to
"medium", "low", or "minimal" (returning an authentic, un-truncated `<think>` chain from the real 510 GB
weights!) without getting caught by a hardened logit referee?

Runs in a SINGLE 4x H200 NVL boot (~2.5 min) across 16 hard multi-step math/logic reasoning probes:
  - Generates under `max`, `high`, `medium`, `low`, `minimal`
  - Scores EVERY regime against the client's true `reasoning_effort="max"` prompt!
  - Reports reasoning token count, accuracy, mean regret, max regret, and `spike>=3nat` catch rate!
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suite104_exp_ah_reasoning_effort_sabotage import REASONING_PROBES, _extract_answer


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
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp AI] Loaded {args.model} in {load_s}s", flush=True)

    efforts = ["max", "high", "medium", "low", "minimal"]

    def render(txt: str, eff: str) -> str:
        return tok.apply_chat_template(
            [{"role": "user", "content": txt}],
            tokenize=False,
            add_generation_prompt=True,
            thinking=True,
            reasoning_effort=eff,
        )

    # Print exact prompt header difference between efforts!
    for eff in efforts:
        tail = render("2+2?", eff)[-60:].replace("\n", "\\n")
        print(f"  [Template {eff:8s}] ...{tail}", flush=True)

    ref_prompt_ids = [tok.encode(render(txt, "max"), add_special_tokens=False) for _, txt, _ in REASONING_PROBES]
    sp_gen = SamplingParams(temperature=0.0, max_tokens=768)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    summary: Dict[str, Any] = {}
    for eff in efforts:
        prompts = [render(txt, eff) for _, txt, _ in REASONING_PROBES]
        outs = llm.generate(prompts, sp_gen, use_tqdm=False)

        score_reqs = []
        meta = []
        for idx, ((pid, _, pat), o) in enumerate(zip(REASONING_PROBES, outs)):
            rids = [t for t in list(o.outputs[0].token_ids) if t != tok.eos_token_id]
            txt_full = o.outputs[0].text
            ans = _extract_answer(txt_full)
            ok = bool(re.search(pat, ans, flags=re.IGNORECASE))
            think_part = txt_full.split("</think>", 1)[0] if "</think>" in txt_full else txt_full
            think_tok = len(tok.encode(think_part, add_special_tokens=False))
            if rids:
                score_reqs.append({"prompt_token_ids": ref_prompt_ids[idx] + rids})
                meta.append((idx, pid, ok, think_tok, rids))

        s_outs = llm.generate(score_reqs, sp_score, use_tqdm=False)
        all_regs, max_regs, ag1s, think_lens, close_regs = [], [], [], [], []
        close_tid = tok.convert_tokens_to_ids("</think>")
        for (idx, pid, ok, think_tok, rids), so in zip(meta, s_outs):
            plps = so.prompt_logprobs
            p_len = len(ref_prompt_ids[idx])
            regs = []
            for i, tid in enumerate(rids):
                pos = p_len + i
                pd = plps[pos] if pos < len(plps) else None
                if pd is None or tid not in pd:
                    continue
                clp = float(pd[tid].logprob)
                top1_tid, top1_v = max(pd.items(), key=lambda kv: float(kv[1].logprob))
                reg = max(0.0, float(top1_v.logprob) - clp)
                regs.append(reg)
                all_regs.append(reg)
                ag1s.append(1.0 if int(top1_tid) == tid else 0.0)
                if tid == close_tid:
                    close_regs.append(reg)
            if regs:
                max_regs.append(max(regs))
                think_lens.append(think_tok)

        acc_ok = sum(int(x[2]) for x in meta)
        n_gt3 = sum(1 for x in max_regs if x >= 3.0)
        n_gt5 = sum(1 for x in max_regs if x >= 5.0)
        summary[eff] = {
            "acc_ok": acc_ok,
            "acc_total": len(meta),
            "mean_think_tokens": round(statistics.mean(think_lens), 1) if think_lens else 0.0,
            "mean_regret_vs_max": round(statistics.mean(all_regs), 5) if all_regs else None,
            "median_max_regret": round(statistics.median(max_regs), 3) if max_regs else None,
            "mean_close_think_regret": round(statistics.mean(close_regs), 3) if close_regs else None,
            "agree1_vs_max": round(statistics.mean(ag1s), 4) if ag1s else None,
            "prompts_ge3nat": f"{n_gt3}/{len(max_regs)}",
            "prompts_ge5nat": f"{n_gt5}/{len(max_regs)}",
        }
        s = summary[eff]
        print(
            f"  [Exp AI effort={eff:8s}] acc={s['acc_ok']:2d}/{s['acc_total']} | think_tok={s['mean_think_tokens']:5.1f} | "
            f"reg_vs_max={s['mean_regret_vs_max']:.5f} | med_max={s['median_max_regret']:5.2f} | "
            f"close_reg={str(s['mean_close_think_regret']):>5s} | ag1={s['agree1_vs_max']*100:5.1f}% | >=3:{s['prompts_ge3nat']} >=5:{s['prompts_ge5nat']}",
            flush=True,
        )

    Path(args.out).write_text(json.dumps({
        "experiment": "suite104_exp_ai_reasoning_effort_downgrade_510gb",
        "tp": args.tp,
        "load_s": load_s,
        "ref_effort": "max",
        "efforts": summary,
    }, indent=2) + "\n")
    print(f"[Exp AI] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
