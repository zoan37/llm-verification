#!/usr/bin/env python3
"""Score live OpenRouter multimodal vision replies (Exp X-Live) against our local
510 GB full-1024px multimodal referee to detect silent image downscaling / JPEG
recompression or weight degradation on vision inputs."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suite102_exp_x_multimodal_vision_510gb import build_vision_probes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--input", required=True)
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
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp X-Live Score] Loaded referee in {load_s}s", flush=True)

    probes = {pid: (img, prompt, exp) for pid, img, prompt, exp in build_vision_probes()}

    def make_mm_prompt(text: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        except Exception:
            return tok.apply_chat_template([{"role": "user", "content": f"<image>\n{text}"}], tokenize=False, add_generation_prompt=True, thinking=False)

    raw_prompt_ids = {
        pid: tok.encode(make_mm_prompt(prompt), add_special_tokens=False)
        for pid, (_img, prompt, _exp) in probes.items()
    }

    recs = [json.loads(line) for line in open(args.input) if line.strip()]
    valid = []
    reqs = []
    for r in recs:
        if r.get("http_status") != 200 or not r.get("reply_text"):
            continue
        pid = r["probe_id"]
        if pid not in probes:
            continue
        r_ids = tok.encode(r["reply_text"], add_special_tokens=False)[:128]
        if not r_ids:
            continue
        reqs.append({
            "prompt_token_ids": raw_prompt_ids[pid] + r_ids,
            "multi_modal_data": {"image": probes[pid][0]},
        })
        valid.append((r, r_ids))

    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    outs = []
    for i in range(0, len(reqs), 16):
        outs.extend(llm.generate(reqs[i : i + 16], sp, use_tqdm=False))

    by_tag: Dict[str, List[dict]] = defaultdict(list)
    for (r, r_ids), o in zip(valid, outs):
        full_ids = list(o.prompt_token_ids)
        p_len = len(full_ids) - len(r_ids)
        assert p_len > 0 and full_ids[p_len:] == r_ids, f"Alignment mismatch on {r['tag']}/{r['probe_id']}"
        plps = o.prompt_logprobs
        regs, ag1 = [], []
        n_miss = 0
        for j, tid in enumerate(r_ids):
            pos = p_len + j
            d = plps[pos] if pos < len(plps) else None
            if d is None or tid not in d:
                n_miss += 1
                continue
            clp = float(d[tid].logprob)
            top1_tid, top1_v = max(d.items(), key=lambda kv: float(kv[1].logprob))
            regs.append(max(0.0, float(top1_v.logprob) - clp))
            ag1.append(1.0 if int(top1_tid) == tid else 0.0)
        by_tag[r["tag"]].append({
            "probe_id": r["probe_id"],
            "hit": bool(r.get("hit")),
            "n_tok": len(regs),
            "n_missing": n_miss,
            "mean_regret": round(statistics.mean(regs), 5) if regs else None,
            "max_regret": round(max(regs), 3) if regs else None,
            "agree1": round(statistics.mean(ag1), 4) if ag1 else None,
            "prompt_tokens_billed": (r.get("usage") or {}).get("prompt_tokens"),
            "latency_s": r.get("latency_s"),
        })

    summary = {}
    for tag, rows in sorted(by_tag.items(), key=lambda kv: statistics.mean(x["mean_regret"] for x in kv[1] if x["mean_regret"] is not None)):
        mr = statistics.mean(x["mean_regret"] for x in rows if x["mean_regret"] is not None)
        mmr = statistics.mean(x["max_regret"] for x in rows if x["max_regret"] is not None)
        ag = statistics.mean(x["agree1"] for x in rows if x["agree1"] is not None)
        ptoks = [x["prompt_tokens_billed"] for x in rows if x["prompt_tokens_billed"] is not None]
        summary[tag] = {
            "n_probes": len(rows),
            "acc_ok": sum(int(x["hit"]) for x in rows),
            "mean_regret": round(mr, 5),
            "mean_max_regret": round(mmr, 3),
            "mean_agree1": round(ag, 4),
            "mean_prompt_tokens_billed": round(statistics.mean(ptoks), 1) if ptoks else None,
            "probes": rows,
        }
        print(
            f"  [X-Live] {tag:18s} | acc={summary[tag]['acc_ok']}/{len(rows)} | "
            f"reg={mr:.5f} | max_reg={mmr:.2f} | ag1={ag*100:.1f}% | billed_ptok={summary[tag]['mean_prompt_tokens_billed']}",
            flush=True,
        )

    Path(args.out).write_text(json.dumps({
        "experiment": "suite103_exp_x_live_openrouter_vision",
        "model": args.model,
        "tp": args.tp,
        "load_s": load_s,
        "endpoints": summary,
    }, indent=2) + "\n")
    print(f"[Exp X-Live Score] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
