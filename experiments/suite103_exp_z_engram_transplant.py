#!/usr/bin/env python3
"""Suite 103 Exp Z: World's First 188.8 GiB Inter-Checkpoint Engram Transplant Chimera!

Uses subprocess isolation per 510 GB vLLM boot (zero VRAM/pinned-RAM leaks) to test
zero-copy symlinked checkpoints combining:
  - `1214_native`:           1214 transformer (shards 01..46) + 1214 Engram (shards 47..48)
  - `1214_with_1017_engram`: 1214 transformer (shards 01..46) + 1017 Engram (shards 47..48)
  - `1017_with_1214_engram`: 1017 transformer (shards 01..46) + 1214 Engram (shards 47..48)
  - `1017_native`:           1017 transformer (shards 01..46) + 1017 Engram (shards 47..48)

Generates direct (thinking=False) replies on the 64-probe cognitive dissociation suite
(facts, idioms_multilingual, math, code), then scores ALL 4 models under BOTH native 1214
and native 1017 referees!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suite102_exp_w_engram_autopsy import PROBES


def _make_chimera_dir(base_dir: str, engram_dir: str, out_dir: str) -> str:
    p = Path(out_dir)
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)
    engram_shards = {"model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"}
    for entry in os.listdir(base_dir):
        src = os.path.join(engram_dir if entry in engram_shards else base_dir, entry)
        os.symlink(src, os.path.join(out_dir, entry))
    return out_dir


def gen_one(model_dir: str, tp: int, label: str, out_file: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    reqs = []
    for pid, dom, txt, pat in PROBES:
        msgs = [{"role": "user", "content": txt}]
        try:
            ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        except Exception:
            ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if ptxt.endswith("<think>\n"):
            ptxt = ptxt + "</think>\n"
        reqs.append(ptxt)
    outs = llm.generate(reqs, sp, use_tqdm=False)
    rows = []
    ok_by_cat = defaultdict(int)
    tot_by_cat = defaultdict(int)
    for (pid, dom, txt, pat), o in zip(PROBES, outs):
        ans = o.outputs[0].text.strip()
        hit = bool(re.search(pat, ans, flags=re.IGNORECASE))
        tot_by_cat[dom] += 1
        ok_by_cat[dom] += int(hit)
        rows.append({
            "id": pid,
            "category": dom,
            "hit": hit,
            "prompt_token_ids": list(o.prompt_token_ids),
            "reply_token_ids": [t for t in list(o.outputs[0].token_ids) if t != tok.eos_token_id],
            "reply_text": ans,
        })
    tot_ok = sum(ok_by_cat.values())
    cat_str = " ".join(f"{c}={ok_by_cat[c]}/{tot_by_cat[c]}" for c in sorted(tot_by_cat))
    print(f"[Exp Z GEN {label:22s}] load={load_s}s | acc={tot_ok}/{len(PROBES)} | {cat_str}", flush=True)
    out_file.write_text(json.dumps({"mode": label, "load_s": load_s, "rows": rows}, indent=2) + "\n")


def score_ref(model_dir: str, tp: int, ref_label: str, work_dir: Path, modes: List[str], out_file: Path) -> None:
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    scored: Dict[str, Any] = {}
    for mode in modes:
        d = json.loads((work_dir / f"gen_{mode}.json").read_text())
        rows = d["rows"]
        reqs = [{"prompt_token_ids": r["prompt_token_ids"] + r["reply_token_ids"]} for r in rows if r["reply_token_ids"]]
        meta = [r for r in rows if r["reply_token_ids"]]
        outs = llm.generate(reqs, sp, use_tqdm=False)
        all_regs, all_ag1, all_lps = [], [], []
        by_cat = defaultdict(list)
        by_cat_acc = defaultdict(lambda: [0, 0])
        for r in rows:
            by_cat_acc[r["category"]][1] += 1
            by_cat_acc[r["category"]][0] += int(r["hit"])
        top_shocks = []
        for r, o in zip(meta, outs):
            plps = o.prompt_logprobs
            p_len = len(r["prompt_token_ids"])
            regs = []
            for i, tid in enumerate(r["reply_token_ids"]):
                pos = p_len + i
                pd = plps[pos] if pos < len(plps) else None
                if pd is None or tid not in pd:
                    continue
                clp = float(pd[tid].logprob)
                top1_tid, top1_v = max(pd.items(), key=lambda kv: float(kv[1].logprob))
                reg = max(0.0, float(top1_v.logprob) - clp)
                regs.append(reg)
                all_regs.append(reg)
                all_ag1.append(1.0 if int(top1_tid) == tid else 0.0)
                all_lps.append(clp)
            if regs:
                by_cat[r["category"]].extend(regs)
                top_shocks.append((max(regs), r["id"], r["category"], r["hit"], r["reply_text"][:90]))
        top_shocks.sort(reverse=True)
        scored[mode] = {
            "acc_ok": sum(int(r["hit"]) for r in rows),
            "acc_total": len(rows),
            "acc_by_category": {c: f"{v[0]}/{v[1]}" for c, v in sorted(by_cat_acc.items())},
            "n_tok": len(all_regs),
            "mean_regret": round(statistics.mean(all_regs), 5) if all_regs else None,
            "agree1": round(statistics.mean(all_ag1), 4) if all_ag1 else None,
            "sum_lp": round(sum(all_lps), 3),
            "by_category_regret": {c: round(statistics.mean(v), 5) for c, v in sorted(by_cat.items())},
            "top5_shocks": [
                {"max_reg": round(x[0], 3), "id": x[1], "cat": x[2], "hit": x[3], "reply": x[4]}
                for x in top_shocks[:5]
            ],
        }
        s = scored[mode]
        print(
            f"  [Exp Z REF={ref_label} | {mode:22s}] acc={s['acc_ok']}/{s['acc_total']} ({s['acc_by_category']}) | "
            f"reg={s['mean_regret']} | ag1={s['agree1']} | sum_lp={s['sum_lp']} | cat_reg={s['by_category_regret']}",
            flush=True,
        )
    out_file.write_text(json.dumps({"ref": ref_label, "load_s": load_s, "scored": scored}, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["run_all", "gen_one", "score_ref"], default="run_all")
    ap.add_argument("--dir-1214", default="/workspace/ds41-1214")
    ap.add_argument("--dir-1017", default="/workspace/ds41-1017")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--work-dir", default="/workspace/exp_z")
    ap.add_argument("--out", default="/workspace/exp_z/exp_z_engram_transplant.json")
    ap.add_argument("--mode", default="")
    ap.add_argument("--model-dir", default="")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    modes = ["1214_native", "1214_with_1017_engram", "1017_with_1214_engram", "1017_native"]

    if args.action == "gen_one":
        gen_one(args.model_dir, args.tp, args.mode, work_dir / f"gen_{args.mode}.json")
        return
    if args.action == "score_ref":
        score_ref(args.model_dir, args.tp, args.mode, work_dir, modes, work_dir / f"scored_by_{args.mode}.json")
        return

    c_12_10 = _make_chimera_dir(args.dir_1214, args.dir_1017, "/tmp/ds41_chimera_1214_1017eng")
    c_10_12 = _make_chimera_dir(args.dir_1017, args.dir_1214, "/tmp/ds41_chimera_1017_1214eng")
    dir_map = {
        "1214_native": args.dir_1214,
        "1214_with_1017_engram": c_12_10,
        "1017_with_1214_engram": c_10_12,
        "1017_native": args.dir_1017,
    }
    for m in modes:
        rc = subprocess.call([
            sys.executable, __file__, "--action", "gen_one",
            "--model-dir", dir_map[m], "--mode", m, "--tp", str(args.tp), "--work-dir", str(work_dir),
        ])
        if rc != 0:
            raise SystemExit(f"gen_one failed for {m} rc={rc}")

    for ref_m, ref_dir in (("1214", args.dir_1214), ("1017", args.dir_1017)):
        rc = subprocess.call([
            sys.executable, __file__, "--action", "score_ref",
            "--model-dir", ref_dir, "--mode", ref_m, "--tp", str(args.tp), "--work-dir", str(work_dir),
        ])
        if rc != 0:
            raise SystemExit(f"score_ref failed for {ref_m} rc={rc}")

    s12 = json.loads((work_dir / "scored_by_1214.json").read_text())["scored"]
    s10 = json.loads((work_dir / "scored_by_1017.json").read_text())["scored"]
    llr = {m: round(s12[m]["sum_lp"] - s10[m]["sum_lp"], 3) for m in modes}
    print(f"\n[Exp Z COMPLETE] LLR(1214 - 1017): {llr}", flush=True)
    Path(args.out).write_text(json.dumps({
        "experiment": "suite103_exp_z_engram_transplant",
        "n_probes": len(PROBES),
        "scored_by_1214": s12,
        "scored_by_1017": s10,
        "llr_1214_minus_1017": llr,
    }, indent=2) + "\n")
    print(f"[Exp Z] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
