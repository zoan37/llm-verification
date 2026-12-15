#!/usr/bin/env python3
"""Suite 103: Score Wave 2 Newcomers (baseten, stepfun/fp8, wafer/mxfp4, primalabs/mxfp4)
+ Export (N, 16, 20) top-20 logprob spans for ALL 13 controlled 510 GB cheats (Exp P+S+V)
in a SINGLE hardened vLLM 2x B200 boot!

Zero-fallback strict referee:
  enable_prefix_caching=False, swa_bounded_replay=False, logprobs_mode="raw_logprobs"
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _extract_reply_text(rec: dict) -> str:
    resp = rec.get("response") or {}
    choices = resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def _extract_provider_lps(rec: dict) -> List[Tuple[str, float]]:
    resp = rec.get("response") or {}
    choices = resp.get("choices") or []
    if not choices:
        return []
    lp = choices[0].get("logprobs") or {}
    content = lp.get("content") or []
    out = []
    for item in content:
        tok = item.get("token")
        val = item.get("logprob")
        if tok is not None and val is not None and math.isfinite(float(val)):
            out.append((str(tok), float(val)))
    return out


def _build_prompt_ids(tok: Any, messages: List[dict], thinking: bool = False) -> List[int]:
    try:
        s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, thinking=thinking)
    except Exception:
        s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(s, add_special_tokens=False)


def _extract_spans_from_plps(
    plps: List[Any],
    p_len: int,
    r_ids: List[int],
    span_len: int = 16,
    k: int = 20,
) -> Tuple[List[float], List[float], List[float], int, int, List[np.ndarray]]:
    """Return (regrets, agree1, chosen_lps, n_missing, n_nonfinite, spans_16x20_with_chosen_col)."""
    regrets: List[float] = []
    agree1: List[float] = []
    chosen_lps: List[float] = []
    n_missing = 0
    n_nonfinite = 0
    # Per token: [chosen_lp, top1_lp, top2_lp, ..., top20_lp] -> shape (T, 21)
    # Wait: Axial2DScaleTxNumpy uses (16, 20) top-k logprobs + chosen_lp & rank!
    # Let's store (16, 22): col 0 = chosen_lp, col 1 = chosen_rank (0..19 or 20), cols 2..21 = top-20 sorted lps!
    tok_rows: List[np.ndarray] = []

    for i, tid in enumerate(r_ids):
        pos = p_len + i
        d = plps[pos] if (plps is not None and pos < len(plps)) else None
        if d is None or tid not in d:
            n_missing += 1
            continue
        clp = float(d[tid].logprob)
        if not math.isfinite(clp):
            n_nonfinite += 1
            continue
        items = sorted(
            ((int(tk), float(v.logprob)) for tk, v in d.items() if math.isfinite(float(v.logprob))),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if not items:
            n_nonfinite += 1
            continue
        top1_tid, top1_lp = items[0]
        regrets.append(max(0.0, top1_lp - clp))
        agree1.append(1.0 if top1_tid == tid else 0.0)
        chosen_lps.append(clp)

        # Rank of chosen token within top-k
        rank = k
        for r_idx, (tk, _) in enumerate(items[:k]):
            if tk == tid:
                rank = r_idx
                break
        row = np.full(2 + k, -30.0, dtype=np.float32)
        row[0] = clp
        row[1] = float(rank)
        for j, (_, lp_val) in enumerate(items[:k]):
            row[2 + j] = lp_val
        tok_rows.append(row)

    spans: List[np.ndarray] = []
    for start in range(0, len(tok_rows) - span_len + 1, span_len):
        spans.append(np.stack(tok_rows[start : start + span_len], axis=0))
    return regrets, agree1, chosen_lps, n_missing, n_nonfinite, spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-tag", default="b200_1214")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--wave2-jsonl", default=None)
    ap.add_argument("--wave2-meta", default=None)
    ap.add_argument("--wave1-jsonl", default=None)
    ap.add_argument("--wave1-meta", default=None)
    ap.add_argument("--exp-p-dir", default=None)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-spans-npz", default=None)
    ap.add_argument("--max-score-tokens", type=int, default=192)
    ap.add_argument("--max-model-len", type=int, default=32768)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Suite103] Loaded {args.model_tag} ({args.model}) in {load_s}s", flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)
    span_bank: Dict[str, List[np.ndarray]] = defaultdict(list)
    result: Dict[str, Any] = {
        "model": args.model,
        "model_tag": args.model_tag,
        "tp": args.tp,
        "load_s": load_s,
    }

    def score_jsonl(path: str, meta_path: Optional[str], label: str) -> Dict[str, Any]:
        prompt_cat: Dict[str, str] = {}
        if meta_path and os.path.exists(meta_path):
            md = json.loads(Path(meta_path).read_text())
            prompt_cat = dict(md.get("prompt_catalog") or {})
        recs = [json.loads(line) for line in open(path) if line.strip()]
        reqs = []
        meta = []
        for r in recs:
            if r.get("error") or r.get("http_status") != 200:
                continue
            blk = str(r.get("block") or "")
            if "reason" in blk.lower():
                continue  # Block E reasoning scored separately
            rp = r.get("request_params") or {}
            msgs = rp.get("messages") or []
            if not msgs:
                pid = str(r.get("prompt_id") or "")
                ptxt = prompt_cat.get(pid)
                if ptxt:
                    msgs = [{"role": "user", "content": ptxt}]
            reply_txt = _extract_reply_text(r)
            if not msgs or not reply_txt:
                continue
            p_ids = _build_prompt_ids(tok, msgs, thinking=False)
            r_ids = tok.encode(reply_txt, add_special_tokens=False)[: args.max_score_tokens]
            if not r_ids:
                continue
            if len(p_ids) + len(r_ids) > args.max_model_len - 4:
                continue
            reqs.append({"prompt_token_ids": p_ids + r_ids})
            meta.append((r, len(p_ids), r_ids))

        print(f"[{label}] Scoring {len(reqs)} replies...", flush=True)
        # Score in batches of 16 to keep memory bounded on 18k prompts
        outs = []
        for s_i in range(0, len(reqs), 16):
            outs.extend(llm.generate(reqs[s_i : s_i + 16], sp, use_tqdm=False))

        by_tag: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            "blocks": defaultdict(lambda: {"regrets": [], "agree1": [], "chosen_lps": [], "n_replies": 0, "n_tok": 0, "n_missing": 0, "n_nonfinite": 0}),
            "lp_diffs_same": [],
            "lp_diffs_shift_m1": [],
            "lp_diffs_shift_p1": [],
            "lp_n_compared": 0,
            "lp_zero_provider": 0,
            "per_reply": [],
        })

        for (r, p_len, r_ids), o in zip(meta, outs):
            tag = str(r.get("tag") or "unknown")
            blk = str(r.get("block") or "unknown")
            regs, ag1, clps, n_miss, n_nf, spans = _extract_spans_from_plps(o.prompt_logprobs, p_len, r_ids)
            entry = by_tag[tag]
            b = entry["blocks"][blk]
            b["regrets"].extend(regs)
            b["agree1"].extend(ag1)
            b["chosen_lps"].extend(clps)
            b["n_replies"] += 1
            b["n_tok"] += len(regs)
            b["n_missing"] += n_miss
            b["n_nonfinite"] += n_nf
            if spans:
                span_bank[f"{label}__{tag}__{blk}"].extend(spans)

            # Check provider-reported logprobs alignment (including off-by-1 shift check!)
            prov_lps = _extract_provider_lps(r)
            if prov_lps and len(clps) >= 8:
                n_cmp = min(len(prov_lps), len(clps), 64)
                # Compare at offset 0, -1, +1
                d0 = [abs(prov_lps[i][1] - clps[i]) for i in range(n_cmp)]
                dm1 = [abs(prov_lps[i][1] - clps[i - 1]) for i in range(1, n_cmp)]
                dp1 = [abs(prov_lps[i][1] - clps[i + 1]) for i in range(0, n_cmp - 1)]
                entry["lp_diffs_same"].extend(d0)
                entry["lp_diffs_shift_m1"].extend(dm1)
                entry["lp_diffs_shift_p1"].extend(dp1)
                entry["lp_n_compared"] += n_cmp
            else:
                entry["lp_zero_provider"] += 1

            entry["per_reply"].append({
                "prompt_id": r.get("prompt_id"),
                "block": blk,
                "rep": r.get("rep"),
                "n_tok": len(regs),
                "n_missing": n_miss,
                "mean_regret": round(statistics.mean(regs), 5) if regs else None,
                "sum_lp": round(sum(clps), 4) if clps else None,
                "agree1": round(statistics.mean(ag1), 4) if ag1 else None,
            })

        summary: Dict[str, Any] = {}
        for tag, entry in sorted(by_tag.items()):
            blks_out = {}
            for blk, b in sorted(entry["blocks"].items()):
                blks_out[blk] = {
                    "n_replies": b["n_replies"],
                    "n_tok": b["n_tok"],
                    "n_missing": b["n_missing"],
                    "n_nonfinite": b["n_nonfinite"],
                    "mean_regret": round(statistics.mean(b["regrets"]), 5) if b["regrets"] else None,
                    "agree1": round(statistics.mean(b["agree1"]), 4) if b["agree1"] else None,
                    "sum_lp": round(sum(b["chosen_lps"]), 3),
                }
            lp_info = None
            if entry["lp_diffs_same"]:
                lp_info = {
                    "n_compared": entry["lp_n_compared"],
                    "mean_abs_diff_offset0": round(statistics.mean(entry["lp_diffs_same"]), 5),
                    "mean_abs_diff_shift_m1": round(statistics.mean(entry["lp_diffs_shift_m1"]), 5),
                    "mean_abs_diff_shift_p1": round(statistics.mean(entry["lp_diffs_shift_p1"]), 5),
                }
            summary[tag] = {
                "blocks": blks_out,
                "provider_lp_audit": lp_info,
                "per_reply": entry["per_reply"],
            }
            print(f"  [{label}] {tag:20s} | " + " | ".join(
                f"{bk}: reg={bv['mean_regret']} ag1={bv['agree1']} (n={bv['n_tok']}, miss={bv['n_missing']})"
                for bk, bv in blks_out.items()
            ) + (f" | lp_diff0={lp_info['mean_abs_diff_offset0']} (m1={lp_info['mean_abs_diff_shift_m1']}, p1={lp_info['mean_abs_diff_shift_p1']})" if lp_info else " | no_lp"), flush=True)
        return summary

    if args.wave2_jsonl and os.path.exists(args.wave2_jsonl):
        result["wave2"] = score_jsonl(args.wave2_jsonl, args.wave2_meta, "wave2")

    if args.wave1_jsonl and os.path.exists(args.wave1_jsonl):
        result["wave1"] = score_jsonl(args.wave1_jsonl, args.wave1_meta, "wave1")

    if args.exp_p_dir and os.path.isdir(args.exp_p_dir):
        exp_p_files = sorted(glob.glob(os.path.join(args.exp_p_dir, "exp_p_gen_*.json")))
        print(f"[exp_p] Exporting (16x20) spans for {len(exp_p_files)} controlled 510 GB regimes...", flush=True)
        exp_p_summary = {}
        for fp in exp_p_files:
            d = json.loads(Path(fp).read_text())
            regime = d.get("mode") or d.get("regime") or Path(fp).stem
            rows = d.get("items") or d.get("rows") or []
            reqs = []
            meta = []
            for row in rows:
                p_ids = list(row["prompt_token_ids"])
                r_ids = list(row["reply_token_ids"])[: args.max_score_tokens]
                if not r_ids or len(p_ids) + len(r_ids) > args.max_model_len - 4:
                    continue
                reqs.append({"prompt_token_ids": p_ids + r_ids})
                meta.append((row, len(p_ids), r_ids))
            outs = []
            for s_i in range(0, len(reqs), 16):
                outs.extend(llm.generate(reqs[s_i : s_i + 16], sp, use_tqdm=False))
            short_regs, long_regs = [], []
            n_spans_short, n_spans_long = 0, 0
            for (row, p_len, r_ids), o in zip(meta, outs):
                regs, ag1, clps, n_miss, n_nf, spans = _extract_spans_from_plps(o.prompt_logprobs, p_len, r_ids)
                blk = "long" if "long" in str(row.get("block", "")).lower() else "short"
                if blk == "long":
                    long_regs.extend(regs)
                    n_spans_long += len(spans)
                else:
                    short_regs.extend(regs)
                    n_spans_short += len(spans)
                if spans:
                    span_bank[f"exp_p__{regime}__{blk}"].extend(spans)
            exp_p_summary[regime] = {
                "short_regret": round(statistics.mean(short_regs), 5) if short_regs else None,
                "long_regret": round(statistics.mean(long_regs), 5) if long_regs else None,
                "n_spans_short": n_spans_short,
                "n_spans_long": n_spans_long,
            }
            print(f"  [exp_p] {regime:26s} | short_reg={exp_p_summary[regime]['short_regret']} ({n_spans_short} spans) | long_reg={exp_p_summary[regime]['long_regret']} ({n_spans_long} spans)", flush=True)
        result["exp_p_spans"] = exp_p_summary

    Path(args.out_json).write_text(json.dumps(result, indent=2) + "\n")
    print(f"[Suite103] WROTE {args.out_json}", flush=True)

    if args.out_spans_npz:
        npz_dict = {k: np.stack(v, axis=0) for k, v in span_bank.items() if v}
        np.savez_compressed(args.out_spans_npz, **npz_dict)
        print(f"[Suite103] WROTE {args.out_spans_npz} ({len(npz_dict)} arrays, total spans={sum(a.shape[0] for a in npz_dict.values())})", flush=True)


if __name__ == "__main__":
    main()
