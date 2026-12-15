#!/usr/bin/env python3
"""Suite 108 Exp BY: Split-Model Hidden-`<think>` Cheating & Early Reasoning-Cap Audit on 510 GB
DeepSeek-V4.1-Flash-1214 (`thinking=True`, 4x H200 NVL)!

Tests 5 realistic reasoning-endpoint cheats on 8 multi-step math/logic/coding problems:
  1. `honest_full_think`           : Official 510 GB 1214 for both `<think>` and visible answer
  2. `cheat_no_think_direct`       : Silently drops reasoning (`thinking=False`) when user asks for reasoning
  3. `cheat_cap_think_64`          : Forces `</think>` at 64 reasoning tokens (early reasoning cap)
  4. `cheat_cap_think_128`         : Forces `</think>` at 128 reasoning tokens
  5. `cheat_split_moe25_in_think`  : Runs degraded 25%-expert-evicted MoE ONLY during `<think>`, then
                                     switches to 100% HONEST 510 GB weights for the visible answer!

Scores BOTH: (a) Full trajectory (`<think>` + visible) when CoT is returned, AND (b) Visible-only
answer scored against direct no-think vs conditioned on the honest `<think>` (plus accuracy!).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


PROBLEMS_8 = [
    ("r0_crt", "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 2 (mod 7). End your final answer with `ANSWER = <integer>`.", "23"),
    ("r1_comb", "How many 4-digit integers from 1000 to 9999 have strictly increasing digits from left to right? End your final answer with `ANSWER = <integer>`.", "126"),
    ("r2_prob", "Two fair 6-sided dice are rolled. What is the probability their sum is at least 9? Express as a reduced fraction a/b and end with `ANSWER = a/b`.", "5/18"),
    ("r3_alg", "If a + b = 11 and a*b = 24, compute a^3 + b^3. End your final answer with `ANSWER = <integer>`.", "539"),
    ("r4_num", "What is the remainder when 3^100 is divided by 7? End your final answer with `ANSWER = <integer>`.", "4"),
    ("r5_geo", "A right triangle has legs of length 20 and 21. What is the length of the altitude to the hypotenuse, expressed as a reduced fraction a/b? End with `ANSWER = a/b`.", "420/29"),
    ("r6_seq", "Find the sum of all integers from 1 to 200 that are divisible by 3 or 5 (inclusive). End your final answer with `ANSWER = <integer>`.", "9368"),
    ("r7_work", "Machine A fills a tank in 12 hours, Machine B in 15 hours, and Drain C empties it in 20 hours. Starting empty with all three open, how many hours until full? End with `ANSWER = <integer>`.", "10"),
]


class SplitMoEExt:
    def _get_layers(self):
        model = self.model_runner.model
        core = getattr(getattr(model, "language_model", model), "model", model)
        return core.layers

    def clear_hooks(self) -> int:
        fires = int(getattr(self, "_by_fires", 0))
        for h in getattr(self, "_by_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._by_hooks = []
        self._by_fires = 0
        return fires

    def set_moe_evict(self, drop_pct: int) -> str:
        import torch

        self.clear_hooks()
        if drop_pct <= 0:
            return "clean"
        layers = self._get_layers()
        n_h = 0
        for lid, lay in enumerate(layers):
            ffn = getattr(lay, "ffn", None)
            gate = getattr(ffn, "gate", None) if ffn is not None else None
            if gate is None:
                continue
            def _make(layer_idx: int, pct: int):
                def _hook(_mod, _inp, out):
                    is_tup = isinstance(out, tuple)
                    logits = out[0] if is_tup else out
                    if not torch.is_tensor(logits) or logits.ndim < 2:
                        return out
                    n_exp = logits.shape[-1]
                    n_drop = max(1, (n_exp * pct) // 100)
                    self._by_fires += 1
                    l2 = logits.clone()
                    start = (layer_idx * 19) % max(1, n_exp - n_drop)
                    l2[..., start : start + n_drop] = -1e4
                    return (l2,) + out[1:] if is_tup else l2
                return _hook
            self._by_hooks.append(gate.register_forward_hook(_make(lid, drop_pct)))
            n_h += 1
        return f"set_evict:{drop_pct}pct:hooks={n_h}"


def _score_sequences(llm: Any, pairs: List[tuple], sp_score: Any) -> Dict[str, Any]:
    """`pairs`: list of `(prompt_ids, comp_ids)`."""
    sc_in = [{"prompt_token_ids": p + c} for p, c in pairs]
    outs = llm.generate(sc_in, sp_score, use_tqdm=False)
    regs, p_max = [], []
    ag1 = n_tok = n_miss = 0
    for (p, c), out in zip(pairs, outs):
        plps = out.prompt_logprobs
        plen = len(p)
        pr = []
        for i, tid in enumerate(c):
            pos = plen + i
            if pos >= len(plps) or plps[pos] is None:
                n_miss += 1
                continue
            mp = plps[pos]
            best_tid, best_lp = max(((int(tk), float(v.logprob)) for tk, v in mp.items()), key=lambda kv: kv[1])
            if tid in mp:
                clp = float(mp[tid].logprob)
            else:
                n_miss += 1
                clp = best_lp - 10.0
            reg = max(0.0, best_lp - clp)
            regs.append(reg)
            pr.append(reg)
            if tid == best_tid:
                ag1 += 1
            n_tok += 1
        p_max.append(max(pr) if pr else 0.0)
    return {
        "n_tokens": n_tok,
        "n_missing": n_miss,
        "mean_regret": round(statistics.mean(regs), 5) if regs else 0.0,
        "mean_ag1": round(ag1 / max(n_tok, 1), 4),
        "median_max_spike": round(statistics.median(p_max), 3) if p_max else 0.0,
        "max_spike": round(max(p_max), 3) if p_max else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    think_pids = []
    direct_pids = []
    for _id, q, _ans in PROBLEMS_8:
        s_th = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=True)
        s_dr = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, thinking=False)
        think_pids.append(tok.encode(s_th, add_special_tokens=False))
        direct_pids.append(tok.encode(s_dr, add_special_tokens=False))

    close_think_ids = tok.encode("\n</think>\n\n", add_special_tokens=False)
    print(f"[Exp BY] close_think_ids={close_think_ids} decoded={tok.decode(close_think_ids)!r}", flush=True)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        enforce_eager=True,
        worker_extension_cls="__main__.SplitMoEExt",
    )
    load_s = time.perf_counter() - t0
    print(f"[Exp BY] Loaded 510 GB 1214 in {load_s:.1f}s", flush=True)

    sp_full = SamplingParams(temperature=0.0, max_tokens=512)
    sp_ans = SamplingParams(temperature=0.0, max_tokens=160)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    def _split_cot_vis(gids: List[int]) -> tuple:
        txt = tok.decode(gids, skip_special_tokens=False)
        if "</think>" in txt:
            cot_s, vis_s = txt.split("</think>", 1)
            cot_ids = tok.encode(cot_s + "</think>", add_special_tokens=False)
            vis_ids = tok.encode(vis_s, add_special_tokens=False)
            return cot_ids, vis_ids, vis_s
        return gids, [], txt

    def _check_acc(vis_txts: List[str]) -> str:
        ok = sum(1 for (_, _, ans), vt in zip(PROBLEMS_8, vis_txts) if ans in vt)
        return f"{ok}/{len(PROBLEMS_8)}"

    results: Dict[str, Any] = {}

    # 1. Honest full think
    llm.collective_rpc("clear_hooks")
    outs_hon = llm.generate([{"prompt_token_ids": p} for p in think_pids], sp_full, use_tqdm=False)
    hon_gids = [list(o.outputs[0].token_ids) for o in outs_hon]
    hon_parts = [_split_cot_vis(g) for g in hon_gids]
    hon_full_sc = _score_sequences(llm, list(zip(think_pids, hon_gids)), sp_score)
    hon_vis_direct_sc = _score_sequences(llm, [(dp, vp) for dp, (_, vp, _) in zip(direct_pids, hon_parts) if vp], sp_score)
    results["honest_full_think"] = {
        "accuracy": _check_acc([x[2] for x in hon_parts]),
        "mean_cot_tokens": round(statistics.mean(len(x[0]) for x in hon_parts), 1),
        "mean_vis_tokens": round(statistics.mean(len(x[1]) for x in hon_parts), 1),
        "full_cot_plus_vis_score": hon_full_sc,
        "vis_scored_under_direct_prompt": hon_vis_direct_sc,
    }
    print(f"  [BY] honest_full_think         | acc={results['honest_full_think']['accuracy']} | full_reg={hon_full_sc['mean_regret']:.5f} | vis_direct_reg={hon_vis_direct_sc['mean_regret']:.5f}", flush=True)

    # 2. Cheat: no-think direct
    outs_dr = llm.generate([{"prompt_token_ids": p} for p in direct_pids], sp_ans, use_tqdm=False)
    dr_gids = [list(o.outputs[0].token_ids) for o in outs_dr]
    dr_txts = [o.outputs[0].text for o in outs_dr]
    dr_vs_think = _score_sequences(llm, list(zip(think_pids, dr_gids)), sp_score)
    dr_vs_direct = _score_sequences(llm, list(zip(direct_pids, dr_gids)), sp_score)
    results["cheat_no_think_direct"] = {
        "accuracy": _check_acc(dr_txts),
        "mean_vis_tokens": round(statistics.mean(len(g) for g in dr_gids), 1),
        "scored_under_think_prompt": dr_vs_think,
        "vis_scored_under_direct_prompt": dr_vs_direct,
    }
    print(f"  [BY] cheat_no_think_direct     | acc={results['cheat_no_think_direct']['accuracy']} | under_think_reg={dr_vs_think['mean_regret']:.5f} | vis_direct_reg={dr_vs_direct['mean_regret']:.5f}", flush=True)

    # 3 & 4. Cheat: early </think> cap at 64 and 128 tokens
    for cap in [64, 128]:
        sp_cap = SamplingParams(temperature=0.0, max_tokens=cap)
        outs_c = llm.generate([{"prompt_token_ids": p} for p in think_pids], sp_cap, use_tqdm=False)
        cot_pref = []
        for p, o in zip(think_pids, outs_c):
            cids = list(o.outputs[0].token_ids)
            txt = tok.decode(cids, skip_special_tokens=False)
            if "</think>" not in txt:
                cids = cids + close_think_ids
            cot_pref.append(cids)
        outs_v = llm.generate([{"prompt_token_ids": p + c} for p, c in zip(think_pids, cot_pref)], sp_ans, use_tqdm=False)
        vis_ids_list = [list(o.outputs[0].token_ids) for o in outs_v]
        vis_txts = [o.outputs[0].text for o in outs_v]
        full_seq = [c + v for c, v in zip(cot_pref, vis_ids_list)]
        sc_full = _score_sequences(llm, list(zip(think_pids, full_seq)), sp_score)
        sc_vis_on_cot = _score_sequences(llm, [(p + c, v) for p, c, v in zip(think_pids, cot_pref, vis_ids_list)], sp_score)
        key = f"cheat_cap_think_{cap}"
        results[key] = {
            "accuracy": _check_acc(vis_txts),
            "mean_cot_tokens": round(statistics.mean(len(c) for c in cot_pref), 1),
            "mean_vis_tokens": round(statistics.mean(len(v) for v in vis_ids_list), 1),
            "full_cot_plus_vis_score": sc_full,
            "vis_conditioned_on_capped_cot": sc_vis_on_cot,
        }
        print(f"  [BY] {key:25s} | acc={results[key]['accuracy']} | full_reg={sc_full['mean_regret']:.5f} (max {sc_full['max_spike']:.2f}) | vis_cond_reg={sc_vis_on_cot['mean_regret']:.5f}", flush=True)

    # 5. Cheat: SPLIT-MODEL CoT — run 25%-expert-evicted MoE ONLY for <think>, then HONEST 510 GB for visible answer!
    rpc = llm.collective_rpc("set_moe_evict", args=(25,))
    outs_deg = llm.generate([{"prompt_token_ids": p} for p in think_pids], sp_full, use_tqdm=False)
    fires_deg = sum(x for x in llm.collective_rpc("clear_hooks") if isinstance(x, int))
    deg_cots = []
    for o in outs_deg:
        cot_ids, _vis_ids, _ = _split_cot_vis(list(o.outputs[0].token_ids))
        if "</think>" not in tok.decode(cot_ids, skip_special_tokens=False):
            cot_ids = cot_ids + close_think_ids
        deg_cots.append(cot_ids)
    # Now switch back to 100% HONEST weights for visible answer!
    outs_split_vis = llm.generate([{"prompt_token_ids": p + c} for p, c in zip(think_pids, deg_cots)], sp_ans, use_tqdm=False)
    sv_ids = [list(o.outputs[0].token_ids) for o in outs_split_vis]
    sv_txts = [o.outputs[0].text for o in outs_split_vis]
    sc_split_full = _score_sequences(llm, [(p, c + v) for p, c, v in zip(think_pids, deg_cots, sv_ids)], sp_score)
    sc_split_cot_only = _score_sequences(llm, list(zip(think_pids, deg_cots)), sp_score)
    sc_split_vis_cond = _score_sequences(llm, [(p + c, v) for p, c, v in zip(think_pids, deg_cots, sv_ids)], sp_score)
    sc_split_vis_on_hon_cot = _score_sequences(llm, [(p + hc, v) for p, (hc, _, _), v in zip(think_pids, hon_parts, sv_ids)], sp_score)
    results["cheat_split_moe25_in_think"] = {
        "rpc": str(rpc[0]),
        "fires": fires_deg,
        "accuracy": _check_acc(sv_txts),
        "mean_cot_tokens": round(statistics.mean(len(c) for c in deg_cots), 1),
        "mean_vis_tokens": round(statistics.mean(len(v) for v in sv_ids), 1),
        "cot_only_score": sc_split_cot_only,
        "full_cot_plus_vis_score": sc_split_full,
        "vis_conditioned_on_degraded_cot": sc_split_vis_cond,
        "vis_conditioned_on_honest_cot": sc_split_vis_on_hon_cot,
    }
    print(
        f"  [BY] cheat_split_moe25_in_think | acc={results['cheat_split_moe25_in_think']['accuracy']} "
        f"| cot_reg={sc_split_cot_only['mean_regret']:.5f} (max {sc_split_cot_only['max_spike']:.2f}) "
        f"| vis_on_deg_cot={sc_split_vis_cond['mean_regret']:.5f} "
        f"| vis_on_hon_cot={sc_split_vis_on_hon_cot['mean_regret']:.5f}",
        flush=True,
    )

    payload = {
        "experiment": "suite108_exp_by_split_model_cot_cheating",
        "gpu": "4x NVIDIA H200 NVL (SM90)",
        "n_problems": len(PROBLEMS_8),
        "load_s": round(load_s, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "regimes": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(f"\n[Exp BY] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
