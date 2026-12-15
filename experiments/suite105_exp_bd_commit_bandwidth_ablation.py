#!/usr/bin/env python3
"""Suite 105 Exp BD: Commitment Bandwidth vs Security Ablation (`COMMIT_K` in {20, 10, 5, 3}
and `LOGPROB_DECIMALS` in {4, 2, 1}) on Real 510 GB Frontier Attacks (`Axial2D v2`)!

Answers a core systems-design question for BOTH public APIs (Fireworks caps top_logprobs <= 5)
and verifiable inference protocols:
  - How much zero-shot detection power on subtle attacks (oracle-agreed zero-regret `1214<->1017`
    confidence-gated cascade at theta=0.99, 1/80 sub-block `skip_attn_only_L20`, `coherent_steer_eps0.06`,
    and `evict_64_of_384`) survives when worker commitments are truncated from top-20 -> top-10 -> top-5 -> top-3
    or rounded from 4 decimals -> 2 decimals -> 1 decimal?!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from llmverify.metrics import RefStep
from llmverify.neural import (
    Axial2DScaleTxNumpy,
    DEFAULT_AXIAL2D_WEIGHTS_PATH,
    extract_span_raw120,
    fit_sku_scale,
)
from llmverify.stats import TriPowerConformalEProcess


def _transform_spans(spans: List[dict], k_cap: int, decimals: int) -> np.ndarray:
    arrs = []
    for sp in spans:
        steps = sp["steps"]
        if len(steps) < 16:
            continue
        w_tops = []
        r_steps = []
        for st in steps[:16]:
            if "prov_top" in st:
                pt = [(int(tk), round(float(lp), decimals)) for tk, lp in st["prov_top"][:k_cap]]
                rt = [(int(tk), float(lp)) for tk, lp in st["ref_top"]]
                rlp = float(st["ref_lp"])
            else:
                pt = [(int(tk), round(float(lp), decimals)) for tk, lp in st["w"][:k_cap]]
                rt = [(int(tk), float(lp)) for tk, lp in st["r"]]
                rlp = float(next((lp for tk, lp in st["r"] if int(tk) == int(st["tid"])), st["r"][-1][1]))
            w_tops.append(pt)
            r_steps.append(RefStep(top=rt, lp=rlp))
        arrs.append(extract_span_raw120(w_tops, r_steps, span_len=16))
    return np.stack(arrs, axis=0)


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-spans-json", required=True)
    ap.add_argument("--ae-spans", required=True)
    ap.add_argument("--aw-spans", required=True)
    ap.add_argument("--az-spans", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    live = json.loads(Path(args.live_spans_json).read_text())
    by_ep = live.get("spans_by_endpoint") or live
    ae = json.loads(Path(args.ae_spans).read_text())
    aw = json.loads(Path(args.aw_spans).read_text())
    az = json.loads(Path(args.az_spans).read_text())

    clean_eps = [
        "1214:deepseek", "1214:cloudflare", "1214:parasail/fp8", "1214:primeintellect",
        "1214:makora/fp8", "1214:modal", "1214:cohere/fp8", "1214:inferact-vllm",
        "1214:pareto-inference/fp8", "1214:particle-ai/us",
    ]
    from collections import defaultdict
    groups: Dict[str, List[dict]] = defaultdict(list)
    for ep in clean_eps:
        for i, sp in enumerate(by_ep.get(ep, [])):
            gk = next((f"{ep}|{sp[k]}" for k in ("key", "prompt_id", "pid", "prompt_idx") if sp.get(k) is not None), f"{ep}|reply_{i // 10}")
            groups[gk].append(sp)
    gkeys = sorted(groups.keys())
    rng = np.random.default_rng(10542)
    perm = rng.permutation(len(gkeys))
    mid = len(gkeys) // 2
    cal_g = [gkeys[i] for i in perm[:mid]]
    held_g = [gkeys[i] for i in perm[mid:]]
    assert set(cal_g).isdisjoint(set(held_g))
    cal_spans = [sp for gk in cal_g for sp in groups[gk]]
    held_spans = [sp for gk in held_g for sp in groups[gk]]

    targets = {
        "oracle_gate_th0.99": az["oracle_agreed_gate_th0.99"],
        "realistic_gate_th0.95": az["realistic_gate_th0.95"],
        "skip_attn_only_L20": ae["skip_attn_only_L20"],
        "coherent_steer_eps0.06": aw["coherent_steer_eps0.06"],
        "ffn_lora_eps0.20": aw["ffn_lora_all40_eps0.20"],
    }
    configs = [
        ("K20_d4 (baseline)", 20, 4),
        ("K10_d4", 10, 4),
        ("K5_d4 (Fireworks)", 5, 4),
        ("K3_d4", 3, 4),
        ("K20_d2 (2-dec)", 20, 2),
        ("K20_d1 (1-dec)", 20, 1),
        ("K5_d2 (compact)", 5, 2),
    ]
    tx = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)

    out_res: Dict[str, Any] = {}
    print(f"{'Config':18s} | {'HeldFA':>6s} | {'Orcl0.99':>12s} | {'Real0.95':>12s} | {'SkipAttn':>12s} | {'Steer.06':>12s} | {'FFN.20':>12s}")
    print("-" * 102)
    for cname, k_cap, dec in configs:
        cal_raw = _transform_spans(cal_spans, k_cap, dec)
        held_raw = _transform_spans(held_spans, k_cap, dec)
        sku = fit_sku_scale(cal_raw)
        cal_sc = np.sort(tx.anomaly_score(cal_raw, sku))
        held_sc = tx.anomaly_score(held_raw, sku)
        n_cal = len(cal_sc)

        def _cs(sc):
            lo = np.searchsorted(cal_sc, sc, side="left")
            hi = np.searchsorted(cal_sc, sc, side="right")
            return (lo + rng.uniform(0.0, 1.0, size=len(sc)) * (hi - lo + 1.0)) / float(n_cal + 1)

        # Held-out clean FA over 100 streams x 80 spans
        fa = 0
        for _ in range(100):
            ep = TriPowerConformalEProcess(changepoint=True)
            for s in _cs(held_sc[rng.choice(len(held_sc), size=80, replace=True)]):
                if ep.update(float(s)) >= 1000.0:
                    fa += 1
                    break

        row: Dict[str, Any] = {"k_cap": k_cap, "decimals": dec, "held_fa_100": fa, "attacks": {}}
        cols = []
        for aname, aspans in targets.items():
            asc = tx.anomaly_score(_transform_spans(aspans, k_cap, dec), sku)
            auc = _auroc(asc, held_sc)
            hits = []
            for _ in range(60):
                ep = TriPowerConformalEProcess(changepoint=True)
                for st, s in enumerate(_cs(asc[rng.choice(len(asc), size=80, replace=True)]), 1):
                    if ep.update(float(s)) >= 1000.0:
                        hits.append(st * 16)
                        break
            cr = len(hits) / 60.0
            mt = int(np.median(hits)) if hits else None
            row["attacks"][aname] = {"auroc": round(auc, 4), "catch_rate": round(cr, 4), "med_tokens": mt}
            cols.append(f"{auc:.2f}/{cr*100:3.0f}%/{str(mt)+'t' if mt else '—':>4s}")
        out_res[cname] = row
        print(f"{cname:18s} | {fa:2d}/100 | {cols[0]:>12s} | {cols[1]:>12s} | {cols[2]:>12s} | {cols[3]:>12s} | {cols[4]:>12s}", flush=True)

    Path(args.out).write_text(json.dumps({
        "experiment": "suite105_exp_bd_commit_bandwidth_ablation",
        "results": out_res,
    }, indent=2) + "\n")
    print(f"[Exp BD] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
