#!/usr/bin/env python3
"""Suite 104 Exp AD: Silicon Archaeology — Inferring Live OpenRouter Providers' Hardware Family
(Blackwell SM100 vs Hopper SM90 vs Custom ASIC) from Dual-Silicon Logprob & Regret Asymmetry!

Across all 30 live OpenRouter DeepSeek-V4.1-Flash-1214 endpoints + local self-baselines
(`self:b200_1214` SM100 and `self:h200_1214` SM90), computes:
  1. `delta_reg = reg_B200 - reg_H200` (negative => closer to SM100 Blackwell; positive => closer to SM90 Hopper!)
  2. For logprob-capable endpoints: `delta_wgap = wgap_B200 - wgap_H200` and exact per-token `|lp_prov - lp_B200|` vs `|lp_prov - lp_H200|`
  3. Exact pairwise output-agreement / reply-similarity clustering across all 26 Wave-1 endpoints to identify
     shared upstream serving clusters & identical backend stacks!
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _load_json(p: Path) -> dict:
    return json.loads(p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master-json", required=True)
    ap.add_argument("--scored-dir", required=True)
    ap.add_argument("--wave1-jsonl", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    master = _load_json(Path(args.master_json))
    scored_dir = Path(args.scored_dir)

    # 1. Calibrate self-baseline anchors (known SM100 vs SM90!)
    xsil = master["cross_silicon_matrix"]
    b_self = xsil["self:b200_1214"]
    h_self = xsil["self:h200_1214"]
    b_anchor_dreg = b_self["b200_1214"]["A_short_t0_regret"] - b_self["h200_1214"]["A_short_t0_regret"]
    h_anchor_dreg = h_self["b200_1214"]["A_short_t0_regret"] - h_self["h200_1214"]["A_short_t0_regret"]
    b_anchor_dwgap = (b_self["b200_1214"]["B_wgap_skip0"] or 0.0) - (b_self["h200_1214"]["B_wgap_skip0"] or 0.0)
    h_anchor_dwgap = (h_self["b200_1214"]["B_wgap_skip0"] or 0.0) - (h_self["h200_1214"]["B_wgap_skip0"] or 0.0)
    mid_dreg = 0.5 * (b_anchor_dreg + h_anchor_dreg)
    mid_dwgap = 0.5 * (b_anchor_dwgap + h_anchor_dwgap)
    # Note: because wgap_B200 vs wgap_H200 has an asymmetric self-offset (b_anchor_dwgap != 0),
    # we compare each endpoint's (d_wgap, d_reg) directly to the empirical anchor midpoint!
    print(f"=== SILICON ANCHORS ===")
    print(f"  Known SM100 Blackwell (self:b200_1214): d_reg(B-H)={b_anchor_dreg:+.5f} | d_wgap(B-H)={b_anchor_dwgap:+.5f}")
    print(f"  Known SM90  Hopper    (self:h200_1214): d_reg(B-H)={h_anchor_dreg:+.5f} | d_wgap(B-H)={h_anchor_dwgap:+.5f}")
    print(f"  Empirical Midpoints:                    d_reg_mid={mid_dreg:+.5f} | d_wgap_mid={mid_dwgap:+.5f}")

    # 2. Score all 26 Wave-1 endpoints + 4 newcomers!
    rows = []
    for r in master["wave1_endpoints"]:
        tag = r["tag"]
        b, h = r["b200_1214"], r["h200_1214"]
        b_s, h_s = b["A_short_t0_regret"], h["A_short_t0_regret"]
        b_l, h_l = b["C_22k_t0_regret"], h["C_22k_t0_regret"]
        d_reg_s = b_s - h_s
        d_reg_l = b_l - h_l
        d_reg = 0.5 * (d_reg_s + d_reg_l)
        wb, wh = b.get("wgap_B_skip0"), h.get("wgap_B_skip0")
        d_wgap = (wb - wh) if (wb is not None and wh is not None) else None

        w2 = next((x for x in master["wave2_confirmatory"] if x["tag"] == tag), None)
        w2_dreg = None
        if w2:
            w2_dreg = 0.5 * (
                (w2["b200_1214"]["short_t0_regret"] - w2["h200_1214"]["short_t0_regret"]) +
                (w2["b200_1214"]["long_19k_regret"] - w2["h200_1214"]["long_19k_regret"])
            )

        # Strictly consistent empirical anchor-midpoint rule across ALL 30 endpoints:
        #   - Primary (15/30 logprob-capable endpoints): d_wgap vs mid_dwgap (+0.0153 +/- 0.0025)
        #   - Fallback (15/30 no-logprob endpoints):     d_reg_short vs mid_dreg_short (+0.0035 +/- 0.0015)
        #     (matching short-only self-anchors strictly to short-only endpoint d_reg_s!)
        if r["verdict"] != "no_divergence_detected":
            inferred = "outlier_divergent"
        elif tag == "tenstorrent/fp8":
            inferred = "custom_asic_tenstorrent"
        elif d_wgap is not None:
            if d_wgap < mid_dwgap - 0.0025:
                inferred = "SM100_Blackwell_like"
            elif d_wgap > mid_dwgap + 0.0025:
                inferred = "SM90_Hopper_like"
            else:
                inferred = "SM100_Blackwell_like" if d_reg_s < mid_dreg - 0.0015 else ("SM90_Hopper_like" if d_reg_s > mid_dreg + 0.0015 else "ambiguous_neutral")
        else:
            if d_reg_s < mid_dreg - 0.0015:
                inferred = "SM100_Blackwell_like"
            elif d_reg_s > mid_dreg + 0.0015:
                inferred = "SM90_Hopper_like"
            else:
                inferred = "ambiguous_neutral"

        rows.append({
            "tag": tag,
            "adv_quant": r["advertised_quant"],
            "verdict": r["verdict"],
            "b200_short": b_s,
            "h200_short": h_s,
            "b200_22k": b_l,
            "h200_22k": h_l,
            "d_reg_short": round(d_reg_s, 5),
            "d_reg_long": round(d_reg_l, 5),
            "d_reg_avg": round(d_reg, 5),
            "wgap_b200": wb,
            "wgap_h200": wh,
            "d_wgap": round(d_wgap, 5) if d_wgap is not None else None,
            "w2_dreg": round(w2_dreg, 5) if w2_dreg is not None else None,
            "inferred_silicon": inferred,
        })

    # Add 4 newcomers from suite103_frontier_extensions
    nc = ((master.get("suite103_frontier_extensions") or {}).get("newcomers_30_of_30") or {}).get("newcomers") or {}
    for tag, d in nc.items():
        w2 = d.get("wave2") or {}
        if not w2:
            continue
        b_s, h_s = w2["b200_1214_short_reg"], w2["h200_1214_short_reg"]
        b_l, h_l = w2["b200_1214_long_reg"], w2["h200_1214_long_reg"]
        d_reg_s = b_s - h_s
        d_reg_l = b_l - h_l
        d_reg = 0.5 * (d_reg_s + d_reg_l)
        # Apply the EXACT SAME empirical anchor-midpoint fallback rule (d_reg_s vs mid_dreg +/- 0.0015)!
        if d_reg_s < mid_dreg - 0.0015:
            inferred = "SM100_Blackwell_like"
        elif d_reg_s > mid_dreg + 0.0015:
            inferred = "SM90_Hopper_like"
        else:
            inferred = "ambiguous_neutral"
        rows.append({
            "tag": tag,
            "adv_quant": "newcomer",
            "verdict": "newcomer_clean",
            "b200_short": b_s,
            "h200_short": h_s,
            "b200_22k": b_l,
            "h200_22k": h_l,
            "d_reg_short": round(d_reg_s, 5),
            "d_reg_long": round(d_reg_l, 5),
            "d_reg_avg": round(d_reg, 5),
            "wgap_b200": None,
            "wgap_h200": None,
            "d_wgap": None,
            "w2_dreg": round(d_reg, 5),
            "inferred_silicon": inferred,
        })

    # Sort from most SM100-Blackwell-like (negative d_wgap / d_reg) to most SM90-Hopper-like (positive)
    rows.sort(key=lambda x: (x["d_wgap"] if x["d_wgap"] is not None else x["d_reg_avg"] * 3.0))

    print("\n=== SILICON ARCHAEOLOGY ACROSS ALL 30 LIVE OPENROUTER ENDPOINTS ===")
    print(f"{'Endpoint':24s} | {'d_reg_s':>8s} | {'d_reg_l':>8s} | {'wgap B/H':>15s} | {'d_wgap':>8s} | {'Inferred Silicon'}")
    print("-" * 96)
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["inferred_silicon"]] = counts.get(r["inferred_silicon"], 0) + 1
        wg = f"{r['wgap_b200']:.4f}/{r['wgap_h200']:.4f}" if r["wgap_b200"] is not None else "—"
        dw = f"{r['d_wgap']:+.5f}" if r["d_wgap"] is not None else "—"
        print(f"{r['tag']:24s} | {r['d_reg_short']:+8.5f} | {r['d_reg_long']:+8.5f} | {wg:>15s} | {dw:>8s} | {r['inferred_silicon']}")

    # 3. Pairwise Exact-Output Agreement Clustering across Wave 1 Block A (12 short T=0 prompts!)
    ep_replies: Dict[str, Dict[str, str]] = {}
    for jpath in args.wave1_jsonl:
        p = Path(jpath)
        if not p.exists():
            continue
        with p.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("is_control_1017"):
                    continue
                if rec.get("block") != "A_short_t0":
                    continue
                tag = rec.get("tag")
                pid = rec.get("prompt_id")
                txt = rec.get("reply_text") or rec.get("content") or ""
                if not txt and isinstance(rec.get("response"), dict):
                    ch = (rec["response"].get("choices") or [{}])[0]
                    txt = ((ch.get("message") or {}).get("content") or "")
                if tag and pid and txt:
                    ep_replies.setdefault(tag, {})[pid] = txt[:256]

    tags = sorted(ep_replies.keys())
    top_pairs = []
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            ta, tb = tags[i], tags[j]
            shared = set(ep_replies[ta]) & set(ep_replies[tb])
            if not shared:
                continue
            exact_full = 0
            char_matches = []
            for pid in shared:
                a, b = ep_replies[ta][pid], ep_replies[tb][pid]
                if a == b:
                    exact_full += 1
                lcp = 0
                for x, y in zip(a, b):
                    if x == y:
                        lcp += 1
                    else:
                        break
                char_matches.append(lcp / max(min(len(a), len(b)), 1))
            mean_lcp = statistics.mean(char_matches)
            top_pairs.append((mean_lcp, exact_full, len(shared), ta, tb))
    top_pairs.sort(reverse=True)
    print("\n=== TOP 15 PAIRWISE IDENTICAL / SHARED-STACK ENDPOINT PAIRS (Block A T=0 256-char LCP) ===")
    for lcp, ex, n, ta, tb in top_pairs[:15]:
        print(f"  {ta:22s} <-> {tb:22s} | mean_LCP={lcp*100:5.1f}% | exact_256ch={ex:2d}/{n}")

    out_obj = {
        "experiment": "suite104_exp_ad_silicon_archaeology",
        "anchors": {
            "self_b200_sm100": {"d_reg_short": round(b_anchor_dreg, 5), "d_wgap": round(b_anchor_dwgap, 5)},
            "self_h200_sm90": {"d_reg_short": round(h_anchor_dreg, 5), "d_wgap": round(h_anchor_dwgap, 5)},
            "empirical_midpoints": {"d_reg": round(mid_dreg, 5), "d_wgap": round(mid_dwgap, 5)},
        },
        "silicon_counts": counts,
        "endpoints": rows,
        "top20_shared_stack_pairs": [
            {"a": ta, "b": tb, "mean_lcp_256ch": round(lcp, 4), "exact_256ch_prompts": f"{ex}/{n}"}
            for lcp, ex, n, ta, tb in top_pairs[:20]
        ],
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"\n[Exp AD] Counts: {counts}")
    print(f"[Exp AD] WROTE {args.out}")


if __name__ == "__main__":
    main()
