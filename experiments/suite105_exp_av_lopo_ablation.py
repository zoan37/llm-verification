#!/usr/bin/env python3
"""Suite 105 Exp AV-LOPO (v2 — Strict Prompt-Grouped Split + Exact Randomized Conformal Rank):
Strict Leave-One-Provider-Out (LOPO) Audit & Unified 4-Detector Post-80k-Warmup Benchmark
on 10 Live Clean DeepSeek-V4.1-Flash-1214 Endpoints!

Fixes from 3-way adversarial audit:
  1. Uses exact randomized conformal rank smoothing `(lo + u * (hi - lo + 1)) / (n_cal + 1)`
  2. Speed benchmark uses STRICT REPLY/PROMPT-GROUPED 50/50 split (zero reply overlap between
     calibration and holdout!) and compares ALL 4 detectors (`PlainMP`, `CP-MP`, `TriPower`,
     `PolyCP`) on the EXACT same split and seed.
  3. Reports exact unique source span & token counts alongside bootstrap stream resampling counts.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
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
from llmverify.stats import (
    MultiPowerConformalEProcess,
    PolynomialConformalChangepointEProcess,
    TriPowerConformalEProcess,
)


class PolyCPMix05:
    def __init__(self, powers=(2.0, 4.0, 8.0, 16.0), mix_eps: float = 0.5) -> None:
        self.powers = tuple(float(k) for k in powers)
        self.mix_eps = float(mix_eps)
        self.t = 0
        self._log_w = float("-inf")
        self.wealth = 0.0
        self.max_wealth = 0.0

    def update(self, s: float) -> float:
        self.t += 1
        s_c = min(max(float(s), 0.0), 1.0)
        raw = sum(k * (s_c ** (k - 1.0)) for k in self.powers) / len(self.powers)
        e_t = max((1.0 - self.mix_eps) + self.mix_eps * raw, 1e-300)
        log_pi = -math.log(self.t) - math.log(self.t + 1)
        if self._log_w == float("-inf"):
            log_base = log_pi
        else:
            m = max(self._log_w, log_pi)
            log_base = m + math.log(math.exp(self._log_w - m) + math.exp(log_pi - m))
        self._log_w = log_base + math.log(e_t)
        self.wealth = math.exp(min(self._log_w, 700.0))
        if self.wealth > self.max_wealth:
            self.max_wealth = self.wealth
        return self.wealth


def _spans_to_raw120(spans: List[dict]) -> np.ndarray:
    arrs = []
    for sp in spans:
        steps = sp["steps"]
        if len(steps) < 16:
            continue
        if "prov_top" in steps[0]:
            w_tops = [[(int(tk), float(lp)) for tk, lp in st["prov_top"]] for st in steps[:16]]
            r_steps = [
                RefStep(top=[(int(tk), float(lp)) for tk, lp in st["ref_top"]], lp=float(st["ref_lp"]))
                for st in steps[:16]
            ]
        else:
            w_tops = [[(int(tk), float(lp)) for tk, lp in st["w"]] for st in steps[:16]]
            r_steps = [
                RefStep(
                    top=[(int(tk), float(lp)) for tk, lp in st["r"]],
                    lp=float(next((lp for tk, lp in st["r"] if int(tk) == int(st["tid"])), st["r"][-1][1])),
                )
                for st in steps[:16]
            ]
        arrs.append(extract_span_raw120(w_tops, r_steps, span_len=16))
    return np.stack(arrs, axis=0)


def _group_key(ep: str, sp: dict, idx: int) -> str:
    for k in ("key", "prompt_id", "pid", "prompt_idx"):
        if sp.get(k) is not None:
            return f"{ep}|{sp[k]}"
    return f"{ep}|reply_{idx // 10}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-spans-json", required=True)
    ap.add_argument("--ae-spans", required=True)
    ap.add_argument("--ao-spans", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    live = json.loads(Path(args.live_spans_json).read_text())
    ae = json.loads(Path(args.ae_spans).read_text())
    ao = json.loads(Path(args.ao_spans).read_text())
    by_ep = live.get("spans_by_endpoint") or live

    clean_eps = [
        "1214:deepseek", "1214:cloudflare", "1214:parasail/fp8", "1214:primeintellect",
        "1214:makora/fp8", "1214:modal", "1214:cohere/fp8", "1214:inferact-vllm",
        "1214:pareto-inference/fp8", "1214:particle-ai/us",
    ]
    raw_by_ep = {ep: _spans_to_raw120(by_ep[ep]) for ep in clean_eps if ep in by_ep}
    total_unique_spans = sum(len(v) for v in raw_by_ep.values())
    tx = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)
    rng = np.random.default_rng(10588)

    # 1. Strict Leave-One-Provider-Out (LOPO) bootstrap audit (100 streams x 500 spans/provider = 1,000 streams)
    lopo: Dict[str, Any] = {}
    totals = {"cp_mp": 0, "poly_cp_pwr": 0, "poly_cp_mix05": 0, "shift_robust_mp3": 0}
    print(f"{'Held-out Endpoint':28s} | {'Spans':>5s} | {'Mean s':>7s} | {'CP-MP':>7s} | {'PolyCP':>7s} | {'Mix0.5':>7s} | {'TriPwr':>7s}")
    print("-" * 88)
    for held in clean_eps:
        cal_raw = np.concatenate([raw_by_ep[ep] for ep in clean_eps if ep != held], axis=0)
        sku_scale = fit_sku_scale(cal_raw)
        cal_scores = np.sort(tx.anomaly_score(cal_raw, sku_scale))
        held_scores = tx.anomaly_score(raw_by_ep[held], sku_scale)
        n_cal = len(cal_scores)

        def _cs(sc):
            lo = np.searchsorted(cal_scores, sc, side="left")
            hi = np.searchsorted(cal_scores, sc, side="right")
            return (lo + rng.uniform(0.0, 1.0, size=len(sc)) * (hi - lo + 1.0)) / float(n_cal + 1)

        mean_s = float(np.mean(_cs(held_scores)))
        fa = {k: 0 for k in totals}
        for _ in range(100):
            cs = _cs(held_scores[rng.choice(len(held_scores), size=500, replace=True)])
            d1 = MultiPowerConformalEProcess(changepoint=True)
            d2 = PolynomialConformalChangepointEProcess()
            d3 = PolyCPMix05()
            d4 = TriPowerConformalEProcess(changepoint=True)
            h = {k: False for k in fa}
            for s in cs:
                sf = float(s)
                if d1.update(sf) >= 1000.0: h["cp_mp"] = True
                if d2.update(sf) >= 1000.0: h["poly_cp_pwr"] = True
                if d3.update(sf) >= 1000.0: h["poly_cp_mix05"] = True
                if d4.update(sf) >= 1000.0: h["shift_robust_mp3"] = True
            for k, v in h.items():
                fa[k] += int(v)
                totals[k] += int(v)
        lopo[held] = {"n_spans": len(held_scores), "mean_conformal_s": round(mean_s, 4), "fa_of_100x500sp_bootstrap": fa}
        print(f"{held:28s} | {len(held_scores):5d} | {mean_s:7.4f} | {fa['cp_mp']:3d}/100 | {fa['poly_cp_pwr']:3d}/100 | {fa['poly_cp_mix05']:3d}/100 | {fa['shift_robust_mp3']:3d}/100", flush=True)
    print("-" * 88)
    print(f"TOTAL (1,000 bootstrap streams x 500 spans from {total_unique_spans} unique spans / {total_unique_spans*16} tok): {totals}", flush=True)

    # 2. STRICT REPLY/PROMPT-GROUPED 50/50 split (ZERO reply overlap between cal & held-out!)
    #    Compare ALL 4 detectors (`PlainMP`, `CP-MP`, `TriPower`, `PolyCP`) on the EXACT same split & seed!
    groups: Dict[str, List[dict]] = defaultdict(list)
    for ep in clean_eps:
        for i, sp in enumerate(by_ep.get(ep, [])):
            groups[_group_key(ep, sp, i)].append(sp)
    gkeys = sorted(groups.keys())
    perm_g = rng.permutation(len(gkeys))
    mid_g = len(gkeys) // 2
    cal_g = [gkeys[i] for i in perm_g[:mid_g]]
    held_g = [gkeys[i] for i in perm_g[mid_g:]]
    assert set(cal_g).isdisjoint(set(held_g)), "Reply-group split leaked!"
    cal_spans_g = [sp for gk in cal_g for sp in groups[gk]]
    held_spans_g = [sp for gk in held_g for sp in groups[gk]]

    cal_raw_g = _spans_to_raw120(cal_spans_g)
    held_raw_g = _spans_to_raw120(held_spans_g)
    sku_g = fit_sku_scale(cal_raw_g)
    cal_sc_g = np.sort(tx.anomaly_score(cal_raw_g, sku_g))
    held_sc_g = tx.anomaly_score(held_raw_g, sku_g)
    n_cal_g = len(cal_sc_g)

    def _cs2(sc):
        lo = np.searchsorted(cal_sc_g, sc, side="left")
        hi = np.searchsorted(cal_sc_g, sc, side="right")
        return (lo + rng.uniform(0.0, 1.0, size=len(sc)) * (hi - lo + 1.0)) / float(n_cal_g + 1)

    # Held-out reply-grouped FA (200 bootstrap streams x 500 spans)
    grouped_fa = {"plain_mp": 0, "cp_mp": 0, "shift_robust_mp3": 0, "poly_cp_pwr": 0}
    for _ in range(200):
        cs = _cs2(held_sc_g[rng.choice(len(held_sc_g), size=500, replace=True)])
        d0 = MultiPowerConformalEProcess(changepoint=False)
        d1 = MultiPowerConformalEProcess(changepoint=True)
        d2 = TriPowerConformalEProcess(changepoint=True)
        d3 = PolynomialConformalChangepointEProcess()
        h = {k: False for k in grouped_fa}
        for s in cs:
            sf = float(s)
            if d0.update(sf) >= 1000.0: h["plain_mp"] = True
            if d1.update(sf) >= 1000.0: h["cp_mp"] = True
            if d2.update(sf) >= 1000.0: h["shift_robust_mp3"] = True
            if d3.update(sf) >= 1000.0: h["poly_cp_pwr"] = True
        for k, v in h.items():
            grouped_fa[k] += int(v)
    print(f"\n[Prompt-Grouped 50/50 Split: {len(cal_g)} cal replies ({n_cal_g} spans) / {len(held_g)} held replies ({len(held_sc_g)} spans), 0 overlap]")
    print(f"  Held-out bootstrap FA (200 x 500 spans): {grouped_fa}", flush=True)

    attacks = {
        "skip_L20": tx.anomaly_score(_spans_to_raw120(ae["skip_L20"]), sku_g),
        "skip_attn_only_L20": tx.anomaly_score(_spans_to_raw120(ae["skip_attn_only_L20"]), sku_g),
        "evict_64_of_384": tx.anomaly_score(_spans_to_raw120(ao["evict_64_of_384"]), sku_g),
        "sleeper_skip2L_after32": tx.anomaly_score(_spans_to_raw120(ao["sleeper_skip2L_after32"]), sku_g),
    }
    speed_80k: Dict[str, Any] = {}
    print("\n[Unified Post-80,000-tok Warmup Speed (Same Prompt-Grouped Split, 60 trials)]")
    for aname, asc in attacks.items():
        dels = {k: [] for k in ("plain_mp", "cp_mp", "shift_robust_mp3", "poly_cp_pwr")}
        for _ in range(60):
            h_cs = _cs2(held_sc_g[rng.choice(len(held_sc_g), size=5000, replace=True)])
            a_cs = _cs2(asc[rng.choice(len(asc), size=160, replace=True)])
            d0 = MultiPowerConformalEProcess(changepoint=False)
            d1 = MultiPowerConformalEProcess(changepoint=True)
            d2 = TriPowerConformalEProcess(changepoint=True)
            d3 = PolynomialConformalChangepointEProcess()
            for s in h_cs:
                sf = float(s)
                d0.update(sf); d1.update(sf); d2.update(sf); d3.update(sf)
            hit = {k: None for k in dels}
            for step, s in enumerate(a_cs, 1):
                sf = float(s)
                if hit["plain_mp"] is None and d0.update(sf) >= 1000.0: hit["plain_mp"] = step * 16
                if hit["cp_mp"] is None and d1.update(sf) >= 1000.0: hit["cp_mp"] = step * 16
                if hit["shift_robust_mp3"] is None and d2.update(sf) >= 1000.0: hit["shift_robust_mp3"] = step * 16
                if hit["poly_cp_pwr"] is None and d3.update(sf) >= 1000.0: hit["poly_cp_pwr"] = step * 16
            for k, v in hit.items():
                if v is not None:
                    dels[k].append(v)
        speed_80k[aname] = {
            k: {"catch": round(len(v) / 60.0, 4), "med_tok": int(np.median(v)) if v else None}
            for k, v in dels.items()
        }
        print(f"  {aname:22s} | PlainMP={speed_80k[aname]['plain_mp']} | CP-MP={speed_80k[aname]['cp_mp']} | TriPwr={speed_80k[aname]['shift_robust_mp3']} | PolyCP={speed_80k[aname]['poly_cp_pwr']}", flush=True)

    Path(args.out).write_text(json.dumps({
        "experiment": "suite105_exp_av_lopo_ablation",
        "split_method": "strict_reply_prompt_grouped_50_50_zero_overlap",
        "total_unique_source_spans": total_unique_spans,
        "total_unique_source_tokens": total_unique_spans * 16,
        "grouped_split_cal_replies": len(cal_g),
        "grouped_split_cal_spans": n_cal_g,
        "grouped_split_held_replies": len(held_g),
        "grouped_split_held_spans": len(held_sc_g),
        "grouped_heldout_fa_200x500sp_bootstrap": grouped_fa,
        "lopo_by_endpoint": lopo,
        "lopo_totals_1000x500sp_bootstrap": totals,
        "speed_after_80k_warmup": speed_80k,
    }, indent=2) + "\n")
    print(f"[Exp AV-LOPO v2] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
