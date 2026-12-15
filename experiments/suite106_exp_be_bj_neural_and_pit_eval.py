#!/usr/bin/env python3
"""Suite 106 Standalone Producer: Zero-Shot `Axial2D v2` Evaluations for Exps BE, BJ (and BN)
+ Exact Conditional-Variance Midpoint PIT & Randomized PIT Re-Scoring for Exp BE!

Addresses Suite 106 audit P0 #2 (exact discrete midpoint PIT variance `(1 - sum q_i^3) / 12` and
exact randomized PIT `u ~ Uniform(cdf_lo, cdf_hi)`) and P1 #10 (reproducible standalone producer
for `exp_be_zeroshot_neural_eval.json` and `exp_bj_zeroshot_neural_eval.json`).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from llmverify.metrics import RefStep
from llmverify.neural import (
    DEFAULT_AXIAL2D_WEIGHTS_PATH,
    Axial2DScaleTxNumpy,
    extract_span_raw120,
    fit_sku_scale,
)
from llmverify.stats import TriPowerConformalEProcess


CLEAN_ENDPOINTS = [
    "1214:deepseek", "1214:cloudflare", "1214:parasail/fp8", "1214:primeintellect",
    "1214:makora/fp8", "1214:novita/fp8", "1214:together/fp8", "1214:siliconflow/fp8",
    "1214:modal/fast", "1214:inceptron/fp8",
]


def _extract_spans(spans: List[dict]) -> np.ndarray:
    arrs = []
    for sp in spans:
        steps = sp.get("steps") or []
        if len(steps) < 16:
            continue
        wt, rs = [], []
        for st in steps[:16]:
            if "prov_top20" in st:
                pt = [(int(tk), float(lp)) for tk, lp in st["prov_top20"][:20]]
                rt = [(int(tk), float(lp)) for tk, lp in st["ref_top20"]]
                cid = int(st.get("chosen_id", rt[0][0]))
                rlp = float(next((lp for tk, lp in rt if tk == cid), rt[-1][1]))
            elif "prov_top" in st:
                pt = [(int(tk), float(lp)) for tk, lp in st["prov_top"][:20]]
                rt = [(int(tk), float(lp)) for tk, lp in st["ref_top"]]
                rlp = float(st["ref_lp"])
            else:
                pt = [(int(tk), float(lp)) for tk, lp in st["w"][:20]]
                rt = [(int(tk), float(lp)) for tk, lp in st["r"]]
                rlp = float(next((lp for tk, lp in rt if tk == int(st["tid"])), rt[-1][1]))
            wt.append(pt)
            rs.append(RefStep(top=rt, lp=rlp))
        arrs.append(extract_span_raw120(wt, rs, span_len=16))
    return np.stack(arrs, axis=0).astype(np.float32) if arrs else np.zeros((0, 16, 120), dtype=np.float32)


def _auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) == 0 or len(pos) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _eval_stream_catch(cal_sc: np.ndarray, atk_sc: np.ndarray, n_streams: int = 80, max_spans: int = 80, seed: int = 106) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    cs = np.sort(cal_sc)
    nc = len(cs)
    caught = 0
    delays: List[int] = []
    for _ in range(n_streams):
        idx = rng.choice(len(atk_sc), size=max_spans, replace=True)
        sc = atk_sc[idx]
        lo = np.searchsorted(cs, sc, side="left")
        hi = np.searchsorted(cs, sc, side="right")
        svals = (lo + rng.uniform(0.0, 1.0, size=max_spans) * (hi - lo + 1.0)) / float(nc + 1)
        ep = TriPowerConformalEProcess(changepoint=True)
        for j, sv in enumerate(svals, start=1):
            if ep.update(float(sv)) >= 1000.0:
                caught += 1
                delays.append(j * 16)
                break
    return {
        "catch_rate": round(caught / float(n_streams), 4),
        "med_tokens": int(np.median(delays)) if delays else None,
    }


def _recompute_exact_pit_from_spans(spans: List[dict], seed: int) -> Dict[str, Any]:
    """Compute exact conditional-variance discrete midpoint PIT `(1 - sum q_i^3) / 12` and
    exact randomized PIT `u ~ Uniform(cdf_lo, cdf_lo + q_c)` (with prompt-grouped SE too!)."""
    rng = random.Random(seed)
    mid_vals: List[float] = []
    mid_vars: List[float] = []
    rand_vals: List[float] = []
    by_prompt_rand: Dict[int, List[float]] = {}
    for sp in spans:
        pidx = int(sp.get("prompt_idx", 0))
        for st in sp.get("steps") or []:
            rtop = st.get("ref_top20") or []
            cid = int(st.get("chosen_id", -1))
            if not rtop:
                continue
            rmap = {int(tk): float(lp) for tk, lp in rtop}
            if cid not in rmap:
                continue
            ps = [math.exp(max(-30.0, float(lp))) for _, lp in rtop]
            psum = sum(ps)
            if psum <= 1e-12:
                continue
            qs = [p / psum for p in ps]
            cdf_lo = 0.0
            q_c = qs[-1]
            for (tk, _), q in zip(rtop, qs):
                if int(tk) == cid:
                    q_c = q
                    break
                cdf_lo += q
            mid_vals.append(cdf_lo + 0.5 * q_c)
            mid_vars.append(max(0.0, (1.0 - sum(q * q * q for q in qs)) / 12.0))
            u = cdf_lo + rng.random() * q_c
            rand_vals.append(u)
            by_prompt_rand.setdefault(pidx, []).append(u)

    n = len(mid_vals)
    if n == 0:
        return {"n_pit_tokens": 0}
    mid_mean = float(np.mean(mid_vals))
    mid_se = math.sqrt(sum(mid_vars)) / n
    mid_z = (mid_mean - 0.5) / max(mid_se, 1e-12)
    rand_mean = float(np.mean(rand_vals))
    rand_z = (rand_mean - 0.5) / math.sqrt(1.0 / (12.0 * n))
    # Prompt-clustered mean & SE of randomized PIT (accounts for within-prompt autocorrelation!)
    p_means = [float(np.mean(vs)) for vs in by_prompt_rand.values() if vs]
    p_se = float(np.std(p_means, ddof=1) / math.sqrt(len(p_means))) if len(p_means) > 1 else 0.0
    p_z = (float(np.mean(p_means)) - 0.5) / max(p_se, 1e-12) if p_se > 0 else 0.0
    return {
        "n_pit_tokens": n,
        "pit_mid_mean": round(mid_mean, 4),
        "pit_mid_cond_z": round(mid_z, 2),
        "pit_mid_cond_p": round(math.erfc(abs(mid_z) / math.sqrt(2.0)), 6),
        "pit_rand_mean": round(rand_mean, 4),
        "pit_rand_z": round(rand_z, 2),
        "pit_rand_p": round(math.erfc(abs(rand_z) / math.sqrt(2.0)), 6),
        "pit_prompt_cluster_z": round(p_z, 2),
        "pit_prompt_cluster_p": round(math.erfc(abs(p_z) / math.sqrt(2.0)), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored-dir", required=True)
    args = ap.parse_args()
    sd = Path(args.scored_dir)

    live = json.loads((sd / "exp_m_axial2d_b200_spans.json").read_text())
    by_ep = live.get("spans_by_endpoint") or live
    cal_spans = [sp for ep in CLEAN_ENDPOINTS for sp in by_ep.get(ep, [])]
    cal_raw = _extract_spans(cal_spans)
    sku = fit_sku_scale(cal_raw)
    tx = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)
    cal_sc = tx.anomaly_score(cal_raw, sku)
    print(f"[Producer] Loaded {len(cal_raw)} clean live calibration spans; Axial2D cal mean={float(np.mean(cal_sc)):.4f}", flush=True)

    # 1. Exp BE: Zero-Shot Axial2D + Exact Conditional-Variance & Randomized PIT!
    be_sp_path = sd / "exp_be_t1_spans_b200.json"
    if be_sp_path.exists():
        be_sp = json.loads(be_sp_path.read_text()).get("spans_by_regime") or {}
        hon_raw = _extract_spans(be_sp.get("honest_T1.0", []))
        hon_sc = tx.anomaly_score(hon_raw, sku)
        be_out: Dict[str, Any] = {}
        for idx, (reg, sps) in enumerate(be_sp.items()):
            raw = _extract_spans(sps)
            if len(raw) == 0:
                continue
            sc = tx.anomaly_score(raw, sku)
            st = _eval_stream_catch(cal_sc, sc, seed=10610 + idx)
            pit = _recompute_exact_pit_from_spans(sps, seed=10650 + idx)
            be_out[reg] = {
                "auroc_vs_honest_t1": round(_auroc(hon_sc, sc), 4),
                "axial2d_catch_rate": st["catch_rate"],
                "axial2d_med_tokens": st["med_tokens"],
                "mean_score": round(float(np.mean(sc)), 4),
                "exact_pit": pit,
            }
            print(
                f"  [BE] {reg:28s} | AUROC={be_out[reg]['auroc_vs_honest_t1']:.4f} "
                f"| catch={st['catch_rate']*100:5.1f}% | med={str(st['med_tokens']):>4s} "
                f"| condZ={pit.get('pit_mid_cond_z', 0):+5.2f} | randZ={pit.get('pit_rand_z', 0):+5.2f} | clusZ={pit.get('pit_prompt_cluster_z', 0):+5.2f}",
                flush=True,
            )
        (sd / "exp_be_zeroshot_neural_eval.json").write_text(json.dumps({
            "experiment": "suite106_exp_be_zeroshot_neural_and_exact_pit",
            "n_cal_live_clean_spans": int(len(cal_raw)),
            "results": be_out,
        }, indent=2))

    # 2. Exp BJ: Zero-Shot Axial2D on DSpark standard vs FLy!
    bj_sp_path = sd / "exp_bj_dspark_spans_b200.json"
    if bj_sp_path.exists():
        bj_sp = json.loads(bj_sp_path.read_text()).get("spans_by_mode") or {}
        base_t0_sc = tx.anomaly_score(_extract_spans(bj_sp.get("no_spec_baseline_T0", [])), sku)
        base_t1_sc = tx.anomaly_score(_extract_spans(bj_sp.get("no_spec_baseline_T1", [])), sku)
        bj_out: Dict[str, Any] = {}
        for idx, (mode, sps) in enumerate(bj_sp.items()):
            raw = _extract_spans(sps)
            if len(raw) == 0:
                continue
            sc = tx.anomaly_score(raw, sku)
            st = _eval_stream_catch(cal_sc, sc, seed=10680 + idx)
            ref_base = base_t1_sc if mode.endswith("_T1") else base_t0_sc
            bj_out[mode] = {
                "auroc_vs_no_spec": round(_auroc(ref_base, sc), 4),
                "axial2d_catch_rate": st["catch_rate"],
                "axial2d_med_tokens": st["med_tokens"],
                "mean_score": round(float(np.mean(sc)), 4),
            }
            print(f"  [BJ] {mode:24s} | AUROC={bj_out[mode]['auroc_vs_no_spec']:.4f} | catch={st['catch_rate']*100:5.1f}%", flush=True)
        (sd / "exp_bj_zeroshot_neural_eval.json").write_text(json.dumps({
            "experiment": "suite106_exp_bj_zeroshot_neural",
            "n_cal_live_clean_spans": int(len(cal_raw)),
            "results": bj_out,
        }, indent=2))

    # 3. Exp BN (Suite 107): Zero-Shot Axial2D on true unit-RMS steering at T=1.0!
    bn_sp_path = sd / "exp_bn_t1_steer_spans_b200.json"
    if bn_sp_path.exists():
        bn_sp = json.loads(bn_sp_path.read_text()).get("spans_by_regime") or {}
        hon_raw = _extract_spans(bn_sp.get("honest_T1.0", []))
        hon_sc = tx.anomaly_score(hon_raw, sku)
        bn_out: Dict[str, Any] = {}
        for idx, (reg, sps) in enumerate(bn_sp.items()):
            raw = _extract_spans(sps)
            if len(raw) == 0:
                continue
            sc = tx.anomaly_score(raw, sku)
            st = _eval_stream_catch(cal_sc, sc, seed=10710 + idx)
            bn_out[reg] = {
                "auroc_vs_honest_t1": round(_auroc(hon_sc, sc), 4),
                "axial2d_catch_rate": st["catch_rate"],
                "axial2d_med_tokens": st["med_tokens"],
                "mean_score": round(float(np.mean(sc)), 4),
            }
            print(f"  [BN] {reg:28s} | AUROC={bn_out[reg]['auroc_vs_honest_t1']:.4f} | catch={st['catch_rate']*100:5.1f}% | med={st['med_tokens']}", flush=True)
        (sd / "exp_bn_zeroshot_neural_eval.json").write_text(json.dumps({
            "experiment": "suite107_exp_bn_zeroshot_neural",
            "n_cal_live_clean_spans": int(len(cal_raw)),
            "results": bn_out,
        }, indent=2))


if __name__ == "__main__":
    main()
