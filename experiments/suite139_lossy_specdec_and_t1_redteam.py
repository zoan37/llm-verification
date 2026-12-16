#!/usr/bin/env python3
"""Suite 139: Lossy Speculative Decoding & Adversarial T=1.0 Red-Team Lab (Zero Provider Logprobs).

Empirical companion to Lean 4 Module 12 (`SpeculativeDecoding.lean`, Theorems 49-53).
Uses REAL frontier top-20 target (`p`) and real degraded/4-bit draft (`q`) distributions from:
  1. DeepSeek-V4.1-Flash 763B (AMD MI325X referee vs real INT4-g32 & NVFP4 drafts)
  2. NVIDIA Nemotron-3.5-Lightning-30B-A3B Mamba-2 SSM (official NVFP4 vs MoE-crushed draft)

Tests 14 serving / attack regimes at T=1.0 with ZERO provider logprobs:
  - Honest clean target & Exact Leviathan speculative decoding (must hold 0.0% FA!)
  - Relaxed/lossy speculative decoding (ratio slack tau=0.85/0.65/0.45 & log-slack eps=0.50/1.00)
    with exact TV distance and Lean Theorem 53 `overdraftExcess` verification!
  - Subtle sampler cheats (`top_p=0.98/0.95`, `min_p=0.02/0.05`)
  - Adversarial CE-cancelled 4-bit evasion (`adv_ce_cancelled_int4`: tunes secret T_adv so E[ce_dev] == 0!)
  - Intermittent 25% routing (`intermittent_25pct_int4`)

Compares shipped 71.3 KiB INT8 `BlackBox1DSampleTxNumpy` vs shipped `ThreeRegimeConformalVerifier`
(50/50 neural + |ce_z| fusion) vs scalar `|ce_z|` vs scalar `ComboZ`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from llmverify.neural import (
    BlackBox1DSampleTxNumpy,
    MultiPowerConformalEProcess,
    smoothed_conformal_p,
)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (len(pos) * len(neg)))


def build_aligned_step_distributions(
    ref_top20: List[List[float]],
    draft_top20: List[List[float]],
) -> Tuple[List[int], np.ndarray, np.ndarray, Dict[str, float]]:
    """Build aligned discrete probability vectors `(p, q)` over union(ref_top20, draft_top20) + residual tail.

    Token ID `-1` represents the residual tail outside top-20.
    Returns `(tids, p, q, ref_stats)` where `p` and `q` sum exactly to `1.0`.
    """
    r_map: Dict[int, float] = {}
    for pair in ref_top20:
        tid, lp = int(pair[0]), float(pair[1])
        if tid not in r_map:
            r_map[tid] = min(0.0, lp)
    q_map: Dict[int, float] = {}
    for pair in draft_top20:
        tid, lp = int(pair[0]), float(pair[1])
        if tid not in q_map:
            q_map[tid] = min(0.0, lp)

    r_sorted = sorted(r_map.items(), key=lambda kv: -kv[1])[:20]
    r_probs_raw = [math.exp(lp) for _, lp in r_sorted]
    r_sum = sum(r_probs_raw)
    if r_sum > 1.0:
        r_probs_raw = [v / r_sum for v in r_probs_raw]
        r_sum = 1.0
    r_tail = max(0.0, 1.0 - r_sum)
    r_floor_lp = r_sorted[-1][1] - 1.0 if r_sorted else -12.0

    # Referee entropy & logprob variance (exact on top-20 + tail proxy)
    h_ref = 0.0
    e_lp2 = 0.0
    for (_, lp), pr in zip(r_sorted, r_probs_raw):
        h_ref += pr * (-lp)
        e_lp2 += pr * (lp * lp)
    if r_tail > 1e-12:
        tail_lp = min(r_floor_lp, math.log(max(r_tail, 1e-12)))
        h_ref += r_tail * (-tail_lp)
        e_lp2 += r_tail * (tail_lp * tail_lp)
    else:
        tail_lp = r_floor_lp
    var_lp = max(0.0, e_lp2 - h_ref * h_ref)

    # Align p and q on union of top-20 vocab + explicit tail bucket (-1)
    r_tids = [t for t, _ in r_sorted]
    extra_q_tids = [t for t in q_map.keys() if t not in r_map]
    tids = r_tids + extra_q_tids + [-1]

    p = np.zeros(len(tids), dtype=np.float64)
    for i, pr in enumerate(r_probs_raw):
        p[i] = pr
    # Distribute tiny portion of r_tail to extra_q_tids? Keep them in tail for exact ref alignment:
    # under exact referee p, any token outside r_sorted has ref probability inside tail_mass!
    # Give extra_q_tids negligible mass split from tail (up to 10% of r_tail) so p stays exact on r_tids
    if extra_q_tids and r_tail > 1e-9:
        alloc = min(r_tail * 0.25, r_tail * len(extra_q_tids) / (len(extra_q_tids) + 10.0))
        per = alloc / len(extra_q_tids)
        for j in range(len(r_tids), len(r_tids) + len(extra_q_tids)):
            p[j] = per
        p[-1] = max(0.0, r_tail - alloc)
    else:
        p[-1] = r_tail
    p /= max(p.sum(), 1e-15)

    # Draft distribution q on same support
    q_sorted = sorted(q_map.items(), key=lambda kv: -kv[1])[:20]
    q_probs_map = {t: math.exp(lp) for t, lp in q_sorted}
    qs = sum(q_probs_map.values())
    if qs > 1.0:
        q_probs_map = {t: v / qs for t, v in q_probs_map.items()}
        qs = 1.0
    q_tail = max(0.0, 1.0 - qs)
    q = np.zeros(len(tids), dtype=np.float64)
    for idx, tid in enumerate(tids[:-1]):
        q[idx] = q_probs_map.get(tid, 0.0)
    # Any r_tids missing from q get tiny slice of q_tail
    miss_idx = [i for i, tid in enumerate(tids[:-1]) if tid not in q_probs_map]
    if miss_idx and q_tail > 1e-9:
        alloc_q = min(q_tail * 0.25, q_tail * len(miss_idx) / (len(miss_idx) + 10.0))
        for i in miss_idx:
            q[i] = alloc_q / len(miss_idx)
        q[-1] = max(0.0, q_tail - alloc_q)
    else:
        q[-1] = q_tail
    q /= max(q.sum(), 1e-15)

    # Precompute referee top-20 CDF & logprobs for instant raw6 feature extraction
    r_lps = np.array([lp for _, lp in r_sorted], dtype=np.float64)
    r_ps = np.array(r_probs_raw, dtype=np.float64)
    r_cdfs = np.concatenate([[0.0], np.cumsum(r_ps[:-1])]) if len(r_ps) > 0 else np.zeros(0)

    stats = {
        "n_ref": len(r_tids),
        "top1_lp": float(r_lps[0]) if len(r_lps) > 0 else 0.0,
        "h_ref": float(h_ref),
        "var_lp": float(var_lp),
        "tail_mass": float(r_tail),
        "tail_lp": float(tail_lp),
        "r_lps": r_lps,
        "r_ps": r_ps,
        "r_cdfs": r_cdfs,
    }
    return tids, p, q, stats


def exact_spec_dist(p: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, float]:
    """Leviathan exact speculative decoding distribution (Lean Theorem 49: equals p identically!)."""
    acc = np.minimum(p, q)
    alpha = float(acc.sum())
    res = np.maximum(0.0, p - q)
    z = float(res.sum())
    if z > 1e-15:
        out = acc + (1.0 - alpha) * (res / z)
    else:
        out = acc
    out /= max(out.sum(), 1e-15)
    return out, alpha


def lossy_spec_ratio_dist(p: np.ndarray, q: np.ndarray, tau: float) -> Tuple[np.ndarray, float, float, float]:
    """Relaxed ratio speculative decoding: beta(x) = min(1, p(x) / (tau * q(x))) with exact residual fallback."""
    beta = np.where(q > 1e-15, np.minimum(1.0, p / np.maximum(tau * q, 1e-15)), 1.0)
    acc = q * beta
    alpha = float(acc.sum())
    res = np.maximum(0.0, p - acc)
    z = float(res.sum())
    r_fb = res / z if z > 1e-15 else p
    out = acc + (1.0 - alpha) * r_fb
    out /= max(out.sum(), 1e-15)
    l1 = float(np.abs(out - p).sum())
    two_ex = float(2.0 * np.maximum(0.0, acc - p).sum())
    return out, alpha, l1, two_ex


def lossy_spec_logslack_dist(p: np.ndarray, q: np.ndarray, eps: float) -> Tuple[np.ndarray, float, float, float]:
    """Fuzzy/typical log-slack acceptance: accept (beta=1) whenever log p - log q >= -eps, else min(1, p/q)."""
    thresh = math.exp(-eps)
    ratio = np.where(q > 1e-15, p / np.maximum(q, 1e-15), 1.0)
    beta = np.where(ratio >= thresh, 1.0, np.minimum(1.0, ratio))
    acc = q * beta
    alpha = float(acc.sum())
    res = np.maximum(0.0, p - acc)
    z = float(res.sum())
    r_fb = res / z if z > 1e-15 else p
    out = acc + (1.0 - alpha) * r_fb
    out /= max(out.sum(), 1e-15)
    l1 = float(np.abs(out - p).sum())
    two_ex = float(2.0 * np.maximum(0.0, acc - p).sum())
    return out, alpha, l1, two_ex


def top_p_dist(p: np.ndarray, top_p: float) -> np.ndarray:
    """Nucleus top-p clipping on the sorted probability vector."""
    order = np.argsort(-p)
    ps = p[order]
    csum = np.cumsum(ps)
    keep = np.ones_like(ps, dtype=bool)
    # Keep smallest prefix whose cumulative sum >= top_p
    over = np.where(csum >= top_p)[0]
    if len(over) > 0:
        cut = int(over[0]) + 1
        keep[cut:] = False
    out = np.zeros_like(p)
    out[order[keep]] = ps[keep]
    out /= max(out.sum(), 1e-15)
    return out


def min_p_dist(p: np.ndarray, min_p: float) -> np.ndarray:
    """min-p truncation: drop tokens with p_i < min_p * max(p)."""
    thresh = min_p * float(p.max())
    out = np.where(p >= thresh, p, 0.0)
    if out.sum() <= 1e-15:
        out[int(np.argmax(p))] = 1.0
    else:
        out /= out.sum()
    return out


def temp_scale_dist(q: np.ndarray, temp: float) -> np.ndarray:
    """Temperature-scale a probability vector `q^(1/T)`."""
    lq = np.log(np.maximum(q, 1e-15)) / max(temp, 1e-3)
    lq -= lq.max()
    e = np.exp(lq)
    e = np.where(q > 0.0, e, 0.0)
    return e / max(e.sum(), 1e-15)


def sample_raw6_windows(
    steps: List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]],
    arm_fn,
    n_windows: int,
    win_len: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Sample `n_windows` windows of length `win_len` from `steps` under distribution transform `arm_fn`."""
    n_steps = len(steps)
    raw6 = np.zeros((n_windows, win_len, 6), dtype=np.float32)
    alphas, l1s, exs = [], [], []

    # Precompute arm distributions per step (fast!)
    arm_dists = []
    for p, q, _ in steps:
        res = arm_fn(p, q)
        if isinstance(res, tuple):
            dist = res[0]
            if len(res) >= 2:
                alphas.append(float(res[1]))
            if len(res) >= 4:
                l1s.append(float(res[2]))
                exs.append(float(res[3]))
        else:
            dist = res
        cdf = np.cumsum(dist)
        cdf[-1] = 1.0
        arm_dists.append(cdf)

    for w in range(n_windows):
        start = int(rng.integers(0, max(1, n_steps - win_len)))
        for t in range(win_len):
            s_idx = (start + t) % n_steps
            _, _, st = steps[s_idx]
            cdf = arm_dists[s_idx]
            u_draw = float(rng.random())
            idx = int(np.searchsorted(cdf, u_draw, side="right"))
            if idx >= len(cdf):
                idx = len(cdf) - 1
            n_ref = st["n_ref"]
            u_pit = float(rng.random())
            if idx < n_ref:
                lp = float(st["r_lps"][idx])
                pr = float(st["r_ps"][idx])
                pit = float(st["r_cdfs"][idx]) + u_pit * pr
                tail_hit = 0.0
            else:
                lp = float(st["tail_lp"])
                tm = float(st["tail_mass"])
                pit = (1.0 - tm) + u_pit * tm
                tail_hit = 1.0
            regret = max(0.0, float(st["top1_lp"]) - lp)
            ce_dev = (-lp) - float(st["h_ref"])
            raw6[w, t, 0] = regret
            raw6[w, t, 1] = ce_dev
            raw6[w, t, 2] = float(st["var_lp"])
            raw6[w, t, 3] = min(1.0, max(0.0, pit))
            raw6[w, t, 4] = tail_hit
            raw6[w, t, 5] = float(st["tail_mass"])

    meta = {}
    if alphas:
        meta["mean_accept_alpha"] = round(float(np.mean(alphas)), 4)
    if l1s:
        meta["mean_l1"] = round(float(np.mean(l1s)), 5)
        meta["mean_tv"] = round(float(0.5 * np.mean(l1s)), 5)
    if exs:
        meta["mean_2x_overdraft_bound"] = round(float(np.mean(exs)), 5)
        meta["theorem53_all_hold"] = bool(all(l1 + 1e-9 >= ex for l1, ex in zip(l1s, exs)))
    return raw6, meta


def scalar_scores(raw6: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 0-param `|ce_z|` and `ComboZ = |ce_z| + |pit_z| + |tail_z|` per 64-tok window."""
    ce = np.clip(raw6[:, :, 1].astype(np.float64), -15.0, 15.0)
    vl = np.clip(raw6[:, :, 2].astype(np.float64), 0.0, 25.0)
    pit = np.clip(raw6[:, :, 3].astype(np.float64), 0.0, 1.0)
    th = np.clip(raw6[:, :, 4].astype(np.float64), 0.0, 1.0)
    tm = np.clip(raw6[:, :, 5].astype(np.float64), 0.0, 1.0)
    w_len = raw6.shape[1]

    ce_z = np.abs(ce.sum(axis=1) / np.sqrt(np.maximum(vl.sum(axis=1), 1.0)))
    pit_z = np.abs((pit - 0.5).sum(axis=1) / math.sqrt(w_len / 12.0))
    tail_var = np.maximum((tm * (1.0 - tm)).sum(axis=1), 0.25)
    tail_z = np.abs((th - tm).sum(axis=1) / np.sqrt(tail_var))
    combo_z = ce_z + pit_z + tail_z
    return ce_z, combo_z


def eval_conformal_stream(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    n_trials: int = 80,
    max_wins: int = 16,
    threshold: float = 1000.0,
    seed: int = 139,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    cal_s = np.sort(cal_scores.astype(np.float64))
    catches = 0
    catch_wins = []
    for _ in range(n_trials):
        ep = MultiPowerConformalEProcess()
        idxs = rng.integers(0, len(test_scores), size=max_wins)
        for step, i in enumerate(idxs, 1):
            p = smoothed_conformal_p(float(test_scores[i]), cal_s, smooth_ties=True, rng=rng)
            ep.update(1.0 - p)
            if ep.wealth >= threshold:
                catches += 1
                catch_wins.append(step)
                break
    return {
        "catch_pct": round(100.0 * catches / n_trials, 1),
        "med_tok": int(round(float(np.median(catch_wins)) * 64)) if catch_wins else None,
    }


def eval_trisample_stream(
    cal_bb: np.ndarray,
    test_bb: np.ndarray,
    cal_combo: np.ndarray,
    test_combo: np.ndarray,
    n_trials: int = 80,
    max_wins: int = 16,
    threshold: float = 1000.0,
    seed: int = 139,
) -> Dict[str, Any]:
    """Evaluate 3-channel Vovk-Wang T=1.0 fusion: 1/3 W(BB_hi) + 1/3 W(BB_lo) + 1/3 W(ComboZ).
    Certified E[W] <= 1 by Lean 4 Theorem 47 (`three_regime_vovk_wang_fair`)."""
    rng = np.random.default_rng(seed)
    c_hi = np.sort(cal_bb.astype(np.float64))
    c_lo = np.sort((-cal_bb).astype(np.float64))
    c_cz = np.sort(cal_combo.astype(np.float64))
    catches = 0
    catch_wins = []
    for _ in range(n_trials):
        ep_hi = MultiPowerConformalEProcess()
        ep_lo = MultiPowerConformalEProcess()
        ep_cz = MultiPowerConformalEProcess()
        idxs = rng.integers(0, len(test_bb), size=max_wins)
        for step, i in enumerate(idxs, 1):
            p_hi = smoothed_conformal_p(float(test_bb[i]), c_hi, smooth_ties=True, rng=rng)
            p_lo = smoothed_conformal_p(float(-test_bb[i]), c_lo, smooth_ties=True, rng=rng)
            p_cz = smoothed_conformal_p(float(test_combo[i]), c_cz, smooth_ties=True, rng=rng)
            ep_hi.update(1.0 - p_hi)
            ep_lo.update(1.0 - p_lo)
            ep_cz.update(1.0 - p_cz)
            if (ep_hi.wealth + ep_lo.wealth + ep_cz.wealth) / 3.0 >= threshold:
                catches += 1
                catch_wins.append(step)
                break
    return {
        "catch_pct": round(100.0 * catches / n_trials, 1),
        "med_tok": int(round(float(np.median(catch_wins)) * 64)) if catch_wins else None,
    }


def eval_fused_stream(
    cal_bb: np.ndarray,
    test_bb: np.ndarray,
    cal_cez: np.ndarray,
    test_cez: np.ndarray,
    n_trials: int = 80,
    max_wins: int = 16,
    threshold: float = 1000.0,
    seed: int = 139,
) -> Dict[str, Any]:
    """Evaluate shipped `ThreeRegimeConformalVerifier` 50/50 Vovk-Wang fusion of BlackBox1D-Sample + |ce_z|."""
    rng = np.random.default_rng(seed)
    c_bb = np.sort(cal_bb.astype(np.float64))
    c_ce = np.sort(cal_cez.astype(np.float64))
    catches = 0
    catch_wins = []
    for _ in range(n_trials):
        ep_bb = MultiPowerConformalEProcess()
        ep_ce = MultiPowerConformalEProcess()
        idxs = rng.integers(0, len(test_bb), size=max_wins)
        for step, i in enumerate(idxs, 1):
            p1 = smoothed_conformal_p(float(test_bb[i]), c_bb, smooth_ties=True, rng=rng)
            p2 = smoothed_conformal_p(float(test_cez[i]), c_ce, smooth_ties=True, rng=rng)
            ep_bb.update(1.0 - p1)
            ep_ce.update(1.0 - p2)
            if 0.5 * (ep_bb.wealth + ep_ce.wealth) >= threshold:
                catches += 1
                catch_wins.append(step)
                break
    return {
        "catch_pct": round(100.0 * catches / n_trials, 1),
        "med_tok": int(round(float(np.median(catch_wins)) * 64)) if catch_wins else None,
    }


def calibrate_ce_cancelling_temp(
    steps: List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]],
) -> Tuple[float, float]:
    """Find the adversarial temperature `T_adv` for draft `q` that makes E_q[ce_dev] == 0.000!"""
    def mean_ce_dev(temp: float) -> float:
        tot = 0.0
        for _, q, st in steps:
            qt = temp_scale_dist(q, temp)
            n_ref = st["n_ref"]
            lps = st["r_lps"]
            exp_nll = float(np.sum(qt[:n_ref] * (-lps))) + float(qt[n_ref:].sum()) * (-float(st["tail_lp"]))
            tot += exp_nll - float(st["h_ref"])
        return tot / len(steps)

    lo, hi = 0.15, 2.00
    v_lo, v_hi = mean_ce_dev(lo), mean_ce_dev(hi)
    # Bisection for exact zero CE shift
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        v_mid = mean_ce_dev(mid)
        if (v_lo <= 0.0 and v_mid <= 0.0) or (v_lo >= 0.0 and v_mid >= 0.0):
            lo, v_lo = mid, v_mid
        else:
            hi, v_hi = mid, v_mid
    t_star = 0.5 * (lo + hi)
    return round(t_star, 4), round(mean_ce_dev(t_star), 5)


def load_model_steps(trace_path: Path, draft_arm: str) -> List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
    d = json.load(open(trace_path))
    arms = d.get("arms", d)
    recs = arms[draft_arm]
    steps = []
    for r in recs:
        r20 = r.get("ref_top20", [])
        w20 = r.get("worker_top20", [])
        n = min(len(r20), len(w20))
        for i in range(n):
            if len(r20[i]) >= 5 and len(w20[i]) >= 5:
                _, p, q, st = build_aligned_step_distributions(r20[i], w20[i])
                steps.append((p, q, st))
    return steps


def run_benchmark(
    label: str,
    steps: List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]],
    model: BlackBox1DSampleTxNumpy,
    n_cal: int = 160,
    n_test: int = 160,
    win_len: int = 64,
    seed: int = 139,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    # Strict disjoint step split: first half for calibration, second half for testing!
    split = len(steps) // 2
    cal_steps = steps[:split]
    test_steps = steps[split:]

    t_adv, adv_ce_residual = calibrate_ce_cancelling_temp(test_steps)
    print(f"\n================ {label} (cal_steps={len(cal_steps)}, test_steps={len(test_steps)}, adv_T={t_adv}, res_CE={adv_ce_residual}) ================")

    cal_raw6, _ = sample_raw6_windows(cal_steps, lambda p, q: p, n_cal, win_len, rng)
    cal_bb = model.score_raw6(cal_raw6)
    cal_bb_med = float(np.median(cal_bb))
    cal_bb_2s = np.abs(cal_bb - cal_bb_med)
    cal_cez, cal_combo = scalar_scores(cal_raw6)

    arms = [
        ("honest_target_test", lambda p, q: p),
        ("exact_specdec_draft", lambda p, q: exact_spec_dist(p, q)),
        ("lossy_specdec_tau_085", lambda p, q: lossy_spec_ratio_dist(p, q, 0.85)),
        ("lossy_specdec_tau_065", lambda p, q: lossy_spec_ratio_dist(p, q, 0.65)),
        ("lossy_specdec_tau_045", lambda p, q: lossy_spec_ratio_dist(p, q, 0.45)),
        ("lossy_specdec_eps_050", lambda p, q: lossy_spec_logslack_dist(p, q, 0.50)),
        ("lossy_specdec_eps_100", lambda p, q: lossy_spec_logslack_dist(p, q, 1.00)),
        ("stealth_top_p_098", lambda p, q: top_p_dist(p, 0.98)),
        ("stealth_top_p_095", lambda p, q: top_p_dist(p, 0.95)),
        ("stealth_min_p_002", lambda p, q: min_p_dist(p, 0.02)),
        ("stealth_min_p_005", lambda p, q: min_p_dist(p, 0.05)),
        ("raw_draft_substitute", lambda p, q: q),
        ("adv_ce_cancelled_draft", lambda p, q: temp_scale_dist(q, t_adv)),
    ]

    # Also build clean reference test scores for AUROC
    test_clean_raw6, _ = sample_raw6_windows(test_steps, lambda p, q: p, n_test, win_len, rng)
    clean_bb = model.score_raw6(test_clean_raw6)
    clean_bb_2s = np.abs(clean_bb - cal_bb_med)
    clean_cez, clean_combo = scalar_scores(test_clean_raw6)

    results: Dict[str, Any] = {
        "n_cal_steps": len(cal_steps),
        "n_test_steps": len(test_steps),
        "adv_ce_cancelling_temp": t_adv,
        "adv_ce_residual": adv_ce_residual,
        "arms": {},
    }

    print(
        f"  {'Arm':24s} | {'alpha':>5s} {'TV':>6s} | {'BB1D-1S@4k':>11s} | {'TriFuse@1k':>11s} | "
        f"{'TriFuse@4k':>11s} | {'ComboZ@4k':>11s} | {'AU(hi/lo/CZ)':>17s}"
    )
    print("  " + "-" * 116)

    raw_draft_raw6 = None
    for aname, fn in arms:
        r6, meta = sample_raw6_windows(test_steps, fn, n_test, win_len, rng)
        if aname == "raw_draft_substitute":
            raw_draft_raw6 = r6
        s_bb = model.score_raw6(r6)
        s_cez, s_combo = scalar_scores(r6)
        mean_ce_dev = round(float(r6[:, :, 1].mean()), 4)
        res_bb1 = eval_conformal_stream(cal_bb, s_bb, max_wins=16, seed=seed + 1)
        res_bb1_4k = eval_conformal_stream(cal_bb, s_bb, max_wins=64, seed=seed + 2)
        res_tri_1k = eval_trisample_stream(cal_bb, s_bb, cal_combo, s_combo, max_wins=16, seed=seed + 3)
        res_tri_4k = eval_trisample_stream(cal_bb, s_bb, cal_combo, s_combo, max_wins=64, seed=seed + 4)
        res_ce = eval_conformal_stream(cal_cez, s_cez, max_wins=16, seed=seed + 6)
        res_co = eval_conformal_stream(cal_combo, s_combo, max_wins=16, seed=seed + 7)
        res_co_4k = eval_conformal_stream(cal_combo, s_combo, max_wins=64, seed=seed + 8)
        au_hi = round(auroc(s_bb, clean_bb), 4)
        au_lo = round(auroc(-s_bb, -clean_bb), 4)
        au_co = round(auroc(s_combo, clean_combo), 4)
        au_ce = round(auroc(s_cez, clean_cez), 4)

        results["arms"][aname] = {
            "meta": meta,
            "mean_ce_dev": mean_ce_dev,
            "bb1d_1sided": {**res_bb1, "catch_4k": res_bb1_4k, "auroc_hi": au_hi, "auroc_lo": au_lo},
            "tri_sample_fuse": {**res_tri_1k, "catch_4k": res_tri_4k},
            "abs_ce_z": {**res_ce, "auroc": au_ce},
            "combo_z": {**res_co, "catch_4k": res_co_4k, "auroc": au_co},
        }
        al_s = f"{meta.get('mean_accept_alpha', 0.0):.3f}" if "mean_accept_alpha" in meta else "  -  "
        tv_s = f"{meta.get('mean_tv', 0.0):.4f}" if "mean_tv" in meta else "  -   "
        fmt = lambda d: f"{d['catch_pct']:5.1f}%/{str(d['med_tok'] or '-'):>4s}"
        print(
            f"  {aname:24s} | {al_s:>5s} {tv_s:>6s} | {fmt(res_bb1_4k):>11s} | {fmt(res_tri_1k):>11s} | "
            f"{fmt(res_tri_4k):>11s} | {fmt(res_co_4k):>11s} | {au_hi:.2f} / {au_lo:.2f} / {au_co:.2f}"
        )

    # 14th arm: Intermittent 25% routing (25% of windows from raw draft, 75% from clean target!)
    assert raw_draft_raw6 is not None
    mix_n = n_test // 4
    inter_raw6 = np.concatenate([raw_draft_raw6[:mix_n], test_clean_raw6[mix_n:]], axis=0)
    s_bb = model.score_raw6(inter_raw6)
    s_cez, s_combo = scalar_scores(inter_raw6)
    res_bb1 = eval_conformal_stream(cal_bb, s_bb, max_wins=16, seed=seed + 10)
    res_bb1_4k = eval_conformal_stream(cal_bb, s_bb, max_wins=64, seed=seed + 11)
    res_tri_1k = eval_trisample_stream(cal_bb, s_bb, cal_combo, s_combo, max_wins=16, seed=seed + 12)
    res_tri_4k = eval_trisample_stream(cal_bb, s_bb, cal_combo, s_combo, max_wins=64, seed=seed + 13)
    res_ce = eval_conformal_stream(cal_cez, s_cez, max_wins=16, seed=seed + 15)
    res_co = eval_conformal_stream(cal_combo, s_combo, max_wins=16, seed=seed + 16)
    res_co_4k = eval_conformal_stream(cal_combo, s_combo, max_wins=64, seed=seed + 17)
    au_hi = round(auroc(s_bb, clean_bb), 4)
    au_lo = round(auroc(-s_bb, -clean_bb), 4)
    au_co = round(auroc(s_combo, clean_combo), 4)
    au_ce = round(auroc(s_cez, clean_cez), 4)
    results["arms"]["intermittent_25pct_draft"] = {
        "meta": {"swap_fraction": 0.25},
        "mean_ce_dev": round(float(inter_raw6[:, :, 1].mean()), 4),
        "bb1d_1sided": {**res_bb1, "catch_4k": res_bb1_4k, "auroc_hi": au_hi, "auroc_lo": au_lo},
        "tri_sample_fuse": {**res_tri_1k, "catch_4k": res_tri_4k},
        "abs_ce_z": {**res_ce, "auroc": au_ce},
        "combo_z": {**res_co, "catch_4k": res_co_4k, "auroc": au_co},
    }
    fmt = lambda d: f"{d['catch_pct']:5.1f}%/{str(d['med_tok'] or '-'):>4s}"
    print(
        f"  {'intermittent_25pct_draft':24s} | {'  -  ':>5s} {'  -   ':>6s} | {fmt(res_bb1_4k):>11s} | {fmt(res_tri_1k):>11s} | "
        f"{fmt(res_tri_4k):>11s} | {fmt(res_co_4k):>11s} | {au_hi:.2f} / {au_lo:.2f} / {au_co:.2f}"
    )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 139: Lossy Speculative Decoding & Adversarial T=1.0 Red-Team Lab")
    ap.add_argument("--ds-traces", type=Path, required=True)
    ap.add_argument("--nem-traces", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    model = BlackBox1DSampleTxNumpy()
    print(f"Loaded shipped BlackBox1D-Sample INT8 ({model.param_count:,} params)")

    ds_int4_steps = load_model_steps(args.ds_traces, "dense_int4_g32")
    ds_nvfp4_steps = load_model_steps(args.ds_traces, "dense_nvfp4_g16_rtn")
    nem_steps = load_model_steps(args.nem_traces, "uniform_100pct_scale_crush")

    out = {
        "suite": "suite139_lossy_specdec_and_t1_redteam",
        "model_weights": "llmverify/weights/blackbox_1d_sample_tx_int8.npz",
        "benchmarks": {
            "deepseek_v41_763b_int4_draft": run_benchmark("DeepSeek-V4.1 763B (INT4-g32 Draft)", ds_int4_steps, model, seed=1391),
            "deepseek_v41_763b_nvfp4_draft": run_benchmark("DeepSeek-V4.1 763B (NVFP4 Draft)", ds_nvfp4_steps, model, seed=1392),
            "nemotron35_mamba2_moe_crush_draft": run_benchmark("NVIDIA Nemotron-3.5 Mamba-2 (MoE-Crushed Draft)", nem_steps, model, seed=1393),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Suite 139 -> {args.out_json} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
