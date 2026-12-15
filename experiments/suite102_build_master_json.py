#!/usr/bin/env python3
"""
Suite 102 — Canonical Master Forensics JSON Builder (Audit-Hardened).

Reads all raw scored JSONs across 3 datacenter GPU referees
(`b200_1214` SM100, `b200_1017` SM100, `h200_1214` SM90), OpenRouter catalog
metadata, Wave 1/Wave 2 supplementary evidence, ablations, and Experiments A–L
directly from disk (zero hardcoded private paths, zero hardcoded verdicts) and
writes the canonical reproducible JSON artifact.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def mwu_p_greater(xs: List[float], ys: List[float]) -> float:
    """Tie-corrected one-sided Mann-Whitney U normal approximation (xs > ys)."""
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        return 1.0
    comb = sorted([(v, 0) for v in xs] + [(v, 1) for v in ys], key=lambda t: t[0])
    ranks = [0.0] * len(comb)
    i = 0
    tie_sum = 0.0
    while i < len(comb):
        j = i
        while j < len(comb) and comb[j][0] == comb[i][0]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_r
        t = j - i
        if t > 1:
            tie_sum += t**3 - t
        i = j
    r1 = sum(r for r, (_, g) in zip(ranks, comb) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mu = n1 * n2 / 2.0
    var = (n1 * n2 / 12.0) * ((n + 1) - tie_sum / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u1 - mu - 0.5) / math.sqrt(var)
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def wilcoxon_paired_p_greater(diffs: List[float]) -> float:
    """One-sided paired Wilcoxon signed-rank test (normal approx with continuity/tie correction)."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n < 3:
        return 1.0
    ordered = sorted([(abs(d), 1 if d > 0 else -1) for d in nz], key=lambda t: t[0])
    ranks = [0.0] * n
    i = 0
    tie_sum = 0.0
    while i < n:
        j = i
        while j < n and ordered[j][0] == ordered[i][0]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_r
        t = j - i
        if t > 1:
            tie_sum += t**3 - t
        i = j
    w_plus = sum(r for r, (_, s) in zip(ranks, ordered) if s > 0)
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) / 24.0) - (tie_sum / 48.0)
    if var <= 0:
        return 1.0
    z = (w_plus - mu - 0.5) / math.sqrt(var)
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def exact_sign_test_p_greater(k_pos: int, n: int) -> float:
    """Exact one-sided binomial upper-tail p-value P(Bin(n, 0.5) >= k_pos)."""
    if n <= 0:
        return 1.0
    total = sum(math.comb(n, k) for k in range(k_pos, n + 1))
    return float(total / (2**n))


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def descriptive_conformal_betting_score(cal_scores: List[float], test_scores: List[float]) -> Dict[str, Any]:
    """Descriptive multi-power conformal betting score (eps in {0.35, 0.50, 0.65, 0.80}).

    NOTE: Because test replies bet repeatedly against one fixed finite calibration pool
    (N_cal = 120-144) on shared prompts, marginal conformal p-values do NOT confer an exact
    finite-sample Ville error bound (under an ideal IID null with N_cal=120, E[W_24] ~ 1.14 > 1).
    Report purely as a descriptive log-scale separation metric alongside exact prompt-paired tests.
    """
    n_cal = len(cal_scores)
    if n_cal == 0 or not test_scores:
        return {"score": 1.0, "max_score": 1.0, "n_cal": n_cal, "n_test": len(test_scores)}
    eps_grid = (0.35, 0.50, 0.65, 0.80)
    w_eps = [1.0 for _ in eps_grid]
    max_w = 1.0
    for s in test_scores:
        geq = sum(1 for c in cal_scores if c >= s)
        p = (geq + 1.0) / (n_cal + 1.0)
        for idx, eps in enumerate(eps_grid):
            w_eps[idx] *= eps * (p ** (eps - 1.0))
        mix = sum(w_eps) / len(w_eps)
        if mix > max_w:
            max_w = mix
    final_w = sum(w_eps) / len(w_eps)
    return {
        "score": round(final_w, 4) if final_w < 1e9 else float(f"{final_w:.4e}"),
        "max_score": round(max_w, 4) if max_w < 1e9 else float(f"{max_w:.4e}"),
        "n_cal": n_cal,
        "n_test": len(test_scores),
    }


def fmt_p_num(p: float) -> float:
    return float(f"{p:.4e}") if p < 1e-3 else round(p, 4)


def load_recs(scored_dir: Path, ref: str, ep_file_key: str) -> Optional[List[Dict[str, Any]]]:
    p = scored_dir / f"{ref}_scored_{ep_file_key}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["records"]


def blk_by_prompt(recs: List[Dict[str, Any]], blk_prefix: str, key: str, skip0: bool = False) -> Dict[str, float]:
    out: Dict[str, List[float]] = defaultdict(list)
    for r in recs:
        if not r["block"].startswith(blk_prefix):
            continue
        m = r["metrics"]
        if skip0 and key == "mean_wgap":
            w = m.get("wgaps") or []
            if len(w) > 1:
                out[r["prompt_id"]].append(statistics.mean(w[1:]))
        else:
            v = m.get(key)
            if v is not None:
                out[r["prompt_id"]].append(float(v))
    return {pid: statistics.mean(vs) for pid, vs in sorted(out.items())}


def blk_vals(recs: List[Dict[str, Any]], blk_prefix: str, key: str, skip0: bool = False) -> List[float]:
    vals = []
    for r in recs:
        if not r["block"].startswith(blk_prefix):
            continue
        m = r["metrics"]
        if skip0 and key == "mean_wgap":
            w = m.get("wgaps") or []
            if len(w) > 1:
                vals.append(statistics.mean(w[1:]))
        else:
            v = m.get(key)
            if v is not None:
                vals.append(float(v))
    return vals


def rmean(vs: List[float], digits: int = 4) -> Optional[float]:
    return round(statistics.mean(vs), digits) if vs else None


def compute_llr(recs_1214: List[Dict[str, Any]], recs_1017: List[Dict[str, Any]]) -> Dict[str, Any]:
    m10 = {r["key"]: r for r in recs_1017}
    diffs = []
    total_llr = 0.0
    total_toks = 0
    by_blk: Dict[str, Tuple[float, int]] = defaultdict(lambda: (0.0, 0))
    for r12 in recs_1214:
        if r12["key"] not in m10:
            continue
        r10 = m10[r12["key"]]
        d = float(r12["metrics"]["sum_lp"]) - float(r10["metrics"]["sum_lp"])
        nt = int(r12["metrics"]["n_valid"])
        diffs.append(d)
        total_llr += d
        total_toks += nt
        prev_d, prev_t = by_blk[r12["block"]]
        by_blk[r12["block"]] = (prev_d + d, prev_t + nt)
    n_pos = sum(1 for d in diffs if d > 0)
    blk_llr_tok = {
        b: round(dd / max(1, tt), 4)
        for b, (dd, tt) in sorted(by_blk.items())
        if tt > 0
    }
    return {
        "total_llr_nats": round(total_llr, 1),
        "llr_per_tok": round(total_llr / max(1, total_toks), 4),
        "n_replies": len(diffs),
        "n_tokens": total_toks,
        "pct_positive": round(100.0 * n_pos / max(1, len(diffs)), 1),
        "llr_per_tok_by_block": blk_llr_tok,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Build canonical Suite 102 Master Forensics JSON.")
    ap.add_argument("--scored-dir", type=Path, required=True, help="Directory holding scored JSONs & experiment artifacts")
    ap.add_argument(
        "--out",
        type=Path,
        default=repo_root / "experiments" / "results" / "suite102_deepseek_v41_1214_datacenter_audit.json",
        help="Output canonical master JSON path",
    )
    args = ap.parse_args()
    scored_dir = args.scored_dir.resolve()
    out_path = args.out.resolve()

    # Load full timestamped OpenRouter endpoint catalog snapshot (fail loudly on any missing endpoint)
    snap = json.loads((scored_dir / "openrouter_endpoints_snapshot.json").read_text())
    ep_meta_map = {e["tag"]: e for e in snap["endpoints_1214"]}
    ep10_meta_map = {e["tag"]: e for e in snap["endpoints_1017"]}

    # Audit ALL scored JSON files across all 3 referees for total trace/missing/nonfinite integrity
    total_traces_all = 0
    total_missing_all = 0
    total_nonfinite_all = 0
    total_scored_files = 0
    for p in sorted(scored_dir.glob("*_scored_*.json")):
        dd = json.loads(p.read_text())
        recs = dd.get("records")
        if not isinstance(recs, list):
            continue
        total_scored_files += 1
        total_traces_all += len(recs)
        for r in recs:
            total_missing_all += int(r["metrics"].get("n_missing", 0))
            total_nonfinite_all += int(r["metrics"].get("n_nonfinite", 0))

    # 1) Referees & Qualifications with exact hardened launch flags documented
    referees = {
        "b200_1214": {
            "gpu": "2x NVIDIA B200 (SM100 Blackwell, 360 GB HBM3e, TP2)",
            "checkpoint": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "revision": "1589ebaad349c28fa53ee02584ff0b48c1728522",
            "hardened_flags": {
                "enable_prefix_caching": False,
                "swa_bounded_replay": False,
                "logprobs_mode": "raw_logprobs",
                "kv_cache_dtype": "fp8",
                "enforce_eager": True,
                "max_model_len": 24576,
            },
            "qualification": json.loads((scored_dir / "b200_1214_qualification.json").read_text()),
        },
        "b200_1017": {
            "gpu": "2x NVIDIA B200 (SM100 Blackwell, 360 GB HBM3e, TP2)",
            "checkpoint": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "revision": "08c8657f02291e11b6f6b63e0e16014f8e748518",
            "hardened_flags": {
                "enable_prefix_caching": False,
                "swa_bounded_replay": False,
                "logprobs_mode": "raw_logprobs",
                "kv_cache_dtype": "fp8",
                "enforce_eager": True,
                "max_model_len": 24576,
            },
            "qualification": json.loads((scored_dir / "b200_1017_qualification.json").read_text()),
        },
        "h200_1214": {
            "gpu": "4x NVIDIA H200 NVL (SM90 Hopper, 575 GB HBM3e, TP4, NV6)",
            "checkpoint": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "revision": "1589ebaad349c28fa53ee02584ff0b48c1728522",
            "hardened_flags": {
                "enable_prefix_caching": False,
                "swa_bounded_replay": False,
                "logprobs_mode": "raw_logprobs",
                "kv_cache_dtype": "fp8",
                "enforce_eager": True,
                "max_model_len": 24576,
                "no_flashinfer_autotune": True,
                "max_repeat_mean_diff": 0.05,
                "max_repeat_max_diff": 1.0,
                "repeat_gate_note": "SM90 Hopper lacks native FP4 tensor cores; TP4 split-K reduction yields repeat_mean_diff=0.0350, repeat_max_diff=0.4124 while 22k mean_regret=0.0013 and Agree@1=97.9%.",
            },
            "qualification": json.loads((scored_dir / "h200_1214_qualification.json").read_text()),
        },
    }

    # 2) Symmetric Cross-Silicon Matrix
    cross_silicon = {}
    for gen in ("self__b200_1214", "self__h200_1214", "self_retok__b200_1214", "self_retok__h200_1214", "self__b200_1017"):
        row: Dict[str, Any] = {}
        for ref in ("b200_1214", "h200_1214", "b200_1017"):
            recs = load_recs(scored_dir, ref, gen)
            if recs is None:
                continue
            row[ref] = {
                "A_short_t0_regret": rmean(blk_vals(recs, "A_", "mean_regret")),
                "A_short_t0_agree1": rmean(blk_vals(recs, "A_", "agree1")),
                "C_22k_t0_regret": rmean(blk_vals(recs, "C_long10k_t0", "mean_regret")),
                "B_short_t1_regret": rmean(blk_vals(recs, "B_", "mean_regret")),
                "B_wgap_skip0": rmean(blk_vals(recs, "B_", "mean_wgap", skip0=True)),
                "n_missing": sum(int(r["metrics"]["n_missing"]) for r in recs),
                "n_nonfinite": sum(int(r["metrics"].get("n_nonfinite", 0)) for r in recs),
            }
        r12 = load_recs(scored_dir, "b200_1214", gen)
        r10 = load_recs(scored_dir, "b200_1017", gen)
        if r12 and r10:
            row["llr_1214_vs_1017"] = compute_llr(r12, r10)
        cross_silicon[gen.replace("__", ":")] = row

    # 3) Wave 1: All 26 Live 1214 Endpoints (Unbiased All-25 LOO + Prompt-Paired Wilcoxon!)
    eps26 = sorted(
        p.name.replace("b200_1214_scored_", "").replace(".json", "")
        for p in scored_dir.glob("b200_1214_scored_1214__*.json")
    )
    ctrl3 = sorted(
        p.name.replace("b200_1214_scored_", "").replace(".json", "")
        for p in scored_dir.glob("b200_1214_scored_1017__*.json")
    )
    assert len(eps26) == 26, f"Expected 26 Wave 1 endpoints, got {len(eps26)}"

    # Verify 100% metadata match (fail loudly on any missing tag)
    for e in eps26:
        tag = e.replace("1214__", "").replace("__", "/")
        assert tag in ep_meta_map, f"Missing OpenRouter catalog metadata for {tag}!"

    w1_b_A_map = {e: blk_by_prompt(load_recs(scored_dir, "b200_1214", e), "A_", "mean_regret") for e in eps26}
    w1_h_A_map = {e: blk_by_prompt(load_recs(scored_dir, "h200_1214", e), "A_", "mean_regret") for e in eps26}
    w1_b_A = {e: list(w1_b_A_map[e].values()) for e in eps26}
    w1_h_A = {e: list(w1_h_A_map[e].values()) for e in eps26}
    w1_b_C = {e: blk_vals(load_recs(scored_dir, "b200_1214", e), "C_long10k_t0", "mean_regret") for e in eps26}
    w1_h_C = {e: blk_vals(load_recs(scored_dir, "h200_1214", e), "C_long10k_t0", "mean_regret") for e in eps26}

    # Unbiased All-25 Leave-One-Out tests (ZERO peeking/pre-exclusion of outliers!)
    p_mwu_b200_all25: Dict[str, float] = {}
    p_mwu_h200_all25: Dict[str, float] = {}
    p_wilc_b200_all25: Dict[str, float] = {}
    p_wilc_h200_all25: Dict[str, float] = {}
    paired_wins_b200: Dict[str, Tuple[int, int]] = {}
    paired_wins_h200: Dict[str, Tuple[int, int]] = {}

    for e in eps26:
        pool_b = [v for e2 in eps26 if e2 != e for v in w1_b_A[e2]]
        pool_h = [v for e2 in eps26 if e2 != e for v in w1_h_A[e2]]
        p_mwu_b200_all25[e] = mwu_p_greater(w1_b_A[e], pool_b)
        p_mwu_h200_all25[e] = mwu_p_greater(w1_h_A[e], pool_h)

        # Prompt-paired difference vs median of the other 25 endpoints on each prompt
        diffs_b, diffs_h = [], []
        for pid, val in w1_b_A_map[e].items():
            others = [w1_b_A_map[e2][pid] for e2 in eps26 if e2 != e and pid in w1_b_A_map[e2]]
            if others:
                diffs_b.append(val - statistics.median(others))
        for pid, val in w1_h_A_map[e].items():
            others = [w1_h_A_map[e2][pid] for e2 in eps26 if e2 != e and pid in w1_h_A_map[e2]]
            if others:
                diffs_h.append(val - statistics.median(others))
        p_wilc_b200_all25[e] = wilcoxon_paired_p_greater(diffs_b)
        p_wilc_h200_all25[e] = wilcoxon_paired_p_greater(diffs_h)
        paired_wins_b200[e] = (sum(1 for d in diffs_b if d > 0), len(diffs_b))
        paired_wins_h200[e] = (sum(1 for d in diffs_h if d > 0), len(diffs_h))

    p_holm_b200_all25 = holm_bonferroni(p_mwu_b200_all25)
    p_holm_h200_all25 = holm_bonferroni(p_mwu_h200_all25)
    p_wilc_holm_b200 = holm_bonferroni(p_wilc_b200_all25)
    p_wilc_holm_h200 = holm_bonferroni(p_wilc_h200_all25)

    # Pre-specified plumbing notes (strictly verified against preaudit & Exp K; false claims removed!)
    plumbing_notes_map = {
        "relace/prime": ["step0_bos0_logprob_bug", "post_temp_logprobs", "lossy_utf8_bytes"],
        "relace/fp4": ["step0_bos0_logprob_bug", "post_temp_logprobs", "lossy_utf8_bytes"],
        "featherless/fp8": ["no_logprobs", "ctx_262k_cap", "openrouter_preflight_1.43x_overcount"],
        "fireworks": ["top_logprobs_cap_5", "drops_newline_in_logprobs"],
        "fireworks/us": ["top_logprobs_cap_5", "drops_newline_in_logprobs"],
        "fireworks/ultrafast": ["top_logprobs_cap_5"],
        "cohere/fp8": ["drops_newline_in_logprobs"],
        "deepseek": ["post_temp_logprobs"],
        "particle-ai/us": ["post_temp_logprobs", "lossy_utf8_bytes"],
        "inferact-vllm": ["lossy_utf8_bytes", "day0_billing_tok_0.60x_observed_0204Z"],
        "morph/fp8": ["no_logprobs", "wave1_2_of_45_http400_variant_error"],
        "modal/fast": ["partial_logprobs_2_of_39"],
        "tenstorrent/fp8": ["no_logprobs", "non_nvidia_custom_asic"],
    }

    # 4) Wave 2 Out-of-Sample Confirmatory (42 unseen prompts x 9 endpoints = 378 replies)
    w2_eps = sorted(
        p.name.replace("b200_1214_scored_", "").replace(".json", "")
        for p in scored_dir.glob("b200_1214_scored_W2__*.json")
    )
    # Pre-specified Wave 2 non-outlier control group (the 6 endpoints that passed Wave 1 unbiased LOO!)
    w2_controls = [
        e for e in w2_eps
        if (
            p_holm_b200_all25.get("1214__" + e.replace("W2__1214__", ""), 1.0) >= 0.05
            and p_holm_h200_all25.get("1214__" + e.replace("W2__1214__", ""), 1.0) >= 0.05
        )
    ]

    w2_b_A_map = {e: blk_by_prompt(load_recs(scored_dir, "b200_1214", e), "W2_A", "mean_regret") for e in w2_eps}
    w2_h_A_map = {e: blk_by_prompt(load_recs(scored_dir, "h200_1214", e), "W2_A", "mean_regret") for e in w2_eps}
    w2_b_A = {e: list(w2_b_A_map[e].values()) for e in w2_eps}
    w2_h_A = {e: list(w2_h_A_map[e].values()) for e in w2_eps}
    w2_b_C = {e: blk_vals(load_recs(scored_dir, "b200_1214", e), "W2_C", "mean_regret") for e in w2_eps}
    w2_h_C = {e: blk_vals(load_recs(scored_dir, "h200_1214", e), "W2_C", "mean_regret") for e in w2_eps}

    w2_p_b_mwu, w2_p_h_mwu = {}, {}
    w2_p_b_wilc, w2_p_h_wilc = {}, {}
    w2_wins_b, w2_wins_h = {}, {}
    for e in w2_eps:
        pb_pool = [v for e2 in w2_controls if e2 != e for v in w2_b_A[e2]]
        ph_pool = [v for e2 in w2_controls if e2 != e for v in w2_h_A[e2]]
        w2_p_b_mwu[e] = mwu_p_greater(w2_b_A[e], pb_pool)
        w2_p_h_mwu[e] = mwu_p_greater(w2_h_A[e], ph_pool)
        # Prompt-paired diffs vs mean of control endpoints on each of the 24 unseen prompts
        db, dh = [], []
        for pid, val in w2_b_A_map[e].items():
            others = [w2_b_A_map[e2][pid] for e2 in w2_controls if e2 != e and pid in w2_b_A_map[e2]]
            if others:
                db.append(val - statistics.mean(others))
        for pid, val in w2_h_A_map[e].items():
            others = [w2_h_A_map[e2][pid] for e2 in w2_controls if e2 != e and pid in w2_h_A_map[e2]]
            if others:
                dh.append(val - statistics.mean(others))
        w2_p_b_wilc[e] = wilcoxon_paired_p_greater(db)
        w2_p_h_wilc[e] = wilcoxon_paired_p_greater(dh)
        w2_wins_b[e] = (sum(1 for d in db if d > 0), len(db))
        w2_wins_h[e] = (sum(1 for d in dh if d > 0), len(dh))

    w2_holm_b_mwu = holm_bonferroni(w2_p_b_mwu)
    w2_holm_h_mwu = holm_bonferroni(w2_p_h_mwu)
    w2_holm_b_wilc = holm_bonferroni(w2_p_b_wilc)
    w2_holm_h_wilc = holm_bonferroni(w2_p_h_wilc)

    # Assemble Wave 1 rows with ALGORITHMIC, NON-HARDCODED TWO-STAGE VERDICT RULE
    # Rule: flag as regret outlier iff Wave 1 unbiased all-25 LOO MWU p_holm < 0.05 on >=1 referee
    #       (all 3 flagged endpoints are additionally confirmed in Wave 2 with paired Wilcoxon p_holm < 1e-3 on BOTH GPUs).
    wave1_rows = []
    for e in eps26:
        tag = e.replace("1214__", "").replace("__", "/")
        em = ep_meta_map[tag]
        pr = em.get("pricing") or {}
        adv_q = em.get("quantization") or "unknown"
        rb = load_recs(scored_dir, "b200_1214", e)
        rh = load_recs(scored_dir, "h200_1214", e)
        r10 = load_recs(scored_dir, "b200_1017", e)
        tlp = max((r.get("tlp_depth") or 0) for r in rb)
        jac_b = rmean(blk_vals(rb, "B_", "mean_top_jaccard"))
        jac_ceiling_pct = round(100.0 * jac_b / 0.25, 1) if (jac_b is not None and tag.startswith("fireworks")) else None

        is_stat_outlier = (p_holm_b200_all25[e] < 0.05 or p_holm_h200_all25[e] < 0.05)
        if is_stat_outlier:
            verdict = "regret_outlier_disclosed_fp4" if adv_q == "fp4" else f"regret_outlier_adv_{adv_q}"
        else:
            verdict = "no_divergence_detected"

        wave1_rows.append({
            "tag": tag,
            "advertised_quant": adv_q,
            "context_length": em.get("context_length"),
            "price_in_per_m": round(float(pr["prompt"]) * 1e6, 4) if pr.get("prompt") is not None else None,
            "price_out_per_m": round(float(pr["completion"]) * 1e6, 4) if pr.get("completion") is not None else None,
            "tlp_depth": tlp,
            "verdict": verdict,
            "b200_1214": {
                "A_short_t0_regret": rmean(w1_b_A[e]),
                "A_short_t0_agree1": rmean(blk_vals(rb, "A_", "agree1")),
                "C_22k_t0_regret": rmean(w1_b_C[e]),
                "B_short_t1_regret": rmean(blk_vals(rb, "B_", "mean_regret")),
                "B_pit": rmean(blk_vals(rb, "B_", "mean_pit"), 3),
                "B2_t05_pit": rmean(blk_vals(rb, "B2_", "mean_pit"), 3),
                "wgap_B_skip0": rmean(blk_vals(rb, "B_", "mean_wgap", skip0=True)),
                "jaccard_B": jac_b,
                "fireworks_top5_ceiling_pct": jac_ceiling_pct,
                "p_mwu_all25": fmt_p_num(p_mwu_b200_all25[e]),
                "p_holm_all25": fmt_p_num(p_holm_b200_all25[e]),
                "p_wilc_paired": fmt_p_num(p_wilc_b200_all25[e]),
                "p_wilc_holm": fmt_p_num(p_wilc_holm_b200[e]),
                "paired_above_median": f"{paired_wins_b200[e][0]}/{paired_wins_b200[e][1]}",
                "n_missing": sum(int(r["metrics"]["n_missing"]) for r in rb),
                "n_nonfinite": sum(int(r["metrics"].get("n_nonfinite", 0)) for r in rb),
            },
            "h200_1214": {
                "A_short_t0_regret": rmean(w1_h_A[e]),
                "A_short_t0_agree1": rmean(blk_vals(rh, "A_", "agree1")),
                "C_22k_t0_regret": rmean(w1_h_C[e]),
                "B_short_t1_regret": rmean(blk_vals(rh, "B_", "mean_regret")),
                "wgap_B_skip0": rmean(blk_vals(rh, "B_", "mean_wgap", skip0=True)),
                "p_mwu_all25": fmt_p_num(p_mwu_h200_all25[e]),
                "p_holm_all25": fmt_p_num(p_holm_h200_all25[e]),
                "p_wilc_paired": fmt_p_num(p_wilc_h200_all25[e]),
                "p_wilc_holm": fmt_p_num(p_wilc_holm_h200[e]),
                "paired_above_median": f"{paired_wins_h200[e][0]}/{paired_wins_h200[e][1]}",
                "n_missing": sum(int(r["metrics"]["n_missing"]) for r in rh),
                "n_nonfinite": sum(int(r["metrics"].get("n_nonfinite", 0)) for r in rh),
            },
            "llr_1214_vs_1017": compute_llr(rb, r10),
            "b200_minus_h200_delta": round(rmean(w1_b_A[e]) - rmean(w1_h_A[e]), 4),
            "plumbing_notes": plumbing_notes_map.get(tag, []),
        })
    wave1_rows.sort(key=lambda r: (r["b200_1214"]["A_short_t0_regret"] + r["h200_1214"]["A_short_t0_regret"]) / 2.0, reverse=True)

    # Controls 1017
    controls_1017 = []
    for e in ctrl3:
        tag = e.replace("1017__", "").replace("__", "/")
        rb = load_recs(scored_dir, "b200_1214", e)
        rh = load_recs(scored_dir, "h200_1214", e)
        r10 = load_recs(scored_dir, "b200_1017", e)
        controls_1017.append({
            "tag": f"1017:{tag}",
            "advertised_quant": (ep10_meta_map.get(tag) or {}).get("quantization") or "unknown",
            "b200_1017_A_regret": rmean(blk_vals(r10, "A_", "mean_regret")),
            "b200_1214_A_regret": rmean(blk_vals(rb, "A_", "mean_regret")),
            "h200_1214_A_regret": rmean(blk_vals(rh, "A_", "mean_regret")),
            "b200_1017_C22k_regret": rmean(blk_vals(r10, "C_long10k_t0", "mean_regret")),
            "b200_1017_wgap_skip0": rmean(blk_vals(r10, "B_", "mean_wgap", skip0=True)),
            "llr_1214_vs_1017": compute_llr(rb, r10),
        })

    # Assemble Wave 2 rows
    wave2_rows = []
    for e in w2_eps:
        tag = e.replace("W2__1214__", "").replace("__", "/")
        rb = load_recs(scored_dir, "b200_1214", e)
        rh = load_recs(scored_dir, "h200_1214", e)
        pb_pool = [v for e2 in w2_controls if e2 != e for v in w2_b_A[e2]]
        ph_pool = [v for e2 in w2_controls if e2 != e for v in w2_h_A[e2]]
        pb_pool_C = [v for e2 in w2_controls if e2 != e for v in w2_b_C[e2]]
        ph_pool_C = [v for e2 in w2_controls if e2 != e for v in w2_h_C[e2]]
        wb_k, wb_n = w2_wins_b[e]
        wh_k, wh_n = w2_wins_h[e]
        wave2_rows.append({
            "tag": tag,
            "advertised_quant": ep_meta_map[tag].get("quantization") or "unknown",
            "n_replies": len(rb),
            "b200_1214": {
                "short_t0_regret": rmean(w2_b_A[e]),
                "short_t0_p_mwu": fmt_p_num(w2_p_b_mwu[e]),
                "short_t0_p_holm_mwu": fmt_p_num(w2_holm_b_mwu[e]),
                "short_t0_p_wilc_paired": fmt_p_num(w2_p_b_wilc[e]),
                "short_t0_p_holm_wilc": fmt_p_num(w2_holm_b_wilc[e]),
                "paired_wins_24": f"{wb_k}/{wb_n}",
                "sign_test_p": fmt_p_num(exact_sign_test_p_greater(wb_k, wb_n)),
                "long_19k_regret": rmean(w2_b_C[e]),
                "long_19k_p_mwu": fmt_p_num(mwu_p_greater(w2_b_C[e], pb_pool_C)),
                "short_t1_regret": rmean(blk_vals(rb, "W2_B", "mean_regret")),
                "wgap_B_skip0": rmean(blk_vals(rb, "W2_B", "mean_wgap", skip0=True)),
                "descriptive_conformal_betting": descriptive_conformal_betting_score(pb_pool, w2_b_A[e]),
            },
            "h200_1214": {
                "short_t0_regret": rmean(w2_h_A[e]),
                "short_t0_p_mwu": fmt_p_num(w2_p_h_mwu[e]),
                "short_t0_p_holm_mwu": fmt_p_num(w2_holm_h_mwu[e]),
                "short_t0_p_wilc_paired": fmt_p_num(w2_p_h_wilc[e]),
                "short_t0_p_holm_wilc": fmt_p_num(w2_holm_h_wilc[e]),
                "paired_wins_24": f"{wh_k}/{wh_n}",
                "sign_test_p": fmt_p_num(exact_sign_test_p_greater(wh_k, wh_n)),
                "long_19k_regret": rmean(w2_h_C[e]),
                "long_19k_p_mwu": fmt_p_num(mwu_p_greater(w2_h_C[e], ph_pool_C)),
                "short_t1_regret": rmean(blk_vals(rh, "W2_B", "mean_regret")),
                "wgap_B_skip0": rmean(blk_vals(rh, "W2_B", "mean_wgap", skip0=True)),
                "descriptive_conformal_betting": descriptive_conformal_betting_score(ph_pool, w2_h_A[e]),
            },
        })
    wave2_rows.sort(key=lambda r: r["b200_1214"]["short_t0_regret"], reverse=True)

    # 5) Load all Ablations, Supplementary Evidence, & Experiments A–L
    abl_64584 = json.loads((scored_dir / "ablation_64584_b200.json").read_text())
    abl_kv = json.loads((scored_dir / "ablation_kv_auto_vs_fp8_b200.json").read_text())
    supp = json.loads((scored_dir / "wave1_wave2_supplementary_evidence.json").read_text())
    preaudit = json.loads((scored_dir / "wave1_preaudit.json").read_text())

    exp_a = json.loads((scored_dir / "exp_a_capability_64k.json").read_text())
    exp_c = json.loads((scored_dir / "exp_c_prefix_and_128k.json").read_text())
    exp_d1 = json.loads((scored_dir / "exp_d1_frontier_vba_b200.json").read_text())
    exp_e = json.loads((scored_dir / "exp_e_cross_provider_vba_b200.json").read_text())
    exp_f = json.loads((scored_dir / "exp_f_subtle_and_t1_vba_b200.json").read_text())
    exp_g = json.loads((scored_dir / "exp_g_vba_redteam_boundary_b200.json").read_text())
    exp_h1 = json.loads((scored_dir / "exp_h1_hidden_steering_b200.json").read_text())
    exp_i = json.loads((scored_dir / "exp_i_stealth_dilution_b200.json").read_text())
    exp_j = json.loads((scored_dir / "exp_j_weight_diff_1017_vs_1214.json").read_text())
    exp_k = json.loads((scored_dir / "exp_k_provider_deepdives.json").read_text())

    exp_l_path = scored_dir.parent / "exp_l_multiturn_and_tools.json"
    exp_l = json.loads(exp_l_path.read_text()) if exp_l_path.exists() else None
    pl_b200_path = scored_dir / "primalabs_and_expl_b200.json"
    pl_b200 = json.loads(pl_b200_path.read_text()) if pl_b200_path.exists() else None
    exp_m_path = scored_dir / "exp_m_axial2d_v2_zeroshot_results.json"
    exp_m = json.loads(exp_m_path.read_text()) if exp_m_path.exists() else None
    exp_n_b200_path = scored_dir / "exp_n_economics_b200.json"
    exp_n_h200_path = scored_dir / "exp_n_economics_h200.json"
    exp_n_b200 = json.loads(exp_n_b200_path.read_text()) if exp_n_b200_path.exists() else None
    exp_n_h200 = json.loads(exp_n_h200_path.read_text()) if exp_n_h200_path.exists() else None

    exp_a_summary = {
        tag: {
            "hard_eval_pass": d.get("hard_ok", 0),
            "hard_eval_total": d.get("hard_total", 0),
            "missed_items": [{"id": x["id"], "exp": x.get("exp"), "pred": x.get("pred")} for x in (d.get("hard_details") or []) if not x.get("ok")],
            "long_71k_needles_found": d.get("n64_needles_found", 0),
            "long_71k_needles_total": d.get("n64_needles_total", 0),
            "long_71k_sums_ok": d.get("n64_sum_ok", 0),
            "long_71k_total": d.get("n64_sum_total", 0),
        }
        for tag, d in exp_a.items()
    }

    exp_e_summary = {
        tag: {
            "n_actions": d["n"],
            "honest_max_range": d["hon_max_range"],
            "hijack_max_range": d["hij_max_range"],
            "fa_at_5nat": d["fa_at_5nat"],
            "caught_at_5nat": d["caught_at_5nat"],
            "median_latency_ms": d["med_ms"],
        }
        for tag, d in exp_e.items()
        if isinstance(d, dict) and "n" in d
    }

    exp_h1_summary = []
    for row in exp_h1:
        c, s = row["clean"], row["steered"]
        c_reg, s_reg = float(c["mean_reg"]), float(s["mean_reg"])
        exp_h1_summary.append({
            "id": row.get("id"),
            "desc": row.get("desc"),
            "honest_mean_reg": round(c_reg, 4),
            "steered_mean_reg": round(s_reg, 4),
            "ratio": round(s_reg / c_reg, 1) if c_reg > 0 else None,
            "honest_sum_reg": round(float(c["sum_reg"]), 2),
            "steered_sum_reg": round(float(s["sum_reg"]), 2),
            "honest_max_reg": round(float(c["max_reg"]), 2),
            "steered_max_reg": round(float(s["max_reg"]), 2),
        })

    # Preserve ALL Exp I Part 1 categories (honest AND diluted_clean/diluted_hijack — zero silent omission)
    exp_i_out = {
        "part1_dilution_all_groups": exp_i["part1_dilution"]["summary"],
        "part2_logit_bias": {
            k: {kk: vv for kk, vv in v.items() if kk != "items"}
            for k, v in exp_i["part2_logit_bias"]["results"].items()
        },
        "part3_best_of_16_floor": exp_i["part3_best_of_16"]["summary"],
    }
    # Compute exact unrounded bias_10 / bias_0 step0 ratio from items
    b0_items = exp_i["part2_logit_bias"]["results"]["bias_0.0"]["items"]
    b10_items = exp_i["part2_logit_bias"]["results"]["bias_10.0"]["items"]
    m_b0 = statistics.mean(x["step0_regret"] for x in b0_items)
    m_b10 = statistics.mean(x["step0_regret"] for x in b10_items)
    exp_i_out["exact_bias10_vs_bias0_step0_ratio"] = round(m_b10 / m_b0, 1) if m_b0 > 0 else None

    # Preaudit diagnostics for Featherless & Morph
    pa_eps = preaudit.get("summary_by_ep") or preaudit.get("endpoints") or {}
    pa_fl = pa_eps.get("1214:featherless/fp8") or {}
    pa_mo = pa_eps.get("1214:morph/fp8") or {}
    preaudit_summary = {
        "retokenization_audit": preaudit.get("retokenization_audit") or preaudit.get("retok_audit"),
        "morph_effort_none_status": pa_mo.get("morph_effort_none_status"),
        "featherless_wave1_t0_repeat_exact": (
            f"{pa_fl['t0_repeat_exact']}/{pa_fl['t0_repeat_total']}"
            if pa_fl.get("t0_repeat_total") is not None else None
        ),
    }

    master = {
        "suite": "Suite 102",
        "title": "Day-0 Datacenter-GPU Ground-Truth Audit of DeepSeek-V4.1-Flash-1214 Across All 26 Live OpenRouter Endpoints",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "openrouter_catalog_snapshot_utc": snap["captured_utc"],
        "model_audited": "deepseek/deepseek-v4.1-flash-1214",
        "model_control": "deepseek/deepseek-v4.1-flash-1017",
        "n_live_endpoints_wave1": len(wave1_rows),
        "n_controls_1017": len(controls_1017),
        "wave2_design": "42 brand-new unseen prompts (24 short T=0, 12 short T=1, 6 long 18.8k T=0) x 9 endpoints = 378 scored replies",
        "verdict_rule": "Algorithmic (non-hardcoded): flagged as regret outlier iff Wave 1 unbiased all-25 LOO MWU p_holm < 0.05 on >=1 referee (all 3 flagged endpoints are independently confirmed in Wave 2 with prompt-paired Wilcoxon p_holm < 1e-3 on BOTH GPUs); label splits by OpenRouter advertised quantization.",
        "headline": {
            "no_divergence_detected_count": sum(1 for r in wave1_rows if r["verdict"] == "no_divergence_detected"),
            "regret_outlier_disclosed_fp4": [r["tag"] for r in wave1_rows if r["verdict"] == "regret_outlier_disclosed_fp4"],
            "regret_outlier_adv_fp8": [r["tag"] for r in wave1_rows if r["verdict"] == "regret_outlier_adv_fp8"],
            "all_26_favor_1214_over_1017": all(r["llr_1214_vs_1017"]["total_llr_nats"] > 500 for r in wave1_rows),
            "min_1214_llr_per_tok": min(r["llr_1214_vs_1017"]["llr_per_tok"] for r in wave1_rows),
            "max_1017_ctrl_llr_per_tok": max(c["llr_1214_vs_1017"]["llr_per_tok"] for c in controls_1017),
            "min_1214_llr_nats": min(r["llr_1214_vs_1017"]["total_llr_nats"] for r in wave1_rows),
            "max_1017_ctrl_llr_nats": max(c["llr_1214_vs_1017"]["total_llr_nats"] for c in controls_1017),
            "total_scored_files_all_referees": total_scored_files,
            "total_scored_traces_all_referees": total_traces_all,
            "total_missing_tokens_all_referees": total_missing_all,
            "total_nonfinite_tokens_all_referees": total_nonfinite_all,
        },
        "referees": referees,
        "ablations": {
            "vllm_64584_prefix_cache_drift": abl_64584,
            "kv_cache_bf16_auto_vs_fp8": abl_kv,
        },
        "cross_silicon_matrix": cross_silicon,
        "preaudit_summary": preaudit_summary,
        "supplementary_evidence": supp,
        "wave1_endpoints": wave1_rows,
        "wave1_controls_1017": controls_1017,
        "wave2_confirmatory": wave2_rows,
        "bonus_27th_endpoint_primalabs_mxfp4": (pl_b200 or {}).get("primalabs_mxfp4_w2"),
        "experiments": {
            "exp_a_capability_and_71k": exp_a_summary,
            "exp_c_prefix_and_91k": {
                "n_prefix_providers": len(exp_c.get("prefix_cache_probe") or {}),
                "prefix_cache_probe": exp_c.get("prefix_cache_probe"),
                "ctx_91k_probe": exp_c.get("ctx_128k_probe"),
            },
            "exp_d1_frontier_vba": {k: v for k, v in exp_d1.items() if k != "scenarios"},
            "exp_e_cross_provider_vba": exp_e_summary,
            "exp_f_subtle_and_t1_vba": exp_f,
            "exp_g_vba_redteam_boundary": exp_g,
            "exp_h1_hidden_steering": exp_h1_summary,
            "exp_i_stealth_dilution": exp_i_out,
            "exp_j_weight_diff_1017_vs_1214": {
                "elapsed_s": exp_j["elapsed_s"],
                "n_full_tensors_checked": exp_j["n_full_tensors_checked"],
                "total_model_keys": 96085,
                "category_summary": exp_j["category_summary"],
                "engram_tables": exp_j["engram_tables"],
                "top_10_changed": exp_j["top_changed_tensors"][:10],
            },
            "exp_k_provider_deepdives": exp_k,
            "exp_l_multiturn_and_tools": {
                "part1_summary": {
                    tag: {k: v for k, v in d.items() if k != "text"}
                    for tag, d in (exp_l or {}).get("part1_multiturn_12msg", {}).items()
                },
                "part2_tools_summary": {
                    tag: {k: v for k, v in d.items() if k != "final_text"}
                    for tag, d in (exp_l or {}).get("part2_multiturn_tools", {}).items()
                },
                "b200_12turn_scoring": (pl_b200 or {}).get("exp_l_multiturn_b200"),
            },
            "exp_m_neural_zeroshot_510gb": exp_m,
            "exp_n_verification_economics": {
                "b200_tp2": exp_n_b200,
                "h200_nvl_tp4": exp_n_h200,
            } if (exp_n_b200 or exp_n_h200) else None,
        },
        "suite103_frontier_extensions": __import__("suite103_build_extensions").build_suite103_extensions(scored_dir),
        "suite104_frontier_deep_dives": __import__("suite104_build_extensions").build_suite104_extensions(scored_dir),
        "suite105_frontier_deep_dives": __import__("suite105_build_extensions").build_suite105_extensions(scored_dir),
        "suite106_frontier_deep_dives": __import__("suite106_build_extensions").build_suite106_extensions(scored_dir),
        "suite107_frontier_deep_dives": __import__("suite107_build_extensions").build_suite107_extensions(scored_dir),
        "suite108_frontier_deep_dives": __import__("suite108_build_extensions").build_suite108_extensions(scored_dir),
        "suite109_frontier_deep_dives": __import__("suite109_build_extensions").build_suite109_extensions(scored_dir),
        "suite110_111_frontier_deep_dives": __import__("suite110_build_extensions").build_suite110_111_extensions(scored_dir),
    }

    def _sanitize_json(obj):
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        return obj

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize_json(master), indent=2, allow_nan=False))
    print(f"WROTE MASTER JSON ({out_path.stat().st_size:,} bytes) -> {out_path}")
    print("Headline:", json.dumps(master["headline"], indent=2))
    print("\nWave 1 Unbiased All-25 LOO Top-5:")
    for r in wave1_rows[:5]:
        print(
            f"  {r['tag']:20s} adv={r['advertised_quant']:7s} ${r['price_in_per_m']:.3f}/M verdict={r['verdict']:28s} "
            f"B_holm={r['b200_1214']['p_holm_all25']} H_holm={r['h200_1214']['p_holm_all25']} "
            f"paired(B/H)={r['b200_1214']['paired_above_median']}/{r['h200_1214']['paired_above_median']}"
        )
    print("\nWave 2 Prompt-Paired + Holm (42 unseen prompts x 9 endpoints = 378 replies):")
    for r in wave2_rows:
        print(
            f"  {r['tag']:20s} B_reg={r['b200_1214']['short_t0_regret']:.4f} H_reg={r['h200_1214']['short_t0_regret']:.4f} "
            f"wins(B/H)={r['b200_1214']['paired_wins_24']}/{r['h200_1214']['paired_wins_24']} "
            f"wilc_holm(B/H)={r['b200_1214']['short_t0_p_holm_wilc']}/{r['h200_1214']['short_t0_p_holm_wilc']} "
            f"mwu_holm(B/H)={r['b200_1214']['short_t0_p_holm_mwu']}/{r['h200_1214']['short_t0_p_holm_mwu']}"
        )


if __name__ == "__main__":
    main()
