#!/usr/bin/env python3
"""Suite 134: Where Can a Zero-Logprob Neural Verifier Beat Scalar Regret?

Tests the two clearest zero-provider-logprob regimes where plain `mean_regret` breaks:

Part A — Live `T = 1.0` Sampled Traffic (`BlackBox1D-Sample`, ~48 KiB INT8, ZERO provider logprobs):
  Uses ONLY the referee's 5 zero-logprob sampled-token statistics `(ce_dev, var_lp, pit, tail_hit, tail_mass)`
  over `W = 64`-token windows across all 6 open models (`Gemma-4-26B`, `gpt-oss-20b`, `gpt-oss-120b`,
  `Qwen3.5-35B`, `Qwen3.6-35B`, `Qwen3.8-27B`).
  Trained strictly on clean untruncated local `T = 1.0` references vs. local degraded substitutes +
  physics-derived sampler-tamper augmentations (silent tail truncation & rare junk-token injection) —
  ZERO live OpenRouter cloud endpoints touched in training!
  Evaluated zero-shot via:
    1. Strict Leave-One-Lab-Out (Google / OpenAI / Alibaba) on local substitutes
    2. Real live OpenRouter `T = 1.0` endpoints spanning ALL 4 regimes:
       - Clean untruncated endpoints (false-alarm check!)
       - Weight quant / modified weights (`akashml/fp4`, `darkbloom`, `venice/fp8`, `digitalocean`, `dekallm`)
       - Silent `top_k` / `top_p` / `min_p` truncation (`groq` on gpt-oss-20b/120b, `venice/fp8` Qwen3.6, `near-ai`, `tenstorrent`)
       - Rare impossible-token sampler bug (`darkbloom/fp8` on `gpt-oss-20b` — clean on greedy & PIT!)
  Benchmarked head-to-head against 5 zero-parameter baselines (including strong two-sided `|ce_z|` and
  a 3-way `max_z_combo` — zero strawmen!).

Part B — Localized Splice-Burst Detection (`BlackBox1D-Splice`, ~48 KiB INT8, ZERO provider logprobs):
  On real `256`-token honest greedy replies (`Gemma-4-26B` & `gpt-oss-120b`, 100% held out from training!),
  injects ONE contiguous `16`-token (`6.25%`) or `32`-token (`12.5%`) splice from the degraded substitute.
  Benchmarked head-to-head against global `mean_regret` AND sliding-window `max_16_regret` (0 params).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMALL_MODELS = [
    ("google", "google__gemma-4-26b-a4b-it"),
    ("openai", "openai__gpt-oss-20b"),
    ("openai", "openai__gpt-oss-120b"),
    ("alibaba", "qwen__qwen3.5-35b-a3b"),
    ("alibaba", "qwen__qwen3.6-35b-a3b"),
    ("alibaba", "qwen__qwen3.8-27b"),
]

# Read-only live cloud evaluation showcase covering all 4 T=1.0 regimes
LIVE_SAMPLE_EVAL = {
    "google__gemma-4-26b-a4b-it": [
        ("coreweave__bf16", "clean_untruncated"),
        ("parasail__bf16", "clean_near"),
        ("io-net__bf16", "trunc_top_p_min_p"),
        ("akashml__fp4", "weight_fp4"),
        ("darkbloom", "weight_far"),
    ],
    "openai__gpt-oss-20b": [
        ("dekallm__bf16", "clean_untruncated"),
        ("akashml__fp4", "clean_near"),
        ("groq", "trunc_topk10_topp09"),
        ("darkbloom__fp8", "sampler_junk_bug"),
        ("siliconflow__fp8", "weight_lossy"),
    ],
    "openai__gpt-oss-120b": [
        ("akashml__bf16", "clean_untruncated"),
        ("coreweave__fp4", "clean_untruncated"),
        ("groq", "trunc_topk10_topp098"),
        ("deepinfra__bf16", "weight_tail_25z"),
        ("dekallm__bf16", "weight_tail_46z"),
        ("digitalocean", "weight_tail_51z"),
    ],
    "qwen__qwen3.5-35b-a3b": [
        ("deepinfra__fp8", "trunc_topk20"),
        ("parasail__fp8", "trunc_topk20"),
        ("atlas-cloud__fp8", "weight_far_trunc"),
        ("darkbloom__fp4", "weight_far_trunc"),
    ],
    "qwen__qwen3.6-35b-a3b": [
        ("dekallm", "trunc_topk20"),
        ("venice__fp8", "trunc_topk20_strong"),
        ("atlas-cloud__fp8", "weight_far_trunc"),
        ("darkbloom__fp4", "weight_far_trunc"),
    ],
    "qwen__qwen3.8-27b": [
        ("near-ai__fp8", "trunc_topk20_strong"),
        ("tenstorrent__fp4", "trunc_topk20_strong"),
        ("wafer__fp8", "trunc_topk20_strong"),
        ("alibaba", "weight_far_trunc"),
        ("venice__fp8", "weight_modified"),
    ],
}


def auroc_np(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = all_s[order]
    n = len(all_s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    r_pos = ranks[:len(pos)].sum()
    n1, n0 = len(pos), len(neg)
    return float((r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def conformal_eprocess_sim(
    test_scores: np.ndarray,
    cal_scores: np.ndarray,
    n_streams: int = 80,
    max_windows: int = 60,
    window_tokens: int = 64,
    thresh: float = 1000.0,
    seed: int = 134,
) -> Tuple[float, Optional[int]]:
    cal_sorted = np.sort(np.asarray(cal_scores, dtype=np.float64))
    m = len(cal_sorted)
    if m == 0 or len(test_scores) == 0:
        return 0.0, None
    ts = np.asarray(test_scores, dtype=np.float64)
    idx_left = np.searchsorted(cal_sorted, ts, side="left")
    idx_right = np.searchsorted(cal_sorted, ts, side="right")
    n_gt = m - idx_right
    n_eq = idx_right - idx_left

    ks = (0.25, 0.5, 0.75)
    rng = np.random.default_rng(seed)
    crossed = 0
    cross_toks: List[int] = []
    for _ in range(n_streams):
        order = rng.integers(0, len(ts), size=max_windows)
        ws = [1.0, 1.0, 1.0]
        hit = None
        for step_i, idx in enumerate(order, 1):
            u = float(rng.uniform(0.0, 1.0))
            p = (1.0 + float(n_gt[idx]) + u * float(n_eq[idx])) / (m + 1.0)
            p = max(1.0 / (m + 1.0), min(1.0, p))
            for j, k in enumerate(ks):
                ws[j] = min(1e12, ws[j] * (k * (p ** (k - 1.0))))
            if (sum(ws) / len(ws)) >= thresh:
                hit = step_i * window_tokens
                break
        if hit is not None:
            crossed += 1
            cross_toks.append(hit)
    med = int(np.median(cross_toks)) if cross_toks else None
    return round(100.0 * crossed / n_streams, 2), med


# ---------------------------------------------------------------------------
# Part A: T = 1.0 Sampled Zero-Logprob Loaders & Physics Augmentations
# ---------------------------------------------------------------------------

def load_sample_windows(scores_dir: Path, model_dir: str, win_len: int = 64) -> Dict[str, np.ndarray]:
    """Load `(N, 64, 6)` raw zero-logprob sampled fields:
    `[regret, ce_dev, var_lp, pit, tail_hit, tail_mass]` for `mode == "sample"`.
    """
    out: Dict[str, np.ndarray] = {}
    mdir = scores_dir / model_dir
    for fp in sorted(mdir.glob("*.json.gz")):
        tag = fp.name[:-8]
        with gzip.open(fp, "rt") as fh:
            arr = json.load(fh)
        wins = []
        for rec in arr:
            if rec.get("mode") != "sample":
                continue
            toks = rec.get("tokens") or []
            if len(toks) < win_len:
                continue
            # Filter valid tokens with ce_dev, var_lp, pit present
            rows = []
            for t in toks:
                if len(t) < 5 or t[2] is None or t[3] is None or t[4] is None:
                    continue
                reg = float(t[0] or 0.0)
                ce = float(t[2])
                vl = max(0.0, float(t[3]))
                pit = float(t[4])
                th = float(t[8]) if (len(t) > 8 and t[8] is not None) else 0.0
                tm = float(t[9]) if (len(t) > 9 and t[9] is not None) else 0.0
                rows.append((reg, ce, vl, pit, th, tm))
            if len(rows) < win_len:
                continue
            a = np.asarray(rows, dtype=np.float32)
            for st in range(0, len(a) - win_len + 1, win_len):
                wins.append(a[st:st + win_len])
        if wins:
            out[tag] = np.asarray(wins, dtype=np.float32)
    return out


def build_sample_features_8(raw6: np.ndarray) -> np.ndarray:
    """Build `(N, 64, 8)` scale-free zero-logprob T=1.0 features from
    `[regret, ce_dev, var_lp, pit, tail_hit, tail_mass]`.
    """
    ce = np.clip(raw6[:, :, 1], -15.0, 15.0)
    vl = np.clip(raw6[:, :, 2], 0.0, 25.0)
    pit = np.clip(raw6[:, :, 3], 0.0, 1.0)
    th = np.clip(raw6[:, :, 4], 0.0, 1.0)
    tm = np.clip(raw6[:, :, 5], 0.0, 1.0)

    ce_z = np.clip(ce / np.sqrt(vl + 0.10), -10.0, 10.0)
    pit_dev = pit - 0.5
    pit_abs = np.abs(pit_dev)
    log_vl = np.log1p(vl) / 2.5
    tail_ex = th - tm
    extreme_ce = (ce < -3.0).astype(np.float32)
    # Cumulative standardized surprise trajectory inside window
    N, W = ce.shape
    idx = np.arange(1, W + 1, dtype=np.float32)[None, :]
    cum_ce_z = np.cumsum(ce_z, axis=1) / np.sqrt(idx)

    return np.stack([
        ce / 4.0,
        ce_z / 3.0,
        pit_dev * 2.0,
        pit_abs * 2.0,
        log_vl,
        th,
        tail_ex,
        np.clip(cum_ce_z / 4.0, -4.0, 4.0) + 0.0 * extreme_ce,
    ], axis=-1).astype(np.float32)


def make_synthetic_sampler_cheats(clean_raw6: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Physics-derived synthetic T=1.0 sampler cheats from clean windows (NO live cloud data!):
      1. Silent tail truncation / top-k / top-p / T<1 (kills tail_hit, clips negative ce_dev, shifts pit<0.5)
      2. Rare impossible-token junk bug (injects 1-3 extreme negative ce_dev + tail_hit=1 spikes)
      3. High-temperature drift (broadens negative ce_dev + shifts pit>0.5 + extra tail hits)
    """
    n = len(clean_raw6)
    if n == 0:
        return clean_raw6
    # 1. Truncation / T<1
    t_arr = clean_raw6.copy()
    cut = rng.uniform(0.35, 1.5, size=(n, 1)).astype(np.float32)
    # Clamp surprise tails & zero tail hits
    mask_tail = (t_arr[:, :, 1] < -cut) | (t_arr[:, :, 4] > 0.5)
    t_arr[:, :, 1] = np.where(mask_tail, rng.uniform(0.0, 0.35, size=t_arr[:, :, 1].shape), t_arr[:, :, 1] + rng.uniform(0.02, 0.12, size=(n, 1)))
    t_arr[:, :, 3] = np.clip(t_arr[:, :, 3] - rng.uniform(0.01, 0.06, size=(n, 1)), 0.0, 1.0)
    t_arr[:, :, 4] = 0.0

    # 2. Rare impossible-token junk spikes (Darkbloom-like!)
    j_arr = clean_raw6.copy()
    for i in range(n):
        k_spikes = int(rng.integers(1, 4))
        pos = rng.choice(j_arr.shape[1], size=k_spikes, replace=False)
        for p in pos:
            j_arr[i, p, 1] = -float(rng.uniform(4.0, 10.0))
            j_arr[i, p, 3] = float(rng.uniform(0.92, 1.0))
            j_arr[i, p, 4] = 1.0

    # 3. Mild over-temperature / noisy logit drift
    h_arr = clean_raw6.copy()
    shift = rng.uniform(0.10, 0.35, size=(n, 1)).astype(np.float32)
    h_arr[:, :, 1] -= shift * np.sqrt(h_arr[:, :, 2] + 0.1)
    h_arr[:, :, 3] = np.clip(h_arr[:, :, 3] + rng.uniform(0.02, 0.07, size=(n, 1)), 0.0, 1.0)
    return np.concatenate([t_arr, j_arr, h_arr], axis=0).astype(np.float32)


def scalar_sample_scores(raw6: np.ndarray, cal_raw6: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Compute 5 zero-parameter scalar baselines on `(N, 64, 6)` windows (both test & cal)."""
    def _extract(a: np.ndarray) -> Dict[str, np.ndarray]:
        reg = a[:, :, 0].mean(axis=1)
        ce = a[:, :, 1]
        vl = np.clip(a[:, :, 2], 0.0, 25.0)
        pit = a[:, :, 3]
        th = a[:, :, 4]
        tm = a[:, :, 5]
        ce_z = ce.sum(axis=1) / np.sqrt(np.maximum(vl.sum(axis=1), 1.0))
        pit_m = pit.mean(axis=1) - 0.5
        tail_z = (th - tm).sum(axis=1) / np.sqrt(np.maximum((tm * (1.0 - tm)).sum(axis=1), 0.05))
        return {
            "mean_regret": reg,
            "abs_ce_z": np.abs(ce_z),
            "abs_pit": np.abs(pit_m),
            "abs_tail_z": np.abs(tail_z),
            "ce_z_signed": ce_z,
            "pit_signed": pit_m,
            "tail_signed": tail_z,
        }

    c = _extract(cal_raw6)
    t = _extract(raw6)
    # Standardize each channel by cal median/MAD for a fair 0-param 3-way combo!
    def _robust_z(tv: np.ndarray, cv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        med = float(np.median(cv))
        mad = float(np.median(np.abs(cv - med))) * 1.4826
        sd = max(mad, float(np.std(cv)), 1e-4)
        return np.abs(tv - med) / sd, np.abs(cv - med) / sd

    tz1, cz1 = _robust_z(t["ce_z_signed"], c["ce_z_signed"])
    tz2, cz2 = _robust_z(t["pit_signed"], c["pit_signed"])
    tz3, cz3 = _robust_z(t["tail_signed"], c["tail_signed"])
    t_combo = np.maximum(np.maximum(tz1, tz2), tz3)
    c_combo = np.maximum(np.maximum(cz1, cz2), cz3)

    return {
        "mean_regret": (t["mean_regret"], c["mean_regret"]),
        "abs_ce_z": (t["abs_ce_z"], c["abs_ce_z"]),
        "abs_pit": (t["abs_pit"], c["abs_pit"]),
        "abs_tail_z": (t["abs_tail_z"], c["abs_tail_z"]),
        "max_z_combo": (t_combo, c_combo),
    }


# ---------------------------------------------------------------------------
# Compact 1D Conv + Transformer (used for both Part A Sample & Part B Splice)
# ---------------------------------------------------------------------------

class BlackBox1DConvTx(nn.Module):
    def __init__(self, c_in: int = 8, d_model: int = 48, n_heads: int = 4, n_layers: int = 2, max_len: int = 256):
        super().__init__()
        self.proj = nn.Linear(c_in, d_model)
        self.dwconv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dwconv7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.mix = nn.Linear(d_model * 3, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h0 = self.proj(x)
        ht = h0.transpose(1, 2)
        h3 = self.dwconv3(ht).transpose(1, 2)
        h7 = self.dwconv7(ht).transpose(1, 2)
        h = self.mix(torch.cat([h0, h3, h7], dim=-1)) + self.pos[:, :T, :]
        h = self.norm(self.enc(h))
        h_mean = h.mean(dim=1)
        h_rms = torch.sqrt(torch.clamp((h * h).mean(dim=1), min=1e-6))
        h_max = h.max(dim=1).values
        return self.head(torch.cat([h_mean, h_rms, h_max], dim=-1)).squeeze(-1)


def train_model(
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    steps: int = 500,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 134,
    d_model: int = 48,
    n_layers: int = 2,
    max_len: int = 64,
) -> BlackBox1DConvTx:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mdl = BlackBox1DConvTx(c_in=X_pos.shape[-1], d_model=d_model, n_heads=4, n_layers=n_layers, max_len=max_len)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)
    half = batch_size // 2
    mdl.train()
    for _ in range(steps):
        ip = rng.integers(0, len(X_pos), size=half)
        in_ = rng.integers(0, len(X_neg), size=half)
        xb = np.concatenate([X_pos[ip], X_neg[in_]], axis=0)
        yb = np.concatenate([np.ones(half, dtype=np.float32), np.zeros(half, dtype=np.float32)], axis=0)
        xt = torch.from_numpy(xb)
        yt = torch.from_numpy(yb)
        loss = F.binary_cross_entropy_with_logits(mdl(xt), yt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        sched.step()
    mdl.eval()
    return mdl


@torch.no_grad()
def score_model(mdl: BlackBox1DConvTx, X: np.ndarray, bs: int = 256) -> np.ndarray:
    if len(X) == 0:
        return np.zeros((0,), dtype=np.float32)
    out = []
    for i in range(0, len(X), bs):
        out.append(mdl(torch.from_numpy(X[i:i + bs])).cpu().numpy())
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# Part B: Localized 16-tok & 32-tok Splice Bursts in 256-tok Greedy Replies
# ---------------------------------------------------------------------------

def load_greedy_replies_256(scores_dir: Path, model_dir: str, min_len: int = 128) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return `(clean_seqs, sub_seqs)` where each seq is `(L, 2)` `[regret, agree1]`."""
    clean_seqs, sub_seqs = [], []
    mdir = scores_dir / model_dir
    for fp in sorted(mdir.glob("*.json.gz")):
        tag = fp.name[:-8]
        if not tag.startswith("local__"):
            continue
        if "strata" in tag:
            continue
        with gzip.open(fp, "rt") as fh:
            arr = json.load(fh)
        for rec in arr:
            if rec.get("mode") != "greedy":
                continue
            toks = rec.get("tokens") or []
            if len(toks) < min_len:
                continue
            a = np.array([[float(t[0] or 0.0), float(t[1] if t[1] is not None else 1.0)] for t in toks[:min_len]], dtype=np.float32)
            if "substitute" in tag:
                sub_seqs.append(a)
            else:
                clean_seqs.append(a)
    return clean_seqs, sub_seqs


def make_splice_dataset(
    clean_seqs: List[np.ndarray],
    sub_seqs: List[np.ndarray],
    n_samples: int,
    splice_lens: Tuple[int, ...],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(clean_arr, spliced_arr)` of shape `(n_samples, L, 2)`."""
    L = clean_seqs[0].shape[0]
    c_out, s_out = [], []
    for _ in range(n_samples):
        base = clean_seqs[int(rng.integers(0, len(clean_seqs)))].copy()
        c_out.append(base)
        sp = clean_seqs[int(rng.integers(0, len(clean_seqs)))].copy()
        donor = sub_seqs[int(rng.integers(0, len(sub_seqs)))]
        slen = int(splice_lens[int(rng.integers(0, len(splice_lens)))])
        pos = int(rng.integers(0, L - slen + 1))
        dpos = int(rng.integers(0, L - slen + 1))
        sp[pos:pos + slen] = donor[dpos:dpos + slen]
        s_out.append(sp)
    return np.asarray(c_out, dtype=np.float32), np.asarray(s_out, dtype=np.float32)


def build_splice_features_6(raw2: np.ndarray, s_clean: float) -> np.ndarray:
    reg = np.clip(raw2[:, :, 0], 0.0, 20.0)
    miss = 1.0 - np.clip(raw2[:, :, 1], 0.0, 1.0)
    reg_n = np.log1p(reg / max(s_clean, 1e-4)) / 3.0
    reg_l = np.log1p(reg) / 2.5
    N, L = reg.shape
    idx = np.arange(L)
    cs_m = np.pad(np.cumsum(miss, axis=1), ((0, 0), (1, 0)))
    cs_r = np.pad(np.cumsum(reg_n, axis=1), ((0, 0), (1, 0)))
    l8 = np.maximum(0, idx - 7)
    l16 = np.maximum(0, idx - 15)
    b8 = (cs_m[:, idx + 1] - cs_m[:, l8]) / (idx - l8 + 1.0)[None, :]
    r16 = (cs_r[:, idx + 1] - cs_r[:, l16]) / (idx - l16 + 1.0)[None, :]
    return np.stack([reg_n, reg_l, miss, (reg > 0.5).astype(np.float32), b8, r16], axis=-1).astype(np.float32)


def sliding_max_regret(raw2: np.ndarray, win: int = 16) -> np.ndarray:
    reg = np.clip(raw2[:, :, 0], 0.0, 20.0)
    cs = np.pad(np.cumsum(reg, axis=1), ((0, 0), (1, 0)))
    w_means = (cs[:, win:] - cs[:, :-win]) / float(win)
    return w_means.max(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 134: Zero-Logprob T=1.0 Sampled & Localized Splice-Burst BlackBox1D")
    ap.add_argument("--scores-dir", type=Path, default=Path("data/scores"))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "suite134_blackbox1d_sampled_and_splice.json")
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(134)

    print("=== Suite 134 Part A: Loading T=1.0 Sampled Traces Across 6 Open Models (ZERO provider logprobs) ===")
    samp_data: Dict[str, Dict[str, np.ndarray]] = {}
    clean_local: Dict[str, np.ndarray] = {}
    sub_local: Dict[str, np.ndarray] = {}
    for lab, mdir in SMALL_MODELS:
        m_eps = load_sample_windows(args.scores_dir, mdir, win_len=64)
        samp_data[mdir] = m_eps
        # Exclude strata (top_k=50 bounded) from clean untruncated calibration!
        c_list = [w for tag, w in m_eps.items() if tag.startswith("local__") and "substitute" not in tag and "strata" not in tag]
        s_list = [w for tag, w in m_eps.items() if "substitute" in tag]
        clean_local[mdir] = np.concatenate(c_list, axis=0)
        sub_local[mdir] = np.concatenate(s_list, axis=0)
        print(f"  [{lab:7s}] {mdir:28s}: clean_T1={len(clean_local[mdir]):4d} w64, sub_T1={len(sub_local[mdir]):4d} w64")

    # 1. Strict Leave-One-Lab-Out (LOLO) at T=1.0
    print("\n=== Part A.1: Strict Leave-One-Lab-Out (LOLO) Zero-Shot Transfer at T=1.0 ===")
    lolo_res: Dict[str, Any] = {}
    for held_lab in ("google", "openai", "alibaba"):
        neg_raw = np.concatenate([clean_local[m] for lab, m in SMALL_MODELS if lab != held_lab], axis=0)
        sub_raw = np.concatenate([sub_local[m] for lab, m in SMALL_MODELS if lab != held_lab], axis=0)
        syn_raw = make_synthetic_sampler_cheats(neg_raw, np.random.default_rng(134))
        pos_raw = np.concatenate([sub_raw, syn_raw], axis=0)
        mdl = train_model(build_sample_features_8(pos_raw), build_sample_features_8(neg_raw), steps=450, seed=134, max_len=64)
        lolo_res[held_lab] = {}
        for lab, mdir in SMALL_MODELS:
            if lab != held_lab:
                continue
            cal_r = clean_local[mdir]
            sub_r = sub_local[mdir]
            bb_c = score_model(mdl, build_sample_features_8(cal_r))
            bb_s = score_model(mdl, build_sample_features_8(sub_r))
            bb_auc = auroc_np(bb_s, bb_c)
            bb_cr, bb_mt = conformal_eprocess_sim(bb_s, bb_c, window_tokens=64)
            sc = scalar_sample_scores(sub_r, cal_r)
            sc_aucs = {k: round(auroc_np(tv, cv), 4) for k, (tv, cv) in sc.items()}
            cb_cr, cb_mt = conformal_eprocess_sim(sc["max_z_combo"][0], sc["max_z_combo"][1], window_tokens=64)
            lolo_res[held_lab][mdir] = {
                "bb_sample_auroc": round(bb_auc, 4),
                "bb_sample_catch": bb_cr,
                "bb_sample_med_tok": bb_mt,
                "scalar_aurocs": sc_aucs,
                "max_z_combo_catch": cb_cr,
                "max_z_combo_med_tok": cb_mt,
            }
            print(f"  LOLO hold={held_lab:7s} -> {mdir:26s}: BB-Samp={bb_auc:.4f}({bb_cr:5.1f}%@{str(bb_mt):>4s}t) | Reg={sc_aucs['mean_regret']:.4f} | |ce_z|={sc_aucs['abs_ce_z']:.4f} | ComboZ={sc_aucs['max_z_combo']:.4f}({cb_cr:5.1f}%)")

    # 2. Universal T=1.0 Model (trained ONLY on local clean + local sub + synthetic sampler cheats — ZERO live cloud!)
    print("\n=== Part A.2: Universal BlackBox1D-Sample -> Real Live OpenRouter T=1.0 Endpoints (ALL 4 Regimes!) ===")
    neg_all = np.concatenate([clean_local[m] for _, m in SMALL_MODELS], axis=0)
    sub_all = np.concatenate([sub_local[m] for _, m in SMALL_MODELS], axis=0)
    syn_all = make_synthetic_sampler_cheats(neg_all, np.random.default_rng(134))
    pos_all = np.concatenate([sub_all, syn_all], axis=0)
    univ_samp_mdl = train_model(build_sample_features_8(pos_all), build_sample_features_8(neg_all), steps=550, seed=134, max_len=64)
    n_params_samp = sum(p.numel() for p in univ_samp_mdl.parameters())
    print(f"  Trained BlackBox1D-Sample: {n_params_samp:,} params (~{n_params_samp/1024:.1f} KiB INT8), clean={len(neg_all)}, pos={len(pos_all)} (sub={len(sub_all)} + syn={len(syn_all)})")

    live_eval_res: Dict[str, Any] = {}
    wins_vs_reg, wins_vs_cez, wins_vs_combo, total_nonclean = 0, 0, 0, 0
    for _, mdir in SMALL_MODELS:
        cal_r = clean_local[mdir]
        bb_c = score_model(univ_samp_mdl, build_sample_features_8(cal_r))
        live_eval_res[mdir] = {}
        for tag, regime_kind in LIVE_SAMPLE_EVAL[mdir]:
            if tag not in samp_data[mdir]:
                continue
            raw = samp_data[mdir][tag]
            bb_t = score_model(univ_samp_mdl, build_sample_features_8(raw))
            bb_auc = auroc_np(bb_t, bb_c)
            bb_cr, bb_mt = conformal_eprocess_sim(bb_t, bb_c, window_tokens=64)
            sc = scalar_sample_scores(raw, cal_r)
            sc_aucs = {k: round(auroc_np(tv, cv), 4) for k, (tv, cv) in sc.items()}
            sc_catch = {}
            for k in ("mean_regret", "abs_ce_z", "abs_pit", "abs_tail_z", "max_z_combo"):
                cr, mt = conformal_eprocess_sim(sc[k][0], sc[k][1], window_tokens=64)
                sc_catch[k] = {"catch": cr, "med_tok": mt}
            live_eval_res[mdir][tag] = {
                "regime": regime_kind,
                "n_w64": int(len(raw)),
                "bb_sample_auroc": round(bb_auc, 4),
                "bb_sample_catch": bb_cr,
                "bb_sample_med_tok": bb_mt,
                "scalar_aurocs": sc_aucs,
                "scalar_catch": sc_catch,
            }
            if not regime_kind.startswith("clean"):
                total_nonclean += 1
                if bb_auc > sc_aucs["mean_regret"] + 0.005:
                    wins_vs_reg += 1
                if bb_auc > sc_aucs["abs_ce_z"] + 0.005:
                    wins_vs_cez += 1
                if bb_auc > sc_aucs["max_z_combo"] + 0.005:
                    wins_vs_combo += 1
            print(
                f"  [{mdir.split('__')[1]:16s}] {tag:18s} ({regime_kind:19s}): "
                f"BB={bb_auc:.4f}({bb_cr:5.1f}%) | Reg={sc_aucs['mean_regret']:.4f}({sc_catch['mean_regret']['catch']:5.1f}%) | "
                f"|ce_z|={sc_aucs['abs_ce_z']:.4f}({sc_catch['abs_ce_z']['catch']:5.1f}%) | "
                f"ComboZ={sc_aucs['max_z_combo']:.4f}({sc_catch['max_z_combo']['catch']:5.1f}%)"
            )
    print(f"  [Live T=1.0 Non-Clean Summary ({total_nonclean} arms)] BB-Sample AUROC wins (>+0.005): vs mean_regret={wins_vs_reg}/{total_nonclean}, vs |ce_z|={wins_vs_cez}/{total_nonclean}, vs max_z_combo={wins_vs_combo}/{total_nonclean}")

    # -----------------------------------------------------------------------
    # Part B: Localized 16-tok & 32-tok Splice Bursts in 256-tok Greedy Replies
    # Train ONLY on Qwen3.5/3.6/3.8 + gpt-oss-20b (L=128) -> Zero-Shot onto unseen Gemma-4-26B & gpt-oss-120b (L=256)!
    # -----------------------------------------------------------------------
    print("\n=== Suite 134 Part B: Localized Splice-Burst Zero-Shot (16-tok & 32-tok Splices in 256-tok Greedy Replies) ===")
    tr_sp_pos, tr_sp_neg = [], []
    for mdir in ("openai__gpt-oss-20b", "qwen__qwen3.5-35b-a3b", "qwen__qwen3.6-35b-a3b", "qwen__qwen3.8-27b"):
        c_s, s_s = load_greedy_replies_256(args.scores_dir, mdir, min_len=128)
        c_arr, sp_arr = make_splice_dataset(c_s, s_s, n_samples=400, splice_lens=(16, 24, 32), rng=rng)
        sc = float(max(0.005, np.quantile(c_arr[:, :, 0].mean(axis=1), 0.90)))
        tr_sp_neg.append(build_splice_features_6(c_arr, sc))
        tr_sp_pos.append(build_splice_features_6(sp_arr, sc))
    Xsp_neg = np.concatenate(tr_sp_neg, axis=0)
    Xsp_pos = np.concatenate(tr_sp_pos, axis=0)
    splice_mdl = train_model(Xsp_pos, Xsp_neg, steps=450, seed=134, max_len=256)
    n_params_sp = sum(p.numel() for p in splice_mdl.parameters())
    print(f"  Trained Zero-Shot BlackBox1D-Splice: {n_params_sp:,} params (~{n_params_sp/1024:.1f} KiB INT8), train_pairs={len(Xsp_neg)}")

    splice_eval: Dict[str, Any] = {}
    for mdir in ("google__gemma-4-26b-a4b-it", "openai__gpt-oss-120b"):
        c_s, s_s = load_greedy_replies_256(args.scores_dir, mdir, min_len=256)
        splice_eval[mdir] = {}
        for slen in (16, 32):
            c_arr, sp_arr = make_splice_dataset(c_s, s_s, n_samples=300, splice_lens=(slen,), rng=np.random.default_rng(134 + slen))
            sc = float(max(0.005, np.quantile(c_arr[:, :, 0].mean(axis=1), 0.90)))
            bb_c = score_model(splice_mdl, build_splice_features_6(c_arr, sc))
            bb_p = score_model(splice_mdl, build_splice_features_6(sp_arr, sc))
            g_c = c_arr[:, :, 0].mean(axis=1)
            g_p = sp_arr[:, :, 0].mean(axis=1)
            m16_c = sliding_max_regret(c_arr, win=16)
            m16_p = sliding_max_regret(sp_arr, win=16)
            m32_c = sliding_max_regret(c_arr, win=32)
            m32_p = sliding_max_regret(sp_arr, win=32)
            res = {
                "splice_len": slen,
                "reply_len": 256,
                "bb_splice_auroc": round(auroc_np(bb_p, bb_c), 4),
                "global_mean_regret_auroc": round(auroc_np(g_p, g_c), 4),
                "sliding_max16_regret_auroc": round(auroc_np(m16_p, m16_c), 4),
                "sliding_max32_regret_auroc": round(auroc_np(m32_p, m32_c), 4),
            }
            splice_eval[mdir][f"splice_{slen}_of_256"] = res
            print(
                f"  [Zero-Shot {mdir.split('__')[1]:16s}] splice {slen:2d}/256 ({100*slen/256:4.1f}%): "
                f"BB-Splice={res['bb_splice_auroc']:.4f} | GlobalReg={res['global_mean_regret_auroc']:.4f} | "
                f"Max16Reg={res['sliding_max16_regret_auroc']:.4f} | Max32Reg={res['sliding_max32_regret_auroc']:.4f}"
            )

    out_obj = {
        "suite": "suite134_blackbox1d_sampled_and_splice",
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_t1_sampled": {
            "params": int(n_params_samp),
            "approx_int8_kib": round(n_params_samp / 1024.0, 1),
            "lolo_3labs": lolo_res,
            "live_openrouter_4regimes": live_eval_res,
            "summary_wins": {
                "total_nonclean": total_nonclean,
                "vs_mean_regret": wins_vs_reg,
                "vs_abs_ce_z": wins_vs_cez,
                "vs_max_z_combo": wins_vs_combo,
            },
        },
        "part_b_localized_splice_256": {
            "params": int(n_params_sp),
            "approx_int8_kib": round(n_params_sp / 1024.0, 1),
            "zero_shot_unseen_models": splice_eval,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved Suite 134 results -> {args.out} ({out_obj['elapsed_s']}s)")


if __name__ == "__main__":
    main()
