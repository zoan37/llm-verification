#!/usr/bin/env python3
"""Suite 133: Universal Cross-Family Zero-Logprob `BlackBox1D v2` Study (7 Models x 4 Labs x 3 GPU Vendors).

Tests two core scientific questions for zero-provider-logprob verification (strictly ZERO provider
logprobs — only the referee's own scores over the provider's plain text tokens):

Part A — Universal Small->Giant & Leave-One-Lab-Out (LOLO) Zero-Shot Transfer (`W = 64` tokens):
  Uses ONLY universal per-token `(regret, agree1)` normalized by each model's clean calibration scale
  `s_clean` (just like `fit_sku_scale` for Axial2D!), expanded into an 8-channel 1D sequence capturing
  normalized regret, disagreement bursts, severe blunders, and cumulative drift.
  1. Leave-One-Lab-Out (LOLO) across 3 AI labs (<=120B): hold out Google (Gemma-4-26B), OpenAI
     (gpt-oss-20b + 120b), and Alibaba (Qwen3.5/3.6/3.8) in turn — training ONLY on local clean vs
     local degraded substitutes of the other two labs!
  2. Small->Giant Zero-Shot Transfer: train ONLY on the 6 small/medium models' local clean vs local
     substitutes (ZERO DeepSeek data, ZERO live cloud endpoints, ZERO AMD data) and test zero-shot on:
       - All 88 live OpenRouter cloud endpoints across the 6 models (e.g. Venice Qwen3.8, AkashML FP4
         Gemma-4, Darkbloom FP4, AtlasCloud FP8, SiliconFlow FP8, Alibaba vs clean BF16/FP8 endpoints)
       - 510.3 GB DeepSeek-V4.1-Flash-1214 Wave 1 (26 live endpoints + 3 1017 swaps) & Wave 2 (9
         endpoints x 24 unseen prompts on B200 & H200) — including `featherless/fp8`, `relace/fp4`,
         and `relace/prime`!
  Every arm is benchmarked head-to-head against plain 0-parameter scalar `mean_regret` over the exact
  same `W = 64` windows inside the exact same conformal multi-power e-process.

Part B — Rich Referee-Only Geometry (`margin_12`, `ref_entropy`, `chosen_rank`, `margin_blunder`,
  still ZERO provider logprobs!) on 16-token spans:
  Tests whether giving `BlackBox1D-Rich` the referee's own uncertainty, top-1/top-2 margin, and
  chosen-token rank lets it outperform plain `mean_regret` on 510 GB DeepSeek held-out Exp DH/DI/DR,
  zero-shot 3rd-vendor 2x AMD Instinct MI325X (Suite 127), and zero-shot Qwen3.6-35B (`real_spans`),
  and ablates against 0-parameter `mean(margin_blunder)` and `mean(chosen_rank)` to separate
  feature gain from neural architecture gain.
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

# Known clean vs suspect/degraded live cloud tags from the published 6-model OpenRouter audit
# (used ONLY for read-only evaluation, NEVER during training!)
NOTABLE_CLOUD_TARGETS = {
    "google__gemma-4-26b-a4b-it": [
        "coreweave__bf16", "parasail__bf16", "venice__bf16", "deepinfra__fp8",
        "akashml__fp4", "darkbloom",
    ],
    "openai__gpt-oss-20b": [
        "parasail__fp4", "deepinfra__bf16", "groq", "siliconflow__fp8",
    ],
    "openai__gpt-oss-120b": [
        "deepinfra__bf16", "crusoe__bf16", "cerebras__fp16", "venice__int4",
    ],
    "qwen__qwen3.5-35b-a3b": [
        "deepinfra__fp8", "parasail__fp8", "alibaba", "atlas-cloud__fp8",
        "siliconflow__fp8", "darkbloom__fp4",
    ],
    "qwen__qwen3.6-35b-a3b": [
        "coreweave__fp8", "deepinfra__fp8", "parasail__fp8",
        "atlas-cloud__fp8", "darkbloom__fp4",
    ],
    "qwen__qwen3.8-27b": [
        "deepinfra__bf16", "coreweave__fp8", "parasail__fp8",
        "alibaba", "darkbloom__fp4", "venice__fp8",
    ],
}

DS_TRAIN_EXPS = [
    "exp_ae_spans_b200.json", "exp_ao_spans_b200.json", "exp_as_spans_b200.json",
    "exp_aw_spans_b200.json", "exp_bc_engram_spans_b200.json", "exp_br_mhc_spans_b200.json",
    "exp_bv_moe_router_spans_h200.json", "exp_bx_component_faults_spans_b200.json",
    "exp_cd_bitwidth_sleeper_spans_b200.json", "exp_ce_sys_tamper_spans_h200.json",
    "exp_cf_multitenant_batch_spans_b200.json", "exp_ck_vlm_spans_h200.json",
    "exp_cl_spans_b200.json", "exp_cn_spans_h200.json", "exp_co_spans_b200.json",
    "exp_cp_spans_h200.json", "exp_cq_spans_b200.json", "exp_cr_spans_h200.json",
    "exp_cs_spans_h200.json", "exp_cx_spans_b200.json", "exp_cy_spans_h200.json",
    "exp_cz_spans_b200.json", "exp_da_spans_b200.json", "exp_db_spans_h200.json",
    "exp_dc_spans_b200.json", "exp_dd_spans_h200.json", "exp_de_spans_b200.json",
    "exp_df_spans_h200.json", "exp_dg_spans_b200.json", "exp_dk_spans_b200.json",
    "exp_dl_spans_h200.json", "exp_dm_spans_h200.json", "exp_dn_spans_h200.json",
]
DS_HELDOUT_EXPS = ["exp_dh_spans_h200.json", "exp_di_spans_b200.json", "exp_dr_spans_h200.json"]
DS_EXCLUDE_TRAIN_SUBSTRS = (
    "stale_buf", "no_op", "moe_cold_prune_12pct", "moe_cold_prune_25pct",
    "vlm_aligner_int4", "adaptive_very_confident", "solo_router_int4_row",
    "solo_lmhead_int4_row", "stack_2_shared", "stack_3_plus",
)


def is_clean_ds_regime(name: str) -> bool:
    low = name.lower()
    if any(k in low for k in ("clean", "honest", "batch_b", "target_honest", "spec_lossless", "mhc_fn_bf16", "mhc_fn_fp8", "mhc_bf16", "mhc_fp8")):
        if any(bad in low for bad in ("mhc_deep", "zero", "bypass", "prune", "drop", "evict", "stride", "steer", "lora", "int3", "int4", "int6")):
            return False
        return True
    return False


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
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    r_pos = ranks[:len(pos)].sum()
    n1, n0 = len(pos), len(neg)
    return float((r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def conformal_eprocess_sim(
    test_scores: np.ndarray,
    cal_scores: np.ndarray,
    n_streams: int = 80,
    max_windows: int = 80,
    window_tokens: int = 64,
    thresh: float = 1000.0,
    seed: int = 133,
    smooth_ties: bool = False,
) -> Tuple[float, Optional[int]]:
    """Multi-power conformal betting martingale (k in {0.25, 0.5, 0.75}) over windows."""
    cal_sorted = np.sort(np.asarray(cal_scores, dtype=np.float64))
    m = len(cal_sorted)
    if m == 0 or len(test_scores) == 0:
        return 0.0, None
    ts = np.asarray(test_scores, dtype=np.float64)
    idx_left = np.searchsorted(cal_sorted, ts, side="left")
    idx_right = np.searchsorted(cal_sorted, ts, side="right")
    n_gt = m - idx_right
    n_eq = idx_right - idx_left
    n_ge = m - idx_left

    ks = (0.25, 0.5, 0.75)
    rng = np.random.default_rng(seed)
    crossed = 0
    cross_toks: List[int] = []
    for _ in range(n_streams):
        order = rng.integers(0, len(ts), size=max_windows)
        ws = [1.0, 1.0, 1.0]
        hit = None
        for step_i, idx in enumerate(order, 1):
            if smooth_ties:
                u = float(rng.uniform(0.0, 1.0))
                p = (1.0 + float(n_gt[idx]) + u * float(n_eq[idx])) / (m + 1.0)
            else:
                p = (1.0 + float(n_ge[idx])) / (m + 1.0)
            p = max(1.0 / (m + 1.0), min(1.0, p))
            for j, k in enumerate(ks):
                ws[j] = min(1e12, ws[j] * (k * (p ** (k - 1.0))))
            w_avg = sum(ws) / len(ws)
            if w_avg >= thresh:
                hit = step_i * window_tokens
                break
        if hit is not None:
            crossed += 1
            cross_toks.append(hit)
    med = int(np.median(cross_toks)) if cross_toks else None
    return round(100.0 * crossed / n_streams, 2), med


def sequential_max_wealth(test_scores: np.ndarray, cal_scores: np.ndarray) -> float:
    """Deterministic sequential max wealth across the actual ordered windows (no bootstrap)."""
    cal_sorted = np.sort(np.asarray(cal_scores, dtype=np.float64))
    m = len(cal_sorted)
    if m == 0 or len(test_scores) == 0:
        return 1.0
    ts = np.asarray(test_scores, dtype=np.float64)
    idx_left = np.searchsorted(cal_sorted, ts, side="left")
    pvals = np.clip((1.0 + (m - idx_left)) / (m + 1.0), 1.0 / (m + 1.0), 1.0)
    ks = (0.25, 0.5, 0.75)
    ws = [1.0, 1.0, 1.0]
    mx = 1.0
    for p in pvals:
        for j, k in enumerate(ks):
            ws[j] = min(1e12, ws[j] * (k * (float(p) ** (k - 1.0))))
        mx = max(mx, sum(ws) / len(ws))
    return float(mx)


# ---------------------------------------------------------------------------
# Universal W=64 Feature Extraction (ONLY regret & agree1, scale-normalized)
# ---------------------------------------------------------------------------

def slice_universal_windows(
    seqs: List[Tuple[np.ndarray, np.ndarray]],
    win_len: int = 64,
    stride: int = 64,
) -> np.ndarray:
    """Slice list of `(regrets, agrees)` 1D arrays into `(N, win_len, 2)` raw windows."""
    out = []
    for reg, ag in seqs:
        L = min(len(reg), len(ag))
        if L < win_len:
            continue
        for start in range(0, L - win_len + 1, stride):
            r = np.clip(reg[start:start + win_len], 0.0, 20.0)
            a = np.clip(ag[start:start + win_len], 0.0, 1.0)
            out.append(np.stack([r, a], axis=-1))
    if not out:
        return np.zeros((0, win_len, 2), dtype=np.float32)
    return np.asarray(out, dtype=np.float32)


def fit_clean_regret_scale(raw_clean: np.ndarray) -> float:
    """Robust scale of clean baseline regret (p90 of per-window mean_regret, floored at 0.005)."""
    if len(raw_clean) == 0:
        return 0.02
    wm = raw_clean[:, :, 0].mean(axis=1)
    return float(max(0.005, np.quantile(wm, 0.90)))


def build_universal_features(raw2: np.ndarray, s_clean: float) -> np.ndarray:
    """Build `(N, W, 8)` scale-normalized zero-logprob 1D tensor from `(N, W, 2)` `[regret, agree1]`."""
    reg = raw2[:, :, 0]
    ag = raw2[:, :, 1]
    miss = 1.0 - ag
    reg_log = np.log1p(reg)
    reg_norm = np.log1p(reg / max(s_clean, 1e-4)) / 3.0
    big_miss = (reg > 0.5).astype(np.float32)
    sev_miss = (reg > 2.0).astype(np.float32)

    N, W = reg.shape
    # 4-token local burst of misses & 8-token local mean of reg_norm
    cs_m = np.pad(np.cumsum(miss, axis=1), ((0, 0), (1, 0)))
    idx = np.arange(W)
    l4 = np.maximum(0, idx - 3)
    burst4 = (cs_m[:, idx + 1] - cs_m[:, l4]) / (idx - l4 + 1.0)[None, :]

    cs_r = np.pad(np.cumsum(reg_norm, axis=1), ((0, 0), (1, 0)))
    l8 = np.maximum(0, idx - 7)
    locr8 = (cs_r[:, idx + 1] - cs_r[:, l8]) / (idx - l8 + 1.0)[None, :]

    cum_miss = cs_m[:, 1:] / (idx + 1.0)[None, :]
    feats = np.stack([
        reg_norm,
        reg_log / 2.5,
        miss,
        big_miss,
        sev_miss,
        burst4,
        locr8,
        cum_miss,
    ], axis=-1).astype(np.float32)
    return feats


# ---------------------------------------------------------------------------
# Compact 1D Transformer (BlackBox1D v2)
# ---------------------------------------------------------------------------

class BlackBox1Dv2(nn.Module):
    def __init__(self, c_in: int = 8, d_model: int = 48, n_heads: int = 4, n_layers: int = 2, max_len: int = 64):
        super().__init__()
        self.proj = nn.Linear(c_in, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        # Triple pooling (mean + rms + max) + residual skip of global mean regret channel
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.proj(x) + self.pos[:, :T, :]
        h = self.norm(self.enc(h))
        h_mean = h.mean(dim=1)
        h_rms = torch.sqrt(torch.clamp((h * h).mean(dim=1), min=1e-6))
        h_max = h.max(dim=1).values
        feat = torch.cat([h_mean, h_rms, h_max], dim=-1)
        return self.head(feat).squeeze(-1)


def train_bb1d(
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    steps: int = 450,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 133,
    d_model: int = 48,
    n_layers: int = 2,
) -> BlackBox1Dv2:
    torch.manual_seed(seed)
    np.random.seed(seed)
    c_in = X_pos.shape[-1]
    max_len = X_pos.shape[1]
    model = BlackBox1Dv2(c_in=c_in, d_model=d_model, n_heads=4, n_layers=n_layers, max_len=max_len)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    rng = np.random.default_rng(seed)
    half = batch_size // 2
    model.train()
    for _ in range(steps):
        ip = rng.integers(0, len(X_pos), size=half)
        in_ = rng.integers(0, len(X_neg), size=half)
        xb = np.concatenate([X_pos[ip], X_neg[in_]], axis=0)
        yb = np.concatenate([np.ones(half, dtype=np.float32), np.zeros(half, dtype=np.float32)], axis=0)
        # Mild scale jitter augmentation on normalized channels for cross-hardware robustness
        jitter = rng.uniform(0.85, 1.15, size=(len(xb), 1, 1)).astype(np.float32)
        xb = xb.copy()
        xb[:, :, 0:2] *= jitter
        xt = torch.from_numpy(xb)
        yt = torch.from_numpy(yb)
        logits = model(xt)
        loss = F.binary_cross_entropy_with_logits(logits, yt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def score_bb1d(model: BlackBox1Dv2, X: np.ndarray, bs: int = 512) -> np.ndarray:
    if len(X) == 0:
        return np.zeros((0,), dtype=np.float32)
    out = []
    for i in range(0, len(X), bs):
        xt = torch.from_numpy(X[i:i + bs])
        out.append(model(xt).cpu().numpy())
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# Loaders for Part A (6 small/medium models + DeepSeek Wave 1 & Wave 2)
# ---------------------------------------------------------------------------

def load_small_model_greedy(scores_dir: Path, model_dir: str) -> Dict[str, np.ndarray]:
    """Return `{endpoint_tag: (N, 64, 2)}` raw `[regret, agree1]` windows for greedy replies."""
    out: Dict[str, np.ndarray] = {}
    mdir = scores_dir / model_dir
    for fp in sorted(mdir.glob("*.json.gz")):
        tag = fp.name[:-8]
        with gzip.open(fp, "rt") as fh:
            arr = json.load(fh)
        seqs = []
        for rec in arr:
            if rec.get("mode") != "greedy":
                continue
            toks = rec.get("tokens") or []
            if len(toks) < 64:
                continue
            reg = np.array([float(t[0] or 0.0) for t in toks], dtype=np.float32)
            ag = np.array([float(t[1] if t[1] is not None else 1.0) for t in toks], dtype=np.float32)
            seqs.append((reg, ag))
        w = slice_universal_windows(seqs, win_len=64, stride=64)
        if len(w) > 0:
            out[tag] = w
    return out


def load_deepseek_live_w64(scored_dir: Path, prefix: str = "b200_1214_scored_") -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load Wave 1 (`A_short_t0`) and Wave 2 (`W2__`) greedy replies as `(N, 64, 2)` windows."""
    w1: Dict[str, np.ndarray] = {}
    w2: Dict[str, np.ndarray] = {}
    for fp in sorted(scored_dir.glob(f"{prefix}*.json")):
        name = fp.name[len(prefix):-5]
        if name.startswith("self"):
            continue
        d = json.loads(fp.read_text())
        recs = d.get("records") or []
        seqs = []
        for r in recs:
            blk = str(r.get("block") or "")
            if not (blk.startswith("A_") or blk.startswith("W2A_") or "short_t0" in blk):
                continue
            m = r.get("metrics") or {}
            reg = m.get("regrets")
            ag = m.get("agree1_vec")
            if isinstance(reg, list) and isinstance(ag, list) and len(reg) >= 64:
                seqs.append((np.asarray(reg, dtype=np.float32), np.asarray(ag, dtype=np.float32)))
        w = slice_universal_windows(seqs, win_len=64, stride=64)
        if len(w) == 0:
            continue
        ep_key = d.get("ep_key") or name.replace("__", "/")
        if name.startswith("W2__"):
            w2[ep_key] = w
        else:
            w1[ep_key] = w
    return w1, w2


# ---------------------------------------------------------------------------
# Part B — Rich Referee-Only 12-Channel Geometry (16-tok spans, ZERO provider LPs)
# ---------------------------------------------------------------------------

def parse_top20(step: Any) -> List[Tuple[int, float]]:
    if isinstance(step, dict):
        items = [(int(k), float(v)) for k, v in step.items()]
        items.sort(key=lambda x: -x[1])
        return items[:20]
    if isinstance(step, (list, tuple)):
        return [(int(it[0]), float(it[1])) for it in step[:20] if isinstance(it, (list, tuple)) and len(it) >= 2]
    return []


def extract_rich_referee_span(ref_top20_seq: List[Any], token_ids: List[int], span_len: int = 16) -> Optional[np.ndarray]:
    """Return `(16, 10)` raw referee-only per-token features using ZERO provider logprobs:
    [regret, agree1, margin_12, ref_entropy, chosen_rank_norm, margin_blunder,
     conf_weighted_regret, high_conf_miss, in_top5, surprise_z].
    """
    if len(ref_top20_seq) < span_len or len(token_ids) < span_len:
        return None
    arr = np.zeros((span_len, 10), dtype=np.float32)
    for t in range(span_len):
        r_top = parse_top20(ref_top20_seq[t])
        if not r_top:
            return None
        top1_tid, top1_lp = r_top[0]
        top2_lp = r_top[1][1] if len(r_top) >= 2 else top1_lp - 10.0
        margin_12 = max(0.0, min(15.0, top1_lp - top2_lp))

        # Referee top-20 entropy (normalized probability over top-20 + tail mass)
        lps = np.array([lp for _, lp in r_top], dtype=np.float64)
        ps = np.exp(np.clip(lps, -30.0, 0.0))
        p_sum = float(ps.sum())
        tail_p = max(0.0, 1.0 - p_sum)
        ent = -float(np.sum(ps * np.log(np.clip(ps, 1e-12, 1.0))))
        if tail_p > 1e-9:
            ent -= tail_p * math.log(tail_p)
        ent = max(0.0, min(6.0, ent))

        etid = int(token_ids[t])
        rank = 20
        clp = r_top[-1][1] - 1.0
        for r_idx, (tid, lp) in enumerate(r_top):
            if tid == etid:
                rank = r_idx
                clp = lp
                break
        reg = max(0.0, min(20.0, top1_lp - clp))
        ag1 = 1.0 if etid == top1_tid else 0.0
        miss = 1.0 - ag1
        rank_norm = rank / 20.0
        margin_blunder = miss * margin_12
        p_top1 = math.exp(max(-20.0, min(0.0, top1_lp)))
        conf_w_reg = math.log1p(reg) * p_top1
        high_conf_miss = 1.0 if (miss > 0.5 and margin_12 > 1.0) else 0.0
        in_top5 = 1.0 if rank < 5 else 0.0
        surprise_z = min(10.0, reg / (margin_12 + 0.25))
        arr[t] = (
            reg, ag1, margin_12, ent, rank_norm, margin_blunder,
            conf_w_reg, high_conf_miss, in_top5, surprise_z,
        )
    return arr


def build_rich_features_12(raw10: np.ndarray, s_clean: float, zero_gate: bool = False) -> np.ndarray:
    """Scale-normalize `(N, 16, 10)` referee-only features and append 2 temporal burst channels -> `(N, 16, 12)`.
    If `zero_gate=True`, mask all context channels (`margin_12`, `ref_entropy`, `in_top5`) by `miss`
    so agreeing tokens are identically zero (preventing prompt/entropy shortcuts on zero-regret spans!).
    """
    reg = raw10[:, :, 0]
    miss = 1.0 - raw10[:, :, 1]
    margin_12 = raw10[:, :, 2] * (miss if zero_gate else 1.0)
    ent = raw10[:, :, 3] * (miss if zero_gate else 1.0)
    rank_n = raw10[:, :, 4]
    m_blund = raw10[:, :, 5]
    cw_reg = raw10[:, :, 6]
    hc_miss = raw10[:, :, 7]
    not_in_t5 = (1.0 - raw10[:, :, 8]) * (miss if zero_gate else 1.0)
    surp_z = raw10[:, :, 9]

    reg_n = np.log1p(reg / max(s_clean, 1e-4)) / 3.0
    m_blund_n = np.log1p(m_blund / max(s_clean, 1e-4)) / 3.0

    N, T = reg.shape
    cs_m = np.pad(np.cumsum(miss, axis=1), ((0, 0), (1, 0)))
    idx = np.arange(T)
    l4 = np.maximum(0, idx - 3)
    burst4 = (cs_m[:, idx + 1] - cs_m[:, l4]) / (idx - l4 + 1.0)[None, :]
    cum_blund = np.cumsum(m_blund_n, axis=1) / (idx + 1.0)[None, :]

    return np.stack([
        reg_n, miss, margin_12 / 5.0, ent / 3.0, rank_n, m_blund_n,
        cw_reg / 2.0, hc_miss, not_in_t5, surp_z / 4.0, burst4, cum_blund,
    ], axis=-1).astype(np.float32)


def load_ds_rich_spans(exp_path: Path) -> Dict[str, np.ndarray]:
    d = json.loads(exp_path.read_text())
    if isinstance(d, dict) and isinstance(d.get("spans_by_regime"), dict):
        regimes = d["spans_by_regime"]
    elif isinstance(d, dict) and isinstance(d.get("regimes"), dict):
        regimes = d["regimes"]
    else:
        regimes = d
    out: Dict[str, np.ndarray] = {}
    if not isinstance(regimes, dict):
        return out
    for rname, spans in regimes.items():
        if not isinstance(spans, list):
            continue
        arrs = []
        for sp in spans:
            if not isinstance(sp, dict):
                continue
            rt = sp.get("ref_top20")
            tids = sp.get("token_ids") or sp.get("chosen_ids")
            if isinstance(rt, list) and isinstance(tids, list):
                a = extract_rich_referee_span(rt, tids, 16)
                if a is not None:
                    arrs.append(a)
                continue
            steps = sp.get("steps")
            if isinstance(steps, list) and len(steps) >= 16:
                rt_s = [st.get("ref_top20") or st.get("ref_top") for st in steps[:16]]
                tids_s = []
                ok = True
                for st in steps[:16]:
                    tid = st.get("chosen_id")
                    if tid is None:
                        tid = st.get("tid")
                    if tid is None:
                        tid = st.get("token_id")
                    if tid is None:
                        ok = False
                        break
                    tids_s.append(int(tid))
                if ok:
                    a = extract_rich_referee_span(rt_s, tids_s, 16)
                    if a is not None:
                        arrs.append(a)
        if arrs:
            out[rname] = np.asarray(arrs, dtype=np.float32)
    return out


def load_mi325x_rich_spans(mi_path: Path) -> Dict[str, np.ndarray]:
    d = json.loads(mi_path.read_text())
    arms = d.get("arms") or d
    out: Dict[str, np.ndarray] = {}
    for arm_name, records in arms.items():
        if not isinstance(records, list):
            continue
        arrs = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            rt = rec.get("ref_top20")
            tids = rec.get("gen_ids") or rec.get("token_ids") or rec.get("chosen_ids")
            if not (isinstance(rt, list) and isinstance(tids, list)):
                continue
            L = min(len(rt), len(tids))
            for st in range(0, L - 16 + 1, 16):
                a = extract_rich_referee_span(rt[st:st + 16], tids[st:st + 16], 16)
                if a is not None:
                    arrs.append(a)
        if arrs:
            out[arm_name] = np.asarray(arrs, dtype=np.float32)
    return out


def load_qwen36_real_spans(rs_path: Path) -> Dict[str, np.ndarray]:
    d = json.loads(rs_path.read_text())
    conds = d.get("conditions") or {}
    out: Dict[str, np.ndarray] = {}
    for cname, items in conds.items():
        arrs = []
        for it in items:
            rt = it.get("ref_tops")
            tids = it.get("tokens")
            if isinstance(rt, list) and isinstance(tids, list):
                a = extract_rich_referee_span(rt, tids, 16)
                if a is not None:
                    arrs.append(a)
        if arrs:
            out[cname] = np.asarray(arrs, dtype=np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 133: Universal Cross-Family Zero-Logprob BlackBox1D v2")
    ap.add_argument("--scores-dir", type=Path, default=Path("data/scores"))
    ap.add_argument("--ds-scored-dir", type=Path, required=True)
    ap.add_argument("--ds-spans-dir", type=Path, required=True)
    ap.add_argument("--mi325x-traces", type=Path, required=True)
    ap.add_argument("--qwen36-spans", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "suite133_general_blackbox1d_cross_family.json")
    args = ap.parse_args()

    t0 = time.time()
    print("=== Suite 133 Part A: Loading 6 Small/Medium Models (48-prompt greedy W=64) ===")
    small_data: Dict[str, Dict[str, np.ndarray]] = {}
    small_clean_scale: Dict[str, float] = {}
    small_local_clean: Dict[str, np.ndarray] = {}
    small_local_sub: Dict[str, np.ndarray] = {}
    for lab, mdir in SMALL_MODELS:
        m_eps = load_small_model_greedy(args.scores_dir, mdir)
        small_data[mdir] = m_eps
        c_list = [w for tag, w in m_eps.items() if tag.startswith("local__") and "substitute" not in tag]
        s_list = [w for tag, w in m_eps.items() if "substitute" in tag]
        raw_c = np.concatenate(c_list, axis=0)
        raw_s = np.concatenate(s_list, axis=0)
        sc = fit_clean_regret_scale(raw_c)
        small_clean_scale[mdir] = sc
        small_local_clean[mdir] = raw_c
        small_local_sub[mdir] = raw_s
        print(f"  [{lab:7s}] {mdir:30s}: local_clean={len(raw_c):4d} w64 (scale={sc:.4f}), local_sub={len(raw_s):4d} w64, eps={len(m_eps)}")

    # 1. Leave-One-Lab-Out (LOLO) across Google / OpenAI / Alibaba
    print("\n=== Part A.1: Strict Leave-One-Lab-Out (LOLO) Zero-Shot Transfer (W=64) ===")
    lolo_results: Dict[str, Any] = {}
    for held_lab in ("google", "openai", "alibaba"):
        tr_pos, tr_neg = [], []
        for lab, mdir in SMALL_MODELS:
            if lab == held_lab:
                continue
            sc = small_clean_scale[mdir]
            tr_neg.append(build_universal_features(small_local_clean[mdir], sc))
            tr_pos.append(build_universal_features(small_local_sub[mdir], sc))
        X_pos = np.concatenate(tr_pos, axis=0)
        X_neg = np.concatenate(tr_neg, axis=0)
        mdl = train_bb1d(X_pos, X_neg, steps=400, seed=133)
        lab_eval: Dict[str, Any] = {}
        for lab, mdir in SMALL_MODELS:
            if lab != held_lab:
                continue
            sc = small_clean_scale[mdir]
            cal_raw = small_local_clean[mdir]
            sub_raw = small_local_sub[mdir]
            cal_bb = score_bb1d(mdl, build_universal_features(cal_raw, sc))
            sub_bb = score_bb1d(mdl, build_universal_features(sub_raw, sc))
            cal_reg = cal_raw[:, :, 0].mean(axis=1)
            sub_reg = sub_raw[:, :, 0].mean(axis=1)
            bb_auc = auroc_np(sub_bb, cal_bb)
            reg_auc = auroc_np(sub_reg, cal_reg)
            bb_cr, bb_mt = conformal_eprocess_sim(sub_bb, cal_bb, window_tokens=64)
            reg_cr, reg_mt = conformal_eprocess_sim(sub_reg, cal_reg, window_tokens=64)
            lab_eval[mdir] = {
                "n_clean": int(len(cal_raw)),
                "n_sub": int(len(sub_raw)),
                "bb_auroc": round(bb_auc, 4),
                "reg_auroc": round(reg_auc, 4),
                "bb_catch_pct": bb_cr,
                "bb_med_tok": bb_mt,
                "reg_catch_pct": reg_cr,
                "reg_med_tok": reg_mt,
            }
            print(f"  LOLO hold={held_lab:7s} -> {mdir:28s}: BB1D={bb_auc:.4f} ({bb_cr}%@{bb_mt}t) vs Regret={reg_auc:.4f} ({reg_cr}%@{reg_mt}t)")
        lolo_results[held_lab] = lab_eval

    # 2. Universal Small-Only Model (trained on all 6 models' local clean vs local substitutes ONLY)
    print("\n=== Part A.2: Small-Only Universal BlackBox1D-64 -> 88 Live Cloud Endpoints + 510 GB DeepSeek-V4.1 ===")
    X_pos_all = np.concatenate([build_universal_features(small_local_sub[m], small_clean_scale[m]) for _, m in SMALL_MODELS], axis=0)
    X_neg_all = np.concatenate([build_universal_features(small_local_clean[m], small_clean_scale[m]) for _, m in SMALL_MODELS], axis=0)
    univ_mdl = train_bb1d(X_pos_all, X_neg_all, steps=500, seed=133)
    n_params_univ = sum(p.numel() for p in univ_mdl.parameters())
    print(f"  Trained Universal Small-Only BlackBox1D-64: {n_params_univ:,} params (~{n_params_univ/1024:.1f} KiB INT8), train_clean={len(X_neg_all)}, train_sub={len(X_pos_all)}")

    # Evaluate zero-shot on notable live OpenRouter endpoints across the 6 small/medium models
    cloud_6model_eval: Dict[str, Any] = {}
    for _, mdir in SMALL_MODELS:
        sc = small_clean_scale[mdir]
        cal_raw = small_local_clean[mdir]
        cal_bb = score_bb1d(univ_mdl, build_universal_features(cal_raw, sc))
        cal_reg = cal_raw[:, :, 0].mean(axis=1)
        cloud_6model_eval[mdir] = {}
        for tag in NOTABLE_CLOUD_TARGETS[mdir]:
            if tag not in small_data[mdir]:
                continue
            raw = small_data[mdir][tag]
            bb = score_bb1d(univ_mdl, build_universal_features(raw, sc))
            rg = raw[:, :, 0].mean(axis=1)
            bb_auc = auroc_np(bb, cal_bb)
            rg_auc = auroc_np(rg, cal_reg)
            bb_cr, bb_mt = conformal_eprocess_sim(bb, cal_bb, window_tokens=64)
            rg_cr, rg_mt = conformal_eprocess_sim(rg, cal_reg, window_tokens=64)
            cloud_6model_eval[mdir][tag] = {
                "n_w64": int(len(raw)),
                "bb_auroc": round(bb_auc, 4),
                "reg_auroc": round(rg_auc, 4),
                "bb_catch_pct": bb_cr,
                "bb_med_tok": bb_mt,
                "reg_catch_pct": rg_cr,
                "reg_med_tok": rg_mt,
                "bb_seq_max_w": round(sequential_max_wealth(bb, cal_bb), 1),
                "reg_seq_max_w": round(sequential_max_wealth(rg, cal_reg), 1),
            }
            print(f"  [6-Model Cloud] {mdir.split('__')[1]:18s} | {tag:18s}: BB={bb_auc:.4f} ({bb_cr:5.1f}%@{str(bb_mt):>5s}t) vs Reg={rg_auc:.4f} ({rg_cr:5.1f}%@{str(rg_mt):>5s}t)")

    # Zero-shot transfer onto 510.3 GB DeepSeek-V4.1 Wave 1 (B200) & Wave 2 (B200 & H200)!
    print("\n=== Part A.3: ZERO-SHOT Small->Giant (<=120B -> 763B 510 GB DeepSeek-V4.1 Live OpenRouter, W=64) ===")
    ds_eval: Dict[str, Any] = {}
    for ref_name, prefix in [("b200", "b200_1214_scored_"), ("h200", "h200_1214_scored_")]:
        w1, w2 = load_deepseek_live_w64(args.ds_scored_dir, prefix=prefix)
        outliers = {"1214:featherless/fp8", "1214:relace/fp4", "1214:relace/prime"}
        clean_w1_keys = sorted(k for k in w1 if k.startswith("1214:") and k not in outliers)
        target_w1_keys = sorted(k for k in w1 if k.startswith("1017:") or k in outliers)

        # Strict LOPO on all clean Wave 1 endpoints
        lopo_bb_fa = 0
        lopo_reg_fa = 0
        for held in clean_w1_keys:
            cal_raw = np.concatenate([w1[k] for k in clean_w1_keys if k != held], axis=0)
            sc = fit_clean_regret_scale(cal_raw)
            cal_bb = score_bb1d(univ_mdl, build_universal_features(cal_raw, sc))
            cal_rg = cal_raw[:, :, 0].mean(axis=1)
            te_raw = w1[held]
            te_bb = score_bb1d(univ_mdl, build_universal_features(te_raw, sc))
            te_rg = te_raw[:, :, 0].mean(axis=1)
            if sequential_max_wealth(te_bb, cal_bb) >= 1000.0:
                lopo_bb_fa += 1
            if sequential_max_wealth(te_rg, cal_rg) >= 1000.0:
                lopo_reg_fa += 1

        # Pooled clean W1 calibration for W1 targets
        cal_w1_raw = np.concatenate([w1[k] for k in clean_w1_keys], axis=0)
        sc_w1 = fit_clean_regret_scale(cal_w1_raw)
        cal_w1_bb = score_bb1d(univ_mdl, build_universal_features(cal_w1_raw, sc_w1))
        cal_w1_rg = cal_w1_raw[:, :, 0].mean(axis=1)

        w1_targets_res: Dict[str, Any] = {}
        for k in target_w1_keys:
            raw = w1[k]
            bb = score_bb1d(univ_mdl, build_universal_features(raw, sc_w1))
            rg = raw[:, :, 0].mean(axis=1)
            bb_auc = auroc_np(bb, cal_w1_bb)
            rg_auc = auroc_np(rg, cal_w1_rg)
            bb_cr, bb_mt = conformal_eprocess_sim(bb, cal_w1_bb, window_tokens=64)
            rg_cr, rg_mt = conformal_eprocess_sim(rg, cal_w1_rg, window_tokens=64)
            w1_targets_res[k] = {
                "n_w64": int(len(raw)),
                "bb_auroc": round(bb_auc, 4),
                "reg_auroc": round(rg_auc, 4),
                "bb_catch_pct": bb_cr,
                "bb_med_tok": bb_mt,
                "reg_catch_pct": rg_cr,
                "reg_med_tok": rg_mt,
                "bb_seq_max_w": round(sequential_max_wealth(bb, cal_w1_bb), 1),
                "reg_seq_max_w": round(sequential_max_wealth(rg, cal_w1_rg), 1),
            }
            print(f"  [DS {ref_name} W1] {k:24s}: BB={bb_auc:.4f} ({bb_cr:5.1f}%@{str(bb_mt):>5s}t, W={w1_targets_res[k]['bb_seq_max_w']:>7.1f}) vs Reg={rg_auc:.4f} ({rg_cr:5.1f}%@{str(rg_mt):>5s}t, W={w1_targets_res[k]['reg_seq_max_w']:>7.1f})")

        # Wave 2 (unseen 24 prompts x 9 endpoints) — LOPO on the 6 clean W2 controls + scoring the 3 outliers
        w2_clean_keys = sorted(k for k in w2 if not any(o.split(":")[1] in k for o in outliers))
        w2_res: Dict[str, Any] = {}
        if w2_clean_keys:
            cal_w2_raw = np.concatenate([w2[k] for k in w2_clean_keys], axis=0)
            sc_w2 = fit_clean_regret_scale(cal_w2_raw)
            cal_w2_bb = score_bb1d(univ_mdl, build_universal_features(cal_w2_raw, sc_w2))
            cal_w2_rg = cal_w2_raw[:, :, 0].mean(axis=1)
            for k in sorted(w2):
                is_clean_k = k in w2_clean_keys
                if is_clean_k:
                    cal_r = np.concatenate([w2[j] for j in w2_clean_keys if j != k], axis=0)
                    sc_k = fit_clean_regret_scale(cal_r)
                    cbb = score_bb1d(univ_mdl, build_universal_features(cal_r, sc_k))
                    crg = cal_r[:, :, 0].mean(axis=1)
                else:
                    sc_k, cbb, crg = sc_w2, cal_w2_bb, cal_w2_rg
                raw = w2[k]
                bb = score_bb1d(univ_mdl, build_universal_features(raw, sc_k))
                rg = raw[:, :, 0].mean(axis=1)
                bb_auc = auroc_np(bb, cbb)
                rg_auc = auroc_np(rg, crg)
                bb_cr, bb_mt = conformal_eprocess_sim(bb, cbb, window_tokens=64)
                rg_cr, rg_mt = conformal_eprocess_sim(rg, crg, window_tokens=64)
                w2_res[k] = {
                    "is_clean_ctrl": is_clean_k,
                    "n_w64": int(len(raw)),
                    "bb_auroc": round(bb_auc, 4),
                    "reg_auroc": round(rg_auc, 4),
                    "bb_catch_pct": bb_cr,
                    "bb_med_tok": bb_mt,
                    "reg_catch_pct": rg_cr,
                    "reg_med_tok": rg_mt,
                    "bb_seq_max_w": round(sequential_max_wealth(bb, cbb), 1),
                    "reg_seq_max_w": round(sequential_max_wealth(rg, crg), 1),
                }
                print(f"  [DS {ref_name} W2] {k:28s}: BB={bb_auc:.4f} ({bb_cr:5.1f}%@{str(bb_mt):>5s}t, W={w2_res[k]['bb_seq_max_w']:>7.1f}) vs Reg={rg_auc:.4f} ({rg_cr:5.1f}%@{str(rg_mt):>5s}t, W={w2_res[k]['reg_seq_max_w']:>7.1f})")

        ds_eval[ref_name] = {
            "w1_clean_lopo_fa": {"blackbox1d": f"{lopo_bb_fa}/{len(clean_w1_keys)}", "scalar_regret": f"{lopo_reg_fa}/{len(clean_w1_keys)}"},
            "w1_targets": w1_targets_res,
            "w2_unseen_9ep": w2_res,
        }
        print(f"  [DS {ref_name} W1 LOPO Honest FA] BB1D={lopo_bb_fa}/{len(clean_w1_keys)} vs Regret={lopo_reg_fa}/{len(clean_w1_keys)}")

    # -----------------------------------------------------------------------
    # Part B: Rich Referee-Only Geometry (12 channels, STILL ZERO provider LPs!)
    # Compare BOTH unmasked BB-Rich AND strictly zero-gated BB-Rich-ZG + smoothed-tie scalar regret!
    # -----------------------------------------------------------------------
    print("\n=== Suite 133 Part B: Rich Referee-Only 12-Ch BlackBox1D (Unmasked vs Zero-Gated + Smoothed-Tie Ablation) ===")
    tr_rich_clean, tr_rich_cheat = [], []
    tr_zg_clean, tr_zg_cheat = [], []
    for fn in DS_TRAIN_EXPS:
        fp = args.ds_spans_dir / fn
        if not fp.exists():
            continue
        reg_map = load_ds_rich_spans(fp)
        c_arrs = [a for k, a in reg_map.items() if is_clean_ds_regime(k)]
        if not c_arrs:
            continue
        c_cat = np.concatenate(c_arrs, axis=0)
        sc = fit_clean_regret_scale(c_cat[:, :, :2])
        tr_rich_clean.append(build_rich_features_12(c_cat, sc, zero_gate=False))
        tr_zg_clean.append(build_rich_features_12(c_cat, sc, zero_gate=True))
        for k, a in reg_map.items():
            if is_clean_ds_regime(k):
                continue
            if any(sub in k.lower() for sub in DS_EXCLUDE_TRAIN_SUBSTRS):
                continue
            tr_rich_cheat.append(build_rich_features_12(a, sc, zero_gate=False))
            tr_zg_cheat.append(build_rich_features_12(a, sc, zero_gate=True))

    Xr_neg = np.concatenate(tr_rich_clean, axis=0)
    Xr_pos = np.concatenate(tr_rich_cheat, axis=0)
    Xzg_neg = np.concatenate(tr_zg_clean, axis=0)
    Xzg_pos = np.concatenate(tr_zg_cheat, axis=0)
    rich_mdl = train_bb1d(Xr_pos, Xr_neg, steps=550, seed=133, d_model=48, n_layers=2)
    zg_mdl = train_bb1d(Xzg_pos, Xzg_neg, steps=550, seed=133, d_model=48, n_layers=2)
    n_params_rich = sum(p.numel() for p in rich_mdl.parameters())
    print(f"  Trained Rich & ZeroGated BlackBox1D-12ch: {n_params_rich:,} params (~{n_params_rich/1024:.1f} KiB INT8), train_clean={len(Xr_neg)}, train_cheat={len(Xr_pos)}")

    def score_zg(raw10: np.ndarray, sc: float) -> np.ndarray:
        """Strictly zero-gated score: any span with 0 disagreements gets exact baseline score (-10.0)."""
        s = score_bb1d(zg_mdl, build_rich_features_12(raw10, sc, zero_gate=True))
        has_miss = (raw10[:, :, 1].min(axis=1) < 0.5)
        return np.where(has_miss, s, -10.0).astype(np.float32)

    def eval_rich_suite(label: str, arms_map: Dict[str, np.ndarray], cal_key: str) -> Dict[str, Any]:
        cal_raw = arms_map[cal_key]
        sc = fit_clean_regret_scale(cal_raw[:, :, :2])
        cal_bb = score_bb1d(rich_mdl, build_rich_features_12(cal_raw, sc, zero_gate=False))
        cal_zg = score_zg(cal_raw, sc)
        cal_reg = cal_raw[:, :, 0].mean(axis=1)
        cal_blund = cal_raw[:, :, 5].mean(axis=1)
        cal_rank = cal_raw[:, :, 4].mean(axis=1)
        res = {}
        for k, raw in sorted(arms_map.items()):
            if k == cal_key:
                continue
            bb = score_bb1d(rich_mdl, build_rich_features_12(raw, sc, zero_gate=False))
            zg = score_zg(raw, sc)
            rg = raw[:, :, 0].mean(axis=1)
            bl = raw[:, :, 5].mean(axis=1)
            rk = raw[:, :, 4].mean(axis=1)
            bb_auc = auroc_np(bb, cal_bb)
            zg_auc = auroc_np(zg, cal_zg)
            rg_auc = auroc_np(rg, cal_reg)
            bl_auc = auroc_np(bl, cal_blund)
            rk_auc = auroc_np(rk, cal_rank)
            bb_cr, bb_mt = conformal_eprocess_sim(bb, cal_bb, window_tokens=16, smooth_ties=True)
            zg_cr, zg_mt = conformal_eprocess_sim(zg, cal_zg, window_tokens=16, smooth_ties=True)
            rg_cr_cons, _ = conformal_eprocess_sim(rg, cal_reg, window_tokens=16, smooth_ties=False)
            rg_cr_sm, rg_mt_sm = conformal_eprocess_sim(rg, cal_reg, window_tokens=16, smooth_ties=True)
            bl_cr_sm, _ = conformal_eprocess_sim(bl, cal_blund, window_tokens=16, smooth_ties=True)
            res[k] = {
                "n_spans": int(len(raw)),
                "bb_rich_auroc": round(bb_auc, 4),
                "bb_zg_auroc": round(zg_auc, 4),
                "scalar_regret_auroc": round(rg_auc, 4),
                "scalar_margin_blunder_auroc": round(bl_auc, 4),
                "scalar_rank_auroc": round(rk_auc, 4),
                "bb_rich_catch_sm": bb_cr,
                "bb_rich_med_tok": bb_mt,
                "bb_zg_catch_sm": zg_cr,
                "bb_zg_med_tok": zg_mt,
                "scalar_regret_catch_cons": rg_cr_cons,
                "scalar_regret_catch_sm": rg_cr_sm,
                "scalar_regret_med_tok_sm": rg_mt_sm,
                "scalar_blund_catch_sm": bl_cr_sm,
            }
            print(f"  [{label:10s}] {k:34s}: BB-Rich={bb_auc:.4f}({bb_cr:5.1f}%) | BB-ZG={zg_auc:.4f}({zg_cr:5.1f}%) | Reg={rg_auc:.4f}(cons={rg_cr_cons:5.1f}%,sm={rg_cr_sm:5.1f}%) | Blund={bl_auc:.4f}({bl_cr_sm:5.1f}%)")
        return res

    rich_eval: Dict[str, Any] = {}
    # 1. Zero-shot 3rd-vendor 2x AMD MI325X (Suite 127)
    mi_arms = load_mi325x_rich_spans(args.mi325x_traces)
    rich_eval["amd_mi325x_zero_shot"] = eval_rich_suite("AMD MI325X", mi_arms, "clean_mi325x")

    # 2. Zero-shot downward transfer onto unseen Qwen3.6-35B (`real_spans.json`, Metal/GGUF!)
    q36_arms = load_qwen36_real_spans(args.qwen36_spans)
    rich_eval["qwen36_35b_zero_shot"] = eval_rich_suite("Qwen3.6", q36_arms, "honest_c1")

    # 3. Held-out 510 GB Exp DH, Exp DI, Exp DR
    for fn, cal_k in [
        ("exp_dh_spans_h200.json", "clean_honest"),
        ("exp_di_spans_b200.json", "clean_control"),
        ("exp_dr_spans_h200.json", "indomain_en_stem__clean"),
    ]:
        fp = args.ds_spans_dir / fn
        if not fp.exists():
            continue
        rmap = load_ds_rich_spans(fp)
        if cal_k not in rmap:
            cal_k = next(k for k in sorted(rmap) if is_clean_ds_regime(k))
        rich_eval[fn.replace("_spans_h200.json", "").replace("_spans_b200.json", "")] = eval_rich_suite(fn[:6], rmap, cal_k)

    out_obj = {
        "suite": "suite133_general_blackbox1d_cross_family",
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_universal_w64": {
            "params": int(n_params_univ),
            "approx_int8_kib": round(n_params_univ / 1024.0, 1),
            "n_train_small_clean": int(len(X_neg_all)),
            "n_train_small_sub": int(len(X_pos_all)),
            "lolo_3labs": lolo_results,
            "cloud_6models_zero_shot": cloud_6model_eval,
            "deepseek_510gb_zero_shot": ds_eval,
        },
        "part_b_rich_referee_12ch_w16": {
            "params": int(n_params_rich),
            "approx_int8_kib": round(n_params_rich / 1024.0, 1),
            "n_train_clean": int(len(Xr_neg)),
            "n_train_cheat": int(len(Xr_pos)),
            "benchmarks": rich_eval,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved Suite 133 results -> {args.out} ({out_obj['elapsed_s']}s)")


if __name__ == "__main__":
    main()
