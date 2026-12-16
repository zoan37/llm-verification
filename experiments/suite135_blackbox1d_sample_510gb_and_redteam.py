#!/usr/bin/env python3
"""Suite 135: Zero-Shot 510 GB DeepSeek-V4.1 T=1.0 Transfer, Adaptive CE-Cancellation Red-Team & INT8 Export.

Trains a compact (~55 KiB INT8) zero-provider-logprob `BlackBox1D-Sample` Conv+Transformer STRICTLY
on 6 small/medium models (<=120B: Google Gemma-4-26B, OpenAI gpt-oss-20b/120b, Alibaba Qwen3.5/3.6/3.8)
using ONLY local clean vs local degraded substitutes + physics-derived sampler-cheat augmentations
(including explicit lossy+truncation CE-cancellation mixtures) — ZERO DeepSeek data and ZERO live
cloud endpoints in training!

Then evaluates the exported pure-NumPy INT8 `.npz` model across 3 strict benchmarks:
  Part A — Zero-Shot Small->Giant (<=120B -> 763B / 510.3 GB DeepSeek-V4.1) T=1.0 Transfer:
           exp_be (silent T0.90/0.80/0.60/1.15, top_p 0.95/0.85, top_k 40/10, steer, LoRA),
           exp_bn (unit-RMS steer), exp_bq (6 independent honest seeds + subtle steer/LoRA),
           and exp_ca (per-token RMS + Best-of-N N=64 cherry-picking), using ZERO provider logprobs!
  Part B — Live OpenRouter 6-Model T=1.0 Verification (clean untruncated FA + two-wrongs cancellation
           regimes: atlas-cloud, darkbloom, alibaba, venice/fp8, deepinfra).
  Part C — Adaptive Adversary Red-Team on real 510 GB `ref_top20` distributions:
           An adversary with quantized/noisy weights (sigma in {0.20, 0.35, 0.50}) grid-searches
           `(T, top_k, top_p)` to deliberately cancel `E[ce_dev] ~ 0` (blinding scalar `|ce_z|`),
           testing whether `BlackBox1D-Sample` still catches the exact CE-cancelled cheat!
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import defaultdict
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

LIVE_SAMPLE_SHOWCASE = {
    "google__gemma-4-26b-a4b-it": [
        ("coreweave__bf16", "clean_untruncated"),
        ("parasail__bf16", "clean_near"),
        ("akashml__fp4", "weight_fp4"),
        ("darkbloom", "weight_far"),
    ],
    "openai__gpt-oss-20b": [
        ("dekallm__bf16", "clean_untruncated"),
        ("groq", "trunc_topk10_topp09"),
        ("darkbloom__fp8", "sampler_junk_bug"),
    ],
    "openai__gpt-oss-120b": [
        ("akashml__bf16", "clean_untruncated"),
        ("coreweave__fp4", "clean_untruncated"),
        ("deepinfra__bf16", "weight_tail_25z"),
        ("digitalocean", "weight_tail_51z"),
    ],
    "qwen__qwen3.5-35b-a3b": [
        ("atlas-cloud__fp8", "weight_far_trunc"),
        ("darkbloom__fp4", "weight_far_trunc"),
    ],
    "qwen__qwen3.6-35b-a3b": [
        ("atlas-cloud__fp8", "weight_far_trunc"),
        ("darkbloom__fp4", "weight_far_trunc"),
    ],
    "qwen__qwen3.8-27b": [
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
    seed: int = 135,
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
# Data Loaders (Zero Provider Logprobs!)
# ---------------------------------------------------------------------------

def load_sample_windows(scores_dir: Path, model_dir: str, win_len: int = 64) -> Dict[str, np.ndarray]:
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


def parse_top20(step: Any) -> List[Tuple[int, float]]:
    if isinstance(step, dict):
        items = [(int(k), float(v)) for k, v in step.items()]
        items.sort(key=lambda x: -x[1])
        return items[:20]
    if isinstance(step, (list, tuple)):
        return [(int(it[0]), float(it[1])) for it in step[:20] if isinstance(it, (list, tuple)) and len(it) >= 2]
    return []


def referee_step_to_raw6(r_top: List[Tuple[int, float]], chosen_id: int, exact_ref_lp: Optional[float] = None) -> Tuple[float, float, float, float, float, float]:
    """Compute `[regret, ce_dev, var_lp, pit, tail_hit, tail_mass]` using ZERO provider logprobs."""
    tids = [t for t, _ in r_top]
    lps = np.array([lp for _, lp in r_top], dtype=np.float64)
    ps = np.exp(np.clip(lps, -30.0, 0.0))
    p_sum = float(ps.sum())
    if p_sum > 1.0:
        ps = ps / p_sum
        p_sum = 1.0
    tail_mass = max(0.0, 1.0 - p_sum)
    # Tail proxy log-prob (~1 nat below rank-20 cutoff)
    tail_lp = float(lps[-1]) - 1.0 if len(lps) else -10.0

    # Expected log-prob (-H) and variance of log-prob under referee
    exp_lp = float(np.sum(ps * lps)) + tail_mass * tail_lp
    exp_lp2 = float(np.sum(ps * (lps ** 2))) + tail_mass * (tail_lp ** 2)
    var_lp = max(0.0, exp_lp2 - exp_lp ** 2)

    # Locate chosen_id in referee top-20
    cum_above = 0.0
    found = False
    chosen_lp = exact_ref_lp if exact_ref_lp is not None else tail_lp
    p_chosen = tail_mass
    for idx, (tid, lp) in enumerate(r_top):
        if tid == chosen_id:
            chosen_lp = lp
            p_chosen = float(ps[idx])
            found = True
            break
        cum_above += float(ps[idx])

    top1_lp = float(lps[0])
    regret = max(0.0, top1_lp - chosen_lp)
    ce_dev = chosen_lp - exp_lp  # >0: more likely than expected (T<1/top_k); <0: surprising (quant/T>1)
    pit = min(1.0, max(0.0, cum_above + 0.5 * p_chosen))
    tail_hit = 0.0 if found else 1.0
    return (float(regret), float(ce_dev), float(var_lp), float(pit), float(tail_hit), float(tail_mass))


def load_ds_t1_windows(exp_path: Path, win_len: int = 64) -> Dict[str, np.ndarray]:
    """Load 510 GB DeepSeek T=1.0 span files by stitching consecutive 16-tok spans per prompt into W=64 windows."""
    d = json.loads(exp_path.read_text())
    reg = d.get("spans_by_regime") or d.get("regimes") or d
    out: Dict[str, np.ndarray] = {}
    for rname, spans in reg.items():
        if not isinstance(spans, list):
            continue
        by_pid: Dict[Any, List[Tuple[float, float, float, float, float, float]]] = defaultdict(list)
        for sp_i, sp in enumerate(spans):
            if not isinstance(sp, dict):
                continue
            pid = sp.get("prompt_idx", sp.get("prompt_id", sp_i // 4))
            steps = sp.get("steps") or []
            for st in steps:
                r_top = parse_top20(st.get("ref_top20") or st.get("ref_top"))
                cid = st.get("chosen_id")
                if cid is None:
                    cid = st.get("tid")
                if not r_top or cid is None:
                    continue
                rlp = st.get("ref_lp")
                by_pid[pid].append(referee_step_to_raw6(r_top, int(cid), float(rlp) if rlp is not None else None))
        wins = []
        for pid in sorted(by_pid.keys(), key=lambda x: str(x)):
            rows = by_pid[pid]
            if len(rows) < win_len:
                continue
            a = np.asarray(rows, dtype=np.float32)
            for st in range(0, len(a) - win_len + 1, win_len):
                wins.append(a[st:st + win_len])
        if wins:
            out[rname] = np.asarray(wins, dtype=np.float32)
    return out


# ---------------------------------------------------------------------------
# Features, Hardened Augmentations, Model & Pure-NumPy INT8 Export
# ---------------------------------------------------------------------------

def build_sample_features_8(raw6: np.ndarray) -> np.ndarray:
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
    N, W = ce.shape
    idx = np.arange(1, W + 1, dtype=np.float32)[None, :]
    cum_ce_z = np.clip(np.cumsum(ce_z, axis=1) / np.sqrt(idx) / 4.0, -4.0, 4.0)
    return np.stack([
        ce / 4.0,
        ce_z / 3.0,
        pit_dev * 2.0,
        pit_abs * 2.0,
        log_vl,
        th,
        tail_ex,
        cum_ce_z,
    ], axis=-1).astype(np.float32)


def make_hardened_sampler_cheats(clean_raw6: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Physics-derived synthetic T=1.0 sampler cheats from clean windows (ZERO live cloud / DeepSeek data!):
      1. Pure truncation / T<1 (top_k / top_p / low-T)
      2. Rare impossible-token junk bug (Darkbloom-like)
      3. High-temperature drift (T>1)
      4. Explicit CE-cancellation compound cheat (lossy mid-rank surprise + truncated tails so mean(ce_dev) ~ 0!)
    """
    n = len(clean_raw6)
    # 1. Pure truncation / T<1
    t_arr = clean_raw6.copy()
    cut = rng.uniform(0.35, 1.5, size=(n, 1)).astype(np.float32)
    mask_tail = (t_arr[:, :, 1] < -cut) | (t_arr[:, :, 4] > 0.5)
    t_arr[:, :, 1] = np.where(mask_tail, rng.uniform(0.0, 0.35, size=t_arr[:, :, 1].shape), t_arr[:, :, 1] + rng.uniform(0.02, 0.14, size=(n, 1)))
    t_arr[:, :, 3] = np.clip(t_arr[:, :, 3] - rng.uniform(0.015, 0.08, size=(n, 1)), 0.0, 1.0)
    t_arr[:, :, 4] = 0.0

    # 2. Rare junk spikes
    j_arr = clean_raw6.copy()
    for i in range(n):
        k_spikes = int(rng.integers(1, 4))
        pos = rng.choice(j_arr.shape[1], size=k_spikes, replace=False)
        for p in pos:
            j_arr[i, p, 1] = -float(rng.uniform(4.0, 10.0))
            j_arr[i, p, 3] = float(rng.uniform(0.92, 1.0))
            j_arr[i, p, 4] = 1.0

    # 3. Over-temperature / logit drift
    h_arr = clean_raw6.copy()
    shift = rng.uniform(0.12, 0.38, size=(n, 1)).astype(np.float32)
    h_arr[:, :, 1] -= shift * np.sqrt(h_arr[:, :, 2] + 0.1)
    h_arr[:, :, 3] = np.clip(h_arr[:, :, 3] + rng.uniform(0.02, 0.08, size=(n, 1)), 0.0, 1.0)

    # 4. Explicit CE-cancellation compound cheat (lossy mid-rank jitter + tail truncation -> mean ce_dev ~ 0!)
    c_arr = clean_raw6.copy()
    c_arr[:, :, 4] = 0.0  # tail truncated
    # Inflate per-token ce_dev variance (mid-rank mistakes) while re-centering mean to ~0!
    jitter = rng.normal(0.0, 0.55, size=c_arr[:, :, 1].shape).astype(np.float32)
    c_arr[:, :, 1] = np.where(c_arr[:, :, 1] < -1.8, rng.uniform(-0.4, 0.3, size=c_arr[:, :, 1].shape), c_arr[:, :, 1] + jitter)
    c_arr[:, :, 1] -= (c_arr[:, :, 1].mean(axis=1, keepdims=True) - clean_raw6[:, :, 1].mean(axis=1, keepdims=True))
    # Distort PIT dispersion toward center/edges
    c_arr[:, :, 3] = np.clip(0.5 + (c_arr[:, :, 3] - 0.5) * rng.uniform(0.55, 0.85, size=(n, 1)) + rng.normal(0.0, 0.08, size=c_arr[:, :, 3].shape), 0.0, 1.0)

    return np.concatenate([t_arr, j_arr, h_arr, c_arr], axis=0).astype(np.float32)


def scalar_sample_scores(raw6: np.ndarray, cal_raw6: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    def _ex(a: np.ndarray) -> Dict[str, np.ndarray]:
        reg = a[:, :, 0].mean(axis=1)
        ce = a[:, :, 1]
        vl = np.clip(a[:, :, 2], 0.0, 25.0)
        pit = a[:, :, 3]
        th = a[:, :, 4]
        tm = a[:, :, 5]
        ce_z = ce.sum(axis=1) / np.sqrt(np.maximum(vl.sum(axis=1), 1.0))
        pit_m = pit.mean(axis=1) - 0.5
        tail_z = (th - tm).sum(axis=1) / np.sqrt(np.maximum((tm * (1.0 - tm)).sum(axis=1), 0.05))
        return {"mean_regret": reg, "abs_ce_z": np.abs(ce_z), "abs_pit": np.abs(pit_m), "ce_s": ce_z, "pit_s": pit_m, "tail_s": tail_z}

    c, t = _ex(cal_raw6), _ex(raw6)

    def _rz(tv: np.ndarray, cv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        med = float(np.median(cv))
        mad = float(np.median(np.abs(cv - med))) * 1.4826
        sd = max(mad, float(np.std(cv)), 1e-4)
        return np.abs(tv - med) / sd, np.abs(cv - med) / sd

    tz1, cz1 = _rz(t["ce_s"], c["ce_s"])
    tz2, cz2 = _rz(t["pit_s"], c["pit_s"])
    tz3, cz3 = _rz(t["tail_s"], c["tail_s"])
    return {
        "mean_regret": (t["mean_regret"], c["mean_regret"]),
        "abs_ce_z": (t["abs_ce_z"], c["abs_ce_z"]),
        "abs_pit": (t["abs_pit"], c["abs_pit"]),
        "max_z_combo": (np.maximum(np.maximum(tz1, tz2), tz3), np.maximum(np.maximum(cz1, cz2), cz3)),
    }


class BlackBox1DSampleTx(nn.Module):
    def __init__(self, c_in: int = 8, d_model: int = 48, n_heads: int = 4, n_layers: int = 2, max_len: int = 64):
        super().__init__()
        self.c_in = c_in
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_len = max_len
        self.proj = nn.Linear(c_in, d_model)
        self.dwconv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dwconv7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.mix = nn.Linear(d_model * 3, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(d_model),
                "qkv": nn.Linear(d_model, d_model * 3),
                "out": nn.Linear(d_model, d_model),
                "ln2": nn.LayerNorm(d_model),
                "fc1": nn.Linear(d_model, d_model * 2),
                "fc2": nn.Linear(d_model * 2, d_model),
            })
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head1 = nn.Linear(d_model * 3, d_model)
        self.head2 = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h0 = self.proj(x)
        ht = h0.transpose(1, 2)
        h3 = self.dwconv3(ht).transpose(1, 2)
        h7 = self.dwconv7(ht).transpose(1, 2)
        h = self.mix(torch.cat([h0, h3, h7], dim=-1)) + self.pos[:, :T, :]
        hd = self.d_model // self.n_heads
        scale = 1.0 / math.sqrt(hd)
        for blk in self.blocks:
            u = blk["ln1"](h)
            qkv = blk["qkv"](u).view(B, T, 3, self.n_heads, hd)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            att = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
            ctx = (att @ v).transpose(1, 2).contiguous().view(B, T, self.d_model)
            h = h + blk["out"](ctx)
            h = h + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](h))))
        h = self.norm(h)
        h_mean = h.mean(dim=1)
        h_rms = torch.sqrt(torch.clamp((h * h).mean(dim=1), min=1e-6))
        h_max = h.max(dim=1).values
        return self.head2(F.gelu(self.head1(torch.cat([h_mean, h_rms, h_max], dim=-1)))).squeeze(-1)


def export_int8_npz(mdl: BlackBox1DSampleTx, out_path: Path) -> int:
    pack: Dict[str, np.ndarray] = {
        "__meta__": np.array([mdl.c_in, mdl.d_model, mdl.n_heads, mdl.n_layers, mdl.max_len], dtype=np.int32),
    }
    for k, v in mdl.state_dict().items():
        arr = v.detach().cpu().numpy().astype(np.float32)
        if arr.ndim >= 2 and arr.size >= 64 and not k.endswith("bias") and "pos" not in k:
            # Per-output-channel symmetric INT8
            flat = arr.reshape(arr.shape[0], -1)
            sc = np.maximum(np.max(np.abs(flat), axis=1), 1e-8) / 127.0
            q = np.clip(np.round(flat / sc[:, None]), -127, 127).astype(np.int8).reshape(arr.shape)
            pack[k + ".q"] = q
            pack[k + ".s"] = sc.astype(np.float16)
        else:
            pack[k] = arr.astype(np.float16) if arr.size >= 32 else arr
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **pack)
    return int(out_path.stat().st_size)


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _gelu_fast_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _ln_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def _dwconv1d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Depthwise 1D conv: x `(B, T, D)`, w `(D, 1, K)`, b `(D,)`."""
    B, T, D = x.shape
    K = w.shape[2]
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    out = np.zeros_like(x)
    wk = w[:, 0, :]  # (D, K)
    for j in range(K):
        out += xp[:, j:j + T, :] * wk[None, None, :, j]
    return out + b[None, None, :]


class PureNumpyBlackBox1DSample:
    def __init__(self, npz_path: Path):
        z = np.load(npz_path)
        meta = z["__meta__"]
        self.c_in, self.d_model, self.n_heads, self.n_layers, self.max_len = [int(v) for v in meta]
        self.w: Dict[str, np.ndarray] = {}
        keys = list(z.files)
        for k in keys:
            if k == "__meta__" or k.endswith(".s"):
                continue
            if k.endswith(".q"):
                base = k[:-2]
                q = z[k].astype(np.float32)
                s = z[base + ".s"].astype(np.float32)
                shape = (-1,) + (1,) * (q.ndim - 1)
                self.w[base] = q * s.reshape(shape)
            else:
                self.w[k] = z[k].astype(np.float32)

    def score_features(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros((0,), dtype=np.float32)
        x = np.asarray(x, dtype=np.float32)
        B, T, _ = x.shape
        D, H = self.d_model, self.n_heads
        hd = D // H
        scale = 1.0 / math.sqrt(hd)

        h0 = x @ self.w["proj.weight"].T + self.w["proj.bias"]
        h3 = _dwconv1d_np(h0, self.w["dwconv3.weight"], self.w["dwconv3.bias"])
        h7 = _dwconv1d_np(h0, self.w["dwconv7.weight"], self.w["dwconv7.bias"])
        h = np.concatenate([h0, h3, h7], axis=-1) @ self.w["mix.weight"].T + self.w["mix.bias"]
        h = h + self.w["pos"][:, :T, :]

        for li in range(self.n_layers):
            p = f"blocks.{li}."
            u = _ln_np(h, self.w[p + "ln1.weight"], self.w[p + "ln1.bias"])
            qkv = (u @ self.w[p + "qkv.weight"].T + self.w[p + "qkv.bias"]).reshape(B, T, 3, H, hd)
            q = np.transpose(qkv[:, :, 0], (0, 2, 1, 3))
            k = np.transpose(qkv[:, :, 1], (0, 2, 1, 3))
            v = np.transpose(qkv[:, :, 2], (0, 2, 1, 3))
            logits = np.matmul(q, np.transpose(k, (0, 1, 3, 2))) * scale
            logits -= logits.max(axis=-1, keepdims=True)
            att = np.exp(logits)
            att /= att.sum(axis=-1, keepdims=True)
            ctx = np.transpose(np.matmul(att, v), (0, 2, 1, 3)).reshape(B, T, D)
            h = h + (ctx @ self.w[p + "out.weight"].T + self.w[p + "out.bias"])
            u2 = _ln_np(h, self.w[p + "ln2.weight"], self.w[p + "ln2.bias"])
            ff = _gelu_fast_np(u2 @ self.w[p + "fc1.weight"].T + self.w[p + "fc1.bias"])
            h = h + (ff @ self.w[p + "fc2.weight"].T + self.w[p + "fc2.bias"])

        h = _ln_np(h, self.w["norm.weight"], self.w["norm.bias"])
        h_mean = h.mean(axis=1)
        h_rms = np.sqrt(np.maximum((h * h).mean(axis=1), 1e-6))
        h_max = h.max(axis=1)
        feat = np.concatenate([h_mean, h_rms, h_max], axis=-1)
        z1 = _gelu_fast_np(feat @ self.w["head1.weight"].T + self.w["head1.bias"])
        return (z1 @ self.w["head2.weight"].T + self.w["head2.bias"]).squeeze(-1).astype(np.float32)


def train_sample_model(X_pos: np.ndarray, X_neg: np.ndarray, steps: int = 600, batch_size: int = 128, lr: float = 1.5e-3, seed: int = 135) -> BlackBox1DSampleTx:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mdl = BlackBox1DSampleTx(c_in=8, d_model=48, n_heads=4, n_layers=2, max_len=64)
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
        loss = F.binary_cross_entropy_with_logits(mdl(torch.from_numpy(xb)), torch.from_numpy(yb))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        sched.step()
    mdl.eval()
    return mdl


# ---------------------------------------------------------------------------
# Part C: Adaptive CE-Cancellation Adversary on Real 510 GB `ref_top20` Steps
# ---------------------------------------------------------------------------

def run_adaptive_adversary(
    exp_be_path: Path,
    np_mdl: PureNumpyBlackBox1DSample,
    cal_raw6: np.ndarray,
    seed: int = 135,
) -> Dict[str, Any]:
    """Simulate a quantized/noisy provider (logit noise sigma in {0.20, 0.35, 0.50}) that deliberately
    grid-searches `(T, top_k)` to cancel `E[ce_dev] ~ 0` on real 510 GB DeepSeek-V4.1 `ref_top20` steps!
    """
    d = json.loads(exp_be_path.read_text())
    reg = d.get("spans_by_regime") or d
    honest_spans = reg["honest_T1.0"]
    steps_top20: List[List[Tuple[int, float]]] = []
    for sp in honest_spans:
        for st in sp.get("steps") or []:
            rt = parse_top20(st.get("ref_top20") or st.get("ref_top"))
            if len(rt) >= 20:
                steps_top20.append(rt)

    rng = np.random.default_rng(seed)
    # Build clean reference sample from the exact same ref_top20 steps (T=1.0 exact draw)
    def _sample_windows(sigma: float, temp: float, top_k: int, n_wins: int = 120) -> np.ndarray:
        wins = []
        for _ in range(n_wins):
            idxs = rng.integers(0, len(steps_top20), size=64)
            rows = []
            for idx in idxs:
                rt = steps_top20[int(idx)]
                lps = np.array([lp for _, lp in rt], dtype=np.float64)
                # Perturb provider logits with realistic quantization noise + adaptive (T, top_k)
                q_lps = lps + (rng.normal(0.0, sigma, size=len(lps)) if sigma > 0 else 0.0)
                if top_k < len(q_lps):
                    order = np.argsort(-q_lps)
                    keep = order[:top_k]
                    q_lps_k = q_lps[keep] / temp
                    q_lps_k -= q_lps_k.max()
                    p_prov = np.exp(q_lps_k)
                    p_prov /= p_prov.sum()
                    pick = int(keep[int(rng.choice(len(keep), p=p_prov))])
                else:
                    q_lps_t = q_lps / temp
                    q_lps_t -= q_lps_t.max()
                    p_prov = np.exp(q_lps_t)
                    p_prov /= p_prov.sum()
                    pick = int(rng.choice(len(lps), p=p_prov))
                chosen_id = rt[pick][0]
                rows.append(referee_step_to_raw6(rt, chosen_id))
            wins.append(rows)
        return np.asarray(wins, dtype=np.float32)

    # Calibrate on exact T=1.0 honest draws from the same top-20 pool so calibration is apples-to-apples
    clean_sim = _sample_windows(sigma=0.0, temp=1.0, top_k=20, n_wins=200)
    cal_bb = np_mdl.score_features(build_sample_features_8(clean_sim))

    results: Dict[str, Any] = {}
    for sigma in (0.20, 0.35, 0.50):
        # 1. Unmitigated noisy provider (T=1.0, top_k=20)
        raw_unmit = _sample_windows(sigma=sigma, temp=1.0, top_k=20, n_wins=120)
        # 2. Adaptive adversary grid search over (T, top_k) to minimize |mean(ce_dev)|!
        best_cfg = (1.0, 20)
        best_abs_ce = 1e9
        best_raw = raw_unmit
        for T_cand in (0.70, 0.78, 0.85, 0.90, 0.95, 1.00):
            for k_cand in (4, 6, 8, 12, 16, 20):
                cand = _sample_windows(sigma=sigma, temp=T_cand, top_k=k_cand, n_wins=60)
                m_ce = abs(float(cand[:, :, 1].mean()))
                if m_ce < best_abs_ce:
                    best_abs_ce = m_ce
                    best_cfg = (T_cand, k_cand)
        best_raw = _sample_windows(sigma=sigma, temp=best_cfg[0], top_k=best_cfg[1], n_wins=120)

        arm_out = {}
        for mode_label, raw_arr in [("unmitigated", raw_unmit), ("adaptive_ce_cancelled", best_raw)]:
            bb_t = np_mdl.score_features(build_sample_features_8(raw_arr))
            bb_auc = auroc_np(bb_t, cal_bb)
            bb_cr, bb_mt = conformal_eprocess_sim(bb_t, cal_bb, window_tokens=64)
            sc = scalar_sample_scores(raw_arr, clean_sim)
            cez_auc = auroc_np(sc["abs_ce_z"][0], sc["abs_ce_z"][1])
            cez_cr, _ = conformal_eprocess_sim(sc["abs_ce_z"][0], sc["abs_ce_z"][1], window_tokens=64)
            cmb_auc = auroc_np(sc["max_z_combo"][0], sc["max_z_combo"][1])
            cmb_cr, _ = conformal_eprocess_sim(sc["max_z_combo"][0], sc["max_z_combo"][1], window_tokens=64)
            reg_auc = auroc_np(sc["mean_regret"][0], sc["mean_regret"][1])
            arm_out[mode_label] = {
                "mean_ce_dev": round(float(raw_arr[:, :, 1].mean()), 4),
                "bb_sample_auroc": round(bb_auc, 4),
                "bb_sample_catch": bb_cr,
                "bb_sample_med_tok": bb_mt,
                "abs_ce_z_auroc": round(cez_auc, 4),
                "abs_ce_z_catch": cez_cr,
                "max_z_combo_auroc": round(cmb_auc, 4),
                "max_z_combo_catch": cmb_cr,
                "mean_regret_auroc": round(reg_auc, 4),
            }
            print(
                f"  [Adaptive sigma={sigma:.2f} {mode_label:21s} (T={best_cfg[0] if mode_label!='unmitigated' else 1.0:.2f},k={best_cfg[1] if mode_label!='unmitigated' else 20:2d})]: "
                f"mean_ce={arm_out[mode_label]['mean_ce_dev']:+.4f} | "
                f"BB={bb_auc:.4f}({bb_cr:5.1f}%) | |ce_z|={cez_auc:.4f}({cez_cr:5.1f}%) | ComboZ={cmb_auc:.4f}({cmb_cr:5.1f}%)"
            )
        results[f"sigma_{sigma:.2f}"] = {"best_adaptive_cfg": {"temp": best_cfg[0], "top_k": best_cfg[1]}, **arm_out}
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 135: Zero-Shot 510GB T=1.0 Transfer, Adaptive Red-Team & INT8 Export")
    ap.add_argument("--scores-dir", type=Path, default=Path("data/scores"))
    ap.add_argument("--ds-spans-dir", type=Path, required=True)
    ap.add_argument("--export-npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "suite135_blackbox1d_sample_510gb_and_redteam.json")
    args = ap.parse_args()

    t0 = time.time()
    print("=== Suite 135: Training Hardened BlackBox1D-Sample STRICTLY on 6 Small/Medium Models (<=120B, ZERO DeepSeek!) ===")
    samp_data: Dict[str, Dict[str, np.ndarray]] = {}
    clean_local: Dict[str, np.ndarray] = {}
    sub_local: Dict[str, np.ndarray] = {}
    for _, mdir in SMALL_MODELS:
        m_eps = load_sample_windows(args.scores_dir, mdir, win_len=64)
        samp_data[mdir] = m_eps
        c_list = [w for tag, w in m_eps.items() if tag.startswith("local__") and "substitute" not in tag and "strata" not in tag]
        s_list = [w for tag, w in m_eps.items() if "substitute" in tag]
        clean_local[mdir] = np.concatenate(c_list, axis=0)
        sub_local[mdir] = np.concatenate(s_list, axis=0)

    neg_all = np.concatenate([clean_local[m] for _, m in SMALL_MODELS], axis=0)
    sub_all = np.concatenate([sub_local[m] for _, m in SMALL_MODELS], axis=0)
    syn_all = make_hardened_sampler_cheats(neg_all, np.random.default_rng(135))
    pos_all = np.concatenate([sub_all, syn_all], axis=0)

    torch_mdl = train_sample_model(build_sample_features_8(pos_all), build_sample_features_8(neg_all), steps=600, seed=135)
    n_params = sum(p.numel() for p in torch_mdl.parameters())
    npz_bytes = export_int8_npz(torch_mdl, args.export_npz)
    np_mdl = PureNumpyBlackBox1DSample(args.export_npz)

    # Verify exact FP32 PyTorch <-> Pure-NumPy INT8 numerical parity!
    probe_x = build_sample_features_8(neg_all[:256])
    with torch.no_grad():
        pt_s = torch_mdl(torch.from_numpy(probe_x)).cpu().numpy()
    t_inf0 = time.perf_counter()
    np_s = np_mdl.score_features(probe_x)
    ms_per_win = (time.perf_counter() - t_inf0) * 1000.0 / len(probe_x)
    mean_diff = float(np.mean(np.abs(pt_s - np_s)))
    max_diff = float(np.max(np.abs(pt_s - np_s)))
    print(f"  Exported INT8 `.npz`: {n_params:,} params, {npz_bytes/1024:.2f} KiB, {ms_per_win:.3f} ms/64-tok-win CPU")
    print(f"  FP32<->INT8 Pure-NumPy parity: mean |Δlogit| = {mean_diff:.5f}, max |Δlogit| = {max_diff:.5f}")

    # Part A: Zero-Shot Transfer onto 510.3 GB DeepSeek-V4.1 T=1.0!
    print("\n=== Part A: ZERO-SHOT Small->Giant (<=120B -> 763B / 510 GB DeepSeek-V4.1 T=1.0, ZERO Provider Logprobs!) ===")
    ds_t1_res: Dict[str, Any] = {}
    for fn, cal_k in [
        ("exp_be_t1_spans_b200.json", "honest_T1.0"),
        ("exp_bn_t1_steer_spans_b200.json", "honest_T1.0"),
        ("exp_bq_t1_null_subtle_spans_b200.json", "honest_T1.0_seed1"),
        ("exp_ca_matched_t1_spans_b200.json", "partA_honest_T1.0"),
    ]:
        fp = args.ds_spans_dir / fn
        if not fp.exists():
            continue
        rmap = load_ds_t1_windows(fp, win_len=64)
        if cal_k not in rmap:
            continue
        cal_r = rmap[cal_k]
        cal_bb = np_mdl.score_features(build_sample_features_8(cal_r))
        exp_key = fn.replace("_spans_b200.json", "")
        ds_t1_res[exp_key] = {}
        print(f"  -- {exp_key} (cal={cal_k}, n_cal={len(cal_r)} w64) --")
        for rname, raw in sorted(rmap.items()):
            if rname == cal_k:
                continue
            bb_t = np_mdl.score_features(build_sample_features_8(raw))
            bb_auc = auroc_np(bb_t, cal_bb)
            bb_cr, bb_mt = conformal_eprocess_sim(bb_t, cal_bb, window_tokens=64)
            sc = scalar_sample_scores(raw, cal_r)
            sc_aucs = {k: round(auroc_np(tv, cv), 4) for k, (tv, cv) in sc.items()}
            cez_cr, _ = conformal_eprocess_sim(sc["abs_ce_z"][0], sc["abs_ce_z"][1], window_tokens=64)
            cmb_cr, _ = conformal_eprocess_sim(sc["max_z_combo"][0], sc["max_z_combo"][1], window_tokens=64)
            reg_cr, _ = conformal_eprocess_sim(sc["mean_regret"][0], sc["mean_regret"][1], window_tokens=64)
            ds_t1_res[exp_key][rname] = {
                "n_w64": int(len(raw)),
                "bb_sample_auroc": round(bb_auc, 4),
                "bb_sample_catch": bb_cr,
                "bb_sample_med_tok": bb_mt,
                "mean_regret_auroc": sc_aucs["mean_regret"],
                "mean_regret_catch": reg_cr,
                "abs_ce_z_auroc": sc_aucs["abs_ce_z"],
                "abs_ce_z_catch": cez_cr,
                "max_z_combo_auroc": sc_aucs["max_z_combo"],
                "max_z_combo_catch": cmb_cr,
            }
            print(
                f"    {rname:32s} (n={len(raw):3d}): BB={bb_auc:.4f}({bb_cr:5.1f}%@{str(bb_mt):>4s}t) | "
                f"Reg={sc_aucs['mean_regret']:.4f}({reg_cr:5.1f}%) | |ce_z|={sc_aucs['abs_ce_z']:.4f}({cez_cr:5.1f}%) | "
                f"ComboZ={sc_aucs['max_z_combo']:.4f}({cmb_cr:5.1f}%)"
            )

    # Part B: Re-verify Live OpenRouter 6-Model Showcase with Pure-NumPy INT8 model
    print("\n=== Part B: Pure-NumPy INT8 Hardened BlackBox1D-Sample on Live OpenRouter T=1.0 Showcase ===")
    live_res: Dict[str, Any] = {}
    for _, mdir in SMALL_MODELS:
        cal_r = clean_local[mdir]
        cal_bb = np_mdl.score_features(build_sample_features_8(cal_r))
        live_res[mdir] = {}
        for tag, rkind in LIVE_SAMPLE_SHOWCASE[mdir]:
            if tag not in samp_data[mdir]:
                continue
            raw = samp_data[mdir][tag]
            bb_t = np_mdl.score_features(build_sample_features_8(raw))
            bb_auc = auroc_np(bb_t, cal_bb)
            bb_cr, bb_mt = conformal_eprocess_sim(bb_t, cal_bb, window_tokens=64)
            sc = scalar_sample_scores(raw, cal_r)
            cmb_auc = auroc_np(sc["max_z_combo"][0], sc["max_z_combo"][1])
            cmb_cr, _ = conformal_eprocess_sim(sc["max_z_combo"][0], sc["max_z_combo"][1], window_tokens=64)
            live_res[mdir][tag] = {
                "regime": rkind,
                "bb_int8_auroc": round(bb_auc, 4),
                "bb_int8_catch": bb_cr,
                "bb_int8_med_tok": bb_mt,
                "combo_z_auroc": round(cmb_auc, 4),
                "combo_z_catch": cmb_cr,
            }
            print(f"  [{mdir.split('__')[1]:16s}] {tag:18s} ({rkind:18s}): BB-INT8={bb_auc:.4f}({bb_cr:5.1f}%) vs ComboZ={cmb_auc:.4f}({cmb_cr:5.1f}%)")

    # Part C: Adaptive CE-Cancellation Adversary on Real 510 GB `ref_top20` Distributions
    print("\n=== Part C: Adaptive CE-Cancellation Adversary on Real 510 GB DeepSeek-V4.1 Distributions ===")
    exp_be_fp = args.ds_spans_dir / "exp_be_t1_spans_b200.json"
    cal_be = load_ds_t1_windows(exp_be_fp, win_len=64)["honest_T1.0"]
    adapt_res = run_adaptive_adversary(exp_be_fp, np_mdl, cal_be, seed=135)

    out_obj = {
        "suite": "suite135_blackbox1d_sample_510gb_and_redteam",
        "elapsed_s": round(time.time() - t0, 1),
        "exported_int8_model": {
            "params": int(n_params),
            "bytes": int(npz_bytes),
            "kib": round(npz_bytes / 1024.0, 2),
            "cpu_ms_per_64tok_window": round(ms_per_win, 3),
            "fp32_int8_mean_abs_diff": round(mean_diff, 5),
            "fp32_int8_max_abs_diff": round(max_diff, 5),
        },
        "part_a_deepseek_510gb_t1_zero_shot": ds_t1_res,
        "part_b_live_openrouter_int8_showcase": live_res,
        "part_c_adaptive_ce_cancellation_redteam": adapt_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved Suite 135 results -> {args.out} ({out_obj['elapsed_s']}s)")


if __name__ == "__main__":
    main()
