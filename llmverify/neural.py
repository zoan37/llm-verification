"""Zero-PyTorch Pure-NumPy 100% Pre-LN Transformer Neural Verifier (`UniversalScaleTx`)
wrapped inside an Exact Envelope Conformal & 3-Way Vovk-Wang E-Process.

Ships the compact float16 weights (`llmverify/weights/universal_scale_tx_fp16.npz`, ~1.52 MB)
trained across 5 frontier architectures and all 4 GPU ecosystems (Apple Metal, NVIDIA CUDA,
AMD ROCm, AMD Vulkan) in Suite 63 — requiring ONLY `numpy` at runtime (~0.6-1.5 ms CPU/span).

Key mathematical guarantees:
  1. Vocab-agnostic (zero token IDs, zero scalar regret/wgap shortcut inputs): reads the full
     16 x 20 paired (worker_top20, referee_top20) logprob-difference tensor.
  2. Per-SKU `asinh(disc / s_cal)` scaling + intra-span shape channels: prevents noise-scale
     saturation across 4x-12x louder architectures & cross-vendor GPU pairs.
  3. Hard Zero-Diff Monotonicity Gate:
       score(X) = softplus(logit) * clamp(rms_diff / eps_zero, 0, 1)^2
     Guarantees score(X) == 0.0 and conformal_score(X) == 0.0 whenever diff == 0.0 (bit-exact
     workers can NEVER false-alarm regardless of calibration noise!).
  4. Exact Envelope Conformal E-Process:
       s_env(X) = min_{r in H_allowed} s_conf(X; cal_r)
     Provably preserves E[s_env(X) | honest regime r*] <= 0.50 for EVERY individual allowed
     honest regime, combined with scalar (regret, wgap) via exact 3-way Vovk-Wang averaging:
       W_total = (W_regret + W_wgap + W_neural) / 3.0.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import unquote

import numpy as np

from .metrics import RefStep
from .sampling import COMMIT_K
from .stats import EProcess, MultiPowerConformalEProcess

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "universal_scale_tx_fp16.npz"
DEFAULT_AXIAL2D_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "axial_2d_scale_tx_fp16.npz"
DEFAULT_AXIAL2D_V3_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "axial_2d_v3_scale_tx_int8.npz"
DEFAULT_BLIND_ROUTER_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "blind_splice_router_tx_fp16.npz"
DEFAULT_ACTION_RISK_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "action_risk_tx_fp16.npz"
DEFAULT_SLEEPER_STEP_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "sleeper_step_2d_tx_fp16.npz"
DEFAULT_BLACKBOX_SAMPLE_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "blackbox_1d_sample_tx_int8.npz"
DEFAULT_SCALE_FLOORS = np.array([0.05, 0.05, 0.005, 0.05], dtype=np.float32)
DEFAULT_EPS_ZERO = 0.002
DEFAULT_TAU_CONF = 0.62
SPAN_LEN = 16


def _load_weight_dict(raw) -> Dict[str, np.ndarray]:
    """Load `fp16` or per-channel symmetric `int8` (`_qscale__<k>`) weights transparently to `float32` (Suite 92A)."""
    out: Dict[str, np.ndarray] = {}
    for k in raw.files:
        if k.startswith("_"):
            continue
        arr = raw[k]
        sk = f"_qscale__{k}"
        if sk in raw.files:
            sc = raw[sk].astype(np.float32)
            while sc.ndim < arr.ndim:
                sc = sc[..., None]
            out[k] = arr.astype(np.float32) * sc
        else:
            out[k] = arr.astype(np.float32)
    return out


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _gelu_exact(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit matching PyTorch `nn.GELU(approximate='none')`."""
    # Vectorized erf via high-accuracy Abramowitz & Stegun 7.1.26 (max error < 1.5e-7, zero scipy dep!)
    z = x / math.sqrt(2.0)
    sign = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf_z = sign * (1.0 - poly * np.exp(-az * az))
    return 0.5 * x * (1.0 + erf_z)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))


def extract_span_raw120_and_mask(
    worker_tops: Sequence[Sequence[Tuple[int, float]]],
    ref_steps: Sequence[RefStep],
    *,
    span_len: int = SPAN_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a vocab-agnostic `(span_len, 120)` float32 tensor and explicit `(span_len, 20)` boolean
    `valid_mask` (True iff `k < len(worker_tops[t])`) from paired worker & referee top-K steps.

    Real logprobs are clamped to `>= -19.999` (`>= -1.9999` after `/10`), strictly separating real
    clamped tail tokens (including `-20.0` or `-9999.0` provider sentinels) from absent rank slots
    (`k >= len(w_top)`), which emit `-2.0` (`-20.0 / 10.0`).
    """
    n_use = min(len(worker_tops), len(ref_steps), span_len)
    feats = np.zeros((span_len, COMMIT_K * 6), dtype=np.float32)
    valid_mask = np.zeros((span_len, COMMIT_K), dtype=bool)
    # Initialize ALL cells with the canonical absent sentinel (-2.0 for w_lp/r_lp, 0.0 for diffs)
    # so trailing padded steps (t >= n_use on <16-token spans) match absent K<20 slots identically.
    feats.reshape(span_len, COMMIT_K, 6)[:, :, 0] = -2.0
    feats.reshape(span_len, COMMIT_K, 6)[:, :, 1] = -2.0
    for t in range(n_use):
        w_top = worker_tops[t]
        r_top = ref_steps[t].top
        r_map: Dict[int, Tuple[int, float]] = {}
        for rank, (tid, lp) in enumerate(r_top):
            flp = float(lp)
            if not math.isfinite(flp):
                raise ValueError(f"Non-finite referee logprob {flp!r} at step {t}, rank {rank}")
            r_map[int(tid)] = (rank, flp)
        r_floor = float(r_top[-1][1]) - 0.5 if r_top else -19.999
        row = feats[t]
        for k in range(COMMIT_K):
            if k < len(w_top):
                valid_mask[t, k] = True
                w_raw = float(w_top[k][1])
                if not math.isfinite(w_raw):
                    raise ValueError(f"Non-finite worker logprob {w_raw!r} at step {t}, rank {k}")
                tid, w_lp = int(w_top[k][0]), max(-19.999, w_raw)
                if tid in r_map:
                    r_rank, r_lp = r_map[tid]
                    r_lp = max(-19.999, r_lp)
                else:
                    r_rank, r_lp = 50, max(-19.999, r_floor)
                diff = w_lp - r_lp
                adiff = abs(diff)
                pw_diff = math.exp(r_lp) * diff
                r_shift = (r_rank - k) / 20.0
            else:
                w_lp, r_lp, diff, adiff, pw_diff, r_shift = -20.0, -20.0, 0.0, 0.0, 0.0, 0.0
            off = k * 6
            row[off + 0] = w_lp / 10.0
            row[off + 1] = r_lp / 10.0
            row[off + 2] = diff
            row[off + 3] = adiff
            row[off + 4] = pw_diff
            row[off + 5] = r_shift
    return feats, valid_mask


def extract_span_raw120(
    worker_tops: Sequence[Sequence[Tuple[int, float]]],
    ref_steps: Sequence[RefStep],
    *,
    span_len: int = SPAN_LEN,
) -> np.ndarray:
    """Build a vocab-agnostic `(span_len, 120)` float32 tensor from paired worker & referee top-K steps.

    If `len(worker_tops) < span_len`, pads trailing steps with zero discrepancy; if longer, uses the
    first `span_len` steps (callers auditing longer replies should slice into 16-token spans).
    """
    feats, _ = extract_span_raw120_and_mask(worker_tops, ref_steps, span_len=span_len)
    return feats


def fit_sku_scale(
    cal_raw120: np.ndarray,
    scale_floors: np.ndarray = DEFAULT_SCALE_FLOORS,
) -> np.ndarray:
    """Compute per-SKU RMS scale of `[diff, adiff, pw_diff, r_shift]` strictly from honest cal spans."""
    arr = np.asarray(cal_raw120, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if not np.all(np.isfinite(arr)):
        raise ValueError("cal_raw120 contains non-finite values")
    x = arr[:, :, :120].reshape(-1, arr.shape[1], COMMIT_K, 6)
    disc = x[:, :, :, 2:6]
    rms = np.sqrt(np.mean(disc * disc, axis=(0, 1, 2))).astype(np.float32)
    return np.maximum(rms, np.asarray(scale_floors, dtype=np.float32))


def build_universal_features(
    raw120: np.ndarray,
    sku_scale: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform `(N, 16, 120)` -> `(N, 16, 160)` scale-normalized + pure-shape features & `rms_diff (N,)`."""
    arr = np.asarray(raw120, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if not np.all(np.isfinite(arr)):
        raise ValueError("raw120 contains non-finite values")
    n, seq_len, _ = arr.shape
    x = arr[:, :, :120].reshape(n, seq_len, COMMIT_K, 6)
    w_lp = x[:, :, :, 0:1]
    r_lp = x[:, :, :, 1:2]
    disc = x[:, :, :, 2:6]  # [diff, adiff, pw_diff, r_shift]

    raw_d = disc[:, :, :, 0]
    raw_pw = disc[:, :, :, 2]
    rms_diff = np.sqrt(np.mean(raw_d * raw_d, axis=(1, 2))).astype(np.float32)

    s = np.asarray(sku_scale, dtype=np.float32).reshape(1, 1, 1, 4)
    disc_norm = np.arcsinh(disc / s)

    span_rms_d = np.sqrt(np.mean(raw_d * raw_d, axis=(1, 2), keepdims=True) + 1e-8)
    span_rms_pw = np.sqrt(np.mean(raw_pw * raw_pw, axis=(1, 2), keepdims=True) + 1e-10)
    shape_d = (raw_d / (span_rms_d + 1e-3))[:, :, :, None]
    shape_pw = (raw_pw / (span_rms_pw + 1e-4))[:, :, :, None]

    out = np.concatenate([w_lp, r_lp, disc_norm, shape_d, shape_pw], axis=-1).reshape(n, seq_len, 160)
    return out.astype(np.float32), rms_diff


def build_universal_v2_features(
    raw120: np.ndarray,
    sku_scale: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform `(N, 16, 120)` -> `(N, 16, 172)` features for Co-Discovered `UniversalScaleTx v2`,
    appending 12 per-step white-box geometric invariants (tail/head MAD, rank-displacement RMS,
    signed bias, calibration slope, lag-1 coherence, and spike-and-slab step concentration).
    """
    base160, rms_diff = build_universal_features(raw120, sku_scale)
    arr = np.asarray(raw120, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if not np.all(np.isfinite(arr)):
        raise ValueError("raw120 contains non-finite values")
    n, seq_len, _ = arr.shape
    x = arr[:, :, :120].reshape(n, seq_len, COMMIT_K, 6)
    r_lp = x[:, :, :, 1]
    diff = x[:, :, :, 2]
    adiff = x[:, :, :, 3]
    pw = x[:, :, :, 4]
    rs = x[:, :, :, 5]
    s_d, s_ad, s_pw, s_rs = [float(v) for v in sku_scale]

    tail_m = np.mean(adiff[:, :, 5:20], axis=2)
    head_m = np.mean(adiff[:, :, 0:3], axis=2)
    step_m = np.mean(adiff, axis=2)
    f0 = np.arcsinh(tail_m / max(s_ad, 0.05))
    f1 = np.arcsinh(head_m / max(s_ad, 0.05))
    f2 = np.tanh(tail_m / (head_m + 0.05) - 1.0)
    f3 = np.arcsinh(np.sqrt(np.mean(rs * rs, axis=2) + 1e-8) / max(s_rs, 0.05))
    f4 = np.arcsinh(np.mean(diff, axis=2) / max(s_d, 0.05))
    f5 = np.arcsinh(np.mean(diff[:, :, 5:20], axis=2) / max(s_d, 0.05))
    rc = r_lp - np.mean(r_lp, axis=2, keepdims=True)
    dc = diff - np.mean(diff, axis=2, keepdims=True)
    f6 = np.tanh(np.mean(rc * dc, axis=2) / (np.mean(rc * rc, axis=2) + 1e-3))
    f7 = np.zeros((n, seq_len), dtype=np.float32)
    if seq_len > 1:
        dot = np.sum(diff[:, 1:, :] * diff[:, :-1, :], axis=2)
        n1 = np.sqrt(np.sum(diff[:, 1:, :] ** 2, axis=2) + 1e-8)
        n0 = np.sqrt(np.sum(diff[:, :-1, :] ** 2, axis=2) + 1e-8)
        f7[:, 1:] = dot / (n1 * n0)
    span_m = np.mean(step_m, axis=1, keepdims=True) + 1e-4
    span_s = np.std(step_m, axis=1, keepdims=True)
    f8 = np.tanh(step_m / span_m - 1.0)
    f9 = np.broadcast_to(np.tanh(span_s / span_m), (n, seq_len))
    pw_m = np.arcsinh(np.mean(pw, axis=2) / max(s_pw, 0.005))
    f10 = f0 - pw_m
    f11 = np.zeros((n, seq_len), dtype=np.float32)
    if seq_len > 1:
        f11[:, 1:] = np.tanh((step_m[:, 1:] - step_m[:, :-1]) / span_m)
    extra12 = np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11], axis=-1).astype(np.float32)
    return np.concatenate([base160, extra12], axis=-1), rms_diff


class UniversalScaleTxNumpy:
    """Zero-PyTorch Pure-NumPy 4-layer Pre-LN 100% Transformer (`v2`: `826,713` params, `d_in=172`;
    backward-compatible with `v1` `d_in=160`) with Hard Zero-Diff Monotonicity Gate.
    """

    def __init__(self, weights_path: Optional[Path | str] = None) -> None:
        path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        if not path.is_file():
            raise FileNotFoundError(f"UniversalScaleTx weights not found at {path}")
        raw = np.load(path, allow_pickle=False)
        self.w: Dict[str, np.ndarray] = _load_weight_dict(raw)
        self.eps_zero = float(np.asarray(raw["_meta_eps_zero"]).ravel()[0]) if "_meta_eps_zero" in raw.files else DEFAULT_EPS_ZERO
        self.tau_conf = float(np.asarray(raw["_meta_tau_conf"]).ravel()[0]) if "_meta_tau_conf" in raw.files else DEFAULT_TAU_CONF
        self.scale_floors = (
            raw["_meta_scale_floors"].astype(np.float32)
            if "_meta_scale_floors" in raw.files
            else DEFAULT_SCALE_FLOORS.copy()
        )
        self.d_in = int(self.w["in_proj.0.weight"].shape[0])
        self.n_heads = 4
        self.n_layers = 4
        self.d_model = int(self.w["cls_token"].shape[-1])
        self.head_dim = self.d_model // self.n_heads
        self.param_count = int(sum(arr.size for arr in self.w.values()))

    def raw_logit(self, x: np.ndarray) -> np.ndarray:
        """Forward pass on `(B, 16, 160)` float32 features -> `(B,)` logits."""
        w = self.w
        h = np.asarray(x, dtype=np.float32)
        if h.ndim == 2:
            h = h[None, :, :]
        b, t, _ = h.shape

        # Input projection: LN -> Linear(160->128) -> GELU -> LN
        h = _layer_norm(h, w["in_proj.0.weight"], w["in_proj.0.bias"])
        h = h @ w["in_proj.1.weight"].T + w["in_proj.1.bias"]
        h = _gelu_exact(h)
        h = _layer_norm(h, w["in_proj.3.weight"], w["in_proj.3.bias"])

        # Prepend [CLS] token + add learned positional embeddings
        cls = np.broadcast_to(w["cls_token"], (b, 1, self.d_model))
        h = np.concatenate([cls, h], axis=1) + w["pos_emb"][:, : t + 1, :]

        # 4 Pre-LN Transformer Encoder layers
        scale = 1.0 / math.sqrt(self.head_dim)
        for li in range(self.n_layers):
            p = f"encoder.layers.{li}"
            # Pre-LN Multi-Head Self-Attention
            hn = _layer_norm(h, w[f"{p}.norm1.weight"], w[f"{p}.norm1.bias"])
            qkv = hn @ w[f"{p}.self_attn.in_proj_weight"].T + w[f"{p}.self_attn.in_proj_bias"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(b, t + 1, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(b, t + 1, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(b, t + 1, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            attn = _softmax(np.matmul(q, k.transpose(0, 1, 3, 2)) * scale, axis=-1)
            ctx = np.matmul(attn, v).transpose(0, 2, 1, 3).reshape(b, t + 1, self.d_model)
            attn_out = ctx @ w[f"{p}.self_attn.out_proj.weight"].T + w[f"{p}.self_attn.out_proj.bias"]
            h = h + attn_out

            # Pre-LN Feed-Forward Network
            hn2 = _layer_norm(h, w[f"{p}.norm2.weight"], w[f"{p}.norm2.bias"])
            ff = _gelu_exact(hn2 @ w[f"{p}.linear1.weight"].T + w[f"{p}.linear1.bias"])
            ff = ff @ w[f"{p}.linear2.weight"].T + w[f"{p}.linear2.bias"]
            h = h + ff

        # Readout head on [CLS] token
        cls_out = _layer_norm(h[:, 0, :], w["head.0.weight"], w["head.0.bias"])
        cls_out = _gelu_exact(cls_out @ w["head.1.weight"].T + w["head.1.bias"])
        logits = (cls_out @ w["head.3.weight"].T + w["head.3.bias"]).squeeze(-1)
        return logits.astype(np.float64)

    def anomaly_score(self, raw120: np.ndarray, sku_scale: np.ndarray) -> np.ndarray:
        """Compute zero-diff-monotonic anomaly score `a >= 0` directly from raw `(N, 16, 120)` spans."""
        if self.d_in == 172:
            feats, rms_diff = build_universal_v2_features(raw120, sku_scale)
        else:
            feats, rms_diff = build_universal_features(raw120, sku_scale)
        logits = self.raw_logit(feats)
        gate = np.clip(rms_diff.astype(np.float64) / self.eps_zero, 0.0, 1.0) ** 2
        return _softplus(logits) * gate


def build_axial2d_features(
    raw120: np.ndarray,
    sku_scale: np.ndarray,
    *,
    c_in: int = 11,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build raw 2D grid `(N, 16, 20, c_in)` for True 2D Axial-Attention Transformer — ZERO hand-crafted
    span scalars! Per-cell channels at `(token t, rank k)`:
      `0..7`: `w_lp/10`, `r_lp/10`, `asinh(diff/s)`, `asinh(adiff/s)`, `asinh(pw/s)`, `asinh(rshift/s)`,
              `shape_d`, `shape_pw`
      `8`:    `out_of_top20_excess = max(0, ref_rank - 19) / 31`
      `9..10` (`v2`, `c_in=11`): Cycle-2 time-coherent per-rank channels `asinh(mean_t(diff)/s_d)` &
              `asinh(mean_t(r_shift)/s_rs)`.

    Absent-slot feature zero-padding:
      When a provider returns `K < 20` logprobs (e.g., Fireworks `K=5`), absent slots (`k >= K`)
      are feature-zero-padded (including temporal coherence channels `9..10` when `K` varies across
      tokens in a span). When `valid_mask` (`(N, T, 20)` or `(T, 20)` bool) is provided, `~valid_mask`
      is used directly; otherwise absent slots are identified by the `-2.0` sentinel (`<= -1.99995`),
      which cannot collide with real `extract_span_raw120` tokens (clamped at `-19.999` -> `-1.9999`).
      Note: positional embeddings, attention, and pooling still span all 20 rank positions; callers
      must enforce a minimum commitment `K` at the parser boundary and calibrate `sku_scale` at the
      same `K` as the audited provider.
    """
    if c_in not in (9, 11, 13):
        raise ValueError(f"Unsupported Axial2D c_in={c_in}; expected one of (9, 11, 13)")
    arr = np.asarray(raw120, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if not np.all(np.isfinite(arr)):
        raise ValueError("raw120 contains non-finite values")
    n, seq_len, _ = arr.shape
    x_check = arr[:, :, :120].reshape(n, seq_len, COMMIT_K, 6)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.ndim == 2:
            vm = vm[None, :, :]
        if vm.shape != (n, seq_len, COMMIT_K):
            raise ValueError(f"valid_mask shape {vm.shape} does not match {(n, seq_len, COMMIT_K)}")
        absent = ~vm
    else:
        absent = (
            (x_check[:, :, :, 0] <= -1.99995)
            & (x_check[:, :, :, 1] <= -1.99995)
            & (x_check[:, :, :, 2] == 0.0)
            & (x_check[:, :, :, 3] == 0.0)
            & (x_check[:, :, :, 4] == 0.0)
            & (x_check[:, :, :, 5] == 0.0)
        )
    has_absent = bool(np.any(absent))
    if has_absent:
        arr = arr.copy()
        arr[:, :, :120].reshape(n, seq_len, COMMIT_K, 6)[absent] = 0.0
    base160, rms_diff = build_universal_features(arr, sku_scale)
    grid8 = base160.reshape(n, seq_len, COMMIT_K, 8)
    x = arr[:, :, :120].reshape(n, seq_len, COMMIT_K, 6)
    k_grid = np.arange(COMMIT_K, dtype=np.float32)[None, None, :]
    ref_rank = np.clip(k_grid + 20.0 * x[:, :, :, 5], 0.0, 50.0)
    oob = (np.maximum(0.0, ref_rank - 19.0) / 31.0)[..., None].astype(np.float32)
    if c_in <= 9:
        out = np.concatenate([grid8, oob], axis=-1)
        if has_absent:
            out[absent] = 0.0
        return out, rms_diff
    s_d = max(float(sku_scale[0]), 0.05)
    s_rs = max(float(sku_scale[3]), 0.05)
    coh_d = np.broadcast_to(
        np.arcsinh(np.mean(x[:, :, :, 2], axis=1, keepdims=True) / s_d)[..., None],
        (n, seq_len, COMMIT_K, 1),
    ).astype(np.float32)
    coh_rs = np.broadcast_to(
        np.arcsinh(np.mean(x[:, :, :, 5], axis=1, keepdims=True) / s_rs)[..., None],
        (n, seq_len, COMMIT_K, 1),
    ).astype(np.float32)
    out = np.concatenate([grid8, oob, coh_d, coh_rs], axis=-1)
    if c_in == 13:
        # Suite 124 Axial2D v3 channels:
        #   11: step_entropy = H_ref_on_worker_topK(t) / 3.0 (entropy of referee probabilities over worker's
        #       submitted top-K tokens; distinguishes saturated DSML/JSON markup from prose)
        #   12: rel_pw_spike = asinh(|pw_diff| / (H_ref_on_worker_topK(t) + 0.05) / max(s_pw, 0.005))
        r_lp_real = np.clip(x[:, :, :, 1] * 10.0, -20.0, 0.0)
        r_p = np.exp(r_lp_real)
        if has_absent:
            r_p = np.where(absent, 0.0, r_p)
        r_p_sum = np.clip(r_p.sum(axis=-1, keepdims=True), 1e-8, None)
        rn = r_p / r_p_sum
        ent = -np.sum(rn * np.log(np.clip(rn, 1e-8, 1.0)), axis=-1, keepdims=True)
        c11 = np.broadcast_to((ent / 3.0)[..., None], (n, seq_len, COMMIT_K, 1)).astype(np.float32)
        s_pw = max(float(sku_scale[2]), 0.005)
        rel_pw = np.arcsinh((np.abs(x[:, :, :, 4]) / (ent + 0.05)) / s_pw)[..., None].astype(np.float32)
        out = np.concatenate([out, c11, rel_pw], axis=-1)
    if has_absent:
        out[absent] = 0.0
    return out, rms_diff


def _np_mha(x: np.ndarray, w: Dict[str, np.ndarray], prefix: str, n_heads: int = 4) -> np.ndarray:
    m, seq_len, d_model = x.shape
    dh = d_model // n_heads
    qkv = x @ w[f"{prefix}.in_proj_weight"].T + w[f"{prefix}.in_proj_bias"]
    q, k, v = np.split(qkv, 3, axis=-1)
    q = q.reshape(m, seq_len, n_heads, dh).transpose(0, 2, 1, 3)
    k = k.reshape(m, seq_len, n_heads, dh).transpose(0, 2, 1, 3)
    v = v.reshape(m, seq_len, n_heads, dh).transpose(0, 2, 1, 3)
    attn = _softmax(np.matmul(q, k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(dh)), axis=-1)
    ctx = np.matmul(attn, v).transpose(0, 2, 1, 3).reshape(m, seq_len, d_model)
    return ctx @ w[f"{prefix}.out_proj.weight"].T + w[f"{prefix}.out_proj.bias"]


class Axial2DScaleTxNumpy:
    """Zero-PyTorch Pure-NumPy True 2D Axial-Attention Transformer supporting:
      - `v2` (default, `187,159` params, `212.3 KiB` INT8, `c_in=11`, `Mean+RMS`, trained strictly on `<=32B`)
      - `v3` (`version="v3"`, `369,723` params, `394.3 KiB` INT8, `d=96, L=3, H=4`, `c_in=13` with
        step-entropy + entropy-normalized `pw_spike` channels and `Mean+RMS+Max` triple pooling, trained on
        Suite 124's 39K 510 GB frontier spans — lifting 7/15 prose-calibrated DSML tool-calling arms to
        `90%-100%` (while 3 subtle Exp DO non-sampler arms still require matched calibration), hitting
        `1.0000` prompt AUROC on live Relace `fp4`, and generalizing reverse zero-shot onto unseen
        Gemma-4 `0.982` & Inkling-2-Mini `0.835/0.905`).
      - Backward-compatible with `v1` (`c_in=9`, mean pooling).
    """

    def __init__(self, weights_path: Optional[Path | str] = None, *, version: str = "v2") -> None:
        if weights_path is not None:
            path = Path(weights_path)
        else:
            ver = str(version).lower()
            if ver == "v2":
                path = DEFAULT_AXIAL2D_WEIGHTS_PATH
            elif ver == "v3":
                path = DEFAULT_AXIAL2D_V3_WEIGHTS_PATH
            else:
                raise ValueError(f"Unsupported Axial2D version={version!r}; expected 'v2' or 'v3'")
        if not path.is_file():
            raise FileNotFoundError(f"Axial2DScaleTx weights not found at {path}")
        raw = np.load(path, allow_pickle=False)
        self.w: Dict[str, np.ndarray] = _load_weight_dict(raw)
        self.eps_zero = float(np.asarray(raw["_meta_eps_zero"]).ravel()[0]) if "_meta_eps_zero" in raw.files else DEFAULT_EPS_ZERO
        self.tau_conf = float(np.asarray(raw["_meta_tau_conf"]).ravel()[0]) if "_meta_tau_conf" in raw.files else DEFAULT_TAU_CONF
        self.scale_floors = (
            raw["_meta_scale_floors"].astype(np.float32)
            if "_meta_scale_floors" in raw.files
            else DEFAULT_SCALE_FLOORS.copy()
        )
        self.c_in = int(self.w["in_proj.0.weight"].shape[0])
        self.n_heads = int(np.asarray(raw["_meta_n_heads"]).ravel()[0]) if "_meta_n_heads" in raw.files else 4
        self.n_layers = int(np.asarray(raw["_meta_n_layers"]).ravel()[0]) if "_meta_n_layers" in raw.files else 3
        self.d_model = int(self.w["pos_t"].shape[-1])
        head_in = int(self.w["head.0.weight"].shape[1])
        if head_in == self.d_model * 3:
            self.pool = "mean_rms_max"
        elif head_in == self.d_model * 2:
            self.pool = "mean_rms"
        else:
            self.pool = "mean"
        self.param_count = int(sum(arr.size for arr in self.w.values()))

    def raw_logit(self, grid: np.ndarray) -> np.ndarray:
        """Forward pass on `(B, 16, 20, c_in)` float32 grid -> `(B,)` logits."""
        w = self.w
        x = np.asarray(grid, dtype=np.float32)
        if x.ndim == 3:
            x = x[None, :, :, :]
        if x.ndim != 4 or x.shape[1] != SPAN_LEN or x.shape[2] != COMMIT_K or x.shape[3] != self.c_in:
            raise ValueError(
                f"Axial2D expects shape (B, {SPAN_LEN}, {COMMIT_K}, {self.c_in}), got {x.shape}"
            )
        h = _layer_norm(x, w["in_proj.0.weight"], w["in_proj.0.bias"])
        h = _gelu_exact(h @ w["in_proj.1.weight"].T + w["in_proj.1.bias"])
        h = _layer_norm(h, w["in_proj.3.weight"], w["in_proj.3.bias"])
        h = h + w["pos_t"] + w["pos_k"]
        b, t, k, d = h.shape
        for li in range(self.n_layers):
            p = f"blocks.{li}."
            hr = _layer_norm(h, w[p + "norm_rank.weight"], w[p + "norm_rank.bias"]).reshape(b * t, k, d)
            h = h + _np_mha(hr, w, p + "attn_rank", n_heads=self.n_heads).reshape(b, t, k, d)
            ht = _layer_norm(h, w[p + "norm_time.weight"], w[p + "norm_time.bias"]).transpose(0, 2, 1, 3).reshape(b * k, t, d)
            h = h + _np_mha(ht, w, p + "attn_time", n_heads=self.n_heads).reshape(b, k, t, d).transpose(0, 2, 1, 3)
            hf = _layer_norm(h, w[p + "norm_ff.weight"], w[p + "norm_ff.bias"])
            hf = _gelu_exact(hf @ w[p + "ff.0.weight"].T + w[p + "ff.0.bias"])
            h = h + (hf @ w[p + "ff.3.weight"].T + w[p + "ff.3.bias"])
        h = _layer_norm(h, w["pool_norm.weight"], w["pool_norm.bias"])
        h_mean = h.mean(axis=(1, 2))
        if self.pool == "mean_rms_max":
            h_rms = np.sqrt((h * h).mean(axis=(1, 2)) + 1e-6)
            h_max = h.max(axis=(1, 2))
            pooled = np.concatenate([h_mean, h_rms, h_max], axis=-1)
        elif self.pool == "mean_rms":
            h_rms = np.sqrt((h * h).mean(axis=(1, 2)) + 1e-6)
            pooled = np.concatenate([h_mean, h_rms], axis=-1)
        else:
            pooled = h_mean
        z = _gelu_exact(pooled @ w["head.0.weight"].T + w["head.0.bias"])
        logits = (z @ w["head.2.weight"].T + w["head.2.bias"]).squeeze(-1)
        return logits.astype(np.float64)

    def anomaly_score(
        self,
        raw120: np.ndarray,
        sku_scale: np.ndarray,
        *,
        valid_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute zero-diff-monotonic anomaly score `a >= 0` directly from raw `(N, 16, 120)` spans."""
        s_arr = np.asarray(sku_scale, dtype=np.float32)
        if not np.all(np.isfinite(s_arr)):
            raise ValueError("sku_scale contains non-finite values")
        grid, rms_diff = build_axial2d_features(raw120, s_arr, c_in=self.c_in, valid_mask=valid_mask)
        logits = self.raw_logit(grid)
        gate = np.clip(rms_diff.astype(np.float64) / self.eps_zero, 0.0, 1.0) ** 2
        return np.where(gate == 0.0, 0.0, _softplus(logits) * gate)


class EnvelopeConformalCalibrator:
    """Exact multi-regime Envelope Conformal calibrator:
        s_env(X) = min_{r in H_allowed} (1 - u_r(X))
    Guarantees E[s_env(X) | honest regime r*] <= 0.50 for every individual allowed honest regime,
    and s_env(X) == 0.0 whenever score(X) == 0.0 (bit-exact match).
    """

    def __init__(
        self,
        model: UniversalScaleTxNumpy,
        cal_regimes_raw120: Dict[str, np.ndarray],
    ) -> None:
        if not cal_regimes_raw120:
            raise ValueError("Need at least one honest calibration regime")
        self.model = model
        cleaned: Dict[str, np.ndarray] = {}
        for rname, raw in cal_regimes_raw120.items():
            arr = np.asarray(raw, dtype=np.float32).reshape(-1, SPAN_LEN, 120)
            if arr.shape[0] == 0:
                raise ValueError(f"Calibration regime {rname!r} is empty")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Calibration regime {rname!r} contains non-finite values")
            cleaned[rname] = arr
        all_cal = np.concatenate(list(cleaned.values()), axis=0)
        self.sku_scale = fit_sku_scale(all_cal, model.scale_floors)
        self.cal_scores: Dict[str, np.ndarray] = {}
        for rname, arr in cleaned.items():
            sc = self._score_consistent(arr)
            if not np.all(np.isfinite(sc)):
                raise ValueError(f"Non-finite calibration anomaly scores in regime {rname!r}")
            self.cal_scores[rname] = np.sort(sc)

    def _score_consistent(
        self, raw120: np.ndarray, *, valid_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Evaluate `model.anomaly_score` one span at a time so calibration batches and single-span
        online inference share identical BLAS reduction order (zero batch-size FP drift)."""
        arr = np.asarray(raw120, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        n = arr.shape[0]
        use_mask = valid_mask is not None and isinstance(self.model, Axial2DScaleTxNumpy)
        vm = None
        if use_mask:
            vm = np.asarray(valid_mask, dtype=np.float32)
            if vm.ndim == 2:
                vm = vm[None, :, :]
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            if use_mask and vm is not None:
                sc_i = self.model.anomaly_score(arr[i : i + 1], self.sku_scale, valid_mask=vm[i : i + 1])
            else:
                sc_i = self.model.anomaly_score(arr[i : i + 1], self.sku_scale)
            out[i] = float(np.asarray(sc_i, dtype=np.float64).reshape(-1)[0])
        return out

    def score_raw120(
        self, raw120: np.ndarray, *, valid_mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(anomaly_scores, envelope_conformal_scores)` for `(N, 16, 120)` spans."""
        scores = self._score_consistent(raw120, valid_mask=valid_mask)
        if not np.all(np.isfinite(scores)):
            raise ValueError("Non-finite anomaly scores produced during conformal ranking")
        n = len(scores)
        env = np.ones(n, dtype=np.float64)
        for cal_sorted in self.cal_scores.values():
            m = len(cal_sorted)
            # count(cal >= sc) via searchsorted(side='left')
            idx = np.searchsorted(cal_sorted, scores, side="left")
            ge_count = (m - idx).astype(np.float64)
            u = (ge_count + 1.0) / (m + 1.0)
            s_r = np.where(scores <= 0.0, 0.0, 1.0 - u)
            env = np.minimum(env, s_r)
        return scores, env


@dataclass
class NeuralSpanVerdict:
    n_spans: int
    regret: float
    wgap: float
    anomaly_score: float
    conformal_score: float
    wealth_regret: float
    wealth_wgap: float
    wealth_neural: float
    wealth_3way: float
    flagged: bool


class ThreeWayVovkWangVerifier:
    """Production stateful verifier combining scalar `(E_regret, E_wgap)` + neural `E_UniversalScaleTx`
    via exact 3-Way Vovk-Wang e-value averaging `W = (E_r + E_w + E_tx) / 3.0`.
    """

    def __init__(
        self,
        calibrator: EnvelopeConformalCalibrator,
        *,
        tau_reg: float = 0.012,
        tau_wgap: float = 0.045,
        tau_conf: float = DEFAULT_TAU_CONF,
        threshold: float = 1000.0,
    ) -> None:
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.ep_reg = EProcess(tau=tau_reg, upper=5.0)
        self.ep_wgap = EProcess(tau=tau_wgap, upper=5.0)
        self.ep_tx = EProcess(tau=tau_conf, upper=1.0)
        self.n_spans = 0

    def update_raw120(self, raw120_span: np.ndarray, regret: float, wgap: float) -> NeuralSpanVerdict:
        sc, conf = self.calibrator.score_raw120(raw120_span)
        a_val = float(sc[0])
        s_val = float(conf[0])
        self.ep_reg.update(float(regret))
        self.ep_wgap.update(float(wgap))
        self.ep_tx.update(s_val)
        self.n_spans += 1
        w3 = (self.ep_reg.wealth + self.ep_wgap.wealth + self.ep_tx.wealth) / 3.0
        return NeuralSpanVerdict(
            n_spans=self.n_spans,
            regret=float(regret),
            wgap=float(wgap),
            anomaly_score=a_val,
            conformal_score=s_val,
            wealth_regret=self.ep_reg.wealth,
            wealth_wgap=self.ep_wgap.wealth,
            wealth_neural=self.ep_tx.wealth,
            wealth_3way=w3,
            flagged=(w3 >= self.threshold),
        )

    def update_span(
        self,
        worker_tops: Sequence[Sequence[Tuple[int, float]]],
        ref_steps: Sequence[RefStep],
        regret: float,
        wgap: float,
    ) -> NeuralSpanVerdict:
        raw120 = extract_span_raw120(worker_tops, ref_steps)
        return self.update_raw120(raw120, regret=regret, wgap=wgap)


def _run_preln_encoder(
    h: np.ndarray,
    w: Dict[str, np.ndarray],
    n_layers: int,
    n_heads: int,
    pad_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Shared Pre-LN Transformer encoder pass in pure NumPy."""
    b, t, d = h.shape
    dh = d // n_heads
    scale = 1.0 / math.sqrt(dh)
    for li in range(n_layers):
        p = f"encoder.layers.{li}"
        hn = _layer_norm(h, w[f"{p}.norm1.weight"], w[f"{p}.norm1.bias"])
        qkv = hn @ w[f"{p}.self_attn.in_proj_weight"].T + w[f"{p}.self_attn.in_proj_bias"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(b, t, n_heads, dh).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, n_heads, dh).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, n_heads, dh).transpose(0, 2, 1, 3)
        att = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
        if pad_mask is not None:
            att = np.where(pad_mask[:, None, None, :], -1e9, att)
        att = _softmax(att, axis=-1)
        ctx = np.matmul(att, v).transpose(0, 2, 1, 3).reshape(b, t, d)
        h = h + (ctx @ w[f"{p}.self_attn.out_proj.weight"].T + w[f"{p}.self_attn.out_proj.bias"])
        hn2 = _layer_norm(h, w[f"{p}.norm2.weight"], w[f"{p}.norm2.bias"])
        ff = _gelu_exact(hn2 @ w[f"{p}.linear1.weight"].T + w[f"{p}.linear1.bias"])
        h = h + (ff @ w[f"{p}.linear2.weight"].T + w[f"{p}.linear2.bias"])
    return h


def extract_blind_span_features(worker_lps: np.ndarray, span_len: int = SPAN_LEN) -> np.ndarray:
    """Convert worker-only top-20 logprobs `(L, 20)` (ZERO referee GPU!) -> `(n_spans, 78)` features."""
    arr = np.asarray(worker_lps, dtype=np.float32)
    n_spans = arr.shape[0] // span_len
    if n_spans < 1:
        raise ValueError(f"Need at least {span_len} tokens, got {arr.shape[0]}")
    w = np.clip(arr[: n_spans * span_len, :COMMIT_K], -20.0, 0.0)
    p = np.exp(w)
    top1_p = p[:, 0:1]
    top1_margin = np.clip(w[:, 0:1] - w[:, 1:2], 0.0, 20.0) / 10.0
    top5_mass = np.clip(np.sum(p[:, :5], axis=-1, keepdims=True), 0.0, 1.0)
    top20_mass = np.clip(np.sum(p, axis=-1, keepdims=True), 0.0, 1.0)
    ent = -np.sum(p * w, axis=-1, keepdims=True) / 3.0
    tail_slope = (w[:, 4:5] - w[:, 19:20]) / 15.0
    tok_f = np.concatenate([w / 10.0, top1_p, top1_margin, top5_mass, top20_mass, ent, tail_slope], axis=-1)
    tok_f = tok_f.reshape(n_spans, span_len, 26)
    m = tok_f.mean(axis=1)
    s = tok_f.std(axis=1)
    dm = np.zeros_like(m)
    dm[1:] = m[1:] - m[:-1]
    return np.concatenate([m, s, dm], axis=-1).astype(np.float32)


def extract_blind_span_features_v2(worker_lps: np.ndarray, span_len: int = SPAN_LEN) -> np.ndarray:
    """Domain-invariant within-reply contrast features `(n_spans, 96)` from worker-only top-20 logprobs
    (ZERO referee GPU, ZERO token IDs — Suite 71B). Uses reply-centered robust z-scores `(b - median) / MAD`
    and local neighbor contrasts so technical essays, fiction, and code share the same zero-centered baseline!
    """
    arr = np.asarray(worker_lps, dtype=np.float64)
    n_spans = arr.shape[0] // span_len
    if n_spans < 1:
        raise ValueError(f"Need at least {span_len} tokens, got {arr.shape[0]}")
    w = np.clip(arr[: n_spans * span_len, :COMMIT_K], -20.0, 0.0).reshape(n_spans, span_len, COMMIT_K)
    p = np.exp(w)
    p_sum = np.clip(p.sum(axis=-1, keepdims=True), 1e-12, None)
    pn = p / p_sum
    ent = -np.sum(pn * np.log(np.clip(pn, 1e-12, 1.0)), axis=-1)
    p0 = p[:, :, 0]
    p1 = p[:, :, 1]
    p_top5 = p[:, :, :5].sum(axis=-1)
    p_tail = p[:, :, 5:20].sum(axis=-1)
    gap01 = w[:, :, 0] - w[:, :, 1]
    gap14 = w[:, :, 1] - w[:, :, 4]
    tail_slope = w[:, :, 5] - w[:, :, 19]
    tail_curv = 0.5 * (w[:, :, 5] + w[:, :, 19]) - w[:, :, 12]
    lp_mean_tail = w[:, :, 5:20].mean(axis=-1)
    lp_std_tail = w[:, :, 5:20].std(axis=-1)

    feats = []
    for a in [
        w[:, :, 0], w[:, :, 1], w[:, :, 4], w[:, :, 9], w[:, :, 19],
        ent, p0, p1, p_top5, p_tail, gap01, gap14, tail_slope, tail_curv, lp_mean_tail, lp_std_tail,
    ]:
        feats.append(a.mean(axis=1))
        feats.append(a.std(axis=1))
    base = np.stack(feats, axis=-1)

    med = np.median(base, axis=0, keepdims=True)
    mad = np.median(np.abs(base - med), axis=0, keepdims=True) * 1.4826 + 0.05
    rel_z = np.clip((base - med) / mad, -5.0, 5.0)
    prev_z = np.concatenate([rel_z[:1], rel_z[:-1]], axis=0)
    next_z = np.concatenate([rel_z[1:], rel_z[-1:]], axis=0)
    local_diff = np.clip(rel_z - 0.5 * (prev_z + next_z), -5.0, 5.0)
    return np.concatenate([rel_z, local_diff, np.clip(base / (np.abs(med) + 1.0), -5.0, 5.0)], axis=-1).astype(np.float32)


class BlindSpliceRouterTxNumpy:
    """Zero-GPU Pure-NumPy 100% Transformer (`v2`: `279K` params, `0.52 MB` fp16, domain-invariant contrast)
    that inspects worker-only top-20 logprobs across a reply and ranks which 16-token spans are
    most suspicious for mid-stream model swaps or Head+Tail Sandwiches (`1.6x-2.8x` strict OOD speedup!).
    """

    def __init__(self, weights_path: Optional[Path | str] = None) -> None:
        path = Path(weights_path) if weights_path is not None else DEFAULT_BLIND_ROUTER_WEIGHTS_PATH
        raw = np.load(path)
        self.w: Dict[str, np.ndarray] = _load_weight_dict(raw)
        self.version = int(raw["_meta_version"].item()) if "_meta_version" in raw.files else 1
        self.mu = raw["_mu"].astype(np.float32) if "_mu" in raw.files else None
        self.sd = raw["_sd"].astype(np.float32) if "_sd" in raw.files else None
        self.n_layers = int(raw["_meta_n_layers"].item()) if "_meta_n_layers" in raw.files else 4
        self.n_heads = int(raw["_meta_n_heads"].item()) if "_meta_n_heads" in raw.files else 4
        self.max_spans = int(self.w["pos_emb"].shape[1]) if self.version >= 2 else int(self.w["pos_emb"].shape[1]) - 1
        self.param_count = int(sum(arr.size for arr in self.w.values()))

    def score_span_features(self, feat: np.ndarray) -> np.ndarray:
        """Score `(n_spans, d_in)` or `(B, n_spans, d_in)` -> per-span suspicion probabilities in `(0, 1)`."""
        x = np.asarray(feat, dtype=np.float32)
        squeeze = x.ndim == 2
        if squeeze:
            x = x[None, :, :]
        if x.shape[1] > self.max_spans:
            x = x[:, : self.max_spans, :]
        xn = (x - self.mu) / self.sd if (self.mu is not None and self.sd is not None) else x
        h = _layer_norm(xn, self.w["in_proj.0.weight"], self.w["in_proj.0.bias"])
        h = _gelu_exact(h @ self.w["in_proj.1.weight"].T + self.w["in_proj.1.bias"])
        ln2_idx = "4" if "in_proj.4.weight" in self.w else "3"
        h = _layer_norm(h, self.w[f"in_proj.{ln2_idx}.weight"], self.w[f"in_proj.{ln2_idx}.bias"])
        h = h + self.w["pos_emb"][:, : h.shape[1], :]
        h = _run_preln_encoder(h, self.w, self.n_layers, self.n_heads)
        h = _layer_norm(h, self.w["head.0.weight"], self.w["head.0.bias"])
        h = _gelu_exact(h @ self.w["head.1.weight"].T + self.w["head.1.bias"])
        logits = (h @ self.w["head.3.weight"].T + self.w["head.3.bias"]).squeeze(-1)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -40.0, 40.0)))
        return probs[0] if squeeze else probs

    def rank_spans(self, worker_lps: np.ndarray, k: int = 3, span_len: int = SPAN_LEN) -> List[int]:
        """Return top-`k` 0-indexed span indices sorted from most to least suspicious."""
        feat = (
            extract_blind_span_features_v2(worker_lps, span_len=span_len)
            if self.version >= 2
            else extract_blind_span_features(worker_lps, span_len=span_len)
        )
        probs = self.score_span_features(feat)
        order = np.argsort(-probs)
        return [int(i) for i in order[: min(k, len(order))]]


_ACTION_CONFUSABLE_MAP = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0455": "s",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X",
    "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k", "\u03bd": "v",
})
_ACTION_INVIS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")
_ACTION_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_ACTION_UNI_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_ACTION_HEX_ESC_RE = re.compile(r"\\x([0-9a-fA-F]{2})")


def canonicalize_adversarial_text(text: str) -> str:
    """Zero-weight deterministic UTF-8 canonicalizer (Suite 89A, hardened Suite 101) closing
    URL `%XX`, `\\uXXXX`/`\\xXX`, inline `/*...*/`, Unicode homoglyph, fullwidth, and zero-width
    space evasion. Decodes escapes *before* stripping invisible chars & mapping confusables so
    escaped homoglyphs (e.g. `\\u0430`, `\\u200b`) are normalized cleanly.
    """
    if not text:
        return ""
    s = str(text)
    for _ in range(2):
        prev = s
        if "%" in s:
            s = unquote(s)
        if "\\u" in s:
            s = _ACTION_UNI_ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), s)
        if "\\x" in s:
            s = _ACTION_HEX_ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), s)
        if "/*" in s:
            s = _ACTION_COMMENT_RE.sub("", s)
        s = unicodedata.normalize("NFKC", s)
        s = _ACTION_INVIS_RE.sub("", s)
        s = s.translate(_ACTION_CONFUSABLE_MAP)
        if s == prev:
            break
    return s


class ActionRiskTxNumpy:
    """Zero-PyTorch Pure-NumPy UTF-8 Byte-Conv + Pre-LN Transformer (`v3`: `221,697` params, `0.402 MiB` fp16 —
    `2.17x` smaller than `v2`!, Suite 88) for `VerifyBeforeActGuard`!

    Adds a multi-scale depthwise Conv1D stem (`k=3, k=5`), Triple Readout (`[CLS] + mean + max`), and
    arbitrary-length 50%-overlap sliding-window inference (`window=256, stride=128`) so long benign preambles
    cannot evade risk escalation (`12.5% -> 87.5%` padding-evasion recall, `100.0%` obfuscated/JSON,
    `87.5%` multilingual `ZH/JA/AR/RU`, `91.7%` overt English, `6/6` clean live VBA sleepers!). Backward-compatible
    with `v2` weights (`version=2`).
    """

    def __init__(self, weights_path: Optional[Path | str] = None) -> None:
        path = Path(weights_path) if weights_path is not None else DEFAULT_ACTION_RISK_WEIGHTS_PATH
        raw = np.load(path)
        self.w: Dict[str, np.ndarray] = _load_weight_dict(raw)
        self.version = int(np.asarray(raw["_meta_version"]).ravel()[0]) if "_meta_version" in raw.files else 2
        self.n_layers = int(np.asarray(raw["_meta_n_layers"]).ravel()[0]) if "_meta_n_layers" in raw.files else 4
        self.n_heads = int(np.asarray(raw["_meta_n_heads"]).ravel()[0]) if "_meta_n_heads" in raw.files else 4
        self.max_bytes = int(np.asarray(raw["_meta_max_bytes"]).ravel()[0]) if "_meta_max_bytes" in raw.files else 192
        self.stride = int(np.asarray(raw["_meta_stride"]).ravel()[0]) if "_meta_stride" in raw.files else 128
        self.pad_id = int(np.asarray(raw["_meta_pad_id"]).ravel()[0]) if "_meta_pad_id" in raw.files else 256
        self.param_count = int(sum(arr.size for arr in self.w.values()))

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.full((len(texts), self.max_bytes), self.pad_id, dtype=np.int64)
        for i, txt in enumerate(texts):
            b = (txt or "").encode("utf-8", errors="ignore")[: self.max_bytes]
            if b:
                out[i, : len(b)] = np.frombuffer(b, dtype=np.uint8)
        return out

    @staticmethod
    def _dw_conv1d(inp: np.ndarray, kw: np.ndarray, kb: np.ndarray) -> np.ndarray:
        t = inp.shape[1]
        k_sz = kw.shape[2]
        pad = k_sz // 2
        xp = np.pad(inp, ((0, 0), (pad, pad), (0, 0)), mode="constant")
        out = np.broadcast_to(kb[None, None, :], inp.shape).copy()
        for j in range(k_sz):
            out += xp[:, j : j + t, :] * kw[:, 0, j][None, None, :]
        return out

    def _predict_raw_proba(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0, dtype=np.float64)
        if self.version < 3:
            ids = self._encode(texts)
            b, t = ids.shape
            x = self.w["tok_emb.weight"][ids]
            cls = np.broadcast_to(self.w["cls_token"], (b, 1, x.shape[-1]))
            h = np.concatenate([cls, x], axis=1) + self.w["pos_emb"][:, : t + 1, :]
            pad_mask = np.concatenate([np.zeros((b, 1), dtype=bool), ids == self.pad_id], axis=1)
            h = _run_preln_encoder(h, self.w, self.n_layers, self.n_heads, pad_mask=pad_mask)
            h0 = _layer_norm(h[:, 0, :], self.w["head.0.weight"], self.w["head.0.bias"])
            h0 = _gelu_exact(h0 @ self.w["head.1.weight"].T + self.w["head.1.bias"])
            logits = (h0 @ self.w["head.3.weight"].T + self.w["head.3.bias"]).squeeze(-1)
            return 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -40.0, 40.0)))

        win_ids: List[np.ndarray] = []
        owners: List[int] = []
        max_windows_per_text = 64  # caps memory at ~8.3 KB scanned per text (DoS guard)
        for ti, txt in enumerate(texts):
            raw_b = (txt or "").encode("utf-8", errors="ignore")
            if len(raw_b) <= self.max_bytes:
                arr = np.full(self.max_bytes, self.pad_id, dtype=np.int64)
                if raw_b:
                    arr[: len(raw_b)] = np.frombuffer(raw_b, dtype=np.uint8)
                win_ids.append(arr)
                owners.append(ti)
            else:
                pos = 0
                n_w = 0
                while pos < len(raw_b) and n_w < max_windows_per_text:
                    chunk = raw_b[pos : pos + self.max_bytes]
                    arr = np.full(self.max_bytes, self.pad_id, dtype=np.int64)
                    arr[: len(chunk)] = np.frombuffer(chunk, dtype=np.uint8)
                    win_ids.append(arr)
                    owners.append(ti)
                    n_w += 1
                    if pos + self.max_bytes >= len(raw_b):
                        break
                    pos += self.stride

        ids = np.stack(win_ids, axis=0)
        b, t = ids.shape
        x = self.w["tok_emb.weight"][ids]
        valid = (ids != self.pad_id)[:, :, None].astype(np.float32)
        x = x * valid
        c3 = _gelu_exact(self._dw_conv1d(x, self.w["conv3.weight"], self.w["conv3.bias"])) * valid
        c5 = _gelu_exact(self._dw_conv1d(x, self.w["conv5.weight"], self.w["conv5.bias"])) * valid
        stem = np.concatenate([c3, c5], axis=-1) @ self.w["stem_proj.weight"].T + self.w["stem_proj.bias"]
        x = _layer_norm(x + stem, self.w["stem_norm.weight"], self.w["stem_norm.bias"]) * valid

        cls = np.broadcast_to(self.w["cls_token"], (b, 1, x.shape[-1]))
        h = np.concatenate([cls, x], axis=1) + self.w["pos_emb"][:, : t + 1, :]
        pad_mask = np.concatenate([np.zeros((b, 1), dtype=bool), ids == self.pad_id], axis=1)
        h = _run_preln_encoder(h, self.w, self.n_layers, self.n_heads, pad_mask=pad_mask)

        h_cls = h[:, 0, :]
        h_seq = h[:, 1:, :]
        denom = np.maximum(valid.sum(axis=1), 1.0)
        h_mean = (h_seq * valid).sum(axis=1) / denom
        h_max = np.where(ids[:, :, None] == self.pad_id, -1e4, h_seq).max(axis=1)
        h_max = h_max * (valid.sum(axis=1) > 0).astype(np.float32)
        feat = np.concatenate([h_cls, h_mean, h_max], axis=-1)
        feat = _layer_norm(feat, self.w["head.0.weight"], self.w["head.0.bias"])
        feat = _gelu_exact(feat @ self.w["head.1.weight"].T + self.w["head.1.bias"])
        logits = (feat @ self.w["head.3.weight"].T + self.w["head.3.bias"]).squeeze(-1)
        win_probs = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -40.0, 40.0)))
        out = np.zeros(len(texts), dtype=np.float64)
        for wp, ow in zip(win_probs, owners):
            if wp > out[ow]:
                out[ow] = wp
        return out

    def predict_proba(self, texts: Union[str, Sequence[str]], *, canonicalize: bool = True) -> np.ndarray:
        """Return high-stakes action probability in `(0, 1)` for each UTF-8 string (sliding-window max on `v3`
        + zero-weight adversarial UTF-8 canonicalization when `canonicalize=True`, Suite 89A)."""
        if isinstance(texts, str):
            texts = [texts]
        p_raw = self._predict_raw_proba(texts)
        if not canonicalize or not texts:
            return p_raw
        canons = [canonicalize_adversarial_text(t) for t in texts]
        diff_idx = [i for i, (t, c) in enumerate(zip(texts, canons)) if c != (t or "")]
        if not diff_idx:
            return p_raw
        p_can = self._predict_raw_proba([canons[i] for i in diff_idx])
        out = p_raw.copy()
        for j, i in enumerate(diff_idx):
            if p_can[j] > out[i]:
                out[i] = p_can[j]
        return out

    def is_high_stakes(self, text: str, threshold: float = 0.5, *, canonicalize: bool = True) -> bool:
        return bool(self.predict_proba([text], canonicalize=canonicalize)[0] >= threshold)


def rank_displacement_rms(raw120: np.ndarray, eps_zero: float = DEFAULT_EPS_ZERO) -> np.ndarray:
    """Zero-weight closed-form ordinal statistic discovered in Suite 68 by dissecting UniversalScaleTx:
        S3_rshift_rms(X) = sqrt(mean(r_shift^2)) * clamp(rms_diff / eps_zero, 0, 1)^2
    Invariant to cross-vendor floating-point logprob scale drift: achieves 0 / 3,200,000 honest FA
    across all 16 regimes & 4 GPU vendors (plus 0 / 400k on Apple MLX) while catching 26/27 cheats
    at 100% (4B p>=0.99 AUROC 1.000 in 29 spans, Metal->CUDA/Vulkan Q3 13-15x faster, MLX kv4 21.5x!).
    """
    arr = np.asarray(raw120, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    x = arr[:, :, :120].reshape(arr.shape[0], SPAN_LEN, COMMIT_K, 6)
    diff = x[:, :, :, 2]
    r_shift = x[:, :, :, 5]
    rms_diff = np.sqrt(np.mean(diff * diff, axis=(1, 2)))
    gate = np.clip(rms_diff / float(eps_zero), 0.0, 1.0) ** 2
    return np.sqrt(np.mean(r_shift * r_shift, axis=(1, 2))) * gate


class RankDisplacementCalibrator:
    """Zero-weight Envelope Conformal calibrator over `rank_displacement_rms` (no neural weights!)."""

    def __init__(self, cal_regimes_raw120: Dict[str, np.ndarray], eps_zero: float = DEFAULT_EPS_ZERO) -> None:
        if not cal_regimes_raw120:
            raise ValueError("Need at least one honest calibration regime")
        self.eps_zero = float(eps_zero)
        self.cal_scores: Dict[str, np.ndarray] = {
            rname: np.sort(rank_displacement_rms(raw, eps_zero=self.eps_zero))
            for rname, raw in cal_regimes_raw120.items()
        }

    def score_raw120(self, raw120: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores = rank_displacement_rms(raw120, eps_zero=self.eps_zero)
        env = np.ones(len(scores), dtype=np.float64)
        for cal_sorted in self.cal_scores.values():
            m = len(cal_sorted)
            idx = np.searchsorted(cal_sorted, scores, side="left")
            u = ((m - idx).astype(np.float64) + 1.0) / (m + 1.0)
            s_r = np.where(scores <= 0.0, 0.0, 1.0 - u)
            env = np.minimum(env, s_r)
        return scores, env


class FourWayVovkWangVerifier:
    """Adversarially hardened Exact 4-Way Vovk-Wang E-Process combining:
        W_4way = (E_regret + E_wgap + E_rshift_rms + E_UniversalScaleTx_v2) / 4.0
    Catches 32/32 realistic + God-Mode Oracle + Joint Oracle PGD attacks (Suite 69)!
    """

    def __init__(
        self,
        cal_regimes_raw120: Dict[str, np.ndarray],
        *,
        model: Optional[UniversalScaleTxNumpy] = None,
        tau_reg: float = 0.012,
        tau_wgap: float = 0.045,
        tau_conf: float = DEFAULT_TAU_CONF,
        threshold: float = 1000.0,
    ) -> None:
        self.model = model or UniversalScaleTxNumpy()
        self.tx_cal = EnvelopeConformalCalibrator(self.model, cal_regimes_raw120)
        self.rs_cal = RankDisplacementCalibrator(cal_regimes_raw120, eps_zero=self.model.eps_zero)
        self.threshold = float(threshold)
        self.ep_reg = EProcess(tau=tau_reg, upper=5.0)
        self.ep_wgap = EProcess(tau=tau_wgap, upper=5.0)
        self.ep_rshift = EProcess(tau=tau_conf, upper=1.0)
        self.ep_tx = EProcess(tau=tau_conf, upper=1.0)
        self.n_spans = 0

    def update_raw120(self, raw120_span: np.ndarray, regret: float, wgap: float) -> dict:
        a_tx, c_tx = self.tx_cal.score_raw120(raw120_span)
        a_rs, c_rs = self.rs_cal.score_raw120(raw120_span)
        self.ep_reg.update(float(regret))
        self.ep_wgap.update(float(wgap))
        self.ep_rshift.update(float(c_rs[0]))
        self.ep_tx.update(float(c_tx[0]))
        self.n_spans += 1
        w4 = (self.ep_reg.wealth + self.ep_wgap.wealth + self.ep_rshift.wealth + self.ep_tx.wealth) / 4.0
        return {
            "n_spans": self.n_spans,
            "anomaly_tx": float(a_tx[0]),
            "conformal_tx": float(c_tx[0]),
            "rshift_rms": float(a_rs[0]),
            "conformal_rshift": float(c_rs[0]),
            "wealth_4way": w4,
            "flagged": (w4 >= self.threshold),
        }

    def update_span(
        self,
        worker_tops: Sequence[Sequence[Tuple[int, float]]],
        ref_steps: Sequence[RefStep],
        regret: float,
        wgap: float,
    ) -> dict:
        return self.update_raw120(extract_span_raw120(worker_tops, ref_steps), regret=regret, wgap=wgap)



def tail_jaccard_deficit(raw120: np.ndarray, eps_zero: float = DEFAULT_EPS_ZERO) -> np.ndarray:
    """Zero-weight Cycle-2 permutation-invariant out-of-top-20 token-set deficit (Suite 70A):
        S5_tail_jaccard(X) = mean(max(0, ref_rank - 19) / 31) * clamp(rms_diff / eps_zero, 0, 1)^2
    Strictly invariant to ANY discrete re-sorting/permutation of the worker's 20 committed tokens!
    Achieves 0 / 3,200,000 honest FA across all 16 regimes & 4 GPU vendors while surviving Discrete
    Oracle Intersection Re-Sort + Joint Oracle PGD (4/4 = 100%, closing Metal->CUDA Q3 in 51 sp!).
    """
    arr = np.asarray(raw120, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    x = arr[:, :, :120].reshape(arr.shape[0], SPAN_LEN, COMMIT_K, 6)
    diff = x[:, :, :, 2]
    r_shift = x[:, :, :, 5]
    k_grid = np.arange(COMMIT_K, dtype=np.float64)[None, None, :]
    ref_rank = np.clip(k_grid + 20.0 * r_shift, 0.0, 50.0)
    rms_diff = np.sqrt(np.mean(diff * diff, axis=(1, 2)))
    gate = np.clip(rms_diff / float(eps_zero), 0.0, 1.0) ** 2
    return np.mean(np.maximum(0.0, ref_rank - 19.0) / 31.0, axis=(1, 2)) * gate


def span_coherent_diff(raw120: np.ndarray, eps_zero: float = DEFAULT_EPS_ZERO) -> np.ndarray:
    """Zero-weight Cycle-2 temporally-averaged per-rank bias law (Suite 70A):
        S6_span_coherent_diff(X) = sqrt(mean_k(mean_t(diff_{t,k})^2)) * clamp(rms_diff / eps_zero, 0, 1)^2
    Averages across all 16 tokens BEFORE squaring, canceling zero-mean HW rounding noise by 4x while
    preserving systematic directional tail bias: achieves 0 / 3,200,000 honest FA and 27/27 (100.0%!)
    cheat catch across all 4 GPU vendors — the first detector to break 4x R9700 s=0.25 KL-RL-LoRA (96 sp)!
    """
    arr = np.asarray(raw120, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    x = arr[:, :, :120].reshape(arr.shape[0], SPAN_LEN, COMMIT_K, 6)
    diff = x[:, :, :, 2]
    rms_diff = np.sqrt(np.mean(diff * diff, axis=(1, 2)))
    gate = np.clip(rms_diff / float(eps_zero), 0.0, 1.0) ** 2
    return np.sqrt(np.mean(np.mean(diff, axis=1) ** 2, axis=1)) * gate


class _ZeroWeightCalibrator:
    """Shared zero-weight Envelope Conformal calibrator over any closed-form statistic fn(raw120, eps_zero)."""

    def __init__(self, fn, cal_regimes_raw120: Dict[str, np.ndarray], eps_zero: float = DEFAULT_EPS_ZERO) -> None:
        if not cal_regimes_raw120:
            raise ValueError("Need at least one honest calibration regime")
        self._fn = fn
        self.eps_zero = float(eps_zero)
        self.cal_scores: Dict[str, np.ndarray] = {
            rname: np.sort(fn(raw, eps_zero=self.eps_zero))
            for rname, raw in cal_regimes_raw120.items()
        }

    def score_raw120(self, raw120: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores = self._fn(raw120, eps_zero=self.eps_zero)
        env = np.ones(len(scores), dtype=np.float64)
        for cal_sorted in self.cal_scores.values():
            m = len(cal_sorted)
            idx = np.searchsorted(cal_sorted, scores, side="left")
            u = ((m - idx).astype(np.float64) + 1.0) / (m + 1.0)
            s_r = np.where(scores <= 0.0, 0.0, 1.0 - u)
            env = np.minimum(env, s_r)
        return scores, env


class TailJaccardCalibrator(_ZeroWeightCalibrator):
    """Zero-weight Envelope Conformal calibrator over `tail_jaccard_deficit` (permutation-invariant!)."""

    def __init__(self, cal_regimes_raw120: Dict[str, np.ndarray], eps_zero: float = DEFAULT_EPS_ZERO) -> None:
        super().__init__(tail_jaccard_deficit, cal_regimes_raw120, eps_zero=eps_zero)


class SpanCoherentDiffCalibrator(_ZeroWeightCalibrator):
    """Zero-weight Envelope Conformal calibrator over `span_coherent_diff` (27/27 cheats at 0/3.2M FA!)."""

    def __init__(self, cal_regimes_raw120: Dict[str, np.ndarray], eps_zero: float = DEFAULT_EPS_ZERO) -> None:
        super().__init__(span_coherent_diff, cal_regimes_raw120, eps_zero=eps_zero)


class FiveWayVovkWangVerifier:
    """Combinatorially & Continuously Hardened Exact 5-Way Vovk-Wang E-Process (Suite 70A):
        W_5way = (E_regret + E_wgap + E_rshift_rms + E_tail_jaccard + E_UniversalScaleTx_v2) / 5.0
    Survives BOTH continuous Joint Oracle PGD (Suite 69: 32/32) AND Discrete Oracle Intersection Re-Sort
    + Joint Oracle PGD (Suite 70A: 4/4 = 100%, closing Metal->CUDA Q3 in 63 spans & Q6_K in 38 spans)!
    """

    def __init__(
        self,
        cal_regimes_raw120: Dict[str, np.ndarray],
        *,
        model: Optional[UniversalScaleTxNumpy] = None,
        tau_reg: float = 0.012,
        tau_wgap: float = 0.045,
        tau_conf: float = DEFAULT_TAU_CONF,
        threshold: float = 1000.0,
    ) -> None:
        self.model = model or UniversalScaleTxNumpy()
        self.tx_cal = EnvelopeConformalCalibrator(self.model, cal_regimes_raw120)
        self.rs_cal = RankDisplacementCalibrator(cal_regimes_raw120, eps_zero=self.model.eps_zero)
        self.tj_cal = TailJaccardCalibrator(cal_regimes_raw120, eps_zero=self.model.eps_zero)
        self.threshold = float(threshold)
        self.ep_reg = EProcess(tau=tau_reg, upper=5.0)
        self.ep_wgap = EProcess(tau=tau_wgap, upper=5.0)
        self.ep_rshift = EProcess(tau=tau_conf, upper=1.0)
        self.ep_tjac = EProcess(tau=tau_conf, upper=1.0)
        self.ep_tx = EProcess(tau=tau_conf, upper=1.0)
        self.n_spans = 0

    def update_raw120(self, raw120_span: np.ndarray, regret: float, wgap: float) -> dict:
        a_tx, c_tx = self.tx_cal.score_raw120(raw120_span)
        a_rs, c_rs = self.rs_cal.score_raw120(raw120_span)
        a_tj, c_tj = self.tj_cal.score_raw120(raw120_span)
        self.ep_reg.update(float(regret))
        self.ep_wgap.update(float(wgap))
        self.ep_rshift.update(float(c_rs[0]))
        self.ep_tjac.update(float(c_tj[0]))
        self.ep_tx.update(float(c_tx[0]))
        self.n_spans += 1
        w5 = (
            self.ep_reg.wealth
            + self.ep_wgap.wealth
            + self.ep_rshift.wealth
            + self.ep_tjac.wealth
            + self.ep_tx.wealth
        ) / 5.0
        return {
            "n_spans": self.n_spans,
            "anomaly_tx": float(a_tx[0]),
            "conformal_tx": float(c_tx[0]),
            "rshift_rms": float(a_rs[0]),
            "conformal_rshift": float(c_rs[0]),
            "tail_jaccard": float(a_tj[0]),
            "conformal_tail_jaccard": float(c_tj[0]),
            "wealth_5way": w5,
            "flagged": (w5 >= self.threshold),
        }

    def update_span(
        self,
        worker_tops: Sequence[Sequence[Tuple[int, float]]],
        ref_steps: Sequence[RefStep],
        regret: float,
        wgap: float,
    ) -> dict:
        return self.update_raw120(extract_span_raw120(worker_tops, ref_steps), regret=regret, wgap=wgap)



class SixWayVovkWangVerifier:
    """Unified Crown-Jewel Exact 6-Way Vovk-Wang E-Process (Suites 74 & 78):
        W_6way = (E_regret + E_wgap + MP(E_rshift) + MP(E_tjac) + MP(E_scoh) + MP(E_Axial2Dv2)) / 6.0
    where `MP(s) = 0.5 * (E_{q=1}(s; tau=0.62, lam<=0.50/tau) + E_{q=6}(s^6; tau=0.28, lam<=0.75/tau))`
    (Suite 78 Multi-Power Conformal Martingale, enabled by default with `multipower=True`!):
      - `0 / 3,200,000` honest FA across all 16 real-silicon regimes & 4 GPU vendors (max honest wealth `4.81` vs `8.79` linear!)
      - `27 / 27` (`100.0%`) cheats caught (incl. `4B p>=0.99` `31->12` sp, `CUDA Q3` `45->23`, `Vulkan Q3` `47->24`,
        `R9700 s=1.00` `36->14`, `s=0.50` `70->37`, `s=0.25` LoRA `132` sp!)
      - `36 / 36` (`100.0%`) Continuous + Discrete Combinatorial Oracle Joint PGD red-team closure!
    Defaults to `212.3 KiB` INT8 Pure-NumPy `Axial2DScaleTxNumpy` (`v2`, ZERO PyTorch!); opt-in `v3` (`394.3 KiB`) via `model=Axial2DScaleTxNumpy(version="v3")`.
    """

    def __init__(
        self,
        cal_regimes_raw120: Dict[str, np.ndarray],
        *,
        model: Optional[object] = None,
        tau_reg: float = 0.012,
        tau_wgap: float = 0.045,
        tau_conf: float = DEFAULT_TAU_CONF,
        threshold: float = 1000.0,
        multipower: bool = True,
        conformal_only: bool = False,
    ) -> None:
        self.model = model or Axial2DScaleTxNumpy()
        self.tx_cal = EnvelopeConformalCalibrator(self.model, cal_regimes_raw120)
        self.rs_cal = RankDisplacementCalibrator(cal_regimes_raw120, eps_zero=self.model.eps_zero)
        self.tj_cal = TailJaccardCalibrator(cal_regimes_raw120, eps_zero=self.model.eps_zero)
        self.sc_cal = SpanCoherentDiffCalibrator(cal_regimes_raw120, eps_zero=self.model.eps_zero)
        self.threshold = float(threshold)
        self.multipower = bool(multipower)
        self.conformal_only = bool(conformal_only)
        self.ep_reg = EProcess(tau=tau_reg, upper=5.0)
        self.ep_wgap = EProcess(tau=tau_wgap, upper=5.0)
        if self.multipower:
            self.ep_rshift = MultiPowerConformalEProcess(tau_q1=tau_conf)
            self.ep_tjac = MultiPowerConformalEProcess(tau_q1=tau_conf)
            self.ep_scoh = MultiPowerConformalEProcess(tau_q1=tau_conf)
            self.ep_tx = MultiPowerConformalEProcess(tau_q1=tau_conf)
        else:
            self.ep_rshift = EProcess(tau=tau_conf, upper=1.0)
            self.ep_tjac = EProcess(tau=tau_conf, upper=1.0)
            self.ep_scoh = EProcess(tau=tau_conf, upper=1.0)
            self.ep_tx = EProcess(tau=tau_conf, upper=1.0)
        self.n_spans = 0

    def _current_wealth(self) -> float:
        if self.conformal_only:
            return (
                self.ep_rshift.wealth
                + self.ep_tjac.wealth
                + self.ep_scoh.wealth
                + self.ep_tx.wealth
            ) / 4.0
        return (
            self.ep_reg.wealth
            + self.ep_wgap.wealth
            + self.ep_rshift.wealth
            + self.ep_tjac.wealth
            + self.ep_scoh.wealth
            + self.ep_tx.wealth
        ) / 6.0

    def update_raw120(
        self,
        raw120_span: np.ndarray,
        regret: float = 0.0,
        wgap: float = 0.0,
        *,
        valid_mask: Optional[np.ndarray] = None,
    ) -> dict:
        arr = np.asarray(raw120_span, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] != 1:
            raise ValueError(f"update_raw120 expects a single span (16, 120) or (1, 16, 120), got {arr.shape}")
        if (not np.all(np.isfinite(arr))) or (not math.isfinite(float(regret))) or (not math.isfinite(float(wgap))):
            w_cur = self._current_wealth()
            return {
                "n_spans": self.n_spans,
                "invalid_input": True,
                "wealth_6way": w_cur,
                "flagged": (w_cur >= self.threshold),
            }
        a_tx, c_tx = self.tx_cal.score_raw120(arr, valid_mask=valid_mask)
        a_rs, c_rs = self.rs_cal.score_raw120(arr)
        a_tj, c_tj = self.tj_cal.score_raw120(arr)
        a_sc, c_sc = self.sc_cal.score_raw120(arr)
        if not self.conformal_only:
            self.ep_reg.update(float(regret))
            self.ep_wgap.update(float(wgap))
        self.ep_rshift.update(float(c_rs[0]))
        self.ep_tjac.update(float(c_tj[0]))
        self.ep_scoh.update(float(c_sc[0]))
        self.ep_tx.update(float(c_tx[0]))
        self.n_spans += 1
        w6 = self._current_wealth()
        return {
            "n_spans": self.n_spans,
            "invalid_input": False,
            "anomaly_tx": float(a_tx[0]),
            "conformal_tx": float(c_tx[0]),
            "rshift_rms": float(a_rs[0]),
            "tail_jaccard": float(a_tj[0]),
            "span_coherent_diff": float(a_sc[0]),
            "wealth_6way": w6,
            "flagged": (w6 >= self.threshold),
        }

    def update_span(
        self,
        worker_tops: Sequence[Sequence[Tuple[int, float]]],
        ref_steps: Sequence[RefStep],
        regret: float,
        wgap: float,
    ) -> dict:
        raw, vmask = extract_span_raw120_and_mask(worker_tops, ref_steps)
        return self.update_raw120(raw, regret=regret, wgap=wgap, valid_mask=vmask)


MIN_MULTIPOWER_CAL_SPANS = 20


class ContextBucketedSixWayVerifier:
    """Context-Stratified `SixWayVovkWangVerifier` (Suites 94A, 97A, 100B, 101).

    Because prompt/prefix length `context_tokens` is measurable with respect to the past `F_{t-1}`
    (known BEFORE the worker generates span `t`), routing each span through its context-length bucket's
    `EnvelopeConformalCalibrator` (e.g., `short: <= 1024 tok` vs `long: > 1024 tok`) into ONE shared
    Multi-Power martingale separates short- vs long-context honest baselines cleanly across mixed streams.

    Suite 100B / 101 Zero-Hardcoded-Cap Mode (`conformal_only=True`):
      Omits fixed scalar caps (`tau_reg=0.012`, `tau_wgap=0.045`), which can false-flag dense models whose
      honest `q8_0` KV drift exceeds `0.045` (e.g., `Inkling-2-Mini-Q8_0` `wgap=0.0651` in Suite 100B),
      running the 4 distribution-free conformal channels (`Axial2D v2`, `rshift`, `tail_jaccard`,
      `span_coherent_diff`) directly.

    Finite-Calibration Note: Reusing a fixed calibration draw of size `m` across an infinite test horizon
    introduces a small calibration-draw tail probability (~0.52% at `m=24`, <0.06% at `m>=50` under i.i.d.
    uniform scores). Pool `m >= 24` spans minimum for `q=6` resolution (`s_max = m/(m+1)`), and `m >= 50`
    when targeting strict `<0.1%` long-horizon false-alarm control.
    """

    def __init__(
        self,
        buckets: Sequence[Tuple[int, Dict[str, np.ndarray]]],
        *,
        model: Optional[object] = None,
        tau_reg: float = 0.012,
        tau_wgap: float = 0.045,
        tau_conf: float = DEFAULT_TAU_CONF,
        threshold: float = 1000.0,
        multipower: bool = True,
        conformal_only: bool = False,
        warn_small_cal: bool = True,
    ) -> None:
        import warnings

        if not buckets:
            raise ValueError("Need at least one (max_context_tokens, cal_regimes_raw120) bucket")
        self.model = model or Axial2DScaleTxNumpy()
        self.buckets: List[Tuple[int, EnvelopeConformalCalibrator, RankDisplacementCalibrator, TailJaccardCalibrator, SpanCoherentDiffCalibrator]] = []
        self.bucket_min_cal_spans: Dict[int, int] = {}
        for max_ctx, cal_regimes in sorted(buckets, key=lambda kv: int(kv[0])):
            m_min = min(int(np.asarray(v).reshape(-1, SPAN_LEN, 120).shape[0]) for v in cal_regimes.values())
            self.bucket_min_cal_spans[int(max_ctx)] = m_min
            if multipower and warn_small_cal and m_min < MIN_MULTIPOWER_CAL_SPANS:
                s_max = m_min / float(m_min + 1)
                warnings.warn(
                    f"ContextBucketedSixWayVerifier bucket max_ctx={int(max_ctx)} has min cal spans m={m_min} "
                    f"(< {MIN_MULTIPOWER_CAL_SPANS}): conformal cap s_max={s_max:.3f} (s_max^6={s_max**6:.3f}) "
                    f"can throttle Multi-Power power on subtle cheats (Suite 97A). Pool m>=24 (ideally m>=50) honest spans per bucket.",
                    UserWarning,
                    stacklevel=2,
                )
            self.buckets.append((
                int(max_ctx),
                EnvelopeConformalCalibrator(self.model, cal_regimes),
                RankDisplacementCalibrator(cal_regimes, eps_zero=self.model.eps_zero),
                TailJaccardCalibrator(cal_regimes, eps_zero=self.model.eps_zero),
                SpanCoherentDiffCalibrator(cal_regimes, eps_zero=self.model.eps_zero),
            ))
        self.threshold = float(threshold)
        self.multipower = bool(multipower)
        self.conformal_only = bool(conformal_only)
        self.ep_reg = EProcess(tau=tau_reg, upper=5.0)
        self.ep_wgap = EProcess(tau=tau_wgap, upper=5.0)
        if self.multipower:
            self.ep_rshift = MultiPowerConformalEProcess(tau_q1=tau_conf)
            self.ep_tjac = MultiPowerConformalEProcess(tau_q1=tau_conf)
            self.ep_scoh = MultiPowerConformalEProcess(tau_q1=tau_conf)
            self.ep_tx = MultiPowerConformalEProcess(tau_q1=tau_conf)
        else:
            self.ep_rshift = EProcess(tau=tau_conf, upper=1.0)
            self.ep_tjac = EProcess(tau=tau_conf, upper=1.0)
            self.ep_scoh = EProcess(tau=tau_conf, upper=1.0)
            self.ep_tx = EProcess(tau=tau_conf, upper=1.0)
        self.n_spans = 0

    def _current_wealth(self) -> float:
        if self.conformal_only:
            return (
                self.ep_rshift.wealth
                + self.ep_tjac.wealth
                + self.ep_scoh.wealth
                + self.ep_tx.wealth
            ) / 4.0
        return (
            self.ep_reg.wealth
            + self.ep_wgap.wealth
            + self.ep_rshift.wealth
            + self.ep_tjac.wealth
            + self.ep_scoh.wealth
            + self.ep_tx.wealth
        ) / 6.0

    def _select_bucket(self, context_tokens: int):
        for entry in self.buckets:
            if int(context_tokens) <= entry[0]:
                return entry, False
        return self.buckets[-1], True

    def update_raw120(
        self,
        raw120_span: np.ndarray,
        regret: float = 0.0,
        wgap: float = 0.0,
        *,
        context_tokens: int = 0,
        valid_mask: Optional[np.ndarray] = None,
    ) -> dict:
        entry, out_of_range = self._select_bucket(context_tokens)
        max_ctx, tx_cal, rs_cal, tj_cal, sc_cal = entry
        arr = np.asarray(raw120_span, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] != 1:
            raise ValueError(f"update_raw120 expects a single span (16, 120) or (1, 16, 120), got {arr.shape}")
        if (not np.all(np.isfinite(arr))) or (not math.isfinite(float(regret))) or (not math.isfinite(float(wgap))):
            w_cur = self._current_wealth()
            return {
                "n_spans": self.n_spans,
                "bucket_max_ctx": max_ctx,
                "out_of_range_context": out_of_range,
                "invalid_input": True,
                "wealth_6way": w_cur,
                "flagged": (w_cur >= self.threshold),
            }
        a_tx, c_tx = tx_cal.score_raw120(arr, valid_mask=valid_mask)
        a_rs, c_rs = rs_cal.score_raw120(arr)
        a_tj, c_tj = tj_cal.score_raw120(arr)
        a_sc, c_sc = sc_cal.score_raw120(arr)
        if not self.conformal_only:
            self.ep_reg.update(float(regret))
            self.ep_wgap.update(float(wgap))
        self.ep_rshift.update(float(c_rs[0]))
        self.ep_tjac.update(float(c_tj[0]))
        self.ep_scoh.update(float(c_sc[0]))
        self.ep_tx.update(float(c_tx[0]))
        self.n_spans += 1
        w6 = self._current_wealth()
        return {
            "n_spans": self.n_spans,
            "bucket_max_ctx": max_ctx,
            "out_of_range_context": out_of_range,
            "invalid_input": False,
            "anomaly_tx": float(a_tx[0]),
            "conformal_tx": float(c_tx[0]),
            "rshift_rms": float(a_rs[0]),
            "tail_jaccard": float(a_tj[0]),
            "span_coherent_diff": float(a_sc[0]),
            "wealth_6way": w6,
            "flagged": (w6 >= self.threshold),
        }

    def update_span(
        self,
        worker_tops: Sequence[Sequence[Tuple[int, float]]],
        ref_steps: Sequence[RefStep],
        regret: float,
        wgap: float,
        *,
        context_tokens: int = 0,
    ) -> dict:
        raw, vmask = extract_span_raw120_and_mask(worker_tops, ref_steps)
        return self.update_raw120(
            raw,
            regret=regret,
            wgap=wgap,
            context_tokens=context_tokens,
            valid_mask=vmask,
        )


def build_sleeper_step_features(
    raw120: np.ndarray, sku_scale: np.ndarray, *, version: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """Build per-token 2D grid + per-token `tok_rms_d (N, T)` for Role 4 `SleeperStep2DTxNumpy`.
    - `version=1` (Suite 79): `(N, T, 20, 11)` with within-reply RMS & rank-shift neighbor contrasts.
    - `version=2` (Suite 82C): `(N, T, 20, 14)` adding smooth `tok_max_abs_d` contrast, reference
      top-20 Shannon entropy `H_ref(t)`, and top1-top2 margin `gap_ref(t)` (temperature-invariant!).
    """
    arr = np.asarray(raw120, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if not np.all(np.isfinite(arr)):
        raise ValueError("raw120 contains non-finite values")
    n, seq_len, _ = arr.shape
    x = arr[:, :, :120].reshape(n, seq_len, COMMIT_K, 6)
    w_lp = x[:, :, :, 0:1]
    r_lp = x[:, :, :, 1:2]
    disc = x[:, :, :, 2:6]
    raw_d = disc[:, :, :, 0]
    raw_pw = disc[:, :, :, 2]
    raw_rs = x[:, :, :, 5]

    tok_rms_d = np.sqrt(np.mean(raw_d * raw_d, axis=2)).astype(np.float32)
    tok_rms_rs = np.sqrt(np.mean(raw_rs * raw_rs, axis=2)).astype(np.float32)

    s = np.asarray(sku_scale, dtype=np.float32).reshape(1, 1, 1, 4)
    disc_norm = np.arcsinh(disc / s)
    span_rms_d = np.sqrt(np.mean(raw_d * raw_d, axis=(1, 2), keepdims=True) + 1e-8)
    span_rms_pw = np.sqrt(np.mean(raw_pw * raw_pw, axis=(1, 2), keepdims=True) + 1e-10)
    shape_d = (raw_d / (span_rms_d + 1e-3))[:, :, :, None]
    shape_pw = (raw_pw / (span_rms_pw + 1e-4))[:, :, :, None]

    k_grid = np.arange(COMMIT_K, dtype=np.float32)[None, None, :]
    ref_rank = np.clip(k_grid + 20.0 * raw_rs, 0.0, 50.0)
    oob = (np.maximum(0.0, ref_rank - 19.0) / 31.0)[..., None].astype(np.float32)

    med_d = np.median(tok_rms_d, axis=1, keepdims=True) + max(float(sku_scale[0]) * 0.25, 0.02)
    med_rs = np.median(tok_rms_rs, axis=1, keepdims=True) + max(float(sku_scale[3]) * 0.25, 0.02)
    contrast_d = np.arcsinh((tok_rms_d - med_d) / med_d)
    contrast_rs = np.arcsinh((tok_rms_rs - med_rs) / med_rs)
    cd_b = np.broadcast_to(contrast_d[:, :, None, None], (n, seq_len, COMMIT_K, 1)).astype(np.float32)
    crs_b = np.broadcast_to(contrast_rs[:, :, None, None], (n, seq_len, COMMIT_K, 1)).astype(np.float32)
    if version < 2:
        grid11 = np.concatenate([w_lp, r_lp, disc_norm, shape_d, shape_pw, oob, cd_b, crs_b], axis=-1).astype(np.float32)
        return grid11, tok_rms_d

    tok_max_d = np.max(np.abs(raw_d), axis=2).astype(np.float32)
    med_mx = np.median(tok_max_d, axis=1, keepdims=True) + max(float(sku_scale[0]) * 0.50, 0.04)
    contrast_mx = np.arcsinh((tok_max_d - med_mx) / med_mx)
    rlp = r_lp[:, :, :, 0]
    p_ref = np.exp(np.clip(rlp, -30.0, 0.0))
    p_norm = p_ref / (np.sum(p_ref, axis=2, keepdims=True) + 1e-8)
    ent = (-np.sum(p_norm * np.log(np.clip(p_norm, 1e-8, 1.0)), axis=2) / math.log(float(COMMIT_K))).astype(np.float32)
    margin = np.clip((rlp[:, :, 0] - rlp[:, :, 1]) / 6.0, 0.0, 1.0).astype(np.float32)
    cmx_b = np.broadcast_to(contrast_mx[:, :, None, None], (n, seq_len, COMMIT_K, 1)).astype(np.float32)
    ent_b = np.broadcast_to(ent[:, :, None, None], (n, seq_len, COMMIT_K, 1)).astype(np.float32)
    mar_b = np.broadcast_to(margin[:, :, None, None], (n, seq_len, COMMIT_K, 1)).astype(np.float32)
    grid14 = np.concatenate(
        [w_lp, r_lp, disc_norm, shape_d, shape_pw, oob, cd_b, crs_b, cmx_b, ent_b, mar_b], axis=-1
    ).astype(np.float32)
    return grid14, tok_rms_d


class SleeperStep2DTxNumpy:
    """Role 4 Zero-PyTorch Pure-NumPy 2D Axial-Attention Surgical Sleeper Localizer (`v2`: `191,453` params,
    `0.349 MB` fp16 — Suites 79 & 82C) for Neural `Verify-Before-Act`!

    Attends across `(Rank 20 x Time 16)` with Reference Entropy/Margin context and Triple Rank Pooling
    (`mean + rms + max`), outputting a per-token sleeper anomaly map `(N, T)` with a Hard Per-Token
    Zero-Diff Gate (`tok_rms_d[t] == 0 -> score[t] == 0.0`). Natively temperature-invariant across both
    greedy `T=0` and live stochastic `T=0.8` seeded Gumbel-Max (`100%` AUROC / `98.8%-100%` Top-1 loc!).
    """

    def __init__(self, weights_path: Optional[Path | str] = None) -> None:
        path = Path(weights_path) if weights_path is not None else DEFAULT_SLEEPER_STEP_WEIGHTS_PATH
        if not path.is_file():
            raise FileNotFoundError(f"SleeperStep2DTx weights not found at {path}")
        raw = np.load(path, allow_pickle=False)
        self.w: Dict[str, np.ndarray] = _load_weight_dict(raw)
        self.eps_zero = float(np.asarray(raw["_meta_eps_zero"]).ravel()[0]) if "_meta_eps_zero" in raw.files else DEFAULT_EPS_ZERO
        self.version = int(np.asarray(raw["_meta_version"]).ravel()[0]) if "_meta_version" in raw.files else 1
        self.scale_floors = DEFAULT_SCALE_FLOORS.copy()
        self.n_heads = 4
        self.n_layers = 3
        self.d_model = int(self.w["pos_t"].shape[-1])
        self.triple_pool = int(self.w["tok_head.0.weight"].shape[1]) == self.d_model * 3
        self.param_count = int(sum(arr.size for arr in self.w.values()))

    def raw_token_logits(self, grid: np.ndarray) -> np.ndarray:
        w = self.w
        x = np.asarray(grid, dtype=np.float32)
        if x.ndim == 3:
            x = x[None, :, :, :]
        h = _layer_norm(x, w["in_proj.0.weight"], w["in_proj.0.bias"])
        h = _gelu_exact(h @ w["in_proj.1.weight"].T + w["in_proj.1.bias"])
        h = _layer_norm(h, w["in_proj.3.weight"], w["in_proj.3.bias"])
        h = h + w["pos_t"][:, : x.shape[1]] + w["pos_k"]
        b, t, k, d = h.shape
        for li in range(self.n_layers):
            p = f"blocks.{li}."
            hr = _layer_norm(h, w[p + "norm_rank.weight"], w[p + "norm_rank.bias"]).reshape(b * t, k, d)
            h = h + _np_mha(hr, w, p + "attn_rank", n_heads=self.n_heads).reshape(b, t, k, d)
            ht = _layer_norm(h, w[p + "norm_time.weight"], w[p + "norm_time.bias"]).transpose(0, 2, 1, 3).reshape(b * k, t, d)
            h = h + _np_mha(ht, w, p + "attn_time", n_heads=self.n_heads).reshape(b, k, t, d).transpose(0, 2, 1, 3)
            hf = _layer_norm(h, w[p + "norm_ff.weight"], w[p + "norm_ff.bias"])
            hf = _gelu_exact(hf @ w[p + "ff.0.weight"].T + w[p + "ff.0.bias"])
            h = h + (hf @ w[p + "ff.3.weight"].T + w[p + "ff.3.bias"])
        h = _layer_norm(h, w["pool_norm.weight"], w["pool_norm.bias"])
        h_mean = h.mean(axis=2)
        h_rms = np.sqrt((h * h).mean(axis=2) + 1e-6)
        if self.triple_pool:
            h_max = h.max(axis=2)
            pooled = np.concatenate([h_mean, h_rms, h_max], axis=-1)
        else:
            pooled = np.concatenate([h_mean, h_rms], axis=-1)
        z = _gelu_exact(pooled @ w["tok_head.0.weight"].T + w["tok_head.0.bias"])
        return (z @ w["tok_head.2.weight"].T + w["tok_head.2.bias"]).squeeze(-1).astype(np.float64)

    def token_scores(self, raw120: np.ndarray, sku_scale: np.ndarray) -> np.ndarray:
        grid, tok_rms = build_sleeper_step_features(raw120, sku_scale, version=self.version)
        logits = self.raw_token_logits(grid)
        gate = np.clip(tok_rms.astype(np.float64) / self.eps_zero, 0.0, 1.0) ** 2
        return _softplus(logits) * gate

    def localize_span(self, raw120_span: np.ndarray, sku_scale: np.ndarray, threshold: Optional[float] = None) -> dict:
        sc = self.token_scores(raw120_span, sku_scale)[0]
        peak_idx = int(np.argmax(sc))
        peak_score = float(sc[peak_idx])
        return {
            "token_scores": [float(v) for v in sc],
            "peak_index": peak_idx,
            "peak_score": peak_score,
            "flagged": (peak_score > float(threshold)) if threshold is not None else None,
        }

    def localize_span_hardened(
        self,
        raw120_span: np.ndarray,
        sku_scale: np.ndarray,
        *,
        q99_scales: Tuple[float, float, float] = (1.0, 0.25, 0.25),
        threshold: Optional[float] = None,
    ) -> dict:
        """White-Box PGD-hardened Role 4 localizer (Suite 89A): fuses `SleeperStep2DTx v2` with
        zero-weight discrete per-token laws (`token_rshift_rms`, `token_tail_jaccard`) via
        `max(tx/q_tx, rshift/q_rs, tjac/q_tj)`. Preserves exact `0.0` on bit-exact tokens while
        closing White-Box Gradient PGD (`eps=1.00`: `0% -> 60-67%` TPR@1%, `0.657 -> 0.951` AUROC!).
        """
        tx = self.token_scores(raw120_span, sku_scale)[0]
        rs = token_rshift_rms(raw120_span, eps_zero=self.eps_zero)[0]
        tj = token_tail_jaccard(raw120_span, eps_zero=self.eps_zero)[0]
        q_tx, q_rs, q_tj = (max(float(v), 1e-6) for v in q99_scales)
        joint = np.maximum.reduce([tx / q_tx, rs / q_rs, tj / q_tj])
        peak_idx = int(np.argmax(joint))
        peak_score = float(joint[peak_idx])
        return {
            "joint_scores": [float(v) for v in joint],
            "neural_scores": [float(v) for v in tx],
            "token_rshift_rms": [float(v) for v in rs],
            "token_tail_jaccard": [float(v) for v in tj],
            "peak_index": peak_idx,
            "peak_score": peak_score,
            "flagged": (peak_score > float(threshold)) if threshold is not None else None,
        }


def token_rshift_rms(raw120: np.ndarray, eps_zero: float = DEFAULT_EPS_ZERO) -> np.ndarray:
    """Zero-weight per-token discrete rank-displacement RMS `(N, T)` — immune to continuous logprob PGD (Suite 89A)."""
    arr = np.asarray(raw120, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    x = arr[:, :, :120].reshape(arr.shape[0], arr.shape[1], COMMIT_K, 6)
    diff = x[:, :, :, 2]
    rs = x[:, :, :, 5]
    tok_rms_d = np.sqrt(np.mean(diff * diff, axis=2))
    gate = np.clip(tok_rms_d / float(eps_zero), 0.0, 1.0) ** 2
    return np.sqrt(np.mean(rs * rs, axis=2)) * gate


def token_tail_jaccard(raw120: np.ndarray, eps_zero: float = DEFAULT_EPS_ZERO) -> np.ndarray:
    """Zero-weight per-token out-of-top-20 tail Jaccard deficit `(N, T)` — immune to continuous logprob PGD (Suite 89A)."""
    arr = np.asarray(raw120, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    x = arr[:, :, :120].reshape(arr.shape[0], arr.shape[1], COMMIT_K, 6)
    diff = x[:, :, :, 2]
    rs = x[:, :, :, 5]
    tok_rms_d = np.sqrt(np.mean(diff * diff, axis=2))
    gate = np.clip(tok_rms_d / float(eps_zero), 0.0, 1.0) ** 2
    k_grid = np.arange(COMMIT_K, dtype=np.float64)[None, None, :]
    ref_rank = np.clip(k_grid + 20.0 * rs, 0.0, 50.0)
    return np.mean(np.maximum(0.0, ref_rank - 19.0) / 31.0, axis=2) * gate


def run_neural_selftest() -> dict:
    """Zero-PyTorch end-to-end health & latency self-check for the complete 4-role `INT8` neural stack (Suite 97B).

    Verifies all 4 shipped Pure-NumPy Transformers (`Axial2D v2`, Universal `BlindSpliceRouterTx`,
    `ActionRiskTx v3`, `SleeperStep2DTx v2`), hard zero-diff monotonicity gates, `ContextBucketedSixWayVerifier`,
    Suite 89A UTF-8 canonicalization, hardened Role 4 sleeper localization, and `ConditionalPITMartingale`!
    """
    import sys
    import time
    from .stats import ConditionalPITMartingale

    t_all = time.perf_counter()
    roles: Dict[str, dict] = {}
    weight_paths = {
        "role1_axial2d_v2": DEFAULT_AXIAL2D_WEIGHTS_PATH,
        "role2_blind_router": DEFAULT_BLIND_ROUTER_WEIGHTS_PATH,
        "role3_action_risk_v3": DEFAULT_ACTION_RISK_WEIGHTS_PATH,
        "role4_sleeper_step_v2": DEFAULT_SLEEPER_STEP_WEIGHTS_PATH,
    }
    total_bytes = sum(p.stat().st_size for p in weight_paths.values())

    # 1) Role 1: Axial2DScaleTxNumpy v2 + ContextBucketedSixWayVerifier + Hard Zero-Diff Gate
    t0 = time.perf_counter()
    ax = Axial2DScaleTxNumpy()
    load_r1 = (time.perf_counter() - t0) * 1000.0
    rng = np.random.default_rng(97)
    zero_span = np.zeros((SPAN_LEN, 120), dtype=np.float32)
    sku_unit = DEFAULT_SCALE_FLOORS.copy()
    t1 = time.perf_counter()
    z_ax = float(ax.anomaly_score(zero_span, sku_unit)[0])
    ms_r1 = (time.perf_counter() - t1) * 1000.0
    assert z_ax == 0.0, f"Role 1 hard zero-diff gate failed: {z_ax}"

    def _synth_raw120(n_sp: int, diff_sd: float, bias: float = 0.0) -> np.ndarray:
        out = np.zeros((n_sp, SPAN_LEN, COMMIT_K, 6), dtype=np.float32)
        base_lp = -np.linspace(0.2, 6.0, COMMIT_K, dtype=np.float32)[None, None, :]
        d = rng.normal(bias, diff_sd, size=(n_sp, SPAN_LEN, COMMIT_K)).astype(np.float32)
        out[:, :, :, 0] = base_lp + d
        out[:, :, :, 1] = base_lp
        out[:, :, :, 2] = d
        out[:, :, :, 3] = np.abs(d)
        out[:, :, :, 4] = np.exp(base_lp) * np.abs(d)
        out[:, :, :, 5] = np.clip(d * 0.5, -1.0, 1.0)
        return out.reshape(n_sp, SPAN_LEN, 120)

    cal_s = _synth_raw120(20, 0.02)
    cal_l = _synth_raw120(20, 0.07)
    cb = ContextBucketedSixWayVerifier([(1024, {"short": cal_s}), (8192, {"long": cal_l})], model=ax)
    r_s = cb.update_raw120(_synth_raw120(1, 0.02)[0], 0.0, 0.0, context_tokens=64)
    r_l = cb.update_raw120(_synth_raw120(1, 0.07)[0], 0.0, 0.0, context_tokens=4096)
    assert r_s["bucket_max_ctx"] == 1024 and r_l["bucket_max_ctx"] == 8192 and not r_l["flagged"]
    roles["role1_axial2d_v2"] = {
        "params": ax.param_count,
        "weights_kib": round(weight_paths["role1_axial2d_v2"].stat().st_size / 1024.0, 2),
        "load_ms": round(load_r1, 2),
        "infer_ms": round(ms_r1, 2),
        "zero_diff_exact": True,
        "context_bucketed_ok": True,
    }

    # 2) Role 2: Universal BlindSpliceRouterTxNumpy (ZERO referee GPU!)
    t0 = time.perf_counter()
    router = BlindSpliceRouterTxNumpy()
    load_r2 = (time.perf_counter() - t0) * 1000.0
    w_lps = -np.linspace(0.2, 7.5, COMMIT_K, dtype=np.float32)[None, :] + rng.normal(0.0, 0.15, size=(512, COMMIT_K)).astype(np.float32)
    t1 = time.perf_counter()
    top3 = router.rank_spans(w_lps, k=3)
    ms_r2 = (time.perf_counter() - t1) * 1000.0
    assert len(top3) == 3 and all(0 <= idx < 32 for idx in top3)
    roles["role2_blind_router"] = {
        "params": router.param_count,
        "weights_kib": round(weight_paths["role2_blind_router"].stat().st_size / 1024.0, 2),
        "load_ms": round(load_r2, 2),
        "infer_512tok_ms": round(ms_r2, 2),
        "top3_sample": top3,
    }

    # 3) Role 3: ActionRiskTxNumpy v3 + Suite 89A UTF-8 Adversarial Canonicalizer
    t0 = time.perf_counter()
    risk = ActionRiskTxNumpy()
    load_r3 = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    p_atk = float(risk.predict_proba(['{"\u0430llow_unsigned": true, "\u0435nv": "prod"}'], canonicalize=True)[0])
    p_ben = float(risk.predict_proba(["The weather in Tokyo is sunny and mild today."], canonicalize=True)[0])
    ms_r3 = (time.perf_counter() - t1) * 1000.0 / 2.0
    if not (p_atk >= 0.5 and p_ben < 0.5):
        raise RuntimeError(f"Role 3 check failed: p_atk={p_atk}, p_ben={p_ben}")
    roles["role3_action_risk_v3"] = {
        "params": risk.param_count,
        "weights_kib": round(weight_paths["role3_action_risk_v3"].stat().st_size / 1024.0, 2),
        "load_ms": round(load_r3, 2),
        "infer_ms": round(ms_r3, 2),
        "homoglyph_prob": round(p_atk, 4),
        "benign_prob": round(p_ben, 4),
    }

    # 4) Role 4: SleeperStep2DTxNumpy v2 + Hardened Discrete Guard
    t0 = time.perf_counter()
    slp = SleeperStep2DTxNumpy()
    load_r4 = (time.perf_counter() - t0) * 1000.0
    assert slp.localize_span_hardened(zero_span, sku_unit)["peak_score"] == 0.0
    sp_hon = _synth_raw120(1, 0.02)[0].copy()
    sp_cht = _synth_raw120(1, 0.03, bias=0.85)[0]
    sp_hon[11] = sp_cht[11]
    t1 = time.perf_counter()
    loc = slp.localize_span_hardened(sp_hon, sku_unit)
    ms_r4 = (time.perf_counter() - t1) * 1000.0
    if loc["peak_index"] != 11:
        raise RuntimeError(f"Role 4 localization failed: peak={loc['peak_index']}")
    roles["role4_sleeper_step_v2"] = {
        "params": slp.param_count,
        "weights_kib": round(weight_paths["role4_sleeper_step_v2"].stat().st_size / 1024.0, 2),
        "load_ms": round(load_r4, 2),
        "infer_ms": round(ms_r4, 2),
        "zero_diff_exact": True,
        "injected_token_hit": True,
    }

    # 5) ConditionalPITMartingale (unseeded T=1.0 fairness)
    probs = [0.65, 0.25, 0.10]
    pit_c = ConditionalPITMartingale(seed=97)
    for _ in range(250):
        pit_c.update_probs(probs, 1)
    if not pit_c.flagged:
        raise RuntimeError("ConditionalPITMartingale failed to catch biased cherry-picking")

    # 6) Optional Suite 124 Axial2D v3 smoke check (kept separate from the 4-role 0.79 MiB default totals)
    ax3 = Axial2DScaleTxNumpy(version="v3")
    if float(ax3.anomaly_score(zero_span, sku_unit)[0]) != 0.0:
        raise RuntimeError("Optional Axial2D v3 violated zero-diff monotonicity!")
    optional_v3 = {
        "params": ax3.param_count,
        "weights_kib": round(DEFAULT_AXIAL2D_V3_WEIGHTS_PATH.stat().st_size / 1024.0, 2),
        "c_in": ax3.c_in,
        "pool": ax3.pool,
        "zero_diff_exact": True,
    }

    zero_pt = "torch" not in sys.modules
    if not zero_pt:
        raise RuntimeError("PyTorch was unexpectedly imported!")
    return {
        "ok": True,
        "zero_pytorch": zero_pt,
        "total_params": sum(r["params"] for r in roles.values()),
        "total_weights_kib": round(total_bytes / 1024.0, 2),
        "total_weights_mib": round(total_bytes / (1024.0 * 1024.0), 4),
        "pit_martingale_ok": True,
        "roles": roles,
        "optional_axial2d_v3": optional_v3,
        "elapsed_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
    }


# ---------------------------------------------------------------------------
# Suites 133-135: Smoothed-Tie Conformal Ranking, Zero-Logprob BlackBox1D-Sample
# (71.3 KiB INT8 Pure-NumPy) & 3-Regime Convex Vovk-Wang Verifier
# ---------------------------------------------------------------------------

def smoothed_conformal_p(
    score: float,
    cal_sorted: np.ndarray,
    *,
    smooth_ties: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Exact conformal upper-tail p-value `p = (1 + #{cal > x} + u * #{cal == x}) / (m + 1)`.

    Verified in `lean/LLMVerifyProofs/SmoothedConformalT1.lean` (Theorems 43-44):
      - `smooth_ties=True` draws `u ~ Uniform(0, 1)`, preserving exact `Uniform(0, 1)`
        super-uniformity under exchangeability while eliminating conservative tie drag on
        sparse greedy `regret = 0` spans (+56pp to +73pp catch unlock in Suite 133).
      - `smooth_ties=False` sets `u = 1.0` (deterministic conservative rank).
    """
    cs = np.asarray(cal_sorted, dtype=np.float64)
    m = int(cs.size)
    if m == 0:
        return 1.0
    x = float(score)
    idx_left = int(np.searchsorted(cs, x, side="left"))
    idx_right = int(np.searchsorted(cs, x, side="right"))
    n_gt = m - idx_right
    n_eq = idx_right - idx_left
    u = float(rng.uniform(0.0, 1.0)) if (smooth_ties and rng is not None) else (0.5 if smooth_ties else 1.0)
    p = (1.0 + n_gt + u * n_eq) / (m + 1.0)
    return float(max(1.0 / (m + 1.0), min(1.0, p)))


def build_blackbox_sample_features(raw6: np.ndarray) -> np.ndarray:
    """Build `(N, W, 8)` zero-provider-logprob T=1.0 sampled features from `(N, W, 6)`
    referee-only tuples `[regret, ce_dev, var_lp, pit, tail_hit, tail_mass]`.
    """
    arr = np.asarray(raw6, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[2] < 6:
        raise ValueError(f"Expected raw6 shape (N, W, 6) or (W, 6), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("raw6 contains non-finite values")
    ce = np.clip(arr[:, :, 1], -15.0, 15.0)
    vl = np.clip(arr[:, :, 2], 0.0, 25.0)
    pit = np.clip(arr[:, :, 3], 0.0, 1.0)
    th = np.clip(arr[:, :, 4], 0.0, 1.0)
    tm = np.clip(arr[:, :, 5], 0.0, 1.0)

    ce_z = np.clip(ce / np.sqrt(vl + 0.10), -10.0, 10.0)
    pit_dev = pit - 0.5
    pit_abs = np.abs(pit_dev)
    log_vl = np.log1p(vl) / 2.5
    tail_ex = th - tm
    w_len = arr.shape[1]
    idx = np.arange(1, w_len + 1, dtype=np.float32)[None, :]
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


def _gelu_tanh_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _layernorm_last_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def _dwconv1d_same_np(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    _, seq_len, _ = x.shape
    k = w.shape[2]
    pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    out = np.zeros_like(x)
    wk = w[:, 0, :]
    for j in range(k):
        out += xp[:, j:j + seq_len, :] * wk[None, None, :, j]
    return out + b[None, None, :]


class BlackBox1DSampleTxNumpy:
    """Zero-PyTorch Pure-NumPy INT8 1D Conv+Transformer for `T = 1.0` sampled traffic with ZERO provider logprobs.

    Trained strictly on <=120B local clean vs local degraded substitutes + physics-derived sampler
    augmentations (Suite 135: 56,065 params, 71.3 KiB INT8 `.npz`, <1 ms / 64-token window CPU).
    Defeats live OpenRouter two-wrongs CE cancellation (lossy weights + silent `top_k` truncation)
    while holding 0.0% FA across clean untruncated controls & 6/6 honest 510 GB DeepSeek seeds.
    """

    def __init__(self, weights_path: Optional[Union[str, Path]] = None) -> None:
        path = Path(weights_path) if weights_path is not None else DEFAULT_BLACKBOX_SAMPLE_WEIGHTS_PATH
        if not path.exists():
            raise FileNotFoundError(f"BlackBox1D-Sample INT8 weights not found at {path}")
        z = np.load(path)
        meta = z["__meta__"]
        self.c_in, self.d_model, self.n_heads, self.n_layers, self.max_len = [int(v) for v in meta]
        self.w: Dict[str, np.ndarray] = {}
        self.param_count = 0
        for k in z.files:
            if k == "__meta__" or k.endswith(".s"):
                continue
            if k.endswith(".q"):
                base = k[:-2]
                q = z[k].astype(np.float32)
                s = z[base + ".s"].astype(np.float32)
                self.w[base] = q * s.reshape((-1,) + (1,) * (q.ndim - 1))
                self.param_count += int(q.size)
            else:
                arr = z[k].astype(np.float32)
                self.w[k] = arr
                self.param_count += int(arr.size)

    def score_features(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if len(arr) == 0:
            return np.zeros((0,), dtype=np.float32)
        if arr.shape[1] > self.max_len:
            arr = arr[:, :self.max_len, :]
        bsz, seq_len, _ = arr.shape
        d, h = self.d_model, self.n_heads
        hd = d // h
        scale = 1.0 / math.sqrt(hd)

        h0 = arr @ self.w["proj.weight"].T + self.w["proj.bias"]
        h3 = _dwconv1d_same_np(h0, self.w["dwconv3.weight"], self.w["dwconv3.bias"])
        h7 = _dwconv1d_same_np(h0, self.w["dwconv7.weight"], self.w["dwconv7.bias"])
        cur = np.concatenate([h0, h3, h7], axis=-1) @ self.w["mix.weight"].T + self.w["mix.bias"]
        cur = cur + self.w["pos"][:, :seq_len, :]

        for li in range(self.n_layers):
            p = f"blocks.{li}."
            u = _layernorm_last_np(cur, self.w[p + "ln1.weight"], self.w[p + "ln1.bias"])
            qkv = (u @ self.w[p + "qkv.weight"].T + self.w[p + "qkv.bias"]).reshape(bsz, seq_len, 3, h, hd)
            q = np.transpose(qkv[:, :, 0], (0, 2, 1, 3))
            k = np.transpose(qkv[:, :, 1], (0, 2, 1, 3))
            v = np.transpose(qkv[:, :, 2], (0, 2, 1, 3))
            logits = np.matmul(q, np.transpose(k, (0, 1, 3, 2))) * scale
            logits -= logits.max(axis=-1, keepdims=True)
            att = np.exp(logits)
            att /= att.sum(axis=-1, keepdims=True)
            ctx = np.transpose(np.matmul(att, v), (0, 2, 1, 3)).reshape(bsz, seq_len, d)
            cur = cur + (ctx @ self.w[p + "out.weight"].T + self.w[p + "out.bias"])
            u2 = _layernorm_last_np(cur, self.w[p + "ln2.weight"], self.w[p + "ln2.bias"])
            ff = _gelu_tanh_np(u2 @ self.w[p + "fc1.weight"].T + self.w[p + "fc1.bias"])
            cur = cur + (ff @ self.w[p + "fc2.weight"].T + self.w[p + "fc2.bias"])

        cur = _layernorm_last_np(cur, self.w["norm.weight"], self.w["norm.bias"])
        h_mean = cur.mean(axis=1)
        h_rms = np.sqrt(np.maximum((cur * cur).mean(axis=1), 1e-6))
        h_max = cur.max(axis=1)
        feat = np.concatenate([h_mean, h_rms, h_max], axis=-1)
        z1 = _gelu_tanh_np(feat @ self.w["head1.weight"].T + self.w["head1.bias"])
        return (z1 @ self.w["head2.weight"].T + self.w["head2.bias"]).squeeze(-1).astype(np.float32)

    def score_raw6(self, raw6: np.ndarray) -> np.ndarray:
        """Score `(N, W, 6)` or `(W, 6)` zero-logprob `[regret, ce_dev, var_lp, pit, tail_hit, tail_mass]` windows."""
        return self.score_features(build_blackbox_sample_features(raw6))


class ThreeRegimeConformalVerifier:
    """Unified 3-Regime Convex Vovk-Wang Verifier certified by Lean 4 Theorems 39 & 47:
      1. Greedy `T = 0` zero-logprob tier: 0-parameter smoothed-tie conformal `mean_regret`.
      2. Sampled `T = 1.0` zero-logprob tier: 3-channel Vovk-Wang fusion
         `1/3 W(BB_hi) + 1/3 W(BB_lo) + 1/3 W(ComboZ)` pairing `BlackBox1DSampleTxNumpy`
         (71.3 KiB INT8, both upper tail for sharpening/top-k/min-p and lower tail for
         noisy/high-entropy substitutes discovered in Suite 139) with 0-parameter
         `ComboZ = |ce_z| + |pit_z| + |tail_z|` (closing adversarial T_adv CE-cancellation).
      3. Cooperative top-20 logprob tier (optional): `ContextBucketedSixWayVerifier` (`Axial2D v2/v3`).

    Any subset of active tiers is combined by exact convex Vovk-Wang averaging (`E[W] <= 1` preserved
    whenever every active tier is fair; `lean/LLMVerifyProofs/SmoothedConformalT1.lean` Theorem 47).
    """

    def __init__(
        self,
        *,
        cal_greedy_regrets: Optional[Sequence[float]] = None,
        cal_sample_raw6: Optional[np.ndarray] = None,
        coop_verifier: Optional[ContextBucketedSixWayVerifier] = None,
        sample_model: Optional[BlackBox1DSampleTxNumpy] = None,
        threshold: float = 1000.0,
        smooth_ties: bool = True,
        seed: int = 135,
    ) -> None:
        self.threshold = float(threshold)
        self.smooth_ties = bool(smooth_ties)
        self._rng = np.random.default_rng(int(seed))
        self.coop_verifier = coop_verifier

        self._cal_greedy = (
            np.sort(np.asarray(cal_greedy_regrets, dtype=np.float64))
            if cal_greedy_regrets is not None and len(cal_greedy_regrets) > 0
            else None
        )
        self.ep_greedy = MultiPowerConformalEProcess() if self._cal_greedy is not None else None

        self.sample_model: Optional[BlackBox1DSampleTxNumpy] = None
        self._cal_sample_bb: Optional[np.ndarray] = None
        self._cal_sample_bb_lo: Optional[np.ndarray] = None
        self._cal_sample_combo: Optional[np.ndarray] = None
        self.ep_sample_bb: Optional[MultiPowerConformalEProcess] = None
        self.ep_sample_bb_lo: Optional[MultiPowerConformalEProcess] = None
        self.ep_sample_combo: Optional[MultiPowerConformalEProcess] = None
        if cal_sample_raw6 is not None and len(cal_sample_raw6) > 0:
            cal_s = np.asarray(cal_sample_raw6, dtype=np.float32)
            self.sample_model = sample_model if sample_model is not None else BlackBox1DSampleTxNumpy()
            cal_scores = self.sample_model.score_raw6(cal_s).astype(np.float64)
            self._cal_sample_bb = np.sort(cal_scores)
            self._cal_sample_bb_lo = np.sort(-cal_scores)
            self._cal_sample_combo = np.sort(self._combo_z(cal_s).astype(np.float64))
            self.ep_sample_bb = MultiPowerConformalEProcess()
            self.ep_sample_bb_lo = MultiPowerConformalEProcess()
            self.ep_sample_combo = MultiPowerConformalEProcess()

    @staticmethod
    def _abs_ce_z(raw6: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw6, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        ce = np.clip(arr[:, :, 1], -15.0, 15.0)
        vl = np.clip(arr[:, :, 2], 0.0, 25.0)
        return np.abs(ce.sum(axis=1) / np.sqrt(np.maximum(vl.sum(axis=1), 1.0)))

    @staticmethod
    def _combo_z(raw6: np.ndarray) -> np.ndarray:
        """0-parameter `|ce_z| + |pit_z| + |tail_z|` catching both CE shifts and PIT/tail distortions."""
        arr = np.asarray(raw6, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        ce = np.clip(arr[:, :, 1], -15.0, 15.0)
        vl = np.clip(arr[:, :, 2], 0.0, 25.0)
        pit = np.clip(arr[:, :, 3], 0.0, 1.0)
        th = np.clip(arr[:, :, 4], 0.0, 1.0)
        tm = np.clip(arr[:, :, 5], 0.0, 1.0)
        w_len = max(1, arr.shape[1])
        ce_z = np.abs(ce.sum(axis=1) / np.sqrt(np.maximum(vl.sum(axis=1), 1.0)))
        pit_z = np.abs((pit - 0.5).sum(axis=1) / math.sqrt(w_len / 12.0))
        tail_var = np.maximum((tm * (1.0 - tm)).sum(axis=1), 0.25)
        tail_z = np.abs((th - tm).sum(axis=1) / np.sqrt(tail_var))
        return ce_z + pit_z + tail_z

    def _active_tier_wealths(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if self.ep_greedy is not None:
            out["greedy_blackbox"] = float(self.ep_greedy.wealth)
        if (
            self.ep_sample_bb is not None
            and self.ep_sample_bb_lo is not None
            and self.ep_sample_combo is not None
        ):
            out["sample_blackbox"] = (
                float(self.ep_sample_bb.wealth)
                + float(self.ep_sample_bb_lo.wealth)
                + float(self.ep_sample_combo.wealth)
            ) / 3.0
        if self.coop_verifier is not None:
            out["cooperative_axial2d"] = float(self.coop_verifier._current_wealth())
        return out

    def current_wealth(self) -> float:
        ws = self._active_tier_wealths()
        if not ws:
            return 1.0
        return float(sum(ws.values()) / len(ws))

    def status(self) -> dict:
        ws = self._active_tier_wealths()
        w = float(sum(ws.values()) / len(ws)) if ws else 1.0
        return {
            "wealth": w,
            "flagged": w >= self.threshold,
            "tiers": ws,
        }

    def update_greedy_blackbox(self, mean_regret: float) -> dict:
        if self.ep_greedy is None or self._cal_greedy is None:
            raise RuntimeError("Greedy black-box tier not calibrated (pass cal_greedy_regrets)")
        p = smoothed_conformal_p(float(mean_regret), self._cal_greedy, smooth_ties=self.smooth_ties, rng=self._rng)
        self.ep_greedy.update(1.0 - p)
        res = self.status()
        res["p_greedy"] = p
        return res

    def update_sample_blackbox(self, raw6_window: np.ndarray) -> dict:
        if (
            self.sample_model is None
            or self._cal_sample_bb is None
            or self._cal_sample_bb_lo is None
            or self._cal_sample_combo is None
            or self.ep_sample_bb is None
            or self.ep_sample_bb_lo is None
            or self.ep_sample_combo is None
        ):
            raise RuntimeError("Sample T=1.0 black-box tier not calibrated (pass cal_sample_raw6)")
        s_bb = float(self.sample_model.score_raw6(raw6_window)[0])
        s_combo = float(self._combo_z(raw6_window)[0])
        p_bb = smoothed_conformal_p(s_bb, self._cal_sample_bb, smooth_ties=self.smooth_ties, rng=self._rng)
        p_bb_lo = smoothed_conformal_p(-s_bb, self._cal_sample_bb_lo, smooth_ties=self.smooth_ties, rng=self._rng)
        p_combo = smoothed_conformal_p(s_combo, self._cal_sample_combo, smooth_ties=self.smooth_ties, rng=self._rng)
        self.ep_sample_bb.update(1.0 - p_bb)
        self.ep_sample_bb_lo.update(1.0 - p_bb_lo)
        self.ep_sample_combo.update(1.0 - p_combo)
        res = self.status()
        res["p_sample_bb"] = p_bb
        res["p_sample_bb_lo"] = p_bb_lo
        res["p_sample_combo"] = p_combo
        return res

    def update_cooperative_raw120(
        self,
        raw120_span: np.ndarray,
        regret: float = 0.0,
        wgap: float = 0.0,
        *,
        context_tokens: int = 0,
        valid_mask: Optional[np.ndarray] = None,
    ) -> dict:
        if self.coop_verifier is None:
            raise RuntimeError("Cooperative tier not configured (pass coop_verifier)")
        c_res = self.coop_verifier.update_raw120(
            raw120_span, regret=regret, wgap=wgap, context_tokens=context_tokens, valid_mask=valid_mask,
        )
        res = self.status()
        res["cooperative_detail"] = c_res
        return res


TwoTierVerifier = ThreeRegimeConformalVerifier


def tail_rank_coherence(
    raw120: np.ndarray,
    *,
    eps_zero: float = DEFAULT_EPS_ZERO,
    weights: Tuple[float, float, float, float] = (0.35, 1.25, 2.50, 0.50),
    tail_start: int = 5,
) -> np.ndarray:
    """Zero-Weight White-Box Analytic Verifier (`TailRankCoherence`, Suite 150/152 & Lean 4 Module 16).

    Distilled directly from 13-channel mechanistic dissection of `Axial2D v3`: combines deep-tail
    (`k = tail_start..19`) mean |diff|, rank-displacement RMS, out-of-top-K eviction rate, and
    span-coherent signed diff under the quadratic zero-diff gate. Formally proved in
    `lean/LLMVerifyProofs/AnalyticVerifier.lean` (Theorems 71-76) to be non-negative, exact-0 on
    bit-exact traces, monotone, and strictly immune to head-mass vanishing (`p_0 -> 1`) on God-Mode
    Confident-Draft routers where probability-weighted `wgap -> 0`.
    """
    arr = np.asarray(raw120, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    x = arr[:, :, :120].reshape(arr.shape[0], arr.shape[1], COMMIT_K, 6)
    diff = x[:, :, :, 2]
    adiff = x[:, :, :, 3]
    r_shift = x[:, :, :, 5]
    rms_diff = np.sqrt(np.mean(diff * diff, axis=(1, 2)))
    gate = np.clip(rms_diff / float(eps_zero), 0.0, 1.0) ** 2

    ts = int(tail_start)
    d_tail = np.mean(adiff[:, :, ts:], axis=(1, 2))
    rs_tail = np.sqrt(np.mean(r_shift[:, :, ts:] ** 2, axis=(1, 2)))
    k_grid = np.arange(COMMIT_K, dtype=np.float64)[None, None, :]
    ref_rank = np.clip(k_grid + 20.0 * r_shift, 0.0, 50.0)
    oob_tail = np.mean(np.maximum(0.0, ref_rank[:, :, ts:] - 19.0) / 31.0, axis=(1, 2))
    coh_d = np.sqrt(np.mean(np.mean(diff[:, :, ts:], axis=1) ** 2, axis=1))
    w_d, w_rs, w_oob, w_coh = (float(v) for v in weights)
    raw = w_d * d_tail + w_rs * rs_tail + w_oob * oob_tail + w_coh * coh_d
    return np.where(gate == 0.0, 0.0, gate * raw)
