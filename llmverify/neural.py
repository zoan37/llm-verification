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
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .metrics import RefStep
from .sampling import COMMIT_K
from .stats import EProcess

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "universal_scale_tx_fp16.npz"
DEFAULT_SCALE_FLOORS = np.array([0.05, 0.05, 0.005, 0.05], dtype=np.float32)
DEFAULT_EPS_ZERO = 0.002
DEFAULT_TAU_CONF = 0.62
SPAN_LEN = 16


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
    n_use = min(len(worker_tops), len(ref_steps), span_len)
    feats = np.zeros((span_len, COMMIT_K * 6), dtype=np.float32)
    for t in range(n_use):
        w_top = worker_tops[t]
        r_top = ref_steps[t].top
        r_map = {int(tid): (rank, float(lp)) for rank, (tid, lp) in enumerate(r_top)}
        r_floor = float(r_top[-1][1]) - 0.5 if r_top else -20.0
        row = feats[t]
        for k in range(COMMIT_K):
            if k < len(w_top):
                tid, w_lp = int(w_top[k][0]), max(-20.0, float(w_top[k][1]))
                if tid in r_map:
                    r_rank, r_lp = r_map[tid]
                    r_lp = max(-20.0, r_lp)
                else:
                    r_rank, r_lp = 50, max(-20.0, r_floor)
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
    return feats


def fit_sku_scale(
    cal_raw120: np.ndarray,
    scale_floors: np.ndarray = DEFAULT_SCALE_FLOORS,
) -> np.ndarray:
    """Compute per-SKU RMS scale of `[diff, adiff, pw_diff, r_shift]` strictly from honest cal spans."""
    arr = np.asarray(cal_raw120, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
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


class UniversalScaleTxNumpy:
    """Zero-PyTorch Pure-NumPy 4-layer Pre-LN 100% Transformer (`825,153` params) with Hard Zero-Diff Gate."""

    def __init__(self, weights_path: Optional[Path | str] = None) -> None:
        path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        if not path.is_file():
            raise FileNotFoundError(f"UniversalScaleTx weights not found at {path}")
        raw = np.load(path, allow_pickle=False)
        self.w: Dict[str, np.ndarray] = {k: raw[k].astype(np.float32) for k in raw.files if not k.startswith("_meta_")}
        self.eps_zero = float(raw["_meta_eps_zero"][0]) if "_meta_eps_zero" in raw.files else DEFAULT_EPS_ZERO
        self.tau_conf = float(raw["_meta_tau_conf"][0]) if "_meta_tau_conf" in raw.files else DEFAULT_TAU_CONF
        self.scale_floors = (
            raw["_meta_scale_floors"].astype(np.float32)
            if "_meta_scale_floors" in raw.files
            else DEFAULT_SCALE_FLOORS.copy()
        )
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
        feats, rms_diff = build_universal_features(raw120, sku_scale)
        logits = self.raw_logit(feats)
        gate = np.clip(rms_diff.astype(np.float64) / self.eps_zero, 0.0, 1.0) ** 2
        return _softplus(logits) * gate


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
        all_cal = np.concatenate(
            [np.asarray(v, dtype=np.float32).reshape(-1, SPAN_LEN, 120) for v in cal_regimes_raw120.values()],
            axis=0,
        )
        self.sku_scale = fit_sku_scale(all_cal, model.scale_floors)
        self.cal_scores: Dict[str, np.ndarray] = {}
        for rname, raw in cal_regimes_raw120.items():
            self.cal_scores[rname] = np.sort(model.anomaly_score(raw, self.sku_scale))

    def score_raw120(self, raw120: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(anomaly_scores, envelope_conformal_scores)` for `(N, 16, 120)` spans."""
        scores = self.model.anomaly_score(raw120, self.sku_scale)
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
