#!/usr/bin/env python3
"""Suite 124: Axial2D v3 Feature-Channel, New-510GB-Data, and Parameter-Scaling Study on Apple M5 Max MPS.

Strictly leakage-free 6-model comparison:
  M0: Shipped Axial2D v2 (187K params, 212 KiB, c_in=11, Mean+RMS, trained on <=32B only)
  M1: v3-Tiny-Raw120     (~195K, d=64 L=3 H=4, c_in=13 + entropy/spike + Mean+RMS+Max, Train-510GB)
  M2: v3-Tiny-Full       (~200K, d=64 L=3 H=4, c_in=16 + emitted-token channels,       Train-510GB)
  M3: v3-Small-Full      (~450K, d=96 L=3 H=4, c_in=16,                                Train-510GB)
  M4: v3-Medium-Full     (~1.05M, d=128 L=4 H=4, c_in=16,                              Train-510GB)
  M5: v3-Large-Full      (~3.2M, d=192 L=6 H=6, c_in=16,                               Train-510GB)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, ".")
from llmverify.neural import Axial2DScaleTxNumpy, build_axial2d_features, fit_sku_scale
from llmverify.stats import MultiPowerConformalEProcess

DATA_DIR = Path("data/suite124")
LV_EVAL = Path("data/lv_eval")
SPAN_LEN = 16
COMMIT_K = 20
SCALE_FLOORS = np.array([0.05, 0.05, 0.005, 0.05], dtype=np.float32)
EPS_ZERO = 0.002


def build_v3_features_np(
    raw120: np.ndarray,
    sku_scale: np.ndarray,
    step_extra: Optional[np.ndarray] = None,
    *,
    c_in: int = 16,
    scale_jitter: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build `(N, 16, 20, c_in)` float32 feature grid + `eff_rms (N,)` for hard zero-diff gate.
      c_in=13: v2 (0..10) + step_entropy (11) + rel_pw_spike (12)  [pure raw120, no token_ids]
      c_in=16: + self_regret (13) + ref_regret (14) + is_emitted_cell (15)
    """
    arr = np.asarray(raw120, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    n = arr.shape[0]
    s_eff = (np.asarray(sku_scale, dtype=np.float32) * float(scale_jitter))
    grid11, rms_diff = build_axial2d_features(arr, s_eff, c_in=11)

    x = arr.reshape(n, SPAN_LEN, COMMIT_K, 6)
    absent = (
        (x[:, :, :, 0] <= -1.99995)
        & (x[:, :, :, 1] <= -1.99995)
        & (x[:, :, :, 2] == 0.0)
        & (x[:, :, :, 3] == 0.0)
    )
    r_lp = np.clip(x[:, :, :, 1] * 10.0, -20.0, 0.0)
    r_p = np.exp(r_lp)
    r_p = np.where(absent, 0.0, r_p)
    r_p_sum = np.clip(r_p.sum(axis=-1, keepdims=True), 1e-8, None)
    rn = r_p / r_p_sum
    ent = -np.sum(rn * np.log(np.clip(rn, 1e-8, 1.0)), axis=-1, keepdims=True)
    c11 = np.broadcast_to((ent / 3.0)[..., None], (n, SPAN_LEN, COMMIT_K, 1)).astype(np.float32)

    s_pw = max(float(s_eff[2]), 0.005)
    pw_abs = np.abs(x[:, :, :, 4])
    rel_pw = np.arcsinh((pw_abs / (ent + 0.05)) / s_pw)[..., None].astype(np.float32)
    if np.any(absent):
        c11 = np.where(absent[..., None], 0.0, c11)
        rel_pw = np.where(absent[..., None], 0.0, rel_pw)

    if c_in <= 13:
        out = np.concatenate([grid11, c11, rel_pw], axis=-1).astype(np.float32)
        return out, rms_diff

    c13 = np.zeros((n, SPAN_LEN, COMMIT_K, 1), dtype=np.float32)
    c14 = np.zeros((n, SPAN_LEN, COMMIT_K, 1), dtype=np.float32)
    c15 = np.zeros((n, SPAN_LEN, COMMIT_K, 1), dtype=np.float32)
    eff_rms = rms_diff.copy()

    if step_extra is not None:
        se = np.asarray(step_extra, dtype=np.float32)
        if se.ndim == 2:
            se = se[None, :, :]
        valid_e = se[:, :, 2] >= -1.5
        s_reg = np.where(valid_e, np.clip(se[:, :, 0], 0.0, 20.0), 0.0)
        r_reg = np.where(valid_e, np.clip(se[:, :, 1], 0.0, 20.0), 0.0)
        ek = se[:, :, 2]

        c13 = np.broadcast_to(np.arcsinh(s_reg / 0.05)[:, :, None, None], (n, SPAN_LEN, COMMIT_K, 1)).astype(np.float32)
        c14 = np.broadcast_to(np.arcsinh(r_reg / 0.05)[:, :, None, None], (n, SPAN_LEN, COMMIT_K, 1)).astype(np.float32)

        k_idx = np.arange(COMMIT_K, dtype=np.float32)[None, None, :]
        emitted_match = (ek[:, :, None] == k_idx) & (ek[:, :, None] >= 0.0)
        emitted_oob = (ek[:, :, None] == -1.0)
        c15 = np.where(emitted_match, 1.0, np.where(emitted_oob, -1.0, 0.0))[..., None].astype(np.float32)

        rms_sr = np.sqrt(np.mean(s_reg * s_reg, axis=1)).astype(np.float32)
        rms_rr = np.sqrt(np.mean(r_reg * r_reg, axis=1)).astype(np.float32)
        eff_rms = np.maximum(eff_rms, np.maximum(rms_sr, rms_rr))

    out = np.concatenate([grid11, c11, rel_pw, c13, c14, c15], axis=-1).astype(np.float32)
    return out, eff_rms


class Axial2DBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm_rank = nn.LayerNorm(d_model)
        self.attn_rank = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_time = nn.LayerNorm(d_model)
        self.attn_time = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, k, d = h.shape
        hr = self.norm_rank(h).reshape(b * t, k, d)
        hr_out, _ = self.attn_rank(hr, hr, hr, need_weights=False)
        h = h + hr_out.reshape(b, t, k, d)

        ht = self.norm_time(h).transpose(1, 2).reshape(b * k, t, d)
        ht_out, _ = self.attn_time(ht, ht, ht, need_weights=False)
        h = h + ht_out.reshape(b, k, t, d).transpose(1, 2)

        h = h + self.ff(self.norm_ff(h))
        return h


class Axial2Dv3(nn.Module):
    def __init__(self, c_in: int = 16, d_model: int = 64, n_layers: int = 3, n_heads: int = 4, dropout: float = 0.12):
        super().__init__()
        self.c_in = c_in
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.in_proj = nn.Sequential(
            nn.LayerNorm(c_in),
            nn.Linear(c_in, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.pos_t = nn.Parameter(torch.randn(1, SPAN_LEN, 1, d_model) * 0.02)
        self.pos_k = nn.Parameter(torch.randn(1, 1, COMMIT_K, d_model) * 0.02)
        self.blocks = nn.ModuleList([Axial2DBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.pool_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(grid) + self.pos_t + self.pos_k
        for blk in self.blocks:
            h = blk(h)
        h = self.pool_norm(h)
        h_mean = h.mean(dim=(1, 2))
        h_rms = torch.sqrt((h * h).mean(dim=(1, 2)) + 1e-6)
        h_max = h.amax(dim=(1, 2))
        pooled = torch.cat([h_mean, h_rms, h_max], dim=-1)
        return self.head(pooled).squeeze(-1)


def score_model_torch(
    model: Axial2Dv3,
    raw120: np.ndarray,
    sku_scale: np.ndarray,
    step_extra: Optional[np.ndarray],
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    grid, eff_rms = build_v3_features_np(raw120, sku_scale, step_extra, c_in=model.c_in)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(grid), batch_size):
            xb = torch.from_numpy(grid[i : i + batch_size]).to(device)
            logits = model(xb).cpu().numpy().astype(np.float64)
            outs.append(logits)
    logits_all = np.concatenate(outs, axis=0)
    gate = np.clip(eff_rms.astype(np.float64) / EPS_ZERO, 0.0, 1.0) ** 2
    sp = np.where(logits_all > 20.0, logits_all, np.log1p(np.exp(np.clip(logits_all, -40.0, 20.0))))
    return sp * gate


def auroc_np(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    all_v = np.concatenate([neg, pos])
    order = np.argsort(all_v)
    ranks = np.empty_like(order, dtype=np.float64)
    s = all_v[order]
    n = len(s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    n_neg = len(neg)
    r_pos = ranks[n_neg:].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * n_neg))


def eval_80stream_bootstrap(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    *,
    n_streams: int = 80,
    max_spans: int = 80,
    seed: int = 124,
) -> Tuple[float, Optional[int]]:
    cal_sorted = np.sort(cal_scores)
    m = len(cal_sorted)
    idx = np.searchsorted(cal_sorted, test_scores, side="left")
    u = ((m - idx).astype(np.float64) + 1.0) / (m + 1.0)
    c_scores = np.where(test_scores <= 0.0, 0.0, 1.0 - u)
    rng = np.random.default_rng(seed)
    hits = 0
    toks = []
    for _ in range(n_streams):
        ep = MultiPowerConformalEProcess(tau_q1=0.62)
        picks = rng.integers(0, len(c_scores), size=max_spans)
        for step, pi in enumerate(picks, 1):
            ep.update(float(c_scores[pi]))
            if ep.wealth >= 1000.0:
                hits += 1
                toks.append(step * SPAN_LEN)
                break
    return hits / float(n_streams), (int(np.median(toks)) if toks else None)


def make_augmented_batch(
    X: np.ndarray,
    E: np.ndarray,
    y: np.ndarray,
    gid: np.ndarray,
    scales_by_gid: np.ndarray,
    idxs: np.ndarray,
    c_in: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    xb = X[idxs].copy()
    eb = E[idxs].copy()
    yb = y[idxs].copy()
    gb = gid[idxs]
    bs = len(idxs)

    # 1. Synthetic post-logit sampler cheats on 18% of CLEAN spans (when c_in == 16)
    # AND synthetic 1-2 token low-entropy markup spikes on 10% of CLEAN spans
    clean_pos = np.where(yb == 0)[0]
    for ci in clean_pos:
        u = rng.random()
        if c_in == 16 and u < 0.18:
            x4 = xb[ci].reshape(SPAN_LEN, COMMIT_K, 6)
            n_flip = int(rng.integers(1, 6))
            steps = rng.choice(SPAN_LEN, size=n_flip, replace=False)
            eb[ci, :, 0] = 0.0
            eb[ci, :, 1] = np.clip(rng.exponential(0.01, size=SPAN_LEN), 0.0, 0.05)
            eb[ci, :, 2] = 0.0
            for st in steps:
                rk = int(rng.integers(1, 7))
                w0 = float(x4[st, 0, 0] * 10.0)
                wk = float(x4[st, rk, 0] * 10.0)
                r0 = float(x4[st, 0, 1] * 10.0)
                rk_lp = float(x4[st, rk, 1] * 10.0)
                eb[ci, st, 0] = max(0.05, min(10.0, w0 - wk))
                eb[ci, st, 1] = max(0.05, min(10.0, r0 - rk_lp))
                eb[ci, st, 2] = float(rk)
            yb[ci] = 1
        elif 0.18 <= u < 0.28:
            # Note: fixed from `elif u < 0.28:` so c_in=13 and c_in=16 receive the exact same 10%
            # synthetic low-entropy markup-spike augmentation rate (the initial published Suite 124
            # runs used `elif u < 0.28:`, giving c_in=13 28% vs c_in=16 10% as documented in soundness.md).
            x4 = xb[ci].reshape(SPAN_LEN, COMMIT_K, 6)
            x4[:, :, 2:5] *= 0.2
            n_sp = int(rng.integers(1, 3))
            steps = rng.choice(SPAN_LEN, size=n_sp, replace=False)
            for st in steps:
                mag = float(rng.uniform(0.6, 3.5))
                x4[st, 0:3, 2] += mag
                x4[st, 0:3, 3] = np.abs(x4[st, 0:3, 2])
                x4[st, 0:3, 4] = np.exp(np.clip(x4[st, 0:3, 1] * 10.0, -20.0, 0.0)) * x4[st, 0:3, 2]
                x4[st, 0:3, 5] += float(rng.uniform(0.15, 0.6))
                if c_in == 16 and eb[ci, st, 2] >= -1.5:
                    eb[ci, st, 1] = max(eb[ci, st, 1], mag)
            xb[ci] = x4.reshape(SPAN_LEN, 120)
            yb[ci] = 1

    # 2. Random K-truncation (K=5 or K=10 on 15% of samples)
    for i in range(bs):
        if rng.random() < 0.15:
            k_cap = 5 if rng.random() < 0.6 else 10
            x4 = xb[i].reshape(SPAN_LEN, COMMIT_K, 6)
            x4[:, k_cap:, 0] = -2.0
            x4[:, k_cap:, 1] = -2.0
            x4[:, k_cap:, 2:6] = 0.0
            xb[i] = x4.reshape(SPAN_LEN, 120)

    # 3. Random step_extra dropout on 35% of non-post-logit-synth samples
    if c_in == 16:
        for i in range(bs):
            if rng.random() < 0.35:
                rms_i = float(np.sqrt(np.mean(xb[i].reshape(16, 20, 6)[:, :, 2] ** 2)))
                if not (yb[i] == 1 and eb[i, :, 0].max() > 0.04 and rms_i < 0.15):
                    eb[i, :, 2] = -2.0

    grids = np.empty((bs, SPAN_LEN, COMMIT_K, c_in), dtype=np.float32)
    for g in np.unique(gb):
        mask = (gb == g)
        jit = float(math.exp(rng.uniform(-0.65, 0.65)))
        sc = scales_by_gid[int(g)]
        g_feat, _ = build_v3_features_np(xb[mask], sc, eb[mask] if c_in == 16 else None, c_in=c_in, scale_jitter=jit)
        grids[mask] = g_feat
    return grids, yb.astype(np.float32)


def train_one(
    name: str,
    cfg: Dict[str, Any],
    X: np.ndarray,
    E: np.ndarray,
    y: np.ndarray,
    gid: np.ndarray,
    scales_by_gid: np.ndarray,
    device: torch.device,
) -> Tuple[Axial2Dv3, Dict[str, Any]]:
    torch.manual_seed(124)
    np.random.seed(124)
    rng = np.random.default_rng(124)

    model = Axial2Dv3(
        c_in=cfg["c_in"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        dropout=cfg.get("dropout", 0.12),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    n_steps = cfg["steps"]
    bs = cfg["batch_size"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=cfg["lr"] * 0.05)

    clean_idx = np.where(y == 0)[0]
    cheat_idx = np.where(y == 1)[0]

    t0 = time.time()
    model.train()
    losses = []
    for step in range(1, n_steps + 1):
        n_cl = int(bs * 0.62)
        n_ch = bs - n_cl
        pick = np.concatenate([
            rng.choice(clean_idx, size=n_cl, replace=True),
            rng.choice(cheat_idx, size=n_ch, replace=True),
        ])
        rng.shuffle(pick)
        grids, yb_np = make_augmented_batch(X, E, y, gid, scales_by_gid, pick, cfg["c_in"], rng)
        xb = torch.from_numpy(grids).to(device)
        yb = torch.from_numpy(yb_np).to(device)

        logits = model(xb)
        bce = F.binary_cross_entropy_with_logits(logits, yb)
        pos_l = logits[yb > 0.5]
        neg_l = logits[yb < 0.5]
        if len(pos_l) >= 4 and len(neg_l) >= 4:
            k_neg = max(2, len(neg_l) // 4)
            k_pos = max(2, len(pos_l) // 3)
            hard_neg = torch.topk(neg_l, k_neg).values
            hard_pos = torch.topk(-pos_l, k_pos).values * -1.0
            diff_mat = hard_neg[:, None] - hard_pos[None, :] + 1.5
            rank_loss = F.softplus(diff_mat).mean()
        else:
            rank_loss = torch.tensor(0.0, device=device)
        loss = bce + 0.35 * rank_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % 300 == 0 or step == n_steps:
            print(f"  [{name:18s}] step {step:4d}/{n_steps} loss={np.mean(losses[-50:]):.4f} ({time.time()-t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    ckpt_path = DATA_DIR / f"{name}.pt"
    torch.save({"cfg": cfg, "state_dict": model.state_dict(), "n_params": n_params}, ckpt_path)
    return model, {
        "n_params": n_params,
        "est_int8_kib": round(n_params * 1.12 / 1024.0, 1),
        "train_s": round(elapsed, 1),
        "final_loss": round(float(np.mean(losses[-50:])), 4),
    }


def benchmark_all(
    name: str,
    score_fn,
    em_npz,
    em_meta: Dict[str, int],
    ho_npz,
    ho_meta: Dict[str, List[str]],
    use_tid: bool,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    clean_eps = [ep for ep in sorted(em_meta.keys()) if ep.startswith("1214:") and "relace" not in ep]
    swap_eps = [ep for ep in sorted(em_meta.keys()) if ep.startswith("1017:")]
    fp4_eps = [ep for ep in sorted(em_meta.keys()) if "relace" in ep]

    def _ep_prompt_scores(ep: str, sc: np.ndarray) -> np.ndarray:
        pids = em_npz[f"{ep}__P"]
        uniq = sorted(set(pids.tolist()))
        return np.array([float(sc[pids == p].mean()) for p in uniq], dtype=np.float64)

    X_em_clean = np.concatenate([em_npz[f"{ep}__X"] for ep in clean_eps], axis=0)
    E_em_clean = np.concatenate([em_npz[f"{ep}__E"] for ep in clean_eps], axis=0) if use_tid else None
    sku_em = fit_sku_scale(X_em_clean)

    lopo_fa = 0
    lopo_max_w = 0.0
    for held in clean_eps:
        tr_eps = [e for e in clean_eps if e != held]
        X_cal = np.concatenate([em_npz[f"{e}__X"] for e in tr_eps], axis=0)
        sku_l = fit_sku_scale(X_cal)
        cal_p = np.concatenate([_ep_prompt_scores(e, score_fn(em_npz[f"{e}__X"], sku_l, em_npz[f"{e}__E"] if use_tid else None)) for e in tr_eps])
        sc_te_sp = score_fn(em_npz[f"{held}__X"], sku_l, em_npz[f"{held}__E"] if use_tid else None)
        te_p = _ep_prompt_scores(held, sc_te_sp)
        cal_s = np.sort(cal_p)
        m = len(cal_s)
        idx = np.searchsorted(cal_s, te_p, side="left")
        u = ((m - idx) + 1.0) / (m + 1.0)
        cs = np.where(te_p <= 0.0, 0.0, 1.0 - u)
        ep_m = MultiPowerConformalEProcess(tau_q1=0.62)
        for v in cs:
            ep_m.update(float(v))
        # Anytime-valid stopping checks running maximum `history_max`, never terminal wealth alone.
        lopo_max_w = max(lopo_max_w, ep_m.history_max)
        if ep_m.history_max >= 1000.0:
            lopo_fa += 1

    all_clean_p = np.concatenate([_ep_prompt_scores(e, score_fn(em_npz[f"{e}__X"], sku_em, em_npz[f"{e}__E"] if use_tid else None)) for e in clean_eps])
    all_clean_sp = score_fn(X_em_clean, sku_em, E_em_clean)
    cal_p_s = np.sort(all_clean_p)

    def _eval_ep_group(eps: List[str]) -> Dict[str, Any]:
        p_all, sp_all = [], []
        hits = 0
        for e in eps:
            sc_sp = score_fn(em_npz[f"{e}__X"], sku_em, em_npz[f"{e}__E"] if use_tid else None)
            sc_p = _ep_prompt_scores(e, sc_sp)
            p_all.append(sc_p)
            sp_all.append(sc_sp)
            m = len(cal_p_s)
            idx = np.searchsorted(cal_p_s, sc_p, side="left")
            cs = np.where(sc_p <= 0.0, 0.0, 1.0 - ((m - idx) + 1.0) / (m + 1.0))
            ep_m = MultiPowerConformalEProcess(tau_q1=0.62)
            for v in cs:
                ep_m.update(float(v))
            if ep_m.history_max >= 1000.0:
                hits += 1
        return {
            "prompt_auroc": round(auroc_np(np.concatenate(p_all), all_clean_p), 4),
            "span_auroc": round(auroc_np(np.concatenate(sp_all), all_clean_sp), 4),
            "ep_cross_1k": f"{hits}/{len(eps)}",
        }

    out["exp_m_live_openrouter"] = {
        "lopo_honest_fa": f"{lopo_fa}/{len(clean_eps)}",
        "lopo_max_wealth": round(lopo_max_w, 3),
        "swap_1017": _eval_ep_group(swap_eps),
        "relace_fp4": _eval_ep_group(fp4_eps),
    }

    for exp_key in ("exp_dh", "exp_di", "exp_dj", "exp_do", "exp_dp", "exp_dr"):
        regs = ho_meta[exp_key]
        res_e: Dict[str, Any] = {}

        def _ref_for(rk: str) -> str:
            if exp_key == "exp_dh":
                return "h200_fresh_clean_14k" if "14k" in rk else "clean_honest"
            if exp_key == "exp_di":
                return "multiturn_clean" if "multiturn" in rk else "clean"
            if exp_key == "exp_dj":
                return "tool_think_clean" if "think" in rk else "tool_clean"
            if exp_key == "exp_do":
                return "tool_struct_clean"
            if exp_key == "exp_dp":
                if "32k" in rk: return "ctx_32k_clean"
                if "64k" in rk: return "ctx_64k_clean"
                return "clean_14k"
            if exp_key == "exp_dr":
                dom = rk.split("__")[0]
                return f"{dom}__clean"
            return regs[0]

        cache_sc_matched: Dict[str, np.ndarray] = {}
        cache_sku: Dict[str, np.ndarray] = {}
        for rk in regs:
            ref_k = _ref_for(rk)
            if ref_k not in cache_sku:
                X_ref = ho_npz[f"{exp_key}__{ref_k}__X"]
                E_ref = ho_npz[f"{exp_key}__{ref_k}__E"] if use_tid else None
                sku_m = fit_sku_scale(X_ref)
                cache_sku[ref_k] = sku_m
                cache_sc_matched[ref_k] = score_fn(X_ref, sku_m, E_ref)
            X_r = ho_npz[f"{exp_key}__{rk}__X"]
            E_r = ho_npz[f"{exp_key}__{rk}__E"] if use_tid else None
            sc_m = score_fn(X_r, cache_sku[ref_k], E_r)
            cr_m, mt_m = eval_80stream_bootstrap(cache_sc_matched[ref_k], sc_m)
            au_m = auroc_np(sc_m, cache_sc_matched[ref_k])

            entry = {"catch_matched": round(cr_m, 4), "med_tok": mt_m, "auroc": round(au_m, 4)}
            if exp_key in ("exp_dj", "exp_do"):
                sc_p = score_fn(X_r, sku_em, E_r)
                cr_p, mt_p = eval_80stream_bootstrap(all_clean_sp, sc_p)
                entry["catch_prose_cal"] = round(cr_p, 4)
                entry["med_tok_prose_cal"] = mt_p
                entry["auroc_prose_cal"] = round(auroc_np(sc_p, all_clean_sp), 4)
            res_e[rk] = entry
        out[exp_key] = res_e

    # Reverse zero-shot cross-lab transfer (unseen small models, raw120-only)
    rev: Dict[str, Any] = {}
    for lbl, fname in [
        ("gemma4_4k_t10", "suite98a_gemma4_live_4k_t10_kv_traces.npz"),
        ("inkling2_4k_t10", "suite100b_inkling2_live_4k_t10_kv_traces.npz"),
    ]:
        z = np.load(LV_EVAL / fname)
        X_cal = np.concatenate([z["Xl_f16"], z["Xl_q8"]], axis=0)
        sku_s = fit_sku_scale(X_cal)
        sc_cal = score_fn(X_cal, sku_s, None)
        sub = {}
        for k in ("Xl_f16", "Xl_q8", "Xl_k4", "Xl_q4"):
            if k in z.files:
                sc_k = score_fn(z[k], sku_s, None)
                cr_k, mt_k = eval_80stream_bootstrap(sc_cal, sc_k)
                sub[k] = {"auroc": round(auroc_np(sc_k, sc_cal), 4), "catch": round(cr_k, 4), "med_tok": mt_k}
        rev[lbl] = sub

    z90 = np.load(LV_EVAL / "suite90a_live_t10_traces.npz")
    sku_90 = fit_sku_scale(z90["X_h"])
    sc_90_h = score_fn(z90["X_h"], sku_90, None)
    rev["qwen_t10_quant"] = {}
    for k in ("X_h", "X_q6", "X_q3", "X_4b"):
        if k in z90.files:
            sc_k = score_fn(z90[k], sku_90, None)
            cr_k, mt_k = eval_80stream_bootstrap(sc_90_h, sc_k)
            rev["qwen_t10_quant"][k] = {"auroc": round(auroc_np(sc_k, sc_90_h), 4), "catch": round(cr_k, 4), "med_tok": mt_k}

    out["reverse_zeroshot_small_labs"] = rev
    return out


def export_int8_npz(model: Axial2Dv3, out_path: Path, eps_zero: float = 0.002, tau_conf: float = 0.62) -> int:
    """Export PyTorch Axial2Dv3 to compact per-channel symmetric INT8 pure-NumPy .npz
    compatible with `llmverify.neural._load_weight_dict()`."""
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    pack: Dict[str, np.ndarray] = {}
    for k, arr in sd.items():
        if arr.ndim == 2 and arr.size >= 256:
            max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
            scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            pack[k] = q
            pack[f"_qscale__{k}"] = scale.squeeze(-1).astype(np.float16)
        else:
            pack[k] = arr.astype(np.float16)
    pack["_meta_eps_zero"] = np.array([eps_zero], dtype=np.float32)
    pack["_meta_tau_conf"] = np.array([tau_conf], dtype=np.float32)
    pack["_meta_scale_floors"] = np.array([0.05, 0.05, 0.005, 0.05], dtype=np.float32)
    pack["_meta_n_layers"] = np.array([model.n_layers], dtype=np.int32)
    pack["_meta_n_heads"] = np.array([model.n_heads], dtype=np.int32)
    pack["_meta_c_in"] = np.array([model.c_in], dtype=np.int32)
    pack["_meta_pool"] = np.array(["mean_rms_max"])
    np.savez_compressed(out_path, **pack)
    return out_path.stat().st_size


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Suite 124 Axial2D v3 Scaling & New-Data Study on {device} ===", flush=True)

    tr = np.load(DATA_DIR / "train_510gb.npz")
    X_tr, E_tr, y_tr, gid_tr, scales_by_gid = tr["X"], tr["E"], tr["y"], tr["gid"], tr["scales_by_gid"]
    ho_npz = np.load(DATA_DIR / "heldout_510gb.npz")
    ho_meta = json.loads((DATA_DIR / "heldout_meta.json").read_text())
    em_npz = np.load(DATA_DIR / "heldout_exp_m_live.npz")
    em_meta = json.loads((DATA_DIR / "heldout_exp_m_meta.json").read_text())

    results: Dict[str, Any] = {"device": str(device), "train_spans": int(len(y_tr)), "models": {}}

    print("\n--- Evaluating M0: Axial2D v2 (shipped baseline, 187K, 212 KiB) ---", flush=True)
    ax2 = Axial2DScaleTxNumpy()
    def _score_m0(raw120, sku, _se):
        return ax2.anomaly_score(raw120, sku)
    t_lat = time.perf_counter()
    _ = ax2.anomaly_score(em_npz[f"{next(iter(em_meta))}__X"][:64], fit_sku_scale(em_npz[f"{next(iter(em_meta))}__X"]))
    m0_ms = (time.perf_counter() - t_lat) * 1000.0 / 64.0
    ev0 = benchmark_all("M0", _score_m0, em_npz, em_meta, ho_npz, ho_meta, use_tid=False)
    results["models"]["M0_axial2d_v2_shipped"] = {
        "meta": {"n_params": ax2.param_count, "est_int8_kib": 212.3, "c_in": 11, "cpu_ms_per_span": round(m0_ms, 2)},
        "eval": ev0,
    }
    print(
        f"  DONE M0: ExpM LOPO FA={ev0['exp_m_live_openrouter']['lopo_honest_fa']} "
        f"1017={ev0['exp_m_live_openrouter']['swap_1017']['prompt_auroc']} "
        f"fp4={ev0['exp_m_live_openrouter']['relace_fp4']['prompt_auroc']} | "
        f"DH rep115={ev0['exp_dh']['hidden_rep_pen_115']['catch_matched']} | "
        f"DI fp3_4L={ev0['exp_di']['rtn_mxfp3_4L']['catch_matched']} | "
        f"DO coerce(prose)={ev0['exp_do']['tool_subvert_type_coerce']['catch_prose_cal']} | "
        f"DO rep110(prose)={ev0['exp_do']['tool_subvert_rep_pen_110']['catch_prose_cal']} | "
        f"Gemma4 k4={ev0['reverse_zeroshot_small_labs']['gemma4_4k_t10']['Xl_k4']['auroc']}",
        flush=True,
    )

    # Round 1 (c_in=13 167K + c_in=16 unmasked ladder) + Round 2 (c_in=13 370K/851K/2.80M scaling ladder)
    ladder = [
        ("M1_v3_tiny_raw120",     {"c_in": 13, "d_model": 64,  "n_layers": 3, "n_heads": 4, "lr": 1.2e-3, "steps": 900, "batch_size": 128, "use_tid": False}),
        ("R2_raw13_small_370K",   {"c_in": 13, "d_model": 96,  "n_layers": 3, "n_heads": 4, "lr": 1.0e-3, "steps": 900, "batch_size": 128, "use_tid": False}),
        ("R2_raw13_medium_852K",  {"c_in": 13, "d_model": 128, "n_layers": 4, "n_heads": 4, "lr": 8.0e-4, "steps": 900, "batch_size": 128, "use_tid": False}),
        ("R2_raw13_large_2800K",  {"c_in": 13, "d_model": 192, "n_layers": 6, "n_heads": 6, "lr": 5.0e-4, "steps": 900, "batch_size": 96,  "use_tid": False}),
        ("M2_v3_tiny_full",       {"c_in": 16, "d_model": 64,  "n_layers": 3, "n_heads": 4, "lr": 1.2e-3, "steps": 900, "batch_size": 128, "use_tid": True}),
        ("M3_v3_small_full",      {"c_in": 16, "d_model": 96,  "n_layers": 3, "n_heads": 4, "lr": 1.0e-3, "steps": 900, "batch_size": 128, "use_tid": True}),
        ("M4_v3_medium_full",     {"c_in": 16, "d_model": 128, "n_layers": 4, "n_heads": 4, "lr": 8.0e-4, "steps": 900, "batch_size": 128, "use_tid": True}),
        ("M5_v3_large_full",      {"c_in": 16, "d_model": 192, "n_layers": 6, "n_heads": 6, "lr": 5.0e-4, "steps": 900, "batch_size": 96,  "use_tid": True}),
    ]

    trained_models: Dict[str, Axial2Dv3] = {}
    for mname, cfg in ladder:
        print(f"\n--- Training {mname} (c_in={cfg['c_in']} d={cfg['d_model']} L={cfg['n_layers']} H={cfg['n_heads']}) ---", flush=True)
        mdl, meta = train_one(mname, cfg, X_tr, E_tr, y_tr, gid_tr, scales_by_gid, device)
        trained_models[mname] = mdl
        mdl_cpu = mdl.to(torch.device("cpu")).eval()
        g_bench, _ = build_v3_features_np(em_npz[f"{next(iter(em_meta))}__X"][:64], fit_sku_scale(em_npz[f"{next(iter(em_meta))}__X"]), None, c_in=cfg["c_in"])
        with torch.no_grad():
            _ = mdl_cpu(torch.from_numpy(g_bench[:4]))
            t_c = time.perf_counter()
            _ = mdl_cpu(torch.from_numpy(g_bench))
            cpu_ms = (time.perf_counter() - t_c) * 1000.0 / 64.0
        meta["torch_cpu_ms_per_span"] = round(cpu_ms, 2)
        meta["c_in"] = cfg["c_in"]
        mdl.to(device)

        def _make_scorer(m, use_t):
            return lambda raw120, sku, se: score_model_torch(m, raw120, sku, se if use_t else None, device)

        ev = benchmark_all(mname, _make_scorer(mdl, cfg["use_tid"]), em_npz, em_meta, ho_npz, ho_meta, use_tid=cfg["use_tid"])
        if cfg["use_tid"]:
            ev_raw = benchmark_all(mname + "_raw", _make_scorer(mdl, False), em_npz, em_meta, ho_npz, ho_meta, use_tid=False)
            ev["exp_m_live_raw120_only"] = ev_raw["exp_m_live_openrouter"]
        results["models"][mname] = {"meta": meta, "eval": ev}
        (DATA_DIR / "suite124_results.json").write_text(json.dumps(results, indent=2))
        print(
            f"  DONE {mname}: params={meta['n_params']:,} ({meta['est_int8_kib']} KiB) | "
            f"ExpM LOPO FA={ev['exp_m_live_openrouter']['lopo_honest_fa']} "
            f"1017={ev['exp_m_live_openrouter']['swap_1017']['prompt_auroc']} "
            f"fp4={ev['exp_m_live_openrouter']['relace_fp4']['prompt_auroc']} | "
            f"DH rep115={ev['exp_dh']['hidden_rep_pen_115']['catch_matched']} | "
            f"DI fp3_4L={ev['exp_di']['rtn_mxfp3_4L']['catch_matched']} | "
            f"DO coerce(prose)={ev['exp_do']['tool_subvert_type_coerce']['catch_prose_cal']} | "
            f"DO rep110(prose)={ev['exp_do']['tool_subvert_rep_pen_110']['catch_prose_cal']} | "
            f"Gemma4 k4={ev['reverse_zeroshot_small_labs']['gemma4_4k_t10']['Xl_k4']['auroc']}",
            flush=True,
        )

    # Export winning R2_raw13_small_370K to per-channel INT8 pure-NumPy .npz & verify parity
    win = trained_models["R2_raw13_small_370K"]
    out_npz = DATA_DIR / "axial_2d_v3_scale_tx_int8.npz"
    sz = export_int8_npz(win, out_npz)
    ax_v3 = Axial2DScaleTxNumpy(weights_path=out_npz, version="v3")
    ev_v3 = benchmark_all("SHIP_v3_int8_numpy", lambda r, s, _e: ax_v3.anomaly_score(r, s), em_npz, em_meta, ho_npz, ho_meta, use_tid=False)
    results["shipped_v3_int8_numpy"] = {"weights_kib": round(sz / 1024.0, 2), "n_params": ax_v3.param_count, "eval": ev_v3}
    (DATA_DIR / "suite124_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n=== ALL MODELS + INT8 EXPORT ({sz / 1024.0:.1f} KiB) COMPLETE -> data/suite124/suite124_results.json ===", flush=True)


if __name__ == "__main__":
    main()
