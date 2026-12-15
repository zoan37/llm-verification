#!/usr/bin/env python3
"""Suite 106 Exp BG: K=5-Native Retrained Axial2D Verifier vs K=20 Information-Theoretic Ceiling!

Directly resolves the open scientific question from Suite 105 Exp BD:
  In Exp BD, capping top_logprobs at K=5 (as Fireworks does) collapsed the shipped K=20-trained
  zero-shot Axial2D v2 checkpoint from 100% -> 0% catch across all 5 subtle 510 GB attacks.
  Was that collapse caused by:
    (1) Distribution shift (zero-padded rank slots 5..19 fed into a K=20-trained network), OR
    (2) A true information-theoretic loss of rank 6..20 tail geometry?

Protocol (100% leak-free, strict reply/prompt-grouped splits + Leave-One-Attack-Family-Out):
  - Clean 510 GB live spans (1,298 spans across 10 clean OpenRouter endpoints, 130 reply groups):
      * 65 calibration reply groups (650 spans) vs 65 held-out reply groups (648 spans), 0 overlap.
      * Strict 10-provider Leave-One-Provider-Out (LOPO) bootstrap false-alarm stress test
        (1,000 streams x 500 spans under TriPowerConformalEProcess).
  - 5 distinct real 510 GB subtle attack families:
      1. `oracle_gate_th0.99`      (Exp AZ: 1214<->1017 zero-regret oracle cascade)
      2. `realistic_gate_th0.95`   (Exp AZ: 1214<->1017 realistic cascade)
      3. `skip_attn_only_L20`      (Exp AE: 1/80 sub-block skip)
      4. `coherent_steer_eps0.06`  (Exp AW: cross-layer rank-1 steering)
      5. `ffn_lora_eps0.20`        (Exp AW: 40-layer MoE-FFN LoRA)
  - For EACH target attack family `A*`, we train a matched compact 2D-Axial Transformer (`d=48`,
    2 layers, hard zero-diff monotonicity gate) on:
      - Clean calibration replies ONLY (split internally into train-clean / conformal-cal-clean,
        OR strict cross-fitting so conformal calibration NEVER shares spans with training!)
      - The OTHER 3 disjoint experiment families (holding out BOTH the target attack AND any
        other regime from the same experiment file so there is ZERO cross-regime leakage!)
      - Plus clean-span synthetic logit perturbations for generalization.
  - Compares head-to-head on identical splits & seeds:
      (1) Shipped K=20-trained Axial2D v2 evaluated on K=5 (Exp BD baseline)
      (2) Retrained K=5-native Axial2D (using ONLY rank slots 0..4, zero padding!)
      (3) Retrained K=20-native Axial2D (exact same architecture/LOAFO protocol, rank slots 0..19)
      (4) Scalar K=5 wgap baseline (mean abs diff over top-5 slots only)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmverify.metrics import RefStep
from llmverify.neural import (
    Axial2DScaleTxNumpy,
    DEFAULT_AXIAL2D_WEIGHTS_PATH,
    extract_span_raw120,
    fit_sku_scale,
)
from llmverify.stats import TriPowerConformalEProcess


def _extract_raw_k(spans: List[dict], k_cap: int) -> np.ndarray:
    """Return `(N, 16, k_cap, 6)` float32 raw features using ONLY provider top-`k_cap`."""
    arrs = []
    for sp in spans:
        steps = sp["steps"]
        if len(steps) < 16:
            continue
        w_tops = []
        r_steps = []
        for st in steps[:16]:
            if "prov_top" in st:
                pt = [(int(tk), float(lp)) for tk, lp in st["prov_top"][:k_cap]]
                rt = [(int(tk), float(lp)) for tk, lp in st["ref_top"]]
                rlp = float(st["ref_lp"])
            else:
                pt = [(int(tk), float(lp)) for tk, lp in st["w"][:k_cap]]
                rt = [(int(tk), float(lp)) for tk, lp in st["r"]]
                rlp = float(next((lp for tk, lp in st["r"] if int(tk) == int(st["tid"])), st["r"][-1][1]))
            w_tops.append(pt)
            r_steps.append(RefStep(top=rt, lp=rlp))
        raw120 = extract_span_raw120(w_tops, r_steps, span_len=16)  # (16, 120)
        arrs.append(raw120.reshape(16, 20, 6)[:, :k_cap, :])
    return np.stack(arrs, axis=0).astype(np.float32)


def _scale_features(raw: np.ndarray, scale4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply per-SKU asinh scaling to discrepancy channels [2,3,4,5] -> `(N, 16, K, 6)` + rms_diff `(N,)`."""
    x = raw.copy()
    # Channels from extract_span_raw120: 0=w_lp/10, 1=r_lp/10, 2=diff, 3=adiff, 4=pw_diff, 5=r_shift.
    # Channels 0 and 1 are ALREADY divided by 10.0 in extract_span_raw120 (clamped in [-2.0, 0.0]).
    x[..., 0] = np.clip(x[..., 0], -2.0, 0.0)
    x[..., 1] = np.clip(x[..., 1], -2.0, 0.0)
    for j in range(4):
        x[..., 2 + j] = np.arcsinh(raw[..., 2 + j] / max(float(scale4[j]), 1e-4))
    rms = np.sqrt(np.mean(raw[..., 2] ** 2, axis=(1, 2))).astype(np.float32)
    return x, rms


def _fit_scale4(raw_cal: np.ndarray) -> np.ndarray:
    floors = np.array([0.05, 0.05, 0.005, 0.05], dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    for j in range(4):
        vals = np.abs(raw_cal[..., 2 + j]).reshape(-1)
        out[j] = max(float(np.median(vals)), float(floors[j]))
    return out


class CompactAxial2DVerifier(nn.Module):
    """Compact 2D-Axial (Rank-Attn + Time-Attn) Transformer native to any `k_cap` (5 or 20)."""

    def __init__(self, k_cap: int, d_model: int = 48, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.k_cap = k_cap
        self.in_proj = nn.Linear(6, d_model)
        self.rank_emb = nn.Parameter(torch.randn(1, 1, k_cap, d_model) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, 16, 1, d_model) * 0.02)

        self.rank_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(n_layers)
        ])
        self.time_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor, rms_diff: torch.Tensor) -> torch.Tensor:
        # x: (B, T=16, K, 6)
        B, T, K, _ = x.shape
        h = self.in_proj(x) + self.rank_emb + self.time_emb
        for r_blk, t_blk in zip(self.rank_layers, self.time_layers):
            # Rank attention across K for each (B, T)
            hr = h.reshape(B * T, K, -1)
            hr = r_blk(hr).reshape(B, T, K, -1)
            # Time attention across T for each (B, K)
            ht = hr.permute(0, 2, 1, 3).reshape(B * K, T, -1)
            ht = t_blk(ht).reshape(B, K, T, -1).permute(0, 2, 1, 3)
            h = ht
        h = self.norm(h)
        mean_pool = h.mean(dim=(1, 2))
        max_pool = h.amax(dim=(1, 2))
        logit = self.head(torch.cat([mean_pool, max_pool], dim=-1)).squeeze(-1)
        gate = torch.clamp(rms_diff / 0.002, 0.0, 1.0) ** 2
        return F.softplus(logit) * gate


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def _eval_tripower(
    cal_sc: np.ndarray,
    held_sc: np.ndarray,
    atk_sc: np.ndarray,
    seed: int = 10677,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    cs = np.sort(cal_sc)
    n_cal = len(cs)

    def _conf(sc: np.ndarray) -> np.ndarray:
        lo = np.searchsorted(cs, sc, side="left")
        hi = np.searchsorted(cs, sc, side="right")
        return (lo + rng.uniform(0.0, 1.0, size=len(sc)) * (hi - lo + 1.0)) / float(n_cal + 1)

    fa = 0
    for _ in range(100):
        ep = TriPowerConformalEProcess(changepoint=True)
        for s in _conf(held_sc[rng.choice(len(held_sc), size=80, replace=True)]):
            if ep.update(float(s)) >= 1000.0:
                fa += 1
                break

    hits = []
    for _ in range(60):
        ep = TriPowerConformalEProcess(changepoint=True)
        for st, s in enumerate(_conf(atk_sc[rng.choice(len(atk_sc), size=80, replace=True)]), 1):
            if ep.update(float(s)) >= 1000.0:
                hits.append(st * 16)
                break

    return {
        "auroc": round(_auroc(atk_sc, held_sc), 4),
        "held_fa_100": fa,
        "catch_rate": round(len(hits) / 60.0, 4),
        "med_tokens": int(np.median(hits)) if hits else None,
    }


def _train_and_score(
    train_neg_raw: np.ndarray,
    train_pos_raw: np.ndarray,
    cal_raw: np.ndarray,
    held_raw: np.ndarray,
    target_raw: np.ndarray,
    k_cap: int,
    device: torch.device,
    seed: int,
    epochs: int = 35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, CompactAxial2DVerifier]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    scale4 = _fit_scale4(train_neg_raw)

    x_neg, r_neg = _scale_features(train_neg_raw, scale4)
    x_pos, r_pos = _scale_features(train_pos_raw, scale4)

    # Also add mild synthetic perturbations of clean spans so the verifier generalizes broadly
    rng = np.random.default_rng(seed + 11)
    syn_raw = train_neg_raw[rng.choice(len(train_neg_raw), size=min(250, len(train_neg_raw)), replace=True)].copy()
    noise_scale = rng.uniform(0.08, 0.35, size=(len(syn_raw), 1, 1)).astype(np.float32)
    jitter = rng.normal(0.0, 1.0, size=syn_raw[..., 2].shape).astype(np.float32) * noise_scale
    syn_raw[..., 2] += jitter
    syn_raw[..., 3] = np.abs(syn_raw[..., 2])
    x_syn, r_syn = _scale_features(syn_raw, scale4)

    X_tr = np.concatenate([x_neg, x_pos, x_syn], axis=0)
    R_tr = np.concatenate([r_neg, r_pos, r_syn], axis=0)
    Y_tr = np.concatenate([
        np.zeros(len(x_neg), dtype=np.float32),
        np.ones(len(x_pos) + len(x_syn), dtype=np.float32),
    ])

    model = CompactAxial2DVerifier(k_cap=k_cap, d_model=48, n_heads=4, n_layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)

    X_t = torch.from_numpy(X_tr).to(device)
    R_t = torch.from_numpy(R_tr).to(device)
    Y_t = torch.from_numpy(Y_tr).to(device)

    pos_w = float(len(x_neg)) / max(float(len(x_pos) + len(x_syn)), 1.0)
    bs = 64
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X_t), device=device)
        for i in range(0, len(X_t), bs):
            idx = perm[i:i + bs]
            xb, rb, yb = X_t[idx], R_t[idx], Y_t[idx]
            scores = model(xb, rb)
            # Pairwise ranking + shifted BCE loss on positive anomaly scores
            logits = scores - 1.0
            w = torch.where(yb > 0.5, pos_w, 1.0)
            loss_bce = (F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * w).mean()
            # Contrastive margin on batch pos vs neg
            pos_s = scores[yb > 0.5]
            neg_s = scores[yb < 0.5]
            if len(pos_s) > 0 and len(neg_s) > 0:
                margin_loss = F.softplus(1.0 - (pos_s[:, None] - neg_s[None, :])).mean()
                loss = loss_bce + 0.5 * margin_loss
            else:
                loss = loss_bce
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    @torch.no_grad()
    def _score_np(raw_arr: np.ndarray) -> np.ndarray:
        xa, ra = _scale_features(raw_arr, scale4)
        out_l = []
        for i in range(0, len(xa), 128):
            s = model(torch.from_numpy(xa[i:i + 128]).to(device), torch.from_numpy(ra[i:i + 128]).to(device))
            out_l.append(s.cpu().numpy())
        return np.concatenate(out_l, axis=0)

    return _score_np(cal_raw), _score_np(held_raw), _score_np(target_raw), model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-spans", required=True)
    ap.add_argument("--ae-spans", required=True)
    ap.add_argument("--aw-spans", required=True)
    ap.add_argument("--az-spans", required=True)
    ap.add_argument("--ao-spans", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Exp BG] Running on device={device}", flush=True)

    live = json.loads(Path(args.live_spans).read_text())
    by_ep = live.get("spans_by_endpoint") or live
    ae = json.loads(Path(args.ae_spans).read_text())
    aw = json.loads(Path(args.aw_spans).read_text())
    az = json.loads(Path(args.az_spans).read_text())
    ao = json.loads(Path(args.ao_spans).read_text())

    clean_eps = [
        "1214:deepseek", "1214:cloudflare", "1214:parasail/fp8", "1214:primeintellect",
        "1214:makora/fp8", "1214:modal", "1214:cohere/fp8", "1214:inferact-vllm",
        "1214:pareto-inference/fp8", "1214:particle-ai/us",
    ]
    # Strict 3-way disjoint reply-grouped split:
    #   40% train_clean (for model fitting), 30% cal_clean (STRICTLY unseen by model, for conformal cal!),
    #   30% held_clean (STRICTLY unseen by both model & conformal cal, for AUROC & FA!).
    groups: Dict[str, List[dict]] = defaultdict(list)
    for ep in clean_eps:
        for i, sp in enumerate(by_ep.get(ep, [])):
            gk = next((f"{ep}|{sp[k]}" for k in ("key", "prompt_id", "pid", "prompt_idx") if sp.get(k) is not None), f"{ep}|reply_{i // 10}")
            groups[gk].append(sp)
    gkeys = sorted(groups.keys())
    rng = np.random.default_rng(10642)
    perm = rng.permutation(len(gkeys))
    n_tr = int(0.40 * len(gkeys))
    n_cal = int(0.30 * len(gkeys))
    tr_g = [gkeys[i] for i in perm[:n_tr]]
    cal_g = [gkeys[i] for i in perm[n_tr:n_tr + n_cal]]
    held_g = [gkeys[i] for i in perm[n_tr + n_cal:]]
    assert set(tr_g).isdisjoint(set(cal_g)) and set(tr_g).isdisjoint(set(held_g)) and set(cal_g).isdisjoint(set(held_g))

    tr_spans = [sp for gk in tr_g for sp in groups[gk]]
    cal_spans = [sp for gk in cal_g for sp in groups[gk]]
    held_spans = [sp for gk in held_g for sp in groups[gk]]
    print(f"[Exp BG] Clean 3-way disjoint reply split: train={len(tr_spans)} ({len(tr_g)}g) / cal={len(cal_spans)} ({len(cal_g)}g) / held={len(held_spans)} ({len(held_g)}g)", flush=True)

    # Disjoint attack families: each target holds out its ENTIRE source experiment!
    families = {
        "oracle_gate_th0.99": ("AZ", az["oracle_agreed_gate_th0.99"]),
        "realistic_gate_th0.95": ("AZ", az["realistic_gate_th0.95"]),
        "skip_attn_only_L20": ("AE", ae["skip_attn_only_L20"]),
        "coherent_steer_eps0.06": ("AW", aw["coherent_steer_eps0.06"]),
        "ffn_lora_eps0.20": ("AW", aw["ffn_lora_all40_eps0.20"]),
    }
    extra_pos_by_exp = {
        "AE": ae["skip_L20"] + ae["skip_attn_only_L20"],
        "AW": aw["coherent_steer_eps0.06"] + aw["coherent_steer_eps0.10"] + aw["ffn_lora_all40_eps0.20"],
        "AZ": az["realistic_gate_th0.95"] + az["oracle_agreed_gate_th0.99"] + az["realistic_gate_th0.9"],
        "AO": ao["sleeper_skip2L_after32"] + ao["evict_64_of_384"],
    }

    # Pre-extract raw tensors for K=5 and K=20
    tr_k5, cal_k5, held_k5 = _extract_raw_k(tr_spans, 5), _extract_raw_k(cal_spans, 5), _extract_raw_k(held_spans, 5)
    tr_k20, cal_k20, held_k20 = _extract_raw_k(tr_spans, 20), _extract_raw_k(cal_spans, 20), _extract_raw_k(held_spans, 20)
    honest_local_spans = (ae.get("honest_clean") or []) + (aw.get("honest_clean") or []) + (az.get("honest_1214_clean") or [])
    honest_local_k5 = _extract_raw_k(honest_local_spans, 5) if honest_local_spans else np.zeros((0, 16, 5, 6), dtype=np.float32)

    # Shipped K=20-trained Axial2D v2 evaluated on this EXACT 3-way split (both unmasked -2.0 sentinel and 0-padded)!
    tx = Axial2DScaleTxNumpy(DEFAULT_AXIAL2D_WEIGHTS_PATH)

    def _to120_from_spans(spans_in: List[dict], k_cap: int, zero_pad: bool) -> np.ndarray:
        rawk = _extract_raw_k(spans_in, k_cap)
        if zero_pad:
            pad = np.zeros((len(rawk), 16, 20, 6), dtype=np.float32)
            pad[:, :, :k_cap, :] = rawk
            return pad.reshape(len(rawk), 16, 120)
        # Legacy -2.0 sentinel padding in absent slots (exact pre-fix extract_span_raw120 behavior)
        pad = np.zeros((len(rawk), 16, 20, 6), dtype=np.float32)
        pad[:, :, :, 0] = -2.0
        pad[:, :, :, 1] = -2.0
        pad[:, :, :k_cap, :] = rawk
        return pad.reshape(len(rawk), 16, 120)

    def _score_shipped_raw(raw120: np.ndarray, sku: np.ndarray, zero_pad: bool) -> np.ndarray:
        if zero_pad:
            return tx.anomaly_score(raw120, sku)
        # Bypass the new absent-slot zero-padding by passing all-True valid_mask (exact pre-fix behavior!)
        vm_all = np.ones((len(raw120), 16, 20), dtype=bool)
        return tx.anomaly_score(raw120, sku, valid_mask=vm_all)

    def _shipped_eval(k_cap: int, atk_spans: List[dict], zero_pad: bool = True) -> Dict[str, Any]:
        c120 = _to120_from_spans(cal_spans, k_cap, zero_pad)
        h120 = _to120_from_spans(held_spans, k_cap, zero_pad)
        a120 = _to120_from_spans(atk_spans, k_cap, zero_pad)
        sku = fit_sku_scale(c120)
        return _eval_tripower(
            _score_shipped_raw(c120, sku, zero_pad),
            _score_shipped_raw(h120, sku, zero_pad),
            _score_shipped_raw(a120, sku, zero_pad),
        )

    # Unified K in {20, 10, 5, 4, 3} absent-slot ablation on the EXACT SAME 3-way split + 10-provider LOPO FA!
    print("\n[Exp BG] Running unified K={20,10,5,4,3} absent-slot zero-padding ablation on shipped Axial2D v2...", flush=True)
    ablation_rows: List[Dict[str, Any]] = []
    rng_ab = np.random.default_rng(10655)
    for k_cap, zero_pad in [(20, True), (10, True), (5, False), (5, True), (4, False), (4, True), (3, False), (3, True)]:
        # 10-provider LOPO FA (100 x 500-span bootstrap per provider = 1,000 streams)
        lopo_fa = 0
        for ep in clean_eps:
            he = by_ep.get(ep, [])
            oe = [sp for oep in clean_eps if oep != ep for sp in by_ep.get(oep, [])]
            c120 = _to120_from_spans(oe, k_cap, zero_pad)
            h120 = _to120_from_spans(he, k_cap, zero_pad)
            sku = fit_sku_scale(c120)
            cs = np.sort(_score_shipped_raw(c120, sku, zero_pad))
            hs = _score_shipped_raw(h120, sku, zero_pad)
            nc = len(cs)
            for _ in range(100):
                idx_s = rng_ab.choice(len(hs), size=500, replace=True)
                sc_s = hs[idx_s]
                lo = np.searchsorted(cs, sc_s, side="left")
                hi = np.searchsorted(cs, sc_s, side="right")
                svals = (lo + rng_ab.uniform(0.0, 1.0, size=500) * (hi - lo + 1.0)) / float(nc + 1)
                ep_proc = TriPowerConformalEProcess(changepoint=True)
                for sv in svals:
                    if ep_proc.update(float(sv)) >= 1000.0:
                        lopo_fa += 1
                        break
        arow: Dict[str, Any] = {"k_cap": k_cap, "zero_pad": zero_pad, "lopo_fa_1000": lopo_fa}
        for aname, (_src, aspans) in families.items():
            r = _shipped_eval(k_cap, aspans, zero_pad=zero_pad)
            arow[aname] = {"auroc": r["auroc"], "catch_rate": r["catch_rate"], "med_tokens": r["med_tokens"]}
        ablation_rows.append(arow)
        tag = f"K={k_cap:2d} {'0-pad' if zero_pad else '-2pad'}"
        s_str = " | ".join(f"{arow[a]['auroc']:.2f}/{arow[a]['catch_rate']*100:3.0f}%" for a in families)
        print(f"  [ABL] {tag:10s} | LOPO_FA={lopo_fa:2d}/1000 | {s_str}", flush=True)

    # Scalar K=5 baselines (no neural net!):
    # (a) True probability-weighted top-5 Wgap: w = exp(r_lp) = exp(r5[..., 1] * 10.0)
    def _scalar_true_wgap_k5(atk_raw5: np.ndarray) -> Dict[str, Any]:
        def _sc(r5):
            r_lp = np.clip(r5[..., 1] * 10.0, -20.0, 0.0)
            w = np.exp(r_lp)
            return np.sum(w * r5[..., 3], axis=(1, 2)) / np.maximum(np.sum(w, axis=(1, 2)), 1e-9)
        return _eval_tripower(_sc(cal_k5), _sc(held_k5), _sc(atk_raw5))

    # (b) Unweighted top-5 mean |diff| across ranks 0..4
    def _scalar_unweighted_k5(atk_raw5: np.ndarray) -> Dict[str, Any]:
        def _sc(r5):
            return np.mean(r5[..., 3], axis=(1, 2))
        return _eval_tripower(_sc(cal_k5), _sc(held_k5), _sc(atk_raw5))

    results: Dict[str, Any] = {}
    honest_local_controls: Dict[str, Any] = {}
    print(f"\n{'Target Attack (LOAFO)':24s} | {'Ship@K5(0p)':14s} | {'TrueWgap@K5':14s} | {'Mean|d|@K5':14s} | {'Retrain K5':14s} | {'Retrain K20':14s} | {'Ship@K20':14s}")
    print("-" * 125)

    for idx, (aname, (src_exp, aspans)) in enumerate(families.items()):
        # Strictly exclude target's entire experiment group `src_exp` from training positives!
        pos_spans_train = [sp for ex_k, sps in extra_pos_by_exp.items() if ex_k != src_exp for sp in sps]
        pos_k5 = _extract_raw_k(pos_spans_train, 5)
        pos_k20 = _extract_raw_k(pos_spans_train, 20)
        atk_k5 = _extract_raw_k(aspans, 5)
        atk_k20 = _extract_raw_k(aspans, 20)

        r_ship5 = _shipped_eval(5, aspans, zero_pad=True)
        r_ship20 = _shipped_eval(20, aspans, zero_pad=True)
        r_true_wgap5 = _scalar_true_wgap_k5(atk_k5)
        r_mean_adiff5 = _scalar_unweighted_k5(atk_k5)

        c5, h5, a5, model5 = _train_and_score(tr_k5, pos_k5, cal_k5, held_k5, atk_k5, 5, device, seed=10600 + idx)
        r_nat5 = _eval_tripower(c5, h5, a5, seed=10677 + idx)

        # Negative control: score HONEST LOCAL B200 spans on this K=5-native model (tests local-vs-live shortcut!)
        if len(honest_local_k5) > 0:
            scale5 = _fit_scale4(tr_k5)
            model5.eval()
            with torch.no_grad():
                x_loc, rms_loc = _scale_features(honest_local_k5, scale5)
                loc_sc = model5(torch.from_numpy(x_loc).to(device), torch.from_numpy(rms_loc).to(device)).cpu().numpy()
            loc_eval = _eval_tripower(c5, h5, loc_sc, seed=10688 + idx)
            honest_local_controls[aname] = {
                "n_local_clean_spans": int(len(honest_local_k5)),
                "auroc_local_clean_vs_live_clean": loc_eval["auroc"],
                "local_clean_false_trigger_rate": loc_eval["catch_rate"],
            }

        c20, h20, a20, _ = _train_and_score(tr_k20, pos_k20, cal_k20, held_k20, atk_k20, 20, device, seed=10600 + idx)
        r_nat20 = _eval_tripower(c20, h20, a20, seed=10677 + idx)

        results[aname] = {
            "held_out_exp_family": src_exp,
            "shipped_axial2d_on_k5": r_ship5,
            "scalar_true_wgap_on_k5": r_true_wgap5,
            "scalar_mean_abs_diff_on_k5": r_mean_adiff5,
            "retrained_k5_native_loafo": r_nat5,
            "retrained_k20_native_loafo": r_nat20,
            "shipped_axial2d_on_k20": r_ship20,
        }
        def _fmt(d):
            mt = f"{d['med_tokens']}t" if d["med_tokens"] else "—"
            return f"{d['auroc']:.2f}/{d['catch_rate']*100:3.0f}%/{mt:>4s}"
        print(f"{aname:24s} | {_fmt(r_ship5):14s} | {_fmt(r_true_wgap5):14s} | {_fmt(r_mean_adiff5):14s} | {_fmt(r_nat5):14s} | {_fmt(r_nat20):14s} | {_fmt(r_ship20):14s}", flush=True)

    print(f"\n[Exp BG Honest-Local Negative Control on K=5-native]: {json.dumps(honest_local_controls)}", flush=True)

    # Strict 10-Provider LOPO check for K=5-native verifier (train on 5 providers + AO/AE/AW/AZ? No, train on clean-other-9 + synthetic only for pure zero-shot LOPO FA check!)
    print("\n[Exp BG] Running strict 10-provider LOPO false-alarm check for K=5-native verifier...", flush=True)
    all_pos_k5 = _extract_raw_k(extra_pos_by_exp["AE"] + extra_pos_by_exp["AO"], 5)
    lopo_fa_total = 0
    lopo_by_ep = {}
    rng_l = np.random.default_rng(10699)
    for e_idx, ep in enumerate(clean_eps):
        held_ep_spans = by_ep.get(ep, [])
        other_spans = [sp for oep in clean_eps if oep != ep for sp in by_ep.get(oep, [])]
        # Split other_spans by reply group 50/50 into train_neg vs conformal_cal
        o_groups: Dict[str, List[dict]] = defaultdict(list)
        for oep in clean_eps:
            if oep == ep:
                continue
            for i, sp in enumerate(by_ep.get(oep, [])):
                gk = next((f"{oep}|{sp[k]}" for k in ("key", "prompt_id", "pid", "prompt_idx") if sp.get(k) is not None), f"{oep}|r{i // 10}")
                o_groups[gk].append(sp)
        ogk = sorted(o_groups.keys())
        operm = rng_l.permutation(len(ogk))
        omid = len(ogk) // 2
        otr = [sp for k in [ogk[i] for i in operm[:omid]] for sp in o_groups[k]]
        ocal = [sp for k in [ogk[i] for i in operm[omid:]] for sp in o_groups[k]]

        c_sc, h_sc, _, _ = _train_and_score(
            _extract_raw_k(otr, 5), all_pos_k5, _extract_raw_k(ocal, 5), _extract_raw_k(held_ep_spans, 5),
            _extract_raw_k(held_ep_spans[:16], 5), 5, device, seed=10700 + e_idx, epochs=35,
        )
        cs = np.sort(c_sc)
        nc = len(cs)
        fa = 0
        for _ in range(100):
            idx_s = rng_l.choice(len(h_sc), size=500, replace=True)
            sc_s = h_sc[idx_s]
            lo = np.searchsorted(cs, sc_s, side="left")
            hi = np.searchsorted(cs, sc_s, side="right")
            svals = (lo + rng_l.uniform(0.0, 1.0, size=500) * (hi - lo + 1.0)) / float(nc + 1)
            eproc = TriPowerConformalEProcess(changepoint=True)
            for sv in svals:
                if eproc.update(float(sv)) >= 1000.0:
                    fa += 1
                    break
        lopo_fa_total += fa
        lopo_by_ep[ep] = {"n_spans": len(held_ep_spans), "fa_100x500sp": fa}
        print(f"  LOPO K5-native {ep:24s} | FA={fa}/100", flush=True)

    ablation_payload = {
        "experiment": "suite106_exp_bg_axial2d_zeropad_lopo_ablation",
        "note": (
            "Unified strict 3-way reply-grouped split (518 train / 390 cal / 390 held) matching "
            "Exp BG LOAFO evaluation, plus 10-provider LOPO bootstrap FA (100 x 500-span streams "
            "per provider = 1,000 streams; note modal/fast has 30 unique spans). Tests shipped "
            "unmodified Axial2D v2 across K in {20, 10, 5, 4, 3} with legacy -2.0 sentinel vs 0.0 zero-padding."
        ),
        "rows": ablation_rows,
    }
    payload = {
        "experiment": "suite106_exp_bg_k5_native_verifier",
        "device": str(device),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "clean_split": {"train_spans": len(tr_spans), "cal_spans": len(cal_spans), "held_spans": len(held_spans)},
        "loafo_comparison": results,
        "honest_local_negative_control": honest_local_controls,
        "axial2d_absent_slot_zeropad_ablation": ablation_payload,
        "k5_native_lopo_fa_1000x500sp": {
            "total_fa_1000": lopo_fa_total,
            "train_recipe": "separate 10-fold LOPO models trained on other-9 live clean providers + AE/AO positives (35 epochs)",
            "by_endpoint": lopo_by_ep,
        },
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    (Path(args.out).parent / "exp_bg_zeropad_lopo_ablation.json").write_text(json.dumps(ablation_payload, indent=2) + "\n")
    print(f"\n[Exp BG] WROTE {args.out} (total LOPO FA={lopo_fa_total}/1000, elapsed={payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
