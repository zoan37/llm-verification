#!/usr/bin/env python3
"""Suite 130: `BlackBox1D` — A ~64 KiB Pure-NumPy Zero-Logprobs 1D Sequence Transformer Verifier.

Unlike `Axial2D` (which requires cooperative provider top-K logprobs), `BlackBox1D` uses ZERO
provider logprobs — ONLY the referee's own per-token sequence `(chosen_lp, regret, agree1)` over
16-token spans, capturing confidence-weighted flips (`log1p(regret) * exp(top1_lp)`), probability
gaps, and temporal flip bursts.

Trained strictly on experiment-disjoint 510 GB `TRAIN_EXPS` (with exact per-experiment clean
normalization) and benchmarked head-to-head against scalar `mean_regret` on:
  1. Live Wave 1 (26 endpoints + 3 1017 controls) & Wave 2 (9 endpoints x 24 unseen short T=0)
     OpenRouter endpoints — including zero-logprob `featherless/fp8`, `tenstorrent/fp8`, `deepinfra/fp8`!
  2. Held-out 510 GB surgical suites: Exp DH (prose prompt tamper + post-logit sampler cheats!),
     Exp DI (4-layer FP3 + 19-turn history truncation), and Exp DR (multilingual cold-expert trap).
  3. Zero-shot 3rd-vendor silicon transfer onto real 2x AMD Instinct MI325X (Suite 127).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPAN_LEN = 16
C_IN = 8

TRAIN_EXPS = [
    "exp_ae_spans_b200.json",
    "exp_ao_spans_b200.json",
    "exp_as_spans_b200.json",
    "exp_aw_spans_b200.json",
    "exp_bc_engram_spans_b200.json",
    "exp_br_mhc_spans_b200.json",
    "exp_bv_moe_router_spans_h200.json",
    "exp_bx_component_faults_spans_b200.json",
    "exp_cd_bitwidth_sleeper_spans_b200.json",
    "exp_ce_sys_tamper_spans_h200.json",
    "exp_cf_multitenant_batch_spans_b200.json",
    "exp_ck_vlm_spans_h200.json",
    "exp_cl_spans_b200.json",
    "exp_cn_spans_h200.json",
    "exp_co_spans_b200.json",
    "exp_cp_spans_h200.json",
    "exp_cq_spans_b200.json",
    "exp_cr_spans_b200.json",
    "exp_cs_spans_b200.json",
    "exp_cx_spans_b200.json",
    "exp_cy_spans_b200.json",
    "exp_cz_spans_b200.json",
    "exp_da_spans_b200.json",
    "exp_db_spans_b200.json",
    "exp_dc_spans_b200.json",
    "exp_dd_spans_b200.json",
    "exp_de_spans_b200.json",
    "exp_df_spans_b200.json",
    "exp_dg_spans_b200.json",
    "exp_dk_spans_b200.json",
    "exp_dl_spans_b200.json",
    "exp_dm_spans_b200.json",
    "exp_dn_spans_b200.json",
]

HELDOUT_EXPS = [
    "exp_dh_spans_h200.json",
    "exp_di_spans_b200.json",
    "exp_dr_spans_h200.json",
]

EXCLUDE_TRAIN_SUBSTRS = (
    "stale_buf", "no_op", "moe_cold_prune_12pct", "moe_cold_prune_25pct",
    "vlm_aligner_int4", "adaptive_very_confident", "solo_router_int4_row",
    "solo_lmhead_int4_row", "stack_2_shared", "stack_3_plus",
)


def is_clean_regime(name: str) -> bool:
    low = name.lower()
    if any(k in low for k in ("clean", "honest", "batch_b", "target_honest", "spec_lossless", "mhc_fn_bf16", "mhc_fn_fp8", "mhc_bf16", "mhc_fp8")):
        if any(bad in low for bad in ("mhc_deep", "zero", "bypass", "prune", "drop", "evict", "stride", "steer", "lora", "int3", "int4", "int6")):
            return False
        return True
    return False


def parse_top20(step: Any) -> List[Tuple[int, float]]:
    if isinstance(step, dict):
        items = [(int(k), float(v)) for k, v in step.items()]
        items.sort(key=lambda x: -x[1])
        return items[:20]
    if isinstance(step, (list, tuple)):
        return [(int(it[0]), float(it[1])) for it in step[:20] if isinstance(it, (list, tuple)) and len(it) >= 2]
    return []


def extract_bb_raw3_from_span(sp: Any) -> Optional[np.ndarray]:
    """Return `(16, 3)` float32 array `[chosen_lp, regret, agree1]` using ZERO provider logprobs."""
    if not isinstance(sp, dict):
        return None
    rt = sp.get("ref_top20")
    tids = sp.get("token_ids") or sp.get("chosen_ids")
    if isinstance(rt, list) and isinstance(tids, list) and len(rt) >= SPAN_LEN and len(tids) >= SPAN_LEN:
        arr = np.zeros((SPAN_LEN, 3), dtype=np.float32)
        for t in range(SPAN_LEN):
            r_top = parse_top20(rt[t])
            if not r_top:
                return None
            rmap = {tid: lp for tid, lp in r_top}
            top1_tid, top1_lp = r_top[0]
            etid = int(tids[t])
            clp = rmap[etid] if etid in rmap else r_top[-1][1] - 1.0
            reg = max(0.0, top1_lp - clp)
            ag1 = 1.0 if etid == top1_tid else 0.0
            arr[t] = (max(-20.0, clp), min(20.0, reg), ag1)
        return arr
    steps = sp.get("steps")
    if isinstance(steps, list) and len(steps) >= SPAN_LEN:
        arr = np.zeros((SPAN_LEN, 3), dtype=np.float32)
        for t in range(SPAN_LEN):
            st = steps[t]
            r_top = parse_top20(st.get("ref_top20") or st.get("ref_top"))
            tid = st.get("chosen_id")
            if tid is None:
                tid = st.get("tid")
            if tid is None:
                tid = st.get("token_id")
            if not r_top or tid is None:
                return None
            rmap = {k: v for k, v in r_top}
            top1_tid, top1_lp = r_top[0]
            etid = int(tid)
            clp = rmap[etid] if etid in rmap else r_top[-1][1] - 1.0
            reg = max(0.0, top1_lp - clp)
            ag1 = 1.0 if etid == top1_tid else 0.0
            arr[t] = (max(-20.0, clp), min(20.0, reg), ag1)
        return arr
    return None


def build_bb_features(raw3: np.ndarray, reg_scale: float = 0.05) -> np.ndarray:
    """Convert `(..., 16, 3)` `[chosen_lp, regret, agree1]` -> `(..., 16, 8)` zero-logprob features."""
    clp = np.clip(raw3[..., 0], -20.0, 0.0)
    reg = np.clip(raw3[..., 1], 0.0, 20.0)
    ag1 = raw3[..., 2]
    top1_lp = np.clip(clp + reg, -20.0, 0.0)
    p_top1 = np.exp(top1_lp)
    p_cho = np.exp(clp)
    disagree = 1.0 - ag1
    log_reg = np.log1p(reg)
    reg_norm = np.clip(reg / max(reg_scale, 0.01), 0.0, 20.0) / 5.0
    prob_gap = np.clip(p_top1 - p_cho, 0.0, 1.0)
    conf_flip = log_reg * p_top1
    # Local 3-step flip burst (neighbor density)
    pad = np.pad(disagree, [(0, 0)] * (disagree.ndim - 1) + [(1, 1)], mode="constant")
    burst = 0.5 * (pad[..., :-2] + pad[..., 2:])
    # Step-to-step regret jump
    rpad = np.pad(log_reg, [(0, 0)] * (log_reg.ndim - 1) + [(1, 0)], mode="edge")
    reg_delta = np.abs(log_reg - rpad[..., :-1])
    return np.stack([log_reg, reg_norm, disagree, p_top1, prob_gap, conf_flip, burst, reg_delta], axis=-1).astype(np.float32)


def fit_bb_scale(clean_raw3: np.ndarray) -> float:
    regs = np.clip(clean_raw3[..., 1], 0.0, 20.0)
    rms = float(np.sqrt(np.mean(regs * regs)))
    return max(rms, 0.02)


class BlackBox1DTx(nn.Module):
    """Compact ~58K-param 1D Pre-Norm Sequence Transformer for zero-logprob verification."""

    def __init__(self, c_in: int = C_IN, d_model: int = 48, n_layers: int = 2, n_heads: int = 4, ff_dim: int = 96):
        super().__init__()
        self.in_proj = nn.Linear(c_in, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, SPAN_LEN, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model * 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x) + self.pos_emb
        h = self.norm(self.enc(h))
        h_mean = h.mean(dim=1)
        h_rms = torch.sqrt((h * h).mean(dim=1) + 1e-6)
        h_max = h.max(dim=1).values
        return self.head(torch.cat([h_mean, h_rms, h_max], dim=-1)).squeeze(-1)


def score_model_with_zero_gate(model: BlackBox1DTx, raw3: np.ndarray, reg_scale: float) -> np.ndarray:
    feats = build_bb_features(raw3, reg_scale)
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(feats), 512):
            xb = torch.from_numpy(feats[s : s + 512])
            out.append(torch.sigmoid(model(xb)).numpy())
    probs = np.concatenate(out, axis=0) if out else np.zeros((0,), dtype=np.float32)
    # Exact zero-diff gate: bit-exact spans (zero regret & zero top-1 flips) score 0.0
    max_reg = raw3[..., 1].max(axis=1)
    n_flips = (1.0 - raw3[..., 2]).sum(axis=1)
    gate = np.clip((max_reg + 0.05 * n_flips) / 0.01, 0.0, 1.0) ** 2
    return (probs * gate).astype(np.float32)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def eval_conformal_bootstrap(cal: np.ndarray, test: np.ndarray, n_streams: int = 80, max_spans: int = 80, seed: int = 130) -> Dict[str, Any]:
    from llmverify.neural import MultiPowerConformalEProcess

    rng = np.random.default_rng(seed)
    n_cross = 0
    toks = []
    for _ in range(n_streams):
        ep = MultiPowerConformalEProcess()
        idxs = rng.integers(0, len(test), size=max_spans)
        for step, idx in enumerate(idxs, 1):
            x = float(test[idx])
            rank = float(np.sum(cal < x)) / (len(cal) + 1.0)
            if ep.update(rank) >= 1000.0:
                n_cross += 1
                toks.append(step * SPAN_LEN)
                break
    return {
        "cross_pct": round(100.0 * n_cross / n_streams, 2),
        "med_tok": int(np.median(toks)) if toks else None,
    }


def load_live_scored_spans(scored_dir: Path, prefix: str, block_filter: str = "A_short_t0") -> Dict[str, Tuple[np.ndarray, List[str]]]:
    out: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    for fp in sorted(scored_dir.glob(f"{prefix}*.json")):
        d = json.loads(fp.read_text())
        ep = d.get("ep_key") or fp.stem
        spans, pids = [], []
        for rec in d.get("records") or []:
            if block_filter and rec.get("block") != block_filter:
                continue
            m = rec.get("metrics") or {}
            clps = m.get("chosen_lps") or []
            regs = m.get("regrets") or []
            ag1s = m.get("agree1_vec") or []
            n = min(len(clps), len(regs), len(ag1s))
            for s in range(0, n - SPAN_LEN + 1, SPAN_LEN):
                arr = np.stack([clps[s : s + SPAN_LEN], regs[s : s + SPAN_LEN], ag1s[s : s + SPAN_LEN]], axis=-1).astype(np.float32)
                spans.append(arr)
                pids.append(str(rec.get("prompt_id")))
        if spans:
            out[ep] = (np.stack(spans, axis=0), pids)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite104-dir", type=Path, required=True)
    ap.add_argument("--suite102-scored", type=Path, required=True)
    ap.add_argument("--mi325x-traces", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=900)
    args = ap.parse_args()

    torch.manual_seed(130)
    np.random.seed(130)
    t0 = time.time()

    # 1. Build experiment-disjoint 510 GB training set (strictly spans with token_ids!)
    X_raw_list, y_list, g_list = [], [], []
    clean_by_g: Dict[int, List[np.ndarray]] = {}
    for gi, fn in enumerate(TRAIN_EXPS):
        p = args.suite104_dir / fn
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        regs = d.get("regimes") or d.get("spans_by_regime") or d
        for rk, spans in regs.items():
            if not isinstance(spans, list) or any(sub in rk.lower() for sub in EXCLUDE_TRAIN_SUBSTRS):
                continue
            clean = is_clean_regime(rk)
            lbl = 0 if clean else 1
            for sp in spans:
                arr = extract_bb_raw3_from_span(sp)
                if arr is not None:
                    X_raw_list.append(arr)
                    y_list.append(lbl)
                    g_list.append(gi)
                    if clean:
                        clean_by_g.setdefault(gi, []).append(arr)

    X_raw = np.stack(X_raw_list, axis=0)
    y_all = np.asarray(y_list, dtype=np.int64)
    g_all = np.asarray(g_list, dtype=np.int64)
    global_scale = fit_bb_scale(X_raw[y_all == 0])
    scales = {gi: (fit_bb_scale(np.stack(v, axis=0)) if len(v) >= 8 else global_scale) for gi, v in clean_by_g.items()}

    # Pre-build normalized features per experiment
    X_feat = np.zeros((len(X_raw), SPAN_LEN, C_IN), dtype=np.float32)
    for gi in np.unique(g_all):
        mask = g_all == gi
        X_feat[mask] = build_bb_features(X_raw[mask], scales.get(int(gi), global_scale))

    n_clean, n_cheat = int((y_all == 0).sum()), int((y_all == 1).sum())
    print(f"[Suite 130] Built BlackBox1D train set: N={len(y_all)} (clean={n_clean}, cheat={n_cheat}) in {time.time()-t0:.1f}s")

    # 2. Train ~58K-param BlackBox1D Transformer (balanced sampling + BCE + pairwise ranking loss)
    model = BlackBox1DTx(c_in=C_IN, d_model=48, n_layers=2, n_heads=4, ff_dim=96)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Suite 130] BlackBox1DTx params = {n_params:,} (~{n_params/1024:.1f} KiB INT8)")

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    clean_idx = np.where(y_all == 0)[0]
    cheat_idx = np.where(y_all == 1)[0]
    rng = np.random.default_rng(130)

    model.train()
    for step in range(1, args.steps + 1):
        ci = rng.choice(clean_idx, size=96, replace=True)
        ai = rng.choice(cheat_idx, size=96, replace=True)
        xb = torch.from_numpy(np.concatenate([X_feat[ci], X_feat[ai]], axis=0))
        yb = torch.cat([torch.zeros(96), torch.ones(96)])
        # Mild scale jitter augmentation on reg_norm channel for cross-hardware robustness
        jitter = torch.empty((len(xb), 1, 1)).uniform_(0.8, 1.25)
        xb = xb.clone()
        xb[:, :, 1:2] = xb[:, :, 1:2] * jitter
        logits = model(xb)
        bce = F.binary_cross_entropy_with_logits(logits, yb)
        # Pairwise ranking loss (encourages higher AUROC across clean vs cheat)
        diff = logits[96:].unsqueeze(1) - logits[:96].unsqueeze(0)
        rank_loss = F.softplus(-diff).mean()
        loss = bce + 0.5 * rank_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 300 == 0:
            print(f"  step {step}/{args.steps}: loss={loss.item():.4f} (bce={bce.item():.4f}, rank={rank_loss.item():.4f})")

    # 3. Evaluate on LIVE Wave 1 + Wave 2 OpenRouter endpoints (including zero-logprob featherless/fp8!)
    w1 = load_live_scored_spans(args.suite102_scored, "b200_1214_scored_1214__", "A_short_t0")
    w1_1017 = load_live_scored_spans(args.suite102_scored, "b200_1214_scored_1017__", "A_short_t0")
    w2 = load_live_scored_spans(args.suite102_scored, "b200_1214_scored_W2__1214__", "W2_short_t0")

    outliers = {"1214:featherless/fp8", "1214:relace/fp4", "1214:relace/prime"}
    clean_w1_eps = sorted(ep for ep in w1 if ep not in outliers)

    # LOPO evaluation across all 23 clean Wave 1 endpoints (exact zero-leakage calibration!)
    live_w1_res: Dict[str, Any] = {}
    bb_clean_fa, reg_clean_fa = 0, 0
    for ep in clean_w1_eps:
        cal_raw = np.concatenate([w1[o][0] for o in clean_w1_eps if o != ep], axis=0)
        sc = fit_bb_scale(cal_raw)
        bb_cal = score_model_with_zero_gate(model, cal_raw, sc)
        bb_ep = score_model_with_zero_gate(model, w1[ep][0], sc)
        reg_cal = cal_raw[..., 1].mean(axis=1)
        reg_ep = w1[ep][0][..., 1].mean(axis=1)
        # Sequential prompt-order crossing (non-bootstrap, exact actual Wave 1 trace!)
        from llmverify.neural import MultiPowerConformalEProcess
        ep_bb, ep_reg = MultiPowerConformalEProcess(), MultiPowerConformalEProcess()
        bb_max_w = max((ep_bb.update(float(np.sum(bb_cal < x)) / (len(bb_cal) + 1.0)) for x in bb_ep), default=1.0)
        reg_max_w = max((ep_reg.update(float(np.sum(reg_cal < x)) / (len(reg_cal) + 1.0)) for x in reg_ep), default=1.0)
        if bb_max_w >= 1000.0:
            bb_clean_fa += 1
        if reg_max_w >= 1000.0:
            reg_clean_fa += 1
        live_w1_res[ep] = {
            "n_spans": int(len(bb_ep)),
            "bb_auroc": round(auroc(bb_ep, bb_cal), 4),
            "reg_auroc": round(auroc(reg_ep, reg_cal), 4),
            "bb_max_w": round(float(bb_max_w), 2),
            "reg_max_w": round(float(reg_max_w), 2),
        }

    # Pool all 23 clean Wave 1 endpoints to score outliers, 1017 controls, and unseen Wave 2!
    cal_w1_all = np.concatenate([w1[o][0] for o in clean_w1_eps], axis=0)
    sc_live = fit_bb_scale(cal_w1_all)
    bb_cal_live = score_model_with_zero_gate(model, cal_w1_all, sc_live)
    reg_cal_live = cal_w1_all[..., 1].mean(axis=1)

    print(f"\n=== LIVE WAVE 1 ZERO-LOGPROB LOPO CLEAN FA: BlackBox1D={bb_clean_fa}/{len(clean_w1_eps)} vs MeanRegret={reg_clean_fa}/{len(clean_w1_eps)} ===")
    live_targets_res: Dict[str, Any] = {}
    for label, dmap in [("W1", {**{k: w1[k] for k in outliers if k in w1}, **w1_1017}), ("W2", w2)]:
        for ep, (raw, _) in sorted(dmap.items()):
            bb_sc = score_model_with_zero_gate(model, raw, sc_live)
            reg_sc = raw[..., 1].mean(axis=1)
            bb_au = round(auroc(bb_sc, bb_cal_live), 4)
            reg_au = round(auroc(reg_sc, reg_cal_live), 4)
            bb_bs = eval_conformal_bootstrap(bb_cal_live, bb_sc)
            reg_bs = eval_conformal_bootstrap(reg_cal_live, reg_sc)
            key = f"{label}:{ep}"
            live_targets_res[key] = {
                "n_spans": int(len(raw)),
                "bb_auroc": bb_au,
                "reg_auroc": reg_au,
                "bb_cross_pct": bb_bs["cross_pct"],
                "bb_med_tok": bb_bs["med_tok"],
                "reg_cross_pct": reg_bs["cross_pct"],
                "reg_med_tok": reg_bs["med_tok"],
            }
            print(
                f"  {key:34s} | BB1D: AUROC={bb_au:.4f} cross={bb_bs['cross_pct']:6.1f}% ({str(bb_bs['med_tok']):>4s}t) | "
                f"ScalarReg: AUROC={reg_au:.4f} cross={reg_bs['cross_pct']:6.1f}% ({str(reg_bs['med_tok']):>4s}t)"
            )

    # 4. Held-out 510 GB surgical suites (Exp DH sampler+prompt, Exp DI 4L FP3 + 19-turn, Exp DR OOD cold-expert)
    heldout_res: Dict[str, Any] = {}
    print("\n=== HELD-OUT 510 GB SURGICAL SUITES (ZERO PROVIDER LOGPROBS) ===")
    for fn in HELDOUT_EXPS:
        p = args.suite104_dir / fn
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        regs = d.get("regimes") or d.get("spans_by_regime") or d
        short = fn.split("_spans")[0]
        clean_spans = []
        arm_raws = {}
        for rk, spans in regs.items():
            if not isinstance(spans, list):
                continue
            arrs = [a for a in (extract_bb_raw3_from_span(sp) for sp in spans) if a is not None]
            if not arrs:
                continue
            stacked = np.stack(arrs, axis=0)
            arm_raws[rk] = stacked
            if is_clean_regime(rk):
                clean_spans.append(stacked)
        if not clean_spans:
            continue
        cal_arr = np.concatenate(clean_spans, axis=0)
        sc_ho = fit_bb_scale(cal_arr)
        bb_cal_ho = score_model_with_zero_gate(model, cal_arr, sc_ho)
        reg_cal_ho = cal_arr[..., 1].mean(axis=1)
        heldout_res[short] = {}
        for rk, arr in sorted(arm_raws.items()):
            bb_s = score_model_with_zero_gate(model, arr, sc_ho)
            reg_s = arr[..., 1].mean(axis=1)
            bb_au, reg_au = round(auroc(bb_s, bb_cal_ho), 4), round(auroc(reg_s, reg_cal_ho), 4)
            bb_bs, reg_bs = eval_conformal_bootstrap(bb_cal_ho, bb_s), eval_conformal_bootstrap(reg_cal_ho, reg_s)
            heldout_res[short][rk] = {
                "n_spans": int(len(arr)),
                "bb_auroc": bb_au,
                "reg_auroc": reg_au,
                "bb_cross_pct": bb_bs["cross_pct"],
                "bb_med_tok": bb_bs["med_tok"],
                "reg_cross_pct": reg_bs["cross_pct"],
                "reg_med_tok": reg_bs["med_tok"],
            }
            print(
                f"  {short:6s} | {rk:28s} | BB1D: {bb_au:.4f} ({bb_bs['cross_pct']:5.1f}%, {str(bb_bs['med_tok']):>4s}t) | "
                f"Reg: {reg_au:.4f} ({reg_bs['cross_pct']:5.1f}%, {str(reg_bs['med_tok']):>4s}t)"
            )

    # 5. Zero-shot 3rd-vendor silicon transfer onto real 2x AMD MI325X (Suite 127)
    mi_data = json.loads(args.mi325x_traces.read_text())
    mi_arms: Dict[str, np.ndarray] = {}
    for arm, traces in mi_data["arms"].items():
        arrs = []
        for tr in traces:
            gids, r_lps = tr["gen_ids"], tr["ref_top20"]
            n = min(len(gids), len(r_lps))
            for s in range(0, n - SPAN_LEN + 1, SPAN_LEN):
                sp = np.zeros((SPAN_LEN, 3), dtype=np.float32)
                ok = True
                for j in range(SPAN_LEN):
                    r_top = r_lps[s + j]
                    if not r_top:
                        ok = False
                        break
                    rmap = {int(t): float(lp) for t, lp in r_top}
                    top1_tid, top1_lp = int(r_top[0][0]), float(r_top[0][1])
                    tid = int(gids[s + j])
                    clp = rmap.get(tid, float(r_top[-1][1]) - 1.0)
                    sp[j] = (max(-20.0, clp), min(20.0, max(0.0, top1_lp - clp)), 1.0 if tid == top1_tid else 0.0)
                if ok:
                    arrs.append(sp)
        mi_arms[arm] = np.stack(arrs, axis=0)

    sc_mi = fit_bb_scale(mi_arms["clean_mi325x"])
    bb_cal_mi = score_model_with_zero_gate(model, mi_arms["clean_mi325x"], sc_mi)
    reg_cal_mi = mi_arms["clean_mi325x"][..., 1].mean(axis=1)
    mi_res: Dict[str, Any] = {}
    print("\n=== ZERO-SHOT AMD MI325X TRANSFER (ZERO PROVIDER LOGPROBS, ZERO AMD TRAIN DATA) ===")
    for arm in ["clean_mi325x_rep2", "dense_fp8_e4m3fnuz_pertensor", "dense_int6_g32", "dense_int5_g32", "dense_int4_g32", "dense_nvfp4_g16_rtn"]:
        arr = mi_arms[arm]
        bb_s = score_model_with_zero_gate(model, arr, sc_mi)
        reg_s = arr[..., 1].mean(axis=1)
        bb_au, reg_au = round(auroc(bb_s, bb_cal_mi), 4), round(auroc(reg_s, reg_cal_mi), 4)
        bb_bs, reg_bs = eval_conformal_bootstrap(bb_cal_mi, bb_s), eval_conformal_bootstrap(reg_cal_mi, reg_s)
        mi_res[arm] = {
            "n_spans": int(len(arr)),
            "bb_auroc": bb_au,
            "reg_auroc": reg_au,
            "bb_cross_pct": bb_bs["cross_pct"],
            "bb_med_tok": bb_bs["med_tok"],
            "reg_cross_pct": reg_bs["cross_pct"],
            "reg_med_tok": reg_bs["med_tok"],
        }
        print(
            f"  {arm:30s} | BB1D: {bb_au:.4f} ({bb_bs['cross_pct']:5.1f}%, {str(bb_bs['med_tok']):>4s}t) | "
            f"Reg: {reg_au:.4f} ({reg_bs['cross_pct']:5.1f}%, {str(reg_bs['med_tok']):>4s}t)"
        )

    out = {
        "suite": "suite130_blackbox1d_zero_logprob_verifier",
        "params": n_params,
        "approx_int8_kib": round(n_params / 1024.0, 1),
        "n_train_spans": int(len(y_all)),
        "n_train_clean": n_clean,
        "n_train_cheat": n_cheat,
        "live_w1_clean_lopo_fa": {"blackbox1d": f"{bb_clean_fa}/{len(clean_w1_eps)}", "scalar_regret": f"{reg_clean_fa}/{len(clean_w1_eps)}"},
        "live_w1_clean_per_ep": live_w1_res,
        "live_targets_w1_w2": live_targets_res,
        "heldout_510gb": heldout_res,
        "amd_mi325x_zero_shot": mi_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[Suite 130] SAVED {args.out} in {out['elapsed_s']}s!")


if __name__ == "__main__":
    main()
