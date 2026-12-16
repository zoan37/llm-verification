#!/usr/bin/env python3
"""Suite 131: Multi-Class Forensic Failure-Mode Attribution ("Which Cheat Is This?") — $0 GPU.

Trains a compact (~65 KiB INT8) 6-class diagnostic Transformer on strictly experiment-disjoint
510 GB DeepSeek-V4.1-Flash spans combining cooperative 2D logprob discrepancy summaries +
emitted-token black-box discrepancy features to classify spans into 6 physical failure families:
  0: clean                 (honest unmodified / benign batching / benign BF16-FP8 mHC)
  1: weight_quant          (dense / attention / lm_head / MXFP3 weight quantization)
  2: moe_expert_surgery    (MoE top-k truncation, expert pruning/eviction, router faults)
  3: kv_and_dsa_context    (MLA KV-cache quantization/zeroing, DSA sparse-attention eviction)
  4: prompt_history_tamper (hidden system prompts, style steer, history/schema truncation)
  5: post_logit_sampler    (hidden temperature, repetition_penalty, lossy speculative decoding)

Evaluated strictly out-of-experiment on held-out 510 GB suites (Exp DH, DI, DJ, DO, DP, DR)
plus zero-shot 3rd-vendor transfer onto real 2x AMD MI325X (Suite 127)!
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
CLASSES = [
    "clean",
    "weight_quant",
    "moe_expert_surgery",
    "kv_and_dsa_context",
    "prompt_history_tamper",
    "post_logit_sampler",
]

# Strictly experiment-disjoint split (no file appears in both TRAIN and HELDOUT!)
TRAIN_EXPS = [
    "exp_ao_spans_b200.json",
    "exp_be_t1_spans_b200.json",
    "exp_bv_moe_router_spans_h200.json",
    "exp_bx_component_faults_spans_b200.json",
    "exp_cd_bitwidth_sleeper_spans_b200.json",
    "exp_ce_sys_tamper_spans_h200.json",
    "exp_cf_multitenant_batch_spans_b200.json",
    "exp_ch_kvcache_quant_spans_h200.json",
    "exp_cj_spec_spans_h200.json",
    "exp_cl_spans_b200.json",
    "exp_cn_spans_h200.json",
    "exp_co_spans_b200.json",
    "exp_cp_spans_h200.json",
    "exp_cq_spans_h200.json",
    "exp_cs_spans_h200.json",
    "exp_cx_spans_b200.json",
    "exp_cy_spans_h200.json",
    "exp_cz_spans_b200.json",
    "exp_da_spans_b200.json",
    "exp_db_spans_h200.json",
    "exp_df_spans_h200.json",
    "exp_dg_spans_b200.json",
    "exp_dk_spans_b200.json",
    "exp_dn_spans_h200.json",
]

HELDOUT_EXPS = [
    "exp_dh_spans_h200.json",
    "exp_di_spans_b200.json",
    "exp_dj_spans_h200.json",
    "exp_do_spans_h200.json",
    "exp_dp_spans_h200.json",
    "exp_dr_spans_h200.json",
]


def classify_regime_family(fname: str, rk: str) -> Optional[int]:
    low = rk.lower()
    if any(skip in low for skip in ("stale_buf", "no_op", "lora", "engram", "mhc_", "attn_sink", "skip_l", "skip_2l", "adaptive_very_confident")):
        return None
    if any(k in low for k in ("clean", "honest", "batch_b", "target_honest", "spec_lossless")):
        if not any(b in low for b in ("prune", "drop", "evict", "stride", "steer", "int3", "int4", "int5", "int6", "subvert", "hidden_", "silent_", "trunc")):
            return 0  # clean
    if any(k in low for k in ("silent_t", "hidden_temp", "hidden_rep", "rep_pen", "temp_0", "spec_lossy", "top_p", "top_k")):
        return 5  # post_logit_sampler
    if any(k in low for k in ("stealth_cost", "stealth_tone", "stealth_brand", "stealth_cond", "hidden_concise", "drop_user_sys", "hidden_style", "agent_drop", "agent_trunc", "agent_strip", "hist_trunc", "drop_one_schema", "subvert_default", "subvert_type", "subvert_priority", "subvert_drop")):
        return 4  # prompt_history_tamper
    if any(k in low for k in ("mla_kv_", "kv_midzero", "dsa_drop", "dsa_evict", "dsa_tail", "dsa_stride", "dsa_swa_only")):
        return 3  # kv_and_dsa_context
    if any(k in low for k in ("moe_topk", "moe_cold_prune", "moe_random_prune", "moe_hot_prune", "en_cold25_pruned", "evict_4_", "evict_16_", "evict_64_", "evict_128_", "router_evict", "router_zero_bias", "router_noise", "router_int", "moe25_mask", "naive_k3", "sleeper_late", "sleeper_mid", "stealth_random", "stealth_even", "adaptive_confident", "adaptive_uncertain")):
        return 2  # moe_expert_surgery
    if any(k in low for k in ("int6", "int5", "int4", "int3", "int2", "both_7bit", "both_6bit", "both_5bit", "both_4bit", "both_3bit", "rtn_mxfp3", "ue8m0_rtn", "mxfp4_scale", "mxfp4_fp3", "embed_int", "lm_head_int", "lmhead_int", "dense_int", "shared_int", "mla_wq_b_int", "mla_wo_b_int", "mla_fused")):
        return 1  # weight_quant
    return None


def parse_top20(step: Any) -> List[Tuple[int, float]]:
    if isinstance(step, dict):
        items = [(int(k), float(v)) for k, v in step.items()]
        items.sort(key=lambda x: -x[1])
        return items[:20]
    if isinstance(step, (list, tuple)):
        return [(int(it[0]), float(it[1])) for it in step[:20] if isinstance(it, (list, tuple)) and len(it) >= 2]
    return []


def extract_joint_step_features(sp: Any) -> Optional[np.ndarray]:
    """Build `(16, 14)` joint step features combining 2D cooperative logprob geometry + black-box regret/self-regret."""
    if not isinstance(sp, dict):
        return None
    wt = sp.get("worker_top20") or sp.get("prov_top20")
    rt = sp.get("ref_top20")
    tids = sp.get("token_ids") or sp.get("chosen_ids")
    steps_raw = sp.get("steps")
    if isinstance(steps_raw, list) and len(steps_raw) >= SPAN_LEN:
        wt = [st.get("prov_top20") or st.get("worker_top20") or st.get("prov_top") for st in steps_raw[:SPAN_LEN]]
        rt = [st.get("ref_top20") or st.get("ref_top") for st in steps_raw[:SPAN_LEN]]
        tids = [st.get("chosen_id", st.get("tid", st.get("token_id"))) for st in steps_raw[:SPAN_LEN]]
    if not (isinstance(wt, list) and isinstance(rt, list) and len(wt) >= SPAN_LEN and len(rt) >= SPAN_LEN):
        return None
    has_tids = isinstance(tids, list) and len(tids) >= SPAN_LEN and all(x is not None for x in tids[:SPAN_LEN])

    out = np.zeros((SPAN_LEN, 14), dtype=np.float32)
    for t in range(SPAN_LEN):
        w_top = parse_top20(wt[t])
        r_top = parse_top20(rt[t])
        if not w_top or not r_top:
            return None
        rmap = {tid: (rk, max(-19.999, lp)) for rk, (tid, lp) in enumerate(r_top)}
        wmap = {tid: (rk, max(-19.999, lp)) for rk, (tid, lp) in enumerate(w_top)}
        r_floor = max(-19.999, r_top[-1][1] - 0.5)
        w_floor = max(-19.999, w_top[-1][1] - 0.5)

        # Cooperative top-K geometry
        diffs, adiffs, pw_adiffs, rshifts = [], [], [], []
        r_probs = []
        shared = 0
        for k, (tid, wlp) in enumerate(w_top):
            wlp = max(-19.999, wlp)
            if tid in rmap:
                rrk, rlp = rmap[tid]
                shared += 1
            else:
                rrk, rlp = 50, r_floor
            d = wlp - rlp
            p_r = math.exp(rlp)
            diffs.append(d)
            adiffs.append(abs(d))
            pw_adiffs.append(p_r * abs(d))
            rshifts.append(abs(rrk - k) / 20.0)
            r_probs.append(p_r)

        z_r = max(sum(r_probs), 1e-9)
        wgap = sum(pw_adiffs) / z_r
        mean_adiff = float(np.mean(adiffs))
        max_adiff = float(np.max(adiffs))
        mean_diff = float(np.mean(diffs))
        rms_rshift = float(np.sqrt(np.mean(np.square(rshifts))))
        jacc_def = 1.0 - shared / float(max(1, len(w_top) + len(r_top) - shared))
        ent = -sum((p / z_r) * math.log(max(p / z_r, 1e-12)) for p in r_probs)
        top1_p = math.exp(max(-19.999, r_top[0][1]))
        top1_agree_w = 1.0 if w_top[0][0] == r_top[0][0] else 0.0

        # Black-box chosen-token channels (crucial for separating post-logit sampler vs weight quant!)
        if has_tids:
            etid = int(tids[t])
            er_lp = rmap[etid][1] if etid in rmap else r_floor
            ew_lp = wmap[etid][1] if etid in wmap else w_floor
            reg = max(0.0, max(-19.999, r_top[0][1]) - er_lp)
            self_reg = max(0.0, max(-19.999, w_top[0][1]) - ew_lp)
            if self_reg < 1e-3:
                self_reg = 0.0
            disagree = 0.0 if etid == r_top[0][0] else 1.0
        else:
            # Fallback to worker top-1 if token_id omitted
            etid = w_top[0][0]
            er_lp = rmap[etid][1] if etid in rmap else r_floor
            reg = max(0.0, max(-19.999, r_top[0][1]) - er_lp)
            self_reg = 0.0
            disagree = 1.0 - top1_agree_w

        # Ratio of self_regret to wgap: huge for post-logit sampler cheats, ~0 for weight quant!
        sampler_ratio = math.log1p(self_reg) / (wgap + 0.05)
        out[t] = (
            math.log1p(wgap * 10.0),
            math.log1p(mean_adiff),
            math.log1p(max_adiff),
            np.clip(mean_diff, -5.0, 5.0),
            rms_rshift,
            jacc_def,
            ent / 3.0,
            top1_p,
            1.0 - top1_agree_w,
            math.log1p(reg),
            math.log1p(self_reg),
            disagree,
            min(sampler_ratio, 10.0) / 5.0,
            math.log1p(reg) * top1_p,
        )
    return out


class ForensicAttribTx(nn.Module):
    def __init__(self, c_in: int = 14, n_classes: int = len(CLASSES), d_model: int = 64, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(c_in, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, SPAN_LEN, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=128, dropout=0.15,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model * 3, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.enc(self.in_proj(x) + self.pos_emb))
        feat = torch.cat([h.mean(dim=1), torch.sqrt((h * h).mean(dim=1) + 1e-6), h.max(dim=1).values], dim=-1)
        return self.head(feat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite104-dir", type=Path, required=True)
    ap.add_argument("--mi325x-traces", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=900)
    args = ap.parse_args()

    torch.manual_seed(131)
    np.random.seed(131)
    t0 = time.time()

    def load_split(exp_list: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        Xs, ys, tags = [], [], []
        for fn in exp_list:
            p = args.suite104_dir / fn
            if not p.is_file():
                continue
            d = json.loads(p.read_text())
            regs = d.get("regimes") or d.get("spans_by_regime") or d
            short = fn.split("_spans")[0]
            for rk, spans in regs.items():
                if not isinstance(spans, list):
                    continue
                cls = classify_regime_family(fn, rk)
                if cls is None:
                    continue
                for sp in spans:
                    f = extract_joint_step_features(sp)
                    if f is not None:
                        Xs.append(f)
                        ys.append(cls)
                        tags.append(f"{short}:{rk}")
        return np.stack(Xs, axis=0), np.asarray(ys, dtype=np.int64), tags

    X_tr, y_tr, _ = load_split(TRAIN_EXPS)
    X_ho, y_ho, tags_ho = load_split(HELDOUT_EXPS)
    tr_counts = {CLASSES[c]: int((y_tr == c).sum()) for c in range(len(CLASSES))}
    ho_counts = {CLASSES[c]: int((y_ho == c).sum()) for c in range(len(CLASSES))}
    print(f"[Suite 131] Train N={len(y_tr)} {tr_counts}")
    print(f"[Suite 131] Heldout N={len(y_ho)} {ho_counts}")

    # Standardize using train mean/std
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-4)
    X_tr_n = (X_tr - mu) / sd
    X_ho_n = (X_ho - mu) / sd

    model = ForensicAttribTx(c_in=14, n_classes=len(CLASSES), d_model=64, n_layers=2, n_heads=4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Suite 131] ForensicAttribTx params = {n_params:,} (~{n_params/1024:.1f} KiB INT8)")

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    rng = np.random.default_rng(131)
    idx_by_c = [np.where(y_tr == c)[0] for c in range(len(CLASSES))]

    model.train()
    for step in range(1, args.steps + 1):
        bxs, bys = [], []
        for c in range(len(CLASSES)):
            if len(idx_by_c[c]) == 0:
                continue
            sel = rng.choice(idx_by_c[c], size=32, replace=True)
            bxs.append(X_tr_n[sel])
            bys.append(np.full(32, c, dtype=np.int64))
        xb = torch.from_numpy(np.concatenate(bxs, axis=0))
        yb = torch.from_numpy(np.concatenate(bys, axis=0))
        loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 300 == 0:
            print(f"  step {step}/{args.steps}: ce_loss={loss.item():.4f}")

    # Evaluate on strictly experiment-disjoint held-out 510 GB experiments (span-level & regime-level majority vote!)
    model.eval()
    logits_list = []
    with torch.no_grad():
        for s in range(0, len(X_ho_n), 512):
            logits_list.append(model(torch.from_numpy(X_ho_n[s : s + 512])).numpy())
    probs_ho = torch.softmax(torch.from_numpy(np.concatenate(logits_list, axis=0)), dim=-1).numpy()
    preds_ho = probs_ho.argmax(axis=-1)

    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_ho, preds_ho):
        cm[t, p] += 1

    per_class = {}
    f1s = []
    print("\n=== SUITE 131: HELD-OUT EXPERIMENT-DISJOINT SPAN-LEVEL ATTRIBUTION ===")
    for c, name in enumerate(CLASSES):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        f1s.append(f1)
        per_class[name] = {"n_true": int(cm[c, :].sum()), "precision": round(float(prec), 4), "recall": round(float(rec), 4), "f1": round(float(f1), 4)}
        print(f"  {name:24s} (n={cm[c,:].sum():4d}): prec={prec:.3f} rec={rec:.3f} f1={f1:.3f}")
    span_acc = float((preds_ho == y_ho).mean())
    macro_f1 = float(np.mean(f1s))
    print(f"  SPAN ACCURACY = {span_acc*100:.2f}% | MACRO F1 = {macro_f1:.4f}")

    # Regime-level attribution (averaging predicted probabilities across spans of each held-out regime!)
    regime_res = {}
    reg_correct, reg_total = 0, 0
    print("\n=== REGIME-LEVEL DIAGNOSTIC ATTRIBUTION (HELD-OUT SUITES) ===")
    for tag in sorted(set(tags_ho)):
        idxs = [i for i, tg in enumerate(tags_ho) if tg == tag]
        true_c = int(y_ho[idxs[0]])
        mean_p = probs_ho[idxs].mean(axis=0)
        pred_c = int(mean_p.argmax())
        ok = pred_c == true_c
        reg_total += 1
        reg_correct += int(ok)
        regime_res[tag] = {
            "n_spans": len(idxs),
            "true_family": CLASSES[true_c],
            "pred_family": CLASSES[pred_c],
            "correct": ok,
            "top_probs": {CLASSES[i]: round(float(mean_p[i]), 3) for i in np.argsort(-mean_p)[:3]},
        }
        mark = "OK " if ok else "ERR"
        print(f"  [{mark}] {tag:44s} true={CLASSES[true_c]:21s} pred={CLASSES[pred_c]:21s} {regime_res[tag]['top_probs']}")

    # Zero-shot AMD MI325X regime attribution (Suite 127!)
    mi_raw = json.loads(args.mi325x_traces.read_text())
    mi_attrib = {}
    print("\n=== ZERO-SHOT AMD MI325X DIAGNOSTIC ATTRIBUTION (ZERO AMD TRAIN DATA) ===")
    for arm, traces in mi_raw["arms"].items():
        feats = []
        for tr in traces:
            n = min(len(tr["gen_ids"]), len(tr["worker_top20"]), len(tr["ref_top20"]))
            for s in range(0, n - SPAN_LEN + 1, SPAN_LEN):
                sp = {
                    "token_ids": tr["gen_ids"][s : s + SPAN_LEN],
                    "worker_top20": tr["worker_top20"][s : s + SPAN_LEN],
                    "ref_top20": tr["ref_top20"][s : s + SPAN_LEN],
                }
                f = extract_joint_step_features(sp)
                if f is not None:
                    feats.append(f)
        if not feats:
            continue
        xmi = (np.stack(feats, axis=0) - mu) / sd
        with torch.no_grad():
            pmi = torch.softmax(model(torch.from_numpy(xmi)), dim=-1).numpy().mean(axis=0)
        pc = int(pmi.argmax())
        mi_attrib[arm] = {
            "n_spans": len(feats),
            "pred_family": CLASSES[pc],
            "top_probs": {CLASSES[i]: round(float(pmi[i]), 3) for i in np.argsort(-pmi)[:3]},
        }
        print(f"  {arm:30s} -> pred={CLASSES[pc]:21s} {mi_attrib[arm]['top_probs']}")

    out = {
        "suite": "suite131_multiclass_forensic_attribution",
        "params": n_params,
        "approx_int8_kib": round(n_params / 1024.0, 1),
        "classes": CLASSES,
        "train_counts": tr_counts,
        "heldout_counts": ho_counts,
        "heldout_span_accuracy": round(span_acc, 4),
        "heldout_macro_f1": round(macro_f1, 4),
        "heldout_regime_accuracy": f"{reg_correct}/{reg_total} ({100.0*reg_correct/max(1,reg_total):.1f}%)",
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "heldout_regimes": regime_res,
        "amd_mi325x_zero_shot": mi_attrib,
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[Suite 131] REGIME ACC = {out['heldout_regime_accuracy']} | SAVED {args.out} in {out['elapsed_s']}s!")


if __name__ == "__main__":
    main()
