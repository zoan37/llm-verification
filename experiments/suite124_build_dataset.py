#!/usr/bin/env python3
"""Suite 124 Step 1: Build experiment-disjoint Train-510GB + Held-Out 510GB + Live Exp M NPZ caches.

Note on split scope:
  - Experiment files in `TRAIN_EXPS` and `HELDOUT_EXPS` (plus live OpenRouter `Exp M`) are strictly
    disjoint (`assert set(TRAIN_EXPS).isdisjoint(HELDOUT_EXPS)`).
  - `Exp M` (live OpenRouter), `Exp DJ`/`Exp DO` (DSML tool calling), `Exp DR` (multilingual OOD),
    and the small-lab benchmarks (Gemma-4, Inkling-2-Mini, Qwen3.5) are prompt- and/or model-disjoint.
  - `Exp DH` and `Exp DI` are experiment-disjoint but share the underlying `suite111_exp_cn` prompt
    bank with several training experiments, and `Exp DJ` dense/lm_head INT3 share the per-row INT3
    operator from `Exp CP`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SPAN_LEN = 16
COMMIT_K = 20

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
    "exp_cr_spans_h200.json",
    "exp_cs_spans_h200.json",
    "exp_cx_spans_b200.json",
    "exp_cy_spans_h200.json",
    "exp_cz_spans_b200.json",
    "exp_da_spans_b200.json",
    "exp_db_spans_h200.json",
    "exp_dc_spans_b200.json",
    "exp_dd_spans_b200.json",
    "exp_de_spans_b200.json",
    "exp_df_spans_h200.json",
    "exp_dg_spans_b200.json",
    "exp_dk_spans_b200.json",
    "exp_dl_spans_h200.json",
    "exp_dm_spans_h200.json",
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
        return items[:COMMIT_K]
    if isinstance(step, (list, tuple)):
        out = []
        for it in step[:COMMIT_K]:
            if isinstance(it, (list, tuple)) and len(it) >= 2:
                out.append((int(it[0]), float(it[1])))
        return out
    return []


def unpack_span(sp: Any) -> Optional[Tuple[List[Any], List[Any], Optional[List[int]]]]:
    if not isinstance(sp, dict):
        return None
    wt = sp.get("worker_top20") or sp.get("prov_top20")
    rt = sp.get("ref_top20")
    if isinstance(wt, list) and isinstance(rt, list) and len(wt) >= SPAN_LEN and len(rt) >= SPAN_LEN:
        tids = sp.get("token_ids") or sp.get("chosen_ids")
        if isinstance(tids, list) and len(tids) >= SPAN_LEN:
            return wt[:SPAN_LEN], rt[:SPAN_LEN], [int(x) for x in tids[:SPAN_LEN]]
        return wt[:SPAN_LEN], rt[:SPAN_LEN], None
    steps = sp.get("steps")
    if isinstance(steps, list) and len(steps) >= SPAN_LEN:
        wts, rts, tids_l = [], [], []
        all_tids = True
        for st in steps[:SPAN_LEN]:
            if not isinstance(st, dict):
                return None
            w = st.get("prov_top20") or st.get("worker_top20") or st.get("prov_top")
            r = st.get("ref_top20") or st.get("ref_top")
            if not w or not r:
                return None
            wts.append(w)
            rts.append(r)
            tid = st.get("chosen_id")
            if tid is None:
                tid = st.get("tid")
            if tid is None:
                tid = st.get("token_id")
            if tid is None:
                all_tids = False
            else:
                tids_l.append(int(tid))
        return wts, rts, (tids_l if all_tids else None)
    return None


def span_to_arrays(sp: Any) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    unpacked = unpack_span(sp)
    if unpacked is None:
        return None
    wt, rt, tids = unpacked
    has_tid = 1 if tids is not None else 0
    feats = np.zeros((SPAN_LEN, COMMIT_K * 6), dtype=np.float32)
    step_extra = np.zeros((SPAN_LEN, 3), dtype=np.float32)
    for t in range(SPAN_LEN):
        w_top = parse_top20(wt[t])
        r_top = parse_top20(rt[t])
        if not w_top or not r_top:
            return None
        r_map = {tid: (rank, lp) for rank, (tid, lp) in enumerate(r_top)}
        w_map = {tid: (rank, lp) for rank, (tid, lp) in enumerate(w_top)}
        r_floor = float(r_top[-1][1]) - 0.5
        w_floor = float(w_top[-1][1]) - 0.5
        row = feats[t]
        for k in range(COMMIT_K):
            if k < len(w_top):
                tid, w_lp = w_top[k][0], max(-19.999, w_top[k][1])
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
        if has_tid:
            etid = int(tids[t])
            w_max_lp = w_top[0][1]
            r_max_lp = r_top[0][1]
            if etid in w_map:
                ek, ew_lp = w_map[etid]
            else:
                ek, ew_lp = -1, w_floor
            er_lp = r_map[etid][1] if etid in r_map else r_floor
            s_reg = max(0.0, w_max_lp - ew_lp)
            if s_reg < 1e-3:
                s_reg = 0.0
            r_reg = max(0.0, r_max_lp - er_lp)
            step_extra[t, 0] = min(s_reg, 20.0)
            step_extra[t, 1] = min(r_reg, 20.0)
            step_extra[t, 2] = float(ek)
        else:
            step_extra[t, 2] = -2.0
    return feats, step_extra, has_tid


def extract_regs(d: Any) -> Dict[str, List[Any]]:
    if not isinstance(d, dict):
        return {}
    regs = d.get("regimes") or d.get("spans_by_regime")
    if isinstance(regs, dict):
        return regs
    return {k: v for k, v in d.items() if isinstance(v, list) and v}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Suite 124 experiment-disjoint 510 GB NPZ caches.")
    ap.add_argument("--scored-dir", type=Path, required=True, help="Directory with exp_*_spans_*.json archives")
    ap.add_argument("--out-dir", type=Path, default=Path("data/suite124"), help="Output directory for .npz caches")
    args = ap.parse_args()

    assert set(TRAIN_EXPS).isdisjoint(HELDOUT_EXPS), "TRAIN_EXPS and HELDOUT_EXPS must be disjoint!"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X_list, E_list, y_list, gid_list, has_tid_list = [], [], [], [], []
    exp_clean_map: Dict[int, List[np.ndarray]] = {}
    manifest_rows: List[Dict[str, Any]] = []

    for gi, fname in enumerate(TRAIN_EXPS):
        p = args.scored_dir / fname
        if not p.exists():
            continue
        regs = extract_regs(json.loads(p.read_text(encoding="utf-8")))
        c_cnt, a_cnt, tid_cnt = 0, 0, 0
        for rk, spans in regs.items():
            if any(sub in rk.lower() for sub in EXCLUDE_TRAIN_SUBSTRS):
                continue
            clean = is_clean_regime(rk)
            lbl = 0 if clean else 1
            for sp in spans:
                res = span_to_arrays(sp)
                if res is None:
                    continue
                x, e, ht = res
                X_list.append(x)
                E_list.append(e)
                y_list.append(lbl)
                gid_list.append(gi)
                has_tid_list.append(ht)
                tid_cnt += ht
                if clean:
                    exp_clean_map.setdefault(gi, []).append(x)
                    c_cnt += 1
                else:
                    a_cnt += 1
        manifest_rows.append({"file": fname, "gid": gi, "clean_spans": c_cnt, "cheat_spans": a_cnt, "with_tid": tid_cnt})
        print(f"TRAIN {fname:44s}: clean={c_cnt:4d} cheat={a_cnt:4d} tid={tid_cnt:4d}")

    X_tr = np.stack(X_list, axis=0).astype(np.float32)
    E_tr = np.stack(E_list, axis=0).astype(np.float32)
    y_tr = np.asarray(y_list, dtype=np.int64)
    g_tr = np.asarray(gid_list, dtype=np.int64)
    ht_tr = np.asarray(has_tid_list, dtype=np.int64)

    floors = np.array([0.05, 0.05, 0.005, 0.05], dtype=np.float32)
    scales_by_gid = np.zeros((len(TRAIN_EXPS), 4), dtype=np.float32)
    all_clean = np.concatenate([np.stack(v, axis=0) for v in exp_clean_map.values()], axis=0)
    disc_all = all_clean.reshape(-1, SPAN_LEN, COMMIT_K, 6)[:, :, :, 2:6]
    global_scale = np.maximum(np.sqrt(np.mean(disc_all * disc_all, axis=(0, 1, 2))), floors).astype(np.float32)
    for gi in range(len(TRAIN_EXPS)):
        if gi in exp_clean_map and len(exp_clean_map[gi]) >= 8:
            arr = np.stack(exp_clean_map[gi], axis=0)
            disc = arr.reshape(-1, SPAN_LEN, COMMIT_K, 6)[:, :, :, 2:6]
            scales_by_gid[gi] = np.maximum(np.sqrt(np.mean(disc * disc, axis=(0, 1, 2))), floors).astype(np.float32)
        else:
            scales_by_gid[gi] = global_scale

    np.savez_compressed(
        args.out_dir / "train_510gb.npz",
        X=X_tr, E=E_tr, y=y_tr, gid=g_tr, has_tid=ht_tr,
        scales_by_gid=scales_by_gid, global_scale=global_scale,
    )
    (args.out_dir / "train_manifest.json").write_text(
        json.dumps({"train_files": manifest_rows, "heldout_files": HELDOUT_EXPS}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSAVED train_510gb.npz: N={len(y_tr)} (clean={(y_tr == 0).sum()}, cheat={(y_tr == 1).sum()}, with_tid={ht_tr.sum()})")

    ho_dict: Dict[str, np.ndarray] = {}
    ho_meta: Dict[str, List[str]] = {}
    for fname in HELDOUT_EXPS:
        regs = extract_regs(json.loads((args.scored_dir / fname).read_text(encoding="utf-8")))
        short = fname.replace("_spans_h200.json", "").replace("_spans_b200.json", "")
        ho_meta[short] = []
        for rk, spans in regs.items():
            xs, es = [], []
            for sp in spans:
                res = span_to_arrays(sp)
                if res is not None:
                    xs.append(res[0])
                    es.append(res[1])
            if xs:
                ho_dict[f"{short}__{rk}__X"] = np.stack(xs, axis=0).astype(np.float32)
                ho_dict[f"{short}__{rk}__E"] = np.stack(es, axis=0).astype(np.float32)
                ho_meta[short].append(rk)
        print(f"HELDOUT {short:8s}: {len(ho_meta[short]):2d} regimes")
    np.savez_compressed(args.out_dir / "heldout_510gb.npz", **ho_dict)
    (args.out_dir / "heldout_meta.json").write_text(json.dumps(ho_meta, indent=2), encoding="utf-8")

    em = json.loads((args.scored_dir / "exp_m_axial2d_b200_spans.json").read_text(encoding="utf-8"))
    em_dict: Dict[str, np.ndarray] = {}
    em_meta: Dict[str, int] = {}
    for ep, spans in em.items():
        if not isinstance(spans, list):
            continue
        xs, es, pids = [], [], []
        for sp in spans:
            res = span_to_arrays(sp)
            if res is not None:
                xs.append(res[0])
                es.append(res[1])
                pids.append(str(sp.get("prompt_id", "p0")))
        if xs:
            em_dict[f"{ep}__X"] = np.stack(xs, axis=0).astype(np.float32)
            em_dict[f"{ep}__E"] = np.stack(es, axis=0).astype(np.float32)
            em_dict[f"{ep}__P"] = np.asarray(pids)
            em_meta[ep] = len(xs)
    np.savez_compressed(args.out_dir / "heldout_exp_m_live.npz", **em_dict)
    (args.out_dir / "heldout_exp_m_meta.json").write_text(json.dumps(em_meta, indent=2), encoding="utf-8")
    print(f"SAVED heldout_exp_m_live.npz: {len(em_meta)} endpoints, {sum(em_meta.values())} spans ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
