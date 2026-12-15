#!/usr/bin/env python3
"""
Suite 102 Experiment J — Tensor-by-Tensor Weight-Diff Autopsy:
DeepSeek-V4.1-Flash-1017 vs DeepSeek-V4.1-Flash-1214 (510 GB vs 510 GB).

Measures exact bit-equality, byte-change fraction, and dequantized relative Frobenius
norm ||W_1214 - W_1017||_F / ||W_1017||_F across every architectural component:
  - Embeddings & LM Head (BF16)
  - Vision Encoder & Aligner (BF16)
  - Engram N-gram Tables (384M-row MXFP8, sampled slices + full Q/K/WKV)
  - All 40 Attention layers (MXFP8 + norms + sinks + DSA indexer/compressor)
  - All 40 mHC Hyper-Connections (FP32)
  - All 40 MoE Router Gates (BF16) & biases
  - All 40 Shared Experts (MXFP8/MXFP4)
  - Routed Experts (MXFP4, sampled across all 40 layers)
  - All 3 MTP heads + confidence/markov heads
"""
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

DIR_10 = Path("/workspace/ds41-1017")
DIR_12 = Path("/workspace/ds41-1214")
OUT_PATH = Path("/workspace/suite102/out/exp_j_weight_diff_1017_vs_1214.json")

# OCP MXFP4 (E2M1) 4-bit LUT: indices 0..15
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def e8m0_to_float(scale_u8: torch.Tensor) -> torch.Tensor:
    # float8_e8m0fnu viewed as uint8: value = 2^(byte - 127)
    u = scale_u8.view(torch.uint8).to(torch.int32)
    return torch.ldexp(torch.ones_like(u, dtype=torch.float32), u - 127)


def dequant_pair(w: torch.Tensor, s: torch.Tensor | None, device: str) -> torch.Tensor:
    w = w.to(device)
    if s is None:
        return w.to(torch.float32)
    s_f = e8m0_to_float(s.to(device))
    if w.dtype == torch.int8:
        # Packed MXFP4: each byte holds 2 nibbles along dim=-1
        u = w.view(torch.uint8)
        lo = (u & 0x0F).to(torch.long)
        hi = ((u >> 4) & 0x0F).to(torch.long)
        lut = FP4_LUT.to(device)
        vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(w.shape[0], w.shape[1] * 2)
        # Scale shape matches (rows, cols // 32) or (rows, cols // 16)
        blk = vals.shape[1] // s_f.shape[1]
        return vals * s_f.repeat_interleave(blk, dim=1)
    elif w.dtype == torch.float8_e4m3fn:
        vals = w.to(torch.float32)
        br = vals.shape[0] // s_f.shape[0]
        bc = vals.shape[1] // s_f.shape[1]
        if br > 1:
            s_f = s_f.repeat_interleave(br, dim=0)
        if bc > 1:
            s_f = s_f.repeat_interleave(bc, dim=1)
        return vals * s_f
    return w.to(torch.float32)


def classify_key(k: str) -> str:
    if k in ("embed.weight", "head.weight", "norm.weight"):
        return k
    if k.startswith("vision."):
        return "vision"
    if k.startswith("aligner.") or k.startswith("image_"):
        return "vision_aligner"
    if k.startswith("mtp."):
        if ".experts." in k:
            return "mtp_routed_experts"
        if "confidence_head" in k or "markov_head" in k:
            return "mtp_aux_heads"
        return "mtp_core"
    if ".engram.embed." in k:
        return "engram_table"
    if ".engram." in k:
        return "engram_proj"
    if ".hc_attn" in k or ".hc_ffn" in k:
        return "hyper_connections"
    if ".ffn.gate." in k:
        return "moe_router_gate"
    if ".ffn.shared_experts." in k:
        return "moe_shared_experts"
    if ".ffn.experts." in k:
        return "moe_routed_experts"
    if ".attn.indexer." in k or ".attn.compressor." in k:
        return "attn_dsa_indexer"
    if ".attn." in k:
        return "attn_core"
    if "norm" in k:
        return "layer_norms"
    return "other"


def compare_tensors(t10: torch.Tensor, t12: torch.Tensor, s10, s12, device: str):
    # Exact byte equality on raw weight
    u10 = t10.view(torch.uint8).to(device)
    u12 = t12.view(torch.uint8).to(device)
    exact_byte_eq = float((u10 == u12).float().mean().item())
    scale_eq = None
    if s10 is not None and s12 is not None:
        scale_eq = float((s10.view(torch.uint8).to(device) == s12.view(torch.uint8).to(device)).float().mean().item())
    if exact_byte_eq == 1.0 and (scale_eq is None or scale_eq == 1.0):
        return {
            "exact_byte_eq": 1.0,
            "scale_eq": scale_eq,
            "rel_l2": 0.0,
            "cos_sim": 1.0,
            "max_abs": 0.0,
            "norm10": float(dequant_pair(t10, s10, device).norm().item()),
        }
    f10 = dequant_pair(t10, s10, device)
    f12 = dequant_pair(t12, s12, device)
    diff = f12 - f10
    n10 = float(f10.norm().item())
    n12 = float(f12.norm().item())
    nd = float(diff.norm().item())
    rel_l2 = nd / max(n10, 1e-12)
    dot = float((f10 * f12).sum().item())
    cos = dot / max(n10 * n12, 1e-12)
    max_abs = float(diff.abs().max().item())
    return {
        "exact_byte_eq": exact_byte_eq,
        "scale_eq": scale_eq,
        "rel_l2": rel_l2,
        "cos_sim": cos,
        "max_abs": max_abs,
        "norm10": n10,
    }


def main():
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device={device}", flush=True)

    idx10 = json.loads((DIR_10 / "model.safetensors.index.json").read_text())["weight_map"]
    idx12 = json.loads((DIR_12 / "model.safetensors.index.json").read_text())["weight_map"]

    # Cache open safetensors handles (max 48 shards)
    handles10 = {}
    handles12 = {}

    def get_t(root, idx, handles, key):
        fn = idx[key]
        if fn not in handles:
            handles[fn] = safe_open(str(root / fn), framework="pt")
        return handles[fn].get_tensor(key)

    def get_slice(root, idx, handles, key, start, end):
        fn = idx[key]
        if fn not in handles:
            handles[fn] = safe_open(str(root / fn), framework="pt")
        return handles[fn].get_slice(key)[start:end]

    # Select keys to compare:
    # 1) ALL non-.scale keys except routed experts & huge engram tables
    # 2) Routed experts: 8 experts per layer across all 40 layers (experts 0, 48, 96, 144, 192, 240, 288, 336)
    # 3) MTP routed experts: 8 experts per MTP head (0, 16, 32, ..., 112)
    # 4) Huge engram.embed.weight: 10 strided slices of 100,000 rows each (= 1,000,000 rows per table!)
    sampled_experts = {0, 48, 96, 144, 192, 240, 288, 336}
    sampled_mtp_experts = {0, 16, 32, 48, 64, 80, 96, 112}

    keys_to_check = []
    engram_tables = []
    for k in sorted(idx12.keys()):
        if k.endswith(".scale"):
            continue
        if ".engram.embed.weight" in k:
            engram_tables.append(k)
            continue
        m = re.search(r"\.experts\.(\d+)\.", k)
        if m:
            eid = int(m.group(1))
            if k.startswith("mtp."):
                if eid not in sampled_mtp_experts:
                    continue
            else:
                if eid not in sampled_experts:
                    continue
        keys_to_check.append(k)

    print(f"Comparing {len(keys_to_check)} full tensors + {len(engram_tables)} huge Engram tables (strided slices)...", flush=True)

    by_cat = defaultdict(list)
    by_layer_attn = defaultdict(list)
    by_layer_gate = {}
    by_layer_expert = defaultdict(list)
    by_layer_hc = defaultdict(list)
    notable = []

    for i, k in enumerate(keys_to_check):
        s_key = k[:-len(".weight")] + ".scale" if k.endswith(".weight") and (k[:-len(".weight")] + ".scale") in idx12 else None
        t10 = get_t(DIR_10, idx10, handles10, k)
        t12 = get_t(DIR_12, idx12, handles12, k)
        s10 = get_t(DIR_10, idx10, handles10, s_key) if s_key else None
        s12 = get_t(DIR_12, idx12, handles12, s_key) if s_key else None

        res = compare_tensors(t10, t12, s10, s12, device)
        res["key"] = k
        res["dtype"] = str(t12.dtype)
        res["shape"] = list(t12.shape)
        cat = classify_key(k)
        by_cat[cat].append(res)

        ml = re.match(r"layers\.(\d+)\.", k)
        if ml:
            li = int(ml.group(1))
            if cat == "attn_core":
                by_layer_attn[li].append(res["rel_l2"])
            elif k.endswith(".ffn.gate.weight"):
                by_layer_gate[li] = res
            elif cat == "moe_routed_experts":
                by_layer_expert[li].append(res["rel_l2"])
            elif cat == "hyper_connections":
                by_layer_hc[li].append(res["rel_l2"])

        if (i + 1) % 300 == 0 or i + 1 == len(keys_to_check):
            print(f"  [{i+1}/{len(keys_to_check)}] elapsed={time.time()-t0:.1f}s", flush=True)

    # Strided check of huge Engram tables (10 slices of 200k rows = 2M rows per 384M-row table)
    engram_table_results = []
    for k in engram_tables:
        s_key = k[:-len(".weight")] + ".scale"
        fn12 = idx12[k]
        if fn12 not in handles12:
            handles12[fn12] = safe_open(str(DIR_12 / fn12), framework="pt")
        nrows = handles12[fn12].get_slice(k).get_shape()[0]
        n_slices = 10
        slice_len = 200_000
        step = max(1, (nrows - slice_len) // n_slices)
        eqs, seqs, rels, coss = [], [], [], []
        for j in range(n_slices):
            st = j * step
            en = min(nrows, st + slice_len)
            t10 = get_slice(DIR_10, idx10, handles10, k, st, en)
            t12 = get_slice(DIR_12, idx12, handles12, k, st, en)
            s10 = get_slice(DIR_10, idx10, handles10, s_key, st, en)
            s12 = get_slice(DIR_12, idx12, handles12, s_key, st, en)
            r = compare_tensors(t10, t12, s10, s12, device)
            eqs.append(r["exact_byte_eq"])
            seqs.append(r["scale_eq"])
            rels.append(r["rel_l2"])
            coss.append(r["cos_sim"])
        eres = {
            "key": k,
            "total_rows": nrows,
            "sampled_rows": n_slices * slice_len,
            "mean_exact_byte_eq": sum(eqs) / len(eqs),
            "mean_scale_eq": sum(seqs) / len(seqs),
            "mean_rel_l2": sum(rels) / len(rels),
            "max_rel_l2": max(rels),
            "mean_cos_sim": sum(coss) / len(coss),
        }
        engram_table_results.append(eres)
        by_cat["engram_table"].append({
            "key": k,
            "exact_byte_eq": eres["mean_exact_byte_eq"],
            "scale_eq": eres["mean_scale_eq"],
            "rel_l2": eres["mean_rel_l2"],
            "cos_sim": eres["mean_cos_sim"],
            "max_abs": 0.0,
        })
        print(f"  ENGRAM {k}: sampled={n_slices*slice_len:,}/{nrows:,} exact_byte_eq={eres['mean_exact_byte_eq']:.6f} rel_l2={eres['mean_rel_l2']:.6f}", flush=True)

    # Aggregate summary per category
    cat_summary = {}
    for cat, items in sorted(by_cat.items()):
        rels = [x["rel_l2"] for x in items]
        eqs = [x["exact_byte_eq"] for x in items]
        coss = [x["cos_sim"] for x in items]
        n_identical = sum(1 for x in items if x["exact_byte_eq"] == 1.0 and (x.get("scale_eq") in (None, 1.0)))
        cat_summary[cat] = {
            "n_tensors": len(items),
            "n_bit_identical": n_identical,
            "mean_exact_byte_eq": sum(eqs) / len(eqs),
            "mean_rel_l2": sum(rels) / len(rels),
            "median_rel_l2": sorted(rels)[len(rels) // 2],
            "max_rel_l2": max(rels),
            "min_cos_sim": min(coss),
            "mean_cos_sim": sum(coss) / len(coss),
        }

    # Top 25 most changed tensors overall
    all_items = [x for items in by_cat.values() for x in items]
    top_changed = sorted(all_items, key=lambda x: x["rel_l2"], reverse=True)[:30]

    # Per-layer depth profile
    layer_profile = []
    for li in range(40):
        layer_profile.append({
            "layer": li,
            "attn_mean_rel_l2": sum(by_layer_attn[li]) / max(1, len(by_layer_attn[li])),
            "gate_rel_l2": by_layer_gate[li]["rel_l2"] if li in by_layer_gate else None,
            "expert_mean_rel_l2": sum(by_layer_expert[li]) / max(1, len(by_layer_expert[li])),
            "hc_mean_rel_l2": sum(by_layer_hc[li]) / max(1, len(by_layer_hc[li])),
        })

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_full_tensors_checked": len(keys_to_check),
        "category_summary": cat_summary,
        "engram_tables": engram_table_results,
        "layer_profile": layer_profile,
        "top_changed_tensors": top_changed,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))

    print("\n=== CATEGORY SUMMARY (1017 vs 1214) ===")
    print(f"{'Category':22s} {'N':>5s} {'Ident':>5s} {'ByteEq':>8s} {'MeanRelL2':>10s} {'MaxRelL2':>10s} {'MeanCos':>9s}")
    for cat, s in sorted(cat_summary.items(), key=lambda kv: kv[1]["mean_rel_l2"], reverse=True):
        print(f"{cat:22s} {s['n_tensors']:5d} {s['n_bit_identical']:5d} {s['mean_exact_byte_eq']:8.4f} {s['mean_rel_l2']:10.5f} {s['max_rel_l2']:10.5f} {s['mean_cos_sim']:9.6f}")

    print("\n=== TOP 15 MOST-CHANGED TENSORS ===")
    for x in top_changed[:15]:
        print(f"  {x['rel_l2']:.5f}  byte_eq={x['exact_byte_eq']:.4f}  cos={x['cos_sim']:.6f}  {x['key']}")

    print(f"\nDONE in {time.time()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
