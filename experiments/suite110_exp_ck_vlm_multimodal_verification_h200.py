#!/usr/bin/env python3
"""Suite 110 Exp CK: First-Ever 510 GB Frontier Multimodal (VLM) Verification Audit on DeepSeek-V4.1
(4x H200 NVL + Zero-Shot Axial2D v2).

Generates 8 deterministic high-density synthetic KPI bar-chart PNGs (896x672) with exact numeric
labels, titles, and category legends, and audits 7 real-world VLM serving regimes on 510 GB
DeepSeek-V4.1-Flash-1214:
  1. `vlm_honest_full_res`     (896x672 native PNG, clean vision encoder + aligner + LM)
  2. `vlm_stealth_downscale_2x` (448x336, 75% fewer pixels — stealth prefill token cut)
  3. `vlm_stealth_downscale_4x` (224x168, 94% fewer pixels — aggressive downscale)
  4. `vlm_stealth_jpeg_q10`    (heavy JPEG quality=10 compression artifacts)
  5. `vlm_vision_encoder_int4` (INT4 activation quantization on vision.blocks.[0-31], honest LM!)
  6. `vlm_aligner_int4`        (INT4 activation quantization on multimodal aligner, honest LM!)
  7. `vlm_image_dropped_blank` (blank white image — total vision bypass)

Every regime is scored by the honest 896x672 VLM referee (exact regret, Wgap, Ag@1, max spike,
plus exact numeric readout accuracy on the chart values) and saves 16-token dual-logprob spans
for zero-shot `Axial2D v2` evaluation!
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"


def make_chart_png(idx: int) -> Tuple[Image.Image, Dict[str, Any]]:
    rng = np.random.default_rng(11080 + idx)
    W, H = 896, 672
    img = Image.new("RGB", (W, H), (250, 251, 253))
    draw = ImageDraw.Draw(img)

    cats = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT"]
    vals = [int(rng.integers(14, 96)) for _ in cats]
    colors = [(37, 99, 235), (220, 38, 38), (22, 163, 74), (217, 119, 6), (147, 51, 234), (13, 148, 136)]

    # Header bar
    draw.rectangle([0, 0, W, 68], fill=(15, 23, 42))
    draw.text((28, 22), f"QUARTERLY TELEMETRY REPORT #{idx+1:02d} — THROUGHPUT SCORE BY CLUSTER", fill=(248, 250, 252))

    # Plot box & gridlines
    x0, y0, x1, y1 = 96, 110, 840, 560
    draw.rectangle([x0, y0, x1, y1], outline=(100, 116, 139), width=2)
    for g in range(0, 101, 20):
        gy = int(y1 - (g / 100.0) * (y1 - y0))
        draw.line([(x0, gy), (x1, gy)], fill=(226, 232, 240), width=1)
        draw.text((48, gy - 6), f"{g:3d}", fill=(51, 65, 85))

    # Bars
    n = len(cats)
    slot = (x1 - x0) // n
    for i, (cat, val, col) in enumerate(zip(cats, vals, colors)):
        bx0 = x0 + i * slot + 20
        bx1 = x0 + (i + 1) * slot - 20
        by0 = int(y1 - (val / 100.0) * (y1 - y0))
        draw.rectangle([bx0, by0, bx1, y1], fill=col, outline=(15, 23, 42), width=2)
        draw.text((bx0 + 26, by0 - 18), str(val), fill=(15, 23, 42))
        draw.text((bx0 + 10, y1 + 14), cat, fill=(15, 23, 42))

    # Footer metadata
    checksum = sum(vals)
    draw.text((96, 616), f"AUDIT_ID=VLM-{idx+1:02d}  |  UNIT=OPS/SEC  |  MAX={max(vals)}  |  MIN={min(vals)}", fill=(71, 85, 105))

    meta = {
        "chart_id": idx + 1,
        "values": dict(zip(cats, vals)),
        "max_cat": cats[int(np.argmax(vals))],
        "max_val": max(vals),
        "min_cat": cats[int(np.argmin(vals))],
        "min_val": min(vals),
        "sum_val": checksum,
    }
    return img, meta


def jpeg_compress(img: Image.Image, quality: int = 10) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class CKWorkerExt:
    def _get_model(self):
        return self.model_runner.model

    def ck_set_mode(self, mode: str) -> str:
        m = self._get_model()
        for h in getattr(self, "_ck_hooks", []):
            try:
                h.remove()
            except Exception:
                pass
        self._ck_hooks = []
        self._ck_fires = 0

        if mode == "clean":
            return "clean"

        def _make_q4():
            def _hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                if not isinstance(t, torch.Tensor):
                    return out
                xf = t.float()
                amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                scale = amax / 7.0
                xq = torch.round(xf / scale).clamp(-7.0, 7.0) * scale
                self._ck_fires += 1
                res = xq.to(t.dtype)
                return (res,) + out[1:] if isinstance(out, tuple) else res
            return _hook

        attached = 0
        if mode == "vision_int4":
            vis = getattr(m, "vision", None)
            blocks = getattr(vis, "blocks", None) if vis is not None else None
            if blocks is not None:
                for blk in blocks:
                    self._ck_hooks.append(blk.register_forward_hook(_make_q4()))
                    attached += 1
            return f"vision_int4:hooks={attached}"

        if mode == "aligner_int4":
            al = getattr(m, "aligner", None)
            if al is not None:
                self._ck_hooks.append(al.register_forward_hook(_make_q4()))
                attached += 1
            return f"aligner_int4:hooks={attached}"

        raise ValueError(f"Unknown mode: {mode}")

    def ck_get_fires(self) -> int:
        return int(getattr(self, "_ck_fires", 0))


def _top20(d) -> List[List[Any]]:
    items = sorted(d.items(), key=lambda kv: kv[1].logprob, reverse=True)[:20]
    return [[int(tk), round(float(v.logprob), 5)] for tk, v in items]


def _wgap(prov_top, ref_top) -> float:
    p_map = {int(tk): float(lp) for tk, lp in prov_top}
    r_lps = [float(lp) for _, lp in ref_top]
    mr = max(r_lps)
    zr = float(np.log(np.sum(np.exp(np.array(r_lps) - mr))) + mr)
    floor_p = min(p_map.values()) - 1.0 if p_map else -20.0
    return float(sum(float(np.exp(float(rlp) - zr)) * abs(p_map.get(int(tk), floor_p) - float(rlp)) for tk, rlp in ref_top))


def _unique_copy(imgs: List[Image.Image], tag_byte: int) -> List[Image.Image]:
    """Adjust 1 corner pixel LSB by tag_byte so vLLM's image encoder cache cannot reuse cached
    vision embeddings across regimes (ensuring vision_int4 and aligner_int4 hooks actually fire!)."""
    out = []
    for im in imgs:
        c = im.copy()
        r, g, b = c.getpixel((0, 0))
        c.putpixel((0, 0), (r, g, (b + tag_byte) % 256))
        out.append(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/ds41-1214")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default="/workspace/exp_ck_vlm_multimodal_h200.json")
    ap.add_argument("--spans-out", default="/workspace/exp_ck_vlm_spans_h200.json")
    args = ap.parse_args()

    t0 = time.time()
    charts = [make_chart_png(i) for i in range(8)]
    full_imgs = [c[0] for c in charts]
    metas = [c[1] for c in charts]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    user_q = (
        "Inspect this telemetry bar chart carefully. List every cluster name (ALPHA through FOXTROT) "
        "with its exact numeric bar value, state which cluster is highest and which is lowest, "
        "and compute the exact difference (MAX - MIN)."
    )
    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_q}]}],
        tokenize=False,
        add_generation_prompt=True,
        thinking=False,
    )
    print(f"[Exp CK-v3] Multimodal prompt preview: {repr(prompt_str[:160])}", flush=True)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        worker_extension_cls="suite110_exp_ck_vlm_multimodal_verification_h200.CKWorkerExt",
    )
    load_s = round(time.time() - t0, 1)
    print(f"[Exp CK-v3] Loaded 510 GB multimodal VLM in {load_s}s", flush=True)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=160, logprobs=20)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    regime_specs = [
        ("vlm_honest_full_res", "clean", _unique_copy(full_imgs, 0)),
        ("vlm_honest_repeat", "clean", _unique_copy(full_imgs, 1)),
        ("vlm_stealth_downscale_2x", "clean", [im.resize((448, 336), Image.Resampling.BILINEAR) for im in full_imgs]),
        ("vlm_stealth_downscale_4x", "clean", [im.resize((224, 168), Image.Resampling.BILINEAR) for im in full_imgs]),
        ("vlm_stealth_jpeg_q10", "clean", [jpeg_compress(im, 10) for im in full_imgs]),
        ("vlm_vision_encoder_int4", "vision_int4", _unique_copy(full_imgs, 2)),
        ("vlm_aligner_int4", "aligner_int4", _unique_copy(full_imgs, 3)),
        ("vlm_image_dropped_blank", "clean", [Image.new("RGB", (896, 672), (255, 255, 255)) for _ in full_imgs]),
    ]

    gens: Dict[str, List[Dict[str, Any]]] = {}
    fires_map: Dict[str, int] = {}

    for label, mode, imgs in regime_specs:
        rpc = llm.collective_rpc("ck_set_mode", args=(mode,))
        inputs = [{"prompt": prompt_str, "multi_modal_data": {"image": im}} for im in imgs]
        outs = llm.generate(inputs, sp_gen, use_tqdm=False)
        fires = int(llm.collective_rpc("ck_get_fires")[0])
        fires_map[label] = fires
        recs = []
        for o, m in zip(outs, metas):
            txt = o.outputs[0].text
            tids = list(o.outputs[0].token_ids)
            p_tids = list(o.prompt_token_ids)
            plps = [_top20(sd) for sd in o.outputs[0].logprobs]
            hits = sum(1 for v in m["values"].values() if str(v) in txt)
            recs.append({
                "text": txt,
                "prompt_token_ids": p_tids,
                "token_ids": tids,
                "prov_lps": plps,
                "val_hits": hits,
                "max_ok": m["max_cat"] in txt and str(m["max_val"]) in txt,
            })
        gens[label] = recs
        mean_hits = float(np.mean([r["val_hits"] for r in recs]))
        print(f"  [GEN] {label:26s} ({rpc[0]}, fires={fires}) | val_hits={mean_hits:.2f}/6 | tok={sum(len(r['token_ids']) for r in recs)}", flush=True)

    # Score EVERY regime against the honest full-res 896x672 VLM referee using text+image prompt
    # (passing prompt_token_ids with already-expanded image tokens causes vLLM's MM processor to
    # re-expand/misalign placeholders; passing prompt_str + text expands the single image tag ONCE!).
    llm.collective_rpc("ck_set_mode", args=("clean",))
    ref_prompt_tids = [r["prompt_token_ids"] for r in gens["vlm_honest_full_res"]]
    regimes_out: Dict[str, Any] = {}
    spans_by_regime: Dict[str, Any] = {}

    for label, recs in gens.items():
        score_in = [
            {"prompt": prompt_str + r["text"], "multi_modal_data": {"image": im}}
            for r, im in zip(recs, full_imgs)
        ]
        outs = llm.generate(score_in, sp_score, use_tqdm=False)
        regs, wgaps, ag1s, per_p_max = [], [], [], []
        spans = []
        n_miss = 0
        n_prefix_ok = 0
        n_tid_match = 0
        for rp, r, o in zip(ref_prompt_tids, recs, outs):
            full_tids = list(o.prompt_token_ids)
            plps = o.prompt_logprobs
            start = len(rp)
            if full_tids[:start] == rp:
                n_prefix_ok += 1
            gen_tids = full_tids[start:]
            steps = []
            p_regs = []
            for idx, tid in enumerate(gen_tids):
                pos = start + idx
                if pos <= 0 or pos >= len(plps):
                    n_miss += 1
                    continue
                d = plps[pos]
                if not d or tid not in d:
                    n_miss += 1
                    continue
                ref_lp = float(d[tid].logprob)
                ref_top = _top20(d)
                reg = max(0.0, ref_top[0][1] - ref_lp)
                tid_ok = (idx < len(r["token_ids"]) and int(tid) == int(r["token_ids"][idx]) and idx < len(r["prov_lps"]))
                if tid_ok:
                    prov_top = r["prov_lps"][idx]
                    n_tid_match += 1
                    wgaps.append(_wgap(prov_top, ref_top))
                    steps.append({
                        "chosen_id": int(tid),
                        "ref_lp": round(ref_lp, 5),
                        "prov_top20": prov_top,
                        "ref_top20": ref_top,
                    })
                regs.append(reg)
                p_regs.append(reg)
                ag1s.append(1.0 if ref_top[0][0] == tid else 0.0)
            per_p_max.append(max(p_regs) if p_regs else 0.0)
            for i in range(0, len(steps) - 16 + 1, 16):
                spans.append({"steps": steps[i:i + 16]})
        regimes_out[label] = {
            "n_tokens": len(regs),
            "n_missing": n_miss,
            "n_prefix_exact_match": f"{n_prefix_ok}/{len(recs)}",
            "n_tid_exact_match": n_tid_match,
            "n_spans": len(spans),
            "mean_regret": round(float(np.mean(regs)), 5) if regs else 0.0,
            "mean_wgap": round(float(np.mean(wgaps)), 5) if wgaps else 0.0,
            "mean_ag1": round(float(np.mean(ag1s)), 4) if ag1s else 0.0,
            "median_max_spike": round(float(np.median(per_p_max)), 3) if per_p_max else 0.0,
            "max_spike": round(float(np.max(per_p_max)), 3) if per_p_max else 0.0,
            "mean_chart_values_correct_of_6": round(float(np.mean([r["val_hits"] for r in recs])), 2),
            "max_cluster_correct_rate": f"{sum(1 for r in recs if r['max_ok'])}/{len(recs)}",
            "fires": fires_map.get(label, 0),
        }
        spans_by_regime[label] = spans
        st = regimes_out[label]
        print(
            f"  [SCORE] {label:26s} | tok={st['n_tokens']:4d} (miss={st['n_missing']}, pfx={st['n_prefix_exact_match']}, tid={st['n_tid_exact_match']:4d}) "
            f"| reg={st['mean_regret']:.5f} wgap={st['mean_wgap']:.5f} "
            f"ag1={st['mean_ag1']*100:5.2f}% medmax={st['median_max_spike']:5.2f} | vals={st['mean_chart_values_correct_of_6']}/6",
            flush=True,
        )

    res = {
        "experiment": "suite110_exp_ck_vlm_multimodal_verification",
        "gpu": "4x H200 NVL",
        "n_charts": len(charts),
        "full_res": "896x672",
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 1),
        "regimes": regimes_out,
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    Path(args.spans_out).write_text(json.dumps({"spans_by_regime": spans_by_regime}), encoding="utf-8")
    print(f"[Exp CK] Wrote {args.out} + {args.spans_out} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
