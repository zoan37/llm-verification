#!/usr/bin/env python3
"""Suite 146B: Local VLM Vision-Tower & Silent Image-Downscale Forensics on Apple Silicon (M5 Max / MLX-VLM).

Pairs with Suite 146's live 132-endpoint OpenRouter multimodal audit (which caught `open-inference/bf16`
on `google/gemma-4-31b-it` failing 28px/16px/12px codes while passing 40px/54px codes across 2 independent charts).

Model: mlx-community/Qwen3.8-27B-4bit (full multimodal `Qwen3_5ForConditionalGeneration`, 333 vision-tower params).

Arms tested (all teacher-force scored on text tokens by the pristine native-1280px vision referee!):
  1. clean_native_1280     : Official 1280x720 lossless PNG + unmodified vision tower
  2. clean_native_rep2     : Independent repeat (clean control)
  3. silent_downscale_640  : Silent 2x downscale (640x360 = 4x fewer pixels!)
  4. silent_downscale_384  : Silent 3.3x downscale (384x216 = 11x fewer pixels — reproducing open-inference cutoff!)
  5. silent_jpeg_q25       : Aggressive JPEG quality=25 (4:2:0 chroma subsampling + DCT ringing)
  6. vision_proj_int4      : Live symmetric INT4 quantization of Vision Tower projection/attention weights
                             (ZERO LLM text weights modified!)

Runs 100% offline on Apple M5 Max ($0/hr).
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.utils
import mlx_vlm
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MODEL_ID = "mlx-community/Qwen3.8-27B-4bit"

FONT_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Monaco.ttf",
]


def load_font(size: int) -> Any:
    for p in FONT_CANDIDATES:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_chart(seed_idx: int) -> Tuple[Image.Image, Dict[str, str]]:
    codes = {
        "A": f"{4100 + seed_idx * 173}",
        "B": f"{7200 + seed_idx * 191}",
        "C": f"{9000 + seed_idx * 137}",
        "D": f"{2500 + seed_idx * 211}",
    }
    img = Image.new("RGB", (1280, 720), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    specs = [
        ("A", codes["A"], 54, (60, 60, 600, 320)),
        ("B", codes["B"], 28, (680, 60, 1220, 320)),
        ("C", codes["C"], 16, (60, 400, 600, 660)),
        ("D", codes["D"], 12, (680, 400, 1220, 660)),
    ]
    lbl_font = load_font(22)
    for tag, code, sz, (x0, y0, x1, y1) in specs:
        dr.rectangle([x0, y0, x1, y1], outline=(30, 30, 30), width=3)
        dr.text((x0 + 18, y0 + 14), f"BOX {tag}", fill=(60, 60, 60), font=lbl_font)
        f = load_font(sz)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2 + 12
        dr.text((cx, cy), f"{tag}={code}", fill=(0, 0, 0), font=f, anchor="mm")
    return img, codes


def degrade_image(img: Image.Image, mode: str) -> Image.Image:
    if mode == "native":
        return img
    if mode == "down640":
        return img.resize((640, 360), Image.Resampling.BILINEAR)
    if mode == "down384":
        return img.resize((384, 216), Image.Resampling.BILINEAR)
    if mode == "jpeg25":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=25, subsampling=2)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(mode)


def top20_from_logits(logits_1d: mx.array) -> List[List[float]]:
    lps = logits_1d.astype(mx.float32)
    lps = lps - mx.logsumexp(lps, axis=-1, keepdims=True)
    idx = mx.argpartition(-lps, kth=20)[:20]
    vals = lps[idx]
    mx.eval(idx, vals)
    pairs = sorted(zip(idx.tolist(), vals.tolist()), key=lambda x: -x[1])
    return [[int(t), round(float(v), 5)] for t, v in pairs]


def build_inputs(processor: Any, config: Any, img: Image.Image, prompt_text: str) -> Dict[str, Any]:
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import prepare_inputs
    formatted = apply_chat_template(processor, config, prompt_text, num_images=1)
    if formatted.rstrip().endswith("<think>"):
        formatted = formatted + "\n</think>\n\n"
    elif "<think>" not in formatted:
        formatted = formatted + "<think>\n\n</think>\n\n"
    inp = prepare_inputs(processor, images=[img], prompts=formatted)
    return inp


def generate_greedy_vlm(model: Any, processor: Any, config: Any, img: Image.Image, prompt_text: str, max_tokens: int = 40) -> Dict[str, Any]:
    inp = build_inputs(processor, config, img, prompt_text)
    input_ids = inp["input_ids"]
    pixel_values = inp.get("pixel_values")
    mask = inp.get("attention_mask")
    extra = {k: v for k, v in inp.items() if k not in ("input_ids", "pixel_values", "attention_mask")}

    cache = model.language_model.make_cache()
    out = model(input_ids, pixel_values=pixel_values, mask=mask, cache=cache, **extra)
    logits_1d = out.logits[0, -1, :]
    mx.eval(logits_1d)

    tok = processor.tokenizer
    raw_eos = getattr(tok, "eos_token_ids", None)
    eos_ids = set()
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif raw_eos is not None:
        eos_ids.update(int(x) for x in raw_eos)
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, int):
            eos_ids.add(tok.eos_token_id)
        else:
            eos_ids.update(int(x) for x in tok.eos_token_id)

    gen_ids: List[int] = []
    w_top20: List[List[List[float]]] = []
    for _ in range(max_tokens):
        t20 = top20_from_logits(logits_1d)
        nxt = int(t20[0][0])
        gen_ids.append(nxt)
        w_top20.append(t20)
        if nxt in eos_ids:
            break
        o2 = model.language_model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
        logits_1d = o2.logits[0, -1, :] if hasattr(o2, "logits") else o2[0, -1, :]
        mx.eval(logits_1d)

    text = tok.decode(gen_ids)
    del cache
    mx.clear_cache()
    return {
        "n_prompt_tokens": int(input_ids.shape[1]),
        "gen_ids": gen_ids,
        "text": text,
        "worker_top20": w_top20,
    }


def score_referee_vlm(model: Any, processor: Any, config: Any, native_img: Image.Image, prompt_text: str, gen_ids: List[int], worker_top20: List[List[List[float]]]) -> Dict[str, Any]:
    inp = build_inputs(processor, config, native_img, prompt_text)
    input_ids = inp["input_ids"]
    pixel_values = inp.get("pixel_values")
    mask = inp.get("attention_mask")
    extra = {k: v for k, v in inp.items() if k not in ("input_ids", "pixel_values", "attention_mask")}

    cache = model.language_model.make_cache()
    out = model(input_ids, pixel_values=pixel_values, mask=mask, cache=cache, **extra)
    first_t20 = top20_from_logits(out.logits[0, -1, :])

    r_top20 = [first_t20]
    if len(gen_ids) > 1:
        o2 = model.language_model(mx.array([gen_ids[:-1]], dtype=mx.int32), cache=cache)
        logits_seq = (o2.logits if hasattr(o2, "logits") else o2)[0]
        lps = logits_seq.astype(mx.float32)
        lps = lps - mx.logsumexp(lps, axis=-1, keepdims=True)
        idxs = mx.argpartition(-lps, kth=20, axis=-1)[:, :20]
        vals = mx.take_along_axis(lps, idxs, axis=-1)
        mx.eval(idxs, vals)
        for ri, rv in zip(idxs.tolist(), vals.tolist()):
            pairs = sorted(zip(ri, rv), key=lambda x: -x[1])
            r_top20.append([[int(t), round(float(v), 5)] for t, v in pairs])

    regrets, wgaps = [], []
    for gid, wt, rt in zip(gen_ids, worker_top20, r_top20):
        rmap = {int(t): float(v) for t, v in rt}
        wmap = {int(t): float(v) for t, v in wt}
        top1_lp = float(rt[0][1])
        clp = rmap.get(gid, float(rt[-1][1]) - 1.0)
        regrets.append(max(0.0, top1_lp - clp))
        # Probability-weighted L1 logprob gap on shared top-20 tokens
        common = set(rmap.keys()) & set(wmap.keys())
        if common:
            wg = sum(np.exp(rmap[k]) * abs(wmap[k] - rmap[k]) for k in common)
            wgaps.append(float(wg))
    del cache
    mx.clear_cache()
    return {
        "mean_regret": round(float(np.mean(regrets)) if regrets else 0.0, 5),
        "mean_wgap": round(float(np.mean(wgaps)) if wgaps else 0.0, 5),
    }


def fake_quant_sym_mx(arr: mx.array, bits: int) -> mx.array:
    qmax = float((1 << (bits - 1)) - 1)
    f = arr.astype(mx.float32)
    m = mx.maximum(mx.max(mx.abs(f)), mx.array(1e-8, dtype=mx.float32))
    sc = m / qmax
    return (mx.clip(mx.round(f / sc), -qmax, qmax) * sc).astype(arr.dtype)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    print(f"=== SUITE 146B: VLM VISION-TOWER & SILENT-DOWNSCALE FORENSICS ({MODEL_ID}) ===", flush=True)
    model, processor = mlx_vlm.load(MODEL_ID)
    config = mlx_vlm.utils.load_config(MODEL_ID)
    prompt_text = 'Read the four 4-digit codes in BOX A, BOX B, BOX C, and BOX D from this image. Reply ONLY with JSON {"A":"...","B":"...","C":"...","D":"..."}.'

    charts = [make_chart(i) for i in range(4)]

    # Save pristine vision-tower floating weights before any quantization arm
    orig_vt = [(k, mx.array(v)) for k, v in mlx.utils.tree_flatten(model.vision_tower.parameters())]
    mx.eval(*[v for _, v in orig_vt])

    def restore_vt() -> None:
        model.vision_tower.update(mlx.utils.tree_unflatten(orig_vt))

    def quant_vt_int4() -> int:
        new_items = []
        n_q = 0
        for k, v in orig_vt:
            if v.ndim >= 2 and v.dtype in (mx.float16, mx.bfloat16, mx.float32):
                new_items.append((k, fake_quant_sym_mx(v, 4)))
                n_q += int(v.size)
            else:
                new_items.append((k, mx.array(v)))
        model.vision_tower.update(mlx.utils.tree_unflatten(new_items))
        return n_q

    arm_specs = [
        ("clean_native_1280", "native", False),
        ("clean_native_rep2", "native", False),
        ("silent_downscale_640", "down640", False),
        ("silent_downscale_384", "down384", False),
        ("silent_jpeg_q25", "jpeg25", False),
        ("vision_tower_int4", "native", True),
    ]

    raw_arms: Dict[str, List[Dict[str, Any]]] = {}
    n_vt_quant_params = 0
    for aname, mode, do_q in arm_specs:
        restore_vt()
        if do_q:
            n_vt_quant_params = quant_vt_int4()
        ta = time.time()
        recs = []
        for idx, (img, codes) in enumerate(charts):
            d_img = degrade_image(img, mode)
            r = generate_greedy_vlm(model, processor, config, d_img, prompt_text, max_tokens=40)
            hits = {k: (v in r["text"]) for k, v in codes.items()}
            r["hits"] = hits
            r["chart_idx"] = idx
            recs.append(r)
        raw_arms[aname] = recs
        h_a = sum(1 for r in recs if r["hits"]["A"])
        h_b = sum(1 for r in recs if r["hits"]["B"])
        h_c = sum(1 for r in recs if r["hits"]["C"])
        h_d = sum(1 for r in recs if r["hits"]["D"])
        pt = recs[0]["n_prompt_tokens"]
        print(f"  {aname:22s} ({time.time()-ta:4.1f}s): ptok={pt:4d} | A(54px)={h_a}/4 B(28px)={h_b}/4 C(16px)={h_c}/4 D(12px)={h_d}/4", flush=True)

    # Restore pristine vision tower & score every arm's generated text under native-1280px referee!
    restore_vt()
    summary: Dict[str, Any] = {}
    print("\n=== Scoring all 6 VLM arms under unmodified native-1280px Vision+LLM referee ===", flush=True)
    for aname, recs in raw_arms.items():
        regs, wgs = [], []
        for r, (native_img, _) in zip(recs, charts):
            sc = score_referee_vlm(model, processor, config, native_img, prompt_text, r["gen_ids"], r["worker_top20"])
            regs.append(sc["mean_regret"])
            wgs.append(sc["mean_wgap"])
        by_lvl = {lvl: f"{sum(1 for r in recs if r['hits'][lvl])}/4" for lvl in "ABCD"}
        summary[aname] = {
            "prompt_tokens": recs[0]["n_prompt_tokens"],
            "accuracy_by_box": by_lvl,
            "total_hits": f"{sum(sum(1 for v in r['hits'].values() if v) for r in recs)}/16",
            "mean_regret": round(float(np.mean(regs)), 5),
            "mean_wgap": round(float(np.mean(wgs)), 5),
            "sample_text": recs[0]["text"][:100],
        }
        print(
            f"  [SCORE] {aname:22s}: ptok={recs[0]['n_prompt_tokens']:4d} | hits={summary[aname]['total_hits']:5s} "
            f"{by_lvl} | regret={summary[aname]['mean_regret']:.5f} | wgap={summary[aname]['mean_wgap']:.5f}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite146b_vlm_vision_tower_forensics_m5max",
        "model": MODEL_ID,
        "hardware": "Apple M5 Max (MLX-VLM, local $0/hr)",
        "vision_tower_quant_params": n_vt_quant_params,
        "elapsed_s": round(time.time() - t0, 1),
        "arms": summary,
    }
    args.out.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved Suite 146B -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
