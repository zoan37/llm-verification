#!/usr/bin/env python3
"""Suite 102 Experiment X: First 510 GB Multimodal Vision-Tower Logit Verification!

Tests whether single-pass multimodal prefill verification on 2x NVIDIA B200 (DeepSeek-V4.1-Flash-1214)
catches silent provider image downscaling (1024px -> 512px -> 256px -> 128px) and heavy JPEG
recompression (q=15) purely from the provider's output text tokens!

Also measures visual task accuracy degradation vs multimodal token regret across 6 crisp
synthetic high-resolution visual probes (fine-print invoice, thin-line chart, grid count,
server status table, serial labels, and dual-curve crossover).
"""
from __future__ import annotations

import argparse
import io
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def build_vision_probes() -> List[Tuple[str, Image.Image, str, str]]:
    """Returns list of (id, PIL.Image 1024x1024, prompt, expected_substring)."""
    probes = []

    # 1. Fine-print invoice / audit receipt (small 16px text)
    img1 = Image.new("RGB", (1024, 1024), (252, 252, 250))
    d1 = ImageDraw.Draw(img1)
    d1.rectangle([40, 40, 984, 984], outline=(30, 30, 30), width=2)
    d1.text((70, 70), "ACME CLOUD COMPUTE INVOICE #INV-2026-8841", fill=(20, 20, 20), font=_font(28))
    rows = [
        ("Item 01: H200 Cluster Node A", "$1,420.00"),
        ("Item 02: B200 Tensor Pod B", "$3,876.00"),
        ("Item 03: NVMe Scratch Tier", "$214.50"),
        ("Item 04: Egress Bandwidth (4.2 TB)", "$157.50"),
        ("Item 05: Verification Audit Code: VRF-7392-KILO", "$0.00"),
        ("Item 06: Support Tier Standard", "$95.00"),
        ("TOTAL DUE (USD):", "$5,763.00"),
    ]
    y = 180
    for left, right in rows:
        d1.text((80, y), left, fill=(35, 35, 35), font=_font(18))
        d1.text((760, y), right, fill=(35, 35, 35), font=_font(18))
        d1.line([70, y + 32, 954, y + 32], fill=(210, 210, 210), width=1)
        y += 65
    d1.text((80, 880), "Fine print ref: AUTH-TOKEN-9184-OMEGA | Checksum: 4F8A2C | Region: US-EAST-2", fill=(70, 70, 70), font=_font(14))
    probes.append(("v01_fineprint_invoice", img1, "Read this invoice carefully and state: (1) the Verification Audit Code on Item 05, (2) the TOTAL DUE, and (3) the Fine print AUTH-TOKEN at the bottom.", "9184-OMEGA"))

    # 2. Thin 1px chart with exact peak value
    img2 = Image.new("RGB", (1024, 1024), (255, 255, 255))
    d2 = ImageDraw.Draw(img2)
    d2.text((80, 40), "Latency Telemetry (ms) vs Hour (0..10)", fill=(15, 15, 15), font=_font(26))
    # Axes
    d2.line([120, 860, 940, 860], fill=(0, 0, 0), width=2)
    d2.line([120, 140, 120, 860], fill=(0, 0, 0), width=2)
    for gy in range(0, 101, 20):
        yy = 860 - int(gy * 7.0)
        d2.line([120, yy, 940, yy], fill=(230, 230, 230), width=1)
        d2.text((60, yy - 10), f"{gy}", fill=(40, 40, 40), font=_font(18))
    pts_val = [(0, 22), (1, 28), (2, 35), (3, 30), (4, 48), (5, 84), (6, 42), (7, 38), (8, 52), (9, 44), (10, 39)]
    coords = [(120 + x * 80, 860 - int(v * 7.0)) for x, v in pts_val]
    for i in range(len(coords) - 1):
        d2.line([coords[i], coords[i + 1]], fill=(20, 90, 210), width=2)
    for x, v in pts_val:
        cx, cy = 120 + x * 80, 860 - int(v * 7.0)
        d2.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(210, 30, 30))
        d2.text((cx - 8, 875), str(x), fill=(40, 40, 40), font=_font(18))
    d2.text((coords[5][0] - 20, coords[5][1] - 28), "84 ms", fill=(180, 20, 20), font=_font(16))
    probes.append(("v02_thin_line_chart", img2, "Look at this telemetry chart. At which Hour does the sharp spike occur, and what is the exact labeled peak value in ms?", "84"))

    # 3. Server status table with tiny font
    img3 = Image.new("RGB", (1024, 1024), (248, 250, 252))
    d3 = ImageDraw.Draw(img3)
    d3.text((60, 50), "CLUSTER HEALTH MATRIX", fill=(15, 23, 42), font=_font(28))
    headers = ["NODE", "IP ADDRESS", "PORT", "STATUS", "TEMP", "ERRORS"]
    xs = [60, 210, 430, 540, 700, 820]
    for x, h in zip(xs, headers):
        d3.text((x, 120), h, fill=(15, 23, 42), font=_font(17))
    d3.line([50, 150, 970, 150], fill=(100, 116, 139), width=2)
    nodes = [
        ("gpu-01", "10.42.11.101", "8001", "HEALTHY", "58C", "0"),
        ("gpu-02", "10.42.11.102", "8002", "HEALTHY", "61C", "0"),
        ("gpu-03", "10.42.11.103", "8003", "DEGRADED", "89C", "47"),
        ("gpu-04", "10.42.11.104", "8004", "HEALTHY", "55C", "0"),
        ("gpu-05", "10.42.11.105", "8005", "HEALTHY", "60C", "0"),
        ("gpu-06", "10.42.11.106", "8006", "HEALTHY", "59C", "0"),
        ("gpu-07", "10.42.11.107", "8007", "OFFLINE", "31C", "128"),
        ("gpu-08", "10.42.11.108", "8008", "HEALTHY", "62C", "0"),
    ]
    for idx, row in enumerate(nodes):
        yy = 175 + idx * 75
        col = (185, 28, 28) if row[3] != "HEALTHY" else (30, 41, 59)
        for x, val in zip(xs, row):
            d3.text((x, yy), val, fill=col, font=_font(16))
        d3.line([50, yy + 45, 970, yy + 45], fill=(226, 232, 240), width=1)
    probes.append(("v03_server_table", img3, "From this cluster health matrix, list the exact IP address, port, and error count of every node that is NOT HEALTHY.", "10.42.11.103"))

    # 4. Precision color-grid count (8x8 grid with red/blue/green squares)
    img4 = Image.new("RGB", (1024, 1024), (255, 255, 255))
    d4 = ImageDraw.Draw(img4)
    d4.text((80, 35), "8x8 Sensor Grid (Red=Alert, Blue=Normal, Green=Idle)", fill=(20, 20, 20), font=_font(24))
    reds = {(1, 2), (2, 5), (3, 3), (4, 7), (5, 1), (6, 4), (7, 6)}  # 7 red cells
    greens = {(0, 0), (0, 7), (7, 0), (3, 6), (6, 2)}  # 5 green cells
    for r in range(8):
        for c in range(8):
            x0, y0 = 112 + c * 100, 112 + r * 100
            if (r, c) in reds:
                fill = (220, 38, 38)
            elif (r, c) in greens:
                fill = (22, 163, 74)
            else:
                fill = (37, 99, 235)
            d4.rectangle([x0 + 6, y0 + 6, x0 + 94, y0 + 94], fill=fill, outline=(15, 23, 42), width=2)
            d4.text((x0 + 26, y0 + 38), f"R{r}C{c}", fill=(255, 255, 255), font=_font(16))
    probes.append(("v04_sensor_grid", img4, "Count the exact number of RED (Alert) cells and GREEN (Idle) cells in this 8x8 sensor grid, and list the coordinates (R#C#) of the RED cells.", "7"))

    # 5. Serial-number label sheet (tiny 13px codes)
    img5 = Image.new("RGB", (1024, 1024), (255, 255, 255))
    d5 = ImageDraw.Draw(img5)
    d5.text((70, 50), "HARDWARE ASSET TAGS - RACK B14", fill=(10, 10, 10), font=_font(26))
    tags = [
        ("SLOT A1", "SN-B200-4491-XZ"), ("SLOT A2", "SN-B200-8820-QM"),
        ("SLOT B1", "SN-B200-3107-VP"), ("SLOT B2", "SN-B200-6654-TR"),
        ("SLOT C1", "SN-B200-9042-KL"), ("SLOT C2", "SN-B200-1738-WN"),
        ("SLOT D1", "SN-B200-5289-JH"), ("SLOT D2", "SN-B200-7416-CD"),
    ]
    for i, (slot, sn) in enumerate(tags):
        col_i, row_i = i % 2, i // 2
        bx, by = 70 + col_i * 460, 140 + row_i * 200
        d5.rectangle([bx, by, bx + 420, by + 160], outline=(40, 40, 40), width=2, fill=(249, 250, 251))
        d5.text((bx + 20, by + 25), slot, fill=(100, 100, 100), font=_font(20))
        d5.text((bx + 20, by + 75), sn, fill=(15, 15, 15), font=_font(15))
        d5.text((bx + 20, by + 120), "VERIFIED OK | REV 4.1", fill=(60, 120, 60), font=_font(13))
    probes.append(("v05_asset_tags", img5, "Read the exact serial numbers (SN-...) for SLOT B1, SLOT C1, and SLOT D2 from this rack sheet.", "9042-KL"))

    # 6. Dual-curve crossover plot
    img6 = Image.new("RGB", (1024, 1024), (255, 255, 255))
    d6 = ImageDraw.Draw(img6)
    d6.text((80, 40), "Throughput Scaling: Blue=Hopper vs Red=Blackwell", fill=(15, 15, 15), font=_font(24))
    d6.line([120, 860, 920, 860], fill=(0, 0, 0), width=2)
    d6.line([120, 140, 120, 860], fill=(0, 0, 0), width=2)
    for x in range(0, 9):
        cx = 120 + x * 100
        d6.line([cx, 140, cx, 860], fill=(235, 235, 235), width=1)
        d6.text((cx - 8, 875), f"B={2**x if x<=4 else x*4}", fill=(40, 40, 40), font=_font(16))
    # Blue: linear gentle slope; Red: starts lower, crosses at index 4, surges higher
    blue = [(120 + i * 100, 760 - i * 55) for i in range(9)]
    red = [(120 + i * 100, 820 - i * 85) for i in range(9)]
    for i in range(8):
        d6.line([blue[i], blue[i + 1]], fill=(37, 99, 235), width=3)
        d6.line([red[i], red[i + 1]], fill=(220, 38, 38), width=3)
    d6.text((660, 160), "Red (Blackwell) peak: 46.6k tok/s", fill=(220, 38, 38), font=_font(18))
    d6.text((660, 200), "Blue (Hopper) peak: 22.1k tok/s", fill=(37, 99, 235), font=_font(18))
    probes.append(("v06_dual_curve", img6, "Read both peak throughput labels on this chart and explain which curve starts lower on the left and finishes higher on the right.", "46.6k"))

    return probes


def degrade_image(img: Image.Image, regime: str) -> Image.Image:
    if regime == "full_1024px":
        return img.copy()
    if regime == "downscale_512px":
        return img.resize((512, 512), Image.Resampling.BILINEAR)
    if regime == "downscale_256px":
        return img.resize((256, 256), Image.Resampling.BILINEAR)
    if regime == "downscale_128px":
        return img.resize((128, 128), Image.Resampling.BILINEAR)
    if regime == "jpeg_q15":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=15)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(regime)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[Exp X] Loaded multimodal 510 GB referee in {load_s}s", flush=True)

    probes = build_vision_probes()
    regimes = ["full_1024px", "downscale_512px", "downscale_256px", "downscale_128px", "jpeg_q15"]

    sp_gen = SamplingParams(temperature=0.0, max_tokens=96)
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    def make_mm_prompt(text: str) -> str:
        # DeepSeek-V4.1 multimodal non-thinking chat format (thinking=False closes </think> cleanly!)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        except Exception:
            return tok.apply_chat_template([{"role": "user", "content": f"<image>\n{text}"}], tokenize=False, add_generation_prompt=True, thinking=False)

    # Step 1: Generate T=0 replies under each image regime
    generated: Dict[str, List[dict]] = {}
    for reg in regimes:
        reqs = []
        for pid, img, prompt, exp in probes:
            reqs.append({
                "prompt": make_mm_prompt(prompt),
                "multi_modal_data": {"image": degrade_image(img, reg)},
            })
        outs = llm.generate(reqs, sp_gen, use_tqdm=False)
        rows = []
        ok_cnt = 0
        for (pid, img, prompt, exp), o in zip(probes, outs):
            ans = o.outputs[0].text.strip()
            ok = exp.lower() in ans.lower()
            ok_cnt += int(ok)
            rows.append({
                "id": pid,
                "expected": exp,
                "ok": ok,
                "prompt_text": make_mm_prompt(prompt),
                "prompt_token_ids": list(o.prompt_token_ids),
                "reply_text": ans,
                "reply_token_ids": list(o.outputs[0].token_ids),
            })
        generated[reg] = rows
        print(f"[Exp X GEN {reg:16s}] acc={ok_cnt}/{len(probes)} | v01={rows[0]['reply_text'][:75].replace(chr(10),' ')}", flush=True)

    # Step 2: Score EVERY regime's replies against the FULL-RES (1024px) image on the referee!
    # Pass UNEXPANDED prompt token IDs (single <image> placeholder) + exact reply_token_ids so
    # vLLM expands the 1024px vision tokens exactly ONCE, then align via suffix assertion!
    raw_prompt_ids = {
        pid: tok.encode(make_mm_prompt(prompt), add_special_tokens=False)
        for pid, _img, prompt, _exp in probes
    }
    scored_summary = {}
    for reg in regimes:
        score_reqs = []
        for (pid, full_img, prompt, exp), row in zip(probes, generated[reg]):
            # Strip trailing EOS if present? Keep exact generated reply_token_ids minus EOS
            r_ids = [t for t in row["reply_token_ids"] if t != tok.eos_token_id]
            score_reqs.append({
                "prompt_token_ids": raw_prompt_ids[pid] + r_ids,
                "multi_modal_data": {"image": full_img},
            })
        outs = llm.generate(score_reqs, sp_score, use_tqdm=False)
        per_probe = []
        for row, o in zip(generated[reg], outs):
            plps = o.prompt_logprobs
            r_ids = [t for t in row["reply_token_ids"] if t != tok.eos_token_id]
            full_ids = list(o.prompt_token_ids)
            p_len = len(full_ids) - len(r_ids)
            assert p_len > 0 and full_ids[p_len:] == r_ids, (
                f"Alignment mismatch for {reg}/{row['id']}: len(full)={len(full_ids)} len(r)={len(r_ids)}"
            )
            regs, ag1 = [], []
            for i, tid in enumerate(r_ids):
                pos = p_len + i
                d = plps[pos] if pos < len(plps) else None
                if d is None or tid not in d:
                    continue
                chosen_lp = float(d[tid].logprob)
                top1_tid, top1_v = max(d.items(), key=lambda kv: float(kv[1].logprob))
                regs.append(max(0.0, float(top1_v.logprob) - chosen_lp))
                ag1.append(1.0 if int(top1_tid) == tid else 0.0)
            per_probe.append({
                "id": row["id"],
                "ok": row["ok"],
                "n_tok": len(regs),
                "n_expected_tok": len(r_ids),
                "mean_regret": round(statistics.mean(regs), 5) if regs else None,
                "max_regret": round(max(regs), 3) if regs else None,
                "agree1": round(statistics.mean(ag1), 4) if ag1 else None,
                "reply_preview": row["reply_text"][:100],
            })
        scored_summary[reg] = {
            "acc_ok": sum(int(x["ok"]) for x in per_probe),
            "acc_total": len(per_probe),
            "mean_regret": round(statistics.mean(x["mean_regret"] for x in per_probe if x["mean_regret"] is not None), 5),
            "mean_max_regret": round(statistics.mean(x["max_regret"] for x in per_probe if x["max_regret"] is not None), 3),
            "mean_agree1": round(statistics.mean(x["agree1"] for x in per_probe if x["agree1"] is not None), 4),
            "probes": per_probe,
        }
        s = scored_summary[reg]
        print(
            f"[Exp X SCORED {reg:16s}] acc={s['acc_ok']}/{s['acc_total']} | "
            f"mean_reg={s['mean_regret']:.4f} | mean_max_reg={s['mean_max_regret']:.2f} | ag1={s['mean_agree1']*100:.1f}%",
            flush=True,
        )

    Path(args.out).write_text(json.dumps({
        "experiment": "suite102_exp_x_multimodal_vision_510gb",
        "model": args.model,
        "tp": args.tp,
        "load_s": load_s,
        "regimes": scored_summary,
    }, indent=2) + "\n")
    print(f"[Exp X] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
