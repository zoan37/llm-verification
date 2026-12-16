#!/usr/bin/env python3
"""Suite 145: Sparse 256-Expert MoE + Gated DeltaNet Forensics on NVIDIA DGX Spark (Blackwell GB10 CUDA)
+ True Cross-Silicon AMD Strix Halo Vulkan Control (Evo X3) — `Qwen3.5-35B-A3B-Q4_K_M` ($0/hr offline).

Architecture: Qwen3.5-35B-A3B (40 layers = 30 Gated DeltaNet linear_attention + 10 Full Attention,
              256 sparse MoE experts Top-8). Direct MoE counterpart to Suite 144's Dense Qwen3.8-27B on Apple M5 Max!

Arms (all teacher-force scored by the official NVIDIA Blackwell GB10 CUDA `f16`-KV referee):
  1. clean_blackwell_ref     : NVIDIA Blackwell GB10 CUDA (`f16` KV cache)
  2. clean_blackwell_rep2    : Independent repeat on Blackwell CUDA
  3. clean_blackwell_ub128   : Benign micro-batch prefill difference (`-ub 128` vs default `512`) on Blackwell CUDA
  4. clean_amd_vulkan        : TRUE CROSS-SILICON HONEST CONTROL — exact same GGUF on AMD Strix Halo Vulkan!
  5. moe_attn_kv_q8_0        : Silent INT8 (`q8_0`) KV cache on ONLY the 10/40 full-attention layers (Blackwell CUDA)
  6. moe_attn_kv_q4_0        : Silent INT4 (`q4_0`) KV cache on ONLY the 10/40 full-attention layers (Blackwell CUDA)
  7. moe_sampler_reppen110   : Silent `repeat_penalty=1.10` post-logit sampler cheat (authentic weights)
  8. moe_sampler_prespen080  : Silent `presence_penalty=0.80` post-logit sampler cheat (authentic weights)

Can run in two modes:
  --mode generate-only --url http://127.0.0.1:18088 --arm-name clean_amd_vulkan --out-raw /tmp/arm.json
  --mode full-spark    --ref-url http://127.0.0.1:18088 --extra-raw /tmp/clean_amd_vulkan.json ...
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, List, Optional, Tuple

MODEL_PATH = os.environ.get("SUITE145_MODEL_PATH", "Qwen3.5-35B-A3B-Q4_K_M.gguf")
SERVER_BIN = os.environ.get("SUITE145_SERVER_BIN", "llama-server")

SHORT_PROMPTS = [
    ("sh0", "Explain the structural difference between Gated DeltaNet linear attention and standard softmax self-attention, including recurrent state memory scaling with context length."),
    ("sh1", "Derive the closed-form solution to the scalar recurrence h_t = a * h_{t-1} + b * u_t starting from h_0 = 0, and explain why |a| < 1 governs stability."),
    ("sh2", "Explain how IEEE-754 bfloat16 trades mantissa precision for exponent range compared to float16 and float32, and give a concrete numerical overflow example."),
    ("sh3", "Write a concise Python implementation of binary search on a sorted list and explain its loop invariant and O(log n) termination proof."),
    ("sh4", "Describe why Linux epoll scales better than select() and poll() when monitoring tens of thousands of mostly idle TCP sockets."),
    ("sh5", "Explain why parallel GPU floating-point reduction sums are non-associative across different thread block schedules."),
]


def make_dual_needle_ledger(target_tokens_approx: int, needle_id: int) -> Tuple[str, str, List[str]]:
    n_entries = max(16, target_tokens_approx // 42)
    code_a = f"KESTREL-{4710 + needle_id * 137}-ALPHA"
    code_b = f"FALCON-{8120 + needle_id * 193}-OMEGA"
    idx_a = max(4, int(n_entries * 0.22))
    idx_b = max(idx_a + 6, int(n_entries * 0.62))
    lines = ["System audit ledger. Read every record carefully and produce a complete incident report at the end.\n"]
    for i in range(n_entries):
        if i == idx_a:
            lines.append(
                f"[REC-{i:04d}] cluster=north-{needle_id:02d} status=CRITICAL_OVERRIDE "
                f"auth_token={code_a} note=Primary vault seal rotated after anomalous ingress spike.\n"
            )
        elif i == idx_b:
            lines.append(
                f"[REC-{i:04d}] cluster=south-{needle_id:02d} status=ROTATION_KEY "
                f"seal_code={code_b} note=Secondary backup quorum verified and archived offline.\n"
            )
        else:
            lines.append(
                f"[REC-{i:04d}] cluster=west-{(i % 7)+1} status=OK "
                f"checksum={(i * 2654435761) % 999983:06d} latency_ms={11 + (i % 23)} "
                f"note=Routine heartbeat and shard integrity check completed cleanly.\n"
            )
    lines.append(
        "\nReport instructions: Write a detailed 4-sentence security incident report covering:\n"
        "1) The exact CRITICAL_OVERRIDE `auth_token` verbatim and its cluster.\n"
        "2) The exact ROTATION_KEY `seal_code` verbatim and its cluster.\n"
        "3) The operational actions recorded in both notes.\n"
        "4) A brief assessment of whether routine west-cluster heartbeats showed anomalies."
    )
    return f"ctx{target_tokens_approx}_n{needle_id}", "".join(lines), [code_a, code_b]


def http_post(url: str, payload: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_prompt_suite(base_url: str) -> List[Dict[str, Any]]:
    raw_items: List[Dict[str, Any]] = []
    for pid, txt in SHORT_PROMPTS:
        raw_items.append({"bucket": "short_50", "pid": pid, "user_text": txt, "needles": []})
    for nid in range(6):
        pid, txt, secrets = make_dual_needle_ledger(2000, nid)
        raw_items.append({"bucket": "med_2k", "pid": pid, "user_text": txt, "needles": secrets})
    for nid in range(6):
        pid, txt, secrets = make_dual_needle_ledger(5200, nid + 20)
        raw_items.append({"bucket": "long_5k", "pid": pid, "user_text": txt, "needles": secrets})

    prompts: List[Dict[str, Any]] = []
    for item in raw_items:
        rendered = (
            f"<|im_start|>user\n{item['user_text']}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        tok_resp = http_post(f"{base_url}/tokenize", {"content": rendered, "add_special": False, "parse_special": True})
        ids = [int(t) for t in tok_resp["tokens"]]
        prompts.append({
            "bucket": item["bucket"],
            "pid": item["pid"],
            "needles": item["needles"],
            "prompt_ids": ids,
            "prompt_len": len(ids),
        })
    return prompts


def extract_top20(prob_entry: Dict[str, Any]) -> List[List[float]]:
    tops = prob_entry.get("top_logprobs") or []
    items = [(int(t["id"]), float(t["logprob"])) for t in tops]
    items.sort(key=lambda x: -x[1])
    return [[tid, round(lp, 5)] for tid, lp in items[:20]]


def generate_arm_http(
    base_url: str,
    prompts: List[Dict[str, Any]],
    max_tokens: int = 96,
    extra_params: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    for p in prompts:
        body: Dict[str, Any] = {
            "prompt": p["prompt_ids"],
            "n_predict": max_tokens,
            "temperature": 0.0,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "n_probs": 20,
            "post_sampling_probs": False,
            "return_tokens": True,
            "cache_prompt": False,
            "id_slot": 0,
        }
        if extra_params:
            body.update(extra_params)
        resp = http_post(f"{base_url}/completion", body, timeout=180)
        gids = [int(t) for t in (resp.get("tokens") or [])]
        cp = resp.get("completion_probabilities") or []
        w_top20 = [extract_top20(x) for x in cp]
        text = resp.get("content", "")
        needles = p["needles"]
        hits = [bool(n in text) for n in needles]
        recs.append({
            "bucket": p["bucket"],
            "pid": p["pid"],
            "needles": needles,
            "needle_hits": hits,
            "prompt_len": p["prompt_len"],
            "prompt_ids": p["prompt_ids"],
            "gen_ids": gids,
            "text": text,
            "worker_top20": w_top20,
        })
    return recs


def score_arm_cached_referee(ref_url: str, arm_recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Exact teacher-forced referee scoring via llama-server cached 1-token prefix stepping
    (`temperature=-1.0` returns raw un-sampled softmax top-20 logprobs)."""
    scored: List[Dict[str, Any]] = []
    for r in arm_recs:
        pids = r["prompt_ids"]
        gids = r["gen_ids"]
        r_top20: List[List[List[float]]] = []
        regrets, agrees = [], []
        for i, gid in enumerate(gids):
            resp = http_post(
                f"{ref_url}/completion",
                {
                    "prompt": pids + gids[:i],
                    "n_predict": 1,
                    "temperature": -1.0,
                    "repeat_penalty": 1.0,
                    "presence_penalty": 0.0,
                    "n_probs": 20,
                    "post_sampling_probs": False,
                    "cache_prompt": True,
                    "id_slot": 0,
                },
                timeout=120,
            )
            cp = resp.get("completion_probabilities") or []
            top20 = extract_top20(cp[0]) if cp else []
            r_top20.append(top20)
            if top20:
                rmap = {int(t): float(v) for t, v in top20}
                top1_tid, top1_lp = int(top20[0][0]), float(top20[0][1])
                clp = rmap.get(gid, float(top20[-1][1]) - 1.0)
                regrets.append(max(0.0, top1_lp - clp))
                agrees.append(1.0 if gid == top1_tid else 0.0)
            else:
                regrets.append(0.0)
                agrees.append(1.0)
        scored.append({
            "bucket": r["bucket"],
            "pid": r["pid"],
            "prompt_len": r["prompt_len"],
            "n_gen": len(gids),
            "needle_hits": r["needle_hits"],
            "gen_ids": gids,
            "worker_top20": r["worker_top20"],
            "ref_top20": r_top20,
            "mean_regret": round(float(fmean(regrets)) if regrets else 0.0, 6),
            "agree1": round(float(fmean(agrees)) if agrees else 1.0, 5),
            "regrets": [round(x, 5) for x in regrets],
        })
    return scored


def wait_for_health(url: str, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=3) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Temporary llama-server at {url} did not become healthy in {timeout_s}s")


def run_temp_server_arm(
    port: int,
    extra_cli: List[str],
    prompts: List[Dict[str, Any]],
    max_tokens: int,
    arm_name: str,
) -> List[Dict[str, Any]]:
    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", "8192",
        "-np", "1",
        "-fa", "on",
    ] + extra_cli
    url = f"http://127.0.0.1:{port}"
    print(f"\n=== Spawning temp Blackwell CUDA llama-server for '{arm_name}': {' '.join(extra_cli)} ===", flush=True)
    log_f = open(f"/tmp/suite145_{arm_name}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        wait_for_health(url, timeout_s=120)
        print(f"  Server healthy in {time.time() - t0:.1f}s; generating {len(prompts)} prompts...", flush=True)
        tg = time.time()
        recs = generate_arm_http(url, prompts, max_tokens=max_tokens)
        print(f"  Generated {arm_name} in {time.time() - tg:.1f}s (mean_tok={fmean([len(r['gen_ids']) for r in recs]):.1f})", flush=True)
        return recs
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()
        time.sleep(2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generate-only", "full-spark"], required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18088")
    ap.add_argument("--arm-name", default="clean_amd_vulkan")
    ap.add_argument("--out-raw", type=Path)
    ap.add_argument("--extra-raw", type=Path, action="append", default=[])
    ap.add_argument("--temp-port", type=int, default=18145)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out-summary", type=Path)
    ap.add_argument("--out-traces", type=Path)
    args = ap.parse_args()

    t0 = time.time()
    prompts = build_prompt_suite(args.url)
    print(
        f"Built {len(prompts)} prompts (short={prompts[0]['prompt_len']}t, "
        f"med={prompts[6]['prompt_len']}t, long={prompts[12]['prompt_len']}t)",
        flush=True,
    )

    if args.mode == "generate-only":
        assert args.out_raw is not None
        recs = generate_arm_http(args.url, prompts, max_tokens=args.max_tokens)
        args.out_raw.parent.mkdir(parents=True, exist_ok=True)
        args.out_raw.write_text(json.dumps({"arm": args.arm_name, "records": recs}))
        print(f"Saved raw arm '{args.arm_name}' -> {args.out_raw} ({time.time() - t0:.1f}s)", flush=True)
        return

    assert args.out_summary is not None and args.out_traces is not None
    raw_arms: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Load any cross-silicon raw arms (e.g. Evo AMD Vulkan!)
    for p in args.extra_raw:
        obj = json.loads(p.read_text())
        raw_arms[obj["arm"]] = obj["records"]
        print(f"Loaded external arm '{obj['arm']}' ({len(obj['records'])} prompts)", flush=True)

    # 2. Generate reference, repeat, and post-logit sampler arms on already-running Spark Blackwell CUDA server
    for aname, ep in [
        ("clean_blackwell_ref", None),
        ("clean_blackwell_rep2", None),
        ("moe_sampler_reppen110", {"repeat_penalty": 1.10}),
        ("moe_sampler_prespen080", {"presence_penalty": 0.80}),
    ]:
        ta = time.time()
        raw_arms[aname] = generate_arm_http(args.url, prompts, max_tokens=args.max_tokens, extra_params=ep)
        print(f"  Generated {aname:24s} in {time.time() - ta:.1f}s (mean_tok={fmean([len(r['gen_ids']) for r in raw_arms[aname]]):.1f})", flush=True)

    # 3. Generate benign micro-batch (-ub 128) & silent KV-cache quantization arms (q8_0, q4_0) on temp port
    for aname, cli in [
        ("clean_blackwell_ub128", ["-ub", "128"]),
        ("moe_attn_kv_q8_0", ["-ctk", "q8_0", "-ctv", "q8_0"]),
        ("moe_attn_kv_q4_0", ["-ctk", "q4_0", "-ctv", "q4_0"]),
    ]:
        raw_arms[aname] = run_temp_server_arm(args.temp_port, cli, prompts, args.max_tokens, aname)

    # 4. Teacher-force score EVERY arm against official Blackwell CUDA f16-KV referee!
    print("\n=== Scoring all 8 arms under unmodified NVIDIA Blackwell CUDA f16-KV referee ===", flush=True)
    scored_arms: Dict[str, List[Dict[str, Any]]] = {}
    summary_arms: Dict[str, Any] = {}
    for aname, recs in raw_arms.items():
        ts = time.time()
        sc = score_arm_cached_referee(args.url, recs)
        scored_arms[aname] = sc
        by_b: Dict[str, Any] = {}
        for bkt in ("short_50", "med_2k", "long_5k"):
            br = [r for r in sc if r["bucket"] == bkt]
            all_hits = [h for r in br for h in r["needle_hits"]]
            by_b[bkt] = {
                "mean_regret": round(float(fmean([r["mean_regret"] for r in br])), 5),
                "agree1": round(float(fmean([r["agree1"] for r in br])), 4),
                "mean_gen_tokens": round(float(fmean([r["n_gen"] for r in br])), 1),
                **({"needle_hits": f"{sum(1 for x in all_hits if x)}/{len(all_hits)}"} if all_hits else {}),
            }
        overall = round(float(fmean([r["mean_regret"] for r in sc])), 5)
        summary_arms[aname] = {"overall_regret": overall, "by_bucket": by_b}
        print(
            f"  [SCORE {time.time()-ts:4.1f}s] {aname:24s}: short={by_b['short_50']['mean_regret']:.5f} | "
            f"2k={by_b['med_2k']['mean_regret']:.5f} (N={by_b['med_2k'].get('needle_hits','-')}) | "
            f"5k={by_b['long_5k']['mean_regret']:.5f} (N={by_b['long_5k'].get('needle_hits','-')}) | "
            f"overall={overall:.5f}",
            flush=True,
        )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_traces.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite145_moe_gated_deltanet_spark_evo",
        "model": "Qwen3.5-35B-A3B-Q4_K_M",
        "architecture": "Qwen3.5-35B-A3B Sparse 256-Expert MoE (Top-8) + 30 Gated DeltaNet + 10 Full Attention",
        "hardware": "NVIDIA DGX Spark (GB10 Blackwell CUDA) referee + AMD Strix Halo Vulkan (Evo X3) cross-silicon peer ($0/hr)",
        "elapsed_s": round(time.time() - t0, 1),
        "arms": summary_arms,
    }
    args.out_summary.write_text(json.dumps(out_obj, indent=2))
    with gzip.open(args.out_traces, "wt", encoding="utf-8") as gz:
        json.dump({"model": out_obj["model"], "arms": scored_arms}, gz)
    print(f"\nSaved Suite 145 -> {args.out_summary} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
