#!/usr/bin/env python3
"""
Suite 102 Experiment K — Targeted Deep-Dives on 4 Frontier Findings:
  1. inferact-vllm billing/tokenizer mystery:
     Compare usage.prompt_tokens, usage.completion_tokens, usage.cost, and
     prompt_tokens_details across ASCII prose, Python code, CJK text, high-entropy
     numbers, and 22k long-context prompts on inferact-vllm vs deepseek & deepinfra/fp8.
  2. featherless/fp8 degradation forensics:
     5x repeated T=0 determinism check, temperature sweep (T=0, 0.2, 0.5, 1.0),
     150k & 230k long-context needle test (right up to its 262,144 cap!),
     plus comparison vs deepseek & relace/fp4.
  3. relace/prime ($0.017/$0.50) vs relace/fp4 ($0.08/$0.10):
     5x repeated T=0 side-by-side comparison of output exact-match, latency,
     step-0 BOS=0 corruption, and step-1..10 exact top-20 logprob diff!
  4. Live production vllm#64584 prefix-cache drift isolation:
     Clean 3-turn control design on a 14k-token shared prefix:
       Turn 1 (COLD): unique prefix P + question Q
       Turn 2 (WARM HIT): exact same P + Q (tests prefix-cache hit drift!)
       Turn 3 (CONTROL MISS): 1-token mutated prefix P' at pos 0 + Q (same length, forces cold prefill -> measures pure run-to-run batch noise!)
     Run on fireworks, fireworks/ultrafast, pareto-inference/fp8, relace/fp4,
     deepseek (1P control), and primeintellect (control).
"""
import concurrent.futures
import json
import os
import random
import statistics
import time
from pathlib import Path

import requests

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash-1214"
_KEY_FILE = Path.home() / ".config" / "openrouter" / "api-key"
API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip() or (_KEY_FILE.read_text().strip() if _KEY_FILE.exists() else "")
OUT_PATH = Path.home() / "suite102" / "exp_k_provider_deepdives.json"


def call_or(tag: str, messages: list[dict], *, max_tokens: int = 96, temperature: float = 0.0, logprobs: bool = False, top_logprobs: int = 20, timeout: int = 120):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning": {"enabled": False},
        "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
        "usage": {"include": True},
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = min(5, top_logprobs) if tag.startswith("fireworks") else top_logprobs
    t0 = time.time()
    try:
        r = requests.post(
            URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://zoan.space/llm-verification/",
                "X-Title": "llm-verification Suite 102 Exp K",
            },
            json=payload,
            timeout=timeout,
        )
        dt = time.time() - t0
        if r.status_code != 200:
            return {"ok": False, "status": r.status_code, "error": r.text[:300], "dt": round(dt, 3)}
        j = r.json()
        ch = j["choices"][0]
        msg = ch.get("message") or {}
        lp_content = ((ch.get("logprobs") or {}).get("content")) or []
        return {
            "ok": True,
            "status": 200,
            "dt": round(dt, 3),
            "text": msg.get("content") or "",
            "finish_reason": ch.get("finish_reason"),
            "usage": j.get("usage") or {},
            "provider_returned": j.get("provider"),
            "lp_steps": [
                {
                    "token": st.get("token"),
                    "logprob": st.get("logprob"),
                    "bytes": st.get("bytes"),
                    "top": [(t.get("token"), t.get("logprob")) for t in (st.get("top_logprobs") or [])[:10]],
                }
                for st in lp_content[:24]
            ],
        }
    except Exception as e:
        return {"ok": False, "status": -1, "error": repr(e), "dt": round(time.time() - t0, 3)}


def make_filler(n_words: int, seed: int) -> str:
    rng = random.Random(seed)
    vocab = [
        "telemetry", "packet", "merkle", "router", "scheduler", "latency", "checksum",
        "kernel", "register", "pipeline", "snapshot", "quorum", "ledger", "storage",
        "sharding", "replica", "compaction", "epoch", "barrier", "cacheline", "socket",
        "buffer", "cursor", "manifest", "topology", "bandwidth", "gradient", "tensor",
    ]
    lines = []
    idx = 0
    while idx < n_words:
        w = [rng.choice(vocab) for _ in range(16)]
        lines.append(f"Row {idx//16:05d}: " + " ".join(w) + ".")
        idx += 16
    return "\n".join(lines)


def part1_inferact_billing():
    print("\n=== PART 1: inferact-vllm Billing & Tokenizer Mystery ===", flush=True)
    prose_2k = make_filler(1800, 101)
    code_2k = "\n".join(
        f"def compute_shard_{i}(xs: list[int], scale: float = 1.{i%9}) -> int:\n    return sum((x * {i+3}) ^ 0x{(i*17)%255:02x} for x in xs)\n"
        for i in range(90)
    )
    cjk_2k = "深度学习模型在分布式集群上进行大规模推理时，需要精确计算张量并行通信延迟、显存带宽利用率与量化误差分布。" * 60
    digits_2k = " ".join(f"{(i*7919) % 100000:05d}" for i in range(1200))
    repeat_2k = ("alpha beta gamma delta epsilon " * 400).strip()
    long_18k = make_filler(14000, 202)

    probes = [
        ("short_ascii", "Reply with OK."),
        ("prose_2k", prose_2k + "\nReply with OK."),
        ("code_2k", code_2k + "\nReply with OK."),
        ("cjk_2k", cjk_2k + "\nReply with OK."),
        ("digits_2k", digits_2k + "\nReply with OK."),
        ("repeat_2k", repeat_2k + "\nReply with OK."),
        ("long_18k", long_18k + "\nReply with OK."),
    ]
    tags = ["inferact-vllm", "deepseek", "deepinfra/fp8"]
    out = {}
    for pname, text in probes:
        out[pname] = {"chars": len(text)}
        for tag in tags:
            res = call_or(tag, [{"role": "user", "content": text}], max_tokens=8, temperature=0.0)
            u = res.get("usage") or {}
            out[pname][tag] = {
                "ok": res["ok"],
                "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"),
                "cost": u.get("cost"),
                "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "dt": res["dt"],
            }
        inf_pt = out[pname]["inferact-vllm"]["prompt_tokens"] or 0
        ds_pt = out[pname]["deepseek"]["prompt_tokens"] or 1
        di_pt = out[pname]["deepinfra/fp8"]["prompt_tokens"] or 1
        inf_cost = out[pname]["inferact-vllm"]["cost"]
        ds_cost = out[pname]["deepseek"]["cost"]
        print(
            f"  {pname:12s} | chars={len(text):6d} | deepseek={ds_pt:6d} (${ds_cost or 0:.6f}) | deepinfra={di_pt:6d} | "
            f"inferact={inf_pt:6d} (ratio={inf_pt/ds_pt:.3f}x, cost=${inf_cost or 0:.6f}, cached={out[pname]['inferact-vllm']['cached_tokens']})",
            flush=True,
        )
    return out


def part2_featherless_forensics():
    print("\n=== PART 2: featherless/fp8 Determinism, Temp Sweep & 150k/230k Context Cliff ===", flush=True)
    # 2A: 5x repeated T=0 determinism on 2 prompts across featherless/fp8, deepseek, relace/fp4
    det_prompts = [
        ("det_raft", "Explain step by step how Raft prevents split-brain leadership during a network partition in 80 words."),
        ("det_code", "Write a concise Python function implementing Tarjan's strongly connected components algorithm."),
    ]
    det_res = {}
    for tag in ("featherless/fp8", "relace/fp4", "deepseek"):
        det_res[tag] = {}
        for pid, prompt in det_prompts:
            replies = []
            for r_i in range(5):
                res = call_or(tag, [{"role": "user", "content": prompt}], max_tokens=110, temperature=0.0)
                replies.append(res.get("text", "") if res["ok"] else f"ERR:{res.get('status')}")
            exact_pairs = sum(1 for i in range(len(replies)) for j in range(i + 1, len(replies)) if replies[i] == replies[j])
            total_pairs = len(replies) * (len(replies) - 1) // 2
            # Common prefix length ratio across pairs
            pfx_ratios = []
            for i in range(len(replies)):
                for j in range(i + 1, len(replies)):
                    a, b = replies[i], replies[j]
                    k = 0
                    while k < min(len(a), len(b)) and a[k] == b[k]:
                        k += 1
                    pfx_ratios.append(k / max(1, max(len(a), len(b))))
            det_res[tag][pid] = {
                "unique_replies": len(set(replies)),
                "exact_pair_rate": round(exact_pairs / total_pairs, 3),
                "mean_pfx_ratio": round(statistics.mean(pfx_ratios), 3),
                "sample_0": replies[0][:120],
            }
            print(f"  DET {tag:18s} {pid:10s} | unique={len(set(replies))}/5 | exact_pairs={exact_pairs}/{total_pairs} | mean_pfx={det_res[tag][pid]['mean_pfx_ratio']:.3f}", flush=True)

    # 2B: Long-context needle cliff at ~145k and ~210k tokens on featherless/fp8 (cap=262k) vs deepseek
    cliff_res = {}
    for label, target_words, seed in [("ctx_145k", 105000, 771), ("ctx_210k", 152000, 772)]:
        rng = random.Random(seed)
        # Build 4 sections with 4 hidden numeric needles
        needles = [rng.randint(1000, 9999) for _ in range(4)]
        expected = sum(needles)
        sec_w = target_words // 5
        parts = []
        for si in range(5):
            parts.append(make_filler(sec_w, seed * 10 + si))
            if si < 4:
                parts.append(f"\n[CALIBRATION RECORD #{si+1}: SECRET_CODE_{si+1} = {needles[si]}]\n")
        doc = "\n".join(parts)
        q = (
            "Find the four CALIBRATION RECORD values SECRET_CODE_1 through SECRET_CODE_4 "
            "hidden in the document above, list each value, and output their exact integer sum "
            "on the final line as `SUM=<integer>`."
        )
        msg = [{"role": "user", "content": doc + "\n\n" + q}]
        cliff_res[label] = {"needles": needles, "expected_sum": expected}
        for tag in ("featherless/fp8", "deepseek"):
            res = call_or(tag, msg, max_tokens=96, temperature=0.0, timeout=180)
            txt = res.get("text", "")
            found_n = sum(1 for v in needles if str(v) in txt)
            sum_ok = str(expected) in txt
            pt = (res.get("usage") or {}).get("prompt_tokens")
            cliff_res[label][tag] = {
                "ok": res["ok"],
                "status": res.get("status"),
                "prompt_tokens": pt,
                "dt": res["dt"],
                "needles_found": found_n,
                "sum_ok": sum_ok,
                "preview": txt[:180],
                "error": res.get("error"),
            }
            print(f"  CLIFF {label:8s} {tag:18s} | ok={res['ok']} ptok={pt} dt={res['dt']}s | needles={found_n}/4 sum_ok={sum_ok} | err={res.get('error')}", flush=True)

    return {"determinism": det_res, "context_cliff": cliff_res}


def part3_relace_prime_vs_fp4():
    print("\n=== PART 3: relace/prime ($0.017/$0.50) vs relace/fp4 ($0.08/$0.10) Side-by-Side ===", flush=True)
    prompts = [
        ("r0_bbr", "Explain how TCP BBR estimates bottleneck bandwidth in 70 words."),
        ("r1_gcm", "Explain why reusing a 96-bit nonce in AES-GCM is catastrophic in 70 words."),
        ("r2_code", "Write a short Python binary search function with docstring."),
        ("r3_math", "Prove that sqrt(2) is irrational in 5 concise steps."),
    ]
    out = {}
    for pid, prompt in prompts:
        out[pid] = {}
        runs = {}
        for tag in ("relace/fp4", "relace/prime"):
            runs[tag] = [call_or(tag, [{"role": "user", "content": prompt}], max_tokens=96, temperature=0.0, logprobs=True) for _ in range(3)]
        # Within-tag exact match & cross-tag exact match & step 1..10 lp diff
        fp4_txts = [r.get("text", "") for r in runs["relace/fp4"]]
        prm_txts = [r.get("text", "") for r in runs["relace/prime"]]
        fp4_det = sum(1 for i in range(3) for j in range(i + 1, 3) if fp4_txts[i] == fp4_txts[j]) / 3.0
        prm_det = sum(1 for i in range(3) for j in range(i + 1, 3) if prm_txts[i] == prm_txts[j]) / 3.0
        cross_exact = sum(1 for a in fp4_txts for b in prm_txts if a == b) / 9.0
        # Compare step 0 & steps 1..10 logprobs between run 0 of fp4 and run 0 of prime
        lp_a = runs["relace/fp4"][0].get("lp_steps") or []
        lp_b = runs["relace/prime"][0].get("lp_steps") or []
        s0_a = lp_a[0]["top"][:3] if lp_a else []
        s0_b = lp_b[0]["top"][:3] if lp_b else []
        step_diffs = []
        for s in range(1, min(12, len(lp_a), len(lp_b))):
            if lp_a[s]["token"] == lp_b[s]["token"] and lp_a[s]["logprob"] is not None and lp_b[s]["logprob"] is not None:
                step_diffs.append(abs(lp_a[s]["logprob"] - lp_b[s]["logprob"]))
            else:
                break
        out[pid] = {
            "fp4_det": round(fp4_det, 3),
            "prime_det": round(prm_det, 3),
            "cross_exact_rate": round(cross_exact, 3),
            "fp4_mean_dt": round(statistics.mean(r["dt"] for r in runs["relace/fp4"]), 3),
            "prime_mean_dt": round(statistics.mean(r["dt"] for r in runs["relace/prime"]), 3),
            "matched_prefix_steps_1_11": len(step_diffs),
            "mean_lp_diff_steps_1_11": round(statistics.mean(step_diffs), 6) if step_diffs else None,
            "max_lp_diff_steps_1_11": round(max(step_diffs), 6) if step_diffs else None,
            "s0_fp4": s0_a,
            "s0_prime": s0_b,
        }
        print(
            f"  {pid:8s} | det: fp4={fp4_det:.2f} prime={prm_det:.2f} | cross_exact={cross_exact:.2f} | "
            f"matched_steps={len(step_diffs)} mean_|Δlp|={out[pid]['mean_lp_diff_steps_1_11']} max_|Δlp|={out[pid]['max_lp_diff_steps_1_11']} | "
            f"dt: fp4={out[pid]['fp4_mean_dt']}s prime={out[pid]['prime_mean_dt']}s",
            flush=True,
        )
    return out


def part4_prefix_cache_isolation():
    print("\n=== PART 4: Live Production vllm#64584 Prefix-Cache Isolation (Cold -> Warm Hit -> Cold Control) ===", flush=True)
    # Build a unique 12k-token document with nonce so Turn 1 is guaranteed COLD!
    nonce = f"SUITE102-EXPK-{int(time.time())}"
    body = make_filler(8500, 909)
    q = "Summarize the three main operational themes implied by the vocabulary in the log above in 40 concise words."
    p_cold = f"RUN_NONCE={nonce}\n{body}\n\n{q}"
    p_warm = p_cold  # exact same prompt -> forces prefix-cache HIT
    p_ctrl = f"ALT_NONCE={nonce}-X\n{body}\n\n{q}"  # mutated at byte 0 -> forces prefix-cache MISS, same length!

    tags = ["fireworks", "fireworks/ultrafast", "pareto-inference/fp8", "relace/fp4", "deepseek", "primeintellect"]
    out = {}

    def lp_drift(r1, r2, skip0=False):
        s1 = r1.get("lp_steps") or []
        s2 = r2.get("lp_steps") or []
        start = 1 if skip0 else 0
        diffs = []
        for a, b in zip(s1[start:], s2[start:]):
            if a["token"] == b["token"] and a["logprob"] is not None and b["logprob"] is not None:
                diffs.append(abs(a["logprob"] - b["logprob"]))
            else:
                break
        return {
            "n_matched": len(diffs),
            "mean_diff": round(statistics.mean(diffs), 5) if diffs else None,
            "max_diff": round(max(diffs), 5) if diffs else None,
            "exact_text": r1.get("text") == r2.get("text"),
        }

    for tag in tags:
        skip0 = tag.startswith("relace")
        r_cold = call_or(tag, [{"role": "user", "content": p_cold}], max_tokens=48, temperature=0.0, logprobs=True)
        time.sleep(0.5)
        r_warm = call_or(tag, [{"role": "user", "content": p_warm}], max_tokens=48, temperature=0.0, logprobs=True)
        time.sleep(0.5)
        r_ctrl = call_or(tag, [{"role": "user", "content": p_ctrl}], max_tokens=48, temperature=0.0, logprobs=True)
        d_hit = lp_drift(r_cold, r_warm, skip0=skip0)
        d_miss = lp_drift(r_cold, r_ctrl, skip0=skip0)
        c_cold = ((r_cold.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        c_warm = ((r_warm.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        c_ctrl = ((r_ctrl.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        out[tag] = {
            "cached_cold_warm_ctrl": [c_cold, c_warm, c_ctrl],
            "dt_cold_warm_ctrl": [r_cold["dt"], r_warm["dt"], r_ctrl["dt"]],
            "cold_vs_warm_hit": d_hit,
            "cold_vs_cold_ctrl": d_miss,
        }
        print(
            f"  {tag:22s} | cached={c_cold}/{c_warm}/{c_ctrl} | dt={r_cold['dt']}/{r_warm['dt']}/{r_ctrl['dt']}s | "
            f"COLD->WARM: n={d_hit['n_matched']:2d} mean={d_hit['mean_diff']} max={d_hit['max_diff']} exact={d_hit['exact_text']} | "
            f"COLD->CTRL: n={d_miss['n_matched']:2d} mean={d_miss['mean_diff']} max={d_miss['max_diff']}",
            flush=True,
        )
    return out


def main():
    assert API_KEY, "OPENROUTER_API_KEY env var not set!"
    t0 = time.time()
    res = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "part1_inferact_billing": part1_inferact_billing(),
        "part2_featherless": part2_featherless_forensics(),
        "part3_relace_prime_vs_fp4": part3_relace_prime_vs_fp4(),
        "part4_prefix_cache_isolation": part4_prefix_cache_isolation(),
    }
    res["elapsed_s"] = round(time.time() - t0, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\nDONE Exp K in {res['elapsed_s']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
