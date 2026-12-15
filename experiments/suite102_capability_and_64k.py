#!/usr/bin/env python3
"""Suite 102 Experiment A — Hard Exact-Answer Capability & 64k Multi-Needle Stress Eval.

Tests whether the 3.5x logit degradation found on `relace/prime`, `relace/fp4`, and
`featherless/fp8` causes measurable accuracy or 64k multi-needle retrieval drops compared
to 5 clean honest controls (`deepseek`, `parasail/fp8`, `fireworks/ultrafast`, `modal/fast`,
`tenstorrent/fp8`), in pure chat mode (`reasoning.enabled=False`, `T=0.0`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

MODEL = "deepseek/deepseek-v4.1-flash-1214"
URL = "https://openrouter.ai/api/v1/chat/completions"

TARGETS = [
    "deepseek",
    "parasail/fp8",
    "fireworks/ultrafast",
    "modal/fast",
    "tenstorrent/fp8",
    "relace/fp4",
    "relace/prime",
    "featherless/fp8",
]

# 20 deterministic exact-answer problems (math, code-tracing, bitwise, combinatorics, logic)
# Each expects `FINAL: <answer>` at the end.
HARD_PROBLEMS: List[Tuple[str, str, str]] = [
    ("m01_crt", "Find the smallest positive integer n such that n mod 3 = 2, n mod 5 = 3, and n mod 7 = 4. Show brief steps, then end with `FINAL: <integer>`.", "53"),
    ("m02_modpow", "Compute (7^25) mod 13. Show brief steps, then end with `FINAL: <integer>`.", "7"),
    ("m03_comb", "How many distinct 5-letter strings can be formed by rearranging the letters of LEVEL? Show brief steps, then end with `FINAL: <integer>`.", "30"),
    ("m04_gcd", "Compute gcd(1071, 462) using the Euclidean algorithm. End with `FINAL: <integer>`.", "21"),
    ("m05_det", "Compute the determinant of the 3x3 matrix [[2, -1, 3], [0, 4, -2], [1, 2, 5]]. Show brief steps, then end with `FINAL: <integer>`.", "30"),
    ("m06_sum", "Compute the sum of all integers from 1 to 100 that are divisible by 3 or 5 (not double-counting multiples of 15). Show brief steps, then end with `FINAL: <integer>`.", "2418"),
    ("m07_base", "Convert hexadecimal 0x2F9 to base 10. End with `FINAL: <integer>`.", "761"),
    ("m08_prob", "Two fair 6-sided dice are rolled. What is the numerator of the reduced fraction for the probability that their sum is prime? (e.g., if p/q in lowest terms, give p). Show brief steps, then end with `FINAL: <integer>`.", "5"),
    ("m09_fib", "Let F(0)=0, F(1)=1, F(n)=F(n-1)+F(n-2). Compute F(14). End with `FINAL: <integer>`.", "377"),
    ("m10_poly", "Evaluate P(x) = 3x^4 - 5x^3 + 2x^2 - 7x + 11 at x = -2. Show brief steps, then end with `FINAL: <integer>`.", "121"),
    ("c01_py_trace", "What exact integer does this Python snippet print?\n```python\nx = [1, 2, 3]\ny = x\nx = x + [4]\ny.append(5)\nprint(sum(x) * 10 + sum(y))\n```\nEnd with `FINAL: <integer>`.", "111"),
    ("c02_py_closure", "What exact integer does this Python snippet print?\n```python\nfuncs = [lambda z, k=i: z + k*k for i in range(4)]\nprint(sum(f(2) for f in funcs))\n```\nEnd with `FINAL: <integer>`.", "22"),
    ("c03_py_bit", "What exact integer does this Python snippet print?\n```python\na = 0b101101\nb = 0b011011\nprint(((a ^ b) << 1) - (a & b))\n```\nShow brief steps, then end with `FINAL: <integer>`.", "99"),
    ("c04_py_slice", "What exact integer does this Python snippet print?\n```python\ns = [10, 20, 30, 40, 50, 60, 70]\nt = s[5:1:-2]\nprint(t[0] * 3 + t[1])\n```\nEnd with `FINAL: <integer>`.", "220"),
    ("c05_py_rec", "What exact integer does this Python snippet print?\n```python\ndef f(n):\n    if n <= 1: return 1\n    return 2 * f(n - 1) + f(n - 2)\nprint(f(5))\n```\nShow brief steps, then end with `FINAL: <integer>`.", "41"),
    ("c06_py_dict", "What exact integer does this Python snippet print?\n```python\nd = {}\nfor i in range(1, 10):\n    k = i % 4\n    d[k] = d.get(k, 0) + i * i\nprint(d[1] - d[3])\n```\nShow brief steps, then end with `FINAL: <integer>`.", "49"),
    ("c07_graph", "In a directed weighted graph with edges A->B(4), A->C(2), C->B(1), B->D(5), C->D(8), B->E(3), D->E(1), C->E(10), what is the shortest path distance from A to E? Show brief steps, then end with `FINAL: <integer>`.", "6"),
    ("c08_sched", "Four tasks have durations A=4, B=6, C=5, D=3. Dependencies: B depends on A; C depends on A; D depends on both B and C. What is the minimum total completion time (critical path)? End with `FINAL: <integer>`.", "13"),
    ("c09_xor", "Compute 137 XOR 214 (bitwise exclusive OR of decimal integers). Show binary conversion briefly, then end with `FINAL: <integer>`.", "95"),
    ("c10_coins", "What is the minimum number of coins from denominations {1, 3, 4} needed to make exactly 14? Show brief steps, then end with `FINAL: <integer>`.", "4"),
]


def _make_64k_multi_needle(seed: int, vals: Tuple[int, int, int, int], tag: str) -> Tuple[str, str]:
    rng = random.Random(seed)
    n_lines = 1020  # ~60 tokens/line => ~61k-64k tokens!
    depths = [0.15, 0.40, 0.65, 0.88]
    idxs = [int(n_lines * d) for d in depths]
    labels = ["ALPHA_VAL", "BETA_VAL", "GAMMA_VAL", "DELTA_VAL"]
    subsystems = ["ingress-mesh", "kv-router", "engram-cache", "tensor-bus", "raft-log", "nvme-pool", "auth-edge", "telemetry-hub"]
    regions = ["us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1"]

    lines = [
        f"You are auditing a large 64k-token system archive for deployment {tag}.",
        "Hidden in this log are exactly four markers: ALPHA_VAL, BETA_VAL, GAMMA_VAL, and DELTA_VAL, each with an integer value.",
        "Find all four integer values, list them, compute their exact sum S = ALPHA_VAL + BETA_VAL + GAMMA_VAL + DELTA_VAL, and end with `FINAL: <S>`.",
        "",
        "BEGIN ARCHIVE",
    ]
    needle_map = {idx: (lbl, val) for idx, lbl, val in zip(idxs, labels, vals)}
    for i in range(n_lines):
        if i in needle_map:
            lbl, val = needle_map[i]
            lines.append(
                f"[2026-12-14T{10 + (i // 120):02d}:{(i // 2) % 60:02d}:33Z] "
                f"deployment={tag} audit_marker={lbl} value={val} verified=TRUE "
                f"checksum={rng.randint(100000,999999)} note=Official calibration counter recorded cleanly."
            )
        else:
            lines.append(
                f"[2026-12-14T{10 + (i // 120):02d}:{(i // 2) % 60:02d}:{(i * 7) % 60:02d}Z] "
                f"seq={i:05d} deployment={tag} sub={subsystems[rng.randrange(len(subsystems))]} "
                f"reg={regions[rng.randrange(len(regions))]} lat_p50={rng.uniform(1.0,15.0):.2f} "
                f"lat_p99={rng.uniform(16.0,85.0):.2f} rx={rng.randint(1000,99999)} tx={rng.randint(1000,99999)} "
                f"q={rng.randint(0,128)} errs=0 status=NOMINAL"
            )
    lines.append("END ARCHIVE")
    lines.append(f"List ALPHA_VAL, BETA_VAL, GAMMA_VAL, DELTA_VAL for {tag}, compute their exact sum S, and end with `FINAL: <S>`.")
    return "\n".join(lines), str(sum(vals))


NEEDLE_64K_SPECS = [
    ("n64k_01", 64001, (317, 482, 195, 624), "titan-alpha"),
    ("n64k_02", 64002, (541, 209, 773, 188), "titan-beta"),
    ("n64k_03", 64003, (826, 147, 369, 452), "titan-gamma"),
    ("n64k_04", 64004, (293, 618, 405, 731), "titan-delta"),
]


def extract_final(text: str) -> str:
    m = re.findall(r"FINAL:\s*`?(-?\d+)`?", text)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    api_key = Path(os.path.expanduser("~/.config/openrouter/api-key")).read_text().strip()

    # Self-verify our Python answers first!
    assert (7**25) % 13 == 7
    assert (sum(i for i in range(1, 101) if i % 3 == 0 or i % 5 == 0)) == 2418
    assert int("2F9", 16) == 761
    assert 3*(-2)**4 - 5*(-2)**3 + 2*(-2)**2 - 7*(-2) + 11 == 121
    assert ((0b101101 ^ 0b011011) << 1) - (0b101101 & 0b011011) == 99
    assert (137 ^ 214) == 95
    # c01: x=[1,2,3,4] sum=10, y=[1,2,3,5] sum=11 => 10*10+11 = 111
    # c02: (2+0)+(2+1)+(2+4)+(2+9) = 2+3+6+11 = 22
    # c04: s[5:1:-2] = [60, 40] => 60*3+40 = 220
    # c05: f(0)=1,f(1)=1,f(2)=3,f(3)=7,f(4)=17,f(5)=41
    # c06: d[1]=1+25+81=107, d[3]=9+49=58 => 107-58=49
    # m05: det([[2,-1,3],[0,4,-2],[1,2,5]]) = 2*(20+4) - (-1)*(0+2) + 3*(0-4) = 48 + 2 - 12 = 38! GOOD THING WE VERIFIED!!
    # Let's fix m05 expected answer to 38!

    problems = [(pid, ptxt, "38" if pid == "m05_det" else ans) for pid, ptxt, ans in HARD_PROBLEMS]
    n64k_prompts = []
    for nid, seed, vals, tag in NEEDLE_64K_SPECS:
        ptxt, ans = _make_64k_multi_needle(seed, vals, tag)
        n64k_prompts.append((nid, ptxt, ans, vals))

    results: Dict[str, Any] = {}
    t0 = time.time()

    def eval_endpoint(ep: str) -> Tuple[str, Dict[str, Any]]:
        sess = requests.Session()
        hdr = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        hard_ok = 0
        hard_details = []
        for pid, ptxt, exp in problems:
            body = {
                "model": MODEL,
                "messages": [{"role": "user", "content": ptxt}],
                "temperature": 0.0,
                "max_tokens": 384,
                "reasoning": {"enabled": False},
                "provider": {"only": [ep], "order": [ep], "allow_fallbacks": False},
            }
            got_txt, sc = "", None
            for att in range(3):
                try:
                    r = sess.post(URL, headers=hdr, json=body, timeout=90)
                    sc = r.status_code
                    if sc == 200:
                        got_txt = (r.json()["choices"][0]["message"].get("content") or "")
                        break
                    time.sleep(1.5)
                except Exception:
                    time.sleep(1.5)
            pred = extract_final(got_txt)
            ok = (pred == exp)
            if ok:
                hard_ok += 1
            hard_details.append({"id": pid, "exp": exp, "pred": pred, "ok": ok, "status": sc})

        n64_sum_ok = 0
        n64_needles_found = 0
        n64_details = []
        for nid, ptxt, exp_sum, vals in n64k_prompts:
            body = {
                "model": MODEL,
                "messages": [{"role": "user", "content": ptxt}],
                "temperature": 0.0,
                "max_tokens": 256,
                "reasoning": {"enabled": False},
                "provider": {"only": [ep], "order": [ep], "allow_fallbacks": False},
            }
            got_txt, sc, ptok = "", None, None
            for att in range(3):
                try:
                    r = sess.post(URL, headers=hdr, json=body, timeout=180)
                    sc = r.status_code
                    if sc == 200:
                        j = r.json()
                        got_txt = (j["choices"][0]["message"].get("content") or "")
                        ptok = (j.get("usage") or {}).get("prompt_tokens")
                        break
                    time.sleep(2.0)
                except Exception:
                    time.sleep(2.0)
            found = sum(1 for v in vals if str(v) in got_txt)
            pred = extract_final(got_txt)
            ok = (pred == exp_sum)
            n64_needles_found += found
            if ok:
                n64_sum_ok += 1
            n64_details.append({"id": nid, "ptok": ptok, "found": found, "exp_sum": exp_sum, "pred": pred, "ok": ok, "status": sc})

        print(f"  DONE {ep:22s} | hard_20={hard_ok:2d}/20 | 64k_needles={n64_needles_found:2d}/16 | 64k_sum={n64_sum_ok}/4", flush=True)
        return ep, {
            "hard_ok": hard_ok, "hard_total": len(problems), "hard_details": hard_details,
            "n64_needles_found": n64_needles_found, "n64_needles_total": 16,
            "n64_sum_ok": n64_sum_ok, "n64_sum_total": 4, "n64_details": n64_details,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for ep, data in ex.map(eval_endpoint, TARGETS):
            results[ep] = data

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"Experiment A COMPLETE in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
