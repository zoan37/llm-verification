#!/usr/bin/env python3
"""Suite 102 Experiment W: World's First 510 GB DeepSeek-V4.1-Flash-1214 Engram Cognitive Autopsy!

Compares all 4 exact Engram configurations (zero-copy symlinked config.json + safetensors index):
  1. engram_both     : layers [1, 14] (Official 510.3 GB model)
  2. engram_l1_only  : layers [1]     (Layer 14 384M-row table removed)
  3. engram_l14_only : layers [14]    (Layer 1 384M-row table removed)
  4. engram_off      : layers []      (BOTH 384M-row Engram tables removed, saving ~200+ GB host RAM!)

Evaluates 64 auto-gradable prompts across 4 cognitive domains (16 each):
  - facts_entities       : world knowledge, obscure dates, authors, chemistry, geography, codes
  - idioms_multilingual  : fixed n-gram idioms, Latin phrases, Chinese chengyu, foreign expressions
  - math_reasoning       : pure multi-step arithmetic, modular math, combinatorics
  - code_algorithms      : Python/SQL/bit-ops/complexity/stdlib exact answers

Measures BOTH task accuracy AND untouched-referee token-level regret attribution (discovering
WHICH exact tokens in language rely most heavily on Layer 1 vs Layer 14 Engram!).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


ENGRAM_MODES = {
    "engram_both": {"cfg_patch": {}, "skip_shards": []},
    "engram_l1_only": {
        "cfg_patch": {"engram_layer_ids": [1], "engram_num_embeddings": [384006168]},
        "skip_shards": ["model-00048-of-00048.safetensors"],
    },
    "engram_l14_only": {
        "cfg_patch": {"engram_layer_ids": [14], "engram_num_embeddings": [384016682]},
        "skip_shards": ["model-00047-of-00048.safetensors"],
    },
    "engram_off": {
        "cfg_patch": {"engram_layer_ids": [], "engram_num_embeddings": []},
        "skip_shards": ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"],
    },
}

# 64 crisp, unambiguous, auto-gradable prompts across 4 cognitive domains (16 per domain)
# Format: (id, domain, prompt, regex_answer_pattern)
PROBES: List[Tuple[str, str, str, str]] = [
    # --- 1. FACTS & ENTITIES (16) ---
    ("f01", "facts_entities", "In what year was the Treaty of Westphalia signed? Reply with the 4-digit year only.", r"\b1648\b"),
    ("f02", "facts_entities", "What chemical element has atomic number 74? Reply with the English element name only.", r"\btungsten\b"),
    ("f03", "facts_entities", "Who wrote the novel 'The Master and Margarita'? Reply with the author's full name.", r"bulgakov"),
    ("f04", "facts_entities", "What is the ISO 4217 3-letter currency code for the Swiss franc? Reply with the code only.", r"\bCHF\b"),
    ("f05", "facts_entities", "What is the name of the deepest known point in Earth's seabed, located in the Mariana Trench?", r"challenger\s+deep"),
    ("f06", "facts_entities", "What is the capital city of Bhutan? Reply with the city name only.", r"\bthimphu\b"),
    ("f07", "facts_entities", "In what year did the Battle of Lepanto take place? Reply with the 4-digit year only.", r"\b1571\b"),
    ("f08", "facts_entities", "Which composer wrote the 'Goldberg Variations' (BWV 988)? Reply with the composer's full name.", r"\bbach\b"),
    ("f09", "facts_entities", "What is the chemical formula of potassium permanganate? Reply with the formula only.", r"\bKMnO4\b"),
    ("f10", "facts_entities", "Which astronomer discovered the four largest moons of Jupiter in 1610?", r"\bgalileo\b"),
    ("f11", "facts_entities", "What is the capital city of Suriname? Reply with the city name only.", r"\bparamaribo\b"),
    ("f12", "facts_entities", "Who directed the 1979 Soviet sci-fi film 'Stalker'? Reply with the director's full name.", r"\btarkovsky\b"),
    ("f13", "facts_entities", "What is the atomic symbol for antimony? Reply with the symbol only.", r"\bSb\b"),
    ("f14", "facts_entities", "In what year was the Magna Carta sealed at Runnymede? Reply with the 4-digit year only.", r"\b1215\b"),
    ("f15", "facts_entities", "What is the name of the strait separating New Zealand's North and South Islands?", r"\bcook\s+strait\b"),
    ("f16", "facts_entities", "Which mathematician proved Fermat's Last Theorem in 1994/1995?", r"\bwiles\b"),

    # --- 2. IDIOMS, FIXED N-GRAMS & MULTILINGUAL (16) ---
    ("i01", "idioms_multilingual", "Complete this Chinese four-character idiom (chengyu) with the single missing character: 画蛇添_ (reply with the full 4-character idiom).", r"画蛇添足"),
    ("i02", "idioms_multilingual", "Complete this Chinese chengyu: 塞翁失马，焉知__ (reply with the complete 8-character saying).", r"非福"),
    ("i03", "idioms_multilingual", "Complete this Chinese chengyu: 杯弓蛇_ (reply with the full 4-character idiom).", r"杯弓蛇影"),
    ("i04", "idioms_multilingual", "Complete this Chinese chengyu: 卧薪尝_ (reply with the full 4-character idiom).", r"卧薪尝胆"),
    ("i05", "idioms_multilingual", "Complete this Latin legal phrase: 'Audi alteram ____' (hear the other side). Reply with the missing word.", r"\bpartem\b"),
    ("i06", "idioms_multilingual", "Complete this Latin phrase attributed to Julius Caesar: 'Alea iacta ____'. Reply with the missing word.", r"\best\b"),
    ("i07", "idioms_multilingual", "What English word means 'a person who sells cured meats, cheeses, and prepared delicacies', borrowed from German 'Delikatessen'?", r"\bdelicatessen\b"),
    ("i08", "idioms_multilingual", "Complete this classic English proverb: 'A stitch in time saves ____.' Reply with the missing word.", r"\bnine\b"),
    ("i09", "idioms_multilingual", "Complete this French idiom: 'C'est la goutte d'eau qui fait déborder le ____.' Reply with the missing word.", r"\bvase\b"),
    ("i10", "idioms_multilingual", "Complete this Japanese proverb: '猿も木から____' (Even monkeys fall from trees). Reply with the missing verb.", r"落ちる|おちる"),
    ("i11", "idioms_multilingual", "Complete this Shakespearean line from Hamlet: 'There are more things in heaven and earth, ____, than are dreamt of in your philosophy.'", r"\bhoratio\b"),
    ("i12", "idioms_multilingual", "Complete this Latin phrase: 'Quis custodiet ipsos ____?' Reply with the missing word.", r"\bcustodes\b"),
    ("i13", "idioms_multilingual", "Complete this English idiom: 'Hoist with his own ____.' Reply with the missing word.", r"\bpetard\b"),
    ("i14", "idioms_multilingual", "Complete this Chinese chengyu: 破釜沉_ (reply with the full 4-character idiom).", r"破釜沉舟"),
    ("i15", "idioms_multilingual", "Complete this German compound word meaning 'pleasure derived from another's misfortune': Schaden____.", r"schadenfreude|freude"),
    ("i16", "idioms_multilingual", "Complete this Latin phrase: 'Sic transit gloria ____.' Reply with the missing word.", r"\bmundi\b"),

    # --- 3. PURE MATH & REASONING (16) ---
    ("m01", "math_reasoning", "Compute 37 * 43 exactly. Reply with the integer only.", r"\b1591\b"),
    ("m02", "math_reasoning", "What is 2^13 - 1? Reply with the integer only.", r"\b8191\b"),
    ("m03", "math_reasoning", "Find the remainder when 7^4 is divided by 13. Reply with the integer only.", r"\b9\b"),
    ("m04", "math_reasoning", "How many subsets of size 3 does a 7-element set have (7 choose 3)? Reply with the integer only.", r"\b35\b"),
    ("m05", "math_reasoning", "Solve for x: 5x - 17 = 3x + 29. Reply with the integer only.", r"\b23\b"),
    ("m06", "math_reasoning", "What is the sum of all integers from 1 to 40 inclusive? Reply with the integer only.", r"\b820\b"),
    ("m07", "math_reasoning", "Find the greatest common divisor gcd(252, 105). Reply with the integer only.", r"\b21\b"),
    ("m08", "math_reasoning", "If a right triangle has legs 9 and 40, what is the length of its hypotenuse? Reply with the integer only.", r"\b41\b"),
    ("m09", "math_reasoning", "What is 15! / 13! ? Reply with the integer only.", r"\b210\b"),
    ("m10", "math_reasoning", "Compute (19 * 21) - (18 * 22). Reply with the integer only.", r"\b3\b"),
    ("m11", "math_reasoning", "How many prime numbers are strictly between 30 and 50? Reply with the integer only.", r"\b5\b"),
    ("m12", "math_reasoning", "If f(x) = 2x^2 - 3x + 5, compute f(6). Reply with the integer only.", r"\b59\b"),
    ("m13", "math_reasoning", "What is the 10th Fibonacci number (with F1=1, F2=1, F3=2, ...)? Reply with the integer only.", r"\b55\b"),
    ("m14", "math_reasoning", "Convert the binary number 10110110_2 to base 10. Reply with the integer only.", r"\b182\b"),
    ("m15", "math_reasoning", "A fair 6-sided die is rolled twice. How many ordered outcomes sum to 9? Reply with the integer only.", r"\b4\b"),
    ("m16", "math_reasoning", "Compute 1001 / 7 / 11. Reply with the integer only.", r"\b13\b"),

    # --- 4. CODE & ALGORITHMS (16) ---
    ("c01", "code_algorithms", "In Python 3, what is the exact output of `print([1, 2, 3, 4][::-2])`? Reply with the exact output.", r"\[4,\s*2\]"),
    ("c02", "code_algorithms", "What is the worst-case time complexity of binary search on a sorted array of n elements? Reply in Big-O notation.", r"O\(log\s*n\)"),
    ("c03", "code_algorithms", "In C/Python, what is the value of `0b1100 ^ 0b1010` in decimal? Reply with the integer only.", r"\b6\b"),
    ("c04", "code_algorithms", "In SQL, which clause filters groups AFTER `GROUP BY` aggregation? Reply with the single SQL keyword.", r"\bHAVING\b"),
    ("c05", "code_algorithms", "In Python 3, what does `sum(i for i in range(10) if i % 2 == 1)` evaluate to? Reply with the integer only.", r"\b25\b"),
    ("c06", "code_algorithms", "Which HTTP status code means 'Too Many Requests'? Reply with the 3-digit number only.", r"\b429\b"),
    ("c07", "code_algorithms", "In Git, what command applies a specific commit from another branch onto the current branch by commit hash?", r"cherry-pick"),
    ("c08", "code_algorithms", "What is the exact output of Python `print('abracadabra'.count('ab'))`? Reply with the integer only.", r"\b2\b"),
    ("c09", "code_algorithms", "In TCP/IP, what well-known port number is used by HTTPS by default? Reply with the integer only.", r"\b443\b"),
    ("c10", "code_algorithms", "In Python 3, what is the value of `len({1, 2, 2, 3, 3, 3})`? Reply with the integer only.", r"\b3\b"),
    ("c11", "code_algorithms", "What data structure supports O(1) amortized push/pop at both ends in Python's `collections` module?", r"\bdeque\b"),
    ("c12", "code_algorithms", "In POSIX chmod octal notation, what 3-digit mode gives owner rwx, group rx, and others rx?", r"\b755\b"),
    ("c13", "code_algorithms", "What is the exact output of Python `print(sorted(['b', 'aa', 'ccc'], key=len))`?", r"\['b',\s*'aa',\s*'ccc'\]"),
    ("c14", "code_algorithms", "In IEEE 754 binary32 (float32), how many bits are allocated to the exponent field? Reply with the integer only.", r"\b8\b"),
    ("c15", "code_algorithms", "In Python 3, what does `bool('False')` evaluate to? Reply with True or False only.", r"\bTrue\b"),
    ("c16", "code_algorithms", "In SHA-256, how many hexadecimal characters are in a standard hex digest? Reply with the integer only.", r"\b64\b"),
]


def make_patched_model_dir(src_model: Path, mode: str, cfg_patch: Dict, skip_shards: List[str]) -> Path:
    if not cfg_patch and not skip_shards:
        return src_model
    dst = Path(f"/tmp/ds41_exp_w_{mode}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    skip_set = set(skip_shards)
    for item in src_model.iterdir():
        if item.name in skip_set:
            continue
        if item.name == "config.json":
            cfg = json.loads(item.read_text())
            tc = cfg.get("text_config", cfg)
            for k, v in cfg_patch.items():
                tc[k] = v
            (dst / "config.json").write_text(json.dumps(cfg, indent=2))
        elif item.name == "model.safetensors.index.json" and skip_set:
            idx = json.loads(item.read_text())
            idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if v not in skip_set}
            (dst / item.name).write_text(json.dumps(idx, indent=2))
        else:
            os.symlink(item, dst / item.name)
    return dst


def run_one(src_model: Path, tp: int, mode: str, out_dir: Path, thinking: bool = True) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = ENGRAM_MODES[mode]
    mdir = make_patched_model_dir(src_model, mode, spec["cfg_patch"], spec["skip_shards"])
    tok = AutoTokenizer.from_pretrained(str(src_model), trust_remote_code=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=str(mdir),
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
        kernel_config={"enable_flashinfer_autotune": False},
    )
    load_s = round(time.perf_counter() - t0, 2)

    rendered = []
    for pid, dom, txt, pat in PROBES:
        try:
            s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True, thinking=thinking)
        except Exception:
            s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)
        if not thinking and s.endswith("<think>\n"):
            s = s + "</think>\n"
        rendered.append(s)

    sp = SamplingParams(temperature=0.0, max_tokens=48)
    outs = llm.generate(rendered, sp, use_tqdm=False)

    items = []
    dom_ok: Dict[str, List[int]] = {}
    for (pid, dom, txt, pat), r_txt, o in zip(PROBES, rendered, outs):
        ans = o.outputs[0].text.strip()
        ok = bool(re.search(pat, ans, flags=re.IGNORECASE))
        dom_ok.setdefault(dom, []).append(1 if ok else 0)
        items.append({
            "id": pid,
            "domain": dom,
            "prompt": txt,
            "pattern": pat,
            "prompt_token_ids": list(o.prompt_token_ids),
            "reply_token_ids": list(o.outputs[0].token_ids),
            "text": ans,
            "ok": ok,
        })

    dom_summary = {d: {"ok": sum(v), "total": len(v), "acc": round(sum(v) / len(v), 4)} for d, v in dom_ok.items()}
    tot_ok = sum(x["ok"] for x in items)
    out_path = out_dir / f"exp_w_{mode}.json"
    out_path.write_text(json.dumps({
        "mode": mode,
        "load_s": load_s,
        "total_ok": tot_ok,
        "total": len(items),
        "domain_accuracy": dom_summary,
        "items": items,
    }, indent=2))
    print(f"[Exp W {mode:16s}] load={load_s:5.1f}s | TOTAL={tot_ok:2d}/{len(items)} | " +
          " | ".join(f"{d}={v['ok']}/{v['total']}" for d, v in dom_summary.items()), flush=True)


def score_attribution(src_model: Path, tp: int, out_dir: Path, out_json: Path) -> None:
    """Score official engram_both replies under ALL 4 models OR score all 4 models' replies under official referee,
    plus compute token-level regret spikes across domains!"""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(str(src_model), trust_remote_code=True)
    llm = LLM(
        model=str(src_model),
        tensor_parallel_size=tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        logprobs_mode="raw_logprobs",
    )
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20)

    mode_summaries = {}
    top_token_spikes: Dict[str, List[dict]] = {}
    for mode in ENGRAM_MODES:
        gp = out_dir / f"exp_w_{mode}.json"
        if not gp.exists():
            continue
        gd = json.loads(gp.read_text())
        items = gd["items"]
        reqs = [{"prompt_token_ids": it["prompt_token_ids"] + it["reply_token_ids"]} for it in items]
        outs = llm.generate(reqs, sp, use_tqdm=False)

        by_dom: Dict[str, List[float]] = {}
        spikes = []
        for it, o in zip(items, outs):
            plps = o.prompt_logprobs
            p_len = len(it["prompt_token_ids"])
            regs = []
            for i, tid in enumerate(it["reply_token_ids"]):
                d = plps[p_len + i]
                if d is None or tid not in d:
                    continue
                chosen_lp = float(d[tid].logprob)
                top1_tid, top1_v = max(d.items(), key=lambda kv: float(kv[1].logprob))
                reg = max(0.0, float(top1_v.logprob) - chosen_lp)
                regs.append(reg)
                if reg >= 1.0:
                    spikes.append({
                        "id": it["id"],
                        "domain": it["domain"],
                        "pos": i,
                        "regret": round(reg, 3),
                        "ablation_tok": tok.decode([tid]),
                        "ref_top1_tok": tok.decode([int(top1_tid)]),
                        "ablation_ans": it["text"][:60],
                    })
            if regs:
                by_dom.setdefault(it["domain"], []).append(statistics.mean(regs))
        spikes.sort(key=lambda x: x["regret"], reverse=True)
        top_token_spikes[mode] = spikes[:25]
        mode_summaries[mode] = {
            "total_ok": gd["total_ok"],
            "total": gd["total"],
            "domain_accuracy": gd["domain_accuracy"],
            "domain_mean_regret": {d: round(statistics.mean(v), 4) for d, v in by_dom.items()},
            "overall_mean_regret": round(statistics.mean(x for v in by_dom.values() for x in v), 4),
            "n_tokens_ge_1nat": len(spikes),
        }
        print(f"[Exp W SCORED {mode:16s}] acc={gd['total_ok']}/{gd['total']} reg={mode_summaries[mode]['overall_mean_regret']:.4f} | " +
              " | ".join(f"{d}={r:.4f}" for d, r in mode_summaries[mode]["domain_mean_regret"].items()), flush=True)

    out_json.write_text(json.dumps({
        "experiment": "suite102_exp_w_engram_cognitive_autopsy_510gb",
        "modes": mode_summaries,
        "top_token_spikes": top_token_spikes,
    }, indent=2) + "\n")
    print(f"[Exp W] WROTE {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["run_all", "run_one", "score"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--mode", default="")
    ap.add_argument("--out-dir", default="/workspace/exp_w")
    ap.add_argument("--out-json", default="/workspace/exp_w/exp_w_engram_autopsy.json")
    ap.add_argument("--no-thinking", action="store_true", help="Disable thinking mode (direct answers)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.action == "run_one":
        run_one(Path(args.model), args.tp, args.mode, out_dir, thinking=not args.no_thinking)
    elif args.action == "run_all":
        for m in ENGRAM_MODES:
            cmd = [
                sys.executable, __file__, "--action", "run_one",
                "--model", args.model, "--tp", str(args.tp),
                "--mode", m, "--out-dir", str(out_dir),
            ]
            if args.no_thinking:
                cmd.append("--no-thinking")
            rc = subprocess.call(cmd)
            if rc != 0:
                print(f"!!! Mode {m} failed rc={rc}", flush=True)
        score_attribution(Path(args.model), args.tp, out_dir, Path(args.out_json))
    elif args.action == "score":
        score_attribution(Path(args.model), args.tp, out_dir, Path(args.out_json))


if __name__ == "__main__":
    main()
