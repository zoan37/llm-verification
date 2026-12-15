#!/usr/bin/env python3
"""Suite 102 Wave 1 — Live Day-0 OpenRouter Collector for DeepSeek-V4.1-Flash-1214.

Collects immutable raw JSONL traces across ALL live OpenRouter endpoints for
`deepseek/deepseek-v4.1-flash-1214` plus 3 nominal `deepseek/deepseek-v4.1-flash-1017`
controls (`cohere/fp8`, `coreweave/fp8`, `nebius/fp4`).

Design incorporates all findings from the 3-way plan audit + Day-0 live canary:
- Strict endpoint pinning (`provider: {only: [tag], order: [tag], allow_fallbacks: false}`)
- Capability-aware sampling parameters (`top_logprobs=5` on fireworks, `20` otherwise;
  neutral `top_p=1.0` + `top_k=0`/`min_p=0`/`*_penalty=0` only when advertised)
- Clean-ASCII prompts (zero special-token strings, zero multi-byte UTF-8 trap tokens)
- `reasoning: {"enabled": false}` for Blocks A/B/C (works across all 18/18 endpoints
  including `morph/fp8`, which fails with HTTP 400 on `reasoning.effort="none"`)
- Staged blocks:
  * A (`short_t0`): 12 unique prompts x 128 tok + 2 repeats of prompt 0 (T=0)
  * B (`short_t1`): 16 unique prompts x 160 tok (T=1.0, top_p=1.0)
  * B2 (`short_t05`): 3 matched prompts x 160 tok (T=0.5, top_p=1.0) for lower/upper PIT
  * C (`long_10k`): 4 unique T=0 + 4 unique T=1.0 prompts (~10k tok + needle + 192 tok)
  * D (`behavior`): 2 reasoning-effort probes (low vs high) + 2 parallel tool-call probes
  * E (`morph_bug`): 1 diagnostic probe verifying `morph/fp8` `reasoning.effort="none"` HTTP 400
- Incremental JSONL persistence + resume support (skips already-collected keys).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

MODEL_1214 = "deepseek/deepseek-v4.1-flash-1214"
MODEL_1017 = "deepseek/deepseek-v4.1-flash-1017"
CONTROL_1017_TAGS = ["cohere/fp8", "coreweave/fp8", "nebius/fp4"]
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# ---------------------------------------------------------------------------
# Clean-ASCII Prompt Battery (zero special-token spellings, zero non-ASCII)
# ---------------------------------------------------------------------------

BLOCK_A_PROMPTS: List[Tuple[str, str]] = [
    ("a00_hashtable", "Write a clear, technical explanation of how hash tables resolve collisions using separate chaining versus Robin Hood open addressing, including cache locality and worst-case lookup bounds."),
    ("a01_quicksort", "Write a clean Python implementation of iterative quicksort using median-of-three pivot selection and explicit stack management, then state its time and space complexity."),
    ("a02_raft", "Explain step by step how Raft prevents split-brain leadership during a network partition and why a candidate must have an up-to-date log to win an election."),
    ("a03_sql_mvcc", "Compare PostgreSQL MVCC tuple visibility rules with InnoDB undo-log MVCC, focusing on read snapshots, vacuuming or purge overhead, and phantom reads under Repeatable Read."),
    ("a04_tcp_bbr", "Explain how TCP BBR estimates bottleneck bandwidth and minimum round-trip propagation time, and contrast its pacing loop with loss-based CUBIC under shallow versus deep buffers."),
    ("a05_tls13", "Walk through the exact message sequence of a full TLS 1.3 handshake with ECDHE key exchange and explain why 0-RTT early data is vulnerable to replay attacks."),
    ("a06_llvm_ssa", "Explain why optimizing compilers convert intermediate representations into Static Single Assignment form, how phi nodes represent control-flow merges, and how dominance frontiers locate them."),
    ("a07_math_eigen", "Prove that a real symmetric matrix has only real eigenvalues and that eigenvectors corresponding to distinct eigenvalues are mutually orthogonal."),
    ("a08_json_spec", "Output a valid JSON object (no markdown fences) describing a 4-node directed acyclic task graph with fields id, duration_ms, and deps, such that the critical path equals exactly 420 ms."),
    ("a09_cpu_cache", "Explain the MESI cache coherence protocol state transitions when Core 0 reads a cache line held in Modified state by Core 1, then Core 2 writes to the same line."),
    ("a10_crypto_gcm", "Explain why reusing a 96-bit nonce with the same key in AES-GCM is catastrophic, detailing both keystream recovery and GHASH authentication key recovery."),
    ("a11_bio_atp", "Describe the chemiosmotic mechanism of oxidative phosphorylation across the inner mitochondrial membrane, tracing electron flow from NADH through Complexes I, III, and IV to ATP synthase."),
]

BLOCK_B_PROMPTS: List[Tuple[str, str]] = [
    ("b00_story_clock", "Write a vivid 150-word narrative scene set inside an antique watchmaker's workshop during a midnight thunderstorm, focusing on mechanical sounds and brass tools."),
    ("b01_essay_cities", "Discuss three subtle architectural trade-offs between high-density transit-oriented neighborhoods and low-rise mixed-use towns from an urban engineering perspective."),
    ("b02_code_bloom", "Describe how to size a Bloom filter for 10 million keys at a 1 percent false-positive rate, and explain how counting Bloom filters handle deletions."),
    ("b03_history_print", "Explain how movable metal type interacted with paper-mill economics, guild regulation, and university book trade in late fifteenth-century Europe."),
    ("b04_math_bayes", "A rare defect affects 0.4 percent of manufactured sensors. A diagnostic test has 98 percent sensitivity and 97 percent specificity. Compute the posterior probability of a defect given a positive test, showing each arithmetic step."),
    ("b05_sys_wal", "Explain how write-ahead logging ensures durability and atomicity across power loss, including checkpointing, torn-page protection, and redo-undo recovery."),
    ("b06_ocean_thermo", "Explain how temperature and salinity gradients drive the Atlantic Meridional Overturning Circulation and why freshwater influx at high latitudes can weaken deep-water formation."),
    ("b07_econ_auction", "Compare first-price sealed-bid, second-price Vickrey, and ascending English auctions under independent private values, explaining why truthful bidding is weakly dominant in Vickrey auctions."),
    ("b08_chem_catalyst", "Explain how a heterogeneous metal catalyst lowers the activation energy of ammonia synthesis without changing the overall reaction equilibrium constant."),
    ("b09_music_tuning", "Explain the Pythagorean comma in acoustics and how twelve-tone equal temperament distributes that mismatch across all twelve semitones."),
    ("b10_dist_crdt", "Contrast state-based and operation-based CRDTs, giving a concrete example of an Observed-Remove Set and explaining what network guarantees each variant requires."),
    ("b11_astro_cepheid", "Explain how Cepheid variable stars serve as standard candles in the cosmic distance ladder, including the period-luminosity relation and extinction corrections."),
    ("b12_lang_gc", "Compare tri-color mark-and-sweep garbage collection with generational copying collection, focusing on write barriers, pause latency, and heap fragmentation."),
    ("b13_story_train", "Write a quiet descriptive paragraph about an overnight sleeper train crossing a mountain pass in winter, emphasizing sensory details rather than dialogue."),
    ("b14_sec_sandbox", "Explain how Linux seccomp-bpf, user namespaces, and cgroups v2 work together to isolate an untrusted worker process, and note one residual kernel attack surface."),
    ("b15_opt_gradient", "Explain why AdamW decouples weight decay from adaptive gradient scaling compared to L2 regularization in vanilla Adam, and how that changes parameter shrinkage."),
]

# 3 matched prompts run at T=0.5 for lower/upper-tail sampling forensics
BLOCK_B2_PROMPTS: List[Tuple[str, str]] = [
    ("b2_00_story_clock", BLOCK_B_PROMPTS[0][1]),
    ("b2_01_essay_cities", BLOCK_B_PROMPTS[1][1]),
    ("b2_02_code_bloom", BLOCK_B_PROMPTS[2][1]),
]


def _make_10k_prompt(seed: int, depth_frac: float, needle_code: str, sector_name: str, question_topic: str) -> str:
    """Build a deterministic ~10,000-token clean-ASCII telemetry log with one unique needle."""
    rng = random.Random(seed)
    subsystems = [
        "storage-nvme", "net-ingress", "scheduler-core", "cache-shard",
        "metrics-sink", "auth-gateway", "queue-broker", "index-worker",
        "kv-compactor", "tls-proxy", "rpc-router", "health-probe",
    ]
    statuses = ["OK", "NOMINAL", "WARM", "SYNCED", "IDLE", "STEADY"]
    regions = ["us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1"]

    n_lines = 340  # ~29 tokens/line => ~9,860 tokens + header/footer => ~10,000-10,400 tokens
    needle_idx = max(10, min(n_lines - 10, int(n_lines * depth_frac)))

    lines = [
        f"You are reviewing an archival telemetry log for cluster {sector_name}.",
        "Read the full log carefully, locate the single OVERRIDE_TOKEN entry, state it verbatim on the first line as `NEEDLE: <token>`, and then write a detailed 160-word engineering summary of "
        + question_topic,
        "",
        "BEGIN TELEMETRY LOG",
    ]
    for i in range(n_lines):
        if i == needle_idx:
            lines.append(
                f"[2026-12-14T{10 + (i // 60):02d}:{i % 60:02d}:17Z] "
                f"cluster={sector_name} subsystem=audit-vault region=us-east-1 "
                f"status=OVERRIDE_TOKEN code={needle_code} checksum={rng.randint(100000,999999)} "
                f"note=Primary verification marker recorded cleanly."
            )
        else:
            sub = subsystems[rng.randrange(len(subsystems))]
            st = statuses[rng.randrange(len(statuses))]
            reg = regions[rng.randrange(len(regions))]
            lat = round(rng.uniform(1.2, 48.9), 2)
            qdepth = rng.randint(0, 64)
            rx = rng.randint(120, 9800)
            tx = rng.randint(110, 9400)
            lines.append(
                f"[2026-12-14T{10 + (i // 60):02d}:{i % 60:02d}:{(i * 7) % 60:02d}Z] "
                f"seq={i:04d} cluster={sector_name} subsystem={sub} region={reg} "
                f"status={st} p99_ms={lat:.2f} qdepth={qdepth} rx_kb={rx} tx_kb={tx}"
            )
    lines.append("END TELEMETRY LOG")
    lines.append(
        f"Remember: Line 1 must be exactly `NEEDLE: <code from OVERRIDE_TOKEN>` for cluster {sector_name}, "
        f"followed by a concise 160-word technical report covering {question_topic}"
    )
    return "\n".join(lines)


BLOCK_C_SPECS: List[Dict[str, Any]] = [
    # 4 unique T=0 long-10k prompts across depths 20%, 45%, 70%, 88%
    {"id": "c00_10k_t0_d20", "temp": 0.0, "seed": 10201, "depth": 0.20, "needle": "KESTREL-4918-ORBIT", "sector": "helix-alpha",
     "topic": "how distributed telemetry pipelines prevent backpressure cascades using bounded ring buffers and load shedding."},
    {"id": "c01_10k_t0_d45", "temp": 0.0, "seed": 10202, "depth": 0.45, "needle": "COBALT-7325-PRISM", "sector": "helix-beta",
     "topic": "why tail-latency amplification occurs in fan-out RPC services and how hedged requests mitigate stragglers."},
    {"id": "c02_10k_t0_d70", "temp": 0.0, "seed": 10203, "depth": 0.70, "needle": "GRANITE-8641-VECTOR", "sector": "helix-gamma",
     "topic": "how LSM-tree compaction strategies balance write amplification, read amplification, and space amplification."},
    {"id": "c03_10k_t0_d88", "temp": 0.0, "seed": 10204, "depth": 0.88, "needle": "QUARTZ-2194-ZENITH", "sector": "helix-delta",
     "topic": "how clock skew affects distributed snapshots and why TrueTime or hybrid logical clocks bound ordering uncertainty."},
    # 4 unique T=1.0 long-10k prompts across depths 20%, 45%, 70%, 88%
    {"id": "c04_10k_t1_d20", "temp": 1.0, "seed": 10205, "depth": 0.20, "needle": "FALCON-5803-CIPHER", "sector": "boreal-one",
     "topic": "how consistent hashing with virtual nodes minimizes key movement during cluster scaling events."},
    {"id": "c05_10k_t1_d45", "temp": 1.0, "seed": 10206, "depth": 0.45, "needle": "AMBER-3479-LATTICE", "sector": "boreal-two",
     "topic": "how Linux epoll edge-triggered versus level-triggered readiness notifications affect high-concurrency network servers."},
    {"id": "c06_10k_t1_d70", "temp": 1.0, "seed": 10207, "depth": 0.70, "needle": "BASALT-6152-EPOCH", "sector": "boreal-three",
     "topic": "how Reed-Solomon erasure coding trades CPU and rebuild bandwidth for storage efficiency compared to 3-way replication."},
    {"id": "c07_10k_t1_d88", "temp": 1.0, "seed": 10208, "depth": 0.88, "needle": "JASPER-9047-SOLAR", "sector": "boreal-four",
     "topic": "how lock-free ring buffers use acquire-release memory ordering to avoid mutex contention between single producer and consumer threads."},
]

BLOCK_D_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return current temperature and conditions for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "Return spot FX rate between two ISO currency codes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["base", "quote"],
            },
        },
    },
]


def fetch_endpoints(model_id: str) -> List[Dict[str, Any]]:
    req = urllib.request.Request(
        f"https://openrouter.ai/api/v1/models/{model_id}/endpoints",
        headers={"User-Agent": "llmverify-suite102/1.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode())["data"]["endpoints"]


def build_jobs_for_endpoint(ep: Dict[str, Any], model_id: str, is_control: bool) -> List[Dict[str, Any]]:
    tag = ep["tag"]
    sp = set(ep.get("supported_parameters") or [])
    has_lp = "logprobs" in sp and "top_logprobs" in sp
    has_tools = "tools" in sp
    tlp = 5 if tag.startswith("fireworks") else 20

    def base_sampling(temp: float) -> Dict[str, Any]:
        d: Dict[str, Any] = {"temperature": temp}
        if temp > 0.0:
            if "top_p" in sp:
                d["top_p"] = 1.0
            if "top_k" in sp:
                d["top_k"] = 0
            if "min_p" in sp:
                d["min_p"] = 0.0
            if "frequency_penalty" in sp:
                d["frequency_penalty"] = 0.0
            if "presence_penalty" in sp:
                d["presence_penalty"] = 0.0
            if "repetition_penalty" in sp:
                d["repetition_penalty"] = 1.0
        if has_lp:
            d["logprobs"] = True
            d["top_logprobs"] = tlp
        return d

    jobs: List[Dict[str, Any]] = []

    # Block A: 12 unique T=0 prompts + 2 repeats of a00 (diagnostic only)
    for pid, ptxt in BLOCK_A_PROMPTS:
        jobs.append({
            "model_id": model_id,
            "tag": tag,
            "is_control_1017": is_control,
            "block": "A_short_t0",
            "prompt_id": pid,
            "rep": 0,
            "body": {
                "model": model_id,
                "messages": [{"role": "user", "content": ptxt}],
                "max_tokens": 128,
                "reasoning": {"enabled": False},
                "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
                **base_sampling(0.0),
            },
        })
    if not is_control:
        for rep in (1, 2):
            pid, ptxt = BLOCK_A_PROMPTS[0]
            jobs.append({
                "model_id": model_id,
                "tag": tag,
                "is_control_1017": False,
                "block": "A_short_t0_repeat",
                "prompt_id": pid,
                "rep": rep,
                "body": {
                    "model": model_id,
                    "messages": [{"role": "user", "content": ptxt}],
                    "max_tokens": 128,
                    "reasoning": {"enabled": False},
                    "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
                    **base_sampling(0.0),
                },
            })

    # Block B: 16 unique T=1.0 prompts
    for pid, ptxt in BLOCK_B_PROMPTS:
        jobs.append({
            "model_id": model_id,
            "tag": tag,
            "is_control_1017": is_control,
            "block": "B_short_t1",
            "prompt_id": pid,
            "rep": 0,
            "body": {
                "model": model_id,
                "messages": [{"role": "user", "content": ptxt}],
                "max_tokens": 160,
                "reasoning": {"enabled": False},
                "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
                **base_sampling(1.0),
            },
        })

    # Block B2: 3 matched T=0.5 prompts (for lower/upper PIT diagnostics)
    if not is_control:
        for pid, ptxt in BLOCK_B2_PROMPTS:
            jobs.append({
                "model_id": model_id,
                "tag": tag,
                "is_control_1017": False,
                "block": "B2_short_t05",
                "prompt_id": pid,
                "rep": 0,
                "body": {
                    "model": model_id,
                    "messages": [{"role": "user", "content": ptxt}],
                    "max_tokens": 160,
                    "reasoning": {"enabled": False},
                    "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
                    **base_sampling(0.5),
                },
            })

    # Block C: 4 T=0 + 4 T=1.0 long-10k prompts (controls run 2+2 to save tokens)
    c_specs = BLOCK_C_SPECS if not is_control else [BLOCK_C_SPECS[0], BLOCK_C_SPECS[2], BLOCK_C_SPECS[4], BLOCK_C_SPECS[6]]
    for spec in c_specs:
        ptxt = _make_10k_prompt(spec["seed"], spec["depth"], spec["needle"], spec["sector"], spec["topic"])
        jobs.append({
            "model_id": model_id,
            "tag": tag,
            "is_control_1017": is_control,
            "block": "C_long10k_t0" if spec["temp"] == 0.0 else "C_long10k_t1",
            "prompt_id": spec["id"],
            "rep": 0,
            "needle": spec["needle"],
            "depth": spec["depth"],
            "body": {
                "model": model_id,
                "messages": [{"role": "user", "content": ptxt}],
                "max_tokens": 192,
                "reasoning": {"enabled": False},
                "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
                **base_sampling(spec["temp"]),
            },
        })

    # Block D: behavioral only (reasoning effort low vs high + parallel tool calls)
    if not is_control:
        rsn_prompt = "Find the smallest positive integer n such that n mod 3 = 2, n mod 5 = 3, and n mod 7 = 4, and verify your answer."
        for eff in ("low", "high"):
            jobs.append({
                "model_id": model_id,
                "tag": tag,
                "is_control_1017": False,
                "block": f"D_reason_{eff}",
                "prompt_id": f"d_crt_{eff}",
                "rep": 0,
                "body": {
                    "model": model_id,
                    "messages": [{"role": "user", "content": rsn_prompt}],
                    "temperature": 0.0,
                    "max_tokens": 512,
                    "reasoning": {"effort": eff},
                    "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
                },
            })
        if has_tools:
            jobs.append({
                "model_id": model_id,
                "tag": tag,
                "is_control_1017": False,
                "block": "D_tools_parallel",
                "prompt_id": "d_parallel_tools",
                "rep": 0,
                "body": {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Check the weather in Tokyo and the USD to JPY exchange rate in parallel tool calls."}],
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "reasoning": {"enabled": False},
                    "tools": BLOCK_D_TOOLS,
                    "tool_choice": "auto",
                    "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
                },
            })
        if tag == "morph/fp8":
            jobs.append({
                "model_id": model_id,
                "tag": tag,
                "is_control_1017": False,
                "block": "E_diag_effort_none",
                "prompt_id": "e_morph_effort_none",
                "rep": 0,
                "body": {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "reasoning": {"effort": "none"},
                    "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False},
                },
            })

    return jobs


def job_key(j: Dict[str, Any]) -> str:
    return f"{j['model_id']}|{j['tag']}|{j['block']}|{j['prompt_id']}|{j['rep']}"


def run_job(job: Dict[str, Any], api_key: str, session: requests.Session) -> Dict[str, Any]:
    hdr = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://zoan.space/llm-verification/",
        "X-Title": "llm-verification-suite102",
    }
    t0 = time.time()
    last_err = None
    status_code = None
    resp_json = None
    resp_text = None
    for attempt in range(3):
        try:
            r = session.post(OPENROUTER_URL, headers=hdr, json=job["body"], timeout=120)
            status_code = r.status_code
            if r.status_code == 200:
                resp_json = r.json()
                last_err = None
                break
            resp_text = r.text[:600]
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            # Hard 4xx (e.g., morph effort=none 400): don't retry
            break
        except Exception as ex:
            last_err = repr(ex)
            time.sleep(1.5 * (attempt + 1))
    dt = round(time.time() - t0, 3)

    # Save immutable record without repeating 10k prompt body text redundantly (store sha256 + prompt_id)
    prompt_text = job["body"]["messages"][0]["content"]
    rec: Dict[str, Any] = {
        "key": job_key(job),
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": job["model_id"],
        "tag": job["tag"],
        "is_control_1017": job["is_control_1017"],
        "block": job["block"],
        "prompt_id": job["prompt_id"],
        "rep": job["rep"],
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "prompt_chars": len(prompt_text),
        "request_params": {k: v for k, v in job["body"].items() if k != "messages"},
        "latency_s": dt,
        "http_status": status_code,
        "error": last_err,
        "error_text": resp_text if resp_json is None else None,
        "response": resp_json,
    }
    if "needle" in job:
        rec["needle"] = job["needle"]
        rec["depth"] = job["depth"]
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--meta-out", required=True, help="Output metadata JSON path (endpoints + prompts)")
    ap.add_argument("--workers", type=int, default=12, help="Concurrent endpoint workers")
    ap.add_argument("--only-tags", nargs="*", default=None, help="Optional subset of 1214 tags")
    args = ap.parse_args()

    api_key = Path(os.path.expanduser("~/.config/openrouter/api-key")).read_text().strip()
    eps_1214 = fetch_endpoints(MODEL_1214)
    eps_1017 = [e for e in fetch_endpoints(MODEL_1017) if e["tag"] in CONTROL_1017_TAGS]
    if args.only_tags:
        want = set(args.only_tags)
        eps_1214 = [e for e in eps_1214 if e["tag"] in want]

    # Persist prompt catalog & live endpoint snapshot
    prompt_catalog: Dict[str, str] = {}
    for pid, txt in BLOCK_A_PROMPTS + BLOCK_B_PROMPTS + BLOCK_B2_PROMPTS:
        prompt_catalog[pid] = txt
    for spec in BLOCK_C_SPECS:
        prompt_catalog[spec["id"]] = _make_10k_prompt(spec["seed"], spec["depth"], spec["needle"], spec["sector"], spec["topic"])

    meta = {
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_1214": MODEL_1214,
        "model_1017": MODEL_1017,
        "endpoints_1214": eps_1214,
        "endpoints_1017": eps_1017,
        "prompt_catalog": prompt_catalog,
        "block_c_specs": BLOCK_C_SPECS,
    }
    Path(args.meta_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.meta_out).write_text(json.dumps(meta, indent=2))

    # Load existing keys for resume
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                if r.get("http_status") == 200 or r.get("block") == "E_diag_effort_none":
                    done_keys.add(r["key"])
            except Exception:
                pass

    # Group jobs per endpoint so we don't hammer any single provider with huge concurrency
    per_endpoint_jobs: List[Tuple[str, List[Dict[str, Any]]]] = []
    for ep in eps_1214:
        js = [j for j in build_jobs_for_endpoint(ep, MODEL_1214, False) if job_key(j) not in done_keys]
        if js:
            per_endpoint_jobs.append((f"1214:{ep['tag']}", js))
    for ep in eps_1017:
        js = [j for j in build_jobs_for_endpoint(ep, MODEL_1017, True) if job_key(j) not in done_keys]
        if js:
            per_endpoint_jobs.append((f"1017:{ep['tag']}", js))

    total_jobs = sum(len(js) for _, js in per_endpoint_jobs)
    print(f"Suite 102 Wave 1: {len(eps_1214)} live 1214 endpoints + {len(eps_1017)} 1017 controls | {total_jobs} jobs pending ({len(done_keys)} already done)", flush=True)

    write_lock = threading.Lock()
    stats = {"ok": 0, "err": 0, "done": 0}
    t_start = time.time()

    def run_endpoint_queue(label: str, jobs: List[Dict[str, Any]]) -> None:
        sess = requests.Session()
        ok_n = 0
        err_n = 0
        for j in jobs:
            rec = run_job(j, api_key, sess)
            with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["done"] += 1
                if rec["http_status"] == 200:
                    stats["ok"] += 1
                    ok_n += 1
                else:
                    stats["err"] += 1
                    err_n += 1
                if stats["done"] % 50 == 0 or stats["done"] == total_jobs:
                    elapsed = time.time() - t_start
                    print(f"  [{elapsed:5.1f}s] progress {stats['done']}/{total_jobs} (ok={stats['ok']} err={stats['err']})", flush=True)
        print(f"  DONE {label:32s} ok={ok_n} err={err_n}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_endpoint_queue, lbl, js) for lbl, js in per_endpoint_jobs]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    print(f"Wave 1 COMPLETE in {time.time() - t_start:.1f}s | ok={stats['ok']} err={stats['err']} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
