#!/usr/bin/env python3
"""Suite 102 Wave 2 — Fresh Out-of-Sample Confirmatory Collector ($2 on mbp).

Zero-selection-bias confirmatory replication using completely UNSEEN prompts
(zero overlap with Wave 1) targeting:
- The 3 Wave 1 Holm-flagged outliers: `relace/prime`, `relace/fp4`, `featherless/fp8`
- 4 matched honest Wave 1 controls: `deepseek`, `parasail/fp8`, `primeintellect`, `deepinfra/fp8`
- Newly-joined interesting hardware/tier routes: `tenstorrent/fp8`, `fireworks/ultrafast`

Per endpoint:
- 24 brand-new short T=0 prompts (128 tok)
- 12 brand-new short T=1.0 prompts (160 tok)
- 6 brand-new ~22k long-context T=0 prompts (192 tok, unique needles at 15%-90% depth)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

MODEL_1214 = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

WAVE2_TARGETS = [
    "relace/prime",
    "relace/fp4",
    "featherless/fp8",
    "deepseek",
    "parasail/fp8",
    "primeintellect",
    "deepinfra/fp8",
    "tenstorrent/fp8",
    "fireworks/ultrafast",
]

W2_SHORT_T0: List[Tuple[str, str]] = [
    ("w2a00_bplus", "Explain the structural differences between B-trees and B+ trees, focusing on leaf-node linked lists, range scan efficiency, and fanout per disk page."),
    ("w2a01_dijkstra", "Write a clean Python implementation of Dijkstra's shortest-path algorithm using heapq with lazy deletion, and explain why negative edge weights break its greedy invariant."),
    ("w2a02_paxos", "Walk through Phase 1 (Prepare/Promise) and Phase 2 (Accept/Accepted) of single-decree Paxos and explain how majority quorum intersection guarantees safety."),
    ("w2a03_virtmem", "Explain how a 4-level x86-64 page table translates a 48-bit virtual address, how the TLB caches translations, and what happens during a copy-on-write page fault."),
    ("w2a04_quic", "Explain how QUIC eliminates TCP head-of-line blocking across multiplexed streams and how connection IDs allow seamless migration from Wi-Fi to cellular networks."),
    ("w2a05_ed25519", "Explain why Ed25519 uses deterministic nonce derivation from a hash of the private key prefix and message rather than a runtime random number generator."),
    ("w2a06_jit", "Contrast trace-based JIT compilation with method-based JIT compilation, highlighting polymorphic inline caches and deoptimization guards."),
    ("w2a07_svd", "State the Singular Value Decomposition of a real m-by-n matrix and explain how truncating to the top k singular values gives the best rank-k Frobenius norm approximation."),
    ("w2a08_json_inv", "Output a valid JSON object (no markdown fences) representing an inventory ledger with 3 warehouses, each holding 2 SKUs with fields sku, qty, and unit_cost_cents, whose grand total value equals exactly 100000 cents."),
    ("w2a09_branch", "Explain how a TAGE branch predictor combines bimodal base tables with geometrically indexed tagged tables to capture long global branch history."),
    ("w2a10_kdf", "Explain why password hashing requires a memory-hard KDF like Argon2id instead of iterated SHA-256, contrasting side-channel resistance in Argon2i versus Argon2d."),
    ("w2a11_dna_rep", "Explain why DNA polymerase synthesizes the leading strand continuously while the lagging strand requires RNA primers, Okazaki fragments, and DNA ligase."),
    ("w2a12_fft", "Derive the radix-2 Cooley-Tukey butterfly step that reduces an N-point Discrete Fourier Transform from O(N^2) to O(N log N) operations."),
    ("w2a13_zfs", "Explain how copy-on-write Merkle trees in ZFS detect silent bit rot during reads and how scrub repairs corrupted blocks from redundant mirrors or RAID-Z parity."),
    ("w2a14_http2", "Explain how HPACK header compression in HTTP/2 prevents CRIME-style side-channel attacks using static tables, dynamic tables, and canonical Huffman coding."),
    ("w2a15_markov", "State the conditions under which a finite-state discrete-time Markov chain has a unique stationary distribution and converges to it from any starting state."),
    ("w2a16_epoll", "Explain the internal red-black tree and ready list used by Linux epoll, and why epoll scales in O(active fds) rather than O(total watched fds) like poll."),
    ("w2a17_lsm_bloom", "Explain how per-SSTable Bloom filters and fence pointers reduce point-lookup read amplification in RocksDB-style LSM trees."),
    ("w2a18_kalman", "Write out the predict and update equations of a linear discrete-time Kalman filter and explain the intuition behind the Kalman gain matrix."),
    ("w2a19_wasm", "Explain how WebAssembly linear memory bounds checking and structured control flow enable sandboxed near-native execution without relying on OS page faults alone."),
    ("w2a20_chord", "Explain how a Chord DHT uses finger tables of size O(log N) to route key lookups in O(log N) hops around an identifier ring."),
    ("w2a21_reed_muller", "Contrast Hamming codes with BCH codes in terms of minimum distance, syndrome decoding, and multi-bit error correction capability."),
    ("w2a22_c_aliasing", "Explain strict aliasing rules in C, why type punning through unrelated pointer casts invokes undefined behavior, and why memcpy is the portable idiom."),
    ("w2a23_thermo_carnot", "Explain why no heat engine operating between two thermal reservoirs can exceed Carnot efficiency, sketching the contradiction with the Clausius statement of the second law."),
]

W2_SHORT_T1: List[Tuple[str, str]] = [
    ("w2b00_lighthouse", "Write a crisp 150-word description of a coastal lighthouse keeper inspecting the Fresnel lens mechanism just before fog rolls in at dusk."),
    ("w2b01_bridges", "Compare suspension bridges and cable-stayed bridges in terms of load paths, anchorage forces, aerodynamic flutter mitigation, and practical span lengths."),
    ("w2b02_hll", "Explain how HyperLogLog estimates cardinality using harmonic means of leading-zero runs across m registers, and why small-range linear counting correction is needed."),
    ("w2b03_silkroad", "Discuss how caravanserai networks, bills of exchange, and seasonal monsoon winds shaped long-distance Afro-Eurasian trade around 1200 CE."),
    ("w2b04_prob_dice", "You roll three fair six-sided dice. Compute the exact probability that the maximum face shown equals 5, showing the counting steps clearly."),
    ("w2b05_nvme", "Explain how NVMe submission and completion queues over PCIe lanes eliminate the single-lock bottleneck of legacy AHCI/SATA storage controllers."),
    ("w2b06_glacier", "Explain how basal sliding, internal ice deformation, and subglacial meltwater pressure govern the flow speed of an outlet glacier."),
    ("w2b07_clearing", "Explain how a central clearing counterparty reduces bilateral counterparty risk in derivatives markets through multilateral netting and variation margin."),
    ("w2b08_battery", "Explain the formation and role of the solid electrolyte interphase layer on a graphite anode during the first charge cycles of a lithium-ion cell."),
    ("w2b09_optics", "Explain how anti-reflective thin-film coatings on camera lenses use destructive interference and quarter-wavelength thickness to suppress reflections."),
    ("w2b10_gossip", "Explain how SWIM failure detection separates suspicion states from direct probing and uses piggybacked membership updates to bound false positives."),
    ("w2b11_pulsar", "Explain why millisecond pulsars spin hundreds of times per second after accretion spin-up and how pulsar timing arrays search for nanohertz gravitational waves."),
]


def _make_w2_long(seed: int, depth_frac: float, needle: str, sector: str, topic: str) -> str:
    rng = random.Random(seed)
    nodes = ["ingest-a", "ingest-b", "compute-01", "compute-02", "vault-west", "vault-east", "broker-01", "edge-gw"]
    states = ["HEALTHY", "ACTIVE", "SYNC", "READY", "NOMINAL"]
    n_lines = 340
    needle_idx = max(10, min(n_lines - 10, int(n_lines * depth_frac)))
    lines = [
        f"You are auditing an archival incident log for facility {sector}.",
        "Locate the single VERIFY_KEY line, output `KEY: <value>` on line 1, then write a 160-word engineering explanation of " + topic,
        "",
        "START ARCHIVE",
    ]
    for i in range(n_lines):
        if i == needle_idx:
            lines.append(
                f"[2026-12-14T{12 + (i // 60):02d}:{i % 60:02d}:42Z] "
                f"facility={sector} node=audit-core state=VERIFY_KEY value={needle} "
                f"crc={rng.randint(100000,999999)} msg=Confirmatory checkpoint sealed."
            )
        else:
            lines.append(
                f"[2026-12-14T{12 + (i // 60):02d}:{i % 60:02d}:{(i * 11) % 60:02d}Z] "
                f"id={i:04d} facility={sector} node={nodes[rng.randrange(len(nodes))]} "
                f"state={states[rng.randrange(len(states))]} rtt_ms={rng.uniform(0.8, 39.5):.2f} "
                f"inflight={rng.randint(1, 96)} bytes_in={rng.randint(500, 99000)} bytes_out={rng.randint(400, 95000)}"
            )
    lines.append("END ARCHIVE")
    lines.append(f"Line 1 must be `KEY: <VERIFY_KEY value>` for {sector}, followed by a 160-word technical explanation of {topic}")
    return "\n".join(lines)


W2_LONG_SPECS = [
    {"id": "w2c00_t0_d15", "seed": 20201, "depth": 0.15, "needle": "ORION-8412-DELTA", "sector": "vanguard-1",
     "topic": "how token-bucket and leaky-bucket rate limiters differ in handling burst traffic."},
    {"id": "w2c01_t0_d35", "seed": 20202, "depth": 0.35, "needle": "CIPHER-5190-NEBULA", "sector": "vanguard-2",
     "topic": "how two-phase commit can block during coordinator failure and how three-phase commit attempts to address it."},
    {"id": "w2c02_t0_d55", "seed": 20203, "depth": 0.55, "needle": "PRISM-6724-SOLSTICE", "sector": "vanguard-3",
     "topic": "how speculative execution side channels like Spectre exploit branch prediction and cache timing."},
    {"id": "w2c03_t0_d72", "seed": 20204, "depth": 0.72, "needle": "VERTEX-3098-AURORA", "sector": "vanguard-4",
     "topic": "how columnar formats like Apache Parquet use dictionary encoding and row-group statistics to speed up analytical scans."},
    {"id": "w2c04_t0_d85", "seed": 20205, "depth": 0.85, "needle": "ZENITH-9514-COMET", "sector": "vanguard-5",
     "topic": "how DNSSEC chains trust from the root zone down to authoritative records using RRSIG and DS records."},
    {"id": "w2c05_t0_d92", "seed": 20206, "depth": 0.92, "needle": "TITAN-1287-PULSE", "sector": "vanguard-6",
     "topic": "how RDMA over Converged Ethernet uses priority flow control and ECN to minimize packet drops in lossless fabrics."},
]


def fetch_endpoints() -> Dict[str, Dict[str, Any]]:
    req = urllib.request.Request(
        f"https://openrouter.ai/api/v1/models/{MODEL_1214}/endpoints",
        headers={"User-Agent": "llmverify-suite102-w2/1.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as r:
        eps = json.loads(r.read().decode())["data"]["endpoints"]
    return {e["tag"]: e for e in eps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta-out", required=True)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--targets", default="", help="Optional comma-separated override of endpoint tags")
    args = ap.parse_args()

    api_key = Path(os.path.expanduser("~/.config/openrouter/api-key")).read_text().strip()
    ep_map = fetch_endpoints()
    prompt_catalog: Dict[str, str] = {}
    for pid, txt in W2_SHORT_T0 + W2_SHORT_T1:
        prompt_catalog[pid] = txt
    for spec in W2_LONG_SPECS:
        prompt_catalog[spec["id"]] = _make_w2_long(spec["seed"], spec["depth"], spec["needle"], spec["sector"], spec["topic"])

    req_targets = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else WAVE2_TARGETS
    targets = [t for t in req_targets if t in ep_map]
    Path(args.meta_out).write_text(json.dumps({
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "targets": targets,
        "endpoints_1214": [ep_map[t] for t in targets],
        "prompt_catalog": prompt_catalog,
        "w2_long_specs": W2_LONG_SPECS,
    }, indent=2))

    out_path = Path(args.out)
    done_keys = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("http_status") == 200:
                    done_keys.add(r["key"])

    per_ep: List[Tuple[str, List[Dict[str, Any]]]] = []
    for tag in targets:
        ep = ep_map[tag]
        sp = set(ep.get("supported_parameters") or [])
        has_lp = "logprobs" in sp and "top_logprobs" in sp
        tlp = 5 if tag.startswith("fireworks") else 20

        def samp(temp: float) -> Dict[str, Any]:
            d: Dict[str, Any] = {"temperature": temp}
            if temp > 0.0:
                if "top_p" in sp: d["top_p"] = 1.0
                if "top_k" in sp: d["top_k"] = 0
                if "min_p" in sp: d["min_p"] = 0.0
                if "frequency_penalty" in sp: d["frequency_penalty"] = 0.0
                if "presence_penalty" in sp: d["presence_penalty"] = 0.0
                if "repetition_penalty" in sp: d["repetition_penalty"] = 1.0
            if has_lp:
                d["logprobs"] = True
                d["top_logprobs"] = tlp
            return d

        jobs = []
        for pid, txt in W2_SHORT_T0:
            k = f"{MODEL_1214}|{tag}|W2_A_short_t0|{pid}|0"
            if k not in done_keys:
                jobs.append({"key": k, "tag": tag, "block": "W2_A_short_t0", "prompt_id": pid, "body": {
                    "model": MODEL_1214, "messages": [{"role": "user", "content": txt}],
                    "max_tokens": 128, "reasoning": {"enabled": False},
                    "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False}, **samp(0.0),
                }})
        for pid, txt in W2_SHORT_T1:
            k = f"{MODEL_1214}|{tag}|W2_B_short_t1|{pid}|0"
            if k not in done_keys:
                jobs.append({"key": k, "tag": tag, "block": "W2_B_short_t1", "prompt_id": pid, "body": {
                    "model": MODEL_1214, "messages": [{"role": "user", "content": txt}],
                    "max_tokens": 160, "reasoning": {"enabled": False},
                    "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False}, **samp(1.0),
                }})
        for spec in W2_LONG_SPECS:
            pid = spec["id"]
            k = f"{MODEL_1214}|{tag}|W2_C_long22k_t0|{pid}|0"
            if k not in done_keys:
                jobs.append({"key": k, "tag": tag, "block": "W2_C_long22k_t0", "prompt_id": pid, "needle": spec["needle"], "body": {
                    "model": MODEL_1214, "messages": [{"role": "user", "content": prompt_catalog[pid]}],
                    "max_tokens": 192, "reasoning": {"enabled": False},
                    "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False}, **samp(0.0),
                }})
        if jobs:
            per_ep.append((tag, jobs))

    total = sum(len(js) for _, js in per_ep)
    print(f"Suite 102 Wave 2 Confirmatory: {len(targets)} targets | {total} jobs pending", flush=True)
    lock = threading.Lock()
    st = {"done": 0, "ok": 0, "err": 0}
    t0 = time.time()

    def worker(tag: str, jobs: List[Dict[str, Any]]) -> None:
        sess = requests.Session()
        hdr = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        ok_n = err_n = 0
        for j in jobs:
            ts0 = time.time()
            sc, rj, rt, err = None, None, None, None
            for att in range(3):
                try:
                    r = sess.post(OPENROUTER_URL, headers=hdr, json=j["body"], timeout=120)
                    sc = r.status_code
                    if sc == 200:
                        rj = r.json(); err = None; break
                    rt = r.text[:400]
                    if sc in (429, 500, 502, 503, 504):
                        time.sleep(1.5 * (att + 1)); continue
                    break
                except Exception as ex:
                    err = repr(ex); time.sleep(1.5 * (att + 1))
            rec = {
                "key": j["key"], "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "model_id": MODEL_1214, "tag": tag, "is_control_1017": False,
                "block": j["block"], "prompt_id": j["prompt_id"], "rep": 0,
                "request_params": {k: v for k, v in j["body"].items() if k != "messages"},
                "latency_s": round(time.time() - ts0, 3), "http_status": sc,
                "error": err, "error_text": rt if rj is None else None, "response": rj,
            }
            if "needle" in j:
                rec["needle"] = j["needle"]
            with lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                st["done"] += 1
                if sc == 200: st["ok"] += 1; ok_n += 1
                else: st["err"] += 1; err_n += 1
                if st["done"] % 50 == 0 or st["done"] == total:
                    print(f"  [{time.time()-t0:5.1f}s] {st['done']}/{total} ok={st['ok']} err={st['err']}", flush=True)
        print(f"  DONE W2 {tag:24s} ok={ok_n} err={err_n}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(worker, t, js) for t, js in per_ep]):
            f.result()
    print(f"Wave 2 COMPLETE in {time.time()-t0:.1f}s ok={st['ok']} err={st['err']}", flush=True)


if __name__ == "__main__":
    main()
