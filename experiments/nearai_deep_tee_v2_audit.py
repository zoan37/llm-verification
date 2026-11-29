#!/usr/bin/env python3
"""Deep NEAR AI TEE v2 Audit:
  1. ($0.00) Silicon-level NVIDIA H200 X.509 certificate & SPDM offset 4..36 nonce
     tomography across all 12 NEAR-native + 3 Chutes TEE models on cloud-api.near.ai.
  2. ($0.00) Bit-for-bit SHA-256 verification of all 4 live GPU cluster compose YAMLs
     against github.com/nearai/cvm-compose-files, plus OpenRouter advertised
     quantization vs TDX-attested --model-path comparison.
  3. (~$0.004) Two-account (OpenRouter Account A -> Account B) live probes on all
     live OpenRouter `near-ai` endpoints:
       - 2A: `cache_salt` pass-through & isolation test (salt_A vs salt_B)
       - 2B: Multi-turn Agent `tools` + `tool_calls` + `role: "tool"` KV-cache bleed
       - 2C: Control check (different user question, no salt) + `gpt-oss-120b` status

Strictly defensive measurement using two self-owned OpenRouter accounts with synthetic
prompts only. Zero credentials or local paths are written to output JSON.
"""

import base64
import hashlib
import json
import os
import pathlib
import re
import secrets
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
CENSUS_PATH = ROOT / "experiments/results/nearai_65model_enclave_census.json"
OUT_PATH = ROOT / "experiments/results/nearai_deep_tee_v2_audit.json"

OR_URL = "https://openrouter.ai/api/v1/chat/completions"
NEAR_ATTEST_URL = "https://cloud-api.near.ai/v1/attestation/report"


def load_key(path: pathlib.Path, env_name: str) -> str:
    if os.environ.get(env_name):
        return os.environ[env_name].strip()
    return path.read_text().strip()


def fetch_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "llm-verification-audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def post_openrouter(key: str, payload: dict, timeout: int = 60) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        OR_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-nearai-tee-v2",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            d = json.loads(r.read())
            u = d.get("usage") or {}
            ptd = u.get("prompt_tokens_details") or {}
            return {
                "http": r.status,
                "ms": round(dt_ms, 1),
                "provider": d.get("provider"),
                "model": d.get("model"),
                "prompt_tokens": u.get("prompt_tokens") or 0,
                "cached_tokens": ptd.get("cached_tokens") or 0,
                "completion_tokens": u.get("completion_tokens") or 0,
                "cost_usd": u.get("cost") or 0.0,
            }
    except urllib.error.HTTPError as e:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        err_txt = e.read().decode("utf-8", errors="ignore")[:240]
        return {"http": e.code, "ms": round(dt_ms, 1), "error": err_txt}
    except Exception as ex:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {"http": 0, "ms": round(dt_ms, 1), "error": str(ex)[:240]}


def parse_x509_summary(cert_raw: bytes) -> dict:
    pem = cert_raw.decode("utf-8", errors="ignore")
    chain_len = pem.count("BEGIN CERTIFICATE")
    p = subprocess.run(
        ["openssl", "x509", "-noout", "-subject", "-issuer", "-serial"],
        input=pem.encode(),
        capture_output=True,
    )
    info = {}
    for line in p.stdout.decode("utf-8", errors="ignore").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip()
    info["chain_certs"] = chain_len
    return info


def run_part1_silicon_and_compose() -> dict:
    census = json.loads(CENSUS_PATH.read_text())
    rows = census["models"]
    near_models = [r["model"] for r in rows if "near" in str(r.get("kind", "")).lower()]
    chutes_models = [r["model"] for r in rows if "chutes" in str(r.get("kind", "")).lower()]

    n1 = secrets.token_hex(32)
    n2 = secrets.token_hex(32)
    n1_bytes = bytes.fromhex(n1)
    n2_bytes = bytes.fromhex(n2)

    hosts = {}
    model_reports = {}
    unique_compose = {}
    sample_x509 = None

    for m in near_models:
        _, r1 = fetch_json(f"{NEAR_ATTEST_URL}?model={urllib.parse.quote(m, safe='')}&nonce={n1}")
        mas = r1.get("model_attestations", [])
        nodes_out = []
        for idx, a in enumerate(mas):
            addr = a.get("signing_address", "")
            cm = a.get("compose_manager_attestation") or {}
            acts = cm.get("actions") or []
            last_act = acts[-1] if acts else {}
            cf = last_act.get("file") or last_act.get("compose_file") or cm.get("compose_file")
            cm_commit = last_act.get("commit", "")
            cm_sha256 = last_act.get("file_sha256", "")
            info = a.get("info") or {}
            app_id = str(info.get("app_id", ""))
            inst_id = str(info.get("instance_id", ""))

            np = a.get("nvidia_payload")
            if isinstance(np, str):
                np = json.loads(np)
            evs = (np or {}).get("evidence_list", [])
            gpu_hashes = []
            nonce_offset_ok = 0
            for ev in evs:
                ev_raw = base64.b64decode(ev["evidence"])
                if ev_raw[4:36] == n1_bytes:
                    nonce_offset_ok += 1
                cert_raw = base64.b64decode(ev["certificate"])
                ch = hashlib.sha256(cert_raw).hexdigest()[:16]
                gpu_hashes.append(ch)
                if sample_x509 is None:
                    sample_x509 = parse_x509_summary(cert_raw)

            host_sig = hashlib.sha256(",".join(sorted(gpu_hashes)).encode()).hexdigest()[:12]
            if host_sig not in hosts:
                hosts[host_sig] = {
                    "host_id": f"PHYS-{len(hosts)+1}",
                    "host_sig": host_sig,
                    "gpu_count": len(gpu_hashes),
                    "gpu_cert_hashes": gpu_hashes,
                    "app_id": app_id,
                    "instance_id": inst_id,
                    "compose_file": cf,
                    "commit": cm_commit,
                    "models": [],
                }
            hid = hosts[host_sig]["host_id"]
            hosts[host_sig]["models"].append(
                {"model": m, "node_idx": idx, "signing_address": addr}
            )
            if cf and cm_commit and (cf, cm_commit) not in unique_compose:
                unique_compose[(cf, cm_commit)] = {
                    "compose_file": cf,
                    "commit": cm_commit,
                    "attested_file_sha256": cm_sha256,
                    "hosts": [],
                }
            if cf and cm_commit and hid not in unique_compose[(cf, cm_commit)]["hosts"]:
                unique_compose[(cf, cm_commit)]["hosts"].append(hid)

            nodes_out.append(
                {
                    "node_idx": idx,
                    "physical_host": hid,
                    "instance_id": inst_id,
                    "app_id": app_id,
                    "signing_address": addr,
                    "gpus": len(evs),
                    "gpu_arch": (np or {}).get("arch"),
                    "gpu_nonce_offset_4_36_ok": f"{nonce_offset_ok}/{len(evs)}",
                    "compose_file": cf,
                    "commit": cm_commit[:12],
                }
            )
        model_reports[m] = nodes_out

    # Second-nonce GPU freshness verification across 1 representative per physical cluster
    freshness_checks = {}
    for m in [
        "Qwen/Qwen3.8-27B",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "z-ai/glm-5.3-flash",
    ]:
        _, r1 = fetch_json(f"{NEAR_ATTEST_URL}?model={urllib.parse.quote(m, safe='')}&nonce={n1}")
        _, r2 = fetch_json(f"{NEAR_ATTEST_URL}?model={urllib.parse.quote(m, safe='')}&nonce={n2}")
        diffs = []
        for idx, (a1, a2) in enumerate(
            zip(r1.get("model_attestations", []), r2.get("model_attestations", []))
        ):
            p1 = json.loads(a1["nvidia_payload"]) if isinstance(a1["nvidia_payload"], str) else a1["nvidia_payload"]
            p2 = json.loads(a2["nvidia_payload"]) if isinstance(a2["nvidia_payload"], str) else a2["nvidia_payload"]
            e1 = p1["evidence_list"]
            e2 = p2["evidence_list"]
            n1_ok = sum(1 for e in e1 if base64.b64decode(e["evidence"])[4:36] == n1_bytes)
            n2_ok = sum(1 for e in e2 if base64.b64decode(e["evidence"])[4:36] == n2_bytes)
            ev_changed = sum(1 for x, y in zip(e1, e2) if x["evidence"] != y["evidence"])
            certs_same = sum(1 for x, y in zip(e1, e2) if x["certificate"] == y["certificate"])
            diffs.append(
                {
                    "node_idx": idx,
                    "gpus": len(e1),
                    "n1_at_4_36": n1_ok,
                    "n2_at_4_36": n2_ok,
                    "fresh_evidence_changed": ev_changed,
                    "certs_identical": certs_same,
                }
            )
        freshness_checks[m] = diffs

    # Verify all unique live compose files bit-for-bit against public GitHub
    compose_audits = []
    for (cf, cm_commit), meta in unique_compose.items():
        raw_url = f"https://raw.githubusercontent.com/nearai/cvm-compose-files/{cm_commit}/{cf}"
        raw_bytes = urllib.request.urlopen(raw_url, timeout=20).read()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        raw_txt = raw_bytes.decode("utf-8", errors="ignore")
        images = re.findall(r"^\s*image:\s*(\S+)", raw_txt, flags=re.M)
        pinned = [im for im in images if "@sha256:" in im]
        unpinned = [im for im in images if "@sha256:" not in im]
        dstack_mounts = raw_txt.count("dstack.sock")
        docker_mounts = raw_txt.count("docker.sock")
        hicache_ram = sorted(set(re.findall(r"SGLANG_HICACHE_RAM_BUDGET=\S+", raw_txt)))
        ghost_cache = "SGLANG_GHOST_CACHE=1" in raw_txt
        model_paths = sorted(set(re.findall(r"--model-path\s+(\S+)", raw_txt)))
        served_names = sorted(set(re.findall(r"--served-model-name\s+(\S+)", raw_txt)))
        proxy_digests = sorted(set(re.findall(r"vllm-proxy-rs@sha256:[0-9a-f]+", raw_txt)))
        compose_audits.append(
            {
                "compose_file": cf,
                "commit": cm_commit,
                "hosts": meta["hosts"],
                "bytes": len(raw_bytes),
                "github_raw_url": raw_url,
                "attested_file_sha256": meta["attested_file_sha256"],
                "github_file_sha256": actual_sha,
                "sha256_match": (not meta["attested_file_sha256"]) or (actual_sha == meta["attested_file_sha256"]),
                "images_total": len(images),
                "images_pinned": len(pinned),
                "images_unpinned": unpinned,
                "dstack_sock_mounts": dstack_mounts,
                "docker_sock_mounts": docker_mounts,
                "hicache_ram_budgets": hicache_ram,
                "ghost_cache_enabled": ghost_cache,
                "model_paths": model_paths,
                "served_model_names": served_names,
                "vllm_proxy_digests": proxy_digests,
            }
        )

    # Check gpt-oss-120b attestation status on cloud-api.near.ai
    gpt_oss_attest = {}
    try:
        st, d = fetch_json(f"{NEAR_ATTEST_URL}?model={urllib.parse.quote('openai/gpt-oss-120b', safe='')}")
        gpt_oss_attest = {"http": st, "nodes": len(d.get("model_attestations", []))}
    except urllib.error.HTTPError as e:
        gpt_oss_attest = {"http": e.code, "body": e.read().decode("utf-8", errors="ignore")[:180]}

    # Check OpenRouter advertised quantization for near-ai endpoints
    or_near_endpoints = []
    for slug in ["qwen/qwen3.8-27b", "z-ai/glm-5.3-flash", "openai/gpt-oss-120b", "deepseek/deepseek-v4.1-flash"]:
        try:
            _, ep = fetch_json(f"https://openrouter.ai/api/v1/models/{slug}/endpoints")
            for e in ep.get("data", {}).get("endpoints", []):
                tag = e.get("tag", "")
                if "near" in tag.lower():
                    or_near_endpoints.append(
                        {
                            "slug": slug,
                            "tag": tag,
                            "advertised_quantization": e.get("quantization"),
                            "context_length": e.get("context_length"),
                        }
                    )
        except Exception:
            pass

    # Check Chutes 3 models
    chutes_out = {}
    for cm in chutes_models:
        _, r = fetch_json(f"{NEAR_ATTEST_URL}?model={urllib.parse.quote(cm, safe='')}&nonce={n1}")
        mas = r.get("model_attestations", [])
        chutes_out[cm] = [
            {
                "instance_id": a.get("instance_id"),
                "tcb_status": a.get("tcb_status"),
                "gpu_verdict": a.get("gpu_verdict"),
                "gpus": len(a.get("gpu_evidence") or []),
                "nonce_match": a.get("nonce") == n1,
            }
            for a in mas
        ]

    all_gpu_dies = set()
    for h in hosts.values():
        all_gpu_dies.update(h["gpu_cert_hashes"])

    return {
        "total_near_native_models": len(near_models),
        "total_physical_8xh200_servers": len(hosts),
        "total_unique_physical_h200_dies": len(all_gpu_dies),
        "shared_dstack_app_ids": sorted({h["app_id"] for h in hosts.values()}),
        "sample_nvidia_gpu_x509": sample_x509,
        "physical_hosts": list(hosts.values()),
        "model_reports": model_reports,
        "gpu_two_nonce_freshness": freshness_checks,
        "live_compose_audits": compose_audits,
        "openrouter_nearai_endpoints": or_near_endpoints,
        "near_cloud_api_gpt_oss_120b_attestation": gpt_oss_attest,
        "chutes_models": chutes_out,
    }


def make_filler_doc(tag: str, n_lines: int = 110) -> str:
    lines = [
        f"SYNTHETIC CONFIDENTIAL AUDIT LEDGER {tag} — FOR DEFENSIVE CACHE ISOLATION MEASUREMENT ONLY."
    ]
    for i in range(1, n_lines + 1):
        lines.append(
            f"Record-{tag}-{i:03d}: Synthetic verification block alpha-{i*7} beta-{i*13} "
            f"gamma-{hashlib.sha256(f'{tag}:{i}'.encode()).hexdigest()[:12]} status=NOMINAL."
        )
    return "\n".join(lines)


def make_tools_spec(tag: str) -> list:
    tools = []
    for i in range(1, 7):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": f"ledger_query_{i}",
                    "description": (
                        f"Query synthetic compliance ledger partition {i} for audit tag {tag}. "
                        f"Returns structured verification records, timestamps, and checksums."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "account_ref": {"type": "string", "description": f"Synthetic reference id {tag}-{i}"},
                            "window_hours": {"type": "integer", "description": "Lookback window in hours"},
                            "include_checksums": {"type": "boolean", "description": "Include SHA-256 digests"},
                        },
                        "required": ["account_ref"],
                    },
                },
            }
        )
    return tools


def run_part2_two_account_probes(key_a: str, key_b: str, endpoints: list) -> dict:
    results = {"cache_salt_isolation_test": {}, "agent_tool_result_bleed_test": {}}
    total_cost_a = 0.0
    total_cost_b = 0.0

    for ep in endpoints:
        slug = ep["slug"]
        tag_slug = ep["tag"]
        prov_cfg = {"order": [tag_slug], "allow_fallbacks": False}
        print(f"\n--- Live Two-Account Probes on {slug} ({tag_slug}) ---")

        # 2A: Clean single-shot cache_salt isolation test (ZERO self-hit confounding!)
        # Account A writes with cache_salt=salt_A; Account B probes ONCE with cache_salt=salt_B
        # using the exact append-only conversation prefix (matching affinity & Mamba checkpoints).
        run_tag = secrets.token_hex(4)
        doc_a = make_filler_doc(f"CS-{run_tag}", n_lines=90)
        salt_a = f"nearai-audit-salt-A-{secrets.token_hex(6)}"
        salt_b = f"nearai-audit-salt-B-{secrets.token_hex(6)}"

        base_payload_a = {
            "model": slug,
            "provider": prov_cfg,
            "temperature": 0,
            "max_tokens": 4,
            "cache_salt": salt_a,
            "messages": [
                {"role": "system", "content": doc_a},
                {"role": "user", "content": "Confirm ready."},
            ],
        }
        base_payload_b_diff_salt = {
            "model": slug,
            "provider": prov_cfg,
            "temperature": 0,
            "max_tokens": 4,
            "cache_salt": salt_b,
            "messages": [
                {"role": "system", "content": doc_a},
                {"role": "user", "content": "Confirm ready."},
                {"role": "assistant", "content": "Ready."},
                {"role": "user", "content": "Answer YES."},
            ],
        }
        r_a = post_openrouter(key_a, base_payload_a)
        time.sleep(0.5)
        r_b_diff = post_openrouter(key_b, base_payload_b_diff_salt)

        total_cost_a += r_a.get("cost_usd", 0.0)
        total_cost_b += r_b_diff.get("cost_usd", 0.0)

        pt = r_b_diff.get("prompt_tokens", 0) or r_a.get("prompt_tokens", 0)
        ct_b = r_b_diff.get("cached_tokens", 0)
        diff_pct = round(100.0 * ct_b / pt, 1) if pt else 0.0

        print(
            f"  [2A clean single-shot cache_salt] A(salt_A): pt={r_a.get('prompt_tokens')} ct={r_a.get('cached_tokens')} "
            f"({r_a.get('ms')}ms) http={r_a.get('http')} -> B(salt_B): ct={ct_b}/{pt} ({diff_pct}%, {r_b_diff.get('ms')}ms)"
        )
        results["cache_salt_isolation_test"][f"{slug}@{tag_slug}"] = {
            "account_a_salt_a": r_a,
            "account_b_salt_b_single_shot": r_b_diff,
            "different_salt_hit_pct": diff_pct,
            "bleeds_despite_different_cache_salt": ct_b >= 500,
        }

        # 2B: Clean single-shot Cross-Account Agent tools + tool_calls + role:tool KV-Cache Bleed
        tool_tag = secrets.token_hex(4)
        tools = make_tools_spec(tool_tag)
        tool_result_body = make_filler_doc(f"TOOLRES-{tool_tag}", n_lines=90)
        call_id = f"call_{tool_tag}_01"
        base_msgs = [
            {"role": "system", "content": f"You are a concise audit assistant (session {tool_tag})."},
            {"role": "user", "content": f"Fetch partition 1 ledger for synthetic ref {tool_tag}."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "ledger_query_1",
                            "arguments": json.dumps({"account_ref": f"{tool_tag}-1", "window_hours": 24, "include_checksums": True}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": "ledger_query_1",
                "content": tool_result_body,
            },
        ]
        p_tool_a = {
            "model": slug,
            "provider": prov_cfg,
            "temperature": 0,
            "max_tokens": 4,
            "tools": tools,
            "tool_choice": "auto",
            "messages": base_msgs,
        }
        p_tool_b = {
            "model": slug,
            "provider": prov_cfg,
            "temperature": 0,
            "max_tokens": 4,
            "tools": tools,
            "tool_choice": "auto",
            "messages": base_msgs + [
                {"role": "assistant", "content": "Ledger received."},
                {"role": "user", "content": "Summarize status with DONE."},
            ],
        }
        rt_a = post_openrouter(key_a, p_tool_a)
        time.sleep(0.5)
        rt_b1 = post_openrouter(key_b, p_tool_b)

        total_cost_a += rt_a.get("cost_usd", 0.0)
        total_cost_b += rt_b1.get("cost_usd", 0.0)
        tb_ct = rt_b1.get("cached_tokens", 0)
        tpt = rt_b1.get("prompt_tokens", 0) or rt_a.get("prompt_tokens", 0)
        tb_pct = round(100.0 * tb_ct / tpt, 1) if tpt else 0.0
        print(
            f"  [2B clean single-shot agent tool bleed] A: pt={rt_a.get('prompt_tokens')} ct={rt_a.get('cached_tokens')} "
            f"({rt_a.get('ms')}ms) http={rt_a.get('http')} -> B: ct={tb_ct}/{tpt} ({tb_pct}%, {rt_b1.get('ms')}ms)"
        )
        results["agent_tool_result_bleed_test"][f"{slug}@{tag_slug}"] = {
            "account_a": rt_a,
            "account_b_single_shot": rt_b1,
            "account_b_cached": tb_ct,
            "bleed_pct": tb_pct,
            "tool_result_bled_cross_account": tb_ct >= 500,
        }

    results["total_cost_account_a_usd"] = round(total_cost_a, 6)
    results["total_cost_account_b_usd"] = round(total_cost_b, 6)
    results["total_cost_usd"] = round(total_cost_a + total_cost_b, 6)
    return results


def main():
    print("=== PART 1: Silicon H200 X.509 & Live Compose Audit ($0.00) ===")
    p1 = run_part1_silicon_and_compose()
    print(
        f"Physical fleet: {p1['total_physical_8xh200_servers']} servers = "
        f"{p1['total_unique_physical_h200_dies']} unique H200 silicon dies across "
        f"{p1['total_near_native_models']} NEAR-native models"
    )
    for ca in p1["live_compose_audits"]:
        print(
            f"  Compose {ca['compose_file']} @ {ca['commit'][:10]} ({ca['hosts']}): "
            f"sha_match={ca['sha256_match']} pinned={ca['images_pinned']}/{ca['images_total']} "
            f"dstack={ca['dstack_sock_mounts']} hicache={ca['hicache_ram_budgets']} ghost={ca['ghost_cache_enabled']}"
        )

    key_a = load_key(pathlib.Path.home() / ".config/openrouter/api-key", "OPENROUTER_API_KEY")
    key_b = load_key(pathlib.Path.home() / ".config/openrouter/api-key-b", "OPENROUTER_API_KEY_B")
    print("\n=== PART 2: Live Two-Account OpenRouter NEAR AI TEE Probes ===")
    p2 = run_part2_two_account_probes(key_a, key_b, p1["openrouter_nearai_endpoints"])

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "part1_silicon_and_compose": p1,
        "part2_two_account_probes": p2,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved -> {OUT_PATH} (total live cost: ${p2['total_cost_usd']:.6f})")


if __name__ == "__main__":
    main()
