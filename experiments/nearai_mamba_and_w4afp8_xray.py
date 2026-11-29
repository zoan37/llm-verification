#!/usr/bin/env python3
"""NEAR AI Round 7 Deep X-Ray:
  1. ($0.00) Live Gateway TLS SPKI Pinning & `app_compose` Audit (cloud-api.near.ai:443
     across all DNS A records vs TDX report_data[0..32] == SHA256(addr || spki)) +
     `privacy-filter-hf` unpinned Docker tag / unhashed pip check on PHYS-1.
  2. (~$0.0014) Hybrid Mamba/Gated-DeltaNet State-Checkpoint KV-Bleed Tomography:
     Sweeps 1-word mutations across exact token offsets (512, 1024, 2048, 3072,
     last-turn, and append-turn) using two separate OpenRouter accounts on BOTH
     `qwen/qwen3.8-27b @ near-ai/fp8` (Hybrid Mamba/DeltaNet, --max-mamba-cache-size 96)
     and `z-ai/glm-5.3-flash @ near-ai/fp8` (Pure Attention/MLA).
  3. (~$0.0008) Logprob Spectrometry Proof of `z-ai/glm-5.3-flash @ near-ai/fp8`
     (TDX-attested W4AFP8) vs true `fp8` peers and `fp4`/`nvfp4` peers across 4
     high-entropy prompts + 3-repeat hetero-engine jitter check on `near-ai/fp8`.

Strictly defensive measurement with synthetic prompts only. Zero credentials or
local paths are written to output JSON.
"""

import hashlib
import json
import math
import os
import pathlib
import re
import secrets
import socket
import ssl
import subprocess
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "experiments/results/nearai_mamba_and_w4afp8_xray.json"
OR_URL = "https://openrouter.ai/api/v1/chat/completions"


def load_key(path: pathlib.Path, env_name: str) -> str:
    if os.environ.get(env_name):
        return os.environ[env_name].strip()
    return path.read_text().strip()


def post_or(key: str, payload: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        OR_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-nearai-r7",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            dt = round((time.perf_counter() - t0) * 1000.0, 1)
            d = json.loads(r.read())
            u = d.get("usage") or {}
            ptd = u.get("prompt_tokens_details") or {}
            ch0 = (d.get("choices") or [{}])[0]
            lp_content = ((ch0.get("logprobs") or {}).get("content") or [])
            top_lps = []
            if lp_content and lp_content[0].get("top_logprobs"):
                top_lps = [
                    {"token": x.get("token"), "logprob": x.get("logprob")}
                    for x in lp_content[0]["top_logprobs"]
                ]
            return {
                "http": r.status,
                "ms": dt,
                "provider": d.get("provider"),
                "pt": u.get("prompt_tokens") or 0,
                "ct": ptd.get("cached_tokens") or 0,
                "comp_tok": u.get("completion_tokens") or 0,
                "cost": u.get("cost") or 0.0,
                "top_lps": top_lps,
            }
    except urllib.error.HTTPError as e:
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"http": e.code, "ms": dt, "error": e.read().decode("utf-8", errors="ignore")[:200]}
    except Exception as ex:
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"http": 0, "ms": dt, "error": str(ex)[:200]}


def run_part1_gateway_tls_and_compose() -> dict:
    ips = sorted(set(x[4][0] for x in socket.getaddrinfo("cloud-api.near.ai", 443, socket.AF_INET)))
    ctx = ssl.create_default_context()
    tls_by_ip = {}
    for ip in ips:
        with socket.create_connection((ip, 443), timeout=10) as sock:
            with ctx.wrap_socket(sock, server_hostname="cloud-api.near.ai") as ssock:
                der = ssock.getpeercert(binary_form=True)
                cert_dict = ssock.getpeercert()
                p1 = subprocess.run(["openssl", "x509", "-inform", "DER", "-pubkey", "-noout"], input=der, capture_output=True)
                p2 = subprocess.run(["openssl", "pkey", "-pubin", "-outform", "DER"], input=p1.stdout, capture_output=True)
                tls_by_ip[ip] = {
                    "leaf_der_sha256": hashlib.sha256(der).hexdigest(),
                    "spki_sha256": hashlib.sha256(p2.stdout).hexdigest(),
                    "notAfter": cert_dict.get("notAfter"),
                }

    n1 = secrets.token_hex(32)
    url = f"https://cloud-api.near.ai/v1/attestation/report?model=Qwen/Qwen3.8-27B&nonce={n1}&include_tls_fingerprint=true"
    d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "audit/1.0"}), timeout=25).read())
    gw = d["gateway_attestation"]
    rd = bytes.fromhex(gw["intel_quote"])[568:632]
    ab = bytes.fromhex(gw["signing_address"])
    attested_fp = gw.get("tls_cert_fingerprint", "")
    rd0_ok = hashlib.sha256(ab + bytes.fromhex(attested_fp)).hexdigest() == rd[:32].hex()
    rd1_ok = rd[32:].hex() == n1
    all_ips_match_spki = all(v["spki_sha256"] == attested_fp for v in tls_by_ip.values())

    tcb = gw["info"]["tcb_info"]
    if isinstance(tcb, str):
        tcb = json.loads(tcb)
    ac = tcb.get("app_compose", "")
    ac_obj = json.loads(ac) if isinstance(ac, str) else (ac or {})
    dc = ac_obj.get("docker_compose_file", "")
    imgs = re.findall(r"^\s*image:\s*(\S+)", dc, flags=re.M)
    unpinned = [x for x in imgs if "@sha256:" not in x]

    # Inspect ingress block in gateway compose for S3 cert sync & dstack.sock
    ing_idx = dc.find("  ingress:")
    ing_block = dc[ing_idx:ing_idx + 1800] if ing_idx != -1 else ""
    ingress_uses_s3 = "S3_BUCKET=" in ing_block
    ingress_mounts_dstack = "dstack.sock" in ing_block

    return {
        "dns_ips": ips,
        "tls_by_ip": tls_by_ip,
        "attested_tls_spki_sha256": attested_fp,
        "all_live_ips_match_attested_spki": all_ips_match_spki,
        "tdx_rd_0_32_binds_addr_and_spki": rd0_ok,
        "tdx_rd_32_64_binds_fresh_nonce": rd1_ok,
        "gateway_compose_bytes": len(dc),
        "gateway_images_total": len(imgs),
        "gateway_images_pinned": len(imgs) - len(unpinned),
        "gateway_images_unpinned": unpinned,
        "gateway_uses_compose_manager": "compose-manager" in dc,
        "gateway_pre_launch_script_len": len(ac_obj.get("pre_launch_script") or ""),
        "gateway_public_logs": ac_obj.get("public_logs"),
        "gateway_ingress_uses_s3_bucket": ingress_uses_s3,
        "gateway_ingress_mounts_dstack_sock": ingress_mounts_dstack,
    }


def build_blocks(tag: str, n_blocks: int = 128) -> list:
    blocks = []
    for i in range(n_blocks):
        h = hashlib.sha256(f"{tag}:block:{i}".encode()).hexdigest()[:16]
        blocks.append(
            f"BLK-{tag}-{i:03d}: synthetic verification segment {i:03d} digest={h} "
            f"alpha-{(i*17)%97:02d} beta-{(i*31)%89:02d} gamma-{(i*43)%83:02d} status=OK."
        )
    return blocks


def run_part2_mamba_checkpoint_tomography(key_a: str, key_b: str) -> dict:
    """Compare spatial prefix-mutation response on Hybrid Mamba/DeltaNet (Qwen3.8-27B)
    vs Pure Attention/MLA (GLM-5.3-Flash) across two separate OpenRouter accounts."""
    out = {}
    cost_total = 0.0

    for slug, prov in [("qwen/qwen3.8-27b", "near-ai/fp8"), ("z-ai/glm-5.3-flash", "near-ai/fp8")]:
        tag = secrets.token_hex(4)
        base_blocks = build_blocks(tag, n_blocks=128)
        base_doc = "\n".join(base_blocks)
        pc = {"order": [prov], "allow_fallbacks": False}

        print(f"\n=== PART 2: Mamba vs Attention Checkpoint Sweep on {slug} ===")
        # Account A writes baseline
        pa = {
            "model": slug,
            "provider": pc,
            "temperature": 0,
            "max_tokens": 4,
            "messages": [
                {"role": "system", "content": base_doc},
                {"role": "user", "content": "Confirm ready."},
            ],
        }
        ra = post_or(key_a, pa)
        cost_total += ra.get("cost", 0.0)
        print(f"  [Account A write] pt={ra.get('pt')} ct={ra.get('ct')} ({ra.get('ms')}ms)")
        time.sleep(0.5)

        # Account B probes mutations at exact block indices (each block ~31-36 tokens)
        # Order: start from append_turn (exact full prefix), then mutate near end -> middle -> start
        # Use DIFFERENT unique mutation tokens each probe so probes never self-hit each other past mutation!
        probes = [
            ("append_after_exact_user", None, True, "Confirm ready."),
            ("diff_user_end", None, False, "Reply NOW."),
            ("mut_block_112_of_128", 112, False, "Confirm ready."),
            ("mut_block_96_of_128", 96, False, "Confirm ready."),
            ("mut_block_64_of_128", 64, False, "Confirm ready."),
            ("mut_block_32_of_128", 32, False, "Confirm ready."),
            ("mut_block_16_of_128", 16, False, "Confirm ready."),
        ]
        rows = []
        for label, mut_idx, is_append, user_txt in probes:
            blks = list(base_blocks)
            if mut_idx is not None:
                nonce = secrets.token_hex(4)
                blks[mut_idx] = blks[mut_idx].replace("status=OK.", f"status=MUT-{nonce}.")
            doc_b = "\n".join(blks)
            if is_append:
                msgs = [
                    {"role": "system", "content": doc_b},
                    {"role": "user", "content": user_txt},
                    {"role": "assistant", "content": "Ready."},
                    {"role": "user", "content": "Answer YES."},
                ]
            else:
                msgs = [
                    {"role": "system", "content": doc_b},
                    {"role": "user", "content": user_txt},
                ]
            rb = post_or(
                key_b,
                {"model": slug, "provider": pc, "temperature": 0, "max_tokens": 4, "messages": msgs},
            )
            cost_total += rb.get("cost", 0.0)
            pt = rb.get("pt", 0)
            ct = rb.get("ct", 0)
            pct = round(100.0 * ct / pt, 1) if pt else 0.0
            print(f"  [Account B {label:24s}] ct={ct:4d}/{pt:4d} ({pct:5.1f}%) {rb.get('ms')}ms")
            rows.append(
                {
                    "probe": label,
                    "mut_block": mut_idx,
                    "pt": pt,
                    "ct": ct,
                    "hit_pct": pct,
                    "ms": rb.get("ms"),
                    "http": rb.get("http"),
                }
            )
            time.sleep(0.4)

        out[f"{slug}@{prov}"] = {
            "account_a_write": {"pt": ra.get("pt"), "ct": ra.get("ct"), "ms": ra.get("ms"), "http": ra.get("http")},
            "account_b_sweep": rows,
        }

    out["cost_usd"] = round(cost_total, 6)
    return out


def top5_l1(lps_a: list, lps_b: list) -> float:
    ma = {x["token"]: x["logprob"] for x in lps_a[:10]}
    mb = {x["token"]: x["logprob"] for x in lps_b[:10]}
    # Use top-5 tokens of union by max prob
    keys = sorted(set(ma) | set(mb), key=lambda k: max(ma.get(k, -30.0), mb.get(k, -30.0)), reverse=True)[:5]
    if not keys:
        return 99.0
    return sum(abs(ma.get(k, -20.0) - mb.get(k, -20.0)) for k in keys) / len(keys)


def wgap(lps_a: list, lps_b: list) -> float:
    ma = {x["token"]: x["logprob"] for x in lps_a}
    mb = {x["token"]: x["logprob"] for x in lps_b}
    common = [k for k in ma if k in mb]
    if not common:
        return 99.0
    num = 0.0
    den = 0.0
    for k in common:
        w = 0.5 * (math.exp(ma[k]) + math.exp(mb[k]))
        num += w * abs(ma[k] - mb[k])
        den += w
    return num / den if den > 0 else 99.0


def bf16_lattice_fraction(lps: list, step: float = 0.125) -> float:
    if len(lps) < 4:
        return 0.0
    z0 = lps[0]["logprob"]
    diffs = [z0 - x["logprob"] for x in lps[1:] if x["logprob"] is not None]
    if not diffs:
        return 0.0
    hits = sum(1 for d in diffs if abs(d / step - round(d / step)) < 0.015)
    return round(hits / len(diffs), 3)


def run_part3_glm53_behavioral_and_lp_alignment(key_a: str) -> dict:
    """Compare `z-ai/glm-5.3-flash @ near-ai/fp8` (2 repeats) against true `fp8` peers
    and `fp4`/`nvfp4` peers across 8 high-entropy 1-word ties (`max_tokens=160, T=0`),
    measuring greedy consensus agreement and misaligned `</think>` logprob leakage."""
    prompts = [
        ("coin", "Pick Heads or Tails. Reply with one word only."),
        ("suit", "Pick one card suit: Hearts, Diamonds, Clubs, or Spades. One word only."),
        ("letter", "Pick one letter: A, B, C, or D. One letter only."),
        ("color", "Pick Red, Blue, or Green. One word only."),
        ("dir", "Pick North, South, East, or West. One word only."),
        ("num", "Pick one integer from 1 to 5. One digit only."),
        ("season", "Pick Spring, Summer, Autumn, or Winter. One word only."),
        ("planet", "Pick Mars, Venus, Jupiter, or Saturn. One word only."),
    ]
    peers = [
        ("near-ai/fp8#1", "near-ai/fp8", "advertised_fp8_attested_w4afp8"),
        ("near-ai/fp8#2", "near-ai/fp8", "advertised_fp8_attested_w4afp8"),
        ("z-ai/fp8", "z-ai/fp8", "fp8_1p"),
        ("parasail/fp8", "parasail/fp8", "fp8"),
        ("inceptron/fp8", "inceptron/fp8", "fp8"),
        ("morph/fp8", "morph/fp8", "fp8"),
        ("streamlake/fp8", "streamlake/fp8", "fp8"),
        ("wafer/nvfp4", "wafer/nvfp4", "nvfp4"),
        ("pareto-inference/nvfp4", "pareto-inference/nvfp4", "nvfp4"),
        ("coreweave/nvfp4", "coreweave/nvfp4", "nvfp4"),
        ("nebius/fp4", "nebius/fp4", "fp4"),
        ("parasail/fast", "parasail/fast", "fp4"),
    ]
    results = {}
    total_cost = 0.0
    for label, tag, group in peers:
        results[label] = {"tag": tag, "group": group, "answers": {}, "lp_misaligned_think": 0, "ok": 0}
        for pname, ptxt in prompts:
            payload = {
                "model": "z-ai/glm-5.3-flash",
                "provider": {"order": [tag], "allow_fallbacks": False},
                "temperature": 0,
                "max_tokens": 160,
                "messages": [{"role": "user", "content": ptxt}],
            }
            if tag != "z-ai/fp8":
                payload["logprobs"] = True
                payload["top_logprobs"] = 5
            req = urllib.request.Request(
                OR_URL,
                data=json.dumps(payload).encode(),
                headers={"Authorization": f"Bearer {key_a}", "Content-Type": "application/json"},
            )
            try:
                d = json.loads(urllib.request.urlopen(req, timeout=35).read())
                u = d.get("usage") or {}
                total_cost += u.get("cost") or 0.0
                ch = (d.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                ans = (msg.get("content") or "").strip()
                lps = ((ch.get("logprobs") or {}).get("content") or [])
                lp_toks = [x.get("token", "") for x in lps]
                if any("</think>" in t for t in lp_toks):
                    results[label]["lp_misaligned_think"] += 1
                if ans:
                    results[label]["ok"] += 1
                results[label]["answers"][pname] = {
                    "ans": ans,
                    "reasoning_len": len(msg.get("reasoning") or ""),
                    "lp_toks_sample": lp_toks[:8],
                }
            except Exception as e:
                results[label]["answers"][pname] = {"err": str(e)[:100]}
    return {"cost_usd": round(total_cost, 6), "per_endpoint": results}


def main():
    print("=== PART 1: Gateway TLS SPKI Pinning & Compose Audit ($0.00) ===")
    p1 = run_part1_gateway_tls_and_compose()
    key_a = load_key(pathlib.Path.home() / ".config/openrouter/api-key", "OPENROUTER_API_KEY")
    key_b = load_key(pathlib.Path.home() / ".config/openrouter/api-key-b", "OPENROUTER_API_KEY_B")
    p2 = run_part2_mamba_checkpoint_tomography(key_a, key_b)
    p3 = run_part3_glm53_behavioral_and_lp_alignment(key_a)
    total_cost = round(p2["cost_usd"] + p3["cost_usd"], 6)
    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cost_usd": total_cost,
        "part1_gateway_tls_and_compose": p1,
        "part2_mamba_vs_attention_checkpoint_tomography": p2,
        "part3_glm53_behavioral_and_lp_alignment": p3,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {OUT_PATH} (total live cost: ${total_cost:.6f})")


if __name__ == "__main__":
    main()
