#!/usr/bin/env python3
"""Engy (Bittensor Subnet 53) Public Telemetry, Verification & Centralization Audit ($0.00).

Collects strictly public, unauthenticated data from:
  1. https://provider.engy.ai/api/subnet/v1/epoch/latest (signed Epoch 23 payload)
     and /api/subnet/v1/epoch/{13..23} (longitudinal epoch history: verdicts, miner
     attrition, top-1 / top-3 weight concentration, SLA gate params, baseline pool servers).
  2. https://api.engy.ai/v1/models and https://api.engy.ai/v1/receipts/key.
  3. https://provider.engy.ai/miners (live Epoch 24 per-miner request concentration)
     and https://provider.engy.ai/buyback (published alpha burn totals).
  4. Exact public documentation checks across engy.ai and provider.engy.ai.

Zero private endpoints, zero exploits, $0.00 API cost.
"""
from __future__ import annotations

import json
import pathlib
import re
import time
import urllib.request

OUT_PATH = pathlib.Path(__file__).resolve().parent / "results" / "engy_sn53_forensics_audit.json"
UA = {"User-Agent": "llm-verification-engy-audit/1.0"}


def fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def fetch_json(url: str, timeout: int = 20) -> dict:
    return json.loads(fetch_text(url, timeout=timeout))


def strip_html(html: str) -> list[str]:
    h = re.sub(r"<(script|style|svg)[\s\S]*?</\1>", " ", html, flags=re.I)
    h = re.sub(r"<[^>]+>", "\n", h)
    return [x.strip() for x in h.splitlines() if x.strip()]


def summarize_epoch(ep_idx: int) -> dict | None:
    try:
        ep = fetch_json(f"https://provider.engy.ai/api/subnet/v1/epoch/{ep_idx}")
    except Exception as e:
        return {"epoch_index": ep_idx, "error": str(e)}

    params = ep.get("params") or {}
    result = ep.get("result") or {}
    # Use the signed result["miners"] first because it includes verdicts_total / verdicts_cheat!
    miners = (result.get("miners") if isinstance(result, dict) else None) or ep.get("miners") or []
    pool = (result.get("pool") if isinstance(result, dict) else None) or ep.get("pool") or []
    weights = (result.get("weights") if isinstance(result, dict) else None) or []
    if not params and isinstance(result, dict):
        params = result.get("params") or {}

    tot_req = sum(int(m.get("requests") or 0) for m in miners)
    tot_tok = sum(int(m.get("tokens_total") or 0) for m in miners)
    tot_verd = sum(int(m.get("verdicts_total") or 0) for m in miners)
    tot_cheat = sum(int(m.get("verdicts_cheat") or 0) for m in miners)
    verified_models = sorted({m.get("model") for m in miners if int(m.get("verdicts_total") or 0) > 0})
    cheat_gated = sum(1 for m in miners if m.get("gate_reason") and "cheat" in str(m.get("gate_reason")).lower())
    tot_settled = sum(int(m.get("settled_micro") or 0) for m in miners)
    tot_work = sum(int(m.get("work_micro") or 0) for m in miners)

    unique_serving_hks = sorted({m.get("hotkey") for m in miners if int(m.get("requests") or 0) > 0})
    w_sorted = sorted([(hk, int(w)) for hk, w in weights], key=lambda x: -x[1])
    w_sum = sum(w for _, w in w_sorted) or 1
    nonzero_w = [(hk, w) for hk, w in w_sorted if w > 0]
    top1_pct = round(w_sorted[0][1] / w_sum * 100, 2) if w_sorted else 0.0
    top3_pct = round(sum(w for _, w in w_sorted[:3]) / w_sum * 100, 2) if w_sorted else 0.0
    top5_pct = round(sum(w for _, w in w_sorted[:5]) / w_sum * 100, 2) if w_sorted else 0.0

    paid_pool = [s for s in pool if int(s.get("weight_u16") or 0) > 0]
    paid_pool_hks = sorted({s.get("hotkey") for s in paid_pool})

    return {
        "epoch_index": ep_idx,
        "status": ep.get("status"),
        "signed_hotkey": ep.get("signed_hotkey"),
        "serving_hotkeys": len(unique_serving_hks),
        "nonzero_weight_hotkeys": len(nonzero_w),
        "total_requests": tot_req,
        "total_tokens": tot_tok,
        "verdicts_total": tot_verd,
        "verdicts_cheat": tot_cheat,
        "verified_models": verified_models,
        "cheat_gated_rows": cheat_gated,
        "audit_rate_pct": round(tot_verd / tot_req * 100, 6) if tot_req else 0.0,
        "work_usd": round(tot_work / 1e6, 2),
        "settled_usd": round(tot_settled / 1e6, 2),
        "pool_ppm": params.get("pool_ppm"),
        "pool_servers_total": len(pool),
        "pool_servers_paid": len(paid_pool),
        "pool_paid_hotkeys": len(paid_pool_hks),
        "ttft_p99_gates_configured": len(params.get("ttft_p99_target_ms") or {}),
        "tpot_p99_gates_configured": params.get("tpot_p99_target_ms") or {},
        "top1_hotkey": f"{w_sorted[0][0][:8]}..{w_sorted[0][0][-6:]}" if w_sorted else None,
        "top1_weight_pct": top1_pct,
        "top3_weight_pct": top3_pct,
        "top5_weight_pct": top5_pct,
    }


def parse_live_epoch24_miners() -> dict:
    lines = strip_html(fetch_text("https://provider.engy.ai/miners"))
    # Parse rows starting after "avg tpot"
    start = next((i + 1 for i, l in enumerate(lines) if l == "avg tpot"), 0)
    rows = []
    i = start
    while i + 9 < len(lines):
        if lines[i].isdigit() and lines[i + 1].isdigit() and lines[i + 2].startswith("5"):
            req = int(lines[i + 3].replace(",", ""))
            rows.append({
                "rank": int(lines[i]),
                "uid": int(lines[i + 1]),
                "hotkey_short": lines[i + 2],
                "epoch24_requests": req,
                "yesterday_requests": int(lines[i + 4].replace(",", "")),
                "seven_day_requests": int(lines[i + 5].replace(",", "")),
                "success": lines[i + 6],
                "timeouts": int(lines[i + 7].replace(",", "")),
                "avg_duration": lines[i + 8],
                "avg_ttft": lines[i + 9],
                "avg_tpot": lines[i + 10] if i + 10 < len(lines) else None,
            })
            i += 11
        else:
            i += 1
    tot_miner_req = sum(r["epoch24_requests"] for r in rows)
    active = [r for r in rows if r["epoch24_requests"] > 0]
    top1_share = round(rows[0]["epoch24_requests"] / tot_miner_req * 100, 2) if rows and tot_miner_req else 0.0

    # Also grab Epoch 24 total gateway requests from /network
    net_lines = strip_html(fetch_text("https://provider.engy.ai/network"))
    gw_req = None
    for idx, l in enumerate(net_lines):
        if l.startswith("requests (epoch") and idx > 0 and re.fullmatch(r"[\d,]+", net_lines[idx - 1]):
            gw_req = int(net_lines[idx - 1].replace(",", ""))
            break

    return {
        "registered_miners_listed": len(rows),
        "active_serving_miners": len(active),
        "zero_request_miners": len(rows) - len(active),
        "total_subnet_miner_requests": tot_miner_req,
        "total_gateway_requests_epoch24": gw_req,
        "subnet_share_of_gateway_pct": round(tot_miner_req / gw_req * 100, 2) if gw_req else None,
        "top1_miner_uid": rows[0]["uid"] if rows else None,
        "top1_miner_hotkey": rows[0]["hotkey_short"] if rows else None,
        "top1_share_of_subnet_requests_pct": top1_share,
        "miners": rows,
    }


def inspect_ghcr_oci(repo: str, tag: str) -> dict:
    try:
        tok = fetch_json(f"https://ghcr.io/token?scope=repository:{repo}:pull")["token"]
        hdrs = {
            **UA,
            "Authorization": f"Bearer {tok}",
            "Accept": (
                "application/vnd.oci.image.index.v1+json, "
                "application/vnd.docker.distribution.manifest.list.v2+json, "
                "application/vnd.oci.image.manifest.v1+json, "
                "application/vnd.docker.distribution.manifest.v2+json"
            ),
        }
        req = urllib.request.Request(f"https://ghcr.io/v2/{repo}/manifests/{tag}", headers=hdrs)
        with urllib.request.urlopen(req, timeout=20) as r:
            m = json.loads(r.read().decode("utf-8"))
        if "manifests" in m:
            dig = next(
                (x["digest"] for x in m["manifests"] if (x.get("platform") or {}).get("architecture") == "amd64"),
                m["manifests"][0]["digest"],
            )
            req2 = urllib.request.Request(f"https://ghcr.io/v2/{repo}/manifests/{dig}", headers=hdrs)
            with urllib.request.urlopen(req2, timeout=20) as r:
                m = json.loads(r.read().decode("utf-8"))
        cfg_dig = m["config"]["digest"]
        layers = m.get("layers") or []
        req3 = urllib.request.Request(
            f"https://ghcr.io/v2/{repo}/blobs/{cfg_dig}",
            headers={**UA, "Authorization": f"Bearer {tok}"},
        )
        with urllib.request.urlopen(req3, timeout=20) as r:
            cfg = json.loads(r.read().decode("utf-8"))
        c = cfg.get("config") or {}
        hist = [h.get("created_by", "").strip() for h in (cfg.get("history") or []) if h.get("created_by")]
        ssh_layers = [h for h in hist if "sshd" in h.lower() or ".pub" in h.lower() or "openssh" in h.lower()]
        return {
            "image": f"ghcr.io/{repo}:{tag}",
            "config_digest": cfg_dig,
            "created": cfg.get("created"),
            "layers": len(layers),
            "size_gb": round(sum(int(l.get("size") or 0) for l in layers) / 1e9, 2),
            "user": c.get("User") or "root (default/unset)",
            "exposed_ports": sorted((c.get("ExposedPorts") or {}).keys()),
            "entrypoint": c.get("Entrypoint"),
            "labels": c.get("Labels") or {},
            "ssh_and_key_build_layers": ssh_layers,
        }
    except Exception as e:
        return {"image": f"ghcr.io/{repo}:{tag}", "error": str(e)}


def query_finney_onchain() -> dict:
    """Read-only public Bittensor Finney Substrate JSON-RPC snapshot ($0.00)."""
    import hashlib

    def rpc(method: str, params: list | None = None) -> dict:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
        req = urllib.request.Request(
            "https://entrypoint-finney.opentensor.ai:443",
            data=body,
            headers={"Content-Type": "application/json", **UA},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))

    P1, P2, P3, P4, P5, M = 11400714785074694791, 14029467366897019727, 1609587929392839161, 9650029242287828579, 2870177450012600261, (1 << 64) - 1
    def rotl(x, r): return ((x << r) | (x >> (64 - r))) & M
    def xxh64(buf, seed):
        ln, p = len(buf), 0
        if ln >= 32:
            v1, v2, v3, v4 = (seed + P1 + P2) & M, (seed + P2) & M, seed & M, (seed - P1) & M
            while p <= ln - 32:
                vals = [v1, v2, v3, v4]
                for i in range(4):
                    k = int.from_bytes(buf[p + i * 8:p + (i + 1) * 8], "little")
                    vals[i] = (rotl((vals[i] + k * P2) & M, 31) * P1) & M
                v1, v2, v3, v4 = vals
                p += 32
            h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & M
            for v in (v1, v2, v3, v4):
                v = (rotl((v * P2) & M, 31) * P1) & M
                h = (((h ^ v) * P1) + P4) & M
        else:
            h = (seed + P5) & M
        h = (h + ln) & M
        while p <= ln - 8:
            k = (rotl((int.from_bytes(buf[p:p + 8], "little") * P2) & M, 31) * P1) & M
            h = ((rotl(h ^ k, 27) * P1) + P4) & M
            p += 8
        if p <= ln - 4:
            h = ((rotl(h ^ ((int.from_bytes(buf[p:p + 4], "little") * P1) & M), 23) * P2) + P3) & M
            p += 4
        while p < ln:
            h = (rotl(h ^ ((buf[p] * P5) & M), 11) * P1) & M
            p += 1
        h ^= h >> 33; h = (h * P2) & M
        h ^= h >> 29; h = (h * P3) & M
        h ^= h >> 32
        return h.to_bytes(8, "little")

    def twox128(d: bytes) -> bytes: return xxh64(d, 0) + xxh64(d, 1)
    def blake2_128_concat(d: bytes) -> bytes: return hashlib.blake2b(d, digest_size=16).digest() + d

    ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    def ss58_decode(addr: str) -> bytes:
        n = 0
        for ch in addr:
            n = n * 58 + ALPHABET.index(ch)
        b = n.to_bytes((n.bit_length() + 7) // 8, "big")
        return (b"\x00" * (len(addr) - len(addr.lstrip("1"))) + b)[1:33]

    def ss58_encode(pk: bytes, prefix: int = 42) -> str:
        body = bytes([prefix]) + pk
        chk = hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()[:2]
        raw = body + chk
        n = int.from_bytes(raw, "big")
        out = []
        while n > 0:
            n, rem = divmod(n, 58)
            out.append(ALPHABET[rem])
        return "1" * (len(raw) - len(raw.lstrip(b"\x00"))) + "".join(reversed(out))

    block = int(rpc("chain_getHeader")["result"]["number"], 16)
    subnets = {}
    for netuid in (53, 64, 11):
        nb = netuid.to_bytes(2, "little")
        vals = {}
        for item in ("SubnetworkN", "SubnetTAO", "SubnetAlphaIn", "SubnetAlphaOut", "SubnetTaoInEmission", "SubnetAlphaOutEmission"):
            k = "0x" + (twox128(b"SubtensorModule") + twox128(item.encode()) + nb).hex()
            res = rpc("state_getStorage", [k]).get("result")
            if res:
                vals[item] = int.from_bytes(bytes.fromhex(res[2:]), "little")
        tao_pool = vals.get("SubnetTAO", 0) / 1e9
        alpha_in = vals.get("SubnetAlphaIn", 0) / 1e9
        alpha_out = vals.get("SubnetAlphaOut", 0) / 1e9
        alpha_px_tao = tao_pool / alpha_in if alpha_in else 0.0
        alpha_out_day = (vals.get("SubnetAlphaOutEmission", 0) / 1e9) * 7200
        subnets[f"SN{netuid}"] = {
            "subnetwork_n": vals.get("SubnetworkN"),
            "tao_pool": round(tao_pool, 2),
            "alpha_in": round(alpha_in, 2),
            "alpha_out": round(alpha_out, 2),
            "alpha_price_tao": round(alpha_px_tao, 6),
            "tao_in_per_day": round((vals.get("SubnetTaoInEmission", 0) / 1e9) * 7200, 2),
            "alpha_out_per_day": round(alpha_out_day, 2),
            "alpha_out_tao_equiv_per_day": round(alpha_out_day * alpha_px_tao, 2),
        }

    # Verify coldkey distinctness & on-chain UIDs of top SN53 hotkeys
    check_hks = {
        "owner_signer": "5DXSBCCKH5ENuyHFNaAvtaMfbhEEWpjSJB4rzc4mJfsc1uvJ",
        "top1_pool_uid128": "5CPcWUCjociEDseBa2sVUQHhVQY1x4wAtvvy2tNLks2gp4R7",
        "top2_pool_uid33": "5Ey6g6Zvt9Gabihg8owY668qREYXHAgwyf2UrbgQf8cqUFgk",
        "top3_pool_uid13": "5GYLDp1CkbenrMpfctaiGZPqzSJmY1jZph6Q4QSF2R84Sqk7",
        "e22_61pct_uid86": "5CqRrbkCP9QbfgzDKVinsFQLrFPqDtHAxUSCqLiHxkP23U4Y",
        "kimi_uid73": "5DaA8CLaVpivGR7VaRxjsPrhTL8TTCkw27wAt4WnJynwmdm7",
    }
    pfx_owner = twox128(b"SubtensorModule") + twox128(b"Owner")
    pfx_uids = twox128(b"SubtensorModule") + twox128(b"Uids")
    hk_info = {}
    coldkeys = set()
    for label, hk in check_hks.items():
        pk = ss58_decode(hk)
        r_ck = rpc("state_getStorage", ["0x" + (pfx_owner + blake2_128_concat(pk)).hex()]).get("result")
        r_uid = rpc("state_getStorage", ["0x" + (pfx_uids + (53).to_bytes(2, "little") + blake2_128_concat(pk)).hex()]).get("result")
        ck = ss58_encode(bytes.fromhex(r_ck[2:])[:32]) if r_ck else None
        uid = int.from_bytes(bytes.fromhex(r_uid[2:]), "little") if r_uid else None
        if ck:
            coldkeys.add(ck)
        hk_info[label] = {
            "hotkey": f"{hk[:8]}..{hk[-6:]}",
            "sn53_uid": uid,
            "coldkey": f"{ck[:8]}..{ck[-6:]}" if ck else None,
        }
    return {
        "finney_block": block,
        "subnets": subnets,
        "sn53_top_hotkeys": hk_info,
        "distinct_coldkeys_among_checked": len(coldkeys),
    }


def parse_buyback() -> dict:
    lines = strip_html(fetch_text("https://provider.engy.ai/buyback"))
    alpha_burned = None
    usd_burned = None
    for idx, l in enumerate(lines):
        if l == "Total alpha burned" and idx + 1 < len(lines):
            alpha_burned = lines[idx + 1]
        if l == "Total value burned" and idx + 1 < len(lines):
            usd_burned = lines[idx + 1]
    return {"total_alpha_burned": alpha_burned, "total_usd_burned": usd_burned}


def main():
    print("=== PART 1: Full Longitudinal Signed Epochs (1 -> 23) ($0.00) ===")
    epochs = []
    for idx in range(1, 24):
        s = summarize_epoch(idx)
        epochs.append(s)
        print(
            f"  Epoch {idx:2d}: serving={s.get('serving_hotkeys'):2d} nonzero_w={s.get('nonzero_weight_hotkeys'):2d} "
            f"req={s.get('total_requests', 0):>10,} verdicts={s.get('verdicts_total', 0):>7,} "
            f"vmodels={s.get('verified_models')} pool={s.get('pool_ppm')} "
            f"top1={s.get('top1_weight_pct'):5.1f}% top3={s.get('top3_weight_pct'):5.1f}% ttft_g={s.get('ttft_p99_gates_configured')}"
        )

    print("\n=== PART 2: Latest Signed Epoch 23 Detailed Pool, Revenue-vs-Weight & Rate Breakdown ===")
    latest = fetch_json("https://provider.engy.ai/api/subnet/v1/epoch/latest")
    rj = json.loads(latest["result_json"])
    pool_by_hk = {}
    for row in rj.get("pool", []):
        hk = f"{row['hotkey'][:8]}..{row['hotkey'][-6:]}"
        ent = pool_by_hk.setdefault(hk, {"servers_total": 0, "servers_paid": 0, "classes": {}, "pool_weight_u16": 0})
        ent["servers_total"] += 1
        if int(row.get("weight_u16") or 0) > 0:
            ent["servers_paid"] += 1
        ent["classes"][row["class"]] = ent["classes"].get(row["class"], 0) + 1
        ent["pool_weight_u16"] += int(row.get("weight_u16") or 0)
    for hk, ent in pool_by_hk.items():
        ent["pool_weight_pct"] = round(ent["pool_weight_u16"] / 65535 * 100, 2)

    # Revenue-vs-emission disparity per paid hotkey in Epoch 23
    ws23 = dict(rj.get("weights") or [])
    ms23 = rj.get("miners") or []
    pool23 = rj.get("pool") or []
    rev_vs_weight = []
    tot_settled_e23 = sum(int(m.get("settled_micro") or 0) for m in ms23) / 1e6 or 1.0
    for hk, w in sorted(ws23.items(), key=lambda x: -x[1]):
        if w <= 0:
            continue
        reqs = sum(int(m.get("requests") or 0) for m in ms23 if m.get("hotkey") == hk)
        sett = sum(int(m.get("settled_micro") or 0) for m in ms23 if m.get("hotkey") == hk) / 1e6
        pw = sum(int(s.get("weight_u16") or 0) for s in pool23 if s.get("hotkey") == hk)
        tw = w - pw
        models_served = sorted({m.get("model") for m in ms23 if m.get("hotkey") == hk and int(m.get("requests") or 0) > 0})
        pct_total = round(w / 65535 * 100, 2)
        rev_vs_weight.append({
            "hotkey": f"{hk[:8]}..{hk[-6:]}",
            "total_weight_pct": pct_total,
            "pool_weight_pct": round(pw / 65535 * 100, 2),
            "traffic_weight_pct": round(tw / 65535 * 100, 2),
            "requests": reqs,
            "settled_usd": round(sett, 2),
            "settled_share_pct": round(sett / tot_settled_e23 * 100, 2),
            "weight_pct_per_1k_usd": round(pct_total / max(sett / 1000.0, 0.001), 2),
            "models": models_served,
        })
    print("  Epoch 23 revenue vs weight:", json.dumps(rev_vs_weight[:5], indent=2))

    print("\n=== PART 3: Live Epoch 24 Miners, /epoch/current, Catalog, Receipts Key, OpenAPI & Buyback ===")
    ep24 = parse_live_epoch24_miners()
    ep24_current = fetch_json("https://provider.engy.ai/api/subnet/v1/epoch/current")
    ep24_cur_miners = ep24_current.get("miners") or []
    ep24_cur_pool = ep24_current.get("pool") or []
    ep24_pool_by_hk = {}
    for s in ep24_cur_pool:
        hk = f"{s.get('hotkey','')[:8]}..{s.get('hotkey','')[-6:]}"
        ent = ep24_pool_by_hk.setdefault(hk, {"servers_total": 0, "servers_paid": 0, "classes": {}})
        ent["servers_total"] += 1
        if int(s.get("paid_slots") or s.get("weight_u16") or 0) > 0:
            ent["servers_paid"] += 1
        c = s.get("class")
        ent["classes"][c] = ent["classes"].get(c, 0) + 1
    ep24_unreg_5cq_reqs = sum(int(m.get("requests") or 0) for m in ep24_cur_miners if str(m.get("hotkey","")).startswith("5CqRrbkC"))
    models = fetch_json("https://api.engy.ai/v1/models")["data"]
    receipt_key = fetch_json("https://api.engy.ai/v1/receipts/key")
    openapi = fetch_json("https://api.engy.ai/openapi.json")
    services = fetch_json("https://engy.ai/services.json")
    buyback = parse_buyback()
    ghcr_images = {
        "validator_latest": inspect_ghcr_oci("hanlinai/engy", "latest"),
        "worker_golden_serve_prod": inspect_ghcr_oci("hanlinai/engy-golden-serve", "prod"),
    }
    finney_onchain = query_finney_onchain()

    # Cross-epoch unlisted models & cumulative revenue / Epoch 10 loophole
    all_models_hist = {}
    ep10_loophole = []
    tot_work_all = 0.0
    tot_settled_all = 0.0
    for idx in range(1, 24):
        ep_raw = fetch_json(f"https://provider.engy.ai/api/subnet/v1/epoch/{idx}")
        ms = ((ep_raw.get("result") or {}).get("miners") or [])
        for m in ms:
            mod = m.get("model")
            ent = all_models_hist.setdefault(mod, {"first_epoch": idx, "last_epoch": idx, "requests": 0, "settled_usd": 0.0, "hotkeys": set()})
            ent["last_epoch"] = max(ent["last_epoch"], idx)
            ent["requests"] += int(m.get("requests") or 0)
            ent["settled_usd"] += int(m.get("settled_micro") or 0) / 1e6
            ent["hotkeys"].add(f"{m['hotkey'][:8]}..{m['hotkey'][-4:]}")
            tot_work_all += int(m.get("work_micro") or 0) / 1e6
            tot_settled_all += int(m.get("settled_micro") or 0) / 1e6
            if int(m.get("cheat_ppm") or 0) >= 50000:
                ep10_loophole.append({
                    "epoch": idx,
                    "hotkey": f"{m['hotkey'][:8]}..{m['hotkey'][-4:]}",
                    "model": mod,
                    "verdicts_total": m.get("verdicts_total"),
                    "verdicts_cheat": m.get("verdicts_cheat"),
                    "cheat_ppm": m.get("cheat_ppm"),
                    "gate": m.get("gate"),
                    "gate_reason": m.get("gate_reason"),
                })
    catalog_ids = {m["id"] for m in models}
    unlisted_models = {
        mod: {
            "first_epoch": v["first_epoch"],
            "last_epoch": v["last_epoch"],
            "requests": v["requests"],
            "settled_usd": round(v["settled_usd"], 2),
            "unique_hotkeys": len(v["hotkeys"]),
            "hotkeys": sorted(v["hotkeys"]),
        }
        for mod, v in sorted(all_models_hist.items())
        if mod not in catalog_ids
    }
    print(f"  OpenAPI v{openapi.get('info',{}).get('version')}: paths={sorted((openapi.get('paths') or {}).keys())}")
    print(f"  Unlisted models scored on SN53: {list(unlisted_models.keys())} | Cheat >=5% loophole rows: {len(ep10_loophole)}")
    print(f"  Cumulative E1-23: work=${tot_work_all:,.2f} | settled=${tot_settled_all:,.2f} | buyback={buyback}")
    print(
        f"  Epoch 24: active={ep24['active_serving_miners']}/{ep24['registered_miners_listed']} "
        f"| subnet_req={ep24['total_subnet_miner_requests']:,} / gw={ep24['total_gateway_requests_epoch24']:,} "
        f"({ep24['subnet_share_of_gateway_pct']}%) | UID {ep24['top1_miner_uid']} share={ep24['top1_share_of_subnet_requests_pct']}%"
    )
    print(f"  Models: {len(models)} | Buyback: {buyback}")

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cost_usd": 0.0,
        "audited_commits": {
            "hanlinai/engy": "61c198ae1c222bf2e6ce58570f117711dc09c963",
        },
        "epoch_history_1_to_23": epochs,
        "epoch23_signed_snapshot": {
            "epoch_index": latest["epoch_index"],
            "digest": latest["digest"],
            "signed_hotkey": latest["signed_hotkey"],
            "owner_hotkey": rj.get("params", {}).get("owner_hotkey"),
            "owner_equals_signer": latest["signed_hotkey"] == rj.get("params", {}).get("owner_hotkey"),
            "pool_ppm": rj.get("params", {}).get("pool_ppm"),
            "pool_classes": rj.get("params", {}).get("pool_classes"),
            "ttft_p99_target_ms": rj.get("params", {}).get("ttft_p99_target_ms"),
            "tpot_p99_target_ms": rj.get("params", {}).get("tpot_p99_target_ms"),
            "min_verdicts": rj.get("params", {}).get("min_verdicts"),
            "cheat_gate_ppm": rj.get("params", {}).get("cheat_gate_ppm"),
            "pool_by_hotkey": pool_by_hk,
            "revenue_vs_weight_disparity": rev_vs_weight,
            "weights_u16": [
                {"hotkey": f"{hk[:8]}..{hk[-6:]}", "weight_u16": w, "pct": round(w / 65535 * 100, 2)}
                for hk, w in sorted(latest["weights"], key=lambda x: -x[1])
            ],
        },
        "epoch24_live_miners": ep24,
        "epoch24_in_flight_current": {
            "epoch_index": ep24_current.get("epoch_index"),
            "miners_rows": len(ep24_cur_miners),
            "pool_rows": len(ep24_cur_pool),
            "unregistered_5CqRrbkC_requests": ep24_unreg_5cq_reqs,
            "pool_by_hotkey": ep24_pool_by_hk,
        },
        "catalog_models": [
            {"id": m["id"], "context_length": m.get("context_length"), "pricing": m.get("pricing")}
            for m in models
        ],
        "receipts_public_key": receipt_key,
        "openapi_surface": {
            "version": (openapi.get("info") or {}).get("version"),
            "paths": sorted((openapi.get("paths") or {}).keys()),
            "has_attestation_endpoint": any("attest" in p.lower() or "quote" in p.lower() or "tee" in p.lower() for p in (openapi.get("paths") or {})),
        },
        "services_json": services,
        "cumulative_e1_to_e23": {
            "total_work_usd": round(tot_work_all, 2),
            "total_settled_usd": round(tot_settled_all, 2),
            "settled_to_work_pct": round(tot_settled_all / tot_work_all * 100, 2) if tot_work_all else 0.0,
            "unlisted_models_scored": unlisted_models,
            "cheat_gate_min_verdicts_loophole_rows": ep10_loophole,
        },
        "ghcr_oci_manifests": ghcr_images,
        "finney_onchain_snapshot": finney_onchain,
        "buyback_totals": buyback,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved -> {OUT_PATH} (total cost: $0.00)")


if __name__ == "__main__":
    main()
