#!/usr/bin/env python3
"""
Bittensor Network-Wide Finney On-Chain Census ($0.00).

Zero-dependency pure-Python Substrate JSON-RPC batch scanner against
https://entrypoint-finney.opentensor.ai:443 covering EVERY active subnet
on Bittensor Finney (netuid 1..TotalNetworks).

Measures live on-chain across the entire network:
  1. Active paid miners (Incentive > 0) vs registered UIDs per subnet & network-wide
  2. Direct Owner-Burn share (miner_hotkey == SubnetOwnerHotkey) AND Same-Coldkey
     Owner-Capture share (Owner(miner_hotkey) == SubnetOwner) across top-10 paid UIDs
  3. Live dTAO pool TAO liquidity & daily TAO-equivalent alpha emissions per subnet,
     plus exact % of total network emissions flowing to owner-burn / low-miner subnets
  4. Validator weight-copying / convergence across top-10 dividend validators on the
     Top-30 highest-emission subnets
  5. Cross-subnet coldkey concentration (owners running multiple subnets; whale miners
     holding top-5 slots across multiple subnets simultaneously)
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

OUT_PATH = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_network_wide_census.json"
RPC_URL = "https://entrypoint-finney.opentensor.ai:443"
UA = {"Content-Type": "application/json", "User-Agent": "llm-verification-finney-census/1.0"}

P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
M64 = (1 << 64) - 1
ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & M64


def xxh64(buf: bytes, seed: int) -> bytes:
    ln, p = len(buf), 0
    if ln >= 32:
        v1, v2, v3, v4 = (seed + P1 + P2) & M64, (seed + P2) & M64, seed & M64, (seed - P1) & M64
        while p <= ln - 32:
            vals = [v1, v2, v3, v4]
            for i in range(4):
                k = int.from_bytes(buf[p + i * 8:p + (i + 1) * 8], "little")
                vals[i] = (rotl((vals[i] + k * P2) & M64, 31) * P1) & M64
            v1, v2, v3, v4 = vals
            p += 32
        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & M64
        for v in (v1, v2, v3, v4):
            v = (rotl((v * P2) & M64, 31) * P1) & M64
            h = (((h ^ v) * P1) + P4) & M64
    else:
        h = (seed + P5) & M64
    h = (h + ln) & M64
    while p <= ln - 8:
        k = (rotl((int.from_bytes(buf[p:p + 8], "little") * P2) & M64, 31) * P1) & M64
        h = ((rotl(h ^ k, 27) * P1) + P4) & M64
        p += 8
    if p <= ln - 4:
        h = ((rotl(h ^ ((int.from_bytes(buf[p:p + 4], "little") * P1) & M64), 23) * P2) + P3) & M64
        p += 4
    while p < ln:
        h = (rotl(h ^ ((buf[p] * P5) & M64), 11) * P1) & M64
        p += 1
    h ^= h >> 33
    h = (h * P2) & M64
    h ^= h >> 29
    h = (h * P3) & M64
    h ^= h >> 32
    return h.to_bytes(8, "little")


def twox128(d: bytes) -> bytes:
    return xxh64(d, 0) + xxh64(d, 1)


def blake2_128_concat(d: bytes) -> bytes:
    return hashlib.blake2b(d, digest_size=16).digest() + d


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


def decode_compact(b: bytes, off: int = 0) -> tuple[int, int]:
    mode = b[off] & 3
    if mode == 0:
        return b[off] >> 2, off + 1
    if mode == 1:
        return int.from_bytes(b[off:off + 2], "little") >> 2, off + 2
    if mode == 2:
        return int.from_bytes(b[off:off + 4], "little") >> 2, off + 4
    n = (b[off] >> 2) + 4
    return int.from_bytes(b[off + 1:off + 1 + n], "little"), off + 1 + n


def decode_vec_u16(hex_str: str | None) -> list[int]:
    if not hex_str:
        return []
    b = bytes.fromhex(hex_str[2:])
    n, off = decode_compact(b, 0)
    return [int.from_bytes(b[off + 2 * i:off + 2 * (i + 1)], "little") for i in range(n)]


def decode_vec_tuple_u16_u16(hex_str: str | None) -> list[tuple[int, int]]:
    if not hex_str:
        return []
    b = bytes.fromhex(hex_str[2:])
    n, off = decode_compact(b, 0)
    return [
        (
            int.from_bytes(b[off + 4 * i:off + 4 * i + 2], "little"),
            int.from_bytes(b[off + 4 * i + 2:off + 4 * i + 4], "little"),
        )
        for i in range(n)
    ]


def decode_identity_v3(hex_str: str | None) -> dict:
    if not hex_str:
        return {}
    b = bytes.fromhex(hex_str[2:])
    fields = ["subnet_name", "github_repo", "subnet_contact", "subnet_url", "discord", "description", "additional"]
    out = {}
    off = 0
    for f in fields:
        if off >= len(b):
            break
        try:
            ln, off = decode_compact(b, off)
            s = b[off:off + ln].decode("utf-8", errors="replace").strip()
            off += ln
            out[f] = s
        except Exception:
            break
    return out


PFX_MOD = twox128(b"SubtensorModule")


def storage_key(item: str, *raw_keys: bytes) -> str:
    k = PFX_MOD + twox128(item.encode())
    for rk in raw_keys:
        k += rk
    return "0x" + k.hex()


def rpc_call(method: str, params: list) -> object:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(RPC_URL, data=body, headers=UA)
            with urllib.request.urlopen(req, timeout=35) as r:
                resp = json.loads(r.read().decode("utf-8"))
            if "error" in resp:
                raise RuntimeError(f"RPC error: {resp['error']}")
            return resp.get("result")
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 5:
                wait_s = 12 * (attempt + 1)
                print(f"    [429 rate-limit backoff: waiting {wait_s}s...]", flush=True)
                time.sleep(wait_s)
                continue
            raise
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * (attempt + 1))
    return None


def query_keys_atomic(keys: list[str], block_hash: str, chunk_size: int = 150) -> dict[str, str | None]:
    """Fetch arbitrary storage keys atomically at block_hash using state_queryStorageAt."""
    out: dict[str, str | None] = {}
    unique_keys = list(dict.fromkeys(keys))
    for i in range(0, len(unique_keys), chunk_size):
        chunk = unique_keys[i:i + chunk_size]
        res = rpc_call("state_queryStorageAt", [chunk, block_hash])
        if res and isinstance(res, list) and "changes" in res[0]:
            for k, v in res[0]["changes"]:
                out[k] = v
        time.sleep(0.35)
    return out


def rpc_batch(reqs: list[dict], chunk_size: int = 20, block_hash: str | None = None) -> dict[int, object]:
    """Fetch storage keys via atomic state_queryStorageAt when block_hash is given."""
    if block_hash is not None and all(r.get("method") == "state_getStorage" for r in reqs):
        keys = [r["params"][0] for r in reqs]
        kv = query_keys_atomic(keys, block_hash, chunk_size=150)
        return {r["id"]: kv.get(r["params"][0]) for r in reqs}

    results = {}
    for i in range(0, len(reqs), chunk_size):
        chunk = reqs[i:i + chunk_size]
        body = json.dumps(chunk).encode()
        for attempt in range(6):
            try:
                req = urllib.request.Request(RPC_URL, data=body, headers=UA)
                with urllib.request.urlopen(req, timeout=35) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                if not isinstance(resp, list):
                    raise RuntimeError(f"Non-list RPC response: {str(resp)[:200]}")
                for item in resp:
                    results[item["id"]] = item.get("result")
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 5:
                    wait_s = 12 * (attempt + 1)
                    print(f"    [429 rate-limit backoff: waiting {wait_s}s...]", flush=True)
                    time.sleep(wait_s)
                    continue
                raise
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))
        time.sleep(0.35)
    return results


def main():
    t0 = time.monotonic()
    bh = rpc_call("chain_getFinalizedHead", [])
    hdr = rpc_call("chain_getHeader", [bh])
    blk = int(hdr["number"], 16)
    tot_raw = rpc_call("state_getStorage", [storage_key("TotalNetworks"), bh])
    total_networks = int.from_bytes(bytes.fromhex(tot_raw[2:]), "little")
    print(f"=== Bittensor Network-Wide Finney Census (block {blk}, TotalNetworks={total_networks}, $0.00) ===", flush=True)

    # Phase 1: Batch fetch core vectors & pool data for all candidate netuids (1..total_networks+4)
    netuids = list(range(1, total_networks + 5))
    reqs = []
    req_map = {}
    rid = 0
    for nu in netuids:
        bnu = nu.to_bytes(2, "little")
        items = [
            ("Incentive", storage_key("Incentive", bnu)),
            ("Dividends", storage_key("Dividends", bnu)),
            ("SubnetOwner", storage_key("SubnetOwner", bnu)),
            ("SubnetOwnerHotkey", storage_key("SubnetOwnerHotkey", bnu)),
            ("SubnetTAO", storage_key("SubnetTAO", bnu)),
            ("SubnetAlphaIn", storage_key("SubnetAlphaIn", bnu)),
            ("SubnetTaoInEmission", storage_key("SubnetTaoInEmission", bnu)),
            ("SubnetAlphaOutEmission", storage_key("SubnetAlphaOutEmission", bnu)),
            ("SubnetIdentitiesV3", storage_key("SubnetIdentitiesV3", blake2_128_concat(bnu))),
        ]
        for name, sk in items:
            reqs.append({"jsonrpc": "2.0", "id": rid, "method": "state_getStorage", "params": [sk]})
            req_map[rid] = (nu, name)
            rid += 1

    print(f"[1/4] Fetching core state for {len(netuids)} candidate netuids ({len(reqs)} storage keys)...", flush=True)
    res1 = rpc_batch(reqs, block_hash=bh)
    by_nu = defaultdict(dict)
    for k_id, val in res1.items():
        nu, name = req_map[k_id]
        by_nu[nu][name] = val

    # Filter active subnets (those with registered UIDs or SubnetTAO > 0)
    active_netuids = []
    subnet_base = {}
    for nu in netuids:
        d = by_nu[nu]
        inc = decode_vec_u16(d.get("Incentive"))
        if not inc:
            continue
        active_netuids.append(nu)
        div = decode_vec_u16(d.get("Dividends"))
        owner_ck = ss58_encode(bytes.fromhex(d["SubnetOwner"][2:])[:32]) if d.get("SubnetOwner") else None
        owner_hk = ss58_encode(bytes.fromhex(d["SubnetOwnerHotkey"][2:])[:32]) if d.get("SubnetOwnerHotkey") else None
        ident = decode_identity_v3(d.get("SubnetIdentitiesV3"))
        tao = int.from_bytes(bytes.fromhex(d["SubnetTAO"][2:]), "little") / 1e9 if d.get("SubnetTAO") else 0.0
        ain = int.from_bytes(bytes.fromhex(d["SubnetAlphaIn"][2:]), "little") / 1e9 if d.get("SubnetAlphaIn") else 0.0
        tin_em = int.from_bytes(bytes.fromhex(d["SubnetTaoInEmission"][2:]), "little") / 1e9 if d.get("SubnetTaoInEmission") else 0.0
        aout_em = int.from_bytes(bytes.fromhex(d["SubnetAlphaOutEmission"][2:]), "little") / 1e9 if d.get("SubnetAlphaOutEmission") else 0.0
        px = tao / ain if ain else 0.0
        aout_day = aout_em * 7200.0
        tao_equiv_day = aout_day * px

        nz_inc = sorted([(u, w) for u, w in enumerate(inc) if w > 0], key=lambda x: -x[1])
        nz_div = sorted([(u, w) for u, w in enumerate(div) if w > 0], key=lambda x: -x[1])
        tot_inc = sum(inc) or 1
        tot_div = sum(div) or 1
        subnet_base[nu] = {
            "netuid": nu,
            "name": ident.get("subnet_name") or f"SN{nu}",
            "github_repo": ident.get("github_repo") or "",
            "subnet_url": ident.get("subnet_url") or "",
            "registered_uids": len(inc),
            "active_paid_miners": len(nz_inc),
            "dividend_validators": len(nz_div),
            "owner_coldkey": owner_ck,
            "owner_hotkey": owner_hk,
            "tot_inc": tot_inc,
            "tot_div": tot_div,
            "nz_inc": nz_inc,
            "nz_div": nz_div,
            "tao_pool": round(tao, 2),
            "alpha_price_tao": round(px, 6),
            "tao_in_per_day": round(tin_em * 7200.0, 2),
            "alpha_out_tao_equiv_per_day": round(tao_equiv_day, 2),
        }

    print(f"    Found {len(active_netuids)} active subnets (total TAO/day equiv = {sum(s['alpha_out_tao_equiv_per_day'] for s in subnet_base.values()):.1f}).")

    # Phase 2: Fetch hotkeys for top-10 paid UIDs (+ UID 0 if paid) on EVERY active subnet
    reqs2 = []
    req2_map = {}
    rid = 0
    for nu in active_netuids:
        bnu = nu.to_bytes(2, "little")
        top_uids = [u for u, _ in subnet_base[nu]["nz_inc"][:10]]
        for u in top_uids:
            sk = storage_key("Keys", bnu, u.to_bytes(2, "little"))
            reqs2.append({"jsonrpc": "2.0", "id": rid, "method": "state_getStorage", "params": [sk]})
            req2_map[rid] = (nu, u)
            rid += 1

    print(f"[2/4] Fetching hotkeys for top-10 paid miners across all {len(active_netuids)} subnets ({len(reqs2)} keys)...", flush=True)
    res2 = rpc_batch(reqs2, block_hash=bh)
    hk_by_nu_uid = {}
    unique_hks = set()
    for k_id, val in res2.items():
        if val:
            nu, u = req2_map[k_id]
            hk = ss58_encode(bytes.fromhex(val[2:])[:32])
            hk_by_nu_uid[(nu, u)] = hk
            unique_hks.add(hk)

    # Phase 3: Fetch Owner(hotkey) -> coldkey for every unique top-10 miner hotkey
    reqs3 = []
    req3_map = {}
    for rid, hk in enumerate(sorted(unique_hks)):
        sk = storage_key("Owner", blake2_128_concat(ss58_decode(hk)))
        reqs3.append({"jsonrpc": "2.0", "id": rid, "method": "state_getStorage", "params": [sk]})
        req3_map[rid] = hk

    print(f"[3/4] Resolving coldkey Owner() for {len(unique_hks)} unique top-10 miner hotkeys...", flush=True)
    res3 = rpc_batch(reqs3, block_hash=bh)
    ck_by_hk = {}
    for k_id, val in res3.items():
        if val:
            ck_by_hk[req3_map[k_id]] = ss58_encode(bytes.fromhex(val[2:])[:32])

    # Phase 4: Validator weight-convergence scan across Top-30 highest-emission subnets (top-10 dividend validators each)
    top30_nu = [
        s["netuid"]
        for s in sorted(subnet_base.values(), key=lambda x: -x["alpha_out_tao_equiv_per_day"])[:30]
    ]
    reqs4 = []
    req4_map = {}
    rid = 0
    for nu in top30_nu:
        bnu = nu.to_bytes(2, "little")
        for vu, _ in subnet_base[nu]["nz_div"][:10]:
            sk = storage_key("Weights", bnu, vu.to_bytes(2, "little"))
            reqs4.append({"jsonrpc": "2.0", "id": rid, "method": "state_getStorage", "params": [sk]})
            req4_map[rid] = (nu, vu)
            rid += 1

    print(f"[4/4] Fetching validator Weights() on Top-30 highest-emission subnets ({len(reqs4)} validator vectors)...", flush=True)
    res4 = rpc_batch(reqs4, block_hash=bh)
    weights_by_nu = defaultdict(list)
    for k_id, val in res4.items():
        nu, vu = req4_map[k_id]
        ws = decode_vec_tuple_u16_u16(val)
        weights_by_nu[nu].append((vu, ws))

    # Assemble per-subnet summaries & network-wide rollups
    subnets_out = []
    owner_subnets_by_ck = defaultdict(list)
    miner_subnets_by_ck = defaultdict(set)
    miner_top1_subnets_by_ck = defaultdict(set)

    total_reg_uids = 0
    total_paid_miners = 0
    total_em = sum(s["alpha_out_tao_equiv_per_day"] for s in subnet_base.values()) or 1.0
    total_tao_pool = sum(s["tao_pool"] for s in subnet_base.values())

    for nu in sorted(active_netuids):
        s = subnet_base[nu]
        tot_inc = s["tot_inc"]
        nz_inc = s["nz_inc"]
        total_reg_uids += s["registered_uids"]
        total_paid_miners += s["active_paid_miners"]
        if s["owner_coldkey"]:
            owner_subnets_by_ck[s["owner_coldkey"]].append(nu)

        direct_burn_pct = 0.0
        owner_ck_capture_pct = 0.0
        top_miners = []
        for rank, (u, w) in enumerate(nz_inc[:10]):
            hk = hk_by_nu_uid.get((nu, u))
            ck = ck_by_hk.get(hk) if hk else None
            pct = round(w / tot_inc * 100.0, 2)
            is_dir_burn = (hk is not None and hk == s["owner_hotkey"])
            is_ck_owner = (ck is not None and ck == s["owner_coldkey"])
            if is_dir_burn:
                direct_burn_pct += pct
            if is_dir_burn or is_ck_owner:
                owner_ck_capture_pct += pct
            if ck and rank < 5 and not (is_dir_burn or is_ck_owner):
                miner_subnets_by_ck[ck].add(nu)
                if rank == 0:
                    miner_top1_subnets_by_ck[ck].add(nu)
            top_miners.append({
                "uid": u,
                "incentive_pct": pct,
                "hotkey": hk,
                "coldkey": ck,
                "is_direct_owner_burn": is_dir_burn,
                "is_owner_coldkey": is_ck_owner,
            })

        val_conv = None
        if nu in weights_by_nu:
            top1_votes = Counter()
            top3_votes = Counter()
            checked = 0
            for vu, ws in weights_by_nu[nu]:
                if not ws:
                    continue
                checked += 1
                srt = sorted(ws, key=lambda x: -x[1])
                top1_votes[srt[0][0]] += 1
                top3_votes[tuple(x[0] for x in srt[:3])] += 1
            dom1_uid, dom1_cnt = top1_votes.most_common(1)[0] if top1_votes else (None, 0)
            dom3_uids, dom3_cnt = top3_votes.most_common(1)[0] if top3_votes else ((), 0)
            val_conv = {
                "checked_validators": checked,
                "top1_agreement_count": dom1_cnt,
                "top1_agreement_pct": round(100.0 * dom1_cnt / checked, 1) if checked else 0.0,
                "dominant_top1_uid": dom1_uid,
                "top3_order_agreement_count": dom3_cnt,
                "top3_order_agreement_pct": round(100.0 * dom3_cnt / checked, 1) if checked else 0.0,
            }

        subnets_out.append({
            "netuid": nu,
            "name": s["name"],
            "github_repo": s["github_repo"],
            "subnet_url": s["subnet_url"],
            "registered_uids": s["registered_uids"],
            "active_paid_miners": s["active_paid_miners"],
            "active_paid_pct": round(100.0 * s["active_paid_miners"] / max(s["registered_uids"], 1), 2),
            "dividend_validators": s["dividend_validators"],
            "top1_incentive_pct": round(nz_inc[0][1] / tot_inc * 100.0, 2) if nz_inc else 0.0,
            "top3_incentive_pct": round(sum(w for _, w in nz_inc[:3]) / tot_inc * 100.0, 2) if nz_inc else 0.0,
            "top5_incentive_pct": round(sum(w for _, w in nz_inc[:5]) / tot_inc * 100.0, 2) if nz_inc else 0.0,
            "direct_owner_burn_pct": round(min(direct_burn_pct, 100.0), 2),
            "owner_coldkey_capture_pct": round(min(owner_ck_capture_pct, 100.0), 2),
            "owner_coldkey": s["owner_coldkey"],
            "owner_hotkey": s["owner_hotkey"],
            "tao_pool": s["tao_pool"],
            "alpha_price_tao": s["alpha_price_tao"],
            "alpha_out_tao_equiv_per_day": s["alpha_out_tao_equiv_per_day"],
            "network_emission_share_pct": round(100.0 * s["alpha_out_tao_equiv_per_day"] / total_em, 3),
            "validator_convergence": val_conv,
            "top3_miners": top_miners[:3],
        })

    # Compute network-wide statistics
    paid_counts = [x["active_paid_miners"] for x in subnets_out]
    top1_shares = [x["top1_incentive_pct"] for x in subnets_out]
    top3_shares = [x["top3_incentive_pct"] for x in subnets_out]

    def rollup(pred):
        sub = [x for x in subnets_out if pred(x)]
        em = sum(x["alpha_out_tao_equiv_per_day"] for x in sub)
        return {
            "subnets": len(sub),
            "subnet_share_pct": round(100.0 * len(sub) / len(subnets_out), 2),
            "tao_equiv_per_day": round(em, 2),
            "network_emission_share_pct": round(100.0 * em / total_em, 2),
        }

    # Exact emission-weighted owner burn / self-capture across all subnets
    ew_direct_burn_tao = sum(x["alpha_out_tao_equiv_per_day"] * x["direct_owner_burn_pct"] / 100.0 for x in subnets_out)
    ew_ck_capture_tao = sum(x["alpha_out_tao_equiv_per_day"] * x["owner_coldkey_capture_pct"] / 100.0 for x in subnets_out)

    # Top-30 validator convergence rollups
    v30 = [x for x in subnets_out if x["validator_convergence"] is not None]
    v30_em = sum(x["alpha_out_tao_equiv_per_day"] for x in v30)
    v30_100_top1 = [x for x in v30 if x["validator_convergence"]["top1_agreement_pct"] == 100.0]
    v30_ge80_top1 = [x for x in v30 if x["validator_convergence"]["top1_agreement_pct"] >= 80.0]
    v30_ge80_top3 = [x for x in v30 if x["validator_convergence"]["top3_order_agreement_pct"] >= 80.0]

    multi_subnet_owners = [
        {"coldkey": ck, "subnet_count": len(nus), "netuids": sorted(nus),
         "total_tao_equiv_per_day": round(sum(subnet_base[n]["alpha_out_tao_equiv_per_day"] for n in nus), 2)}
        for ck, nus in owner_subnets_by_ck.items() if len(nus) >= 2
    ]
    multi_subnet_owners.sort(key=lambda x: (-x["subnet_count"], -x["total_tao_equiv_per_day"]))

    multi_subnet_miners = [
        {"coldkey": ck, "top5_subnet_count": len(nus), "top1_subnet_count": len(miner_top1_subnets_by_ck[ck]),
         "netuids": sorted(nus)}
        for ck, nus in miner_subnets_by_ck.items() if len(nus) >= 3
    ]
    multi_subnet_miners.sort(key=lambda x: (-x["top5_subnet_count"], -x["top1_subnet_count"]))

    summary = {
        "finney_block": blk,
        "total_networks_counter": total_networks,
        "active_subnets_scanned": len(subnets_out),
        "total_registered_uids": total_reg_uids,
        "total_active_paid_miners": total_paid_miners,
        "network_wide_paid_uid_pct": round(100.0 * total_paid_miners / max(total_reg_uids, 1), 2),
        "median_paid_miners_per_subnet": statistics.median(paid_counts),
        "mean_paid_miners_per_subnet": round(statistics.mean(paid_counts), 2),
        "median_top1_incentive_pct": round(statistics.median(top1_shares), 2),
        "median_top3_incentive_pct": round(statistics.median(top3_shares), 2),
        "total_subnet_tao_pool": round(total_tao_pool, 2),
        "total_alpha_out_tao_equiv_per_day": round(total_em, 2),
        "emission_weighted_direct_owner_burn_tao_day": round(ew_direct_burn_tao, 2),
        "emission_weighted_direct_owner_burn_pct": round(100.0 * ew_direct_burn_tao / total_em, 2),
        "emission_weighted_owner_coldkey_capture_tao_day": round(ew_ck_capture_tao, 2),
        "emission_weighted_owner_coldkey_capture_pct": round(100.0 * ew_ck_capture_tao / total_em, 2),
        "buckets": {
            "direct_owner_burn_ge_90pct": rollup(lambda x: x["direct_owner_burn_pct"] >= 90.0),
            "direct_owner_burn_ge_50pct": rollup(lambda x: x["direct_owner_burn_pct"] >= 50.0),
            "owner_coldkey_capture_ge_90pct": rollup(lambda x: x["owner_coldkey_capture_pct"] >= 90.0),
            "owner_coldkey_capture_ge_50pct": rollup(lambda x: x["owner_coldkey_capture_pct"] >= 50.0),
            "single_paid_miner_eq_1": rollup(lambda x: x["active_paid_miners"] == 1),
            "paid_miners_le_5": rollup(lambda x: x["active_paid_miners"] <= 5),
            "paid_miners_le_10": rollup(lambda x: x["active_paid_miners"] <= 10),
            "paid_miners_le_20": rollup(lambda x: x["active_paid_miners"] <= 20),
            "top1_miner_ge_50pct": rollup(lambda x: x["top1_incentive_pct"] >= 50.0),
            "top3_miners_ge_80pct": rollup(lambda x: x["top3_incentive_pct"] >= 80.0),
        },
        "top30_validator_convergence": {
            "subnets_checked": len(v30),
            "top30_share_of_network_emissions_pct": round(100.0 * v30_em / total_em, 2),
            "subnets_with_100pct_same_top1_uid": len(v30_100_top1),
            "subnets_with_ge80pct_same_top1_uid": len(v30_ge80_top1),
            "subnets_with_ge80pct_same_top3_order": len(v30_ge80_top3),
            "mean_top1_validator_agreement_pct": round(
                statistics.mean(x["validator_convergence"]["top1_agreement_pct"] for x in v30), 2
            ),
            "median_top1_validator_agreement_pct": round(
                statistics.median(x["validator_convergence"]["top1_agreement_pct"] for x in v30), 2
            ),
        },
        "multi_subnet_owner_coldkeys_count": len(multi_subnet_owners),
        "multi_subnet_top5_miner_coldkeys_ge3_count": len(multi_subnet_miners),
    }

    report = {
        "audit_name": "bittensor_network_wide_finney_census",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "summary": summary,
        "top_25_subnets_by_emission": sorted(subnets_out, key=lambda x: -x["alpha_out_tao_equiv_per_day"])[:25],
        "multi_subnet_owners": multi_subnet_owners[:20],
        "multi_subnet_top5_miners": multi_subnet_miners[:20],
        "all_subnets": subnets_out,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\nCompleted in {report['elapsed_seconds']}s -> {OUT_PATH}")
    print(f"Active subnets: {summary['active_subnets_scanned']} | Registered UIDs: {summary['total_registered_uids']:,} | Paid miners: {summary['total_active_paid_miners']:,} ({summary['network_wide_paid_uid_pct']}%)")
    print(f"Median paid miners/subnet: {summary['median_paid_miners_per_subnet']} | Median Top-1: {summary['median_top1_incentive_pct']}% | Median Top-3: {summary['median_top3_incentive_pct']}%")
    print(f"Total daily TAO-equiv emissions: {summary['total_alpha_out_tao_equiv_per_day']:,.1f} TAO/d")
    print(f"EMISSION-WEIGHTED DIRECT OWNER BURN: {summary['emission_weighted_direct_owner_burn_pct']}% ({summary['emission_weighted_direct_owner_burn_tao_day']:,.1f} TAO/d)")
    print(f"EMISSION-WEIGHTED OWNER COLDKEY CAPTURE: {summary['emission_weighted_owner_coldkey_capture_pct']}% ({summary['emission_weighted_owner_coldkey_capture_tao_day']:,.1f} TAO/d)")
    print("\n=== NETWORK BUCKETS ===")
    for k, v in summary["buckets"].items():
        print(f"  {k:32s}: {v['subnets']:3d}/{summary['active_subnets_scanned']} subnets ({v['subnet_share_pct']:5.1f}%) | {v['network_emission_share_pct']:5.1f}% of ALL TAO emissions ({v['tao_equiv_per_day']:7.1f} TAO/d)")
    print("\n=== TOP-30 VALIDATOR CONVERGENCE ===")
    print(json.dumps(summary["top30_validator_convergence"], indent=2))
    print("\n=== TOP 15 SUBNETS BY DAILY EMISSION ===")
    for x in report["top_25_subnets_by_emission"][:15]:
        vc = x["validator_convergence"]
        vc_s = f"{vc['top1_agreement_pct']:5.1f}%" if vc else "  N/A"
        print(
            f"  SN{x['netuid']:3d} ({x['name'][:18]:18s}): {x['alpha_out_tao_equiv_per_day']:6.1f} TAO/d ({x['network_emission_share_pct']:4.1f}%) | "
            f"paid={x['active_paid_miners']:3d}/{x['registered_uids']:3d} | top1={x['top1_incentive_pct']:5.1f}% top3={x['top3_incentive_pct']:5.1f}% | "
            f"burn={x['direct_owner_burn_pct']:5.1f}% ck_cap={x['owner_coldkey_capture_pct']:5.1f}% | val_top1={vc_s}"
        )


if __name__ == "__main__":
    main()
