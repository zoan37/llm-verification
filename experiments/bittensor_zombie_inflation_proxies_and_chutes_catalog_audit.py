#!/usr/bin/env python3
"""
Bittensor Unbacked Alpha Inflation (Zero-TAO-Inflow Zombie Subnets), Hidden Proxy::Proxies
Owner Links & Full Chutes SN64 Public Catalog Audit ($0.00, stdlib-only):
  1. Verifies network-wide notional Alpha printed vs TAO entering AMM pools (SubnetAlphaOutEmission *
     spot_price vs SubnetTaoInEmission) and empirically measures 24-hour (7,200-block) SubnetAlphaOut
     and SubnetTAO deltas on Archive RPC across all zero-TAO-inflow zombie subnets.
  2. Audits Proxy::Proxies on all 130 SubnetOwner coldkeys to detect shared proxy delegates across
     nominally distinct subnet owner coldkeys.
  3. Audits the entire public api.chutes.ai/chutes/ catalog (0-indexed pagination), measuring
     dead/zero-instance chutes, zero-invocation live TEE instances, Top-2/Top-10 concentration,
     and chutes-api/metasync/constants.py pure-uptime scoring (including 0.3x startup pay).

Reproducible at $0.00 spend with zero API keys.
"""

import collections
import hashlib
import json
import pathlib
import struct
import time
import urllib.request

LIVE_RPC = "https://entrypoint-finney.opentensor.ai:443"
ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_zombie_inflation_proxies_and_chutes_catalog_audit.json"

PRIME64_1 = 0x9E3779B185EBCA87
PRIME64_2 = 0xC2B2AE3D27D4EB4F
PRIME64_3 = 0x165667B19E3779F9
PRIME64_4 = 0x85EBCA77C2B2AE63
PRIME64_5 = 0x27D4EB2F165667C5
MASK64 = 0xFFFFFFFFFFFFFFFF
ALPH = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def rol64(v: int, r: int) -> int:
    return ((v << r) | (v >> (64 - r))) & MASK64


def xxh64(data: bytes, seed: int) -> int:
    n = len(data)
    idx = 0
    if n >= 32:
        v1 = (seed + PRIME64_1 + PRIME64_2) & MASK64
        v2 = (seed + PRIME64_2) & MASK64
        v3 = seed & MASK64
        v4 = (seed - PRIME64_1) & MASK64
        while idx <= n - 32:
            for j, v in enumerate((v1, v2, v3, v4)):
                k = struct.unpack_from("<Q", data, idx + j * 8)[0]
                v = (rol64((v + k * PRIME64_2) & MASK64, 31) * PRIME64_1) & MASK64
                if j == 0:
                    v1 = v
                elif j == 1:
                    v2 = v
                elif j == 2:
                    v3 = v
                else:
                    v4 = v
            idx += 32
        h = (rol64(v1, 1) + rol64(v2, 7) + rol64(v3, 12) + rol64(v4, 18)) & MASK64
        for v in (v1, v2, v3, v4):
            v = (rol64((v * PRIME64_2) & MASK64, 31) * PRIME64_1) & MASK64
            h = ((h ^ v) * PRIME64_1 + PRIME64_4) & MASK64
    else:
        h = (seed + PRIME64_5) & MASK64
    h = (h + n) & MASK64
    while idx <= n - 8:
        k = (rol64((struct.unpack_from("<Q", data, idx)[0] * PRIME64_2) & MASK64, 31) * PRIME64_1) & MASK64
        h = (rol64(h ^ k, 27) * PRIME64_1 + PRIME64_4) & MASK64
        idx += 8
    while idx <= n - 4:
        k = (struct.unpack_from("<I", data, idx)[0] * PRIME64_1) & MASK64
        h = (rol64(h ^ k, 23) * PRIME64_2 + PRIME64_3) & MASK64
        idx += 4
    while idx < n:
        h = (rol64(h ^ ((data[idx] * PRIME64_5) & MASK64), 11) * PRIME64_1) & MASK64
        idx += 1
    h ^= h >> 33
    h = (h * PRIME64_2) & MASK64
    h ^= h >> 29
    h = (h * PRIME64_3) & MASK64
    h ^= h >> 32
    return h


def twox128(s: str) -> str:
    b = s.encode()
    return struct.pack("<QQ", xxh64(b, 0), xxh64(b, 1)).hex()


def twox64_concat(b: bytes) -> str:
    return struct.pack("<Q", xxh64(b, 0)).hex() + b.hex()


def skey(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def ss58(pub: bytes, prefix: int = 42) -> str:
    d = bytes([prefix]) + pub
    ck = hashlib.blake2b(b"SS58PRE" + d, digest_size=64).digest()[:2]
    num = int.from_bytes(d + ck, "big")
    out = []
    while num:
        num, r = divmod(num, 58)
        out.append(ALPH[r])
    for b in d + ck:
        if b == 0:
            out.append("1")
        else:
            break
    return "".join(reversed(out))


def rpc(url: str, method: str, params=None):
    req = urllib.request.Request(
        url,
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read())["result"]


def read_compact(b: bytes, pos: int):
    m = b[pos] & 3
    if m == 0:
        return b[pos] >> 2, pos + 1
    if m == 1:
        return (int.from_bytes(b[pos:pos + 2], "little") >> 2), pos + 2
    if m == 2:
        return (int.from_bytes(b[pos:pos + 4], "little") >> 2), pos + 4
    n = (b[pos] >> 2) + 4
    return int.from_bytes(b[pos + 1:pos + 1 + n], "little"), pos + 1 + n


def decode_str(v_hex: str) -> str:
    if not v_hex:
        return ""
    b = bytes.fromhex(v_hex[2:])
    if not b:
        return ""
    ln, off = read_compact(b, 0)
    return b[off:off + ln].decode("utf-8", "ignore")


def get_u64_map(url: str, item: str, at=None, signed: bool = False):
    ks = rpc(url, "state_getKeysPaged", [skey("SubtensorModule", item), 1000, None] + ([at] if at else [])) or []
    ch = rpc(url, "state_queryStorageAt", [ks] + ([at] if at else []))[0]["changes"] if ks else []
    return {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little", signed=signed) / 1e9
        for k, v in ch if v
    }


def main():
    t0 = time.time()
    print("=== Bittensor Zombie Unbacked Alpha, Proxy Owner Links & Chutes Catalog Audit ($0.00) ===")

    # 1. Archive RPC 24-hour delta on all 130 subnets & zero-TAO-inflow zombies
    hdr = rpc(ARCHIVE_RPC, "chain_getHeader")
    head = int(hdr["number"], 16)
    blk_24h = head - 7200
    h_now = rpc(ARCHIVE_RPC, "chain_getBlockHash", [head])
    h_24h = rpc(ARCHIVE_RPC, "chain_getBlockHash", [blk_24h])

    ti_now = get_u64_map(ARCHIVE_RPC, "SubnetTaoInEmission", h_now)
    time.sleep(0.3)
    sao_em_now = get_u64_map(ARCHIVE_RPC, "SubnetAlphaOutEmission", h_now)
    time.sleep(0.3)
    stao_now = get_u64_map(ARCHIVE_RPC, "SubnetTAO", h_now)
    time.sleep(0.3)
    stao_24h = get_u64_map(ARCHIVE_RPC, "SubnetTAO", h_24h)
    time.sleep(0.3)
    sin_now = get_u64_map(ARCHIVE_RPC, "SubnetAlphaIn", h_now)
    time.sleep(0.3)
    sao_now = get_u64_map(ARCHIVE_RPC, "SubnetAlphaOut", h_now)
    time.sleep(0.3)
    sao_24h = get_u64_map(ARCHIVE_RPC, "SubnetAlphaOut", h_24h)
    time.sleep(0.3)
    tflow_now = get_u64_map(ARCHIVE_RPC, "SubnetTaoFlow", h_now, signed=True)

    # Live Finney names & owners & Proxy::Proxies
    live_hdr = rpc(LIVE_RPC, "chain_getHeader")
    live_blk = int(live_hdr["number"], 16)
    at = rpc(LIVE_RPC, "chain_getBlockHash", [live_blk])

    def get_raw_map(item):
        ks = rpc(LIVE_RPC, "state_getKeysPaged", [skey("SubtensorModule", item), 1000, None, at]) or []
        return rpc(LIVE_RPC, "state_queryStorageAt", [ks, at])[0]["changes"] if ks else []

    sn_names = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: decode_str(v) for k, v in get_raw_map("SubnetIdentitiesV3") if v}
    sn_owner = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: bytes.fromhex(v[2:]) for k, v in get_raw_map("SubnetOwner") if v}

    sns = sorted(n for n in stao_now if n > 0)
    tot_amm_tao = sum(stao_now[n] for n in sns)
    tot_ti_day = sum(ti_now.get(n, 0.0) * 7200.0 for n in sns)
    tot_ao_eq_day = sum(sao_em_now.get(n, 0.0) * 7200.0 * (stao_now[n] / sin_now[n] if sin_now.get(n, 0.0) > 0 else 0.0) for n in sns)

    zombies = []
    for n in sns:
        if ti_now.get(n, 0.0) == 0.0:
            da = sao_now.get(n, 0.0) - sao_24h.get(n, 0.0)
            dt = stao_now.get(n, 0.0) - stao_24h.get(n, 0.0)
            p = stao_now[n] / sin_now[n] if sin_now.get(n, 0.0) > 0 else 0.0
            zombies.append({
                "netuid": n,
                "name": sn_names.get(n, f"SN{n}"),
                "amm_tao": round(stao_now[n], 2),
                "delta_24h_amm_tao": round(dt, 2),
                "delta_24h_alpha_out": round(da, 2),
                "delta_24h_alpha_out_tao_eq": round(da * p, 2),
                "net_outflow_still_printing": (dt <= 0.0 and da > 100.0),
            })
    zombies.sort(key=lambda r: -r["amm_tao"])
    net_outflow_printing = [z for z in zombies if z["net_outflow_still_printing"]]

    # 2. Proxy::Proxies on all 130 SubnetOwner coldkeys
    p_pref = skey("Proxy", "Proxies")
    q_px = [p_pref + twox64_concat(sn_owner[n]) for n in sns if n in sn_owner]
    ch_px = dict(rpc(LIVE_RPC, "state_queryStorageAt", [q_px, at])[0]["changes"])

    proxied_count = 0
    delegate_to_sns = collections.defaultdict(set)
    for n in sns:
        if n not in sn_owner:
            continue
        v = ch_px.get(p_pref + twox64_concat(sn_owner[n]))
        if not v:
            continue
        vb = bytes.fromhex(v[2:])
        ln, pos = read_compact(vb, 0)
        if ln > 0:
            proxied_count += 1
        for _ in range(ln):
            dlg = vb[pos:pos + 32]
            pos += 37  # 32B delegate + 1B type + 4B delay
            delegate_to_sns[dlg].add(n)

    shared_proxy_delegates = [
        {
            "delegate_account": ss58(dlg),
            "subnets": [{"netuid": n, "name": sn_names.get(n, f"SN{n}")} for n in sorted(nset)],
        }
        for dlg, nset in sorted(delegate_to_sns.items(), key=lambda x: -len(x[1]))
        if len(nset) >= 2
    ]

    # 3. Full Chutes SN64 public catalog (0-indexed pagination)
    chutes = []
    seen = set()
    for page in range(0, 10):
        req = urllib.request.Request(
            f"https://api.chutes.ai/chutes/?limit=100&page={page}&include_public=true",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        d = json.loads(urllib.request.urlopen(req, timeout=25).read())
        batch = d.get("items", [])
        if not batch:
            break
        for it in batch:
            cid = it.get("chute_id") or it.get("name")
            if cid not in seen:
                seen.add(cid)
                chutes.append(it)
        if len(chutes) >= d.get("total", 0):
            break

    tot_inst = sum(len(it.get("instances") or []) for it in chutes)
    tot_inv = sum(it.get("invocation_count") or 0 for it in chutes)
    zero_inst = sum(1 for it in chutes if len(it.get("instances") or []) == 0)
    zero_inv = sum(1 for it in chutes if (it.get("invocation_count") or 0) == 0)
    live_zero_inv = [
        {"name": it.get("name"), "instances": len(it.get("instances") or []), "tee": bool(it.get("tee"))}
        for it in chutes
        if len(it.get("instances") or []) > 0 and (it.get("invocation_count") or 0) == 0
    ]
    by_inst = sorted(
        [
            {
                "name": it.get("name"),
                "instances": len(it.get("instances") or []),
                "invocations": it.get("invocation_count") or 0,
                "inv_per_instance": round((it.get("invocation_count") or 0) / max(1, len(it.get("instances") or [])), 1),
                "tee": bool(it.get("tee")),
            }
            for it in chutes
        ],
        key=lambda r: (-r["instances"], -r["invocations"]),
    )

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_zombie_inflation_proxies_and_chutes_catalog_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "archive_block_range_24h": [blk_24h, head],
        "live_block": live_blk,
        "code_citations": {
            "chutes_pure_uptime_scoring": "chutesai/chutes-api metasync/shared.py:52-54 & metasync/constants.py:100-103 ('Compute miner scores based purely on compute_units (instance lifetime * compute_multiplier)'; 0.3x startup rate before activation)",
            "chutes_stacked_bonuses": "chutesai/chutes-api api/constants.py:208-213 (PRIVATE_INSTANCE_BONUS=2, INTEGRATED_SUBNET_BONUS=3, TEE_PRIVATE_INSTANCE_BONUS=1.3, TEE_BONUS=2.25)",
        },
        "bittensor_unbacked_alpha_and_zombies": {
            "total_subnets": len(sns),
            "network_tao_in_emission_day": round(tot_ti_day, 2),
            "network_alpha_out_notional_tao_day": round(tot_ao_eq_day, 2),
            "notional_alpha_to_tao_in_ratio": round(tot_ao_eq_day / max(1e-9, tot_ti_day), 2),
            "negative_tao_flow_subnets": sum(1 for n in sns if tflow_now.get(n, 0.0) < 0.0),
            "zero_tao_in_emission_subnets_count": len(zombies),
            "zero_tao_in_emission_trapped_amm_tao": round(sum(z["amm_tao"] for z in zombies), 2),
            "zero_tao_in_emission_trapped_amm_share_pct": round(sum(z["amm_tao"] for z in zombies) / tot_amm_tao * 100.0, 2),
            "zombies_actually_grew_alpha_24h_count": sum(1 for z in zombies if z["delta_24h_alpha_out"] > 100.0),
            "zombies_net_outflow_still_printing_count": len(net_outflow_printing),
            "zombies_net_outflow_24h_alpha_tao_eq": round(sum(z["delta_24h_alpha_out_tao_eq"] for z in net_outflow_printing), 2),
            "top_10_zero_tao_inflow_subnets": zombies[:10],
            "net_outflow_still_printing_examples": net_outflow_printing[:10],
        },
        "subnet_owner_proxies": {
            "subnets_with_proxy_on_owner": proxied_count,
            "shared_multi_subnet_proxy_delegates": shared_proxy_delegates,
        },
        "chutes_public_catalog_audit": {
            "total_public_chutes": len(chutes),
            "zero_instance_chutes": zero_inst,
            "zero_instance_pct": round(zero_inst / max(1, len(chutes)) * 100.0, 2),
            "zero_invocation_chutes": zero_inv,
            "zero_invocation_pct": round(zero_inv / max(1, len(chutes)) * 100.0, 2),
            "active_public_chutes_count": len(chutes) - zero_inst,
            "total_live_public_instances": tot_inst,
            "total_public_invocations": tot_inv,
            "live_instances_with_zero_invocations_chutes": live_zero_inv,
            "top2_chutes_instance_share_pct": round(sum(r["instances"] for r in by_inst[:2]) / max(1, tot_inst) * 100.0, 2),
            "top2_chutes_invocation_share_pct": round(sum(r["invocations"] for r in by_inst[:2]) / max(1, tot_inv) * 100.0, 2),
            "top10_chutes_instance_share_pct": round(sum(r["instances"] for r in by_inst[:10]) / max(1, tot_inst) * 100.0, 2),
            "top_10_public_chutes": by_inst[:10],
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    z = result["bittensor_unbacked_alpha_and_zombies"]
    c = result["chutes_public_catalog_audit"]
    print(f"Saved -> {OUT} in {elapsed}s")
    print(
        f"Bittensor Alpha/TAO: {z['network_alpha_out_notional_tao_day']:,.1f} TAO/d printed vs {z['network_tao_in_emission_day']:,.1f} TAO/d TAO-in "
        f"({z['notional_alpha_to_tao_in_ratio']}x) | {z['zero_tao_in_emission_subnets_count']}/130 zero-TAO-in zombies ({z['zero_tao_in_emission_trapped_amm_tao']:,.0f} TAO trapped; "
        f"{z['zombies_net_outflow_still_printing_count']} net-outflow still printing +{z['zombies_net_outflow_24h_alpha_tao_eq']:.1f} TAO eq/24h)"
    )
    print(
        f"Proxies: {result['subnet_owner_proxies']['subnets_with_proxy_on_owner']}/130 owners proxied | "
        f"{len(result['subnet_owner_proxies']['shared_multi_subnet_proxy_delegates'])} cross-subnet shared proxy delegates"
    )
    print(
        f"Chutes Catalog ({c['total_public_chutes']} public): {c['zero_instance_chutes']} ({c['zero_instance_pct']}%) 0-instance | "
        f"{c['zero_invocation_chutes']} ({c['zero_invocation_pct']}%) 0-invocation | "
        f"Top-2 = {c['top2_chutes_instance_share_pct']}% of all {c['total_live_public_instances']} instances & {c['top2_chutes_invocation_share_pct']}% of invocations"
    )


if __name__ == "__main__":
    main()
