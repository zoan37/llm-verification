#!/usr/bin/env python3
"""
Bittensor 130-Subnet Hidden ChildKey Delegation Graph, Axon Ghost/Collision Census
& dTAO AMM Liquidity Depth Audit ($0.00).

Atomic Finney Substrate RPC audit (zero third-party IPs logged; IP collisions use
salted/truncated SHA-256 hashes only) covering ALL 130 active subnets:
  1. ChildKeys / ParentKeys proxy-validation graph:
       - For every subnet owner hotkey across all 130 subnets: how many external
         validators delegate their stake directly to the subnet owner via ChildKeys
       - For #1 validator tao.bot across all 130 subnets: how often it delegates
         >=50% / >=90% to a child key (and directly to SubnetOwnerHotkey), and how
         many parent validators proxy into tao.bot
  2. AxonInfo ghost-endpoint & anonymized IP-collision census across ALL meaningful
     (>=1.0% Incentive) miners on all 130 subnets
  3. dTAO AMM pool depth (SubnetTAO) vs daily paper alpha emissions dilution analysis
     across all 130 subnets.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import pathlib
import statistics
import sys
import time
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
OLIG_PATH = ROOT / "results" / "bittensor_validator_oligarchy_audit.json"
OUT_PATH = ROOT / "results" / "bittensor_childkeys_axons_and_amm_audit.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    decode_compact,
    decode_vec_u16,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    ss58_encode,
    storage_key,
)


def decode_childkeys(hex_str: str | None) -> list[tuple[float, str]]:
    if not hex_str:
        return []
    b = bytes.fromhex(hex_str[2:])
    n, off = decode_compact(b, 0)
    out = []
    for _ in range(n):
        prop = int.from_bytes(b[off:off + 8], "little")
        off += 8
        hk = ss58_encode(b[off:off + 32])
        off += 32
        out.append((round(prop / ((1 << 64) - 1) * 100.0, 2), hk))
    return out


def decode_axon_class(hex_str: str | None) -> tuple[str, str | None, int]:
    """Classify AxonInfo without retaining raw IP strings. Returns (category, ip_hash12, port)."""
    if not hex_str:
        return ("none", None, 0)
    b = bytes.fromhex(hex_str[2:])
    if len(b) < 31:
        return ("malformed", None, 0)
    ip_int = int.from_bytes(b[12:28], "little")
    port = int.from_bytes(b[28:30], "little")
    ip_type = b[30]
    if ip_int == 0:
        return ("zero_ip", None, port)
    try:
        ip_obj = ipaddress.IPv4Address(ip_int) if ip_type == 4 else ipaddress.IPv6Address(ip_int)
        if ip_obj.is_unspecified:
            return ("zero_ip", None, port)
        if ip_obj.is_loopback or ip_obj.is_private or ip_obj.is_reserved:
            return ("private_or_loopback", None, port)
        h = hashlib.sha256(f"finney-axon:{ip_obj}".encode()).hexdigest()[:12]
        return ("public_ip", h, port)
    except Exception:
        return ("malformed", None, port)


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    olig = json.loads(OLIG_PATH.read_text())
    subnets = census["all_subnets"]
    by_nu = {s["netuid"]: s for s in subnets}
    taobot_hk = olig["top_25_validators_by_coldkey"][0]["primary_hotkey"]

    bh = rpc_call("chain_getFinalizedHead", [])
    hdr = rpc_call("chain_getHeader", [bh])
    blk = int(hdr["number"], 16)
    print(f"=== Bittensor ChildKeys, Ghost Axons & dTAO AMM Audit (block {blk}, $0.00) ===", flush=True)

    # Phase 1: Owner ParentKeys + tao.bot ChildKeys/ParentKeys across ALL 130 subnets
    own_pk_keys = {}
    tb_ck_keys = {}
    tb_pk_keys = {}
    tb_b2 = blake2_128_concat(ss58_decode(taobot_hk))
    for s in subnets:
        nu = s["netuid"]
        bnu = nu.to_bytes(2, "little")
        tb_ck_keys[nu] = storage_key("ChildKeys", tb_b2, bnu)
        tb_pk_keys[nu] = storage_key("ParentKeys", tb_b2, bnu)
        if s["owner_hotkey"]:
            own_pk_keys[nu] = storage_key("ParentKeys", blake2_128_concat(ss58_decode(s["owner_hotkey"])), bnu)

    print(f"[1/3] Fetching Owner ParentKeys & tao.bot ChildKeys/ParentKeys across 130 subnets...", flush=True)
    kv_ck = query_keys_atomic(
        list(own_pk_keys.values()) + list(tb_ck_keys.values()) + list(tb_pk_keys.values()),
        bh,
        chunk_size=150,
    )

    owner_parent_counts = []
    total_owner_parent_links = 0
    subnets_owner_has_parents = 0
    subnets_owner_ge10_parents = 0
    unique_parents_to_owners = set()

    tb_delegates_ge50 = 0
    tb_delegates_ge90 = 0
    tb_delegates_to_owner_ge50 = 0
    tb_total_parent_links = 0
    tb_subnets_with_parents = 0
    tb_child_rows = []

    for s in subnets:
        nu = s["netuid"]
        own_pa = decode_childkeys(kv_ck.get(own_pk_keys.get(nu, ""))) if nu in own_pk_keys else []
        if own_pa:
            subnets_owner_has_parents += 1
            total_owner_parent_links += len(own_pa)
            if len(own_pa) >= 10:
                subnets_owner_ge10_parents += 1
            for _, phk in own_pa:
                unique_parents_to_owners.add(phk)
            owner_parent_counts.append({
                "netuid": nu,
                "name": s["name"],
                "tao_equiv_per_day": s["alpha_out_tao_equiv_per_day"],
                "parent_validators_delegating_to_owner": len(own_pa),
                "parents_at_100pct": sum(1 for p, _ in own_pa if p >= 99.9),
            })

        tb_ch = decode_childkeys(kv_ck.get(tb_ck_keys[nu]))
        tb_pa = decode_childkeys(kv_ck.get(tb_pk_keys[nu]))
        if tb_pa:
            tb_subnets_with_parents += 1
            tb_total_parent_links += len(tb_pa)
        tot_out = sum(p for p, _ in tb_ch)
        to_own = sum(p for p, chk in tb_ch if chk == s["owner_hotkey"])
        if tot_out >= 50.0:
            tb_delegates_ge50 += 1
        if tot_out >= 90.0:
            tb_delegates_ge90 += 1
        if to_own >= 50.0:
            tb_delegates_to_owner_ge50 += 1
        if tot_out >= 50.0 or len(tb_pa) >= 10:
            tb_child_rows.append({
                "netuid": nu,
                "name": s["name"],
                "tao_equiv_per_day": s["alpha_out_tao_equiv_per_day"],
                "taobot_parent_count": len(tb_pa),
                "taobot_outbound_child_pct": round(tot_out, 2),
                "taobot_to_owner_pct": round(to_own, 2),
            })

    owner_parent_counts.sort(key=lambda x: -x["parent_validators_delegating_to_owner"])
    tb_child_rows.sort(key=lambda x: -x["tao_equiv_per_day"])

    # Phase 2: Fetch Incentive vectors + hotkeys + Axons for ALL meaningful (>=1.0%) miners across all 130 subnets
    print(f"[2/3] Fetching Incentive & hotkeys for all >=1% miners across 130 subnets...", flush=True)
    inc_keys = {s["netuid"]: storage_key("Incentive", s["netuid"].to_bytes(2, "little")) for s in subnets}
    inc_kv = query_keys_atomic(list(inc_keys.values()), bh, chunk_size=150)

    meaningful_uid_reqs = {}
    meaningful_share = {}
    for s in subnets:
        nu = s["netuid"]
        vec = decode_vec_u16(inc_kv.get(inc_keys[nu]))
        tot = sum(vec)
        if not tot:
            continue
        bnu = nu.to_bytes(2, "little")
        for u, w in enumerate(vec):
            if w > 0 and (100.0 * w / tot) >= 1.0:
                meaningful_uid_reqs[(nu, u)] = storage_key("Keys", bnu, u.to_bytes(2, "little"))
                meaningful_share[(nu, u)] = (w / tot)

    hk_kv = query_keys_atomic(list(meaningful_uid_reqs.values()), bh, chunk_size=180)
    axon_reqs = {}
    miner_hk_by_nu_uid = {}
    for (nu, u), sk in meaningful_uid_reqs.items():
        v = hk_kv.get(sk)
        if v:
            hk = ss58_encode(bytes.fromhex(v[2:])[:32])
            miner_hk_by_nu_uid[(nu, u)] = hk
            axon_reqs[(nu, u)] = storage_key("Axons", nu.to_bytes(2, "little"), blake2_128_concat(ss58_decode(hk)))

    print(f"[3/3] Fetching AxonInfo for {len(axon_reqs)} meaningful (>=1%) miners across 130 subnets...", flush=True)
    ax_kv = query_keys_atomic(list(axon_reqs.values()), bh, chunk_size=180)

    ax_cats = Counter()
    ax_tao_by_cat = defaultdict(float)
    ip_hash_to_uids = defaultdict(list)
    ip_hash_to_subnets = defaultdict(set)
    tot_meaningful_tao = 0.0

    for (nu, u), sk in axon_reqs.items():
        cat, iph, port = decode_axon_class(ax_kv.get(sk))
        miner_tao = by_nu[nu]["alpha_out_tao_equiv_per_day"] * 0.5 * meaningful_share[(nu, u)]
        tot_meaningful_tao += miner_tao
        ax_cats[cat] += 1
        ax_tao_by_cat[cat] += miner_tao
        if iph:
            ip_hash_to_uids[iph].append((nu, u))
            ip_hash_to_subnets[iph].add(nu)

    shared_ip_clusters = [
        {"ip_hash12": iph, "uid_count": len(ulist), "subnet_count": len(ip_hash_to_subnets[iph]),
         "netuids": sorted(ip_hash_to_subnets[iph])}
        for iph, ulist in ip_hash_to_uids.items() if len(ulist) >= 2
    ]
    shared_ip_clusters.sort(key=lambda x: (-x["uid_count"], -x["subnet_count"]))
    uids_on_shared_ips = sum(c["uid_count"] for c in shared_ip_clusters)
    cross_subnet_ip_clusters = [c for c in shared_ip_clusters if c["subnet_count"] >= 2]
    no_public_axon_cnt = ax_cats["none"] + ax_cats["zero_ip"] + ax_cats["private_or_loopback"] + ax_cats["malformed"]
    no_public_axon_tao = sum(ax_tao_by_cat[k] for k in ("none", "zero_ip", "private_or_loopback", "malformed"))

    # Phase 3: dTAO AMM Pool Liquidity & Daily Dilution Analysis across all 130 subnets
    pools = sorted(subnets, key=lambda s: -s["tao_pool"])
    tot_tao_pool = sum(s["tao_pool"] for s in subnets) or 1.0
    top10_pool_tao = sum(s["tao_pool"] for s in pools[:10])
    top20_pool_tao = sum(s["tao_pool"] for s in pools[:20])
    median_pool_tao = statistics.median(s["tao_pool"] for s in subnets)
    lt5k_pool = [s for s in subnets if s["tao_pool"] < 5000.0]
    lt10k_pool = [s for s in subnets if s["tao_pool"] < 10000.0]

    dilution_rows = []
    for s in subnets:
        if s["tao_pool"] > 0 and s["alpha_out_tao_equiv_per_day"] > 0:
            full_day = s["alpha_out_tao_equiv_per_day"] / 0.82
            daily_pct_of_pool = 100.0 * full_day / s["tao_pool"]
            dilution_rows.append({
                "netuid": s["netuid"],
                "name": s["name"],
                "tao_pool": s["tao_pool"],
                "full_alpha_tao_day": round(full_day, 2),
                "daily_emission_pct_of_pool": round(daily_pct_of_pool, 3),
                "days_to_equal_pool": round(s["tao_pool"] / full_day, 1),
            })
    dilution_rows.sort(key=lambda x: -x["daily_emission_pct_of_pool"])
    median_daily_dilution = round(statistics.median(r["daily_emission_pct_of_pool"] for r in dilution_rows), 3)

    report = {
        "audit_name": "bittensor_childkeys_axons_and_amm_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_block": blk,
        "childkey_proxy_graph": {
            "subnets_where_owner_receives_parent_delegations": subnets_owner_has_parents,
            "subnets_where_owner_has_ge10_parent_validators": subnets_owner_ge10_parents,
            "total_parent_to_owner_delegation_links": total_owner_parent_links,
            "unique_parent_validator_hotkeys_delegating_to_owners": len(unique_parents_to_owners),
            "top_15_owner_parent_hubs": owner_parent_counts[:15],
            "taobot_subnets_with_inbound_parents": tb_subnets_with_parents,
            "taobot_total_inbound_parent_links": tb_total_parent_links,
            "taobot_subnets_outbound_delegated_ge50pct": tb_delegates_ge50,
            "taobot_subnets_outbound_delegated_ge90pct": tb_delegates_ge90,
            "taobot_subnets_outbound_to_owner_ge50pct": tb_delegates_to_owner_ge50,
            "taobot_top_subnet_proxy_rows": tb_child_rows[:20],
        },
        "meaningful_miner_axon_census": {
            "meaningful_miners_checked_ge1pct": len(axon_reqs),
            "categories": dict(ax_cats),
            "no_public_axon_count": no_public_axon_cnt,
            "no_public_axon_pct": round(100.0 * no_public_axon_cnt / max(len(axon_reqs), 1), 2),
            "no_public_axon_miner_tao_day": round(no_public_axon_tao, 2),
            "no_public_axon_share_of_meaningful_miner_tao_pct": round(100.0 * no_public_axon_tao / max(tot_meaningful_tao, 1.0), 2),
            "public_ip_unique_hashes": len(ip_hash_to_uids),
            "shared_ip_clusters_ge2_uids": len(shared_ip_clusters),
            "meaningful_uids_on_shared_ips": uids_on_shared_ips,
            "cross_subnet_shared_ip_clusters": len(cross_subnet_ip_clusters),
            "top_shared_ip_clusters": shared_ip_clusters[:15],
        },
        "dtao_amm_liquidity_depth": {
            "total_tao_in_all_130_pools": round(tot_tao_pool, 2),
            "top10_subnets_tao_pool_share_pct": round(100.0 * top10_pool_tao / tot_tao_pool, 2),
            "top20_subnets_tao_pool_share_pct": round(100.0 * top20_pool_tao / tot_tao_pool, 2),
            "median_subnet_tao_pool": round(median_pool_tao, 2),
            "subnets_under_5k_tao_pool": len(lt5k_pool),
            "subnets_under_10k_tao_pool": len(lt10k_pool),
            "median_daily_emission_pct_of_pool": median_daily_dilution,
            "top_15_highest_daily_dilution_subnets": dilution_rows[:15],
        },
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    cg = report["childkey_proxy_graph"]
    ax = report["meaningful_miner_axon_census"]
    am = report["dtao_amm_liquidity_depth"]
    print(f"\nSaved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"ChildKeys: {cg['subnets_where_owner_receives_parent_delegations']}/130 owners receive parent delegations ({cg['total_parent_to_owner_delegation_links']} links from {cg['unique_parent_validator_hotkeys_delegating_to_owners']} unique parent hotkeys; {cg['subnets_where_owner_has_ge10_parent_validators']} owners have >=10 parents!)")
    print(f"tao.bot proxy: inbound {cg['taobot_total_inbound_parent_links']} parent links across {cg['taobot_subnets_with_inbound_parents']} subnets | outbound >=50% on {cg['taobot_subnets_outbound_delegated_ge50pct']} subnets (>=90% on {cg['taobot_subnets_outbound_delegated_ge90pct']}, directly to OWNER >=50% on {cg['taobot_subnets_outbound_to_owner_ge50pct']} subnets!)")
    print(f"Top 8 Owner Parent Hubs: {[(r['netuid'], r['name'][:12], r['parent_validators_delegating_to_owner']) for r in cg['top_15_owner_parent_hubs'][:8]]}")
    print(f"Axons ({ax['meaningful_miners_checked_ge1pct']} >=1% miners): no_public_axon={ax['no_public_axon_count']} ({ax['no_public_axon_pct']}%, taking {ax['no_public_axon_share_of_meaningful_miner_tao_pct']}% of meaningful miner TAO/d!) | categories={ax['categories']}")
    print(f"Shared IP clusters (>=2 UIDs): {ax['shared_ip_clusters_ge2_uids']} clusters covering {ax['meaningful_uids_on_shared_ips']} UIDs ({ax['cross_subnet_shared_ip_clusters']} cross-subnet!)")
    print(f"dTAO AMM Pools: total={am['total_tao_in_all_130_pools']:,.0f} TAO | Top-10={am['top10_subnets_tao_pool_share_pct']}% | Top-20={am['top20_subnets_tao_pool_share_pct']}% | median={am['median_subnet_tao_pool']:,.1f} TAO | <5k TAO={am['subnets_under_5k_tao_pool']}/130 | <10k TAO={am['subnets_under_10k_tao_pool']}/130 | median daily dilution={am['median_daily_emission_pct_of_pool']}% of pool/day")


if __name__ == "__main__":
    main()
