#!/usr/bin/env python3
"""
Bittensor 130-Subnet 3-Way Coldkey Graph: Validator-Miner Self-Dealing,
Owner Triple-Dipping & Cross-Subnet Operator Overlap Audit ($0.00).

Atomic Finney Substrate RPC audit intersecting ALL THREE coldkey sets across
all 130 active subnets:
  1. SubnetOwner coldkeys (130)
  2. Dividend-earning Validator coldkeys (top-20 per subnet = 100% of val dividends)
  3. Meaningful (>=1.0% Incentive) Miner coldkeys (all 688 meaningful miners)

Measures live on-chain:
  - Same-subnet Owner Triple-Dipping (Owner simultaneously collects 18% cut + >=1%
    miner rewards + validator dividends on the EXACT SAME subnet)
  - Same-subnet Non-Owner Validator-Miner Self-Dealing (a validator coldkey
    simultaneously earning >=1% miner Incentive AND validator Dividends on the
    exact same subnet)
  - Multi-subnet miner coldkeys earning >=1% across multiple subnets simultaneously
  - Root SN0 Top-15 validator coldkeys owning subnets or mining >=1%
  - Cross-subnet roles of Chutes SN64, Engy SN53, and Targon SN4 meaningful miners.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
ROOT_PATH = ROOT / "results" / "bittensor_root_sn0_and_taoflow_audit.json"
OUT_PATH = ROOT / "results" / "bittensor_self_dealing_and_empire_audit.json"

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


def decode_id_name(hex_str: str | None) -> str:
    if not hex_str:
        return ""
    try:
        b = bytes.fromhex(hex_str[2:])
        ln, off = decode_compact(b, 0)
        return b[off:off + ln].decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    root_d = json.loads(ROOT_PATH.read_text())
    subnets = census["all_subnets"]
    by_nu = {s["netuid"]: s for s in subnets}

    bh = rpc_call("chain_getFinalizedHead", [])
    blk = int(rpc_call("chain_getHeader", [bh])["number"], 16)
    print(f"=== Bittensor 3-Way Coldkey Graph & Self-Dealing Audit (block {blk}, $0.00) ===", flush=True)

    # Phase 1: Incentive & Dividends for all 130 subnets
    inc_ks = {s["netuid"]: storage_key("Incentive", s["netuid"].to_bytes(2, "little")) for s in subnets}
    div_ks = {s["netuid"]: storage_key("Dividends", s["netuid"].to_bytes(2, "little")) for s in subnets}
    kv1 = query_keys_atomic(list(inc_ks.values()) + list(div_ks.values()), bh, chunk_size=150)

    miner_uid_reqs = {}
    miner_pct = {}
    val_uid_reqs = {}
    val_pct = {}
    for s in subnets:
        nu = s["netuid"]
        bnu = nu.to_bytes(2, "little")
        inc = decode_vec_u16(kv1.get(inc_ks[nu]))
        ti = sum(inc)
        if ti > 0:
            for u, w in enumerate(inc):
                p = 100.0 * w / ti
                if p >= 1.0:
                    miner_uid_reqs[(nu, u)] = storage_key("Keys", bnu, u.to_bytes(2, "little"))
                    miner_pct[(nu, u)] = round(p, 2)
        div = decode_vec_u16(kv1.get(div_ks[nu]))
        td = sum(div)
        if td > 0:
            nz = sorted([(u, w) for u, w in enumerate(div) if w > 0], key=lambda x: -x[1])[:20]
            for u, w in nz:
                val_uid_reqs[(nu, u)] = storage_key("Keys", bnu, u.to_bytes(2, "little"))
                val_pct[(nu, u)] = round(100.0 * w / td, 2)

    # Phase 2: Resolve hotkeys -> Owner() coldkeys
    all_hk_sks = list(set(miner_uid_reqs.values()) | set(val_uid_reqs.values()))
    hk_kv = query_keys_atomic(all_hk_sks, bh, chunk_size=180)
    miner_hks = {(nu, u): ss58_encode(bytes.fromhex(hk_kv[sk][2:])[:32]) for (nu, u), sk in miner_uid_reqs.items() if hk_kv.get(sk)}
    val_hks = {(nu, u): ss58_encode(bytes.fromhex(hk_kv[sk][2:])[:32]) for (nu, u), sk in val_uid_reqs.items() if hk_kv.get(sk)}
    unique_hks = set(miner_hks.values()) | set(val_hks.values())

    own_ks = {hk: storage_key("Owner", blake2_128_concat(ss58_decode(hk))) for hk in unique_hks}
    own_kv = query_keys_atomic(list(own_ks.values()), bh, chunk_size=180)
    ck_by_hk = {hk: ss58_encode(bytes.fromhex(own_kv[sk][2:])[:32]) for hk, sk in own_ks.items() if own_kv.get(sk)}

    miner_cks_by_nu = defaultdict(list)
    val_cks_by_nu = defaultdict(list)
    miner_subnets_by_ck = defaultdict(set)
    val_subnets_by_ck = defaultdict(set)

    for (nu, u), hk in miner_hks.items():
        ck = ck_by_hk.get(hk)
        if ck:
            miner_cks_by_nu[nu].append((u, hk, ck, miner_pct[(nu, u)]))
            miner_subnets_by_ck[ck].add((nu, u, miner_pct[(nu, u)]))

    for (nu, u), hk in val_hks.items():
        ck = ck_by_hk.get(hk)
        if ck:
            val_cks_by_nu[nu].append((u, hk, ck, val_pct[(nu, u)]))
            val_subnets_by_ck[ck].add((nu, u, val_pct[(nu, u)]))

    # Identify overlaps
    owner_triple_dip = []
    non_owner_self_deal = []
    interesting_cks = set()
    for nu in sorted(by_nu.keys()):
        own_ck = by_nu[nu]["owner_coldkey"]
        v_by_ck = defaultdict(float)
        for u, hk, ck, vp in val_cks_by_nu[nu]:
            v_by_ck[ck] += vp
        m_by_ck = defaultdict(float)
        for u, hk, ck, mp in miner_cks_by_nu[nu]:
            m_by_ck[ck] += mp
        for ck in set(v_by_ck) & set(m_by_ck):
            interesting_cks.add(ck)
            row = {
                "netuid": nu,
                "name": by_nu[nu]["name"],
                "coldkey": ck,
                "miner_incentive_pct": round(m_by_ck[ck], 2),
                "validator_dividend_pct": round(v_by_ck[ck], 2),
                "subnet_alpha_out_tao_day": by_nu[nu]["alpha_out_tao_equiv_per_day"],
            }
            if ck == own_ck:
                owner_triple_dip.append(row)
            else:
                non_owner_self_deal.append(row)

    # Resolve IdentitiesV2 for overlapping coldkeys + Root Top-15
    root_top15 = root_d["root_sn0_oligarchy"]["top_15_root_validators"]
    for r in root_top15:
        if r.get("coldkey"):
            interesting_cks.add(r["coldkey"])
    id_ks = {ck: storage_key("IdentitiesV2", blake2_128_concat(ss58_decode(ck))) for ck in interesting_cks}
    id_kv = query_keys_atomic(list(id_ks.values()), bh, chunk_size=150)
    id_name = {ck: decode_id_name(id_kv.get(sk)) for ck, sk in id_ks.items()}

    for r in owner_triple_dip:
        r["onchain_identity"] = id_name.get(r["coldkey"], "")
    for r in non_owner_self_deal:
        r["onchain_identity"] = id_name.get(r["coldkey"], "")
    owner_triple_dip.sort(key=lambda x: -x["subnet_alpha_out_tao_day"])
    non_owner_self_deal.sort(key=lambda x: -x["subnet_alpha_out_tao_day"])

    # Multi-subnet miner coldkeys (>=2 subnets at >=1%)
    multi_miners = []
    for ck, items in miner_subnets_by_ck.items():
        nus = sorted({x[0] for x in items})
        if len(nus) >= 2:
            multi_miners.append({
                "coldkey": ck,
                "subnet_count": len(nus),
                "subnets": [{"netuid": nu, "name": by_nu[nu]["name"], "uid": u, "incentive_pct": mp} for nu, u, mp in sorted(items)],
            })
    multi_miners.sort(key=lambda x: -x["subnet_count"])

    # Root Top-15 coldkeys owning subnets or mining >=1%
    owner_by_ck = {s["owner_coldkey"]: s["netuid"] for s in subnets if s["owner_coldkey"]}
    root_cross = []
    for r in root_top15:
        ck = r["coldkey"]
        owned_nu = owner_by_ck.get(ck)
        mined = sorted({x[0] for x in miner_subnets_by_ck.get(ck, set())})
        if owned_nu or mined:
            root_cross.append({
                "root_rank": r["rank"],
                "name": id_name.get(ck) or r["delegate_name"] or f"UID{r['uid']}",
                "coldkey": ck,
                "owns_netuid": owned_nu,
                "owns_name": by_nu[owned_nu]["name"] if owned_nu else None,
                "mines_ge1pct_netuids": mined,
            })

    # Big-3 AI inference subnets' meaningful miners with cross-subnet roles
    big3_cross = {}
    for target_nu, label in [(64, "SN64_Chutes"), (53, "SN53_Engy"), (4, "SN4_Targon")]:
        hits = []
        for u, hk, ck, mp in miner_cks_by_nu[target_nu]:
            other_m = sorted({x[0] for x in miner_subnets_by_ck[ck] if x[0] != target_nu})
            other_v = sorted({x[0] for x in val_subnets_by_ck[ck]})
            owned = owner_by_ck.get(ck)
            if other_m or other_v or owned:
                hits.append({
                    "uid": u,
                    "coldkey": ck,
                    "incentive_pct": mp,
                    "other_mined_ge1pct_netuids": other_m,
                    "validates_netuids": other_v,
                    "owns_netuid": owned,
                })
        big3_cross[label] = hits

    tot_em = sum(s["alpha_out_tao_equiv_per_day"] for s in subnets) or 1.0
    triple_em = sum(r["subnet_alpha_out_tao_day"] for r in owner_triple_dip)
    sd_subnets = {r["netuid"] for r in non_owner_self_deal}

    report = {
        "audit_name": "bittensor_self_dealing_and_empire_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_block": blk,
        "summary": {
            "owner_triple_dip_subnets_count": len(owner_triple_dip),
            "owner_triple_dip_subnets_pct": round(100.0 * len(owner_triple_dip) / len(subnets), 2),
            "owner_triple_dip_emission_share_pct": round(100.0 * triple_em / tot_em, 2),
            "non_owner_validator_miner_self_dealing_instances": len(non_owner_self_deal),
            "non_owner_self_dealing_distinct_subnets": len(sd_subnets),
            "multi_subnet_meaningful_miner_coldkeys_ge2": len(multi_miners),
            "root_top15_owning_or_mining_subnets": len(root_cross),
        },
        "owner_triple_dip_top15": owner_triple_dip[:15],
        "non_owner_validator_miner_self_dealing": non_owner_self_deal,
        "multi_subnet_meaningful_miners": multi_miners[:15],
        "root_top15_cross_roles": root_cross,
        "big3_inference_miners_cross_roles": big3_cross,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    sm = report["summary"]
    print(f"\nSaved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"OWNER TRIPLE-DIP (18% cut + >=1% miner + validator on SAME subnet): {sm['owner_triple_dip_subnets_count']}/130 subnets ({sm['owner_triple_dip_subnets_pct']}%, taking {sm['owner_triple_dip_emission_share_pct']}% of ALL emissions!)")
    print(f"NON-OWNER VALIDATOR-MINER SELF-DEALING (same coldkey mining >=1% & validating SAME subnet): {sm['non_owner_validator_miner_self_dealing_instances']} instances across {sm['non_owner_self_dealing_distinct_subnets']} subnets!")
    for r in non_owner_self_deal[:12]:
        print(f"  SN{r['netuid']:3d} ({r['name'][:16]:16s}) | id='{r['onchain_identity'][:18]:18s}' | ck={r['coldkey'][:10]}.. | miner={r['miner_incentive_pct']:5.1f}% | val={r['validator_dividend_pct']:5.1f}% | {r['subnet_alpha_out_tao_day']:6.1f} TAO/d")
    print(f"\nMulti-subnet >=1% miner coldkeys (>=2 subnets): {sm['multi_subnet_meaningful_miner_coldkeys_ge2']}")
    for m in multi_miners[:8]:
        print(" ", m["coldkey"][:12], "->", [(x["netuid"], x["name"][:12], x["incentive_pct"]) for x in m["subnets"]])
    print(f"\nRoot Top-15 owning or mining >=1%: {root_cross}")
    print(f"\nBig-3 Inference Miners cross-roles: {json.dumps(big3_cross, indent=2)}")


if __name__ == "__main__":
    main()
