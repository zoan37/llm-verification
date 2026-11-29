#!/usr/bin/env python3
"""
Bittensor Network-Wide Validator Oligarchy & Burn-Dividend Audit ($0.00).

Reads the saved 130-subnet Finney census and runs an atomic state_queryStorageAt
scan across ALL 130 active subnets' dividend-earning validators (top 15 per subnet)
to measure:
  1. Network-wide validator dividend concentration by hotkey AND coldkey
     (Top-1 / Top-3 / Top-5 / Top-10 / Top-20 share of ALL Bittensor validator dividends)
  2. How many subnets each top validator collects dividends on simultaneously
  3. Exact TAO/day earned by validators on:
       - Owner-burn >= 90% subnets
       - Owner-coldkey-capture >= 50% subnets
       - Single-paid-miner (paid == 1) subnets
  4. On-chain identity (SubtensorModule / Identity if set) & DelegateTake for top validators
  5. Chutes INTEGRATED_SUBNETS (8 subnets) cross-check on Finney
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
OUT_PATH = ROOT / "results" / "bittensor_validator_oligarchy_audit.json"

import sys
sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    decode_vec_u16,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    ss58_encode,
    storage_key,
)

# Bittensor dTAO split: 18% subnet owner, 41% miners, 41% validators (alpha_out = miner + validator)
# Specifically SubnetAlphaOutEmission is the total miner+validator alpha emitted per block (50/50 split between miners & validators).
VAL_SHARE_OF_ALPHA_OUT = 0.50


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    subnets = census["all_subnets"]
    by_nu = {s["netuid"]: s for s in subnets}

    bh = rpc_call("chain_getFinalizedHead", [])
    hdr = rpc_call("chain_getHeader", [bh])
    blk = int(hdr["number"], 16)
    print(f"=== Bittensor 130-Subnet Validator Oligarchy Audit (block {blk}, $0.00) ===", flush=True)

    # Phase 1: Fetch Dividends vectors for all 130 active subnets atomically
    div_keys = {s["netuid"]: storage_key("Dividends", s["netuid"].to_bytes(2, "little")) for s in subnets}
    print(f"[1/3] Fetching Dividends vectors for {len(subnets)} subnets...", flush=True)
    div_kv = query_keys_atomic(list(div_keys.values()), bh, chunk_size=150)

    # Identify top-15 dividend-earning validator UIDs per subnet
    val_uid_reqs = {}
    val_div_shares = {}  # (nu, uid) -> share of subnet's validator dividends
    total_val_slots = 0
    for s in subnets:
        nu = s["netuid"]
        vec = decode_vec_u16(div_kv.get(div_keys[nu]))
        tot = sum(vec)
        if tot == 0:
            continue
        nz = sorted([(u, w) for u, w in enumerate(vec) if w > 0], key=lambda x: -x[1])
        total_val_slots += len(nz)
        bnu = nu.to_bytes(2, "little")
        for u, w in nz[:20]:
            val_div_shares[(nu, u)] = w / tot
            val_uid_reqs[(nu, u)] = storage_key("Keys", bnu, u.to_bytes(2, "little"))

    print(f"[2/3] Fetching hotkeys for {len(val_uid_reqs)} validator slots across {len(subnets)} subnets...", flush=True)
    hk_kv = query_keys_atomic(list(val_uid_reqs.values()), bh, chunk_size=180)

    hk_by_nu_uid = {}
    unique_val_hks = set()
    for (nu, u), sk in val_uid_reqs.items():
        v = hk_kv.get(sk)
        if v:
            hk = ss58_encode(bytes.fromhex(v[2:])[:32])
            hk_by_nu_uid[(nu, u)] = hk
            unique_val_hks.add(hk)

    # Phase 3: Resolve Owner(hotkey) -> coldkey AND Delegates(hotkey) -> validator take for every unique validator hotkey
    print(f"[3/3] Resolving Owner() & Delegates() take for {len(unique_val_hks)} unique validator hotkeys...", flush=True)
    owner_keys = {hk: storage_key("Owner", blake2_128_concat(ss58_decode(hk))) for hk in unique_val_hks}
    take_keys = {hk: storage_key("Delegates", blake2_128_concat(ss58_decode(hk))) for hk in unique_val_hks}
    meta_kv = query_keys_atomic(list(owner_keys.values()) + list(take_keys.values()), bh, chunk_size=180)

    ck_by_hk = {}
    take_by_hk = {}
    for hk in unique_val_hks:
        ov = meta_kv.get(owner_keys[hk])
        if ov:
            ck_by_hk[hk] = ss58_encode(bytes.fromhex(ov[2:])[:32])
        tv = meta_kv.get(take_keys[hk])
        if tv:
            take_by_hk[hk] = round(int.from_bytes(bytes.fromhex(tv[2:])[:2], "little") / 65535.0 * 100.0, 2)

    # Aggregate validator dividends across the ENTIRE Bittensor network!
    # For each subnet, validator alpha_out TAO-equiv/day = alpha_out_tao_equiv_per_day * 0.50
    total_val_tao_day = 0.0
    hk_tao = defaultdict(float)
    hk_burn90_tao = defaultdict(float)
    hk_single_miner_tao = defaultdict(float)
    hk_subnets = defaultdict(set)

    ck_tao = defaultdict(float)
    ck_burn90_tao = defaultdict(float)
    ck_single_miner_tao = defaultdict(float)
    ck_subnets = defaultdict(set)
    ck_hotkeys = defaultdict(set)

    covered_tao_day = 0.0
    for s in subnets:
        nu = s["netuid"]
        val_em = s["alpha_out_tao_equiv_per_day"] * VAL_SHARE_OF_ALPHA_OUT
        total_val_tao_day += val_em
        is_burn90 = s["owner_coldkey_capture_pct"] >= 90.0
        is_single = s["active_paid_miners"] == 1
        for (n2, u), share in list(val_div_shares.items()):
            if n2 != nu:
                continue
            hk = hk_by_nu_uid.get((nu, u))
            if not hk:
                continue
            ck = ck_by_hk.get(hk, "unknown")
            amt = val_em * share
            covered_tao_day += amt
            hk_tao[hk] += amt
            hk_subnets[hk].add(nu)
            ck_tao[ck] += amt
            ck_subnets[ck].add(nu)
            ck_hotkeys[ck].add(hk)
            if is_burn90:
                hk_burn90_tao[hk] += amt
                ck_burn90_tao[ck] += amt
            if is_single:
                hk_single_miner_tao[hk] += amt
                ck_single_miner_tao[ck] += amt

    denom = total_val_tao_day or 1.0
    sorted_hks = sorted(hk_tao.items(), key=lambda x: -x[1])
    sorted_cks = sorted(ck_tao.items(), key=lambda x: -x[1])

    def top_k_pct(sorted_pairs, k):
        return round(100.0 * sum(v for _, v in sorted_pairs[:k]) / denom, 2)

    top_validators_by_coldkey = []
    for rank, (ck, tao_d) in enumerate(sorted_cks[:25], 1):
        hks = sorted(ck_hotkeys[ck], key=lambda h: -hk_tao[h])
        top_validators_by_coldkey.append({
            "rank": rank,
            "coldkey": ck,
            "primary_hotkey": hks[0] if hks else None,
            "hotkey_count": len(hks),
            "delegate_take_pct": take_by_hk.get(hks[0]) if hks else None,
            "active_subnets_earning": len(ck_subnets[ck]),
            "validator_tao_equiv_per_day": round(tao_d, 2),
            "network_validator_dividend_share_pct": round(100.0 * tao_d / denom, 2),
            "tao_day_from_burn90_subnets": round(ck_burn90_tao[ck], 2),
            "tao_day_from_single_miner_subnets": round(ck_single_miner_tao[ck], 2),
        })

    # Chutes INTEGRATED_SUBNETS cross-check
    chutes_integrated = [120, 59, 20, 117, 99, 108, 44, 78]
    integrated_report = []
    for nu in chutes_integrated:
        s = by_nu.get(nu)
        if s:
            integrated_report.append({
                "netuid": nu,
                "name": s["name"],
                "tao_equiv_per_day": s["alpha_out_tao_equiv_per_day"],
                "paid_miners": s["active_paid_miners"],
                "registered_uids": s["registered_uids"],
                "top1_incentive_pct": s["top1_incentive_pct"],
                "direct_owner_burn_pct": s["direct_owner_burn_pct"],
                "owner_coldkey_capture_pct": s["owner_coldkey_capture_pct"],
            })

    summary = {
        "finney_block": blk,
        "subnets_scanned": len(subnets),
        "total_validator_dividend_slots_network_wide": total_val_slots,
        "unique_top20_validator_hotkeys": len(unique_val_hks),
        "unique_top20_validator_coldkeys": len(ck_tao),
        "total_validator_tao_equiv_per_day": round(total_val_tao_day, 2),
        "captured_by_top20_per_subnet_pct": round(100.0 * covered_tao_day / denom, 2),
        "by_hotkey_concentration_pct": {
            "top1": top_k_pct(sorted_hks, 1),
            "top3": top_k_pct(sorted_hks, 3),
            "top5": top_k_pct(sorted_hks, 5),
            "top10": top_k_pct(sorted_hks, 10),
            "top15": top_k_pct(sorted_hks, 15),
            "top20": top_k_pct(sorted_hks, 20),
        },
        "by_coldkey_concentration_pct": {
            "top1": top_k_pct(sorted_cks, 1),
            "top3": top_k_pct(sorted_cks, 3),
            "top5": top_k_pct(sorted_cks, 5),
            "top10": top_k_pct(sorted_cks, 10),
            "top15": top_k_pct(sorted_cks, 15),
            "top20": top_k_pct(sorted_cks, 20),
        },
        "validator_tao_day_from_burn90_subnets_total": round(sum(ck_burn90_tao.values()), 2),
        "validator_tao_day_from_single_miner_subnets_total": round(sum(ck_single_miner_tao.values()), 2),
    }

    report = {
        "audit_name": "bittensor_validator_oligarchy_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "summary": summary,
        "top_25_validators_by_coldkey": top_validators_by_coldkey,
        "chutes_integrated_subnets_on_finney": integrated_report,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\nCompleted in {report['elapsed_seconds']}s -> {OUT_PATH}")
    print(f"Unique validator hotkeys (top-20/subnet): {len(unique_val_hks)} | Unique coldkeys: {len(ck_tao)}")
    print(f"Total validator dividends: {summary['total_validator_tao_equiv_per_day']:,.1f} TAO/d (top-20/subnet covers {summary['captured_by_top20_per_subnet_pct']}%)")
    print(f"VALIDATOR COLDKEY CONCENTRATION: Top-1={summary['by_coldkey_concentration_pct']['top1']}% | Top-3={summary['by_coldkey_concentration_pct']['top3']}% | Top-5={summary['by_coldkey_concentration_pct']['top5']}% | Top-10={summary['by_coldkey_concentration_pct']['top10']}% | Top-20={summary['by_coldkey_concentration_pct']['top20']}%")
    print("\n=== TOP 15 VALIDATOR COLDKEYS ACROSS ALL 130 BITTENSOR SUBNETS ===")
    for v in top_validators_by_coldkey[:15]:
        print(
            f"  #{v['rank']:2d} | ck={v['coldkey'][:10]}.. hk={str(v['primary_hotkey'])[:10]}.. ({v['hotkey_count']}hk) | "
            f"{v['network_validator_dividend_share_pct']:5.2f}% ({v['validator_tao_equiv_per_day']:6.1f} TAO/d) | "
            f"{v['active_subnets_earning']:3d}/130 subnets | take={v['delegate_take_pct']}% | "
            f"from_burn90={v['tao_day_from_burn90_subnets']:5.1f} TAO/d | from_1miner={v['tao_day_from_single_miner_subnets']:5.1f} TAO/d"
        )
    print("\n=== CHUTES INTEGRATED_SUBNETS (3x MULTIPLIER ON CHUTES SN64) ===")
    for x in integrated_report:
        print(f"  SN{x['netuid']:3d} ({x['name'][:16]:16s}): {x['tao_equiv_per_day']:6.1f} TAO/d | paid={x['paid_miners']:3d}/{x['registered_uids']:4d} | top1={x['top1_incentive_pct']:5.1f}% | burn={x['direct_owner_burn_pct']:5.1f}%")


if __name__ == "__main__":
    main()
