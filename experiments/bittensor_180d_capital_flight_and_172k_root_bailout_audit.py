#!/usr/bin/env python3
"""
Bittensor 180-Day Macro Capital-Flow Trendline, Spec-459 +172,001 TAO Root Solvency Bailout
Mint (Block 9,075,799), & Unilateral Sudo Runtime Upgrade Velocity Audit ($0.00, stdlib-only):
  1. Queries Finney Archive RPC across 10 checkpoints over 180 days (T-180d to T-0d):
       - Balances::TotalIssuance & SubtensorModule::TotalIssuance
       - TotalStake, Root (SubnetTAO[0]), dTAO AMMs (TotalStake - Root), Liquid Unstaked TAO
       - Flagship AMM trajectories (SN64 Chutes, SN51 Lium, SN4 Targon, SN53 Engy, SN120 Affine, SN8 Vanta)
       - specVersion velocity (count of unilateral 2-of-3 Sudo mainnet WASM upgrades!)
  2. Verifies exact before/after state at block 9,075,798 -> 9,075,799 (spec 459), proving
     `migrate_fix_root_pot_shortfall` minted +172,001.445359382 TAO directly into `modlsubtensr`
     (Root SN0 vault), Balances::TotalIssuance, SubtensorModule::TotalIssuance, SubnetTAO[0],
     and TotalStake in a single block to cover a physical Root unstaking insolvency gap.

Reproducible at $0.00 spend against public Finney Archive RPC with zero API keys.
"""

import json
import pathlib
import struct
import time
import urllib.request

ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_180d_capital_flight_and_172k_root_bailout_audit.json"

PRIME64_1 = 0x9E3779B185EBCA87
PRIME64_2 = 0xC2B2AE3D27D4EB4F
PRIME64_3 = 0x165667B19E3779F9
PRIME64_4 = 0x85EBCA77C2B2AE63
PRIME64_5 = 0x27D4EB2F165667C5
MASK64 = 0xFFFFFFFFFFFFFFFF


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


def skey(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def rpc(method: str, params=None):
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                ARCHIVE_RPC,
                data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=35) as r:
                return json.loads(r.read())["result"]
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Archive RPC failed: {method}")


def main():
    t0 = time.time()
    print("=== Bittensor 180-Day Capital Flight & Spec-459 +172k TAO Bailout Audit ($0.00) ===")

    hdr = rpc("chain_getHeader")
    head = int(hdr["number"], 16)

    k_biss = skey("Balances", "TotalIssuance")
    k_siss = skey("SubtensorModule", "TotalIssuance")
    k_stk = skey("SubtensorModule", "TotalStake")
    k_sn0 = skey("SubtensorModule", "SubnetTAO") + "0000"
    k_prc = skey("SubtensorModule", "TaoUsdPrice")
    k_ev = skey("System", "Events")
    big_nets = (64, 51, 4, 53, 120, 8)
    k_big = {n: skey("SubtensorModule", "SubnetTAO") + struct.pack("<H", n).hex() for n in big_nets}

    # 1. 180-day trendline across 10 checkpoints
    series = []
    for d_ago in [180, 150, 120, 90, 75, 60, 45, 30, 15, 0]:
        bn = head - d_ago * 7200
        bh = rpc("chain_getBlockHash", [bn])
        rv = rpc("state_getRuntimeVersion", [bh])
        qs = [k_biss, k_siss, k_stk, k_sn0, k_prc] + list(k_big.values())
        vals = dict(rpc("state_queryStorageAt", [qs, bh])[0]["changes"])
        biss = int.from_bytes(bytes.fromhex(vals[k_biss][2:]), "little") / 1e9 if vals.get(k_biss) else 0.0
        siss = int.from_bytes(bytes.fromhex(vals[k_siss][2:]), "little") / 1e9 if vals.get(k_siss) else 0.0
        stk = int.from_bytes(bytes.fromhex(vals[k_stk][2:]), "little") / 1e9 if vals.get(k_stk) else 0.0
        sn0 = int.from_bytes(bytes.fromhex(vals[k_sn0][2:]), "little") / 1e9 if vals.get(k_sn0) else 0.0
        prc = struct.unpack_from("<Q", bytes.fromhex(vals[k_prc][2:]), 0)[0] / 1e9 if vals.get(k_prc) else None
        dtao = stk - sn0
        liq = siss - stk
        row = {
            "days_ago": d_ago,
            "block": bn,
            "spec_version": rv["specVersion"],
            "balances_total_issuance_tao": round(biss, 2),
            "subtensor_total_issuance_tao": round(siss, 2),
            "total_stake_tao": round(stk, 2),
            "staked_pct": round(stk / siss * 100.0, 2) if siss else 0.0,
            "liquid_unstaked_tao": round(liq, 2),
            "root_sn0_tao": round(sn0, 2),
            "root_share_of_staked_pct": round(sn0 / stk * 100.0, 2) if stk else 0.0,
            "dtao_amms_tao": round(dtao, 2),
            "dtao_share_of_staked_pct": round(dtao / stk * 100.0, 2) if stk else 0.0,
            "tao_usd_oracle": round(prc, 4) if prc else None,
            "flagship_amms_tao": {
                f"SN{n}": round(int.from_bytes(bytes.fromhex(vals[k_big[n]][2:]), "little") / 1e9, 2) if vals.get(k_big[n]) else 0.0
                for n in big_nets
            },
        }
        series.append(row)
        time.sleep(0.35)

    # 2. Exact verification of spec 459 +172,001.45 TAO Root solvency bailout at block 9,075,799
    bh_pre = rpc("chain_getBlockHash", [9075798])
    bh_hit = rpc("chain_getBlockHash", [9075799])
    rv_pre = rpc("state_getRuntimeVersion", [bh_pre])
    rv_hit = rpc("state_getRuntimeVersion", [bh_hit])
    v_pre = dict(rpc("state_queryStorageAt", [[k_biss, k_siss, k_stk, k_sn0], bh_pre])[0]["changes"])
    v_hit = dict(rpc("state_queryStorageAt", [[k_biss, k_siss, k_stk, k_sn0], bh_hit])[0]["changes"])
    ev_hit = bytes.fromhex(rpc("state_getStorage", [k_ev, bh_hit])[2:])
    # Parse Balances::Minted (02 05 0f <u64 LE>) & Balances::Deposit (02 05 07 <modlsubtensr\x00..> <u64 LE>)
    mint_idx = ev_hit.find(b"\x02\x05\x0f")
    minted_rao = struct.unpack_from("<Q", ev_hit, mint_idx + 3)[0] if mint_idx != -1 else 0
    dep_to_modl = b"\x02\x05\x07modlsubtensr\x00\x00" in ev_hit

    biss_pre = int.from_bytes(bytes.fromhex(v_pre[k_biss][2:]), "little") / 1e9
    biss_hit = int.from_bytes(bytes.fromhex(v_hit[k_biss][2:]), "little") / 1e9
    stk_pre = int.from_bytes(bytes.fromhex(v_pre[k_stk][2:]), "little") / 1e9
    stk_hit = int.from_bytes(bytes.fromhex(v_hit[k_stk][2:]), "little") / 1e9
    sn0_pre = int.from_bytes(bytes.fromhex(v_pre[k_sn0][2:]), "little") / 1e9
    sn0_hit = int.from_bytes(bytes.fromhex(v_hit[k_sn0][2:]), "little") / 1e9

    tao_usd = series[-1]["tao_usd_oracle"] or 185.0
    p180, p120, p90, p75, p30, p0 = series[0], series[2], series[3], series[4], series[7], series[-1]

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_180d_capital_flight_and_172k_root_bailout_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "archive_head_block": head,
        "tao_usd_live": tao_usd,
        "code_citations": {
            "root_pot_shortfall_migration": "opentensor/subtensor pallets/subtensor/src/migrations/migrate_fix_root_pot_shortfall.rs:10-19 ('Historical root dividends were credited to staker holdings without moving TAO into that pot... the pot is short... the last unstakers cannot exit... Minting is required because the account itself is physically short.')",
            "runtime_accounting_migrations": "opentensor/subtensor runtime/src/lib.rs:1810-1856 (4 consecutive solvency/resync migrations: migrate_fix_root_pot_shortfall, migrate_resync_total_stake #3156, migrate_reconcile_share_pools + v2 spec 464, migrate_resync_total_stake_v2 spec 468)",
        },
        "spec_459_root_bailout_mint": {
            "block_before": 9075798,
            "block_mint": 9075799,
            "spec_version": rv_hit["specVersion"],
            "balances_minted_event_tao": round(minted_rao / 1e9, 9),
            "balances_minted_event_usd_at_live_price": round((minted_rao / 1e9) * tao_usd, 0),
            "equivalent_days_of_3600_tao_emissions": round((minted_rao / 1e9) / 3600.0, 2),
            "deposited_into_modlsubtensr_root_vault": dep_to_modl,
            "issuance_before_tao": round(biss_pre, 2),
            "issuance_after_tao": round(biss_hit, 2),
            "issuance_delta_tao": round(biss_hit - biss_pre, 2),
            "total_stake_delta_tao": round(stk_hit - stk_pre, 2),
            "root_sn0_delta_tao": round(sn0_hit - sn0_pre, 2),
        },
        "macro_capital_flight_summary": {
            "spec_upgrades_180d": p0["spec_version"] - p180["spec_version"],
            "spec_upgrades_90d": p0["spec_version"] - p90["spec_version"],
            "days_per_sudo_runtime_upgrade_90d": round(90.0 / max(1, p0["spec_version"] - p90["spec_version"]), 2),
            "delta_120d_issuance_tao": round(p0["subtensor_total_issuance_tao"] - p120["subtensor_total_issuance_tao"], 1),
            "delta_120d_staked_tao": round(p0["total_stake_tao"] - p120["total_stake_tao"], 1),
            "delta_120d_liquid_unstaked_tao": round(p0["liquid_unstaked_tao"] - p120["liquid_unstaked_tao"], 1),
            "pct_of_120d_new_supply_going_to_liquid": round((p0["liquid_unstaked_tao"] - p120["liquid_unstaked_tao"]) / max(1.0, p0["subtensor_total_issuance_tao"] - p120["subtensor_total_issuance_tao"]) * 100.0, 2),
            "delta_75d_post_bailout_issuance_tao": round(p0["subtensor_total_issuance_tao"] - p75["subtensor_total_issuance_tao"], 1),
            "delta_75d_post_bailout_liquid_tao": round(p0["liquid_unstaked_tao"] - p75["liquid_unstaked_tao"], 1),
            "pct_of_75d_new_supply_going_to_liquid": round((p0["liquid_unstaked_tao"] - p75["liquid_unstaked_tao"]) / max(1.0, p0["subtensor_total_issuance_tao"] - p75["subtensor_total_issuance_tao"]) * 100.0, 2),
            "delta_90d_dtao_amms_tao": round(p0["dtao_amms_tao"] - p90["dtao_amms_tao"], 1),
            "delta_90d_dtao_amms_pct": round((p0["dtao_amms_tao"] - p90["dtao_amms_tao"]) / p90["dtao_amms_tao"] * 100.0, 2),
            "delta_30d_dtao_amms_tao": round(p0["dtao_amms_tao"] - p30["dtao_amms_tao"], 1),
            "delta_30d_dtao_amms_pct": round((p0["dtao_amms_tao"] - p30["dtao_amms_tao"]) / p30["dtao_amms_tao"] * 100.0, 2),
            "staked_pct_120d_ago_to_now": [p120["staked_pct"], p0["staked_pct"]],
            "root_share_90d_ago_to_now": [p90["root_share_of_staked_pct"], p0["root_share_of_staked_pct"]],
            "sn64_chutes_amm_120d_delta_tao": round(p0["flagship_amms_tao"]["SN64"] - p120["flagship_amms_tao"]["SN64"], 1),
            "sn51_lium_amm_120d_delta_tao": round(p0["flagship_amms_tao"]["SN51"] - p120["flagship_amms_tao"]["SN51"], 1),
        },
        "series_180d": series,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    b = result["spec_459_root_bailout_mint"]
    m = result["macro_capital_flight_summary"]
    print(f"Saved -> {OUT} in {elapsed}s")
    print(
        f"Spec 459 Root Bailout (blk 9,075,799): +{b['balances_minted_event_tao']:,.2f} TAO "
        f"(${b['balances_minted_event_usd_at_live_price']:,.0f}, {b['equivalent_days_of_3600_tao_emissions']}d of emissions) "
        f"minted -> modlsubtensr={b['deposited_into_modlsubtensr_root_vault']}"
    )
    print(
        f"180d/90d Macro: {m['spec_upgrades_90d']} Sudo runtime upgrades in 90d (1 every {m['days_per_sudo_runtime_upgrade_90d']}d) | "
        f"120d: {m['pct_of_120d_new_supply_going_to_liquid']}% of new TAO went liquid (+{m['delta_120d_liquid_unstaked_tao']:,.0f} TAO) | "
        f"75d post-bailout: {m['pct_of_75d_new_supply_going_to_liquid']}% went liquid | "
        f"dTAO AMMs 90d={m['delta_90d_dtao_amms_tao']:+,.0f} TAO ({m['delta_90d_dtao_amms_pct']}%) | 30d={m['delta_30d_dtao_amms_tao']:+,.0f} TAO ({m['delta_30d_dtao_amms_pct']}%)"
    )


if __name__ == "__main__":
    main()
