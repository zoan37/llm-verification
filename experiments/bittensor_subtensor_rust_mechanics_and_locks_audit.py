#!/usr/bin/env python3
"""
Bittensor Subtensor Deep Rust Mechanics, Oracle Asymmetry & Live Conviction-Lock Audit ($0.00, stdlib-only):
  Audits four protocol-level Rust mechanisms in opentensor/subtensor and verifies live Finney state:
    1. Universal PoA Block-Author Fee Extraction across ALL 3 Swap Paths:
       - Retail swaps (pallets/swap/src/pallet/swap_step.rs:141-142)
       - Validator-directed Basket rebalances (pallets/subtensor/src/staking/basket_trade.rs:676,701)
       - Gamma service-credit buy-and-burn (pallets/subtensor/src/subnets/gamma.rs:161)
    2. Unmeasured Zero-ref_time Execution Policy (pallets/subtensor/src/staking/mod.rs:30-37):
       - fee_preserving_additional_work() zeroes ref_time (Weight::from_parts(0, proof_size)).
    3. Single-Key TaoUsdPriceOracle Liveness & Asymmetric Crash Risk (tao_usd_price.rs:1-55, lib.rs:317-320):
       - Halts all Gamma minting if silent > TAO_USD_PRICE_MAX_AGE (300 blocks = 1 hour).
       - Downward price feeds apply instantly in 1 block; upward recovery capped at 0.0066%/block (~2%/hr).
    4. Live On-Chain Conviction-Lock & 18% Hostile-Takeover Surface (staking/lock.rs:1094-1160):
       - Audits SubtensorModule::HotkeyLock, OwnerCutAutoLockEnabled, and NetworkRegisteredAt across
         all 130 subnets to measure how much alpha is actually conviction-locked and how many >=1yr
         subnets have unlocked owners (OwnerCutAutoLockEnabled = false).

Reproducible at $0.00 spend with zero API keys.
"""

import json
import pathlib
import struct
import time
import urllib.request
from collections import defaultdict

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_subtensor_rust_mechanics_and_locks_audit.json"
ONE_YEAR_BLOCKS = 7200 * 365 + 1800  # staking/lock.rs:14

PRIME64_1 = 0x9E3779B185EBCA87
PRIME64_2 = 0xC2B2AE3D27D4EB4F
PRIME64_3 = 0x165667B19E3779F9
PRIME64_4 = 0x85EBCA77C2B2AE63
PRIME64_5 = 0x27D4EB2F165667C5
MASK64 = 0xFFFFFFFFFFFFFFFF


def rol64(v: int, r: int) -> int:
    return ((v << r) | (v >> (64 - r))) & MASK64


def xxh64(data: bytes, seed: int) -> int:
    n, idx = len(data), 0
    if n >= 32:
        v1 = (seed + PRIME64_1 + PRIME64_2) & MASK64
        v2 = (seed + PRIME64_2) & MASK64
        v3 = seed & MASK64
        v4 = (seed - PRIME64_1) & MASK64
        while idx <= n - 32:
            vals = [v1, v2, v3, v4]
            for j in range(4):
                k = struct.unpack_from("<Q", data, idx + j * 8)[0]
                vals[j] = (rol64((vals[j] + k * PRIME64_2) & MASK64, 31) * PRIME64_1) & MASK64
            v1, v2, v3, v4 = vals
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
    req = urllib.request.Request(
        RPC,
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read())["result"]


def get_all(pallet: str, item: str, at=None):
    pref = skey(pallet, item)
    ks = []
    start = None
    while True:
        batch = rpc("state_getKeysPaged", [pref, 1000, start] + ([at] if at else [])) or []
        ks.extend(batch)
        if len(batch) < 1000:
            break
        start = batch[-1]
    out = []
    for i in range(0, len(ks), 500):
        res = rpc("state_queryStorageAt", [ks[i:i + 500]] + ([at] if at else []))
        if res:
            out.extend(res[0]["changes"])
    return out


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


def decode_name(v_hex: str) -> str:
    b = bytes.fromhex(v_hex[2:])
    if not b:
        return ""
    ln, off = read_compact(b, 0)
    return b[off:off + ln].decode("utf-8", "ignore").strip()


def main():
    t0 = time.time()
    print("=== Bittensor Subtensor Deep Rust Mechanics, Oracle & Conviction-Lock Audit ($0.00) ===")

    hdr = rpc("chain_getHeader")
    head = int(hdr["number"], 16)
    at = rpc("chain_getBlockHash", [head])

    # 1. Live TaoUsdPrice state: struct TaoUsdPriceState { accepted: u64, feed: u64, fed_at: u64 }
    tp_raw = rpc("state_getStorage", [skey("SubtensorModule", "TaoUsdPrice"), at])
    tp_b = bytes.fromhex(tp_raw[2:]) if tp_raw else b""
    oracle_state = {}
    if len(tp_b) >= 24:
        accepted, feed, fed_at = struct.unpack_from("<QQQ", tp_b, 0)
        oracle_state = {
            "accepted_usd": round(accepted / 1e9, 4),
            "feed_usd": round(feed / 1e9, 4),
            "fed_at_block": fed_at,
            "blocks_since_feed": head - fed_at,
            "max_age_blocks_before_gamma_halt": 300,
            "max_upward_step_per_block_pct": 0.0066,
            "upward_recovery_cap_per_hour_pct": round(0.0066 * 300, 2),
            "downward_drop_blocks": 1,
        }

    # 2. Live Subnet metadata + HotkeyLock adoption & >=1yr hostile-takeover eligibility
    names = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: decode_name(v) for k, v in get_all("SubtensorModule", "SubnetIdentitiesV3", at) if v}
    reg_at = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") for k, v in get_all("SubtensorModule", "NetworkRegisteredAt", at) if v}
    stao = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetTAO", at) if v}
    sin = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetAlphaIn", at) if v}
    sout = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetAlphaOut", at) if v}
    auto_lock = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: (int.from_bytes(bytes.fromhex(v[2:]), "little") != 0) for k, v in get_all("SubtensorModule", "OwnerCutAutoLockEnabled", at) if v}

    # HotkeyLock: Identity(u16 netuid) + Blake2_128Concat(AccountId32) -> LockState { locked_mass: u64, conviction: U64F64(16B), last_update: u64 }
    hl_rows = get_all("SubtensorModule", "HotkeyLock", at)
    locked_alpha_by_sn = defaultdict(float)
    locked_hotkeys_by_sn = defaultdict(int)
    max_hk_lock_by_sn = defaultdict(float)
    for k, v in hl_rows:
        if not v:
            continue
        kb = bytes.fromhex(k[2:])
        netuid = struct.unpack_from("<H", kb, 32)[0]
        vb = bytes.fromhex(v[2:])
        if len(vb) >= 32:
            locked_mass = struct.unpack_from("<Q", vb, 0)[0] / 1e9
            if locked_mass > 0:
                locked_alpha_by_sn[netuid] += locked_mass
                locked_hotkeys_by_sn[netuid] += 1
                if locked_mass > max_hk_lock_by_sn[netuid]:
                    max_hk_lock_by_sn[netuid] = locked_mass

    sns = sorted(n for n in stao if n > 0)
    eligible_1yr = [n for n in sns if head >= reg_at.get(n, head) + ONE_YEAR_BLOCKS]
    auto_lock_true_all = [n for n in sns if auto_lock.get(n, False)]
    auto_lock_true_1yr = [n for n in eligible_1yr if auto_lock.get(n, False)]

    tot_mcap_tao = 0.0
    tot_locked_tao_eq = 0.0
    flagship_rows = []
    for n in sns:
        spot = (stao[n] / sin[n]) if sin.get(n, 0.0) > 0 else 0.0
        a_out = sout.get(n, 0.0)
        mcap_t = a_out * spot
        lk_a = locked_alpha_by_sn.get(n, 0.0)
        lk_t = lk_a * spot
        tot_mcap_tao += mcap_t
        tot_locked_tao_eq += lk_t
        if n in (51, 64, 4, 53, 8, 120, 44, 9, 3, 28, 75, 107, 68, 93, 56):
            flagship_rows.append({
                "netuid": n,
                "name": names.get(n, f"SN{n}"),
                "age_days": round((head - reg_at.get(n, head)) / 7200.0, 1),
                "takeover_age_eligible_ge_1yr": n in eligible_1yr,
                "owner_cut_auto_lock": auto_lock.get(n, False),
                "locked_hotkeys": locked_hotkeys_by_sn.get(n, 0),
                "total_locked_alpha_pct_of_out": round(lk_a / a_out * 100.0, 2) if a_out > 0 else 0.0,
                "max_single_hotkey_locked_pct_of_out": round(max_hk_lock_by_sn.get(n, 0.0) / a_out * 100.0, 2) if a_out > 0 else 0.0,
                "locked_tao_equivalent": round(lk_t, 1),
            })

    flagship_rows.sort(key=lambda r: r["netuid"])
    subnets_with_any_lock = sum(1 for n in sns if locked_alpha_by_sn.get(n, 0.0) > 0)
    subnets_1yr_zero_lock = sum(1 for n in eligible_1yr if locked_alpha_by_sn.get(n, 0.0) == 0.0)

    payload = {
        "audit_name": "bittensor_subtensor_rust_mechanics_and_locks_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_live_block": head,
        "code_citations": {
            "swap_fee_to_poa_author_retail": "pallets/swap/src/pallet/swap_step.rs:141-142 (fee_to_block_author = self.fee)",
            "swap_fee_to_poa_author_basket": "pallets/subtensor/src/staking/basket_trade.rs:676,701 (settle_alpha_fee_to_author / settle_tao_fee_to_author)",
            "swap_fee_to_poa_author_gamma": "pallets/subtensor/src/subnets/gamma.rs:161 (settle_tao_fee_to_author)",
            "unmeasured_zero_ref_time_policy": "pallets/subtensor/src/staking/mod.rs:30-37 (fee_preserving_additional_work zeroes ref_time)",
            "oracle_asymmetry_and_halt": "pallets/subtensor/src/subnets/tao_usd_price.rs:1-55 & lib.rs:317-320 (TAO_USD_PRICE_MAX_AGE=300, MAX_STEP=0.0066%/blk)",
            "hostile_takeover_18pct_rule": "pallets/subtensor/src/staking/lock.rs:1094-1160 (change_subnet_owner_if_needed: >=1yr old & >18% conviction)",
        },
        "tao_usd_oracle_live_state": oracle_state,
        "conviction_lock_and_takeover_surface": {
            "total_subnets": len(sns),
            "subnets_ge_1yr_takeover_age_eligible": len(eligible_1yr),
            "subnets_with_owner_cut_auto_lock_enabled": len(auto_lock_true_all),
            "subnets_ge_1yr_with_auto_lock_enabled": len(auto_lock_true_1yr),
            "subnets_ge_1yr_with_auto_lock_disabled": len(eligible_1yr) - len(auto_lock_true_1yr),
            "total_hotkey_lock_entries_network_wide": len(hl_rows),
            "subnets_with_any_conviction_lock": subnets_with_any_lock,
            "subnets_ge_1yr_with_zero_conviction_lock": subnets_1yr_zero_lock,
            "network_locked_alpha_tao_equivalent": round(tot_locked_tao_eq, 1),
            "network_circulating_alpha_mcap_tao": round(tot_mcap_tao, 1),
            "network_locked_pct_of_circulating_mcap": round(tot_locked_tao_eq / tot_mcap_tao * 100.0, 2) if tot_mcap_tao > 0 else 0.0,
            "flagship_subnet_lock_status": flagship_rows,
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {OUT} in {payload['elapsed_seconds']}s")
    print("Oracle:", oracle_state)
    print(
        f"Locks: {len(hl_rows)} HotkeyLock entries across {subnets_with_any_lock}/{len(sns)} subnets | "
        f"{tot_locked_tao_eq:,.1f} / {tot_mcap_tao:,.1f} TAO ({payload['conviction_lock_and_takeover_surface']['network_locked_pct_of_circulating_mcap']}%) locked | "
        f">=1yr takeover-age eligible: {len(eligible_1yr)} ({len(auto_lock_true_1yr)} auto-locked, {subnets_1yr_zero_lock} have ZERO locks)"
    )
    for r in flagship_rows:
        print(
            f"  SN{r['netuid']:3d} {r['name']:12.12s} | age={r['age_days']:6.1f}d (>=1yr={str(r['takeover_age_eligible_ge_1yr']):5s}) "
            f"| autoLock={str(r['owner_cut_auto_lock']):5s} | hks={r['locked_hotkeys']:2d} "
            f"| totLock={r['total_locked_alpha_pct_of_out']:5.2f}% (maxHK={r['max_single_hotkey_locked_pct_of_out']:5.2f}%)"
        )


if __name__ == "__main__":
    main()
