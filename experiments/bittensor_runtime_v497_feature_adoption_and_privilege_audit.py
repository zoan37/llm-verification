#!/usr/bin/env python3
"""
Audit #65 — Bittensor Finney Runtime v497 Feature-Adoption, Governance-Removal &
Privilege-Surface Census.

Executed at $0.00 spend against a single finalized Finney RPC block (pure Python stdlib):

  1. Governance & Sudo Surface (`runtime/src/lib.rs` + live storage):
     - Documents removal of `pallet_collective` (Triumvirate = 8), `pallet_membership`
       (TriumvirateMembers = 9, SenateMembers = 10), leaving `Sudo = 12` as sole root.
     - Reads live `Sudo::Key`, its `System::Account` balance/nonce, `SafeMode::EnteredUntil`,
       `BasketTradingEnabled`, `BasketTradingFrozen`, and `GammaEnabled`.

  2. Gamma & Emission Extensions Census:
     - Reads `GammaEnabled`, `SubnetGammaEnabled`, `SubnetGammaEmissionWhitelisted`,
       `SubnetGammaEmission`, `GammaDeposits` (all entries + total Gamma balance),
       `PendingGammaEmission`, `UnconvertedGammaEmission`, and `NullPruningTarget`.

  3. ColdkeySwap v2 Disputes & Announcements Census:
     - Reads every entry in `ColdkeySwapDisputes`, `ColdkeySwapAnnouncements`, and
       `ColdkeySwapV2PolicySnapshots`, plus each disputed/announcing coldkey's free TAO
       balance, tx nonce, and age in blocks/days.

  4. Custom Pallet Adoption Census Across v450–v497 Shipped Features:
     - `HashedAccounts` (post-quantum ML-DSA / EVM aliases): `Accounts`, `EvmAliases`,
       `MlDsaAccounts`, `DerivedAuthorities`.
     - `Crowdloan`: `NextCrowdloanId`, active `Crowdloans`, `Contributions`.
     - `LimitOrders`: `LimitOrdersEnabled`, total `Orders`, `ApprovedOrders`.
     - `MevShield`: `AuthorKeys`, `PendingExtrinsics`.
     - `Contracts`: `ContractInfoOf` count (Wasm smart contracts).
     - `Multisig`: pending `Multisigs` count.
     - `Proxy`: `Proxies` count (capped scan at 5,000 for speed).
     - `AlphaAssets`: `AlphaBurned`, `AlphaRecycled` across subnets.
     - `SubtensorModule`: `SubnetLeases`, `ColdkeyMinerCollateral`, `DecayingLock`,
       `OwnerCutAutoLockEnabled`, `EpochConsensus::Null`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import time
import urllib.request

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_runtime_v497_feature_adoption_and_privilege_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def rpc(method: str, params=None):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(RPC, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                obj = json.loads(resp.read())
            if "error" in obj:
                raise RuntimeError(f"RPC error {method}: {obj['error']}")
            return obj["result"]
        except Exception:
            if attempt == 5:
                raise
            time.sleep(0.5 * (attempt + 1))


def xxhash64(data: bytes, seed: int = 0) -> int:
    def rotl(x: int, r: int) -> int:
        return ((x << r) | (x >> (64 - r))) & M64

    n = len(data)
    i = 0
    if n >= 32:
        v1 = (seed + P1 + P2) & M64
        v2 = (seed + P2) & M64
        v3 = seed & M64
        v4 = (seed - P1) & M64
        while i <= n - 32:
            for lane_idx in range(4):
                k = struct.unpack_from("<Q", data, i + lane_idx * 8)[0]
                k = (k * P2) & M64
                k = rotl(k, 31)
                k = (k * P1) & M64
                if lane_idx == 0:
                    v1 = (rotl((v1 ^ k) & M64, 27) * P1 + P4) & M64
                elif lane_idx == 1:
                    v2 = (rotl((v2 ^ k) & M64, 27) * P1 + P4) & M64
                elif lane_idx == 2:
                    v3 = (rotl((v3 ^ k) & M64, 27) * P1 + P4) & M64
                else:
                    v4 = (rotl((v4 ^ k) & M64, 27) * P1 + P4) & M64
            i += 32
        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & M64
        for v in (v1, v2, v3, v4):
            v = (rotl((v * P2) & M64, 31) * P1) & M64
            h = ((h ^ v) * P1 + P4) & M64
    else:
        h = (seed + P5) & M64
    h = (h + n) & M64
    while i <= n - 8:
        k = struct.unpack_from("<Q", data, i)[0]
        k = (rotl((k * P2) & M64, 31) * P1) & M64
        h = (rotl((h ^ k) & M64, 27) * P1 + P4) & M64
        i += 8
    while i <= n - 4:
        k = struct.unpack_from("<I", data, i)[0]
        h = (rotl((h ^ ((k * P1) & M64)) & M64, 23) * P2 + P3) & M64
        i += 4
    while i < n:
        h = (rotl((h ^ ((data[i] * P5) & M64)) & M64, 11) * P1) & M64
        i += 1
    h ^= h >> 33
    h = (h * P2) & M64
    h ^= h >> 29
    h = (h * P3) & M64
    h ^= h >> 32
    return h


def twox128(name: str) -> str:
    b = name.encode()
    return struct.pack("<QQ", xxhash64(b, 0), xxhash64(b, 1)).hex()


def pref(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def blake2_128_concat(raw: bytes) -> str:
    return hashlib.blake2b(raw, digest_size=16).hexdigest() + raw.hex()


def ss58_encode(pub32: bytes, prefix: int = 42) -> str:
    payload = bytes([prefix]) + pub32
    ck = hashlib.blake2b(b"SS58PRE" + payload, digest_size=64).digest()[:2]
    data = payload + ck
    num = int.from_bytes(data, "big")
    chars = []
    while num > 0:
        num, rem = divmod(num, 58)
        chars.append(B58[rem])
    for b in data:
        if b == 0:
            chars.append("1")
        else:
            break
    return "".join(reversed(chars))


def get_all_keys(prefix: str, bh: str, cap: int = 5000) -> tuple[list[str], bool]:
    out = []
    last = None
    capped = False
    while True:
        batch = rpc("state_getKeysPaged", [prefix, 1000, last, bh])
        if not batch:
            break
        out.extend(batch)
        if len(out) >= cap:
            capped = True
            break
        if len(batch) < 1000:
            break
        last = batch[-1]
    return out, capped


def get_storage_map(keys: list[str], bh: str) -> dict[str, str | None]:
    out = {}
    for i in range(0, len(keys), 400):
        ch = rpc("state_queryStorageAt", [keys[i : i + 400], bh])[0]["changes"]
        for k, v in ch:
            out[k] = v
    return out


def decode_bool(h: str | None) -> bool:
    return bool(h and h != "0x" and bytes.fromhex(h[2:])[0] != 0)


def decode_u64(h: str | None) -> int:
    if not h or h == "0x":
        return 0
    b = bytes.fromhex(h[2:])
    return int.from_bytes(b[:8], "little") if len(b) >= 8 else int.from_bytes(b, "little")


def decode_u32(h: str | None) -> int:
    if not h or h == "0x":
        return 0
    return int.from_bytes(bytes.fromhex(h[2:])[:4], "little")


def decode_system_account(hex_val: str | None) -> dict:
    if not hex_val or hex_val == "0x":
        return {"nonce": 0, "free_tao": 0.0, "reserved_tao": 0.0}
    b = bytes.fromhex(hex_val[2:])
    if len(b) < 32:
        return {"nonce": 0, "free_tao": 0.0, "reserved_tao": 0.0}
    return {
        "nonce": struct.unpack_from("<I", b, 0)[0],
        "free_tao": round(int.from_bytes(b[16:24], "little") / 1e9, 4),
        "reserved_tao": round(int.from_bytes(b[24:32], "little") / 1e9, 4),
    }


def main():
    t0 = time.time()
    bh = rpc("chain_getFinalizedHead")
    hdr = rpc("chain_getHeader", [bh])
    block_num = int(hdr["number"], 16)
    rv = rpc("state_getRuntimeVersion", [bh])

    # 1. Governance & global feature flags
    scalar_map = {
        "sudo_key": pref("Sudo", "Key"),
        "safe_mode_entered_until": pref("SafeMode", "EnteredUntil"),
        "gamma_enabled": pref("SubtensorModule", "GammaEnabled"),
        "basket_trading_enabled": pref("SubtensorModule", "BasketTradingEnabled"),
        "limit_orders_enabled": pref("LimitOrders", "LimitOrdersEnabled"),
        "next_crowdloan_id": pref("Crowdloan", "NextCrowdloanId"),
        "next_subnet_lease_id": pref("SubtensorModule", "NextSubnetLeaseId"),
        "admin_freeze_window": pref("SubtensorModule", "AdminFreezeWindow"),
        "owner_hyperparam_rate_limit": pref("SubtensorModule", "OwnerHyperparamRateLimit"),
        "tao_usd_price": pref("SubtensorModule", "TaoUsdPrice"),
    }
    sv = get_storage_map(list(scalar_map.values()), bh)
    sudo_hex = sv.get(scalar_map["sudo_key"])
    sudo_ss58 = ss58_encode(bytes.fromhex(sudo_hex[2:])) if sudo_hex and len(sudo_hex) == 66 else None
    sudo_acc = (
        decode_system_account(rpc("state_getStorage", [pref("System", "Account") + blake2_128_concat(bytes.fromhex(sudo_hex[2:])), bh]))
        if sudo_hex and len(sudo_hex) == 66
        else None
    )
    tao_usd_raw = sv.get(scalar_map["tao_usd_price"])
    tao_usd = (
        struct.unpack_from("<Q", bytes.fromhex(tao_usd_raw[2:]), 0)[0] / 1e9
        if tao_usd_raw and len(tao_usd_raw) >= 18
        else 0.0
    )

    # 2. Gamma & Null pruning census
    gamma_enabled_keys, _ = get_all_keys(pref("SubtensorModule", "SubnetGammaEnabled"), bh)
    gamma_wl_keys, _ = get_all_keys(pref("SubtensorModule", "SubnetGammaEmissionWhitelisted"), bh)
    gamma_em_keys, _ = get_all_keys(pref("SubtensorModule", "SubnetGammaEmission"), bh)
    gamma_dep_keys, _ = get_all_keys(pref("SubtensorModule", "GammaDeposits"), bh)
    gamma_spent_keys, _ = get_all_keys(pref("SubtensorModule", "GammaSpent"), bh)
    gamma_pend_keys, _ = get_all_keys(pref("SubtensorModule", "PendingGammaEmission"), bh)
    gamma_unconv_keys, _ = get_all_keys(pref("SubtensorModule", "UnconvertedGammaEmission"), bh)
    null_prune_keys, _ = get_all_keys(pref("SubtensorModule", "NullPruningTarget"), bh)
    basket_frozen_keys, _ = get_all_keys(pref("SubtensorModule", "BasketTradingFrozen"), bh)

    gamma_vals = get_storage_map(gamma_enabled_keys + gamma_wl_keys + gamma_em_keys + gamma_dep_keys + null_prune_keys, bh)
    gamma_enabled_subnets = [int.from_bytes(bytes.fromhex(k[-4:]), "little") for k in gamma_enabled_keys if decode_bool(gamma_vals.get(k))]
    gamma_wl_subnets = [int.from_bytes(bytes.fromhex(k[-4:]), "little") for k in gamma_wl_keys if decode_bool(gamma_vals.get(k))]
    gamma_em_subnets = [int.from_bytes(bytes.fromhex(k[-4:]), "little") for k in gamma_em_keys]
    gamma_deposits_decoded = []
    for k in gamma_dep_keys:
        v = gamma_vals.get(k)
        if not v or len(v) < 82:
            continue
        b = bytes.fromhex(v[2:])
        netuid = int.from_bytes(bytes.fromhex(k[66:70]), "little")
        ck = ss58_encode(b[:32])
        bal = int.from_bytes(b[32:40], "little") / 1e9
        gamma_deposits_decoded.append({"netuid": netuid, "coldkey": ck, "balance_gamma": round(bal, 6)})

    null_pruning = {
        int.from_bytes(bytes.fromhex(k[-4:]), "little"): int.from_bytes(bytes.fromhex(gamma_vals[k][2:])[:2], "little")
        for k in null_prune_keys
        if gamma_vals.get(k)
    }

    # 3. ColdkeySwap v2 Disputes & Announcements
    disp_keys, _ = get_all_keys(pref("SubtensorModule", "ColdkeySwapDisputes"), bh)
    ann_keys, _ = get_all_keys(pref("SubtensorModule", "ColdkeySwapAnnouncements"), bh)
    pol_keys, _ = get_all_keys(pref("SubtensorModule", "ColdkeySwapV2PolicySnapshots"), bh)
    swap_vals = get_storage_map(disp_keys + ann_keys + pol_keys, bh)

    # Fetch System::Account for disputed and announcing coldkeys (Twox64Concat -> last 64 hex chars = 32B account)
    ck_bytes_list = []
    for k in disp_keys + ann_keys:
        ck_bytes_list.append(bytes.fromhex(k[-64:]))
    acc_keys = {ss58_encode(cb): pref("System", "Account") + blake2_128_concat(cb) for cb in ck_bytes_list}
    acc_vals = get_storage_map(list(acc_keys.values()), bh) if acc_keys else {}

    disputes = []
    for k in disp_keys:
        ck = ss58_encode(bytes.fromhex(k[-64:]))
        blk = decode_u64(swap_vals.get(k))
        acc = decode_system_account(acc_vals.get(acc_keys[ck]))
        disputes.append({
            "coldkey": ck,
            "dispute_block": blk,
            "age_days": round((block_num - blk) * 12 / 86400, 1) if blk and blk <= block_num else None,
            "free_tao": acc["free_tao"],
            "nonce": acc["nonce"],
        })

    announcements = []
    for k in ann_keys:
        ck = ss58_encode(bytes.fromhex(k[-64:]))
        v = swap_vals.get(k)
        b = bytes.fromhex(v[2:]) if v else b""
        exec_blk = int.from_bytes(b[:4], "little") if len(b) >= 4 else 0
        acc = decode_system_account(acc_vals.get(acc_keys[ck]))
        announcements.append({
            "coldkey": ck,
            "execution_block": exec_blk,
            "age_or_eta_days": round((block_num - exec_blk) * 12 / 86400, 1) if exec_blk else None,
            "free_tao": acc["free_tao"],
            "nonce": acc["nonce"],
        })

    # 4. Pallet-by-pallet feature adoption census
    pallet_probes = [
        ("HashedAccounts", "Accounts"),
        ("HashedAccounts", "EvmAliases"),
        ("HashedAccounts", "MlDsaAccounts"),
        ("HashedAccounts", "DerivedAuthorities"),
        ("Crowdloan", "Crowdloans"),
        ("Crowdloan", "Contributions"),
        ("LimitOrders", "Orders"),
        ("LimitOrders", "ApprovedOrders"),
        ("MevShield", "AuthorKeys"),
        ("MevShield", "PendingExtrinsics"),
        ("Contracts", "ContractInfoOf"),
        ("Contracts", "CodeInfoOf"),
        ("Multisig", "Multisigs"),
        ("Proxy", "Proxies"),
        ("Scheduler", "Agenda"),
        ("SubtensorModule", "SubnetLeases"),
        ("SubtensorModule", "ColdkeyMinerCollateral"),
        ("SubtensorModule", "DecayingLock"),
        ("SubtensorModule", "OwnerCutAutoLockEnabled"),
        ("SubtensorModule", "SubnetEpochConsensus"),
        ("SubtensorModule", "PendingBasketDeposits"),
        ("SubtensorModule", "BasketTwr"),
        ("AlphaAssets", "AlphaBurned"),
        ("AlphaAssets", "AlphaRecycled"),
    ]
    adoption = {}
    for pal, item in pallet_probes:
        ks, capped = get_all_keys(pref(pal, item), bh, cap=3000)
        adoption[f"{pal}.{item}"] = {
            "key_count": len(ks),
            "capped_at_3000": capped,
        }

    # Check AlphaAssets.AlphaBurned & AlphaRecycled non-zero totals
    ab_keys, _ = get_all_keys(pref("AlphaAssets", "AlphaBurned"), bh)
    ar_keys, _ = get_all_keys(pref("AlphaAssets", "AlphaRecycled"), bh)
    aa_vals = get_storage_map(ab_keys + ar_keys, bh)
    ab_nonzero = sum(1 for k in ab_keys if decode_u64(aa_vals.get(k)) > 0)
    ar_nonzero = sum(1 for k in ar_keys if decode_u64(aa_vals.get(k)) > 0)

    # Check OwnerCutAutoLockEnabled true count
    ocl_keys, _ = get_all_keys(pref("SubtensorModule", "OwnerCutAutoLockEnabled"), bh)
    ocl_vals = get_storage_map(ocl_keys, bh)
    ocl_true = sum(1 for k in ocl_keys if decode_bool(ocl_vals.get(k)))

    # Check SubnetEpochConsensus::Null count
    ec_keys, _ = get_all_keys(pref("SubtensorModule", "SubnetEpochConsensus"), bh)
    ec_vals = get_storage_map(ec_keys, bh)
    ec_null = [int.from_bytes(bytes.fromhex(k[-4:]), "little") for k in ec_keys if ec_vals.get(k) == "0x01"]

    # Summarize GammaDeposits by subnet
    gamma_by_subnet = {}
    for d in gamma_deposits_decoded:
        s = gamma_by_subnet.setdefault(d["netuid"], {"deposits": 0, "nonzero_deposits": 0, "total_gamma": 0.0})
        s["deposits"] += 1
        if d["balance_gamma"] > 0:
            s["nonzero_deposits"] += 1
            s["total_gamma"] = round(s["total_gamma"] + d["balance_gamma"], 4)

    result = {
        "audit_name": "Bittensor Finney Runtime v497 Feature-Adoption, Governance-Removal & Privilege-Surface Census",
        "audit_number": 65,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "finney_head_block": block_num,
        "finney_block_hash": bh,
        "runtime_spec_version": rv.get("specVersion"),
        "tao_usd_oracle": round(tao_usd, 4),
        "governance_and_privilege_surface": {
            "removed_governance_pallets_in_runtime_lib_rs": [
                "pallet_collective::<Instance1> (Triumvirate, index 8 — commented out)",
                "pallet_membership::<Instance1> (TriumvirateMembers, index 9 — commented out)",
                "pallet_membership::<Instance2> (SenateMembers, index 10 — commented out)",
            ],
            "sole_root_pallet": "Sudo (index 12)",
            "sudo_key": sudo_ss58,
            "sudo_account": sudo_acc,
            "safe_mode_entered_until": decode_u32(sv.get(scalar_map["safe_mode_entered_until"])),
            "admin_freeze_window_blocks": decode_u32(sv.get(scalar_map["admin_freeze_window"])),
            "owner_hyperparam_rate_limit_blocks": decode_u32(sv.get(scalar_map["owner_hyperparam_rate_limit"])),
            "basket_trading_enabled": decode_bool(sv.get(scalar_map["basket_trading_enabled"])),
            "basket_trading_frozen_validators": len(basket_frozen_keys),
            "gamma_enabled_global": decode_bool(sv.get(scalar_map["gamma_enabled"])),
            "limit_orders_enabled_global": decode_bool(sv.get(scalar_map["limit_orders_enabled"])),
            "next_crowdloan_id_all_time": decode_u32(sv.get(scalar_map["next_crowdloan_id"])),
            "next_subnet_lease_id_all_time": decode_u32(sv.get(scalar_map["next_subnet_lease_id"])),
        },
        "gamma_and_null_adoption": {
            "gamma_enabled_global": decode_bool(sv.get(scalar_map["gamma_enabled"])),
            "subnets_gamma_enabled": sorted(gamma_enabled_subnets),
            "subnets_gamma_emission_whitelisted": sorted(gamma_wl_subnets),
            "subnets_with_gamma_emission_entries": sorted(gamma_em_subnets),
            "gamma_deposits_count": len(gamma_deposits_decoded),
            "gamma_deposits_total": round(sum(d["balance_gamma"] for d in gamma_deposits_decoded), 6),
            "gamma_deposits_by_subnet": dict(sorted(gamma_by_subnet.items(), key=lambda kv: kv[1]["total_gamma"], reverse=True)),
            "gamma_deposits_sample": gamma_deposits_decoded[:10],
            "gamma_spent_entries": len(gamma_spent_keys),
            "pending_gamma_emission_entries": len(gamma_pend_keys),
            "unconverted_gamma_emission_entries": len(gamma_unconv_keys),
            "epoch_consensus_null_subnets": sorted(ec_null),
            "null_pruning_targets": null_pruning,
        },
        "coldkey_swap_v2_state": {
            "active_disputes_count": len(disputes),
            "active_disputes": disputes,
            "pending_announcements_count": len(announcements),
            "pending_announcements_total_free_tao": round(sum(a["free_tao"] for a in announcements), 2),
            "pending_announcements_sample": sorted(announcements, key=lambda x: x["free_tao"], reverse=True)[:10],
            "v2_policy_snapshots_count": len(pol_keys),
        },
        "pallet_feature_adoption_census": adoption,
        "summary_highlights": {
            "hashed_accounts_total_entries": sum(
                adoption[f"HashedAccounts.{x}"]["key_count"]
                for x in ("Accounts", "EvmAliases", "MlDsaAccounts", "DerivedAuthorities")
            ),
            "active_crowdloans": adoption["Crowdloan.Crowdloans"]["key_count"],
            "active_subnet_leases": adoption["SubtensorModule.SubnetLeases"]["key_count"],
            "active_wasm_contracts": adoption["Contracts.ContractInfoOf"]["key_count"],
            "active_limit_orders": adoption["LimitOrders.Orders"]["key_count"],
            "mev_shield_author_keys": adoption["MevShield.AuthorKeys"]["key_count"],
            "mev_shield_pending_extrinsics": adoption["MevShield.PendingExtrinsics"]["key_count"],
            "owner_cut_autolock_true_subnets": ocl_true,
            "alpha_assets_burned_nonzero_subnets": ab_nonzero,
            "alpha_assets_recycled_nonzero_subnets": ar_nonzero,
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {OUT} in {result['elapsed_seconds']}s")
    print(json.dumps(result, indent=2)[:4200])


if __name__ == "__main__":
    main()
