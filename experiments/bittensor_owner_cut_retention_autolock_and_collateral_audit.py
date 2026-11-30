#!/usr/bin/env python3
"""
Audit #54 — Bittensor All-131-Subnet OwnerCut Retention & Auto-Lock Census,
SubnetEmissionWeights, Serial Multi-Subnet Founders, Miner Collateral & PendingBasketDeposits.

Executed at $0.00 spend against a single finalized Finney RPC block (pure Python stdlib):

  1. OwnerCutAutoLockEnabled & SubnetEmissionWeights Census (All 131 Subnets):
     - Reads `OwnerCutAutoLockEnabled(netuid)` (defaults to `false` per lib.rs:2389-2397)
       and `SubnetEmissionWeights(netuid)` (`[burn, recycle, owner, validator, miner]`)
       across all 131 active subnets.

  2. Complete SubnetOwner Skin-in-the-Game vs Cumulative `SubnetOwnerCutAccrued` Audit:
     - For EVERY active subnet, reads `SubnetOwnerCutAccrued(netuid)` (cumulative all-time
       Alpha accrued to the owner slot), `SubnetTAO` & `SubnetAlphaIn` (spot price), and
       the `SubnetOwner` coldkey's TOTAL current staked Alpha on its own subnet across ALL
       hotkeys in `StakingHotkeys(owner_coldkey)` (plus `SubnetOwnerHotkey`), decoded via
       `AlphaV2` (`SafeFloat = mantissa * 10**exponent`, primitives/share-pool/src/lib.rs:27-42),
       `TotalHotkeySharesV2`, `TotalHotkeyAlpha`, and verified against `AlphaSharePoolEpoch ==
       AlphaShareEpoch` so closed pools read as exact 0.
     - Also checks whether the owner has any active `Lock` or perpetual `DecayingLock == false`
       on its own subnet, and computes `owner_retention_pct = current_staked_alpha / accrued_cut`.

  3. Multi-Subnet Serial Founder Graph:
     - Measures unique `SubnetOwner` coldkeys vs 131 subnets, coldkeys owning >=2 subnets,
       and shared `SubnetOwnerHotkey`s across distinct coldkeys.

  4. Chain-Wide `ColdkeyMinerCollateral`, `DecayingLock` (Perpetual Locks), `SubnetLeases`,
     and `PendingBasketDeposits` Census:
     - Counts every active `ColdkeyMinerCollateral` entry and spot-marks it to TAO.
     - Counts all perpetual `DecayingLock == false` entries and active `SubnetLeases`.
     - Measures total queued entries, unique hotkeys, and total TAO spot-mark inside
       `PendingBasketDeposits`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import time
import urllib.request
from collections import defaultdict

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_owner_cut_retention_autolock_and_collateral_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def rpc(method: str, params=None):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(RPC, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                obj = json.loads(resp.read())
            if "error" in obj:
                raise RuntimeError(f"RPC error {method}: {obj['error']}")
            return obj["result"]
        except Exception:
            if attempt == 4:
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


def twox128(s: str) -> str:
    b = s.encode()
    return struct.pack("<QQ", xxhash64(b, 0), xxhash64(b, 1)).hex()


def sp(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def b2c(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=16).digest() + b


def id_u16(n: int) -> str:
    return struct.pack("<H", n).hex()


def ss58_encode(pub32: bytes, prefix: int = 42) -> str:
    body = bytes([prefix]) + pub32
    ck = hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()[:2]
    num = int.from_bytes(body + ck, "big")
    out = []
    while num:
        num, rem = divmod(num, 58)
        out.append(B58[rem])
    for byte in body + ck:
        if byte == 0:
            out.append("1")
        else:
            break
    return "".join(reversed(out))


def read_compact(buf: bytes, off: int):
    b0 = buf[off]
    mode = b0 & 3
    if mode == 0:
        return b0 >> 2, off + 1
    if mode == 1:
        v = struct.unpack_from("<H", buf, off)[0] >> 2
        return v, off + 2
    if mode == 2:
        v = struct.unpack_from("<I", buf, off)[0] >> 2
        return v, off + 4
    nbytes = (b0 >> 2) + 4
    return int.from_bytes(buf[off + 1 : off + 1 + nbytes], "little"), off + 1 + nbytes


def decode_vec_str(vb: bytes, off: int):
    n, off = read_compact(vb, off)
    return vb[off : off + n].decode("utf-8", "replace"), off + n


def fetch_all_keys(pallet: str, item: str, bh: str, cap: int = 20000) -> list[str]:
    pref = sp(pallet, item)
    keys = []
    start = None
    while len(keys) < cap:
        batch = rpc("state_getKeysPaged", [pref, 1000, start, bh])
        if not batch:
            break
        keys.extend(batch)
        if len(batch) < 1000:
            break
        start = batch[-1]
    return keys


def fetch_all_kv(pallet: str, item: str, bh: str, cap: int = 20000):
    keys = fetch_all_keys(pallet, item, bh, cap=cap)
    out = []
    for i in range(0, len(keys), 250):
        chunk = keys[i : i + 250]
        res = rpc("state_queryStorageAt", [chunk, bh])[0]["changes"]
        out.extend(res)
    return out


def batch_query(keys: list[str], bh: str, chunk_size: int = 250) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    uniq = list(dict.fromkeys(keys))
    for i in range(0, len(uniq), chunk_size):
        chunk = uniq[i : i + chunk_size]
        res = rpc("state_queryStorageAt", [chunk, bh])[0]["changes"]
        for k, v in res:
            out[k] = v
    return out


def decode_safe_float(val_hex: str | None) -> float:
    if not val_hex:
        return 0.0
    b = bytes.fromhex(val_hex[2:])
    if len(b) < 24:
        return 0.0
    m = int.from_bytes(b[:16], "little")
    e = struct.unpack_from("<q", b, 16)[0]
    if m == 0:
        return 0.0
    return float(m) * (10.0 ** e)


def decode_u64(val_hex: str | None) -> int:
    if not val_hex:
        return 0
    return struct.unpack_from("<Q", bytes.fromhex(val_hex[2:]), 0)[0]


def decode_vec_account32(val_hex: str | None) -> list[bytes]:
    if not val_hex:
        return []
    vb = bytes.fromhex(val_hex[2:])
    n, off = read_compact(vb, 0)
    return [vb[off + 32 * i : off + 32 * (i + 1)] for i in range(n)]


def decode_emission_weights(val_hex: str | None) -> dict[str, float]:
    # Default if unset: burn=0, recycle=0, owner=0.18, validator=0.41, miner=0.41
    if not val_hex:
        return {"burn": 0.0, "recycle": 0.0, "owner": 18.0, "validator": 41.0, "miner": 41.0, "custom": False}
    vb = bytes.fromhex(val_hex[2:])
    n, off = read_compact(vb, 0)
    vals = [struct.unpack_from("<Q", vb, off + 8 * i)[0] / float(M64) * 100.0 for i in range(n)]
    if len(vals) != 5:
        return {"burn": 0.0, "recycle": 0.0, "owner": 18.0, "validator": 41.0, "miner": 41.0, "custom": False}
    return {
        "burn": round(vals[0], 2),
        "recycle": round(vals[1], 2),
        "owner": round(vals[2], 2),
        "validator": round(vals[3], 2),
        "miner": round(vals[4], 2),
        "custom": True,
    }


def main():
    t0 = time.time()
    bh = rpc("chain_getFinalizedHead")
    head_block = int(rpc("chain_getHeader", [bh])["number"], 16)
    print(f"Finney finalized head block: {head_block}")

    # 1. Core per-subnet maps
    own_kv = fetch_all_kv("SubtensorModule", "SubnetOwner", bh, cap=500)
    ohk_kv = fetch_all_kv("SubtensorModule", "SubnetOwnerHotkey", bh, cap=500)
    emi_kv = fetch_all_kv("SubtensorModule", "SubnetTaoInEmission", bh, cap=500)
    tao_kv = fetch_all_kv("SubtensorModule", "SubnetTAO", bh, cap=500)
    ain_kv = fetch_all_kv("SubtensorModule", "SubnetAlphaIn", bh, cap=500)
    aout_kv = fetch_all_kv("SubtensorModule", "SubnetAlphaOut", bh, cap=500)
    acc_kv = fetch_all_kv("SubtensorModule", "SubnetOwnerCutAccrued", bh, cap=500)
    al_kv = fetch_all_kv("SubtensorModule", "OwnerCutAutoLockEnabled", bh, cap=500)
    ew_kv = fetch_all_kv("SubtensorModule", "SubnetEmissionWeights", bh, cap=500)
    id_kv = fetch_all_kv("SubtensorModule", "SubnetIdentitiesV3", bh, cap=500)
    v2_kv = fetch_all_kv("SubtensorModule", "IdentitiesV2", bh, cap=5000)

    def parse_u16_map(kv, item):
        pref = sp("SubtensorModule", item)
        m = {}
        for k, v in kv:
            if not v:
                continue
            nid = struct.unpack_from("<H", bytes.fromhex(k[len(pref):]), 0)[0]
            if nid > 0:
                m[nid] = v
        return m

    owner_map = {nid: bytes.fromhex(v[2:]) for nid, v in parse_u16_map(own_kv, "SubnetOwner").items()}
    ohk_map = {nid: bytes.fromhex(v[2:]) for nid, v in parse_u16_map(ohk_kv, "SubnetOwnerHotkey").items()}
    tao_day_map = {nid: decode_u64(v) * 7200.0 / 1e9 for nid, v in parse_u16_map(emi_kv, "SubnetTaoInEmission").items()}
    pool_tao_map = {nid: decode_u64(v) / 1e9 for nid, v in parse_u16_map(tao_kv, "SubnetTAO").items()}
    pool_ain_map = {nid: decode_u64(v) / 1e9 for nid, v in parse_u16_map(ain_kv, "SubnetAlphaIn").items()}
    pool_aout_map = {nid: decode_u64(v) / 1e9 for nid, v in parse_u16_map(aout_kv, "SubnetAlphaOut").items()}
    accrued_map = {nid: decode_u64(v) / 1e9 for nid, v in parse_u16_map(acc_kv, "SubnetOwnerCutAccrued").items()}
    autolock_map = {nid: bool(bytes.fromhex(v[2:])[0]) for nid, v in parse_u16_map(al_kv, "OwnerCutAutoLockEnabled").items()}
    ew_raw_map = parse_u16_map(ew_kv, "SubnetEmissionWeights")

    sn_names: dict[int, str] = {}
    for nid, v in parse_u16_map(id_kv, "SubnetIdentitiesV3").items():
        try:
            name, _ = decode_vec_str(bytes.fromhex(v[2:]), 0)
            sn_names[nid] = name
        except Exception:
            pass

    ck_names: dict[bytes, str] = {}
    pref_v2 = sp("SubtensorModule", "IdentitiesV2")
    for k, v in v2_kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(pref_v2):])
        if len(rem) >= 48:
            ck = rem[16:48]
            try:
                nm, _ = decode_vec_str(bytes.fromhex(v[2:]), 0)
                if nm:
                    ck_names[ck] = nm
            except Exception:
                pass

    nids = sorted(owner_map.keys())
    print(f"Active non-root subnets: {len(nids)}")

    # 2. Fetch StakingHotkeys(owner_ck), System::Account(owner_ck), DecayingLock(owner_ck, nid), Lock(owner_ck, nid, hk)
    pref_shk = sp("SubtensorModule", "StakingHotkeys")
    pref_sys = sp("System", "Account")
    pref_dlock = sp("SubtensorModule", "DecayingLock")

    uniq_owners = list(dict.fromkeys(owner_map.values()))
    q1 = []
    for ck in uniq_owners:
        q1.append(pref_shk + b2c(ck).hex())
        q1.append(pref_sys + b2c(ck).hex())
    for nid in nids:
        q1.append(pref_dlock + b2c(owner_map[nid]).hex() + id_u16(nid))
    res1 = batch_query(q1, bh, chunk_size=250)

    owner_staking_hks: dict[bytes, list[bytes]] = {}
    owner_free_tao: dict[bytes, float] = {}
    for ck in uniq_owners:
        owner_staking_hks[ck] = decode_vec_account32(res1.get(pref_shk + b2c(ck).hex()))
        av = res1.get(pref_sys + b2c(ck).hex())
        if av:
            ab = bytes.fromhex(av[2:])
            owner_free_tao[ck] = struct.unpack_from("<Q", ab, 16)[0] / 1e9 if len(ab) >= 24 else 0.0
        else:
            owner_free_tao[ck] = 0.0

    # 3. For every (nid, owner_ck) and every hotkey hk in (StakingHotkeys(owner_ck) U {SubnetOwnerHotkey(nid)}),
    #    fetch AlphaV2(hk, owner_ck, nid), AlphaShareEpoch(hk, owner_ck, nid),
    #    TotalHotkeySharesV2(hk, nid), TotalHotkeyAlpha(hk, nid), AlphaSharePoolEpoch(hk, nid), Lock(owner_ck, nid, hk)
    pref_a2 = sp("SubtensorModule", "AlphaV2")
    pref_ase = sp("SubtensorModule", "AlphaShareEpoch")
    pref_ths2 = sp("SubtensorModule", "TotalHotkeySharesV2")
    pref_tha = sp("SubtensorModule", "TotalHotkeyAlpha")
    pref_aspe = sp("SubtensorModule", "AlphaSharePoolEpoch")
    pref_lock = sp("SubtensorModule", "Lock")

    q2 = []
    owner_hk_sets: dict[int, list[bytes]] = {}
    for nid in nids:
        ck = owner_map[nid]
        hks = list(dict.fromkeys(([ohk_map[nid]] if nid in ohk_map else []) + owner_staking_hks.get(ck, [])))
        owner_hk_sets[nid] = hks
        nh = id_u16(nid)
        bck = b2c(ck).hex()
        for hk in hks:
            bhk = b2c(hk).hex()
            q2.append(pref_a2 + bhk + bck + nh)
            q2.append(pref_ase + bhk + bck + nh)
            q2.append(pref_ths2 + bhk + nh)
            q2.append(pref_tha + bhk + nh)
            q2.append(pref_aspe + bhk + nh)
            q2.append(pref_lock + bck + nh + bhk)

    print(f"Batch-querying {len(set(q2))} stake/lock keys for all 131 SubnetOwners across all staking hotkeys...")
    res2 = batch_query(q2, bh, chunk_size=250)

    subnet_rows = []
    for nid in nids:
        ck = owner_map[nid]
        nh = id_u16(nid)
        bck = b2c(ck).hex()
        ohk = ohk_map.get(nid)

        price = (pool_tao_map.get(nid, 0.0) / pool_ain_map.get(nid, 1.0)) if pool_ain_map.get(nid, 0.0) > 0 else 0.0
        accrued_alpha = accrued_map.get(nid, 0.0)
        accrued_tao_spot = accrued_alpha * price

        total_owner_alpha = 0.0
        owner_hk_alpha = 0.0
        has_any_lock = False
        for hk in owner_hk_sets[nid]:
            bhk = b2c(hk).hex()
            pool_ep = decode_u64(res2.get(pref_aspe + bhk + nh))
            share_ep = decode_u64(res2.get(pref_ase + bhk + bck + nh))
            if share_ep == pool_ep:
                shares = decode_safe_float(res2.get(pref_a2 + bhk + bck + nh))
                tot_shares = decode_safe_float(res2.get(pref_ths2 + bhk + nh))
                tot_alpha = decode_u64(res2.get(pref_tha + bhk + nh)) / 1e9
                if shares > 0 and tot_shares > 0 and tot_alpha > 0:
                    amt = tot_alpha * (shares / tot_shares)
                    total_owner_alpha += amt
                    if ohk and hk == ohk:
                        owner_hk_alpha = amt
            lv = res2.get(pref_lock + bck + nh + bhk)
            if lv:
                has_any_lock = True

        dlock_v = res1.get(pref_dlock + bck + nh)
        is_perpetual_lock = (dlock_v is not None and bytes.fromhex(dlock_v[2:])[0] == 0)
        ew = decode_emission_weights(ew_raw_map.get(nid))
        retention_pct = round(total_owner_alpha / accrued_alpha * 100.0, 2) if accrued_alpha > 1.0 else None

        subnet_rows.append({
            "netuid": nid,
            "name": sn_names.get(nid, f"SN{nid}"),
            "tao_day": round(tao_day_map.get(nid, 0.0), 2),
            "pool_tao": round(pool_tao_map.get(nid, 0.0), 2),
            "spot_price_tao": round(price, 6),
            "owner_coldkey": ss58_encode(ck),
            "owner_name": ck_names.get(ck, ""),
            "owner_hotkey": ss58_encode(ohk) if ohk else "",
            "owner_free_tao": round(owner_free_tao.get(ck, 0.0), 2),
            "owner_cut_autolock_enabled": autolock_map.get(nid, False),
            "has_active_lock_on_own_subnet": has_any_lock,
            "has_perpetual_lock_on_own_subnet": is_perpetual_lock,
            "emission_weights_pct": ew,
            "accrued_owner_cut_alpha": round(accrued_alpha, 2),
            "accrued_owner_cut_spot_tao": round(accrued_tao_spot, 2),
            "owner_current_staked_alpha_all_hks": round(total_owner_alpha, 2),
            "owner_current_staked_alpha_owner_hk": round(owner_hk_alpha, 2),
            "owner_current_staked_spot_tao": round(total_owner_alpha * price, 2),
            "owner_retention_of_accrued_cut_pct": retention_pct,
        })

    subnet_rows.sort(key=lambda x: x["tao_day"], reverse=True)

    # 4. Serial Multi-Subnet Founders & Shared OwnerHotkey Graph
    ck_to_nids: dict[str, list[int]] = defaultdict(list)
    hk_to_nids: dict[str, list[int]] = defaultdict(list)
    for r in subnet_rows:
        ck_to_nids[r["owner_coldkey"]].append(r["netuid"])
        if r["owner_hotkey"]:
            hk_to_nids[r["owner_hotkey"]].append(r["netuid"])

    multi_ck_founders = sorted(
        [
            {
                "owner_coldkey": ck,
                "owner_name": next((r["owner_name"] for r in subnet_rows if r["owner_coldkey"] == ck), ""),
                "subnet_count": len(ns),
                "netuids": ns,
                "combined_tao_day": round(sum(r["tao_day"] for r in subnet_rows if r["owner_coldkey"] == ck), 2),
                "combined_pool_tao": round(sum(r["pool_tao"] for r in subnet_rows if r["owner_coldkey"] == ck), 2),
            }
            for ck, ns in ck_to_nids.items()
            if len(ns) >= 2
        ],
        key=lambda x: (-x["subnet_count"], -x["combined_tao_day"]),
    )
    shared_ohks = [
        {"owner_hotkey": hk, "netuids": ns, "distinct_owner_coldkeys": len({r["owner_coldkey"] for r in subnet_rows if r["owner_hotkey"] == hk})}
        for hk, ns in hk_to_nids.items()
        if len(ns) >= 2
    ]

    # 5. Chain-Wide ColdkeyMinerCollateral, DecayingLock, SubnetLeases, PendingBasketDeposits
    col_kv = fetch_all_kv("SubtensorModule", "ColdkeyMinerCollateral", bh, cap=20000)
    pref_col = sp("SubtensorModule", "ColdkeyMinerCollateral")
    col_by_nid: dict[int, float] = defaultdict(float)
    col_tao_by_nid: dict[int, float] = defaultdict(float)
    col_entries = 0
    for k, v in col_kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(pref_col):])
        nid = struct.unpack_from("<H", rem, 0)[0]
        amt_alpha = decode_u64(v) / 1e9
        if amt_alpha > 0:
            col_entries += 1
            col_by_nid[nid] += amt_alpha
            price = (pool_tao_map.get(nid, 0.0) / pool_ain_map.get(nid, 1.0)) if pool_ain_map.get(nid, 0.0) > 0 else 0.0
            col_tao_by_nid[nid] += amt_alpha * price

    dlock_kv = fetch_all_kv("SubtensorModule", "DecayingLock", bh, cap=10000)
    perpetual_locks = sum(1 for _, v in dlock_kv if v and bytes.fromhex(v[2:])[0] == 0)

    lease_keys = fetch_all_keys("SubtensorModule", "SubnetLeases", bh, cap=500)

    pbd_kv = fetch_all_kv("SubtensorModule", "PendingBasketDeposits", bh, cap=20000)
    pref_pbd = sp("SubtensorModule", "PendingBasketDeposits")
    pbd_total_tao = 0.0
    pbd_hks: set[bytes] = set()
    pbd_by_nid: dict[int, float] = defaultdict(float)
    for k, v in pbd_kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(pref_pbd):])
        if len(rem) >= 50:
            hk = rem[16:48]
            nid = struct.unpack_from("<H", rem, 48)[0]
            pbd_hks.add(hk)
            amt_alpha = decode_u64(v) / 1e9
            price = (pool_tao_map.get(nid, 0.0) / pool_ain_map.get(nid, 1.0)) if pool_ain_map.get(nid, 0.0) > 0 else 0.0
            tval = amt_alpha * price
            pbd_total_tao += tval
            pbd_by_nid[nid] += tval

    # Aggregates for OwnerCut retention & AutoLock
    autolock_on = [r for r in subnet_rows if r["owner_cut_autolock_enabled"]]
    has_lock = [r for r in subnet_rows if r["has_active_lock_on_own_subnet"]]
    has_perp = [r for r in subnet_rows if r["has_perpetual_lock_on_own_subnet"]]
    custom_ew = [r for r in subnet_rows if r["emission_weights_pct"]["custom"]]
    owner_cut_lt_18 = [r for r in subnet_rows if r["emission_weights_pct"]["owner"] < 17.99]
    owner_cut_zero = [r for r in subnet_rows if r["emission_weights_pct"]["owner"] <= 0.01]

    with_accrued = [r for r in subnet_rows if r["accrued_owner_cut_alpha"] > 1.0]
    ret_lt_10 = [r for r in with_accrued if (r["owner_retention_of_accrued_cut_pct"] or 0.0) < 10.0]
    ret_lt_1 = [r for r in with_accrued if (r["owner_retention_of_accrued_cut_pct"] or 0.0) < 1.0]
    ret_zero = [r for r in with_accrued if r["owner_current_staked_alpha_all_hks"] < 0.01]
    ret_ge_50 = [r for r in with_accrued if (r["owner_retention_of_accrued_cut_pct"] or 0.0) >= 50.0]

    total_accrued_spot_tao = sum(r["accrued_owner_cut_spot_tao"] for r in with_accrued)
    total_retained_spot_tao = sum(r["owner_current_staked_spot_tao"] for r in with_accrued)
    # Cap per-subnet retention at 100% for fair weighted retention (excludes owners who bought extra Alpha)
    total_retained_capped_tao = sum(min(r["owner_current_staked_spot_tao"], r["accrued_owner_cut_spot_tao"]) for r in with_accrued)
    med_retention = round(sorted(r["owner_retention_of_accrued_cut_pct"] for r in with_accrued)[len(with_accrued) // 2], 2) if with_accrued else None

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_owner_cut_retention_autolock_and_collateral_audit",
        "audit_number": 54,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_finalized_block": head_block,
        "active_subnets_audited": len(nids),
        "owner_cut_autolock_and_weights_summary": {
            "autolock_enabled_count": len(autolock_on),
            "autolock_enabled_netuids": [r["netuid"] for r in autolock_on],
            "autolock_disabled_count": len(nids) - len(autolock_on),
            "owners_with_any_active_lock_on_own_subnet": len(has_lock),
            "owners_with_perpetual_lock_on_own_subnet": len(has_perp),
            "custom_emission_weights_count": len(custom_ew),
            "owner_cut_below_18pct_count": len(owner_cut_lt_18),
            "owner_cut_zero_count": len(owner_cut_zero),
            "owner_cut_zero_netuids": [r["netuid"] for r in owner_cut_zero],
        },
        "owner_cut_retention_summary": {
            "subnets_with_accrued_cut_gt_1_alpha": len(with_accrued),
            "total_accrued_owner_cut_spot_tao": round(total_accrued_spot_tao, 2),
            "total_owner_current_staked_spot_tao": round(total_retained_spot_tao, 2),
            "total_owner_retained_capped_spot_tao": round(total_retained_capped_tao, 2),
            "weighted_retention_uncapped_pct": round(total_retained_spot_tao / max(total_accrued_spot_tao, 1e-9) * 100.0, 2),
            "weighted_retention_capped_pct": round(total_retained_capped_tao / max(total_accrued_spot_tao, 1e-9) * 100.0, 2),
            "median_owner_retention_pct": med_retention,
            "owners_retaining_lt_10pct_count": len(ret_lt_10),
            "owners_retaining_lt_1pct_count": len(ret_lt_1),
            "owners_holding_effectively_zero_alpha_count": len(ret_zero),
            "owners_retaining_ge_50pct_count": len(ret_ge_50),
        },
        "serial_founder_graph": {
            "unique_owner_coldkeys": len(ck_to_nids),
            "multi_subnet_owner_coldkeys_count": len(multi_ck_founders),
            "multi_subnet_owner_coldkeys": multi_ck_founders,
            "shared_owner_hotkeys_count": len(shared_ohks),
            "shared_owner_hotkeys": shared_ohks,
        },
        "collateral_leases_and_pending_basket": {
            "coldkey_miner_collateral_entries": col_entries,
            "coldkey_miner_collateral_subnets_count": len(col_by_nid),
            "coldkey_miner_collateral_total_spot_tao": round(sum(col_tao_by_nid.values()), 2),
            "top_collateral_subnets_tao": sorted(
                [{"netuid": k, "name": sn_names.get(k, f"SN{k}"), "collateral_tao": round(v, 2)} for k, v in col_tao_by_nid.items()],
                key=lambda x: x["collateral_tao"],
                reverse=True,
            )[:10],
            "perpetual_decaying_locks_chainwide": perpetual_locks,
            "active_subnet_leases": len(lease_keys),
            "pending_basket_deposits_entries": len(pbd_kv),
            "pending_basket_deposits_unique_hotkeys": len(pbd_hks),
            "pending_basket_deposits_total_spot_tao": round(pbd_total_tao, 2),
        },
        "top20_subnets_by_emission": subnet_rows[:20],
        "all_131_subnets": subnet_rows,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    al = result["owner_cut_autolock_and_weights_summary"]
    rt = result["owner_cut_retention_summary"]
    sf = result["serial_founder_graph"]
    cl = result["collateral_leases_and_pending_basket"]

    print(f"\n=== AUDIT #54 SUMMARY (block {head_block}, {elapsed}s) ===")
    print(f"OwnerCutAutoLockEnabled: {al['autolock_enabled_count']}/{len(nids)} ON (netuids: {al['autolock_enabled_netuids']}); active locks on own subnet: {al['owners_with_any_active_lock_on_own_subnet']}; perpetual: {al['owners_with_perpetual_lock_on_own_subnet']}")
    print(f"SubnetEmissionWeights: {al['custom_emission_weights_count']} custom; {al['owner_cut_below_18pct_count']} below 18%; {al['owner_cut_zero_count']} at 0% ({al['owner_cut_zero_netuids']})")
    print(f"OwnerCut Retention ({rt['subnets_with_accrued_cut_gt_1_alpha']} subnets): Accrued={rt['total_accrued_owner_cut_spot_tao']:,.1f} TAO spot | Held={rt['total_owner_current_staked_spot_tao']:,.1f} TAO ({rt['weighted_retention_uncapped_pct']}%; capped={rt['weighted_retention_capped_pct']}%) | Median={rt['median_owner_retention_pct']}%")
    print(f"  <10% retained: {rt['owners_retaining_lt_10pct_count']} | <1% retained: {rt['owners_retaining_lt_1pct_count']} | ~0 Alpha held: {rt['owners_holding_effectively_zero_alpha_count']} | >=50% retained: {rt['owners_retaining_ge_50pct_count']}")
    print(f"Serial Founders: {sf['unique_owner_coldkeys']} unique coldkeys for {len(nids)} subnets; {sf['multi_subnet_owner_coldkeys_count']} multi-subnet coldkeys; {sf['shared_owner_hotkeys_count']} shared owner hotkeys")
    for m in multi_ck_founders[:8]:
        print(f"  Multi-SN owner: {m['owner_coldkey'][:14]}.. ({m['owner_name'] or 'unnamed'}) owns {m['subnet_count']} subnets {m['netuids']} ({m['combined_tao_day']} TAO/d)")
    print(f"MinerCollateral: {cl['coldkey_miner_collateral_entries']} entries across {cl['coldkey_miner_collateral_subnets_count']} subnets = {cl['coldkey_miner_collateral_total_spot_tao']:,.2f} TAO | Perpetual locks chainwide: {cl['perpetual_decaying_locks_chainwide']} | Leases: {cl['active_subnet_leases']}")
    print(f"PendingBasketDeposits: {cl['pending_basket_deposits_entries']} entries across {cl['pending_basket_deposits_unique_hotkeys']} hotkeys = {cl['pending_basket_deposits_total_spot_tao']:,.2f} TAO spot")
    print("\nTOP-15 SUBNETS BY EMISSION (OWNER SKIN-IN-THE-GAME):")
    for r in subnet_rows[:15]:
        print(
            f"  SN{r['netuid']:>3} {r['name'][:13]:13} ({r['tao_day']:>5.1f} TAO/d) "
            f"AutoLock={str(r['owner_cut_autolock_enabled']):5} OwnCut={r['emission_weights_pct']['owner']:>4.1f}% "
            f"Accrued={r['accrued_owner_cut_spot_tao']:>8,.1f} TAO Held={r['owner_current_staked_spot_tao']:>8,.1f} TAO "
            f"Ret={str(r['owner_retention_of_accrued_cut_pct'])+'%':>8} Lock={str(r['has_active_lock_on_own_subnet']):5}"
        )


if __name__ == "__main__":
    main()
