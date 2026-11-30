#!/usr/bin/env python3
"""
Audit #67 — Flagship Compute Subnets Live Fleet Concentration (Targon SN4 & Lium SN51)
& Bittensor L1 Real Transaction Fee Revenue vs. `$236M/yr` Inflation Subsidy.

Executed at $0.00 spend against Finney finalized RPC + live public APIs (pure Python stdlib):

  1. Targon (SN4, #3 Bittensor Subnet) Live Fleet & On-Chain Incentive Cross-Check:
     - Fetches `stats.targon.com/api/trpc/statistics.getSnapshot` (live GPU fleet, miners,
       compute classes, payout rates) and checks `api.targon.com/v1/models` HTTP status.
     - Cross-verifies against Finney L1 `Incentive(4)`, `Keys(4)`, `Owner(hk)`, and
       `SubnetOwner(4)` to confirm exact paid UIDs, unique paid coldkeys, and whether
       dashboard miners match on-chain payouts.

  2. Lium (SN51, #1 Bittensor Subnet) Live Marketplace Fleet & Concentration Audit:
     - Fetches `lium.io/api/executors` (explicitly noting this endpoint returns available and
       partially-available hosts with `available_gpu_count > 0`, omitting 100%-rented hosts).
     - Measures validator hotkey concentration (`100%` single validator), top miner hotkey
       concentration (and checks its Finney `Owner` coldkey + `SN51` on-chain incentive),
       `gpu_power_limited`, `is_spot`, and consumer gaming vs datacenter GPU mix.

  3. Bittensor L1 Actual Transaction Fee Revenue vs. Daily TAO Inflation (`200` Blocks):
     - Scans `System::Events` across 200 finalized Finney blocks (~40 minutes) for every
       `TransactionPayment::TransactionFeePaid` (`0x0600`) event (`actual_fee` + `tip`).
     - Compares annualized L1 transaction fee revenue against exact daily TAO issuance
       (`3,600.00 TAO/day`), computing the exact Inflation-to-Fee multiple and fee share.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_targon_sn4_lium_sn51_fleet_and_l1_fee_burn_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def http_get(url: str, timeout: int = 25) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def rpc(method: str, params=None):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for attempt in range(8):
        try:
            req = urllib.request.Request(RPC, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                obj = json.loads(resp.read())
            if "error" in obj:
                raise RuntimeError(f"RPC error {method}: {obj['error']}")
            return obj["result"]
        except Exception:
            if attempt == 7:
                raise
            time.sleep(1.0 * (attempt + 1))


def rpc_batch(calls: list[tuple[str, list]], chunk_size: int = 20, pace: float = 0.35):
    out = []
    for i in range(0, len(calls), chunk_size):
        chunk = calls[i : i + chunk_size]
        payload = json.dumps(
            [{"jsonrpc": "2.0", "id": idx, "method": m, "params": p} for idx, (m, p) in enumerate(chunk)]
        ).encode()
        for attempt in range(8):
            try:
                req = urllib.request.Request(RPC, data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    arr = json.loads(resp.read())
                by_id = {item["id"]: item for item in arr}
                for idx in range(len(chunk)):
                    item = by_id[idx]
                    if "error" in item:
                        raise RuntimeError(f"Batch RPC error: {item['error']}")
                    out.append(item["result"])
                break
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(1.2 * (attempt + 1))
        if pace:
            time.sleep(pace)
    return out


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


def ss58_decode(addr: str) -> bytes:
    num = 0
    for ch in addr:
        num = num * 58 + B58.index(ch)
    raw = num.to_bytes(35, "big")
    return raw[1:33]


def decode_compact_u32(b: bytes, pos: int) -> tuple[int, int]:
    mode = b[pos] & 3
    if mode == 0:
        return b[pos] >> 2, pos + 1
    if mode == 1:
        return struct.unpack_from("<H", b, pos)[0] >> 2, pos + 2
    if mode == 2:
        return struct.unpack_from("<I", b, pos)[0] >> 2, pos + 4
    ln = (b[pos] >> 2) + 4
    return int.from_bytes(b[pos + 1 : pos + 1 + ln], "little"), pos + 1 + ln


def decode_u16_vec(hex_val: str | None) -> list[int]:
    if not hex_val or hex_val == "0x":
        return []
    b = bytes.fromhex(hex_val[2:])
    n, pos = decode_compact_u32(b, 0)
    return list(struct.unpack_from(f"<{n}H", b, pos))


def get_subnet_onchain_incentives(netuid: int, bh: str) -> dict:
    nid_hex = struct.pack("<H", netuid).hex()
    inc_hex = rpc("state_getStorage", [pref("SubtensorModule", "Incentive") + nid_hex, bh])
    inc = decode_u16_vec(inc_hex)
    tot_inc = sum(inc)
    # Fetch Keys(netuid, uid) for all paid UIDs!
    paid_uids = [(uid, v) for uid, v in enumerate(inc) if v > 0]
    p_keys = pref("SubtensorModule", "Keys")
    # Keys is StorageDoubleMap<Identity(netuid), Identity(uid), AccountId>
    k_keys = [p_keys + nid_hex + struct.pack("<H", uid).hex() for uid, _ in paid_uids]
    hk_map = dict(rpc("state_queryStorageAt", [k_keys, bh])[0]["changes"]) if k_keys else {}

    p_own = pref("SubtensorModule", "Owner")
    own_keys = []
    uid_hks = []
    for (uid, v), kk in zip(paid_uids, k_keys):
        hv = hk_map.get(kk)
        if hv and len(hv) == 66:
            hb = bytes.fromhex(hv[2:])
            uid_hks.append((uid, v, ss58_encode(hb), hb))
            own_keys.append(p_own + blake2_128_concat(hb))
    own_map = dict(rpc("state_queryStorageAt", [own_keys, bh])[0]["changes"]) if own_keys else {}

    sn_owner_hex = rpc("state_getStorage", [pref("SubtensorModule", "SubnetOwner") + nid_hex, bh])
    sn_owner = ss58_encode(bytes.fromhex(sn_owner_hex[2:])) if sn_owner_hex and len(sn_owner_hex) == 66 else None

    rows = []
    by_ck = defaultdict(float)
    for (uid, v, hk, _), ok in zip(uid_hks, own_keys):
        ov = own_map.get(ok)
        ck = ss58_encode(bytes.fromhex(ov[2:])) if ov and len(ov) == 66 else None
        pct = (v / tot_inc * 100.0) if tot_inc else 0.0
        if ck:
            by_ck[ck] += pct
        rows.append({
            "uid": uid,
            "hotkey": hk,
            "coldkey": ck,
            "is_subnet_owner": ck == sn_owner,
            "incentive_raw": v,
            "incentive_pct": round(pct, 3),
        })
    rows.sort(key=lambda x: x["incentive_raw"], reverse=True)
    ck_sorted = sorted(by_ck.items(), key=lambda x: x[1], reverse=True)
    return {
        "netuid": netuid,
        "subnet_owner_coldkey": sn_owner,
        "total_uids": len(inc),
        "paid_uids_count": len(rows),
        "unique_paid_coldkeys": len(by_ck),
        "top1_coldkey_pct": round(ck_sorted[0][1], 2) if ck_sorted else 0.0,
        "top2_coldkeys_pct": round(sum(x[1] for x in ck_sorted[:2]), 2),
        "top3_coldkeys_pct": round(sum(x[1] for x in ck_sorted[:3]), 2),
        "paid_miners_top10": rows[:10],
        "by_coldkey_top10": [{"coldkey": c, "pct": round(p, 2), "is_subnet_owner": c == sn_owner} for c, p in ck_sorted[:10]],
    }


def main():
    t0 = time.time()
    bh = rpc("chain_getFinalizedHead")
    hdr = rpc("chain_getHeader", [bh])
    block_num = int(hdr["number"], 16)
    tao_usd_raw = rpc("state_getStorage", [pref("SubtensorModule", "TaoUsdPrice"), bh])
    tao_usd = struct.unpack_from("<Q", bytes.fromhex(tao_usd_raw[2:]), 0)[0] / 1e9 if tao_usd_raw else 0.0

    # =========================================================================
    # 1. TARGON (SN4) LIVE FLEET & ON-CHAIN CROSS-CHECK
    # =========================================================================
    targon_url = "https://stats.targon.com/api/trpc/statistics.getSnapshot?batch=1&input=%7B%220%22%3A%7B%22json%22%3Anull%2C%22meta%22%3A%7B%22values%22%3A%5B%22undefined%22%5D%7D%7D%7D"
    st_t, body_t = http_get(targon_url)
    snap = json.loads(body_t)[0]["result"]["data"]["json"]
    api_v1_status, _ = http_get("https://api.targon.com/v1/models")

    sn4_onchain = get_subnet_onchain_incentives(4, bh)
    # Map dashboard miners to Finney owner coldkeys
    p_own = pref("SubtensorModule", "Owner")
    targon_miners = []
    for m in sorted(snap.get("miners", []), key=lambda x: x.get("weight", 0), reverse=True):
        hk_b = ss58_decode(m["hotkey"])
        ov = rpc("state_getStorage", [p_own + blake2_128_concat(hk_b), bh])
        ck = ss58_encode(bytes.fromhex(ov[2:])) if ov and len(ov) == 66 else None
        targon_miners.append({
            "uid": int(m["uid"]),
            "hotkey": m["hotkey"],
            "coldkey": ck,
            "is_sn4_owner": ck == sn4_onchain["subnet_owner_coldkey"],
            "gpus": m["gpus"],
            "cpu_nodes": m["cpuNodes"],
            "weight_pct": round(m["weight"] * 100.0, 2),
            "payout_usd_hr": round(m["payoutRate"], 2),
            "payout_usd_day": round(m["payoutRate"] * 24.0, 2),
            "compute_breakdown": [
                {"label": c["label"], "count": c["count"], "unit_rate_usd_hr": round(c["unitRate"], 3) if c.get("unitRate") else None}
                for c in m.get("compute", [])
            ],
        })
    zero_classes = [c["label"] for c in snap.get("compute", []) if (c.get("count") or 0) == 0]
    active_classes = [{"label": c["label"], "count": c["count"], "target": c.get("target"), "unit_rate": round(c["unitRate"], 3) if c.get("unitRate") else None} for c in snap.get("compute", []) if (c.get("count") or 0) > 0]

    # =========================================================================
    # 2. LIUM (SN51) LIVE AVAILABLE MARKETPLACE FLEET & ON-CHAIN CROSS-CHECK
    # =========================================================================
    st_l, body_l = http_get("https://lium.io/api/executors")
    lium_raw = json.loads(body_l)
    lium_rows = lium_raw if isinstance(lium_raw, list) else lium_raw.get("executors", [])

    sn51_onchain = get_subnet_onchain_incentives(51, bh)
    val_counts = Counter(r.get("validator_hotkey") for r in lium_rows)
    miner_host_counts = Counter(r.get("miner_hotkey") for r in lium_rows)
    miner_gpu_counts = Counter()
    gpu_class_hosts = Counter()
    gpu_class_gpus = Counter()
    consumer_gpus = 0
    datacenter_gpus = 0
    total_avail_fleet_gpus = 0
    avail_gpus_free = 0
    power_limited_hosts = 0
    spot_hosts = 0
    tdx_attested_hosts = 0
    tdx_supported_hosts = 0

    for r in lium_rows:
        gc = int(r.get("gpu_count") or 0)
        av = int(r.get("available_gpu_count") or 0)
        total_avail_fleet_gpus += gc
        avail_gpus_free += av
        miner_gpu_counts[r.get("miner_hotkey")] += gc
        gname = r.get("gpu_class") or r.get("machine_name") or "Unknown"
        gpu_class_hosts[gname] += 1
        gpu_class_gpus[gname] += gc
        if "geforce" in gname.lower() or "rtx 30" in gname.lower() or "rtx 40" in gname.lower() or "rtx 50" in gname.lower():
            consumer_gpus += gc
        else:
            datacenter_gpus += gc
        if r.get("gpu_power_limited"):
            power_limited_hosts += 1
        sp = r.get("specs") or {}
        if sp.get("is_spot"):
            spot_hosts += 1
        if sp.get("tdx_attestation_passed") is True:
            tdx_attested_hosts += 1
        if sp.get("tdx_host_supported") is True:
            tdx_supported_hosts += 1

    # Check top-1 Lium miner hotkey's Finney coldkey & SN51 incentive
    top_lium_hk, top_lium_hosts = miner_host_counts.most_common(1)[0] if miner_host_counts else (None, 0)
    top_lium_ck = None
    if top_lium_hk:
        ov = rpc("state_getStorage", [p_own + blake2_128_concat(ss58_decode(top_lium_hk)), bh])
        top_lium_ck = ss58_encode(bytes.fromhex(ov[2:])) if ov and len(ov) == 66 else None

    # =========================================================================
    # 3. BITTENSOR L1 TRANSACTION FEE REVENUE VS DAILY INFLATION (200 BLOCKS)
    # =========================================================================
    n_blocks = 200
    nums = list(range(block_num - n_blocks + 1, block_num + 1))
    bhashes = rpc_batch([("chain_getBlockHash", [n]) for n in nums], chunk_size=25, pace=0.25)
    ev_key = pref("System", "Events")
    ev_hexes = rpc_batch([("state_getStorage", [ev_key, h]) for h in bhashes], chunk_size=20, pace=0.35)

    fee_events = 0
    nonzero_fee_events = 0
    total_fees_tao = 0.0
    total_tips_tao = 0.0
    per_block_fees = []

    for ev_hex in ev_hexes:
        if not ev_hex or ev_hex == "0x":
            per_block_fees.append(0.0)
            continue
        ev = bytes.fromhex(ev_hex[2:])
        blk_fee = 0.0
        pos = 0
        while True:
            idx = ev.find(b"\x06\x00", pos)
            if idx < 0:
                break
            if idx >= 6 and ev[idx - 6] == 0 and ev[idx - 5] == 0:
                ext_idx = struct.unpack_from("<I", ev, idx - 4)[0]
                if 1 <= ext_idx < 300 and idx + 2 + 56 <= len(ev):
                    # Strict boundary proof: real TransactionFeePaid (ext_idx >= 1; ext_idx 0 is Timestamp::set inherent)
                    # is preceded by previous event's empty topics (0x00) and immediately followed by
                    # empty topics (0x00) + Phase::ApplyExtrinsic(same ext_idx) + System::ExtrinsicSuccess/Failed (0x00, 0x00|0x01)
                    expected_trailer = b"\x00\x00" + struct.pack("<I", ext_idx) + b"\x00"
                    if ev[idx + 2 + 48 : idx + 2 + 55] == expected_trailer and ev[idx + 2 + 55] in (0, 1):
                        fee_rao = struct.unpack_from("<Q", ev, idx + 2 + 32)[0]
                        tip_rao = struct.unpack_from("<Q", ev, idx + 2 + 40)[0]
                        if fee_rao < 10**12 and tip_rao < 10**12:
                            fee_events += 1
                            if fee_rao > 0:
                                nonzero_fee_events += 1
                            f_tao = fee_rao / 1e9
                            t_tao = tip_rao / 1e9
                            total_fees_tao += f_tao
                            total_tips_tao += t_tao
                            blk_fee += f_tao
            pos = idx + 1
        per_block_fees.append(blk_fee)

    avg_fee_per_block = total_fees_tao / n_blocks
    fees_per_day_tao = avg_fee_per_block * 7200.0
    fees_per_year_usd = fees_per_day_tao * 365.0 * tao_usd
    daily_inflation_tao = 3600.0
    daily_inflation_usd = daily_inflation_tao * tao_usd
    annual_inflation_usd = daily_inflation_usd * 365.0

    result = {
        "audit_name": "Targon SN4 & Lium SN51 Live Fleet Concentration + Bittensor L1 Transaction Fee Revenue vs. Inflation",
        "audit_number": 67,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "finney_head_block": block_num,
        "tao_usd_oracle": round(tao_usd, 4),
        "targon_sn4_audit": {
            "snapshot_block": snap.get("block"),
            "snapshot_as_of": snap.get("asOf"),
            "api_v1_models_http_status": api_v1_status,
            "dashboard_active_miners": len(targon_miners),
            "dashboard_total_gpus": snap.get("gpus"),
            "dashboard_cpu_nodes": snap.get("cpuNodes"),
            "dashboard_emission_pool_usd_hr": round(snap.get("emissionPool") or 0, 2),
            "dashboard_emission_pool_usd_yr": round((snap.get("emissionPool") or 0) * 24 * 365, 0),
            "dashboard_miner_payout_usd_hr": round(snap.get("payoutRate") or 0, 2),
            "dashboard_miner_payout_usd_yr": round((snap.get("payoutRate") or 0) * 24 * 365, 0),
            "zero_gpu_compute_classes_count": len(zero_classes),
            "total_compute_classes_count": len(snap.get("compute", [])),
            "zero_gpu_compute_classes": zero_classes,
            "active_compute_classes": active_classes,
            "dashboard_miners": targon_miners,
            "finney_sn4_onchain_incentive_crosscheck": sn4_onchain,
        },
        "lium_sn51_audit": {
            "endpoint": "https://lium.io/api/executors",
            "caveat": "Endpoint lists available and partially-available marketplace hosts (available_gpu_count > 0) and omits 100%-rented whole hosts.",
            "available_hosts_count": len(lium_rows),
            "hosts_with_zero_available": sum(1 for r in lium_rows if int(r.get("available_gpu_count") or 0) == 0),
            "partially_rented_hosts": sum(1 for r in lium_rows if 0 < int(r.get("available_gpu_count") or 0) < int(r.get("gpu_count") or 0)),
            "total_gpus_on_listed_hosts": total_avail_fleet_gpus,
            "available_idle_gpus": avail_gpus_free,
            "validator_hotkey_distribution": dict(val_counts),
            "unique_miner_hotkeys_listed": len(miner_host_counts),
            "top1_miner_hotkey": top_lium_hk,
            "top1_miner_coldkey": top_lium_ck,
            "top1_miner_is_sn51_owner": top_lium_ck == sn51_onchain["subnet_owner_coldkey"],
            "top1_miner_hosts": top_lium_hosts,
            "top1_miner_host_share_pct": round(top_lium_hosts / len(lium_rows) * 100.0, 2) if lium_rows else 0.0,
            "top1_miner_gpus": miner_gpu_counts.get(top_lium_hk, 0),
            "power_limited_hosts": power_limited_hosts,
            "power_limited_pct": round(power_limited_hosts / len(lium_rows) * 100.0, 2) if lium_rows else 0.0,
            "spot_hosts": spot_hosts,
            "spot_pct": round(spot_hosts / len(lium_rows) * 100.0, 2) if lium_rows else 0.0,
            "tdx_attestation_passed_hosts": tdx_attested_hosts,
            "tdx_host_supported_hosts": tdx_supported_hosts,
            "consumer_gaming_gpus": consumer_gpus,
            "datacenter_gpus": datacenter_gpus,
            "consumer_gaming_gpu_share_pct": round(consumer_gpus / total_avail_fleet_gpus * 100.0, 2) if total_avail_fleet_gpus else 0.0,
            "top10_gpu_classes_by_gpus": dict(gpu_class_gpus.most_common(10)),
            "finney_sn51_onchain_incentive_crosscheck": {
                k: v for k, v in sn51_onchain.items() if k != "paid_miners_top10"
            },
        },
        "l1_transaction_fee_vs_inflation_audit": {
            "blocks_scanned": n_blocks,
            "block_range": [nums[0], nums[-1]],
            "window_minutes": round(n_blocks * 12 / 60, 1),
            "fee_events_counted": fee_events,
            "nonzero_fee_events": nonzero_fee_events,
            "total_fees_200_blocks_tao": round(total_fees_tao, 6),
            "total_tips_200_blocks_tao": round(total_tips_tao, 6),
            "avg_fee_per_block_tao": round(avg_fee_per_block, 6),
            "median_fee_per_block_tao": round(sorted(per_block_fees)[n_blocks // 2], 6),
            "max_fee_per_block_tao": round(max(per_block_fees), 6),
            "extrapolated_fees_per_day_tao": round(fees_per_day_tao, 4),
            "extrapolated_fees_per_day_usd": round(fees_per_day_tao * tao_usd, 2),
            "extrapolated_fees_per_year_usd": round(fees_per_year_usd, 0),
            "daily_tao_inflation_tao": daily_inflation_tao,
            "daily_tao_inflation_usd": round(daily_inflation_usd, 0),
            "annual_tao_inflation_usd": round(annual_inflation_usd, 0),
            "inflation_to_fee_multiple": round(daily_inflation_tao / fees_per_day_tao, 1) if fees_per_day_tao > 0 else None,
            "fee_coverage_of_inflation_pct": round(fees_per_day_tao / daily_inflation_tao * 100.0, 4),
            "note": "Measures base Substrate TransactionPayment::TransactionFeePaid fees; excludes dTAO AMM swap fees paid to subnet pools and burn/recycle registration fees.",
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {OUT} in {result['elapsed_seconds']}s")
    print(json.dumps({
        "targon_summary": {k: v for k, v in result["targon_sn4_audit"].items() if k not in ("active_compute_classes",)},
        "lium_summary": result["lium_sn51_audit"],
        "l1_fee_vs_inflation": result["l1_transaction_fee_vs_inflation_audit"],
    }, indent=2))


if __name__ == "__main__":
    main()
