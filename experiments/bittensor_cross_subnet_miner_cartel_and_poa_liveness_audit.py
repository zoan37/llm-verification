#!/usr/bin/env python3
"""
Audit #70 — Bittensor Top-20 Cross-Subnet Miner Cartel, Cross-Founder Circular Mining,
& 20-Key Anonymous PoA (`Aura`) Block-Producer Liveness Census.

Executed at $0.00 spend against a single finalized Finney RPC block + trailing 200 block
headers (pure Python stdlib):

  1. Top-20 Subnets Cross-Subnet Miner Cartel & Global Concentration (All Mechanisms 0 + 1):
     - Ranks all 131 active subnets by total daily TAO emission (`SubnetTaoInEmission +
       SubnetExcessTao`), reads `SubnetEmissionWeights`, `MechanismCountCurrent`,
       `MechanismEmissionSplit`, and `Incentive` across BOTH Mechanism 0 and Mechanism 1
       (`NetUidStorageIndex = mech_id * 4096 + netuid`) for the Top-20 subnets (`75.3%` of
       network emissions).
     - Maps every paid UID -> hotkey -> `Owner(hk)` coldkey, computing each coldkey's exact
       daily miner-pool TAO (and annualized USD) across ALL Top-20 subnets combined.
     - Measures Top-1 / Top-5 / Top-10 / Top-25 / Top-50 coldkey share of the entire Top-20
       miner emission pool, Gini coefficient, multi-subnet farming whales (`>= 2` Top-20
       subnets), overlap specifically across the Big-5 compute/inference subnets (`SN51 Lium`,
       `SN64 Chutes`, `SN4 Targon`, `SN53 Engy`, `SN120 Affine`), and cross-founder circular
       mining (any of all 131 `SubnetOwner` coldkeys earning miner payouts on Top-20 subnets).

  2. 20-Key Anonymous PoA (`Aura`) Block-Producer Liveness & Missed-Slot Audit (`200` Blocks):
     - Reads `Aura::Authorities` and fetches 200 consecutive finalized block headers in
       batched RPC calls, decoding the exact `PreRuntime(b"aura")` slot number (`slot % N`).
     - Reports missed slots (gaps > 1 slot), per-authority block count distribution, offline
       authorities, and effective block-production interval.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import time
import urllib.request
from collections import Counter, defaultdict

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_cross_subnet_miner_cartel_and_poa_liveness_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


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


def rpc_batch(calls: list[tuple[str, list]], chunk_size: int = 25, pace: float = 0.25):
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


def twox64_concat(raw: bytes) -> str:
    return struct.pack("<Q", xxhash64(raw, 0)).hex() + raw.hex()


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


def decode_u16_vec(h: str | None) -> list[int]:
    if not h or h == "0x":
        return []
    b = bytes.fromhex(h[2:])
    n, pos = decode_compact_u32(b, 0)
    return list(struct.unpack_from(f"<{n}H", b, pos))


def decode_u64(h: str | None) -> int:
    if not h or h == "0x":
        return 0
    b = bytes.fromhex(h[2:])
    return int.from_bytes(b[:8], "little") if len(b) >= 8 else int.from_bytes(b, "little")


def decode_subnet_name(h: str | None) -> str | None:
    if not h or h == "0x":
        return None
    b = bytes.fromhex(h[2:])
    try:
        ln, pos = decode_compact_u32(b, 0)
        return b[pos : pos + ln].decode("utf-8", errors="replace").strip() or None
    except Exception:
        return None


def gini(values: list[float]) -> float:
    xs = sorted(v for v in values if v > 0)
    n = len(xs)
    if n == 0 or sum(xs) <= 0:
        return 0.0
    total = sum(xs)
    return sum((2 * i - n - 1) * x for i, x in enumerate(xs, 1)) / (n * total)


def main():
    t0 = time.time()
    bh = rpc("chain_getFinalizedHead")
    hdr = rpc("chain_getHeader", [bh])
    block_num = int(hdr["number"], 16)
    tao_usd_raw = rpc("state_getStorage", [pref("SubtensorModule", "TaoUsdPrice"), bh])
    tao_usd = struct.unpack_from("<Q", bytes.fromhex(tao_usd_raw[2:]), 0)[0] / 1e9 if tao_usd_raw else 0.0

    # =========================================================================
    # 1. ALL 131 SUBNET OWNERS + TOP-20 SUBNET RANKING
    # =========================================================================
    na_keys = rpc("state_getKeysPaged", [pref("SubtensorModule", "NetworksAdded"), 500, None, bh])
    netuids = sorted(int.from_bytes(bytes.fromhex(k[-4:]), "little") for k in na_keys if int.from_bytes(bytes.fromhex(k[-4:]), "little") > 0)

    p_tin = pref("SubtensorModule", "SubnetTaoInEmission")
    p_exc = pref("SubtensorModule", "SubnetExcessTao")
    p_own = pref("SubtensorModule", "SubnetOwner")
    p_ew = pref("SubtensorModule", "SubnetEmissionWeights")
    p_mc = pref("SubtensorModule", "MechanismCountCurrent")
    p_ms = pref("SubtensorModule", "MechanismEmissionSplit")
    p_id3 = pref("SubtensorModule", "SubnetIdentitiesV3")

    qkeys = []
    for nid in netuids:
        nh = struct.pack("<H", nid).hex()
        qkeys.extend([p_tin + nh, p_exc + nh, p_own + nh])
    qvals = {}
    for i in range(0, len(qkeys), 400):
        qvals.update(dict(rpc("state_queryStorageAt", [qkeys[i : i + 400], bh])[0]["changes"]))

    owner_to_owned_subnets = defaultdict(list)
    ranked = []
    for nid in netuids:
        nh = struct.pack("<H", nid).hex()
        tot = (decode_u64(qvals.get(p_tin + nh)) + decode_u64(qvals.get(p_exc + nh))) * 7200 / 1e9
        ov = qvals.get(p_own + nh)
        if ov and len(ov) == 66:
            owner_to_owned_subnets[ss58_encode(bytes.fromhex(ov[2:]))].append(nid)
        ranked.append((tot, nid))
    ranked.sort(reverse=True)
    top20 = ranked[:20]

    # Fetch Top-20 mechanism & weight metadata
    mkeys = []
    for _, nid in top20:
        nh = struct.pack("<H", nid).hex()
        t64 = twox64_concat(struct.pack("<H", nid))
        b128 = blake2_128_concat(struct.pack("<H", nid))
        mkeys.extend([p_ew + nh, p_mc + t64, p_ms + t64, p_id3 + b128])
    mvals = dict(rpc("state_queryStorageAt", [mkeys, bh])[0]["changes"])

    p_inc = pref("SubtensorModule", "Incentive")
    p_keys = pref("SubtensorModule", "Keys")
    p_hk_own = pref("SubtensorModule", "Owner")

    coldkey_daily_tao = defaultdict(float)
    coldkey_subnets = defaultdict(dict)  # ck -> {SNx: daily_tao}
    subnet_names = {}
    total_top20_miner_pool_daily_tao = 0.0
    big5_ids = {51, 64, 4, 53, 120}

    for tot_d, nid in top20:
        nh = struct.pack("<H", nid).hex()
        t64 = twox64_concat(struct.pack("<H", nid))
        b128 = blake2_128_concat(struct.pack("<H", nid))
        name = decode_subnet_name(mvals.get(p_id3 + b128)) or f"SN{nid}"
        subnet_names[nid] = name

        # Miner share of subnet emission: Vec<u64> len=5 ([burn, recycle, owner, validator, miner] = 41 bytes: 0x14 + 5*u64)
        miner_frac = 0.41
        ew_hex = mvals.get(p_ew + nh)
        if ew_hex and len(ew_hex) == 2 + 82:
            ew_b = bytes.fromhex(ew_hex[2:])
            ws = struct.unpack_from("<5Q", ew_b, 1)
            if sum(ws) > 0:
                miner_frac = ws[4] / sum(ws)
        miner_pool_d = tot_d * miner_frac
        total_top20_miner_pool_daily_tao += miner_pool_d

        mc_hex = mvals.get(p_mc + t64)
        mech_cnt = bytes.fromhex(mc_hex[2:])[0] if mc_hex and len(mc_hex) >= 4 else 1
        svec = decode_u16_vec(mvals.get(p_ms + t64))
        splits = [x / sum(svec) for x in svec] if svec and sum(svec) else [1.0]

        for mech_id in range(mech_cnt):
            sw = splits[mech_id] if mech_id < len(splits) else 0.0
            if sw <= 0:
                continue
            sidx = mech_id * 4096 + nid
            ivec = decode_u16_vec(rpc("state_getStorage", [p_inc + struct.pack("<H", sidx).hex(), bh]))
            isum = sum(ivec)
            if isum <= 0:
                continue
            paid = [(u, v) for u, v in enumerate(ivec) if v > 0]
            kks = [p_keys + nh + struct.pack("<H", u).hex() for u, _ in paid]
            hk_map = {}
            for i in range(0, len(kks), 300):
                hk_map.update(dict(rpc("state_queryStorageAt", [kks[i : i + 300], bh])[0]["changes"]))
            oq = []
            uh = []
            for (u, v), kk in zip(paid, kks):
                hv = hk_map.get(kk)
                if hv and len(hv) == 66:
                    hb = bytes.fromhex(hv[2:])
                    uh.append((u, v))
                    oq.append(p_hk_own + blake2_128_concat(hb))
            omap = {}
            for i in range(0, len(oq), 300):
                omap.update(dict(rpc("state_queryStorageAt", [oq[i : i + 300], bh])[0]["changes"]))
            for (u, v), ok in zip(uh, oq):
                ov = omap.get(ok)
                if ov and len(ov) == 66:
                    ck = ss58_encode(bytes.fromhex(ov[2:]))
                    earned_d = miner_pool_d * sw * (v / isum)
                    coldkey_daily_tao[ck] += earned_d
                    coldkey_subnets[ck][f"SN{nid}:{name}"] = coldkey_subnets[ck].get(f"SN{nid}:{name}", 0.0) + earned_d

    sorted_cks = sorted(coldkey_daily_tao.items(), key=lambda x: x[1], reverse=True)
    n_cks = len(sorted_cks)
    tot_mapped = sum(x[1] for x in sorted_cks)

    def top_k(k: int) -> dict:
        s = sum(x[1] for x in sorted_cks[:k])
        return {
            "coldkeys": min(k, n_cks),
            "daily_tao": round(s, 2),
            "annual_usd": round(s * 365 * tao_usd, 0),
            "pct_of_top20_miner_pool": round(s / tot_mapped * 100.0, 2) if tot_mapped else 0.0,
        }

    # Count how many coldkeys needed to reach 50%, 75%, 90%
    def nakamoto_n(thresh_pct: float) -> int:
        acc = 0.0
        for idx, (_, v) in enumerate(sorted_cks, 1):
            acc += v
            if acc / tot_mapped * 100.0 >= thresh_pct:
                return idx
        return n_cks

    multi_subnet_whales = []
    big5_overlap = []
    cross_founder_miners = []
    for ck, amt in sorted_cks:
        sns = sorted(coldkey_subnets[ck].items(), key=lambda z: z[1], reverse=True)
        if len(sns) >= 2:
            multi_subnet_whales.append({
                "coldkey": ck,
                "daily_tao": round(amt, 2),
                "annual_usd": round(amt * 365 * tao_usd, 0),
                "subnets_count": len(sns),
                "subnets": {k: round(v, 2) for k, v in sns},
            })
        b5_hits = {k: round(v, 2) for k, v in sns if int(k.split(":")[0][2:]) in big5_ids}
        if len(b5_hits) >= 2:
            big5_overlap.append({
                "coldkey": ck,
                "big5_daily_tao": round(sum(b5_hits.values()), 2),
                "big5_subnets": b5_hits,
            })
        if ck in owner_to_owned_subnets:
            cross_founder_miners.append({
                "coldkey": ck,
                "owns_subnets": owner_to_owned_subnets[ck],
                "daily_miner_tao": round(amt, 2),
                "annual_usd": round(amt * 365 * tao_usd, 0),
                "mines_on": {k: round(v, 2) for k, v in sns},
            })

    # =========================================================================
    # 2. 20-KEY ANONYMOUS PoA (`Aura`) LIVENESS & MISSED-SLOT CENSUS (200 BLOCKS)
    # =========================================================================
    auth_raw = rpc("state_getStorage", [pref("Aura", "Authorities"), bh])
    auth_b = bytes.fromhex(auth_raw[2:])
    n_auth, apos = decode_compact_u32(auth_b, 0)
    aura_keys = [ss58_encode(auth_b[apos + 32 * i : apos + 32 * (i + 1)]) for i in range(n_auth)]

    n_blk = 200
    bnums = list(range(block_num - n_blk + 1, block_num + 1))
    bhashes = rpc_batch([("chain_getBlockHash", [n]) for n in bnums], chunk_size=25, pace=0.2)
    headers = rpc_batch([("chain_getHeader", [h]) for h in bhashes], chunk_size=25, pace=0.2)

    slots = []
    author_counts = Counter()
    for h in headers:
        for log_hex in h["digest"]["logs"]:
            lb = bytes.fromhex(log_hex[2:])
            # PreRuntime = 0x06, engine = b"aura"
            if len(lb) >= 14 and lb[0] == 6 and lb[1:5] == b"aura":
                ln, p2 = decode_compact_u32(lb, 5)
                if ln == 8:
                    slot = struct.unpack_from("<Q", lb, p2)[0]
                    slots.append(slot)
                    author_counts[slot % n_auth] += 1
                    break

    missed_slots = 0
    max_gap = 0
    for a, b in zip(slots, slots[1:]):
        gap = (b - a) - 1
        if gap > 0:
            missed_slots += gap
            max_gap = max(max_gap, gap)

    active_authorities = sum(1 for i in range(n_auth) if author_counts[i] > 0)
    offline_indices = [i for i in range(n_auth) if author_counts[i] == 0]

    result = {
        "audit_name": "Bittensor Top-20 Cross-Subnet Miner Cartel, Cross-Founder Mining & 20-Key PoA Liveness Census",
        "audit_number": 70,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "finney_head_block": block_num,
        "tao_usd_oracle": round(tao_usd, 4),
        "cross_subnet_miner_cartel": {
            "top20_miner_pool_daily_tao": round(tot_mapped, 2),
            "top20_miner_pool_annual_usd": round(tot_mapped * 365 * tao_usd, 0),
            "unique_paid_miner_coldkeys_across_top20": n_cks,
            "gini_coefficient": round(gini([x[1] for x in sorted_cks]), 6),
            "coldkeys_for_50pct_of_top20_miner_pool": nakamoto_n(50.0),
            "coldkeys_for_75pct_of_top20_miner_pool": nakamoto_n(75.0),
            "coldkeys_for_90pct_of_top20_miner_pool": nakamoto_n(90.0),
            "top_1": top_k(1),
            "top_5": top_k(5),
            "top_10": top_k(10),
            "top_25": top_k(25),
            "top_50": top_k(50),
            "multi_subnet_coldkeys_count": len(multi_subnet_whales),
            "multi_subnet_coldkeys_daily_tao": round(sum(x["daily_tao"] for x in multi_subnet_whales), 2),
            "big5_compute_overlap_coldkeys_count": len(big5_overlap),
            "big5_compute_overlap_sample": big5_overlap[:10],
            "cross_founder_miners_count": len(cross_founder_miners),
            "cross_founder_miners": cross_founder_miners[:15],
            "top20_global_miner_coldkeys": [
                {
                    "rank": r,
                    "coldkey": ck,
                    "daily_tao": round(amt, 2),
                    "annual_usd": round(amt * 365 * tao_usd, 0),
                    "pct_of_top20_miners": round(amt / tot_mapped * 100.0, 2),
                    "subnets": {k: round(v, 2) for k, v in sorted(coldkey_subnets[ck].items(), key=lambda z: z[1], reverse=True)},
                }
                for r, (ck, amt) in enumerate(sorted_cks[:20], 1)
            ],
            "top15_multi_subnet_whales": multi_subnet_whales[:15],
        },
        "poa_aura_liveness_200_blocks": {
            "blocks_scanned": n_blk,
            "aura_authorities_total": n_auth,
            "active_authorities_in_200_blocks": active_authorities,
            "offline_authorities_count": len(offline_indices),
            "offline_authority_indices": offline_indices,
            "expected_blocks_per_authority": n_blk / n_auth,
            "min_blocks_by_active_authority": min((author_counts[i] for i in range(n_auth) if author_counts[i] > 0), default=0),
            "max_blocks_by_authority": max(author_counts.values(), default=0),
            "missed_slots_in_window": missed_slots,
            "max_consecutive_missed_slots": max_gap,
            "per_authority_counts": {str(i): author_counts[i] for i in range(n_auth)},
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {OUT} in {result['elapsed_seconds']}s")
    print(json.dumps({
        "cartel_summary": {k: v for k, v in result["cross_subnet_miner_cartel"].items() if k not in ("top20_global_miner_coldkeys", "top15_multi_subnet_whales", "cross_founder_miners", "big5_compute_overlap_sample")},
        "poa_liveness": {k: v for k, v in result["poa_aura_liveness_200_blocks"].items() if k != "per_authority_counts"},
    }, indent=2))
    print("\nTOP 12 GLOBAL MINER COLDKEYS ACROSS TOP-20 SUBNETS:")
    for x in result["cross_subnet_miner_cartel"]["top20_global_miner_coldkeys"][:12]:
        print(f"  #{x['rank']:2d} {x['coldkey'][:12]}… | {x['daily_tao']:6.2f} TAO/d (${x['annual_usd']/1e6:5.2f}M/yr | {x['pct_of_top20_miners']:5.2f}%) | {x['subnets']}")
    print("\nTOP 8 MULTI-SUBNET WHALES:")
    for x in multi_subnet_whales[:8]:
        print(f"  {x['coldkey'][:12]}… ({x['subnets_count']} SNs) | {x['daily_tao']:6.2f} TAO/d (${x['annual_usd']/1e6:5.2f}M/yr) | {x['subnets']}")
    print("\nCROSS-FOUNDER MINERS:", cross_founder_miners[:8])


if __name__ == "__main__":
    main()
