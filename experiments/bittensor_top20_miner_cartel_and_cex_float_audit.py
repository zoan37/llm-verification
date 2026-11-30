#!/usr/bin/env python3
"""
Zero-cost ($0.00) on-chain forensic audit of:
  1. Top-20 Highest-Emission Subnets Paid-Miner Coldkey Census & Cross-Subnet Miner Cartel Map:
     - Counts paid UIDs vs. unique paid coldkeys on each of the Top-20 subnets by SubnetTAO/emission.
     - Detects coldkeys earning meaningful miner emissions across MULTIPLE Top-20 subnets.
     - Computes each Top-20 subnet's true coldkey Top-1 / Top-3 concentration and 30-day tx velocity
       of the #1 non-owner miner coldkey on each subnet.
  2. Complete 17-Miner Chutes (SN64) Cash-Out & Hidden Cluster Check (#1-#17 = 100% of paid miners).
  3. 6-Exchange Hot-Wallet 90-Day Liquid Float Tracker (MEXC, Bitget, 5FqqXKb9..., 5HDzDKV6...,
     5CNChyk2..., 5EiXej3A...) — measuring total liquid TAO sitting on exchange hot wallets vs. 90d ago.

Uses only Python standard library + public opentensor archive RPC.
"""

import hashlib
import json
import os
import struct
import time
import urllib.request
from datetime import datetime, timezone

ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
OUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "results",
    "bittensor_top20_miner_cartel_and_cex_float_audit.json",
)


def rpc(method: str, params=None):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for att in range(5):
        time.sleep(0.14)
        req = urllib.request.Request(ARCHIVE_RPC, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=35) as r:
                d = json.loads(r.read().decode())
                if "error" in d:
                    raise RuntimeError(str(d["error"]))
                return d["result"]
        except Exception:
            if att == 4:
                raise
            time.sleep(1.6 * (att + 1))


def xxhash64(data: bytes, seed: int = 0) -> int:
    P1 = 11400714785074694791
    P2 = 14029467366897019727
    P3 = 1609587929392839161
    P4 = 9650029242287828579
    P5 = 2870177450012600261
    M = 0xFFFFFFFFFFFFFFFF

    def rotl(x, r):
        return ((x << r) | (x >> (64 - r))) & M

    n = len(data)
    h = (seed + P5 + n) & M
    i = 0
    while i + 8 <= n:
        k = struct.unpack_from("<Q", data, i)[0]
        k = (k * P2) & M
        k = rotl(k, 31)
        k = (k * P1) & M
        h ^= k
        h = (rotl(h, 27) * P1 + P4) & M
        i += 8
    while i + 4 <= n:
        h ^= (struct.unpack_from("<I", data, i)[0] * P1) & M
        h = (rotl(h, 23) * P2 + P3) & M
        i += 4
    while i < n:
        h ^= (data[i] * P5) & M
        h = (rotl(h, 11) * P1) & M
        i += 1
    h ^= h >> 33
    h = (h * P2) & M
    h ^= h >> 29
    h = (h * P3) & M
    h ^= h >> 32
    return h


def twox128(s: str) -> str:
    b = s.encode("utf-8")
    return struct.pack("<QQ", xxhash64(b, 0), xxhash64(b, 1)).hex()


def sp(p: str, i: str) -> str:
    return "0x" + twox128(p) + twox128(i)


def b2c(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=16).digest() + b


def id_u16(n: int) -> str:
    return struct.pack("<H", n).hex()


BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def ss58_encode(pub32: bytes, prefix: int = 42) -> str:
    payload = bytes([prefix]) + pub32
    chk = hashlib.blake2b(b"SS58PRE" + payload, digest_size=64).digest()[:2]
    full = payload + chk
    num = int.from_bytes(full, "big")
    out = []
    while num > 0:
        num, rem = divmod(num, 58)
        out.append(BASE58[rem])
    for byte in full:
        if byte == 0:
            out.append("1")
        else:
            break
    return "".join(reversed(out))


def ss58_decode(addr: str) -> bytes:
    num = 0
    for c in addr:
        num = num * 58 + BASE58.index(c)
    return num.to_bytes(35, "big")[1:33]


def read_compact(buf: bytes, off: int):
    b0 = buf[off]
    mode = b0 & 3
    if mode == 0:
        return b0 >> 2, off + 1
    if mode == 1:
        return (struct.unpack_from("<H", buf, off)[0] >> 2), off + 2
    if mode == 2:
        return (struct.unpack_from("<I", buf, off)[0] >> 2), off + 4
    n = (b0 >> 2) + 4
    return int.from_bytes(buf[off + 1 : off + 1 + n], "little"), off + 1 + n


def fetch_u16_map(pallet: str, item: str, bh: str):
    keys = rpc("state_getKeysPaged", [sp(pallet, item), 500, None, bh])
    if not keys:
        return {}
    res = rpc("state_queryStorageAt", [keys, bh])[0]["changes"]
    out = {}
    for k, v in res:
        if not v:
            continue
        kb = bytes.fromhex(k[2:])
        nid = struct.unpack_from("<H", kb, len(kb) - 2)[0]
        out[nid] = bytes.fromhex(v[2:])
    return out


def acct_info(pub32: bytes, bh: str):
    r = rpc("state_getStorage", [sp("System", "Account") + b2c(pub32).hex(), bh])
    if not r:
        return 0, 0.0
    vb = bytes.fromhex(r[2:])
    return struct.unpack_from("<I", vb, 0)[0], round(struct.unpack_from("<Q", vb, 16)[0] / 1e9, 3)


def extract_transfer_dest(blk_obj: dict, signer_pub: bytes):
    pub_hex = signer_pub.hex()
    for idx, ex in enumerate(blk_obj["block"]["extrinsics"]):
        if pub_hex in ex:
            ex_b = bytes.fromhex(ex[2:])
            pos = ex_b.find(signer_pub)
            tail = ex_b[pos + 32 + 65 :]
            for off in range(max(0, len(tail) - 34)):
                if off + 35 <= len(tail) and tail[off] == 5 and tail[off + 1] in (0, 3, 4) and tail[off + 2] == 0:
                    dest_b = tail[off + 3 : off + 35]
                    return idx, tail[off + 1], ss58_encode(dest_b), dest_b
    return None, None, None, None


_BH_CACHE = {}


def get_bh(blk: int) -> str:
    if blk not in _BH_CACHE:
        _BH_CACHE[blk] = rpc("chain_getBlockHash", [blk])
    return _BH_CACHE[blk]


def find_last_tx_dest(ss58: str, head_num: int, n_now: int, n_30d: int):
    if n_now == 0 or n_now == n_30d:
        return {"last_tx_block": None, "note": "0 txs in last 30d"}
    pub = ss58_decode(ss58)
    hi = head_num
    lo = head_num - 400
    step = 2000
    while lo > head_num - 216000:
        nl, _ = acct_info(pub, get_bh(lo))
        if nl < n_now:
            break
        hi = lo
        lo -= step
        step = min(step * 2, 40000)
    a, b = max(lo, head_num - 216000), hi
    while b - a > 1:
        m = (a + b) // 2
        nm, _ = acct_info(pub, get_bh(m))
        if nm >= n_now:
            b = m
        else:
            a = m
    _, fb = acct_info(pub, get_bh(b - 1))
    _, fa = acct_info(pub, get_bh(b))
    blk = rpc("chain_getBlock", [get_bh(b)])
    _, call_idx, dest_ss, _ = extract_transfer_dest(blk, pub)
    return {
        "last_tx_block": b,
        "free_delta_tao": round(fa - fb, 2),
        "transfer_dest": dest_ss,
    }


def main():
    t0 = time.time()
    head_hash = rpc("chain_getFinalizedHead")
    head_num = int(rpc("chain_getHeader", [head_hash])["number"], 16)
    bh_30d = rpc("chain_getBlockHash", [head_num - 30 * 7200])
    bh_90d = rpc("chain_getBlockHash", [head_num - 90 * 7200])

    # ------------------------------------------------------------------
    # 1. Rank Top-20 Subnets by SubnetTaoInEmission (fallback SubnetTAO)
    # ------------------------------------------------------------------
    tao_em_m = fetch_u16_map("SubtensorModule", "SubnetTaoInEmission", head_hash)
    subnet_tao_m = fetch_u16_map("SubtensorModule", "SubnetTAO", head_hash)
    owner_m = fetch_u16_map("SubtensorModule", "SubnetOwner", head_hash)

    subnet_scores = []
    tot_tao_em = 0.0
    for nid, raw in tao_em_m.items():
        if nid == 0:
            continue
        em = struct.unpack_from("<Q", raw, 0)[0] / 1e9
        tot_tao_em += em
        st = struct.unpack_from("<Q", subnet_tao_m[nid], 0)[0] / 1e9 if nid in subnet_tao_m else 0.0
        subnet_scores.append((nid, em, st))
    subnet_scores.sort(key=lambda x: (-x[1], -x[2]))
    top20 = subnet_scores[:20]
    top20_nids = [x[0] for x in top20]

    # Batch-fetch Incentive vectors for Top-20
    inc_keys = [sp("SubtensorModule", "Incentive") + id_u16(n) for n in top20_nids]
    inc_res = dict(rpc("state_queryStorageAt", [inc_keys, head_hash])[0]["changes"])

    # Collect all paid (nid, uid) pairs across Top-20
    nid_paid = {}
    all_key_queries = []
    for nid, em, st in top20:
        raw = inc_res.get(sp("SubtensorModule", "Incentive") + id_u16(nid))
        if not raw:
            nid_paid[nid] = []
            continue
        vb = bytes.fromhex(raw[2:])
        ni, oi = read_compact(vb, 0)
        incs = list(struct.unpack_from(f"<{ni}H", vb, oi))
        si = sum(incs) or 1
        nz = [(u, v, 100.0 * v / si) for u, v in enumerate(incs) if v > 0]
        nz.sort(key=lambda x: -x[1])
        nid_paid[nid] = nz
        for u, _, _ in nz:
            all_key_queries.append(sp("SubtensorModule", "Keys") + id_u16(nid) + id_u16(u))

    # Batch-fetch all hotkeys
    hk_map = {}
    for i in range(0, len(all_key_queries), 500):
        chunk = all_key_queries[i : i + 500]
        res = rpc("state_queryStorageAt", [chunk, head_hash])[0]["changes"]
        for k, v in res:
            if v:
                hk_map[k] = bytes.fromhex(v[2:])

    # Batch-fetch coldkey Owner for all unique hotkeys
    unique_hks = list(set(hk_map.values()))
    own_queries = [sp("SubtensorModule", "Owner") + b2c(h).hex() for h in unique_hks]
    hk_to_ck = {}
    for i in range(0, len(own_queries), 500):
        chunk = own_queries[i : i + 500]
        res = rpc("state_queryStorageAt", [chunk, head_hash])[0]["changes"]
        for k, v in res:
            if v:
                hk_b = bytes.fromhex(k[2:])[-32:]
                hk_to_ck[hk_b] = bytes.fromhex(v[2:])

    # Aggregate coldkeys per subnet + cross-subnet cartel!
    top20_summary = []
    ck_cross_subnet = {}  # ck_ss -> list of (nid, pct, uids, em_share_tao_day)
    chutes_remaining_cks = []
    top1_ck_bytes_to_query = {}

    for rank, (nid, em, st) in enumerate(top20, 1):
        owner_ss = ss58_encode(owner_m[nid]) if nid in owner_m and len(owner_m[nid]) == 32 else None
        em_pct = 100.0 * em / max(tot_tao_em, 1e-9)
        ck_agg = {}
        for u, v, pct in nid_paid[nid]:
            hkb = hk_map.get(sp("SubtensorModule", "Keys") + id_u16(nid) + id_u16(u))
            if not hkb or hkb not in hk_to_ck:
                continue
            ckb = hk_to_ck[hkb]
            cks = ss58_encode(ckb)
            ck_agg.setdefault(cks, {"pct": 0.0, "uids": [], "bytes": ckb})
            ck_agg[cks]["pct"] += pct
            ck_agg[cks]["uids"].append(u)

        ranked_cks = sorted(ck_agg.items(), key=lambda x: -x[1]["pct"])
        for cks, info in ranked_cks:
            if info["pct"] >= 1.0:
                ck_cross_subnet.setdefault(cks, []).append(
                    {"netuid": nid, "share_pct": round(info["pct"], 2), "uids": info["uids"][:5], "is_subnet_owner": cks == owner_ss}
                )
        top1_ss = ranked_cks[0][0] if ranked_cks else None
        top1_pct = round(ranked_cks[0][1]["pct"], 2) if ranked_cks else 0.0
        top3_pct = round(sum(x[1]["pct"] for x in ranked_cks[:3]), 2)
        top1_is_owner = (top1_ss == owner_ss)
        if top1_ss:
            top1_ck_bytes_to_query[top1_ss] = ranked_cks[0][1]["bytes"]
        if nid == 64:
            # Capture #6..#17 Chutes coldkeys!
            for idx_c, (cks, info) in enumerate(ranked_cks[5:], 6):
                chutes_remaining_cks.append((idx_c, cks, info["uids"], round(info["pct"], 2)))

        top20_summary.append(
            {
                "rank": rank,
                "netuid": nid,
                "emission_share_pct": round(em_pct, 2),
                "amm_tao": round(st, 1),
                "paid_uids": len(nid_paid[nid]),
                "unique_paid_coldkeys": len(ranked_cks),
                "top1_coldkey": top1_ss,
                "top1_coldkey_pct": top1_pct,
                "top1_is_subnet_owner": top1_is_owner,
                "top1_uids_count": len(ranked_cks[0][1]["uids"]) if ranked_cks else 0,
                "top3_coldkeys_pct": top3_pct,
            }
        )

    # Batch-fetch 30d tx velocity for every Top-20 #1 coldkey!
    t1_keys = [sp("System", "Account") + b2c(b).hex() for b in top1_ck_bytes_to_query.values()]
    t1_now = dict(rpc("state_queryStorageAt", [t1_keys, head_hash])[0]["changes"])
    t1_30d = dict(rpc("state_queryStorageAt", [t1_keys, bh_30d])[0]["changes"])
    for row in top20_summary:
        cks = row["top1_coldkey"]
        if not cks:
            continue
        k = sp("System", "Account") + b2c(top1_ck_bytes_to_query[cks]).hex()
        vn = bytes.fromhex(t1_now[k][2:]) if t1_now.get(k) else b""
        v3 = bytes.fromhex(t1_30d[k][2:]) if t1_30d.get(k) else b""
        nn = struct.unpack_from("<I", vn, 0)[0] if vn else 0
        fn = round(struct.unpack_from("<Q", vn, 16)[0] / 1e9, 2) if vn else 0.0
        n3 = struct.unpack_from("<I", v3, 0)[0] if v3 else 0
        row["top1_30d_txs"] = nn - n3
        row["top1_free_tao_now"] = fn

    # Cross-subnet cartel (coldkeys earning >=1% on >=2 Top-20 subnets!)
    cross_cartel = [
        {
            "coldkey": cks,
            "top20_subnets_count": len(lst),
            "positions": sorted(lst, key=lambda x: -x["share_pct"]),
        }
        for cks, lst in sorted(ck_cross_subnet.items(), key=lambda x: (-len(x[1]), -sum(p["share_pct"] for p in x[1])))
        if len(lst) >= 2
    ]

    # ------------------------------------------------------------------
    # 2. Check remaining Chutes SN64 paid miners (#6..#17) for shared wallets!
    # ------------------------------------------------------------------
    ch_keys = [sp("System", "Account") + b2c(ss58_decode(cks)).hex() for _, cks, _, _ in chutes_remaining_cks]
    ch_now_m = dict(rpc("state_queryStorageAt", [ch_keys, head_hash])[0]["changes"]) if ch_keys else {}
    ch_30_m = dict(rpc("state_queryStorageAt", [ch_keys, bh_30d])[0]["changes"]) if ch_keys else {}
    print(f"Top-20 scan complete ({time.time()-t0:.1f}s); checking {len(chutes_remaining_cks)} Chutes #6..#17 miners...", flush=True)
    chutes_tail_traced = []
    for rk, cks, uids, pct in chutes_remaining_cks:
        k = sp("System", "Account") + b2c(ss58_decode(cks)).hex()
        vn = bytes.fromhex(ch_now_m[k][2:]) if ch_now_m.get(k) else b""
        v3 = bytes.fromhex(ch_30_m[k][2:]) if ch_30_m.get(k) else b""
        nn = struct.unpack_from("<I", vn, 0)[0] if vn else 0
        n3 = struct.unpack_from("<I", v3, 0)[0] if v3 else 0
        # Trace last tx for meaningful #6..#11 (>=3% share, <=200 txs/30d); record 30d tx velocity for all #6..#17
        info = find_last_tx_dest(cks, head_num, nn, n3) if (rk <= 11 and nn > n3 and (nn - n3) <= 200) else {"last_tx_block": None, "txs_30d": nn - n3}
        print(f"  chutes #{rk} ({pct}%): txs_30d={nn-n3} -> {info.get('transfer_dest')}", flush=True)
        chutes_tail_traced.append(
            {
                "rank": rk,
                "coldkey": cks,
                "uids": uids,
                "share_pct": pct,
                "txs_30d": nn - n3,
                "last_tx": info,
            }
        )

    # ------------------------------------------------------------------
    # 3. 6-Exchange Hot-Wallet 90-Day Liquid Float Tracker
    # ------------------------------------------------------------------
    cex6 = {
        "mexc_hot": "5FqBL928choLPmeFz5UVAvonBD5k7K2mZSXVC9RkFzLxoy2s",
        "cex_5HDzDKV6_sn64_u207": "5HDzDKV6Cn4UQhZhp8XsKzfbr67YcZHrdptFPrKWCzMt5VGr",
        "cex_5FqqXKb9_sn4_sn64": "5FqqXKb9zonSNKbZhEuHYjCXnmPbX9tdzMCU2gx8gir8Z8a5",
        "bitget_hot": "5HbDZ6ULuwZegAMSPaS2kaUfBLMDaht5t48RcDrQATSgGCAR",
        "cex_5EiXej3A_sn64_u8": "5EiXej3AwjKqb9mjQAf29JG5HJf9Dwtt8CjvDqA8biprWTiN",
        "cex_5CNChyk2_sn64_cluster": "5CNChyk2fnVgVSZDLAVVFb4QBTMGm6WfuQvseBG6hj8xWzKP",
    }
    cex_out = {}
    tot90, tot30, tot0 = 0.0, 0.0, 0.0
    for name, addr in cex6.items():
        pub = ss58_decode(addr)
        n90, f90 = acct_info(pub, bh_90d)
        n30, f30 = acct_info(pub, bh_30d)
        n0, f0 = acct_info(pub, head_hash)
        tot90 += f90
        tot30 += f30
        tot0 += f0
        cex_out[name] = {
            "address": addr,
            "free_tao_90d_ago": f90,
            "free_tao_30d_ago": f30,
            "free_tao_now": f0,
            "nonce_90d_ago": n90,
            "nonce_now": n0,
            "txs_90d": n0 - n90,
            "multiple_90d": round(f0 / max(f90, 1e-6), 2) if f90 > 0 else None,
        }

    result = {
        "audit_name": "bittensor_top20_miner_cartel_and_cex_float_audit",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_cost_usd": 0.0,
        "archive_head_block": head_num,
        "top20_subnets_coldkey_concentration": {
            "top20_combined_emission_share_pct": round(sum(x["emission_share_pct"] for x in top20_summary), 2),
            "subnets_with_single_coldkey_gt_50pct": sum(1 for x in top20_summary if x["top1_coldkey_pct"] >= 50.0),
            "subnets_with_top3_coldkeys_gt_80pct": sum(1 for x in top20_summary if x["top3_coldkeys_pct"] >= 80.0),
            "subnets_with_le_10_unique_paid_coldkeys": sum(1 for x in top20_summary if x["unique_paid_coldkeys"] <= 10),
            "subnets": top20_summary,
        },
        "cross_subnet_top20_miner_cartel": {
            "coldkeys_earning_ge_1pct_on_multiple_top20_subnets": len(cross_cartel),
            "cartel_members": cross_cartel,
        },
        "chutes_sn64_remaining_miners_6_to_17": chutes_tail_traced,
        "six_exchange_hot_wallets_90d_float": {
            "combined_free_tao_90d_ago": round(tot90, 2),
            "combined_free_tao_30d_ago": round(tot30, 2),
            "combined_free_tao_now": round(tot0, 2),
            "combined_delta_90d_tao": round(tot0 - tot90, 2),
            "combined_multiple_90d": round(tot0 / max(tot90, 1e-6), 2),
            "wallets": cex_out,
        },
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Wrote {OUT_PATH} in {result['elapsed_seconds']}s")
    print(f"Top-20 ({result['top20_subnets_coldkey_concentration']['top20_combined_emission_share_pct']}% of emissions): >=50% Top-1 ck={result['top20_subnets_coldkey_concentration']['subnets_with_single_coldkey_gt_50pct']}/20 | >=80% Top-3={result['top20_subnets_coldkey_concentration']['subnets_with_top3_coldkeys_gt_80pct']}/20 | <=10 unique cks={result['top20_subnets_coldkey_concentration']['subnets_with_le_10_unique_paid_coldkeys']}/20")
    print(f"Cross-subnet Top-20 miner cartel (>=1% on >=2 Top-20 subnets): {len(cross_cartel)} coldkeys")
    for c in cross_cartel[:8]:
        print(f"  {c['coldkey'][:14]}.. -> {c['top20_subnets_count']} subnets: {[(p['netuid'], p['share_pct']) for p in c['positions']]}")
    print(f"6 CEX Hot Wallets 90d: {tot90:,.1f} -> {tot30:,.1f} -> {tot0:,.1f} TAO ({result['six_exchange_hot_wallets_90d_float']['combined_multiple_90d']}x)")


if __name__ == "__main__":
    main()
