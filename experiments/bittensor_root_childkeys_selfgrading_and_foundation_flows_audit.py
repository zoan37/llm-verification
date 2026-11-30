#!/usr/bin/env python3
"""
Audit #52 — Zero-cost ($0.00) forensic audit of:
  1. Exact ChildKeys Delegation Destinations of Bittensor's Top-6 Root (SN0) Validators
     (tao.bot, Kraken, Yuma a DCG Company, Taostats, TAO.com, Openτensor Foundaτion —
     together holding 3.77M TAO = 67.4% of ALL Root stake):
     - Queries every ChildKeys(parent_hotkey, netuid) across all 131 active subnets.
     - Measures what exact % of each Root validator's ChildKeys delegations route directly to:
       (a) the subnet's own SubnetOwnerHotkey or SubnetOwner coldkey (founder self-grading!),
       (b) the Top third-party proxy/VaaS child operators (decoded via IdentitiesV2).
  2. 180-Day Coldkey Balance, Nonce & Last-Tx Audit of the Top-6 Root Validator Coldkeys
     (including Openτensor Foundaτion UID 2 and Kraken UID 54 charging max 18.00% take).

Uses only Python standard library + public opentensor archive RPC.
"""

import hashlib
import json
import os
import struct
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone

ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
OUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "results",
    "bittensor_root_childkeys_selfgrading_and_foundation_flows_audit.json",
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
            time.sleep(1.5 * (att + 1))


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


def decode_vec_str(vb: bytes, off: int):
    if off >= len(vb):
        return "", off
    ln, off = read_compact(vb, off)
    return vb[off : off + ln].decode("utf-8", errors="replace"), off + ln


def fetch_all_kv(pallet: str, item: str, bh: str, cap: int = 5000):
    pref = sp(pallet, item)
    keys, start = [], None
    while len(keys) < cap:
        batch = rpc("state_getKeysPaged", [pref, 1000, start, bh])
        if not batch:
            break
        keys.extend(batch)
        if len(batch) < 1000:
            break
        start = batch[-1]
    out = []
    for i in range(0, len(keys), 500):
        res = rpc("state_queryStorageAt", [keys[i : i + 500], bh])
        if res:
            out.extend(res[0]["changes"])
    return out


def main():
    t0 = time.time()
    head_hash = rpc("chain_getFinalizedHead")
    head_num = int(rpc("chain_getHeader", [head_hash])["number"], 16)
    bh_30d = rpc("chain_getBlockHash", [head_num - 30 * 7200])
    bh_90d = rpc("chain_getBlockHash", [head_num - 90 * 7200])
    bh_180d = rpc("chain_getBlockHash", [head_num - 180 * 7200])

    # 1. IdentitiesV2
    id_kv = fetch_all_kv("SubtensorModule", "IdentitiesV2", head_hash)
    ck_to_name = {}
    for k, v in id_kv:
        if not v:
            continue
        ck_b = bytes.fromhex(k[2:])[-32:]
        name, _ = decode_vec_str(bytes.fromhex(v[2:]), 0)
        if name.strip():
            ck_to_name[ss58_encode(ck_b)] = name.strip()

    # 2. All active subnets: SubnetOwner & SubnetOwnerHotkey
    own_kv = fetch_all_kv("SubtensorModule", "SubnetOwner", head_hash, cap=500)
    ohk_kv = fetch_all_kv("SubtensorModule", "SubnetOwnerHotkey", head_hash, cap=500)
    sn_owner = {}
    sn_owner_hk = {}
    for k, v in own_kv:
        if not v:
            continue
        nid = struct.unpack_from("<H", bytes.fromhex(k[2:]), len(bytes.fromhex(k[2:])) - 2)[0]
        if nid != 0:
            sn_owner[nid] = ss58_encode(bytes.fromhex(v[2:]))
    for k, v in ohk_kv:
        if not v:
            continue
        nid = struct.unpack_from("<H", bytes.fromhex(k[2:]), len(bytes.fromhex(k[2:])) - 2)[0]
        if nid != 0:
            sn_owner_hk[nid] = ss58_encode(bytes.fromhex(v[2:]))
    active_nids = sorted(sn_owner.keys())

    # 3. Top-6 Root Validators (from Audit #51)
    top6_root = [
        ("tao.bot", 1, "5E2LP6EnZ54m3wS8s1yPvD5c3xo71kQroBw7aUVK32TKeZ5u", 0.0),
        ("Kraken", 54, "5Ckaoft1B1CQ9z6p8fJ4J4T3mZ3w5V4K2Z3b2v6V2K4Z2v6V", 18.0),  # will fetch exact live hotkey via Keys(0, uid)
    ]
    # Fetch exact live hotkeys & owners for Root UIDs [1, 54, 20, 6, 4, 2]
    root_uids = [1, 54, 20, 6, 4, 2]
    r_keys = [sp("SubtensorModule", "Keys") + id_u16(0) + id_u16(u) for u in root_uids]
    r_res = dict(rpc("state_queryStorageAt", [r_keys, head_hash])[0]["changes"])
    parents = []
    own_q = []
    tha_q = []
    for u in root_uids:
        hkb = bytes.fromhex(r_res[sp("SubtensorModule", "Keys") + id_u16(0) + id_u16(u)][2:])
        parents.append((u, hkb, ss58_encode(hkb)))
        own_q.append(sp("SubtensorModule", "Owner") + b2c(hkb).hex())
        tha_q.append(sp("SubtensorModule", "TotalHotkeyAlpha") + b2c(hkb).hex() + id_u16(0))
        own_q.append(sp("SubtensorModule", "Delegates") + b2c(hkb).hex())
    meta_res = dict(rpc("state_queryStorageAt", [own_q + tha_q, head_hash])[0]["changes"])

    # 4. Batch-query ChildKeys(parent_hk, nid) for ALL 6 parents x 131 subnets = 786 keys!
    ck_queries = []
    for u, hkb, hks in parents:
        for nid in active_nids:
            ck_queries.append(sp("SubtensorModule", "ChildKeys") + b2c(hkb).hex() + id_u16(nid))
    ck_vals = {}
    for i in range(0, len(ck_queries), 500):
        res = rpc("state_queryStorageAt", [ck_queries[i : i + 500], head_hash])[0]["changes"]
        for k, v in res:
            if v:
                ck_vals[k] = bytes.fromhex(v[2:])

    # Parse all child hotkeys and batch-fetch their coldkey Owner!
    parsed_children = {}  # (parent_uid, nid) -> list of (prop_frac, child_hk_bytes, child_hk_ss)
    all_child_hks = set()
    for u, hkb, hks in parents:
        for nid in active_nids:
            k = sp("SubtensorModule", "ChildKeys") + b2c(hkb).hex() + id_u16(nid)
            vb = ck_vals.get(k)
            if not vb:
                continue
            cnt, off = read_compact(vb, 0)
            items = []
            for _ in range(cnt):
                if off + 40 > len(vb):
                    break
                prop = struct.unpack_from("<Q", vb, off)[0]
                chk_b = vb[off + 8 : off + 40]
                off += 40
                frac = prop / float((1 << 64) - 1)
                items.append((frac, chk_b, ss58_encode(chk_b)))
                all_child_hks.add(chk_b)
            if items:
                parsed_children[(u, nid)] = items

    child_own_q = [sp("SubtensorModule", "Owner") + b2c(c).hex() for c in all_child_hks]
    child_hk_to_ck = {}
    for i in range(0, len(child_own_q), 500):
        res = rpc("state_queryStorageAt", [child_own_q[i : i + 500], head_hash])[0]["changes"]
        for k, v in res:
            if v:
                chk_b = bytes.fromhex(k[2:])[-32:]
                child_hk_to_ck[chk_b] = ss58_encode(bytes.fromhex(v[2:]))

    # 5. Analyze each of the Top-6 Root Validators' ChildKeys destinations + 180d coldkey flows!
    parent_ck_bytes = {}
    for u, hkb, hks in parents:
        ck_b = bytes.fromhex(meta_res[sp("SubtensorModule", "Owner") + b2c(hkb).hex()][2:])
        parent_ck_bytes[u] = ck_b

    ac_keys = [sp("System", "Account") + b2c(b).hex() for b in parent_ck_bytes.values()]
    ac_0 = dict(rpc("state_queryStorageAt", [ac_keys, head_hash])[0]["changes"])
    ac_30 = dict(rpc("state_queryStorageAt", [ac_keys, bh_30d])[0]["changes"])
    ac_90 = dict(rpc("state_queryStorageAt", [ac_keys, bh_90d])[0]["changes"])
    ac_180 = dict(rpc("state_queryStorageAt", [ac_keys, bh_180d])[0]["changes"])

    def parse_ac(m, ckb):
        v = m.get(sp("System", "Account") + b2c(ckb).hex())
        if not v:
            return 0, 0.0
        vb = bytes.fromhex(v[2:])
        return struct.unpack_from("<I", vb, 0)[0], round(struct.unpack_from("<Q", vb, 16)[0] / 1e9, 2)

    report = []
    for u, hkb, hks in parents:
        ckb = parent_ck_bytes[u]
        cks = ss58_encode(ckb)
        name = ck_to_name.get(cks, "(unnamed)")
        stake = round(struct.unpack_from("<Q", bytes.fromhex(meta_res[sp("SubtensorModule", "TotalHotkeyAlpha") + b2c(hkb).hex() + id_u16(0)][2:]), 0)[0] / 1e9, 1)
        d_raw = meta_res.get(sp("SubtensorModule", "Delegates") + b2c(hkb).hex())
        take_pct = round(100.0 * (struct.unpack_from("<H", bytes.fromhex(d_raw[2:]), 0)[0] if d_raw else 11796) / 65535.0, 2)

        delegated_subnets = 0
        to_owner_hk_subnets = 0
        to_owner_ck_subnets = 0
        to_self_ck_subnets = 0
        owner_weight_sum = 0.0
        total_weight_sum = 0.0
        vaas_counts = Counter()
        vaas_weight = Counter()

        for nid in active_nids:
            items = parsed_children.get((u, nid), [])
            if not items:
                continue
            delegated_subnets += 1
            hit_ohk = False
            hit_ock = False
            hit_self = False
            for frac, chkb, chks in items:
                total_weight_sum += frac
                cck = child_hk_to_ck.get(chkb, "")
                if chks == sn_owner_hk.get(nid):
                    hit_ohk = True
                if cck == sn_owner.get(nid) or chks == sn_owner_hk.get(nid):
                    hit_ock = True
                    owner_weight_sum += frac
                elif cck == cks:
                    hit_self = True
                else:
                    lbl = ck_to_name.get(cck, cck[:14] + "..")
                    vaas_counts[lbl] += 1
                    vaas_weight[lbl] += frac
            if hit_ohk:
                to_owner_hk_subnets += 1
            if hit_ock:
                to_owner_ck_subnets += 1
            if hit_self:
                to_self_ck_subnets += 1

        n0, f0 = parse_ac(ac_0, ckb)
        n30, f30 = parse_ac(ac_30, ckb)
        n90, f90 = parse_ac(ac_90, ckb)
        n180, f180 = parse_ac(ac_180, ckb)

        report.append(
            {
                "root_uid": u,
                "name": name,
                "hotkey": hks,
                "coldkey": cks,
                "root_stake_tao": stake,
                "delegate_take_pct": take_pct,
                "subnets_delegated": delegated_subnets,
                "subnets_delegated_to_subnet_owner_coldkey": to_owner_ck_subnets,
                "subnets_delegated_to_subnet_owner_hotkey": to_owner_hk_subnets,
                "subnets_delegated_to_own_coldkey": to_self_ck_subnets,
                "pct_of_delegated_weight_to_subnet_owners": round(100.0 * owner_weight_sum / max(total_weight_sum, 1e-9), 2),
                "top_non_owner_vaas_proxies": [
                    {"proxy_name": k, "subnets_count": vaas_counts[k], "sum_proportion": round(w, 2)}
                    for k, w in vaas_weight.most_common(5)
                ],
                "coldkey_180d_activity": {
                    "nonce_now": n0,
                    "txs_30d": n0 - n30,
                    "txs_90d": n0 - n90,
                    "txs_180d": n0 - n180,
                    "free_tao_180d_ago": f180,
                    "free_tao_90d_ago": f90,
                    "free_tao_30d_ago": f30,
                    "free_tao_now": f0,
                },
            }
        )

    result = {
        "audit_name": "bittensor_root_childkeys_selfgrading_and_foundation_flows_audit",
        "audit_number": 52,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_cost_usd": 0.0,
        "archive_head_block": head_num,
        "active_subnets_audited": len(active_nids),
        "top_6_root_validators_combined_tao": round(sum(r["root_stake_tao"] for r in report), 1),
        "validators": report,
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Wrote {OUT_PATH} in {result['elapsed_seconds']}s")
    for r in report:
        top_v = r["top_non_owner_vaas_proxies"][:2]
        print(
            f"  {r['name'][:22]:22s} ({r['root_stake_tao']:9,.0f} TAO, take={r['delegate_take_pct']:4.1f}%): "
            f"delg={r['subnets_delegated']:3d}/131 | TO_OWNER={r['subnets_delegated_to_subnet_owner_coldkey']:3d} ({r['pct_of_delegated_weight_to_subnet_owners']:5.1f}% wt) | "
            f"txs_30d={r['coldkey_180d_activity']['txs_30d']:4d} free={r['coldkey_180d_activity']['free_tao_now']:,.1f} | top_vaas={[(x['proxy_name'][:16], x['subnets_count']) for x in top_v]}"
        )


if __name__ == "__main__":
    main()
