#!/usr/bin/env python3
"""
Audit #53 — Bittensor All-131-Subnet Validator Weight Independence Census &
Kraken / Yuma Own-Coldkey Secondary Hotkey Audit (Weights Cosine Similarity + Double-Take).

Directly follows up on Audit #52, which found that while Openτensor Foundaτion (69.5%),
Taostats (57.3%), TAO.com (48.1%), and Yuma (40.5%) route large shares of their Root
ChildKeys directly to SubnetOwner coldkeys, Kraken routes 105/131 (80.2%) and Yuma
routes 69/131 (52.7%) to secondary hotkeys owned by their OWN coldkeys.

This script answers two primary-source on-chain questions across ALL 131 active subnets
at a single finalized Finney block ($0.00 spend, pure Python stdlib):

  1. Kraken (105 own-coldkey children) & Yuma (69 own-coldkey children) Forensic Audit:
     - Do their own secondary hotkeys stack a SECOND `ChildkeyTake` on top of their
       Root `Delegates` take (18% for Kraken, 9% for Yuma), or set 0%?
     - Do those secondary hotkeys actually hold `ValidatorPermit`, earn `Dividends`,
       and submit fresh `Weights` — or are they stale/unpermitted/zero-weight/2-hop?
     - On multi-miner subnets (>=2 non-zero targets), what is the exact cosine similarity
       and normalized L1 distance between Kraken's / Yuma's own-coldkey child weight vector
       and (a) `SubnetOwnerHotkey`'s weight vector, (b) the #1 dividend validator's vector,
       and (c) the closest other validator?

  2. All-131-Subnet Validator Weight Independence Census:
     - Fetches `Dividends`, `ValidatorPermit`, `LastUpdate`, `Keys`, `Owner`, and exact
       `Weights(netuid, uid)` for EVERY dividend-earning validator across ALL 131 subnets.
     - Honestly separates single-target subnets (median non-zero weight targets == 1, where
       100% cosine similarity is mechanical) from multi-miner subnets (median >= 2 targets).
     - Measures pairwise cosine similarity, % of validator dividends clustered at cosine >= 0.99
       and >= 0.999 with the #1 validator, and flags subnets with genuine validator divergence
       (honest check).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import struct
import time
import urllib.request

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_validator_weight_cloning_and_kraken_yuma_audit.json"

KRAKEN_HK = "5Ckaoft1B1CQ9zBV2FLVju4KPuMQzJVn7QUf3JeTvTq1uUes"
KRAKEN_CK = "5FHxxe8ZKYaNmGcSLdG5ekxXeZDhQnk9cbpHdsJW8RunGpSs"
YUMA_HK   = "5DXdHixxtCvoa6GHKs2Jgrdzc61882Ftx1zN2sYFQuwgL1S1"
YUMA_CK   = "5E9fVY1jexCNVMjd2rdBsAxeamFGEMfzHcyTn2fHgdHeYc5p"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
B58_MAP = {c: i for i, c in enumerate(B58)}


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


def ss58_decode(addr: str) -> bytes:
    num = 0
    for c in addr:
        num = num * 58 + B58_MAP[c]
    raw = num.to_bytes(35, "big")
    return raw[1:33]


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


def fetch_all_kv(pallet: str, item: str, bh: str, cap: int = 10000):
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


def decode_vec_u16(val_hex: str | None) -> list[int]:
    if not val_hex:
        return []
    vb = bytes.fromhex(val_hex[2:])
    n, off = read_compact(vb, 0)
    return list(struct.unpack_from(f"<{n}H", vb, off))


def decode_vec_u64(val_hex: str | None) -> list[int]:
    if not val_hex:
        return []
    vb = bytes.fromhex(val_hex[2:])
    n, off = read_compact(vb, 0)
    return list(struct.unpack_from(f"<{n}Q", vb, off))


def decode_vec_bool(val_hex: str | None) -> list[bool]:
    if not val_hex:
        return []
    vb = bytes.fromhex(val_hex[2:])
    n, off = read_compact(vb, 0)
    return [bool(vb[off + i]) for i in range(n)]


def decode_weights(val_hex: str | None) -> dict[int, float]:
    if not val_hex:
        return {}
    vb = bytes.fromhex(val_hex[2:])
    n, off = read_compact(vb, 0)
    vec: dict[int, float] = {}
    for i in range(n):
        uid, w = struct.unpack_from("<HH", vb, off + 4 * i)
        if w > 0:
            vec[uid] = float(w)
    s = sum(vec.values())
    if s <= 0:
        return {}
    return {u: w / s for u, w in vec.items()}


def decode_child_keys(val_hex: str | None) -> list[tuple[float, bytes]]:
    if not val_hex:
        return []
    vb = bytes.fromhex(val_hex[2:])
    n, off = read_compact(vb, 0)
    out = []
    for _ in range(n):
        prop = struct.unpack_from("<Q", vb, off)[0] / float((1 << 64) - 1)
        hk = vb[off + 8 : off + 40]
        off += 40
        out.append((prop, hk))
    return out


def cosine_sim(a: dict[int, float], b: dict[int, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(w * b.get(u, 0.0) for u, w in a.items())
    na = math.sqrt(sum(w * w for w in a.values()))
    nb = math.sqrt(sum(w * w for w in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return min(1.0, dot / (na * nb))


def l1_dist(a: dict[int, float], b: dict[int, float]) -> float:
    keys = set(a.keys()) | set(b.keys())
    return sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def main():
    t0 = time.time()
    bh = rpc("chain_getFinalizedHead")
    head_block = int(rpc("chain_getHeader", [bh])["number"], 16)
    print(f"Finney finalized head block: {head_block}")

    # 1. Fetch subnet registry: SubnetOwner, SubnetOwnerHotkey, SubnetTaoInEmission, SubnetIdentitiesV3 (name)
    own_kv = fetch_all_kv("SubtensorModule", "SubnetOwner", bh, cap=500)
    ohk_kv = fetch_all_kv("SubtensorModule", "SubnetOwnerHotkey", bh, cap=500)
    emi_kv = fetch_all_kv("SubtensorModule", "SubnetTaoInEmission", bh, cap=500)
    cr_kv = fetch_all_kv("SubtensorModule", "CommitRevealWeightsEnabled", bh, cap=500)

    pref_own = sp("SubtensorModule", "SubnetOwner")
    pref_ohk = sp("SubtensorModule", "SubnetOwnerHotkey")
    pref_emi = sp("SubtensorModule", "SubnetTaoInEmission")
    pref_cr = sp("SubtensorModule", "CommitRevealWeightsEnabled")

    subnet_owner: dict[int, bytes] = {}
    for k, v in own_kv:
        if not v:
            continue
        nid = struct.unpack_from("<H", bytes.fromhex(k[len(pref_own):]), 0)[0]
        if nid > 0:
            subnet_owner[nid] = bytes.fromhex(v[2:])

    subnet_owner_hk: dict[int, bytes] = {}
    for k, v in ohk_kv:
        if not v:
            continue
        nid = struct.unpack_from("<H", bytes.fromhex(k[len(pref_ohk):]), 0)[0]
        if nid > 0:
            subnet_owner_hk[nid] = bytes.fromhex(v[2:])

    subnet_tao_day: dict[int, float] = {}
    for k, v in emi_kv:
        if not v:
            continue
        nid = struct.unpack_from("<H", bytes.fromhex(k[len(pref_emi):]), 0)[0]
        if nid > 0:
            rao_blk = struct.unpack_from("<Q", bytes.fromhex(v[2:]), 0)[0]
            subnet_tao_day[nid] = rao_blk * 7200.0 / 1e9

    subnet_cr: dict[int, bool] = {}
    for k, v in cr_kv:
        if not v:
            continue
        nid = struct.unpack_from("<H", bytes.fromhex(k[len(pref_cr):]), 0)[0]
        if nid > 0:
            subnet_cr[nid] = bool(bytes.fromhex(v[2:])[0])

    nids = sorted(subnet_owner.keys())
    print(f"Active non-root subnets: {len(nids)}")

    # 2. Fetch Dividends, ValidatorPermit, LastUpdate for ALL 131 subnets + ChildKeys for Kraken & Yuma
    pref_div = sp("SubtensorModule", "Dividends")
    pref_vp = sp("SubtensorModule", "ValidatorPermit")
    pref_lu = sp("SubtensorModule", "LastUpdate")
    pref_ck = sp("SubtensorModule", "ChildKeys")

    kraken_hkb = ss58_decode(KRAKEN_HK)
    kraken_ckb = ss58_decode(KRAKEN_CK)
    yuma_hkb = ss58_decode(YUMA_HK)
    yuma_ckb = ss58_decode(YUMA_CK)

    q_meta = []
    for nid in nids:
        nh = id_u16(nid)
        q_meta.append(pref_div + nh)
        q_meta.append(pref_vp + nh)
        q_meta.append(pref_lu + nh)
        q_meta.append(pref_ck + b2c(kraken_hkb).hex() + nh)
        q_meta.append(pref_ck + b2c(yuma_hkb).hex() + nh)

    meta_res = batch_query(q_meta, bh, chunk_size=250)

    divs: dict[int, list[int]] = {}
    vperms: dict[int, list[bool]] = {}
    last_upd: dict[int, list[int]] = {}
    kraken_children: dict[int, list[tuple[float, bytes]]] = {}
    yuma_children: dict[int, list[tuple[float, bytes]]] = {}

    for nid in nids:
        nh = id_u16(nid)
        divs[nid] = decode_vec_u16(meta_res.get(pref_div + nh))
        vperms[nid] = decode_vec_bool(meta_res.get(pref_vp + nh))
        last_upd[nid] = decode_vec_u64(meta_res.get(pref_lu + nh))
        kraken_children[nid] = decode_child_keys(meta_res.get(pref_ck + b2c(kraken_hkb).hex() + nh))
        yuma_children[nid] = decode_child_keys(meta_res.get(pref_ck + b2c(yuma_hkb).hex() + nh))

    # 3. Identify all Kraken & Yuma child hotkeys, fetch their Owner, ChildkeyTake, Uids(nid, hk), and 2-hop ChildKeys!
    pref_owner = sp("SubtensorModule", "Owner")
    pref_ckt = sp("SubtensorModule", "ChildkeyTake")
    pref_uids = sp("SubtensorModule", "Uids")

    ky_pairs: set[tuple[int, bytes]] = set()
    ky_hks: set[bytes] = set()
    for d in (kraken_children, yuma_children):
        for nid, lst in d.items():
            for _, chkb in lst:
                ky_pairs.add((nid, chkb))
                ky_hks.add(chkb)

    q_ky = []
    for hk in ky_hks:
        q_ky.append(pref_owner + b2c(hk).hex())
    for nid, hk in ky_pairs:
        nh = id_u16(nid)
        bhk = b2c(hk).hex()
        q_ky.append(pref_ckt + bhk + nh)
        q_ky.append(pref_uids + nh + bhk)
        q_ky.append(pref_ck + bhk + nh)  # 2-hop ChildKeys check!
    # Also fetch Uids(nid, SubnetOwnerHotkey) for every subnet
    for nid, ohkb in subnet_owner_hk.items():
        q_ky.append(pref_uids + id_u16(nid) + b2c(ohkb).hex())

    ky_res = batch_query(q_ky, bh, chunk_size=250)

    hk_owner: dict[bytes, bytes] = {}
    for hk in ky_hks:
        v = ky_res.get(pref_owner + b2c(hk).hex())
        if v:
            hk_owner[hk] = bytes.fromhex(v[2:])

    # 4. Collect ALL dividend-earning UIDs + all Kraken/Yuma own-coldkey child UIDs + SubnetOwnerHotkey UIDs across all 131 subnets
    pref_keys = sp("SubtensorModule", "Keys")
    pref_wts = sp("SubtensorModule", "Weights")

    target_uids_by_nid: dict[int, set[int]] = {nid: set() for nid in nids}
    owner_uid_by_nid: dict[int, int | None] = {}

    for nid in nids:
        dv = divs[nid]
        for uid, dval in enumerate(dv):
            if dval > 0:
                target_uids_by_nid[nid].add(uid)
        ohkb = subnet_owner_hk.get(nid)
        if ohkb:
            uv = ky_res.get(pref_uids + id_u16(nid) + b2c(ohkb).hex())
            if uv:
                ouid = struct.unpack_from("<H", bytes.fromhex(uv[2:]), 0)[0]
                owner_uid_by_nid[nid] = ouid
                target_uids_by_nid[nid].add(ouid)
            else:
                owner_uid_by_nid[nid] = None
        else:
            owner_uid_by_nid[nid] = None

    for nid, hk in ky_pairs:
        uv = ky_res.get(pref_uids + id_u16(nid) + b2c(hk).hex())
        if uv:
            uid = struct.unpack_from("<H", bytes.fromhex(uv[2:]), 0)[0]
            target_uids_by_nid[nid].add(uid)

    total_target_uids = sum(len(s) for s in target_uids_by_nid.values())
    print(f"Fetching Keys & Weights for {total_target_uids} active/target validator UIDs across {len(nids)} subnets...")

    q_kw = []
    for nid, uids in target_uids_by_nid.items():
        nh = id_u16(nid)
        for uid in uids:
            uh = id_u16(uid)
            q_kw.append(pref_keys + nh + uh)
            q_kw.append(pref_wts + nh + uh)

    kw_res = batch_query(q_kw, bh, chunk_size=250)

    # Also fetch Owner coldkey for all active validator hotkeys discovered via Keys
    all_val_hks: set[bytes] = set()
    uid_hk: dict[tuple[int, int], bytes] = {}
    uid_wts: dict[tuple[int, int], dict[int, float]] = {}

    for nid, uids in target_uids_by_nid.items():
        nh = id_u16(nid)
        for uid in uids:
            uh = id_u16(uid)
            kv = kw_res.get(pref_keys + nh + uh)
            if kv:
                hkb = bytes.fromhex(kv[2:])
                uid_hk[(nid, uid)] = hkb
                if hkb not in hk_owner:
                    all_val_hks.add(hkb)
            wv = kw_res.get(pref_wts + nh + uh)
            uid_wts[(nid, uid)] = decode_weights(wv)

    if all_val_hks:
        own2 = batch_query([pref_owner + b2c(hk).hex() for hk in all_val_hks], bh, chunk_size=250)
        for hk in all_val_hks:
            v = own2.get(pref_owner + b2c(hk).hex())
            if v:
                hk_owner[hk] = bytes.fromhex(v[2:])

    # 5. Analyze Kraken & Yuma own-coldkey secondary hotkeys in full detail
    def audit_parent_own_children(label: str, parent_ckb: bytes, parent_root_take_pct: float, child_map: dict[int, list[tuple[float, bytes]]]):
        own_entries = []
        ext_owner_ckt = []
        for nid in nids:
            for prop, chkb in child_map[nid]:
                cckb = hk_owner.get(chkb)
                ckt_hex = ky_res.get(pref_ckt + b2c(chkb).hex() + id_u16(nid))
                ckt_pct = round(struct.unpack_from("<H", bytes.fromhex(ckt_hex[2:]), 0)[0] / 65535.0 * 100.0, 2) if ckt_hex else 0.0
                if cckb != parent_ckb:
                    if cckb == subnet_owner.get(nid):
                        ext_owner_ckt.append(ckt_pct)
                    continue
                uv = ky_res.get(pref_uids + id_u16(nid) + b2c(chkb).hex())
                uid = struct.unpack_from("<H", bytes.fromhex(uv[2:]), 0)[0] if uv else None
                hop2_hex = ky_res.get(pref_ck + b2c(chkb).hex() + id_u16(nid))
                hop2 = decode_child_keys(hop2_hex)
                dv = divs[nid]
                vp = vperms[nid]
                lu = last_upd[nid]
                div_val = dv[uid] if (uid is not None and uid < len(dv)) else 0
                div_sum = sum(dv) or 1
                div_pct = round(div_val / div_sum * 100.0, 2)
                has_vp = vp[uid] if (uid is not None and uid < len(vp)) else False
                lu_blk = lu[uid] if (uid is not None and uid < len(lu)) else 0
                age_blks = head_block - lu_blk if lu_blk > 0 else None
                w = uid_wts.get((nid, uid), {}) if uid is not None else {}

                # Compare against SubnetOwnerHotkey weights and #1 other dividend validator
                ouid = owner_uid_by_nid.get(nid)
                ow = uid_wts.get((nid, ouid), {}) if (ouid is not None and ouid != uid) else {}
                cos_owner = round(cosine_sim(w, ow), 6) if (w and ow) else None
                l1_owner = round(l1_dist(w, ow), 6) if (w and ow) else None

                # Find top other dividend validator (with non-empty weights)
                other_vals = [
                    (dv[u], u, uid_wts.get((nid, u), {}))
                    for u in target_uids_by_nid[nid]
                    if u != uid and u < len(dv) and dv[u] > 0 and uid_wts.get((nid, u))
                ]
                other_vals.sort(reverse=True)
                cos_top1 = None
                l1_top1 = None
                cos_max_other = None
                top1_is_owner = None
                if w and other_vals:
                    _, t1_u, t1_w = other_vals[0]
                    cos_top1 = round(cosine_sim(w, t1_w), 6)
                    l1_top1 = round(l1_dist(w, t1_w), 6)
                    t1_hk = uid_hk.get((nid, t1_u))
                    top1_is_owner = (hk_owner.get(t1_hk) == subnet_owner.get(nid)) if t1_hk else False
                    cos_max_other = round(max(cosine_sim(w, ow2) for _, _, ow2 in other_vals), 6)

                own_entries.append({
                    "netuid": nid,
                    "tao_day": round(subnet_tao_day.get(nid, 0.0), 2),
                    "commit_reveal": subnet_cr.get(nid, False),
                    "child_hotkey": ss58_encode(chkb),
                    "proportion": round(prop, 4),
                    "childkey_take_stored_pct": ckt_pct,
                    "childkey_take_charged_to_own_parent_pct": 0.0,  # Waived per pallets/subtensor/src/coinbase/run_coinbase.rs:1231 (if parent_owner != childkey_owner)
                    "uid": uid,
                    "validator_permit": has_vp,
                    "div_share_pct": div_pct,
                    "last_update_age_blocks": age_blks,
                    "hop2_children_count": len(hop2),
                    "num_weight_targets": len(w),
                    "cos_vs_owner": cos_owner,
                    "l1_vs_owner": l1_owner,
                    "cos_vs_top1_other": cos_top1,
                    "l1_vs_top1_other": l1_top1,
                    "top1_other_is_owner": top1_is_owner,
                    "cos_vs_closest_other": cos_max_other,
                })

        n_tot = len(own_entries)
        n_ckt_nz = sum(1 for e in own_entries if e["childkey_take_stored_pct"] > 0)
        n_ckt_18 = sum(1 for e in own_entries if e["childkey_take_stored_pct"] >= 17.99)
        n_reg = sum(1 for e in own_entries if e["uid"] is not None)
        n_vp = sum(1 for e in own_entries if e["validator_permit"])
        n_div = sum(1 for e in own_entries if e["div_share_pct"] > 0)
        n_hop2 = sum(1 for e in own_entries if e["hop2_children_count"] > 0)
        n_zero_w = sum(1 for e in own_entries if e["num_weight_targets"] == 0)
        n_single_w = sum(1 for e in own_entries if e["num_weight_targets"] == 1)
        multi = [e for e in own_entries if e["num_weight_targets"] >= 2]
        multi_with_top1 = [e for e in multi if e["cos_vs_top1_other"] is not None]
        multi_cos999 = sum(1 for e in multi_with_top1 if e["cos_vs_top1_other"] >= 0.999)
        multi_cos99 = sum(1 for e in multi_with_top1 if e["cos_vs_top1_other"] >= 0.99)
        multi_cos95 = sum(1 for e in multi_with_top1 if e["cos_vs_top1_other"] >= 0.95)
        multi_closest999 = sum(1 for e in multi_with_top1 if (e["cos_vs_closest_other"] or 0) >= 0.999)
        multi_closest99 = sum(1 for e in multi_with_top1 if (e["cos_vs_closest_other"] or 0) >= 0.99)
        multi_with_owner = [e for e in multi if e["cos_vs_owner"] is not None]
        multi_owner999 = sum(1 for e in multi_with_owner if e["cos_vs_owner"] >= 0.999)
        multi_owner99 = sum(1 for e in multi_with_owner if e["cos_vs_owner"] >= 0.99)
        stale_7200 = sum(1 for e in own_entries if e["last_update_age_blocks"] is not None and e["last_update_age_blocks"] > 7200)

        return {
            "validator": label,
            "root_take_pct": parent_root_take_pct,
            "own_coldkey_children_count": n_tot,
            "childkey_take_stored_nonzero_count": n_ckt_nz,
            "childkey_take_stored_max_18pct_count": n_ckt_18,
            "avg_own_childkey_take_stored_pct": round(sum(e["childkey_take_stored_pct"] for e in own_entries) / max(n_tot, 1), 2),
            "same_coldkey_childkey_take_waived_in_rust": "pallets/subtensor/src/coinbase/run_coinbase.rs:1231 (if parent_owner != childkey_owner)",
            "external_owner_children_count": len(ext_owner_ckt),
            "external_owner_children_avg_ckt_pct": round(sum(ext_owner_ckt) / max(len(ext_owner_ckt), 1), 2),
            "external_owner_children_nonzero_ckt": sum(1 for x in ext_owner_ckt if x > 0),
            "registered_uid_count": n_reg,
            "validator_permit_count": n_vp,
            "earning_dividends_count": n_div,
            "hop2_delegating_count": n_hop2,
            "zero_weight_count": n_zero_w,
            "stale_over_24h_count": stale_7200,
            "single_target_weight_count": n_single_w,
            "multi_target_weight_count": len(multi),
            "multi_target_comparable_to_other_val": len(multi_with_top1),
            "multi_target_cos_ge_0999_vs_top1": multi_cos999,
            "multi_target_cos_ge_099_vs_top1": multi_cos99,
            "multi_target_cos_ge_095_vs_top1": multi_cos95,
            "multi_target_cos_ge_0999_vs_closest": multi_closest999,
            "multi_target_cos_ge_099_vs_closest": multi_closest99,
            "multi_target_comparable_to_owner": len(multi_with_owner),
            "multi_target_cos_ge_0999_vs_owner": multi_owner999,
            "multi_target_cos_ge_099_vs_owner": multi_owner99,
            "median_cos_vs_top1_multi": round(sorted(e["cos_vs_top1_other"] for e in multi_with_top1)[len(multi_with_top1) // 2], 6) if multi_with_top1 else None,
            "median_cos_vs_owner_multi": round(sorted(e["cos_vs_owner"] for e in multi_with_owner)[len(multi_with_owner) // 2], 6) if multi_with_owner else None,
            "top20_emission_own_children": sorted(own_entries, key=lambda x: x["tao_day"], reverse=True)[:20],
            "all_own_children": own_entries,
        }

    kraken_audit = audit_parent_own_children("Kraken", kraken_ckb, 18.0, kraken_children)
    yuma_audit = audit_parent_own_children("Yuma, a DCG Company", yuma_ckb, 9.0, yuma_children)

    # 6. Network-Wide ALL-131-Subnet Validator Weight Independence Census
    subnet_rows = []
    for nid in nids:
        dv = divs[nid]
        div_sum = sum(dv)
        active_vals = []
        for uid, dval in enumerate(dv):
            if dval <= 0:
                continue
            w = uid_wts.get((nid, uid), {})
            if not w:
                continue
            hkb = uid_hk.get((nid, uid))
            ckb = hk_owner.get(hkb) if hkb else None
            active_vals.append({
                "uid": uid,
                "div": dval,
                "div_pct": dval / div_sum * 100.0 if div_sum else 0.0,
                "w": w,
                "targets": len(w),
                "is_owner": (ckb == subnet_owner.get(nid)) if ckb else False,
                "is_kraken": (ckb == kraken_ckb) if ckb else False,
                "is_yuma": (ckb == yuma_ckb) if ckb else False,
                "ck": ckb,
            })
        active_vals.sort(key=lambda x: x["div"], reverse=True)
        n_vals = len(active_vals)
        uniq_cks = len({v["ck"] for v in active_vals if v["ck"]})
        med_targets = sorted(v["targets"] for v in active_vals)[n_vals // 2] if n_vals else 0

        if n_vals >= 2:
            t1_w = active_vals[0]["w"]
            div_cos999 = sum(v["div_pct"] for v in active_vals if cosine_sim(v["w"], t1_w) >= 0.999)
            div_cos99 = sum(v["div_pct"] for v in active_vals if cosine_sim(v["w"], t1_w) >= 0.99)
            div_exact = sum(v["div_pct"] for v in active_vals if l1_dist(v["w"], t1_w) < 1e-4)
            # Pairwise cosine (div-weighted & unweighted)
            pair_sum = 0.0
            pair_cnt = 0
            w_pair_sum = 0.0
            w_pair_den = 0.0
            for i in range(n_vals):
                for j in range(i + 1, n_vals):
                    c = cosine_sim(active_vals[i]["w"], active_vals[j]["w"])
                    pair_sum += c
                    pair_cnt += 1
                    wt = active_vals[i]["div"] * active_vals[j]["div"]
                    w_pair_sum += c * wt
                    w_pair_den += wt
            mean_pair_cos = round(pair_sum / pair_cnt, 6) if pair_cnt else 1.0
            w_pair_cos = round(w_pair_sum / w_pair_den, 6) if w_pair_den else 1.0
        elif n_vals == 1:
            div_cos999 = 100.0
            div_cos99 = 100.0
            div_exact = 100.0
            mean_pair_cos = 1.0
            w_pair_cos = 1.0
        else:
            div_cos999 = div_cos99 = div_exact = 0.0
            mean_pair_cos = w_pair_cos = None

        subnet_rows.append({
            "netuid": nid,
            "tao_day": round(subnet_tao_day.get(nid, 0.0), 2),
            "commit_reveal": subnet_cr.get(nid, False),
            "active_weight_validators": n_vals,
            "unique_validator_coldkeys": uniq_cks,
            "median_weight_targets": med_targets,
            "is_multi_miner": med_targets >= 2,
            "top1_div_pct": round(active_vals[0]["div_pct"], 2) if n_vals else 0.0,
            "top1_is_owner": active_vals[0]["is_owner"] if n_vals else False,
            "div_pct_cos_ge_0999_to_top1": round(div_cos999, 2),
            "div_pct_cos_ge_099_to_top1": round(div_cos99, 2),
            "div_pct_exact_match_to_top1": round(div_exact, 2),
            "mean_pairwise_cos": mean_pair_cos,
            "div_weighted_pairwise_cos": w_pair_cos,
        })

    subnet_rows.sort(key=lambda x: x["tao_day"], reverse=True)
    multi_subnets = [s for s in subnet_rows if s["is_multi_miner"] and s["active_weight_validators"] >= 2]
    single_target_subnets = [s for s in subnet_rows if s["median_weight_targets"] == 1]
    single_val_subnets = [s for s in subnet_rows if s["active_weight_validators"] <= 1]

    multi_ge99_90div = [s for s in multi_subnets if s["div_pct_cos_ge_099_to_top1"] >= 90.0]
    multi_ge999_90div = [s for s in multi_subnets if s["div_pct_cos_ge_0999_to_top1"] >= 90.0]
    multi_wcos_ge99 = [s for s in multi_subnets if (s["div_weighted_pairwise_cos"] or 0) >= 0.99]
    multi_wcos_ge999 = [s for s in multi_subnets if (s["div_weighted_pairwise_cos"] or 0) >= 0.999]
    multi_divergent_lt90 = [s for s in multi_subnets if (s["div_weighted_pairwise_cos"] or 1.0) < 0.90]

    total_tao_day = sum(s["tao_day"] for s in subnet_rows)
    multi_tao_day = sum(s["tao_day"] for s in multi_subnets)
    multi_wcos99_tao_day = sum(s["tao_day"] for s in multi_wcos_ge99)

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_validator_weight_cloning_and_kraken_yuma_audit",
        "audit_number": 53,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_finalized_block": head_block,
        "active_subnets_audited": len(nids),
        "total_active_validator_uids_fetched": total_target_uids,
        "kraken_own_children_audit": {k: v for k, v in kraken_audit.items() if k != "all_own_children"},
        "yuma_own_children_audit": {k: v for k, v in yuma_audit.items() if k != "all_own_children"},
        "network_weight_independence_census": {
            "total_subnets": len(subnet_rows),
            "single_target_1miner_subnets": len(single_target_subnets),
            "single_or_zero_validator_subnets": len(single_val_subnets),
            "multi_miner_multi_validator_subnets": len(multi_subnets),
            "multi_miner_subnets_div_weighted_cos_ge_099": len(multi_wcos_ge99),
            "multi_miner_subnets_div_weighted_cos_ge_099_pct": round(len(multi_wcos_ge99) / max(len(multi_subnets), 1) * 100.0, 2),
            "multi_miner_subnets_div_weighted_cos_ge_0999": len(multi_wcos_ge999),
            "multi_miner_subnets_90pct_div_within_099_of_top1": len(multi_ge99_90div),
            "multi_miner_subnets_90pct_div_within_0999_of_top1": len(multi_ge999_90div),
            "multi_miner_subnets_genuinely_divergent_wcos_lt_090": len(multi_divergent_lt90),
            "multi_miner_tao_day_total": round(multi_tao_day, 2),
            "multi_miner_tao_day_with_wcos_ge_099": round(multi_wcos99_tao_day, 2),
            "multi_miner_tao_day_with_wcos_ge_099_pct": round(multi_wcos99_tao_day / max(multi_tao_day, 1e-9) * 100.0, 2),
            "median_div_weighted_cos_across_multi_miner": round(
                sorted(s["div_weighted_pairwise_cos"] for s in multi_subnets)[len(multi_subnets) // 2], 6
            ) if multi_subnets else None,
            "top20_subnets_by_emission": subnet_rows[:20],
            "genuinely_divergent_multi_miner_subnets": sorted(multi_divergent_lt90, key=lambda x: x["tao_day"], reverse=True)[:15],
        },
        "all_131_subnets": subnet_rows,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    print(f"\n=== AUDIT #53 SUMMARY (block {head_block}, {elapsed}s) ===")
    for lbl, aud in [("Kraken (18% Root take)", kraken_audit), ("Yuma (9% Root take)", yuma_audit)]:
        print(
            f"{lbl}: own_children={aud['own_coldkey_children_count']}, "
            f"ckt_stored_nonzero={aud['childkey_take_stored_nonzero_count']} (avg {aud['avg_own_childkey_take_stored_pct']}%, max18={aud['childkey_take_stored_max_18pct_count']}, waived_for_same_coldkey=True), "
            f"reg={aud['registered_uid_count']}, vp={aud['validator_permit_count']}, div>0={aud['earning_dividends_count']}, "
            f"hop2={aud['hop2_delegating_count']}, zero_w={aud['zero_weight_count']}, single_w={aud['single_target_weight_count']}, "
            f"multi_w={aud['multi_target_weight_count']} (cos>=0.99 vs top1: {aud['multi_target_cos_ge_099_vs_top1']}/{aud['multi_target_comparable_to_other_val']}, "
            f"cos>=0.999 vs top1: {aud['multi_target_cos_ge_0999_vs_top1']}/{aud['multi_target_comparable_to_other_val']}, "
            f"med_cos_top1={aud['median_cos_vs_top1_multi']}, med_cos_owner={aud['median_cos_vs_owner_multi']})"
        )
    c = result["network_weight_independence_census"]
    print(
        f"\nALL-131 CENSUS: single_target={c['single_target_1miner_subnets']}, "
        f"multi_miner_multi_val={c['multi_miner_multi_validator_subnets']}, "
        f"wcos>=0.99={c['multi_miner_subnets_div_weighted_cos_ge_099']} ({c['multi_miner_subnets_div_weighted_cos_ge_099_pct']}%, "
        f"{c['multi_miner_tao_day_with_wcos_ge_099_pct']}% of multi-miner TAO/d), "
        f"wcos>=0.999={c['multi_miner_subnets_div_weighted_cos_ge_0999']}, "
        f"divergent(wcos<0.90)={c['multi_miner_subnets_genuinely_divergent_wcos_lt_090']}, "
        f"median_wcos={c['median_div_weighted_cos_across_multi_miner']}"
    )
    print("\nTOP-15 SUBNETS BY EMISSION:")
    for s in subnet_rows[:15]:
        print(
            f"  SN{s['netuid']:>3} ({s['tao_day']:>6.1f} TAO/d, CR={str(s['commit_reveal']):5}): "
            f"vals={s['active_weight_validators']:>2} ({s['unique_validator_coldkeys']:>2} cks), "
            f"med_tgt={s['median_weight_targets']:>3}, wcos={s['div_weighted_pairwise_cos']}, "
            f"cos>=0.99_div={s['div_pct_cos_ge_099_to_top1']:>5.1f}%, cos>=0.999_div={s['div_pct_cos_ge_0999_to_top1']:>5.1f}%"
        )


if __name__ == "__main__":
    main()
