#!/usr/bin/env python3
"""
Bittensor Per-Subnet Validator Nakamoto Coefficient & ChildKeys Outsourcing Audit ($0.00, stdlib-only):
  1. Per-subnet validator Nakamoto coefficient (minimum independent coldkeys >= 50% of Dividends)
     across all 130 active dTAO subnets.
  2. Subnet-owner self-validation lower bound (exact SubnetOwner coldkey share of Dividends on its own subnet).
  3. Top-10 Root (SN0) validators' ChildKeys behavior cleanly separated into:
       - same-coldkey operational childkeys (self-hotkey rotation)
       - cross-coldkey external outsourcing (>50% of stake on subnet)
       - direct-to-SubnetOwner delegation
  4. Top subnets by Root TAO delegated directly to the SubnetOwner coldkey, plus Top-15 subnets by
     TAO/day emission and ChildkeyTake fee stacking distribution.

Reproducible directly against public Finney Substrate RPC with zero API keys and $0.00 spend.
"""

import collections
import hashlib
import json
import pathlib
import struct
import time
import urllib.request

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_validator_nakamoto_and_childkeys_audit.json"

PRIME64_1 = 0x9E3779B185EBCA87
PRIME64_2 = 0xC2B2AE3D27D4EB4F
PRIME64_3 = 0x165667B19E3779F9
PRIME64_4 = 0x85EBCA77C2B2AE63
PRIME64_5 = 0x27D4EB2F165667C5
MASK64 = 0xFFFFFFFFFFFFFFFF
ALPH = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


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


def blake128_concat(b: bytes) -> str:
    return hashlib.blake2b(b, digest_size=16).hexdigest() + b.hex()


def skey(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def ss58(pub: bytes, prefix: int = 42) -> str:
    d = bytes([prefix]) + pub
    ck = hashlib.blake2b(b"SS58PRE" + d, digest_size=64).digest()[:2]
    num = int.from_bytes(d + ck, "big")
    out = []
    while num:
        num, r = divmod(num, 58)
        out.append(ALPH[r])
    for b in d + ck:
        if b == 0:
            out.append("1")
        else:
            break
    return "".join(reversed(out))


def rpc(method: str, params=None):
    req = urllib.request.Request(
        RPC,
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read())["result"]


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


def decode_str(v_hex: str) -> str:
    if not v_hex:
        return ""
    b = bytes.fromhex(v_hex[2:])
    if not b:
        return ""
    ln, off = read_compact(b, 0)
    return b[off:off + ln].decode("utf-8", "ignore")


def get_all(pallet: str, item: str, at=None):
    pref = skey(pallet, item)
    ks = []
    start = None
    while True:
        params = [pref, 1000, start] + ([at] if at else [])
        batch = rpc("state_getKeysPaged", params) or []
        ks.extend(batch)
        if len(batch) < 1000:
            break
        start = batch[-1]
    out = []
    for i in range(0, len(ks), 500):
        qparams = [ks[i:i + 500]] + ([at] if at else [])
        res = rpc("state_queryStorageAt", qparams)
        if res:
            out.extend(res[0]["changes"])
    return out


def decode_vec_u16(b: bytes):
    ln, pos = read_compact(b, 0)
    return list(struct.unpack_from(f"<{ln}H", b, pos))


def main():
    t0 = time.time()
    print("=== Bittensor Validator Nakamoto & ChildKeys Outsourcing Audit ($0.00) ===")

    hdr = rpc("chain_getHeader")
    head = int(hdr["number"], 16)
    at = rpc("chain_getBlockHash", [head])

    sn_names = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: decode_str(v)
        for k, v in get_all("SubtensorModule", "SubnetIdentitiesV3", at) if v
    }
    sn_owner = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: bytes.fromhex(v[2:])
        for k, v in get_all("SubtensorModule", "SubnetOwner", at) if v
    }
    stao_em = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 * 7200.0
        for k, v in get_all("SubtensorModule", "SubnetTaoInEmission", at) if v
    }
    divs_raw = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: bytes.fromhex(v[2:])
        for k, v in get_all("SubtensorModule", "Dividends", at) if v
    }
    ids = {
        bytes.fromhex(k[2:])[48:80]: decode_str(v)
        for k, v in get_all("SubtensorModule", "IdentitiesV2", at) if v
    }
    child_raw = get_all("SubtensorModule", "ChildKeys", at)
    child_take_raw = get_all("SubtensorModule", "ChildkeyTake", at)

    subnets = sorted(k for k in sn_owner if k > 0)
    keys_pref = skey("SubtensorModule", "Keys")
    needed_uid_keys = []
    sn_div_uids = {}
    for n in subnets:
        dvec = decode_vec_u16(divs_raw[n]) if n in divs_raw else []
        tot = sum(dvec)
        nz = [(u, d) for u, d in enumerate(dvec) if d > 0]
        sn_div_uids[n] = (tot, nz)
        for u, _ in nz:
            needed_uid_keys.append(keys_pref + struct.pack("<HH", n, u).hex())

    uid_hk = {}
    for i in range(0, len(needed_uid_keys), 500):
        for k, v in rpc("state_queryStorageAt", [needed_uid_keys[i:i + 500], at])[0]["changes"]:
            if v:
                n, u = struct.unpack("<HH", bytes.fromhex(k[-8:]))
                uid_hk[(n, u)] = bytes.fromhex(v[2:])

    # Parse ChildKeys
    child_map = collections.defaultdict(list)
    all_hks = set(uid_hk.values())
    for k, v in child_raw:
        if not v:
            continue
        kb = bytes.fromhex(k[2:])
        phk = kb[48:80]
        net = struct.unpack("<H", kb[80:82])[0]
        vb = bytes.fromhex(v[2:])
        ln, pos = read_compact(vb, 0)
        ents = []
        for _ in range(ln):
            prop = struct.unpack_from("<Q", vb, pos)[0]
            pos += 8
            chk = vb[pos:pos + 32]
            pos += 32
            ents.append((prop / float(0xFFFFFFFFFFFFFFFF), chk))
            all_hks.add(chk)
        if ents:
            child_map[(phk, net)] = ents
            all_hks.add(phk)

    # Parse Root (SN0) validators & stakes
    pref_sn0 = skey("SubtensorModule", "Keys") + "0000"
    k0 = rpc("state_getKeysPaged", [pref_sn0, 1000, None, at]) or []
    root_hks = [bytes.fromhex(v[2:]) for _, v in rpc("state_queryStorageAt", [k0, at])[0]["changes"] if v]
    all_hks.update(root_hks)

    tha_pref = skey("SubtensorModule", "TotalHotkeyAlpha")
    del_pref = skey("SubtensorModule", "Delegates")
    root_stake = {}
    root_take = {}
    for k, v in rpc("state_queryStorageAt", [[tha_pref + blake128_concat(h) + "0000" for h in root_hks], at])[0]["changes"]:
        if v:
            root_stake[bytes.fromhex(k[2:])[48:80]] = int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9
    for k, v in rpc("state_queryStorageAt", [[del_pref + blake128_concat(h) for h in root_hks], at])[0]["changes"]:
        hkb = bytes.fromhex(k[2:])[48:80]
        root_take[hkb] = (int.from_bytes(bytes.fromhex(v[2:]), "little") / 65535.0 * 100.0) if v else 18.0
    tot_root_stake = sum(root_stake.values())

    # Resolve Owner(hk) -> coldkey
    own_pref = skey("SubtensorModule", "Owner")
    hk_list = list(all_hks)
    hk_ck = {}
    for i in range(0, len(hk_list), 500):
        q = [own_pref + blake128_concat(h) for h in hk_list[i:i + 500]]
        for k, v in rpc("state_queryStorageAt", [q, at])[0]["changes"]:
            if v:
                hk_ck[bytes.fromhex(k[2:])[48:80]] = bytes.fromhex(v[2:])

    # Parse ChildkeyTake distribution
    ck_takes = [int.from_bytes(bytes.fromhex(v[2:]), "little") / 65535.0 * 100.0 for _, v in child_take_raw if v]
    ck_takes_nz = [t for t in ck_takes if t > 0.0]

    # 1. Per-subnet Nakamoto & owner self-validation
    nakamoto_hist = collections.Counter()
    per_subnet = []
    owner_ge50_cnt = 0
    owner_ge10_cnt = 0
    nk1_em_tao = 0.0
    tot_em_tao = 0.0
    owner_ge50_em_tao = 0.0

    # Root TAO delegated directly to SubnetOwner per subnet
    owner_child_root_tao = collections.defaultdict(float)
    external_child_root_tao = collections.defaultdict(float)
    for (phk, net), ents in child_map.items():
        rst = root_stake.get(phk, 0.0)
        if rst <= 0 or net == 0:
            continue
        pck = hk_ck.get(phk, phk)
        for frac, chk in ents:
            cck = hk_ck.get(chk, chk)
            if cck != pck:
                external_child_root_tao[net] += rst * frac
            if cck == sn_owner.get(net):
                owner_child_root_tao[net] += rst * frac

    for n in subnets:
        tot, nz = sn_div_uids[n]
        if tot == 0:
            continue
        ck_div = collections.Counter()
        for u, d in nz:
            hk = uid_hk.get((n, u))
            ck = hk_ck.get(hk, hk)
            ck_div[ck] += d / tot
        ranked = ck_div.most_common()
        cum = 0.0
        nk = 0
        for _, f in ranked:
            cum += f
            nk += 1
            if cum >= 0.50:
                break
        nakamoto_hist[nk] += 1
        own_ck = sn_owner.get(n)
        own_share = ck_div.get(own_ck, 0.0)
        em_day = stao_em.get(n, 0.0)
        tot_em_tao += em_day
        if nk == 1:
            nk1_em_tao += em_day
        if own_share >= 0.50:
            owner_ge50_cnt += 1
            owner_ge50_em_tao += em_day
        if own_share >= 0.10:
            owner_ge10_cnt += 1
        top2 = [
            {
                "coldkey": ss58(c),
                "identity": ids.get(c, ""),
                "is_subnet_owner": (c == own_ck),
                "dividend_share_pct": round(f * 100.0, 2),
            }
            for c, f in ranked[:2]
        ]
        per_subnet.append({
            "netuid": n,
            "name": sn_names.get(n, f"SN{n}"),
            "tao_in_emission_day": round(em_day, 2),
            "active_validator_coldkeys": len(ranked),
            "nakamoto_coefficient": nk,
            "top1_validator_share_pct": round(ranked[0][1] * 100.0, 2),
            "owner_coldkey_dividend_share_pct": round(own_share * 100.0, 2),
            "root_tao_delegated_to_owner": round(owner_child_root_tao.get(n, 0.0), 1),
            "root_share_delegated_to_owner_pct": round(owner_child_root_tao.get(n, 0.0) / tot_root_stake * 100.0, 2),
            "external_root_tao_delegated": round(external_child_root_tao.get(n, 0.0), 1),
            "top2_validators": top2,
        })

    # 2. Top-10 Root validators' self vs external vs to-SubnetOwner outsourcing
    top10_root = []
    for phk, rst in sorted(root_stake.items(), key=lambda x: -x[1])[:10]:
        pck = hk_ck.get(phk, phk)
        self_sn = 0
        ext_sn = 0
        own_sn = 0
        for net in subnets:
            ents = child_map.get((phk, net), [])
            if not ents:
                continue
            self_f = sum(f for f, c in ents if hk_ck.get(c, c) == pck)
            ext_f = sum(f for f, c in ents if hk_ck.get(c, c) != pck)
            own_f = sum(f for f, c in ents if hk_ck.get(c, c) == sn_owner.get(net))
            if self_f > 0.5:
                self_sn += 1
            if ext_f > 0.5:
                ext_sn += 1
            if own_f > 0.01:
                own_sn += 1
        top10_root.append({
            "identity": ids.get(pck, ""),
            "coldkey": ss58(pck),
            "root_tao": round(rst, 1),
            "root_share_pct": round(rst / tot_root_stake * 100.0, 2),
            "delegate_take_pct": round(root_take.get(phk, 18.0), 2),
            "same_coldkey_self_childkey_subnets": self_sn,
            "external_outsourced_gt50_subnets": ext_sn,
            "direct_to_subnet_owner_subnets": own_sn,
        })

    per_subnet_by_em = sorted(per_subnet, key=lambda r: -r["tao_in_emission_day"])
    per_subnet_by_owner_root = sorted(per_subnet, key=lambda r: -r["root_tao_delegated_to_owner"])
    nk3_subnets = [r for r in per_subnet if r["nakamoto_coefficient"] >= 3]

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_validator_nakamoto_and_childkeys_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_live_block": head,
        "summary": {
            "active_subnets_audited": len(per_subnet),
            "total_childkeys_storage_entries": len(child_raw),
            "nakamoto_histogram": {str(k): v for k, v in sorted(nakamoto_hist.items())},
            "nakamoto_eq_1_subnets": nakamoto_hist[1],
            "nakamoto_eq_1_pct": round(nakamoto_hist[1] / len(per_subnet) * 100.0, 2),
            "nakamoto_le_2_subnets": nakamoto_hist[1] + nakamoto_hist[2],
            "nakamoto_le_2_pct": round((nakamoto_hist[1] + nakamoto_hist[2]) / len(per_subnet) * 100.0, 2),
            "nakamoto_le_3_subnets": sum(v for k, v in nakamoto_hist.items() if k <= 3),
            "nakamoto_ge_4_subnets": sum(v for k, v in nakamoto_hist.items() if k >= 4),
            "nakamoto_eq_1_emission_share_pct": round(nk1_em_tao / tot_em_tao * 100.0, 2) if tot_em_tao else 0.0,
            "owner_coldkey_ge_50pct_dividends_subnets": owner_ge50_cnt,
            "owner_coldkey_ge_50pct_dividends_pct": round(owner_ge50_cnt / len(per_subnet) * 100.0, 2),
            "owner_coldkey_ge_50pct_emission_share_pct": round(owner_ge50_em_tao / tot_em_tao * 100.0, 2) if tot_em_tao else 0.0,
            "owner_coldkey_ge_10pct_dividends_subnets": owner_ge10_cnt,
            "owner_coldkey_ge_10pct_dividends_pct": round(owner_ge10_cnt / len(per_subnet) * 100.0, 2),
            "subnets_with_any_root_delegated_to_owner": sum(1 for r in per_subnet if r["root_tao_delegated_to_owner"] > 0),
            "subnets_with_ge_50pct_root_delegated_to_owner": sum(1 for r in per_subnet if r["root_share_delegated_to_owner_pct"] >= 50.0),
            "childkey_take_entries": len(ck_takes),
            "childkey_take_nonzero_entries": len(ck_takes_nz),
            "childkey_take_avg_nonzero_pct": round(sum(ck_takes_nz) / len(ck_takes_nz), 2) if ck_takes_nz else 0.0,
            "childkey_take_max_pct": round(max(ck_takes), 2) if ck_takes else 0.0,
        },
        "top_10_root_validators_childkey_outsourcing": top10_root,
        "top_15_subnets_by_emission": per_subnet_by_em[:15],
        "top_15_subnets_by_root_delegated_to_owner": per_subnet_by_owner_root[:15],
        "highest_nakamoto_subnets_ge_3": nk3_subnets,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    s = result["summary"]
    print(f"Saved -> {OUT} in {elapsed}s")
    print(
        f"Nakamoto ({s['active_subnets_audited']} SNs): NK=1: {s['nakamoto_eq_1_subnets']} ({s['nakamoto_eq_1_pct']}%, "
        f"{s['nakamoto_eq_1_emission_share_pct']}% of emissions) | NK<=2: {s['nakamoto_le_2_subnets']} ({s['nakamoto_le_2_pct']}%) | "
        f"NK<=3: {s['nakamoto_le_3_subnets']} | NK>=4: {s['nakamoto_ge_4_subnets']}"
    )
    print(
        f"SubnetOwner self-validation (strict lower bound): >=50% on {s['owner_coldkey_ge_50pct_dividends_subnets']}/{s['active_subnets_audited']} "
        f"({s['owner_coldkey_ge_50pct_dividends_pct']}%) | >=10% on {s['owner_coldkey_ge_10pct_dividends_subnets']}/{s['active_subnets_audited']} | "
        f">=50% of ALL Root stake delegated to SubnetOwner on {s['subnets_with_ge_50pct_root_delegated_to_owner']} subnets"
    )
    print(
        f"ChildkeyTake: {s['childkey_take_nonzero_entries']}/{s['childkey_take_entries']} nonzero, "
        f"avg nonzero={s['childkey_take_avg_nonzero_pct']}%, max={s['childkey_take_max_pct']}%"
    )


if __name__ == "__main__":
    main()
