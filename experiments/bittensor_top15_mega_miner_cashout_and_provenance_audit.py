#!/usr/bin/env python3
"""
Audit #72 — Top-15 Global Miner Coldkeys ($46.88M/yr, 60.3% of Top-20 Miner Pool):
Exact Stake Retention, Decoded Recent Extrinsics, Birth-Funding Provenance & Cash-Out Trail Audit.

Executed at $0.00 spend against Finney Archive RPC (pure Python stdlib, lockstep batched RPC):
  1. For each of the Top-15 highest-paid global miner coldkeys from Audit #70:
     - Reads exact current free TAO balance, OwnedHotkeys, AutoStakeDestination, and exact
       AlphaV2 stake value (in TAO equiv) on its primary subnet -> computes `days_of_income_retained`.
     - Lockstep binary-searches Finney Archive RPC for the exact block of its most recent
       signed extrinsics (`nonce` and `nonce - 1`), decodes pallet::call + destination SS58 +
       TAO/Alpha amount (including inner calls inside Utility::batch/batch_all/force_batch).
     - Lockstep binary-searches Finney Archive RPC for the exact birth block where the coldkey
       first received TAO (`free > 0`), and decodes WHO funded it at birth (checking direct
       SubnetOwner funding and shared cross-subnet funders / cash-out destinations).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import time
import urllib.request

ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
ROOT = pathlib.Path(__file__).resolve().parent
IN_70 = ROOT / "results" / "bittensor_cross_subnet_miner_cartel_and_poa_liveness_audit.json"
OUT = ROOT / "results" / "bittensor_top15_mega_miner_cashout_and_provenance_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261

ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"

PALLETS = {
    0: "System",
    5: "Balances",
    7: "SubtensorModule",
    11: "Utility",
    12: "Sudo",
    13: "Multisig",
    14: "Preimage",
    15: "Scheduler",
    17: "Proxy",
    18: "Commitments",
    19: "AdminUtils",
    20: "Crowdloan",
    21: "SafeMode",
    22: "Swap",
    23: "MevShield",
}

BALANCES_CALLS = {
    0: "transfer_allow_death",
    2: "force_transfer",
    3: "transfer_keep_alive",
    4: "transfer_all",
}

UTILITY_CALLS = {
    0: "batch",
    1: "as_derivative",
    2: "batch_all",
    4: "force_batch",
    5: "with_weight",
}

SUBTENSOR_CALLS = {
    0: "set_weights",
    2: "add_stake",
    3: "remove_stake",
    4: "serve_axon",
    7: "burned_register",
    83: "unstake_all",
    84: "unstake_all_alpha",
    85: "move_stake",
    86: "transfer_stake",
    87: "swap_stake",
    88: "add_stake_limit",
    89: "remove_stake_limit",
    90: "swap_stake_limit",
    96: "commit_weights",
    97: "reveal_weights",
    98: "batch_reveal_weights",
    100: "batch_commit_weights",
    101: "recycle_alpha",
    102: "burn_alpha",
    103: "set_coldkey_auto_stake_hotkey",
}

PROXY_CALLS = {
    0: "proxy",
    1: "add_proxy",
    2: "remove_proxy",
    6: "proxy_announced",
}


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
                k = (rotl((k * P2) & M64, 31) * P1) & M64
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


def blake2_128_concat(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest() + data


def ss58_decode(addr: str) -> bytes:
    n = 0
    for ch in addr:
        n = n * 58 + ALPHABET.index(ch)
    return n.to_bytes(35, "big")[1:33]


def ss58_encode(pub: bytes, prefix: int = 42) -> str:
    data = bytes([prefix]) + pub
    ck = hashlib.blake2b(b"SS58PRE" + data, digest_size=64).digest()[:2]
    n = int.from_bytes(data + ck, "big")
    out = []
    while n > 0:
        n, r = divmod(n, 58)
        out.append(ALPHABET[r])
    for byte in data + ck:
        if byte == 0:
            out.append(ALPHABET[0])
        else:
            break
    return "".join(reversed(out))


def rpc_batch(calls: list[tuple[str, list]]) -> list:
    if not calls:
        return []
    payload = json.dumps(
        [{"jsonrpc": "2.0", "id": i + 1, "method": m, "params": p} for i, (m, p) in enumerate(calls)]
    ).encode()
    for att in range(8):
        try:
            req = urllib.request.Request(ARCHIVE_RPC, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                objs = json.loads(resp.read())
            by_id = {o["id"]: o for o in objs}
            out = []
            for i in range(len(calls)):
                o = by_id[i + 1]
                if "error" in o:
                    raise RuntimeError(f"RPC error {calls[i][0]}: {o['error']}")
                out.append(o["result"])
            time.sleep(0.55)
            return out
        except Exception as e:
            if att == 7:
                raise
            print(f"  [rpc retry {att+1}] {calls[0][0]} (n={len(calls)}): {e}", flush=True)
            time.sleep(2.0 * (att + 1))


def rpc(method: str, params=None):
    return rpc_batch([(method, params or [])])[0]


def decode_compact(b: bytes, off: int) -> tuple[int, int]:
    mode = b[off] & 3
    if mode == 0:
        return b[off] >> 2, off + 1
    if mode == 1:
        return struct.unpack_from("<H", b, off)[0] >> 2, off + 2
    if mode == 2:
        return struct.unpack_from("<I", b, off)[0] >> 2, off + 4
    nbytes = (b[off] >> 2) + 4
    return int.from_bytes(b[off + 1 : off + 1 + nbytes], "little"), off + 1 + nbytes


def decode_u64(h: str | None) -> int:
    if not h or h == "0x":
        return 0
    b = bytes.fromhex(h[2:])
    return int.from_bytes(b[:8], "little") if len(b) >= 8 else int.from_bytes(b, "little")


def decode_safefloat(h: str | None) -> float:
    if not h or h == "0x":
        return 0.0
    b = bytes.fromhex(h[2:])
    if len(b) >= 24:
        mant = int.from_bytes(b[:16], "little")
        exp = struct.unpack_from("<q", b, 16)[0]
        return mant * (2.0 ** exp)
    return 0.0


def parse_acct(raw: str | None) -> tuple[int, int]:
    if not raw or len(raw) < 2 + 32:
        return (0, 0)
    sb = bytes.fromhex(raw[2:])
    return struct.unpack_from("<I", sb, 0)[0], struct.unpack_from("<Q", sb, 16)[0]


def decode_call(raw: bytes, off: int) -> tuple[dict, int]:
    p = raw[off]
    c = raw[off + 1]
    off += 2
    pname = PALLETS.get(p, f"Pallet({p})")
    info: dict = {"pallet_id": p, "call_id": c, "pallet": pname}

    if p == 5:  # Balances
        cname = BALANCES_CALLS.get(c, f"call_{c}")
        info["call"] = cname
        if c in (0, 3) and off + 33 <= len(raw) and raw[off] == 0x00:
            dest = ss58_encode(raw[off + 1 : off + 33])
            off += 33
            amt, off = decode_compact(raw, off)
            info["dest"] = dest
            info["amount_tao"] = round(amt / 1e9, 4)
        elif c == 4 and off + 34 <= len(raw) and raw[off] == 0x00:
            dest = ss58_encode(raw[off + 1 : off + 33])
            keep_alive = bool(raw[off + 33])
            off += 34
            info["dest"] = dest
            info["keep_alive"] = keep_alive
    elif p == 7:  # SubtensorModule
        cname = SUBTENSOR_CALLS.get(c, f"call_{c}")
        info["call"] = cname
        if c in (2, 3) and off + 42 <= len(raw):  # add_stake / remove_stake(hotkey, netuid: u16, amount: u64)
            hk = ss58_encode(raw[off : off + 32])
            nid = struct.unpack_from("<H", raw, off + 32)[0]
            amt = struct.unpack_from("<Q", raw, off + 34)[0]
            off += 42
            info["hotkey"] = hk
            info["netuid"] = nid
            info["amount_rao_unit"] = round(amt / 1e9, 4)
        elif c in (88, 89) and off + 51 <= len(raw):  # add_stake_limit / remove_stake_limit(hotkey, netuid, amount, limit_price, allow_partial)
            hk = ss58_encode(raw[off : off + 32])
            nid = struct.unpack_from("<H", raw, off + 32)[0]
            amt = struct.unpack_from("<Q", raw, off + 34)[0]
            off += 51
            info["hotkey"] = hk
            info["netuid"] = nid
            info["amount_rao_unit"] = round(amt / 1e9, 4)
        elif c == 86 and off + 76 <= len(raw):  # transfer_stake(dest_coldkey, hotkey, origin_nid, dest_nid, alpha_amount)
            dest_ck = ss58_encode(raw[off : off + 32])
            hk = ss58_encode(raw[off + 32 : off + 64])
            onid = struct.unpack_from("<H", raw, off + 64)[0]
            dnid = struct.unpack_from("<H", raw, off + 66)[0]
            amt = struct.unpack_from("<Q", raw, off + 68)[0]
            off += 76
            info["dest_coldkey"] = dest_ck
            info["hotkey"] = hk
            info["origin_netuid"] = onid
            info["dest_netuid"] = dnid
            info["alpha_amount"] = round(amt / 1e9, 4)
        elif c == 85 and off + 76 <= len(raw):  # move_stake(origin_hk, dest_hk, onid, dnid, alpha)
            ohk = ss58_encode(raw[off : off + 32])
            dhk = ss58_encode(raw[off + 32 : off + 64])
            onid = struct.unpack_from("<H", raw, off + 64)[0]
            dnid = struct.unpack_from("<H", raw, off + 66)[0]
            amt = struct.unpack_from("<Q", raw, off + 68)[0]
            off += 76
            info["origin_hotkey"] = ohk
            info["dest_hotkey"] = dhk
            info["origin_netuid"] = onid
            info["dest_netuid"] = dnid
            info["alpha_amount"] = round(amt / 1e9, 4)
        elif c == 87 and off + 44 <= len(raw):  # swap_stake(hotkey, onid, dnid, alpha)
            hk = ss58_encode(raw[off : off + 32])
            onid = struct.unpack_from("<H", raw, off + 32)[0]
            dnid = struct.unpack_from("<H", raw, off + 34)[0]
            amt = struct.unpack_from("<Q", raw, off + 36)[0]
            off += 44
            info["hotkey"] = hk
            info["origin_netuid"] = onid
            info["dest_netuid"] = dnid
            info["alpha_amount"] = round(amt / 1e9, 4)
        elif c in (101, 102) and off + 42 <= len(raw):  # recycle_alpha / burn_alpha(hotkey, amount, netuid)
            hk = ss58_encode(raw[off : off + 32])
            amt = struct.unpack_from("<Q", raw, off + 32)[0]
            nid = struct.unpack_from("<H", raw, off + 40)[0]
            off += 42
            info["hotkey"] = hk
            info["alpha_amount"] = round(amt / 1e9, 4)
            info["netuid"] = nid
        elif c in (83, 84) and off + 32 <= len(raw):
            info["hotkey"] = ss58_encode(raw[off : off + 32])
            off += 32
    elif p == 11:  # Utility
        cname = UTILITY_CALLS.get(c, f"call_{c}")
        info["call"] = cname
        if c in (0, 2, 4):
            cnt, off = decode_compact(raw, off)
            info["batch_len"] = cnt
            inner_summary = []
            dests = set()
            total_alpha = 0.0
            total_tao = 0.0
            for _ in range(min(cnt, 50)):
                if off + 2 > len(raw):
                    break
                sub, new_off = decode_call(raw, off)
                inner_summary.append(f"{sub['pallet']}::{sub.get('call', sub['call_id'])}")
                if "dest" in sub:
                    dests.add(sub["dest"])
                if "dest_coldkey" in sub:
                    dests.add(sub["dest_coldkey"])
                if "alpha_amount" in sub:
                    total_alpha += sub["alpha_amount"]
                if "amount_tao" in sub:
                    total_tao += sub["amount_tao"]
                if new_off == off:
                    break
                off = new_off
            info["inner_calls_sample"] = inner_summary[:6]
            info["unique_dests_count"] = len(dests)
            info["dests_sample"] = sorted(dests)[:5]
            if total_alpha:
                info["total_batch_alpha"] = round(total_alpha, 2)
            if total_tao:
                info["total_batch_tao"] = round(total_tao, 4)
    elif p == 17:  # Proxy
        info["call"] = PROXY_CALLS.get(c, f"call_{c}")
    else:
        info["call"] = f"call_{c}"
    return info, off


def parse_extrinsic(ex_hex: str) -> dict | None:
    raw = bytes.fromhex(ex_hex[2:])
    _, off = decode_compact(raw, 0)
    ver = raw[off]
    if not (ver & 0x80):
        return None
    off += 1
    if raw[off] != 0x00:
        return None
    signer_pub = raw[off + 1 : off + 33]
    signer = ss58_encode(signer_pub)
    off += 33
    sig_type = raw[off]
    off += 1 + (65 if sig_type == 2 else 64)
    off += 1 if raw[off] == 0x00 else 2
    nonce, off = decode_compact(raw, off)
    tip, off = decode_compact(raw, off)
    # CheckMetadataHash (present on modern Finney runtimes >= v200+ as 1 byte 0x00/0x01; handle older blocks gracefully)
    if off < len(raw) and raw[off] in (0, 1) and off + 2 < len(raw) and raw[off + 1] in PALLETS:
        off += 1
    call_info, _ = decode_call(raw, off)
    return {"signer": signer, "signer_pub": signer_pub, "nonce": nonce, "call": call_info}


def main():
    t0 = time.time()
    d70 = json.loads(IN_70.read_text())
    top15 = d70["cross_subnet_miner_cartel"]["top20_global_miner_coldkeys"][:15]
    tao_usd = d70["tao_usd_oracle"]

    head_bh = rpc("chain_getFinalizedHead")
    head = int(rpc("chain_getHeader", [head_bh])["number"], 16)
    print(f"Finney head block {head} | Auditing Top-15 global miner coldkeys...", flush=True)

    p_sys = pref("System", "Account")
    p_sown = pref("SubtensorModule", "SubnetOwner")
    p_ohks = pref("SubtensorModule", "OwnedHotkeys")
    p_auto = pref("SubtensorModule", "AutoStakeDestination")
    p_av2 = pref("SubtensorModule", "AlphaV2")
    p_tha = pref("SubtensorModule", "TotalHotkeyAlpha")
    p_ths = pref("SubtensorModule", "TotalHotkeySharesV2")
    p_stao = pref("SubtensorModule", "SubnetTAO")
    p_sain = pref("SubtensorModule", "SubnetAlphaIn")
    p_mb = pref("SubtensorModule", "MinerBurned")

    # 1. Fetch initial state for all 15 coldkeys + their subnets in 1 query
    items = []
    qkeys = []
    for r in top15:
        ck = r["coldkey"]
        ck_pub = ss58_decode(ck)
        sn_label = list(r["subnets"].keys())[0]
        nid = int(sn_label.split(":")[0][2:])
        nh = struct.pack("<H", nid).hex()
        items.append({
            "rank": r["rank"],
            "coldkey": ck,
            "pub": ck_pub,
            "subnet": sn_label,
            "netuid": nid,
            "daily_tao": r["daily_tao"],
            "annual_usd": r["annual_usd"],
            "pct_top20_miners": r["pct_of_top20_miners"],
            "k_sys": p_sys + blake2_128_concat(ck_pub).hex(),
            "k_ohks": p_ohks + blake2_128_concat(ck_pub).hex(),
            "k_auto": p_auto + blake2_128_concat(ck_pub).hex() + nh,
            "k_sown": p_sown + nh,
            "k_stao": p_stao + nh,
            "k_sain": p_sain + nh,
            "k_mb": p_mb + nh,
        })
        qkeys.extend([items[-1][k] for k in ("k_sys", "k_ohks", "k_auto", "k_sown", "k_stao", "k_sain", "k_mb")])

    vals = dict(rpc("state_queryStorageAt", [list(set(qkeys)), head_bh])[0]["changes"])

    # Compute exact current Alpha stake on each coldkey's primary subnet (+ Root SN0)
    stake_keys = []
    for it in items:
        nonce, free = parse_acct(vals.get(it["k_sys"]))
        it["nonce_now"] = nonce
        it["free_tao_now"] = round(free / 1e9, 4)
        sown_raw = vals.get(it["k_sown"])
        it["subnet_owner"] = ss58_encode(bytes.fromhex(sown_raw[2:])) if sown_raw and len(sown_raw) == 66 else None
        st = decode_u64(vals.get(it["k_stao"])) / 1e9
        ai = decode_u64(vals.get(it["k_sain"])) / 1e9
        it["alpha_price_tao"] = (st / ai) if ai > 0 else 0.0
        it["subnet_miner_burned_pct"] = round(decode_u64(vals.get(it["k_mb"])) / 1e9 * 100.0, 4)

        hks = []
        oh_raw = vals.get(it["k_ohks"])
        if oh_raw and oh_raw != "0x":
            ob = bytes.fromhex(oh_raw[2:])
            cnt, off = decode_compact(ob, 0)
            for _ in range(cnt):
                if off + 32 <= len(ob):
                    hks.append(ob[off : off + 32])
                    off += 32
        auto_raw = vals.get(it["k_auto"])
        if auto_raw and len(auto_raw) == 66:
            apub = bytes.fromhex(auto_raw[2:])
            if apub not in hks:
                hks.append(apub)
            it["auto_stake_dest"] = ss58_encode(apub)
        else:
            it["auto_stake_dest"] = None
        it["owned_hotkeys_count"] = len(hks)
        it["hk_pubs"] = hks
        nh = struct.pack("<H", it["netuid"]).hex()
        ck_h = blake2_128_concat(it["pub"]).hex()
        for hpub in hks:
            hk_h = blake2_128_concat(hpub).hex()
            stake_keys.append(p_av2 + hk_h + ck_h + nh)
            stake_keys.append(p_av2 + hk_h + ck_h + "0000")
            stake_keys.append(p_tha + hk_h + nh)
            stake_keys.append(p_ths + hk_h + nh)
            stake_keys.append(p_tha + hk_h + "0000")
            stake_keys.append(p_ths + hk_h + "0000")

    svals = {}
    uniq_sk = list(set(stake_keys))
    for i in range(0, len(uniq_sk), 400):
        svals.update(dict(rpc("state_queryStorageAt", [uniq_sk[i : i + 400], head_bh])[0]["changes"]))

    for it in items:
        nh = struct.pack("<H", it["netuid"]).hex()
        ck_h = blake2_128_concat(it["pub"]).hex()
        sub_alpha = 0.0
        root_tao = 0.0
        for hpub in it["hk_pubs"]:
            hk_h = blake2_128_concat(hpub).hex()
            sh = decode_safefloat(svals.get(p_av2 + hk_h + ck_h + nh))
            tsh = decode_safefloat(svals.get(p_ths + hk_h + nh))
            tal = decode_u64(svals.get(p_tha + hk_h + nh)) / 1e9
            if sh > 0 and tsh > 0:
                sub_alpha += sh * (tal / tsh)
            rsh = decode_safefloat(svals.get(p_av2 + hk_h + ck_h + "0000"))
            rtsh = decode_safefloat(svals.get(p_ths + hk_h + "0000"))
            rtal = decode_u64(svals.get(p_tha + hk_h + "0000")) / 1e9
            if rsh > 0 and rtsh > 0:
                root_tao += rsh * (rtal / rtsh)
        sub_tao_eq = sub_alpha * it["alpha_price_tao"]
        it["current_subnet_alpha"] = round(sub_alpha, 2)
        it["current_subnet_alpha_tao_equiv"] = round(sub_tao_eq, 2)
        it["current_root_stake_tao"] = round(root_tao, 2)
        it["days_of_income_retained_in_subnet_alpha"] = round(sub_tao_eq / it["daily_tao"], 2) if it["daily_tao"] > 0 else 0.0

    # 2. Lockstep batched binary search for latest extrinsic block (nonce_now) AND birth block (first free>0 or nonce>0)
    print("Lockstep binary searching latest-tx & birth blocks for all 15 coldkeys...", flush=True)
    bh_cache: dict[int, str] = {head: head_bh}

    def fetch_bhs(bnums: list[int]):
        missing = sorted(set(b for b in bnums if b not in bh_cache))
        for i in range(0, len(missing), 20):
            chunk = missing[i : i + 20]
            res = rpc_batch([("chain_getBlockHash", [b]) for b in chunk])
            for b, h in zip(chunk, res):
                bh_cache[b] = h

    def lockstep_bsearch(tag: str, targets: list[dict], lo_init: int, hi_init: int, pred_fn) -> list[int]:
        los = [lo_init for _ in targets]
        his = [hi_init for _ in targets]
        for step in range(25):
            active = [i for i in range(len(targets)) if los[i] < his[i]]
            if not active:
                break
            mids = {i: (los[i] + his[i]) // 2 for i in active}
            fetch_bhs(list(mids.values()))
            calls = [("state_getStorage", [targets[i]["k_sys"], bh_cache[mids[i]]]) for i in active]
            res = rpc_batch(calls)
            for idx, raw in zip(active, res):
                nonce, free = parse_acct(raw)
                if pred_fn(targets[idx], nonce, free):
                    his[idx] = mids[idx]
                else:
                    los[idx] = mids[idx] + 1
            if step % 6 == 0 or len(active) <= 3:
                print(f"  [{tag}] step {step}: active={len(active)} span_max={max(his[i]-los[i] for i in active)}", flush=True)
        return los

    # Latest tx block (search last 400k blocks ~ 55 days first; all active miners tx recently)
    last_blocks = lockstep_bsearch("latest_tx", items, max(1, head - 400000), head, lambda it, n, f: n >= it["nonce_now"])
    # Previous tx block (nonce_now - 1)
    prev_blocks = lockstep_bsearch("prev_tx", items, max(1, head - 400000), head, lambda it, n, f: n >= max(1, it["nonce_now"] - 1))
    # Birth block (first block since genesis where account exists: free > 0 or nonce > 0)
    birth_blocks = lockstep_bsearch("birth_blk", items, 1, head, lambda it, n, f: (f > 0 or n > 0))

    # Fetch all unique blocks needed (latest, prev, birth)
    needed_blks = sorted(set(last_blocks + prev_blocks + birth_blocks))
    print(f"Fetching {len(needed_blks)} exact blocks to decode extrinsics & birth funders...", flush=True)
    fetch_bhs(needed_blks)
    blk_data: dict[int, dict] = {}
    for i in range(0, len(needed_blks), 10):
        chunk = needed_blks[i : i + 10]
        res = rpc_batch([("chain_getBlock", [bh_cache[b]]) for b in chunk])
        for b, bd in zip(chunk, res):
            blk_data[b] = bd

    all_dests_map: dict[str, list[str]] = {}
    all_funders_map: dict[str, list[str]] = {}

    results_list = []
    for idx, it in enumerate(items):
        lb = last_blocks[idx]
        pb = prev_blocks[idx]
        bb = birth_blocks[idx]

        def find_signer_exts(bnum: int) -> list[dict]:
            out = []
            for ei, ex_hex in enumerate(blk_data[bnum]["block"]["extrinsics"]):
                pe = parse_extrinsic(ex_hex)
                if pe and pe["signer"] == it["coldkey"]:
                    out.append({"ext_idx": ei, "block": bnum, "nonce": pe["nonce"], "call": pe["call"]})
            return out

        def find_birth_funders(bnum: int) -> list[dict]:
            out = []
            for ei, ex_hex in enumerate(blk_data[bnum]["block"]["extrinsics"]):
                pe = parse_extrinsic(ex_hex)
                if not pe:
                    continue
                c = pe["call"]
                if c.get("dest") == it["coldkey"] or c.get("dest_coldkey") == it["coldkey"] or it["coldkey"] in c.get("dests_sample", []):
                    out.append({
                        "ext_idx": ei,
                        "block": bnum,
                        "funder": pe["signer"],
                        "is_subnet_owner": pe["signer"] == it["subnet_owner"],
                        "call": f"{c['pallet']}::{c.get('call')}",
                        "amount_tao": c.get("amount_tao"),
                        "alpha_amount": c.get("alpha_amount"),
                    })
            return out

        last_exts = find_signer_exts(lb)
        prev_exts = find_signer_exts(pb) if pb != lb else []
        birth_funders = find_birth_funders(bb)

        for e in last_exts + prev_exts:
            c = e["call"]
            for d in ([c["dest"]] if "dest" in c else []) + ([c["dest_coldkey"]] if "dest_coldkey" in c else []) + c.get("dests_sample", []):
                all_dests_map.setdefault(d, []).append(f"#{it['rank']}:{it['subnet']}")
        for bf in birth_funders:
            all_funders_map.setdefault(bf["funder"], []).append(f"#{it['rank']}:{it['subnet']}")

        results_list.append({
            "rank": it["rank"],
            "subnet": it["subnet"],
            "netuid": it["netuid"],
            "coldkey": it["coldkey"],
            "daily_tao": it["daily_tao"],
            "annual_usd": it["annual_usd"],
            "pct_of_top20_miner_pool": it["pct_top20_miners"],
            "subnet_owner": it["subnet_owner"],
            "subnet_miner_burned_pct": it["subnet_miner_burned_pct"],
            "nonce_now": it["nonce_now"],
            "free_tao_now": it["free_tao_now"],
            "owned_hotkeys_count": it["owned_hotkeys_count"],
            "auto_stake_dest": it["auto_stake_dest"],
            "current_subnet_alpha": it["current_subnet_alpha"],
            "current_subnet_alpha_tao_equiv": it["current_subnet_alpha_tao_equiv"],
            "current_root_stake_tao": it["current_root_stake_tao"],
            "days_of_income_retained_in_subnet_alpha": it["days_of_income_retained_in_subnet_alpha"],
            "latest_tx_block": lb,
            "latest_tx_age_days": round((head - lb) / 7200.0, 2),
            "latest_extrinsics": last_exts,
            "prev_tx_block": pb,
            "prev_extrinsics": prev_exts,
            "birth_block": bb,
            "account_age_days": round((head - bb) / 7200.0, 1),
            "birth_funders": birth_funders,
        })

    shared_dests = {k: sorted(set(v)) for k, v in all_dests_map.items() if len(set(v)) >= 2}
    shared_funders = {k: sorted(set(v)) for k, v in all_funders_map.items() if len(set(v)) >= 2}
    owner_funded = [r for r in results_list if any(bf["is_subnet_owner"] for bf in r["birth_funders"])]

    # Profile all notable counterparty addresses (birth funders + cashout destinations)
    watch_addrs = set(all_dests_map.keys()) | set(all_funders_map.keys())
    p_id = pref("SubtensorModule", "IdentitiesV2")
    pkeys = []
    for a in sorted(watch_addrs):
        pub = ss58_decode(a)
        pkeys.append(p_sys + blake2_128_concat(pub).hex())
        pkeys.append(p_id + blake2_128_concat(pub).hex())
    pvals = {}
    for i in range(0, len(pkeys), 400):
        pvals.update(dict(rpc("state_queryStorageAt", [pkeys[i : i + 400], head_bh])[0]["changes"]))
    profiles = {}
    for a in sorted(watch_addrs):
        pub = ss58_decode(a)
        n, f = parse_acct(pvals.get(p_sys + blake2_128_concat(pub).hex()))
        idraw = pvals.get(p_id + blake2_128_concat(pub).hex())
        idtxt = ""
        if idraw:
            idtxt = "".join(
                ch if 32 <= ord(ch) < 127 else " "
                for ch in bytes.fromhex(idraw[2:]).decode("utf-8", errors="ignore")
            ).strip()[:80]
        profiles[a] = {"nonce": n, "free_tao": round(f / 1e9, 4), "identity": idtxt}

    summary = {
        "top15_total_daily_tao": round(sum(r["daily_tao"] for r in results_list), 2),
        "top15_total_annual_usd": round(sum(r["annual_usd"] for r in results_list), 0),
        "top15_share_of_top20_miner_pool_pct": round(sum(r["pct_of_top20_miner_pool"] for r in results_list), 2),
        "median_days_of_income_retained_in_subnet_alpha": round(
            sorted(r["days_of_income_retained_in_subnet_alpha"] for r in results_list)[len(results_list) // 2], 2
        ),
        "coldkeys_holding_lt_1_day_of_income": sum(1 for r in results_list if r["days_of_income_retained_in_subnet_alpha"] < 1.0),
        "coldkeys_holding_lt_7_days_of_income": sum(1 for r in results_list if r["days_of_income_retained_in_subnet_alpha"] < 7.0),
        "coldkeys_holding_zero_root_stake": sum(1 for r in results_list if r["current_root_stake_tao"] < 1.0),
        "directly_funded_at_birth_by_subnet_owner_count": len(owner_funded),
        "directly_funded_at_birth_by_subnet_owner": [f"#{r['rank']} {r['subnet']} ({r['coldkey'][:12]}..)" for r in owner_funded],
        "shared_cashout_destinations_across_top15": shared_dests,
        "shared_birth_funders_across_top15": shared_funders,
        "total_subnet_alpha_tao_equiv_held_by_top15": round(sum(r["current_subnet_alpha_tao_equiv"] for r in results_list), 2),
        "reaped_zero_nonce_cashout_dests_count": sum(
            1
            for r in results_list
            for e in r["latest_extrinsics"]
            if "dest" in e["call"]
            and profiles.get(e["call"]["dest"], {}).get("nonce") == 0
            and profiles.get(e["call"]["dest"], {}).get("free_tao") == 0.0
        ),
    }

    out_obj = {
        "audit_name": "Bittensor Top-15 Global Miner Coldkeys ($46.9M/yr) Stake Retention, Decoded Cash-Out & Birth-Funding Provenance Audit",
        "audit_number": 72,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "finney_head_block": head,
        "tao_usd_oracle": tao_usd,
        "summary": summary,
        "top15_coldkeys": results_list,
        "notable_counterparty_profiles": profiles,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"\nWrote {OUT} in {out_obj['elapsed_seconds']}s")
    print(json.dumps(summary, indent=2))
    print("\n=== PER-COLDKEY BREAKDOWN ===")
    for r in results_list:
        le = r["latest_extrinsics"][0]["call"] if r["latest_extrinsics"] else {}
        bf = r["birth_funders"][0] if r["birth_funders"] else {}
        print(
            f"#{r['rank']:2d} {r['subnet']:14s} | ${r['annual_usd']/1e6:5.2f}M/yr | "
            f"held={r['current_subnet_alpha_tao_equiv']:8.1f} TAO ({r['days_of_income_retained_in_subnet_alpha']:5.2f}d) | "
            f"root={r['current_root_stake_tao']:7.1f} | age={r['account_age_days']:5.1f}d | "
            f"last={le.get('pallet','?')}::{le.get('call','?')} | "
            f"funder={str(bf.get('funder','?'))[:12]} (owner={bf.get('is_subnet_owner', False)})"
        )


if __name__ == "__main__":
    main()
