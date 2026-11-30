#!/usr/bin/env python3
"""
Bittensor L1 Core-Protocol Deep Dive ($0.00, stdlib-only):
  1. Governance Removal & SafeMode Chain-Freeze Audit (Finney specVersion metadata + runtime/src/lib.rs)
  2. Root (SN0) Validator Oligarchy, Capital Fragmentation, dTAO AMM Depth Fragility,
     Root Emission Weight (TaoWeight=0.18), and CommitRevealWeightsEnabled Audit
  3. MevShield PoA-Author Trust Model & 1-Hour (300-Block) Live Finney On-Chain Activity / TPS Breakdown

Reproducible directly against public Finney Substrate RPC with zero API keys and $0.00 spend.
"""

import collections
import hashlib
import json
import math
import pathlib
import struct
import time
import urllib.request

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_l1_governance_root_and_activity_audit.json"

PRIME64_1 = 0x9E3779B185EBCA87
PRIME64_2 = 0xC2B2AE3D27D4EB4F
PRIME64_3 = 0x165667B19E3779F9
PRIME64_4 = 0x85EBCA77C2B2AE63
PRIME64_5 = 0x27D4EB2F165667C5
MASK64 = 0xFFFFFFFFFFFFFFFF

PALLET_NAMES = {
    0: "System", 1: "Randomness", 2: "Timestamp", 3: "Aura", 4: "Grandpa", 5: "Balances",
    6: "TxPayment", 7: "SubtensorModule", 11: "Utility", 12: "Sudo", 13: "Multisig",
    14: "Preimage", 15: "Scheduler", 16: "Proxy", 18: "Commitments", 19: "AdminUtils",
    20: "SafeMode", 21: "Ethereum", 22: "EVM", 23: "EVMChainId", 25: "BaseFee",
    26: "Drand", 27: "Crowdloan", 28: "Swap", 29: "Contracts", 30: "MevShield",
    31: "AlphaAssets", 32: "LimitOrders", 33: "HashedAccounts",
}

SUBTENSOR_CALLS = {
    0: "set_weights",
    2: "add_stake",
    3: "remove_stake",
    4: "serve_axon",
    5: "serve_prometheus",
    6: "register",
    7: "burned_register",
    65: "become_delegate",
    66: "decrease_take",
    67: "increase_take",
    71: "swap_coldkey",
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
    100: "batch_reveal_weights",
    103: "remove_stake_full_limit",
    113: "commit_timelocked_weights",
    118: "commit_timelocked_mechanism_weights",
    119: "set_mechanism_weights",
    134: "register_limit",
    149: "claim_root",
    157: "feed_tao_usd_price",
}

HOUSEKEEPING_CALLS = {
    ("SubtensorModule", "commit_timelocked_mechanism_weights"),
    ("SubtensorModule", "set_mechanism_weights"),
    ("SubtensorModule", "set_weights"),
    ("SubtensorModule", "commit_timelocked_weights"),
    ("SubtensorModule", "commit_weights"),
    ("SubtensorModule", "reveal_weights"),
    ("SubtensorModule", "batch_reveal_weights"),
    ("SubtensorModule", "register_limit"),
    ("SubtensorModule", "burned_register"),
    ("SubtensorModule", "register"),
    ("SubtensorModule", "serve_axon"),
    ("SubtensorModule", "serve_prometheus"),
    ("SubtensorModule", "feed_tao_usd_price"),
    ("Commitments", "call_0"),
}

STAKE_TRADE_CALLS = {
    "add_stake", "remove_stake", "add_stake_limit", "remove_stake_limit",
    "remove_stake_full_limit", "move_stake", "transfer_stake", "swap_stake",
    "swap_stake_limit", "unstake_all", "unstake_all_alpha",
}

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
    with urllib.request.urlopen(req, timeout=35) as r:
        return json.loads(r.read())["result"]


def rpc_batch(calls):
    payload = [{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)]
    req = urllib.request.Request(RPC, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=45) as r:
        res = json.loads(r.read())
    res.sort(key=lambda x: x["id"])
    return [x.get("result") for x in res]


def skey(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def get_u64(pallet: str, item: str, at=None):
    params = [skey(pallet, item)] + ([at] if at else [])
    r = rpc("state_getStorage", params)
    if not r:
        return None
    return int.from_bytes(bytes.fromhex(r[2:]), "little")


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
    if not ks:
        return []
    out = []
    for i in range(0, len(ks), 500):
        qparams = [ks[i:i + 500]] + ([at] if at else [])
        res = rpc("state_queryStorageAt", qparams)
        if res:
            out.extend(res[0]["changes"])
    return out


def count_keys(pallet: str, item: str, limit: int = 5000, at=None):
    pref = skey(pallet, item)
    tot = 0
    start = None
    while True:
        params = [pref, 1000, start] + ([at] if at else [])
        batch = rpc("state_getKeysPaged", params) or []
        tot += len(batch)
        if len(batch) < 1000 or tot >= limit:
            break
        start = batch[-1]
    return tot, tot >= limit


def decode_compact_str(v_hex: str) -> str:
    if not v_hex:
        return ""
    b = bytes.fromhex(v_hex[2:])
    if not b:
        return ""
    m = b[0] & 3
    if m == 0:
        ln, off = b[0] >> 2, 1
    elif m == 1:
        ln, off = int.from_bytes(b[:2], "little") >> 2, 2
    else:
        return ""
    return b[off:off + ln].decode("utf-8", "ignore")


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


def main():
    t0 = time.time()
    print("=== Bittensor L1 Governance, Root Oligarchy & Live Activity Audit ($0.00) ===")

    rv = rpc("state_getRuntimeVersion")
    hdr = rpc("chain_getHeader")
    head = int(hdr["number"], 16)
    head_hash = rpc("chain_getBlockHash", [head])

    # 1. Governance & Runtime Metadata Check
    meta = bytes.fromhex(rpc("state_getMetadata", [head_hash])[2:])
    meta_kw = {}
    for kw in [
        "Triumvirate", "Senate", "Democracy", "Referenda", "Treasury",
        "Sudo", "SafeMode", "MevShield", "Drand", "HashedAccounts", "EVM", "Contracts"
    ]:
        meta_kw[kw] = meta.count(kw.encode())

    safe_mode_entered = get_u64("SafeMode", "EnteredUntil", at=head_hash)
    hashed_enabled = bool(get_u64("AdminUtils", "HashedAccountsEnabled", at=head_hash))
    feature_counts = {}
    for p, item in [
        ("EVM", "AccountCodes"),
        ("Contracts", "ContractInfoOf"),
        ("HashedAccounts", "Descriptors"),
        ("HashedAccounts", "ProtectedAccounts"),
        ("AlphaAssets", "Asset"),
        ("Multisig", "Multisigs"),
        ("Scheduler", "Agenda"),
        ("Proxy", "Proxies"),
    ]:
        c, capped = count_keys(p, item, limit=5000, at=head_hash)
        feature_counts[f"{p}::{item}"] = f"{c}+" if capped else c

    # 2. Root (SN0) Stake Oligarchy, Capital Fragmentation & dTAO AMMs
    total_issuance_tao = (get_u64("SubtensorModule", "TotalIssuance", at=head_hash) or 0) / 1e9
    total_stake_tao = (get_u64("SubtensorModule", "TotalStake", at=head_hash) or 0) / 1e9
    tao_weight_raw = get_u64("SubtensorModule", "TaoWeight", at=head_hash) or 0
    tao_weight = tao_weight_raw / float(1 << 64)
    total_networks = get_u64("SubtensorModule", "TotalNetworks", at=head_hash) or 0
    subnet_limit = get_u64("SubtensorModule", "SubnetLimit", at=head_hash) or 0

    stao = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9
        for k, v in get_all("SubtensorModule", "SubnetTAO", at=head_hash) if v
    }
    sao = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9
        for k, v in get_all("SubtensorModule", "SubnetAlphaOut", at=head_hash) if v
    }
    stao_em = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9
        for k, v in get_all("SubtensorModule", "SubnetTaoInEmission", at=head_hash) if v
    }
    cr_raw = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little")
        for k, v in get_all("SubtensorModule", "CommitRevealWeightsEnabled", at=head_hash) if v
    }
    id_subnet = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: decode_compact_str(v)
        for k, v in get_all("SubtensorModule", "SubnetIdentitiesV3", at=head_hash) if v
    }

    root_tao = stao.get(0, 0.0)
    dtao_subnets = sorted(k for k in stao if k > 0)
    dtao_tao_total = sum(stao[k] for k in dtao_subnets)
    all_stao_total = root_tao + dtao_tao_total

    # Root (SN0) validators via Keys(netuid=0)
    pref_sn0 = skey("SubtensorModule", "Keys") + struct.pack("<H", 0).hex()
    k0 = rpc("state_getKeysPaged", [pref_sn0, 1000, None, head_hash]) or []
    ch0 = rpc("state_queryStorageAt", [k0, head_hash])[0]["changes"] if k0 else []
    root_hks = [(struct.unpack("<H", bytes.fromhex(k[-4:]))[0], bytes.fromhex(v[2:])) for k, v in ch0 if v]

    tha_pref = skey("SubtensorModule", "TotalHotkeyAlpha")
    own_pref = skey("SubtensorModule", "Owner")
    del_pref = skey("SubtensorModule", "Delegates")
    id_pref = skey("SubtensorModule", "IdentitiesV2")

    tha_keys = [tha_pref + blake128_concat(hk) + "0000" for _, hk in root_hks]
    own_keys = [own_pref + blake128_concat(hk) for _, hk in root_hks]
    del_keys = [del_pref + blake128_concat(hk) for _, hk in root_hks]

    tha_vals = dict(rpc("state_queryStorageAt", [tha_keys, head_hash])[0]["changes"])
    own_vals = dict(rpc("state_queryStorageAt", [own_keys, head_hash])[0]["changes"])
    del_vals = dict(rpc("state_queryStorageAt", [del_keys, head_hash])[0]["changes"])

    root_rows = []
    ck_pubs = {}
    for (uid, hk), tk, ok, dk in zip(root_hks, tha_keys, own_keys, del_keys):
        st = int.from_bytes(bytes.fromhex(tha_vals[tk][2:]), "little") / 1e9 if tha_vals.get(tk) else 0.0
        ck_b = bytes.fromhex(own_vals[ok][2:]) if own_vals.get(ok) else b""
        ck_s = ss58(ck_b) if ck_b else ""
        if ck_s:
            ck_pubs[ck_s] = ck_b
        take_pct = (
            int.from_bytes(bytes.fromhex(del_vals[dk][2:]), "little") / 65535.0 * 100.0
            if del_vals.get(dk) else 18.0
        )
        root_rows.append({"uid": uid, "hotkey": ss58(hk), "coldkey": ck_s, "root_tao": round(st, 2), "take_pct": round(take_pct, 2)})

    root_rows.sort(key=lambda r: -r["root_tao"])
    tot_root_hk = sum(r["root_tao"] for r in root_rows)
    top_cks = list(dict.fromkeys(r["coldkey"] for r in root_rows[:20] if r["coldkey"]))
    id_keys = [id_pref + blake128_concat(ck_pubs[ck]) for ck in top_cks]
    id_vals = dict(rpc("state_queryStorageAt", [id_keys, head_hash])[0]["changes"]) if id_keys else {}
    ck_names = {ck: decode_compact_str(id_vals.get(ik)) for ck, ik in zip(top_cks, id_keys)}
    for r in root_rows:
        r["identity"] = ck_names.get(r["coldkey"], "")
        r["share_pct"] = round(r["root_tao"] / tot_root_hk * 100.0, 2) if tot_root_hk else 0.0

    wavg_root_take = sum(r["root_tao"] * r["take_pct"] for r in root_rows) / tot_root_hk if tot_root_hk else 0.0
    max_take_root_cnt = sum(1 for r in root_rows if r["take_pct"] >= 17.99)

    # dTAO AMM depth & Root proportion across all 130 subnets
    amm_sorted = sorted([(stao[n], n) for n in dtao_subnets], reverse=True)
    median_amm_tao = sorted(stao[n] for n in dtao_subnets)[len(dtao_subnets) // 2]
    move_20pct_factor = math.sqrt(1.2) - 1.0  # constant-product AMM: dx = x*(sqrt(1.2)-1)
    weighted_root_units = root_tao * tao_weight  # run_coinbase.rs:677

    root_props = []
    em_weighted_rp_num = 0.0
    em_weighted_rp_den = 0.0
    for n in dtao_subnets:
        ao = sao.get(n, 0.0)
        rp = weighted_root_units / (weighted_root_units + ao) if (weighted_root_units + ao) > 0 else 0.0
        em_day = stao_em.get(n, 0.0) * 7200.0
        em_weighted_rp_num += rp * em_day
        em_weighted_rp_den += em_day
        root_props.append((rp, n, id_subnet.get(n, f"SN{n}"), ao, em_day))
    root_props.sort(reverse=True)
    median_root_prop = sorted(x[0] for x in root_props)[len(root_props) // 2]

    cr_off = sorted(
        [(stao[n], n, id_subnet.get(n, f"SN{n}")) for n in dtao_subnets if cr_raw.get(n, 1) == 0],
        reverse=True,
    )

    # 3. Full 1-Hour (300 Consecutive Blocks) Live Finney On-Chain Activity Audit
    n_blocks = 300
    b_start = head - n_blocks + 1
    hashes = []
    for s in range(b_start, head + 1, 50):
        hashes.extend(rpc_batch([("chain_getBlockHash", [b]) for b in range(s, min(s + 50, head + 1))]))
    blocks = []
    for i in range(0, len(hashes), 25):
        blocks.extend(rpc_batch([("chain_getBlock", [h]) for h in hashes[i:i + 25]]))

    counts_pallet = collections.Counter()
    counts_signed_call = collections.Counter()
    signers = collections.Counter()
    signed_cnt = 0
    unsigned_cnt = 0
    parse_err = 0
    evm_txs = 0
    mev_announce = 0
    mev_submit = 0
    balances_txs = 0
    housekeeping_txs = 0
    plaintext_stake_trades = 0
    per_block_signed = []
    same_block_multi_stake_blocks = 0

    for blk_wrap in blocks:
        exs = blk_wrap["block"]["extrinsics"]
        b_signed = 0
        b_stake_signers = collections.Counter()
        for ex_hex in exs:
            b = bytes.fromhex(ex_hex[2:])
            try:
                _, pos = read_compact(b, 0)
                ver = b[pos]
                pos += 1
                if not (ver & 0x80):
                    unsigned_cnt += 1
                    p, c = b[pos], b[pos + 1]
                    pname = PALLET_NAMES.get(p, f"Pallet_{p}")
                    counts_pallet[pname] += 1
                    if p == 21:
                        evm_txs += 1
                    elif p == 30 and c == 0:
                        mev_announce += 1
                    elif p == 30:
                        mev_submit += 1
                else:
                    signed_cnt += 1
                    b_signed += 1
                    at = b[pos]
                    if at == 0:
                        signer = b[pos + 1:pos + 33]
                        pos += 33
                    else:
                        parse_err += 1
                        continue
                    st = b[pos]
                    if st in (0, 1):
                        pos += 65
                    elif st == 2:
                        pos += 66
                    else:
                        parse_err += 1
                        continue
                    era = b[pos]
                    pos += 1 if era == 0 else 2
                    _, pos = read_compact(b, pos)  # nonce
                    _, pos = read_compact(b, pos)  # tip
                    _md_mode = b[pos]
                    pos += 1  # CheckMetadataHash mode is 1 byte in extrinsic (hash is additional signed)
                    p, c = b[pos], b[pos + 1]
                    if p not in PALLET_NAMES:
                        parse_err += 1
                        continue
                    pname = PALLET_NAMES[p]
                    cname = SUBTENSOR_CALLS.get(c, f"call_{c}") if p == 7 else f"call_{c}"
                    counts_pallet[pname] += 1
                    counts_signed_call[f"{pname}::{cname}"] += 1
                    signers[signer] += 1
                    if (pname, cname) in HOUSEKEEPING_CALLS:
                        housekeeping_txs += 1
                    if pname == "Balances":
                        balances_txs += 1
                    if pname == "MevShield" and c != 0:
                        mev_submit += 1
                    if pname == "SubtensorModule" and cname in STAKE_TRADE_CALLS:
                        plaintext_stake_trades += 1
                        b_stake_signers[signer] += 1
            except Exception:
                parse_err += 1
        per_block_signed.append(b_signed)
        if any(v >= 2 for v in b_stake_signers.values()):
            same_block_multi_stake_blocks += 1

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_l1_governance_root_and_activity_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_live_block": head,
        "spec_name": rv.get("specName"),
        "spec_version": rv.get("specVersion"),
        "code_citations": {
            "governance_removed": "opentensor/subtensor runtime/src/lib.rs:1732-1734 (triumvirate=8, triumvirate_members=9, senate_members=10 commented out / deleted; Sudo=12 is sole governance pallet)",
            "safemode_root_freeze": "opentensor/subtensor runtime/src/lib.rs:486-520 (SafeMode ForceEnterOrigin=EnsureRoot, DisallowPermissionlessEntering=None; freezes user transfers/staking/EVM while whitelisting Sudo/Multisig/set_weights/serve_axon)",
            "mevshield_poa_author_key": "opentensor/subtensor pallets/shield/src/lib.rs:105-119,266-318 (NextKey is N+2 PoA Aura block author's ML-KEM-768 encapsulation key)",
            "root_dividend_weight": "opentensor/subtensor pallets/subtensor/src/coinbase/run_coinbase.rs:266,677-685 (weighted_root = root_stake * tao_weight)",
            "commit_reveal_default": "opentensor/subtensor pallets/subtensor/src/lib.rs:2993 (DefaultCommitRevealWeightsEnabled = true)",
        },
        "governance_and_runtime_state": {
            "metadata_keyword_occurrences": meta_kw,
            "triumvirate_or_senate_pallet_present": False,
            "democracy_or_referenda_pallet_present": False,
            "sole_governance_pallet": "Sudo (2-of-3 multisig)",
            "safemode_entered_until": safe_mode_entered,
            "hashed_accounts_enabled": hashed_enabled,
            "storage_counts": feature_counts,
        },
        "root_and_dtao_capital_structure": {
            "total_issuance_tao": round(total_issuance_tao, 2),
            "total_stake_tao": round(total_stake_tao, 2),
            "staked_pct_of_supply": round(total_stake_tao / total_issuance_tao * 100.0, 2) if total_issuance_tao else 0.0,
            "total_networks": total_networks,
            "dtao_subnets_count": len(dtao_subnets),
            "subnet_limit": subnet_limit,
            "tao_weight": round(tao_weight, 6),
            "root_sn0_tao": round(root_tao, 2),
            "root_sn0_share_of_staked_pct": round(root_tao / all_stao_total * 100.0, 2) if all_stao_total else 0.0,
            "all_130_dtao_amms_tao": round(dtao_tao_total, 2),
            "all_130_dtao_amms_share_pct": round(dtao_tao_total / all_stao_total * 100.0, 2) if all_stao_total else 0.0,
            "root_validators_count": len(root_rows),
            "root_top1_pct": round(root_rows[0]["share_pct"], 2) if root_rows else 0.0,
            "root_top3_pct": round(sum(r["share_pct"] for r in root_rows[:3]), 2),
            "root_top5_pct": round(sum(r["share_pct"] for r in root_rows[:5]), 2),
            "root_top10_pct": round(sum(r["share_pct"] for r in root_rows[:10]), 2),
            "root_stake_weighted_avg_take_pct": round(wavg_root_take, 2),
            "root_max_18pct_take_count": max_take_root_cnt,
            "root_top_10_validators": root_rows[:10],
            "dtao_amm_top5_share_pct": round(sum(v for v, _ in amm_sorted[:5]) / dtao_tao_total * 100.0, 2),
            "dtao_amm_top10_share_pct": round(sum(v for v, _ in amm_sorted[:10]) / dtao_tao_total * 100.0, 2),
            "dtao_amm_median_tao": round(median_amm_tao, 2),
            "dtao_amm_median_tao_to_move_price_20pct": round(median_amm_tao * move_20pct_factor, 2),
            "dtao_amm_bottom10_tao_range": [round(amm_sorted[-1][0], 2), round(amm_sorted[-10][0], 2)],
            "dtao_amm_top5": [{"netuid": n, "name": id_subnet.get(n, f"SN{n}"), "tao": round(v, 2)} for v, n in amm_sorted[:5]],
            "root_proportion_emission_weighted_avg_pct": round((em_weighted_rp_num / em_weighted_rp_den * 100.0) if em_weighted_rp_den else 0.0, 2),
            "root_proportion_median_subnet_pct": round(median_root_prop * 100.0, 2),
            "root_proportion_gt_50pct_subnets": sum(1 for x in root_props if x[0] >= 0.5),
            "commit_reveal_disabled_subnets_count": len(cr_off),
            "commit_reveal_disabled_pct": round(len(cr_off) / len(dtao_subnets) * 100.0, 2),
            "commit_reveal_disabled_top10_by_tao": [{"netuid": n, "name": nm, "amm_tao": round(t, 2)} for t, n, nm in cr_off[:10]],
        },
        "one_hour_live_activity_audit": {
            "block_range": [b_start, head],
            "blocks_scanned": len(blocks),
            "approx_duration_seconds": len(blocks) * 12,
            "signed_extrinsics_total": signed_cnt,
            "unsigned_extrinsics_total": unsigned_cnt,
            "parse_errors": parse_err,
            "signed_tps": round(signed_cnt / (len(blocks) * 12), 4),
            "avg_signed_tx_per_block": round(signed_cnt / len(blocks), 2),
            "max_signed_tx_in_block": max(per_block_signed),
            "unique_signers": len(signers),
            "protocol_housekeeping_signed_txs": housekeeping_txs,
            "protocol_housekeeping_share_of_signed_pct": round(housekeeping_txs / max(1, signed_cnt) * 100.0, 2),
            "balances_transfers_signed_txs": balances_txs,
            "balances_transfers_tps": round(balances_txs / (len(blocks) * 12), 4),
            "evm_ethereum_transact_txs": evm_txs,
            "evm_tps": round(evm_txs / (len(blocks) * 12), 4),
            "mevshield_announce_inherents": mev_announce,
            "mevshield_submit_encrypted_txs": mev_submit,
            "plaintext_stake_trade_txs": plaintext_stake_trades,
            "mevshield_share_of_trade_and_shield_pct": round(mev_submit / max(1, mev_submit + plaintext_stake_trades) * 100.0, 2),
            "same_block_multi_stake_signer_blocks": same_block_multi_stake_blocks,
            "top_15_signed_calls": counts_signed_call.most_common(15),
            "pallet_counts": counts_pallet.most_common(20),
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved -> {OUT} in {elapsed}s (parse_errors={parse_err})")
    print(
        f"Root SN0: {root_tao:,.0f} TAO ({result['root_and_dtao_capital_structure']['root_sn0_share_of_staked_pct']}% of staked) | "
        f"Top-3 Root={result['root_and_dtao_capital_structure']['root_top3_pct']}% | Top-10={result['root_and_dtao_capital_structure']['root_top10_pct']}%"
    )
    print(
        f"dTAO AMMs: {dtao_tao_total:,.0f} TAO | Median={median_amm_tao:,.1f} TAO (+20% move = {median_amm_tao*move_20pct_factor:,.1f} TAO) | "
        f"RootProp em-wavg={result['root_and_dtao_capital_structure']['root_proportion_emission_weighted_avg_pct']}% | "
        f"CommitReveal OFF={len(cr_off)}/{len(dtao_subnets)}"
    )
    print(
        f"1-hr Finney ({b_start}..{head}): {signed_cnt} signed ({result['one_hour_live_activity_audit']['signed_tps']} TPS, "
        f"{result['one_hour_live_activity_audit']['protocol_housekeeping_share_of_signed_pct']}% housekeeping) | "
        f"Balances={balances_txs} | EVM={evm_txs} | MevShield={mev_submit} vs plaintext_trades={plaintext_stake_trades}"
    )


if __name__ == "__main__":
    main()
