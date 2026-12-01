#!/usr/bin/env python3
"""
Audit #76 — Bittensor L1 Forensic Audit (specVersion 497):
  1. Top-15 Highest-Earning SubnetOwner Coldkeys (18% OwnerCut):
     Stake retention, OwnerCutAutoLockEnabled, SubnetLocked, 30d activity,
     and lockstep Archive-RPC decoded cash-out trails.
  2. Live SubnetLeases Census & Rust Security Audit (leasing.rs + dissolution.rs
     + remove_stake.rs + stake_utils.rs + proxy_filters).
  3. runtime/src/ Custom Security-Critical Wrappers Audit & Live Chain Checks:
     sudo_wrapper.rs, fee_filters.rs, staking_fee.rs, small_order.rs, hashed_auth.rs.

Pure Python stdlib. $0.00 cost. Verified against opentensor/subtensor Rust source.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import time
import urllib.error
import urllib.request
from collections import defaultdict

ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "results" / "bittensor_subnet_owner_cashout_leasing_and_runtime_wrappers_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"

# Verified against opentensor/subtensor runtime/src/lib.rs:1720-1760 (specVersion 497)
PALLETS = {
    0: "System",
    1: "RandomnessCollectiveFlip",
    2: "Timestamp",
    3: "Aura",
    4: "Grandpa",
    5: "Balances",
    6: "TransactionPayment",
    7: "SubtensorModule",
    11: "Utility",
    12: "Sudo",
    13: "Multisig",
    14: "Preimage",
    15: "Scheduler",
    16: "Proxy",
    18: "Commitments",
    19: "AdminUtils",
    20: "SafeMode",
    21: "Ethereum",
    22: "EVM",
    23: "EVMChainId",
    25: "BaseFee",
    26: "Drand",
    27: "Crowdloan",
    28: "Swap",
    29: "Contracts",
    30: "MevShield",
    31: "AlphaAssets",
    32: "LimitOrders",
    33: "HashedAccounts",
}

BALANCES_CALLS = {
    0: "transfer_allow_death",
    2: "force_transfer",
    3: "transfer_keep_alive",
    4: "transfer_all",
    5: "force_unreserve",
    8: "force_set_balance",
}

UTILITY_CALLS = {
    0: "batch",
    1: "as_derivative",
    2: "batch_all",
    3: "dispatch_as",
    4: "force_batch",
    5: "with_weight",
    6: "if_else",
    7: "dispatch_as_fallible",
}

PROXY_CALLS = {
    0: "proxy",
    1: "add_proxy",
    2: "remove_proxy",
    3: "remove_proxies",
    4: "create_pure",
    5: "kill_pure",
    6: "announce",
    7: "remove_announcement",
    8: "reject_announcement",
    9: "proxy_announced",
    10: "poke_deposit",
}

MULTISIG_CALLS = {
    0: "as_multi_threshold_1",
    1: "as_multi",
    2: "approve_as_multi",
    3: "cancel_as_multi",
}

# Verified against opentensor/subtensor pallets/subtensor/src/macros/dispatches.rs
SUBTENSOR_CALLS = {
    0: "set_weights",
    2: "add_stake",
    3: "remove_stake",
    4: "serve_axon",
    5: "serve_prometheus",
    6: "register",
    7: "burned_register",
    40: "serve_axon_tls",
    59: "register_network",
    61: "dissolve_network",
    62: "root_register",
    65: "decrease_take",
    66: "increase_take",
    67: "set_children",
    68: "set_identity",
    70: "swap_hotkey",
    71: "swap_coldkey",
    72: "swap_hotkey_v2",
    73: "schedule_swap_coldkey",
    75: "set_childkey_take",
    78: "set_subnet_identity",
    79: "register_network_with_identity",
    80: "batch_set_weights",
    83: "unstake_all",
    84: "unstake_all_alpha",
    85: "move_stake",
    86: "transfer_stake",
    87: "swap_stake",
    88: "add_stake_limit",
    89: "remove_stake_limit",
    90: "swap_stake_limit",
    91: "try_associate_hotkey",
    92: "start_call",
    93: "associate_evm_key",
    96: "commit_weights",
    97: "reveal_weights",
    98: "batch_reveal_weights",
    99: "commit_crv3_weights",
    100: "batch_commit_weights",
    101: "recycle_alpha",
    102: "burn_alpha",
    103: "remove_stake_full_limit",
    110: "register_leased_network",
    111: "terminate_lease",
    112: "update_symbol",
    113: "commit_timelocked_weights",
    114: "set_coldkey_auto_stake_hotkey",
    115: "commit_mechanism_weights",
    116: "reveal_mechanism_weights",
    117: "commit_crv3_mechanism_weights",
    118: "commit_timelocked_mechanism_weights",
    119: "set_mechanism_weights",
    121: "claim_root",
    125: "announce_coldkey_swap",
    126: "swap_coldkey_announced",
    127: "dispute_coldkey_swap",
    132: "add_stake_burn",
    134: "register_limit",
    135: "set_auto_parent_delegation_enabled",
    136: "lock_stake",
    137: "move_lock",
    138: "set_perpetual_lock",
    139: "set_tempo",
    140: "set_activity_cutoff_factor",
    141: "trigger_epoch",
    142: "set_reject_locked_alpha",
    143: "transfer_stake_and_hotkey",
    144: "add_collateral",
    145: "set_min_collateral",
    147: "stake_into_basket",
    148: "claim_root_with_hotkey",
    149: "move_stake_limit",
    150: "swap_basket",
    151: "swap_basket_many",
    155: "announce_coldkey_swap_v2",
    160: "move_gamma",
    161: "close_gamma_deposit",
    165: "set_service_legacy_retired",
    166: "mint_gamma",
    167: "mint_gamma_with_stake",
    168: "spend_gamma",
    169: "set_service",
    170: "set_mech_weight_delegate",
}

# Verified against opentensor/subtensor pallets/admin-utils/src/lib.rs
ADMIN_UTILS_CALLS = {
    2: "sudo_set_serving_rate_limit",
    6: "sudo_set_max_difficulty",
    7: "sudo_set_min_difficulty",
    8: "sudo_set_weights_version_key",
    10: "sudo_set_adjustment_alpha",
    11: "sudo_set_immunity_period",
    12: "sudo_set_min_allowed_weights",
    13: "sudo_set_rho",
    15: "sudo_set_activity_cutoff",
    18: "sudo_set_tempo",
    20: "sudo_set_min_burn",
    21: "sudo_set_max_burn",
    22: "sudo_set_difficulty",
    23: "sudo_set_bonds_moving_average",
    29: "sudo_set_network_pow_registration_allowed",
    36: "sudo_set_commit_reveal_weights_enabled",
    37: "sudo_set_liquid_alpha_enabled",
    38: "sudo_set_alpha_values",
    49: "sudo_set_commit_reveal_weights_enabled",
    53: "sudo_set_commit_reveal_weights_interval",
    57: "sudo_set_toggle_transfer",
    62: "sudo_set_bonds_penalty",
    65: "sudo_set_yuma3_enabled",
    66: "sudo_set_bonds_reset_enabled",
    68: "sudo_set_max_allowed_uids",
    71: "sudo_trim_to_max_allowed_uids",
    76: "sudo_set_mechanism_count",
    77: "sudo_set_mechanism_emission_split",
    80: "sudo_set_recycle_or_burn",
    89: "sudo_set_burn_half_life",
    90: "sudo_set_burn_increase_mult",
    92: "sudo_set_owner_cut_enabled",
    93: "sudo_set_min_childkey_take_per_subnet",
    95: "sudo_set_owner_cut_auto_lock_enabled",
    97: "sudo_set_activity_cutoff_factor",
    98: "sudo_set_collateral_lock_share",
    99: "sudo_set_collateral_drain_ratio",
    104: "sudo_set_liquid_alpha_consensus_mode",
    111: "sudo_set_epoch_consensus",
    112: "sudo_trim_null_uids_batch",
    114: "sudo_set_subnet_emission_weights",
    115: "sudo_set_hashed_accounts_enabled",
    117: "sudo_set_subnet_gamma_enabled",
    120: "sudo_set_subnet_emission_weights_v2",
    123: "sudo_set_commit_burn_enabled",
    124: "sudo_set_commit_burn_min",
    125: "sudo_set_commit_burn_max",
}

MEV_SHIELD_CALLS = {
    0: "submit_encrypted",
    1: "store_encrypted",
}

KNOWN_CEX_LABELS = {
    "5HbDZ6ULuwZegAMSPaS2kaUfBLMDaht5t48RcDrQATSgGCAR": "Bitget_Hot_5HbD",
    "5FqBL928choLPmeFz5UVAvonBD5k7K2mZSXVC9RkFzLxoy2s": "Kraken_or_MEXC_Hot_5FqB",
    "5HDzDKV6Cn4UQhZhp8XsKzfbr67YcZHrdptFPrKWCzMt5VGr": "CEX_Hot_5HDz",
    "5FqqXKb9zonSNKbZhEuHYjCXnmPbX9tdzMCU2gx8gir8Z8a5": "CEX_Hot_5Fqq",
    "5EiXej3AwjKqb9mjQAf29JG5HJf9Dwtt8CjvDqA8biprWTiN": "CEX_Hot_5EiX",
    "5CNChyk2fnVgVSZDLAVVFb4QBTMGm6WfuQvseBG6hj8xWzKP": "CEX_Hot_5CNC",
    "5CsvRJXuR955WojnGMdok1hbhffZyB4N5ocrv82f3p5A2zVp": "Kraken_Validator",
}

# Exact 7 canonical Ed25519 8-torsion encodings from runtime/src/small_order.rs:11-43
SMALL_ORDER_ENCODINGS = [
    bytes([0x00] * 32),
    bytes([0x01] + [0x00] * 31),
    bytes([
        0x26, 0xE8, 0x95, 0x8F, 0xC2, 0xB2, 0x27, 0xB0,
        0x45, 0xC3, 0xF4, 0x89, 0xF2, 0xEF, 0x98, 0xF0,
        0xD5, 0xDF, 0xAC, 0x05, 0xD3, 0xC6, 0x33, 0x39,
        0xB1, 0x38, 0x02, 0x88, 0x6D, 0x53, 0xFC, 0x05,
    ]),
    bytes([
        0xC7, 0x17, 0x6A, 0x70, 0x3D, 0x4D, 0xD8, 0x4F,
        0xBA, 0x3C, 0x0B, 0x76, 0x0D, 0x10, 0x67, 0x0F,
        0x2A, 0x20, 0x53, 0xFA, 0x2C, 0x39, 0xCC, 0xC6,
        0x4E, 0xC7, 0xFD, 0x77, 0x92, 0xAC, 0x03, 0x7A,
    ]),
    bytes([0xEC] + [0xFF] * 30 + [0x7F]),
    bytes([0xED] + [0xFF] * 30 + [0x7F]),
    bytes([0xEE] + [0xFF] * 30 + [0x7F]),
]


# ---------------------------------------------------------------------------
# Hashing, SS58, SCALE & Archive RPC helpers
# ---------------------------------------------------------------------------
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
            for lane in range(4):
                k = struct.unpack_from("<Q", data, i + lane * 8)[0]
                k = (rotl((k * P2) & M64, 31) * P1) & M64
                if lane == 0:
                    v1 = (rotl((v1 ^ k) & M64, 27) * P1 + P4) & M64
                elif lane == 1:
                    v2 = (rotl((v2 ^ k) & M64, 27) * P1 + P4) & M64
                elif lane == 2:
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


def twox64_concat(data: bytes) -> bytes:
    return struct.pack("<Q", xxhash64(data, 0)) + data


def pref(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def b2c(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest() + data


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
    n = 0
    for ch in addr:
        n = n * 58 + B58.index(ch)
    return n.to_bytes(35, "big")[1:33]


def rpc_batch(calls: list[tuple[str, list]], sleep_s: float = 0.60) -> list:
    if not calls:
        return []
    payload = json.dumps(
        [{"jsonrpc": "2.0", "id": i + 1, "method": m, "params": p} for i, (m, p) in enumerate(calls)]
    ).encode()
    for att in range(10):
        try:
            req = urllib.request.Request(
                ARCHIVE_RPC,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "subtensor-audit-76"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                objs = json.loads(resp.read())
            by_id = {o["id"]: o for o in objs}
            out = []
            for i in range(len(calls)):
                o = by_id[i + 1]
                if "error" in o:
                    raise RuntimeError(f"RPC error {calls[i][0]}: {o['error']}")
                out.append(o["result"])
            time.sleep(sleep_s)
            return out
        except urllib.error.HTTPError as e:
            if att == 9:
                raise
            wait = (4.0 * (att + 1)) if e.code == 429 else (2.0 * (att + 1))
            print(f"  [rpc HTTP {e.code} retry {att+1}] {calls[0][0]} (n={len(calls)}), sleep {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            if att == 9:
                raise
            wait = 2.0 * (att + 1)
            print(f"  [rpc retry {att+1}] {calls[0][0]} (n={len(calls)}): {e}, sleep {wait}s", flush=True)
            time.sleep(wait)
    return []


def rpc(method: str, params=None, sleep_s: float = 0.60):
    return rpc_batch([(method, params or [])], sleep_s=sleep_s)[0]


def fetch_all_keys(pallet: str, item: str, bh: str, cap: int = 20000) -> list[str]:
    p = pref(pallet, item)
    keys: list[str] = []
    start = None
    while len(keys) < cap:
        batch = rpc("state_getKeysPaged", [p, 1000, start, bh])
        if not batch:
            break
        keys.extend(batch)
        if len(batch) < 1000:
            break
        start = batch[-1]
    return keys


def batch_query(keys: list[str], bh: str, chunk_size: int = 250) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    uniq = list(dict.fromkeys(keys))
    for i in range(0, len(uniq), chunk_size):
        chunk = uniq[i : i + chunk_size]
        res = rpc("state_queryStorageAt", [chunk, bh])[0]["changes"]
        for k, v in res:
            out[k] = v
    return out


def fetch_all_kv(pallet: str, item: str, bh: str, cap: int = 20000) -> list[tuple[str, str | None]]:
    keys = fetch_all_keys(pallet, item, bh, cap=cap)
    if not keys:
        return []
    m = batch_query(keys, bh, chunk_size=250)
    return [(k, m.get(k)) for k in keys]


def decode_compact(buf: bytes, off: int) -> tuple[int, int]:
    b0 = buf[off]
    mode = b0 & 3
    if mode == 0:
        return b0 >> 2, off + 1
    if mode == 1:
        return struct.unpack_from("<H", buf, off)[0] >> 2, off + 2
    if mode == 2:
        return struct.unpack_from("<I", buf, off)[0] >> 2, off + 4
    nbytes = (b0 >> 2) + 4
    return int.from_bytes(buf[off + 1 : off + 1 + nbytes], "little"), off + 1 + nbytes


def decode_vec_str(buf: bytes, off: int) -> tuple[str, int]:
    n, off = decode_compact(buf, off)
    return buf[off : off + n].decode("utf-8", "replace"), off + n


def decode_u32(val_hex: str | None) -> int:
    if not val_hex or val_hex == "0x":
        return 0
    b = bytes.fromhex(val_hex[2:])
    return struct.unpack_from("<I", b, 0)[0] if len(b) >= 4 else int.from_bytes(b, "little")


def decode_u64(val_hex: str | None) -> int:
    if not val_hex or val_hex == "0x":
        return 0
    b = bytes.fromhex(val_hex[2:])
    return struct.unpack_from("<Q", b, 0)[0] if len(b) >= 8 else int.from_bytes(b, "little")


def decode_bool(val_hex: str | None) -> bool:
    if not val_hex or val_hex == "0x":
        return False
    return bytes.fromhex(val_hex[2:])[0] != 0


def decode_u64f64(val_hex: str | None) -> float:
    if not val_hex or val_hex == "0x":
        return 0.0
    b = bytes.fromhex(val_hex[2:])
    if len(b) < 16:
        return 0.0
    raw = int.from_bytes(b[:16], "little")
    return raw / float(1 << 64)


def decode_safefloat_base10(val_hex: str | None) -> float:
    """Exact SafeFloat decoder verified against primitives/share-pool/src/lib.rs:25-44 (mantissa * 10**exponent)."""
    if not val_hex or val_hex == "0x":
        return 0.0
    b = bytes.fromhex(val_hex[2:])
    if len(b) < 24:
        return 0.0
    mant = int.from_bytes(b[:16], "little")
    exp = struct.unpack_from("<q", b, 16)[0]
    if mant == 0:
        return 0.0
    return float(mant) * (10.0 ** exp)


def decode_vec_account32(val_hex: str | None) -> list[bytes]:
    if not val_hex or val_hex == "0x":
        return []
    vb = bytes.fromhex(val_hex[2:])
    n, off = decode_compact(vb, 0)
    out = []
    for i in range(n):
        if off + 32 * (i + 1) <= len(vb):
            out.append(vb[off + 32 * i : off + 32 * (i + 1)])
    return out


def parse_acct(val_hex: str | None) -> tuple[int, int]:
    """Return (nonce, free_rao) from System::Account AccountInfo."""
    if not val_hex or val_hex == "0x":
        return (0, 0)
    b = bytes.fromhex(val_hex[2:])
    if len(b) < 24:
        return (0, 0)
    return struct.unpack_from("<I", b, 0)[0], struct.unpack_from("<Q", b, 16)[0]


def decode_emission_weights(val_hex: str | None) -> dict:
    # Default if unset: burn=0, recycle=0, owner=18%, validator=41%, miner=41%
    if not val_hex or val_hex == "0x":
        return {"burn": 0.0, "recycle": 0.0, "owner": 18.0, "validator": 41.0, "miner": 41.0, "custom": False}
    vb = bytes.fromhex(val_hex[2:])
    n, off = decode_compact(vb, 0)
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


def lease_coldkey_pub(lease_id: int) -> bytes:
    """Exact replica of leasing.rs:684-688: blake2_256(SCALE(("leasing/coldkey", lease_id)))."""
    s = b"leasing/coldkey"
    encoded = bytes([len(s) << 2]) + s + struct.pack("<I", lease_id)
    return hashlib.blake2b(encoded, digest_size=32).digest()


def decode_subnet_lease(val_hex: str) -> dict:
    """Exact SCALE layout verified against pallets/subtensor/src/subnets/leasing.rs:40-56."""
    b = bytes.fromhex(val_hex[2:])
    off = 0
    beneficiary = b[off : off + 32]
    off += 32
    coldkey = b[off : off + 32]
    off += 32
    hotkey = b[off : off + 32]
    off += 32
    emissions_share_pct = b[off]
    off += 1
    opt = b[off]
    off += 1
    if opt == 1:
        end_block = struct.unpack_from("<I", b, off)[0]
        off += 4
    else:
        end_block = None
    netuid = struct.unpack_from("<H", b, off)[0]
    off += 2
    cost_rao = struct.unpack_from("<Q", b, off)[0]
    off += 8
    return {
        "beneficiary_pub": beneficiary,
        "beneficiary": ss58_encode(beneficiary),
        "coldkey_pub": coldkey,
        "coldkey": ss58_encode(coldkey),
        "hotkey_pub": hotkey,
        "hotkey": ss58_encode(hotkey),
        "emissions_share_pct": emissions_share_pct,
        "end_block": end_block,
        "is_perpetual": end_block is None,
        "netuid": netuid,
        "cost_tao": round(cost_rao / 1e9, 4),
        "decoded_bytes": off,
        "raw_bytes": len(b),
    }


# ---------------------------------------------------------------------------
# Extrinsic & Call Decoder (verified against runtime/src/lib.rs specVersion 497)
# ---------------------------------------------------------------------------
def decode_call(raw: bytes, off: int) -> tuple[dict, int]:
    if off + 2 > len(raw):
        return {"pallet_id": -1, "call_id": -1, "pallet": "Unknown", "call": "truncated"}, off
    p = raw[off]
    c = raw[off + 1]
    off += 2
    pname = PALLETS.get(p, f"Pallet({p})")
    info: dict = {"pallet_id": p, "call_id": c, "pallet": pname}

    if p == 5:  # Balances
        info["call"] = BALANCES_CALLS.get(c, f"call_{c}")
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
        info["call"] = SUBTENSOR_CALLS.get(c, f"call_{c}")
        if c in (2, 3) and off + 42 <= len(raw):  # add_stake / remove_stake(hk, netuid, amount)
            info["hotkey"] = ss58_encode(raw[off : off + 32])
            info["netuid"] = struct.unpack_from("<H", raw, off + 32)[0]
            info["amount_unit"] = round(struct.unpack_from("<Q", raw, off + 34)[0] / 1e9, 4)
            off += 42
        elif c in (88, 89) and off + 51 <= len(raw):  # add_stake_limit / remove_stake_limit
            info["hotkey"] = ss58_encode(raw[off : off + 32])
            info["netuid"] = struct.unpack_from("<H", raw, off + 32)[0]
            info["amount_unit"] = round(struct.unpack_from("<Q", raw, off + 34)[0] / 1e9, 4)
            info["limit_price_tao"] = round(struct.unpack_from("<Q", raw, off + 42)[0] / 1e9, 6)
            info["allow_partial"] = bool(raw[off + 50])
            off += 51
        elif c == 103 and off + 35 <= len(raw):  # remove_stake_full_limit(hk, netuid, Option<u64>)
            info["hotkey"] = ss58_encode(raw[off : off + 32])
            info["netuid"] = struct.unpack_from("<H", raw, off + 32)[0]
            opt = raw[off + 34]
            off += 35
            if opt == 1 and off + 8 <= len(raw):
                info["limit_price_tao"] = round(struct.unpack_from("<Q", raw, off)[0] / 1e9, 6)
                off += 8
        elif c == 86 and off + 76 <= len(raw):  # transfer_stake(dest_ck, hk, onid, dnid, alpha)
            info["dest_coldkey"] = ss58_encode(raw[off : off + 32])
            info["hotkey"] = ss58_encode(raw[off + 32 : off + 64])
            info["origin_netuid"] = struct.unpack_from("<H", raw, off + 64)[0]
            info["dest_netuid"] = struct.unpack_from("<H", raw, off + 66)[0]
            info["alpha_amount"] = round(struct.unpack_from("<Q", raw, off + 68)[0] / 1e9, 4)
            off += 76
        elif c == 143 and off + 108 <= len(raw):  # transfer_stake_and_hotkey(dest_ck, ohk, dhk, onid, dnid, alpha)
            info["dest_coldkey"] = ss58_encode(raw[off : off + 32])
            info["origin_hotkey"] = ss58_encode(raw[off + 32 : off + 64])
            info["dest_hotkey"] = ss58_encode(raw[off + 64 : off + 96])
            info["origin_netuid"] = struct.unpack_from("<H", raw, off + 96)[0]
            info["dest_netuid"] = struct.unpack_from("<H", raw, off + 98)[0]
            info["alpha_amount"] = round(struct.unpack_from("<Q", raw, off + 100)[0] / 1e9, 4)
            off += 108
        elif c == 85 and off + 76 <= len(raw):  # move_stake(ohk, dhk, onid, dnid, alpha)
            info["origin_hotkey"] = ss58_encode(raw[off : off + 32])
            info["dest_hotkey"] = ss58_encode(raw[off + 32 : off + 64])
            info["origin_netuid"] = struct.unpack_from("<H", raw, off + 64)[0]
            info["dest_netuid"] = struct.unpack_from("<H", raw, off + 66)[0]
            info["alpha_amount"] = round(struct.unpack_from("<Q", raw, off + 68)[0] / 1e9, 4)
            off += 76
        elif c == 87 and off + 44 <= len(raw):  # swap_stake(hk, onid, dnid, alpha)
            info["hotkey"] = ss58_encode(raw[off : off + 32])
            info["origin_netuid"] = struct.unpack_from("<H", raw, off + 32)[0]
            info["dest_netuid"] = struct.unpack_from("<H", raw, off + 34)[0]
            info["alpha_amount"] = round(struct.unpack_from("<Q", raw, off + 36)[0] / 1e9, 4)
            off += 44
        elif c == 90 and off + 53 <= len(raw):  # swap_stake_limit(hk, onid, dnid, alpha, limit_price, allow_partial)
            info["hotkey"] = ss58_encode(raw[off : off + 32])
            info["origin_netuid"] = struct.unpack_from("<H", raw, off + 32)[0]
            info["dest_netuid"] = struct.unpack_from("<H", raw, off + 34)[0]
            info["alpha_amount"] = round(struct.unpack_from("<Q", raw, off + 36)[0] / 1e9, 4)
            info["limit_price_tao"] = round(struct.unpack_from("<Q", raw, off + 44)[0] / 1e9, 6)
            off += 53
        elif c in (101, 102) and off + 42 <= len(raw):  # recycle_alpha / burn_alpha(hk, amount, netuid)
            info["hotkey"] = ss58_encode(raw[off : off + 32])
            info["alpha_amount"] = round(struct.unpack_from("<Q", raw, off + 32)[0] / 1e9, 4)
            info["netuid"] = struct.unpack_from("<H", raw, off + 40)[0]
            off += 42
        elif c in (83, 84) and off + 32 <= len(raw):  # unstake_all / unstake_all_alpha(hk)
            info["hotkey"] = ss58_encode(raw[off : off + 32])
            off += 32
        elif c == 136 and off + 42 <= len(raw):  # lock_stake(hk, netuid, amount)
            info["hotkey"] = ss58_encode(raw[off : off + 32])
            info["netuid"] = struct.unpack_from("<H", raw, off + 32)[0]
            info["alpha_amount"] = round(struct.unpack_from("<Q", raw, off + 34)[0] / 1e9, 4)
            off += 42
    elif p == 11:  # Utility
        info["call"] = UTILITY_CALLS.get(c, f"call_{c}")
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
                if "amount_unit" in sub and sub.get("call", "").startswith("remove_stake"):
                    total_alpha += sub["amount_unit"]
                if "amount_tao" in sub:
                    total_tao += sub["amount_tao"]
                if new_off == off:
                    break
                off = new_off
            info["inner_calls_sample"] = inner_summary[:8]
            if dests:
                info["dests_sample"] = sorted(dests)[:5]
            if total_alpha:
                info["total_batch_alpha"] = round(total_alpha, 4)
            if total_tao:
                info["total_batch_tao"] = round(total_tao, 4)
    elif p == 16:  # Proxy
        info["call"] = PROXY_CALLS.get(c, f"call_{c}")
        if c == 0 and off + 34 <= len(raw) and raw[off] == 0x00:
            info["real"] = ss58_encode(raw[off + 1 : off + 33])
            off += 33
            opt_pt = raw[off]
            off += 1
            if opt_pt == 1 and off < len(raw):
                info["force_proxy_type"] = raw[off]
                off += 1
            if off + 2 <= len(raw):
                sub, off = decode_call(raw, off)
                info["inner_call"] = sub
    elif p == 13:  # Multisig
        info["call"] = MULTISIG_CALLS.get(c, f"call_{c}")
    elif p == 19:  # AdminUtils
        info["call"] = ADMIN_UTILS_CALLS.get(c, f"call_{c}")
        if off + 2 <= len(raw):
            info["netuid_guess"] = struct.unpack_from("<H", raw, off)[0]
    elif p == 30:  # MevShield
        info["call"] = MEV_SHIELD_CALLS.get(c, f"call_{c}")
    else:
        info["call"] = f"call_{c}"
    return info, off


def parse_extrinsic(ex_hex: str) -> dict | None:
    raw = bytes.fromhex(ex_hex[2:])
    _, off = decode_compact(raw, 0)
    if off >= len(raw):
        return None
    ver = raw[off]
    if not (ver & 0x80):
        return None
    off += 1
    if off >= len(raw) or raw[off] != 0x00:
        return None
    signer_pub = raw[off + 1 : off + 33]
    signer = ss58_encode(signer_pub)
    off += 33
    sig_type = raw[off]
    off += 1 + (65 if sig_type == 2 else 64)
    if off >= len(raw):
        return None
    off += 1 if raw[off] == 0x00 else 2  # Era
    nonce, off = decode_compact(raw, off)
    tip, off = decode_compact(raw, off)
    # CheckMetadataHash (1 byte 0x00/0x01 on modern Finney runtimes)
    if off < len(raw) and raw[off] in (0, 1) and off + 2 <= len(raw) and raw[off + 1] in PALLETS:
        off += 1
    call_info, _ = decode_call(raw, off)
    return {"signer": signer, "signer_pub": signer_pub, "nonce": nonce, "tip_tao": round(tip / 1e9, 6), "call": call_info}


def extract_dests(call_info: dict) -> list[str]:
    out = []
    for k in ("dest", "dest_coldkey"):
        if k in call_info:
            out.append(call_info[k])
    for d in call_info.get("dests_sample", []):
        out.append(d)
    if "inner_call" in call_info and isinstance(call_info["inner_call"], dict):
        out.extend(extract_dests(call_info["inner_call"]))
    return list(dict.fromkeys(out))


def main():
    t0 = time.time()
    head_bh = rpc("chain_getFinalizedHead")
    head_hdr = rpc("chain_getHeader", [head_bh])
    head = int(head_hdr["number"], 16)
    rt_ver = rpc("state_getRuntimeVersion", [head_bh])
    spec_ver = rt_ver["specVersion"]
    block_30d = max(1, head - 30 * 7200)
    bh_30d = rpc("chain_getBlockHash", [block_30d])

    # Live TAO/USD on-chain oracle (SubtensorModule::TaoUsdPrice -> {accepted: u64, feed: u64, fed_at: u64})
    oracle_raw = rpc("state_getStorage", [pref("SubtensorModule", "TaoUsdPrice"), head_bh])
    tao_usd = 181.1002
    oracle_fed_at = None
    if oracle_raw and oracle_raw != "0x":
        ob = bytes.fromhex(oracle_raw[2:])
        if len(ob) >= 24:
            accepted, feed, fed_at = struct.unpack_from("<QQQ", ob, 0)
            oracle_fed_at = fed_at
            # Gamma units per TAO = 1e9 (9 decimals) or 1e6; normalize cleanly
            for div in (1e9, 1e6, 1e8, 1e12):
                cand = accepted / div
                if 5.0 <= cand <= 50000.0:
                    tao_usd = round(cand, 4)
                    break

    print(
        f"Finney finalized head={head} (specVersion={spec_ver}) | T-30d={block_30d} | TAO/USD oracle=${tao_usd}",
        flush=True,
    )

    # =========================================================================
    # SECTION 1: TOP-15 HIGHEST-EARNING SUBNETOWNER COLDKEYS
    # =========================================================================
    print("\n[Section 1] Fetching all-subnet owner, emission, autolock, locked & identity maps...", flush=True)
    own_kv = fetch_all_kv("SubtensorModule", "SubnetOwner", head_bh, cap=500)
    ohk_kv = fetch_all_kv("SubtensorModule", "SubnetOwnerHotkey", head_bh, cap=500)
    emi_kv = fetch_all_kv("SubtensorModule", "SubnetTaoInEmission", head_bh, cap=500)
    ex_kv = fetch_all_kv("SubtensorModule", "SubnetExcessTao", head_bh, cap=500)
    aoe_kv = fetch_all_kv("SubtensorModule", "SubnetAlphaOutEmission", head_bh, cap=500)
    tao_kv = fetch_all_kv("SubtensorModule", "SubnetTAO", head_bh, cap=500)
    ain_kv = fetch_all_kv("SubtensorModule", "SubnetAlphaIn", head_bh, cap=500)
    al_kv = fetch_all_kv("SubtensorModule", "OwnerCutAutoLockEnabled", head_bh, cap=500)
    slock_kv = fetch_all_kv("SubtensorModule", "SubnetLocked", head_bh, cap=500)
    ew_kv = fetch_all_kv("SubtensorModule", "SubnetEmissionWeights", head_bh, cap=500)
    acc_kv = fetch_all_kv("SubtensorModule", "SubnetOwnerCutAccrued", head_bh, cap=500)
    snid_kv = fetch_all_kv("SubtensorModule", "SubnetIdentitiesV3", head_bh, cap=500)
    idv2_kv = fetch_all_kv("SubtensorModule", "IdentitiesV2", head_bh, cap=5000)

    def parse_u16_identity_map(kv, item):
        p = pref("SubtensorModule", item)
        out = {}
        for k, v in kv:
            if not v:
                continue
            rem = bytes.fromhex(k[len(p) :])
            if len(rem) >= 2:
                nid = struct.unpack_from("<H", rem, 0)[0]
                if nid > 0:
                    out[nid] = v
        return out

    owner_map = {nid: bytes.fromhex(v[2:]) for nid, v in parse_u16_identity_map(own_kv, "SubnetOwner").items() if len(v) == 66}
    ohk_map = {nid: bytes.fromhex(v[2:]) for nid, v in parse_u16_identity_map(ohk_kv, "SubnetOwnerHotkey").items() if len(v) == 66}
    tao_in_day_map = {nid: decode_u64(v) * 7200.0 / 1e9 for nid, v in parse_u16_identity_map(emi_kv, "SubnetTaoInEmission").items()}
    excess_tao_day_map = {nid: decode_u64(v) * 7200.0 / 1e9 for nid, v in parse_u16_identity_map(ex_kv, "SubnetExcessTao").items()}
    alpha_out_day_map = {nid: decode_u64(v) * 7200.0 / 1e9 for nid, v in parse_u16_identity_map(aoe_kv, "SubnetAlphaOutEmission").items()}
    # Total per-subnet TAO emission per day = SubnetTaoInEmission + SubnetExcessTao (sums to exact 3,600 TAO/day post-halving!)
    tao_day_map = {nid: tao_in_day_map.get(nid, 0.0) + excess_tao_day_map.get(nid, 0.0) for nid in owner_map}
    pool_tao_map = {nid: decode_u64(v) / 1e9 for nid, v in parse_u16_identity_map(tao_kv, "SubnetTAO").items()}
    pool_ain_map = {nid: decode_u64(v) / 1e9 for nid, v in parse_u16_identity_map(ain_kv, "SubnetAlphaIn").items()}
    autolock_map = {nid: decode_bool(v) for nid, v in parse_u16_identity_map(al_kv, "OwnerCutAutoLockEnabled").items()}
    sub_locked_map = {nid: decode_u64(v) / 1e9 for nid, v in parse_u16_identity_map(slock_kv, "SubnetLocked").items()}
    ew_map = {nid: decode_emission_weights(v) for nid, v in parse_u16_identity_map(ew_kv, "SubnetEmissionWeights").items()}
    accrued_map = {nid: decode_u64(v) / 1e9 for nid, v in parse_u16_identity_map(acc_kv, "SubnetOwnerCutAccrued").items()}

    # SubnetIdentitiesV3 uses Blake2_128Concat(NetUid) -> 16-byte hash + 2-byte u16
    sn_names: dict[int, str] = {}
    p_snid = pref("SubtensorModule", "SubnetIdentitiesV3")
    for k, v in snid_kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(p_snid) :])
        if len(rem) >= 18:
            nid = struct.unpack_from("<H", rem, 16)[0]
            try:
                nm, _ = decode_vec_str(bytes.fromhex(v[2:]), 0)
                if nm:
                    sn_names[nid] = nm
            except Exception:
                pass

    ck_names: dict[bytes, str] = {}
    p_idv2 = pref("SubtensorModule", "IdentitiesV2")
    for k, v in idv2_kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(p_idv2) :])
        if len(rem) >= 48:
            pub = rem[16:48]
            try:
                nm, _ = decode_vec_str(bytes.fromhex(v[2:]), 0)
                if nm:
                    ck_names[pub] = nm
            except Exception:
                pass

    active_nids = sorted(owner_map.keys())
    print(f"Active non-root subnets: {len(active_nids)} | IdentitiesV2: {len(ck_names)} | SubnetIdentitiesV3: {len(sn_names)}", flush=True)

    # Aggregate by SubnetOwner coldkey across all subnets it owns
    by_owner: dict[bytes, list[dict]] = defaultdict(list)
    total_chain_tao_day = 0.0
    total_chain_ownercut_nominal18_day = 0.0
    total_chain_ownercut_actual_day = 0.0
    total_chain_ownercut_alpha_spot_day = 0.0
    autolock_enabled_nids = [nid for nid in active_nids if autolock_map.get(nid, False)]

    for nid in active_nids:
        ck = owner_map[nid]
        td = tao_day_map.get(nid, 0.0)
        ew = ew_map.get(nid, decode_emission_weights(None))
        own_pct = ew["owner"]
        own_day_actual = td * (own_pct / 100.0)
        own_day_nom18 = td * 0.18
        st = pool_tao_map.get(nid, 0.0)
        ai = pool_ain_map.get(nid, 1.0)
        price = (st / ai) if ai > 0 else 0.0
        # Exact Alpha minted directly to SubnetOwner per day per run_coinbase.rs:319-331
        own_alpha_day = alpha_out_day_map.get(nid, 0.0) * (own_pct / 100.0)
        own_alpha_spot_tao_day = own_alpha_day * price
        total_chain_tao_day += td
        total_chain_ownercut_nominal18_day += own_day_nom18
        total_chain_ownercut_actual_day += own_day_actual
        total_chain_ownercut_alpha_spot_day += own_alpha_spot_tao_day
        by_owner[ck].append({
            "netuid": nid,
            "name": sn_names.get(nid, f"SN{nid}"),
            "subnet_daily_tao": round(td, 4),
            "subnet_tao_in_day": round(tao_in_day_map.get(nid, 0.0), 4),
            "subnet_excess_tao_day": round(excess_tao_day_map.get(nid, 0.0), 4),
            "owner_cut_pct": own_pct,
            "owner_daily_tao_actual": round(own_day_actual, 4),
            "owner_daily_tao_nominal_18pct": round(own_day_nom18, 4),
            "owner_daily_alpha_minted": round(own_alpha_day, 4),
            "owner_daily_alpha_spot_tao": round(own_alpha_spot_tao_day, 4),
            "owner_hotkey": ss58_encode(ohk_map[nid]) if nid in ohk_map else None,
            "owner_hotkey_pub": ohk_map.get(nid),
            "autolock_enabled": autolock_map.get(nid, False),
            "subnet_locked_tao": round(sub_locked_map.get(nid, 0.0), 4),
            "alpha_price_tao": round(price, 6),
            "accrued_owner_cut_alpha": round(accrued_map.get(nid, 0.0), 2),
        })

    ranked_owners = sorted(
        by_owner.items(),
        key=lambda kv: sum(s["owner_daily_tao_actual"] for s in kv[1]),
        reverse=True,
    )
    top15_raw = ranked_owners[:15]

    # Query current + T-30d account state, hotkeys, proxies, locks, and exact AlphaV2 stake for Top-15 owners
    p_sys = pref("System", "Account")
    p_shk = pref("SubtensorModule", "StakingHotkeys")
    p_ohk = pref("SubtensorModule", "OwnedHotkeys")
    p_prox = pref("Proxy", "Proxies")
    p_av2 = pref("SubtensorModule", "AlphaV2")
    p_ase = pref("SubtensorModule", "AlphaShareEpoch")
    p_ths2 = pref("SubtensorModule", "TotalHotkeySharesV2")
    p_tha = pref("SubtensorModule", "TotalHotkeyAlpha")
    p_aspe = pref("SubtensorModule", "AlphaSharePoolEpoch")
    p_lock = pref("SubtensorModule", "Lock")
    p_dlock = pref("SubtensorModule", "DecayingLock")

    q_now = []
    q_30d = []
    for ck_pub, sns in top15_raw:
        ck_h = b2c(ck_pub).hex()
        q_now.extend([p_sys + ck_h, p_shk + ck_h, p_ohk + ck_h, p_prox + twox64_concat(ck_pub).hex()])
        q_30d.append(p_sys + ck_h)
        for s in sns:
            q_now.append(p_dlock + ck_h + id_u16(s["netuid"]))

    res_now = batch_query(q_now, head_bh)
    res_30d = batch_query(q_30d, bh_30d)

    # Collect all stake & lock keys across all hotkeys for each Top-15 owner (own subnets + Root SN0)
    stake_keys = []
    owner_entries = []
    for rank, (ck_pub, sns) in enumerate(top15_raw, 1):
        ck_h = b2c(ck_pub).hex()
        nonce_now, free_now_rao = parse_acct(res_now.get(p_sys + ck_h))
        nonce_30d, free_30d_rao = parse_acct(res_30d.get(p_sys + ck_h))
        shks = decode_vec_account32(res_now.get(p_shk + ck_h))
        ohks = decode_vec_account32(res_now.get(p_ohk + ck_h))
        # Decode Proxy::Proxies(real) -> (Vec<(delegate: AccountId32, proxy_type: u8, delay: u32)>, deposit: u64)
        prox_raw = res_now.get(p_prox + twox64_concat(ck_pub).hex())
        proxies_list = []
        if prox_raw and prox_raw != "0x":
            pb = bytes.fromhex(prox_raw[2:])
            pcnt, poff = decode_compact(pb, 0)
            for _ in range(pcnt):
                if poff + 37 <= len(pb):
                    d_ss58 = ss58_encode(pb[poff : poff + 32])
                    ptype = pb[poff + 32]
                    delay = struct.unpack_from("<I", pb, poff + 33)[0]
                    proxies_list.append({"delegate": d_ss58, "proxy_type_id": ptype, "delay": delay})
                    poff += 37
        own_hks = [s["owner_hotkey_pub"] for s in sns if s["owner_hotkey_pub"]]
        all_hks = list(dict.fromkeys(own_hks + shks + ohks))

        nids_to_check = [s["netuid"] for s in sns] + [0]
        for hk in all_hks:
            hk_h = b2c(hk).hex()
            for nid in nids_to_check:
                nh = id_u16(nid)
                stake_keys.extend([
                    p_av2 + hk_h + ck_h + nh,
                    p_ase + hk_h + ck_h + nh,
                    p_ths2 + hk_h + nh,
                    p_tha + hk_h + nh,
                    p_aspe + hk_h + nh,
                ])
                if nid != 0:
                    stake_keys.append(p_lock + ck_h + nh + hk_h)

        owner_entries.append({
            "rank": rank,
            "coldkey_pub": ck_pub,
            "coldkey": ss58_encode(ck_pub),
            "identity_v2": ck_names.get(ck_pub, ""),
            "k_sys": p_sys + ck_h,
            "subnets_raw": sns,
            "all_hks": all_hks,
            "proxies": proxies_list,
            "nonce_now": nonce_now,
            "nonce_30d": nonce_30d,
            "txs_30d": nonce_now - nonce_30d,
            "free_tao_now": round(free_now_rao / 1e9, 4),
            "free_tao_30d": round(free_30d_rao / 1e9, 4),
            "free_tao_delta_30d": round((free_now_rao - free_30d_rao) / 1e9, 4),
        })

    print(f"Batch-querying {len(set(stake_keys))} stake/lock keys for Top-15 SubnetOwners...", flush=True)
    svals = batch_query(stake_keys, head_bh, chunk_size=250)

    for it in owner_entries:
        ck_h = b2c(it["coldkey_pub"]).hex()
        root_tao = 0.0
        for hk in it["all_hks"]:
            hk_h = b2c(hk).hex()
            pool_ep = decode_u64(svals.get(p_aspe + hk_h + "0000"))
            share_ep = decode_u64(svals.get(p_ase + hk_h + ck_h + "0000"))
            if share_ep == pool_ep:
                sh = decode_safefloat_base10(svals.get(p_av2 + hk_h + ck_h + "0000"))
                tsh = decode_safefloat_base10(svals.get(p_ths2 + hk_h + "0000"))
                tal = decode_u64(svals.get(p_tha + hk_h + "0000")) / 1e9
                if sh > 0 and tsh > 0 and tal > 0:
                    root_tao += tal * (sh / tsh)

        total_own_alpha_tao_eq = 0.0
        total_own_alpha_units = 0.0
        any_lock = False
        any_perp_lock = False
        subnets_clean = []
        for s in it["subnets_raw"]:
            nid = s["netuid"]
            nh = id_u16(nid)
            sub_alpha = 0.0
            sub_lock = False
            for hk in it["all_hks"]:
                hk_h = b2c(hk).hex()
                pool_ep = decode_u64(svals.get(p_aspe + hk_h + nh))
                share_ep = decode_u64(svals.get(p_ase + hk_h + ck_h + nh))
                if share_ep == pool_ep:
                    sh = decode_safefloat_base10(svals.get(p_av2 + hk_h + ck_h + nh))
                    tsh = decode_safefloat_base10(svals.get(p_ths2 + hk_h + nh))
                    tal = decode_u64(svals.get(p_tha + hk_h + nh)) / 1e9
                    if sh > 0 and tsh > 0 and tal > 0:
                        sub_alpha += tal * (sh / tsh)
                if svals.get(p_lock + ck_h + nh + hk_h):
                    sub_lock = True
            dl_v = res_now.get(p_dlock + ck_h + nh)
            is_perp = dl_v is not None and bytes.fromhex(dl_v[2:])[0] == 0
            any_lock = any_lock or sub_lock
            any_perp_lock = any_perp_lock or is_perp
            sub_tao_eq = sub_alpha * s["alpha_price_tao"]
            total_own_alpha_units += sub_alpha
            total_own_alpha_tao_eq += sub_tao_eq
            subnets_clean.append({
                "netuid": nid,
                "name": s["name"],
                "subnet_daily_tao": s["subnet_daily_tao"],
                "subnet_tao_in_day": s["subnet_tao_in_day"],
                "subnet_excess_tao_day": s["subnet_excess_tao_day"],
                "owner_cut_pct": s["owner_cut_pct"],
                "owner_daily_tao": s["owner_daily_tao_actual"],
                "owner_daily_alpha_minted": s["owner_daily_alpha_minted"],
                "owner_daily_alpha_spot_tao": s["owner_daily_alpha_spot_tao"],
                "owner_hotkey": s["owner_hotkey"],
                "owner_cut_autolock_enabled": s["autolock_enabled"],
                "subnet_locked_tao": s["subnet_locked_tao"],
                "alpha_price_tao": s["alpha_price_tao"],
                "own_subnet_alpha_held": round(sub_alpha, 2),
                "own_subnet_alpha_tao_equiv": round(sub_tao_eq, 2),
                "accrued_owner_cut_alpha": s["accrued_owner_cut_alpha"],
                "has_active_lock": sub_lock,
                "has_perpetual_lock": is_perp,
            })

        own_daily = sum(s["owner_daily_tao"] for s in subnets_clean)
        own_daily_nom18 = sum(s["subnet_daily_tao"] * 0.18 for s in subnets_clean)
        own_daily_alpha_spot = sum(s["owner_daily_alpha_spot_tao"] for s in subnets_clean)
        it["subnets"] = sorted(subnets_clean, key=lambda x: x["owner_daily_tao"], reverse=True)
        it["primary_subnet"] = f"SN{it['subnets'][0]['netuid']}:{it['subnets'][0]['name']}"
        it["owned_subnet_count"] = len(subnets_clean)
        it["owner_daily_tao"] = round(own_daily, 4)
        it["owner_daily_tao_nominal_18pct"] = round(own_daily_nom18, 4)
        it["owner_daily_alpha_spot_tao"] = round(own_daily_alpha_spot, 4)
        it["owner_annual_usd"] = round(own_daily * 365.0 * tao_usd, 0)
        it["owner_annual_alpha_spot_usd"] = round(own_daily_alpha_spot * 365.0 * tao_usd, 0)
        it["total_subnet_locked_tao"] = round(sum(s["subnet_locked_tao"] for s in subnets_clean), 4)
        it["any_autolock_enabled"] = any(s["owner_cut_autolock_enabled"] for s in subnets_clean)
        it["any_active_lock"] = any_lock
        it["any_perpetual_lock"] = any_perp_lock
        it["own_subnet_alpha_tao_equiv"] = round(total_own_alpha_tao_eq, 2)
        it["root_sn0_stake_tao"] = round(root_tao, 2)
        it["days_of_ownercut_retained"] = round(total_own_alpha_tao_eq / own_daily, 2) if own_daily > 0 else 0.0
        it["days_of_alpha_minted_retained"] = round(total_own_alpha_tao_eq / own_daily_alpha_spot, 2) if own_daily_alpha_spot > 0 else 0.0
        it["free_tao_days"] = round(it["free_tao_now"] / own_daily, 2) if own_daily > 0 else 0.0

    # Lockstep batched binary search for latest outgoing signed extrinsic (nonce_now)
    # and previous outgoing signed extrinsic (nonce_now - 1) for every Top-15 owner with nonce > 0
    bh_cache: dict[int, str] = {head: head_bh, block_30d: bh_30d}

    def fetch_bhs(bnums: list[int]):
        missing = sorted(set(b for b in bnums if b not in bh_cache))
        for i in range(0, len(missing), 20):
            chunk = missing[i : i + 20]
            res = rpc_batch([("chain_getBlockHash", [b]) for b in chunk])
            for b, h in zip(chunk, res):
                bh_cache[b] = h

    def lockstep_bsearch(tag: str, targets: list[dict], lo_list: list[int], hi_list: list[int], target_nonces: list[int]) -> list[int]:
        los = list(lo_list)
        his = list(hi_list)
        for step in range(25):
            active = [i for i in range(len(targets)) if los[i] < his[i]]
            if not active:
                break
            mids = {i: (los[i] + his[i]) // 2 for i in active}
            fetch_bhs(list(mids.values()))
            calls = [("state_getStorage", [targets[i]["k_sys"], bh_cache[mids[i]]]) for i in active]
            res = rpc_batch(calls)
            for idx, raw in zip(active, res):
                n, _ = parse_acct(raw)
                if n >= target_nonces[idx]:
                    his[idx] = mids[idx]
                else:
                    los[idx] = mids[idx] + 1
            if step % 6 == 0 or len(active) <= 3:
                print(f"  [{tag}] step {step}: active={len(active)} span_max={max(his[i]-los[i] for i in active)}", flush=True)
        return los

    active_owners = [it for it in owner_entries if it["nonce_now"] > 0]
    print(f"\nLockstep binary searching latest & previous extrinsics for {len(active_owners)}/{len(owner_entries)} Top-15 owners with nonce > 0...", flush=True)
    lo_last = [block_30d if it["nonce_30d"] < it["nonce_now"] else 1 for it in active_owners]
    hi_last = [head if it["nonce_30d"] < it["nonce_now"] else block_30d for it in active_owners]
    last_blks = lockstep_bsearch("owner_latest_tx", active_owners, lo_last, hi_last, [it["nonce_now"] for it in active_owners])

    prev_owners = [it for it in active_owners if it["nonce_now"] >= 2]
    lo_prev = [block_30d if it["nonce_30d"] < (it["nonce_now"] - 1) else 1 for it in prev_owners]
    hi_prev = [head if it["nonce_30d"] < (it["nonce_now"] - 1) else block_30d for it in prev_owners]
    prev_blks = lockstep_bsearch("owner_prev_tx", prev_owners, lo_prev, hi_prev, [it["nonce_now"] - 1 for it in prev_owners])

    last_blk_by_ck = {it["coldkey"]: b for it, b in zip(active_owners, last_blks)}
    prev_blk_by_ck = {it["coldkey"]: b for it, b in zip(prev_owners, prev_blks)}

    needed_blks = sorted(set(last_blks + prev_blks))
    print(f"Fetching {len(needed_blks)} exact blocks to decode Top-15 owner extrinsics...", flush=True)
    fetch_bhs(needed_blks)
    blk_data: dict[int, dict] = {}
    for i in range(0, len(needed_blks), 10):
        chunk = needed_blks[i : i + 10]
        res = rpc_batch([("chain_getBlock", [bh_cache[b]]) for b in chunk])
        for b, bd in zip(chunk, res):
            blk_data[b] = bd

    dest_map: dict[str, list[str]] = defaultdict(list)
    for it in owner_entries:
        ck = it["coldkey"]
        lb = last_blk_by_ck.get(ck)
        pb = prev_blk_by_ck.get(ck)

        def decode_owner_blks(bnum: int | None) -> list[dict]:
            if bnum is None or bnum not in blk_data:
                return []
            out = []
            for ei, ex_hex in enumerate(blk_data[bnum]["block"]["extrinsics"]):
                pe = parse_extrinsic(ex_hex)
                if pe and pe["signer"] == ck:
                    ds = extract_dests(pe["call"])
                    for d in ds:
                        dest_map[d].append(f"#{it['rank']}:{it['primary_subnet']}")
                    out.append({
                        "block": bnum,
                        "ext_idx": ei,
                        "nonce": pe["nonce"],
                        "call": pe["call"],
                        "destinations": ds,
                    })
            return out

        it["latest_tx_block"] = lb
        it["latest_tx_age_days"] = round((head - lb) / 7200.0, 2) if lb is not None else None
        it["latest_extrinsics"] = decode_owner_blks(lb)
        it["prev_tx_block"] = pb
        it["prev_extrinsics"] = decode_owner_blks(pb) if (pb is not None and pb != lb) else []

    # Profile all decoded destination addresses
    dest_profiles = {}
    if dest_map:
        dp_keys = []
        for addr in sorted(dest_map.keys()):
            pub = ss58_decode(addr)
            dp_keys.append(p_sys + b2c(pub).hex())
            dp_keys.append(p_idv2 + b2c(pub).hex())
        dp_vals = batch_query(dp_keys, head_bh)
        for addr in sorted(dest_map.keys()):
            pub = ss58_decode(addr)
            n, f = parse_acct(dp_vals.get(p_sys + b2c(pub).hex()))
            id_raw = dp_vals.get(p_idv2 + b2c(pub).hex())
            id_name = ""
            if id_raw and id_raw != "0x":
                try:
                    id_name, _ = decode_vec_str(bytes.fromhex(id_raw[2:]), 0)
                except Exception:
                    pass
            dest_profiles[addr] = {
                "known_label": KNOWN_CEX_LABELS.get(addr, ""),
                "identity_v2": id_name,
                "nonce": n,
                "free_tao": round(f / 1e9, 4),
                "is_reaped_zero_nonce": (n == 0 and f == 0),
                "used_by_owners": sorted(set(dest_map[addr])),
            }

    # =========================================================================
    # SECTION 2: LIVE SUBNETLEASES CENSUS & STRANDED LEASE COLDKEY CHECK
    # =========================================================================
    print("\n[Section 2] Enumerating live SubnetLeases, crowdloans, shares, dividends, and historical lease coldkeys...", flush=True)
    leases_kv = fetch_all_kv("SubtensorModule", "SubnetLeases", head_bh, cap=500)
    crowdloan_keys = fetch_all_keys("Crowdloan", "Crowdloans", head_bh, cap=500)
    uid_to_lease_kv = fetch_all_kv("SubtensorModule", "SubnetUidToLeaseId", head_bh, cap=500)
    via_lease_kv = fetch_all_kv("SubtensorModule", "SubnetCreatedViaLease", head_bh, cap=500)
    acc_div_kv = fetch_all_kv("SubtensorModule", "AccumulatedLeaseDividends", head_bh, cap=500)
    unpaid_div_kv = fetch_all_kv("SubtensorModule", "SubnetLeaseUnpaidDividends", head_bh, cap=5000)
    term_hk_kv = fetch_all_kv("SubtensorModule", "SubnetLeaseTerminationHotkey", head_bh, cap=500)
    shares_kv = fetch_all_kv("SubtensorModule", "SubnetLeaseShares", head_bh, cap=10000)
    next_lease_id_raw = rpc("state_getStorage", [pref("SubtensorModule", "NextSubnetLeaseId"), head_bh])
    default_min_transfer_raw = rpc("state_getStorage", [pref("SubtensorModule", "DefaultMinTransfer"), head_bh])
    next_lease_id = decode_u32(next_lease_id_raw)
    default_min_transfer_tao = round(decode_u64(default_min_transfer_raw) / 1e9, 6) if default_min_transfer_raw else 0.0005

    def parse_lease_u32_map(kv, item):
        p = pref("SubtensorModule", item)
        out = {}
        for k, v in kv:
            if not v:
                continue
            rem = bytes.fromhex(k[len(p) :])
            if len(rem) >= 12:  # Twox64Concat(u32) = 8 + 4
                lid = struct.unpack_from("<I", rem, 8)[0]
                out[lid] = v
        return out

    acc_div_map = {lid: decode_u64(v) / 1e9 for lid, v in parse_lease_u32_map(acc_div_kv, "AccumulatedLeaseDividends").items()}
    term_hk_map = {lid: ss58_encode(bytes.fromhex(v[2:])) for lid, v in parse_lease_u32_map(term_hk_kv, "SubnetLeaseTerminationHotkey").items() if len(v) == 66}

    # SubnetLeaseShares: Twox64Concat(LeaseId: u32) + Identity(AccountId32) -> U64F64
    p_lsh = pref("SubtensorModule", "SubnetLeaseShares")
    shares_by_lease: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for k, v in shares_kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(p_lsh) :])
        if len(rem) >= 44:
            lid = struct.unpack_from("<I", rem, 8)[0]
            contrib = ss58_encode(rem[12:44])
            shares_by_lease[lid].append((contrib, decode_u64f64(v)))

    # SubnetLeaseUnpaidDividends: Twox64Concat(LeaseId: u32) + Identity(AccountId32) -> AlphaBalance(u64)
    p_lud = pref("SubtensorModule", "SubnetLeaseUnpaidDividends")
    unpaid_by_lease: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for k, v in unpaid_div_kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(p_lud) :])
        if len(rem) >= 44:
            lid = struct.unpack_from("<I", rem, 8)[0]
            contrib = ss58_encode(rem[12:44])
            unpaid_by_lease[lid].append((contrib, decode_u64(v) / 1e9))

    via_lease_nids = sorted(
        nid for nid, v in parse_u16_identity_map(via_lease_kv, "SubnetCreatedViaLease").items() if decode_bool(v)
    )

    p_sl = pref("SubtensorModule", "SubnetLeases")
    live_leases_raw = []
    lease_qkeys = []
    for k, v in leases_kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(p_sl) :])
        lid = struct.unpack_from("<I", rem, 8)[0]
        dec = decode_subnet_lease(v)
        dec["lease_id"] = lid
        live_leases_raw.append(dec)
        ck_h = b2c(dec["coldkey_pub"]).hex()
        ben_h = b2c(dec["beneficiary_pub"]).hex()
        hk_h = b2c(dec["hotkey_pub"]).hex()
        nh = id_u16(dec["netuid"])
        lease_qkeys.extend([
            p_sys + ck_h,
            p_sys + ben_h,
            p_av2 + hk_h + ck_h + nh,
            p_ase + hk_h + ck_h + nh,
            p_ths2 + hk_h + nh,
            p_tha + hk_h + nh,
            p_aspe + hk_h + nh,
        ])

    # Also check ALL historical synthetic lease coldkeys 0..next_lease_id for stranded free TAO!
    for lid in range(next_lease_id):
        lpub = lease_coldkey_pub(lid)
        lease_qkeys.append(p_sys + b2c(lpub).hex())

    lease_qvals = batch_query(lease_qkeys, head_bh) if lease_qkeys else {}

    live_leases = []
    live_lease_ids = set()
    for dec in sorted(live_leases_raw, key=lambda x: x["lease_id"]):
        lid = dec["lease_id"]
        live_lease_ids.add(lid)
        nid = dec["netuid"]
        ck_h = b2c(dec["coldkey_pub"]).hex()
        ben_h = b2c(dec["beneficiary_pub"]).hex()
        hk_h = b2c(dec["hotkey_pub"]).hex()
        nh = id_u16(nid)

        _, lck_free_rao = parse_acct(lease_qvals.get(p_sys + ck_h))
        ben_nonce, ben_free_rao = parse_acct(lease_qvals.get(p_sys + ben_h))
        pool_ep = decode_u64(lease_qvals.get(p_aspe + hk_h + nh))
        share_ep = decode_u64(lease_qvals.get(p_ase + hk_h + ck_h + nh))
        lck_alpha = 0.0
        if share_ep == pool_ep:
            sh = decode_safefloat_base10(lease_qvals.get(p_av2 + hk_h + ck_h + nh))
            tsh = decode_safefloat_base10(lease_qvals.get(p_ths2 + hk_h + nh))
            tal = decode_u64(lease_qvals.get(p_tha + hk_h + nh)) / 1e9
            if sh > 0 and tsh > 0 and tal > 0:
                lck_alpha = tal * (sh / tsh)

        price = (pool_tao_map.get(nid, 0.0) / pool_ain_map.get(nid, 1.0)) if pool_ain_map.get(nid, 0.0) > 0 else 0.0
        td = tao_day_map.get(nid, 0.0)
        ew = ew_map.get(nid, decode_emission_weights(None))
        own_daily = td * (ew["owner"] / 100.0)
        contribs = shares_by_lease.get(lid, [])
        sum_contrib_shares = sum(sh for _, sh in contribs)
        beneficiary_implied_share = max(0.0, 1.0 - sum_contrib_shares)
        unpaid_list = unpaid_by_lease.get(lid, [])
        acc_div = acc_div_map.get(lid, 0.0)
        rem_blocks = (dec["end_block"] - head) if dec["end_block"] is not None else None

        live_leases.append({
            "lease_id": lid,
            "netuid": nid,
            "subnet_name": sn_names.get(nid, f"SN{nid}"),
            "subnet_active": nid in owner_map,
            "subnet_daily_tao": round(td, 4),
            "owner_cut_pct": ew["owner"],
            "owner_daily_tao": round(own_daily, 4),
            "alpha_price_tao": round(price, 6),
            "autolock_enabled": autolock_map.get(nid, False),
            "beneficiary": dec["beneficiary"],
            "beneficiary_identity_v2": ck_names.get(dec["beneficiary_pub"], ""),
            "beneficiary_nonce": ben_nonce,
            "beneficiary_free_tao": round(ben_free_rao / 1e9, 4),
            "lessor_synthetic_coldkey": dec["coldkey"],
            "lessor_synthetic_hotkey": dec["hotkey"],
            "lessor_coldkey_free_tao": round(lck_free_rao / 1e9, 4),
            "lessor_coldkey_staked_alpha": round(lck_alpha, 2),
            "lessor_coldkey_staked_tao_equiv": round(lck_alpha * price, 2),
            "emissions_share_pct": dec["emissions_share_pct"],
            "retained_share_pct": 100 - dec["emissions_share_pct"],
            "end_block": dec["end_block"],
            "is_perpetual": dec["is_perpetual"],
            "blocks_remaining": rem_blocks,
            "days_remaining": round(rem_blocks / 7200.0, 1) if rem_blocks is not None else None,
            "cost_tao": dec["cost_tao"],
            "contributors_count": len(contribs),
            "contributors_share_sum_pct": round(sum_contrib_shares * 100.0, 4),
            "beneficiary_implied_share_pct": round(beneficiary_implied_share * 100.0, 4),
            "accumulated_lease_dividends_alpha": round(acc_div, 4),
            "accumulated_lease_dividends_tao_equiv": round(acc_div * price, 4),
            "unpaid_dividends_entries": len(unpaid_list),
            "unpaid_dividends_total_alpha": round(sum(a for _, a in unpaid_list), 4),
            "termination_hotkey_marker": term_hk_map.get(lid),
        })

    # Historical (non-live) lease coldkeys check for stranded TAO
    historical_lease_coldkeys = []
    for lid in range(next_lease_id):
        if lid in live_lease_ids:
            continue
        lpub = lease_coldkey_pub(lid)
        n, f_rao = parse_acct(lease_qvals.get(p_sys + b2c(lpub).hex()))
        if f_rao > 0 or n > 0:
            historical_lease_coldkeys.append({
                "lease_id": lid,
                "synthetic_coldkey": ss58_encode(lpub),
                "nonce": n,
                "stranded_free_tao": round(f_rao / 1e9, 6),
            })

    # =========================================================================
    # SECTION 3: RUNTIME WRAPPERS LIVE CHAIN STATE CHECKS
    # =========================================================================
    print("\n[Section 3] Checking live Sudo::Key, HashedAccounts state, and 14 small-order Ed25519 accounts...", flush=True)
    sudo_key_raw = rpc("state_getStorage", [pref("Sudo", "Key"), head_bh])
    sudo_pub = bytes.fromhex(sudo_key_raw[2:]) if sudo_key_raw and len(sudo_key_raw) == 66 else None
    hashed_enabled_raw = rpc("state_getStorage", [pref("AdminUtils", "HashedAccountsEnabled"), head_bh])
    hashed_deposit_raw = rpc("state_getStorage", [pref("HashedAccounts", "HashedAccountRegistrationDeposit"), head_bh])
    hashed_accts = fetch_all_keys("HashedAccounts", "Accounts", head_bh, cap=5000)
    hashed_mldsa = fetch_all_keys("HashedAccounts", "MlDsaAccounts", head_bh, cap=5000)
    hashed_derived = fetch_all_keys("HashedAccounts", "DerivedAuthorities", head_bh, cap=5000)
    hashed_evm = fetch_all_keys("HashedAccounts", "EvmAliases", head_bh, cap=5000)

    # Query all 14 small-order Ed25519 encodings (7 canonical + 7 sign-bit twins) + Sudo::Key account
    so_pubs = []
    for row in SMALL_ORDER_ENCODINGS:
        so_pubs.append(("canonical", row))
        twin = bytearray(row)
        twin[31] |= 0x80
        so_pubs.append(("sign_twin", bytes(twin)))

    w3_keys = [p_sys + b2c(pub).hex() for _, pub in so_pubs]
    if sudo_pub:
        w3_keys.append(p_sys + b2c(sudo_pub).hex())
    w3_vals = batch_query(w3_keys, head_bh)

    small_order_funded = []
    for kind, pub in so_pubs:
        n, f_rao = parse_acct(w3_vals.get(p_sys + b2c(pub).hex()))
        if f_rao > 0 or n > 0:
            small_order_funded.append({
                "kind": kind,
                "ss58": ss58_encode(pub),
                "pub_hex": pub.hex(),
                "nonce": n,
                "free_tao": round(f_rao / 1e9, 6),
            })

    sudo_nonce, sudo_free_rao = parse_acct(w3_vals.get(p_sys + b2c(sudo_pub).hex())) if sudo_pub else (0, 0)

    # =========================================================================
    # ASSEMBLE SUMMARY & FULL STRUCTURED OUTPUT
    # =========================================================================
    ret_days_sorted = sorted(it["days_of_ownercut_retained"] for it in owner_entries)
    alpha_ret_days_sorted = sorted(it["days_of_alpha_minted_retained"] for it in owner_entries)
    free_days_sorted = sorted(it["free_tao_days"] for it in owner_entries)

    # Clean owner_entries for JSON serialization
    top15_clean = []
    for it in owner_entries:
        top15_clean.append({
            "rank": it["rank"],
            "coldkey": it["coldkey"],
            "identity_v2": it["identity_v2"],
            "primary_subnet": it["primary_subnet"],
            "owned_subnet_count": it["owned_subnet_count"],
            "owner_daily_tao": it["owner_daily_tao"],
            "owner_daily_tao_nominal_18pct": it["owner_daily_tao_nominal_18pct"],
            "owner_daily_alpha_spot_tao": it["owner_daily_alpha_spot_tao"],
            "owner_annual_usd": it["owner_annual_usd"],
            "owner_annual_alpha_spot_usd": it["owner_annual_alpha_spot_usd"],
            "any_autolock_enabled": it["any_autolock_enabled"],
            "any_active_lock": it["any_active_lock"],
            "any_perpetual_lock": it["any_perpetual_lock"],
            "total_subnet_locked_tao": it["total_subnet_locked_tao"],
            "proxies_count": len(it["proxies"]),
            "proxies": it["proxies"],
            "free_tao_now": it["free_tao_now"],
            "free_tao_30d": it["free_tao_30d"],
            "free_tao_delta_30d": it["free_tao_delta_30d"],
            "free_tao_days": it["free_tao_days"],
            "nonce_now": it["nonce_now"],
            "nonce_30d": it["nonce_30d"],
            "txs_30d": it["txs_30d"],
            "own_subnet_alpha_tao_equiv": it["own_subnet_alpha_tao_equiv"],
            "days_of_ownercut_retained": it["days_of_ownercut_retained"],
            "days_of_alpha_minted_retained": it["days_of_alpha_minted_retained"],
            "root_sn0_stake_tao": it["root_sn0_stake_tao"],
            "latest_tx_block": it["latest_tx_block"],
            "latest_tx_age_days": it["latest_tx_age_days"],
            "latest_extrinsics": it["latest_extrinsics"],
            "prev_tx_block": it["prev_tx_block"],
            "prev_extrinsics": it["prev_extrinsics"],
            "subnets": it["subnets"],
        })

    top15_own_daily = sum(it["owner_daily_tao"] for it in top15_clean)
    top15_own_usd = sum(it["owner_annual_usd"] for it in top15_clean)
    top15_own_alpha_spot_daily = sum(it["owner_daily_alpha_spot_tao"] for it in top15_clean)

    section1_summary = {
        "active_non_root_subnets": len(active_nids),
        "unique_subnet_owner_coldkeys": len(by_owner),
        "chainwide_daily_tao_emissions": round(total_chain_tao_day, 2),
        "chainwide_ownercut_nominal_18pct_daily_tao": round(total_chain_ownercut_nominal18_day, 2),
        "chainwide_ownercut_nominal_18pct_annual_usd": round(total_chain_ownercut_nominal18_day * 365.0 * tao_usd, 0),
        "chainwide_ownercut_actual_daily_tao": round(total_chain_ownercut_actual_day, 2),
        "chainwide_ownercut_actual_annual_usd": round(total_chain_ownercut_actual_day * 365.0 * tao_usd, 0),
        "chainwide_ownercut_alpha_minted_spot_daily_tao": round(total_chain_ownercut_alpha_spot_day, 2),
        "chainwide_ownercut_alpha_minted_spot_annual_usd": round(total_chain_ownercut_alpha_spot_day * 365.0 * tao_usd, 0),
        "chainwide_autolock_enabled_count": len(autolock_enabled_nids),
        "chainwide_autolock_enabled_netuids": autolock_enabled_nids,
        "top15_owners_daily_tao": round(top15_own_daily, 2),
        "top15_owners_share_of_chainwide_ownercut_pct": round(top15_own_daily / max(total_chain_ownercut_actual_day, 1e-9) * 100.0, 2),
        "top15_owners_annual_usd": round(top15_own_usd, 0),
        "top15_owners_alpha_minted_spot_daily_tao": round(top15_own_alpha_spot_daily, 2),
        "top15_median_days_of_ownercut_retained": ret_days_sorted[len(ret_days_sorted) // 2],
        "top15_median_days_of_alpha_minted_retained": alpha_ret_days_sorted[len(alpha_ret_days_sorted) // 2],
        "top15_median_free_tao_days": free_days_sorted[len(free_days_sorted) // 2],
        "top15_owners_holding_lt_1_day_alpha": sum(1 for it in top15_clean if it["days_of_ownercut_retained"] < 1.0),
        "top15_owners_holding_lt_7_days_alpha": sum(1 for it in top15_clean if it["days_of_ownercut_retained"] < 7.0),
        "top15_owners_holding_ge_30_days_alpha": sum(1 for it in top15_clean if it["days_of_ownercut_retained"] >= 30.0),
        "top15_owners_with_autolock_enabled": sum(1 for it in top15_clean if it["any_autolock_enabled"]),
        "top15_owners_with_active_lock": sum(1 for it in top15_clean if it["any_active_lock"]),
        "top15_owners_with_proxies": sum(1 for it in top15_clean if it["proxies_count"] > 0),
        "top15_owners_with_zero_root_stake": sum(1 for it in top15_clean if it["root_sn0_stake_tao"] < 1.0),
        "top15_owners_total_own_subnet_alpha_tao_equiv": round(sum(it["own_subnet_alpha_tao_equiv"] for it in top15_clean), 2),
        "top15_owners_total_free_tao": round(sum(it["free_tao_now"] for it in top15_clean), 2),
        "top15_owners_total_root_sn0_tao": round(sum(it["root_sn0_stake_tao"] for it in top15_clean), 2),
        "top15_owners_total_txs_30d": sum(it["txs_30d"] for it in top15_clean),
        "top15_direct_cex_destinations_in_latest_prev_tx": [
            {"dest": a, **p} for a, p in dest_profiles.items() if p["known_label"]
        ],
        "top15_shared_destinations_in_latest_prev_tx": {
            a: p["used_by_owners"] for a, p in dest_profiles.items() if len(p["used_by_owners"]) >= 2
        },
        "top15_reaped_zero_nonce_destinations_count": sum(1 for p in dest_profiles.values() if p["is_reaped_zero_nonce"]),
    }

    section2_rust_audit = {
        "source_files_audited": [
            "pallets/subtensor/src/subnets/leasing.rs",
            "pallets/subtensor/src/subnets/dissolution.rs",
            "pallets/subtensor/src/staking/remove_stake.rs",
            "pallets/subtensor/src/staking/stake_utils.rs",
            "pallets/subtensor/src/staking/lock.rs",
            "pallets/subtensor/src/subnets/emission_weights.rs",
            "pallets/subtensor/src/coinbase/run_coinbase.rs",
            "runtime/src/proxy_filters/mod.rs",
            "runtime/src/proxy_filters/call_groups.rs",
        ],
        "verified_findings": [
            {
                "id": "LEASE-1",
                "severity": "HIGH",
                "title": "Subnet dissolution permanently strands settled TAO (and any legacy lock refund) in keyless lease.coldkey",
                "references": [
                    "pallets/subtensor/src/subnets/leasing.rs:91,684-688",
                    "pallets/subtensor/src/staking/remove_stake.rs:610,688,984-1005",
                    "pallets/subtensor/src/subnets/dissolution.rs:357-377",
                    "runtime/src/proxy_filters/mod.rs:47-54",
                ],
                "details": (
                    "During dissolution, destroy_alpha_in_out_stakes_settle_stakes credits pro-rata TAO for the synthetic "
                    "lease position (retained (1 - emissions_share) owner cut + undistributed AccumulatedLeaseDividends + "
                    "SubnetLeaseUnpaidDividends) directly to lease.coldkey's free balance, and destroy_alpha_in_out_stakes "
                    "credits any legacy SubnetLocked refund to SubnetOwner == lease.coldkey. Then remove_network_map_parameters "
                    "deletes SubnetLeases, SubnetLeaseShares, SubnetLeaseUnpaidDividends, AccumulatedLeaseDividends, and "
                    "SubnetUidToLeaseId without sweeping TAO from lease.coldkey or removing its beneficiary proxy/providers. "
                    "Because lease.coldkey = blake2_256(SCALE(('leasing/coldkey', lease_id))) has no private key and "
                    "ProxyType::SubnetLeaseBeneficiary prohibits balance transfers, all TAO settled to lease.coldkey is "
                    "permanently stranded."
                ),
            },
            {
                "id": "LEASE-2",
                "severity": "MEDIUM",
                "title": "Perpetual leases (end_block == None) with emissions_share < 100% permanently lock the retained (1 - emissions_share) owner cut",
                "references": [
                    "pallets/subtensor/src/subnets/leasing.rs:207-210,533-534,666-682",
                    "runtime/src/proxy_filters/mod.rs:47-54",
                ],
                "details": (
                    "do_terminate_lease unconditionally rejects end_block == None with Error::LeaseHasNoEndBlock. "
                    "Because distribute_leased_network_dividends only pays out emissions_share of the owner cut and "
                    "ProxyType::SubnetLeaseBeneficiary allows no stake-removal or transfer calls, the retained "
                    "(1 - emissions_share) fraction accumulates permanently on keyless lease.coldkey with no withdrawal path."
                ),
            },
            {
                "id": "LEASE-3",
                "severity": "MEDIUM",
                "title": "Fatal beneficiary remainder payout in distribute_leased_network_dividends can stall all contributor dividend distributions",
                "references": [
                    "pallets/subtensor/src/subnets/leasing.rs:561-562,624-659",
                    "pallets/subtensor/src/staking/stake_utils.rs:1438-1455,1590-1596",
                    "pallets/subtensor/src/staking/lock.rs:1843",
                ],
                "details": (
                    "Unlike individual contributor payouts (isolated in per-contributor storage layers and deferred to "
                    "SubnetLeaseUnpaidDividends on failure), the beneficiary remainder transfer uses transfer_stake_within_subnet "
                    "(StakeTransferPurpose::User, enforcing tao_equivalent >= DefaultMinTransfer) with `?` in the outer "
                    "with_storage_layer. If beneficiary_cut_alpha > 0 fails — e.g., rounding dust or small beneficiary share "
                    "below DefaultMinTransfer, or beneficiary reserved as a coldkey swap destination (lock.rs:1843) — the "
                    "entire outer transaction rolls back, cancelling all contributor dividend payouts for that 100-block interval."
                ),
            },
        ],
        "honest_clean_checks": [
            "Owner-cut floor anti-griefing: SubnetCreatedViaLease persists even after lease termination (leasing.rs:128-129, emission_weights.rs:11,355-357), preventing the beneficiary from cutting slot 2 (owner) below the 18% launch default.",
            "Auto-lock anti-griefing: Although ProxyType::SubnetLeaseBeneficiary permits sudo_set_owner_cut_auto_lock_enabled, run_coinbase.rs:806-814 passes leased_owner_cut_retained (owner_cut - contributors_cut) to auto_lock_owner_cut, so contributor dividends are never auto-locked.",
            "Strict proxy scoping: ProxyType::SubnetLeaseBeneficiary (runtime/src/proxy_filters/mod.rs:47-54) permits only SubnetActivationCalls, SubnetIdentityCalls, SubnetManagementCalls, and ServiceCalls — zero transfer, staking, key-swap, proxy, or multisig escape hatches.",
            "Atomic termination & debt protection: do_terminate_lease (leasing.rs:223-305) crystallizes accumulated dividends and refuses to transfer residual stake or remove SubnetLeases until all SubnetLeaseUnpaidDividends rows settle.",
        ],
    }

    hashed_enabled_bool = decode_bool(hashed_enabled_raw)
    hashed_total_registered = len(hashed_accts) + len(hashed_mldsa) + len(hashed_derived) + len(hashed_evm)
    section3_wrappers_audit = {
        "live_chain_checks": {
            "sudo_key": ss58_encode(sudo_pub) if sudo_pub else None,
            "sudo_key_identity_v2": ck_names.get(sudo_pub, "") if sudo_pub else "",
            "sudo_key_nonce": sudo_nonce,
            "sudo_key_free_tao": round(sudo_free_rao / 1e9, 4),
            "hashed_accounts_enabled": hashed_enabled_bool,
            "hashed_account_registration_deposit_tao": round(decode_u64(hashed_deposit_raw) / 1e9, 4) if hashed_deposit_raw else None,
            "hashed_accounts_v1_count": len(hashed_accts),
            "hashed_mldsa_accounts_count": len(hashed_mldsa),
            "hashed_derived_authorities_count": len(hashed_derived),
            "hashed_evm_aliases_count": len(hashed_evm),
            "small_order_ed25519_checked_count": len(so_pubs),
            "small_order_ed25519_funded_or_used": small_order_funded,
        },
        "files": {
            "sudo_wrapper.rs": {
                "lines": 84,
                "verdict": "CLEAN_MEMPOOL_GUARD_NO_CALL_RESTRICTION",
                "summary": (
                    "SudoTransactionExtension (runtime/src/lib.rs:1782) validates only top-level pallet_sudo::Call extrinsics "
                    "at transaction-pool validation time, rejecting any signer != Sudo::Key (or when Sudo::Key is None) with "
                    "InvalidTransaction::BadSigner. It imposes ZERO restrictions on what calls the Sudo key itself can dispatch "
                    "(full unrestricted Root). Proxy-wrapped Sudo calls (ProxyType::Any / SudoUncheckedSetCode) do not match "
                    "top-level IsSubType::<pallet_sudo::Call>, but require an explicit proxy grant from the Sudo key and do not "
                    "receive OPERATIONAL_DISPATCH_PRIORITY (ChargeTransactionPaymentWrapper::is_sudo_signer checks outer signer)."
                ),
            },
            "fee_filters.rs": {
                "lines": 41,
                "companion_file": "runtime/src/transaction_payment_wrapper.rs (1543 lines)",
                "verdict": "CLEAN_TIP_STRIPPED_WITH_BOUNDED_HOTKEY_FEE_EXPOSURE",
                "summary": (
                    "ColdkeyPaysFeeCalls redirects protocol inclusion fees for 17 hotkey-signed calls (12 weight calls, "
                    "serve_axon/tls/prometheus, associate_evm_key, Commitments::set_commitment) to Owner(hotkey). "
                    "Clean security check: ChargeTransactionPaymentWrapper::validate (lines 300-309) forcibly zeros the "
                    "signer-chosen tip whenever fee payer is redirected (either via Proxy RealPaysFee up to depth 3 or "
                    "ColdkeyPaysFeeCalls), preventing tip-draining attacks, and clamps non-sudo tx priority to "
                    "NORMAL_DISPATCH_BASE_PRIORITY even for Operational calls. Residual UX trade-off: a compromised hotkey "
                    "can still spend its coldkey's free TAO on normal protocol inclusion fees for those 17 calls."
                ),
            },
            "staking_fee.rs": {
                "lines": 1307,
                "verdict": "BLOCK_WEIGHT_SAFE_BUT_HIGH_FEE_SUBSIDY_ASYMMETRY",
                "summary": (
                    "FeeWeightDiscount applies four fee-only subsidies (descending through Utility batches/derivatives and "
                    "Proxy wrappers, explicitly excluding Utility::with_weight): (1) StakingHotkeys scan billed at 4 vs 256 "
                    "keys, (2) claim_root* billed at 4 vs 256 units, (3) swap_basket/stake_into_basket billed at 4 vs 256 rows, "
                    "and (4) fee_weight_cap_459 hard-capping ref_time fees for 24 SubtensorModule calls to specVersion 459 "
                    "levels (e.g., unstake_all capped at 225,000,000 ref_time despite scanning up to TotalNetworks). "
                    "Clean check: CheckWeight still enforces full declared/actual weight, preventing block-overflow DoS. "
                    "Economic finding: heavy calls consume 20x-64x more actual block weight than billed (staking_fee.rs:638 "
                    "unit test explicitly asserts >20x weight at identical fee), creating a subsidized block-congestion asymmetry."
                ),
            },
            "small_order.rs": {
                "lines": 94,
                "verdict": "CLEAN_FOR_STANDARD_ACCOUNTS_MINOR_GAP_IN_HASHED_V1_ED25519",
                "summary": (
                    "NOT a trading/fee filter: defines the 7 canonical Ed25519 8-torsion encodings (14 with 0x80 sign-bit "
                    "twins, matching libsodium ge25519_has_small_order) to block ZIP-215 small-order signature forgery where "
                    "a forged signature verifies for every message. Wired into CheckNonZeroSender::validate "
                    "(runtime/src/check_nonzero_sender.rs:60-64, runtime/src/lib.rs:1772), protecting all ordinary accounts. "
                    f"Minor defense-in-depth omission (live since HashedAccountsEnabled={hashed_enabled_bool}, though 0 V1 "
                    "accounts exist on Finney today): AccountAuthorization::V1 with Scheme::Ed25519 in "
                    "runtime/src/hashed_extrinsic.rs:250-264 verifies against address.public_key (distinct from outer AccountId "
                    "`who`) and does not call is_small_order_ed25519_encoding(&address.public_key)."
                ),
            },
            "hashed_auth.rs": {
                "lines": 1289,
                "companion_files": [
                    "runtime/src/hashed_extrinsic.rs (421 lines)",
                    "pallets/hashed-accounts/src/lib.rs (574 lines)",
                ],
                "verdict": (
                    "LIVE_ENABLED_ZERO_ADOPTION_STRONG_SECURITY_ENGINEERING"
                    if hashed_enabled_bool and hashed_total_registered == 0
                    else "STRONG_SECURITY_ENGINEERING"
                ),
                "summary": (
                    "Wire-transparent AccountTxExtension supporting V1 rotating Sr25519/Ed25519, ML-DSA-65, Falcon-512/1024, "
                    "and derived PQ authorities (Multisig/Derivative/PureProxy, depth <= 15, nodes <= 1023). "
                    f"Live status on Finney: HashedAccountsEnabled={hashed_enabled_bool} with {hashed_total_registered} "
                    "registered entries across all 4 storage maps (Accounts, MlDsaAccounts, DerivedAuthorities, EvmAliases). "
                    "Clean security checks: (a) prepare_pq_authority (lines 382-444) rejects PQ activation if any existing "
                    "hotkey owner, proxy delegate, coldkey swap, multisig, proxy announcement, or live limit-order approval "
                    "lacks PQ floor; (b) bounded_registration_extrinsic (lines 494-520) enforces 16 KiB / 64 KiB bounds via "
                    "Executive dispatch context before reading System::ExtrinsicData; (c) Checkable::check enforces max_block "
                    "weight & registry validity before PQ matrix expansion; (d) CheckedExtrinsic::apply rolls back failed "
                    "inner calls while advance runs in prepare to prevent generation replay."
                ),
            },
        },
    }

    elapsed = round(time.time() - t0, 2)
    out_obj = {
        "audit_number": 76,
        "audit_name": "Bittensor Top-15 SubnetOwner Cash-Out & Retention, Live SubnetLeases Security & Census, and Runtime Security Wrappers Audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_head_block": head,
        "finney_30d_block": block_30d,
        "spec_version": spec_ver,
        "tao_usd_oracle": tao_usd,
        "tao_usd_oracle_fed_at_block": oracle_fed_at,
        "section1_top15_subnet_owners": {
            "summary": section1_summary,
            "top15_owners": top15_clean,
            "decoded_destination_profiles": dest_profiles,
        },
        "section2_subnet_leases": {
            "summary": {
                "next_subnet_lease_id": next_lease_id,
                "live_subnet_leases_count": len(live_leases),
                "live_crowdloans_count": len(crowdloan_keys),
                "uid_to_lease_entries_count": len(uid_to_lease_kv),
                "subnets_created_via_lease_persistent_count": len(via_lease_nids),
                "subnets_created_via_lease_netuids": via_lease_nids,
                "live_leases_combined_daily_tao": round(sum(l["subnet_daily_tao"] for l in live_leases), 2),
                "live_leases_combined_owner_daily_tao": round(sum(l["owner_daily_tao"] for l in live_leases), 2),
                "live_leases_perpetual_count": sum(1 for l in live_leases if l["is_perpetual"]),
                "live_leases_perpetual_with_lt_100pct_share": [
                    l["lease_id"] for l in live_leases if l["is_perpetual"] and l["emissions_share_pct"] < 100
                ],
                "live_leases_with_unpaid_dividends": sum(1 for l in live_leases if l["unpaid_dividends_entries"] > 0),
                "live_leases_total_staked_on_lessor_coldkey_tao_equiv": round(
                    sum(l["lessor_coldkey_staked_tao_equiv"] for l in live_leases), 2
                ),
                "default_min_transfer_tao": default_min_transfer_tao,
                "historical_nonlive_lease_coldkeys_with_stranded_tao": historical_lease_coldkeys,
                "historical_stranded_tao_total": round(sum(x["stranded_free_tao"] for x in historical_lease_coldkeys), 6),
            },
            "live_leases": live_leases,
            "rust_security_audit": section2_rust_audit,
        },
        "section3_runtime_wrappers": section3_wrappers_audit,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"\nWrote {OUT} in {elapsed}s", flush=True)

    # Concise stdout summary
    print("\n=== SECTION 1: TOP-15 SUBNETOWNER COLDKEYS ===")
    print(json.dumps(section1_summary, indent=2))
    for r in top15_clean:
        le = r["latest_extrinsics"][0]["call"] if r["latest_extrinsics"] else {}
        dests = r["latest_extrinsics"][0]["destinations"] if r["latest_extrinsics"] else []
        d_str = dests[0][:12] + (".." if dests else "") if dests else "-"
        if dests and dest_profiles.get(dests[0], {}).get("known_label"):
            d_str = dest_profiles[dests[0]]["known_label"]
        print(
            f"#{r['rank']:2d} {r['primary_subnet'][:16]:16s} ({r['owned_subnet_count']}sn) "
            f"| {r['owner_daily_tao']:6.2f} TAO/d (${r['owner_annual_usd']/1e6:4.2f}M/yr) "
            f"| alpha={r['own_subnet_alpha_tao_equiv']:8.1f} TAO ({r['days_of_ownercut_retained']:6.1f}d / {r['days_of_alpha_minted_retained']:5.1f}d-mint) "
            f"| free={r['free_tao_now']:6.1f} ({r['free_tao_days']:4.1f}d) "
            f"| root={r['root_sn0_stake_tao']:6.1f} | autoL={str(r['any_autolock_enabled']):5s} | prox={r['proxies_count']} "
            f"| txs30d={r['txs_30d']:3d} | last={le.get('pallet','?')}::{le.get('call','?')} -> {d_str}"
        )

    print("\n=== SECTION 2: LIVE SUBNET LEASES ===")
    print(json.dumps(out_obj["section2_subnet_leases"]["summary"], indent=2))
    for l in live_leases:
        print(
            f"  Lease #{l['lease_id']:2d} SN{l['netuid']:3d} ({l['subnet_name'][:14]:14s}) | "
            f"share={l['emissions_share_pct']:3d}% | end={str(l['end_block']):>9s} ({l['days_remaining']}d) | "
            f"sub={l['subnet_daily_tao']:5.1f} TAO/d | own={l['owner_daily_tao']:5.2f} TAO/d | "
            f"contribs={l['contributors_count']:3d} ({l['contributors_share_sum_pct']:5.1f}%) | "
            f"lessor_stake={l['lessor_coldkey_staked_tao_equiv']:7.1f} TAO | unpaid={l['unpaid_dividends_entries']} | "
            f"ben={l['beneficiary'][:12]}.. ({l['beneficiary_identity_v2'] or 'unnamed'})"
        )

    print("\n=== SECTION 3: RUNTIME WRAPPERS LIVE CHECKS ===")
    print(json.dumps(section3_wrappers_audit["live_chain_checks"], indent=2))


if __name__ == "__main__":
    main()
