#!/usr/bin/env python3
"""
Audit #77 — Bittensor L1 Multi-Mechanism Emissions, Pallet-Drand / Timelocked
Commit-Reveal (CRv3/CRv4), Subnet Registration & Pruning Mechanics, and
Pallet-Crowdloan Rust Security + Live Finney State Audit ($0.00).

Primary-source Rust verification:
  - Repository: opentensor/subtensor @ 24e1fc7b12ea7ce9d390925dac602ba961997824 (release-497)
  - Live chain: Finney Archive RPC (specVersion 497), single finalized block snapshot.

Three audit pillars:
  1. Multi-Mechanism Emissions Census across all active non-Root subnets:
     - MechanismCountCurrent (Twox64Concat<NetUid> -> u8, default 1)
     - MechanismEmissionSplit (Twox64Concat<NetUid> -> Option<Vec<u16>>)
     - Per-mechanism Incentive (Identity<NetUidStorageIndex = netuid + mecid*4096> -> Vec<u16>)
     - Emission (Identity<NetUid> -> Vec<u64>), Active, Burn, MinerBurned, SubnetEpochConsensus
     - Owner / hotkey concentration & burn-UID analysis for every multi-mechanism subnet
     - Empirical on-chain verification of mechanism.rs:952,980 Yuma Emission<T> double-weighting bug

  2. Pallet-Drand & Timelocked Commit-Reveal (CRv3/CRv4) Trust Model & Live State:
     - Drand::BeaconConfig (verified byte-for-byte against hardcoded Quicknet G2 pubkey),
       LastStoredRound, OldestStoredRound, NextUnsignedAt, Pulses contiguity & freshness
     - Trailing 20 finalized blocks scan for Drand::write_pulse unsigned extrinsic cadence
     - SubtensorModule::CommitRevealWeightsVersion, CommitRevealWeightsEnabled (default True),
       RevealPeriodEpochs (default 1), MaxTimelockedCommitsPerHotkey (default 10),
       SubnetEpochIndex, TimelockedWeightCommits (full decode), plus legacy WeightCommits /
       CRV3WeightCommits / CRV3WeightCommitsV2 orphan census

  3. Subnet Registration / Pruning Mechanics & Pallet-Crowdloan Security + Live Census:
     - SubnetLimit vs active non-Root count + DissolveCleanupQueue + NetworkRegistrationQueue
     - NetworkImmunityPeriod, NetworkRegisteredAt, FirstEmissionBlockNumber, SubnetMovingPrice
       (I96F32), SubnetMechanism -> exact replay of get_network_to_prune() ranking
     - Crowdloan::NextCrowdloanId, CurrentCrowdloanId, Crowdloans (full decode including
       Option<BoundedCall>), MaxContributions, Contributions (full reconciliation), and
       System::Account free TAO check across ALL derived funds_accounts (0..NextCrowdloanId)
"""

from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import struct
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = (
    pathlib.Path(__file__).resolve().parent
    / "results"
    / "bittensor_mechanisms_drand_pruning_and_crowdloan_audit.json"
)

SUBTENSOR_COMMIT = "24e1fc7b12ea7ce9d390925dac602ba961997824"
GLOBAL_MAX_SUBNET_COUNT = 4096
MAX_KEPT_PULSES = 216_000
QUICKNET_GENESIS_TIME = 1_692_803_367
QUICKNET_PERIOD_SEC = 3
QUICKNET_PUBKEY_BYTES = bytes(
    [
        131, 207, 15, 40, 150, 173, 238, 126, 184, 181, 240, 31, 202, 211, 145, 34, 18,
        196, 55, 224, 7, 62, 145, 31, 185, 0, 34, 211, 231, 96, 24, 60, 140, 75, 69, 11,
        106, 10, 108, 58, 198, 165, 119, 106, 45, 16, 100, 81, 13, 31, 236, 117, 140, 146,
        28, 194, 43, 14, 23, 230, 58, 175, 75, 203, 94, 214, 99, 4, 222, 156, 248, 9, 189,
        39, 76, 167, 59, 171, 74, 245, 166, 233, 199, 106, 75, 192, 158, 118, 234, 232,
        153, 30, 245, 236, 228, 90,
    ]
)

RPC_PACE_SEC = 0.60
_LAST_RPC_TS = 0.0
_RPC_CALL_COUNT = 0

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def _pace():
    global _LAST_RPC_TS
    now = time.monotonic()
    wait = RPC_PACE_SEC - (now - _LAST_RPC_TS)
    if wait > 0:
        time.sleep(wait)
    _LAST_RPC_TS = time.monotonic()


def rpc(method: str, params=None):
    global _RPC_CALL_COUNT
    payload = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}
    ).encode()
    for attempt in range(10):
        _pace()
        try:
            _RPC_CALL_COUNT += 1
            req = urllib.request.Request(
                RPC, data=payload, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                obj = json.loads(resp.read())
            if "error" in obj:
                raise RuntimeError(f"RPC error {method}: {obj['error']}")
            return obj["result"]
        except urllib.error.HTTPError as e:
            if attempt == 9:
                raise
            backoff = min(30.0, (2.0 if e.code == 429 else 1.2) * (1.7 ** attempt))
            print(f"[warn] HTTP {e.code} on {method}, backing off {backoff:.1f}s...", flush=True)
            time.sleep(backoff)
        except Exception as e:
            if attempt == 9:
                raise
            backoff = min(20.0, 1.2 * (1.6 ** attempt))
            print(f"[warn] {type(e).__name__} on {method}: {e}; retry in {backoff:.1f}s", flush=True)
            time.sleep(backoff)


def query_storage_chunked(keys: list[str], bh: str, chunk_size: int = 250) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    if not keys:
        return out
    for i in range(0, len(keys), chunk_size):
        chunk = keys[i : i + chunk_size]
        res = rpc("state_queryStorageAt", [chunk, bh])
        if res and res[0].get("changes"):
            for k, v in res[0]["changes"]:
                out[k] = v
    return out


def get_all_keys(prefix: str, bh: str, page_size: int = 1000, cap: int = 50000) -> tuple[list[str], bool]:
    out: list[str] = []
    last = None
    capped = False
    while True:
        batch = rpc("state_getKeysPaged", [prefix, page_size, last, bh])
        if not batch:
            break
        out.extend(batch)
        if len(out) >= cap:
            capped = True
            break
        if len(batch) < page_size:
            break
        last = batch[-1]
    return out, capped


# ---- Substrate hashing & encoding ----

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


def twox64_concat(raw: bytes) -> str:
    return struct.pack("<Q", xxhash64(raw, 0)).hex() + raw.hex()


def blake2_128_concat(raw: bytes) -> str:
    return hashlib.blake2b(raw, digest_size=16).hexdigest() + raw.hex()


def pref(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def key_id_u16(pallet: str, item: str, val: int) -> str:
    return pref(pallet, item) + struct.pack("<H", val).hex()


def key_id_u16_u16(pallet: str, item: str, k1: int, k2: int) -> str:
    return pref(pallet, item) + struct.pack("<HH", k1, k2).hex()


def key_twox64_u16(pallet: str, item: str, val: int) -> str:
    return pref(pallet, item) + twox64_concat(struct.pack("<H", val))


def key_blake2_u16(pallet: str, item: str, val: int) -> str:
    return pref(pallet, item) + blake2_128_concat(struct.pack("<H", val))


def key_blake2_u64(pallet: str, item: str, val: int) -> str:
    return pref(pallet, item) + blake2_128_concat(struct.pack("<Q", val))


def key_blake2_bytes(pallet: str, item: str, raw: bytes) -> str:
    return pref(pallet, item) + blake2_128_concat(raw)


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


def derive_crowdloan_funds_account(crowdloan_id: int) -> bytes:
    """PalletId(*b'bt/cloan').into_sub_account_truncating(id: u32)."""
    raw = b"modl" + b"bt/cloan" + struct.pack("<I", crowdloan_id)
    return raw.ljust(32, b"\x00")[:32]


# ---- SCALE decoders ----

def decode_compact(b: bytes, pos: int) -> tuple[int, int]:
    mode = b[pos] & 3
    if mode == 0:
        return b[pos] >> 2, pos + 1
    if mode == 1:
        return struct.unpack_from("<H", b, pos)[0] >> 2, pos + 2
    if mode == 2:
        return struct.unpack_from("<I", b, pos)[0] >> 2, pos + 4
    ln = (b[pos] >> 2) + 4
    return int.from_bytes(b[pos + 1 : pos + 1 + ln], "little"), pos + 1 + ln


def decode_bytes(b: bytes, pos: int) -> tuple[bytes, int]:
    ln, pos = decode_compact(b, pos)
    return b[pos : pos + ln], pos + ln


def decode_vec_u16(hex_val: str | None) -> list[int]:
    if not hex_val:
        return []
    b = bytes.fromhex(hex_val[2:])
    ln, pos = decode_compact(b, 0)
    return list(struct.unpack_from(f"<{ln}H", b, pos))


def decode_vec_u64(hex_val: str | None) -> list[int]:
    if not hex_val:
        return []
    b = bytes.fromhex(hex_val[2:])
    ln, pos = decode_compact(b, 0)
    return list(struct.unpack_from(f"<{ln}Q", b, pos))


def decode_vec_bool(hex_val: str | None) -> list[bool]:
    if not hex_val:
        return []
    b = bytes.fromhex(hex_val[2:])
    ln, pos = decode_compact(b, 0)
    return [bool(x) for x in b[pos : pos + ln]]


def decode_u8(hex_val: str | None, default: int = 0) -> int:
    if not hex_val:
        return default
    return bytes.fromhex(hex_val[2:])[0]


def decode_u16(hex_val: str | None, default: int = 0) -> int:
    if not hex_val:
        return default
    return struct.unpack_from("<H", bytes.fromhex(hex_val[2:]), 0)[0]


def decode_u32(hex_val: str | None, default: int = 0) -> int:
    if not hex_val:
        return default
    return struct.unpack_from("<I", bytes.fromhex(hex_val[2:]), 0)[0]


def decode_u64(hex_val: str | None, default: int = 0) -> int:
    if not hex_val:
        return default
    return struct.unpack_from("<Q", bytes.fromhex(hex_val[2:]), 0)[0]


def decode_bool(hex_val: str | None, default: bool = False) -> bool:
    if not hex_val:
        return default
    return bool(bytes.fromhex(hex_val[2:])[0])


def decode_i96f32(hex_val: str | None) -> float:
    if not hex_val:
        return 0.0
    raw = int.from_bytes(bytes.fromhex(hex_val[2:]), "little", signed=True)
    return raw / float(1 << 32)


def decode_u96f32(hex_val: str | None) -> float:
    if not hex_val:
        return 0.0
    raw = int.from_bytes(bytes.fromhex(hex_val[2:]), "little", signed=False)
    return raw / float(1 << 32)


def decode_subnet_name(hex_val: str | None) -> str:
    if not hex_val:
        return ""
    try:
        b = bytes.fromhex(hex_val[2:])
        name_bytes, _ = decode_bytes(b, 0)
        return name_bytes.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def decode_beacon_config(hex_val: str | None) -> dict:
    if not hex_val:
        return {"stored_on_chain": False, "uses_default_quicknet_config": True}
    b = bytes.fromhex(hex_val[2:])
    pos = 0
    pk, pos = decode_bytes(b, pos)
    period = struct.unpack_from("<I", b, pos)[0]; pos += 4
    genesis_time = struct.unpack_from("<I", b, pos)[0]; pos += 4
    chain_hash, pos = decode_bytes(b, pos)
    group_hash, pos = decode_bytes(b, pos)
    scheme_id, pos = decode_bytes(b, pos)
    beacon_id, pos = decode_bytes(b, pos)
    return {
        "stored_on_chain": True,
        "public_key_len": len(pk),
        "public_key_hex": pk.hex(),
        "matches_hardcoded_quicknet_pubkey": pk == QUICKNET_PUBKEY_BYTES,
        "period_sec": period,
        "genesis_time_unix": genesis_time,
        "hash_hex": chain_hash.hex(),
        "group_hash_hex": group_hash.hex(),
        "scheme_id": scheme_id.decode("utf-8", errors="replace"),
        "beacon_id": beacon_id.decode("utf-8", errors="replace"),
        "trailing_bytes": len(b) - pos,
    }


def decode_pulse(hex_val: str | None) -> dict | None:
    if not hex_val:
        return None
    b = bytes.fromhex(hex_val[2:])
    pos = 0
    rnd = struct.unpack_from("<Q", b, pos)[0]; pos += 8
    rand_bytes, pos = decode_bytes(b, pos)
    sig_bytes, pos = decode_bytes(b, pos)
    sha_ok = hashlib.sha256(sig_bytes).digest() == rand_bytes
    return {
        "round": rnd,
        "randomness_len": len(rand_bytes),
        "signature_len": len(sig_bytes),
        "sha256_sig_matches_randomness": sha_ok,
        "randomness_hex": rand_bytes.hex(),
    }


def decode_timelocked_queue(hex_val: str) -> list[dict]:
    """VecDeque<(AccountId(32), u64 commit_block, BoundedVec<u8> ciphertext, u64 reveal_round)>."""
    b = bytes.fromhex(hex_val[2:])
    count, pos = decode_compact(b, 0)
    entries = []
    for _ in range(count):
        who = ss58_encode(b[pos : pos + 32]); pos += 32
        commit_block = struct.unpack_from("<Q", b, pos)[0]; pos += 8
        ciphertext, pos = decode_bytes(b, pos)
        reveal_round = struct.unpack_from("<Q", b, pos)[0]; pos += 8
        entries.append({
            "hotkey": who,
            "commit_block": commit_block,
            "ciphertext_bytes": len(ciphertext),
            "reveal_round": reveal_round,
        })
    assert pos == len(b), f"Timelocked queue trailing bytes: {len(b) - pos}"
    return entries


def decode_bounded_call(b: bytes, pos: int) -> tuple[dict, int]:
    """frame_support::traits::Bounded<Call, BlakeTwo256>."""
    tag = b[pos]; pos += 1
    if tag == 0:  # Legacy { hash: H256 }
        h = b[pos : pos + 32].hex(); pos += 32
        return {"variant": "Legacy", "hash": "0x" + h}, pos
    if tag == 1:  # Inline(BoundedVec<u8, 128>)
        raw, pos = decode_bytes(b, pos)
        pallet_idx = raw[0] if len(raw) >= 1 else None
        call_idx = raw[1] if len(raw) >= 2 else None
        return {
            "variant": "Inline",
            "len": len(raw),
            "pallet_index": pallet_idx,
            "call_index": call_idx,
            "raw_hex": "0x" + raw.hex(),
        }, pos
    if tag == 2:  # Lookup { hash: H256, len: u32 }
        h = b[pos : pos + 32].hex(); pos += 32
        ln = struct.unpack_from("<I", b, pos)[0]; pos += 4
        return {"variant": "Lookup", "hash": "0x" + h, "len": ln}, pos
    raise ValueError(f"Unknown Bounded variant tag: {tag}")


def decode_crowdloan_info(cid: int, hex_val: str, current_block: int) -> tuple[dict, bytes]:
    b = bytes.fromhex(hex_val[2:])
    pos = 0
    creator = ss58_encode(b[pos : pos + 32]); pos += 32
    deposit_rao = struct.unpack_from("<Q", b, pos)[0]; pos += 8
    min_contrib_rao = struct.unpack_from("<Q", b, pos)[0]; pos += 8
    end_block = struct.unpack_from("<I", b, pos)[0]; pos += 4
    cap_rao = struct.unpack_from("<Q", b, pos)[0]; pos += 8
    funds_raw = b[pos : pos + 32]
    funds_acc = ss58_encode(funds_raw); pos += 32
    raised_rao = struct.unpack_from("<Q", b, pos)[0]; pos += 8
    has_target = b[pos]; pos += 1
    target_address = None
    if has_target == 1:
        target_address = ss58_encode(b[pos : pos + 32]); pos += 32
    elif has_target != 0:
        raise ValueError(f"Invalid Option<AccountId> tag {has_target} for crowdloan {cid}")
    has_call = b[pos]; pos += 1
    call_info = None
    if has_call == 1:
        call_info, pos = decode_bounded_call(b, pos)
    elif has_call != 0:
        raise ValueError(f"Invalid Option<BoundedCall> tag {has_call} for crowdloan {cid}")
    finalized = bool(b[pos]); pos += 1
    contributors_count = struct.unpack_from("<I", b, pos)[0]; pos += 4
    assert pos == len(b), f"Crowdloan {cid} trailing bytes: {len(b) - pos}"

    expected_funds_raw = derive_crowdloan_funds_account(cid)
    return {
        "id": cid,
        "creator": creator,
        "deposit_rao": deposit_rao,
        "deposit_tao": round(deposit_rao / 1e9, 6),
        "min_contribution_rao": min_contrib_rao,
        "min_contribution_tao": round(min_contrib_rao / 1e9, 6),
        "end_block": end_block,
        "expired": current_block >= end_block,
        "blocks_remaining": end_block - current_block,
        "cap_rao": cap_rao,
        "cap_tao": round(cap_rao / 1e9, 6),
        "raised_rao": raised_rao,
        "raised_tao": round(raised_rao / 1e9, 6),
        "raised_pct_of_cap": round(raised_rao / cap_rao * 100.0, 2) if cap_rao else 0.0,
        "funds_account": funds_acc,
        "funds_account_derivation_verified": funds_raw == expected_funds_raw,
        "target_address": target_address,
        "call": call_info,
        "finalized": finalized,
        "contributors_count": contributors_count,
    }, funds_raw


def decode_extrinsic_header(ext_hex: str) -> tuple[bool, int | None, int | None]:
    """Decode Substrate v4 extrinsic -> (is_signed, pallet_idx, call_idx)."""
    b = bytes.fromhex(ext_hex[2:])
    _, pos = decode_compact(b, 0)
    ver = b[pos]; pos += 1
    is_signed = bool(ver & 0x80)
    if not is_signed:
        if pos + 2 <= len(b):
            return False, b[pos], b[pos + 1]
        return False, None, None
    return True, None, None


def main():
    t0 = time.monotonic()
    print("=== Audit #77: Multi-Mechanism, Drand/CRv4, Pruning & Crowdloan Live Finney Audit ===", flush=True)

    # ---- Snapshot header & runtime version ----
    bh = rpc("chain_getFinalizedHead")
    hdr = rpc("chain_getHeader", [bh])
    block_num = int(hdr["number"], 16)
    rv = rpc("state_getRuntimeVersion", [bh])
    spec_version = rv["specVersion"]
    print(f"[snap] Finalized block #{block_num} ({bh[:18]}...), specVersion={spec_version}", flush=True)

    # ---- Global storage items ----
    global_keys = {
        "timestamp_ms": pref("Timestamp", "Now"),
        "total_networks": pref("SubtensorModule", "TotalNetworks"),
        "subnet_limit": pref("SubtensorModule", "SubnetLimit"),
        "network_immunity_period": pref("SubtensorModule", "NetworkImmunityPeriod"),
        "start_call_delay": pref("SubtensorModule", "StartCallDelay"),
        "network_min_lock_cost": pref("SubtensorModule", "NetworkMinLockCost"),
        "network_last_lock_cost": pref("SubtensorModule", "NetworkLastLockCost"),
        "network_lock_reduction_interval": pref("SubtensorModule", "NetworkLockReductionInterval"),
        "network_rate_limit": pref("SubtensorModule", "NetworkRateLimit"),
        "max_mechanism_count": pref("SubtensorModule", "MaxMechanismCount"),
        "commit_reveal_weights_version": pref("SubtensorModule", "CommitRevealWeightsVersion"),
        "dissolve_cleanup_queue": pref("SubtensorModule", "DissolveCleanupQueue"),
        "network_registration_queue": pref("SubtensorModule", "NetworkRegistrationQueue"),
        "drand_last_stored_round": pref("Drand", "LastStoredRound"),
        "drand_oldest_stored_round": pref("Drand", "OldestStoredRound"),
        "drand_next_unsigned_at": pref("Drand", "NextUnsignedAt"),
        "drand_beacon_config": pref("Drand", "BeaconConfig"),
        "crowdloan_next_id": pref("Crowdloan", "NextCrowdloanId"),
        "crowdloan_current_id": pref("Crowdloan", "CurrentCrowdloanId"),
        "aura_authorities": pref("Aura", "Authorities"),
    }
    gvals = query_storage_chunked(list(global_keys.values()), bh)
    g = {k: gvals.get(v) for k, v in global_keys.items()}

    timestamp_ms = decode_u64(g["timestamp_ms"])
    timestamp_iso = datetime.datetime.fromtimestamp(
        timestamp_ms / 1000.0, tz=datetime.timezone.utc
    ).isoformat()
    total_networks = decode_u16(g["total_networks"])
    subnet_limit = decode_u16(g["subnet_limit"], default=128)
    network_immunity_period = decode_u64(g["network_immunity_period"])
    start_call_delay = decode_u64(g["start_call_delay"])
    network_min_lock_cost = decode_u64(g["network_min_lock_cost"])
    network_last_lock_cost = decode_u64(g["network_last_lock_cost"])
    network_lock_reduction_interval = decode_u64(g["network_lock_reduction_interval"])
    network_rate_limit = decode_u64(g["network_rate_limit"])
    max_mechanism_count = decode_u8(g["max_mechanism_count"], default=1)
    cr_version = decode_u16(g["commit_reveal_weights_version"], default=4)
    dissolve_cleanup_queue = decode_vec_u16(g["dissolve_cleanup_queue"])
    reg_queue_len = 0
    if g["network_registration_queue"]:
        reg_queue_len, _ = decode_compact(bytes.fromhex(g["network_registration_queue"][2:]), 0)

    # ---- Enumerate ALL active subnets via NetworksAdded ----
    na_keys, _ = get_all_keys(pref("SubtensorModule", "NetworksAdded"), bh)
    na_vals = query_storage_chunked(na_keys, bh)
    all_netuids = sorted(
        int.from_bytes(bytes.fromhex(k[-4:]), "little")
        for k, v in na_vals.items()
        if decode_bool(v, False)
    )
    non_root_netuids = [nu for nu in all_netuids if nu != 0]
    print(
        f"[subnets] Active netuids: {len(all_netuids)} total ({len(non_root_netuids)} non-Root), "
        f"TotalNetworks={total_networks}, SubnetLimit={subnet_limit}",
        flush=True,
    )

    # ---- Batch-fetch per-subnet storage across ALL 131 non-Root subnets ----
    per_subnet_items = {
        "mech_count": lambda nu: key_twox64_u16("SubtensorModule", "MechanismCountCurrent", nu),
        "mech_split": lambda nu: key_twox64_u16("SubtensorModule", "MechanismEmissionSplit", nu),
        "epoch_consensus": lambda nu: key_id_u16("SubtensorModule", "SubnetEpochConsensus", nu),
        "subnetwork_n": lambda nu: key_id_u16("SubtensorModule", "SubnetworkN", nu),
        "subnet_owner": lambda nu: key_id_u16("SubtensorModule", "SubnetOwner", nu),
        "subnet_owner_hk": lambda nu: key_id_u16("SubtensorModule", "SubnetOwnerHotkey", nu),
        "identity_v3": lambda nu: key_blake2_u16("SubtensorModule", "SubnetIdentitiesV3", nu),
        "tao_in_em": lambda nu: key_id_u16("SubtensorModule", "SubnetTaoInEmission", nu),
        "excess_tao": lambda nu: key_id_u16("SubtensorModule", "SubnetExcessTao", nu),
        "alpha_out_em": lambda nu: key_id_u16("SubtensorModule", "SubnetAlphaOutEmission", nu),
        "miner_burned": lambda nu: key_id_u16("SubtensorModule", "MinerBurned", nu),
        "burn": lambda nu: key_id_u16("SubtensorModule", "Burn", nu),
        "tempo": lambda nu: key_id_u16("SubtensorModule", "Tempo", nu),
        "cr_enabled": lambda nu: key_id_u16("SubtensorModule", "CommitRevealWeightsEnabled", nu),
        "reveal_period": lambda nu: key_twox64_u16("SubtensorModule", "RevealPeriodEpochs", nu),
        "max_tl_commits": lambda nu: key_id_u16("SubtensorModule", "MaxTimelockedCommitsPerHotkey", nu),
        "epoch_index": lambda nu: key_id_u16("SubtensorModule", "SubnetEpochIndex", nu),
        "registered_at": lambda nu: key_id_u16("SubtensorModule", "NetworkRegisteredAt", nu),
        "first_em_blk": lambda nu: key_id_u16("SubtensorModule", "FirstEmissionBlockNumber", nu),
        "moving_price": lambda nu: key_id_u16("SubtensorModule", "SubnetMovingPrice", nu),
        "subnet_mech": lambda nu: key_id_u16("SubtensorModule", "SubnetMechanism", nu),
        "subnet_tao": lambda nu: key_id_u16("SubtensorModule", "SubnetTAO", nu),
        "subnet_alpha_in": lambda nu: key_id_u16("SubtensorModule", "SubnetAlphaIn", nu),
        "emission_enabled": lambda nu: key_id_u16("SubtensorModule", "SubnetEmissionEnabled", nu),
    }
    all_ps_keys = []
    ps_key_map = {}
    for field, fn in per_subnet_items.items():
        for nu in non_root_netuids:
            k = fn(nu)
            all_ps_keys.append(k)
            ps_key_map[(field, nu)] = k

    print(f"[rpc] Querying {len(all_ps_keys)} per-subnet storage keys across {len(non_root_netuids)} subnets...", flush=True)
    ps_vals = query_storage_chunked(all_ps_keys, bh, chunk_size=300)

    def ps(field: str, nu: int) -> str | None:
        return ps_vals.get(ps_key_map[(field, nu)])

    # =========================================================================
    # PILLAR 1: MULTI-MECHANISM EMISSIONS CENSUS
    # =========================================================================
    print("[pillar 1] Auditing multi-mechanism subnets & per-mechanism incentives...", flush=True)
    multi_mech_netuids = []
    stale_split_single_mech = []
    consensus_counts = Counter()
    mech_count_dist = Counter()
    subnet_meta = {}

    for nu in non_root_netuids:
        mc = decode_u8(ps("mech_count", nu), default=1)
        split_raw = decode_vec_u16(ps("mech_split", nu))
        cons_code = decode_u8(ps("epoch_consensus", nu), default=0)
        cons_name = "Yuma" if cons_code == 0 else f"Null" if cons_code == 1 else f"Unknown({cons_code})"
        consensus_counts[cons_name] += 1
        mech_count_dist[mc] += 1

        owner_raw = ps("subnet_owner", nu)
        owner_ss58 = ss58_encode(bytes.fromhex(owner_raw[2:])) if owner_raw else None
        owner_hk_raw = ps("subnet_owner_hk", nu)
        owner_hk_ss58 = ss58_encode(bytes.fromhex(owner_hk_raw[2:])) if owner_hk_raw else None
        name = decode_subnet_name(ps("identity_v3", nu))
        tao_em_day = (decode_u64(ps("tao_in_em", nu)) + decode_u64(ps("excess_tao", nu))) * 7200 / 1e9
        alpha_out_blk = decode_u64(ps("alpha_out_em", nu))
        miner_burned = decode_u96f32(ps("miner_burned", nu))
        burn_tao = decode_u64(ps("burn", nu)) / 1e9
        tempo = decode_u16(ps("tempo", nu), default=360)
        n_uids = decode_u16(ps("subnetwork_n", nu))

        subnet_meta[nu] = {
            "netuid": nu,
            "name": name,
            "mechanism_count": mc,
            "mechanism_emission_split_raw": split_raw if split_raw else None,
            "epoch_consensus": cons_name,
            "subnetwork_n": n_uids,
            "tempo": tempo,
            "subnet_owner": owner_ss58,
            "subnet_owner_hotkey": owner_hk_ss58,
            "tao_emission_per_day": round(tao_em_day, 4),
            "alpha_out_emission_per_block_rao": alpha_out_blk,
            "miner_burned_frac": round(miner_burned, 6),
            "reg_burn_tao": round(burn_tao, 6),
        }
        if mc > 1:
            multi_mech_netuids.append(nu)
        elif split_raw:
            stale_split_single_mech.append({"netuid": nu, "name": name, "split": split_raw})

    # Fetch Emission, Active, and per-mechanism Incentive vectors for all multi-mechanism subnets
    # (plus Emission & Active & Mech-0 Incentive for single-mech control sample to verify the Yuma Emission bug!)
    mm_vec_keys = []
    mm_inc_key = {}
    mm_em_key = {}
    mm_act_key = {}
    # Also probe Mech-1 Incentive on all single-mech subnets to check for orphaned secondary incentive vectors
    orphan_m1_keys = {}
    for nu in non_root_netuids:
        mc = subnet_meta[nu]["mechanism_count"]
        if mc > 1:
            mm_em_key[nu] = key_id_u16("SubtensorModule", "Emission", nu)
            mm_act_key[nu] = key_id_u16("SubtensorModule", "Active", nu)
            mm_vec_keys.extend([mm_em_key[nu], mm_act_key[nu]])
            for mecid in range(mc):
                idx = nu + mecid * GLOBAL_MAX_SUBNET_COUNT
                k = key_id_u16("SubtensorModule", "Incentive", idx)
                mm_inc_key[(nu, mecid)] = k
                mm_vec_keys.append(k)
        else:
            k_m1 = key_id_u16("SubtensorModule", "Incentive", nu + GLOBAL_MAX_SUBNET_COUNT)
            orphan_m1_keys[nu] = k_m1

    # Also grab Emission for 5 top single-mech Yuma subnets as a clean control for the Emission<T> double-weighting bug
    control_single_mech = [nu for nu in (1, 4, 8, 64, 120) if nu in subnet_meta and subnet_meta[nu]["mechanism_count"] == 1]
    for nu in control_single_mech:
        mm_em_key[nu] = key_id_u16("SubtensorModule", "Emission", nu)
        mm_vec_keys.append(mm_em_key[nu])

    mm_vals = query_storage_chunked(mm_vec_keys, bh, chunk_size=100)
    orphan_m1_vals = query_storage_chunked(list(orphan_m1_keys.values()), bh, chunk_size=150)
    orphan_m1_nonempty = [
        {"netuid": nu, "name": subnet_meta[nu]["name"], "len": len(decode_vec_u16(orphan_m1_vals.get(k)))}
        for nu, k in orphan_m1_keys.items()
        if orphan_m1_vals.get(k) and len(decode_vec_u16(orphan_m1_vals.get(k))) > 0
    ]

    # Collect (netuid, uid) pairs for top-incentive UIDs on every mechanism of every multi-mechanism subnet
    uid_keys_to_fetch: set[tuple[int, int]] = set()
    mm_parsed_inc: dict[tuple[int, int], list[int]] = {}
    for nu in multi_mech_netuids:
        mc = subnet_meta[nu]["mechanism_count"]
        for mecid in range(mc):
            vec = decode_vec_u16(mm_vals.get(mm_inc_key[(nu, mecid)]))
            mm_parsed_inc[(nu, mecid)] = vec
            # Fetch hotkeys for top 5 paid UIDs in each mechanism (and all paid UIDs if <= 10)
            nonzero = sorted([(val, uid) for uid, val in enumerate(vec) if val > 0], reverse=True)
            for _, uid in nonzero[:10]:
                uid_keys_to_fetch.add((nu, uid))

    hk_rpc_keys = {pair: key_id_u16_u16("SubtensorModule", "Keys", pair[0], pair[1]) for pair in uid_keys_to_fetch}
    hk_vals = query_storage_chunked(list(hk_rpc_keys.values()), bh, chunk_size=250)
    uid_to_hk_raw: dict[tuple[int, int], bytes] = {}
    unique_hk_raws: set[bytes] = set()
    for pair, k in hk_rpc_keys.items():
        v = hk_vals.get(k)
        if v:
            raw = bytes.fromhex(v[2:])
            uid_to_hk_raw[pair] = raw
            unique_hk_raws.add(raw)

    owner_rpc_keys = {raw: key_blake2_bytes("SubtensorModule", "Owner", raw) for raw in unique_hk_raws}
    owner_vals = query_storage_chunked(list(owner_rpc_keys.values()), bh, chunk_size=250)
    hk_to_cold: dict[bytes, str] = {}
    for raw, k in owner_rpc_keys.items():
        v = owner_vals.get(k)
        if v:
            hk_to_cold[raw] = ss58_encode(bytes.fromhex(v[2:]))

    multi_mech_report = []
    for nu in multi_mech_netuids:
        meta = subnet_meta[nu]
        mc = meta["mechanism_count"]
        split_raw = meta["mechanism_emission_split_raw"]
        if split_raw and len(split_raw) == mc:
            split_fracs = [s / 65535.0 for s in split_raw]
            split_mode = "explicit"
        else:
            split_fracs = [1.0 / mc] * mc
            split_mode = "default_even"

        em_vec = decode_vec_u64(mm_vals.get(mm_em_key[nu]))
        act_vec = decode_vec_bool(mm_vals.get(mm_act_key[nu]))
        sum_em_storage = sum(em_vec)
        # Expected epoch total emission (alpha_out_per_block * (tempo + 1) * 0.82? Wait:
        # PendingServerEmission + PendingValidatorEmission = (1 - owner_cut) * alpha_out_em * (tempo + 1)
        # Actually run_coinbase passes miner_budget + local_div + root_div where owner_cut = 18%,
        # so total epoch rao_emission ~= 0.82 * alpha_out_per_block * (tempo + 1).
        # Under Yuma double-weighting bug (mechanism.rs:952,980), stored sum(Emission) ~= sum(w_i^2) * rao_emission!
        sum_w_sq = sum(w * w for w in split_fracs)
        expected_epoch_rao_approx = meta["alpha_out_emission_per_block_rao"] * meta["tempo"] * 0.82
        ratio_stored_to_expected = (
            round(sum_em_storage / expected_epoch_rao_approx, 4)
            if expected_epoch_rao_approx > 0
            else None
        )

        mechs_detail = []
        secondary_owner_hk_pct = 0.0
        secondary_owner_ck_pct = 0.0
        secondary_top1_non_owner_pct = 0.0
        for mecid in range(mc):
            vec = mm_parsed_inc[(nu, mecid)]
            tot_inc = sum(vec)
            nonzero = sorted([(val, uid) for uid, val in enumerate(vec) if val > 0], reverse=True)
            top1_share = (nonzero[0][0] / tot_inc) if (nonzero and tot_inc > 0) else 0.0
            top3_share = (sum(x[0] for x in nonzero[:3]) / tot_inc) if (nonzero and tot_inc > 0) else 0.0
            hhi = sum((x[0] / tot_inc) ** 2 for x in nonzero) if tot_inc > 0 else 0.0

            top_recipients = []
            mech_owner_hk_share = 0.0
            mech_owner_ck_share = 0.0
            for val, uid in nonzero[:5]:
                hk_raw = uid_to_hk_raw.get((nu, uid))
                hk_ss58 = ss58_encode(hk_raw) if hk_raw else None
                ck_ss58 = hk_to_cold.get(hk_raw) if hk_raw else None
                share = val / tot_inc if tot_inc > 0 else 0.0
                is_owner_hk = hk_ss58 is not None and hk_ss58 == meta["subnet_owner_hotkey"]
                is_owner_ck = ck_ss58 is not None and ck_ss58 == meta["subnet_owner"]
                if is_owner_hk:
                    mech_owner_hk_share += share
                if is_owner_ck:
                    mech_owner_ck_share += share
                top_recipients.append({
                    "uid": uid,
                    "incentive_u16": val,
                    "share_of_mech_pct": round(share * 100.0, 2),
                    "share_of_subnet_miner_pct": round(share * split_fracs[mecid] * 100.0, 2),
                    "hotkey": hk_ss58,
                    "coldkey": ck_ss58,
                    "is_subnet_owner_hotkey": is_owner_hk,
                    "is_subnet_owner_coldkey": is_owner_ck,
                })

            if mecid > 0:
                secondary_owner_hk_pct += mech_owner_hk_share * split_fracs[mecid] * 100.0
                secondary_owner_ck_pct += mech_owner_ck_share * split_fracs[mecid] * 100.0
                if top_recipients and not top_recipients[0]["is_subnet_owner_coldkey"]:
                    secondary_top1_non_owner_pct += (
                        top_recipients[0]["share_of_subnet_miner_pct"]
                    )

            mechs_detail.append({
                "mecid": mecid,
                "storage_index": nu + mecid * GLOBAL_MAX_SUBNET_COUNT,
                "split_u16": split_raw[mecid] if (split_raw and len(split_raw) == mc) else None,
                "split_pct": round(split_fracs[mecid] * 100.0, 3),
                "vec_len": len(vec),
                "paid_uids": len(nonzero),
                "sum_incentive_u16": tot_inc,
                "top1_share_pct": round(top1_share * 100.0, 2),
                "top3_share_pct": round(top3_share * 100.0, 2),
                "hhi": round(hhi, 4),
                "top_recipients": top_recipients,
            })

        multi_mech_report.append({
            **meta,
            "split_mode": split_mode,
            "split_pcts": [round(x * 100.0, 3) for x in split_fracs],
            "active_uids": sum(1 for a in act_vec if a),
            "emission_storage_sum_rao": sum_em_storage,
            "expected_epoch_rao_approx": round(expected_epoch_rao_approx),
            "sum_split_weights_squared": round(sum_w_sq, 4),
            "stored_emission_over_expected_ratio": ratio_stored_to_expected,
            "secondary_mechs_total_split_pct": round(sum(split_fracs[1:]) * 100.0, 3),
            "secondary_mechs_owner_hotkey_pct_of_subnet": round(secondary_owner_hk_pct, 3),
            "secondary_mechs_owner_coldkey_pct_of_subnet": round(secondary_owner_ck_pct, 3),
            "mechanisms": mechs_detail,
        })

    multi_mech_report.sort(key=lambda x: x["tao_emission_per_day"], reverse=True)

    # Single-mech control check for stored Emission<T> ratio
    single_mech_controls = []
    for nu in control_single_mech:
        meta = subnet_meta[nu]
        em_sum = sum(decode_vec_u64(mm_vals.get(mm_em_key[nu])))
        exp = meta["alpha_out_emission_per_block_rao"] * meta["tempo"] * 0.82
        single_mech_controls.append({
            "netuid": nu,
            "name": meta["name"],
            "epoch_consensus": meta["epoch_consensus"],
            "emission_storage_sum_rao": em_sum,
            "expected_epoch_rao_approx": round(exp),
            "stored_emission_over_expected_ratio": round(em_sum / exp, 4) if exp > 0 else None,
        })

    print(
        f"[pillar 1] Found {len(multi_mech_report)} subnets with MechanismCountCurrent > 1 "
        f"(total TAO/day = {sum(x['tao_emission_per_day'] for x in multi_mech_report):.2f})",
        flush=True,
    )

    # =========================================================================
    # PILLAR 2: PALLET-DRAND & TIMELOCKED COMMIT-REVEAL (CRv3/CRv4)
    # =========================================================================
    print("[pillar 2] Auditing Drand beacon state, recent block cadence & TimelockedWeightCommits...", flush=True)
    drand_last_round = decode_u64(g["drand_last_stored_round"])
    drand_oldest_round = decode_u64(g["drand_oldest_stored_round"])
    drand_next_unsigned_at = decode_u32(g["drand_next_unsigned_at"])
    drand_config = decode_beacon_config(g["drand_beacon_config"])

    period_sec = drand_config.get("period_sec", QUICKNET_PERIOD_SEC)
    genesis_unix = drand_config.get("genesis_time_unix", QUICKNET_GENESIS_TIME)
    block_ts_sec = timestamp_ms / 1000.0
    expected_quicknet_round = int((block_ts_sec - genesis_unix) // period_sec) + 1
    round_lag = expected_quicknet_round - drand_last_round
    lag_sec = round_lag * period_sec
    stored_round_span = (
        drand_last_round - drand_oldest_round + 1
        if drand_last_round >= drand_oldest_round > 0
        else 0
    )

    # Probe boundary rounds + 20 strided rounds across [oldest, last] to verify contiguity & SHA256(sig)==rand
    probe_rounds = sorted(
        set(
            [
                max(1, drand_oldest_round - 1),
                drand_oldest_round,
                drand_last_round,
                drand_last_round + 1,
            ]
            + [
                drand_oldest_round + int(i * (drand_last_round - drand_oldest_round) / 19)
                for i in range(20)
                if drand_last_round > drand_oldest_round
            ]
        )
    )
    probe_keys = {r: key_blake2_u64("Drand", "Pulses", r) for r in probe_rounds}
    probe_vals = query_storage_chunked(list(probe_keys.values()), bh)
    pulse_probes = {}
    in_window_present = 0
    in_window_total = 0
    in_window_sha_ok = 0
    for r in probe_rounds:
        dec = decode_pulse(probe_vals.get(probe_keys[r]))
        pulse_probes[str(r)] = dec is not None
        if drand_oldest_round <= r <= drand_last_round:
            in_window_total += 1
            if dec is not None:
                in_window_present += 1
                if dec["sha256_sig_matches_randomness"]:
                    in_window_sha_ok += 1

    latest_pulse_decoded = decode_pulse(probe_vals.get(probe_keys[drand_last_round]))
    oldest_pulse_decoded = decode_pulse(probe_vals.get(probe_keys[drand_oldest_round]))

    # Decode Aura::Authorities count & scan 1 full Aura rotation of finalized blocks for Drand::write_pulse
    aura_auth_count = 0
    if g["aura_authorities"]:
        aura_auth_count, _ = decode_compact(bytes.fromhex(g["aura_authorities"][2:]), 0)
    scan_blocks = aura_auth_count if aura_auth_count > 0 else 20

    drand_block_cadence = []
    cur_h = bh
    for _ in range(scan_blocks):
        blk_obj = rpc("chain_getBlock", [cur_h])
        hdr_obj = blk_obj["block"]["header"]
        blk_n = int(hdr_obj["number"], 16)
        aura_slot = None
        for log_hex in hdr_obj.get("digest", {}).get("logs", []):
            lb = bytes.fromhex(log_hex[2:])
            if len(lb) >= 14 and lb[0] == 6 and lb[1:5] == b"aura":
                aura_slot = struct.unpack_from("<Q", lb, 6)[0]
                break
        auth_idx = (aura_slot % aura_auth_count) if (aura_slot is not None and aura_auth_count > 0) else None
        exts = blk_obj["block"]["extrinsics"]
        wp_count = 0
        for ex in exts:
            is_signed, pidx, cidx = decode_extrinsic_header(ex)
            if not is_signed and pidx == 26 and cidx == 0:
                wp_count += 1
        drand_block_cadence.append({
            "block": blk_n,
            "aura_slot": aura_slot,
            "aura_author_index": auth_idx,
            "write_pulse_extrinsics": wp_count,
        })
        cur_h = hdr_obj["parentHash"]
    drand_block_cadence.reverse()
    blocks_with_drand = sum(1 for x in drand_block_cadence if x["write_pulse_extrinsics"] > 0)
    total_wp_20blk = sum(x["write_pulse_extrinsics"] for x in drand_block_cadence)
    active_drand_aura_authors = sorted(
        {x["aura_author_index"] for x in drand_block_cadence if x["write_pulse_extrinsics"] > 0 and x["aura_author_index"] is not None}
    )

    # Commit-Reveal subnet settings census across all 131 subnets
    cr_enabled_list = []
    cr_disabled_list = []
    reveal_period_dist = Counter()
    max_tl_commits_dist = Counter()
    for nu in non_root_netuids:
        # DefaultCommitRevealWeightsEnabled = true (lib.rs:1526-1528)
        en = decode_bool(ps("cr_enabled", nu), default=True)
        rp = decode_u64(ps("reveal_period", nu), default=1)
        mtc = decode_u8(ps("max_tl_commits", nu), default=10)
        reveal_period_dist[rp] += 1
        max_tl_commits_dist[mtc] += 1
        if en:
            cr_enabled_list.append(nu)
        else:
            cr_disabled_list.append({"netuid": nu, "name": subnet_meta[nu]["name"]})

    # Enumerate ALL TimelockedWeightCommits + legacy commit maps
    tl_keys, tl_capped = get_all_keys(pref("SubtensorModule", "TimelockedWeightCommits"), bh)
    legacy_wc_keys, _ = get_all_keys(pref("SubtensorModule", "WeightCommits"), bh)
    legacy_crv3_keys, _ = get_all_keys(pref("SubtensorModule", "CRV3WeightCommits"), bh)
    legacy_crv3v2_keys, _ = get_all_keys(pref("SubtensorModule", "CRV3WeightCommitsV2"), bh)

    print(
        f"[pillar 2] TimelockedWeightCommits keys={len(tl_keys)} (capped={tl_capped}), "
        f"legacy WeightCommits={len(legacy_wc_keys)}, CRV3={len(legacy_crv3_keys)}, CRV3v2={len(legacy_crv3v2_keys)}",
        flush=True,
    )
    tl_vals = query_storage_chunked(tl_keys, bh, chunk_size=150)

    # Decode TimelockedWeightCommits keys:
    # prefix (32 bytes = 64 hex) + Twox64Concat(u16 netuid_index: 8+2=10B = 20 hex) + Twox64Concat(u64 epoch: 8+8=16B = 32 hex)
    tl_total_entries = 0
    tl_total_bytes = 0
    tl_by_subnet = defaultdict(lambda: {"queues": 0, "entries": 0, "bytes": 0, "epochs": set(), "mechs": set(), "min_round": None, "max_round": None})
    tl_stale_epoch_queues = []
    tl_round_already_stored = 0
    tl_round_future = 0
    tl_round_pruned_below_oldest = 0
    tl_max_queue_entries = 0
    tl_max_queue_bytes = 0
    tl_max_queue_info = None
    tl_unique_hotkeys = set()

    for k, v in tl_vals.items():
        if not v:
            continue
        raw_k = bytes.fromhex(k[2:])
        assert len(raw_k) == 32 + 10 + 16, f"Unexpected TimelockedWeightCommits key len {len(raw_k)}"
        netuid_index = struct.unpack_from("<H", raw_k, 40)[0]
        commit_epoch = struct.unpack_from("<Q", raw_k, 50)[0]
        nu = netuid_index % GLOBAL_MAX_SUBNET_COUNT
        mecid = netuid_index // GLOBAL_MAX_SUBNET_COUNT
        entries = decode_timelocked_queue(v)
        q_entries = len(entries)
        q_bytes = sum(e["ciphertext_bytes"] for e in entries)
        tl_total_entries += q_entries
        tl_total_bytes += q_bytes

        if q_entries > tl_max_queue_entries or (q_entries == tl_max_queue_entries and q_bytes > tl_max_queue_bytes):
            tl_max_queue_entries = q_entries
            tl_max_queue_bytes = q_bytes
            tl_max_queue_info = {
                "netuid": nu,
                "mecid": mecid,
                "commit_epoch": commit_epoch,
                "entries": q_entries,
                "ciphertext_bytes": q_bytes,
            }

        cur_ep = decode_u64(ps("epoch_index", nu), default=0) if nu in subnet_meta else 0
        rp = decode_u64(ps("reveal_period", nu), default=1) if nu in subnet_meta else 1
        if cur_ep > commit_epoch + rp:
            tl_stale_epoch_queues.append({
                "netuid": nu,
                "mecid": mecid,
                "commit_epoch": commit_epoch,
                "current_subnet_epoch": cur_ep,
                "reveal_period": rp,
                "entries": q_entries,
            })

        rec = tl_by_subnet[nu]
        rec["queues"] += 1
        rec["entries"] += q_entries
        rec["bytes"] += q_bytes
        rec["epochs"].add(commit_epoch)
        rec["mechs"].add(mecid)
        for e in entries:
            tl_unique_hotkeys.add(e["hotkey"])
            rr = e["reveal_round"]
            rec["min_round"] = rr if rec["min_round"] is None else min(rec["min_round"], rr)
            rec["max_round"] = rr if rec["max_round"] is None else max(rec["max_round"], rr)
            if rr < drand_oldest_round:
                tl_round_pruned_below_oldest += 1
            elif rr <= drand_last_round:
                tl_round_already_stored += 1
            else:
                tl_round_future += 1

    tl_top_subnets = sorted(
        [
            {
                "netuid": nu,
                "name": subnet_meta[nu]["name"] if nu in subnet_meta else "(dissolved/unknown)",
                "queues": d["queues"],
                "entries": d["entries"],
                "ciphertext_bytes": d["bytes"],
                "epochs": sorted(d["epochs"]),
                "mechs": sorted(d["mechs"]),
                "min_reveal_round": d["min_round"],
                "max_reveal_round": d["max_round"],
            }
            for nu, d in tl_by_subnet.items()
        ],
        key=lambda x: x["entries"],
        reverse=True,
    )

    # =========================================================================
    # PILLAR 3A: SUBNET REGISTRATION & PRUNING MECHANICS
    # =========================================================================
    print("[pillar 3a] Replaying exact get_network_to_prune() across all 131 subnets...", flush=True)
    pruning_candidates = []
    immune_subnets = []
    unstarted_subnets = []
    stable_mech_subnets = []
    disabled_emission_subnets = []

    for nu in non_root_netuids:
        reg_at = decode_u64(ps("registered_at", nu))
        first_em_hex = ps("first_em_blk", nu)
        first_em_blk = decode_u64(first_em_hex) if first_em_hex else None
        s_mech = decode_u16(ps("subnet_mech", nu))
        moving_price_raw = decode_i96f32(ps("moving_price", nu))
        # Exact get_moving_alpha_price(netuid) from stake_utils.rs:40-51
        effective_prune_price = 1.0 if s_mech == 0 else max(0.0, moving_price_raw)
        is_immune = block_num < reg_at + network_immunity_period
        em_enabled = decode_bool(ps("emission_enabled", nu), default=True)
        subnet_tao = decode_u64(ps("subnet_tao", nu)) / 1e9
        subnet_alpha_in = decode_u64(ps("subnet_alpha_in", nu)) / 1e9
        spot_price = (subnet_tao / subnet_alpha_in) if subnet_alpha_in > 0 else 0.0

        row = {
            "netuid": nu,
            "name": subnet_meta[nu]["name"],
            "registered_at_block": reg_at,
            "age_days": round((block_num - reg_at) * 12 / 86400.0, 2),
            "immunity_expires_block": reg_at + network_immunity_period,
            "is_immune": is_immune,
            "first_emission_block": first_em_blk,
            "subnet_mechanism": s_mech,
            "emission_enabled": em_enabled,
            "moving_price_i96f32": round(moving_price_raw, 8),
            "effective_prune_price": round(effective_prune_price, 8),
            "spot_price_tao_per_alpha": round(spot_price, 8),
            "subnet_tao_reserve": round(subnet_tao, 4),
            "tao_emission_per_day": subnet_meta[nu]["tao_emission_per_day"],
        }
        if first_em_blk is None:
            unstarted_subnets.append(row)
        if s_mech == 0:
            stable_mech_subnets.append(nu)
        if not em_enabled:
            disabled_emission_subnets.append(row)
        if is_immune:
            immune_subnets.append(row)
        else:
            pruning_candidates.append(row)

    # Exact ordering from root.rs:416-418: lowest effective_prune_price, tie-break earliest registered_at
    pruning_candidates.sort(key=lambda r: (r["effective_prune_price"], r["registered_at_block"]))

    non_root_plus_cleanup = len(non_root_netuids) + len(dissolve_cleanup_queue)
    empty_slots = max(0, subnet_limit - non_root_plus_cleanup)
    pruning_currently_dormant = non_root_plus_cleanup < subnet_limit

    # =========================================================================
    # PILLAR 3B: PALLET-CROWDLOAN LIVE CENSUS & RECONCILIATION
    # =========================================================================
    print("[pillar 3b] Auditing Pallet-Crowdloan live state & all derived funds_accounts...", flush=True)
    next_cl_id = decode_u32(g["crowdloan_next_id"])
    cur_cl_id = decode_u32(g["crowdloan_current_id"]) if g["crowdloan_current_id"] else None

    cl_keys, _ = get_all_keys(pref("Crowdloan", "Crowdloans"), bh)
    cl_vals = query_storage_chunked(cl_keys, bh)
    maxc_keys, _ = get_all_keys(pref("Crowdloan", "MaxContributions"), bh)
    maxc_vals = query_storage_chunked(maxc_keys, bh)
    max_contrib_by_id = {
        int.from_bytes(bytes.fromhex(k[-8:]), "little"): decode_u64(v)
        for k, v in maxc_vals.items()
        if v
    }

    # Fetch ALL Crowdloan::Contributions keys & values
    contrib_keys, _ = get_all_keys(pref("Crowdloan", "Contributions"), bh)
    contrib_vals = query_storage_chunked(contrib_keys, bh)
    # Key layout: prefix(32B) + Twox64Concat(u32: 8+4=12B) + Identity(AccountId: 32B) = 76B
    contribs_by_cid = defaultdict(list)
    for k, v in contrib_vals.items():
        if not v:
            continue
        raw_k = bytes.fromhex(k[2:])
        assert len(raw_k) == 32 + 12 + 32, f"Unexpected Contributions key len {len(raw_k)}"
        cid = struct.unpack_from("<I", raw_k, 40)[0]
        acc = ss58_encode(raw_k[44:76])
        amt = decode_u64(v)
        contribs_by_cid[cid].append((acc, amt))

    stored_crowdloans = {}
    for k, v in cl_vals.items():
        if not v:
            continue
        cid = int.from_bytes(bytes.fromhex(k[-8:]), "little")
        info, _ = decode_crowdloan_info(cid, v, block_num)
        info["max_contribution_tao"] = (
            round(max_contrib_by_id[cid] / 1e9, 6) if cid in max_contrib_by_id else None
        )
        c_list = contribs_by_cid.get(cid, [])
        sum_c_rao = sum(a for _, a in c_list)
        non_creator_c = [(acc, a) for acc, a in c_list if acc != info["creator"]]
        info["contributions_map_count"] = len(c_list)
        info["contributions_map_sum_tao"] = round(sum_c_rao / 1e9, 6)
        info["contributions_sum_matches_raised"] = sum_c_rao == info["raised_rao"]
        info["non_creator_contributors_count"] = len(non_creator_c)
        info["non_creator_contributions_tao"] = round(sum(a for _, a in non_creator_c) / 1e9, 6)
        stored_crowdloans[cid] = info

    # Check System::Account free balance for EVERY derived funds_account 0..next_cl_id (including dissolved!)
    all_funds_acc_keys = {}
    for cid in range(next_cl_id):
        raw_acc = derive_crowdloan_funds_account(cid)
        all_funds_acc_keys[cid] = key_blake2_bytes("System", "Account", raw_acc)
    funds_acc_vals = query_storage_chunked(list(all_funds_acc_keys.values()), bh)

    dissolved_crowdloans = []
    crowdloans_list = []
    total_locked_open_tao = 0.0
    total_locked_expired_unfinalized_tao = 0.0
    total_locked_active_unexpired_tao = 0.0
    total_unsolicited_or_leftover_finalized_tao = 0.0
    total_dissolved_leftover_tao = 0.0
    status_counts = Counter()

    for cid in range(next_cl_id):
        v = funds_acc_vals.get(all_funds_acc_keys[cid])
        free_rao = 0
        reserved_rao = 0
        providers = 0
        if v:
            ab = bytes.fromhex(v[2:])
            # AccountInfo: nonce(u32) consumers(u32) providers(u32) sufficients(u32) free(u64) reserved(u64) ...
            providers = struct.unpack_from("<I", ab, 8)[0]
            free_rao = struct.unpack_from("<Q", ab, 16)[0]
            reserved_rao = struct.unpack_from("<Q", ab, 24)[0]
        free_tao = free_rao / 1e9

        if cid not in stored_crowdloans:
            status_counts["dissolved"] += 1
            total_dissolved_leftover_tao += free_tao
            dissolved_crowdloans.append({
                "id": cid,
                "funds_account": ss58_encode(derive_crowdloan_funds_account(cid)),
                "funds_account_free_tao": round(free_tao, 6),
                "funds_account_providers": providers,
                "orphan_contributions_entries": len(contribs_by_cid.get(cid, [])),
            })
            continue

        info = stored_crowdloans[cid]
        info["funds_account_free_rao"] = free_rao
        info["funds_account_free_tao"] = round(free_tao, 6)
        info["funds_account_reserved_tao"] = round(reserved_rao / 1e9, 6)
        info["funds_account_providers"] = providers

        if info["finalized"]:
            info["lifecycle_status"] = "finalized"
            status_counts["finalized"] += 1
            total_unsolicited_or_leftover_finalized_tao += free_tao
            info["unsolicited_or_excess_tao"] = round(free_tao, 6)
        else:
            excess_rao = free_rao - info["raised_rao"]
            info["unsolicited_or_excess_tao"] = round(excess_rao / 1e9, 6)
            total_locked_open_tao += free_tao
            if info["expired"]:
                info["lifecycle_status"] = "expired_unfinalized_not_dissolved"
                status_counts["expired_unfinalized_not_dissolved"] += 1
                total_locked_expired_unfinalized_tao += free_tao
            else:
                info["lifecycle_status"] = "active_open"
                status_counts["active_open"] += 1
                total_locked_active_unexpired_tao += free_tao
        crowdloans_list.append(info)

    # Check if any unfinalized crowdloan is vulnerable to creator update_cap -> finalize sweep right now
    update_cap_rug_exposed = [
        {
            "id": cl["id"],
            "lifecycle_status": cl["lifecycle_status"],
            "non_creator_contributors_count": cl["non_creator_contributors_count"],
            "non_creator_contributions_tao": cl["non_creator_contributions_tao"],
            "raised_tao": cl["raised_tao"],
            "cap_tao": cl["cap_tao"],
            "has_target_address": cl["target_address"] is not None,
            "has_call": cl["call"] is not None,
        }
        for cl in crowdloans_list
        if not cl["finalized"] and cl["non_creator_contributions_tao"] > 0
    ]

    result = {
        "audit_id": 77,
        "title": "Bittensor L1 Multi-Mechanism Emissions, Pallet-Drand / Timelocked Commit-Reveal, Subnet Pruning, and Pallet-Crowdloan Forensic Audit",
        "source_verification": {
            "repository": "opentensor/subtensor",
            "commit_sha": SUBTENSOR_COMMIT,
            "finney_finalized_block": block_num,
            "finney_block_hash": bh,
            "finney_block_timestamp_utc": timestamp_iso,
            "runtime_spec_version": spec_version,
            "rpc_calls_executed": _RPC_CALL_COUNT,
            "elapsed_sec": round(time.monotonic() - t0, 2),
        },
        "pillar_1_multi_mechanism_emissions": {
            "rust_source_refs": {
                "storage_defs": "pallets/subtensor/src/lib.rs:3239,3249,4011,4042,4047",
                "indexing_and_split_math": "pallets/subtensor/src/subnets/mechanism.rs:28,32,451-456,740-799",
                "yuma_emission_double_weighting_bug": "pallets/subtensor/src/subnets/mechanism.rs:886-982 + pallets/subtensor/src/epoch/run_epoch.rs:1173-1192",
            },
            "max_mechanism_count_global": max_mechanism_count,
            "active_non_root_subnets_scanned": len(non_root_netuids),
            "epoch_consensus_distribution": dict(consensus_counts),
            "mechanism_count_distribution": {str(k): v for k, v in sorted(mech_count_dist.items())},
            "multi_mechanism_subnet_count": len(multi_mech_report),
            "multi_mechanism_total_tao_per_day": round(
                sum(x["tao_emission_per_day"] for x in multi_mech_report), 4
            ),
            "stale_split_on_single_mech_subnets": stale_split_single_mech,
            "orphan_mech1_incentive_on_single_mech_subnets": orphan_m1_nonempty,
            "single_mech_emission_storage_controls": single_mech_controls,
            "multi_mechanism_subnets": multi_mech_report,
        },
        "pillar_2_drand_and_timelocked_commit_reveal": {
            "rust_source_refs": {
                "drand_pallet": "pallets/drand/src/lib.rs:82-99,185-245,301-443,456-530,645-743",
                "drand_verifier": "pallets/drand/src/verifier.rs:64-110",
                "runtime_wiring": "runtime/src/lib.rs:134-140,1785",
                "commit_admission": "pallets/subtensor/src/subnets/weights.rs:526-772",
                "reveal_and_expiry": "pallets/subtensor/src/coinbase/reveal_commits.rs:39-211",
                "block_step_hook": "pallets/subtensor/src/coinbase/block_step.rs:18,99-117",
                "constants": "pallets/subtensor/src/lib.rs:91-98,1526-1534",
            },
            "drand_live_state": {
                "beacon_config": drand_config,
                "last_stored_round": drand_last_round,
                "oldest_stored_round": drand_oldest_round,
                "stored_round_span": stored_round_span,
                "max_kept_pulses_constant": MAX_KEPT_PULSES,
                "next_unsigned_at_block": drand_next_unsigned_at,
                "expected_quicknet_round_at_block_ts": expected_quicknet_round,
                "round_lag_behind_quicknet": round_lag,
                "lag_seconds": round(lag_sec, 1),
                "pulse_below_oldest_pruned": not pulse_probes.get(str(max(1, drand_oldest_round - 1)), False),
                "pulse_above_last_absent": not pulse_probes.get(str(drand_last_round + 1), False),
                "strided_in_window_present": f"{in_window_present}/{in_window_total}",
                "strided_in_window_sha256_verified": f"{in_window_sha_ok}/{in_window_present}",
                "latest_pulse": latest_pulse_decoded,
                "oldest_pulse": oldest_pulse_decoded,
                "aura_authorities_count": aura_auth_count,
                "active_drand_aura_author_indices": active_drand_aura_authors,
                "trailing_rotation_blocks_with_write_pulse": f"{blocks_with_drand}/{scan_blocks}",
                "trailing_rotation_total_write_pulse_extrinsics": total_wp_20blk,
                "trailing_rotation_avg_pulses_per_block": round(total_wp_20blk / float(scan_blocks), 2),
                "trailing_rotation_cadence": drand_block_cadence,
            },
            "commit_reveal_live_state": {
                "commit_reveal_weights_version": cr_version,
                "subnets_cr_enabled_count": len(cr_enabled_list),
                "subnets_cr_disabled_count": len(cr_disabled_list),
                "subnets_cr_disabled": cr_disabled_list,
                "reveal_period_epochs_distribution": {str(k): v for k, v in sorted(reveal_period_dist.items())},
                "max_timelocked_commits_per_hotkey_distribution": {str(k): v for k, v in sorted(max_tl_commits_dist.items())},
                "timelocked_weight_commits_queue_count": len(tl_keys),
                "timelocked_weight_commits_capped": tl_capped,
                "timelocked_weight_commits_total_entries": tl_total_entries,
                "timelocked_weight_commits_total_ciphertext_bytes": tl_total_bytes,
                "timelocked_weight_commits_unique_hotkeys": len(tl_unique_hotkeys),
                "timelocked_weight_commits_max_queue": tl_max_queue_info,
                "timelocked_commits_round_below_oldest_pruned": tl_round_pruned_below_oldest,
                "timelocked_commits_round_already_stored": tl_round_already_stored,
                "timelocked_commits_round_future": tl_round_future,
                "stale_epoch_queues_past_reveal_window": tl_stale_epoch_queues,
                "legacy_weight_commits_v2_keys": len(legacy_wc_keys),
                "legacy_crv3_weight_commits_keys": len(legacy_crv3_keys),
                "legacy_crv3_weight_commits_v2_keys": len(legacy_crv3v2_keys),
                "top_20_subnets_by_queued_timelocked_commits": tl_top_subnets[:20],
            },
        },
        "pillar_3_pruning_and_crowdloan": {
            "subnet_pruning": {
                "rust_source_refs": {
                    "registration_and_limit_check": "pallets/subtensor/src/subnets/subnet.rs:260-352",
                    "prune_selector": "pallets/subtensor/src/coinbase/root.rs:394-426",
                    "moving_price_helper": "pallets/subtensor/src/staking/stake_utils.rs:40-59",
                    "dissolution": "pallets/subtensor/src/subnets/dissolution.rs:160-208",
                },
                "total_networks_storage": total_networks,
                "active_non_root_subnets": len(non_root_netuids),
                "subnet_limit": subnet_limit,
                "dissolve_cleanup_queue": dissolve_cleanup_queue,
                "network_registration_queue_len": reg_queue_len,
                "empty_non_root_slots": empty_slots,
                "pruning_currently_dormant": pruning_currently_dormant,
                "network_immunity_period_blocks": network_immunity_period,
                "network_immunity_period_days": round(network_immunity_period * 12 / 86400.0, 2),
                "start_call_delay_blocks": start_call_delay,
                "network_min_lock_cost_tao": round(network_min_lock_cost / 1e9, 4),
                "network_last_lock_cost_tao": round(network_last_lock_cost / 1e9, 4),
                "network_lock_reduction_interval_blocks": network_lock_reduction_interval,
                "network_rate_limit_blocks": network_rate_limit,
                "immune_subnets_count": len(immune_subnets),
                "non_immune_eligible_for_pruning_count": len(pruning_candidates),
                "unstarted_subnets_count": len(unstarted_subnets),
                "unstarted_subnets": unstarted_subnets,
                "stable_mechanism_subnets": stable_mech_subnets,
                "emission_disabled_subnets_count": len(disabled_emission_subnets),
                "emission_disabled_subnets": disabled_emission_subnets,
                "immune_subnets": sorted(immune_subnets, key=lambda r: r["registered_at_block"], reverse=True),
                "bottom_15_pruning_queue_if_limit_reached": pruning_candidates[:15],
            },
            "crowdloan": {
                "rust_source_refs": {
                    "pallet_source": "pallets/crowdloan/src/lib.rs:58-83,333-427,440-538,548-594,613-692,704-768,779-823,914-941",
                    "runtime_config": "runtime/src/lib.rs:1510-1535",
                    "weights_finalize_bug": "pallets/crowdloan/src/weights.rs:109-117",
                },
                "next_crowdloan_id": next_cl_id,
                "current_crowdloan_id": cur_cl_id,
                "stored_crowdloans_count": len(crowdloans_list),
                "dissolved_crowdloans_count": len(dissolved_crowdloans),
                "status_counts": dict(status_counts),
                "total_tao_locked_in_unfinalized_crowdloans": round(total_locked_open_tao, 6),
                "total_tao_locked_in_active_unexpired_crowdloans": round(total_locked_active_unexpired_tao, 6),
                "total_tao_locked_in_expired_unfinalized_crowdloans": round(total_locked_expired_unfinalized_tao, 6),
                "total_tao_leftover_in_finalized_funds_accounts": round(total_unsolicited_or_leftover_finalized_tao, 6),
                "total_tao_leftover_in_dissolved_funds_accounts": round(total_dissolved_leftover_tao, 6),
                "all_funds_account_derivations_verified": all(cl["funds_account_derivation_verified"] for cl in crowdloans_list),
                "all_contributions_sums_match_raised": all(cl["contributions_sum_matches_raised"] for cl in crowdloans_list),
                "unfinalized_crowdloans_with_non_creator_tao_exposed_to_update_cap_finalize": update_cap_rug_exposed,
                "dissolved_crowdloans": dissolved_crowdloans,
                "crowdloans": crowdloans_list,
            },
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[done] Wrote {OUT} ({OUT.stat().st_size:,} bytes) in {result['source_verification']['elapsed_sec']}s ({_RPC_CALL_COUNT} RPC calls)", flush=True)


if __name__ == "__main__":
    main()
