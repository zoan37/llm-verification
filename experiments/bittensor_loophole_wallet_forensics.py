#!/usr/bin/env python3
"""
Bittensor Non-Owner Loophole Coldkey Extrinsic Forensics ($0.00).

Objectively tests what happens to the liquid, spendable alpha credited to the
6 proven non-owner burn/treasury coldkeys (plus SN110 Green Compute & SN93
Bitcast Mech-1 UID 157) that bypass Subtensor's `run_coinbase.rs:830` auto-burn
and record 0.00% `MinerBurned`:
  - Do they manually call `SubtensorModule::burn_alpha` (0x07 0x66) or
    `recycle_alpha` (0x07 0x65) to destroy supply?
  - Or do they call `remove_stake` / `remove_stake_limit` / `remove_stake_full_limit`
    (selling liquid alpha into the AMM for TAO), `Balances::transfer_keep_alive`
    (sending TAO out), or `SubtensorModule::transfer_stake` (moving alpha to
    other coldkeys)?

Uses Finney Archive RPC (`archive.chain.opentensor.ai:443`) with polite pacing
to binary-search the exact block numbers of each coldkey's recent signed
extrinsics (`nonce-1`, `nonce-2`, `nonce-3`) and decode the exact Substrate
pallet/call index, arguments, amounts, and destination coldkeys.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
LOOPHOLE_PATH = ROOT / "results" / "bittensor_miner_burned_loophole_audit.json"
OUT_PATH = ROOT / "results" / "bittensor_loophole_wallet_forensics.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    decode_compact,
    ss58_decode,
    ss58_encode,
    storage_key,
    twox128,
)
from bittensor_miner_burned_loophole_audit import decode_identity_v2

ARCH_URL = "https://archive.chain.opentensor.ai:443"
SYS_ACC_PREFIX = twox128(b"System") + twox128(b"Account")

# Verified against opentensor/subtensor pallets/subtensor/src/macros/dispatches.rs
SUBTENSOR_CALLS = {
    2: "add_stake",
    3: "remove_stake",
    7: "burned_register",
    83: "unstake_all",
    84: "unstake_all_alpha",
    85: "move_stake",
    86: "transfer_stake",
    87: "swap_stake",
    88: "add_stake_limit",
    89: "remove_stake_limit",
    90: "swap_stake_limit",
    101: "recycle_alpha",
    102: "burn_alpha",
    103: "remove_stake_full_limit",
    114: "set_coldkey_auto_stake_hotkey",
    121: "claim_root",
    136: "lock_stake",
}

BALANCES_CALLS = {
    0: "transfer_allow_death",
    3: "transfer_keep_alive",
    4: "transfer_all",
}

UTILITY_CALLS = {
    0: "batch",
    2: "batch_all",
    4: "force_batch",
}

_last_req = 0.0
_hash_cache: dict[int, str] = {}
_block_cache: dict[int, dict] = {}
_id_cache: dict[str, dict] = {}


def arch_rpc(method: str, params: list, max_retries: int = 7):
    global _last_req
    for attempt in range(max_retries):
        dt = time.monotonic() - _last_req
        if dt < 0.30:
            time.sleep(0.30 - dt)
        _last_req = time.monotonic()
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
        req = urllib.request.Request(
            ARCH_URL,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "llm-verification-audit/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                res = json.loads(r.read().decode())
                if "error" in res:
                    raise RuntimeError(f"RPC error: {res['error']}")
                return res["result"]
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = min(20.0, 1.5 * (2 ** attempt))
                time.sleep(wait)
                continue
            raise
        except Exception:
            if attempt + 1 == max_retries:
                raise
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"RPC exhausted retries for {method}")


def get_block_hash(blk: int) -> str:
    if blk not in _hash_cache:
        _hash_cache[blk] = arch_rpc("chain_getBlockHash", [blk])
    return _hash_cache[blk]


def get_account_info(ck_bytes: bytes, blk: int) -> tuple[int, float]:
    bh = get_block_hash(blk)
    k = "0x" + (SYS_ACC_PREFIX + blake2_128_concat(ck_bytes)).hex()
    v = arch_rpc("state_getStorage", [k, bh])
    if not v:
        return 0, 0.0
    b = bytes.fromhex(v[2:])
    return int.from_bytes(b[0:4], "little"), int.from_bytes(b[16:24], "little") / 1e9


def get_identity(ck_ss58: str, bh: str) -> dict:
    if ck_ss58 not in _id_cache:
        v = arch_rpc("state_getStorage", [storage_key("IdentitiesV2", blake2_128_concat(ss58_decode(ck_ss58))), bh])
        _id_cache[ck_ss58] = decode_identity_v2(v)
    return _id_cache[ck_ss58]


def find_tx_block_for_nonce(ck_bytes: bytes, target_after_nonce: int, lo_bound: int, hi_bound: int) -> int | None:
    """Find the exact block where Account.nonce first reached >= target_after_nonce."""
    n_lo, _ = get_account_info(ck_bytes, lo_bound)
    if n_lo >= target_after_nonce:
        return None
    n_hi, _ = get_account_info(ck_bytes, hi_bound)
    if n_hi < target_after_nonce:
        return None
    lo, hi = lo_bound, hi_bound
    while lo < hi:
        mid = (lo + hi) // 2
        nm, _ = get_account_info(ck_bytes, mid)
        if nm >= target_after_nonce:
            hi = mid
        else:
            lo = mid + 1
    return lo


def decode_call(buf: bytes, off: int, subnet_owner_ck: str | None, bh_head: str) -> tuple[dict, int]:
    pal = buf[off]
    cal = buf[off + 1]
    off += 2

    if pal == 11 and cal in UTILITY_CALLS:
        cname = f"Utility::{UTILITY_CALLS[cal]}"
        cnt, off = decode_compact(buf, off)
        inner = []
        for _ in range(cnt):
            sub, off = decode_call(buf, off, subnet_owner_ck, bh_head)
            inner.append(sub)
            if sub.get("_stop"):
                break
        return {"call": cname, "batch_count": cnt, "inner_calls": inner}, off

    if pal == 5 and cal in BALANCES_CALLS:
        cname = f"Balances::{BALANCES_CALLS[cal]}"
        if cal in (0, 3):  # MultiAddress + Compact<u64>
            addr_tag = buf[off]; off += 1
            if addr_tag == 0:
                dest = ss58_encode(buf[off:off + 32]); off += 32
                amt, off = decode_compact(buf, off)
                ident = get_identity(dest, bh_head)
                return {
                    "call": cname,
                    "dest_coldkey": dest,
                    "dest_identity": ident.get("name", ""),
                    "dest_is_subnet_owner": bool(subnet_owner_ck and dest == subnet_owner_ck),
                    "tao_amount": round(amt / 1e9, 4),
                }, off
        return {"call": cname, "_stop": True}, len(buf)

    if pal == 7 and cal in SUBTENSOR_CALLS:
        fn = SUBTENSOR_CALLS[cal]
        cname = f"SubtensorModule::{fn}"
        if cal == 86:  # transfer_stake(dest_ck: 32, hk: 32, origin_nu: u16, dest_nu: u16, alpha: u64)
            dest = ss58_encode(buf[off:off + 32]); off += 32
            hk = ss58_encode(buf[off:off + 32]); off += 32
            o_nu = int.from_bytes(buf[off:off + 2], "little"); off += 2
            d_nu = int.from_bytes(buf[off:off + 2], "little"); off += 2
            amt = int.from_bytes(buf[off:off + 8], "little") / 1e9; off += 8
            ident = get_identity(dest, bh_head)
            return {
                "call": cname,
                "dest_coldkey": dest,
                "dest_identity": ident.get("name", ""),
                "dest_is_subnet_owner": bool(subnet_owner_ck and dest == subnet_owner_ck),
                "hotkey": hk,
                "origin_netuid": o_nu,
                "dest_netuid": d_nu,
                "alpha_amount": round(amt, 4),
            }, off
        if cal == 3:  # remove_stake(hk: 32, netuid: u16, amount_unstaked: u64)
            hk = ss58_encode(buf[off:off + 32]); off += 32
            nu = int.from_bytes(buf[off:off + 2], "little"); off += 2
            amt = int.from_bytes(buf[off:off + 8], "little") / 1e9; off += 8
            return {"call": cname, "hotkey": hk, "netuid": nu, "alpha_unstaked": round(amt, 4)}, off
        if cal == 89:  # remove_stake_limit(hk: 32, netuid: u16, amount_unstaked: u64, limit_price: u64, allow_partial: bool)
            hk = ss58_encode(buf[off:off + 32]); off += 32
            nu = int.from_bytes(buf[off:off + 2], "little"); off += 2
            amt = int.from_bytes(buf[off:off + 8], "little") / 1e9; off += 8
            lim = int.from_bytes(buf[off:off + 8], "little") / 1e9; off += 8
            part = bool(buf[off]); off += 1
            return {
                "call": cname,
                "hotkey": hk,
                "netuid": nu,
                "alpha_unstaked": round(amt, 4),
                "limit_price_tao": round(lim, 6),
                "allow_partial": part,
            }, off
        if cal == 103:  # remove_stake_full_limit(hk: 32, netuid: u16, limit_price: Option<u64>)
            hk = ss58_encode(buf[off:off + 32]); off += 32
            nu = int.from_bytes(buf[off:off + 2], "little"); off += 2
            opt = buf[off]; off += 1
            lim = None
            if opt == 1:
                lim = round(int.from_bytes(buf[off:off + 8], "little") / 1e9, 6); off += 8
            return {"call": cname, "hotkey": hk, "netuid": nu, "limit_price_tao": lim}, off
        if cal in (101, 102):  # recycle_alpha / burn_alpha(hk: 32, amount: u64, netuid: u16)
            hk = ss58_encode(buf[off:off + 32]); off += 32
            amt = int.from_bytes(buf[off:off + 8], "little") / 1e9; off += 8
            nu = int.from_bytes(buf[off:off + 2], "little"); off += 2
            return {"call": cname, "hotkey": hk, "netuid": nu, "alpha_destroyed": round(amt, 4)}, off
        if cal in (83, 84):  # unstake_all / unstake_all_alpha(hk: 32)
            hk = ss58_encode(buf[off:off + 32]); off += 32
            return {"call": cname, "hotkey": hk}, off
        if cal == 85:  # move_stake(origin_hk: 32, dest_hk: 32, o_nu: u16, d_nu: u16, amt: u64)
            ohk = ss58_encode(buf[off:off + 32]); off += 32
            dhk = ss58_encode(buf[off:off + 32]); off += 32
            onu = int.from_bytes(buf[off:off + 2], "little"); off += 2
            dnu = int.from_bytes(buf[off:off + 2], "little"); off += 2
            amt = int.from_bytes(buf[off:off + 8], "little") / 1e9; off += 8
            return {"call": cname, "origin_hk": ohk, "dest_hk": dhk, "origin_netuid": onu, "dest_netuid": dnu, "alpha_amount": round(amt, 4)}, off
        return {"call": cname, "_stop": True}, len(buf)

    if pal == 29:
        cname = "Contracts::call" if cal == 6 else f"Contracts::Call({cal})"
        return {"call": cname, "_stop": True}, len(buf)

    if pal == 30:
        cname = "MevShield::submit_encrypted" if cal == 1 else f"MevShield::Call({cal})"
        return {"call": cname, "_stop": True}, len(buf)

    return {"call": f"Pallet({pal})::Call({cal})", "_stop": True}, len(buf)


def decode_block_extrinsics_for_signer(blk: int, ck_bytes: bytes, subnet_owner_ck: str | None, bh_head: str) -> list[dict]:
    if blk not in _block_cache:
        bh = get_block_hash(blk)
        _block_cache[blk] = arch_rpc("chain_getBlock", [bh])
    exts = _block_cache[blk]["block"]["extrinsics"]
    out = []
    for ei, ex_hex in enumerate(exts):
        eb = bytes.fromhex(ex_hex[2:])
        if ck_bytes not in eb[:40]:
            continue
        pos = eb.index(ck_bytes) + 32
        sig_type = eb[pos]
        sig_len = 64 if sig_type in (0, 1) else 65
        pos += 1 + sig_len
        pos += 1 if eb[pos] == 0 else 2  # Era
        ex_nonce, pos = decode_compact(eb, pos)
        ex_tip, pos = decode_compact(eb, pos)
        # CheckMetadataHash extension mode byte (0x00 disabled, 0x01 enabled)
        if pos < len(eb) and eb[pos] in (0, 1):
            pos += 1
        decoded, _ = decode_call(eb, pos, subnet_owner_ck, bh_head)
        out.append({
            "block": blk,
            "extrinsic_index": ei,
            "nonce": ex_nonce,
            "decoded": decoded,
        })
    return out


def main():
    t0 = time.monotonic()
    lp = json.loads(LOOPHOLE_PATH.read_text())
    by_nu = {r["netuid"]: r for r in lp["non_owner_ge70pct_zero_miner_burned_subnets"]}

    bh_head = arch_rpc("chain_getFinalizedHead", [])
    head_blk = int(arch_rpc("chain_getHeader", [bh_head])["number"], 16)
    blk_24h = head_blk - 7200
    print(f"=== Bittensor Loophole Coldkey Extrinsic Forensics (head={head_blk}, $0.00) ===", flush=True)

    # Optional fast re-decode of already-pinpointed blocks (saves ~4 min of archive binary search)
    cached_blocks_by_nu: dict[int, list[int]] = {}
    if "--redecode-cached" in sys.argv and OUT_PATH.exists():
        prev = json.loads(OUT_PATH.read_text())
        for w in prev.get("wallets", []):
            blks = sorted({ex["block"] for ex in w.get("recent_decoded_extrinsics", [])}, reverse=True)
            if blks:
                cached_blocks_by_nu[w["netuid"]] = blks

    targets = [
        (51, "lium.io", "Datura payout key (70.0%)", by_nu[51]["top1_coldkey"], 2, 12000),
        (8, "Vanta", "Top-1 non-owner miner UID 117 (83.0%; BURN_UID_MAINNET=229 is owner @ 0%)", by_nu[8]["top1_coldkey"], 2, 12000),
        (107, "Minos", "burn_rate (72.0% mech-adj.)", by_nu[107]["top1_coldkey"], 3, 10000),
        (15, "ORO", "t_burn (94.0%)", by_nu[15]["top1_coldkey"], 3, 10000),
        (75, "Hippius", "IdentitiesV2: Hippius Miner Emission (99.9%)", by_nu[75]["top1_coldkey"], 2, 10000),
        (117, "everyframe.studio", "IdentitiesV2: EveryFrame Treasury Wallet (94.8%)", by_nu[117]["top1_coldkey"], 2, 200000),
        (110, "Green Compute", "No GitHub / EmissionEnabled=False (100%)", by_nu[110]["top1_coldkey"], 1, 250000),
        (93, "Bitcast", "Mech-1 UID 157 (97.6% of subnet)", "5D2pcUKn8mcCh55BZn5JA4mzFLo418sjBq9SDjSPapVBY7Bp", 2, 100000),
    ]

    results = []
    for nu, name, role, ck, want_txs, lookback in targets:
        ckb = ss58_decode(ck)
        so_raw = arch_rpc("state_getStorage", [storage_key("SubnetOwner", nu.to_bytes(2, "little")), bh_head])
        so_ck = ss58_encode(bytes.fromhex(so_raw[2:])[:32]) if so_raw else None
        cur_n, free_now = get_account_info(ckb, head_blk)
        n_24h, free_24h = get_account_info(ckb, blk_24h)
        txs_24h = cur_n - n_24h
        print(f"\n[SN{nu:3d} {name}] ck={ck} | nonce={cur_n} (+{txs_24h} in 24h) | free={free_now:.3f} TAO", flush=True)

        decoded_txs = []
        seen_blks = set()
        if nu in cached_blocks_by_nu:
            for tx_blk in cached_blocks_by_nu[nu]:
                exs = decode_block_extrinsics_for_signer(tx_blk, ckb, so_ck, bh_head)
                decoded_txs.extend(exs)
                for ex in exs:
                    dec = ex["decoded"]
                    summary = f"{dec['call']}({dec['batch_count']}): {dec['inner_calls'][:2]}" if dec.get("inner_calls") else str(dec)
                    print(f"  blk {tx_blk} (nonce {ex['nonce']}): {summary}", flush=True)
        elif "--redecode-cached" not in sys.argv:
            hi = head_blk
            for k in range(want_txs):
                target_n = cur_n - k
                if target_n <= 0:
                    break
                lo = max(1, hi - lookback)
                tx_blk = find_tx_block_for_nonce(ckb, target_n, lo, hi)
                if not tx_blk:
                    break
                if tx_blk not in seen_blks:
                    seen_blks.add(tx_blk)
                    exs = decode_block_extrinsics_for_signer(tx_blk, ckb, so_ck, bh_head)
                    decoded_txs.extend(exs)
                    for ex in exs:
                        dec = ex["decoded"]
                        summary = f"{dec['call']}({dec['batch_count']}): {dec['inner_calls'][:2]}" if dec.get("inner_calls") else str(dec)
                        print(f"  blk {tx_blk} (nonce {ex['nonce']}): {summary}", flush=True)
                hi = tx_blk - 1
                if len(decoded_txs) >= want_txs:
                    break

        # Classify observed on-chain behavior
        all_calls = []
        for ex in decoded_txs:
            dec = ex["decoded"]
            if dec.get("inner_calls"):
                for ic in dec["inner_calls"]:
                    all_calls.append(ic["call"])
            else:
                all_calls.append(dec["call"])
        did_burn_or_recycle = any("burn_alpha" in c or "recycle_alpha" in c for c in all_calls)
        did_sell_for_tao = any("remove_stake" in c or "unstake" in c for c in all_calls)
        did_transfer_stake = any("transfer_stake" in c for c in all_calls)
        did_transfer_tao = any("Balances::transfer" in c for c in all_calls)

        results.append({
            "netuid": nu,
            "name": name,
            "role": role,
            "coldkey": ck,
            "subnet_owner_coldkey": so_ck,
            "nonce_total": cur_n,
            "txs_in_last_24h": txs_24h,
            "free_tao_now": round(free_now, 4),
            "free_tao_24h_ago": round(free_24h, 4),
            "observed_calls_summary": sorted(set(all_calls)),
            "observed_burn_or_recycle_alpha": did_burn_or_recycle,
            "observed_sell_alpha_for_tao": did_sell_for_tao,
            "observed_transfer_stake": did_transfer_stake,
            "observed_transfer_tao": did_transfer_tao,
            "recent_decoded_extrinsics": decoded_txs,
        })

    # Verify exact multi-hop TAO sweep trails on SN15 ORO (blk 9614204) & SN107 Minos (blks 9615429, 9615462)
    multihop_trails = []
    for label, origin_nu, origin_blk, hops in [
        (
            "SN15 ORO t_burn 18 TAO -> 1-hop -> 72.3k-tx exchange hot wallet (Bitget)",
            15,
            9614165,
            [(9614204, "5G4fHuPCpZ9hLh9pfkgCWdYXGX7v4rrR48YNtqcxJ5ba1FQC")],
        ),
        (
            "SN107 Minos burn_rate 2.57 TAO -> 2-hop peel chain -> 49.2k-TAO hot wallet",
            107,
            9615426,
            [
                (9615429, "5H4Cn3171qn9sqDvLgGzfHkYsW9vPJU8bgLrM6HqoRGrpFra"),
                (9615462, "5HhpfLvgP6q3whRQKvuVJF4vRtxceAt1E5KNgueXPFwbs1w7"),
            ],
        ),
    ]:
        decoded_hops = []
        for hblk, hck in hops:
            exs = decode_block_extrinsics_for_signer(hblk, ss58_decode(hck), None, bh_head)
            for ex in exs:
                d_ck = ex["decoded"].get("dest_coldkey")
                dest_meta = {}
                if d_ck:
                    dn, d_free = get_account_info(ss58_decode(d_ck), head_blk)
                    dest_meta = {"dest_nonce_now": dn, "dest_free_tao_now": round(d_free, 2)}
                decoded_hops.append({
                    "block": hblk,
                    "blocks_after_origin": hblk - origin_blk,
                    "signer": hck,
                    "decoded": ex["decoded"],
                    **dest_meta,
                })
        multihop_trails.append({"label": label, "netuid": origin_nu, "origin_block": origin_blk, "hops": decoded_hops})

    report = {
        "audit_name": "bittensor_loophole_wallet_forensics",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_head_block": head_blk,
        "archive_rpc": ARCH_URL,
        "summary": {
            "coldkeys_audited": len(results),
            "coldkeys_observed_calling_burn_or_recycle_alpha": sum(1 for r in results if r["observed_burn_or_recycle_alpha"]),
            "coldkeys_observed_selling_alpha_for_tao": sum(1 for r in results if r["observed_sell_alpha_for_tao"]),
            "coldkeys_observed_transferring_stake": sum(1 for r in results if r["observed_transfer_stake"]),
            "coldkeys_observed_transferring_tao": sum(1 for r in results if r["observed_transfer_tao"]),
            "multihop_tao_trails_verified": len(multihop_trails),
        },
        "verified_multihop_tao_trails": multihop_trails,
        "wallets": results,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print("SUMMARY:", report["summary"])


if __name__ == "__main__":
    main()
