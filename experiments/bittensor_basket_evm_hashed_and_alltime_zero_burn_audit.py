#!/usr/bin/env python3
"""
Audit #50 — Zero-cost ($0.00) full-network Finney L1 audit of:
  1. Live Basket Trading (BasketTradingEnabled = true): BasketDepositedTao, BasketRedeemedTao,
     BasketShares, BasketRate, BasketTradingFrozen, BasketLiquidityUsed, DeferredBasketDebts.
  2. Bittensor EVM (Frontier Chain ID 964) deployed smart contracts (EVM::AccountCodes) and
     HashedAccounts live adoption (HashedAccountsEnabled = true).
  3. All-131-Subnets All-Time GammaSpent Census: exact count of subnets with literally $0.00
     all-time protocol service revenue vs. total all-time GammaSpent USD across the entire L1.
  4. All-131-Subnets All-Time AlphaAssets::AlphaBurned & AlphaRecycled Census (how many subnets
     have burned 0 alpha or <10 TAO all-time, and Top-5 share of all-time burns).
  5. All-131-Subnets SubnetIdentitiesV3 coverage (how many active subnets have empty/missing
     on-chain identity or GitHub repo).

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
    "bittensor_basket_evm_hashed_and_alltime_zero_burn_audit.json",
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


def fetch_all_keys(pallet: str, item: str, bh: str, cap: int = 20000):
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
    return keys


def fetch_all_kv(pallet: str, item: str, bh: str, cap: int = 20000):
    keys = fetch_all_keys(pallet, item, bh, cap=cap)
    out = []
    for i in range(0, len(keys), 500):
        res = rpc("state_queryStorageAt", [keys[i : i + 500], bh])
        if res:
            out.extend(res[0]["changes"])
    return out


def fetch_u16_map(pallet: str, item: str, bh: str):
    kv = fetch_all_kv(pallet, item, bh, cap=1000)
    out = {}
    for k, v in kv:
        if not v:
            continue
        kb = bytes.fromhex(k[2:])
        nid = struct.unpack_from("<H", kb, len(kb) - 2)[0]
        out[nid] = bytes.fromhex(v[2:])
    return out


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


def main():
    t0 = time.time()
    head_hash = rpc("chain_getFinalizedHead")
    head_num = int(rpc("chain_getHeader", [head_hash])["number"], 16)

    # Live TAO/USD oracle price (first 8 bytes of 24-byte TaoUsdPrice)
    price_raw = rpc("state_getStorage", [sp("SubtensorModule", "TaoUsdPrice"), head_hash])
    tao_usd = round(struct.unpack_from("<Q", bytes.fromhex(price_raw[2:])[:8], 0)[0] / 1e9, 4) if price_raw else 181.0

    # ------------------------------------------------------------------
    # 1. Live Basket Trading Storage Audit
    # ------------------------------------------------------------------
    basket_items = [
        "BasketDepositedTao",
        "BasketRedeemedTao",
        "BasketShares",
        "BasketRate",
        "BasketTradingFrozen",
        "BasketLiquidityUsed",
        "BasketTradeBucket",
        "DeferredBasketDebts",
        "PendingBasketDeposits",
    ]
    basket_counts = {}
    basket_dep_tao = 0.0
    basket_red_tao = 0.0
    for it in basket_items:
        if it in ("BasketDepositedTao", "BasketRedeemedTao"):
            kv = fetch_all_kv("SubtensorModule", it, head_hash, cap=5000)
            basket_counts[it] = len(kv)
            for _, v in kv:
                if v and len(bytes.fromhex(v[2:])) >= 8:
                    val = struct.unpack_from("<Q", bytes.fromhex(v[2:]), 0)[0] / 1e9
                    if it == "BasketDepositedTao":
                        basket_dep_tao += val
                    else:
                        basket_red_tao += val
        else:
            ks = fetch_all_keys("SubtensorModule", it, head_hash, cap=5000)
            basket_counts[it] = len(ks)
        print(f"  basket {it}: {basket_counts[it]}", flush=True)

    # ------------------------------------------------------------------
    # 2. EVM (Frontier Chain ID 964) & HashedAccounts Adoption
    # ------------------------------------------------------------------
    evm_codes_keys = fetch_all_keys("EVM", "AccountCodes", head_hash, cap=10000)
    evm_storages_sample = rpc("state_getKeysPaged", [sp("EVM", "AccountStorages"), 1000, None, head_hash])
    hashed_accts = fetch_all_keys("HashedAccounts", "HashedAccounts", head_hash, cap=5000)
    hashed_accts_alt = fetch_all_keys("HashedAccounts", "Accounts", head_hash, cap=5000) if not hashed_accts else []

    # ------------------------------------------------------------------
    # 3. All-131-Subnets All-Time GammaSpent Census (DoubleMap offset 32!)
    # ------------------------------------------------------------------
    subnet_tao_m = fetch_u16_map("SubtensorModule", "SubnetTAO", head_hash)
    subnet_ain_m = fetch_u16_map("SubtensorModule", "SubnetAlphaIn", head_hash)
    active_nids = sorted(n for n in subnet_tao_m.keys() if n != 0)
    spot_price = {}
    for n in active_nids:
        t_v = struct.unpack_from("<Q", subnet_tao_m[n], 0)[0] / 1e9
        a_v = struct.unpack_from("<Q", subnet_ain_m[n], 0)[0] / 1e9 if n in subnet_ain_m else 0.0
        spot_price[n] = t_v / a_v if a_v > 0 else 0.0

    gamma_kv = fetch_all_kv("SubtensorModule", "GammaSpent", head_hash, cap=10000)
    gamma_by_nid = {}
    for k, v in gamma_kv:
        if not v:
            continue
        kb = bytes.fromhex(k[2:])
        # DoubleMap(NetUid Identity @ offset 32, AccountId32 Blake2_128Concat)
        nid = struct.unpack_from("<H", kb, 32)[0]
        usd = struct.unpack_from("<Q", bytes.fromhex(v[2:]), 0)[0] / 1e9
        gamma_by_nid[nid] = gamma_by_nid.get(nid, 0.0) + usd

    zero_gamma_subnets = [n for n in active_nids if gamma_by_nid.get(n, 0.0) == 0.0]
    under_100_gamma_subnets = [n for n in active_nids if gamma_by_nid.get(n, 0.0) < 100.0]
    total_gamma_all_time_usd = sum(gamma_by_nid.values())
    top_gamma = sorted(
        [{"netuid": n, "all_time_gamma_usd": round(u, 2)} for n, u in gamma_by_nid.items() if u > 0],
        key=lambda x: -x["all_time_gamma_usd"],
    )

    # ------------------------------------------------------------------
    # 4. All-131-Subnets All-Time AlphaAssets::AlphaBurned & AlphaRecycled
    # ------------------------------------------------------------------
    burned_m = fetch_u16_map("AlphaAssets", "AlphaBurned", head_hash)
    recycled_m = fetch_u16_map("AlphaAssets", "AlphaRecycled", head_hash)

    burn_rows = []
    tot_burn_tao_spot = 0.0
    tot_rec_tao_spot = 0.0
    for n in active_nids:
        b_a = struct.unpack_from("<Q", burned_m[n], 0)[0] / 1e9 if n in burned_m else 0.0
        r_a = struct.unpack_from("<Q", recycled_m[n], 0)[0] / 1e9 if n in recycled_m else 0.0
        b_tao = b_a * spot_price.get(n, 0.0)
        r_tao = r_a * spot_price.get(n, 0.0)
        tot_burn_tao_spot += b_tao
        tot_rec_tao_spot += r_tao
        burn_rows.append(
            {
                "netuid": n,
                "all_time_alpha_burned": round(b_a, 2),
                "all_time_burn_tao_spot": round(b_tao, 2),
                "all_time_burn_usd_spot": round(b_tao * tao_usd, 2),
                "all_time_alpha_recycled": round(r_a, 2),
                "all_time_recycled_tao_spot": round(r_tao, 2),
            }
        )
    burn_rows.sort(key=lambda x: -x["all_time_burn_tao_spot"])
    zero_burn_count = sum(1 for x in burn_rows if x["all_time_alpha_burned"] == 0.0)
    under_10_tao_burn_count = sum(1 for x in burn_rows if x["all_time_burn_tao_spot"] < 10.0)
    top5_burn_tao = sum(x["all_time_burn_tao_spot"] for x in burn_rows[:5])

    # ------------------------------------------------------------------
    # 5. All-131-Subnets On-Chain Identity & GitHub Repo Coverage
    # ------------------------------------------------------------------
    id_kv = fetch_all_kv("SubtensorModule", "SubnetIdentitiesV3", head_hash, cap=500)
    has_id = set()
    has_gh = set()
    for k, v in id_kv:
        if not v:
            continue
        kb = bytes.fromhex(k[2:])
        nid = struct.unpack_from("<H", kb, len(kb) - 2)[0]
        vb = bytes.fromhex(v[2:])
        name, off = decode_vec_str(vb, 0)
        repo, off = decode_vec_str(vb, off)
        if name.strip():
            has_id.add(nid)
        if "github.com/" in repo.lower():
            has_gh.add(nid)

    missing_id = [n for n in active_nids if n not in has_id]
    missing_gh = [n for n in active_nids if n not in has_gh]

    result = {
        "audit_name": "bittensor_basket_evm_hashed_and_alltime_zero_burn_audit",
        "audit_number": 50,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_cost_usd": 0.0,
        "archive_head_block": head_num,
        "tao_usd_oracle": tao_usd,
        "active_non_root_subnets": len(active_nids),
        "basket_trading_live_audit": {
            "storage_entry_counts": basket_counts,
            "total_basket_deposited_tao": round(basket_dep_tao, 3),
            "total_basket_redeemed_tao": round(basket_red_tao, 3),
            "net_basket_tao": round(basket_dep_tao - basket_red_tao, 3),
        },
        "evm_and_hashed_accounts_audit": {
            "evm_deployed_contracts_count": len(evm_codes_keys),
            "evm_account_storages_capped_1000": len(evm_storages_sample),
            "hashed_accounts_entries": len(hashed_accts) + len(hashed_accts_alt),
        },
        "all_131_subnets_gamma_spent_census": {
            "total_gamma_entries": len(gamma_kv),
            "total_all_time_gamma_spent_usd": round(total_gamma_all_time_usd, 2),
            "subnets_with_zero_gamma_all_time": len(zero_gamma_subnets),
            "subnets_with_zero_gamma_pct": round(100.0 * len(zero_gamma_subnets) / max(len(active_nids), 1), 2),
            "subnets_with_under_100_usd_gamma_all_time": len(under_100_gamma_subnets),
            "subnets_with_under_100_usd_gamma_pct": round(100.0 * len(under_100_gamma_subnets) / max(len(active_nids), 1), 2),
            "subnets_with_nonzero_gamma": len(top_gamma),
            "top_10_gamma_subnets": top_gamma[:10],
        },
        "all_131_subnets_all_time_alpha_burn_census": {
            "subnets_with_zero_alpha_burned_all_time": zero_burn_count,
            "subnets_with_zero_alpha_burned_pct": round(100.0 * zero_burn_count / max(len(active_nids), 1), 2),
            "subnets_with_under_10_tao_burned_all_time": under_10_tao_burn_count,
            "subnets_with_under_10_tao_burned_pct": round(100.0 * under_10_tao_burn_count / max(len(active_nids), 1), 2),
            "total_all_time_burned_tao_at_spot": round(tot_burn_tao_spot, 2),
            "total_all_time_burned_usd_at_spot": round(tot_burn_tao_spot * tao_usd, 2),
            "top5_share_of_all_time_burns_pct": round(100.0 * top5_burn_tao / max(tot_burn_tao_spot, 1e-9), 2),
            "total_all_time_recycled_tao_at_spot": round(tot_rec_tao_spot, 2),
            "top_10_all_time_burners": burn_rows[:10],
        },
        "all_131_subnets_identity_coverage": {
            "subnets_missing_onchain_name": len(missing_id),
            "subnets_missing_github_repo_url": len(missing_gh),
            "missing_name_netuids": missing_id[:20],
            "missing_github_netuids": missing_gh[:20],
        },
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Wrote {OUT_PATH} in {result['elapsed_seconds']}s")
    print(f"Basket live: counts={basket_counts} | dep={basket_dep_tao:,.2f} TAO | red={basket_red_tao:,.2f} TAO")
    print(f"EVM contracts: {len(evm_codes_keys)} | HashedAccounts: {len(hashed_accts)+len(hashed_accts_alt)}")
    print(f"GammaSpent ALL 131 subnets: ${total_gamma_all_time_usd:,.2f} ALL-TIME | {len(zero_gamma_subnets)}/{len(active_nids)} ({result['all_131_subnets_gamma_spent_census']['subnets_with_zero_gamma_pct']}%) at $0.00 | {len(under_100_gamma_subnets)}/{len(active_nids)} (<$100)")
    print(f"AlphaBurned ALL 131 subnets: {zero_burn_count}/{len(active_nids)} at 0 alpha | {under_10_tao_burn_count}/{len(active_nids)} ({result['all_131_subnets_all_time_alpha_burn_census']['subnets_with_under_10_tao_burned_pct']}%) <10 TAO | Top-5 = {result['all_131_subnets_all_time_alpha_burn_census']['top5_share_of_all_time_burns_pct']}% of all-time burns")
    print(f"Identity coverage: {len(missing_id)}/{len(active_nids)} missing name | {len(missing_gh)}/{len(active_nids)} missing GitHub URL")


if __name__ == "__main__":
    main()
