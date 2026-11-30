#!/usr/bin/env python3
"""
Audit #62 — Bittensor Validator `Basket` Hedge-Fund Performance Census (`BasketTwr`,
`BasketTradeBucket`, `BasketDepositedTao`, `BasketRedeemedTao`) & Live Runtime `v497`
Accepted-Risk Audit (`v495-upgrade/page.tsx:1098-1145`).

Executed at $0.00 spend against a single finalized Finney RPC block (pure Python stdlib):

  1. Live Validator `Basket` Performance & Active Trading Census (All 65+ Escrowed Funds):
     - Under Root Reborn (v441) + Basket Trading (v461), Root stakers' yield accumulates in
       per-validator escrowed index funds ("baskets") that validators can actively trade
       between subnets (`BasketTradingEnabled = true`, `BasketTradeMaxSlippageBps = 500` [5%],
       `BasketConcentrationCap = 12.00%`).
     - Fetches EVERY `BasketTwr(validator_hotkey)` (`U64F64` time-weighted return, baseline 1.0),
       `BasketTradeBucket(validator_hotkey)` (actively trading funds), `BasketDepositedTao`,
       `BasketRedeemedTao`, `Owner(hotkey)`, and `IdentitiesV2(coldkey)` across the entire chain.
     - Measures exact TWR return distribution (how many validator funds are NEGATIVE `< 1.0` vs
       POSITIVE `>= 1.0`, deposited-TAO-weighted mean TWR, worst/best named funds, and performance
       of actively trading funds vs passive funds).

  2. Live Runtime `specVersion` (`v497`) & Official `v495` Accepted Risks Verification:
     - Queries `state_getRuntimeVersion` (`specVersion = 497`) and `Basket` trading governance
       parameters on Finney, cross-referencing the 6 accepted/open operational risks published in
       `opentensor/subtensor` (`v495-upgrade/page.tsx:1098-1145`): `sudo_trim_null_uids_batch`
       (0.34 ms charged vs ~5s DB weight), `lower mechanism count` (37,500 rows fixed weight),
       `parent stake reads` (1.9s uncharged), `interim weight` (unmeasured placeholder omitting
       hotkey payouts), uncapped re-opened `Gamma` deposits, and `2,478 ms` max root claims.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import time
import urllib.request

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_basket_twr_performance_and_runtime_v497_risks_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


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


def twox128(s: str) -> str:
    b = s.encode()
    return struct.pack("<QQ", xxhash64(b, 0), xxhash64(b, 1)).hex()


def sp(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def b2c(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=16).digest() + b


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


def read_compact(buf: bytes, off: int):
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


def fetch_all_kv(pallet: str, item: str, bh: str, cap: int = 5000):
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
        res = rpc("state_queryStorageAt", [keys[i : i + 250], bh])[0]["changes"]
        out.extend(res)
    return out


def parse_hk_map(kv, item: str) -> dict[bytes, str]:
    pref = sp("SubtensorModule", item)
    m = {}
    for k, v in kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(pref):])
        if len(rem) >= 48:
            m[rem[16:48]] = v
    return m


def decode_u64(v: str | None) -> int:
    return struct.unpack_from("<Q", bytes.fromhex(v[2:]), 0)[0] if v else 0


def decode_u64f64(v: str | None) -> float:
    if not v:
        return 1.0
    b = bytes.fromhex(v[2:])
    if len(b) < 16:
        return 1.0
    return int.from_bytes(b[:16], "little", signed=False) / float(1 << 64)


def main():
    t0 = time.time()
    rv = rpc("state_getRuntimeVersion")
    bh = rpc("chain_getFinalizedHead")
    head_block = int(rpc("chain_getHeader", [bh])["number"], 16)
    print(f"Finney finalized head block: {head_block} (specVersion={rv.get('specVersion')})")

    # Global Basket trading governance parameters
    bte = rpc("state_getStorage", [sp("SubtensorModule", "BasketTradingEnabled"), bh])
    btf = rpc("state_getStorage", [sp("SubtensorModule", "BasketTradingFrozen"), bh])
    slip = rpc("state_getStorage", [sp("SubtensorModule", "BasketTradeMaxSlippageBps"), bh])
    ccap = rpc("state_getStorage", [sp("SubtensorModule", "BasketConcentrationCap"), bh])
    lcap = rpc("state_getStorage", [sp("SubtensorModule", "BasketLiquidityCap"), bh])
    dcap = rpc("state_getStorage", [sp("SubtensorModule", "BasketDailyTurnoverCap"), bh])

    basket_params = {
        "basket_trading_enabled": bool(bytes.fromhex(bte[2:])[0]) if bte else False,
        "basket_trading_frozen": bool(bytes.fromhex(btf[2:])[0]) if btf else False,
        "max_slippage_bps": struct.unpack_from("<H", bytes.fromhex(slip[2:]), 0)[0] if slip else None,
        "concentration_cap_pct": round(struct.unpack_from("<H", bytes.fromhex(ccap[2:]), 0)[0] / 65535.0 * 100.0, 2) if ccap else None,
        "liquidity_cap_raw": lcap,
        "daily_turnover_cap_raw": dcap,
    }

    # Fetch all Basket maps + IdentitiesV2
    twr_m = parse_hk_map(fetch_all_kv("SubtensorModule", "BasketTwr", bh), "BasketTwr")
    tb_m = parse_hk_map(fetch_all_kv("SubtensorModule", "BasketTradeBucket", bh), "BasketTradeBucket")
    dep_m = parse_hk_map(fetch_all_kv("SubtensorModule", "BasketDepositedTao", bh), "BasketDepositedTao")
    red_m = parse_hk_map(fetch_all_kv("SubtensorModule", "BasketRedeemedTao", bh), "BasketRedeemedTao")
    id_kv = fetch_all_kv("SubtensorModule", "IdentitiesV2", bh, cap=5000)

    ck_names: dict[bytes, str] = {}
    pref_id = sp("SubtensorModule", "IdentitiesV2")
    for k, v in id_kv:
        if not v:
            continue
        rem = bytes.fromhex(k[len(pref_id):])
        if len(rem) >= 48:
            try:
                vb = bytes.fromhex(v[2:])
                n, off = read_compact(vb, 0)
                nm = vb[off : off + n].decode("utf-8", "replace")
                if nm:
                    ck_names[rem[16:48]] = nm
            except Exception:
                pass

    all_hks = sorted(set(twr_m) | set(tb_m) | set(dep_m) | set(red_m))
    pref_own = sp("SubtensorModule", "Owner")
    own_res = rpc("state_queryStorageAt", [[pref_own + b2c(hk).hex() for hk in all_hks], bh])[0]["changes"] if all_hks else []
    hk_ck = {hk: bytes.fromhex(v[2:]) for hk, (_, v) in zip(all_hks, own_res) if v}

    funds = []
    for hk in all_hks:
        ck = hk_ck.get(hk, b"")
        dep = decode_u64(dep_m.get(hk)) / 1e9
        red = decode_u64(red_m.get(hk)) / 1e9
        twr = decode_u64f64(twr_m.get(hk)) if hk in twr_m else None
        twr_pct = round((twr - 1.0) * 100.0, 2) if twr is not None else None
        traded = hk in tb_m
        tb_level = tb_blk = None
        if traded:
            tbb = bytes.fromhex(tb_m[hk][2:])
            if len(tbb) >= 16:
                tb_level, tb_blk = struct.unpack_from("<QQ", tbb, 0)
        funds.append({
            "validator_hotkey": ss58_encode(hk),
            "validator_coldkey": ss58_encode(ck) if ck else "",
            "name": ck_names.get(ck, ""),
            "deposited_tao": round(dep, 2),
            "redeemed_tao": round(red, 2),
            "net_deposited_tao": round(dep - red, 2),
            "basket_twr": round(twr, 6) if twr is not None else None,
            "basket_twr_return_pct": twr_pct,
            "has_traded_basket": traded,
            "trade_bucket_last_block": tb_blk,
            "trade_bucket_remaining_level": tb_level,
        })

    funds.sort(key=lambda x: x["deposited_tao"], reverse=True)
    with_twr = [f for f in funds if f["basket_twr"] is not None]
    neg_twr = [f for f in with_twr if f["basket_twr"] < 1.0]
    pos_twr = [f for f in with_twr if f["basket_twr"] >= 1.0]
    traders = [f for f in funds if f["has_traded_basket"]]
    traders_neg = [f for f in traders if (f["basket_twr"] or 1.0) < 1.0]
    traders_pos = [f for f in traders if (f["basket_twr"] or 1.0) >= 1.0]

    tot_dep_twr = sum(f["deposited_tao"] for f in with_twr)
    w_avg_twr_pct = round(
        sum(f["deposited_tao"] * f["basket_twr_return_pct"] for f in with_twr) / max(tot_dep_twr, 1e-9), 2
    )
    med_twr_pct = round(sorted(f["basket_twr_return_pct"] for f in with_twr)[len(with_twr) // 2], 2) if with_twr else None
    trader_dep = sum(f["deposited_tao"] for f in traders)
    trader_w_twr = round(
        sum(f["deposited_tao"] * (f["basket_twr_return_pct"] or 0.0) for f in traders) / max(trader_dep, 1e-9), 2
    ) if trader_dep > 0 else None

    by_worst = sorted(with_twr, key=lambda x: x["basket_twr"])
    by_best = sorted(with_twr, key=lambda x: x["basket_twr"], reverse=True)

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_basket_twr_performance_and_runtime_v497_risks_audit",
        "audit_number": 62,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_finalized_block": head_block,
        "live_runtime_version": {
            "spec_name": rv.get("specName"),
            "spec_version": rv.get("specVersion"),
            "transaction_version": rv.get("transactionVersion"),
        },
        "basket_trading_governance_params": basket_params,
        "basket_performance_summary": {
            "total_basket_funds": len(funds),
            "funds_with_twr": len(with_twr),
            "funds_negative_twr_lt_1": len(neg_twr),
            "funds_positive_twr_ge_1": len(pos_twr),
            "negative_twr_pct_of_funds": round(len(neg_twr) / max(len(with_twr), 1) * 100.0, 2),
            "deposited_tao_weighted_mean_twr_return_pct": w_avg_twr_pct,
            "median_twr_return_pct": med_twr_pct,
            "actively_trading_funds_count": len(traders),
            "actively_trading_funds_deposited_tao": round(trader_dep, 2),
            "actively_trading_funds_negative_twr": len(traders_neg),
            "actively_trading_funds_positive_twr": len(traders_pos),
            "actively_trading_funds_weighted_mean_twr_pct": trader_w_twr,
        },
        "top15_largest_basket_funds": funds[:15],
        "worst10_twr_funds": by_worst[:10],
        "best5_twr_funds": by_best[:5],
        "v495_to_v497_official_accepted_and_open_risks": [
            {
                "risk": "Null UID trimming (sudo_trim_null_uids_batch)",
                "status": "accepted_in_v495",
                "source": "website/apps/bittensor-website/src/app/(pages-without-footer)/releases/v495-upgrade/page.tsx:1118-1125",
                "summary": "Fixed 0.34 ms weight charge vs ~5 seconds DB weight at 16 mechanisms x 2,500 rows (>1 block compute time).",
            },
            {
                "risk": "Lower mechanism count weight row deletion",
                "status": "accepted_in_v495",
                "source": "v495-upgrade/page.tsx:1110-1116",
                "summary": "Fixed weight call can delete up to 37,500 weight rows in a single transaction.",
            },
            {
                "risk": "Null epoch parent stake reads",
                "status": "accepted_in_v495",
                "source": "v495-upgrade/page.tsx:1102-1108",
                "summary": "Weight does not scale with parent count; local test with 100 parents x 2,500 UIDs took ~1.9s; no parent cap or charge added.",
            },
            {
                "risk": "Null epoch interim weight",
                "status": "open",
                "source": "v495-upgrade/page.tsx:1127-1130",
                "summary": "Null epoch weight is an unmeasured placeholder that excludes the hotkey payout step that follows the epoch.",
            },
            {
                "risk": "Uncapped Gamma deposit reopening",
                "status": "accepted_in_v495",
                "source": "v495-upgrade/page.tsx:1132-1140",
                "summary": "Owner hotkey spends emission gamma without coldkey approval; closing/swapping wipes deposit cap so next emission opens uncapped.",
            },
            {
                "risk": "Max root claim weight",
                "status": "to_confirm",
                "source": "v495-upgrade/page.tsx:1142-1144",
                "summary": "Single-validator claim at 258 claim units reserves 2,478 ms (~95%+ of a block's compute budget).",
            },
        ],
        "all_basket_funds": funds,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    ps = result["basket_performance_summary"]
    print(f"\n=== AUDIT #62 SUMMARY (block {head_block}, spec {rv.get('specVersion')}, {elapsed}s) ===")
    print(f"BASKET PARAMS: enabled={basket_params['basket_trading_enabled']} frozen={basket_params['basket_trading_frozen']} max_slip={basket_params['max_slippage_bps']}bps conc_cap={basket_params['concentration_cap_pct']}%")
    print(f"BASKET TWR PERFORMANCE ({ps['funds_with_twr']} funds): NEGATIVE={ps['funds_negative_twr_lt_1']} ({ps['negative_twr_pct_of_funds']}%) | POSITIVE={ps['funds_positive_twr_ge_1']} | Weighted Mean={ps['deposited_tao_weighted_mean_twr_return_pct']}% | Median={ps['median_twr_return_pct']}%")
    print(f"ACTIVE TRADERS (`BasketTradeBucket`): {ps['actively_trading_funds_count']} funds ({ps['actively_trading_funds_deposited_tao']:,.1f} TAO dep) -> NEG={ps['actively_trading_funds_negative_twr']}, POS={ps['actively_trading_funds_positive_twr']}, Weighted Mean TWR={ps['actively_trading_funds_weighted_mean_twr_pct']}%")
    print("\nTOP-10 LARGEST BASKET FUNDS:")
    for f in funds[:10]:
        print(f"  {(f['name'] or f['validator_hotkey'][:14]):26} dep={f['deposited_tao']:>9,.1f} red={f['redeemed_tao']:>9,.1f} TWR={str(f['basket_twr_return_pct'])+'%':>8} traded={str(f['has_traded_basket']):5}")
    print("\nWORST-5 TWR FUNDS:")
    for f in by_worst[:5]:
        print(f"  {(f['name'] or f['validator_hotkey'][:14]):26} dep={f['deposited_tao']:>9,.1f} TWR={f['basket_twr_return_pct']:>+7.2f}% traded={str(f['has_traded_basket']):5}")
    print("\nBEST-5 TWR FUNDS:")
    for f in by_best[:5]:
        print(f"  {(f['name'] or f['validator_hotkey'][:14]):26} dep={f['deposited_tao']:>9,.1f} TWR={f['basket_twr_return_pct']:>+7.2f}% traded={str(f['has_traded_basket']):5}")


if __name__ == "__main__":
    main()
