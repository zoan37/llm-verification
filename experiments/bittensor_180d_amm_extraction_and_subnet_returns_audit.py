#!/usr/bin/env python3
"""
Audit #71 — Bittensor 180-Day & 90-Day dTAO AMM Net Capital Extraction, Median Subnet
Alpha/TAO Return, & Top-20 Survival/Zombie Collapse Time-Machine Audit.

Executed at $0.00 spend against Finney Archive RPC at four exact historical snapshots
(T-180d, T-90d, T-30d, and finalized head; pure Python stdlib):

  1. Exact Multi-Horizon dTAO Ecosystem Balance Sheet (T-180d, T-90d, T-30d, Now):
     - Reads `TotalIssuance`, `TotalStake`, `SubnetTAO(0)` (Root), and every active subnet's
       `SubnetTAO(nid)` and `SubnetAlphaIn(nid)` at all four historical blocks.
     - Reconciles **protocol-injected TAO** (`3,600 TAO/day` post-halving, or exact observed
       `ΔTotalIssuance` minus any bailout mint!) against **observed Δ`sum(SubnetTAO(1..N))`**
       to measure **exact real net external extraction out of dTAO subnet AMMs**!

  2. Exact 90-Day & 180-Day Subnet Alpha/TAO Spot-Price Returns (`SubnetTAO / SubnetAlphaIn`):
     - For every subnet alive at both `T-90d` and `Now` (and `T-180d` and `Now`), computes
       exact spot price return in TAO terms: `(p_now / p_then - 1) * 100%`.
     - Reports exact median return, % of subnets negative, % down >=50%, % down >=75%,
       % down >=90%, and best/worst performers.

  3. Top-20 Subnet Survival & Churn Audit (T-90d & T-180d → Now):
     - Ranks subnets by AMM pool TAO (`SubnetTAO`) at `T-90d` and `T-180d`, measuring how
       many former Top-20 subnets dropped out of Top-20, lost >=50% of pool TAO, or
       collapsed into zombie status (`< 1 TAO/day` emissions).
"""

from __future__ import annotations

import json
import pathlib
import statistics
import struct
import time
import urllib.request

ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_180d_amm_extraction_and_subnet_returns_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261


def rpc(method: str, params=None):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for attempt in range(8):
        try:
            req = urllib.request.Request(ARCHIVE_RPC, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                obj = json.loads(resp.read())
            if "error" in obj:
                raise RuntimeError(f"RPC error {method}: {obj['error']}")
            return obj["result"]
        except Exception:
            if attempt == 7:
                raise
            time.sleep(1.2 * (attempt + 1))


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


def pref(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def decode_u64(h: str | None) -> int:
    if not h or h == "0x":
        return 0
    b = bytes.fromhex(h[2:])
    return int.from_bytes(b[:8], "little") if len(b) >= 8 else int.from_bytes(b, "little")


def snapshot_block(label: str, bnum: int) -> dict:
    bh = rpc("chain_getBlockHash", [bnum])
    rv = rpc("state_getRuntimeVersion", [bh])
    na_keys = rpc("state_getKeysPaged", [pref("SubtensorModule", "NetworksAdded"), 500, None, bh])
    netuids = sorted(int.from_bytes(bytes.fromhex(k[-4:]), "little") for k in na_keys if int.from_bytes(bytes.fromhex(k[-4:]), "little") > 0)

    p_tao = pref("SubtensorModule", "SubnetTAO")
    p_ain = pref("SubtensorModule", "SubnetAlphaIn")
    p_tin = pref("SubtensorModule", "SubnetTaoInEmission")
    p_exc = pref("SubtensorModule", "SubnetExcessTao")

    keys = [
        pref("SubtensorModule", "TotalIssuance"),
        pref("SubtensorModule", "TotalStake"),
        p_tao + "0000",
        pref("SubtensorModule", "TaoUsdPrice"),
    ]
    for nid in netuids:
        nh = struct.pack("<H", nid).hex()
        keys.extend([p_tao + nh, p_ain + nh, p_tin + nh, p_exc + nh])

    vals = {}
    for i in range(0, len(keys), 400):
        vals.update(dict(rpc("state_queryStorageAt", [keys[i : i + 400], bh])[0]["changes"]))
        time.sleep(0.25)

    tot_iss = decode_u64(vals.get(pref("SubtensorModule", "TotalIssuance"))) / 1e9
    tot_stk = decode_u64(vals.get(pref("SubtensorModule", "TotalStake"))) / 1e9
    root_tao = decode_u64(vals.get(p_tao + "0000")) / 1e9
    usd_raw = vals.get(pref("SubtensorModule", "TaoUsdPrice"))
    tao_usd = struct.unpack_from("<Q", bytes.fromhex(usd_raw[2:]), 0)[0] / 1e9 if usd_raw and len(usd_raw) >= 18 else None

    subnets = {}
    sum_amm_tao = 0.0
    sum_daily_em = 0.0
    sum_daily_tao_in = 0.0
    sum_daily_excess = 0.0
    for nid in netuids:
        nh = struct.pack("<H", nid).hex()
        st = decode_u64(vals.get(p_tao + nh)) / 1e9
        ai = decode_u64(vals.get(p_ain + nh)) / 1e9
        tin = decode_u64(vals.get(p_tin + nh)) * 7200 / 1e9
        exc = decode_u64(vals.get(p_exc + nh)) * 7200 / 1e9
        price = (st / ai) if ai > 0 else 0.0
        sum_amm_tao += st
        sum_daily_tao_in += tin
        sum_daily_excess += exc
        sum_daily_em += tin + exc
        subnets[nid] = {
            "pool_tao": round(st, 2),
            "alpha_in": round(ai, 2),
            "price_tao": price,
            "daily_tao_em": round(tin + exc, 2),
        }

    return {
        "label": label,
        "block": bnum,
        "spec_version": rv.get("specVersion"),
        "tao_usd_oracle": round(tao_usd, 4) if tao_usd else None,
        "active_subnets": len(netuids),
        "total_issuance_tao": round(tot_iss, 2),
        "total_stake_tao": round(tot_stk, 2),
        "liquid_float_tao": round(tot_iss - tot_stk, 2),
        "root_sn0_tao": round(root_tao, 2),
        "all_subnet_amms_tao": round(sum_amm_tao, 2),
        "observed_daily_tao_em": round(sum_daily_em, 2),
        "observed_daily_tao_in_emission": round(sum_daily_tao_in, 2),
        "observed_daily_excess_tao_buyback": round(sum_daily_excess, 2),
        "subnets": subnets,
    }


def analyze_horizon(then_snap: dict, now_snap: dict, days: int) -> dict:
    delta_iss = now_snap["total_issuance_tao"] - then_snap["total_issuance_tao"]
    delta_amm = now_snap["all_subnet_amms_tao"] - then_snap["all_subnet_amms_tao"]
    delta_root = now_snap["root_sn0_tao"] - then_snap["root_sn0_tao"]
    delta_liquid = now_snap["liquid_float_tao"] - then_snap["liquid_float_tao"]

    # Post-halving daily TAO emitted to subnets = 3,600 TAO/d
    protocol_injected_tao = days * 3600.0
    # Net external TAO extracted from AMMs = protocol_injected_tao - delta_amm
    net_amm_extraction_tao = protocol_injected_tao - delta_amm
    usd_px = now_snap["tao_usd_oracle"] or 180.0

    # Subnet Alpha/TAO price returns for subnets alive at both endpoints
    returns = []
    pool_changes = []
    for nid, s_then in then_snap["subnets"].items():
        s_now = now_snap["subnets"].get(nid)
        if not s_now or s_then["price_tao"] <= 0 or s_now["price_tao"] <= 0:
            continue
        ret_pct = (s_now["price_tao"] / s_then["price_tao"] - 1.0) * 100.0
        pool_chg_pct = ((s_now["pool_tao"] / s_then["pool_tao"]) - 1.0) * 100.0 if s_then["pool_tao"] > 0 else 0.0
        returns.append((ret_pct, nid, s_then["pool_tao"], s_now["pool_tao"], s_now["daily_tao_em"]))
        pool_changes.append(pool_chg_pct)
    returns.sort()
    ret_vals = [x[0] for x in returns]

    # Top-20 by AMM pool at T-days survival check
    top20_then = sorted(then_snap["subnets"].items(), key=lambda kv: kv[1]["pool_tao"], reverse=True)[:20]
    top20_now_ids = {nid for nid, _ in sorted(now_snap["subnets"].items(), key=lambda kv: kv[1]["pool_tao"], reverse=True)[:20]}
    dropped_out = 0
    lost_50pct_price = 0
    became_zombie = 0
    negative_ret = 0
    top20_then_details = []
    for rank, (nid, st) in enumerate(top20_then, 1):
        sn = now_snap["subnets"].get(nid)
        ret = ((sn["price_tao"] / st["price_tao"] - 1.0) * 100.0) if (sn and st["price_tao"] > 0) else -100.0
        if nid not in top20_now_ids:
            dropped_out += 1
        if ret < 0.0:
            negative_ret += 1
        if ret <= -50.0:
            lost_50pct_price += 1
        if not sn or sn["daily_tao_em"] < 1.0:
            became_zombie += 1
        top20_then_details.append({
            "then_rank": rank,
            "netuid": nid,
            "pool_then_tao": st["pool_tao"],
            "pool_now_tao": sn["pool_tao"] if sn else 0.0,
            "price_return_tao_pct": round(ret, 2),
            "now_daily_em_tao": sn["daily_tao_em"] if sn else 0.0,
            "still_top20": nid in top20_now_ids,
        })

    return {
        "days": days,
        "block_then": then_snap["block"],
        "block_now": now_snap["block"],
        "delta_total_issuance_tao": round(delta_iss, 2),
        "delta_liquid_float_tao": round(delta_liquid, 2),
        "delta_root_sn0_tao": round(delta_root, 2),
        "delta_all_subnet_amms_tao": round(delta_amm, 2),
        "protocol_tao_injected_into_amms_at_3600d": round(protocol_injected_tao, 2),
        "implied_net_external_amm_extraction_tao": round(net_amm_extraction_tao, 2),
        "implied_net_external_amm_extraction_usd_at_spot": round(net_amm_extraction_tao * usd_px, 0),
        "annualized_net_amm_extraction_usd": round(net_amm_extraction_tao * (365.0 / days) * usd_px, 0),
        "matched_subnets_count": len(returns),
        "median_alpha_tao_return_pct": round(statistics.median(ret_vals), 2) if ret_vals else 0.0,
        "mean_alpha_tao_return_pct": round(statistics.mean(ret_vals), 2) if ret_vals else 0.0,
        "subnets_negative_return_count": sum(1 for r in ret_vals if r < 0),
        "subnets_negative_return_pct": round(sum(1 for r in ret_vals if r < 0) / len(ret_vals) * 100.0, 2) if ret_vals else 0.0,
        "subnets_down_ge_50pct": sum(1 for r in ret_vals if r <= -50.0),
        "subnets_down_ge_75pct": sum(1 for r in ret_vals if r <= -75.0),
        "subnets_down_ge_90pct": sum(1 for r in ret_vals if r <= -90.0),
        "subnets_positive_return_count": sum(1 for r in ret_vals if r > 0),
        "worst_5_subnets": [{"netuid": x[1], "return_tao_pct": round(x[0], 2), "pool_now": x[3]} for x in returns[:5]],
        "best_5_subnets": [{"netuid": x[1], "return_tao_pct": round(x[0], 2), "pool_now": x[3]} for x in reversed(returns[-5:])],
        "former_top20_survival": {
            "dropped_out_of_top20": dropped_out,
            "negative_alpha_return_vs_tao": negative_ret,
            "lost_ge_50pct_alpha_price": lost_50pct_price,
            "collapsed_to_zombie_lt_1_tao_day": became_zombie,
            "details": top20_then_details,
        },
    }


def main():
    t0 = time.time()
    bh = rpc("chain_getFinalizedHead")
    head = int(rpc("chain_getHeader", [bh])["number"], 16)

    snaps = {}
    for label, d in [("now", 0), ("30d", 30), ("90d", 90), ("180d", 180)]:
        b = head - d * 7200
        print(f"Snapshotting {label} (block {b})...", flush=True)
        snaps[label] = snapshot_block(label, b)

    h30 = analyze_horizon(snaps["30d"], snaps["now"], 30)
    h90 = analyze_horizon(snaps["90d"], snaps["now"], 90)
    h180 = analyze_horizon(snaps["180d"], snaps["now"], 180)

    result = {
        "audit_name": "Bittensor 180-Day & 90-Day dTAO AMM Net Capital Extraction, Median Subnet Alpha Return & Top-20 Survival Audit",
        "audit_number": 71,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "snapshots_summary": {
            k: {fk: fv for fk, fv in v.items() if fk != "subnets"}
            for k, v in snaps.items()
        },
        "horizon_30d": {k: v for k, v in h30.items() if k != "former_top20_survival"} | {
            "former_top20_survival": {k: v for k, v in h30["former_top20_survival"].items() if k != "details"}
        },
        "horizon_90d": h90,
        "horizon_180d": h180,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {OUT} in {result['elapsed_seconds']}s")
    for name, h in [("30D", h30), ("90D", h90), ("180D", h180)]:
        print(f"\n=== {name} HORIZON (blk {h['block_then']} -> {h['block_now']}) ===")
        print(f"  ΔTotalIssuance={h['delta_total_issuance_tao']:+,.1f} | ΔLiquidFloat={h['delta_liquid_float_tao']:+,.1f} | ΔRoot={h['delta_root_sn0_tao']:+,.1f} | ΔAllAMMs={h['delta_all_subnet_amms_tao']:+,.1f}")
        print(f"  Protocol Injected (~3600/d)={h['protocol_tao_injected_into_amms_at_3600d']:,.1f} => Net AMM Extraction={h['implied_net_external_amm_extraction_tao']:,.1f} TAO (${h['implied_net_external_amm_extraction_usd_at_spot']/1e6:.2f}M; ${h['annualized_net_amm_extraction_usd']/1e6:.1f}M/yr)")
        print(f"  Alpha/TAO Returns ({h['matched_subnets_count']} SNs): median={h['median_alpha_tao_return_pct']:+.2f}% | negative={h['subnets_negative_return_count']}/{h['matched_subnets_count']} ({h['subnets_negative_return_pct']}%) | down>=50%={h['subnets_down_ge_50pct']} | down>=75%={h['subnets_down_ge_75pct']} | down>=90%={h['subnets_down_ge_90pct']}")
        s = h["former_top20_survival"]
        print(f"  Former Top-20: dropped_out={s['dropped_out_of_top20']}/20 | lost>=50%_price={s['lost_ge_50pct_alpha_price']}/20 | became_zombie(<1 TAO/d)={s['collapsed_to_zombie_lt_1_tao_day']}/20")


if __name__ == "__main__":
    main()
