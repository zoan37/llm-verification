#!/usr/bin/env python3
"""
Audit #61 — Bittensor `EpochConsensus::Null` (Protocol-Native Yuma Opt-Out),
True Total TAO Emissions (`SubnetTaoInEmission + SubnetExcessTao` Chain-Buy Split),
`SubnetProtocolAlpha`, `SubnetEmaTaoFlow` Net-Outflow Census & Hill `EmissionGateBar` Audit.

Executed at $0.00 spend against a single finalized Finney RPC block (pure Python stdlib):

  1. `EpochConsensus::Null` Census (`SubnetEpochConsensus`, lib.rs:654-662):
     - Identifies every subnet that has switched off Yuma Consensus in favor of
       `EpochConsensus::Null` ("Use the largest-stake validator's weights and
       stake-proportional dividends").

  2. True Total Daily TAO Emissions (`SubnetTaoInEmission + SubnetExcessTao`) &
     `SubnetProtocolAlpha` Census across ALL 131 Active Subnets:
     - Per `run_coinbase.rs:117-141, 265-285`, older subnets hit the `root_proportion`
       LP injection cap (`SubnetTaoInEmission`) and route the remainder (`SubnetExcessTao`)
       into protocol market-buy swaps (`swap_tao_for_alpha`), accumulating
       `SubnetProtocolAlpha`.
     - Measures exact `SubnetTaoInEmission`, `SubnetExcessTao`, total daily TAO emission,
       chain-buy share %, Top-10 / Top-32 emission concentration under the cubic Hill gate
       (`EmissionBarRank = 32`, `EmissionGateExponent = 3`, `EmissionGateBar`), and total
       spot-marked `SubnetProtocolAlpha` across all 131 subnets.

  3. User TAO Flow (`SubnetEmaTaoFlow`) vs Protocol Cost Flow (`SubnetEmaProtocolFlow`) Census:
     - Decodes exact `(u64, I64F64)` fixed-point EMA flow for every subnet to measure:
       (a) how many subnets have NEGATIVE user `SubnetEmaTaoFlow` (net user TAO bleeding out),
       (b) how many have negative net flow (`user_flow - protocol_flow`),
       (c) exact `total_tao_day / 1,000 TAO pool` emission-efficiency ratio comparing
           flagship compute subnets (`SN64 Chutes`, `SN51 Lium`, `SN4 Targon`) against
           micro-pool `TaoFlow` winners (`SN26`, `SN92`, `SN113`, `SN116`, `SN36`).
"""

from __future__ import annotations

import json
import pathlib
import struct
import time
import urllib.request

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_null_consensus_excess_tao_and_taoflow_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261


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


def fetch_all_kv(pallet: str, item: str, bh: str, cap: int = 500):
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


def parse_u16_map(kv, item: str):
    pref = sp("SubtensorModule", item)
    m = {}
    for k, v in kv:
        if not v:
            continue
        nid = struct.unpack_from("<H", bytes.fromhex(k[len(pref):]), 0)[0]
        m[nid] = v
    return m


def decode_u64(v: str | None) -> int:
    return struct.unpack_from("<Q", bytes.fromhex(v[2:]), 0)[0] if v else 0


def decode_u64f64(v: str | None) -> float:
    if not v:
        return 0.0
    b = bytes.fromhex(v[2:])
    if len(b) < 16:
        return 0.0
    return int.from_bytes(b[:16], "little", signed=False) / float(1 << 64)


def decode_ema_flow_rao(v: str | None) -> tuple[int | None, float | None]:
    """Decode (u64 last_block, I64F64 ema_flow_rao) -> (block, ema_tao)."""
    if not v:
        return None, None
    b = bytes.fromhex(v[2:])
    if len(b) < 24:
        return None, None
    blk = struct.unpack_from("<Q", b, 0)[0]
    raw_i128 = int.from_bytes(b[8:24], "little", signed=True)
    rao_val = raw_i128 / float(1 << 64)
    return blk, rao_val / 1e9


def main():
    t0 = time.time()
    bh = rpc("chain_getFinalizedHead")
    head_block = int(rpc("chain_getHeader", [bh])["number"], 16)
    print(f"Finney finalized head block: {head_block}")

    # Global gate & flow parameters
    bar_hex = rpc("state_getStorage", [sp("SubtensorModule", "EmissionGateBar"), bh])
    exp_hex = rpc("state_getStorage", [sp("SubtensorModule", "EmissionGateExponent"), bh])
    rank_hex = rpc("state_getStorage", [sp("SubtensorModule", "EmissionBarRank"), bh])
    net_flow_hex = rpc("state_getStorage", [sp("SubtensorModule", "NetTaoFlowEnabled"), bh])
    tw_hex = rpc("state_getStorage", [sp("SubtensorModule", "TaoWeight"), bh])
    usd_hex = rpc("state_getStorage", [sp("SubtensorModule", "TaoUsdPrice"), bh])

    gate_bar = decode_u64f64(bar_hex)
    gate_exp = decode_u64f64(exp_hex) if exp_hex else 3.0  # DefaultEmissionGateExponent = 3
    gate_rank = struct.unpack_from("<H", bytes.fromhex(rank_hex[2:]), 0)[0] if rank_hex else 32
    net_flow_enabled = bool(bytes.fromhex(net_flow_hex[2:])[0]) if net_flow_hex else True
    tao_weight = decode_u64(tw_hex) / float(1 << 64) if tw_hex else 0.18
    tao_usd = round(struct.unpack_from("<Q", bytes.fromhex(usd_hex[2:]), 0)[0] / 1e9, 4) if usd_hex else 0.0

    # Per-subnet storage
    own_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetOwner", bh), "SubnetOwner")
    ec_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetEpochConsensus", bh), "SubnetEpochConsensus")
    tin_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetTaoInEmission", bh), "SubnetTaoInEmission")
    exc_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetExcessTao", bh), "SubnetExcessTao")
    pal_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetProtocolAlpha", bh), "SubnetProtocolAlpha")
    tao_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetTAO", bh), "SubnetTAO")
    ain_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetAlphaIn", bh), "SubnetAlphaIn")
    eflow_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetEmaTaoFlow", bh), "SubnetEmaTaoFlow")
    pflow_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetEmaProtocolFlow", bh), "SubnetEmaProtocolFlow")
    id_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetIdentitiesV3", bh), "SubnetIdentitiesV3")

    sn_names: dict[int, str] = {}
    for nid, v in id_m.items():
        if nid == 0:
            continue
        try:
            vb = bytes.fromhex(v[2:])
            n, off = read_compact(vb, 0)
            sn_names[nid] = vb[off : off + n].decode("utf-8", "replace")
        except Exception:
            pass

    nids = sorted(n for n in own_m.keys() if n > 0)
    rows = []
    tot_tin_day = tot_exc_day = tot_all_day = tot_proto_alpha_tao = 0.0
    null_consensus_rows = []
    neg_user_flow = pos_user_flow = zero_or_unset_flow = 0
    neg_net_flow = pos_net_flow = 0

    for nid in nids:
        ec_byte = bytes.fromhex(ec_m[nid][2:])[0] if nid in ec_m else 0
        ec_mode = "Null" if ec_byte == 1 else "Yuma"
        tin_day = decode_u64(tin_m.get(nid)) * 7200.0 / 1e9
        exc_day = decode_u64(exc_m.get(nid)) * 7200.0 / 1e9
        tot_day = tin_day + exc_day
        pool_tao = decode_u64(tao_m.get(nid)) / 1e9
        alpha_in = decode_u64(ain_m.get(nid)) / 1e9
        spot = (pool_tao / alpha_in) if alpha_in > 0 else 0.0
        proto_alpha = decode_u64(pal_m.get(nid)) / 1e9
        proto_alpha_tao = proto_alpha * spot

        ublk, uflow = decode_ema_flow_rao(eflow_m.get(nid))
        pblk, pflow = decode_ema_flow_rao(pflow_m.get(nid))
        net_flow = (uflow - (pflow or 0.0)) if uflow is not None else None

        if uflow is None:
            zero_or_unset_flow += 1
        elif uflow < 0:
            neg_user_flow += 1
        else:
            pos_user_flow += 1

        if net_flow is not None:
            if net_flow < 0:
                neg_net_flow += 1
            else:
                pos_net_flow += 1

        eff_per_1k = round(tot_day / (pool_tao / 1000.0), 2) if pool_tao > 1.0 else 0.0
        exc_share_pct = round(exc_day / tot_day * 100.0, 2) if tot_day > 0 else 0.0

        tot_tin_day += tin_day
        tot_exc_day += exc_day
        tot_all_day += tot_day
        tot_proto_alpha_tao += proto_alpha_tao

        row = {
            "netuid": nid,
            "name": sn_names.get(nid, f"SN{nid}"),
            "epoch_consensus": ec_mode,
            "pool_tao": round(pool_tao, 2),
            "tao_in_emission_day": round(tin_day, 2),
            "excess_tao_chain_buy_day": round(exc_day, 2),
            "total_tao_emission_day": round(tot_day, 2),
            "chain_buy_share_pct": exc_share_pct,
            "total_tao_day_per_1k_pool": eff_per_1k,
            "protocol_alpha_spot_tao": round(proto_alpha_tao, 2),
            "ema_user_tao_flow_tao": round(uflow, 4) if uflow is not None else None,
            "ema_protocol_flow_tao": round(pflow, 4) if pflow is not None else None,
            "ema_net_flow_tao": round(net_flow, 4) if net_flow is not None else None,
        }
        rows.append(row)
        if ec_mode == "Null":
            null_consensus_rows.append(row)

    rows_by_tot = sorted(rows, key=lambda x: x["total_tao_emission_day"], reverse=True)
    rows_by_eff = sorted([r for r in rows if r["pool_tao"] >= 100.0], key=lambda x: x["total_tao_day_per_1k_pool"], reverse=True)

    top10_tot = sum(r["total_tao_emission_day"] for r in rows_by_tot[:10])
    top32_tot = sum(r["total_tao_emission_day"] for r in rows_by_tot[:32])
    bottom99_tot = sum(r["total_tao_emission_day"] for r in rows_by_tot[32:])
    sub_1_tao_day = sum(1 for r in rows if r["total_tao_emission_day"] < 1.0)
    sub_5_tao_day = sum(1 for r in rows if r["total_tao_emission_day"] < 5.0)

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_null_consensus_excess_tao_and_taoflow_audit",
        "audit_number": 61,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_finalized_block": head_block,
        "active_subnets": len(nids),
        "live_protocol_parameters": {
            "tao_usd_oracle": tao_usd,
            "tao_weight": round(tao_weight, 4),
            "net_tao_flow_enabled": net_flow_enabled,
            "emission_bar_rank_N": gate_rank,
            "emission_gate_hill_exponent_h": round(gate_exp, 2),
            "emission_gate_bar_theta": round(gate_bar, 6),
        },
        "epoch_consensus_null_audit": {
            "source_ref": "pallets/subtensor/src/lib.rs:654-662 (EpochConsensus::Null)",
            "null_consensus_subnets_count": len(null_consensus_rows),
            "null_consensus_subnets": sorted(null_consensus_rows, key=lambda x: x["total_tao_emission_day"], reverse=True),
        },
        "true_total_tao_emissions_and_chain_buy_split": {
            "total_tao_in_emission_day": round(tot_tin_day, 2),
            "total_excess_tao_chain_buy_day": round(tot_exc_day, 2),
            "total_combined_tao_emission_day": round(tot_all_day, 2),
            "chain_buy_share_of_all_tao_emissions_pct": round(tot_exc_day / max(tot_all_day, 1e-9) * 100.0, 2),
            "total_subnet_protocol_alpha_spot_tao": round(tot_proto_alpha_tao, 2),
            "total_subnet_protocol_alpha_spot_usd": round(tot_proto_alpha_tao * tao_usd, 2),
            "top10_subnets_share_of_total_emissions_pct": round(top10_tot / max(tot_all_day, 1e-9) * 100.0, 2),
            "top32_subnets_share_of_total_emissions_pct": round(top32_tot / max(tot_all_day, 1e-9) * 100.0, 2),
            "bottom99_subnets_share_of_total_emissions_pct": round(bottom99_tot / max(tot_all_day, 1e-9) * 100.0, 2),
            "subnets_receiving_lt_1_tao_day": sub_1_tao_day,
            "subnets_receiving_lt_5_tao_day": sub_5_tao_day,
        },
        "taoflow_ema_census": {
            "subnets_with_negative_user_ema_flow": neg_user_flow,
            "subnets_with_positive_user_ema_flow": pos_user_flow,
            "subnets_without_ema_flow_entry": zero_or_unset_flow,
            "negative_user_flow_pct_of_tracked": round(neg_user_flow / max(neg_user_flow + pos_user_flow, 1) * 100.0, 2),
            "subnets_with_negative_net_flow_user_minus_proto": neg_net_flow,
            "subnets_with_positive_net_flow_user_minus_proto": pos_net_flow,
        },
        "top20_by_true_total_tao_emission": rows_by_tot[:20],
        "top10_highest_emission_per_1k_pool": rows_by_eff[:10],
        "all_131_subnets": rows_by_tot,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    em = result["true_total_tao_emissions_and_chain_buy_split"]
    tf = result["taoflow_ema_census"]
    print(f"\n=== AUDIT #61 SUMMARY (block {head_block}, {elapsed}s) ===")
    print(f"PARAMS: TaoWeight={tao_weight:.4f} | NetTaoFlow={net_flow_enabled} | HillGate N={gate_rank}, h={gate_exp}, theta={gate_bar:.6f}")
    print(f"EPOCH CONSENSUS::NULL (Yuma OFF!): {len(null_consensus_rows)} subnets -> {[(r['netuid'], r['name'], r['total_tao_emission_day']) for r in null_consensus_rows]}")
    print(f"TRUE TOTAL TAO EMISSIONS: {em['total_combined_tao_emission_day']:,.2f} TAO/d = {em['total_tao_in_emission_day']:,.2f} LP-in + {em['total_excess_tao_chain_buy_day']:,.2f} ExcessTao chain-buys ({em['chain_buy_share_of_all_tao_emissions_pct']}%)")
    print(f"  SubnetProtocolAlpha held by protocol = {em['total_subnet_protocol_alpha_spot_tao']:,.1f} TAO (${em['total_subnet_protocol_alpha_spot_usd']/1e6:.1f}M)")
    print(f"  Hill Gate Cliff: Top-10 = {em['top10_subnets_share_of_total_emissions_pct']}% | Top-32 = {em['top32_subnets_share_of_total_emissions_pct']}% | Bottom-99 = {em['bottom99_subnets_share_of_total_emissions_pct']}% | <1 TAO/d = {sub_1_tao_day} subnets | <5 TAO/d = {sub_5_tao_day}")
    print(f"TAOFLOW EMA: {neg_user_flow}/{neg_user_flow+pos_user_flow} ({tf['negative_user_flow_pct_of_tracked']}%) have NEGATIVE user EMA TAO flow! ({neg_net_flow} neg net flow vs {pos_net_flow} pos)")
    print("\nTOP-15 BY TRUE TOTAL TAO/DAY (LP-IN + CHAIN-BUY EXCESS):")
    for r in rows_by_tot[:15]:
        print(
            f"  SN{r['netuid']:>3} {r['name'][:12]:12} [{r['epoch_consensus']:4}] Total={r['total_tao_emission_day']:>6.1f} TAO/d "
            f"(LP={r['tao_in_emission_day']:>5.1f} + Buy={r['excess_tao_chain_buy_day']:>5.1f} [{r['chain_buy_share_pct']:>5.1f}%]) "
            f"Pool={r['pool_tao']:>8,.0f} Eff={r['total_tao_day_per_1k_pool']:>6.2f}/1k UserEMA={r['ema_user_tao_flow_tao']}"
        )


if __name__ == "__main__":
    main()
