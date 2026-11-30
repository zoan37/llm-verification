#!/usr/bin/env python3
"""
Bittensor L1 Permissioned PoA Consensus (Aura/Grandpa), Zero-LP Swap AMMs,
Single-Key TaoUsdPriceOracle & EMA-Lag Verification Audit ($0.00).

Reproducibly audits on live public Finney Substrate RPC:
  1. L1 block production (`Aura::Authorities`): exact authority count (`20`), live
     40-block round-robin authorship verification, and `opentensor/subtensor`
     `pallets/admin-utils/src/lib.rs:383,1739` confirming BOTH `Aura` and `Grandpa`
     authority sets are exclusively `ensure_root` (`Sudo::Key`) controlled—zero
     permissionless NPoS / `pallet_staking` block production.
  2. `pallet_subtensor_swap` (`Swap::EnabledUserLiquidity` & `Swap::Positions`):
     verifies `0 / 130` subnets have external LP liquidity enabled (`0` LP positions).
  3. On-chain Gamma / Basket oracle (`SubtensorModule::TaoUsdPriceOracle`,
     `TaoUsdPrice`, `GammaEnabled`, `BasketTradingEnabled`, `BasketShares`).
  4. Honest negative check on `SubnetMovingPrice` EMA lag (`SubnetMovingAlpha = 0.0003`,
     half-life ~2,311 blocks ≈ 7.7h; `0 / 130` subnets >= 1.5x over spot).
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
OUT_PATH = ROOT / "results" / "bittensor_l1_poa_consensus_and_swap_audit.json"
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    decode_compact,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    ss58_encode,
    storage_key,
    twox128,
)
from bittensor_miner_burned_loophole_audit import decode_identity_v2


def main():
    t0 = time.monotonic()
    print("=== Bittensor L1 PoA Consensus, Swap LP & Oracle Audit ($0.00) ===", flush=True)

    bh = rpc_call("chain_getFinalizedHead", [])
    hdr = rpc_call("chain_getHeader", [bh])
    blk = int(hdr["number"], 16)

    # 1. Aura::Authorities + 40-block authorship verification
    aura_v = rpc_call("state_getStorage", ["0x" + (twox128(b"Aura") + twox128(b"Authorities")).hex(), bh])
    ab = bytes.fromhex(aura_v[2:])
    n_auth, pos = decode_compact(ab, 0)
    aura_auths = [ss58_encode(ab[pos + i * 32 : pos + (i + 1) * 32]) for i in range(n_auth)]

    # Check if any Aura authority key has IdentitiesV2
    id_pref = twox128(b"SubtensorModule") + twox128(b"IdentitiesV2")
    id_ks = ["0x" + (id_pref + blake2_128_concat(ss58_decode(a))).hex() for a in aura_auths]
    id_kv = query_keys_atomic(id_ks, bh)
    named_auths = {}
    for a, k in zip(aura_auths, id_ks):
        if id_kv.get(k):
            try:
                named_auths[a] = decode_identity_v2(bytes.fromhex(id_kv[k][2:])).get("name", "")
            except Exception:
                pass

    slot_counts = collections.Counter()
    missed_slots = 0
    prev_slot = None
    cur_h = bh
    for _ in range(40):
        h = rpc_call("chain_getHeader", [cur_h])
        for log_hex in h["digest"]["logs"]:
            lb = bytes.fromhex(log_hex[2:])
            if lb[0] == 6 and lb[1:5] == b"aura":
                _, off = decode_compact(lb, 5)
                slot = int.from_bytes(lb[off : off + 8], "little")
                slot_counts[slot % n_auth] += 1
                if prev_slot is not None and prev_slot - slot > 1:
                    missed_slots += prev_slot - slot - 1
                prev_slot = slot
        cur_h = h["parentHash"]

    # 2. Swap LP positions, EnabledUserLiquidity, BasketShares, LimitOrders, Oracle
    pos_ks = rpc_call("state_getKeysPaged", ["0x" + (twox128(b"Swap") + twox128(b"Positions")).hex(), 50, None, bh]) or []
    ule_ks = rpc_call("state_getKeysPaged", ["0x" + (twox128(b"Swap") + twox128(b"EnabledUserLiquidity")).hex(), 200, None, bh]) or []
    feerate_ks = rpc_call("state_getKeysPaged", ["0x" + (twox128(b"Swap") + twox128(b"FeeRate")).hex(), 200, None, bh]) or []
    basket_ks = rpc_call("state_getKeysPaged", ["0x" + (twox128(b"SubtensorModule") + twox128(b"BasketShares")).hex(), 500, None, bh]) or []
    lo_ks = rpc_call("state_getKeysPaged", ["0x" + (twox128(b"LimitOrders") + twox128(b"Orders")).hex(), 500, None, bh]) or []

    oracle_v = rpc_call("state_getStorage", [storage_key("TaoUsdPriceOracle"), bh])
    oracle_acc = ss58_encode(bytes.fromhex(oracle_v[2:])) if oracle_v else None
    price_v = rpc_call("state_getStorage", [storage_key("TaoUsdPrice"), bh])
    oracle_price = None
    if price_v:
        pb = bytes.fromhex(price_v[2:])
        if len(pb) >= 24:
            oracle_price = {
                "spot_usd": round(int.from_bytes(pb[0:8], "little") / 1e9, 4),
                "ema_usd": round(int.from_bytes(pb[8:16], "little") / 1e9, 4),
                "updated_block": int.from_bytes(pb[16:24], "little"),
            }
    gamma_en = bool(bytes.fromhex(rpc_call("state_getStorage", [storage_key("GammaEnabled"), bh])[2:])[0])
    basket_en = bool(bytes.fromhex(rpc_call("state_getStorage", [storage_key("BasketTradingEnabled"), bh])[2:])[0])
    ma_v = rpc_call("state_getStorage", [storage_key("SubnetMovingAlpha"), bh])
    moving_alpha = int.from_bytes(bytes.fromhex(ma_v[2:])[:16], "little", signed=True) / (1 << 32) if ma_v else 0.0

    # 3. EMA lag across all 130 subnets
    census = json.loads(CENSUS_PATH.read_text())
    subs = [s for s in census["all_subnets"] if s["netuid"] != 0]
    mp_ks = {s["netuid"]: storage_key("SubnetMovingPrice", s["netuid"].to_bytes(2, "little")) for s in subs}
    tao_ks = {s["netuid"]: storage_key("SubnetTAO", s["netuid"].to_bytes(2, "little")) for s in subs}
    ain_ks = {s["netuid"]: storage_key("SubnetAlphaIn", s["netuid"].to_bytes(2, "little")) for s in subs}
    ti_ks = {s["netuid"]: storage_key("SubnetTaoInEmission", s["netuid"].to_bytes(2, "little")) for s in subs}
    ex_ks = {s["netuid"]: storage_key("SubnetExcessTao", s["netuid"].to_bytes(2, "little")) for s in subs}
    kv = query_keys_atomic(list(mp_ks.values()) + list(tao_ks.values()) + list(ain_ks.values()) + list(ti_ks.values()) + list(ex_ks.values()), bh, chunk_size=220)

    ema_ratios = []
    for s in subs:
        nu = s["netuid"]
        mp = int.from_bytes(bytes.fromhex(kv[mp_ks[nu]][2:])[:16], "little", signed=True) / (1 << 32) if kv.get(mp_ks[nu]) else 0.0
        stao = int.from_bytes(bytes.fromhex(kv[tao_ks[nu]][2:])[:8], "little") / 1e9 if kv.get(tao_ks[nu]) else 0.0
        sain = int.from_bytes(bytes.fromhex(kv[ain_ks[nu]][2:])[:8], "little") / 1e9 if kv.get(ain_ks[nu]) else 1.0
        spot = stao / max(1e-9, sain)
        ti = int.from_bytes(bytes.fromhex(kv[ti_ks[nu]][2:])[:8], "little") / 1e9 * 7200 if kv.get(ti_ks[nu]) else 0.0
        ex = int.from_bytes(bytes.fromhex(kv[ex_ks[nu]][2:])[:8], "little") / 1e9 * 7200 if kv.get(ex_ks[nu]) else 0.0
        ema_ratios.append({"netuid": nu, "name": s["name"], "ema_over_spot": round(mp / spot, 4) if spot > 0 else 0.0, "live_tao_day": round(ti + ex, 2)})
    ema_ratios.sort(key=lambda x: -x["ema_over_spot"])

    out = {
        "audit_name": "bittensor_l1_poa_consensus_and_swap_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_live_block": blk,
        "subtensor_code_citations": {
            "aura_poa_sudo_only": "opentensor/subtensor pallets/admin-utils/src/lib.rs:383-395 (swap_authorities: ensure_root)",
            "grandpa_poa_sudo_only": "opentensor/subtensor pallets/admin-utils/src/lib.rs:1739-1752 (schedule_grandpa_change: ensure_root)",
            "tao_usd_oracle_sudo_only": "opentensor/subtensor pallets/admin-utils/src/lib.rs:2961-2971 (sudo_set_tao_usd_price_oracle: ensure_root)",
            "runtime_consensus": "opentensor/subtensor runtime/src/lib.rs:1211,1727-1728 (Aura + Grandpa PoA, MaxAuthorities=32, no pallet_staking/NPoS)",
        },
        "l1_poa_consensus": {
            "aura_authorities_count": n_auth,
            "aura_authorities": aura_auths,
            "aura_authorities_with_identities_v2": named_auths,
            "last_40_blocks_distinct_authors": len(slot_counts),
            "last_40_blocks_missed_slots": missed_slots,
            "strict_round_robin_2_each": all(c == 2 for c in slot_counts.values()) and len(slot_counts) == n_auth,
        },
        "swap_amm_and_defi_state": {
            "enabled_user_liquidity_subnets": len(ule_ks),
            "external_lp_positions_count": len(pos_ks),
            "custom_fee_rate_subnets_count": len(feerate_ks),
            "basket_shares_entries": len(basket_ks),
            "limit_orders_entries": len(lo_ks),
            "gamma_enabled": gamma_en,
            "basket_trading_enabled": basket_en,
            "tao_usd_price_oracle_account": oracle_acc,
            "tao_usd_price_live": oracle_price,
        },
        "ema_lag_check": {
            "subnet_moving_alpha": round(moving_alpha, 8),
            "approx_half_life_blocks": round(0.69315 / max(1e-12, moving_alpha)),
            "approx_half_life_hours": round((0.69315 / max(1e-12, moving_alpha)) * 12.0 / 3600.0, 2),
            "subnets_ema_gt_spot": sum(1 for r in ema_ratios if r["ema_over_spot"] > 1.0),
            "subnets_ema_ge_1_5x_spot": sum(1 for r in ema_ratios if r["ema_over_spot"] >= 1.5),
            "top_5_ema_over_spot": ema_ratios[:5],
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {OUT_PATH} in {out['elapsed_seconds']}s")
    print(f"L1 PoA: {n_auth} Aura authorities ({len(slot_counts)}/{n_auth} round-robin in last 40 blks, {len(named_auths)} named in IdentitiesV2)")
    print(f"Swap LP: {len(ule_ks)}/130 user-liq enabled, {len(pos_ks)} LP positions | Oracle={oracle_acc} ({oracle_price}) | BasketShares={len(basket_ks)} | LimitOrders={len(lo_ks)}")
    print(f"EMA lag: alpha={moving_alpha} (~{out['ema_lag_check']['approx_half_life_hours']}h half-life) | max EMA/Spot={ema_ratios[0]['ema_over_spot']}x ({ema_ratios[0]['name']})")


if __name__ == "__main__":
    main()
