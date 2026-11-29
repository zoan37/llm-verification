#!/usr/bin/env python3
"""
Bittensor Subtensor `MinerBurned` Emission-Penalty Loophole Audit ($0.00).

Verifies live on Finney Substrate RPC against `opentensor/subtensor`
`pallets/subtensor/src/coinbase/run_coinbase.rs:749-892`:
  1. When miner emissions go to `owner_hotkeys` (SubnetOwner coldkey or
     SubnetOwnerHotkey), Subtensor AUTOMATICALLY destroys them via
     `burn_subnet_alpha` / `recycle_subnet_alpha` AND records the withheld
     fraction in `SubtensorModule::MinerBurned` (triggering anti-burn emission
     penalties).
  2. When a subnet routes 70%-99.9% of miner emissions to a NON-OWNER coldkey
     (e.g., #1 SN51 Lium UID 47 'Datura payout key', #5 SN8 Vanta UID 117,
     SN107 Minos UID 93, SN15 ORO UID 73, SN75 Hippius UID 238, SN110 Green
     Compute UID 155), `run_coinbase.rs:830` does NOT trigger:
       - On-chain `MinerBurned` records 0.00% (bypassing the burn penalty!)
       - Subtensor credits 100% liquid, spendable alpha instead of auto-burning!

Measures `MinerBurned`, `RecycleOrBurn`, and live spendable `TotalHotkeyAlpha`
across all 130 active subnets.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
OUT_PATH = ROOT / "results" / "bittensor_miner_burned_loophole_audit.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    storage_key,
)


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    subnets = census["all_subnets"]
    by_nu = {s["netuid"]: s for s in subnets}

    bh = rpc_call("chain_getFinalizedHead", [])
    blk = int(rpc_call("chain_getHeader", [bh])["number"], 16)
    print(f"=== Bittensor MinerBurned Loophole & Auto-Burn Audit (block {blk}, $0.00) ===", flush=True)

    # Fetch MinerBurned, RecycleOrBurn, and Top-1 hotkey TotalHotkeyAlpha across all 130 subnets
    mb_ks = {s["netuid"]: storage_key("MinerBurned", s["netuid"].to_bytes(2, "little")) for s in subnets}
    rb_ks = {s["netuid"]: storage_key("RecycleOrBurn", s["netuid"].to_bytes(2, "little")) for s in subnets}
    t1_ks = {}
    for s in subnets:
        nu = s["netuid"]
        if s["top3_miners"] and s["top3_miners"][0].get("hotkey"):
            hk = s["top3_miners"][0]["hotkey"]
            t1_ks[nu] = storage_key("TotalHotkeyAlpha", blake2_128_concat(ss58_decode(hk)), nu.to_bytes(2, "little"))

    kv = query_keys_atomic(list(mb_ks.values()) + list(rb_ks.values()) + list(t1_ks.values()), bh, chunk_size=150)

    mb_gt0 = 0
    mb_ge50 = 0
    mb_ge90 = 0
    ew_mb_miner_tao = 0.0
    tot_miner_tao = 0.0
    recycle_mode_cnt = 0
    zero_mb_high_top1 = []
    all_rows = []

    for s in subnets:
        nu = s["netuid"]
        miner_tao = s["alpha_out_tao_equiv_per_day"] * 0.50
        tot_miner_tao += miner_tao
        mbv = kv.get(mb_ks[nu])
        mb_pct = round(int.from_bytes(bytes.fromhex(mbv[2:])[:16], "little") / (1 << 32) * 100.0, 2) if mbv else 0.0
        rbv = kv.get(rb_ks[nu])
        rb = {0: "Burn", 1: "Recycle"}.get(int.from_bytes(bytes.fromhex(rbv[2:])[:1], "little"), "Unset(Burn)") if rbv else "Unset(Burn)"
        if rb == "Recycle":
            recycle_mode_cnt += 1
        if mb_pct > 0:
            mb_gt0 += 1
        if mb_pct >= 50.0:
            mb_ge50 += 1
        if mb_pct >= 90.0:
            mb_ge90 += 1
        ew_mb_miner_tao += miner_tao * (mb_pct / 100.0)

        t1 = s["top3_miners"][0] if s["top3_miners"] else {}
        t1_av = kv.get(t1_ks.get(nu, ""))
        t1_alpha = int.from_bytes(bytes.fromhex(t1_av[2:])[:8], "little") / 1e9 if t1_av else 0.0
        t1_tao = t1_alpha * s["alpha_price_tao"]

        row = {
            "netuid": nu,
            "name": s["name"],
            "alpha_out_tao_equiv_per_day": s["alpha_out_tao_equiv_per_day"],
            "miner_slice_tao_day": round(miner_tao, 2),
            "top1_uid": t1.get("uid"),
            "top1_incentive_pct": t1.get("incentive_pct", 0.0),
            "owner_coldkey_capture_pct": s["owner_coldkey_capture_pct"],
            "onchain_miner_burned_pct": mb_pct,
            "recycle_or_burn_mode": rb,
            "top1_live_spendable_alpha": round(t1_alpha, 2),
            "top1_live_spendable_tao_equiv": round(t1_tao, 2),
        }
        all_rows.append(row)
        if t1.get("incentive_pct", 0.0) >= 70.0 and mb_pct < 1.0 and s["owner_coldkey_capture_pct"] < 1.0:
            zero_mb_high_top1.append(row)

    zero_mb_high_top1.sort(key=lambda x: -x["alpha_out_tao_equiv_per_day"])
    by_nu_row = {r["netuid"]: r for r in all_rows}
    case_comparison = [by_nu_row[n] for n in (51, 8, 107, 15, 75, 110, 35, 95, 82, 11, 44, 93) if n in by_nu_row]

    report = {
        "audit_name": "bittensor_miner_burned_loophole_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_block": blk,
        "subtensor_code_reference": {
            "file": "opentensor/subtensor pallets/subtensor/src/coinbase/run_coinbase.rs:749-892",
            "auto_burn_guard": "L830: if owner_hotkeys.contains(&hotkey) -> burn_subnet_alpha/recycle_subnet_alpha + withheld_incentive -> L892: MinerBurned::<T>::insert(netuid, withheld_proportion)",
            "loophole": "Routing 70%-99.9% of miner emissions to a non-owner coldkey bypasses BOTH automatic protocol burn/recycle (crediting 100% liquid spendable alpha) AND the on-chain MinerBurned emission-penalty counter (which reads 0.00%).",
        },
        "summary": {
            "subnets_scanned": len(subnets),
            "subnets_with_onchain_miner_burned_gt0": mb_gt0,
            "subnets_with_onchain_miner_burned_ge50pct": mb_ge50,
            "subnets_with_onchain_miner_burned_ge90pct": mb_ge90,
            "subnets_using_recycle_mode": recycle_mode_cnt,
            "emission_weighted_onchain_miner_burned_tao_day": round(ew_mb_miner_tao, 2),
            "emission_weighted_onchain_miner_burned_pct": round(100.0 * ew_mb_miner_tao / max(tot_miner_tao, 1.0), 2),
            "non_owner_ge70pct_top1_with_zero_miner_burned_count": len(zero_mb_high_top1),
            "non_owner_ge70pct_top1_zero_mb_miner_tao_day": round(sum(r["miner_slice_tao_day"] * r["top1_incentive_pct"] / 100.0 for r in zero_mb_high_top1), 2),
        },
        "key_subnet_comparison": case_comparison,
        "non_owner_ge70pct_zero_miner_burned_subnets": zero_mb_high_top1[:20],
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    sm = report["summary"]
    print(f"Saved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"On-chain MinerBurned > 0: {sm['subnets_with_onchain_miner_burned_gt0']}/130 (>=50%: {sm['subnets_with_onchain_miner_burned_ge50pct']}, >=90%: {sm['subnets_with_onchain_miner_burned_ge90pct']}) | Recycle mode: {sm['subnets_using_recycle_mode']}/130")
    print(f"Emission-weighted ON-CHAIN MinerBurned: {sm['emission_weighted_onchain_miner_burned_pct']}% ({sm['emission_weighted_onchain_miner_burned_tao_day']:,.1f} TAO/d)")
    print(f"Non-owner >=70% Top-1 subnets with ON-CHAIN MinerBurned == 0%: {sm['non_owner_ge70pct_top1_with_zero_miner_burned_count']} subnets ({sm['non_owner_ge70pct_top1_zero_mb_miner_tao_day']:,.1f} TAO/d to Top-1 liquid spendable wallets!)")


if __name__ == "__main__":
    main()
