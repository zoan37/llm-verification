#!/usr/bin/env python3
"""
Bittensor Top-10 Root (SN0) Validator ChildKeys Outsourcing, Verified Hidden-Burn
Accounting & SubnetMovingPrice Divergence Audit ($0.00).

Atomic Finney Substrate RPC audit quantifying:
  1. ChildKeys delegation across all 130 subnets for the Top-10 Root (SN0)
     validators (controlling 79.4% = 4.42M TAO of all Root stake):
       - How many of the 130 subnets each Root whale delegates >=90% outbound
       - How many go directly to SubnetOwnerHotkey vs #1 tao.bot
  2. Verified Miner-Slice Burn/Payout-Key Accounting combining:
       - On-chain SubnetOwnerHotkey / Owner-coldkey miner capture across all 130 subnets
       - Source-code-verified non-owner burn/payout UIDs in #1 SN51 Lium (70% UID 47),
         #5 SN8 Vanta (83% UID 117), SN107 Minos (80% UID 93), and SN15 ORO (94% UID 73)
  3. On-chain SubnetMovingPrice (I96F32 EMA) vs live AMM spot alpha price across all subnets.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
ROOT_PATH = ROOT / "results" / "bittensor_root_sn0_and_taoflow_audit.json"
OUT_PATH = ROOT / "results" / "bittensor_root_childkeys_and_hidden_burns_audit.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    decode_compact,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    ss58_encode,
    storage_key,
)


def decode_childkeys(hex_str: str | None) -> list[tuple[float, str]]:
    if not hex_str:
        return []
    b = bytes.fromhex(hex_str[2:])
    n, off = decode_compact(b, 0)
    out = []
    for _ in range(n):
        prop = int.from_bytes(b[off:off + 8], "little")
        off += 8
        hk = ss58_encode(b[off:off + 32])
        off += 32
        out.append((round(prop / ((1 << 64) - 1) * 100.0, 2), hk))
    return out


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    root_d = json.loads(ROOT_PATH.read_text())
    subnets = census["all_subnets"]
    by_nu = {s["netuid"]: s for s in subnets}
    top10_root = root_d["root_sn0_oligarchy"]["top_15_root_validators"][:10]
    taobot_hk = top10_root[0]["hotkey"]

    bh = rpc_call("chain_getFinalizedHead", [])
    blk = int(rpc_call("chain_getHeader", [bh])["number"], 16)
    print(f"=== Bittensor Top-10 Root ChildKeys, Hidden Burns & MovingPrice Audit (block {blk}, $0.00) ===", flush=True)

    # Phase 1: ChildKeys for Top-10 Root SN0 validators across all 130 subnets + SubnetMovingPrice
    ck_keys = {}
    for rv in top10_root:
        hk = rv["hotkey"]
        b2 = blake2_128_concat(ss58_decode(hk))
        for s in subnets:
            nu = s["netuid"]
            ck_keys[(hk, nu)] = storage_key("ChildKeys", b2, nu.to_bytes(2, "little"))

    mp_keys = {s["netuid"]: storage_key("SubnetMovingPrice", s["netuid"].to_bytes(2, "little")) for s in subnets}
    kv = query_keys_atomic(list(ck_keys.values()) + list(mp_keys.values()), bh, chunk_size=180)

    root_outsourcing = []
    full_130_outsourcers_tao = 0.0
    full_130_outsourcers_cnt = 0
    for rv in top10_root:
        hk = rv["hotkey"]
        any_d, ge50, ge90, to_own, to_tb = 0, 0, 0, 0, 0
        for s in subnets:
            nu = s["netuid"]
            ch = decode_childkeys(kv.get(ck_keys[(hk, nu)]))
            if not ch:
                continue
            any_d += 1
            tot = sum(p for p, _ in ch)
            own_p = sum(p for p, chk in ch if chk == s["owner_hotkey"])
            tb_p = sum(p for p, chk in ch if chk == taobot_hk)
            if tot >= 50.0:
                ge50 += 1
            if tot >= 90.0:
                ge90 += 1
            if own_p >= 50.0:
                to_own += 1
            if tb_p >= 50.0:
                to_tb += 1
        if ge90 == len(subnets):
            full_130_outsourcers_cnt += 1
            full_130_outsourcers_tao += rv["root_stake_tao"]
        root_outsourcing.append({
            "rank": rv["rank"],
            "uid": rv["uid"],
            "delegate_name": rv["delegate_name"],
            "hotkey": hk,
            "root_stake_tao": rv["root_stake_tao"],
            "root_stake_share_pct": rv["root_stake_share_pct"],
            "delegate_take_pct": rv["delegate_take_pct"],
            "subnets_delegating_any": any_d,
            "subnets_delegating_ge50pct": ge50,
            "subnets_delegating_ge90pct": ge90,
            "subnets_direct_to_owner_ge50pct": to_own,
            "subnets_direct_to_taobot_ge50pct": to_tb,
        })

    # Phase 2: Verified Hidden Non-Owner Burn/Payout Accounting (Miner 41% slice = alpha_out * 0.50)
    tot_miner_tao_day = sum(s["alpha_out_tao_equiv_per_day"] * 0.50 for s in subnets)
    direct_owner_miner_tao_day = sum(
        s["alpha_out_tao_equiv_per_day"] * 0.50 * (s["owner_coldkey_capture_pct"] / 100.0)
        for s in subnets
    )
    verified_hidden_specs = [
        (51, 47, "Datura-ai/lium-io core/config.py:232-236 (NEW_BURNERS=[47]*10 'Datura payout key')"),
        (8, 117, "taoshidev/vanta-network weight_calculator_manager.py:623-624 (_normalize_with_burn_address)"),
        (107, 93, "minos-protocol/minos_subnet rewards-eligibility-weight.md (burn_rate + dust_decay)"),
        (15, 73, "ORO-AI/oro subnet/validator/weight_distribution.py (t_burn + M..1 pruning dust)"),
    ]
    hidden_rows = []
    hidden_sum_tao = 0.0
    for nu, uid, ref in verified_hidden_specs:
        s = by_nu[nu]
        top1 = s["top3_miners"][0]
        assert top1["uid"] == uid
        miner_tao = s["alpha_out_tao_equiv_per_day"] * 0.50 * (top1["incentive_pct"] / 100.0)
        hidden_sum_tao += miner_tao
        hidden_rows.append({
            "netuid": nu,
            "name": s["name"],
            "burn_uid": uid,
            "incentive_pct": top1["incentive_pct"],
            "miner_slice_tao_day": round(miner_tao, 2),
            "code_reference": ref,
        })

    # Phase 3: SubnetMovingPrice vs Spot Price
    below_ema, above_ema = 0, 0
    mp_rows = []
    for s in subnets:
        nu = s["netuid"]
        v = kv.get(mp_keys[nu])
        if not v or s["alpha_price_tao"] <= 0:
            continue
        mp = int.from_bytes(bytes.fromhex(v[2:])[:16], "little", signed=True) / (1 << 32)
        if mp <= 0:
            continue
        spot = s["alpha_price_tao"]
        diff_pct = (spot - mp) / mp * 100.0
        if spot < mp:
            below_ema += 1
        else:
            above_ema += 1
        mp_rows.append({
            "netuid": nu,
            "name": s["name"],
            "spot_tao": round(spot, 6),
            "moving_ema_tao": round(mp, 6),
            "spot_vs_ema_pct": round(diff_pct, 2),
            "tao_pool": s["tao_pool"],
            "alpha_out_tao_equiv_per_day": s["alpha_out_tao_equiv_per_day"],
        })

    tot_root = root_d["root_sn0_oligarchy"]["total_root_sn0_stake_tao"]
    report = {
        "audit_name": "bittensor_root_childkeys_and_hidden_burns_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_block": blk,
        "top10_root_childkey_outsourcing": {
            "top10_root_stake_share_pct": root_d["root_sn0_oligarchy"]["concentration_pct"]["top10"],
            "validators_outsourcing_all_130_subnets_ge90pct_count": full_130_outsourcers_cnt,
            "validators_outsourcing_all_130_subnets_tao": round(full_130_outsourcers_tao, 2),
            "validators_outsourcing_all_130_subnets_pct_of_root": round(100.0 * full_130_outsourcers_tao / max(tot_root, 1.0), 2),
            "top10_detail": root_outsourcing,
        },
        "verified_miner_slice_burn_accounting": {
            "total_miner_slice_tao_day": round(tot_miner_tao_day, 2),
            "direct_owner_coldkey_miner_tao_day": round(direct_owner_miner_tao_day, 2),
            "direct_owner_coldkey_miner_pct": round(100.0 * direct_owner_miner_tao_day / max(tot_miner_tao_day, 1.0), 2),
            "four_verified_hidden_burn_subnets_tao_day": round(hidden_sum_tao, 2),
            "four_verified_hidden_burn_subnets_pct": round(100.0 * hidden_sum_tao / max(tot_miner_tao_day, 1.0), 2),
            "combined_verified_burn_and_owner_miner_tao_day": round(direct_owner_miner_tao_day + hidden_sum_tao, 2),
            "combined_verified_burn_and_owner_miner_pct": round(100.0 * (direct_owner_miner_tao_day + hidden_sum_tao) / max(tot_miner_tao_day, 1.0), 2),
            "verified_hidden_burn_subnets": hidden_rows,
        },
        "moving_price_divergence": {
            "subnets_checked": len(mp_rows),
            "trading_below_ema_count": below_ema,
            "trading_below_ema_pct": round(100.0 * below_ema / max(len(mp_rows), 1), 2),
            "trading_above_ema_count": above_ema,
            "biggest_discounts": sorted(mp_rows, key=lambda x: x["spot_vs_ema_pct"])[:8],
            "biggest_premiums": sorted(mp_rows, key=lambda x: -x["spot_vs_ema_pct"])[:8],
        },
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    ro = report["top10_root_childkey_outsourcing"]
    vb = report["verified_miner_slice_burn_accounting"]
    md = report["moving_price_divergence"]
    print(f"\nSaved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"Top-10 Root validators outsourcing ALL 130/130 subnets (>=90%): {ro['validators_outsourcing_all_130_subnets_ge90pct_count']}/10 holding {ro['validators_outsourcing_all_130_subnets_tao']:,.0f} TAO ({ro['validators_outsourcing_all_130_subnets_pct_of_root']}% of ALL Root SN0!)")
    for r in root_outsourcing:
        nm = r["delegate_name"] or f"UID{r['uid']}"
        print(f"  #{r['rank']:2d} {nm:20s} ({r['root_stake_share_pct']:5.2f}%, take={r['delegate_take_pct']:4.1f}%): >=90%={r['subnets_delegating_ge90pct']:3d}/130 | own={r['subnets_direct_to_owner_ge50pct']:2d} | taobot={r['subnets_direct_to_taobot_ge50pct']:2d}")
    print(f"Verified Miner Burn/Payout Total: {vb['combined_verified_burn_and_owner_miner_pct']}% ({vb['combined_verified_burn_and_owner_miner_tao_day']:,.1f}/{vb['total_miner_slice_tao_day']:,.1f} TAO/d) = {vb['direct_owner_coldkey_miner_pct']}% direct owner + {vb['four_verified_hidden_burn_subnets_pct']}% across 4 verified non-owner burn subnets!")
    print(f"MovingPrice: {md['trading_below_ema_count']}/{md['subnets_checked']} ({md['trading_below_ema_pct']}%) trading BELOW on-chain EMA!")


if __name__ == "__main__":
    main()
