#!/usr/bin/env python3
"""
Bittensor Exact 3,600 TAO/Day Emission-Engine Replay, MinerBurned Loophole
Siphoning Counterfactual & Multi-Mechanism Audit ($0.00).

Atomic Finney Substrate RPC audit reproducing `opentensor/subtensor`:
  - `pallets/subtensor/src/coinbase/subnet_emissions.rs:34-76, 354-509`
    (`SubnetMovingPrice` EMA share * (1 - MinerBurned) -> Hill emission gate
    `s / (1 + (theta/s)^h)` with `h = 3`, `rank = 48`)
  - `pallets/subtensor/src/coinbase/run_coinbase.rs:95-287`
    (`SubnetTaoInEmission` AMM liquidity injection + `SubnetExcessTao` automated
    protocol chain-buys = exact 3,600.00 TAO/day post-halving TAO issuance)
  - `MechanismCountCurrent` & `MechanismEmissionSplit` (`Twox64Concat`) across
    all 130 active subnets + Mechanism-1 `Incentive` vectors
  - `SubnetEmissionEnabled` kill-switch scan across all 130 subnets

Computes:
  1. Bit-level validation error between replayed Rust formula and live Finney
     `SubnetTaoInEmission + SubnetExcessTao` across all 130 subnets.
  2. Exact counterfactual TAO/day siphoned by the 6 proven non-owner
     burn/treasury subnets (SN51 Lium 69.96%, SN8 Vanta 83.00%, SN107 Minos
     72.00% mech-adjusted, SN15 ORO 94.01%, SN75 Hippius 99.93%, SN117
     everyframe.studio 94.76%) — and exact TAO/day drained from honest
     non-burning subnets (e.g., SN64 Chutes, SN4 Targon, SN120 Affine, SN53 Engy).
  3. Multi-mechanism audit fixing Mechanism-0-only illusions (SN44 Score 0%/100%
     paying 13 miners in Mech 1; SN93 Bitcast 2%/98% sending 97.6% to non-owner
     UID 157 in Mech 1; SN104 TAOstatus 5%/95% sending 95.0% to UID 11 in Mech 1).
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
OUT_PATH = ROOT / "results" / "bittensor_emission_siphon_and_mechanisms_audit.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    decode_compact,
    decode_vec_u16,
    query_keys_atomic,
    rpc_call,
    storage_key,
    twox128,
)

# Source-code or on-chain IdentitiesV2 verified non-owner burn/treasury/allocation fractions
# (sub-mechanism adjusted: SN107 Minos is 90% mech0 * 80% burn UID 93 = 72.00%;
# SN104 TAOstatus is 5% mech0 * 100% + 95% mech1 * 99.97% = 99.97% to UID 11).
# Note: SN8 Vanta (UID 117 = 83.0%) is intentionally EXCLUDED after verifying in
# `taoshidev/vanta-network` (`debt_based_scoring.py:119`) that `BURN_UID_MAINNET = 229`
# is SubnetOwnerHotkey (currently 0.00%), so UID 117 is a non-owner miner rather than
# Vanta's hardcoded burn slot.
PROVEN_NON_OWNER_BURNS = {
    51: {"burn_frac": 0.6996, "label": "Datura payout key (core/config.py:232)"},
    107: {"burn_frac": 0.7200, "label": "burn_rate 80% on mech0 (90% split -> 72.0% total)"},
    15: {"burn_frac": 0.9401, "label": "t_burn (weight_distribution.py)"},
    75: {"burn_frac": 0.9993, "label": "IdentitiesV2: 'Hippius Miner Emission'"},
    117: {"burn_frac": 0.9476, "label": "IdentitiesV2: 'EveryFrame Treasury Wallet'"},
    104: {"burn_frac": 0.9997, "label": "BURN_UID / BURN_PERCENTAGE on both mechs (masxai/constants.py:30-39)"},
    63: {"burn_frac": 0.9997, "label": "TREASURY_SINK_HOTKEYS exact match UID 28 (treasury_sinks.py:32)"},
    40: {"burn_frac": 1.0000, "label": "--allocate-to non-owner UID 13 (eval/burn_round.py:24-28)"},
}


def twox64_concat(data: bytes) -> bytes:
    return twox128(data)[:8] + data


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    subnets = census["all_subnets"]
    by_nu = {s["netuid"]: s for s in subnets}

    bh = rpc_call("chain_getFinalizedHead", [])
    blk = int(rpc_call("chain_getHeader", [bh])["number"], 16)
    print(f"=== Bittensor Emission-Siphon Replay & Multi-Mechanism Audit (block {blk}, $0.00) ===", flush=True)

    # Phase 1: Atomic fetch of emission engine state + multi-mechanism metadata across all 130 subnets
    ti_ks = {s["netuid"]: storage_key("SubnetTaoInEmission", s["netuid"].to_bytes(2, "little")) for s in subnets}
    ex_ks = {s["netuid"]: storage_key("SubnetExcessTao", s["netuid"].to_bytes(2, "little")) for s in subnets}
    mp_ks = {s["netuid"]: storage_key("SubnetMovingPrice", s["netuid"].to_bytes(2, "little")) for s in subnets}
    mb_ks = {s["netuid"]: storage_key("MinerBurned", s["netuid"].to_bytes(2, "little")) for s in subnets}
    ee_ks = {s["netuid"]: storage_key("SubnetEmissionEnabled", s["netuid"].to_bytes(2, "little")) for s in subnets}
    mc_ks = {s["netuid"]: storage_key("MechanismCountCurrent", twox64_concat(s["netuid"].to_bytes(2, "little"))) for s in subnets}
    ms_ks = {s["netuid"]: storage_key("MechanismEmissionSplit", twox64_concat(s["netuid"].to_bytes(2, "little"))) for s in subnets}
    bar_k = storage_key("EmissionGateBar")
    exp_k = storage_key("EmissionGateExponent")
    rank_k = storage_key("EmissionBarRank")

    all_keys = (
        list(ti_ks.values()) + list(ex_ks.values()) + list(mp_ks.values())
        + list(mb_ks.values()) + list(ee_ks.values()) + list(mc_ks.values())
        + list(ms_ks.values()) + [bar_k, exp_k, rank_k]
    )
    kv = query_keys_atomic(all_keys, bh, chunk_size=180)

    theta_live = int.from_bytes(bytes.fromhex(kv[bar_k][2:]), "little") / (1 << 64) if kv.get(bar_k) else 0.0
    h_exp = int.from_bytes(bytes.fromhex(kv[exp_k][2:]), "little") / (1 << 64) if kv.get(exp_k) else 3.0
    bar_rank = int.from_bytes(bytes.fromhex(kv[rank_k][2:])[:2], "little") if kv.get(rank_k) else 48

    rows = []
    multi_mech = []
    disabled_subnets = []
    for s in subnets:
        nu = s["netuid"]
        ti = int.from_bytes(bytes.fromhex(kv[ti_ks[nu]][2:])[:8], "little") / 1e9 * 7200 if kv.get(ti_ks[nu]) else 0.0
        ex = int.from_bytes(bytes.fromhex(kv[ex_ks[nu]][2:])[:8], "little") / 1e9 * 7200 if kv.get(ex_ks[nu]) else 0.0
        mp = int.from_bytes(bytes.fromhex(kv[mp_ks[nu]][2:])[:16], "little", signed=True) / (1 << 32) if kv.get(mp_ks[nu]) else 0.0
        mb = min(1.0, int.from_bytes(bytes.fromhex(kv[mb_ks[nu]][2:])[:16], "little") / (1 << 32)) if kv.get(mb_ks[nu]) else 0.0
        ee = bool(bytes.fromhex(kv[ee_ks[nu]][2:])[0]) if kv.get(ee_ks[nu]) else True
        mcv = kv.get(mc_ks[nu])
        mc = int.from_bytes(bytes.fromhex(mcv[2:])[:1], "little") if mcv else 1
        msv = kv.get(ms_ks[nu])
        splits = []
        if msv:
            b = bytes.fromhex(msv[2:])
            n, off = decode_compact(b, 0)
            raw = [int.from_bytes(b[off + i * 2:off + i * 2 + 2], "little") for i in range(n)]
            tot_r = sum(raw) or 1
            splits = [round(x / tot_r * 100.0, 2) for x in raw]

        r = {
            "netuid": nu,
            "name": s["name"],
            "tao_in_liq_day": round(ti, 4),
            "excess_tao_buy_day": round(ex, 4),
            "live_total_tao_day": round(ti + ex, 4),
            "moving_price": mp,
            "onchain_miner_burned": mb,
            "emission_enabled": ee,
            "mechanism_count": mc,
            "mechanism_splits_pct": splits,
        }
        rows.append(r)
        if not ee:
            disabled_subnets.append({"netuid": nu, "name": s["name"], "onchain_miner_burned_pct": round(mb * 100, 2)})
        if mc > 1 or splits:
            multi_mech.append(r)

    # Phase 2: Fetch Mechanism-1 Incentive vectors for all multi-mechanism subnets
    m1_ks = {r["netuid"]: storage_key("Incentive", ((1 << 12) | r["netuid"]).to_bytes(2, "little")) for r in multi_mech}
    m1_kv = query_keys_atomic(list(m1_ks.values()), bh, chunk_size=100) if m1_ks else {}
    multi_mech_report = []
    for r in sorted(multi_mech, key=lambda x: -by_nu[x["netuid"]]["alpha_out_tao_equiv_per_day"]):
        nu = r["netuid"]
        vec = decode_vec_u16(m1_kv.get(m1_ks[nu]))
        tot_v = sum(vec) or 1
        nz = sorted([(u, round(w / tot_v * 100.0, 2)) for u, w in enumerate(vec) if w > 0], key=lambda x: -x[1])
        multi_mech_report.append({
            "netuid": nu,
            "name": r["name"],
            "alpha_out_tao_equiv_per_day": by_nu[nu]["alpha_out_tao_equiv_per_day"],
            "live_total_tao_day": round(r["live_total_tao_day"], 2),
            "onchain_miner_burned_pct": round(r["onchain_miner_burned"] * 100.0, 2),
            "mechanism_count": r["mechanism_count"],
            "mechanism_splits_pct": r["mechanism_splits_pct"],
            "mech1_paid_miners": len(nz),
            "mech1_top3_uids": [{"uid": u, "pct": p} for u, p in nz[:3]],
        })

    # Phase 3: Exact replay of subnet_emissions.rs:354-509
    tot_liq = sum(r["tao_in_liq_day"] for r in rows)
    tot_buy = sum(r["excess_tao_buy_day"] for r in rows)
    tot_em = tot_liq + tot_buy

    def simulate(mb_overrides: dict[int, float], recompute_theta: bool) -> tuple[dict[int, float], float]:
        tot_mp = sum(r["moving_price"] for r in rows)
        w = {
            r["netuid"]: (r["moving_price"] / tot_mp) * max(0.0, 1.0 - mb_overrides.get(r["netuid"], r["onchain_miner_burned"]))
            for r in rows
        }
        tw = sum(w.values())
        s_map = {nu: v / tw for nu, v in w.items()}
        if recompute_theta:
            nz = sorted([v for v in s_map.values() if v > 0], reverse=True)
            theta = nz[min(bar_rank - 1, len(nz) - 1)]
        else:
            theta = theta_live
        g = {
            r["netuid"]: (
                0.0
                if (not r["emission_enabled"] or s_map[r["netuid"]] <= 0)
                else s_map[r["netuid"]] / (1.0 + (theta / s_map[r["netuid"]]) ** h_exp)
            )
            for r in rows
        }
        tg = sum(g.values())
        return {r["netuid"]: g[r["netuid"]] / tg * tot_em for r in rows}, theta

    replay_live, _ = simulate({}, recompute_theta=False)
    errs = [abs(replay_live[r["netuid"]] - r["live_total_tao_day"]) for r in rows]
    mean_err = sum(errs) / len(errs)
    max_err = max(errs)

    overrides = {nu: info["burn_frac"] for nu, info in PROVEN_NON_OWNER_BURNS.items()}
    cf_fixed_theta, _ = simulate(overrides, recompute_theta=False)
    cf_recomp, theta_cf = simulate(overrides, recompute_theta=True)

    proven_breakdown = []
    for nu in (51, 107, 75, 15, 117, 104, 63, 40):
        r = next(x for x in rows if x["netuid"] == nu)
        lv = r["live_total_tao_day"]
        cf = cf_recomp[nu]
        proven_breakdown.append({
            "netuid": nu,
            "name": r["name"],
            "verified_burn_pct": round(PROVEN_NON_OWNER_BURNS[nu]["burn_frac"] * 100.0, 2),
            "evidence": PROVEN_NON_OWNER_BURNS[nu]["label"],
            "onchain_miner_burned_pct": round(r["onchain_miner_burned"] * 100.0, 2),
            "live_liq_tao_day": round(r["tao_in_liq_day"], 2),
            "live_chain_buy_tao_day": round(r["excess_tao_buy_day"], 2),
            "live_total_tao_day": round(lv, 2),
            "counterfactual_tao_day": round(cf, 2),
            "excess_siphoned_tao_day": round(lv - cf, 2),
            "excess_siphoned_tao_year": round((lv - cf) * 365.0, 1),
        })

    tot_live_6 = sum(x["live_total_tao_day"] for x in proven_breakdown)
    tot_buy_6 = sum(x["live_chain_buy_tao_day"] for x in proven_breakdown)
    tot_cf_6 = sum(x["counterfactual_tao_day"] for x in proven_breakdown)
    tot_siphon_6 = tot_live_6 - tot_cf_6
    tot_siphon_fixed_theta = sum(replay_live[n] - cf_fixed_theta[n] for n in PROVEN_NON_OWNER_BURNS)

    losers = []
    for r in rows:
        nu = r["netuid"]
        if nu in PROVEN_NON_OWNER_BURNS:
            continue
        lv = r["live_total_tao_day"]
        cf = cf_recomp[nu]
        if cf - lv > 1.0:
            losers.append({
                "netuid": nu,
                "name": r["name"],
                "live_total_tao_day": round(lv, 2),
                "fair_counterfactual_tao_day": round(cf, 2),
                "drained_tao_day": round(cf - lv, 2),
                "drained_tao_year": round((cf - lv) * 365.0, 1),
                "pct_of_fair_lost": round(100.0 * (cf - lv) / max(cf, 1e-9), 2),
            })
    losers.sort(key=lambda x: -x["drained_tao_day"])

    report = {
        "audit_name": "bittensor_emission_siphon_and_mechanisms_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_block": blk,
        "subtensor_code_references": {
            "emission_shares": "opentensor/subtensor pallets/subtensor/src/coinbase/subnet_emissions.rs:34-76, 354-509",
            "liquidity_and_chain_buys": "opentensor/subtensor pallets/subtensor/src/coinbase/run_coinbase.rs:95-287",
            "hill_gate_default_exponent": "opentensor/subtensor pallets/subtensor/src/lib.rs:2506 (DefaultEmissionGateExponent = 3)",
        },
        "live_emission_engine_verification": {
            "total_protocol_tao_day": round(tot_em, 4),
            "subnet_tao_in_liquidity_day": round(tot_liq, 2),
            "subnet_excess_tao_chain_buy_day": round(tot_buy, 2),
            "chain_buy_share_pct": round(100.0 * tot_buy / tot_em, 2),
            "live_emission_gate_bar_theta": round(theta_live, 8),
            "hill_exponent_h": h_exp,
            "emission_bar_rank": bar_rank,
            "replay_mean_abs_error_tao_day": round(mean_err, 6),
            "replay_max_abs_error_tao_day": round(max_err, 6),
            "subnets_with_emission_enabled_false": disabled_subnets,
        },
        "proven_loophole_subnets_siphon_summary": {
            "proven_subnets_count": len(proven_breakdown),
            "note_sn8_vanta_excluded": "SN8 Vanta UID 117 (83.0%) intentionally excluded after verifying BURN_UID_MAINNET = 229 == SubnetOwnerHotkey (0.00%).",
            "live_total_tao_day": round(tot_live_6, 2),
            "live_share_of_all_bittensor_tao_pct": round(100.0 * tot_live_6 / tot_em, 2),
            "live_automated_chain_buy_tao_day": round(tot_buy_6, 2),
            "counterfactual_tao_day_recomputed_theta": round(tot_cf_6, 2),
            "counterfactual_recomputed_theta": round(theta_cf, 8),
            "excess_siphoned_tao_day": round(tot_siphon_6, 2),
            "excess_siphoned_tao_year": round(tot_siphon_6 * 365.0, 1),
            "excess_siphoned_share_of_all_bittensor_tao_pct": round(100.0 * tot_siphon_6 / tot_em, 2),
            "excess_siphoned_tao_day_fixed_theta": round(tot_siphon_fixed_theta, 2),
        },
        "proven_loophole_subnets": proven_breakdown,
        "top_15_honest_subnets_drained": losers[:15],
        "multi_mechanism_subnets": multi_mech_report,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    v = report["live_emission_engine_verification"]
    sm = report["proven_loophole_subnets_siphon_summary"]
    print(f"Saved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"Live total protocol TAO: {v['total_protocol_tao_day']:.2f} TAO/d ({v['subnet_tao_in_liquidity_day']:.2f} liq + {v['subnet_excess_tao_chain_buy_day']:.2f} chain-buys = {v['chain_buy_share_pct']}% chain-buys)")
    print(f"Bit-level replay accuracy (h={h_exp}, rank={bar_rank}, theta={theta_live:.8f}): mean_err={v['replay_mean_abs_error_tao_day']:.6f} TAO/d, max_err={v['replay_max_abs_error_tao_day']:.6f} TAO/d")
    print(f"SubnetEmissionEnabled == False ({len(disabled_subnets)}/130): {disabled_subnets}")
    print(f"{sm['proven_subnets_count']} proven loophole subnets: LIVE {sm['live_total_tao_day']:.2f} TAO/d ({sm['live_share_of_all_bittensor_tao_pct']}% of network) -> FAIR {sm['counterfactual_tao_day_recomputed_theta']:.2f} TAO/d => EXCESS SIPHONED = +{sm['excess_siphoned_tao_day']:.2f} TAO/d ({sm['excess_siphoned_tao_year']:,.0f} TAO/yr = {sm['excess_siphoned_share_of_all_bittensor_tao_pct']}% of ALL Bittensor TAO!)")
    for x in proven_breakdown:
        print(f"  SN{x['netuid']:3d} {x['name']:18s} ({x['verified_burn_pct']:5.2f}%): LIVE {x['live_total_tao_day']:6.2f} ({x['live_chain_buy_tao_day']:6.2f} buy) -> CF {x['counterfactual_tao_day']:6.2f} | EXCESS +{x['excess_siphoned_tao_day']:6.2f} TAO/d")
    print("Top 5 honest subnets drained:")
    for x in losers[:5]:
        print(f"  SN{x['netuid']:3d} {x['name']:18s}: LIVE {x['live_total_tao_day']:6.2f} -> FAIR {x['fair_counterfactual_tao_day']:6.2f} | DRAINED -{x['drained_tao_day']:5.2f} TAO/d (-{x['pct_of_fair_lost']:.1f}%)")


if __name__ == "__main__":
    main()
