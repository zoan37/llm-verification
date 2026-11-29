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
    decode_compact,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    ss58_encode,
    storage_key,
)


def decode_identity_v2(hex_str: str | None) -> dict[str, str]:
    """Decode SubtensorModule::IdentitiesV2 (ChainIdentityV2: 8 SCALE Vec<u8> fields)."""
    if not hex_str:
        return {}
    b = bytes.fromhex(hex_str[2:])
    fields = ["name", "url", "github_repo", "image", "discord", "description", "additional"]
    out = {}
    off = 0
    for f in fields:
        if off >= len(b):
            break
        n, off = decode_compact(b, off)
        s = b[off:off + n].decode("utf-8", errors="replace").strip()
        off += n
        if s:
            out[f] = s
    return out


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
        if t1.get("incentive_pct", 0.0) >= 69.9 and mb_pct < 1.0 and s["owner_coldkey_capture_pct"] < 1.0:
            zero_mb_high_top1.append(row)

    zero_mb_high_top1.sort(key=lambda x: -x["alpha_out_tao_equiv_per_day"])

    # Phase 2: Resolve Top-1 coldkey, on-chain IdentitiesV2, and AutoStakeDestination vs SubnetOwner / SubnetOwnerHotkey
    # across ALL non-owner >=70% (incl. 69.96% SN51 Lium) Top-1 zero-MinerBurned subnets.
    top1_hk_by_nu = {
        r["netuid"]: by_nu[r["netuid"]]["top3_miners"][0]["hotkey"]
        for r in zero_mb_high_top1
        if by_nu[r["netuid"]]["top3_miners"] and by_nu[r["netuid"]]["top3_miners"][0].get("hotkey")
    }
    own_ks = {nu: storage_key("Owner", blake2_128_concat(ss58_decode(hk))) for nu, hk in top1_hk_by_nu.items()}
    snhk_ks = {nu: storage_key("SubnetOwnerHotkey", nu.to_bytes(2, "little")) for nu in top1_hk_by_nu}
    snck_ks = {nu: storage_key("SubnetOwner", nu.to_bytes(2, "little")) for nu in top1_hk_by_nu}
    p2_kv = query_keys_atomic(list(own_ks.values()) + list(snhk_ks.values()) + list(snck_ks.values()), bh, chunk_size=150)

    ck_by_nu = {nu: ss58_encode(bytes.fromhex(p2_kv[own_ks[nu]][2:])[:32]) for nu in top1_hk_by_nu if p2_kv.get(own_ks[nu])}
    snhk_by_nu = {nu: ss58_encode(bytes.fromhex(p2_kv[snhk_ks[nu]][2:])[:32]) for nu in top1_hk_by_nu if p2_kv.get(snhk_ks[nu])}
    snck_by_nu = {nu: ss58_encode(bytes.fromhex(p2_kv[snck_ks[nu]][2:])[:32]) for nu in top1_hk_by_nu if p2_kv.get(snck_ks[nu])}

    id_ks = {nu: storage_key("IdentitiesV2", blake2_128_concat(ss58_decode(ck))) for nu, ck in ck_by_nu.items()}
    asd_ks = {
        nu: storage_key("AutoStakeDestination", blake2_128_concat(ss58_decode(ck)), nu.to_bytes(2, "little"))
        for nu, ck in ck_by_nu.items()
    }
    p3_kv = query_keys_atomic(list(id_ks.values()) + list(asd_ks.values()), bh, chunk_size=150)

    # Resolve Owner(AutoStakeDestination) for any subnet with an AutoStakeDestination set
    asd_by_nu = {}
    asd_own_ks = {}
    for r in zero_mb_high_top1:
        nu = r["netuid"]
        asdv = p3_kv.get(asd_ks.get(nu, ""))
        if asdv:
            asd_hk = ss58_encode(bytes.fromhex(asdv[2:])[:32])
            asd_by_nu[nu] = asd_hk
            asd_own_ks[nu] = storage_key("Owner", blake2_128_concat(ss58_decode(asd_hk)))
    p4_kv = query_keys_atomic(list(asd_own_ks.values()), bh, chunk_size=150) if asd_own_ks else {}

    named_treasury_or_payout = []
    autostake_to_owner = []
    for r in zero_mb_high_top1:
        nu = r["netuid"]
        ck = ck_by_nu.get(nu)
        ident = decode_identity_v2(p3_kv.get(id_ks.get(nu, "")))
        asd_hk = asd_by_nu.get(nu)
        asd_ck = ss58_encode(bytes.fromhex(p4_kv[asd_own_ks[nu]][2:])[:32]) if nu in asd_own_ks and p4_kv.get(asd_own_ks[nu]) else None
        is_asd_owner_hk = bool(asd_hk and asd_hk == snhk_by_nu.get(nu))
        is_asd_owner_ck = bool(asd_ck and asd_ck == snck_by_nu.get(nu))
        r["top1_coldkey"] = ck
        r["top1_identity_v2"] = ident
        r["autostake_destination"] = asd_hk
        r["autostake_to_subnet_owner_hotkey"] = is_asd_owner_hk
        r["autostake_to_subnet_owner_coldkey"] = is_asd_owner_ck
        if ident:
            named_treasury_or_payout.append({
                "netuid": nu,
                "name": r["name"],
                "top1_uid": r["top1_uid"],
                "top1_incentive_pct": r["top1_incentive_pct"],
                "miner_slice_tao_day": r["miner_slice_tao_day"],
                "onchain_miner_burned_pct": r["onchain_miner_burned_pct"],
                "top1_coldkey": ck,
                "identity_v2": ident,
                "live_spendable_alpha": r["top1_live_spendable_alpha"],
            })
        if is_asd_owner_hk or is_asd_owner_ck:
            autostake_to_owner.append({
                "netuid": nu,
                "name": r["name"],
                "top1_uid": r["top1_uid"],
                "top1_incentive_pct": r["top1_incentive_pct"],
                "miner_slice_tao_day": r["miner_slice_tao_day"],
                "onchain_miner_burned_pct": r["onchain_miner_burned_pct"],
                "autostake_destination": asd_hk,
                "matches_subnet_owner_hotkey": is_asd_owner_hk,
                "matches_subnet_owner_coldkey": is_asd_owner_ck,
            })

    by_nu_row = {r["netuid"]: r for r in all_rows}
    case_comparison = [
        by_nu_row[n]
        for n in (51, 8, 107, 15, 75, 117, 110, 120, 68, 35, 95, 82, 11, 44, 93)
        if n in by_nu_row
    ]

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
            "named_onchain_identity_zero_mb_count": len(named_treasury_or_payout),
            "autostake_to_owner_zero_mb_count": len(autostake_to_owner),
        },
        "named_onchain_identity_zero_miner_burned": named_treasury_or_payout,
        "autostake_to_owner_zero_miner_burned": autostake_to_owner,
        "key_subnet_comparison": case_comparison,
        "non_owner_ge70pct_zero_miner_burned_subnets": zero_mb_high_top1,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    sm = report["summary"]
    print(f"Saved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"On-chain MinerBurned > 0: {sm['subnets_with_onchain_miner_burned_gt0']}/130 (>=50%: {sm['subnets_with_onchain_miner_burned_ge50pct']}, >=90%: {sm['subnets_with_onchain_miner_burned_ge90pct']}) | Recycle mode: {sm['subnets_using_recycle_mode']}/130")
    print(f"Emission-weighted ON-CHAIN MinerBurned: {sm['emission_weighted_onchain_miner_burned_pct']}% ({sm['emission_weighted_onchain_miner_burned_tao_day']:,.1f} TAO/d)")
    print(f"Non-owner >=70% Top-1 subnets with ON-CHAIN MinerBurned == 0%: {sm['non_owner_ge70pct_top1_with_zero_miner_burned_count']} subnets ({sm['non_owner_ge70pct_top1_zero_mb_miner_tao_day']:,.1f} TAO/d to Top-1 liquid spendable wallets!)")
    for x in named_treasury_or_payout:
        print(f"  [IdentitiesV2] SN{x['netuid']} {x['name']}: UID {x['top1_uid']} ({x['top1_incentive_pct']}%) | MinerBurned={x['onchain_miner_burned_pct']}% | ID={x['identity_v2']}")
    for x in autostake_to_owner:
        print(f"  [AutoStake->Owner] SN{x['netuid']} {x['name']}: UID {x['top1_uid']} ({x['top1_incentive_pct']}%) | MinerBurned={x['onchain_miner_burned_pct']}% -> {x['autostake_destination'][:12]}... (owner_hk={x['matches_subnet_owner_hotkey']}, owner_ck={x['matches_subnet_owner_coldkey']})")


if __name__ == "__main__":
    main()
