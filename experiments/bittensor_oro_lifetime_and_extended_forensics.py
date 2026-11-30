#!/usr/bin/env python3
"""
Bittensor 100% Complete Lifetime Audit of SN15 ORO `t_burn` Coldkey (All Nonces
Since Birth 4.3 Days Ago) + Extended Loophole Wallet Forensics + OwnerCut
Auto-Lock & RootClaimType Audit ($0.00).

Uses recursive interval splitting on Finney Archive RPC (`archive.chain.opentensor.ai:443`)
to locate and decode EVERY SINGLE signed extrinsic ever sent by `#19 SN15 ORO`'s
94.0% `t_burn` coldkey (`5FpzwPir...`, born block 9,584,970, nonce 0..current),
summing:
  - Total `burn_alpha` / `recycle_alpha` calls & alpha destroyed (expected: 0!)
  - Total `remove_stake*` calls & alpha dumped into the SN15 AMM for TAO
  - Total `Balances::transfer*` TAO wired out (and how much goes to Bitget CEX
    pass-through wallet `5G4fHuPC...`)

Also decodes the latest signed extrinsics of `SN104 TAOstatus`, `SN63 Enigma`,
`SN40 Ralph`, `SN20 Witness`, `SN98 NeverPlayAlone`, and `SN59`, plus records
`OwnerCutAutoLockEnabled` across all 130 subnets and `RootClaimType` across
the Top-15 Root (SN0) validators.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
LOOPHOLE_PATH = ROOT / "results" / "bittensor_miner_burned_loophole_audit.json"
ROOT_PATH = ROOT / "results" / "bittensor_root_sn0_and_taoflow_audit.json"
OUT_PATH = ROOT / "results" / "bittensor_oro_lifetime_and_extended_forensics.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    storage_key,
    twox128,
)
from bittensor_loophole_wallet_forensics import (
    arch_rpc,
    decode_block_extrinsics_for_signer,
    find_tx_block_for_nonce,
    get_account_info,
    get_block_hash,
)

ORO_CK = "5FpzwPirjoym9vmfxmXW9kXfNsaL9XNqDuYA7Km789JmtRt5"
ORO_BIRTH_BLK = 9584970
ORO_BITGET_DEPOSIT = "5G4fHuPCpZ9hLh9pfkgCWdYXGX7v4rrR48YNtqcxJ5ba1FQC"


def find_all_tx_blocks(ckb: bytes, lo: int, hi: int, n_lo: int, n_hi: int, out_blocks: list[int]):
    """Recursive interval splitting: finds every block in (lo, hi] where nonce increments."""
    if n_hi <= n_lo:
        return
    if hi - lo <= 1:
        out_blocks.append(hi)
        return
    mid = (lo + hi) // 2
    n_mid, _ = get_account_info(ckb, mid)
    if n_mid > n_lo:
        find_all_tx_blocks(ckb, lo, mid, n_lo, n_mid, out_blocks)
    if n_hi > n_mid:
        find_all_tx_blocks(ckb, mid, hi, n_mid, n_hi, out_blocks)


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    lp = json.loads(LOOPHOLE_PATH.read_text())
    root_d = json.loads(ROOT_PATH.read_text())
    subs = census["all_subnets"]
    own_by_nu = {s["netuid"]: s["owner_coldkey"] for s in subs}
    lp_by_nu = {r["netuid"]: r for r in lp["non_owner_ge70pct_zero_miner_burned_subnets"]}

    # Phase 1: Atomic Finney RPC — OwnerCutAutoLockEnabled (all 130 subnets) + Top-15 RootClaimType
    bh_live = rpc_call("chain_getFinalizedHead", [])
    blk_live = int(rpc_call("chain_getHeader", [bh_live])["number"], 16)
    print(f"=== SN15 ORO 100% Lifetime Audit & Protocol Controls (block {blk_live}, $0.00) ===", flush=True)

    oc_ks = {s["netuid"]: storage_key("OwnerCutAutoLockEnabled", s["netuid"].to_bytes(2, "little")) for s in subs}
    top15 = root_d["root_sn0_oligarchy"]["top_15_root_validators"]
    rc_ks = {r["coldkey"]: storage_key("RootClaimType", blake2_128_concat(ss58_decode(r["coldkey"]))) for r in top15}
    kv = query_keys_atomic(list(oc_ks.values()) + list(rc_ks.values()), bh_live, chunk_size=180)

    autolock_on, autolock_off, autolock_unset = [], [], []
    for s in subs:
        nu = s["netuid"]
        v = kv.get(oc_ks[nu])
        if v is None:
            autolock_unset.append(nu)
        elif bytes.fromhex(v[2:])[0] == 1:
            autolock_on.append({"netuid": nu, "name": s["name"]})
        else:
            autolock_off.append({"netuid": nu, "name": s["name"]})

    root_claim_rows = []
    swap_root_share = 0.0
    for r in top15:
        v = kv.get(rc_ks[r["coldkey"]])
        tag = int.from_bytes(bytes.fromhex(v[2:])[:1], "little") if v else None
        mode = {None: "Default(Swap)", 0: "Swap", 1: "Keep", 2: "KeepSubnets"}.get(tag, f"Other({tag})")
        if "Swap" in mode:
            swap_root_share += r["root_stake_share_pct"]
        root_claim_rows.append({
            "rank": r["rank"], "uid": r["uid"], "coldkey": r["coldkey"],
            "root_stake_share_pct": r["root_stake_share_pct"], "root_stake_tao": r["root_stake_tao"],
            "root_claim_type": mode,
        })

    print(f"OwnerCutAutoLockEnabled: ON={len(autolock_on)}/130, explicit OFF={len(autolock_off)}, unset(default=False)={len(autolock_unset)} => {len(autolock_off)+len(autolock_unset)}/130 UNLOCKED!")
    print(f"Top-15 Root validators on Swap: {sum(1 for x in root_claim_rows if 'Swap' in x['root_claim_type'])}/15 ({swap_root_share:.2f}% of Root SN0!)")

    # Phase 2: 100% Complete Lifetime Audit of SN15 ORO `t_burn` coldkey (every single tx since birth blk 9,584,970!)
    arch_h = arch_rpc("chain_getFinalizedHead", [])
    arch_blk = int(arch_rpc("chain_getHeader", [arch_h])["number"], 16)
    oro_b = ss58_decode(ORO_CK)
    oro_n_now, oro_free_now = get_account_info(oro_b, arch_blk)
    print(f"\n[SN15 ORO Lifetime Trace] ck={ORO_CK} | birth={ORO_BIRTH_BLK} -> head={arch_blk} | total lifetime nonces={oro_n_now}", flush=True)

    oro_tx_blks: list[int] = []
    find_all_tx_blocks(oro_b, ORO_BIRTH_BLK - 1, arch_blk, 0, oro_n_now, oro_tx_blks)
    oro_tx_blks = sorted(set(oro_tx_blks))
    print(f"  Located {len(oro_tx_blks)} distinct tx blocks covering all {oro_n_now} nonces!", flush=True)

    oro_txs = []
    oro_burn_calls = 0
    oro_sell_calls = 0
    oro_alpha_sold = 0.0
    oro_full_limit_sells = 0
    oro_tao_wired_total = 0.0
    oro_tao_to_bitget_hop = 0.0
    oro_tao_to_other = 0.0
    dest_totals: dict[str, float] = {}

    def tally_call(dec: dict):
        nonlocal oro_burn_calls, oro_sell_calls, oro_alpha_sold, oro_full_limit_sells
        nonlocal oro_tao_wired_total, oro_tao_to_bitget_hop, oro_tao_to_other
        if dec.get("inner_calls"):
            for ic in dec["inner_calls"]:
                tally_call(ic)
            return
        cn = dec.get("call", "")
        if "burn_alpha" in cn or "recycle_alpha" in cn:
            oro_burn_calls += 1
        elif "remove_stake" in cn or "unstake" in cn:
            oro_sell_calls += 1
            if "alpha_unstaked" in dec:
                oro_alpha_sold += float(dec["alpha_unstaked"])
            else:
                oro_full_limit_sells += 1
        elif "Balances::transfer" in cn and "tao_amount" in dec:
            amt = float(dec["tao_amount"])
            dst = dec.get("dest_coldkey", "unknown")
            oro_tao_wired_total += amt
            dest_totals[dst] = round(dest_totals.get(dst, 0.0) + amt, 4)
            if dst == ORO_BITGET_DEPOSIT:
                oro_tao_to_bitget_hop += amt
            else:
                oro_tao_to_other += amt

    for b in oro_tx_blks:
        exs = decode_block_extrinsics_for_signer(b, oro_b, own_by_nu[15], arch_h)
        for ex in exs:
            oro_txs.append(ex)
            tally_call(ex["decoded"])
            dec = ex["decoded"]
            sm = f"{dec['call']}({dec['batch_count']}): {dec['inner_calls'][:2]}" if dec.get("inner_calls") else str(dec)
            print(f"  nonce {ex['nonce']:2d} @ blk {b}: {sm}", flush=True)

    # Phase 3: Latest signed extrinsic for SN104 TAOstatus, SN63 Enigma, SN40 Ralph, SN20 Witness, SN98 NeverPlayAlone, SN59
    ext_targets = [
        (104, "TAOstatus (BURN_UID 99.97%)", lp_by_nu[104]["top1_coldkey"], 120000),
        (63,  "Enigma (EVM treasury 99.97%)", lp_by_nu[63]["top1_coldkey"], 120000),
        (40,  "Ralph (--allocate-to 100.0%)", lp_by_nu[40]["top1_coldkey"], 80000),
        (20,  "Witness (33% cut + 60% 1-miner)", lp_by_nu[20]["top1_coldkey"], 120000),
        (98,  "NeverPlayAlone (33% cut + 60% 1-miner)", lp_by_nu[98]["top1_coldkey"], 120000),
        (59,  "SN59 (33% cut + Chutes 3x + no GH)", lp_by_nu[59]["top1_coldkey"], 120000),
    ]
    ext_wallets = []
    print("\n[Extended Loophole & 33%-Cut Wallet Extrinsics]", flush=True)
    for nu, label, ck, lb in ext_targets:
        ckb = ss58_decode(ck)
        cn, cf = get_account_info(ckb, arch_blk)
        exs = []
        if cn > 0:
            tx_blk = find_tx_block_for_nonce(ckb, cn, max(1, arch_blk - lb), arch_blk)
            if tx_blk:
                exs = decode_block_extrinsics_for_signer(tx_blk, ckb, own_by_nu[nu], arch_h)
        rec = {
            "netuid": nu, "label": label, "coldkey": ck, "nonce_total": cn,
            "free_tao_now": round(cf, 4), "latest_extrinsics": exs,
        }
        ext_wallets.append(rec)
        print(f"  SN{nu:3d} {label:40s} | nonce={cn:4d} | latest={[e['decoded'] for e in exs]}", flush=True)

    report = {
        "audit_name": "bittensor_oro_lifetime_and_extended_forensics",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_live_block": blk_live,
        "finney_archive_block": arch_blk,
        "owner_cut_autolock_audit": {
            "default_in_subtensor_lib_rs_2389": False,
            "subnets_autolock_on_count": len(autolock_on),
            "subnets_autolock_explicit_off_count": len(autolock_off),
            "subnets_autolock_unset_default_false_count": len(autolock_unset),
            "subnets_unlocked_total": len(autolock_off) + len(autolock_unset),
            "subnets_autolock_on": autolock_on,
            "subnets_autolock_explicit_off": autolock_off,
        },
        "top15_root_claim_type_audit": {
            "validators_on_swap_count": sum(1 for x in root_claim_rows if "Swap" in x["root_claim_type"]),
            "validators_on_swap_root_share_pct": round(swap_root_share, 2),
            "validators": root_claim_rows,
        },
        "sn15_oro_complete_lifetime_audit": {
            "coldkey": ORO_CK,
            "birth_block": ORO_BIRTH_BLK,
            "age_days": round((arch_blk - ORO_BIRTH_BLK) / 7200.0, 2),
            "total_lifetime_nonces": oro_n_now,
            "total_decoded_extrinsics": len(oro_txs),
            "burn_or_recycle_alpha_calls": oro_burn_calls,
            "sell_alpha_calls": oro_sell_calls,
            "explicit_alpha_sold_via_remove_stake_limit": round(oro_alpha_sold, 2),
            "full_limit_sell_calls": oro_full_limit_sells,
            "total_tao_wired_out": round(oro_tao_wired_total, 4),
            "tao_wired_to_bitget_deposit_hop_5G4fHuPC": round(oro_tao_to_bitget_hop, 4),
            "tao_wired_to_other_addresses": round(oro_tao_to_other, 4),
            "tao_destinations_breakdown": dest_totals,
            "all_lifetime_extrinsics": oro_txs,
        },
        "extended_loophole_wallets": ext_wallets,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    s = report["sn15_oro_complete_lifetime_audit"]
    print(f"\nSaved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"SN15 ORO 100% LIFETIME ({s['total_decoded_extrinsics']}/{s['total_lifetime_nonces']} txs over {s['age_days']}d): burn_alpha={s['burn_or_recycle_alpha_calls']} | sells={s['sell_alpha_calls']} ({s['explicit_alpha_sold_via_remove_stake_limit']:,.1f} alpha + {s['full_limit_sell_calls']} full-sells) | TAO wired out={s['total_tao_wired_out']:.2f} TAO ({s['tao_wired_to_bitget_deposit_hop_5G4fHuPC']:.2f} TAO -> Bitget hop!)")


if __name__ == "__main__":
    main()
