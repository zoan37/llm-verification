#!/usr/bin/env python3
"""
Bittensor 130-Subnet Paper-Alpha Overhang, Commit-Reveal Failure & Mainnet Sudo Audit ($0.00).

Atomic Finney Substrate RPC audit quantifying across ALL 130 active subnets:
  1. Mainnet governance & supply primitives:
       - Active Sudo::Key on Bittensor Finney mainnet
       - TotalIssuance, TotalStake, BlockEmission, daily SubnetTaoInEmission
  2. Paper-Alpha Overhang (constant-product AMM backing analysis):
       - SubnetAlphaOut * spot_price ("paper staked alpha value") vs SubnetTAO ("real TAO in AMM")
       - Exact constant-product x*y=k theoretical max TAO recovery if all SubnetAlphaOut unwinds
  3. CommitRevealWeightsEnabled vs actual validator convergence on Top-30 subnets:
       - Proves whether enabling Commit-Reveal prevents 100% unanimous Top-1 agreement
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
OUT_PATH = ROOT / "results" / "bittensor_overhang_cr_and_sudo_audit.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    query_keys_atomic,
    rpc_call,
    ss58_encode,
    storage_key,
    twox128,
)


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    subnets = census["all_subnets"]

    bh = rpc_call("chain_getFinalizedHead", [])
    hdr = rpc_call("chain_getHeader", [bh])
    blk = int(hdr["number"], 16)
    print(f"=== Bittensor Overhang, CommitReveal & Sudo Audit (block {blk}, $0.00) ===", flush=True)

    keys = []
    kmap = {}
    for s in subnets:
        nu = s["netuid"]
        bnu = nu.to_bytes(2, "little")
        for item in ("SubnetTAO", "SubnetAlphaIn", "SubnetAlphaOut", "SubnetTaoInEmission", "CommitRevealWeightsEnabled"):
            sk = storage_key(item, bnu)
            keys.append(sk)
            kmap[(nu, item)] = sk

    gov_keys = {
        "Sudo::Key": "0x" + (twox128(b"Sudo") + twox128(b"Key")).hex(),
        "TotalIssuance": storage_key("TotalIssuance"),
        "BlockEmission": storage_key("BlockEmission"),
        "TotalStake": storage_key("TotalStake"),
    }
    kv = query_keys_atomic(keys + list(gov_keys.values()), bh, chunk_size=150)

    sudo_raw = kv.get(gov_keys["Sudo::Key"])
    sudo_key = ss58_encode(bytes.fromhex(sudo_raw[2:])[:32]) if sudo_raw else None
    total_issuance = int.from_bytes(bytes.fromhex(kv[gov_keys["TotalIssuance"]][2:])[:8], "little") / 1e9
    block_emission = int.from_bytes(bytes.fromhex(kv[gov_keys["BlockEmission"]][2:])[:8], "little") / 1e9
    total_stake = int.from_bytes(bytes.fromhex(kv[gov_keys["TotalStake"]][2:])[:8], "little") / 1e9

    tot_tao_pool = 0.0
    tot_paper_out_tao = 0.0
    tot_realizable_tao = 0.0
    tot_tao_in_day = 0.0
    cr_all = 0
    cr_top30 = 0
    cr_top30_unanimous = 0
    cr_top30_rows = []
    rows = []

    for s in subnets:
        nu = s["netuid"]
        tao = int.from_bytes(bytes.fromhex(kv[kmap[(nu, "SubnetTAO")]][2:]), "little") / 1e9 if kv.get(kmap[(nu, "SubnetTAO")]) else 0.0
        ain = int.from_bytes(bytes.fromhex(kv[kmap[(nu, "SubnetAlphaIn")]][2:]), "little") / 1e9 if kv.get(kmap[(nu, "SubnetAlphaIn")]) else 0.0
        aout = int.from_bytes(bytes.fromhex(kv[kmap[(nu, "SubnetAlphaOut")]][2:]), "little") / 1e9 if kv.get(kmap[(nu, "SubnetAlphaOut")]) else 0.0
        tin = int.from_bytes(bytes.fromhex(kv[kmap[(nu, "SubnetTaoInEmission")]][2:]), "little") / 1e9 * 7200.0 if kv.get(kmap[(nu, "SubnetTaoInEmission")]) else 0.0
        cr_raw = kv.get(kmap[(nu, "CommitRevealWeightsEnabled")])
        cr = bool(int.from_bytes(bytes.fromhex(cr_raw[2:])[:1], "little")) if cr_raw else False
        if cr:
            cr_all += 1

        px = tao / ain if ain else 0.0
        paper_out = aout * px
        overhang = paper_out / tao if tao > 0 else 0.0
        realizable = tao * (aout / (ain + aout)) if (ain + aout) > 0 else 0.0
        max_exit_pct = 100.0 * realizable / paper_out if paper_out > 0 else 0.0

        tot_tao_pool += tao
        tot_paper_out_tao += paper_out
        tot_realizable_tao += realizable
        tot_tao_in_day += tin

        vc = s.get("validator_convergence")
        if vc is not None and cr:
            cr_top30 += 1
            if vc["top1_agreement_pct"] == 100.0:
                cr_top30_unanimous += 1
            cr_top30_rows.append({
                "netuid": nu,
                "name": s["name"],
                "tao_equiv_per_day": s["alpha_out_tao_equiv_per_day"],
                "top1_validator_agreement_pct": vc["top1_agreement_pct"],
                "top3_order_agreement_pct": vc["top3_order_agreement_pct"],
            })

        rows.append({
            "netuid": nu,
            "name": s["name"],
            "tao_pool": round(tao, 2),
            "paper_alpha_out_tao": round(paper_out, 2),
            "overhang_ratio": round(overhang, 2),
            "max_amm_exit_tao": round(realizable, 2),
            "max_amm_exit_pct_of_paper": round(max_exit_pct, 2),
            "tao_in_emission_per_day": round(tin, 2),
            "commit_reveal_enabled": cr,
        })

    big_overhang = sorted([r for r in rows if r["tao_pool"] >= 1000.0], key=lambda x: -x["overhang_ratio"])
    major_lookup = {r["netuid"]: r for r in rows}

    report = {
        "audit_name": "bittensor_overhang_cr_and_sudo_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_block": blk,
        "mainnet_governance_and_supply": {
            "active_sudo_key": sudo_key,
            "total_issuance_tao": round(total_issuance, 2),
            "total_stake_tao": round(total_stake, 2),
            "block_emission_tao": round(block_emission, 4),
            "daily_subnet_tao_in_emission_total": round(tot_tao_in_day, 2),
        },
        "paper_alpha_overhang_summary": {
            "total_real_tao_in_130_amms": round(tot_tao_pool, 2),
            "total_paper_staked_alpha_tao": round(tot_paper_out_tao, 2),
            "network_wide_overhang_ratio": round(tot_paper_out_tao / max(tot_tao_pool, 1.0), 2),
            "real_tao_backing_pct_of_paper": round(100.0 * tot_tao_pool / max(tot_paper_out_tao, 1.0), 2),
            "max_amm_exit_tao_total": round(tot_realizable_tao, 2),
            "max_amm_exit_pct_of_paper_total": round(100.0 * tot_realizable_tao / max(tot_paper_out_tao, 1.0), 2),
            "top_15_overhang_subnets_ge_1k_tao_pool": big_overhang[:15],
            "major_compute_ai_subnets": [major_lookup[n] for n in (51, 64, 4, 53, 120) if n in major_lookup],
        },
        "commit_reveal_effectiveness": {
            "subnets_with_cr_enabled_all_130": cr_all,
            "subnets_with_cr_enabled_pct": round(100.0 * cr_all / len(subnets), 2),
            "top30_subnets_with_cr_enabled": cr_top30,
            "top30_cr_subnets_still_100pct_unanimous_top1": cr_top30_unanimous,
            "top30_cr_unanimous_pct": round(100.0 * cr_top30_unanimous / max(cr_top30, 1), 2),
            "top30_cr_subnets_detail": sorted(cr_top30_rows, key=lambda x: -x["tao_equiv_per_day"]),
        },
        "chutes_openrouter_double_standard_code_ref": {
            "file": "chutesai/chutes-api@3b5609f4 api/chute/util.py:1661-1664",
            "finding": "Explicitly disables reroll discounts for invoiced partners ('e.g. openrouter') because OpenRouter mixes unrelated end users under one account, while router.py:970 simultaneously strips cache_salt and routes those same end users via global unsalted MD5 Redis prefix keys.",
        },
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    ov = report["paper_alpha_overhang_summary"]
    cr = report["commit_reveal_effectiveness"]
    print(f"Saved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"Sudo::Key = {sudo_key} | TotalIssuance = {total_issuance:,.1f} TAO")
    print(f"Overhang: {ov['total_paper_staked_alpha_tao']:,.1f} TAO paper vs {ov['total_real_tao_in_130_amms']:,.1f} TAO real ({ov['network_wide_overhang_ratio']}x; {ov['real_tao_backing_pct_of_paper']}% backed; max unwind = {ov['max_amm_exit_pct_of_paper_total']}%)")
    print(f"CommitReveal: {cr['subnets_with_cr_enabled_all_130']}/130 all | Top-30: {cr['top30_cr_subnets_still_100pct_unanimous_top1']}/{cr['top30_subnets_with_cr_enabled']} ({cr['top30_cr_unanimous_pct']}%) STILL 100% unanimous!")


if __name__ == "__main__":
    main()
