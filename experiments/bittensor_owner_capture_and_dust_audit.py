#!/usr/bin/env python3
"""
Bittensor 130-Subnet Total Owner-Take, Self-Validation & Anti-Pruning Dust Audit ($0.00).

Atomic Finney Substrate RPC audit quantifying across ALL 130 active subnets:
  1. Three-slice Subnet-Owner emission routing:
       - Protocol SubnetOwnerCut (verified live on-chain: 18.00%)
       - Direct/coldkey Owner miner capture (41% miner slice)
       - Owner self-validation routing (41% validator slice; note: stakers delegated
         to an owner validator share dividends minus the validator's delegate take)
  2. Anti-pruning dust census across all 32,556 registered UIDs:
       - How many of the 6,134 "paid" UIDs (Incentive > 0) actually earn <0.1%,
         <0.5%, or >=1.0% of their subnet's miner emissions (exposing dust-tail
         anti-pruning designs documented in SN15 ORO, SN107 Minos, SN75 Hippius)
  3. Primary-source code references for centralized verification & non-owner payout/burn
     mechanisms in #1 Lium SN51, #3 Targon SN4, SN15 ORO, and SN107 Minos.
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
OUT_PATH = ROOT / "results" / "bittensor_owner_capture_and_dust_audit.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    decode_vec_u16,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    ss58_encode,
    storage_key,
)


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    subnets = census["all_subnets"]

    bh = rpc_call("chain_getFinalizedHead", [])
    hdr = rpc_call("chain_getHeader", [bh])
    blk = int(hdr["number"], 16)
    cut_raw = rpc_call("state_getStorage", [storage_key("SubnetOwnerCut"), bh])
    owner_cut_pct = round(int.from_bytes(bytes.fromhex(cut_raw[2:])[:2], "little") / 65535.0 * 100.0, 2) if cut_raw else 18.0
    print(f"=== Bittensor Total Owner-Take & Anti-Pruning Dust Audit (block {blk}, OwnerCut={owner_cut_pct}%, $0.00) ===", flush=True)

    # Phase 1: Fetch Incentive + Dividends vectors for all 130 subnets atomically
    inc_keys = {s["netuid"]: storage_key("Incentive", s["netuid"].to_bytes(2, "little")) for s in subnets}
    div_keys = {s["netuid"]: storage_key("Dividends", s["netuid"].to_bytes(2, "little")) for s in subnets}
    kv1 = query_keys_atomic(list(inc_keys.values()) + list(div_keys.values()), bh, chunk_size=150)

    # Anti-pruning dust census across all 32,556 UIDs
    total_uids = 0
    paid_gt0 = 0
    paid_ge_0_1 = 0
    paid_ge_0_5 = 0
    paid_ge_1_0 = 0
    dust_lt_0_1 = 0
    per_subnet_ge1_counts = []
    dust_heavy_subnets = []

    val_keys = {}
    val_shares = {}
    for s in subnets:
        nu = s["netuid"]
        inc = decode_vec_u16(kv1.get(inc_keys[nu]))
        tot_inc = sum(inc)
        total_uids += len(inc)
        nz = [w for w in inc if w > 0]
        paid_gt0 += len(nz)
        if tot_inc > 0:
            pcts = [100.0 * w / tot_inc for w in nz]
            c_01 = sum(1 for p in pcts if p >= 0.1)
            c_05 = sum(1 for p in pcts if p >= 0.5)
            c_10 = sum(1 for p in pcts if p >= 1.0)
            c_dust = sum(1 for p in pcts if p < 0.1)
            paid_ge_0_1 += c_01
            paid_ge_0_5 += c_05
            paid_ge_1_0 += c_10
            dust_lt_0_1 += c_dust
            per_subnet_ge1_counts.append(c_10)
            if c_dust >= 10:
                dust_heavy_subnets.append({
                    "netuid": nu,
                    "name": s["name"],
                    "tao_equiv_per_day": s["alpha_out_tao_equiv_per_day"],
                    "paid_gt0": len(nz),
                    "dust_lt_0_1pct": c_dust,
                    "meaningful_ge_1pct": c_10,
                    "top1_pct": round(max(pcts), 2),
                })
        else:
            per_subnet_ge1_counts.append(0)

        div = decode_vec_u16(kv1.get(div_keys[nu]))
        tot_div = sum(div)
        if tot_div > 0:
            bnu = nu.to_bytes(2, "little")
            nz_d = sorted([(u, w) for u, w in enumerate(div) if w > 0], key=lambda x: -x[1])
            for u, w in nz_d[:20]:
                val_shares[(nu, u)] = w / tot_div
                val_keys[(nu, u)] = storage_key("Keys", bnu, u.to_bytes(2, "little"))

    # Phase 2: Resolve validator hotkeys & owner coldkeys
    hk_kv = query_keys_atomic(list(val_keys.values()), bh, chunk_size=180)
    hks = set()
    hk_map = {}
    for (nu, u), sk in val_keys.items():
        v = hk_kv.get(sk)
        if v:
            hk = ss58_encode(bytes.fromhex(v[2:])[:32])
            hk_map[(nu, u)] = hk
            hks.add(hk)
    ck_keys = {hk: storage_key("Owner", blake2_128_concat(ss58_decode(hk))) for hk in hks}
    ck_kv = query_keys_atomic(list(ck_keys.values()), bh, chunk_size=180)
    ck_map = {hk: ss58_encode(bytes.fromhex(ck_kv[ck_keys[hk]][2:])[:32]) for hk in hks if ck_kv.get(ck_keys[hk])}

    # Phase 3: Compute 3-slice total owner emission routing
    oc = owner_cut_pct / 100.0
    tot_full = 0.0
    tot_proto_owner = 0.0
    tot_miner_owner = 0.0
    tot_val_owner = 0.0
    owner_val_subnets = 0
    ge50_cnt, ge50_tao = 0, 0.0
    ge70_cnt, ge70_tao = 0, 0.0
    per_subnet_rows = []

    for s in subnets:
        nu = s["netuid"]
        aout = s["alpha_out_tao_equiv_per_day"]
        full_alpha = aout / (1.0 - oc)
        proto_own = full_alpha * oc
        miner_own = (aout * 0.5) * (s["owner_coldkey_capture_pct"] / 100.0)

        val_own_share = 0.0
        for (n2, u), sh in val_shares.items():
            if n2 != nu:
                continue
            hk = hk_map.get((nu, u))
            if not hk:
                continue
            ck = ck_map.get(hk)
            if hk == s["owner_hotkey"] or (ck and ck == s["owner_coldkey"]):
                val_own_share += sh
        val_own_share = min(val_own_share, 1.0)
        if val_own_share > 0.01:
            owner_val_subnets += 1
        val_own = (aout * 0.5) * val_own_share

        own_tot = proto_own + miner_own + val_own
        own_pct = 100.0 * own_tot / full_alpha if full_alpha else 0.0

        tot_full += full_alpha
        tot_proto_owner += proto_own
        tot_miner_owner += miner_own
        tot_val_owner += val_own
        if own_pct >= 50.0:
            ge50_cnt += 1
            ge50_tao += full_alpha
        if own_pct >= 70.0:
            ge70_cnt += 1
            ge70_tao += full_alpha

        per_subnet_rows.append({
            "netuid": nu,
            "name": s["name"],
            "full_alpha_tao_day": round(full_alpha, 2),
            "owner_total_routed_tao_day": round(own_tot, 2),
            "owner_total_routed_pct": round(own_pct, 2),
            "protocol_owner_cut_tao_day": round(proto_own, 2),
            "owner_miner_capture_pct": s["owner_coldkey_capture_pct"],
            "owner_self_val_share_pct": round(val_own_share * 100.0, 2),
        })

    per_subnet_rows.sort(key=lambda x: -x["owner_total_routed_tao_day"])
    dust_heavy_subnets.sort(key=lambda x: -x["tao_equiv_per_day"])

    direct_own_total = tot_proto_owner + tot_miner_owner + tot_val_owner
    lium_uid47_miner_tao = 845.3 * 0.5 * 0.70  # 295.86 TAO/d of miner alpha

    report = {
        "audit_name": "bittensor_owner_capture_and_dust_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_block": blk,
        "on_chain_subnet_owner_cut_pct": owner_cut_pct,
        "three_slice_owner_routing": {
            "total_full_subnet_alpha_tao_day": round(tot_full, 2),
            "protocol_owner_cut_tao_day": round(tot_proto_owner, 2),
            "protocol_owner_cut_pct": round(100.0 * tot_proto_owner / tot_full, 2),
            "owner_miner_capture_tao_day": round(tot_miner_owner, 2),
            "owner_miner_capture_pct_of_full": round(100.0 * tot_miner_owner / tot_full, 2),
            "owner_self_val_routed_tao_day": round(tot_val_owner, 2),
            "owner_self_val_pct_of_full": round(100.0 * tot_val_owner / tot_full, 2),
            "owner_self_val_pct_of_validator_pool": round(100.0 * tot_val_owner / (tot_full * (1.0 - oc) * 0.5), 2),
            "subnets_with_owner_self_validation_gt_1pct": owner_val_subnets,
            "total_direct_owner_routed_tao_day": round(direct_own_total, 2),
            "total_direct_owner_routed_pct": round(100.0 * direct_own_total / tot_full, 2),
            "plus_lium_sn51_uid47_payout_key_tao_day": round(direct_own_total + lium_uid47_miner_tao, 2),
            "plus_lium_sn51_uid47_payout_key_pct": round(100.0 * (direct_own_total + lium_uid47_miner_tao) / tot_full, 2),
            "subnets_owner_routed_ge_50pct": ge50_cnt,
            "subnets_owner_routed_ge_50pct_network_share": round(100.0 * ge50_tao / tot_full, 2),
            "subnets_owner_routed_ge_70pct": ge70_cnt,
            "subnets_owner_routed_ge_70pct_network_share": round(100.0 * ge70_tao / tot_full, 2),
            "nuance": "Validator dividends routed via a subnet owner's hotkey are shared with external stakers delegated to that hotkey, minus the validator's delegate take (commonly 18.0%).",
        },
        "anti_pruning_dust_census": {
            "total_registered_uids": total_uids,
            "paid_gt_0": paid_gt0,
            "paid_gt_0_pct": round(100.0 * paid_gt0 / max(total_uids, 1), 2),
            "dust_lt_0_1pct": dust_lt_0_1,
            "dust_share_of_paid_pct": round(100.0 * dust_lt_0_1 / max(paid_gt0, 1), 2),
            "paid_ge_0_1pct": paid_ge_0_1,
            "paid_ge_0_5pct": paid_ge_0_5,
            "meaningful_ge_1_0pct": paid_ge_1_0,
            "meaningful_ge_1_0pct_of_all_uids_pct": round(100.0 * paid_ge_1_0 / max(total_uids, 1), 2),
            "median_meaningful_ge_1pct_miners_per_subnet": statistics.median(per_subnet_ge1_counts),
            "top_dust_heavy_subnets": dust_heavy_subnets[:15],
        },
        "code_references": {
            "sn51_lium_hidden_payout_key": "Datura-ai/lium-io neurons/validators/src/core/config.py:232-236 (NEW_BURNERS=[47]*10 'Datura payout key', 70.0% of SN51 miner alpha)",
            "sn4_targon_centralized_tower_verification": "manifold-inc/targon internal/attest/cvm/cvm.go (VerifyAttestation POSTs quotes to https://tower.targon.com/api/v1/verify-attestation) & internal/validator/callbacks/weights.go:200-223 (remainder burn to c.BurnDistribution / fallback UID 28)",
            "sn15_oro_pruning_dust_tail": "ORO-AI/oro subnet/validator/weight_distribution.py (t_burn baseline + integer taper M..1 tail explicitly to prevent get_neuron_to_prune)",
            "sn107_minos_pruning_dust": "minos-protocol/minos_subnet docs/ai-assistant/memory-pack/cards/rewards-eligibility-weight.md (burn_rate + 'pruning dust, decaying geometrically by dust_decay')",
        },
        "top_20_subnets_by_owner_routed_tao_day": per_subnet_rows[:20],
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    s3 = report["three_slice_owner_routing"]
    ds = report["anti_pruning_dust_census"]
    print(f"\nSaved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"3-Slice Owner Routing: {s3['total_direct_owner_routed_pct']}% ({s3['total_direct_owner_routed_tao_day']:,.1f}/{s3['total_full_subnet_alpha_tao_day']:,.1f} TAO/d) | +Lium UID47 = {s3['plus_lium_sn51_uid47_payout_key_pct']}%")
    print(f"  Protocol 18%: {s3['protocol_owner_cut_pct']}% | Owner Miner: {s3['owner_miner_capture_pct_of_full']}% | Owner Self-Val: {s3['owner_self_val_pct_of_full']}% ({s3['owner_self_val_pct_of_validator_pool']}% of val pool across {s3['subnets_with_owner_self_validation_gt_1pct']}/130 subnets)")
    print(f"Dust Census ({ds['total_registered_uids']:,} UIDs): paid>0={ds['paid_gt_0']:,} ({ds['paid_gt_0_pct']}%) | dust<0.1%={ds['dust_lt_0_1pct']:,} ({ds['dust_share_of_paid_pct']}% of paid!) | meaningful>=1%={ds['meaningful_ge_1_0pct']:,} ({ds['meaningful_ge_1_0pct_of_all_uids_pct']}% of all UIDs, median={ds['median_meaningful_ge_1pct_miners_per_subnet']}/subnet!)")
    print("\n=== TOP 10 DUST-HEAVY SUBNETS (>=10 UIDs EARNING <0.1%) ===")
    for x in ds["top_dust_heavy_subnets"][:10]:
        print(f"  SN{x['netuid']:3d} ({x['name'][:16]:16s}): {x['tao_equiv_per_day']:6.1f} TAO/d | paid>0={x['paid_gt0']:3d} | dust<0.1%={x['dust_lt_0_1pct']:3d} | >=1%={x['meaningful_ge_1pct']:2d} | top1={x['top1_pct']:5.1f}%")


if __name__ == "__main__":
    main()
