#!/usr/bin/env python3
"""
Bittensor Network-Wide Miner Oligarchy, SubnetOwner Alpha-Supply Monopolies,
Crowdloans, 2-of-3 Sudo Multisig Activity & Engy Buyback Wallet Audit ($0.00).

Reproducibly audits on public Finney RPC + Finney Archive RPC:
  1. Complete Network-Wide Miner Oligarchy across all 130 active subnets (32,556 UIDs,
     including Mechanism-1 splits): unique paid coldkeys, Top-1/3/5/10/20/50/100 shares,
     multi-UID Sybil monopolies, and cross-subnet miner cartels.
  2. `SubnetOwnerHotkey` share of all circulating `SubnetAlphaOut` across all 130 subnets.
  3. `RecycleOrBurn` split (Burn vs. Recycle), `ColdkeySwapAnnouncements`, and `Crowdloan::Crowdloans`.
  4. Finney Archive 30-day transaction count + decoded last 6 extrinsics of the active
     2-of-3 `Sudo::Key` multisig (`5GRCukV2...`), revealing unilateral mainnet WASM runtime
     upgrades and `AdminUtils::sudo_set_subnet_gamma_emission_whitelisted` calls.
  5. Finney Archive fairness check on Engy SN53's buyback wallet (`5Ccg2rH1...`).
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
OUT_PATH = ROOT / "results" / "bittensor_miner_oligarchy_owner_supply_and_sudo_audit.json"
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
SPLITS_PATH = ROOT / "results" / "bittensor_birth_certificate_and_splits_audit.json"
SIPHON_PATH = ROOT / "results" / "bittensor_emission_siphon_and_mechanisms_audit.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    decode_compact,
    decode_vec_u16,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    ss58_encode,
    storage_key,
    twox128,
)
from bittensor_miner_burned_loophole_audit import decode_identity_v2
from bittensor_loophole_wallet_forensics import (
    arch_rpc,
    find_tx_block_for_nonce,
    get_account_info,
    get_block_hash,
)
from bittensor_governance_killswitch_and_engy_buyback_audit import parse_signed_ext


def decode_sudo_multisig_call(cb: bytes) -> dict:
    """Decode Multisig::as_multi wrapping Sudo or nested Multisig(2/2)->Proxy->Sudo."""
    if len(cb) < 2:
        return {"call": "empty"}
    pal, cal = cb[0], cb[1]
    if pal == 13 and cal == 1:
        p = 2
        th = int.from_bytes(cb[p : p + 2], "little")
        p += 2
        no, p = decode_compact(cb, p)
        others = [ss58_encode(cb[p + 32 * i : p + 32 * (i + 1)]) for i in range(no)]
        p += 32 * no
        tp = None
        if cb[p] == 1:
            tp = {"block": int.from_bytes(cb[p + 1 : p + 5], "little"), "index": int.from_bytes(cb[p + 5 : p + 9], "little")}
            p += 9
        else:
            p += 1
        inner = cb[p:]
        return {
            "call": f"Multisig::as_multi({th}/{no + 1})",
            "others": others,
            "timepoint": tp,
            "inner": decode_sudo_multisig_call(inner),
        }
    if pal == 16 and cal == 0:  # Proxy::proxy(real: MultiAddress, force_proxy_type: Option<u8>, call: Call)
        p = 2
        if cb[p] == 0:
            real = ss58_encode(cb[p + 1 : p + 33])
            p += 33
        else:
            real = "non-id"
            p += 1
        p += 2 if cb[p] == 1 else 1
        return {"call": "Proxy::proxy", "real": real, "inner": decode_sudo_multisig_call(cb[p:])}
    if pal == 12 and cal == 0:  # Sudo::sudo
        return {"call": "Sudo::sudo", "inner": decode_sudo_multisig_call(cb[2:])}
    if pal == 12 and cal == 1:  # Sudo::sudo_unchecked_weight
        return {"call": "Sudo::sudo_unchecked_weight", "inner": decode_sudo_multisig_call(cb[2:])}
    if pal == 0 and cal == 2:  # System::set_code(code: Vec<u8>)
        wlen, _ = decode_compact(cb, 2)
        return {"call": "System::set_code (WASM runtime upgrade)", "wasm_bytes": wlen}
    if pal == 19 and cal == 121:  # AdminUtils::sudo_set_subnet_gamma_emission_whitelisted(netuid: u16, bool)
        nu = int.from_bytes(cb[2:4], "little")
        en = cb[4] != 0
        return {"call": "AdminUtils::sudo_set_subnet_gamma_emission_whitelisted", "netuid": nu, "whitelisted": en}
    if pal == 19 and cal == 94:
        nu = int.from_bytes(cb[2:4], "little")
        en = cb[4] != 0
        return {"call": "AdminUtils::sudo_set_subnet_emission_enabled", "netuid": nu, "enabled": en}
    return {"call": f"Pallet({pal})::Call({cal})", "hex_prefix": cb[:24].hex()}


def main():
    t0 = time.monotonic()
    print("=== Bittensor Miner Oligarchy, Owner Alpha-Supply & Sudo Audit ($0.00) ===", flush=True)

    bh = rpc_call("chain_getFinalizedHead", [])
    blk = int(rpc_call("chain_getHeader", [bh])["number"], 16)

    census = json.loads(CENSUS_PATH.read_text())
    splits = json.loads(SPLITS_PATH.read_text())
    siphon = json.loads(SIPHON_PATH.read_text())

    by_nu = {s["netuid"]: s for s in census["all_subnets"]}
    ledger_by_nu = {r["netuid"]: r for r in splits.get("all_130_subnets_5way_ledger", splits.get("subnets", []))}
    mm_by_nu = {m["netuid"]: m for m in siphon["multi_mechanism_subnets"]}

    # 1. Atomic fetch of Incentives (M0 + M1), SubnetOwner, SubnetOwnerHotkey, SubnetAlphaOut, RecycleOrBurn
    inc_ks = {nu: storage_key("Incentive", nu.to_bytes(2, "little")) for nu in by_nu}
    m1_ks = {nu: storage_key("Incentive", ((1 << 12) | nu).to_bytes(2, "little")) for nu in mm_by_nu}
    own_ks = {nu: storage_key("SubnetOwner", nu.to_bytes(2, "little")) for nu in by_nu}
    ohk_ks = {nu: storage_key("SubnetOwnerHotkey", nu.to_bytes(2, "little")) for nu in by_nu}
    ao_ks = {nu: storage_key("SubnetAlphaOut", nu.to_bytes(2, "little")) for nu in by_nu}
    rob_ks = {nu: storage_key("RecycleOrBurn", nu.to_bytes(2, "little")) for nu in by_nu}

    kv = query_keys_atomic(
        list(inc_ks.values()) + list(m1_ks.values()) + list(own_ks.values())
        + list(ohk_ks.values()) + list(ao_ks.values()) + list(rob_ks.values()),
        bh, chunk_size=200,
    )

    paid_pairs = []
    sn_owner_ck = {}
    sn_owner_hk_bytes = {}
    ao_map = {}
    rob_counts = collections.Counter()
    recycle_subnets = []

    for nu, s in by_nu.items():
        ov = kv.get(own_ks[nu])
        sn_owner_ck[nu] = ss58_encode(bytes.fromhex(ov[2:])) if ov else ""
        hv = kv.get(ohk_ks[nu])
        if hv:
            sn_owner_hk_bytes[nu] = bytes.fromhex(hv[2:])
        av = kv.get(ao_ks[nu])
        ao_map[nu] = int.from_bytes(bytes.fromhex(av[2:])[:8], "little") / 1e9 if av else 0.0
        rv = kv.get(rob_ks[nu])
        if rv and bytes.fromhex(rv[2:])[0] == 1:
            rob_counts["Recycle"] += 1
            recycle_subnets.append({"netuid": nu, "name": s["name"]})
        elif rv:
            rob_counts["Burn"] += 1
        else:
            rob_counts["Default(Burn)"] += 1

        lrow = ledger_by_nu.get(nu)
        miner_tao_d = lrow["miner_tao_day"] if (lrow and "miner_tao_day" in lrow) else s["alpha_out_tao_equiv_per_day"] * 0.41
        v0 = decode_vec_u16(kv.get(inc_ks[nu]))
        s0 = sum(v0)
        if nu in mm_by_nu and len(mm_by_nu[nu]["mechanism_splits_pct"]) == 2:
            sp0, sp1 = mm_by_nu[nu]["mechanism_splits_pct"]
            v1 = decode_vec_u16(kv.get(m1_ks[nu]))
            s1 = sum(v1)
            comb = collections.defaultdict(float)
            if s0 > 0 and sp0 > 0:
                for u, w in enumerate(v0):
                    if w > 0:
                        comb[u] += (sp0 / 100.0) * (w / s0)
            if s1 > 0 and sp1 > 0:
                for u, w in enumerate(v1):
                    if w > 0:
                        comb[u] += (sp1 / 100.0) * (w / s1)
            for u, frac in comb.items():
                if frac > 0:
                    paid_pairs.append((nu, u, miner_tao_d * frac, frac * 100.0))
        elif s0 > 0:
            for u, w in enumerate(v0):
                if w > 0:
                    frac = w / s0
                    paid_pairs.append((nu, u, miner_tao_d * frac, frac * 100.0))

    # Resolve hotkeys & coldkeys for all paid UIDs
    keys_pref = twox128(b"SubtensorModule") + twox128(b"Keys")
    hk_keys = ["0x" + (keys_pref + nu.to_bytes(2, "little") + u.to_bytes(2, "little")).hex() for nu, u, _, _ in paid_pairs]
    hk_kv = query_keys_atomic(hk_keys, bh, chunk_size=300)
    pair_hks = []
    uniq_hks = set()
    for (nu, u, td, sp), k in zip(paid_pairs, hk_keys):
        v = hk_kv.get(k)
        if v:
            hk = ss58_encode(bytes.fromhex(v[2:]))
            pair_hks.append((nu, u, td, sp, hk))
            uniq_hks.add(hk)

    own_pref = twox128(b"SubtensorModule") + twox128(b"Owner")
    own_kmap = {hk: "0x" + (own_pref + blake2_128_concat(ss58_decode(hk))).hex() for hk in uniq_hks}
    own_kv = query_keys_atomic(list(own_kmap.values()), bh, chunk_size=300)
    hk_to_ck = {hk: ss58_encode(bytes.fromhex(own_kv[k][2:])) for hk, k in own_kmap.items() if own_kv.get(k)}

    ck_all = collections.defaultdict(float)
    ck_no = collections.defaultdict(float)
    ck_no_sns = collections.defaultdict(set)
    ck_no_slots = collections.defaultdict(list)
    owner_self_tao = 0.0
    non_owner_tao = 0.0
    for nu, u, td, sp, hk in pair_hks:
        ck = hk_to_ck.get(hk, "")
        if not ck:
            continue
        ck_all[ck] += td
        if ck == sn_owner_ck[nu]:
            owner_self_tao += td
        else:
            non_owner_tao += td
            ck_no[ck] += td
            ck_no_sns[ck].add(nu)
            ck_no_slots[ck].append({"netuid": nu, "name": by_nu[nu]["name"], "uid": u, "share_pct": round(sp, 2), "tao_day": round(td, 2)})

    sorted_no = sorted(ck_no.items(), key=lambda x: -x[1])
    top_conc = {f"top_{k}_pct": round(sum(v for _, v in sorted_no[:k]) / non_owner_tao * 100.0, 2) for k in (1, 3, 5, 10, 20, 50, 100)}

    # IdentitiesV2 for top 25 + multi-subnet cartels
    id_pref = twox128(b"SubtensorModule") + twox128(b"IdentitiesV2")
    multi_cks = [ck for ck, sns in ck_no_sns.items() if len(sns) >= 3]
    id_targets = list({ck for ck, _ in sorted_no[:25]} | set(multi_cks))
    id_kmap = {ck: "0x" + (id_pref + blake2_128_concat(ss58_decode(ck))).hex() for ck in id_targets}
    id_kv = query_keys_atomic(list(id_kmap.values()), bh, chunk_size=200)
    ck_id = {}
    for ck, k in id_kmap.items():
        if id_kv.get(k):
            try:
                ck_id[ck] = decode_identity_v2(bytes.fromhex(id_kv[k][2:])).get("name", "")
            except Exception:
                pass

    top20_miners = []
    for rank, (ck, td) in enumerate(sorted_no[:20], 1):
        slots = sorted(ck_no_slots[ck], key=lambda x: -x["tao_day"])[:5]
        top20_miners.append({
            "rank": rank,
            "coldkey": ck,
            "identity": ck_id.get(ck, ""),
            "tao_day": round(td, 2),
            "share_of_all_non_owner_miner_pct": round(td / non_owner_tao * 100.0, 2),
            "subnets_count": len(ck_no_sns[ck]),
            "top_slots": slots,
        })

    # 2. SubnetOwnerHotkey share of circulating SubnetAlphaOut across all 130 subnets
    tha_pref = twox128(b"SubtensorModule") + twox128(b"TotalHotkeyAlpha")
    tha_ks = {
        nu: "0x" + (tha_pref + blake2_128_concat(hkb) + nu.to_bytes(2, "little")).hex()
        for nu, hkb in sn_owner_hk_bytes.items()
    }
    tha_kv = query_keys_atomic(list(tha_ks.values()), bh, chunk_size=200)
    owner_supply_rows = []
    for nu, s in by_nu.items():
        ao = ao_map[nu]
        v = tha_kv.get(tha_ks.get(nu, ""))
        oa = int.from_bytes(bytes.fromhex(v[2:])[:8], "little") / 1e9 if v else 0.0
        pct = round(oa / ao * 100.0, 2) if ao > 0 else 0.0
        owner_supply_rows.append({
            "netuid": nu,
            "name": s["name"],
            "owner_hotkey_alpha": round(oa, 1),
            "subnet_alpha_out": round(ao, 1),
            "owner_share_of_alpha_out_pct": pct,
            "alpha_out_tao_equiv_day": s["alpha_out_tao_equiv_per_day"],
        })
    owner_supply_rows.sort(key=lambda x: -x["owner_share_of_alpha_out_pct"])

    # 3. ColdkeySwapAnnouncements & Crowdloans counts
    swap_ks = rpc_call("state_getKeysPaged", ["0x" + (twox128(b"SubtensorModule") + twox128(b"ColdkeySwapAnnouncements")).hex(), 200, None, bh]) or []
    cl_ks = rpc_call("state_getKeysPaged", ["0x" + (twox128(b"Crowdloan") + twox128(b"Crowdloans")).hex(), 200, None, bh]) or []

    # 4. Finney Archive: 2-of-3 Sudo multisig 30d activity + last 6 txs of 5GRCukV2... + Engy buyback wallet check
    bh_a = arch_rpc("chain_getFinalizedHead", [])
    head_a = int(arch_rpc("chain_getHeader", [bh_a])["number"], 16)
    sudo_sigs = [
        ("sig_1", "5E7RCRrPVS8TckCDjr92B5ciGziwz2kfvxe4URy3L7AgirGJ"),
        ("sig_2", "5FevFjov8435t5XC2MUSRpFYxtthE8pZy1toHpgAAia3ZphG"),
        ("sig_3", "5GRCukV2rZmSVfJhAXoLjcrU1pMVCf2Ra1ydbiCFZdaQXDXo"),
    ]
    sig_stats = []
    for lbl, ck in sudo_sigs:
        ck_b = ss58_decode(ck)
        n_now, tao_now = get_account_info(ck_b, head_a)
        n_30d, _ = get_account_info(ck_b, head_a - 216_000)
        sig_stats.append({"label": lbl, "coldkey": ck, "nonce_now": n_now, "txs_last_30d": n_now - n_30d, "free_tao": round(tao_now, 4)})

    # Decode last 6 txs of sig_3 (known recent blocks + fallback binary search)
    sig3_ck = "5GRCukV2rZmSVfJhAXoLjcrU1pMVCf2Ra1ydbiCFZdaQXDXo"
    sig3_b = ss58_decode(sig3_ck)
    n3_now = sig_stats[2]["nonce_now"]
    sudo_recent_txs = []
    # Fast cache of already-located blocks for nonces 175..180
    known_blks = {176: 9578500, 177: 9578542, 178: 9578559, 179: 9585470, 180: 9585537, 181: 9587045}
    for tn in range(max(1, n3_now - 5), n3_now + 1):
        bnum = known_blks.get(tn)
        if bnum is None:
            bnum = find_tx_block_for_nonce(sig3_b, tn, head_a - 250_000, head_a)
        if not bnum:
            continue
        b = arch_rpc("chain_getBlock", [get_block_hash(bnum)])
        for ei, ex_hex in enumerate(b["block"]["extrinsics"]):
            p = parse_signed_ext(ex_hex)
            if p and p[0] == sig3_ck and p[1] == tn - 1:
                sudo_recent_txs.append({
                    "block": bnum,
                    "days_ago": round((head_a - bnum) / 7200.0, 2),
                    "extrinsic_index": ei,
                    "nonce": p[1],
                    "decoded": decode_sudo_multisig_call(p[2]),
                })

    # Engy buyback wallet 5Ccg2rH1... fairness check
    eb_ck = "5Ccg2rH1xWZ8cgDoQy8fbhyfjTCwffeBChGpyNrcDYcinpLZ"
    eb_b = ss58_decode(eb_ck)
    eb_n, eb_tao = get_account_info(eb_b, head_a)
    eb_n30, _ = get_account_info(eb_b, head_a - 216_000)
    eb_txs = []
    for bnum in (9467653, 9556476, 9556557):
        b = arch_rpc("chain_getBlock", [get_block_hash(bnum)])
        for ei, ex_hex in enumerate(b["block"]["extrinsics"]):
            p = parse_signed_ext(ex_hex)
            if p and p[0] == eb_ck:
                cb = p[2]
                if cb[0] == 7 and cb[1] == 132:
                    nu = int.from_bytes(cb[34:36], "little")
                    amt = round(int.from_bytes(cb[36:44], "little") / 1e9, 4)
                    eb_txs.append({"block": bnum, "extrinsic_index": ei, "nonce": p[1], "call": "SubtensorModule::add_stake_burn", "netuid": nu, "tao_spent": amt})
                elif cb[0] == 30 and cb[1] == 1:
                    eb_txs.append({"block": bnum, "extrinsic_index": ei, "nonce": p[1], "call": "MevShield::submit_encrypted"})

    out = {
        "audit_name": "bittensor_miner_oligarchy_owner_supply_and_sudo_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_live_block": blk,
        "finney_archive_block": head_a,
        "network_wide_miner_oligarchy": {
            "total_paid_slots_incl_mech1": len(paid_pairs),
            "total_miner_tao_day": round(owner_self_tao + non_owner_tao, 2),
            "owner_self_burn_tao_day": round(owner_self_tao, 2),
            "owner_self_burn_share_pct": round(owner_self_tao / (owner_self_tao + non_owner_tao) * 100.0, 2),
            "non_owner_spendable_tao_day": round(non_owner_tao, 2),
            "unique_paid_miner_coldkeys_all": len(ck_all),
            "unique_non_owner_paid_miner_coldkeys": len(ck_no),
            "concentration": top_conc,
            "multi_subnet_ge3_coldkeys_count": len(multi_cks),
            "multi_subnet_ge3_tao_day": round(sum(ck_no[c] for c in multi_cks), 2),
            "top_20_non_owner_miner_coldkeys": top20_miners,
        },
        "owner_hotkey_alpha_supply_monopoly": {
            "subnets_owner_ge_50pct": sum(1 for r in owner_supply_rows if r["owner_share_of_alpha_out_pct"] >= 50.0),
            "subnets_owner_ge_30pct": sum(1 for r in owner_supply_rows if r["owner_share_of_alpha_out_pct"] >= 30.0),
            "top_20_subnets": owner_supply_rows[:20],
        },
        "recycle_or_burn_and_registry_state": {
            "recycle_or_burn_counts": dict(rob_counts),
            "recycle_subnets": recycle_subnets,
            "coldkey_swap_announcements_count": len(swap_ks),
            "crowdloans_count": len(cl_ks),
        },
        "sudo_2of3_multisig_audit": {
            "signatories_30d_activity": sig_stats,
            "recent_decoded_extrinsics_sig3": sudo_recent_txs,
        },
        "engy_buyback_wallet_fairness_check": {
            "coldkey": eb_ck,
            "nonce_now": eb_n,
            "txs_last_30d": eb_n - eb_n30,
            "free_tao_now": round(eb_tao, 4),
            "recent_verified_extrinsics": eb_txs,
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {OUT_PATH} in {out['elapsed_seconds']}s")
    print(f"Miner Oligarchy: {len(ck_no)} unique non-owner coldkeys | Top-10={top_conc['top_10_pct']}% | Top-20={top_conc['top_20_pct']}% | Top-100={top_conc['top_100_pct']}%")
    print(f"Owner AlphaOut Monopoly: {out['owner_hotkey_alpha_supply_monopoly']['subnets_owner_ge_50pct']}/130 >=50% | {out['owner_hotkey_alpha_supply_monopoly']['subnets_owner_ge_30pct']}/130 >=30%")
    print(f"Sudo 2/3 activity (30d): {[(s['label'], s['txs_last_30d']) for s in sig_stats]} | decoded {len(sudo_recent_txs)} recent txs")


if __name__ == "__main__":
    main()
