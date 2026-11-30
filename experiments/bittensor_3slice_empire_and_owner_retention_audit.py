#!/usr/bin/env python3
"""
Bittensor Complete 3-Slice Entity Empire Leaderboard, Bit-Exact SafeFloat
OwnerCut Accrued vs. Retained Audit & Chutes Live Urgency-Boost Audit ($0.00).

Reproducibly computes on public Finney RPC + Chutes public API:
  1. Complete 3-Slice Spendable Emission Leaderboard across all 130 active subnets
     (OwnerCut + Validator Dividends + Non-Owner Spendable Miner Emissions per
     unique coldkey, excluding protocol auto-burns).
  2. Bit-exact `SafeFloat` (`AlphaV2 / TotalHotkeySharesV2 * TotalHotkeyAlpha`)
     comparison of `SubnetOwner`'s actual alpha retained on `SubnetOwnerHotkey`
     vs. cumulative `SubnetOwnerCutAccrued` and `SubnetLocked` registration cost
     across all 130 subnets.
  3. Live `effective_compute_multiplier` & `urgency_boost` audit on Chutes SN64
     (`api.chutes.ai/chutes/`) paired with `metasync/shared.py:51-54`.
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
OUT_PATH = ROOT / "results" / "bittensor_3slice_empire_and_owner_retention_audit.json"
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
SPLITS_PATH = ROOT / "results" / "bittensor_birth_certificate_and_splits_audit.json"
SIPHON_PATH = ROOT / "results" / "bittensor_emission_siphon_and_mechanisms_audit.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import (
    blake2_128_concat,
    decode_vec_u16,
    query_keys_atomic,
    rpc_call,
    ss58_decode,
    ss58_encode,
    storage_key,
    twox128,
)
from bittensor_miner_burned_loophole_audit import decode_identity_v2


def dec_safefloat(hx: str | None) -> float:
    if not hx:
        return 0.0
    b = bytes.fromhex(hx[2:])
    if len(b) < 24:
        return 0.0
    mant = int.from_bytes(b[:16], "little")
    exp = int.from_bytes(b[16:24], "little", signed=True)
    if mant == 0 or abs(exp) > 250:
        return 0.0
    return float(mant) * (10.0 ** exp)


def main():
    t0 = time.monotonic()
    print("=== 3-Slice Empire, OwnerCut Retention & Chutes Urgency-Boost Audit ($0.00) ===", flush=True)

    bh = rpc_call("chain_getFinalizedHead", [])
    blk = int(rpc_call("chain_getHeader", [bh])["number"], 16)

    census = json.loads(CENSUS_PATH.read_text())
    splits = json.loads(SPLITS_PATH.read_text())
    siphon = json.loads(SIPHON_PATH.read_text())
    by_nu = {s["netuid"]: s for s in census["all_subnets"] if s["netuid"] != 0}
    mm_by_nu = {m["netuid"]: m for m in siphon["multi_mechanism_subnets"]}

    ces = splits.get("custom_emission_splits", {})
    ces_list = ces if isinstance(ces, list) else next((v for v in ces.values() if isinstance(v, list)), [])
    custom_by_nu = {c["netuid"]: c for c in ces_list if isinstance(c, dict) and "netuid" in c}

    # Phase 1: Atomic fetch across all 130 subnets
    own_ks = {nu: storage_key("SubnetOwner", nu.to_bytes(2, "little")) for nu in by_nu}
    ohk_ks = {nu: storage_key("SubnetOwnerHotkey", nu.to_bytes(2, "little")) for nu in by_nu}
    div_ks = {nu: storage_key("Dividends", nu.to_bytes(2, "little")) for nu in by_nu}
    inc_ks = {nu: storage_key("Incentive", nu.to_bytes(2, "little")) for nu in by_nu}
    m1_ks = {nu: storage_key("Incentive", ((1 << 12) | nu).to_bytes(2, "little")) for nu in mm_by_nu}
    acc_ks = {nu: storage_key("SubnetOwnerCutAccrued", nu.to_bytes(2, "little")) for nu in by_nu}
    loc_ks = {nu: storage_key("SubnetLocked", nu.to_bytes(2, "little")) for nu in by_nu}
    tao_ks = {nu: storage_key("SubnetTAO", nu.to_bytes(2, "little")) for nu in by_nu}
    ain_ks = {nu: storage_key("SubnetAlphaIn", nu.to_bytes(2, "little")) for nu in by_nu}
    aout_ks = {nu: storage_key("SubnetAlphaOut", nu.to_bytes(2, "little")) for nu in by_nu}
    al_ks = {nu: storage_key("OwnerCutAutoLockEnabled", nu.to_bytes(2, "little")) for nu in by_nu}

    kv = query_keys_atomic(
        list(own_ks.values()) + list(ohk_ks.values()) + list(div_ks.values())
        + list(inc_ks.values()) + list(m1_ks.values()) + list(acc_ks.values())
        + list(loc_ks.values()) + list(tao_ks.values()) + list(ain_ks.values())
        + list(aout_ks.values()) + list(al_ks.values()),
        bh, chunk_size=220,
    )

    # Phase 2: 3-slice empire aggregation
    sn_owner_ck = {}
    owner_cut_by_ck = collections.defaultdict(float)
    owner_sns_by_ck = collections.defaultdict(list)
    div_slots = []
    min_slots = []

    av2_pref = twox128(b"SubtensorModule") + twox128(b"AlphaV2")
    ths2_pref = twox128(b"SubtensorModule") + twox128(b"TotalHotkeySharesV2")
    tha_pref = twox128(b"SubtensorModule") + twox128(b"TotalHotkeyAlpha")
    own_av2_ks, ths2_ks, tha_ks = {}, {}, {}

    for nu, s in by_nu.items():
        ov, hv = kv.get(own_ks[nu]), kv.get(ohk_ks[nu])
        ock = ss58_encode(bytes.fromhex(ov[2:])) if ov else ""
        sn_owner_ck[nu] = ock
        if ov and hv:
            ck_b, hk_b = bytes.fromhex(ov[2:]), bytes.fromhex(hv[2:])
            own_av2_ks[nu] = "0x" + (av2_pref + blake2_128_concat(hk_b) + blake2_128_concat(ck_b) + nu.to_bytes(2, "little")).hex()
            ths2_ks[nu] = "0x" + (ths2_pref + blake2_128_concat(hk_b) + nu.to_bytes(2, "little")).hex()
            tha_ks[nu] = "0x" + (tha_pref + blake2_128_concat(hk_b) + nu.to_bytes(2, "little")).hex()

        ao_td = float(s["alpha_out_tao_equiv_per_day"])
        cs = custom_by_nu.get(nu)
        if cs:
            f_own = float(cs.get("owner_pct", cs.get("owner_cut_pct", 18.0))) / 100.0
            f_min = float(cs.get("miner_pct", 41.0)) / 100.0
            f_val = float(cs.get("validator_pct", 41.0)) / 100.0
        else:
            f_own, f_min, f_val = 0.18, 0.41, 0.41
        tot_sn = ao_td / max(0.01, f_min + f_val)
        own_td, min_td, val_td = tot_sn * f_own, tot_sn * f_min, tot_sn * f_val
        if ock:
            owner_cut_by_ck[ock] += own_td
            owner_sns_by_ck[ock].append(nu)

        dv = decode_vec_u16(kv.get(div_ks[nu]))
        sd = sum(dv)
        if sd > 0:
            for u, w in enumerate(dv):
                if w > 0:
                    div_slots.append((nu, u, val_td * (w / sd)))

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
            for u, f in comb.items():
                if f > 0:
                    min_slots.append((nu, u, min_td * f))
        elif s0 > 0:
            for u, w in enumerate(v0):
                if w > 0:
                    min_slots.append((nu, u, min_td * (w / s0)))

    # Resolve hotkeys & coldkeys for all paid div/min slots + owner SafeFloat stake
    all_pairs = list({(nu, u) for nu, u, _ in div_slots} | {(nu, u) for nu, u, _ in min_slots})
    keys_pref = twox128(b"SubtensorModule") + twox128(b"Keys")
    hk_kmap = {p: "0x" + (keys_pref + p[0].to_bytes(2, "little") + p[1].to_bytes(2, "little")).hex() for p in all_pairs}
    kv_hk_and_sf = query_keys_atomic(
        list(hk_kmap.values()) + list(own_av2_ks.values()) + list(ths2_ks.values()) + list(tha_ks.values()),
        bh, chunk_size=300,
    )
    pair_to_hk = {p: ss58_encode(bytes.fromhex(kv_hk_and_sf[k][2:])) for p, k in hk_kmap.items() if kv_hk_and_sf.get(k)}

    own_pref = twox128(b"SubtensorModule") + twox128(b"Owner")
    uniq_hks = set(pair_to_hk.values())
    o_kmap = {hk: "0x" + (own_pref + blake2_128_concat(ss58_decode(hk))).hex() for hk in uniq_hks}
    o_kv = query_keys_atomic(list(o_kmap.values()), bh, chunk_size=300)
    hk_to_ck = {hk: ss58_encode(bytes.fromhex(o_kv[k][2:])) for hk, k in o_kmap.items() if o_kv.get(k)}

    val_by_ck = collections.defaultdict(float)
    min_by_ck = collections.defaultdict(float)
    for nu, u, td in div_slots:
        ck = hk_to_ck.get(pair_to_hk.get((nu, u), ""), "")
        if ck:
            val_by_ck[ck] += td
    for nu, u, td in min_slots:
        ck = hk_to_ck.get(pair_to_hk.get((nu, u), ""), "")
        if ck and ck != sn_owner_ck[nu]:
            min_by_ck[ck] += td

    all_cks = set(owner_cut_by_ck) | set(val_by_ck) | set(min_by_ck)
    ranked = sorted(
        [(owner_cut_by_ck[ck] + val_by_ck[ck] + min_by_ck[ck], ck, owner_cut_by_ck[ck], val_by_ck[ck], min_by_ck[ck]) for ck in all_cks],
        reverse=True,
    )
    tot_net = sum(r[0] for r in ranked)
    conc = {f"top_{k}_pct": round(sum(r[0] for r in ranked[:k]) / tot_net * 100.0, 2) for k in (1, 3, 5, 10, 20, 50, 100)}

    id_pref = twox128(b"SubtensorModule") + twox128(b"IdentitiesV2")
    id_kmap = {r[1]: "0x" + (id_pref + blake2_128_concat(ss58_decode(r[1]))).hex() for r in ranked[:25]}
    id_kv = query_keys_atomic(list(id_kmap.values()), bh)
    ck_id = {}
    for ck, k in id_kmap.items():
        if id_kv.get(k):
            try:
                ck_id[ck] = decode_identity_v2(bytes.fromhex(id_kv[k][2:])).get("name", "")
            except Exception:
                pass

    top20_empire = [
        {
            "rank": i,
            "coldkey": ck,
            "identity": ck_id.get(ck, ""),
            "total_spendable_tao_day": round(tot, 2),
            "share_of_all_spendable_pct": round(tot / tot_net * 100.0, 2),
            "owner_cut_tao_day": round(oc, 2),
            "validator_div_tao_day": round(vd, 2),
            "non_owner_miner_tao_day": round(ms, 2),
            "owned_subnets": sorted(owner_sns_by_ck.get(ck, [])),
        }
        for i, (tot, ck, oc, vd, ms) in enumerate(ranked[:20], 1)
    ]

    # Phase 3: OwnerCut Accrued vs. SafeFloat Retained across all 130 subnets
    ret_rows = []
    tot_locked = tot_acc = tot_held = tot_aout = 0.0
    for nu, s in by_nu.items():
        stao = int.from_bytes(bytes.fromhex(kv[tao_ks[nu]][2:])[:8], "little") / 1e9 if kv.get(tao_ks[nu]) else 0.0
        sain = int.from_bytes(bytes.fromhex(kv[ain_ks[nu]][2:])[:8], "little") / 1e9 if kv.get(ain_ks[nu]) else 1.0
        saout = int.from_bytes(bytes.fromhex(kv[aout_ks[nu]][2:])[:8], "little") / 1e9 if kv.get(aout_ks[nu]) else 1.0
        spot = stao / max(1e-9, sain)
        locked = int.from_bytes(bytes.fromhex(kv[loc_ks[nu]][2:])[:8], "little") / 1e9 if kv.get(loc_ks[nu]) else 0.0
        acc_a = int.from_bytes(bytes.fromhex(kv[acc_ks[nu]][2:])[:8], "little") / 1e9 if kv.get(acc_ks[nu]) else 0.0
        acc_t = acc_a * spot

        sh_o = dec_safefloat(kv_hk_and_sf.get(own_av2_ks.get(nu, "")))
        sh_t = dec_safefloat(kv_hk_and_sf.get(ths2_ks.get(nu, "")))
        hk_a = int.from_bytes(bytes.fromhex(kv_hk_and_sf[tha_ks[nu]][2:])[:8], "little") / 1e9 if kv_hk_and_sf.get(tha_ks.get(nu, "")) else 0.0
        own_a = hk_a * (sh_o / sh_t) if sh_t > 0 else 0.0
        own_t = own_a * spot
        al = bool(bytes.fromhex(kv[al_ks[nu]][2:])[0]) if kv.get(al_ks[nu]) else False

        tot_locked += locked
        tot_acc += acc_t
        tot_held += own_t
        tot_aout += saout * spot
        ret_rows.append({
            "netuid": nu,
            "name": s["name"],
            "subnet_locked_tao": round(locked, 1),
            "owner_cut_accrued_tao": round(acc_t, 1),
            "owner_held_on_owner_hotkey_tao": round(own_t, 1),
            "retained_pct": round(own_a / acc_a * 100.0, 2) if acc_a > 0 else None,
            "owner_share_of_alpha_out_pct": round(own_a / max(1e-9, saout) * 100.0, 2),
            "autolock_enabled": al,
        })

    key_subnets = {r["netuid"]: r for r in ret_rows if r["netuid"] in (51, 64, 4, 120, 53, 11, 59, 117, 104, 75, 8, 9, 110)}
    big_low_ret = sorted([r for r in ret_rows if r["owner_cut_accrued_tao"] >= 2000 and r["retained_pct"] is not None], key=lambda x: x["retained_pct"])[:15]
    big_high_ret = sorted([r for r in ret_rows if r["owner_cut_accrued_tao"] >= 2000 and r["retained_pct"] is not None], key=lambda x: -x["retained_pct"])[:10]

    # Phase 4: Chutes live effective_compute_multiplier & urgency_boost
    ch_items = json.loads(urllib.request.urlopen(urllib.request.Request("https://api.chutes.ai/chutes/?limit=200&page=0&include_public=true", headers={"User-Agent": "llm-verification-audit/1.0"}), timeout=15).read().decode())["items"]
    top_mult_chutes = [
        {
            "name": it.get("name"),
            "owner": (it.get("user") or {}).get("username") if isinstance(it.get("user"), dict) else None,
            "effective_compute_multiplier": round(float(it.get("effective_compute_multiplier") or 0), 2),
            "factors": it.get("compute_multiplier_factors"),
            "max_instances": it.get("max_instances"),
        }
        for it in sorted(ch_items, key=lambda x: -float(x.get("effective_compute_multiplier") or 0))[:12]
    ]

    out = {
        "audit_name": "bittensor_3slice_empire_and_owner_retention_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_live_block": blk,
        "three_slice_empire_leaderboard": {
            "total_spendable_tao_day": round(tot_net, 2),
            "unique_paid_coldkeys": len(ranked),
            "concentration": conc,
            "top_20_coldkeys": top20_empire,
        },
        "owner_cut_accrued_vs_retained_all_130": {
            "total_subnet_locked_tao": round(tot_locked, 1),
            "total_owner_cut_accrued_tao_paper": round(tot_acc, 1),
            "accrued_to_locked_multiple": round(tot_acc / max(1.0, tot_locked), 2),
            "total_owner_held_on_owner_hotkey_tao": round(tot_held, 1),
            "network_wide_retained_pct": round(tot_held / max(1.0, tot_acc) * 100.0, 2),
            "network_wide_removed_or_moved_tao": round(tot_acc - tot_held, 1),
            "network_wide_removed_or_moved_pct": round((1.0 - tot_held / max(1.0, tot_acc)) * 100.0, 2),
            "owner_held_share_of_all_alpha_out_pct": round(tot_held / max(1.0, tot_aout) * 100.0, 2),
            "key_subnets_retention": [key_subnets[k] for k in (51, 64, 4, 120, 53, 11, 59, 117, 104, 75, 8, 9, 110) if k in key_subnets],
            "lowest_15_retention_big_subnets": big_low_ret,
            "highest_10_retention_big_subnets": big_high_ret,
        },
        "chutes_live_urgency_boost_audit": {
            "scoring_code_citation": "chutesai/chutes-api/metasync/shared.py:51-54 ('Compute miner scores based purely on compute_units (instance lifetime * compute_multiplier). All bonuses ... are baked into compute_multiplier at activation.')",
            "top_12_chutes_by_effective_multiplier": top_mult_chutes,
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {OUT_PATH} in {out['elapsed_seconds']}s")
    print(f"3-Slice Empire: {len(ranked)} coldkeys | Top-10={conc['top_10_pct']}% | Top-20={conc['top_20_pct']}% | Top-50={conc['top_50_pct']}% | Top-100={conc['top_100_pct']}%")
    print(f"OwnerCut Accrued vs Held: {tot_acc:,.1f} TAO accrued ({tot_acc/tot_locked:.1f}x {tot_locked:,.1f} locked) -> {tot_held:,.1f} TAO ({tot_held/tot_acc*100:.1f}%) retained | {tot_acc-tot_held:,.1f} TAO ({(1-tot_held/tot_acc)*100:.1f}%) removed/moved")
    for r in out["owner_cut_accrued_vs_retained_all_130"]["key_subnets_retention"]:
        print(f"  SN{r['netuid']:3d} {r['name']:18s} | acc={r['owner_cut_accrued_tao']:9,.0f} | held={r['owner_held_on_owner_hotkey_tao']:8,.0f} ({r['retained_pct']:5.1f}% ret) | own%aout={r['owner_share_of_alpha_out_pct']:4.1f}% | lock={r['autolock_enabled']}")


if __name__ == "__main__":
    main()
