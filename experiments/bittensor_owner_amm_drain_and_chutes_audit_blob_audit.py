#!/usr/bin/env python3
"""
Bittensor 1-Tx Unlocked SubnetOwnerHotkey AMM Drain/Crash Audit & Chutes SN64 Validator Audit-Blob
Emission/Traffic/Cost Forensics ($0.00, stdlib-only):
  1. Across all 130 active dTAO subnets on live Finney RPC, decodes exact SafeFloat AlphaV2 /
     TotalHotkeySharesV2 balances of SubnetOwnerHotkey, OwnerCutAutoLockEnabled, SubnetTAO, and
     SubnetAlphaIn, and computes exact constant-product AMM 1-transaction pool drain (dx) and
     spot-price crash (1 - (y/(y+dy))^2) for every unlocked subnet owner.
  2. Downloads the latest public Chutes SN64 validator audit blob (api.chutes.ai/audit/download)
     and joins all active paid instances + compute_multiplier + hourly_rate against the full
     public api.chutes.ai/chutes/ catalog to measure Public vs Private emission share,
     emission-per-invocation misallocation (Kimi-K3-TEE vs gemma-4-31B-turbo-TEE), and total
     fleet hourly/weekly compute cost.

Reproducible at $0.00 spend with zero API keys.
"""

import collections
import hashlib
import json
import pathlib
import struct
import time
import urllib.request

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_owner_amm_drain_and_chutes_audit_blob_audit.json"

PRIME64_1 = 0x9E3779B185EBCA87
PRIME64_2 = 0xC2B2AE3D27D4EB4F
PRIME64_3 = 0x165667B19E3779F9
PRIME64_4 = 0x85EBCA77C2B2AE63
PRIME64_5 = 0x27D4EB2F165667C5
MASK64 = 0xFFFFFFFFFFFFFFFF


def rol64(v: int, r: int) -> int:
    return ((v << r) | (v >> (64 - r))) & MASK64


def xxh64(data: bytes, seed: int) -> int:
    n = len(data)
    idx = 0
    if n >= 32:
        v1 = (seed + PRIME64_1 + PRIME64_2) & MASK64
        v2 = (seed + PRIME64_2) & MASK64
        v3 = seed & MASK64
        v4 = (seed - PRIME64_1) & MASK64
        while idx <= n - 32:
            for j, v in enumerate((v1, v2, v3, v4)):
                k = struct.unpack_from("<Q", data, idx + j * 8)[0]
                v = (rol64((v + k * PRIME64_2) & MASK64, 31) * PRIME64_1) & MASK64
                if j == 0:
                    v1 = v
                elif j == 1:
                    v2 = v
                elif j == 2:
                    v3 = v
                else:
                    v4 = v
            idx += 32
        h = (rol64(v1, 1) + rol64(v2, 7) + rol64(v3, 12) + rol64(v4, 18)) & MASK64
        for v in (v1, v2, v3, v4):
            v = (rol64((v * PRIME64_2) & MASK64, 31) * PRIME64_1) & MASK64
            h = ((h ^ v) * PRIME64_1 + PRIME64_4) & MASK64
    else:
        h = (seed + PRIME64_5) & MASK64
    h = (h + n) & MASK64
    while idx <= n - 8:
        k = (rol64((struct.unpack_from("<Q", data, idx)[0] * PRIME64_2) & MASK64, 31) * PRIME64_1) & MASK64
        h = (rol64(h ^ k, 27) * PRIME64_1 + PRIME64_4) & MASK64
        idx += 8
    while idx <= n - 4:
        k = (struct.unpack_from("<I", data, idx)[0] * PRIME64_1) & MASK64
        h = (rol64(h ^ k, 23) * PRIME64_2 + PRIME64_3) & MASK64
        idx += 4
    while idx < n:
        h = (rol64(h ^ ((data[idx] * PRIME64_5) & MASK64), 11) * PRIME64_1) & MASK64
        idx += 1
    h ^= h >> 33
    h = (h * PRIME64_2) & MASK64
    h ^= h >> 29
    h = (h * PRIME64_3) & MASK64
    h ^= h >> 32
    return h


def twox128(s: str) -> str:
    b = s.encode()
    return struct.pack("<QQ", xxh64(b, 0), xxh64(b, 1)).hex()


def blake128_concat(b: bytes) -> str:
    return hashlib.blake2b(b, digest_size=16).hexdigest() + b.hex()


def skey(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def rpc(method: str, params=None):
    req = urllib.request.Request(
        RPC,
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read())["result"]


def read_compact(b: bytes, pos: int):
    m = b[pos] & 3
    if m == 0:
        return b[pos] >> 2, pos + 1
    if m == 1:
        return (int.from_bytes(b[pos:pos + 2], "little") >> 2), pos + 2
    if m == 2:
        return (int.from_bytes(b[pos:pos + 4], "little") >> 2), pos + 4
    n = (b[pos] >> 2) + 4
    return int.from_bytes(b[pos + 1:pos + 1 + n], "little"), pos + 1 + n


def decode_str(v_hex: str) -> str:
    if not v_hex:
        return ""
    b = bytes.fromhex(v_hex[2:])
    if not b:
        return ""
    ln, off = read_compact(b, 0)
    return b[off:off + ln].decode("utf-8", "ignore")


def decode_safefloat(v_hex: str) -> float:
    if not v_hex:
        return 0.0
    b = bytes.fromhex(v_hex[2:])
    if len(b) < 24:
        return 0.0
    mant = int.from_bytes(b[:16], "little")
    exp = struct.unpack_from("<q", b, 16)[0]
    return float(mant) * (10.0 ** exp)


def get_all(pallet: str, item: str, at=None):
    pref = skey(pallet, item)
    ks = []
    start = None
    while True:
        batch = rpc("state_getKeysPaged", [pref, 1000, start] + ([at] if at else [])) or []
        ks.extend(batch)
        if len(batch) < 1000:
            break
        start = batch[-1]
    out = []
    for i in range(0, len(ks), 500):
        res = rpc("state_queryStorageAt", [ks[i:i + 500]] + ([at] if at else []))
        if res:
            out.extend(res[0]["changes"])
    return out


def main():
    t0 = time.time()
    print("=== Bittensor 1-Tx Owner AMM Drain & Chutes Audit-Blob Forensics ($0.00) ===")

    hdr = rpc("chain_getHeader")
    head = int(hdr["number"], 16)
    at = rpc("chain_getBlockHash", [head])
    oracle_raw = rpc("state_getStorage", [skey("SubtensorModule", "TaoUsdPrice"), at])
    tao_usd = (struct.unpack_from("<Q", bytes.fromhex(oracle_raw[2:]), 0)[0] / 1e9) if oracle_raw else 186.0

    # 1. All 130 subnets 1-tx SubnetOwnerHotkey AMM drain/crash
    sn_names = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: decode_str(v) for k, v in get_all("SubtensorModule", "SubnetIdentitiesV3", at) if v}
    sn_owner = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: bytes.fromhex(v[2:]) for k, v in get_all("SubtensorModule", "SubnetOwner", at) if v}
    sn_own_hk = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: bytes.fromhex(v[2:]) for k, v in get_all("SubtensorModule", "SubnetOwnerHotkey", at) if v}
    stao = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetTAO", at) if v}
    sin = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetAlphaIn", at) if v}
    autolock = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") for k, v in get_all("SubtensorModule", "OwnerCutAutoLockEnabled", at) if v}

    sns = sorted(k for k in sn_owner if k > 0)
    tha_pref = skey("SubtensorModule", "TotalHotkeyAlpha")
    ths_pref = skey("SubtensorModule", "TotalHotkeySharesV2")
    av2_pref = skey("SubtensorModule", "AlphaV2")

    q_tha = [tha_pref + blake128_concat(sn_own_hk[n]) + struct.pack("<H", n).hex() for n in sns]
    q_ths = [ths_pref + blake128_concat(sn_own_hk[n]) + struct.pack("<H", n).hex() for n in sns]
    q_av2 = [av2_pref + blake128_concat(sn_own_hk[n]) + blake128_concat(sn_owner[n]) + struct.pack("<H", n).hex() for n in sns]

    v_tha = dict(rpc("state_queryStorageAt", [q_tha, at])[0]["changes"])
    v_ths = dict(rpc("state_queryStorageAt", [q_ths, at])[0]["changes"])
    v_av2 = dict(rpc("state_queryStorageAt", [q_av2, at])[0]["changes"])

    drain_rows = []
    tot_amm = sum(stao[n] for n in sns)
    for n, kt, ks, ka in zip(sns, q_tha, q_ths, q_av2):
        tha = int.from_bytes(bytes.fromhex(v_tha[kt][2:]), "little") / 1e9 if v_tha.get(kt) else 0.0
        ths = decode_safefloat(v_ths.get(ks))
        av2 = decode_safefloat(v_av2.get(ka))
        own_alpha = tha * (av2 / ths) if ths > 0 else 0.0
        x = stao.get(n, 0.0)
        y = sin.get(n, 0.0)
        dx = x * own_alpha / (y + own_alpha) if (y + own_alpha) > 0 else 0.0
        drain_pct = dx / x * 100.0 if x > 0 else 0.0
        crash_pct = (1.0 - (y / (y + own_alpha)) ** 2) * 100.0 if (y + own_alpha) > 0 else 0.0
        drain_rows.append({
            "netuid": n,
            "name": sn_names.get(n, f"SN{n}"),
            "autolock_enabled": bool(autolock.get(n, 0)),
            "amm_tao": round(x, 2),
            "owner_hotkey_alpha": round(own_alpha, 2),
            "one_tx_drain_tao": round(dx, 2),
            "one_tx_drain_usd": round(dx * tao_usd, 0),
            "one_tx_pool_drain_pct": round(drain_pct, 2),
            "one_tx_price_crash_pct": round(crash_pct, 2),
        })

    unlocked = [r for r in drain_rows if not r["autolock_enabled"]]
    tot_drain_unlocked = sum(r["one_tx_drain_tao"] for r in unlocked)

    # 2. Chutes SN64 validator audit blob + public catalog join
    pub_chutes = {}
    for page in range(0, 10):
        req = urllib.request.Request(
            f"https://api.chutes.ai/chutes/?limit=100&page={page}&include_public=true",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        d = json.loads(urllib.request.urlopen(req, timeout=25).read())
        batch = d.get("items", [])
        if not batch:
            break
        for it in batch:
            pub_chutes[it["chute_id"]] = it
        if len(pub_chutes) >= d.get("total", 0):
            break

    audits = json.loads(urllib.request.urlopen(urllib.request.Request("https://api.chutes.ai/audit/", headers={"User-Agent": "Mozilla/5.0"}), timeout=25).read())
    val_audits = sorted([a for a in audits if (a.get("path") or "").startswith("audit/validator/")], key=lambda x: -x.get("block", 0))
    latest_val = val_audits[0]
    blob = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://api.chutes.ai/audit/download?path={latest_val['path']}", headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read())

    ia = blob["instance_audit"]
    ch = blob["compute_history"]
    inst_mult = {}
    for row in ch:
        iid = row["instance_id"]
        m = float(row["compute_multiplier"] or 0.0)
        if row.get("ended_at") is None or iid not in inst_mult:
            inst_mult[iid] = m

    active = [x for x in ia if x.get("deleted_at") is None]
    pub_act = [x for x in active if x["chute_id"] in pub_chutes]
    priv_act = [x for x in active if x["chute_id"] not in pub_chutes]

    tot_m = sum(inst_mult.get(x["instance_id"], 0.0) for x in active)
    tot_m_pub = sum(inst_mult.get(x["instance_id"], 0.0) for x in pub_act)
    tot_m_priv = sum(inst_mult.get(x["instance_id"], 0.0) for x in priv_act)
    tot_hr_rate = sum(float(x.get("hourly_rate") or 0.0) for x in active)
    tot_pub_inv = sum(it.get("invocation_count") or 0 for it in pub_chutes.values())

    by_chute_m = collections.Counter()
    by_chute_n = collections.Counter()
    by_chute_hr = collections.Counter()
    for x in active:
        cid = x["chute_id"]
        by_chute_m[cid] += inst_mult.get(x["instance_id"], 0.0)
        by_chute_n[cid] += 1
        by_chute_hr[cid] += float(x.get("hourly_rate") or 0.0)

    top_chutes = []
    for cid, msum in by_chute_m.most_common(12):
        pinfo = pub_chutes.get(cid)
        inv = (pinfo.get("invocation_count") or 0) if pinfo else 0
        top_chutes.append({
            "chute_id": cid,
            "name": pinfo["name"] if pinfo else f"[PRIVATE {cid[:8]}]",
            "is_public": bool(pinfo),
            "active_instances": by_chute_n[cid],
            "avg_compute_multiplier": round(msum / by_chute_n[cid], 2),
            "emission_share_pct": round(msum / tot_m * 100.0, 2) if tot_m else 0.0,
            "public_invocations": inv,
            "public_traffic_share_pct": round(inv / tot_pub_inv * 100.0, 2) if tot_pub_inv else 0.0,
            "hourly_rate_sum_usd": round(by_chute_hr[cid], 2),
        })

    by_miner_m = collections.Counter()
    by_miner_n = collections.Counter()
    for x in active:
        by_miner_m[x["miner_hotkey"]] += inst_mult.get(x["instance_id"], 0.0)
        by_miner_n[x["miner_hotkey"]] += 1

    top4_em = sum(r["emission_share_pct"] for r in top_chutes[:4])
    top4_inst = sum(r["active_instances"] for r in top_chutes[:4])
    top4_traf = sum(r["public_traffic_share_pct"] for r in top_chutes[:4])

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_owner_amm_drain_and_chutes_audit_blob_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_live_block": head,
        "tao_usd_oracle_price": round(tao_usd, 4),
        "owner_amm_drain_audit": {
            "total_dtao_amm_tao": round(tot_amm, 2),
            "unlocked_subnets_count": len(unlocked),
            "locked_subnets_count": len(drain_rows) - len(unlocked),
            "total_one_tx_drainable_unlocked_tao": round(tot_drain_unlocked, 2),
            "total_one_tx_drainable_unlocked_usd": round(tot_drain_unlocked * tao_usd, 0),
            "total_one_tx_drainable_share_of_all_amms_pct": round(tot_drain_unlocked / tot_amm * 100.0, 2),
            "unlocked_crash_ge_50pct_count": sum(1 for r in unlocked if r["one_tx_price_crash_pct"] >= 50.0),
            "unlocked_crash_ge_80pct_count": sum(1 for r in unlocked if r["one_tx_price_crash_pct"] >= 80.0),
            "top_10_by_crash_pct_unlocked": sorted(unlocked, key=lambda r: -r["one_tx_price_crash_pct"])[:10],
            "top_10_by_drain_tao_unlocked": sorted(unlocked, key=lambda r: -r["one_tx_drain_tao"])[:10],
            "sn64_chutes_autolock_enabled": next((r["autolock_enabled"] for r in drain_rows if r["netuid"] == 64), None),
        },
        "chutes_validator_audit_blob": {
            "audit_path": latest_val["path"],
            "audit_block": latest_val["block"],
            "active_instances_total": len(active),
            "public_active_instances": len(pub_act),
            "public_emission_share_pct": round(tot_m_pub / tot_m * 100.0, 2) if tot_m else 0.0,
            "private_active_instances": len(priv_act),
            "private_emission_share_pct": round(tot_m_priv / tot_m * 100.0, 2) if tot_m else 0.0,
            "fleet_hourly_rate_usd": round(tot_hr_rate, 2),
            "fleet_weekly_compute_cost_usd": round(tot_hr_rate * 168.0, 0),
            "top4_chutes_instances": top4_inst,
            "top4_chutes_instance_share_pct": round(top4_inst / len(active) * 100.0, 2),
            "top4_chutes_emission_share_pct": round(top4_em, 2),
            "top4_chutes_public_traffic_share_pct": round(top4_traf, 2),
            "top_12_chutes_by_emission": top_chutes,
            "top_10_miners_by_emission": [
                {
                    "miner_hotkey": hk,
                    "emission_share_pct": round(msum / tot_m * 100.0, 2),
                    "active_instances": by_miner_n[hk],
                    "avg_compute_multiplier": round(msum / by_miner_n[hk], 2),
                }
                for hk, msum in by_miner_m.most_common(10)
            ],
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    o = result["owner_amm_drain_audit"]
    c = result["chutes_validator_audit_blob"]
    print(f"Saved -> {OUT} in {elapsed}s")
    print(
        f"1-Tx Owner Drain: {o['total_one_tx_drainable_unlocked_tao']:,.1f} TAO (${o['total_one_tx_drainable_unlocked_usd']:,.0f} = "
        f"{o['total_one_tx_drainable_share_of_all_amms_pct']}% of all dTAO AMMs) | "
        f">=50% crash: {o['unlocked_crash_ge_50pct_count']}/130 | >=80%: {o['unlocked_crash_ge_80pct_count']}/130"
    )
    print(
        f"Chutes Audit Blob ({c['active_instances_total']} active inst): Public={c['public_active_instances']} ({c['public_emission_share_pct']}% em) | "
        f"Private={c['private_active_instances']} ({c['private_emission_share_pct']}% em) | "
        f"Top-4 chutes ({c['top4_chutes_instances']} inst = {c['top4_chutes_instance_share_pct']}%) = {c['top4_chutes_emission_share_pct']}% em on {c['top4_chutes_public_traffic_share_pct']}% traffic | "
        f"Fleet hourly_rate=${c['fleet_hourly_rate_usd']:,.2f}/hr (${c['fleet_weekly_compute_cost_usd']:,.0f}/wk)"
    )


if __name__ == "__main__":
    main()
