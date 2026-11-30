#!/usr/bin/env python3
"""
Zero-cost ($0.00) on-chain forensic audit of:
  1. 180-Day & 7-Day Macro L1 Organic Staking vs. Liquid Float Ledger:
     - Proves that net of the 172,001.44 TAO spec-459 solvency bailout mint into Root,
       organic TotalStake grew by just +8,725 TAO over 180 days (1.38% of 632,391 TAO organic
       emissions), while +623,666 TAO (98.62% of organic issuance) flooded into liquid unstaked
       float (3.67M -> 4.29M TAO) and dTAO Subnet AMMs contracted by -106,837 TAO.
     - Proves that in the last 7 days alone, TotalStake turned outright negative (-16,665 TAO)
       and Liquid Float expanded by +41,724 TAO (166.5% of 7-day L1 issuance) while Sudo
       executed 3 unilateral WASM runtime upgrades (spec 494 -> 497).
  2. Forensic Unmasking of the 7 TaoFlow Micro-Pool & Low-Liquidity Jackpots inside Top-20
     (SN92, SN26, SN116, SN113, SN36, SN35, SN58 — capturing ~24.9% of all SubnetTaoInEmission
     on just 0.50% of Subnet AMM TAO):
     - Decodes real SubnetIdentitiesV3 (via paged storage keys), Div Nakamoto, Owner Dividend %,
       CommitReveal, OwnerCutAutoLock, GammaSpent keys, and paper-alpha overhang ratios (up to 11.3x).

Uses only Python standard library + public opentensor archive RPC.
"""

import hashlib
import json
import os
import struct
import time
import urllib.request
from datetime import datetime, timezone

ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
OUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "results",
    "bittensor_180d_organic_float_and_taoflow_jackpots_audit.json",
)


def rpc(method: str, params=None):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for att in range(5):
        time.sleep(0.14)
        req = urllib.request.Request(ARCHIVE_RPC, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=35) as r:
                d = json.loads(r.read().decode())
                if "error" in d:
                    raise RuntimeError(str(d["error"]))
                return d["result"]
        except Exception:
            if att == 4:
                raise
            time.sleep(1.5 * (att + 1))


def xxhash64(data: bytes, seed: int = 0) -> int:
    P1 = 11400714785074694791
    P2 = 14029467366897019727
    P3 = 1609587929392839161
    P4 = 9650029242287828579
    P5 = 2870177450012600261
    M = 0xFFFFFFFFFFFFFFFF

    def rotl(x, r):
        return ((x << r) | (x >> (64 - r))) & M

    n = len(data)
    h = (seed + P5 + n) & M
    i = 0
    while i + 8 <= n:
        k = struct.unpack_from("<Q", data, i)[0]
        k = (k * P2) & M
        k = rotl(k, 31)
        k = (k * P1) & M
        h ^= k
        h = (rotl(h, 27) * P1 + P4) & M
        i += 8
    while i + 4 <= n:
        h ^= (struct.unpack_from("<I", data, i)[0] * P1) & M
        h = (rotl(h, 23) * P2 + P3) & M
        i += 4
    while i < n:
        h ^= (data[i] * P5) & M
        h = (rotl(h, 11) * P1) & M
        i += 1
    h ^= h >> 33
    h = (h * P2) & M
    h ^= h >> 29
    h = (h * P3) & M
    h ^= h >> 32
    return h


def twox128(s: str) -> str:
    b = s.encode("utf-8")
    return struct.pack("<QQ", xxhash64(b, 0), xxhash64(b, 1)).hex()


def sp(p: str, i: str) -> str:
    return "0x" + twox128(p) + twox128(i)


def b2c(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=16).digest() + b


def id_u16(n: int) -> str:
    return struct.pack("<H", n).hex()


BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def ss58_encode(pub32: bytes, prefix: int = 42) -> str:
    payload = bytes([prefix]) + pub32
    chk = hashlib.blake2b(b"SS58PRE" + payload, digest_size=64).digest()[:2]
    full = payload + chk
    num = int.from_bytes(full, "big")
    out = []
    while num > 0:
        num, rem = divmod(num, 58)
        out.append(BASE58[rem])
    for byte in full:
        if byte == 0:
            out.append("1")
        else:
            break
    return "".join(reversed(out))


def read_compact(buf: bytes, off: int):
    b0 = buf[off]
    mode = b0 & 3
    if mode == 0:
        return b0 >> 2, off + 1
    if mode == 1:
        return (struct.unpack_from("<H", buf, off)[0] >> 2), off + 2
    if mode == 2:
        return (struct.unpack_from("<I", buf, off)[0] >> 2), off + 4
    n = (b0 >> 2) + 4
    return int.from_bytes(buf[off + 1 : off + 1 + n], "little"), off + 1 + n


def decode_vec_str(vb: bytes, off: int):
    if off >= len(vb):
        return "", off
    ln, off = read_compact(vb, off)
    return vb[off : off + ln].decode("utf-8", errors="replace"), off + ln


def main():
    t0 = time.time()
    head_hash = rpc("chain_getFinalizedHead")
    head_num = int(rpc("chain_getHeader", [head_hash])["number"], 16)

    # ------------------------------------------------------------------
    # 1. 180d -> 7d -> Now Macro L1 Organic Capital Ledger
    # ------------------------------------------------------------------
    ledger = []
    for days in [180, 90, 60, 30, 14, 7, 0]:
        blk = head_num - days * 7200
        bh = rpc("chain_getBlockHash", [blk])
        spec = rpc("state_getRuntimeVersion", [bh])["specVersion"]
        res = dict(
            rpc(
                "state_queryStorageAt",
                [
                    [
                        sp("SubtensorModule", "TotalIssuance"),
                        sp("SubtensorModule", "TotalStake"),
                        sp("SubtensorModule", "SubnetTAO") + id_u16(0),
                    ],
                    bh,
                ],
            )[0]["changes"]
        )
        ti = struct.unpack_from("<Q", bytes.fromhex(res[sp("SubtensorModule", "TotalIssuance")][2:]), 0)[0] / 1e9
        ts = struct.unpack_from("<Q", bytes.fromhex(res[sp("SubtensorModule", "TotalStake")][2:]), 0)[0] / 1e9
        r0 = struct.unpack_from("<Q", bytes.fromhex(res[sp("SubtensorModule", "SubnetTAO") + id_u16(0)][2:]), 0)[0] / 1e9
        amms = ts - r0
        liq = ti - ts
        ledger.append(
            {
                "days_ago": days,
                "block": blk,
                "spec_version": spec,
                "total_issuance_tao": round(ti, 2),
                "total_stake_tao": round(ts, 2),
                "root_sn0_tao": round(r0, 2),
                "subnet_amms_tao": round(amms, 2),
                "liquid_unstaked_float_tao": round(liq, 2),
                "staking_ratio_pct": round(100.0 * ts / ti, 2),
            }
        )

    t180, t90, t30, t7, t0_row = ledger[0], ledger[1], ledger[3], ledger[5], ledger[6]
    bailout_mint = 172001.44
    d180_iss = t0_row["total_issuance_tao"] - t180["total_issuance_tao"]
    d180_org_iss = d180_iss - bailout_mint
    d180_stake = t0_row["total_stake_tao"] - t180["total_stake_tao"]
    d180_org_stake = d180_stake - bailout_mint
    d180_liq = t0_row["liquid_unstaked_float_tao"] - t180["liquid_unstaked_float_tao"]
    d180_amms = t0_row["subnet_amms_tao"] - t180["subnet_amms_tao"]

    d7_iss = t0_row["total_issuance_tao"] - t7["total_issuance_tao"]
    d7_stake = t0_row["total_stake_tao"] - t7["total_stake_tao"]
    d7_liq = t0_row["liquid_unstaked_float_tao"] - t7["liquid_unstaked_float_tao"]
    d7_amms = t0_row["subnet_amms_tao"] - t7["subnet_amms_tao"]

    # ------------------------------------------------------------------
    # 2. Fetch SubnetIdentitiesV3 via paged keys (correct hasher automatically!)
    # ------------------------------------------------------------------
    ident_map = {}
    for item_name in ["SubnetIdentitiesV3", "SubnetIdentitiesV2", "SubnetIdentities"]:
        ik = rpc("state_getKeysPaged", [sp("SubtensorModule", item_name), 500, None, head_hash])
        if ik:
            ir = rpc("state_queryStorageAt", [ik, head_hash])[0]["changes"]
            for k, v in ir:
                if not v:
                    continue
                kb = bytes.fromhex(k[2:])
                nid = struct.unpack_from("<H", kb, len(kb) - 2)[0]
                vb = bytes.fromhex(v[2:])
                off = 0
                name, off = decode_vec_str(vb, off)
                repo, off = decode_vec_str(vb, off)
                _contact, off = decode_vec_str(vb, off)
                url_s, off = decode_vec_str(vb, off)
                _disc, off = decode_vec_str(vb, off)
                desc, off = decode_vec_str(vb, off)
                ident_map[nid] = {"name": name, "github_repo": repo, "url": url_s, "description": desc[:140]}
            break

    # Fetch total SubnetTaoInEmission across all non-root subnets
    em_keys = rpc("state_getKeysPaged", [sp("SubtensorModule", "SubnetTaoInEmission"), 500, None, head_hash])
    em_res = rpc("state_queryStorageAt", [em_keys, head_hash])[0]["changes"]
    em_by_nid = {}
    for k, v in em_res:
        if not v:
            continue
        nid = struct.unpack_from("<H", bytes.fromhex(k[2:]), len(bytes.fromhex(k[2:])) - 2)[0]
        if nid != 0:
            em_by_nid[nid] = struct.unpack_from("<Q", bytes.fromhex(v[2:]), 0)[0] / 1e9
    tot_em = sum(em_by_nid.values()) or 1.0

    jackpot_nids = [92, 26, 116, 113, 36, 35, 58]
    jackpots = []
    for nid in jackpot_nids:
        keys = [
            sp("SubtensorModule", "SubnetOwner") + id_u16(nid),
            sp("SubtensorModule", "SubnetOwnerHotkey") + id_u16(nid),
            sp("SubtensorModule", "Dividends") + id_u16(nid),
            sp("SubtensorModule", "SubnetTAO") + id_u16(nid),
            sp("SubtensorModule", "SubnetAlphaIn") + id_u16(nid),
            sp("SubtensorModule", "SubnetAlphaOut") + id_u16(nid),
            sp("SubtensorModule", "OwnerCutAutoLockEnabled") + id_u16(nid),
            sp("SubtensorModule", "CommitRevealWeightsEnabled") + id_u16(nid),
            sp("SubtensorModule", "NetworkRegisteredAt") + id_u16(nid),
        ]
        res = dict(rpc("state_queryStorageAt", [keys, head_hash])[0]["changes"])
        own_ss = ss58_encode(bytes.fromhex(res[sp("SubtensorModule", "SubnetOwner") + id_u16(nid)][2:]))
        ohk_ss = ss58_encode(bytes.fromhex(res[sp("SubtensorModule", "SubnetOwnerHotkey") + id_u16(nid)][2:]))
        tao = struct.unpack_from("<Q", bytes.fromhex(res[sp("SubtensorModule", "SubnetTAO") + id_u16(nid)][2:]), 0)[0] / 1e9
        ain = struct.unpack_from("<Q", bytes.fromhex(res[sp("SubtensorModule", "SubnetAlphaIn") + id_u16(nid)][2:]), 0)[0] / 1e9
        aout = struct.unpack_from("<Q", bytes.fromhex(res[sp("SubtensorModule", "SubnetAlphaOut") + id_u16(nid)][2:]), 0)[0] / 1e9
        reg = struct.unpack_from("<Q", bytes.fromhex(res[sp("SubtensorModule", "NetworkRegisteredAt") + id_u16(nid)][2:]), 0)[0]
        autolock = res.get(sp("SubtensorModule", "OwnerCutAutoLockEnabled") + id_u16(nid)) == "0x01"
        cr = res.get(sp("SubtensorModule", "CommitRevealWeightsEnabled") + id_u16(nid)) == "0x01"
        spot = tao / max(ain, 1e-9)
        paper_mc_tao = aout * spot
        overhang_x = paper_mc_tao / max(tao, 1e-9)

        div_r = res.get(sp("SubtensorModule", "Dividends") + id_u16(nid))
        div_nk = 0
        owner_div_pct = 0.0
        if div_r:
            vbd = bytes.fromhex(div_r[2:])
            nd, od = read_compact(vbd, 0)
            divs = list(struct.unpack_from(f"<{nd}H", vbd, od))
            sd = sum(divs) or 1
            d_sorted = sorted([(u, 100.0 * v / sd) for u, v in enumerate(divs) if v > 0], key=lambda x: -x[1])
            acc = 0.0
            for _, p in d_sorted:
                acc += p
                div_nk += 1
                if acc > 50.0:
                    break
            if d_sorted:
                vk = [sp("SubtensorModule", "Keys") + id_u16(nid) + id_u16(u) for u, _ in d_sorted[:5]]
                vr = dict(rpc("state_queryStorageAt", [vk, head_hash])[0]["changes"])
                v_ow = [sp("SubtensorModule", "Owner") + b2c(bytes.fromhex(v[2:])).hex() for v in vr.values() if v]
                vor = dict(rpc("state_queryStorageAt", [v_ow, head_hash])[0]["changes"]) if v_ow else {}
                for u, p in d_sorted[:5]:
                    hkr = vr.get(sp("SubtensorModule", "Keys") + id_u16(nid) + id_u16(u))
                    if not hkr:
                        continue
                    hkb = bytes.fromhex(hkr[2:])
                    ckr = vor.get(sp("SubtensorModule", "Owner") + b2c(hkb).hex())
                    cks = ss58_encode(bytes.fromhex(ckr[2:])) if ckr else ""
                    if cks == own_ss or ss58_encode(hkb) == ohk_ss:
                        owner_div_pct += p

        g_keys = rpc("state_getKeysPaged", [sp("SubtensorModule", "GammaSpent") + id_u16(nid), 50, None, head_hash])
        ident = ident_map.get(nid, {"name": "(unregistered)", "github_repo": "", "url": "", "description": ""})
        jackpots.append(
            {
                "netuid": nid,
                "name": ident["name"],
                "github_repo": ident["github_repo"],
                "url": ident["url"],
                "age_days": round((head_num - reg) / 7200.0, 1),
                "emission_share_pct": round(100.0 * em_by_nid.get(nid, 0.0) / tot_em, 2),
                "amm_tao": round(tao, 1),
                "alpha_out": round(aout, 1),
                "paper_market_cap_tao": round(paper_mc_tao, 1),
                "paper_overhang_multiple": round(overhang_x, 2),
                "div_nakamoto": div_nk,
                "owner_dividends_pct": round(owner_div_pct, 2),
                "commit_reveal_enabled": cr,
                "owner_cut_autolock": autolock,
                "gamma_spent_keys_count": len(g_keys),
                "owner_coldkey": own_ss,
            }
        )

    result = {
        "audit_name": "bittensor_180d_organic_float_and_taoflow_jackpots_audit",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_cost_usd": 0.0,
        "archive_head_block": head_num,
        "macro_180d_organic_capital_ledger": {
            "spec_459_bailout_mint_tao": bailout_mint,
            "delta_180d_total_issuance_tao": round(d180_iss, 2),
            "delta_180d_organic_issuance_tao": round(d180_org_iss, 2),
            "delta_180d_total_stake_tao": round(d180_stake, 2),
            "delta_180d_organic_stake_growth_tao": round(d180_org_stake, 2),
            "pct_of_180d_organic_emissions_staked": round(100.0 * d180_org_stake / max(d180_org_iss, 1.0), 2),
            "delta_180d_liquid_float_tao": round(d180_liq, 2),
            "pct_of_180d_organic_emissions_to_liquid_float": round(100.0 * d180_liq / max(d180_org_iss, 1.0), 2),
            "delta_180d_subnet_amms_tao": round(d180_amms, 2),
            "spec_upgrades_180d": t0_row["spec_version"] - t180["spec_version"],
            "spec_upgrades_last_7d": t0_row["spec_version"] - t7["spec_version"],
            "last_7d_issuance_tao": round(d7_iss, 2),
            "last_7d_total_stake_delta_tao": round(d7_stake, 2),
            "last_7d_subnet_amms_delta_tao": round(d7_amms, 2),
            "last_7d_liquid_float_delta_tao": round(d7_liq, 2),
            "last_7d_liquid_float_pct_of_issuance": round(100.0 * d7_liq / max(d7_iss, 1.0), 2),
            "snapshots": ledger,
        },
        "seven_taoflow_jackpot_subnets": {
            "combined_emission_share_pct": round(sum(x["emission_share_pct"] for x in jackpots), 2),
            "combined_amm_tao": round(sum(x["amm_tao"] for x in jackpots), 1),
            "combined_share_of_subnet_amms_pct": round(100.0 * sum(x["amm_tao"] for x in jackpots) / max(t0_row["subnet_amms_tao"], 1.0), 3),
            "div_nakamoto_1_count": sum(1 for x in jackpots if x["div_nakamoto"] == 1),
            "owner_div_ge_50pct_count": sum(1 for x in jackpots if x["owner_dividends_pct"] >= 50.0),
            "commit_reveal_off_count": sum(1 for x in jackpots if not x["commit_reveal_enabled"]),
            "autolock_off_count": sum(1 for x in jackpots if not x["owner_cut_autolock"]),
            "zero_gamma_keys_count": sum(1 for x in jackpots if x["gamma_spent_keys_count"] == 0),
            "subnets": jackpots,
        },
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Wrote {OUT_PATH} in {result['elapsed_seconds']}s")
    print(f"180d Organic Issuance: {d180_org_iss:,.1f} TAO | Organic Stake Growth: {d180_org_stake:+,.1f} TAO ({result['macro_180d_organic_capital_ledger']['pct_of_180d_organic_emissions_staked']}%) | Liquid Float Surge: +{d180_liq:,.1f} TAO ({result['macro_180d_organic_capital_ledger']['pct_of_180d_organic_emissions_to_liquid_float']}%) | Subnet AMMs 180d: {d180_amms:+,.1f} TAO")
    print(f"Last 7d: Iss=+{d7_iss:,.1f} | TotalStake={d7_stake:+,.1f} | SubAMMs={d7_amms:+,.1f} | LiquidFloat=+{d7_liq:,.1f} ({result['macro_180d_organic_capital_ledger']['last_7d_liquid_float_pct_of_issuance']}% of 7d issuance!) | Spec {t7['spec_version']}->{t0_row['spec_version']}")
    for j in jackpots:
        print(f"  SN{j['netuid']:3d} ({j['name'][:22]:22s}): em={j['emission_share_pct']:4.2f}% AMM={j['amm_tao']:6,.1f} overhang={j['paper_overhang_multiple']:5.2f}x DivNK={j['div_nakamoto']} OwnDiv={j['owner_dividends_pct']:4.1f}% CR={j['commit_reveal_enabled']} Lock={j['owner_cut_autolock']} Gamma={j['gamma_spent_keys_count']}")


if __name__ == "__main__":
    main()
