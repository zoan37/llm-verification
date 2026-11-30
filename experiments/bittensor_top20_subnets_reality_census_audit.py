#!/usr/bin/env python3
"""
Audit #68 — Bittensor Top-20 Subnets by Total Daily Emission Reality Census:
Miner Concentration, Owner Self-Mining, Emission-Weight Cuts & Live Website/GitHub Vitality.

Executed at $0.00 spend against a single finalized Finney RPC block + live HTTP/GitHub checks
(pure Python stdlib):

  1. Exact Top-20 Subnet Ranking by Total Daily TAO Emission:
     - Computes `total_daily_tao = (SubnetTaoInEmission + SubnetExcessTao) * 7200 / 1e9`
       across all active subnets, ranking the Top-20 subnets (capturing ~65%+ of the entire
       `$237M/yr` Bittensor emission stream).

  2. Per-Subnet Miner Concentration & Owner-Cut Audit:
     - For each Top-20 subnet, decodes `Incentive(nid)`, `Keys(nid, uid)`, `Owner(hk)`,
       `SubnetOwner(nid)`, `SubnetOwnerHotkey(nid)`, `SubnetEmissionWeights(nid)`,
       `SubnetEpochConsensus(nid)`, `SubnetTAO(nid)`, and `SubnetIdentityV3(nid)`.
     - Computes exact `paid_uids / total_uids`, `unique_paid_coldkeys`, `top1_coldkey_pct`,
       `top3_coldkeys_pct`, `owner_coldkey_miner_pct` (how much miner incentive goes straight
       to `SubnetOwner`!), and `owner_hotkey_burn_pct` (`SubnetOwnerHotkey` incentive share).

  3. Live Website & GitHub Vitality Check:
     - Checks HTTP status of each Top-20 subnet's on-chain `SubnetIdentityV3` website URL
       and queries GitHub repo metadata (`pushed_at`, `stargazers_count`, `archived`) for its
       on-chain GitHub URL (where present).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import struct
import time
import urllib.error
import urllib.request
from collections import defaultdict

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_top20_subnets_reality_census_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def rpc(method: str, params=None):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for attempt in range(8):
        try:
            req = urllib.request.Request(RPC, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                obj = json.loads(resp.read())
            if "error" in obj:
                raise RuntimeError(f"RPC error {method}: {obj['error']}")
            return obj["result"]
        except Exception:
            if attempt == 7:
                raise
            time.sleep(1.0 * (attempt + 1))


def rpc_batch(calls: list[tuple[str, list]], chunk_size: int = 20, pace: float = 0.3):
    out = []
    for i in range(0, len(calls), chunk_size):
        chunk = calls[i : i + chunk_size]
        payload = json.dumps(
            [{"jsonrpc": "2.0", "id": idx, "method": m, "params": p} for idx, (m, p) in enumerate(chunk)]
        ).encode()
        for attempt in range(8):
            try:
                req = urllib.request.Request(RPC, data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    arr = json.loads(resp.read())
                by_id = {item["id"]: item for item in arr}
                for idx in range(len(chunk)):
                    item = by_id[idx]
                    if "error" in item:
                        raise RuntimeError(f"Batch RPC error: {item['error']}")
                    out.append(item["result"])
                break
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(1.2 * (attempt + 1))
        if pace:
            time.sleep(pace)
    return out


def xxhash64(data: bytes, seed: int = 0) -> int:
    def rotl(x: int, r: int) -> int:
        return ((x << r) | (x >> (64 - r))) & M64

    n = len(data)
    i = 0
    if n >= 32:
        v1 = (seed + P1 + P2) & M64
        v2 = (seed + P2) & M64
        v3 = seed & M64
        v4 = (seed - P1) & M64
        while i <= n - 32:
            for lane_idx in range(4):
                k = struct.unpack_from("<Q", data, i + lane_idx * 8)[0]
                k = (k * P2) & M64
                k = rotl(k, 31)
                k = (k * P1) & M64
                if lane_idx == 0:
                    v1 = (rotl((v1 ^ k) & M64, 27) * P1 + P4) & M64
                elif lane_idx == 1:
                    v2 = (rotl((v2 ^ k) & M64, 27) * P1 + P4) & M64
                elif lane_idx == 2:
                    v3 = (rotl((v3 ^ k) & M64, 27) * P1 + P4) & M64
                else:
                    v4 = (rotl((v4 ^ k) & M64, 27) * P1 + P4) & M64
            i += 32
        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & M64
        for v in (v1, v2, v3, v4):
            v = (rotl((v * P2) & M64, 31) * P1) & M64
            h = ((h ^ v) * P1 + P4) & M64
    else:
        h = (seed + P5) & M64
    h = (h + n) & M64
    while i <= n - 8:
        k = struct.unpack_from("<Q", data, i)[0]
        k = (rotl((k * P2) & M64, 31) * P1) & M64
        h = (rotl((h ^ k) & M64, 27) * P1 + P4) & M64
        i += 8
    while i <= n - 4:
        k = struct.unpack_from("<I", data, i)[0]
        h = (rotl((h ^ ((k * P1) & M64)) & M64, 23) * P2 + P3) & M64
        i += 4
    while i < n:
        h = (rotl((h ^ ((data[i] * P5) & M64)) & M64, 11) * P1) & M64
        i += 1
    h ^= h >> 33
    h = (h * P2) & M64
    h ^= h >> 29
    h = (h * P3) & M64
    h ^= h >> 32
    return h


def twox128(name: str) -> str:
    b = name.encode()
    return struct.pack("<QQ", xxhash64(b, 0), xxhash64(b, 1)).hex()


def pref(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def twox64_concat(raw: bytes) -> str:
    return struct.pack("<Q", xxhash64(raw, 0)).hex() + raw.hex()


def blake2_128_concat(raw: bytes) -> str:
    return hashlib.blake2b(raw, digest_size=16).hexdigest() + raw.hex()


def ss58_encode(pub32: bytes, prefix: int = 42) -> str:
    payload = bytes([prefix]) + pub32
    ck = hashlib.blake2b(b"SS58PRE" + payload, digest_size=64).digest()[:2]
    data = payload + ck
    num = int.from_bytes(data, "big")
    chars = []
    while num > 0:
        num, rem = divmod(num, 58)
        chars.append(B58[rem])
    for b in data:
        if b == 0:
            chars.append("1")
        else:
            break
    return "".join(reversed(chars))


def decode_compact_u32(b: bytes, pos: int) -> tuple[int, int]:
    mode = b[pos] & 3
    if mode == 0:
        return b[pos] >> 2, pos + 1
    if mode == 1:
        return struct.unpack_from("<H", b, pos)[0] >> 2, pos + 2
    if mode == 2:
        return struct.unpack_from("<I", b, pos)[0] >> 2, pos + 4
    ln = (b[pos] >> 2) + 4
    return int.from_bytes(b[pos + 1 : pos + 1 + ln], "little"), pos + 1 + ln


def decode_u16_vec(hex_val: str | None) -> list[int]:
    if not hex_val or hex_val == "0x":
        return []
    b = bytes.fromhex(hex_val[2:])
    n, pos = decode_compact_u32(b, 0)
    return list(struct.unpack_from(f"<{n}H", b, pos))


def decode_u64(hex_val: str | None) -> int:
    if not hex_val or hex_val == "0x":
        return 0
    b = bytes.fromhex(hex_val[2:])
    return int.from_bytes(b[:8], "little") if len(b) >= 8 else int.from_bytes(b, "little")


def decode_subnet_identity_v3(hex_val: str | None) -> dict:
    if not hex_val or hex_val == "0x":
        return {}
    b = bytes.fromhex(hex_val[2:])
    fields = ["subnet_name", "github_repo", "subnet_contact", "subnet_url", "discord", "description", "logo_url", "additional"]
    out = {}
    pos = 0
    for f in fields:
        if pos >= len(b):
            break
        ln, pos = decode_compact_u32(b, pos)
        val = b[pos : pos + ln].decode("utf-8", errors="replace").strip()
        pos += ln
        if val:
            out[f] = val
    return out


def check_url(url: str) -> dict:
    if not url:
        return {"url": None, "status": None}
    u = url if url.startswith("http") else ("https://" + url)
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return {"url": u, "status": r.status}
    except urllib.error.HTTPError as e:
        return {"url": u, "status": e.code}
    except Exception as e:
        return {"url": u, "status": f"ERR:{type(e).__name__}"}


def check_github(repo_url: str | None) -> dict | None:
    if not repo_url:
        return None
    m = re.search(r"github\.com/([^/\s]+)/([^/\s#?]+)", repo_url)
    if not m:
        return {"raw": repo_url, "parsed": False}
    owner, repo = m.group(1), m.group(2).removesuffix(".git")
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{owner}/{repo}",
            headers={"User-Agent": "audit-bot", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read())
        return {
            "repo": f"{owner}/{repo}",
            "stars": d.get("stargazers_count"),
            "pushed_at": (d.get("pushed_at") or "")[:10],
            "archived": d.get("archived"),
        }
    except urllib.error.HTTPError as e:
        return {"repo": f"{owner}/{repo}", "http_error": e.code}
    except Exception as e:
        return {"repo": f"{owner}/{repo}", "error": type(e).__name__}


def main():
    t0 = time.time()
    bh = rpc("chain_getFinalizedHead")
    hdr = rpc("chain_getHeader", [bh])
    block_num = int(hdr["number"], 16)
    tao_usd_raw = rpc("state_getStorage", [pref("SubtensorModule", "TaoUsdPrice"), bh])
    tao_usd = struct.unpack_from("<Q", bytes.fromhex(tao_usd_raw[2:]), 0)[0] / 1e9 if tao_usd_raw else 0.0

    # Discover all active subnets via NetworksAdded
    na_keys = rpc("state_getKeysPaged", [pref("SubtensorModule", "NetworksAdded"), 500, None, bh])
    netuids = sorted(int.from_bytes(bytes.fromhex(k[-4:]), "little") for k in na_keys if int.from_bytes(bytes.fromhex(k[-4:]), "little") > 0)

    # Batch-fetch SubnetTaoInEmission, SubnetExcessTao, SubnetTAO for all subnets
    p_tin = pref("SubtensorModule", "SubnetTaoInEmission")
    p_exc = pref("SubtensorModule", "SubnetExcessTao")
    p_tao = pref("SubtensorModule", "SubnetTAO")
    p_id3 = pref("SubtensorModule", "SubnetIdentitiesV3")
    p_own = pref("SubtensorModule", "SubnetOwner")
    p_ohk = pref("SubtensorModule", "SubnetOwnerHotkey")
    p_ew = pref("SubtensorModule", "SubnetEmissionWeights")
    p_ec = pref("SubtensorModule", "SubnetEpochConsensus")

    all_keys = []
    for nid in netuids:
        nh = struct.pack("<H", nid).hex()
        all_keys.extend([p_tin + nh, p_exc + nh, p_tao + nh])
    vals = dict(rpc("state_queryStorageAt", [all_keys, bh])[0]["changes"])

    ranked = []
    total_network_daily_tao = 0.0
    for nid in netuids:
        nh = struct.pack("<H", nid).hex()
        tin = decode_u64(vals.get(p_tin + nh)) * 7200 / 1e9
        exc = decode_u64(vals.get(p_exc + nh)) * 7200 / 1e9
        tot = tin + exc
        pool = decode_u64(vals.get(p_tao + nh)) / 1e9
        total_network_daily_tao += tot
        ranked.append((tot, tin, exc, pool, nid))
    ranked.sort(reverse=True)

    top20 = ranked[:20]
    top20_sum = sum(x[0] for x in top20)

    # Fetch metadata + Incentive for Top-20 subnets
    meta_keys = []
    p_inc = pref("SubtensorModule", "Incentive")
    for _, _, _, _, nid in top20:
        nh = struct.pack("<H", nid).hex()
        nh_id3 = blake2_128_concat(struct.pack("<H", nid))
        meta_keys.extend([p_id3 + nh_id3, p_own + nh, p_ohk + nh, p_ew + nh, p_ec + nh, p_inc + nh])
    mvals = dict(rpc("state_queryStorageAt", [meta_keys, bh])[0]["changes"])

    p_keys = pref("SubtensorModule", "Keys")
    p_hk_own = pref("SubtensorModule", "Owner")

    rows = []
    for rank, (tot_d, tin_d, exc_d, pool_tao, nid) in enumerate(top20, 1):
        nh = struct.pack("<H", nid).hex()
        nh_id3 = blake2_128_concat(struct.pack("<H", nid))
        ident = decode_subnet_identity_v3(mvals.get(p_id3 + nh_id3))
        own_hex = mvals.get(p_own + nh)
        own_ck = ss58_encode(bytes.fromhex(own_hex[2:])) if own_hex and len(own_hex) == 66 else None
        ohk_hex = mvals.get(p_ohk + nh)
        ohk = ss58_encode(bytes.fromhex(ohk_hex[2:])) if ohk_hex and len(ohk_hex) == 66 else None
        ew_hex = mvals.get(p_ew + nh)
        owner_cut_pct = 18.0
        if ew_hex and len(ew_hex) >= 2 + 20:
            # 5 x u16 or u32? Wait: check length!
            ew_b = bytes.fromhex(ew_hex[2:])
            if len(ew_b) == 10:
                ws = struct.unpack_from("<5H", ew_b, 0)
                if sum(ws) > 0:
                    owner_cut_pct = round(ws[2] / sum(ws) * 100.0, 2)
            elif len(ew_b) == 20:
                ws = struct.unpack_from("<5I", ew_b, 0)
                if sum(ws) > 0:
                    owner_cut_pct = round(ws[2] / sum(ws) * 100.0, 2)
        consensus = "Null" if mvals.get(p_ec + nh) == "0x01" else "Yuma"

        inc = decode_u16_vec(mvals.get(p_inc + nh))
        tot_inc = sum(inc)
        paid = [(uid, v) for uid, v in enumerate(inc) if v > 0]
        k_keys = [p_keys + nh + struct.pack("<H", uid).hex() for uid, _ in paid]
        hk_map = {}
        for i in range(0, len(k_keys), 300):
            hk_map.update(dict(rpc("state_queryStorageAt", [k_keys[i : i + 300], bh])[0]["changes"]))

        own_q = []
        uid_hks = []
        for (uid, v), kk in zip(paid, k_keys):
            hv = hk_map.get(kk)
            if hv and len(hv) == 66:
                hb = bytes.fromhex(hv[2:])
                uid_hks.append((uid, v, ss58_encode(hb)))
                own_q.append(p_hk_own + blake2_128_concat(hb))
        hk_own_map = {}
        for i in range(0, len(own_q), 300):
            hk_own_map.update(dict(rpc("state_queryStorageAt", [own_q[i : i + 300], bh])[0]["changes"]))

        by_ck = defaultdict(float)
        owner_hotkey_pct = 0.0
        for (uid, v, hk), ok in zip(uid_hks, own_q):
            pct = (v / tot_inc * 100.0) if tot_inc else 0.0
            ov = hk_own_map.get(ok)
            ck = ss58_encode(bytes.fromhex(ov[2:])) if ov and len(ov) == 66 else None
            if ck:
                by_ck[ck] += pct
            if hk == ohk:
                owner_hotkey_pct += pct

        ck_sorted = sorted(by_ck.items(), key=lambda x: x[1], reverse=True)
        owner_miner_pct = by_ck.get(own_ck, 0.0) if own_ck else 0.0

        web_chk = check_url(ident.get("subnet_url"))
        gh_chk = check_github(ident.get("github_repo"))

        rows.append({
            "rank": rank,
            "netuid": nid,
            "name": ident.get("subnet_name") or f"SN{nid}",
            "consensus": consensus,
            "daily_tao_total": round(tot_d, 2),
            "annual_usd_subsidy": round(tot_d * 365 * tao_usd, 0),
            "pct_of_network_emissions": round(tot_d / total_network_daily_tao * 100.0, 2) if total_network_daily_tao else 0.0,
            "amm_pool_tao": round(pool_tao, 1),
            "owner_cut_pct": owner_cut_pct,
            "total_uids": len(inc),
            "paid_uids": len(paid),
            "unique_paid_coldkeys": len(by_ck),
            "top1_coldkey_pct": round(ck_sorted[0][1], 2) if ck_sorted else 0.0,
            "top3_coldkeys_pct": round(sum(x[1] for x in ck_sorted[:3]), 2),
            "owner_coldkey_miner_pct": round(owner_miner_pct, 2),
            "owner_hotkey_burn_pct": round(owner_hotkey_pct, 2),
            "website": web_chk,
            "github": gh_chk,
        })

    # Aggregates across Top-20
    single_entity_dom = [r for r in rows if r["top1_coldkey_pct"] >= 50.0]
    oligopoly_dom = [r for r in rows if r["top3_coldkeys_pct"] >= 75.0]
    tiny_miner_sets = [r for r in rows if r["unique_paid_coldkeys"] <= 5]
    owner_self_miners = [r for r in rows if r["owner_coldkey_miner_pct"] >= 10.0]
    owner_high_burn = [r for r in rows if r["owner_hotkey_burn_pct"] >= 50.0]

    result = {
        "audit_name": "Bittensor Top-20 Subnets by Total Daily Emission Reality Census",
        "audit_number": 68,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "finney_head_block": block_num,
        "tao_usd_oracle": round(tao_usd, 4),
        "network_summary": {
            "total_active_subnets": len(netuids),
            "total_daily_tao_emissions": round(total_network_daily_tao, 2),
            "top20_daily_tao_emissions": round(top20_sum, 2),
            "top20_share_of_network_pct": round(top20_sum / total_network_daily_tao * 100.0, 2) if total_network_daily_tao else 0.0,
            "top20_annual_usd_subsidy": round(top20_sum * 365 * tao_usd, 0),
            "top20_with_top1_coldkey_ge_50pct": len(single_entity_dom),
            "top20_with_top3_coldkeys_ge_75pct": len(oligopoly_dom),
            "top20_with_le_5_unique_paid_coldkeys": len(tiny_miner_sets),
            "top20_with_owner_coldkey_miner_ge_10pct": len(owner_self_miners),
            "top20_with_owner_hotkey_burn_ge_50pct": len(owner_high_burn),
            "top20_null_consensus_count": sum(1 for r in rows if r["consensus"] == "Null"),
        },
        "top20_subnets": rows,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {OUT} in {result['elapsed_seconds']}s")
    print(json.dumps(result["network_summary"], indent=2))
    print("\nTOP 20 SUBNETS BY DAILY TAO EMISSION:")
    for r in rows:
        gh_str = f"{r['github'].get('repo')} ({r['github'].get('stars')}★ {r['github'].get('pushed_at')})" if r["github"] and r["github"].get("repo") else str(r["github"])
        print(
            f"  #{r['rank']:2d} SN{r['netuid']:<3d} {r['name'][:18]:18s} | {r['daily_tao_total']:6.1f} TAO/d (${r['annual_usd_subsidy']/1e6:5.2f}M/yr) | "
            f"paid={r['paid_uids']:3d}/{r['total_uids']:<4d} ({r['unique_paid_coldkeys']:3d} cks) | "
            f"top1={r['top1_coldkey_pct']:5.1f}% top3={r['top3_coldkeys_pct']:5.1f}% | ownM={r['owner_coldkey_miner_pct']:5.1f}% burn={r['owner_hotkey_burn_pct']:5.1f}% | "
            f"{r['consensus']:4s} | web={r['website'].get('status')} | gh={gh_str}"
        )


if __name__ == "__main__":
    main()
