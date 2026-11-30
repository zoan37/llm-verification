#!/usr/bin/env python3
"""
Audit #63 — Bittensor Unilateral Sudo Runtime Upgrade Cadence (365d/180d/90d/30d/7d),
`opentensor/subtensor` Core Dev Bus Factor & Agent-Branch Audit, and All-131 "Zombie Subnet"
(`< 1 TAO/day`) Trapped-TAO & Immunity-Expiry Dissolution Queue Census.

Executed at $0.00 spend using pure Python stdlib against Finney Substrate + Archive RPC
and the public `opentensor/subtensor` GitHub repository:

  1. Unilateral L1 Runtime Upgrade Cadence (`state_getRuntimeVersion` via Finney Archive RPC):
     - Queries exact `specVersion` at Now, -7d, -14d, -30d, -60d, -90d, -180d, and -365d
       to measure exact L1 runtime upgrade frequency (zero on-chain governance votes).
     - Inspects the last 100 commits / merged PRs on `opentensor/subtensor` (`main`) to
       measure core-developer bus factor (top authors) and exact share of merged PRs coming
       from `cursor/` / `claude/` / `codex/` automated coding branches.

  2. Zombie Subnet (`< 1.0 TAO/day` & `< 5.0 TAO/day`) Trapped-TAO & Dissolution Queue Census:
     - Across all 131 active subnets at a single finalized Finney block, reads true total
       daily TAO emission (`SubnetTaoInEmission + SubnetExcessTao`), `SubnetTAO`,
       `SubnetMovingPrice`, `NetworkRegisteredAt`, `NetworkImmunityPeriod`, `SubnetLimit`,
       `SubnetLocked`, `SubtokenEnabled`, and `DissolveCleanupQueue`.
     - Measures total TAO & USD sitting inside `< 1 TAO/day` and `< 5 TAO/day` subnets,
       how many are already past their 60-day immunity window, and ranks the bottom-15
       non-immune subnets (lowest `SubnetMovingPrice`) along with their trapped `SubnetTAO`
       and founder `SubnetLocked` claim.
"""

from __future__ import annotations

import json
import pathlib
import re
import struct
import time
import urllib.request
from collections import Counter

RPC = "https://entrypoint-finney.opentensor.ai:443"
ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_sudo_upgrade_cadence_and_zombie_subnets_audit.json"

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261


def http_get_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research-audit"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def rpc(method: str, params=None, url: str = RPC, pace: float = 0.0):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for attempt in range(5):
        if pace > 0:
            time.sleep(pace)
        try:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                obj = json.loads(resp.read())
            if "error" in obj:
                raise RuntimeError(f"RPC error {method}: {obj['error']}")
            return obj["result"]
        except Exception:
            if attempt == 4:
                raise
            time.sleep(0.8 * (attempt + 1))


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
                k = (rotl((k * P2) & M64, 31) * P1) & M64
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


def twox128(s: str) -> str:
    b = s.encode()
    return struct.pack("<QQ", xxhash64(b, 0), xxhash64(b, 1)).hex()


def sp(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def read_compact(buf: bytes, off: int):
    b0 = buf[off]
    mode = b0 & 3
    if mode == 0:
        return b0 >> 2, off + 1
    if mode == 1:
        return struct.unpack_from("<H", buf, off)[0] >> 2, off + 2
    if mode == 2:
        return struct.unpack_from("<I", buf, off)[0] >> 2, off + 4
    nbytes = (b0 >> 2) + 4
    return int.from_bytes(buf[off + 1 : off + 1 + nbytes], "little"), off + 1 + nbytes


def fetch_all_kv(pallet: str, item: str, bh: str, cap: int = 500):
    pref = sp(pallet, item)
    keys = []
    start = None
    while len(keys) < cap:
        batch = rpc("state_getKeysPaged", [pref, 1000, start, bh])
        if not batch:
            break
        keys.extend(batch)
        if len(batch) < 1000:
            break
        start = batch[-1]
    out = []
    for i in range(0, len(keys), 250):
        res = rpc("state_queryStorageAt", [keys[i : i + 250], bh])[0]["changes"]
        out.extend(res)
    return out


def parse_u16_map(kv, item: str):
    pref = sp("SubtensorModule", item)
    m = {}
    for k, v in kv:
        if not v:
            continue
        nid = struct.unpack_from("<H", bytes.fromhex(k[len(pref):]), 0)[0]
        m[nid] = v
    return m


def decode_u64(v: str | None) -> int:
    return struct.unpack_from("<Q", bytes.fromhex(v[2:]), 0)[0] if v else 0


def decode_i96f32(v: str | None) -> float:
    if not v:
        return 0.0
    b = bytes.fromhex(v[2:])
    if len(b) < 16:
        return 0.0
    return int.from_bytes(b[:16], "little", signed=True) / float(1 << 32)


def main():
    t0 = time.time()
    bh = rpc("chain_getFinalizedHead")
    head_blk = int(rpc("chain_getHeader", [bh])["number"], 16)
    print(f"Finney finalized head block: {head_blk}")

    # =========================================================================
    # 1. UNILATERAL SUDO RUNTIME UPGRADE CADENCE (365d -> NOW)
    # =========================================================================
    print("1. Querying exact Finney specVersion history across 365d via Archive RPC...")
    horizons = [0, 7, 14, 30, 60, 90, 180, 365]
    spec_history = []
    for d in horizons:
        blk = head_blk - d * 7200
        if d == 0:
            rv = rpc("state_getRuntimeVersion", [bh])
        else:
            bhd = rpc("chain_getBlockHash", [blk], url=ARCHIVE_RPC, pace=0.15)
            rv = rpc("state_getRuntimeVersion", [bhd], url=ARCHIVE_RPC, pace=0.15)
        spec_history.append({
            "days_ago": d,
            "block": blk,
            "spec_version": rv.get("specVersion"),
            "transaction_version": rv.get("transactionVersion"),
        })
        print(f"  -{d:>3}d (blk {blk:,}): specVersion={rv.get('specVersion')}")

    spec_by_d = {x["days_ago"]: x["spec_version"] for x in spec_history}
    upgrades_deltas = {
        "last_7d_spec_delta": spec_by_d[0] - spec_by_d[7],
        "last_14d_spec_delta": spec_by_d[0] - spec_by_d[14],
        "last_30d_spec_delta": spec_by_d[0] - spec_by_d[30],
        "last_60d_spec_delta": spec_by_d[0] - spec_by_d[60],
        "last_90d_spec_delta": spec_by_d[0] - spec_by_d[90],
        "last_180d_spec_delta": spec_by_d[0] - spec_by_d[180],
        "last_365d_spec_delta": spec_by_d[0] - spec_by_d[365],
        "avg_days_per_upgrade_last_90d": round(90.0 / max(spec_by_d[0] - spec_by_d[90], 1), 2),
        "avg_days_per_upgrade_last_180d": round(180.0 / max(spec_by_d[0] - spec_by_d[180], 1), 2),
        "avg_days_per_upgrade_last_365d": round(365.0 / max(spec_by_d[0] - spec_by_d[365], 1), 2),
    }

    # =========================================================================
    # 2. OPENTENSOR/SUBTENSOR LAST 100 COMMITS BUS FACTOR & AGENT BRANCHES
    # =========================================================================
    print("2. Auditing opentensor/subtensor last 100 commits & merged PR branches...")
    commits = http_get_json("https://api.github.com/repos/opentensor/subtensor/commits?per_page=100")
    authors = Counter()
    merge_prs = []
    agent_branch_prs = []
    coauthored_ai = 0
    for c in commits:
        login = (c.get("author") or {}).get("login") or (c["commit"]["author"].get("name") or "unknown")
        authors[login] += 1
        msg = c["commit"]["message"]
        first_line = msg.splitlines()[0]
        if any(tok in msg.lower() for tok in ["co-authored-by: claude", "co-authored-by: cursor", "co-authored-by: codex", "co-authored-by: copilot", "generated with [claude", "anthropic.com"]):
            coauthored_ai += 1
        m = re.match(r"Merge pull request #(\d+) from ([^\s]+)", first_line)
        if m:
            pr_num, branch = m.group(1), m.group(2)
            merge_prs.append({"pr": int(pr_num), "branch": branch, "date": c["commit"]["author"]["date"][:10], "author": login})
            if any(k in branch.lower() for k in ["/cursor/", "/claude/", "/codex/", "/devin/", "/copilot/"]):
                agent_branch_prs.append({"pr": int(pr_num), "branch": branch, "date": c["commit"]["author"]["date"][:10]})

    date_first = commits[-1]["commit"]["author"]["date"][:10] if commits else ""
    date_last = commits[0]["commit"]["author"]["date"][:10] if commits else ""
    top3_commits = sum(cnt for _, cnt in authors.most_common(3))

    # =========================================================================
    # 3. ZOMBIE SUBNETS (< 1 TAO/d & < 5 TAO/d) & DISSOLUTION QUEUE CENSUS
    # =========================================================================
    print("3. Auditing all 131 subnets for zombie emissions (<1 & <5 TAO/d) & dissolution queue...")
    imm_period = decode_u64(rpc("state_getStorage", [sp("SubtensorModule", "NetworkImmunityPeriod"), bh]))
    sn_limit_v = rpc("state_getStorage", [sp("SubtensorModule", "SubnetLimit"), bh])
    sn_limit = struct.unpack_from("<H", bytes.fromhex(sn_limit_v[2:]), 0)[0] if sn_limit_v else 0
    usd_hex = rpc("state_getStorage", [sp("SubtensorModule", "TaoUsdPrice"), bh])
    tao_usd = round(struct.unpack_from("<Q", bytes.fromhex(usd_hex[2:]), 0)[0] / 1e9, 4) if usd_hex else 0.0
    dcq_hex = rpc("state_getStorage", [sp("SubtensorModule", "DissolveCleanupQueue"), bh])
    dcq_nids = []
    if dcq_hex:
        vb = bytes.fromhex(dcq_hex[2:])
        n, off = read_compact(vb, 0)
        dcq_nids = list(struct.unpack_from(f"<{n}H", vb, off))

    own_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetOwner", bh), "SubnetOwner")
    tin_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetTaoInEmission", bh), "SubnetTaoInEmission")
    exc_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetExcessTao", bh), "SubnetExcessTao")
    tao_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetTAO", bh), "SubnetTAO")
    mp_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetMovingPrice", bh), "SubnetMovingPrice")
    reg_m = parse_u16_map(fetch_all_kv("SubtensorModule", "NetworkRegisteredAt", bh), "NetworkRegisteredAt")
    lck_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetLocked", bh), "SubnetLocked")
    subt_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubtokenEnabled", bh), "SubtokenEnabled")
    id_m = parse_u16_map(fetch_all_kv("SubtensorModule", "SubnetIdentitiesV3", bh), "SubnetIdentitiesV3")

    sn_names: dict[int, str] = {}
    for nid, v in id_m.items():
        if nid == 0:
            continue
        try:
            vb = bytes.fromhex(v[2:])
            n, off = read_compact(vb, 0)
            sn_names[nid] = vb[off : off + n].decode("utf-8", "replace")
        except Exception:
            pass

    nids = sorted(n for n in own_m.keys() if n > 0)
    rows = []
    for nid in nids:
        tot_day = (decode_u64(tin_m.get(nid)) + decode_u64(exc_m.get(nid))) * 7200.0 / 1e9
        pool_tao = decode_u64(tao_m.get(nid)) / 1e9
        ema_p = decode_i96f32(mp_m.get(nid))
        reg_at = decode_u64(reg_m.get(nid))
        age_blks = head_blk - reg_at
        age_days = round(age_blks * 12.0 / 86400.0, 1)
        is_immune = age_blks < imm_period
        locked_tao = decode_u64(lck_m.get(nid)) / 1e9
        subtoken_on = bool(bytes.fromhex(subt_m[nid][2:])[0]) if nid in subt_m else False
        rows.append({
            "netuid": nid,
            "name": sn_names.get(nid, f"SN{nid}"),
            "total_tao_day": round(tot_day, 2),
            "pool_tao": round(pool_tao, 2),
            "ema_moving_price_tao": round(ema_p, 6),
            "registered_at_block": reg_at,
            "age_days": age_days,
            "is_immune": is_immune,
            "post_dissolution_upgrade_8334450": reg_at > 8334450,
            "subnet_locked_tao": round(locked_tao, 2),
            "subtoken_enabled": subtoken_on,
        })

    zombies_lt1 = [r for r in rows if r["total_tao_day"] < 1.0]
    zombies_lt5 = [r for r in rows if r["total_tao_day"] < 5.0]
    zombies_zero = [r for r in rows if r["total_tao_day"] < 0.01]
    z1_tao = sum(r["pool_tao"] for r in zombies_lt1)
    z5_tao = sum(r["pool_tao"] for r in zombies_lt5)
    z1_non_immune = [r for r in zombies_lt1 if not r["is_immune"]]
    non_immune_all = [r for r in rows if not r["is_immune"]]
    dissolution_queue = sorted(non_immune_all, key=lambda x: x["ema_moving_price_tao"])[:15]
    subtoken_off = [r["netuid"] for r in rows if not r["subtoken_enabled"]]
    tot_pool_all = sum(r["pool_tao"] for r in rows)

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_sudo_upgrade_cadence_and_zombie_subnets_audit",
        "audit_number": 63,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_finalized_block": head_blk,
        "tao_usd_oracle": tao_usd,
        "unilateral_sudo_upgrade_cadence": {
            "spec_version_history": spec_history,
            "upgrade_deltas": upgrades_deltas,
        },
        "subtensor_repo_bus_factor_and_pr_audit": {
            "commits_inspected": len(commits),
            "date_window": f"{date_first}..{date_last}",
            "unique_commit_authors": len(authors),
            "top_authors": authors.most_common(10),
            "top3_authors_share_pct": round(top3_commits / max(len(commits), 1) * 100.0, 2),
            "merge_prs_in_window": len(merge_prs),
            "agent_branch_merge_prs_count": len(agent_branch_prs),
            "agent_branch_merge_prs_pct": round(len(agent_branch_prs) / max(len(merge_prs), 1) * 100.0, 2),
            "coauthored_ai_commits_count": coauthored_ai,
            "agent_branch_merge_prs": agent_branch_prs,
        },
        "zombie_subnets_and_dissolution_queue": {
            "active_subnets": len(nids),
            "subnet_limit": sn_limit,
            "network_immunity_period_blocks": imm_period,
            "network_immunity_period_days": round(imm_period * 12.0 / 86400.0, 1),
            "dissolve_cleanup_queue_netuids": dcq_nids,
            "subtoken_disabled_netuids": subtoken_off,
            "zombies_zero_emission_count": len(zombies_zero),
            "zombies_lt_1_tao_day_count": len(zombies_lt1),
            "zombies_lt_1_tao_day_pct": round(len(zombies_lt1) / max(len(nids), 1) * 100.0, 2),
            "zombies_lt_1_tao_day_trapped_pool_tao": round(z1_tao, 2),
            "zombies_lt_1_tao_day_trapped_pool_usd": round(z1_tao * tao_usd, 2),
            "zombies_lt_1_tao_day_share_of_all_amm_tao_pct": round(z1_tao / max(tot_pool_all, 1e-9) * 100.0, 2),
            "zombies_lt_1_tao_day_non_immune_count": len(z1_non_immune),
            "zombies_lt_5_tao_day_count": len(zombies_lt5),
            "zombies_lt_5_tao_day_trapped_pool_tao": round(z5_tao, 2),
            "zombies_lt_5_tao_day_trapped_pool_usd": round(z5_tao * tao_usd, 2),
            "bottom15_non_immune_dissolution_queue": dissolution_queue,
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    ud = upgrades_deltas
    rb = result["subtensor_repo_bus_factor_and_pr_audit"]
    zm = result["zombie_subnets_and_dissolution_queue"]
    print(f"\n=== AUDIT #63 SUMMARY (block {head_blk}, {elapsed}s) ===")
    print(f"SUDO RUNTIME UPGRADES: 7d=+{ud['last_7d_spec_delta']} | 14d=+{ud['last_14d_spec_delta']} | 30d=+{ud['last_30d_spec_delta']} | 90d=+{ud['last_90d_spec_delta']} (1 every {ud['avg_days_per_upgrade_last_90d']}d!) | 180d=+{ud['last_180d_spec_delta']} (1 every {ud['avg_days_per_upgrade_last_180d']}d!) | 365d=+{ud['last_365d_spec_delta']} (1 every {ud['avg_days_per_upgrade_last_365d']}d!)")
    print(f"SUBTENSOR REPO (last {rb['commits_inspected']} commits, {rb['date_window']}): {rb['unique_commit_authors']} authors (Top-3 = {rb['top3_authors_share_pct']}%: {rb['top_authors'][:5]}) | Merge PRs={rb['merge_prs_in_window']}, agent-branch PRs={rb['agent_branch_merge_prs_count']} ({rb['agent_branch_merge_prs_pct']}%), AI co-authored={rb['coauthored_ai_commits_count']}")
    print(f"ZOMBIE SUBNETS: <1 TAO/d = {zm['zombies_lt_1_tao_day_count']}/{len(nids)} ({zm['zombies_lt_1_tao_day_pct']}%, {zm['zombies_zero_emission_count']} at ~0 TAO/d!) holding {zm['zombies_lt_1_tao_day_trapped_pool_tao']:,.1f} TAO (${zm['zombies_lt_1_tao_day_trapped_pool_usd']/1e6:.2f}M = {zm['zombies_lt_1_tao_day_share_of_all_amm_tao_pct']}% of ALL AMM TAO!), {zm['zombies_lt_1_tao_day_non_immune_count']} past 60d immunity!")
    print(f"  <5 TAO/d = {zm['zombies_lt_5_tao_day_count']}/{len(nids)} holding {zm['zombies_lt_5_tao_day_trapped_pool_tao']:,.1f} TAO (${zm['zombies_lt_5_tao_day_trapped_pool_usd']/1e6:.2f}M) | Subtoken disabled={zm['subtoken_disabled_netuids']} | CleanupQueue={zm['dissolve_cleanup_queue_netuids']}")
    print("\nBOTTOM-10 NON-IMMUNE DISSOLUTION QUEUE (LOWEST EMA PRICE):")
    for r in dissolution_queue[:10]:
        print(f"  SN{r['netuid']:>3} {r['name'][:12]:12} EMA={r['ema_moving_price_tao']:.6f} Pool={r['pool_tao']:>7,.1f} TAO/d={r['total_tao_day']:>5.2f} Age={r['age_days']:>5.1f}d Post8.33M={str(r['post_dissolution_upgrade_8334450']):5} Locked={r['subnet_locked_tao']:>6.1f}")


if __name__ == "__main__":
    main()
