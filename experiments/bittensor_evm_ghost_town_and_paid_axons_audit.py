#!/usr/bin/env python3
"""
Bittensor EVM (Frontier) 1-Hour Ghost-Town Audit & All-130-Subnet Paid-Miner Axon Infrastructure
Audit ($0.00, stdlib-only, ZERO raw third-party IPs persisted):
  1. Scans 300 consecutive live EVM blocks (~1 full hour) via Frontier `eth_getBlockByNumber`:
     measures EVM TPS, empty-block %, average gas utilization %, total native TAO value moved,
     unique senders/recipients, contract deploys, and direct precompile calls.
  2. Scans SubtensorModule::Incentive, Keys, Owner, and Axons across all 130 active subnets
     (~32,577 UIDs / ~6,180 paid miners): measures % of paid miners with missing or non-routable
     axons, unique public IP count, exact-IP sharing %, Top-10 /24 cluster share (aggregate counts
     only; zero raw IPs written), and multi-subnet non-owner coldkey overlap.

Reproducible at $0.00 spend against public Finney RPC with zero API keys.
"""

import collections
import hashlib
import ipaddress
import json
import pathlib
import struct
import time
import urllib.request

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_evm_ghost_town_and_paid_axons_audit.json"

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
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read())["result"]


def rpc_batch(calls):
    payload = [{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)]
    req = urllib.request.Request(RPC, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=45) as r:
        res = json.loads(r.read())
    res.sort(key=lambda x: x["id"])
    return [x.get("result") for x in res]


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
    print("=== Bittensor EVM Ghost-Town & Paid-Miner Axon Infrastructure Audit ($0.00) ===")

    # 1. 1-Hour (300-block) Bittensor EVM (Frontier) audit
    evm_head = int(rpc("eth_blockNumber"), 16)
    n_evm = 300
    evm_blocks = []
    for s in range(evm_head - n_evm + 1, evm_head + 1, 50):
        evm_blocks.extend(rpc_batch([("eth_getBlockByNumber", [hex(b), True]) for b in range(s, min(s + 50, evm_head + 1))]))

    tot_tx = 0
    empty_blks = 0
    to_counts = collections.Counter()
    from_counts = collections.Counter()
    precompile_txs = 0
    deploy_txs = 0
    value_tao = 0.0
    gas_used = 0
    gas_limit = 0

    for blk in evm_blocks:
        if not blk:
            continue
        gas_used += int(blk.get("gasUsed", "0x0"), 16)
        gas_limit += int(blk.get("gasLimit", "0x0"), 16)
        txs = blk.get("transactions") or []
        if not txs:
            empty_blks += 1
            continue
        for tx in txs:
            tot_tx += 1
            from_counts[(tx.get("from") or "").lower()] += 1
            to = (tx.get("to") or "").lower()
            if not to:
                deploy_txs += 1
                to_counts["<DEPLOY>"] += 1
            else:
                to_counts[to] += 1
                if to.startswith("0x00000000000000000000000000000000000008"):
                    precompile_txs += 1
            value_tao += int(tx.get("value", "0x0"), 16) / 1e18

    # 2. All-130-Subnet Paid-Miner Axon Infrastructure & Multi-Subnet Syndicate Audit
    hdr = rpc("chain_getHeader")
    head = int(hdr["number"], 16)
    at = rpc("chain_getBlockHash", [head])
    oracle_raw = rpc("state_getStorage", [skey("SubtensorModule", "TaoUsdPrice"), at])
    tao_usd = (struct.unpack_from("<Q", bytes.fromhex(oracle_raw[2:]), 0)[0] / 1e9) if oracle_raw else 185.0

    inc_raw = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: bytes.fromhex(v[2:]) for k, v in get_all("SubtensorModule", "Incentive", at) if v}
    sn_owner = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: bytes.fromhex(v[2:]) for k, v in get_all("SubtensorModule", "SubnetOwner", at) if v}
    sao_em = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 * 7200.0 for k, v in get_all("SubtensorModule", "SubnetAlphaOutEmission", at) if v}
    stao = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetTAO", at) if v}
    sin = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetAlphaIn", at) if v}

    sns = sorted(k for k in sn_owner if k > 0)
    keys_pref = skey("SubtensorModule", "Keys")
    paid_items = []
    tot_uids = 0
    for n in sns:
        b = inc_raw.get(n, b"\x00")
        ln, pos = read_compact(b, 0)
        iv = list(struct.unpack_from(f"<{ln}H", b, pos))
        tot_uids += len(iv)
        s = sum(iv)
        if s == 0:
            continue
        p = stao[n] / sin[n] if sin.get(n, 0.0) > 0 else 0.0
        miner_pool_d = sao_em.get(n, 0.0) * p * 0.41
        for u, v in enumerate(iv):
            if v > 0:
                paid_items.append((n, u, miner_pool_d * (v / s)))

    q_k = [keys_pref + struct.pack("<HH", n, u).hex() for n, u, _ in paid_items]
    uid_hk = {}
    for i in range(0, len(q_k), 500):
        for k, v in rpc("state_queryStorageAt", [q_k[i:i + 500], at])[0]["changes"]:
            if v:
                n, u = struct.unpack("<HH", bytes.fromhex(k[-8:]))
                uid_hk[(n, u)] = bytes.fromhex(v[2:])

    own_pref = skey("SubtensorModule", "Owner")
    ax_pref = skey("SubtensorModule", "Axons")
    uniq_hks = list(set(uid_hk.values()))
    hk_ck = {}
    for i in range(0, len(uniq_hks), 500):
        q = [own_pref + blake128_concat(h) for h in uniq_hks[i:i + 500]]
        for k, v in rpc("state_queryStorageAt", [q, at])[0]["changes"]:
            if v:
                hk_ck[bytes.fromhex(k[2:])[48:80]] = bytes.fromhex(v[2:])

    q_ax = [ax_pref + struct.pack("<H", n).hex() + blake128_concat(uid_hk[(n, u)]) for n, u, _ in paid_items if (n, u) in uid_hk]
    ax_vals = {}
    for i in range(0, len(q_ax), 500):
        for k, v in rpc("state_queryStorageAt", [q_ax[i:i + 500], at])[0]["changes"]:
            if v:
                ax_vals[k] = bytes.fromhex(v[2:])

    no_axon = 0
    non_routable = 0
    public_routable = 0
    ip_uids = collections.Counter()
    ip_tao = collections.Counter()
    slash24_uids = collections.Counter()
    ck_subnets = collections.defaultdict(set)
    ck_tao = collections.Counter()

    for n, u, tao_d in paid_items:
        hk = uid_hk.get((n, u))
        if not hk:
            continue
        ck = hk_ck.get(hk, hk)
        if ck != sn_owner.get(n):
            ck_subnets[ck].add(n)
            ck_tao[ck] += tao_d
        k = ax_pref + struct.pack("<H", n).hex() + blake128_concat(hk)
        ab = ax_vals.get(k)
        if not ab or len(ab) < 31:
            no_axon += 1
            continue
        ip_int = int.from_bytes(ab[12:28], "little")
        port = struct.unpack_from("<H", ab, 28)[0]
        ip_type = ab[30]
        if ip_int == 0 or port == 0:
            non_routable += 1
        else:
            try:
                ip_obj = ipaddress.IPv4Address(ip_int) if ip_type == 4 else ipaddress.IPv6Address(ip_int)
                if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_unspecified or ip_obj.is_reserved:
                    non_routable += 1
                else:
                    public_routable += 1
                    # Hash IP/prefix in memory so zero raw third-party IPs ever touch disk
                    s_ip = str(ip_obj)
                    ip_h = hashlib.sha256(s_ip.encode()).hexdigest()[:12]
                    ip_uids[ip_h] += 1
                    ip_tao[ip_h] += tao_d
                    if ip_type == 4:
                        p24_h = hashlib.sha256(".".join(s_ip.split(".")[:3]).encode()).hexdigest()[:12]
                        slash24_uids[p24_h] += 1
            except Exception:
                non_routable += 1

    tot_paid = len(paid_items)
    shared_ip_uids = sum(c for _, c in ip_uids.items() if c >= 2)
    top10_p24_uids = sum(c for _, c in slash24_uids.most_common(10))
    tot_non_own_tao = sum(ck_tao.values())
    multi3 = [c for c, s in ck_subnets.items() if len(s) >= 3]
    multi5 = [c for c, s in ck_subnets.items() if len(s) >= 5]
    multi10 = [c for c, s in ck_subnets.items() if len(s) >= 10]

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_evm_ghost_town_and_paid_axons_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_live_block": head,
        "tao_usd_live": round(tao_usd, 4),
        "code_citations": {
            "evm_precompile_sudo_toggle": "opentensor/subtensor pallets/admin-utils/src/lib.rs:1834 (sudo_toggle_evm_precompile) & precompiles/src/lib.rs:25",
        },
        "evm_one_hour_ghost_town": {
            "block_range": [evm_head - n_evm + 1, evm_head],
            "blocks_scanned": len(evm_blocks),
            "total_evm_txs": tot_tx,
            "evm_tps": round(tot_tx / (len(evm_blocks) * 12), 4),
            "empty_evm_blocks": empty_blks,
            "empty_evm_blocks_pct": round(empty_blks / len(evm_blocks) * 100.0, 2),
            "avg_gas_utilization_pct": round(gas_used / max(1, gas_limit) * 100.0, 4),
            "total_tao_value_moved_1h": round(value_tao, 4),
            "total_usd_value_moved_1h": round(value_tao * tao_usd, 2),
            "unique_senders": len(from_counts),
            "unique_recipients": len(to_counts),
            "contract_deploys": deploy_txs,
            "direct_subtensor_precompile_calls": precompile_txs,
            "top_5_recipients": to_counts.most_common(5),
        },
        "paid_miner_axons_infrastructure": {
            "total_registered_uids": tot_uids,
            "total_paid_uids": tot_paid,
            "public_routable_paid_uids": public_routable,
            "public_routable_pct": round(public_routable / max(1, tot_paid) * 100.0, 2),
            "non_routable_or_zero_paid_uids": non_routable,
            "missing_axon_paid_uids": no_axon,
            "no_public_axon_total_pct": round((non_routable + no_axon) / max(1, tot_paid) * 100.0, 2),
            "unique_public_ips_across_all_130_subnets": len(ip_uids),
            "paid_uids_per_public_ip": round(public_routable / max(1, len(ip_uids)), 2),
            "paid_uids_sharing_exact_ip": shared_ip_uids,
            "paid_uids_sharing_exact_ip_pct": round(shared_ip_uids / max(1, public_routable) * 100.0, 2),
            "top10_slash24_hosted_paid_uids": top10_p24_uids,
            "top10_slash24_share_of_routable_pct": round(top10_p24_uids / max(1, public_routable) * 100.0, 2),
            "top_5_single_ip_cluster_sizes": [{"ip_hash": h, "paid_uids": c, "tao_day": round(ip_tao[h], 2)} for h, c in ip_uids.most_common(5)],
        },
        "multi_subnet_miner_syndicates_honest_check": {
            "unique_non_owner_paid_coldkeys": len(ck_subnets),
            "coldkeys_mining_ge_3_subnets": len(multi3),
            "ge_3_subnets_emission_share_pct": round(sum(ck_tao[c] for c in multi3) / max(1e-9, tot_non_own_tao) * 100.0, 2),
            "coldkeys_mining_ge_5_subnets": len(multi5),
            "coldkeys_mining_ge_10_subnets": len(multi10),
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    e = result["evm_one_hour_ghost_town"]
    a = result["paid_miner_axons_infrastructure"]
    print(f"Saved -> {OUT} in {elapsed}s")
    print(
        f"EVM 1h: {e['total_evm_txs']} txs ({e['evm_tps']} TPS) | {e['empty_evm_blocks_pct']}% empty blocks | "
        f"{e['avg_gas_utilization_pct']}% gas util | {e['total_tao_value_moved_1h']} TAO (${e['total_usd_value_moved_1h']}) moved | "
        f"{e['unique_senders']} senders, {e['unique_recipients']} recipients"
    )
    print(
        f"Paid Axons ({a['total_paid_uids']}/{a['total_registered_uids']} UIDs): {a['no_public_axon_total_pct']}% have NO public axon | "
        f"only {a['unique_public_ips_across_all_130_subnets']} unique public IPs across all 130 SNs ({a['paid_uids_per_public_ip']} UIDs/IP) | "
        f"{a['paid_uids_sharing_exact_ip_pct']}% share an exact IP | Top-10 /24s = {a['top10_slash24_share_of_routable_pct']}%"
    )


if __name__ == "__main__":
    main()
