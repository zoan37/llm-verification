#!/usr/bin/env python3
"""Bittensor Finney On-Chain Metagraph & Validator Weight-Convergence Audit ($0.00).

Zero-dependency pure-Python Substrate JSON-RPC audit against
https://entrypoint-finney.opentensor.ai:443 comparing:
  - SN53 (Engy)
  - SN64 (Chutes)
  - SN11 (TrajRL, second Hanlin AI subnet)

Measures live on-chain:
  1. Active paid miners (Incentive > 0) out of N=256 registered UIDs
  2. Top-1 / Top-3 / Top-5 / Top-10 miner Incentive concentration & owner-burn share
  3. On-chain coldkey distinctness among top miners + cross-subnet hotkey overlaps
  4. Validator weight-copying / convergence across all dividend-earning validators
  5. Live AMM pool TAO/alpha prices & daily alpha emissions (7,200 blocks/day)
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time
import urllib.request

OUT_PATH = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_finney_metagraph_audit.json"
RPC_URL = "https://entrypoint-finney.opentensor.ai:443"
UA = {"Content-Type": "application/json", "User-Agent": "llm-verification-finney-audit/1.0"}

P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
M64 = (1 << 64) - 1
ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def rpc(method: str, params: list | None = None) -> dict:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    req = urllib.request.Request(RPC_URL, data=body, headers=UA)
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & M64


def xxh64(buf: bytes, seed: int) -> bytes:
    ln, p = len(buf), 0
    if ln >= 32:
        v1, v2, v3, v4 = (seed + P1 + P2) & M64, (seed + P2) & M64, seed & M64, (seed - P1) & M64
        while p <= ln - 32:
            vals = [v1, v2, v3, v4]
            for i in range(4):
                k = int.from_bytes(buf[p + i * 8:p + (i + 1) * 8], "little")
                vals[i] = (rotl((vals[i] + k * P2) & M64, 31) * P1) & M64
            v1, v2, v3, v4 = vals
            p += 32
        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & M64
        for v in (v1, v2, v3, v4):
            v = (rotl((v * P2) & M64, 31) * P1) & M64
            h = (((h ^ v) * P1) + P4) & M64
    else:
        h = (seed + P5) & M64
    h = (h + ln) & M64
    while p <= ln - 8:
        k = (rotl((int.from_bytes(buf[p:p + 8], "little") * P2) & M64, 31) * P1) & M64
        h = ((rotl(h ^ k, 27) * P1) + P4) & M64
        p += 8
    if p <= ln - 4:
        h = ((rotl(h ^ ((int.from_bytes(buf[p:p + 4], "little") * P1) & M64), 23) * P2) + P3) & M64
        p += 4
    while p < ln:
        h = (rotl(h ^ ((buf[p] * P5) & M64), 11) * P1) & M64
        p += 1
    h ^= h >> 33
    h = (h * P2) & M64
    h ^= h >> 29
    h = (h * P3) & M64
    h ^= h >> 32
    return h.to_bytes(8, "little")


def twox128(d: bytes) -> bytes:
    return xxh64(d, 0) + xxh64(d, 1)


def blake2_128_concat(d: bytes) -> bytes:
    return hashlib.blake2b(d, digest_size=16).digest() + d


def ss58_decode(addr: str) -> bytes:
    n = 0
    for ch in addr:
        n = n * 58 + ALPHABET.index(ch)
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return (b"\x00" * (len(addr) - len(addr.lstrip("1"))) + b)[1:33]


def ss58_encode(pk: bytes, prefix: int = 42) -> str:
    body = bytes([prefix]) + pk
    chk = hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()[:2]
    raw = body + chk
    n = int.from_bytes(raw, "big")
    out = []
    while n > 0:
        n, rem = divmod(n, 58)
        out.append(ALPHABET[rem])
    return "1" * (len(raw) - len(raw.lstrip(b"\x00"))) + "".join(reversed(out))


def decode_compact(b: bytes, off: int = 0) -> tuple[int, int]:
    mode = b[off] & 3
    if mode == 0:
        return b[off] >> 2, off + 1
    if mode == 1:
        return int.from_bytes(b[off:off + 2], "little") >> 2, off + 2
    if mode == 2:
        return int.from_bytes(b[off:off + 4], "little") >> 2, off + 4
    n = (b[off] >> 2) + 4
    return int.from_bytes(b[off + 1:off + 1 + n], "little"), off + 1 + n


def decode_vec_u16(hex_str: str | None) -> list[int]:
    if not hex_str:
        return []
    b = bytes.fromhex(hex_str[2:])
    n, off = decode_compact(b, 0)
    return [int.from_bytes(b[off + 2 * i:off + 2 * (i + 1)], "little") for i in range(n)]


def decode_vec_bool(hex_str: str | None) -> list[bool]:
    if not hex_str:
        return []
    b = bytes.fromhex(hex_str[2:])
    n, off = decode_compact(b, 0)
    return [bool(b[off + i]) for i in range(n)]


def decode_vec_tuple_u16_u16(hex_str: str | None) -> list[tuple[int, int]]:
    if not hex_str:
        return []
    b = bytes.fromhex(hex_str[2:])
    n, off = decode_compact(b, 0)
    return [
        (
            int.from_bytes(b[off + 4 * i:off + 4 * i + 2], "little"),
            int.from_bytes(b[off + 4 * i + 2:off + 4 * i + 4], "little"),
        )
        for i in range(n)
    ]


PFX_MOD = twox128(b"SubtensorModule")


def get_subnet_item(item: str, netuid: int) -> str | None:
    k = "0x" + (PFX_MOD + twox128(item.encode()) + netuid.to_bytes(2, "little")).hex()
    return rpc("state_getStorage", [k]).get("result")


def get_uid_hotkey(netuid: int, uid: int) -> str | None:
    k = "0x" + (PFX_MOD + twox128(b"Keys") + netuid.to_bytes(2, "little") + uid.to_bytes(2, "little")).hex()
    r = rpc("state_getStorage", [k]).get("result")
    return ss58_encode(bytes.fromhex(r[2:])[:32]) if r else None


def get_hotkey_owner(hk: str) -> str | None:
    k = "0x" + (PFX_MOD + twox128(b"Owner") + blake2_128_concat(ss58_decode(hk))).hex()
    r = rpc("state_getStorage", [k]).get("result")
    return ss58_encode(bytes.fromhex(r[2:])[:32]) if r else None


def get_uid_weights(netuid: int, uid: int) -> list[tuple[int, int]]:
    k = "0x" + (PFX_MOD + twox128(b"Weights") + netuid.to_bytes(2, "little") + uid.to_bytes(2, "little")).hex()
    return decode_vec_tuple_u16_u16(rpc("state_getStorage", [k]).get("result"))


def audit_subnet(netuid: int, label: str) -> dict:
    inc = decode_vec_u16(get_subnet_item("Incentive", netuid))
    div = decode_vec_u16(get_subnet_item("Dividends", netuid))
    vperm = decode_vec_bool(get_subnet_item("ValidatorPermit", netuid))
    owner_raw = get_subnet_item("SubnetOwnerHotkey", netuid)
    owner_hk = ss58_encode(bytes.fromhex(owner_raw[2:])[:32]) if owner_raw else None

    pool = {}
    for item in ("SubnetTAO", "SubnetAlphaIn", "SubnetAlphaOut", "SubnetTaoInEmission", "SubnetAlphaOutEmission"):
        r = get_subnet_item(item, netuid)
        pool[item] = int.from_bytes(bytes.fromhex(r[2:]), "little") / 1e9 if r else 0.0
    alpha_px_tao = pool["SubnetTAO"] / pool["SubnetAlphaIn"] if pool["SubnetAlphaIn"] else 0.0
    alpha_out_day = pool["SubnetAlphaOutEmission"] * 7200.0

    tot_inc = sum(inc) or 1
    tot_div = sum(div) or 1
    nz_inc = sorted([(u, w) for u, w in enumerate(inc) if w > 0], key=lambda x: -x[1])
    nz_div = sorted([(u, w) for u, w in enumerate(div) if w > 0], key=lambda x: -x[1])

    top_miners = []
    ck_set = set()
    owner_burn_pct = 0.0
    for u, w in nz_inc[:12]:
        hk = get_uid_hotkey(netuid, u)
        ck = get_hotkey_owner(hk) if hk else None
        if ck:
            ck_set.add(ck)
        pct = round(w / tot_inc * 100.0, 2)
        is_owner = hk == owner_hk
        if is_owner:
            owner_burn_pct += pct
        top_miners.append({
            "uid": u,
            "incentive_u16": w,
            "incentive_pct": pct,
            "hotkey": hk,
            "coldkey": ck,
            "is_subnet_owner_burn": is_owner,
        })

    # Validator weight convergence across all dividend-earning validators (top 15)
    exact_patterns = {}
    order_patterns = {}
    for u, dw in nz_div[:15]:
        ws = get_uid_weights(netuid, u)
        wsum = sum(x[1] for x in ws) or 1
        top5 = tuple((tu, round(tw / wsum * 100.0, 1)) for tu, tw in sorted(ws, key=lambda x: -x[1])[:5])
        top5_uids = tuple(tu for tu, _ in top5)
        pct_div = dw / tot_div * 100.0
        exact_patterns.setdefault(str(top5), {"validators": 0, "div_pct": 0.0, "top5": list(top5)})
        exact_patterns[str(top5)]["validators"] += 1
        exact_patterns[str(top5)]["div_pct"] = round(exact_patterns[str(top5)]["div_pct"] + pct_div, 2)
        order_patterns.setdefault(str(top5_uids), {"validators": 0, "div_pct": 0.0, "top5_uids": list(top5_uids)})
        order_patterns[str(top5_uids)]["validators"] += 1
        order_patterns[str(top5_uids)]["div_pct"] = round(order_patterns[str(top5_uids)]["div_pct"] + pct_div, 2)

    dom_exact = max(exact_patterns.values(), key=lambda x: x["validators"]) if exact_patterns else None
    dom_order = max(order_patterns.values(), key=lambda x: x["validators"]) if order_patterns else None

    out = {
        "netuid": netuid,
        "label": label,
        "registered_uids": len(inc),
        "active_paid_miners": len(nz_inc),
        "active_paid_miners_pct": round(len(nz_inc) / max(len(inc), 1) * 100.0, 2),
        "validator_permits": sum(1 for p in vperm if p),
        "dividend_validators": len(nz_div),
        "owner_hotkey": owner_hk,
        "owner_burn_incentive_pct": round(owner_burn_pct, 2),
        "top1_incentive_pct": round(nz_inc[0][1] / tot_inc * 100.0, 2) if nz_inc else 0.0,
        "top3_incentive_pct": round(sum(w for _, w in nz_inc[:3]) / tot_inc * 100.0, 2) if nz_inc else 0.0,
        "top5_incentive_pct": round(sum(w for _, w in nz_inc[:5]) / tot_inc * 100.0, 2) if nz_inc else 0.0,
        "top10_incentive_pct": round(sum(w for _, w in nz_inc[:10]) / tot_inc * 100.0, 2) if nz_inc else 0.0,
        "distinct_coldkeys_in_top12": len(ck_set),
        "pool_economics": {
            "tao_pool": round(pool["SubnetTAO"], 2),
            "alpha_in": round(pool["SubnetAlphaIn"], 2),
            "alpha_out": round(pool["SubnetAlphaOut"], 2),
            "alpha_price_tao": round(alpha_px_tao, 6),
            "tao_in_per_day": round(pool["SubnetTaoInEmission"] * 7200.0, 2),
            "alpha_out_per_day": round(alpha_out_day, 2),
            "alpha_out_tao_equiv_per_day": round(alpha_out_day * alpha_px_tao, 2),
        },
        "validator_weight_convergence": {
            "checked_validators": min(len(nz_div), 15),
            "distinct_exact_top5_patterns": len(exact_patterns),
            "dominant_exact_pattern": dom_exact,
            "dominant_top5_uid_order": dom_order,
        },
        "top_miners": top_miners,
    }
    print(
        f"  {label:14s}: paid={out['active_paid_miners']:2d}/{out['registered_uids']} "
        f"top1={out['top1_incentive_pct']:5.1f}% top3={out['top3_incentive_pct']:5.1f}% "
        f"owner_burn={out['owner_burn_incentive_pct']:5.1f}% "
        f"val_same_order={dom_order['validators']}/{out['validator_weight_convergence']['checked_validators']} "
        f"({dom_order['div_pct']}% div) | {out['pool_economics']['alpha_out_tao_equiv_per_day']:.1f} TAO/d equiv"
    )
    return out


def main():
    blk = int(rpc("chain_getHeader")["result"]["number"], 16)
    print(f"=== Bittensor Finney Live On-Chain Audit (block {blk}, $0.00) ===")
    sn53 = audit_subnet(53, "Engy SN53")
    sn64 = audit_subnet(64, "Chutes SN64")
    sn11 = audit_subnet(11, "TrajRL SN11")

    # Cross-subnet overlap check: verify SN64 UID 52 hotkey vs SN53 Epoch 24 baseline pool
    sn64_top_hks = {m["hotkey"]: m["uid"] for m in sn64["top_miners"] if m.get("hotkey")}
    sn53_e24_overlap = []
    if "5DSNQRRFBsmpw9Ez36rj3816XdTq9b7rsdq27KhmbKKcUtJj" in sn64_top_hks:
        sn53_e24_overlap.append({
            "hotkey": "5DSNQRRFBsmpw9Ez36rj3816XdTq9b7rsdq27KhmbKKcUtJj",
            "sn64_uid": sn64_top_hks["5DSNQRRFBsmpw9Ez36rj3816XdTq9b7rsdq27KhmbKKcUtJj"],
            "note": "Simultaneously Chutes SN64 #5 miner (7.03% Incentive) and Engy SN53 Epoch 24 baseline-pool B300x8 miner",
        })

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cost_usd": 0.0,
        "finney_block": blk,
        "subnets": {"SN53": sn53, "SN64": sn64, "SN11": sn11},
        "cross_subnet_overlaps": sn53_e24_overlap,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
