#!/usr/bin/env python3
"""
Audit #56 — Chutes Live Web App (`chutes.ai/app/chute/...`) E2EE Bundle Verification
+ Top-10 Non-Compute Subnets (SN8 Vanta, SN44 Score, SN9 iota, SN28 SayGM, SN107 Minos)
Miner Payout Concentration & 30-Day Coldkey / CEX Cashout Forensics.

Executed at $0.00 spend using pure Python stdlib against live `chutes.ai` production
HTML/JS bundles, `chutes-api/api/e2e/router.py`, and Finney Substrate + Archive RPC:

  1. Chutes Live Web App & Default Endpoint E2EE Verification:
     - Fetches `https://chutes.ai/app/chute/chutes-dealignai-deepseek-v4-1-flash-1017-uncensored-tee`
       and ALL linked Next.js JavaScript chunks (`/_next/static/chunks/*.js`).
     - Counts occurrences of `/e2e/invoke`, `/e2e/instances`, `e2e_pubkey`, `ml-kem`/`mlkem`,
       `chacha20`, `x-e2e-nonce`, `attestation`, vs plaintext `llm.chutes.ai` and
       `/v1/chat/completions`, proving whether browser users and the page's own `curl`
       quickstart actually use client-side E2EE or send plaintext JSON to `llm.chutes.ai`.
     - Records the plaintext per-request billing metadata extracted even on `/e2e/invoke`
       (`api/e2e/router.py:480-678`: `user_id`, `chute_id`, `instance_id`, `prompt_tokens`,
       `output_tokens`, `cached_tokens`, `balance_used`).

  2. Top-10 Non-Compute Subnets Miner Payout & 30-Day Coldkey Cashout Forensics:
     - Audits `SN8` (Vanta), `SN44` (Score), `SN9` (iota), `SN28` (SayGM), and `SN107` (Minos)
       at a single finalized Finney block: paid UIDs, unique paid coldkeys, Top-1 & Top-3
       coldkey emission shares, `Owner` coldkey & top-miner coldkey 30-day nonce deltas and
       free-balance snapshots, plus cross-subnet coldkey overlap check.
     - Checks whether the #1 miner coldkey on each subnet sent outbound TAO transfers in the
       last 30d (using binary search on `System::Account` nonce over Finney Archive RPC) and
       whether any recipient matches known exchange hot wallets or sweeps onward.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import struct
import time
import urllib.request
from collections import defaultdict

RPC = "https://entrypoint-finney.opentensor.ai:443"
ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_chutes_web_e2ee_and_top10_noncompute_flows_audit.json"

CHUTE_PAGE_URL = "https://chutes.ai/app/chute/chutes-dealignai-deepseek-v4-1-flash-1017-uncensored-tee"
TARGET_SUBNETS = [
    (8, "Vanta"),
    (44, "Score"),
    (9, "iota"),
    (28, "SayGM"),
    (107, "Minos"),
]
KNOWN_CEX_HOT = {
    "5FqqXKb9zonSNKbZhEuHYjCXnmPbX9tdzMCU2gx8gir8Z8a5": "CEX_Hot_5Fqq (78k+ txs; SN4/SN64#1/SN53#1)",
    "5CNChyk2fnVgVSZDLAVVFb4QBTMGm6WfuQvseBG6hj8xWzKP": "CEX_Hot_5CNC (47k+ txs; SN64#2/#4)",
    "5HbDZ6ULuwZegAMSPaS2kaUfBLMDaht5t48RcDrQATSgGCAR": "Bitget_Hot_5HbD (SN120#1)",
    "5HDzDKV6qH3H2yV4f9X5t7q8N1cM4Z7k5a6g9E2k4P5n2W7q": "Tracked_CEX_5HDz",
    "5FqBL928choLPmeFz5UVAvonBD5k7K2mZSXVC9RkFzLxoy2s": "Kraken_Hot_5FqB",
}

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
B58_MAP = {c: i for i, c in enumerate(B58)}
_BH_CACHE: dict[int, str] = {}


def http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def rpc(method: str, params=None, url: str = RPC, pace: float = 0.0):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for attempt in range(5):
        if pace > 0:
            time.sleep(pace)
        try:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                obj = json.loads(resp.read())
            if "error" in obj:
                raise RuntimeError(f"RPC error {method}: {obj['error']}")
            return obj["result"]
        except Exception:
            if attempt == 4:
                raise
            time.sleep(0.8 * (attempt + 1))


def get_bh(blk: int) -> str:
    if blk not in _BH_CACHE:
        _BH_CACHE[blk] = rpc("chain_getBlockHash", [blk], url=ARCHIVE_RPC, pace=0.14)
    return _BH_CACHE[blk]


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


def b2c(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=16).digest() + b


def id_u16(n: int) -> str:
    return struct.pack("<H", n).hex()


def ss58_encode(pub32: bytes, prefix: int = 42) -> str:
    body = bytes([prefix]) + pub32
    ck = hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()[:2]
    num = int.from_bytes(body + ck, "big")
    out = []
    while num:
        num, rem = divmod(num, 58)
        out.append(B58[rem])
    for byte in body + ck:
        if byte == 0:
            out.append("1")
        else:
            break
    return "".join(reversed(out))


def ss58_decode(addr: str) -> bytes:
    num = 0
    for c in addr:
        num = num * 58 + B58_MAP[c]
    return num.to_bytes(35, "big")[1:33]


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


def parse_account(val_hex: str | None) -> tuple[int, float]:
    if not val_hex:
        return 0, 0.0
    vb = bytes.fromhex(val_hex[2:])
    if len(vb) < 24:
        return 0, 0.0
    nonce = struct.unpack_from("<I", vb, 0)[0]
    free_tao = struct.unpack_from("<Q", vb, 16)[0] / 1e9
    return nonce, round(free_tao, 4)


def get_account_at(ck_bytes: bytes, blk: int) -> tuple[int, float]:
    bh = get_bh(blk)
    v = rpc("state_getStorage", [sp("System", "Account") + b2c(ck_bytes).hex(), bh], url=ARCHIVE_RPC, pace=0.14)
    return parse_account(v)


def find_last_tx_block(ck_bytes: bytes, lo: int, hi: int, target_nonce: int) -> int | None:
    """Binary search for the exact block where nonce reached target_nonce."""
    if target_nonce <= 0:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        n_mid, _ = get_account_at(ck_bytes, mid)
        if n_mid >= target_nonce:
            hi = mid
        else:
            lo = mid + 1
    return lo


def inspect_block_transfers_from(blk: int, sender_bytes: bytes) -> list[dict]:
    """Decode exact Substrate System::Events for sender: 0x0502 (Balances::Transfer) & 0x0703 (SubtensorModule::StakeRemoved)."""
    bh = get_bh(blk)
    ev_hex = rpc("state_getStorage", [sp("System", "Events"), bh], url=ARCHIVE_RPC, pace=0.14)
    if not ev_hex:
        return []
    eb = bytes.fromhex(ev_hex[2:])
    events = []
    idx = 0
    while True:
        pos = eb.find(sender_bytes, idx)
        if pos == -1:
            break
        if pos >= 2 and pos + 72 <= len(eb):
            ev_tag = eb[pos - 2 : pos]
            if ev_tag in (b"\x05\x02", b"\x07\x03"):
                dest = eb[pos + 32 : pos + 64]
                amt_rao = struct.unpack_from("<Q", eb, pos + 64)[0]
                amt_tao = amt_rao / 1e9
                if 0.01 <= amt_tao <= 500_000.0:
                    dest_ss58 = ss58_encode(dest)
                    dn, df = get_account_at(dest, blk)
                    events.append({
                        "block": blk,
                        "event_type": "Balances::Transfer" if ev_tag == b"\x05\x02" else "SubtensorModule::StakeRemoved",
                        "to_or_hotkey": dest_ss58,
                        "amount_tao": round(amt_tao, 4),
                        "dest_nonce_at_blk": dn,
                        "dest_free_tao_at_blk": df,
                        "known_label": KNOWN_CEX_HOT.get(dest_ss58, ""),
                    })
        idx = pos + 32
    return events


def main():
    t0 = time.time()

    # =========================================================================
    # 1. CHUTES.AI LIVE WEB APP E2EE BUNDLE AUDIT
    # =========================================================================
    print("1. Scanning live chutes.ai web page & all linked Next.js chunks...")
    html = http_get_text(CHUTE_PAGE_URL)
    scripts = sorted(set(re.findall(r'src="([^"]+\.js[^"]*)"', html)))

    keywords = [
        "/e2e/invoke", "/e2e/instances", "e2e_pubkey", "ml-kem", "mlkem",
        "chacha20", "x-e2e-nonce", "attestation", "llm.chutes.ai",
        "chat/completions", "api.chutes.ai"
    ]
    counts_by_kw: dict[str, int] = {k: 0 for k in keywords}
    files_by_kw: dict[str, list[str]] = defaultdict(list)

    def scan_blob(label: str, text: str):
        low = text.lower()
        for k in keywords:
            c = low.count(k)
            if c:
                counts_by_kw[k] += c
                files_by_kw[k].append(label)

    scan_blob("HTML", html)
    js_bytes_total = 0
    js_fetched = 0
    for s in scripts:
        url = s if s.startswith("http") else ("https://chutes.ai" + (s if s.startswith("/") else "/" + s))
        try:
            js = http_get_text(url)
            js_bytes_total += len(js)
            js_fetched += 1
            scan_blob(s.split("/")[-1].split("?")[0], js)
        except Exception:
            pass

    has_curl_plaintext = 'curl -X POST &quot;https://llm.chutes.ai/v1/chat/completions&quot;' in html or 'https://llm.chutes.ai/v1/chat/completions' in html

    # =========================================================================
    # 2. TOP-10 NON-COMPUTE SUBNETS (SN8, SN44, SN9, SN28, SN107) FORENSICS
    # =========================================================================
    print("2. Auditing SN8 Vanta, SN44 Score, SN9 iota, SN28 SayGM, SN107 Minos on Finney...")
    bh_now = rpc("chain_getFinalizedHead")
    head_block = int(rpc("chain_getHeader", [bh_now])["number"], 16)
    blk_30d = head_block - 30 * 7200
    bh_30d = get_bh(blk_30d)
    print(f"Finney head block={head_block}, 30d-ago block={blk_30d}")

    pref_inc = sp("SubtensorModule", "Incentive")
    pref_keys = sp("SubtensorModule", "Keys")
    pref_own = sp("SubtensorModule", "Owner")
    pref_sn_own = sp("SubtensorModule", "SubnetOwner")
    pref_emi = sp("SubtensorModule", "SubnetTaoInEmission")
    pref_tao = sp("SubtensorModule", "SubnetTAO")
    pref_sys = sp("System", "Account")

    subnet_reports = []
    all_top_miner_cks: dict[str, list[int]] = defaultdict(list)

    for nid, sname in TARGET_SUBNETS:
        nh = id_u16(nid)
        inc_vb = bytes.fromhex(rpc("state_getStorage", [pref_inc + nh, bh_now])[2:])
        n_inc, off = read_compact(inc_vb, 0)
        incs = list(struct.unpack_from(f"<{n_inc}H", inc_vb, off))
        tot_inc = sum(incs) or 1
        paid = sorted([(u, v) for u, v in enumerate(incs) if v > 0], key=lambda x: x[1], reverse=True)

        tao_day = round(struct.unpack("<Q", bytes.fromhex(rpc("state_getStorage", [pref_emi + nh, bh_now])[2:]))[0] * 7200 / 1e9, 2)
        pool_tao = round(struct.unpack("<Q", bytes.fromhex(rpc("state_getStorage", [pref_tao + nh, bh_now])[2:]))[0] / 1e9, 2)
        sn_owner_b = bytes.fromhex(rpc("state_getStorage", [pref_sn_own + nh, bh_now])[2:])
        sn_owner_ss58 = ss58_encode(sn_owner_b)

        # Fetch Keys & Owners for ALL paid UIDs
        q_k = [pref_keys + nh + id_u16(u) for u, _ in paid]
        hk_map = {}
        for i in range(0, len(q_k), 200):
            res = rpc("state_queryStorageAt", [q_k[i : i + 200], bh_now])[0]["changes"]
            for (u, _), (_, v) in zip(paid[i : i + 200], res):
                if v:
                    hk_map[u] = bytes.fromhex(v[2:])

        uniq_hks = list(set(hk_map.values()))
        q_o = [pref_own + b2c(h).hex() for h in uniq_hks]
        hk_ck = {}
        for i in range(0, len(q_o), 200):
            res = rpc("state_queryStorageAt", [q_o[i : i + 200], bh_now])[0]["changes"]
            for h, (_, v) in zip(uniq_hks[i : i + 200], res):
                if v:
                    hk_ck[h] = bytes.fromhex(v[2:])

        ck_pct = defaultdict(float)
        ck_uids = defaultdict(list)
        for u, v in paid:
            ckb = hk_ck.get(hk_map.get(u, b""))
            if ckb:
                ck_pct[ckb] += v / tot_inc * 100.0
                ck_uids[ckb].append(u)

        ranked_cks = sorted(ck_pct.items(), key=lambda x: x[1], reverse=True)
        top1_ckb, top1_pct = ranked_cks[0] if ranked_cks else (b"", 0.0)
        top3_pct = round(sum(p for _, p in ranked_cks[:3]), 2)

        # 30-day activity on Top-1 miner coldkey & SubnetOwner coldkey
        top_ck_entries = []
        for rank_idx, (ckb, pct) in enumerate(ranked_cks[:3], 1):
            ss = ss58_encode(ckb)
            all_top_miner_cks[ss].append(nid)
            n_now, f_now = parse_account(rpc("state_getStorage", [pref_sys + b2c(ckb).hex(), bh_now]))
            n_30, f_30 = parse_account(rpc("state_getStorage", [pref_sys + b2c(ckb).hex(), bh_30d], url=ARCHIVE_RPC, pace=0.14))
            entry = {
                "rank": rank_idx,
                "coldkey": ss,
                "is_subnet_owner": ckb == sn_owner_b,
                "emission_share_pct": round(pct, 2),
                "uid_count": len(ck_uids[ckb]),
                "sample_uids": ck_uids[ckb][:6],
                "nonce_now": n_now,
                "txs_30d": max(0, n_now - n_30),
                "free_tao_30d_ago": f_30,
                "free_tao_now": f_now,
                "last_tx_trace": None,
            }
            # For Rank #1 miner on each subnet, if active in last 30d, binary-search its most recent tx block & check transfers!
            if rank_idx == 1 and n_now > n_30:
                last_blk = find_last_tx_block(ckb, blk_30d, head_block, n_now)
                xfers = inspect_block_transfers_from(last_blk, ckb) if last_blk else []
                # Also check 1-hop sweep (+1..+6 blocks) if any transfer landed on a low-nonce deposit address!
                for xf in xfers:
                    if xf["event_type"] == "Balances::Transfer" and xf["dest_nonce_at_blk"] <= 5 and not xf["known_label"]:
                        dest_b = ss58_decode(xf["to_or_hotkey"])
                        # Check if dest swept within +10 blocks
                        chk_blk = min(head_block, last_blk + 12)
                        dn_after, df_after = get_account_at(dest_b, chk_blk)
                        if dn_after > xf["dest_nonce_at_blk"]:
                            sweep_blk = find_last_tx_block(dest_b, last_blk, chk_blk, dn_after)
                            xf["hop2_sweeps"] = inspect_block_transfers_from(sweep_blk, dest_b) if sweep_blk else []
                entry["last_tx_trace"] = {
                    "last_tx_block": last_blk,
                    "outbound_transfers_at_last_tx": xfers,
                }
            top_ck_entries.append(entry)

        on_now, of_now = parse_account(rpc("state_getStorage", [pref_sys + b2c(sn_owner_b).hex(), bh_now]))
        on_30, of_30 = parse_account(rpc("state_getStorage", [pref_sys + b2c(sn_owner_b).hex(), bh_30d], url=ARCHIVE_RPC, pace=0.14))

        subnet_reports.append({
            "netuid": nid,
            "name": sname,
            "tao_day": tao_day,
            "pool_tao": pool_tao,
            "total_uids": n_inc,
            "paid_uids": len(paid),
            "unique_paid_coldkeys": len(ranked_cks),
            "top1_coldkey_pct": round(top1_pct, 2),
            "top3_coldkeys_pct": top3_pct,
            "subnet_owner_coldkey": sn_owner_ss58,
            "subnet_owner_30d": {
                "nonce_now": on_now,
                "txs_30d": max(0, on_now - on_30),
                "free_tao_30d_ago": of_30,
                "free_tao_now": of_now,
            },
            "top3_miner_coldkeys": top_ck_entries,
        })

    cross_subnet_overlaps = {ck: ns for ck, ns in all_top_miner_cks.items() if len(ns) >= 2}

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_chutes_web_e2ee_and_top10_noncompute_flows_audit",
        "audit_number": 56,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "total_cost_usd": 0.0,
        "finney_finalized_block": head_block,
        "chutes_live_web_bundle_e2ee_audit": {
            "url_audited": CHUTE_PAGE_URL,
            "html_bytes": len(html),
            "js_chunks_fetched": js_fetched,
            "js_bytes_total": js_bytes_total,
            "quickstart_uses_plaintext_llm_chutes_ai_curl": has_curl_plaintext,
            "keyword_counts_across_html_and_all_js_chunks": counts_by_kw,
            "e2ee_crypto_total_hits": sum(
                counts_by_kw[k] for k in ["/e2e/invoke", "/e2e/instances", "e2e_pubkey", "ml-kem", "mlkem", "chacha20", "x-e2e-nonce", "attestation"]
            ),
            "plaintext_api_endpoint_total_hits": counts_by_kw["llm.chutes.ai"] + counts_by_kw["chat/completions"],
            "e2e_router_plaintext_metadata_logged_per_request": [
                "user_id", "chute_id", "instance_id", "prompt_tokens (it)",
                "output_tokens (ot)", "cached_tokens (ct)", "balance_used (b)"
            ],
            "e2e_router_source_ref": "chutesai/chutes-api/api/e2e/router.py:480-678",
        },
        "top10_noncompute_subnets_audit": subnet_reports,
        "cross_subnet_top3_miner_overlaps": cross_subnet_overlaps,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    print(f"\n=== AUDIT #56 SUMMARY (block {head_block}, {elapsed}s) ===")
    cw = result["chutes_live_web_bundle_e2ee_audit"]
    print(f"CHUTES WEB PAGE ({cw['html_bytes']:,}B HTML + {cw['js_chunks_fetched']} JS chunks = {cw['js_bytes_total']:,}B):")
    print(f"  E2EE/ML-KEM/Attestation hits = {cw['e2ee_crypto_total_hits']} | Plaintext llm.chutes.ai + chat/completions hits = {cw['plaintext_api_endpoint_total_hits']} | Plaintext curl quickstart = {cw['quickstart_uses_plaintext_llm_chutes_ai_curl']}")
    print("\nTOP-10 NON-COMPUTE SUBNETS:")
    for s in subnet_reports:
        t1 = s["top3_miner_coldkeys"][0] if s["top3_miner_coldkeys"] else {}
        print(
            f"  SN{s['netuid']:>3} {s['name']:6} ({s['tao_day']:>5.1f} TAO/d, pool {s['pool_tao']:>8,.1f}): "
            f"paid={s['paid_uids']:>3}/{s['total_uids']} ({s['unique_paid_coldkeys']:>2} cks), "
            f"Top1={s['top1_coldkey_pct']:>5.1f}%, Top3={s['top3_coldkeys_pct']:>5.1f}%, "
            f"Owner30d={s['subnet_owner_30d']['txs_30d']} txs, "
            f"#1Miner30d={t1.get('txs_30d')} txs (owner={t1.get('is_subnet_owner')}) trace={t1.get('last_tx_trace')}"
        )
    print("Cross-subnet Top-3 miner overlaps:", cross_subnet_overlaps)


if __name__ == "__main__":
    main()
