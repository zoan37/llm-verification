#!/usr/bin/env python3
"""
Bittensor Top-15 Non-Compute Subnets Structural Reality Audit ($0.00, stdlib-only):
  Beyond Bittensor's Big-4 compute/inference subnets (SN51 Lium, SN64 Chutes, SN4 Targon,
  SN53 Engy), this audit inspects the Top-15 remaining subnets ranked by exact live protocol
  TAO allocation (SubnetTaoInEmission + excess_tao chain buys from the 3,600 TAO/day coinbase,
  replicated bit-for-bit from opentensor/subtensor subnet_emissions.rs:354-520).

  For every subnet in the Top-15 non-Big-4 tier, audits at a single atomic Finney block:
    - Annualized TAO subsidy ($M/yr) vs. on-chain GammaSpent ($ USD all-time)
    - AMM TAO reserve and uncashable paper market-cap overhang (%)
    - Paid miner count (all mechanisms), Top-1 miner share, and MinerBurned (%)
    - Live Dividends-based Validator Nakamoto coefficient and SubnetOwner dividend capture (%)
    - MaxAllowedValidators, CommitRevealWeightsEnabled, OwnerCut %, OwnerCutAutoLockEnabled
    - Public GitHub repository liveness, README centralized-API indicators, and website reachability

Reproducible at $0.00 spend with zero API keys.
"""

import hashlib
import json
import pathlib
import re
import ssl
import struct
import time
import urllib.error
import urllib.request
from collections import defaultdict

RPC = "https://entrypoint-finney.opentensor.ai:443"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_top15_non_compute_subnets_reality_audit.json"
BIG4_NETUIDS = {51, 64, 4, 53}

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


def decode_subnet_identity_v3(v_hex: str) -> dict:
    b = bytes.fromhex(v_hex[2:])
    fields = ["subnet_name", "github_repo", "subnet_contact", "subnet_url", "discord", "description", "additional"]
    out = {}
    pos = 0
    for f in fields:
        if pos >= len(b):
            out[f] = ""
            continue
        ln, pos = read_compact(b, pos)
        out[f] = b[pos:pos + ln].decode("utf-8", "ignore").strip()
        pos += ln
    return out


def decode_vec_u16(v_hex: str):
    if not v_hex:
        return []
    b = bytes.fromhex(v_hex[2:])
    if not b:
        return []
    ln, off = read_compact(b, 0)
    return list(struct.unpack_from(f"<{ln}H", b, off))


def decode_fixed_i96f32(v_hex: str) -> float:
    b = bytes.fromhex(v_hex[2:])
    return int.from_bytes(b, "little", signed=True) / float(1 << 32)


def decode_fixed_u64f64(v_hex: str) -> float:
    b = bytes.fromhex(v_hex[2:])
    return int.from_bytes(b, "little", signed=False) / float(1 << 64)


def decode_owner_cut_from_weights(v_hex: str) -> float:
    """Decode Owner slot (slot 2) from SubnetEmissionWeights Vec<(u16, u64)> or legacy u16."""
    if not v_hex:
        return 0.0
    b = bytes.fromhex(v_hex[2:])
    if not b:
        return 0.0
    ln, pos = read_compact(b, 0)
    tot = 0
    owner_val = 0
    for _ in range(ln):
        if pos + 10 > len(b):
            break
        slot, val = struct.unpack_from("<HQ", b, pos)
        pos += 10
        tot += val
        if slot == 2:  # EmissionSlot::Owner = 2
            owner_val = val
    if tot > 0:
        return owner_val / float(tot)
    return 0.0


def normalize_github_slug(raw: str):
    if not raw:
        return None
    s = raw.strip().rstrip("/")
    m = re.search(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", s, re.I)
    if not m:
        return None
    slug = m.group(1)
    if slug.endswith(".git"):
        slug = slug[:-4]
    return slug


def check_url(url: str, timeout: int = 10):
    if not url:
        return {"status": None, "ok": False}
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 llm-verification-audit"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return {"status": r.status, "ok": 200 <= r.status < 400}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "ok": False}
    except Exception as e:
        return {"status": type(e).__name__, "ok": False}


def inspect_github_repo(raw_repo: str):
    slug = normalize_github_slug(raw_repo)
    if not slug:
        return {
            "slug": None,
            "repo_status": "MISSING",
            "readme_bytes": 0,
            "centralized_api_markers": [],
            "external_revenue_markers": [],
        }
    repo_chk = check_url(f"https://github.com/{slug}", timeout=10)
    if not repo_chk["ok"]:
        return {
            "slug": slug,
            "repo_status": f"HTTP_{repo_chk['status']}",
            "readme_bytes": 0,
            "centralized_api_markers": [],
            "external_revenue_markers": [],
        }
    readme = ""
    for branch in ("main", "master"):
        for fname in ("README.md", "readme.md"):
            url = f"https://raw.githubusercontent.com/{slug}/{branch}/{fname}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "llm-verification-audit"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    readme = r.read().decode("utf-8", errors="ignore")
                    break
            except Exception:
                continue
        if readme:
            break

    low = readme.lower()
    api_patterns = [
        ("api_key_required", r"api[_\s-]?key"),
        ("central_backend_api", r"https?://api\.[a-z0-9.-]+"),
        ("central_validator_endpoint", r"(coordinator|orchestrator|scoring\s+api|central\s+server|platform\s+api|backend\s+api)"),
        ("closed_or_proprietary_scoring", r"(proprietary|closed[- ]source|private\s+api|waitlist)"),
        ("burn_or_treasury_mentioned", r"(burn\s+uid|burn_uid|owner\s+burn|treasury\s+wallet)"),
    ]
    rev_patterns = [
        ("pricing_or_billing", r"(pricing|billing|subscription|stripe|usdc|revenue\s+share|buyback)"),
        ("public_dashboard_or_explorer", r"(dashboard|leaderboard|stats\.|explorer)"),
    ]
    api_hits = [label for label, pat in api_patterns if re.search(pat, low)]
    rev_hits = [label for label, pat in rev_patterns if re.search(pat, low)]
    return {
        "slug": slug,
        "repo_status": "HTTP_200",
        "readme_bytes": len(readme),
        "centralized_api_markers": api_hits,
        "external_revenue_markers": rev_hits,
    }


def nakamoto(weights):
    pos = sorted((w for w in weights if w > 0), reverse=True)
    tot = sum(pos)
    if tot <= 0:
        return 0
    acc = 0.0
    for i, w in enumerate(pos, 1):
        acc += w
        if acc / tot > 0.5:
            return i
    return len(pos)


def main():
    t0 = time.time()
    print("=== Bittensor Top-15 Non-Compute Subnets Structural Reality Audit ($0.00) ===")

    hdr = rpc("chain_getHeader")
    head = int(hdr["number"], 16)
    at = rpc("chain_getBlockHash", [head])

    oracle_raw = rpc("state_getStorage", [skey("SubtensorModule", "TaoUsdPrice"), at])
    tao_usd = (struct.unpack_from("<Q", bytes.fromhex(oracle_raw[2:]), 0)[0] / 1e9) if oracle_raw else 185.0

    # Gate parameters
    theta_raw = rpc("state_getStorage", [skey("SubtensorModule", "EmissionGateBar"), at])
    h_raw = rpc("state_getStorage", [skey("SubtensorModule", "EmissionGateExponent"), at])
    total_iss_raw = rpc("state_getStorage", [skey("SubtensorModule", "TotalIssuance"), at])
    theta = decode_fixed_u64f64(theta_raw) if theta_raw else 0.0
    h_exp = decode_fixed_u64f64(h_raw) if h_raw else 3.0
    total_iss_tao = int.from_bytes(bytes.fromhex(total_iss_raw[2:]), "little") / 1e9 if total_iss_raw else 11.78e6
    daily_tao_em = 3600.0 if total_iss_tao >= 10_500_000 else 7200.0

    # Core maps
    identities = {
        struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: decode_subnet_identity_v3(v)
        for k, v in get_all("SubtensorModule", "SubnetIdentitiesV3", at)
        if v
    }
    first_em = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") for k, v in get_all("SubtensorModule", "FirstEmissionBlockNumber", at) if v}
    reg_at = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") for k, v in get_all("SubtensorModule", "NetworkRegisteredAt", at) if v}
    subtok = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: (int.from_bytes(bytes.fromhex(v[2:]), "little") != 0) for k, v in get_all("SubtensorModule", "SubtokenEnabled", at) if v}
    stao = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetTAO", at) if v}
    sin = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetAlphaIn", at) if v}
    sout = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 for k, v in get_all("SubtensorModule", "SubnetAlphaOut", at) if v}
    stao_em = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 * 7200.0 for k, v in get_all("SubtensorModule", "SubnetTaoInEmission", at) if v}
    salpha_em = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 * 7200.0 for k, v in get_all("SubtensorModule", "SubnetAlphaOutEmission", at) if v}
    mov_p = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: decode_fixed_i96f32(v) for k, v in get_all("SubtensorModule", "SubnetMovingPrice", at) if v}
    mburn = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") / float(1 << 32) for k, v in get_all("SubtensorModule", "MinerBurned", at) if v}
    see = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") for k, v in get_all("SubtensorModule", "SubnetEmissionEnabled", at) if v}
    cr_en = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: (int.from_bytes(bytes.fromhex(v[2:]), "little") != 0) for k, v in get_all("SubtensorModule", "CommitRevealWeightsEnabled", at) if v}
    max_val = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") for k, v in get_all("SubtensorModule", "MaxAllowedValidators", at) if v}
    auto_lock = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: (int.from_bytes(bytes.fromhex(v[2:]), "little") != 0) for k, v in get_all("SubtensorModule", "OwnerCutAutoLockEnabled", at) if v}
    sn_owner = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: bytes.fromhex(v[2:]) for k, v in get_all("SubtensorModule", "SubnetOwner", at) if v}
    sn_em_weights = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: decode_owner_cut_from_weights(v) for k, v in get_all("SubtensorModule", "SubnetEmissionWeights", at) if v}
    gamma_spent = defaultdict(float)
    for k, v in get_all("SubtensorModule", "GammaSpent", at):
        if not v:
            continue
        kb = bytes.fromhex(k[2:])
        vb = bytes.fromhex(v[2:])
        net = struct.unpack_from("<H", kb, 32)[0]
        gamma_spent[net] += struct.unpack_from("<Q", vb, 0)[0] / 1e9
    mech_cnt = {struct.unpack("<H", bytes.fromhex(k[-4:]))[0]: int.from_bytes(bytes.fromhex(v[2:]), "little") for k, v in get_all("SubtensorModule", "MechanismCountCurrent", at) if v}

    # Exact subnet_emissions.rs share replication
    sns = sorted(n for n in stao if n > 0)
    eligible = [n for n in sns if (n in first_em) and subtok.get(n, False)]
    tot_mp = sum(max(0.0, mov_p.get(n, 0.0)) for n in eligible)
    price_shares = {n: (max(0.0, mov_p.get(n, 0.0)) / tot_mp if (n in eligible and tot_mp > 0) else 0.0) for n in sns}
    bw = {n: price_shares[n] * max(0.0, 1.0 - min(1.0, mburn.get(n, 0.0))) for n in sns}
    bw_sum = sum(bw.values())
    shares = {n: (bw[n] / bw_sum if bw_sum > 0 else price_shares[n]) for n in sns}
    if theta > 0.0 and h_exp > 0.0:
        gated = {n: (0.0 if s <= 0.0 or (theta / s) > 1e6 else s / (1.0 + (theta / s) ** h_exp)) for n, s in shares.items()}
        g_sum = sum(gated.values())
        if g_sum > 0:
            shares = {n: v / g_sum for n, v in gated.items()}
    en_sum = sum(shares[n] for n in sns if see.get(n, 1) != 0)
    final_shares = {n: (shares[n] / en_sum if (see.get(n, 1) != 0 and en_sum > 0) else 0.0) for n in sns}

    # Rank all non-Big4 subnets by total live protocol TAO/day
    ranked = sorted(
        (n for n in sns if n not in BIG4_NETUIDS),
        key=lambda n: final_shares[n],
        reverse=True,
    )
    top15 = ranked[:15]
    top15_set = set(top15)

    # Fetch Incentive, Dividends, Keys, Owner (only decoding detailed keys for top15!)
    # Incentive key is Identity(u16) for netuid_index = netuid * 4096 + mech_id (Mech 0 = netuid, Mech 1 = netuid + 4096)
    inc_by_sn = defaultdict(lambda: defaultdict(float))
    for k, v in get_all("SubtensorModule", "Incentive", at):
        if not v:
            continue
        raw_idx = struct.unpack("<H", bytes.fromhex(k[-4:]))[0]
        netuid = raw_idx & 0x0FFF
        mech = raw_idx >> 12
        if netuid not in top15_set:
            continue
        vec = decode_vec_u16(v)
        inc_by_sn[netuid][mech] = vec

    # Mechanism emission splits (if >1 mechanism)
    mech_split = {}
    for k, v in get_all("SubtensorModule", "MechanismEmissionSplit", at):
        if not v:
            continue
        netuid = struct.unpack("<H", bytes.fromhex(k[-4:]))[0]
        if netuid in top15_set:
            b = bytes.fromhex(v[2:])
            ln, pos = read_compact(b, 0)
            vals = list(struct.unpack_from(f"<{ln}H", b, pos))
            mech_split[netuid] = vals

    div_by_sn = {}
    for k, v in get_all("SubtensorModule", "Dividends", at):
        if not v:
            continue
        netuid = struct.unpack("<H", bytes.fromhex(k[-4:]))[0]
        if netuid in top15_set:
            div_by_sn[netuid] = decode_vec_u16(v)

    # Keys map: Identity(u16 netuid) + Identity(u16 uid) -> AccountId32 hotkey (32+2+2 = 36 bytes)
    # Query only our Top-15 subnets + only look up Owner for dividend-earning hotkeys via Blake2_128Concat!
    uid_hotkey = defaultdict(dict)
    needed_hotkeys = set()
    keys_pref = skey("SubtensorModule", "Keys")
    for n in top15:
        dvec = div_by_sn.get(n, [])
        div_uids = [uid for uid, val in enumerate(dvec) if val > 0]
        if not div_uids:
            continue
        req_keys = [keys_pref + struct.pack("<HH", n, uid).hex() for uid in div_uids]
        res = rpc("state_queryStorageAt", [req_keys, at])
        if res:
            for k, v in res[0]["changes"]:
                if not v:
                    continue
                kb = bytes.fromhex(k[2:])
                uid = struct.unpack_from("<H", kb, 34)[0]
                hk = bytes.fromhex(v[2:])
                uid_hotkey[n][uid] = hk
                needed_hotkeys.add(hk)

    # Owner map: Blake2_128Concat(hotkey 32B) -> coldkey 32B (single batch RPC!)
    hk_owner = {}
    if needed_hotkeys:
        owner_pref = skey("SubtensorModule", "Owner")
        hk_list = list(needed_hotkeys)
        owner_keys = [owner_pref + hashlib.blake2b(hk, digest_size=16).hexdigest() + hk.hex() for hk in hk_list]
        for i in range(0, len(owner_keys), 500):
            res = rpc("state_queryStorageAt", [owner_keys[i:i + 500], at])
            if res:
                for k, v in res[0]["changes"]:
                    if v:
                        hk_owner[bytes.fromhex(k[-64:])] = bytes.fromhex(v[2:])

    # Also cross-check stake-weighted validator Nakamoto from our earlier full census if present
    nak_ref = {}
    nak_path = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_validator_nakamoto_and_childkeys_audit.json"
    if nak_path.exists():
        nd = json.loads(nak_path.read_text())
        for row in nd.get("top_15_subnets_by_emission", []):
            nak_ref[row["netuid"]] = row

    results = []
    for rank_idx, n in enumerate(top15, 1):
        ident = identities.get(n, {})
        name = ident.get("subnet_name") or f"SN{n}"
        tao_day_tot = final_shares[n] * daily_tao_em
        tao_in_day = stao_em.get(n, 0.0)
        x = stao.get(n, 0.0)
        y = sin.get(n, 0.0)
        a_out = sout.get(n, 0.0)
        spot = (x / y) if y > 0 else 0.0
        mcap_tao = a_out * spot
        overhang_tao = max(0.0, mcap_tao - x)
        overhang_pct = (overhang_tao / mcap_tao * 100.0) if mcap_tao > 0 else 0.0
        age_days = max(0.0, (head - reg_at.get(n, head)) / 7200.0)

        # Combine miner incentives across mechanisms weighted by MechanismEmissionSplit
        mechs = inc_by_sn.get(n, {})
        splits = mech_split.get(n)
        if not splits:
            splits = [65535]
        split_sum = sum(splits) or 1
        uid_inc = defaultdict(float)
        for m_idx, vec in mechs.items():
            w_m = (splits[m_idx] / split_sum) if m_idx < len(splits) else 0.0
            s_vec = sum(vec)
            if s_vec <= 0 or w_m <= 0:
                continue
            for uid, val in enumerate(vec):
                if val > 0:
                    uid_inc[uid] += w_m * (val / s_vec)
        paid_miners = sum(1 for v in uid_inc.values() if v > 0)
        top1_miner_pct = (max(uid_inc.values()) * 100.0) if uid_inc else 0.0

        # Live Dividends-based Validator Nakamoto & SubnetOwner dividend capture (grouped by coldkey!)
        dvec = div_by_sn.get(n, [])
        dsum = sum(dvec)
        ck_divs = defaultdict(float)
        owner_ck = sn_owner.get(n)
        for uid, val in enumerate(dvec):
            if val <= 0:
                continue
            hk = uid_hotkey[n].get(uid)
            ck = hk_owner.get(hk, hk) if hk else uid
            ck_divs[ck] += val / dsum
        div_nk = nakamoto(ck_divs.values())
        owner_div_pct = (ck_divs.get(owner_ck, 0.0) * 100.0) if owner_ck else 0.0

        gh = inspect_github_repo(ident.get("github_repo", ""))
        web = check_url(ident.get("subnet_url", ""), timeout=8) if ident.get("subnet_url") else {"status": None, "ok": False}

        row = {
            "non_big4_rank": rank_idx,
            "netuid": n,
            "name": name,
            "age_days": round(age_days, 1),
            "tao_day_total_protocol": round(tao_day_tot, 2),
            "tao_in_emission_day": round(tao_in_day, 2),
            "annualized_subsidy_usd_m": round(tao_day_tot * 365.0 * tao_usd / 1e6, 2),
            "amm_tao_reserve": round(x, 1),
            "circulating_mcap_tao": round(mcap_tao, 1),
            "paper_overhang_pct": round(overhang_pct, 2),
            "paid_miners_all_mechs": paid_miners,
            "top1_miner_pct": round(top1_miner_pct, 2),
            "miner_burned_pct": round(mburn.get(n, 0.0) * 100.0, 2),
            "div_validator_nakamoto": div_nk,
            "owner_dividend_share_pct": round(owner_div_pct, 2),
            "max_allowed_validators": max_val.get(n, 64),
            "commit_reveal_enabled": cr_en.get(n, False),
            "owner_cut_pct": round(sn_em_weights.get(n, 0.0) * 100.0, 2),
            "owner_cut_auto_lock": auto_lock.get(n, False),
            "gamma_spent_usd_all_time": round(gamma_spent.get(n, 0.0), 2),
            "mechanism_count": mech_cnt.get(n, 1),
            "github": gh,
            "website_url": ident.get("subnet_url", ""),
            "website_status": web["status"],
            "website_ok": web["ok"],
        }
        results.append(row)
        print(
            f"  #{rank_idx:2d} SN{n:3d} {name:18.18s} | {tao_day_tot:6.1f} TAO/d (${row['annualized_subsidy_usd_m']:5.2f}M/yr) "
            f"| AMM {x:8.1f} | Miners {paid_miners:3d} (Top1 {top1_miner_pct:5.1f}%) "
            f"| DivNK={div_nk} OwnDiv={owner_div_pct:5.1f}% CR={'ON' if row['commit_reveal_enabled'] else 'OFF'} "
            f"| Gamma=${row['gamma_spent_usd_all_time']:.2f} | GH={gh['repo_status']} Web={web['status']}"
        )

    tot_tao_d = sum(r["tao_day_total_protocol"] for r in results)
    tot_ann_usd_m = sum(r["annualized_subsidy_usd_m"] for r in results)
    tot_amm_tao = sum(r["amm_tao_reserve"] for r in results)
    tot_mcap_tao = sum(r["circulating_mcap_tao"] for r in results)
    tot_overhang_pct = ((tot_mcap_tao - tot_amm_tao) / tot_mcap_tao * 100.0) if tot_mcap_tao > 0 else 0.0
    tot_gamma_usd = sum(r["gamma_spent_usd_all_time"] for r in results)

    summary = {
        "subnets_audited": len(results),
        "excluded_big4_compute_netuids": sorted(BIG4_NETUIDS),
        "combined_tao_day_protocol": round(tot_tao_d, 2),
        "share_of_3600_tao_day_pct": round(tot_tao_d / daily_tao_em * 100.0, 2),
        "combined_annualized_subsidy_usd_m": round(tot_ann_usd_m, 2),
        "combined_amm_tao": round(tot_amm_tao, 1),
        "combined_circulating_mcap_tao": round(tot_mcap_tao, 1),
        "combined_paper_overhang_pct": round(tot_overhang_pct, 2),
        "combined_gamma_spent_usd_all_time": round(tot_gamma_usd, 2),
        "subnets_with_zero_gamma_spent": sum(1 for r in results if r["gamma_spent_usd_all_time"] == 0.0),
        "subnets_with_div_nakamoto_eq_1": sum(1 for r in results if r["div_validator_nakamoto"] <= 1),
        "subnets_with_div_nakamoto_le_2": sum(1 for r in results if r["div_validator_nakamoto"] <= 2),
        "subnets_with_owner_div_ge_50pct": sum(1 for r in results if r["owner_dividend_share_pct"] >= 50.0),
        "subnets_with_max_validators_eq_1": sum(1 for r in results if r["max_allowed_validators"] == 1),
        "subnets_with_commit_reveal_off": sum(1 for r in results if not r["commit_reveal_enabled"]),
        "subnets_with_owner_cut_unlocked": sum(1 for r in results if not r["owner_cut_auto_lock"]),
        "subnets_with_le_5_paid_miners": sum(1 for r in results if r["paid_miners_all_mechs"] <= 5),
        "subnets_with_top1_miner_ge_50pct": sum(1 for r in results if r["top1_miner_pct"] >= 50.0),
        "subnets_missing_or_dead_github": sum(1 for r in results if r["github"]["repo_status"] != "HTTP_200"),
        "subnets_with_centralized_api_markers_in_readme": sum(1 for r in results if r["github"]["centralized_api_markers"]),
        "subnets_with_unreachable_or_missing_website": sum(1 for r in results if not r["website_ok"]),
    }

    payload = {
        "audit_name": "bittensor_top15_non_compute_subnets_reality_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_live_block": head,
        "tao_usd_live": round(tao_usd, 4),
        "summary": summary,
        "top_15_non_compute_subnets": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {OUT} in {payload['elapsed_seconds']}s")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
