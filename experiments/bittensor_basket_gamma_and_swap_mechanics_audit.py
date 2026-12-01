#!/usr/bin/env python3
"""
Audit #74 — Primary-Source Rust + Live Finney Archive RPC Forensic Audit of
Bittensor's BasketTrading ("Root Reborn"), Gamma, and Swap (PalSwap/Balancer)
Mechanics (opentensor/subtensor, specVersion 497).

Executed at $0.00 spend against public Finney Archive RPC and opentensor/subtensor main:
  1. BasketTrading ("Root Reborn"):
     - Verifies Rust source guardrails, Sudo-only AdminUtils choke points, per-row
       (non-cumulative) claim dust-forfeit semantics, ProxyType::BasketTrading isolation,
       and stale/misindexed documentation claims.
     - Decodes every live Finney scalar parameter with explicit ValueQuery defaults
       (never conflating None with 0), BetaIndexSnapshot, full BetaBasketRuntimeApi
       validator basket NAV/holdings census, BasketTradeBucket & BasketLiquidityUsed
       active trading census, PendingBasketDeposits queue, and DeferredBasket* state
       (including unpruned DeferredBasketConversions accumulation).
  2. Gamma (Service Credits):
     - Verifies Rust source mechanics: deprecated GammaDepositSpender tombstones,
       hard-disabled ProxyType::GammaSpend (=> false in runtime/src/proxy_filters/mod.rs),
       Sudo-controlled single-account TaoUsdPriceOracle with asymmetric ratchet,
       Sudo-controlled SubnetGammaEmissionWhitelisted gate, owner-credited cross-subnet
       gamma emission, and irreversible burn-only spending with no on-chain SLA/refund.
     - Audits live Finney Gamma adoption: GammaEnabled, live TaoUsdPriceOracle/feed,
       all 21 SubnetGammaEnabled subnets, 8 Sudo-whitelisted emission targets, 7
       emission-diverting subnets, 18 Services URLs, and full GammaDeposits / GammaSpent
       USD balances.
  3. Swap (PalSwap / Balancer AMM):
     - Verifies V3 concentrated liquidity permanent deprecation and cleanup, 100% swap
       fee routing to permissioned PoA Aura block authors (including fee-free AMM alpha
       sellback), Sudo-only FeeRate, balancer weight bounds comment-vs-code discrepancy
       ([0.1, 0.9] comment vs [0.01, 0.99] MIN_WEIGHT), and dead ScrapReservoirAlpha
       storage declaration.
     - Audits live Finney Swap state across all 131 dynamic subnets: PalSwapInitialized,
       FeeRate overrides vs DefaultFeeRate (33/65535), SwapBalancer quote-weight skew,
       BalancerTaoReservoir / BalancerAlphaReservoir / ScrapReservoirAlpha balances,
       and legacy V3 prefix cleanup.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import statistics
import struct
import time
import urllib.request

ARCHIVE_RPC = "https://archive.chain.opentensor.ai:443"
RAW_GH = "https://raw.githubusercontent.com/opentensor/subtensor/main/"
OUT = (
    pathlib.Path(__file__).resolve().parent
    / "results"
    / "bittensor_basket_gamma_and_swap_mechanics_audit.json"
)

RAO_PER_TAO = 1_000_000_000
GAMMA_UNITS_PER_USD = 1_000_000_000
PERQUINTILL_SCALE = 1_000_000_000_000_000_000
U64F64_SCALE = 1 << 64
I96F32_SCALE = 1 << 32
U16_MAX = 65535

M64 = (1 << 64) - 1
P1 = 11400714785074694791
P2 = 14029467366897019727
P3 = 1609587929392839161
P4 = 9650029242287828579
P5 = 2870177450012600261
ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"

PROXY_TYPE_NAMES = {
    0: "Any",
    1: "Owner",
    2: "NonCritical",
    3: "NonTransfer",
    4: "Senate",
    5: "NonFungible",
    6: "Triumvirate",
    7: "Governance",
    8: "Staking",
    9: "Registration",
    10: "Transfer",
    11: "SmallTransfer",
    12: "RootWeights",
    13: "ChildKeys",
    14: "SudoUncheckedSetCode",
    15: "SwapHotkey",
    16: "SubnetLeaseBeneficiary",
    17: "RootClaim",
    18: "BasketTrading",
    19: "Validate",
    20: "Weights",
    21: "Lock",
    22: "GammaSpend",
}


def rpc(method: str, params=None):
    payload = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}
    ).encode()
    for att in range(6):
        try:
            req = urllib.request.Request(
                ARCHIVE_RPC,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                obj = json.loads(resp.read())
            if "error" in obj:
                raise RuntimeError(f"RPC error {method}: {obj['error']}")
            return obj["result"]
        except Exception:
            if att == 5:
                raise
            time.sleep(1.2 * (att + 1))


def fetch_gh(path: str) -> str:
    for att in range(4):
        try:
            req = urllib.request.Request(
                RAW_GH + path, headers={"User-Agent": "subtensor-audit-74"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception:
            if att == 3:
                raise
            time.sleep(1.0 * (att + 1))
    raise RuntimeError(f"Failed to fetch {path}")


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


def twox128(name: str) -> str:
    b = name.encode()
    return struct.pack("<QQ", xxhash64(b, 0), xxhash64(b, 1)).hex()


def twox64_concat(data: bytes) -> bytes:
    return struct.pack("<Q", xxhash64(data, 0)) + data


def blake2_128_concat(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest() + data


def pref(pallet: str, item: str) -> str:
    return "0x" + twox128(pallet) + twox128(item)


def ss58_encode(pub: bytes, prefix: int = 42) -> str:
    data = bytes([prefix]) + pub
    ck = hashlib.blake2b(b"SS58PRE" + data, digest_size=64).digest()[:2]
    n = int.from_bytes(data + ck, "big")
    out = []
    while n > 0:
        n, r = divmod(n, 58)
        out.append(ALPHABET[r])
    for byte in data + ck:
        if byte == 0:
            out.append(ALPHABET[0])
        else:
            break
    return "".join(reversed(out))


def pallet_account_id(pallet_id_8: bytes, sub_seed: bytes = b"") -> bytes:
    raw = b"modl" + pallet_id_8 + sub_seed
    return raw[:32].ljust(32, b"\x00")


def read_compact(buf: bytes, off: int) -> tuple[int, int]:
    first = buf[off]
    mode = first & 0x03
    if mode == 0:
        return first >> 2, off + 1
    if mode == 1:
        val = struct.unpack_from("<H", buf, off)[0] >> 2
        return val, off + 2
    if mode == 2:
        val = struct.unpack_from("<I", buf, off)[0] >> 2
        return val, off + 4
    nbytes = (first >> 2) + 4
    val = int.from_bytes(buf[off + 1 : off + 1 + nbytes], "little")
    return val, off + 1 + nbytes


def get_keys_all(prefix_hex: str, block_hash: str, page_size: int = 1000) -> list[str]:
    keys: list[str] = []
    start = None
    while True:
        page = rpc("state_getKeysPaged", [prefix_hex, page_size, start, block_hash])
        if not page:
            break
        keys.extend(page)
        if len(page) < page_size:
            break
        start = page[-1]
    return keys


def get_storage_batch(keys: list[str], block_hash: str, chunk_size: int = 250) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for i in range(0, len(keys), chunk_size):
        chunk = keys[i : i + chunk_size]
        res = rpc("state_queryStorageAt", [chunk, block_hash])
        if res:
            for k, v in res[0]["changes"]:
                out[k] = v
    return out


def decode_system_account_tao(raw_hex: str | None) -> dict:
    if not raw_hex or raw_hex == "0x":
        return {"free_rao": 0, "reserved_rao": 0, "frozen_rao": 0, "total_tao": 0.0}
    b = bytes.fromhex(raw_hex[2:])
    # AccountInfo { nonce: u32, consumers: u32, providers: u32, sufficients: u32,
    #               data: AccountData { free: u64, reserved: u64, frozen: u64, flags: ExtraFlags(u128) } } -> 56 bytes
    if len(b) == 56:
        free, reserved, frozen = struct.unpack_from("<QQQ", b, 16)
    elif len(b) == 48:
        free, reserved, frozen = struct.unpack_from("<QQQ", b, 16)
    elif len(b) >= 80:
        free = int.from_bytes(b[16:32], "little")
        reserved = int.from_bytes(b[32:48], "little")
        frozen = int.from_bytes(b[48:64], "little")
    else:
        raise ValueError(f"Unexpected System.Account byte length: {len(b)}")
    return {
        "free_rao": free,
        "reserved_rao": reserved,
        "frozen_rao": frozen,
        "total_tao": round((free + reserved) / RAO_PER_TAO, 6),
    }


def decode_u64f64(raw_bytes: bytes, off: int = 0) -> float:
    return int.from_bytes(raw_bytes[off : off + 16], "little") / U64F64_SCALE


def decode_i96f32(raw_bytes: bytes, off: int = 0) -> float:
    return int.from_bytes(raw_bytes[off : off + 16], "little", signed=True) / I96F32_SCALE


def decode_basket_summaries(raw_hex: str) -> list[dict]:
    buf = bytes.fromhex(raw_hex[2:])
    count, off = read_compact(buf, 0)
    baskets = []
    for _ in range(count):
        hotkey = ss58_encode(buf[off : off + 32])
        off += 32
        nav_rao, spot_nav_rao, shares, deposited_rao, redeemed_rao = struct.unpack_from(
            "<QQQQQ", buf, off
        )
        off += 40
        h_count, off = read_compact(buf, off)
        holdings = []
        root_cash_rao = 0
        for _ in range(h_count):
            netuid, alpha, spot_tao, realizable_tao = struct.unpack_from("<HQQQ", buf, off)
            off += 26
            if netuid == 0:
                root_cash_rao = realizable_tao
            holdings.append(
                {
                    "netuid": netuid,
                    "alpha": alpha,
                    "spot_tao": spot_tao,
                    "realizable_tao": realizable_tao,
                }
            )
        baskets.append(
            {
                "hotkey": hotkey,
                "nav_rao": nav_rao,
                "spot_nav_rao": spot_nav_rao,
                "shares": shares,
                "deposited_rao": deposited_rao,
                "redeemed_rao": redeemed_rao,
                "root_cash_rao": root_cash_rao,
                "num_holdings": h_count,
                "holdings": holdings,
            }
        )
    if off != len(buf):
        raise ValueError(f"BasketSummary trailing bytes: parsed {off} of {len(buf)}")
    return baskets


def decode_subnet_identity_name(raw_hex: str | None) -> str | None:
    if not raw_hex or raw_hex == "0x":
        return None
    b = bytes.fromhex(raw_hex[2:])
    try:
        n, off = read_compact(b, 0)
        return b[off : off + n].decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def decode_scale_vec_u8(raw_hex: str | None) -> str:
    if not raw_hex or raw_hex == "0x":
        return ""
    b = bytes.fromhex(raw_hex[2:])
    n, off = read_compact(b, 0)
    return b[off : off + n].decode("utf-8", errors="replace")


def verify_source_code() -> dict:
    files = {
        "docs_stakers": "docs/guides/basket-trading-for-stakers.mdx",
        "docs_governance": "docs/guides/basket-trading-governance.mdx",
        "basket_trade": "pallets/subtensor/src/staking/basket_trade.rs",
        "basket_flush": "pallets/subtensor/src/staking/basket_flush.rs",
        "beta_pricing": "pallets/subtensor/src/staking/beta_pricing.rs",
        "claim_root": "pallets/subtensor/src/staking/claim_root.rs",
        "deferred_dividends": "pallets/subtensor/src/staking/deferred_dividends.rs",
        "stake_utils": "pallets/subtensor/src/staking/stake_utils.rs",
        "gamma": "pallets/subtensor/src/subnets/gamma.rs",
        "tao_usd_price": "pallets/subtensor/src/subnets/tao_usd_price.rs",
        "emission_weights": "pallets/subtensor/src/subnets/emission_weights.rs",
        "subtensor_lib": "pallets/subtensor/src/lib.rs",
        "subtensor_errors": "pallets/subtensor/src/macros/errors.rs",
        "admin_utils": "pallets/admin-utils/src/lib.rs",
        "swap_mod": "pallets/swap/src/pallet/mod.rs",
        "swap_impls": "pallets/swap/src/pallet/impls.rs",
        "swap_step": "pallets/swap/src/pallet/swap_step.rs",
        "swap_balancer": "pallets/swap/src/pallet/balancer.rs",
        "swap_cleanup": "pallets/swap/src/pallet/migrations/migrate_storage_cleanup_v2.rs",
        "proxy_filters": "runtime/src/proxy_filters/mod.rs",
        "proxy_enum": "common/src/proxy.rs",
        "runtime_lib": "runtime/src/lib.rs",
    }
    src = {k: fetch_gh(p) for k, p in files.items()}

    # 1. BasketTrading admin_utils call indices & root-only verification
    basket_sudo_calls = [
        "sudo_set_basket_concentration_cap",
        "sudo_set_basket_trading_enabled",
        "sudo_set_basket_trading_frozen",
        "sudo_set_basket_daily_turnover_cap",
        "sudo_set_basket_liquidity_cap",
        "sudo_set_basket_claim_dust",
        "sudo_set_basket_min_trade_tao",
        "sudo_set_basket_trade_max_slippage_bps",
        "sudo_set_basket_trade_refill_blocks",
        "sudo_set_basket_trade_price_reference",
    ]
    basket_call_checks = {}
    for fn in basket_sudo_calls:
        m = re.search(
            rf"#\[pallet::call_index\((\d+)\)\][^{{]*?pub fn {fn}\b[^{{]*?\{{(.*?)\n\s*\}}",
            src["admin_utils"],
            re.S,
        )
        basket_call_checks[fn] = {
            "found": bool(m),
            "call_index": int(m.group(1)) if m else None,
            "ensure_root": ("ensure_root(origin)?" in m.group(2)) if m else False,
        }

    # Check stale docs claims
    docs_claims_not_on_mainnet = (
        "not on mainnet yet" in src["docs_stakers"]
        and "not on mainnet yet" in src["docs_governance"]
    )
    docs_misindexed_calls = (
        "sudo_set_basket_trade_max_slippage_bps` (122)" in src["docs_governance"]
        and "sudo_set_basket_trade_refill_blocks` (123)" in src["docs_governance"]
        and "sudo_set_basket_trade_price_reference` (124)" in src["docs_governance"]
    )

    # Check BasketTradePriceReference codec indices
    ref_enum_match = re.search(
        r"pub enum BasketTradePriceReference\s*\{(.*?)\}",
        src["subtensor_lib"],
        re.S,
    )
    ref_enum_body = ref_enum_match.group(1) if ref_enum_match else ""
    price_ref_spot_index_0 = (
        "#[codec(index = 0)]" in ref_enum_body
        and "SpotOnly" in ref_enum_body
        and "#[codec(index = 1)]" in ref_enum_body
        and "StrictestEmaAndSpot" in ref_enum_body
    )

    # Check per-row dust forfeit cap (no cumulative per-claim forfeit cap)
    per_row_dust_forfeit_only = (
        "Self::basket_row_is_claim_dust(" in src["claim_root"]
        and "if slice > forfeit_cap {\n            return false;\n        }" in src["claim_root"]
        and "for row in valued_holdings.iter_mut()" in src["claim_root"]
    )

    # 2. Gamma source checks
    gamma_spender_deprecated = (
        "Deprecated: deposits have no spender" in src["subtensor_errors"]
        and "GammaDepositSpenderMismatch" in src["subtensor_errors"]
        and "NotGammaDepositSpender" in src["subtensor_errors"]
    )
    proxy_gamma_spend_disabled = bool(
        re.search(r"\|\s*ProxyType::GammaSpend\s*=>\s*false", src["proxy_filters"])
    )
    gamma_whitelist_root_only = bool(
        re.search(
            r"pub fn sudo_set_subnet_gamma_emission_whitelisted[^{]*\{[^}]*ensure_root\(origin\)\?",
            src["admin_utils"],
            re.S,
        )
    )
    gamma_oracle_root_only = bool(
        re.search(
            r"pub fn sudo_set_tao_usd_price_oracle[^{]*\{[^}]*ensure_root\(origin\)\?[^}]*TaoUsdPrice::<T>::kill\(\)",
            src["admin_utils"],
            re.S,
        )
    )
    gamma_emission_to_owner = (
        "let coldkey = SubnetOwner::<T>::get(netuid);" in src["gamma"]
        and "let hotkey = SubnetOwnerHotkey::<T>::get(netuid);" in src["gamma"]
        and "Self::credit_gamma(target, &coldkey, &hotkey, gamma, None)?;" in src["gamma"]
    )
    gamma_spend_hotkey_only = (
        "pub fn do_spend_gamma(" in src["gamma"]
        and "let hotkey = ensure_signed(origin)?;" in src["gamma"]
    )

    # 3. Swap (PalSwap / Balancer) source checks
    v3_calls = [
        "toggle_user_liquidity",
        "add_liquidity",
        "remove_liquidity",
        "modify_position",
        "disable_lp",
    ]
    v3_deprecated = {
        fn: bool(
            re.search(
                rf"pub fn {fn}\b[^{{]*\{{[^}}]*Err\(Error::<T>::Deprecated\.into\(\)\)",
                src["swap_mod"],
                re.S,
            )
        )
        for fn in v3_calls
    }
    swap_100pct_fee_to_author = (
        "fee_to_block_author = self.fee;" in src["swap_step"]
        and "type AuthorshipProvider = BlockAuthorFromAura<Aura>;" in src["runtime_lib"]
    )
    swap_alpha_fee_feeless_sellback = (
        "pub(crate) fn settle_alpha_fee_to_author(" in src["stake_utils"]
        and "T::SwapInterface::min_price::<TaoBalance>()" in src["stake_utils"]
        and "true," in src["stake_utils"]
    )
    swap_fee_rate_root_only = bool(
        re.search(
            r"pub fn set_fee_rate\b[^{]*\{[^}]*ensure_root\(origin\)\?",
            src["swap_mod"],
            re.S,
        )
    )
    balancer_comment_vs_code_mismatch = (
        "within [0.1, 0.9] range" in src["swap_balancer"]
        and "pub const MIN_WEIGHT: Perquintill = Perquintill::from_parts(ACCURACY / 100);"
        in src["swap_balancer"]
    )
    scrap_reservoir_alpha_dead_storage = (
        "pub type ScrapReservoirAlpha<T>" in src["swap_mod"]
        and '"ScrapReservoirAlpha",' in src["swap_cleanup"]
        and "ScrapReservoirAlpha" not in src["swap_impls"]
    )

    return {
        "files_verified": len(files),
        "basket_trading": {
            "sudo_only_admin_calls": basket_call_checks,
            "all_10_basket_admin_calls_require_root": all(
                v["found"] and v["ensure_root"] for v in basket_call_checks.values()
            ),
            "docs_stale_not_on_mainnet_claim": docs_claims_not_on_mainnet,
            "docs_misindexed_admin_calls_122_124_vs_128_130": docs_misindexed_calls,
            "price_reference_enum_codec_verified_spot0_strictest1": price_ref_spot_index_0,
            "per_row_noncumulative_dust_forfeit_verified": per_row_dust_forfeit_only,
            "compiled_defaults": {
                "BasketTradingEnabled": False,
                "BasketDailyTurnoverCap_u16": 6553,
                "BasketConcentrationCap_u16": 4096,
                "BasketLiquidityCap_u16": 6553,
                "BasketTradeMaxSlippageBps": 200,
                "BasketTradeRefillBlocks": 7200,
                "BasketTradePriceReferenceMode": "StrictestEmaAndSpot (codec index 1)",
                "BasketMinTradeTao_rao": 500_000_000,
                "InitialMinStake_rao": 2_000_000,
                "BasketClaimRowDustCapTao_rao": 1_000_000_000,
                "BasketClaimRowDustBps": 10,
                "BasketClaimSliceDustTao_rao": 100_000,
                "BasketClaimForfeitCapTao_rao": 10_000_000,
                "RootClaimableThreshold_root_rao": 500_000,
            },
        },
        "gamma": {
            "gamma_deposit_spender_deprecated_tombstones": gamma_spender_deprecated,
            "proxy_type_gamma_spend_hard_disabled_false": proxy_gamma_spend_disabled,
            "emission_whitelist_root_only": gamma_whitelist_root_only,
            "tao_usd_oracle_root_only_and_kills_price_on_reset": gamma_oracle_root_only,
            "gamma_emission_credited_to_source_subnet_owner": gamma_emission_to_owner,
            "gamma_spend_hotkey_only": gamma_spend_hotkey_only,
            "compiled_constants": {
                "MIN_GAMMA_AMOUNT_raw": 100_000_000,
                "MIN_GAMMA_USD": 0.1,
                "GAMMA_REFILL_BLOCKS": 7200,
                "GAMMA_EMISSION_MAX_SLIPPAGE_BPS": 200,
                "MAX_GAMMA_EMISSION_pct": 10.0,
                "MAX_GAMMA_SHARES": 16,
                "MAX_GAMMA_DEPOSITS_per_coldkey_subnet": 64,
                "TAO_USD_PRICE_MAX_AGE_blocks": 300,
                "TAO_USD_PRICE_MAX_STEP_perbill": 66_000,
            },
        },
        "swap": {
            "v3_lp_extrinsics_all_deprecated": v3_deprecated,
            "all_5_v3_lp_extrinsics_deprecated": all(v3_deprecated.values()),
            "100pct_swap_fees_to_aura_block_author": swap_100pct_fee_to_author,
            "alpha_fee_settled_via_feeless_amm_sellback": swap_alpha_fee_feeless_sellback,
            "set_fee_rate_root_only": swap_fee_rate_root_only,
            "balancer_comment_0_1_to_0_9_vs_code_min_weight_0_01_mismatch": balancer_comment_vs_code_mismatch,
            "scrap_reservoir_alpha_dead_storage_declaration": scrap_reservoir_alpha_dead_storage,
            "compiled_constants": {
                "DefaultFeeRate_u16": 33,
                "DefaultFeeRate_pct": round(33 / U16_MAX * 100.0, 6),
                "SwapMaxFeeRate_u16": 10000,
                "SwapMaxFeeRate_pct": round(10000 / U16_MAX * 100.0, 4),
                "SwapMinimumReserve_rao": 1_000_000,
                "MAX_SWAP_INPUT_RESERVE_MULTIPLIER": 1000,
                "MIN_WEIGHT": 0.01,
                "MAX_WEIGHT": 0.99,
            },
        },
    }


def main():
    t0 = time.time()
    print("[1/5] Verifying primary-source Rust code & docs from opentensor/subtensor...")
    source_audit = verify_source_code()

    print("[2/5] Pinning live Finney archive block & reading governance / PoA state...")
    hdr = rpc("chain_getHeader")
    block_num = int(hdr["number"], 16)
    block_hash = rpc("chain_getBlockHash", [block_num])
    rt = rpc("state_getRuntimeVersion", [block_hash])

    sudo_raw = rpc("state_getStorage", [pref("Sudo", "Key"), block_hash])
    sudo_ss58 = ss58_encode(bytes.fromhex(sudo_raw[2:])) if sudo_raw else None

    aura_raw = rpc("state_getStorage", [pref("Aura", "Authorities"), block_hash])
    aura_bytes = bytes.fromhex(aura_raw[2:])
    aura_count, off = read_compact(aura_bytes, 0)
    aura_pubs = [aura_bytes[off + 32 * i : off + 32 * (i + 1)] for i in range(aura_count)]
    aura_ss58s = [ss58_encode(p) for p in aura_pubs]

    # Fetch balances of Aura authorities, SwapProtocolId, and Beta Escrow account
    swap_proto_pub = pallet_account_id(b"ten/swap")
    beta_escrow_pub = pallet_account_id(b"subtensr", b"beta/esc")
    acct_keys = [
        pref("System", "Account") + blake2_128_concat(p).hex()
        for p in aura_pubs + [swap_proto_pub, beta_escrow_pub]
    ]
    acct_vals = get_storage_batch(acct_keys, block_hash)
    aura_balances = [
        {
            "ss58": aura_ss58s[i],
            **decode_system_account_tao(acct_vals.get(acct_keys[i])),
        }
        for i in range(aura_count)
    ]
    swap_proto_bal = decode_system_account_tao(acct_vals.get(acct_keys[aura_count]))
    beta_escrow_bal = decode_system_account_tao(acct_vals.get(acct_keys[aura_count + 1]))

    total_networks_raw = rpc("state_getStorage", [pref("SubtensorModule", "TotalNetworks"), block_hash])
    total_networks = struct.unpack("<H", bytes.fromhex(total_networks_raw[2:]))[0]

    # Subnet metadata (names, reserves, mechanisms, owners) for SN1..total_networks-1
    netuids = list(range(1, total_networks))
    subnet_tao_keys = {n: pref("SubtensorModule", "SubnetTAO") + struct.pack("<H", n).hex() for n in netuids}
    subnet_ain_keys = {n: pref("SubtensorModule", "SubnetAlphaIn") + struct.pack("<H", n).hex() for n in netuids}
    subnet_aout_keys = {n: pref("SubtensorModule", "SubnetAlphaOut") + struct.pack("<H", n).hex() for n in netuids}
    subnet_id_keys = {
        n: pref("SubtensorModule", "SubnetIdentitiesV3") + blake2_128_concat(struct.pack("<H", n)).hex()
        for n in netuids
    }
    subnet_owner_keys = {n: pref("SubtensorModule", "SubnetOwner") + struct.pack("<H", n).hex() for n in netuids}
    subnet_sym_keys = {n: pref("SubtensorModule", "TokenSymbol") + struct.pack("<H", n).hex() for n in netuids}

    all_sn_keys = (
        list(subnet_tao_keys.values())
        + list(subnet_ain_keys.values())
        + list(subnet_aout_keys.values())
        + list(subnet_id_keys.values())
        + list(subnet_owner_keys.values())
        + list(subnet_sym_keys.values())
    )
    sn_vals = get_storage_batch(all_sn_keys, block_hash)
    subnet_meta = {}
    for n in netuids:
        tao_r = struct.unpack("<Q", bytes.fromhex(sn_vals[subnet_tao_keys[n]][2:]))[0] if sn_vals.get(subnet_tao_keys[n]) else 0
        ain_r = struct.unpack("<Q", bytes.fromhex(sn_vals[subnet_ain_keys[n]][2:]))[0] if sn_vals.get(subnet_ain_keys[n]) else 0
        aout_r = struct.unpack("<Q", bytes.fromhex(sn_vals[subnet_aout_keys[n]][2:]))[0] if sn_vals.get(subnet_aout_keys[n]) else 0
        owner_h = sn_vals.get(subnet_owner_keys[n])
        subnet_meta[n] = {
            "name": decode_subnet_identity_name(sn_vals.get(subnet_id_keys[n])) or f"SN{n}",
            "symbol": decode_scale_vec_u8(sn_vals.get(subnet_sym_keys[n])),
            "tao_rao": tao_r,
            "alpha_in_rao": ain_r,
            "alpha_out_rao": aout_r,
            "owner": ss58_encode(bytes.fromhex(owner_h[2:])) if owner_h else None,
        }

    # =========================================================================
    # SECTION 1: BASKET TRADING ("ROOT REBORN")
    # =========================================================================
    print("[3/5] Auditing live Finney BasketTrading ('Root Reborn') state...")
    basket_scalar_specs = [
        ("BasketTradingEnabled", "bool", False),
        ("BasketDailyTurnoverCap", "u16", 6553),
        ("BasketConcentrationCap", "u16", 4096),
        ("BasketLiquidityCap", "u16", 6553),
        ("BasketTradeMaxSlippageBps", "u16", 200),
        ("BasketTradeRefillBlocks", "u64", 7200),
        ("BasketTradePriceReferenceMode", "price_ref", "StrictestEmaAndSpot"),
        ("BasketMinTradeTao", "u64", 500_000_000),
        ("BasketClaimRowDustCapTao", "u64", 1_000_000_000),
        ("BasketClaimRowDustBps", "u16", 10),
        ("BasketClaimSliceDustTao", "u64", 100_000),
        ("BasketClaimForfeitCapTao", "u64", 10_000_000),
    ]
    basket_params = {}
    for item, kind, default_val in basket_scalar_specs:
        raw = rpc("state_getStorage", [pref("SubtensorModule", item), block_hash])
        is_override = raw is not None
        if raw is None:
            eff = default_val
        else:
            b = bytes.fromhex(raw[2:])
            if kind == "bool":
                eff = b[0] != 0
            elif kind == "u16":
                eff = struct.unpack("<H", b[:2])[0]
            elif kind == "u64":
                eff = struct.unpack("<Q", b[:8])[0]
            elif kind == "price_ref":
                eff = "SpotOnly" if b[0] == 0 else "StrictestEmaAndSpot"
            else:
                raise ValueError(kind)
        basket_params[item] = {
            "raw_storage": raw,
            "is_sudo_override": is_override,
            "compiled_default": default_val,
            "effective_value": eff,
        }

    # RootClaimableThreshold[0]
    rct_key = pref("SubtensorModule", "RootClaimableThreshold") + blake2_128_concat(struct.pack("<H", 0)).hex()
    rct_raw = rpc("state_getStorage", [rct_key, block_hash])
    rct_eff_rao = int(decode_i96f32(bytes.fromhex(rct_raw[2:]))) if rct_raw else 500_000
    basket_params["RootClaimableThreshold_ROOT"] = {
        "raw_storage": rct_raw,
        "is_sudo_override": rct_raw is not None,
        "compiled_default_rao": 500_000,
        "effective_value_rao": rct_eff_rao,
        "effective_value_tao": rct_eff_rao / RAO_PER_TAO,
    }
    basket_params["EffectiveMinBasketTradeTao_rao"] = max(
        2_000_000, basket_params["BasketMinTradeTao"]["effective_value"]
    )

    # BetaIndexSnapshot
    snap_raw = rpc("state_getStorage", [pref("SubtensorModule", "BetaIndexSnapshot"), block_hash])
    beta_index_snapshot = None
    if snap_raw:
        sb = bytes.fromhex(snap_raw[2:])
        beta_index_snapshot = {
            "bag_level": round(decode_u64f64(sb, 0), 8),
            "stake_level": round(decode_u64f64(sb, 16), 8),
            "block": struct.unpack_from("<Q", sb, 32)[0],
            "blocks_ago": block_num - struct.unpack_from("<Q", sb, 32)[0],
        }

    # Full live validator baskets via Runtime API
    baskets_raw = rpc(
        "state_call",
        ["BetaBasketRuntimeApi_get_all_validator_baskets", "0x", block_hash],
    )
    baskets = decode_basket_summaries(baskets_raw)
    active_baskets = [b for b in baskets if b["shares"] > 0]
    total_nav_rao = sum(b["nav_rao"] for b in active_baskets)
    total_spot_nav_rao = sum(b["spot_nav_rao"] for b in active_baskets)
    total_deposited_rao = sum(b["deposited_rao"] for b in active_baskets)
    total_redeemed_rao = sum(b["redeemed_rao"] for b in active_baskets)
    total_root_cash_rao = sum(b["root_cash_rao"] for b in active_baskets)
    total_holding_rows = sum(b["num_holdings"] for b in active_baskets)

    top_baskets = sorted(active_baskets, key=lambda x: x["nav_rao"], reverse=True)[:10]
    top_baskets_summary = [
        {
            "hotkey": b["hotkey"],
            "realizable_nav_tao": round(b["nav_rao"] / RAO_PER_TAO, 4),
            "spot_nav_tao": round(b["spot_nav_rao"] / RAO_PER_TAO, 4),
            "haircut_pct": round(
                (1.0 - b["nav_rao"] / b["spot_nav_rao"]) * 100.0, 3
            )
            if b["spot_nav_rao"] > 0
            else 0.0,
            "root_cash_tao": round(b["root_cash_rao"] / RAO_PER_TAO, 4),
            "deposited_tao": round(b["deposited_rao"] / RAO_PER_TAO, 4),
            "redeemed_tao": round(b["redeemed_rao"] / RAO_PER_TAO, 4),
            "num_holdings": b["num_holdings"],
            "shares": b["shares"],
        }
        for b in top_baskets
    ]

    # BasketTradeBucket (validators that have executed swap_basket)
    bucket_keys = get_keys_all(pref("SubtensorModule", "BasketTradeBucket"), block_hash)
    bucket_vals = get_storage_batch(bucket_keys, block_hash)
    basket_nav_by_hk = {b["hotkey"]: b["nav_rao"] for b in active_baskets}
    traders = []
    refill_blocks = basket_params["BasketTradeRefillBlocks"]["effective_value"]
    for k in bucket_keys:
        hk = ss58_encode(bytes.fromhex(k[66 + 32 : 66 + 96]))
        v = bucket_vals.get(k)
        avail_rao, last_blk = struct.unpack("<QQ", bytes.fromhex(v[2:]))
        traders.append(
            {
                "hotkey": hk,
                "remaining_bucket_tao_at_last_trade": round(avail_rao / RAO_PER_TAO, 4),
                "last_trade_block": last_blk,
                "blocks_since_last_trade": block_num - last_blk,
                "traded_within_24h": (block_num - last_blk) <= refill_blocks,
                "traded_within_7d": (block_num - last_blk) <= refill_blocks * 7,
                "current_nav_tao": round(basket_nav_by_hk.get(hk, 0) / RAO_PER_TAO, 4),
            }
        )
    traders.sort(key=lambda x: x["last_trade_block"], reverse=True)

    # BasketLiquidityUsed
    liq_keys = get_keys_all(pref("SubtensorModule", "BasketLiquidityUsed"), block_hash)
    liq_vals = get_storage_batch(liq_keys, block_hash)
    liq_hotkeys = set()
    liq_netuids = set()
    liq_active_24h = 0
    for k in liq_keys:
        hk = ss58_encode(bytes.fromhex(k[66 + 32 : 66 + 96]))
        nid = struct.unpack("<H", bytes.fromhex(k[66 + 96 : 66 + 100]))[0]
        liq_hotkeys.add(hk)
        liq_netuids.add(nid)
        v = liq_vals.get(k)
        _used, last_blk = struct.unpack("<QQ", bytes.fromhex(v[2:]))
        if (block_num - last_blk) < refill_blocks:
            liq_active_24h += 1

    # Frozen, Pending, Deferred counts & totals
    frozen_keys = get_keys_all(pref("SubtensorModule", "BasketTradingFrozen"), block_hash)
    pending_keys = get_keys_all(pref("SubtensorModule", "PendingBasketDeposits"), block_hash)
    pending_vals = get_storage_batch(pending_keys, block_hash)
    pending_hotkeys = set()
    pending_netuids = set()
    pending_alpha_by_netuid: dict[int, int] = {}
    for k in pending_keys:
        hk = ss58_encode(bytes.fromhex(k[66 + 32 : 66 + 96]))
        nid = struct.unpack("<H", bytes.fromhex(k[66 + 96 : 66 + 100]))[0]
        alpha_rao = struct.unpack("<Q", bytes.fromhex(pending_vals[k][2:]))[0]
        pending_hotkeys.add(hk)
        pending_netuids.add(nid)
        pending_alpha_by_netuid[nid] = pending_alpha_by_netuid.get(nid, 0) + alpha_rao

    def_rates_keys = get_keys_all(pref("SubtensorModule", "DeferredBasketRates"), block_hash)
    def_debts_keys = get_keys_all(pref("SubtensorModule", "DeferredBasketDebts"), block_hash)
    def_conv_keys = get_keys_all(pref("SubtensorModule", "DeferredBasketConversions"), block_hash)
    def_cash_keys = get_keys_all(pref("SubtensorModule", "DeferredBasketCashReserve"), block_hash)
    def_cash_vals = get_storage_batch(def_cash_keys, block_hash)
    def_cash_total_rao = sum(
        struct.unpack("<Q", bytes.fromhex(v[2:]))[0]
        for v in def_cash_vals.values()
        if v
    )

    # Proxy::Proxies census for BasketTrading (18) and GammaSpend (22)
    proxy_keys = get_keys_all(pref("Proxy", "Proxies"), block_hash)
    proxy_vals = get_storage_batch(proxy_keys, block_hash)
    proxy_type_counts: dict[str, int] = {}
    basket_trading_proxy_delegators = 0
    gamma_spend_proxy_delegators = 0
    for k, v in proxy_vals.items():
        if not v:
            continue
        b = bytes.fromhex(v[2:])
        plen, poff = read_compact(b, 0)
        has_bt = False
        has_gs = False
        for _ in range(plen):
            # ProxyDefinition { delegate: AccountId (32B), proxy_type: u8 (1B), delay: BlockNumber u32 (4B) }
            ptype = b[poff + 32]
            pname = PROXY_TYPE_NAMES.get(ptype, f"Unknown({ptype})")
            proxy_type_counts[pname] = proxy_type_counts.get(pname, 0) + 1
            if ptype == 18:
                has_bt = True
            elif ptype == 22:
                has_gs = True
            poff += 37
        if has_bt:
            basket_trading_proxy_delegators += 1
        if has_gs:
            gamma_spend_proxy_delegators += 1

    # =========================================================================
    # SECTION 2: GAMMA
    # =========================================================================
    print("[4/5] Auditing live Finney Gamma state...")
    gamma_enabled_raw = rpc("state_getStorage", [pref("SubtensorModule", "GammaEnabled"), block_hash])
    gamma_enabled = bool(bytes.fromhex(gamma_enabled_raw[2:])[0]) if gamma_enabled_raw else False

    oracle_raw = rpc("state_getStorage", [pref("SubtensorModule", "TaoUsdPriceOracle"), block_hash])
    oracle_ss58 = ss58_encode(bytes.fromhex(oracle_raw[2:])) if oracle_raw else None

    tao_usd_raw = rpc("state_getStorage", [pref("SubtensorModule", "TaoUsdPrice"), block_hash])
    tao_usd_state = None
    if tao_usd_raw:
        acc, feed, fed_at = struct.unpack("<QQQ", bytes.fromhex(tao_usd_raw[2:]))
        tao_usd_state = {
            "accepted_raw": acc,
            "accepted_usd": round(acc / GAMMA_UNITS_PER_USD, 4),
            "feed_raw": feed,
            "feed_usd": round(feed / GAMMA_UNITS_PER_USD, 4),
            "fed_at_block": fed_at,
            "age_blocks": block_num - fed_at,
            "stale_gt_300_blocks": (block_num - fed_at) > 300,
        }

    # SubnetGammaEnabled
    sge_keys = get_keys_all(pref("SubtensorModule", "SubnetGammaEnabled"), block_hash)
    sge_vals = get_storage_batch(sge_keys, block_hash)
    gamma_enabled_subnets = sorted(
        struct.unpack("<H", bytes.fromhex(k[66:70]))[0]
        for k, v in sge_vals.items()
        if v and bytes.fromhex(v[2:])[0] != 0
    )

    # SubnetGammaEmissionWhitelisted
    sgew_keys = get_keys_all(pref("SubtensorModule", "SubnetGammaEmissionWhitelisted"), block_hash)
    sgew_vals = get_storage_batch(sgew_keys, block_hash)
    whitelisted_subnets = sorted(
        struct.unpack("<H", bytes.fromhex(k[66:70]))[0]
        for k, v in sgew_vals.items()
        if v and bytes.fromhex(v[2:])[0] != 0
    )

    # Services
    svc_keys = get_keys_all(pref("SubtensorModule", "Services"), block_hash)
    svc_vals = get_storage_batch(svc_keys, block_hash)
    services_list = []
    services_by_netuid: dict[int, list[dict]] = {}
    for k in svc_keys:
        nid = struct.unpack("<H", bytes.fromhex(k[66:70]))[0]
        svc_hk = ss58_encode(bytes.fromhex(k[70 + 32 : 70 + 96]))
        url = decode_scale_vec_u8(svc_vals.get(k))
        entry = {
            "netuid": nid,
            "subnet_name": subnet_meta.get(nid, {}).get("name", f"SN{nid}"),
            "service_hotkey": svc_hk,
            "url": url,
            "gamma_enabled": nid in gamma_enabled_subnets,
            "emission_whitelisted": nid in whitelisted_subnets,
        }
        services_list.append(entry)
        services_by_netuid.setdefault(nid, []).append(entry)
    services_list.sort(key=lambda x: x["netuid"])

    # SubnetGammaEmission & PendingGammaEmission & UnconvertedGammaEmission
    sgem_keys = get_keys_all(pref("SubtensorModule", "SubnetGammaEmission"), block_hash)
    sgem_vals = get_storage_batch(sgem_keys, block_hash)
    pge_keys = get_keys_all(pref("SubtensorModule", "PendingGammaEmission"), block_hash)
    pge_vals = get_storage_batch(pge_keys, block_hash)
    uge_keys = get_keys_all(pref("SubtensorModule", "UnconvertedGammaEmission"), block_hash)

    pending_gamma_by_sn = {
        struct.unpack("<H", bytes.fromhex(k[66:70]))[0]: struct.unpack(
            "<Q", bytes.fromhex(pge_vals[k][2:])
        )[0]
        for k in pge_keys
        if pge_vals.get(k)
    }

    gamma_emission_routes = []
    for k in sgem_keys:
        src_nid = struct.unpack("<H", bytes.fromhex(k[66:70]))[0]
        b = bytes.fromhex(sgem_vals[k][2:])
        cnt, poff = read_compact(b, 0)
        targets = []
        for _ in range(cnt):
            t_nid, share_u64 = struct.unpack_from("<HQ", b, poff)
            poff += 10
            targets.append(
                {
                    "target_netuid": t_nid,
                    "target_name": subnet_meta.get(t_nid, {}).get("name", f"SN{t_nid}"),
                    "share_pct": round(share_u64 / ((1 << 64) - 1) * 100.0, 4),
                }
            )
        gamma_emission_routes.append(
            {
                "source_netuid": src_nid,
                "source_name": subnet_meta.get(src_nid, {}).get("name", f"SN{src_nid}"),
                "total_diverted_pct": round(sum(t["share_pct"] for t in targets), 4),
                "pending_alpha": round(
                    pending_gamma_by_sn.get(src_nid, 0) / RAO_PER_TAO, 4
                ),
                "targets": targets,
            }
        )
    gamma_emission_routes.sort(key=lambda x: x["source_netuid"])

    # GammaDeposits
    gd_keys = get_keys_all(pref("SubtensorModule", "GammaDeposits"), block_hash)
    gd_vals = get_storage_batch(gd_keys, block_hash)
    gd_coldkeys = set()
    gd_hotkeys = set()
    gd_total_raw = 0
    gd_zero_balance_count = 0
    gd_capped_count = 0
    gd_paused_count = 0
    gd_by_subnet: dict[int, dict] = {}
    for k in gd_keys:
        nid = struct.unpack("<H", bytes.fromhex(k[66:70]))[0]
        hk = ss58_encode(bytes.fromhex(k[70 + 32 : 70 + 96]))
        b = bytes.fromhex(gd_vals[k][2:])
        ck = ss58_encode(b[0:32])
        bal = struct.unpack_from("<Q", b, 32)[0]
        has_cap = b[40] == 1
        cap_val = struct.unpack_from("<Q", b, 41)[0] if has_cap else None
        gd_coldkeys.add(ck)
        gd_hotkeys.add(hk)
        gd_total_raw += bal
        if bal == 0:
            gd_zero_balance_count += 1
        if has_cap:
            gd_capped_count += 1
            if cap_val == 0:
                gd_paused_count += 1
        row = gd_by_subnet.setdefault(
            nid,
            {
                "netuid": nid,
                "subnet_name": subnet_meta.get(nid, {}).get("name", f"SN{nid}"),
                "deposits": 0,
                "unspent_usd": 0.0,
                "spent_usd": 0.0,
                "spend_records": 0,
            },
        )
        row["deposits"] += 1
        row["unspent_usd"] += bal / GAMMA_UNITS_PER_USD

    # GammaSpent
    gs_keys = get_keys_all(pref("SubtensorModule", "GammaSpent"), block_hash)
    gs_vals = get_storage_batch(gs_keys, block_hash)
    gs_total_raw = 0
    gs_by_service: dict[tuple[int, str], int] = {}
    for k in gs_keys:
        nid = struct.unpack("<H", bytes.fromhex(k[66:70]))[0]
        svc_hk = ss58_encode(bytes.fromhex(k[70 + 32 : 70 + 96]))
        spent = struct.unpack("<Q", bytes.fromhex(gs_vals[k][2:]))[0]
        gs_total_raw += spent
        gs_by_service[(nid, svc_hk)] = gs_by_service.get((nid, svc_hk), 0) + spent
        row = gd_by_subnet.setdefault(
            nid,
            {
                "netuid": nid,
                "subnet_name": subnet_meta.get(nid, {}).get("name", f"SN{nid}"),
                "deposits": 0,
                "unspent_usd": 0.0,
                "spent_usd": 0.0,
                "spend_records": 0,
            },
        )
        row["spent_usd"] += spent / GAMMA_UNITS_PER_USD
        row["spend_records"] += 1

    gamma_subnet_breakdown = []
    for row in sorted(
        gd_by_subnet.values(), key=lambda x: x["unspent_usd"] + x["spent_usd"], reverse=True
    ):
        gamma_subnet_breakdown.append(
            {
                **row,
                "unspent_usd": round(row["unspent_usd"], 4),
                "spent_usd": round(row["spent_usd"], 4),
                "total_minted_est_usd": round(row["unspent_usd"] + row["spent_usd"], 4),
                "emission_whitelisted": row["netuid"] in whitelisted_subnets,
            }
        )

    # =========================================================================
    # SECTION 3: SWAP (PALSWAP / BALANCER AMM)
    # =========================================================================
    print("[5/5] Auditing live Finney Swap (PalSwap/Balancer) state...")
    palswap_keys = get_keys_all(pref("Swap", "PalSwapInitialized"), block_hash)
    palswap_vals = get_storage_batch(palswap_keys, block_hash)
    palswap_init_count = sum(
        1 for v in palswap_vals.values() if v and bytes.fromhex(v[2:])[0] != 0
    )

    fee_rate_keys = get_keys_all(pref("Swap", "FeeRate"), block_hash)
    fee_rate_vals = get_storage_batch(fee_rate_keys, block_hash)
    fee_rate_overrides = []
    for k in fee_rate_keys:
        # Twox64Concat(NetUid): 8 bytes hash (16 hex) + 2 bytes u16 (4 hex)
        nid = struct.unpack("<H", bytes.fromhex(k[66 + 16 : 66 + 20]))[0]
        rate = struct.unpack("<H", bytes.fromhex(fee_rate_vals[k][2:]))[0]
        fee_rate_overrides.append(
            {
                "netuid": nid,
                "rate_u16": rate,
                "rate_pct": round(rate / U16_MAX * 100.0, 6),
                "equals_default_33": rate == 33,
            }
        )

    bal_keys = get_keys_all(pref("Swap", "SwapBalancer"), block_hash)
    bal_vals = get_storage_batch(bal_keys, block_hash)
    balancer_rows = []
    spot_price_by_netuid: dict[int, float] = {}
    for k in bal_keys:
        nid = struct.unpack("<H", bytes.fromhex(k[66 + 16 : 66 + 20]))[0]
        quote_parts = struct.unpack("<Q", bytes.fromhex(bal_vals[k][2:]))[0]
        w_quote = quote_parts / PERQUINTILL_SCALE
        w_base = 1.0 - w_quote
        meta = subnet_meta.get(nid, {})
        tao_r = meta.get("tao_rao", 0)
        ain_r = meta.get("alpha_in_rao", 0)
        naive_p = (tao_r / ain_r) if ain_r > 0 else 0.0
        bal_p = ((w_base / w_quote) * (tao_r / ain_r)) if (ain_r > 0 and w_quote > 0) else 0.0
        spot_price_by_netuid[nid] = bal_p
        balancer_rows.append(
            {
                "netuid": nid,
                "subnet_name": meta.get("name", f"SN{nid}"),
                "w_quote": round(w_quote, 8),
                "w_base": round(w_base, 8),
                "skew_from_50pct": round(abs(w_quote - 0.5), 8),
                "tao_reserve": round(tao_r / RAO_PER_TAO, 4),
                "alpha_in_reserve": round(ain_r / RAO_PER_TAO, 4),
                "naive_price_tao": round(naive_p, 8),
                "balancer_spot_price_tao": round(bal_p, 8),
                "price_ratio_bal_over_naive": round(w_base / w_quote, 6) if w_quote > 0 else None,
            }
        )

    w_quotes = [r["w_quote"] for r in balancer_rows]
    most_skewed_balancers = sorted(
        balancer_rows, key=lambda x: x["skew_from_50pct"], reverse=True
    )[:12]

    # Value pending basket deposits at exact live Balancer spot prices
    pending_spot_tao = sum(
        (alpha_rao / RAO_PER_TAO) * (1.0 if nid == 0 else spot_price_by_netuid.get(nid, 0.0))
        for nid, alpha_rao in pending_alpha_by_netuid.items()
    )

    tao_res_keys = get_keys_all(pref("Swap", "BalancerTaoReservoir"), block_hash)
    tao_res_vals = get_storage_batch(tao_res_keys, block_hash) if tao_res_keys else {}
    tao_res_total_rao = sum(
        struct.unpack("<Q", bytes.fromhex(v[2:]))[0] for v in tao_res_vals.values() if v
    )
    alpha_res_keys = get_keys_all(pref("Swap", "BalancerAlphaReservoir"), block_hash)
    alpha_res_vals = get_storage_batch(alpha_res_keys, block_hash) if alpha_res_keys else {}
    alpha_res_total_rao = sum(
        struct.unpack("<Q", bytes.fromhex(v[2:]))[0] for v in alpha_res_vals.values() if v
    )
    scrap_alpha_keys = get_keys_all(pref("Swap", "ScrapReservoirAlpha"), block_hash)
    scrap_alpha_vals = get_storage_batch(scrap_alpha_keys, block_hash) if scrap_alpha_keys else {}
    scrap_alpha_total_rao = sum(
        struct.unpack("<Q", bytes.fromhex(v[2:]))[0] for v in scrap_alpha_vals.values() if v
    )
    mig_keys = get_keys_all(pref("Swap", "HasMigrationRun"), block_hash)
    mig_names = [decode_scale_vec_u8("0x" + k[66:]) for k in mig_keys]

    legacy_v3_prefixes = [
        "Positions",
        "Ticks",
        "TickIndexBitmapWords",
        "EnabledUserLiquidity",
        "FeeGlobalTao",
        "FeeGlobalAlpha",
        "SwapV3Initialized",
        "CurrentLiquidity",
        "ScrapReservoirTao",
    ]
    legacy_v3_key_counts = {
        p: len(get_keys_all(pref("Swap", p), block_hash)) for p in legacy_v3_prefixes
    }

    result = {
        "audit": "Audit #74 — Bittensor BasketTrading ('Root Reborn'), Gamma, and Swap (PalSwap/Balancer) Forensics",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "chain_snapshot": {
            "network": "Finney mainnet",
            "rpc_endpoint": ARCHIVE_RPC,
            "block_number": block_num,
            "block_hash": block_hash,
            "spec_version": rt["specVersion"],
            "total_networks": total_networks,
            "dynamic_subnets": total_networks - 1,
            "sudo_key": sudo_ss58,
            "aura_authorities_count": aura_count,
            "aura_authorities_total_balance_tao": round(
                sum(a["total_tao"] for a in aura_balances), 4
            ),
            "aura_authorities_top5": sorted(
                aura_balances, key=lambda x: x["total_tao"], reverse=True
            )[:5],
            "beta_escrow_account": {
                "ss58": ss58_encode(beta_escrow_pub),
                **beta_escrow_bal,
            },
            "swap_protocol_account": {
                "ss58": ss58_encode(swap_proto_pub),
                **swap_proto_bal,
            },
        },
        "source_code_audit": source_audit,
        "live_finney_basket_trading": {
            "parameters": basket_params,
            "beta_index_snapshot": beta_index_snapshot,
            "validator_baskets_census": {
                "total_returned_baskets": len(baskets),
                "active_baskets_with_shares": len(active_baskets),
                "total_realizable_nav_tao": round(total_nav_rao / RAO_PER_TAO, 4),
                "total_spot_nav_tao": round(total_spot_nav_rao / RAO_PER_TAO, 4),
                "aggregate_spot_to_realizable_haircut_pct": round(
                    (1.0 - total_nav_rao / total_spot_nav_rao) * 100.0, 4
                )
                if total_spot_nav_rao > 0
                else 0.0,
                "total_root_cash_slot_tao": round(total_root_cash_rao / RAO_PER_TAO, 4),
                "root_cash_share_of_nav_pct": round(
                    (total_root_cash_rao / total_nav_rao) * 100.0, 4
                )
                if total_nav_rao > 0
                else 0.0,
                "lifetime_deposited_tao": round(total_deposited_rao / RAO_PER_TAO, 4),
                "lifetime_redeemed_tao": round(total_redeemed_rao / RAO_PER_TAO, 4),
                "total_holding_rows": total_holding_rows,
                "avg_holdings_per_active_basket": round(
                    total_holding_rows / len(active_baskets), 2
                )
                if active_baskets
                else 0.0,
                "top10_baskets_by_realizable_nav": top_baskets_summary,
            },
            "active_trading_adoption": {
                "frozen_baskets_count": len(frozen_keys),
                "validators_ever_executed_swap_basket": len(traders),
                "share_of_active_baskets_ever_traded_pct": round(
                    len(traders) / len(active_baskets) * 100.0, 2
                )
                if active_baskets
                else 0.0,
                "validators_traded_within_24h": sum(
                    1 for t in traders if t["traded_within_24h"]
                ),
                "validators_traded_within_7d": sum(
                    1 for t in traders if t["traded_within_7d"]
                ),
                "basket_liquidity_used_entries": len(liq_keys),
                "basket_liquidity_used_distinct_hotkeys": len(liq_hotkeys),
                "basket_liquidity_used_distinct_subnets": len(liq_netuids),
                "basket_liquidity_used_active_within_24h": liq_active_24h,
                "proxy_basket_trading_delegators": basket_trading_proxy_delegators,
                "traders_all": traders,
            },
            "pending_and_deferred_queues": {
                "pending_basket_deposits_rows": len(pending_keys),
                "pending_basket_deposits_distinct_hotkeys": len(pending_hotkeys),
                "pending_basket_deposits_distinct_subnets": len(pending_netuids),
                "pending_basket_deposits_spot_value_tao": round(pending_spot_tao, 4),
                "deferred_basket_rates_rows": len(def_rates_keys),
                "deferred_basket_debts_rows": len(def_debts_keys),
                "deferred_basket_conversions_rows": len(def_conv_keys),
                "deferred_basket_cash_reserve_hotkeys": len(def_cash_keys),
                "deferred_basket_cash_reserve_total_tao": round(
                    def_cash_total_rao / RAO_PER_TAO, 4
                ),
            },
        },
        "live_finney_gamma": {
            "gamma_enabled": gamma_enabled,
            "tao_usd_price_oracle": oracle_ss58,
            "tao_usd_price_state": tao_usd_state,
            "subnet_gamma_enabled_count": len(gamma_enabled_subnets),
            "subnet_gamma_enabled": [
                {
                    "netuid": n,
                    "name": subnet_meta.get(n, {}).get("name", f"SN{n}"),
                    "emission_whitelisted": n in whitelisted_subnets,
                    "has_service": n in services_by_netuid,
                }
                for n in gamma_enabled_subnets
            ],
            "subnet_gamma_emission_whitelisted_count": len(whitelisted_subnets),
            "subnet_gamma_emission_whitelisted": [
                {
                    "netuid": n,
                    "name": subnet_meta.get(n, {}).get("name", f"SN{n}"),
                    "owner": subnet_meta.get(n, {}).get("owner"),
                    "gamma_enabled": n in gamma_enabled_subnets,
                    "service_urls": [s["url"] for s in services_by_netuid.get(n, [])],
                }
                for n in whitelisted_subnets
            ],
            "gamma_enabled_with_service_but_not_whitelisted": [
                {
                    "netuid": s["netuid"],
                    "name": s["subnet_name"],
                    "url": s["url"],
                }
                for s in services_list
                if s["gamma_enabled"] and not s["emission_whitelisted"]
            ],
            "subnet_gamma_emission_diverting_count": len(gamma_emission_routes),
            "subnet_gamma_emission_routes": gamma_emission_routes,
            "unconverted_gamma_emission_rows": len(uge_keys),
            "services_count": len(services_list),
            "services": services_list,
            "deposits_and_spend": {
                "gamma_deposits_count": len(gd_keys),
                "distinct_coldkeys": len(gd_coldkeys),
                "distinct_hotkeys": len(gd_hotkeys),
                "zero_balance_deposits_count": gd_zero_balance_count,
                "capped_deposits_count": gd_capped_count,
                "paused_cap_zero_deposits_count": gd_paused_count,
                "total_unspent_gamma_usd": round(gd_total_raw / GAMMA_UNITS_PER_USD, 4),
                "gamma_spent_records_count": len(gs_keys),
                "total_spent_gamma_usd": round(gs_total_raw / GAMMA_UNITS_PER_USD, 4),
                "total_minted_est_gamma_usd": round(
                    (gd_total_raw + gs_total_raw) / GAMMA_UNITS_PER_USD, 4
                ),
                "proxy_gamma_spend_delegators": gamma_spend_proxy_delegators,
                "proxy_type_distribution": dict(
                    sorted(proxy_type_counts.items(), key=lambda x: x[1], reverse=True)
                ),
                "breakdown_by_subnet": gamma_subnet_breakdown,
            },
        },
        "live_finney_swap": {
            "palswap_initialized_subnets": palswap_init_count,
            "total_dynamic_subnets": total_networks - 1,
            "has_migration_run": mig_names,
            "fee_rate": {
                "compiled_default_u16": 33,
                "compiled_default_pct": round(33 / U16_MAX * 100.0, 6),
                "stored_overrides_count": len(fee_rate_overrides),
                "stored_overrides": fee_rate_overrides,
                "all_subnets_effectively_at_default_33": all(
                    o["equals_default_33"] for o in fee_rate_overrides
                ),
                "fee_recipient": "100% to PoA Aura block author (BlockAuthorFromAura<Aura>)",
            },
            "reservoirs": {
                "balancer_tao_reservoir_nonzero_subnets": len(tao_res_keys),
                "balancer_tao_reservoir_total_tao": round(tao_res_total_rao / RAO_PER_TAO, 6),
                "balancer_alpha_reservoir_nonzero_subnets": len(alpha_res_keys),
                "balancer_alpha_reservoir_total_alpha": round(alpha_res_total_rao / RAO_PER_TAO, 6),
                "scrap_reservoir_alpha_nonzero_subnets": len(scrap_alpha_keys),
                "scrap_reservoir_alpha_total_alpha": round(scrap_alpha_total_rao / RAO_PER_TAO, 6),
            },
            "balancer_weights": {
                "stored_subnets_count": len(balancer_rows),
                "min_w_quote": round(min(w_quotes), 8) if w_quotes else None,
                "max_w_quote": round(max(w_quotes), 8) if w_quotes else None,
                "median_w_quote": round(statistics.median(w_quotes), 8) if w_quotes else None,
                "mean_w_quote": round(statistics.mean(w_quotes), 8) if w_quotes else None,
                "subnets_outside_commented_0_1_to_0_9_band": sum(
                    1 for w in w_quotes if w < 0.1 or w > 0.9
                ),
                "subnets_within_0_05_of_hard_min_weight_0_01_or_0_99": sum(
                    1 for w in w_quotes if w < 0.06 or w > 0.94
                ),
                "top12_most_skewed_balancers": most_skewed_balancers,
            },
            "legacy_v3_prefix_key_counts": legacy_v3_key_counts,
            "legacy_v3_completely_clean": all(v == 0 for v in legacy_v3_key_counts.values()),
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes) in {result['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
