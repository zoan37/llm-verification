#!/usr/bin/env python3
"""
Bittensor 130-Subnet Real Protocol TAO Inflow vs. Paper Alpha Printing Ratio
& On-Chain GitHub Repository Liveness Census ($0.00).

Measures live on Finney Substrate RPC + lightweight HTTP HEAD checks on github.com:
  1. Exact post-halving real TAO minted/day via 100-block TotalIssuance delta
  2. Root SN0 stake share vs dTAO subnet AMM pools
  3. Real protocol TAO injected (SubnetTaoInEmission * 7200) vs full paper alpha
     printed (alpha_out_tao_equiv / 0.82) across all 130 subnets — including how
     many subnets receive literally 0.0 TAO/day of protocol TAO inflow while still
     printing hundreds of TAO/day in pure-dilution alpha!
  4. On-chain SubnetIdentitiesV3 github_repo liveness across all 130 subnets:
     missing/empty vs HTTP 404/dead/private vs reachable public repository.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
OUT_PATH = ROOT / "results" / "bittensor_tao_inflow_and_repo_audit.json"

sys.path.insert(0, str(ROOT))
from bittensor_network_wide_census import query_keys_atomic, rpc_call, storage_key


def check_repo_url(raw_url: str) -> tuple[str, int | None, str]:
    u = (raw_url or "").strip()
    if not u:
        return ("missing", None, "")
    if not u.startswith(("http://", "https://")):
        if u.startswith("github.com/"):
            u = "https://" + u
        elif "/" in u and " " not in u and "." not in u.split("/")[0]:
            u = "https://github.com/" + u
        else:
            return ("malformed_or_non_github", None, u)
    if "github.com" not in u.lower():
        return ("non_github_url", None, u)
    # Normalize to https://github.com/owner/repo
    clean = u.removesuffix(".git").rstrip("/")
    req = urllib.request.Request(clean, method="HEAD", headers={"User-Agent": "llm-verification-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            return ("live_public", r.status, clean)
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            return ("dead_or_private_404", e.code, clean)
        if e.code in (405, 403):
            # Fallback GET for endpoints disallowing HEAD
            try:
                req2 = urllib.request.Request(clean, headers={"User-Agent": "llm-verification-audit/1.0"})
                with urllib.request.urlopen(req2, timeout=12) as r2:
                    return ("live_public", r2.status, clean)
            except urllib.error.HTTPError as e2:
                return ("dead_or_private_404" if e2.code in (404, 410) else "http_error", e2.code, clean)
        return ("http_error", e.code, clean)
    except Exception:
        return ("unreachable", None, clean)


def main():
    t0 = time.monotonic()
    census = json.loads(CENSUS_PATH.read_text())
    subnets = census["all_subnets"]

    bh_now = rpc_call("chain_getFinalizedHead", [])
    blk_now = int(rpc_call("chain_getHeader", [bh_now])["number"], 16)
    bh_old = rpc_call("chain_getBlockHash", [blk_now - 100])

    iss_k = storage_key("TotalIssuance")
    stk_k = storage_key("TotalStake")
    sn0_tao_k = storage_key("SubnetTAO", (0).to_bytes(2, "little"))
    iss_now = int.from_bytes(bytes.fromhex(rpc_call("state_getStorage", [iss_k, bh_now])[2:])[:8], "little") / 1e9
    iss_old = int.from_bytes(bytes.fromhex(rpc_call("state_getStorage", [iss_k, bh_old])[2:])[:8], "little") / 1e9
    tot_stake = int.from_bytes(bytes.fromhex(rpc_call("state_getStorage", [stk_k, bh_now])[2:])[:8], "little") / 1e9
    sn0_tao = int.from_bytes(bytes.fromhex(rpc_call("state_getStorage", [sn0_tao_k, bh_now])[2:])[:8], "little") / 1e9
    real_tao_minted_day = (iss_now - iss_old) / 100.0 * 7200.0

    # Fetch SubnetTaoInEmission across all 130 subnets atomically
    tin_keys = {s["netuid"]: storage_key("SubnetTaoInEmission", s["netuid"].to_bytes(2, "little")) for s in subnets}
    tin_kv = query_keys_atomic(list(tin_keys.values()), bh_now, chunk_size=150)

    print(f"=== Bittensor TAO-Inflow & 130-Subnet GitHub Repo Audit (block {blk_now}, $0.00) ===", flush=True)

    # Check all 130 GitHub repo URLs politely with ThreadPoolExecutor(max_workers=8)
    def _chk(s):
        st, code, clean = check_repo_url(s.get("github_repo", ""))
        return (s["netuid"], st, code, clean)

    with ThreadPoolExecutor(max_workers=8) as ex:
        repo_results = {nu: (st, code, clean) for nu, st, code, clean in ex.map(_chk, subnets)}

    tot_tin_day = 0.0
    tot_full_alpha_day = 0.0
    zero_tin_subnets = []
    pos_tin_ratios = []
    repo_buckets = {}
    no_live_repo_top = []

    for s in subnets:
        nu = s["netuid"]
        v = tin_kv.get(tin_keys[nu])
        tin = int.from_bytes(bytes.fromhex(v[2:]), "little") / 1e9 * 7200.0 if v else 0.0
        full_alpha = s["alpha_out_tao_equiv_per_day"] / 0.82
        tot_tin_day += tin
        tot_full_alpha_day += full_alpha

        if tin <= 0.0001 and full_alpha > 0.0:
            zero_tin_subnets.append({
                "netuid": nu,
                "name": s["name"],
                "real_tao_in_day": 0.0,
                "full_paper_alpha_tao_day": round(full_alpha, 2),
                "tao_pool": s["tao_pool"],
                "paid_miners": s["active_paid_miners"],
                "owner_coldkey_capture_pct": s["owner_coldkey_capture_pct"],
            })
        elif tin > 0.0001:
            pos_tin_ratios.append({
                "netuid": nu,
                "name": s["name"],
                "real_tao_in_day": round(tin, 2),
                "full_paper_alpha_tao_day": round(full_alpha, 2),
                "paper_to_real_tao_ratio": round(full_alpha / tin, 2),
            })

        st, code, clean = repo_results[nu]
        b = repo_buckets.setdefault(st, {"subnets": 0, "full_alpha_tao_day": 0.0})
        b["subnets"] += 1
        b["full_alpha_tao_day"] += full_alpha
        if st != "live_public":
            no_live_repo_top.append({
                "netuid": nu,
                "name": s["name"],
                "repo_status": st,
                "http_status": code,
                "raw_github_repo": s.get("github_repo", ""),
                "full_paper_alpha_tao_day": round(full_alpha, 2),
                "paid_miners": s["active_paid_miners"],
                "owner_coldkey_capture_pct": s["owner_coldkey_capture_pct"],
            })

    zero_tin_subnets.sort(key=lambda x: -x["full_paper_alpha_tao_day"])
    pos_tin_ratios.sort(key=lambda x: -x["full_paper_alpha_tao_day"])
    no_live_repo_top.sort(key=lambda x: -x["full_paper_alpha_tao_day"])

    zero_tin_alpha_sum = sum(x["full_paper_alpha_tao_day"] for x in zero_tin_subnets)
    repo_summary = {}
    for k, v in repo_buckets.items():
        repo_summary[k] = {
            "subnets": v["subnets"],
            "subnet_pct": round(100.0 * v["subnets"] / len(subnets), 2),
            "full_alpha_tao_day": round(v["full_alpha_tao_day"], 2),
            "network_emission_share_pct": round(100.0 * v["full_alpha_tao_day"] / max(tot_full_alpha_day, 1.0), 2),
        }

    non_live_cnt = sum(v["subnets"] for k, v in repo_buckets.items() if k != "live_public")
    non_live_em = sum(v["full_alpha_tao_day"] for k, v in repo_buckets.items() if k != "live_public")

    report = {
        "audit_name": "bittensor_tao_inflow_and_repo_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "finney_block": blk_now,
        "post_halving_tao_flow": {
            "real_net_tao_minted_per_block_100blk_avg": round((iss_now - iss_old) / 100.0, 6),
            "real_net_tao_minted_per_day": round(real_tao_minted_day, 2),
            "root_sn0_staked_tao": round(sn0_tao, 2),
            "total_staked_tao": round(tot_stake, 2),
            "root_sn0_share_of_all_stake_pct": round(100.0 * sn0_tao / max(tot_stake, 1.0), 2),
            "total_protocol_tao_injected_into_130_amms_per_day": round(tot_tin_day, 2),
            "total_full_paper_alpha_printed_per_day": round(tot_full_alpha_day, 2),
            "network_paper_alpha_to_real_tao_inflow_ratio": round(tot_full_alpha_day / max(tot_tin_day, 1.0), 2),
            "zero_tao_inflow_subnets_count": len(zero_tin_subnets),
            "zero_tao_inflow_subnets_pct": round(100.0 * len(zero_tin_subnets) / len(subnets), 2),
            "zero_tao_inflow_paper_alpha_tao_day": round(zero_tin_alpha_sum, 2),
            "zero_tao_inflow_share_of_all_alpha_pct": round(100.0 * zero_tin_alpha_sum / max(tot_full_alpha_day, 1.0), 2),
            "top_15_zero_tao_inflow_subnets": zero_tin_subnets[:15],
            "top_15_positive_inflow_subnets": pos_tin_ratios[:15],
        },
        "github_repo_liveness_census": {
            "total_subnets": len(subnets),
            "by_status": repo_summary,
            "without_live_public_github_repo_count": non_live_cnt,
            "without_live_public_github_repo_pct": round(100.0 * non_live_cnt / len(subnets), 2),
            "without_live_public_github_repo_alpha_tao_day": round(non_live_em, 2),
            "without_live_public_github_repo_emission_share_pct": round(100.0 * non_live_em / max(tot_full_alpha_day, 1.0), 2),
            "top_20_subnets_without_live_public_github_repo": no_live_repo_top[:20],
        },
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    pf = report["post_halving_tao_flow"]
    rg = report["github_repo_liveness_census"]
    print(f"\nSaved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"Real TAO minted/day: {pf['real_net_tao_minted_per_day']:,.1f} TAO/d | Root SN0 share of all stake: {pf['root_sn0_share_of_all_stake_pct']}%")
    print(f"Protocol TAO injected into all 130 AMMs: {pf['total_protocol_tao_injected_into_130_amms_per_day']:,.1f} TAO/d vs Paper Alpha printed: {pf['total_full_paper_alpha_printed_per_day']:,.1f} TAO/d ({pf['network_paper_alpha_to_real_tao_inflow_ratio']}x!)")
    print(f"ZERO-TAO-INFLOW subnets: {pf['zero_tao_inflow_subnets_count']}/130 ({pf['zero_tao_inflow_subnets_pct']}%) printing {pf['zero_tao_inflow_paper_alpha_tao_day']:,.1f} TAO/d ({pf['zero_tao_inflow_share_of_all_alpha_pct']}% of ALL alpha!)")
    print(f"GitHub Repo Census: {rg['without_live_public_github_repo_count']}/130 ({rg['without_live_public_github_repo_pct']}%) lack a live public GitHub repo (taking {rg['without_live_public_github_repo_emission_share_pct']}% = {rg['without_live_public_github_repo_alpha_tao_day']:,.1f} TAO/d!)")
    print("  Breakdown:", json.dumps(rg["by_status"], indent=2))
    print("\n=== TOP 10 ZERO-TAO-INFLOW SUBNETS STILL PRINTING ALPHA ===")
    for x in pf["top_15_zero_tao_inflow_subnets"][:10]:
        print(f"  SN{x['netuid']:3d} ({x['name'][:16]:16s}): real_TAO_in=0.0 | paper_alpha={x['full_paper_alpha_tao_day']:6.1f} TAO/d | pool={x['tao_pool']:7.1f} | paid={x['paid_miners']:3d} | own={x['owner_coldkey_capture_pct']:5.1f}%")
    print("\n=== TOP 10 SUBNETS WITHOUT LIVE PUBLIC GITHUB REPO ===")
    for x in rg["top_20_subnets_without_live_public_github_repo"][:10]:
        print(f"  SN{x['netuid']:3d} ({x['name'][:16]:16s}): {x['repo_status']:20s} ({x['http_status']}) | {x['full_paper_alpha_tao_day']:6.1f} TAO/d | paid={x['paid_miners']:3d} | raw='{x['raw_github_repo'][:45]}'")


if __name__ == "__main__":
    main()
