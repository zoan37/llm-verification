#!/usr/bin/env python3
"""
Chutes (Bittensor SN64) Full 1,408-Chute Fleet Utilization & Miner Score Audit ($0.00).

Reads strictly public, unauthenticated Chutes API endpoints:
  - https://api.chutes.ai/chutes/utilization (all 1,408 deployed chutes)
  - https://api.chutes.ai/miner/scores (all active SN64 miners, instances & compute units)

Quantifies fleet-wide real request volume, zero-request chute share, idle GPU
instance share, and concentration of compute units across active miners.
"""
from __future__ import annotations

import json
import pathlib
import statistics
import time
import urllib.request

OUT_PATH = pathlib.Path(__file__).resolve().parent / "results" / "chutes_fleet_wide_1408_audit.json"
UA = {"User-Agent": "llm-verification-chutes-audit/1.0"}


def fetch_json(url: str):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode())


def main():
    t0 = time.monotonic()
    util = fetch_json("https://api.chutes.ai/chutes/utilization")
    mscores = fetch_json("https://api.chutes.ai/miner/scores")

    tot_chutes = len(util)
    tot_reqs_1h = sum(float(u.get("total_requests_1h") or 0) for u in util)
    tot_comp_1h = sum(float(u.get("completed_requests_1h") or 0) for u in util)
    tot_rl_1h = sum(float(u.get("rate_limited_requests_1h") or 0) for u in util)
    zero_req_1h = [u for u in util if float(u.get("total_requests_1h") or 0) == 0]
    active = [u for u in util if float(u.get("total_requests_1h") or 0) > 0]

    # Instance counts across chutes
    tot_active_inst = sum(int(u.get("active_instance_count") or u.get("instance_count") or 0) for u in util)
    zero_req_inst = sum(int(u.get("active_instance_count") or u.get("instance_count") or 0) for u in zero_req_1h)
    lt5_util_inst = sum(
        int(u.get("active_instance_count") or u.get("instance_count") or 0)
        for u in util if float(u.get("utilization_1h") or 0) < 0.05
    )
    lt10_util_inst = sum(
        int(u.get("active_instance_count") or u.get("instance_count") or 0)
        for u in util if float(u.get("utilization_1h") or 0) < 0.10
    )

    # Top-2 & Top-5 request share
    by_req = sorted(util, key=lambda x: -float(x.get("total_requests_1h") or 0))
    top2_req = sum(float(u.get("total_requests_1h") or 0) for u in by_req[:2])
    top5_req = sum(float(u.get("total_requests_1h") or 0) for u in by_req[:5])

    rv = mscores.get("raw_values", {})
    tot_m_inst = sum(float(v.get("total_instances") or 0) for v in rv.values())
    tot_cu = sum(float(v.get("instance_compute_units") or 0) for v in rv.values())
    miners_sorted = sorted(rv.items(), key=lambda kv: -float(kv[1].get("instance_compute_units") or 0))

    report = {
        "audit_name": "chutes_fleet_wide_1408_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "fleet_summary": {
            "total_chutes": tot_chutes,
            "active_chutes_gt0_req_1h": len(active),
            "zero_request_chutes_1h": len(zero_req_1h),
            "zero_request_chutes_pct": round(100.0 * len(zero_req_1h) / max(tot_chutes, 1), 2),
            "chutes_lt1pct_util_1h": sum(1 for u in util if float(u.get("utilization_1h") or 0) < 0.01),
            "chutes_lt5pct_util_1h": sum(1 for u in util if float(u.get("utilization_1h") or 0) < 0.05),
            "total_requests_1h": int(tot_reqs_1h),
            "completed_requests_1h": int(tot_comp_1h),
            "rate_limited_requests_1h": int(tot_rl_1h),
            "fleet_requests_per_second": round(tot_reqs_1h / 3600.0, 2),
            "active_chutes_median_util_1h_pct": round(statistics.median([float(u.get("utilization_1h") or 0) for u in active]) * 100, 2) if active else 0.0,
            "active_chutes_mean_util_1h_pct": round(statistics.mean([float(u.get("utilization_1h") or 0) for u in active]) * 100, 2) if active else 0.0,
            "top2_chutes_request_share_pct": round(100.0 * top2_req / max(tot_reqs_1h, 1.0), 2),
            "top5_chutes_request_share_pct": round(100.0 * top5_req / max(tot_reqs_1h, 1.0), 2),
            "sum_chute_active_instances": tot_active_inst,
            "instances_on_zero_req_chutes": zero_req_inst,
            "instances_lt5pct_util_1h": lt5_util_inst,
            "instances_lt5pct_util_1h_pct": round(100.0 * lt5_util_inst / max(tot_active_inst, 1), 2),
            "instances_lt10pct_util_1h": lt10_util_inst,
            "instances_lt10pct_util_1h_pct": round(100.0 * lt10_util_inst / max(tot_active_inst, 1), 2),
        },
        "top_15_chutes_by_1h_requests": [
            {
                "name": u.get("name"),
                "active_instances": int(u.get("active_instance_count") or u.get("instance_count") or 0),
                "requests_1h": int(float(u.get("total_requests_1h") or 0)),
                "util_1h_pct": round(float(u.get("utilization_1h") or 0) * 100, 2),
                "rate_limit_1h_pct": round(float(u.get("rate_limit_ratio_1h") or 0) * 100, 2),
                "effective_multiplier": u.get("effective_multiplier"),
            }
            for u in by_req[:15]
        ],
        "miner_scores_summary": {
            "active_miners": len(rv),
            "total_instances": int(tot_m_inst),
            "requests_per_sec_per_instance": round((tot_reqs_1h / 3600.0) / max(tot_m_inst, 1.0), 4),
            "top1_compute_units_pct": round(100.0 * float(miners_sorted[0][1]["instance_compute_units"]) / max(tot_cu, 1.0), 2) if miners_sorted else 0.0,
            "top3_compute_units_pct": round(100.0 * sum(float(v["instance_compute_units"]) for _, v in miners_sorted[:3]) / max(tot_cu, 1.0), 2),
            "top_10_miners": [
                {
                    "hotkey": hk,
                    "total_instances": int(float(v.get("total_instances") or 0)),
                    "compute_units_pct": round(100.0 * float(v.get("instance_compute_units") or 0) / max(tot_cu, 1.0), 2),
                    "bounty_score": float(v.get("bounty_score") or 0),
                }
                for hk, v in miners_sorted[:10]
            ],
        },
    }

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    fs = report["fleet_summary"]
    ms = report["miner_scores_summary"]
    print(f"Saved -> {OUT_PATH} ({report['elapsed_seconds']}s)")
    print(f"Chutes 1,408-chute fleet: {fs['total_requests_1h']:,} req/1h ({fs['fleet_requests_per_second']} req/s = {ms['requests_per_sec_per_instance']} req/s/inst across {ms['total_instances']} inst!)")
    print(f"Zero-req chutes: {fs['zero_request_chutes_1h']}/{fs['total_chutes']} ({fs['zero_request_chutes_pct']}%) | Instances <5% util: {fs['instances_lt5pct_util_1h']}/{fs['sum_chute_active_instances']} ({fs['instances_lt5pct_util_1h_pct']}%) | <10% util: {fs['instances_lt10pct_util_1h']}/{fs['sum_chute_active_instances']} ({fs['instances_lt10pct_util_1h_pct']}%)")
    print(f"Top-2 chutes share of all 1h requests: {fs['top2_chutes_request_share_pct']}% | Top-5: {fs['top5_chutes_request_share_pct']}%")


if __name__ == "__main__":
    main()
