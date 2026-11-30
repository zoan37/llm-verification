#!/usr/bin/env python3
"""
Chutes SN64 Official Revenue Ceiling, Per-Model Economics & Top-17 Miner Audit ($0.00).

Reproducibly audits public unauthenticated Chutes API endpoints + live Finney RPC:
  1. `https://api.chutes.ai/invocations/usage` — Chutes's own upper-bound revenue ledger
     (`chutesai/chutes-api/api/invocation/router.py:183-188`: "the amount of revenue we
     would be receiving if no usage was free").
  2. `https://api.chutes.ai/invocations/stats/llm` + `https://api.chutes.ai/chutes/` —
     independent token x list-price cross-check across 7 full days (input, cached, output)
     and Chutes's live implied TAO/USD rate.
  3. Live Bittensor Finney `SN64` on-chain alpha emission rate vs. Chutes's revenue ceiling
     (and head-to-head against Engy SN53 Epoch-23 settled revenue).
  4. `https://api.chutes.ai/miner/scores`, `/miner/stats`, and `/audit/` + `/audit/download`
     across all 17 scored Chutes miners — exact chutes hosted, utilization, compute-unit
     multiplier chasm, and Prometheus uptime failure rate.
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
OUT_PATH = ROOT / "results" / "chutes_revenue_ceiling_and_miner_audit.json"
CENSUS_PATH = ROOT / "results" / "bittensor_network_wide_census.json"
ENGY_PATH = ROOT / "results" / "engy_sn53_forensics_audit.json"


def fetch_json(url: str, timeout: int = 25):
    req = urllib.request.Request(url, headers={"User-Agent": "llm-verification-audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    t0 = time.monotonic()
    print("=== Chutes SN64 Revenue Ceiling & Top-17 Miner Audit ($0.00) ===", flush=True)

    # 1. Official /invocations/usage (zero-free-tier revenue ceiling)
    usage_rows = fetch_json("https://api.chutes.ai/invocations/usage")
    by_day_usage: dict[str, dict] = collections.defaultdict(lambda: {"usd_amount": 0.0, "invocation_count": 0, "active_chutes": 0})
    for r in usage_rows:
        dt = r.get("date", "")
        by_day_usage[dt]["usd_amount"] += float(r.get("usd_amount") or 0.0)
        by_day_usage[dt]["invocation_count"] += int(r.get("invocation_count") or 0)
        by_day_usage[dt]["active_chutes"] += 1
    usage_dates = sorted(by_day_usage.keys())
    # Exclude partial latest UTC day if invocation count < 20% of previous day
    full_dates = usage_dates[:-1] if len(usage_dates) >= 2 and by_day_usage[usage_dates[-1]]["invocation_count"] < 0.25 * by_day_usage[usage_dates[-2]]["invocation_count"] else usage_dates
    last7_dates = full_dates[-7:]
    last7_usage_usd = sum(by_day_usage[d]["usd_amount"] for d in last7_dates)
    last7_usage_inv = sum(by_day_usage[d]["invocation_count"] for d in last7_dates)

    # 2. All public chutes pricing + implied TAO/USD
    pricing_by_id = {}
    pricing_by_name = {}
    tao_usd_samples = []
    page = 0
    while True:
        data = fetch_json(f"https://api.chutes.ai/chutes/?limit=200&page={page}&include_public=true")
        items = data.get("items", [])
        if not items:
            break
        for it in items:
            cid = it.get("chute_id")
            nm = it.get("name")
            cep = (it.get("current_estimated_price") or {}).get("per_million_tokens") or {}
            pin = (cep.get("input") or {}).get("usd")
            pout = (cep.get("output") or {}).get("usd")
            pcac = (cep.get("input_cache_read") or {}).get("usd")
            ptao = (cep.get("input") or {}).get("tao")
            if pin and ptao and ptao > 0:
                tao_usd_samples.append(pin / ptao)
            if pin is not None and pout is not None:
                rec = {
                    "in_usd_per_m": float(pin),
                    "out_usd_per_m": float(pout),
                    "cached_usd_per_m": float(pcac) if pcac is not None else float(pin) * 0.1,
                    "name": nm,
                }
                pricing_by_id[cid] = rec
                if nm:
                    pricing_by_name[nm] = rec
        if (page + 1) * 200 >= data.get("total", 0):
            break
        page += 1
    tao_usd = sum(tao_usd_samples) / len(tao_usd_samples) if tao_usd_samples else 185.73

    # 3. Independent 7-day LLM token x list-price cross-check
    llm_rows = fetch_json("https://api.chutes.ai/invocations/stats/llm")
    last7_set = set(last7_dates)
    m7 = collections.defaultdict(lambda: {"req": 0, "in": 0, "out": 0, "cac": 0, "rev_usd": 0.0, "matched": False})
    tot_in = tot_out = tot_cac = tot_req = 0
    matched_rev = 0.0
    unmatched_unc = unmatched_cac = unmatched_out = 0
    for r in llm_rows:
        if r.get("date") not in last7_set:
            continue
        cid = r.get("chute_id")
        nm = r.get("name") or "[unknown]"
        req_c = int(r.get("total_requests") or 0)
        inp = int(r.get("total_input_tokens") or 0)
        out = int(r.get("total_output_tokens") or 0)
        cac = min(inp, int(r.get("total_cached_tokens") or 0))
        unc = max(0, inp - cac)
        tot_req += req_c
        tot_in += inp
        tot_out += out
        tot_cac += cac
        m = m7[nm]
        m["req"] += req_c
        m["in"] += inp
        m["out"] += out
        m["cac"] += cac
        pr = pricing_by_id.get(cid) or pricing_by_name.get(nm)
        if pr:
            rv = (unc / 1e6) * pr["in_usd_per_m"] + (cac / 1e6) * pr["cached_usd_per_m"] + (out / 1e6) * pr["out_usd_per_m"]
            m["rev_usd"] += rv
            m["matched"] = True
            matched_rev += rv
        else:
            unmatched_unc += unc
            unmatched_cac += cac
            unmatched_out += out
    est_unmatched_rev = (unmatched_unc / 1e6) * 0.25 + (unmatched_cac / 1e6) * 0.025 + (unmatched_out / 1e6) * 1.00

    # 4. On-chain SN64 weekly emissions vs Chutes revenue ceiling
    census = json.loads(CENSUS_PATH.read_text())
    sn64 = next(s for s in census["all_subnets"] if s["netuid"] == 64)
    sn64_tao_day = float(sn64["alpha_out_tao_equiv_per_day"])
    sn64_7d_tao = sn64_tao_day * 7.0
    sn64_7d_usd = sn64_7d_tao * tao_usd
    sn64_7d_miner_usd = sn64_7d_usd * 0.41

    # Peak-to-latest 5d drop inside last7_dates
    peak_day = max(last7_dates, key=lambda d: by_day_usage[d]["usd_amount"])
    latest_full_day = last7_dates[-1]
    peak_usd = by_day_usage[peak_day]["usd_amount"]
    latest_usd = by_day_usage[latest_full_day]["usd_amount"]
    drop_pct = round((latest_usd - peak_usd) / peak_usd * 100.0, 2) if peak_usd else 0.0

    # 5. Miner scores, stats & latest /audit/download blobs for all 17 scored miners
    mscores = fetch_json("https://api.chutes.ai/miner/scores")
    mstats = fetch_json("https://api.chutes.ai/miner/stats")
    util_list = fetch_json("https://api.chutes.ai/chutes/utilization")
    chute_util = {c["chute_id"]: c for c in util_list}
    audit_index = fetch_json("https://api.chutes.ai/audit/")
    latest_audit = {}
    for e in audit_index:
        hk = e.get("hotkey", "")
        if hk not in latest_audit or e.get("block", 0) > latest_audit[hk].get("block", 0):
            latest_audit[hk] = e

    hour_stats_by_hk = {row["miner_hotkey"]: row for row in (mstats.get("past_hour", {}).get("instance_stats") or [])}
    day_stats_by_hk = {row["miner_hotkey"]: row for row in (mstats.get("past_day", {}).get("instance_stats") or [])}

    miner_rows = []
    prom_failed_top10 = 0
    for rank, (hk, score) in enumerate(sorted(mscores["final_scores"].items(), key=lambda x: -x[1]), 1):
        hs = hour_stats_by_hk.get(hk, {})
        ds = day_stats_by_hk.get(hk, {})
        cs_h = float(hs.get("compute_seconds") or 0.0)
        cu_h = float(hs.get("compute_units") or 0.0)
        mult_h = round(cu_h / cs_h, 2) if cs_h > 0 else 0.0
        est_wk_usd = round(score * sn64_7d_miner_usd, 2)

        audit_meta = latest_audit.get(hk)
        prom_msg = None
        prom_metrics_len = None
        chute_breakdown = []
        dep_count = 0
        if audit_meta:
            try:
                blob = fetch_json(f"https://api.chutes.ai/audit/download?path={urllib.parse.quote(audit_meta['path'])}")
                prom_msg = blob.get("prometheus_message")
                prom_metrics_len = len(blob.get("prometheus_metrics") or [])
                da = blob.get("deployment_audit") or []
                dep_count = len(da)
                c_counts = collections.Counter()
                for drow in da:
                    cid = drow.get("chute_id")
                    cu_info = chute_util.get(cid, {})
                    nm = drow.get("chute_name") or cu_info.get("name") or str(cid)[:12]
                    c_counts[(nm, round((cu_info.get("utilization_1h") or 0.0) * 100.0, 2), int(cu_info.get("total_requests_1h") or 0))] += 1
                for (nm, u1h, r1h), cnt in c_counts.most_common(6):
                    chute_breakdown.append({"chute": nm, "instances": cnt, "util_1h_pct": u1h, "req_1h": r1h})
            except Exception as e:
                prom_msg = f"fetch_error: {e}"
        if rank <= 10 and (not prom_msg or "could not be determined" in prom_msg):
            prom_failed_top10 += 1

        miner_rows.append({
            "rank": rank,
            "hotkey": hk,
            "score_pct": round(score * 100.0, 2),
            "est_weekly_miner_emission_usd": est_wk_usd,
            "past_hour_instances": int(hs.get("total_instances") or 0),
            "past_hour_compute_seconds": round(cs_h, 1),
            "past_hour_compute_units": round(cu_h, 1),
            "compute_units_per_instance_sec": mult_h,
            "past_day_instances": int(ds.get("total_instances") or 0),
            "has_audit_blob": audit_meta is not None,
            "audit_block": audit_meta.get("block") if audit_meta else None,
            "deployment_audit_count": dep_count,
            "prometheus_message": prom_msg,
            "prometheus_metrics_count": prom_metrics_len,
            "top_chutes": chute_breakdown,
        })

    top_models = []
    for nm, v in sorted(m7.items(), key=lambda x: -x[1]["rev_usd"])[:15]:
        top_models.append({
            "model": nm,
            "implied_7d_rev_usd": round(v["rev_usd"], 2),
            "requests_7d": v["req"],
            "input_tokens_b": round(v["in"] / 1e9, 3),
            "cached_share_pct": round(v["cac"] / max(1, v["in"]) * 100.0, 2),
            "output_tokens_b": round(v["out"] / 1e9, 3),
        })

    out = {
        "audit_name": "chutes_revenue_ceiling_and_miner_audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_cost_usd": 0.0,
        "chutes_code_citation": "chutesai/chutes-api/api/invocation/router.py:183-188 ('the amount of revenue we would be receiving if no usage was free')",
        "chutes_api_implied_tao_usd": round(tao_usd, 2),
        "official_usage_ceiling_7d": {
            "dates": last7_dates,
            "total_7d_usd_ceiling": round(last7_usage_usd, 2),
            "avg_daily_usd_ceiling": round(last7_usage_usd / 7.0, 2),
            "total_7d_invocations": last7_usage_inv,
            "peak_day": peak_day,
            "peak_day_usd": round(peak_usd, 2),
            "latest_full_day": latest_full_day,
            "latest_full_day_usd": round(latest_usd, 2),
            "peak_to_latest_change_pct": drop_pct,
            "daily_series": [
                {
                    "date": d,
                    "usd_ceiling": round(by_day_usage[d]["usd_amount"], 2),
                    "invocations": by_day_usage[d]["invocation_count"],
                    "active_chutes": by_day_usage[d]["active_chutes"],
                }
                for d in last7_dates
            ],
        },
        "independent_llm_token_crosscheck_7d": {
            "total_requests_7d": tot_req,
            "avg_requests_per_sec_7d": round(tot_req / (7 * 86400), 2),
            "total_input_tokens_b": round(tot_in / 1e9, 2),
            "total_cached_tokens_b": round(tot_cac / 1e9, 2),
            "cached_share_pct": round(tot_cac / max(1, tot_in) * 100.0, 2),
            "total_output_tokens_b": round(tot_out / 1e9, 2),
            "matched_chutes_7d_usd": round(matched_rev, 2),
            "unmatched_est_7d_usd": round(est_unmatched_rev, 2),
            "combined_crosscheck_7d_usd": round(matched_rev + est_unmatched_rev, 2),
            "top_15_models": top_models,
        },
        "sn64_subsidy_comparison": {
            "sn64_alpha_out_tao_day": round(sn64_tao_day, 2),
            "sn64_7d_total_emissions_tao": round(sn64_7d_tao, 2),
            "sn64_7d_total_emissions_usd": round(sn64_7d_usd, 2),
            "sn64_7d_miner_emissions_usd": round(sn64_7d_miner_usd, 2),
            "total_emissions_to_usage_ceiling_multiple": round(sn64_7d_usd / max(1.0, last7_usage_usd), 2),
            "latest_day_emissions_to_usage_ceiling_multiple": round((sn64_tao_day * tao_usd) / max(1.0, latest_usd), 2),
            "miner_emissions_to_usage_ceiling_multiple": round(sn64_7d_miner_usd / max(1.0, last7_usage_usd), 2),
            "engy_sn53_epoch23_settled_weekly_usd_ref": 50392.0,
        },
        "miner_scoring_and_audit_summary": {
            "scored_miners_count": len(miner_rows),
            "raw_score_fields": list(next(iter(mscores["raw_values"].values())).keys()) if mscores.get("raw_values") else [],
            "miners_with_audit_blob": sum(1 for r in miner_rows if r["has_audit_blob"]),
            "top10_miners_failing_prometheus": prom_failed_top10,
            "max_vs_min_compute_unit_mult_top10": round(
                max(r["compute_units_per_instance_sec"] for r in miner_rows[:10])
                / max(0.01, min(r["compute_units_per_instance_sec"] for r in miner_rows[:10] if r["compute_units_per_instance_sec"] > 0)),
                2,
            ),
        },
        "all_17_scored_miners": miner_rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {OUT_PATH} in {out['elapsed_seconds']}s")
    print(f"7d Usage Ceiling: ${last7_usage_usd:,.2f} (${last7_usage_usd/7:,.2f}/d) | Peak {peak_day} ${peak_usd:,.2f} -> {latest_full_day} ${latest_usd:,.2f} ({drop_pct}%)")
    print(f"SN64 7d Emissions: ${sn64_7d_usd:,.2f} = {out['sn64_subsidy_comparison']['total_emissions_to_usage_ceiling_multiple']}x ceiling (latest day: {out['sn64_subsidy_comparison']['latest_day_emissions_to_usage_ceiling_multiple']}x) | Miners: {out['sn64_subsidy_comparison']['miner_emissions_to_usage_ceiling_multiple']}x")
    print(f"Miners: {len(miner_rows)} scored, {out['miner_scoring_and_audit_summary']['miners_with_audit_blob']} have audit blob, {prom_failed_top10}/10 Top-10 fail Prometheus")


if __name__ == "__main__":
    main()
