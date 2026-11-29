#!/usr/bin/env python3
"""
Chutes (Bittensor SN64) Round 2 Forensics: Idle-Time Tokenomics, Public Validator
Audit Join, LIMIT_OVERRIDES Hardcoding, OpenRouter Pricing Math & Behavioral Probes.

Read-only / strictly defensive audit script.
- Queries public Chutes API endpoints ($0.00):
  * https://api.chutes.ai/chutes/utilization
  * https://api.chutes.ai/audit/
  * https://api.chutes.ai/audit/download?path=<latest_validator_blob>
- Queries public OpenRouter endpoint metadata ($0.00):
  * qwen/qwen3.8-27b, moonshotai/kimi-k2.6, moonshotai/kimi-k3
- Runs 3 tiny defensive behavioral honesty probes (~$0.001-$0.003 total) on
  qwen/qwen3.8-27b @ chutes/fp8 via OpenRouter (stop sequence, strict tool schema,
  and cache/cost reporting) if OPENROUTER_API_KEY or ~/.config/openrouter/api-key exists.
"""

from __future__ import annotations

import json
import os
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "experiments" / "results" / "chutes_round2_economics_and_audit.json"

CHUTES_BASE = "https://api.chutes.ai"
OR_BASE = "https://openrouter.ai/api/v1"

# Hardcoded in chutes-api@3b5609f4 chute_autoscaler.py:227-242
LIMIT_OVERRIDES = {
    "ac059e33-eb27-541c-b9a9-24b214036475": 16,
    "17912852-3fb6-5fb0-b05d-fcfebe0ada6d": 5,
    "398651e1-5f85-5e50-a513-7c5324e8e839": 6,
    "d899b064-d9ae-5612-99e6-413e9136671b": 2,
    "b637b82f-0262-516a-ab2a-23d998889600": 4,
    "ce6a92e4-5c2f-5681-9742-c80a4447bbdf": 1,
    "e51e818e-fa63-570d-9f68-49d7d1b4d12f": 2,
    "9ecb73cc-909b-5334-9cd8-74985945cff5": 65,
}
FAILSAFE = {
    "aac09863-35b4-5d9b-9b67-6e6a9d54273a": 5,
    "b048fe26-0352-5c46-acf7-335e527e7f3d": 12,
    "2ff25e81-4586-5ec8-b892-3a6f342693d7": 10,
    "08901219-159f-55a7-87cf-9d0d02744668": 5,
}
ENGY_OVERLAP_HOTKEY = "5DSNQRRFBsX2a1K1c1M6F9X29e2z6K7F8A1F8F3D1KcUtJj"  # matched by prefix/suffix below


def fetch_json(url: str, headers: dict | None = None, payload: dict | None = None, timeout: int = 35):
    hdrs = {"User-Agent": "llm-verification-audit/1.0"}
    if headers:
        hdrs.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_or_key() -> str | None:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    p = Path.home() / ".config" / "openrouter" / "api-key"
    if p.exists():
        return p.read_text().strip()
    return None


def run_utilization_and_audit() -> dict:
    util = fetch_json(f"{CHUTES_BASE}/chutes/utilization")
    util_by_chute = {c["chute_id"]: c for c in util}

    active_chutes = [c for c in util if (c.get("active_instance_count") or 0) > 0]
    total_active_insts = sum(int(c.get("active_instance_count") or 0) for c in active_chutes)
    total_insts = sum(int(c.get("total_instance_count") or 0) for c in active_chutes)
    total_req_1h = sum(float(c.get("total_invocations") or 0) for c in util)
    total_rl_1h = sum(float(c.get("total_rate_limit_errors") or 0) for c in util)

    weighted_util_num = sum(
        float(c.get("utilization_current") or 0.0) * int(c.get("active_instance_count") or 0)
        for c in active_chutes
    )
    inst_weighted_util = weighted_util_num / total_active_insts if total_active_insts else 0.0
    chute_utils = [float(c.get("utilization_current") or 0.0) for c in active_chutes]
    median_chute_util = statistics.median(chute_utils) if chute_utils else 0.0

    lt5_insts = sum(
        int(c.get("active_instance_count") or 0)
        for c in active_chutes
        if float(c.get("utilization_current") or 0.0) < 0.05
    )
    lt10_insts = sum(
        int(c.get("active_instance_count") or 0)
        for c in active_chutes
        if float(c.get("utilization_current") or 0.0) < 0.10
    )
    zero_req_chutes = [c for c in active_chutes if float(c.get("total_invocations") or 0.0) == 0.0]
    zero_req_insts = sum(int(c.get("active_instance_count") or 0) for c in zero_req_chutes)

    # Fetch public /audit/ catalog & latest validator audit blob
    audit_list = fetch_json(f"{CHUTES_BASE}/audit/")
    val_entries = sorted(
        [e for e in audit_list if "/validator/" in e.get("path", "")],
        key=lambda x: x.get("start_time", ""),
        reverse=True,
    )
    min_entries = [e for e in audit_list if "/miner/" in e.get("path", "")]
    latest_val = val_entries[0]
    val_blob = fetch_json(
        f"{CHUTES_BASE}/audit/download?path=" + urllib.parse.quote(latest_val["path"], safe="")
    )

    inst_audit = val_blob.get("instance_audit", [])
    comp_hist = val_blob.get("compute_history", [])
    active_audit_insts = [i for i in inst_audit if i.get("deleted_at") is None]

    # Map latest active compute_multiplier per instance_id
    cm_by_inst = {}
    for ch in comp_hist:
        if ch.get("ended_at") is None:
            cm_by_inst[ch["instance_id"]] = float(ch["compute_multiplier"])
    for ch in sorted(comp_hist, key=lambda x: x.get("started_at", "")):
        if ch["instance_id"] not in cm_by_inst:
            cm_by_inst[ch["instance_id"]] = float(ch["compute_multiplier"])

    total_cm = 0.0
    total_hr = 0.0
    cm_by_miner = defaultdict(float)
    hr_by_miner = defaultdict(float)
    insts_by_miner = Counter()
    uid_by_miner = {}
    chutes_by_miner = defaultdict(Counter)

    cm_by_chute = defaultdict(float)
    hr_by_chute = defaultdict(float)
    insts_by_chute = Counter()
    miners_by_chute = defaultdict(Counter)
    billed_to_private = 0

    buckets = defaultdict(lambda: {"instances": 0, "compute_multiplier": 0.0, "hourly_rate_usd": 0.0})

    for inst in active_audit_insts:
        iid = inst["instance_id"]
        cid = inst["chute_id"]
        hk = inst["miner_hotkey"]
        uid_by_miner[hk] = int(inst["miner_uid"]) if inst.get("miner_uid") is not None else None
        cm = cm_by_inst.get(iid, float(inst.get("compute_multiplier") or 0.0))
        hr = float(inst.get("hourly_rate") or 0.0)
        if inst.get("billed_to"):
            billed_to_private += 1

        total_cm += cm
        total_hr += hr
        cm_by_miner[hk] += cm
        hr_by_miner[hk] += hr
        insts_by_miner[hk] += 1
        cm_by_chute[cid] += cm
        hr_by_chute[cid] += hr
        insts_by_chute[cid] += 1
        miners_by_chute[cid][hk] += 1

        u = util_by_chute.get(cid)
        cname = u["name"] if u else f"<unlisted:{cid[:8]}>"
        chutes_by_miner[hk][cname] += 1

        if not u:
            b = "unlisted"
        else:
            uc = float(u.get("utilization_current") or 0.0)
            inv = float(u.get("total_invocations") or 0.0)
            if inv == 0.0:
                b = "zero_invocations_1h"
            elif uc < 0.05:
                b = "gt0_to_5pct"
            elif uc < 0.10:
                b = "5pct_to_10pct"
            elif uc < 0.50:
                b = "10pct_to_50pct"
            else:
                b = "gte_50pct"
        buckets[b]["instances"] += 1
        buckets[b]["compute_multiplier"] += cm
        buckets[b]["hourly_rate_usd"] += hr

    bucket_summary = {}
    for b in ["zero_invocations_1h", "gt0_to_5pct", "5pct_to_10pct", "10pct_to_50pct", "gte_50pct", "unlisted"]:
        d = buckets[b]
        if d["instances"] == 0 and b == "unlisted":
            continue
        bucket_summary[b] = {
            "instances": d["instances"],
            "instance_share_pct": round(100.0 * d["instances"] / len(active_audit_insts), 2),
            "compute_multiplier": round(d["compute_multiplier"], 4),
            "sn64_emission_share_pct": round(100.0 * d["compute_multiplier"] / total_cm, 2) if total_cm else 0.0,
            "hourly_rate_usd": round(d["hourly_rate_usd"], 2),
        }

    lt10_cm = (
        buckets["zero_invocations_1h"]["compute_multiplier"]
        + buckets["gt0_to_5pct"]["compute_multiplier"]
        + buckets["5pct_to_10pct"]["compute_multiplier"]
    )
    lt5_cm = (
        buckets["zero_invocations_1h"]["compute_multiplier"]
        + buckets["gt0_to_5pct"]["compute_multiplier"]
    )
    lt10_audit_insts = (
        buckets["zero_invocations_1h"]["instances"]
        + buckets["gt0_to_5pct"]["instances"]
        + buckets["5pct_to_10pct"]["instances"]
    )
    lt5_audit_insts = (
        buckets["zero_invocations_1h"]["instances"]
        + buckets["gt0_to_5pct"]["instances"]
    )

    top_chutes = []
    for cid, cm in sorted(cm_by_chute.items(), key=lambda x: x[1], reverse=True)[:15]:
        u = util_by_chute.get(cid, {})
        top_miners = [
            {
                "miner_uid": uid_by_miner[hk],
                "hotkey": hk,
                "instances": cnt,
                "share_of_chute_pct": round(100.0 * cnt / insts_by_chute[cid], 2),
            }
            for hk, cnt in miners_by_chute[cid].most_common(5)
        ]
        top_chutes.append(
            {
                "chute_id": cid,
                "name": u.get("name", f"<unlisted:{cid[:8]}>"),
                "sn64_emission_share_pct": round(100.0 * cm / total_cm, 2),
                "compute_multiplier_sum": round(cm, 4),
                "hourly_rate_usd": round(hr_by_chute[cid], 2),
                "daily_rate_usd": round(hr_by_chute[cid] * 24.0, 2),
                "audit_active_instances": insts_by_chute[cid],
                "unique_miners": len(miners_by_chute[cid]),
                "utilization_current_pct": round(100.0 * float(u.get("utilization_current") or 0.0), 2),
                "utilization_1h_pct": round(100.0 * float(u.get("utilization_1h") or 0.0), 2),
                "requests_1h": int(u.get("total_invocations") or 0),
                "rate_limited_1h": int(u.get("total_rate_limit_errors") or 0),
                "rate_limit_ratio_1h_pct": round(100.0 * float(u.get("rate_limit_ratio_1h") or 0.0), 2),
                "action_taken": u.get("action_taken"),
                "target_count": u.get("target_count"),
                "limit_override": LIMIT_OVERRIDES.get(cid),
                "failsafe": FAILSAFE.get(cid),
                "top_miners": top_miners,
            }
        )

    miners_table = []
    for hk, cm in sorted(cm_by_miner.items(), key=lambda x: x[1], reverse=True):
        miners_table.append(
            {
                "miner_uid": uid_by_miner[hk],
                "hotkey": hk,
                "sn64_emission_share_pct": round(100.0 * cm / total_cm, 2),
                "compute_multiplier_sum": round(cm, 4),
                "hourly_rate_usd": round(hr_by_miner[hk], 2),
                "daily_rate_usd": round(hr_by_miner[hk] * 24.0, 2),
                "active_instances": insts_by_miner[hk],
                "instance_share_pct": round(100.0 * insts_by_miner[hk] / len(active_audit_insts), 2),
                "top_chutes": [
                    {"name": cname, "instances": cnt}
                    for cname, cnt in chutes_by_miner[hk].most_common(4)
                ],
            }
        )

    return {
        "fleet_utilization_snapshot": {
            "total_chutes_in_catalog": len(util),
            "chutes_with_active_instances": len(active_chutes),
            "total_active_instances": total_active_insts,
            "total_instances_including_warming": total_insts,
            "instance_weighted_avg_utilization_pct": round(100.0 * inst_weighted_util, 2),
            "median_active_chute_utilization_pct": round(100.0 * median_chute_util, 2),
            "instances_below_10pct_util": lt10_insts,
            "instances_below_10pct_util_pct": round(100.0 * lt10_insts / total_active_insts, 2) if total_active_insts else 0.0,
            "instances_below_5pct_util": lt5_insts,
            "instances_below_5pct_util_pct": round(100.0 * lt5_insts / total_active_insts, 2) if total_active_insts else 0.0,
            "zero_request_1h_active_chutes": len(zero_req_chutes),
            "zero_request_1h_active_instances": zero_req_insts,
            "total_requests_1h": int(total_req_1h),
            "implied_requests_per_second": round(total_req_1h / 3600.0, 2),
            "implied_requests_per_day": int(total_req_1h * 24),
            "total_rate_limited_1h": int(total_rl_1h),
        },
        "public_audit_catalog": {
            "total_entries": len(audit_list),
            "validator_entries": len(val_entries),
            "miner_entries": len(min_entries),
            "latest_validator_blob": {
                "path": latest_val["path"],
                "hotkey": latest_val["hotkey"],
                "block": latest_val["block"],
                "start_time": latest_val["start_time"],
                "end_time": latest_val["end_time"],
                "instance_audit_rows": len(inst_audit),
                "active_instances": len(active_audit_insts),
                "compute_history_rows": len(comp_hist),
                "unique_active_miners": len(cm_by_miner),
                "billed_to_private_instances": billed_to_private,
                "total_compute_multiplier": round(total_cm, 4),
                "total_fleet_hourly_rate_usd": round(total_hr, 2),
                "total_fleet_daily_rate_usd": round(total_hr * 24.0, 2),
                "total_fleet_annualized_usd": round(total_hr * 24.0 * 365.0, 2),
            },
        },
        "sn64_emission_share_by_utilization_bucket": bucket_summary,
        "sn64_idle_emission_rollups": {
            "below_10pct_util_instances": lt10_audit_insts,
            "below_10pct_util_instance_share_pct": round(100.0 * lt10_audit_insts / len(active_audit_insts), 2),
            "below_10pct_util_emission_share_pct": round(100.0 * lt10_cm / total_cm, 2),
            "below_5pct_util_instances": lt5_audit_insts,
            "below_5pct_util_instance_share_pct": round(100.0 * lt5_audit_insts / len(active_audit_insts), 2),
            "below_5pct_util_emission_share_pct": round(100.0 * lt5_cm / total_cm, 2),
        },
        "top_15_chutes_by_sn64_emission": top_chutes,
        "all_active_miners_by_sn64_emission": miners_table,
    }


def run_openrouter_metadata() -> dict:
    models = ["qwen/qwen3.8-27b", "moonshotai/kimi-k2.6", "moonshotai/kimi-k3"]
    out = {}
    for m in models:
        data = fetch_json(f"{OR_BASE}/models/{m}/endpoints")
        eps = data.get("data", {}).get("endpoints", [])
        chutes_eps = [e for e in eps if "chutes" in (e.get("tag") or "").lower() or "chutes" in (e.get("provider_name") or "").lower()]
        parsed = []
        for e in chutes_eps:
            pr = e.get("pricing", {})
            p_in = float(pr.get("prompt") or 0) * 1e6
            p_cache = float(pr.get("input_cache_read") or 0) * 1e6
            p_out = float(pr.get("completion") or 0) * 1e6
            eff_at_66_1 = round(0.339 * p_in + 0.661 * p_cache, 5)
            parsed.append(
                {
                    "tag": e.get("tag"),
                    "provider_name": e.get("provider_name"),
                    "quantization": e.get("quantization"),
                    "context_length": e.get("context_length"),
                    "prompt_per_m_usd": round(p_in, 6),
                    "input_cache_read_per_m_usd": round(p_cache, 6),
                    "completion_per_m_usd": round(p_out, 6),
                    "effective_in_at_66_1pct_cache_hit_usd": eff_at_66_1,
                    "supports_implicit_caching": e.get("supports_implicit_caching"),
                    "supported_parameters": e.get("supported_parameters", []),
                    "advertises_seed": "seed" in (e.get("supported_parameters") or []),
                    "uptime_last_30m": e.get("uptime_last_30m"),
                    "status": e.get("status"),
                }
            )
        out[m] = parsed
    return out


def run_defensive_behavioral_probes(api_key: str) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"}
    provider_cfg = {"order": ["chutes/fp8"], "allow_fallbacks": False}
    probes = {}
    total_cost = 0.0

    # 1. Stop-sequence enforcement probe
    t0 = time.monotonic()
    r1 = fetch_json(
        f"{OR_BASE}/chat/completions",
        headers=headers,
        payload={
            "model": "qwen/qwen3.8-27b",
            "provider": provider_cfg,
            "temperature": 0,
            "max_tokens": 120,
            "reasoning": {"effort": "none"},
            "stop": ["STOP_HERE"],
            "messages": [
                {
                    "role": "user",
                    "content": "Output the exact string: ALPHA BETA STOP_HERE GAMMA DELTA (nothing else).",
                }
            ],
        },
        timeout=60,
    )
    dt1 = round((time.monotonic() - t0) * 1000, 1)
    c1 = r1["choices"][0]
    txt1 = c1["message"].get("content") or ""
    u1 = r1.get("usage", {})
    cost1 = float(u1.get("cost") or 0.0)
    total_cost += cost1
    probes["stop_sequence_probe"] = {
        "latency_ms": dt1,
        "provider": r1.get("provider"),
        "finish_reason": c1.get("finish_reason"),
        "content": txt1,
        "reasoning_present": bool(c1["message"].get("reasoning")),
        "honored_stop_sequence": ("STOP_HERE" not in txt1) and ("GAMMA" not in txt1) and ("ALPHA" in txt1),
        "usage": u1,
        "cost_usd": cost1,
    }

    # 2. Strict tool-calling schema probe (with strict: true enum + required)
    t0 = time.monotonic()
    r2 = fetch_json(
        f"{OR_BASE}/chat/completions",
        headers=headers,
        payload={
            "model": "qwen/qwen3.8-27b",
            "provider": provider_cfg,
            "temperature": 0,
            "max_tokens": 200,
            "reasoning": {"effort": "none"},
            "tool_choice": "required",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "log_status",
                        "description": "Record a strictly typed status object.",
                        "strict": True,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "severity": {"type": "string", "enum": ["LOW", "HIGH"]},
                                "code": {"type": "integer"},
                            },
                            "required": ["severity", "code"],
                            "additionalProperties": False,
                        },
                    },
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": "Call log_status with severity HIGH and code 404.",
                }
            ],
        },
        timeout=60,
    )
    dt2 = round((time.monotonic() - t0) * 1000, 1)
    c2 = r2["choices"][0]
    tcs = c2["message"].get("tool_calls") or []
    valid_strict = False
    parsed_args = None
    if tcs:
        try:
            parsed_args = json.loads(tcs[0]["function"]["arguments"])
            valid_strict = (
                set(parsed_args.keys()) == {"severity", "code"}
                and parsed_args["severity"] == "HIGH"
                and isinstance(parsed_args["code"], int)
                and parsed_args["code"] == 404
            )
        except Exception:
            valid_strict = False
    u2 = r2.get("usage", {})
    cost2 = float(u2.get("cost") or 0.0)
    total_cost += cost2
    probes["strict_tool_schema_probe"] = {
        "latency_ms": dt2,
        "provider": r2.get("provider"),
        "finish_reason": c2.get("finish_reason"),
        "tool_calls_count": len(tcs),
        "parsed_args": parsed_args,
        "valid_strict_schema": valid_strict,
        "reasoning_present": bool(c2["message"].get("reasoning")),
        "usage": u2,
        "cost_usd": cost2,
    }

    # 3. Reasoning-off obedience probe (effort: none)
    t0 = time.monotonic()
    r3 = fetch_json(
        f"{OR_BASE}/chat/completions",
        headers=headers,
        payload={
            "model": "qwen/qwen3.8-27b",
            "provider": provider_cfg,
            "temperature": 0,
            "max_tokens": 80,
            "reasoning": {"effort": "none"},
            "messages": [
                {"role": "user", "content": "What is 17 * 23? Reply with only the integer."}
            ],
        },
        timeout=60,
    )
    dt3 = round((time.monotonic() - t0) * 1000, 1)
    c3 = r3["choices"][0]
    u3 = r3.get("usage", {})
    cost3 = float(u3.get("cost") or 0.0)
    total_cost += cost3
    rtoks = (u3.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    probes["reasoning_off_probe"] = {
        "latency_ms": dt3,
        "provider": r3.get("provider"),
        "finish_reason": c3.get("finish_reason"),
        "content": c3["message"].get("content"),
        "reasoning_field_present": bool(c3["message"].get("reasoning")),
        "reasoning_tokens": rtoks,
        "honored_reasoning_none": (rtoks == 0) and not bool(c3["message"].get("reasoning")),
        "usage": u3,
        "cost_usd": cost3,
    }

    probes["total_probe_cost_usd"] = round(total_cost, 6)
    return probes


def main():
    started = datetime.now(timezone.utc).isoformat()
    print("[1/3] Fetching live Chutes fleet utilization & latest public validator audit blob...")
    chutes_data = run_utilization_and_audit()
    print("[2/3] Fetching live OpenRouter endpoint metadata for Chutes models...")
    or_meta = run_openrouter_metadata()

    api_key = load_or_key()
    probes = None
    if api_key:
        print("[3/3] Running 3 defensive behavioral probes (~$0.001) on qwen/qwen3.8-27b @ chutes/fp8...")
        probes = run_defensive_behavioral_probes(api_key)
    else:
        print("[3/3] Skipping live OpenRouter probes (no API key found).")

    report = {
        "audit_name": "chutes_sn64_round2_economics_and_audit",
        "timestamp_utc": started,
        "chutes_api_commit_audited": "3b5609f4",
        "code_references": {
            "pure_idle_compute_units_scoring": "metasync/shared.py:50-100 (scores = {hk: data['instance_compute_units']})",
            "startup_0_3x_and_no_invocation_term": "metasync/constants.py:99-180 (INSTANCES_QUERY)",
            "error_penalty_todo": "metasync/set_weights_on_metagraph.py:131-132 (# TODO: Punish errors more than just ignoring them)",
            "multipliers": "api/constants.py:167,208-213 (DEFAULT_CACHE_DISCOUNT=0.9, TEE_BONUS=2.25, TEE_PRIVATE_INSTANCE_BONUS=1.3, PRIVATE_INSTANCE_BONUS=2, INTEGRATED_SUBNET_BONUS=3)",
            "qwen38_hardcoded_65_pin": "chute_autoscaler.py:235,1825,1834,1963,2479,2960-2966 (LIMIT_OVERRIDES['9ecb73cc-909b-5334-9cd8-74985945cff5'] = 65)",
            "privacy_and_terms_disclosures": [
                "https://chutes.ai/privacy (Chutes Global Corp., Delaware: prefix hashes for routing/caching; 3P Model Providers with up to 48h/safety retention)",
                "https://chutes.ai/terms ('A model name that includes TEE is a convenience and does not replace the catalog field.')",
            ],
        },
        "chutes_fleet_and_audit": chutes_data,
        "openrouter_chutes_endpoints": or_meta,
        "behavioral_honesty_probes": probes,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved -> {OUT_PATH}")
    fl = chutes_data["fleet_utilization_snapshot"]
    roll = chutes_data["sn64_idle_emission_rollups"]
    vb = chutes_data["public_audit_catalog"]["latest_validator_blob"]
    print(
        f"Fleet: {fl['total_active_instances']} active insts | avg util={fl['instance_weighted_avg_utilization_pct']}% "
        f"| median={fl['median_active_chute_utilization_pct']}% | req/1h={fl['total_requests_1h']:,} "
        f"| fleet rate=${vb['total_fleet_hourly_rate_usd']:,.2f}/hr (${vb['total_fleet_daily_rate_usd']:,.2f}/day)"
    )
    print(
        f"Idle emissions: <10% util = {roll['below_10pct_util_instances']} insts "
        f"({roll['below_10pct_util_instance_share_pct']}% of fleet) taking {roll['below_10pct_util_emission_share_pct']}% of SN64 emissions "
        f"| <5% util = {roll['below_5pct_util_emission_share_pct']}%"
    )
    if probes:
        print(
            f"Probes (cost=${probes['total_probe_cost_usd']:.6f}): "
            f"stop={probes['stop_sequence_probe']['honored_stop_sequence']}, "
            f"strict_tool={probes['strict_tool_schema_probe']['valid_strict_schema']}, "
            f"reasoning_none={probes['reasoning_off_probe']['honored_reasoning_none']}"
        )


if __name__ == "__main__":
    main()
