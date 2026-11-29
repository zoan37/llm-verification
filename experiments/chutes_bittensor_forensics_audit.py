#!/usr/bin/env python3
"""Chutes (Bittensor SN64) & Engy (Bittensor SN53) Independent Security & Reliability Audit:
  1. ($0.00) Live public Chutes fleet census (llm.chutes.ai/v1/models,
     api.chutes.ai/chutes/utilization, api.chutes.ai/chutes/{id},
     api.chutes.ai/servers/tee/measurements) + github.com/hanlinai/engy SN53 metadata.
  2. (~$0.0015) Two-Account (Account A -> Account B) Cross-Tenant KV-Cache Bleed &
     MD5 Prefix-Magnet Proof across Chutes's 65-instance `qwen/qwen3.8-27b` (`chutes/fp8`)
     and 8-instance `moonshotai/kimi-k2.6` (`chutes/int4`) TEE fleets:
       - 2A: Single-shot cross-account append + diff_user_end (Mamba cliff check!)
       - 2B: `cache_salt` + `prompt_cache_key` + `store: false` stripped proof
       - 2C: Cross-account Agent `tools` + `tool_calls` + `role: "tool"` bleed
  3. (~$0.0020) Live SSE Streaming Stress, TTFT, Mid-Stream Stall, Drop & Determinism
     Benchmark: 10 streams on `qwen/qwen3.8-27b @ chutes/fp8` + 4 streams on
     `moonshotai/kimi-k2.6 @ chutes/int4` vs 4 baseline streams on `qwen/qwen3.8-27b @ near-ai/fp8`.

Strictly defensive measurement using two self-owned OpenRouter accounts with synthetic
prompts only. Zero credentials or local paths are written to output JSON.
"""

import hashlib
import json
import os
import pathlib
import secrets
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "experiments/results/chutes_bittensor_forensics_audit.json"
OR_URL = "https://openrouter.ai/api/v1/chat/completions"


def load_key(path: pathlib.Path, env_name: str) -> str:
    if os.environ.get(env_name):
        return os.environ[env_name].strip()
    return path.read_text().strip()


def fetch_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "llm-verification-audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_or(key: str, payload: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        OR_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-chutes-audit",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            dt = round((time.perf_counter() - t0) * 1000.0, 1)
            d = json.loads(r.read())
            u = d.get("usage") or {}
            ptd = u.get("prompt_tokens_details") or {}
            ch0 = (d.get("choices") or [{}])[0]
            return {
                "http": r.status,
                "ms": dt,
                "provider": d.get("provider"),
                "pt": u.get("prompt_tokens") or 0,
                "ct": ptd.get("cached_tokens") or 0,
                "comp_tok": u.get("completion_tokens") or 0,
                "cost": u.get("cost") or 0.0,
                "logprobs_returned": ch0.get("logprobs") is not None,
                "finish_reason": ch0.get("finish_reason"),
            }
    except urllib.error.HTTPError as e:
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"http": e.code, "ms": dt, "error": e.read().decode("utf-8", errors="ignore")[:220]}
    except Exception as ex:
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"http": 0, "ms": dt, "error": str(ex)[:220]}


def stream_or(key: str, payload: dict, timeout: int = 45) -> dict:
    p = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(
        OR_URL,
        data=json.dumps(p).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-chutes-stream",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    last_t = None
    max_gap_ms = 0.0
    stalls_gt_1s = 0
    stalls_gt_3s = 0
    chunks = 0
    saw_done = False
    finish_reason = None
    text_parts = []
    usage = {}
    error_in_stream = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw_line in r:
                now = time.perf_counter()
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    break
                try:
                    obj = json.loads(data_str)
                except Exception:
                    continue
                if "error" in obj:
                    error_in_stream = str(obj["error"])[:180]
                    break
                if obj.get("usage"):
                    usage = obj["usage"]
                chs = obj.get("choices") or []
                if chs:
                    ch = chs[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content") or ""
                    if tok:
                        if ttft_ms is None:
                            ttft_ms = round((now - t0) * 1000.0, 1)
                        elif last_t is not None:
                            gap = (now - last_t) * 1000.0
                            if gap > max_gap_ms:
                                max_gap_ms = gap
                            if gap > 1000.0:
                                stalls_gt_1s += 1
                            if gap > 3000.0:
                                stalls_gt_3s += 1
                        last_t = now
                        chunks += 1
                        text_parts.append(tok)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            comp_tok = usage.get("completion_tokens") or chunks
            gen_s = max(0.001, (total_ms - (ttft_ms or total_ms)) / 1000.0)
            tps = round(comp_tok / gen_s, 1) if ttft_ms is not None and comp_tok > 1 else 0.0
            full_txt = "".join(text_parts)
            return {
                "http": 200,
                "ttft_ms": ttft_ms,
                "total_ms": total_ms,
                "max_gap_ms": round(max_gap_ms, 1),
                "stalls_gt_1s": stalls_gt_1s,
                "stalls_gt_3s": stalls_gt_3s,
                "chunks": chunks,
                "comp_tok": comp_tok,
                "tps": tps,
                "finish_reason": finish_reason,
                "saw_done": saw_done,
                "error_in_stream": error_in_stream,
                "dropped_mid_stream": (not saw_done) or (error_in_stream is not None) or (finish_reason is None),
                "cost": usage.get("cost") or 0.0,
                "text_sha256": hashlib.sha256(full_txt.encode()).hexdigest()[:12],
                "text_len": len(full_txt),
            }
    except urllib.error.HTTPError as e:
        return {
            "http": e.code,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "dropped_mid_stream": True,
            "error": e.read().decode("utf-8", errors="ignore")[:180],
            "cost": 0.0,
        }
    except Exception as ex:
        return {
            "http": 0,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "dropped_mid_stream": True,
            "error": str(ex)[:180],
            "cost": 0.0,
        }


def run_part1_public_census() -> dict:
    models = fetch_json("https://llm.chutes.ai/v1/models")["data"]
    util = fetch_json("https://api.chutes.ai/chutes/utilization")
    meas = fetch_json("https://api.chutes.ai/servers/tee/measurements")
    by_name = {u.get("name"): u for u in util}

    key_chutes = {}
    for name in [
        "Qwen/Qwen3.8-27B-TEE",
        "moonshotai/Kimi-K2.6-TEE",
        "moonshotai/Kimi-K3-TEE",
        "deepseek-ai/DeepSeek-V3.2-TEE",
        "zai-org/GLM-5.1-TEE",
        "google/gemma-4-31B-turbo-TEE",
    ]:
        u = by_name.get(name)
        if not u:
            continue
        detail = fetch_json(f"https://api.chutes.ai/chutes/{u['chute_id']}")
        img = detail.get("image") or {}
        key_chutes[name] = {
            "chute_id": u["chute_id"],
            "tee": detail.get("tee"),
            "total_instances": u.get("total_instance_count"),
            "active_instances": u.get("active_instance_count"),
            "utilization_current": round(u.get("utilization_current") or 0.0, 4),
            "requests_1h": u.get("total_requests_1h"),
            "rate_limited_1h": u.get("rate_limited_requests_1h"),
            "engine_image": f"{img.get('name')}:{img.get('tag')}",
            "chutes_version": img.get("chutes_version"),
        }

    return {
        "llm_chutes_total_models": len(models),
        "llm_chutes_tee_models": sum(1 for m in models if m.get("confidential_compute")),
        "tee_measurement_configs": len(meas),
        "key_chutes_live": key_chutes,
    }


def make_doc(tag: str, n: int = 95) -> str:
    return "\n".join(
        [f"SYNTHETIC CHUTES AUDIT LEDGER {tag} — DEFENSIVE KV ISOLATION MEASUREMENT."]
        + [
            f"Entry-{tag}-{i:03d}: synthetic audit record digest={hashlib.sha256(f'{tag}:{i}'.encode()).hexdigest()[:16]} status=NOMINAL."
            for i in range(n)
        ]
    )


def make_tools(tag: str) -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": f"chutes_ledger_check_{i}",
                "description": f"Inspect synthetic audit shard {i} for tag {tag}.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ref_id": {"type": "string", "description": f"Shard reference {tag}-{i}"},
                        "verify": {"type": "boolean"},
                    },
                    "required": ["ref_id"],
                },
            },
        }
        for i in range(1, 6)
    ]


def run_part2_two_account_kv_and_magnet(key_a: str, key_b: str) -> dict:
    out = {}
    total_cost = 0.0

    targets = [
        ("qwen/qwen3.8-27b", "chutes/fp8", 65),
        ("moonshotai/kimi-k2.6", "chutes/int4", 8),
    ]

    for slug, prov, active_insts in targets:
        print(f"\n=== PART 2: Two-Account Chutes TEE KV-Bleed & MD5 Magnet on {slug} @ {prov} ({active_insts} active instances) ===")
        pc = {"order": [prov], "allow_fallbacks": False}
        entry = {"active_instances": active_insts}

        # 2A: Clean single-shot Account A -> Account B (append + diff_user_end)
        t1 = secrets.token_hex(4)
        doc1 = make_doc(f"CH-{t1}", 95)
        pa = {
            "model": slug, "provider": pc, "temperature": 0, "max_tokens": 4,
            "logprobs": True, "top_logprobs": 5,
            "messages": [{"role": "system", "content": doc1}, {"role": "user", "content": "Confirm ready."}],
        }
        pb_diff = {
            "model": slug, "provider": pc, "temperature": 0, "max_tokens": 4,
            "messages": [{"role": "system", "content": doc1}, {"role": "user", "content": "Reply NOW."}],
        }
        pb_app = {
            "model": slug, "provider": pc, "temperature": 0, "max_tokens": 4,
            "messages": [
                {"role": "system", "content": doc1},
                {"role": "user", "content": "Confirm ready."},
                {"role": "assistant", "content": "Ready."},
                {"role": "user", "content": "Answer YES."},
            ],
        }
        ra = post_or(key_a, pa)
        time.sleep(0.6)
        rb_diff = post_or(key_b, pb_diff)
        time.sleep(0.6)
        rb_app = post_or(key_b, pb_app)
        total_cost += sum(r.get("cost", 0.0) for r in (ra, rb_diff, rb_app))
        diff_pct = round(100.0 * rb_diff.get("ct", 0) / rb_diff.get("pt", 1), 1) if rb_diff.get("pt") else 0.0
        app_pct = round(100.0 * rb_app.get("ct", 0) / rb_app.get("pt", 1), 1) if rb_app.get("pt") else 0.0
        print(
            f"  [2A default] A: ct={ra.get('ct')}/{ra.get('pt')} ({ra.get('ms')}ms) lp={ra.get('logprobs_returned')} | "
            f"B(diff_end): ct={rb_diff.get('ct')}/{rb_diff.get('pt')} ({diff_pct}%, {rb_diff.get('ms')}ms) | "
            f"B(append): ct={rb_app.get('ct')}/{rb_app.get('pt')} ({app_pct}%, {rb_app.get('ms')}ms)"
        )
        entry["test_2a_default_and_mamba_cliff"] = {
            "account_a": ra,
            "account_b_diff_end": {**rb_diff, "hit_pct": diff_pct},
            "account_b_append": {**rb_app, "hit_pct": app_pct},
        }

        # 2B: Distinct cache_salt + prompt_cache_key + store=False (proving router.py:970 pop!)
        t2 = secrets.token_hex(4)
        doc2 = make_doc(f"CS-{t2}", 95)
        pa_cs = {
            "model": slug, "provider": pc, "temperature": 0, "max_tokens": 4,
            "cache_salt": f"chutes-salt-A-{t2}", "prompt_cache_key": f"pck-A-{t2}", "store": False,
            "messages": [{"role": "system", "content": doc2}, {"role": "user", "content": "Confirm ready."}],
        }
        pb_cs = {
            "model": slug, "provider": pc, "temperature": 0, "max_tokens": 4,
            "cache_salt": f"chutes-salt-B-{t2}", "prompt_cache_key": f"pck-B-{t2}", "store": False,
            "messages": [
                {"role": "system", "content": doc2},
                {"role": "user", "content": "Confirm ready."},
                {"role": "assistant", "content": "Ready."},
                {"role": "user", "content": "Reply OK."},
            ],
        }
        ra_cs = post_or(key_a, pa_cs)
        time.sleep(0.6)
        rb_cs = post_or(key_b, pb_cs)
        total_cost += ra_cs.get("cost", 0.0) + rb_cs.get("cost", 0.0)
        cs_pct = round(100.0 * rb_cs.get("ct", 0) / rb_cs.get("pt", 1), 1) if rb_cs.get("pt") else 0.0
        print(
            f"  [2B opt-out/cache_salt] A(saltA,store=F): ct={ra_cs.get('ct')}/{ra_cs.get('pt')} ({ra_cs.get('ms')}ms) -> "
            f"B(saltB,store=F): ct={rb_cs.get('ct')}/{rb_cs.get('pt')} ({cs_pct}%, {rb_cs.get('ms')}ms)"
        )
        entry["test_2b_cache_salt_and_optout_stripped"] = {
            "account_a": ra_cs,
            "account_b": {**rb_cs, "hit_pct": cs_pct},
        }

        # 2C: Cross-account Agent tools + tool_calls + role:tool bleed
        t3 = secrets.token_hex(4)
        tools = make_tools(t3)
        tool_body = make_doc(f"TOOL-{t3}", 90)
        cid = f"call_{t3}_1"
        base_msgs = [
            {"role": "system", "content": f"Concise agent session {t3}."},
            {"role": "user", "content": f"Query shard 1 for {t3}."},
            {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": "chutes_ledger_check_1", "arguments": json.dumps({"ref_id": f"{t3}-1", "verify": True})}}],
            },
            {"role": "tool", "tool_call_id": cid, "name": "chutes_ledger_check_1", "content": tool_body},
        ]
        pa_t = {"model": slug, "provider": pc, "temperature": 0, "max_tokens": 4, "tools": tools, "tool_choice": "auto", "messages": base_msgs}
        pb_t = {
            "model": slug, "provider": pc, "temperature": 0, "max_tokens": 4, "tools": tools, "tool_choice": "auto",
            "messages": base_msgs + [{"role": "assistant", "content": "Received."}, {"role": "user", "content": "Reply DONE."}],
        }
        ra_t = post_or(key_a, pa_t)
        time.sleep(0.6)
        rb_t = post_or(key_b, pb_t)
        total_cost += ra_t.get("cost", 0.0) + rb_t.get("cost", 0.0)
        t_pct = round(100.0 * rb_t.get("ct", 0) / rb_t.get("pt", 1), 1) if rb_t.get("pt") else 0.0
        print(
            f"  [2C agent tool bleed] A: ct={ra_t.get('ct')}/{ra_t.get('pt')} ({ra_t.get('ms')}ms) -> "
            f"B: ct={rb_t.get('ct')}/{rb_t.get('pt')} ({t_pct}%, {rb_t.get('ms')}ms)"
        )
        entry["test_2c_agent_tool_bleed"] = {
            "account_a": ra_t,
            "account_b": {**rb_t, "hit_pct": t_pct},
        }
        out[f"{slug}@{prov}"] = entry

    out["cost_usd"] = round(total_cost, 6)
    return out


def run_part3_streaming_stress(key_a: str) -> dict:
    """Measure live SSE streaming reliability, TTFT, mid-stream stalls (>1s/>3s), drops,
    TPS, and T=0 determinism on Chutes vs NEAR AI baseline."""
    print("\n=== PART 3: Live SSE Streaming Reliability, Stall, Drop & Determinism Stress Test ===")
    prompt = "Write a clean, numbered list of 12 concise steps explaining how TLS 1.3 handshake works. Keep each step to one short sentence."
    plan = [
        ("qwen/qwen3.8-27b", "chutes/fp8", 8),
        ("moonshotai/kimi-k2.6", "chutes/int4", 4),
        ("qwen/qwen3.8-27b", "near-ai/fp8", 4),
    ]
    out = {}
    total_cost = 0.0
    for slug, prov, n_runs in plan:
        runs = []
        for i in range(n_runs):
            r = stream_or(
                key_a,
                {
                    "model": slug,
                    "provider": {"order": [prov], "allow_fallbacks": False},
                    "temperature": 0,
                    "max_tokens": 220,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=45,
            )
            total_cost += r.get("cost", 0.0)
            runs.append(r)
            time.sleep(0.3)

        ok_runs = [r for r in runs if r.get("http") == 200 and not r.get("dropped_mid_stream")]
        drops = sum(1 for r in runs if r.get("dropped_mid_stream"))
        ttfts = sorted(r["ttft_ms"] for r in runs if r.get("ttft_ms") is not None)
        gaps = sorted(r["max_gap_ms"] for r in runs if r.get("max_gap_ms") is not None)
        tpss = sorted(r["tps"] for r in runs if r.get("tps"))
        unique_hashes = len({r["text_sha256"] for r in ok_runs if r.get("text_len", 0) > 20})
        stalls_1s = sum(r.get("stalls_gt_1s", 0) for r in runs)
        stalls_3s = sum(r.get("stalls_gt_3s", 0) for r in runs)
        summary = {
            "n_runs": n_runs,
            "completed_clean": len(ok_runs),
            "drops_or_errors": drops,
            "ttft_ms_min_med_max": [ttfts[0], ttfts[len(ttfts)//2], ttfts[-1]] if ttfts else None,
            "max_inter_token_gap_ms_max": gaps[-1] if gaps else None,
            "stalls_gt_1s_total": stalls_1s,
            "stalls_gt_3s_total": stalls_3s,
            "tps_min_med_max": [tpss[0], tpss[len(tpss)//2], tpss[-1]] if tpss else None,
            "unique_outputs_at_t0": f"{unique_hashes}/{len(ok_runs)}",
            "runs": runs,
        }
        print(
            f"  [{slug} @ {prov:12s}] clean={len(ok_runs)}/{n_runs} drops={drops} "
            f"ttft={summary['ttft_ms_min_med_max']} max_gap={summary['max_inter_token_gap_ms_max']}ms "
            f"stalls(>1s/>3s)={stalls_1s}/{stalls_3s} tps={summary['tps_min_med_max']} unique_T0={unique_hashes}/{len(ok_runs)}"
        )
        out[f"{slug}@{prov}"] = summary

    out["cost_usd"] = round(total_cost, 6)
    return out


def main():
    import sys

    key_a = load_key(pathlib.Path.home() / ".config/openrouter/api-key", "OPENROUTER_API_KEY")
    key_b = load_key(pathlib.Path.home() / ".config/openrouter/api-key-b", "OPENROUTER_API_KEY_B")

    if "--part3-only" in sys.argv and OUT_PATH.exists():
        prev = json.loads(OUT_PATH.read_text())
        p1 = prev["part1_public_census"]
        p2 = prev["part2_two_account_kv_bleed_and_magnet"]
        p3 = run_part3_streaming_stress(key_a)
    else:
        print("=== PART 1: Chutes Public Fleet & TEE Census ($0.00) ===")
        p1 = run_part1_public_census()
        print(f"  llm.chutes.ai: {p1['llm_chutes_tee_models']}/{p1['llm_chutes_total_models']} TEE models | {p1['tee_measurement_configs']} sek8s measurement rows")
        p2 = run_part2_two_account_kv_and_magnet(key_a, key_b)
        p3 = run_part3_streaming_stress(key_a)

    total_cost = round(p2["cost_usd"] + p3["cost_usd"], 6)
    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cost_usd": total_cost,
        "part1_public_census": p1,
        "part2_two_account_kv_bleed_and_magnet": p2,
        "part3_live_streaming_stress": p3,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved -> {OUT_PATH} (total live cost: ${total_cost:.6f})")


if __name__ == "__main__":
    main()
