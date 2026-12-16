#!/usr/bin/env python3
"""Suite 143: 6-Model, 126-Endpoint Live OpenRouter Ecosystem Bug-Hunt ($0/hr GPU).

Sweeps our sharpest zero-GPU serving-stack & sampler integrity probes across ALL live OpenRouter
endpoints of 6 frontier open-weight models (combining with Suite 142's 49 DeepSeek-V4.1 endpoints
for a 7-lab, 175-endpoint ecosystem map!):
  - moonshotai/kimi-k3.1-pro   (44 endpoints)
  - google/gemma-4-31b-it      (22 endpoints)
  - openai/gpt-oss-120b        (20 endpoints)
  - qwen/qwen4-35b-a3b         (15 endpoints)
  - minimax/minimax-m3.1-flash (13 endpoints)
  - z-ai/glm-5.4               (12 endpoints)

Probes per endpoint (using shipped `llmverify.forensics.build_tool_cfg_probe_payloads` & grader):
  1. `A1_shadow`: Sibling `oneOf` parent-property shadowing under `tool_choice="auto"` + `strict: false`.
  2. `A2_union`:  Outer `anyOf` + nested `oneOf` branch trapping under `tool_choice="auto"` + `strict: false`.
  3. `C_asym`:    Forced-vs-`auto` preflight asymmetry (`auto=200` vs `forced=400`) on `untyped_numeric_bounds`.
  4. `G_argmax`:  Greedy `T = 0.0` argmax-miss sampler integrity check (`top_logprobs=5`, `max_tokens=80`)
                  on every logprob-capable route (hunting `ionstream`-style ignored-`T=0` / broken samplers!).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llmverify.forensics import (
    build_tool_cfg_probe_payloads,
    grade_tool_cfg_probe_responses,
)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODELS = [
    "moonshotai/kimi-k3.1-pro",
    "google/gemma-4-31b-it",
    "openai/gpt-oss-120b",
    "qwen/qwen4-35b-a3b",
    "minimax/minimax-m3.1-flash",
    "z-ai/glm-5.4",
]

GREEDY_PROMPT = (
    "Explain how Raft leader election works in 4 concise numbered sentences, "
    "covering election timeouts, term increments, RequestVote RPCs, and majority quorum."
)


def load_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key"):
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError("No OPENROUTER_API_KEY found")


def get_endpoints(api_key: str, model: str) -> List[Dict[str, Any]]:
    req = urllib.request.Request(
        f"https://openrouter.ai/api/v1/models/{model}/endpoints",
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "llmverify-suite143/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8")).get("data", {}).get("endpoints", [])


def call_or(
    api_key: str,
    model: str,
    tag: str,
    payload: Dict[str, Any],
    sem: threading.Semaphore,
    *,
    disable_reasoning: bool = True,
) -> Dict[str, Any]:
    body = dict(payload)
    body["model"] = model
    body["temperature"] = 0.0
    body.setdefault("max_tokens", 220)
    if disable_reasoning:
        body["reasoning"] = {"enabled": False}
    body["provider"] = {"only": [tag], "allow_fallbacks": False}

    with sem:
        t0 = time.time()
        last_status = 0
        last_err = ""
        for attempt in range(3):
            req = urllib.request.Request(
                OPENROUTER_URL,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "llmverify-suite143/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                ch = (raw.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                tcs = msg.get("tool_calls") or []
                tc_args = None
                if tcs:
                    raw_a = (tcs[0].get("function") or {}).get("arguments")
                    try:
                        tc_args = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
                    except Exception:
                        tc_args = {"_raw_unparseable": str(raw_a)[:160]}
                lp_steps = ((ch.get("logprobs") or {}).get("content") or [])
                n_lp = 0
                amiss = 0
                max_sr = 0.0
                for st in lp_steps:
                    tops = st.get("top_logprobs") or []
                    if tops and st.get("logprob") is not None:
                        b0_tok = tops[0].get("token")
                        b0_lp = float(tops[0].get("logprob", 0.0))
                        c_lp = float(st.get("logprob", 0.0))
                        n_lp += 1
                        if st.get("token") != b0_tok and (b0_lp - c_lp) > 1e-4:
                            amiss += 1
                            max_sr = max(max_sr, b0_lp - c_lp)
                return {
                    "ok": True,
                    "http": 200,
                    "dt": round(time.time() - t0, 2),
                    "tc_args": tc_args,
                    "content": (msg.get("content") or "")[:200],
                    "n_lp": n_lp,
                    "argmax_miss": amiss,
                    "max_self_regret": round(max_sr, 4),
                    "finish_reason": ch.get("finish_reason"),
                }
            except urllib.error.HTTPError as he:
                last_status = he.code
                try:
                    last_err = he.read().decode("utf-8", errors="replace")[:260]
                except Exception:
                    last_err = str(he.reason)
                # Some models (like gpt-oss-120b) reject reasoning.enabled=false -> retry once without reasoning knob!
                if he.code == 400 and "reasoning" in body and ("reasoning" in last_err.lower() or "effort" in last_err.lower()):
                    body.pop("reasoning", None)
                    continue
                if he.code in (429, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_err = str(e)[:200]
                if attempt < 2:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                break
        return {"ok": False, "http": last_status, "dt": round(time.time() - t0, 2), "err": last_err}


def main() -> None:
    api_key = load_api_key()
    t0 = time.time()
    payloads = build_tool_cfg_probe_payloads(include_logprobs=False)

    all_eps: Dict[str, List[Dict[str, Any]]] = {}
    for m in MODELS:
        all_eps[m] = get_endpoints(api_key, m)

    total_eps = sum(len(v) for v in all_eps.values())
    print(f"=== SUITE 143: 6-MODEL, {total_eps}-ENDPOINT OPENROUTER LIVE BUG-HUNT ===")

    sems: Dict[str, threading.Semaphore] = {}
    jobs: List[Tuple[str, str, str, Dict[str, Any]]] = []
    meta_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for m in MODELS:
        meta_by_model[m] = {}
        for e in all_eps[m]:
            tag = str(e["tag"])
            sup = e.get("supported_parameters") or []
            has_tools = "tools" in sup
            has_lp = "logprobs" in sup
            meta_by_model[m][tag] = {
                "quant": e.get("quantization"),
                "tools": has_tools,
                "lp": has_lp,
            }
            sk = f"{m}::{tag}"
            sems[sk] = threading.Semaphore(2)
            if has_tools:
                jobs.append((m, tag, "A1_shadow", payloads["sibling_oneof_shadow"]))
                jobs.append((m, tag, "A2_union", payloads["outer_union_nested_trap"]))
                jobs.append((m, tag, "C_auto", payloads["preflight_auto"]))
                jobs.append((m, tag, "C_forced", payloads["preflight_forced"]))
            if has_lp:
                jobs.append((m, tag, "G_argmax", {
                    "messages": [{"role": "user", "content": GREEDY_PROMPT}],
                    "max_tokens": 96,
                    "logprobs": True,
                    "top_logprobs": 5,
                }))

    print(f"  Dispatching {len(jobs)} lightweight probes across {total_eps} endpoints...")
    raw_res: Dict[str, Dict[str, Dict[str, Any]]] = {m: {t: {} for t in meta_by_model[m]} for m in MODELS}

    with concurrent.futures.ThreadPoolExecutor(max_workers=40) as pool:
        fmap = {
            pool.submit(call_or, api_key, m, tag, p, sems[f"{m}::{tag}"]): (m, tag, pname)
            for m, tag, pname, p in jobs
        }
        for fut in concurrent.futures.as_completed(fmap):
            m, tag, pname = fmap[fut]
            raw_res[m][tag][pname] = fut.result()

    # Grade & print all findings cleanly!
    summary_by_model: Dict[str, Any] = {}
    all_catches: Dict[str, List[Dict[str, Any]]] = {
        "shadow_bug": [],
        "union_trap": [],
        "asymmetric_preflight": [],
        "greedy_argmax_miss": [],
    }

    for m in MODELS:
        m_out: Dict[str, Any] = {}
        n_sh, n_un, n_as, n_am = 0, 0, 0, 0
        print(f"\n--- {m} ({len(meta_by_model[m])} endpoints) ---")
        for tag in sorted(meta_by_model[m].keys()):
            rr = raw_res[m][tag]
            mt = meta_by_model[m][tag]
            graded = None
            if mt["tools"]:
                r_a1 = rr.get("A1_shadow", {})
                r_a2 = rr.get("A2_union", {})
                r_ca = rr.get("C_auto", {})
                r_cf = rr.get("C_forced", {})
                graded = grade_tool_cfg_probe_responses(
                    a1_args=r_a1.get("tc_args") if r_a1.get("ok") else None,
                    a2_args=r_a2.get("tc_args") if r_a2.get("ok") else None,
                    preflight_auto_http=r_ca.get("http"),
                    preflight_forced_http=r_cf.get("http"),
                )
                graded["http"] = {
                    "a1": r_a1.get("http"),
                    "a2": r_a2.get("http"),
                    "auto": r_ca.get("http"),
                    "forced": r_cf.get("http"),
                }
                if graded["shadow_bug"]:
                    n_sh += 1
                    all_catches["shadow_bug"].append({"model": m, "tag": tag, "a1_args": r_a1.get("tc_args")})
                if graded["union_trap"]:
                    n_un += 1
                    all_catches["union_trap"].append({"model": m, "tag": tag, "a2_args": r_a2.get("tc_args")})
                if graded["asymmetric_preflight"]:
                    n_as += 1
                    all_catches["asymmetric_preflight"].append({"model": m, "tag": tag, "err": (r_cf.get("err") or "")[:120]})

            g_info = None
            if mt["lp"]:
                rg = rr.get("G_argmax", {})
                g_info = {
                    "http": rg.get("http"),
                    "n_lp": rg.get("n_lp", 0),
                    "argmax_miss": rg.get("argmax_miss", 0),
                    "max_self_regret": rg.get("max_self_regret", 0.0),
                }
                if rg.get("ok") and rg.get("n_lp", 0) >= 10 and rg.get("argmax_miss", 0) > 0:
                    n_am += 1
                    all_catches["greedy_argmax_miss"].append({
                        "model": m, "tag": tag,
                        "miss": rg["argmax_miss"], "n_lp": rg["n_lp"],
                        "pct": round(100.0 * rg["argmax_miss"] / rg["n_lp"], 2),
                        "max_self_regret": rg["max_self_regret"],
                    })

            m_out[tag] = {"meta": mt, "tool_cfg": graded, "greedy_argmax": g_info}

            # Print any flagged/interesting route immediately!
            flags = []
            if graded and graded["shadow_bug"]:
                flags.append("SHADOW_BUG!")
            if graded and graded["union_trap"]:
                flags.append("UNION_TRAP!")
            if graded and graded["asymmetric_preflight"]:
                flags.append("ASYM_400!")
            if g_info and g_info["argmax_miss"] > 0:
                flags.append(f"ARGMAX_MISS={g_info['argmax_miss']}/{g_info['n_lp']}(max={g_info['max_self_regret']:.2f})!")
            if flags:
                print(f"  [CATCH] {tag:28s} (q={str(mt['quant']):7s}): {' | '.join(flags)}")

        print(f"  Totals: shadow_bug={n_sh} | union_trap={n_un} | asym_preflight={n_as} | argmax_miss={n_am}")
        summary_by_model[m] = {
            "n_endpoints": len(meta_by_model[m]),
            "counts": {"shadow_bug": n_sh, "union_trap": n_un, "asymmetric_preflight": n_as, "greedy_argmax_miss": n_am},
            "endpoints": m_out,
        }

    out_path = Path(__file__).resolve().parent / "results" / "suite143_multimodel_126ep_bughunt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite143_multimodel_126ep_bughunt",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "n_models": len(MODELS),
        "n_endpoints_total": total_eps,
        "all_catches": all_catches,
        "by_model": summary_by_model,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\n=== SUITE 143 COMPLETE ({out_obj['elapsed_s']}s) -> {out_path} ===")
    for k, v in all_catches.items():
        print(f"  {k:22s}: {len(v)} catches")


if __name__ == "__main__":
    main()
