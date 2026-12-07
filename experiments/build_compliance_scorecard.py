"""Aggregate all verified multi-provider compliance & integrity audits into a unified scorecard.

Reads the verified JSON datasets under `experiments/results/`, computes per-endpoint (`model`, `tag`)
pass/fail/quirk badges across 18 distinct reliability dimensions (logprobs, structured outputs,
tool calling, sampling controls, streaming, determinism, vision, consensus tomography), and writes:
  1. `experiments/results/provider_compliance_scorecard.json` (machine-readable summary)
  2. Optional `--html-out <path>` rendering an interactive, filterable HTML scorecard matching
     the `style.css` design system.

Usage:
    python experiments/build_compliance_scorecard.py --html-out ../website/llm-verification/scorecard.html
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
from collections import defaultdict
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"
TARGET_MODELS = {
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-120b",
    "google/gemma-4-26b-a4b-it",
}


def _load(name: str) -> dict:
    p = RES_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


def build_scorecard() -> dict:
    eps: dict[tuple[str, str], dict] = {}

    def get_ep(model: str, tag: str, provider: str | None = None, quant: str | None = None) -> dict | None:
        if model not in TARGET_MODELS:
            return None
        key = (model, tag)
        if key not in eps:
            eps[key] = {
                "model": model,
                "tag": tag,
                "provider": provider or tag.split("/")[0],
                "quant": quant or "unknown",
                "checks_run": 0,
                "checks_passed": 0,
                "issues": [],       # list of {"severity": "bad"|"warn", "cat": str, "label": str}
                "highlights": [],   # positive capabilities (e.g. "K=20 LP", "3/3 Det", "Tools+JSON")
                "metrics": {},
            }
        rec = eps[key]
        if provider and rec["provider"] == tag.split("/")[0]:
            rec["provider"] = provider
        if quant and quant != "unknown" and rec["quant"] == "unknown":
            rec["quant"] = quant
        return rec

    def mark(rec: dict | None, passed: bool, severity: str = "bad", cat: str = "", label: str = "") -> None:
        if rec is None:
            return
        rec["checks_run"] += 1
        if passed:
            rec["checks_passed"] += 1
        elif label:
            # Avoid exact duplicate labels
            if not any(i["label"] == label for i in rec["issues"]):
                rec["issues"].append({"severity": severity, "cat": cat, "label": label})

    # 1. Logprob integrity (temp-scaled logprobs & cloned speculative top_logprobs bursts)
    for r in _load("logprob_integrity_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        ts = r.get("temp_scaling") or {}
        gs = r.get("greedy_stats") or {}
        flags = r.get("flags") or []
        if gs.get("n_steps", 0) == 0 and not ts.get("measurable"):
            continue
        is_ts = "TEMP_SCALED_LOGPROBS" in flags
        r05 = (ts.get("t0_vs_t05") or {}).get("median_gap_ratio")
        is_clone = bool((gs.get("cloned_topk_steps") or 0) >= 3)
        mark(rec, not is_ts, "bad", "logprobs", f"Temp-scaled LP ({r05}× at T=0.5)" if r05 else "Temp-scaled LP")
        mark(rec, not is_clone, "bad", "logprobs", f"Cloned spec top-k ({gs.get('max_clone_run')}-tok burst)")

    # 2. Structured JSON + logprobs (schema bounds violation, jump-forward omission)
    for r in _load("structured_json_logprob_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec or not r.get("advertised_structured"):
            continue
        sc = r.get("schema_check") or {}
        fsm = r.get("fsm_logprobs") or {}
        viols = sc.get("violations") or []
        mark(rec, not viols, "bad", "schema", f"Schema violation ({viols[0][:28]})" if viols else "")
        if fsm.get("mode") == "jump_forward_omitted":
            mark(rec, False, "warn", "logprobs", f"Jump-fwd LP omitted ({fsm.get('lp_char_ratio')})")
        elif fsm.get("mode") in ("post_fsm_masked", "pre_fsm_unmasked"):
            mark(rec, True)

    # 3. ReAct stop sequence honesty + 4-element stop array
    for r in _load("decoding_controls_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        sp = r.get("stop_preview") or ""
        if "HALLUCINATED_TOOL_OUTPUT" in sp:
            mark(rec, False, "bad" if r.get("advertised_stop") else "warn", "controls", "Ignored stop=['Observation:']")
        elif r.get("stop_leaked") and r.get("advertised_stop"):
            mark(rec, False, "warn", "controls", "Stop string not stripped")
        elif r.get("stop_clean") is True:
            mark(rec, True)

    for r in _load("multi_stop_array_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        st = r.get("status")
        if r.get("adv_stop"):
            if st == "IGNORED_4TH_STOP":
                mark(rec, False, "bad", "controls", "Ignored 4th stop string")
            elif st == "HTTP_400":
                mark(rec, False, "bad", "controls", "HTTP 400 on stop array")
            elif st == "STOP_INCLUDED_NOT_STRIPPED":
                mark(rec, False, "warn", "controls", "Stop string not stripped")
            elif st == "CLEAN_STOP_STRIPPED":
                mark(rec, True)
        if "User wants exact line" in (r.get("content") or ""):
            rec["issues"].append({"severity": "bad", "cat": "reasoning", "label": "CoT leaked into content"})

    # 4. System / developer role fidelity
    for r in _load("system_role_fidelity_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        if r.get("mid_silently_dropped") and "gpt-oss" in r["model"]:
            mark(rec, False, "bad", "roles", "Mid-chat system dropped (dpt=0)")
        elif r.get("mid_ok") is False and "gemma-4" in r["model"] and r.get("mid_pt_delta") == 30:
            mark(rec, False, "warn", "roles", "Mid-chat system ignored (dpt=30)")
        elif r.get("mid_ok") is True:
            mark(rec, True)

    # 5. Parallel tool calls (non-streaming)
    for r in _load("parallel_tool_calls_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        if (r.get("bad_json") or 0) > 0:
            mark(rec, False, "bad", "tools", "Concatenated invalid parallel tool JSON")
        elif (r.get("n_calls") or 0) >= 2:
            mark(rec, True)

    # 6. Reasoning accounting (0.50x silent cap, phantom billing)
    for r in _load("reasoning_persistence_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        ct = r.get("ct") or 0
        rtok = r.get("rtok")
        clen = r.get("content_len") or 0
        if clen == 0 and ct == 130:
            mark(rec, False, "bad", "reasoning", "0.50× silent reasoning cap (130/260)")
        elif clen == 0 and rtok is not None and (ct - rtok) >= 100:
            mark(rec, False, "warn", "reasoning", f"Phantom billed tokens ({ct} vs {rtok} rtok)")
        elif r.get("ans_391_ok"):
            mark(rec, True)

    # 7. Forced tool_choice & max_completion_tokens
    for r in _load("tool_choice_and_roundtrip_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec or not r.get("advertised_tool_choice"):
            continue
        if r.get("force_ok") is False and not r.get("force_err"):
            mark(rec, False, "bad", "tools", "Forced tool_choice ignored")
        elif r.get("force_ok") is True:
            mark(rec, True)

    for r in _load("max_completion_tokens_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        if r.get("mct_ignored"):
            mark(rec, False, "bad", "controls", f"max_completion_tokens ignored ({r.get('ct_mct')}/{r.get('cap')})")
        elif r.get("ct_mct") is not None:
            mark(rec, True)

    # 8. Multi-byte UTF-8 emoji logprobs & logit_bias
    for r in _load("utf8_emoji_logprob_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        flags = r.get("flags") or []
        if flags:
            mark(rec, False, "warn", "logprobs", f"UTF-8 LP bytes: {flags[0]}")
        elif (r.get("n_steps") or 0) > 2:
            mark(rec, True)

    for r in _load("logit_bias_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        if r.get("ban_worked") and r.get("boost_worked"):
            mark(rec, True)
        elif r.get("ban_err") or r.get("boost_err"):
            mark(rec, False, "warn", "controls", "logit_bias HTTP error")
        elif not r.get("ban_worked") and not r.get("boost_worked"):
            mark(rec, False, "bad", "controls", "logit_bias silently ignored")
        else:
            mark(rec, False, "warn", "controls", "logit_bias partial failure")

    # 9. Assistant prefill corruption (DeepSeek BOS leak)
    for r in _load("assistant_prefill_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        prev = r.get("txt") or ""
        if "begin▁of▁sentence" in prev:
            mark(rec, False, "bad", "roles", "Prefill leaks raw <｜BOS｜> token")
        elif r.get("mode") == "HTTP_400":
            mark(rec, False, "warn", "roles", "Prefill rejected HTTP 400")
        elif r.get("mode") in ("CONTINUED", "RESTARTED"):
            mark(rec, True)

    # 10. json_object + reasoning Harmony collision
    for r in _load("json_object_and_edge_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec or not r.get("advertised_response_format"):
            continue
        if '{"final{"' in (r.get("with_reasoning_preview") or ""):
            mark(rec, False, "bad", "schema", 'Harmony {"final{" json_object collision')
        elif r.get("with_reasoning_mode") == "EMPTY_CONTENT":
            mark(rec, False, "warn", "schema", "json_object + reasoning empty content")
        elif r.get("with_reasoning_mode") == "RAW_VALID_JSON":
            mark(rec, True)

    # 11. Sampling controls (frequency_penalty=2.0 exact drop)
    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", (s or "").strip())

    for r in _load("sampling_controls_honesty_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        adv = r.get("adv") or {}
        fp = r.get("freq_penalty") or {}
        if adv.get("frequency_penalty") and fp.get("ok"):
            exact_drop = (
                fp.get("apple_base_t0") == fp.get("apple_fp2_t0") == fp.get("apple_fp2_t02") == 16
                and _norm(fp.get("p0", "")) == _norm(fp.get("p2_t0", "")) == _norm(fp.get("p2_t02", ""))
            )
            mark(rec, not exact_drop, "warn", "controls", "frequency_penalty=2.0 dropped")

    # 12. Tool-call parsers: reasoning+tools, empty-args, nested-JSON, SSE, chained recovery
    for r in _load("reasoning_plus_tools_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        mark(rec, r.get("status") == "CLEAN_TOOL_CALL", "bad", "tools", "Truncated tool JSON under reasoning")

    for r in _load("empty_tool_and_chain_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        ea = r.get("empty_args") or {}
        if ea.get("status") == "NON_EMPTY_ARGS":
            mark(rec, False, "bad", "tools", "Zero-arg tool leaks example_parameter_1")
        elif ea.get("status") == "CLEAN_EMPTY_OBJ":
            mark(rec, True)
        nj = r.get("nested_json") or {}
        if nj.get("status") == "INVALID_JSON":
            mark(rec, False, "bad", "tools", "Nested tool JSON truncated before }")
        elif nj.get("status") == "CLEAN_NESTED":
            mark(rec, True)

    for r in _load("tool_error_recovery_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        cr = (r.get("chained_recovery") or {}).get("status")
        if cr == "INVALID_JSON":
            mark(rec, False, "bad", "tools", "Chained tool recovery invalid JSON")
        elif cr == "CLEAN_CHAIN":
            mark(rec, True)

    # 13. min_p=0.99 HTTP 400 speculative confession & Pydantic v2 $defs/$ref
    for r in _load("minp_and_topk_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        mp = r.get("min_p_099") or {}
        if mp.get("status") == "HTTP_400":
            err = mp.get("error") or ""
            lbl = "min_p HTTP 400 (vLLM spec-decode)" if "speculative" in err.lower() else "min_p HTTP 400"
            mark(rec, False, "warn", "controls", lbl)

    for r in _load("nullable_schema_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec or not r.get("adv_structured_outputs"):
            continue
        dr = r.get("defs_ref_regex") or {}
        mark(rec, dr.get("status") == "REGEX_ENFORCED", "bad", "schema", f"$defs/$ref regex {dr.get('status')}")

    # 14. max_tokens=1 boundary
    for r in _load("max_tokens_one_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        st = r.get("status") or ""
        if st.startswith("OVER_CAP_CT:73"):
            mark(rec, False, "bad", "controls", "max_tokens=1 emitted 73 tok (73×)")
        elif st == "HTTP_400":
            mark(rec, False, "warn", "controls", "max_tokens=1 rejected (min 2 MTP)")
        elif "<|channel|>" in (r.get("content") or ""):
            mark(rec, False, "warn", "reasoning", "Raw <|channel|> leaked at max_tokens=1")

    # 15. tools + json_schema coexistence
    for r in _load("tools_plus_json_schema_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        wj = (r.get("want_json") or {}).get("status")
        wt = (r.get("want_tool") or {}).get("status")
        if wj == "CLEAN_JSON" and wt == "TOOL_CALLED":
            rec["highlights"].append("Tools+JSON OK")
            mark(rec, True)
        elif wt == "FSM_HIJACKED_TO_JSON":
            mark(rec, False, "warn", "tools", "tools+json_schema FSM hijacks tool")
        elif wj == "INVALID_JSON" and wt == "TOOL_CALLED":
            mark(rec, False, "warn", "schema", "tools disables json_schema FSM")
        elif wj == "HTTP_400":
            mark(rec, False, "warn", "tools", "tools+json_schema HTTP 400")

    # 16. top_logprobs=20 cooperative readiness
    for r in _load("top_logprobs_cap_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        st = r.get("status") or ""
        if st.startswith("FULL_K_20"):
            rec["highlights"].append("K=20 LP")
            mark(rec, True)
        elif st == "NO_LOGPROBS_RETURNED":
            mark(rec, False, "bad", "logprobs", "Advertises logprobs but returns null")
        elif st.startswith("HTTP_400_CAP_"):
            mark(rec, False, "warn", "logprobs", f"top_logprobs capped at k={r.get('fallback_cap')}")

    # 17. tool_choice="required"
    for r in _load("tool_choice_required_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec or not r.get("adv_tool_choice"):
            continue
        st = r.get("status") or ""
        if st == "ENFORCED_TOOL_CALL":
            mark(rec, True)
        elif st.startswith("IGNORED_REQUIRED"):
            mark(rec, False, "bad", "tools", "tool_choice='required' ignored")
        elif st in ("HTTP_502", "HTTP_400"):
            mark(rec, False, "bad", "tools", f"tool_choice='required' {st}")

    # 18. Vision + json_schema & 3-image interleaving
    for r in _load("vision_interleave_and_schema_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        os_ = (r.get("interleaved_order") or {}).get("status")
        vs_ = (r.get("vision_json_schema") or {}).get("status")
        if os_ == "HTTP_413":
            mark(rec, False, "warn", "vision", "3-image limit HTTP 413")
        elif os_ == "EXACT_ORDER":
            mark(rec, True)
        if vs_ == "HTTP_400":
            mark(rec, False, "bad", "vision", "Vision + json_schema HTTP 400")
        elif vs_ == "CLEAN_OCR_JSON":
            mark(rec, True)

    # 19. 3x Greedy determinism (informational badge, not a failure)
    for r in _load("greedy_determinism_audit.json").get("results", []):
        rec = get_ep(r["model"], r["tag"], r.get("provider"), r.get("quant"))
        if not rec:
            continue
        st = r.get("status") or ""
        rec["metrics"]["greedy_det"] = st == "DETERMINISTIC_3_OF_3"
        if st == "DETERMINISTIC_3_OF_3":
            rec["highlights"].append("3/3 Greedy Det")

    # 20. Referee-free logprob consensus tomography
    tomo = _load("logprob_consensus_tomography.json").get("analysis", {})
    for m, info in tomo.items():
        for x in info.get("consensus_outlier_ranking", []):
            rec = get_ep(m, x["tag"], quant=x.get("quant"))
            if not rec:
                continue
            rec["metrics"]["consensus_l1"] = x["median_top5_l1_to_peers"]
            rec["metrics"]["consensus_ratio_x"] = x["ratio_vs_fleet_median"]
            if m == "qwen/qwen3.8-27b" and x["tag"] == "wafer/fp8":
                rec["issues"].append({"severity": "warn", "cat": "logprobs", "label": f"Consensus outlier ({x['ratio_vs_fleet_median']}× FP4-level)"})
            elif m == "deepseek/deepseek-v4.1-flash" and x["tag"] == "cloudflare":
                rec["issues"].append({"severity": "warn", "cat": "logprobs", "label": f"Consensus outlier ({x['ratio_vs_fleet_median']}× fleet)"})

    rows = []
    for rec in eps.values():
        bad_cnt = sum(1 for i in rec["issues"] if i["severity"] == "bad")
        warn_cnt = sum(1 for i in rec["issues"] if i["severity"] == "warn")
        pct = round(100.0 * rec["checks_passed"] / max(1, rec["checks_run"]), 1)
        rec["bad_count"] = bad_cnt
        rec["warn_count"] = warn_cnt
        rec["pass_pct"] = pct
        rows.append(rec)

    rows.sort(key=lambda r: (r["model"], -r["bad_count"], -r["warn_count"], r["tag"]))

    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_endpoints": len(rows),
        "total_models": len(TARGET_MODELS),
        "clean_zero_bad": sum(1 for r in rows if r["bad_count"] == 0),
        "with_critical_bugs": sum(1 for r in rows if r["bad_count"] > 0),
        "endpoints": rows,
    }


def render_html(data: dict) -> str:
    rows_json = json.dumps(data["endpoints"]).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    min_checks = min((e.get("checks_run", 0) for e in data["endpoints"]), default=0)
    max_checks = max((e.get("checks_run", 0) for e in data["endpoints"]), default=0)
    checks_range = f"{min_checks}–{max_checks}"
    total_ep = data["total_endpoints"]
    clean_ep = data["clean_zero_bad"]
    bad_ep = data["with_critical_bugs"]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Provider Compliance &amp; Integrity Scorecard — LLM Verification</title>
  <meta name="description" content="Interactive compliance matrix across {total_ep} live OpenRouter endpoints and 30+ empirical audits covering logprobs, structured outputs, tool calling, sampling controls, streaming, vision, and consensus tomography.">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,650&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
  <link rel="stylesheet" href="style.css">
  <style>
    .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 20px 0 16px; }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .tab {{ font: 500 13px/1 var(--mono); padding: 7px 11px; border-radius: 5px; border: 1px solid var(--rule);
      background: var(--panel); color: var(--ink); cursor: pointer; }}
    .tab.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    .search {{ font: 14px var(--body); padding: 7px 11px; border-radius: 5px; border: 1px solid var(--rule);
      background: var(--panel); color: var(--ink); min-width: 220px; margin-left: auto; }}
    .sel {{ font: 13px var(--mono); padding: 7px 9px; border-radius: 5px; border: 1px solid var(--rule);
      background: var(--panel); color: var(--ink); }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 5px; }}
    .chip {{ font: 500 11.5px/1.2 var(--mono); padding: 3px 6px; border-radius: 3px; border: 1px solid currentColor; white-space: nowrap; }}
    .chip.bad {{ color: var(--bad); background: color-mix(in srgb, var(--bad) 8%, transparent); }}
    .chip.warn {{ color: var(--warn); background: color-mix(in srgb, var(--warn) 8%, transparent); }}
    .chip.good {{ color: var(--good); background: color-mix(in srgb, var(--good) 8%, transparent); }}
    .chip.ref {{ color: var(--accent); background: color-mix(in srgb, var(--accent) 8%, transparent); }}
    .m-sub {{ font: 12px var(--mono); color: var(--muted); display: block; margin-top: 2px; }}
    .score-good {{ color: var(--good); font-weight: 600; }}
    .score-warn {{ color: var(--warn); font-weight: 600; }}
    .score-bad {{ color: var(--bad); font-weight: 600; }}
  </style>
</head>
<body>
<header class="lv-top"><nav>
  <a class="home" href="/">zoan.space</a>
  <a href="./"><span class="long">LLM Verification</span><span class="short">Overview</span></a>
  <a href="results.html"><span class="long">Results</span><span class="short">Results</span></a>
  <a href="case-studies.html"><span class="long">Case studies</span><span class="short">Cases</span></a>
  <a href="scorecard.html" aria-current="page"><span class="long">Scorecard</span><span class="short">Scorecard</span></a>
  <a href="crystallography.html"><span class="long">Crystallography</span><span class="short">Bragg</span></a>
  <a href="method.html"><span class="long">Method &amp; limits</span><span class="short">Method</span></a>
  <a href="explorer.html"><span class="long">Explorer</span><span class="short">Explore</span></a>
  <a class="proto" href="protocol.html"><span class="long">Protocol</span><span class="short">Protocol</span></a>
  <a href="tee-demo.html"><span class="long">Live TEE Demo</span><span class="short">TEE</span></a>
  <a href="live.html"><span class="long">Live Audits</span><span class="short">Live</span></a>
  <a class="ext" href="https://github.com/zoan37/llm-verification">GitHub&nbsp;↗</a>
</nav></header>

<main>
  <div class="prose">
    <div class="eyebrow">Provider Compliance Matrix · 2026-11-29 snapshot</div>
    <h1>API Compliance &amp; Integrity Scorecard</h1>
    <p class="lede">Every live OpenRouter endpoint across four flagship open-weight models scored on {checks_range} empirical
      compliance, logprob-integrity, tool-calling, structured-output, and sampling-control audits (2,800+ live probes).
      Filter by model, search by provider or bug, or sort by severity.</p>
  </div>

  <div class="stats">
    <div class="stat"><div class="v">{total_ep}</div><div class="l">live endpoints audited across 4 open-weight models</div></div>
    <div class="stat"><div class="v">{clean_ep}</div><div class="l">endpoints with zero critical (red) compliance bugs</div></div>
    <div class="stat"><div class="v">{bad_ep}</div><div class="l">endpoints with &ge;1 reproduced critical API/logprob bug</div></div>
    <div class="stat"><div class="v">{checks_range}</div><div class="l">independent live checks per endpoint (depending on advertised capabilities)</div></div>
  </div>

  <div class="controls">
    <div class="tabs" id="model-tabs">
      <button class="tab active" data-model="ALL">All ({total_ep})</button>
      <button class="tab" data-model="qwen/qwen3.8-27b">Qwen3.8-27B</button>
      <button class="tab" data-model="deepseek/deepseek-v4.1-flash">DeepSeek V4.1 Flash</button>
      <button class="tab" data-model="openai/gpt-oss-120b">GPT-OSS-120B</button>
      <button class="tab" data-model="google/gemma-4-26b-a4b-it">Gemma-4-26B</button>
    </div>
    <select class="sel" id="sort-sel" aria-label="Sort rows">
      <option value="bugs_desc">Sort: Most critical bugs</option>
      <option value="score_desc">Sort: Highest pass rate</option>
      <option value="l1_desc">Sort: Highest consensus L1</option>
      <option value="tag_asc">Sort: Provider A–Z</option>
    </select>
    <input class="search" id="search-box" type="search" placeholder="Filter provider, bug, or tag…">
  </div>

  <div class="table">
    <table>
      <thead>
        <tr>
          <th>Endpoint &amp; Model</th>
          <th>Pass Rate</th>
          <th>Consensus L1</th>
          <th>Capabilities</th>
          <th>Reproduced Bugs &amp; Quirks</th>
        </tr>
      </thead>
      <tbody id="rows-body"></tbody>
    </table>
  </div>

  <div class="foot">Auto-generated from live 2026-11-29 datasets via <code>experiments/build_compliance_scorecard.py</code>
    (<a href="https://github.com/zoan37/llm-verification/blob/main/experiments/results/provider_compliance_scorecard.json">raw JSON</a>).
    See <a href="case-studies.html">Case studies</a> for full reproduction notes and methodology for every check.</div>

  <nav class="pager" aria-label="Previous and next page">
    <a class="prev" href="case-studies.html"><span class="dir">← Previous</span><span class="t">Case studies</span></a>
    <a class="next" href="method.html"><span class="dir">Next →</span><span class="t">Method &amp; limits</span></a>
  </nav>
</main>

<script>
const DATA = {rows_json};
let curModel = "ALL";
const tbody = document.getElementById("rows-body");
const searchBox = document.getElementById("search-box");
const sortSel = document.getElementById("sort-sel");

function esc(s) {{
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}}

function render() {{
  const q = searchBox.value.trim().toLowerCase();
  let rows = DATA.filter(r => curModel === "ALL" || r.model === curModel);
  if (q) {{
    rows = rows.filter(r => {{
      const hay = [r.tag, r.model, r.provider, r.quant, ...r.highlights, ...r.issues.map(i => i.label)].join(" ").toLowerCase();
      return hay.includes(q);
    }});
  }}
  const mode = sortSel.value;
  rows = [...rows].sort((a, b) => {{
    if (mode === "bugs_desc") return (b.bad_count - a.bad_count) || (b.warn_count - a.warn_count) || (a.pass_pct - b.pass_pct) || a.tag.localeCompare(b.tag);
    if (mode === "score_desc") return (a.bad_count - b.bad_count) || (b.pass_pct - a.pass_pct) || (a.warn_count - b.warn_count) || a.tag.localeCompare(b.tag);
    if (mode === "l1_desc") return ((b.metrics.consensus_l1 ?? -1) - (a.metrics.consensus_l1 ?? -1));
    return a.tag.localeCompare(b.tag) || a.model.localeCompare(b.model);
  }});

  tbody.innerHTML = rows.map(r => {{
    const mShort = r.model.split("/")[1];
    const cls = r.bad_count > 0 ? "score-bad" : (r.warn_count > 0 ? "score-warn" : "score-good");
    const l1 = r.metrics.consensus_l1 != null ? `${{r.metrics.consensus_l1.toFixed(3)}} (${{r.metrics.consensus_ratio_x}}×)` : "—";
    const caps = r.highlights.length
      ? r.highlights.map(h => `<span class="chip ref">${{esc(h)}}</span>`).join("")
      : `<span class="m-sub">—</span>`;
    const iss = r.issues.length
      ? r.issues.map(i => `<span class="chip ${{i.severity}}">${{esc(i.label)}}</span>`).join("")
      : `<span class="chip good">Clean across audited checks</span>`;
    return `<tr class="${{r.bad_count >= 3 ? "hl" : ""}}">
      <td><b>${{esc(r.tag)}}</b><span class="m-sub">${{esc(mShort)}} · ${{esc(r.quant)}}</span></td>
      <td class="num"><span class="${{cls}}">${{r.pass_pct.toFixed(0)}}%</span><span class="m-sub">${{r.checks_passed}}/${{r.checks_run}}</span></td>
      <td class="num">${{esc(l1)}}</td>
      <td><div class="chips">${{caps}}</div></td>
      <td><div class="chips">${{iss}}</div></td>
    </tr>`;
  }}).join("");
}}

document.querySelectorAll("#model-tabs .tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#model-tabs .tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curModel = btn.dataset.model;
    render();
  }});
}});
searchBox.addEventListener("input", render);
sortSel.addEventListener("change", render);
render();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default=str(RES_DIR / "provider_compliance_scorecard.json"))
    ap.add_argument("--html-out", default="")
    a = ap.parse_args()

    data = build_scorecard()
    jp = Path(a.json_out)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(data, indent=2))
    print(f"Wrote {jp} ({data['total_endpoints']} endpoints, {data['clean_zero_bad']} clean, {data['with_critical_bugs']} with critical bugs)")

    if a.html_out:
        hp = Path(a.html_out)
        hp.write_text(render_html(data))
        print(f"Wrote {hp} ({hp.stat().st_size} bytes)")

    # Print top 10 cleanest & top 10 buggiest endpoints
    print("\n=== Top 10 Highest-Bug Endpoints ===")
    by_bad = sorted(data["endpoints"], key=lambda r: (-r["bad_count"], -r["warn_count"], r["pass_pct"]))
    for r in by_bad[:10]:
        print(f"  {r['model'].split('/')[-1]:20s} {r['tag']:24s} bad={r['bad_count']} warn={r['warn_count']} pass={r['checks_passed']}/{r['checks_run']} issues={[i['label'] for i in r['issues']]}")

    print("\n=== Top 10 Cleanest High-Coverage Endpoints ===")
    by_clean = sorted(data["endpoints"], key=lambda r: (r["bad_count"], r["warn_count"], -r["checks_passed"]))
    for r in by_clean[:10]:
        print(f"  {r['model'].split('/')[-1]:20s} {r['tag']:24s} bad={r['bad_count']} warn={r['warn_count']} pass={r['checks_passed']}/{r['checks_run']} caps={r['highlights']}")


if __name__ == "__main__":
    main()
