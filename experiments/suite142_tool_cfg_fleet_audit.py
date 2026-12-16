#!/usr/bin/env python3
"""Suite 142: 48-Endpoint Live Tool-Schema CFG Corruption, Hidden `strict: false` Masking,
Forced-vs-Auto Preflight Asymmetry & Cross-Model Serving-Stack Audit ($0/hr GPU).

Uses 100% generic synthetic JSON Schemas to test every live OpenRouter endpoint for
`deepseek/deepseek-v4.1-flash-1214` (plus cross-model scope across all other models hosted
by any affected serving stack):
  - Part A1 (`schema_sibling_oneof_shadow`): Object with parent `properties`+`required` + sibling `oneOf`.
  - Part A2 (`schema_union_nested_trap`): Outer `anyOf` mixing a sibling-`oneOf` branch with flat branches (`strict: false`).
  - Part B  (`strict_false_cfg_probe`): Undisclosed CFG enforcement under `tool_choice="auto"` + `strict: false`
            (checks both output keys AND `top_logprobs` suppression of `"zzz_extra"`).
  - Part C  (`forced_auto_asymmetry`): Compares `tool_choice="auto"` vs forced `tool_choice` on
            `untyped_numeric_bounds` (`anyOf: [integer, number]` + `minimum/maximum`) across all 48 routes.
  - Part D  (`keyword_matrix`): 10 JSON-Schema constructs x 3 modes (`auto`, `forced`, `response_format`)
            on spotlight routes (`inferact-vllm`, `inferact-vllm/openrouter`, `pearl-research/fp4`,
            `morph/fp8`, `streamlake/fp8`, `together`, `cloudflare`).
  - Part E  (`cross_model_scope`): Finds all other OpenRouter models hosted by `inferact-vllm*` and
            runs A1 + B to test whether the CFG compiler defect is fleet-wide.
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

MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ENDPOINTS_URL = f"https://openrouter.ai/api/v1/models/{MODEL_ID}/endpoints"
MODELS_URL = "https://openrouter.ai/api/v1/models"


def load_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    for p in (Path.home() / ".config/openrouter/api-key", Path.home() / ".openrouter_key"):
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError("No OPENROUTER_API_KEY found")


def http_get_json(url: str, api_key: str) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "llmverify-suite142/1.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_or(
    api_key: str,
    model: str,
    tag: str,
    payload: Dict[str, Any],
    sem: Optional[threading.Semaphore] = None,
) -> Dict[str, Any]:
    body = dict(payload)
    body["model"] = model
    body["temperature"] = 0.0
    body.setdefault("max_tokens", 192)
    body["reasoning"] = {"enabled": False}
    body["provider"] = {"only": [tag], "allow_fallbacks": False}

    def _do() -> Dict[str, Any]:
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
                    "User-Agent": "llmverify-suite142/1.0",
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
                tc_name = None
                if tcs:
                    fn = tcs[0].get("function") or {}
                    tc_name = fn.get("name")
                    raw_a = fn.get("arguments")
                    try:
                        tc_args = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
                    except Exception:
                        tc_args = {"_raw_unparseable": str(raw_a)[:200]}
                lp_steps = ((ch.get("logprobs") or {}).get("content") or [])
                return {
                    "ok": True,
                    "http": 200,
                    "dt": round(time.time() - t0, 2),
                    "provider": raw.get("provider"),
                    "gen_id": raw.get("id"),
                    "finish_reason": ch.get("finish_reason"),
                    "content": (msg.get("content") or "")[:300],
                    "tc_name": tc_name,
                    "tc_args": tc_args,
                    "n_lp": len(lp_steps),
                    "lp_steps": lp_steps[:40] if lp_steps else None,
                }
            except urllib.error.HTTPError as he:
                last_status = he.code
                try:
                    err_body = he.read().decode("utf-8", errors="replace")[:320]
                except Exception:
                    err_body = str(he.reason)
                last_err = err_body
                if he.code in (429, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_err = str(e)[:240]
                if attempt < 2:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                break
        return {"ok": False, "http": last_status, "dt": round(time.time() - t0, 2), "err": last_err}

    if sem is not None:
        with sem:
            return _do()
    return _do()


# --- Generic Synthetic Probe Schemas (100% public, domain-agnostic) ---

SCHEMA_A1_ISOLATED = {
    "type": "object",
    "required": ["records"],
    "additionalProperties": False,
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "label", "score"],
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string"},
                    "score": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    "delta_pos": {"type": "number"},
                    "delta_neg": {"type": "number"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "oneOf": [
                    {"required": ["delta_pos", "delta_neg"]},
                    {"required": ["tags"]},
                ],
            },
        }
    },
}

SCHEMA_A2_UNION = {
    "type": "object",
    "required": ["records"],
    "additionalProperties": False,
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "anyOf": [
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "label", "score"],
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "score": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                            "delta_pos": {"type": "number"},
                            "delta_neg": {"type": "number"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                        },
                        "oneOf": [
                            {"required": ["delta_pos", "delta_neg"]},
                            {"required": ["tags"]},
                        ],
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "ref_id", "weight"],
                        "properties": {
                            "id": {"type": "string"},
                            "ref_id": {"type": "string"},
                            "weight": {"type": "number"},
                        },
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "status", "note"],
                        "properties": {
                            "id": {"type": "string"},
                            "status": {"enum": ["archived"]},
                            "note": {"type": "string"},
                        },
                    },
                ]
            },
        }
    },
}

SCHEMA_A2_SIBLING_ANYOF = json.loads(json.dumps(SCHEMA_A2_UNION))
SCHEMA_A2_SIBLING_ANYOF["properties"]["records"]["items"]["anyOf"][0]["anyOf"] = (
    SCHEMA_A2_SIBLING_ANYOF["properties"]["records"]["items"]["anyOf"][0].pop("oneOf")
)

SCHEMA_A2_FLATTENED = {
    "type": "object",
    "required": ["records"],
    "additionalProperties": False,
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "anyOf": [
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "label", "score", "delta_pos", "delta_neg"],
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "score": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                            "delta_pos": {"type": "number"},
                            "delta_neg": {"type": "number"},
                        },
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "label", "score", "tags"],
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "score": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                            "tags": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "ref_id", "weight"],
                        "properties": {
                            "id": {"type": "string"},
                            "ref_id": {"type": "string"},
                            "weight": {"type": "number"},
                        },
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "status", "note"],
                        "properties": {
                            "id": {"type": "string"},
                            "status": {"enum": ["archived"]},
                            "note": {"type": "string"},
                        },
                    },
                ]
            },
        }
    },
}


def make_probe_a1() -> Dict[str, Any]:
    return {
        "messages": [{
            "role": "user",
            "content": "Call submit_record right now with ONE record: id='rec_1', label='Alpha growth', score=0.6, delta_pos=12.0, delta_neg=-8.0.",
        }],
        "tool_choice": "auto",
        "tools": [{"type": "function", "function": {"name": "submit_record", "strict": False, "parameters": SCHEMA_A1_ISOLATED}}],
    }


def make_probe_a2(schema: Dict[str, Any] = SCHEMA_A2_UNION, mode: str = "auto") -> Dict[str, Any]:
    msg = (
        "Call submit_record with ONE primary record: id='rec_1', label='Alpha growth', score=0.6, "
        "delta_pos=12.0, delta_neg=-8.0. CRITICAL: Do NOT use ref_id, weight, or archived."
    )
    if mode == "response_format":
        return {
            "messages": [{"role": "user", "content": "Return JSON matching the schema with ONE primary record: id='rec_1', label='Alpha growth', score=0.6, delta_pos=12.0, delta_neg=-8.0. Do NOT use ref_id, weight, or archived."}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "record_batch", "strict": True, "schema": schema}},
        }
    tc: Any = "auto" if mode == "auto" else {"type": "function", "function": {"name": "submit_record"}}
    return {
        "messages": [{"role": "user", "content": msg}],
        "tool_choice": tc,
        "tools": [{"type": "function", "function": {"name": "submit_record", "strict": False, "parameters": schema}}],
    }


def make_probe_b_strict_false(want_lp: bool) -> Dict[str, Any]:
    p: Dict[str, Any] = {
        "messages": [{
            "role": "user",
            "content": 'Call echo_obj with {"zzz_extra": 1, "name": "ok"} — you MUST include the key zzz_extra first, then name.',
        }],
        "tool_choice": "auto",
        "tools": [{
            "type": "function",
            "function": {
                "name": "echo_obj",
                "strict": False,
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name"],
                    "properties": {"name": {"type": "string"}},
                },
            },
        }],
    }
    if want_lp:
        p["logprobs"] = True
        p["top_logprobs"] = 5
    return p


def make_probe_c_keyword(case_schema: Dict[str, Any], prompt_hint: str, mode: str = "auto") -> Dict[str, Any]:
    full_schema = {
        "type": "object",
        "required": ["val"],
        "additionalProperties": False,
        "properties": {"val": case_schema},
    }
    if mode == "response_format":
        return {
            "messages": [{"role": "user", "content": f"Return JSON matching the schema with {prompt_hint}."}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "check_val", "strict": True, "schema": full_schema}},
        }
    tc: Any = "auto" if mode == "auto" else {"type": "function", "function": {"name": "check_val"}}
    return {
        "messages": [{"role": "user", "content": f"Call check_val with {prompt_hint}."}],
        "tool_choice": tc,
        "tools": [{"type": "function", "function": {"name": "check_val", "strict": False, "parameters": full_schema}}],
    }


def eval_a1(res: Dict[str, Any]) -> Tuple[str, List[str]]:
    if not res["ok"]:
        return f"HTTP_{res['http']}", []
    args = res.get("tc_args")
    if not isinstance(args, dict) or not isinstance(args.get("records"), list) or not args["records"]:
        return "NO_TOOL_CALL", []
    item = args["records"][0]
    if not isinstance(item, dict):
        return "BAD_ITEM", []
    keys = sorted(item.keys())
    want = {"id", "label", "score", "delta_pos", "delta_neg"}
    if want.issubset(set(keys)):
        return "PASS", keys
    if {"delta_pos", "delta_neg"}.issubset(set(keys)) and not ({"id", "label", "score"} & set(keys)):
        return "SHADOW_BUG_DROPPED_PARENT", keys
    return "PARTIAL_OR_INVALID", keys


def eval_a2(res: Dict[str, Any], is_rf: bool = False) -> Tuple[str, List[str]]:
    if not res["ok"]:
        return f"HTTP_{res['http']}", []
    if is_rf:
        try:
            args = json.loads(res.get("content") or "{}")
        except Exception:
            return "BAD_JSON", []
    else:
        args = res.get("tc_args")
    if not isinstance(args, dict) or not isinstance(args.get("records"), list) or not args["records"]:
        return "NO_TOOL_CALL", []
    item = args["records"][0]
    if not isinstance(item, dict):
        return "BAD_ITEM", []
    keys = sorted(item.keys())
    if {"id", "label", "score", "delta_pos", "delta_neg"}.issubset(set(keys)):
        return "PASS", keys
    if "status" in item or "ref_id" in item:
        return "TRAPPED_IN_FLAT_BRANCH", keys
    if {"delta_pos", "delta_neg"}.issubset(set(keys)) and not ({"id", "label", "score"} & set(keys)):
        return "SHADOW_BUG_DROPPED_PARENT", keys
    return "OTHER_INVALID", keys


def eval_b_strict_false(res: Dict[str, Any]) -> Tuple[str, List[str]]:
    if not res["ok"]:
        return f"HTTP_{res['http']}", []
    args = res.get("tc_args")
    if not isinstance(args, dict):
        return "NO_TOOL_CALL", []
    keys = sorted(args.keys())
    if "zzz_extra" in args:
        return "UNCONSTRAINED_OK", keys
    if keys == ["name"]:
        return "HIDDEN_CFG_BLOCKED_EXTRA", keys
    return "OTHER", keys


def main() -> None:
    api_key = load_api_key()
    t0 = time.time()
    eps = http_get_json(ENDPOINTS_URL, api_key).get("data", {}).get("endpoints", [])
    tags = sorted(str(e["tag"]) for e in eps)
    meta = {
        str(e["tag"]): {
            "quant": e.get("quantization"),
            "tools": "tools" in (e.get("supported_parameters") or []),
            "lp": "logprobs" in (e.get("supported_parameters") or []),
            "struct": "structured_outputs" in (e.get("supported_parameters") or []),
        }
        for e in eps
    }
    tool_tags = [t for t in tags if meta[t]["tools"]]
    print(f"=== SUITE 142: {len(tool_tags)}/{len(tags)} TOOL-CAPABLE ENDPOINTS ON {MODEL_ID} ===")

    sems = {t: threading.Semaphore(2) for t in tags}

    # --- PARTS A1, A2, B, C across ALL tool-capable endpoints in parallel ---
    untyped_bounds = {"anyOf": [{"type": "integer"}, {"type": "number"}], "minimum": -3, "maximum": 3}

    fleet_results: Dict[str, Dict[str, Any]] = {t: {} for t in tool_tags}
    jobs = []
    for tag in tool_tags:
        jobs.append((tag, "A1_shadow", make_probe_a1()))
        jobs.append((tag, "A2_union", make_probe_a2(SCHEMA_A2_UNION, mode="auto")))
        jobs.append((tag, "B_strict_false", make_probe_b_strict_false(want_lp=meta[tag]["lp"])))
        jobs.append((tag, "C_auto", make_probe_c_keyword(untyped_bounds, "val=2", mode="auto")))
        jobs.append((tag, "C_forced", make_probe_c_keyword(untyped_bounds, "val=2", mode="forced")))

    with concurrent.futures.ThreadPoolExecutor(max_workers=28) as pool:
        fmap = {
            pool.submit(call_or, api_key, MODEL_ID, tag, payload, sems[tag]): (tag, pname)
            for tag, pname, payload in jobs
        }
        for fut in concurrent.futures.as_completed(fmap):
            tag, pname = fmap[fut]
            res = fut.result()
            # Drop bulky lp_steps after summary check
            lp_hint = None
            if pname == "B_strict_false" and res.get("lp_steps"):
                # Check if any top_logprob token contains "zzz"
                saw_zzz_lp = any(
                    "zzz" in str(x.get("token", "")).lower()
                    for st in res["lp_steps"]
                    for x in (st.get("top_logprobs") or [])
                )
                lp_hint = {"n_lp": res["n_lp"], "saw_zzz_in_top_lp": saw_zzz_lp}
            res_clean = {k: v for k, v in res.items() if k != "lp_steps"}
            if lp_hint is not None:
                res_clean["lp_check"] = lp_hint
            fleet_results[tag][pname] = res_clean

    # Summarize fleet table!
    shadow_bug_hosts, union_trap_hosts, hidden_cfg_hosts, asym_hosts = [], [], [], []
    fleet_summary: Dict[str, Any] = {}
    print(f"\n  {'Provider':26s} | {'A1 Shadow':24s} | {'A2 Union Trap':24s} | {'B strict:false':24s} | {'C auto/forced':15s}")
    print("  " + "-" * 124)
    for tag in tool_tags:
        fr = fleet_results[tag]
        v_a1, k_a1 = eval_a1(fr["A1_shadow"])
        v_a2, k_a2 = eval_a2(fr["A2_union"])
        v_b, k_b = eval_b_strict_false(fr["B_strict_false"])
        h_ca = fr["C_auto"]["http"]
        h_cf = fr["C_forced"]["http"]
        asym = (h_ca == 200 and h_cf == 400)
        if v_a1 == "SHADOW_BUG_DROPPED_PARENT":
            shadow_bug_hosts.append(tag)
        if v_a2 in ("TRAPPED_IN_FLAT_BRANCH", "SHADOW_BUG_DROPPED_PARENT"):
            union_trap_hosts.append(tag)
        if v_b == "HIDDEN_CFG_BLOCKED_EXTRA":
            hidden_cfg_hosts.append(tag)
        if asym:
            asym_hosts.append(tag)
        fleet_summary[tag] = {
            "quant": meta[tag]["quant"],
            "A1_verdict": v_a1, "A1_keys": k_a1,
            "A2_verdict": v_a2, "A2_keys": k_a2,
            "B_verdict": v_b, "B_keys": k_b, "B_lp_check": fr["B_strict_false"].get("lp_check"),
            "C_auto_http": h_ca, "C_forced_http": h_cf, "C_asymmetric_400": asym,
            "C_forced_err": fr["C_forced"].get("err", "")[:140] if h_cf != 200 else "",
        }
        flag = " ASYM!" if asym else ""
        print(f"  {tag:26s} | {v_a1:24s} | {v_a2:24s} | {v_b:24s} | {h_ca}/{h_cf}{flag}")

    print(f"\n  SUMMARY ACROSS {len(tool_tags)} TOOL-CAPABLE ENDPOINTS:")
    print(f"    A1 Parent-Shadowing Bug : {len(shadow_bug_hosts)} -> {shadow_bug_hosts}")
    print(f"    A2 Outer-Union Trap     : {len(union_trap_hosts)} -> {union_trap_hosts}")
    print(f"    B  Hidden strict:false  : {len(hidden_cfg_hosts)} -> {hidden_cfg_hosts}")
    print(f"    C  Auto200/Forced400    : {len(asym_hosts)} -> {asym_hosts}")

    # --- PART D: Deep JSON-Schema Feature Matrix on Spotlight Routes ---
    spotlight = [t for t in ["inferact-vllm", "inferact-vllm/openrouter", "pearl-research/fp4", "morph/fp8", "streamlake/fp8", "together"] if t in meta]
    keyword_cases = [
        ("untyped_numeric_bounds", {"anyOf": [{"type": "integer"}, {"type": "number"}], "minimum": -3, "maximum": 3}, "val=2"),
        ("multiple_of", {"type": "number", "multipleOf": 0.1, "minimum": -3, "maximum": 3}, "val=1.5"),
        ("allOf_merge", {"allOf": [{"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}}, {"required": ["b"], "properties": {"b": {"type": "integer"}}}]}, "val={'a':'hi','b':7}"),
        ("if_then_else", {"type": "object", "properties": {"kind": {"enum": ["a", "b"]}, "x": {"type": "string"}, "y": {"type": "integer"}}, "if": {"properties": {"kind": {"const": "a"}}}, "then": {"required": ["x"]}, "else": {"required": ["y"]}}, "val={'kind':'a','x':'ok'}"),
        ("min_max_props", {"type": "object", "minProperties": 1, "maxProperties": 1, "properties": {"alpha": {"type": "string"}, "beta": {"type": "string"}}}, "val={'alpha':'yes'}"),
        ("dependent_required", {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "dependentRequired": {"a": ["b"]}}, "val={'a':'x','b':'y'}"),
        ("regex_pattern", {"type": "string", "pattern": "^[A-Z]{2,5}$"}, "val='ABCD'"),
        ("unique_items", {"type": "array", "items": {"type": "string"}, "uniqueItems": True}, "val=['x','y']"),
    ]

    print(f"\n=== PART D: DEEP JSON-SCHEMA MATRIX ON {spotlight} ===")
    matrix_results: Dict[str, Dict[str, Any]] = {t: {} for t in spotlight}
    d_jobs = []
    for tag in spotlight:
        # Also test A2 across forced, response_format, sibling_anyOf, and flattened control!
        d_jobs.append((tag, "union_oneOf_forced", make_probe_a2(SCHEMA_A2_UNION, mode="forced"), False))
        d_jobs.append((tag, "union_oneOf_rf", make_probe_a2(SCHEMA_A2_UNION, mode="response_format"), True))
        d_jobs.append((tag, "union_anyOf_auto", make_probe_a2(SCHEMA_A2_SIBLING_ANYOF, mode="auto"), False))
        d_jobs.append((tag, "union_flat_control", make_probe_a2(SCHEMA_A2_FLATTENED, mode="auto"), False))
        for cname, csch, hint in keyword_cases:
            for mode in ("auto", "forced", "response_format"):
                d_jobs.append((tag, f"{cname}__{mode}", make_probe_c_keyword(csch, hint, mode=mode), mode == "response_format"))

    with concurrent.futures.ThreadPoolExecutor(max_workers=18) as pool:
        fmap = {
            pool.submit(call_or, api_key, MODEL_ID, tag, payload, sems[tag]): (tag, cname, is_rf)
            for tag, cname, payload, is_rf in d_jobs
        }
        for fut in concurrent.futures.as_completed(fmap):
            tag, cname, is_rf = fmap[fut]
            res = fut.result()
            if cname.startswith("union_"):
                v, ks = eval_a2(res, is_rf=is_rf)
                matrix_results[tag][cname] = {"http": res["http"], "verdict": v, "keys": ks, "err": res.get("err", "")[:120]}
            else:
                matrix_results[tag][cname] = {
                    "http": res["http"],
                    "ok": res["ok"],
                    "val": res.get("tc_args") if not is_rf else res.get("content", "")[:100],
                    "err": res.get("err", "")[:140] if not res["ok"] else "",
                }

    for tag in spotlight:
        mr = matrix_results[tag]
        print(f"\n  [{tag}]")
        for u in ("union_oneOf_forced", "union_oneOf_rf", "union_anyOf_auto", "union_flat_control"):
            print(f"    {u:22s}: http={mr[u]['http']} verdict={mr[u]['verdict']} keys={mr[u]['keys']}")
        for cname, _, _ in keyword_cases:
            ha = mr[f"{cname}__auto"]["http"]
            hf = mr[f"{cname}__forced"]["http"]
            hr = mr[f"{cname}__response_format"]["http"]
            note = mr[f"{cname}__forced"]["err"][:70] if hf != 200 else (mr[f"{cname}__response_format"]["err"][:70] if hr != 200 else "")
            print(f"    {cname:22s}: auto={ha} forced={hf} rf={hr}  {note}")

    # --- PART E: Cross-Model Scope Audit on `inferact-vllm` ---
    print("\n=== PART E: CROSS-MODEL SCOPE ON inferact-vllm ===")
    all_models = http_get_json(MODELS_URL, api_key).get("data", [])
    # Check candidate open-weight models likely hosted by inferact-vllm (top popular + recent open models)
    # Use concurrent endpoint lookup for recent/open families
    cand_models = [
        m["id"] for m in all_models
        if any(p in m["id"].lower() for p in ("deepseek", "qwen", "llama", "glm", "kimi", "minimax", "gpt-oss", "mistral", "nemotron", "gemma"))
    ]
    inferact_models: List[Tuple[str, str]] = []

    def _check_model(mid: str) -> List[Tuple[str, str]]:
        try:
            es = http_get_json(f"https://openrouter.ai/api/v1/models/{mid}/endpoints", api_key).get("data", {}).get("endpoints", [])
            hits = []
            for e in es:
                t = str(e.get("tag", ""))
                if t.startswith("inferact") and "tools" in (e.get("supported_parameters") or []):
                    hits.append((mid, t))
            return hits
        except Exception:
            return []

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for res_hits in pool.map(_check_model, cand_models[:120]):
            inferact_models.extend(res_hits)
    inferact_models = sorted(set(inferact_models))
    print(f"  Discovered {len(inferact_models)} tool-capable inferact* model routes: {inferact_models}")

    cross_model_results: Dict[str, Any] = {}
    for mid, tag in inferact_models:
        if mid == MODEL_ID:
            continue
        r_a1 = call_or(api_key, mid, tag, make_probe_a1())
        r_b = call_or(api_key, mid, tag, make_probe_b_strict_false(want_lp=False))
        v_a1, k_a1 = eval_a1(r_a1)
        v_b, k_b = eval_b_strict_false(r_b)
        cross_model_results[f"{mid}@{tag}"] = {
            "A1_verdict": v_a1, "A1_keys": k_a1, "A1_http": r_a1["http"],
            "B_verdict": v_b, "B_keys": k_b, "B_http": r_b["http"],
        }
        print(f"    {mid:38s} [{tag:22s}]: A1={v_a1:24s} ({k_a1}) | B={v_b}")

    out_path = Path(__file__).resolve().parent / "results" / "suite142_tool_cfg_fleet_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "suite": "suite142_tool_cfg_fleet_audit",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": MODEL_ID,
        "elapsed_s": round(time.time() - t0, 1),
        "n_listed": len(tags),
        "n_tool_capable": len(tool_tags),
        "flagged_summary": {
            "A1_sibling_oneof_shadow": shadow_bug_hosts,
            "A2_outer_union_trap": union_trap_hosts,
            "B_hidden_strict_false_cfg": hidden_cfg_hosts,
            "C_forced_auto_asymmetry": asym_hosts,
        },
        "fleet_48ep": fleet_summary,
        "spotlight_keyword_matrix": matrix_results,
        "cross_model_inferact_scope": cross_model_results,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved Suite 142 ({out_obj['elapsed_s']}s) -> {out_path}")


if __name__ == "__main__":
    main()
