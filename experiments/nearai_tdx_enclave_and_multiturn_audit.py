"""NEAR AI Live Binary Intel TDX v4 Quote, Attested Compose & Multi-Turn Assistant-KV Audit.

Part 1 (Zero-cost public cryptographic audit of `https://cloud-api.near.ai`):
  - Fetches live `/v1/model/list` and probes `/v1/attestation/report?model=X&nonce=N` across
    NEAR-owned TEE models, `attested/chutes`, and `attested/tinfoil` models.
  - Parses raw Intel TDX v4 binary quotes locally (header version, tee_type=0x81,
    `td_attributes` DEBUG bit, `mr_td`, `mr_config_id`, `rtmr0..3`, and 64-byte `report_data`).
  - Cryptographically verifies:
      (a) `report_data[0:32] == signing_address_bytes.ljust(32, b'\\x00')`
      (b) `report_data[32:64] == fresh_nonce` across TWO distinct 32-byte nonces (proving live
          hardware quote freshness, not a static/replayed quote!)
      (c) `mr_config_id` binds `0x01 || sha256(app_compose)`
      (d) Inspects the attested public `docker_compose_file` for engine versions, prefix-caching
          flags, and replica/affinity settings, plus GPU evidence count & nonce binding.

Part 2 (Live OpenRouter NEAR AI Multi-Turn Assistant-Turn KV Retention & Defense Check):
  - Tests whether a 2-turn conversation (`[user_1, assistant_1, user_2]`) on `near-ai/fp8`
    (`qwen/qwen3.8-27b`) caches the **assistant's confidential turn** in shared GPU HBM across
    distinct `user` IDs, and verifies that a leading 128-bit nonce in Turn 1 reduces multi-turn
    assistant-turn KV bleed to `0.0%`.

Usage:
    python experiments/nearai_tdx_enclave_and_multiturn_audit.py
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import random
import re
import secrets
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

NEAR_BASE = "https://cloud-api.near.ai"


def parse_intel_tdx_v4_quote(quote_hex: str) -> dict:
    """Parse an Intel DCAP TDX v4 binary quote locally (zero external network calls)."""
    raw = bytes.fromhex(quote_hex.removeprefix("0x").strip())
    if len(raw) < 632:
        return {"ok": False, "error": f"quote too short ({len(raw)} bytes)"}
    version, att_key_type, tee_type = struct.unpack_from("<HHI", raw, 0)
    # TD Report 1.0 body starts at offset 48 (584 bytes -> ends at 632)
    off = 48
    tee_tcb_svn = raw[off : off + 16].hex()
    mr_seam = raw[off + 16 : off + 64].hex()
    td_attributes = struct.unpack_from("<Q", raw, off + 120)[0]
    debug_enabled = bool(td_attributes & 1)
    xfam = struct.unpack_from("<Q", raw, off + 128)[0]
    mr_td = raw[off + 136 : off + 184].hex()
    mr_config_id = raw[off + 184 : off + 232].hex()
    mr_owner = raw[off + 232 : off + 280].hex()
    rtmr0 = raw[off + 328 : off + 376].hex()
    rtmr1 = raw[off + 376 : off + 424].hex()
    rtmr2 = raw[off + 424 : off + 472].hex()
    rtmr3 = raw[off + 472 : off + 520].hex()
    report_data = raw[off + 520 : off + 584]  # 64 bytes
    return {
        "ok": True,
        "quote_bytes": len(raw),
        "version": version,
        "att_key_type": att_key_type,
        "tee_type_hex": f"0x{tee_type:08x}",
        "is_tdx": version == 4 and tee_type == 0x81,
        "td_attributes_hex": f"0x{td_attributes:016x}",
        "debug_enabled": debug_enabled,
        "xfam_hex": f"0x{xfam:016x}",
        "mr_td": mr_td,
        "mr_config_id": mr_config_id,
        "mr_owner": mr_owner,
        "rtmr0": rtmr0,
        "rtmr1": rtmr1,
        "rtmr2": rtmr2,
        "rtmr3": rtmr3,
        "report_data_first32_hex": report_data[:32].hex(),
        "report_data_last32_hex": report_data[32:].hex(),
    }


def _http_get_json(url: str, timeout: float = 25.0) -> tuple[int, dict | str]:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "llm-verification-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")[:300]
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"


def _extract_compose_summary(att: dict) -> dict:
    info = att.get("info") or {}
    tcb = info.get("tcb_info") or {}
    if isinstance(tcb, str):
        try:
            tcb = json.loads(tcb)
        except Exception:
            tcb = {}
    app_compose = tcb.get("app_compose")
    if not app_compose:
        return {"present": False}
    compose_sha256 = hashlib.sha256(app_compose.encode("utf-8")).hexdigest()
    dc = ""
    try:
        dc = json.loads(app_compose).get("docker_compose_file") or ""
    except Exception:
        dc = str(app_compose)

    images = sorted(set(re.findall(r"image:\s*([^\s\"']+)", dc)))
    flags = sorted(set(re.findall(r"--(?:enable-prefix-caching|disable-prefix-caching|prefix-caching|data-parallel-size|tensor-parallel-size|kv-cache-dtype|max-model-len|quantization)[^\s\"']*(?:\s+[^\s\"'-][^\s\"']*)?", dc)))
    env_hints = sorted(set(re.findall(r"(?:VLLM_PROXY_[A-Z0-9_]+|CACHE_SALT[A-Z0-9_]*|AFFINITY[A-Z0-9_]*|DATA_PARALLEL[A-Z0-9_]*)=[^\s\"'\n]+", dc)))
    return {
        "present": True,
        "app_compose_sha256": compose_sha256,
        "docker_compose_len": len(dc),
        "images": images[:10],
        "engine_flags": flags[:20],
        "proxy_env_hints": env_hints[:20],
    }


def audit_nearai_attestations() -> dict:
    print("=== 1. Live NEAR AI Binary Intel TDX v4 Quote, Freshness & Compose Audit ===")
    st, ml = _http_get_json(f"{NEAR_BASE}/v1/model/list")
    models_raw = (ml.get("models") or ml.get("data") or []) if isinstance(ml, dict) else []
    model_ids = []
    for m in models_raw:
        mid = m.get("modelId") or m.get("id") or m.get("model")
        if mid:
            model_ids.append(mid)
    print(f"  Catalog HTTP {st}: {len(model_ids)} models found")

    # Pick key NEAR-native + Chutes/third-party TEE models across the live catalog
    priority_models = [
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen3.8-27B-abliterated",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "deepseek/deepseek-v4.1-flash-1017",
        "z-ai/glm-5.3-flash",
        "deepseek/deepseek-v3.2",
        "moonshotai/kimi-k3",
        "moonshotai/kimi-k2.6",
    ]
    selected = [m for m in priority_models if m in model_ids]
    if not selected:
        selected = model_ids[:8]

    results = []
    enclave_map: dict[str, list[str]] = {}
    for mid in selected:
        n1 = secrets.token_hex(32)
        u1 = f"{NEAR_BASE}/v1/attestation/report?model={urllib.parse.quote(mid, safe='')}&nonce={n1}"
        s1, r1 = _http_get_json(u1)
        if s1 != 200 or not isinstance(r1, dict):
            print(f"  {mid:44s} | HTTP {s1} ({str(r1)[:70]})")
            results.append({"model": mid, "http_status": s1, "ok": False, "error": str(r1)[:160]})
            continue

        atts = r1.get("model_attestations") or r1.get("all_attestations") or ([r1] if r1.get("intel_quote") else [])
        gw = r1.get("gateway_attestation")
        gw_parsed = parse_intel_tdx_v4_quote(gw.get("intel_quote") or "") if isinstance(gw, dict) and gw.get("intel_quote") else None
        if not atts:
            print(f"  {mid:44s} | NO model_attestations! (gw_tdx={gw_parsed.get('is_tdx') if gw_parsed else None})")
            results.append({
                "model": mid,
                "http_status": s1,
                "ok": True,
                "node_count": 0,
                "gateway_tdx": gw_parsed,
                "note": "no model_attestations returned",
            })
            continue
        att = atts[0]
        upstream_provider = att.get("provider") or "near-native"
        sig_addr = att.get("signing_address") or att.get("instance_id") or ""
        sig_algo = (att.get("signing_algo") or ("chutes-sek8s" if att.get("quote_b64") else "ecdsa")).lower()
        iq = att.get("intel_quote") or ""
        if not iq and att.get("quote_b64"):
            try:
                iq = base64.b64decode(att["quote_b64"]).hex()
            except Exception:
                iq = ""
        parsed = parse_intel_tdx_v4_quote(iq) if iq else {"ok": False, "error": "missing intel_quote/quote_b64"}

        # Check address & nonce binding in raw binary TDX report_data
        binds_addr = False
        binds_n1 = False
        reported_nonce_matches_n1 = None
        if parsed.get("ok"):
            rd_full = parsed["report_data_first32_hex"] + parsed["report_data_last32_hex"]
            if att.get("signing_address"):
                addr_bytes = bytes.fromhex(att["signing_address"].removeprefix("0x"))
                binds_addr = parsed["report_data_first32_hex"] == addr_bytes.ljust(32, b"\x00").hex()
            binds_n1 = (n1.lower() in rd_full.lower())
            rep_n = att.get("nonce") or att.get("request_nonce")
            if rep_n:
                reported_nonce_matches_n1 = str(rep_n).lower() == n1.lower()

        # Check compose hash binding to mr_config_id
        comp = _extract_compose_summary(att)
        mr_config_matches = False
        if parsed.get("ok") and comp.get("present"):
            expected_prefix = "01" + comp["app_compose_sha256"]
            mr_config_matches = parsed["mr_config_id"].lower().startswith(expected_prefix.lower())

        # Check NVIDIA GPU payload nonce & GPU count
        nv_raw = att.get("nvidia_payload") or att.get("gpu_evidence")
        nv_info = {"present": False}
        if nv_raw:
            try:
                nv = json.loads(nv_raw) if isinstance(nv_raw, str) else nv_raw
                if isinstance(nv, list):
                    nv_info = {"present": True, "arch": att.get("measurement_config"), "gpu_count": len(nv), "gpu_verdict": att.get("gpu_verdict")}
                else:
                    ev_list = nv.get("evidence_list") or []
                    nv_info = {
                        "present": True,
                        "arch": nv.get("arch"),
                        "gpu_count": len(ev_list),
                        "nonce_matches_n1": str(nv.get("nonce") or "").lower() == n1.lower(),
                    }
            except Exception as e:
                nv_info = {"present": True, "parse_error": str(e)}

        # Second fresh nonce check on up to 6 TDX-bearing models to verify live hardware quote freshness!
        binds_n2 = None
        same_addr_on_n2 = None
        if parsed.get("ok") and sum(1 for x in results if x.get("binds_n2") is not None) < 6:
            n2 = secrets.token_hex(32)
            u2 = f"{NEAR_BASE}/v1/attestation/report?model={urllib.parse.quote(mid, safe='')}&nonce={n2}"
            s2, r2 = _http_get_json(u2)
            if s2 == 200 and isinstance(r2, dict):
                atts2 = r2.get("model_attestations") or r2.get("all_attestations") or [r2]
                att2 = atts2[0]
                iq2 = att2.get("intel_quote") or (base64.b64decode(att2["quote_b64"]).hex() if att2.get("quote_b64") else "")
                p2 = parse_intel_tdx_v4_quote(iq2) if iq2 else {"ok": False}
                if p2.get("ok"):
                    rd2 = p2["report_data_first32_hex"] + p2["report_data_last32_hex"]
                    binds_n2 = (n2.lower() in rd2.lower())
                    sig2 = att2.get("signing_address") or att2.get("instance_id") or ""
                    same_addr_on_n2 = sig2.lower() == sig_addr.lower()

        if sig_addr:
            enclave_map.setdefault(sig_addr.lower(), []).append(mid)

        print(
            f"  {mid:40s} [{upstream_provider:11s}] | TDX={parsed.get('is_tdx')} DBG={parsed.get('debug_enabled')} "
            f"addr={binds_addr} n1={binds_n1} n2={binds_n2} repN={reported_nonce_matches_n1} mrCfg={mr_config_matches} "
            f"gpus={nv_info.get('gpu_count')} nodes={len(atts)} id={sig_addr[:12]}"
        )
        results.append({
            "model": mid,
            "upstream_provider": upstream_provider,
            "http_status": s1,
            "ok": True,
            "node_count": len(atts),
            "signing_address_or_instance": sig_addr,
            "signing_algo": sig_algo,
            "tdx": parsed,
            "binds_address": binds_addr,
            "binds_n1": binds_n1,
            "binds_n2": binds_n2,
            "reported_nonce_matches_n1": reported_nonce_matches_n1,
            "same_id_on_n2": same_addr_on_n2,
            "mr_config_matches_compose": mr_config_matches,
            "compose_summary": comp,
            "nvidia": nv_info,
        })

    shared_signers = {k: v for k, v in enclave_map.items() if len(v) > 1}
    print(f"  Shared signing_address across models: {len(shared_signers)}")
    for k, v in shared_signers.items():
        print(f"    {k[:18]}... -> {v}")
    return {"catalog_count": len(model_ids), "audited_models": results, "shared_signing_addresses": shared_signers}


def _make_turn_block(nonce: str, label: str, n_lines: int) -> str:
    rng = random.Random(f"{label}-{nonce}")
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== {label} {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"k={i:03d} ref={nonce} sig={rng.getrandbits(32):08x} "
            f"a={rng.choice(words)}-{rng.randint(100,999)} b={rng.choice(words)}:{rng.randint(1000,9999)}"
        )
    return "\n".join(lines)


def _or_call(messages: list[dict], user_id: str) -> dict:
    body = {
        "model": "qwen/qwen3.8-27b",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 4,
        "reasoning": {"enabled": False},
        "user": user_id,
        "usage": {"include": True},
        "provider": {"order": ["near-ai/fp8"], "allow_fallbacks": False},
    }
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=30)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        return {"ok": False, "err": r["error"].get("status"), "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    c = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {"ok": True, "pt": pt, "cached": c, "pct": round(100.0 * c / max(1, pt), 1) if pt else 0.0, "ms": ms, "cost": float(u.get("cost") or 0.0)}


def audit_multiturn_assistant_kv_bleed() -> dict:
    """Measure whether the ASSISTANT turn in a 2-turn chat is cached across distinct `user` IDs
    on NEAR AI TEE, and verify that a leading 128-bit nonce in Turn 1 drops assistant-turn bleed to 0%."""
    print("\n=== 2. NEAR AI Multi-Turn Assistant-Output KV Retention & Leading-Nonce Defense ===")
    cost = 0.0

    # Experiment A: Unprotected multi-turn (`user_1` ~1,200 tok + `assistant_1` ~1,600 tok + `user_2` ~40 tok)
    n_a = secrets.token_hex(8)
    u1_text = _make_turn_block(n_a, "USER_TURN_1", 34)
    asst_text = _make_turn_block(n_a, "CONFIDENTIAL_ASSISTANT_REPLY", 46)
    asst_diff = _make_turn_block(secrets.token_hex(8), "DIFFERENT_ASSISTANT_REPLY", 46)

    msgs_alice = [
        {"role": "user", "content": u1_text},
        {"role": "assistant", "content": asst_text},
        {"role": "user", "content": "Acknowledge with OK."},
    ]
    msgs_bob_same_asst = [
        {"role": "user", "content": u1_text},
        {"role": "assistant", "content": asst_text},
        {"role": "user", "content": "Confirm with OK."},
    ]
    msgs_bob_diff_asst = [
        {"role": "user", "content": u1_text},
        {"role": "assistant", "content": asst_diff},
        {"role": "user", "content": "Confirm with OK."},
    ]

    ra = _or_call(msgs_alice, "alice-mt-1"); time.sleep(0.4)
    rb_same = _or_call(msgs_bob_same_asst, "bob-mt-same"); time.sleep(0.4)
    rb_diff = _or_call(msgs_bob_diff_asst, "bob-mt-diff"); time.sleep(0.4)
    cost += ra["cost"] + rb_same["cost"] + rb_diff["cost"]
    asst_delta = rb_same.get("cached", 0) - rb_diff.get("cached", 0)
    print(
        f"  Unprotected 2-turn | Alice cold={ra.get('cached')}/{ra.get('pt')} | "
        f"Bob same_asst={rb_same.get('cached')}/{rb_same.get('pt')} ({rb_same.get('pct')}%) | "
        f"Bob diff_asst={rb_diff.get('cached')}/{rb_diff.get('pt')} ({rb_diff.get('pct')}%) | "
        f"assistant-turn cached delta=+{asst_delta} tok!"
    )

    # Experiment B: Leading 128-bit nonce in Turn 1 (Alice nonce != Bob nonce)
    n_b = secrets.token_hex(8)
    u1_b = _make_turn_block(n_b, "USER_TURN_1", 34)
    asst_b = _make_turn_block(n_b, "CONFIDENTIAL_ASSISTANT_REPLY", 46)
    msgs_def_a = [
        {"role": "user", "content": f"[session:{secrets.token_hex(16)}]\n{u1_b}"},
        {"role": "assistant", "content": asst_b},
        {"role": "user", "content": "Acknowledge with OK."},
    ]
    msgs_def_b = [
        {"role": "user", "content": f"[session:{secrets.token_hex(16)}]\n{u1_b}"},
        {"role": "assistant", "content": asst_b},
        {"role": "user", "content": "Confirm with OK."},
    ]
    rd_a = _or_call(msgs_def_a, "alice-mt-def"); time.sleep(0.4)
    rd_b = _or_call(msgs_def_b, "bob-mt-def")
    cost += rd_a["cost"] + rd_b["cost"]
    print(
        f"  Leading-nonce def  | Alice cold={rd_a.get('cached')}/{rd_a.get('pt')} | "
        f"Bob probe={rd_b.get('cached')}/{rd_b.get('pt')} ({rd_b.get('pct')}%)"
    )

    return {
        "cost_usd": round(cost, 6),
        "unprotected": {
            "alice_cold": ra,
            "bob_same_assistant": rb_same,
            "bob_diff_assistant": rb_diff,
            "assistant_turn_cached_delta_tokens": asst_delta,
            "assistant_turn_bleed_proven": bool(rb_same.get("ok") and rb_diff.get("ok") and asst_delta >= 1000),
        },
        "leading_nonce_defense": {
            "alice_cold": rd_a,
            "bob_probe": rd_b,
            "eliminated": bool(rd_b.get("ok") and rd_b.get("cached", 0) == 0),
        },
    }


def main() -> None:
    u0 = openrouter.usage_usd()
    att_report = audit_nearai_attestations()
    mt_report = audit_multiturn_assistant_kv_bleed()
    u1 = openrouter.usage_usd()

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "attestation_tdx_audit": att_report,
        "multiturn_assistant_kv_audit": mt_report,
    }
    out_path = Path(__file__).resolve().parent / "results" / "nearai_tdx_enclave_and_multiturn_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name}")


if __name__ == "__main__":
    main()
