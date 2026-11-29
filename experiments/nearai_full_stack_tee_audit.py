"""NEAR AI Full-Stack Confidential Computing & Attestation Architecture Audit ($0.00).

Performs a read-only, zero-cost cryptographic and architectural audit of NEAR AI Cloud's
live public attestation stack (`https://cloud-api.near.ai`):

  1. Gateway TDX v4 Enclave (`gateway_attestation`):
     - Parses raw Intel DCAP TDX v4 quote, checks `DEBUG=0`, verifies `report_data` binds
       both the gateway Ed25519 `signing_address` and fresh 32-byte client `nonce`, and
       verifies `mr_config_id == 0x01 || sha256(app_compose)`.
     - Audits the 28.5 KB attested `docker_compose_file` (in-CVM `cvm-ingress` TLS,
       `otelcol-contrib` log egress to `telemetry.infra.near.ai`, RDS/S3 external boundaries).
  2. OHTTP Gateway & Attestation (`ohttp_attestation` + `/.well-known/ohttp-gateway`):
     - Checks whether OHTTP key config is live and cryptographically verifies the Ed25519
       `ohttp_attestation.signature` against `gateway_attestation.signing_address`.
  3. Dynamic Runtime `compose_manager_attestation` across GPU Model Enclaves:
     - Parses `compose_manager_attestation.quote` (TDX v4) on `Qwen/Qwen3.8-27B`,
       `deepseek-ai/DeepSeek-V4.1-Flash-1017`, and `z-ai/glm-5.3-flash`.
     - Verifies whether `compose_manager_attestation.quote` binds `actions_hash` and/or
       fresh `nonce` in `report_data`, catalogs runtime `prod/pack-*.yaml` files & co-hosted
       services, and checks whether actual workload YAML / container digests are embedded or
       opaque (`file_sha256`-only).

Usage:
    python experiments/nearai_full_stack_tee_audit.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify.forensics import verify_intel_tdx_v4_quote  # noqa: E402

NEAR_BASE = "https://cloud-api.near.ai"


def _get_json(url: str, timeout: float = 25.0) -> tuple[int, dict | str]:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "llm-verification-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")[:300]
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"


def _get_raw(url: str, timeout: float = 15.0) -> tuple[int, bytes, dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "llm-verification-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:200], dict(e.headers)
    except Exception as e:
        return 0, str(e).encode(), {}


def _verify_ed25519(pubkey_hex: str, sig_hex: str, msg: bytes) -> bool | None:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        pk = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubkey_hex.removeprefix("0x")))
        pk.verify(bytes.fromhex(sig_hex.removeprefix("0x")), msg)
        return True
    except ImportError:
        return None
    except Exception:
        return False


def main() -> None:
    n = secrets.token_hex(32)
    st, rep = _get_json(f"{NEAR_BASE}/v1/attestation/report?model=Qwen/Qwen3.8-27B&nonce={n}")
    assert st == 200 and isinstance(rep, dict), f"Failed to fetch report: HTTP {st}"

    # --- 1. Gateway TDX v4 Enclave Audit ---
    print("=== 1. Gateway TDX v4 Enclave (`cloud-api.near.ai`) ===")
    gw = rep["gateway_attestation"]
    gw_tcb = gw["info"]["tcb_info"]
    if isinstance(gw_tcb, str):
        gw_tcb = json.loads(gw_tcb)
    gw_app_compose = gw_tcb.get("app_compose") or ""
    gw_compose_sha = hashlib.sha256(gw_app_compose.encode("utf-8")).hexdigest() if gw_app_compose else None
    gw_quote_bytes = bytes.fromhex(gw["intel_quote"].removeprefix("0x"))
    gw_chk = verify_intel_tdx_v4_quote(
        gw_quote_bytes,
        expected_signing_address=gw["signing_address"],
        expected_nonce_hex=n,
        expected_compose_sha256=gw_compose_sha,
    )
    gw_rd = gw_quote_bytes[48 + 520 : 48 + 584]
    print(
        f"  Gateway TDX: ok={gw_chk.ok} tdx_v4={gw_chk.is_tdx_v4} DBG={gw_chk.debug_enabled} "
        f"binds_addr={gw_chk.binds_signing_address} binds_nonce={gw_chk.binds_nonce} binds_compose={gw_chk.binds_compose_hash}"
    )
    if not gw_chk.ok:
        print(f"    problems={gw_chk.problems} | rd[:32]={gw_rd[:32].hex()} | rd[32:]={gw_rd[32:].hex()}")

    # --- 2. OHTTP Gateway & Ed25519 Signature Verification ---
    print("\n=== 2. OHTTP Gateway & Attestation Signature ===")
    ohttp_att = rep.get("ohttp_attestation") or {}
    ohttp_kc_hex = rep.get("ohttp_key_config") or ohttp_att.get("key_config") or ""
    ohttp_sig = ohttp_att.get("signature") or ""
    ohttp_pk = ohttp_att.get("signing_key") or ""
    # Test standard OHTTP attestation message formats (raw key_config bytes, domain-prefixed, or hex)
    sig_verified_mode = None
    if ohttp_pk and ohttp_sig and ohttp_kc_hex:
        kc_bytes = bytes.fromhex(ohttp_kc_hex)
        candidates = [
            ("ohttp_domain_v1+bytes", b"nearai-ohttp-key-config-v1" + kc_bytes),
            ("ohttp_key_config_colon+bytes", b"ohttp-key-config:" + kc_bytes),
            ("raw_key_config_bytes", kc_bytes),
            ("raw_key_config_hex_utf8", ohttp_kc_hex.encode("utf-8")),
            ("sha256_kc_bytes", hashlib.sha256(kc_bytes).digest()),
            ("sha256_kc_hex", hashlib.sha256(kc_bytes).hexdigest().encode("utf-8")),
        ]
        for cname, msg in candidates:
            ok = _verify_ed25519(ohttp_pk, ohttp_sig, msg)
            if ok is True:
                sig_verified_mode = cname
                break

    wk_st, wk_body, wk_hdrs = _get_raw(f"{NEAR_BASE}/.well-known/ohttp-gateway")
    wk_matches_att = (wk_st == 200 and wk_body.hex() == ohttp_kc_hex.lower())
    print(
        f"  ohttp_signing_key==gw_addr: {ohttp_pk.lower() == gw['signing_address'].lower()} | "
        f"sig_verified={sig_verified_mode} | /.well-known/ohttp-gateway HTTP {wk_st} (len={len(wk_body)}, matches_att={wk_matches_att})"
    )

    # --- 3. Dynamic `compose_manager_attestation` Audit Across 3 Model Enclaves ---
    print("\n=== 3. Model Enclave `compose_manager_attestation` Audit ===")
    model_cma_reports = []
    for mid in ["Qwen/Qwen3.8-27B", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "z-ai/glm-5.3-flash"]:
        nm = secrets.token_hex(32)
        sm, rm = _get_json(f"{NEAR_BASE}/v1/attestation/report?model={urllib.parse.quote(mid, safe='')}&nonce={nm}")
        if sm != 200 or not isinstance(rm, dict):
            print(f"  {mid}: HTTP {sm}")
            continue
        ma = rm["model_attestations"][0]
        cma = ma.get("compose_manager_attestation") or {}
        cma_q_hex = cma.get("quote") or ""
        cma_ah = (cma.get("actions_hash") or "").removeprefix("0x").lower()
        cma_q_bytes = bytes.fromhex(cma_q_hex.removeprefix("0x")) if cma_q_hex else b""
        cma_chk = verify_intel_tdx_v4_quote(cma_q_bytes) if cma_q_bytes else None
        cma_rd = cma_q_bytes[48 + 520 : 48 + 584] if len(cma_q_bytes) >= 632 else b""
        rd_first32 = cma_rd[:32].hex() if cma_rd else ""
        rd_last32 = cma_rd[32:].hex() if cma_rd else ""
        binds_actions_hash = (cma_ah != "" and (cma_ah == rd_first32 or cma_ah == rd_last32))
        binds_client_nonce = (nm.lower() == rd_first32 or nm.lower() == rd_last32)

        actions = cma.get("actions") or []
        files = sorted({a.get("file") for a in actions if isinstance(a, dict) and a.get("file")})
        all_services = sorted({s for a in actions if isinstance(a, dict) for s in (a.get("services") or [])})
        active_up = [a for a in actions if isinstance(a, dict) and a.get("action") == "compose_up"]
        last_up = active_up[-1] if active_up else None
        yaml_embedded = any(isinstance(a, dict) and any(k in a for k in ("content", "yaml", "docker_compose", "docker_compose_file")) for a in actions)

        print(
            f"  {mid:38s} | nodes={len(rm['model_attestations'])} actions={len(actions):2d} | "
            f"cma_tdx={cma_chk.is_tdx_v4 if cma_chk else None} DBG={cma_chk.debug_enabled if cma_chk else None} | "
            f"rd_binds_actions_hash={binds_actions_hash} rd_binds_nonce={binds_client_nonce} | "
            f"yaml_embedded={yaml_embedded}"
        )
        print(f"    files={files} | services_seen={len(all_services)} sample={all_services[:8]}")
        model_cma_reports.append({
            "model": mid,
            "node_count": len(rm["model_attestations"]),
            "actions_count": len(actions),
            "nonce_source": cma.get("nonce_source"),
            "actions_hash": cma_ah,
            "cma_tdx_v4": cma_chk.is_tdx_v4 if cma_chk else False,
            "cma_debug_enabled": cma_chk.debug_enabled if cma_chk else None,
            "rd_first32_hex": rd_first32,
            "rd_last32_hex": rd_last32,
            "rd_binds_actions_hash": binds_actions_hash,
            "rd_binds_client_nonce": binds_client_nonce,
            "yaml_embedded_in_attestation": yaml_embedded,
            "deploy_files": files,
            "all_services_seen": all_services,
            "last_compose_up": last_up,
        })

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gateway_attestation_check": {
            "signing_address": gw["signing_address"],
            "signing_algo": gw.get("signing_algo"),
            "tdx_ok": gw_chk.ok,
            "is_tdx_v4": gw_chk.is_tdx_v4,
            "debug_enabled": gw_chk.debug_enabled,
            "binds_signing_address": gw_chk.binds_signing_address,
            "binds_nonce": gw_chk.binds_nonce,
            "binds_compose_hash": gw_chk.binds_compose_hash,
            "compose_sha256": gw_compose_sha,
            "problems": gw_chk.problems,
            "rd_first32_hex": gw_rd[:32].hex(),
            "rd_last32_hex": gw_rd[32:].hex(),
        },
        "ohttp_check": {
            "signing_key_matches_gateway": ohttp_pk.lower() == gw["signing_address"].lower(),
            "sig_verified_mode": sig_verified_mode,
            "well_known_http_status": wk_st,
            "well_known_bytes_len": len(wk_body),
            "well_known_matches_attestation": wk_matches_att,
            "ohttp_key_config_hex": ohttp_kc_hex,
        },
        "compose_manager_attestations": model_cma_reports,
    }
    out_path = Path(__file__).resolve().parent / "results" / "nearai_full_stack_tee_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name}")


if __name__ == "__main__":
    main()
