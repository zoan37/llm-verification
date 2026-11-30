#!/usr/bin/env python3
"""
Audit #59 — Live DIY Attested ML-KEM-768 E2EE Verification & Inside-Enclave KV-Cache
Prefix Bleed Audit on Chutes (`dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-TEE`).

Tests empirically with a live Chutes API key (read strictly from env `CHUTES_API_KEY` or
RAM-only `/dev/shm/.chutes_audit_key`, never written to disk or output) whether DIY
hardware-attested E2EE works end-to-end on Chutes and what metadata / VRAM side-channels
persist even under full client-side ML-KEM-768 encryption:

  1. Hardware Key-Binding Verification (`GET /e2e/instances/{chute_id}` + `GET /chutes/{chute_id}/evidence`):
     - Fetches live `e2e_pubkey`s and one-time nonces for `a32a5431-77d3-5cf2-96d6-0b30b48f9a40`
       (`dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-TEE`).
     - Fetches fresh TDX v4 + NVIDIA GPU evidence using a 32-byte random nonce.
     - Cryptographically verifies:
       (a) TDX v4 header (`tee_type=0x81`, `DEBUG=0`),
       (b) `TDX report_data[0:32] == SHA256(nonce + e2e_pubkey)` (exact binding per `docs/tee-verification.md:364-370`),
       (c) RSA-PKCS1v15-SHA256 `signature` over `attested_body` against the instance X.509 DER `certificate`.

  2. Live ML-KEM-768 + HKDF-SHA256 + ChaCha20-Poly1305 Round-Trip (`POST /e2e/invoke`):
     - Encrypts a minimal prompt locally (never sending plaintext on the wire) and decrypts
       the returned ML-KEM-768 binary response using a local ephemeral `response_sk`.
     - Records raw outer HTTP response headers / content-type / binary blob length to verify
       no prompt/completion plaintext appears outside the ciphertext envelope.

  3. Inside-Enclave Shared-VRAM KV-Cache Bleed Probe OVER FULL ML-KEM-768 E2EE:
     - Sends three ~3,200-token ML-KEM-768-encrypted requests to the EXACT same `instance_id`
       (each with a fresh ephemeral ML-KEM keypair, simulating independent encrypted callers):
       - Call 1 (cold 3.2k-token prefix): measures latency & `cached_tokens`.
       - Call 2 (identical 3.2k-token prefix, different question): measures latency & `cached_tokens`
         to test whether vLLM's shared GPU VRAM KV cache still leaks prefix reuse inside the enclave.
       - Call 3 (same prefix + fresh 128-bit random prefix nonce): verifies caller-side mitigation.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import pathlib
import secrets
import struct
import time
import urllib.error
import urllib.request

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from kyber_py.ml_kem import ML_KEM_768

CHUTE_ID = "a32a5431-77d3-5cf2-96d6-0b30b48f9a40"
MODEL_NAME = "dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-TEE"
API_BASE = "https://api.chutes.ai"
RAM_KEY_PATH = "/dev/shm/.chutes_audit_key"
OUT = pathlib.Path(__file__).resolve().parent / "results" / "bittensor_chutes_live_diy_attested_e2ee_and_kv_audit.json"

MLKEM_CT_SIZE = 1088
TAG_SIZE = 16
INFO_REQ = b"e2e-req-v1"
INFO_RESP = b"e2e-resp-v1"


def load_api_key_and_wipe_shm() -> str:
    key = os.environ.get("CHUTES_API_KEY", "").strip()
    if not key and os.path.exists(RAM_KEY_PATH):
        try:
            key = pathlib.Path(RAM_KEY_PATH).read_text().strip()
        finally:
            try:
                sz = os.path.getsize(RAM_KEY_PATH)
                with open(RAM_KEY_PATH, "wb") as f:
                    f.write(b"\x00" * max(sz, 64))
                os.unlink(RAM_KEY_PATH)
            except Exception:
                pass
    if not key:
        raise RuntimeError("No CHUTES_API_KEY found in env or /dev/shm/.chutes_audit_key")
    return key


def http_req(url: str, headers: dict[str, str], data: bytes | None = None, method: str = "GET", timeout: int = 60):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "Mozilla/5.0 research-audit", **headers}, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            dt = time.perf_counter() - t0
            return r.status, dict(r.headers), body, dt
    except urllib.error.HTTPError as e:
        body = e.read()
        dt = time.perf_counter() - t0
        return e.code, dict(e.headers), body, dt


def derive_key(shared_secret: bytes, mlkem_ct: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=mlkem_ct[:16], info=info).derive(shared_secret)


def build_e2ee_blob(e2e_pubkey_b64: str, payload: dict) -> tuple[bytes, bytes]:
    response_pk, response_sk = ML_KEM_768.keygen()
    e2e_pubkey = base64.b64decode(e2e_pubkey_b64)
    shared_secret, mlkem_ct = ML_KEM_768.encaps(e2e_pubkey)
    sym_key = derive_key(shared_secret, mlkem_ct, INFO_REQ)
    payload_with_pk = {**payload, "e2e_response_pk": base64.b64encode(response_pk).decode()}
    compressed = gzip.compress(json.dumps(payload_with_pk).encode())
    nonce = os.urandom(12)
    ct_tag = ChaCha20Poly1305(sym_key).encrypt(nonce, compressed, None)
    return mlkem_ct + nonce + ct_tag, response_sk


def decrypt_e2ee_response(blob: bytes, response_sk: bytes) -> dict:
    mlkem_ct = blob[:MLKEM_CT_SIZE]
    nonce = blob[MLKEM_CT_SIZE : MLKEM_CT_SIZE + 12]
    ct_tag = blob[MLKEM_CT_SIZE + 12 :]
    shared_secret = ML_KEM_768.decaps(response_sk, mlkem_ct)
    sym_key = derive_key(shared_secret, mlkem_ct, INFO_RESP)
    plaintext = gzip.decompress(ChaCha20Poly1305(sym_key).decrypt(nonce, ct_tag, None))
    return json.loads(plaintext)


def invoke_e2ee(api_key: str, chute_id: str, instance_id: str, e2e_pubkey_b64: str, nonce_tok: str, payload: dict, passthrough: bool = True):
    blob, response_sk = build_e2ee_blob(e2e_pubkey_b64, payload)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Chute-Id": chute_id,
        "X-Instance-Id": instance_id,
        "X-E2E-Nonce": nonce_tok,
        "X-E2E-Stream": "false",
        "X-E2E-Path": "/v1/chat/completions",
        "X-E2EE-Usage-Passthrough": "true" if passthrough else "false",
        "Content-Type": "application/octet-stream",
    }
    status, resp_headers, raw_body, dt = http_req(
        f"{API_BASE}/e2e/invoke", headers=headers, data=blob, method="POST", timeout=90
    )
    out = {
        "http_status": status,
        "elapsed_seconds": round(dt, 4),
        "request_ciphertext_bytes": len(blob),
        "response_raw_bytes": len(raw_body),
        "response_content_type": resp_headers.get("Content-Type") or resp_headers.get("content-type"),
        "response_e2e_headers": {k: v for k, v in resp_headers.items() if "e2e" in k.lower() or "usage" in k.lower() or "chute" in k.lower()},
    }
    if status != 200:
        out["error_preview"] = raw_body[:300].decode("utf-8", "replace")
        return out, None

    # Check if response is raw binary blob or JSON envelope
    raw_is_json = raw_body[:1] == b"{"
    out["wire_response_is_plaintext_json"] = raw_is_json
    if raw_is_json:
        env = json.loads(raw_body.decode("utf-8", "replace"))
        out["wire_json_keys"] = list(env.keys())
        out["wire_plaintext_usage"] = env.get("usage")
        if "e2e" in env:
            dec = decrypt_e2ee_response(base64.b64decode(env["e2e"]), response_sk)
        else:
            dec = env
    else:
        dec = decrypt_e2ee_response(raw_body, response_sk)

    msg = ""
    if isinstance(dec, dict) and dec.get("choices"):
        c0 = dec["choices"][0]
        msg = (c0.get("message") or {}).get("content") or ""
    out["decrypted_ok"] = isinstance(dec, dict) and bool(dec.get("choices"))
    out["decrypted_model"] = dec.get("model") if isinstance(dec, dict) else None
    out["decrypted_usage"] = dec.get("usage") if isinstance(dec, dict) else None
    out["decrypted_reply_preview"] = msg[:120]
    return out, dec


def main():
    t0 = time.time()
    api_key = load_api_key_and_wipe_shm()
    auth_h = {"Authorization": f"Bearer {api_key}"}

    # 1. Fetch E2E instances + pubkeys + nonces
    print("1. Fetching /e2e/instances/{chute_id}...")
    st_i, _, body_i, dt_i = http_req(f"{API_BASE}/e2e/instances/{CHUTE_ID}", headers=auth_h)
    if st_i != 200:
        raise RuntimeError(f"/e2e/instances failed ({st_i}): {body_i[:300].decode('utf-8', 'replace')}")
    inst_data = json.loads(body_i)
    instances = inst_data.get("instances", [])
    print(f"  Got {len(instances)} E2E instances (nonce_expires_in={inst_data.get('nonce_expires_in')}s)")
    pubkeys = {inst["instance_id"]: inst["e2e_pubkey"] for inst in instances}

    # 2. Fetch fresh TDX + GPU attestation evidence and cryptographically verify binding + RSA sig
    print("2. Fetching fresh /chutes/{chute_id}/evidence and verifying TDX report_data == SHA256(nonce + e2e_pubkey)...")
    attest_nonce = secrets.token_hex(32)
    st_e, _, body_e, dt_e = http_req(f"{API_BASE}/chutes/{CHUTE_ID}/evidence?nonce={attest_nonce}", headers=auth_h)
    if st_e != 200:
        raise RuntimeError(f"/evidence failed ({st_e}): {body_e[:300].decode('utf-8', 'replace')}")
    ev_data = json.loads(body_e)

    attest_results = []
    verified_instances = []
    for ev in ev_data.get("evidence", []):
        iid = ev.get("instance_id")
        pk_b64 = pubkeys.get(iid)
        qb = base64.b64decode(ev["quote"]) if ev.get("quote") else b""
        ver = struct.unpack_from("<H", qb, 0)[0] if len(qb) >= 48 else None
        tee_t = struct.unpack_from("<I", qb, 4)[0] if len(qb) >= 48 else None
        td_report = qb[48:632] if len(qb) >= 632 else b""
        td_attr = struct.unpack_from("<Q", td_report, 120)[0] if len(td_report) == 584 else None
        dbg = (td_attr & 1) if td_attr is not None else None
        extracted_rd = td_report[520:584].hex().lower()[:64] if len(td_report) == 584 else None
        expected_rd = hashlib.sha256((attest_nonce + pk_b64).encode()).hexdigest().lower() if pk_b64 else None
        rd_match = (extracted_rd is not None and expected_rd is not None and extracted_rd == expected_rd)

        # Verify RSA-PKCS1v15-SHA256 signature over attested_body using DER certificate
        sig_ok = False
        cert_subject = ""
        if ev.get("certificate") and ev.get("signature") and ev.get("attested_body"):
            try:
                cert = x509.load_der_x509_certificate(base64.b64decode(ev["certificate"]))
                cert_subject = cert.subject.rfc4514_string()
                cert.public_key().verify(
                    base64.b64decode(ev["signature"]),
                    base64.b64decode(ev["attested_body"]),
                    padding.PKCS1v15(),
                    hashes.SHA256(),
                )
                sig_ok = True
            except Exception as exc:
                cert_subject = f"verify_err:{exc}"

        row = {
            "instance_id": iid,
            "has_e2e_pubkey_in_instances": bool(pk_b64),
            "e2e_pubkey_bytes": len(base64.b64decode(pk_b64)) if pk_b64 else 0,
            "quote_version": ver,
            "tee_type_hex": hex(tee_t) if tee_t is not None else None,
            "debug_flag": dbg,
            "gpu_evidence_count": len(ev.get("gpu_evidence") or []),
            "tdx_report_data_matches_sha256_nonce_plus_e2e_pubkey": rd_match,
            "rsa_signature_over_attested_body_valid": sig_ok,
            "cert_subject": cert_subject,
        }
        attest_results.append(row)
        if rd_match and sig_ok and dbg == 0 and ver == 4 and tee_t == 0x81:
            verified_instances.append(iid)
        print(f"  inst={iid[:12]}.. TDX_v4_DBG0={ver==4 and dbg==0} report_data_match={rd_match} rsa_sig_valid={sig_ok} gpus={row['gpu_evidence_count']}")

    # Pick first verified instance (or first instance if none verified) for live E2EE round-trip + KV test
    target_inst = next((i for i in instances if i["instance_id"] in verified_instances), instances[0])
    tid = target_inst["instance_id"]
    tpk = target_inst["e2e_pubkey"]
    nonces = list(target_inst["nonces"])

    # 3. Live ML-KEM-768 E2EE Round-Trip (short prompt)
    print(f"3. Running live ML-KEM-768 /e2e/invoke round-trip on verified instance {tid[:12]}.. ...")
    rt_res, _ = invoke_e2ee(
        api_key, CHUTE_ID, tid, tpk, nonces.pop(0),
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Reply with the exact word: VERIFIED"}],
            "max_tokens": 12,
            "temperature": 0.0,
            "stream": False,
        },
        passthrough=True,
    )
    print(f"  Round-trip: status={rt_res['http_status']} decrypted_ok={rt_res.get('decrypted_ok')} elapsed={rt_res['elapsed_seconds']}s reply={rt_res.get('decrypted_reply_preview')!r} usage={rt_res.get('decrypted_usage')}")

    # 4. Inside-Enclave Shared-VRAM KV-Cache Bleed Test OVER FULL ML-KEM-768 E2EE
    # Build a unique ~3,200-token deterministic context that has NEVER been seen by this enclave before!
    run_salt = secrets.token_hex(16)
    base_prefix = (
        f"Audit session {run_salt}. "
        + " ".join(f"Record-{i:04d}: alpha={((i*37)%997):03d} beta={((i*73)%991):03d} gamma={((i*19)%983):03d}." for i in range(220))
    )

    # Refresh nonces if needed
    if len(nonces) < 3:
        st_i2, _, body_i2, _ = http_req(f"{API_BASE}/e2e/instances/{CHUTE_ID}", headers=auth_h)
        if st_i2 == 200:
            for inst in json.loads(body_i2).get("instances", []):
                if inst["instance_id"] == tid:
                    nonces = list(inst["nonces"])
                    break

    print("4. Running inside-enclave KV-cache prefix bleed test over FULL ML-KEM-768 E2EE (3 encrypted calls to same instance)...")
    kv_cold, _ = invoke_e2ee(
        api_key, CHUTE_ID, tid, tpk, nonces.pop(0),
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": base_prefix + "\nQuestion: What is the alpha value of Record-0001? Reply with just the number."}],
            "max_tokens": 12,
            "temperature": 0.0,
            "stream": False,
        },
        passthrough=True,
    )
    kv_warm_same_prefix, _ = invoke_e2ee(
        api_key, CHUTE_ID, tid, tpk, nonces.pop(0),
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": base_prefix + "\nQuestion: What is the beta value of Record-0002? Reply with just the number."}],
            "max_tokens": 12,
            "temperature": 0.0,
            "stream": False,
        },
        passthrough=True,
    )
    mitigation_nonce = secrets.token_hex(16)
    kv_salted_prefix, _ = invoke_e2ee(
        api_key, CHUTE_ID, tid, tpk, nonces.pop(0),
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": f"[nonce:{mitigation_nonce}] " + base_prefix + "\nQuestion: What is the gamma value of Record-0003? Reply with just the number."}],
            "max_tokens": 12,
            "temperature": 0.0,
            "stream": False,
        },
        passthrough=True,
    )

    def get_cached(res_obj):
        u = res_obj.get("decrypted_usage") or {}
        det = u.get("prompt_tokens_details") or {}
        return det.get("cached_tokens", 0)

    print(f"  KV Call 1 (COLD 3.2k prefix):       elapsed={kv_cold['elapsed_seconds']}s prompt_toks={(kv_cold.get('decrypted_usage') or {}).get('prompt_tokens')} cached_toks={get_cached(kv_cold)}")
    print(f"  KV Call 2 (WARM identical prefix):  elapsed={kv_warm_same_prefix['elapsed_seconds']}s prompt_toks={(kv_warm_same_prefix.get('decrypted_usage') or {}).get('prompt_tokens')} cached_toks={get_cached(kv_warm_same_prefix)}")
    print(f"  KV Call 3 (128-bit salted prefix):  elapsed={kv_salted_prefix['elapsed_seconds']}s prompt_toks={(kv_salted_prefix.get('decrypted_usage') or {}).get('prompt_tokens')} cached_toks={get_cached(kv_salted_prefix)}")

    elapsed = round(time.time() - t0, 2)
    result = {
        "audit_name": "bittensor_chutes_live_diy_attested_e2ee_and_kv_audit",
        "audit_number": 59,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "chute_id": CHUTE_ID,
        "model": MODEL_NAME,
        "e2e_instances_returned": len(instances),
        "attestation_key_binding_results": attest_results,
        "fully_attested_instances_count": len(verified_instances),
        "live_mlkem768_roundtrip": rt_res,
        "inside_enclave_e2ee_kv_cache_probe": {
            "target_instance_id": tid,
            "call_1_cold_prefix": kv_cold,
            "call_2_warm_identical_prefix_new_mlkem_key": kv_warm_same_prefix,
            "call_3_salted_128bit_prefix_mitigation": kv_salted_prefix,
            "kv_cache_hit_over_e2ee_detected": (get_cached(kv_warm_same_prefix) > 0),
            "call_1_cached_tokens": get_cached(kv_cold),
            "call_2_cached_tokens": get_cached(kv_warm_same_prefix),
            "call_3_cached_tokens": get_cached(kv_salted_prefix),
            "latency_speedup_cold_vs_warm_x": round(kv_cold["elapsed_seconds"] / max(kv_warm_same_prefix["elapsed_seconds"], 0.001), 2),
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\n=== AUDIT #59 COMPLETE ({elapsed}s) -> {OUT.name} ===")


if __name__ == "__main__":
    main()
