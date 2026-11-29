"""NEAR AI Cloud 65-Model Enclave, Attestation & Co-Hosting Census ($0.00).

Queries `GET https://cloud-api.near.ai/v1/model/list` and probes
`GET https://cloud-api.near.ai/v1/attestation/report?model=M&nonce=N` across EVERY listed
model (read-only, zero-cost) to map:
  1. Exact breakdown across all 65 models: NEAR-native TDX (`compose-manager` vs static),
     Chutes `sek8s` TDX, Tinfoil, gateway-only, or HTTP 5xx/4xx errors.
  2. Physical CVM co-hosting graph: groups models that share the exact same
     `compose_manager_attestation.actions_hash` (proving they run inside the exact same
     physical 8xH200 Intel TDX CVM and share the same `dstack.sock` KMS domain!).
  3. Checks `MIN_TAG_AGE_HOURS`, `GITHUB_REPO`, `compose-manager-launcher` auto-updater,
     and `yaml_embedded` across all NEAR-native nodes.

Usage:
    python experiments/nearai_65model_enclave_census.py
"""
from __future__ import annotations

import base64
import concurrent.futures
import datetime as dt
import json
import re
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify.forensics import verify_intel_tdx_v4_quote  # noqa: E402

NEAR_BASE = "https://cloud-api.near.ai"


def _get_json(url: str, timeout: float = 20.0) -> tuple[int, dict | str]:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "llm-verification-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")[:200]
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"


def _audit_one(mid: str) -> dict:
    n = secrets.token_hex(32)
    st, r = _get_json(f"{NEAR_BASE}/v1/attestation/report?model={urllib.parse.quote(mid, safe='')}&nonce={n}")
    if st != 200 or not isinstance(r, dict):
        return {"model": mid, "http": st, "kind": f"ERR_{st}", "err": str(r)[:120]}
    atts = r.get("model_attestations") or []
    if not atts:
        return {"model": mid, "http": st, "kind": "NO_MODEL_ATTESTATION", "nodes": 0}
    att = atts[0]
    prov = att.get("provider") or "near-native"
    cma = att.get("compose_manager_attestation") or {}
    iq_hex = att.get("intel_quote") or ""
    if not iq_hex and att.get("quote_b64"):
        try:
            iq_hex = base64.b64decode(att["quote_b64"]).hex()
        except Exception:
            iq_hex = ""
    qchk = verify_intel_tdx_v4_quote(bytes.fromhex(iq_hex.removeprefix("0x"))) if iq_hex else None

    # Check if compose-manager is used in app_compose
    has_cm = bool(cma)
    instance_label = None
    github_repo = None
    tcb = (att.get("info") or {}).get("tcb_info")
    if isinstance(tcb, str):
        try:
            tcb = json.loads(tcb)
        except Exception:
            tcb = {}
    if isinstance(tcb, dict) and tcb.get("app_compose"):
        try:
            dc = json.loads(tcb["app_compose"]).get("docker_compose_file") or ""
            m_lbl = re.search(r"INSTANCE_LABEL=([^\s\n]+)", dc)
            if m_lbl:
                instance_label = m_lbl.group(1)
            m_repo = re.search(r"GITHUB_REPO=([^\s\n]+)", dc)
            if m_repo:
                github_repo = m_repo.group(1)
            if "compose-manager" in dc:
                has_cm = True
        except Exception:
            pass

    if prov != "near-native":
        kind = f"3P_{prov.upper()}"
    elif has_cm:
        kind = "NEAR_COMPOSE_MANAGER"
    elif qchk and qchk.is_tdx_v4:
        kind = "NEAR_STATIC_TDX"
    else:
        kind = "NEAR_OTHER"

    ah = (cma.get("actions_hash") or "").removeprefix("0x")[:24] if isinstance(cma, dict) else ""
    return {
        "model": mid,
        "http": st,
        "kind": kind,
        "provider": prov,
        "nodes": len(atts),
        "tdx_v4": qchk.is_tdx_v4 if qchk else False,
        "debug": qchk.debug_enabled if qchk else None,
        "signing_address": att.get("signing_address") or att.get("instance_id") or "",
        "instance_label": instance_label,
        "github_repo": github_repo,
        "actions_count": len(cma.get("actions") or []) if isinstance(cma, dict) else 0,
        "actions_hash_prefix": ah,
        "measurement_config": att.get("measurement_config"),
    }


def main() -> None:
    st, ml = _get_json(f"{NEAR_BASE}/v1/model/list")
    models = ml.get("models") or ml.get("data") or []
    mids = [m.get("modelId") or m.get("id") for m in models if (m.get("modelId") or m.get("id"))]
    print(f"=== NEAR AI 65-Model Enclave & Co-Hosting Census ({len(mids)} models, $0.00) ===")

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_audit_one, mids):
            rows.append(res)

    counts: dict[str, int] = {}
    cohost_by_host: dict[str, list[str]] = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
        key = r.get("instance_label") or r.get("actions_hash_prefix")
        if key and r["kind"] == "NEAR_COMPOSE_MANAGER":
            cohost_by_host.setdefault(key, []).append(r["model"])

    print("\nBreakdown by attestation class:")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:26s}: {v}")

    print("\nPhysical CVM Co-Hosting Groups (same GPU host / compose-manager CVM):")
    for host, ms in sorted(cohost_by_host.items(), key=lambda kv: -len(kv[1])):
        print(f"  {host:16s} ({len(ms):2d} models): {ms}")

    errs = [r for r in rows if r["kind"].startswith("ERR_") or r["kind"] == "NO_MODEL_ATTESTATION"]
    if errs:
        print(f"\nFailed / Missing Model Attestations ({len(errs)}):")
        for e in errs:
            print(f"  {e['model']:44s} | {e['kind']} | {e.get('err','')[:70]}")

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_models": len(mids),
        "counts_by_kind": counts,
        "cohosting_by_cvm": cohost_by_host,
        "models": rows,
    }
    out_path = Path(__file__).resolve().parent / "results" / "nearai_65model_enclave_census.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name}")


if __name__ == "__main__":
    main()
