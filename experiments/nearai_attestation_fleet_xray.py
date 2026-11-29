"""Zero-Cost Live Public Fleet & Attestation X-Ray for NEAR AI Cloud (`cloud-api.near.ai`).

Queries ONLY official public unauthenticated endpoints:
  - `GET https://cloud-api.near.ai/v1/models`
  - `GET https://cloud-api.near.ai/v1/attestation/report?nonce=<64-hex>&signing_algo=ecdsa&model=<id>`

Records:
  1. Breakdown of all 65 public models by `owned_by` (`nearai` 1P GPU TEEs vs `attested 3p`
     Chutes/Tinfoil vs external non-TEE passthroughs).
  2. Physical cluster packing across NEAR AI's 8x NVIDIA Hopper (H200) Intel TDX CVMs,
     including signing addresses, GPU counts, and latest `compose_manager_attestation.actions`.
  3. Attestation availability check for `openai/gpt-oss-120b` (listed on OpenRouter as `near-ai/fp4`).

Usage:
    python experiments/nearai_attestation_fleet_xray.py
"""
from __future__ import annotations

import datetime as dt
import json
import secrets
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path


def _get_json(url: str, timeout: int = 25) -> tuple[int, dict | str]:
    req = urllib.request.Request(url, headers={"User-Agent": "llm-verification-attestation-xray/1.0", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")[:300]
    except Exception as e:
        return -1, str(e)


def main() -> None:
    st, mdata = _get_json("https://cloud-api.near.ai/v1/models")
    if st != 200 or not isinstance(mdata, dict):
        raise SystemExit(f"Failed to fetch /v1/models: HTTP {st}")
    models = mdata.get("data") or []
    by_owner = Counter(str(m.get("owned_by")) for m in models)
    print(f"Fetched {len(models)} models from cloud-api.near.ai/v1/models: {dict(by_owner)}")

    nonce = secrets.token_hex(32)
    near_models = [m["id"] for m in models if m.get("owned_by") == "nearai"]
    att3p_models = [m["id"] for m in models if m.get("owned_by") == "attested 3p"]
    probe_ids = near_models + att3p_models + ["openai/gpt-oss-120b"]

    attestations = []
    clusters: dict[str, list[str]] = {}
    for mid in probe_ids:
        url = f"https://cloud-api.near.ai/v1/attestation/report?nonce={nonce}&signing_algo=ecdsa&model={urllib.parse.quote(mid, safe='')}"
        code, body = _get_json(url)
        if code != 200 or not isinstance(body, dict):
            print(f"  {mid:46s} -> HTTP {code}")
            attestations.append({"model": mid, "http_status": code, "err": str(body)[:160]})
            continue
        mas = body.get("model_attestations") or []
        if not mas:
            print(f"  {mid:46s} -> HTTP 200 (0 model_attestations)")
            attestations.append({"model": mid, "http_status": 200, "n_model_attestations": 0})
            continue
        m0 = mas[0]
        saddr = m0.get("signing_address")
        nv = m0.get("nvidia_payload")
        if isinstance(nv, str):
            nv = json.loads(nv)
        arch = nv.get("arch") if isinstance(nv, dict) else None
        ngpu = len(nv.get("evidence_list") or []) if isinstance(nv, dict) else 0
        acts = (m0.get("compose_manager_attestation") or {}).get("actions") or []
        latest = acts[-1] if acts else {}
        if saddr:
            clusters.setdefault(saddr, []).append(mid)
        rec = {
            "model": mid,
            "http_status": 200,
            "n_model_attestations": len(mas),
            "signing_address": saddr,
            "provider_3p": m0.get("provider"),
            "gpu_arch": arch,
            "gpu_count": ngpu,
            "n_compose_actions": len(acts),
            "latest_compose_file": latest.get("file"),
            "latest_compose_ts": latest.get("timestamp"),
            "latest_compose_commit": latest.get("commit"),
        }
        attestations.append(rec)
        print(
            f"  {mid:46s} | n={len(mas)} | addr={str(saddr)[:12]:12s} | "
            f"3p={str(m0.get('provider')):8s} | {ngpu}x {str(arch):6s} | "
            f"acts={len(acts):2d} | {latest.get('file')}"
        )

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_public_models": len(models),
        "models_by_owner": dict(by_owner),
        "nearai_1p_clusters": clusters,
        "attestations": attestations,
    }
    out_path = Path(__file__).resolve().parent / "results" / "nearai_attestation_fleet_xray.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path.name} ({len(clusters)} distinct 1P GPU TEE clusters)")


if __name__ == "__main__":
    main()
