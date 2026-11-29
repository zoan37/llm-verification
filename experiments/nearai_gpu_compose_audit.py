"""Zero-Cost Audit of All 3 NEAR AI GPU Clusters' Live TDX-Attested Public GitHub YAMLs ($0.00).

Fetches the latest live `compose_manager_attestation.actions` for all 3 NEAR AI GPU clusters:
  - `gpu13` (`Qwen/Qwen3.8-27B` -> `prod/pack-small-models.yaml`)
  - `gpu04` (`deepseek-ai/DeepSeek-V4.1-Flash-1017` -> `prod/deepseek-v4.1-flash-1017-vllm-dep4x2.yaml`)
  - `gpu23` (`z-ai/glm-5.3-flash` -> `prod/pack-glm-53-flash-pd2-long.yaml`)

Downloads each exact attested commit from `https://github.com/nearai/cvm-compose-files`, verifies
`sha256(raw_bytes) == file_sha256` against the live hardware TDX quote, and audits:
  - Total containers, `@sha256`-pinned vs. unpinned images
  - `/var/run/dstack.sock` & `/var/run/docker.sock` mount counts (KMS blast radius)
  - Inference engine flags (`--enable-prefix-caching`, `--disable-prefix-caching`, `--log-requests`,
    `HF_HUB_OFFLINE`, `--kv-cache-dtype`, disaggregated PD / `VLLM_PROXY_BACKEND_AFFINITY`)
  - Also checks what the historical `logserver` service in `experiments/GLM-5.3-Flash-gpu23-tiering-pd-test.yaml`
    actually was!

Usage:
    python experiments/nearai_gpu_compose_audit.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import secrets
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

NEAR_BASE = "https://cloud-api.near.ai"
RAW_GH = "https://raw.githubusercontent.com/nearai/cvm-compose-files"


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "llm-verification-audit/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def _get_bytes(url: str) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "llm-verification-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def main() -> None:
    print("=== Auditing All 3 Live NEAR AI GPU Clusters' TDX-Attested Public GitHub YAMLs ($0.00) ===")
    clusters = []
    logserver_info = None

    for cluster_name, mid in [
        ("gpu13 (9 small/mid models)", "Qwen/Qwen3.8-27B"),
        ("gpu04 (DeepSeek-V4.1 2x8xH200)", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
        ("gpu23 (GLM-5.3-Flash 4x8xH200)", "z-ai/glm-5.3-flash"),
    ]:
        rep = _get_json(f"{NEAR_BASE}/v1/attestation/report?model={urllib.parse.quote(mid, safe='')}&nonce={secrets.token_hex(32)}")
        ma = rep["model_attestations"][0]
        cma = ma["compose_manager_attestation"]
        actions = cma.get("actions") or []
        ups = [a for a in actions if a.get("action") == "compose_up" and a.get("file") and a.get("file_sha256")]
        last_up = ups[-1]
        commit = last_up["commit"]
        fpath = last_up["file"]
        expected_sha = last_up["file_sha256"]

        st, raw = _get_bytes(f"{RAW_GH}/{commit}/{fpath}")
        actual_sha = hashlib.sha256(raw).hexdigest() if st == 200 else None
        sha_ok = (actual_sha == expected_sha)
        txt = raw.decode("utf-8", errors="replace") if st == 200 else ""

        images = re.findall(r"^\s*image:\s*([^\s#]+)", txt, re.M)
        pinned = [im for im in images if "@sha256:" in im]
        unpinned = [im for im in images if "@sha256:" not in im]
        dstack_mounts = len(re.findall(r"dstack\.sock", txt))
        docker_mounts = len(re.findall(r"docker\.sock", txt))
        offline_count = len(re.findall(r"HF_HUB_OFFLINE=1", txt))
        prefix_flags = sorted(set(re.findall(r"--(?:enable|disable)-(?:prefix-caching|radix-cache)|--kv-cache-dtype\s+\S+|--log-requests(?:-level)?\s*\S*|--data-parallel-size\s+\S+|--tensor-parallel-size\s+\S+", txt)))
        affinity_envs = sorted(set(re.findall(r"VLLM_(?:PROXY_)?(?:BACKEND_AFFINITY|DP_AFFINITY|CACHE_SALT)[A-Z0-9_]*=[^\s\"'\n]+", txt)))

        print(
            f"  {cluster_name:32s} | {fpath} @ {commit[:8]} | HTTP {st} sha_match={sha_ok} | "
            f"imgs={len(pinned)}/{len(images)} pinned (unpinned={unpinned}) | dstack.sock={dstack_mounts} docker.sock={docker_mounts}"
        )
        print(f"    flags={prefix_flags[:10]} | affinity_envs={affinity_envs[:6]} | HF_HUB_OFFLINE={offline_count}")

        clusters.append({
            "cluster": cluster_name,
            "model": mid,
            "nodes": len(rep["model_attestations"]),
            "file": fpath,
            "commit": commit,
            "expected_file_sha256": expected_sha,
            "github_http_status": st,
            "sha256_verified": sha_ok,
            "yaml_bytes": len(raw),
            "images_total": len(images),
            "images_pinned": len(pinned),
            "images_unpinned": unpinned,
            "dstack_sock_mounts": dstack_mounts,
            "docker_sock_mounts": docker_mounts,
            "hf_hub_offline_count": offline_count,
            "engine_flags": prefix_flags,
            "affinity_envs": affinity_envs,
        })

        # Check what historical `logserver` in experiments/GLM-5.3-Flash-gpu23-tiering-pd-test.yaml actually was
        if mid == "z-ai/glm-5.3-flash":
            exp_acts = [a for a in actions if "tiering-pd-test" in str(a.get("file", "")) and a.get("commit")]
            if exp_acts:
                ec = exp_acts[0]["commit"]
                ef = exp_acts[0]["file"]
                est, eraw = _get_bytes(f"{RAW_GH}/{ec}/{ef}")
                if est == 200:
                    etxt = eraw.decode("utf-8", errors="replace")
                    m_ls = re.search(r"(  logserver:[\s\S]{0,600}?)(?:\n  [a-zA-Z0-9_-]+:|\Z)", etxt)
                    snippet = m_ls.group(1) if m_ls else ""
                    logserver_info = {"file": ef, "commit": ec, "http": est, "snippet": snippet[:500]}
                    print(f"\n  [Bonus check] Historical `logserver` in {ef} @ {ec[:8]}:\n    " + "\n    ".join(snippet.splitlines()[:12]))

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "clusters": clusters,
        "historical_logserver_check": logserver_info,
    }
    out_path = Path(__file__).resolve().parent / "results" / "nearai_gpu_compose_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name}")


if __name__ == "__main__":
    main()
