#!/usr/bin/env bash
# Zero-Trust E2EE + AMD SEV-SNP Confidential VM Quickstart Blueprint (GCP n2d AMD Milan / Linux 6.7+ configfs-tsm)
# Usage: inspect and run step-by-step inside a GCP SEV_SNP Confidential VM (e.g. n2d-standard-4 --min-cpu-platform="AMD Milan").
# Note: TeeEnclaveServer binds 127.0.0.1:8081; front it with an untrusted HTTPS reverse proxy (e.g.,
#   `caddy reverse-proxy --from https://your-domain.example --to 127.0.0.1:8081`).
# TLS only protects transport—prompts & responses stay E2EE to the hardware-attested enclave X25519 key.
set -euo pipefail

MODEL_SRC="${MODEL_SRC:?Set MODEL_SRC=/path/to/Qwen3-4B-Q4_K_M.gguf}"
MODEL_NAME="${MODEL_NAME:-Qwen3-4B-Q4_K_M}"
EOS_IDS="${EOS_IDS:?Set EOS_IDS=151645,151643}"
N_VOCAB="${N_VOCAB:-151936}"
LLAMA_SERVER="${LLAMA_SERVER:-./llama-server}"
EXPECTED_MODEL_SHA256="${EXPECTED_MODEL_SHA256:-}"
EXPECTED_LLAMA_SHA256="${EXPECTED_LLAMA_SHA256:-}"
# R7 H2: default to two distinct unprivileged system users so llama-server and key-holding tee_cli do not share a UID.
LLAMA_USER="${LLAMA_USER:-_llama}"
TEE_USER="${TEE_USER:-_llmverify}"
TMPFS_SIZE="${TMPFS_SIZE:-8G}"
PORT="${PORT:-8081}"

# 0. Disable swap & core dumps so RAM-only keys, KV tensors, and tmpfs weights can never page/dump to disk (R7 H6).
ulimit -c 0
sudo swapoff -a || true
if [[ "$(wc -l < /proc/swaps)" -gt 1 ]]; then
  echo "ERROR: active swap detected in /proc/swaps — refusing to boot enclave with swap enabled." >&2
  exit 1
fi
sudo sysctl -qw fs.suid_dumpable=0 kernel.core_pattern='|/bin/false'

# Create dedicated unprivileged service accounts if they do not exist yet.
for svc_u in "$LLAMA_USER" "$TEE_USER"; do
  if ! id "$svc_u" >/dev/null 2>&1; then
    sudo useradd --system --no-create-home --shell /usr/sbin/nologin "$svc_u"
  fi
done

# 1. Verify Linux 6.7+ configfs-tsm hardware attestation interface exists
if [[ ! -d /sys/kernel/config/tsm/report ]]; then
  echo "ERROR: /sys/kernel/config/tsm/report not found — not inside a Linux TSM Confidential VM." >&2
  exit 1
fi

# 2. Prevent hypervisor block-device TOCTOU & directory-rename swaps:
#    stage GGUF into encrypted guest tmpfs, verify pinned hashes (when provided), then remount READ-ONLY!
if [[ -n "$EXPECTED_LLAMA_SHA256" ]]; then
  GOT_LLAMA_SHA="$(sha256sum "$LLAMA_SERVER" | awk '{print $1}')"
  if [[ "${GOT_LLAMA_SHA,,}" != "${EXPECTED_LLAMA_SHA256,,}" ]]; then
    echo "ERROR: llama-server SHA-256 mismatch: got $GOT_LLAMA_SHA expected $EXPECTED_LLAMA_SHA256" >&2
    exit 1
  fi
fi
sudo mkdir -p /run/model-tmpfs
if mountpoint -q /run/model-tmpfs; then
  if pgrep -f "llama-server.*${MODEL_NAME}" >/dev/null 2>&1; then
    echo "ERROR: existing llama-server is using /run/model-tmpfs — stop it first." >&2
    exit 1
  fi
  sudo mount -o remount,rw /run/model-tmpfs
  sudo rm -rf /run/model-tmpfs/*
else
  sudo mount -t tmpfs -o "size=${TMPFS_SIZE},mode=0755,noexec,nosuid,nodev" tmpfs /run/model-tmpfs
fi
MODEL_RAM="/run/model-tmpfs/$(basename "$MODEL_SRC")"
sudo install -o root -g root -m 0444 "$MODEL_SRC" "$MODEL_RAM"
sudo mount -o remount,ro /run/model-tmpfs
GOT_MODEL_SHA="$(sha256sum "$MODEL_RAM" | awk '{print $1}')"
echo "MODEL_RAM sha256: $GOT_MODEL_SHA"
if [[ -n "$EXPECTED_MODEL_SHA256" && "${GOT_MODEL_SHA,,}" != "${EXPECTED_MODEL_SHA256,,}" ]]; then
  echo "ERROR: model SHA-256 mismatch: got $GOT_MODEL_SHA expected $EXPECTED_MODEL_SHA256" >&2
  exit 1
fi

# 3. Start patched llama-server unprivileged on loopback with ZERO cross-request KV reuse, no logs/webui, and slots erase enabled.
#    Note: llama-server requires --slot-save-path to enable POST /slots/0?action=erase; pointing it at a
#    root-owned 0555 read-only directory enables RAM slot erasure while making disk saves OS-impossible!
sudo mkdir -p /run/llama-slots-ro && sudo chmod 0555 /run/llama-slots-ro
LLAMA_UID="$(id -u "$LLAMA_USER")"
LLAMA_GID="$(id -g "$LLAMA_USER")"
sudo setpriv --reuid="$LLAMA_UID" --regid="$LLAMA_GID" --clear-groups --no-new-privs \
  "$LLAMA_SERVER" \
  -m "$MODEL_RAM" \
  --host 127.0.0.1 --port 8080 \
  --log-disable --no-webui \
  --cache-ram 0 --cache-reuse 0 --no-cache-idle-slots --ctx-checkpoints 0 \
  --slot-prompt-similarity 0.0 --no-context-shift --slots --slot-save-path /run/llama-slots-ro \
  -c 8192 -np 1 >/dev/null 2>&1 &
LLAMA_PID=$!
cleanup() { sudo kill "$LLAMA_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

READY=0
for _ in $(seq 1 60); do
  if ! sudo kill -0 "$LLAMA_PID" 2>/dev/null; then
    echo "ERROR: llama-server exited prematurely" >&2
    exit 1
  fi
  if curl --noproxy '*' --max-time 2 -sf http://127.0.0.1:8080/health >/dev/null && \
     curl --noproxy '*' --max-time 2 -sf http://127.0.0.1:8080/props >/dev/null; then
    READY=1
    break
  fi
  sleep 1
done
if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: llama-server did not become ready within 60s" >&2
  exit 1
fi

# 4. Boot zero-trust E2EE + SEV-SNP enclave server on loopback:
#    reads one-time hardware quote from /sys/kernel/config/tsm/report as root, then drops privileges to $TEE_USER!
sudo python3 -m llmverify.tee_cli serve \
  --upstream http://127.0.0.1:8080 \
  --model-file "$MODEL_RAM" \
  --model-name "$MODEL_NAME" \
  --eos "$EOS_IDS" \
  --n-vocab "$N_VOCAB" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --drop-privs-user "$TEE_USER"
