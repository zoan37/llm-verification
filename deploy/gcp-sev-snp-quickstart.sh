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
RUN_USER="${RUN_USER:-nobody}"
TMPFS_SIZE="${TMPFS_SIZE:-8G}"
PORT="${PORT:-8081}"

# 1. Verify Linux 6.7+ configfs-tsm hardware attestation interface exists
if [[ ! -d /sys/kernel/config/tsm/report ]]; then
  echo "ERROR: /sys/kernel/config/tsm/report not found — not inside a Linux TSM Confidential VM." >&2
  exit 1
fi

# 2. Prevent hypervisor block-device TOCTOU & directory-rename swaps:
#    stage GGUF into encrypted guest tmpfs, then remount the entire tmpfs READ-ONLY!
sudo mkdir -p /run/model-tmpfs
if mountpoint -q /run/model-tmpfs; then
  sudo mount -o remount,rw /run/model-tmpfs
else
  sudo mount -t tmpfs -o "size=${TMPFS_SIZE},mode=0755,noexec,nosuid,nodev" tmpfs /run/model-tmpfs
fi
MODEL_RAM="/run/model-tmpfs/$(basename "$MODEL_SRC")"
sudo install -o root -g root -m 0444 "$MODEL_SRC" "$MODEL_RAM"
sudo mount -o remount,ro /run/model-tmpfs
sha256sum "$MODEL_RAM"

# 3. Start patched llama-server unprivileged on loopback with ZERO cross-request KV reuse and slots erase enabled.
#    Note: llama-server requires --slot-save-path to enable POST /slots/0?action=erase; pointing it at a
#    root-owned 0555 read-only directory enables RAM slot erasure while making disk saves OS-impossible!
sudo mkdir -p /run/llama-slots-ro && sudo chmod 0555 /run/llama-slots-ro
sudo -u "$RUN_USER" "$LLAMA_SERVER" \
  -m "$MODEL_RAM" \
  --host 127.0.0.1 --port 8080 \
  --cache-ram 0 --cache-reuse 0 --no-cache-idle-slots --ctx-checkpoints 0 \
  --slot-prompt-similarity 0.0 --no-context-shift --slots --slot-save-path /run/llama-slots-ro \
  -c 8192 -np 1 &
LLAMA_PID=$!
cleanup() { kill "$LLAMA_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

READY=0
for _ in $(seq 1 60); do
  if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
    echo "ERROR: llama-server exited prematurely" >&2
    exit 1
  fi
  if curl -sf http://127.0.0.1:8080/health >/dev/null && curl -sf http://127.0.0.1:8080/props >/dev/null; then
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
#    reads one-time hardware quote from /sys/kernel/config/tsm/report as root, then drops privileges to $RUN_USER!
sudo python3 -m llmverify.tee_cli serve \
  --upstream http://127.0.0.1:8080 \
  --model-file "$MODEL_RAM" \
  --model-name "$MODEL_NAME" \
  --eos "$EOS_IDS" \
  --n-vocab "$N_VOCAB" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --drop-privs-user "$RUN_USER"
