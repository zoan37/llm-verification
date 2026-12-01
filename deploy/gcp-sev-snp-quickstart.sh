#!/usr/bin/env bash
# Zero-Trust E2EE + AMD SEV-SNP Confidential VM Quickstart Blueprint (GCP c3d / Linux 6.7+ configfs-tsm)
# Usage: inspect and run step-by-step inside a GCP SEV_SNP Confidential VM (e.g. c3d-standard-8, ~$0.25/hr).
set -euo pipefail

MODEL_SRC="${MODEL_SRC:?Set MODEL_SRC=/path/to/Qwen3-4B-Q4_K_M.gguf}"
MODEL_NAME="${MODEL_NAME:-Qwen3-4B-Q4_K_M}"
EOS_IDS="${EOS_IDS:?Set EOS_IDS=151645,151643}"
N_VOCAB="${N_VOCAB:-151936}"
LLAMA_SERVER="${LLAMA_SERVER:-./llama-server}"
PORT="${PORT:-8443}"

# 1. Verify Linux 6.7+ configfs-tsm hardware attestation interface exists
if [[ ! -d /sys/kernel/config/tsm/report ]]; then
  echo "ERROR: /sys/kernel/config/tsm/report not found — not inside a Linux TSM Confidential VM." >&2
  exit 1
fi

# 2. Prevent hypervisor block-device TOCTOU: copy GGUF weights into encrypted guest tmpfs & lock read-only
sudo mkdir -p /run/model-tmpfs
if ! mountpoint -q /run/model-tmpfs; then
  sudo mount -t tmpfs -o size=8G,mode=0755 tmpfs /run/model-tmpfs
fi
MODEL_RAM="/run/model-tmpfs/$(basename "$MODEL_SRC")"
cp "$MODEL_SRC" "$MODEL_RAM"
chmod 0444 "$MODEL_RAM"
sha256sum "$MODEL_RAM"

# 3. Start patched llama-server strictly on loopback with ZERO cross-request KV reuse and slots API enabled
"$LLAMA_SERVER" \
  -m "$MODEL_RAM" \
  --host 127.0.0.1 --port 8080 \
  --cache-ram 0 --cache-reuse 0 --no-context-shift --slots \
  -c 8192 -np 1 &
LLAMA_PID=$!
trap 'kill "$LLAMA_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8080/props >/dev/null; then
    break
  fi
  sleep 1
done

# 4. Boot zero-trust E2EE + SEV-SNP enclave server (fails closed if TSM quote or slot-0 erase unavailable)
exec python3 -m llmverify.tee_cli serve \
  --upstream http://127.0.0.1:8080 \
  --model-file "$MODEL_RAM" \
  --model-name "$MODEL_NAME" \
  --eos "$EOS_IDS" \
  --n-vocab "$N_VOCAB" \
  --host 0.0.0.0 \
  --port "$PORT"
