# Zero-Trust E2EE + Hardware TEE Reference Deployment (`llmverify/tee.py`)

`llmverify/tee.py` pairs hardware-attested Confidential VMs (**AMD SEV-SNP** or **Intel TDX**) with per-request forward-secret E2EE (`X25519 + HKDF-SHA256 + ChaCha20-Poly1305`) and `llmverify-receipt-v2` execution receipts.

It is designed directly against the [5-point confidential LLM engineering checklist](https://zoan.space/llm-verification/protocol.html#confidential-llm-checklist):

1. **Zero KV-cache bleed by construction:** The serving policy pins `"prefix_caching": false` and `"kv_isolation": "per-request-ephemeral"`, hashed directly into hardware `report_data`. Clients fail closed if prefix caching is enabled.
2. **Quote-bound runtime measurements + model weights:** Hardware `report_data` (64 bytes) commits to:
   ```text
   report_data = SHA-512("llmverify-tee-v1" || hpke_pub || ed25519_pub || model_sha256 || policy_sha256)
   ```
   Verifiers check AMD SEV-SNP `MEASUREMENT` (or Intel TDX `MRTD` + `RTMR3`), reject `DEBUG=1` enclaves, and reject any key or model-hash mismatch.
3. **Client-side, zero-authority verification:** Clients parse and verify the raw hardware quote locally, derive per-request ephemeral E2EE keys directly against the quote-bound `hpke_pub`, and verify every `llmverify-receipt-v2` signature against the quote-bound `ed25519_pub`.
4. **No operator backdoors:** Both `X25519` and `Ed25519` keys are generated strictly in encrypted RAM at boot (never persisted to disk, never stored in an operator DB, never fetched from a remote signing API). AEAD `AAD = report_data || client_eph_pub` prevents an untrusted proxy from replaying or redirecting ciphertext to another enclave.
5. **Fail closed:** Both server boot and client verification refuse unattested environments by default unless `allow_unattested_dev=True` is explicitly set for local development.

---

## Quick Cloud Test (~$0.25/hr, `$0` Hardware Upfront)

Before buying dedicated AMD EPYC 7003 (Milan) hardware for a home lab, you can boot the exact same stack on a **GCP Confidential VM** (Linux 6.7+ exposes `/sys/kernel/config/tsm/report` natively for both AMD SEV-SNP and Intel TDX):

### 1. Launch an AMD SEV-SNP or Intel TDX VM on GCP
```bash
# Option A: AMD SEV-SNP (c3d-standard-8, ~8 vCPUs / 32 GB RAM)
gcloud compute instances create llmverify-tee-demo \
  --zone=us-central1-a \
  --machine-type=c3d-standard-8 \
  --confidential-compute-type=SEV_SNP \
  --maintenance-policy=TERMINATE \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud

# Option B: Intel TDX (c3-standard-8)
gcloud compute instances create llmverify-tee-demo \
  --zone=us-central1-a \
  --machine-type=c3-standard-8 \
  --confidential-compute-type=TDX \
  --maintenance-policy=TERMINATE \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud
```

### 2. Verify Linux `configfs-tsm` Inside the Guest
```bash
ls -la /sys/kernel/config/tsm/report
# Should exist; llmverify.tee.EnclaveIdentity auto-detects it with zero extra config.
```

### 3. Run Patched `llama-server` With Prefix Caching Disabled + `TeeEnclaveServer`
```bash
# Start llama-server strictly on loopback with NO prompt/KV caching across requests
./llama-server \
  -m Qwen3-4B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  --cache-ram 0 --no-context-shift \
  -c 8192 -np 1
```

Then instantiate `EnclaveIdentity(model_info, model_sha256_hex)` (which fetches a live SEV-SNP or TDX quote from `/sys/kernel/config/tsm/report`) and serve `TeeEnclaveServer(VerifiableProvider(upstream, identity.signer, model_info), identity, host="0.0.0.0", port=8443)`.

### 4. Client Verification (Zero Trust in the Reverse Proxy / Network)
```python
from llmverify.tee import TeeVerifyingClient
from llmverify.sampling import SamplingSpec

client = TeeVerifyingClient(
    "https://your-enclave-or-untrusted-proxy.example",
    expected_model_sha256="<sha256 of Qwen3-4B-Q4_K_M.gguf>",
    expected_snp_measurement_hex="<reproducible OVMF+kernel+initrd measurement>",
)
result = client.chat_completion(prompt_ids=[1, 2, 3], spec=SamplingSpec(temperature=0.0, seed=42), max_tokens=32)
assert result["attestation"].hardware_attested and result["attestation"].ok
assert result["receipt_check"].ok
```

*(For full silicon root-of-trust certificate chain validation in production, pass a `signature_verifier` callback validating AMD's ARK → ASK → VCEK ECDSA-P384 signature or Intel's DCAP PCK/TCB collateral against `raw_quote` and `aux_certs`.)*
