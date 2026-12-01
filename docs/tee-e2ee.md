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

### 3. Run Patched `llama-server` With Strict Per-Request KV Erasure + `TeeEnclaveServer`
```bash
# Start llama-server strictly on loopback with NO cross-request KV reuse and slots API enabled for per-request erasure
./llama-server \
  -m Qwen3-4B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  --cache-ram 0 --cache-reuse 0 --no-context-shift --slots \
  -c 8192 -np 1
```

Then instantiate `EnclaveIdentity(model_info, sha256_file("Qwen3-4B-Q4_K_M.gguf"), eos_ids=..., n_vocab=...)` (which fetches a live SEV-SNP or TDX quote from `/sys/kernel/config/tsm/report` before dropping root privileges) and wrap `UpstreamProvider(UpstreamLlama("http://127.0.0.1:8080", eos_ids=..., parallel=1, cache_prompt=False, erase_slot=True), identity.signer, identity.model_info)` inside `TeeEnclaveServer`. `TeeEnclaveServer.__init__` fails closed if `cache_prompt=False, erase_slot=True, parallel=1` is not set.

### 4. Client Verification (Zero Trust in the Reverse Proxy / Network)
```python
from llmverify.tee import SnpTcbVersion, TeeVerifyingClient, verify_sev_snp_cert_chain_and_signature
from llmverify.sampling import SamplingSpec

client = TeeVerifyingClient(
    "https://your-enclave-or-untrusted-proxy.example",
    expected_model_sha256="<sha256 of Qwen3-4B-Q4_K_M.gguf>",
    expected_snp_measurement_hex="<reproducible OVMF+kernel+initrd measurement>",
    signature_verifier=lambda _t, q, _a: verify_sev_snp_cert_chain_and_signature(
        q, vcek_pem, ask_pem, ark_pem,
        expected_ark_sha256="<pinned AMD ARK SHA-256>",
        min_tcb=SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115),
        crl_pem=amd_crl_pem,
    ),
)
result = client.chat_completion(prompt_ids=[1, 2, 3], spec=SamplingSpec(mode="greedy", seed=42), max_tokens=32)
assert result["attestation"].hardware_attested and result["attestation"].ok
assert result["receipt_check"].ok
```

*(Note on browser WebCrypto: Python/CLI clients use ChaCha20-Poly1305 natively; for zero-dependency browser `crypto.subtle`, pair with AES-256-GCM or bundle a constant-time WASM ChaCha20-Poly1305 + RFC 8785 float serializer.)*

---

## Remaining Production Steps (Documented Blueprint)

To take this from a working protocol & local/cloud prototype to a **publicly auditable, zero-trust production deployment** that strangers can verify end-to-end without trusting the operator, two production components complete the chain:

### Piece 1 — Hardware Silicon Root-of-Trust Signature Verification
- **AMD SEV-SNP (implemented in `llmverify.tee.verify_sev_snp_cert_chain_and_signature`):**
  1. Fetch AMD's official certificate chain (`ARK` + `ASK`) for your CPU family (`Milan`, `Genoa`, or `Turin`) from AMD KDS:
     `GET https://kdsintf.amd.com/vcek/v1/{product}/cert_chain`
  2. Fetch the chip-specific `VCEK` certificate for the report's `chip_id` and `tcb_version`:
     `GET https://kdsintf.amd.com/vcek/v1/{product}/{chip_id_hex}?blSPL=...&teeSPL=...&snpSPL=...&ucodeSPL=...`
  3. Pass `verify_sev_snp_cert_chain_and_signature(raw_quote, vcek_pem, ask_pem, ark_pem, expected_ark_sha256=...)` as the `signature_verifier` callback in `TeeVerifyingClient`. It checks:
     - Pinned AMD `ARK` root SHA-256 fingerprint
     - `ARK` → `ASK` → `VCEK` RSA-PSS-SHA384 X.509 signatures
     - `VCEK` AMD `hwID` extension (`1.3.6.1.4.1.3704.1.4`) matches `report.chip_id`
     - `VCEK` ECDSA-P384-SHA384 signature over `raw_report[0x000:0x2A0]`
- **Intel TDX (DCAP Quote v4/v5):**
  - Use Intel's DCAP Quote Verification Library (`dcap-qvl` Rust/WASM or `intel-sgx-dcap` / `tappd`) as the `signature_verifier` callback to validate the Quote's ECDSA-P256 attestation key signature, QE Report, PCK certificate chain rooted in Intel's SGX Root CA, and TCB Info / CRL freshness.

### Piece 2 — Reproducible Enclave OS Image & Independent Measurement Verification
Without a reproducible image build, a pinned `MEASUREMENT` / `MRTD + RTMR3` hash only proves *the code didn't change*, not *what the code is*. To make the measurement independently reproducible by anyone on GitHub:
1. **Build a minimal, deterministic read-only guest image** containing only the pinned Linux kernel, initrd (with `llama-server` + `llmverify/tee.py`), and `systemd` unit (no SSH daemon, no writable rootfs, no runtime package/key fetches)—using **`mkosi`** (with `SOURCE_DATE_EPOCH` pinned) or **NixOS** (`nixos-generators` / `dstack` reproducible guest profile).
2. **Compute the expected hardware measurement offline from source:**
   - **AMD SEV-SNP:** Run `sev-snp-measure --mode snp --vcpus=8 --vcpu-type=EPYC-v4 --ovmf=OVMF.fd --kernel=vmlinuz --initrd=initrd.img --append="console=ttyS0 ..."` to obtain the exact 48-byte `expected_snp_measurement_hex`.
   - **Intel TDX:** Rebuild `OVMF.inteltdx.fd` deterministically (`edk2` pinned commit) to obtain the exact 48-byte `MRTD`, and hash the pinned kernel/initrd/dm-verity root hash into `expected_tdx_rtmr3_hex`.
3. **Publish the build recipe + measurement hashes** in GitHub Releases so any user's browser or CLI client can verify that the live enclave's silicon-signed quote matches the exact audited open-source code.
