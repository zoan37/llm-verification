# Zero-Trust E2EE + Hardware TEE Reference Deployment (`llmverify/tee.py`)

`llmverify/tee.py` pairs hardware-attested Confidential VMs (**AMD SEV-SNP** or **Intel TDX**) with per-request forward-secret E2EE (`X25519 + HKDF-SHA256 + ChaCha20-Poly1305`) and `llmverify-receipt-v2` execution receipts.

It is designed directly against the [5-point confidential LLM engineering checklist](https://zoan.space/llm-verification/protocol.html#confidential-llm-checklist):

1. **Zero KV-cache bleed by construction:** The serving policy pins `"prefix_caching": false`, `"kv_isolation": "per-request-ephemeral"`, `"disk_persistence": false`, `"dynamic_signing_keys": false`, and `"eos_ids"`, hashed directly into hardware `report_data`. On the server side, `TeeEnclaveServer` fails closed unless `UpstreamLlama` enforces `cache_prompt=False`, `erase_slot=True`, `parallel=1`, `total_slots=1`, loopback-only upstream URL, `id_slot=0`, and a fail-closed `_slot_dirty` recovery latch.
2. **Quote-bound runtime measurements + model weights:** Hardware `report_data` (64 bytes) commits to:
   ```text
   report_data = SHA-512("llmverify-tee-v1" || hpke_pub || ed25519_pub || model_sha256 || policy_sha256)
   ```
   - **AMD SEV-SNP:** Verifiers pin `MEASUREMENT`, enforce `VMPL=0`, `DEBUG=0`, `MIGRATE_MA=0`, `SMT=0` (both guest policy and `platform_info.SMT_EN`), `CXL_ALLOW=0`, `MASK_CHIP_KEY=0`, `AUTHOR_KEY_EN=0`, `SIGNING_KEY=VCEK`, and check mandatory `min_tcb` floors across all four TCB fields (`reported_tcb` at `0x180`, `current_tcb`, `committed_tcb`, `launch_tcb`) plus issuer-scoped CRLs (`ARK`/`ASK`) and strict 4096-bit RSASSA-PSS-SHA384 signatures.
   - **Intel TDX:** Verifiers pin `MRTD` **and** `RTMR0`, `RTMR1`, `RTMR2` (plus optional `RTMR3`/`MRCONFIGID`/`MRSEAM`), enforce `SEAMATTRIBUTES=0`, `MRSIGNERSEAM=0`, `MRSERVICETD=0`, `DEBUG=0`, `MIGRATABLE=0`, `PERFMON=0`, and `SEPT_VE_DISABLE=1`.
3. **Client-side, zero-authority verification:** Clients parse and verify the raw hardware quote locally, derive per-request ephemeral E2EE keys directly against the quote-bound `hpke_pub`, and verify every `llmverify-receipt-v2` signature against the quote-bound `ed25519_pub`.
4. **No operator backdoors:** Both `X25519` and `Ed25519` keys are generated strictly in encrypted RAM at boot (never persisted to disk, never stored in an operator DB, never fetched from a remote signing API). Request AEAD binds `AAD = "llmverify-tee-v1" || report_data || client_eph_pub`, response AEAD binds `resp_aad = req_aad || SHA-256(req_nonce || req_ciphertext)` (preventing cross-request response splicing), both requests and responses are exact power-of-2 padded (`>= 4096B`), and timestamp-windowed replay deduplication runs post-validation.
5. **Fail closed:** Both server boot and client verification refuse unattested environments, unverified quote signatures, unpinned model/measurement/TCB/CRL inputs, and plaintext `http://` endpoints by default unless explicit dev overrides (`allow_unattested_dev=True`, `allow_http_local=True`) are passed for local development.

---

## Quick Cloud Test (~$0.25/hr, `$0` Hardware Upfront)

Before buying dedicated AMD EPYC 7003 (Milan) hardware for a home lab, you can boot the exact same stack on a **GCP Confidential VM** (Linux 6.7+ exposes `/sys/kernel/config/tsm/report` natively for both AMD SEV-SNP and Intel TDX):

### 1. Launch an AMD SEV-SNP or Intel TDX VM on GCP
```bash
# Option A: AMD SEV-SNP (n2d-standard-4/8 on AMD EPYC Milan, live-verified end-to-end)
# Pass --threads-per-core=1 to disable SMT in hardware, or pass --allow-smt on the verifier.
gcloud compute instances create llmverify-tee-demo \
  --zone=us-central1-a \
  --machine-type=n2d-standard-4 \
  --min-cpu-platform="AMD Milan" \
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

### 3. Prevent Model-Weight TOCTOU & Run Patched `llama-server` With Strict Per-Request KV Erasure
Before computing `sha256_file(...)`, place the GGUF weights on an immutable, guest-verified filesystem—either **`dm-verity`** (whose root hash is measured into `MEASUREMENT` / `RTMR1..3`) or copied into **encrypted guest `tmpfs`** and `chmod 0444` prior to hashing—so the host hypervisor cannot swap weight pages on the virtual block device between hashing and `llama-server` `mmap()`.

```bash
# Start llama-server strictly on loopback with NO cross-request KV reuse and slots erase enabled
# (--slot-save-path pointed at a root-owned 0555 dir enables /slots/0?action=erase while preventing disk saves)
sudo mkdir -p /run/llama-slots-ro && sudo chmod 0555 /run/llama-slots-ro
./llama-server \
  -m /run/model-tmpfs/Qwen3-4B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  --cache-ram 0 --cache-reuse 0 --no-cache-idle-slots --ctx-checkpoints 0 \
  --slot-prompt-similarity 0.0 --no-context-shift --slots --slot-save-path /run/llama-slots-ro \
  -c 8192 -np 1
```

Then instantiate `EnclaveIdentity(model_info, sha256_file("/run/model-tmpfs/Qwen3-4B-Q4_K_M.gguf"), eos_ids=..., n_vocab=...)` (which fetches a live SEV-SNP or TDX quote from `/sys/kernel/config/tsm/report` before dropping root privileges) and wrap `UpstreamProvider(UpstreamLlama("http://127.0.0.1:8080", eos_ids=..., parallel=1, cache_prompt=False, erase_slot=True), identity.signer, identity.model_info)` inside `TeeEnclaveServer`. `TeeEnclaveServer.__init__` fails closed if `cache_prompt=False, erase_slot=True, parallel=1, total_slots=1`, loopback URL, or matching `eos_ids` is not set.

### 4. Client Verification (Zero Trust in the Reverse Proxy / Network)
```python
from llmverify.tee import SnpTcbVersion, TeeVerifyingClient, make_amd_sev_snp_verifier
from llmverify.sampling import SamplingSpec

client = TeeVerifyingClient(
    "https://your-enclave-or-untrusted-proxy.example",
    expected_model_sha256="<sha256 of Qwen3-4B-Q4_K_M.gguf>",
    expected_snp_measurement_hex="<reproducible OVMF+kernel+initrd measurement>",
    signature_verifier=make_amd_sev_snp_verifier(
        product="Milan",  # or "Genoa" / "Turin" — uses pinned official AMD ARK SHA-256 + live KDS CRL/VCEK cache
        min_tcb=SnpTcbVersion(bl_spl=3, tee_spl=0, snp_spl=14, ucode_spl=115),
    ),
)
result = client.chat_completion(prompt_ids=[1, 2, 3], spec=SamplingSpec(mode="greedy", seed=42), max_tokens=32)
assert result["attestation"].hardware_attested and result["attestation"].ok
assert result["receipt_check"].ok
```

A ready-to-run CLI (`python -m llmverify.tee_cli serve|verify`) and GCP SEV-SNP quickstart script (`deploy/gcp-sev-snp-quickstart.sh`) are included for one-command deployment and client verification.

*(Note on browser WebCrypto: Python/CLI clients use ChaCha20-Poly1305 natively; for zero-dependency browser `crypto.subtle`, pair with AES-256-GCM or bundle a constant-time WASM ChaCha20-Poly1305 + RFC 8785 float serializer.)*

---

## Remaining Production Steps (Documented Blueprint)

To take this from a working protocol & local/cloud prototype to a **publicly auditable, zero-trust production deployment** that strangers can verify end-to-end without trusting the operator, two production components complete the chain:

### Piece 1 — Hardware Silicon Root-of-Trust Signature Verification
- **AMD SEV-SNP (implemented in `llmverify.tee.verify_sev_snp_cert_chain_and_signature` + `parse_amd_cert_chain` + `parse_amd_auxblob_certs`):**
  1. Fetch AMD's official certificate chain (`ASK` + `ARK` concatenated PEM — split via `parse_amd_cert_chain(chain_pem)`) and DER CRL for your CPU family (`Milan`, `Genoa`, or `Turin`) from AMD KDS (or extract VCEK/ASK/ARK directly from `configfs-tsm` `auxblob` via `parse_amd_auxblob_certs`):
     - `GET https://kdsintf.amd.com/vcek/v1/{product}/cert_chain`
     - `GET https://kdsintf.amd.com/vcek/v1/{product}/crl`
  2. Fetch the chip-specific `VCEK` certificate (DER) for the report's `chip_id` and `reported_tcb`:
     `GET https://kdsintf.amd.com/vcek/v1/{product}/{chip_id_hex}?blSPL=...&teeSPL=...&snpSPL=...&ucodeSPL=...` (plus `&fmcSPL=...` on Turin; Turin uses an 8-byte `hwID` in `chip_id[:8]`)
  3. Pass `verify_sev_snp_cert_chain_and_signature(raw_quote, vcek_bytes, ask_bytes, ark_bytes, expected_ark_sha256=..., min_tcb=..., crls=[crl_bytes])` as the `signature_verifier` callback in `TeeVerifyingClient`. Both PEM and raw DER bytes are supported natively, and verified directly against live `kdsintf.amd.com` Milan/Genoa/Turin PKI chains & CRLs. It verifies:
     - Pinned AMD `ARK` root SHA-256 fingerprint & 4096-bit RSA key sizes
     - `ARK` → `ASK` → `VCEK` RSASSA-PSS-SHA384 X.509 signatures, validity windows, `BasicConstraints`, and `KeyUsage`
     - Issuer-scoped CRL freshness (`lastUpdate <= now <= nextUpdate`), `crl_sign` usage, and non-revocation of `ASK`/`VCEK`
     - `VCEK` AMD `hwID` extension (`1.3.6.1.4.1.3704.1.4`) matches non-zero `report.chip_id` and TCB OIDs match `report.reported_tcb` (with `min_tcb` floor enforced across `reported_tcb`, `current_tcb`, `committed_tcb`, and `launch_tcb`)
     - `VCEK` ECDSA-P384-SHA384 signature over `raw_report[0x000:0x2A0]`
- **Intel TDX (DCAP Quote v4/v5):**
  - Use Intel's DCAP Quote Verification Library (`dcap-qvl` Rust/WASM or `intel-sgx-dcap` / `tappd`) as the `signature_verifier` callback to validate the Quote's ECDSA-P256 attestation key signature, QE Report, PCK certificate chain rooted in Intel's SGX Root CA, and TCB Info / CRL freshness.

### Piece 2 — Reproducible Enclave OS Image & Independent Measurement Verification
Without a reproducible image build, a pinned `MEASUREMENT` / `MRTD + RTMR0..3` hash only proves *the code didn't change*, not *what the code is*. To make the measurement independently reproducible by anyone on GitHub:
1. **Build a minimal, deterministic read-only guest image** containing only the pinned Linux kernel, initrd (with `llama-server` + `llmverify/tee.py`), and `systemd` unit (no SSH daemon, no writable rootfs, no runtime package/key fetches)—using **`mkosi`** (with `SOURCE_DATE_EPOCH` pinned) or **NixOS** (`nixos-generators` / `dstack` reproducible guest profile) backed by `dm-verity` or encrypted `tmpfs`.
2. **Compute the expected hardware measurement offline from source:**
   - **AMD SEV-SNP:** Run `sev-snp-measure --mode snp --vcpus=8 --vcpu-type=EPYC-v4 --ovmf=OVMF.fd --kernel=vmlinuz --initrd=initrd.img --append="console=ttyS0 ..."` to obtain the exact 48-byte `expected_snp_measurement_hex`.
   - **Intel TDX:** Rebuild `OVMF.inteltdx.fd` deterministically (`edk2` pinned commit) to obtain the exact 48-byte `MRTD`, and compute the exact `RTMR0`, `RTMR1`, `RTMR2` (firmware config, kernel, initrd/cmdline) plus `RTMR3` (runtime dm-verity root hash) digests.
3. **Publish the build recipe + measurement hashes** in GitHub Releases so any user's browser or CLI client can verify that the live enclave's silicon-signed quote matches the exact audited open-source code.
