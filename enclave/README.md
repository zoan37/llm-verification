# Reproducible Confidential AI Enclave Builds & Launch-Measurement Pinning

Hardware attestation (`llmverify xray`) proves that *some* image booted inside genuine AMD SEV-SNP, Intel TDX, or AWS Nitro silicon. **Reproducible enclave measurements** close the remaining trust gap by tying that hardware digest (`MRTD` / `RTMR3` / `LAUNCH_DIGEST` / `PCR0`) directly to a specific open-source commit, kernel/OVMF image, privacy-safe engine launch flags, and `dm-verity` weights Merkle root.

## End-to-end flow

1. **Audit your inference engine flags at build time** (fail CI if prompts leak to stdout/logs or KV bleeds across tenants):

   ```bash
   llmverify privacy --engine llama-server -- --log-disable --no-webui --cache-ram 0
   ```

2. **Compute deterministic hardware measurements & emit `enclave-manifest.json`**:

   - **Intel TDX (`MRTD` + `RTMR3`):**
     ```bash
     llmverify measure tdx \
       --firmware /path/to/OVMF_TDVF.fd \
       --rtmr-event "kernel_sha384=<hex>" \
       --rtmr-event "dm_verity_root=<hex>" \
       --weights /path/to/model.gguf \
       --git-commit "$(git rev-parse HEAD)" \
       --manifest-out enclave-manifest.json
     ```

   - **AMD SEV-SNP (`LAUNCH_DIGEST` per AMD SEV-SNP ABI Spec Section 7.3):**
     ```bash
     llmverify measure snp \
       --firmware /path/to/OVMF.fd \
       --base-gpa 0xffc00000 \
       --weights /path/to/model.gguf \
       --manifest-out enclave-manifest.json
     ```

   - **AWS Nitro Enclaves (`PCR0` / `PCR1` / `PCR2`):**
     ```bash
     llmverify measure nitro \
       --kernel /path/to/vmlinux \
       --ramdisk /path/to/initrd.cpio.gz \
       --ramdisk /path/to/app-layer.cpio.gz \
       --cmdline "console=ttyS0" \
       --manifest-out enclave-manifest.json
     ```

3. **Verify any live provider or saved quote against the manifest (100% offline, zero vendor oracles):**

   ```bash
   llmverify xray https://provider.example/v1/attestation/report \
     --fresh-nonce-param nonce \
     --manifest enclave-manifest.json \
     --require-gpu-binding
   ```

If the enclave boots a different firmware, injects an SSH daemon or debug flag, swaps model weights, or runs on the wrong silicon root, `llmverify xray` fails closed with exit code `1`.
