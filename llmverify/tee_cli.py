"""CLI runner for zero-trust E2EE + Hardware TEE (AMD SEV-SNP / Intel TDX) inference (`llmverify.tee_cli`).

Examples:
  # Local dev smoke test (explicit --allow-unattested-dev):
  python -m llmverify.tee_cli serve --toy --allow-unattested-dev --port 8443
  python -m llmverify.tee_cli verify --url http://127.0.0.1:8443 --toy-model --allow-unattested-dev --allow-http-local

  # Production AMD SEV-SNP Confidential VM (GCP c3d / EPYC 7003+):
  python -m llmverify.tee_cli serve \
    --upstream http://127.0.0.1:8080 \
    --model-file /run/model-tmpfs/Qwen3-4B-Q4_K_M.gguf \
    --model-name Qwen3-4B-Q4_K_M \
    --eos 151645,151643 --n-vocab 151936 --host 0.0.0.0 --port 8443
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import threading

from .provider import VerifiableProvider
from .sampling import SamplingSpec
from .tee import (
    AMD_ARK_SHA256,
    EnclaveIdentity,
    SnpTcbVersion,
    TeeEnclaveServer,
    TeeVerifyingClient,
    make_amd_sev_snp_verifier,
    sha256_file,
)
from .toy import ToyLM
from .upstream import UpstreamLlama, UpstreamProvider


def _parse_int_csv(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list of integers")
    return vals


def _parse_tcb(raw: str) -> SnpTcbVersion:
    parts = [int(x.strip()) for x in raw.split(",")]
    if len(parts) == 4:
        return SnpTcbVersion(bl_spl=parts[0], tee_spl=parts[1], snp_spl=parts[2], ucode_spl=parts[3])
    if len(parts) == 5:
        return SnpTcbVersion(bl_spl=parts[0], tee_spl=parts[1], snp_spl=parts[2], ucode_spl=parts[3], fmc_spl=parts[4])
    raise argparse.ArgumentTypeError("--min-tcb must be bl,tee,snp,ucode or bl,tee,snp,ucode,fmc")


def _cmd_serve(args: argparse.Namespace) -> int:
    if args.toy:
        model = ToyLM(weights_seed=args.toy_seed)
        model_sha = hashlib.sha256(f"toy-lm-seed-{args.toy_seed}".encode("ascii")).hexdigest()
        ident = EnclaveIdentity(
            {"name": f"toy-lm-seed-{args.toy_seed}"},
            model_sha,
            eos_ids=model.eos_ids,
            n_vocab=model.n_vocab,
            allow_unattested_dev=args.allow_unattested_dev,
        )
        provider = VerifiableProvider(model, ident.signer, ident.model_info)
    else:
        if not args.upstream or not args.model_file or not args.eos:
            print("error: --upstream, --model-file, and --eos are required unless --toy is set", file=sys.stderr)
            return 2
        model_sha = sha256_file(args.model_file)
        eos_ids = _parse_int_csv(args.eos)
        ident = EnclaveIdentity(
            {"name": args.model_name or args.model_file},
            model_sha,
            eos_ids=eos_ids,
            n_vocab=args.n_vocab,
            allow_unattested_dev=args.allow_unattested_dev,
        )
        up = UpstreamLlama(args.upstream, eos_ids=eos_ids, parallel=1, cache_prompt=False, erase_slot=True)
        provider = UpstreamProvider(up, ident.signer, ident.model_info, eos_ids=eos_ids)

    srv = TeeEnclaveServer(
        provider,
        ident,
        host=args.host,
        port=args.port,
        cors_origin=args.cors_origin,
        max_concurrent_requests=args.max_concurrent,
    )
    print(
        json.dumps(
            {
                "listening": srv.base_url,
                "tee_type": ident.tee_type,
                "hardware_attested": ident.hardware_attested,
                "model_sha256": ident.model_sha256.hex(),
                "hpke_pub_hex": ident.hpke_pub.hex(),
                "ed25519_pub_hex": ident.ed25519_pub.hex(),
                "report_data_hex": ident.report_data.hex(),
            },
            indent=2,
        ),
        flush=True,
    )
    stop_ev = threading.Event()

    def _handle_sig(_signum, _frame):
        stop_ev.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    srv.start_background()
    try:
        while not stop_ev.wait(0.5):
            pass
    finally:
        srv.close()
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    model_sha = (
        hashlib.sha256(f"toy-lm-seed-{args.toy_seed}".encode("ascii")).hexdigest()
        if args.toy_model
        else args.model_sha256
    )
    sig_verifier = None
    if args.amd_product:
        if not args.min_tcb:
            print("error: --min-tcb is required when --amd-product is set", file=sys.stderr)
            return 2
        sig_verifier = make_amd_sev_snp_verifier(
            product=args.amd_product,
            min_tcb=_parse_tcb(args.min_tcb),
            expected_ark_sha256=args.expected_ark_sha256,
        )

    client = TeeVerifyingClient(
        args.url,
        expected_model_sha256=model_sha,
        expected_snp_measurement_hex=args.snp_measurement,
        expected_tdx_mrtd_hex=args.tdx_mrtd,
        expected_tdx_rtmr0_hex=args.tdx_rtmr0,
        expected_tdx_rtmr1_hex=args.tdx_rtmr1,
        expected_tdx_rtmr2_hex=args.tdx_rtmr2,
        expected_tdx_rtmr3_hex=args.tdx_rtmr3,
        expected_eos_ids=_parse_int_csv(args.expected_eos) if args.expected_eos else None,
        expected_vocab=args.expected_vocab,
        allow_smt=args.allow_smt,
        allow_http_local=args.allow_http_local,
        allow_unattested_dev=args.allow_unattested_dev,
        signature_verifier=sig_verifier,
    )
    spec = SamplingSpec(mode=args.mode, temperature=args.temperature, top_k=args.top_k, seed=args.seed)
    res = client.chat_completion(
        prompt_ids=_parse_int_csv(args.prompt_ids),
        spec=spec,
        max_tokens=args.max_tokens,
    )
    print(
        json.dumps(
            {
                "attestation_ok": res["attestation"].ok,
                "tee_type": res["attestation"].tee_type,
                "hardware_attested": res["attestation"].hardware_attested,
                "model_sha256": res["attestation"].model_sha256,
                "receipt_ok": res["receipt_check"].ok,
                "text": res["text"],
                "receipt": res["receipt"].to_dict(),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmverify.tee_cli", description="Zero-trust E2EE + Hardware TEE LLM runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="Run E2EE + TEE enclave HTTP server")
    sp.add_argument("--toy", action="store_true", help="Serve built-in ToyLM (for dev testing)")
    sp.add_argument("--toy-seed", type=int, default=7)
    sp.add_argument("--upstream", help="Loopback llama-server URL (e.g. http://127.0.0.1:8080)")
    sp.add_argument("--model-file", help="Path to GGUF model on tmpfs/dm-verity to hash into report_data")
    sp.add_argument("--model-name", help="Human-readable model name")
    sp.add_argument("--eos", help="Comma-separated EOS token IDs (e.g. 151645,151643)")
    sp.add_argument("--n-vocab", type=int, default=None)
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8443)
    sp.add_argument("--cors-origin", default=None)
    sp.add_argument("--max-concurrent", type=int, default=16)
    sp.add_argument("--allow-unattested-dev", action="store_true", help="Allow booting without hardware TEE (dev only)")

    vp = sub.add_parser("verify", help="Verify enclave quote + run E2EE request + verify llmverify-receipt-v2")
    vp.add_argument("--url", required=True)
    vp.add_argument("--toy-model", action="store_true", help="Expect ToyLM SHA-256")
    vp.add_argument("--toy-seed", type=int, default=7)
    vp.add_argument("--model-sha256", default=None)
    vp.add_argument("--snp-measurement", default=None)
    vp.add_argument("--amd-product", choices=sorted(AMD_ARK_SHA256), default=None)
    vp.add_argument("--min-tcb", default=None, help="Minimum TCB floor: bl,tee,snp,ucode[,fmc]")
    vp.add_argument("--expected-ark-sha256", default=None)
    vp.add_argument("--tdx-mrtd", default=None)
    vp.add_argument("--tdx-rtmr0", default=None)
    vp.add_argument("--tdx-rtmr1", default=None)
    vp.add_argument("--tdx-rtmr2", default=None)
    vp.add_argument("--tdx-rtmr3", default=None)
    vp.add_argument("--expected-eos", default=None)
    vp.add_argument("--expected-vocab", type=int, default=None)
    vp.add_argument("--prompt-ids", default="3,5,7,11")
    vp.add_argument("--max-tokens", type=int, default=16)
    vp.add_argument("--mode", default="greedy", choices=["greedy", "gumbel"])
    vp.add_argument("--temperature", type=float, default=0.0)
    vp.add_argument("--top-k", type=int, default=20)
    vp.add_argument("--seed", type=int, default=42)
    vp.add_argument("--allow-smt", action="store_true")
    vp.add_argument("--allow-http-local", action="store_true")
    vp.add_argument("--allow-unattested-dev", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "serve":
        return _cmd_serve(args)
    return _cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
