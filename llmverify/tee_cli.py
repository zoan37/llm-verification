"""CLI runner for zero-trust E2EE + Hardware TEE (AMD SEV-SNP / Intel TDX) inference (`llmverify.tee_cli`).

Examples:
  # Local dev smoke test (explicit --allow-unattested-dev):
  python -m llmverify.tee_cli serve --toy --allow-unattested-dev --port 8081
  python -m llmverify.tee_cli verify --url http://127.0.0.1:8081 --toy-model --allow-unattested-dev --allow-http-local

  # Production AMD SEV-SNP Confidential VM (bind loopback behind an untrusted TLS reverse proxy such as Caddy/nginx):
  sudo python -m llmverify.tee_cli serve \
    --upstream http://127.0.0.1:8080 \
    --model-file /run/model-tmpfs/Qwen3-4B-Q4_K_M.gguf \
    --model-name Qwen3-4B-Q4_K_M \
    --eos 151645,151643 --n-vocab 151936 \
    --host 127.0.0.1 --port 8081 --drop-privs-user nobody
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import pwd
import resource
import signal
import sys
import threading
import urllib.error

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
    try:
        vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer CSV {raw!r}") from exc
    if not vals:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list of integers")
    return vals


def _parse_tcb(raw: str) -> tuple[int, ...]:
    try:
        parts = tuple(int(x.strip()) for x in raw.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --min-tcb value {raw!r}") from exc
    if len(parts) not in (4, 5) or any(not (0 <= v <= 255) for v in parts):
        raise argparse.ArgumentTypeError(
            "--min-tcb must be 4 ints (bl,tee,snp,ucode) for Milan/Genoa or 5 ints (fmc,bl,tee,snp,ucode) for Turin, each 0..255"
        )
    return parts


def _build_tcb(parts: tuple[int, ...], product: str) -> SnpTcbVersion:
    if product == "Turin":
        if len(parts) != 5:
            raise ValueError("--amd-product Turin requires 5 --min-tcb values: fmc,bl,tee,snp,ucode")
        return SnpTcbVersion(fmc_spl=parts[0], bl_spl=parts[1], tee_spl=parts[2], snp_spl=parts[3], ucode_spl=parts[4])
    if len(parts) != 4:
        raise ValueError(f"--amd-product {product} requires 4 --min-tcb values: bl,tee,snp,ucode")
    return SnpTcbVersion(bl_spl=parts[0], tee_spl=parts[1], snp_spl=parts[2], ucode_spl=parts[3])


def _harden_process(*, no_new_privs: bool = False) -> None:
    """Disable core dumps, mark process non-dumpable (PR_SET_DUMPABLE=0), and restrict umask (R7 H2)."""
    os.umask(0o077)
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ValueError, OSError):
        pass
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        # R8 L2: explicit 64-bit variadic ABI types for Linux prctl(int, unsigned long x4)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        # PR_SET_DUMPABLE = 4 -> 0 prevents ptrace/coredump key leaks even under fs.suid_dumpable=2
        ctypes.set_errno(0)
        if libc.prctl(4, 0, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_DUMPABLE, 0) failed")
        if no_new_privs:
            # PR_SET_NO_NEW_PRIVS = 38 -> 1 blocks setuid/file-cap re-escalation
            ctypes.set_errno(0)
            if libc.prctl(38, 1, 0, 0, 0) != 0:
                raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS, 1) failed")


def _drop_privileges(username: str) -> None:
    """Drop root privileges immediately after one-time boot attestation from /sys/kernel/config/tsm/report (R5 / R7 H2)."""
    pw = pwd.getpwnam(username)
    if pw.pw_uid == 0 or pw.pw_gid == 0:
        raise ValueError(f"--drop-privs-user must be a non-root user/group (got uid={pw.pw_uid}, gid={pw.pw_gid})")
    os.initgroups(pw.pw_name, pw.pw_gid)
    if hasattr(os, "setresgid") and hasattr(os, "setresuid"):
        os.setresgid(pw.pw_gid, pw.pw_gid, pw.pw_gid)
        os.setresuid(pw.pw_uid, pw.pw_uid, pw.pw_uid)
    else:
        os.setgid(pw.pw_gid)
        os.setuid(pw.pw_uid)
    if os.getuid() != pw.pw_uid or os.geteuid() != pw.pw_uid or os.getgid() != pw.pw_gid or os.getegid() != pw.pw_gid:
        raise RuntimeError("privilege drop verification failed")
    _harden_process(no_new_privs=True)


def _cmd_serve(args: argparse.Namespace) -> int:
    _harden_process(no_new_privs=not bool(args.drop_privs_user))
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
        if args.drop_privs_user:
            _drop_privileges(args.drop_privs_user)
        provider = VerifiableProvider(model, ident.signer, ident.model_info)
    else:
        if not args.upstream or not args.model_file or not args.eos:
            print("error: --upstream, --model-file, and --eos are required unless --toy is set", file=sys.stderr)
            return 2
        model_sha = sha256_file(args.model_file)
        eos_ids = args.eos
        ident = EnclaveIdentity(
            {"name": args.model_name or os.path.basename(args.model_file)},
            model_sha,
            eos_ids=eos_ids,
            n_vocab=args.n_vocab,
            allow_unattested_dev=args.allow_unattested_dev,
        )
        if args.drop_privs_user:
            _drop_privileges(args.drop_privs_user)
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
    mode = args.mode or ("gumbel" if args.temperature > 0 else "greedy")
    if mode == "greedy" and args.temperature != 0.0:
        print("error: --mode greedy requires --temperature 0.0 (omit --mode to infer gumbel)", file=sys.stderr)
        return 2
    if mode == "gumbel" and args.temperature <= 0.0:
        print("error: --mode gumbel requires --temperature > 0", file=sys.stderr)
        return 2

    sig_verifier = None
    if args.amd_product:
        if not args.min_tcb:
            print("error: --min-tcb is required when --amd-product is set", file=sys.stderr)
            return 2
        sig_verifier = make_amd_sev_snp_verifier(
            product=args.amd_product,
            min_tcb=_build_tcb(args.min_tcb, args.amd_product),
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
        expected_tdx_mrconfigid_hex=args.tdx_mrconfigid,
        expected_tdx_mrservicetd_hex=args.tdx_mrservicetd,
        expected_tdx_mrsignerseam_hex=args.tdx_mrsignerseam,
        expected_tdx_mrseam_hex=args.tdx_mrseam,
        expected_eos_ids=args.expected_eos,
        expected_vocab=args.expected_vocab,
        allow_smt=args.allow_smt,
        allow_sept_ve=args.allow_sept_ve,
        allow_direct_mrtd_only=args.allow_direct_mrtd_only,
        allow_http_local=args.allow_http_local,
        allow_unattested_dev=args.allow_unattested_dev,
        signature_verifier=sig_verifier,
    )
    spec = SamplingSpec(
        mode=mode,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        seed=args.seed,
    )
    res = client.chat_completion(
        prompt_ids=args.prompt_ids,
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

    sp = sub.add_parser("serve", help="Run E2EE + TEE enclave HTTP server (bind loopback behind TLS proxy)")
    sp.add_argument("--toy", action="store_true", help="Serve built-in ToyLM (for dev testing)")
    sp.add_argument("--toy-seed", type=int, default=7)
    sp.add_argument("--upstream", help="Loopback llama-server URL (e.g. http://127.0.0.1:8080)")
    sp.add_argument("--model-file", help="Path to GGUF model on read-only tmpfs/dm-verity to hash into report_data")
    sp.add_argument("--model-name", help="Human-readable model name (defaults to basename of --model-file)")
    sp.add_argument("--eos", type=_parse_int_csv, help="Comma-separated EOS token IDs (e.g. 151645,151643)")
    sp.add_argument("--n-vocab", type=int, default=None)
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8081)
    sp.add_argument("--cors-origin", default=None)
    sp.add_argument("--max-concurrent", type=int, default=16)
    sp.add_argument("--drop-privs-user", default=None, help="Drop root to this user immediately after reading TSM boot quote")
    sp.add_argument("--allow-unattested-dev", action="store_true", help="Allow booting without hardware TEE (dev only)")

    vp = sub.add_parser("verify", help="Verify enclave quote + run E2EE request + verify llmverify-receipt-v2")
    vp.add_argument("--url", required=True)
    vp.add_argument("--toy-model", action="store_true", help="Expect ToyLM SHA-256")
    vp.add_argument("--toy-seed", type=int, default=7)
    vp.add_argument("--model-sha256", default=None)
    vp.add_argument("--snp-measurement", default=None)
    vp.add_argument("--amd-product", choices=sorted(AMD_ARK_SHA256), default=None)
    vp.add_argument("--min-tcb", type=_parse_tcb, default=None, help="Minimum TCB floor: bl,tee,snp,ucode (Milan/Genoa) or fmc,bl,tee,snp,ucode (Turin)")
    vp.add_argument("--expected-ark-sha256", default=None)
    vp.add_argument("--tdx-mrtd", default=None)
    vp.add_argument("--tdx-rtmr0", default=None)
    vp.add_argument("--tdx-rtmr1", default=None)
    vp.add_argument("--tdx-rtmr2", default=None)
    vp.add_argument("--tdx-rtmr3", default=None)
    vp.add_argument("--tdx-mrconfigid", default=None)
    vp.add_argument("--tdx-mrservicetd", default=None)
    vp.add_argument("--tdx-mrsignerseam", default=None)
    vp.add_argument("--tdx-mrseam", default=None)
    vp.add_argument("--expected-eos", type=_parse_int_csv, default=None)
    vp.add_argument("--expected-vocab", type=int, default=None)
    vp.add_argument("--prompt-ids", type=_parse_int_csv, default=[3, 5, 7, 11])
    vp.add_argument("--max-tokens", type=int, default=16)
    vp.add_argument("--mode", default=None, choices=["greedy", "gumbel"], help="Defaults to greedy if temp==0 else gumbel")
    vp.add_argument("--temperature", type=float, default=0.0)
    vp.add_argument("--top-k", type=int, default=20)
    vp.add_argument("--top-p", type=float, default=1.0)
    vp.add_argument("--min-p", type=float, default=0.0)
    vp.add_argument("--seed", type=int, default=42)
    vp.add_argument("--allow-smt", action="store_true")
    vp.add_argument("--allow-sept-ve", action="store_true")
    vp.add_argument("--allow-direct-mrtd-only", action="store_true")
    vp.add_argument("--allow-http-local", action="store_true")
    vp.add_argument("--allow-unattested-dev", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "serve":
            return _cmd_serve(args)
        return _cmd_verify(args)
    except (ValueError, RuntimeError, OSError, urllib.error.URLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
