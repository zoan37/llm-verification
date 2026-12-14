"""Universal 4-Root Offline Confidential AI X-Ray.

Accepts ANY raw hardware attestation blob (hex, base64, raw bytes, or provider
JSON payload — including dual CPU+GPU `/v1/attestation/report`, Maple Nitro
`{"attestation_document": ...}`, standalone NVIDIA SPDM JSON, or `llmverify`
AMD SEV-SNP envelopes) or a live HTTPS attestation URL, auto-detects every
silicon root present (AMD SEV-SNP, Intel TDX DCAP v4/v5, NVIDIA Hopper/Blackwell
SPDM + RIMs, AWS Nitro Enclaves CBOR/COSE_Sign1), runs all matching zero-oracle
offline cryptographic verifiers, and returns a unified X-Ray passport.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import secrets
import struct
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Union

from llmverify.gpu_attest import (
    verify_nvidia_gpu_attestation,
    verify_nvidia_payload,
)
from llmverify.nitro_attest import verify_nitro_attestation
from llmverify.tdx_attest import (
    TDX_TEE_TYPE,
    replay_dstack_rtmrs,
    verify_dstack_compose_hash,
    verify_tdx_quote,
)
from llmverify.tee import (
    AMD_ARK_SHA256,
    parse_amd_auxblob_certs,
    parse_sev_snp_report,
    verify_attestation_document,
    verify_sev_snp_cert_chain_and_signature,
)


@dataclass
class SiliconCheck:
    silicon: str  # "intel_tdx" | "aws_nitro" | "nvidia_gpu" | "amd_sev_snp"
    ok: bool
    summary: str
    measurements: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass
class XrayReport:
    ok: bool
    detected_roots: list[str] = field(default_factory=list)
    checks: list[SiliconCheck] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    gpu_cpu_bound: Optional[bool] = None
    source: str = "bytes"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "source": self.source,
            "detected_roots": list(self.detected_roots),
            "gpu_cpu_bound": self.gpu_cpu_bound,
            "checks": [
                {
                    "silicon": c.silicon,
                    "ok": c.ok,
                    "summary": c.summary,
                    "measurements": dict(c.measurements),
                    "errors": list(c.errors),
                }
                for c in self.checks
            ],
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }

    def format_passport(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [
            f"=== Confidential AI Hardware X-Ray [{status}] ===",
            f"Source: {self.source}",
            f"Detected silicon roots: {', '.join(self.detected_roots) or 'none'}",
        ]
        if self.gpu_cpu_bound is not None:
            bind_tag = "NONCE-CONSISTENT" if self.gpu_cpu_bound else "UNBOUND (GPU-splice / mismatch risk)"
            lines.append(f"CPU<->GPU nonce consistency: {bind_tag}")
        for chk in self.checks:
            tag = "PASS" if chk.ok else "FAIL"
            lines.append(f"  [{tag}] {chk.silicon}: {chk.summary}")
            for k, v in chk.measurements.items():
                short = v if len(v) <= 40 else (v[:20] + "..." + v[-12:])
                lines.append(f"         {k}={short}")
            for err in chk.errors:
                lines.append(f"         ERR: {err}")
        for warn in self.warnings:
            lines.append(f"  WARN: {warn}")
        for err in self.errors:
            lines.append(f"  ERR: {err}")
        return "\n".join(lines)


def _check_cpu_gpu_binding(cpu_report_data_hex: str, gpu_nonce_hex: str) -> bool:
    """Return True if CPU TEE report_data cryptographically commits to the GPU SPDM nonce."""
    try:
        rd = bytes.fromhex(cpu_report_data_hex.removeprefix("0x"))
        gn = bytes.fromhex(gpu_nonce_hex.removeprefix("0x"))
    except ValueError:
        return False
    if not rd or not gn:
        return False
    gn_sha = hashlib.sha256(gn).digest()
    if gn in rd or gn_sha in rd:
        return True
    # Also check ASCII hex substring binding (used by some dstack/Cvm wrappers)
    if gpu_nonce_hex.lower().encode("ascii") in rd:
        return True
    return False


def _try_decode_bytes(raw_input: Union[bytes, bytearray, str]) -> Optional[bytes]:
    if isinstance(raw_input, (bytes, bytearray)):
        return bytes(raw_input)
    s = raw_input.strip()
    if s.startswith(("0x", "0X")):
        s = s[2:]
    if len(s) >= 8 and len(s) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in s):
        try:
            return bytes.fromhex(s)
        except ValueError:
            pass
    try:
        pad = "=" * ((4 - len(s) % 4) % 4)
        return base64.b64decode(s + pad, validate=True)
    except Exception:
        return None


def _looks_like_tdx_quote(b: bytes) -> bool:
    if len(b) < 632:
        return False
    ver, att_type, tee_type = struct.unpack_from("<HHI", b, 0)
    return ver in (4, 5) and att_type == 2 and tee_type == TDX_TEE_TYPE


def _looks_like_nitro_cose(b: bytes) -> bool:
    if len(b) < 128:
        return False
    # COSE_Sign1: untagged 4-element array (0x84) or tag 18 (0xd2 0x84)
    return b[0] == 0x84 or (b[0] == 0xD2 and b[1] == 0x84)


def _looks_like_sev_snp_report(b: bytes) -> bool:
    if len(b) < 1184:
        return False
    ver, _guest_svn = struct.unpack_from("<II", b, 0)
    sig_algo = struct.unpack_from("<I", b, 0x34)[0]
    return ver in (2, 3, 4, 5) and sig_algo == 1


def xray_attestation(
    raw_input: Union[bytes, bytearray, str, Mapping[str, Any]],
    *,
    source: str = "input",
    expected_nonce: Optional[Union[bytes, str]] = None,
    expected_report_data: Optional[Union[bytes, str]] = None,
    expected_mrtd: Optional[str] = None,
    expected_rtmr3: Optional[str] = None,
    expected_measurement: Optional[str] = None,
    expected_model_sha256: Optional[str] = None,
    expected_pcrs: Optional[Mapping[int, str]] = None,
    manifest: Optional[Any] = None,
    rim_xmls: Optional[Sequence[Union[bytes, str]]] = None,
    allow_debug: bool = False,
    require_gpu_binding: bool = False,
    now_utc: Optional[datetime.datetime] = None,
) -> XrayReport:
    """Auto-detect all silicon roots in an attestation payload and verify offline."""
    rep = XrayReport(ok=False, source=source)

    loaded_manifest = None
    if manifest is not None:
        from llmverify.measure import EnclaveManifest, verify_manifest_consistency

        try:
            loaded_manifest = EnclaveManifest.load(manifest)
        except Exception as exc:
            rep.errors.append(f"invalid enclave manifest: {exc}")
            return rep
        m_errs = verify_manifest_consistency(loaded_manifest)
        if m_errs:
            rep.errors.extend(f"manifest consistency: {e}" for e in m_errs)
            return rep
        if expected_mrtd is None and loaded_manifest.expected_mrtd:
            expected_mrtd = loaded_manifest.expected_mrtd
        if expected_rtmr3 is None and loaded_manifest.expected_rtmr3:
            expected_rtmr3 = loaded_manifest.expected_rtmr3
        if expected_measurement is None and loaded_manifest.expected_measurement:
            expected_measurement = loaded_manifest.expected_measurement
        if expected_model_sha256 is None and loaded_manifest.weights_sha256:
            expected_model_sha256 = loaded_manifest.weights_sha256
        if loaded_manifest.expected_pcrs:
            merged_pcrs = dict(loaded_manifest.expected_pcrs)
            if expected_pcrs:
                merged_pcrs.update({int(k): str(v) for k, v in expected_pcrs.items()})
            expected_pcrs = merged_pcrs

    def _finalize_manifest(report: XrayReport) -> XrayReport:
        if loaded_manifest is not None:
            if loaded_manifest.silicon not in report.detected_roots:
                report.errors.append(
                    f"manifest requires silicon {loaded_manifest.silicon!r}, "
                    f"but attestation only contained {report.detected_roots}"
                )
        report.ok = all(c.ok for c in report.checks) and len(report.checks) > 0 and len(report.errors) == 0
        return report

    # 1. Check if JSON dict (either directly or encoded as str/bytes)
    obj: Optional[Mapping[str, Any]] = None
    if isinstance(raw_input, Mapping):
        obj = raw_input
    elif isinstance(raw_input, (str, bytes, bytearray)):
        raw_s = raw_input.decode("utf-8", "ignore") if isinstance(raw_input, (bytes, bytearray)) else raw_input
        if raw_s.lstrip().startswith("{"):
            try:
                parsed = json.loads(raw_s)
                if isinstance(parsed, dict):
                    obj = parsed
            except Exception as e:
                rep.errors.append(f"invalid JSON payload: {e}")
                return rep

    if obj is not None:
        # 1.0 Unwrap Tesseract `node_public` JSON (`{address, enc_pubkey, models, tee_attestation}`)
        if isinstance(obj.get("tee_attestation"), Mapping) and obj.get("address") and obj.get("enc_pubkey"):
            from llmverify.forensics import check_engine_privacy_config

            inner = dict(obj["tee_attestation"])
            pol = inner.get("privacy_policy")
            pol_sha = ""
            if isinstance(pol, Mapping):
                pa = check_engine_privacy_config(
                    str(pol.get("engine") or ""),
                    argv=pol.get("argv") or (),
                    env=pol.get("env") or {},
                    cache_prompt=bool(pol.get("cache_prompt", False)),
                    multi_tenant=bool(pol.get("multi_tenant", True)),
                )
                pol_sha = pa.policy_sha256
                if not pa.ok:
                    rep.errors.extend(f"tesseract privacy_policy: {p}" for p in pa.problems)
            else:
                rep.errors.append("tesseract tee_attestation missing privacy_policy")
            models_list = obj.get("models") or []
            primary_sha = (
                str(expected_model_sha256)
                if expected_model_sha256
                else (
                    str(models_list[0].get("model_sha256") or "")
                    if (isinstance(models_list, list) and models_list and isinstance(models_list[0], Mapping))
                    else ""
                )
            )
            ch_nonce = str(inner.get("challenge_nonce") or "").strip().lower().removeprefix("0x")
            if expected_nonce is not None:
                exp_n_hex = (
                    expected_nonce.hex()
                    if isinstance(expected_nonce, (bytes, bytearray))
                    else str(expected_nonce).strip().lower().removeprefix("0x")
                )
                if ch_nonce != exp_n_hex:
                    rep.errors.append(
                        f"tesseract challenge_nonce mismatch: got {ch_nonce[:16]!r}, expected {exp_n_hex[:16]!r}"
                    )
                    return rep
            try:
                addr_b = bytes.fromhex(str(obj["address"]).strip().lower().removeprefix("0x"))
                enc_b = base64.b64decode(str(obj["enc_pubkey"]).strip(), validate=True)
                m_b = bytes.fromhex(primary_sha.strip().lower().removeprefix("0x")) if primary_sha else b""
                p_b = bytes.fromhex(pol_sha) if pol_sha else b""
                n_b = bytes.fromhex(ch_nonce) if ch_nonce else b""
                h1 = hashlib.sha256(
                    b"tesseract-tee-v1:node\0"
                    + addr_b + enc_b
                    + len(m_b).to_bytes(2, "big") + m_b
                    + len(p_b).to_bytes(2, "big") + p_b
                ).digest()
                h2 = hashlib.sha256(b"tesseract-tee-v1:key\0" + enc_b + addr_b + n_b).digest()
                expected_report_data = (h1 + h2).hex()
            except Exception as exc:
                rep.errors.append(f"invalid tesseract node binding fields: {exc}")
                return rep
            obj = inner

        # 1.0 Multi-enclave dstack / NEAR AI bundle (`gateway_attestation` + `model_attestations`)
        if isinstance(obj.get("gateway_attestation"), Mapping) or isinstance(obj.get("model_attestations"), list):
            exp_n_hex = (
                expected_nonce.hex()
                if isinstance(expected_nonce, (bytes, bytearray))
                else (str(expected_nonce).strip().lower().removeprefix("0x") if expected_nonce is not None else None)
            )
            has_model_nodes = isinstance(obj.get("model_attestations"), list) and len(obj["model_attestations"]) > 0
            gw_obj = obj.get("gateway_attestation")
            gw_rd_hex = ""
            if isinstance(gw_obj, Mapping) and isinstance(gw_obj.get("intel_quote"), str):
                if "intel_tdx" not in rep.detected_roots:
                    rep.detected_roots.append("intel_tdx")
                # Enforce MRTD/RTMR3/report_data pins on gateway when there are no model nodes
                gw_r = verify_tdx_quote(
                    gw_obj["intel_quote"],
                    expected_mrtd=(expected_mrtd if not has_model_nodes else None),
                    expected_rtmr3=(expected_rtmr3 if not has_model_nodes else None),
                    expected_report_data=(expected_report_data if not has_model_nodes else None),
                    allow_debug=allow_debug,
                    now=now_utc,
                )
                gw_errs = list(gw_r.errors)
                gw_q = gw_r.quote
                gw_tags: list[str] = []
                if gw_q is not None:
                    gw_rd_hex = gw_q.report_data_hex
                    if exp_n_hex and not _check_cpu_gpu_binding(gw_rd_hex, exp_n_hex):
                        gw_errs.append(f"gateway report_data missing fresh nonce {exp_n_hex[:16]}...")
                    if gw_obj.get("event_log"):
                        rtmr_ok = replay_dstack_rtmrs(gw_obj["event_log"], gw_q)
                        if not all(rtmr_ok.values()):
                            gw_errs.append(f"gateway RTMR replay failed: {rtmr_ok}")
                        else:
                            gw_tags.append("RTMR0-3")
                if gw_obj.get("info"):
                    ch_ok = verify_dstack_compose_hash(
                        gw_obj["info"],
                        event_log=gw_obj.get("event_log"),
                        quote=gw_q,
                    )
                    if ch_ok is False:
                        gw_errs.append("gateway compose_hash verification failed (app_compose or RTMR3 binding)")
                    elif ch_ok is True:
                        gw_tags.append("compose")
                gw_ok = bool(gw_r.ok) and not gw_errs
                tag_str = (", " + "+".join(gw_tags)) if gw_tags else ""
                rep.checks.append(
                    SiliconCheck(
                        silicon="intel_tdx",
                        ok=gw_ok,
                        summary=(
                            f"Gateway Intel TDX v{gw_q.version} verified (FMSPC={gw_r.pck_extensions.fmspc_hex if gw_r.pck_extensions else '?'}{tag_str})"
                            if gw_ok and gw_q
                            else "Gateway Intel TDX verification failed"
                        ),
                        measurements=(
                            {"role": "gateway", "mrtd": gw_q.mrtd_hex, "rtmr3": gw_q.rtmr3_hex, "report_data": gw_q.report_data_hex}
                            if gw_q
                            else {"role": "gateway"}
                        ),
                        errors=gw_errs,
                    )
                )

            # Optional Ed25519 OHTTP key config check
            if isinstance(obj.get("ohttp_attestation"), Mapping) and isinstance(obj.get("ohttp_key_config"), str):
                oatt = obj["ohttp_attestation"]
                try:
                    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

                    pub_hex = str(oatt.get("signing_key") or "").strip().lower().removeprefix("0x")
                    sig_hex = str(oatt.get("signature") or "").strip().lower().removeprefix("0x")
                    cfg_hex = str(obj["ohttp_key_config"]).strip().lower().removeprefix("0x")
                    Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex)).verify(
                        bytes.fromhex(sig_hex), bytes.fromhex(cfg_hex)
                    )
                    chained = bool(gw_rd_hex and pub_hex and gw_rd_hex.lower().startswith(pub_hex))
                    if not chained:
                        rep.warnings.append(
                            "OHTTP Ed25519 signature verified, but gateway quote is not in ed25519 signing_algo mode "
                            "(fetch signing_algo=ed25519 to chain OHTTP key directly into TDX report_data)"
                        )
                except Exception as exc:
                    rep.errors.append(f"OHTTP Ed25519 key config verification failed: {exc}")

            # Verify each model node (TDX + RTMR + compose_hash + NVIDIA SPDM/RIMs + compose_manager TDX)
            nodes_list = obj.get("model_attestations") or []
            all_bound: list[bool] = []
            for idx, node in enumerate(nodes_list):
                if not isinstance(node, Mapping):
                    continue
                node_rd_hex = ""
                if isinstance(node.get("intel_quote"), str):
                    if "intel_tdx" not in rep.detected_roots:
                        rep.detected_roots.append("intel_tdx")
                    nr = verify_tdx_quote(
                        node["intel_quote"],
                        expected_mrtd=expected_mrtd,
                        expected_rtmr3=expected_rtmr3,
                        expected_report_data=expected_report_data,
                        allow_debug=allow_debug,
                        now=now_utc,
                    )
                    n_errs = list(nr.errors)
                    nq = nr.quote
                    n_tags: list[str] = []
                    if nq is not None:
                        node_rd_hex = nq.report_data_hex
                        if exp_n_hex and not _check_cpu_gpu_binding(node_rd_hex, exp_n_hex):
                            n_errs.append(f"node[{idx}] report_data missing fresh nonce {exp_n_hex[:16]}...")
                        if node.get("event_log"):
                            rtmr_ok = replay_dstack_rtmrs(node["event_log"], nq)
                            if not all(rtmr_ok.values()):
                                n_errs.append(f"node[{idx}] RTMR replay failed: {rtmr_ok}")
                            else:
                                n_tags.append("RTMR0-3")
                    if node.get("info"):
                        ch_ok = verify_dstack_compose_hash(
                            node["info"],
                            event_log=node.get("event_log"),
                            quote=nq,
                        )
                        if ch_ok is False:
                            n_errs.append(f"node[{idx}] compose_hash verification failed (app_compose or RTMR3 binding)")
                        elif ch_ok is True:
                            n_tags.append("compose")
                    n_ok = bool(nr.ok) and not n_errs
                    nt_str = (", " + "+".join(n_tags)) if n_tags else ""
                    rep.checks.append(
                        SiliconCheck(
                            silicon="intel_tdx",
                            ok=n_ok,
                            summary=(
                                f"Model node[{idx}] Intel TDX v{nq.version} verified (FMSPC={nr.pck_extensions.fmspc_hex if nr.pck_extensions else '?'}{nt_str})"
                                if n_ok and nq
                                else f"Model node[{idx}] Intel TDX verification failed"
                            ),
                            measurements=(
                                {"role": f"model_node_{idx}", "mrtd": nq.mrtd_hex, "rtmr3": nq.rtmr3_hex, "report_data": nq.report_data_hex}
                                if nq
                                else {"role": f"model_node_{idx}"}
                            ),
                            errors=n_errs,
                        )
                    )

                nv_p = node.get("nvidia_payload")
                if isinstance(nv_p, str) and nv_p.lstrip().startswith("{"):
                    try:
                        nv_p = json.loads(nv_p)
                    except Exception:
                        pass
                if isinstance(nv_p, dict) and "evidence_list" in nv_p:
                    if "nvidia_gpu" not in rep.detected_roots:
                        rep.detected_roots.append("nvidia_gpu")
                    ok_nv, gpus, nv_errs = verify_nvidia_payload(
                        nv_p, expected_nonce_hex=exp_n_hex, rim_xmls=rim_xmls, now_utc=now_utc
                    )
                    rim_m = sum(g.rim_registers_matched for g in gpus)
                    rim_c = sum(g.rim_registers_checked for g in gpus)
                    rim_tag = f"RIM={rim_m}/{rim_c}" if rim_xmls else "RIMs=no"
                    g_nonce = gpus[0].request_nonce_hex if gpus else ""
                    if node_rd_hex and g_nonce:
                        all_bound.append(_check_cpu_gpu_binding(node_rd_hex, g_nonce))
                    rep.checks.append(
                        SiliconCheck(
                            silicon="nvidia_gpu",
                            ok=ok_nv,
                            summary=(
                                f"Model node[{idx}] NVIDIA SPDM verified ({len(gpus)} GPU(s), {rim_tag})"
                                if ok_nv
                                else f"Model node[{idx}] NVIDIA SPDM failed ({len(nv_errs)} error(s))"
                            ),
                            measurements={
                                "role": f"model_node_{idx}",
                                "driver": gpus[0].driver_version if gpus else "",
                                "vbios": gpus[0].vbios_version if gpus else "",
                                "rim_matched": str(rim_m),
                                "rim_checked": str(rim_c),
                                "request_nonce": g_nonce,
                            },
                            errors=list(nv_errs),
                        )
                    )

                cm = node.get("compose_manager_attestation")
                if isinstance(cm, Mapping) and isinstance(cm.get("quote"), str):
                    cm_r = verify_tdx_quote(cm["quote"], allow_debug=allow_debug, now=now_utc)
                    cm_errs = list(cm_r.errors)
                    cm_q = cm_r.quote
                    if cm_q is not None:
                        ah = str(cm.get("actions_hash") or "").lower().removeprefix("0x")
                        if ah and cm_q.report_data_hex[:64].lower() != ah:
                            cm_errs.append(f"node[{idx}] compose-manager actions_hash mismatch")
                        if exp_n_hex and not _check_cpu_gpu_binding(cm_q.report_data_hex, exp_n_hex):
                            cm_errs.append(f"node[{idx}] compose-manager quote missing fresh nonce")
                    cm_ok = bool(cm_r.ok) and not cm_errs
                    rep.checks.append(
                        SiliconCheck(
                            silicon="intel_tdx",
                            ok=cm_ok,
                            summary=(
                                f"Model node[{idx}] compose-manager TDX v{cm_q.version} verified"
                                if cm_ok and cm_q
                                else f"Model node[{idx}] compose-manager TDX verification failed"
                            ),
                            measurements={"role": f"compose_manager_{idx}", "actions_hash": str(cm.get("actions_hash") or "")},
                            errors=cm_errs,
                        )
                    )

            if all_bound:
                rep.gpu_cpu_bound = all(all_bound)
                if not rep.gpu_cpu_bound:
                    msg = "One or more model nodes failed CPU<->GPU nonce consistency check"
                    rep.warnings.append(msg)
                    if require_gpu_binding:
                        rep.errors.append(msg)
            elif require_gpu_binding:
                rep.gpu_cpu_bound = False
                rep.errors.append(
                    "require_gpu_binding=True requested, but bundle contained no GPU SPDM evidence bound to CPU TEE"
                )
            return _finalize_manifest(rep)

        # 1a. llmverify AMD SEV-SNP envelope or Tesseract `sev_snp_report_b64` + `certs_pem`
        if "quote_b64" in obj and ("aux_certs_b64" in obj or "vcek_pem" in obj):
            rep.detected_roots.append("amd_sev_snp")
            try:
                v = verify_attestation_document(dict(obj))
                snp_errs = list(v.problems)
                got_rd = v.report_data.hex().lower() if isinstance(v.report_data, bytes) else ""
                got_meas = ""
                if isinstance(obj.get("quote_b64"), str):
                    try:
                        raw_q = base64.b64decode(obj["quote_b64"], validate=False)
                        if len(raw_q) >= 0xC0:
                            got_meas = parse_sev_snp_report(raw_q).measurement.hex().lower()
                    except Exception:
                        pass
                if expected_measurement is not None:
                    exp_m = str(expected_measurement).strip().lower().removeprefix("0x")
                    if got_meas != exp_m:
                        snp_errs.append(
                            f"AMD SEV-SNP measurement mismatch: got {got_meas[:16]}..., expected {exp_m[:16]}..."
                        )
                if expected_report_data is not None:
                    exp_rd = (
                        expected_report_data.hex().lower()
                        if isinstance(expected_report_data, (bytes, bytearray))
                        else str(expected_report_data).strip().lower().removeprefix("0x")
                    )
                    if got_rd != exp_rd:
                        snp_errs.append(
                            f"AMD SEV-SNP report_data mismatch: got {got_rd[:16]}..., expected {exp_rd[:16]}..."
                        )
                snp_ok = bool(v.ok) and len(snp_errs) == 0
                rep.checks.append(
                    SiliconCheck(
                        silicon="amd_sev_snp",
                        ok=snp_ok,
                        summary=(
                            f"AMD SEV-SNP verified (tee_type={v.tee_type}, hw={v.hardware_attested})"
                            if snp_ok
                            else "AMD SEV-SNP verification failed"
                        ),
                        measurements={
                            k: val
                            for k, val in {
                                "measurement": got_meas,
                                "model_sha256": v.model_sha256 or "",
                                "report_data": got_rd,
                            }.items()
                            if val
                        },
                        errors=snp_errs,
                    )
                )
            except Exception as e:
                rep.checks.append(SiliconCheck("amd_sev_snp", False, "SEV-SNP error", errors=[str(e)]))
        elif isinstance(obj.get("sev_snp_report_b64"), str) and obj["sev_snp_report_b64"].strip():
            rep.detected_roots.append("amd_sev_snp")
            try:
                from cryptography import x509 as _x509
                from cryptography.hazmat.primitives import hashes as _hashes

                raw_snp = base64.b64decode(obj["sev_snp_report_b64"].strip(), validate=True)
                parsed_snp = parse_sev_snp_report(raw_snp)
                snp_errs: list[str] = []
                if parsed_snp.debug_allowed and not allow_debug:
                    snp_errs.append("AMD SEV-SNP policy has DEBUG=1")
                if parsed_snp.vmpl != 0:
                    snp_errs.append(f"AMD SEV-SNP VMPL={parsed_snp.vmpl} (expected 0)")
                if parsed_snp.migrate_ma_allowed:
                    snp_errs.append("AMD SEV-SNP policy has MIGRATE_MA=1")
                if parsed_snp.smt_allowed and not allow_debug:
                    snp_errs.append("AMD SEV-SNP policy has SMT=1")
                if getattr(parsed_snp, "cxl_allowed", False):
                    snp_errs.append("AMD SEV-SNP policy has CXL_ALLOW=1")
                if getattr(parsed_snp, "platform_smt_en", False) and not allow_debug:
                    snp_errs.append("AMD SEV-SNP platform_info has SMT_EN=1")
                if not getattr(parsed_snp, "reserved_must_be_1", True):
                    snp_errs.append("AMD SEV-SNP policy missing reserved_must_be_1 (bit 17)")
                got_rd = parsed_snp.report_data.hex().lower()
                got_meas = parsed_snp.measurement.hex().lower()
                if expected_measurement is not None:
                    exp_m = str(expected_measurement).strip().lower().removeprefix("0x")
                    if got_meas != exp_m:
                        snp_errs.append(
                            f"AMD SEV-SNP measurement mismatch: got {got_meas[:16]}..., expected {exp_m[:16]}..."
                        )
                if expected_report_data is not None:
                    exp_rd = (
                        expected_report_data.hex().lower()
                        if isinstance(expected_report_data, (bytes, bytearray))
                        else str(expected_report_data).strip().lower().removeprefix("0x")
                    )
                    if got_rd != exp_rd:
                        snp_errs.append(
                            f"AMD SEV-SNP report_data mismatch: got {got_rd[:16]}..., expected {exp_rd[:16]}..."
                        )
                certs_raw = obj.get("certs_pem") or []
                if not isinstance(certs_raw, list) or len(certs_raw) < 3:
                    snp_errs.append("AMD SEV-SNP bundle missing VCEK/ASK/ARK certs_pem chain (fail-closed)")
                else:
                    vcek_b = certs_raw[0].encode("utf-8") if isinstance(certs_raw[0], str) else bytes(certs_raw[0])
                    ask_b = certs_raw[1].encode("utf-8") if isinstance(certs_raw[1], str) else bytes(certs_raw[1])
                    ark_b = certs_raw[2].encode("utf-8") if isinstance(certs_raw[2], str) else bytes(certs_raw[2])
                    ark_cert = (
                        _x509.load_pem_x509_certificate(ark_b)
                        if ark_b.lstrip().startswith(b"-----BEGIN ")
                        else _x509.load_der_x509_certificate(ark_b)
                    )
                    ark_fp = ark_cert.fingerprint(_hashes.SHA256()).hex().lower()
                    pinned_arks = {v.lower() for v in AMD_ARK_SHA256.values()}
                    if ark_fp not in pinned_arks:
                        snp_errs.append(f"untrusted AMD ARK root fingerprint {ark_fp[:16]}...")
                    else:
                        sig_err = verify_sev_snp_cert_chain_and_signature(
                            raw_snp,
                            vcek_b,
                            ask_b,
                            ark_b,
                            expected_ark_sha256=ark_fp,
                            allow_unpinned_tcb=True,
                            allow_no_crl=True,
                            now=now_utc,
                        )
                        if sig_err:
                            snp_errs.append(sig_err)
                snp_ok = len(snp_errs) == 0
                rep.checks.append(
                    SiliconCheck(
                        silicon="amd_sev_snp",
                        ok=snp_ok,
                        summary=(
                            f"AMD SEV-SNP v{parsed_snp.version} verified offline (ARK->ASK->VCEK)"
                            if snp_ok
                            else "AMD SEV-SNP verification failed"
                        ),
                        measurements={
                            "measurement": parsed_snp.measurement.hex(),
                            "report_data": got_rd,
                        },
                        errors=snp_errs,
                    )
                )
            except Exception as e:
                rep.checks.append(SiliconCheck("amd_sev_snp", False, "SEV-SNP error", errors=[str(e)]))

        # 1b. Intel TDX quote field (e.g. Phala/NEAR/dstack `/v1/attestation/report`)
        tdx_field = obj.get("intel_quote") or obj.get("tdx_quote")
        if isinstance(tdx_field, str) and tdx_field.strip():
            rep.detected_roots.append("intel_tdx")
            r = verify_tdx_quote(
                tdx_field,
                expected_report_data=expected_report_data,
                expected_mrtd=expected_mrtd,
                allow_debug=allow_debug,
                now=now_utc,
            )
            q = r.quote
            tdx_errs = list(r.errors)
            if expected_rtmr3 is not None:
                exp_r3 = str(expected_rtmr3).strip().lower().removeprefix("0x")
                got_r3 = q.rtmr3_hex.lower() if q else ""
                if got_r3 != exp_r3:
                    tdx_errs.append(
                        f"Intel TDX RTMR3 mismatch: got {got_r3[:16]}..., expected {exp_r3[:16]}..."
                    )
            tdx_ok = bool(r.ok) and len(tdx_errs) == 0
            rep.checks.append(
                SiliconCheck(
                    silicon="intel_tdx",
                    ok=tdx_ok,
                    summary=(
                        f"Intel TDX Quote v{q.version} ({'TDX 1.5' if q.body_type == 3 else 'TDX 1.0'}) "
                        f"verified offline (FMSPC={r.pck_extensions.fmspc_hex if r.pck_extensions else '?'})"
                        if tdx_ok and q
                        else "Intel TDX DCAP verification failed"
                    ),
                    measurements=(
                        {
                            "mrtd": q.mrtd_hex,
                            "rtmr0": q.rtmr0_hex,
                            "rtmr3": q.rtmr3_hex,
                            "report_data": q.report_data_hex,
                        }
                        if q
                        else {}
                    ),
                    errors=tdx_errs,
                )
            )

        # 1c. NVIDIA GPU SPDM payload (nested `nvidia_payload` or direct `{evidence, certificate}`)
        nv_payload = obj.get("nvidia_payload")
        if isinstance(nv_payload, str) and nv_payload.lstrip().startswith("{"):
            try:
                nv_payload = json.loads(nv_payload)
            except Exception:
                pass
        if isinstance(nv_payload, dict) and "evidence_list" in nv_payload:
            rep.detected_roots.append("nvidia_gpu")
            exp_n = expected_nonce.hex() if isinstance(expected_nonce, bytes) else expected_nonce
            ok_nv, gpus, errs = verify_nvidia_payload(
                nv_payload,
                expected_nonce_hex=exp_n,
                rim_xmls=rim_xmls,
                now_utc=now_utc,
            )
            meas = {}
            rim_m = sum(g.rim_registers_matched for g in gpus)
            rim_c = sum(g.rim_registers_checked for g in gpus)
            if gpus:
                meas["driver"] = gpus[0].driver_version or ""
                meas["vbios"] = gpus[0].vbios_version or ""
                meas["arch"] = gpus[0].arch or ""
                meas["registers"] = str(gpus[0].num_measurements)
                meas["request_nonce"] = gpus[0].request_nonce_hex or ""
                if rim_xmls:
                    meas["rim_matched"] = str(rim_m)
                    meas["rim_checked"] = str(rim_c)
            rep.checks.append(
                SiliconCheck(
                    silicon="nvidia_gpu",
                    ok=ok_nv,
                    summary=(
                        f"NVIDIA GPU SPDM verified ({len(gpus)} GPU(s), "
                        + (f"RIM={rim_m}/{rim_c})" if rim_xmls else "RIMs=no)")
                        if ok_nv
                        else f"NVIDIA GPU SPDM failed ({len(errs)} error(s))"
                    ),
                    measurements={k: v for k, v in meas.items() if v},
                    errors=list(errs),
                )
            )
        elif "evidence" in obj and "certificate" in obj:
            rep.detected_roots.append("nvidia_gpu")
            exp_n = expected_nonce.hex() if isinstance(expected_nonce, bytes) else expected_nonce
            g = verify_nvidia_gpu_attestation(
                obj["evidence"],
                obj["certificate"],
                arch=str(obj.get("arch", "")),
                expected_nonce_hex=exp_n or obj.get("nonce"),
                rim_xmls=rim_xmls,
                now_utc=now_utc,
            )
            meas = {
                "driver": g.driver_version or "",
                "vbios": g.vbios_version or "",
                "registers": str(g.num_measurements),
                "request_nonce": g.request_nonce_hex or "",
            }
            rep.checks.append(
                SiliconCheck(
                    silicon="nvidia_gpu",
                    ok=g.ok,
                    summary=(
                        f"NVIDIA {g.arch or 'GPU'} SPDM verified ({g.num_measurements} registers"
                        + (f", RIM={g.rim_registers_matched}/{g.rim_registers_checked})" if rim_xmls else ")")
                        if g.ok
                        else "NVIDIA GPU SPDM verification failed"
                    ),
                    measurements={k: v for k, v in meas.items() if v},
                    errors=list(g.problems),
                )
            )

        # 1d. AWS Nitro COSE_Sign1 wrapper
        nitro_now_ms = int(now_utc.timestamp() * 1000) if now_utc is not None else None
        for k in ("attestation_document", "attestation_doc", "document", "cose"):
            if isinstance(obj.get(k), str) and obj[k].strip():
                rep.detected_roots.append("aws_nitro")
                nr = verify_nitro_attestation(
                    obj[k],
                    expected_nonce=expected_nonce,
                    expected_pcrs=expected_pcrs,
                    expected_user_data=expected_report_data,
                    allow_debug=allow_debug,
                    now_ms=nitro_now_ms,
                )
                nitro_meas = {
                    f"pcr{i}": nr.pcrs[i]
                    for i in (0, 1, 2)
                    if i in nr.pcrs
                }
                if nr.user_data_hex:
                    nitro_meas["user_data"] = nr.user_data_hex
                if nr.nonce_hex:
                    nitro_meas["nonce"] = nr.nonce_hex
                rep.checks.append(
                    SiliconCheck(
                        silicon="aws_nitro",
                        ok=nr.ok,
                        summary=(
                            f"AWS Nitro COSE_Sign1 ES384 verified ({nr.chain_len}-cert Root-G1 chain, {nr.module_id})"
                            if nr.ok
                            else "AWS Nitro COSE_Sign1 verification failed"
                        ),
                        measurements=nitro_meas,
                        errors=list(nr.errors),
                    )
                )
                break

        if not rep.detected_roots:
            rep.errors.append("JSON payload did not match any known SEV-SNP, TDX, GPU SPDM, or AWS Nitro schema")
            return rep
        # Cross-root CPU<->GPU binding audit (detects GPU-splice / replay attacks)
        cpu_checks = [c for c in rep.checks if c.silicon in ("intel_tdx", "amd_sev_snp")]
        cpu_tee_roots = [c for c in rep.checks if c.silicon in ("intel_tdx", "amd_sev_snp", "aws_nitro")]
        gpu_checks = [c for c in rep.checks if c.silicon == "nvidia_gpu"]
        if expected_report_data is not None and not cpu_tee_roots:
            rep.errors.append(
                "CPU TEE root (intel_tdx, amd_sev_snp, or aws_nitro) required to verify expected_report_data "
                "(standalone nvidia_gpu cannot bind node identity/enc_pubkey)"
            )
        if expected_nonce is not None and cpu_checks and expected_report_data is None:
            exp_n_hex = expected_nonce.hex() if isinstance(expected_nonce, bytes) else str(expected_nonce).strip().removeprefix("0x")
            cpu_rd = cpu_checks[0].measurements.get("report_data", "")
            if not (cpu_rd and _check_cpu_gpu_binding(cpu_rd, exp_n_hex)):
                rep.errors.append(
                    f"CPU TEE report_data does not commit to fresh challenge nonce {exp_n_hex[:16]}... (possible quote replay)"
                )
        if cpu_checks and gpu_checks:
            cpu_rd = cpu_checks[0].measurements.get("report_data", "")
            gpu_nonce = gpu_checks[0].measurements.get("request_nonce", "")
            bound = _check_cpu_gpu_binding(cpu_rd, gpu_nonce) if (cpu_rd and gpu_nonce) else False
            rep.gpu_cpu_bound = bound
            if not bound:
                msg = (
                    "CPU TEE report_data does not cryptographically commit to GPU SPDM challenge nonce "
                    "(cross-root GPU-splice risk)"
                )
                rep.warnings.append(msg)
                if require_gpu_binding:
                    rep.errors.append(msg)
        elif require_gpu_binding:
            rep.gpu_cpu_bound = False
            rep.errors.append(
                "require_gpu_binding=True requested, but attestation lacked paired CPU TEE and GPU SPDM evidence"
            )
        return _finalize_manifest(rep)

    # 2. Raw binary / hex / base64 blob auto-detection
    raw_bytes = _try_decode_bytes(raw_input) if isinstance(raw_input, (bytes, bytearray, str)) else None
    if not raw_bytes:
        rep.errors.append("could not decode input as JSON, hex, base64, or raw bytes")
        return rep

    if _looks_like_tdx_quote(raw_bytes):
        rep.detected_roots.append("intel_tdx")
        r = verify_tdx_quote(
            raw_bytes,
            expected_report_data=expected_report_data,
            expected_mrtd=expected_mrtd,
            allow_debug=allow_debug,
            now=now_utc,
        )
        q = r.quote
        tdx_errs = list(r.errors)
        if expected_rtmr3 is not None:
            exp_r3 = str(expected_rtmr3).strip().lower().removeprefix("0x")
            got_r3 = q.rtmr3_hex.lower() if q else ""
            if got_r3 != exp_r3:
                tdx_errs.append(
                    f"Intel TDX RTMR3 mismatch: got {got_r3[:16]}..., expected {exp_r3[:16]}..."
                )
        if expected_nonce is not None and expected_report_data is None and q is not None:
            exp_n_hex = expected_nonce.hex() if isinstance(expected_nonce, bytes) else str(expected_nonce).strip().removeprefix("0x")
            if not _check_cpu_gpu_binding(q.report_data_hex, exp_n_hex):
                tdx_errs.append(
                    f"Intel TDX report_data does not commit to fresh challenge nonce {exp_n_hex[:16]}..."
                )
        if require_gpu_binding:
            rep.gpu_cpu_bound = False
            tdx_errs.append("require_gpu_binding=True requested, but raw TDX quote has no paired GPU SPDM evidence")
        tdx_ok = bool(r.ok) and len(tdx_errs) == 0
        rep.checks.append(
            SiliconCheck(
                silicon="intel_tdx",
                ok=tdx_ok,
                summary=(
                    f"Intel TDX Quote v{q.version} ({'TDX 1.5' if q.body_type == 3 else 'TDX 1.0'}) verified offline"
                    if tdx_ok and q
                    else "Intel TDX DCAP verification failed"
                ),
                measurements=(
                    {"mrtd": q.mrtd_hex, "rtmr0": q.rtmr0_hex, "rtmr3": q.rtmr3_hex, "report_data": q.report_data_hex}
                    if q
                    else {}
                ),
                errors=tdx_errs,
            )
        )
    elif _looks_like_nitro_cose(raw_bytes):
        rep.detected_roots.append("aws_nitro")
        nr = verify_nitro_attestation(
            raw_bytes,
            expected_nonce=expected_nonce,
            expected_pcrs=expected_pcrs,
            expected_user_data=expected_report_data,
            allow_debug=allow_debug,
            now_ms=int(now_utc.timestamp() * 1000) if now_utc is not None else None,
        )
        nitro_meas = {f"pcr{i}": nr.pcrs[i] for i in (0, 1, 2) if i in nr.pcrs}
        if nr.user_data_hex:
            nitro_meas["user_data"] = nr.user_data_hex
        if nr.nonce_hex:
            nitro_meas["nonce"] = nr.nonce_hex
        rep.checks.append(
            SiliconCheck(
                silicon="aws_nitro",
                ok=nr.ok,
                summary=(
                    f"AWS Nitro COSE_Sign1 ES384 verified ({nr.chain_len}-cert Root-G1 chain, {nr.module_id})"
                    if nr.ok
                    else "AWS Nitro COSE_Sign1 verification failed"
                ),
                measurements=nitro_meas,
                errors=list(nr.errors),
            )
        )
    elif _looks_like_sev_snp_report(raw_bytes):
        rep.detected_roots.append("amd_sev_snp")
        parsed = parse_sev_snp_report(raw_bytes)
        # Raw report without VCEK/ASK/ARK chain cannot verify signature offline — fail closed!
        rep.checks.append(
            SiliconCheck(
                silicon="amd_sev_snp",
                ok=False,
                summary="Parsed raw AMD SEV-SNP report (missing VCEK/ASK/ARK chain — fail-closed)",
                measurements={
                    "measurement": parsed.measurement.hex(),
                    "report_data": parsed.report_data.hex(),
                },
                errors=["raw SEV-SNP report lacks VCEK/ASK/ARK certificates for offline signature verification"],
            )
        )
    else:
        rep.errors.append(f"unrecognized binary attestation format ({len(raw_bytes)} bytes, magic={raw_bytes[:8].hex()})")
        return rep

    return _finalize_manifest(rep)


def xray_url(
    url: str,
    *,
    timeout: float = 12.0,
    allow_debug: bool = False,
    require_gpu_binding: bool = False,
    expected_nonce: Optional[Union[bytes, str]] = None,
    fresh_nonce_param: Optional[str] = None,
    expected_report_data: Optional[Union[bytes, str]] = None,
    expected_mrtd: Optional[str] = None,
    expected_rtmr3: Optional[str] = None,
    expected_measurement: Optional[str] = None,
    expected_pcrs: Optional[Mapping[int, str]] = None,
    manifest: Optional[Any] = None,
    rim_xmls: Optional[Sequence[Union[bytes, str]]] = None,
) -> XrayReport:
    """Perform a $0.00 read-only GET of a public attestation endpoint and X-Ray it offline.

    When `fresh_nonce_param` (e.g. `"nonce"`) is set, generates a fresh 32-byte CSPRNG
    challenge nonce, appends it as a query parameter, and enforces that the returned
    hardware attestation commits to that exact nonce (defeating stale/replayed quotes).
    """
    parts0 = urllib.parse.urlsplit(url)
    if parts0.scheme not in ("http", "https") or not parts0.netloc:
        return XrayReport(ok=False, source=url, errors=[f"unsupported URL scheme: {parts0.scheme!r}"])
    fetch_url = url
    eff_nonce = expected_nonce
    if fresh_nonce_param:
        eff_nonce = secrets.token_hex(32)
        parts = urllib.parse.urlsplit(url)
        q = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        q = [(k, v) for k, v in q if k != fresh_nonce_param]
        q.append((fresh_nonce_param, eff_nonce))
        fetch_url = urllib.parse.urlunsplit(
            (parts.scheme, parts.netloc, parts.path, urllib.parse.urlencode(q), parts.fragment)
        )
    from .tee import _NO_REDIRECT_OPENER

    req = urllib.request.Request(fetch_url, headers={"User-Agent": "llmverify-xray/1.0"})
    try:
        with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
            body = resp.read(2_000_000)
    except Exception as e:
        return XrayReport(ok=False, source=fetch_url, errors=[f"HTTP fetch failed: {e}"])
    return xray_attestation(
        body,
        source=fetch_url,
        allow_debug=allow_debug,
        require_gpu_binding=require_gpu_binding,
        expected_nonce=eff_nonce,
        expected_report_data=expected_report_data,
        expected_mrtd=expected_mrtd,
        expected_rtmr3=expected_rtmr3,
        expected_measurement=expected_measurement,
        expected_pcrs=expected_pcrs,
        manifest=manifest,
        rim_xmls=rim_xmls,
        now_utc=datetime.datetime.now(datetime.timezone.utc),
    )
