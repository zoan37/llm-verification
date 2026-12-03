"""Zero-dependency Vision Token-Ceiling, Silent-Downscaling & ``max_images`` Canary.

Packages the empirical findings from our Dec 2026 high-resolution chart-vision
audit into a reusable offline + live forensic tool:

  1. Synthesizes crisp, valid high-resolution PNG probes (``512x288``,
     ``1920x1080``, ``2560x1440``) with 1px horizontal levels & vertical wicks
     using only the Python standard library (``zlib`` + ``struct`` — zero Pillow
     required).
  2. Probes any OpenAI-compatible vision endpoint across resolutions and
     ``detail`` settings to detect:
       - Hard per-image token ceilings (flat tokens from 1080p -> 1440p)
       - Ignored ``detail: "high"`` requests
       - Silent cross-endpoint image downscaling (e.g. 4.1x token crush)
       - Undocumented per-endpoint ``max_images`` caps via binary search
  3. Analyzes saved JSON receipts offline (including ``bench_results.json`` and
     ``glm_all_providers_audit.json`` from ``experiments/vision_charts/``).
"""

from __future__ import annotations

import base64
import json
import statistics
import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def render_synthetic_chart_png(
    width: int = 1920,
    height: int = 1080,
    *,
    horizontal_y_fracs: Sequence[float] = (0.25, 0.50, 0.75),
    n_candles: int = 32,
) -> tuple[bytes, dict[str, Any]]:
    """Generate a valid RGB PNG chart with 1px horizontal lines & vertical bars (pure stdlib).

    Fast even at 2560x1440 because background and bar scanlines are built as
    compact ``bytearray`` rows and compressed with ``zlib`` level 1.
    """
    if width < 64 or height < 64:
        raise ValueError(f"dimensions must be >= 64x64, got {width}x{height}")

    bg = bytes((14, 17, 23))
    grid_line = bytes((235, 195, 52))   # bright gold 1px horizontal level
    wick_up = bytes((52, 211, 153))     # emerald green 1px candle wick
    wick_dn = bytes((248, 113, 113))    # coral red 1px candle wick

    base_row = bytearray(b"\x00" + bg * width)
    line_rows = {max(1, min(height - 2, int(round(f * height)))) for f in horizontal_y_fracs}
    gold_row = bytes(b"\x00" + grid_line * width)

    # Deterministic vertical 1px candle wicks across x in [10%, 90%]
    candle_cols: list[tuple[int, int, int, bytes]] = []
    x0 = int(width * 0.10)
    x1 = int(width * 0.90)
    step = max(2, (x1 - x0) // max(1, n_candles))
    for i in range(n_candles):
        x = x0 + i * step
        if x >= width - 1:
            break
        # Deterministic sawtooth-like wave inside [20%, 80%] height
        lo = int(height * (0.22 + 0.04 * ((i * 7) % 6)))
        hi = int(height * (0.58 + 0.05 * ((i * 5) % 5)))
        color = wick_up if (i % 2 == 0) else wick_dn
        candle_cols.append((x, min(lo, hi), max(lo, hi), color))

    # Build raw filtered scanlines (filter byte 0 = None)
    raw_rows: list[bytes] = []
    for y in range(height):
        if y in line_rows:
            raw_rows.append(gold_row)
            continue
        row = bytearray(base_row)
        for x, y_lo, y_hi, col in candle_cols:
            if y_lo <= y <= y_hi:
                off = 1 + x * 3
                row[off : off + 3] = col
        raw_rows.append(bytes(row))

    compressed = zlib.compress(b"".join(raw_rows), level=1)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    meta = {
        "width": width,
        "height": height,
        "pixels": width * height,
        "horizontal_line_ys": sorted(line_rows),
        "n_candles": len(candle_cols),
        "png_bytes": len(png),
    }
    return png, meta


@dataclass
class VisionProbePoint:
    label: str
    provider: str
    model: str
    width: int
    height: int
    detail: str
    ok: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    http_status: int = 200
    error: str = ""

    @property
    def pixels(self) -> int:
        return self.width * self.height


@dataclass
class VisionCanaryFinding:
    code: str  # HARD_TOKEN_CEILING | SILENT_ENDPOINT_DOWNSCALE | DETAIL_HIGH_IGNORED | IMAGE_ROUTE_ERROR | MAX_IMAGES_CAP
    severity: str  # "error" | "warn" | "info"
    subject: str
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class VisionCanaryReport:
    ok: bool
    source: str
    probes: list[VisionProbePoint] = field(default_factory=list)
    findings: list[VisionCanaryFinding] = field(default_factory=list)
    max_images_cap: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "source": self.source,
            "max_images_cap": self.max_images_cap,
            "probes": [
                {
                    "label": p.label,
                    "provider": p.provider,
                    "model": p.model,
                    "width": p.width,
                    "height": p.height,
                    "detail": p.detail,
                    "ok": p.ok,
                    "prompt_tokens": p.prompt_tokens,
                    "completion_tokens": p.completion_tokens,
                    "latency_ms": round(p.latency_ms, 1),
                    "http_status": p.http_status,
                    "error": p.error,
                }
                for p in self.probes
            ],
            "findings": [
                {
                    "code": f.code,
                    "severity": f.severity,
                    "subject": f.subject,
                    "detail": f.detail,
                    "metrics": dict(f.metrics),
                }
                for f in self.findings
            ],
        }

    def summary(self) -> str:
        badge = "PASS" if self.ok else "WARN/FAIL"
        lines = [f"=== Vision Token-Ceiling & Fidelity Canary [{badge}] ({self.source}) ==="]
        for p in self.probes:
            st = f"{p.prompt_tokens} prompt_tok ({p.latency_ms:.0f}ms)" if p.ok else f"ERR({p.http_status}): {p.error}"
            lines.append(f"  {p.label:28s} {p.width}x{p.height} detail={p.detail:4s} -> {st}")
        if self.max_images_cap is not None:
            lines.append(f"  max_images_cap: {self.max_images_cap}")
        if not self.findings:
            lines.append("  No token ceilings, silent downscaling, or route errors detected.")
        for f in self.findings:
            lines.append(f"  [{f.severity.upper()}] {f.code} ({f.subject}): {f.detail}")
        return "\n".join(lines)


def detect_vision_anomalies(
    probes: Sequence[VisionProbePoint],
    *,
    ceiling_pixel_ratio: float = 1.65,
    ceiling_max_token_growth: float = 1.12,
    downscale_ratio_threshold: float = 0.55,
) -> list[VisionCanaryFinding]:
    """Run deterministic forensic rules over a list of vision probe measurements."""
    findings: list[VisionCanaryFinding] = []

    # 1. Broken image routes (HTTP 4xx/5xx)
    for p in probes:
        if not p.ok:
            findings.append(
                VisionCanaryFinding(
                    code="IMAGE_ROUTE_ERROR",
                    severity="error",
                    subject=f"{p.model}@{p.provider or p.label}",
                    detail=f"Image probe failed (HTTP {p.http_status}): {p.error or 'unknown error'}",
                    metrics={"http_status": p.http_status, "label": p.label},
                )
            )

    ok_probes = [p for p in probes if p.ok and p.prompt_tokens > 0]

    # 2. Hard per-image token ceilings across resolutions (grouped by model + provider + detail)
    by_endpoint: dict[tuple[str, str, str], list[VisionProbePoint]] = {}
    for p in ok_probes:
        if p.pixels > 0:
            by_endpoint.setdefault((p.model, p.provider, p.detail), []).append(p)

    for (model, provider, detail), pts in by_endpoint.items():
        pts_sorted = sorted(pts, key=lambda x: x.pixels)
        if len(pts_sorted) < 2:
            continue
        # Compare adjacent or high-res pairs where pixels jump >= ceiling_pixel_ratio
        for i in range(len(pts_sorted) - 1):
            lo, hi = pts_sorted[i], pts_sorted[i + 1]
            if lo.pixels <= 0 or hi.pixels / lo.pixels < ceiling_pixel_ratio:
                continue
            # Only flag ceiling when the smaller image is already >= 1024px wide (e.g. 1080p -> 1440p)
            if lo.width < 1000:
                continue
            tok_growth = hi.prompt_tokens / max(1, lo.prompt_tokens)
            if tok_growth <= ceiling_max_token_growth:
                findings.append(
                    VisionCanaryFinding(
                        code="HARD_TOKEN_CEILING",
                        severity="warn",
                        subject=f"{model}@{provider or 'endpoint'}",
                        detail=(
                            f"Flat image token budget from {lo.width}x{lo.height} ({lo.prompt_tokens} tok) "
                            f"to {hi.width}x{hi.height} ({hi.prompt_tokens} tok, {tok_growth:.2f}x growth for "
                            f"{hi.pixels / lo.pixels:.2f}x pixels, detail={detail})"
                        ),
                        metrics={
                            "low_res": f"{lo.width}x{lo.height}",
                            "high_res": f"{hi.width}x{hi.height}",
                            "low_tokens": lo.prompt_tokens,
                            "high_tokens": hi.prompt_tokens,
                            "pixel_ratio": round(hi.pixels / lo.pixels, 2),
                            "token_ratio": round(tok_growth, 3),
                        },
                    )
                )

    # 3. Ignored detail="high" vs detail="low"/"auto" at same high resolution
    by_res: dict[tuple[str, str, int, int], dict[str, VisionProbePoint]] = {}
    for p in ok_probes:
        if p.width >= 1000:
            by_res.setdefault((p.model, p.provider, p.width, p.height), {})[p.detail.lower()] = p
    for (model, provider, w, h), dmap in by_res.items():
        if "high" in dmap and "low" in dmap:
            hi_tok = dmap["high"].prompt_tokens
            lo_tok = dmap["low"].prompt_tokens
            if lo_tok > 0 and hi_tok <= int(lo_tok * 1.05):
                findings.append(
                    VisionCanaryFinding(
                        code="DETAIL_HIGH_IGNORED",
                        severity="warn",
                        subject=f"{model}@{provider or 'endpoint'}",
                        detail=(
                            f"detail='high' ({hi_tok} tok) did not increase budget over detail='low' "
                            f"({lo_tok} tok) at {w}x{h}"
                        ),
                        metrics={"high_tokens": hi_tok, "low_tokens": lo_tok, "resolution": f"{w}x{h}"},
                    )
                )

    # 4. Silent cross-endpoint downscaling for the same model & resolution
    by_model_res: dict[tuple[str, int, int], list[VisionProbePoint]] = {}
    for p in ok_probes:
        if p.pixels > 0:
            by_model_res.setdefault((p.model, p.width, p.height), []).append(p)
    for (model, w, h), pts in by_model_res.items():
        if len(pts) < 2:
            continue
        ref_tok = max(p.prompt_tokens for p in pts)
        med_tok = statistics.median(p.prompt_tokens for p in pts)
        baseline = max(med_tok, ref_tok * 0.90)
        for p in pts:
            if baseline > 0 and (p.prompt_tokens / baseline) < downscale_ratio_threshold:
                crush = baseline / max(1, p.prompt_tokens)
                findings.append(
                    VisionCanaryFinding(
                        code="SILENT_ENDPOINT_DOWNSCALE",
                        severity="error",
                        subject=f"{model}@{p.provider or p.label}",
                        detail=(
                            f"Endpoint billed {p.prompt_tokens} tok at {w}x{h} vs peer baseline "
                            f"{int(round(baseline))} tok ({crush:.1f}x silent image downscaling)"
                        ),
                        metrics={
                            "endpoint_tokens": p.prompt_tokens,
                            "baseline_tokens": int(round(baseline)),
                            "crush_factor": round(crush, 2),
                            "resolution": f"{w}x{h}",
                        },
                    )
                )

    return findings


def _parse_res_from_label(label: str) -> tuple[int, int]:
    low = label.lower()
    if "2560" in low or "1440" in low:
        return (2560, 1440)
    if "1920" in low or "1080" in low:
        return (1920, 1080)
    if "1536" in low:
        return (1536, 1536)
    if "1024" in low:
        return (1024, 576)
    if "512" in low:
        return (512, 288)
    return (0, 0)


def analyze_vision_receipts(
    source_data: Union[Mapping[str, Any], str, Path],
    *,
    source_name: str = "receipts",
) -> VisionCanaryReport:
    """Offline forensic analyzer for saved canary JSON or Dec 2026 vision study receipts."""
    if isinstance(source_data, (str, Path)):
        p = Path(source_data)
        source_name = str(p)
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = dict(source_data)

    probes: list[VisionProbePoint] = []

    # Format A: VisionCanaryReport dict
    if isinstance(data.get("probes"), list):
        for item in data["probes"]:
            probes.append(
                VisionProbePoint(
                    label=str(item.get("label", "")),
                    provider=str(item.get("provider", "")),
                    model=str(item.get("model", "")),
                    width=int(item.get("width", 0)),
                    height=int(item.get("height", 0)),
                    detail=str(item.get("detail", "high")),
                    ok=bool(item.get("ok", True)),
                    prompt_tokens=int(item.get("prompt_tokens", 0)),
                    completion_tokens=int(item.get("completion_tokens", 0)),
                    latency_ms=float(item.get("latency_ms", 0.0)),
                    http_status=int(item.get("http_status", 200)),
                    error=str(item.get("error", "")),
                )
            )
    # Format B: experiments/vision_charts/results/bench_results.json
    elif isinstance(data.get("ladder"), list):
        for item in data["ladder"]:
            label = str(item.get("label", ""))
            w, h = _parse_res_from_label(label)
            detail = "high" if "high" in label.lower() else ("low" if "low" in label.lower() else "auto")
            probes.append(
                VisionProbePoint(
                    label=label,
                    provider=str(item.get("provider", "")),
                    model=str(item.get("model", "")),
                    width=w,
                    height=h,
                    detail=detail,
                    ok=bool(item.get("ok", False)),
                    prompt_tokens=int(item.get("prompt_tokens", 0)),
                    completion_tokens=int(item.get("completion_tokens", 0)),
                    latency_ms=float(item.get("ms", 0.0)),
                    http_status=200 if item.get("ok") else 400,
                    error=str(item.get("error", "")),
                )
            )
    # Format C: experiments/vision_charts/results/glm_all_providers_audit.json
    elif isinstance(data.get("endpoints"), list):
        for item in data["endpoints"]:
            tag = str(item.get("tag", item.get("provider_name", "")))
            ch = item.get("chart_b") or item.get("result") or item
            ok = bool(ch.get("ok", True))
            ptok = int(ch.get("prompt_tokens") or item.get("prompt_tokens") or item.get("lv_tok_1536") or 0)
            status = int(ch.get("http_status") or (200 if ok else 404))
            probes.append(
                VisionProbePoint(
                    label=tag,
                    provider=tag,
                    model=str(ch.get("model") or "z-ai/glm-5.3-flash"),
                    width=2560 if "chart_b" in item else 1536,
                    height=1440 if "chart_b" in item else 1536,
                    detail="high",
                    ok=ok,
                    prompt_tokens=ptok,
                    latency_ms=float(ch.get("ms") or 0.0),
                    http_status=status,
                    error=str(ch.get("error") or ""),
                )
            )

    findings = detect_vision_anomalies(probes)
    has_err = any(f.severity == "error" for f in findings)
    return VisionCanaryReport(
        ok=not has_err,
        source=source_name,
        probes=probes,
        findings=findings,
        max_images_cap=data.get("max_images_cap"),
    )


def _post_vision_request(
    base_url: str,
    api_key: str,
    model: str,
    images_png: Sequence[bytes],
    *,
    detail: str = "high",
    max_tokens: int = 8,
    timeout: float = 30.0,
) -> tuple[bool, int, int, int, float, str]:
    content: list[dict[str, Any]] = [
        {"type": "text", "text": "Reply with OK only."}
    ]
    for png in images_png:
        b64 = base64.b64encode(png).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": detail},
            }
        )
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "User-Agent": "llmverify-vision-canary/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
            ms = (time.monotonic() - t0) * 1000.0
            usage = raw.get("usage") or {}
            return (
                True,
                resp.status,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                ms,
                "",
            )
    except urllib.error.HTTPError as exc:
        ms = (time.monotonic() - t0) * 1000.0
        err_txt = exc.read().decode("utf-8", "ignore")[:240]
        return False, exc.code, 0, 0, ms, err_txt
    except Exception as exc:
        ms = (time.monotonic() - t0) * 1000.0
        return False, 0, 0, 0, ms, str(exc)[:240]


def probe_vision_endpoint(
    base_url: str,
    model: str,
    *,
    api_key: str = "",
    provider_label: str = "",
    probe_max_images: bool = False,
    max_images_upper: int = 64,
    timeout: float = 30.0,
) -> VisionCanaryReport:
    """Live probe of an OpenAI-compatible endpoint across 512p, 1080p, 1440p + detail flags."""
    ladder = [
        ("512x288_high", 512, 288, "high"),
        ("1920x1080_low", 1920, 1080, "low"),
        ("1920x1080_high", 1920, 1080, "high"),
        ("2560x1440_high", 2560, 1440, "high"),
    ]
    probes: list[VisionProbePoint] = []
    png_cache: dict[tuple[int, int], bytes] = {}
    for label, w, h, detail in ladder:
        if (w, h) not in png_cache:
            png_cache[(w, h)], _ = render_synthetic_chart_png(w, h)
        ok, status, ptok, ctok, ms, err = _post_vision_request(
            base_url, api_key, model, [png_cache[(w, h)]], detail=detail, timeout=timeout
        )
        probes.append(
            VisionProbePoint(
                label=label,
                provider=provider_label or base_url,
                model=model,
                width=w,
                height=h,
                detail=detail,
                ok=ok,
                prompt_tokens=ptok,
                completion_tokens=ctok,
                latency_ms=ms,
                http_status=status,
                error=err,
            )
        )

    findings = detect_vision_anomalies(probes)
    max_cap: Optional[int] = None

    if probe_max_images and any(p.ok for p in probes):
        tiny_png, _ = render_synthetic_chart_png(64, 64, n_candles=4)
        lo_ok = 1
        hi_test = max(2, int(max_images_upper))
        ok_hi, st_hi, _, _, _, err_hi = _post_vision_request(
            base_url, api_key, model, [tiny_png] * hi_test, detail="low", timeout=timeout
        )
        if not ok_hi and st_hi == 400:
            hi_fail = hi_test
            while lo_ok + 1 < hi_fail:
                mid = (lo_ok + hi_fail) // 2
                ok_m, _, _, _, _, _ = _post_vision_request(
                    base_url, api_key, model, [tiny_png] * mid, detail="low", timeout=timeout
                )
                if ok_m:
                    lo_ok = mid
                else:
                    hi_fail = mid
            max_cap = lo_ok
            findings.append(
                VisionCanaryFinding(
                    code="MAX_IMAGES_CAP",
                    severity="info",
                    subject=f"{model}@{provider_label or base_url}",
                    detail=f"Endpoint enforces hard max_images={max_cap} (HTTP 400 at {max_cap + 1} images: {err_hi[:120]})",
                    metrics={"max_images": max_cap},
                )
            )
        elif ok_hi:
            max_cap = hi_test

    has_err = any(f.severity == "error" for f in findings)
    return VisionCanaryReport(
        ok=not has_err,
        source=f"{base_url} ({model})",
        probes=probes,
        findings=findings,
        max_images_cap=max_cap,
    )
