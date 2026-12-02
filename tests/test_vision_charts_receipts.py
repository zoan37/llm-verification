"""Offline receipt integrity checks for the Dec 2026 multimodal chart-vision & multi-image study."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "vision_charts"


def test_vision_charts_receipts_and_assets_integrity():
    # 1. Ground-truth chart assets exist and have valid PNG/JPEG magic bytes
    a_png = (ROOT / "charts" / "chart_a_nvda_1920x1080.png").read_bytes()
    b_png = (ROOT / "charts" / "chart_b_btc_2560x1440.png").read_bytes()
    a_jpg = (ROOT / "charts" / "chart_a_nvda_1920x1080_q80.jpg").read_bytes()
    assert a_png.startswith(b"\x89PNG\r\n\x1a\n")
    assert b_png.startswith(b"\x89PNG\r\n\x1a\n")
    assert a_jpg.startswith(b"\xff\xd8\xff")

    # 2. DeepSeek V4.1 Flash ~970-token ceiling + Vertex 4.1x downscale receipt
    br = json.loads((ROOT / "results" / "bench_results.json").read_text(encoding="utf-8"))
    by_lbl = {r["label"]: r for r in br["ladder"]}
    assert by_lbl["ds4.1 fireworks 1920 default"]["prompt_tokens"] == 986
    assert by_lbl["ds4.1 fireworks 1920 high"]["prompt_tokens"] == 986
    assert by_lbl["ds4.1 fireworks 1920 original"]["prompt_tokens"] == 986
    assert by_lbl["ds4.1 fireworks 2560 default"]["prompt_tokens"] == 986
    assert by_lbl["ds4.1 vertex 1920 default"]["prompt_tokens"] == 240  # 4.1x silent downscale

    # 3. Complete 39-endpoint live z-ai/glm-5.3-flash sweep receipt
    glm = json.loads((ROOT / "results" / "glm_all_providers_audit.json").read_text(encoding="utf-8"))
    eps = glm["endpoints"]
    assert len(eps) == 39
    ok_eps = [e for e in eps if (e.get("probe") or {}).get("ok") is True]
    err_eps = [e for e in eps if not (e.get("probe") or {}).get("ok")]
    assert len(ok_eps) == 36
    assert {e["tag"] for e in err_eps} == {"relace/fp4", "sail-research/us", "sail-research/fp4"}
    assert all((e["probe"]["prompt_tokens"] in (4943, 4944, 4945)) for e in ok_eps)

    # 4. Undocumented per-endpoint max_images ceilings & parallel vs batched multi-chart stress test
    mh = json.loads((ROOT / "results" / "multi_image_hard_audit.json").read_text(encoding="utf-8"))
    assert mh["ceilings"]["glm-5.3-flash:together"]["max_verified"] == 64
    assert mh["ceilings"]["glm-5.3-flash:fireworks"]["max_verified"] == 100
    assert mh["ceilings"]["glm-5.3-flash:deepinfra"]["first_failure"]["status"] == 404
    n10 = mh["dense_multi"]["n10"]
    assert n10["raw_deepseek"]["hits"] == 36 and n10["raw_deepseek"]["total"] == 40
    assert n10["single_call_glm"]["hits"] == 37
    assert n10["parallel_per_image_glm"]["hits"] == 40

    # 5. Opsec hygiene: ensure no internal references or API keys leaked into scripts/docs
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md"):
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
            for forbidden in ("gambit", "embr-fun", "hypergambit", "sk-or-v1-"):
                if forbidden == "sk-or-v1-":
                    assert "sk-or-v1-..." in txt or forbidden not in txt
                else:
                    assert forbidden not in txt, f"unexpected {forbidden!r} in {p}"
