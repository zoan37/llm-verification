"""Scheduled multi-model Live Audit Hub runner (`experiments/live_sweep.py`).

Runs `llmverify.suite.run_live_suite` across a configured catalog of OpenRouter models
(both Tier C local-referee open-weights models and Tier A+B referee-free big/closed models),
tracks drift diffs vs the previous sweep, and rebuilds the multi-model Live Audit Hub HTML
(`site/live.html`) and machine-readable feed (`results/live/index.json`).

Example:
    python experiments/live_sweep.py --config experiments/live_models.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llmverify.consensus import diff_eval_reports  # noqa: E402
from llmverify.live_html import render_live_hub_html, render_suite_html  # noqa: E402
from llmverify.suite import SUITE_SCHEMA, build_hub_index, run_live_suite, update_timeseries  # noqa: E402


DEFAULT_MODELS = [
    {
        "model": "thinkingmachines/inkling-2-mini",
        "n": 12,
        "max_tokens": 180,
        "budget_usd": 1.5,
        "template_kwargs": {"reasoning_effort": "none"},
        "gen_suffix": "<|message_model|><|content_text|>",
    },
    {
        "model": "qwen/qwen4-35b-a3b",
        "n": 12,
        "max_tokens": 180,
        "budget_usd": 1.5,
        "template_kwargs": {"enable_thinking": False},
    },
    {
        "model": "thinkingmachines/inkling-2-small",
        "n": 12,
        "max_tokens": 512,
        "reasoning_effort": "low",
        "budget_usd": 2.0,
    },
    {
        "model": "z-ai/glm-5.4",
        "n": 8,
        "max_tokens": 512,
        "reasoning_effort": "low",
        "budget_usd": 2.0,
    },
]


def main():
    ap = argparse.ArgumentParser(description="Run multi-model live OpenRouter audit sweeps and rebuild Live Audit Hub.")
    ap.add_argument("--config", help="optional JSON list of model audit specs")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "live"))
    ap.add_argument("--raw-root", default=str(ROOT / "data" / "live" / dt.date.today().isoformat()))
    ap.add_argument("--html", default=str(ROOT / "site" / "live.html"))
    ap.add_argument("--rotate-prompts", action="store_true", help="use fresh commit-reveal rotating prompt sets")
    ap.add_argument("--only-model", help="optional single model ID filter")
    a = ap.parse_args()

    specs = json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else DEFAULT_MODELS
    if a.only_model:
        specs = [s for s in specs if s["model"] == a.only_model]

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_dir = out_dir / "history" / dt.date.today().isoformat()
    history_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        model = spec["model"]
        slug = model.replace("/", "__")
        prev_path = out_dir / f"{slug}.json"
        rep = run_live_suite(
            model,
            raw_out=Path(a.raw_root),
            n_prompts=int(spec.get("n", 12)),
            max_tokens=int(spec.get("max_tokens", 180)),
            rotate_prompts=bool(a.rotate_prompts or spec.get("rotate_prompts", False)),
            workers=int(spec.get("workers", 8)),
            budget_usd=float(spec.get("budget_usd", 2.0)),
            active_probes=spec.get("probes", ("tools", "stop", "json", "special", "context", "reasoning", "vision")),
            reasoning_effort=spec.get("reasoning_effort"),
            referee_spec=spec.get("referee"),
            referee_chat=spec.get("chat", "jinja"),
            referee_template_kwargs=spec.get("template_kwargs"),
            referee_gen_suffix=spec.get("gen_suffix", ""),
            referee_n=int(spec.get("referee_n", 8)),
            referee_max_tokens=int(spec.get("referee_max_tokens", 96)),
            local_baselines=spec.get("local_baselines"),
            anchor=spec.get("anchor"),
        )
        if prev_path.exists():
            try:
                old = json.loads(prev_path.read_text(encoding="utf-8"))
                if old.get("schema") == SUITE_SCHEMA:
                    rep["previous_generated_at"] = old.get("generated_at")
            except Exception:
                pass
        (history_dir / f"{slug}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        prev_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        (out_dir / f"{slug}.html").write_text(render_suite_html(rep), encoding="utf-8")

    # Rebuild multi-model Hub HTML + machine-readable index.json & timeseries.json
    reports = []
    for p in sorted(out_dir.glob("*.json")):
        if p.name in ("index.json", "timeseries.json"):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("schema") == SUITE_SCHEMA:
                reports.append(d)
        except Exception:
            continue
    reports.sort(key=lambda r: (0 if r.get("epistemic_tier") == "local_referee" else 1, str(r.get("model") or "")))
    idx = build_hub_index(reports)
    ts_path = out_dir / "timeseries.json"
    existing_ts = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.exists() else None
    ts_data = update_timeseries(reports, existing=existing_ts)
    (out_dir / "index.json").write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    ts_path.write_text(json.dumps(ts_data, indent=2) + "\n", encoding="utf-8")
    Path(a.html).parent.mkdir(parents=True, exist_ok=True)
    Path(a.html).write_text(render_live_hub_html(reports, timeseries=ts_data), encoding="utf-8")
    print(f"[live_sweep] Built Live Audit Hub ({len(reports)} models, {len(ts_data['events'])} drift events) -> {a.html}")


if __name__ == "__main__":
    main()
