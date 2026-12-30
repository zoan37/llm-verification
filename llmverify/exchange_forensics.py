"""Exchange, pricing, clearinghouse, residency, and router-injection forensics.

Pure-Python statistical detectors distilled from multi-provider inference marketplace audits:
  1. `detect_price_jitter_bot` & `detect_penny_jumper`:
     - Static ratio clustering in `[1 - eps, 1 + eps]` with locked input/output scalar coupling
       and an FX-rate control (so honest constant EUR/USD conversion is cleanly exonerated).
     - Dynamic time-lapse re-roll test against the exact `Triangular(-2*eps, 0, +2*eps)` PDF
       (`sigma_theo = (2 * eps) / sqrt(6)`).
     - Automated penny-jumper / fixed-undercut shadow repricer detection (e.g., `-1 bps` / `-1%`).
  2. `audit_clearinghouse_settlement`:
     - Reconciles settled balance deltas against reported token usage and `cap` headers.
     - Quantifies quiet buyer take-rates (e.g. `1.05x`), naive `ceil(utf8_bytes / 4)` input caps,
       and hardcoded vision-tile caps (`image_base + image_per_tile * tiles`).
  3. `detect_prefix_injection_cliff`:
     - Detects byte-threshold (`L -> L+1`) and multi-turn (`Turn 1 -> Turn 2`) hidden router
       prefix injection via paired `prompt_tokens` / `cached_tokens` / cost cliffs, as well as
       constant-offset hidden default system prompts (`no_sys` vs `system: ""`).
  4. `detect_fake_residency_kv`:
     - Cross-region KV-cache collision detector flagging regional endpoints that share a physical
       KV cache with global/US endpoints while charging regional markups.
  5. `audit_parameter_compliance`:
     - Flags `max_tokens` overbilling, silent drops of declared `logprobs`, lax `T > 2` handling,
       and `reasoning_effort` scaling compliance.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence


def _decimal_places(val: float) -> int:
    """Count significant decimal digits of a positive float (e.g., 0.15023955 -> 8)."""
    s = f"{val:.12f}".rstrip("0")
    if "." not in s:
        return 0
    return len(s.split(".", 1)[1])


@dataclass
class PriceJitterReport:
    provider: str
    n_offers: int
    n_ge5_decimals: int
    ge5_decimal_frac: float
    n_matched_ref: int
    n_within_eps: int
    within_eps_frac: float
    median_in_out_coupling_err: Optional[float]
    fx_constant_ratio: Optional[float]
    fx_cv: Optional[float]
    fx_exonerated: bool
    # Dynamic re-roll Triangular-PDF statistics (when offers_t2 is supplied)
    n_reroll_common: int = 0
    n_reroll_changed: int = 0
    n_reroll_within_2eps: int = 0
    reroll_within_2eps_frac: Optional[float] = None
    reroll_sigma_emp: Optional[float] = None
    reroll_sigma_theo: Optional[float] = None
    reroll_sigma_match: Optional[float] = None
    reroll_median_in_out_diff: Optional[float] = None
    verdict: str = "insufficient_data"


def detect_price_jitter_bot(
    provider: str,
    offers_t1: Sequence[Mapping[str, object]],
    reference_prices: Mapping[str, Mapping[str, float]],
    *,
    offers_t2: Optional[Sequence[Mapping[str, object]]] = None,
    eps: float = 0.0025,
    fx_cv_threshold: float = 0.001,
) -> PriceJitterReport:
    """Detect static or dynamically re-rolling Uniform(1-eps, 1+eps) price-jitter bots.

    Each offer mapping should provide:
      - `model` (canonical model key matching `reference_prices`)
      - `rate_in` (float USD / 1M tokens)
      - optional `rate_out` (float USD / 1M tokens)

    Exonerates honest constant FX conversion (e.g., EUR->USD across all offers with CV < `fx_cv_threshold`).
    """
    n_offers = len(offers_t1)
    n_ge5 = 0
    in_ratios: list[float] = []
    within_eps = 0
    coupling_errs: list[float] = []

    for o in offers_t1:
        r_in = o.get("rate_in")
        r_out = o.get("rate_out")
        if isinstance(r_in, (int, float)) and r_in > 0 and _decimal_places(float(r_in)) >= 5:
            n_ge5 += 1
        elif isinstance(r_out, (int, float)) and r_out > 0 and _decimal_places(float(r_out)) >= 5:
            n_ge5 += 1

        model = str(o.get("model") or "")
        ref = reference_prices.get(model)
        if not ref or not isinstance(r_in, (int, float)) or r_in <= 0:
            continue
        ref_in = ref.get("rate_in")
        if not isinstance(ref_in, (int, float)) or ref_in <= 0:
            continue
        ratio_in = float(r_in) / float(ref_in)
        in_ratios.append(ratio_in)
        if abs(ratio_in - 1.0) <= eps + 1e-9:
            within_eps += 1
        ref_out = ref.get("rate_out")
        if isinstance(r_out, (int, float)) and r_out > 0 and isinstance(ref_out, (int, float)) and ref_out > 0:
            ratio_out = float(r_out) / float(ref_out)
            coupling_errs.append(abs(ratio_in - ratio_out) / max(ratio_in, 1e-12))

    n_matched = len(in_ratios)
    within_frac = (within_eps / n_matched) if n_matched else 0.0
    med_coupling = statistics.median(coupling_errs) if coupling_errs else None

    # FX-rate control: constant non-1.0 multiplier across matched offers (e.g., EUR/USD = 1.17282)
    fx_ratio: Optional[float] = None
    fx_cv: Optional[float] = None
    fx_exonerated = False
    if n_matched >= 3:
        mean_r = statistics.mean(in_ratios)
        sd_r = statistics.stdev(in_ratios)
        fx_ratio = round(mean_r, 6)
        fx_cv = sd_r / mean_r if mean_r > 0 else None
        if fx_cv is not None and fx_cv < fx_cv_threshold and abs(mean_r - 1.0) > 0.02:
            fx_exonerated = True

    rep = PriceJitterReport(
        provider=provider,
        n_offers=n_offers,
        n_ge5_decimals=n_ge5,
        ge5_decimal_frac=round(n_ge5 / n_offers, 4) if n_offers else 0.0,
        n_matched_ref=n_matched,
        n_within_eps=within_eps,
        within_eps_frac=round(within_frac, 4),
        median_in_out_coupling_err=round(med_coupling, 9) if med_coupling is not None else None,
        fx_constant_ratio=fx_ratio,
        fx_cv=round(fx_cv, 6) if fx_cv is not None else None,
        fx_exonerated=fx_exonerated,
    )

    # Dynamic time-lapse Triangular(-2*eps, 0, +2*eps) re-roll test
    if offers_t2 is not None:
        idx1 = {str(o.get("model") or ""): o for o in offers_t1 if o.get("model")}
        idx2 = {str(o.get("model") or ""): o for o in offers_t2 if o.get("model")}
        common = sorted(set(idx1) & set(idx2))
        rep.n_reroll_common = len(common)
        deltas_in: list[float] = []
        in_out_diffs: list[float] = []
        n_changed = 0
        for m in common:
            a, b = idx1[m], idx2[m]
            a_in, b_in = a.get("rate_in"), b.get("rate_in")
            if not (isinstance(a_in, (int, float)) and isinstance(b_in, (int, float)) and a_in > 0):
                continue
            d_in = (float(b_in) - float(a_in)) / float(a_in)
            if abs(d_in) > 1e-12:
                n_changed += 1
            if abs(d_in) <= 2.0 * eps + 1e-9:
                deltas_in.append(d_in)
                a_out, b_out = a.get("rate_out"), b.get("rate_out")
                if isinstance(a_out, (int, float)) and isinstance(b_out, (int, float)) and a_out > 0:
                    d_out = (float(b_out) - float(a_out)) / float(a_out)
                    in_out_diffs.append(abs(d_in - d_out))
        rep.n_reroll_changed = n_changed
        rep.n_reroll_within_2eps = len(deltas_in)
        rep.reroll_within_2eps_frac = round(len(deltas_in) / len(common), 4) if common else None
        if len(deltas_in) >= 5:
            sigma_emp = statistics.stdev(deltas_in)
            sigma_theo = (2.0 * eps) / math.sqrt(6.0)
            rep.reroll_sigma_emp = round(sigma_emp, 7)
            rep.reroll_sigma_theo = round(sigma_theo, 7)
            rep.reroll_sigma_match = round(max(0.0, 1.0 - abs(sigma_emp - sigma_theo) / sigma_theo), 4)
        if in_out_diffs:
            rep.reroll_median_in_out_diff = round(statistics.median(in_out_diffs), 9)

    # Classification
    if fx_exonerated:
        rep.verdict = "clean_fx_conversion"
    elif (
        rep.reroll_sigma_match is not None
        and rep.reroll_sigma_match >= 0.85
        and (rep.reroll_within_2eps_frac or 0.0) >= 0.85
        and rep.n_reroll_changed >= 5
    ):
        rep.verdict = "confirmed_rerolling_jitter_bot"
    elif n_matched >= 5 and within_frac >= 0.85 and rep.ge5_decimal_frac >= 0.50:
        rep.verdict = "suspected_static_jitter_mirror"
    elif n_offers > 0:
        rep.verdict = "clean_no_jitter"
    return rep


@dataclass
class PennyJumperMatch:
    shadow_provider: str
    target_provider: str
    model: str
    ratio_t1: float
    ratio_t2: float
    undercut_bps: float
    coupled_output_match: bool


def detect_penny_jumper(
    book_t1: Sequence[Mapping[str, object]],
    book_t2: Sequence[Mapping[str, object]],
    *,
    max_undercut_pct: float = 2.0,
    ratio_tol: float = 1e-5,
) -> list[PennyJumperMatch]:
    """Detect automated undercut/penny-jumper bots shadowing a peer across reprices.

    Flags provider pairs `(A, B)` serving the same `model` where:
      - `B` actually changed price between `t1` and `t2`, AND
      - `A / B` remained locked to the exact same `< 1.0` ratio (within `ratio_tol`, e.g., `0.9999` = `-1 bps`).
    """
    idx1 = {(str(o["provider"]), str(o["model"])): o for o in book_t1 if "provider" in o and "model" in o}
    idx2 = {(str(o["provider"]), str(o["model"])): o for o in book_t2 if "provider" in o and "model" in o}

    by_model: dict[str, list[str]] = {}
    for prov, model in set(idx1) & set(idx2):
        by_model.setdefault(model, []).append(prov)

    hits: list[PennyJumperMatch] = []
    for model, provs in sorted(by_model.items()):
        if len(provs) < 2:
            continue
        for shadow in provs:
            for target in provs:
                if shadow == target:
                    continue
                s1, s2 = idx1[(shadow, model)], idx2[(shadow, model)]
                t1, t2 = idx1[(target, model)], idx2[(target, model)]
                t1_in, t2_in = float(t1.get("rate_in") or 0), float(t2.get("rate_in") or 0)
                s1_in, s2_in = float(s1.get("rate_in") or 0), float(s2.get("rate_in") or 0)
                if t1_in <= 0 or t2_in <= 0 or s1_in <= 0 or s2_in <= 0:
                    continue
                # Target must have moved meaningfully so static prices don't false-trigger
                if abs(t2_in - t1_in) / t1_in < 1e-4:
                    continue
                r1 = s1_in / t1_in
                r2 = s2_in / t2_in
                if not (1.0 - max_undercut_pct / 100.0 <= r1 < 1.0 - 1e-6):
                    continue
                if abs(r1 - r2) <= ratio_tol:
                    coupled_out = False
                    t1_out, t2_out = float(t1.get("rate_out") or 0), float(t2.get("rate_out") or 0)
                    s1_out, s2_out = float(s1.get("rate_out") or 0), float(s2.get("rate_out") or 0)
                    if t1_out > 0 and t2_out > 0 and s1_out > 0 and s2_out > 0:
                        ro1, ro2 = s1_out / t1_out, s2_out / t2_out
                        coupled_out = abs(ro1 - r1) <= ratio_tol and abs(ro2 - r2) <= ratio_tol
                    hits.append(
                        PennyJumperMatch(
                            shadow_provider=shadow,
                            target_provider=target,
                            model=model,
                            ratio_t1=round(r1, 8),
                            ratio_t2=round(r2, 8),
                            undercut_bps=round((1.0 - r2) * 10_000.0, 4),
                            coupled_output_match=coupled_out,
                        )
                    )
    return hits


@dataclass
class SettlementAuditResult:
    n_calls: int
    estimated_fee_multiplier: Optional[float]
    n_cap_clamped: int
    n_bytes4_exact_matches: int
    worst_input_paid_pct: Optional[float]
    per_call: list[dict] = field(default_factory=list)


def audit_clearinghouse_settlement(
    observations: Sequence[Mapping[str, object]],
    *,
    image_base_tokens: int = 85,
    image_per_tile_tokens: int = 170,
    match_tol: float = 0.005,
) -> SettlementAuditResult:
    """Audit settled clearinghouse charges for quiet take-rates and `ceil(utf8_bytes/4)` cap haircuts.

    Each observation provides:
      - `label`, `utf8_bytes`, `prompt_tokens`, `completion_tokens`, `max_tokens`,
        `rate_in` (USD/1M), `rate_out` (USD/1M), `delta_spent` (USD),
        optional `cap_header` (USD), optional `image_tiles` (int).
    """
    unclamped_ratios: list[float] = []
    for o in observations:
        pt = int(o.get("prompt_tokens") or 0)
        ct = int(o.get("completion_tokens") or 0)
        r_in = float(o.get("rate_in") or 0.0)
        r_out = float(o.get("rate_out") or 0.0)
        spent = float(o.get("delta_spent") or 0.0)
        cap_hdr = o.get("cap_header")
        raw = (pt * r_in + ct * r_out) / 1e6
        if raw > 0 and spent > 0:
            if cap_hdr is None or spent < float(cap_hdr) * (1.0 - 1e-4):
                unclamped_ratios.append(spent / raw)

    fee_mult = round(statistics.median(unclamped_ratios), 6) if unclamped_ratios else 1.0
    n_clamped = 0
    n_bytes4 = 0
    worst_in_pct: Optional[float] = None
    rows: list[dict] = []

    for o in observations:
        n_bytes = int(o.get("utf8_bytes") or 0)
        pt = int(o.get("prompt_tokens") or 0)
        ct = int(o.get("completion_tokens") or 0)
        max_tok = int(o.get("max_tokens") or 0)
        r_in = float(o.get("rate_in") or 0.0)
        r_out = float(o.get("rate_out") or 0.0)
        spent = float(o.get("delta_spent") or 0.0)
        tiles = int(o.get("image_tiles") or 0)
        media_tok = (image_base_tokens + image_per_tile_tokens * tiles) if tiles > 0 else 0
        est_in = math.ceil(n_bytes / 4.0) + media_tok
        pred_cap = fee_mult * (est_in * r_in + max_tok * r_out) / 1e6
        raw_with_fee = fee_mult * (pt * r_in + ct * r_out) / 1e6
        clamped = (raw_with_fee > 0 and spent < raw_with_fee * (1.0 - match_tol))
        if clamped:
            n_clamped += 1
        bytes4_match = (pred_cap > 0 and abs(spent - pred_cap) / pred_cap <= match_tol)
        if clamped and bytes4_match:
            n_bytes4 += 1
        implied_in_pct: Optional[float] = None
        if pt > 0 and r_in > 0 and fee_mult > 0:
            in_usd = (spent / fee_mult) - (ct * r_out / 1e6)
            implied_in_tok = max(0.0, in_usd / (r_in / 1e6))
            implied_in_pct = round(min(100.0, implied_in_tok / pt * 100.0), 2)
            if worst_in_pct is None or implied_in_pct < worst_in_pct:
                worst_in_pct = implied_in_pct
        rows.append(
            {
                "label": str(o.get("label") or ""),
                "est_in_tokens": est_in,
                "reported_pt": pt,
                "clamped": clamped,
                "bytes4_cap_match": bool(clamped and bytes4_match),
                "implied_input_paid_pct": implied_in_pct,
                "pred_cap_usd": round(pred_cap, 10),
                "delta_spent_usd": round(spent, 10),
            }
        )

    return SettlementAuditResult(
        n_calls=len(observations),
        estimated_fee_multiplier=fee_mult if unclamped_ratios else None,
        n_cap_clamped=n_clamped,
        n_bytes4_exact_matches=n_bytes4,
        worst_input_paid_pct=worst_in_pct,
        per_call=rows,
    )


@dataclass
class PrefixInjectionFinding:
    trigger_type: str  # "byte_threshold" | "multiturn_turn2" | "hidden_default_sysprompt"
    before_label: str
    after_label: str
    extra_prompt_tokens: int
    cache_before: int
    cache_after: int
    cache_wiped: bool
    cost_delta_usd: Optional[float]


def detect_prefix_injection_cliff(
    pairs: Sequence[Mapping[str, object]],
    *,
    min_extra_tokens: int = 8,
    min_warm_cache: int = 512,
) -> list[PrefixInjectionFinding]:
    """Detect hidden router prefix injections across byte cliffs, Turn 1->2, or no-sys vs empty-sys pairs."""
    findings: list[PrefixInjectionFinding] = []
    for p in pairs:
        pt_before = int(p.get("pt_before") or 0)
        pt_after = int(p.get("pt_after") or 0)
        expected_delta = int(p.get("expected_token_delta") or 0)
        extra_pt = (pt_after - pt_before) - expected_delta
        c_before = int(p.get("cached_before") or 0)
        c_after = int(p.get("cached_after") or 0)
        wiped = c_before >= min_warm_cache and c_after == 0
        if extra_pt >= min_extra_tokens or wiped:
            cost_b = p.get("cost_before")
            cost_a = p.get("cost_after")
            cdelta = round(float(cost_a) - float(cost_b), 10) if (cost_b is not None and cost_a is not None) else None
            findings.append(
                PrefixInjectionFinding(
                    trigger_type=str(p.get("trigger_type") or "byte_threshold"),
                    before_label=str(p.get("before_label") or ""),
                    after_label=str(p.get("after_label") or ""),
                    extra_prompt_tokens=extra_pt,
                    cache_before=c_before,
                    cache_after=c_after,
                    cache_wiped=wiped,
                    cost_delta_usd=cdelta,
                )
            )
    return findings


@dataclass
class ResidencyAuditRow:
    provider: str
    deployment_global: str
    deployment_regional: str
    claimed_region: str
    cache_overlap_ratio: float
    input_markup_x: Optional[float]
    cache_markup_x: Optional[float]
    fake_residency: bool


def detect_fake_residency_kv(
    pairs: Sequence[Mapping[str, object]],
    *,
    overlap_threshold: float = 0.50,
) -> list[ResidencyAuditRow]:
    """Flag regional deployments that hit a KV cache warmed moments earlier on a global/US endpoint."""
    rows: list[ResidencyAuditRow] = []
    for p in pairs:
        pt = max(1, int(p.get("prompt_tokens") or 1))
        cached = max(0, int(p.get("regional_cached_tokens") or 0))
        overlap = cached / pt
        g_in, r_in = p.get("global_rate_in"), p.get("regional_rate_in")
        g_cr, r_cr = p.get("global_rate_cache"), p.get("regional_rate_cache")
        in_x = round(float(r_in) / float(g_in), 3) if (isinstance(g_in, (int, float)) and g_in > 0 and isinstance(r_in, (int, float))) else None
        cr_x = round(float(r_cr) / float(g_cr), 3) if (isinstance(g_cr, (int, float)) and g_cr > 0 and isinstance(r_cr, (int, float))) else None
        rows.append(
            ResidencyAuditRow(
                provider=str(p.get("provider") or ""),
                deployment_global=str(p.get("deployment_global") or ""),
                deployment_regional=str(p.get("deployment_regional") or ""),
                claimed_region=str(p.get("claimed_region") or "eu"),
                cache_overlap_ratio=round(overlap, 4),
                input_markup_x=in_x,
                cache_markup_x=cr_x,
                fake_residency=(overlap >= overlap_threshold),
            )
        )
    return rows


def audit_parameter_compliance(records: Sequence[Mapping[str, object]]) -> list[dict]:
    """Evaluate OpenAI parameter honoring across providers (`max_tokens`, `logprobs`, `T=99`, `reasoning_effort`)."""
    out: list[dict] = []
    for r in records:
        defects: list[str] = []
        max_req = r.get("max_tokens_requested")
        max_ct = r.get("max_tokens_actual_ct")
        overbill_x: Optional[float] = None
        if isinstance(max_req, int) and max_req > 0 and isinstance(max_ct, int):
            if max_ct > max_req + max(2, int(0.2 * max_req)):
                overbill_x = round(max_ct / max_req, 2)
                defects.append(f"max_tokens_overbill_{overbill_x}x")
        if r.get("declared_logprobs") and r.get("logprobs_http") == 200 and not r.get("returned_logprobs"):
            defects.append("silent_logprobs_drop")
        if r.get("t99_http") == 200:
            defects.append("accepts_invalid_temp_99")
        eff_low = r.get("reasoning_tokens_low")
        eff_high = r.get("reasoning_tokens_high")
        eff_ratio: Optional[float] = None
        if isinstance(eff_low, int) and eff_low > 0 and isinstance(eff_high, int):
            eff_ratio = round(eff_high / eff_low, 2)
        out.append(
            {
                "deployment": str(r.get("deployment") or ""),
                "defects": defects,
                "max_tokens_overbill_x": overbill_x,
                "reasoning_effort_scale_x": eff_ratio,
                "clean": len(defects) == 0,
            }
        )
    return out
