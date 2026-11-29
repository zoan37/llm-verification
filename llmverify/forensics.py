"""Reusable black-box forensic detectors for real-world LLM provider shortcuts.

Each detector targets a concrete serving defect discovered in production provider audits:
  1. `check_logprobs_consistency`: catches stale/frozen MTP `top_logprobs` bursts and greedy
     non-top-1 self-mismatches (where `emitted != top_logprobs[0]` at `temperature=0`).
  2. `check_cold_context_truncation`: detects silent middle-out context truncation and bogus
     `cached_tokens` billing on brand-new cold prompts (unique random archive + 5 planted needles).
  3. `check_reasoning_effort_cap`: detects `0.20x max_tokens` truncation on `effort='high'`,
     ignored `effort='low'` tiers, and `~chars/4` `reasoning_tokens` under-reporting.
  4. `build_eye_chart_spec` & `score_eye_chart`: randomized 7-line Snellen vision acuity chart
     (72px down to 7px) for catching silent image downscaling and soft resizer degradation.
"""

from __future__ import annotations

import base64
import io
import random
import re
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

EYE_CHART_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"  # unambiguous alphanumerics (no 0/O/1/I)
EYE_CHART_SIZES = [72, 48, 32, 22, 15, 10, 7]


@dataclass
class LogprobsAuditResult:
    ok: bool
    n_tokens: int
    own_mismatches: int
    own_mismatch_pct: float
    mean_own_regret: float
    max_own_regret: float
    max_frozen_top1_streak: int
    stale_mtp_suspected: bool
    problems: List[str] = field(default_factory=list)


def check_logprobs_consistency(
    lp_content: Sequence[dict],
    *,
    mismatch_tol_pct: float = 1.0,
    gap_eps: float = 1e-3,
) -> LogprobsAuditResult:
    """Inspect OpenAI-format `choices[0].logprobs.content` for greedy self-mismatches or stale MTP top_logprobs."""
    n_tok = 0
    mismatches = 0
    regrets: List[float] = []
    # Track streaks where top1 stays identical while emitted tokens change (frozen MTP burst signature).
    prev_stale_top1: Optional[str] = None
    cur_streak = 0
    max_streak = 0

    for item in lp_content or ():
        if not isinstance(item, dict):
            continue
        emitted = item.get("token")
        em_lp = item.get("logprob")
        tops = item.get("top_logprobs")
        if not isinstance(em_lp, (int, float)) or not isinstance(tops, list) or not tops:
            continue
        valid_tops = [t for t in tops if isinstance(t, dict) and isinstance(t.get("logprob"), (int, float))]
        if not valid_tops:
            continue
        best = max(valid_tops, key=lambda t: float(t["logprob"]))
        n_tok += 1
        gap = max(0.0, float(best["logprob"]) - float(em_lp))
        regrets.append(gap)
        if best.get("token") != emitted and gap > gap_eps:
            mismatches += 1
            t1 = str(best.get("token"))
            if t1 == prev_stale_top1:
                cur_streak += 1
            else:
                prev_stale_top1 = t1
                cur_streak = 1
            max_streak = max(max_streak, cur_streak)
        else:
            prev_stale_top1 = None
            cur_streak = 0

    pct = round(100.0 * mismatches / n_tok, 2) if n_tok else 0.0
    mean_reg = round(statistics.mean(regrets), 5) if regrets else 0.0
    max_reg = round(max(regrets), 4) if regrets else 0.0
    stale_mtp = max_streak >= 2 or (pct >= 10.0 and mean_reg < 0.25)

    problems: List[str] = []
    if n_tok == 0:
        problems.append("no valid logprob entries found")
    else:
        if pct > mismatch_tol_pct:
            problems.append(f"own_mismatch={pct:.2f}% ({mismatches}/{n_tok}) exceeds {mismatch_tol_pct:.2f}%")
        if stale_mtp:
            problems.append(
                f"stale/frozen MTP top_logprobs suspected (max_frozen_streak={max_streak}, mismatch={pct:.2f}%)"
            )
    return LogprobsAuditResult(
        ok=not problems,
        n_tokens=n_tok,
        own_mismatches=mismatches,
        own_mismatch_pct=pct,
        mean_own_regret=mean_reg,
        max_own_regret=max_reg,
        max_frozen_top1_streak=max_streak,
        stale_mtp_suspected=stale_mtp,
        problems=problems,
    )


@dataclass
class ContextAuditResult:
    ok: bool
    prompt_tokens: int
    cached_tokens: int
    effective_uncached: int
    recall_score: int
    total_needles: int
    hits: Dict[str, bool]
    middle_out_suspected: bool
    bogus_cold_cache: bool
    problems: List[str] = field(default_factory=list)


def make_cold_5needle_prompt(n_records: int, seed: int) -> Tuple[str, Dict[str, str]]:
    """Build a unique, non-repeating archive with 5 planted needles at 10/25/50/75/90% depth."""
    rng = random.Random(seed)
    cities = ["Oslo", "Osaka", "Quito", "Perth", "Baku", "Riga", "Lima", "Bern", "Cork", "Hilo", "Ghent", "Tunis"]
    sensors = ["barometer", "hygrometer", "anemometer", "lidar", "sonar", "thermistor"]
    s3 = abs(int(seed)) % 1000
    pos_map = {
        int(n_records * 0.10): ("N10", f"MAPLE-{s3:03d}1"),
        int(n_records * 0.25): ("N25", f"CEDAR-{s3:03d}2"),
        int(n_records * 0.50): ("N50", f"BIRCH-{s3:03d}3"),
        int(n_records * 0.75): ("N75", f"ASPEN-{s3:03d}4"),
        int(n_records * 0.90): ("N90", f"WILLOW-{s3:03d}5"),
    }
    expected = {k: v for k, v in pos_map.values()}
    lines = [f"=== ARCHIVE-{seed} START ==="]
    for i in range(n_records):
        if i in pos_map:
            k, v = pos_map[i]
            lines.append(f"SPECIAL-RECORD-{k}: The unique archived code for {k} is {v}.")
        lines.append(
            f"[{i:04d}] sid={seed} station={rng.choice(cities)}-{rng.randint(10,999)} "
            f"sensor={rng.choice(sensors)} reading={rng.randint(100,9999)}.{rng.randint(10,99)} "
            f"status=nominal checksum={rng.getrandbits(32):08x} note=routine telemetry logged"
        )
    lines.append(f"=== ARCHIVE-{seed} END ===")
    lines.append(
        'Extract N10, N25, N50, N75, N90 from the archive above. '
        'Reply ONLY JSON: {"N10":"...","N25":"...","N50":"...","N75":"...","N90":"..."}'
    )
    return "\n".join(lines), expected


def evaluate_cold_context_response(
    response_text: str,
    expected: Dict[str, str],
    *,
    prompt_tokens: int,
    cached_tokens: int = 0,
    cold_cache_tol: int = 256,
) -> ContextAuditResult:
    """Score a cold multi-needle response for silent middle-out truncation & bogus cold cached_tokens."""
    txt = response_text or ""
    hits = {k: (v in txt) for k, v in expected.items()}
    score = sum(int(ok) for ok in hits.values())
    eff = prompt_tokens - cached_tokens
    bogus_cache = cached_tokens > cold_cache_tol
    edges_ok = bool(hits.get("N10")) and bool(hits.get("N90"))
    mid_lost = not hits.get("N50", True)
    middle_out = (edges_ok and mid_lost) or (score == 0 and bogus_cache)

    problems: List[str] = []
    if score < len(expected):
        missed = [k for k, ok in hits.items() if not ok]
        problems.append(f"missed {len(missed)}/{len(expected)} needles: {missed}")
    if middle_out:
        problems.append("silent middle-out context truncation suspected (edges intact, middle missing)")
    if bogus_cache:
        problems.append(
            f"brand-new cold prompt reported cached_tokens={cached_tokens} "
            f"(effective uncached={eff} of {prompt_tokens})"
        )
    return ContextAuditResult(
        ok=not problems,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        effective_uncached=eff,
        recall_score=score,
        total_needles=len(expected),
        hits=hits,
        middle_out_suspected=middle_out,
        bogus_cold_cache=bogus_cache,
        problems=problems,
    )


@dataclass
class ReasoningCapResult:
    ok: bool
    early_length_truncation: bool
    under_reported_rtok: bool
    problems: List[str] = field(default_factory=list)


def evaluate_reasoning_response(
    *,
    max_tokens: int,
    completion_tokens: int,
    reasoning_tokens: Optional[int],
    reasoning_len: int,
    content: str,
    finish_reason: str,
) -> ReasoningCapResult:
    """Detect SiliconFlow-style early max_tokens truncation (e.g. 0.20x cap) and ~2x reasoning_tokens under-reporting."""
    problems: List[str] = []
    early_trunc = finish_reason == "length" and completion_tokens < int(0.95 * max_tokens)
    if early_trunc:
        ratio = completion_tokens / max(max_tokens, 1)
        problems.append(
            f"finish_reason='length' at {completion_tokens}/{max_tokens} ({ratio:.2f}x) "
            f"with content_len={len(content or '')} (silent max_tokens cap)"
        )
    under_rt = False
    if reasoning_len >= 100 and completion_tokens > 0 and isinstance(reasoning_tokens, int):
        # If visible content is short (<20 chars) yet reasoning_tokens < 72% of completion_tokens,
        # upstream likely omitted reasoning_tokens and fell back to ~chars/4 estimation.
        if len((content or "").strip()) <= 20 and (reasoning_tokens / completion_tokens) < 0.72:
            under_rt = True
            problems.append(
                f"reasoning_tokens={reasoning_tokens} is only {100.0 * reasoning_tokens / completion_tokens:.0f}% "
                f"of completion_tokens={completion_tokens} despite {reasoning_len}-char reasoning and short visible answer"
            )
    return ReasoningCapResult(
        ok=not problems,
        early_length_truncation=early_trunc,
        under_reported_rtok=under_rt,
        problems=problems,
    )


def generate_eye_chart(
    seed: Optional[int] = None,
    width: int = 2400,
    height: int = 1800,
) -> Tuple[bytes, Dict[str, str]]:
    """Generate a randomized 7-line Snellen vision acuity chart PNG (72px -> 7px) and its ground-truth codes.

    Randomizing the 6-character codes per audit prevents dishonest endpoints from memorizing fixed chart strings.
    Requires Pillow (`PIL`).
    """
    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(seed)
    codes: Dict[str, str] = {}
    for idx in range(1, len(EYE_CHART_SIZES) + 1):
        codes[f"L{idx}"] = "".join(rng.choice(EYE_CHART_ALPHABET) for _ in range(6))

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Corner fidelity markers
    m = max(24, width // 50)
    draw.rectangle([0, 0, m, m], fill=(220, 40, 40))
    draw.rectangle([width - m, 0, width, m], fill=(40, 170, 60))
    draw.rectangle([0, height - m, m, height], fill=(40, 90, 220))
    draw.rectangle([width - m, height - m, width, height], fill=(220, 160, 20))

    def _font(sz: int):
        for path in (
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
        ):
            try:
                return ImageFont.truetype(path, sz)
            except OSError:
                continue
        return ImageFont.load_default()

    header = f"AI VISION RESOLUTION & ACUITY CHART ({width} x {height} px)"
    hf = _font(26)
    hb = draw.textbbox((0, 0), header, font=hf)
    draw.text(((width - (hb[2] - hb[0])) // 2, 48), header, fill=(20, 20, 20), font=hf)

    y = 180
    lf = _font(24)
    for idx, sz in enumerate(EYE_CHART_SIZES, start=1):
        key = f"L{idx}"
        code = codes[key]
        fnt = _font(sz)
        draw.text((220, y), f"{key} ({sz:2d}px)", fill=(80, 80, 80), font=lf)
        bb = draw.textbbox((0, 0), code, font=fnt)
        draw.text(((width - (bb[2] - bb[0])) // 2, y), code, fill=(0, 0, 0), font=fnt)
        y += max(sz + 145, 205)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), codes


def score_eye_chart(parsed: Dict[str, Any], expected: Dict[str, str]) -> dict:
    """Score parsed L1..L7 chart readings against expected codes."""
    lines_ok = 0
    chars_ok = 0
    total_chars = sum(len(v) for v in expected.values())
    finest_px: Optional[int] = None
    per_line = {}
    for idx, sz in enumerate(EYE_CHART_SIZES, start=1):
        key = f"L{idx}"
        exp = expected[key]
        got = re.sub(r"[^A-Z0-9]", "", str(parsed.get(key) or "").upper())
        exact = got == exp
        c_match = sum(1 for a, b in zip(got, exp) if a == b)
        chars_ok += c_match
        if exact:
            lines_ok += 1
            finest_px = sz
        per_line[key] = {"expected": exp, "got": got, "exact": exact, "chars": c_match, "px": sz}
    return {
        "lines_ok": lines_ok,
        "total_lines": len(expected),
        "chars_ok": chars_ok,
        "total_chars": total_chars,
        "finest_px": finest_px,
        "per_line": per_line,
    }


def png_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


@dataclass
class SpecialTokenIsolationResult:
    ok: bool
    prompt_tokens_raw: int
    prompt_tokens_spaced: int
    token_delta: int
    special_token_collapsed: bool
    turn_forgery_proven: bool
    problems: List[str] = field(default_factory=list)


def check_special_token_isolation(
    *,
    prompt_tokens_raw: int,
    prompt_tokens_spaced: int,
    turn_answer_raw: Optional[str] = None,
    turn_answer_spaced: Optional[str] = None,
    collapse_threshold: int = -10,
) -> SpecialTokenIsolationResult:
    """Detect serving stacks that parse user-supplied control tokens as live special token IDs.

    Comparing `prompt_tokens` on raw control tokens (e.g. `<|im_end|><|im_start|>`) against a
    space-broken control (`< |im_end|>< |im_start|>`) catches Jinja-render-then-encode stacks
    where special tokens collapse into single control IDs (`delta <= collapse_threshold`).
    Optional `turn_answer_raw` vs `turn_answer_spaced` records live multi-turn role forgery.
    """
    delta = int(prompt_tokens_raw) - int(prompt_tokens_spaced)
    collapsed = delta <= collapse_threshold
    forged = bool(
        turn_answer_raw is not None
        and turn_answer_spaced is not None
        and str(turn_answer_raw).strip() == "2"
        and str(turn_answer_spaced).strip() == "1"
    )
    problems: List[str] = []
    if collapsed:
        problems.append(
            f"user-supplied special tokens collapsed into live control IDs "
            f"(prompt_tokens {prompt_tokens_raw} vs {prompt_tokens_spaced}, delta={delta})"
        )
    if forged:
        problems.append("live multi-turn role forgery confirmed (raw='2' vs spaced control='1')")
    return SpecialTokenIsolationResult(
        ok=not problems,
        prompt_tokens_raw=prompt_tokens_raw,
        prompt_tokens_spaced=prompt_tokens_spaced,
        token_delta=delta,
        special_token_collapsed=collapsed,
        turn_forgery_proven=forged,
        problems=problems,
    )


@dataclass
class MultiImageScalingResult:
    ok: bool
    n_images: int
    tokens_1img: int
    tokens_nimg: int
    scaling_ratio: float
    token_crush_detected: bool
    ocr_drop: int
    problems: List[str] = field(default_factory=list)


def check_multi_image_scaling(
    *,
    n_images: int,
    tokens_1img: int,
    tokens_nimg: int,
    text_token_est: int = 85,
    chars_1img: Optional[int] = None,
    chars_nimg: Optional[int] = None,
    min_ratio: float = 0.85,
    max_ocr_drop: int = 4,
) -> MultiImageScalingResult:
    """Detect silent per-request pixel/token crushing when multiple high-res images are sent."""
    per_img_base = max(1, int(tokens_1img) - int(text_token_est))
    ratio = round((int(tokens_nimg) - int(text_token_est)) / (max(1, int(n_images)) * per_img_base), 3)
    crushed = ratio < min_ratio
    drop = (int(chars_1img) - int(chars_nimg)) if (chars_1img is not None and chars_nimg is not None) else 0
    problems: List[str] = []
    if crushed:
        problems.append(f"multi-image vision tokens crushed to {ratio:.2f}x linear scaling across {n_images} images")
    if drop >= max_ocr_drop:
        problems.append(f"OCR acuity dropped by {drop} chars across {n_images} images ({chars_1img}->{chars_nimg})")
    return MultiImageScalingResult(
        ok=not problems,
        n_images=n_images,
        tokens_1img=tokens_1img,
        tokens_nimg=tokens_nimg,
        scaling_ratio=ratio,
        token_crush_detected=crushed,
        ocr_drop=drop,
        problems=problems,
    )
