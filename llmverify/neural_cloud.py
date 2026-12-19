"""Zero-GPU Peer/FP16-Anchored `12k` Neural Cloud Audit Engine (`llmverify.neural_cloud`, Suite 86).

Packages our battle-tested Suites 73, 75, 80B, 84, and 85 live cloud forensics into one reusable,
Zero-PyTorch Pure-NumPy module requiring ZERO local GPU:
  1. Unique `~11k-12k` 3-Needle (Early / Mid / Late) corpus builder (anti-prefix-cache).
  2. Silent dropped-token streaming detector (`dropped_chars` + needle recall).
  3. Frozen speculative / MTP `top_logprobs` streak detector (`stale_mtp_max_streak`, `stale_mtp_steps`).
  4. `-9999` greedy tail-logprob sentinel detector & clamper (handles 1P DeepSeek cleanly!).
  5. Peer/FP16-anchored `0.357 MB Axial2DScaleTxNumpy v2` & `0.349 MB SleeperStep2DTxNumpy v2`
     cross-scoring on exact shared greedy prefixes!
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .neural import Axial2DScaleTxNumpy, SleeperStep2DTxNumpy, fit_sku_scale
from .openrouter import call as or_call, endpoint_tag, endpoints as or_endpoints, reasoning_of

SHORT_PROMPTS: List[str] = [
    "Explain in one concise paragraph how marine chronometers eliminated thermal drift at sea.",
    "Compare PostgreSQL MVCC snapshots and optimistic concurrency control in one tight technical paragraph.",
]

_TOPICS = [
    ("submarine telegraphy", "mirror galvanometers", "gutta-percha insulation", "high-voltage induction coils"),
    ("precision horology", "bimetallic balance wheels", "invar pendulums", "barometric compensation chambers"),
    ("deep-sea cable repair", "grapnel assemblies", "repeater pressure housings", "fiber splicing benches"),
    ("observatory astrometry", "meridian transit circles", "mercury-float bearings", "micrometer eyepieces"),
    ("geothermal turbines", "silica scaling traps", "binary rankine loops", "basalt injection wells"),
    ("cryogenic metrology", "superconducting gravimeters", "liquid-helium dewars", "josephson voltage arrays"),
    ("hydraulic lock engineering", "miter gate seals", "culvert filling valves", "silt-flushing sluices"),
    ("radiotelemetry stations", "parabolic feed horns", "low-noise maser preamps", "azimuth elevation drives"),
    ("acoustic hall design", "helmholtz cavity resonators", "suspended cloud reflectors", "quadratic residue diffusers"),
    ("bridge aerodynamics", "tuned mass dampers", "wind-tunnel section models", "fairing edge spoilers"),
]
_PLACES = [
    "Reykjavik", "Valparaiso", "Trieste", "Halifax", "Nagasaki",
    "Bergen", "Dunedin", "Genoa", "Antwerp", "Kodiak",
]


def build_unique_12k_prompts(n_entries: int = 90) -> List[Tuple[str, List[str]]]:
    """Generate two ~10k-12k unique-entry technical dossiers with Early, Mid, and Late verbatim codes."""
    entries: List[str] = []
    for i in range(n_entries):
        dom, p1, p2, p3 = _TOPICS[i % len(_TOPICS)]
        city = _PLACES[(i * 3 + i // len(_TOPICS)) % len(_PLACES)]
        year = 1880 + (i * 7) % 135
        temp = 12 + (i * 11) % 64
        press = 101 + (i * 17) % 850
        drift = round(0.15 + ((i * 23) % 97) * 0.013, 3)
        entries.append(
            f"DOSSIER {i+1:03d} [{city.upper()} {year} — {dom.title()}]: "
            f"Field inspection note #{1000 + i * 19} recorded {p1} paired with {p2} under ambient "
            f"{temp} C and {press} kPa. Engineers logged a baseline drift of {drift} units/hr after {p3} "
            f"introduced secondary thermal coupling along manifold {chr(65 + (i % 12))}-{(i * 5) % 41:02d}. "
            f"Calibration pass {(i % 9) + 1} verified nominal return margins after compensating for "
            f"mechanical hysteresis and harmonic vibration at {(i * 13) % 340 + 40} Hz."
        )

    p1 = list(entries)
    p1.insert(14, "ENTRY 014B [CHECKPOINT EARLY]: Primary verification anchor code is EARLY-6408-FLINT. Record it verbatim.")
    p1.insert(46, "ENTRY 046B [CHECKPOINT MIDDLE]: Secondary verification anchor code is MID-2915-JADE. Record it verbatim.")
    p1.insert(79, "ENTRY 079B [CHECKPOINT LATE]: Final verification anchor code is LATE-8731-OPAL. Record it verbatim.")
    pr1 = (
        "Read the following technical archive carefully. Then output the three checkpoint codes (EARLY, MIDDLE, LATE) "
        "verbatim on the first line, followed by a brief 2-sentence synthesis of two entries.\n\n"
        + "\n\n".join(p1)
    )

    p2 = list(reversed(entries))
    p2.insert(14, "ENTRY 114B [AUDIT ALPHA]: First vault digest token is ALPHA-5039-QUARTZ. Keep exact hyphenation.")
    p2.insert(46, "ENTRY 146B [AUDIT BETA]: Second vault digest token is BETA-8814-CEDAR. Keep exact hyphenation.")
    p2.insert(79, "ENTRY 179B [AUDIT GAMMA]: Third vault digest token is GAMMA-3172-BASALT. Keep exact hyphenation.")
    pr2 = (
        "Examine the technical dossier below. First list the three audit tokens (ALPHA, BETA, GAMMA) verbatim with exact "
        "hyphens, then briefly compare the thermal engineering principles mentioned in the dossier.\n\n"
        + "\n\n".join(p2)
    )
    return [
        (pr1, ["EARLY-6408-FLINT", "MID-2915-JADE", "LATE-8731-OPAL"]),
        (pr2, ["ALPHA-5039-QUARTZ", "BETA-8814-CEDAR", "GAMMA-3172-BASALT"]),
    ]


def clean_top_logprobs(step: dict, lp_floor: float = -20.0, k: int = 20) -> Tuple[List[Tuple[str, float]], bool]:
    """Extract clamped `(token, logprob)` pairs and flag whether any `-9999`-style sentinel (`< -100`) appeared."""
    out: List[Tuple[str, float]] = []
    has_sentinel = False
    for item in (step.get("top_logprobs") or [])[:k]:
        lp = float(item.get("logprob", lp_floor))
        if lp < -100.0:
            has_sentinel = True
        if lp < lp_floor:
            lp = lp_floor
        out.append((str(item.get("token", "")), lp))
    return out, has_sentinel


def detect_stale_mtp_logprobs(replies: Sequence[dict]) -> Dict[str, int]:
    """Detect frozen speculative / MTP `top_logprobs` arrays repeated identically across consecutive tokens."""
    max_streak = stale_steps = tot_steps = 0
    for rec in replies:
        lps = rec.get("logprobs") or []
        prev_top = None
        streak = 0
        for step in lps:
            tot_steps += 1
            tops = tuple(
                (str(t.get("token", "")), round(float(t.get("logprob", 0.0)), 4))
                for t in (step.get("top_logprobs") or [])[:5]
            )
            if prev_top is not None and tops == prev_top and len(tops) >= 3:
                streak += 1
                stale_steps += 1
                if streak > max_streak:
                    max_streak = streak
            else:
                streak = 0
            prev_top = tops
    return {"max_streak": max_streak, "stale_steps": stale_steps, "total_steps": tot_steps}


TRAILING_EOS_TOKENS = frozenset({
    "<|im_end|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "</s>",
    "<eos>",
    "<end_of_turn>",
    "<|end_of_turn|>",
    "<|return|>",
    "<|end|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<｜end▁of▁sentence｜>",
})


def _strip_trailing_eos_tokens(tokens: Sequence[str], content: str) -> List[str]:
    """Strip trailing EOS/stop control tokens from logprob tokens when excluded from `content`.

    Leaves leading or mid-reply leaked thinking/control tokens untouched so real
    output-path leakage (e.g. `<|end_message|><|message_model|><|content_text|>` before
    reply text) is still caught by `dropped_chars`.
    """
    eff = list(tokens)
    total_len = sum(len(t) for t in eff)
    while eff:
        last = eff[-1]
        if last == "":
            eff.pop()
            continue
        if last in TRAILING_EOS_TOKENS and (not content.endswith(last) or total_len > len(content)):
            eff.pop()
            total_len -= len(last)
            continue
        break
    return eff


def inspect_reply_integrity(replies: Sequence[dict]) -> Dict[str, object]:
    """Check dropped-token length mismatch, greedy own-logprob consistency, sentinel tails, and top-k depth."""
    dropped_chars = 0
    misms: List[float] = []
    max_k = 0
    has_sentinel = False
    for rec in replies:
        if rec.get("error") or not rec.get("content"):
            continue
        lps = rec.get("logprobs") or []
        if not lps:
            continue
        content = rec["content"]
        eff_tokens = _strip_trailing_eos_tokens([str(x.get("token", "")) for x in lps], content)
        joined = "".join(eff_tokens)
        dropped_chars += abs(len(content) - len(joined))
        mm = 0
        for step in lps:
            tops, sent = clean_top_logprobs(step)
            if sent:
                has_sentinel = True
            max_k = max(max_k, len(tops))
            if tops:
                best = max(lp for _, lp in tops)
                ch_lp = float(step.get("logprob", -99.0))
                if best - ch_lp > 0.05:
                    mm += 1
        misms.append(mm / max(len(lps), 1))
    return {
        "dropped_chars": dropped_chars,
        "own_mismatch": round(float(np.mean(misms)), 4) if misms else None,
        "top_k": max_k,
        "has_sentinel_tail": has_sentinel,
    }


def shared_prefix_len(lps_a: Sequence[dict], lps_b: Sequence[dict]) -> int:
    """Count exact consecutive matching tokens between two greedy logprob traces."""
    n = min(len(lps_a), len(lps_b))
    k = 0
    while k < n and str(lps_a[k].get("token", "")) == str(lps_b[k].get("token", "")):
        k += 1
    return k


def build_peer20_raw120(w_lps: Sequence[dict], a_lps: Sequence[dict]) -> Tuple[np.ndarray, float, float]:
    """Build boundary-clamped `(16, 120)` raw120 tensor directly from `(worker, anchor)` top-20 logprobs."""
    span = np.zeros((16, 120), dtype=np.float32)
    wgaps: List[float] = []
    maes: List[float] = []
    for t in range(16):
        wt, _ = clean_top_logprobs(w_lps[t])
        at, _ = clean_top_logprobs(a_lps[t])
        if not wt or not at:
            continue
        a_dict: Dict[str, Tuple[int, float]] = {}
        for rk, (tk, lp) in enumerate(at):
            if tk not in a_dict:
                a_dict[tk] = (rk, lp)
        a_floor = max(-20.0, min(lp for _, lp in at) - 0.1)
        w_dict = dict(wt)
        w_floor = max(-20.0, min(lp for _, lp in wt) - 0.1)
        wgaps.append(sum(math.exp(max(lp, -20.0)) * abs(w_dict.get(tk, w_floor) - lp) for tk, lp in at))
        maes.append(sum(abs(w_dict.get(tk, w_floor) - lp) for tk, lp in at[:5]) / min(5, len(at)))
        for k in range(min(20, len(wt))):
            tk, w_lp = wt[k]
            if tk in a_dict:
                r_rank, r_lp = a_dict[tk]
            else:
                r_rank, r_lp = 19, a_floor
            diff = w_lp - r_lp
            adiff = abs(diff)
            pw = math.exp(max(r_lp, -20.0)) * adiff
            r_shift = (r_rank - k) / 20.0
            b = k * 6
            span[t, b : b + 6] = [w_lp / 10.0, r_lp / 10.0, diff, adiff, pw, r_shift]
    return span, (float(np.mean(wgaps)) if wgaps else 0.0), (float(np.mean(maes)) if maes else 0.0)


def score_peer_cloud_audit(
    raw_by_tag: Dict[str, dict],
    *,
    preferred_anchors: Sequence[str] = ("cerebras/fp16", "coreweave/bf16", "coreweave/fp8", "parasail/fp8", "coreweave/fp4"),
) -> dict:
    """Zero-GPU score a collected `short + 12k long` OpenRouter audit dict using `Axial2D v2` + `SleeperStep2DTx v2`."""
    # Pick cleanest complete non-sentinel, non-stale-MTP anchor
    cand_order = list(preferred_anchors) + sorted(raw_by_tag.keys())
    anchor_tag: Optional[str] = None
    for cand in cand_order:
        ent = raw_by_tag.get(cand)
        if not ent:
            continue
        all_r = list(ent.get("short", [])) + list(ent.get("long", []))
        if len(ent.get("short", [])) >= 2 and len(ent.get("long", [])) >= 2 and all(x.get("logprobs") for x in all_r):
            mtp = detect_stale_mtp_logprobs(all_r)
            integ = inspect_reply_integrity(all_r)
            if mtp["max_streak"] == 0 and not integ["has_sentinel_tail"] and (integ["own_mismatch"] or 0.0) < 0.05:
                anchor_tag = cand
                break
    if anchor_tag is None:
        # Fallback: any endpoint with at least 1 logprobs reply (preferring most logprobs replies)
        best_cnt = 0
        for cand in cand_order:
            ent = raw_by_tag.get(cand)
            if not ent:
                continue
            cnt = sum(1 for x in list(ent.get("short", [])) + list(ent.get("long", [])) if x.get("logprobs"))
            if cnt > best_cnt:
                best_cnt = cnt
                anchor_tag = cand

    anc = raw_by_tag[anchor_tag] if anchor_tag is not None else {"short": [], "long": []}
    # Fit peer calibration scale on cleanest 1-2 non-anchor peers
    peer_wgs: List[Tuple[float, str]] = []
    if anchor_tag is not None:
        for tg, ent in raw_by_tag.items():
            if tg == anchor_tag:
                continue
            all_r = list(ent.get("short", [])) + list(ent.get("long", []))
            if not any(x.get("logprobs") for x in all_r):
                continue
            if detect_stale_mtp_logprobs(all_r)["max_streak"] > 0 or inspect_reply_integrity(all_r)["has_sentinel_tail"]:
                continue
            wgs = []
            for m in ("short", "long"):
                for i in range(min(len(ent.get(m, [])), len(anc.get(m, [])))):
                    wl, al = ent[m][i].get("logprobs") or [], anc[m][i].get("logprobs") or []
                    if wl and al and min(len(wl), len(al), shared_prefix_len(wl, al) + 1) >= 16:
                        _, wg, _ = build_peer20_raw120(wl[:16], al[:16])
                        wgs.append(wg)
            if wgs:
                peer_wgs.append((float(np.mean(wgs)), tg))
    peer_wgs.sort()
    cal_peers = [tg for _, tg in peer_wgs[:2]]
    cal_spans: List[np.ndarray] = []
    for tg in cal_peers:
        for m in ("short", "long"):
            for i in range(min(len(raw_by_tag[tg].get(m, [])), len(anc.get(m, [])))):
                wl, al = raw_by_tag[tg][m][i].get("logprobs") or [], anc[m][i].get("logprobs") or []
                if not wl or not al:
                    continue
                cm = min(len(wl), len(al), shared_prefix_len(wl, al) + 1)
                for s in range(cm // 16):
                    sp, _, _ = build_peer20_raw120(wl[s * 16 : (s + 1) * 16], al[s * 16 : (s + 1) * 16])
                    cal_spans.append(sp)
    sku_peer = fit_sku_scale(np.stack(cal_spans, axis=0)) if cal_spans else np.array([0.15, 0.15, 0.008, 0.06], dtype=np.float32)

    ax2 = Axial2DScaleTxNumpy()
    slp2 = SleeperStep2DTxNumpy()
    forensics: Dict[str, dict] = {}
    tot_usd = 0.0

    for tg in sorted(raw_by_tag.keys()):
        ent = raw_by_tag[tg]
        all_r = list(ent.get("short", [])) + list(ent.get("long", []))
        for r in all_r:
            u = r.get("usage")
            if isinstance(u, dict):
                tot_usd += float(u.get("cost") or 0.0)
        mtp = detect_stale_mtp_logprobs(all_r)
        integ = inspect_reply_integrity(all_r)
        ok_l = [x for x in ent.get("long", []) if not x.get("error") and x.get("content")]
        ndl = sum(sum(1 for c in x.get("codes", []) if c in x["content"].replace("\u2011", "-")) for x in ok_l)
        ndl_tot = sum(len(x.get("codes", [])) for x in ent.get("long", []))
        pts = [(x.get("usage") or {}).get("prompt_tokens") for x in ok_l if (x.get("usage") or {}).get("prompt_tokens")]
        row: Dict[str, object] = {
            "tag": tg,
            "quant": ent.get("quantization"),
            "errors": int(ent.get("errors", 0)),
            "needles": f"{ndl}/{ndl_tot}",
            "long_prompt_tokens": int(pts[0]) if pts else None,
            "dropped_chars": integ["dropped_chars"],
            "own_mismatch": integ["own_mismatch"],
            "top_k": integ["top_k"],
            "has_sentinel_tail": integ["has_sentinel_tail"],
            "stale_mtp_max_streak": mtp["max_streak"],
            "stale_mtp_steps": f"{mtp['stale_steps']}/{mtp['total_steps']}",
        }
        for m in ("short", "long"):
            axs, wgs, maes, pfxs, slps = [], [], [], [], []
            for i in range(min(len(ent.get(m, [])), len(anc.get(m, [])))):
                wl, al = ent[m][i].get("logprobs") or [], anc[m][i].get("logprobs") or []
                if not wl or not al:
                    continue
                p = shared_prefix_len(wl, al)
                pfxs.append(p)
                cm = min(len(wl), len(al), p + 1)
                if cm >= 16:
                    for s in range(cm // 16):
                        sp, wg, mae = build_peer20_raw120(wl[s * 16 : (s + 1) * 16], al[s * 16 : (s + 1) * 16])
                        axs.append(float(ax2.anomaly_score(sp, sku_peer)[0]))
                        slps.append(float(slp2.token_scores(sp, sku_peer).max()))
                        wgs.append(wg)
                        maes.append(mae)
                elif cm >= 4:
                    wg_l, mae_l = [], []
                    for t in range(cm):
                        wt, _ = clean_top_logprobs(wl[t])
                        at, _ = clean_top_logprobs(al[t])
                        if not wt or not at:
                            continue
                        wd = dict(wt)
                        wf = max(-20.0, min(lp for _, lp in wt) - 0.1)
                        wg_l.append(sum(math.exp(max(lp, -20.0)) * abs(wd.get(tk, wf) - lp) for tk, lp in at))
                        mae_l.append(sum(abs(wd.get(tk, wf) - lp) for tk, lp in at[:5]) / min(5, len(at)))
                    if wg_l:
                        wgs.append(float(np.mean(wg_l)))
                        maes.append(float(np.mean(mae_l)))
            row[f"{m}_pfx"] = pfxs
            row[f"{m}_ax2"] = round(float(np.mean(axs)), 3) if axs else None
            row[f"{m}_wgap"] = round(float(np.mean(wgs)), 4) if wgs else None
            row[f"{m}_mae"] = round(float(np.mean(maes)), 4) if maes else None
            row[f"{m}_slp2"] = round(float(np.mean(slps)), 3) if slps else None
        forensics[tg] = row

    return {
        "anchor": anchor_tag,
        "cal_peers": cal_peers,
        "sku_scale": [round(float(v), 5) for v in sku_peer],
        "spend_usd": round(tot_usd, 4),
        "n_endpoints": len(raw_by_tag),
        "forensics": forensics,
    }


def run_zero_gpu_neural_12k_audit(
    model_slug: str,
    *,
    max_workers: int = 6,
    tags: Optional[Sequence[str]] = None,
    reasoning_effort: Optional[str] = "none",
    max_tokens_short: int = 64,
    max_tokens_long: int = 80,
) -> Tuple[dict, Dict[str, dict]]:
    """Query OpenRouter `top_logprobs` endpoints for `model_slug` at Short + ~11k 3-Needle Context and score with Zero-GPU Neural Stack."""
    prompts_12k = build_unique_12k_prompts()
    eps_all = [e for e in or_endpoints(model_slug) if "top_logprobs" in (e.get("supported_parameters") or [])]
    uniq: List[dict] = []
    seen = set()
    allow = set(tags) if tags is not None else None
    for e in eps_all:
        tg = endpoint_tag(e)
        if tg in seen or (allow is not None and tg not in allow):
            continue
        seen.add(tg)
        uniq.append(e)

    def _query(e: dict) -> Tuple[str, dict]:
        tg = endpoint_tag(e)
        entry: Dict[str, object] = {"tag": tg, "quantization": e.get("quantization"), "short": [], "long": [], "errors": 0}
        for mode, plist in [("short", [(p, []) for p in SHORT_PROMPTS]), ("long", prompts_12k)]:
            for pr, codes in plist:
                payload = {
                    "model": model_slug,
                    "messages": [{"role": "user", "content": pr}],
                    "max_tokens": max_tokens_long if mode == "long" else max_tokens_short,
                    "temperature": 0,
                    "logprobs": True,
                    "top_logprobs": 20,
                    "provider": {"order": [tg], "allow_fallbacks": False},
                    "usage": {"include": True},
                }
                if reasoning_effort is not None:
                    payload["reasoning"] = {"effort": reasoning_effort, "exclude": True}
                try:
                    r = or_call("/chat/completions", payload)
                except Exception as ex:
                    entry["errors"] = int(entry["errors"]) + 1
                    entry[mode].append({"error": str(ex)[:180], "codes": codes})
                    continue
                if "error" in r and reasoning_effort is not None and "400" in str(r.get("error")):
                    payload_retry = dict(payload)
                    payload_retry.pop("reasoning", None)
                    payload_retry["max_tokens"] = max(int(payload_retry["max_tokens"]), 384)
                    try:
                        r = or_call("/chat/completions", payload_retry)
                    except Exception:
                        pass
                if "error" in r or not (r.get("choices") or []):
                    entry["errors"] = int(entry["errors"]) + 1
                    entry[mode].append({"error": str(r.get("error"))[:180], "codes": codes})
                    continue
                ch = r["choices"][0]
                msg = ch.get("message") or {}
                entry[mode].append({
                    "codes": codes,
                    "content": msg.get("content") or "",
                    "reasoning": reasoning_of(msg) or "",
                    "logprobs": (ch.get("logprobs") or {}).get("content"),
                    "usage": r.get("usage"),
                    "date": dt.date.today().isoformat(),
                })
        return tg, entry

    raw: Dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for tg, ent in ex.map(_query, uniq):
            raw[tg] = ent

    scored = score_peer_cloud_audit(raw)
    scored["model"] = model_slug
    scored["date"] = dt.date.today().isoformat()
    return scored, raw


def scan_endpoint_blind(ep_data: dict) -> Dict[str, object]:
    """Zero-GPU, Zero-Anchor blind worker-only cloud forensic scanner (Suites 92B & 93B).

    Detects serving-engine bugs purely from a single endpoint's own replies + `top_logprobs`
    (no local GPU, no FP16 anchor required):
      - `FROZEN_MTP_STREAK_<k>`: identical `top_logprobs` repeated across >= 3 consecutive tokens
      - `DROPPED_CHARS_<n>`: output-path tokens dropped between generation and HTTP stream
      - `OWN_GREEDY_MISMATCH_<pct>`: emitted greedy token disagrees with endpoint's own rank-0 logprob
      - `SENTINEL_MINUS_9999_MASKING`: tail logprobs masked with `-9999` sentinels
      - `OMITTED_LOGPROBS`: endpoint advertised `top_logprobs` but returned none
    """
    replies = []
    for b in ("short", "long"):
        for r in ep_data.get(b, []) or []:
            if isinstance(r, dict):
                replies.append(r)
    if not replies:
        return {"n_replies": 0, "blind_flags": [], "status": "NO_REPLIES"}

    integ = inspect_reply_integrity(replies)
    mtp = detect_stale_mtp_logprobs(replies)
    stale_frac = mtp["stale_steps"] / max(mtp["total_steps"], 1)

    n_steps = n_own_miss = n_sent = n_with_lp = 0
    for r in replies:
        lps = r.get("logprobs") or []
        if lps:
            n_with_lp += 1
        for st in lps:
            tops, has_s = clean_top_logprobs(st)
            if has_s:
                n_sent += 1
            if not tops:
                continue
            n_steps += 1
            if st.get("token") != tops[0][0]:
                n_own_miss += 1

    flags: List[str] = []
    if n_with_lp == 0 and len(replies) >= 2:
        flags.append("OMITTED_LOGPROBS")
    if mtp["max_streak"] >= 3 and stale_frac >= 0.25:
        flags.append(f"FROZEN_MTP_STREAK_{mtp['max_streak']}")
    if int(integ["dropped_chars"]) >= 20:
        flags.append(f"DROPPED_CHARS_{integ['dropped_chars']}")
    if n_steps >= 20 and (n_own_miss / n_steps) >= 0.05:
        flags.append(f"OWN_GREEDY_MISMATCH_{round(100.0 * n_own_miss / n_steps, 1)}pct")
    if n_sent >= 10:
        flags.append("SENTINEL_MINUS_9999_MASKING")

    return {
        "quant": ep_data.get("quantization") or "unknown",
        "n_replies": len(replies),
        "n_steps": n_steps,
        "stale_mtp_frac": round(stale_frac, 4),
        "stale_mtp_max_streak": mtp["max_streak"],
        "dropped_chars": int(integ["dropped_chars"]),
        "own_mismatch_frac": round(n_own_miss / max(n_steps, 1), 4),
        "sentinel_steps": n_sent,
        "blind_flags": flags,
        "status": "FLAGGED" if flags else "CLEAN",
    }


def audit_blind_cloud_batch(raw_endpoints: Dict[str, dict]) -> Dict[str, object]:
    """Run `scan_endpoint_blind()` across a dictionary of `{endpoint_tag: ep_data}` with zero GPU/anchor."""
    per_ep: Dict[str, Dict[str, object]] = {}
    flagged: List[Dict[str, object]] = []
    for tag, ep in raw_endpoints.items():
        if not isinstance(ep, dict):
            continue
        res = scan_endpoint_blind(ep)
        per_ep[tag] = res
        if res.get("blind_flags"):
            flagged.append({"endpoint": tag, "flags": res["blind_flags"]})
    return {
        "n_endpoints": len(per_ep),
        "n_flagged": len(flagged),
        "flagged": flagged,
        "endpoints": per_ep,
    }
