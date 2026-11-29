"""O(N + k log N) All-Provider KV-Cache Bleed Dragnet (`experiments/kv_bleed_dragnet.py`).

Instead of O(N^2) pairwise testing across N=25+ providers per model, this algorithm discovers
hidden shared GPU pools / resellers in O(N) calls + O(log N) binary-search pinpointing:

  1. Phase 1 (O(N) Dragnet): Generate ONE fresh 64-bit random ~2,400-token secret prompt P_0.
     Send P_0 ONCE to every endpoint e_0, e_1, ..., e_{N-1} in sequence (0.25s spacing).
     Because P_0 has never existed before, ANY endpoint e_j reporting `cached_tokens >= 500`
     on its VERY FIRST call MUST share physical GPU KV-cache memory with some earlier e_i (i < j)!
  2. Phase 2 (O(log N) Binary-Search Pinpointing): For each hit e_j, binary-search over
     the candidate prefix `{e_0, ..., e_{j-1}}` using fresh 64-bit random nonces per step:
     warm the left half, probe e_j; narrow to left or right half until the exact upstream e_i
     is isolated, then confirm with a direct 1-on-1 bidirectional fresh-nonce probe!

Runs across 3 major multi-provider OpenRouter models (~55 endpoints total) for <$0.03!

Usage:
    python experiments/kv_bleed_dragnet.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import secrets
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

MODELS = [
    "deepseek/deepseek-v4.1-flash-1017",
    "qwen/qwen3.6-35b-a3b",
    "qwen/qwen3.8-27b",
    "deepseek/deepseek-v4-pro-0813",
]


def _get_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k.strip()
    return (Path.home() / ".config" / "openrouter" / "api-key").read_text().strip()


def _list_endpoints(model: str, key: str) -> list[str]:
    url = f"https://openrouter.ai/api/v1/models/{model}/endpoints"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        eps = json.loads(r.read().decode())["data"]["endpoints"]
    # Sort so major infra providers come first (maximizing chance a reseller sees a warm hit!)
    major = ("deepinfra", "baseten", "fireworks", "together", "nebius", "coreweave", "parasail", "wafer", "alibaba", "deepseek", "google-vertex", "cloudflare", "primeintellect", "novita", "siliconflow", "near-ai", "chutes")
    tags = [e["tag"] for e in eps if e.get("tag")]
    # Deduplicate same-vendor sub-tiers only after keeping at least 1 representative, OR keep all!
    # Keeping all lets us catch BOTH cross-vendor resellers AND same-vendor tier sharing!
    def _rank(t: str) -> tuple[int, str]:
        p = t.split("/")[0]
        return (0 if p in major else 1, t)
    return sorted(tags, key=_rank)


def _make_prompt(nonce: str, n_lines: int = 65) -> str:
    rng = random.Random(nonce)
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"=== KV-DRAGNET {nonce} ==="]
    for i in range(n_lines):
        lines.append(
            f"r={i:03d} id={nonce} h={rng.getrandbits(36):09x} "
            f"n={rng.choice(words)}-{rng.randint(100,999)} v={rng.choice(words)}:{rng.randint(1000,9999)}"
        )
    return "\n".join(lines) + "\nReply OK."


def _probe(model: str, tag: str, prompt: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 2,
        "reasoning": {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=30)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        return {"ok": False, "err": r["error"].get("status"), "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    c = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {"ok": True, "pt": pt, "cached": c, "pct": round(100.0 * c / max(1, pt), 1) if pt else 0.0, "ms": ms, "cost": float(u.get("cost") or 0.0)}


def _pinpoint(model: str, hit_tag: str, earlier_tags: list[str], cost_box: list[float]) -> dict:
    """Binary search over `earlier_tags` to find the exact upstream sharing KV memory with `hit_tag`."""
    # Prefer testing different-vendor candidates first if we're hunting cross-provider resellers,
    # or binary search the full earlier list.
    lo, hi = 0, len(earlier_tags) - 1
    steps = []
    while lo < hi:
        mid = (lo + hi) // 2
        left = earlier_tags[lo : mid + 1]
        p = _make_prompt(secrets.token_hex(8), 55)
        for t in left:
            r = _probe(model, t, p)
            cost_box[0] += r["cost"]
        time.sleep(0.3)
        rh = _probe(model, hit_tag, p)
        cost_box[0] += rh["cost"]
        hit_left = bool(rh.get("ok") and rh["cached"] >= 500)
        steps.append({"left_count": len(left), "left_sample": left[:3], "hit_cached": rh.get("cached"), "went": "left" if hit_left else "right"})
        if hit_left:
            hi = mid
        else:
            lo = mid + 1

    suspect = earlier_tags[lo]
    # Direct 1-on-1 fresh-nonce confirmation (both directions!)
    p1 = _make_prompt(secrets.token_hex(8), 58)
    ra = _probe(model, suspect, p1); cost_box[0] += ra["cost"]
    time.sleep(0.35)
    rb = _probe(model, hit_tag, p1); cost_box[0] += rb["cost"]
    confirmed_fwd = bool(ra.get("ok") and rb.get("ok") and rb["cached"] >= 500 and ra["cached"] < 256)

    p2 = _make_prompt(secrets.token_hex(8), 58)
    rb2 = _probe(model, hit_tag, p2); cost_box[0] += rb2["cost"]
    time.sleep(0.35)
    ra2 = _probe(model, suspect, p2); cost_box[0] += ra2["cost"]
    confirmed_rev = bool(rb2.get("ok") and ra2.get("ok") and ra2["cached"] >= 500 and rb2["cached"] < 256)

    return {
        "hit_tag": hit_tag,
        "suspect_upstream": suspect,
        "same_vendor": hit_tag.split("/")[0] == suspect.split("/")[0],
        "binary_search_steps": steps,
        "confirm_fwd": {"a1": ra, "b_cross": rb, "confirmed": confirmed_fwd},
        "confirm_rev": {"b1": rb2, "a_cross": ra2, "confirmed": confirmed_rev},
    }


def main() -> None:
    key = _get_key()
    u0 = openrouter.usage_usd()
    cost_box = [0.0]
    report = {}

    for model in MODELS:
        tags = _list_endpoints(model, key)
        # Cap at 36 endpoints per model if huge, keeping all distinct vendors + venice/etc.
        print(f"\n==================== O(N) DRAGNET: {model} ({len(tags)} endpoints) ====================")
        prompt = _make_prompt(secrets.token_hex(8), 62)
        seen_ok: list[str] = []
        sweep = []
        hits = []
        for idx, tag in enumerate(tags):
            r = _probe(model, tag, prompt)
            cost_box[0] += r["cost"]
            sweep.append({"idx": idx, "tag": tag, **r})
            if not r["ok"]:
                print(f"  [{idx+1:2d}/{len(tags):2d}] {tag:28s} ERR({r.get('err')})")
                continue
            is_hit = r["cached"] >= 500 and len(seen_ok) > 0
            flag = " <<< SHARED KV POOL HIT!!" if is_hit else ""
            print(f"  [{idx+1:2d}/{len(tags):2d}] {tag:28s} cached={r['cached']:4d}/{r['pt']} ({r['pct']:5.1f}%) {r['ms']:6.1f}ms{flag}")
            if is_hit:
                hits.append((tag, list(seen_ok), r))
            seen_ok.append(tag)
            time.sleep(0.15)

        pinpoints = []
        if hits:
            print(f"\n  --- Pinpointing {len(hits)} dragnet hit(s) on {model} via O(log N) binary search ---")
            for hit_tag, earlier, _ in hits:
                # Skip trivial same-vendor /us or /flex if same vendor already in `earlier`? NO, pinpoint all cross-vendor + interesting ones!
                same_vendor_earlier = [t for t in earlier if t.split("/")[0] == hit_tag.split("/")[0]]
                if same_vendor_earlier:
                    # Quick 1-on-1 check against same-vendor first (saves binary search calls!)
                    cand = same_vendor_earlier[0]
                    p_sv = _make_prompt(secrets.token_hex(8), 55)
                    r1 = _probe(model, cand, p_sv); cost_box[0] += r1["cost"]
                    time.sleep(0.3)
                    r2 = _probe(model, hit_tag, p_sv); cost_box[0] += r2["cost"]
                    if r1.get("ok") and r2.get("ok") and r2["cached"] >= 500 and r1["cached"] < 256:
                        print(f"    [SAME-VENDOR] {cand} <-> {hit_tag}: CONFIRMED ({r2['cached']}/{r2['pt']}, {r2['pct']}%)")
                        pinpoints.append({"hit_tag": hit_tag, "suspect_upstream": cand, "same_vendor": True, "confirm_fwd": {"a1": r1, "b_cross": r2, "confirmed": True}})
                        continue
                res = _pinpoint(model, hit_tag, earlier, cost_box)
                pinpoints.append(res)
                kind = "SAME-VENDOR" if res["same_vendor"] else "CROSS-PROVIDER RESELLER!"
                print(
                    f"    [{kind}] {res['suspect_upstream']} <-> {hit_tag} | "
                    f"fwd={res['confirm_fwd']['confirmed']}({res['confirm_fwd']['b_cross'].get('cached')}) "
                    f"rev={res['confirm_rev']['confirmed']}({res['confirm_rev']['a_cross'].get('cached')})"
                )

        report[model] = {"n_endpoints": len(tags), "sweep": sweep, "hits_count": len(hits), "pinpoints": pinpoints}

    u1 = openrouter.usage_usd()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reported_cost_usd": round(cost_box[0], 5),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "models": report,
    }
    out_path = Path(__file__).resolve().parent / "results" / "kv_bleed_dragnet.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path.name} (cost=${cost_box[0]:.4f}, OR delta=${(u1-u0) if (u0 and u1) else 0:.4f})")


if __name__ == "__main__":
    main()
