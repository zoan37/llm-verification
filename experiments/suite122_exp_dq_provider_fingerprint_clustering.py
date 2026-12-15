#!/usr/bin/env python3
"""
Suite 122 — Exp DQ: Live OpenRouter Backend Fingerprint Clustering (31x31 Wave 1 & 32x32 Wave 4)
& Zero-GPU Peer-Consensus Screening (Flywheel #12).

Pure offline analysis over ALREADY-COLLECTED matched Wave 1 (26 live endpoints + 3 1017 controls +
controlled self:b200_1214 & self:h200_1214 silicon anchors), Wave 2 (9 endpoints × 24 unseen short
prompts), Wave 4 (32 live endpoints, non-thinking), and Wave 5 (12 key routes) replies & top-K
logprobs. Zero paid API calls and zero GPU time needed.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _common_prefix_len(a: List[Any], b: List[Any]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _char_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _word_jaccard(a: str, b: str) -> float:
    sa = set(a.split())
    sb = set(b.split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _to_lp_dict(step: Any) -> Dict[str, float]:
    if isinstance(step, dict):
        return {str(k): float(v) for k, v in step.items() if isinstance(v, (int, float)) and math.isfinite(v) and v > -100.0}
    if isinstance(step, (list, tuple)):
        out: Dict[str, float] = {}
        for item in step:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], (int, float)) and math.isfinite(item[1]) and item[1] > -100.0:
                out[str(item[0])] = float(item[1])
        return out
    return {}


def _pairwise_lp_l1(top_a: List[Any], top_b: List[Any]) -> Optional[float]:
    if not top_a or not top_b:
        return None
    n = min(len(top_a), len(top_b))
    diffs: List[float] = []
    # Skip step 0 (Relace BOS=0 bug) and compare steps where prefixes match
    for t in range(1, n):
        da, db = _to_lp_dict(top_a[t]), _to_lp_dict(top_b[t])
        if not da or not db:
            continue
        shared = set(da.keys()) & set(db.keys())
        if len(shared) < 2:
            continue
        for k in shared:
            diffs.append(abs(da[k] - db[k]))
    if not diffs:
        return None
    return sum(diffs) / float(len(diffs))


def _connected_clusters(tags: List[str], sim_mat: Dict[Tuple[str, str], float], thresh: float) -> List[List[str]]:
    parent = {t: t for t in tags}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, a in enumerate(tags):
        for b in tags[i + 1 :]:
            if sim_mat.get((a, b), 0.0) >= thresh:
                union(a, b)

    groups: Dict[str, List[str]] = defaultdict(list)
    for t in tags:
        groups[find(t)].append(t)
    return sorted([sorted(v) for v in groups.values() if len(v) >= 2], key=lambda g: (-len(g), g[0]))


def analyze_wave1(suite_dir: Path) -> Dict[str, Any]:
    w1_path = suite_dir / "wave1_scoring_manifest.json"
    b200_path = suite_dir / "scored/b200_1214_self_baselines_manifest.json"
    h200_path = suite_dir / "scored/h200_1214_self_baselines_manifest.json"

    by_ep: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    w1 = json.loads(w1_path.read_text(encoding="utf-8"))
    for it in w1["scoring_items"]:
        if it.get("block") not in ("A_short_t0", "B_lp_t0"):
            continue
        tag = it["tag"]
        if it.get("is_control_1017"):
            tag = f"1017:{tag}" if not tag.startswith("1017:") else tag
        pid = f"{it['block']}__{it['prompt_id']}"
        by_ep[tag][pid] = it

    for label, p in (("self:b200_1214", b200_path), ("self:h200_1214", h200_path)):
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for it in d["scoring_items"]:
            # Use Track 1 / non-retok self items on A_short_t0 & B_lp_t0
            if it.get("tag") not in (label, f"{label}_track1") and "retok" in str(it.get("tag", "")):
                continue
            if "1017" in str(it.get("tag", "")) and "1214" in label:
                continue
            if it.get("block") not in ("A_short_t0", "B_lp_t0"):
                continue
            pid = f"{it['block']}__{it['prompt_id']}"
            by_ep[label][pid] = it

    tags = sorted(by_ep.keys())
    pair_stats: Dict[Tuple[str, str], Dict[str, Any]] = {}
    prefix_sim: Dict[Tuple[str, str], float] = {}

    for i, a in enumerate(tags):
        for b in tags[i + 1 :]:
            shared_pids = sorted(set(by_ep[a].keys()) & set(by_ep[b].keys()))
            if not shared_pids:
                continue
            pfx_lens: List[int] = []
            exact_full = 0
            tok_agrees: List[float] = []
            lp_l1s: List[float] = []
            for pid in shared_pids:
                ia, ib = by_ep[a][pid], by_ep[b][pid]
                ta = ia.get("reply_token_ids") or []
                tb = ib.get("reply_token_ids") or []
                if not ta or not tb:
                    continue
                pl = _common_prefix_len(ta, tb)
                pfx_lens.append(pl)
                if ta == tb:
                    exact_full += 1
                m = min(len(ta), len(tb))
                tok_agrees.append(sum(1 for x, y in zip(ta[:m], tb[:m]) if x == y) / float(m))
                if pl >= 4 and ia.get("provider_top_k") and ib.get("provider_top_k"):
                    l1 = _pairwise_lp_l1(ia["provider_top_k"][:pl], ib["provider_top_k"][:pl])
                    if l1 is not None:
                        lp_l1s.append(l1)
            if not pfx_lens:
                continue
            mean_pfx = sum(pfx_lens) / float(len(pfx_lens))
            exact_rate = exact_full / float(len(pfx_lens))
            mean_tok = sum(tok_agrees) / float(len(tok_agrees))
            mean_l1 = (sum(lp_l1s) / float(len(lp_l1s))) if lp_l1s else None
            st = {
                "n_shared": len(pfx_lens),
                "mean_prefix_tokens": round(mean_pfx, 2),
                "exact_reply_rate": round(exact_rate, 4),
                "mean_pos_token_agree": round(mean_tok, 4),
                "mean_prefix_lp_l1": round(mean_l1, 5) if mean_l1 is not None else None,
                "n_lp_prompts": len(lp_l1s),
            }
            pair_stats[(a, b)] = st
            pair_stats[(b, a)] = st
            prefix_sim[(a, b)] = mean_pfx
            prefix_sim[(b, a)] = mean_pfx

    # Top nearest neighbors & closest clone pairs
    top_pairs = sorted(
        [(a, b, pair_stats[(a, b)]) for i, a in enumerate(tags) for b in tags[i + 1 :] if (a, b) in pair_stats],
        key=lambda x: (-x[2]["exact_reply_rate"], -x[2]["mean_prefix_tokens"]),
    )[:30]

    # Silicon affinity (SM100 B200 vs SM90 H200) per live 1214 endpoint
    silicon_affinity: Dict[str, Any] = {}
    for t in tags:
        if t.startswith("self:") or t.startswith("1017:"):
            continue
        sb = pair_stats.get((t, "self:b200_1214"))
        sh = pair_stats.get((t, "self:h200_1214"))
        if not sb and not sh:
            continue
        bp = sb["mean_prefix_tokens"] if sb else None
        hp = sh["mean_prefix_tokens"] if sh else None
        be = sb["exact_reply_rate"] if sb else None
        he = sh["exact_reply_rate"] if sh else None
        bl1 = sb["mean_prefix_lp_l1"] if sb else None
        hl1 = sh["mean_prefix_lp_l1"] if sh else None
        nearest = None
        if bp is not None and hp is not None:
            if bp - hp >= 5.0:
                nearest = "closer_to_B200_SM100"
            elif hp - bp >= 5.0:
                nearest = "closer_to_H200_SM90"
            else:
                nearest = "balanced_SM100_SM90"
        # Also find closest live peer & mean peer prefix agreement (isolation metric!)
        peers = [(o, pair_stats[(t, o)]) for o in tags if o != t and not o.startswith("self:") and not o.startswith("1017:") and (t, o) in pair_stats]
        peers.sort(key=lambda x: (-x[1]["exact_reply_rate"], -x[1]["mean_prefix_tokens"]))
        top_peer = {"peer": peers[0][0], **peers[0][1]} if peers else None
        mean_peer_pfx = round(sum(p[1]["mean_prefix_tokens"] for p in peers) / float(len(peers)), 2) if peers else None
        lp_peers = [(o, pair_stats[(t, o)]) for o in tags if o != t and not o.startswith("1017:") and (t, o) in pair_stats and pair_stats[(t, o)].get("mean_prefix_lp_l1") is not None]
        lp_peers.sort(key=lambda x: x[1]["mean_prefix_lp_l1"])
        top_lp_peer = {"peer": lp_peers[0][0], "lp_l1": lp_peers[0][1]["mean_prefix_lp_l1"], "n_shared": lp_peers[0][1]["n_shared"]} if lp_peers else None
        silicon_affinity[t] = {
            "b200_prefix_tok": bp,
            "b200_exact_rate": be,
            "b200_lp_l1": bl1,
            "h200_prefix_tok": hp,
            "h200_exact_rate": he,
            "h200_lp_l1": hl1,
            "silicon_affinity": nearest,
            "mean_peer_prefix_tok": mean_peer_pfx,
            "closest_live_peer": top_peer,
            "closest_lp_l1_peer": top_lp_peer,
        }

    # Top closest logprob-L1 pairs (exact numerical stack twins!)
    lp_pairs = sorted(
        [(a, b, pair_stats[(a, b)]) for i, a in enumerate(tags) for b in tags[i + 1 :] if (a, b) in pair_stats and pair_stats[(a, b)].get("mean_prefix_lp_l1") is not None],
        key=lambda x: x[2]["mean_prefix_lp_l1"],
    )[:25]

    # Clusters by mean prefix agreement >= 45 tokens & exact >= 40%
    clusters_80 = _connected_clusters(tags, prefix_sim, 80.0)
    clusters_45 = _connected_clusters(tags, prefix_sim, 45.0)
    exact_sim = {(a, b): st["exact_reply_rate"] for (a, b), st in pair_stats.items()}
    clusters_exact40 = _connected_clusters(tags, exact_sim, 0.40)

    return {
        "n_entities": len(tags),
        "tags": tags,
        "b200_vs_h200_self_pair": pair_stats.get(("self:b200_1214", "self:h200_1214")),
        "top_clone_pairs": [{"a": a, "b": b, **st} for a, b, st in top_pairs],
        "top_lp_l1_twins": [{"a": a, "b": b, **st} for a, b, st in lp_pairs],
        "clusters_exact_40pct": clusters_exact40,
        "clusters_prefix_80tok": clusters_80,
        "clusters_prefix_45tok": clusters_45,
        "per_endpoint_affinity": silicon_affinity,
    }


def analyze_wave4(suite_dir: Path, wave4_dir: Optional[Path] = None) -> Dict[str, Any]:
    p = (wave4_dir / "exp_cw_wave4_live_raw.json") if wave4_dir else (suite_dir / "scored/exp_cw_wave4_live_raw.json")
    d = json.loads(p.read_text(encoding="utf-8"))
    by_ep: Dict[str, Dict[str, str]] = defaultdict(dict)
    for rec in d["records"]:
        if not rec.get("ok") or rec.get("thinking"):
            continue
        txt = (rec.get("text") or "").strip()
        if not txt:
            continue
        by_ep[rec["route"]][rec["prompt_id"]] = txt

    tags = sorted(by_ep.keys())
    pair_stats: Dict[Tuple[str, str], Dict[str, Any]] = {}
    exact_sim: Dict[Tuple[str, str], float] = {}
    pfx_sim: Dict[Tuple[str, str], float] = {}

    for i, a in enumerate(tags):
        for b in tags[i + 1 :]:
            shared = sorted(set(by_ep[a].keys()) & set(by_ep[b].keys()))
            if len(shared) < 6:
                continue
            exact = 0
            pfxs: List[int] = []
            jacs: List[float] = []
            for pid in shared:
                ta, tb = by_ep[a][pid], by_ep[b][pid]
                if ta == tb:
                    exact += 1
                pfxs.append(_char_prefix_len(ta, tb))
                jacs.append(_word_jaccard(ta, tb))
            st = {
                "n_shared": len(shared),
                "exact_reply_rate": round(exact / float(len(shared)), 4),
                "mean_char_prefix": round(sum(pfxs) / float(len(pfxs)), 1),
                "mean_word_jaccard": round(sum(jacs) / float(len(jacs)), 4),
            }
            pair_stats[(a, b)] = st
            pair_stats[(b, a)] = st
            exact_sim[(a, b)] = st["exact_reply_rate"]
            exact_sim[(b, a)] = st["exact_reply_rate"]
            pfx_sim[(a, b)] = st["mean_char_prefix"]
            pfx_sim[(b, a)] = st["mean_char_prefix"]

    top_pairs = sorted(
        [(a, b, pair_stats[(a, b)]) for i, a in enumerate(tags) for b in tags[i + 1 :] if (a, b) in pair_stats],
        key=lambda x: (-x[2]["exact_reply_rate"], -x[2]["mean_char_prefix"]),
    )[:30]

    nearest_per_ep: Dict[str, Any] = {}
    for t in tags:
        peers = [(o, pair_stats[(t, o)]) for o in tags if o != t and (t, o) in pair_stats]
        peers.sort(key=lambda x: (-x[1]["exact_reply_rate"], -x[1]["mean_char_prefix"]))
        nearest_per_ep[t] = [{"peer": o, **st} for o, st in peers[:3]]

    return {
        "n_routes": len(tags),
        "routes": tags,
        "top_clone_pairs": [{"a": a, "b": b, **st} for a, b, st in top_pairs],
        "clusters_exact_50pct": _connected_clusters(tags, exact_sim, 0.50),
        "clusters_exact_25pct": _connected_clusters(tags, exact_sim, 0.25),
        "clusters_char_prefix_300": _connected_clusters(tags, pfx_sim, 300.0),
        "nearest_peers_top3": nearest_per_ep,
    }


def analyze_flywheel12_multiwave(suite_dir: Path, wave4_dir: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run shipped `llmverify.forensics.detect_peer_consensus_outliers()` on Wave 1 (26 routes)
    and replicate across Waves 2, 4, and 5 so multi-wave sensitivity and limits are directly auditable."""
    import dataclasses
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from llmverify.forensics import detect_peer_consensus_outliers

    w4_base = wave4_dir or (suite_dir / "scored")

    # Wave 1: 26 live routes × 12 prompts (token IDs, excludes 1017 controls and local self anchors)
    w1_path = suite_dir / "wave1_scoring_manifest.json"
    w1 = json.loads(w1_path.read_text(encoding="utf-8"))
    r1: Dict[str, Dict[str, List[int]]] = defaultdict(dict)
    for it in w1["scoring_items"]:
        if it.get("block") in ("A_short_t0", "B_lp_t0") and not it.get("is_control_1017"):
            r1[it["tag"]][f"{it['block']}__{it['prompt_id']}"] = it.get("reply_token_ids") or []
    res1 = dataclasses.asdict(detect_peer_consensus_outliers(dict(r1)))

    def _compact(res: Dict[str, Any], label: str, n_prompts: int, unit: str) -> Dict[str, Any]:
        top = sorted(
            ((ep, v["twin_excluded_mean_prefix"], v["robust_isolation_z"], v["isolated"]) for ep, v in (res.get("per_endpoint") or {}).items()),
            key=lambda x: -x[2],
        )[:5]
        return {
            "wave": label,
            "n_scored_routes": res.get("n_endpoints", 0),
            "n_prompts": n_prompts,
            "unit": unit,
            "status": res.get("status"),
            "median_peer_prefix": res.get("median_peer_prefix"),
            "mad_peer_prefix": res.get("mad_peer_prefix"),
            "isolated_endpoints": res.get("isolated_endpoints") or [],
            "unscored_endpoints": res.get("unscored_endpoints") or [],
            "twin_pairs": res.get("twin_pairs") or [],
            "top5_by_z": [{"endpoint": ep, "mean_pfx": pfx, "z": z, "isolated": iso} for ep, pfx, z, iso in top],
        }

    multiwave: Dict[str, Any] = {
        "wave1_26ep_12p_tokens": _compact(res1, "Wave 1 (26 routes, 12 prompts)", 12, "token_ids"),
    }

    # Wave 2: 9 routes × 24 unseen short prompts (token IDs)
    w2_path = suite_dir / "wave2_scoring_manifest.json"
    if w2_path.exists():
        w2 = json.loads(w2_path.read_text(encoding="utf-8"))
        r2: Dict[str, Dict[str, List[int]]] = defaultdict(dict)
        for it in w2["scoring_items"]:
            if it.get("block") == "W2_A_short_t0":
                r2[it["tag"]][it["prompt_id"]] = it.get("reply_token_ids") or []
        res2 = dataclasses.asdict(detect_peer_consensus_outliers(dict(r2)))
        multiwave["wave2_9ep_24p_tokens"] = _compact(res2, "Wave 2 (9 routes, 24 unseen prompts)", 24, "token_ids")

    # Wave 4: 32 live routes × 8 non-thinking prompts (whitespace words)
    w4_path = w4_base / "exp_cw_wave4_live_raw.json"
    if w4_path.exists():
        w4 = json.loads(w4_path.read_text(encoding="utf-8"))
        r4: Dict[str, Dict[str, str]] = defaultdict(dict)
        for rec in w4["records"]:
            if rec.get("ok") and not rec.get("thinking") and (rec.get("text") or "").strip():
                r4[rec["route"]][rec["prompt_id"]] = rec["text"].strip()
        res4 = dataclasses.asdict(detect_peer_consensus_outliers(dict(r4)))
        multiwave["wave4_32ep_8p_words"] = _compact(res4, "Wave 4 (32 routes, 8 non-thinking prompts)", 8, "words")

    # Wave 5: 12 key routes × 8 non-thinking prompts (whitespace words)
    w5_path = w4_base / "wave5_live_raw.json"
    if w5_path.exists():
        w5 = json.loads(w5_path.read_text(encoding="utf-8"))
        r5: Dict[str, Dict[str, str]] = defaultdict(dict)
        for rec in w5["records"]:
            if rec.get("ok") and (rec.get("content") or "").strip():
                r5[rec["route"]][rec["prompt_id"]] = rec["content"].strip()
        res5 = dataclasses.asdict(detect_peer_consensus_outliers(dict(r5)))
        multiwave["wave5_12ep_8p_words"] = _compact(res5, "Wave 5 (12 routes, 8 non-thinking prompts)", 8, "words")

    return res1, multiwave


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-dir", type=Path, default=Path.home() / "suite102")
    ap.add_argument("--wave4-dir", type=Path, default=None, help="Optional dir containing exp_cw_wave4_live_raw.json & wave5_live_raw.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    w4_dir = args.wave4_dir or (args.suite_dir / "scored")
    w1_res = analyze_wave1(args.suite_dir)
    w4_res = analyze_wave4(args.suite_dir, wave4_dir=w4_dir)
    fw12_w1, fw12_multi = analyze_flywheel12_multiwave(args.suite_dir, wave4_dir=w4_dir)

    out = {
        "experiment": "suite122_exp_dq_provider_fingerprint_clustering",
        "wave1_31x31_token_and_silicon_clustering": w1_res,
        "wave4_32x32_nothink_clustering": w4_res,
        "flywheel12_zero_gpu_peer_consensus": fw12_w1,
        "flywheel12_multiwave_replication": fw12_multi,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    print("\n=== Flywheel #12 Multi-Wave Replication ===")
    for k, v in fw12_multi.items():
        print(f"  {v['wave']}: status={v['status']} n={v['n_scored_routes']} iso={v['isolated_endpoints']} unscored={v['unscored_endpoints']}")


if __name__ == "__main__":
    main()
