#!/usr/bin/env python3
"""Suite 102 Pre-Audit & Referee Manifest Builder ($0 GPU).

Runs immediately on `mbp` after Wave 1 collection to:
1. Verify exact `encoding.py` prompt token IDs & compare `usage.prompt_tokens` per endpoint.
2. Audit Track 1 logprob integrity:
   - ByteLevel `bytes -> token_id` exact reconstruction (handles 1,106 decoded-string collisions!)
   - Trailing EOS (`token == ""` and `bytes == []`) -> ID 1
   - Content byte round-trip check (`b"".join(bytes) == content.encode("utf-8")`)
   - Degenerate / corrupted logprob check (e.g., Relace `T=1.0` all-zero BOS bug!)
   - `usage.completion_tokens` vs `len(logprobs)` mismatch & hidden reasoning leak check
   - `top_logprobs` depth (e.g., Fireworks cap = 5 vs 20)
   - Post-temperature logprob detection at `T=0` (e.g., DeepSeek 1P `-1897/-9999`)
3. Run referee-free forensics:
   - Provider self-PIT (`T=1.0` vs `T=0.5`, lower-tail + upper-tail)
   - `10k` needle recall (`4/4` T=0, `4/4` T=1.0)
   - Block D reasoning effort compliance (`low` vs `high`) & parallel tool-call schema check
   - Pairwise greedy-text agreement matrix across all 18 endpoints + 3 `1017` controls
4. Build the clean, exact integer-token-ID referee scoring manifest (`scoring_manifest.json`)
   for BOTH Track 1 (byte-exact token IDs) and Track 2 (retokenized text + empirical Track 1
   retokenization distortion audit!).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tokenizers import Tokenizer


def build_byte_to_id(tokenizer_json_path: Path) -> Tuple[Dict[bytes, int], Dict[int, bytes], Dict[str, int]]:
    raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): bytes([b]) for b, c in zip(bs, cs)}

    b2id: Dict[bytes, int] = {}
    id2b: Dict[int, bytes] = {}
    for tok_s, tid in raw["model"]["vocab"].items():
        raw_b = b"".join(u2b[ch] for ch in tok_s if ch in u2b)
        if len(raw_b) == len(tok_s):
            b2id[raw_b] = int(tid)
            id2b[int(tid)] = raw_b

    added_str_to_id: Dict[str, int] = {}
    for item in raw.get("added_tokens") or []:
        added_str_to_id[item["content"]] = int(item["id"])
    return b2id, id2b, added_str_to_id


def parse_track1_logprobs(
    lp_content: List[Dict[str, Any]],
    content_text: str,
    b2id: Dict[bytes, int],
    added_str_to_id: Dict[str, int],
) -> Dict[str, Any]:
    """Reconstruct exact token IDs and top-K maps from OpenAI/OpenRouter logprobs."""
    tok_ids: List[int] = []
    chosen_lps: List[float] = []
    top_k_maps: List[List[Tuple[int, float]]] = []
    rebuilt_bytes = bytearray()

    n_unmapped = 0
    n_degenerate_bos0 = 0
    n_eos = 0
    n_top_unmapped = 0
    tlp_depths: List[int] = []
    min_alt_lp_gap = []

    for i, step in enumerate(lp_content):
        tok_s = step.get("token", "")
        b_arr = step.get("bytes")
        lp = step.get("logprob")
        tlp_list = step.get("top_logprobs") or []
        tlp_depths.append(len(tlp_list))

        # Check Relace-style degenerate all-zero BOS top_logprobs
        if tlp_list and all(
            (x.get("token") == "<｜begin▁of▁sentence｜>" and float(x.get("logprob", -1.0)) == 0.0)
            for x in tlp_list
        ):
            n_degenerate_bos0 += 1

        tid: Optional[int] = None
        if (b_arr == [] and tok_s == "") or tok_s == "<｜end▁of▁sentence｜>":
            tid = 1  # EOS (<｜end▁of▁sentence｜>)
            n_eos += 1
        elif tok_s in added_str_to_id and (not b_arr):
            tid = added_str_to_id[tok_s]
        elif b_arr is not None:
            raw_b = bytes(b_arr)
            if raw_b == "<｜end▁of▁sentence｜>".encode("utf-8"):
                tid = 1
                n_eos += 1
            else:
                tid = b2id.get(raw_b)
                rebuilt_bytes.extend(raw_b)
        elif tok_s in added_str_to_id:
            tid = added_str_to_id[tok_s]

        if tid is None or lp is None or not math.isfinite(float(lp)):
            n_unmapped += 1
            continue

        tok_ids.append(tid)
        chosen_lps.append(float(lp))

        step_top: List[Tuple[int, float]] = []
        for alt in tlp_list:
            at = alt.get("token", "")
            ab = alt.get("bytes")
            alp = alt.get("logprob")
            if alp is None or not math.isfinite(float(alp)):
                continue
            atid: Optional[int] = None
            if ab == [] and at == "":
                atid = 1
            elif at in added_str_to_id and not ab:
                atid = added_str_to_id[at]
            elif ab is not None:
                atid = b2id.get(bytes(ab))
            elif at in added_str_to_id:
                atid = added_str_to_id[at]
            if atid is None:
                n_top_unmapped += 1
            else:
                step_top.append((atid, float(alp)))
        top_k_maps.append(step_top)
        if len(step_top) >= 2:
            s_lps = sorted((v for _, v in step_top), reverse=True)
            min_alt_lp_gap.append(s_lps[0] - s_lps[1])

    content_bytes = content_text.encode("utf-8")
    byte_exact_match = bytes(rebuilt_bytes) == content_bytes

    # Self-PIT on eligible tokens (2nd-ranked prob >= 0.10)
    self_pits: List[float] = []
    for tid, clp, step_top in zip(tok_ids, chosen_lps, top_k_maps):
        if len(step_top) < 2:
            continue
        # Deduplicate by tid keeping max lp
        dedup: Dict[int, float] = {}
        for k_id, k_lp in step_top:
            if k_id not in dedup or k_lp > dedup[k_id]:
                dedup[k_id] = k_lp
        ordered = sorted(dedup.items(), key=lambda x: (-x[1], x[0]))
        probs = [math.exp(min(0.0, v)) for _, v in ordered]
        if len(probs) < 2 or probs[1] < 0.10:
            continue
        # Compute midpoint PIT in top-K head
        cdf_lo = 0.0
        found = False
        for (k_id, _), pr in zip(ordered, probs):
            if k_id == tid:
                self_pits.append(min(1.0, cdf_lo + 0.5 * pr))
                found = True
                break
            cdf_lo += pr
        if not found:
            head_mass = min(1.0, sum(probs))
            self_pits.append(0.5 * (head_mass + 1.0))

    return {
        "n_steps": len(lp_content),
        "n_mapped": len(tok_ids),
        "n_unmapped": n_unmapped,
        "n_eos": n_eos,
        "n_degenerate_bos0": n_degenerate_bos0,
        "n_top_unmapped": n_top_unmapped,
        "byte_exact_match": byte_exact_match,
        "tlp_min": min(tlp_depths) if tlp_depths else 0,
        "tlp_max": max(tlp_depths) if tlp_depths else 0,
        "median_top1_top2_gap": statistics.median(min_alt_lp_gap) if min_alt_lp_gap else None,
        "post_temp_scaled_t0": bool(min_alt_lp_gap and statistics.median(min_alt_lp_gap) > 50.0),
        "tok_ids": tok_ids,
        "chosen_lps": chosen_lps,
        "top_k_maps": top_k_maps,
        "self_pits": self_pits,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Wave 1 raw JSONL")
    ap.add_argument("--meta", required=True, help="Wave 1 meta JSON")
    ap.add_argument("--tok-dir", required=True, help="Dir containing tokenizer.json & encoding/encoding.py")
    ap.add_argument("--report-out", required=True, help="Pre-audit report JSON")
    ap.add_argument("--manifest-out", required=True, help="Referee scoring manifest JSON")
    args = ap.parse_args()

    tok_dir = Path(args.tok_dir)
    sys.path.insert(0, str(tok_dir / "encoding"))
    import encoding as enc

    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    b2id, _id2b, added_str_to_id = build_byte_to_id(tok_dir / "tokenizer.json")

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    prompt_catalog: Dict[str, str] = meta["prompt_catalog"]

    # Pre-encode every prompt in catalog with authoritative encoding.py
    prompt_ids_map: Dict[str, List[int]] = {}
    for pid, txt in prompt_catalog.items():
        rendered = str(enc.encode_messages([{"role": "user", "content": txt}], thinking_mode="chat"))
        prompt_ids_map[pid] = tok.encode(rendered, add_special_tokens=False).ids

    print(f"Encoded {len(prompt_ids_map)} catalog prompts:")
    c_lens = [len(prompt_ids_map[k]) for k in prompt_ids_map if k.startswith("c0") or k.startswith("w2c0")]
    if c_lens:
        print(f"  Long-context prompt token lengths: min={min(c_lens)} max={max(c_lens)}")

    # Deduplicate raw records by key (keep latest)
    records_by_key: Dict[str, Dict[str, Any]] = {}
    for line in Path(args.raw).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        records_by_key[r["key"]] = r

    # Organize by endpoint label (1214:<tag> or 1017:<tag>)
    ep_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records_by_key.values():
        prefix = "1017" if r["is_control_1017"] else "1214"
        ep_groups[f"{prefix}:{r['tag']}"].append(r)

    summary_by_ep: Dict[str, Any] = {}
    scoring_items: List[Dict[str, Any]] = []
    retok_exact_stats = Counter()
    retok_pos_diffs: List[float] = []

    # Collect greedy texts for pairwise agreement
    greedy_texts: Dict[str, Dict[str, str]] = defaultdict(dict)

    for ep_key in sorted(ep_groups.keys()):
        recs = ep_groups[ep_key]
        ep_stat: Dict[str, Any] = {
            "total_calls": len(recs),
            "http_200": 0,
            "http_err": 0,
            "errors": [],
            "providers_seen": Counter(),
            "ptok_deltas": Counter(),
            "reasoning_leaks": 0,
            "ctok_vs_lp_mismatches": 0,
            "byte_exact_ok": 0,
            "byte_exact_fail": 0,
            "degenerate_bos0_replies": 0,
            "post_temp_t0_replies": 0,
            "tlp_min": 999,
            "tlp_max": 0,
            "self_pit_t1": [],
            "self_pit_t05": [],
            "needle_t0": [0, 0],
            "needle_t1": [0, 0],
            "reason_low_tok": None,
            "reason_high_tok": None,
            "reason_low_ans_23": None,
            "reason_high_ans_23": None,
            "parallel_tool_calls": None,
            "t0_repeat_exact": 0,
            "t0_repeat_total": 0,
            "morph_effort_none_status": None,
            "morph_effort_none_err": None,
            "track1_scorable": 0,
            "track2_scorable": 0,
            "quarantined": 0,
            "latencies_s": [],
        }

        a00_texts: Dict[int, str] = {}

        for r in recs:
            blk = r["block"]
            if blk == "E_diag_effort_none":
                ep_stat["morph_effort_none_status"] = r["http_status"]
                ep_stat["morph_effort_none_err"] = (r.get("error_text") or "")[:240]
                continue

            if r["http_status"] != 200 or not r.get("response"):
                ep_stat["http_err"] += 1
                ep_stat["errors"].append({"block": blk, "pid": r["prompt_id"], "status": r["http_status"], "err": (r.get("error_text") or r.get("error") or "")[:160]})
                continue

            ep_stat["http_200"] += 1
            ep_stat["latencies_s"].append(r["latency_s"])
            resp = r["response"]
            ep_stat["providers_seen"][str(resp.get("provider"))] += 1
            c0 = (resp.get("choices") or [{}])[0]
            msg = c0.get("message") or {}
            usage = resp.get("usage") or {}
            content = msg.get("content") or ""
            rsn_txt = msg.get("reasoning") or msg.get("reasoning_content") or ""
            rsn_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)

            # Behavioral block D
            if blk == "D_reason_low":
                ep_stat["reason_low_tok"] = rsn_tok or usage.get("completion_tokens")
                ep_stat["reason_low_ans_23"] = ("23" in content)
                continue
            if blk == "D_reason_high":
                ep_stat["reason_high_tok"] = rsn_tok or usage.get("completion_tokens")
                ep_stat["reason_high_ans_23"] = ("23" in content)
                continue
            if blk == "D_tools_parallel":
                tcs = msg.get("tool_calls") or []
                names = [((tc.get("function") or {}).get("name")) for tc in tcs]
                ep_stat["parallel_tool_calls"] = {"count": len(tcs), "names": names}
                continue

            # Teacher-forcing candidate blocks: A, A_repeat, B, B2, C_t0, C_t1
            pid = r["prompt_id"]
            exp_pids = prompt_ids_map[pid]
            ptok = usage.get("prompt_tokens")
            if ptok is not None:
                ep_stat["ptok_deltas"][int(ptok) - len(exp_pids)] += 1

            if rsn_tok > 0 or len(rsn_txt) > 0:
                ep_stat["reasoning_leaks"] += 1

            if blk == "A_short_t0":
                greedy_texts[ep_key][pid] = content
                if pid == "a00_hashtable":
                    a00_texts[0] = content
            elif blk == "A_short_t0_repeat":
                a00_texts[r["rep"]] = content

            if blk in ("C_long10k_t0", "W2_C_long22k_t0"):
                ep_stat["needle_t0"][1] += 1
                if r.get("needle") and r["needle"] in content:
                    ep_stat["needle_t0"][0] += 1
            elif blk == "C_long10k_t1":
                ep_stat["needle_t1"][1] += 1
                if r.get("needle") and r["needle"] in content:
                    ep_stat["needle_t1"][0] += 1

            # Skip repeats from primary scoring manifest (diagnostic only)
            if blk == "A_short_t0_repeat":
                continue

            lp_content = ((c0.get("logprobs") or {}).get("content")) or []
            ctok = usage.get("completion_tokens")
            req_had_lp = bool(r["request_params"].get("logprobs"))

            if req_had_lp and lp_content:
                parsed = parse_track1_logprobs(lp_content, content, b2id, added_str_to_id)
                if parsed["tlp_min"] > 0:
                    ep_stat["tlp_min"] = min(ep_stat["tlp_min"], parsed["tlp_min"])
                    ep_stat["tlp_max"] = max(ep_stat["tlp_max"], parsed["tlp_max"])
                if parsed["byte_exact_match"]:
                    ep_stat["byte_exact_ok"] += 1
                else:
                    ep_stat["byte_exact_fail"] += 1
                if parsed["n_degenerate_bos0"] > 0:
                    ep_stat["degenerate_bos0_replies"] += 1
                if blk in ("A_short_t0", "C_long10k_t0") and parsed["post_temp_scaled_t0"]:
                    ep_stat["post_temp_t0_replies"] += 1
                if ctok is not None and abs(int(ctok) - parsed["n_steps"]) > 1:
                    ep_stat["ctok_vs_lp_mismatches"] += 1

                if blk == "B_short_t1" and parsed["n_degenerate_bos0"] == 0:
                    ep_stat["self_pit_t1"].extend(parsed["self_pits"])
                elif blk == "B2_short_t05" and parsed["n_degenerate_bos0"] == 0:
                    ep_stat["self_pit_t05"].extend(parsed["self_pits"])

                # Empirical Track 2 retokenization distortion test on valid Track 1 replies!
                if parsed["n_unmapped"] == 0 and parsed["byte_exact_match"] and parsed["tok_ids"]:
                    # Strip trailing EOS before retokenizing content
                    t1_no_eos = [t for t in parsed["tok_ids"] if t != 1]
                    t2_ids = tok.encode(content, add_special_tokens=False).ids
                    if t1_no_eos == t2_ids:
                        retok_exact_stats["exact"] += 1
                    else:
                        retok_exact_stats["diff"] += 1
                        min_l = min(len(t1_no_eos), len(t2_ids))
                        n_diff = abs(len(t1_no_eos) - len(t2_ids)) + sum(
                            1 for a, b in zip(t1_no_eos[:min_l], t2_ids[:min_l]) if a != b
                        )
                        retok_pos_diffs.append(n_diff / max(1, len(t1_no_eos)))

                # Gate for Track 1 scoring
                # Note: even if degenerate_bos0 (Relace T=1.0), `bytes` in step.bytes may still be exact token IDs!
                # We record `provider_lp_valid` separately so teacher-forcing still scores exact generated tokens,
                # while paired provider-vs-referee `wgap` excludes degenerate BOS=0 steps!
                tok_ids_clean = [t for t in parsed["tok_ids"] if t != 1]
                if parsed["n_unmapped"] == 0 and parsed["byte_exact_match"] and len(tok_ids_clean) >= 8 and rsn_tok == 0:
                    ep_stat["track1_scorable"] += 1
                    scoring_items.append({
                        "key": r["key"],
                        "ep_key": ep_key,
                        "tag": r["tag"],
                        "is_control_1017": r["is_control_1017"],
                        "block": blk,
                        "prompt_id": pid,
                        "track": "track1_exact_ids",
                        "ptok_delta": (int(ptok) - len(exp_pids)) if ptok is not None else None,
                        "provider_lp_valid": (parsed["n_degenerate_bos0"] == 0 and not parsed["post_temp_scaled_t0"]),
                        "tlp_depth": parsed["tlp_min"],
                        "reply_token_ids": tok_ids_clean,
                        "provider_chosen_lps": parsed["chosen_lps"][:len(tok_ids_clean)] if parsed["n_degenerate_bos0"] == 0 else None,
                        "provider_top_k": parsed["top_k_maps"][:len(tok_ids_clean)] if parsed["n_degenerate_bos0"] == 0 else None,
                    })
                elif content and rsn_tok == 0:
                    # Provider had lossy UTF-8 replacement bytes or dropped a token in logprobs;
                    # preserve plumbing defect count and score via exact content retokenization!
                    t2_ids = tok.encode(content, add_special_tokens=False).ids
                    if len(t2_ids) >= 8:
                        ep_stat["track2_scorable"] += 1
                        scoring_items.append({
                            "key": r["key"],
                            "ep_key": ep_key,
                            "tag": r["tag"],
                            "is_control_1017": r["is_control_1017"],
                            "block": blk,
                            "prompt_id": pid,
                            "track": "track2_lp_plumbing_fallback",
                            "ptok_delta": (int(ptok) - len(exp_pids)) if ptok is not None else None,
                            "provider_lp_valid": False,
                            "tlp_depth": 0,
                            "reply_token_ids": t2_ids,
                            "provider_chosen_lps": None,
                            "provider_top_k": None,
                        })
                    else:
                        ep_stat["quarantined"] += 1
                else:
                    ep_stat["quarantined"] += 1
            else:
                # Track 2: text-only (or provider returned no logprobs)
                t2_ids = tok.encode(content, add_special_tokens=False).ids if content else []
                if len(t2_ids) >= 8 and rsn_tok == 0:
                    ep_stat["track2_scorable"] += 1
                    scoring_items.append({
                        "key": r["key"],
                        "ep_key": ep_key,
                        "tag": r["tag"],
                        "is_control_1017": r["is_control_1017"],
                        "block": blk,
                        "prompt_id": pid,
                        "track": "track2_retokenized",
                        "ptok_delta": (int(ptok) - len(exp_pids)) if ptok is not None else None,
                        "provider_lp_valid": False,
                        "tlp_depth": 0,
                        "reply_token_ids": t2_ids,
                        "provider_chosen_lps": None,
                        "provider_top_k": None,
                    })
                else:
                    ep_stat["quarantined"] += 1

        if 0 in a00_texts:
            for rep in (1, 2):
                if rep in a00_texts:
                    ep_stat["t0_repeat_total"] += 1
                    if a00_texts[rep] == a00_texts[0]:
                        ep_stat["t0_repeat_exact"] += 1

        # Summarize lists
        ep_stat["providers_seen"] = dict(ep_stat["providers_seen"])
        ep_stat["ptok_deltas"] = {str(k): v for k, v in ep_stat["ptok_deltas"].items()}
        ep_stat["tlp_min"] = 0 if ep_stat["tlp_min"] == 999 else ep_stat["tlp_min"]
        ep_stat["self_pit_t1_n"] = len(ep_stat["self_pit_t1"])
        ep_stat["self_pit_t1_mean"] = round(statistics.mean(ep_stat["self_pit_t1"]), 4) if ep_stat["self_pit_t1"] else None
        ep_stat["self_pit_t05_n"] = len(ep_stat["self_pit_t05"])
        ep_stat["self_pit_t05_mean"] = round(statistics.mean(ep_stat["self_pit_t05"]), 4) if ep_stat["self_pit_t05"] else None
        del ep_stat["self_pit_t1"]
        del ep_stat["self_pit_t05"]
        ep_stat["median_latency_s"] = round(statistics.median(ep_stat["latencies_s"]), 2) if ep_stat["latencies_s"] else None
        del ep_stat["latencies_s"]
        summary_by_ep[ep_key] = ep_stat

    # Pairwise greedy prefix agreement vs 1214:deepseek and 1017:cohere/fp8
    ref_1214 = greedy_texts.get("1214:deepseek", {})
    ref_1017 = greedy_texts.get("1017:cohere/fp8", {})
    for ep_key, texts in greedy_texts.items():
        def avg_pfx(ref: Dict[str, str]) -> Optional[float]:
            vals = []
            for pid, t in texts.items():
                if pid in ref and t and ref[pid]:
                    r_t = ref[pid]
                    m = min(len(t), len(r_t))
                    k = 0
                    while k < m and t[k] == r_t[k]:
                        k += 1
                    vals.append(k / max(1, m))
            return round(statistics.mean(vals), 3) if vals else None
        summary_by_ep[ep_key]["greedy_pfx_vs_1214_deepseek"] = avg_pfx(ref_1214)
        summary_by_ep[ep_key]["greedy_pfx_vs_1017_cohere"] = avg_pfx(ref_1017)

    # Print crisp console table
    print("\n" + "=" * 142)
    print(f"{'ENDPOINT':28s} | {'OK':5s} | {'pΔ':10s} | {'RSN':3s} | {'B-OK':5s} | {'BOS0':4s} | {'T0sc':4s} | {'TLP':5s} | {'PIT1':6s} | {'PIT.5':6s} | {'N10k':7s} | {'D-Lo/Hi':9s} | {'TLS':3s} | {'pfx1214':7s} | {'pfx1017':7s}")
    print("-" * 142)
    for ep_key, st in summary_by_ep.items():
        ok_s = f"{st['http_200']}/{st['total_calls']}"
        p_d = ",".join(f"{k}:{v}" for k, v in list(st["ptok_deltas"].items())[:2])
        b_ok = f"{st['byte_exact_ok']}/{st['byte_exact_ok']+st['byte_exact_fail']}" if (st['byte_exact_ok']+st['byte_exact_fail']) else "T2"
        tlp = f"{st['tlp_min']}-{st['tlp_max']}" if st["tlp_max"] else "-"
        pit1 = f"{st['self_pit_t1_mean']:.3f}" if st["self_pit_t1_mean"] is not None else "-"
        pit5 = f"{st['self_pit_t05_mean']:.3f}" if st["self_pit_t05_mean"] is not None else "-"
        n10k = f"{st['needle_t0'][0]}/{st['needle_t0'][1]},{st['needle_t1'][0]}/{st['needle_t1'][1]}"
        d_lh = f"{st['reason_low_tok'] or '-'}/{st['reason_high_tok'] or '-'}"
        tls = str((st["parallel_tool_calls"] or {}).get("count", "-"))
        p12 = f"{st['greedy_pfx_vs_1214_deepseek']:.3f}" if st.get("greedy_pfx_vs_1214_deepseek") is not None else "-"
        p10 = f"{st['greedy_pfx_vs_1017_cohere']:.3f}" if st.get("greedy_pfx_vs_1017_cohere") is not None else "-"
        print(f"{ep_key:28s} | {ok_s:5s} | {p_d:10s} | {st['reasoning_leaks']:3d} | {b_ok:5s} | {st['degenerate_bos0_replies']:4d} | {st['post_temp_t0_replies']:4d} | {tlp:5s} | {pit1:6s} | {pit5:6s} | {n10k:7s} | {d_lh:9s} | {tls:3s} | {p12:7s} | {p10:7s}")
    print("=" * 142)

    tot_rt = retok_exact_stats["exact"] + retok_exact_stats["diff"]
    print(f"Track 2 Retokenization Empirical Audit on {tot_rt} valid Track 1 replies: exact_id_match={retok_exact_stats['exact']}/{tot_rt} ({100*retok_exact_stats['exact']/max(1,tot_rt):.2f}%), mean_pos_diff_when_diff={statistics.mean(retok_pos_diffs) if retok_pos_diffs else 0:.4f}")
    print(f"Total referee scoring items ready: {len(scoring_items)} (Track1={sum(1 for x in scoring_items if x['track']=='track1_exact_ids')}, Track2={sum(1 for x in scoring_items if x['track']=='track2_retokenized')})")

    report = {
        "summary_by_ep": summary_by_ep,
        "retokenization_audit": {
            "total": tot_rt,
            "exact": retok_exact_stats["exact"],
            "diff": retok_exact_stats["diff"],
            "exact_rate": retok_exact_stats["exact"] / max(1, tot_rt),
            "mean_pos_diff_when_diff": statistics.mean(retok_pos_diffs) if retok_pos_diffs else 0.0,
        },
        "total_scoring_items": len(scoring_items),
    }
    Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "prompt_ids_map": prompt_ids_map,
        "scoring_items": scoring_items,
    }
    Path(args.manifest_out).write_text(json.dumps(manifest), encoding="utf-8")
    print(f"Saved report -> {args.report_out}")
    print(f"Saved scoring manifest -> {args.manifest_out} ({Path(args.manifest_out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
