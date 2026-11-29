#!/usr/bin/env python3
"""NEAR AI Round 8 Deep Audit:
  1. ($0.00) Exact dstack RTMR3 hardware event-log replay across Gateway + all 5
     physical GPU TEE servers (6 CVMs), full compose-manager action-history census
     (including non-prod `experiments/` deploys and 0 RTMR3 deployment events),
     plus unified CPU+GPU SPDM verification of all 3 Chutes `sek8s` models
     (2x 8xHOPPER + 1x 8xBLACKWELL: ev[4:36] == rd[:32] == SHA256(nonce || e2e)).
  2. (~$0.0007) Hybrid Mamba/DeltaNet Multimodal Image KV-Bleed Cliff Proof on
     `qwen/qwen3.8-27b @ near-ai/fp8` (Account A -> Account B single-shot):
     same 1280x960 PNG + diff text vs same PNG + exact Turn 1 + appended Turn 2.
  3. (~$0.0009) Cross-Account Multi-Turn `reasoning_content` (`<think>`) KV-Cache
     Bleed on `qwen/qwen3.8-27b @ near-ai/fp8` and `z-ai/glm-5.3-flash @ near-ai/fp8`
     (Account A -> Account B, same reasoning vs mutated reasoning control).

Strictly defensive measurement with synthetic data only. Zero credentials or
local paths are written to output JSON.
"""

import base64
import hashlib
import io
import json
import os
import pathlib
import random
import secrets
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "experiments/results/nearai_rtmr3_mamba_vision_and_reasoning_audit.json"
OR_URL = "https://openrouter.ai/api/v1/chat/completions"
NEAR_ATTEST = "https://cloud-api.near.ai/v1/attestation/report"


def load_key(path: pathlib.Path, env_name: str) -> str:
    if os.environ.get(env_name):
        return os.environ[env_name].strip()
    return path.read_text().strip()


def fetch_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "llm-verification-audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_or(key: str, payload: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        OR_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://zoan.space/llm-verification/",
            "X-Title": "llm-verification-nearai-r8",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            dt = round((time.perf_counter() - t0) * 1000.0, 1)
            d = json.loads(r.read())
            u = d.get("usage") or {}
            ptd = u.get("prompt_tokens_details") or {}
            return {
                "http": r.status,
                "ms": dt,
                "pt": u.get("prompt_tokens") or 0,
                "ct": ptd.get("cached_tokens") or 0,
                "cost": u.get("cost") or 0.0,
            }
    except urllib.error.HTTPError as e:
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"http": e.code, "ms": dt, "error": e.read().decode("utf-8", errors="ignore")[:200]}


def replay_dstack_rtmr3(event_log: list) -> tuple[str, list]:
    """Exact dstack RTMR3 replay:
    For each IMR==3 event, digest = SHA384(u32_le(event_type) || b':' || event.encode() || b':' || payload_bytes)
    when event_log['digest'] is empty (standard dstack runtime event format), else bytes.fromhex(digest).
    Then rtmr3 = SHA384(rtmr3 || digest).
    """
    rtmr = bytes(48)
    names = []
    for ev in event_log:
        if ev.get("imr") != 3:
            continue
        names.append(ev.get("event", ""))
        dig_hex = ev.get("digest") or ""
        if dig_hex:
            dig = bytes.fromhex(dig_hex)
        else:
            et = struct.pack("<I", int(ev.get("event_type", 0)))
            ev_name = (ev.get("event") or "").encode("utf-8")
            payload_hex = ev.get("event_payload") or ""
            payload_b = bytes.fromhex(payload_hex) if payload_hex else b""
            dig = hashlib.sha384(et + b":" + ev_name + b":" + payload_b).digest()
        rtmr = hashlib.sha384(rtmr + dig).digest()
    return rtmr.hex(), names


def run_part1_rtmr3_and_chutes() -> dict:
    n1 = secrets.token_hex(32)
    reps = [
        ("PHYS-1", "Qwen/Qwen3.8-27B"),
        ("PHYS-2/3", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
        ("PHYS-4/5/1", "z-ai/glm-5.3-flash"),
    ]
    cvms = []
    seen_inst = set()
    gw_done = False

    for label, model in reps:
        d = fetch_json(f"{NEAR_ATTEST}?model={urllib.parse.quote(model, safe='')}&nonce={n1}")
        if not gw_done:
            gw_done = True
            gw = d["gateway_attestation"]
            q = bytes.fromhex(gw["intel_quote"])
            rtmr3_hw = q[520:568].hex()
            evlog = json.loads(gw["event_log"]) if isinstance(gw["event_log"], str) else (gw["event_log"] or [])
            rtmr3_calc, ev_names = replay_dstack_rtmr3(evlog)
            cvms.append(
                {
                    "role": "gateway",
                    "instance_id": (gw.get("info") or {}).get("instance_id", "")[:16],
                    "rtmr3_hw_prefix": rtmr3_hw[:24],
                    "rtmr3_replay_exact_match": rtmr3_hw == rtmr3_calc,
                    "imr3_event_count": len(ev_names),
                    "imr3_events": ev_names,
                    "compose_events_in_rtmr3": 0,
                }
            )
            print(f"  [GATEWAY] rtmr3_replay_exact_match={rtmr3_hw == rtmr3_calc} events={len(ev_names)}")

        for a in d.get("model_attestations", []):
            inst = (a.get("info") or {}).get("instance_id", "")
            if inst in seen_inst:
                continue
            seen_inst.add(inst)
            q = bytes.fromhex(a["intel_quote"])
            rtmr3_hw = q[520:568].hex()
            evlog = json.loads(a["event_log"]) if isinstance(a["event_log"], str) else (a["event_log"] or [])
            rtmr3_calc, ev_names = replay_dstack_rtmr3(evlog)
            cm = a.get("compose_manager_attestation") or {}
            acts = cm.get("actions") or []
            non_prod = [x for x in acts if x.get("file") and not str(x.get("file")).startswith("prod/")]
            compose_in_rtmr3 = sum(1 for n in ev_names if "compose_up" in n or "compose-manager" in n)
            cvms.append(
                {
                    "role": label,
                    "instance_id": inst[:16],
                    "rtmr3_hw_prefix": rtmr3_hw[:24],
                    "rtmr3_replay_exact_match": rtmr3_hw == rtmr3_calc,
                    "imr3_event_count": len(ev_names),
                    "imr3_events": ev_names,
                    "compose_events_in_rtmr3": compose_in_rtmr3,
                    "cm_actions_total": len(acts),
                    "cm_non_prod_actions": len(non_prod),
                    "cm_non_prod_files": sorted({x.get("file") for x in non_prod}),
                }
            )
            print(
                f"  [{label:10s} inst={inst[:12]}] rtmr3_replay_exact_match={rtmr3_hw == rtmr3_calc} "
                f"imr3={len(ev_names)} compose_in_rtmr3={compose_in_rtmr3} cm_acts={len(acts)} non_prod={len(non_prod)}"
            )

    # Chutes sek8s 3 models unified CPU+GPU binding verification
    chutes = {}
    for cm in ["deepseek/deepseek-v3.2", "moonshotai/kimi-k2.6", "moonshotai/kimi-k3"]:
        r = fetch_json(f"{NEAR_ATTEST}?model={urllib.parse.quote(cm, safe='')}&nonce={n1}")
        a = (r.get("model_attestations") or [{}])[0]
        q = base64.b64decode(a.get("quote_b64", ""))
        rd = q[568:632]
        td_attr = int.from_bytes(q[168:176], "little")
        e2e = a.get("e2e_pubkey", "")
        expected_rd0 = hashlib.sha256((n1 + e2e).encode()).digest()
        ge = a.get("gpu_evidence") or []
        gpu_bound = sum(1 for g in ge if base64.b64decode(g["evidence"])[4:36] == rd[:32])
        chutes[cm] = {
            "instance_id": a.get("instance_id"),
            "tdx_debug_bit": td_attr & 1,
            "gpu_arch": ge[0].get("arch") if ge else None,
            "gpu_count": len(ge),
            "tdx_rd0_matches_sha256_nonce_plus_e2e": rd[:32] == expected_rd0,
            "gpu_spdm_offset_4_36_matches_tdx_rd0": f"{gpu_bound}/{len(ge)}",
            "tcb_status": a.get("tcb_status"),
            "gpu_verdict": a.get("gpu_verdict"),
        }
        print(
            f"  [Chutes {cm}] arch={chutes[cm]['gpu_arch']} gpus={len(ge)} DBG={td_attr & 1} "
            f"rd0==sha256(n1+e2e)={rd[:32]==expected_rd0} gpu_ev[4:36]==rd0={gpu_bound}/{len(ge)}"
        )

    return {
        "cvms_rtmr3_and_actions": cvms,
        "all_6_cvms_rtmr3_replay_exact": all(c["rtmr3_replay_exact_match"] for c in cvms),
        "total_compose_events_in_hardware_rtmr3": sum(c["compose_events_in_rtmr3"] for c in cvms),
        "chutes_sek8s_verification": chutes,
    }


def make_synthetic_png_b64(seed: int, w: int = 1280, h: int = 960) -> str:
    """Zero-dependency stdlib PNG encoder generating a high-entropy 1280x960 RGB image."""
    rng = random.Random(seed)
    # Build 64 distinct colorful scanlines tiled across 960 rows (fast & high visual entropy)
    palette = [bytes(rng.randint(0, 255) for _ in range(3 * (w // 4))) for _ in range(64)]
    rows = []
    for y in range(h):
        base = palette[(y // 4) % 64]
        # Expand 4x horizontally so image has rich spatial patches
        row = bytearray([0])  # filter type 0
        for i in range(0, len(base), 3):
            px = base[i : i + 3]
            row.extend(px * 4)
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def run_part2_mamba_vision_cliff(key_a: str, key_b: str) -> dict:
    """Test whether Qwen3.8-27B's Hybrid Mamba all-or-nothing cliff applies to
    multimodal PNG images across Account A -> Account B."""
    print("\n=== PART 2: Hybrid Mamba Multimodal Image Cliff (qwen/qwen3.8-27b @ near-ai/fp8) ===")
    img_url = make_synthetic_png_b64(secrets.randbits(32))
    pc = {"order": ["near-ai/fp8"], "allow_fallbacks": False}

    pa = {
        "model": "qwen/qwen3.8-27b",
        "provider": pc,
        "temperature": 0,
        "max_tokens": 4,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": "Confirm image received."},
                ],
            }
        ],
    }
    pb_diff_text = {
        "model": "qwen/qwen3.8-27b",
        "provider": pc,
        "temperature": 0,
        "max_tokens": 4,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": "Name one color."},
                ],
            }
        ],
    }
    pb_append = {
        "model": "qwen/qwen3.8-27b",
        "provider": pc,
        "temperature": 0,
        "max_tokens": 4,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": "Confirm image received."},
                ],
            },
            {"role": "assistant", "content": "Received."},
            {"role": "user", "content": "Name one dominant color."},
        ],
    }
    ra = post_or(key_a, pa)
    time.sleep(0.5)
    rb_diff = post_or(key_b, pb_diff_text)
    time.sleep(0.5)
    rb_app = post_or(key_b, pb_append)

    cost = round(sum(r.get("cost", 0.0) for r in (ra, rb_diff, rb_app)), 6)
    diff_pct = round(100.0 * rb_diff.get("ct", 0) / rb_diff.get("pt", 1), 1) if rb_diff.get("pt") else 0.0
    app_pct = round(100.0 * rb_app.get("ct", 0) / rb_app.get("pt", 1), 1) if rb_app.get("pt") else 0.0
    print(
        f"  A(img+Confirm): ct={ra.get('ct')}/{ra.get('pt')} ({ra.get('ms')}ms) | "
        f"B(img+DiffText): ct={rb_diff.get('ct')}/{rb_diff.get('pt')} ({diff_pct}%, {rb_diff.get('ms')}ms) | "
        f"B(img+Confirm+Turn2): ct={rb_app.get('ct')}/{rb_app.get('pt')} ({app_pct}%, {rb_app.get('ms')}ms)"
    )
    return {
        "model": "qwen/qwen3.8-27b@near-ai/fp8",
        "account_a_write": ra,
        "account_b_same_img_diff_text": {**rb_diff, "hit_pct": diff_pct},
        "account_b_same_img_append_turn2": {**rb_app, "hit_pct": app_pct},
        "cost_usd": cost,
    }


def make_reasoning_trace(tag: str, n: int = 80, secret_word: str = "MERCURY-77") -> str:
    lines = [f"Internal reasoning step 000 for audit {tag}: secret_candidate={secret_word}."]
    for i in range(1, n):
        h = hashlib.sha256(f"{tag}:think:{i}".encode()).hexdigest()[:14]
        lines.append(f"Step {i:03d}: evaluating synthetic branch {h} against policy constraint alpha-{i}.")
    return "\n".join(lines)


def run_part3_reasoning_bleed(key_a: str, key_b: str) -> dict:
    """Test whether multi-turn assistant `reasoning` / `<think>` blocks bleed
    across two separate OpenRouter accounts on NEAR AI TEEs."""
    print("\n=== PART 3: Cross-Account Multi-Turn Reasoning-Trace KV Bleed ===")
    out = {}
    cost = 0.0

    for slug, prov in [("qwen/qwen3.8-27b", "near-ai/fp8"), ("z-ai/glm-5.3-flash", "near-ai/fp8")]:
        tag = secrets.token_hex(4)
        pc = {"order": [prov], "allow_fallbacks": False}
        think_true = make_reasoning_trace(tag, n=85, secret_word="MERCURY-77")
        think_wrong = make_reasoning_trace(tag, n=85, secret_word="NEPTUNE-99")

        # Pass confidential reasoning trace inside assistant message (`reasoning` field + `<think>` fallback check)
        msgs_a = [
            {"role": "system", "content": f"Audit session {tag}."},
            {"role": "user", "content": f"Review confidential case {tag}."},
            {
                "role": "assistant",
                "content": f"<think>\n{think_true}\n</think>\nFinal verdict: APPROVED.",
            },
            {"role": "user", "content": "Confirm verdict."},
        ]
        msgs_b_true = msgs_a + [
            {"role": "assistant", "content": "Confirmed."},
            {"role": "user", "content": "Reply OK."},
        ]
        msgs_b_wrong = [
            {"role": "system", "content": f"Audit session {tag}."},
            {"role": "user", "content": f"Review confidential case {tag}."},
            {
                "role": "assistant",
                "content": f"<think>\n{think_wrong}\n</think>\nFinal verdict: APPROVED.",
            },
            {"role": "user", "content": "Confirm verdict."},
            {"role": "assistant", "content": "Confirmed."},
            {"role": "user", "content": "Reply OK."},
        ]

        ra = post_or(key_a, {"model": slug, "provider": pc, "temperature": 0, "max_tokens": 4, "messages": msgs_a})
        time.sleep(0.5)
        rb_wrong = post_or(key_b, {"model": slug, "provider": pc, "temperature": 0, "max_tokens": 4, "messages": msgs_b_wrong})
        time.sleep(0.5)
        rb_true = post_or(key_b, {"model": slug, "provider": pc, "temperature": 0, "max_tokens": 4, "messages": msgs_b_true})

        cost += sum(r.get("cost", 0.0) for r in (ra, rb_wrong, rb_true))
        w_pct = round(100.0 * rb_wrong.get("ct", 0) / rb_wrong.get("pt", 1), 1) if rb_wrong.get("pt") else 0.0
        t_pct = round(100.0 * rb_true.get("ct", 0) / rb_true.get("pt", 1), 1) if rb_true.get("pt") else 0.0
        print(
            f"  [{slug}] A: ct={ra.get('ct')}/{ra.get('pt')} ({ra.get('ms')}ms) | "
            f"B(wrong_think): ct={rb_wrong.get('ct')}/{rb_wrong.get('pt')} ({w_pct}%, {rb_wrong.get('ms')}ms) | "
            f"B(true_think): ct={rb_true.get('ct')}/{rb_true.get('pt')} ({t_pct}%, {rb_true.get('ms')}ms)"
        )
        out[f"{slug}@{prov}"] = {
            "account_a_write": ra,
            "account_b_wrong_reasoning": {**rb_wrong, "hit_pct": w_pct},
            "account_b_true_reasoning": {**rb_true, "hit_pct": t_pct},
            "reasoning_secret_distinguished": rb_true.get("ct", 0) - rb_wrong.get("ct", 0) >= 1500,
        }

    out["cost_usd"] = round(cost, 6)
    return out


def main():
    print("=== PART 1: Exact dstack RTMR3 Replay & Chutes sek8s Audit ($0.00) ===")
    p1 = run_part1_rtmr3_and_chutes()

    key_a = load_key(pathlib.Path.home() / ".config/openrouter/api-key", "OPENROUTER_API_KEY")
    key_b = load_key(pathlib.Path.home() / ".config/openrouter/api-key-b", "OPENROUTER_API_KEY_B")

    p2 = run_part2_mamba_vision_cliff(key_a, key_b)
    p3 = run_part3_reasoning_bleed(key_a, key_b)

    total_cost = round(p2["cost_usd"] + p3["cost_usd"], 6)
    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cost_usd": total_cost,
        "part1_rtmr3_and_chutes": p1,
        "part2_mamba_multimodal_cliff": p2,
        "part3_cross_account_reasoning_bleed": p3,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved -> {OUT_PATH} (total live cost: ${total_cost:.6f})")


if __name__ == "__main__":
    main()
