"""Black-Box Agent / MCP Tool-Cache & Hidden Prompt-Layout Tomography.

Every coding agent and MCP harness sends a large `system` prompt (~1.4k+ tok) plus a large
`tools` JSON schema array (~1.4k+ tok). This audit uses KV-cache tomography to deduce each
endpoint's hidden prompt serialization order and cache stability from the outside:

  - P0 (cold): `system_A` + `tools_A` + `"Reply OK."`
  - P1 (repeat): identical `system_A` + `tools_A` -> confirms full `system + tools` cache hit
  - P2 (mutate 1 line at start of `system`, keep `tools_A` identical)
  - P3 (keep `system_A` identical, mutate 1 line at start of `tools`)
      -> If P2 ~ 0 and P3 ~ half: layout is `[SYSTEM -> TOOLS -> USER]` (dynamic MCP tools preserve system cache!)
      -> If P2 ~ half and P3 ~ 0: layout is `[TOOLS -> SYSTEM -> USER]` (editing 1 tool busts ENTIRE system cache!)
      -> If P2 ~ 0 and P3 ~ 0: coupled / interleaved or no partial caching
  - P4 (semantic-equivalent JSON key reorder inside `tools_A`):
      -> Tests whether reordering `{"type", "description"}` -> `{"description", "type"}` busts the KV cache!
  - P5 (temperature 0.0 -> 0.7 or reasoning toggle):
      -> Tests whether changing sampling temperature / reasoning mode busts the `system + tools` cache!

Usage:
    python experiments/agent_tool_cache_tomography.py
"""
from __future__ import annotations

import datetime as dt
import json
import random
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmverify import openrouter  # noqa: E402

# (label, model, tag, use_anthropic_cc, supports_temp, supports_reasoning_toggle)
TARGETS = [
    ("anthropic 1P (haiku-5.5)", "anthropic/claude-haiku-5.5", "anthropic", True, True, False),
    ("bedrock (haiku-5.5)", "anthropic/claude-haiku-5.5", "amazon-bedrock", True, True, False),
    ("vertex (haiku-5.5)", "anthropic/claude-haiku-5.5", "google-vertex/global", True, True, False),
    ("azure (haiku-5.5)", "anthropic/claude-haiku-5.5", "azure/global", True, True, False),
    ("openai 1P (gpt-5-mini)", "openai/gpt-5-mini", "openai", False, False, False),
    ("azure (gpt-5-mini)", "openai/gpt-5-mini", "azure", False, False, False),
    ("ai-studio (gemini-3.5-lite)", "google/gemini-3.5-flash-lite", "google-ai-studio", False, True, False),
    ("vertex (gemini-3.5-lite)", "google/gemini-3.5-flash-lite", "google-vertex/global", False, True, False),
    ("xai std (grok-4.20)", "x-ai/grok-4.20", "xai", False, True, False),
    ("mistral US (small-2603)", "mistralai/mistral-small-2603", "mistral/us", False, True, False),
    ("deepseek 1P (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "deepseek", False, True, True),
    ("fireworks (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "fireworks", False, True, True),
    ("together (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "together", False, True, True),
    ("deepinfra (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "deepinfra/fp8", False, True, True),
    ("baseten (ds-v4.1)", "deepseek/deepseek-v4.1-flash-1017", "baseten", False, True, True),
    ("near-ai (qwen3.8 TEE)", "qwen/qwen3.8-27b", "near-ai/fp8", False, True, True),
]


def _make_system(nonce: str, lead_tag: str = "POLICY_ALPHA") -> str:
    rng = random.Random(f"sys-{nonce}")
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    lines = [f"SYSTEM RULE {lead_tag} (session={nonce}): Follow all tool rules strictly and reply concisely."]
    for i in range(44):
        lines.append(
            f"rule_{i:02d}: scope={rng.choice(words)}_{rng.randint(100,999)} "
            f"code={rng.getrandbits(32):08x} action=verify_{rng.choice(words)}_{rng.randint(1000,9999)}"
        )
    return "\n".join(lines)


def _make_tools(nonce: str, *, mutate_first: bool = False, reorder_keys: bool = False) -> list[dict]:
    rng = random.Random(f"tools-{nonce}")
    words = ["quartz", "nebula", "prism", "glacier", "cipher", "vector", "meridian", "cobalt", "solstice", "lattice"]
    tools = []
    for i in range(14):
        desc_prefix = f"MUTATED_TOOL_V2_{nonce}" if (mutate_first and i == 0) else f"MCP_TOOL_{i:02d}_{nonce}"
        desc = (
            f"{desc_prefix}: Query {rng.choice(words)} index {rng.getrandbits(32):08x} for "
            f"{rng.choice(words)}-{rng.randint(100,999)} diagnostics across {rng.choice(words)} shards."
        )
        props = {}
        for j in range(3):
            pdesc = f"Parameter {j} ({nonce}) controlling {rng.choice(words)}-{rng.getrandbits(24):06x} threshold."
            if reorder_keys:
                props[f"arg_{j}"] = {"description": pdesc, "type": "string"}
            else:
                props[f"arg_{j}"] = {"type": "string", "description": pdesc}
        if reorder_keys:
            fn = {
                "parameters": {"required": ["arg_0"], "properties": props, "type": "object"},
                "description": desc,
                "name": f"mcp_op_{i:02d}",
            }
        else:
            fn = {
                "name": f"mcp_op_{i:02d}",
                "description": desc,
                "parameters": {"type": "object", "properties": props, "required": ["arg_0"]},
            }
        tools.append({"type": "function", "function": fn})
    return tools


def _call(
    model: str,
    tag: str,
    system_text: str,
    tools: list[dict],
    *,
    use_cc: bool,
    supports_temp: bool,
    temperature: float = 0.0,
    reasoning_enabled: bool | None = False,
) -> dict:
    if use_cc:
        sys_msg = {
            "role": "system",
            "content": [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}],
        }
        # Also mark last tool with cache_control per Anthropic spec so tools can be cached too!
        tools_sent = json.loads(json.dumps(tools))
        tools_sent[-1]["cache_control"] = {"type": "ephemeral"}
    else:
        sys_msg = {"role": "system", "content": system_text}
        tools_sent = tools

    body: dict = {
        "model": model,
        "messages": [sys_msg, {"role": "user", "content": "Do not invoke any function tools. Reply with just the word OK."}],
        "tools": tools_sent,
        "tool_choice": "auto",
        "max_tokens": 16,
        "usage": {"include": True},
        "provider": {"order": [tag], "allow_fallbacks": False},
    }
    if supports_temp:
        body["temperature"] = temperature
    if reasoning_enabled is not None:
        body["reasoning"] = {"enabled": reasoning_enabled}

    t0 = time.perf_counter()
    r = openrouter.call("/chat/completions", body, timeout=30)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if "error" in r:
        msg = str(r["error"].get("body") or r["error"].get("message") or "")[:140]
        return {"ok": False, "err": r["error"].get("status"), "msg": msg, "ms": ms, "cost": 0.0}
    u = r.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    det = u.get("prompt_tokens_details") or {}
    c_read = int(det.get("cached_tokens") or 0)
    return {
        "ok": True,
        "pt": pt,
        "cached": c_read,
        "pct": round(100.0 * c_read / max(1, pt), 1) if pt else 0.0,
        "ms": ms,
        "cost": float(u.get("cost") or 0.0),
    }


def _classify_layout(p1_cached: int, p2_mut_sys: int, p3_mut_tools: int) -> str:
    if p1_cached < 800:
        return "NO_CACHE"
    half_hi = p1_cached * 0.25
    sys_kept = p3_mut_tools >= half_hi
    tools_kept = p2_mut_sys >= half_hi
    if sys_kept and not tools_kept:
        return "SYSTEM_THEN_TOOLS"
    if tools_kept and not sys_kept:
        return "TOOLS_THEN_SYSTEM"
    if not sys_kept and not tools_kept:
        return "COUPLED_BOTH_BUST"
    return "INDEPENDENT_SLOTS"


def main() -> None:
    u0 = openrouter.usage_usd()
    total_cost = 0.0
    rows = []

    print(f"=== Black-Box Agent/MCP Tool-Cache & Prompt-Layout Tomography ({len(TARGETS)} endpoints) ===")
    for label, model, tag, use_cc, sup_temp, sup_reason in TARGETS:
        nonce = secrets.token_hex(8)
        sys_a = _make_system(nonce, "POLICY_ALPHA")
        sys_b = _make_system(nonce, "POLICY_BETA_MUTATED")
        tools_a = _make_tools(nonce, mutate_first=False, reorder_keys=False)
        tools_b = _make_tools(nonce, mutate_first=True, reorder_keys=False)
        tools_reord = _make_tools(nonce, mutate_first=False, reorder_keys=True)
        r_init = False if sup_reason else None

        p0 = _call(model, tag, sys_a, tools_a, use_cc=use_cc, supports_temp=sup_temp, reasoning_enabled=r_init)
        total_cost += p0["cost"]
        if not p0["ok"]:
            print(f"  {label:28s} | ERR({p0.get('err')}): {p0.get('msg')}")
            rows.append({"label": label, "model": model, "tag": tag, "ok": False, "err": p0.get("err"), "msg": p0.get("msg")})
            continue
        time.sleep(0.85)
        p1 = _call(model, tag, sys_a, tools_a, use_cc=use_cc, supports_temp=sup_temp, reasoning_enabled=r_init)
        if p1.get("ok") and p1.get("cached", 0) < 800:
            # Handle delayed cache promotion (e.g. xAI / Gemini implicit cache)
            time.sleep(1.5)
            p1_retry = _call(model, tag, sys_a, tools_a, use_cc=use_cc, supports_temp=sup_temp, reasoning_enabled=r_init)
            total_cost += p1["cost"]
            p1 = p1_retry
        time.sleep(0.45)
        p2 = _call(model, tag, sys_b, tools_a, use_cc=use_cc, supports_temp=sup_temp, reasoning_enabled=r_init)
        time.sleep(0.45)
        p3 = _call(model, tag, sys_a, tools_b, use_cc=use_cc, supports_temp=sup_temp, reasoning_enabled=r_init)
        time.sleep(0.45)
        p4 = _call(model, tag, sys_a, tools_reord, use_cc=use_cc, supports_temp=sup_temp, reasoning_enabled=r_init)
        time.sleep(0.45)

        # P5: reasoning toggle if supported, else temperature=0.7
        if sup_reason:
            p5_kind = "reasoning_on"
            p5 = _call(model, tag, sys_a, tools_a, use_cc=use_cc, supports_temp=sup_temp, reasoning_enabled=True)
        elif sup_temp:
            p5_kind = "temp_0.7"
            p5 = _call(model, tag, sys_a, tools_a, use_cc=use_cc, supports_temp=sup_temp, temperature=0.7, reasoning_enabled=None)
        else:
            p5_kind = "repeat_ctrl"
            p5 = _call(model, tag, sys_a, tools_a, use_cc=use_cc, supports_temp=sup_temp, reasoning_enabled=None)

        for r in (p1, p2, p3, p4, p5):
            total_cost += r["cost"]

        layout = _classify_layout(p1.get("cached", 0), p2.get("cached", 0), p3.get("cached", 0))
        key_order_busts = bool(p1.get("cached", 0) >= 800 and p4.get("ok") and p4["cached"] < p1["cached"] * 0.85)
        p5_busts = bool(p1.get("cached", 0) >= 800 and p5.get("ok") and p5["cached"] < p1["cached"] * 0.85)

        print(
            f"  {label:28s} | pt={p1.get('pt'):4d} repeat={p1.get('cached'):4d} | "
            f"mutSys={p2.get('cached'):4d} mutTool={p3.get('cached'):4d} => {layout:18s} | "
            f"keyReord={p4.get('cached'):4d}({'BUST' if key_order_busts else 'KEEP'}) | "
            f"{p5_kind}={p5.get('cached'):4d}({'BUST' if p5_busts else 'KEEP'})"
        )
        rows.append({
            "label": label,
            "model": model,
            "tag": tag,
            "ok": True,
            "pt": p1.get("pt"),
            "p0_cold": p0,
            "p1_repeat": p1,
            "p2_mut_sys": p2,
            "p3_mut_tools": p3,
            "p4_reorder_keys": p4,
            "p5_kind": p5_kind,
            "p5": p5,
            "inferred_layout": layout,
            "key_reorder_busts_cache": key_order_busts,
            "p5_busts_cache": p5_busts,
        })

    u1 = openrouter.usage_usd()
    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reported_cost_usd": round(total_cost, 5),
        "openrouter_delta_usd": round(u1 - u0, 5) if (u0 is not None and u1 is not None) else None,
        "endpoints": rows,
    }
    out_path = Path(__file__).resolve().parent / "results" / "agent_tool_cache_tomography.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path.name} (cost=${total_cost:.4f}, OR delta=${(u1-u0) if (u0 and u1) else 0:.4f})")


if __name__ == "__main__":
    main()
