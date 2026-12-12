"""Command line: python -m llmverify <command> (or `llmverify <command>` after `pip install -e .`)

  demo      2-second zero-GPU showcase of honest vs cheating providers & Verify-Before-Act
  doctor    check Python deps, GPU, lv-engine binary, and API key readiness
  serve     run the cooperative provider (OpenAI-compatible, signed receipts) on a GGUF model
  keygen    create a provider signing key
  verify    check a saved reply (receipt + trace JSON) offline, optionally auditing it on a referee
  replay    verify a receipt + compact Merkle span proof (JSON or LVM1 binary) offline
  proxy     run a drop-in OpenAI-compatible Verify-Before-Act HTTP guard proxy
  audit     black-box audit of any OpenAI-compatible endpoint against a referee you run
  xray          zero-oracle offline 4-root Confidential AI hardware attestation X-Ray (SEV-SNP, TDX, GPU SPDM/RIM, Nitro)
  gauntlet      run the 42-vector adversarial TEE verifier gauntlet across all 4 silicon roots
  privacy       audit llama-server / vLLM / SGLang / Ollama launch flags & env for silent log-leaks & KV bleed
  measure       compute deterministic SEV-SNP LAUNCH_DIGEST, TDX MRTD/RTMR, Nitro PCR0..2 & enclave-manifest-v1
  vision-canary detect hidden per-image token ceilings, silent downscaling & max_images caps on vision endpoints
  eval-model    referee-free multi-provider consensus, invariant audit & shared-backend detection (live or --raw-dir)
  diff          on-demand drift diff between two saved eval-model or snapshot JSON reports
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
from pathlib import Path


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_keygen(a):
    from .receipt import Signer
    s = Signer()
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # never readable by others, even briefly
    os.fchmod(fd, 0o600)  # an existing file keeps its old mode through O_CREAT
    with os.fdopen(fd, "w") as f:
        f.write(s.private_hex() + "\n")
    print(f"wrote {a.out}; public key {s.public_hex}")


def cmd_serve(a):
    from .engine import LlamaEngine
    from .provider import VerifiableProvider
    from .receipt import Signer
    from .server import App, serve
    if a.upstream:  # llama-server, vLLM, or SGLang generates with the public rule; this process checks and signs
        from .upstream import SglangUpstream, UpstreamLlama, UpstreamProvider, VllmUpstream
        eos = json.loads(a.eos) if a.eos else None
        if a.sglang_model:
            up = SglangUpstream(a.upstream, a.sglang_model, a.tokenizer or a.sglang_model,
                                trace_dir=a.sglang_trace_dir, eos_ids=eos, parallel=a.parallel)
        elif a.vllm_model:
            up = VllmUpstream(a.upstream, a.vllm_model, a.tokenizer or a.vllm_model, eos_ids=eos, parallel=a.parallel)
        else:
            up = UpstreamLlama(a.upstream, eos_ids=eos, parallel=a.parallel)
        signer = Signer.from_hex(Path(a.key).read_text().strip())
        info = {"name": a.name, "weights_sha256": a.weights_sha256 or (_sha256_file(a.model) if a.model else None)}
        app = App(UpstreamProvider(up, signer, info), up.meta["chat_template"],
                  bos=up.meta["bos"] if up.meta.get("add_bos") else None, template_kwargs=json.loads(a.template_kwargs))
        srv = serve(app, a.host, a.port)
        print(f"serving {a.name} on http://{a.host}:{a.port} via {a.upstream} key {signer.public_hex}", flush=True)
        srv.serve_forever()
    if a.mlx_model:
        from .mlx_rule import MlxEngine
        eos = json.loads(a.eos) if a.eos else None
        eng = MlxEngine(a.mlx_model, eos_ids=eos)
        signer = Signer.from_hex(Path(a.key).read_text().strip())
        info = {"name": a.name, "weights_sha256": a.weights_sha256}
        meta = eng.meta
        app = App(VerifiableProvider(eng, signer, info), meta["chat_template"],
                  bos=meta["bos"] if meta.get("add_bos") else None, template_kwargs=json.loads(a.template_kwargs),
                  continuous=False)
        srv = serve(app, a.host, a.port)
        print(f"serving {a.name} (mlx:{a.mlx_model}) on http://{a.host}:{a.port} key {signer.public_hex}", flush=True)
        srv.serve_forever()
    eng = LlamaEngine(shlex.split(a.engine) if a.engine else
                      [a.lv_engine, "-m", a.model, "-c", str(a.ctx * a.parallel), "-np", str(a.parallel)])
    signer = Signer.from_hex(Path(a.key).read_text().strip())
    info = {"name": a.name, "weights_sha256": a.weights_sha256 or (_sha256_file(a.model) if a.model else None)}
    meta = eng.meta
    tok = None
    if a.model and a.parallel > 1:  # prepare requests while the engine generates
        tok = LlamaEngine([a.lv_engine, "-m", a.model, "-vocab"])
    app = App(VerifiableProvider(eng, signer, info), meta["chat_template"],
              bos=meta["bos"] if meta.get("add_bos") else None, template_kwargs=json.loads(a.template_kwargs),
              tokenizer=tok, continuous=not a.static_batches)
    srv = serve(app, a.host, a.port)
    print(f"serving {a.name} on http://{a.host}:{a.port} key {signer.public_hex}", flush=True)
    srv.serve_forever()


def cmd_verify(a):
    from .audit import audit_trace
    from .engine import open_referee
    from .metrics import means
    from .receipt import Receipt, Trace, check_receipt, text_digest
    from .sampling import SamplingSpec
    d = json.loads(Path(a.reply).read_text())
    v = d.get("verification", d)
    receipt, trace = Receipt.from_dict(v["receipt"]), Trace.from_dict(v["trace"])
    # The referee's tokenizer supplies what the trace alone cannot: end-of-generation ids (padding and truncation
    # checks), the vocabulary size and the detokenized text. Without one, only the text hash ties text to receipt.
    ref = open_referee(a.referee) if a.referee else None
    eos = list(ref.eos_ids) if ref else []
    chk = check_receipt(receipt, trace, pinned_key=a.key, eos_ids=eos, vocab=ref.n_vocab if ref else None)
    if "choices" in d:  # a full chat completion: the text the user saw must be the text that was signed
        ch = d["choices"][0] if isinstance(d["choices"], list) and d["choices"] else {}
        msg = ch.get("message") if isinstance(ch, dict) else None
        text = msg.get("content") if isinstance(msg, dict) else None
        if type(text) is not str:
            chk.problems.append("reply text is missing or not a string")
        else:
            if not receipt.text_sha256:
                chk.problems.append("receipt does not commit to the reply text")
            elif receipt.text_sha256 != text_digest(text):
                chk.problems.append("returned text is not the text the provider signed for")
            if ref and text != ref.detokenize([t for t in trace.tokens if t not in set(eos)]):
                chk.problems.append("returned text does not match the committed tokens")
        chk.ok = not chk.problems
    out = {"exact_checks_ok": chk.ok, "problems": chk.problems}
    if not ref:
        out["skipped"] = ("end-of-generation, vocabulary and token-to-text checks (pass --referee)"
                          + ("" if "choices" in d else "; text checks (the file has no reply text)"))
    print(json.dumps(out, indent=1))
    if ref and chk.ok:
        scores = audit_trace(ref, trace, SamplingSpec(**receipt.sampling), receipt.client_nonce)
        print(json.dumps({"audited_tokens": sum(1 for s in scores if s),
                          **means(scores, ("regret", "agree", "wgap", "topk"))}, indent=1))
    sys.exit(0 if chk.ok else 1)


def cmd_audit(a):
    import os
    os.environ["LLMVERIFY_API_BASE"] = a.base_url.rstrip("/")
    if a.api_key:
        os.environ["LLMVERIFY_API_KEY"] = a.api_key
    import importlib
    from . import openrouter
    importlib.reload(openrouter)
    from .blackbox import ChatFormat, TokenMap, score_record
    from .engine import open_referee
    from .peer import logprob_alignment, self_consistency
    from .report import endpoint_summary
    prompts = [p["prompt"] if isinstance(p, dict) else p for p in json.loads(Path(a.prompts).read_text())][: a.n]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep = {"tag": "endpoint", "provider_name": a.base_url, "supported_parameters": ["top_logprobs"] if a.logprobs else []}
    raw_path = openrouter.collect_endpoint(a.model, ep, prompts, out_dir, max_tokens=a.max_tokens,
                                           reasoning={"effort": a.reasoning_effort} if a.reasoning_effort else {"enabled": False})
    if raw_path is None:
        sys.exit("spend budget reached before the endpoint was fully collected; nothing to audit")
    raw = openrouter.load(raw_path)
    eng = open_referee(a.referee)
    meta = eng.meta
    fmt = ChatFormat(kind=a.chat, template=meta.get("chat_template", ""), template_kwargs=json.loads(a.template_kwargs),
                     add_bos=bool(meta.get("add_bos")), bos=int(meta.get("bos", -1)))
    tmap = TokenMap(eng)
    scored = []
    for rec in raw:
        if rec.get("content"):
            s = score_record(eng, fmt, tmap, prompts[rec["prompt_idx"]], rec, "answer",
                             repair=rec["mode"] in ("greedy", "repeat"))  # dropped-token repair assumes greedy
            if s:
                scored.append(s)
    summ = endpoint_summary(scored, raw)
    g = summ["greedy"]
    out_obj = {"greedy_regret": g["regret"], "other_token_share": g["disagree"]["mean"],
               "sampled_fit": (summ.get("sample_answer") or {}).get("likelihood"),
               "pit": (summ.get("sample_answer") or {}).get("pit"),
               "logprob_self_consistency": self_consistency(raw), "logprob_alignment": logprob_alignment(raw),
               "integrity": summ["integrity"]}
    print(json.dumps(out_obj, indent=1, default=float))
    if getattr(a, "html", None):
        from .html_report import render_audit_html
        from .report import flags as report_flags
        html_str = render_audit_html(
            summ, scored,
            model=a.model,
            base_url=a.base_url,
            referee_desc=meta.get("desc") or a.referee,
            audit_flags=report_flags(summ, None),
        )
        Path(a.html).write_text(html_str, encoding="utf-8")
        print(f"Wrote interactive HTML audit report -> {a.html}")
    print("Compare greedy_regret with an honest machine scored the same way (see docs/black-box.md).")


def cmd_replay(a):
    """Verify a signed receipt + compact Merkle SpanProof (JSON or base64/binary LVM1) offline."""
    import base64
    from .merkle import SpanProof, unpack_span_proof, verify_span_proof
    from .receipt import Receipt, check_receipt_header
    from .sampling import SamplingSpec, choose

    raw = json.loads(Path(a.bundle).read_text())
    receipt = Receipt.from_dict(raw["receipt"])
    chk = check_receipt_header(receipt, pinned_key=a.key)
    problems = list(chk.problems)

    span_ok = None
    span_len = 0
    if "span_proof_b64" in raw:
        sp = unpack_span_proof(base64.b64decode(raw["span_proof_b64"]))
    elif "span_proof" in raw:
        sp = SpanProof.from_dict(raw["span_proof"])
    else:
        sp = None

    if sp is not None:
        if not receipt.steps_merkle_root:
            problems.append("receipt has no steps_merkle_root to verify span proof against")
            span_ok = False
        else:
            ok_m, msg_m = verify_span_proof(sp, receipt.steps_merkle_root, receipt.n_tokens)
            span_ok = ok_m
            span_len = len(sp.tokens)
            if not ok_m:
                problems.append(f"merkle span proof failed: {msg_m}")
            else:
                spec = SamplingSpec(**receipt.sampling)
                for j, (tok, top) in enumerate(zip(sp.tokens, sp.tops)):
                    exp_tok = choose(top, spec, receipt.client_nonce, sp.start + j)
                    if exp_tok != tok:
                        problems.append(f"sampling rule violation at step {sp.start + j}: got {tok}, expected {exp_tok}")
                        span_ok = False
                        break

    ok = len(problems) == 0
    print(json.dumps({
        "ok": ok,
        "provider_key": receipt.provider_key,
        "n_tokens": receipt.n_tokens,
        "steps_merkle_root": receipt.steps_merkle_root,
        "span_verified": span_ok,
        "span_tokens": span_len,
        "problems": problems,
    }, indent=1))
    sys.exit(0 if ok else 1)


def cmd_proxy(a):
    """Run a drop-in OpenAI-compatible local Verify-Before-Act HTTP guard proxy."""
    from .blackbox import ChatFormat
    from .engine import open_referee
    from .guard import RiskPolicy
    from .proxy import VerifyProxyEngine, make_proxy_server

    ref = open_referee(a.referee)
    meta = getattr(ref, "meta", {}) or {}
    fmt = ChatFormat(
        kind="jinja",
        template=meta.get("chat_template", ""),
        template_kwargs=json.loads(a.template_kwargs),
        add_bos=bool(meta.get("add_bos")),
        bos=int(meta.get("bos", -1)),
    ) if meta.get("chat_template") else None
    policy = RiskPolicy(
        max_unverified_value_usd=a.safe_value_usd,
        always_verify_action_patterns=not a.value_only,
    )
    tee_rims = [Path(p).read_bytes() for p in (getattr(a, "tee_rim", None) or [])]
    e2ee_client = None
    transport = None
    if getattr(a, "tee_e2ee", False):
        from .tee import TeeVerifyingClient
        e2ee_client = TeeVerifyingClient(
            a.upstream.rstrip("/").removesuffix("/v1"),
            expected_model_sha256=getattr(a, "tee_model_sha256", None),
        )
    elif getattr(a, "tesseract_tee", False):
        from .tesseract_bridge import TesseractConfidentialTransport
        transport = TesseractConfidentialTransport(
            a.upstream.rstrip("/").removesuffix("/v1"),
            api_key=a.api_key or os.environ.get("TESSERACT_API_KEY") or "",
            require_tee=True,
            require_gpu_binding=bool(getattr(a, "require_gpu_binding", False)),
        )
    eng = VerifyProxyEngine(
        a.upstream,
        ref,
        api_key=a.api_key or os.environ.get("LLMVERIFY_API_KEY") or os.environ.get("OPENROUTER_API_KEY"),
        risk_policy=policy,
        max_mean_regret=a.max_regret,
        max_token_regret=a.max_token_regret,
        always_verify=a.always_verify,
        background_sample_rate=a.bg_rate,
        chat_format=fmt,
        upstream_transport=transport,
        tee_attestation_url=getattr(a, "tee_attestation_url", None),
        require_gpu_binding=bool(getattr(a, "require_gpu_binding", False)),
        tee_expected_report_data=getattr(a, "tee_expected_report_data", None),
        tee_nonce_param=getattr(a, "tee_nonce_param", None),
        tee_rim_xmls=tee_rims or None,
        tee_ttl_s=float(getattr(a, "tee_ttl", 300.0)),
        tee_e2ee_client=e2ee_client,
    )
    srv = make_proxy_server(eng, host=a.host, port=a.port)
    print(
        f"llmverify proxy listening on http://{a.host}:{a.port}/v1 -> {a.upstream} "
        f"(referee={a.referee}, max_regret={a.max_regret}, max_token_regret={a.max_token_regret})",
        flush=True,
    )
    srv.serve_forever()


def cmd_doctor(_a):
    import platform
    import shutil
    import subprocess
    checks = []
    checks.append(("python", True, platform.python_version()))
    for pkg in ("numpy", "cryptography", "jinja2"):
        try:
            mod = __import__(pkg)
            checks.append((f"pkg:{pkg}", True, getattr(mod, "__version__", "installed")))
        except ImportError:
            checks.append((f"pkg:{pkg}", False, "missing (pip install -e .)"))
    repo_root = Path(__file__).resolve().parents[1]
    lv_candidates = [
        repo_root / "engine" / "build" / "lv-engine",
        repo_root / "engine" / "lv-engine",
        Path(shutil.which("lv-engine")) if shutil.which("lv-engine") else None,
    ]
    lv_found = next((str(p) for p in lv_candidates if p is not None and p.exists()), None)
    checks.append(("lv-engine", lv_found is not None, lv_found or "not built yet (optional for ToyLM/demo; build via cmake -S engine -B engine/build)"))
    gpu = None
    if shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=5).strip().splitlines()[0]
        except Exception:
            gpu = None
    elif platform.system() == "Darwin":
        gpu = "Apple Metal"
    checks.append(("gpu", gpu is not None, gpu or "none detected (CPU/remote SSH referee still works)"))
    or_key = bool(os.environ.get("OPENROUTER_API_KEY") or (Path.home() / ".config" / "openrouter" / "api-key").exists())
    checks.append(("openrouter-key", or_key, "configured" if or_key else "not set (only needed for OpenRouter audits)"))
    try:
        from . import gpu_attest, nitro_attest, tdx_attest, tee, xray  # noqa: F401
        checks.append(("tee-verifiers", True, "4/4 offline zero-oracle roots ready (SEV-SNP, TDX v4/v5, NVIDIA SPDM+RIM, AWS Nitro)"))
    except Exception as exc:
        checks.append(("tee-verifiers", False, f"import error: {exc}"))
    tsm_avail = Path("/sys/kernel/config/tsm/report").is_dir()
    checks.append(("configfs-tsm", tsm_avail, "/sys/kernel/config/tsm/report active (enclave host)" if tsm_avail else "not present (normal on non-TEE workstation)"))
    if getattr(_a, "json", False):
        print(json.dumps({
            "ok": all(ok for name, ok, _ in checks if name not in ("lv-engine", "gpu", "openrouter-key", "configfs-tsm")),
            "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
        }, indent=2))
        return
    for name, ok, detail in checks:
        tag = "OK  " if ok else "INFO" if name in ("lv-engine", "gpu", "openrouter-key", "configfs-tsm") else "FAIL"
        print(f"[{tag}] {name:16s} {detail}")
    print("\nTry: llmverify demo | llmverify gauntlet | llmverify xray <file|url> | pytest -q")


def cmd_demo(_a):
    import random
    import time
    from .attacks import ExactSpeculative, LossySpeculative, SamplerSkew, SwapModel, ToolHistoryTamper
    from .audit import Ledger, audit_trace
    from .merkle import build_root_and_span_proof, pack_span_proof, unpack_span_proof, verify_span_proof
    from .provider import VerifiableProvider
    from .receipt import Signer, check_receipt
    from .sampling import SamplingSpec
    from .stats import ChangepointEProcess, TailSpikeEProcess
    from .toy import ToyLM

    t0 = time.perf_counter()
    target = ToyLM(weights_seed=1, machine=0, hw_noise=0.0)
    other_hw = ToyLM(weights_seed=1, machine=7, hw_noise=0.015)
    cheap = ToyLM(weights_seed=2, machine=0, hw_noise=0.0)
    signer = Signer()
    info = {"name": "toy-demo"}
    spec_g = SamplingSpec(mode="greedy")
    spec_s = SamplingSpec(mode="gumbel", temperature=1.0, top_k=20, seed=17)
    prompts = [[(i * 13 + j * 7) % 60 + 2 for j in range(10)] for i in range(24)]

    def eval_provider(prov, spec, tol_regret=0.01, tol_wgap=0.12):
        led = Ledger("demo", tolerances={"regret": tol_regret, "wgap": tol_wgap}, alpha=1e-3)
        exact_ok = True
        for i, p in enumerate(prompts):
            g = prov.generate(p, spec, max_tokens=20, client_nonce=f"d-{i}")
            chk = check_receipt(g.receipt, g.trace, expected_prompt_ids=p, expected_spec=spec, pinned_key=signer.public_hex)
            if not chk.ok:
                exact_ok = False
                led.add_failure("; ".join(chk.problems))
            else:
                led.add(audit_trace(target, g.trace, spec, g.receipt.client_nonce))
        v = led.verdict()
        return exact_ok, v["status"], v["means"]["regret"], v["means"]["wgap"]

    rows = [
        ("Honest (other GPU noise)", *eval_provider(VerifiableProvider(other_hw, signer, info), spec_g)),
        ("Lossless ExactSpeculative", *eval_provider(ExactSpeculative(cheap, target, signer, info, k_draft=4), spec_s)),
        ("SwapModel (wrong weights)", *eval_provider(SwapModel(cheap, signer, info), spec_g)),
        ("ToolHistoryTamper (turn-2)", *eval_provider(
            ToolHistoryTamper(target, signer, info, lambda pids: list(pids[:-2]) + [((pids[-2] + 17) % 60) + 2, ((pids[-1] + 29) % 60) + 2]),
            spec_g,
        )),
        ("SamplerSkew (temp/top-k)", *eval_provider(SamplerSkew(target, signer, info, temp_scale=0.35, effective_top_k=3), spec_s)),
        ("LossySpeculative (cheat)", *eval_provider(LossySpeculative(cheap, target, signer, info, k_draft=4, relax_rank=8, relax_gap=2.5), spec_s)),
    ]

    print("=== llmverify zero-GPU demo (ToyLM) ===")
    print(f"{'Scenario':29s} | {'Exact':5s} | {'Verdict':7s} | {'Regret':8s} | {'WGap':8s}")
    print("-" * 70)
    for name, ex, st, reg, wg in rows:
        print(f"{name:29s} | {'PASS' if ex else 'FAIL':5s} | {st:7s} | {reg or 0.0:8.4f} | {wg or 0.0:8.4f}")

    # Delayed-onset sleeper (ChangepointEProcess) & 5% sporadic cheater (TailSpikeEProcess)
    cp = ChangepointEProcess(tau=0.05, upper=5.0)
    for _ in range(5000):
        cp.update(0.005)
    caught_cp = next((t for t in range(1, 500) if (cp.update(0.25) and cp.p_value() <= 1e-3)), None)
    rng = random.Random(42)
    ts = TailSpikeEProcess(cutoff=0.25, p0=1e-3)
    caught_ts = next((s for s in range(1, 400) if (ts.update(1.2 if rng.random() < 0.05 else 0.002) and ts.p_value() <= 1e-3)), None)

    # Compact binary LVM1 Merkle span proof roundtrip
    sample_g = VerifiableProvider(target, signer, info).generate(prompts[0], spec_g, max_tokens=32, client_nonce="merkle-0")
    root, sp = build_root_and_span_proof(sample_g.trace.tokens, sample_g.trace.tops, 24, 32)
    blob = pack_span_proof(sp)
    sp_rt = unpack_span_proof(blob)
    ok_m, _ = verify_span_proof(sp_rt, root, len(sample_g.trace.tokens))

    elapsed = time.perf_counter() - t0
    print("-" * 70)
    print(f"Delayed-onset sleeper (5,000 honest -> 0.25 nat):  caught in {caught_cp} tokens  (ChangepointEProcess)")
    print(f"Sporadic 5% part-time cheater:                     caught in {caught_ts} spans   (TailSpikeEProcess)")
    print(f"Compact binary Merkle SpanProof (8/32 tokens):     {len(blob)} bytes (LVM1+zlib, verified={ok_m})")
    print(f"Completed in {elapsed:.2f}s (no GPU required). See docs/soundness.md for guarantees.")
    if getattr(_a, "html", None):
        from .html_report import render_demo_html
        Path(_a.html).write_text(
            render_demo_html(
                rows,
                sleeper_tokens=caught_cp,
                sporadic_spans=caught_ts,
                merkle_bytes=len(blob),
                elapsed_s=elapsed,
            ),
            encoding="utf-8",
        )
        print(f"Wrote interactive HTML showcase -> {_a.html}")


def cmd_xray(a):
    from .xray import xray_attestation, xray_url
    rim_xmls = [Path(p).read_bytes() for p in (a.rim or [])]
    target = a.target
    exp_pcrs = {0: a.expected_pcr0} if getattr(a, "expected_pcr0", None) else None
    if target.startswith(("http://", "https://")):
        rep = xray_url(
            target,
            timeout=a.timeout,
            allow_debug=a.allow_debug,
            require_gpu_binding=a.require_gpu_binding,
            expected_nonce=a.expected_nonce,
            fresh_nonce_param=getattr(a, "fresh_nonce_param", None),
            expected_report_data=a.expected_report_data,
            expected_mrtd=getattr(a, "expected_mrtd", None),
            expected_rtmr3=getattr(a, "expected_rtmr3", None),
            expected_measurement=getattr(a, "expected_measurement", None),
            expected_pcrs=exp_pcrs,
            manifest=getattr(a, "manifest", None),
            rim_xmls=rim_xmls or None,
        )
    else:
        raw = sys.stdin.buffer.read() if target == "-" else Path(target).read_bytes()
        rep = xray_attestation(
            raw,
            source="stdin" if target == "-" else target,
            allow_debug=a.allow_debug,
            require_gpu_binding=a.require_gpu_binding,
            expected_nonce=a.expected_nonce,
            expected_report_data=a.expected_report_data,
            expected_mrtd=getattr(a, "expected_mrtd", None),
            expected_rtmr3=getattr(a, "expected_rtmr3", None),
            expected_measurement=getattr(a, "expected_measurement", None),
            expected_pcrs=exp_pcrs,
            manifest=getattr(a, "manifest", None),
            rim_xmls=rim_xmls or None,
        )
    if getattr(a, "html", None):
        from .html_report import render_xray_html
        Path(a.html).write_text(render_xray_html(rep), encoding="utf-8")
    if a.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(rep.format_passport())
        if getattr(a, "html", None):
            print(f"Wrote interactive Hardware X-Ray Passport -> {a.html}")
    sys.exit(0 if rep.ok else 1)


def cmd_gauntlet(a):
    from .gauntlet import run_gauntlet
    rep = run_gauntlet(Path(a.fixtures) if a.fixtures else None)
    if getattr(a, "html", None):
        from .html_report import render_gauntlet_html
        Path(a.html).write_text(render_gauntlet_html(rep), encoding="utf-8")
    if a.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(rep.summary())
        if getattr(a, "html", None):
            print(f"Wrote interactive Gauntlet Scorecard -> {a.html}")
    sys.exit(0 if rep.ok else 1)


def cmd_privacy(args):
    from .forensics import check_engine_privacy_config

    env_map: dict[str, str] = {}
    for item in args.env or []:
        if "=" in item:
            k, v = item.split("=", 1)
            env_map[k] = v
    argv = list(args.flags or [])
    if argv and argv[0] == "--":
        argv = argv[1:]
    res = check_engine_privacy_config(
        args.engine,
        argv,
        env=env_map,
        cache_prompt=bool(args.cache_prompt),
        multi_tenant=not bool(args.single_tenant),
    )
    payload = {
        "ok": res.ok,
        "engine": res.engine,
        "policy_sha256": res.policy_sha256,
        "log_leak_risks": list(res.log_leak_risks),
        "kv_bleed_risks": list(res.kv_bleed_risks),
        "problems": list(res.problems),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        badge = "PASS" if res.ok else "FAIL"
        print(f"[{badge}] engine={res.engine} policy_sha256={res.policy_sha256}")
        for p in res.problems:
            print(f"  ERR: {p}")
    sys.exit(0 if res.ok else 1)


def cmd_measure(a):
    from .measure import (
        EnclaveManifest,
        TdxSection,
        compute_file_merkle_root,
        compute_nitro_eif_pcrs,
        compute_snp_image_launch_digest,
        compute_tdx_mrtd,
        replay_rtmr,
    )

    weights_merkle = None
    weights_sha256 = None
    if getattr(a, "weights", None):
        weights_merkle, weights_sha256, _ = compute_file_merkle_root(a.weights)

    if a.silicon == "tdx":
        fw = Path(a.firmware).read_bytes()
        gpa = int(a.base_gpa, 0)
        mrtd_hex = compute_tdx_mrtd([TdxSection(gpa=gpa, data=fw, extend=True)]).hex()
        rtmr_events = [{"event": ev} for ev in (a.rtmr_event or [])]
        if weights_merkle:
            rtmr_events.append({"name": "weights_merkle_root", "value": weights_merkle})
        rtmr3_hex = replay_rtmr(rtmr_events).hex() if rtmr_events else None
        manifest = EnclaveManifest(
            silicon="intel_tdx",
            expected_mrtd=mrtd_hex,
            expected_rtmr3=rtmr3_hex,
            weights_sha256=weights_sha256,
            weights_merkle_root=weights_merkle,
            source_repo=a.source_repo or "",
            git_commit=a.git_commit or "",
            rtmr_events=rtmr_events,
        )
    elif a.silicon == "snp":
        fw = Path(a.firmware).read_bytes()
        gpa = int(a.base_gpa, 0)
        meas_hex = compute_snp_image_launch_digest(fw, base_gpa=gpa).hex()
        manifest = EnclaveManifest(
            silicon="amd_sev_snp",
            expected_measurement=meas_hex,
            weights_sha256=weights_sha256,
            weights_merkle_root=weights_merkle,
            source_repo=a.source_repo or "",
            git_commit=a.git_commit or "",
        )
    elif a.silicon == "nitro":
        kernel_b = Path(a.kernel).read_bytes()
        ramdisks = [Path(p).read_bytes() for p in (a.ramdisk or [])]
        pcrs = compute_nitro_eif_pcrs(
            kernel_b,
            ramdisks,
            cmdline=(a.cmdline or "").encode("utf-8"),
        )
        manifest = EnclaveManifest(
            silicon="aws_nitro",
            expected_pcr0=pcrs[0],
            expected_pcrs=pcrs,
            weights_sha256=weights_sha256,
            weights_merkle_root=weights_merkle,
            source_repo=a.source_repo or "",
            git_commit=a.git_commit or "",
        )
    else:
        sys.exit(f"unsupported silicon target: {a.silicon}")

    out_dict = manifest.to_dict()
    out_dict["manifest_sha256"] = manifest.manifest_sha256()
    if getattr(a, "manifest_out", None):
        Path(a.manifest_out).write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out_dict, indent=2))
    sys.exit(0)


def cmd_vision_canary(a):
    from .vision_canary import analyze_vision_receipts, probe_vision_endpoint

    if getattr(a, "from_receipts", None):
        rep = analyze_vision_receipts(a.from_receipts)
    else:
        if not a.base_url or not a.model:
            sys.exit("provide either --from-receipts <file.json> or both --base-url and --model")
        api_key = a.api_key or os.environ.get("LLMVERIFY_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
        rep = probe_vision_endpoint(
            a.base_url,
            a.model,
            api_key=api_key,
            provider_label=a.provider or "",
            probe_max_images=bool(a.probe_max_images),
            max_images_upper=int(a.max_images_upper),
            timeout=float(a.timeout),
        )
    if a.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(rep.summary())
    sys.exit(0 if rep.ok else 1)


def cmd_eval_model(a):
    from .consensus import analyze_provider_consensus, diff_eval_reports, load_raw_dir
    from .html_report import render_consensus_html

    if getattr(a, "raw_dir", None):
        raw_dir = Path(a.raw_dir)
        model = a.model or raw_dir.name.replace("__", "/")
        raw_map = load_raw_dir(raw_dir)
        source = str(raw_dir)
    else:
        if not a.model:
            sys.exit("provide either --raw-dir <dir> (offline) or --model <openrouter-id> (live)")
        from . import openrouter
        prompts_path = Path(a.prompts)
        prompts = [p["prompt"] if isinstance(p, dict) else p for p in json.loads(prompts_path.read_text())][: a.n]
        only = [s.strip() for s in a.only.split(",") if s.strip()] if getattr(a, "only", None) else None
        out_root = Path(a.raw_out)
        reasoning = {"effort": a.reasoning_effort} if getattr(a, "reasoning_effort", None) else {"enabled": False}
        collected_dir = openrouter.collect(
            a.model,
            prompts,
            out_root,
            workers=int(a.workers),
            only=only,
            modes=("greedy", "sample", "repeat"),
            max_tokens=int(a.max_tokens),
            reasoning=reasoning,
            budget_usd=float(a.budget_usd),
        )
        model = a.model
        raw_map = load_raw_dir(collected_dir)
        source = str(collected_dir)

    rep = analyze_provider_consensus(
        raw_map,
        model=model,
        source=source,
        anchor=getattr(a, "anchor", None),
        include_local=bool(getattr(a, "include_local", False)),
    )
    diff_obj = None
    if getattr(a, "compare_with", None):
        diff_obj = diff_eval_reports(a.compare_with, rep.to_dict())

    payload = rep.to_dict()
    if diff_obj is not None:
        payload["diff"] = diff_obj
    if getattr(a, "out", None):
        Path(a.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if getattr(a, "html", None):
        Path(a.html).write_text(render_consensus_html(rep, diff=diff_obj), encoding="utf-8")
    if a.json:
        print(json.dumps(payload, indent=2))
    else:
        print(rep.summary())
        if diff_obj is not None:
            print(f"\n--- Drift Diff vs {diff_obj['old']} ---")
            if not diff_obj["has_changes"]:
                print("  No significant endpoint drift detected.")
            for r in diff_obj["regressions"]:
                print(f"  [REGRESSION] {r}")
            for imp in diff_obj["improvements"]:
                print(f"  [IMPROVED]   {imp}")
            for add in diff_obj["added_endpoints"]:
                print(f"  [ADDED]      {add}")
            for rem in diff_obj["removed_endpoints"]:
                print(f"  [REMOVED]    {rem}")
        if getattr(a, "html", None):
            print(f"\nWrote interactive HTML Provider Consensus Scorecard -> {a.html}")
    bad = any(e.verdict in ("CONSENSUS_OUTLIER", "INVARIANT_FAIL") for e in rep.endpoints.values())
    sys.exit(1 if (bad and getattr(a, "strict", False)) else 0)


def cmd_diff(a):
    from .consensus import diff_eval_reports

    res = diff_eval_reports(a.old, a.new)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"=== Drift Diff: {res['model']} ({res['old']} -> {res['new']}) ===")
        if not res["has_changes"]:
            print("  No significant endpoint drift detected.")
        for r in res["regressions"]:
            print(f"  [REGRESSION] {r}")
        for imp in res["improvements"]:
            print(f"  [IMPROVED]   {imp}")
        for add in res["added_endpoints"]:
            print(f"  [ADDED]      {add}")
        for rem in res["removed_endpoints"]:
            print(f"  [REMOVED]    {rem}")
        for tag, notes in res["changes"].items():
            print(f"  {tag}: {'; '.join(notes)}")
    sys.exit(1 if (res["regressions"] and getattr(a, "fail_on_regression", False)) else 0)


def cmd_catalog(a):
    from .suite import list_catalog

    items = list_catalog()
    if a.tier:
        items = [p for p in items if p["tier"].upper() == a.tier.upper()]
    if a.json:
        print(json.dumps({"schema": "llmverify-probe-catalog-v1", "count": len(items), "probes": items}, indent=2))
        return
    print(f"=== llmverify Probe Catalog ({len(items)} probes) ===")
    for p in items:
        req = ",".join(p["requires"]) or "none"
        print(f"  [Tier {p['tier']}] {p['id']:22s} ({p['category']:11s} | cost={p['cost_class']:9s} | req={req})")
        print(f"           proves: {p['proves']}")
        print(f"           limits: {p['does_not_prove']}")


def _print_suite_summary(rep: dict):
    s = rep.get("summary") or {}
    print(f"\n=== Live Audit Suite: {rep['model']} [{rep['epistemic_tier']}] ===")
    print(f"  Endpoints: {s.get('total_endpoints', 0)} ({s.get('pass', 0)} PASS, {s.get('warn', 0)} WARN, {s.get('fail', 0)} FAIL, {s.get('error', 0)} ERR) | Cost: ${rep.get('cost_usd', 0):.4f}")
    if rep.get("referee"):
        print(f"  Referee:   {rep['referee'].get('spec')}")
    for ep in rep.get("endpoints") or []:
        badge = " [LOCAL]" if ep.get("is_local_baseline") else ""
        fl = f"  flags={','.join(ep['flags'])}" if ep.get("flags") else ""
        ref_p = (ep.get("probes") or {}).get("local_referee")
        ref_s = f" | {ref_p['summary']}" if ref_p and ref_p.get("status") != "SKIP" else ""
        print(f"  {ep['overall_status']:5s}  {ep['tag'].replace('__', '/'):30s} quant={str(ep.get('quantization')):8s}{ref_s}{fl}{badge}")
    incs = rep.get("incidents") or []
    if incs:
        print(f"\n  Active Incidents ({len(incs)}):")
        for inc in incs[:20]:
            print(f"    [{inc['status']}] {inc['endpoint'].replace('__', '/')} · {inc['probe_id']} (Tier {inc['tier']}): {inc['summary']}")


def cmd_suite(a):
    from .live_html import render_suite_html
    from .suite import analyze_saved_suite, run_live_suite

    tkw = json.loads(a.template_kwargs) if getattr(a, "template_kwargs", None) else {}
    if getattr(a, "raw_dir", None):
        rep = analyze_saved_suite(
            Path(a.raw_dir),
            model=getattr(a, "model", None),
            prompts_path=Path(a.prompts) if getattr(a, "prompts", None) else None,
            referee_spec=getattr(a, "referee", None),
            referee_chat=a.chat,
            referee_template_kwargs=tkw,
            referee_gen_suffix=getattr(a, "gen_suffix", "") or "",
            referee_n=int(a.referee_n),
            referee_max_tokens=int(a.referee_max_tokens),
            anchor=getattr(a, "anchor", None),
        )
    else:
        if not getattr(a, "model", None):
            sys.exit("provide either --model <openrouter-id> (live) or --raw-dir <dir> (offline)")
        only = [s.strip() for s in a.only.split(",") if s.strip()] if getattr(a, "only", None) else None
        probes = [s.strip() for s in a.probes.split(",") if s.strip()] if a.probes and a.probes.lower() != "none" else []
        baselines = {}
        for item in getattr(a, "local_baseline", None) or []:
            if "=" not in item:
                sys.exit(f"--local-baseline expects LABEL=URL, got: {item}")
            lbl, url = item.split("=", 1)
            baselines[lbl.strip()] = url.strip()
        rep = run_live_suite(
            a.model,
            raw_out=Path(a.raw_out),
            prompts_path=Path(a.prompts) if getattr(a, "prompts", None) else None,
            n_prompts=int(a.n),
            max_tokens=int(a.max_tokens),
            rotate_prompts=bool(a.rotate_prompts),
            prompt_seed=getattr(a, "prompt_seed", None),
            only=only,
            workers=int(a.workers),
            budget_usd=float(a.budget_usd),
            active_probes=probes,
            cold_context_records=int(a.cold_context_records),
            reasoning_effort=getattr(a, "reasoning_effort", None),
            referee_spec=getattr(a, "referee", None),
            referee_chat=a.chat,
            referee_template_kwargs=tkw,
            referee_gen_suffix=getattr(a, "gen_suffix", "") or "",
            referee_n=int(a.referee_n),
            referee_max_tokens=int(a.referee_max_tokens),
            local_baselines=baselines or None,
            anchor=getattr(a, "anchor", None),
        )

    if getattr(a, "out", None):
        out_p = Path(a.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if getattr(a, "html", None):
        html_p = Path(a.html)
        html_p.parent.mkdir(parents=True, exist_ok=True)
        html_p.write_text(render_suite_html(rep), encoding="utf-8")
    if a.json:
        print(json.dumps(rep, indent=2))
    else:
        _print_suite_summary(rep)
        if getattr(a, "html", None):
            print(f"\nWrote interactive Live Audit Scorecard -> {a.html}")
    bad = int((rep.get("summary") or {}).get("fail") or 0) > 0
    sys.exit(1 if (bad and getattr(a, "strict", False)) else 0)


def cmd_live_site(a):
    from .live_html import render_live_hub_html
    from .suite import SUITE_SCHEMA, build_hub_index, check_live_hub_invariants, regrade_saved_report, update_timeseries

    in_dir = Path(a.reports_dir)
    regrade_root = Path(a.regrade_raw_root) if getattr(a, "regrade_raw_root", None) else None
    reports = []
    for p in sorted(in_dir.glob("*.json")):
        if p.name in ("index.json", "timeseries.json"):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and d.get("schema") == SUITE_SCHEMA:
            if regrade_root is not None:
                cands = sorted(regrade_root.glob(f"*/{p.stem}"))
                if cands:
                    d = regrade_saved_report(p, cands[-1])
                    p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
            reports.append(d)
    if not reports:
        sys.exit(f"no {SUITE_SCHEMA} JSON reports found in {in_dir}")
    # Order Tier C local-referee reports first, then alphabetical by model
    reports.sort(key=lambda r: (0 if r.get("epistemic_tier") == "local_referee" else 1, str(r.get("model") or "")))
    idx = build_hub_index(reports)

    ts_path = Path(a.timeseries) if getattr(a, "timeseries", None) else (in_dir / "timeseries.json")
    existing_ts = None
    if ts_path.exists():
        try:
            existing_ts = json.loads(ts_path.read_text(encoding="utf-8"))
        except Exception:
            existing_ts = None
    ts_data = update_timeseries(reports, existing=existing_ts)
    violations = check_live_hub_invariants(reports, timeseries=ts_data)
    if violations:
        print(f"Live Hub invariant warnings ({len(violations)}):", file=sys.stderr)
        for v in violations[:20]:
            print(f"  - {v}", file=sys.stderr)
        if getattr(a, "strict_invariants", False):
            sys.exit(1)
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    ts_path.write_text(json.dumps(ts_data, indent=2) + "\n", encoding="utf-8")

    out_html = Path(a.html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(
        render_live_hub_html(
            reports,
            title=a.title,
            zoan_nav=bool(getattr(a, "zoan_nav", False)),
            json_feed_href=getattr(a, "feed_href", "") or "",
            timeseries=ts_data,
        ),
        encoding="utf-8",
    )
    idx_path = Path(a.index_out) if getattr(a, "index_out", None) else (in_dir / "index.json")
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    print(f"Built Live Audit Hub ({len(reports)} models, {idx['incidents_high']} high / {idx['incidents_medium']} medium incidents, {len(ts_data['events'])} drift events)")
    print(f"  HTML:       {out_html}")
    print(f"  Index:      {idx_path}")
    print(f"  Timeseries: {ts_path}")


def cmd_detective(a):
    """Generate a zero-cost Layer 2 Detective Triage Brief from a Layer 1 suite JSON report."""
    from .detective import format_detective_brief_markdown, generate_detective_brief

    rep = json.loads(Path(a.report).read_text(encoding="utf-8"))
    raw_dir = Path(a.raw_dir) if getattr(a, "raw_dir", None) else None
    brief = generate_detective_brief(rep, raw_dir=raw_dir)
    if a.out:
        out_p = Path(a.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(brief, indent=2) + "\n", encoding="utf-8")
    if a.json:
        print(json.dumps(brief, indent=2))
    else:
        print(format_detective_brief_markdown(brief))


def cmd_audit_trace(a):
    """Teacher-force a random sample of real multi-turn OpenAI-format logs on a local referee GPU."""
    from .detective import audit_production_trace

    tkw = json.loads(a.template_kwargs) if getattr(a, "template_kwargs", None) else {}
    res = audit_production_trace(
        Path(a.trace),
        a.referee,
        chat=a.chat,
        template_kwargs=tkw,
        max_turns=a.n,
        max_tokens=a.max_tokens,
        seed=a.seed,
    )
    if a.out:
        out_p = Path(a.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    if a.strict and res.get("status") == "FAIL":
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(prog="llmverify")
    sub = ap.add_subparsers(dest="cmd", required=True)
    dm = sub.add_parser("demo", help="2-second zero-GPU showcase of attacks, detectors, and Merkle span proofs")
    dm.add_argument("--html", help="optional path to write a standalone interactive HTML showcase report")
    dm.set_defaults(fn=cmd_demo)
    dr = sub.add_parser("doctor", help="check local Python deps, GPU, lv-engine binary, 4-root TEE verifiers, and API key readiness")
    dr.add_argument("--json", action="store_true", help="emit machine-readable JSON readiness report")
    dr.set_defaults(fn=cmd_doctor)
    k = sub.add_parser("keygen")
    k.add_argument("--out", default="provider.key")
    k.set_defaults(fn=cmd_keygen)
    s = sub.add_parser("serve")
    s.add_argument("--model", help="GGUF path (also hashed for the model claim)")
    s.add_argument("--engine", help="full lv-engine command line instead of --model")
    s.add_argument("--upstream", help="base URL of a llama-server with the llmverify patch (docs/llama-server.md)")
    s.add_argument("--eos", help="end-of-generation token ids as a JSON list (with --upstream; default: the server's eos)")
    s.add_argument("--vllm-model", help="with --upstream: the upstream is vLLM serving this model (docs/vllm.md)")
    s.add_argument("--sglang-model", help="with --upstream: the upstream is SGLang serving this model (docs/sglang.md)")
    s.add_argument("--sglang-trace-dir", help="with --sglang-model: shared tmpfs dir for decode-time top-20 traces")
    s.add_argument("--mlx-model", help="serve directly on Apple Silicon MLX via mlx-lm (docs/mlx.md)")
    s.add_argument("--tokenizer", help="with --vllm-model/--sglang-model: Hugging Face tokenizer (default: the model name)")
    s.add_argument("--lv-engine", default="engine/build/lv-engine")
    s.add_argument("--ctx", type=int, default=8192, help="context per request")
    s.add_argument("--parallel", type=int, default=8, help="requests generated together in one batch")
    s.add_argument("--static-batches", action="store_true",
                   help="collect-then-generate batches instead of continuous batching")
    s.add_argument("--name", required=True)
    s.add_argument("--weights-sha256")
    s.add_argument("--key", default="provider.key")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8090)
    s.add_argument("--template-kwargs", default="{}")
    s.set_defaults(fn=cmd_serve)
    v = sub.add_parser("verify")
    v.add_argument("reply", help="JSON file: a chat completion with a verification object, or {receipt, trace}")
    v.add_argument("--key", help="pinned provider public key (hex)")
    v.add_argument("--referee", help="lv-engine command line or http:// llama-server/vLLM URL to audit the reply on")
    v.set_defaults(fn=cmd_verify)
    rp = sub.add_parser("replay", help="verify a signed receipt + compact Merkle SpanProof offline")
    rp.add_argument("bundle", help="JSON file containing {receipt, span_proof | span_proof_b64}")
    rp.add_argument("--key", help="pinned provider public key (hex)")
    rp.set_defaults(fn=cmd_replay)
    px = sub.add_parser("proxy", help="drop-in OpenAI-compatible Verify-Before-Act HTTP guard proxy")
    px.add_argument("--upstream", required=True, help="upstream OpenAI-compatible base URL, e.g. https://host/v1")
    px.add_argument("--referee", required=True, help="lv-engine command line or http:// llama-server/vLLM URL")
    px.add_argument("--api-key", help="optional upstream Bearer token (defaults to LLMVERIFY_API_KEY / OPENROUTER_API_KEY)")
    px.add_argument("--host", default="127.0.0.1")
    px.add_argument("--port", type=int, default=8099)
    px.add_argument("--max-regret", type=float, default=0.08, help="block high-stakes reply if mean regret exceeds this")
    px.add_argument("--max-token-regret", type=float, default=2.0, help="block high-stakes reply if any token regret exceeds this")
    px.add_argument("--safe-value-usd", type=float, default=25.0, help="escalate when X-LLMVerify-Value-USD exceeds this")
    px.add_argument("--value-only", action="store_true", help="only escalate by value-at-risk header, not regex action patterns")
    px.add_argument("--always-verify", action="store_true", help="synchronously verify every completion")
    px.add_argument("--bg-rate", type=float, default=0.05, help="background audit probability for deferred turns")
    px.add_argument("--tee-attestation-url", help="upstream TEE attestation URL to X-Ray offline before forwarding prompts")
    px.add_argument("--require-gpu-binding", action="store_true",
                    help="fail closed (HTTP 503) if dual CPU+GPU upstream fails CPU<->GPU nonce binding")
    px.add_argument("--tee-expected-report-data", help="expected 64-byte hex CPU TEE report_data pin")
    px.add_argument("--tee-nonce-param", help="query param name for fresh 32B challenge nonce (e.g. 'nonce') to defeat quote replay")
    px.add_argument("--tee-rim", action="append", help="path to signed NVIDIA CoRIM/SWID XML file (repeatable)")
    px.add_argument("--tee-ttl", type=float, default=300.0, help="seconds to cache a passing TEE X-Ray result")
    px.add_argument("--tee-e2ee", action="store_true",
                    help="tunnel OpenAI requests over X25519+ChaCha20-Poly1305 E2EE to a zero-KMS llmverify TEE enclave")
    px.add_argument("--tee-model-sha256", help="with --tee-e2ee: pin expected GGUF model SHA-256 in hardware report_data")
    px.add_argument("--tesseract-tee", action="store_true",
                    help="route over tesseract-e2e-v1 to a Confidential TEE Tesseract worker verified offline via xray")
    px.add_argument("--template-kwargs", default="{}")
    px.set_defaults(fn=cmd_proxy)
    au = sub.add_parser("audit")
    au.add_argument("--base-url", required=True, help="OpenAI-compatible base, e.g. https://host/v1")
    au.add_argument("--model", required=True, help="model name the endpoint expects")
    au.add_argument("--api-key")
    au.add_argument("--referee", required=True, help="lv-engine command line or http:// llama-server/vLLM URL")
    au.add_argument("--chat", default="jinja", choices=["jinja", "harmony"])
    au.add_argument("--template-kwargs", default="{}")
    au.add_argument("--reasoning-effort")
    au.add_argument("--logprobs", action="store_true", help="the endpoint supports top_logprobs")
    au.add_argument("--prompts", default=str(Path(__file__).resolve().parents[1] / "prompts" / "general.json"))
    au.add_argument("--n", type=int, default=24)
    au.add_argument("--max-tokens", type=int, default=256)
    au.add_argument("--out", default="audit-out")
    au.add_argument("--html", help="optional path to write a standalone interactive HTML audit scorecard")
    au.set_defaults(fn=cmd_audit)
    xr = sub.add_parser("xray", help="zero-oracle offline 4-root TEE attestation X-Ray (file, '-' for stdin, or https:// URL)")
    xr.add_argument("target", help="path to attestation blob/JSON, '-' for stdin, or live https:// attestation URL")
    xr.add_argument("--expected-nonce", help="expected GPU/Nitro challenge nonce (hex)")
    xr.add_argument("--fresh-nonce-param", help="for URL targets: append ?PARAM=<fresh_32B_hex> and enforce freshness")
    xr.add_argument("--expected-report-data", help="expected 64-byte CPU TEE report_data (hex)")
    xr.add_argument("--expected-mrtd", help="expected 48-byte Intel TDX MRTD enclave measurement (hex)")
    xr.add_argument("--expected-rtmr3", help="expected 48-byte Intel TDX RTMR3 runtime measurement (hex)")
    xr.add_argument("--expected-measurement", help="expected 48-byte AMD SEV-SNP LAUNCH_DIGEST measurement (hex)")
    xr.add_argument("--expected-pcr0", help="expected 48-byte AWS Nitro PCR0 enclave image hash (hex)")
    xr.add_argument("--manifest", help="path to reproducible llmverify-enclave-manifest-v1 JSON file")
    xr.add_argument("--rim", action="append", help="path to signed NVIDIA CoRIM/SWID XML file (repeatable)")
    xr.add_argument("--allow-debug", action="store_true", help="allow DEBUG enclaves (default: fail closed)")
    xr.add_argument("--require-gpu-binding", action="store_true",
                    help="fail closed on dual CPU+GPU reports unless CPU report_data binds the GPU SPDM nonce")
    xr.add_argument("--timeout", type=float, default=12.0, help="HTTP fetch timeout in seconds for URL targets")
    xr.add_argument("--html", help="optional path to write a standalone interactive HTML Hardware X-Ray Passport")
    xr.add_argument("--json", action="store_true", help="emit machine-readable JSON passport")
    xr.set_defaults(fn=cmd_xray)
    gt = sub.add_parser("gauntlet", help="run the 42-vector adversarial TEE verifier gauntlet across all 4 silicon roots")
    gt.add_argument("--fixtures", help="optional path to hardware fixture directory")
    gt.add_argument("--html", help="optional path to write a standalone interactive HTML Gauntlet Scorecard")
    gt.add_argument("--json", action="store_true", help="emit machine-readable JSON gauntlet report")
    gt.set_defaults(fn=cmd_gauntlet)
    pr = sub.add_parser("privacy", help="audit llama-server / vLLM / SGLang / Ollama launch flags & env for silent log-leaks & KV bleed")
    pr.add_argument("--engine", required=True, choices=["llama-server", "vllm", "sglang", "ollama"], help="inference engine name")
    pr.add_argument("--cache-prompt", action="store_true", help="flag that llama-server cache_prompt is enabled")
    pr.add_argument("--single-tenant", action="store_true", help="relax multi-tenant KV isolation requirement")
    pr.add_argument("--env", action="append", help="engine environment variable KEY=VALUE (repeatable)")
    pr.add_argument("--json", action="store_true", help="emit machine-readable JSON privacy report")
    pr.add_argument("flags", nargs=argparse.REMAINDER, help="engine launch flags after '--'")
    pr.set_defaults(fn=cmd_privacy)
    ms = sub.add_parser("measure", help="compute deterministic TEE launch measurements & emit enclave-manifest-v1 JSON")
    ms_sub = ms.add_subparsers(dest="silicon", required=True)
    for sc_name, sc_help in [
        ("tdx", "compute Intel TDX MRTD + RTMR3 from firmware image & RTMR events"),
        ("snp", "compute AMD SEV-SNP LAUNCH_DIGEST (ABI Section 7.3) from firmware image"),
    ]:
        p_m = ms_sub.add_parser(sc_name, help=sc_help)
        p_m.add_argument("--firmware", required=True, help="path to OVMF/TDVF firmware binary")
        p_m.add_argument("--base-gpa", default="0xffc00000", help="guest physical load address (hex or int)")
        if sc_name == "tdx":
            p_m.add_argument("--rtmr-event", action="append", help="ordered RTMR3 event string (repeatable)")
        p_m.add_argument("--weights", help="optional GGUF weights/rootfs file to hash into a 4 KiB Merkle root")
        p_m.add_argument("--source-repo", help="optional source git repository URL")
        p_m.add_argument("--git-commit", help="optional source git commit SHA")
        p_m.add_argument("--manifest-out", help="optional path to write llmverify-enclave-manifest-v1 JSON")
        p_m.set_defaults(fn=cmd_measure)
    p_ni = ms_sub.add_parser("nitro", help="compute AWS Nitro EIF PCR0/PCR1/PCR2 from kernel & ramdisk sections")
    p_ni.add_argument("--kernel", required=True, help="path to enclave kernel image")
    p_ni.add_argument("--ramdisk", action="append", help="path to ramdisk/initrd/app layer (repeatable)")
    p_ni.add_argument("--cmdline", default="", help="kernel command line string")
    p_ni.add_argument("--weights", help="optional weights/rootfs file to hash into a 4 KiB Merkle root")
    p_ni.add_argument("--source-repo", help="optional source git repository URL")
    p_ni.add_argument("--git-commit", help="optional source git commit SHA")
    p_ni.add_argument("--manifest-out", help="optional path to write llmverify-enclave-manifest-v1 JSON")
    p_ni.set_defaults(fn=cmd_measure)
    vc = sub.add_parser("vision-canary", help="detect hidden vision token ceilings, silent downscaling & max_images caps")
    vc.add_argument("--from-receipts", help="offline mode: analyze saved canary JSON or vision study receipts")
    vc.add_argument("--base-url", help="live mode: OpenAI-compatible base URL, e.g. https://openrouter.ai/api/v1")
    vc.add_argument("--model", help="live mode: vision model ID")
    vc.add_argument("--api-key", help="live mode: Bearer token (defaults to LLMVERIFY_API_KEY / OPENROUTER_API_KEY)")
    vc.add_argument("--provider", help="optional provider label for reporting")
    vc.add_argument("--probe-max-images", action="store_true", help="binary-search undocumented max_images cap")
    vc.add_argument("--max-images-upper", type=int, default=64, help="upper bound for max_images binary search")
    vc.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds")
    vc.add_argument("--json", action="store_true", help="emit machine-readable JSON report")
    vc.set_defaults(fn=cmd_vision_canary)
    ev = sub.add_parser("eval-model", help="referee-free multi-provider consensus, invariant audit & shared-backend detector")
    ev.add_argument("--model", help="OpenRouter model ID (required for live collection; optional with --raw-dir)")
    ev.add_argument("--raw-dir", help="offline mode: analyze an existing directory of *.jsonl.gz endpoint captures")
    ev.add_argument("--raw-out", default="eval-raw", help="live mode: directory to save collected *.jsonl.gz files")
    ev.add_argument("--prompts", default=str(Path(__file__).resolve().parents[1] / "prompts" / "general.json"))
    ev.add_argument("--n", type=int, default=16, help="live mode: number of prompts per mode (default: 16)")
    ev.add_argument("--max-tokens", type=int, default=200, help="live mode: max completion tokens per reply")
    ev.add_argument("--reasoning-effort", help="live mode: optional reasoning effort (e.g. low/medium/high)")
    ev.add_argument("--only", help="live mode: comma-separated endpoint tags to collect")
    ev.add_argument("--workers", type=int, default=6, help="live mode: parallel endpoint collection workers")
    ev.add_argument("--budget-usd", type=float, default=2.0, help="live mode: hard OpenRouter spend cap in USD")
    ev.add_argument("--anchor", help="optional trusted endpoint tag to score peers against (anchor-relative mode)")
    ev.add_argument("--include-local", action="store_true", help="include local__* files when analyzing --raw-dir")
    ev.add_argument("--compare-with", help="optional previous eval-model/snapshot JSON file to compute drift diff")
    ev.add_argument("--out", help="optional path to save machine-readable consensus JSON report")
    ev.add_argument("--html", help="optional path to write standalone interactive HTML Provider Consensus Scorecard")
    ev.add_argument("--strict", action="store_true", help="exit with code 1 if any endpoint is an outlier or fails an invariant")
    ev.add_argument("--json", action="store_true", help="emit machine-readable JSON report to stdout")
    ev.set_defaults(fn=cmd_eval_model)
    df = sub.add_parser("diff", help="on-demand drift diff between two saved eval-model or snapshot JSON reports")
    df.add_argument("old", help="path to baseline JSON report")
    df.add_argument("new", help="path to newer JSON report")
    df.add_argument("--fail-on-regression", action="store_true", help="exit with code 1 if regressions are detected")
    df.add_argument("--json", action="store_true", help="emit machine-readable JSON diff")
    df.set_defaults(fn=cmd_diff)
    cat = sub.add_parser("catalog", help="list all probes in the llmverify Probe Catalog (Tiers A / B / C)")
    cat.add_argument("--tier", choices=["A", "B", "C"], help="filter by epistemic tier")
    cat.add_argument("--json", action="store_true", help="emit machine-readable JSON catalog")
    cat.set_defaults(fn=cmd_catalog)
    su = sub.add_parser("suite", help="run the unified live endpoint audit battery across Tiers A, B, and optional Tier C referee")
    su.add_argument("--model", help="OpenRouter model ID (required for live sweep; optional with --raw-dir)")
    su.add_argument("--raw-dir", help="offline mode: re-analyze an existing directory of *.jsonl.gz captures")
    su.add_argument("--raw-out", default="data/live", help="live mode: root directory for saved raw captures")
    su.add_argument("--prompts", default=str(Path(__file__).resolve().parents[1] / "prompts" / "general.json"))
    su.add_argument("--n", type=int, default=12, help="live mode: core prompts per mode (default: 12)")
    su.add_argument("--max-tokens", type=int, default=180, help="live mode: max completion tokens for core capture")
    su.add_argument("--rotate-prompts", action="store_true", help="use fresh commit-reveal rotating prompt set")
    su.add_argument("--prompt-seed", help="explicit hex seed for --rotate-prompts")
    su.add_argument("--only", help="comma-separated OpenRouter endpoint tags to audit")
    su.add_argument("--workers", type=int, default=6, help="parallel endpoint collection workers")
    su.add_argument("--budget-usd", type=float, default=2.5, help="hard per-run OpenRouter spend cap in USD")
    su.add_argument("--probes", default="tools,stop,json,special,context,reasoning,vision,sampling,kv,tool_cache",
                    help="comma-separated active micro-probes to run (or 'none' for core capture only)")
    su.add_argument("--cold-context-records", type=int, default=120, help="archive size for cold 5-needle context probe")
    su.add_argument("--reasoning-effort", help="optional reasoning effort during core capture (default: disabled)")
    su.add_argument("--referee", help="optional Tier C local referee: http:// llama-server URL, vllm://host:port/model, or lv-engine command")
    su.add_argument("--chat", default="jinja", choices=["jinja", "harmony"])
    su.add_argument("--template-kwargs", default="{}")
    su.add_argument("--gen-suffix", default="", help="optional literal suffix appended after chat template (e.g. '<|message_model|><|content_text|>')")
    su.add_argument("--referee-n", type=int, default=8, help="greedy replies per endpoint to score on local referee")
    su.add_argument("--referee-max-tokens", type=int, default=96, help="max tokens per reply scored by local referee (0 = all)")
    su.add_argument("--local-baseline", action="append", help="include a local home-lab/Tesseract baseline row as LABEL=http://host:port (repeatable)")
    su.add_argument("--anchor", help="optional trusted endpoint tag for anchor-relative consensus")
    su.add_argument("--out", help="path to write machine-readable llmverify-live-suite-v1 JSON report")
    su.add_argument("--html", help="path to write standalone interactive HTML scorecard")
    su.add_argument("--strict", action="store_true", help="exit with code 1 if any endpoint has a FAIL probe")
    su.add_argument("--json", action="store_true", help="emit machine-readable JSON report to stdout")
    su.set_defaults(fn=cmd_suite)
    ls = sub.add_parser("live-site", help="build the multi-model Live Endpoint Audit Hub HTML & index.json from suite JSON reports")
    ls.add_argument("--reports-dir", required=True, help="directory containing llmverify-live-suite-v1 *.json reports")
    ls.add_argument("--html", required=True, help="output path for standalone Live Audit Hub HTML")
    ls.add_argument("--index-out", help="optional path for machine-readable index.json (default: <reports-dir>/index.json)")
    ls.add_argument("--title", default="LLM Verification — Live Endpoint Audit Hub")
    ls.add_argument("--zoan-nav", action="store_true", help="include zoan.space/llm-verification top navigation bar")
    ls.add_argument("--feed-href", default="", help="optional link to machine-readable index.json feed")
    ls.add_argument("--timeseries", help="optional path to read/update timeseries.json (default: <reports-dir>/timeseries.json)")
    ls.add_argument("--regrade-raw-root", help="optional root directory (e.g. data/live) to offline-regrade all reports before building")
    ls.add_argument("--strict-invariants", action="store_true", help="exit non-zero if any post-build Live Hub invariant fails")
    ls.set_defaults(fn=cmd_live_site)
    dt_p = sub.add_parser("detective", help="generate a zero-cost Layer 2 Detective Triage Brief from a Layer 1 suite JSON report")
    dt_p.add_argument("report", help="path to llmverify-live-suite-v1 JSON report")
    dt_p.add_argument("--raw-dir", help="optional directory of <endpoint>.jsonl.gz raw captures for per-request bimodal-fleet ULP detection")
    dt_p.add_argument("--json", action="store_true", help="emit machine-readable JSON brief")
    dt_p.add_argument("--out", help="optional path to write JSON brief")
    dt_p.set_defaults(fn=cmd_detective)
    at_p = sub.add_parser("audit-trace", help="shadow-verify a random sample of real multi-turn OpenAI-format logs on a local referee GPU")
    at_p.add_argument("trace", help="path to JSONL (or .jsonl.gz) of OpenAI chat request/response turns")
    at_p.add_argument("--referee", required=True, help="local referee spec: lv-engine command or http:// llama-server URL")
    at_p.add_argument("--chat", default="jinja", choices=["jinja", "harmony"])
    at_p.add_argument("--template-kwargs", default="{}")
    at_p.add_argument("--n", type=int, default=8, help="max real turns to sample and teacher-force")
    at_p.add_argument("--max-tokens", type=int, default=160, help="max assistant tokens scored per turn (0 = all)")
    at_p.add_argument("--seed", type=int, default=42, help="sampling seed")
    at_p.add_argument("--out", help="optional path to write JSON audit report")
    at_p.add_argument("--strict", action="store_true", help="exit non-zero on FAIL")
    at_p.set_defaults(fn=cmd_audit_trace)
    ns_p = sub.add_parser("neural-selftest", help="run Zero-PyTorch end-to-end health & latency check on all 4 shipped INT8 Transformers")
    ns_p.add_argument("--json", action="store_true", help="emit machine-readable JSON report")
    ns_p.set_defaults(fn=cmd_neural_selftest)
    a = ap.parse_args()
    a.fn(a)


def cmd_neural_selftest(args):
    from .neural import run_neural_selftest

    report = run_neural_selftest()
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
        return
    print(
        f"llmverify neural-selftest: PASS | Zero-PyTorch={report['zero_pytorch']} | "
        f"{report['total_params']:,} params | {report['total_weights_kib']:.1f} KiB "
        f"({report['total_weights_mib']:.3f} MiB) | {report['elapsed_ms']:.1f} ms"
    )
    for name, info in report["roles"].items():
        lat = info.get("infer_ms", info.get("infer_512tok_ms", 0.0))
        print(f"  - {name:22s}: {info['params']:7,d} params | {info['weights_kib']:6.2f} KiB | load={info['load_ms']:5.1f} ms | infer={lat:5.2f} ms")


if __name__ == "__main__":
    main()
