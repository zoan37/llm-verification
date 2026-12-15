#!/usr/bin/env python3
"""Suite 105 Exp BA: Root-Cause Proof & Workaround for vLLM 0.35.0 Hopper SM90 Humming MoE
Run-to-Run Non-Determinism on 510 GB DeepSeek-V4.1 (4x H200 NVL).

Compares `moe_backend` in ['marlin', 'triton', 'humming'] on identical back-to-back single-request
scoring (`enable_prefix_caching=False, swa_bounded_replay=False, enforce_eager=True,
disable_custom_all_reduce=True`), recording exact submodule norms inside `L00.ffn` & `L20.ffn`
and final logprob drift (`mean |dlp|`, `max |dlp|`).
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch


class FfnTraceExt:
    def install_trace(self) -> str:
        m = self.model_runner.model
        core = m.language_model.model
        self._rec: List[tuple] = []
        self._hooks: List[Any] = []

        def mk(name: str):
            def fn(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                if isinstance(t, torch.Tensor):
                    self._rec.append((name, float(t.detach().float().norm()), float(t.detach().float().abs().max())))
            return fn

        l0 = core.layers[0]
        self._hooks.append(l0.attn.register_forward_hook(mk("L00.attn")))
        for cname, cmod in l0.ffn.named_children():
            self._hooks.append(cmod.register_forward_hook(mk(f"L00.ffn.{cname}")))
        l20 = core.layers[20]
        for cname, cmod in l20.ffn.named_children():
            self._hooks.append(cmod.register_forward_hook(mk(f"L20.ffn.{cname}")))
        return f"ok:{len(self._hooks)}"

    def pop_trace(self) -> List[tuple]:
        out = list(self._rec)
        self._rec = []
        return out


def test_backend(model: str, tp: int, backend: str, p: List[int], r: List[int]) -> Dict[str, Any]:
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    try:
        llm = LLM(
            model=model,
            tensor_parallel_size=tp,
            trust_remote_code=True,
            max_model_len=4096,
            gpu_memory_utilization=0.88,
            enable_prefix_caching=False,
            swa_bounded_replay=False,
            enforce_eager=True,
            disable_custom_all_reduce=True,
            worker_extension_cls="suite105_exp_ba_h200_moe_determinism.FfnTraceExt",
            kernel_config={"enable_flashinfer_autotune": False, "moe_backend": backend},
        )
        llm.collective_rpc("install_trace")
        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=5)
        o1 = llm.generate([{"prompt_token_ids": p + r}], sp, use_tqdm=False)[0]
        t1 = llm.collective_rpc("pop_trace")[0]
        o2 = llm.generate([{"prompt_token_ids": p + r}], sp, use_tqdm=False)[0]
        t2 = llm.collective_rpc("pop_trace")[0]
        sub: Dict[str, Any] = {}
        for (n1, nm1, mx1), (n2, nm2, mx2) in zip(t1, t2):
            sub[n1] = {
                "norm1": round(nm1, 4),
                "abs_dnorm": round(abs(nm1 - nm2), 6),
                "abs_dmax": round(abs(mx1 - mx2), 6),
            }
        diffs = [
            abs(float(o1.prompt_logprobs[len(p) + i][tid].logprob) - float(o2.prompt_logprobs[len(p) + i][tid].logprob))
            for i, tid in enumerate(r)
        ]
        mean_d = sum(diffs) / max(len(diffs), 1)
        max_d = max(diffs) if diffs else 0.0
        res: Dict[str, Any] = {
            "ok": True,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "mean_lp_diff": round(mean_d, 6),
            "max_lp_diff": round(max_d, 6),
            "n_tokens": len(diffs),
            "submodules": sub,
        }
        print(f"=== BACKEND={backend:8s} | mean|dlp|={mean_d:.6f} max|dlp|={max_d:.6f} ===", flush=True)
        for k, v in sub.items():
            print(f"  {k:24s} norm1={v['norm1']:10.4f} |dnorm|={v['abs_dnorm']:.6f}", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(3)
        return res
    except Exception as e:
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(2)
        print(f"=== BACKEND={backend:8s} FAILED: {str(e)[:250]} ===", flush=True)
        return {"ok": False, "error": str(e)[:400]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    s = tok.apply_chat_template(
        [{"role": "user", "content": "Explain B-trees vs B+ trees in two concise sentences."}],
        tokenize=False,
        add_generation_prompt=True,
        thinking=False,
    )
    p = tok.encode(s, add_special_tokens=False)
    r = tok.encode(
        "B-trees store keys and values in all nodes, whereas B+ trees store values only in linked leaf nodes for fast range scans.",
        add_special_tokens=False,
    )
    out: Dict[str, Any] = {"experiment": "suite105_exp_ba_h200_moe_determinism", "tp": args.tp, "backends": {}}
    for b in ["marlin", "triton", "humming"]:
        out["backends"][b] = test_backend(args.model, args.tp, b, p, r)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Exp BA] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
