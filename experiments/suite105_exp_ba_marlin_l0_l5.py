#!/usr/bin/env python3
"""Suite 105 Exp BA (L00..L05 Marlin Submodule Trace): Pinpoint exact first diverging layer
under `moe_backend="marlin"` on 4x NVIDIA H200 NVL (SM90, vLLM 0.35.0)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List

import torch


class L05Ext:
    def install(self) -> str:
        core = self.model_runner.model.language_model.model
        self._rec: List[tuple] = []
        self._hooks: List[Any] = []

        def mk(name: str):
            def fn(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                if isinstance(t, torch.Tensor):
                    self._rec.append((name, float(t.detach().float().norm()), float(t.detach().float().sum())))
            return fn

        for i in range(6):
            lay = core.layers[i]
            for cname, cmod in lay.named_children():
                self._hooks.append(cmod.register_forward_hook(mk(f"L{i:02d}.{cname}")))
        return f"hooks={len(self._hooks)} L1_children={[n for n, _ in core.layers[1].named_children()]}"

    def pop(self) -> List[tuple]:
        out = list(self._rec)
        self._rec = []
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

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
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        enforce_eager=True,
        disable_custom_all_reduce=True,
        worker_extension_cls="suite105_exp_ba_marlin_l0_l5.L05Ext",
        kernel_config={"enable_flashinfer_autotune": False, "moe_backend": "marlin"},
    )
    print("Install:", llm.collective_rpc("install")[0], flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=5)
    o1 = llm.generate([{"prompt_token_ids": p + r}], sp, use_tqdm=False)[0]
    t1 = llm.collective_rpc("pop")[0]
    o2 = llm.generate([{"prompt_token_ids": p + r}], sp, use_tqdm=False)[0]
    t2 = llm.collective_rpc("pop")[0]
    rows = []
    for (n1, nm1, s1), (n2, nm2, s2) in zip(t1, t2):
        dn = abs(nm1 - nm2)
        ds = abs(s1 - s2)
        rows.append({"name": n1, "norm1": round(nm1, 4), "abs_dnorm": round(dn, 6), "abs_dsum": round(ds, 6)})
    diffs = [
        abs(float(o1.prompt_logprobs[len(p) + i][tid].logprob) - float(o2.prompt_logprobs[len(p) + i][tid].logprob))
        for i, tid in enumerate(r)
    ]
    Path(args.out).write_text(json.dumps({
        "rows": rows,
        "mean_lp_diff": round(sum(diffs) / len(diffs), 6),
        "max_lp_diff": round(max(diffs), 6),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
