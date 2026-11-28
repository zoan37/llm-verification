"""Signed receipts: the cooperative mode's evidence.

A provider that runs the llmverify provider (llmverify/provider.py), or any engine implementing
docs/receipt-spec.md, returns with every reply a *trace* (prompt token ids, output token ids, and the top-20
logprobs it saw at every step) and a *receipt* signed with its Ed25519 key that commits to hashes of all of it.

What the receipt buys over a plain API response:
  - Non-repudiation: the provider cannot later deny what it returned, and anyone can check the evidence.
  - Exact inputs: the prompt token ids are committed, so the client can check nothing was added to its prompt
    (hidden system prompts, a different chat template, truncation).
  - Exact outputs: token ids, not detokenized text, so no ambiguity about what the model produced.
  - No freedom in sampling: the client fixes the seed and nonce, the public rule (sampling.py) then determines
    every token from the committed logprobs, and the client checks it did (`check_rule`). Laundering (generating
    with a cheap model and committing the real model's logprobs for those tokens) breaks this check.
  - Replayability: any referee holding the weights can score the committed tokens and logprobs (audit.py).

The receipt alone proves *consistency*; whether the committed logprobs are the claimed model's is what the
referee audit checks.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption

from .sampling import COMMIT_K, SamplingSpec, TopK, choose

VERSION = "llmverify-receipt-v2"  # v2: optional text_sha256
LOGPROB_DECIMALS = 4


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def round_lp(x: float) -> float:
    """Committed logprobs are rounded to 4 decimals. The sampling rule is applied to the rounded values."""
    return lp_units(x) / 10 ** LOGPROB_DECIMALS if math.isfinite(x) else -1e4


def lp_units(lp: float) -> int:
    return int(round(float(lp) * 10 ** LOGPROB_DECIMALS))


def round_top(top: Sequence) -> TopK:
    """Quantize and put in canonical order (logprob descending, then token id): rounding can create ties."""
    return sorted(((int(i), round_lp(lp)) for i, lp in top), key=lambda x: (-x[1], x[0]))


def top_problem(top: Sequence, vocab: Optional[int] = None) -> Optional[str]:
    """Why a committed top list is not well formed, or None. Exactly COMMIT_K distinct, in-vocabulary ids; finite,
    canonical (multiples of 1e-4), non-positive logprobs in canonical order, summing to at most 1. Without these
    checks a provider could commit a duplicate id: an inflated copy that wins the rule and a true copy that the audit
    reads (found in red-team review), or a value inside a rounding bucket that the hash cannot see."""
    if len(top) != COMMIT_K:
        return f"{len(top)} candidates instead of {COMMIT_K}"
    ids = [i for i, _ in top]
    if len(set(ids)) != len(ids):
        return "duplicate token ids"
    if any(type(i) is not int or i < 0 or (vocab is not None and i >= vocab) for i in ids):
        return "token id out of range"
    lps = [lp for _, lp in top]
    if any(type(lp) not in (int, float) or not math.isfinite(lp) for lp in lps):
        return "non-finite logprob"
    if any(lp > 0 or lp_units(lp) / 10 ** LOGPROB_DECIMALS != lp for lp in lps):
        return "logprob not a canonical non-positive multiple of 1e-4"
    if list(top) != sorted(top, key=lambda x: (-x[1], x[0])):
        return "candidates not in canonical order"
    if sum(math.exp(lp) for lp in lps) > 1.0 + COMMIT_K * 1e-4:
        return "probabilities sum to more than 1"
    return None


@dataclass
class Trace:
    prompt_ids: List[int]
    tokens: List[int]
    tops: List[TopK]          # committed top-k at each step (rounded)
    finish_reason: str        # "stop" (an EOS token ended it) or "length" (max_tokens reached)

    def steps_digest(self) -> str:
        """Logprobs are hashed as integers in units of 1e-4 nats, so every language hashes the same bytes."""
        return sha256_hex(canonical([[int(t), [[int(i), lp_units(lp)] for i, lp in top]]
                                     for t, top in zip(self.tokens, self.tops)]))

    def prompt_digest(self) -> str:
        return sha256_hex(canonical([int(x) for x in self.prompt_ids]))

    def to_dict(self) -> dict:
        return {"prompt_ids": self.prompt_ids, "tokens": self.tokens,
                "tops": [[[i, lp] for i, lp in top] for top in self.tops], "finish_reason": self.finish_reason}

    @classmethod
    def from_dict(cls, d: dict) -> "Trace":
        """Parse without coercing values: validation (top_problem) must see exactly what was sent."""
        def num(x):
            if type(x) is bool or type(x) not in (int, float):
                raise ValueError("non-numeric value in trace")
            return x

        def tok(x):
            if type(x) is not int:
                raise ValueError("non-integer token id in trace")
            return x
        return cls(prompt_ids=[tok(x) for x in d["prompt_ids"]], tokens=[tok(x) for x in d["tokens"]],
                   tops=[[(tok(i), float(num(lp))) for i, lp in top] for top in d["tops"]],
                   finish_reason=str(d["finish_reason"]))


@dataclass
class MediaCommitment:
    """Canonical commitment to a multimodal input (e.g. image) included in a signed receipt.

    Prevents silent provider-side image downscaling (e.g. capping 2400x1800 images to 575 vision tokens
    instead of 4,300) or lossy re-encoding: both client and referee verify the raw pixel hash, canonical
    resize spec, and vision token count committed by the serving node.
    """
    sha256: str               # SHA-256 hex of raw input media bytes
    mime: str = "image/png"
    width: int = 0
    height: int = 0
    max_pixels: Optional[int] = None
    resizer: str = "native"   # e.g. "native", "bicubic-smart-resize"
    n_vision_tokens: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}


def media_digest(data: bytes) -> str:
    return sha256_hex(data)


@dataclass
class Receipt:
    provider_key: str         # Ed25519 public key, hex
    model: dict               # {"name": ..., "weights_sha256": ...}: what the provider claims to run
    client_nonce: str         # chosen by the client; also the sampling rule's noise key
    sampling: dict            # SamplingSpec.to_dict()
    max_tokens: int
    prompt_sha256: str
    n_prompt: int
    steps_sha256: str
    n_tokens: int
    finish_reason: str
    created: int
    # sha256 of the reply text as returned to the client (UTF-8), "" if not committed. Binds the text itself, so a
    # client that does not fetch the trace (deferred mode) still knows the text is what the provider signed for.
    text_sha256: str = ""
    # Optional binary Merkle root over individual step commitments (llmverify/merkle.py), enabling compact O(log N)
    # span-reveal proofs for challenged windows without fetching the entire trace.
    steps_merkle_root: str = ""
    # Optional multimodal input commitments (list of MediaCommitment dicts); omitted from signed body when empty
    # for 100% backward compatibility with text-only v2 receipts.
    media: List[dict] = field(default_factory=list)
    version: str = VERSION
    signature: str = ""

    def body(self) -> dict:
        d = asdict(self)
        d.pop("signature")
        if not d.get("steps_merkle_root"):
            d.pop("steps_merkle_root", None)
        if not d.get("media"):
            d.pop("media", None)
        return d

    def digest(self) -> bytes:
        return hashlib.sha256(canonical(self.body())).digest()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Receipt":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class Signer:
    def __init__(self, key: Optional[Ed25519PrivateKey] = None):
        self.key = key or Ed25519PrivateKey.generate()

    @classmethod
    def from_hex(cls, hex_seed: str) -> "Signer":
        return cls(Ed25519PrivateKey.from_private_bytes(bytes.fromhex(hex_seed)))

    def private_hex(self) -> str:
        return self.key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex()

    @property
    def public_hex(self) -> str:
        return self.key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()

    def sign(self, receipt: Receipt) -> Receipt:
        receipt.provider_key = self.public_hex
        receipt.signature = self.key.sign(receipt.digest()).hex()
        return receipt


def signature_ok(receipt: Receipt) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(receipt.provider_key)).verify(
            bytes.fromhex(receipt.signature), receipt.digest())
        return True
    except (InvalidSignature, ValueError, TypeError, AttributeError):  # malformed fields are a bad signature
        return False


def make_receipt(signer: Signer, trace: Trace, model: dict, spec: SamplingSpec, client_nonce: str,
                 max_tokens: int, text: Optional[str] = None, merkle: bool = False,
                 media: Optional[Sequence] = None) -> Receipt:
    mroot = ""
    if merkle:
        from .merkle import merkle_root
        mroot = merkle_root(trace.tokens, trace.tops)
    media_list = [
        (m.to_dict() if isinstance(m, MediaCommitment) else dict(m))
        for m in (media or ())
    ]
    r = Receipt(provider_key="", model=dict(model), client_nonce=client_nonce, sampling=spec.to_dict(),
                max_tokens=int(max_tokens), prompt_sha256=trace.prompt_digest(), n_prompt=len(trace.prompt_ids),
                steps_sha256=trace.steps_digest(), n_tokens=len(trace.tokens), finish_reason=trace.finish_reason,
                created=int(time.time()), text_sha256=text_digest(text) if text is not None else "",
                steps_merkle_root=mroot, media=media_list)
    return signer.sign(r)


def text_digest(text: str) -> str:
    return sha256_hex(text.encode("utf-8"))


def _count_problems(receipt: Receipt) -> List[str]:
    """Token counts are integers, and a reply has between 1 and max_tokens tokens whatever its finish reason (a
    'stop' reply longer than the request asked for is over-generation the client would be billed for)."""
    if any(type(v) is not int for v in (receipt.max_tokens, receipt.n_tokens, receipt.n_prompt)):
        return ["receipt token counts are not integers"]
    if not 1 <= receipt.n_tokens <= receipt.max_tokens:
        return [f"receipt has {receipt.n_tokens} tokens, outside 1..max_tokens ({receipt.max_tokens})"]
    if receipt.n_prompt < 1:
        return ["receipt has an empty prompt"]
    return []


def _model_problems(receipt: Receipt, expected_model: Optional[dict]) -> List[str]:
    if not isinstance(receipt.model, dict):
        return ["receipt model claim is not an object"]
    if expected_model is not None and any(receipt.model.get(k) != v for k, v in expected_model.items()):
        return ["receipt names a different model or weights hash"]
    return []


def _media_problems(receipt: Receipt, expected_media: Optional[Sequence],
                    min_vision_tokens: Optional[int] = None) -> List[str]:
    p: List[str] = []
    if expected_media is not None:
        exp = [(m.to_dict() if isinstance(m, MediaCommitment) else dict(m)) for m in expected_media]
        got = receipt.media or []
        if len(got) != len(exp):
            p.append(f"receipt commits {len(got)} media item(s), expected {len(exp)}")
        else:
            for idx, (g, e) in enumerate(zip(got, exp)):
                for key in ("sha256", "mime", "width", "height", "max_pixels", "resizer"):
                    if key in e and g.get(key) != e[key]:
                        p.append(f"media[{idx}].{key} mismatch: got {g.get(key)!r}, expected {e[key]!r}")
                if "n_vision_tokens" in e and e["n_vision_tokens"] is not None:
                    gt = g.get("n_vision_tokens")
                    if gt != e["n_vision_tokens"]:
                        p.append(
                            f"media[{idx}].n_vision_tokens mismatch: got {gt!r}, expected {e['n_vision_tokens']!r} "
                            "(possible silent image downscaling)"
                        )
    if min_vision_tokens is not None:
        got = receipt.media or []
        if not got:
            p.append("receipt omits media commitments while min_vision_tokens was required")
        else:
            for idx, g in enumerate(got):
                vt = g.get("n_vision_tokens")
                if not isinstance(vt, int) or vt < min_vision_tokens:
                    p.append(
                        f"media[{idx}].n_vision_tokens={vt!r} below floor {min_vision_tokens} "
                        "(silent image downscaling)"
                    )
    return p


def check_receipt_header(receipt: Receipt, *, text: Optional[str] = None,
                         expected_prompt_ids: Optional[Sequence[int]] = None,
                         expected_spec: Optional[SamplingSpec] = None, expected_nonce: Optional[str] = None,
                         expected_max_tokens: Optional[int] = None, pinned_key: Optional[str] = None,
                         expected_model: Optional[dict] = None,
                         expected_media: Optional[Sequence] = None,
                         min_vision_tokens: Optional[int] = None) -> ReceiptCheck:
    """The checks that need no trace (deferred mode, before or instead of a challenge): signature and key, that the
    receipt is for this request (nonce, prompt, spec, max_tokens, model) and that the returned text is the text the
    provider signed for. What it cannot check without the trace: that each token follows the sampling rule, and
    model identity; a provider that cannot predict which replies get challenged risks every reply it fakes."""
    p: List[str] = []
    if receipt.version != VERSION:
        p.append(f"unknown receipt version {receipt.version!r}")
    if not signature_ok(receipt):
        p.append("bad signature")
    if pinned_key and receipt.provider_key != pinned_key:
        p.append("signed by a different key than the pinned provider key")
    if expected_prompt_ids is not None:
        ids = [int(x) for x in expected_prompt_ids]
        if receipt.prompt_sha256 != Trace(ids, [], [], "stop").prompt_digest() or receipt.n_prompt != len(ids):
            p.append("prompt tokens differ from the client's own rendering of its request (added or altered input)")
    if expected_nonce is not None and receipt.client_nonce != expected_nonce:
        p.append("receipt is for a different request nonce (replayed or swapped reply)")
    try:
        spec = SamplingSpec(**receipt.sampling)
        if expected_spec is not None and spec != expected_spec:
            p.append("sampling spec differs from the request")
    except (TypeError, ValueError) as e:
        p.append(f"invalid sampling spec: {e}")
    if expected_max_tokens is not None and receipt.max_tokens != expected_max_tokens:
        p.append("max_tokens differs from the request")
    p += _model_problems(receipt, expected_model) + _count_problems(receipt)
    p += _media_problems(receipt, expected_media, min_vision_tokens)
    if text is not None:
        if not receipt.text_sha256:
            p.append("receipt does not commit to the reply text")
        elif receipt.text_sha256 != text_digest(text):
            p.append("returned text is not the text the provider signed for")
    if receipt.finish_reason not in ("stop", "length"):
        p.append(f"unknown finish reason {receipt.finish_reason!r}")
    if receipt.finish_reason == "length" and receipt.n_tokens != receipt.max_tokens:
        p.append("finish_reason 'length' but fewer than max_tokens tokens (truncated reply)")
    return ReceiptCheck(not p, p)


def new_nonce() -> str:
    return secrets.token_hex(16)


def check_nonce(nonce) -> str:
    """A request nonce is lowercase hex (docs/receipt-spec.md); servers reject anything else at the door. (The noise
    preimage stays unambiguous either way: seed, step and token id are integers, so only the nonce can hold a ':'.)"""
    if type(nonce) is not str or not re.fullmatch(r"[0-9a-f]{1,128}", nonce):
        raise ValueError("verification.nonce must be a lowercase hex string of 1-128 characters")
    return nonce


def canonical_trace(trace: Trace) -> Trace:
    """The trace with every committed logprob at its canonical value, the integer 1e-4-nat unit the hash covers.
    Every check and every audit reads these values, so floats perturbed inside a rounding bucket (same hash, same
    signature) behave exactly like the canonical ones everywhere."""
    return Trace(list(trace.prompt_ids), list(trace.tokens),
                 [[(i, lp_units(lp) / 10 ** LOGPROB_DECIMALS) for i, lp in top] for top in trace.tops],
                 trace.finish_reason)


def check_rule(trace: Trace, spec: SamplingSpec, key: str) -> List[int]:
    """Steps whose token is not what the public rule picks from the committed logprobs."""
    bad = []
    for step, (tok, top) in enumerate(zip(trace.tokens, trace.tops)):
        if not top or choose(top, spec, key, step) != tok:
            bad.append(step)
    return bad


@dataclass
class ReceiptCheck:
    ok: bool
    problems: List[str] = field(default_factory=list)


def check_receipt(receipt: Receipt, trace: Trace, *, expected_prompt_ids: Optional[Sequence[int]] = None,
                  expected_spec: Optional[SamplingSpec] = None, expected_nonce: Optional[str] = None,
                  expected_max_tokens: Optional[int] = None, pinned_key: Optional[str] = None,
                  expected_model: Optional[dict] = None, eos_ids: Sequence[int] = (),
                  vocab: Optional[int] = None,
                  expected_media: Optional[Sequence] = None,
                  min_vision_tokens: Optional[int] = None) -> ReceiptCheck:
    """Everything a client can check without a referee. Each failed check is a reason to distrust the reply;
    signature, hash and rule failures are cryptographic or exact, not statistical, so they never fire on an
    honest provider."""
    p: List[str] = []
    # The commitment is the integer 1e-4-nat units (that is what the hash covers), so every check runs on values
    # canonicalised to those units. Perturbing floats inside a rounding bucket can then neither frame an honest
    # provider nor let a provider pick a different winner (found in red-team review).
    try:
        trace = canonical_trace(trace)
    except (TypeError, ValueError, OverflowError):
        return ReceiptCheck(False, ["non-finite or non-numeric committed logprob"])
    if receipt.version != VERSION:
        p.append(f"unknown receipt version {receipt.version!r}")
    if not signature_ok(receipt):
        p.append("bad signature")
    if pinned_key and receipt.provider_key != pinned_key:
        p.append("signed by a different key than the pinned provider key")
    if receipt.prompt_sha256 != trace.prompt_digest() or receipt.n_prompt != len(trace.prompt_ids):
        p.append("trace prompt does not match the receipt")
    if receipt.steps_sha256 != trace.steps_digest() or receipt.n_tokens != len(trace.tokens):
        p.append("trace output does not match the receipt")
    if receipt.steps_merkle_root:
        from .merkle import merkle_root
        if receipt.steps_merkle_root != merkle_root(trace.tokens, trace.tops):
            p.append("trace output does not match the receipt's steps_merkle_root")
    if receipt.finish_reason != trace.finish_reason:
        p.append("finish reason does not match the receipt")
    if expected_prompt_ids is not None and list(trace.prompt_ids) != [int(x) for x in expected_prompt_ids]:
        p.append("prompt tokens differ from the client's own rendering of its request (added or altered input)")
    if expected_nonce is not None and receipt.client_nonce != expected_nonce:
        p.append("receipt is for a different request nonce (replayed or swapped reply)")
    if any(type(t) is not int or t < 0 or (vocab is not None and t >= vocab) for t in trace.tokens):
        p.append("output token id out of range")
    if any(type(t) is not int or t < 0 or (vocab is not None and t >= vocab) for t in trace.prompt_ids):
        p.append("prompt token id out of range")
    try:
        spec = SamplingSpec(**receipt.sampling)
    except (TypeError, ValueError) as e:
        p.append(f"invalid sampling spec: {e}")
        return ReceiptCheck(False, p)
    if expected_spec is not None and spec != expected_spec:
        p.append("sampling spec differs from the request")
    if expected_max_tokens is not None and receipt.max_tokens != expected_max_tokens:
        p.append("max_tokens differs from the request")
    p += _model_problems(receipt, expected_model) + _count_problems(receipt)
    p += _media_problems(receipt, expected_media, min_vision_tokens)
    if len(trace.tops) != len(trace.tokens):
        p.append("trace has a different number of steps and tokens")
    elif any(top_problem(top, vocab) for top in trace.tops):
        step = next(s for s, top in enumerate(trace.tops) if top_problem(top, vocab))
        p.append(f"malformed committed logprobs at step {step}: {top_problem(trace.tops[step], vocab)}")
    else:
        # The rule runs with the client's own spec when it has one, never with values only the provider supplied.
        bad = check_rule(trace, expected_spec or spec, receipt.client_nonce)
        if bad:
            p.append(f"{len(bad)} of {len(trace.tokens)} tokens do not follow the sampling rule (first at step {bad[0]})")
    eos = {int(x) for x in eos_ids}
    if eos:
        if any(t in eos for t in trace.tokens[:-1]):
            p.append("generation continued past an end-of-sequence token")
        if trace.finish_reason == "stop" and (not trace.tokens or trace.tokens[-1] not in eos):
            p.append("finish_reason 'stop' but the last token is not end-of-sequence (truncated reply)")
    if trace.finish_reason == "length" and len(trace.tokens) != receipt.max_tokens:
        p.append("finish_reason 'length' but fewer than max_tokens tokens (truncated reply)")
    if trace.finish_reason not in ("stop", "length"):
        p.append(f"unknown finish reason {trace.finish_reason!r}")
    return ReceiptCheck(not p, p)
