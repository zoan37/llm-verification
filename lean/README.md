# Lean 4 Machine-Checked Proofs (`LLMVerifyProofs`)

Zero-dependency Lean 4 (`v4.36.0`) formal verification suite certifying the core mathematical, martingale, conformal, PIT, and FSM-invariance laws used across `llmverify/stats.py`, `llmverify/neural.py`, and `llmverify/metrics.py`.

- **Zero `sorry`**, **zero custom `axiom`**, **zero `native_decide`**, **zero external dependencies** (compiles from scratch in ~2 seconds).
- Verified with both `lake build` and Lean's independent kernel verifier `lake env leanchecker LLMVerifyProofs`.
- All theorems are proved over an arbitrary linearly ordered field `OrderedField R` (holding over both `ℝ` and `ℚ`), **and** we prove a constructive zero-`sorry` witness `instance : OrderedField Q` (exact rationals over `Int × {d : Nat // 0 < d}` modulo cross-multiplication) proving the field axioms are non-vacuous and consistent.

## Theorem Inventory

| Module | Theorem | Production Code Certified |
|---|---|---|
| `OrderedField.lean` | `instOrderedFieldQ` | Constructive exact-rational model `Q` proving `OrderedField` consistency |
| `EProcess.lean` | `betting_factor_nonneg` | `EProcess` / `ChangepointEProcess` (`llmverify/stats.py`): `1 + λ(x - τ) ≥ 0` for `0 ≤ λ ≤ 1/τ, x ≥ 0` |
| `EProcess.lean` | `betting_evalue_fair` | `EProcess` (`llmverify/stats.py`): `E[1 + λ(X - τ)] ≤ 1` under null `E[X] ≤ τ` |
| `EProcess.lean` | `changepoint_prior_telescoping`, `changepoint_prior_plus_rem` | `ChangepointEProcess` (`llmverify/stats.py:401-402`): `∑_{k=1}^t 1/(k(k+1)) = t/(t+1)` and remaining mass `1/(t+1)` |
| `EProcess.lean` | `changepoint_supermartingale_step` | `ChangepointEProcess` (`llmverify/stats.py:357-358`): exact single-step supermartingale inequality `E[M_t] ≤ M_{t-1}` |
| `EProcess.lean` | `vovk_wang_mixture_fair` | `combine_evalues`, `MultiPower` (`1/2`), `TriPower` (`1/3`), `SixWay` (`1/6`), `conformal_only` (`1/4`) preserve `E[W] ≤ 1` |
| `EProcess.lean` | `discrete_ville_inequality` | Finite-horizon **Ville's Inequality**: `P(∃ t ≤ T, W_t ≥ 1/α) ≤ α` for any nonnegative supermartingale with `W_0 = 1` |
| `Conformal.lean` | `conformal_rank_bounds` | `EnvelopeConformalCalibrator` (`llmverify/neural.py`): `u ∈ (0, 1]` and `s = 1 - u ∈ [0, m/(m+1)]` (`s_max = m/(m+1)`) |
| `Conformal.lean` | `conformal_rank_exact_expectation` | Exact leave-one-out conformal expectation over `m+1` distinct scores `= m / (2*(m+1)) < 1/2` |
| `Conformal.lean` | `envelope_conformal_dominates`, `envelope_conformal_zero_exact` | `EnvelopeConformalCalibrator` (`llmverify/neural.py:535-572`): pointwise dominance `0 ≤ s_env ≤ s_{r*}` for every honest regime `r*`, and exact zero-diff monotonicity `score ≤ 0 → s_env = 0` |
| `Conformal.lean` | `multipower_uniform_slack` | `MultiPowerConformalEProcess` & `TriPowerConformalEProcess` positive slack above `Uniform[0,1]` moments (`1/2 < 0.62`, `1/7 < 0.28`, `1/17 < 0.14`) |
| `PIT.lean` | `truncated_pit_exact_mean` | `ConditionalPITMartingale` (`llmverify/stats.py:562-615`): exact conditional mean `E[U_t] = 1/2` for ANY `K` and ANY truncated head mass `Z_K ≤ 1` |
| `FSMInvariance.lean` | `renorm_scale_invariant`, `conditional_wgap_nonneg`, `conditional_wgap_shift_invariant`, `conditional_wgap_zero_honest_fsm` | `conditional_fsm_wgap` (`llmverify/metrics.py:164-200`): exact `Z_FSM`-cancellation and `0.0` bias under honest grammar-masked decoding |

## Scope & Epistemic Boundary

Lean 4 formally verifies the **mathematical and algebraic invariants** above. It does **not** prove empirical assumptions about real-world GPU traffic (such as exact exchangeability of provider spans, independence under reused finite calibration pools, or detection power of a specific neural checkpoint) — see [`../docs/soundness.md`](../docs/soundness.md) for the exact statistical and empirical scope.

## Re-Verify Locally

```bash
cd lean
lake build
lake env leanchecker LLMVerifyProofs
```
