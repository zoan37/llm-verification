# Lean 4 Machine-Checked Proofs (`LLMVerifyProofs`) & Exact-`Q` Differential Oracle

Zero-dependency Lean 4 (`v4.36.0`) formal verification suite certifying the core mathematical, martingale, conformal, PIT, FSM-invariance, Holm–Bonferroni FWER, context-bucketed routing, peer-consensus, and exact-receipt laws used across `llmverify/stats.py`, `llmverify/neural.py`, `llmverify/metrics.py`, `llmverify/forensics.py`, and `llmverify/receipt.py`.

- **36 machine-checked theorems across 9 modules**, **zero `sorry`**, **zero custom `axiom`**, **zero `native_decide`**, **zero `unsafe`**, **zero external dependencies** (compiles from scratch in ~3 seconds).
- Verified with `lake build`, `#print axioms`, and Lean's independent kernel checker `lake env leanchecker --fresh LLMVerifyProofs`.
- All algebraic theorems are proved over an arbitrary linearly ordered field `OrderedField R` (with decidable order `leDec`, holding over both `ℝ` and `ℚ`), **and** we prove a constructive zero-`sorry` witness `instance : OrderedField Q` (exact rationals over `Int × {d : Nat // 0 < d}` modulo cross-multiplication, with canonical `gcd`-reduced extraction `qToPair`) proving the axioms are consistent and non-vacuous.
- **Compiled Exact-`Q` Lean 4 ↔ Python Differential Fuzz Bridge (`OracleMain.lean` → `llmverify_oracle`):** For all 7 rational-algebraic subsystems (`BET`, `CP`, `ENV`, `PIT`, `GATE`, `HOLM`, `PEER`), `OracleMain.lean` directly executes the **exact proven `LLMVerifyProofs` definitions instantiated at `OrderedField Q`** (zero duplicate formulas!) and emits canonical reduced fractions `num/den` verified against the production Python runtime across **10,000 randomized differential cases** in `tests/test_lean_differential_fuzz.py` (`0.00e+00` to `1.85e-15` max relative error; `FSM` uses exact IEEE-754 `Float` bit-patterns because `exp`/`log` are transcendental).

## Theorem Inventory (36 Theorems Across 9 Modules)

| Module | Theorems | Production Code Certified |
|---|---|---|
| `OrderedField.lean` | `instOrderedFieldQ` (+ constructive `qLeDec`, `qToPair`) | Constructive exact-rational model `Q` proving `OrderedField` consistency and powering `llmverify_oracle` directly |
| `EProcess.lean` | `betting_factor_nonneg`, `betting_evalue_fair`, `betting_evalue_valid`, `changepoint_prior_telescoping`, `changepoint_prior_plus_rem`, `changepoint_supermartingale_step`, `vovk_wang_mixture_fair`, `discrete_ville_inequality` | `EProcess`, `ChangepointEProcess`, `combine_evalues`, `MultiPower` (`1/2`), `TriPower` (`1/3`), `SixWay` (`1/6`), `conformal_only` (`1/4`) (`llmverify/stats.py`): nonnegativity, null fairness `E[e] ≤ 1`, telescoping start-time prior `∑ 1/(k(k+1)) = t/(t+1)`, single-step changepoint supermartingale, Vovk–Wang convex mixtures, and finite-horizon Ville's inequality (given the stopped-process supermartingale expectation premise `hsuper`) |
| `Conformal.lean` | `conformal_rank_bounds`, `conformal_rank_exact_expectation`, `conformal_rank_with_ties_le_half`, `envelope_conformal_dominates`, `envelope_conformal_zero_exact`, `multipower_uniform_slack` | `EnvelopeConformalCalibrator` (`llmverify/neural.py:568-620`) & `MultiPower`/`TriPower`: `s ∈ [0, m/(m+1)]`, exact LOO mean `= m/(2(m+1)) < 1/2` (distinct) AND `≤ m/(2(m+1)) < 1/2` **with arbitrary ties** (e.g., bit-exact `0.0` spans!), pointwise multi-regime dominance `0 ≤ s_env ≤ s_{r*}`, exact zero-diff gate `score ≤ 0 → s_env = 0`, and positive uniform moment slack (`1/2 < 0.62`, `1/7 < 0.28`, `1/17 < 0.14`) |
| `PIT.lean` | `truncated_pit_exact_mean` | `ConditionalPITMartingale` (`llmverify/stats.py:562-657`, at `T = 1.0`): exact conditional mean `E[U_t] = 1/2` for ANY `K` and ANY unnormalized truncated head mass `Z_K ≤ 1` when drawing tail misses from `Uniform[Z_K, 1]` |
| `FSMInvariance.lean` | `renorm_scale_invariant`, `conditional_wgap_nonneg`, `conditional_wgap_shift_invariant`, `conditional_wgap_zero_honest_fsm` | `conditional_fsm_wgap` (`llmverify/metrics.py:164-205`): exact `Z_FSM` shift cancellation and `0.0` bias under honest grammar-masked decoding (on fixed shared finite support in exact arithmetic) |
| `HolmFWER.lean` | `holm_first_null_index_bound`, `holm_stepdown_threshold_monotone`, `holm_fwer_le_alpha`, `holm_stepdown_false_rej_implies_hit`, `holm_stepdown_fwer_le_alpha`, `split_conformal_fwer_min_cal` | `detect_intermittent_fleet_swap` (`llmverify/forensics.py:2920-2965`) & multi-provider Holm audits: **end-to-end Holm–Bonferroni step-down FWER `≤ α`** (formalizing prefix step-down rejection `holmRejectsAt` and composing the first-true-null reduction with the union bound) plus exact fail-closed split-conformal sizing `1/(n_cal + 1) ≤ α/m ↔ m ≤ α(n_cal + 1)` |
| `ContextRouting.lean` | `predictable_bucket_supermartingale`, `context_bucketed_4way_fair` | `ContextBucketedSixWayVerifier` (`llmverify/neural.py:1379-1546`): predictable context-bucketed supermartingale step (`E[W_prev * e(selectBucket ctx)] ≤ W_prev`) and 4-channel `conformal_only` Vovk–Wang fairness `E[W_4way] ≤ 1` |
| `PeerConsensus.lean` | `prompt_centering_cancels_difficulty`, `prompt_centering_complete_grid_invariance`, `byzantine_median_bounded_by_honest`, `avg_median_shift_equivariant`, `median_centering_cancels_difficulty`, `byzantine_avg_median_bounded_by_honest` | `detect_peer_consensus_outliers` (`llmverify/forensics.py:3667-3820`): exact prompt-difficulty shift cancellation for both mean- and median-centering, complete-grid pairwise invariance, and exact `< 50%` Byzantine breakdown point for **Python's exact odd/even averaged median `_median`** (`lo ≤ avgMedian xs ≤ hi`) |
| `ExactReceipt.lean` | `nodup_token_lookup_unique`, `canonical_unit_exact_diff`, `zero_diff_gate_bounds_and_mono` | `llmverify/receipt.py` & `Axial2DScaleTxNumpy` (`llmverify/neural.py:564`): duplicate-token laundering prevention on `Nodup` top-K maps, exact signed-integer canonical difference, and `Axial2D` zero-diff gate `g(r) = (clip(r / eps, 0, 1))^2` bounds (`[0, 1]`), `g(0) = 0`, and monotonicity |

## Scope & Epistemic Boundary

Lean 4 formally verifies the **mathematical and algebraic invariants** above, and `OracleMain.lean` + `tests/test_lean_differential_fuzz.py` differentially test the **production Python implementations** against those exact proven Lean definitions over `Q` across 10,000 randomized inputs (catching real spec-to-runtime bugs during our 3-way adversarial audit, such as batch-size BLAS drift in `EnvelopeConformalCalibrator`, `T ≠ 1.0` bias in `ConditionalPITMartingale.update_step`, `lam_frac > 1 - 1e-6` floor clamping in `ChangepointEProcess`, and 1-ULP Holm rounding in `detect_intermittent_fleet_swap`).

Lean 4 does **not** prove empirical assumptions about real-world GPU traffic (such as exact exchangeability of provider spans, independence under reused finite calibration pools, or detection power of a specific neural checkpoint), nor does `discrete_ville_inequality` derive the measure-theoretic Optional Stopping Theorem from scratch (it takes the stopped-process supermartingale expectation step `hsuper` as an explicit hypothesis) — see [`../docs/soundness.md`](../docs/soundness.md) for the exact statistical and empirical scope.

## Re-Verify Locally

```bash
cd lean
lake build
lake env leanchecker --fresh LLMVerifyProofs
cd ..
uv run --with pytest pytest -s -v tests/test_lean_differential_fuzz.py
```
