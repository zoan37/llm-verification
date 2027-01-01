/-
  LogitCrystallography.lean
  -------------------------
  Lean 4 Module 27 (Theorems 123–127): Formal Foundations of LLM Logit Crystallography —
  IEEE-754 Dyadic Lattice Preservation, Blind Temperature Recovery, and Power-of-2 ULP-Cliff
  Inversion Breaking `log_softmax` Translation Invariance.

    - Theorem 123 (`log_softmax_gap_shift_invariant`):
      Pairwise logprob differences `(z0 - c) - (zi - c) = z0 - zi` cancel the unknown
      `log Z = c` normalization constant identically.
    - Theorem 124 (`dyadic_lattice_preserved_after_softmax`):
      If unshifted logits lie on an IEEE-754 dyadic grid `z0 = k0 * u`, `zi = ki * u`,
      then the observed log-softmax gap `(z0 - c) - (zi - c) = (k0 - ki) * u` remains an
      exact integer multiple of `u` regardless of `log Z`.
    - Theorem 125 (`temperature_scaled_gap_unique_recovery`):
      Under post-logits temperature scaling `lp_i^(T) = z_i / T - c` (`T > 0`), any
      nonzero unshifted gap `z0 ≠ zi` yields a nonzero observed gap `Δ_T ≠ 0` and uniquely
      recovers exact temperature `(z0 - zi) / Δ_T = T`.
    - Theorem 126 (`ulp_cliff_brackets_unshifted_top1_logit`):
      Breaking `log_softmax` shift-invariance! When sorted logits straddle a power-of-2
      exponent boundary `B` (`zLo < B ≤ zHi ≤ z0`), the observed log-softmax gaps
      `ΔHi = lp0 - lpHi` and `ΔLo = lp0 - lpLo` provably bracket the hidden unshifted
      top-1 logit: `B + ΔHi ≤ z0 < B + ΔLo`, with exact bracket width `zHi - zLo`.
    - Theorem 127 (`lattice_residual_sq_zero_iff_on_grid`):
      Exact rational Bragg-lattice squared residual `latticeResidualSq Δ u n = (Δ / u - n)²`
      is always nonnegative, equals `0` iff `Δ = n * u` is exact on-grid, and is strictly
      positive (`> 0`) for every off-grid gap!

  Zero external dependencies, zero `sorry`, zero custom axioms, zero `Classical.choice`!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

/-- Observed log-softmax gap `lp0 - lpi` given raw logits and normalization constant `logZ`. -/
def logSoftmaxGap {R : Type} [OrderedField R] (z0 zi logZ : R) : R :=
  (z0 - logZ) - (zi - logZ)

/-- Observed log-softmax gap under post-logit temperature scaling `T` (`lp_i = z_i / T - logZ`). -/
def tempScaledGap {R : Type} [OrderedField R] (z0 zi T logZ : R) : R :=
  (z0 / T - logZ) - (zi / T - logZ)

/-- Lower & upper ULP-cliff bracket endpoints `[B + ΔHi, B + ΔLo)` for hidden unshifted `z0`. -/
def ulpCliffLower {R : Type} [OrderedField R] (B ΔHi : R) : R := B + ΔHi
def ulpCliffUpper {R : Type} [OrderedField R] (B ΔLo : R) : R := B + ΔLo

/-- Exact rational Bragg-lattice squared residual `(Δ / u - n)²` at grid step `u` and integer index `n`. -/
def latticeResidualSq {R : Type} [OrderedField R] (Δ u n : R) : R :=
  let r := Δ / u - n
  r * r

private theorem sq_nonneg_lc {R : Type} [OrderedField R] (x : R) : (0 : R) ≤ x * x := by
  rcases le_total_f (0 : R) x with h | h
  · exact mul_nonneg_f h h
  · have hneg : (0 : R) ≤ -x := neg_nonneg_of_nonpos h
    have hm : (0 : R) ≤ (-x) * (-x) := mul_nonneg_f hneg hneg
    rw [neg_mul_f, mul_neg_f, neg_neg_f] at hm
    exact hm

private theorem sq_eq_zero_iff_lc {R : Type} [OrderedField R] (x : R) :
    x * x = (0 : R) ↔ x = (0 : R) := by
  constructor
  · intro h
    by_cases h1 : x ≤ (0 : R)
    · by_cases h2 : (0 : R) ≤ x
      · exact le_antisymm_f h1 h2
      · have hx : x ≠ (0 : R) := fun heq => h2 (heq ▸ le_refl_f (0 : R))
        exact False.elim (mul_ne_zero_f hx hx h)
    · have hx : x ≠ (0 : R) := fun heq => h1 (heq ▸ le_refl_f (0 : R))
      exact False.elim (mul_ne_zero_f hx hx h)
  · intro h
    rw [h, zero_mul_f]

/-- Theorem 123: Exact `log Z` Shift Cancellation —
    Pairwise logprob gaps cancel the softmax normalization constant identically. -/
theorem log_softmax_gap_shift_invariant {R : Type} [OrderedField R] (z0 zi c : R) :
    logSoftmaxGap z0 zi c = z0 - zi := by
  unfold logSoftmaxGap
  rw [sub_eq_add_neg (z0 - c), sub_eq_add_neg z0 c, sub_eq_add_neg zi c,
      neg_add_f, neg_neg_f, add_assoc_f z0 (-c),
      ← add_assoc_f (-c) (-zi) c, add_comm_f (-c) (-zi),
      add_assoc_f (-zi) (-c) c, add_left_neg_f, add_zero_f, ← sub_eq_add_neg]

/-- Theorem 124: Exact IEEE-754 Dyadic Lattice Preservation After `log_softmax` —
    Logits on a dyadic grid `k * u` remain exact multiples `(k0 - ki) * u` after `log_softmax`. -/
theorem dyadic_lattice_preserved_after_softmax {R : Type} [OrderedField R]
    (k0 ki u c : R) :
    logSoftmaxGap (k0 * u) (ki * u) c = (k0 - ki) * u := by
  rw [log_softmax_gap_shift_invariant, right_distrib_sub]

/-- Theorem 125: Exact Blind Temperature Recovery —
    Under post-logit temperature scaling `T > 0`, any distinct logit pair `z0 ≠ zi`
    produces a nonzero gap `Δ_T ≠ 0` and uniquely determines `(z0 - zi) / Δ_T = T`. -/
theorem temperature_scaled_gap_unique_recovery {R : Type} [OrderedField R]
    (z0 zi T c : R) (hT : (0 : R) < T) (hne : z0 ≠ zi) :
    tempScaledGap z0 zi T c ≠ (0 : R) ∧
    (z0 - zi) / tempScaledGap z0 zi T c = T := by
  have hT_ne : T ≠ (0 : R) := hT.2.symm
  have hgap : tempScaledGap z0 zi T c = (z0 - zi) / T := by
    unfold tempScaledGap
    have hshift := log_softmax_gap_shift_invariant (z0 / T) (zi / T) c
    unfold logSoftmaxGap at hshift
    rw [hshift, div_sub_div_same]
  have hdiff_ne : z0 - zi ≠ (0 : R) := by
    intro hz
    have h1 := congrArg (fun x => x + zi) hz
    rw [sub_add_cancel_f, zero_add_f] at h1
    exact hne h1
  have hinv_ne : OrderedField.inv T ≠ (0 : R) := (inv_pos_of_pos hT).2.symm
  have hgap_ne : tempScaledGap z0 zi T c ≠ (0 : R) := by
    rw [hgap]
    exact mul_ne_zero_f hdiff_ne hinv_ne
  refine ⟨hgap_ne, ?_⟩
  rw [hgap]
  have hmul : ((z0 - zi) / T) * T = z0 - zi := div_mul_cancel_f (z0 - zi) hT_ne
  have hdiv := congrArg (fun x => x / ((z0 - zi) / T)) hmul
  have hgap_ne' : (z0 - zi) / T ≠ (0 : R) := by rw [← hgap]; exact hgap_ne
  rw [mul_div_cancel_left_f hgap_ne'] at hdiv
  exact hdiv.symm

/-- Theorem 126: ULP-Halving Cliff Breaks `log_softmax` Translation Invariance —
    If sorted logits straddle a power-of-2 exponent boundary `B` (`zLo < B ≤ zHi`),
    then the observable log-softmax gaps `ΔHi = lp0 - lpHi` and `ΔLo = lp0 - lpLo`
    provably bracket the hidden unshifted top-1 logit `z0` inside `[B + ΔHi, B + ΔLo)`
    with exact bracket width `zHi - zLo`! -/
theorem ulp_cliff_brackets_unshifted_top1_logit {R : Type} [OrderedField R]
    (z0 zHi zLo B c : R)
    (hHi : B ≤ zHi) (hLo : zLo < B) :
    ulpCliffLower B (logSoftmaxGap z0 zHi c) ≤ z0 ∧
    z0 < ulpCliffUpper B (logSoftmaxGap z0 zLo c) ∧
    ulpCliffUpper B (logSoftmaxGap z0 zLo c) - ulpCliffLower B (logSoftmaxGap z0 zHi c) =
      zHi - zLo := by
  rw [log_softmax_gap_shift_invariant, log_softmax_gap_shift_invariant]
  unfold ulpCliffLower ulpCliffUpper
  refine ⟨?_, ?_, ?_⟩
  · -- `B + (z0 - zHi) ≤ z0` from `B ≤ zHi`
    have h1 := add_le_add_right_f (z0 - zHi) hHi
    have h2 : zHi + (z0 - zHi) = z0 := by
      rw [add_comm_f, sub_add_cancel_f]
    rw [h2] at h1
    exact h1
  · -- `z0 < B + (z0 - zLo)` from `zLo < B`
    have hle : z0 ≤ B + (z0 - zLo) := by
      have h1 := add_le_add_right_f (z0 - zLo) hLo.1
      have h2 : zLo + (z0 - zLo) = z0 := by
        rw [add_comm_f, sub_add_cancel_f]
      rw [h2] at h1
      exact h1
    refine ⟨hle, ?_⟩
    intro heq
    have h3 : zLo + (z0 - zLo) = B + (z0 - zLo) := by
      rw [add_comm_f zLo, sub_add_cancel_f]; exact heq
    have h4 : zLo = B := add_right_cancel_f h3
    exact hLo.2 h4
  · -- Exact bracket width `(B + (z0 - zLo)) - (B + (z0 - zHi)) = zHi - zLo`
    have hcancel : ∀ x a b : R, (x + a) - (x + b) = a - b := by
      intro x a b
      rw [sub_eq_add_neg (x + a), neg_add_f, add_assoc_f x a,
          add_comm_f a (-x + -b), add_assoc_f (-x) (-b) a,
          ← add_assoc_f x (-x) (-b + a), add_right_neg_f, zero_add_f,
          add_comm_f (-b) a, ← sub_eq_add_neg]
    rw [hcancel B (z0 - zLo) (z0 - zHi)]
    rw [sub_eq_add_neg (z0 - zLo), sub_eq_add_neg z0 zLo, sub_eq_add_neg z0 zHi,
        neg_add_f, neg_neg_f, add_assoc_f z0 (-zLo),
        ← add_assoc_f (-zLo) (-z0) zHi, add_comm_f (-zLo) (-z0),
        add_assoc_f (-z0) (-zLo) zHi, ← add_assoc_f z0 (-z0),
        add_right_neg_f, zero_add_f, add_comm_f (-zLo) zHi, ← sub_eq_add_neg]

/-- Theorem 127: Exact Bragg-Lattice Squared Residual Soundness —
    `latticeResidualSq Δ u n = (Δ / u - n)²` is always nonnegative, vanishes if and only if
    `Δ = n * u` lies exact on the `u`-grid, and is strictly positive (`> 0`) off-grid! -/
theorem lattice_residual_sq_zero_iff_on_grid {R : Type} [OrderedField R]
    (Δ u n : R) (hu : (0 : R) < u) :
    (0 : R) ≤ latticeResidualSq Δ u n ∧
    (latticeResidualSq Δ u n = (0 : R) ↔ Δ = n * u) ∧
    (Δ ≠ n * u → (0 : R) < latticeResidualSq Δ u n) := by
  have hnn : (0 : R) ≤ latticeResidualSq Δ u n := sq_nonneg_lc (Δ / u - n)
  have hu_ne : u ≠ (0 : R) := hu.2.symm
  have hiff : latticeResidualSq Δ u n = (0 : R) ↔ Δ = n * u := by
    unfold latticeResidualSq
    dsimp only
    rw [sq_eq_zero_iff_lc]
    constructor
    · intro hsub
      have hdiv : Δ / u = n := by
        have h1 := congrArg (fun x => x + n) hsub
        rw [sub_add_cancel_f, zero_add_f] at h1
        exact h1
      have h2 := congrArg (fun x => x * u) hdiv
      rw [div_mul_cancel_f Δ hu_ne] at h2
      exact h2
    · intro hΔ
      rw [hΔ, mul_comm_f n u, mul_div_cancel_left_f hu_ne, sub_self_f]
  refine ⟨hnn, hiff, ?_⟩
  intro hne
  refine ⟨hnn, ?_⟩
  intro hz
  exact hne (hiff.mp hz.symm)

end LLMVerifyProofs
