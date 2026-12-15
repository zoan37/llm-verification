/-
  LLMVerifyProofs.PIT
  -------------------
  Machine-checked proof of `ConditionalPITMartingale` exact null calibration under
  truncated top-K exposure (`llmverify/stats.py:562-615`, Suite 101 triple-audit fix).

  When a provider samples honestly from its true distribution with exposed top-K probabilities
  `p_0, …, p_{K-1}` (total head mass `Z_K = ∑_{k=0}^{K-1} p_k ≤ 1`) and residual tail mass
  `1 - Z_K`, the randomized Probability Integral Transform draws:
    - `U ~ Uniform[cdf_k, cdf_k + p_k]` (conditional mean `cdf_k + p_k / 2`) if rank `k < K` is chosen,
    - `U ~ Uniform[Z_K, 1]`            (conditional mean `Z_K + (1 - Z_K) / 2`) if a tail token is chosen.

  Theorem `truncated_pit_exact_mean` proves the exact algebraic identity:
    `∑_{k=0}^{K-1} p_k * (cdf_k + p_k / 2) + (1 - Z_K) * (Z_K + (1 - Z_K) / 2) = 1 / 2`
  for EVERY `K` and EVERY sequence of probabilities `p_0, …, p_{K-1}` (even when `Z_K < 0.90`!).
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

section PITProofs

variable {R : Type} [OrderedField R]

/-- Helper: `2 ≠ 0` in any linearly ordered field `R`. -/
theorem two_ne_zero_f : ofNatR (R := R) 2 ≠ 0 :=
  (ofNatR_pos (by omega : 0 < 2)).2.symm

/-- Recursive head contribution `∑_{k} p_k * (cdf_k + p_k / 2)` starting from prefix CDF `cdf`. -/
def pitHeadExp (cdf : R) : List R → R
  | [] => 0
  | p :: ps => p * (cdf + p / ofNatR 2) + pitHeadExp (cdf + p) ps

/-- Exact telescoping lemma: for any prefix `cdf` and list of probabilities `ps`,
    `pitHeadExp cdf ps = ((cdf + listSum ps)^2 - cdf^2) / 2`! -/
theorem pitHeadExp_telescoping (cdf : R) (ps : List R) :
    pitHeadExp cdf ps = ((cdf + listSum ps) * (cdf + listSum ps) - cdf * cdf) / ofNatR 2 := by
  induction ps generalizing cdf with
  | nil =>
    simp only [pitHeadExp, listSum_nil, add_zero_f, sub_self_f, zero_div_f]
  | cons p ps ih =>
    simp only [pitHeadExp, listSum_cons]
    rw [ih (cdf + p), ← add_assoc_f]
    -- Show `p * (cdf + p / 2) = ((cdf + p)^2 - cdf^2) / 2`
    have h2 : ofNatR (R := R) 2 = 1 + 1 := by simp [ofNatR]
    have h2nz : ofNatR (R := R) 2 ≠ 0 := two_ne_zero_f
    have hstep : p * (cdf + p / ofNatR 2) = ((cdf + p) * (cdf + p) - cdf * cdf) / ofNatR 2 := by
      have hmul : (p * (cdf + p / ofNatR 2)) * ofNatR 2 = (cdf + p) * (cdf + p) - cdf * cdf := by
        rw [left_distrib_f, right_distrib_f, mul_div_assoc_f, div_mul_cancel_f _ h2nz]
        -- Expand `(cdf + p)^2 - cdf^2 = 2 * p * cdf + p * p`
        have hexp : (cdf + p) * (cdf + p) = ((p * cdf + p * cdf) + p * p) + cdf * cdf := by
          rw [left_distrib_f, right_distrib_f, right_distrib_f, mul_comm_f cdf p]
          calc (cdf * cdf + p * cdf) + (p * cdf + p * p)
              = cdf * cdf + (p * cdf + (p * cdf + p * p)) := add_assoc_f _ _ _
            _ = cdf * cdf + ((p * cdf + p * cdf) + p * p) := by rw [← add_assoc_f (p * cdf)]
            _ = ((p * cdf + p * cdf) + p * p) + cdf * cdf := add_comm_f _ _
        rw [hexp, add_sub_cancel_f, h2, left_distrib_f, mul_one_f]
      have hdiv := congrArg (fun x => x / ofNatR (R := R) 2) hmul
      show p * (cdf + p / ofNatR 2) = ((cdf + p) * (cdf + p) - cdf * cdf) / ofNatR 2
      have hcancel : (p * (cdf + p / ofNatR 2)) * ofNatR 2 / ofNatR 2 = p * (cdf + p / ofNatR 2) := by
        rw [mul_comm_f _ (ofNatR 2), mul_div_cancel_left_f h2nz]
      rw [hcancel] at hdiv
      exact hdiv
    rw [hstep, div_add_div_same]
    -- Telescope `((cdf+p)^2 - cdf^2) + ((cdf+p+S)^2 - (cdf+p)^2) = (cdf+p+S)^2 - cdf^2`
    let A := cdf * cdf
    let B := (cdf + p) * (cdf + p)
    let C := (cdf + p + listSum ps) * (cdf + p + listSum ps)
    have htel : (B - A) + (C - B) = C - A := by
      rw [add_comm_f (B - A), sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg,
          add_assoc_f, ← add_assoc_f (-B) B (-A), add_left_neg_f, zero_add_f]
    exact congrArg (fun x => x / ofNatR (R := R) 2) htel

/-- Exact truncated top-K + residual-tail expected PIT `E[U_t]` for exposed head probabilities `ps`. -/
def truncatedPitExpected (ps : List R) : R :=
  let Z := listSum ps
  pitHeadExp 0 ps + (1 - Z) * (Z + (1 - Z) / ofNatR 2)

/-- Theorem 11 (Exact Truncated Top-K `ConditionalPITMartingale` Expectation = `1/2`):
    For ANY exposed top-K probability list `ps` with head mass `Z_K = listSum ps`,
    including the randomized residual tail `Uniform[Z_K, 1]` with probability `1 - Z_K`
    yields exact conditional expectation `E[U_t] = 1/2` identically — regardless of `K` or `Z_K`! -/
theorem truncated_pit_exact_mean (ps : List R) :
    truncatedPitExpected ps = 1 / ofNatR 2 := by
  unfold truncatedPitExpected
  let Z := listSum ps
  change pitHeadExp 0 ps + (1 - Z) * (Z + (1 - Z) / ofNatR 2) = 1 / ofNatR 2
  rw [pitHeadExp_telescoping 0 ps, zero_add_f, mul_zero_f, sub_zero_f]
  have h2 : ofNatR (R := R) 2 = 1 + 1 := by simp [ofNatR]
  have h2nz : ofNatR (R := R) 2 ≠ 0 := two_ne_zero_f
  have htail : (1 - Z) * (Z + (1 - Z) / ofNatR 2) = (1 - Z * Z) / ofNatR 2 := by
    have hmul : ((1 - Z) * (Z + (1 - Z) / ofNatR 2)) * ofNatR 2 = 1 - Z * Z := by
      rw [left_distrib_f, right_distrib_f, mul_div_assoc_f, div_mul_cancel_f _ h2nz]
      have h1 : (1 - Z) * Z * ofNatR 2 = (Z + -(Z * Z)) + (Z + -(Z * Z)) := by
        rw [right_distrib_sub, one_mul_f, h2, left_distrib_f, mul_one_f, sub_eq_add_neg]
      have h2eq : (1 - Z) * (1 - Z) = (1 + Z * Z) + (-Z + -Z) := by
        rw [left_distrib_sub, right_distrib_sub, right_distrib_sub, one_mul_f, mul_one_f, one_mul_f]
        rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add_f, neg_neg_f]
        calc (1 + -Z) + (-Z + Z * Z)
            = 1 + (-Z + (-Z + Z * Z)) := add_assoc_f _ _ _
          _ = 1 + ((-Z + -Z) + Z * Z) := by rw [← add_assoc_f (-Z)]
          _ = 1 + (Z * Z + (-Z + -Z)) := by rw [add_comm_f (-Z + -Z) (Z * Z)]
          _ = (1 + Z * Z) + (-Z + -Z) := (add_assoc_f _ _ _).symm
      rw [h1, h2eq]
      -- Clean 4-line cancellation: `(2Z - 2Z^2) + (1 + Z^2 - 2Z) = 1 - Z^2`
      have hpair : (Z + -(Z * Z)) + (Z + -(Z * Z)) = (Z + Z) + (-(Z * Z) + -(Z * Z)) := by
        calc (Z + -(Z * Z)) + (Z + -(Z * Z))
            = Z + (-(Z * Z) + (Z + -(Z * Z))) := add_assoc_f _ _ _
          _ = Z + ((Z + -(Z * Z)) + -(Z * Z)) := by rw [add_comm_f (-(Z * Z))]
          _ = Z + (Z + (-(Z * Z) + -(Z * Z))) := by rw [add_assoc_f Z]
          _ = (Z + Z) + (-(Z * Z) + -(Z * Z)) := (add_assoc_f _ _ _).symm
      have hZcancel : (Z + Z) + (-Z + -Z) = 0 := by
        calc (Z + Z) + (-Z + -Z)
            = Z + (Z + (-Z + -Z)) := add_assoc_f _ _ _
          _ = Z + ((Z + -Z) + -Z) := by rw [← add_assoc_f Z (-Z) (-Z)]
          _ = Z + (0 + -Z) := by rw [add_right_neg_f Z]
          _ = Z + -Z := by rw [zero_add_f]
          _ = 0 := add_right_neg_f Z
      have hZ2 : (-(Z * Z) + -(Z * Z)) + (1 + Z * Z) = 1 - Z * Z := by
        calc (-(Z * Z) + -(Z * Z)) + (1 + Z * Z)
            = (-(Z * Z) + -(Z * Z)) + (Z * Z + 1) := by rw [add_comm_f 1 (Z * Z)]
          _ = -(Z * Z) + (-(Z * Z) + (Z * Z + 1)) := add_assoc_f _ _ _
          _ = -(Z * Z) + ((-(Z * Z) + Z * Z) + 1) := by rw [← add_assoc_f (-(Z * Z)) (Z * Z) 1]
          _ = -(Z * Z) + 1 := by rw [add_left_neg_f, zero_add_f]
          _ = 1 - Z * Z := by rw [add_comm_f, ← sub_eq_add_neg]
      rw [hpair]
      calc ((Z + Z) + (-(Z * Z) + -(Z * Z))) + ((1 + Z * Z) + (-Z + -Z))
          = (Z + Z) + ((-(Z * Z) + -(Z * Z)) + ((1 + Z * Z) + (-Z + -Z))) := add_assoc_f _ _ _
        _ = (Z + Z) + (((-(Z * Z) + -(Z * Z)) + (1 + Z * Z)) + (-Z + -Z)) := by rw [← add_assoc_f (-(Z * Z) + -(Z * Z))]
        _ = (Z + Z) + ((-Z + -Z) + (1 - Z * Z)) := by rw [hZ2, add_comm_f (1 - Z * Z) (-Z + -Z)]
        _ = ((Z + Z) + (-Z + -Z)) + (1 - Z * Z) := (add_assoc_f _ _ _).symm
        _ = 1 - Z * Z := by rw [hZcancel, zero_add_f]
    have hdiv := congrArg (fun x => x / ofNatR (R := R) 2) hmul
    have hcancel : ((1 - Z) * (Z + (1 - Z) / ofNatR 2)) * ofNatR 2 / ofNatR 2 =
                   (1 - Z) * (Z + (1 - Z) / ofNatR 2) := by
      rw [mul_comm_f _ (ofNatR 2), mul_div_cancel_left_f h2nz]
    rw [hcancel] at hdiv
    exact hdiv
  rw [htail, div_add_div_same, add_comm_f (Z * Z), sub_add_cancel_f]

end PITProofs

end LLMVerifyProofs
