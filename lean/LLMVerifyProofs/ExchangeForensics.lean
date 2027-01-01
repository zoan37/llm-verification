/-
  ExchangeForensics.lean
  ----------------------
  Lean 4 Module 28 (Theorems 129–133): Formal Foundations of Multi-Provider Exchange &
  Clearinghouse Forensics (`llmverify/exchange_forensics.py`):

    - Theorem 129 (`fx_constant_multiplier_zero_spread`):
      For any constant FX conversion rate `fx > 0` and any list of positive reference prices
      `refs`, every converted ratio `(fx * r) / r = fx` identically and the total squared
      spread `fxSpreadSq fx refs = 0` — proving honest constant EUR/USD conversion has exact
      zero CV and can never false-trigger the price-jitter detector!
    - Theorem 130 (`triangular_reroll_variance_and_coupling`):
      (a) Exact Triangular-PDF variance identity for independent `Uniform(-ε, +ε)` re-rolls:
          `(ε * ε) / 3 + (ε * ε) / 3 = ((2 * ε) * (2 * ε)) / 6`;
      (b) Exact locked `in/out` coupling: scaling both `rate_in` and `rate_out` by the same
          jitter scalar `s > 0` yields `coupledInOutDiff = 0` identically!
    - Theorem 131 (`clearinghouse_settlement_conservation`):
      For any `actual ≥ 0`, `cap ≥ 0`, `fee ≥ 0`:
      `settledUsd actual cap + capHeldUsd actual cap = actual` and
      `buyerChargeUsd actual cap fee = settledUsd actual cap + fee * settledUsd actual cap`.
    - Theorem 132 (`bytes_div_4_haircut_strict_underpay`):
      Whenever `B < 4 * T` with `0 < T` (mean bytes-per-token `< 4`: dense digits, IDs,
      CJK, structured JSON, embeddings), `(B / 4) / T < 1` strictly — proving guaranteed
      seller underpayment under naive `bytes / 4` pre-flight caps!
    - Theorem 133 (`penny_jumper_undercut_invariant`):
      For any target reprice `b1 > 0 → b2 > 0` and fixed undercut multiplier `0 < u < 1`
      (e.g., `0.9999` = `-1 bps`), `(u * b1) / b1 = (u * b2) / b2 = u` and `u * b2 < b2`.

  Zero external dependencies, zero `sorry`, zero custom axioms, zero `Classical.choice`!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

/-- Squared spread `∑ ((fx * r) / r - fx)²` of constant-FX converted prices around `fx`. -/
def fxSpreadSq {R : Type} [OrderedField R] (fx : R) : List R → R
  | [] => (0 : R)
  | r :: rest =>
    let d := (fx * r) / r - fx
    d * d + fxSpreadSq fx rest

/-- Input/output ratio coupling difference `|(s * rIn) / rIn - (s * rOut) / rOut|`. -/
def coupledInOutDiff {R : Type} [OrderedField R] (s rIn rOut : R) : R :=
  absR ((s * rIn) / rIn - (s * rOut) / rOut)

/-- Exact Triangular(`-2ε, 0, +2ε`) variance formula `((2ε)²) / 6`. -/
def triangularVar {R : Type} [OrderedField R] (eps : R) : R :=
  let two : R := (1 : R) + (1 : R)
  let six : R := two + two + two
  ((two * eps) * (two * eps)) / six

/-- Clearinghouse settled seller payout `min(actual, cap)`. -/
def settledUsd {R : Type} [OrderedField R] (actual cap : R) : R :=
  minR actual cap

/-- Clearinghouse cap-clipped seller haircut `max(0, actual - cap)`. -/
def capHeldUsd {R : Type} [OrderedField R] (actual cap : R) : R :=
  maxR (0 : R) (actual - cap)

/-- Clearinghouse buyer charge `(1 + fee) * min(actual, cap)`. -/
def buyerChargeUsd {R : Type} [OrderedField R] (actual cap fee : R) : R :=
  ((1 : R) + fee) * settledUsd actual cap

/-- Payout ratio `(B / 4) / T` under a naive `bytes / 4` pre-flight token cap. -/
def bytesDiv4PayoutRatio {R : Type} [OrderedField R] (bytes actualToks : R) : R :=
  let four : R := ((1 : R) + (1 : R)) + ((1 : R) + (1 : R))
  (bytes / four) / actualToks

private theorem pos_two {R : Type} [OrderedField R] : (0 : R) < (1 : R) + (1 : R) := by
  have h1 : (0 : R) < (1 : R) := zero_lt_one_f
  have hle : (0 : R) ≤ (1 : R) + (1 : R) := by
    have := add_le_add_f h1.1 h1.1
    rw [add_zero_f] at this
    exact this
  refine ⟨hle, ?_⟩
  intro hz
  have hge : (1 : R) ≤ (1 : R) + (1 : R) := by
    have := add_le_add_left_f (1 : R) h1.1
    rw [add_zero_f] at this
    exact this
  rw [← hz] at hge
  exact OrderedField.zero_ne_one (le_antisymm_f h1.1 hge)

private theorem pos_add {R : Type} [OrderedField R] {a b : R}
    (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a + b := by
  have hle : (0 : R) ≤ a + b := by
    have := add_le_add_f ha.1 hb.1
    rw [add_zero_f] at this
    exact this
  refine ⟨hle, ?_⟩
  intro hz
  have hge : a ≤ a + b := by
    have := add_le_add_left_f a hb.1
    rw [add_zero_f] at this
    exact this
  rw [← hz] at hge
  exact ha.2 (le_antisymm_f ha.1 hge)

/-- Theorem 129: Constant FX-Rate Conversion Zero Spread (Exoneration Law) —
    Multiplying any list of positive reference prices by a constant FX rate `fx` yields
    exact zero squared spread `fxSpreadSq fx refs = 0`. -/
theorem fx_constant_multiplier_zero_spread {R : Type} [OrderedField R]
    (fx : R) : ∀ (refs : List R), (∀ r ∈ refs, r ≠ (0 : R)) → fxSpreadSq fx refs = (0 : R)
  | [], _ => rfl
  | r :: rest, h => by
    have hr : r ≠ (0 : R) := h r (by simp)
    have hrest : fxSpreadSq fx rest = (0 : R) :=
      fx_constant_multiplier_zero_spread fx rest (fun x hx => h x (by simp [hx]))
    unfold fxSpreadSq
    dsimp only
    rw [mul_comm_f fx r, mul_div_cancel_left_f hr fx, sub_self_f, zero_mul_f, zero_add_f, hrest]

/-- Theorem 130: Triangular Re-Roll Variance & Coupled In/Out Ratio Identity —
    (a) Sum of two independent `Uniform(-ε, +ε)` variances `ε²/3 + ε²/3` equals `((2ε)²)/6`;
    (b) Identical scalar jitter `s` on `rIn` and `rOut` has exact `coupledInOutDiff = 0`. -/
theorem triangular_reroll_variance_and_coupling {R : Type} [OrderedField R]
    (eps s rIn rOut : R) (hIn : rIn ≠ (0 : R)) (hOut : rOut ≠ (0 : R)) :
    (let two : R := (1 : R) + (1 : R)
     let three : R := two + (1 : R)
     (eps * eps) / three + (eps * eps) / three = triangularVar eps) ∧
    coupledInOutDiff s rIn rOut = (0 : R) := by
  refine ⟨?_, ?_⟩
  · dsimp only [triangularVar]
    let two : R := (1 : R) + (1 : R)
    let three : R := two + (1 : R)
    let six : R := two + two + two
    change (eps * eps) / three + (eps * eps) / three = ((two * eps) * (two * eps)) / six
    have h2 : (0 : R) < two := pos_two
    have h3 : (0 : R) < three := pos_add h2 zero_lt_one_f
    have h2_ne : two ≠ (0 : R) := h2.2.symm
    have h3_ne : three ≠ (0 : R) := h3.2.symm
    have hsix_eq : six = two * three := by
      show two + two + two = two * (two + (1 : R))
      rw [left_distrib_f, mul_one_f]
      have htwotwo : two * two = two + two := by
        show ((1 : R) + (1 : R)) * two = two + two
        rw [right_distrib_f, one_mul_f]
      rw [htwotwo]
    have hnum_eq : (two * eps) * (two * eps) = two * (two * (eps * eps)) := by
      calc (two * eps) * (two * eps)
          = two * (eps * (two * eps)) := mul_assoc_f two eps (two * eps)
        _ = two * ((eps * two) * eps) := by rw [← mul_assoc_f eps two eps]
        _ = two * ((two * eps) * eps) := by rw [mul_comm_f eps two]
        _ = two * (two * (eps * eps)) := by rw [mul_assoc_f two eps eps]
    rw [div_add_div_same, hsix_eq, hnum_eq, mul_div_mul_left_f h2_ne (two * (eps * eps)) three h3_ne]
    have hadd : eps * eps + eps * eps = two * (eps * eps) := by
      show eps * eps + eps * eps = ((1 : R) + (1 : R)) * (eps * eps)
      rw [right_distrib_f, one_mul_f]
    rw [hadd]
  · unfold coupledInOutDiff
    rw [mul_comm_f s rIn, mul_div_cancel_left_f hIn s,
        mul_comm_f s rOut, mul_div_cancel_left_f hOut s, sub_self_f]
    have hz : -(0 : R) = (0 : R) := by
      have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
    unfold absR maxR
    rw [hz]
    split
    · rfl
    · rfl

/-- Theorem 131: Exact Clearinghouse Settlement Conservation —
    For any `actual`, `cap`, `fee`: `settledUsd + capHeldUsd = actual` identically and
    `buyerChargeUsd = settledUsd + fee * settledUsd`. -/
theorem clearinghouse_settlement_conservation {R : Type} [OrderedField R]
    (actual cap fee : R) :
    settledUsd actual cap + capHeldUsd actual cap = actual ∧
    buyerChargeUsd actual cap fee = settledUsd actual cap + fee * settledUsd actual cap := by
  refine ⟨?_, ?_⟩
  · unfold settledUsd capHeldUsd minR maxR
    split
    · rename_i h
      have hsub : actual - cap ≤ (0 : R) := by
        have h1 := add_le_add_right_f (-cap) h
        rw [add_right_neg_f] at h1
        exact h1
      split
      · rename_i h2
        have hz : actual - cap = (0 : R) := le_antisymm_f hsub h2
        rw [hz, add_zero_f]
      · rw [add_zero_f]
    · rename_i h
      have hgt : cap ≤ actual := by
        rcases le_total_f actual cap with h1 | h2
        · exact False.elim (h h1)
        · exact h2
      have hsub : (0 : R) ≤ actual - cap := sub_nonneg_of_le hgt
      split
      · rw [add_comm_f, sub_add_cancel_f]
      · rename_i hnot
        exact False.elim (hnot hsub)
  · unfold buyerChargeUsd
    rw [right_distrib_f, one_mul_f]

/-- Theorem 132: Strict Seller Haircut Under Naive `bytes / 4` Cap —
    Whenever `bytes < 4 * actualToks` and `0 < actualToks`, `(bytes / 4) / actualToks < 1`. -/
theorem bytes_div_4_haircut_strict_underpay {R : Type} [OrderedField R]
    (bytes actualToks : R) (hT : (0 : R) < actualToks)
    (hlt : bytes < (((1 : R) + (1 : R)) + ((1 : R) + (1 : R))) * actualToks) :
    bytesDiv4PayoutRatio bytes actualToks < (1 : R) := by
  unfold bytesDiv4PayoutRatio
  dsimp only
  let four : R := ((1 : R) + (1 : R)) + ((1 : R) + (1 : R))
  change (bytes / four) / actualToks < (1 : R)
  have h4 : (0 : R) < four := pos_add pos_two pos_two
  have h4_ne : four ≠ (0 : R) := h4.2.symm
  have hT_ne : actualToks ≠ (0 : R) := hT.2.symm
  have hle1 : bytes / four ≤ (four * actualToks) / four := div_le_div_of_pos_right hlt.1 h4
  rw [mul_div_cancel_left_f h4_ne actualToks] at hle1
  have hle2 : (bytes / four) / actualToks ≤ actualToks / actualToks :=
    div_le_div_of_pos_right hle1 hT
  rw [div_self_f hT_ne] at hle2
  refine ⟨hle2, ?_⟩
  intro heq
  have h1 := congrArg (fun x => x * actualToks) heq
  rw [div_mul_cancel_f (bytes / four) hT_ne, one_mul_f] at h1
  have h2 := congrArg (fun x => x * four) h1
  rw [div_mul_cancel_f bytes h4_ne, mul_comm_f actualToks four] at h2
  exact hlt.2 h2

/-- Theorem 133: Penny-Jumper Undercut Ratio-Lock Invariance —
    A shadow repricer tracking `b1 → b2` by a fixed factor `0 < u < 1` keeps the exact
    same ratio `u` across arbitrary reprices while strictly undercutting `b2`. -/
theorem penny_jumper_undercut_invariant {R : Type} [OrderedField R]
    (u b1 b2 : R) (hb1 : (0 : R) < b1) (hb2 : (0 : R) < b2) (hu : u < (1 : R)) :
    (u * b1) / b1 = u ∧ (u * b2) / b2 = u ∧ u * b2 < b2 := by
  have hb1_ne : b1 ≠ (0 : R) := hb1.2.symm
  have hb2_ne : b2 ≠ (0 : R) := hb2.2.symm
  refine ⟨?_, ?_, ?_⟩
  · rw [mul_comm_f u b1, mul_div_cancel_left_f hb1_ne u]
  · rw [mul_comm_f u b2, mul_div_cancel_left_f hb2_ne u]
  · have hle : u * b2 ≤ (1 : R) * b2 := mul_le_mul_of_nonneg_right_f hu.1 hb2.1
    rw [one_mul_f] at hle
    refine ⟨hle, ?_⟩
    intro heq
    have hdiv := congrArg (fun x => x / b2) heq
    rw [mul_comm_f u b2, mul_div_cancel_left_f hb2_ne u, div_self_f hb2_ne] at hdiv
    exact hu.2 hdiv

end LLMVerifyProofs
