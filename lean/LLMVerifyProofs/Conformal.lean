/-
  LLMVerifyProofs.Conformal
  -------------------------
  Machine-checked proofs of the finite-sample conformal ranking & multi-regime envelope
  invariants in `llmverify/neural.py` and `llmverify/stats.py`:
    1. `conformal_rank_bounds`          — `u(x) ∈ (0, 1]` and `s(x) = 1 - u(x) ∈ [0, m/(m+1)]` (`s_max = m/(m+1)`).
    2. `conformal_rank_exact_expectation` — Exact leave-one-out average over `m+1` distinct scores is
                                          `m / (2*(m+1)) < 1/2` (sharp finite-sample fairness!).
    3. `envelope_conformal_dominates`   — `EnvelopeConformalCalibrator` (`s_env = min_r s_r`) satisfies
                                          `0 ≤ s_env(x) ≤ s_{r*}(x)` for EVERY allowed honest regime `r*`,
                                          and `score(x) = 0 → s_env(x) = 0` (hard zero-diff monotonicity!).
    4. `multipower_uniform_slack`       — Exact safety margins of `MultiPowerConformalEProcess` (`q=1, 6`)
                                          and `TriPowerConformalEProcess` (`q=1, 6, 16`) above `Uniform[0, 1]` moments.
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

section ConformalProofs

variable {R : Type} [OrderedField R]

/-- Count of calibration elements `c ∈ cal` satisfying `c ≥ x`. -/
def geCount (cal : List R) (x : R) : Nat :=
  (cal.filter (fun c => decide (x ≤ c))).length

theorem geCount_le_length (cal : List R) (x : R) : geCount cal x ≤ cal.length :=
  List.length_filter_le _ _

/-- Finite-sample conformal p-value `u(cal, x) = (1 + #{c ∈ cal : c ≥ x}) / (m + 1)`. -/
def conformalPVal (cal : List R) (x : R) : R :=
  ofNatR (geCount cal x + 1) / ofNatR (cal.length + 1)

/-- Ungated conformal nonconformity score `s(cal, x) = 1 - u(cal, x)`. -/
def conformalScore (cal : List R) (x : R) : R :=
  1 - conformalPVal cal x

/-- Gated conformal score matching `EnvelopeConformalCalibrator.score_raw120` (`llmverify/neural.py:618`):
    returns `0` whenever `x ≤ 0`, else `conformalScore cal x`. -/
def gatedConformalScore (cal : List R) (x : R) : R :=
  if x ≤ 0 then 0 else conformalScore cal x

/-- Theorem 7: Exact bounds on finite-sample conformal scores:
    `0 < u(cal, x) ≤ 1` and `0 ≤ s(cal, x) ≤ m / (m + 1)` — certifying `s_max = m / (m + 1)`
    (Suite 97A / `MIN_MULTIPOWER_CAL_SPANS`). -/
theorem conformal_rank_bounds (cal : List R) (x : R) :
    (0 : R) < conformalPVal cal x ∧
    conformalPVal cal x ≤ 1 ∧
    (0 : R) ≤ conformalScore cal x ∧
    conformalScore cal x ≤ ofNatR cal.length / ofNatR (cal.length + 1) := by
  have hm1 : (0 : R) < ofNatR (cal.length + 1) := ofNatR_pos (Nat.succ_pos cal.length)
  have hgc_le : geCount cal x ≤ cal.length := geCount_le_length cal x
  have hu_pos : (0 : R) < conformalPVal cal x := by
    unfold conformalPVal
    exact mul_pos_f (ofNatR_pos (Nat.succ_pos _)) (inv_pos_of_pos hm1)
  have hu_le1 : conformalPVal cal x ≤ 1 := by
    unfold conformalPVal
    have hnum : ofNatR (R := R) (geCount cal x + 1) ≤ ofNatR (cal.length + 1) :=
      ofNatR_le_of_le (Nat.add_le_add_right hgc_le 1)
    have hdiv := div_le_div_of_pos_right hnum hm1
    rw [div_self_f hm1.2.symm] at hdiv
    exact hdiv
  have hs_nn : (0 : R) ≤ conformalScore cal x := sub_nonneg_of_le hu_le1
  have hs_hi : conformalScore cal x ≤ ofNatR cal.length / ofNatR (cal.length + 1) := by
    unfold conformalScore conformalPVal
    have h1ge : (1 : R) ≤ ofNatR (geCount cal x + 1) := by
      rw [← ofNatR_one]
      exact ofNatR_le_of_le (Nat.succ_le_succ (Nat.zero_le _))
    have hdiv := div_le_div_of_pos_right h1ge hm1
    have hneg := neg_le_neg_f hdiv
    have hsub := add_le_add_left_f (1 : R) hneg
    have h1eq : (1 : R) - 1 / ofNatR (cal.length + 1) = ofNatR cal.length / ofNatR (cal.length + 1) := by
      have hself : (1 : R) = ofNatR (cal.length + 1) / ofNatR (cal.length + 1) := (div_self_f hm1.2.symm).symm
      calc (1 : R) - 1 / ofNatR (cal.length + 1)
          = ofNatR (cal.length + 1) / ofNatR (cal.length + 1) - 1 / ofNatR (cal.length + 1) := by rw [← hself]
        _ = (ofNatR (cal.length + 1) - 1) / ofNatR (cal.length + 1) := div_sub_div_same _ _ _
        _ = ofNatR cal.length / ofNatR (cal.length + 1) := by rw [ofNatR_succ, add_sub_cancel_f]
    rw [← sub_eq_add_neg, ← sub_eq_add_neg, h1eq] at hsub
    exact hsub
  exact ⟨hu_pos, hu_le1, hs_nn, hs_hi⟩

/-- Exact pairwise comparison sum over `n` pairwise-distinct elements:
    for `a ≠ b`, `1_{a ≤ b} + 1_{b ≤ a} = 1`, so summing `#{j : x_j ≥ x_i}` over all `n`
    distinct elements equals `n * (n + 1) / 2`!
    We state this cleanly via exact Nat arithmetic on `sum_{i ∈ xs} #{j ∈ xs : x_i ≤ x_j}`. -/
private theorem geCount_append_pair (xs : List R) (a : R)
    (hnd : ∀ y ∈ xs, a ≠ y) :
    geCount xs a + (xs.map (fun y => if y ≤ a then 1 else 0)).sum = xs.length := by
  induction xs with
  | nil => simp [geCount]
  | cons y ys ih =>
    have hne : a ≠ y := hnd y (by simp)
    have hnd' : ∀ z ∈ ys, a ≠ z := fun z hz => hnd z (by simp [hz])
    have ih' := ih hnd'
    unfold geCount at ih' ⊢
    simp only [List.filter_cons, List.map_cons, List.sum_cons, List.length_cons]
    by_cases h1 : a ≤ y
    · have h2 : ¬(y ≤ a) := fun hya => hne (le_antisymm_f h1 hya)
      simp only [h1, h2, decide_true, ↓reduceIte, List.length_cons]
      omega
    · have h2 : y ≤ a := by
        rcases le_total_f a y with hay | hya
        · exact False.elim (h1 hay)
        · exact hya
      simp only [h1, h2, decide_false, Bool.false_eq_true, ↓reduceIte]
      omega

private theorem geCount_append_pair_ge (xs : List R) (a : R) :
    xs.length ≤ geCount xs a + (xs.map (fun y => if y ≤ a then 1 else 0)).sum := by
  induction xs with
  | nil => simp [geCount]
  | cons y ys ih =>
    unfold geCount at ih ⊢
    simp only [List.filter_cons, List.map_cons, List.sum_cons, List.length_cons]
    by_cases h1 : a ≤ y
    · by_cases h2 : y ≤ a
      · simp only [h1, h2, decide_true, ↓reduceIte, List.length_cons]; omega
      · simp only [h1, h2, decide_true, ↓reduceIte, List.length_cons]; omega
    · have h2 : y ≤ a := by
        rcases le_total_f a y with hay | hya
        · exact False.elim (h1 hay)
        · exact hya
      simp only [h1, h2, decide_false, Bool.false_eq_true, ↓reduceIte]
      omega

private theorem map_geCount_cons (a : R) (ys zs : List R) :
    (zs.map (fun z => geCount (a :: ys) z)).sum =
    (zs.map (fun z => if z ≤ a then 1 else 0)).sum +
    (zs.map (fun z => geCount ys z)).sum := by
  induction zs with
  | nil => simp
  | cons z rest ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    have h1 : geCount (a :: ys) z =
              (if z ≤ a then 1 else 0) + geCount ys z := by
      unfold geCount
      simp only [List.filter_cons]
      by_cases hza : z ≤ a
      · simp [hza, Nat.add_comm]
      · simp [hza]
    omega

private theorem sum_geCount_self_distinct (xs : List R) (hdist : xs.Pairwise (· ≠ ·)) :
    2 * (xs.map (fun x => geCount xs x)).sum = xs.length * (xs.length + 1) := by
  induction xs with
  | nil => simp
  | cons a ys ih =>
    rw [List.pairwise_cons] at hdist
    rcases hdist with ⟨hnd, hpw⟩
    have ihy := ih hpw
    have ha_self : geCount (a :: ys) a = 1 + geCount ys a := by
      unfold geCount
      simp [le_refl_f a, Nat.add_comm]
    have hys_step := map_geCount_cons a ys ys
    have hpair := geCount_append_pair ys a hnd
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    rw [ha_self, hys_step]
    have hmul : (ys.length + 1) * (ys.length + 1 + 1) = ys.length * (ys.length + 1) + 2 * ys.length + 2 := by
      grind
    omega

private theorem sum_geCount_self_ge (xs : List R) :
    xs.length * (xs.length + 1) ≤ 2 * (xs.map (fun x => geCount xs x)).sum := by
  induction xs with
  | nil => simp
  | cons a ys ih =>
    have ha_self : geCount (a :: ys) a = 1 + geCount ys a := by
      unfold geCount
      simp [le_refl_f a, Nat.add_comm]
    have hys_step := map_geCount_cons a ys ys
    have hpair := geCount_append_pair_ge ys a
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    rw [ha_self, hys_step]
    have hmul : (ys.length + 1) * (ys.length + 1 + 1) = ys.length * (ys.length + 1) + 2 * ys.length + 2 := by
      grind
    omega

/-- Helper: `geCount (xs.erase x)` vs `geCount xs` on pairwise-distinct lists.
    Specifically, for every `x ∈ xs`, since `x ≤ x`, `geCount xs x = 1 + #{y ∈ xs, y ≠ x : x ≤ y}`,
    so `conformalPVal_loo = ofNatR (geCount xs x) / ofNatR xs.length`! -/
private theorem listSum_ofNatR_eq (ns : List Nat) :
    listSum (ns.map (ofNatR (R := R))) = ofNatR ns.sum := by
  induction ns with
  | nil => simp
  | cons n ns ih =>
    simp only [List.map_cons, listSum_cons, List.sum_cons, ih, ofNatR_add]

/-- Theorem 8 (Exact Finite-Sample Conformal Rank Expectation):
    Over ANY set of `m + 1` pairwise-distinct scores `xs = [z_0, …, z_m]`, let `u_i = #{j : z_j ≥ z_i} / (m + 1)`
    be the exact leave-one-out conformal p-value when `z_i` is held out against the remaining `m` scores,
    and `s_i = 1 - u_i`. Then the exact uniform average over all `m + 1` leave-one-out draws is:
      `(1 / (m + 1)) * ∑_{i=0}^{m} s_i = m / (2 * (m + 1)) < 1 / 2`! -/
theorem conformal_rank_exact_expectation (xs : List R) (m : Nat)
    (hlen : xs.length = m + 1)
    (hdist : xs.Pairwise (· ≠ ·)) :
    let nR : R := ofNatR (m + 1)
    let looScore : R → R := fun x => 1 - ofNatR (geCount xs x) / nR
    (listSum (xs.map looScore)) / nR = ofNatR m / (ofNatR 2 * nR) ∧
    ofNatR m / (ofNatR 2 * nR) < 1 / ofNatR 2 := by
  intro nR looScore
  have hn_pos : (0 : R) < nR := ofNatR_pos (Nat.succ_pos m)
  have h2_pos : (0 : R) < ofNatR 2 := ofNatR_pos (by omega : 0 < 2)
  have h2n_pos : (0 : R) < ofNatR 2 * nR := mul_pos_f h2_pos hn_pos
  -- Exact sum of `geCount xs x` over `xs`
  have hsum_nat : 2 * (xs.map (fun x => geCount xs x)).sum = (m + 1) * (m + 2) := by
    have h := sum_geCount_self_distinct xs hdist
    rw [hlen] at h; exact h
  have hsum_R : ofNatR (R := R) 2 * listSum (xs.map (fun x => ofNatR (geCount xs x))) = nR * ofNatR (m + 2) := by
    have h1 : listSum (xs.map (fun x => ofNatR (R := R) (geCount xs x))) =
              ofNatR ((xs.map (fun x => geCount xs x)).sum) := by
      have hmap : xs.map (fun x => ofNatR (R := R) (geCount xs x)) =
                  (xs.map (fun x => geCount xs x)).map ofNatR := by rw [List.map_map]; rfl
      rw [hmap, listSum_ofNatR_eq]
    rw [h1, ← ofNatR_mul, hsum_nat, ofNatR_mul]
  -- Expand `listSum (xs.map looScore)`
  have hS : listSum (xs.map looScore) = nR - listSum (xs.map (fun x => ofNatR (geCount xs x))) / nR := by
    unfold looScore
    have h1 : xs.map (fun x => (1 : R) - ofNatR (geCount xs x) / nR) =
              xs.map (fun x => (1 : R) + (-(ofNatR (geCount xs x) * OrderedField.inv nR))) := rfl
    rw [h1, listSum_map_add, listSum_map_const, hlen, mul_one_f]
    have hneg_map : listSum (xs.map (fun x => -(ofNatR (R := R) (geCount xs x) * OrderedField.inv nR))) =
                    -(listSum (xs.map (fun x => ofNatR (geCount xs x))) * OrderedField.inv nR) := by
      have h2 : xs.map (fun x => -(ofNatR (R := R) (geCount xs x) * OrderedField.inv nR)) =
                xs.map (fun x => (-OrderedField.inv nR) * ofNatR (geCount xs x)) := by
        apply List.map_congr_left
        intro x _
        rw [neg_mul_f, mul_comm_f (OrderedField.inv nR)]
      rw [h2, listSum_map_mul_left, neg_mul_f, mul_comm_f (OrderedField.inv nR)]
    rw [hneg_map]; rfl
  -- Prove exact mean = m / (2*(m+1)) by cross-multiplying by `2 * nR * nR`
  have hmean : listSum (xs.map looScore) / nR = ofNatR m / (ofNatR 2 * nR) := by
    have hmul : (listSum (xs.map looScore) / nR) * (ofNatR 2 * nR) = ofNatR m := by
      rw [mul_comm_f (ofNatR 2) nR, ← mul_assoc_f, div_mul_cancel_f _ hn_pos.2.symm, hS]
      rw [right_distrib_sub]
      have hdiv2 : (listSum (xs.map (fun x => ofNatR (R := R) (geCount xs x))) / nR) * ofNatR 2 =
                   ofNatR (m + 2) := by
        rw [mul_comm_f _ (ofNatR 2), mul_div_assoc_f, hsum_R, mul_div_cancel_left_f hn_pos.2.symm]
      rw [hdiv2]
      -- `nR * 2 - (m + 2) = 2*(m+1) - (m+2) = m`
      have h2m : nR * ofNatR (R := R) 2 = ofNatR m + ofNatR (m + 2) := by
        show ofNatR (R := R) (m + 1) * ofNatR 2 = ofNatR m + ofNatR (m + 2)
        rw [← ofNatR_mul, ← ofNatR_add]
        have : (m + 1) * 2 = m + (m + 2) := by omega
        rw [this]
      rw [h2m, add_sub_cancel_f]
    have hdiv := congrArg (fun x => x / (ofNatR (R := R) 2 * nR)) hmul
    have hcancel : (listSum (xs.map looScore) / nR) * (ofNatR 2 * nR) / (ofNatR 2 * nR) =
                   listSum (xs.map looScore) / nR := by
      rw [mul_comm_f _ (ofNatR 2 * nR), mul_div_cancel_left_f h2n_pos.2.symm]
    rw [hcancel] at hdiv
    exact hdiv
  -- Prove strict inequality `m / (2*(m+1)) < 1/2`
  have hlt : ofNatR (R := R) m / (ofNatR 2 * nR) < 1 / ofNatR 2 := by
    have hmlt : ofNatR (R := R) m < nR := ofNatR_lt_of_lt (Nat.lt_succ_self m)
    have hinv_pos : (0 : R) < OrderedField.inv (ofNatR 2 * nR) := inv_pos_of_pos h2n_pos
    have hle : ofNatR (R := R) m / (ofNatR 2 * nR) ≤ nR / (ofNatR 2 * nR) :=
      div_le_div_of_pos_right hmlt.1 h2n_pos
    have hne : ofNatR (R := R) m / (ofNatR 2 * nR) ≠ nR / (ofNatR 2 * nR) := by
      intro heq
      have hmul := congrArg (fun x => x * (ofNatR (R := R) 2 * nR)) heq
      rw [div_mul_cancel_f _ h2n_pos.2.symm, div_mul_cancel_f _ h2n_pos.2.symm] at hmul
      exact hmlt.2 hmul
    have hhalf : nR / (ofNatR (R := R) 2 * nR) = 1 / ofNatR 2 := by
      calc nR / (ofNatR (R := R) 2 * nR)
          = (nR * 1) / (nR * ofNatR 2) := by rw [mul_one_f, mul_comm_f (ofNatR 2) nR]
        _ = 1 / ofNatR 2 := mul_div_mul_left_f hn_pos.2.symm 1 (ofNatR 2) h2_pos.2.symm
    rw [hhalf] at hle hne
    exact ⟨hle, hne⟩
  exact ⟨hmean, hlt⟩

/-- Theorem 8B (Finite-Sample Conformal Rank Expectation WITH Arbitrary Ties):
    Over ANY list `xs` of `m + 1` scores (NO distinctness assumption — handles heavy ties such as
    bit-exact `0.0` spans!), the exact leave-one-out average conformal score STILL satisfies:
      `(1 / (m + 1)) * ∑_{i=0}^{m} (1 - geCount(xs, z_i) / (m + 1)) ≤ m / (2 * (m + 1)) < 1 / 2`! -/
theorem conformal_rank_with_ties_le_half (xs : List R) (m : Nat)
    (hlen : xs.length = m + 1) :
    let nR : R := ofNatR (m + 1)
    let looScore : R → R := fun x => 1 - ofNatR (geCount xs x) / nR
    (listSum (xs.map looScore)) / nR ≤ ofNatR m / (ofNatR 2 * nR) ∧
    ofNatR m / (ofNatR 2 * nR) < 1 / ofNatR 2 := by
  intro nR looScore
  have hn_pos : (0 : R) < nR := ofNatR_pos (Nat.succ_pos m)
  have h2_pos : (0 : R) < ofNatR 2 := ofNatR_pos (by omega : 0 < 2)
  have h2n_pos : (0 : R) < ofNatR 2 * nR := mul_pos_f h2_pos hn_pos
  have hsum_nat : (m + 1) * (m + 2) ≤ 2 * (xs.map (fun x => geCount xs x)).sum := by
    have h := sum_geCount_self_ge xs
    rw [hlen] at h; exact h
  have hsum_R : nR * ofNatR (m + 2) ≤ ofNatR (R := R) 2 * listSum (xs.map (fun x => ofNatR (geCount xs x))) := by
    have h1 : listSum (xs.map (fun x => ofNatR (R := R) (geCount xs x))) =
              ofNatR ((xs.map (fun x => geCount xs x)).sum) := by
      have hmap : xs.map (fun x => ofNatR (R := R) (geCount xs x)) =
                  (xs.map (fun x => geCount xs x)).map ofNatR := by rw [List.map_map]; rfl
      rw [hmap, listSum_ofNatR_eq]
    rw [h1, ← ofNatR_mul, ← ofNatR_mul]
    exact ofNatR_le_of_le hsum_nat
  have hS : listSum (xs.map looScore) = nR - listSum (xs.map (fun x => ofNatR (geCount xs x))) / nR := by
    unfold looScore
    have h1 : xs.map (fun x => (1 : R) - ofNatR (geCount xs x) / nR) =
              xs.map (fun x => (1 : R) + (-(ofNatR (geCount xs x) * OrderedField.inv nR))) := rfl
    rw [h1, listSum_map_add, listSum_map_const, hlen, mul_one_f]
    have hneg_map : listSum (xs.map (fun x => -(ofNatR (R := R) (geCount xs x) * OrderedField.inv nR))) =
                    -(listSum (xs.map (fun x => ofNatR (geCount xs x))) * OrderedField.inv nR) := by
      have h2 : xs.map (fun x => -(ofNatR (R := R) (geCount xs x) * OrderedField.inv nR)) =
                xs.map (fun x => (-OrderedField.inv nR) * ofNatR (geCount xs x)) := by
        apply List.map_congr_left
        intro x _
        rw [neg_mul_f, mul_comm_f (OrderedField.inv nR)]
      rw [h2, listSum_map_mul_left, neg_mul_f, mul_comm_f (OrderedField.inv nR)]
    rw [hneg_map]; rfl
  have hmean_le : listSum (xs.map looScore) / nR ≤ ofNatR m / (ofNatR 2 * nR) := by
    have hdiv2 : ofNatR (R := R) (m + 2) ≤ (listSum (xs.map (fun x => ofNatR (R := R) (geCount xs x))) / nR) * ofNatR 2 := by
      have h1 := div_le_div_of_pos_right hsum_R hn_pos
      rw [mul_div_cancel_left_f hn_pos.2.symm, ← mul_div_assoc_f, mul_comm_f (ofNatR 2)] at h1
      exact h1
    have hmul_le : (listSum (xs.map looScore) / nR) * (ofNatR 2 * nR) ≤ ofNatR m := by
      rw [mul_comm_f (ofNatR 2) nR, ← mul_assoc_f, div_mul_cancel_f _ hn_pos.2.symm, hS]
      rw [right_distrib_sub]
      have h2m : nR * ofNatR (R := R) 2 = ofNatR m + ofNatR (m + 2) := by
        show ofNatR (R := R) (m + 1) * ofNatR 2 = ofNatR m + ofNatR (m + 2)
        rw [← ofNatR_mul, ← ofNatR_add]
        have : (m + 1) * 2 = m + (m + 2) := by omega
        rw [this]
      rw [h2m]
      have hneg := neg_le_neg_f hdiv2
      have hadd := add_le_add_left_f (ofNatR (R := R) m + ofNatR (m + 2)) hneg
      rw [← sub_eq_add_neg, ← sub_eq_add_neg, add_sub_cancel_f] at hadd
      exact hadd
    have hd := div_le_div_of_pos_right hmul_le h2n_pos
    have hcancel : (listSum (xs.map looScore) / nR) * (ofNatR 2 * nR) / (ofNatR 2 * nR) =
                   listSum (xs.map looScore) / nR := by
      rw [mul_comm_f _ (ofNatR 2 * nR), mul_div_cancel_left_f h2n_pos.2.symm]
    rw [hcancel] at hd
    exact hd
  have hlt : ofNatR (R := R) m / (ofNatR 2 * nR) < 1 / ofNatR 2 := by
    have hmlt : ofNatR (R := R) m < nR := ofNatR_lt_of_lt (Nat.lt_succ_self m)
    have hle : ofNatR (R := R) m / (ofNatR 2 * nR) ≤ nR / (ofNatR 2 * nR) :=
      div_le_div_of_pos_right hmlt.1 h2n_pos
    have hne : ofNatR (R := R) m / (ofNatR 2 * nR) ≠ nR / (ofNatR 2 * nR) := by
      intro heq
      have hmul := congrArg (fun x => x * (ofNatR (R := R) 2 * nR)) heq
      rw [div_mul_cancel_f _ h2n_pos.2.symm, div_mul_cancel_f _ h2n_pos.2.symm] at hmul
      exact hmlt.2 hmul
    have hhalf : nR / (ofNatR (R := R) 2 * nR) = 1 / ofNatR 2 := by
      calc nR / (ofNatR (R := R) 2 * nR)
          = (nR * 1) / (nR * ofNatR 2) := by rw [mul_one_f, mul_comm_f (ofNatR 2) nR]
        _ = 1 / ofNatR 2 := mul_div_mul_left_f hn_pos.2.symm 1 (ofNatR 2) h2_pos.2.symm
    rw [hhalf] at hle hne
    exact ⟨hle, hne⟩
  exact ⟨hmean_le, hlt⟩

/-- Multi-regime Envelope Conformal score (`EnvelopeConformalCalibrator` in `llmverify/neural.py:568-620`):
    `s_env(x) = min_{r ∈ regimes} gatedConformalScore(r, x)`, starting from `1` (`env = 1.0`). -/
def envelopeScore (regimes : List (List R)) (x : R) : R :=
  regimes.foldl (fun acc cal => minR acc (gatedConformalScore cal x)) 1

/-- Theorem 9A: `EnvelopeConformalCalibrator` pointwise dominance — for EVERY individual allowed honest
    regime `cal ∈ regimes`, `0 ≤ envelopeScore regimes x ≤ gatedConformalScore cal x`, so its expectation
    under ANY allowed honest regime is bounded by that single regime's conformal expectation (`≤ 1/2`)! -/
theorem envelope_conformal_dominates (regimes : List (List R)) (x : R) :
    (0 : R) ≤ envelopeScore regimes x ∧
    ∀ cal ∈ regimes, envelopeScore regimes x ≤ gatedConformalScore cal x := by
  have hgate_nn : ∀ cal : List R, (0 : R) ≤ gatedConformalScore cal x := by
    intro cal
    unfold gatedConformalScore
    by_cases hx : x ≤ 0
    · simp [hx, le_refl_f]
    · simp [hx, (conformal_rank_bounds cal x).2.2.1]
  have hfold_gen : ∀ (rs : List (List R)) (init : R),
      0 ≤ init →
      (0 ≤ rs.foldl (fun acc cal => minR acc (gatedConformalScore cal x)) init) ∧
      (rs.foldl (fun acc cal => minR acc (gatedConformalScore cal x)) init ≤ init) ∧
      (∀ cal ∈ rs, rs.foldl (fun acc cal => minR acc (gatedConformalScore cal x)) init ≤ gatedConformalScore cal x) := by
    intro rs
    induction rs with
    | nil =>
      intro init hinit
      exact ⟨hinit, le_refl_f init, fun _ h => by simp at h⟩
    | cons r rest ih =>
      intro init hinit
      simp only [List.foldl_cons]
      have hmin_nn : 0 ≤ minR init (gatedConformalScore r x) := le_minR hinit (hgate_nn r)
      have ⟨hnn, hle_m, hmem⟩ := ih (minR init (gatedConformalScore r x)) hmin_nn
      refine ⟨hnn, le_trans_f hle_m (minR_le_left _ _), ?_⟩
      intro cal hcal
      simp only [List.mem_cons] at hcal
      rcases hcal with rfl | hrest
      · exact le_trans_f hle_m (minR_le_right _ _)
      · exact hmem cal hrest
  have ⟨hnn, _, hdom⟩ := hfold_gen regimes 1 zero_le_one_f
  exact ⟨hnn, hdom⟩

/-- Theorem 9B: Hard zero-diff monotonicity of `EnvelopeConformalCalibrator`:
    whenever `score(x) ≤ 0` (exact bit-for-bit match) and `regimes ≠ []`, `envelopeScore regimes x = 0`! -/
theorem envelope_conformal_zero_exact (cal0 : List R) (rest : List (List R)) (x : R)
    (hx : x ≤ 0) :
    envelopeScore (cal0 :: rest) x = 0 := by
  have ⟨hnn, hdom⟩ := envelope_conformal_dominates (cal0 :: rest) x
  have hle0 : envelopeScore (cal0 :: rest) x ≤ gatedConformalScore cal0 x := hdom cal0 (by simp)
  have hgz : gatedConformalScore cal0 x = 0 := by
    unfold gatedConformalScore; simp [hx]
  rw [hgz] at hle0
  exact le_antisymm_f hle0 hnn

/-- Theorem 10: Exact positive slack margins of `MultiPowerConformalEProcess` (`q = 1, 6`) and
    `TriPowerConformalEProcess` (`q = 1, 6, 16`) above exact `Uniform[0, 1]` power moments `E[U^q] = 1/(q+1)`:
      - `q = 1`:  `1/2  < 62/100` (`tau_q1 = 0.62`,  slack `+0.12`)
      - `q = 6`:  `1/7  < 28/100` (`tau_q6 = 0.28`,  slack `+0.137`)
      - `q = 16`: `1/17 < 14/100` (`tau_q16 = 0.14`, slack `+0.081`) -/
theorem multipower_uniform_slack :
    (1 : R) / ofNatR 2 < ofNatR 62 / ofNatR 100 ∧
    (1 : R) / ofNatR 7 < ofNatR 28 / ofNatR 100 ∧
    (1 : R) / ofNatR 17 < ofNatR 14 / ofNatR 100 := by
  have helper : ∀ (a b c d : Nat), 0 < b → 0 < d → a * d < c * b →
      ofNatR (R := R) a / ofNatR b < ofNatR c / ofNatR d := by
    intro a b c d hb hd hlt
    have hbR : (0 : R) < ofNatR b := ofNatR_pos hb
    have hdR : (0 : R) < ofNatR d := ofNatR_pos hd
    have hbdR : (0 : R) < ofNatR b * ofNatR d := mul_pos_f hbR hdR
    have hnum : ofNatR (R := R) (a * d) < ofNatR (c * b) := ofNatR_lt_of_lt hlt
    rw [ofNatR_mul, ofNatR_mul] at hnum
    have hle := div_le_div_of_pos_right hnum.1 hbdR
    have hne : ofNatR (R := R) a * ofNatR d / (ofNatR b * ofNatR d) ≠
               ofNatR c * ofNatR b / (ofNatR b * ofNatR d) := by
      intro heq
      have hm := congrArg (fun x => x * (ofNatR (R := R) b * ofNatR d)) heq
      rw [div_mul_cancel_f _ hbdR.2.symm, div_mul_cancel_f _ hbdR.2.symm] at hm
      exact hnum.2 hm
    have hL : ofNatR (R := R) a * ofNatR d / (ofNatR b * ofNatR d) = ofNatR a / ofNatR b := by
      rw [mul_comm_f (ofNatR a) (ofNatR d), mul_comm_f (ofNatR b) (ofNatR d)]
      exact mul_div_mul_left_f hdR.2.symm (ofNatR a) (ofNatR b) hbR.2.symm
    have hR : ofNatR (R := R) c * ofNatR b / (ofNatR b * ofNatR d) = ofNatR c / ofNatR d := by
      rw [mul_comm_f (ofNatR c) (ofNatR b)]
      exact mul_div_mul_left_f hbR.2.symm (ofNatR c) (ofNatR d) hdR.2.symm
    rw [hL, hR] at hle hne
    exact ⟨hle, hne⟩
  refine ⟨?_, ?_, ?_⟩
  · simpa [ofNatR_one] using helper 1 2 62 100 (by omega) (by omega) (by omega)
  · simpa [ofNatR_one] using helper 1 7 28 100 (by omega) (by omega) (by omega)
  · simpa [ofNatR_one] using helper 1 17 14 100 (by omega) (by omega) (by omega)

end ConformalProofs

end LLMVerifyProofs

