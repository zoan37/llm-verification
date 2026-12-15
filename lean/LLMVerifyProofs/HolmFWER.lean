/-
  LLMVerifyProofs.HolmFWER
  ------------------------
  Machine-checked proofs of Holm–Bonferroni step-down FWER control and split-conformal
  minimum calibration-pool sizing (`docs/soundness.md` §8, Wave 1–5 provider verdicts,
  and Flywheel #10 `detect_intermittent_fleet_swap`):
    1. `holm_first_null_index_bound`     — If `k*` is the smallest index in a sorted list of `m`
                                           hypotheses belonging to a true null `H0` (`n0 = |H0|`),
                                           then `m - k* ≥ n0`!
    2. `holm_stepdown_threshold_monotone`— Consequently `α / (m - k*) ≤ α / n0`, so any Holm false
                                           rejection forces `∃ i ∈ H0, p_i ≤ α / n0`!
    3. `holm_fwer_le_alpha`              — Combined with the finite union bound over the `n0` true
                                           nulls, `P(Holm rejects any true null) ≤ α`!
    4. `split_conformal_fwer_min_cal`    — Exact fail-closed threshold `1 / (n_cal + 1) ≤ α / m`
                                           iff `m ≤ α * (n_cal + 1)` (certifying `n_cal ≥ 2,399`
                                           for `m = 24, α = 0.01` in Flywheel #10!).
-/

import LLMVerifyProofs.OrderedField
import LLMVerifyProofs.EProcess

namespace LLMVerifyProofs

section HolmProofs

variable {R : Type} [OrderedField R]

/-- Count of elements in `l` satisfying predicate `pred`. -/
def countWhere {α : Type} (l : List α) (pred : α → Bool) : Nat :=
  (l.filter pred).length

theorem countWhere_le_length {α : Type} (l : List α) (pred : α → Bool) :
    countWhere l pred ≤ l.length :=
  List.length_filter_le _ _

theorem countWhere_append {α : Type} (l1 l2 : List α) (pred : α → Bool) :
    countWhere (l1 ++ l2) pred = countWhere l1 pred + countWhere l2 pred := by
  unfold countWhere
  rw [List.filter_append, List.length_append]

/-- Theorem 14A (Holm Step-Down Cardinality Invariant):
    Split the sorted list of `m` hypotheses at the FIRST true-null index `k`:
    `sorted = prefix ++ suffix` where `prefix.length = k` contains ZERO true nulls
    (`countWhere prefix isNull = 0`). Then the remaining suffix length `m - k = suffix.length`
    is AT LEAST the total number of true nulls `n0 = countWhere sorted isNull`! -/
theorem holm_first_null_index_bound {α : Type} (pref suff : List α) (isNull : α → Bool)
    (hpref_none : countWhere pref isNull = 0) :
    countWhere (pref ++ suff) isNull ≤ suff.length := by
  rw [countWhere_append, hpref_none, Nat.zero_add]
  exact countWhere_le_length suff isNull

/-- Theorem 14B (Holm Step-Down Deterministic Reduction):
    If `p_k ≤ α / (m - k)` and `0 < n0 ≤ m - k` with `α ≥ 0`, then `p_k ≤ α / n0`! -/
theorem holm_stepdown_threshold_monotone {p_k alpha : R} {n0 rem : Nat}
    (hn0 : 0 < n0) (hle : n0 ≤ rem) (halpha : 0 ≤ alpha)
    (hrej : p_k ≤ alpha / ofNatR rem) :
    p_k ≤ alpha / ofNatR n0 := by
  have hn0R : (0 : R) < ofNatR n0 := ofNatR_pos hn0
  have hremR : (0 : R) < ofNatR rem := ofNatR_pos (Nat.lt_of_lt_of_le hn0 hle)
  have hinv_le : OrderedField.inv (ofNatR (R := R) rem) ≤ OrderedField.inv (ofNatR n0) := by
    have h1 : ofNatR (R := R) n0 ≤ ofNatR rem := ofNatR_le_of_le hle
    have h2 := mul_le_mul_of_nonneg_left_f h1 (inv_nonneg_of_pos hn0R)
    rw [inv_mul_cancel_f hn0R.2.symm] at h2
    have h3 := mul_le_mul_of_nonneg_right_f h2 (inv_nonneg_of_pos hremR)
    rw [one_mul_f, mul_assoc_f, mul_inv_cancel_f hremR.2.symm, mul_one_f] at h3
    exact h3
  have hdiv_le : alpha / ofNatR rem ≤ alpha / ofNatR n0 := by
    show alpha * OrderedField.inv (ofNatR rem) ≤ alpha * OrderedField.inv (ofNatR n0)
    exact mul_le_mul_of_nonneg_left_f hinv_le halpha
  exact le_trans_f hrej hdiv_le

/-- Indicator `1_{∃ i ∈ H0, p(i, ω) ≤ t}` bounded pointwise by `∑_{i ∈ H0} 1_{p(i, ω) ≤ t}` (finite union bound). -/
noncomputable def anyTrueNullHit {Ω ι : Type} (nulls : List ι) (pval : ι → Ω → R) (thresh : R) (ω : Ω) : R :=
  if (Classical.propDecidable (∃ i ∈ nulls, pval i ω ≤ thresh)).decide then 1 else 0

noncomputable def singleHit {Ω ι : Type} (pval : ι → Ω → R) (thresh : R) (i : ι) (ω : Ω) : R :=
  if (Classical.propDecidable (pval i ω ≤ thresh)).decide then 1 else 0

private theorem anyHit_le_sum {Ω ι : Type} (nulls : List ι) (pval : ι → Ω → R) (thresh : R) (ω : Ω) :
    anyTrueNullHit nulls pval thresh ω ≤ listSum (nulls.map (fun i => singleHit pval thresh i ω)) := by
  induction nulls with
  | nil =>
    unfold anyTrueNullHit
    simp [le_refl_f]
  | cons a rest ih =>
    simp only [List.map_cons, listSum_cons]
    have hs_nn : ∀ i, (0 : R) ≤ singleHit pval thresh i ω := by
      intro i; unfold singleHit
      by_cases h : pval i ω ≤ thresh
      · simp [h, zero_le_one_f]
      · simp [h, le_refl_f]
    have hrest_nn : (0 : R) ≤ listSum (rest.map (fun i => singleHit pval thresh i ω)) := by
      apply listSum_nonneg
      intro x hx
      rw [List.mem_map] at hx
      rcases hx with ⟨i, _, rfl⟩
      exact hs_nn i
    unfold anyTrueNullHit
    by_cases ha : pval a ω ≤ thresh
    · have hex : ∃ i ∈ a :: rest, pval i ω ≤ thresh := ⟨a, by simp, ha⟩
      simp only [hex, decide_true, ↓reduceIte]
      have hsa : singleHit pval thresh a ω = 1 := by unfold singleHit; simp [ha]
      rw [hsa]
      have h1 := add_le_add_left_f (1 : R) hrest_nn
      rw [add_zero_f] at h1; exact h1
    · by_cases hrest : ∃ i ∈ rest, pval i ω ≤ thresh
      · have hex : ∃ i ∈ a :: rest, pval i ω ≤ thresh := by
          rcases hrest with ⟨i, hi, hp⟩; exact ⟨i, by simp [hi], hp⟩
        simp only [hex, decide_true, ↓reduceIte]
        have h1 : anyTrueNullHit rest pval thresh ω = 1 := by unfold anyTrueNullHit; simp [hrest]
        rw [h1] at ih
        have h2 := add_le_add_f (hs_nn a) ih
        rw [zero_add_f] at h2; exact h2
      · have hno : ¬(∃ i ∈ a :: rest, pval i ω ≤ thresh) := by
          intro ⟨i, hi, hp⟩
          simp only [List.mem_cons] at hi
          rcases hi with rfl | hr
          · exact ha hp
          · exact hrest ⟨i, hr, hp⟩
        simp only [hno, decide_false, Bool.false_eq_true, ↓reduceIte]
        have h2 := add_le_add_f (hs_nn a) hrest_nn
        rw [add_zero_f] at h2; exact h2

/-- Theorem 14C (Holm–Bonferroni Family-Wise Error Rate ≤ α):
    For any finite list of true null hypotheses `nulls` (`n0 = nulls.length > 0`) whose p-values are
    marginally valid (`P(p_i ≤ α / n0) ≤ α / n0` for every `i ∈ nulls`), any step-down procedure whose
    false-rejection event implies `∃ i ∈ nulls, p_i ≤ α / n0` (established by Theorems 14A–14B) has
    Family-Wise Error Rate `FWER ≤ α`! -/
theorem holm_fwer_le_alpha {Ω ι : Type} (outcomes : List Ω) (nulls : List ι)
    (p : Ω → R) (pval : ι → Ω → R) (alpha : R)
    (hp_nn : ∀ ω ∈ outcomes, 0 ≤ p ω)
    (hnulls_pos : 0 < nulls.length)
    (hvalid : ∀ i ∈ nulls,
      discExp outcomes p (singleHit pval (alpha / ofNatR nulls.length) i) ≤ alpha / ofNatR nulls.length) :
    discExp outcomes p (anyTrueNullHit nulls pval (alpha / ofNatR nulls.length)) ≤ alpha := by
  let t : R := alpha / ofNatR nulls.length
  -- Step 1: Pointwise union bound inside `discExp`
  have h1 : discExp outcomes p (anyTrueNullHit nulls pval t) ≤
            discExp outcomes p (fun ω => listSum (nulls.map (fun i => singleHit pval t i ω))) := by
    unfold discExp
    apply listSum_map_le
    intro ω hω
    exact mul_le_mul_of_nonneg_left_f (anyHit_le_sum nulls pval t ω) (hp_nn ω hω)
  -- Step 2: Swap finite sums (generalize threshold `t` so `nulls` induction is clean)
  have hswap_gen : ∀ (ns : List ι) (thr : R),
      discExp outcomes p (fun ω => listSum (ns.map (fun i => singleHit pval thr i ω))) =
      listSum (ns.map (fun i => discExp outcomes p (singleHit pval thr i))) := by
    intro ns thr
    induction ns with
    | nil =>
      unfold discExp
      simp only [List.map_nil, listSum_nil, mul_zero_f]
      rw [listSum_map_const, mul_zero_f]
    | cons a rest ih =>
      simp only [List.map_cons, listSum_cons]
      unfold discExp at ih ⊢
      have hmap : outcomes.map (fun ω => p ω * (singleHit pval thr a ω + listSum (rest.map (fun i => singleHit pval thr i ω)))) =
                  outcomes.map (fun ω => p ω * singleHit pval thr a ω + p ω * listSum (rest.map (fun i => singleHit pval thr i ω))) := by
        apply List.map_congr_left
        intro ω _; exact left_distrib_f _ _ _
      rw [hmap, listSum_map_add, ih]
  have hswap := hswap_gen nulls t
  -- Step 3: Bound each term by `t = α / n0`, sum gives `n0 * (α / n0) = α`
  have h2 : listSum (nulls.map (fun i => discExp outcomes p (singleHit pval t i))) ≤
            listSum (nulls.map (fun _ => t)) := by
    apply listSum_map_le
    intro i hi; exact hvalid i hi
  rw [listSum_map_const] at h2
  have hcancel : ofNatR (R := R) nulls.length * t = alpha := by
    show ofNatR (R := R) nulls.length * (alpha / ofNatR nulls.length) = alpha
    rw [mul_comm_f, div_mul_cancel_f _ (ofNatR_pos hnulls_pos).2.symm]
  rw [hcancel] at h2
  exact le_trans_f (by rw [← hswap]; exact h1) h2

/-- Theorem 14D (Flywheel #10 Split-Conformal FWER Minimum Calibration Size):
    A split-conformal p-value `p_min = 1 / (n_cal + 1)` can reach the Bonferroni/Holm step-1
    cutoff `α / m` (`0 < m`, `0 < α`) if and only if `m ≤ α * (n_cal + 1)`!
    For `m = 24, α = 0.01`, this certifies `n_cal + 1 ≥ 2,400` (`n_cal ≥ 2,399`, `soundness.md` §8). -/
theorem split_conformal_fwer_min_cal {alpha : R} {m n_cal : Nat}
    (hm : 0 < m) :
    (1 : R) / ofNatR (n_cal + 1) ≤ alpha / ofNatR m ↔
    ofNatR m ≤ alpha * ofNatR (n_cal + 1) := by
  have hmR : (0 : R) < ofNatR m := ofNatR_pos hm
  have hnR : (0 : R) < ofNatR (n_cal + 1) := ofNatR_pos (Nat.succ_pos n_cal)
  have hmnR : (0 : R) < ofNatR m * ofNatR (n_cal + 1) := mul_pos_f hmR hnR
  constructor
  · intro hle
    have hmul := mul_le_mul_of_nonneg_right_f hle hmnR.1
    have hL : (1 / ofNatR (R := R) (n_cal + 1)) * (ofNatR m * ofNatR (n_cal + 1)) = ofNatR m := by
      rw [mul_comm_f (ofNatR m), ← mul_assoc_f, div_mul_cancel_f 1 hnR.2.symm, one_mul_f]
    have hR : (alpha / ofNatR (R := R) m) * (ofNatR m * ofNatR (n_cal + 1)) = alpha * ofNatR (n_cal + 1) := by
      rw [← mul_assoc_f, div_mul_cancel_f alpha hmR.2.symm]
    rw [hL, hR] at hmul
    exact hmul
  · intro hle
    have hdiv := div_le_div_of_pos_right hle hmnR
    have hL : ofNatR (R := R) m / (ofNatR m * ofNatR (n_cal + 1)) = 1 / ofNatR (n_cal + 1) := by
      calc ofNatR (R := R) m / (ofNatR m * ofNatR (n_cal + 1))
          = (ofNatR m * 1) / (ofNatR m * ofNatR (n_cal + 1)) := by rw [mul_one_f]
        _ = 1 / ofNatR (n_cal + 1) := mul_div_mul_left_f hmR.2.symm 1 (ofNatR (n_cal + 1)) hnR.2.symm
    have hR : (alpha * ofNatR (R := R) (n_cal + 1)) / (ofNatR m * ofNatR (n_cal + 1)) = alpha / ofNatR m := by
      rw [mul_comm_f alpha, mul_comm_f (ofNatR m)]
      exact mul_div_mul_left_f hnR.2.symm alpha (ofNatR m) hmR.2.symm
    rw [hL, hR] at hdiv
    exact hdiv

/-- Computable Holm step-down adjusted p-value `min(1, ((m - rank) * ge_plus_1) / (n_cal + 1))`
    matching `detect_intermittent_fleet_swap` (`llmverify/forensics.py:2957`), directly executed at `Q`
    by `llmverify_oracle`. -/
def holmStepAdj (m rank ge_plus_1 n_cal : Nat) : R :=
  minR 1 (ofNatR ((m - rank) * ge_plus_1) / ofNatR (n_cal + 1))

/-- Exact Holm–Bonferroni step-down rejection rule on a sorted list of hypotheses `hyps`:
    index `k < hyps.length` is rejected iff EVERY prefix step `j ≤ k` passes `pval (hyps[j]) ≤ α / (m - j)`. -/
def holmRejectsAt {ι : Type} (hyps : List ι) (pval : ι → R) (alpha : R) (k : Nat) : Prop :=
  k < hyps.length ∧ ∀ j, j ≤ k → ∀ hj : j < hyps.length, pval (hyps[j]'hj) ≤ alpha / ofNatR (hyps.length - j)

/-- Deterministic step-down reduction (composing Theorems 14A & 14B):
    Whenever Holm's step-down procedure rejects ANY true null in `hyps`, taking the FIRST true null
    index `k*` in `hyps` guarantees `∃ i ∈ hyps, isNull i = true ∧ pval i ≤ α / n0`, where
    `n0 = countWhere hyps isNull`! -/
theorem holm_stepdown_false_rej_implies_hit {ι : Type} (hyps : List ι) (isNull : ι → Bool)
    (pval : ι → R) (alpha : R) (halpha : 0 ≤ alpha)
    (hrej : ∃ k, holmRejectsAt hyps pval alpha k ∧
                 ∃ hk : k < hyps.length, isNull (hyps[k]'hk) = true) :
    ∃ i ∈ hyps, isNull i = true ∧ pval i ≤ alpha / ofNatR (countWhere hyps isNull) := by
  -- Well-founded strong induction on the rejected true-null index `k` to pick the FIRST true null `k*`
  have hstrong : ∀ k, holmRejectsAt hyps pval alpha k →
      ∀ hk : k < hyps.length, isNull (hyps[k]'hk) = true →
      ∃ i ∈ hyps, isNull i = true ∧ pval i ≤ alpha / ofNatR (countWhere hyps isNull) := by
    intro k
    induction k using Nat.strongRecOn with
    | ind k ih =>
      intro hrej_k hk hnull_k
      -- Either some earlier `j < k` is also a true null (recurse on `j`), or `hyps.take k` has ZERO true nulls!
      by_cases hearlier : ∃ j, ∃ hj : j < k, isNull (hyps[j]'(Nat.lt_trans hj hk)) = true
      · rcases hearlier with ⟨j, hj_lt, hnull_j⟩
        have hrej_j : holmRejectsAt hyps pval alpha j :=
          ⟨Nat.lt_trans hj_lt hk, fun l hlj hl => hrej_k.2 l (Nat.le_trans hlj (Nat.le_of_lt hj_lt)) hl⟩
        exact ih j hj_lt hrej_j (Nat.lt_trans hj_lt hk) hnull_j
      · -- `k` IS the first true null in `hyps`! Show `countWhere (hyps.take k) isNull = 0`
        have hpref_none : countWhere (hyps.take k) isNull = 0 := by
          unfold countWhere
          cases hf : (hyps.take k).filter isNull with
          | nil => rfl
          | cons x _ =>
            have hmem : x ∈ (hyps.take k).filter isNull := by rw [hf]; simp
            rw [List.mem_filter] at hmem
            rcases List.getElem_of_mem hmem.1 with ⟨j, hj_t, hj_eq⟩
            have hj_lt : j < k := by
              have hlt : (hyps.take k).length = min k hyps.length := List.length_take
              omega
            have hj_hyps : j < hyps.length := Nat.lt_trans hj_lt hk
            have hx_eq : hyps[j]'hj_hyps = x := by
              have htk : (hyps.take k)[j]'hj_t = hyps[j]'hj_hyps := List.getElem_take
              rw [← hj_eq]; exact htk.symm
            rw [← hx_eq] at hmem
            exact False.elim (hearlier ⟨j, hj_lt, hmem.2⟩)
        -- Apply Theorem 14A on `hyps = hyps.take k ++ hyps.drop k`
        have hsplit : hyps.take k ++ hyps.drop k = hyps := List.take_append_drop k hyps
        have hn0_le : countWhere hyps isNull ≤ hyps.length - k := by
          have h1 := holm_first_null_index_bound (hyps.take k) (hyps.drop k) isNull hpref_none
          rw [hsplit, List.length_drop] at h1
          exact h1
        have hn0_pos : 0 < countWhere hyps isNull := by
          unfold countWhere
          have hmem : hyps[k]'hk ∈ hyps.filter isNull := by
            rw [List.mem_filter]; exact ⟨List.getElem_mem hk, hnull_k⟩
          cases hf : hyps.filter isNull with
          | nil => rw [hf] at hmem; simp at hmem
          | cons _ _ => simp
        -- Apply Theorem 14B: `pval (hyps[k]) ≤ α / (m - k) ≤ α / n0`
        have hp_le := holm_stepdown_threshold_monotone hn0_pos hn0_le halpha
          (hrej_k.2 k (Nat.le_refl k) hk)
        exact ⟨hyps[k]'hk, List.getElem_mem hk, hnull_k, hp_le⟩
  rcases hrej with ⟨k, hrej_k, hk, hnull_k⟩
  exact hstrong k hrej_k hk hnull_k

/-- Indicator of Holm–Bonferroni step-down false rejection on an outcome-dependent ordering `order ω`. -/
noncomputable def holmStepdownFalseRej {Ω ι : Type} (order : Ω → List ι) (isNull : ι → Bool)
    (pval : ι → Ω → R) (alpha : R) (ω : Ω) : R :=
  if (Classical.propDecidable (∃ k, holmRejectsAt (order ω) (fun i => pval i ω) alpha k ∧
      ∃ hk : k < (order ω).length, isNull ((order ω)[k]'hk) = true)).decide then 1 else 0

/-- Theorem 14E (End-to-End Holm–Bonferroni Step-Down FWER ≤ α):
    For ANY outcome-dependent ordering `order ω` of the hypotheses whose true-null sublist has
    elements contained in `nulls` with `countWhere (order ω) isNull = nulls.length > 0`, if every
    true null `i ∈ nulls` has a marginally valid p-value (`P(p_i ≤ α / n0) ≤ α / n0`), then the
    ACTUAL Holm–Bonferroni step-down algorithm satisfies `P(Holm rejects ≥ 1 true null) ≤ α`! -/
theorem holm_stepdown_fwer_le_alpha {Ω ι : Type} (outcomes : List Ω) (nulls : List ι)
    (order : Ω → List ι) (isNull : ι → Bool) (p : Ω → R) (pval : ι → Ω → R) (alpha : R)
    (hp_nn : ∀ ω ∈ outcomes, 0 ≤ p ω)
    (halpha : 0 ≤ alpha)
    (hnulls_pos : 0 < nulls.length)
    (horder_nulls : ∀ ω ∈ outcomes,
      (∀ i ∈ order ω, isNull i = true → i ∈ nulls) ∧
      countWhere (order ω) isNull = nulls.length)
    (hvalid : ∀ i ∈ nulls,
      discExp outcomes p (singleHit pval (alpha / ofNatR nulls.length) i) ≤ alpha / ofNatR nulls.length) :
    discExp outcomes p (holmStepdownFalseRej order isNull pval alpha) ≤ alpha := by
  have hpointwise : ∀ ω ∈ outcomes,
      holmStepdownFalseRej order isNull pval alpha ω ≤
      anyTrueNullHit nulls pval (alpha / ofNatR nulls.length) ω := by
    intro ω hω
    unfold holmStepdownFalseRej anyTrueNullHit
    by_cases hstep : ∃ k, holmRejectsAt (order ω) (fun i => pval i ω) alpha k ∧
        ∃ hk : k < (order ω).length, isNull ((order ω)[k]'hk) = true
    · rcases holm_stepdown_false_rej_implies_hit (order ω) isNull (fun i => pval i ω) alpha halpha hstep
        with ⟨i, hi_mem, hi_null, hi_le⟩
      rw [(horder_nulls ω hω).2] at hi_le
      have hi_in_nulls : i ∈ nulls := (horder_nulls ω hω).1 i hi_mem hi_null
      have hhit : ∃ j ∈ nulls, pval j ω ≤ alpha / ofNatR nulls.length := ⟨i, hi_in_nulls, hi_le⟩
      simp [hstep, hhit, le_refl_f]
    · by_cases hhit : ∃ j ∈ nulls, pval j ω ≤ alpha / ofNatR nulls.length
      · simp [hstep, hhit, zero_le_one_f]
      · simp [hstep, hhit, le_refl_f]
  have hle_any : discExp outcomes p (holmStepdownFalseRej order isNull pval alpha) ≤
                 discExp outcomes p (anyTrueNullHit nulls pval (alpha / ofNatR nulls.length)) := by
    unfold discExp
    apply listSum_map_le
    intro ω hω
    exact mul_le_mul_of_nonneg_left_f (hpointwise ω hω) (hp_nn ω hω)
  exact le_trans_f hle_any (holm_fwer_le_alpha outcomes nulls p pval alpha hp_nn hnulls_pos hvalid)

end HolmProofs

end LLMVerifyProofs
