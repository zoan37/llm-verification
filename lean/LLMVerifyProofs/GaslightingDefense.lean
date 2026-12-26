/-
  GaslightingDefense.lean
  -----------------------
  Lean 4 Module 23 (Theorems 109–111): Formal theory of Multi-Token Gaslighting
  ("Surprise-Splitting") vs. Dual-Gate Verify-Before-Display (`peak_regret` + `window_sum_regret`).

    - Theorem 109 (`cumulative_regret_conserved_under_splitting`):
      Splitting a reply into gaslighting setup prefix `s` and payload suffix `p` strictly
      conserves cumulative regret (`sumList (s ++ p) = sumList s + sumList p`), and if every
      entry is non-negative, the joint cumulative regret dominates both `sumList s` and `sumList p`.
    - Theorem 110 (`dual_gate_dominates_peak_only_and_exact_honest`):
      The Dual-Gate rule (`tauPeak < maxList rs ∨ tauSum < sumList rs`):
        (a) NEVER rejects an exact honest reply (`∀ r ∈ rs, r = 0`, with `0 ≤ tauPeak, 0 ≤ tauSum`),
        (b) STRICTLY dominates a peak-only gate: whenever an adaptive surprise-splitting attacker
            caps every token `r_i ≤ tauPeak` while injecting cumulative regret `tauSum < sumList rs`,
            peak-only passes (`maxList rs ≤ tauPeak`) yet dual-gate provably catches it!
    - Theorem 111 (`pigeonhole_surprise_splitting_bound`):
      If every token in a length-`k` span is capped at `r_i ≤ tauPeak`, then total regret is
      bounded by `sumList rs ≤ (natMul k tauPeak)`. Contrapositively, hiding total surprise
      `C > natMul k tauPeak` inside `k` tokens is mathematically impossible without exceeding
      `tauPeak` on at least one token!

  Zero external dependencies, zero `sorry`, zero custom axioms, zero `Classical.choice`!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

/-- Exact cumulative regret over a list of per-token regrets. -/
def sumRegrets {R : Type} [OrderedField R] : List R → R
  | [] => (0 : R)
  | x :: xs => x + sumRegrets xs

/-- Exact maximum (peak) regret over a list of non-negative per-token regrets (floored at 0). -/
def maxRegret {R : Type} [OrderedField R] : List R → R
  | [] => (0 : R)
  | x :: xs =>
    let m := maxRegret xs
    if x ≤ m then m else x

/-- Repeated addition `k * a` in any `OrderedField R`, avoiding extra Nat coercion dependencies. -/
def natScale {R : Type} [OrderedField R] : Nat → R → R
  | 0, _ => (0 : R)
  | n + 1, a => a + natScale n a

/-- Executable Dual-Gate Verify-Before-Display decision (`true` iff blocked). -/
def dualGateBlocks {R : Type} [OrderedField R] (tauPeak tauSum : R) (rs : List R) : Bool :=
  let peakBad := !(maxRegret rs ≤ tauPeak)
  let sumBad  := !(sumRegrets rs ≤ tauSum)
  peakBad || sumBad

private theorem sumRegrets_nonneg {R : Type} [OrderedField R] :
    ∀ (rs : List R), (∀ r ∈ rs, (0 : R) ≤ r) → (0 : R) ≤ sumRegrets rs
  | [], _ => OrderedField.le_refl (0 : R)
  | x :: xs, h => by
    unfold sumRegrets
    have hx : (0 : R) ≤ x := h x (by simp)
    have hxs : (0 : R) ≤ sumRegrets xs := sumRegrets_nonneg xs (fun r hr => h r (by simp [hr]))
    have h1 : x + (0 : R) ≤ x + sumRegrets xs := OrderedField.add_le_add_left x hxs
    rw [add_zero_f] at h1
    exact OrderedField.le_trans hx h1

private theorem sumRegrets_append {R : Type} [OrderedField R] :
    ∀ (s p : List R), sumRegrets (s ++ p) = sumRegrets s + sumRegrets p
  | [], p => by
    simp only [List.nil_append, sumRegrets]
    exact (zero_add_f (sumRegrets p)).symm
  | x :: xs, p => by
    simp [sumRegrets, sumRegrets_append xs p, add_assoc_f]

private theorem sumRegrets_eq_zero {R : Type} [OrderedField R] :
    ∀ (rs : List R), (∀ r ∈ rs, r = (0 : R)) → sumRegrets rs = (0 : R)
  | [], _ => rfl
  | x :: xs, hzero => by
    unfold sumRegrets
    rw [hzero x (by simp), sumRegrets_eq_zero xs (fun r hr => hzero r (by simp [hr])), add_zero_f]

private theorem maxRegret_le_of_all_le {R : Type} [OrderedField R] (b : R) (hb0 : (0 : R) ≤ b) :
    ∀ (rs : List R), (∀ r ∈ rs, r ≤ b) → maxRegret rs ≤ b
  | [], _ => hb0
  | x :: xs, h => by
    unfold maxRegret
    have hx : x ≤ b := h x (by simp)
    have hm : maxRegret xs ≤ b := maxRegret_le_of_all_le b hb0 xs (fun r hr => h r (by simp [hr]))
    dsimp only
    split
    · exact hm
    · exact hx

/-- Theorem 109: Conservation of Cumulative Regret Under Multi-Token Gaslighting (`s ++ p`) —
    Total regret is strictly additive across setup `s` and payload `p`, and dominates both parts. -/
theorem cumulative_regret_conserved_under_splitting
    {R : Type} [OrderedField R] (s p : List R)
    (hs : ∀ r ∈ s, (0 : R) ≤ r) (hp : ∀ r ∈ p, (0 : R) ≤ r) :
    sumRegrets (s ++ p) = sumRegrets s + sumRegrets p ∧
    sumRegrets s ≤ sumRegrets (s ++ p) ∧
    sumRegrets p ≤ sumRegrets (s ++ p) := by
  have heq := sumRegrets_append s p
  refine ⟨heq, ?_, ?_⟩
  · rw [heq]
    have h1 : sumRegrets s + (0 : R) ≤ sumRegrets s + sumRegrets p :=
      OrderedField.add_le_add_left (sumRegrets s) (sumRegrets_nonneg p hp)
    rw [add_zero_f] at h1
    exact h1
  · rw [heq]
    have h1 : sumRegrets p + (0 : R) ≤ sumRegrets p + sumRegrets s :=
      OrderedField.add_le_add_left (sumRegrets p) (sumRegrets_nonneg s hs)
    rw [add_zero_f, add_comm_f] at h1
    exact h1

/-- Theorem 110: Dual-Gate Verify-Before-Display Soundness & Strict Dominance Over Peak-Only —
    (a) Exact honest replies (`∀ r ∈ rs, r = 0`) are NEVER rejected (`dualGateBlocks = false`).
    (b) Any surprise-splitting adversary capping every token `r_i ≤ tauPeak` while injecting
        `tauSum < sumRegrets rs` bypasses peak-only (`maxRegret rs ≤ tauPeak`) yet is ALWAYS
        caught by `dualGateBlocks = true`! -/
theorem dual_gate_dominates_peak_only_and_exact_honest
    {R : Type} [OrderedField R] (tauPeak tauSum : R)
    (hP : (0 : R) ≤ tauPeak) (hS : (0 : R) ≤ tauSum) :
    (∀ rs : List R, (∀ r ∈ rs, r = (0 : R)) → dualGateBlocks tauPeak tauSum rs = false) ∧
    (∀ rs : List R, (∀ r ∈ rs, r ≤ tauPeak) → tauSum < sumRegrets rs →
      maxRegret rs ≤ tauPeak ∧ dualGateBlocks tauPeak tauSum rs = true) := by
  constructor
  · intro rs hzero
    have hle_p : maxRegret rs ≤ tauPeak :=
      maxRegret_le_of_all_le tauPeak hP rs (fun r hr => by rw [hzero r hr]; exact hP)
    have hsum0 : sumRegrets rs = (0 : R) := sumRegrets_eq_zero rs hzero
    have hle_s : sumRegrets rs ≤ tauSum := by rw [hsum0]; exact hS
    unfold dualGateBlocks
    simp [hle_p, hle_s]
  · intro rs hcap hbig
    have hle_p : maxRegret rs ≤ tauPeak := maxRegret_le_of_all_le tauPeak hP rs hcap
    have hnot_s : ¬ (sumRegrets rs ≤ tauSum) := fun hle =>
      hbig.2 (OrderedField.le_antisymm hbig.1 hle)
    refine ⟨hle_p, ?_⟩
    unfold dualGateBlocks
    simp [hnot_s]

/-- Theorem 111: Pigeonhole Lower Bound on Surprise-Splitting Length —
    If every token in `rs` is capped at `r ≤ tauPeak`, then total regret cannot exceed
    `natScale rs.length tauPeak`. Hence splitting surprise `C` below `tauPeak` requires
    strictly at least `C / tauPeak` gaslighting tokens! -/
theorem pigeonhole_surprise_splitting_bound
    {R : Type} [OrderedField R] (tauPeak : R) :
    ∀ (rs : List R), (∀ r ∈ rs, r ≤ tauPeak) →
      sumRegrets rs ≤ natScale rs.length tauPeak
  | [], _ => OrderedField.le_refl (0 : R)
  | x :: xs, h => by
    simp only [sumRegrets, List.length_cons, natScale]
    have hx : x ≤ tauPeak := h x (by simp)
    have hxs : sumRegrets xs ≤ natScale xs.length tauPeak :=
      pigeonhole_surprise_splitting_bound tauPeak xs (fun r hr => h r (by simp [hr]))
    have h1 : x + sumRegrets xs ≤ tauPeak + sumRegrets xs := by
      have h' : sumRegrets xs + x ≤ sumRegrets xs + tauPeak :=
        OrderedField.add_le_add_left (sumRegrets xs) hx
      rw [add_comm_f (sumRegrets xs) x, add_comm_f (sumRegrets xs) tauPeak] at h'
      exact h'
    have h2 : tauPeak + sumRegrets xs ≤ tauPeak + natScale xs.length tauPeak :=
      OrderedField.add_le_add_left tauPeak hxs
    exact OrderedField.le_trans h1 h2

end LLMVerifyProofs
