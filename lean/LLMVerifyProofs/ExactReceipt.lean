/-
  LLMVerifyProofs.ExactReceipt
  ----------------------------
  Machine-checked proofs of Exact-Tier receipt canonicalization and `Axial2D` zero-diff
  monotonicity gate invariants (`llmverify/receipt.py`, `llmverify/neural.py`, red-team log 2026-10-30):
    1. `nodup_token_lookup_unique`       — If a committed top-K list has pairwise-distinct token IDs
                                           (`(topK.map Prod.fst).Nodup`), every `(tid, lp)` entry in
                                           the list equals `lookupTopK topK tid` — no duplicate token ID
                                           can shadow a true logprob!
    2. `canonical_unit_exact_diff`       — Canonical integer-unit comparison has zero float-bucket
                                           ambiguity (`q_w = q_r ↔ |q_w - q_r| = 0`).
    3. `zero_diff_gate_bounds_and_mono`  — `Axial2DScaleTxNumpy`'s hard zero-diff gate
                                           `g(r) = (min(r / eps, 1))^2` (`eps > 0`, `r ≥ 0`) satisfies:
                                           `0 ≤ g(r) ≤ 1`, `g(0) = 0`, and `r₁ ≤ r₂ → g(r₁) ≤ g(r₂)`!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

/-- Lookup first entry for `tid` in a committed top-K list of `(token_id, value)` pairs. -/
def lookupTopK {V : Type} : List (Nat × V) → Nat → Option V
  | [], _ => none
  | (k, v) :: rest, tid => if k == tid then some v else lookupTopK rest tid

/-- Theorem 17A (Duplicate-Token Laundering Prevention — Red-Team Log 2026-10-30):
    If a committed top-K list has pairwise-distinct token IDs (`(topK.map Prod.fst).Nodup`),
    then EVERY `(tid, lp) ∈ topK` is returned uniquely by `lookupTopK topK tid = some lp`!
    No inflated duplicate token ID can hide behind or shadow a true entry. -/
theorem nodup_token_lookup_unique {V : Type} (topK : List (Nat × V)) (tid : Nat) (v : V)
    (hnodup : (topK.map Prod.fst).Nodup)
    (hmem : (tid, v) ∈ topK) :
    lookupTopK topK tid = some v := by
  induction topK with
  | nil => simp at hmem
  | cons entry rest ih =>
    rcases entry with ⟨k, v0⟩
    simp only [List.map_cons, List.nodup_cons] at hnodup
    rcases hnodup with ⟨hk_not_in, hrest_nodup⟩
    simp only [List.mem_cons] at hmem
    unfold lookupTopK
    rcases hmem with heq | hrest_mem
    · cases heq
      simp
    · have hne : k ≠ tid := by
        intro hkt
        apply hk_not_in
        rw [hkt, List.mem_map]
        exact ⟨(tid, v), hrest_mem, rfl⟩
      have hbeq : (k == tid) = false := beq_false_of_ne hne
      simp [hbeq, ih hrest_nodup hrest_mem]

/-- Theorem 17B (Canonical Signed Integer-Unit Exactness — Red-Team Log 2026-10-30):
    Evaluating exact-tier receipts in canonical signed integer units `q_w, q_r : Int`
    eliminates floating-point boundary ambiguity: `q_w = q_r ↔ (q_w - q_r).natAbs = 0`. -/
theorem canonical_unit_exact_diff (q_w q_r : Int) :
    q_w = q_r ↔ (q_w - q_r).natAbs = 0 := by
  omega

section ZeroDiffGate

variable {R : Type} [OrderedField R]

/-- `Axial2DScaleTxNumpy` hard zero-diff monotonicity gate `g(r) = (clip(r / eps, 0, 1))^2` (`llmverify/neural.py:564`). -/
def zeroDiffGate (eps r : R) : R :=
  let u := minR (maxR (r / eps) 0) 1
  u * u

/-- Theorem 17C (Zero-Diff Monotonicity Gate Soundness & Monotonicity):
    For any `eps > 0` and any `r₁ ≤ r₂` (including negative `r₁`):
      1. `zeroDiffGate eps 0 = 0` (bit-exact honest spans ALWAYS score exact `0`!)
      2. `0 ≤ zeroDiffGate eps r₁ ≤ 1`
      3. `zeroDiffGate eps r₁ ≤ zeroDiffGate eps r₂` (monotonic non-decreasing!) -/
theorem zero_diff_gate_bounds_and_mono {eps r1 r2 : R}
    (heps : (0 : R) < eps) (hle : r1 ≤ r2) :
    zeroDiffGate eps 0 = 0 ∧
    (0 : R) ≤ zeroDiffGate eps r1 ∧
    zeroDiffGate eps r1 ≤ 1 ∧
    zeroDiffGate eps r1 ≤ zeroDiffGate eps r2 := by
  have hzero : zeroDiffGate eps 0 = 0 := by
    unfold zeroDiffGate
    rw [zero_div_f]
    have hm0 : maxR (0 : R) 0 = 0 := by unfold maxR; simp [le_refl_f]
    have hm1 : minR (0 : R) 1 = 0 := by unfold minR; simp [zero_le_one_f]
    rw [hm0, hm1, mul_zero_f]
  have hu1_nn : (0 : R) ≤ minR (maxR (r1 / eps) 0) 1 :=
    le_minR (le_maxR_right _ _) zero_le_one_f
  have hu1_le1 : minR (maxR (r1 / eps) 0) 1 ≤ 1 := minR_le_right _ _
  have hu2_nn : (0 : R) ≤ minR (maxR (r2 / eps) 0) 1 :=
    le_minR (le_maxR_right _ _) zero_le_one_f
  have hmax_le : maxR (r1 / eps) 0 ≤ maxR (r2 / eps) 0 :=
    maxR_le (le_trans_f (div_le_div_of_pos_right hle heps) (le_maxR_left _ _)) (le_maxR_right _ _)
  have hu_le : minR (maxR (r1 / eps) 0) 1 ≤ minR (maxR (r2 / eps) 0) 1 := by
    apply le_minR
    · exact le_trans_f (minR_le_left _ _) hmax_le
    · exact minR_le_right _ _
  have hg1_nn : (0 : R) ≤ zeroDiffGate eps r1 := mul_nonneg_f hu1_nn hu1_nn
  have hg1_le1 : zeroDiffGate eps r1 ≤ 1 := by
    unfold zeroDiffGate
    have h1 := mul_le_mul_of_nonneg_left_f hu1_le1 hu1_nn
    rw [mul_one_f] at h1
    exact le_trans_f h1 hu1_le1
  have hg_mono : zeroDiffGate eps r1 ≤ zeroDiffGate eps r2 := by
    unfold zeroDiffGate
    exact le_trans_f (mul_le_mul_of_nonneg_left_f hu_le hu1_nn) (mul_le_mul_of_nonneg_right_f hu_le hu2_nn)
  exact ⟨hzero, hg1_nn, hg1_le1, hg_mono⟩

end ZeroDiffGate

end LLMVerifyProofs
