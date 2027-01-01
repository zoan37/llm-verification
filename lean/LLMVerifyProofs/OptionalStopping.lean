/-
  OptionalStopping.lean
  ---------------------
  Lean 4 Module 26 (Theorems 118–122): First-Principles Finite-Horizon Discrete Optional
  Stopping Theorem (DOST) & End-to-End Discrete Ville's Inequality over Finite Probability Trees.

  Closes the explicit `hsuper` assumption in `EProcess.lean`: instead of assuming the stopped
  process satisfies `E[W_{τ ∧ T}] ≤ E[W_0]`, we construct an explicit finite probability tree
  `WealthTree R`, define adapted stopping rules `τ : List Nat → Bool` (which depend strictly on
  past branch indices `hist : List Nat` and therefore cannot peek ahead), and prove:

    - Theorem 118 (`dost_supermartingale_le_root`):
      For EVERY finite supermartingale `WealthTree R` and EVERY adapted stopping time
      `τ : List Nat → Bool`, `expectedStopped τ hist tree ≤ tree.rootVal`.
    - Theorem 119 (`stopped_at_hit_le_root`):
      For the threshold-hitting stopping time `stoppedAtHit alphaInv tree` (stop at the first
      node with `alphaInv ≤ w`), `stoppedAtHit alphaInv tree ≤ tree.rootVal`.
    - Theorem 120 (`markov_on_stopped_tree`):
      For any nonnegative `WealthTree R` and `0 < alphaInv`,
      `alphaInv * hitProb alphaInv tree ≤ stoppedAtHit alphaInv tree`.
    - Theorem 121 (`ville_inequality_from_first_principles`):
      Composing Theorems 119 & 120 with zero assumed `hsuper` hypothesis:
      `hitProb alphaInv tree ≤ tree.rootVal / alphaInv`.
    - Theorem 122 (`anytime_eprocess_type1_from_scratch`):
      For `tree.rootVal = 1` and `0 < α`, `hitProb (1 / α) tree ≤ α`, plus
      `fair_evalue_step_supermartingale` proving that multiplying wealth `w ≥ 0` by any
      fair e-values (`0 ≤ e_i`, `∑ p_i * e_i ≤ 1`) satisfies the local supermartingale step!

  Zero external dependencies, zero `sorry`, zero custom axioms, zero `Classical.choice`!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

/-- A finite-horizon discrete wealth process tree. Every internal node stores the current
    wealth `w` and a finite list of `(transition_prob, child_subtree)` outcomes. -/
inductive WealthTree (R : Type) where
  | leaf (w : R)
  | branch (w : R) (next : List (R × WealthTree R))

/-- Current wealth at the root of a `WealthTree`. -/
def WealthTree.rootVal {R : Type} : WealthTree R → R
  | .leaf w => w
  | .branch w _ => w

mutual
  /-- Every node wealth and transition probability in the tree is nonnegative. -/
  def AllNonneg {R : Type} [OrderedField R] : WealthTree R → Prop
    | .leaf w => (0 : R) ≤ w
    | .branch w next => (0 : R) ≤ w ∧ AllNonnegList next

  def AllNonnegList {R : Type} [OrderedField R] : List (R × WealthTree R) → Prop
    | [] => True
    | (p, c) :: rest => (0 : R) ≤ p ∧ AllNonneg c ∧ AllNonnegList rest
end

/-- Expected next-step root wealth `∑ p_i * c_i.rootVal` across a branch list. -/
def expectedChildRoot {R : Type} [OrderedField R] : List (R × WealthTree R) → R
  | [] => (0 : R)
  | (p, c) :: rest => p * c.rootVal + expectedChildRoot rest

mutual
  /-- Supermartingale property on a finite probability tree:
      every branch has nonnegative transition weights `p_i ≥ 0`, every child is a
      supermartingale, and `∑ p_i * c_i.rootVal ≤ w`. -/
  def IsSupermartingale {R : Type} [OrderedField R] : WealthTree R → Prop
    | .leaf _ => True
    | .branch w next => IsSupermartingaleList next ∧ expectedChildRoot next ≤ w

  def IsSupermartingaleList {R : Type} [OrderedField R] : List (R × WealthTree R) → Prop
    | [] => True
    | (p, c) :: rest => (0 : R) ≤ p ∧ IsSupermartingale c ∧ IsSupermartingaleList rest
end

mutual
  /-- Expected stopped wealth `E[W_{τ ∧ T}]` for an arbitrary adapted stopping time
      `τ : List Nat → Bool` (depends only on past branch path `hist`). -/
  def expectedStopped {R : Type} [OrderedField R]
      (τ : List Nat → Bool) (hist : List Nat) : WealthTree R → R
    | .leaf w => w
    | .branch w next =>
      if τ hist then w else expectedStoppedList τ hist 0 next

  def expectedStoppedList {R : Type} [OrderedField R]
      (τ : List Nat → Bool) (hist : List Nat) (idx : Nat) : List (R × WealthTree R) → R
    | [] => (0 : R)
    | (p, c) :: rest =>
      p * expectedStopped τ (hist ++ [idx]) c + expectedStoppedList τ hist (idx + 1) rest
end

mutual
  /-- Expected wealth stopped at the first crossing of threshold `alphaInv` (`alphaInv ≤ w`). -/
  def stoppedAtHit {R : Type} [OrderedField R] (alphaInv : R) : WealthTree R → R
    | .leaf w => w
    | .branch w next =>
      if alphaInv ≤ w then w else stoppedAtHitList alphaInv next

  def stoppedAtHitList {R : Type} [OrderedField R] (alphaInv : R) : List (R × WealthTree R) → R
    | [] => (0 : R)
    | (p, c) :: rest => p * stoppedAtHit alphaInv c + stoppedAtHitList alphaInv rest
end

mutual
  /-- Exact crossing probability `P(∃ t ≤ T, W_t ≥ alphaInv)` on the finite tree. -/
  def hitProb {R : Type} [OrderedField R] (alphaInv : R) : WealthTree R → R
    | .leaf w => if alphaInv ≤ w then (1 : R) else (0 : R)
    | .branch w next =>
      if alphaInv ≤ w then (1 : R) else hitProbList alphaInv next

  def hitProbList {R : Type} [OrderedField R] (alphaInv : R) : List (R × WealthTree R) → R
    | [] => (0 : R)
    | (p, c) :: rest => p * hitProb alphaInv c + hitProbList alphaInv rest
end

mutual
  /-- Theorem 118: Finite-Horizon Discrete Optional Stopping Theorem (DOST) —
      For EVERY supermartingale tree and EVERY adapted stopping rule `τ : List Nat → Bool`,
      `E[W_{τ ∧ T}] ≤ W_0`. -/
  theorem dost_supermartingale_le_root {R : Type} [OrderedField R]
      (τ : List Nat → Bool) (hist : List Nat) :
      ∀ (t : WealthTree R), IsSupermartingale t → expectedStopped τ hist t ≤ t.rootVal
    | .leaf w, _ => le_refl_f w
    | .branch w next, ⟨hlist, hstep⟩ => by
      unfold expectedStopped WealthTree.rootVal
      cases τ hist
      · exact le_trans_f (dost_supermartingale_list τ hist 0 next hlist) hstep
      · exact le_refl_f w

  private theorem dost_supermartingale_list {R : Type} [OrderedField R]
      (τ : List Nat → Bool) (hist : List Nat) (idx : Nat) :
      ∀ (next : List (R × WealthTree R)),
        IsSupermartingaleList next →
        expectedStoppedList τ hist idx next ≤ expectedChildRoot next
    | [], _ => le_refl_f (0 : R)
    | (p, c) :: rest, ⟨hp, hc, hrest⟩ => by
      unfold expectedStoppedList expectedChildRoot
      have h1 : p * expectedStopped τ (hist ++ [idx]) c ≤ p * c.rootVal :=
        mul_le_mul_of_nonneg_left_f (dost_supermartingale_le_root τ (hist ++ [idx]) c hc) hp
      have h2 : expectedStoppedList τ hist (idx + 1) rest ≤ expectedChildRoot rest :=
        dost_supermartingale_list τ hist (idx + 1) rest hrest
      exact add_le_add_f h1 h2
end

mutual
  /-- Theorem 119: Threshold-Hitting Optional Stopping —
      Stopping at the first crossing `alphaInv ≤ w` preserves `E[W_{τ_hit ∧ T}] ≤ W_0`. -/
  theorem stopped_at_hit_le_root {R : Type} [OrderedField R] (alphaInv : R) :
      ∀ (t : WealthTree R), IsSupermartingale t → stoppedAtHit alphaInv t ≤ t.rootVal
    | .leaf w, _ => le_refl_f w
    | .branch w next, ⟨hlist, hstep⟩ => by
      unfold stoppedAtHit WealthTree.rootVal
      split
      · exact le_refl_f w
      · exact le_trans_f (stopped_at_hit_list alphaInv next hlist) hstep

  private theorem stopped_at_hit_list {R : Type} [OrderedField R] (alphaInv : R) :
      ∀ (next : List (R × WealthTree R)),
        IsSupermartingaleList next →
        stoppedAtHitList alphaInv next ≤ expectedChildRoot next
    | [], _ => le_refl_f (0 : R)
    | (p, c) :: rest, ⟨hp, hc, hrest⟩ => by
      unfold stoppedAtHitList expectedChildRoot
      have h1 : p * stoppedAtHit alphaInv c ≤ p * c.rootVal :=
        mul_le_mul_of_nonneg_left_f (stopped_at_hit_le_root alphaInv c hc) hp
      have h2 : stoppedAtHitList alphaInv rest ≤ expectedChildRoot rest :=
        stopped_at_hit_list alphaInv rest hrest
      exact add_le_add_f h1 h2
end

mutual
  /-- Theorem 120: Markov Lower Bound on the Threshold-Stopped Tree —
      For any nonnegative wealth tree, `alphaInv * P(hit ≥ alphaInv) ≤ E[W_{τ_hit ∧ T}]`. -/
  theorem markov_on_stopped_tree {R : Type} [OrderedField R] (alphaInv : R) :
      ∀ (t : WealthTree R), AllNonneg t →
        alphaInv * hitProb alphaInv t ≤ stoppedAtHit alphaInv t
    | .leaf w, hw => by
      unfold hitProb stoppedAtHit
      split
      · rename_i hhit
        rw [mul_one_f]
        exact hhit
      · rw [mul_zero_f]
        exact hw
    | .branch w next, ⟨_, hlist⟩ => by
      unfold hitProb stoppedAtHit
      split
      · rename_i hhit
        rw [mul_one_f]
        exact hhit
      · exact markov_on_stopped_list alphaInv next hlist

  private theorem markov_on_stopped_list {R : Type} [OrderedField R] (alphaInv : R) :
      ∀ (next : List (R × WealthTree R)), AllNonnegList next →
        alphaInv * hitProbList alphaInv next ≤ stoppedAtHitList alphaInv next
    | [], _ => by
      unfold hitProbList stoppedAtHitList
      rw [mul_zero_f]
      exact le_refl_f (0 : R)
    | (p, c) :: rest, ⟨hp, hc, hrest⟩ => by
      unfold hitProbList stoppedAtHitList
      rw [left_distrib_f]
      have hcomm : alphaInv * (p * hitProb alphaInv c) = p * (alphaInv * hitProb alphaInv c) := by
        rw [← mul_assoc_f, mul_comm_f alphaInv p, mul_assoc_f]
      rw [hcomm]
      have h1 : p * (alphaInv * hitProb alphaInv c) ≤ p * stoppedAtHit alphaInv c :=
        mul_le_mul_of_nonneg_left_f (markov_on_stopped_tree alphaInv c hc) hp
      have h2 : alphaInv * hitProbList alphaInv rest ≤ stoppedAtHitList alphaInv rest :=
        markov_on_stopped_list alphaInv rest hrest
      exact add_le_add_f h1 h2
end

/-- Theorem 121: End-to-End Discrete Ville's Inequality from First Principles —
    Zero assumed `hsuper` hypothesis! For ANY nonnegative finite supermartingale tree
    and any `alphaInv > 0`, `P(∃ t ≤ T, W_t ≥ alphaInv) ≤ W_0 / alphaInv`. -/
theorem ville_inequality_from_first_principles {R : Type} [OrderedField R]
    (t : WealthTree R) (alphaInv : R)
    (hnn : AllNonneg t) (hsm : IsSupermartingale t) (hpos : (0 : R) < alphaInv) :
    hitProb alphaInv t ≤ t.rootVal / alphaInv := by
  have h1 : alphaInv * hitProb alphaInv t ≤ stoppedAtHit alphaInv t :=
    markov_on_stopped_tree alphaInv t hnn
  have h2 : stoppedAtHit alphaInv t ≤ t.rootVal :=
    stopped_at_hit_le_root alphaInv t hsm
  have h3 : alphaInv * hitProb alphaInv t ≤ t.rootVal := le_trans_f h1 h2
  have h4 : (alphaInv * hitProb alphaInv t) / alphaInv ≤ t.rootVal / alphaInv :=
    div_le_div_of_pos_right h3 hpos
  rw [mul_div_cancel_left_f hpos.2.symm] at h4
  exact h4

/-- Theorem 122: Anytime-Valid E-Process Type-I Error Bound from Scratch —
    When a nonnegative supermartingale starts at `W_0 = 1`, for any significance level
    `0 < α`, `P(∃ t ≤ T, W_t ≥ 1 / α) ≤ α`! -/
theorem anytime_eprocess_type1_from_scratch {R : Type} [OrderedField R]
    (t : WealthTree R) (α : R)
    (hnn : AllNonneg t) (hsm : IsSupermartingale t)
    (hroot : t.rootVal = (1 : R)) (hα : (0 : R) < α) :
    hitProb ((1 : R) / α) t ≤ α := by
  have hinv_pos : (0 : R) < (1 : R) / α := by
    show (0 : R) < (1 : R) * OrderedField.inv α
    rw [one_mul_f]
    exact inv_pos_of_pos hα
  have hv := ville_inequality_from_first_principles t ((1 : R) / α) hnn hsm hinv_pos
  rw [hroot] at hv
  have hrecip : (1 : R) / ((1 : R) / α) = α := by
    have hα_ne : α ≠ (0 : R) := hα.2.symm
    have hinv_ne : (1 : R) / α ≠ (0 : R) := hinv_pos.2.symm
    have hmul : ((1 : R) / α) * α = (1 : R) := div_mul_cancel_f (1 : R) hα_ne
    have hdiv : (((1 : R) / α) * α) / ((1 : R) / α) = (1 : R) / ((1 : R) / α) :=
      congrArg (fun x => x / ((1 : R) / α)) hmul
    rw [mul_div_cancel_left_f hinv_ne] at hdiv
    exact hdiv.symm
  rw [hrecip] at hv
  exact hv

/-- Multiplicative E-Value Step Lemma: multiplying current wealth `w ≥ 0` by any
    conditional transition distribution of fair e-values (`∑ p_i * e_i ≤ 1`) produces
    a valid local supermartingale branch `∑ p_i * (w * e_i) ≤ w`. -/
theorem fair_evalue_step_supermartingale {R : Type} [OrderedField R]
    (w : R) (hw : (0 : R) ≤ w) (steps : List (R × R))
    (hfair : listSum (steps.map (fun pe => pe.1 * pe.2)) ≤ (1 : R)) :
    expectedChildRoot (steps.map (fun pe => (pe.1, WealthTree.leaf (w * pe.2)))) ≤ w := by
  have hsum : ∀ (xs : List (R × R)),
      expectedChildRoot (xs.map (fun pe => (pe.1, WealthTree.leaf (w * pe.2)))) =
        w * listSum (xs.map (fun pe => pe.1 * pe.2)) := by
    intro xs
    induction xs with
    | nil =>
      simp only [List.map, expectedChildRoot, listSum, mul_zero_f]
    | cons hd tl ih =>
      simp only [List.map, expectedChildRoot, WealthTree.rootVal, listSum]
      rw [ih, left_distrib_f]
      have hcomm : hd.1 * (w * hd.2) = w * (hd.1 * hd.2) := by
        rw [← mul_assoc_f, mul_comm_f hd.1 w, mul_assoc_f]
      rw [hcomm]
  rw [hsum steps]
  have hle := mul_le_mul_of_nonneg_left_f hfair hw
  rw [mul_one_f] at hle
  exact hle

end LLMVerifyProofs
