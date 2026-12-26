/-
  CommitDelayCommittee.lean
  -------------------------
  Lean 4 Module 24 (Theorems 112–114): Formal analysis of Same-Block Committee Selection
  ("Block-Grinding") vs. Future-Blockhash Commit-Delay (`appealFraudChallenge` -> `finalizeAppealCommittee`).

    - Theorem 112 (`commit_delay_equals_single_shot`):
      Under future-blockhash commit-delay (`k = 1` blind draw), capture probability equals
      exact single-shot `p`: `grindingCaptureProb p 1 = p`.
    - Theorem 113 (`block_grinding_strictly_amplifies_capture`):
      Whenever `0 < p < 1`, allowing `k = m + 2` same-block grinding opportunities strictly
      amplifies cartel committee capture above single-shot (`p < grindingCaptureProb p (m + 2)`)
      while staying `< 1`.
    - Theorem 114 (`commit_delay_strictly_reduces_cartel_ev`):
      Because `cartelAppealEV p sSaved sBond = p * sSaved - (1 - p) * sBond` is strictly
      increasing in capture probability `p` whenever `0 < sSaved + sBond`, collapsing capture
      from `pGrind` back to `pSingle < pGrind` strictly reduces cartel expected value!

  Zero external dependencies, zero `sorry`, zero custom axioms, zero `Classical.choice`!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

/-- Exact integer power in any `OrderedField R`. -/
def powField {R : Type} [OrderedField R] (x : R) : Nat → R
  | 0 => (1 : R)
  | n + 1 => x * powField x n

/-- Probability that at least one of `k` independent blocks yields a favorable committee draw. -/
def grindingCaptureProb {R : Type} [OrderedField R] (p : R) (k : Nat) : R :=
  (1 : R) - powField ((1 : R) - p) k

/-- Cartel expected appeal payoff given committee capture probability `pCap`, saved slash `sSaved`,
    and downside cost `sBond` if honest committee rules against the cartel. -/
def cartelAppealEV {R : Type} [OrderedField R] (pCap sSaved sBond : R) : R :=
  pCap * sSaved - ((1 : R) - pCap) * sBond

private theorem mul_pos_c {R : Type} [OrderedField R] {a b : R}
    (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a * b := by
  have hle : (0 : R) ≤ a * b := OrderedField.mul_nonneg ha.1 hb.1
  refine ⟨hle, ?_⟩
  intro hz
  have ha_ne : a ≠ (0 : R) := fun h => ha.2 h.symm
  have hb_ne : b ≠ (0 : R) := fun h => hb.2 h.symm
  have hmul : OrderedField.inv a * (a * b) = OrderedField.inv a * (0 : R) :=
    congrArg (fun x => OrderedField.inv a * x) hz.symm
  rw [← mul_assoc_f, mul_comm_f (OrderedField.inv a) a] at hmul
  have hinv : a * OrderedField.inv a = (1 : R) := OrderedField.mul_inv_cancel a ha_ne
  rw [hinv, one_mul_f] at hmul
  have hz0 : OrderedField.inv a * (0 : R) = (0 : R) := by
    have h1 := left_distrib_f (OrderedField.inv a) (0 : R) (0 : R)
    rw [add_zero_f] at h1
    have h2 : OrderedField.inv a * (0 : R) + (0 : R) = OrderedField.inv a * (0 : R) + OrderedField.inv a * (0 : R) := by
      rw [add_zero_f]; exact h1
    exact (add_left_cancel_f h2).symm
  rw [hz0] at hmul
  exact hb_ne hmul

private theorem sub_pos_c {R : Type} [OrderedField R] {a b : R} (h : a < b) : (0 : R) < b - a := by
  have hle : (0 : R) ≤ b - a := by
    have h1 : -a + a ≤ -a + b := OrderedField.add_le_add_left (-a) h.1
    rw [add_left_neg_f, add_comm_f (-a) b] at h1
    exact h1
  refine ⟨hle, ?_⟩
  intro hz
  have h2 : b - a + a = (0 : R) + a := congrArg (fun x => x + a) hz.symm
  rw [sub_eq_add_neg, add_assoc_f, add_left_neg_f, add_zero_f, zero_add_f] at h2
  exact h.2 h2.symm

private theorem lt_of_sub_pos_c {R : Type} [OrderedField R] {a b : R} (h : (0 : R) < b - a) : a < b := by
  have hle : a ≤ b := by
    have h1 : a + (0 : R) ≤ a + (b - a) := OrderedField.add_le_add_left a h.1
    rw [add_zero_f, sub_eq_add_neg, add_comm_f b (-a), ← add_assoc_f, add_right_neg_f, zero_add_f] at h1
    exact h1
  refine ⟨hle, ?_⟩
  intro heq
  rw [heq, sub_self_f] at h
  exact h.2 rfl

private theorem powField_pos_and_lt_one {R : Type} [OrderedField R] {q : R}
    (hq0 : (0 : R) < q) (hq1 : q < (1 : R)) :
    ∀ n : Nat, (0 : R) < powField q (n + 1) ∧ powField q (n + 1) < (1 : R)
  | 0 => by
    simp only [powField]
    rw [mul_one_f]
    exact ⟨hq0, hq1⟩
  | n + 1 => by
    have ih := powField_pos_and_lt_one hq0 hq1 n
    have hpos : (0 : R) < q * powField q (n + 1) := mul_pos_c hq0 ih.1
    have hdiff : (1 : R) - q * powField q (n + 1) = ((1 : R) - q) + q * ((1 : R) - powField q (n + 1)) := by
      have h1 : q * ((1 : R) - powField q (n + 1)) = q + -(q * powField q (n + 1)) := by
        rw [sub_eq_add_neg, left_distrib_f, mul_one_f, mul_neg_f]
      rw [h1, sub_eq_add_neg, sub_eq_add_neg, add_assoc_f, ← add_assoc_f (-q) q _, add_left_neg_f, zero_add_f]
    have h1p : (0 : R) < (1 : R) - q := sub_pos_c hq1
    have h2p : (0 : R) < q * ((1 : R) - powField q (n + 1)) := mul_pos_c hq0 (sub_pos_c ih.2)
    have hsum_pos : (0 : R) < ((1 : R) - q) + q * ((1 : R) - powField q (n + 1)) := by
      have hle1 : (0 : R) ≤ ((1 : R) - q) + q * ((1 : R) - powField q (n + 1)) := by
        have ha : ((1 : R) - q) + (0 : R) ≤ ((1 : R) - q) + q * ((1 : R) - powField q (n + 1)) :=
          OrderedField.add_le_add_left ((1 : R) - q) h2p.1
        rw [add_zero_f] at ha
        exact OrderedField.le_trans h1p.1 ha
      refine ⟨hle1, ?_⟩
      intro hz
      have hle2 : (1 : R) - q ≤ (0 : R) := by
        have h' : (1 : R) - q + (0 : R) ≤ (1 : R) - q + q * ((1 : R) - powField q (n + 1)) :=
          OrderedField.add_le_add_left ((1 : R) - q) h2p.1
        rw [add_zero_f, ← hz] at h'
        exact h'
      exact h1p.2 (OrderedField.le_antisymm h1p.1 hle2)
    rw [← hdiff] at hsum_pos
    exact ⟨hpos, lt_of_sub_pos_c hsum_pos⟩

/-- Theorem 112: Future-Blockhash Commit-Delay Single-Shot Identity (`k = 1`) —
    Committing an appeal before the future entropy block fixes capture probability to exact `p`. -/
theorem commit_delay_equals_single_shot {R : Type} [OrderedField R] (p : R) :
    grindingCaptureProb p 1 = p := by
  simp only [grindingCaptureProb, powField]
  rw [mul_one_f, sub_eq_add_neg, sub_eq_add_neg, neg_add_f, neg_neg_f, ← add_assoc_f, add_right_neg_f, zero_add_f]

/-- Theorem 113: Same-Block Grinding Strictly Amplifies Committee Capture (`k >= 2`) —
    For any `0 < p < 1` and any grinding window `k = m + 2 >= 2`,
    `p < grindingCaptureProb p (m + 2) < 1`. -/
theorem block_grinding_strictly_amplifies_capture
    {R : Type} [OrderedField R] (p : R) (m : Nat)
    (hp0 : (0 : R) < p) (hp1 : p < (1 : R)) :
    p < grindingCaptureProb p (m + 2) ∧ grindingCaptureProb p (m + 2) < (1 : R) := by
  have hq0 : (0 : R) < (1 : R) - p := sub_pos_c hp1
  have hq1 : (1 : R) - p < (1 : R) := by
    have hdiff : (1 : R) - ((1 : R) - p) = p := by
      rw [sub_eq_add_neg, sub_eq_add_neg, neg_add_f, neg_neg_f, ← add_assoc_f, add_right_neg_f, zero_add_f]
    exact lt_of_sub_pos_c (by rw [hdiff]; exact hp0)
  have hpow := powField_pos_and_lt_one hq0 hq1 m
  constructor
  · -- Show `p < 1 - q * powField q (m + 1)`, i.e. `q * powField q (m + 1) < q`
    have hdiff : grindingCaptureProb p (m + 2) - p = ((1 : R) - p) * ((1 : R) - powField ((1 : R) - p) (m + 1)) := by
      unfold grindingCaptureProb
      change (1 : R) - ((1 : R) - p) * powField ((1 : R) - p) (m + 1) - p =
        ((1 : R) - p) * ((1 : R) - powField ((1 : R) - p) (m + 1))
      rw [sub_eq_add_neg ((1 : R) - _) p, sub_eq_add_neg (1 : R) _,
          add_comm_f (1 : R) _, add_assoc_f, add_comm_f (1 : R) (-p),
          add_comm_f (-p) (1 : R), ← sub_eq_add_neg (1 : R) p, add_comm_f _ ((1 : R) - p)]
      rw [sub_eq_add_neg (1 : R) (powField _ _), left_distrib_f, mul_one_f, mul_neg_f]
    have hpos : (0 : R) < grindingCaptureProb p (m + 2) - p := by
      rw [hdiff]
      exact mul_pos_c hq0 (sub_pos_c hpow.2)
    exact lt_of_sub_pos_c hpos
  · -- Show `1 - powField q (m + 2) < 1`, i.e. `0 < powField q (m + 2)`
    have hpos2 : (0 : R) < powField ((1 : R) - p) (m + 2) := mul_pos_c hq0 hpow.1
    have hdiff : (1 : R) - grindingCaptureProb p (m + 2) = powField ((1 : R) - p) (m + 2) := by
      unfold grindingCaptureProb
      rw [sub_eq_add_neg, sub_eq_add_neg, neg_add_f, neg_neg_f, ← add_assoc_f, add_right_neg_f, zero_add_f]
    exact lt_of_sub_pos_c (by rw [hdiff]; exact hpos2)

/-- Theorem 114: Future-Blockhash Commit-Delay Strictly Reduces Cartel Appeal EV —
    Whenever `pSingle < pGrind` and `0 < sSaved + sBond`,
    `cartelAppealEV pSingle sSaved sBond < cartelAppealEV pGrind sSaved sBond`. -/
theorem commit_delay_strictly_reduces_cartel_ev
    {R : Type} [OrderedField R] (pSingle pGrind sSaved sBond : R)
    (hlt : pSingle < pGrind) (hs : (0 : R) < sSaved + sBond) :
    cartelAppealEV pSingle sSaved sBond < cartelAppealEV pGrind sSaved sBond := by
  have hdiff : cartelAppealEV pGrind sSaved sBond - cartelAppealEV pSingle sSaved sBond =
      (pGrind - pSingle) * (sSaved + sBond) := by
    unfold cartelAppealEV
    have hrew : ∀ p : R, p * sSaved - ((1 : R) - p) * sBond = p * (sSaved + sBond) - sBond := by
      intro p
      rw [sub_eq_add_neg (1 : R) p, right_distrib_f, one_mul_f, neg_mul_f,
          sub_eq_add_neg (p * sSaved), neg_add_f, neg_neg_f,
          ← add_assoc_f, add_comm_f (p * sSaved) (-sBond), add_assoc_f,
          ← left_distrib_f, add_comm_f (-sBond), ← sub_eq_add_neg]
    rw [hrew pGrind, hrew pSingle]
    rw [sub_eq_add_neg (pGrind * (sSaved + sBond) - sBond),
        sub_eq_add_neg (pSingle * (sSaved + sBond)),
        neg_add_f, neg_neg_f,
        sub_eq_add_neg (pGrind * (sSaved + sBond)),
        add_assoc_f (pGrind * (sSaved + sBond)),
        ← add_assoc_f (-sBond), add_comm_f (-sBond) (-(pSingle * (sSaved + sBond))),
        add_assoc_f (-(pSingle * (sSaved + sBond))), add_left_neg_f, add_zero_f,
        ← neg_mul_f, ← right_distrib_f, ← sub_eq_add_neg]
  have hpos : (0 : R) < cartelAppealEV pGrind sSaved sBond - cartelAppealEV pSingle sSaved sBond := by
    rw [hdiff]
    exact mul_pos_c (sub_pos_c hlt) hs
  exact lt_of_sub_pos_c hpos

end LLMVerifyProofs
