/-
  VerifyBeforeDisplay.lean
  ------------------------
  Lean 4 Module 22 (Theorems 106–108): Formal analysis of 1-shot targeted malicious text /
  tool-call attacks (`Attack Value >> Stake`), proving:
    - Theorem 106: Async random sampling (`p < 1`) leaves strictly positive expected hack
      delivery `(1 - p) * V_hack > 0` and positive attacker EV whenever `p * S < V_hack`.
    - Theorem 107: 100% synchronous Verify-Before-Display (`p = 1`) collapses single-node
      hack delivery to `0` and guarantees strictly negative attacker EV `-S < 0` for ANY `V_hack`.
    - Theorem 108: Parallel 1-pass synchronous prefill verification (`0 < c_prefill < c_decode`)
      strictly dominates naive 2x redundant decoding (`c_decode + c_prefill < 2 * c_decode`).

  Zero external dependencies, zero `sorry`, zero custom axioms, zero `Classical.choice`!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

/-- Expected unblocked external hack damage under sampling audit rate `p` and hack value `vHack`. -/
def expectedHackDelivery {R : Type} [OrderedField R] (p vHack : R) : R :=
  ((1 : R) - p) * vHack

/-- Attacker expected net profit under async sampling (`p` catch probability, `s` bond slash,
    `vHack` external hack payoff realized whenever delivery is not blocked beforehand). -/
def asyncOneShotAttackerEV {R : Type} [OrderedField R] (p s vHack : R) : R :=
  vHack - p * s

/-- Attacker expected net profit under 100% synchronous Verify-Before-Display (malicious reply
    is blocked before reaching the user, so external payoff is `0`, while bond `s` is slashed). -/
def syncVerifyBeforeDisplayEV {R : Type} [OrderedField R] (s : R) : R :=
  (0 : R) - s

/-- Helper: strict positivity of product of two strictly positive field elements. -/
private theorem mul_pos_local {R : Type} [OrderedField R] {a b : R}
    (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a * b := by
  have hle : (0 : R) ≤ a * b := OrderedField.mul_nonneg ha.1 hb.1
  refine ⟨hle, ?_⟩
  intro hzero
  have ha_ne : a ≠ (0 : R) := fun h => ha.2 h.symm
  have hb_ne : b ≠ (0 : R) := fun h => hb.2 h.symm
  have hmul : OrderedField.inv a * (a * b) = OrderedField.inv a * (0 : R) :=
    congrArg (fun x => OrderedField.inv a * x) hzero.symm
  rw [← mul_assoc_f, mul_comm_f (OrderedField.inv a) a] at hmul
  have hinv : a * OrderedField.inv a = (1 : R) := OrderedField.mul_inv_cancel a ha_ne
  rw [hinv, one_mul_f] at hmul
  have hz : OrderedField.inv a * (0 : R) = (0 : R) := by
    have h1 := left_distrib_f (OrderedField.inv a) (0 : R) (0 : R)
    rw [add_zero_f] at h1
    have h2 : OrderedField.inv a * (0 : R) + (0 : R) = OrderedField.inv a * (0 : R) + OrderedField.inv a * (0 : R) := by
      rw [add_zero_f]; exact h1
    exact (add_left_cancel_f h2).symm
  rw [hz] at hmul
  exact hb_ne hmul

/-- Helper: `a < b → 0 < b - a`. -/
private theorem sub_pos_of_lt_local {R : Type} [OrderedField R] {a b : R}
    (h : a < b) : (0 : R) < b - a := by
  have hle : (0 : R) ≤ b - a := by
    have h1 : -a + a ≤ -a + b := OrderedField.add_le_add_left (-a) h.1
    rw [add_left_neg_f, add_comm_f (-a) b] at h1
    exact h1
  refine ⟨hle, ?_⟩
  intro hz
  have h2 : b - a + a = (0 : R) + a := congrArg (fun x => x + a) hz.symm
  rw [sub_eq_add_neg, add_assoc_f, add_left_neg_f, add_zero_f, zero_add_f] at h2
  exact h.2 h2.symm

/-- Theorem 106: Async Sampling Boundary for 1-Shot Targeted Attacks (`V_hack >> S`) —
    Whenever sampling rate `p < 1` and external hack value `vHack > 0` exceeds `p * s`,
    BOTH expected unblocked hack delivery `(1 - p) * vHack > 0` AND attacker EV `vHack - p * s > 0`. -/
theorem async_sampling_positive_expected_hack_loss
    {R : Type} [OrderedField R] (p s vHack : R)
    (hp : p < (1 : R)) (hv : (0 : R) < vHack) (hbig : p * s < vHack) :
    (0 : R) < expectedHackDelivery p vHack ∧
    (0 : R) < asyncOneShotAttackerEV p s vHack := by
  constructor
  · unfold expectedHackDelivery
    exact mul_pos_local (sub_pos_of_lt_local hp) hv
  · unfold asyncOneShotAttackerEV
    exact sub_pos_of_lt_local hbig

/-- Theorem 107: Synchronous Verify-Before-Display (`p = 1`) —
    Checking 100% of replies before delivery collapses single-node hack delivery to exact `0`
    and makes attacker EV strictly negative (`-s < 0`) regardless of how large `vHack` is! -/
theorem sync_verify_before_display_zero_delivery
    {R : Type} [OrderedField R] (s vHack : R)
    (hs : (0 : R) < s) :
    expectedHackDelivery (1 : R) vHack = (0 : R) ∧
    syncVerifyBeforeDisplayEV s < (0 : R) := by
  constructor
  · unfold expectedHackDelivery
    rw [sub_self_f]
    have h1 := right_distrib_f (0 : R) (0 : R) vHack
    rw [add_zero_f] at h1
    have h2 : (0 : R) * vHack + (0 : R) = (0 : R) * vHack + (0 : R) * vHack := by
      rw [add_zero_f]; exact h1
    exact (add_left_cancel_f h2).symm
  · unfold syncVerifyBeforeDisplayEV
    have hle : (0 : R) - s ≤ (0 : R) := by
      have h1 : -s + (0 : R) ≤ -s + s := OrderedField.add_le_add_left (-s) hs.1
      rw [add_zero_f, add_left_neg_f] at h1
      rw [sub_eq_add_neg, zero_add_f]
      exact h1
    refine ⟨hle, ?_⟩
    intro hz
    rw [sub_eq_add_neg, zero_add_f] at hz
    have h2 : -s + s = (0 : R) + s := congrArg (fun x => x + s) hz
    rw [add_left_neg_f, zero_add_f] at h2
    exact hs.2 h2

/-- Theorem 108: Prefill Verification Cost Advantage —
    Because 1-pass parallel prefill is strictly cheaper than autoregressive decode
    (`cPrefill < cDecode`), 100% synchronous prefill verification costs strictly less than
    naive 2x redundant inference (`cDecode + cPrefill < cDecode + cDecode`). -/
theorem sync_prefill_cost_strictly_below_double_decode
    {R : Type} [OrderedField R] (cDecode cPrefill : R)
    (hlt : cPrefill < cDecode) :
    cDecode + cPrefill < cDecode + cDecode := by
  refine ⟨OrderedField.add_le_add_left cDecode hlt.1, ?_⟩
  intro heq
  exact hlt.2 (add_left_cancel_f heq)

end LLMVerifyProofs
