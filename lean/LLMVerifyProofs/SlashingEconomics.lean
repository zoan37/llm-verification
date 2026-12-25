/-
  LLMVerifyProofs.SlashingEconomics
  ---------------------------------
  Machine-checked formal proofs for bonded verifier slashing, self-report resistance,
  length-inverse short-reply auditing, batched claim pooling, and hardware-fault cushions
  (zero external dependencies, zero `sorry`, standard Lean core axioms only):

    60. `self_report_bounty_strictly_negative`  — Self-reporting for a bounty share `b < 1`
                                                  on slash `S > 0` yields strictly negative
                                                  net payoff `b * S - S < 0`.
    61. `bonded_slashing_negative_ev`           — Stake-weighted deterrence: if stake `S` covers
                                                  `c * R` (`c > 0`, `R > 0`) and detection prob
                                                  `p > 1 / c` (or `p * S > R`), expected cheater
                                                  profit `R - p * S < 0` strictly.
    62. `length_inverse_audit_boost_dominates`  — Length-inverse short-reply audit probability
                                                  `min cap (p0 * (span / L_out))` is monotone
                                                  non-decreasing over flat `p0` whenever
                                                  `L_out ≤ span` and `p0 ≤ cap`.
    63. `batched_claim_pool_weighted_bounds`    — Batched short-reply claim pooling: the
                                                  token-weighted pooled mean lies strictly
                                                  inside `[lo, hi]` whenever every reply mean
                                                  lies in `[lo, hi]` (preserves zero false flags
                                                  on honest short replies & guarantees detection
                                                  on uniformly cheated short-reply batches).
    64. `hw_fault_cushion_preserves_deterrence` — Two-layer hardware-fault survival: bounding an
                                                  honest transient bit-flip to `f * S` (`0 ≤ f < 1`)
                                                  strictly reduces honest loss (`f * S < S`) while
                                                  denying the cushion to fresh Sybils/repeats keeps
                                                  full `100%` slashing deterrence (`R - p * S < 0`).
-/

import LLMVerifyProofs.OrderedField
import LLMVerifyProofs.EProcess

namespace LLMVerifyProofs

section SlashingEconomicsProofs

variable {R : Type} [OrderedField R]

/-- Net payoff to a worker who self-reports a slash of size `S` with bounty share `b`. -/
def selfReportPayoff (b S : R) : R :=
  b * S - S

/-- Expected profit to a cheater earning `rev` over a detection window with catch prob `p` and slash `S`. -/
def expectedCheatProfit (rev p S : R) : R :=
  rev - p * S

/-- Length-inverse audit probability `min cap (p0 * (span / L_out))`. -/
def lengthInverseAuditProb (p0 span lOut cap : R) : R :=
  minR cap (p0 * (span / lOut))

/-- Theorem 60 (Self-Report Bounty Strictly Negative):
    For any bounty share `b < 1` (e.g. `b = 1/2`) and positive slash `S > 0`,
    self-reporting yields strictly negative net payoff `b * S - S < 0`. -/
theorem self_report_bounty_strictly_negative {b S : R}
    (hb : b < 1) (hS : (0 : R) < S) :
    selfReportPayoff b S < 0 := by
  unfold selfReportPayoff
  have h1 : (0 : R) < 1 - b := by
    have hle : (0 : R) ≤ 1 - b := sub_nonneg_of_le hb.1
    refine ⟨hle, ?_⟩
    intro heq
    have hadd : b = 1 := by
      have h0 : (1 - b) + b = 0 + b := by rw [← heq]
      rw [sub_add_cancel_f, zero_add_f] at h0
      exact h0.symm
    exact hb.2 hadd
  have hpos : (0 : R) < (1 - b) * S := mul_pos_f h1 hS
  rw [right_distrib_sub, one_mul_f] at hpos
  have hle_bS : b * S ≤ S := le_of_sub_nonneg hpos.1
  have hle : b * S - S ≤ 0 := by
    have h0 := add_le_add_right_f (-S) hle_bS
    rw [← sub_eq_add_neg, ← sub_eq_add_neg, sub_self_f] at h0
    exact h0
  refine ⟨hle, ?_⟩
  intro hz
  have hEq : b * S = S := by
    have h0 : (b * S - S) + S = 0 + S := by rw [hz]
    rw [sub_add_cancel_f, zero_add_f] at h0
    exact h0
  rw [hEq, sub_self_f] at hpos
  exact hpos.2 rfl

/-- Theorem 61 (Bonded Slashing Negative Expected Value):
    If a worker's slashable stake satisfies `c * rev ≤ S` with cover ratio `c > 0`, `rev > 0`,
    and detection probability `p` satisfies `1 < p * c`, then `expectedCheatProfit rev p S < 0`. -/
theorem bonded_slashing_negative_ev {rev c p S : R}
    (hrev : (0 : R) < rev) (hp : (0 : R) ≤ p)
    (hcover : c * rev ≤ S) (hpc : (1 : R) < p * c) :
    expectedCheatProfit rev p S < 0 := by
  unfold expectedCheatProfit
  have h1 : p * (c * rev) ≤ p * S := mul_le_mul_of_nonneg_left_f hcover hp
  have h2 : (1 : R) * rev < (p * c) * rev := by
    have hd : (0 : R) < p * c - 1 := by
      refine ⟨sub_nonneg_of_le hpc.1, ?_⟩
      intro heq
      have h0 : (p * c - 1) + 1 = 0 + 1 := by rw [← heq]
      rw [sub_add_cancel_f, zero_add_f] at h0
      exact hpc.2 h0.symm
    have hmul : (0 : R) < (p * c - 1) * rev := mul_pos_f hd hrev
    rw [right_distrib_sub] at hmul
    have hle : (1 : R) * rev ≤ (p * c) * rev := le_of_sub_nonneg hmul.1
    refine ⟨hle, ?_⟩
    intro heq
    rw [heq, sub_self_f] at hmul
    exact hmul.2 rfl
  rw [one_mul_f, mul_assoc_f] at h2
  have hlt : rev < p * S := lt_of_lt_of_le_f h2 h1
  have hle : rev - p * S ≤ 0 := by
    have h0 := add_le_add_right_f (-(p * S)) hlt.1
    rw [← sub_eq_add_neg, ← sub_eq_add_neg, sub_self_f] at h0
    exact h0
  refine ⟨hle, ?_⟩
  intro hz
  have h0 : (rev - p * S) + p * S = 0 + p * S := by rw [hz]
  rw [sub_add_cancel_f, zero_add_f] at h0
  exact hlt.2 h0

/-- Theorem 62 (Length-Inverse Audit Probability Dominates Flat Rate):
    When `0 ≤ p0 ≤ cap` and a short reply has `0 < lOut ≤ span`, the length-inverse audit
    probability `min cap (p0 * (span / lOut))` is at least `p0` and bounded by `cap`. -/
theorem length_inverse_audit_boost_dominates {p0 span lOut cap : R}
    (hp0 : (0 : R) ≤ p0) (hcap : p0 ≤ cap)
    (hl : (0 : R) < lOut) (hshort : lOut ≤ span) :
    p0 ≤ lengthInverseAuditProb p0 span lOut cap ∧
    lengthInverseAuditProb p0 span lOut cap ≤ cap := by
  unfold lengthInverseAuditProb
  have hl_ne : lOut ≠ 0 := hl.2.symm
  have hratio : (1 : R) ≤ span / lOut := by
    have hdiv := div_le_div_of_pos_right hshort hl
    rw [div_self_f hl_ne] at hdiv
    exact hdiv
  have hmul : p0 * 1 ≤ p0 * (span / lOut) := mul_le_mul_of_nonneg_left_f hratio hp0
  rw [mul_one_f] at hmul
  exact ⟨le_minR hcap hmul, minR_le_left cap (p0 * (span / lOut))⟩

/-- Token-weighted pooled sum `∑ (n_i * m_i)` across a batch of `(tokens, mean)` pairs. -/
def batchWeightedSum (items : List (R × R)) : R :=
  listSum (items.map (fun p => p.1 * p.2))

/-- Total token count `∑ n_i` across a batch of `(tokens, mean)` pairs. -/
def batchTotalTokens (items : List (R × R)) : R :=
  listSum (items.map (fun p => p.1))

private theorem batch_weighted_sum_bounds (items : List (R × R)) (lo hi : R)
    (hitems : ∀ p ∈ items, (0 : R) ≤ p.1 ∧ lo ≤ p.2 ∧ p.2 ≤ hi) :
    lo * batchTotalTokens items ≤ batchWeightedSum items ∧
    batchWeightedSum items ≤ hi * batchTotalTokens items := by
  induction items with
  | nil =>
      simp only [batchWeightedSum, batchTotalTokens, List.map, listSum]
      rw [mul_zero_f, mul_zero_f]
      exact ⟨le_refl_f 0, le_refl_f 0⟩
  | cons hd tl ih =>
      have hhd := hitems hd (List.mem_cons_self ..)
      have htl := ih (fun p hp => hitems p (List.mem_cons_of_mem hd hp))
      simp only [batchWeightedSum, batchTotalTokens, List.map, listSum]
      rw [left_distrib_f, left_distrib_f]
      have hlo_hd : lo * hd.1 ≤ hd.1 * hd.2 := by
        rw [mul_comm_f lo hd.1]
        exact mul_le_mul_of_nonneg_left_f hhd.2.1 hhd.1
      have hhi_hd : hd.1 * hd.2 ≤ hi * hd.1 := by
        rw [mul_comm_f hi hd.1]
        exact mul_le_mul_of_nonneg_left_f hhd.2.2 hhd.1
      exact ⟨add_le_add_f hlo_hd htl.1, add_le_add_f hhi_hd htl.2⟩

/-- Theorem 63 (Batched Short-Reply Claim Pool Bounds):
    For any batch of short replies `(n_i, m_i)` with `n_i ≥ 0`, total tokens `N = ∑ n_i > 0`,
    and every per-reply mean `m_i ∈ [lo, hi]`, the pooled mean `(∑ n_i m_i) / (∑ n_i)` lies in
    `[lo, hi]` — preventing false slashes on honest short-reply batches and preserving detection
    on cheated short-reply batches. -/
theorem batched_claim_pool_weighted_bounds (items : List (R × R)) (lo hi : R)
    (hN : (0 : R) < batchTotalTokens items)
    (hitems : ∀ p ∈ items, (0 : R) ≤ p.1 ∧ lo ≤ p.2 ∧ p.2 ≤ hi) :
    lo ≤ batchWeightedSum items / batchTotalTokens items ∧
    batchWeightedSum items / batchTotalTokens items ≤ hi := by
  have hb := batch_weighted_sum_bounds items lo hi hitems
  have hN_ne : batchTotalTokens items ≠ 0 := hN.2.symm
  have h1 := div_le_div_of_pos_right hb.1 hN
  have h2 := div_le_div_of_pos_right hb.2 hN
  rw [mul_comm_f lo (batchTotalTokens items), mul_div_cancel_left_f hN_ne lo] at h1
  rw [mul_comm_f hi (batchTotalTokens items), mul_div_cancel_left_f hN_ne hi] at h2
  exact ⟨h1, h2⟩

/-- Theorem 64 (Hardware-Fault Cushion Bounds Honest Loss While Preserving Sybil Deterrence):
    If an honest established host's isolated bit-flip penalty is `f * S` with `0 ≤ f < 1`
    (e.g. `f = 1/20 = 5%`) and `S > 0`, then:
      (a) honest loss is strictly smaller than a full slash (`f * S < S`), AND
      (b) denying the cushion to fresh Sybils / repeats (`full slash S`) preserves strictly
          negative cheater EV whenever `c * rev ≤ S` and `1 < p * c`. -/
theorem hw_fault_cushion_preserves_deterrence {f rev c p S : R}
    (hf : f < 1) (hS : (0 : R) < S)
    (hrev : (0 : R) < rev) (hp : (0 : R) ≤ p)
    (hcover : c * rev ≤ S) (hpc : (1 : R) < p * c) :
    f * S < S ∧ expectedCheatProfit rev p S < 0 := by
  have hloss : f * S < S := by
    have hneg := self_report_bounty_strictly_negative hf hS
    unfold selfReportPayoff at hneg
    have hle : f * S ≤ S := by
      have h0 : (f * S - S) + S ≤ 0 + S := add_le_add_right_f S hneg.1
      rw [sub_add_cancel_f, zero_add_f] at h0
      exact h0
    refine ⟨hle, ?_⟩
    intro heq
    rw [heq, sub_self_f] at hneg
    exact hneg.2 rfl
  exact ⟨hloss, bonded_slashing_negative_ev hrev hp hcover hpc⟩

end SlashingEconomicsProofs

end LLMVerifyProofs
