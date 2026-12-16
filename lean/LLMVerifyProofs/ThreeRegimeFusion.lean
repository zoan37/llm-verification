/-
  LLMVerifyProofs.ThreeRegimeFusion
  ---------------------------------
  Machine-checked formal proofs for Suites 139–145 (`ThreeRegimeConformalVerifier` 3-channel
  Vovk–Wang fusion, zero-false-positive `G_argmax` greedy self-consistency refutation, and
  positive-scale invariance of conformal ranking — zero external dependencies, zero `sorry`):

    54. `three_channel_vovk_wang_fair`       — Convex 3-channel Vovk–Wang fusion
                                               `w1*E1 + w2*E2 + w3*E3` (`w1+w2+w3 = 1`, `wi ≥ 0`)
                                               preserves `E[W] ≤ 1` (exact Type-I error control
                                               for shipped `1/3 BB_hi + 1/3 BB_lo + 1/3 ComboZ`).
    55. `three_channel_vovk_wang_dominates`  — Pointwise dominance: `wi * Ei ≤ threeChannelFusion`
                                               for all three channels (`i = 1, 2, 3`).
    56. `three_channel_equal_threshold`      — Equal-weight `1/3` crossing guarantee: if ANY
                                               single channel satisfies `3 * τ ≤ Ei`, the fused
                                               3-channel e-value crosses `τ` (`τ ≤ W`).
    57. `greedy_argmax_self_regret_zero`     — If emitted token `y` is a true greedy argmax
                                               (`∀ k ∈ vocab, s k ≤ s y`), then `greedySelfRegret s k y = 0`
                                               for every candidate `k ∈ vocab`.
    58. `greedy_argmax_refutation_sound`     — Zero-FP soundness of `G_argmax` (Suites 141 & 143):
                                               if ANY token `k ∈ vocab` has strictly positive
                                               self-regret `0 < s k - s y`, then exact deterministic
                                               `T = 0` argmax decoding is mathematically refuted.
    59. `positive_scale_preserves_order`     — Dividing scores by any positive SKU scale `c > 0`
                                               strictly preserves `≤` and `<` orderings
                                               (`a ≤ b ↔ a / c ≤ b / c`), preserving exact
                                               conformal rank counts.
-/

import LLMVerifyProofs.OrderedField
import LLMVerifyProofs.EProcess

namespace LLMVerifyProofs

section ThreeRegimeFusionProofs

variable {R : Type} [OrderedField R]

/-- Convex 3-channel Vovk–Wang e-value fusion `w1 * e1 + w2 * e2 + w3 * e3`. -/
def threeChannelFusion (w1 w2 w3 e1 e2 e3 : R) : R :=
  w1 * e1 + w2 * e2 + w3 * e3

/-- Equal-weight 3-channel fusion `(e1 + e2 + e3) / 3` (`ThreeRegimeConformalVerifier`). -/
def equalThreeChannel (e1 e2 e3 : R) : R :=
  let three : R := (1 : R) + 1 + 1
  threeChannelFusion (1 / three) (1 / three) (1 / three) e1 e2 e3

/-- Greedy `T = 0` self-regret `max(0, s(k) - s(y))` comparing candidate `k` to emitted `y`. -/
def greedySelfRegret {Ω : Type} (s : Ω → R) (k y : Ω) : R :=
  maxR 0 (s k - s y)

/-- Theorem 54 (3-Channel Vovk–Wang Arithmetic Fusion Fairness):
    For nonnegative weights `w1, w2, w3 ≥ 0` summing to `1` and fair e-values
    `E[E1] ≤ 1`, `E[E2] ≤ 1`, `E[E3] ≤ 1`, the fused 3-channel e-value satisfies `E[W] ≤ 1`. -/
theorem three_channel_vovk_wang_fair {Ω : Type} (outcomes : List Ω)
    (p E1 E2 E3 : Ω → R) (w1 w2 w3 : R)
    (hw1 : (0 : R) ≤ w1) (hw2 : (0 : R) ≤ w2) (hw3 : (0 : R) ≤ w3)
    (hsum : w1 + w2 + w3 = 1)
    (hf1 : discExp outcomes p E1 ≤ 1)
    (hf2 : discExp outcomes p E2 ≤ 1)
    (hf3 : discExp outcomes p E3 ≤ 1) :
    discExp outcomes p (fun ω => threeChannelFusion w1 w2 w3 (E1 ω) (E2 ω) (E3 ω)) ≤ 1 := by
  unfold discExp threeChannelFusion
  have hmap : outcomes.map (fun ω => p ω * (w1 * E1 ω + w2 * E2 ω + w3 * E3 ω)) =
              outcomes.map (fun ω => (w1 * (p ω * E1 ω) + w2 * (p ω * E2 ω)) + w3 * (p ω * E3 ω)) := by
    apply List.map_congr_left
    intro ω _
    rw [left_distrib_f, left_distrib_f]
    have hA : p ω * (w1 * E1 ω) = w1 * (p ω * E1 ω) := by
      rw [← mul_assoc_f, mul_comm_f (p ω) w1, mul_assoc_f]
    have hB : p ω * (w2 * E2 ω) = w2 * (p ω * E2 ω) := by
      rw [← mul_assoc_f, mul_comm_f (p ω) w2, mul_assoc_f]
    have hC : p ω * (w3 * E3 ω) = w3 * (p ω * E3 ω) := by
      rw [← mul_assoc_f, mul_comm_f (p ω) w3, mul_assoc_f]
    rw [hA, hB, hC]
  rw [hmap, listSum_map_add, listSum_map_add,
      listSum_map_mul_left, listSum_map_mul_left, listSum_map_mul_left]
  have h1 : w1 * listSum (outcomes.map (fun ω => p ω * E1 ω)) ≤ w1 * 1 :=
    mul_le_mul_of_nonneg_left_f hf1 hw1
  have h2 : w2 * listSum (outcomes.map (fun ω => p ω * E2 ω)) ≤ w2 * 1 :=
    mul_le_mul_of_nonneg_left_f hf2 hw2
  have h3 : w3 * listSum (outcomes.map (fun ω => p ω * E3 ω)) ≤ w3 * 1 :=
    mul_le_mul_of_nonneg_left_f hf3 hw3
  rw [mul_one_f] at h1 h2 h3
  have h12 := add_le_add_f h1 h2
  have h123 := add_le_add_f h12 h3
  rw [hsum] at h123
  exact h123

/-- Theorem 55 (3-Channel Vovk–Wang Pointwise Dominance):
    For nonnegative weights and nonnegative channels, `threeChannelFusion` dominates each
    weighted channel individually: `w1*e1 ≤ W`, `w2*e2 ≤ W`, `w3*e3 ≤ W`. -/
theorem three_channel_vovk_wang_dominates {w1 w2 w3 e1 e2 e3 : R}
    (hw1 : (0 : R) ≤ w1) (hw2 : (0 : R) ≤ w2) (hw3 : (0 : R) ≤ w3)
    (he1 : (0 : R) ≤ e1) (he2 : (0 : R) ≤ e2) (he3 : (0 : R) ≤ e3) :
    w1 * e1 ≤ threeChannelFusion w1 w2 w3 e1 e2 e3 ∧
    w2 * e2 ≤ threeChannelFusion w1 w2 w3 e1 e2 e3 ∧
    w3 * e3 ≤ threeChannelFusion w1 w2 w3 e1 e2 e3 := by
  unfold threeChannelFusion
  have hp1 : (0 : R) ≤ w1 * e1 := mul_nonneg_f hw1 he1
  have hp2 : (0 : R) ≤ w2 * e2 := mul_nonneg_f hw2 he2
  have hp3 : (0 : R) ≤ w3 * e3 := mul_nonneg_f hw3 he3
  refine ⟨?_, ?_, ?_⟩
  · have h12 : w1 * e1 ≤ w1 * e1 + w2 * e2 := by
      have := add_le_add_left_f (w1 * e1) hp2
      rw [add_zero_f] at this; exact this
    have h123 : w1 * e1 + w2 * e2 ≤ w1 * e1 + w2 * e2 + w3 * e3 := by
      have := add_le_add_left_f (w1 * e1 + w2 * e2) hp3
      rw [add_zero_f] at this; exact this
    exact le_trans_f h12 h123
  · have h12 : w2 * e2 ≤ w1 * e1 + w2 * e2 := by
      have := add_le_add_right_f (w2 * e2) hp1
      rw [zero_add_f] at this; exact this
    have h123 : w1 * e1 + w2 * e2 ≤ w1 * e1 + w2 * e2 + w3 * e3 := by
      have := add_le_add_left_f (w1 * e1 + w2 * e2) hp3
      rw [add_zero_f] at this; exact this
    exact le_trans_f h12 h123
  · have hp12 : (0 : R) ≤ w1 * e1 + w2 * e2 := by
      have := add_le_add_f hp1 hp2
      rw [add_zero_f] at this; exact this
    have := add_le_add_right_f (w3 * e3) hp12
    rw [zero_add_f] at this; exact this

private theorem three_pos : (0 : R) < (1 : R) + 1 + 1 := by
  have h1 : (0 : R) < 1 := zero_lt_one_f
  have h2 : (0 : R) < (1 : R) + 1 := by
    have hle := add_le_add_f h1.1 h1.1
    rw [add_zero_f] at hle
    refine ⟨hle, ?_⟩
    intro heq
    have h1le0 : (1 : R) ≤ 0 := by
      have := add_le_add_left_f (1 : R) h1.1
      rw [add_zero_f, ← heq] at this
      have h2' := add_le_add_right_f (1 : R) h1.1
      rw [zero_add_f, ← heq] at h2'
      exact h2'
    exact h1.2 (le_antisymm_f h1.1 h1le0)
  have hle := add_le_add_f h2.1 h1.1
  rw [add_zero_f] at hle
  refine ⟨hle, ?_⟩
  intro heq
  have h1le0 : (1 : R) ≤ 0 := by
    have h2' := add_le_add_right_f (1 : R) h2.1
    rw [zero_add_f, ← heq] at h2'
    exact h2'
  exact h1.2 (le_antisymm_f h1.1 h1le0)

/-- Theorem 56 (Equal-Weight `1/3` Single-Channel Crossing Guarantee):
    In `ThreeRegimeConformalVerifier` (`1/3 BB_hi + 1/3 BB_lo + 1/3 ComboZ`), if ANY single
    channel reaches `3 * τ` (and all three channels are nonnegative), the fused e-value
    is guaranteed to cross `τ`: `τ ≤ equalThreeChannel e1 e2 e3`. -/
theorem three_channel_equal_threshold {tau e1 e2 e3 : R}
    (he1 : (0 : R) ≤ e1) (he2 : (0 : R) ≤ e2) (he3 : (0 : R) ≤ e3)
    (hcross : (((1 : R) + 1 + 1) * tau ≤ e1) ∨
              (((1 : R) + 1 + 1) * tau ≤ e2) ∨
              (((1 : R) + 1 + 1) * tau ≤ e3)) :
    tau ≤ equalThreeChannel e1 e2 e3 := by
  unfold equalThreeChannel
  dsimp only
  have h3pos : (0 : R) < (1 : R) + 1 + 1 := three_pos
  have h13nn : (0 : R) ≤ (1 : R) / ((1 : R) + 1 + 1) := div_nonneg_f zero_lt_one_f.1 h3pos
  have hdom := three_channel_vovk_wang_dominates h13nn h13nn h13nn he1 he2 he3
  have hcancel : ((1 : R) / ((1 : R) + 1 + 1)) * (((1 : R) + 1 + 1) * tau) = tau := by
    rw [← mul_assoc_f, div_mul_cancel_f (1 : R) h3pos.2.symm, one_mul_f]
  rcases hcross with hc1 | hc2 | hc3
  · have hm := mul_le_mul_of_nonneg_left_f hc1 h13nn
    rw [hcancel] at hm
    exact le_trans_f hm hdom.1
  · have hm := mul_le_mul_of_nonneg_left_f hc2 h13nn
    rw [hcancel] at hm
    exact le_trans_f hm hdom.2.1
  · have hm := mul_le_mul_of_nonneg_left_f hc3 h13nn
    rw [hcancel] at hm
    exact le_trans_f hm hdom.2.2

/-- Theorem 57 (Exact Greedy Argmax Has Identically Zero Self-Regret):
    If emitted token `y` maximizes `s` over `vocab` (`∀ k ∈ vocab, s k ≤ s y`), then
    `greedySelfRegret s k y = 0` for every candidate `k ∈ vocab`. -/
theorem greedy_argmax_self_regret_zero {Ω : Type} (vocab : List Ω) (s : Ω → R) (y : Ω)
    (hargmax : ∀ k ∈ vocab, s k ≤ s y) :
    ∀ k ∈ vocab, greedySelfRegret s k y = 0 := by
  intro k hk
  unfold greedySelfRegret maxR
  have hle : s k ≤ s y := hargmax k hk
  have hsub : s k - s y ≤ 0 := by
    have h1 := add_le_add_right_f (-s y) hle
    rw [add_right_neg_f] at h1
    exact h1
  by_cases h0 : (0 : R) ≤ s k - s y
  · have heq := le_antisymm_f hsub h0
    simp [heq]
  · simp [h0]

/-- Theorem 58 (Zero-False-Positive Soundness of `G_argmax` Refutation, Suites 141 & 143):
    If there exists ANY token `k ∈ vocab` with strictly positive self-regret
    `0 < greedySelfRegret s k y`, then `y` CANNOT be an exact greedy argmax over `vocab` —
    providing a hardware- and weight-agnostic mathematical refutation of `T = 0` greedy decoding. -/
theorem greedy_argmax_refutation_sound {Ω : Type} (vocab : List Ω) (s : Ω → R) (y : Ω)
    (hwit : ∃ k ∈ vocab, (0 : R) < greedySelfRegret s k y) :
    ¬ (∀ k ∈ vocab, s k ≤ s y) := by
  intro hargmax
  rcases hwit with ⟨k, hk, hpos⟩
  have hz := greedy_argmax_self_regret_zero vocab s y hargmax k hk
  rw [hz] at hpos
  exact hpos.2 rfl

/-- Theorem 59 (Positive SKU-Scale Division Preserves Exact Conformal Order):
    Dividing scalar scores by any positive calibration scale `c > 0` strictly preserves
    `≤` and `<` orderings (`a ≤ b ↔ a / c ≤ b / c` and `a < b ↔ a / c < b / c`), so
    conformal rank counts and `p`-values are invariant to positive scalar rescaling. -/
theorem positive_scale_preserves_order {a b c : R} (hc : (0 : R) < c) :
    (a ≤ b ↔ a / c ≤ b / c) ∧ (a < b ↔ a / c < b / c) := by
  have hle_iff : a ≤ b ↔ a / c ≤ b / c := by
    constructor
    · intro hab
      exact div_le_div_of_pos_right hab hc
    · intro hdiv
      have hm := mul_le_mul_of_nonneg_right_f hdiv hc.1
      rw [div_mul_cancel_f a hc.2.symm, div_mul_cancel_f b hc.2.symm] at hm
      exact hm
  refine ⟨hle_iff, ?_⟩
  constructor
  · intro hlt
    refine ⟨hle_iff.mp hlt.1, ?_⟩
    intro heq
    have hmul := congrArg (· * c) heq
    rw [div_mul_cancel_f a hc.2.symm, div_mul_cancel_f b hc.2.symm] at hmul
    exact hlt.2 hmul
  · intro hlt
    refine ⟨hle_iff.mpr hlt.1, ?_⟩
    intro heq
    rw [heq] at hlt
    exact hlt.2 rfl

end ThreeRegimeFusionProofs

end LLMVerifyProofs
