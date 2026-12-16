/-
  LLMVerifyProofs.SmoothedConformalT1
  -----------------------------------
  Machine-checked proofs for smoothed-tie conformal ranking, greedy regret-margin sufficiency,
  two-wrongs CE cancellation at T = 1.0, 3-regime convex Vovk–Wang fusion, and centered tail-excess
  martingale increments (`Suites 133–135`, zero external dependencies, zero `sorry`):
    1. `smoothed_conformal_bounds`            — For `0 ≤ n_gt`, `0 ≤ n_eq`, `n_gt + n_eq ≤ m`, `u ∈ [0, 1]`,
                                                `1/(m+1) ≤ smoothedConformalP ≤ conservativeConformalP ≤ 1`.
    2. `smoothed_conformal_midrank_expect`    — Under any tie-breaker `u` with `∑ p(ω) = 1` and `E[u] = 1/2`,
                                                `E[smoothedConformalP] = (1 + n_gt + (1/2) * n_eq) / (m + 1)`.
    3. `regret_ge_margin_on_disagree`         — Whenever `lp_chosen ≤ lp_top2 ≤ lp_top1` (any T=0 flip),
                                                `lp_top1 - lp_chosen ≥ lp_top1 - lp_top2` (greedy regret
                                                mechanically dominates the top-1/top-2 confidence margin).
    4. `ce_cancellation_leaves_rms_pos`       — Opposite step errors `+δ` and `-δ` (`δ ≠ 0`) cancel to
                                                exact zero linear sum `(δ + (-δ)) = 0`, yet their squared
                                                energy `δ*δ + (-δ)*(-δ) > 0` stays strictly positive
                                                (formalizing why scalar `mean(ce_dev)` vanishes under
                                                lossy+top_k cancellation while nonlinear/multi-channel
                                                `BlackBox1D-Sample` retains strictly positive signal).
    5. `three_regime_vovk_wang_fair`          — 3-regime convex fusion `w1*W1 + w2*W2 + w3*W3`
                                                (`w_i ≥ 0`, `w1 + w2 + w3 = 1`) preserves `E[W] ≤ 1`
                                                and pointwise dominates each `w_i * W_i`.
    6. `tail_excess_martingale_zero_mean`     — For any true referee tail mass `q`, the Bernoulli
                                                tail-excess increment `I - q` has exact zero expectation
                                                `q * (1 - q) + (1 - q) * (0 - q) = 0`.
-/

import LLMVerifyProofs.OrderedField
import LLMVerifyProofs.EProcess

namespace LLMVerifyProofs

section SmoothedConformalT1Proofs

variable {R : Type} [OrderedField R]

/-- Smoothed-tie conformal p-value: `(1 + n_gt + u * n_eq) / (m + 1)`. -/
def smoothedConformalP (n_gt n_eq m u : R) : R :=
  (1 + n_gt + u * n_eq) / (m + 1)

/-- Conservative conformal p-value (all ties mapped to worst-case `u = 1`): `(1 + n_gt + n_eq) / (m + 1)`. -/
def conservativeConformalP (n_gt n_eq m : R) : R :=
  (1 + n_gt + n_eq) / (m + 1)

/-- Theorem 43 (Smoothed-Tie Conformal Bounds & Power Dominance):
    For `0 ≤ n_gt`, `0 ≤ n_eq`, `n_gt + n_eq ≤ m`, and `0 ≤ u ≤ 1`:
      `1 / (m + 1) ≤ smoothedConformalP n_gt n_eq m u`,
      `smoothedConformalP n_gt n_eq m u ≤ conservativeConformalP n_gt n_eq m`, and
      `conservativeConformalP n_gt n_eq m ≤ 1`. -/
theorem smoothed_conformal_bounds {n_gt n_eq m u : R}
    (hgt0 : (0 : R) ≤ n_gt) (heq0 : (0 : R) ≤ n_eq)
    (hle : n_gt + n_eq ≤ m)
    (hu0 : (0 : R) ≤ u) (hu1 : u ≤ 1) :
    (1 : R) / (m + 1) ≤ smoothedConformalP n_gt n_eq m u ∧
    smoothedConformalP n_gt n_eq m u ≤ conservativeConformalP n_gt n_eq m ∧
    conservativeConformalP n_gt n_eq m ≤ 1 := by
  have hm0 : (0 : R) ≤ m := le_trans_f (by
    have := add_le_add_f hgt0 heq0
    rw [add_zero_f] at this; exact this) hle
  have hm1_pos : (0 : R) < m + 1 := by
    rw [add_comm_f m 1]
    exact add_pos_of_pos_of_nonneg zero_lt_one_f hm0
  have h1 : (1 : R) ≤ 1 + n_gt + u * n_eq := by
    have hun : (0 : R) ≤ u * n_eq := mul_nonneg_f hu0 heq0
    have hsum : (0 : R) ≤ n_gt + u * n_eq := by
      have := add_le_add_f hgt0 hun
      rw [add_zero_f] at this; exact this
    have := add_le_add_left_f (1 : R) hsum
    rw [add_zero_f, ← add_assoc_f] at this
    exact this
  have h2 : 1 + n_gt + u * n_eq ≤ 1 + n_gt + n_eq := by
    have hmul : u * n_eq ≤ 1 * n_eq := mul_le_mul_of_nonneg_right_f hu1 heq0
    rw [one_mul_f] at hmul
    exact add_le_add_left_f (1 + n_gt) hmul
  have h3 : 1 + n_gt + n_eq ≤ m + 1 := by
    rw [add_assoc_f, add_comm_f (1 : R) (n_gt + n_eq)]
    exact add_le_add_right_f (1 : R) hle
  refine ⟨?_, ?_, ?_⟩
  · unfold smoothedConformalP
    exact div_le_div_of_pos_right h1 hm1_pos
  · unfold smoothedConformalP conservativeConformalP
    exact div_le_div_of_pos_right h2 hm1_pos
  · unfold conservativeConformalP
    have hd := div_le_div_of_pos_right h3 hm1_pos
    rw [div_self_f hm1_pos.2.symm] at hd
    exact hd

/-- Theorem 44 (Exact Mid-Rank Expectation of Smoothed-Tie Conformal P-Value):
    For any finite tie-breaker distribution `p` summing to `1` with mean `E[u] = half`,
    the expected smoothed conformal p-value equals the exact mid-rank
    `(1 + n_gt + half * n_eq) / (m + 1)`. -/
theorem smoothed_conformal_midrank_expect {Ω : Type} (outcomes : List Ω) (p u : Ω → R)
    (n_gt n_eq m half : R)
    (hprob : listSum (outcomes.map p) = 1)
    (hmean : discExp outcomes p u = half) :
    discExp outcomes p (fun ω => smoothedConformalP n_gt n_eq m (u ω)) =
    (1 + n_gt + half * n_eq) / (m + 1) := by
  unfold discExp smoothedConformalP
  have hmap : outcomes.map (fun ω => p ω * ((1 + n_gt + u ω * n_eq) / (m + 1))) =
              outcomes.map (fun ω => ((1 + n_gt) / (m + 1)) * p ω + (n_eq / (m + 1)) * (p ω * u ω)) := by
    apply List.map_congr_left
    intro ω _
    rw [← div_add_div_same]
    rw [left_distrib_f]
    have hA : p ω * ((1 + n_gt) / (m + 1)) = ((1 + n_gt) / (m + 1)) * p ω := mul_comm_f _ _
    have hB : p ω * ((u ω * n_eq) / (m + 1)) = (n_eq / (m + 1)) * (p ω * u ω) := by
      rw [mul_div_assoc_f, mul_comm_f (n_eq / (m + 1)) (p ω * u ω), mul_div_assoc_f]
      rw [mul_assoc_f (p ω) (u ω) n_eq]
    rw [hA, hB]
  rw [hmap, listSum_map_add, listSum_map_mul_left, listSum_map_mul_left]
  unfold discExp at hmean
  rw [hprob, mul_one_f, hmean]
  have hC : (n_eq / (m + 1)) * half = (half * n_eq) / (m + 1) := by
    rw [mul_comm_f (n_eq / (m + 1)) half, mul_div_assoc_f]
  rw [hC, div_add_div_same]

/-- Theorem 45 (Greedy Regret Dominates Top-1/Top-2 Confidence Margin on Every Disagreement):
    Whenever `lp_chosen ≤ lp_top2` (any greedy disagreement `chosen ≠ top_1`),
    `regret = lp_top1 - lp_chosen ≥ lp_top1 - lp_top2 = margin_12`. -/
theorem regret_ge_margin_on_disagree {lp_top1 lp_top2 lp_chosen : R}
    (h_disagree : lp_chosen ≤ lp_top2) :
    lp_top1 - lp_top2 ≤ lp_top1 - lp_chosen := by
  rw [sub_eq_add_neg, sub_eq_add_neg]
  exact add_le_add_left_f lp_top1 (neg_le_neg_f h_disagree)

/-- Theorem 46 (Two-Wrongs Cancellation Vanishes Linearly Yet Leaves Positive Quadratic Energy):
    Opposite errors `+δ` and `-δ` with `δ ≠ 0` have exact zero linear average (`δ + (-δ) = 0`),
    yet strictly positive squared energy `0 < δ * δ + (-δ) * (-δ)`. -/
theorem ce_cancellation_leaves_rms_pos {d : R} (hd : d ≠ 0) :
    d + (-d) = 0 ∧ (0 : R) < d * d + (-d) * (-d) := by
  refine ⟨add_right_neg_f d, ?_⟩
  have hsq_pos : (0 : R) < d * d := by
    rcases le_total_f (0 : R) d with hpos | hneg
    · exact mul_pos_f ⟨hpos, hd.symm⟩ ⟨hpos, hd.symm⟩
    · have hnd_pos : (0 : R) < -d := by
        refine ⟨neg_nonneg_of_nonpos hneg, ?_⟩
        intro h0
        have hnz : -(0 : R) = 0 := by
          have h := add_right_neg_f (0 : R)
          rw [zero_add_f] at h; exact h
        have := congrArg (fun z => -z) h0
        rw [hnz, neg_neg_f] at this
        exact hd this.symm
      have hp := mul_pos_f hnd_pos hnd_pos
      have heq : (-d) * (-d) = d * d := by
        rw [neg_mul_f, mul_neg_f, neg_neg_f]
      rw [heq] at hp
      exact hp
  have hnd2 : (-d) * (-d) = d * d := by
    rw [neg_mul_f, mul_neg_f, neg_neg_f]
  rw [hnd2]
  exact add_pos_of_pos_of_nonneg hsq_pos hsq_pos.1

/-- 3-regime convex Vovk–Wang fusion: `w1 * W1 + w2 * W2 + w3 * W3`. -/
def threeRegimeFusion (w1 w2 w3 e1 e2 e3 : R) : R :=
  w1 * e1 + w2 * e2 + w3 * e3

/-- Theorem 47 (3-Regime Convex Vovk–Wang Fusion Fairness & Dominance):
    For weights `w1, w2, w3 ≥ 0` summing to `1` and nonnegative fair e-values `W1, W2, W3`
    (`E[W_i] ≤ 1`), `W = w1*W1 + w2*W2 + w3*W3` satisfies `E[W] ≤ 1` AND pointwise dominates
    `w1*W1`, `w2*W2`, and `w3*W3`. -/
theorem three_regime_vovk_wang_fair {Ω : Type} (outcomes : List Ω) (p W1 W2 W3 : Ω → R) (w1 w2 w3 : R)
    (hw1 : (0 : R) ≤ w1) (hw2 : (0 : R) ≤ w2) (hw3 : (0 : R) ≤ w3)
    (hsum : w1 + w2 + w3 = 1)
    (h1_nn : ∀ ω ∈ outcomes, 0 ≤ W1 ω)
    (h2_nn : ∀ ω ∈ outcomes, 0 ≤ W2 ω)
    (h3_nn : ∀ ω ∈ outcomes, 0 ≤ W3 ω)
    (h1_fair : discExp outcomes p W1 ≤ 1)
    (h2_fair : discExp outcomes p W2 ≤ 1)
    (h3_fair : discExp outcomes p W3 ≤ 1) :
    discExp outcomes p (fun ω => threeRegimeFusion w1 w2 w3 (W1 ω) (W2 ω) (W3 ω)) ≤ 1 ∧
    (∀ ω ∈ outcomes, w1 * W1 ω ≤ threeRegimeFusion w1 w2 w3 (W1 ω) (W2 ω) (W3 ω)) ∧
    (∀ ω ∈ outcomes, w2 * W2 ω ≤ threeRegimeFusion w1 w2 w3 (W1 ω) (W2 ω) (W3 ω)) ∧
    (∀ ω ∈ outcomes, w3 * W3 ω ≤ threeRegimeFusion w1 w2 w3 (W1 ω) (W2 ω) (W3 ω)) := by
  have hfair : discExp outcomes p (fun ω => threeRegimeFusion w1 w2 w3 (W1 ω) (W2 ω) (W3 ω)) ≤ 1 := by
    unfold discExp threeRegimeFusion
    have hmap : outcomes.map (fun ω => p ω * (w1 * W1 ω + w2 * W2 ω + w3 * W3 ω)) =
                outcomes.map (fun ω => (w1 * (p ω * W1 ω) + w2 * (p ω * W2 ω)) + w3 * (p ω * W3 ω)) := by
      apply List.map_congr_left
      intro ω _
      rw [left_distrib_f, left_distrib_f]
      have hA : p ω * (w1 * W1 ω) = w1 * (p ω * W1 ω) := by
        rw [← mul_assoc_f, mul_comm_f (p ω) w1, mul_assoc_f]
      have hB : p ω * (w2 * W2 ω) = w2 * (p ω * W2 ω) := by
        rw [← mul_assoc_f, mul_comm_f (p ω) w2, mul_assoc_f]
      have hC : p ω * (w3 * W3 ω) = w3 * (p ω * W3 ω) := by
        rw [← mul_assoc_f, mul_comm_f (p ω) w3, mul_assoc_f]
      rw [hA, hB, hC]
    rw [hmap, listSum_map_add, listSum_map_add, listSum_map_mul_left, listSum_map_mul_left, listSum_map_mul_left]
    have hm1 : w1 * listSum (outcomes.map (fun ω => p ω * W1 ω)) ≤ w1 * 1 :=
      mul_le_mul_of_nonneg_left_f h1_fair hw1
    have hm2 : w2 * listSum (outcomes.map (fun ω => p ω * W2 ω)) ≤ w2 * 1 :=
      mul_le_mul_of_nonneg_left_f h2_fair hw2
    have hm3 : w3 * listSum (outcomes.map (fun ω => p ω * W3 ω)) ≤ w3 * 1 :=
      mul_le_mul_of_nonneg_left_f h3_fair hw3
    rw [mul_one_f] at hm1 hm2 hm3
    have htot := add_le_add_f (add_le_add_f hm1 hm2) hm3
    rw [hsum] at htot
    exact htot
  refine ⟨hfair, ?_, ?_, ?_⟩
  · intro ω hω
    unfold threeRegimeFusion
    have h23 : (0 : R) ≤ w2 * W2 ω + w3 * W3 ω := by
      have := add_le_add_f (mul_nonneg_f hw2 (h2_nn ω hω)) (mul_nonneg_f hw3 (h3_nn ω hω))
      rw [add_zero_f] at this; exact this
    have := add_le_add_left_f (w1 * W1 ω) h23
    rw [add_zero_f, ← add_assoc_f] at this; exact this
  · intro ω hω
    unfold threeRegimeFusion
    have h13 : (0 : R) ≤ w1 * W1 ω + w3 * W3 ω := by
      have := add_le_add_f (mul_nonneg_f hw1 (h1_nn ω hω)) (mul_nonneg_f hw3 (h3_nn ω hω))
      rw [add_zero_f] at this; exact this
    have := add_le_add_left_f (w2 * W2 ω) h13
    rw [add_zero_f] at this
    have hre : w2 * W2 ω + (w1 * W1 ω + w3 * W3 ω) = w1 * W1 ω + w2 * W2 ω + w3 * W3 ω := by
      rw [← add_assoc_f, add_comm_f (w2 * W2 ω) (w1 * W1 ω)]
    rw [hre] at this; exact this
  · intro ω hω
    unfold threeRegimeFusion
    have h12 : (0 : R) ≤ w1 * W1 ω + w2 * W2 ω := by
      have := add_le_add_f (mul_nonneg_f hw1 (h1_nn ω hω)) (mul_nonneg_f hw2 (h2_nn ω hω))
      rw [add_zero_f] at this; exact this
    have := add_le_add_right_f (w3 * W3 ω) h12
    rw [zero_add_f] at this; exact this

/-- Theorem 48 (Centered Tail-Excess Martingale Zero-Mean Increment):
    For any true referee tail probability `q`, the centered Bernoulli tail-excess increment
    `I - q` has exact zero expectation: `q * (1 - q) + (1 - q) * (0 - q) = 0`. -/
theorem tail_excess_martingale_zero_mean (q : R) :
    q * (1 - q) + (1 - q) * (0 - q) = 0 := by
  have h1 : (0 : R) - q = -q := by
    rw [sub_eq_add_neg, zero_add_f]
  rw [h1, mul_neg_f, mul_comm_f (1 - q) q, add_right_neg_f]

end SmoothedConformalT1Proofs

end LLMVerifyProofs
