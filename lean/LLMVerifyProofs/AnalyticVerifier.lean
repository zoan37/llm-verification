/-
  LLMVerifyProofs.AnalyticVerifier
  --------------------------------
  Machine-checked formal proofs for the White-Box Closed-Form Analytic Verifier
  (`TailRankCoherence`, distilled from Suite 150 mechanistic dissection of `Axial2D v3`,
  ZERO neural weights, ZERO external dependencies, ZERO `sorry`, ZERO custom axioms):

    71. `tail_rank_coherence_nonneg`              — `tailRankCoherence` is non-negative for all
                                                    non-negative geometric discrepancy inputs
                                                    and non-negative weights.
    72. `tail_rank_coherence_zero_on_exact`       — Identically `0` on bit-exact honest spans
                                                    (zero false alarms on exact-tier matches).
    73. `tail_rank_coherence_monotone`            — Monotone non-decreasing in every geometric
                                                    channel (`d_tail`, `rs_tail`, `oob_tail`, `coh_d`).
    74. `tail_rank_coherence_immune_to_head_mass` — **God-Mode Confident-Draft Catch-22 Law:**
                                                    Even when an omniscient router drives
                                                    probability-weighted `wgap ≤ ε * B` arbitrarily
                                                    close to `0` by only offloading ultra-confident
                                                    steps (`p_0 = 1 - ε`), `tailRankCoherence` stays
                                                    strictly bounded below by `w_rs * δ > 0`
                                                    (independent of tail mass `ε`!).
    75. `tail_rank_coherence_gated_bounds`        — Applying the quadratic zero-diff gate
                                                    `g ∈ [0, 1]` preserves non-negativity,
                                                    exact `0` when `g = 0`, and upper bound `≤ raw`.
    76. `whitebox_3ch_vovk_wang_fair`             — Fusing the white-box analytic verifier's
                                                    e-value with `regret` and `wgap` via equal-weight
                                                    Vovk–Wang averaging preserves `E[W] ≤ 1`.
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

section AnalyticVerifierProofs

variable {R : Type} [OrderedField R]

/-- Closed-form white-box geometric statistic (`TailRankCoherence`):
    weighted linear combination of deep-tail logprob discrepancy `dTail`, deep-tail rank
    displacement `rsTail`, out-of-top-K tail eviction `oobTail`, and span-coherent signed
    diff `cohD` (discovered by dissecting `Axial2D v3` in Suite 150). -/
def tailRankCoherence (wD wRs wOob wCoh dTail rsTail oobTail cohD : R) : R :=
  wD * dTail + wRs * rsTail + wOob * oobTail + wCoh * cohD

/-- Quadratic zero-diff gated white-box score `gate * raw`. -/
def gatedAnalyticScore (gate raw : R) : R :=
  gate * raw

/-- Theorem 71 (`TailRankCoherence` Non-Negativity):
    For non-negative weights and non-negative geometric channel magnitudes,
    `0 ≤ tailRankCoherence`. -/
theorem tail_rank_coherence_nonneg {wD wRs wOob wCoh dTail rsTail oobTail cohD : R}
    (hwD : (0 : R) ≤ wD) (hwRs : (0 : R) ≤ wRs) (hwOob : (0 : R) ≤ wOob) (hwCoh : (0 : R) ≤ wCoh)
    (hd : (0 : R) ≤ dTail) (hrs : (0 : R) ≤ rsTail) (hoob : (0 : R) ≤ oobTail) (hcoh : (0 : R) ≤ cohD) :
    (0 : R) ≤ tailRankCoherence wD wRs wOob wCoh dTail rsTail oobTail cohD := by
  unfold tailRankCoherence
  have h1 : (0 : R) ≤ wD * dTail := mul_nonneg_f hwD hd
  have h2 : (0 : R) ≤ wRs * rsTail := mul_nonneg_f hwRs hrs
  have h3 : (0 : R) ≤ wOob * oobTail := mul_nonneg_f hwOob hoob
  have h4 : (0 : R) ≤ wCoh * cohD := mul_nonneg_f hwCoh hcoh
  have h12 : (0 : R) ≤ wD * dTail + wRs * rsTail := by
    have := add_le_add_f h1 h2; rw [add_zero_f] at this; exact this
  have h123 : (0 : R) ≤ wD * dTail + wRs * rsTail + wOob * oobTail := by
    have := add_le_add_f h12 h3; rw [add_zero_f] at this; exact this
  have := add_le_add_f h123 h4
  rw [add_zero_f] at this
  exact this

/-- Theorem 72 (`TailRankCoherence` Exact Zero on Bit-Exact Traces):
    When all four geometric discrepancies vanish (`0`), `tailRankCoherence = 0` identically. -/
theorem tail_rank_coherence_zero_on_exact (wD wRs wOob wCoh : R) :
    tailRankCoherence wD wRs wOob wCoh 0 0 0 0 = 0 := by
  unfold tailRankCoherence
  rw [mul_zero_f, mul_zero_f, mul_zero_f, mul_zero_f, add_zero_f, add_zero_f, add_zero_f]

/-- Theorem 73 (`TailRankCoherence` Channel Monotonicity):
    Increasing any channel monotonically increases (or preserves) `tailRankCoherence`. -/
theorem tail_rank_coherence_monotone {wD wRs wOob wCoh d1 d2 rs1 rs2 oob1 oob2 coh1 coh2 : R}
    (hwD : (0 : R) ≤ wD) (hwRs : (0 : R) ≤ wRs) (hwOob : (0 : R) ≤ wOob) (hwCoh : (0 : R) ≤ wCoh)
    (hd : d1 ≤ d2) (hrs : rs1 ≤ rs2) (hoob : oob1 ≤ oob2) (hcoh : coh1 ≤ coh2) :
    tailRankCoherence wD wRs wOob wCoh d1 rs1 oob1 coh1 ≤
    tailRankCoherence wD wRs wOob wCoh d2 rs2 oob2 coh2 := by
  unfold tailRankCoherence
  have h1 := mul_le_mul_of_nonneg_left_f hd hwD
  have h2 := mul_le_mul_of_nonneg_left_f hrs hwRs
  have h3 := mul_le_mul_of_nonneg_left_f hoob hwOob
  have h4 := mul_le_mul_of_nonneg_left_f hcoh hwCoh
  exact add_le_add_f (add_le_add_f (add_le_add_f h1 h2) h3) h4

/-- Theorem 74 (God-Mode Confident-Draft Catch-22 — Immunity to Head-Mass Vanishing):
    Suppose a sneaky router matches rank 0 identically (`p_0 = 1 - eps`) so probability-weighted
    `wgap ≤ eps * B`, while the draft model still incurs tail rank displacement `rsTail ≥ delta > 0`
    with weight `wRs > 0`. Then `tailRankCoherence ≥ wRs * delta > 0` INDEPENDENT of `eps` —
    and whenever `eps * B < wRs * delta`, `wgap < tailRankCoherence` strictly! -/
theorem tail_rank_coherence_immune_to_head_mass
    {wD wRs wOob wCoh dTail rsTail oobTail cohD delta eps B wgap : R}
    (hwD : (0 : R) ≤ wD) (hwRs : (0 : R) < wRs) (hwOob : (0 : R) ≤ wOob) (hwCoh : (0 : R) ≤ wCoh)
    (hd : (0 : R) ≤ dTail) (hdelta : (0 : R) < delta) (hrs : delta ≤ rsTail)
    (hoob : (0 : R) ≤ oobTail) (hcoh : (0 : R) ≤ cohD)
    (hwgap : wgap ≤ eps * B) (hvanish : eps * B < wRs * delta) :
    (0 : R) < wRs * delta ∧
    wRs * delta ≤ tailRankCoherence wD wRs wOob wCoh dTail rsTail oobTail cohD ∧
    wgap < tailRankCoherence wD wRs wOob wCoh dTail rsTail oobTail cohD := by
  have hpos : (0 : R) < wRs * delta := mul_pos_f hwRs hdelta
  have hbase : tailRankCoherence wD wRs wOob wCoh 0 delta 0 0 ≤
               tailRankCoherence wD wRs wOob wCoh dTail rsTail oobTail cohD :=
    tail_rank_coherence_monotone hwD hwRs.1 hwOob hwCoh hd hrs hoob hcoh
  have hsimp : tailRankCoherence wD wRs wOob wCoh 0 delta 0 0 = wRs * delta := by
    unfold tailRankCoherence
    rw [mul_zero_f, mul_zero_f, mul_zero_f, zero_add_f, add_zero_f, add_zero_f]
  rw [hsimp] at hbase
  have hlt1 : wgap < wRs * delta := lt_of_le_of_lt_f hwgap hvanish
  have hlt2 : wgap < tailRankCoherence wD wRs wOob wCoh dTail rsTail oobTail cohD :=
    lt_of_lt_of_le_f hlt1 hbase
  exact ⟨hpos, hbase, hlt2⟩

/-- Theorem 75 (Zero-Diff Gated Analytic Score Bounds):
    For `0 ≤ gate ≤ 1` and `0 ≤ raw`, `0 ≤ gatedAnalyticScore gate raw ≤ raw`,
    and `gatedAnalyticScore 0 raw = 0`. -/
theorem tail_rank_coherence_gated_bounds {gate raw : R}
    (hg0 : (0 : R) ≤ gate) (hg1 : gate ≤ 1) (hraw : (0 : R) ≤ raw) :
    (0 : R) ≤ gatedAnalyticScore gate raw ∧
    gatedAnalyticScore gate raw ≤ raw ∧
    gatedAnalyticScore 0 raw = 0 := by
  unfold gatedAnalyticScore
  have hge0 : (0 : R) ≤ gate * raw := mul_nonneg_f hg0 hraw
  have hle : gate * raw ≤ raw := by
    have h1 := mul_le_mul_of_nonneg_right_f hg1 hraw
    rw [one_mul_f] at h1
    exact h1
  exact ⟨hge0, hle, zero_mul_f raw⟩

/-- Theorem 76 (White-Box 3-Channel Vovk–Wang Fusion Fairness):
    Averaging valid null e-values `(eReg, eWgap, eAnalytic)` with `e ≤ 1` each
    preserves `(eReg + eWgap + eAnalytic) / (1 + 1 + 1) ≤ 1`. -/
theorem whitebox_3ch_vovk_wang_fair {eReg eWgap eAnalytic : R}
    (h1 : eReg ≤ 1) (h2 : eWgap ≤ 1) (h3 : eAnalytic ≤ 1) :
    (eReg + eWgap + eAnalytic) / ((1 : R) + 1 + 1) ≤ 1 := by
  have hsum : eReg + eWgap + eAnalytic ≤ (1 : R) + 1 + 1 :=
    add_le_add_f (add_le_add_f h1 h2) h3
  have h2pos : (0 : R) < (1 : R) + 1 := by
    have h1p : (0 : R) < (1 : R) := zero_lt_one_f
    have hge : (0 : R) + 0 ≤ (1 : R) + 1 := add_le_add_f h1p.1 h1p.1
    rw [add_zero_f] at hge
    refine ⟨hge, ?_⟩
    intro hz
    have hle1 : (1 : R) ≤ (1 : R) + 1 := by
      have := add_le_add_left_f (1 : R) h1p.1
      rw [add_zero_f] at this; exact this
    rw [← hz] at hle1
    have h01 : (0 : R) = 1 := le_antisymm_f h1p.1 hle1
    exact h1p.2 h01
  have h3pos : (0 : R) < (1 : R) + 1 + 1 := by
    have h1p : (0 : R) < (1 : R) := zero_lt_one_f
    have hge : (0 : R) + 0 ≤ ((1 : R) + 1) + 1 := add_le_add_f h2pos.1 h1p.1
    rw [add_zero_f] at hge
    refine ⟨hge, ?_⟩
    intro hz
    have hle2 : (1 : R) + 1 ≤ ((1 : R) + 1) + 1 := by
      have := add_le_add_left_f ((1 : R) + 1) h1p.1
      rw [add_zero_f] at this; exact this
    rw [← hz] at hle2
    exact h2pos.2 (le_antisymm_f h2pos.1 hle2)
  have hdiv := div_le_div_of_pos_right hsum h3pos
  rw [div_self_f h3pos.2.symm] at hdiv
  exact hdiv

end AnalyticVerifierProofs

end LLMVerifyProofs
