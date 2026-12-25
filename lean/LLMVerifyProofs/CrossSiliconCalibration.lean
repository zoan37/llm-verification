/-
  LLMVerifyProofs.CrossSiliconCalibration
  ---------------------------------------
  Machine-checked formal proofs for Heterogeneous Multi-Silicon Verification &
  Long-Context KV-Drift Separation (discovered empirically in Suites 156–158 across
  Apple M5 Max Metal, NVIDIA DGX Spark GB10 CUDA, AMD Radeon 8060S Vulkan, and
  6k-token live cloud APIs; ZERO external dependencies, ZERO `sorry`, ZERO axioms):

    77. `cross_silicon_triangle_bound`       — If Worker `W` on Silicon `A` and Referee `R`
                                               on Silicon `B` each deviate from exact FP64
                                               ground truth `M*` by at most `epsA` and `epsB`,
                                               then `d(W, R) ≤ epsA + epsB` (exact hardware floor).
    78. `cross_silicon_zero_false_slash`     — Whenever `tauCross ≥ epsA + epsB`, an honest
                                               worker on Silicon `A` verified by an honest
                                               referee on Silicon `B` NEVER breaches `tauCross`.
    79. `cross_silicon_cheater_separation`   — Reverse triangle inequality: any cheater `C` with
                                               true divergence `d(C, M*) > tauCross + epsB`
                                               STRICTLY breaches `tauCross` even when scored by
                                               a noisy cross-vendor referee `R` (`d(C, R) > tauCross`).
    80. `cross_silicon_tighter_same_vendor`  — Same-vendor allowance (`2 * epsA`) is strictly
                                               tighter than cross-vendor (`epsA + epsB`) whenever
                                               `epsA < epsB`, while preserving safety.
    81. `surgical_hijack_vendor_invariant`   — A 1-token surgical tool hijack (`peakRegret ≥ tauHijack`
                                               with `tauHijack > epsA + epsB`) can NEVER hide inside
                                               any honest cross-silicon allowance!
    82. `multiturn_kv_slope_separation`      — Turn-N Long-Context KV-Decay Law: if honest `f16` KV
                                               holds error `≤ c0` while degraded KV incurs `c0 + gamma * L`
                                               (`gamma > 0`), then for any context `L > (tau - c0) / gamma`,
                                               long-context auditing strictly separates degraded KV
                                               from Turn-1 indistinguishable baselines!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

section CrossSiliconProofs

variable {R : Type} [OrderedField R]

/-- Additive cross-silicon hardware tolerance floor `epsA + epsB`. -/
def crossSiliconFloor (epsA epsB : R) : R :=
  epsA + epsB

/-- Effective cheater catch threshold under a cross-vendor referee with noise `epsB`:
    `tauCross + epsB`. -/
def crossSiliconCatchThreshold (tauCross epsB : R) : R :=
  tauCross + epsB

/-- Linear long-context KV-cache divergence model `c0 + gamma * L`. -/
def kvContextDivergence (c0 gamma ctxLen : R) : R :=
  c0 + gamma * ctxLen

/-- Theorem 77 (Cross-Silicon Triangle Floor):
    If `dWR ≤ dWM + dRM`, `dWM ≤ epsA`, and `dRM ≤ epsB`, then
    `dWR ≤ crossSiliconFloor epsA epsB`. -/
theorem cross_silicon_triangle_bound {dWR dWM dRM epsA epsB : R}
    (htri : dWR ≤ dWM + dRM) (hA : dWM ≤ epsA) (hB : dRM ≤ epsB) :
    dWR ≤ crossSiliconFloor epsA epsB := by
  unfold crossSiliconFloor
  exact le_trans_f htri (add_le_add_f hA hB)

/-- Theorem 78 (Zero False Slashes for Honest Heterogeneous Peers):
    Whenever `crossSiliconFloor epsA epsB ≤ tauCross`, an honest worker on Silicon `A`
    scored by an honest referee on Silicon `B` satisfies `dWR ≤ tauCross`. -/
theorem cross_silicon_zero_false_slash {dWR dWM dRM epsA epsB tauCross : R}
    (htri : dWR ≤ dWM + dRM) (hA : dWM ≤ epsA) (hB : dRM ≤ epsB)
    (htau : crossSiliconFloor epsA epsB ≤ tauCross) :
    dWR ≤ tauCross :=
  le_trans_f (cross_silicon_triangle_bound htri hA hB) htau

private theorem add_lt_add_right_local {a b : R} (h : a < b) (c : R) : a + c < b + c := by
  refine ⟨add_le_add_right_f c h.1, ?_⟩
  intro heq
  exact h.2 (add_right_cancel_f heq)

/-- Theorem 79 (Reverse Triangle Cheater Separation Under Cross-Vendor Referee):
    If `dCM ≤ dCR + dRM` (triangle inequality from ground truth `M*` via referee `R`),
    `dRM ≤ epsB`, and the cheater's true divergence satisfies
    `crossSiliconCatchThreshold tauCross epsB < dCM`, then strictly `tauCross < dCR`! -/
theorem cross_silicon_cheater_separation {dCM dCR dRM epsB tauCross : R}
    (htri : dCM ≤ dCR + dRM) (hB : dRM ≤ epsB)
    (hcheat : crossSiliconCatchThreshold tauCross epsB < dCM) :
    tauCross < dCR := by
  unfold crossSiliconCatchThreshold at hcheat
  have h1 : tauCross + epsB < dCR + dRM := lt_of_lt_of_le_f hcheat htri
  have h2 : dCR + dRM ≤ dCR + epsB := add_le_add_left_f dCR hB
  have h3 : tauCross + epsB < dCR + epsB := lt_of_lt_of_le_f h1 h2
  have h4 := add_lt_add_right_local h3 (-epsB)
  rw [add_assoc_f, add_right_neg_f, add_zero_f, add_assoc_f, add_right_neg_f, add_zero_f] at h4
  exact h4

/-- Theorem 80 (Same-Vendor Strictly Tighter Than Noisier Cross-Vendor):
    Whenever `epsA < epsB`, `crossSiliconFloor epsA epsA < crossSiliconFloor epsA epsB`. -/
theorem cross_silicon_tighter_same_vendor {epsA epsB : R}
    (hlt : epsA < epsB) :
    crossSiliconFloor epsA epsA < crossSiliconFloor epsA epsB := by
  unfold crossSiliconFloor
  rw [add_comm_f epsA epsA, add_comm_f epsA epsB]
  exact add_lt_add_right_local hlt epsA

/-- Theorem 81 (1-Token Surgical Hijack Vendor Invariance):
    If a 1-token surgical tool hijack produces `peakRegret ≥ tauHijack` with
    `crossSiliconFloor epsA epsB < tauHijack`, then strictly `crossSiliconFloor epsA epsB < peakRegret`
    (no honest cross-silicon allowance can mask a surgical hijack). -/
theorem surgical_hijack_vendor_invariant {epsA epsB tauHijack peakRegret : R}
    (hgap : crossSiliconFloor epsA epsB < tauHijack) (hhijack : tauHijack ≤ peakRegret) :
    crossSiliconFloor epsA epsB < peakRegret :=
  lt_of_lt_of_le_f hgap hhijack

/-- Theorem 82 (Multi-Turn Long-Context KV-Decay Separation):
    If an honest `f16`-KV endpoint stays at `dHonest ≤ c0 ≤ tau`, while a degraded/quantized KV
    endpoint grows as `kvContextDivergence c0 gamma L = c0 + gamma * L` with `gamma > 0` and
    `tau - c0 < gamma * L`, then strictly `dHonest ≤ tau < kvContextDivergence c0 gamma L`! -/
theorem multiturn_kv_slope_separation {dHonest c0 gamma ctxLen tau : R}
    (hhonest : dHonest ≤ c0) (hbase : c0 ≤ tau)
    (hslope : tau - c0 < gamma * ctxLen) :
    dHonest ≤ tau ∧ tau < kvContextDivergence c0 gamma ctxLen := by
  unfold kvContextDivergence
  have h1 : dHonest ≤ tau := le_trans_f hhonest hbase
  have h2 := add_lt_add_right_local hslope c0
  rw [sub_add_cancel_f, add_comm_f (gamma * ctxLen) c0] at h2
  exact ⟨h1, h2⟩

end CrossSiliconProofs

end LLMVerifyProofs
