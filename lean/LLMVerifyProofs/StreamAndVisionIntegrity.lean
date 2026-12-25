/-
  LLMVerifyProofs.StreamAndVisionIntegrity
  ----------------------------------------
  Machine-checked formal proofs for Streaming (`stream=True` vs `stream=False`) Parity,
  Multimodal Vision-Language (VLM) Tower Verification, and Token-Level Trace Receipts
  (motivated by Suite 160 live cloud VLM + SSE streaming audits; ZERO external
  dependencies, ZERO `sorry`, ZERO axioms):

    83. `stream_prefix_mismatch_strict_l1`     — A single dropped or altered SSE token with
                                                 `δ ≤ d_k` strictly lifts cumulative L1 drift
                                                 `0 < δ ≤ streamL1Diff ds`.
    84. `stream_zero_drift_exact_parity`       — Identical stream/non-stream traces (`∀ d ∈ ds, d = 0`)
                                                 yield identically `streamL1Diff ds = 0`.
    85. `multimodal_vision_perturbation_bound` — Silent vision-tower degradation (`d_vis > tau`)
                                                 strictly breaches `tau` in total VLM divergence
                                                 `vlmTotalDivergence d_vis d_txt = d_vis + d_txt`
                                                 even with a bit-exact honest text backbone (`d_txt = 0`).
    86. `multimodal_vovk_wang_fair`            — Convex Vovk–Wang fusion of vision and text e-values
                                                 `vlmFusedEValue w eVis eTxt = w * eVis + (1 - w) * eTxt`
                                                 preserves `E ≤ 1` for every `w ∈ [0, 1]`.
    87. `receipt_span_cumulative_bound`        — Honest per-token drift `≤ epsTok` across `n` committed
                                                 receipt tokens bounds total span drift by `n * epsTok`.
    88. `stream_tool_drop_strict_excess`       — Dropping `k ≥ 1` tool-call tokens with `tau < rDrop`
                                                 strictly exceeds `k * tau` (`k * tau < k * rDrop`)
                                                 and strictly exceeds `tau` whenever `0 ≤ tau`.
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

section StreamVisionProofs

variable {R : Type} [OrderedField R]

private theorem add_lt_add_right_sv {a b : R} (h : a < b) (c : R) : a + c < b + c := by
  refine ⟨add_le_add_right_f c h.1, ?_⟩
  intro heq
  exact h.2 (add_right_cancel_f heq)

private theorem mul_lt_mul_of_pos_left_sv {a b c : R} (hc : (0 : R) < c) (h : a < b) :
    c * a < c * b := by
  have hle : c * a ≤ c * b := mul_le_mul_of_nonneg_left_f h.1 hc.1
  refine ⟨hle, ?_⟩
  intro heq
  have hsub : c * (b - a) = 0 := by
    rw [left_distrib_sub, heq, sub_self_f]
  have hba : b - a ≠ 0 := by
    intro hz
    have h1 := congrArg (fun x => x + a) hz
    rw [sub_add_cancel_f, zero_add_f] at h1
    exact h.2 h1.symm
  exact mul_ne_zero_f hc.2.symm hba hsub

/-- Cumulative L1 discrepancy across a list of non-negative per-token stream differences. -/
def streamL1Diff (ds : List R) : R :=
  listSum ds

/-- End-to-end multimodal VLM divergence `dVis + dTxt`. -/
def vlmTotalDivergence (dVis dTxt : R) : R :=
  dVis + dTxt

/-- Convex Vovk–Wang fusion of vision-channel and text-channel e-values. -/
def vlmFusedEValue (w eVis eTxt : R) : R :=
  w * eVis + (1 - w) * eTxt

/-- Linear cumulative drift bound `ofNatR n * epsTok` over an `n`-token trace receipt. -/
def receiptCumulativeBound (n : Nat) (epsTok : R) : R :=
  ofNatR n * epsTok

private theorem mem_le_listSum {x : R} {xs : List R}
    (hnonneg : ∀ y ∈ xs, (0 : R) ≤ y) (hmem : x ∈ xs) :
    x ≤ listSum xs := by
  induction xs with
  | nil => cases hmem
  | cons a l ih =>
    simp only [listSum_cons]
    rcases List.mem_cons.mp hmem with rfl | htail
    · have hl : (0 : R) ≤ listSum l := listSum_nonneg (fun y hy => hnonneg y (List.mem_cons_of_mem x hy))
      have h := add_le_add_left_f x hl
      rw [add_zero_f] at h
      exact h
    · have ha : (0 : R) ≤ a := hnonneg a (List.mem_cons_self ..)
      have hx : x ≤ listSum l := ih (fun y hy => hnonneg y (List.mem_cons_of_mem a hy)) htail
      have h := add_le_add_f ha hx
      rw [zero_add_f] at h
      exact h

/-- Theorem 83 (Single Dropped/Altered SSE Chunk Strictly Lifts Cumulative L1 Drift):
    If all per-token differences are non-negative and at least one token `x ∈ ds` satisfies
    `0 < delta ≤ x`, then `0 < streamL1Diff ds` and `delta ≤ streamL1Diff ds`. -/
theorem stream_prefix_mismatch_strict_l1 {ds : List R} {x delta : R}
    (hnonneg : ∀ y ∈ ds, (0 : R) ≤ y) (hmem : x ∈ ds)
    (hpos : (0 : R) < delta) (hdx : delta ≤ x) :
    (0 : R) < streamL1Diff ds ∧ delta ≤ streamL1Diff ds := by
  unfold streamL1Diff
  have hle : delta ≤ listSum ds := le_trans_f hdx (mem_le_listSum hnonneg hmem)
  exact ⟨lt_of_lt_of_le_f hpos hle, hle⟩

/-- Theorem 84 (Zero-Drift Exact Stream Parity):
    If every per-token stream difference is `0`, then `streamL1Diff ds = 0`. -/
theorem stream_zero_drift_exact_parity {ds : List R}
    (hzero : ∀ y ∈ ds, y = (0 : R)) :
    streamL1Diff ds = 0 := by
  unfold streamL1Diff
  induction ds with
  | nil => rfl
  | cons a l ih =>
    simp only [listSum_cons]
    rw [hzero a (List.mem_cons_self ..), ih (fun y hy => hzero y (List.mem_cons_of_mem a hy)), add_zero_f]

/-- Theorem 85 (Multimodal Vision-Tower Perturbation Lower Bound):
    If `0 ≤ dTxt` and vision-tower degradation breaches `tau < dVis`, then end-to-end
    multimodal divergence strictly breaches `tau` (`tau < vlmTotalDivergence dVis dTxt`),
    even when the text backbone is bit-exact (`dTxt = 0`). -/
theorem multimodal_vision_perturbation_bound {dVis dTxt tau : R}
    (htxt : (0 : R) ≤ dTxt) (hvis : tau < dVis) :
    tau < vlmTotalDivergence dVis dTxt := by
  unfold vlmTotalDivergence
  have h1 : dVis ≤ dVis + dTxt := by
    have := add_le_add_left_f dVis htxt
    rw [add_zero_f] at this
    exact this
  exact lt_of_lt_of_le_f hvis h1

/-- Theorem 86 (Multimodal Vovk–Wang Fusion Fairness):
    For any weight `0 ≤ w ≤ 1` and valid vision/text e-value expectations `eVis ≤ 1`, `eTxt ≤ 1`,
    the fused multimodal e-value satisfies `vlmFusedEValue w eVis eTxt ≤ 1`. -/
theorem multimodal_vovk_wang_fair {w eVis eTxt : R}
    (hw0 : (0 : R) ≤ w) (hw1 : w ≤ 1) (hv : eVis ≤ 1) (ht : eTxt ≤ 1) :
    vlmFusedEValue w eVis eTxt ≤ 1 := by
  unfold vlmFusedEValue
  have h1mw : (0 : R) ≤ 1 - w := sub_nonneg_of_le hw1
  have h1 : w * eVis ≤ w * 1 := mul_le_mul_of_nonneg_left_f hv hw0
  have h2 : (1 - w) * eTxt ≤ (1 - w) * 1 := mul_le_mul_of_nonneg_left_f ht h1mw
  have hsum := add_le_add_f h1 h2
  rw [mul_one_f, mul_one_f, add_comm_f w (1 - w), sub_add_cancel_f] at hsum
  exact hsum

/-- Theorem 87 (Committed Receipt Span Cumulative Drift Bound):
    If every per-token discrepancy in an `n`-token receipt is bounded by `epsTok`, then
    `streamL1Diff ds ≤ receiptCumulativeBound ds.length epsTok`. -/
theorem receipt_span_cumulative_bound {ds : List R} {epsTok : R}
    (hb : ∀ y ∈ ds, y ≤ epsTok) :
    streamL1Diff ds ≤ receiptCumulativeBound ds.length epsTok := by
  unfold streamL1Diff receiptCumulativeBound
  have hmap : ds = ds.map (fun x => x) := (List.map_id ds).symm
  have hle : listSum (ds.map (fun x => x)) ≤ listSum (ds.map (fun _ => epsTok)) :=
    listSum_map_le ds (fun x => x) (fun _ => epsTok) hb
  rw [← hmap, listSum_map_const] at hle
  exact hle

/-- Theorem 88 (Streaming Tool-Call Truncation Strict Excess):
    If `k ≥ 1` dropped tool-call tokens each incur excess regret `tau < rDrop` with `0 ≤ tau`,
    then `tau ≤ ofNatR k * tau < ofNatR k * rDrop` (so cumulative excess strictly exceeds `tau`). -/
theorem stream_tool_drop_strict_excess {k : Nat} {tau rDrop : R}
    (hk : 0 < k) (htau : (0 : R) ≤ tau) (hdrop : tau < rDrop) :
    tau < ofNatR k * rDrop := by
  have hkpos : (0 : R) < ofNatR k := ofNatR_pos hk
  have hge1 : (1 : R) ≤ ofNatR k := by
    have h := ofNatR_le_of_le (R := R) hk
    simpa [ofNatR_one] using h
  have h1 : tau ≤ ofNatR k * tau := by
    have := mul_le_mul_of_nonneg_right_f hge1 htau
    rw [one_mul_f] at this
    exact this
  have h2 : ofNatR k * tau < ofNatR k * rDrop := mul_lt_mul_of_pos_left_sv hkpos hdrop
  exact lt_of_le_of_lt_f h1 h2

end StreamVisionProofs

end LLMVerifyProofs
