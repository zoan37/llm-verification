/-
  LLMVerifyProofs.ContextRouting
  ------------------------------
  Machine-checked proof of `ContextBucketedSixWayVerifier` predictable bucket routing
  (`llmverify/neural.py:1379-1546`, Suites 94A, 97A, 100B, 101).

  Because prompt/prefix length `ctx_t` is known BEFORE the worker generates span `t`
  (`F_{t-1}`-measurable), choosing calibration bucket `b = selectBucket(ctx_t)` and multiplying
  current wealth `W_{t-1} ≥ 0` by that bucket's valid step e-value `e(b, ω)` preserves the
  exact nonnegative supermartingale property `E[W_t | F_{t-1}] ≤ W_{t-1}` — and averaging across
  the 4 conformal channels (`conformal_only=True`: Axial2D, rshift, tail_jaccard, span_coherent_diff)
  preserves `E[W_4way] ≤ 1`!
-/

import LLMVerifyProofs.OrderedField
import LLMVerifyProofs.EProcess

namespace LLMVerifyProofs

section ContextRoutingProofs

variable {R : Type} [OrderedField R]

/-- Theorem 15A (Predictable Bucket-Routed Supermartingale Step):
    Given prior wealth `W_prev ≥ 0` and a predictable bucket selector `selectBucket : Ctx → Bucket`
    (depending ONLY on `ctx`, not on the random outcome `ω`), if EVERY bucket `b`'s step e-value
    is nonnegative and fair (`E[e(b, ·)] ≤ 1`), then the routed wealth `W_next(ω) = W_prev * e(selectBucket ctx, ω)`
    satisfies `W_next(ω) ≥ 0` and `E[W_next] ≤ W_prev`! -/
theorem predictable_bucket_supermartingale {Ω Ctx Bucket : Type}
    (outcomes : List Ω) (p : Ω → R)
    (selectBucket : Ctx → Bucket) (e : Bucket → Ω → R)
    (ctx : Ctx) (W_prev : R)
    (hW : 0 ≤ W_prev)
    (he_nn : ∀ b, ∀ ω ∈ outcomes, 0 ≤ e b ω)
    (he_fair : ∀ b, discExp outcomes p (e b) ≤ 1) :
    (∀ ω ∈ outcomes, 0 ≤ W_prev * e (selectBucket ctx) ω) ∧
    discExp outcomes p (fun ω => W_prev * e (selectBucket ctx) ω) ≤ W_prev := by
  let b := selectBucket ctx
  constructor
  · intro ω hω
    exact mul_nonneg_f hW (he_nn b ω hω)
  · unfold discExp
    have hmap : outcomes.map (fun ω => p ω * (W_prev * e b ω)) =
                outcomes.map (fun ω => W_prev * (p ω * e b ω)) := by
      apply List.map_congr_left
      intro ω _
      rw [← mul_assoc_f, mul_comm_f (p ω) W_prev, mul_assoc_f]
    rw [hmap, listSum_map_mul_left]
    have hle := mul_le_mul_of_nonneg_left_f (he_fair b) hW
    rw [mul_one_f] at hle
    exact hle

/-- Theorem 15B (`ContextBucketedSixWayVerifier(conformal_only=True)` 4-Channel Fairness):
    If each of the 4 distribution-free conformal channels `(E_tx, E_rshift, E_tjac, E_scoh)` has
    `E[E_j] ≤ 1`, then their equal-weight Vovk-Wang average `(E_tx + E_rshift + E_tjac + E_scoh) / 4`
    has exact expectation `≤ 1`! -/
theorem context_bucketed_4way_fair {Ω : Type} (outcomes : List Ω) (p : Ω → R)
    (E_tx E_rs E_tj E_sc : Ω → R)
    (h1 : discExp outcomes p E_tx ≤ 1)
    (h2 : discExp outcomes p E_rs ≤ 1)
    (h3 : discExp outcomes p E_tj ≤ 1)
    (h4 : discExp outcomes p E_sc ≤ 1) :
    discExp outcomes p (fun ω => (E_tx ω + E_rs ω + E_tj ω + E_sc ω) / ofNatR 4) ≤ 1 := by
  have h4pos : (0 : R) < ofNatR 4 := ofNatR_pos (by omega : 0 < 4)
  have h14_nn : (0 : R) ≤ 1 / ofNatR 4 := div_nonneg_f zero_le_one_f h4pos
  -- Apply `vovk_wang_mixture_fair` on the 4-element channel list `[0, 1, 2, 3]`
  let channels : List Nat := [0, 1, 2, 3]
  let w : Nat → R := fun _ => 1 / ofNatR 4
  let E : Nat → Ω → R := fun j =>
    match j with
    | 0 => E_tx
    | 1 => E_rs
    | 2 => E_tj
    | _ => E_sc
  have hw_sum : listSum (channels.map w) = 1 := by
    simp only [channels, w, List.map_cons, List.map_nil, listSum_cons, listSum_nil, add_zero_f]
    rw [div_add_div_same, div_add_div_same, div_add_div_same]
    have hnum : ((1 : R) + (1 + (1 + 1))) = ofNatR 4 := by
      simp [ofNatR]
    rw [hnum, div_self_f h4pos.2.symm]
  have hmix := vovk_wang_mixture_fair outcomes channels p w E
    (fun _ _ => h14_nn) hw_sum (by
      intro j hj
      simp only [channels, List.mem_cons, List.not_mem_nil, or_false] at hj
      rcases hj with rfl | rfl | rfl | rfl
      · exact h1
      · exact h2
      · exact h3
      · exact h4)
  have heq : ∀ ω, listSum (channels.map (fun j => w j * E j ω)) =
                  (E_tx ω + E_rs ω + E_tj ω + E_sc ω) / ofNatR 4 := by
    intro ω
    simp only [channels, w, E, List.map_cons, List.map_nil, listSum_cons, listSum_nil, add_zero_f]
    have hmul : ∀ a : R, (1 / ofNatR (R := R) 4) * a = a / ofNatR 4 := by
      intro a
      show (1 * OrderedField.inv (ofNatR 4)) * a = a * OrderedField.inv (ofNatR 4)
      rw [one_mul_f, mul_comm_f]
    rw [hmul, hmul, hmul, hmul, div_add_div_same, div_add_div_same, div_add_div_same]
    rw [← add_assoc_f, ← add_assoc_f]
  have hmap : outcomes.map (fun ω => p ω * ((E_tx ω + E_rs ω + E_tj ω + E_sc ω) / ofNatR 4)) =
              outcomes.map (fun ω => p ω * listSum (channels.map (fun j => w j * E j ω))) := by
    apply List.map_congr_left
    intro ω _; rw [heq ω]
  unfold discExp at hmix ⊢
  rw [hmap]
  exact hmix

end ContextRoutingProofs

end LLMVerifyProofs
