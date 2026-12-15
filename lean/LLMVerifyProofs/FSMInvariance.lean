/-
  LLMVerifyProofs.FSMInvariance
  -----------------------------
  Machine-checked proof of `conditional_fsm_wgap` `Z_FSM`-cancellation and zero-bias invariance
  under honest grammar/JSON-schema constrained decoding (`llmverify/metrics.py:164-200`, Suite 109 / Flywheel #7).

  Under honest FSM masking, every allowed token's unnormalized probability is multiplied by the exact
  same positive renormalization factor `α = 1 / Z_FSM > 0` (equivalently, every allowed logprob is
  shifted by `-log Z_FSM`). We prove:
    1. `renorm_scale_invariant`         — Scaling every weight by ANY `α > 0` leaves the renormalized
                                          conditional distribution `q_i / ∑ q_j` IDENTICAL!
    2. `conditional_wgap_nonneg`        — `conditional_fsm_wgap ≥ 0` always.
    3. `conditional_wgap_shift_invariant` — Shifting all worker logprobs by ANY constant `c` (`w'_i = w_i - c`,
                                          i.e. `exp(w'_i) = α * exp(w_i)`) leaves `conditional_fsm_wgap` IDENTICAL!
    4. `conditional_wgap_zero_honest_fsm` — Under honest FSM decoding (`w'_i = r_i - c` on shared support `S`),
                                          `conditional_fsm_wgap = 0` IDENTICALLY!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

section FSMProofs

variable {R : Type} [OrderedField R]

/-- Renormalized probability vector over a finite support list `qs`. -/
def renormProbs (qs : List R) : List R :=
  let Z := listSum qs
  qs.map (fun q => q / Z)

/-- Theorem 12A: Positive scaling invariance (`q'_i = α * q_i`, `α = 1 / Z_FSM > 0`) cancels `α` identically! -/
theorem renorm_scale_invariant (qs : List R) (alpha : R)
    (halpha : alpha ≠ 0) (hZ : listSum qs ≠ 0) :
    renormProbs (qs.map (fun q => alpha * q)) = renormProbs qs := by
  unfold renormProbs
  have hsum : listSum (qs.map (fun q => alpha * q)) = alpha * listSum qs := by
    have h1 := listSum_map_mul_left qs alpha (fun q => q)
    simp only [List.map_id'] at h1
    exact h1
  rw [hsum, List.map_map]
  apply List.map_congr_left
  intro q _
  exact mul_div_mul_left_f halpha q (listSum qs) hZ

/-- Abstract log-renormalized conditional Wgap over paired `(ref_prob, worker_prob)` and `(ref_lp, worker_lp)`
    with log-normalizers `logZr, logZw` satisfying additive shift `logZ(w - c) = logZ(w) - c`
    (exact mathematical property of `logsumexp`: `log(∑ exp(w_i - c)) = log(∑ exp(w_i)) - c`!). -/
noncomputable def conditionalFsmWgap (rProbs rLps wLps : List R) (logZr logZw : R) : R :=
  let rCond := rLps.map (fun x => x - logZr)
  let wCond := wLps.map (fun x => x - logZw)
  let diffs := List.zipWith (fun rc wc => absR (wc - rc)) rCond wCond
  listSum (List.zipWith (fun rp d => rp * d) rProbs diffs)

/-- Theorem 12B: Exact nonnegativity of `conditional_fsm_wgap` whenever conditional probabilities `rProbs ≥ 0`. -/
theorem conditional_wgap_nonneg (rProbs rLps wLps : List R) (logZr logZw : R)
    (hrp : ∀ p ∈ rProbs, (0 : R) ≤ p) :
    0 ≤ conditionalFsmWgap rProbs rLps wLps logZr logZw := by
  unfold conditionalFsmWgap
  let rCond := rLps.map (fun x => x - logZr)
  let wCond := wLps.map (fun x => x - logZw)
  let diffs := List.zipWith (fun rc wc => absR (wc - rc)) rCond wCond
  show 0 ≤ listSum (List.zipWith (fun rp d => rp * d) rProbs diffs)
  apply listSum_nonneg
  intro x hx
  have hmem : ∀ (ps ds : List R),
      (∀ p ∈ ps, (0 : R) ≤ p) → (∀ d ∈ ds, (0 : R) ≤ d) →
      ∀ z ∈ List.zipWith (fun a b => a * b) ps ds, (0 : R) ≤ z := by
    intro ps
    induction ps with
    | nil => intro ds _ _ z hz; cases ds <;> simp at hz
    | cons p ps ih =>
      intro ds hps hds z hz
      cases ds with
      | nil => simp at hz
      | cons d ds =>
        simp only [List.zipWith_cons_cons, List.mem_cons] at hz
        rcases hz with rfl | hz'
        · exact mul_nonneg_f (hps p (by simp)) (hds d (by simp))
        · exact ih ds (fun a ha => hps a (by simp [ha])) (fun b hb => hds b (by simp [hb])) z hz'
  have hdiffs : ∀ d ∈ diffs, (0 : R) ≤ d := by
    intro d hd
    have hzip : ∀ (as bs : List R) (y : R), y ∈ List.zipWith (fun a b => absR (b - a)) as bs → (0 : R) ≤ y := by
      intro as
      induction as with
      | nil => intro bs y hy; cases bs <;> simp at hy
      | cons a as iha =>
        intro bs y hy
        cases bs with
        | nil => simp at hy
        | cons b bs =>
          simp only [List.zipWith_cons_cons, List.mem_cons] at hy
          rcases hy with rfl | hy'
          · exact absR_nonneg _
          · exact iha bs y hy'
    exact hzip rCond wCond d hd
  exact hmem rProbs diffs hrp hdiffs x hx

/-- Theorem 13A: Exact `Z_FSM` additive logprob shift-invariance:
    shifting EVERY worker logprob by `-c = -log Z_FSM` (and `logZw` by `-c`, by `logsumexp` shift equivariance)
    leaves `conditional_fsm_wgap` BIT-FOR-BIT IDENTICAL! -/
theorem conditional_wgap_shift_invariant (rProbs rLps wLps : List R) (logZr logZw c : R) :
    conditionalFsmWgap rProbs rLps (wLps.map (fun w => w - c)) logZr (logZw - c) =
    conditionalFsmWgap rProbs rLps wLps logZr logZw := by
  unfold conditionalFsmWgap
  have hcond : (wLps.map (fun w => w - c)).map (fun x => x - (logZw - c)) =
               wLps.map (fun x => x - logZw) := by
    rw [List.map_map]
    induction wLps with
    | nil => rfl
    | cons w ws ih =>
      simp only [List.map_cons, Function.comp_apply]
      have h1 : (w - c) - (logZw - c) = w - logZw := by
        rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg,
            neg_add_f, neg_neg_f, add_assoc_f, ← add_assoc_f (-c) (-logZw) c,
            add_comm_f (-c) (-logZw), add_assoc_f (-logZw) (-c) c, add_left_neg_f, add_zero_f]
      rw [h1, ih]
  rw [hcond]

/-- Theorem 13B: Exact zero bias under honest FSM decoding (`w_i = r_i - c` for ANY `c = log Z_FSM`):
    `conditional_fsm_wgap = 0` IDENTICALLY! -/
theorem conditional_wgap_zero_honest_fsm (rProbs rLps : List R) (logZr c : R) :
    conditionalFsmWgap rProbs rLps (rLps.map (fun r => r - c)) logZr (logZr - c) = 0 := by
  rw [conditional_wgap_shift_invariant]
  unfold conditionalFsmWgap
  dsimp only
  have hzero_diffs : ∀ (xs : List R),
      List.zipWith (fun rc wc => absR (wc - rc)) xs xs = xs.map (fun _ => (0 : R)) := by
    intro xs
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.zipWith_cons_cons, List.map_cons, sub_self_f, absR_zero, ih]
  rw [hzero_diffs]
  have hmul_zero : ∀ (ps xs : List R),
      listSum (List.zipWith (fun rp d => rp * d) ps (xs.map (fun _ => (0 : R)))) = 0 := by
    intro ps
    induction ps with
    | nil => intro xs; cases xs <;> simp
    | cons p ps ih =>
      intro xs
      cases xs with
      | nil => simp
      | cons x xs =>
        simp only [List.map_cons, List.zipWith_cons_cons, listSum_cons, mul_zero_f, zero_add_f]
        exact ih xs
  exact hmul_zero rProbs _

end FSMProofs

end LLMVerifyProofs
