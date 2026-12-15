/-
  LLMVerifyProofs.PeerConsensus
  -----------------------------
  Machine-checked proofs of Flywheel #12 zero-GPU peer-consensus screening
  (`detect_peer_consensus_outliers` in `llmverify/forensics.py`, Suite 123 Exp DQ):
    1. `prompt_centering_cancels_difficulty` — Subtracting the prompt mean cancels ANY arbitrary
                                               prompt-difficulty offset `d_p` identically
                                               (eliminating missing-prompt false flags like Wave 4 `baseten`!).
    2. `prompt_centering_complete_grid_invariance` — On a complete grid (every provider answers the same
                                               prompt set), prompt-centering preserves ALL pairwise
                                               differences between endpoints identically!
    3. `byzantine_median_bounded_by_honest`  — Exact `<50%` Byzantine breakdown theorem: in ANY sorted
                                               list of `n` peer scores where strictly more than `n/2`
                                               values are honest in `[lo, hi]`, the median `xs[n/2]`
                                               is GUARANTEED to lie in `[lo, hi]`!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

section PeerConsensusProofs

variable {R : Type} [OrderedField R]

/-- Arithmetic mean of a non-empty list `xs` in `R`. -/
def listMean (xs : List R) : R :=
  listSum xs / ofNatR xs.length

/-- Theorem 16A (Prompt-Centering Exact Difficulty Cancellation):
    Adding ANY prompt-difficulty constant `d_p` to every peer score on prompt `p` shifts `listMean`
    by `+d_p`, so the centered score `(x + d_p) - mean(xs + d_p)` equals `x - mean(xs)` IDENTICALLY! -/
theorem prompt_centering_cancels_difficulty (xs : List R) (x d : R) (hne : 0 < xs.length) :
    (x + d) - listMean (xs.map (fun v => v + d)) = x - listMean xs := by
  unfold listMean
  rw [List.length_map]
  have hn_pos : (0 : R) < ofNatR xs.length := ofNatR_pos hne
  have hsum : listSum (xs.map (fun v => v + d)) = listSum xs + ofNatR xs.length * d := by
    have h1 := listSum_map_add xs (fun v => v) (fun _ => d)
    simp only [List.map_id'] at h1
    rw [h1, listSum_map_const]
  rw [hsum, ← div_add_div_same, mul_div_cancel_left_f hn_pos.2.symm]
  -- `(x + d) - (mean + d) = x - mean`
  rw [sub_eq_add_neg, sub_eq_add_neg, neg_add_f]
  calc (x + d) + (-(listSum xs / ofNatR xs.length) + -d)
      = x + (d + (-(listSum xs / ofNatR xs.length) + -d)) := add_assoc_f _ _ _
    _ = x + (-(listSum xs / ofNatR xs.length) + (d + -d)) := by
          rw [← add_assoc_f d, add_comm_f d (-(listSum xs / ofNatR xs.length)), add_assoc_f]
    _ = x + -(listSum xs / ofNatR xs.length) := by rw [add_right_neg_f, add_zero_f]

/-- Theorem 16B (Complete-Grid Pairwise Difference Preservation):
    When two endpoints `A` and `B` are evaluated on the exact same prompt list `prompts` with per-prompt
    means `mu(p)`, subtracting `mu(p)` cancels out of `sum_p (A(p) - mu(p)) - sum_p (B(p) - mu(p))`,
    leaving the exact same difference `sum_p A(p) - sum_p B(p)`! -/
theorem prompt_centering_complete_grid_invariance {P : Type} (prompts : List P)
    (scoreA scoreB mu : P → R) :
    listSum (prompts.map (fun p => scoreA p - mu p)) -
    listSum (prompts.map (fun p => scoreB p - mu p)) =
    listSum (prompts.map scoreA) - listSum (prompts.map scoreB) := by
  have hsplit : ∀ (f : P → R),
      listSum (prompts.map (fun p => f p - mu p)) =
      listSum (prompts.map f) - listSum (prompts.map mu) := by
    intro f
    have h1 : prompts.map (fun p => f p - mu p) = prompts.map (fun p => f p + (-mu p)) := rfl
    rw [h1, listSum_map_add]
    have hneg : listSum (prompts.map (fun p => -mu p)) = -listSum (prompts.map mu) := by
      clear h1
      induction prompts with
      | nil =>
        simp only [List.map_nil, listSum_nil]
        have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this.symm
      | cons a rest ih =>
        simp only [List.map_cons, listSum_cons, ih, neg_add_f]
    rw [hneg]; rfl
  rw [hsplit scoreA, hsplit scoreB]
  -- `(SA - SM) - (SB - SM) = SA - SB`
  rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add_f, neg_neg_f]
  let SM := listSum (prompts.map mu)
  calc (listSum (prompts.map scoreA) + -SM) + (-listSum (prompts.map scoreB) + SM)
      = listSum (prompts.map scoreA) + (-SM + (-listSum (prompts.map scoreB) + SM)) := add_assoc_f _ _ _
    _ = listSum (prompts.map scoreA) + (-listSum (prompts.map scoreB) + (-SM + SM)) := by
          rw [← add_assoc_f (-SM), add_comm_f (-SM) (-listSum (prompts.map scoreB)), add_assoc_f]
    _ = listSum (prompts.map scoreA) + -listSum (prompts.map scoreB) := by rw [add_left_neg_f, add_zero_f]

/-- Helper: in a pairwise-sorted list `xs` (`xs.Pairwise (· ≤ ·)`), `i ≤ j → xs[i] ≤ xs[j]`. -/
private theorem sorted_getElem_le {xs : List R} (hsort : xs.Pairwise (· ≤ ·))
    {i j : Nat} (hi : i < xs.length) (hj : j < xs.length) (hij : i ≤ j) :
    xs[i]'hi ≤ xs[j]'hj := by
  induction xs generalizing i j with
  | nil => exact False.elim (Nat.not_lt_zero i hi)
  | cons a rest ih =>
    rw [List.pairwise_cons] at hsort
    rcases hsort with ⟨ha_le, hrest⟩
    cases i with
    | zero =>
      cases j with
      | zero => exact le_refl_f a
      | succ j' =>
        simp only [List.getElem_cons_zero, List.getElem_cons_succ]
        have hj' : j' < rest.length := Nat.lt_of_succ_lt_succ hj
        exact ha_le (rest[j']'hj') (List.getElem_mem hj')
    | succ i' =>
      cases j with
      | zero => omega
      | succ j' =>
        simp only [List.getElem_cons_succ]
        exact ih hrest (Nat.lt_of_succ_lt_succ hi) (Nat.lt_of_succ_lt_succ hj) (Nat.le_of_succ_le_succ hij)

/-- Count of indices `i < xs.length` whose element satisfies `P`. -/
private def countIdx (xs : List R) (P : R → Bool) : Nat :=
  (xs.filter P).length

omit [OrderedField R] in
private theorem countIdx_eq_split (xs : List R) (k : Nat) (P : R → Bool) :
    countIdx xs P = countIdx (xs.take k) P + countIdx (xs.drop k) P := by
  unfold countIdx
  have hsplit : xs = xs.take k ++ xs.drop k := (List.take_append_drop k xs).symm
  conv => lhs; rw [hsplit]
  rw [List.filter_append, List.length_append]

omit [OrderedField R] in
private theorem exists_mem_of_countIdx_pos (xs : List R) (P : R → Bool) (hpos : 0 < countIdx xs P) :
    ∃ x ∈ xs, P x = true := by
  unfold countIdx at hpos
  cases h : xs.filter P with
  | nil => rw [h] at hpos; simp at hpos
  | cons x _ =>
    have hm : x ∈ xs.filter P := by rw [h]; simp
    rw [List.mem_filter] at hm
    exact ⟨x, hm.1, hm.2⟩

/-- Theorem 16C (Exact `< 50%` Byzantine Median Breakdown Point):
    Let `xs` be ANY sorted list of `n > 0` peer scores (`xs.Pairwise (· ≤ ·)`).
    If strictly more than half of the entries (`n < 2 * h`) are honest values in `[lo, hi]`,
    then the median `xs[n / 2]` is GUARANTEED to satisfy `lo ≤ xs[n / 2] ≤ hi`!
    Equivalently: a colluding Byzantine cartel of size `≤ ⌊(n-1)/2⌋` can NEVER push the median
    outside the honest range! -/
theorem byzantine_median_bounded_by_honest (xs : List R) (lo hi : R)
    (hsort : xs.Pairwise (· ≤ ·))
    (hne : 0 < xs.length)
    (hhonest : xs.length < 2 * countIdx xs (fun v =>
      (Classical.propDecidable (lo ≤ v ∧ v ≤ hi)).decide)) :
    let mid : Nat := xs.length / 2
    let hmid : mid < xs.length := Nat.div_lt_self hne (by omega)
    lo ≤ xs[mid]'hmid ∧ xs[mid]'hmid ≤ hi := by
  intro mid hmid
  let isHon : R → Bool := fun v => (Classical.propDecidable (lo ≤ v ∧ v ≤ hi)).decide
  have hhon : xs.length < 2 * countIdx xs isHon := hhonest
  -- Lower bound `lo ≤ xs[mid]`: at least 1 honest element MUST lie in `xs.take (mid + 1)`
  have hlo : lo ≤ xs[mid]'hmid := by
    have hsplit := countIdx_eq_split xs (mid + 1) isHon
    have hdrop_le : countIdx (xs.drop (mid + 1)) isHon ≤ (xs.drop (mid + 1)).length :=
      List.length_filter_le _ _
    have hdrop_len : (xs.drop (mid + 1)).length = xs.length - (mid + 1) := List.length_drop
    have htake_pos : 0 < countIdx (xs.take (mid + 1)) isHon := by omega
    rcases exists_mem_of_countIdx_pos (xs.take (mid + 1)) isHon htake_pos with ⟨v, hv_mem, hv_hon⟩
    have hv_bounds : lo ≤ v ∧ v ≤ hi := by
      dsimp [isHon] at hv_hon
      by_cases hb : lo ≤ v ∧ v ≤ hi
      · exact hb
      · simp [hb] at hv_hon
    rcases List.getElem_of_mem hv_mem with ⟨i, hi_lt, hi_eq⟩
    have hi_le_mid : i ≤ mid := by
      have hlen_t : (xs.take (mid + 1)).length = min (mid + 1) xs.length := List.length_take
      omega
    have hi_xs : i < xs.length := Nat.lt_of_le_of_lt hi_le_mid hmid
    have hv_eq : xs[i]'hi_xs = v := by
      have htk : (xs.take (mid + 1))[i]'hi_lt = xs[i]'hi_xs := List.getElem_take
      rw [← hi_eq]; exact htk.symm
    have hle_mid := sorted_getElem_le hsort hi_xs hmid hi_le_mid
    rw [hv_eq] at hle_mid
    exact le_trans_f hv_bounds.1 hle_mid
  -- Upper bound `xs[mid] ≤ hi`: at least 1 honest element MUST lie in `xs.drop mid`
  have hhi : xs[mid]'hmid ≤ hi := by
    have hsplit := countIdx_eq_split xs mid isHon
    have htake_le : countIdx (xs.take mid) isHon ≤ (xs.take mid).length :=
      List.length_filter_le _ _
    have htake_len : (xs.take mid).length = min mid xs.length := List.length_take
    have hdrop_pos : 0 < countIdx (xs.drop mid) isHon := by omega
    rcases exists_mem_of_countIdx_pos (xs.drop mid) isHon hdrop_pos with ⟨v, hv_mem, hv_hon⟩
    have hv_bounds : lo ≤ v ∧ v ≤ hi := by
      dsimp [isHon] at hv_hon
      by_cases hb : lo ≤ v ∧ v ≤ hi
      · exact hb
      · simp [hb] at hv_hon
    rcases List.getElem_of_mem hv_mem with ⟨j, hj_lt, hj_eq⟩
    have hidx_lt : mid + j < xs.length := by
      have hlen_d : (xs.drop mid).length = xs.length - mid := List.length_drop
      omega
    have hv_eq : xs[mid + j]'hidx_lt = v := by
      have hdp : (xs.drop mid)[j]'hj_lt = xs[mid + j]'hidx_lt := List.getElem_drop
      rw [← hj_eq]; exact hdp.symm
    have hle_j := sorted_getElem_le hsort hmid hidx_lt (Nat.le_add_right mid j)
    rw [hv_eq] at hle_j
    exact le_trans_f hle_j hv_bounds.2
  exact ⟨hlo, hhi⟩

/-- Exact Python `_median` (`llmverify/forensics.py:3729-3732`) on a sorted non-empty list `xs`:
    returns `xs[n/2]` for odd `n`, and `(xs[n/2 - 1] + xs[n/2]) / 2` for even `n` (`0` on empty). -/
def avgMedian (xs : List R) : R :=
  if h : 0 < xs.length then
    let m := xs.length / 2
    have hm : m < xs.length := Nat.div_lt_self h (by omega)
    if xs.length % 2 = 1 then
      xs[m]'hm
    else
      have hm1 : m - 1 < xs.length := by omega
      (xs[m - 1]'hm1 + xs[m]'hm) / ofNatR 2
  else 0

/-- Theorem 16D (Median-Centering Exact Difficulty Cancellation — matches Python `_median`):
    Shifting every sorted score on prompt `p` by `+d` shifts `avgMedian` by `+d`, so
    `(x + d) - avgMedian (xs.map (· + d)) = x - avgMedian xs` IDENTICALLY! -/
theorem avg_median_shift_equivariant (xs : List R) (d : R) (hne : 0 < xs.length) :
    avgMedian (xs.map (fun v => v + d)) = avgMedian xs + d := by
  unfold avgMedian
  have hlen : (xs.map (fun v => v + d)).length = xs.length := by simp
  simp only [hne, ↓reduceDIte, hlen]
  by_cases hodd : xs.length % 2 = 1
  · simp only [hodd, ↓reduceIte, List.getElem_map]
  · simp only [hodd, ↓reduceIte, List.getElem_map]
    have h2pos : (0 : R) < ofNatR 2 := ofNatR_pos (by omega : 0 < 2)
    have h2d : d + d = ofNatR 2 * d := by
      simp only [ofNatR, zero_add_f, right_distrib_f, one_mul_f]
    -- `((a + d) + (b + d)) / 2 = (a + b) / 2 + d`
    let a := xs[xs.length / 2 - 1]'(by omega)
    let b := xs[xs.length / 2]'(Nat.div_lt_self hne (by omega))
    have hnum : (a + d) + (b + d) = (a + b) + ofNatR 2 * d := by
      rw [← h2d]
      calc (a + d) + (b + d)
          = a + (d + (b + d)) := add_assoc_f _ _ _
        _ = a + ((b + d) + d) := by rw [add_comm_f d (b + d)]
        _ = a + (b + (d + d)) := by rw [add_assoc_f b d d]
        _ = (a + b) + (d + d) := (add_assoc_f a b (d + d)).symm
    change ((a + d) + (b + d)) / ofNatR 2 = (a + b) / ofNatR 2 + d
    rw [hnum, ← div_add_div_same, mul_div_cancel_left_f h2pos.2.symm]

theorem median_centering_cancels_difficulty (xs : List R) (x d : R) (hne : 0 < xs.length) :
    (x + d) - avgMedian (xs.map (fun v => v + d)) = x - avgMedian xs := by
  rw [avg_median_shift_equivariant xs d hne]
  rw [sub_eq_add_neg, sub_eq_add_neg, neg_add_f]
  calc (x + d) + (-avgMedian xs + -d)
      = x + (d + (-avgMedian xs + -d)) := add_assoc_f _ _ _
    _ = x + (-avgMedian xs + (d + -d)) := by rw [← add_assoc_f d, add_comm_f d (-avgMedian xs), add_assoc_f]
    _ = x + -avgMedian xs := by rw [add_right_neg_f, add_zero_f]

/-- Theorem 16E (Exact `< 50%` Byzantine Breakdown Point for Python's Odd/Even `avgMedian`):
    In ANY sorted list `xs` of `n > 0` peer scores where strictly more than `n/2` values are honest
    in `[lo, hi]`, Python's exact `avgMedian xs` (middle element for odd `n`, average of the two
    middle elements for even `n`) is GUARANTEED to lie in `[lo, hi]`! -/
theorem byzantine_avg_median_bounded_by_honest (xs : List R) (lo hi : R)
    (hsort : xs.Pairwise (· ≤ ·))
    (hne : 0 < xs.length)
    (hhonest : xs.length < 2 * countIdx xs (fun v => decide (lo ≤ v ∧ v ≤ hi))) :
    lo ≤ avgMedian xs ∧ avgMedian xs ≤ hi := by
  let isHon : R → Bool := fun v => decide (lo ≤ v ∧ v ≤ hi)
  have hhon : xs.length < 2 * countIdx xs isHon := hhonest
  have hmid_lt : xs.length / 2 < xs.length := Nat.div_lt_self hne (by omega)
  -- Helper: any index `k < xs.length` with `xs.length - (k + 1) < countIdx xs isHon` satisfies `lo ≤ xs[k]`
  have hlo_at : ∀ (k : Nat) (hk : k < xs.length),
      xs.length - (k + 1) < countIdx xs isHon → lo ≤ xs[k]'hk := by
    intro k hk hcnt
    have hsplit := countIdx_eq_split xs (k + 1) isHon
    have hdrop_le : countIdx (xs.drop (k + 1)) isHon ≤ (xs.drop (k + 1)).length :=
      List.length_filter_le _ _
    have hdrop_len : (xs.drop (k + 1)).length = xs.length - (k + 1) := List.length_drop
    have htake_pos : 0 < countIdx (xs.take (k + 1)) isHon := by omega
    rcases exists_mem_of_countIdx_pos (xs.take (k + 1)) isHon htake_pos with ⟨v, hv_mem, hv_hon⟩
    have hv_bounds : lo ≤ v ∧ v ≤ hi := of_decide_eq_true hv_hon
    rcases List.getElem_of_mem hv_mem with ⟨i, hi_lt, hi_eq⟩
    have hi_le_k : i ≤ k := by
      have hlen_t : (xs.take (k + 1)).length = min (k + 1) xs.length := List.length_take
      omega
    have hi_xs : i < xs.length := Nat.lt_of_le_of_lt hi_le_k hk
    have hv_eq : xs[i]'hi_xs = v := by
      have htk : (xs.take (k + 1))[i]'hi_lt = xs[i]'hi_xs := List.getElem_take
      rw [← hi_eq]; exact htk.symm
    have hle_k := sorted_getElem_le hsort hi_xs hk hi_le_k
    rw [hv_eq] at hle_k
    exact le_trans_f hv_bounds.1 hle_k
  -- Helper: any index `k < xs.length` with `k < countIdx xs isHon` satisfies `xs[k] ≤ hi`
  have hhi_at : ∀ (k : Nat) (hk : k < xs.length),
      k < countIdx xs isHon → xs[k]'hk ≤ hi := by
    intro k hk hcnt
    have hsplit := countIdx_eq_split xs k isHon
    have htake_le : countIdx (xs.take k) isHon ≤ (xs.take k).length :=
      List.length_filter_le _ _
    have htake_len : (xs.take k).length = min k xs.length := List.length_take
    have hdrop_pos : 0 < countIdx (xs.drop k) isHon := by omega
    rcases exists_mem_of_countIdx_pos (xs.drop k) isHon hdrop_pos with ⟨v, hv_mem, hv_hon⟩
    have hv_bounds : lo ≤ v ∧ v ≤ hi := of_decide_eq_true hv_hon
    rcases List.getElem_of_mem hv_mem with ⟨j, hj_lt, hj_eq⟩
    have hidx_lt : k + j < xs.length := by
      have hlen_d : (xs.drop k).length = xs.length - k := List.length_drop
      omega
    have hv_eq : xs[k + j]'hidx_lt = v := by
      have hdp : (xs.drop k)[j]'hj_lt = xs[k + j]'hidx_lt := List.getElem_drop
      rw [← hj_eq]; exact hdp.symm
    have hle_j := sorted_getElem_le hsort hk hidx_lt (Nat.le_add_right k j)
    rw [hv_eq] at hle_j
    exact le_trans_f hle_j hv_bounds.2
  unfold avgMedian
  simp only [hne, ↓reduceDIte]
  by_cases hodd : xs.length % 2 = 1
  · simp only [hodd, ↓reduceIte]
    exact ⟨hlo_at (xs.length / 2) hmid_lt (by omega), hhi_at (xs.length / 2) hmid_lt (by omega)⟩
  · simp only [hodd, ↓reduceIte]
    have hm1_lt : xs.length / 2 - 1 < xs.length := by omega
    have hlo1 : lo ≤ xs[xs.length / 2 - 1]'hm1_lt := hlo_at (xs.length / 2 - 1) hm1_lt (by omega)
    have hlo2 : lo ≤ xs[xs.length / 2]'hmid_lt := hlo_at (xs.length / 2) hmid_lt (by omega)
    have hhi1 : xs[xs.length / 2 - 1]'hm1_lt ≤ hi := hhi_at (xs.length / 2 - 1) hm1_lt (by omega)
    have hhi2 : xs[xs.length / 2]'hmid_lt ≤ hi := hhi_at (xs.length / 2) hmid_lt (by omega)
    have h2pos : (0 : R) < ofNatR 2 := ofNatR_pos (by omega : 0 < 2)
    have h2x : ∀ a : R, (a + a) / ofNatR 2 = a := by
      intro a
      have h2a : a + a = ofNatR 2 * a := by simp only [ofNatR, zero_add_f, right_distrib_f, one_mul_f]
      rw [h2a, mul_div_cancel_left_f h2pos.2.symm]
    refine ⟨?_, ?_⟩
    · have hsum := add_le_add_f hlo1 hlo2
      have hdiv := div_le_div_of_pos_right hsum h2pos
      rw [h2x lo] at hdiv; exact hdiv
    · have hsum := add_le_add_f hhi1 hhi2
      have hdiv := div_le_div_of_pos_right hsum h2pos
      rw [h2x hi] at hdiv; exact hdiv

end PeerConsensusProofs

end LLMVerifyProofs
