/-
  LLMVerifyProofs.SpeculativeDecoding
  -----------------------------------
  Machine-checked formal proofs for Exact vs. Lossy Speculative Decoding (`Suite 139`,
  zero external dependencies, zero `sorry`, standard Lean core axioms only):

    49. `exact_speculative_preserves_target`  — Leviathan exact speculative decoding preserves the
                                                target distribution identically (`exactSpecProb = p`)
                                                for every token in any finite vocabulary.
    50. `exact_speculative_zero_stat_shift`   — Exact speculative decoding produces identically zero
                                                expectation shift `E_{p_spec}[f] = E_p[f]` for ANY
                                                verifier statistic / neural channel `f`.
    51. `lossy_speculative_is_valid_dist`     — Any relaxed acceptance schedule `β ∈ [0, 1]` with
                                                valid fallback distribution `r` induces a valid
                                                probability distribution (`p_lossy ≥ 0`, `∑ p_lossy = 1`).
    52. `lossy_speculative_overdraft_inflation` — Any over-drafted token with `q(ω) * β(ω) > p(ω)`
                                                receives strictly inflated probability
                                                `p_lossy(ω) - p(ω) ≥ q(ω) * β(ω) - p(ω) > 0`.
    53. `lossy_speculative_l1_lower_bound`    — The L1 distance (`2 * TV(p_lossy, p)`) is bounded
                                                below by `2 * ∑ max(0, q(ω) * β(ω) - p(ω))`,
                                                proving relaxed speculative decoding leaves a
                                                strictly positive statistical footprint.
-/

import LLMVerifyProofs.OrderedField
import LLMVerifyProofs.EProcess

namespace LLMVerifyProofs

section SpeculativeDecodingProofs

variable {R : Type} [OrderedField R]

/-- Exact Leviathan acceptance probability `min(1, p(ω) / q(ω))` (defaulting to `1` when `q(ω) ≤ 0`). -/
def exactAcceptProb {Ω : Type} (p q : Ω → R) (ω : Ω) : R :=
  if q ω ≤ 0 then 1 else minR 1 (p ω / q ω)

/-- Unnormalized positive residual `max(0, p(ω) - q(ω))`. -/
def specResidualRaw {Ω : Type} (p q : Ω → R) (ω : Ω) : R :=
  maxR 0 (p ω - q ω)

/-- Total draft acceptance probability `α = ∑ q(ω) * exactAcceptProb(ω)`. -/
def specAcceptTotal {Ω : Type} (vocab : List Ω) (p q : Ω → R) : R :=
  listSum (vocab.map (fun ω => q ω * exactAcceptProb p q ω))

/-- Total positive residual mass `Z = ∑ max(0, p(ω) - q(ω))`. -/
def specResidualTotal {Ω : Type} (vocab : List Ω) (p q : Ω → R) : R :=
  listSum (vocab.map (specResidualRaw p q))

/-- Exact Leviathan speculative decoding output probability for token `ω`. -/
def exactSpecProb {Ω : Type} (vocab : List Ω) (p q : Ω → R) (ω : Ω) : R :=
  let α := specAcceptTotal vocab p q
  let z := specResidualTotal vocab p q
  q ω * exactAcceptProb p q ω +
    if z ≤ 0 then 0 else (1 - α) * (specResidualRaw p q ω / z)

/-- Lossy / relaxed speculative decoding output probability with arbitrary acceptance
    schedule `β : Ω → R` and fallback distribution `r : Ω → R`. -/
def lossySpecProb {Ω : Type} (vocab : List Ω) (q β r : Ω → R) (ω : Ω) : R :=
  let α := listSum (vocab.map (fun x => q x * β x))
  q ω * β ω + (1 - α) * r ω

/-- L1 distance `∑ |u(ω) - v(ω)|` (`= 2 * TV(u, v)`) between two distributions on `vocab`. -/
def distL1 {Ω : Type} (vocab : List Ω) (u v : Ω → R) : R :=
  listSum (vocab.map (fun ω => absR (u ω - v ω)))

/-- Total over-draft excess `∑ max(0, q(ω) * β(ω) - p(ω))`. -/
def overdraftExcess {Ω : Type} (vocab : List Ω) (p q β : Ω → R) : R :=
  listSum (vocab.map (fun ω => maxR 0 (q ω * β ω - p ω)))

/-! ### Helper identities for `minR`, `maxR`, `absR`, and `listSum` -/

private theorem minR_add_maxR_sub (a b : R) : minR a b + maxR 0 (a - b) = a := by
  unfold minR maxR
  by_cases h : a ≤ b
  · have hsub : a - b ≤ 0 := by
      have h1 := add_le_add_right_f (-b) h
      rw [add_right_neg_f] at h1
      exact h1
    by_cases h0 : (0 : R) ≤ a - b
    · have heq : a - b = 0 := le_antisymm_f hsub h0
      simp [h, heq]
    · simp [h, h0]
  · have hba : b ≤ a := by
      rcases le_total_f a b with hab | hba
      · exact False.elim (h hab)
      · exact hba
    have h0 : (0 : R) ≤ a - b := sub_nonneg_of_le hba
    simp [h, h0]
    rw [add_comm_f b (a - b), sub_add_cancel_f]

private theorem mul_exactAcceptProb_eq_minR {Ω : Type} {p q : Ω → R} {ω : Ω}
    (hp : (0 : R) ≤ p ω) (hq : (0 : R) ≤ q ω) :
    q ω * exactAcceptProb p q ω = minR (p ω) (q ω) := by
  unfold exactAcceptProb minR
  by_cases hq0 : q ω ≤ 0
  · have hqeq : q ω = 0 := le_antisymm_f hq0 hq
    simp [hqeq]
    by_cases hp0 : p ω ≤ 0
    · have hpeq : p ω = 0 := le_antisymm_f hp0 hp
      simp [hpeq]
    · simp [hp0]
  · have hqpos : (0 : R) < q ω := ⟨hq, fun heq => hq0 (by rw [← heq]; exact le_refl_f 0)⟩
    simp [hq0]
    by_cases hle : (1 : R) ≤ p ω / q ω
    · have hqp : q ω ≤ p ω := by
        have hm := mul_le_mul_of_nonneg_right_f hle hqpos.1
        rw [one_mul_f, div_mul_cancel_f (p ω) hqpos.2.symm] at hm
        exact hm
      simp [hle]
      by_cases hpq : p ω ≤ q ω
      · simp [(le_antisymm_f hpq hqp).symm]
      · simp [hpq]
    · have hlt : p ω / q ω ≤ 1 := by
        rcases le_total_f (1 : R) (p ω / q ω) with h1 | h2
        · exact False.elim (hle h1)
        · exact h2
      have hpq : p ω ≤ q ω := by
        have hm := mul_le_mul_of_nonneg_right_f hlt hqpos.1
        rw [one_mul_f, div_mul_cancel_f (p ω) hqpos.2.symm] at hm
        exact hm
      simp [hle, hpq]
      rw [mul_comm_f (q ω) (p ω / q ω), div_mul_cancel_f (p ω) hqpos.2.symm]

private theorem listSum_eq_zero_of_nonneg {α : Type} {l : List α} {f : α → R}
    (hnn : ∀ x ∈ l, (0 : R) ≤ f x) (hsum : listSum (l.map f) ≤ 0) :
    ∀ x ∈ l, f x = 0 := by
  induction l with
  | nil => intro x hx; cases hx
  | cons a t ih =>
    simp only [List.map_cons, listSum_cons] at hsum
    have ha0 : (0 : R) ≤ f a := hnn a (by simp)
    have ht0 : (0 : R) ≤ listSum (t.map f) :=
      listSum_nonneg (fun y hy => by
        rcases List.mem_map.mp hy with ⟨z, hz, rfl⟩
        exact hnn z (by simp [hz]))
    have hale : f a ≤ 0 := by
      have h1 : f a + 0 ≤ f a + listSum (t.map f) := add_le_add_left_f (f a) ht0
      rw [add_zero_f] at h1
      exact le_trans_f h1 hsum
    have haeq : f a = 0 := le_antisymm_f hale ha0
    have htle : listSum (t.map f) ≤ 0 := by
      rw [haeq, zero_add_f] at hsum; exact hsum
    have iht := ih (fun z hz => hnn z (by simp [hz])) htle
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hxt
    · exact haeq
    · exact iht x hxt

private theorem listSum_map_sub {α : Type} (l : List α) (f g : α → R) :
    listSum (l.map (fun x => f x - g x)) = listSum (l.map f) - listSum (l.map g) := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, listSum_cons, ih]
    rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add_f]
    calc (f a + -g a) + (listSum (t.map f) + -listSum (t.map g))
        = (f a + listSum (t.map f)) + (-g a + -listSum (t.map g)) := by
            rw [add_assoc_f, ← add_assoc_f (-g a), add_comm_f (-g a) (listSum (t.map f)),
                add_assoc_f (listSum (t.map f)), ← add_assoc_f]

private theorem absR_eq_pos_add_neg (d : R) : absR d = maxR 0 d + maxR 0 (-d) := by
  unfold absR maxR
  rcases le_total_f (0 : R) d with h0d | hd0
  · have hnd0 : -d ≤ 0 := by
      have h1 := neg_le_neg_f h0d
      have hz : -(0 : R) = 0 := by have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
      rw [hz] at h1; exact h1
    have hnd_le_d : -d ≤ d := le_trans_f hnd0 h0d
    by_cases h1 : d ≤ -d
    · have heq : d = -d := le_antisymm_f h1 hnd_le_d
      have hd_eq0 : d = 0 := by
        have h2 : d + d = 0 := by rw [← add_right_neg_f d, ← heq]
        by_cases hz : d = 0
        · exact hz
        · have hpos : (0 : R) < d := ⟨h0d, fun hc => hz hc.symm⟩
          have hgt : (0 : R) < d + d := add_pos_of_pos_of_nonneg hpos h0d
          exact False.elim (hgt.2 h2.symm)
      have hz : -(0 : R) = 0 := by have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
      simp [hd_eq0, hz, le_refl_f]
    · by_cases h2 : (0 : R) ≤ -d
      · have hnd_eq0 : -d = 0 := le_antisymm_f hnd0 h2
        have hd_eq0 : d = 0 := by
          rw [← neg_neg_f d, hnd_eq0]
          have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
        have hz : -(0 : R) = 0 := by have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
        simp [hd_eq0, hz, le_refl_f]
      · simp [h1, h0d, h2]
  · have h0nd : (0 : R) ≤ -d := neg_nonneg_of_nonpos hd0
    have hd_le_nd : d ≤ -d := le_trans_f hd0 h0nd
    by_cases h2 : (0 : R) ≤ d
    · have hd_eq0 : d = 0 := le_antisymm_f hd0 h2
      have hz : -(0 : R) = 0 := by have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
      simp [hd_eq0, hz, le_refl_f]
    · simp [hd_le_nd, h2, h0nd]

private theorem pos_sub_neg_eq_self (d : R) : maxR 0 d - maxR 0 (-d) = d := by
  unfold maxR
  rcases le_total_f (0 : R) d with h0d | hd0
  · have hnd0 : -d ≤ 0 := by
      have h1 := neg_le_neg_f h0d
      have hz : -(0 : R) = 0 := by have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
      rw [hz] at h1; exact h1
    by_cases h2 : (0 : R) ≤ -d
    · have hnd_eq0 : -d = 0 := le_antisymm_f hnd0 h2
      have hz : -(0 : R) = 0 := by have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
      have hd_eq0 : d = 0 := by rw [← neg_neg_f d, hnd_eq0, hz]
      simp [hd_eq0, hz, le_refl_f]
    · simp [h0d, h2]
  · have h0nd : (0 : R) ≤ -d := neg_nonneg_of_nonpos hd0
    by_cases h2 : (0 : R) ≤ d
    · have hd_eq0 : d = 0 := le_antisymm_f hd0 h2
      have hz : -(0 : R) = 0 := by have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
      simp [hd_eq0, hz, le_refl_f]
    · simp [h2, h0nd]
      rw [sub_eq_add_neg, zero_add_f, neg_neg_f]

private theorem maxR_zero_mono {a b : R} (h : a ≤ b) : maxR 0 a ≤ maxR 0 b :=
  maxR_le (le_maxR_left 0 b) (le_trans_f h (le_maxR_right 0 b))

/-! ### Main Speculative Decoding Theorems (Theorems 49–53) -/

/-- Theorem 49 (Exact Leviathan Speculative Decoding Target Preservation):
    For any finite vocabulary `vocab` and any target/draft distributions `p, q`
    (`p ≥ 0, q ≥ 0, ∑ p = 1`), exact speculative decoding reproduces the target
    distribution identically on every token: `exactSpecProb vocab p q ω = p ω`. -/
theorem exact_speculative_preserves_target {Ω : Type} (vocab : List Ω) (p q : Ω → R)
    (hp_nn : ∀ ω ∈ vocab, (0 : R) ≤ p ω)
    (hq_nn : ∀ ω ∈ vocab, (0 : R) ≤ q ω)
    (hp_sum : listSum (vocab.map p) = 1) :
    ∀ ω ∈ vocab, exactSpecProb vocab p q ω = p ω := by
  have hsum_split : specAcceptTotal vocab p q + specResidualTotal vocab p q = 1 := by
    unfold specAcceptTotal specResidualTotal specResidualRaw
    rw [← listSum_map_add]
    have hmap : vocab.map (fun ω => q ω * exactAcceptProb p q ω + maxR 0 (p ω - q ω)) =
                vocab.map p := by
      apply List.map_congr_left
      intro x hx
      rw [mul_exactAcceptProb_eq_minR (hp_nn x hx) (hq_nn x hx), minR_add_maxR_sub]
    rw [hmap, hp_sum]
  have hz_eq : specResidualTotal vocab p q = 1 - specAcceptTotal vocab p q := by
    apply add_left_cancel_f (c := specAcceptTotal vocab p q)
    rw [hsum_split, add_comm_f (specAcceptTotal vocab p q), sub_add_cancel_f]
  intro ω hω
  unfold exactSpecProb
  by_cases hz0 : specResidualTotal vocab p q ≤ 0
  · simp [hz0]
    have hres_zero : specResidualRaw p q ω = 0 :=
      listSum_eq_zero_of_nonneg (f := specResidualRaw p q)
        (fun x _ => le_maxR_left 0 (p x - q x)) hz0 ω hω
    rw [mul_exactAcceptProb_eq_minR (hp_nn ω hω) (hq_nn ω hω)]
    have hadd := minR_add_maxR_sub (p ω) (q ω)
    unfold specResidualRaw at hres_zero
    rw [hres_zero, add_zero_f] at hadd
    exact hadd
  · simp [hz0]
    have hz_pos : (0 : R) < specResidualTotal vocab p q := by
      have hz_nn : (0 : R) ≤ specResidualTotal vocab p q :=
        listSum_nonneg (fun y hy => by
          rcases List.mem_map.mp hy with ⟨x, _, rfl⟩
          exact le_maxR_left 0 (p x - q x))
      exact ⟨hz_nn, fun heq => hz0 (by rw [← heq]; exact le_refl_f 0)⟩
    rw [← hz_eq, div_mul_cancel_f (specResidualRaw p q ω) hz_pos.2.symm]
    rw [mul_exactAcceptProb_eq_minR (hp_nn ω hω) (hq_nn ω hω)]
    exact minR_add_maxR_sub (p ω) (q ω)

/-- Theorem 50 (Exact Speculative Decoding Zero-Shift Invariance):
    For any real-valued verifier statistic `f : Ω → R` (regret, cross-entropy, tail indicator,
    PIT, or neural logit feature), exact speculative decoding has identically zero expectation
    shift: `E_{p_spec}[f] = E_p[f]`. -/
theorem exact_speculative_zero_stat_shift {Ω : Type} (vocab : List Ω) (p q f : Ω → R)
    (hp_nn : ∀ ω ∈ vocab, (0 : R) ≤ p ω)
    (hq_nn : ∀ ω ∈ vocab, (0 : R) ≤ q ω)
    (hp_sum : listSum (vocab.map p) = 1) :
    discExp vocab (exactSpecProb vocab p q) f = discExp vocab p f := by
  unfold discExp
  have hmap : vocab.map (fun ω => exactSpecProb vocab p q ω * f ω) =
              vocab.map (fun ω => p ω * f ω) := by
    apply List.map_congr_left
    intro ω hω
    rw [exact_speculative_preserves_target vocab p q hp_nn hq_nn hp_sum ω hω]
  rw [hmap]

/-- Theorem 51 (Lossy Speculative Decoding Validity):
    Any relaxed acceptance schedule `β : Ω → R` with `0 ≤ β(ω) ≤ 1` and any valid fallback
    distribution `r` (`r ≥ 0, ∑ r = 1`) induces a valid probability distribution
    (`0 ≤ lossySpecProb` and `∑ lossySpecProb = 1`). -/
theorem lossy_speculative_is_valid_dist {Ω : Type} (vocab : List Ω) (q β r : Ω → R)
    (hq_nn : ∀ ω ∈ vocab, (0 : R) ≤ q ω)
    (hq_sum : listSum (vocab.map q) = 1)
    (hβ_nn : ∀ ω ∈ vocab, (0 : R) ≤ β ω)
    (hβ_le1 : ∀ ω ∈ vocab, β ω ≤ 1)
    (hr_nn : ∀ ω ∈ vocab, (0 : R) ≤ r ω)
    (hr_sum : listSum (vocab.map r) = 1) :
    (∀ ω ∈ vocab, (0 : R) ≤ lossySpecProb vocab q β r ω) ∧
    listSum (vocab.map (lossySpecProb vocab q β r)) = 1 := by
  have hα_le1 : listSum (vocab.map (fun x => q x * β x)) ≤ 1 := by
    rw [← hq_sum]
    apply listSum_map_le
    intro x hx
    have hm := mul_le_mul_of_nonneg_left_f (hβ_le1 x hx) (hq_nn x hx)
    rw [mul_one_f] at hm
    exact hm
  have h1mα_nn : (0 : R) ≤ 1 - listSum (vocab.map (fun x => q x * β x)) :=
    sub_nonneg_of_le hα_le1
  refine ⟨?_, ?_⟩
  · intro ω hω
    unfold lossySpecProb
    have h1 : (0 : R) ≤ q ω * β ω := mul_nonneg_f (hq_nn ω hω) (hβ_nn ω hω)
    have h2 : (0 : R) ≤ (1 - listSum (vocab.map (fun x => q x * β x))) * r ω :=
      mul_nonneg_f h1mα_nn (hr_nn ω hω)
    have hs := add_le_add_f h1 h2
    rw [add_zero_f] at hs
    exact hs
  · unfold lossySpecProb
    rw [listSum_map_add, listSum_map_mul_left, hr_sum, mul_one_f, add_comm_f, sub_add_cancel_f]

/-- Theorem 52 (Lossy Speculative Over-Draft Probability Inflation):
    Whenever a lossy speculative decoder relaxes acceptance on an over-drafted token so that
    `q(ω) * β(ω) > p(ω)`, the output probability is strictly inflated above `p(ω)` by at least
    the excess `q(ω) * β(ω) - p(ω) > 0`. -/
theorem lossy_speculative_overdraft_inflation {Ω : Type} (vocab : List Ω) (p q β r : Ω → R)
    (hq_nn : ∀ ω ∈ vocab, (0 : R) ≤ q ω)
    (hq_sum : listSum (vocab.map q) = 1)
    (hβ_le1 : ∀ ω ∈ vocab, β ω ≤ 1)
    (hr_nn : ∀ ω ∈ vocab, (0 : R) ≤ r ω)
    {ω : Ω} (hω : ω ∈ vocab)
    (hover : p ω < q ω * β ω) :
    (0 : R) < q ω * β ω - p ω ∧
    q ω * β ω - p ω ≤ lossySpecProb vocab q β r ω - p ω := by
  have hα_le1 : listSum (vocab.map (fun x => q x * β x)) ≤ 1 := by
    rw [← hq_sum]
    apply listSum_map_le
    intro x hx
    have hm := mul_le_mul_of_nonneg_left_f (hβ_le1 x hx) (hq_nn x hx)
    rw [mul_one_f] at hm
    exact hm
  have hfb_nn : (0 : R) ≤ (1 - listSum (vocab.map (fun x => q x * β x))) * r ω :=
    mul_nonneg_f (sub_nonneg_of_le hα_le1) (hr_nn ω hω)
  refine ⟨?_, ?_⟩
  · refine ⟨sub_nonneg_of_le hover.1, ?_⟩
    intro h0
    have heq : q ω * β ω = p ω := by
      have h1 := congrArg (fun x => x + p ω) h0.symm
      rw [sub_add_cancel_f, zero_add_f] at h1
      exact h1
    exact hover.2 heq.symm
  · unfold lossySpecProb
    have hge : q ω * β ω ≤ q ω * β ω + (1 - listSum (vocab.map (fun x => q x * β x))) * r ω := by
      have := add_le_add_left_f (q ω * β ω) hfb_nn
      rw [add_zero_f] at this; exact this
    exact add_le_add_right_f (-p ω) hge

/-- Theorem 53 (Lossy Speculative Decoding Exact L1 / Total-Variation Lower Bound):
    For any valid target distribution `p` (`∑ p = 1`) and any lossy speculative decoder `(q, β, r)`
    satisfying the validity hypotheses, the exact L1 distance (`= 2 * TV(p_lossy, p)`) satisfies
      `distL1 vocab (lossySpecProb vocab q β r) p ≥ (1 + 1) * overdraftExcess vocab p q β`.
    In particular, any strict over-draft acceptance (`q(ω)*β(ω) > p(ω)`) enforces a strictly
    positive Total Variation footprint. -/
theorem lossy_speculative_l1_lower_bound {Ω : Type} (vocab : List Ω) (p q β r : Ω → R)
    (hp_sum : listSum (vocab.map p) = 1)
    (hq_nn : ∀ ω ∈ vocab, (0 : R) ≤ q ω)
    (hq_sum : listSum (vocab.map q) = 1)
    (hβ_nn : ∀ ω ∈ vocab, (0 : R) ≤ β ω)
    (hβ_le1 : ∀ ω ∈ vocab, β ω ≤ 1)
    (hr_nn : ∀ ω ∈ vocab, (0 : R) ≤ r ω)
    (hr_sum : listSum (vocab.map r) = 1) :
    (1 + 1 : R) * overdraftExcess vocab p q β ≤
      distL1 vocab (lossySpecProb vocab q β r) p := by
  let u := lossySpecProb vocab q β r
  have hu_valid := lossy_speculative_is_valid_dist vocab q β r hq_nn hq_sum hβ_nn hβ_le1 hr_nn hr_sum
  have hu_sum : listSum (vocab.map u) = 1 := hu_valid.2
  have hdiff_zero : listSum (vocab.map (fun ω => u ω - p ω)) = 0 := by
    rw [listSum_map_sub, hu_sum, hp_sum, sub_self_f]
  have hpos_eq_neg :
      listSum (vocab.map (fun ω => maxR 0 (u ω - p ω))) =
      listSum (vocab.map (fun ω => maxR 0 (-(u ω - p ω)))) := by
    have hsub : listSum (vocab.map (fun ω => maxR 0 (u ω - p ω))) -
                listSum (vocab.map (fun ω => maxR 0 (-(u ω - p ω)))) = 0 := by
      rw [← listSum_map_sub]
      have hmap : vocab.map (fun ω => maxR 0 (u ω - p ω) - maxR 0 (-(u ω - p ω))) =
                  vocab.map (fun ω => u ω - p ω) := by
        apply List.map_congr_left
        intro ω _
        exact pos_sub_neg_eq_self (u ω - p ω)
      rw [hmap, hdiff_zero]
    have h1 := congrArg (fun x => x + listSum (vocab.map (fun ω => maxR 0 (-(u ω - p ω))))) hsub
    rw [sub_add_cancel_f, zero_add_f] at h1
    exact h1
  have hl1_eq : distL1 vocab u p = (1 + 1 : R) * listSum (vocab.map (fun ω => maxR 0 (u ω - p ω))) := by
    unfold distL1
    have hmap : vocab.map (fun ω => absR (u ω - p ω)) =
                vocab.map (fun ω => maxR 0 (u ω - p ω) + maxR 0 (-(u ω - p ω))) := by
      apply List.map_congr_left
      intro ω _
      exact absR_eq_pos_add_neg (u ω - p ω)
    rw [hmap, listSum_map_add, ← hpos_eq_neg, right_distrib_f, one_mul_f]
  have hα_le1 : listSum (vocab.map (fun x => q x * β x)) ≤ 1 := by
    rw [← hq_sum]
    apply listSum_map_le
    intro x hx
    have hm := mul_le_mul_of_nonneg_left_f (hβ_le1 x hx) (hq_nn x hx)
    rw [mul_one_f] at hm
    exact hm
  have hmono : overdraftExcess vocab p q β ≤ listSum (vocab.map (fun ω => maxR 0 (u ω - p ω))) := by
    unfold overdraftExcess
    apply listSum_map_le
    intro ω hω
    apply maxR_zero_mono
    have hfb_nn : (0 : R) ≤ (1 - listSum (vocab.map (fun x => q x * β x))) * r ω :=
      mul_nonneg_f (sub_nonneg_of_le hα_le1) (hr_nn ω hω)
    have hge : q ω * β ω ≤ u ω := by
      show q ω * β ω ≤ q ω * β ω + (1 - listSum (vocab.map (fun x => q x * β x))) * r ω
      have := add_le_add_left_f (q ω * β ω) hfb_nn
      rw [add_zero_f] at this; exact this
    exact add_le_add_right_f (-p ω) hge
  have h2_nn : (0 : R) ≤ (1 + 1 : R) := by
    have := add_le_add_f (zero_le_one_f (R := R)) (zero_le_one_f (R := R))
    rw [add_zero_f] at this; exact this
  rw [hl1_eq]
  exact mul_le_mul_of_nonneg_left_f hmono h2_nn

end SpeculativeDecodingProofs

end LLMVerifyProofs
