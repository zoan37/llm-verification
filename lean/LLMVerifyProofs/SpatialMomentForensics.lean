/-
  SpatialMomentForensics.lean
  ---------------------------
  Lean 4 Module 25 (Theorems 115–117): Zero-Weight Spatial-Moment Regret Forensics
  (`M_0 = ∑ r_t`, `M_1 = ∑ t · r_t`, `M_2 = ∑ t² · r_t`) for separating 1-token surgical
  impulses from multi-token gaslighting and uniform chronic drift without neural weights.

    - Theorem 115 (`dirac_impulse_exact_com_and_zero_variance`):
      For a single-token Dirac impulse (`r = c > 0` at position `k`, `0` elsewhere),
      `M_0 = c`, `M_1 = k * c`, `M_2 = k * k * c`, so center-of-mass `M_1 / M_0 = k`
      and spatial variance numerator `M_0 * M_2 - M_1 * M_1 = 0` identically!
    - Theorem 116 (`spatial_variance_nonneg_cauchy_schwarz`):
      For ANY finite list of `(position, non-negative regret)` pairs `pts`, the spatial
      variance numerator `M_0 * M_2 - M_1 * M_1 ≥ 0` identically (exact algebraic
      Cauchy–Schwarz over any `OrderedField R`, zero square roots!).
    - Theorem 117 (`two_spike_strictly_positive_variance`):
      For ANY two distinct positions `t1 < t2` with strictly positive regrets `r1 > 0, r2 > 0`,
      `(r1 + r2) * (r1 * t1² + r2 * t2²) - (r1 * t1 + r2 * t2)² = r1 * r2 * (t2 - t1)² > 0` —
      proving a sharp algebraic separation between 1-token surgical impulses (`Var = 0`) and
      multi-token distributed tampering (`Var > 0`)!

  Zero external dependencies, zero `sorry`, zero custom axioms, zero `Classical.choice`!
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

/-- 0th spatial moment `M_0 = ∑ r_i` over `(position, regret)` pairs. -/
def moment0 {R : Type} [OrderedField R] : List (R × R) → R
  | [] => (0 : R)
  | (_, r) :: xs => r + moment0 xs

/-- 1st spatial moment ("regret torque") `M_1 = ∑ t_i * r_i`. -/
def moment1 {R : Type} [OrderedField R] : List (R × R) → R
  | [] => (0 : R)
  | (t, r) :: xs => t * r + moment1 xs

/-- 2nd spatial moment `M_2 = ∑ t_i * t_i * r_i`. -/
def moment2 {R : Type} [OrderedField R] : List (R × R) → R
  | [] => (0 : R)
  | (t, r) :: xs => t * t * r + moment2 xs

/-- Unnormalized spatial variance numerator `V = M_0 * M_2 - M_1 * M_1` (division-free!). -/
def spatialVarNum {R : Type} [OrderedField R] (pts : List (R × R)) : R :=
  moment0 pts * moment2 pts - moment1 pts * moment1 pts

/-- Single-step weighted squared distance `∑_j r_j * (t - t_j)²`. -/
def weightedSqDist {R : Type} [OrderedField R] (t : R) : List (R × R) → R
  | [] => (0 : R)
  | (tj, rj) :: xs => rj * ((t - tj) * (t - tj)) + weightedSqDist t xs

private theorem mul_pos_sm {R : Type} [OrderedField R] {a b : R}
    (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a * b := by
  have hle : (0 : R) ≤ a * b := OrderedField.mul_nonneg ha.1 hb.1
  refine ⟨hle, ?_⟩
  intro hz
  have ha_ne : a ≠ (0 : R) := fun h => ha.2 h.symm
  have hb_ne : b ≠ (0 : R) := fun h => hb.2 h.symm
  have hmul : OrderedField.inv a * (a * b) = OrderedField.inv a * (0 : R) :=
    congrArg (fun x => OrderedField.inv a * x) hz.symm
  rw [← mul_assoc_f, mul_comm_f (OrderedField.inv a) a] at hmul
  have hinv : a * OrderedField.inv a = (1 : R) := OrderedField.mul_inv_cancel a ha_ne
  rw [hinv, one_mul_f] at hmul
  have hz0 : OrderedField.inv a * (0 : R) = (0 : R) := by
    have h1 := left_distrib_f (OrderedField.inv a) (0 : R) (0 : R)
    rw [add_zero_f] at h1
    have h2 : OrderedField.inv a * (0 : R) + (0 : R) = OrderedField.inv a * (0 : R) + OrderedField.inv a * (0 : R) := by
      rw [add_zero_f]; exact h1
    exact (add_left_cancel_f h2).symm
  rw [hz0] at hmul
  exact hb_ne hmul

private theorem sub_pos_sm {R : Type} [OrderedField R] {a b : R} (h : a < b) : (0 : R) < b - a := by
  have hle : (0 : R) ≤ b - a := by
    have h1 : -a + a ≤ -a + b := OrderedField.add_le_add_left (-a) h.1
    rw [add_left_neg_f, add_comm_f (-a) b] at h1
    exact h1
  refine ⟨hle, ?_⟩
  intro hz
  have h2 : b - a + a = (0 : R) + a := congrArg (fun x => x + a) hz.symm
  rw [sub_eq_add_neg, add_assoc_f, add_left_neg_f, add_zero_f, zero_add_f] at h2
  exact h.2 h2.symm

private theorem sq_nonneg_sm {R : Type} [OrderedField R] (x : R) : (0 : R) ≤ x * x := by
  cases OrderedField.le_total (0 : R) x with
  | inl h => exact OrderedField.mul_nonneg h h
  | inr h =>
    have hneg : (0 : R) ≤ -x := by
      have h1 : -x + x ≤ -x + (0 : R) := OrderedField.add_le_add_left (-x) h
      rw [add_left_neg_f, add_zero_f] at h1
      exact h1
    have hmul : (0 : R) ≤ (-x) * (-x) := OrderedField.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := by
      rw [neg_mul_f, mul_neg_f, neg_neg_f]
    rw [heq] at hmul
    exact hmul

private theorem add_nonneg_sm {R : Type} [OrderedField R] {a b : R}
    (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a + b := by
  have h1 : a + (0 : R) ≤ a + b := OrderedField.add_le_add_left a hb
  rw [add_zero_f] at h1
  exact OrderedField.le_trans ha h1

private theorem weightedSqDist_nonneg {R : Type} [OrderedField R] (t : R) :
    ∀ (pts : List (R × R)), (∀ p ∈ pts, (0 : R) ≤ p.2) → (0 : R) ≤ weightedSqDist t pts
  | [], _ => OrderedField.le_refl (0 : R)
  | (tj, rj) :: xs, h => by
    unfold weightedSqDist
    have hr : (0 : R) ≤ rj := h (tj, rj) (by simp)
    have hterm : (0 : R) ≤ rj * ((t - tj) * (t - tj)) := OrderedField.mul_nonneg hr (sq_nonneg_sm (t - tj))
    have hrest : (0 : R) ≤ weightedSqDist t xs := weightedSqDist_nonneg t xs (fun p hp => h p (by simp [hp]))
    exact add_nonneg_sm hterm hrest

private theorem zero_mul_sm {R : Type} [OrderedField R] (a : R) : (0 : R) * a = (0 : R) := by
  have h1 := right_distrib_f (0 : R) (0 : R) a
  rw [add_zero_f] at h1
  have h2 : (0 : R) * a + (0 : R) = (0 : R) * a + (0 : R) * a := by rw [add_zero_f]; exact h1
  exact (add_left_cancel_f h2).symm

private theorem mul_zero_sm {R : Type} [OrderedField R] (a : R) : a * (0 : R) = (0 : R) := by
  rw [mul_comm_f]; exact zero_mul_sm a

/-- Algebraic identity: `weightedSqDist t xs = t*t*M_0(xs) - (t*M_1(xs) + t*M_1(xs)) + M_2(xs)`. -/
private theorem weightedSqDist_expand {R : Type} [OrderedField R] (t : R) :
    ∀ (xs : List (R × R)),
      weightedSqDist t xs =
        (t * t * moment0 xs + moment2 xs) - (t * moment1 xs + t * moment1 xs)
  | [] => by
    simp only [weightedSqDist, moment0, moment1, moment2, mul_zero_sm, add_zero_f, sub_self_f]
  | (tj, rj) :: xs => by
    simp only [weightedSqDist, moment0, moment1, moment2]
    rw [weightedSqDist_expand t xs]
    -- Expand `rj * ((t - tj) * (t - tj)) = (t*t*rj + tj*tj*rj) - (t*(tj*rj) + t*(tj*rj))`
    have hterm : rj * ((t - tj) * (t - tj)) =
        (t * t * rj + tj * tj * rj) - (t * (tj * rj) + t * (tj * rj)) := by
      have hsq : (t - tj) * (t - tj) = (t * t + tj * tj) - (t * tj + t * tj) := by
        rw [sub_eq_add_neg t tj, left_distrib_f, right_distrib_f, right_distrib_f,
            mul_neg_f, neg_mul_f, neg_mul_f, mul_neg_f, neg_neg_f, mul_comm_f tj t]
        rw [sub_eq_add_neg (t * t + tj * tj), neg_add_f]
        -- Reorder `(t*t + -(t*tj)) + (-(t*tj) + tj*tj)` vs `(t*t + tj*tj) + (-(t*tj) + -(t*tj))`
        rw [add_assoc_f (t * t), ← add_assoc_f (-(t * tj)) (-(t * tj)) (tj * tj),
            add_comm_f (-(t * tj) + -(t * tj)) (tj * tj), ← add_assoc_f (t * t) (tj * tj)]
      rw [hsq, sub_eq_add_neg, left_distrib_f, left_distrib_f, mul_neg_f, left_distrib_f,
          ← sub_eq_add_neg]
      have hc1 : rj * (t * t) = t * t * rj := mul_comm_f rj (t * t)
      have hc2 : rj * (tj * tj) = tj * tj * rj := mul_comm_f rj (tj * tj)
      have hc3 : rj * (t * tj) = t * (tj * rj) := by
        rw [mul_comm_f rj (t * tj), mul_assoc_f t tj rj]
      rw [hc1, hc2, hc3]
    rw [hterm]
    -- Combine `(A1 - B1) + (A2 - B2) = (A1 + A2) - (B1 + B2)`
    have hcomb : ∀ a1 b1 a2 b2 : R, (a1 - b1) + (a2 - b2) = (a1 + a2) - (b1 + b2) := by
      intro a1 b1 a2 b2
      rw [sub_eq_add_neg a1 b1, sub_eq_add_neg a2 b2, sub_eq_add_neg (a1 + a2), neg_add_f,
          add_assoc_f a1 (-b1), ← add_assoc_f (-b1) a2 (-b2), add_comm_f (-b1) a2,
          add_assoc_f a2 (-b1) (-b2), ← add_assoc_f a1 a2]
    rw [hcomb]
    -- Match A1 + A2 and B1 + B2
    have hA : (t * t * rj + tj * tj * rj) + (t * t * moment0 xs + moment2 xs) =
              t * t * (rj + moment0 xs) + (tj * tj * rj + moment2 xs) := by
      rw [left_distrib_f (t * t) rj (moment0 xs),
          add_assoc_f (t * t * rj), ← add_assoc_f (tj * tj * rj) (t * t * moment0 xs),
          add_comm_f (tj * tj * rj) (t * t * moment0 xs), add_assoc_f (t * t * moment0 xs),
          ← add_assoc_f (t * t * rj)]
    have hB : (t * (tj * rj) + t * (tj * rj)) + (t * moment1 xs + t * moment1 xs) =
              t * (tj * rj + moment1 xs) + t * (tj * rj + moment1 xs) := by
      have hswap : ∀ a b : R, (a + a) + (b + b) = (a + b) + (a + b) := by
        intro a b
        rw [add_assoc_f a a (b + b), ← add_assoc_f a b b, add_comm_f a b,
            add_assoc_f b a b, ← add_assoc_f a b (a + b), add_comm_f a b]
      rw [hswap (t * (tj * rj)) (t * moment1 xs), ← left_distrib_f t (tj * rj) (moment1 xs)]
    rw [hA, hB]

/-- Inductive identity: `spatialVarNum ((t, r) :: xs) = spatialVarNum xs + r * weightedSqDist t xs`. -/
private theorem spatialVarNum_cons {R : Type} [OrderedField R] (t r : R) (xs : List (R × R)) :
    spatialVarNum ((t, r) :: xs) = spatialVarNum xs + r * weightedSqDist t xs := by
  unfold spatialVarNum
  simp only [moment0, moment1, moment2]
  rw [weightedSqDist_expand t xs]
  generalize moment0 xs = m0
  generalize moment1 xs = m1
  generalize moment2 xs = m2
  -- LHS: `(r + m0) * (t*t*r + m2) - (t*r + m1) * (t*r + m1)`
  -- RHS: `(m0 * m2 - m1 * m1) + r * ((t*t*m0 + m2) - (t*m1 + t*m1))`
  have h1 : (r + m0) * (t * t * r + m2) =
      r * (t * t * r) + (r * m2 + (m0 * (t * t * r) + m0 * m2)) := by
    rw [right_distrib_f, left_distrib_f, left_distrib_f, add_assoc_f]
  have h2 : (t * r + m1) * (t * r + m1) =
      (t * r) * (t * r) + ((t * r) * m1 + (m1 * (t * r) + m1 * m1)) := by
    rw [right_distrib_f, left_distrib_f, left_distrib_f, add_assoc_f]
  have hrr : r * (t * t * r) = (t * r) * (t * r) := by
    rw [mul_comm_f r (t * t * r), mul_assoc_f (t * t) r r,
        mul_assoc_f t t (r * r), ← mul_assoc_f t r r, mul_comm_f t r,
        mul_assoc_f r t r, ← mul_assoc_f t r (t * r), mul_comm_f r t]
  have hmr : m0 * (t * t * r) = r * (t * t * m0) := by
    rw [mul_comm_f m0 (t * t * r), mul_assoc_f (t * t) r m0, mul_comm_f r m0,
        ← mul_assoc_f (t * t) m0 r, mul_comm_f (t * t * m0) r]
  have htm1 : (t * r) * m1 = r * (t * m1) := by
    rw [mul_comm_f t r, mul_assoc_f r t m1]
  have htm2 : m1 * (t * r) = r * (t * m1) := by
    rw [mul_comm_f m1 (t * r), htm1]
  rw [h1, h2, hrr, hmr, htm1, htm2]
  -- Cancel `(t*r)*(t*r)` from `(x + A) - (x + B) = A - B`
  have hcancel : ∀ x a b : R, (x + a) - (x + b) = a - b := by
    intro x a b
    rw [sub_eq_add_neg (x + a), neg_add_f, add_assoc_f x a,
        add_comm_f a (-x + -b), add_assoc_f (-x) (-b) a,
        ← add_assoc_f x (-x) (-b + a), add_right_neg_f, zero_add_f,
        add_comm_f (-b) a, ← sub_eq_add_neg]
  rw [hcancel]
  -- Now LHS is `(r*m2 + (r*(t*t*m0) + m0*m2)) - (r*(t*m1) + (r*(t*m1) + m1*m1))`
  -- RHS is `(m0*m2 - m1*m1) + r * ((t*t*m0 + m2) - (t*m1 + t*m1))`
  rw [sub_eq_add_neg (t * t * m0 + m2), left_distrib_f r, left_distrib_f r, mul_neg_f,
      left_distrib_f r, ← sub_eq_add_neg]
  have hcomb : ∀ a1 b1 a2 b2 : R, (a1 - b1) + (a2 - b2) = (a1 + a2) - (b1 + b2) := by
    intro a1 b1 a2 b2
    rw [sub_eq_add_neg a1 b1, sub_eq_add_neg a2 b2, sub_eq_add_neg (a1 + a2), neg_add_f,
        add_assoc_f a1 (-b1), ← add_assoc_f (-b1) a2 (-b2), add_comm_f (-b1) a2,
        add_assoc_f a2 (-b1) (-b2), ← add_assoc_f a1 a2]
  rw [hcomb]
  have hL1 : r * m2 + (r * (t * t * m0) + m0 * m2) = m0 * m2 + (r * (t * t * m0) + r * m2) := by
    rw [add_comm_f (r * (t * t * m0)) (m0 * m2), ← add_assoc_f (r * m2),
        add_comm_f (r * m2) (m0 * m2), add_assoc_f (m0 * m2), add_comm_f (r * m2)]
  have hL2 : r * (t * m1) + (r * (t * m1) + m1 * m1) = m1 * m1 + (r * (t * m1) + r * (t * m1)) := by
    rw [add_comm_f (r * (t * m1)) (m1 * m1), ← add_assoc_f (r * (t * m1)),
        add_comm_f (r * (t * m1)) (m1 * m1), add_assoc_f (m1 * m1)]
  rw [hL1, hL2]

/-- Theorem 115: Dirac Impulse Exact Localization & Zero Spatial Variance —
    A 1-token surgical spike of height `c > 0` at position `k` satisfies `M_0 = c`,
    `M_1 = k * c`, `M_2 = k² * c`, exact center-of-mass `M_1 * inv(M_0) = k`, and
    exact zero spatial variance `spatialVarNum [(k, c)] = 0`! -/
theorem dirac_impulse_exact_com_and_zero_variance
    {R : Type} [OrderedField R] (k c : R) (hc : (0 : R) < c) :
    moment0 [(k, c)] = c ∧
    moment1 [(k, c)] * OrderedField.inv (moment0 [(k, c)]) = k ∧
    spatialVarNum [(k, c)] = (0 : R) := by
  have hm0 : moment0 [(k, c)] = c := by simp [moment0, add_zero_f]
  have hm1 : moment1 [(k, c)] = k * c := by simp [moment1, add_zero_f]
  have hne : c ≠ (0 : R) := fun h => hc.2 h.symm
  refine ⟨hm0, ?_, ?_⟩
  · have hinv : c * OrderedField.inv c = (1 : R) := OrderedField.mul_inv_cancel c hne
    rw [hm0, hm1, mul_assoc_f, hinv, mul_one_f]
  · rw [spatialVarNum_cons, weightedSqDist, mul_zero_sm, add_zero_f]
    unfold spatialVarNum
    simp only [moment0, moment1, moment2, zero_mul_sm, sub_self_f]

/-- Theorem 116: Universal Non-Negativity of Spatial Regret Variance (Cauchy–Schwarz) —
    For ANY sequence of `(position, non-negative regret)` pairs, `M_0 * M_2 - M_1² ≥ 0`. -/
theorem spatial_variance_nonneg_cauchy_schwarz {R : Type} [OrderedField R] :
    ∀ (pts : List (R × R)), (∀ p ∈ pts, (0 : R) ≤ p.2) → (0 : R) ≤ spatialVarNum pts
  | [], _ => by
    unfold spatialVarNum
    simp only [moment0, moment1, moment2, zero_mul_sm, sub_self_f]
    exact OrderedField.le_refl (0 : R)
  | (t, r) :: xs, h => by
    rw [spatialVarNum_cons]
    have hr : (0 : R) ≤ r := h (t, r) (by simp)
    have hxs : (0 : R) ≤ spatialVarNum xs :=
      spatial_variance_nonneg_cauchy_schwarz xs (fun p hp => h p (by simp [hp]))
    have hdist : (0 : R) ≤ weightedSqDist t xs :=
      weightedSqDist_nonneg t xs (fun p hp => h p (by simp [hp]))
    exact add_nonneg_sm hxs (OrderedField.mul_nonneg hr hdist)

/-- Theorem 117: Two-Spike Strictly Positive Variance Dichotomy —
    Any two distinct tampered token positions `t1 < t2` with positive regrets `r1 > 0, r2 > 0`
    produce exact `spatialVarNum [(t1, r1), (t2, r2)] = r1 * r2 * (t2 - t1)² > 0`, strictly
    separating multi-token distributed tampering (`Var > 0`) from 1-token surgical spikes (`Var = 0`)! -/
theorem two_spike_strictly_positive_variance
    {R : Type} [OrderedField R] (t1 t2 r1 r2 : R)
    (ht : t1 < t2) (hr1 : (0 : R) < r1) (hr2 : (0 : R) < r2) :
    spatialVarNum [(t1, r1), (t2, r2)] = r1 * (r2 * ((t2 - t1) * (t2 - t1))) ∧
    (0 : R) < spatialVarNum [(t1, r1), (t2, r2)] := by
  have hsq_eq : (t1 - t2) * (t1 - t2) = (t2 - t1) * (t2 - t1) := by
    have hneg : t1 - t2 = -(t2 - t1) := by
      rw [sub_eq_add_neg t1 t2, sub_eq_add_neg t2 t1, neg_add_f, neg_neg_f, add_comm_f]
    rw [hneg, neg_mul_f, mul_neg_f, neg_neg_f]
  have heq : spatialVarNum [(t1, r1), (t2, r2)] = r1 * (r2 * ((t2 - t1) * (t2 - t1))) := by
    rw [spatialVarNum_cons, spatialVarNum_cons]
    unfold spatialVarNum
    simp only [moment0, moment1, moment2, weightedSqDist, mul_zero_sm, sub_self_f, add_zero_f, zero_add_f]
    rw [hsq_eq]
  refine ⟨heq, ?_⟩
  rw [heq]
  have hd : (0 : R) < t2 - t1 := sub_pos_sm ht
  exact mul_pos_sm hr1 (mul_pos_sm hr2 (mul_pos_sm hd hd))

end LLMVerifyProofs
