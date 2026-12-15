/-
  LLMVerifyProofs.EProcess
  ------------------------
  Machine-checked proofs of the core sequential testing & martingale invariants
  in `llmverify/stats.py`:
    1. `betting_factor_nonneg`          — Betting factor `1 + λ(x - τ) ≥ 0` whenever `0 ≤ λ ≤ 1/τ`, `x ≥ 0`.
    2. `betting_evalue_fair`            — `E[1 + λ(X - τ)] ≤ 1` under the null `E[X] ≤ τ`.
    3. `changepoint_prior_telescoping`  — Exact telescoping sum `∑_{k=1}^t 1/(k(k+1)) = t/(t+1)` (`ChangepointEProcess`).
    4. `changepoint_supermartingale_step` — Exact `M_t = 1/(t+1) + e_t·(S_{t-1} + 1/(t(t+1)))` supermartingale step.
    5. `vovk_wang_mixture_fair`         — Convex mixtures of e-values (`MultiPower` 1/2, `TriPower` 1/3, `SixWay` 1/6, `conformal_only` 1/4) preserve fairness `E[W] ≤ 1`.
    6. `discrete_ville_inequality`      — Exact finite-horizon **Ville's Inequality**: for any nonnegative supermartingale with `W_0 = 1` and `α > 0`, `P(∃ t ≤ T, W_t ≥ 1/α) ≤ α`.
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

section EProcessProofs

variable {R : Type} [OrderedField R]

/-- Betting factor `e(λ, τ, x) = 1 + λ * (x - τ)` used in `EProcess` and `ChangepointEProcess`. -/
def bettingFactor (lam tau x : R) : R :=
  1 + lam * (x - tau)

/-- Theorem 1: Nonnegativity of the betting factor whenever `0 < τ`, `0 ≤ λ ≤ 1/τ`, and `0 ≤ x`. -/
theorem betting_factor_nonneg {lam tau x : R}
    (htau : (0 : R) < tau) (hlam0 : 0 ≤ lam) (hlam_hi : lam ≤ 1 / tau) (hx : 0 ≤ x) :
    (0 : R) ≤ bettingFactor lam tau x := by
  unfold bettingFactor
  have h1 : lam * tau ≤ 1 := by
    have hm := mul_le_mul_of_nonneg_right_f hlam_hi htau.1
    rw [div_mul_cancel_f 1 htau.2.symm] at hm
    exact hm
  have h2 : (0 : R) ≤ 1 - lam * tau := sub_nonneg_of_le h1
  have h3 : (0 : R) ≤ lam * x := mul_nonneg_f hlam0 hx
  have hsum : (0 : R) ≤ (1 - lam * tau) + lam * x := by
    have := add_le_add_f h2 h3
    rw [add_zero_f] at this; exact this
  have hrew : (1 - lam * tau) + lam * x = 1 + lam * (x - tau) := by
    rw [left_distrib_sub, sub_eq_add_neg, sub_eq_add_neg, add_assoc_f, add_comm_f (-(lam * tau)) (lam * x), ← add_assoc_f]
  rw [← hrew]
  exact hsum

/-- Discrete expectation over a finite probability space `(outcomes, p)`. -/
def discExp {Ω : Type} (outcomes : List Ω) (p : Ω → R) (f : Ω → R) : R :=
  listSum (outcomes.map (fun ω => p ω * f ω))

/-- Theorem 2: Under the null `E[X] ≤ τ`, the betting factor is a valid e-value (`E[e(λ, X)] ≤ 1`) for every `λ ≥ 0`. -/
theorem betting_evalue_fair {Ω : Type} (outcomes : List Ω) (p X : Ω → R) (lam tau : R)
    (hsum1 : listSum (outcomes.map p) = 1)
    (hlam0 : 0 ≤ lam)
    (hnull : discExp outcomes p X ≤ tau) :
    discExp outcomes p (fun ω => bettingFactor lam tau (X ω)) ≤ 1 := by
  unfold discExp bettingFactor
  have hstep : listSum (outcomes.map (fun ω => p ω * (1 + lam * (X ω - tau)))) =
               listSum (outcomes.map p) + lam * (discExp outcomes p X - tau * listSum (outcomes.map p)) := by
    have h_eq : ∀ ω, p ω * (1 + lam * (X ω - tau)) = p ω + (lam * (p ω * X ω) + (-(lam * tau)) * p ω) := by
      intro ω
      have h1 : p ω * (lam * X ω) = lam * (p ω * X ω) := by
        rw [← mul_assoc_f, mul_comm_f (p ω) lam, mul_assoc_f]
      have h2 : p ω * (lam * tau) = (lam * tau) * p ω := mul_comm_f _ _
      rw [left_distrib_f, mul_one_f, left_distrib_sub, left_distrib_sub, h1, h2, sub_eq_add_neg, ← neg_mul_f]
    have hmap : outcomes.map (fun ω => p ω * (1 + lam * (X ω - tau))) =
                outcomes.map (fun ω => p ω + (lam * (p ω * X ω) + (-(lam * tau)) * p ω)) := by
      apply List.map_congr_left
      intro ω _; exact h_eq ω
    rw [hmap, listSum_map_add, listSum_map_add, listSum_map_mul_left, listSum_map_mul_left]
    unfold discExp
    rw [left_distrib_sub, sub_eq_add_neg, neg_mul_f, mul_assoc_f]
  rw [hstep, hsum1, mul_one_f]
  have hle : discExp outcomes p X - tau ≤ 0 := by
    have := add_le_add_right_f (-tau) hnull
    rw [add_right_neg_f] at this; exact this
  have hml : lam * (discExp outcomes p X - tau) ≤ 0 := by
    have := mul_le_mul_of_nonneg_left_f hle hlam0
    rw [mul_zero_f] at this; exact this
  have hfin := add_le_add_left_f (1 : R) hml
  rw [add_zero_f] at hfin
  exact hfin

/-- Theorem 2B (Combined Valid Betting E-Value):
    Combines `betting_factor_nonneg` and `betting_evalue_fair`: for `0 < τ`, `0 ≤ λ ≤ 1/τ`,
    nonnegative `X ≥ 0` with `E[X] ≤ τ`, the betting factor is BOTH pointwise nonnegative AND fair (`E[e] ≤ 1`). -/
theorem betting_evalue_valid {Ω : Type} (outcomes : List Ω) (p X : Ω → R) (lam tau : R)
    (hsum1 : listSum (outcomes.map p) = 1)
    (htau : (0 : R) < tau) (hlam0 : 0 ≤ lam) (hlam_hi : lam ≤ 1 / tau)
    (hX_nn : ∀ ω ∈ outcomes, 0 ≤ X ω)
    (hnull : discExp outcomes p X ≤ tau) :
    (∀ ω ∈ outcomes, 0 ≤ bettingFactor lam tau (X ω)) ∧
    discExp outcomes p (fun ω => bettingFactor lam tau (X ω)) ≤ 1 :=
  ⟨fun ω hω => betting_factor_nonneg htau hlam0 hlam_hi (hX_nn ω hω),
   betting_evalue_fair outcomes p X lam tau hsum1 hlam0 hnull⟩

/-- `ChangepointEProcess` heavy-tailed start-time prior weight `w(k) = 1 / ((k+1)*(k+2))` for 0-indexed `k` (1-indexed step `k+1`). -/
def changepointWeight (k : Nat) : R :=
  1 / (ofNatR (k + 1) * ofNatR (k + 2))

/-- Computable single-branch `ChangepointEProcess` recursion over any `[OrderedField R]`,
    directly executed at `Q` by `llmverify_oracle` (`OracleMain.lean`). -/
def changepointBranchAcc (lam tau : R) : Nat → R → List R → R
  | k, S, [] => 1 / ofNatR (k + 1) + S
  | k, S, x :: rest =>
    let w := changepointWeight (R := R) k
    let f := bettingFactor lam tau x
    changepointBranchAcc lam tau (k + 1) (f * (S + w)) rest

def changepointBranchWealth (lam tau : R) (xs : List R) : R :=
  changepointBranchAcc lam tau 0 0 xs

/-- Exact mixture over a finite grid of betting fractions `lams` (matches `ChangepointEProcess` for any `n_grid`). -/
def changepointGridWealth (lams : List R) (tau : R) (xs : List R) : R :=
  listSum (lams.map (fun lam => changepointBranchWealth lam tau xs)) / ofNatR lams.length

/-- Exact partial-fraction identity: `1 / (a * (a + 1)) = 1/a - 1/(a+1)`. -/
theorem inv_mul_succ_eq_sub {a : R} (ha : a ≠ 0) (ha1 : a + 1 ≠ 0) :
    1 / (a * (a + 1)) = 1 / a - 1 / (a + 1) := by
  have hmul : (1 / a - 1 / (a + 1)) * (a * (a + 1)) = 1 := by
    rw [right_distrib_sub]
    have h1 : (1 / a) * (a * (a + 1)) = a + 1 := by
      rw [← mul_assoc_f, div_mul_cancel_f 1 ha, one_mul_f]
    have h2 : (1 / (a + 1)) * (a * (a + 1)) = a := by
      rw [mul_comm_f a (a + 1), ← mul_assoc_f, div_mul_cancel_f 1 ha1, one_mul_f]
    rw [h1, h2, add_comm_f a 1, add_sub_cancel_f]
  have hnz : a * (a + 1) ≠ 0 := mul_ne_zero_f ha ha1
  have h2 := congrArg (fun x => x * OrderedField.inv (a * (a + 1))) hmul
  show 1 * OrderedField.inv (a * (a + 1)) = 1 / a - 1 / (a + 1)
  rw [mul_assoc_f, mul_inv_cancel_f hnz, mul_one_f] at h2
  exact h2.symm

/-- Theorem 3: Exact telescoping sum of `ChangepointEProcess` prior weights:
    `∑_{k=0}^{t-1} 1 / ((k+1)(k+2)) = t / (t + 1)` and remaining unactivated mass `= 1 / (t + 1)`. -/
theorem changepoint_prior_telescoping (t : Nat) :
    finSum (changepointWeight (R := R)) t = 1 - 1 / ofNatR (t + 1) := by
  induction t with
  | zero =>
    simp only [finSum_zero, Nat.zero_add, ofNatR_one, div_one_f, sub_self_f]
  | succ t ih =>
    rw [finSum_succ, ih]
    unfold changepointWeight
    have ha : ofNatR (R := R) (t + 1) ≠ 0 := (ofNatR_pos (Nat.succ_pos t)).2.symm
    have ha1 : ofNatR (R := R) (t + 1) + 1 ≠ 0 := by
      have : ofNatR (R := R) (t + 1) + 1 = ofNatR (t + 2) := rfl
      rw [this]; exact (ofNatR_pos (Nat.succ_pos (t + 1))).2.symm
    have hpf : 1 / (ofNatR (R := R) (t + 1) * ofNatR (t + 2)) =
               1 / ofNatR (t + 1) - 1 / ofNatR (t + 2) :=
      inv_mul_succ_eq_sub ha ha1
    rw [hpf]
    rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, add_assoc_f, ← add_assoc_f (-(1 / ofNatR (t + 1))),
        add_left_neg_f, zero_add_f]

/-- Exact equivalent form `finSum changepointWeight t + 1/(t+1) = 1`, matching `rem = 1/(k+1)` in `stats.py:402`. -/
theorem changepoint_prior_plus_rem (t : Nat) :
    finSum (changepointWeight (R := R)) t + 1 / ofNatR (t + 1) = 1 := by
  rw [changepoint_prior_telescoping, sub_add_cancel_f]

/-- Theorem 4: Exact single-step supermartingale inequality for `ChangepointEProcess` (`stats.py:357-358`):
    Given activated wealth `S_{t-1} ≥ 0`, unactivated mass `1/(t+1)`, and step e-value `e_t` with `E[e_t] ≤ 1`,
    the updated wealth `M_t(ω) = 1/(t+2) + e_t(ω) * (S_{t-1} + 1/((t+1)(t+2)))` satisfies
    `E[M_t] ≤ 1/(t+1) + S_{t-1} = M_{t-1}`! -/
theorem changepoint_supermartingale_step {Ω : Type} (outcomes : List Ω) (p e : Ω → R)
    (t : Nat) (S_prev : R)
    (hsum1 : listSum (outcomes.map p) = 1)
    (hS : 0 ≤ S_prev)
    (he_fair : discExp outcomes p e ≤ 1) :
    discExp outcomes p (fun ω =>
      1 / ofNatR (t + 2) + e ω * (S_prev + changepointWeight t))
    ≤ 1 / ofNatR (t + 1) + S_prev := by
  have hw_pos : (0 : R) ≤ changepointWeight t := by
    unfold changepointWeight
    exact div_nonneg_f zero_le_one_f (mul_pos_f (ofNatR_pos (Nat.succ_pos t)) (ofNatR_pos (Nat.succ_pos (t + 1))))
  have hSw : (0 : R) ≤ S_prev + changepointWeight t := by
    have := add_le_add_f hS hw_pos; rw [add_zero_f] at this; exact this
  -- Expand expectation by linearity
  have hexp : discExp outcomes p (fun ω => 1 / ofNatR (t + 2) + e ω * (S_prev + changepointWeight t)) =
              1 / ofNatR (t + 2) + discExp outcomes p e * (S_prev + changepointWeight t) := by
    unfold discExp
    have h_eq : ∀ ω, p ω * (1 / ofNatR (t + 2) + e ω * (S_prev + changepointWeight t)) =
                     (1 / ofNatR (t + 2)) * p ω + (p ω * e ω) * (S_prev + changepointWeight t) := by
      intro ω; rw [left_distrib_f, mul_comm_f (p ω) (1 / ofNatR (t + 2)), ← mul_assoc_f]
    have hmap : outcomes.map (fun ω => p ω * (1 / ofNatR (t + 2) + e ω * (S_prev + changepointWeight t))) =
                outcomes.map (fun ω => (1 / ofNatR (t + 2)) * p ω + (p ω * e ω) * (S_prev + changepointWeight t)) := by
      apply List.map_congr_left
      intro ω _; exact h_eq ω
    rw [hmap, listSum_map_add, listSum_map_mul_left, listSum_map_mul_right, hsum1, mul_one_f]
  rw [hexp]
  have hle1 : discExp outcomes p e * (S_prev + changepointWeight t) ≤ S_prev + changepointWeight t := by
    have := mul_le_mul_of_nonneg_right_f he_fair hSw
    rw [one_mul_f] at this; exact this
  have hle2 := add_le_add_left_f (1 / ofNatR (R := R) (t + 2)) hle1
  -- Telescoping identity: 1/(t+2) + 1/((t+1)(t+2)) = 1/(t+1)
  have ha : ofNatR (R := R) (t + 1) ≠ 0 := (ofNatR_pos (Nat.succ_pos t)).2.symm
  have ha1 : ofNatR (R := R) (t + 1) + 1 ≠ 0 := by
    have : ofNatR (R := R) (t + 1) + 1 = ofNatR (t + 2) := rfl
    rw [this]; exact (ofNatR_pos (Nat.succ_pos (t + 1))).2.symm
  have hpf : changepointWeight (R := R) t = 1 / ofNatR (t + 1) - 1 / ofNatR (t + 2) :=
    inv_mul_succ_eq_sub ha ha1
  have htel : 1 / ofNatR (R := R) (t + 2) + (S_prev + changepointWeight t) = 1 / ofNatR (t + 1) + S_prev := by
    rw [hpf, add_comm_f S_prev, ← add_assoc_f, add_comm_f (1 / ofNatR (t + 2)), sub_add_cancel_f]
  rw [htel] at hle2
  exact hle2

/-- Theorem 5: Vovk-Wang convex mixture of e-values (`combine_evalues`, `MultiPower` 1/2, `TriPower` 1/3,
    `SixWay` 1/6, `conformal_only` 1/4): any convex combination of valid e-values is a valid e-value (`E[W] ≤ 1`). -/
theorem vovk_wang_mixture_fair {Ω ι : Type} (outcomes : List Ω) (channels : List ι)
    (p : Ω → R) (w : ι → R) (E : ι → Ω → R)
    (hw_nonneg : ∀ j ∈ channels, (0 : R) ≤ w j)
    (hw_sum1 : listSum (channels.map w) = 1)
    (hE_fair : ∀ j ∈ channels, discExp outcomes p (E j) ≤ 1) :
    discExp outcomes p (fun ω => listSum (channels.map (fun j => w j * E j ω))) ≤ 1 := by
  -- Swap finite sums (Fubini over finite lists)
  have hfubini :
      discExp outcomes p (fun ω => listSum (channels.map (fun j => w j * E j ω))) =
      listSum (channels.map (fun j => w j * discExp outcomes p (E j))) := by
    clear hw_nonneg hw_sum1 hE_fair
    induction channels with
    | nil =>
      unfold discExp
      simp only [List.map_nil, listSum_nil, mul_zero_f]
      rw [listSum_map_const, mul_zero_f]
    | cons c cs ih =>
      simp only [List.map_cons, listSum_cons]
      have h_eq : ∀ ω, p ω * (w c * E c ω + listSum (cs.map (fun j => w j * E j ω))) =
                       w c * (p ω * E c ω) + p ω * listSum (cs.map (fun j => w j * E j ω)) := by
        intro ω
        rw [left_distrib_f, ← mul_assoc_f, mul_comm_f (p ω) (w c), mul_assoc_f]
      unfold discExp at ih ⊢
      have hmap : outcomes.map (fun ω => p ω * (w c * E c ω + listSum (cs.map (fun j => w j * E j ω)))) =
                  outcomes.map (fun ω => w c * (p ω * E c ω) + p ω * listSum (cs.map (fun j => w j * E j ω))) := by
        apply List.map_congr_left
        intro ω _; exact h_eq ω
      rw [hmap, listSum_map_add, listSum_map_mul_left, ih]
  rw [hfubini]
  have hle : listSum (channels.map (fun j => w j * discExp outcomes p (E j))) ≤
             listSum (channels.map w) := by
    apply listSum_map_le
    intro j hj
    have h1 := mul_le_mul_of_nonneg_left_f (hE_fair j hj) (hw_nonneg j hj)
    rw [mul_one_f] at h1
    exact h1
  rw [hw_sum1] at hle
  exact hle

/-- Running maximum `history_max` of a wealth process `W : Nat → Ω → R` over steps `0..T`. -/
def runningMax {Ω : Type} (W : Nat → Ω → R) : Nat → Ω → R
  | 0, ω => W 0 ω
  | t + 1, ω => maxR (runningMax W t ω) (W (t + 1) ω)

theorem le_runningMax_of_le {Ω : Type} (W : Nat → Ω → R) {t T : Nat} (ht : t ≤ T) (ω : Ω) :
    W t ω ≤ runningMax W T ω := by
  induction T with
  | zero =>
    have : t = 0 := Nat.le_zero.mp ht
    rw [this]; exact le_refl_f _
  | succ T ih =>
    rcases Nat.eq_or_lt_of_le ht with rfl | hlt
    · exact le_maxR_right _ _
    · exact le_trans_f (ih (Nat.lt_succ_iff.mp hlt)) (le_maxR_left _ _)

/-- First hitting time `τ(ω) ≤ T` of threshold `c` (or `T` if never crossed), as an optional stopping time. -/
noncomputable def stoppedWealth {Ω : Type} (W : Nat → Ω → R) (c : R) : Nat → Ω → R
  | 0, ω => W 0 ω
  | t + 1, ω =>
    if Classical.propDecidable (c ≤ runningMax W t ω) |>.decide
    then stoppedWealth W c t ω
    else W (t + 1) ω

/-- Stopped wealth stays nonnegative whenever `W` is nonnegative. -/
theorem stoppedWealth_nonneg {Ω : Type} (W : Nat → Ω → R) (c : R) (T : Nat) (ω : Ω)
    (hnn : ∀ t, 0 ≤ W t ω) : 0 ≤ stoppedWealth W c T ω := by
  induction T with
  | zero => exact hnn 0
  | succ t ih =>
    unfold stoppedWealth
    by_cases h : c ≤ runningMax W t ω
    · simp [h, ih]
    · simp [h, hnn (t + 1)]

/-- Key stopping property: if `runningMax W T ω ≥ c`, then the stopped wealth `stoppedWealth W c T ω ≥ c`! -/
theorem stoppedWealth_ge_of_crossed {Ω : Type} (W : Nat → Ω → R) (c : R) (T : Nat) (ω : Ω)
    (hcross : c ≤ runningMax W T ω) : c ≤ stoppedWealth W c T ω := by
  induction T with
  | zero => exact hcross
  | succ t ih =>
    unfold stoppedWealth
    by_cases h : c ≤ runningMax W t ω
    · simp [h, ih h]
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]
      -- Since `runningMax W (t+1) ω = maxR (runningMax W t ω) (W (t+1) ω) ≥ c` and `¬(c ≤ runningMax W t ω)`,
      -- we must have `c ≤ W (t+1) ω`!
      unfold runningMax at hcross
      rcases le_total_f c (W (t + 1) ω) with hgood | hbad
      · exact hgood
      · have hlt_prev : runningMax W t ω ≤ c := by
          rcases le_total_f (runningMax W t ω) c with h1 | h2
          · exact h1
          · exact False.elim (h h2)
        have hmax_le : maxR (runningMax W t ω) (W (t + 1) ω) ≤ c := maxR_le hlt_prev hbad
        have heq : maxR (runningMax W t ω) (W (t + 1) ω) = c := le_antisymm_f hmax_le hcross
        -- Check which branch attained maxR
        unfold maxR at heq
        by_cases hm : runningMax W t ω ≤ W (t + 1) ω
        · simp only [hm, ↓reduceIte] at heq; rw [heq]; exact le_refl_f c
        · simp only [hm, ↓reduceIte] at heq; exact False.elim (h (by rw [heq]; exact le_refl_f c))

/-- Indicator of crossing `runningMax W T ω ≥ c` in `R` (`1` if crossed, `0` otherwise). -/
def crossIndicator {Ω : Type} (W : Nat → Ω → R) (c : R) (T : Nat) (ω : Ω) : R :=
  if c ≤ runningMax W T ω then 1 else 0

/-- Theorem 6 (Finite-Horizon **Ville's Inequality** given stopped-process supermartingale premise):
    Let `W : Nat → Ω → R` be a nonnegative discrete-time process starting at `W_0 ≡ 1`.
    Taking the stopped-process expectation monotonicity `E[stoppedWealth W (1/α) (t+1)] ≤ E[stoppedWealth W (1/α) t]`
    for every `t < T` as explicit premise `hsuper` (the Optional Stopping step), this theorem proves
    that for ANY significance level `α > 0` and ANY finite horizon `T`:
      `P(∃ t ≤ T, W_t ≥ 1/α) = E[1_{runningMax W T ≥ 1/α}] ≤ α`! -/
theorem discrete_ville_inequality {Ω : Type} (outcomes : List Ω) (p : Ω → R)
    (W : Nat → Ω → R) (alpha : R) (T : Nat)
    (hp_nonneg : ∀ ω ∈ outcomes, 0 ≤ p ω)
    (hsum1 : listSum (outcomes.map p) = 1)
    (halpha : (0 : R) < alpha)
    (hW0 : ∀ ω ∈ outcomes, W 0 ω = 1)
    (hW_nn : ∀ t, ∀ ω ∈ outcomes, 0 ≤ W t ω)
    (hsuper : ∀ t, t < T →
      discExp outcomes p (stoppedWealth W (1 / alpha) (t + 1)) ≤
      discExp outcomes p (stoppedWealth W (1 / alpha) t)) :
    discExp outcomes p (crossIndicator W (1 / alpha) T) ≤ alpha := by
  let c : R := 1 / alpha
  -- Step 1: Optional stopping induction gives `E[stoppedWealth W c T] ≤ E[W_0] = 1`
  have hE_stop_le_1 : discExp outcomes p (stoppedWealth W c T) ≤ 1 := by
    have h_ind : ∀ k, k ≤ T → discExp outcomes p (stoppedWealth W c k) ≤ discExp outcomes p (stoppedWealth W c 0) := by
      intro k hk
      induction k with
      | zero => exact le_refl_f _
      | succ k ih =>
        exact le_trans_f (hsuper k (Nat.lt_of_lt_of_le (Nat.lt_succ_self k) hk)) (ih (Nat.le_of_succ_le hk))
    have h0 : discExp outcomes p (stoppedWealth W c 0) = 1 := by
      unfold discExp stoppedWealth
      have hmap : outcomes.map (fun ω => p ω * W 0 ω) = outcomes.map p := by
        apply List.map_congr_left
        intro ω hω; rw [hW0 ω hω, mul_one_f]
      rw [hmap, hsum1]
    rw [← h0]
    exact h_ind T (Nat.le_refl T)
  -- Step 2: Pointwise Markov domination `c * 1_{runningMax ≥ c} ≤ stoppedWealth W c T`
  have hmarkov : c * discExp outcomes p (crossIndicator W c T) ≤ discExp outcomes p (stoppedWealth W c T) := by
    unfold discExp
    rw [← listSum_map_mul_left]
    apply listSum_map_le
    intro ω hω
    have hrew : c * (p ω * crossIndicator W c T ω) = p ω * (c * crossIndicator W c T ω) := by
      rw [← mul_assoc_f, mul_comm_f c (p ω), mul_assoc_f]
    rw [hrew]
    apply mul_le_mul_of_nonneg_left_f _ (hp_nonneg ω hω)
    unfold crossIndicator
    by_cases hcross : c ≤ runningMax W T ω
    · simp only [hcross, ↓reduceIte, mul_one_f]
      exact stoppedWealth_ge_of_crossed W c T ω hcross
    · simp only [hcross, ↓reduceIte, mul_zero_f]
      exact stoppedWealth_nonneg W c T ω (fun t => hW_nn t ω hω)
  -- Step 3: Multiply `c * P(cross) ≤ 1` by `alpha > 0` (`alpha * (1/alpha) = 1`)
  have h1 : c * discExp outcomes p (crossIndicator W c T) ≤ 1 := le_trans_f hmarkov hE_stop_le_1
  have h2 := mul_le_mul_of_nonneg_left_f h1 halpha.1
  rw [mul_one_f, ← mul_assoc_f, mul_comm_f alpha c] at h2
  have hca : c * alpha = 1 := div_mul_cancel_f 1 halpha.2.symm
  rw [hca, one_mul_f] at h2
  exact h2

end EProcessProofs

end LLMVerifyProofs
