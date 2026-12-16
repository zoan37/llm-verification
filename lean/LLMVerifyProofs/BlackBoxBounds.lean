/-
  LLMVerifyProofs.BlackBoxBounds
  ------------------------------
  Machine-checked proofs for black-box regret verification, intermittent fleet swaps,
  two-tier (BlackBox1D + Cooperative Axial2D) Vovk–Wang fusion, and anytime-valid
  confidence-sequence inversion (`Suite 130–132`, zero external dependencies, zero `sorry`):
    1. `bounded_regret_betting_bounds`      — For `0 ≤ x ≤ B`, `0 < τ`, `0 ≤ λ ≤ 1/τ`,
                                              `0 ≤ bettingFactor lam tau x ≤ 1 + lam * (B - tau)`.
    2. `intermittent_fleet_mix_drift`       — Under an intermittent fleet routing fraction `q ∈ [0,1]`
                                              to degraded nodes (`μ₁ > τ ≥ μ₀`), the mixture betting
                                              factor satisfies `1 + λ * (((1-q)*μ₀ + q*μ₁) - τ) > 1`
                                              whenever `λ > 0` and `(1 - q) * μ₀ + q * μ₁ > τ`.
    3. `two_tier_fusion_fair_and_dominates` — Convex two-tier fusion `W = (1-γ)*W_bb + γ*W_coop`
                                              preserves `E[W] ≤ 1` AND pointwise dominates both
                                              `(1-γ)*W_bb` and `γ*W_coop` (uniting black-box
                                              sampler catch with cooperative top-K catch!).
    4. `blackbox_zero_gate_exact`           — Two-argument `BlackBox1D` zero-diff gate
                                              `g(r, f) = zeroDiffGate eps (r + c*f)` vanishes on
                                              bit-exact spans (`r = 0, f = 0`), lies in `[0, 1]`,
                                              and is monotone in both `r` and `f`.
    5. `anytime_cs_simultaneous_coverage`   — Confidence-sequence inversion from `discrete_ville_inequality`:
                                              for any family `W_t(μ)` valid at `μ*`, the probability
                                              that `μ*` EVER leaves `{μ | W_t(μ) < 1/α}` up to
                                              horizon `T` is `≤ α`.
    6. `empirical_bernstein_cubic_identity` — Exact algebraic identity `(1 + u) * (1 - u + u*u) = 1 + u*u*u`
                                              and rational lower bound `1 / (1 - u + u*u) ≤ 1 + u` for `u ≥ 0`
                                              (algebraic core of Empirical-Bernstein betting bounds).
-/

import LLMVerifyProofs.OrderedField
import LLMVerifyProofs.EProcess
import LLMVerifyProofs.ExactReceipt

namespace LLMVerifyProofs

section BlackBoxBoundsProofs

variable {R : Type} [OrderedField R]

/-- Theorem 37 (Bounded Regret Betting Wealth Bounds):
    For any bounded regret `0 ≤ x ≤ B`, null cap `0 < τ`, and admissible bet `0 ≤ λ ≤ 1/τ`:
      `0 ≤ bettingFactor lam tau x ≤ 1 + lam * (B - tau)`. -/
theorem bounded_regret_betting_bounds {lam tau x B : R}
    (htau : (0 : R) < tau) (hlam0 : 0 ≤ lam) (hlam_hi : lam ≤ 1 / tau)
    (hx0 : 0 ≤ x) (hxB : x ≤ B) :
    (0 : R) ≤ bettingFactor lam tau x ∧
    bettingFactor lam tau x ≤ 1 + lam * (B - tau) := by
  refine ⟨betting_factor_nonneg htau hlam0 hlam_hi hx0, ?_⟩
  unfold bettingFactor
  have hsub : x - tau ≤ B - tau := add_le_add_right_f (-tau) hxB
  have hmul : lam * (x - tau) ≤ lam * (B - tau) := mul_le_mul_of_nonneg_left_f hsub hlam0
  exact add_le_add_left_f (1 : R) hmul

/-- Intermittent mixture mean `(1 - q) * μ₀ + q * μ₁` when fraction `q` routes to degraded nodes. -/
def intermittentMean (q mu0 mu1 : R) : R :=
  (1 - q) * mu0 + q * mu1

/-- Theorem 38 (Intermittent Fleet Mixture Positive Betting Drift):
    If an intermittent fleet routes fraction `q` to degraded nodes so that
    `intermittentMean q mu0 mu1 > tau` and the auditor bets `lam > 0`, then the
    expected per-step betting factor strictly exceeds `1`:
      `1 < bettingFactor lam tau (intermittentMean q mu0 mu1)`. -/
theorem intermittent_fleet_mix_drift {q mu0 mu1 lam tau : R}
    (hlam : (0 : R) < lam)
    (hgt : tau < intermittentMean q mu0 mu1) :
    (1 : R) < bettingFactor lam tau (intermittentMean q mu0 mu1) := by
  unfold bettingFactor
  have hdiff_pos : (0 : R) < intermittentMean q mu0 mu1 - tau := by
    constructor
    · exact sub_nonneg_of_le hgt.1
    · intro h0
      have heq : intermittentMean q mu0 mu1 = tau := by
        have h1 := congrArg (· + tau) h0
        rw [zero_add_f, sub_eq_add_neg, add_assoc_f, add_comm_f (-tau) tau, add_right_neg_f, add_zero_f] at h1
        exact h1.symm
      exact hgt.2 heq.symm
  have hprod_pos : (0 : R) < lam * (intermittentMean q mu0 mu1 - tau) :=
    mul_pos_f hlam hdiff_pos
  have hle : (1 : R) ≤ 1 + lam * (intermittentMean q mu0 mu1 - tau) := by
    have := add_le_add_left_f (1 : R) hprod_pos.1
    rw [add_zero_f] at this; exact this
  refine ⟨hle, ?_⟩
  intro heq
  have h1 := congrArg (fun z => z - (1 : R)) heq
  rw [sub_eq_add_neg, add_right_neg_f, sub_eq_add_neg, add_comm_f (1 : R) _, add_assoc_f, add_right_neg_f, add_zero_f] at h1
  exact hprod_pos.2 h1

/-- Two-tier convex fusion `W_joint = (1 - γ) * W_bb + γ * W_coop`. -/
def twoTierFusion (gamma w_bb w_coop : R) : R :=
  (1 - gamma) * w_bb + gamma * w_coop

/-- Theorem 39 (Two-Tier Black-Box + Cooperative Fusion Fairness & Dominance):
    For any predictable mixing weight `γ ∈ [0, 1]` and nonnegative fair e-values `W_bb, W_coop`
    (`E[W_bb] ≤ 1`, `E[W_coop] ≤ 1`):
      1. `E[twoTierFusion γ W_bb W_coop] ≤ 1` (exact Type-I error preservation),
      2. Pointwise `(1 - γ) * W_bb ≤ twoTierFusion γ W_bb W_coop`,
      3. Pointwise `γ * W_coop ≤ twoTierFusion γ W_bb W_coop`. -/
theorem two_tier_fusion_fair_and_dominates {Ω : Type} (outcomes : List Ω) (p W_bb W_coop : Ω → R) (gamma : R)
    (hg0 : (0 : R) ≤ gamma) (hg1 : gamma ≤ 1)
    (hbb_nn : ∀ ω ∈ outcomes, 0 ≤ W_bb ω)
    (hco_nn : ∀ ω ∈ outcomes, 0 ≤ W_coop ω)
    (hbb_fair : discExp outcomes p W_bb ≤ 1)
    (hco_fair : discExp outcomes p W_coop ≤ 1) :
    discExp outcomes p (fun ω => twoTierFusion gamma (W_bb ω) (W_coop ω)) ≤ 1 ∧
    (∀ ω ∈ outcomes, (1 - gamma) * W_bb ω ≤ twoTierFusion gamma (W_bb ω) (W_coop ω)) ∧
    (∀ ω ∈ outcomes, gamma * W_coop ω ≤ twoTierFusion gamma (W_bb ω) (W_coop ω)) := by
  have h1g : (0 : R) ≤ 1 - gamma := sub_nonneg_of_le hg1
  have hfair : discExp outcomes p (fun ω => twoTierFusion gamma (W_bb ω) (W_coop ω)) ≤ 1 := by
    unfold discExp twoTierFusion
    have hmap : outcomes.map (fun ω => p ω * ((1 - gamma) * W_bb ω + gamma * W_coop ω)) =
                outcomes.map (fun ω => (1 - gamma) * (p ω * W_bb ω) + gamma * (p ω * W_coop ω)) := by
      apply List.map_congr_left
      intro ω _
      rw [left_distrib_f]
      have hA : p ω * ((1 - gamma) * W_bb ω) = (1 - gamma) * (p ω * W_bb ω) := by
        rw [← mul_assoc_f, mul_comm_f (p ω) (1 - gamma), mul_assoc_f]
      have hB : p ω * (gamma * W_coop ω) = gamma * (p ω * W_coop ω) := by
        rw [← mul_assoc_f, mul_comm_f (p ω) gamma, mul_assoc_f]
      rw [hA, hB]
    rw [hmap, listSum_map_add, listSum_map_mul_left, listSum_map_mul_left]
    have h1 : (1 - gamma) * discExp outcomes p W_bb ≤ (1 - gamma) * 1 :=
      mul_le_mul_of_nonneg_left_f hbb_fair h1g
    have h2 : gamma * discExp outcomes p W_coop ≤ gamma * 1 :=
      mul_le_mul_of_nonneg_left_f hco_fair hg0
    unfold discExp at h1 h2
    have hsum := add_le_add_f h1 h2
    rw [mul_one_f, mul_one_f, sub_eq_add_neg, add_assoc_f, add_comm_f (-gamma) gamma, add_right_neg_f, add_zero_f] at hsum
    exact hsum
  have hdom1 : ∀ ω ∈ outcomes, (1 - gamma) * W_bb ω ≤ twoTierFusion gamma (W_bb ω) (W_coop ω) := by
    intro ω hω
    unfold twoTierFusion
    have h := add_le_add_left_f ((1 - gamma) * W_bb ω) (mul_nonneg_f hg0 (hco_nn ω hω))
    rw [add_zero_f] at h; exact h
  have hdom2 : ∀ ω ∈ outcomes, gamma * W_coop ω ≤ twoTierFusion gamma (W_bb ω) (W_coop ω) := by
    intro ω hω
    unfold twoTierFusion
    have h := add_le_add_right_f (gamma * W_coop ω) (mul_nonneg_f h1g (hbb_nn ω hω))
    rw [zero_add_f] at h; exact h
  exact ⟨hfair, hdom1, hdom2⟩

/-- `BlackBox1D` two-argument zero-diff gate `g(r, f) = zeroDiffGate eps (r + c * f)`. -/
def blackboxZeroGate (eps c r f : R) : R :=
  zeroDiffGate eps (r + c * f)

/-- Theorem 40 (`BlackBox1D` Two-Argument Zero-Diff Gate Exactness & Joint Monotonicity):
    For `eps > 0`, `c ≥ 0`, and `r₁ ≤ r₂`, `f₁ ≤ f₂`:
      1. `blackboxZeroGate eps c 0 0 = 0` (bit-exact black-box spans ALWAYS score `0`),
      2. `0 ≤ blackboxZeroGate eps c r₁ f₁ ≤ 1`,
      3. `blackboxZeroGate eps c r₁ f₁ ≤ blackboxZeroGate eps c r₂ f₂`. -/
theorem blackbox_zero_gate_exact {eps c r1 r2 f1 f2 : R}
    (heps : (0 : R) < eps) (hc : 0 ≤ c) (hr : r1 ≤ r2) (hf : f1 ≤ f2) :
    blackboxZeroGate eps c 0 0 = 0 ∧
    (0 : R) ≤ blackboxZeroGate eps c r1 f1 ∧
    blackboxZeroGate eps c r1 f1 ≤ 1 ∧
    blackboxZeroGate eps c r1 f1 ≤ blackboxZeroGate eps c r2 f2 := by
  unfold blackboxZeroGate
  have hle : r1 + c * f1 ≤ r2 + c * f2 :=
    add_le_add_f hr (mul_le_mul_of_nonneg_left_f hf hc)
  have h := zero_diff_gate_bounds_and_mono (eps := eps) (r1 := r1 + c * f1) (r2 := r2 + c * f2) heps hle
  have h0 : (0 : R) + c * 0 = 0 := by rw [mul_zero_f, add_zero_f]
  rw [h0]
  exact h

/-- Theorem 41 (Anytime-Valid Confidence Sequence Simultaneous Coverage):
    Given a family of nonnegative wealth processes `W : R → Nat → Ω → R` indexed by candidate
    mean `μ`, if the process at the true parameter `μ*` satisfies the finite-horizon stopped
    supermartingale premise, then the sequential confidence set `C_t = {μ | W μ t ω < 1/α}`
    achieves exact simultaneous miscoverage `P(∃ t ≤ T, μ* ∉ C_t) ≤ α`. -/
theorem anytime_cs_simultaneous_coverage {Ω : Type} (outcomes : List Ω) (p : Ω → R)
    (W : R → Nat → Ω → R) (muStar alpha : R) (T : Nat)
    (hp_nonneg : ∀ ω ∈ outcomes, 0 ≤ p ω)
    (hsum1 : listSum (outcomes.map p) = 1)
    (halpha : (0 : R) < alpha)
    (hW0 : ∀ ω ∈ outcomes, W muStar 0 ω = 1)
    (hW_nn : ∀ t, ∀ ω ∈ outcomes, 0 ≤ W muStar t ω)
    (hsuper : ∀ t, t < T →
      discExp outcomes p (stoppedWealth (W muStar) (1 / alpha) (t + 1)) ≤
      discExp outcomes p (stoppedWealth (W muStar) (1 / alpha) t)) :
    discExp outcomes p (crossIndicator (W muStar) (1 / alpha) T) ≤ alpha :=
  discrete_ville_inequality outcomes p (W muStar) alpha T hp_nonneg hsum1 halpha hW0 hW_nn hsuper

/-- Theorem 42 (Exact Rational Empirical-Bernstein Cubic Identity & Lower Bound):
    In ANY linearly ordered field `R`:
      1. `(1 + u) * (1 - u + u * u) = 1 + u * u * u` for all `u`,
      2. For every `u ≥ 0`, `0 < 1 - u + u * u` and `1 / (1 - u + u * u) ≤ 1 + u`. -/
theorem empirical_bernstein_cubic_identity {u : R} (hu : (0 : R) ≤ u) :
    (1 + u) * (1 - u + u * u) = 1 + u * u * u ∧
    (0 : R) < 1 - u + u * u ∧
    1 / (1 - u + u * u) ≤ 1 + u := by
  have hid : (1 + u) * (1 - u + u * u) = 1 + u * u * u := by
    rw [right_distrib_f, one_mul_f, left_distrib_f, left_distrib_sub, mul_one_f]
    -- Expand cleanly: (1 - u + u*u) + (u - u*u + u*(u*u))
    have hassoc_u : u * (u * u) = u * u * u := (mul_assoc_f u u u).symm
    rw [hassoc_u, sub_eq_add_neg, sub_eq_add_neg]
    -- Cancel (-u) with u and (u*u) with -(u*u)
    have h1 : (1 + -u + u * u) + (u + -(u * u) + u * u * u) =
              1 + ((-u + u) + ((u * u + -(u * u)) + u * u * u)) := by
      simp only [add_assoc_f]
      have s1 : -u + (u * u + (u + (-(u * u) + u * u * u))) =
                -u + (u + (u * u + (-(u * u) + u * u * u))) := by
        congr 1
        rw [← add_assoc_f (u * u) u, add_comm_f (u * u) u, add_assoc_f]
      rw [s1]
    rw [h1, add_comm_f (-u) u, add_right_neg_f, add_right_neg_f, zero_add_f, zero_add_f]
  have hpos_den : (0 : R) < 1 - u + u * u := by
    have hprod_ge1 : (1 : R) ≤ (1 + u) * (1 - u + u * u) := by
      rw [hid]
      have hu3 : (0 : R) ≤ u * u * u := mul_nonneg_f (mul_nonneg_f hu hu) hu
      have h := add_le_add_left_f (1 : R) hu3
      rw [add_zero_f] at h; exact h
    have hprod_pos : (0 : R) < (1 + u) * (1 - u + u * u) :=
      lt_of_lt_of_le_f zero_lt_one_f hprod_ge1
    have h1u_pos : (0 : R) < 1 + u := by
      have h := add_le_add_left_f (1 : R) hu
      rw [add_zero_f] at h
      exact lt_of_lt_of_le_f zero_lt_one_f h
    -- If 1 - u + u*u ≤ 0, then (1+u)*(1-u+u*u) ≤ 0, contradicting hprod_pos
    rcases le_total_f (0 : R) (1 - u + u * u) with hnn | hnp
    · refine ⟨hnn, ?_⟩
      intro h0
      rw [← h0, mul_zero_f] at hprod_pos
      exact hprod_pos.2 rfl
    · exfalso
      have hle0 := mul_le_mul_of_nonneg_left_f hnp h1u_pos.1
      rw [mul_zero_f] at hle0
      exact hprod_pos.2 (le_antisymm_f hprod_pos.1 hle0)
  have hbound : 1 / (1 - u + u * u) ≤ 1 + u := by
    have h1 : (1 : R) ≤ (1 + u) * (1 - u + u * u) := by
      rw [hid]
      have hu3 : (0 : R) ≤ u * u * u := mul_nonneg_f (mul_nonneg_f hu hu) hu
      have h := add_le_add_left_f (1 : R) hu3
      rw [add_zero_f] at h; exact h
    have hinv_pos : (0 : R) ≤ 1 / (1 - u + u * u) := by
      have h := div_le_div_of_pos_right zero_le_one_f hpos_den
      rw [zero_div_f] at h; exact h
    have h2 := mul_le_mul_of_nonneg_right_f h1 hinv_pos
    rw [one_mul_f, mul_assoc_f, mul_comm_f (1 - u + u * u) (1 / (1 - u + u * u)),
        div_mul_cancel_f 1 hpos_den.2.symm, mul_one_f] at h2
    exact h2
  exact ⟨hid, hpos_den, hbound⟩

end BlackBoxBoundsProofs

end LLMVerifyProofs
