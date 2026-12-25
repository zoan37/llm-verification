/-
  LLMVerifyProofs.PeerReferee
  ---------------------------
  Machine-checked formal proofs for Decentralized Peer-Refereed Verification with Blind
  Canary Traps, Self-Funding 2-Round Arbitration, and Continuous Verifiable Fidelity Tiers
  (zero external dependencies, zero `sorry`, standard Lean core axioms only):

    65. `canary_lazy_verifier_dominated`        — Blind canary injection rate `q` with lazy-slash
                                                  `S_lazy` makes honest verification strictly
                                                  dominate lazy rubber-stamping whenever
                                                  `c_ver < q * S_lazy`.
    66. `canary_false_flag_dominated`           — Penalizing false accusal on clean traces (`p_H`)
                                                  by `S_false` makes honest verification strictly
                                                  dominate blind-accuse griefing whenever
                                                  `c_ver < p_H * S_false`.
    67. `two_round_arbitration_self_funding`    — When loser slash `S >= r_B + r_C + c_gas`,
                                                  2-round peer arbitration (`A vs B -> C`) has
                                                  non-negative protocol surplus (`>= 0`, zero
                                                  central GPU subsidy).
    68. `canary_breaks_ab_collusion`            — Even an out-of-band A+B cartel earns strictly
                                                  negative net EV (`dRev - q * S_lazy < 0`)
                                                  whenever `dRev < q * S_lazy` under blind
                                                  indistinguishable canary injection.
    69. `fidelity_tier_truthful_declaration`    — In a Continuous Verifiable Fidelity Market,
                                                  declaring one's true tier (`P_true`) strictly
                                                  dominates masquerading as a higher tier
                                                  (`P_high - p_audit * S_lie < P_true`) whenever
                                                  `P_high - P_true < p_audit * S_lie`.
    70. `lazy_survival_prob_bounds_and_decay`   — A lazy verifier's `k`-job survival probability
                                                  `(1 - q)^k` lies in `[0, 1]`, is monotone
                                                  non-increasing in `k`, and decays strictly
                                                  whenever `0 < q` and `q < 1`.
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

section PeerRefereeProofs

variable {R : Type} [OrderedField R]

/-- Expected per-job payoff of an honest peer verifier earning `rVer` at GPU compute cost `cVer`. -/
def honestVerifierEV (rVer cVer : R) : R :=
  rVer - cVer

/-- Expected per-job payoff of a lazy rubber-stamping peer verifier facing canary rate `q` and slash `sLazy`. -/
def lazyVerifierEV (rVer q sLazy : R) : R :=
  rVer - q * sLazy

/-- Expected per-job payoff of a blind-flagging griefer facing clean rate `pH` and false-flag penalty `sFalse`. -/
def griefVerifierEV (rVer pH sFalse : R) : R :=
  rVer - pH * sFalse

/-- Net protocol surplus of 2-round peer arbitration (`A vs B -> C`) after paying challenger, arbitrator, and gas. -/
def arbitrationProtocolSurplus (S rB rC cGas : R) : R :=
  S - (rB + rC + cGas)

/-- Net expected profit of an A+B colluding coalition gaining `dRev` while facing canary rate `q` and slash `sLazy`. -/
def collusionNetEV (dRev q sLazy : R) : R :=
  dRev - q * sLazy

/-- Expected payoff of a provider masquerading at price `pHigh` under audit probability `pAudit` and lie-slash `sLie`. -/
def masqueradeTierEV (pHigh pAudit sLie : R) : R :=
  pHigh - pAudit * sLie

/-- Exact probability `(1 - q)^k` that a lazy verifier survives `k` independent blind canary opportunities uncaught. -/
def lazySurvivalProb (q : R) : Nat → R
  | 0 => 1
  | k + 1 => (1 - q) * lazySurvivalProb q k

private theorem sub_lt_sub_left_f {a b c : R} (h : b < c) : a - c < a - b := by
  have hneg : -c ≤ -b := by
    have h0 := add_le_add_right_f (-b) h.1
    rw [add_right_neg_f] at h0
    have h1 := add_le_add_left_f (-c) h0
    rw [← add_assoc_f, add_left_neg_f, zero_add_f, add_zero_f] at h1
    exact h1
  have hle : a - c ≤ a - b := by
    rw [sub_eq_add_neg, sub_eq_add_neg]
    exact add_le_add_left_f a hneg
  refine ⟨hle, ?_⟩
  intro heq
  rw [sub_eq_add_neg, sub_eq_add_neg] at heq
  have hnc : -c = -b := add_left_cancel_f heq
  have hcb : c = b := by
    have h1 := congrArg (fun x => -x) hnc
    rw [neg_neg_f, neg_neg_f] at h1
    exact h1
  exact h.2 hcb.symm

/-- Theorem 65 (Canary Traps Strictly Dominate Lazy Rubber-Stamping):
    Whenever `cVer < q * sLazy`, honest verification strictly dominates lazy rubber-stamping
    (`lazyVerifierEV rVer q sLazy < honestVerifierEV rVer cVer`). -/
theorem canary_lazy_verifier_dominated {rVer cVer q sLazy : R}
    (h : cVer < q * sLazy) :
    lazyVerifierEV rVer q sLazy < honestVerifierEV rVer cVer := by
  unfold lazyVerifierEV honestVerifierEV
  exact sub_lt_sub_left_f h

/-- Theorem 66 (Clean Canaries Strictly Dominate Blind-Accuse Griefing):
    Whenever `cVer < pH * sFalse`, honest verification strictly dominates blind accusation
    (`griefVerifierEV rVer pH sFalse < honestVerifierEV rVer cVer`). -/
theorem canary_false_flag_dominated {rVer cVer pH sFalse : R}
    (h : cVer < pH * sFalse) :
    griefVerifierEV rVer pH sFalse < honestVerifierEV rVer cVer := by
  unfold griefVerifierEV honestVerifierEV
  exact sub_lt_sub_left_f h

/-- Theorem 67 (Two-Round Peer Arbitration Is Strictly Self-Funding):
    Whenever the loser's slash covers challenger bounty, arbitrator bounty, and settlement gas
    (`rB + rC + cGas ≤ S`), the protocol surplus is non-negative (`0 ≤ arbitrationProtocolSurplus`). -/
theorem two_round_arbitration_self_funding {S rB rC cGas : R}
    (h : rB + rC + cGas ≤ S) :
    (0 : R) ≤ arbitrationProtocolSurplus S rB rC cGas := by
  unfold arbitrationProtocolSurplus
  exact sub_nonneg_of_le h

/-- Theorem 68 (Blind Canaries Break A+B Collusion):
    Whenever the coalition's illicit gain `dRev` is strictly less than expected canary slash
    `q * sLazy`, the colluding coalition suffers strictly negative net expected value. -/
theorem canary_breaks_ab_collusion {dRev q sLazy : R}
    (h : dRev < q * sLazy) :
    collusionNetEV dRev q sLazy < 0 := by
  unfold collusionNetEV
  have hle : dRev - q * sLazy ≤ 0 := by
    have h0 := add_le_add_right_f (-(q * sLazy)) h.1
    rw [← sub_eq_add_neg, ← sub_eq_add_neg, sub_self_f] at h0
    exact h0
  refine ⟨hle, ?_⟩
  intro hz
  have h0 : (dRev - q * sLazy) + q * sLazy = 0 + q * sLazy := by rw [hz]
  rw [sub_add_cancel_f, zero_add_f] at h0
  exact h.2 h0

/-- Theorem 69 (Continuous Verifiable Fidelity Tiers — Truthful Declaration Dominates):
    If a provider's true tier earns `pTrue` and masquerading as a higher tier priced at `pHigh`
    faces audit detection probability `pAudit` and lie-slash `sLie` with
    `pHigh - pTrue < pAudit * sLie`, then truthful declaration strictly dominates masquerading. -/
theorem fidelity_tier_truthful_declaration {pTrue pHigh pAudit sLie : R}
    (h : pHigh - pTrue < pAudit * sLie) :
    masqueradeTierEV pHigh pAudit sLie < pTrue := by
  unfold masqueradeTierEV
  have hdiff : pHigh - pAudit * sLie < pHigh - (pHigh - pTrue) := sub_lt_sub_left_f h
  have hsimp : pHigh - (pHigh - pTrue) = pTrue := by
    rw [sub_eq_add_neg, sub_eq_add_neg, neg_add_f, neg_neg_f, ← add_assoc_f, add_right_neg_f, zero_add_f]
  rw [hsimp] at hdiff
  exact hdiff

/-- Helper: `0 ≤ lazySurvivalProb q k ∧ lazySurvivalProb q k ≤ 1` for `0 ≤ q ≤ 1`. -/
private theorem lazy_survival_bounds {q : R} (hq0 : (0 : R) ≤ q) (hq1 : q ≤ 1) :
    ∀ k : Nat, (0 : R) ≤ lazySurvivalProb q k ∧ lazySurvivalProb q k ≤ 1 := by
  intro k
  induction k with
  | zero =>
      simp only [lazySurvivalProb]
      exact ⟨zero_le_one_f, le_refl_f 1⟩
  | succ n ih =>
      simp only [lazySurvivalProb]
      have h1mq0 : (0 : R) ≤ 1 - q := sub_nonneg_of_le hq1
      have h1mq1 : 1 - q ≤ 1 := by
        have h0 := add_le_add_left_f (1 : R) (neg_le_zero_of_nonneg hq0)
        rw [add_zero_f, ← sub_eq_add_neg] at h0
        exact h0
      have hge0 : (0 : R) ≤ (1 - q) * lazySurvivalProb q n := mul_nonneg_f h1mq0 ih.1
      have hle1 : (1 - q) * lazySurvivalProb q n ≤ 1 := by
        have h1 : (1 - q) * lazySurvivalProb q n ≤ (1 - q) * 1 :=
          mul_le_mul_of_nonneg_left_f ih.2 h1mq0
        rw [mul_one_f] at h1
        exact le_trans_f h1 h1mq1
      exact ⟨hge0, hle1⟩
where
  neg_le_zero_of_nonneg {x : R} (hx : (0 : R) ≤ x) : -x ≤ 0 := by
    have h0 := add_le_add_right_f (-x) hx
    rw [zero_add_f, add_right_neg_f] at h0
    exact h0

private theorem lazy_survival_pos {q : R} (hq1 : q < 1) :
    ∀ k : Nat, (0 : R) < lazySurvivalProb q k := by
  intro k
  induction k with
  | zero =>
      simp only [lazySurvivalProb]
      exact zero_lt_one_f
  | succ n ih =>
      simp only [lazySurvivalProb]
      have h1mq : (0 : R) < 1 - q := by
        refine ⟨sub_nonneg_of_le hq1.1, ?_⟩
        intro heq
        have h0 : (1 - q) + q = 0 + q := by rw [← heq]
        rw [sub_add_cancel_f, zero_add_f] at h0
        exact hq1.2 h0.symm
      exact mul_pos_f h1mq ih

/-- Theorem 70 (Exponential Canary Catch Rate — Bounds & Strict Decay):
    For any canary rate `0 < q < 1` and any step count `k`, a lazy verifier's survival probability
    `S(k) = (1 - q)^k` satisfies `0 < S(k) ≤ 1` and decays strictly at every step:
    `S(k + 1) < S(k)`. -/
theorem lazy_survival_prob_bounds_and_decay {q : R}
    (hq0 : (0 : R) < q) (hq1 : q < 1) (k : Nat) :
    (0 : R) < lazySurvivalProb q k ∧
    lazySurvivalProb q k ≤ 1 ∧
    lazySurvivalProb q (k + 1) < lazySurvivalProb q k := by
  have hb := lazy_survival_bounds hq0.1 hq1.1 k
  have hpos := lazy_survival_pos hq1 k
  have hdrop : lazySurvivalProb q (k + 1) < lazySurvivalProb q k := by
    simp only [lazySurvivalProb]
    rw [right_distrib_sub, one_mul_f]
    have hqS : (0 : R) < q * lazySurvivalProb q k := mul_pos_f hq0 hpos
    have hsub := sub_lt_sub_left_f (a := lazySurvivalProb q k) hqS
    rw [sub_zero_f] at hsub
    exact hsub
  exact ⟨hpos, hb.2, hdrop⟩

end PeerRefereeProofs

end LLMVerifyProofs
