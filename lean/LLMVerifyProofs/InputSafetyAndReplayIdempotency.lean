/-
  InputSafetyAndReplayIdempotency.lean
  ------------------------------------
  Lean 4 Module 21 (Theorems 101–105): Constructive formal proofs of fail-closed IEEE-754
  non-finite/negative metric rejection, pending-audit non-cancellation under unauthorized
  verdicts, immutable peer slash records under re-registration, and public-appeal idempotency.

  Zero external dependencies, zero `sorry`, zero custom axioms, standard Lean core axioms only.
-/

import LLMVerifyProofs.OrderedField

namespace LLMVerifyProofs

/-- Extended numeric metric modeling IEEE-754 `NaN` / `±Inf` alongside real values `R`. -/
inductive MetricVal (R : Type) where
  | finite (v : R)
  | nonFinite

/-- Fail-closed tier bound check over extended metrics:
    returns `true` (violation) for `nonFinite` (`NaN`/`±Inf`), negative values (`v < 0`),
    or values strictly exceeding the tier ceiling `tau`. -/
def failClosedExceeds {R : Type} [OrderedField R] (tau : R) : MetricVal R → Bool
  | .nonFinite => true
  | .finite v =>
    if (0 : R) ≤ v then
      if v ≤ tau then false else true
    else
      true

/-- Theorem 101: Fail-closed IEEE-754 safety — ANY `nonFinite` (`NaN`/`±Inf`) or strictly
    negative metric ALWAYS returns `true` (violation), preventing `NaN > tau = false` bypasses. -/
theorem nonfinite_or_negative_metric_fails_closed
    {R : Type} [OrderedField R] (tau : R) :
    failClosedExceeds tau (.nonFinite : MetricVal R) = true ∧
    ∀ v : R, v < (0 : R) → failClosedExceeds tau (.finite v) = true := by
  constructor
  · rfl
  · intro v ⟨hle, hne⟩
    unfold failClosedExceeds
    have hnot : ¬ ((0 : R) ≤ v) := fun h0v => hne (OrderedField.le_antisymm hle h0v)
    simp [hnot]

/-- Theorem 102: Zero false flags from the fail-closed guard — any finite non-negative metric
    within the declared ceiling (`0 ≤ v ≤ tau`) evaluates strictly to `false` (honest pass). -/
theorem valid_honest_metric_never_falsely_flagged
    {R : Type} [OrderedField R] (tau v : R)
    (hnonneg : (0 : R) ≤ v) (hbound : v ≤ tau) :
    failClosedExceeds tau (.finite v) = false := by
  unfold failClosedExceeds
  simp [hnonneg, hbound]

/-- Minimal pending audit slot state (`assignedVerifier` + whether job is still pending). -/
structure PendingAuditSlot where
  assignedVerifier : Nat
  isPending : Bool
  deriving DecidableEq

/-- Peek-before-pop verdict transition: only consumes `isPending` when `caller == assignedVerifier`
    AND `arbReady == true`. Unauthorized callers or missing arbitrators NEVER delete the job. -/
def settleAuditTransition (slot : PendingAuditSlot) (caller : Nat) (arbReady : Bool) : PendingAuditSlot :=
  if slot.isPending && (caller == slot.assignedVerifier) && arbReady then
    { slot with isPending := false }
  else
    slot

/-- Theorem 103: Unauthorized verdict submission (`caller ≠ assignedVerifier`) or unavailable
    arbitrator (`arbReady = false`) leaves the pending audit slot identically intact (zero DoS). -/
theorem unauthorized_verdict_preserves_pending_audit
    (slot : PendingAuditSlot) (caller : Nat) (arbReady : Bool)
    (hblock : caller ≠ slot.assignedVerifier ∨ arbReady = false) :
    settleAuditTransition slot caller arbReady = slot := by
  unfold settleAuditTransition
  rcases hblock with hneq | hnoarb
  · have hbeq : (caller == slot.assignedVerifier) = false := by
      cases h : (caller == slot.assignedVerifier)
      · rfl
      · exact absurd (eq_of_beq h) hneq
    rw [hbeq]
    cases slot.isPending <;> rfl
  · subst hnoarb
    cases slot.isPending <;> cases (caller == slot.assignedVerifier) <;> rfl

/-- Minimal staked peer account record for re-registration safety proofs. -/
structure PeerLedgerEntry (R : Type) where
  stake : R
  slashes : R
  active : Bool
  declaredTier : Nat

/-- Safe re-registration transition: rejects any peer with prior slashes (`slashes > 0`) or
    deactivated status (`active = false`), and on active unslashed re-registration updates ONLY
    metadata (`declaredTier`) while never wiping slashes or inflating stake. -/
def safeReregister {R : Type} [OrderedField R]
    (entry : PeerLedgerEntry R) (_claimedStake : R) (newTier : Nat) : PeerLedgerEntry R :=
  if !entry.active then
    entry
  else if entry.slashes ≤ (0 : R) then
    { entry with declaredTier := newTier }
  else
    entry

/-- Theorem 104: Re-registration immutability — re-registering an existing peer NEVER wipes
    prior slashes, NEVER reactivates a deactivated peer, and NEVER mints higher stake. -/
theorem reregistration_preserves_slash_history_and_stake_cap
    {R : Type} [OrderedField R]
    (entry : PeerLedgerEntry R) (claimedStake : R) (newTier : Nat) :
    (safeReregister entry claimedStake newTier).slashes = entry.slashes ∧
    (safeReregister entry claimedStake newTier).active = entry.active ∧
    (safeReregister entry claimedStake newTier).stake ≤ entry.stake := by
  unfold safeReregister
  cases hact : entry.active
  · simp [hact]; exact OrderedField.le_refl entry.stake
  · by_cases h : entry.slashes ≤ (0 : R)
    · simp [h]; exact OrderedField.le_refl entry.stake
    · simp [hact, h]; exact OrderedField.le_refl entry.stake

/-- Minimal public-appeal settlement ledger state. -/
structure AppealLedger (R : Type) where
  appealed : Bool
  providerStake : R
  cartelSlashed : R
  treasury : R

/-- Idempotent appeal transition: executes refund + cartel dissent-slash at most once. -/
def applyAppealOnce {R : Type} [OrderedField R]
    (st : AppealLedger R) (refund cartelSlash : R) : AppealLedger R :=
  if st.appealed then
    st
  else
    { appealed := true
    , providerStake := st.providerStake + refund
    , cartelSlashed := st.cartelSlashed + cartelSlash
    , treasury := st.treasury + cartelSlash }

/-- Theorem 105: Appeal replay idempotency — replaying an already-settled appeal (`appealed = true`)
    is a strict no-op, guaranteeing zero double-refund and zero double-slashing. -/
theorem appeal_idempotency_no_double_refund
    {R : Type} [OrderedField R]
    (st : AppealLedger R) (refund1 cartel1 refund2 cartel2 : R) :
    let st1 := applyAppealOnce st refund1 cartel1
    let st2 := applyAppealOnce st1 refund2 cartel2
    st2 = st1 := by
  dsimp only
  unfold applyAppealOnce
  cases h : st.appealed <;> simp [h]

end LLMVerifyProofs
