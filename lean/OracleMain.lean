/-
  OracleMain.lean
  ---------------
  Compiled executable Lean 4 differential-fuzz oracle directly executing our formally proven
  `LLMVerifyProofs` definitions instantiated at the constructive exact-rational field `Q`
  (`OrderedField Q`, ZERO `sorry`, ZERO custom axioms) — bridging the machine-checked proofs
  directly to the production Python runtime in `tests/test_lean_differential_fuzz.py`!

  Every rational command (`BET`, `CP`, `ENV`, `PIT`, `GATE`, `HOLM`, `PEER`) calls the EXACT
  Lean definition proved in `LLMVerifyProofs.*` over `Q` and emits its canonical reduced fraction
  `num/den` (parsed in Python via `fractions.Fraction`). Only `FSM` uses IEEE-754 `Float` (exact
  `UInt64` bit patterns) because `exp`/`log` are transcendental.

  Strict input validation: every malformed token, zero denominator, or arity mismatch returns
  an explicit `ERR:<reason>` (never silently defaults to 0).
-/

import LLMVerifyProofs

open LLMVerifyProofs

private def parseNatStrict (s : String) : Except String Nat :=
  match s.trimAscii.toString.toNat? with
  | some n => .ok n
  | none => .error s!"bad_nat:{s}"

private def parseIntStrict (s : String) : Except String Int :=
  match s.trimAscii.toString.toInt? with
  | some n => .ok n
  | none => .error s!"bad_int:{s}"

private def parseQPair (nS dS : String) : Except String Q := do
  let n ← parseIntStrict nS
  let d ← parseNatStrict dS
  if h : 0 < d then
    .ok (qOfIntDen n d h)
  else
    .error s!"zero_den:{nS}/{dS}"

private def parseQList : List String → Except String (List Q)
  | [] => .ok []
  | [lone] => .error s!"odd_q_tokens:{lone}"
  | nS :: dS :: rest => do
    let q ← parseQPair nS dS
    let qs ← parseQList rest
    .ok (q :: qs)

private def parseFloatBitsStrict (s : String) : Except String Float := do
  let n ← parseNatStrict s
  .ok (Float.ofBits (UInt64.ofNat n))

private def fmtQ (q : Q) : String :=
  let (n, d) := qToPair q
  s!"{n}/{d}"

private def fmtFloat (v : Float) : String :=
  toString (Float.toBits v)

/-- `BET <lam_n> <lam_d> <tau_n> <tau_d> <x_n> <x_d>` -> exact `LLMVerifyProofs.bettingFactor` over `Q`. -/
private def evalBet (args : List String) : Except String String :=
  match args with
  | [ln, ld, tn, td, xn, xd] => do
    let lam ← parseQPair ln ld
    let tau ← parseQPair tn td
    let x ← parseQPair xn xd
    .ok (fmtQ (bettingFactor (R := Q) lam tau x))
  | _ => .error s!"bet_arity:{args.length}"

/-- `CP <n_lams> <lam1_n> <lam1_d> ... <tau_n> <tau_d> <x1_n> <x1_d> ...`
    -> exact `LLMVerifyProofs.changepointGridWealth` over `Q` (handles `n_grid = 1` and `n_grid = 6`!). -/
private def evalCP (args : List String) : Except String String :=
  match args with
  | nLamsS :: rest => do
    let nLams ← parseNatStrict nLamsS
    if nLams == 0 then .error "cp_zero_lams"
    else if rest.length < 2 * nLams + 2 then .error s!"cp_short:{rest.length}"
    else
      let lams ← parseQList (rest.take (2 * nLams))
      let rem := rest.drop (2 * nLams)
      match rem with
      | tn :: td :: xsStr => do
        let tau ← parseQPair tn td
        let xs ← parseQList xsStr
        .ok (fmtQ (changepointGridWealth (R := Q) lams tau xs))
      | _ => .error "cp_missing_tau"
  | _ => .error "cp_empty"

/-- `ENV <x_n> <x_d> <len1> c1_n c1_d ...` -> exact `LLMVerifyProofs.envelopeScore` over `Q`. -/
private def parseRegimes (toks : List String) : Except String (List (List Q)) :=
  match toks with
  | [] => .ok []
  | mS :: rem => do
    let m ← parseNatStrict mS
    if rem.length < 2 * m then
      .error s!"env_short_regime:need={2 * m},got={rem.length}"
    else
      let cal ← parseQList (rem.take (2 * m))
      let rest ← parseRegimes (rem.drop (2 * m))
      .ok (cal :: rest)
  termination_by toks.length
  decreasing_by
    simp_wf
    omega

private def evalEnv (args : List String) : Except String String :=
  match args with
  | xn :: xd :: rest => do
    let x ← parseQPair xn xd
    let regimes ← parseRegimes rest
    if regimes.isEmpty then .error "env_empty_regimes"
    else .ok (fmtQ (envelopeScore (R := Q) regimes x))
  | _ => .error s!"env_arity:{args.length}"

/-- `PIT <p1_n> <p1_d> ...` -> exact `LLMVerifyProofs.truncatedPitExpected` over `Q`. -/
private def evalPIT (args : List String) : Except String String := do
  if args.isEmpty then .error "pit_empty"
  else
    let ps ← parseQList args
    .ok (fmtQ (truncatedPitExpected (R := Q) ps))

/-- `GATE <eps_n> <eps_d> <r_n> <r_d>` -> exact `LLMVerifyProofs.zeroDiffGate` over `Q`. -/
private def evalGate (args : List String) : Except String String :=
  match args with
  | [en, ed, rn, rd] => do
    let eps ← parseQPair en ed
    let r ← parseQPair rn rd
    .ok (fmtQ (zeroDiffGate (R := Q) eps r))
  | _ => .error s!"gate_arity:{args.length}"

/-- `HOLM <m> <rank> <ge_plus_1> <n_cal>` -> exact `LLMVerifyProofs.holmStepAdj` over `Q`. -/
private def evalHolm (args : List String) : Except String String :=
  match args with
  | [mS, rS, gS, nS] => do
    let m ← parseNatStrict mS
    let rank ← parseNatStrict rS
    let ge1 ← parseNatStrict gS
    let nCal ← parseNatStrict nS
    .ok (fmtQ (holmStepAdj (R := Q) m rank ge1 nCal))
  | _ => .error s!"holm_arity:{args.length}"

/-- `PEER <x1_n> <x1_d> ...` (sorted list) -> exact `LLMVerifyProofs.avgMedian` over `Q`. -/
private def evalPeer (args : List String) : Except String String := do
  if args.isEmpty then .error "peer_empty"
  else
    let xs ← parseQList args
    .ok (fmtQ (avgMedian (R := Q) xs))

/-- `SMOOTH <n_gt> <n_eq> <m> <u_n> <u_d>` -> exact `LLMVerifyProofs.smoothedConformalP` over `Q`. -/
private def evalSmooth (args : List String) : Except String String :=
  match args with
  | [gtS, eqS, mS, un, ud] => do
    let nGt ← parseNatStrict gtS
    let nEq ← parseNatStrict eqS
    let m ← parseNatStrict mS
    let u ← parseQPair un ud
    .ok (fmtQ (smoothedConformalP (R := Q) (ofNatR nGt) (ofNatR nEq) (ofNatR m) u))
  | _ => .error s!"smooth_arity:{args.length}"

/-- `SPEC <mode> <k> <p1..pk> <q1..qk> <b1..bk> <r1..rk>` over exact `Q`:
    mode=0 -> `distL1 vocab (exactSpecProb vocab p q) p` (Theorem 49: always `0/1`!),
    mode=1 -> `distL1 vocab (lossySpecProb vocab q b r) p` (exact lossy L1 = `2*TV`),
    mode=2 -> `(1 + 1) * overdraftExcess vocab p q b` (Theorem 53 lower bound). -/
private def evalSpec (args : List String) : Except String String :=
  match args with
  | modeS :: kS :: rest => do
    let mode ← parseNatStrict modeS
    let k ← parseNatStrict kS
    if k == 0 then .error "spec_zero_k"
    else if rest.length != 8 * k then .error s!"spec_arity:need={8 * k},got={rest.length}"
    else
      let ps ← parseQList (rest.take (2 * k))
      let rem1 := rest.drop (2 * k)
      let qs ← parseQList (rem1.take (2 * k))
      let rem2 := rem1.drop (2 * k)
      let bs ← parseQList (rem2.take (2 * k))
      let rs ← parseQList (rem2.drop (2 * k))
      let vocab := List.range k
      let atIdx (xs : List Q) (i : Nat) : Q := xs.getD i (0 : Q)
      let pFn := atIdx ps
      let qFn := atIdx qs
      let bFn := atIdx bs
      let rFn := atIdx rs
      match mode with
      | 0 => .ok (fmtQ (distL1 (R := Q) vocab (exactSpecProb (R := Q) vocab pFn qFn) pFn))
      | 1 => .ok (fmtQ (distL1 (R := Q) vocab (lossySpecProb (R := Q) vocab qFn bFn rFn) pFn))
      | 2 => .ok (fmtQ (((1 : Q) + 1) * overdraftExcess (R := Q) vocab pFn qFn bFn))
      | _ => .error s!"spec_bad_mode:{mode}"
  | _ => .error s!"spec_short:{args.length}"

/-- `FUSE3 <e1_n> <e1_d> <e2_n> <e2_d> <e3_n> <e3_d>` -> exact `Q` `equalThreeChannel e1 e2 e3`. -/
private def evalFuse3 (args : List String) : Except String String :=
  match args with
  | [e1n, e1d, e2n, e2d, e3n, e3d] => do
    let e1 ← parseQPair e1n e1d
    let e2 ← parseQPair e2n e2d
    let e3 ← parseQPair e3n e3d
    .ok (fmtQ (equalThreeChannel (R := Q) e1 e2 e3))
  | _ => .error s!"fuse3_arity:{args.length}"

/-- `ARGMAX <sk_n> <sk_d> <sy_n> <sy_d>` -> exact `Q` `greedySelfRegret` (`max(0, sk - sy)`). -/
private def evalArgmax (args : List String) : Except String String :=
  match args with
  | [skn, skd, syn, syd] => do
    let sk ← parseQPair skn skd
    let sy ← parseQPair syn syd
    .ok (fmtQ (greedySelfRegret (R := Q) (fun b => if b then sk else sy) true false))
  | _ => .error s!"argmax_arity:{args.length}"

/-- `ECON <mode> ...` -> exact `Q` Module 14 (`SlashingEconomics`) definitions:
      - `ECON 0 <b_n> <b_d> <S_n> <S_d>` -> `selfReportPayoff b S`
      - `ECON 1 <rev_n> <rev_d> <p_n> <p_d> <S_n> <S_d>` -> `expectedCheatProfit rev p S`
      - `ECON 2 <p0_n> <p0_d> <span_n> <span_d> <lOut_n> <lOut_d> <cap_n> <cap_d>` -> `lengthInverseAuditProb`
      - `ECON 3 <k> <n1_n n1_d m1_n m1_d ...>` -> `batchWeightedSum / batchTotalTokens` -/
private def parseQPairs4 : Nat → List String → Except String (List (Q × Q))
  | 0, [] => .ok []
  | 0, _ => .error "econ_batch_trailing"
  | k + 1, nn :: nd :: mn :: md :: rest => do
    let nq ← parseQPair nn nd
    let mq ← parseQPair mn md
    let tail ← parseQPairs4 k rest
    .ok ((nq, mq) :: tail)
  | _, _ => .error "econ_batch_short"

private def evalEcon (args : List String) : Except String String :=
  match args with
  | "0" :: bn :: bd :: sn :: sd :: [] => do
    let b ← parseQPair bn bd
    let s ← parseQPair sn sd
    .ok (fmtQ (selfReportPayoff (R := Q) b s))
  | "1" :: rn :: rd :: pn :: pd :: sn :: sd :: [] => do
    let rev ← parseQPair rn rd
    let p ← parseQPair pn pd
    let s ← parseQPair sn sd
    .ok (fmtQ (expectedCheatProfit (R := Q) rev p s))
  | "2" :: p0n :: p0d :: spn :: spd :: ln :: ld :: cn :: cd :: [] => do
    let p0 ← parseQPair p0n p0d
    let sp ← parseQPair spn spd
    let lOut ← parseQPair ln ld
    let cap ← parseQPair cn cd
    .ok (fmtQ (lengthInverseAuditProb (R := Q) p0 sp lOut cap))
  | "3" :: kS :: rest => do
    let k ← parseNatStrict kS
    if k == 0 then .error "econ_batch_zero"
    else
      let items ← parseQPairs4 k rest
      let tot := batchTotalTokens (R := Q) items
      .ok (fmtQ (batchWeightedSum (R := Q) items / tot))
  | _ => .error s!"econ_args:{args.length}"

/-- `PEER_REF <mode> ...` -> exact `Q` evaluation of Module 15 (`PeerReferee.lean`):
      mode 0: `<rVer> <cVer>` -> `honestVerifierEV`
      mode 1: `<rVer> <q> <sLazy>` -> `lazyVerifierEV`
      mode 2: `<rVer> <pH> <sFalse>` -> `griefVerifierEV`
      mode 3: `<S> <rB> <rC> <cGas>` -> `arbitrationProtocolSurplus`
      mode 4: `<pHigh> <pAudit> <sLie>` -> `masqueradeTierEV`
      mode 5: `<q> <k>` -> `lazySurvivalProb` -/
private def evalPeerRef (args : List String) : Except String String :=
  match args with
  | ["0", rN, rD, cN, cD] => do
    let rVer ← parseQPair rN rD
    let cVer ← parseQPair cN cD
    .ok (fmtQ (honestVerifierEV (R := Q) rVer cVer))
  | ["1", rN, rD, qN, qD, sN, sD] => do
    let rVer ← parseQPair rN rD
    let q ← parseQPair qN qD
    let sLazy ← parseQPair sN sD
    .ok (fmtQ (lazyVerifierEV (R := Q) rVer q sLazy))
  | ["2", rN, rD, pN, pD, sN, sD] => do
    let rVer ← parseQPair rN rD
    let pH ← parseQPair pN pD
    let sFalse ← parseQPair sN sD
    .ok (fmtQ (griefVerifierEV (R := Q) rVer pH sFalse))
  | ["3", sN, sD, bN, bD, cN, cD, gN, gD] => do
    let S ← parseQPair sN sD
    let rB ← parseQPair bN bD
    let rC ← parseQPair cN cD
    let cGas ← parseQPair gN gD
    .ok (fmtQ (arbitrationProtocolSurplus (R := Q) S rB rC cGas))
  | ["4", hN, hD, pN, pD, sN, sD] => do
    let pHigh ← parseQPair hN hD
    let pAudit ← parseQPair pN pD
    let sLie ← parseQPair sN sD
    .ok (fmtQ (masqueradeTierEV (R := Q) pHigh pAudit sLie))
  | ["5", qN, qD, kS] => do
    let q ← parseQPair qN qD
    let k ← parseNatStrict kS
    .ok (fmtQ (lazySurvivalProb (R := Q) q k))
  | _ => .error s!"peer_ref_args:{args.length}"

/-- `ANALYTIC <mode> ...` -> exact `Q` evaluation of Module 16 (`AnalyticVerifier.lean`):
      mode 0: `<wD> <wRs> <wOob> <wCoh> <dTail> <rsTail> <oobTail> <cohD>` -> `tailRankCoherence`
      mode 1: `<gate> <wD> <wRs> <wOob> <wCoh> <dTail> <rsTail> <oobTail> <cohD>` -> `gatedAnalyticScore` -/
private def evalAnalytic (args : List String) : Except String String :=
  match args with
  | ["0", wdN, wdD, wrN, wrD, woN, woD, wcN, wcD, dtN, dtD, rtN, rtD, otN, otD, ctN, ctD] => do
    let wD ← parseQPair wdN wdD
    let wRs ← parseQPair wrN wrD
    let wOob ← parseQPair woN woD
    let wCoh ← parseQPair wcN wcD
    let dTail ← parseQPair dtN dtD
    let rsTail ← parseQPair rtN rtD
    let oobTail ← parseQPair otN otD
    let cohD ← parseQPair ctN ctD
    .ok (fmtQ (tailRankCoherence (R := Q) wD wRs wOob wCoh dTail rsTail oobTail cohD))
  | ["1", gN, gD, wdN, wdD, wrN, wrD, woN, woD, wcN, wcD, dtN, dtD, rtN, rtD, otN, otD, ctN, ctD] => do
    let gate ← parseQPair gN gD
    let wD ← parseQPair wdN wdD
    let wRs ← parseQPair wrN wrD
    let wOob ← parseQPair woN woD
    let wCoh ← parseQPair wcN wcD
    let dTail ← parseQPair dtN dtD
    let rsTail ← parseQPair rtN rtD
    let oobTail ← parseQPair otN otD
    let cohD ← parseQPair ctN ctD
    let raw := tailRankCoherence (R := Q) wD wRs wOob wCoh dTail rsTail oobTail cohD
    .ok (fmtQ (gatedAnalyticScore (R := Q) gate raw))
  | _ => .error s!"analytic_args:{args.length}"

/-- `CROSS_SILICON <mode> ...` -> exact `Q` evaluation of Module 17 (`CrossSiliconCalibration.lean`):
      mode 0: `<epsA> <epsB>` -> `crossSiliconFloor`
      mode 1: `<tauCross> <epsB>` -> `crossSiliconCatchThreshold`
      mode 2: `<c0> <gamma> <ctxLen>` -> `kvContextDivergence` -/
private def evalCrossSilicon (args : List String) : Except String String :=
  match args with
  | ["0", aN, aD, bN, bD] => do
    let epsA ← parseQPair aN aD
    let epsB ← parseQPair bN bD
    .ok (fmtQ (crossSiliconFloor (R := Q) epsA epsB))
  | ["1", tN, tD, bN, bD] => do
    let tauCross ← parseQPair tN tD
    let epsB ← parseQPair bN bD
    .ok (fmtQ (crossSiliconCatchThreshold (R := Q) tauCross epsB))
  | ["2", cN, cD, gN, gD, lN, lD] => do
    let c0 ← parseQPair cN cD
    let gamma ← parseQPair gN gD
    let ctxLen ← parseQPair lN lD
    .ok (fmtQ (kvContextDivergence (R := Q) c0 gamma ctxLen))
  | _ => .error s!"cross_silicon_args:{args.length}"

private def parseQPairList : List String → Except String (List Q)
  | [] => .ok []
  | nS :: dS :: rest => do
    let q ← parseQPair nS dS
    let qs ← parseQPairList rest
    .ok (q :: qs)
  | _ => .error "qpair_odd"

/-- `STREAM_VLM <mode> ...` -> exact `Q` evaluation of Module 18 (`StreamAndVisionIntegrity.lean`):
      mode 0: `<d1N> <d1D> ...` -> `streamL1Diff`
      mode 1: `<dVisN> <dVisD> <dTxtN> <dTxtD>` -> `vlmTotalDivergence`
      mode 2: `<wN> <wD> <eVisN> <eVisD> <eTxtN> <eTxtD>` -> `vlmFusedEValue`
      mode 3: `<n> <epsN> <epsD>` -> `receiptCumulativeBound` -/
private def evalStreamVLM (args : List String) : Except String String :=
  match args with
  | "0" :: rest => do
    let ds ← parseQPairList rest
    .ok (fmtQ (streamL1Diff (R := Q) ds))
  | ["1", vN, vD, tN, tD] => do
    let dVis ← parseQPair vN vD
    let dTxt ← parseQPair tN tD
    .ok (fmtQ (vlmTotalDivergence (R := Q) dVis dTxt))
  | ["2", wN, wD, vN, vD, tN, tD] => do
    let w ← parseQPair wN wD
    let eVis ← parseQPair vN vD
    let eTxt ← parseQPair tN tD
    .ok (fmtQ (vlmFusedEValue (R := Q) w eVis eTxt))
  | ["3", nS, eN, eD] => do
    let n ← parseNatStrict nS
    let epsTok ← parseQPair eN eD
    .ok (fmtQ (receiptCumulativeBound (R := Q) n epsTok))
  | _ => .error s!"stream_vlm_args:{args.length}"

/-- `ANTI_CARTEL <mode> ...` -> exact `Q` evaluation of Module 19 (`AntiCartelDiversity.lean`):
      mode 0: `<rawStake> <cap>` -> `cappedStakeWeight`
      mode 1: `<p>` -> `twoRoundCartelCaptureProb`
      mode 2: `<gain> <pWatch> <sCartel>` -> `cartelFraudEV`
      mode 3: `<dBase> <dDown>` -> `vlmDownscaleError` -/
private def evalAntiCartel (args : List String) : Except String String :=
  match args with
  | ["0", rN, rD, cN, cD] => do
    let rawS ← parseQPair rN rD
    let cap ← parseQPair cN cD
    .ok (fmtQ (cappedStakeWeight (R := Q) rawS cap))
  | ["1", pN, pD] => do
    let p ← parseQPair pN pD
    .ok (fmtQ (twoRoundCartelCaptureProb (R := Q) p))
  | ["2", gN, gD, wN, wD, sN, sD] => do
    let gain ← parseQPair gN gD
    let pWatch ← parseQPair wN wD
    let sCartel ← parseQPair sN sD
    .ok (fmtQ (cartelFraudEV (R := Q) gain pWatch sCartel))
  | ["3", bN, bD, dN, dD] => do
    let dBase ← parseQPair bN bD
    let dDown ← parseQPair dN dD
    .ok (fmtQ (vlmDownscaleError (R := Q) dBase dDown))
  | _ => .error s!"anti_cartel_args:{args.length}"

/-- `APPEAL_CACHE <mode> ...` -> exact `Q` evaluation of Module 20 (`PublicAppealAndPrefixCache.lean`):
      mode 0: `<pW> <m>` -> `publicAppealCatchProb`
      mode 1: `<gain> <pAppeal> <sDissent> <k>` -> `cartelKColluderEV` -/
private def evalAppealCache (args : List String) : Except String String :=
  match args with
  | ["0", pN, pD, mS] => do
    let pW ← parseQPair pN pD
    let m ← parseNatStrict mS
    .ok (fmtQ (publicAppealCatchProb (R := Q) pW m))
  | ["1", gN, gD, pN, pD, sN, sD, kS] => do
    let gain ← parseQPair gN gD
    let pApp ← parseQPair pN pD
    let sDis ← parseQPair sN sD
    let k ← parseNatStrict kS
    .ok (fmtQ (cartelKColluderEV (R := Q) gain pApp sDis k))
  | _ => .error s!"appeal_cache_args:{args.length}"

/-- `INPUT_SAFE <mode> ...` -> exact `Q` evaluation of Module 21 (`InputSafetyAndReplayIdempotency.lean`):
      mode 0: `<tau> <isFinite:0|1> <v>` -> `failClosedExceeds` (`1/1` = true, `0/1` = false)
      mode 1: `<isPending:0|1> <assigned> <caller> <arbReady:0|1>` -> `(settleAuditTransition).isPending` (`1/1` | `0/1`)
      mode 2: `<appealed:0|1> <stake> <r1> <r2>` -> `(applyAppealOnce (applyAppealOnce st r1 0) r2 0).providerStake` -/
private def evalInputSafe (args : List String) : Except String String :=
  match args with
  | ["0", tN, tD, finS, vN, vD] => do
    let tau ← parseQPair tN tD
    let isFin ← parseNatStrict finS
    let v ← parseQPair vN vD
    let mv : MetricVal Q := if isFin == 0 then .nonFinite else .finite v
    .ok (if failClosedExceeds (R := Q) tau mv then "1/1" else "0/1")
  | ["1", pendS, asgnS, callS, arbS] => do
    let isPend := (← parseNatStrict pendS) != 0
    let asgn ← parseNatStrict asgnS
    let caller ← parseNatStrict callS
    let arbReady := (← parseNatStrict arbS) != 0
    let slot : PendingAuditSlot := { assignedVerifier := asgn, isPending := isPend }
    let nxt := settleAuditTransition slot caller arbReady
    .ok (if nxt.isPending then "1/1" else "0/1")
  | ["2", appS, stN, stD, r1N, r1D, r2N, r2D] => do
    let appealed := (← parseNatStrict appS) != 0
    let stake ← parseQPair stN stD
    let r1 ← parseQPair r1N r1D
    let r2 ← parseQPair r2N r2D
    let st0 : AppealLedger Q := { appealed := appealed, providerStake := stake, cartelSlashed := (0 : Q), treasury := (0 : Q) }
    let st2 := applyAppealOnce (applyAppealOnce st0 r1 (0 : Q)) r2 (0 : Q)
    .ok (fmtQ st2.providerStake)
  | _ => .error s!"input_safe_args:{args.length}"

/-- `VBD <mode> ...` -> exact `Q` evaluation of Module 22 (`VerifyBeforeDisplay.lean`):
      mode 0: `<p> <vHack>` -> `expectedHackDelivery`
      mode 1: `<p> <s> <vHack>` -> `asyncOneShotAttackerEV`
      mode 2: `<s>` -> `syncVerifyBeforeDisplayEV` -/
private def evalVBD (args : List String) : Except String String :=
  match args with
  | ["0", pN, pD, vN, vD] => do
    let p ← parseQPair pN pD
    let vh ← parseQPair vN vD
    .ok (fmtQ (expectedHackDelivery (R := Q) p vh))
  | ["1", pN, pD, sN, sD, vN, vD] => do
    let p ← parseQPair pN pD
    let s ← parseQPair sN sD
    let vh ← parseQPair vN vD
    .ok (fmtQ (asyncOneShotAttackerEV (R := Q) p s vh))
  | ["2", sN, sD] => do
    let s ← parseQPair sN sD
    .ok (fmtQ (syncVerifyBeforeDisplayEV (R := Q) s))
  | _ => .error s!"vbd_args:{args.length}"

/-- `GASLIGHT <mode> ...` -> exact `Q` evaluation of Module 23 (`GaslightingDefense.lean`):
      mode 0: `<k> <r1..rk>` -> `sumRegrets`
      mode 1: `<k> <r1..rk>` -> `maxRegret`
      mode 2: `<tauP> <tauS> <k> <r1..rk>` -> `dualGateBlocks` (`1/1` or `0/1`)
      mode 3: `<k> <tauP>` -> `natScale k tauP` -/
private def evalGaslight (args : List String) : Except String String :=
  match args with
  | "0" :: kS :: rest => do
    let k ← parseNatStrict kS
    if rest.length != 2 * k then .error s!"gaslight_m0_arity:{rest.length}"
    else
      let rs ← parseQList rest
      .ok (fmtQ (sumRegrets (R := Q) rs))
  | "1" :: kS :: rest => do
    let k ← parseNatStrict kS
    if rest.length != 2 * k then .error s!"gaslight_m1_arity:{rest.length}"
    else
      let rs ← parseQList rest
      .ok (fmtQ (maxRegret (R := Q) rs))
  | "2" :: tpN :: tpD :: tsN :: tsD :: kS :: rest => do
    let tp ← parseQPair tpN tpD
    let ts ← parseQPair tsN tsD
    let k ← parseNatStrict kS
    if rest.length != 2 * k then .error s!"gaslight_m2_arity:{rest.length}"
    else
      let rs ← parseQList rest
      .ok (if dualGateBlocks (R := Q) tp ts rs then "1/1" else "0/1")
  | ["3", kS, tpN, tpD] => do
    let k ← parseNatStrict kS
    let tp ← parseQPair tpN tpD
    .ok (fmtQ (natScale (R := Q) k tp))
  | _ => .error s!"gaslight_args:{args.length}"

/-- `COMMIT_DELAY <mode> ...` -> exact `Q` evaluation of Module 24 (`CommitDelayCommittee.lean`):
      mode 0: `<p> <k>` -> `grindingCaptureProb`
      mode 1: `<pCap> <sSaved> <sBond>` -> `cartelAppealEV` -/
private def evalCommitDelay (args : List String) : Except String String :=
  match args with
  | ["0", pN, pD, kS] => do
    let p ← parseQPair pN pD
    let k ← parseNatStrict kS
    .ok (fmtQ (grindingCaptureProb (R := Q) p k))
  | ["1", pN, pD, svN, svD, sbN, sbD] => do
    let p ← parseQPair pN pD
    let sv ← parseQPair svN svD
    let sb ← parseQPair sbN sbD
    .ok (fmtQ (cartelAppealEV (R := Q) p sv sb))
  | _ => .error s!"commit_delay_args:{args.length}"

/-- `MOMENT <mode> <k> <t1_n t1_d r1_n r1_d ...>` -> exact `Q` evaluation of Module 25 (`SpatialMomentForensics.lean`):
      mode 0 -> `moment0`, mode 1 -> `moment1`, mode 2 -> `moment2`, mode 3 -> `spatialVarNum` -/
private def evalMoment (args : List String) : Except String String :=
  match args with
  | modeS :: kS :: rest => do
    let mode ← parseNatStrict modeS
    let k ← parseNatStrict kS
    let pts ← parseQPairs4 k rest
    match mode with
    | 0 => .ok (fmtQ (moment0 (R := Q) pts))
    | 1 => .ok (fmtQ (moment1 (R := Q) pts))
    | 2 => .ok (fmtQ (moment2 (R := Q) pts))
    | 3 => .ok (fmtQ (spatialVarNum (R := Q) pts))
    | _ => .error s!"moment_bad_mode:{mode}"
  | _ => .error s!"moment_args:{args.length}"

/-- `DOST <mode> <alphaInv> <w0> <p0> <w1a> <p1> <w1b> <q0> <w2a> <q1> <w2b>` (10 Q pairs)
    -> exact `Q` evaluation of Module 26 (`OptionalStopping.lean`) on a 2-level binary `WealthTree Q`:
      mode 0 -> `hitProb`, mode 1 -> `stoppedAtHit`, mode 2 -> `expectedStopped (depth == 1)` -/
private def evalDost (args : List String) : Except String String :=
  match args with
  | [modeS, aN, aD, w0N, w0D, p0N, p0D, w1aN, w1aD, p1N, p1D, w1bN, w1bD,
     q0N, q0D, w2aN, w2aD, q1N, q1D, w2bN, w2bD] => do
    let mode ← parseNatStrict modeS
    let alphaInv ← parseQPair aN aD
    let w0 ← parseQPair w0N w0D
    let p0 ← parseQPair p0N p0D
    let w1a ← parseQPair w1aN w1aD
    let p1 ← parseQPair p1N p1D
    let w1b ← parseQPair w1bN w1bD
    let q0 ← parseQPair q0N q0D
    let w2a ← parseQPair w2aN w2aD
    let q1 ← parseQPair q1N q1D
    let w2b ← parseQPair w2bN w2bD
    let leftSub : WealthTree Q := .branch w1a [(q0, .leaf w2a), (q1, .leaf w2b)]
    let tree : WealthTree Q := .branch w0 [(p0, leftSub), (p1, .leaf w1b)]
    match mode with
    | 0 => .ok (fmtQ (hitProb (R := Q) alphaInv tree))
    | 1 => .ok (fmtQ (stoppedAtHit (R := Q) alphaInv tree))
    | 2 => .ok (fmtQ (expectedStopped (R := Q) (fun h => h.length == 1) [] tree))
    | _ => .error s!"dost_bad_mode:{mode}"
  | _ => .error s!"dost_args:{args.length}"

/-- `CRYSTAL <mode> ...` -> exact `Q` evaluation of Module 27 (`LogitCrystallography.lean`):
      mode 0 -> `logSoftmaxGap`, mode 1 -> `tempScaledGap`, mode 2 -> `ulpCliffLower`,
      mode 3 -> `ulpCliffUpper`, mode 4 -> `latticeResidualSq` -/
private def evalCrystal (args : List String) : Except String String :=
  match args with
  | ["0", z0N, z0D, ziN, ziD, cN, cD] => do
    let z0 ← parseQPair z0N z0D
    let zi ← parseQPair ziN ziD
    let c ← parseQPair cN cD
    .ok (fmtQ (logSoftmaxGap (R := Q) z0 zi c))
  | ["1", z0N, z0D, ziN, ziD, tN, tD, cN, cD] => do
    let z0 ← parseQPair z0N z0D
    let zi ← parseQPair ziN ziD
    let t ← parseQPair tN tD
    let c ← parseQPair cN cD
    .ok (fmtQ (tempScaledGap (R := Q) z0 zi t c))
  | ["2", bN, bD, dN, dD] => do
    let b ← parseQPair bN bD
    let d ← parseQPair dN dD
    .ok (fmtQ (ulpCliffLower (R := Q) b d))
  | ["3", bN, bD, dN, dD] => do
    let b ← parseQPair bN bD
    let d ← parseQPair dN dD
    .ok (fmtQ (ulpCliffUpper (R := Q) b d))
  | ["4", dN, dD, uN, uD, nN, nD] => do
    let d ← parseQPair dN dD
    let u ← parseQPair uN uD
    let n ← parseQPair nN nD
    .ok (fmtQ (latticeResidualSq (R := Q) d u n))
  | _ => .error s!"crystal_args:{args.length}"

/-- `EXCHANGE <mode> ...` -> exact `Q` evaluation of Module 28 (`ExchangeForensics.lean`):
      mode 0 -> `triangularVar`, mode 1 -> `coupledInOutDiff`, mode 2 -> `settledUsd`,
      mode 3 -> `capHeldUsd`, mode 4 -> `buyerChargeUsd`, mode 5 -> `bytesDiv4PayoutRatio` -/
private def evalExchange (args : List String) : Except String String :=
  match args with
  | ["0", eN, eD] => do
    let eps ← parseQPair eN eD
    .ok (fmtQ (triangularVar (R := Q) eps))
  | ["1", sN, sD, iN, iD, oN, oD] => do
    let s ← parseQPair sN sD
    let rIn ← parseQPair iN iD
    let rOut ← parseQPair oN oD
    .ok (fmtQ (coupledInOutDiff (R := Q) s rIn rOut))
  | ["2", aN, aD, cN, cD] => do
    let act ← parseQPair aN aD
    let cap ← parseQPair cN cD
    .ok (fmtQ (settledUsd (R := Q) act cap))
  | ["3", aN, aD, cN, cD] => do
    let act ← parseQPair aN aD
    let cap ← parseQPair cN cD
    .ok (fmtQ (capHeldUsd (R := Q) act cap))
  | ["4", aN, aD, cN, cD, fN, fD] => do
    let act ← parseQPair aN aD
    let cap ← parseQPair cN cD
    let fee ← parseQPair fN fD
    .ok (fmtQ (buyerChargeUsd (R := Q) act cap fee))
  | ["5", bN, bD, tN, tD] => do
    let b ← parseQPair bN bD
    let t ← parseQPair tN tD
    .ok (fmtQ (bytesDiv4PayoutRatio (R := Q) b t))
  | _ => .error s!"exchange_args:{args.length}"

/-- `FSM <k> <shift_bits> <r1..rk_bits> <w1..wk_bits>` -> exact IEEE-754 `conditional_fsm_wgap`. -/
private def parseFloatList : List String → Except String (List Float)
  | [] => .ok []
  | s :: rest => do
    let v ← parseFloatBitsStrict s
    let vs ← parseFloatList rest
    .ok (v :: vs)

private def evalFSM (args : List String) : Except String String :=
  match args with
  | kS :: shiftS :: rest => do
    let k ← parseNatStrict kS
    if k == 0 then .error "fsm_zero_k"
    else if rest.length != 2 * k then .error s!"fsm_arity:need={2 * k},got={rest.length}"
    else
      let shift ← parseFloatBitsStrict shiftS
      let rLps ← parseFloatList (rest.take k)
      let wBase ← parseFloatList (rest.drop k)
      let wLps := wBase.map (fun v => v - shift)
      let logSumExp (l : List Float) : Float :=
        match l with
        | [] => 0.0
        | h :: t =>
          let m := t.foldl (fun a b => if b > a then b else a) h
          let s := l.foldl (fun acc v => acc + Float.exp (v - m)) 0.0
          m + Float.log s
      let zr := logSumExp rLps
      let zw := logSumExp wLps
      let rCond := rLps.map (fun v => v - zr)
      let wCond := wLps.map (fun v => v - zw)
      let wgap := (List.zipWith (fun rc wc => Float.exp rc * Float.abs (wc - rc)) rCond wCond).foldl (· + ·) 0.0
      .ok (fmtFloat wgap)
  | _ => .error s!"fsm_short:{args.length}"

private def handleLine (line : String) : String :=
  let parts := line.trimAscii.toString.splitOn " " |>.filter (fun s => !s.isEmpty)
  let res : Except String String :=
    match parts with
    | "BET"  :: rest => evalBet rest
    | "CP"   :: rest => evalCP rest
    | "ENV"  :: rest => evalEnv rest
    | "PIT"  :: rest => evalPIT rest
    | "GATE" :: rest => evalGate rest
    | "HOLM"   :: rest => evalHolm rest
    | "PEER"   :: rest => evalPeer rest
    | "SMOOTH" :: rest => evalSmooth rest
    | "SPEC"   :: rest => evalSpec rest
    | "FUSE3"  :: rest => evalFuse3 rest
    | "ARGMAX" :: rest => evalArgmax rest
    | "ECON"     :: rest => evalEcon rest
    | "PEER_REF"      :: rest => evalPeerRef rest
    | "ANALYTIC"      :: rest => evalAnalytic rest
    | "CROSS_SILICON" :: rest => evalCrossSilicon rest
    | "STREAM_VLM"    :: rest => evalStreamVLM rest
    | "ANTI_CARTEL"   :: rest => evalAntiCartel rest
    | "APPEAL_CACHE"  :: rest => evalAppealCache rest
    | "INPUT_SAFE"    :: rest => evalInputSafe rest
    | "VBD"           :: rest => evalVBD rest
    | "GASLIGHT"      :: rest => evalGaslight rest
    | "COMMIT_DELAY"  :: rest => evalCommitDelay rest
    | "MOMENT"        :: rest => evalMoment rest
    | "DOST"          :: rest => evalDost rest
    | "CRYSTAL"       :: rest => evalCrystal rest
    | "EXCHANGE"      :: rest => evalExchange rest
    | "FSM"           :: rest => evalFSM rest
    | cmd    :: _    => .error s!"unknown_cmd:{cmd}"
    | []             => .error "empty_line"
  match res with
  | .ok s => s
  | .error msg => s!"ERR:{msg}"

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let content ← stdin.readToEnd
  for line in content.splitOn "\n" do
    if !line.trimAscii.toString.isEmpty then
      stdout.putStrLn (handleLine line)
  stdout.flush
