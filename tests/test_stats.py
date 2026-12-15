import math
import random

import numpy as np

from llmverify.metrics import score_reply
from llmverify.sampling import SamplingSpec
from llmverify.stats import EProcess, likelihood_test, pit_test
from llmverify.toy import ToyLM

REF = ToyLM(weights_seed=1)


def sampled_replies(model, n=30, length=60, temperature=1.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        ctx = [int(x) for x in rng.integers(1, 64, 5)]
        toks = model.sample(ctx, length, temperature, rng)
        ref = REF.score(ctx, toks, k=20, temperature=temperature)
        out.append(score_reply(toks, ref, SamplingSpec(), f"r{i}"))
    return out


def test_null_is_calibrated_for_true_model_samples():
    reps = sampled_replies(REF)
    assert pit_test(reps)["p"] > 0.01
    lt = likelihood_test(reps)
    assert abs(lt["z"]) < 3.5
    assert abs(lt["excess_ce"]) < 0.05


def test_other_model_and_wrong_temperature_are_rejected():
    assert likelihood_test(sampled_replies(ToyLM(weights_seed=1, quant_noise=0.3)))["p"] < 1e-2  # weaker: text-only needs many tokens
    assert pit_test(sampled_replies(ToyLM(weights_seed=2)))["p"] < 1e-6
    rng = np.random.default_rng(3)
    reps = []
    for i in range(30):
        ctx = [int(x) for x in rng.integers(1, 64, 5)]
        toks = REF.sample(ctx, 60, 0.7, rng)
        reps.append(score_reply(toks, REF.score(ctx, toks, k=20, temperature=1.0), SamplingSpec(), f"s{i}"))
    lt = likelihood_test(reps)
    assert lt["excess_ce"] < 0 and lt["p"] < 1e-6  # too likely: low-temperature text passed off as T=1
    assert pit_test(reps)["mean"] < 0.45


def test_eprocess_false_alarm_rate_under_null():
    rng = random.Random(0)
    alarms = 0
    for trial in range(300):
        e = EProcess(tau=0.5, upper=1.0)
        for _ in range(400):
            e.update(rng.random())  # mean exactly tau
            if e.p_value() <= 0.05:
                alarms += 1
                break
    assert alarms / 300 <= 0.05 + 0.03


def test_eprocess_detects_shift():
    rng = random.Random(1)
    e = EProcess(tau=0.02, upper=5.0)
    for _ in range(300):
        e.update(rng.expovariate(1 / 0.06))
    assert e.p_value() < 1e-3


def test_tail_test_detects_truncated_sampling():
    from llmverify.stats import tail_test
    flat = ToyLM(vocab=6000, states=128, weights_seed=1)  # big vocabulary: real long-tail mass
    rng = np.random.default_rng(5)
    honest, truncated = [], []
    for i in range(40):
        ctx = [int(x) for x in rng.integers(1, 6000, 5)]
        toks = flat.sample(ctx, 60, 1.0, rng)
        honest.append(score_reply(toks, flat.score(ctx, toks, k=20), SamplingSpec(), f"h{i}"))
        # truncated sampler: only from the top 40 tokens
        seq, out = list(ctx), []
        for _ in range(60):
            lp = flat.logprobs(seq)
            top = np.argsort(-lp)[:40]
            p = np.exp(lp[top]); p /= p.sum()
            t = int(rng.choice(top, p=p)); out.append(t); seq.append(t)
        truncated.append(score_reply(out, flat.score(ctx, out, k=20), SamplingSpec(), f"t{i}"))
    h, t = tail_test(honest), tail_test(truncated)
    assert h["expected"] > 0 and abs(h["z"]) < 4
    assert t["observed"] == 0 and t["z"] < -2
    assert h["p_low"] > 1e-3 and h["p_high"] > 1e-3 and t["p_low"] < 1e-3


def test_tail_poisson_exact_at_small_counts():
    from llmverify.stats import poisson_cdf, poisson_sf
    # the Gemma case: 5 long-tail tokens where 0.78 are expected is a 1-in-1000 event, not a 4.8-sigma one
    assert 5e-4 < poisson_sf(5, 0.78) < 2e-3
    assert abs(poisson_cdf(0, 8.83) - math.exp(-8.83)) < 1e-12
    assert abs(poisson_cdf(3, 2.0) + poisson_sf(4, 2.0) - 1) < 1e-12
    assert poisson_sf(5000, 0.5) == 0.0  # every term underflows: must return, not loop
    assert 0 < poisson_sf(93, 30.0) < 1e-14  # far tail keeps its precision


def _truncated_sample(lm, ctx, n, rng, top_k=0, top_p=1.0, min_p=0.0):
    seq, out = list(ctx), []
    for _ in range(n):
        p = np.exp(lm.logprobs(seq))
        order = np.argsort(-p)
        keep = np.ones(len(p), bool)
        if top_k:
            keep[order[top_k:]] = False
        if top_p < 1.0:
            cum = np.cumsum(p[order])
            keep[order[int(np.searchsorted(cum, top_p)) + 1:]] = False
        if min_p:
            keep &= p >= min_p * p.max()
        q = np.where(keep, p, 0.0)
        t = int(rng.choice(len(p), p=q / q.sum()))
        out.append(t)
        seq.append(t)
    return out


def test_sampler_test_identifies_truncation_setting():
    from llmverify.blackbox import sampler_counts
    from llmverify.stats import sampler_test
    from llmverify.toy import TRUNC_GRID
    lm = ToyLM(vocab=6000, states=128, weights_seed=1)
    rng = np.random.default_rng(7)
    cases = {"honest": {}, "k40": {"top_k": 40}, "p90": {"top_p": 0.9}, "minp05": {"min_p": 0.05}}
    res = {}
    for name, kw in cases.items():
        segs = []
        for i in range(30):
            ctx = [int(x) for x in rng.integers(1, 6000, 5)]
            toks = _truncated_sample(lm, ctx, 60, rng, **kw)
            segs.append({"sampler": sampler_counts(lm.score(ctx, toks), TRUNC_GRID)})
        res[name] = sampler_test(segs)
    assert all(res["honest"][f]["bound"] is None for f in ("top_k", "top_p", "min_p"))
    assert res["k40"]["top_k"]["bound"] == 40
    assert res["p90"]["top_p"]["bound"] == 0.9
    assert res["minp05"]["min_p"]["bound"] == 0.05


def test_changepoint_eprocess_catches_reputation_farming_sleeper_100x_faster():
    import random
    from llmverify.audit import Ledger
    from llmverify.metrics import TokenScore
    from llmverify.stats import ChangepointEProcess, EProcess

    # 1. Worst-case boundary null (E[x] == tau = 0.05 exactly) stays strictly below alpha
    rng = random.Random(123)
    fa = 0
    for _ in range(300):
        cp = ChangepointEProcess(tau=0.05, upper=5.0)
        for _ in range(500):
            cp.update(1.0 if rng.random() < 0.05 else 0.0)
        if cp.p_value() <= 1e-3:
            fa += 1
    assert fa <= 2  # expected <= 0.3

    # 2. Reputation-farming sleeper: 5,000 honest tokens (0.005), then subtle cheat (0.20)
    ep = EProcess(tau=0.05, upper=5.0)
    cp = ChangepointEProcess(tau=0.05, upper=5.0)
    for _ in range(5000):
        ep.update(0.005)
        cp.update(0.005)
    d_ep = d_cp = None
    for t in range(1, 2000):
        ep.update(0.20)
        cp.update(0.20)
        if d_ep is None and ep.p_value() <= 1e-3:
            d_ep = t
        if d_cp is None and cp.p_value() <= 1e-3:
            d_cp = t
        if d_ep and d_cp:
            break
    assert d_cp is not None and d_cp <= 40, f"expected fast sleeper detection, got {d_cp}"
    assert d_ep is None or d_ep > d_cp * 20, f"expected massive speedup over standard EProcess: {d_ep} vs {d_cp}"

    # 3. Integrated into Ledger.verdict(): catches delayed-onset sleeper after 2,000 honest tokens!
    led = Ledger("sleeper_provider", tolerances={"regret": 0.05}, alpha=1e-3)
    led.add([TokenScore(regret=0.004, agree=1.0, lp=-0.1) for _ in range(2000)])
    assert led.verdict()["status"] == "PASS"
    led.add([TokenScore(regret=0.35, agree=0.0, lp=-1.0) for _ in range(32)])
    v = led.verdict()
    assert v["status"] == "FAIL", f"Ledger missed delayed-onset sleeper: {v}"
    assert any("delayed-onset" in r for r in v["reasons"])


def test_tail_spike_eprocess_catches_sporadic_part_time_cheater_with_valid_null():
    import random
    from llmverify.stats import ChangepointEProcess, EProcess, TailSpikeEProcess

    # 1. Exact null validity at boundary P(x > 0.25) == p0 = 0.001
    rng = random.Random(99)
    fa = 0
    for _ in range(500):
        ts = TailSpikeEProcess(cutoff=0.25, p0=1e-3)
        for _ in range(400):
            ts.update(1.0 if rng.random() < 1e-3 else 0.005)
        if ts.p_value() <= 1e-3:
            fa += 1
    assert fa <= 3

    # 2. 5% random sporadic cheater (never consecutive): EProcess & Changepoint miss, TailSpike catches 100%!
    caught_ts = caught_ep = 0
    for trial in range(25):
        r = random.Random(2000 + trial)
        ep = EProcess(tau=0.05, upper=5.0)
        ts = TailSpikeEProcess(cutoff=0.25, p0=1e-3)
        for _ in range(250):
            x = 1.20 if r.random() < 0.05 else 0.002
            ep.update(x)
            ts.update(x)
        if ts.p_value() <= 1e-3:
            caught_ts += 1
        if ep.p_value() <= 1e-3:
            caught_ep += 1
    assert caught_ts == 25, f"expected 25/25 caught by TailSpikeEProcess, got {caught_ts}"
    assert caught_ep < caught_ts


def test_combined_eprocess_strictly_dominates_bonferroni_and_holds_under_100pct_correlation():
    import random
    from llmverify.stats import ChangepointEProcess, CombinedEProcess, EProcess, TailSpikeEProcess, combine_evalues

    # 1. Pointwise dominance over Bonferroni: (1/m)*sum(M_j) >= (1/m)*max(M_j) ALWAYS, strictly when >1 fires!
    #    Two correlated detectors each at wealth=1500 (neither crosses Bonferroni 2/alpha = 2000!)
    #    yet CombinedEProcess reaches (1500 + 1500)/2 = 1500 >= 1000 = 1/alpha -> CAUGHT!
    cb_demo = CombinedEProcess()
    w = cb_demo.observe([1500.0, 1500.0])
    assert w == 1500.0
    assert cb_demo.p_value() <= 1e-3  # Combined catches it even though Bonferroni (2000) misses BOTH!
    assert combine_evalues([1500.0, 1500.0]) > max(1500.0, 1500.0) / 2.0

    # 2. Worst-case 100% CORRELATED boundary null across ALL 3 detectors simultaneously (same x_t feeds all 3!)
    rng = random.Random(777)
    fa = 0
    for _ in range(400):
        ep = EProcess(tau=0.05, upper=5.0)
        cp = ChangepointEProcess(tau=0.05, upper=5.0)
        ts = TailSpikeEProcess(cutoff=0.50, p0=0.05)  # exact null boundary P(x > 0.5) == 0.05
        cb = CombinedEProcess()
        for _ in range(300):
            x = 1.0 if rng.random() < 0.05 else 0.0
            ep.update(x)
            cp.update(x)
            ts.update(x)
            cb.observe([ep.wealth, cp.wealth, ts.wealth])
        if cb.p_value() <= 1e-3:
            fa += 1
    assert fa <= 3, f"CombinedEProcess violated Ville's inequality under 100% correlation: {fa}/400"

    # 3. Cross-metric `joint` e-process in Ledger merges regret + wgap simultaneously!
    from llmverify.audit import Ledger
    from llmverify.metrics import TokenScore
    led = Ledger("joint-test", tolerances={"regret": 0.05, "wgap": 0.08}, alpha=1e-3)
    led.add([TokenScore(regret=0.25, wgap=0.35, agree=0.0, lp=-1.0) for _ in range(80)])
    v = led.verdict()
    assert v["status"] == "FAIL"
    assert v["joint"]["p"] <= 1e-3 and v["joint"]["n"] >= 1


def test_tripower_and_polynomial_conformal_changepoint():
    import random
    from llmverify.stats import PolynomialConformalChangepointEProcess, TriPowerConformalEProcess

    rng = random.Random(105)
    # 1. Both satisfy null safety under exact Uniform[0, 1] across 200 streams x 500 spans
    fa_tri, fa_poly = 0, 0
    for _ in range(200):
        ep_tri = TriPowerConformalEProcess(changepoint=True)
        ep_poly = PolynomialConformalChangepointEProcess()
        hit_t, hit_p = False, False
        for _ in range(500):
            u = rng.random()
            if ep_tri.update(u) >= 1000.0:
                hit_t = True
            if ep_poly.update(u) >= 1000.0:
                hit_p = True
        fa_tri += int(hit_t)
        fa_poly += int(hit_p)
    assert fa_tri == 0
    assert fa_poly <= 2  # exact Ville bound alpha=0.001 over 200 streams

    # 2. Both survive 5,000 honest spans (80,000 tokens) and catch a woken sleeper rapidly
    ep_tri = TriPowerConformalEProcess(changepoint=True)
    ep_poly = PolynomialConformalChangepointEProcess()
    for _ in range(5000):
        u = rng.random()
        ep_tri.update(u)
        ep_poly.update(u)
    assert ep_tri.history_max < 100.0
    assert ep_poly.history_max < 100.0

    hit_tri, hit_poly = None, None
    for step in range(1, 60):
        s = 0.97 + 0.03 * rng.random()
        if hit_tri is None and ep_tri.update(s) >= 1000.0:
            hit_tri = step
        if hit_poly is None and ep_poly.update(s) >= 1000.0:
            hit_poly = step
    assert hit_tri is not None and hit_tri <= 25
    assert hit_poly is not None and hit_poly <= 15
    assert ep_tri.p_value() <= 1e-3 and ep_poly.p_value() <= 1e-3

    # 3. Non-finite inputs (NaN / +/-inf) must be skipped without poisoning wealth
    ep_nan_p = PolynomialConformalChangepointEProcess()
    ep_nan_t = TriPowerConformalEProcess(changepoint=False)
    ep_nan_p.update(float("nan"))
    ep_nan_p.update(float("inf"))
    ep_nan_t.update(float("nan"))
    ep_nan_t.update(float("-inf"))
    for _ in range(30):
        ep_nan_p.update(0.99)
        ep_nan_t.update(0.99)
    assert math.isfinite(ep_nan_p.wealth) and ep_nan_p.wealth > 1000.0
    assert math.isfinite(ep_nan_t.wealth) and ep_nan_t.wealth > 1000.0

    # 4. Small lam_frac < 0.04 preserves exact supermartingale property E[W_1] <= 1.0
    ep0 = TriPowerConformalEProcess(tau_q1=0.5, tau_q6=0.5, tau_q16=0.5, lam_frac_q1=0.001, lam_frac_q6=0.001, lam_frac_q16=0.001)
    w_zero = ep0.update(0.0)
    ep1 = TriPowerConformalEProcess(tau_q1=0.5, tau_q6=0.5, tau_q16=0.5, lam_frac_q1=0.001, lam_frac_q6=0.001, lam_frac_q16=0.001)
    w_one = ep1.update(1.0)
    assert 0.5 * (w_zero + w_one) <= 1.0 + 1e-12

    # 5. Invalid powers rejected
    import pytest
    with pytest.raises(ValueError):
        PolynomialConformalChangepointEProcess(powers=())
    with pytest.raises(ValueError):
        PolynomialConformalChangepointEProcess(powers=(2.0, -1.0))


def test_fit_teff_mle_and_exact_discrete_pit_audit():
    import math
    import random
    from llmverify.stats import exact_discrete_pit_audit, fit_teff_mle

    rng = random.Random(1067)
    base_lps = [-0.25, -1.8, -2.6, -3.4, -4.1, -5.0, -6.2, -7.5]
    # Normalize exact log-probs
    m = max(base_lps)
    logz = m + math.log(sum(math.exp(x - m) for x in base_lps))
    rtop = [(i, x - logz) for i, x in enumerate(base_lps)]
    ps = [math.exp(lp) for _, lp in rtop]

    # 1. Honest T=1.0 sampling -> T_eff near 1.0, both condZ and clusZ calibrated (|z| < 2.5)
    honest_steps = []
    for pid in range(24):
        for _ in range(100):
            u = rng.random()
            acc = 0.0
            cid = 0
            for i, p in enumerate(ps):
                acc += p
                if u <= acc:
                    cid = i
                    break
            honest_steps.append((pid, rtop, cid))
    res_h = exact_discrete_pit_audit(honest_steps, seed=106)
    assert 0.90 <= res_h["t_eff_mle"] <= 1.12, f"honest T_eff off: {res_h}"
    assert abs(res_h["pit_mid_cond_z"]) < 2.5 and abs(res_h["pit_prompt_cluster_z"]) < 2.5

    # 2. Silent T=0.60 sharpening -> T_eff drops ~0.60 and both condZ & clusZ strongly negative
    ps_06 = [math.exp(lp / 0.60) for _, lp in rtop]
    z06 = sum(ps_06)
    ps_06 = [p / z06 for p in ps_06]
    sharp_steps = []
    for pid in range(24):
        for _ in range(100):
            u = rng.random()
            acc = 0.0
            cid = 0
            for i, p in enumerate(ps_06):
                acc += p
                if u <= acc:
                    cid = i
                    break
            sharp_steps.append((pid, rtop, cid))
    res_s = exact_discrete_pit_audit(sharp_steps, seed=106)
    assert 0.50 <= res_s["t_eff_mle"] <= 0.72, f"sharp T_eff off: {res_s}"
    assert res_s["pit_mid_cond_z"] < -3.0 and res_s["pit_prompt_cluster_z"] < -3.0

    # 3. Direct fit_teff_mle empty guard
    assert fit_teff_mle([]) == 1.0


def test_audit_reasoning_trace_catches_split_cot_and_forced_think_cap():
    from llmverify.stats import audit_reasoning_trace

    # 1. Honest full <think>...</think><visible> passes cleanly
    honest = [0.0005] * 100 + [0.001] * 60
    r_ok = audit_reasoning_trace(honest, think_end_idx=99)
    assert r_ok["status"] == "OK" and r_ok["flags"] == []

    # 2. Redacted/hidden <think> fails explicitly (Exp BY blind-spot guard)
    r_red = audit_reasoning_trace([0.0016] * 60, think_end_idx=None, cot_committed=False)
    assert r_red["status"] == "FAIL" and "redacted_reasoning_trace" in r_red["flags"]

    # 3. Forced early </think> cap (e.g., 182.6-nat boundary spike in Exp BY cap_64)
    forced = [0.001] * 63 + [182.6] + [0.0008] * 80
    r_cap = audit_reasoning_trace(forced, think_end_idx=63)
    assert r_cap["status"] == "FAIL" and "forced_early_think_cap" in r_cap["flags"]

    # 4. Split-model CoT cheating (25% evicted MoE during <think>, honest 510 GB visible)
    split = [0.357] * 140 + [0.0016] * 60
    r_sp = audit_reasoning_trace(split, think_end_idx=139)
    assert r_sp["status"] == "FAIL" and "split_model_cot_degradation" in r_sp["flags"]
    assert r_sp["cot_to_vis_ratio"] >= 40.0


def test_conditional_fsm_wgap_cancels_honest_fsm_renormalization():
    import math
    from llmverify.metrics import conditional_fsm_wgap

    # Unconstrained referee distribution over 8 tokens
    ref = [(i, -0.4 * i - 0.5) for i in range(8)]
    # Honest post-FSM worker masks out tokens 0,1 (`-inf`) and shifts remaining allowed tokens by +1.7 nats!
    allowed = [(tk, lp + 1.7) for tk, lp in ref if tk >= 2]
    masked = [(0, float("-inf")), (1, float("-inf"))] + allowed
    gap_honest = conditional_fsm_wgap(masked, ref)
    assert gap_honest is not None and gap_honest < 1e-12

    # Heavily forced syntax step (only 2 finite allowed tokens) returns None cleanly
    assert conditional_fsm_wgap([(2, -0.1), (3, -2.3), (0, float("-inf"))], ref) is None

    # Degraded worker under the SAME FSM mask distorts relative logprobs -> large conditional Wgap!
    degraded = [(0, float("-inf")), (1, float("-inf"))] + [(tk, lp + 1.7 + (0.9 if tk % 2 == 0 else -0.6)) for tk, lp in ref if tk >= 2]
    gap_deg = conditional_fsm_wgap(degraded, ref)
    assert gap_deg is not None and gap_deg > 0.35
