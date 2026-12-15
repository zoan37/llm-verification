"""Statistics for turning per-token scores into verdicts.

Three kinds of test, from most to least assumption-free:

1. PIT uniformity (`pit_test`). If a reply's tokens were sampled from the reference distribution at the
   requested temperature, their randomized PIT values are i.i.d. uniform on [0, 1] (Rosenblatt 1952,
   Diebold et al. 1998), whatever the distributions look like. No honest calibration data is needed for the
   null. Valid only for sampled replies whose sampler is known (temperature 1, no top-p/top-k truncation).
2. Likelihood (`likelihood_test`). Under the same null, sum(log p(x_t) + H_t) is a martingale with known
   conditional variance; its z-score is asymptotically normal. The mean `-ce_dev` is the excess cross-entropy
   in nats per token, an effect size. Caveat, measured: at temperature 1 / top_p 1 about 1% of honest samples
   come from the vocabulary's long tail (each token p < 1e-4, but there are ~10^5 of them), contributing rare
   terms of -10 to -20 nats. The sum converges slowly and is left-skewed, so at ~10^4 tokens its z-score and the
   reply-bootstrap CI overstate significance; known-honest runs scatter by about +-0.02 nats/token. Treat the
   PIT test (bounded, robust) as primary and excess CE as an effect size compared against honest references.
3. Tolerance tests (`tolerance_eprocess`, `Calibration`). Honest providers never match a reference exactly
   (different hardware, kernels, FP8 weights), so with enough tokens tests 1-2 reject everyone. The question
   that matters is "is the gap bigger than honest noise?". That needs a tolerance measured on honest machines,
   and the verdict is only as good as that measurement.

All CIs bootstrap over replies (clusters), not tokens: tokens within one reply are correlated.
"""

from __future__ import annotations

import math
import random
import secrets
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .metrics import TokenScore


def _vals(reply: Sequence[Optional[TokenScore]], name: str) -> List[float]:
    return [v for v in (s.get(name) for s in reply if s is not None) if v is not None]


def cluster_bootstrap_mean(replies: Sequence[Sequence[Optional[TokenScore]]], name: str, n_boot: int = 2000,
                           level: float = 0.95, seed: int = 0) -> Dict[str, Optional[float]]:
    """Token-weighted mean of `name` with a percentile CI from resampling whole replies."""
    sums = [(sum(v), len(v)) for v in (_vals(r, name) for r in replies) if v]
    if not sums:
        return {"mean": None, "lo": None, "hi": None, "n_tokens": 0, "n_replies": 0}
    tot, cnt = sum(s for s, _ in sums), sum(c for _, c in sums)
    if len(sums) < 3:
        return {"mean": tot / cnt, "lo": None, "hi": None, "n_tokens": cnt, "n_replies": len(sums)}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        pick = [sums[rng.randrange(len(sums))] for _ in sums]
        c = sum(x[1] for x in pick)
        boots.append(sum(x[0] for x in pick) / c)
    boots.sort()
    a = (1 - level) / 2
    return {"mean": tot / cnt, "lo": boots[int(a * n_boot)], "hi": boots[min(n_boot - 1, int((1 - a) * n_boot))],
            "n_tokens": cnt, "n_replies": len(sums)}


def normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def likelihood_test(replies: Sequence[Sequence[Optional[TokenScore]]]) -> Dict[str, Optional[float]]:
    """Two-sided test of "tokens were sampled from the reference". Returns z, p, and excess cross-entropy
    (nats/token; > 0 means the text fits the reference worse than its own samples would, < 0 means better,
    e.g. greedy or low-temperature output passed off as temperature-1 sampling)."""
    devs = [s for r in replies for s in r if s is not None and s.ce_dev is not None and s.var_lp is not None]
    if not devs:
        return {"z": None, "p": None, "excess_ce": None, "n_tokens": 0}
    tot = sum(s.ce_dev for s in devs)
    var = sum(s.var_lp for s in devs)
    z = tot / math.sqrt(var) if var > 0 else 0.0
    ci = cluster_bootstrap_mean(replies, "ce_dev")
    return {"z": z, "p": 2 * normal_sf(abs(z)), "excess_ce": -tot / len(devs),
            "excess_ce_lo": None if ci["hi"] is None else -ci["hi"],
            "excess_ce_hi": None if ci["lo"] is None else -ci["lo"], "n_tokens": len(devs)}


def effective_temperature(
    replies: Sequence[Sequence[Optional[TokenScore]]],
    requested: float = 1.0,
) -> Dict[str, Optional[float]]:
    """Estimate an endpoint's effective sampling temperature `T_eff` from referee log-probabilities.

    By the exponential-family cumulant identity for p_beta(x) proportional to p_1(x)^beta
    (where beta = requested / T_eff), around beta = 1:
        E_beta[log p_1(x) + H_1] = (beta - 1) * Var_1(log p_1(x)) + O((beta - 1)^2).
    Using the referee's exact per-position `ce_dev = log p_1(x) + H_1` and `var_lp = Var_1(log p_1(x))`,
    the one-step Fisher-scoring MLE is:
        beta_hat = 1 + sum(ce_dev) / sum(var_lp),   SE(beta_hat) = 1 / sqrt(sum(var_lp)),
        T_eff    = requested / beta_hat.

    Honest same-weights endpoints sit at T_eff ~= requested (z ~= 0). Silently lower temperatures or
    aggressive top-k/top-p/min-p truncation pull T_eff < requested (z > 0), while silent higher
    temperatures, heavy quantization, or model swaps push T_eff > requested (z < 0).
    """
    devs = [s for r in replies for s in r if s is not None and s.ce_dev is not None and s.var_lp is not None]
    if not devs:
        return {"t_eff": None, "lo": None, "hi": None, "beta": None, "z": None, "n_tokens": 0}
    tot = sum(s.ce_dev for s in devs)
    var = sum(s.var_lp for s in devs)
    if var <= 0:
        return {"t_eff": None, "lo": None, "hi": None, "beta": None, "z": 0.0, "n_tokens": len(devs)}
    beta = 1.0 + tot / var
    se = 1.0 / math.sqrt(var)
    z = tot / math.sqrt(var)
    b_hi = beta + 1.96 * se
    b_lo = beta - 1.96 * se
    t_eff = (requested / beta) if beta > 1e-6 else None
    t_lo = (requested / b_hi) if b_hi > 1e-6 else None
    t_hi = (requested / b_lo) if b_lo > 1e-6 else None
    return {
        "t_eff": t_eff,
        "lo": t_lo,
        "hi": t_hi,
        "beta": beta,
        "z": z,
        "n_tokens": len(devs),
    }


def head_pit_test(
    replies: Sequence[Sequence[Optional[TokenScore]]],
    head_cut: float = 0.70,
    min_var_lp: float = 0.8,
) -> Dict[str, Optional[float]]:
    """Head-only PIT test conditioned on uncertain positions (`var_lp >= min_var_lp`) and head draws (`pit <= head_cut`).

    Disentangles pure tail truncation (`top_p >= 0.80` / `min_p`) from temperature sharpening (`T < 1`):
      - Under honest T=1 OR pure tail truncation above `head_cut`, all surviving probabilities in the head
        are rescaled by the same constant, so `U | (U <= head_cut)` stays EXACTLY Uniform(0, head_cut)
        with mean `head_cut / 2` and `z_head ~= 0`.
      - Under silent temperature lowering (`T < 1`), higher-probability head tokens are exponentially boosted
        relative to runner-ups even inside `U <= head_cut`, driving `z_head << -3`.
    """
    vals = [
        s.pit for r in replies for s in r
        if s is not None and s.pit is not None and s.var_lp is not None
        and s.var_lp >= min_var_lp and s.pit <= head_cut
    ]
    n = len(vals)
    if n < 30:
        return {"mean": None, "expected": head_cut / 2.0, "z": None, "p": None, "n_tokens": n}
    mean = sum(vals) / n
    se = math.sqrt((head_cut * head_cut / 12.0) / n)
    z = (mean - head_cut / 2.0) / se
    return {"mean": mean, "expected": head_cut / 2.0, "z": z, "p": 2 * normal_sf(abs(z)), "n_tokens": n}


def sampling_diagnosis(
    replies: Sequence[Sequence[Optional[TokenScore]]],
    segments: Sequence[dict],
    requested: float = 1.0,
) -> Dict[str, object]:
    """Classify sampled-output anomalies by combining `effective_temperature`, `head_pit_test`, and `sampler_test`."""
    et = effective_temperature(replies, requested=requested)
    hp = head_pit_test(replies)
    st = sampler_test(segments) or {}
    truncs = {k: st[k]["bound"] for k in ("top_k", "top_p", "min_p") if st.get(k, {}).get("bound") is not None}
    t_eff = et.get("t_eff")
    beta = et.get("beta")
    z_head = hp.get("z")
    t_lo, t_hi = et.get("lo"), et.get("hi")

    if et["n_tokens"] < 100 or beta is None:
        label = "INSUFFICIENT_DATA"
    elif beta <= 1e-6 or (t_lo is not None and t_lo > requested * 1.08):
        label = "MODEL_OR_QUANT_DRIFT"
    elif z_head is not None and z_head <= -3.5 and not truncs:
        label = "SILENT_LOW_TEMPERATURE"
    elif z_head is not None and z_head <= -3.5 and truncs:
        label = "LOW_TEMP_OR_TIGHT_TOPK"
    elif truncs:
        label = "PURE_TAIL_TRUNCATION" if z_head is not None else "TAIL_TRUNCATION_UNCONFIRMED_HEAD"
    elif t_hi is not None and t_hi < requested * 0.92:
        label = "SILENT_LOW_TEMPERATURE"
    else:
        label = "CONSISTENT"

    return {
        "diagnosis": label,
        "effective_temperature": et,
        "head_pit": hp,
        "truncation_bounds": truncs,
    }


def tail_test(replies: Sequence[Sequence[Optional[TokenScore]]]) -> Dict[str, Optional[float]]:
    """Long-tail draws: observed number of sampled tokens with p < 1e-4 vs the number the referee expects (the sum of
    its per-position tail mass). Under honest temperature-1, top_p-1 sampling the count is a sum of independent-ish
    Bernoullis (Poisson-binomial). Far fewer than expected means the endpoint truncates the tail (an undisclosed
    top-k/top-p/min-p, or a sharper model); far more means a flatter or different model. Robust where the likelihood
    statistic is not, because each token contributes 0 or 1.

    The expected count is often small (under 1 for models with a sharp tail), where the normal z is badly
    miscalibrated, so the decision p-values are exact Poisson tails: `p_low` = P(N <= observed), `p_high` =
    P(N >= observed) for N ~ Poisson(expected). A Poisson-binomial has less variance than the Poisson with the same
    mean, so both are conservative."""
    pairs = [(s.tail_hit, s.tail_mass) for r in replies for s in r
             if s is not None and s.tail_hit is not None and s.tail_mass is not None]
    if not pairs:
        return {"observed": None, "expected": None, "ratio": None, "z": None, "n_tokens": 0}
    obs = sum(h for h, _ in pairs)
    exp = sum(m for _, m in pairs)
    var = sum(m * (1 - m) for _, m in pairs)
    z = (obs - exp) / math.sqrt(var) if var > 0 else 0.0
    return {"observed": obs, "expected": exp, "ratio": obs / exp if exp > 0 else None, "z": z,
            "p": 2 * normal_sf(abs(z)), "p_low": poisson_cdf(obs, exp), "p_high": poisson_sf(obs, exp),
            "n_tokens": len(pairs)}


def sampler_test(segments: Sequence[dict], alpha: float = 1e-3) -> Optional[dict]:
    """Which sampler truncation an endpoint applies, from the per-reply `sampler` counts (blackbox.sampler_counts).

    For each setting (top_k = K, top_p = P, min_p = m) the referee knows how much probability that setting would
    remove at each position; an untruncated temperature-1 sampler draws from the removed set about `exp` times, an
    endpoint applying that setting (or a tighter one) never does. `deficit` marks settings where the endpoint drew
    far fewer than expected (ratio < 0.3, exact Poisson p_low < alpha). A top_k = 40 sampler shows a deficit at
    every K >= 40 and none at K = 20; a top_p = 0.95 sampler at every P >= 0.95; a min_p = 0.05 sampler at every
    m <= 0.05. `bound` is the loosest deficit setting of each family: the endpoint truncates at least that much.
    The referee is not the endpoint's exact model, so a few draws just past a cutoff are expected; the test is
    for a large shortfall, not for zero."""
    segs = [s["sampler"] for s in segments if s.get("sampler")]
    if not segs:
        return None
    out = {}
    for fam in ("top_k", "top_p", "min_p"):
        grid = segs[0][fam]["grid"]
        rows = []
        for i, v in enumerate(grid):
            obs = sum(s[fam]["hits"][i] for s in segs)
            exp = sum(s[fam]["exp"][i] for s in segs)
            pl = poisson_cdf(obs, exp)
            rows.append({"setting": v, "observed": obs, "expected": round(exp, 2), "ratio": obs / exp if exp > 0 else None,
                         "p_low": pl, "deficit": exp > 0 and obs / exp < 0.3 and pl < alpha})
        deficits = [r["setting"] for r in rows if r["deficit"]]
        # loosest truncation that is still clearly applied: smallest K / P, largest m
        bound = (min(deficits) if fam != "min_p" else max(deficits)) if deficits else None
        out[fam] = {"rows": rows, "bound": bound}
    out["replies"] = len(segs)
    return out


def poisson_cdf(k: float, lam: float) -> float:
    """P(N <= k), N ~ Poisson(lam)."""
    if k < 0:
        return 0.0
    if lam <= 0:
        return 1.0
    return min(1.0, sum(math.exp(-lam + i * math.log(lam) - math.lgamma(i + 1)) for i in range(int(k) + 1)))


def poisson_sf(k: float, lam: float) -> float:
    """P(N >= k), N ~ Poisson(lam), summed upward so tiny values keep their precision."""
    if k <= 0:
        return 1.0
    if lam <= 0:
        return 0.0
    k = int(math.ceil(k))
    total, i = 0.0, k
    while True:
        term = math.exp(-lam + i * math.log(lam) - math.lgamma(i + 1))
        total += term
        if i > lam and (term == 0.0 or term < total * 1e-17):  # a zero term means every later one underflows too
            return min(1.0, total)
        i += 1


def kolmogorov_sf(d: float, n: int) -> float:
    """P(D_n >= d) for the one-sample KS statistic, asymptotic (Stephens' small-n correction)."""
    if n <= 0:
        return 1.0
    sn = math.sqrt(n)
    lam = (sn + 0.12 + 0.11 / sn) * d
    if lam < 0.2:
        return 1.0
    s = sum((-1) ** (k - 1) * math.exp(-2 * (k * lam) ** 2) for k in range(1, 101))
    return max(0.0, min(1.0, 2 * s))


def pit_test(replies: Sequence[Sequence[Optional[TokenScore]]]) -> Dict[str, Optional[float]]:
    """KS test of PIT values against U(0, 1), plus their mean (0.5 under the null; lower = the text picks
    likelier tokens than the reference's own samples would, higher = less likely ones)."""
    u = sorted(s.pit for r in replies for s in r if s is not None and s.pit is not None)
    n = len(u)
    if not n:
        return {"ks": None, "p": None, "mean": None, "n_tokens": 0}
    d = max(max((i + 1) / n - x, x - i / n) for i, x in enumerate(u))
    return {"ks": d, "p": kolmogorov_sf(d, n), "mean": sum(u) / n, "n_tokens": n}


@dataclass
class EProcess:
    """Anytime-valid one-sided test of H0: E[x_t | past] <= tau for x_t in [0, upper] (a betting martingale,
    Waudby-Smith & Ramdas 2023). Wealth stays a nonnegative supermartingale under H0, so by Ville's inequality
    P(wealth ever >= 1/alpha) <= alpha: the auditor can look after every token and stop whenever it likes.
    Uses the aGRAPA plug-in bet, clipped to `lam_frac / tau` so every factor >= `1 - lam_frac` (> 0)."""
    tau: float
    upper: float
    lam_frac: float = 0.5
    wealth: float = 1.0
    n: int = 0
    _sum: float = 0.0
    _sum_sq: float = 0.0
    history_max: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.tau) or self.tau <= 0.0:
            raise ValueError(f"tau must be finite and > 0, got {self.tau!r}")
        if not math.isfinite(self.upper) or self.upper < 0.0:
            raise ValueError(f"upper must be finite and >= 0, got {self.upper!r}")
        if not math.isfinite(self.lam_frac) or not (0.0 <= self.lam_frac < 1.0):
            raise ValueError(f"lam_frac must be finite and in [0, 1), got {self.lam_frac!r}")

    def update(self, x: float) -> float:
        xf = float(x)
        if not math.isfinite(xf):
            return self.wealth
        x = min(max(xf, 0.0), self.upper)
        mu = (self._sum + self.tau) / (self.n + 1)          # shrunk running mean
        # one-pass variance can cancel slightly below 0; clamp (any bet chosen before x keeps the e-process valid)
        var = max(0.0, (self._sum_sq - self._sum ** 2 / self.n) / self.n) if self.n > 1 else self.tau ** 2 + 1e-12
        lam = (mu - self.tau) / (var + (mu - self.tau) ** 2 + 1e-12)
        lam = min(max(lam, 0.0), self.lam_frac / max(self.tau, 1e-12))  # factor 1 + lam (x - tau) >= 1 - lam_frac
        self.wealth *= 1.0 + lam * (x - self.tau)
        self.history_max = max(self.history_max, self.wealth)
        self.n += 1
        self._sum += x
        self._sum_sq += x * x
        return self.wealth

    def p_value(self) -> float:
        return min(1.0, 1.0 / self.history_max)


def tolerance_eprocess(values: Sequence[float], tau: float, upper: float) -> EProcess:
    e = EProcess(tau=tau, upper=upper)
    for v in values:
        e.update(v)
    return e


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


@dataclass
class ChangepointEProcess:
    """O(1)-time, O(1)-memory anytime-valid changepoint e-process for delayed-onset / sleeper cheats.

    Standard betting e-processes (`EProcess`) and cumulative running means suffer from reputation-farming
    dilution: after thousands of honest tokens, a provider that abruptly switches to a cheaper or modified
    model can serve hundreds of cheated tokens before the diluted running mean rises above `tau`.

    `ChangepointEProcess` maintains a uniform mixture over a fixed grid of betting fractions `lam_b` in
    `(0, 0.5 / tau]` combined with an exact heavy-tailed start-time prior `w_k = 1 / (k * (k + 1))`
    (`sum_{k=1}^inf w_k = 1`, `W_t = t / (t + 1)`):

        S_{b, t} = e_{b, t} * (S_{b, t-1} + w_t),   where e_{b, t} = 1 + lam_b * (x_t - tau) >= 0.5
        M_{b, t} = (1 - W_t) + S_{b, t}
        M_t      = (1 / B) * sum_b M_{b, t}

    Because every start-time branch is a nonnegative supermartingale starting at 1 under
    `H0: E[x_t | F_{t-1}] <= tau`, their convex mixture `M_t` is an EXACT nonnegative supermartingale
    with `M_0 = 1`, guaranteeing `P(exists t >= 1: M_t >= 1/alpha) <= alpha` by Ville's inequality —
    while injecting fresh prior mass `w_t` at every step so a sleeper cheat is detected in O(log t) tokens
    even after 100,000 honest tokens.
    """
    tau: float
    upper: float
    n_grid: int = 6
    lam_frac: float = 0.45
    n: int = 0
    wealth: float = 1.0
    history_max: float = 1.0
    _lams: List[float] = field(default_factory=list)
    _log_s: List[float] = field(default_factory=list)

    def __post_init__(self):
        if self.tau <= 0 or not math.isfinite(self.tau):
            raise ValueError(f"tau must be finite and > 0, got {self.tau!r}")
        if not math.isfinite(self.upper) or self.upper < 0.0:
            raise ValueError(f"upper must be finite and >= 0, got {self.upper!r}")
        if not math.isfinite(self.lam_frac) or not (0.0 < self.lam_frac <= 1.0 - 1e-6):
            raise ValueError(f"lam_frac must be finite and in (0, 1 - 1e-6], got {self.lam_frac!r}")
        if not self._lams:
            max_lam = self.lam_frac / max(self.tau, 1e-12)
            # Geometrically spaced fixed bets from subtle drift up to max_lam (always <= max_lam!)
            lo = min(0.04, self.lam_frac) / max(self.tau, 1e-12)
            if self.n_grid <= 1 or abs(max_lam - lo) <= 1e-15:
                self._lams = [max_lam]
            else:
                ratio = (max_lam / lo) ** (1.0 / (self.n_grid - 1))
                self._lams = [lo * (ratio ** i) for i in range(self.n_grid)]
        if not self._log_s:
            self._log_s = [-math.inf] * len(self._lams)

    def update(self, x: float) -> float:
        xf = float(x)
        if not math.isfinite(xf):
            return self.wealth
        x = min(max(xf, 0.0), self.upper)
        self.n += 1
        k = self.n
        log_w = -math.log(k) - math.log(k + 1)
        rem = 1.0 / (k + 1)  # 1 - W_k = 1 - k/(k+1)
        min_factor = max(1e-6, 1.0 - self.lam_frac)
        log_m_branches = []
        for i, lam in enumerate(self._lams):
            factor = max(min_factor, 1.0 + lam * (x - self.tau))
            log_s = math.log(factor) + _logaddexp(self._log_s[i], log_w)
            self._log_s[i] = log_s
            log_m_branches.append(_logaddexp(math.log(rem), log_s))
        # log(mean_b M_{b,t})
        log_sum = -math.inf
        for lm in log_m_branches:
            log_sum = _logaddexp(log_sum, lm)
        log_wealth = log_sum - math.log(len(self._lams))
        self.wealth = math.exp(min(log_wealth, 700.0))
        if self.wealth > self.history_max:
            self.history_max = self.wealth
        return self.wealth

    def p_value(self) -> float:
        return min(1.0, 1.0 / self.history_max)


class MultiPowerConformalEProcess:
    """Bounded Multi-Power Conformal Martingale (Suite 78): exact Vovk-Wang convex average
        W_t = 0.5 * (E_{q=1}(s_t; tau=0.62, lam<=0.50/tau) + E_{q=6}(s_t^6; tau=0.28, lam<=0.75/tau))
    Breaks the ~29-span linear-conformal wealth floor (1.29x/span max) for sharp cheats (~2x-2.7x fewer
    spans; 2.3x-3.4x faster sleeper changepoints) while staying strictly bounded in [0, 1], cutting honest
    max wealth nearly in half, and preserving 0/3,200,000 LOFO FA & 0/150,000,000 T=8 calibration resplit FA!
    """

    def __init__(
        self,
        tau_q1: float = 0.62,
        power: float = 6.0,
        tau_q: float = 0.28,
        lam_frac_q: float = 0.75,
        *,
        changepoint: bool = False,
    ) -> None:
        self.power = float(power)
        if changepoint:
            self.ep_q1 = ChangepointEProcess(tau=tau_q1, upper=1.0, lam_frac=0.50)
            self.ep_q = ChangepointEProcess(tau=tau_q, upper=1.0, lam_frac=lam_frac_q)
        else:
            self.ep_q1 = EProcess(tau=tau_q1, upper=1.0, lam_frac=0.50)
            self.ep_q = EProcess(tau=tau_q, upper=1.0, lam_frac=lam_frac_q)
        self.wealth: float = 1.0
        self.history_max: float = 1.0
        self.n: int = 0

    def update(self, conformal_score: float) -> float:
        s = min(max(float(conformal_score), 0.0), 1.0)
        w1 = self.ep_q1.update(s)
        wq = self.ep_q.update(s ** self.power)
        self.wealth = 0.5 * (w1 + wq)
        if self.wealth > self.history_max:
            self.history_max = self.wealth
        self.n += 1
        return self.wealth

    def p_value(self) -> float:
        return min(1.0, 1.0 / self.history_max)


class TriPowerConformalEProcess:
    """Shift-Robust 3-Branch Conformal Changepoint Martingale (Suite 105 Exp AV / AV-LOPO):
        W_t = (1/3) * (E_1(s_t; tau=0.62) + E_6(s_t^6; tau=0.28) + E_16(s_t^16; tau=0.14))
    where each branch is a `ChangepointEProcess` (when `changepoint=True`, default) or `EProcess`.

    Conditional null for Ville's inequality (`P_H0(sup_t W_t >= 1/alpha) <= alpha`):
        E[s_t | F_{t-1}] <= tau_q1,  E[s_t^6 | F_{t-1}] <= tau_q6,  E[s_t^16 | F_{t-1}] <= tau_q16.
    Note: fixed-pool split-conformal empirical CDF reuse introduces finite-sample calibration
    dependence (see `docs/soundness.md`); empirical fixed-calibration benchmarks across 10 live
    510 GB providers (0/1,000 bootstrap streams × 500 spans resampled from 1,298 source spans /
    20,768 unique tokens across 10 held-out-provider folds) show 0 false alarms while cutting
    post-80k-warmup sleeper detection delay by `1.24x-1.93x` vs 2-branch `MultiPowerConformalEProcess`.
    """

    def __init__(
        self,
        tau_q1: float = 0.62,
        tau_q6: float = 0.28,
        tau_q16: float = 0.14,
        lam_frac_q1: float = 0.50,
        lam_frac_q6: float = 0.75,
        lam_frac_q16: float = 0.80,
        *,
        changepoint: bool = True,
    ) -> None:
        cls = ChangepointEProcess if changepoint else EProcess
        self.ep_q1 = cls(tau=tau_q1, upper=1.0, lam_frac=lam_frac_q1)
        self.ep_q6 = cls(tau=tau_q6, upper=1.0, lam_frac=lam_frac_q6)
        self.ep_q16 = cls(tau=tau_q16, upper=1.0, lam_frac=lam_frac_q16)
        self.wealth: float = 1.0
        self.history_max: float = 1.0
        self.n: int = 0

    def update(self, conformal_score: float) -> float:
        sf = float(conformal_score)
        if not math.isfinite(sf):
            return self.wealth
        s = min(max(sf, 0.0), 1.0)
        w1 = self.ep_q1.update(s)
        w6 = self.ep_q6.update(s ** 6)
        w16 = self.ep_q16.update(s ** 16)
        self.wealth = (w1 + w6 + w16) / 3.0
        if self.wealth > self.history_max:
            self.history_max = self.wealth
        self.n += 1
        return self.wealth

    def p_value(self) -> float:
        return min(1.0, 1.0 / max(self.history_max, 1e-300))


class PolynomialConformalChangepointEProcess:
    """Conditional-Uniform Polynomial-Prior Conformal Changepoint E-Process (Suite 105 Exp AV).

    Uses heavy-tailed start-time prior `pi_t = 1 / (t * (t + 1))` (`sum pi_t = 1`) and exact power
    calibrator `e_t = mean_k (k * s_t^(k - 1))` (`E_U[e_t] = 1`). Under the conditional null
    `s_t | F_{t-1} ~ Uniform[0, 1]` (or stochastically smaller; e.g., known continuous null CDF or
    online transductive conformal updates), `W_t = (W_{t-1} + pi_t) * e_t` is dominated by the
    nonnegative martingale `M_t = W_t + 1 / (t + 1)` (`M_0 = 1`), giving `E[W_tau] <= 1` and
    `P(sup_t W_t >= 1/alpha) <= alpha`. WARNING: Fixed-pool split-conformal reuse is only
    marginally (not conditionally) uniform and zero-slack calibration inflates false alarms under
    cross-provider shift (`13/1,000` bootstrap LOPO streams across 10 live endpoints); prefer
    `TriPowerConformalEProcess` under cross-provider or cross-silicon shift.
    """

    def __init__(self, powers: Sequence[float] = (2.0, 4.0, 8.0, 16.0)) -> None:
        p_vals = tuple(float(k) for k in powers)
        if not p_vals or any((not math.isfinite(k)) or k < 1.0 for k in p_vals):
            raise ValueError(f"powers must be a non-empty sequence of finite values >= 1, got {powers!r}")
        self.powers = p_vals
        self.n: int = 0
        self._log_w: float = -math.inf
        self.wealth: float = 0.0
        self.history_max: float = 1.0

    def _step_e(self, s: float) -> float:
        sc = min(max(float(s), 0.0), 1.0)
        return sum(k * (sc ** (k - 1.0)) for k in self.powers) / len(self.powers)

    def update(self, conformal_score: float) -> float:
        sf = float(conformal_score)
        if not math.isfinite(sf):
            return self.wealth
        self.n += 1
        log_pi = -math.log(self.n) - math.log(self.n + 1)
        e_t = max(self._step_e(sf), 1e-300)
        self._log_w = _logaddexp(self._log_w, log_pi) + math.log(e_t)
        self.wealth = math.exp(min(self._log_w, 700.0))
        if self.wealth > self.history_max:
            self.history_max = self.wealth
        return self.wealth

    def p_value(self) -> float:
        return min(1.0, 1.0 / max(self.history_max, 1e-300))


class ConditionalPITMartingale:
    """Anytime-valid Zero-Seed `T > 0` Sampling-Fairness Martingale (Suites 89C & 90A).

    Catches an adversarial provider running the REAL weights at `T = 1.0` (so top-20 logprob
    auditing sees zero discrepancy!) that repeatedly cherry-picks runner-up/tail tokens on
    ambiguous steps (`p_top2 >= min_p2`).

    Restricted to eligible steps where `p_top2 >= min_p2`, the randomized Probability Integral
    Transform `U_t = sum_{j < k} p_j + V_t * p_k` (`V_t ~ Uniform[0, 1]`) is STILL EXACTLY
    `Uniform[0, 1]` under honest sampling (`E[U_t] = 0.50`). An `EProcess(tau=0.55, upper=1.0)`
    (or `ChangepointEProcess` for delayed-onset steering) guarantees `P(ever >= 1/alpha) <= alpha`
    by Ville's inequality while catching systematic unseeded `T = 1.0` cherry-picking in ~78 eligible
    tokens (~197 total tokens) with `0.0%` honest false alarms!
    """

    def __init__(
        self,
        *,
        tau: float = 0.55,
        min_p2: float = 0.10,
        threshold: float = 1000.0,
        changepoint: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.tau = float(tau)
        self.min_p2 = float(min_p2)
        self.threshold = float(threshold)
        self.ep = ChangepointEProcess(tau=self.tau, upper=1.0) if changepoint else EProcess(tau=self.tau, upper=1.0)
        self._rng = secrets.SystemRandom() if seed is None else random.Random(seed)
        self.n_seen: int = 0
        self.n_eligible: int = 0
        self.wealth: float = 1.0
        self.history_max: float = 1.0

    def update_probs(self, probs_desc: Sequence[float], chosen_rank: Optional[int]) -> float:
        self.n_seen += 1
        if len(probs_desc) < 2:
            return self.wealth
        clean_probs = [float(p) for p in probs_desc]
        if any(not math.isfinite(p) for p in clean_probs) or clean_probs[1] < self.min_p2:
            return self.wealth
        self.n_eligible += 1
        head_mass = min(1.0, max(0.0, sum(max(0.0, p) for p in clean_probs)))
        if chosen_rank is None or chosen_rank < 0 or chosen_rank >= len(clean_probs):
            # Randomized residual-tail PIT: under exact sampling from a truncated head of mass Z_K,
            # P(rank is None) = 1 - Z_K, so drawing U ~ Uniform[Z_K, 1] preserves exact Uniform[0, 1] null!
            tail_mass = max(0.0, 1.0 - head_mass)
            u_pit = min(1.0, max(0.0, head_mass + self._rng.random() * tail_mass))
        else:
            cdf_prev = sum(max(0.0, p) for p in clean_probs[:chosen_rank])
            p_k = max(0.0, clean_probs[chosen_rank])
            u_pit = min(1.0, max(0.0, cdf_prev + self._rng.random() * p_k))
        self.wealth = self.ep.update(u_pit)
        if self.wealth > self.history_max:
            self.history_max = self.wealth
        return self.wealth

    def update_step(
        self,
        chosen_id: int,
        ref_top: Sequence[Tuple[int, float]],
        *,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> float:
        temp_f = float(temperature)
        top_p_f = float(top_p)
        if not math.isfinite(temp_f) or not math.isfinite(top_p_f) or temp_f <= 0.0 or top_p_f <= 0.0 or len(ref_top) < 2:
            self.n_seen += 1
            return self.wealth
        # With truncated top-K logprobs alone, the full-vocabulary partition function Z(T) is unknown
        # when T != 1.0; renormalizing the truncated head to 1.0 would bias honest tail draws to U = 1.0.
        # Fail closed (abstain) unless T == 1.0 so the exact unnormalized residual-tail PIT holds.
        if abs(temp_f - 1.0) > 1e-9:
            self.n_seen += 1
            return self.wealth
        # Sort descending by logprob (deterministic tie-break by token id) for valid PIT ordering
        sorted_top = sorted(((int(tid), float(lp)) for tid, lp in ref_top), key=lambda kv: (-kv[1], kv[0]))
        if any(not math.isfinite(lp) for _, lp in sorted_top):
            self.n_seen += 1
            return self.wealth
        ids = [tid for tid, _ in sorted_top]
        raw_lps = [lp for _, lp in sorted_top]
        # Preserve true unnormalized top-K probability mass Z_K <= 1.0 so residual-tail PIT stays exact!
        probs = [math.exp(max(lp, -60.0)) for lp in raw_lps]
        s = sum(probs)
        if s > 1.0:
            probs = [p / s for p in probs]
            s = 1.0
        if top_p_f < 1.0:
            # Only exact when the entire top_p nucleus is contained within the observed top-K head;
            # otherwise the truncated nucleus tail is unknown and we fail closed (abstain).
            if s < top_p_f - 1e-9:
                self.n_seen += 1
                return self.wealth
            csum = 0.0
            keep = 0
            for p in probs:
                csum += p
                keep += 1
                if csum >= top_p_f:
                    break
            ids = ids[:keep]
            probs = probs[:keep]
            sp = sum(probs) or 1.0
            probs = [p / sp for p in probs]
        rank = ids.index(int(chosen_id)) if int(chosen_id) in ids else None
        return self.update_probs(probs, rank)

    @property
    def flagged(self) -> bool:
        return self.history_max >= self.threshold

    def p_value(self) -> float:
        return min(1.0, 1.0 / self.history_max)


def changepoint_eprocess(values: Sequence[float], tau: float, upper: float) -> ChangepointEProcess:
    cp = ChangepointEProcess(tau=tau, upper=upper)
    for v in values:
        cp.update(v)
    return cp


@dataclass
class TailSpikeEProcess:
    """Exact anytime-valid Bernoulli likelihood-ratio mixture supermartingale on tail exceedances
    `I_t = 1[x_t > cutoff]` for catching intermittent / sporadic part-time cheaters.

    A provider that cheats randomly on only 2%–5% of requests (never consecutively) keeps its global mean
    below `tau`, causing standard mean-based e-processes and changepoint detectors to miss it. Under
    `H0: P(x_t > cutoff | past) <= p0`, each mixture branch `p1 > p0` multiplies wealth by `p1 / p0` on a
    spike and `(1 - p1) / (1 - p0)` otherwise, giving an exact nonnegative supermartingale with
    `P(exists t >= 1: M_t >= 1/alpha) <= alpha` by Ville's inequality.
    """
    cutoff: float
    p0: float = 1e-3
    alt_rates: Sequence[float] = (0.01, 0.03, 0.10, 0.30)
    n: int = 0
    hits: int = 0
    wealth: float = 1.0
    history_max: float = 1.0
    _rates: List[float] = field(default_factory=list)
    _log_m: List[float] = field(default_factory=list)

    def __post_init__(self):
        if not math.isfinite(self.p0) or not (0.0 < self.p0 < 1.0):
            raise ValueError(f"p0 must be finite and in (0, 1), got {self.p0!r}")
        if not self._rates:
            self._rates = [float(p1) for p1 in self.alt_rates if math.isfinite(float(p1)) and self.p0 < float(p1) < 1.0]
            if not self._rates:
                self._rates = [0.5 * (self.p0 + 1.0)]
        if not self._log_m:
            self._log_m = [0.0] * len(self._rates)

    def update(self, x: float) -> float:
        self.n += 1
        hit = float(x) > self.cutoff
        if hit:
            self.hits += 1
        log_sum = -math.inf
        for i, p1 in enumerate(self._rates):
            step = math.log(p1 / self.p0) if hit else math.log((1.0 - p1) / (1.0 - self.p0))
            self._log_m[i] += step
            log_sum = _logaddexp(log_sum, self._log_m[i])
        self.wealth = math.exp(min(log_sum - math.log(len(self._rates)), 700.0))
        if self.wealth > self.history_max:
            self.history_max = self.wealth
        return self.wealth

    def p_value(self) -> float:
        return min(1.0, 1.0 / self.history_max)


def tail_spike_eprocess(values: Sequence[float], cutoff: float, p0: float = 1e-3) -> TailSpikeEProcess:
    ts = TailSpikeEProcess(cutoff=cutoff, p0=p0)
    for v in values:
        ts.update(v)
    return ts


def combine_evalues(wealths: Sequence[float], weights: Optional[Sequence[float]] = None) -> float:
    """Exact anytime-valid arithmetic e-value combiner (Vovk & Wang 2021):

        M_comb = sum_j w_j * M_j,   where w_j >= 0 and sum_j w_j = 1.

    By linearity of expectation, if each M_j is a valid e-variable (E_H0[M_j] <= 1) or supermartingale
    under H0 — under ARBITRARY dependence/correlation (no independence required!) — then M_comb is an
    exact valid e-variable / nonnegative supermartingale with P(exists t: M_comb(t) >= 1/alpha) <= alpha.

    Strictly dominates Bonferroni splitting at every timestep: since M_j >= 0,
        (1/m) * sum_j M_j  >=  (1/m) * max_j M_j
    with strict gain whenever multiple detectors or correlated metrics accumulate evidence simultaneously.
    """
    if not wealths:
        return 1.0
    if weights is None:
        w = [1.0 / len(wealths)] * len(wealths)
    else:
        if len(weights) != len(wealths):
            raise ValueError("weights length must match wealths length")
        w_vals = [float(x) for x in weights]
        if any((not math.isfinite(x)) or x < 0.0 for x in w_vals):
            raise ValueError("weights must be finite and nonnegative")
        total = sum(w_vals)
        if total <= 0.0:
            raise ValueError("weights must sum to a positive value")
        w = [x / total for x in w_vals]
    return sum(wi * max(0.0, float(mi)) for wi, mi in zip(w, wealths) if math.isfinite(float(mi)))


@dataclass
class CombinedEProcess:
    """Tracks the running supremum of a weighted arithmetic mixture of anytime-valid e-processes.

    Because the weighted sum of nonnegative supermartingales M_comb(t) = sum_j w_j * M_j(t) is itself a
    nonnegative supermartingale (for arbitrary dependence across metrics/detectors), Ville's inequality
    guarantees P(sup_{t>=1} M_comb(t) >= 1/alpha) <= alpha while strictly dominating Bonferroni whenever
    multiple detectors (e.g. steady EProcess + ChangepointEProcess + TailSpikeEProcess, or regret + wgap)
    fire together.
    """
    wealth: float = 1.0
    history_max: float = 1.0
    n: int = 0

    def observe(self, current_wealths: Sequence[float], weights: Optional[Sequence[float]] = None) -> float:
        self.n += 1
        self.wealth = combine_evalues(current_wealths, weights)
        if self.wealth > self.history_max:
            self.history_max = self.wealth
        return self.wealth

    def p_value(self) -> float:
        return min(1.0, 1.0 / max(self.history_max, 1e-300))


@dataclass
class MultivariateEProcess:
    """Anytime-valid multivariate e-process over correlated metrics with ZERO independence assumptions.

    Given per-metric null tolerances `tau_m > 0` and weights `w_m >= 0` (summing to 1), defines the
    normalized scalarized observation at step t:
        S_t = sum_m w_m * (min(X_{t,m}, upper_m) / tau_m).
    By linearity of expectation — valid under ARBITRARY correlation across metrics — under H0
    (E[X_{t,m}] <= tau_m for all m), we have E_H0[S_t] <= 1.0 and 0 <= S_t <= U_S := sum_m w_m*(upper_m/tau_m).

    Because per-metric noise averages down BEFORE betting while coordinated multi-metric drift adds up,
    `MultivariateEProcess` can help when two metrics have matched SNR; however, real-silicon Suite 34
    (8 scenarios across 4 GPU architectures, `0 / 1.6M` FA) showed that when `regret` and `wgap` have
    asymmetric SNR, post-betting Vovk-Wang averaging `0.5 * (ep_regret + ep_wgap)` is `17%–45%` faster
    (exact `alpha = 1/threshold` anytime-valid with zero independence assumptions).
    """
    tolerances: Dict[str, float]
    uppers: Optional[Dict[str, float]] = None
    weights: Optional[Dict[str, float]] = None
    n: int = 0
    wealth: float = 1.0
    history_max: float = 1.0
    _ep: Optional[EProcess] = field(default=None, init=False, repr=False)
    _cp: Optional[ChangepointEProcess] = field(default=None, init=False, repr=False)
    _norm_w: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _uppers: Dict[str, float] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if not self.tolerances:
            raise ValueError("tolerances must be non-empty")
        for m, tau in self.tolerances.items():
            if tau <= 0:
                raise ValueError(f"tolerance for {m} must be > 0")
        raw_w = self.weights or {m: 1.0 for m in self.tolerances}
        tot = sum(max(0.0, float(raw_w.get(m, 0.0))) for m in self.tolerances)
        if tot <= 0:
            raise ValueError("weights must have positive sum")
        self._norm_w = {m: max(0.0, float(raw_w.get(m, 0.0))) / tot for m in self.tolerances}
        self._uppers = {
            m: float((self.uppers or {}).get(m, max(5.0, tau * 20.0)))
            for m, tau in self.tolerances.items()
        }
        u_s = sum(self._norm_w[m] * (self._uppers[m] / self.tolerances[m]) for m in self.tolerances)
        self._ep = EProcess(tau=1.0, upper=u_s)
        self._cp = ChangepointEProcess(tau=1.0, upper=u_s)

    def update(self, obs: Dict[str, Optional[float]]) -> float:
        present = [m for m in self.tolerances if obs.get(m) is not None]
        if not present:
            return self.wealth
        # Renormalize weights over metrics present on this step (still E_H0[S_t] <= 1.0!).
        w_sum = sum(self._norm_w[m] for m in present)
        if w_sum <= 0:
            return self.wealth
        s = sum(
            (self._norm_w[m] / w_sum) * (min(max(0.0, float(obs[m])), self._uppers[m]) / self.tolerances[m])
            for m in present
        )
        self.n += 1
        assert self._ep is not None and self._cp is not None
        e1 = self._ep.update(s)
        e2 = self._cp.update(s)
        self.wealth = 0.5 * (e1 + e2)
        if self.wealth > self.history_max:
            self.history_max = self.wealth
        return self.wealth

    def p_value(self) -> float:
        return min(1.0, 1.0 / max(self.history_max, 1e-300))


# Architecture-aware per-span calibration profiles grounded in 23+ real-silicon suites
# (4x AMD R9700 128 GB ROCm HIP, DGX Spark GB10 CUDA, Radeon 8060S Vulkan).
ARCHITECTURE_CALIBRATION_PROFILES: Dict[str, Dict[str, Dict[str, float]]] = {
    "default": {
        "greedy": {"regret": 0.018, "topk": 0.26, "wgap": 0.09},
        "gumbel": {"regret": 0.028, "topk": 0.26, "wgap": 0.09},
    },
    "dense_deltanet": {
        "greedy": {"regret": 0.018, "topk": 0.26, "wgap": 0.09},
        "gumbel": {"regret": 0.028, "topk": 0.26, "wgap": 0.09},
    },
    "moe_512exp": {
        "greedy": {"regret": 0.020, "topk": 0.28, "wgap": 0.095},
        "gumbel": {"regret": 0.030, "topk": 0.28, "wgap": 0.095},
    },
    "mla_engram": {
        "greedy": {"regret": 0.022, "topk": 0.28, "wgap": 0.095},
        "gumbel": {"regret": 0.032, "topk": 0.28, "wgap": 0.095},
    },
    "cross_engine_custom": {
        "greedy": {"regret": 0.026, "topk": 0.30, "wgap": 0.100},
        "gumbel": {"regret": 0.036, "topk": 0.30, "wgap": 0.100},
    },
    # Tight same-GPU hardware-pinned tier (Suite 38: 0/200k FA across PP=4+q8_0 KV <-> TP=4;
    # jumps KL-regularized RL-LoRA catch from 0% loose / 17% OOD -> 100% in 33 in-domain spans!)
    "hw_pinned": {
        "greedy": {"regret": 0.005, "topk": 0.12, "wgap": 0.015},
        "gumbel": {"regret": 0.012, "topk": 0.12, "wgap": 0.025},
    },
}


def changepoint_taus_for(mode: str, arch_profile: str = "default") -> Dict[str, float]:
    """Return real-silicon calibrated per-span E-process thresholds for `(mode, arch_profile)`."""
    prof = ARCHITECTURE_CALIBRATION_PROFILES.get(arch_profile, ARCHITECTURE_CALIBRATION_PROFILES["default"])
    return dict(prof.get(mode, prof["greedy"]))


def arch_profile_for_model(model_id: Optional[str], engine: Optional[str] = None) -> str:
    """Select the calibrated real-silicon architecture profile from `(model_id, engine)`."""
    eng = (engine or "").strip().lower()
    if any(k in eng for k in ("strata", "radiance", "halogen", "gufo", "mlx", "custom", "exllama")):
        return "cross_engine_custom"
    mid = (model_id or "").strip().lower()
    if "deepseek" in mid or "mla" in mid:
        return "mla_engram"
    if any(k in mid for k in ("flash-next", "512", "a3b", "a4b", "gpt-oss", "moe")):
        return "moe_512exp"
    if mid:
        return "dense_deltanet"
    return "default"


@dataclass
class Calibration:
    """Thresholds on the mean of a metric over n audited tokens, from honest runs.

    `fit` resamples honest replies into pseudo-audits of n tokens (random spans, like a real challenge) and takes
    the (1 - alpha) quantile of their means across all honest sources, times a safety margin. Held-out checks
    (thresholds from all but one honest source, false flags measured on the one left out) are the honest number
    to quote; `held_out_false_flags` computes them."""
    alpha: float
    margin: float
    span: int
    thresholds: Dict[str, Dict[int, float]] = field(default_factory=dict)  # metric -> budget -> threshold

    @staticmethod
    def pseudo_audits(replies: Sequence[Sequence[Optional[TokenScore]]], metric: str, budget: int, span: int,
                      n_draws: int, rng: random.Random) -> List[float]:
        seqs = [v for v in (_vals(r, metric) for r in replies) if v]
        if not seqs:
            return []
        out = []
        for _ in range(n_draws):
            got: List[float] = []
            while len(got) < budget:
                v = seqs[rng.randrange(len(seqs))]
                if len(v) <= span:
                    got.extend(v)
                else:  # spans placed like real challenges (audit.derive_challenge): start uniform, clipped
                    s = rng.randrange(-(span - 1), len(v))
                    got.extend(v[max(0, s):s + span])
            out.append(sum(got[:budget]) / budget)
        return out

    @classmethod
    def fit(cls, honest: Dict[str, Sequence[Sequence[Optional[TokenScore]]]], metrics: Sequence[str],
            budgets: Sequence[int], alpha: float = 1e-3, margin: float = 1.25, span: int = 16,
            n_draws: int = 4000, seed: int = 0) -> "Calibration":
        cal = cls(alpha=alpha, margin=margin, span=span)
        rng = random.Random(seed)
        for m in metrics:
            cal.thresholds[m] = {}
            for b in budgets:
                worst = 0.0
                for replies in honest.values():
                    draws = sorted(cls.pseudo_audits(replies, m, b, span, n_draws, rng))
                    if draws:
                        worst = max(worst, draws[min(len(draws) - 1, int((1 - alpha) * len(draws)))])
                cal.thresholds[m][b] = worst * margin
        return cal

    def threshold(self, metric: str, n_tokens: int) -> Optional[float]:
        table = self.thresholds.get(metric, {})
        ok = [b for b in table if b <= n_tokens]
        return table[max(ok)] if ok else None

    def flag_rate(self, replies, metric: str, budget: int, n_draws: int = 4000, seed: int = 1) -> Optional[float]:
        thr = self.threshold(metric, budget)
        if thr is None:
            return None
        draws = self.pseudo_audits(replies, metric, budget, self.span, n_draws, random.Random(seed))
        return sum(d > thr for d in draws) / len(draws) if draws else None

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "margin": self.margin, "span": self.span,
                "thresholds": {m: {str(b): t for b, t in tb.items()} for m, tb in self.thresholds.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        return cls(alpha=d["alpha"], margin=d["margin"], span=d["span"],
                   thresholds={m: {int(b): float(t) for b, t in tb.items()} for m, tb in d["thresholds"].items()})


def held_out_false_flags(honest: Dict[str, Sequence[Sequence[Optional[TokenScore]]]], metric: str,
                         budgets: Sequence[int], **fit_kw) -> Dict[str, Dict[int, Optional[float]]]:
    """For each honest source: thresholds fitted on the others, false-flag rate measured on it."""
    out = {}
    for name, replies in honest.items():
        rest = {k: v for k, v in honest.items() if k != name}
        if not rest:
            continue
        cal = Calibration.fit(rest, [metric], budgets, **fit_kw)
        out[name] = {b: cal.flag_rate(replies, metric, b) for b in budgets}
    return out


def evaluate_eprocess_profile(
    honest_spans: Sequence[Tuple[float, float]],
    cheat_spans: Dict[str, Sequence[Tuple[float, float]]],
    *,
    mode: str = "greedy",
    arch_profile: str = "default",
    threshold: float = 1000.0,
    upper: float = 5.0,
    combine: str = "vovk_wang",
    honest_streams: int = 200,
    honest_spans_per_stream: int = 1000,
    cheat_streams: int = 200,
    cheat_max_spans: int = 400,
    seed: int = 42,
) -> Dict[str, object]:
    """Bootstrap-validate a calibrated `(regret, wgap)` `ChangepointEProcess` profile on empirical span pairs.

    Each element of `honest_spans` and `cheat_spans[name]` is `(span_regret_mean, span_wgap_mean)`.
    `combine="vovk_wang"` (default) uses exact anytime-valid `0.5 * (ep_r + ep_w)` (`P_H0 <= 1/threshold`
    under arbitrary metric correlation, `17%-45%` faster than pre-betting scalarization across 8 real-silicon
    scenarios); `combine="max"` uses union-bound `max(ep_r, ep_w)`; `combine="wgap_only"` scores only
    pre-FSM top-K `wgap` (required under `json_schema` / GBNF constrained decoding where forced syntax tokens
    poison unconstrained `regret`, Suite 40).
    """
    taus = changepoint_taus_for(mode, arch_profile)
    tau_r, tau_w = taus["regret"], taus["wgap"]
    rng = random.Random(seed)
    mode_c = str(combine or "vovk_wang").lower()
    if mode_c not in ("vovk_wang", "max", "wgap_only"):
        raise ValueError(f"Unknown combine mode: {combine!r}")

    def _comb(wr: float, ww: float) -> float:
        if mode_c == "wgap_only":
            return ww
        return 0.5 * (wr + ww) if mode_c == "vovk_wang" else max(wr, ww)

    fa = 0
    max_w = 1.0
    h_list = list(honest_spans)
    if h_list:
        for _ in range(honest_streams):
            ep_r = ChangepointEProcess(tau=tau_r, upper=upper)
            ep_w = ChangepointEProcess(tau=tau_w, upper=upper)
            tripped = False
            for _ in range(honest_spans_per_stream):
                rv, wv = rng.choice(h_list)
                w = _comb(ep_r.update(rv), ep_w.update(wv))
                if w > max_w:
                    max_w = w
                if w >= threshold:
                    tripped = True
                    break
            if tripped:
                fa += 1

    cheats_out: Dict[str, Dict[str, object]] = {}
    for name, pool in cheat_spans.items():
        p_list = list(pool)
        hits: List[int] = []
        if p_list:
            for _ in range(cheat_streams):
                ep_r = ChangepointEProcess(tau=tau_r, upper=upper)
                ep_w = ChangepointEProcess(tau=tau_w, upper=upper)
                for step in range(1, cheat_max_spans + 1):
                    rv, wv = rng.choice(p_list)
                    if _comb(ep_r.update(rv), ep_w.update(wv)) >= threshold:
                        hits.append(step)
                        break
        hits.sort()
        catch_pct = round(100.0 * len(hits) / max(cheat_streams, 1), 1)
        med = int(hits[len(hits) // 2]) if hits else None
        p95 = hits[max(0, int(0.95 * len(hits)) - 1)] if hits else None
        cheats_out[name] = {
            "catch_rate_pct": catch_pct,
            "median_spans_to_slash": med,
            "p95_spans_to_slash": p95,
        }

    return {
        "profile": arch_profile,
        "mode": mode,
        "combine": mode_c,
        "taus": {"regret": tau_r, "wgap": tau_w},
        "threshold": threshold,
        "honest_total_spans": honest_streams * honest_spans_per_stream if h_list else 0,
        "false_alarms": fa,
        "honest_max_wealth": round(max_w, 4),
        "cheats": cheats_out,
    }


def fit_teff_mle(
    steps: Sequence[Tuple[Sequence[float], float]],
    *,
    t_min: float = 0.25,
    t_max: float = 2.50,
) -> float:
    """Estimate effective sampling temperature `T_eff` by conditional top-K maximum likelihood.

    Each element of `steps` is `(ref_top_logprobs, chosen_ref_logprob)` for a token present in
    the referee's top-K head. Minimizes `-sum_t [lp_chosen / T - log sum_k exp(lp_k / T)]` via
    coarse grid + golden-section search. Honest `T = 1.0` sampling yields `T_eff ≈ 1.0`; silent
    temperature sharpening (`T < 1`), nucleus truncation (`top_p < 1`), or lowest-NLL Best-of-N
    cherry-picking drive `T_eff < 1.0` (Suite 106 Exp BE & Suite 107 Exp BN).
    """
    if not steps:
        return 1.0

    def _nll(temp: float) -> float:
        inv_t = 1.0 / temp
        tot = 0.0
        for lps, clp in steps:
            if not lps:
                continue
            m = max(lps) * inv_t
            s = sum(math.exp(lp * inv_t - m) for lp in lps)
            tot += -(clp * inv_t - (m + math.log(max(s, 1e-30))))
        return tot

    n_grid = 45
    best_t = 1.0
    best_v = _nll(1.0)
    for i in range(n_grid + 1):
        t = t_min + (t_max - t_min) * (i / n_grid)
        v = _nll(t)
        if v < best_v:
            best_v, best_t = v, t
    a = max(t_min, best_t - 0.08)
    b = min(t_max, best_t + 0.08)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(32):
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        if _nll(c) < _nll(d):
            b = d
        else:
            a = c
    return 0.5 * (a + b)


def exact_discrete_pit_audit(
    steps: Sequence[Tuple[int, Sequence[Tuple[int, float]], int]],
    *,
    seed: int = 106,
) -> Dict[str, Any]:
    """Compute calibrated discrete Probability Integral Transform (PIT) statistics for stochastic
    sampling (`T = 1.0`) without the uniform-`1/12` miscalibration of naive midpoint PIT.

    Each item in `steps` is `(prompt_id, ref_top_k_id_lp_pairs, chosen_token_id)`.
    Returns:
      - `pit_mid_mean` & `pit_mid_cond_z`: deterministic midpoint `(cdf_lo + 0.5 * q_c)` normalized
        by its exact conditional discrete variance `(1 - sum q_i^3) / 12` per step.
      - `pit_rand_mean` & `pit_rand_z`: exact randomized PIT `U ~ Uniform(cdf_lo, cdf_lo + q_c)`,
        which is strictly `Uniform(0, 1)` under the true conditional distribution `q`.
      - `pit_prompt_cluster_z` & `pit_prompt_cluster_p`: prompt-clustered standard error on
        randomized PIT means, accounting for within-prompt autocorrelation.
      - `t_eff_mle`: conditional top-K effective temperature MLE.
    """
    rng = random.Random(seed)
    mid_vals: List[float] = []
    mid_vars: List[float] = []
    rand_vals: List[float] = []
    by_prompt: Dict[int, List[float]] = {}
    teff_steps: List[Tuple[List[float], float]] = []

    for pid, rtop, cid in steps:
        if not rtop:
            continue
        rmap = {int(tk): float(lp) for tk, lp in rtop}
        if int(cid) not in rmap:
            continue
        lps = [float(lp) for _, lp in rtop]
        m_lp = max(lps)
        ps = [math.exp(max(-30.0, lp - m_lp)) for lp in lps]
        psum = sum(ps)
        if psum <= 1e-12:
            continue
        qs = [p / psum for p in ps]
        cdf_lo = 0.0
        q_c = qs[-1]
        for (tk, _), q in zip(rtop, qs):
            if int(tk) == int(cid):
                q_c = q
                break
            cdf_lo += q
        mid_vals.append(cdf_lo + 0.5 * q_c)
        mid_vars.append(max(0.0, (1.0 - sum(q * q * q for q in qs)) / 12.0))
        u = cdf_lo + rng.random() * q_c
        rand_vals.append(u)
        by_prompt.setdefault(int(pid), []).append(u)
        teff_steps.append((lps, rmap[int(cid)]))

    n = len(mid_vals)
    if n == 0:
        return {"n_tokens": 0, "t_eff_mle": 1.0}

    mid_mean = sum(mid_vals) / n
    mid_se = math.sqrt(sum(mid_vars)) / n
    mid_z = (mid_mean - 0.5) / max(mid_se, 1e-12)

    rand_mean = sum(rand_vals) / n
    rand_z = (rand_mean - 0.5) / math.sqrt(1.0 / (12.0 * n))

    p_means = [sum(vs) / len(vs) for vs in by_prompt.values() if vs]
    if len(p_means) > 1:
        pm_avg = sum(p_means) / len(p_means)
        pm_var = sum((x - pm_avg) ** 2 for x in p_means) / (len(p_means) - 1)
        pm_se = math.sqrt(pm_var / len(p_means))
        clus_z = (pm_avg - 0.5) / max(pm_se, 1e-12)
    else:
        clus_z = rand_z

    return {
        "n_tokens": n,
        "n_prompts": len(p_means),
        "t_eff_mle": round(fit_teff_mle(teff_steps), 4),
        "pit_mid_mean": round(mid_mean, 4),
        "pit_mid_cond_z": round(mid_z, 2),
        "pit_mid_cond_p": round(math.erfc(abs(mid_z) / math.sqrt(2.0)), 6),
        "pit_rand_mean": round(rand_mean, 4),
        "pit_rand_z": round(rand_z, 2),
        "pit_rand_p": round(math.erfc(abs(rand_z) / math.sqrt(2.0)), 6),
        "pit_prompt_cluster_z": round(clus_z, 2),
        "pit_prompt_cluster_p": round(math.erfc(abs(clus_z) / math.sqrt(2.0)), 6),
    }


def audit_reasoning_trace(
    regrets: Sequence[float],
    *,
    think_end_idx: Optional[int] = None,
    cot_committed: bool = True,
    cap_spike_threshold: float = 8.0,
    cot_regret_threshold: float = 0.05,
    split_ratio: float = 4.0,
) -> Dict[str, Any]:
    """Audit a reasoning-model trace (`<think>...</think><visible>`) for split-model CoT cheating,
    forced early `</think>` capping, and hidden/redacted reasoning traces (Suite 108 Exp BY).

    Exp BY demonstrated on 510 GB DeepSeek-V4.1 that:
      - Running a degraded 25%-evicted MoE ONLY during `<think>` and the honest model for visible
        output yields `0.0016` regret on visible-only tokens conditioned on the degraded CoT, but
        `0.3576` regret on the committed CoT tokens (`223x` CoT/visible asymmetry).
      - Forcing an early `</think>` stop token produces `27–182`-nat spikes right at `think_end_idx`
        while leaving subsequent visible tokens near `0.001` regret.
    """
    flags: List[str] = []
    if not cot_committed:
        flags.append("redacted_reasoning_trace")
        return {
            "status": "FAIL",
            "flags": flags,
            "n_tokens": len(regrets),
            "cot_tokens": 0,
            "vis_tokens": len(regrets),
            "cot_mean_regret": None,
            "vis_mean_regret": round(sum(regrets) / len(regrets), 5) if regrets else None,
            "boundary_max_spike": None,
            "cot_to_vis_ratio": None,
        }

    regs = [max(0.0, float(r)) for r in regrets]
    n = len(regs)
    if n == 0:
        return {"status": "INSUFFICIENT", "flags": [], "n_tokens": 0}

    if think_end_idx is None or think_end_idx < 0 or think_end_idx >= n:
        full_mean = sum(regs) / n
        if full_mean >= cot_regret_threshold:
            flags.append("elevated_trace_regret")
        return {
            "status": "FAIL" if flags else "OK",
            "flags": flags,
            "n_tokens": n,
            "cot_tokens": n,
            "vis_tokens": 0,
            "cot_mean_regret": round(full_mean, 5),
            "vis_mean_regret": None,
            "boundary_max_spike": None,
            "cot_to_vis_ratio": None,
        }

    cot_slice = regs[: think_end_idx + 1]
    vis_slice = regs[think_end_idx + 1 :]
    cot_mean = sum(cot_slice) / max(len(cot_slice), 1)
    vis_mean = sum(vis_slice) / len(vis_slice) if vis_slice else None

    lo = max(0, think_end_idx - 1)
    hi = min(n, think_end_idx + 2)
    boundary_spike = max(regs[lo:hi]) if hi > lo else 0.0
    if boundary_spike >= cap_spike_threshold:
        flags.append("forced_early_think_cap")

    ratio = None
    if vis_mean is not None:
        ratio = cot_mean / max(vis_mean, 0.005)
        if cot_mean >= cot_regret_threshold and ratio >= split_ratio:
            flags.append("split_model_cot_degradation")
    elif cot_mean >= cot_regret_threshold:
        flags.append("elevated_cot_regret")

    return {
        "status": "FAIL" if flags else "OK",
        "flags": flags,
        "n_tokens": n,
        "cot_tokens": len(cot_slice),
        "vis_tokens": len(vis_slice),
        "cot_mean_regret": round(cot_mean, 5),
        "vis_mean_regret": round(vis_mean, 5) if vis_mean is not None else None,
        "boundary_max_spike": round(boundary_spike, 3),
        "cot_to_vis_ratio": round(ratio, 2) if ratio is not None else None,
    }
