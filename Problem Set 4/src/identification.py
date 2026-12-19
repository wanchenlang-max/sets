"""ECON 5200 PS4. Earnings in dollars, prior in dollars and km in kilometres."""
from __future__ import annotations

from typing import Literal, Sequence, TypedDict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from linearmodels.iv import IV2SLS
from rdrobust import rdrobust


class Result(TypedDict):
    """A point, standard error, estimation count and paired 95% interval."""
    estimate: float
    se: float
    n: int
    ci: tuple[float, float]


def _global(frame: pd.DataFrame, value: float, se: float) -> Result:
    """Use the number of independent offices for the t reference."""
    radius = stats.t.ppf(.975, frame.office.nunique()-1)*se
    return Result(estimate=float(value), se=float(se), n=len(frame),
                  ci=(float(value-radius), float(value+radius)))


def adjust_effect(frame: pd.DataFrame, extra: Sequence[str] = ()) -> Result:
    """Average the fitted treatment contrasts at the sample's prior earnings."""
    d = frame.enrolled
    x = sm.add_constant(frame[['x', 'eligible', *extra, 'km']])
    x = x.assign(Dx=d*(frame.x-frame.x.mean()), enrolled=d)
    fit = sm.OLS(frame.earnings, x).fit(cov_type='cluster',
                    cov_kwds={'groups': frame.office}, use_t=True)
    return _global(frame, fit.params['enrolled'], fit.bse['enrolled'])


def iv_effect(frame: pd.DataFrame, extra: Sequence[str] = ()) -> Result:
    """Exactly identified 2SLS for workers who switch between far and near."""
    x = sm.add_constant(frame[['x', 'eligible', *extra]])
    fit = IV2SLS(frame.earnings, x, frame.enrolled, frame.km).fit(
        cov_type='clustered', clusters=frame.office, debiased=True)
    return _global(frame, fit.params['enrolled'], fit.std_errors['enrolled'])


def rd_effect(frame: pd.DataFrame, extra: Sequence[str] = (), *,
              cutoff: float, h: float | None = None, b: float | None = None) -> Result:
    """Robust row for eligibility compliers at the cutoff. Both widths use dollars."""
    if (h is None) != (b is None):
        raise ValueError('Supply h and b together or allow automatic selection.')
    covs = frame[list(extra)] if extra else None
    rd = rdrobust(y=frame.earnings, x=cutoff-frame.prior, fuzzy=frame.enrolled,
                  covs=covs, c=0, h=h, b=b, p=1, q=2, kernel='tri',
                  vce='cr1', cluster=frame.office)
    low, high = rd.ci.loc['Robust']
    return Result(estimate=float(rd.coef.loc['Robust'].iloc[0]),
                  se=float(rd.se.loc['Robust'].iloc[0]), n=int(sum(rd.N_h)),
                  ci=(float(low), float(high)))


def estimate(frame: pd.DataFrame, design: Literal['Adjustment', 'IV', 'RD'],
             extra: Sequence[str] = (), *, cutoff: float = 28000,
             h: float | None = None, b: float | None = None) -> Result:
    """Use the PS4 observed schema. Extra controls must be pre-programme proxies."""
    if len(set(extra)) != len(extra) or set(extra) - {'score', 'history'}:
        raise ValueError('Use each observed proxy at most once.')
    if design == 'RD':
        return rd_effect(frame, extra, cutoff=cutoff, h=h, b=b)
    if h is not None or b is not None:
        raise ValueError('Bandwidths apply only to RD.')
    if design == 'Adjustment':
        return adjust_effect(frame, extra)
    if design == 'IV':
        return iv_effect(frame, extra)
    raise ValueError(f'Unknown design {design}')


# P1a | Simulation parameters and potential outcomes
P = dict(offices=400, workers_per_office=120, followup_years=2,
         prior_min=16000, prior_max=44000, cutoff=28000, prior_scale=10000,
         near_km=2, far_km=12, near_prob_min=0.05, near_prob_max=0.95,
         motivation_sd=1.0, score_loading=0.65, score_noise_sd=1.0,
         history_loading=0.40, history_noise_sd=1.0,
         take_intercept=-0.20, take_motivation=0.80, take_prior=-0.48,
         take_eligible=1.20, take_per_km=-0.105, take_noise_sd=1.0, take_threshold=0.0,
         base_earnings=31000, pay_prior=7400, pay_motivation=2200,
         pay_score=900, pay_history=650, office_shock_sd=1800, pay_noise_sd=3200,
         effect_at_cutoff=1500, effect_slope=-600)

def simulate(seed: int, params: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate observed workers and a separate audit file with both potential decisions."""
    r = np.random.default_rng(seed)
    p = params
    g = p['offices']
    office = np.repeat(np.arange(g), p['workers_per_office'])
    n = len(office)
    u = r.normal(0, p['motivation_sd'], n)
    score = p['score_loading']*u + r.normal(0, p['score_noise_sd'], n)
    history = p['history_loading']*u + r.normal(0, p['history_noise_sd'], n)
    prior = r.uniform(p['prior_min'], p['prior_max'], n)
    x = (prior - p['cutoff']) / p['prior_scale']
    eligible = (prior < p['cutoff']).astype(int)
    near_prob = r.uniform(p['near_prob_min'], p['near_prob_max'], g)
    km = np.where(r.random(n) < near_prob[office], p['near_km'], p['far_km'])
    shock = r.normal(0, p['office_shock_sd'], g)[office]
    wish = (p['take_intercept'] + p['take_motivation']*u + p['take_prior']*x
            + r.normal(0, p['take_noise_sd'], n))

    def take(distance, status):
        return (wish + p['take_eligible']*status
                + p['take_per_km']*distance > p['take_threshold']).astype(int)

    d = take(km, eligible)
    d_near, d_far = take(p['near_km'], eligible), take(p['far_km'], eligible)
    d_yes, d_no = take(km, 1), take(km, 0)
    tau = p['effect_at_cutoff'] + p['effect_slope']*x
    noise = r.normal(0, p['pay_noise_sd'], n)
    y0 = (p['base_earnings'] + p['pay_prior']*x + p['pay_motivation']*u
          + p['pay_score']*score + p['pay_history']*history + shock + noise)
    observed = pd.DataFrame(dict(office=office, prior=prior, x=x, eligible=eligible,
                                 km=km, score=score, history=history, enrolled=d,
                                 earnings=y0 + d*tau))
    audit = pd.DataFrame(dict(motivation=u, effect=tau, y0=y0, shock=shock, noise=noise,
                              near=d_near, far=d_far, yes=d_yes, no=d_no))
    assert (d_near >= d_far).all() and (d_yes >= d_no).all()
    assert np.array_equal(d, np.where(km == p['near_km'], d_near, d_far))
    return observed, audit


def self_test(seeds: Sequence[int] = (11, 22, 33, 44, 55)) -> pd.DataFrame:
    """Test each design within four SEs of its own target on fresh PS4 draws."""
    tests = []
    for seed in seeds:
        # Only adjustment needs the direct link from motivation to take-up removed.
        obs, audit = simulate(seed, {**P, 'take_motivation': 0.0})
        d, a = simulate(seed, P)
        movers = a.near > a.far
        assert movers.any() and (a.yes > a.no).any()
        cases = [
            ('Adjustment', obs, ('score','history'), audit.effect.mean()),
            ('IV', d, ('score','history'), a.effect[movers].mean()),
            ('RD', d, (), P['effect_at_cutoff'])
        ]
        for name, data, extra, target in cases:
            fit = estimate(data, name, extra, cutoff=P['cutoff'])
            error = (fit['estimate']-target)/fit['se']
            assert fit['se'] > 0 and abs(error) <= 4, (name, seed, target, fit)
            tests.append(dict(seed=seed, design=name, target=target,
                              estimate=fit['estimate'], se=fit['se'], error_in_se=error))
    # A test that can fail. The original world hides a common cause.
    original, latent = simulate(42, P)
    bad = adjust_effect(original, ('score','history'))
    assert abs(bad['estimate']-latent.effect.mean()) > 4*bad['se']
    return pd.DataFrame(tests)


if __name__ == '__main__':
    print(self_test().round(3).to_string(index=False))
    print('All recovery assertions and the negative control passed.')
