"""ECON 5200 PS3. Lab 11 did_utils, extended for board-level inference.

The clean ATT functions exclude already-treated controls. The inference
functions test the agency's original TWFE coefficient, a different estimand.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Lab 11, Ship It. The five original helpers are retained.
NEVER = 10 ** 9      # the cohort of a never-treated unit: later than any period


def two_by_two(df: pd.DataFrame, outcome: str, treated: str, post: str) -> float:
    """The canonical 2x2: difference of differences of the four group means."""
    g = df.groupby([treated, post])[outcome].mean()
    return (g[1, 1] - g[1, 0]) - (g[0, 1] - g[0, 0])


def att_by_cohort_period(df: pd.DataFrame, time: str, outcome: str,
                         cohort: str) -> pd.DataFrame:
    """ATT(g, t) for every cohort g and period t >= g.

    Controls are units NOT YET treated at t, never units already treated.
    The baseline is period g - 1, the last period before cohort g is treated.
    Returns one row per (g, t): the event time e = t - g, the estimate, and
    the number of treated units it rests on.
    """
    out = []
    cohorts = sorted(c for c in df[cohort].unique() if c < NEVER)
    for g in cohorts:
        tr = df[df[cohort] == g]
        for t in sorted(df.loc[df[time] >= g, time].unique()):
            co = df[df[cohort] > t]              # not yet treated at t
            if co.empty or (tr[time] == g - 1).sum() == 0:
                continue                         # no control left, or no baseline period
            d_tr = (tr.loc[tr[time] == t, outcome].mean()
                    - tr.loc[tr[time] == g - 1, outcome].mean())
            d_co = (co.loc[co[time] == t, outcome].mean()
                    - co.loc[co[time] == g - 1, outcome].mean())
            out.append({"g": g, "t": t, "e": t - g,
                        "att": d_tr - d_co, "n": int((tr[time] == t).sum())})
    return pd.DataFrame(out)


def overall_att(cells: pd.DataFrame) -> float:
    """Size-weighted average of the ATT(g, t) cells."""
    return float(np.average(cells["att"], weights=cells["n"]))


def event_study(cells: pd.DataFrame) -> pd.DataFrame:
    """Average the ATT(g, t) cells by event time e = t - g, weighted by size.

    Negative e would be pre-treatment periods. They are a diagnostic, not a
    test: estimates near zero are consistent with parallel trends and do not
    establish it.
    """
    rows = []
    for e, group in cells.groupby("e"):
        rows.append({"e": e, "att": np.average(group["att"], weights=group["n"])})
    return pd.DataFrame(rows)


def cluster_se_ratio(fit_iid: Any, fit_clustered: Any, param: str) -> float:
    """How many times larger the clustered standard error is than the iid one."""
    return float(fit_clustered.bse[param] / fit_iid.bse[param])


# Lab 11, Diagnosis 2. Expose clean_att through the generic Ship It functions.
def clean_att(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Return the lab's cohort-time contrasts and weighted ATT on a complete panel."""
    cells = att_by_cohort_period(df, "t", "y", "g")
    if cells.empty:
        raise ValueError("No comparisons with eligible controls and an observed baseline.")
    return cells, overall_att(cells)


def clustered_inference(df: pd.DataFrame, formula: str = 'y ~ D + C(county) + C(t)',
                        unit: str = 'county', cluster: str = 'board',
                        term: str = 'D') -> pd.DataFrame:
    """Report the same OLS estimate with iid, unit CR1 and assignment CR1 inference."""
    model = smf.ols(formula, data=df, missing='raise')
    fits = {'iid': model.fit()}
    for column in (unit, cluster):
        if df[column].isna().any() or df[column].nunique() < 2:
            raise ValueError('Cluster IDs must be observed and have at least two levels.')
        fits[column] = model.fit(cov_type='cluster', use_t=True, cov_kwds={
            'groups': df[column].to_numpy(), 'use_correction': True, 'df_correction': True})
    rows = []
    for label, fit in fits.items():
        dof = fit.df_resid if label == 'iid' else df[label].nunique() - 1
        rows.append((label, fit.params[term], fit.bse[term], fit.tvalues[term], dof, fit.pvalues[term]))
    return pd.DataFrame(rows, columns=['method','estimate','se','t','df','p']).set_index('method')


def wild_cluster_bootstrap(df: pd.DataFrame, cluster: str = "board") -> dict:
    """Test H0: beta_D = 0 in a county/year FE regression with eight boards.

    All rows are used. D must be binary and common to a board in each year.
    Return two-sided CR1 t(7) and restricted wild p-values, the observed t,
    the inclusive tail count, and all t_star draws with signs and labels.
    """
    cols = list(dict.fromkeys(["y", "D", "county", "t", cluster]))
    if not df.columns.is_unique or not set(cols).issubset(df.columns):
        raise ValueError(f"Expected unambiguous columns {cols}.")
    d = df[cols].copy()
    if d.isna().any().any():
        raise ValueError("Missing outcome, treatment, fixed effect or cluster.")
    for col in ["y", "D"]:
        d[col] = pd.to_numeric(d[col], errors="raise").astype(float)
    if not np.isfinite(d[["y", "D"]].to_numpy()).all():
        raise ValueError("y and D must be finite.")
    g, labels = pd.factorize(d[cluster], sort=True)
    G = len(labels)
    if G != 8:
        raise ValueError("Exactly eight clusters are required.")
    if cluster != "board" and "board" in df:
        pairs = df[["board", cluster]].drop_duplicates()
        if pairs["board"].isna().any() or len(pairs) != G or pairs["board"].nunique() != G:
            raise ValueError("The supplied clusters must match the board partition.")
    if d.duplicated(["county", "t"]).any():
        raise ValueError("Duplicate county-year.")
    if d.groupby("county", observed=True)[cluster].nunique().gt(1).any():
        raise ValueError("Each county must belong to a single board.")
    if not d.D.isin([0, 1]).all() or (
        d.groupby([cluster, "t"], observed=True).D.nunique().gt(1).any()
    ):
        raise ValueError("D must be binary and constant within board-year.")

    model = smf.ols("y ~ D + C(county) + C(t)", data=d, missing="raise")
    X = model.exog
    n, k = X.shape
    if n <= k or np.linalg.matrix_rank(X) < k:
        raise ValueError("Singular design or no residual degrees of freedom.")
    j = model.exog_names.index("D")
    null = smf.ols("y ~ C(county) + C(t)", data=d, missing="raise").fit()
    actual = model.fit(cov_type="cluster", use_t=True, cov_kwds={
        "groups": g, "use_correction": True, "df_correction": True
    })

    # Each row is one distinct vector, each column corresponds to labels[b].
    bits = (np.arange(2**G)[:, None] >> np.arange(G)) & 1
    signs = 2 * bits - 1
    y0 = np.asarray(null.fittedvalues)[:, None]
    u0 = np.asarray(null.resid)[:, None]
    Y = y0 + u0 * signs[:, g].T

    # One OLS projection for all 256 columns. Each has its own residuals.
    P = model.pinv_wexog
    B = P @ Y
    U = Y - X @ B
    # Row j of P is the linear map from outcomes to the D coefficient.
    H = (g[:, None] == np.arange(G)).astype(float)
    scores = H.T @ (P[j, :, None] * U)
    cr1 = (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(cr1 * np.sum(scores**2, axis=0))

    # Reject zero standard errors, including numerical noise from perfect fits.
    all_se = np.r_[actual.bse["D"], se]
    scales = np.linalg.norm(np.column_stack((model.endog, Y)), axis=0)
    floor = 100 * np.finfo(float).eps * np.linalg.norm(P[j]) * scales
    if not np.isfinite(all_se).all() or np.any(all_se <= floor):
        raise ValueError("Undefined or numerically zero cluster standard error.")
    t = float(actual.tvalues["D"])
    p_cluster = float(actual.pvalues["D"])
    t_star = B[j] / se
    if not np.isfinite(np.r_[t, p_cluster, t_star]).all():
        raise ValueError("Undefined test statistic or p-value.")
    np.testing.assert_allclose(t_star, -t_star[::-1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(t_star[[0, -1]], [-t, t], rtol=1e-10, atol=1e-10)
    a = np.abs(t_star)
    ties = np.isclose(a, abs(t), rtol=1e-10, atol=1e-10)
    n_extreme = int(np.count_nonzero((a >= abs(t)) | ties))
    return dict(t=t, p_cluster=p_cluster, p_wild=n_extreme / len(signs),
                n_extreme=n_extreme, signs=signs, t_star=t_star,
                labels=np.asarray(labels))


if __name__ == "__main__":
    # Exercise all helpers on a small deterministic fixture, separate from the study.
    raw = []
    for b, g in enumerate([3, 3, 4, 4, 5, 5, NEVER, NEVER]):
        for i in (2*b, 2*b+1):
            for t in range(7):
                d = int(t >= g)
                y = i + .15*t + d*(1 + .5*(t-g)) + .3*np.cos((i+1)*(t+1))
                raw.append((i, b, g, t, d, y))
    sample = pd.DataFrame(raw, columns=['county','board','g','t','D','y'])
    toy = pd.DataFrame({'A':[0,0,1,1], 'B':[0,1,0,1], 'y':[3,4,2,5]})
    assert two_by_two(toy, 'y', 'A', 'B') == 2.
    a, att = clean_att(sample)
    assert np.isclose(overall_att(a), att) and len(a) == 9
    assert len(event_study(a)) == 4
    tab = clustered_inference(sample)
    result = wild_cluster_bootstrap(sample)
    assert np.isclose(tab.loc['board','t'], result['t'])
    assert result['signs'].shape == (256,8) and 2 <= result['n_extreme'] <= 256
    assert np.allclose(result['t_star'], -result['t_star'][::-1])
    print('Module checks passed.')
