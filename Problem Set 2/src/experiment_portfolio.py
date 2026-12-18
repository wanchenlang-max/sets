"""A/B portfolio audit. Money columns are USD per rollout at a common reach."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import softmax


def simulate_portfolio(n: int, seed: int, *, share: float = 0.20,
                       lift: tuple[float, float] = (0.04, 0.12),
                       n_range: tuple[int, int] = (100, 3000),
                       sd: float = 1.0, reach: int = 100_000) -> pd.DataFrame:
    """Draw n independent experiments. 'n' in the log is sample size per arm.

    A minority have positive uniform lift in USD per user. 'true', 'est'
    and 'se' scale to a common rollout. 'p' tests positive lift at a fixed n.
    """
    if not (n > 0 and 0 <= share <= 1 and 0 < lift[0] < lift[1]
            and 1 <= n_range[0] <= n_range[1] and sd > 0 and reach > 0):
        raise ValueError("Check experiment count, prior, sample range, SD and reach.")
    rng = np.random.default_rng(seed)
    positive = rng.random(n) < share
    truth = np.where(positive, rng.uniform(*lift, size=n), 0.0)
    per_arm = rng.integers(n_range[0], n_range[1] + 1, size=n)
    se = sd * np.sqrt(2.0 / per_arm)
    est = truth + rng.normal(0.0, se)
    log = pd.DataFrame({"id": np.arange(1, n + 1), "n": per_arm,
                        "true": truth * reach, "est": est * reach, "se": se * reach})
    log["p"] = stats.norm.sf(log["est"] / log["se"])
    return log


def posterior(log: pd.DataFrame, *, share: float = 0.20,
              lift_usd: tuple[float, float] = (4000.0, 12000.0),
              nodes: int = 32) -> pd.DataFrame:
    """Integrate a spike and uniform slab, using only estimates and SEs.

    Defaults match the default simulator. Supply a matching prior in
    rollout dollars when changing the simulation's scale or prior.
    """
    if not (0 < share < 1 and 0 < lift_usd[0] < lift_usd[1] and nodes >= 2):
        raise ValueError("Invalid mixture or integration grid.")
    y = log["est"].to_numpy(float)[:, None]
    se = log["se"].to_numpy(float)[:, None]
    if not (np.isfinite(y).all() and np.isfinite(se).all() and (se > 0).all()):
        raise ValueError("Need finite estimates and positive finite SEs.")
    x, w = np.polynomial.legendre.leggauss(nodes)
    lo, hi = lift_usd
    values = np.r_[0.0, lo + (x + 1) * (hi - lo) / 2]
    prior = np.r_[1 - share, share * w / 2]
    log_weight = np.log(prior) - 0.5 * ((y - values) / se)**2
    weights = softmax(log_weight, axis=1)
    return pd.DataFrame({"prob_real": weights[:, 1:].sum(axis=1),
                         "forecast": weights @ values}, index=log.index)


def apply_rule(log: pd.DataFrame, rule: str, *, alpha: float = 0.05,
               cutoff: float = 0.50, share: float = 0.20,
               lift_usd: tuple[float, float] = (4000.0, 12000.0)) -> pd.Series:
    """Return a Boolean mask. No policy reads true effects."""
    if rule == "threshold" and 0 < alpha < 1:
        return log["p"] < alpha
    if rule == "shrinkage" and 0 <= cutoff <= 1:
        score = posterior(log, share=share, lift_usd=lift_usd)
        return score["prob_real"] > cutoff
    raise ValueError("Use 'threshold' or 'shrinkage' with valid cutoffs.")


def evaluate(log: pd.DataFrame, rule: str, **kwargs: float | tuple[float, float]
             ) -> dict[str, float | int]:
    """Audit a rule. A false shipment has exactly zero true lift in this model.

    The false-ship fraction is undefined when no experiment ships.
    """
    chosen = log.loc[apply_rule(log, rule, **kwargs), "true"]
    return {"realised_return": float(chosen.sum()),
            "ship_count": int(chosen.size),
            "false_ship_rate": float(chosen.eq(0).mean()) if len(chosen) else np.nan}


if __name__ == "__main__":
    demo = simulate_portfolio(200, 42)
    assert len(demo) == 200 and demo["id"].is_unique
    assert demo["n"].between(100, 3000).all() and (demo["se"] > 0).all()
    assert demo["p"].between(0, 1).all()
    assert demo.equals(simulate_portfolio(200, 42))
    assert apply_rule(pd.DataFrame({"p": [.049, .050]}), "threshold").tolist() == [True, False]
    for policy in ("threshold", "shrinkage"):
        flag = apply_rule(demo.drop(columns="true"), policy)
        audit = evaluate(demo, policy)
        assert flag.dtype == bool and int(flag.sum()) == audit["ship_count"]
        assert np.isclose(audit["realised_return"], demo.loc[flag, "true"].sum())
        assert 0 <= audit["false_ship_rate"] <= 1
        print(policy, audit)
    none = evaluate(pd.DataFrame({"p": [0.6], "true": [0.0]}), "threshold")
    assert none["ship_count"] == 0 and np.isnan(none["false_ship_rate"])
    print("All module checks passed.")
