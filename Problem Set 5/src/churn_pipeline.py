"""ECON 5200 PS5. Cross-validated churn classification and scenario valuation.

Use pre-offer idle_days, sessions, tickets, tenure and segment. Outcomes are
observed churn (1 for cancelled). All currency amounts are in US dollars.
Run this file as a script for a standalone synthetic demonstration.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, log_loss, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["idle_days", "sessions", "tickets", "tenure"]
CAT = ["segment"]
CUSTOMER_VALUE = 150


def build_pipeline(model: BaseEstimator | None = None) -> Pipeline:
    """Return an unfitted pipeline. Pass the entire object to cross-validation."""
    num = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)], remainder="drop")
    classifier = LogisticRegression(max_iter=1000) if model is None else clone(model)
    return Pipeline([("prep", prep), ("model", classifier)])


def top_rows(score: np.ndarray, depth: float) -> np.ndarray:
    """Highest scores first. Keep original row order on ties."""
    if not 0 < depth <= 1 or round(depth * len(score)) < 1:
        raise ValueError("Depth must select at least one customer and at most the cohort.")
    return np.argsort(-np.asarray(score, dtype=float), kind="stable")[:round(depth * len(score))]


def outcomes(X: pd.DataFrame, y: pd.Series | np.ndarray) -> np.ndarray:
    """Check row identity when available, and require one binary label per account."""
    if isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("Align the outcome and feature indices before scoring.")
    a = np.asarray(y)
    if a.shape != (len(X),) or not np.isin(a, [0, 1]).all():
        raise ValueError("Expected one binary outcome per row.")
    return a.astype(int)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Equal-count risk groups with Wilson intervals for observed churn."""
    rows = []
    z = stats.norm.ppf(0.975)
    for group in np.array_split(np.argsort(p, kind="stable"), min(bins, len(y))):
        n, obs = len(group), y[group].mean()
        denom = 1 + z**2 / n
        center = (obs + z**2 / (2*n)) / denom
        radius = z * np.sqrt(obs*(1-obs)/n + z**2/(4*n*n)) / denom
        rows.append((n, p[group].mean(), obs, center-radius, center+radius))
    return pd.DataFrame(rows, columns=["n", "forecast", "observed", "lower", "upper"])


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series | np.ndarray) -> dict[str, float]:
    """Score ranking, threshold decisions, calibration and top-decile concentration."""
    a = outcomes(X, y)
    if np.unique(a).size != 2:
        raise ValueError("Both churn classes are needed for ROC AUC.")
    p = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(a, p >= 0.5, labels=[0, 1]).ravel()
    cal = calibration_table(a, p)
    prec10 = a[top_rows(p, .10)].mean()
    result = {
        "prevalence": a.mean(), "mean_forecast": p.mean(),
        "average_precision": average_precision_score(a, p), "roc_auc": roc_auc_score(a, p),
        "log_loss": log_loss(a, p), "brier": brier_score_loss(a, p),
        "brier_null": a.mean() * (1 - a.mean()),
        "ece_10": np.average(abs(cal.forecast - cal.observed), weights=cal.n),
        "max_bin_error": abs(cal.forecast - cal.observed).max(),
        "accuracy": (tp + tn) / len(a), "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn), "specificity": tn / (tn + fp),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision_10": prec10, "recall_10": a[top_rows(p, .10)].sum() / a.sum(),
        "lift_10": prec10 / a.mean(), "TN": tn, "FP": fp, "FN": fn, "TP": tp
    }
    return {name: float(value) for name, value in result.items()}


def targeting_value(model: Pipeline, X: pd.DataFrame, y: pd.Series | np.ndarray,
                    cost: float, depth: float, save_rate: float) -> float:
    """Net retained dollars under the stated constant-save scenario.

    Use observed churn in the chosen prefix as a proxy for would-be churn.
    Charge every offer. This scenario has no causal interpretation on mixed-policy data.
    """
    if not np.isfinite(cost) or cost < 0 or not 0 <= save_rate <= 1:
        raise ValueError("Cost must be finite and nonnegative, and save_rate in [0, 1].")
    a = outcomes(X, y)
    top = top_rows(model.predict_proba(X)[:, 1], depth)
    return float(CUSTOMER_VALUE * save_rate * a[top].sum() - cost * len(top))


def check_prep_fitted_on(model: Pipeline, X_train: pd.DataFrame) -> None:
    """Verify fitted preprocessing against a fresh fit on only the stated rows."""
    ref = clone(model["prep"]).fit(X_train)
    got = model["prep"]
    msg = "Preprocessing learned from rows outside X_train or used a different fit."
    a, b = got.named_transformers_, ref.named_transformers_
    assert np.all(a["num"]["scale"].n_samples_seen_ == len(X_train)), msg
    for step, attr in [("fill", "statistics_"), ("scale", "mean_"), ("scale", "scale_")]:
        found = getattr(a["num"][step], attr)
        expected = getattr(b["num"][step], attr)
        assert np.allclose(found, expected, rtol=1e-10, atol=1e-12, equal_nan=True), msg
    assert np.array_equal(a["cat"]["fill"].statistics_, b["cat"]["fill"].statistics_), msg
    assert np.array_equal(got.get_feature_names_out(), ref.get_feature_names_out()), msg
    assert np.allclose(got.transform(X_train), ref.transform(X_train),
                       rtol=1e-10, atol=1e-12), msg


def verify_leaks(model: Pipeline, X_train: pd.DataFrame, X_other: pd.DataFrame) -> None:
    """A positive and two negative controls using copies of a fitted pipeline."""
    check_prep_fitted_on(model, X_train)
    print("PASS | Training-only transformation reproduced.")
    combined = pd.concat([X_train, X_other])
    all_rows, scale_only = deepcopy(model), deepcopy(model)
    all_rows["prep"].fit(combined)
    num = scale_only["prep"].named_transformers_["num"]
    num["scale"].fit(num["fill"].transform(combined[NUM]))
    for label, broken in [("all transforms", all_rows), ("scaler alone", scale_only)]:
        try:
            check_prep_fitted_on(broken, X_train)
        except AssertionError as error:
            print(f"PASS | Rejected leakage in {label}. {error}")
        else:
            raise AssertionError(f"Guard missed leakage in {label}.")


def main() -> None:
    """Fit and validate a small synthetic example independent of the notebook."""
    rng = np.random.default_rng(176)
    n = 2400
    X = pd.DataFrame({"idle_days": rng.integers(0, 31, n),
                      "sessions": rng.integers(0, 25, n).astype(float),
                      "tickets": rng.integers(0, 5, n), "tenure": rng.integers(1, 49, n),
                      "segment": rng.choice(["Annual", "Monthly", "Trial"], n)})
    chance = .10 + .01 * X.idle_days + .18 * (X.segment == "Trial")
    y = (rng.random(n) < chance).astype(int)
    X.loc[rng.random(n) < .12, "sessions"] = np.nan
    tr, te, yt, ye = train_test_split(X, y, test_size=.25, random_state=91, stratify=y)
    folds = StratifiedKFold(3, shuffle=True, random_state=92)
    search = GridSearchCV(build_pipeline(), {"model__C": [.1, 1., 10.]},
                          scoring="average_precision", cv=folds, error_score="raise")
    fitted = search.fit(tr, yt).best_estimator_
    verify_leaks(fitted, tr, te)
    report = evaluate(fitted, te, ye)
    assert 0 <= report["average_precision"] <= 1
    print({k: round(v, 4) for k, v in report.items()})
    print("Scenario net USD at 10%:", targeting_value(fitted, te, ye, 9, .1, .25))


if __name__ == "__main__":
    main()
