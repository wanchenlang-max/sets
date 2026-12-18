"""Profile order logs and estimate basket values using explicit eligibility rules."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import trim_mean


def audit_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and percentages, dtype, skew and outliers by column.

    For each real numeric column, use nonmissing observations and count values
    strictly outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR]. Skew needs three observations
    and positive variation. Text and Boolean fields have no tail statistics.
    """
    report = pd.DataFrame(index=df.columns.copy())
    report.index.name = "column"
    report["dtype"] = df.dtypes.astype(str)
    report["missing_count"] = df.isna().sum()
    report["missing_pct"] = df.isna().mean() * 100
    report["skew"] = np.nan
    report["outlier_count"] = pd.Series(pd.NA, index=df.columns, dtype="Int64")

    for name in df.select_dtypes(include="number").columns:
        values = df[name].dropna()
        if values.empty or pd.api.types.is_complex_dtype(values.dtype):
            continue
        if len(values) >= 3 and values.nunique() > 1:
            report.loc[name, "skew"] = values.skew()
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        outside = (values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)
        report.loc[name, "outlier_count"] = int(outside.sum())

    return report


def robust_mean(
    x: pd.Series | np.ndarray | Sequence[float],
    method: str = "median",
    *,
    trim: float = 0.10,
    keep: pd.Series | np.ndarray | Sequence[bool] | None = None,
) -> float:
    """Compute a median, a two-sided trimmed mean or a rule-based mean.

    Use 'trimmed' to discard floor(trim * n) values at each end. For 'rule',
    pass a Boolean mask with True for eligible orders. Two Series must have
    identical indexes. Reject missing or infinite values in the selected set.
    """
    values = np.asarray(x)
    if values.ndim != 1 or method not in ("median", "trimmed", "rule"):
        raise ValueError("Use one vector and method 'median', 'trimmed' or 'rule'.")

    if method == "rule":
        if isinstance(x, pd.Series) and isinstance(keep, pd.Series):
            if not x.index.equals(keep.index):
                raise ValueError("Value and eligibility indexes must match.")
        mask = np.asarray(keep)
        if mask.shape != values.shape or mask.dtype.kind != "b":
            raise ValueError("Supply one Boolean eligibility flag per order.")
        values = values[mask]
    elif keep is not None:
        raise ValueError("Use keep only with method='rule'.")

    if values.size == 0 or pd.isna(values).any():
        raise ValueError("Selected values must be nonempty and complete.")
    values = values.astype(float)
    if not np.isfinite(values).all():
        raise ValueError("Selected amounts must be finite.")
    if method == "median":
        return float(np.median(values))
    if method == "trimmed":
        if not 0 <= trim < 0.5:
            raise ValueError("Use a per-tail trim in [0, 0.5).")
        return float(trim_mean(values, trim))
    return float(values.mean())


if __name__ == "__main__":
    demo = pd.DataFrame({
        "basket_value": [12, 18, 21, 29, 1500, 70],
        "segment": ["consumer"] * 4 + ["B2B", "consumer"],
        "status": ["completed"] * 5 + ["cancelled"],
    })
    include = demo["segment"].eq("consumer") & demo["status"].eq("completed")
    print(audit_report(demo).to_string())
    print("Completed consumer mean (USD)", robust_mean(demo["basket_value"], "rule", keep=include))
