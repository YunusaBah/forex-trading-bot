"""Timestamp-aligned multi-instrument correlation diagnostics."""
import pandas as pd


def correlation_report(returns: pd.DataFrame, min_observations: int = 30,
                       high_correlation_threshold: float = 0.75) -> dict:
    if returns.empty or returns.shape[1] < 2:
        raise ValueError("At least two return series are required")
    clean = returns.replace([float("inf"), float("-inf")], pd.NA)
    corr = clean.corr(min_periods=min_observations)
    pairs = []
    for i, left in enumerate(corr.columns):
        for right in corr.columns[i + 1:]:
            value = corr.loc[left, right]
            if pd.notna(value):
                pairs.append({"left": str(left), "right": str(right),
                              "correlation": float(value),
                              "high_correlation": abs(float(value)) >= high_correlation_threshold})
    counts = {str(col): int(clean[col].count()) for col in clean.columns}
    return {
        "method": "Pearson correlation of timestamp-aligned close-to-close returns",
        "observations": counts,
        "correlation_matrix": {str(row): {str(col): (None if pd.isna(corr.loc[row, col]) else float(corr.loc[row, col])) for col in corr.columns} for row in corr.index},
        "pairs": pairs,
        "high_correlation_threshold": high_correlation_threshold,
        "minimum_observations": min_observations,
    }
