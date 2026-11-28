import pandas as pd
import pytest
from fais.portfolio import correlation_report

def test_correlation_report_flags_correlated_series():
    base = pd.Series([i / 1000 for i in range(100)])
    returns = pd.DataFrame({"EUR/USD": base, "GBP/USD": base * 1.01,
                            "XAU/USD": pd.Series(range(100, 0, -1)) / 1000})
    report = correlation_report(returns)
    pair = next(p for p in report["pairs"] if p["left"] == "EUR/USD" and p["right"] == "GBP/USD")
    assert pair["high_correlation"] is True
    assert pair["correlation"] == pytest.approx(1.0)

def test_correlation_requires_two_series():
    with pytest.raises(ValueError):
        correlation_report(pd.DataFrame({"EUR/USD": [0.1] * 40}))
