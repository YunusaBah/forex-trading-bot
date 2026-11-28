import pytest
from fais.portfolio import assess_portfolio_risk


def sample_payload():
    return {
        "account_equity": 10000,
        "positions": [
            {"symbol": "EUR/USD", "side": "BUY", "notional": 10000, "stop_loss_pct": 0.01},
            {"symbol": "GBP/USD", "side": "SELL", "notional": 8000, "stop_loss_pct": 0.01},
        ],
        "correlations": {"EUR/USD": {"GBP/USD": -0.8}},
    }


def test_portfolio_risk_uses_absolute_correlation_conservatively():
    result = assess_portfolio_risk(sample_payload())
    assert result["decision"] == "ALLOW"
    assert result["correlation_adjusted_stop_risk"] == pytest.approx((29200) ** 0.5)
    assert result["execution"] == "manual_only_no_orders_sent"


def test_missing_correlation_gets_no_diversification_credit():
    payload = sample_payload()
    payload.pop("correlations")
    result = assess_portfolio_risk(payload)
    assert result["correlation_adjusted_stop_risk"] == pytest.approx(180)
    assert result["correlation_adjusted_stop_risk"] == result["standalone_stop_risk"]


def test_daily_loss_and_leverage_limits_block():
    payload = sample_payload()
    payload["daily_loss_fraction"] = 0.02
    payload["limits"] = {"max_gross_leverage": 1.0}
    result = assess_portfolio_risk(payload)
    assert not result["allowed"]
    assert len(result["reasons"]) >= 2


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 0])
def test_invalid_equity_rejected(bad):
    with pytest.raises(ValueError):
        assess_portfolio_risk({"account_equity": bad, "positions": []})


def test_duplicate_instrument_rejected():
    payload = sample_payload()
    payload["positions"].append(payload["positions"][0])
    with pytest.raises(ValueError, match="one net position"):
        assess_portfolio_risk(payload)


def test_invalid_correlation_rejected():
    payload = sample_payload()
    payload["correlations"]["EUR/USD"]["GBP/USD"] = 1.5
    with pytest.raises(ValueError):
        assess_portfolio_risk(payload)


def test_empty_portfolio_allowed():
    result = assess_portfolio_risk({"account_equity": 5000, "positions": []})
    assert result["allowed"]
    assert result["correlation_adjusted_stop_risk"] == 0
