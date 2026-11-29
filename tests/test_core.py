import numpy as np
import pandas as pd
import pytest
from fais.market_data import validate_ohlcv, MarketDataError
from fais.features import build_features, FEATURE_COLUMNS
from fais.risk import size_position
from fais.model import train_chronological

def sample(n=500):
    rng=np.random.default_rng(9); close=1.1+np.cumsum(rng.normal(0,.0005,n))
    op=np.r_[close[0],close[:-1]]
    return pd.DataFrame({"timestamp":pd.date_range("2024-01-01",periods=n,freq="h",tz="UTC"),
      "open":op,"high":np.maximum(op,close)+.0002,"low":np.minimum(op,close)-.0002,
      "close":close,"volume":1})

def test_validate_sorts_and_deduplicates():
    x=sample().iloc[::-1]
    y=validate_ohlcv(x)
    assert y.timestamp.is_monotonic_increasing
    assert y.timestamp.is_unique

def test_validate_rejects_bad_ohlc():
    x=sample(); x.loc[0,"high"]=0.1
    with pytest.raises(MarketDataError): validate_ohlcv(x)

def test_features_are_finite_after_warmup():
    f=build_features(sample())
    assert set(FEATURE_COLUMNS).issubset(f.columns)
    assert f.iloc[100][FEATURE_COLUMNS].notna().all()

def test_risk_blocks_daily_loss_and_caps_size():
    assert not size_position(10000,1.1,1.09,daily_loss_fraction=.02).allowed
    decision=size_position(10000,1.1,1.09)
    assert decision.allowed and decision.risk_amount==50
    assert decision.units==pytest.approx(5000)

def test_chronological_model_split():
    result=train_chronological(sample())
    assert result.metrics["test_start_index"] > 0
    assert result.metrics["test_rows"] >= 20


def test_model_save_is_atomic_and_loadable(tmp_path):
    from fais.model import save_model, load_model
    result = train_chronological(sample())
    path = tmp_path / "models" / "eurusd.joblib"
    save_model(result, str(path))
    bundle = load_model(str(path))
    assert path.exists()
    assert bundle["features"] == result.feature_columns
    assert bundle["metrics"]["test_rows"] == result.metrics["test_rows"]


def test_model_training_and_prediction_share_model_directory(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import fais.api as api_module
    monkeypatch.setattr(api_module, "settings", SimpleNamespace(
        model_dir=str(tmp_path / "models"), data_dir=str(tmp_path / "data"),
        twelve_data_api_key=None, oanda_api_token=None, oanda_env="practice"))
    # This unit test exercises persistence/prediction plumbing with an explicit
    # non-synthetic fixture; synthetic fallback is intentionally blocked in production.
    monkeypatch.setattr(api_module, "get_data", lambda symbol: (sample(), "test fixture: supplied OHLCV"))
    train_model, predict_model = api_module.train_model, api_module.predict_model
    train_result = train_model("EUR/USD")
    assert train_result["status"] == "trained"
    prediction = predict_model("EUR/USD")
    assert prediction["symbol"] == "EUR/USD"
    assert prediction["prediction"] in {"BUY", "SELL", "HOLD"}



def test_walk_forward_fold_count_is_bounded():
    from fais.model import walk_forward_validate
    result = walk_forward_validate(sample(), train_window=100,
                                   test_window=20, max_folds=2)
    assert result["metrics"]["folds"] <= 2
    assert result["metrics"]["max_folds"] == 2
