from pathlib import Path
import hashlib
import time
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from .config import settings
from .market_data import TwelveDataProvider, OandaClient, load_csv
from .features import build_features
from .model import train_chronological, save_model, load_model, walk_forward_validate
from .backtest import run_backtest, compare_strategies
from .paper import PaperJournal
from .portfolio import correlation_report, assess_portfolio_risk
from .mt5_adapter import MT5ReadOnlyAdapter, MT5Unavailable, MT5DemoRequired
from .market_guard import assess_market_freshness

app = FastAPI(title="FAIS Forex Intelligence API", version="0.5.0",
    description="Research and paper-analysis tools. Broker execution is intentionally not exposed.")
journal = PaperJournal(settings.database_path, settings.database_url)
SUPPORTED = {"EUR/USD", "GBP/USD", "XAU/USD"}

def canonical_symbol(value: str) -> str:
    value = value.upper().replace("_", "/")
    if "/" not in value and len(value) == 6:
        value = value[:3] + "/" + value[3:]
    if value not in SUPPORTED:
        raise HTTPException(400, "Supported symbols: EUR/USD, GBP/USD, XAU/USD")
    return value

def symbol_key(symbol: str) -> str:
    return symbol.replace("/", "_")

def _get_data_uncached(symbol: str = "EUR/USD"):
    symbol = canonical_symbol(symbol)
    key = symbol_key(symbol)
    historical = Path(settings.data_dir) / "historical" / "histdata" / f"{symbol.replace("/", "").lower()}_h1_histdata.csv"
    live_demo = Path(settings.data_dir) / "live" / "mt5_demo" / f"{symbol.replace("/", "").lower()}_h1_mt5_demo.csv"
    candidates = [
        (historical, "HistData.com historical bid candles"),
        (live_demo, "MetaQuotes-Demo recorded completed candles"),
        (Path(settings.data_dir) / f"market_{key}.csv", "user-provided CSV"),
    ]
    if symbol == "EUR/USD":
        candidates.append((Path(settings.data_dir) / "market.csv", "user-provided CSV"))
    for csv, label in candidates:
        if csv.exists():
            return load_csv(csv), f"{label} ({csv.name})"
    if settings.twelve_data_api_key:
        return TwelveDataProvider(settings.twelve_data_api_key).fetch(symbol=symbol), "Twelve Data API"
    if settings.oanda_api_token:
        return OandaClient(settings.oanda_api_token, settings.oanda_env).fetch(symbol=symbol), f"OANDA {settings.oanda_env} read-only candles"
    import numpy as np
    seed = int(hashlib.sha256(symbol.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    n = 720
    anchor = {"EUR/USD": 1.085, "GBP/USD": 1.270, "XAU/USD": 2350.0}[symbol]
    scale = 0.00042 if symbol != "XAU/USD" else 1.8
    drift = 0.000015 if symbol != "XAU/USD" else 0.025
    close = anchor + np.cumsum(rng.normal(drift, scale, n) +
        scale * 0.28 * np.sin(np.linspace(0, 8 * np.pi, n)))
    op = pd.Series(close).shift(1).fillna(close[0]).to_numpy()
    wick = rng.uniform(scale * .1, scale * .55, n)
    return pd.DataFrame({
        "timestamp": pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"), periods=n, freq="h"),
        "open": op, "high": np.maximum(op, close) + wick,
        "low": np.minimum(op, close) - wick, "close": close, "volume": 0,
    }), "synthetic demonstration data"


_DATA_CACHE: dict[str, tuple[float, pd.DataFrame, str]] = {}
_DATA_CACHE_TTL_SECONDS = 60

def get_data(symbol: str = "EUR/USD"):
    """Cache provider/demo candles briefly to limit duplicate provider calls."""
    symbol = canonical_symbol(symbol)
    now = time.monotonic()
    cached = _DATA_CACHE.get(symbol)
    if cached and now - cached[0] < _DATA_CACHE_TTL_SECONDS:
        return cached[1].copy(), cached[2]
    frame, source = _get_data_uncached(symbol)
    _DATA_CACHE[symbol] = (now, frame.copy(), source)
    return frame, source

@app.get("/", response_class=HTMLResponse)
def dashboard():
    path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    return path.read_text(encoding="utf-8") if path.exists() else "<h1>FAIS API is running</h1>"

@app.get("/health")
def health():
    return {"status": "ok", "version": "0.5.0", "mode": "research_paper",
        "storage_backend": "postgresql" if settings.database_url else "sqlite_local_or_ephemeral",
        "live_trading_enabled": False, "broker_connected": False}

@app.get("/v1/market")
def market(symbol: str = "EUR/USD"):
    symbol = canonical_symbol(symbol)
    try:
        frame, source = get_data(symbol)
        last = frame.iloc[-1]
        latest_time = pd.Timestamp(last.timestamp)
        age_seconds = max(0.0, (pd.Timestamp.now(tz="UTC") - latest_time).total_seconds())
        return {"symbol": symbol, "source": source, "synthetic": source.startswith("synthetic"),
            "bars": len(frame), "latest_bar_age_seconds": age_seconds,
            "latest_bar_stale_over_3h": age_seconds > 3 * 60 * 60,
            "latest": {k: str(v) if k == "timestamp" else float(v) for k, v in last.items()},
            "history": [float(v) for v in frame.close.tail(180)]}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, "Market data unavailable; verify the selected provider and data file.") from exc

@app.get("/v1/analyze")
def analyze(symbol: str = "EUR/USD"):
    symbol = canonical_symbol(symbol)
    try:
        frame, source = get_data(symbol)
        f = build_features(frame).iloc[-1]
        action = "HOLD"
        if f.ema_gap_20 > 0 and f.macd_gap > 0 and 50 < f.rsi_14 < 70:
            action = "BUY"
        elif f.ema_gap_20 < 0 and f.macd_gap < 0 and 30 < f.rsi_14 < 50:
            action = "SELL"
        rationale = "Transparent technical rule baseline; not a calibrated probability."
        result = {"symbol": symbol, "timeframe": "H1", "source": source,
            "signal": {"action": action, "confidence": 0.0, "rationale": rationale},
            "features": {k: float(f[k]) for k in f.index if pd.notna(f[k])}}
        journal.record_signal(symbol, action, 0.0, rationale, result)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, "Analysis failed; verify market data and storage configuration.") from exc

@app.get("/v1/backtest")
def backtest(symbol: str = "EUR/USD",
             strategy: str = Query("trend_following", pattern="^(trend_following|mean_reversion)$"),
             spread_bps: float = Query(1.5, ge=0, le=100),
             slippage_bps: float = Query(0.5, ge=0, le=100),
             commission_bps: float = Query(0.2, ge=0, le=100)):
    symbol = canonical_symbol(symbol)
    try:
        frame, source = get_data(symbol)
        result = run_backtest(frame, strategy=strategy, spread_bps=spread_bps,
                              slippage_bps=slippage_bps, commission_bps=commission_bps)
        result["symbol"], result["data_source"] = symbol, source
        result["synthetic_data_warning"] = source.startswith("synthetic")
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Backtest could not run; verify the selected dataset and parameters.") from exc

@app.get("/v1/backtest/compare")
def backtest_compare(symbol: str = "EUR/USD",
                     spread_bps: float = Query(1.5, ge=0, le=100),
                     slippage_bps: float = Query(0.5, ge=0, le=100),
                     commission_bps: float = Query(0.2, ge=0, le=100)):
    symbol = canonical_symbol(symbol)
    try:
        frame, source = get_data(symbol)
        result = compare_strategies(frame, spread_bps=spread_bps,
            slippage_bps=slippage_bps, commission_bps=commission_bps)
        result["symbol"], result["data_source"] = symbol, source
        result["synthetic_data_warning"] = source.startswith("synthetic")
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Strategy comparison failed; verify the selected dataset and parameters.") from exc

@app.post("/v1/model/train")
def train_model(symbol: str = "EUR/USD"):
    symbol = canonical_symbol(symbol)
    try:
        frame, source = get_data(symbol)
        if source.startswith("synthetic"):
            raise HTTPException(
                409,
                "Training blocked: FAIS is using synthetic demonstration data. "
                "Import a real historical dataset or configure a live market-data provider first."
            )
        result = train_chronological(frame)
        Path(settings.model_dir).mkdir(parents=True, exist_ok=True)
        save_model(result, str(Path(settings.model_dir) / f"model_{symbol_key(symbol)}.joblib"))
        return {"status": "trained", "symbol": symbol, "source": source,
            "metrics": result.metrics,
            "warning": "Single chronological holdout is a research diagnostic, not proof of profitability."}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Model training failed; verify there is sufficient labelled history.") from exc

@app.get("/v1/model/predict")
def predict_model(symbol: str = "EUR/USD"):
    symbol = canonical_symbol(symbol)
    path = Path(settings.model_dir) / f"model_{symbol_key(symbol)}.joblib"
    if not path.exists():
        raise HTTPException(409, "Train this symbol's local model first using POST /v1/model/train")
    try:
        frame, source = get_data(symbol)
        bundle = load_model(str(path))
        features = build_features(frame).dropna()
        row = features[bundle["features"]].iloc[[-1]]
        model = bundle["model"]
        prediction = int(model.predict(row)[0])
        probabilities = model.predict_proba(row)[0]
        classes = [int(x) for x in model.classes_]
        return {"symbol": symbol, "source": source,
            "prediction": {1: "BUY", -1: "SELL", 0: "HOLD"}[prediction],
            "confidence": float(max(probabilities)),
            "class_probabilities": {str(c): float(p) for c, p in zip(classes, probabilities)},
            "model_metrics": bundle["metrics"],
            "warning": "Model class score is not a calibrated probability of profit."}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Model prediction failed; retrain the model for this symbol.") from exc

@app.get("/v1/model/walk-forward")
def walk_forward(symbol: str = "EUR/USD",
                 train_window: int = Query(500, ge=100, le=5000),
                 test_window: int = Query(200, ge=20, le=2000),
                 horizon: int = Query(3, ge=1, le=48),
                 max_folds: int = Query(10, ge=1, le=20)):
    symbol = canonical_symbol(symbol)
    try:
        frame, source = get_data(symbol)
        result = walk_forward_validate(frame, horizon=horizon,
            train_window=train_window, test_window=test_window, max_folds=max_folds)
        result["symbol"], result["source"] = symbol, source
        result["predictions"] = result["predictions"][-50:]
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Walk-forward validation failed; provide a longer history.") from exc

@app.get("/v1/model/walk-forward-backtest")
def walk_forward_backtest(symbol: str = "EUR/USD",
                          train_window: int = Query(500, ge=100, le=5000),
                          test_window: int = Query(200, ge=20, le=2000),
                          horizon: int = Query(3, ge=1, le=48),
                          max_folds: int = Query(10, ge=1, le=20),
                          spread_bps: float = Query(1.5, ge=0, le=100),
                          slippage_bps: float = Query(0.5, ge=0, le=100),
                          commission_bps: float = Query(0.2, ge=0, le=100)):
    """Backtest only predictions generated by purged, past-only walk-forward folds."""
    symbol = canonical_symbol(symbol)
    try:
        frame, source = get_data(symbol)
        validation = walk_forward_validate(frame, horizon=horizon,
            train_window=train_window, test_window=test_window, max_folds=max_folds)
        oos_signals = {int(item["index"]): int(item["prediction"])
                       for item in validation["predictions"]}
        result = run_backtest(frame, strategy="walk_forward_ml",
            signals_by_index=oos_signals, spread_bps=spread_bps,
            slippage_bps=slippage_bps, commission_bps=commission_bps)
        result["symbol"], result["data_source"] = symbol, source
        result["validation"] = validation["metrics"]
        result["folds"] = validation["folds"]
        result["synthetic_data_warning"] = source.startswith("synthetic")
        result["warning"] = "Only walk-forward out-of-sample model predictions are traded in this simulation. Historical diagnostics are not evidence of future profitability."
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Walk-forward ML backtest failed; provide enough valid history and verify the dataset.") from exc

@app.get("/v1/signals")
def signals(limit: int = Query(50, ge=1, le=200)):
    return {"items": journal.recent(limit)}

@app.get("/v1/safety")
def safety():
    return {"execution": "disabled", "broker_connected": False,
        "live_orders_enabled": False, "manual_execution_only": True,
        "max_risk_per_trade": settings.max_risk_per_trade,
        "max_daily_loss": settings.max_daily_loss,
        "max_open_positions": settings.max_open_positions}


@app.get("/v1/mt5/status")
def mt5_status():
    try:
        return MT5ReadOnlyAdapter().status()
    except MT5DemoRequired as exc:
        raise HTTPException(403, str(exc)) from exc
    except MT5Unavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/v1/mt5/market")
def mt5_market(symbol: str = "EURUSD",
               timeframe: str = Query("H1", pattern="^(M5|M15|M30|H1|H4|D1)$"),
               count: int = Query(500, ge=60, le=2000)):
    try:
        result = MT5ReadOnlyAdapter().market(symbol.upper(), timeframe, count)
        candles = result.pop("candles")
        freshness = assess_market_freshness(
            result["latest_completed_bar"]["timestamp"], result.get("quote"), timeframe
        )
        result.update(freshness)
        return result
    except MT5DemoRequired as exc:
        raise HTTPException(403, str(exc)) from exc
    except MT5Unavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/v1/mt5/export")
def mt5_export(symbol: str = "EURUSD",
               timeframe: str = Query("H1", pattern="^(M5|M15|M30|H1|H4|D1)$"),
               count: int = Query(5000, ge=100, le=10000)):
    """Download completed MT5 demo candles as CSV for local research/training."""
    try:
        result = MT5ReadOnlyAdapter().market(symbol.upper(), timeframe, count)
        candles = result["candles"]
        csv_data = candles.to_csv(index=False, date_format="%Y-%m-%dT%H:%M:%S%z")
        filename = f"fais_{symbol.upper()}_{timeframe}_{len(candles)}_bars.csv"
        return Response(
            content=csv_data, media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-FAIS-Demo-Account": "true",
                "X-FAIS-Execution": "disabled",
                "X-FAIS-Bars": str(len(candles)),
            },
        )
    except MT5DemoRequired as exc:
        raise HTTPException(403, str(exc)) from exc
    except MT5Unavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/v1/mt5/analyze")
def mt5_analyze(symbol: str = "EURUSD",
                timeframe: str = Query("H1", pattern="^(M5|M15|M30|H1|H4|D1)$")):
    try:
        result = MT5ReadOnlyAdapter().market(symbol.upper(), timeframe, 500)
        freshness = assess_market_freshness(
            result["latest_completed_bar"]["timestamp"], result.get("quote"), timeframe
        )
        frame = result.pop("candles")
        features = build_features(frame).dropna()
        if features.empty:
            raise HTTPException(422, "Not enough completed candles for feature calculation.")
        latest = features.iloc[-1]
        action = "HOLD"
        if freshness["market_data_usable"]:
            if latest.ema_gap_20 > 0 and latest.macd_gap > 0 and 50 < latest.rsi_14 < 70:
                action = "BUY"
            elif latest.ema_gap_20 < 0 and latest.macd_gap < 0 and 30 < latest.rsi_14 < 50:
                action = "SELL"
        rationale = (
            "MT5 demo completed-bar technical baseline; not a calibrated probability."
            if freshness["market_data_usable"]
            else "HOLD: " + "; ".join(freshness["guard_reasons"])
        )
        payload = {
            "symbol": symbol.upper(), "timeframe": timeframe, "source": "MT5 demo terminal",
            "signal": {"action": action, "confidence": 0.0, "rationale": rationale},
            "latest_completed_bar": result["latest_completed_bar"],
            "tick_available": result["tick_available"],
            **freshness,
            "features": {key: float(value) for key, value in latest.items() if pd.notna(value)},
            "execution": "disabled", "orders_sent": False,
        }
        journal.record_signal(symbol.upper(), action, 0.0, rationale, payload)
        return payload
    except MT5DemoRequired as exc:
        raise HTTPException(403, str(exc)) from exc
    except MT5Unavailable as exc:
        raise HTTPException(503, str(exc)) from exc

@app.get("/v1/portfolio/correlation")
def portfolio_correlation():
    """Return cross-instrument return correlations as a research diagnostic."""
    try:
        series, sources = {}, {}
        for symbol in sorted(SUPPORTED):
            frame, source = get_data(symbol)
            clean = frame[["timestamp", "close"]].copy()
            clean["timestamp"] = pd.to_datetime(clean["timestamp"], utc=True)
            clean = clean.sort_values("timestamp").drop_duplicates("timestamp")
            series[symbol] = clean.set_index("timestamp")["close"].pct_change().rename(symbol)
            sources[symbol] = source
        result = correlation_report(pd.concat(series.values(), axis=1))
        result["data_sources"] = sources
        result["warning"] = "Correlation is historical and unstable; it is not a substitute for portfolio stress testing. Synthetic inputs are not market evidence."
        return result
    except Exception as exc:
        raise HTTPException(502, "Portfolio correlation could not be calculated from the available datasets.") from exc

@app.post("/v1/portfolio/risk-check")
def portfolio_risk_check(payload: dict):
    """Evaluate existing positions and proposed exposure; never sends broker orders."""
    try:
        return assess_portfolio_risk(payload)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
