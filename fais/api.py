from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from .config import settings
from .market_data import TwelveDataProvider, load_csv
from .features import build_features, FEATURE_COLUMNS
from .model import train_chronological, save_model, load_model
from .backtest import run_backtest
from .paper import PaperJournal

app=FastAPI(title="FAIS Forex Intelligence API",version="0.2.1",
    description="Research and paper-trading tools. Live order execution is intentionally disabled.")
journal=PaperJournal(settings.database_path)

def get_data():
    csv=Path(settings.data_dir)/"market.csv"
    if csv.exists(): return load_csv(csv), "user-provided CSV"
    if settings.twelve_data_api_key:
        return TwelveDataProvider(settings.twelve_data_api_key).fetch(), "Twelve Data API"
    import numpy as np
    rng=np.random.default_rng(41); n=720
    close=1.085+np.cumsum(rng.normal(0.000015,0.00042,n)+0.00012*np.sin(np.linspace(0,8*np.pi,n)))
    op=pd.Series(close).shift(1).fillna(close[0]).to_numpy()
    wick=rng.uniform(.00004,.00024,n)
    return pd.DataFrame({"timestamp":pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"),periods=n,freq="h"),
        "open":op,"high":np.maximum(op,close)+wick,"low":np.minimum(op,close)-wick,
        "close":close,"volume":0}), "synthetic demonstration data"

@app.get("/",response_class=HTMLResponse)
def dashboard():
    path=Path(__file__).resolve().parent.parent/"static"/"index.html"
    return path.read_text(encoding="utf-8") if path.exists() else "<h1>FAIS API is running</h1>"

@app.get("/health")
def health():
    return {"status":"ok","version":"0.2.1","mode":"research_paper","live_trading_enabled":False}

@app.get("/v1/market")
def market():
    try:
        frame,source=get_data()
        return {"symbol":"EUR/USD","source":source,"bars":len(frame),
            "latest":{k:str(v) if k=="timestamp" else float(v) for k,v in frame.iloc[-1].items()},
            "history":[float(v) for v in frame.close.tail(180)]}
    except Exception as exc: raise HTTPException(502,str(exc))

@app.get("/v1/analyze")
def analyze():
    try:
        frame,source=get_data(); f=build_features(frame).iloc[-1]
        action="HOLD"
        if f.ema_gap_20>0 and f.macd_gap>0 and 50<f.rsi_14<70: action="BUY"
        elif f.ema_gap_20<0 and f.macd_gap<0 and 30<f.rsi_14<50: action="SELL"
        result={"symbol":"EUR/USD","timeframe":"H1","source":source,"signal":{"action":action,
            "confidence":0.0,"rationale":"Transparent technical rule baseline; confidence is not calibrated."},
            "features":{k:float(f[k]) for k in f.index if pd.notna(f[k])}}
        journal.record_signal("EUR/USD",action,0.0,result["signal"]["rationale"],result)
        return result
    except Exception as exc: raise HTTPException(502,str(exc))

@app.get("/v1/backtest")
def backtest():
    try:
        frame,source=get_data()
        result=run_backtest(frame)
        result["data_source"]=source
        return result
    except Exception as exc: raise HTTPException(502,str(exc))

@app.post("/v1/model/train")
def train_model():
    try:
        frame,source=get_data()
        result=train_chronological(frame)
        Path(settings.data_dir).mkdir(parents=True,exist_ok=True)
        save_model(result,str(Path(settings.data_dir)/"model.joblib"))
        return {"status":"trained","source":source,"metrics":result.metrics,
            "warning":"Single chronological holdout is a research diagnostic, not proof of out-of-sample profitability."}
    except Exception as exc: raise HTTPException(400,str(exc))

@app.get("/v1/model/predict")
def predict_model():
    path=Path(settings.data_dir)/"model.joblib"
    if not path.exists(): raise HTTPException(409,"Train the local model first using POST /v1/model/train")
    try:
        frame,source=get_data(); bundle=load_model(str(path)); features=build_features(frame).dropna()
        row=features[bundle["features"]].iloc[[-1]]
        model=bundle["model"]; prediction=int(model.predict(row)[0])
        probabilities=model.predict_proba(row)[0]
        classes=[int(x) for x in model.classes_]
        confidence=float(max(probabilities))
        return {"source":source,"prediction":{1:"BUY",-1:"SELL",0:"HOLD"}[prediction],
            "confidence":confidence,"class_probabilities":{str(c):float(p) for c,p in zip(classes,probabilities)},
            "model_metrics":bundle["metrics"],"warning":"Model output is experimental and not a calibrated trading probability."}
    except Exception as exc: raise HTTPException(400,str(exc))

@app.get("/v1/signals")
def signals(limit: int=50):
    return {"items":journal.recent(limit)}

@app.get("/v1/safety")
def safety():
    return {"execution":"disabled","broker_connected":False,"live_orders_enabled":False,
        "max_risk_per_trade":settings.max_risk_per_trade,"max_daily_loss":settings.max_daily_loss,
        "max_open_positions":settings.max_open_positions}
