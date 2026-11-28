"""Causal, bar-close technical features; all rolling inputs use past/current bars."""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["return_1","return_3","volatility_20","ema_gap_20","ema_gap_50",
                   "rsi_14","macd_gap","atr_pct","bb_width"]

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = up / down.replace(0, np.nan)
    return (100 - 100/(1+rs)).fillna(50)

def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    close = frame["close"].astype(float)
    high, low = frame["high"].astype(float), frame["low"].astype(float)
    ret = close.pct_change()
    ema20, ema50 = close.ewm(span=20, adjust=False).mean(), close.ewm(span=50, adjust=False).mean()
    fast, slow = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    macd = fast - slow
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    prev = close.shift(1)
    tr = pd.concat([high-low,(high-prev).abs(),(low-prev).abs()],axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    mid = close.rolling(20, min_periods=20).mean()
    std = close.rolling(20, min_periods=20).std()
    out = pd.DataFrame(index=frame.index)
    out["return_1"] = ret
    out["return_3"] = close.pct_change(3)
    out["volatility_20"] = ret.rolling(20, min_periods=20).std()
    out["ema_gap_20"] = close/ema20 - 1
    out["ema_gap_50"] = close/ema50 - 1
    out["rsi_14"] = rsi(close)
    out["macd_gap"] = (macd-macd_signal)/close
    out["atr_pct"] = atr/close
    out["bb_width"] = (4*std)/mid
    return out.replace([np.inf,-np.inf],np.nan)
