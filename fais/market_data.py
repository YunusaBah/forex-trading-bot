"""Explicit market-data adapters. No provider key means CSV/demo mode only."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import urllib.parse
import urllib.request
import pandas as pd

REQUIRED = {"timestamp", "open", "high", "low", "close"}

class MarketDataError(ValueError):
    pass

def validate_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise MarketDataError(f"Missing columns: {', '.join(sorted(missing))}")
    out = frame.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "volume" not in out:
        out["volume"] = 0.0
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0)
    if out[list(REQUIRED)].isna().any().any():
        raise MarketDataError("OHLCV contains invalid or missing values")
    if (out[["open","high","low","close"]] <= 0).any().any():
        raise MarketDataError("Prices must be positive")
    if (out["high"] < out[["open","close","low"]].max(axis=1)).any():
        raise MarketDataError("High must be >= open, close and low")
    if (out["low"] > out[["open","close","high"]].min(axis=1)).any():
        raise MarketDataError("Low must be <= open, close and high")
    out = out.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if len(out) < 60:
        raise MarketDataError("At least 60 bars are required")
    return out

def load_csv(path: str | Path) -> pd.DataFrame:
    return validate_ohlcv(pd.read_csv(path))

@dataclass
class TwelveDataProvider:
    api_key: str
    base_url: str = "https://api.twelvedata.com/time_series"

    def fetch(self, symbol: str = "EUR/USD", interval: str = "1h", outputsize: int = 500) -> pd.DataFrame:
        params = urllib.parse.urlencode({"symbol":symbol,"interval":interval,
            "outputsize":min(max(int(outputsize),60),5000),"apikey":self.api_key,
            "format":"JSON","timezone":"UTC"})
        request = urllib.request.Request(f"{self.base_url}?{params}",
            headers={"User-Agent":"FAIS/0.2 research-platform"})
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if "values" not in payload:
            raise MarketDataError(payload.get("message", "Market-data provider returned no values"))
        frame = pd.DataFrame(payload["values"]).rename(columns={"datetime":"timestamp"})
        return validate_ohlcv(frame)
