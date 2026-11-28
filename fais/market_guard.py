"""Conservative freshness checks for MT5 observations."""
from __future__ import annotations

from datetime import datetime
import pandas as pd

TIMEFRAME_SECONDS = {
    "M5": 300, "M15": 900, "M30": 1800,
    "H1": 3600, "H4": 14400, "D1": 86400,
}
QUOTE_MAX_AGE_SECONDS = 300


def _age_seconds(value: str | datetime | None, now: pd.Timestamp) -> float | None:
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return max(0.0, (now - stamp).total_seconds())


def assess_market_freshness(latest_bar_timestamp, quote, timeframe, now=None):
    """Return explicit freshness metadata; never infer an exchange session is open."""
    if timeframe not in TIMEFRAME_SECONDS:
        raise ValueError("Unsupported timeframe for freshness assessment.")
    now = now or pd.Timestamp.now(tz="UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    bar_age = _age_seconds(latest_bar_timestamp, now)
    # MT5 timestamps identify bar-open time; allow 2.5 bars plus 2 minutes.
    bar_limit = TIMEFRAME_SECONDS[timeframe] * 2.5 + 120
    bar_stale = bar_age is None or bar_age > bar_limit

    quote_age = _age_seconds(quote.get("time") if quote else None, now)
    quote_valid = bool(
        quote and isinstance(quote.get("bid"), (int, float))
        and isinstance(quote.get("ask"), (int, float))
        and quote["bid"] > 0 and quote["ask"] >= quote["bid"]
        and quote_age is not None
    )
    quote_stale = quote_age is None or quote_age > QUOTE_MAX_AGE_SECONDS
    reasons = []
    if bar_stale:
        reasons.append("latest completed candle is stale")
    if not quote_valid:
        reasons.append("a valid bid/ask quote is unavailable")
    elif quote_stale:
        reasons.append("latest quote is stale")
    usable = not reasons
    return {
        "latest_bar_age_seconds": round(bar_age, 3) if bar_age is not None else None,
        "latest_bar_stale": bool(bar_stale),
        "bar_freshness_limit_seconds": int(bar_limit),
        "quote_age_seconds": round(quote_age, 3) if quote_age is not None else None,
        "quote_stale": bool(quote_stale),
        "market_data_usable": bool(usable),
        "market_status": "usable" if usable else "stale_or_unavailable",
        "guard_reasons": reasons,
    }
