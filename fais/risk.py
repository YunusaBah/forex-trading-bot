"""Risk sizing helpers for paper research; not a broker-side guarantee."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    units: float
    risk_amount: float
    reason: str

def size_position(equity: float, entry: float, stop: float, risk_fraction: float = 0.005,
                  max_risk_fraction: float = 0.005, daily_loss_fraction: float = 0.0,
                  max_daily_loss: float = 0.02, open_positions: int = 0,
                  max_open_positions: int = 3, max_leverage: float = 10.0) -> RiskDecision:
    values = (equity, entry, stop, risk_fraction, max_risk_fraction, daily_loss_fraction,
              max_daily_loss, max_leverage)
    if not all(math.isfinite(float(v)) for v in values):
        return RiskDecision(False, 0.0, 0.0, "Non-finite risk input")
    if equity <= 0 or entry <= 0 or stop <= 0 or entry == stop:
        return RiskDecision(False, 0.0, 0.0, "Invalid equity or price inputs")
    if not 0 < risk_fraction <= max_risk_fraction <= 0.005:
        return RiskDecision(False, 0.0, 0.0, "Requested risk exceeds the 0.5% hard cap")
    if daily_loss_fraction < 0 or daily_loss_fraction >= max_daily_loss:
        return RiskDecision(False, 0.0, 0.0, "Daily loss limit reached or invalid")
    if open_positions < 0 or open_positions >= max_open_positions:
        return RiskDecision(False, 0.0, 0.0, "Maximum open positions reached")
    if max_leverage <= 0:
        return RiskDecision(False, 0.0, 0.0, "Invalid leverage limit")
    amount = equity * risk_fraction
    units = min(amount / abs(entry - stop), equity * max_leverage / entry)
    if not math.isfinite(units) or units <= 0:
        return RiskDecision(False, 0.0, 0.0, "Position size is zero or invalid")
    return RiskDecision(True, units, abs(entry - stop) * units, "Risk checks passed")
