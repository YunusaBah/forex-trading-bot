from dataclasses import dataclass

@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    units: float
    risk_amount: float
    reason: str

def size_position(equity: float, entry: float, stop: float, risk_fraction: float = 0.005,
                  max_risk_fraction: float = 0.005, daily_loss_fraction: float = 0.0,
                  max_daily_loss: float = 0.02, open_positions: int = 0,
                  max_open_positions: int = 3) -> RiskDecision:
    if equity <= 0 or entry <= 0 or stop <= 0 or entry == stop:
        return RiskDecision(False,0,0,"Invalid equity or price inputs")
    if not 0 < risk_fraction <= max_risk_fraction:
        return RiskDecision(False,0,0,"Requested risk exceeds configured per-trade limit")
    if daily_loss_fraction >= max_daily_loss:
        return RiskDecision(False,0,0,"Daily loss limit reached")
    if open_positions >= max_open_positions:
        return RiskDecision(False,0,0,"Maximum open positions reached")
    amount = equity*risk_fraction
    units = amount/abs(entry-stop)
    return RiskDecision(True,units,amount,"Risk checks passed")
