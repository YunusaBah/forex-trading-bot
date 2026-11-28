"""Small, transparent bar-based simulation. Signals use close[i], fills occur at open[i+1]."""
import pandas as pd
from .features import build_features

def run_backtest(frame: pd.DataFrame, initial_equity: float = 10000,
                 risk_fraction: float = .005, spread_bps: float = 1.5,
                 slippage_bps: float = 0.5, max_positions: int = 1) -> dict:
    f = build_features(frame)
    equity, peak, max_dd = initial_equity, initial_equity, 0.0
    trades, position = [], None
    cost_rate = (spread_bps+slippage_bps)/10000
    for i in range(60, len(frame)-1):
        row, feat = frame.iloc[i], f.iloc[i]
        if position:
            side = position["side"]
            stop_hit = row.low <= position["stop"] if side == 1 else row.high >= position["stop"]
            target_hit = row.high >= position["target"] if side == 1 else row.low <= position["target"]
            if stop_hit or target_hit:
                # Conservative ordering: if both touched in one bar, assume stop first.
                exit_px = position["stop"] if stop_hit else position["target"]
                gross = (exit_px-position["entry"])*side*position["units"]
                costs = (position["entry"]+exit_px)*position["units"]*cost_rate
                pnl = gross-costs
                equity += pnl
                trades.append({"entry":position["entry"],"exit":float(exit_px),
                    "side":side,"units":position["units"],"pnl":float(pnl),
                    "exit_reason":"stop" if stop_hit else "target"})
                position = None
        if position is None and pd.notna(feat.ema_gap_20) and pd.notna(feat.macd_gap):
            side = 1 if feat.ema_gap_20 > 0 and feat.macd_gap > 0 else (-1 if feat.ema_gap_20 < 0 and feat.macd_gap < 0 else 0)
            atr = float(frame.high.iloc[max(0,i-13):i+1].sub(frame.low.iloc[max(0,i-13):i+1]).mean())
            if side and atr > 0 and equity > 0:
                entry = float(frame.open.iloc[i+1])*(1+side*cost_rate)
                stop_dist = 1.5*atr
                units = equity*risk_fraction/stop_dist
                position = {"side":side,"entry":entry,"stop":entry-side*stop_dist,
                            "target":entry+side*3*atr,"units":units}
        peak = max(peak,equity)
        max_dd = max(max_dd,(peak-equity)/peak if peak else 0)
    pnls = [t["pnl"] for t in trades]
    gains, losses = sum(x for x in pnls if x>0), abs(sum(x for x in pnls if x<0))
    return {"metrics":{"initial_equity":initial_equity,"final_equity":equity,
        "net_return":equity/initial_equity-1,"trades":len(trades),
        "win_rate":sum(x>0 for x in pnls)/len(pnls) if pnls else 0,
        "profit_factor":gains/losses if losses else None,"max_drawdown":max_dd},
        "trades":trades,"assumptions":{"fill":"next bar open","intrabar_tie_break":"stop first",
        "spread_bps":spread_bps,"slippage_bps":slippage_bps,"risk_fraction":risk_fraction}}
