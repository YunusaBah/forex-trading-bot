"""Portfolio correlation diagnostics and conservative paper-risk checks."""
import math
import pandas as pd

SUPPORTED = {"EUR/USD", "GBP/USD", "XAU/USD"}
SIDES = {"BUY", "SELL"}


def correlation_report(returns: pd.DataFrame, min_observations: int = 30,
                       high_correlation_threshold: float = 0.75) -> dict:
    if returns.empty or returns.shape[1] < 2:
        raise ValueError("At least two return series are required")
    clean = returns.replace([float("inf"), float("-inf")], pd.NA)
    corr = clean.corr(min_periods=min_observations)
    pairs = []
    for i, left in enumerate(corr.columns):
        for right in corr.columns[i + 1:]:
            value = corr.loc[left, right]
            if pd.notna(value):
                pairs.append({"left": str(left), "right": str(right),
                              "correlation": float(value),
                              "high_correlation": abs(float(value)) >= high_correlation_threshold})
    counts = {str(col): int(clean[col].count()) for col in clean.columns}
    return {
        "method": "Pearson correlation of timestamp-aligned close-to-close returns",
        "observations": counts,
        "correlation_matrix": {str(row): {str(col): (None if pd.isna(corr.loc[row, col]) else float(corr.loc[row, col])) for col in corr.columns} for row in corr.index},
        "pairs": pairs,
        "high_correlation_threshold": high_correlation_threshold,
        "minimum_observations": min_observations,
    }


def _finite_number(value, name, *, minimum=None, maximum=None):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return number


def _normalise_position(item, index):
    if not isinstance(item, dict):
        raise ValueError(f"positions[{index}] must be an object")
    symbol = str(item.get("symbol", "")).upper().replace("_", "/")
    if symbol not in SUPPORTED:
        raise ValueError(f"positions[{index}].symbol must be one of {sorted(SUPPORTED)}")
    side = str(item.get("side", "")).upper()
    if side not in SIDES:
        raise ValueError(f"positions[{index}].side must be BUY or SELL")
    notional = _finite_number(item.get("notional"), f"positions[{index}].notional", minimum=0.01)
    stop_pct = _finite_number(item.get("stop_loss_pct"), f"positions[{index}].stop_loss_pct", minimum=0.000001, maximum=1.0)
    return {"symbol": symbol, "side": side, "notional": notional,
            "stop_loss_pct": stop_pct, "risk": notional * stop_pct}


def assess_portfolio_risk(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    equity = _finite_number(payload.get("account_equity"), "account_equity", minimum=0.01)
    daily_loss = _finite_number(payload.get("daily_loss_fraction", 0), "daily_loss_fraction", minimum=0, maximum=1)
    positions_raw = payload.get("positions", [])
    if not isinstance(positions_raw, list):
        raise ValueError("positions must be a list")
    if len(positions_raw) > 20:
        raise ValueError("At most 20 positions may be evaluated")
    positions = [_normalise_position(p, i) for i, p in enumerate(positions_raw)]
    symbols = [p["symbol"] for p in positions]
    if len(symbols) != len(set(symbols)):
        raise ValueError("Only one net position per instrument is supported; combine same-symbol exposure first")

    limits = payload.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError("limits must be an object")
    max_portfolio_risk = _finite_number(limits.get("max_portfolio_risk_pct", 0.03), "max_portfolio_risk_pct", minimum=0.0001, maximum=0.25)
    max_daily_loss = _finite_number(limits.get("max_daily_loss_pct", 0.02), "max_daily_loss_pct", minimum=0.0001, maximum=0.25)
    max_gross_leverage = _finite_number(limits.get("max_gross_leverage", 5.0), "max_gross_leverage", minimum=0.1, maximum=100)
    raw_max_positions = limits.get("max_positions", 3)
    if isinstance(raw_max_positions, bool) or not isinstance(raw_max_positions, int):
        raise ValueError("max_positions must be an integer")
    max_positions = raw_max_positions
    if max_positions < 1 or max_positions > 20:
        raise ValueError("max_positions must be an integer between 1 and 20")

    corr_input = payload.get("correlations", {})
    if not isinstance(corr_input, dict):
        raise ValueError("correlations must be an object mapping symbols to correlation rows")
    corr = {}
    for left, row in corr_input.items():
        left = str(left).upper().replace("_", "/")
        if left not in SUPPORTED or not isinstance(row, dict):
            raise ValueError("correlations must map supported symbols to objects")
        corr[left] = {}
        for right, value in row.items():
            right = str(right).upper().replace("_", "/")
            if right not in SUPPORTED:
                raise ValueError(f"Unsupported correlation symbol: {right}")
            corr[left][right] = _finite_number(value, f"correlations.{left}.{right}", minimum=-1, maximum=1)

    # Missing/unstable correlations receive no diversification credit: |rho| = 1.
    # Absolute correlations are deliberately used, so negative correlation does
    # not reduce the risk estimate.
    total_variance = 0.0
    for i, left in enumerate(positions):
        for j, right in enumerate(positions):
            if i == j:
                rho = 1.0
            else:
                rho_value = corr.get(left["symbol"], {}).get(right["symbol"])
                if rho_value is None:
                    rho_value = corr.get(right["symbol"], {}).get(left["symbol"])
                rho = 1.0 if rho_value is None else abs(rho_value)
            total_variance += left["risk"] * right["risk"] * rho
    adjusted_risk = math.sqrt(max(0.0, total_variance))
    gross_notional = sum(p["notional"] for p in positions)
    gross_leverage = gross_notional / equity
    risk_pct = adjusted_risk / equity
    reasons = []
    if risk_pct > max_portfolio_risk:
        reasons.append("Portfolio stop-risk exceeds the configured equity limit")
    if daily_loss >= max_daily_loss:
        reasons.append("Daily loss limit has been reached")
    if gross_leverage > max_gross_leverage:
        reasons.append("Gross notional leverage exceeds the configured limit")
    if len(positions) > max_positions:
        reasons.append("Open position count exceeds the configured limit")

    return {
        "allowed": not reasons,
        "decision": "ALLOW" if not reasons else "BLOCK",
        "position_count": len(positions),
        "account_equity": equity,
        "gross_notional": gross_notional,
        "gross_leverage": gross_leverage,
        "standalone_stop_risk": sum(p["risk"] for p in positions),
        "correlation_adjusted_stop_risk": adjusted_risk,
        "portfolio_risk_pct_of_equity": risk_pct,
        "daily_loss_fraction": daily_loss,
        "limits": {"max_portfolio_risk_pct": max_portfolio_risk,
                   "max_daily_loss_pct": max_daily_loss,
                   "max_gross_leverage": max_gross_leverage,
                   "max_positions": max_positions},
        "positions": [{"symbol": p["symbol"], "side": p["side"],
                       "notional": p["notional"], "stop_loss_pct": p["stop_loss_pct"],
                       "estimated_stop_risk": p["risk"]} for p in positions],
        "reasons": reasons,
        "assumptions": [
            "Risk = notional multiplied by fractional stop distance; supply notional in a consistent account-currency basis.",
            "Missing correlations are treated as +1 absolute correlation, giving no diversification credit.",
            "Correlation uses absolute values; negative correlation is not credited as a hedge.",
            "The endpoint does not calculate broker margin, pip value, contract size, slippage, gaps, or currency conversion.",
            "This is a research/paper-trading guardrail, not a guarantee or broker-side risk control."
        ],
        "execution": "manual_only_no_orders_sent"
    }
