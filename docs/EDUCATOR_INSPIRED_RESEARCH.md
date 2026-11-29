# Educator-inspired confluence research (FAIS)

## Scope and evidence

This is an independent research translation of publicly accessible video summaries, channel descriptions and educator-published material. It is not a claim that full videos were watched end-to-end or that these rules reproduce anyone's complete/private method.

- Jeffrey Benson Forex, "How to Build a Rule-Based Forex Trading Strategy" (June 27, 2025): 50-period EMA breakout example, avoid unusually large breakout candles, confirm direction on higher timeframes, define exits and a 2:1 reward/risk example.
- fxalexg, "How Does a Set and Forget Forex Swing Strategy Work?" (Aug 25, 2024): confluence around weekly/daily areas, psychological levels, EMA and structure; top-down agreement and patience to skip weak setups.
- fxalexg, "How to Execute the Boring Trading Strategy That Made Me My First $100,000" (June 9, 2025): top-down structure and area-of-interest execution.
- Habby Forex public material describes retail technical analysis plus smart-money concepts, sniper-entry confluence, Fibonacci and risk management. The public evidence available here is insufficient to reproduce a faithful, complete rule set.
- KojoForex's published 9GMT description identifies a Gold programme around 02:00-09:00 GMT and emphasizes recorded-session practice. This instrument-specific window is optional, not enabled by default for EURUSD.

## Implemented research hypotheses

The new fais/educator_confluence.py module provides EMA50/MACD directional bias, prior-only 20/50-bar structure, prior-range Fibonacci zones, configurable psychological levels, liquidity-sweep rejection, candle confirmation, oversized-candle rejection and a minimum confluence threshold. It outputs a reference 1.5 ATR stop and 2R target; execution is deferred to the next bar.

It is intentionally independent of the existing strategy engine and MTF gate. It does not submit broker orders or silently replace existing strategies. The optional UTC session filter can test (02:00, 09:00) separately; do not assume this Gold-specific window transfers to EURUSD.

## Not yet implemented / not inferred

Weekly/daily areas and true multi-timeframe confirmation are not fully reproduced in this module. Use the existing MTF alignment separately. Order blocks, fair-value gaps and supply/demand zones need strict operational definitions before coding. Habby's full method could not be reliably reconstructed from the accessible public evidence.

The psychological step is instrument-specific (default 0.005 is a coarse EURUSD-style interval, not universal). Stop/target references do not model spread, commission, slippage, swaps or gap fills. A confluence count is not a probability or profitability claim.

## Required evaluation

1. Run on identical chronological periods as the baseline.
2. Compare with existing trend-pullback and breakout signals on identical timestamps.
3. Simulate next-bar entries, one open position at a time, bid/ask costs, gap-aware stops and risk capped at 0.5%.
4. Report expectancy, profit factor, drawdown, costs, trade count and year/regime breakdown.
5. Freeze rules before final holdout; do not tune on it.
6. Keep MT5 order submission disabled pending separate demo validation and explicit authorization.

## Public references

- Jeffrey Benson: https://glasp.co/youtube/T8yLxZtY0Zc
- fxalexg set-and-forget: https://glasp.co/youtube/JiEJMpdraG4
- fxalexg top-down analysis: https://glasp.co/youtube/E3lYZsy8nYE
- Habby Forex public material: https://t.me/s/habbyforex?before=9252
- KojoForex 9GMT: https://www.kojoforex.com/blogs/Done-Before-9GMT-By-The-GOAT-KojoForex
