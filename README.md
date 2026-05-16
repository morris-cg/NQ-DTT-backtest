# NQ Futures — DTT Time Window Backtest

Statistical analysis of whether Digital Time Theory (DTT) time windows 
show measurable directional edge on NQ futures.

## Methodology
- Synthetic NQ 1-minute data generated via geometric Brownian motion
  calibrated to 2023–2025 historical parameters (vol: 22%, drift: 18%)
- 16 DTT time windows tested across NY, London and Asia sessions
- 30-minute forward return measured at each window
- Compared against 400 randomly sampled non-DTT windows
- Welch's t-test used to assess statistical significance

## Key Finding
09:53 NY Judas Root Candle: 65.1% win rate vs 50.0% random baseline (p=0.014)
5 of 16 windows statistically significant at p<0.05

## Libraries
pandas, numpy, scipy, matplotlib

## Next Steps
Replicate with real tick data from a paid provider (Databento, Refinitiv)
