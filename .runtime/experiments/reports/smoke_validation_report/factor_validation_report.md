# Factor Validation Report: smoke_validation_report

## Overview
- Title: 在单边趋势中通过布林带与RSI做动态仓位调节，目标是在风险更低的前提下优于简单买入持有
- Tasks: `5`

## Highlights
- Primary factor verdict: weak_pass.
- Evaluated 3 factors, whitelisted 2, selected 2 for composition.
- Stress-tested `smoke_validation_report_btc_pullback_reentry_48h` across 4 windows; relative underperformance windows: 0.
- Overlay strategy generated using 2 modules; CAGR=-11.09%, MaxDD=-10.60%.

## Key Metrics
- factor_id: smoke_validation_report_btc_pullback_reentry_48h
- verdict: weak_pass
- screening_scope: full_sample
- whitelist_count: 2
- selected_count: 2
- combo_cagr: -0.11088510392867479
- combo_max_drawdown: -0.10595892525858175

## Selected Factors
- `smoke_validation_report_btc_pullback_reentry_48h`
- `smoke_validation_report_btc_vol_brake_6h24h`
