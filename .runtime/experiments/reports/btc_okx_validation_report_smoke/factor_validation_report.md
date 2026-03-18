# Factor Validation Report: btc_okx_validation_report_smoke

## Overview
- Title: 针对BTC单资产1小时级数据，继续第二轮alpha研究，优先挖掘适合alpha与beta融合的动态暴露因子。目标是在保留中期上涨beta的前提下，通过短周期趋势延续、回撤后再启动、波动放大刹车与局部过热降权，提升收益回撤比并减少无效追涨。
- Tasks: `5`

## Highlights
- Primary factor verdict: pass.
- Evaluated 5 factors, whitelisted 3, selected 2 for composition.
- Stress-tested `btc_okx_validation_report_smoke_btc_pullback_reentry_48h` across 4 windows; relative underperformance windows: 1.
- Overlay strategy generated using 2 modules; CAGR=90.87%, MaxDD=-10.83%.

## Key Metrics
- factor_id: btc_okx_validation_report_smoke_btc_pullback_reentry_48h
- verdict: pass
- screening_scope: regime
- whitelist_count: 3
- selected_count: 2
- combo_cagr: 0.9087027037573709
- combo_max_drawdown: -0.10827346014234474

## Selected Factors
- `btc_okx_validation_report_smoke_btc_pullback_reentry_48h`
- `btc_okx_validation_report_smoke_btc_regime_floor_72h`
