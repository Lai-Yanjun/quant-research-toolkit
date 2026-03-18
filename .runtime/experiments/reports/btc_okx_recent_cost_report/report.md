# Session Report: btc_okx_recent_cost_report

## Overview
- Title: 针对BTC单资产1小时级数据，继续第二轮alpha研究，优先挖掘适合alpha与beta融合的动态暴露因子。目标是在保留中期上涨beta的前提下，通过短周期趋势延续、回撤后再启动、波动放大刹车与局部过热降权，提升收益回撤比并减少无效追涨。
- Summary: Executed 5 tasks in this run.

## Highlights
- Market data validation: passed.
- Backtest used resolved provider `local`.
- Net backtest returns include transaction costs and funding.
- Factor verdict: reject.
- Strategy evaluation provider: fallback.

## Key Metrics
- resolved_provider: local
- execution_mode: local
- total_trading_cost: 0.3973398401856425
- total_funding_cost: 0.0011735914348863607
- factor_verdict: reject
- strategy_cagr: 0.18177035771886452
- strategy_sharpe: 0.6387383733408112
- strategy_max_drawdown: -0.6045616576356674
- strategy_provider: fallback

## Tasks
### `generate_factor_candidates`
- Status: `completed`
- Summary: 生成 5 个候选因子，模式：template_fallback
- Artifacts: `1`

### `validate_market_data`
- Status: `completed`
- Summary: Market data validation status: passed
- Artifacts: `1`

### `run_backtest`
- Status: `completed`
- Summary: Backtest for `btc_okx_recent_cost_report_btc_regime_floor_72h` completed with resolved provider `local`.
- Artifacts: `5`

### `validate_factor_on_market`
- Status: `failed`
- Summary: Factor `btc_okx_recent_cost_report_btc_regime_floor_72h` validation verdict: reject.
- Artifacts: `1`

### `evaluate_strategy`
- Status: `completed`
- Summary: Strategy evaluation for `btc_okx_recent_cost_report_btc_regime_floor_72h` used provider=fallback; CAGR=18.18%, Sharpe=0.64, MaxDD=-60.46%.
- Artifacts: `1`

## Notes
- This report is assembled from task-level artifacts.
- Fallback providers are called out explicitly when they were used.
