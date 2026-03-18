# Session Report: smoke_report_fresh

## Overview
- Title: 在单边趋势中通过布林带与RSI做动态仓位调节，目标是在风险更低的前提下优于简单买入持有
- Summary: Executed 5 tasks in this run.

## Highlights
- Market data validation: passed.
- Backtest used resolved provider `proxy`.
- Factor verdict: reject.
- Strategy evaluation provider: quantstats.

## Key Metrics
- resolved_provider: proxy
- execution_mode: proxy
- factor_verdict: reject
- strategy_cagr: -0.12572456291038492
- strategy_sharpe: -1.2898005786168327
- strategy_max_drawdown: -0.11559621570372614
- strategy_provider: quantstats

## Tasks
### `generate_factor_candidates`
- Status: `completed`
- Summary: 生成 3 个候选因子，模式：template_fallback
- Artifacts: `1`

### `validate_market_data`
- Status: `completed`
- Summary: Market data validation status: passed
- Artifacts: `1`

### `run_backtest`
- Status: `completed`
- Summary: Backtest for `smoke_report_fresh_btc_trend_efficiency_24h` completed with resolved provider `proxy`.
- Artifacts: `5`

### `evaluate_factor`
- Status: `failed`
- Summary: Factor `smoke_report_fresh_btc_trend_efficiency_24h` evaluation status: reject via fallback.
- Artifacts: `1`

### `evaluate_strategy`
- Status: `completed`
- Summary: Strategy evaluation for `smoke_report_fresh_btc_trend_efficiency_24h` used provider=quantstats; CAGR=-12.57%, Sharpe=-1.29, MaxDD=-11.56%.
- Artifacts: `2`

## Notes
- This report is assembled from task-level artifacts.
- Fallback providers are called out explicitly when they were used.
