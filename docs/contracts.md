# Contracts

项目现在的 contract 以“任务调用”为中心，而不是“单次总流程”。

## 关键模型

### `TaskRequest`

- `task_type`
- `run_id`
- `payload`

### `TaskResult`

- `task_type`
- `run_id`
- `status`
- `summary`
- `artifact_paths`
- `payload`

### `ResearchGoal`

保留原有研究目标结构，用于：

- 生成候选因子
- 启动回测
- 构建会话报告

### `FactorProposal`

作为 `AlphaAgentAdapter` 的核心输出：

- `factor_id`
- `hypothesis`
- `qlib_expression`
- `required_features`
- `expected_direction`
- `rebalance_frequency`
- `strategy_type`
- `notes`

### `DataValidationResult`

作为 `PanderaAdapter` 输出：

- `dataset_id`
- `schema_version`
- `status`
- `failed_checks`
- `repair_hint`

### `BacktestResult`

作为 `QlibAdapter` 输出：

- `factor_id`
- `execution_mode`
- `metrics`
- `workflow_path`
- `factor_values_path`
- `strategy_returns_path`
- `benchmark_returns_path`

### `EvaluationResult`

作为 `AlphalensAdapter` 输出：

- `factor_id`
- `ic_mean`
- `ic_ir`
- `turnover`
- `quantile_spread`
- `stability_flag`
- `reject_reason`

### `StrategyEvaluationResult`

作为 `QuantStatsAdapter` 输出：

- `factor_id`
- `report_provider`
- `report_path`
- `metrics`
- `benchmark_metrics`
- `summary`

## 设计原则

- 所有 task 都应该可以单独调用
- 所有 task 都应该返回 `TaskResult`
- JSON 产物优先，Markdown 报告作为人类阅读层
