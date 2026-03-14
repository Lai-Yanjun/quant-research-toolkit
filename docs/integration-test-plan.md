# 工具箱验证计划

## 验证目标

确认项目已经从“单一 pipeline”切换为“可被 Cursor Agent 调度的任务型工具箱”。

## 必测任务

### 1. `generate-factor-candidates`

- 输入一个 `ResearchGoal`
- 验证是否产出 `factor_candidates.json`

### 2. `validate-market-data`

- 使用 `sample` 数据
- 验证是否产出 `validation_result.json`

### 3. `build-report`

- 验证是否能汇总多个 task 结果
- 验证是否产出 `experiments/reports/<run_id>/report.md`

## 增强测试

- `run-backtest`
- `evaluate-factor`
- `compare-runs`

## 验收标准

- 至少 3 个 task 可以独立运行
- 每个 task 都返回清晰的 artifact 路径
- README 和文档已经不再以旧 pipeline 为中心
