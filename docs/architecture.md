# 工具箱架构

## 核心思路

当前仓库不再把内部 `RD-Agent` 或单一 `pipeline.py` 作为主入口，而是把各项能力暴露成可独立调用的工具适配器。

```mermaid
flowchart TD
    User[UserInCursor] --> CursorAgent[CursorAgent]
    CursorAgent --> TaskCli[TaskCLI]
    TaskCli --> AlphaTool[AlphaAgentAdapter]
    TaskCli --> PanderaTool[PanderaAdapter]
    TaskCli --> QlibTool[QlibAdapter]
    TaskCli --> AlphalensTool[AlphalensAdapter]
    TaskCli --> QuantStatsTool[QuantStatsAdapter]
    TaskCli --> MlflowTool[MLflowAdapter]
    TaskCli --> ReportTool[ReportBuilder]
    AlphaTool --> TaskStore[TaskArtifacts]
    PanderaTool --> TaskStore
    QlibTool --> TaskStore
    AlphalensTool --> TaskStore
    QuantStatsTool --> TaskStore
    MlflowTool --> TaskStore
    ReportTool --> ReportStore[SessionReports]
```

## 各工具职责

### `AlphaAgentAdapter`

- 根据研究目标生成候选因子
- 优先使用 Gemini
- 不可用时回退到本地模板

### `PanderaAdapter`

- 校验 market dataframe
- 返回结构化失败码
- 不直接负责策略逻辑

### `QlibAdapter`

- 准备 workflow
- 执行代理回测或真实 `Qlib` 分支
- 导出 backtest result

### `AlphalensAdapter`

- 对 factor values 和 prices 做评估
- 返回 IC、IR、turnover、quantile spread 等摘要

### `QuantStatsAdapter`

- 对策略收益序列和基准收益序列做评估
- 生成 CAGR、Sharpe、Sortino、Calmar、max drawdown 等摘要
- 在依赖可用时输出 HTML tearsheet

### `MLflowAdapter`

- 记录 task 结果
- 可选地把 artifacts 推到 `MLflow`

### `ReportBuilder`

- 把多个 task 的结果汇总为中文会话式报告
- 支持比较两个 run

## 为什么这样设计

这样设计的重点不是“全自动”，而是：

- 让 Cursor Agent 可以自由组合工具
- 让每个步骤有清晰输入输出
- 让报告来自任务记录，而不是单一固定流程
