# Quant Research Toolkit

一个供 Cursor Agent 调度的量化研发工具箱，而不是单一自动流水线。

## 设计目标

- 把 `Qlib`、`Pandera`、`Alphalens Reloaded`、`QuantStats`、`MLflow`、Gemini 因子生成能力封装成独立工具
- 让 Cursor Agent 可以按任务调用这些工具，而不是被迫走一条固定 pipeline
- 保留统一的 contracts、artifacts、reports，方便多轮开发与复盘

## Qlib 可用性

- `pyqlib` 已固定在项目内的 `.conda-qlib` Python 3.11 环境中。
- 当系统默认 `python` 为 3.12+ 时，执行 `python run_task.py ...` 会自动重启到兼容的 `.conda-qlib` 解释器。
- Qlib provider 数据可通过 `scripts/bootstrap_qlib_data.py` 下载到 `data/qlib`。

## 工具箱概览

项目以「工具适配器 + 任务型 CLI + 会话式报告」为中心，包含 9 个适配器：

| 工具 | 文件 | 职责 |
|------|------|------|
| **AlphaAgentAdapter** | `alpha_agent_adapter.py` | 根据研究目标生成因子候选，优先 Gemini，否则本地模板 |
| **PanderaAdapter** | `pandera_adapter.py` | 校验 market DataFrame schema，输出结构化失败码 |
| **QlibAdapter** | `qlib_adapter.py` | 准备 Qlib 工作流、执行回测、导出回测结果 |
| **AlphalensAdapter** | `alphalens_adapter.py` | 多资产因子评估：IC、IR、turnover、quantile spread |
| **QuantStatsAdapter** | `quantstats_adapter.py` | 策略收益评估：CAGR、Sharpe、Sortino、Calmar、max drawdown，可生成 HTML tearsheet |
| **MLflowAdapter** | `mlflow_adapter.py` | 记录任务结果，可选将 artifacts 推到 MLflow |
| **ReportBuilder** | `report_builder.py` | 汇总多任务为中文报告、支持 run 间比较 |
| **FactorValidationAdapter** | `factor_validation_adapter.py` | 单资产时序因子验证：IC、ICIR、衰减、正交性、压力测试，筛选因子池 |
| **StrategyComposer** | `strategy_composer.py` | 因子组合与策略：叠加合成、组合结构比较、GA 优化 |

主入口：`run_task.py`

## 使用场景与命令

| 场景 | 命令 | 主要工具 |
|------|------|----------|
| 生成因子候选 | `generate-factor-candidates` | AlphaAgentAdapter |
| 校验市场数据 | `validate-market-data` | PanderaAdapter |
| 运行回测 | `run-backtest` | QlibAdapter |
| 因子评估 | `evaluate-factor` | FactorValidationAdapter（单资产）/ AlphalensAdapter（多资产） |
| 策略收益评估 | `evaluate-strategy` | QlibAdapter + QuantStatsAdapter |
| 单资产因子验证 | `validate-factor-on-market` | QlibAdapter + FactorValidationAdapter |
| 因子压力测试 | `stress-test-factor` | FactorValidationAdapter |
| 因子池筛选 | `screen-factor-pool` | FactorValidationAdapter |
| 叠加策略合成 | `compose-overlay-strategy` | FactorValidationAdapter + StrategyComposer |
| 因子验证报告 | `build-factor-validation-report` | PanderaAdapter + FactorValidationAdapter + StrategyComposer + ReportBuilder |
| 组合结构对比 | `compare-combo-structures` | StrategyComposer + ReportBuilder |
| GA 优化组合 | `optimize-combo-ga` | StrategyComposer + ReportBuilder |
| 全流程报告 | `build-report` | 多工具 + MLflowAdapter |
| 运行比较 | `compare-runs` | ReportBuilder |

## 可用任务示例

```bash
python run_task.py generate-factor-candidates --research-goal configs/examples/research_goal.trend_boll_rsi.json
python run_task.py validate-market-data --dataset sample
python run_task.py run-backtest --research-goal configs/examples/research_goal.trend_boll_rsi.json
python run_task.py evaluate-factor --research-goal configs/examples/research_goal.trend_boll_rsi.json
python run_task.py evaluate-strategy --research-goal configs/examples/research_goal.trend_boll_rsi.json
python run_task.py validate-factor-on-market --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py screen-factor-pool --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py stress-test-factor --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py compose-overlay-strategy --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py build-factor-validation-report --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py compare-combo-structures --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py optimize-combo-ga --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --combo-name hys_0_2_s_0_25_z_2_0 --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py build-report --research-goal configs/examples/research_goal.trend_boll_rsi.json
python run_task.py compare-runs --left-run-id <run1> --right-run-id <run2>
```

## 典型工作流

1. **数据准备**：`validate-market-data` 校验 market 数据 schema
2. **因子生成**：`generate-factor-candidates` 根据研究目标生成候选
3. **因子筛选**：`screen-factor-pool` / `validate-factor-on-market` 做 IC、衰减、正交性、压力测试
4. **策略合成**：`compose-overlay-strategy` 或 `compare-combo-structures` / `optimize-combo-ga`
5. **回测**：`run-backtest` 执行 Qlib 回测
6. **绩效评估**：`evaluate-strategy` 输出 QuantStats 收益与风险指标
7. **报告与复盘**：`build-report` 汇总报告，`compare-runs` 比较不同轮次

## 独立脚本（非工具箱）

以下脚本为 standalone，策略逻辑与工具箱互补：

| 脚本 | 作用 |
|------|------|
| `scripts/grid_search_alpha_reentry.py` | Alpha Reentry 参数网格搜索 |
| `scripts/grid_search_pine_reentry.py` | 与 Pine Script 逻辑对齐的网格搜索 |
| `scripts/grid_search_shengbei.py` | 圣杯策略参数网格搜索 |
| `scripts/pine_reentry_1h.pine` | TradingView 1H Alpha Reentry（配合 `grid_search_pine_reentry.py`） |

## 真实 BTC 因子验证

如果要验证 BTC 单资产时序因子，推荐使用：

- `configs/examples/research_goal.btc_alpha_beta_overlay.json` 或 `research_goal.btc_alpha_beta_overlay_1h.json`
- 本地 `csv` / `parquet` 市场数据文件
- 列名包含 `datetime`、`open`、`high`、`low`、`close`、`volume`
- 没有 `instrument` 列时，可用 `--instrument BTCUSDT` 自动补齐

验证链路会：

- 从 AlphaAgent 生成候选因子
- 直接执行 `qlib_expression`
- 在真实 BTC 数据上计算 IC、ICIR、衰减曲线、正交性和压力测试
- 输出白名单筛选结果与组合策略报告

## 相关文档

- `docs/architecture.md`：工具箱架构与各工具职责
- `docs/contracts.md`：TaskResult、FactorProposal、ResearchGoal 等契约
- `docs/runbook.md`：环境变量、常用命令、产物路径
- `docs/integration-test-plan.md`：集成测试计划

## 目录说明

- `runtime/app/tools/`：可被 Cursor Agent 调用的工具适配器
- `runtime/app/contracts.py`：任务与工具之间的结构化 contract
- `runtime/app/data_loader.py`：本地市场数据加载与标准化
- `runtime/app/expression_engine.py`：因子表达式求值器
- `configs/`：示例研究目标与 Qlib workflow 模板
- `experiments/tasks/`：每个 task 的原始产物
- `experiments/reports/`：会话式报告
- `experiments/artifacts/`：可复用中间产物
- `docs/`：架构、契约、runbook、集成测试计划

## 推荐使用方式

不要把它当成「自动帮你完成整套研究」的黑盒，更合理的方式是：

1. 在 Cursor 中描述一个具体任务
2. Cursor Agent 决定调用哪个 task
3. 任务把结果写入 `experiments/tasks/<run_id>/...`
4. 需要汇总时再调用 `build-report`
5. 需要比较不同轮次时调用 `compare-runs`
