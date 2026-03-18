# 使用手册

## 项目定位

这是一个“量化研发工具箱”，不是一条固定的研究流水线。

你可以把它理解成：

- Cursor Agent 负责对话和调度
- 本仓库负责提供可调用的任务工具

## 环境配置

`.env` 中常用字段：

```text
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
QLIB_PROVIDER_URI=data/qlib
QUANTLAB_DATA_DIR=data
QUANTLAB_EXPERIMENTS_DIR=experiments
QUANTLAB_MODELS_DIR=models
QUANTLAB_LOGS_DIR=logs
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3-flash-preview
LLM_API_KEY=你的GeminiKey
```

## Qlib Runtime

- 项目根目录下的 [`.conda-qlib`](C:\Users\11587\.codex\worktrees\073e\开发工作流0\.conda-qlib) 是为 `pyqlib` 准备的 Python 3.11 运行时。
- 当系统默认 `python` 是 3.12+ 时，运行 [run_task.py](C:\Users\11587\.codex\worktrees\073e\开发工作流0\run_task.py) 会自动切换到这个兼容运行时。
- 首次准备 Qlib provider 数据可执行：

```bash
.\.conda-qlib\python.exe scripts/bootstrap_qlib_data.py --target-dir data/qlib --interval 1d --region cn
```

## 常用命令

### 生成候选因子

```bash
python run_task.py generate-factor-candidates --research-goal configs/examples/research_goal.trend_boll_rsi.json
```

### 校验数据

```bash
python run_task.py validate-market-data --dataset sample
```

### 跑回测

```bash
python run_task.py run-backtest --research-goal configs/examples/research_goal.trend_boll_rsi.json
```

### 评估因子

```bash
python run_task.py evaluate-factor --research-goal configs/examples/research_goal.trend_boll_rsi.json
```

### 评估策略

```bash
python run_task.py evaluate-strategy --research-goal configs/examples/research_goal.trend_boll_rsi.json
```

### 在真实 BTC 数据上验证因子

```bash
python run_task.py validate-factor-on-market --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py screen-factor-pool --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py stress-test-factor --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py compose-overlay-strategy --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
python run_task.py build-factor-validation-report --research-goal configs/examples/research_goal.btc_alpha_beta_overlay.json --market-data data/btcusdt_1d.csv --instrument BTCUSDT
```

### 构建会话报告

```bash
python run_task.py build-report --research-goal configs/examples/research_goal.trend_boll_rsi.json
```

### 比较两次 run

```bash
python run_task.py compare-runs --left-run-id 20260313_xxx --right-run-id 20260313_yyy
```

## 产物位置

- `experiments/tasks/<run_id>/<task_type>/`
- `experiments/reports/<run_id>/`
- `experiments/artifacts/<run_id>/`

## 推荐工作流

如果你在 Cursor 中和 Agent 协作，建议这样用：

1. 让 Agent 先调用 `generate-factor-candidates`
2. 再根据需要调用 `validate-market-data`
3. 对通过的数据调用 `run-backtest`
4. 对结果调用 `evaluate-factor`
5. 对策略收益调用 `evaluate-strategy`
6. 最后调用 `build-report`

这样每个步骤都独立、可观察、可替换。
