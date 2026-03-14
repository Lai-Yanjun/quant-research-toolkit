from __future__ import annotations

import json
from pathlib import Path

import yaml

from app.artifact_store import ArtifactStore
from app.contracts import BacktestResult, FactorProposal, TaskResult
from app.execution import ExecutionEngine


class QlibAdapter:
    def __init__(self, artifact_store: ArtifactStore) -> None:
        self.artifact_store = artifact_store
        self.engine = ExecutionEngine()

    def run_backtest(
        self,
        run_id: str,
        proposal: FactorProposal,
        market_df,
        workflow_template_path: Path,
        provider_uri: str,
        qlib_ready: bool,
        working_directory: Path,
    ) -> TaskResult:
        task_dir = self.artifact_store.task_dir(run_id, "run_backtest")
        workflow = yaml.safe_load(workflow_template_path.read_text(encoding="utf-8"))
        workflow["experiment_name"] = f"quant_toolkit_{run_id}"
        workflow_path = task_dir / "workflow.yaml"
        workflow_path.write_text(yaml.safe_dump(workflow, sort_keys=False, allow_unicode=True), encoding="utf-8")

        execution = self.engine.run(
            market_df=market_df,
            proposal=proposal,
            workflow_path=workflow_path,
            provider_uri=provider_uri,
            qlib_ready=qlib_ready,
            working_directory=working_directory,
        )

        factor_values_path = task_dir / "factor_values.csv"
        execution.factor_series.to_frame().to_csv(factor_values_path, encoding="utf-8")
        strategy_returns_path = task_dir / "strategy_returns.csv"
        execution.strategy_returns.rename("strategy_returns").to_csv(strategy_returns_path, encoding="utf-8")
        benchmark_returns_path = task_dir / "benchmark_returns.csv"
        execution.baseline_returns.rename("benchmark_returns").to_csv(
            benchmark_returns_path, encoding="utf-8"
        )
        result = BacktestResult(
            factor_id=proposal.factor_id,
            execution_mode=execution.mode if execution.mode in {"proxy", "qlib"} else "unavailable",
            metrics=execution.backtest_metrics,
            workflow_path=str(workflow_path),
            factor_values_path=str(factor_values_path),
            strategy_returns_path=str(strategy_returns_path),
            benchmark_returns_path=str(benchmark_returns_path),
        )
        result_path = task_dir / "backtest_result.json"
        result_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="run_backtest",
            run_id=run_id,
            status="completed",
            summary=f"完成因子 `{proposal.factor_id}` 的回测，模式：{result.execution_mode}",
            artifact_paths=[
                str(result_path),
                str(workflow_path),
                str(factor_values_path),
                str(strategy_returns_path),
                str(benchmark_returns_path),
            ],
            payload=result.model_dump(),
        )
