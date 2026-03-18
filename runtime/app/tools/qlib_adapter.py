from __future__ import annotations

import json
import locale
from pathlib import Path

import pandas as pd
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
        workflow = self._build_workflow_payload(
            run_id=run_id,
            proposal=proposal,
            market_df=market_df,
            workflow_template_path=workflow_template_path,
            provider_uri=provider_uri,
        )
        workflow_path = task_dir / "workflow.yaml"
        workflow_path.write_text(
            yaml.safe_dump(workflow, sort_keys=False, allow_unicode=True),
            encoding=locale.getpreferredencoding(False),
        )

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
            execution_mode=execution.mode if execution.mode in {"proxy", "local", "qlib"} else "unavailable",
            metrics=execution.backtest_metrics,
            workflow_path=str(workflow_path),
            factor_values_path=str(factor_values_path),
            strategy_returns_path=str(strategy_returns_path),
            benchmark_returns_path=str(benchmark_returns_path),
            requested_provider=str(execution.provider_details.get("requested_provider", "qlib")),
            resolved_provider=str(execution.provider_details.get("resolved_provider", execution.mode)),
            provider_message=(
                None
                if execution.provider_details.get("provider_message") is None
                else str(execution.provider_details.get("provider_message"))
            ),
            diagnostics={
                key: value
                for key, value in execution.provider_details.items()
                if key not in {"requested_provider", "resolved_provider", "provider_message"}
            },
        )
        result_path = task_dir / "backtest_result.json"
        result_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        if result.resolved_provider == "qlib":
            summary = (
                f"Backtest for `{proposal.factor_id}` completed with parsed Qlib portfolio metrics."
            )
        else:
            summary = (
                f"Backtest for `{proposal.factor_id}` completed with resolved provider "
                f"`{result.resolved_provider}`."
            )
        return TaskResult(
            task_type="run_backtest",
            run_id=run_id,
            status="completed",
            summary=summary,
            artifact_paths=[
                str(result_path),
                str(workflow_path),
                str(factor_values_path),
                str(strategy_returns_path),
                str(benchmark_returns_path),
            ],
            payload=result.model_dump(),
        )

    def _build_workflow_payload(
        self,
        run_id: str,
        proposal: FactorProposal,
        market_df,
        workflow_template_path: Path,
        provider_uri: str,
    ) -> dict:
        instruments = market_df.index.get_level_values("instrument").unique().tolist()
        if len(instruments) == 1:
            index = market_df.index.get_level_values("datetime")
            return {
                "provider": "local_single_asset",
                "experiment_name": f"quant_toolkit_{run_id}",
                "dataset": {
                    "instrument": instruments[0],
                    "row_count": int(len(market_df)),
                    "bar_frequency": self._infer_bar_frequency(index),
                    "start_time": str(pd.Timestamp(index.min())),
                    "end_time": str(pd.Timestamp(index.max())),
                },
                "proposal": proposal.model_dump(),
                "source_template": str(workflow_template_path),
            }

        workflow = yaml.safe_load(workflow_template_path.read_text(encoding="utf-8"))
        workflow["experiment_name"] = f"quant_toolkit_{run_id}"
        workflow.setdefault("qlib_init", {})
        workflow["qlib_init"]["provider_uri"] = provider_uri
        workflow["qlib_init"]["kernels"] = 1
        workflow["qlib_init"]["joblib_backend"] = "threading"
        port_analysis_config = workflow.setdefault("port_analysis_config", {})
        strategy_config = port_analysis_config.setdefault("strategy", {})
        if (
            strategy_config.get("class") == "TopkDropoutStrategy"
            and strategy_config.get("module_path") == "qlib.contrib.strategy.strategy"
        ):
            strategy_config["module_path"] = "qlib.contrib.strategy.signal_strategy"
        task = workflow.setdefault("task", {})
        task["record"] = [
            {
                "class": "SignalRecord",
                "module_path": "qlib.workflow.record_temp",
                "kwargs": {
                    "dataset": "<DATASET>",
                    "model": "<MODEL>",
                },
            },
            {
                "class": "PortAnaRecord",
                "module_path": "qlib.workflow.record_temp",
                "kwargs": {
                    "config": {
                        "strategy": port_analysis_config.get("strategy", {}),
                        "executor": {
                            "class": "SimulatorExecutor",
                            "module_path": "qlib.backtest.executor",
                            "kwargs": {
                                "time_per_step": "day",
                                "generate_portfolio_metrics": True,
                            },
                        },
                        "backtest": port_analysis_config.get("backtest", {}),
                    },
                    "risk_analysis_freq": "day",
                    "indicator_analysis_freq": "day",
                },
            },
        ]
        return workflow

    def _infer_bar_frequency(self, index) -> str:
        dt_index = pd.DatetimeIndex(pd.to_datetime(index)).sort_values()
        if len(dt_index) < 2:
            return "unknown"
        delta = (dt_index[1:] - dt_index[:-1]).median()
        if delta <= pd.Timedelta(minutes=90):
            return "1h"
        if delta <= pd.Timedelta(days=1, hours=12):
            return "1d"
        return str(delta)
