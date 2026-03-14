from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.artifact_store import ArtifactStore
from app.contracts import FactorProposal, StrategyEvaluationResult, TaskResult

try:
    import quantstats as qs
except Exception:  # pragma: no cover
    qs = None


class QuantStatsAdapter:
    def __init__(self, artifact_store: ArtifactStore) -> None:
        self.artifact_store = artifact_store

    def evaluate_strategy(
        self,
        run_id: str,
        proposal: FactorProposal,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> TaskResult:
        normalized_strategy = self._normalize_returns(strategy_returns)
        normalized_benchmark = self._normalize_returns(benchmark_returns)

        task_dir = self.artifact_store.task_dir(run_id, "evaluate_strategy")
        report_path = task_dir / "quantstats_report.html"
        result = self._evaluate(
            factor_id=proposal.factor_id,
            strategy_returns=normalized_strategy,
            benchmark_returns=normalized_benchmark,
            report_path=report_path,
        )

        result_path = task_dir / "strategy_evaluation_result.json"
        result_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

        artifact_paths = [str(result_path)]
        if result.report_path:
            artifact_paths.append(result.report_path)

        return TaskResult(
            task_type="evaluate_strategy",
            run_id=run_id,
            status="completed",
            summary=result.summary,
            artifact_paths=artifact_paths,
            payload=result.model_dump(),
        )

    def _evaluate(
        self,
        factor_id: str,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series,
        report_path: Path,
    ) -> StrategyEvaluationResult:
        if qs is not None:
            try:
                metrics = self._quantstats_metrics(strategy_returns)
                benchmark_metrics = self._quantstats_metrics(benchmark_returns)
                qs.reports.html(
                    strategy_returns,
                    benchmark=benchmark_returns,
                    output=str(report_path),
                    title=f"{factor_id} Strategy Tearsheet",
                )
                return StrategyEvaluationResult(
                    factor_id=factor_id,
                    report_provider="quantstats",
                    report_path=str(report_path),
                    metrics=metrics,
                    benchmark_metrics=benchmark_metrics,
                    summary=self._build_summary(factor_id, metrics, "quantstats"),
                )
            except Exception:
                pass

        metrics = self._fallback_metrics(strategy_returns)
        benchmark_metrics = self._fallback_metrics(benchmark_returns)
        return StrategyEvaluationResult(
            factor_id=factor_id,
            report_provider="fallback",
            report_path=None,
            metrics=metrics,
            benchmark_metrics=benchmark_metrics,
            summary=self._build_summary(factor_id, metrics, "fallback"),
        )

    def _normalize_returns(self, returns: pd.Series) -> pd.Series:
        series = returns.copy()
        if not isinstance(series.index, pd.DatetimeIndex):
            series.index = pd.to_datetime(series.index)
        series.index = pd.DatetimeIndex(series.index).tz_localize(None)
        return pd.to_numeric(series, errors="coerce").fillna(0.0).sort_index()

    def _quantstats_metrics(self, returns: pd.Series) -> dict[str, float]:
        return {
            "cagr": self._safe_float(qs.stats.cagr(returns)),
            "sharpe": self._safe_float(qs.stats.sharpe(returns)),
            "sortino": self._safe_float(qs.stats.sortino(returns)),
            "calmar": self._safe_float(qs.stats.calmar(returns)),
            "max_drawdown": self._safe_float(qs.stats.max_drawdown(returns)),
            "volatility": self._safe_float(qs.stats.volatility(returns)),
        }

    def _fallback_metrics(self, returns: pd.Series) -> dict[str, float]:
        nav = (1.0 + returns).cumprod()
        periods = max(len(nav), 1)
        annual_factor = 252 / periods
        std = float(returns.std())
        downside_std = float(returns.clip(upper=0).std())
        max_drawdown = float((nav / nav.cummax() - 1.0).min()) if not nav.empty else 0.0
        annual_return = float(nav.iloc[-1] ** annual_factor - 1.0) if not nav.empty else 0.0
        sharpe = float((returns.mean() / std) * np.sqrt(252)) if std > 0 else 0.0
        sortino = float((returns.mean() / downside_std) * np.sqrt(252)) if downside_std > 0 else 0.0
        calmar = float(annual_return / abs(max_drawdown)) if max_drawdown < 0 else 0.0
        volatility = float(std * np.sqrt(252))
        return {
            "cagr": annual_return,
            "sharpe": sharpe,
            "sortino": sortino,
            "calmar": calmar,
            "max_drawdown": max_drawdown,
            "volatility": volatility,
        }

    def _build_summary(self, factor_id: str, metrics: dict[str, float], provider: str) -> str:
        return (
            f"因子 `{factor_id}` 已完成策略评估，"
            f"provider={provider}，"
            f"CAGR={metrics['cagr']:.2%}，"
            f"Sharpe={metrics['sharpe']:.2f}，"
            f"MaxDD={metrics['max_drawdown']:.2%}"
        )

    def _safe_float(self, value: object) -> float:
        try:
            if value is None or pd.isna(value):
                return 0.0
            return float(value)
        except Exception:
            return 0.0
