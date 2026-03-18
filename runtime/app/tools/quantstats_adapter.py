from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.artifact_store import ArtifactStore
from app.contracts import FactorProposal, StrategyEvaluationResult, TaskResult
from app.returns_analysis import build_annualization_profile, compute_extended_metrics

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
        fallback_reason = "quantstats dependency unavailable"
        if qs is not None and self._supports_quantstats(strategy_returns):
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
                    provider_message=None,
                )
            except Exception as exc:
                fallback_reason = str(exc)
        elif qs is not None:
            fallback_reason = "intraday returns use native fallback metrics; quantstats tearsheet is skipped"

        metrics = self._fallback_metrics(strategy_returns)
        benchmark_metrics = self._fallback_metrics(benchmark_returns)
        return StrategyEvaluationResult(
            factor_id=factor_id,
            report_provider="fallback",
            report_path=None,
            metrics=metrics,
            benchmark_metrics=benchmark_metrics,
            summary=self._build_summary(factor_id, metrics, "fallback"),
            provider_message=fallback_reason,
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
        metrics = compute_extended_metrics(returns)
        return {
            "cagr": float(metrics["cagr"]),
            "sharpe": float(metrics["sharpe"]),
            "sortino": float(metrics["sortino"]),
            "calmar": float(metrics["calmar"]),
            "max_drawdown": float(metrics["max_drawdown"]),
            "volatility": float(metrics["volatility"]),
        }

    def _build_summary(self, factor_id: str, metrics: dict[str, float], provider: str) -> str:
        return (
            f"Strategy evaluation for `{factor_id}` used provider={provider}; "
            f"CAGR={metrics['cagr']:.2%}, Sharpe={metrics['sharpe']:.2f}, "
            f"MaxDD={metrics['max_drawdown']:.2%}."
        )

    def _safe_float(self, value: object) -> float:
        try:
            if value is None or pd.isna(value):
                return 0.0
            return float(value)
        except Exception:
            return 0.0

    def _supports_quantstats(self, returns: pd.Series) -> bool:
        profile = build_annualization_profile(returns.index)
        return profile.periods_per_year <= 365.25 + 1e-6
