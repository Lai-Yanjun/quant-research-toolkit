from __future__ import annotations

import json

import numpy as np
import pandas as pd

from app.artifact_store import ArtifactStore
from app.contracts import EvaluationResult, FactorProposal, TaskResult

try:
    import alphalens as al
except Exception:  # pragma: no cover
    al = None


class AlphalensAdapter:
    def __init__(self, artifact_store: ArtifactStore) -> None:
        self.artifact_store = artifact_store

    def evaluate_factor(
        self,
        run_id: str,
        proposal: FactorProposal,
        factor_series: pd.Series,
        prices: pd.DataFrame,
    ) -> TaskResult:
        result = self._evaluate(proposal, factor_series, prices)
        task_dir = self.artifact_store.task_dir(run_id, "evaluate_factor")
        output_path = task_dir / "evaluation_result.json"
        output_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="evaluate_factor",
            run_id=run_id,
            status="completed" if result.stability_flag != "reject" else "failed",
            summary=(
                f"Factor `{proposal.factor_id}` evaluation status: {result.stability_flag} "
                f"via {result.evaluation_provider}."
            ),
            artifact_paths=[str(output_path)],
            payload=result.model_dump(),
        )

    def _evaluate(self, proposal: FactorProposal, factor_series: pd.Series, prices: pd.DataFrame) -> EvaluationResult:
        fallback_reason = "alphalens dependency unavailable"
        if al is not None:
            try:
                factor_data = al.utils.get_clean_factor_and_forward_returns(
                    factor=factor_series,
                    prices=prices,
                    quantiles=5,
                    periods=(1, 5),
                )
                ic = al.performance.factor_information_coefficient(factor_data)
                ic_mean = float(ic.mean().mean())
                ic_std = float(ic.std().mean())
                ic_ir = float(ic_mean / ic_std) if ic_std else 0.0
                quantile_returns, _ = al.performance.mean_return_by_quantile(factor_data)
                quantile_spread = float(
                    quantile_returns.xs(5, level="factor_quantile").mean().mean()
                    - quantile_returns.xs(1, level="factor_quantile").mean().mean()
                )
                turnover = self._turnover(factor_series)
                return self._build_result(
                    proposal.factor_id,
                    ic_mean,
                    ic_ir,
                    turnover,
                    quantile_spread,
                    0.01,
                    0.2,
                    0.5,
                    provider="alphalens",
                    provider_message=None,
                )
            except Exception as exc:
                fallback_reason = str(exc)

        future_returns = prices.pct_change().shift(-1).stack().rename("fwd_return")
        joined = pd.concat([factor_series.rename("factor"), future_returns], axis=1).dropna()
        if isinstance(joined.index, pd.MultiIndex) and list(joined.index.names) != ["datetime", "instrument"]:
            joined.index = joined.index.set_names(["datetime", "instrument"])
        ic_by_date = joined.groupby(level=0).apply(
            lambda frame: frame["factor"].corr(frame["fwd_return"], method="spearman")
        ).dropna()
        ic_mean = float(ic_by_date.mean()) if not ic_by_date.empty else 0.0
        ic_std = float(ic_by_date.std()) if len(ic_by_date) > 1 else 0.0
        ic_ir = float(ic_mean / ic_std) if ic_std else 0.0
        joined["quantile"] = joined.groupby(level=0)["factor"].transform(
            lambda values: pd.qcut(values.rank(method="first"), 5, labels=False, duplicates="drop") + 1
        )
        top = joined.loc[joined["quantile"] == joined["quantile"].max(), "fwd_return"].mean()
        bottom = joined.loc[joined["quantile"] == joined["quantile"].min(), "fwd_return"].mean()
        quantile_spread = float(top - bottom) if pd.notna(top) and pd.notna(bottom) else 0.0
        turnover = self._turnover(factor_series)
        return self._build_result(
            proposal.factor_id,
            ic_mean,
            ic_ir,
            turnover,
            quantile_spread,
            0.005,
            0.05,
            0.7,
            provider="fallback",
            provider_message=fallback_reason,
        )

    def _turnover(self, factor_series: pd.Series) -> float:
        series = factor_series
        if isinstance(series.index, pd.MultiIndex) and list(series.index.names) != ["datetime", "instrument"]:
            series.index = series.index.set_names(["datetime", "instrument"])
        frame = series.unstack(level=-1)
        top_members = frame.rank(axis=1, pct=True) >= 0.8
        changes = top_members.astype(int).diff().abs().sum(axis=1)
        denom = top_members.sum(axis=1).replace(0, np.nan)
        return float((changes / denom).fillna(0.0).mean())

    def _build_result(
        self,
        factor_id: str,
        ic_mean: float,
        ic_ir: float,
        turnover: float,
        quantile_spread: float,
        min_ic_mean: float,
        min_ic_ir: float,
        max_turnover: float,
        provider: str,
        provider_message: str | None,
    ) -> EvaluationResult:
        reject_reason = None
        status = "pass"
        if ic_mean < min_ic_mean:
            reject_reason = "ALPHA_LOW_IC"
            status = "reject"
        elif ic_ir < min_ic_ir:
            reject_reason = "ALPHA_LOW_IR"
            status = "reject"
        elif turnover > max_turnover:
            reject_reason = "ALPHA_HIGH_TURNOVER"
            status = "reject"
        elif quantile_spread <= 0:
            reject_reason = "ALPHA_MONOTONICITY_FAIL"
            status = "reject"
        elif ic_mean < (min_ic_mean * 2):
            status = "weak_pass"
        return EvaluationResult(
            factor_id=factor_id,
            ic_mean=ic_mean,
            ic_ir=ic_ir,
            turnover=turnover,
            quantile_spread=quantile_spread,
            stability_flag=status,
            reject_reason=reject_reason,
            evaluation_provider=provider,
            provider_message=provider_message,
        )
