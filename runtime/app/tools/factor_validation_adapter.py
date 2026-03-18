from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.artifact_store import ArtifactStore
from app.contracts import (
    FactorPoolScreenResult,
    FactorProposal,
    FactorValidationResult,
    ResearchGoal,
    RegimeWindow,
    StressWindowResult,
    TaskResult,
)
from app.crypto_execution import compute_single_asset_net_returns
from app.execution import ExecutionEngine


@dataclass(slots=True)
class ValidationThresholds:
    min_ic_mean: float = 0.02
    min_icir: float = 0.5
    max_abs_corr_with_selected: float = 0.7
    max_signal_flip_rate: float = 0.35
    stress_max_relative_drawdown_gap: float = -0.10
    primary_horizon: int = 5
    horizons: tuple[int, ...] = (1, 3, 5, 10)

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> "ValidationThresholds":
        return cls(
            min_ic_mean=float(payload.get("min_ic_mean", 0.02)),
            min_icir=float(payload.get("min_icir", 0.5)),
            max_abs_corr_with_selected=float(payload.get("max_abs_corr_with_selected", 0.7)),
            max_signal_flip_rate=float(payload.get("max_signal_flip_rate", 0.35)),
            stress_max_relative_drawdown_gap=float(payload.get("stress_max_relative_drawdown_gap", -0.10)),
            primary_horizon=int(payload.get("primary_horizon", 5)),
            horizons=tuple(int(item) for item in payload.get("horizons", [1, 3, 5, 10])),
        )


class FactorValidationAdapter:
    def __init__(
        self,
        artifact_store: ArtifactStore,
        config_path: Path | None = None,
        thresholds: ValidationThresholds | None = None,
    ) -> None:
        self.artifact_store = artifact_store
        self.execution_engine = ExecutionEngine()
        policy_payload = self._load_policy_payload(config_path)
        self.policy_name = str(policy_payload.get("policy_name", "default_factor_validation"))
        self.thresholds = thresholds or ValidationThresholds.from_payload(policy_payload.get("thresholds", {}))
        self.stress_windows = [
            (str(item["name"]), str(item["start"]), str(item["end"]))
            for item in policy_payload.get("stress_windows", [])
        ] or [
            ("covid_312", "2020-02-15", "2020-04-15"),
            ("may_2021_crash", "2021-04-15", "2021-07-31"),
            ("ftx_collapse", "2022-11-01", "2022-12-15"),
            ("etf_pullback_2024", "2024-03-01", "2024-08-31"),
        ]

    def validate_factor_on_market(
        self,
        run_id: str,
        proposal: FactorProposal,
        factor_series: pd.Series,
        market_df: pd.DataFrame,
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None = None,
    ) -> TaskResult:
        result = self._evaluate_single_asset_factor(proposal, factor_series, market_df, prices, dataset_id, goal)
        task_dir = self.artifact_store.task_dir(run_id, "validate_factor_on_market")
        output_path = task_dir / f"{proposal.factor_id}.validation.json"
        output_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="validate_factor_on_market",
            run_id=run_id,
            status="completed" if result.verdict != "reject" else "failed",
            summary=f"Factor `{proposal.factor_id}` validation verdict: {result.verdict}.",
            artifact_paths=[str(output_path)],
            payload=result.model_dump(),
        )

    def stress_test_factor(self, run_id: str, validation_result: FactorValidationResult) -> TaskResult:
        task_dir = self.artifact_store.task_dir(run_id, "stress_test_factor")
        output_path = task_dir / f"{validation_result.factor_id}.stress.json"
        payload = {
            "factor_id": validation_result.factor_id,
            "dataset_id": validation_result.dataset_id,
            "instrument": validation_result.instrument,
            "stress_windows": [window.model_dump() for window in validation_result.stress_windows],
        }
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        failing_windows = [
            item.name
            for item in validation_result.stress_windows
            if item.sample_count > 0 and item.strategy_return < item.benchmark_return
        ]
        summary = (
            f"Stress-tested `{validation_result.factor_id}` across "
            f"{len(validation_result.stress_windows)} windows; relative underperformance windows: "
            f"{len(failing_windows)}."
        )
        return TaskResult(
            task_type="stress_test_factor",
            run_id=run_id,
            status="completed",
            summary=summary,
            artifact_paths=[str(output_path)],
            payload=payload,
        )

    def screen_factor_pool(
        self,
        run_id: str,
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
        market_df: pd.DataFrame,
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None = None,
    ) -> TaskResult:
        validations = {
            proposal.factor_id: self._evaluate_single_asset_factor(
                proposal, factor_series_map[proposal.factor_id], market_df, prices, dataset_id, goal
            )
            for proposal in proposals
            if proposal.factor_id in factor_series_map
        }
        orthogonality_matrix = self.build_orthogonality_matrix(proposals, factor_series_map)
        whitelist = [
            factor_id for factor_id, result in validations.items() if result.verdict in {"pass", "weak_pass"}
        ]
        selected_factors = self._select_whitelist_by_role(proposals, validations, orthogonality_matrix)
        role_map = {proposal.factor_id: self.infer_role(proposal) for proposal in proposals}
        factor_scores = {factor_id: result.score for factor_id, result in validations.items()}
        summary = (
            f"Evaluated {len(validations)} factors, whitelisted {len(whitelist)}, "
            f"selected {len(selected_factors)} for composition."
        )
        sample_validation = next(iter(validations.values()), None)
        result = FactorPoolScreenResult(
            dataset_id=dataset_id,
            instrument=str(prices.columns[0]),
            screening_scope=sample_validation.screening_scope if sample_validation is not None else "full_sample",
            regime_name=sample_validation.regime_name if sample_validation is not None else None,
            regime_windows=sample_validation.regime_windows if sample_validation is not None else [],
            regime_sample_ratio=sample_validation.regime_sample_ratio if sample_validation is not None else 0.0,
            evaluated_factors=list(validations.keys()),
            whitelist=whitelist,
            selected_factors=selected_factors,
            factor_scores=factor_scores,
            role_map=role_map,
            orthogonality_matrix=orthogonality_matrix,
            summary=summary,
        )
        task_dir = self.artifact_store.task_dir(run_id, "screen_factor_pool")
        result_path = task_dir / "factor_pool_screen.json"
        validation_path = task_dir / "factor_pool_validations.json"
        result_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        validation_path.write_text(
            json.dumps({factor_id: item.model_dump() for factor_id, item in validations.items()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return TaskResult(
            task_type="screen_factor_pool",
            run_id=run_id,
            status="completed",
            summary=summary,
            artifact_paths=[str(result_path), str(validation_path)],
            payload={
                **result.model_dump(),
                "validation_results": {factor_id: item.model_dump() for factor_id, item in validations.items()},
                "policy_name": self.policy_name,
            },
        )

    def infer_role(self, proposal: FactorProposal) -> str:
        if proposal.role and proposal.role != "alpha_misc":
            return proposal.role
        factor_id = proposal.factor_id.lower()
        notes = proposal.notes.lower()
        if "vol" in factor_id or "volatility" in factor_id or "risk" in notes:
            return "vol_brake"
        if "reentry" in factor_id or "rebound" in factor_id or "mean_reversion" in factor_id or "clv" in factor_id:
            return "alpha_reentry"
        if "overheat" in factor_id or "exhaustion" in factor_id or "deviation" in factor_id:
            return "alpha_overheat"
        if "regime" in factor_id or "beta" in factor_id:
            return "beta_base"
        if "trend" in factor_id or "momentum" in factor_id:
            return "alpha_trend"
        return "alpha_misc"

    def build_orthogonality_matrix(
        self,
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
    ) -> dict[str, dict[str, float]]:
        adjusted_series: dict[str, pd.Series] = {}
        for proposal in proposals:
            factor_series = factor_series_map.get(proposal.factor_id)
            if factor_series is None:
                continue
            factor_ts = factor_series.unstack("instrument").iloc[:, 0].astype(float)
            adjusted_series[proposal.factor_id] = self.execution_engine.align_factor_direction(
                factor_ts, proposal.expected_direction
            )

        factor_ids = list(adjusted_series.keys())
        matrix: dict[str, dict[str, float]] = {factor_id: {} for factor_id in factor_ids}
        for left_id in factor_ids:
            for right_id in factor_ids:
                joined = pd.concat([adjusted_series[left_id], adjusted_series[right_id]], axis=1).dropna()
                corr = float(joined.iloc[:, 0].corr(joined.iloc[:, 1])) if not joined.empty else 0.0
                matrix[left_id][right_id] = corr
        return matrix

    def _load_policy_payload(self, config_path: Path | None) -> dict[str, object]:
        default_path = self.artifact_store.experiments_dir.parent / "configs" / "policies" / "factor_validation.json"
        path = config_path or default_path
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _evaluate_single_asset_factor(
        self,
        proposal: FactorProposal,
        factor_series: pd.Series,
        market_df: pd.DataFrame,
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None = None,
    ) -> FactorValidationResult:
        instrument = str(prices.columns[0])
        factor_ts = factor_series.unstack("instrument").reindex(prices.index).iloc[:, 0].astype(float)
        price_ts = prices.iloc[:, 0].astype(float)
        aligned_factor = self.execution_engine.align_factor_direction(factor_ts, proposal.expected_direction)
        exposure = self.execution_engine.factor_to_exposure(aligned_factor)
        single_asset_execution = compute_single_asset_net_returns(market_df, exposure)
        strategy_returns = single_asset_execution.strategy_returns
        benchmark_returns = single_asset_execution.benchmark_returns
        screening_scope, regime_name, regime_windows, regime_mask = self._resolve_regime(goal, price_ts.index)

        ic_by_horizon: dict[str, float] = {}
        icir_by_horizon: dict[str, float] = {}
        top_quantile_return_by_horizon: dict[str, float] = {}
        bottom_quantile_return_by_horizon: dict[str, float] = {}
        quantile_spread_by_horizon: dict[str, float] = {}
        full_sample_ic_by_horizon: dict[str, float] = {}
        full_sample_icir_by_horizon: dict[str, float] = {}
        full_sample_quantile_spread_by_horizon: dict[str, float] = {}
        sample_count = 0
        for horizon in self.thresholds.horizons:
            future_returns = price_ts.pct_change(horizon).shift(-horizon)
            joined = pd.concat([aligned_factor.rename("factor"), future_returns.rename("fwd")], axis=1).dropna()
            joined_screen = joined
            if screening_scope == "regime":
                joined_screen = joined.loc[regime_mask.reindex(joined.index).fillna(False)]
            key = str(horizon)
            sample_count = max(sample_count, len(joined_screen))
            full_sample_ic_by_horizon[key] = self._spearman_corr(joined["factor"], joined["fwd"])
            full_sample_icir_by_horizon[key] = self._rolling_icir(joined["factor"], joined["fwd"])
            full_top_return, full_bottom_return = self._quantile_returns(joined["factor"], joined["fwd"])
            full_sample_quantile_spread_by_horizon[key] = full_top_return - full_bottom_return
            ic_by_horizon[key] = self._spearman_corr(joined_screen["factor"], joined_screen["fwd"])
            icir_by_horizon[key] = self._rolling_icir(joined_screen["factor"], joined_screen["fwd"])
            top_return, bottom_return = self._quantile_returns(joined_screen["factor"], joined_screen["fwd"])
            top_quantile_return_by_horizon[key] = top_return
            bottom_quantile_return_by_horizon[key] = bottom_return
            quantile_spread_by_horizon[key] = top_return - bottom_return

        stress_windows = self._build_stress_windows(
            aligned_factor=aligned_factor,
            strategy_returns=strategy_returns,
            benchmark_returns=benchmark_returns,
            price_ts=price_ts,
        )
        signal_flip_rate = self._signal_flip_rate(aligned_factor)
        verdict, reject_reasons = self._build_verdict(
            ic_by_horizon,
            icir_by_horizon,
            signal_flip_rate,
            stress_windows,
        )
        score = self._score_factor(ic_by_horizon, icir_by_horizon, quantile_spread_by_horizon, signal_flip_rate)
        regime_sample_count = int(regime_mask.sum()) if regime_windows else 0
        regime_sample_ratio = float(regime_sample_count / len(regime_mask)) if len(regime_mask) and regime_windows else 0.0
        return FactorValidationResult(
            factor_id=proposal.factor_id,
            dataset_id=dataset_id,
            instrument=instrument,
            horizons=list(self.thresholds.horizons),
            screening_scope=screening_scope,
            regime_name=regime_name,
            regime_windows=regime_windows,
            ic_by_horizon=ic_by_horizon,
            icir_by_horizon=icir_by_horizon,
            top_quantile_return_by_horizon=top_quantile_return_by_horizon,
            bottom_quantile_return_by_horizon=bottom_quantile_return_by_horizon,
            quantile_spread_by_horizon=quantile_spread_by_horizon,
            full_sample_ic_by_horizon=full_sample_ic_by_horizon,
            full_sample_icir_by_horizon=full_sample_icir_by_horizon,
            full_sample_quantile_spread_by_horizon=full_sample_quantile_spread_by_horizon,
            sample_count=sample_count,
            regime_sample_count=regime_sample_count,
            regime_sample_ratio=regime_sample_ratio,
            signal_flip_rate=signal_flip_rate,
            stress_windows=stress_windows,
            verdict=verdict,
            reject_reasons=reject_reasons,
            score=score,
        )

    def _build_stress_windows(
        self,
        aligned_factor: pd.Series,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series,
        price_ts: pd.Series,
    ) -> list[StressWindowResult]:
        windows: list[StressWindowResult] = []
        for name, start, end in self.stress_windows:
            window_factor = aligned_factor.loc[start:end]
            window_strategy = strategy_returns.loc[start:end]
            window_benchmark = benchmark_returns.loc[start:end]
            window_price = price_ts.loc[start:end]
            if window_factor.empty or window_price.empty:
                windows.append(
                    StressWindowResult(
                        name=name,
                        start=start,
                        end=end,
                        sample_count=0,
                    )
                )
                continue

            factor_ic_by_horizon: dict[str, float] = {}
            for horizon in self.thresholds.horizons:
                window_fwd = window_price.pct_change(horizon).shift(-horizon)
                joined = pd.concat([window_factor.rename("factor"), window_fwd.rename("fwd")], axis=1).dropna()
                factor_ic_by_horizon[str(horizon)] = self._spearman_corr(joined["factor"], joined["fwd"])

            windows.append(
                StressWindowResult(
                    name=name,
                    start=start,
                    end=end,
                    sample_count=int(window_factor.notna().sum()),
                    factor_ic_by_horizon=factor_ic_by_horizon,
                    strategy_return=self._total_return(window_strategy),
                    benchmark_return=self._total_return(window_benchmark),
                    strategy_max_drawdown=self._max_drawdown(window_strategy),
                    benchmark_max_drawdown=self._max_drawdown(window_benchmark),
                )
            )
        return windows

    def _select_whitelist_by_role(
        self,
        proposals: list[FactorProposal],
        validations: dict[str, FactorValidationResult],
        orthogonality_matrix: dict[str, dict[str, float]],
    ) -> list[str]:
        selected: list[str] = []
        selected_roles: set[str] = set()
        sorted_proposals = sorted(
            (proposal for proposal in proposals if proposal.factor_id in validations),
            key=lambda item: validations[item.factor_id].score,
            reverse=True,
        )
        for proposal in sorted_proposals:
            result = validations[proposal.factor_id]
            if result.verdict == "reject":
                continue
            role = self.infer_role(proposal)
            if role in selected_roles:
                continue
            if any(
                abs(orthogonality_matrix.get(proposal.factor_id, {}).get(existing, 0.0))
                > self.thresholds.max_abs_corr_with_selected
                for existing in selected
            ):
                continue
            selected.append(proposal.factor_id)
            selected_roles.add(role)
        return selected

    def _resolve_regime(
        self,
        goal: ResearchGoal | None,
        index: pd.Index,
    ) -> tuple[str, str | None, list[RegimeWindow], pd.Series]:
        regime_filter = goal.regime_filter if goal is not None else None
        if regime_filter is None or not regime_filter.windows:
            return "full_sample", None, [], pd.Series(False, index=index, dtype=bool)

        mask = pd.Series(False, index=index, dtype=bool)
        timestamp_index = pd.to_datetime(index)
        for window in regime_filter.windows:
            start = pd.Timestamp(window.start)
            end = pd.Timestamp(window.end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            mask = mask | ((timestamp_index >= start) & (timestamp_index <= end))

        screening_scope = regime_filter.screening_scope
        if screening_scope == "regime" and not bool(mask.any()):
            screening_scope = "full_sample"
        return screening_scope, regime_filter.name, regime_filter.windows, mask

    def _build_verdict(
        self,
        ic_by_horizon: dict[str, float],
        icir_by_horizon: dict[str, float],
        signal_flip_rate: float,
        stress_windows: list[StressWindowResult],
    ) -> tuple[str, list[str]]:
        reasons: list[str] = []
        primary_key = str(self.thresholds.primary_horizon)
        primary_ic = ic_by_horizon.get(primary_key, 0.0)
        primary_icir = icir_by_horizon.get(primary_key, 0.0)
        if primary_ic < self.thresholds.min_ic_mean:
            reasons.append("LOW_PRIMARY_IC")
        if primary_icir < self.thresholds.min_icir:
            reasons.append("LOW_PRIMARY_ICIR")
        if signal_flip_rate > self.thresholds.max_signal_flip_rate:
            reasons.append("HIGH_SIGNAL_FLIP_RATE")
        if self._fails_decay(ic_by_horizon):
            reasons.append("FAST_DECAY")
        if self._fails_stress(stress_windows):
            reasons.append("STRESS_FAIL")

        if not reasons:
            return "pass", []
        if all(reason in {"LOW_PRIMARY_IC", "LOW_PRIMARY_ICIR"} for reason in reasons) and (
            max(ic_by_horizon.values() or [0.0]) >= self.thresholds.min_ic_mean
        ):
            return "weak_pass", reasons
        return "reject", reasons

    def _score_factor(
        self,
        ic_by_horizon: dict[str, float],
        icir_by_horizon: dict[str, float],
        quantile_spread_by_horizon: dict[str, float],
        signal_flip_rate: float,
    ) -> float:
        primary_key = str(self.thresholds.primary_horizon)
        primary_ic = ic_by_horizon.get(primary_key, 0.0)
        primary_icir = icir_by_horizon.get(primary_key, 0.0)
        primary_spread = quantile_spread_by_horizon.get(primary_key, 0.0)
        score = primary_ic * 100 + primary_icir * 10 + primary_spread * 50 - signal_flip_rate * 10
        return float(score)

    def _fails_decay(self, ic_by_horizon: dict[str, float]) -> bool:
        ic1 = ic_by_horizon.get("1", 0.0)
        ic3 = ic_by_horizon.get("3", 0.0)
        return bool(ic1 > 0 and ic3 < 0)

    def _fails_stress(self, stress_windows: list[StressWindowResult]) -> bool:
        for window in stress_windows:
            if window.sample_count == 0:
                continue
            relative_gap = window.strategy_return - window.benchmark_return
            if relative_gap < self.thresholds.stress_max_relative_drawdown_gap:
                return True
        return False

    def _rolling_icir(self, factor: pd.Series, future_returns: pd.Series, window: int = 90) -> float:
        ranked_factor = factor.rank()
        ranked_returns = future_returns.rank()
        rolling_ic = ranked_factor.rolling(window, min_periods=max(20, window // 3)).corr(ranked_returns).dropna()
        if rolling_ic.empty or float(rolling_ic.std()) == 0.0:
            return 0.0
        return float(rolling_ic.mean() / rolling_ic.std())

    def _spearman_corr(self, left: pd.Series, right: pd.Series) -> float:
        if left.empty or right.empty:
            return 0.0
        try:
            value = left.corr(right, method="spearman")
            return float(0.0 if pd.isna(value) else value)
        except Exception:
            return 0.0

    def _quantile_returns(self, factor: pd.Series, future_returns: pd.Series) -> tuple[float, float]:
        if factor.empty or future_returns.empty:
            return 0.0, 0.0
        ranked = factor.rank(method="first")
        try:
            quantiles = pd.qcut(ranked, q=5, labels=False, duplicates="drop")
        except ValueError:
            return 0.0, 0.0
        top = future_returns.loc[quantiles == quantiles.max()].mean()
        bottom = future_returns.loc[quantiles == quantiles.min()].mean()
        return float(0.0 if pd.isna(top) else top), float(0.0 if pd.isna(bottom) else bottom)

    def _signal_flip_rate(self, factor_ts: pd.Series) -> float:
        signal = np.sign(factor_ts.replace([np.inf, -np.inf], np.nan).fillna(0.0))
        flips = signal.diff().fillna(0.0).ne(0)
        return float(flips.mean()) if len(flips) else 0.0

    def _total_return(self, returns: pd.Series) -> float:
        if returns.empty:
            return 0.0
        return float((1.0 + returns.fillna(0.0)).prod() - 1.0)

    def _max_drawdown(self, returns: pd.Series) -> float:
        if returns.empty:
            return 0.0
        nav = (1.0 + returns.fillna(0.0)).cumprod()
        return float((nav / nav.cummax() - 1.0).min())
