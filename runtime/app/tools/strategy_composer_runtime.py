from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.artifact_store import ArtifactStore
from app.contracts import (
    ComboComparisonEntry,
    ComboComparisonResult,
    ComboStructureConfig,
    ExposureTransformConfig,
    FactorProposal,
    GAOptimizationResult,
    ResearchGoal,
    SignalPostprocessConfig,
    StrategyCompositionResult,
    TaskResult,
)
from app.crypto_execution import compute_single_asset_net_returns
from app.execution import ExecutionEngine
from app.tools.factor_validation_adapter import FactorValidationAdapter
from app.tools.quantstats_adapter import QuantStatsAdapter


class StrategyComposer:
    ROLE_WEIGHTS = {
        "beta_base": 0.30,
        "alpha_trend": 0.20,
        "alpha_reentry": 0.20,
        "alpha_overheat": 0.15,
        "vol_brake": 0.15,
        "alpha_misc": 0.10,
    }

    def __init__(
        self,
        artifact_store: ArtifactStore,
        config_path: Path | None = None,
        validator: FactorValidationAdapter | None = None,
    ) -> None:
        self.artifact_store = artifact_store
        self.execution_engine = ExecutionEngine()
        self.validator = validator or FactorValidationAdapter(artifact_store)
        self.quantstats = QuantStatsAdapter(artifact_store)
        self.config_path = config_path or (
            artifact_store.experiments_dir.parent / "configs" / "strategy_modules" / "phase1_pool.json"
        )

    def frozen_phase1_module_pool(self) -> list[FactorProposal]:
        payload = self._load_phase1_payload()
        return [self._proposal_from_payload(item) for item in payload.get("module_pool", [])]

    def phase1_combo_configs(self) -> list[ComboStructureConfig]:
        payload = self._load_phase1_payload()
        return [ComboStructureConfig.model_validate(item) for item in payload.get("combo_configs", [])]

    def build_factor_series_map(
        self,
        market_df: pd.DataFrame,
        proposals: list[FactorProposal],
    ) -> dict[str, pd.Series]:
        return {
            proposal.factor_id: self.execution_engine.build_factor_series(market_df, proposal)
            for proposal in proposals
        }

    def compose_overlay_strategy(
        self,
        run_id: str,
        proposals: list[FactorProposal],
        selected_factor_ids: list[str],
        factor_series_map: dict[str, pd.Series],
        market_df: pd.DataFrame,
        prices: pd.DataFrame,
        dataset_id: str,
    ) -> TaskResult:
        task_dir = self.artifact_store.task_dir(run_id, "compose_overlay_strategy")
        selected_proposals = [proposal for proposal in proposals if proposal.factor_id in selected_factor_ids]
        if not selected_proposals:
            result = StrategyCompositionResult(
                dataset_id=dataset_id,
                instrument=str(prices.columns[0]),
                summary="No factors available for composition.",
            )
            result_path = task_dir / "composition_result.json"
            result_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
            return TaskResult(
                task_type="compose_overlay_strategy",
                run_id=run_id,
                status="failed",
                summary=result.summary,
                artifact_paths=[str(result_path)],
                payload=result.model_dump(),
            )

        exposures: dict[str, pd.Series] = {}
        weights: dict[str, float] = {}
        selected_roles: dict[str, str] = {}
        for proposal in selected_proposals:
            role = proposal.role or self.validator.infer_role(proposal)
            factor_series = factor_series_map[proposal.factor_id].unstack("instrument").reindex(prices.index).iloc[:, 0]
            aligned_factor = self.execution_engine.align_factor_direction(
                factor_series.astype(float), proposal.expected_direction
            )
            exposures[proposal.factor_id] = self.execution_engine.factor_to_exposure(aligned_factor)
            weights[proposal.factor_id] = self.ROLE_WEIGHTS.get(role, self.ROLE_WEIGHTS["alpha_misc"])
            selected_roles[proposal.factor_id] = role

        exposure_frame = pd.DataFrame(exposures).sort_index()
        total_weight = sum(weights.values()) or 1.0
        normalized_weights = {factor_id: weight / total_weight for factor_id, weight in weights.items()}
        combined_exposure = sum(
            exposure_frame[factor_id] * normalized_weights[factor_id] for factor_id in exposure_frame.columns
        )
        combined_exposure = combined_exposure.clip(0.0, 1.0).rename("target_exposure")
        return self._persist_strategy_result(
            run_id=run_id,
            task_dir=task_dir,
            dataset_id=dataset_id,
            combo_name=None,
            combo_config={},
            selected_factor_ids=selected_factor_ids,
            selected_roles=selected_roles,
            weights=normalized_weights,
            combined_exposure=combined_exposure,
            market_df=market_df,
            prices=prices,
            orthogonality_matrix=self.validator.build_orthogonality_matrix(selected_proposals, factor_series_map),
            regime_metrics={},
            defensive_override_mask=pd.Series(False, index=combined_exposure.index),
        )

    def compose_configured_overlay_strategy(
        self,
        run_id: str,
        combo_config: ComboStructureConfig,
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
        market_df: pd.DataFrame,
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None = None,
    ) -> TaskResult:
        proposal_map = {proposal.factor_id: proposal for proposal in proposals}
        factor_ids = [combo_config.anchor_factor_id, *combo_config.soft_gate_factor_ids]
        if combo_config.brake_factor_id:
            factor_ids.append(combo_config.brake_factor_id)
        selected_proposals = [proposal_map[fid] for fid in factor_ids if fid in proposal_map]
        selected_roles = {
            proposal.factor_id: proposal.role or self.validator.infer_role(proposal)
            for proposal in selected_proposals
        }

        anchor_exposure = self._factor_exposure(
            proposal_map[combo_config.anchor_factor_id],
            factor_series_map[combo_config.anchor_factor_id],
            prices,
            combo_config.exposure_transform,
        )
        soft_gate = pd.Series(1.0, index=prices.index)
        if combo_config.soft_gate_factor_ids:
            soft_components = [
                self._factor_exposure(proposal_map[fid], factor_series_map[fid], prices, combo_config.exposure_transform)
                for fid in combo_config.soft_gate_factor_ids
                if fid in proposal_map and fid in factor_series_map
            ]
            if soft_components:
                soft_mean = pd.concat(soft_components, axis=1).mean(axis=1)
                soft_gate = combo_config.soft_floor + (1.0 - combo_config.soft_floor) * soft_mean

        brake_gate = pd.Series(1.0, index=prices.index)
        defensive_override_mask = pd.Series(False, index=prices.index)
        if combo_config.brake_factor_id and combo_config.brake_factor_id in factor_series_map:
            brake_factor = factor_series_map[combo_config.brake_factor_id].unstack("instrument").reindex(prices.index).iloc[:, 0]
            defensive_override_mask = brake_factor.fillna(0.0).gt(0.0)
            brake_exposure = self._factor_exposure(
                proposal_map[combo_config.brake_factor_id],
                factor_series_map[combo_config.brake_factor_id],
                prices,
                combo_config.exposure_transform,
            )
            brake_gate = combo_config.brake_floor + (1.0 - combo_config.brake_floor) * brake_exposure

        combined_exposure = (
            combo_config.anchor_scale * anchor_exposure.clip(0.0, 1.0) * soft_gate.clip(0.0, 1.0) * brake_gate.clip(0.0, 1.0)
        ).clip(combo_config.portfolio_floor, combo_config.portfolio_cap).rename("target_exposure")
        execution = compute_single_asset_net_returns(market_df, combined_exposure)
        benchmark_returns = execution.benchmark_returns
        strategy_returns = execution.strategy_returns
        regime_metrics = self._compute_regime_metrics(strategy_returns, benchmark_returns, goal)

        task_dir = self.artifact_store.task_dir(run_id, "compose_overlay_strategy") / combo_config.name
        return self._persist_strategy_result(
            run_id=run_id,
            task_dir=task_dir,
            dataset_id=dataset_id,
            combo_name=combo_config.name,
            combo_config=combo_config.model_dump(),
            selected_factor_ids=factor_ids,
            selected_roles=selected_roles,
            weights={combo_config.anchor_factor_id: combo_config.anchor_scale, **{fid: 1.0 for fid in combo_config.soft_gate_factor_ids}},
            combined_exposure=combined_exposure,
            market_df=market_df,
            prices=prices,
            orthogonality_matrix=self.validator.build_orthogonality_matrix(selected_proposals, factor_series_map),
            regime_metrics=regime_metrics,
            defensive_override_mask=defensive_override_mask,
        )

    def compare_combo_structures(
        self,
        run_id: str,
        combo_configs: list[ComboStructureConfig],
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
        market_df: pd.DataFrame,
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None = None,
    ) -> TaskResult:
        entries: list[ComboComparisonEntry] = []
        best_name: str | None = None
        best_score = float("-inf")
        artifact_paths: list[str] = []
        for combo_config in combo_configs:
            result = self.compose_configured_overlay_strategy(
                run_id, combo_config, proposals, factor_series_map, market_df, prices, dataset_id, goal
            )
            artifact_paths.extend(result.artifact_paths)
            score = self._combo_objective(result.payload.get("metrics", {}), result.payload.get("regime_metrics", {}))
            if score > best_score:
                best_score = score
                best_name = combo_config.name
            entries.append(
                ComboComparisonEntry(
                    combo_name=combo_config.name,
                    combo_config=combo_config.model_dump(),
                    selected_factors=result.payload.get("selected_factors", []),
                    selected_roles=result.payload.get("selected_roles", {}),
                    metrics=result.payload.get("metrics", {}),
                    regime_metrics=result.payload.get("regime_metrics", {}),
                    orthogonality_matrix=result.payload.get("orthogonality_matrix", {}),
                    artifact_paths=result.artifact_paths,
                    summary=result.summary,
                )
            )
        payload = ComboComparisonResult(
            dataset_id=dataset_id,
            instrument=str(prices.columns[0]),
            module_pool=[proposal.factor_id for proposal in proposals],
            compared_combos=entries,
            best_combo_name=best_name,
            summary=f"Compared {len(entries)} combo structures; current best: `{best_name}`.",
        )
        task_dir = self.artifact_store.task_dir(run_id, "compare_combo_structures")
        result_path = task_dir / "combo_comparison.json"
        result_path.write_text(json.dumps(payload.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="compare_combo_structures",
            run_id=run_id,
            status="completed",
            summary=payload.summary,
            artifact_paths=[str(result_path), *artifact_paths],
            payload=payload.model_dump(),
        )

    def optimize_combo_ga(
        self,
        run_id: str,
        combo_config: ComboStructureConfig,
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
        market_df: pd.DataFrame,
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None = None,
        generations: int = 12,
        population_size: int = 20,
        seed: int = 7,
    ) -> TaskResult:
        rng = random.Random(seed)
        population = [self._randomized_combo_config(combo_config, rng) for _ in range(max(population_size, 6))]
        history: list[dict[str, Any]] = []
        best_combo = combo_config
        best_fitness = float("-inf")
        best_metrics: dict[str, Any] = {}
        for generation in range(generations):
            scored_population: list[tuple[float, ComboStructureConfig, dict[str, Any]]] = []
            for candidate in population:
                result = self.compose_configured_overlay_strategy(
                    f"{run_id}_ga_tmp",
                    candidate,
                    proposals,
                    factor_series_map,
                    market_df,
                    prices,
                    dataset_id,
                    goal,
                )
                fitness = self._combo_objective(result.payload.get("metrics", {}), result.payload.get("regime_metrics", {}))
                scored_population.append((fitness, candidate, result.payload))
            scored_population.sort(key=lambda item: item[0], reverse=True)
            generation_best = scored_population[0]
            history.append(
                {
                    "generation": generation,
                    "best_fitness": generation_best[0],
                    "best_config": generation_best[1].model_dump(),
                    "metrics": generation_best[2].get("metrics", {}),
                    "regime_metrics": generation_best[2].get("regime_metrics", {}),
                }
            )
            if generation_best[0] > best_fitness:
                best_fitness = generation_best[0]
                best_combo = generation_best[1]
                best_metrics = generation_best[2]
            elites = [item[1] for item in scored_population[: max(2, population_size // 4)]]
            population = list(elites)
            while len(population) < population_size:
                left, right = rng.sample(elites, k=2)
                child = self._crossover_combo_configs(left, right, rng)
                population.append(self._mutate_combo_config(child, rng))

        best_result = self.compose_configured_overlay_strategy(
            f"{run_id}_{best_combo.name}", best_combo, proposals, factor_series_map, market_df, prices, dataset_id, goal
        )
        optimization_payload = GAOptimizationResult(
            dataset_id=dataset_id,
            instrument=str(prices.columns[0]),
            combo_name=best_combo.name,
            generations=generations,
            population_size=population_size,
            best_fitness=best_fitness,
            best_config={**best_combo.model_dump(), "ga_seed": seed},
            metrics=best_metrics.get("metrics", {}),
            regime_metrics=best_metrics.get("regime_metrics", {}),
            stress_penalty=0.0,
            history=history,
            summary=f"GA searched {generations} generations; best combo `{best_combo.name}` fitness={best_fitness:.4f}.",
        )
        task_dir = self.artifact_store.task_dir(run_id, "optimize_combo_ga")
        result_path = task_dir / "ga_optimization.json"
        result_path.write_text(json.dumps(optimization_payload.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="optimize_combo_ga",
            run_id=run_id,
            status="completed",
            summary=optimization_payload.summary,
            artifact_paths=[str(result_path), *best_result.artifact_paths],
            payload=optimization_payload.model_dump(),
        )

    def _load_phase1_payload(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {"module_pool": [], "combo_configs": []}
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def _proposal_from_payload(self, payload: dict[str, Any]) -> FactorProposal:
        if "signal_postprocess" in payload and payload["signal_postprocess"] is not None:
            payload = {
                **payload,
                "signal_postprocess": SignalPostprocessConfig.model_validate(payload["signal_postprocess"]),
            }
        return FactorProposal.model_validate(payload)

    def _persist_strategy_result(
        self,
        run_id: str,
        task_dir: Path,
        dataset_id: str,
        combo_name: str | None,
        combo_config: dict[str, Any],
        selected_factor_ids: list[str],
        selected_roles: dict[str, str],
        weights: dict[str, float],
        combined_exposure: pd.Series,
        market_df: pd.DataFrame,
        prices: pd.DataFrame,
        orthogonality_matrix: dict[str, dict[str, float]],
        regime_metrics: dict[str, float],
        defensive_override_mask: pd.Series,
    ) -> TaskResult:
        task_dir.mkdir(parents=True, exist_ok=True)
        filtered_exposure = self._apply_turnover_hysteresis(
            combined_exposure,
            defensive_override_mask,
            threshold=float(combo_config.get("hysteresis_threshold", 0.10)) if isinstance(combo_config, dict) else 0.10,
        )
        execution = compute_single_asset_net_returns(market_df, filtered_exposure)
        benchmark_returns = execution.benchmark_returns
        strategy_returns = execution.strategy_returns
        exposure_path = task_dir / "combined_exposure.csv"
        strategy_returns_path = task_dir / "strategy_returns.csv"
        benchmark_returns_path = task_dir / "benchmark_returns.csv"
        filtered_exposure.to_csv(exposure_path, encoding="utf-8")
        strategy_returns.to_csv(strategy_returns_path, encoding="utf-8")
        benchmark_returns.to_csv(benchmark_returns_path, encoding="utf-8")

        proposal_id = f"{run_id}_{combo_name or 'overlay_strategy'}"
        quantstats_result = self.quantstats.evaluate_strategy(
            run_id=proposal_id,
            proposal=FactorProposal(
                factor_id=proposal_id,
                hypothesis="parameterized overlay strategy",
                qlib_expression="",
                required_features=[],
                expected_direction="positive",
                rebalance_frequency="1h",
                strategy_type="dynamic_exposure_overlay",
                notes="auto composed strategy",
            ),
            strategy_returns=strategy_returns,
            benchmark_returns=benchmark_returns,
        )
        metrics = {
            **quantstats_result.payload.get("metrics", {}),
            **self._compute_exposure_stats(filtered_exposure, benchmark_returns),
            **{
                "total_trading_cost": execution.diagnostics.get("total_trading_cost", 0.0),
                "total_funding_cost": execution.diagnostics.get("total_funding_cost", 0.0),
                "avg_turnover": execution.diagnostics.get("avg_turnover", 0.0),
            },
        }
        benchmark_metrics = quantstats_result.payload.get("benchmark_metrics", {})
        summary = (
            f"{'Combo ' + combo_name if combo_name else 'Overlay strategy'} generated using "
            f"{len(selected_factor_ids)} modules; CAGR={metrics.get('cagr', 0.0):.2%}, "
            f"MaxDD={metrics.get('max_drawdown', 0.0):.2%}."
        )
        result = StrategyCompositionResult(
            dataset_id=dataset_id,
            instrument=str(prices.columns[0]),
            combo_name=combo_name,
            combo_config=combo_config,
            selected_factors=selected_factor_ids,
            selected_roles=selected_roles,
            weights=weights,
            exposure_path=str(exposure_path),
            strategy_returns_path=str(strategy_returns_path),
            benchmark_returns_path=str(benchmark_returns_path),
            metrics=metrics,
            regime_metrics=regime_metrics,
            benchmark_metrics=benchmark_metrics,
            orthogonality_matrix=orthogonality_matrix,
            summary=summary,
        )
        result_path = task_dir / "composition_result.json"
        result_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="compose_overlay_strategy",
            run_id=run_id,
            status="completed",
            summary=summary,
            artifact_paths=[
                str(result_path),
                str(exposure_path),
                str(strategy_returns_path),
                str(benchmark_returns_path),
                *quantstats_result.artifact_paths,
            ],
            payload=result.model_dump(),
        )

    def _apply_turnover_hysteresis(
        self,
        target_exposure: pd.Series,
        defensive_override_mask: pd.Series,
        threshold: float = 0.10,
    ) -> pd.Series:
        if target_exposure.empty:
            return target_exposure
        target = target_exposure.fillna(0.0)
        override = defensive_override_mask.reindex(target.index).fillna(False).astype(bool)
        actual = pd.Series(index=target.index, dtype=float)
        actual.iloc[0] = float(target.iloc[0])
        for idx in range(1, len(target)):
            desired = float(target.iloc[idx])
            prev = float(actual.iloc[idx - 1])
            if override.iloc[idx] and desired < prev:
                actual.iloc[idx] = desired
            elif abs(desired - prev) < threshold:
                actual.iloc[idx] = prev
            else:
                actual.iloc[idx] = desired
        return actual.clip(0.0, 1.0).rename("target_exposure")

    def _factor_exposure(
        self,
        proposal: FactorProposal,
        factor_series: pd.Series,
        prices: pd.DataFrame,
        config: ExposureTransformConfig,
    ) -> pd.Series:
        factor_ts = factor_series.unstack("instrument").reindex(prices.index).iloc[:, 0].astype(float)
        aligned_factor = self.execution_engine.align_factor_direction(factor_ts, proposal.expected_direction)
        return self.execution_engine.factor_to_exposure(aligned_factor, config=config)

    def _compute_exposure_stats(self, exposure: pd.Series, benchmark_returns: pd.Series) -> dict[str, float]:
        exposure = exposure.ffill().fillna(0.0)
        turnover_per_bar = exposure.diff().abs().fillna(0.0)
        positive_benchmark = benchmark_returns > 0
        upside_capture = 0.0
        if positive_benchmark.any():
            base = benchmark_returns.loc[positive_benchmark].mean()
            if float(base) != 0.0:
                upside_capture = float((exposure.loc[positive_benchmark] * benchmark_returns.loc[positive_benchmark]).mean() / base)
        return {
            "avg_exposure": float(exposure.mean()),
            "avg_turnover_per_bar": float(turnover_per_bar.mean()),
            "avg_turnover_per_day": float(turnover_per_bar.mean() * 24.0),
            "upside_capture": upside_capture,
        }

    def _compute_regime_metrics(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series,
        goal: ResearchGoal | None,
    ) -> dict[str, float]:
        if goal is None or goal.regime_filter is None or not goal.regime_filter.windows:
            return self.execution_engine.compute_metrics(strategy_returns, benchmark_returns)
        mask = pd.Series(False, index=strategy_returns.index)
        for window in goal.regime_filter.windows:
            start = pd.Timestamp(window.start)
            end = pd.Timestamp(window.end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            mask = mask | ((strategy_returns.index >= start) & (strategy_returns.index <= end))
        regime_strategy = strategy_returns.loc[mask].dropna()
        regime_benchmark = benchmark_returns.loc[mask].dropna()
        if regime_strategy.empty or regime_benchmark.empty:
            return self.execution_engine.compute_metrics(strategy_returns, benchmark_returns)
        return self.execution_engine.compute_metrics(regime_strategy, regime_benchmark)

    def _combo_objective(self, metrics: dict[str, float], regime_metrics: dict[str, float]) -> float:
        regime_sharpe = float(regime_metrics.get("sharpe", 0.0))
        regime_cagr = float(regime_metrics.get("annual_return", 0.0))
        full_sharpe = float(metrics.get("sharpe", 0.0))
        full_drawdown = abs(float(metrics.get("max_drawdown", 0.0)))
        return regime_sharpe + 0.5 * full_sharpe + 2.0 * regime_cagr - 1.2 * full_drawdown

    def _randomized_combo_config(self, base: ComboStructureConfig, rng: random.Random) -> ComboStructureConfig:
        payload = {
            **base.model_dump(),
            "anchor_scale": rng.uniform(0.7, 1.4),
            "soft_floor": rng.uniform(0.0, 0.6),
            "brake_floor": rng.uniform(0.0, 0.5),
            "soft_power": rng.uniform(0.6, 1.8),
            "brake_power": rng.uniform(0.6, 1.8),
            "portfolio_floor": rng.uniform(0.0, 0.15),
            "portfolio_cap": rng.uniform(0.75, 1.0),
        }
        return ComboStructureConfig.model_validate(payload)

    def _crossover_combo_configs(
        self,
        left: ComboStructureConfig,
        right: ComboStructureConfig,
        rng: random.Random,
    ) -> ComboStructureConfig:
        return ComboStructureConfig.model_validate(
            {
                **left.model_dump(),
                "anchor_scale": rng.choice([left.anchor_scale, right.anchor_scale]),
                "soft_floor": rng.choice([left.soft_floor, right.soft_floor]),
                "brake_floor": rng.choice([left.brake_floor, right.brake_floor]),
                "soft_power": rng.choice([left.soft_power, right.soft_power]),
                "brake_power": rng.choice([left.brake_power, right.brake_power]),
                "portfolio_floor": rng.choice([left.portfolio_floor, right.portfolio_floor]),
                "portfolio_cap": rng.choice([left.portfolio_cap, right.portfolio_cap]),
            }
        )

    def _mutate_combo_config(self, combo: ComboStructureConfig, rng: random.Random) -> ComboStructureConfig:
        payload = combo.model_dump()
        payload["anchor_scale"] = min(1.6, max(0.5, payload["anchor_scale"] + rng.uniform(-0.1, 0.1)))
        payload["soft_floor"] = min(0.8, max(0.0, payload["soft_floor"] + rng.uniform(-0.08, 0.08)))
        payload["brake_floor"] = min(0.8, max(0.0, payload["brake_floor"] + rng.uniform(-0.08, 0.08)))
        return ComboStructureConfig.model_validate(payload)
