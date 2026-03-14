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

    def __init__(self, artifact_store: ArtifactStore) -> None:
        self.artifact_store = artifact_store
        self.execution_engine = ExecutionEngine()
        self.validator = FactorValidationAdapter(artifact_store)
        self.quantstats = QuantStatsAdapter(artifact_store)

    def frozen_phase1_module_pool(self) -> list[FactorProposal]:
        return [
            FactorProposal(
                factor_id="phase1_alpha_reentry_core",
                hypothesis="上涨中的回踩再进入核心模块。",
                qlib_expression="(Mean($close, 48) / Ref(Mean($close, 48), 1)) * (Mean($close, 12) / $close)",
                required_features=["$close"],
                expected_direction="positive",
                rebalance_frequency="1h",
                strategy_type="dynamic_exposure_overlay",
                notes="固定模块池：上涨中的回踩再进入。",
                role="alpha_reentry",
            ),
            FactorProposal(
                factor_id="phase1_vol_brake_wick",
                hypothesis="长影线和天地针代表清算与流动性猎杀风险，应强力刹车。",
                qlib_expression="Mean(($high - $low) / (Abs($close - $open) + 1e-9), 5)",
                required_features=["$open", "$high", "$low", "$close"],
                expected_direction="negative",
                rebalance_frequency="1h",
                strategy_type="dynamic_exposure_overlay",
                notes="固定模块池：Wick-to-body 尾部风险刹车。",
                role="vol_brake",
                signal_postprocess=SignalPostprocessConfig(
                    lookback=60,
                    quantile=0.9,
                    cooldown_bars=12,
                ),
            ),
            FactorProposal(
                factor_id="phase1_volume_divergence_core",
                hypothesis="价格继续拉升但量能萎缩代表上涨燃料不足，应减少追涨。",
                qlib_expression="(($close / Mean($close, 24)) - 1) * (1 - ($volume / (Mean($volume, 24) + 1e-9)))",
                required_features=["$close", "$volume"],
                expected_direction="negative",
                rebalance_frequency="1h",
                strategy_type="dynamic_exposure_overlay",
                notes="固定模块池：量价背离衰竭过滤器。",
                role="alpha_misc",
                signal_postprocess=SignalPostprocessConfig(
                    lookback=60,
                    quantile=0.9,
                    cooldown_bars=12,
                ),
            ),
        ]

    def phase1_combo_configs(self) -> list[ComboStructureConfig]:
        return [
            ComboStructureConfig(
                name="volume_divergence_hysteresis",
                description="回退至 volume_divergence_challenger 核心逻辑，并加入迟滞门限降低换手。",
                composition_mode="legacy_gate",
                anchor_factor_id="phase1_alpha_reentry_core",
                soft_gate_factor_ids=["phase1_volume_divergence_core"],
                brake_factor_id="phase1_vol_brake_wick",
                anchor_scale=1.0,
                soft_floor=0.25,
                brake_floor=0.10,
                portfolio_floor=0.0,
                portfolio_cap=1.0,
            ),
        ]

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
        prices: pd.DataFrame,
        dataset_id: str,
    ) -> TaskResult:
        task_dir = self.artifact_store.task_dir(run_id, "compose_overlay_strategy")
        selected_proposals = [proposal for proposal in proposals if proposal.factor_id in selected_factor_ids]
        if not selected_proposals:
            result = StrategyCompositionResult(
                dataset_id=dataset_id,
                instrument=str(prices.columns[0]),
                summary="没有可组合的白名单因子。",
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
            role = proposal.role or self.validator._infer_role(proposal)
            factor_series = factor_series_map[proposal.factor_id].unstack("instrument").reindex(prices.index).iloc[:, 0]
            aligned_factor = self.execution_engine.align_factor_direction(factor_series.astype(float), proposal.expected_direction)
            exposures[proposal.factor_id] = self.execution_engine.factor_to_exposure(aligned_factor)
            weights[proposal.factor_id] = self.ROLE_WEIGHTS.get(role, self.ROLE_WEIGHTS["alpha_misc"])
            selected_roles[proposal.factor_id] = role

        exposure_frame = pd.DataFrame(exposures).sort_index()
        total_weight = sum(weights.values()) or 1.0
        normalized_weights = {factor_id: weight / total_weight for factor_id, weight in weights.items()}
        combined_exposure = sum(exposure_frame[factor_id] * normalized_weights[factor_id] for factor_id in exposure_frame.columns)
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
            prices=prices,
            orthogonality_matrix=self.validator._build_orthogonality_matrix(selected_proposals, factor_series_map),
            regime_metrics={},
            defensive_override_mask=pd.Series(False, index=combined_exposure.index),
        )

    def compose_configured_overlay_strategy(
        self,
        run_id: str,
        combo_config: ComboStructureConfig,
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None = None,
    ) -> TaskResult:
        task_dir = self.artifact_store.task_dir(run_id, "compose_overlay_strategy") / combo_config.name
        composition = self._compose_from_config(combo_config, proposals, factor_series_map, prices, dataset_id, goal)
        return self._persist_strategy_result(
            run_id=run_id,
            task_dir=task_dir,
            dataset_id=dataset_id,
            combo_name=combo_config.name,
            combo_config=combo_config.model_dump(),
            selected_factor_ids=composition["selected_factor_ids"],
            selected_roles=composition["selected_roles"],
            weights=composition["weights"],
            combined_exposure=composition["combined_exposure"],
            prices=prices,
            orthogonality_matrix=composition["orthogonality_matrix"],
            regime_metrics=composition["regime_metrics"],
            defensive_override_mask=composition.get("defensive_override_mask"),
        )

    def compare_combo_structures(
        self,
        run_id: str,
        combo_configs: list[ComboStructureConfig],
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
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
                run_id=run_id,
                combo_config=combo_config,
                proposals=proposals,
                factor_series_map=factor_series_map,
                prices=prices,
                dataset_id=dataset_id,
                goal=goal,
            )
            artifact_paths.extend(result.artifact_paths)
            score = self._combo_objective(
                result.payload.get("metrics", {}),
                result.payload.get("regime_metrics", {}),
                self._compute_stress_penalty_from_artifacts(
                    Path(result.payload.get("strategy_returns_path", "")),
                    Path(result.payload.get("benchmark_returns_path", "")),
                ),
            )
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

        summary = f"共比较 {len(entries)} 套组合结构；当前最佳：`{best_name}`。"
        payload = ComboComparisonResult(
            dataset_id=dataset_id,
            instrument=str(prices.columns[0]),
            module_pool=[proposal.factor_id for proposal in proposals],
            compared_combos=entries,
            best_combo_name=best_name,
            summary=summary,
        )
        task_dir = self.artifact_store.task_dir(run_id, "compare_combo_structures")
        result_path = task_dir / "combo_comparison.json"
        result_path.write_text(json.dumps(payload.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="compare_combo_structures",
            run_id=run_id,
            status="completed",
            summary=summary,
            artifact_paths=[str(result_path), *artifact_paths],
            payload=payload.model_dump(),
        )

    def optimize_combo_ga(
        self,
        run_id: str,
        combo_config: ComboStructureConfig,
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None = None,
        generations: int = 12,
        population_size: int = 20,
    ) -> TaskResult:
        population = [self._randomized_combo_config(combo_config) for _ in range(max(population_size, 6))]
        history: list[dict[str, Any]] = []
        best_payload: dict[str, Any] | None = None
        best_combo = combo_config
        best_fitness = float("-inf")

        for generation in range(generations):
            scored_population: list[tuple[float, ComboStructureConfig, dict[str, Any]]] = []
            for candidate in population:
                composition = self._compose_from_config(candidate, proposals, factor_series_map, prices, dataset_id, goal)
                stress_penalty = self._compute_stress_penalty(
                    composition["strategy_returns"],
                    composition["benchmark_returns"],
                )
                fitness = self._combo_objective(
                    composition["metrics"],
                    composition["regime_metrics"],
                    stress_penalty,
                )
                scored_population.append(
                    (
                        fitness,
                        candidate,
                        {
                            "metrics": composition["metrics"],
                            "regime_metrics": composition["regime_metrics"],
                            "stress_penalty": stress_penalty,
                        },
                    )
                )
            scored_population.sort(key=lambda item: item[0], reverse=True)
            generation_best = scored_population[0]
            history.append(
                {
                    "generation": generation,
                    "best_fitness": generation_best[0],
                    "best_config": generation_best[1].model_dump(),
                    "metrics": generation_best[2]["metrics"],
                    "regime_metrics": generation_best[2]["regime_metrics"],
                    "stress_penalty": generation_best[2]["stress_penalty"],
                }
            )
            if generation_best[0] > best_fitness:
                best_fitness = generation_best[0]
                best_combo = generation_best[1]
                best_payload = generation_best[2]

            elite_count = max(2, population_size // 4)
            elites = [item[1] for item in scored_population[:elite_count]]
            next_population = list(elites)
            while len(next_population) < population_size:
                left, right = random.sample(elites, k=2)
                child = self._crossover_combo_configs(left, right)
                next_population.append(self._mutate_combo_config(child))
            population = next_population

        best_result = self.compose_configured_overlay_strategy(
            run_id=f"{run_id}_{best_combo.name}",
            combo_config=best_combo,
            proposals=proposals,
            factor_series_map=factor_series_map,
            prices=prices,
            dataset_id=dataset_id,
            goal=goal,
        )
        optimization_payload = GAOptimizationResult(
            dataset_id=dataset_id,
            instrument=str(prices.columns[0]),
            combo_name=best_combo.name,
            generations=generations,
            population_size=population_size,
            best_fitness=best_fitness,
            best_config=best_combo.model_dump(),
            metrics=(best_payload or {}).get("metrics", {}),
            regime_metrics=(best_payload or {}).get("regime_metrics", {}),
            stress_penalty=(best_payload or {}).get("stress_penalty", 0.0),
            history=history,
            summary=f"GA 已完成 {generations} 代搜索；最佳组合 `{best_combo.name}` fitness={best_fitness:.4f}。",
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

    def _compose_from_config(
        self,
        combo_config: ComboStructureConfig,
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None,
    ) -> dict[str, Any]:
        if combo_config.composition_mode == "breakout_upgrade":
            return self._compose_breakout_upgrade(combo_config, proposals, factor_series_map, prices, dataset_id, goal)
        if combo_config.composition_mode == "reentry_lock_upgrade":
            return self._compose_reentry_lock_upgrade(combo_config, proposals, factor_series_map, prices, dataset_id, goal)

        proposal_map = {proposal.factor_id: proposal for proposal in proposals}
        factor_ids = [combo_config.anchor_factor_id, *combo_config.soft_gate_factor_ids]
        if combo_config.brake_factor_id is not None:
            factor_ids.append(combo_config.brake_factor_id)
        selected_proposals = [proposal_map[factor_id] for factor_id in factor_ids if factor_id in proposal_map]
        selected_roles = {proposal.factor_id: proposal.role or self.validator._infer_role(proposal) for proposal in selected_proposals}

        anchor_exposure = self._factor_exposure(
            proposal_map[combo_config.anchor_factor_id],
            factor_series_map[combo_config.anchor_factor_id],
            prices,
            combo_config.exposure_transform,
        )
        soft_exposures = [
            self._factor_exposure(proposal_map[factor_id], factor_series_map[factor_id], prices, combo_config.exposure_transform)
            for factor_id in combo_config.soft_gate_factor_ids
            if factor_id in proposal_map and factor_id in factor_series_map
        ]
        soft_gate = pd.Series(1.0, index=prices.index, name="soft_gate")
        if soft_exposures:
            soft_mean = pd.concat(soft_exposures, axis=1).mean(axis=1)
            soft_gate = combo_config.soft_floor + (1.0 - combo_config.soft_floor) * soft_mean.clip(0.0, 1.0).pow(
                combo_config.soft_power
            )

        brake_gate = pd.Series(1.0, index=prices.index, name="brake_gate")
        brake_trigger = pd.Series(0.0, index=prices.index, name="brake_trigger")
        if combo_config.brake_factor_id is not None and combo_config.brake_factor_id in proposal_map:
            brake_series = factor_series_map[combo_config.brake_factor_id].unstack("instrument").reindex(prices.index).iloc[:, 0].astype(float)
            brake_trigger = brake_series.clip(lower=0.0, upper=1.0).fillna(0.0)
            brake_exposure = self._factor_exposure(
                proposal_map[combo_config.brake_factor_id],
                factor_series_map[combo_config.brake_factor_id],
                prices,
                combo_config.exposure_transform,
            )
            brake_gate = combo_config.brake_floor + (1.0 - combo_config.brake_floor) * brake_exposure.clip(0.0, 1.0).pow(
                combo_config.brake_power
            )

        combined_exposure = (
            combo_config.anchor_scale * anchor_exposure.clip(0.0, 1.0) * soft_gate.clip(0.0, 1.0) * brake_gate.clip(0.0, 1.0)
        ).clip(combo_config.portfolio_floor, combo_config.portfolio_cap).rename("target_exposure")
        defensive_override_mask = brake_trigger.gt(0.0)
        if combo_config.soft_gate_factor_ids:
            soft_trigger_components = [
                factor_series_map[factor_id].unstack("instrument").reindex(prices.index).iloc[:, 0].astype(float).clip(lower=0.0, upper=1.0)
                for factor_id in combo_config.soft_gate_factor_ids
                if factor_id in factor_series_map
            ]
            if soft_trigger_components:
                soft_trigger = pd.concat(soft_trigger_components, axis=1).max(axis=1).fillna(0.0)
                defensive_override_mask = defensive_override_mask | soft_trigger.gt(0.0)

        benchmark_returns = prices.iloc[:, 0].pct_change().shift(-1).fillna(0.0).rename("benchmark_returns")
        strategy_returns = (combined_exposure * benchmark_returns).rename("strategy_returns")
        metrics = self.execution_engine.compute_metrics(strategy_returns, benchmark_returns)
        regime_metrics = self._compute_regime_metrics(strategy_returns, benchmark_returns, goal)
        orthogonality_matrix = self.validator._build_orthogonality_matrix(selected_proposals, factor_series_map)
        return {
            "selected_factor_ids": factor_ids,
            "selected_roles": selected_roles,
            "weights": {
                combo_config.anchor_factor_id: combo_config.anchor_scale,
                **{factor_id: combo_config.soft_power for factor_id in combo_config.soft_gate_factor_ids},
                **({combo_config.brake_factor_id: combo_config.brake_power} if combo_config.brake_factor_id else {}),
            },
            "combined_exposure": combined_exposure,
            "strategy_returns": strategy_returns,
            "benchmark_returns": benchmark_returns,
            "metrics": metrics,
            "regime_metrics": regime_metrics,
            "orthogonality_matrix": orthogonality_matrix,
            "dataset_id": dataset_id,
            "defensive_override_mask": defensive_override_mask,
        }

    def _compose_breakout_upgrade(
        self,
        combo_config: ComboStructureConfig,
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None,
    ) -> dict[str, Any]:
        proposal_map = {proposal.factor_id: proposal for proposal in proposals}
        factor_ids = [
            factor_id
            for factor_id in [
                combo_config.beta_factor_id,
                combo_config.reentry_factor_id,
                combo_config.breakout_factor_id,
                combo_config.divergence_factor_id,
                combo_config.brake_factor_id,
            ]
            if factor_id
        ]
        selected_proposals = [proposal_map[factor_id] for factor_id in factor_ids if factor_id in proposal_map]
        selected_roles = {proposal.factor_id: proposal.role or self.validator._infer_role(proposal) for proposal in selected_proposals}

        dynamic_beta = self._dynamic_beta_base(prices, combo_config)
        reentry_signal = self._alpha_addon(
            proposal_map[combo_config.reentry_factor_id],
            factor_series_map[combo_config.reentry_factor_id],
            prices,
            combo_config.exposure_transform,
        ) * combo_config.reentry_scale
        breakout_signal = pd.Series(0.0, index=prices.index, name="breakout_signal")
        if combo_config.breakout_factor_id:
            breakout_signal = self._alpha_addon(
                proposal_map[combo_config.breakout_factor_id],
                factor_series_map[combo_config.breakout_factor_id],
                prices,
                combo_config.exposure_transform,
            ) * combo_config.breakout_scale

        divergence_penalty = pd.Series(0.0, index=prices.index, name="divergence_penalty")
        if combo_config.divergence_factor_id:
            divergence_penalty = self._risk_penalty(
                factor_series_map[combo_config.divergence_factor_id],
                prices,
            ) * combo_config.divergence_scale

        brake_penalty = pd.Series(0.0, index=prices.index, name="brake_penalty")
        if combo_config.brake_factor_id:
            brake_penalty = self._risk_penalty(
                factor_series_map[combo_config.brake_factor_id],
                prices,
            ) * combo_config.brake_scale

        attack_signal = pd.concat([reentry_signal.rename("reentry"), breakout_signal.rename("breakout")], axis=1).max(axis=1)
        combined_exposure = (
            dynamic_beta + attack_signal - divergence_penalty - brake_penalty
        ).clip(combo_config.portfolio_floor, combo_config.portfolio_cap).rename("target_exposure")

        benchmark_returns = prices.iloc[:, 0].pct_change().shift(-1).fillna(0.0).rename("benchmark_returns")
        strategy_returns = (combined_exposure * benchmark_returns).rename("strategy_returns")
        metrics = self.execution_engine.compute_metrics(strategy_returns, benchmark_returns)
        metrics.update(self._compute_exposure_stats(combined_exposure, benchmark_returns))
        regime_metrics = self._compute_regime_metrics(strategy_returns, benchmark_returns, goal)
        regime_metrics.update(self._compute_regime_exposure_stats(combined_exposure, benchmark_returns, goal))
        orthogonality_matrix = self.validator._build_orthogonality_matrix(selected_proposals, factor_series_map)
        return {
            "selected_factor_ids": factor_ids,
            "selected_roles": selected_roles,
            "weights": {
                "beta_bull_exposure": combo_config.beta_bull_exposure,
                "beta_bear_exposure": combo_config.beta_bear_exposure,
                combo_config.reentry_factor_id or "reentry": combo_config.reentry_scale,
                combo_config.breakout_factor_id or "breakout": combo_config.breakout_scale,
                combo_config.divergence_factor_id or "divergence": combo_config.divergence_scale,
                combo_config.brake_factor_id or "brake": combo_config.brake_scale,
            },
            "combined_exposure": combined_exposure,
            "strategy_returns": strategy_returns,
            "benchmark_returns": benchmark_returns,
            "metrics": metrics,
            "regime_metrics": regime_metrics,
            "orthogonality_matrix": orthogonality_matrix,
            "dataset_id": dataset_id,
            "defensive_override_mask": pd.Series(False, index=combined_exposure.index),
        }

    def _compose_reentry_lock_upgrade(
        self,
        combo_config: ComboStructureConfig,
        proposals: list[FactorProposal],
        factor_series_map: dict[str, pd.Series],
        prices: pd.DataFrame,
        dataset_id: str,
        goal: ResearchGoal | None,
    ) -> dict[str, Any]:
        proposal_map = {proposal.factor_id: proposal for proposal in proposals}
        factor_ids = [combo_config.beta_factor_id, combo_config.reentry_factor_id, combo_config.divergence_factor_id, combo_config.brake_factor_id]
        factor_ids.extend(combo_config.soft_gate_factor_ids)
        factor_ids = [factor_id for factor_id in factor_ids if factor_id]
        selected_proposals = [proposal_map[factor_id] for factor_id in factor_ids if factor_id in proposal_map]
        selected_roles = {proposal.factor_id: proposal.role or self.validator._infer_role(proposal) for proposal in selected_proposals}

        dynamic_beta = self._dynamic_beta_base(prices, combo_config)
        reentry_signal = self._alpha_addon(
            proposal_map[combo_config.reentry_factor_id],
            factor_series_map[combo_config.reentry_factor_id],
            prices,
            combo_config.exposure_transform,
        ) * combo_config.reentry_scale
        reentry_trigger = (reentry_signal >= combo_config.reentry_trigger_threshold).astype(float)
        reentry_hold_state = self._rolling_hold_state(reentry_trigger, combo_config.reentry_hold_bars)
        reentry_locked = self._rolling_hold_value(reentry_signal.where(reentry_trigger > 0, 0.0), combo_config.reentry_hold_bars)

        divergence_penalty = pd.Series(0.0, index=prices.index, name="divergence_penalty")
        if combo_config.divergence_factor_id:
            divergence_penalty = self._risk_penalty(
                factor_series_map[combo_config.divergence_factor_id],
                prices,
            ) * combo_config.divergence_scale

        soft_penalty = pd.Series(0.0, index=prices.index, name="soft_penalty")
        if combo_config.soft_gate_factor_ids:
            soft_components = [
                self._risk_penalty(factor_series_map[factor_id], prices)
                for factor_id in combo_config.soft_gate_factor_ids
                if factor_id in factor_series_map
            ]
            if soft_components:
                soft_penalty = pd.concat(soft_components, axis=1).mean(axis=1)

        non_extreme_penalty = (divergence_penalty + soft_penalty).clip(lower=0.0)
        non_extreme_penalty = non_extreme_penalty.where(reentry_hold_state <= 0.0, 0.0)

        brake_penalty = pd.Series(0.0, index=prices.index, name="brake_penalty")
        if combo_config.brake_factor_id:
            brake_penalty = self._risk_penalty(
                factor_series_map[combo_config.brake_factor_id],
                prices,
            ) * combo_config.brake_scale

        combined_exposure = (
            dynamic_beta + reentry_locked - non_extreme_penalty - brake_penalty
        ).clip(combo_config.portfolio_floor, combo_config.portfolio_cap).rename("target_exposure")

        benchmark_returns = prices.iloc[:, 0].pct_change().shift(-1).fillna(0.0).rename("benchmark_returns")
        strategy_returns = (combined_exposure * benchmark_returns).rename("strategy_returns")
        metrics = self.execution_engine.compute_metrics(strategy_returns, benchmark_returns)
        metrics.update(self._compute_exposure_stats(combined_exposure, benchmark_returns))
        metrics["hold_state_ratio"] = float(reentry_hold_state.mean())
        regime_metrics = self._compute_regime_metrics(strategy_returns, benchmark_returns, goal)
        regime_metrics.update(self._compute_regime_exposure_stats(combined_exposure, benchmark_returns, goal))
        orthogonality_matrix = self.validator._build_orthogonality_matrix(selected_proposals, factor_series_map)
        return {
            "selected_factor_ids": factor_ids,
            "selected_roles": selected_roles,
            "weights": {
                "beta_bull_exposure": combo_config.beta_bull_exposure,
                "beta_bear_exposure": combo_config.beta_bear_exposure,
                combo_config.reentry_factor_id or "reentry": combo_config.reentry_scale,
                combo_config.divergence_factor_id or "divergence": combo_config.divergence_scale,
                combo_config.brake_factor_id or "brake": combo_config.brake_scale,
                "reentry_hold_bars": float(combo_config.reentry_hold_bars),
            },
            "combined_exposure": combined_exposure,
            "strategy_returns": strategy_returns,
            "benchmark_returns": benchmark_returns,
            "metrics": metrics,
            "regime_metrics": regime_metrics,
            "orthogonality_matrix": orthogonality_matrix,
            "dataset_id": dataset_id,
        }

    def _persist_strategy_result(
        self,
        run_id: str,
        task_dir,
        dataset_id: str,
        combo_name: str | None,
        combo_config: dict[str, Any],
        selected_factor_ids: list[str],
        selected_roles: dict[str, str],
        weights: dict[str, float],
        combined_exposure: pd.Series,
        prices: pd.DataFrame,
        orthogonality_matrix: dict[str, dict[str, float]],
        regime_metrics: dict[str, float],
        defensive_override_mask: pd.Series | None = None,
    ) -> TaskResult:
        task_dir.mkdir(parents=True, exist_ok=True)
        filtered_exposure = self._apply_turnover_hysteresis(
            combined_exposure,
            defensive_override_mask if defensive_override_mask is not None else pd.Series(False, index=combined_exposure.index),
            threshold=float(combo_config.get("hysteresis_threshold", 0.10)) if isinstance(combo_config, dict) else 0.10,
        )
        benchmark_returns = prices.iloc[:, 0].pct_change().shift(-1).fillna(0.0).rename("benchmark_returns")
        strategy_returns = (filtered_exposure * benchmark_returns).rename("strategy_returns")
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
        metrics = quantstats_result.payload.get("metrics", {})
        benchmark_metrics = quantstats_result.payload.get("benchmark_metrics", {})
        metrics = {**metrics, **self._compute_exposure_stats(filtered_exposure, benchmark_returns)}
        summary_prefix = f"组合 `{combo_name}`" if combo_name else "组合策略"
        summary = (
            f"{summary_prefix} 已生成，使用 {len(selected_factor_ids)} 个模块；"
            f"CAGR={metrics.get('cagr', 0.0):.2%}，"
            f"MaxDD={metrics.get('max_drawdown', 0.0):.2%}。"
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
        artifact_paths = [
            str(result_path),
            str(exposure_path),
            str(strategy_returns_path),
            str(benchmark_returns_path),
            *quantstats_result.artifact_paths,
        ]
        return TaskResult(
            task_type="compose_overlay_strategy",
            run_id=run_id,
            status="completed",
            summary=summary,
            artifact_paths=artifact_paths,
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

    def _alpha_addon(
        self,
        proposal: FactorProposal,
        factor_series: pd.Series,
        prices: pd.DataFrame,
        config: ExposureTransformConfig,
    ) -> pd.Series:
        exposure = self._factor_exposure(proposal, factor_series, prices, config)
        denom = max(config.exposure_cap - config.center_exposure, 1e-9)
        addon = ((exposure - config.center_exposure) / denom).clip(lower=0.0, upper=1.0)
        return addon.rename(f"{proposal.factor_id}_addon")

    def _risk_penalty(
        self,
        factor_series: pd.Series,
        prices: pd.DataFrame,
    ) -> pd.Series:
        factor_ts = factor_series.unstack("instrument").reindex(prices.index).iloc[:, 0].astype(float)
        return factor_ts.clip(lower=0.0, upper=1.0).fillna(0.0).rename("risk_penalty")

    def _rolling_hold_state(self, trigger_signal: pd.Series, hold_bars: int) -> pd.Series:
        hold = max(int(hold_bars), 1)
        return trigger_signal.rolling(hold, min_periods=1).max().fillna(0.0)

    def _rolling_hold_value(self, trigger_values: pd.Series, hold_bars: int) -> pd.Series:
        hold = max(int(hold_bars), 1)
        return trigger_values.rolling(hold, min_periods=1).max().fillna(0.0)

    def _dynamic_beta_base(
        self,
        prices: pd.DataFrame,
        combo_config: ComboStructureConfig,
    ) -> pd.Series:
        price_ts = prices.iloc[:, 0].astype(float)
        sma_fast = price_ts.rolling(combo_config.beta_fast_window, min_periods=max(10, combo_config.beta_fast_window // 2)).mean()
        sma_slow = price_ts.rolling(combo_config.beta_slow_window, min_periods=max(20, combo_config.beta_slow_window // 2)).mean()
        bull = (sma_fast > sma_slow) & (price_ts > sma_fast)
        beta = pd.Series(combo_config.beta_bear_exposure, index=prices.index, name="dynamic_beta_base")
        beta.loc[bull.fillna(False)] = combo_config.beta_bull_exposure
        return beta.astype(float)

    def _compute_exposure_stats(
        self,
        exposure: pd.Series,
        benchmark_returns: pd.Series,
    ) -> dict[str, float]:
        exposure = exposure.ffill().fillna(0.0)
        turnover_per_bar = exposure.diff().abs().fillna(0.0)
        positive_benchmark = benchmark_returns > 0
        upside_capture = 0.0
        if positive_benchmark.any():
            base = benchmark_returns.loc[positive_benchmark].mean()
            if float(base) != 0.0:
                upside_capture = float((exposure.loc[positive_benchmark] * benchmark_returns.loc[positive_benchmark]).mean() / base)
        direction = np.sign(exposure.diff().fillna(0.0))
        flips = ((direction * direction.shift(1).fillna(0.0)) < 0).astype(float)
        rolling_flips = flips.rolling(24, min_periods=1).sum()
        return {
            "avg_exposure": float(exposure.mean()),
            "avg_turnover_per_bar": float(turnover_per_bar.mean()),
            "avg_turnover_per_day": float(turnover_per_bar.mean() * 24.0),
            "upside_capture": upside_capture,
            "max_flips_24h": float(rolling_flips.max()),
            "whipsaw_windows_24h": float((rolling_flips > 1).sum()),
        }

    def _compute_regime_exposure_stats(
        self,
        exposure: pd.Series,
        benchmark_returns: pd.Series,
        goal: ResearchGoal | None,
    ) -> dict[str, float]:
        if goal is None or goal.regime_filter is None or not goal.regime_filter.windows:
            return self._compute_exposure_stats(exposure, benchmark_returns)
        mask = pd.Series(False, index=exposure.index)
        for window in goal.regime_filter.windows:
            start = pd.Timestamp(window.start)
            end = pd.Timestamp(window.end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            mask = mask | ((exposure.index >= start) & (exposure.index <= end))
        return self._compute_exposure_stats(exposure.loc[mask], benchmark_returns.loc[mask])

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

    def _compute_stress_penalty(self, strategy_returns: pd.Series, benchmark_returns: pd.Series) -> float:
        penalty = 0.0
        for _, start, end in self.validator.STRESS_WINDOWS:
            strategy_window = strategy_returns.loc[start:end]
            benchmark_window = benchmark_returns.loc[start:end]
            if strategy_window.empty or benchmark_window.empty:
                continue
            strategy_total = float((1.0 + strategy_window.fillna(0.0)).prod() - 1.0)
            benchmark_total = float((1.0 + benchmark_window.fillna(0.0)).prod() - 1.0)
            penalty += max(0.0, benchmark_total - strategy_total)
        return penalty

    def _compute_stress_penalty_from_artifacts(self, strategy_path: Path, benchmark_path: Path) -> float:
        if not strategy_path.exists() or not benchmark_path.exists():
            return 0.0
        strategy_returns = pd.read_csv(strategy_path, index_col=0).iloc[:, 0]
        benchmark_returns = pd.read_csv(benchmark_path, index_col=0).iloc[:, 0]
        strategy_returns.index = pd.to_datetime(strategy_returns.index)
        benchmark_returns.index = pd.to_datetime(benchmark_returns.index)
        return self._compute_stress_penalty(strategy_returns, benchmark_returns)

    def _combo_objective(
        self,
        metrics: dict[str, float],
        regime_metrics: dict[str, float],
        stress_penalty: float,
    ) -> float:
        regime_sharpe = float(regime_metrics.get("sharpe", 0.0))
        regime_cagr = float(regime_metrics.get("annual_return", 0.0))
        full_sharpe = float(metrics.get("sharpe", 0.0))
        full_drawdown = abs(float(metrics.get("max_drawdown", 0.0)))
        return regime_sharpe + 0.5 * full_sharpe + 2.0 * regime_cagr - 1.2 * full_drawdown - 3.0 * stress_penalty

    def _randomized_combo_config(self, base: ComboStructureConfig) -> ComboStructureConfig:
        payload = {
            **base.model_dump(),
            "anchor_scale": random.uniform(0.7, 1.4),
            "soft_floor": random.uniform(0.0, 0.6),
            "brake_floor": random.uniform(0.0, 0.5),
            "soft_power": random.uniform(0.6, 1.8),
            "brake_power": random.uniform(0.6, 1.8),
            "portfolio_floor": random.uniform(0.0, 0.15),
            "portfolio_cap": random.uniform(0.75, 1.0),
            "exposure_transform": {
                "rolling_window": random.randint(36, 96),
                "min_periods": random.randint(12, 36),
                "center_exposure": random.uniform(0.35, 0.65),
                "scale": random.uniform(0.12, 0.35),
                "z_clip": random.uniform(1.2, 3.0),
                "exposure_floor": random.uniform(0.0, 0.15),
                "exposure_cap": random.uniform(0.85, 1.0),
            },
        }
        if base.composition_mode == "breakout_upgrade":
            payload.update(
                {
                    "beta_bull_exposure": random.uniform(0.35, 0.65),
                    "beta_bear_exposure": random.uniform(0.02, 0.2),
                    "reentry_scale": random.uniform(0.5, 1.5),
                    "breakout_scale": random.uniform(0.5, 1.5),
                    "divergence_scale": random.uniform(0.4, 1.4),
                    "brake_scale": random.uniform(0.4, 1.4),
                }
            )
        if base.composition_mode == "reentry_lock_upgrade":
            payload.update(
                {
                    "beta_bull_exposure": random.uniform(0.35, 0.65),
                    "beta_bear_exposure": random.uniform(0.02, 0.15),
                    "reentry_scale": random.uniform(0.6, 1.4),
                    "divergence_scale": random.uniform(0.4, 1.4),
                    "brake_scale": random.uniform(0.4, 1.4),
                    "reentry_trigger_threshold": random.uniform(0.05, 0.25),
                    "reentry_hold_bars": random.randint(4, 12),
                }
            )
        return ComboStructureConfig.model_validate(payload)

    def _crossover_combo_configs(self, left: ComboStructureConfig, right: ComboStructureConfig) -> ComboStructureConfig:
        left_payload = left.model_dump()
        right_payload = right.model_dump()
        exposure_payload = {}
        for key in left_payload["exposure_transform"]:
            exposure_payload[key] = random.choice(
                [left_payload["exposure_transform"][key], right_payload["exposure_transform"][key]]
            )
        return ComboStructureConfig.model_validate(
            {
                **left_payload,
                "anchor_scale": random.choice([left.anchor_scale, right.anchor_scale]),
                "soft_floor": random.choice([left.soft_floor, right.soft_floor]),
                "brake_floor": random.choice([left.brake_floor, right.brake_floor]),
                "soft_power": random.choice([left.soft_power, right.soft_power]),
                "brake_power": random.choice([left.brake_power, right.brake_power]),
                "portfolio_floor": random.choice([left.portfolio_floor, right.portfolio_floor]),
                "portfolio_cap": random.choice([left.portfolio_cap, right.portfolio_cap]),
                "beta_bull_exposure": random.choice([left.beta_bull_exposure, right.beta_bull_exposure]),
                "beta_bear_exposure": random.choice([left.beta_bear_exposure, right.beta_bear_exposure]),
                "reentry_scale": random.choice([left.reentry_scale, right.reentry_scale]),
                "breakout_scale": random.choice([left.breakout_scale, right.breakout_scale]),
                "divergence_scale": random.choice([left.divergence_scale, right.divergence_scale]),
                "brake_scale": random.choice([left.brake_scale, right.brake_scale]),
                "reentry_trigger_threshold": random.choice([left.reentry_trigger_threshold, right.reentry_trigger_threshold]),
                "reentry_hold_bars": random.choice([left.reentry_hold_bars, right.reentry_hold_bars]),
                "exposure_transform": exposure_payload,
            }
        )

    def _mutate_combo_config(self, combo: ComboStructureConfig) -> ComboStructureConfig:
        payload = combo.model_dump()
        if random.random() < 0.5:
            payload["anchor_scale"] = min(1.6, max(0.5, payload["anchor_scale"] + random.uniform(-0.1, 0.1)))
        if random.random() < 0.5:
            payload["soft_floor"] = min(0.8, max(0.0, payload["soft_floor"] + random.uniform(-0.08, 0.08)))
        if random.random() < 0.5:
            payload["brake_floor"] = min(0.8, max(0.0, payload["brake_floor"] + random.uniform(-0.08, 0.08)))
        if random.random() < 0.5:
            payload["soft_power"] = min(2.0, max(0.4, payload["soft_power"] + random.uniform(-0.15, 0.15)))
        if random.random() < 0.5:
            payload["brake_power"] = min(2.0, max(0.4, payload["brake_power"] + random.uniform(-0.15, 0.15)))
        if random.random() < 0.5:
            payload["portfolio_floor"] = min(0.2, max(0.0, payload["portfolio_floor"] + random.uniform(-0.03, 0.03)))
        if random.random() < 0.5:
            payload["portfolio_cap"] = min(1.0, max(0.7, payload["portfolio_cap"] + random.uniform(-0.03, 0.03)))
        if random.random() < 0.5:
            payload["beta_bull_exposure"] = min(0.8, max(0.2, payload["beta_bull_exposure"] + random.uniform(-0.04, 0.04)))
        if random.random() < 0.5:
            payload["beta_bear_exposure"] = min(0.3, max(0.0, payload["beta_bear_exposure"] + random.uniform(-0.03, 0.03)))
        if random.random() < 0.5:
            payload["reentry_scale"] = min(2.0, max(0.2, payload["reentry_scale"] + random.uniform(-0.08, 0.08)))
        if random.random() < 0.5:
            payload["breakout_scale"] = min(2.0, max(0.2, payload["breakout_scale"] + random.uniform(-0.08, 0.08)))
        if random.random() < 0.5:
            payload["divergence_scale"] = min(2.0, max(0.1, payload["divergence_scale"] + random.uniform(-0.08, 0.08)))
        if random.random() < 0.5:
            payload["brake_scale"] = min(2.0, max(0.1, payload["brake_scale"] + random.uniform(-0.08, 0.08)))
        if random.random() < 0.5:
            payload["reentry_trigger_threshold"] = min(0.4, max(0.01, payload["reentry_trigger_threshold"] + random.uniform(-0.03, 0.03)))
        if random.random() < 0.5:
            payload["reentry_hold_bars"] = min(24, max(2, int(payload["reentry_hold_bars"] + random.randint(-2, 2))))

        exposure = payload["exposure_transform"]
        if random.random() < 0.5:
            exposure["rolling_window"] = min(120, max(24, int(exposure["rolling_window"] + random.randint(-8, 8))))
        if random.random() < 0.5:
            exposure["min_periods"] = min(48, max(8, int(exposure["min_periods"] + random.randint(-4, 4))))
        if random.random() < 0.5:
            exposure["center_exposure"] = min(0.8, max(0.2, exposure["center_exposure"] + random.uniform(-0.04, 0.04)))
        if random.random() < 0.5:
            exposure["scale"] = min(0.5, max(0.05, exposure["scale"] + random.uniform(-0.03, 0.03)))
        if random.random() < 0.5:
            exposure["z_clip"] = min(4.0, max(0.8, exposure["z_clip"] + random.uniform(-0.2, 0.2)))
        if random.random() < 0.5:
            exposure["exposure_floor"] = min(0.2, max(0.0, exposure["exposure_floor"] + random.uniform(-0.03, 0.03)))
        if random.random() < 0.5:
            exposure["exposure_cap"] = min(1.0, max(0.7, exposure["exposure_cap"] + random.uniform(-0.03, 0.03)))
        payload["exposure_transform"] = exposure
        return ComboStructureConfig.model_validate(payload)
