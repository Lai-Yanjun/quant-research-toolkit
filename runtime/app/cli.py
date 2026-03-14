from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from app.artifact_store import ArtifactStore
from app.contracts import FactorProposal, FactorValidationResult, ResearchGoal, TaskResult
from app.data_loader import MarketDataLoader
from app.settings import Settings
from app.tools.alpha_agent_adapter import AlphaAgentAdapter
from app.tools.alphalens_adapter import AlphalensAdapter
from app.tools.factor_validation_adapter import FactorValidationAdapter
from app.tools.mlflow_adapter import MLflowAdapter
from app.tools.pandera_adapter import PanderaAdapter
from app.tools.quantstats_adapter import QuantStatsAdapter
from app.tools.qlib_adapter import QlibAdapter
from app.tools.report_builder import ReportBuilder
from app.tools.strategy_composer import StrategyComposer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quant research toolkit CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-factor-candidates")
    gen.add_argument("--research-goal", required=True)
    gen.add_argument("--run-id")

    val = sub.add_parser("validate-market-data")
    val.add_argument("--run-id")
    val.add_argument("--dataset", default="sample")
    val.add_argument("--market-data")
    val.add_argument("--instrument")

    backtest = sub.add_parser("run-backtest")
    backtest.add_argument("--research-goal", required=True)
    backtest.add_argument("--workflow-template", default="configs/qlib/poc_workflow.yaml")
    backtest.add_argument("--run-id")
    backtest.add_argument("--candidate-index", type=int, default=0)
    backtest.add_argument("--dataset", default="sample")
    backtest.add_argument("--market-data")
    backtest.add_argument("--instrument")

    evaluate = sub.add_parser("evaluate-factor")
    evaluate.add_argument("--research-goal", required=True)
    evaluate.add_argument("--run-id")
    evaluate.add_argument("--candidate-index", type=int, default=0)
    evaluate.add_argument("--dataset", default="sample")
    evaluate.add_argument("--market-data")
    evaluate.add_argument("--instrument")

    evaluate_strategy = sub.add_parser("evaluate-strategy")
    evaluate_strategy.add_argument("--research-goal", required=True)
    evaluate_strategy.add_argument("--run-id")
    evaluate_strategy.add_argument("--candidate-index", type=int, default=0)
    evaluate_strategy.add_argument("--dataset", default="sample")
    evaluate_strategy.add_argument("--market-data")
    evaluate_strategy.add_argument("--instrument")

    validate_factor = sub.add_parser("validate-factor-on-market")
    validate_factor.add_argument("--research-goal", required=True)
    validate_factor.add_argument("--run-id")
    validate_factor.add_argument("--candidate-index", type=int, default=0)
    validate_factor.add_argument("--dataset", default="sample")
    validate_factor.add_argument("--market-data")
    validate_factor.add_argument("--instrument")

    stress_factor = sub.add_parser("stress-test-factor")
    stress_factor.add_argument("--research-goal", required=True)
    stress_factor.add_argument("--run-id")
    stress_factor.add_argument("--candidate-index", type=int, default=0)
    stress_factor.add_argument("--dataset", default="sample")
    stress_factor.add_argument("--market-data")
    stress_factor.add_argument("--instrument")

    screen_pool = sub.add_parser("screen-factor-pool")
    screen_pool.add_argument("--research-goal", required=True)
    screen_pool.add_argument("--run-id")
    screen_pool.add_argument("--dataset", default="sample")
    screen_pool.add_argument("--market-data")
    screen_pool.add_argument("--instrument")

    compose_strategy = sub.add_parser("compose-overlay-strategy")
    compose_strategy.add_argument("--research-goal", required=True)
    compose_strategy.add_argument("--run-id")
    compose_strategy.add_argument("--dataset", default="sample")
    compose_strategy.add_argument("--market-data")
    compose_strategy.add_argument("--instrument")

    compare_combos = sub.add_parser("compare-combo-structures")
    compare_combos.add_argument("--research-goal", required=True)
    compare_combos.add_argument("--run-id")
    compare_combos.add_argument("--dataset", default="sample")
    compare_combos.add_argument("--market-data")
    compare_combos.add_argument("--instrument")

    optimize_combo = sub.add_parser("optimize-combo-ga")
    optimize_combo.add_argument("--research-goal", required=True)
    optimize_combo.add_argument("--combo-name", required=True)
    optimize_combo.add_argument("--run-id")
    optimize_combo.add_argument("--dataset", default="sample")
    optimize_combo.add_argument("--market-data")
    optimize_combo.add_argument("--instrument")
    optimize_combo.add_argument("--generations", type=int, default=12)
    optimize_combo.add_argument("--population-size", type=int, default=20)

    validation_report = sub.add_parser("build-factor-validation-report")
    validation_report.add_argument("--research-goal", required=True)
    validation_report.add_argument("--run-id")
    validation_report.add_argument("--dataset", default="sample")
    validation_report.add_argument("--market-data")
    validation_report.add_argument("--instrument")

    report = sub.add_parser("build-report")
    report.add_argument("--research-goal", required=True)
    report.add_argument("--workflow-template", default="configs/qlib/poc_workflow.yaml")
    report.add_argument("--run-id")
    report.add_argument("--dataset", default="sample")
    report.add_argument("--market-data")
    report.add_argument("--instrument")

    compare = sub.add_parser("compare-runs")
    compare.add_argument("--left-run-id", required=True)
    compare.add_argument("--right-run-id", required=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    settings = Settings.from_env()
    artifact_store = ArtifactStore(settings.experiments_dir)
    artifact_store.ensure_layout()

    alpha_adapter = AlphaAgentAdapter(settings, artifact_store)
    pandera_adapter = PanderaAdapter(artifact_store)
    qlib_adapter = QlibAdapter(artifact_store)
    alphalens_adapter = AlphalensAdapter(artifact_store)
    quantstats_adapter = QuantStatsAdapter(artifact_store)
    mlflow_adapter = MLflowAdapter(artifact_store, settings.mlflow_tracking_uri)
    factor_validation_adapter = FactorValidationAdapter(artifact_store)
    report_builder = ReportBuilder(artifact_store)
    strategy_composer = StrategyComposer(artifact_store)
    market_loader = MarketDataLoader()

    command = args.command
    run_id = getattr(args, "run_id", None) or datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

    if command == "generate-factor-candidates":
        goal = _load_goal(settings, args.research_goal)
        result = alpha_adapter.generate_factor_candidates(goal, run_id)
        _print_result(result)
        return

    if command == "validate-market-data":
        market_df, dataset_id = _load_market(settings, market_loader, args)
        result = pandera_adapter.validate_market_data(market_df, run_id, dataset_id=dataset_id)
        _print_result(result)
        return

    if command == "run-backtest":
        goal = _load_goal(settings, args.research_goal)
        proposal = _select_candidate(alpha_adapter, goal, run_id, args.candidate_index)
        market_df, _ = _load_market(settings, market_loader, args)
        result = qlib_adapter.run_backtest(
            run_id=run_id,
            proposal=proposal,
            market_df=market_df,
            workflow_template_path=_resolve_path(settings, args.workflow_template),
            provider_uri=settings.qlib_provider_uri,
            qlib_ready=pandera_adapter.qlib_runtime_available(settings.qlib_provider_uri),
            working_directory=settings.workspace_dir,
        )
        _print_result(result)
        return

    if command == "evaluate-factor":
        goal = _load_goal(settings, args.research_goal)
        proposal = _select_candidate(alpha_adapter, goal, run_id, args.candidate_index)
        market_df, dataset_id = _load_market(settings, market_loader, args)
        prices = market_df["close"].unstack("instrument")
        if prices.shape[1] == 1:
            factor_series = qlib_adapter.engine.build_factor_series(market_df, proposal)
            result = factor_validation_adapter.validate_factor_on_market(
                run_id=run_id,
                proposal=proposal,
                factor_series=factor_series,
                prices=prices,
                dataset_id=dataset_id,
                goal=goal,
            )
            _print_result(result)
            return
        backtest_result = qlib_adapter.run_backtest(
            run_id=run_id,
            proposal=proposal,
            market_df=market_df,
            workflow_template_path=_resolve_path(settings, "configs/qlib/poc_workflow.yaml"),
            provider_uri=settings.qlib_provider_uri,
            qlib_ready=pandera_adapter.qlib_runtime_available(settings.qlib_provider_uri),
            working_directory=settings.workspace_dir,
        )
        factor_values_path = Path(backtest_result.payload["factor_values_path"])
        factor_series = pd.read_csv(factor_values_path).set_index(["datetime", "instrument"])["factor"]
        factor_series.index = factor_series.index.set_levels(
            pd.to_datetime(factor_series.index.levels[0]), level=0
        )
        result = alphalens_adapter.evaluate_factor(run_id, proposal, factor_series, prices)
        _print_result(result)
        return

    if command == "evaluate-strategy":
        goal = _load_goal(settings, args.research_goal)
        proposal = _select_candidate(alpha_adapter, goal, run_id, args.candidate_index)
        market_df, _ = _load_market(settings, market_loader, args)
        backtest_result = qlib_adapter.run_backtest(
            run_id=run_id,
            proposal=proposal,
            market_df=market_df,
            workflow_template_path=_resolve_path(settings, "configs/qlib/poc_workflow.yaml"),
            provider_uri=settings.qlib_provider_uri,
            qlib_ready=pandera_adapter.qlib_runtime_available(settings.qlib_provider_uri),
            working_directory=settings.workspace_dir,
        )
        strategy_returns = _load_returns_series(Path(backtest_result.payload["strategy_returns_path"]), "strategy_returns")
        benchmark_returns = _load_returns_series(
            Path(backtest_result.payload["benchmark_returns_path"]), "benchmark_returns"
        )
        result = quantstats_adapter.evaluate_strategy(run_id, proposal, strategy_returns, benchmark_returns)
        _print_result(result)
        return

    if command == "validate-factor-on-market":
        goal = _load_goal(settings, args.research_goal)
        proposal = _select_candidate(alpha_adapter, goal, run_id, args.candidate_index)
        market_df, dataset_id = _load_market(settings, market_loader, args)
        prices = market_df["close"].unstack("instrument")
        factor_series = qlib_adapter.engine.build_factor_series(market_df, proposal)
        result = factor_validation_adapter.validate_factor_on_market(
            run_id, proposal, factor_series, prices, dataset_id, goal=goal
        )
        _print_result(result)
        return

    if command == "stress-test-factor":
        goal = _load_goal(settings, args.research_goal)
        proposal = _select_candidate(alpha_adapter, goal, run_id, args.candidate_index)
        market_df, dataset_id = _load_market(settings, market_loader, args)
        prices = market_df["close"].unstack("instrument")
        factor_series = qlib_adapter.engine.build_factor_series(market_df, proposal)
        validation_result = factor_validation_adapter.validate_factor_on_market(
            run_id, proposal, factor_series, prices, dataset_id, goal=goal
        )
        stress_result = factor_validation_adapter.stress_test_factor(
            run_id, FactorValidationResult.model_validate(validation_result.payload)
        )
        _print_result(stress_result)
        return

    if command == "screen-factor-pool":
        goal = _load_goal(settings, args.research_goal)
        market_df, dataset_id = _load_market(settings, market_loader, args)
        proposals = _load_all_candidates(alpha_adapter, goal, run_id)
        factor_map = {proposal.factor_id: qlib_adapter.engine.build_factor_series(market_df, proposal) for proposal in proposals}
        prices = market_df["close"].unstack("instrument")
        result = factor_validation_adapter.screen_factor_pool(run_id, proposals, factor_map, prices, dataset_id, goal=goal)
        _print_result(result)
        return

    if command == "compose-overlay-strategy":
        goal = _load_goal(settings, args.research_goal)
        market_df, dataset_id = _load_market(settings, market_loader, args)
        proposals = _load_all_candidates(alpha_adapter, goal, run_id)
        factor_map = {proposal.factor_id: qlib_adapter.engine.build_factor_series(market_df, proposal) for proposal in proposals}
        prices = market_df["close"].unstack("instrument")
        screening_result = factor_validation_adapter.screen_factor_pool(
            run_id, proposals, factor_map, prices, dataset_id, goal=goal
        )
        selected_factors = screening_result.payload.get("selected_factors", [])
        result = strategy_composer.compose_overlay_strategy(
            run_id=run_id,
            proposals=proposals,
            selected_factor_ids=selected_factors,
            factor_series_map=factor_map,
            prices=prices,
            dataset_id=dataset_id,
        )
        _print_result(result)
        return

    if command == "build-factor-validation-report":
        goal = _load_goal(settings, args.research_goal)
        task_results: list[TaskResult] = []
        market_df, dataset_id = _load_market(settings, market_loader, args)
        val_result = pandera_adapter.validate_market_data(market_df, run_id, dataset_id=dataset_id)
        task_results.append(val_result)
        proposals = _load_all_candidates(alpha_adapter, goal, run_id)
        factor_map = {proposal.factor_id: qlib_adapter.engine.build_factor_series(market_df, proposal) for proposal in proposals}
        prices = market_df["close"].unstack("instrument")
        screening_result = factor_validation_adapter.screen_factor_pool(
            run_id, proposals, factor_map, prices, dataset_id, goal=goal
        )
        task_results.append(screening_result)
        focus_factor_id = (screening_result.payload.get("selected_factors") or [proposals[0].factor_id])[0]
        focus_proposal = next(proposal for proposal in proposals if proposal.factor_id == focus_factor_id)
        focus_validation = factor_validation_adapter.validate_factor_on_market(
            run_id, focus_proposal, factor_map[focus_factor_id], prices, dataset_id, goal=goal
        )
        task_results.append(focus_validation)
        stress_result = factor_validation_adapter.stress_test_factor(
            run_id, FactorValidationResult.model_validate(focus_validation.payload)
        )
        task_results.append(stress_result)
        composition_result = strategy_composer.compose_overlay_strategy(
            run_id=run_id,
            proposals=proposals,
            selected_factor_ids=screening_result.payload.get("selected_factors", []),
            factor_series_map=factor_map,
            prices=prices,
            dataset_id=dataset_id,
        )
        task_results.append(composition_result)
        report_result = report_builder.build_factor_validation_report(run_id, goal.research_goal, task_results)
        _print_result(report_result)
        return

    if command == "compare-combo-structures":
        goal = _load_goal(settings, args.research_goal)
        market_df, dataset_id = _load_market(settings, market_loader, args)
        proposals = strategy_composer.frozen_phase1_module_pool()
        factor_map = strategy_composer.build_factor_series_map(market_df, proposals)
        prices = market_df["close"].unstack("instrument")
        comparison_result = strategy_composer.compare_combo_structures(
            run_id=run_id,
            combo_configs=strategy_composer.phase1_combo_configs(),
            proposals=proposals,
            factor_series_map=factor_map,
            prices=prices,
            dataset_id=dataset_id,
            goal=goal,
        )
        report_result = report_builder.build_combo_comparison_report(run_id, goal.research_goal, comparison_result.payload)
        comparison_result.artifact_paths.extend(report_result.artifact_paths)
        _print_result(comparison_result)
        return

    if command == "optimize-combo-ga":
        goal = _load_goal(settings, args.research_goal)
        market_df, dataset_id = _load_market(settings, market_loader, args)
        proposals = strategy_composer.frozen_phase1_module_pool()
        factor_map = strategy_composer.build_factor_series_map(market_df, proposals)
        prices = market_df["close"].unstack("instrument")
        combo_config = next(
            combo for combo in strategy_composer.phase1_combo_configs() if combo.name == args.combo_name
        )
        optimization_result = strategy_composer.optimize_combo_ga(
            run_id=run_id,
            combo_config=combo_config,
            proposals=proposals,
            factor_series_map=factor_map,
            prices=prices,
            dataset_id=dataset_id,
            goal=goal,
            generations=args.generations,
            population_size=args.population_size,
        )
        report_result = report_builder.build_combo_optimization_report(run_id, goal.research_goal, optimization_result.payload)
        optimization_result.artifact_paths.extend(report_result.artifact_paths)
        _print_result(optimization_result)
        return

    if command == "build-report":
        goal = _load_goal(settings, args.research_goal)
        task_results: list[TaskResult] = []
        gen_result = alpha_adapter.generate_factor_candidates(goal, run_id)
        task_results.append(gen_result)
        market_df, dataset_id = _load_market(settings, market_loader, args)
        val_result = pandera_adapter.validate_market_data(market_df, run_id, dataset_id=dataset_id)
        task_results.append(val_result)
        proposal = _select_candidate(alpha_adapter, goal, run_id, 0)
        backtest_result = qlib_adapter.run_backtest(
            run_id=run_id,
            proposal=proposal,
            market_df=market_df,
            workflow_template_path=_resolve_path(settings, args.workflow_template),
            provider_uri=settings.qlib_provider_uri,
            qlib_ready=pandera_adapter.qlib_runtime_available(settings.qlib_provider_uri),
            working_directory=settings.workspace_dir,
        )
        task_results.append(backtest_result)
        factor_values_path = Path(backtest_result.payload["factor_values_path"])
        factor_series = pd.read_csv(factor_values_path).set_index(["datetime", "instrument"])["factor"]
        factor_series.index = factor_series.index.set_levels(
            pd.to_datetime(factor_series.index.levels[0]), level=0
        )
        prices = market_df["close"].unstack("instrument")
        if prices.shape[1] == 1:
            eval_result = factor_validation_adapter.validate_factor_on_market(
                run_id, proposal, factor_series, prices, dataset_id, goal=goal
            )
        else:
            eval_result = alphalens_adapter.evaluate_factor(run_id, proposal, factor_series, prices)
        task_results.append(eval_result)
        strategy_returns = _load_returns_series(Path(backtest_result.payload["strategy_returns_path"]), "strategy_returns")
        benchmark_returns = _load_returns_series(
            Path(backtest_result.payload["benchmark_returns_path"]), "benchmark_returns"
        )
        strategy_eval_result = quantstats_adapter.evaluate_strategy(
            run_id, proposal, strategy_returns, benchmark_returns
        )
        task_results.append(strategy_eval_result)
        report_result = report_builder.build_report(
            run_id=run_id,
            title=goal.research_goal,
            task_results=task_results,
        )
        task_results.append(report_result)
        mlflow_result = mlflow_adapter.record_task(run_id, report_result)
        task_results.append(mlflow_result)
        _print_result(report_result)
        return

    if command == "compare-runs":
        result = report_builder.compare_runs(args.left_run_id, args.right_run_id)
        _print_result(result)
        return


def _load_goal(settings: Settings, path_str: str) -> ResearchGoal:
    path = _resolve_path(settings, path_str)
    return ResearchGoal.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _resolve_path(settings: Settings, path_str: str) -> Path:
    path = Path(path_str)
    if path.exists():
        return path
    return settings.workspace_dir / path_str


def _load_market(
    settings: Settings,
    loader: MarketDataLoader,
    args: argparse.Namespace,
):
    market_data = getattr(args, "market_data", None)
    market_path = _resolve_path(settings, market_data) if market_data else None
    return loader.load(
        dataset=getattr(args, "dataset", "sample"),
        market_data_path=market_path,
        instrument=getattr(args, "instrument", None),
    )


def _select_candidate(
    alpha_adapter: AlphaAgentAdapter, goal: ResearchGoal, run_id: str, candidate_index: int
) -> FactorProposal:
    proposals = [item.model_dump() for item in _load_all_candidates(alpha_adapter, goal, run_id)]
    normalized_index = max(0, min(candidate_index, len(proposals) - 1))
    return FactorProposal.model_validate(proposals[normalized_index])


def _load_all_candidates(alpha_adapter: AlphaAgentAdapter, goal: ResearchGoal, run_id: str) -> list[FactorProposal]:
    generation = alpha_adapter.generate_factor_candidates(goal, run_id)
    proposals_path = Path(generation.artifact_paths[0])
    proposals = json.loads(proposals_path.read_text(encoding="utf-8"))["items"]
    return [FactorProposal.model_validate(item) for item in proposals]


def _print_result(result: TaskResult) -> None:
    print(f"task_type={result.task_type}")
    print(f"run_id={result.run_id}")
    print(f"status={result.status}")
    print(f"summary={result.summary}")
    if result.artifact_paths:
        print(f"artifacts={';'.join(result.artifact_paths)}")


def _load_returns_series(path: Path, column_name: str):
    frame = pd.read_csv(path)
    if "Unnamed: 0" in frame.columns:
        frame = frame.rename(columns={"Unnamed: 0": "datetime"})
    return pd.Series(
        frame[column_name].to_numpy(),
        index=pd.to_datetime(frame["datetime"]),
        name=column_name,
    )


if __name__ == "__main__":
    main()
