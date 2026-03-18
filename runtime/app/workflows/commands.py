from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.contracts import FactorValidationResult, TaskResult
from app.okx_downloader import OKXDownloader
from app.workflows.context import WorkflowContext, build_context


def handle_download_market_data(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    if args.source.lower() != "okx":
        raise ValueError(f"Unsupported market data source: {args.source}")

    output_path = ctx.resolve_path(args.output)
    assert output_path is not None
    result = OKXDownloader().download_candles(
        output_path=output_path,
        inst_id=args.inst_id,
        bar=args.bar,
        start=args.start,
        end=args.end,
        limit=args.limit,
        include_funding=not args.skip_funding,
        taker_fee_rate=args.taker_fee_rate,
        maker_fee_rate=args.maker_fee_rate,
        slippage_bps=args.slippage_bps,
    )
    task_result = TaskResult(
        task_type="download_market_data",
        run_id=run_id,
        status="completed",
        summary=(
            f"Downloaded {result.row_count} OKX candles for `{result.instrument}` "
            f"({result.bar}) to `{output_path}`."
        ),
        artifact_paths=[str(output_path)],
        payload={
            "source": args.source,
            "instrument": result.instrument,
            "bar": result.bar,
            "row_count": result.row_count,
            "start_time": result.start_time,
            "end_time": result.end_time,
            "output_path": str(output_path),
        },
    )
    return ctx.record(
        "download-market-data",
        run_id,
        task_result,
        {
            "source": args.source,
            "inst_id": args.inst_id,
            "bar": args.bar,
            "start": args.start,
            "end": args.end,
            "include_funding": not args.skip_funding,
            "output": str(output_path),
        },
    )


def handle_generate_factor_candidates(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    result = ctx.alpha_adapter.generate_factor_candidates(goal, run_id)
    return ctx.record("generate-factor-candidates", run_id, result, {"research_goal": args.research_goal})


def handle_validate_market_data(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    market_df, dataset_id = ctx.load_market(args)
    result = ctx.pandera_adapter.validate_market_data(market_df, run_id, dataset_id=dataset_id)
    return ctx.record("validate-market-data", run_id, result, {"dataset_id": dataset_id})


def handle_run_backtest(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    proposal = ctx.select_candidate(goal, run_id, args.research_goal, args.candidate_index)
    market_df, dataset_id = ctx.load_market(args)
    return ctx.ensure_backtest(run_id, proposal, market_df, dataset_id, args.workflow_template)


def handle_evaluate_factor(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    proposal = ctx.select_candidate(goal, run_id, args.research_goal, args.candidate_index)
    market_df, dataset_id = ctx.load_market(args)
    prices = market_df["close"].unstack("instrument")
    if prices.shape[1] == 1:
        factor_series = ctx.qlib_adapter.engine.build_factor_series(market_df, proposal)
        result = ctx.factor_validation_adapter.validate_factor_on_market(
            run_id=run_id,
            proposal=proposal,
            factor_series=factor_series,
            market_df=market_df,
            prices=prices,
            dataset_id=dataset_id,
            goal=goal,
        )
        return ctx.record("evaluate-factor", run_id, result, {"factor_id": proposal.factor_id, "dataset_id": dataset_id})

    backtest_result = ctx.ensure_backtest(run_id, proposal, market_df, dataset_id, "configs/qlib/poc_workflow.yaml")
    factor_values_path = Path(backtest_result.payload["factor_values_path"])
    factor_series = pd.read_csv(factor_values_path).set_index(["datetime", "instrument"])["factor"]
    factor_series.index = factor_series.index.set_levels(pd.to_datetime(factor_series.index.levels[0]), level=0)
    result = ctx.alphalens_adapter.evaluate_factor(run_id, proposal, factor_series, prices)
    return ctx.record("evaluate-factor", run_id, result, {"factor_id": proposal.factor_id, "dataset_id": dataset_id})


def handle_evaluate_strategy(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    proposal = ctx.select_candidate(goal, run_id, args.research_goal, args.candidate_index)
    market_df, dataset_id = ctx.load_market(args)
    backtest_result = ctx.ensure_backtest(run_id, proposal, market_df, dataset_id, "configs/qlib/poc_workflow.yaml")
    strategy_returns = ctx.load_returns_series(Path(backtest_result.payload["strategy_returns_path"]), "strategy_returns")
    benchmark_returns = ctx.load_returns_series(Path(backtest_result.payload["benchmark_returns_path"]), "benchmark_returns")
    result = ctx.quantstats_adapter.evaluate_strategy(run_id, proposal, strategy_returns, benchmark_returns)
    return ctx.record("evaluate-strategy", run_id, result, {"factor_id": proposal.factor_id, "dataset_id": dataset_id})


def handle_validate_factor_on_market(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    proposal = ctx.select_candidate(goal, run_id, args.research_goal, args.candidate_index)
    market_df, dataset_id = ctx.load_market(args)
    prices = market_df["close"].unstack("instrument")
    factor_series = ctx.qlib_adapter.engine.build_factor_series(market_df, proposal)
    result = ctx.factor_validation_adapter.validate_factor_on_market(
        run_id, proposal, factor_series, market_df, prices, dataset_id, goal=goal
    )
    return ctx.record("validate-factor-on-market", run_id, result, {"factor_id": proposal.factor_id, "dataset_id": dataset_id})


def handle_stress_test_factor(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    validation_result = handle_validate_factor_on_market(ctx, args, run_id)
    stress_result = ctx.factor_validation_adapter.stress_test_factor(
        run_id, FactorValidationResult.model_validate(validation_result.payload)
    )
    return ctx.record("stress-test-factor", run_id, stress_result, {"factor_id": validation_result.payload["factor_id"]})


def handle_screen_factor_pool(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    market_df, dataset_id = ctx.load_market(args)
    proposals = ctx.ensure_candidates(goal, run_id, args.research_goal)
    factor_map = {proposal.factor_id: ctx.qlib_adapter.engine.build_factor_series(market_df, proposal) for proposal in proposals}
    prices = market_df["close"].unstack("instrument")
    result = ctx.factor_validation_adapter.screen_factor_pool(
        run_id, proposals, factor_map, market_df, prices, dataset_id, goal=goal
    )
    return ctx.record("screen-factor-pool", run_id, result, {"dataset_id": dataset_id, "research_goal": args.research_goal})


def handle_compose_overlay_strategy(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    market_df, dataset_id = ctx.load_market(args)
    proposals = ctx.ensure_candidates(goal, run_id, args.research_goal)
    factor_map = {proposal.factor_id: ctx.qlib_adapter.engine.build_factor_series(market_df, proposal) for proposal in proposals}
    prices = market_df["close"].unstack("instrument")
    screening_result = ctx.factor_validation_adapter.screen_factor_pool(
        run_id, proposals, factor_map, market_df, prices, dataset_id, goal=goal
    )
    selected_factors = screening_result.payload.get("selected_factors", [])
    result = ctx.strategy_composer.compose_overlay_strategy(
        run_id=run_id,
        proposals=proposals,
        selected_factor_ids=selected_factors,
        factor_series_map=factor_map,
        market_df=market_df,
        prices=prices,
        dataset_id=dataset_id,
    )
    return ctx.record("compose-overlay-strategy", run_id, result, {"dataset_id": dataset_id, "research_goal": args.research_goal})


def handle_build_factor_validation_report(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    market_df, dataset_id = ctx.load_market(args)
    task_results: list[TaskResult] = []
    task_results.append(ctx.ensure_market_validation(market_df, run_id, dataset_id))
    proposals = ctx.ensure_candidates(goal, run_id, args.research_goal)
    factor_map = {proposal.factor_id: ctx.qlib_adapter.engine.build_factor_series(market_df, proposal) for proposal in proposals}
    prices = market_df["close"].unstack("instrument")
    screening_result = ctx.record(
        "screen-factor-pool",
        run_id,
        ctx.factor_validation_adapter.screen_factor_pool(
            run_id, proposals, factor_map, market_df, prices, dataset_id, goal=goal
        ),
        {"dataset_id": dataset_id, "research_goal": args.research_goal},
    )
    task_results.append(screening_result)
    focus_factor_id = (screening_result.payload.get("selected_factors") or [proposals[0].factor_id])[0]
    focus_proposal = next(proposal for proposal in proposals if proposal.factor_id == focus_factor_id)
    focus_validation = ctx.record(
        "validate-factor-on-market",
        run_id,
        ctx.factor_validation_adapter.validate_factor_on_market(
            run_id, focus_proposal, factor_map[focus_factor_id], market_df, prices, dataset_id, goal=goal
        ),
        {"factor_id": focus_factor_id, "dataset_id": dataset_id},
    )
    task_results.append(focus_validation)
    stress_result = ctx.record(
        "stress-test-factor",
        run_id,
        ctx.factor_validation_adapter.stress_test_factor(
            run_id, FactorValidationResult.model_validate(focus_validation.payload)
        ),
        {"factor_id": focus_factor_id},
    )
    task_results.append(stress_result)
    composition_result = ctx.record(
        "compose-overlay-strategy",
        run_id,
        ctx.strategy_composer.compose_overlay_strategy(
            run_id=run_id,
            proposals=proposals,
            selected_factor_ids=screening_result.payload.get("selected_factors", []),
            factor_series_map=factor_map,
            market_df=market_df,
            prices=prices,
            dataset_id=dataset_id,
        ),
        {"dataset_id": dataset_id, "research_goal": args.research_goal},
    )
    task_results.append(composition_result)
    result = ctx.report_builder.build_factor_validation_report(run_id, goal.research_goal, task_results)
    return ctx.record("build-factor-validation-report", run_id, result, {"dataset_id": dataset_id, "research_goal": args.research_goal})


def handle_compare_combo_structures(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    market_df, dataset_id = ctx.load_market(args)
    proposals = ctx.strategy_composer.frozen_phase1_module_pool()
    factor_map = ctx.strategy_composer.build_factor_series_map(market_df, proposals)
    prices = market_df["close"].unstack("instrument")
    comparison_result = ctx.strategy_composer.compare_combo_structures(
        run_id=run_id,
        combo_configs=ctx.strategy_composer.phase1_combo_configs(),
        proposals=proposals,
        factor_series_map=factor_map,
        market_df=market_df,
        prices=prices,
        dataset_id=dataset_id,
        goal=goal,
    )
    report_result = ctx.report_builder.build_combo_comparison_report(run_id, goal.research_goal, comparison_result.payload)
    comparison_result.artifact_paths.extend(report_result.artifact_paths)
    return ctx.record("compare-combo-structures", run_id, comparison_result, {"dataset_id": dataset_id, "research_goal": args.research_goal})


def handle_optimize_combo_ga(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    market_df, dataset_id = ctx.load_market(args)
    proposals = ctx.strategy_composer.frozen_phase1_module_pool()
    factor_map = ctx.strategy_composer.build_factor_series_map(market_df, proposals)
    prices = market_df["close"].unstack("instrument")
    combo_config = next(combo for combo in ctx.strategy_composer.phase1_combo_configs() if combo.name == args.combo_name)
    optimization_result = ctx.strategy_composer.optimize_combo_ga(
        run_id=run_id,
        combo_config=combo_config,
        proposals=proposals,
        factor_series_map=factor_map,
        market_df=market_df,
        prices=prices,
        dataset_id=dataset_id,
        goal=goal,
        generations=args.generations,
        population_size=args.population_size,
    )
    report_result = ctx.report_builder.build_combo_optimization_report(run_id, goal.research_goal, optimization_result.payload)
    optimization_result.artifact_paths.extend(report_result.artifact_paths)
    return ctx.record("optimize-combo-ga", run_id, optimization_result, {"dataset_id": dataset_id, "combo_name": args.combo_name})


def handle_build_report(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    goal = ctx.load_goal(args.research_goal)
    task_results: list[TaskResult] = []
    proposals = ctx.ensure_candidates(goal, run_id, args.research_goal)
    generation_result = ctx.cached(run_id, "generate_factor_candidates", {"research_goal": str(ctx.resolve_path(args.research_goal))})
    if generation_result is not None:
        task_results.append(generation_result)
    market_df, dataset_id = ctx.load_market(args)
    task_results.append(ctx.ensure_market_validation(market_df, run_id, dataset_id))
    proposal = proposals[0]
    backtest_result = ctx.ensure_backtest(run_id, proposal, market_df, dataset_id, args.workflow_template)
    task_results.append(backtest_result)
    factor_values_path = Path(backtest_result.payload["factor_values_path"])
    factor_series = pd.read_csv(factor_values_path).set_index(["datetime", "instrument"])["factor"]
    factor_series.index = factor_series.index.set_levels(pd.to_datetime(factor_series.index.levels[0]), level=0)
    prices = market_df["close"].unstack("instrument")
    if prices.shape[1] == 1:
        eval_result = ctx.record(
            "validate-factor-on-market",
            run_id,
            ctx.factor_validation_adapter.validate_factor_on_market(
                run_id, proposal, factor_series, market_df, prices, dataset_id, goal=goal
            ),
            {"factor_id": proposal.factor_id, "dataset_id": dataset_id},
        )
    else:
        eval_result = ctx.record(
            "evaluate-factor",
            run_id,
            ctx.alphalens_adapter.evaluate_factor(run_id, proposal, factor_series, prices),
            {"factor_id": proposal.factor_id, "dataset_id": dataset_id},
        )
    task_results.append(eval_result)
    strategy_returns = ctx.load_returns_series(Path(backtest_result.payload["strategy_returns_path"]), "strategy_returns")
    benchmark_returns = ctx.load_returns_series(Path(backtest_result.payload["benchmark_returns_path"]), "benchmark_returns")
    strategy_eval_result = ctx.record(
        "evaluate-strategy",
        run_id,
        ctx.quantstats_adapter.evaluate_strategy(run_id, proposal, strategy_returns, benchmark_returns),
        {"factor_id": proposal.factor_id, "dataset_id": dataset_id},
    )
    task_results.append(strategy_eval_result)
    report_result = ctx.report_builder.build_report(run_id=run_id, title=goal.research_goal, task_results=task_results)
    ctx.record("build-report", run_id, report_result, {"research_goal": args.research_goal, "dataset_id": dataset_id})
    mlflow_result = ctx.mlflow_adapter.record_task(run_id, report_result)
    ctx.record("record-task", run_id, mlflow_result, {"recorded_task": report_result.task_type})
    return report_result


def handle_compare_runs(ctx: WorkflowContext, args, run_id: str) -> TaskResult:
    result = ctx.report_builder.compare_runs(args.left_run_id, args.right_run_id, run_id=run_id)
    return ctx.record("compare-runs", run_id, result, {"left_run_id": args.left_run_id, "right_run_id": args.right_run_id})


COMMAND_HANDLERS = {
    "download-market-data": handle_download_market_data,
    "generate-factor-candidates": handle_generate_factor_candidates,
    "validate-market-data": handle_validate_market_data,
    "run-backtest": handle_run_backtest,
    "evaluate-factor": handle_evaluate_factor,
    "evaluate-strategy": handle_evaluate_strategy,
    "validate-factor-on-market": handle_validate_factor_on_market,
    "stress-test-factor": handle_stress_test_factor,
    "screen-factor-pool": handle_screen_factor_pool,
    "compose-overlay-strategy": handle_compose_overlay_strategy,
    "build-factor-validation-report": handle_build_factor_validation_report,
    "compare-combo-structures": handle_compare_combo_structures,
    "optimize-combo-ga": handle_optimize_combo_ga,
    "build-report": handle_build_report,
    "compare-runs": handle_compare_runs,
}
