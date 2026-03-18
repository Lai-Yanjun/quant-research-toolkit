from __future__ import annotations

import argparse
from datetime import UTC, datetime

from app.settings import Settings
from app.workflows import COMMAND_HANDLERS, build_context


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quant research toolkit CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-factor-candidates")
    gen.add_argument("--research-goal", required=True)
    gen.add_argument("--run-id")

    download = sub.add_parser("download-market-data")
    download.add_argument("--source", default="okx")
    download.add_argument("--inst-id", default="BTC-USDT-SWAP")
    download.add_argument("--bar", default="1H")
    download.add_argument("--start")
    download.add_argument("--end")
    download.add_argument("--limit", type=int, default=100)
    download.add_argument("--skip-funding", action="store_true")
    download.add_argument("--taker-fee-rate", type=float, default=0.0005)
    download.add_argument("--maker-fee-rate", type=float, default=0.0002)
    download.add_argument("--slippage-bps", type=float, default=1.0)
    download.add_argument("--output", default="data/okx_btc_usdt_swap_1h.csv")
    download.add_argument("--run-id")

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
    compare.add_argument("--run-id")
    compare.add_argument("--left-run-id", required=True)
    compare.add_argument("--right-run-id", required=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    settings = Settings.from_env()
    ctx = build_context(settings)
    run_id = getattr(args, "run_id", None) or datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    handler = COMMAND_HANDLERS[args.command]
    result = handler(ctx, args, run_id)
    _print_result(result)


def _print_result(result) -> None:
    print(f"task_type={result.task_type}")
    print(f"run_id={result.run_id}")
    print(f"status={result.status}")
    print(f"summary={result.summary}")
    if result.artifact_paths:
        print(f"artifacts={';'.join(result.artifact_paths)}")


if __name__ == "__main__":
    main()
