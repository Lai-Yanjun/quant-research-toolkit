from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.artifact_store import ArtifactStore
from app.contracts import CompareRunsResult, SessionReport, TaskResult
from app.run_manifest import RunManifestStore


class ReportBuilder:
    def __init__(self, artifact_store: ArtifactStore, manifest_store: RunManifestStore | None = None) -> None:
        self.artifact_store = artifact_store
        self.manifest_store = manifest_store

    def build_report(self, run_id: str, title: str, task_results: list[TaskResult]) -> TaskResult:
        report_dir = self.artifact_store.report_dir(run_id)
        report_path = report_dir / "report.md"
        highlights, key_metrics, summary = self._summarize_task_results(task_results)
        session_report = SessionReport(
            run_id=run_id,
            title=title,
            summary=summary,
            highlights=highlights,
            key_metrics=key_metrics,
            completed_tasks=[result.task_type for result in task_results],
            artifact_paths=[path for result in task_results for path in result.artifact_paths],
            notes=[
                "This report is assembled from task-level artifacts.",
                "Fallback providers are called out explicitly when they were used.",
            ],
        )
        report_path.write_text(self._render_markdown(session_report, task_results), encoding="utf-8")
        json_path = report_dir / "report.json"
        json_path.write_text(json.dumps(session_report.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="build_report",
            run_id=run_id,
            status="completed",
            summary="Built session report.",
            artifact_paths=[str(report_path), str(json_path)],
            payload=session_report.model_dump(),
        )

    def build_factor_validation_report(self, run_id: str, title: str, task_results: list[TaskResult]) -> TaskResult:
        report_dir = self.artifact_store.report_dir(run_id)
        report_path = report_dir / "factor_validation_report.md"
        payload = self._summarize_factor_validation(task_results)
        report_path.write_text(self._render_factor_validation_markdown(run_id, title, payload, task_results), encoding="utf-8")
        json_path = report_dir / "factor_validation_report.json"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="build_factor_validation_report",
            run_id=run_id,
            status="completed",
            summary="Built factor validation report.",
            artifact_paths=[str(report_path), str(json_path)],
            payload=payload,
        )

    def compare_runs(self, left_run_id: str, right_run_id: str, run_id: str | None = None) -> TaskResult:
        compare_run_id = run_id or f"{left_run_id}_vs_{right_run_id}"
        left = self._load_run_summary(left_run_id)
        right = self._load_run_summary(right_run_id)
        if left is None or right is None:
            return TaskResult(
                task_type="compare_runs",
                run_id=compare_run_id,
                status="failed",
                summary="Missing comparable run summary for at least one side.",
                artifact_paths=[],
                payload={},
            )

        metrics_diff = self._diff_metrics(left.get("key_metrics", {}), right.get("key_metrics", {}))
        payload = CompareRunsResult(
            left_run_id=left_run_id,
            right_run_id=right_run_id,
            metrics_diff=metrics_diff,
            summary=(
                f"Compared `{left_run_id}` and `{right_run_id}` across "
                f"{len(metrics_diff)} shared key metrics."
            ),
        )
        compare_dir = self.artifact_store.report_dir(compare_run_id)
        compare_path = compare_dir / "compare.md"
        compare_json_path = compare_dir / "compare.json"
        compare_path.write_text(self._render_compare_markdown(left_run_id, right_run_id, left, right, metrics_diff), encoding="utf-8")
        compare_json_path.write_text(json.dumps(payload.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="compare_runs",
            run_id=compare_run_id,
            status="completed",
            summary=payload.summary,
            artifact_paths=[str(compare_path), str(compare_json_path)],
            payload=payload.model_dump(),
        )

    def build_combo_comparison_report(self, run_id: str, title: str, payload: dict[str, Any]) -> TaskResult:
        report_dir = self.artifact_store.report_dir(run_id)
        report_path = report_dir / "combo_comparison_report.md"
        report_path.write_text(self._render_combo_comparison_markdown(run_id, title, payload), encoding="utf-8")
        json_path = report_dir / "combo_comparison_report.json"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="compare_combo_structures",
            run_id=run_id,
            status="completed",
            summary="Built combo comparison report.",
            artifact_paths=[str(report_path), str(json_path)],
            payload=payload,
        )

    def build_combo_optimization_report(self, run_id: str, title: str, payload: dict[str, Any]) -> TaskResult:
        report_dir = self.artifact_store.report_dir(run_id)
        report_path = report_dir / "combo_optimization_report.md"
        report_path.write_text(self._render_combo_optimization_markdown(run_id, title, payload), encoding="utf-8")
        json_path = report_dir / "combo_optimization_report.json"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="optimize_combo_ga",
            run_id=run_id,
            status="completed",
            summary="Built combo optimization report.",
            artifact_paths=[str(report_path), str(json_path)],
            payload=payload,
        )

    def _load_run_summary(self, run_id: str) -> dict[str, Any] | None:
        report_path = self.artifact_store.report_dir(run_id) / "report.json"
        if report_path.exists():
            return json.loads(report_path.read_text(encoding="utf-8"))
        if self.manifest_store is None:
            return None
        report_task = self.manifest_store.find_task(run_id, "build_report")
        if report_task is not None:
            return report_task.payload
        return None

    def _diff_metrics(self, left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
        shared_keys = sorted(set(left) & set(right))
        diff: dict[str, Any] = {}
        for key in shared_keys:
            left_value = left[key]
            right_value = right[key]
            delta = None
            try:
                delta = float(right_value) - float(left_value)
            except Exception:
                delta = None
            diff[key] = {"left": left_value, "right": right_value, "delta": delta}
        return diff

    def _render_markdown(self, session_report: SessionReport, task_results: list[TaskResult]) -> str:
        lines = [
            f"# Session Report: {session_report.run_id}",
            "",
            "## Overview",
            f"- Title: {session_report.title}",
            f"- Summary: {session_report.summary}",
            "",
        ]
        if session_report.highlights:
            lines.extend(["## Highlights", *[f"- {item}" for item in session_report.highlights], ""])
        if session_report.key_metrics:
            lines.extend(["## Key Metrics", *[f"- {label}: {value}" for label, value in session_report.key_metrics.items()], ""])
        lines.append("## Tasks")
        for result in task_results:
            lines.extend(
                [
                    f"### `{result.task_type}`",
                    f"- Status: `{result.status}`",
                    f"- Summary: {result.summary}",
                    f"- Artifacts: `{len(result.artifact_paths)}`",
                    "",
                ]
            )
        lines.extend(["## Notes", *[f"- {note}" for note in session_report.notes], ""])
        return "\n".join(lines)

    def _render_factor_validation_markdown(
        self,
        run_id: str,
        title: str,
        payload: dict[str, Any],
        task_results: list[TaskResult],
    ) -> str:
        lines = [
            f"# Factor Validation Report: {run_id}",
            "",
            "## Overview",
            f"- Title: {title}",
            f"- Tasks: `{len(task_results)}`",
            "",
        ]
        if payload.get("highlights"):
            lines.extend(["## Highlights", *[f"- {item}" for item in payload["highlights"]], ""])
        if payload.get("key_metrics"):
            lines.extend(["## Key Metrics", *[f"- {key}: {value}" for key, value in payload["key_metrics"].items()], ""])
        if payload.get("selected_factors"):
            lines.extend(["## Selected Factors", *[f"- `{factor_id}`" for factor_id in payload["selected_factors"]], ""])
        return "\n".join(lines)

    def _render_combo_comparison_markdown(self, run_id: str, title: str, payload: dict[str, Any]) -> str:
        lines = [
            f"# Combo Comparison Report: {run_id}",
            "",
            "## Overview",
            f"- Title: {title}",
            f"- Best Combo: `{payload.get('best_combo_name', 'n/a')}`",
            "",
            "## Compared Combos",
        ]
        for item in payload.get("compared_combos", []):
            lines.extend(
                [
                    f"### `{item.get('combo_name', 'unknown')}`",
                    f"- Summary: {item.get('summary', '')}",
                    f"- CAGR: {item.get('metrics', {}).get('cagr', item.get('metrics', {}).get('annual_return', 0.0))}",
                    f"- Sharpe: {item.get('metrics', {}).get('sharpe', 0.0)}",
                    "",
                ]
            )
        return "\n".join(lines)

    def _render_combo_optimization_markdown(self, run_id: str, title: str, payload: dict[str, Any]) -> str:
        lines = [
            f"# Combo Optimization Report: {run_id}",
            "",
            "## Overview",
            f"- Title: {title}",
            f"- Combo: `{payload.get('combo_name', 'unknown')}`",
            f"- Generations: `{payload.get('generations', 0)}`",
            f"- Population: `{payload.get('population_size', 0)}`",
            f"- Best Fitness: {payload.get('best_fitness', 0.0)}",
            "",
            "## Best Config",
            f"- `{json.dumps(payload.get('best_config', {}), ensure_ascii=False)}`",
            "",
        ]
        return "\n".join(lines)

    def _render_compare_markdown(
        self,
        left_run_id: str,
        right_run_id: str,
        left: dict[str, Any],
        right: dict[str, Any],
        metrics_diff: dict[str, Any],
    ) -> str:
        lines = [
            f"# Run Compare: {left_run_id} vs {right_run_id}",
            "",
            "## Overview",
            f"- Left title: {left.get('title', '')}",
            f"- Right title: {right.get('title', '')}",
            "",
            "## Shared Metrics",
        ]
        for key, item in metrics_diff.items():
            lines.append(
                f"- {key}: left={item['left']}, right={item['right']}, delta={item['delta']}"
            )
        lines.append("")
        return "\n".join(lines)

    def _summarize_task_results(self, task_results: list[TaskResult]) -> tuple[list[str], dict[str, Any], str]:
        result_map = {result.task_type: result for result in task_results}
        highlights: list[str] = []
        key_metrics: dict[str, Any] = {}

        validation = result_map.get("validate_market_data")
        if validation is not None:
            highlights.append(f"Market data validation: {validation.payload.get('status', 'unknown')}.")

        backtest = result_map.get("run_backtest")
        if backtest is not None:
            key_metrics["resolved_provider"] = backtest.payload.get("resolved_provider", "unknown")
            key_metrics["execution_mode"] = backtest.payload.get("execution_mode", "unknown")
            highlights.append(
                f"Backtest used resolved provider `{backtest.payload.get('resolved_provider', 'unknown')}`."
            )
            cost_diagnostics = backtest.payload.get("diagnostics", {}).get("cost_diagnostics", {})
            if cost_diagnostics:
                key_metrics["total_trading_cost"] = cost_diagnostics.get("total_trading_cost", 0.0)
                key_metrics["total_funding_cost"] = cost_diagnostics.get("total_funding_cost", 0.0)
                highlights.append(
                    "Net backtest returns include transaction costs and funding."
                )

        factor_eval = result_map.get("evaluate_factor") or result_map.get("validate_factor_on_market")
        if factor_eval is not None:
            verdict = factor_eval.payload.get("stability_flag") or factor_eval.payload.get("verdict", "unknown")
            key_metrics["factor_verdict"] = verdict
            highlights.append(f"Factor verdict: {verdict}.")

        strategy_eval = result_map.get("evaluate_strategy")
        if strategy_eval is not None:
            metrics = strategy_eval.payload.get("metrics", {})
            key_metrics["strategy_cagr"] = metrics.get("cagr", 0.0)
            key_metrics["strategy_sharpe"] = metrics.get("sharpe", 0.0)
            key_metrics["strategy_max_drawdown"] = metrics.get("max_drawdown", 0.0)
            key_metrics["strategy_provider"] = strategy_eval.payload.get("report_provider", "unknown")
            highlights.append(
                f"Strategy evaluation provider: {strategy_eval.payload.get('report_provider', 'unknown')}."
            )

        summary = f"Executed {len(task_results)} tasks in this run."
        return highlights, key_metrics, summary

    def _summarize_factor_validation(self, task_results: list[TaskResult]) -> dict[str, Any]:
        result_map = {result.task_type: result for result in task_results}
        validation = result_map.get("validate_factor_on_market")
        screening = result_map.get("screen_factor_pool")
        composition = result_map.get("compose_overlay_strategy")
        stress = result_map.get("stress_test_factor")
        payload: dict[str, Any] = {"highlights": [], "key_metrics": {}, "selected_factors": []}
        if validation is not None:
            payload["key_metrics"]["factor_id"] = validation.payload.get("factor_id")
            payload["key_metrics"]["verdict"] = validation.payload.get("verdict")
            payload["key_metrics"]["screening_scope"] = validation.payload.get("screening_scope")
            payload["highlights"].append(f"Primary factor verdict: {validation.payload.get('verdict', 'unknown')}.")
        if screening is not None:
            payload["selected_factors"] = screening.payload.get("selected_factors", [])
            payload["key_metrics"]["whitelist_count"] = len(screening.payload.get("whitelist", []))
            payload["key_metrics"]["selected_count"] = len(screening.payload.get("selected_factors", []))
            payload["highlights"].append(screening.summary)
        if stress is not None:
            payload["highlights"].append(stress.summary)
        if composition is not None:
            payload["key_metrics"]["combo_cagr"] = composition.payload.get("metrics", {}).get("cagr")
            payload["key_metrics"]["combo_max_drawdown"] = composition.payload.get("metrics", {}).get("max_drawdown")
            payload["highlights"].append(composition.summary)
        return payload
