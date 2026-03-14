from __future__ import annotations

import json
from typing import Any

from app.artifact_store import ArtifactStore
from app.contracts import SessionReport, TaskResult


class ReportBuilder:
    def __init__(self, artifact_store: ArtifactStore) -> None:
        self.artifact_store = artifact_store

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
                "本报告服务于 Cursor Agent 调度场景。",
                "每个任务都可以被单独调用，而不是必须走固定 pipeline。",
            ],
        )
        report_path.write_text(self._render_markdown(session_report, task_results), encoding="utf-8")
        json_path = report_dir / "report.json"
        json_path.write_text(json.dumps(session_report.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="build_report",
            run_id=run_id,
            status="completed",
            summary="已生成会话式报告",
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
            summary="已生成因子验证报告",
            artifact_paths=[str(report_path), str(json_path)],
            payload=payload,
        )

    def compare_runs(self, left_run_id: str, right_run_id: str) -> TaskResult:
        left_report = self.artifact_store.report_dir(left_run_id) / "report.json"
        right_report = self.artifact_store.report_dir(right_run_id) / "report.json"
        if not left_report.exists() or not right_report.exists():
            return TaskResult(
                task_type="compare_runs",
                run_id=f"{left_run_id}_vs_{right_run_id}",
                status="failed",
                summary="缺少可比较的报告 JSON",
                artifact_paths=[],
                payload={},
            )

        left = json.loads(left_report.read_text(encoding="utf-8"))
        right = json.loads(right_report.read_text(encoding="utf-8"))
        compare_dir = self.artifact_store.report_dir(f"{left_run_id}_vs_{right_run_id}")
        compare_path = compare_dir / "compare.md"
        compare_path.write_text(
            "\n".join(
                [
                    f"# Run 对比：{left_run_id} vs {right_run_id}",
                    "",
                    f"- 左侧任务数：`{len(left.get('completed_tasks', []))}`",
                    f"- 右侧任务数：`{len(right.get('completed_tasks', []))}`",
                    f"- 左侧标题：{left.get('title', '')}",
                    f"- 右侧标题：{right.get('title', '')}",
                ]
            ),
            encoding="utf-8",
        )
        return TaskResult(
            task_type="compare_runs",
            run_id=f"{left_run_id}_vs_{right_run_id}",
            status="completed",
            summary="已生成 run 对比报告",
            artifact_paths=[str(compare_path)],
            payload={"left_run_id": left_run_id, "right_run_id": right_run_id},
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
            summary="已生成组合结构对比报告",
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
            summary="已生成组合遗传优化报告",
            artifact_paths=[str(report_path), str(json_path)],
            payload=payload,
        )

    def _render_markdown(self, session_report: SessionReport, task_results: list[TaskResult]) -> str:
        lines = [
            f"# 会话报告：{session_report.run_id}",
            "",
            "## 概览",
            f"- 标题：{session_report.title}",
            f"- 摘要：{session_report.summary}",
            "",
        ]
        if session_report.highlights:
            lines.extend(["## 核心结论", *[f"- {item}" for item in session_report.highlights], ""])

        if session_report.key_metrics:
            lines.extend(["## 关键指标"])
            for label, value in session_report.key_metrics.items():
                lines.append(f"- {label}：{value}")
            lines.append("")

        lines.append("## 任务摘要")
        for result in task_results:
            lines.extend(
                [
                    f"### `{result.task_type}`",
                    f"- 状态：`{result.status}`",
                    f"- 摘要：{result.summary}",
                    f"- Artifact 数量：`{len(result.artifact_paths)}`",
                    "",
                ]
            )
        lines.extend(["## 说明", *[f"- {note}" for note in session_report.notes], ""])
        return "\n".join(lines)

    def _summarize_task_results(self, task_results: list[TaskResult]) -> tuple[list[str], dict[str, Any], str]:
        result_map = {result.task_type: result for result in task_results}
        highlights: list[str] = []
        key_metrics: dict[str, Any] = {}

        validation = result_map.get("validate_market_data")
        if validation is not None:
            status = validation.payload.get("status", "unknown")
            if status == "passed":
                highlights.append("数据校验通过，可以继续做回测与评估。")
            else:
                hint = validation.payload.get("repair_hint") or "需要先修复数据问题。"
                highlights.append(f"数据校验未通过，{hint}")

        factor_eval = result_map.get("evaluate_factor") or result_map.get("validate_factor_on_market")
        if factor_eval is not None:
            payload = factor_eval.payload
            if factor_eval.task_type == "evaluate_factor":
                stability = payload.get("stability_flag", "unknown")
                ic_mean = self._format_pct(payload.get("ic_mean"))
                ic_ir = self._format_number(payload.get("ic_ir"))
                turnover = self._format_pct(payload.get("turnover"))
                key_metrics["因子 IC Mean"] = ic_mean
                key_metrics["因子 IC IR"] = ic_ir
                key_metrics["因子 Turnover"] = turnover

                reason = self._reject_reason_text(payload.get("reject_reason"))
                if stability == "pass":
                    highlights.append(f"因子评估通过，IC Mean {ic_mean}、IC IR {ic_ir}，稳定性达标。")
                elif stability == "weak_pass":
                    highlights.append(f"因子评估为 weak pass，IC Mean {ic_mean}、IC IR {ic_ir}，可继续观察。")
                else:
                    highlights.append(f"因子评估未通过，主要问题：{reason}。")
            else:
                screening_scope = payload.get("screening_scope", "full_sample")
                regime_ic = payload.get("ic_by_horizon", {}).get("5")
                full_ic = payload.get("full_sample_ic_by_horizon", {}).get("5", regime_ic)
                regime_icir = payload.get("icir_by_horizon", {}).get("5")
                full_icir = payload.get("full_sample_icir_by_horizon", {}).get("5", regime_icir)
                verdict = payload.get("verdict", "unknown")
                key_metrics["筛选口径"] = screening_scope
                key_metrics["5D 筛选IC"] = self._format_number(regime_ic)
                key_metrics["5D 筛选ICIR"] = self._format_number(regime_icir)
                key_metrics["5D 全样本IC"] = self._format_number(full_ic)
                key_metrics["5D 全样本ICIR"] = self._format_number(full_icir)
                if payload.get("regime_sample_ratio") is not None:
                    key_metrics["Regime样本占比"] = self._format_pct(payload.get("regime_sample_ratio"))

                if verdict == "pass":
                    highlights.append(f"单资产因子验证通过，筛选口径为 `{screening_scope}`。")
                elif verdict == "weak_pass":
                    highlights.append(f"单资产因子验证为 weak pass，筛选口径为 `{screening_scope}`。")
                else:
                    reasons = payload.get("reject_reasons", [])
                    reason_text = "、".join(reasons) if reasons else "未达到筛选阈值"
                    highlights.append(f"单资产因子验证未通过，主要问题：{reason_text}。")

        strategy_eval = result_map.get("evaluate_strategy")
        if strategy_eval is not None:
            payload = strategy_eval.payload
            metrics = payload.get("metrics", {})
            benchmark_metrics = payload.get("benchmark_metrics", {})
            cagr = self._safe_float(metrics.get("cagr"))
            sharpe = self._safe_float(metrics.get("sharpe"))
            max_drawdown = self._safe_float(metrics.get("max_drawdown"))
            benchmark_cagr = self._safe_float(benchmark_metrics.get("cagr"))
            benchmark_drawdown = self._safe_float(benchmark_metrics.get("max_drawdown"))

            key_metrics["策略 CAGR"] = self._format_pct(cagr)
            key_metrics["策略 Sharpe"] = self._format_number(sharpe)
            key_metrics["策略 Max Drawdown"] = self._format_pct(max_drawdown)

            cagr_diff = cagr - benchmark_cagr
            drawdown_diff = abs(benchmark_drawdown) - abs(max_drawdown)
            cagr_text = "高于" if cagr_diff >= 0 else "低于"
            drawdown_text = "更优" if drawdown_diff >= 0 else "更弱"
            highlights.append(
                "策略评估显示 "
                f"CAGR {self._format_pct(cagr)}、Sharpe {self._format_number(sharpe)}、"
                f"MaxDD {self._format_pct(max_drawdown)}；"
                f"年化收益{cagr_text}基准 {self._format_pct(abs(cagr_diff))}，"
                f"回撤控制{drawdown_text}基准 {self._format_pct(abs(drawdown_diff))}。"
            )

        backtest = result_map.get("run_backtest")
        execution_mode = backtest.payload.get("execution_mode") if backtest is not None else None
        if execution_mode is not None:
            highlights.append(f"回测执行模式：`{execution_mode}`。")

        summary = self._build_summary(
            len(task_results),
            factor_eval=factor_eval,
            strategy_eval=strategy_eval,
        )
        return highlights, key_metrics, summary

    def _build_summary(
        self,
        task_count: int,
        factor_eval: TaskResult | None,
        strategy_eval: TaskResult | None,
    ) -> str:
        parts = [f"本次会话共执行 {task_count} 个任务。"]
        if factor_eval is not None:
            verdict = factor_eval.payload.get("stability_flag") or factor_eval.payload.get("verdict", "unknown")
            parts.append(f"因子结论：{verdict}。")
        if strategy_eval is not None:
            metrics = strategy_eval.payload.get("metrics", {})
            parts.append(
                "策略关键表现："
                f"CAGR {self._format_pct(metrics.get('cagr'))}，"
                f"Sharpe {self._format_number(metrics.get('sharpe'))}，"
                f"MaxDD {self._format_pct(metrics.get('max_drawdown'))}。"
            )
        return " ".join(parts)

    def _summarize_factor_validation(self, task_results: list[TaskResult]) -> dict[str, Any]:
        result_map = {result.task_type: result for result in task_results}
        validation = result_map.get("validate_factor_on_market")
        screening = result_map.get("screen_factor_pool")
        composition = result_map.get("compose_overlay_strategy")
        stress = result_map.get("stress_test_factor")

        payload: dict[str, Any] = {
            "highlights": [],
            "key_metrics": {},
            "selected_factors": [],
        }
        if validation is not None:
            verdict = validation.payload.get("verdict", "unknown")
            ic_by_horizon = validation.payload.get("ic_by_horizon", {})
            icir_by_horizon = validation.payload.get("icir_by_horizon", {})
            full_ic_by_horizon = validation.payload.get("full_sample_ic_by_horizon", {})
            full_icir_by_horizon = validation.payload.get("full_sample_icir_by_horizon", {})
            screening_scope = validation.payload.get("screening_scope", "full_sample")
            payload["key_metrics"]["主验证因子"] = validation.payload.get("factor_id")
            payload["key_metrics"]["筛选口径"] = screening_scope
            payload["key_metrics"]["5D Regime IC"] = self._format_number(ic_by_horizon.get("5"))
            payload["key_metrics"]["5D Regime ICIR"] = self._format_number(icir_by_horizon.get("5"))
            payload["key_metrics"]["5D Full-sample IC"] = self._format_number(full_ic_by_horizon.get("5"))
            payload["key_metrics"]["5D Full-sample ICIR"] = self._format_number(full_icir_by_horizon.get("5"))
            payload["key_metrics"]["Regime样本占比"] = self._format_pct(validation.payload.get("regime_sample_ratio"))
            payload["highlights"].append(f"主验证因子结论：`{verdict}`。")

        if screening is not None:
            payload["selected_factors"] = screening.payload.get("selected_factors", [])
            payload["key_metrics"]["白名单数量"] = len(screening.payload.get("whitelist", []))
            payload["key_metrics"]["推荐组合数量"] = len(screening.payload.get("selected_factors", []))
            payload["key_metrics"]["筛选Regime"] = screening.payload.get("regime_name") or "full_sample"
            payload["highlights"].append(screening.summary)

        if stress is not None:
            payload["highlights"].append(stress.summary)

        if composition is not None:
            payload["key_metrics"]["组合 CAGR"] = self._format_pct(composition.payload.get("metrics", {}).get("cagr"))
            payload["key_metrics"]["组合 MaxDD"] = self._format_pct(
                composition.payload.get("metrics", {}).get("max_drawdown")
            )
            payload["highlights"].append(composition.summary)
        return payload

    def _render_factor_validation_markdown(
        self,
        run_id: str,
        title: str,
        payload: dict[str, Any],
        task_results: list[TaskResult],
    ) -> str:
        lines = [
            f"# 因子验证报告：{run_id}",
            "",
            "## 概览",
            f"- 标题：{title}",
            f"- 任务数：`{len(task_results)}`",
            "",
        ]
        highlights = payload.get("highlights", [])
        if highlights:
            lines.extend(["## 核心结论", *[f"- {item}" for item in highlights], ""])
        key_metrics = payload.get("key_metrics", {})
        if key_metrics:
            lines.extend(["## 关键指标", *[f"- {key}：{value}" for key, value in key_metrics.items()], ""])
        selected_factors = payload.get("selected_factors", [])
        if selected_factors:
            lines.extend(["## 推荐组合因子", *[f"- `{factor_id}`" for factor_id in selected_factors], ""])
        lines.extend(["## 任务摘要"])
        for result in task_results:
            lines.extend(
                [
                    f"### `{result.task_type}`",
                    f"- 状态：`{result.status}`",
                    f"- 摘要：{result.summary}",
                    f"- Artifact 数量：`{len(result.artifact_paths)}`",
                    "",
                ]
            )
        return "\n".join(lines)

    def _render_combo_comparison_markdown(self, run_id: str, title: str, payload: dict[str, Any]) -> str:
        lines = [
            f"# 组合结构对比报告：{run_id}",
            "",
            "## 概览",
            f"- 标题：{title}",
            f"- 最佳组合：`{payload.get('best_combo_name', 'n/a')}`",
            f"- 模块池：`{len(payload.get('module_pool', []))}` 个",
            "",
            "## 组合对比",
        ]
        for item in payload.get("compared_combos", []):
            metrics = item.get("metrics", {})
            regime_metrics = item.get("regime_metrics", {})
            lines.extend(
                [
                    f"### `{item.get('combo_name', 'unknown')}`",
                    f"- 摘要：{item.get('summary', '')}",
                    f"- 因子数：`{len(item.get('selected_factors', []))}`",
                    f"- CAGR：{self._format_pct(metrics.get('cagr'))}",
                    f"- Sharpe：{self._format_number(metrics.get('sharpe'))}",
                    f"- MaxDD：{self._format_pct(metrics.get('max_drawdown'))}",
                    f"- 日均换手：{self._format_pct(metrics.get('avg_turnover_per_day'))}",
                    f"- Upside Capture：{self._format_number(metrics.get('upside_capture'))}",
                    f"- 24h 最大反复翻向：{self._format_number(metrics.get('max_flips_24h'))}",
                    f"- Regime CAGR：{self._format_pct(regime_metrics.get('annual_return'))}",
                    f"- Regime Sharpe：{self._format_number(regime_metrics.get('sharpe'))}",
                    "",
                ]
            )
        return "\n".join(lines)

    def _render_combo_optimization_markdown(self, run_id: str, title: str, payload: dict[str, Any]) -> str:
        metrics = payload.get("metrics", {})
        regime_metrics = payload.get("regime_metrics", {})
        full_return = metrics.get("cagr", metrics.get("annual_return"))
        lines = [
            f"# 组合遗传优化报告：{run_id}",
            "",
            "## 概览",
            f"- 标题：{title}",
            f"- 组合：`{payload.get('combo_name', 'unknown')}`",
            f"- 代数：`{payload.get('generations', 0)}`",
            f"- 种群：`{payload.get('population_size', 0)}`",
            f"- 最优 Fitness：{self._format_number(payload.get('best_fitness'))}",
            "",
            "## 最优结果",
            f"- CAGR：{self._format_pct(full_return)}",
            f"- Sharpe：{self._format_number(metrics.get('sharpe'))}",
            f"- MaxDD：{self._format_pct(metrics.get('max_drawdown'))}",
            f"- 日均换手：{self._format_pct(metrics.get('avg_turnover_per_day'))}",
            f"- Upside Capture：{self._format_number(metrics.get('upside_capture'))}",
            f"- 24h 最大反复翻向：{self._format_number(metrics.get('max_flips_24h'))}",
            f"- Regime CAGR：{self._format_pct(regime_metrics.get('annual_return'))}",
            f"- Regime Sharpe：{self._format_number(regime_metrics.get('sharpe'))}",
            f"- Stress Penalty：{self._format_number(payload.get('stress_penalty'))}",
            "",
            "## 最优参数",
            f"- `{json.dumps(payload.get('best_config', {}), ensure_ascii=False)}`",
            "",
        ]
        history = payload.get("history", [])
        if history:
            lines.extend(["## 迭代历史"])
            for item in history[-5:]:
                lines.append(
                    f"- 第 {item.get('generation')} 代：fitness={self._format_number(item.get('best_fitness'))}"
                )
            lines.append("")
        return "\n".join(lines)

    def _reject_reason_text(self, reason: Any) -> str:
        mapping = {
            "ALPHA_LOW_IC": "IC 偏低",
            "ALPHA_LOW_IR": "IC IR 偏低",
            "ALPHA_HIGH_TURNOVER": "换手过高",
            "ALPHA_MONOTONICITY_FAIL": "单调性不足",
            None: "未达到稳定性要求",
        }
        return mapping.get(reason, str(reason))

    def _format_pct(self, value: Any) -> str:
        return f"{self._safe_float(value):.2%}"

    def _format_number(self, value: Any) -> str:
        return f"{self._safe_float(value):.2f}"

    def _safe_float(self, value: Any) -> float:
        try:
            if value is None:
                return 0.0
            return float(value)
        except Exception:
            return 0.0
