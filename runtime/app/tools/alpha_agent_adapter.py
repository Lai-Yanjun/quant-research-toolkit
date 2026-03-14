from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from app.artifact_store import ArtifactStore
from app.contracts import FactorProposal, ResearchGoal, TaskResult
from app.settings import Settings


class GeminiFactorProposalList(BaseModel):
    proposals: list[FactorProposal] = Field(default_factory=list)


class AlphaAgentAdapter:
    def __init__(self, settings: Settings, artifact_store: ArtifactStore) -> None:
        self.settings = settings
        self.artifact_store = artifact_store
        self.last_generation_mode = "template_fallback"

    def generate_factor_candidates(self, goal: ResearchGoal, run_id: str | None = None) -> TaskResult:
        run_id = run_id or datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        proposals = self._generate(goal, run_id)
        task_dir = self.artifact_store.task_dir(run_id, "generate_factor_candidates")
        output_path = task_dir / "factor_candidates.json"
        output_path.write_text(
            json.dumps({"items": [proposal.model_dump() for proposal in proposals]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary = f"生成 {len(proposals)} 个候选因子，模式：{self.last_generation_mode}"
        return TaskResult(
            task_type="generate_factor_candidates",
            run_id=run_id,
            status="completed",
            summary=summary,
            artifact_paths=[str(output_path)],
            payload={
                "generation_mode": self.last_generation_mode,
                "proposal_count": len(proposals),
                "roles": [proposal.role for proposal in proposals],
            },
        )

    def _generate(self, goal: ResearchGoal, run_id: str) -> list[FactorProposal]:
        if self._gemini_ready():
            proposals = self._generate_with_gemini(goal, run_id)
            if proposals:
                self.last_generation_mode = "gemini"
                return proposals

        self.last_generation_mode = "template_fallback"
        return self._generate_with_templates(goal, run_id)

    def _generate_with_templates(self, goal: ResearchGoal, run_id: str) -> list[FactorProposal]:
        prefix = self._slugify(run_id)
        templates = {
            "beta_base": FactorProposal(
                factor_id=f"{prefix}_btc_regime_floor_72h",
                hypothesis="在上涨策略里，只有中期均线结构保持抬升时才应该维持较高基础暴露。",
                qlib_expression="Mean($close, 72) / Mean($close, 168)",
                required_features=["$close"],
                expected_direction="positive",
                rebalance_frequency=goal.holding_period.bar_frequency,
                strategy_type="dynamic_exposure_overlay",
                notes="模板候选：用 72h/168h 均线比值刻画牛市底座，适合作为 beta_base 或 regime filter。",
                role="beta_base",
            ),
            "alpha_trend": FactorProposal(
                factor_id=f"{prefix}_btc_trend_efficiency_24h",
                hypothesis="上涨延续更偏好稳步推进而非高噪音脉冲，趋势收益需要用波动归一化后再判断。",
                qlib_expression="($close / Ref($close, 24) - 1) / (Std($close / Ref($close, 1) - 1, 24) + 1e-6)",
                required_features=["$close"],
                expected_direction="positive",
                rebalance_frequency=goal.holding_period.bar_frequency,
                strategy_type="dynamic_exposure_overlay",
                notes="模板候选：以 24h 动量除以 24h 波动，优先保留质量更高的上涨趋势。",
                role="alpha_trend",
            ),
            "alpha_reentry": FactorProposal(
                factor_id=f"{prefix}_btc_pullback_reentry_48h",
                hypothesis="中期趋势仍向上时，短期回踩到均值下方往往带来更好的再进入位置。",
                qlib_expression="(Mean($close, 48) / Ref(Mean($close, 48), 1)) * (Mean($close, 12) / $close)",
                required_features=["$close"],
                expected_direction="positive",
                rebalance_frequency=goal.holding_period.bar_frequency,
                strategy_type="dynamic_exposure_overlay",
                notes="模板候选：中期均线继续抬升时，价格短暂跌破 12h 均值会抬高 re-entry 分数。",
                role="alpha_reentry",
            ),
            "alpha_overheat": FactorProposal(
                factor_id=f"{prefix}_btc_overheat_deviation_8h",
                hypothesis="短时间内远离短均线且涨速过快，往往对应追涨性价比下降，应主动降权。",
                qlib_expression="($close / Mean($close, 8) - 1) / (Std($close / Ref($close, 1) - 1, 12) + 1e-6)",
                required_features=["$close"],
                expected_direction="negative",
                rebalance_frequency=goal.holding_period.bar_frequency,
                strategy_type="dynamic_exposure_overlay",
                notes="模板候选：用短周期偏离与波动归一化识别上涨末端的局部过热。",
                role="alpha_overheat",
            ),
            "vol_brake": FactorProposal(
                factor_id=f"{prefix}_btc_vol_brake_6h24h",
                hypothesis="短期波动突然高于近期常态时，哪怕趋势未坏，也应降低风险暴露。",
                qlib_expression="Std($close / Ref($close, 1) - 1, 6) / (Mean(Std($close / Ref($close, 1) - 1, 6), 24) + 1e-6)",
                required_features=["$close"],
                expected_direction="negative",
                rebalance_frequency=goal.holding_period.bar_frequency,
                strategy_type="dynamic_exposure_overlay",
                notes="模板候选：6h 实现波动高于 24h 常态时触发 volatility brake。",
                role="vol_brake",
            ),
        }
        roles = self._requested_roles(goal)
        proposals = [templates[role] for role in roles if role in templates]
        return proposals or list(templates.values())[:3]

    def _gemini_ready(self) -> bool:
        return self.settings.llm_provider.lower() == "gemini" and bool(self.settings.llm_api_key.strip())

    def _generate_with_gemini(self, goal: ResearchGoal, run_id: str) -> list[FactorProposal] | None:
        try:
            from google import genai
        except Exception:
            self.last_generation_mode = "template_fallback_missing_google_genai"
            return None

        prompt = self._build_prompt(goal, run_id)
        try:
            client = genai.Client(api_key=self.settings.llm_api_key)
            response = client.models.generate_content(
                model=self.settings.llm_model,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_json_schema": GeminiFactorProposalList.model_json_schema(),
                    "temperature": 0.4,
                },
            )
            payload = GeminiFactorProposalList.model_validate_json(response.text)
            proposals = [self._normalize_proposal(item, run_id, goal) for item in payload.proposals]
            proposals = [proposal for proposal in proposals if proposal.qlib_expression.strip()]
            return proposals[: len(self._requested_roles(goal))] or None
        except Exception:
            self.last_generation_mode = "template_fallback_gemini_error"
            return None

    def _build_prompt(self, goal: ResearchGoal, run_id: str) -> str:
        intraday_guidance = self._build_frequency_guidance(goal)
        requested_roles = self._requested_roles(goal)
        bull_window_text = self._build_regime_context(goal)
        return f"""
You are AlphaAgentAdapter inside a quant research toolkit for Cursor agents.
Generate exactly {len(requested_roles)} candidate factor proposals.

Research goal:
{goal.research_goal}

Primary market:
{goal.market_scope.primary}

Bar frequency:
{goal.holding_period.bar_frequency}

Risk target:
{goal.risk_constraints.target}

Constraints:
- Produce Qlib-compatible expressions using $close, $open, $high, $low, $volume, Mean, Std, Ref.
- Keep expressions simple enough for a toolkit demo.
- The toolkit is not asking for a full strategy, only reusable candidate signals.
- Return structured JSON only.
- strategy_type should usually be dynamic_exposure_overlay.
- Each proposal must include a role field chosen from: {", ".join(requested_roles)}.
- Generate exactly one proposal for each requested role, with no duplicate roles.
- Use lowercase underscore-safe factor_id values.
- notes should explain what this candidate is trying to capture.
{intraday_guidance}
{bull_window_text}

Run id:
{run_id}
""".strip()

    def _build_frequency_guidance(self, goal: ResearchGoal) -> str:
        bar_frequency = goal.holding_period.bar_frequency.strip().lower()
        if bar_frequency != "1h":
            return "- Match the factor horizon to the declared bar frequency."

        return """
- This is an intraday 1h research round, so prefer signals that react within 6 to 72 bars.
- Avoid copying daily-style long windows such as 120 to 250 bars unless there is a clear intraday reason.
- Prioritize role coverage across beta/regime filter, trend continuation, pullback re-entry, overheat reduction, and volatility braking.
- Favor expressions that combine price location, return acceleration, and volatility normalization over static long-horizon trend filters.
- Keep turnover realistic for 1h rebalancing and avoid signals that would flip direction every few bars.
""".strip()

    def _build_regime_context(self, goal: ResearchGoal) -> str:
        regime_filter = goal.regime_filter
        if regime_filter is None or not regime_filter.windows:
            return "- Match factor behavior to the declared market regime."

        windows = ", ".join(f"{window.start} to {window.end}" for window in regime_filter.windows)
        return (
            "- The strategy is evaluated primarily during bull-regime windows: "
            f"{windows}. Favor long-bias signals that make sense inside an uptrend rather than across all regimes."
        )

    def _requested_roles(self, goal: ResearchGoal) -> list[str]:
        if goal.candidate_roles:
            return goal.candidate_roles
        if goal.holding_period.bar_frequency.strip().lower() == "1h":
            return ["beta_base", "alpha_trend", "alpha_reentry", "alpha_overheat", "vol_brake"]
        return ["alpha_trend", "alpha_reentry", "vol_brake"]

    def _normalize_proposal(
        self, proposal: FactorProposal, run_id: str, goal: ResearchGoal
    ) -> FactorProposal:
        factor_id = proposal.factor_id.strip().lower()
        factor_id = re.sub(r"[^a-z0-9_]+", "_", factor_id).strip("_")
        prefix = self._slugify(run_id)
        if not factor_id:
            factor_id = f"{prefix}_gemini_candidate"
        if not factor_id.startswith(prefix):
            factor_id = f"{prefix}_{factor_id}"

        required_features = proposal.required_features or ["$close"]
        required_features = [item if item.startswith("$") else f"${item}" for item in required_features]
        payload: dict[str, Any] = proposal.model_dump()
        payload.update(
            {
                "factor_id": factor_id,
                "required_features": required_features,
                "rebalance_frequency": proposal.rebalance_frequency or goal.holding_period.bar_frequency,
                "strategy_type": proposal.strategy_type or "dynamic_exposure_overlay",
                "role": (proposal.role or "alpha_misc").strip().lower(),
            }
        )
        return FactorProposal.model_validate(payload)

    def _slugify(self, value: str) -> str:
        return re.sub(r"[^a-z0-9_]+", "_", value.lower()).strip("_")
