from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from app.artifact_store import ArtifactStore
from app.contracts import FactorProposal, ResearchGoal, TaskResult
from app.data_loader import MarketDataLoader
from app.run_manifest import RunManifestStore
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


@dataclass(slots=True)
class WorkflowContext:
    settings: Settings
    artifact_store: ArtifactStore
    manifest_store: RunManifestStore
    alpha_adapter: AlphaAgentAdapter
    pandera_adapter: PanderaAdapter
    qlib_adapter: QlibAdapter
    alphalens_adapter: AlphalensAdapter
    quantstats_adapter: QuantStatsAdapter
    mlflow_adapter: MLflowAdapter
    factor_validation_adapter: FactorValidationAdapter
    report_builder: ReportBuilder
    strategy_composer: StrategyComposer
    market_loader: MarketDataLoader

    def resolve_path(self, path_str: str | None) -> Path | None:
        if not path_str:
            return None
        path = Path(path_str)
        if path.exists():
            return path
        return self.settings.workspace_dir / path_str

    def load_goal(self, path_str: str) -> ResearchGoal:
        path = self.resolve_path(path_str)
        assert path is not None
        return ResearchGoal.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def load_market(self, args) -> tuple[pd.DataFrame, str]:
        market_data = getattr(args, "market_data", None)
        market_path = self.resolve_path(market_data) if market_data else None
        return self.market_loader.load(
            dataset=getattr(args, "dataset", "sample"),
            market_data_path=market_path,
            instrument=getattr(args, "instrument", None),
        )

    def record(self, command: str, run_id: str, result: TaskResult, inputs: dict[str, Any]) -> TaskResult:
        return self.manifest_store.record(run_id, result, command=command, inputs=self._normalize(inputs))

    def cached(self, run_id: str, task_type: str, inputs: dict[str, Any]) -> TaskResult | None:
        return self.manifest_store.find_task(run_id, task_type, self._normalize(inputs))

    def ensure_candidates(self, goal: ResearchGoal, run_id: str, research_goal_path: str) -> list[FactorProposal]:
        inputs = {"research_goal": str(self.resolve_path(research_goal_path))}
        cached = self.cached(run_id, "generate_factor_candidates", inputs)
        if cached is None:
            result = self.alpha_adapter.generate_factor_candidates(goal, run_id)
            cached = self.record("generate-factor-candidates", run_id, result, inputs)
        proposals_path = Path(cached.artifact_paths[0])
        proposals = json.loads(proposals_path.read_text(encoding="utf-8"))["items"]
        return [FactorProposal.model_validate(item) for item in proposals]

    def select_candidate(
        self,
        goal: ResearchGoal,
        run_id: str,
        research_goal_path: str,
        candidate_index: int,
    ) -> FactorProposal:
        proposals = self.ensure_candidates(goal, run_id, research_goal_path)
        normalized_index = max(0, min(candidate_index, len(proposals) - 1))
        return proposals[normalized_index]

    def ensure_market_validation(
        self,
        market_df: pd.DataFrame,
        run_id: str,
        dataset_id: str,
    ) -> TaskResult:
        inputs = {"dataset_id": dataset_id}
        cached = self.cached(run_id, "validate_market_data", inputs)
        if cached is not None:
            return cached
        result = self.pandera_adapter.validate_market_data(market_df, run_id, dataset_id=dataset_id)
        return self.record("validate-market-data", run_id, result, inputs)

    def ensure_backtest(
        self,
        run_id: str,
        proposal: FactorProposal,
        market_df: pd.DataFrame,
        dataset_id: str,
        workflow_template: str,
    ) -> TaskResult:
        workflow_path = self.resolve_path(workflow_template)
        assert workflow_path is not None
        inputs = {
            "factor_id": proposal.factor_id,
            "dataset_id": dataset_id,
            "workflow_template": str(workflow_path),
        }
        cached = self.cached(run_id, "run_backtest", inputs)
        if cached is not None:
            return cached
        result = self.qlib_adapter.run_backtest(
            run_id=run_id,
            proposal=proposal,
            market_df=market_df,
            workflow_template_path=workflow_path,
            provider_uri=self.settings.qlib_provider_uri,
            qlib_ready=self.pandera_adapter.qlib_runtime_available(self.settings.qlib_provider_uri),
            working_directory=self.settings.workspace_dir,
        )
        return self.record("run-backtest", run_id, result, inputs)

    def load_returns_series(self, path: Path, column_name: str) -> pd.Series:
        frame = pd.read_csv(path)
        if "Unnamed: 0" in frame.columns:
            frame = frame.rename(columns={"Unnamed: 0": "datetime"})
        return pd.Series(
            frame[column_name].to_numpy(),
            index=pd.to_datetime(frame["datetime"]),
            name=column_name,
        )

    def _normalize(self, payload: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(value, Path):
                normalized[key] = str(value)
            elif isinstance(value, dict):
                normalized[key] = self._normalize(value)
            elif isinstance(value, (list, tuple)):
                normalized[key] = [str(item) if isinstance(item, Path) else item for item in value]
            else:
                normalized[key] = value
        return normalized


def build_context(settings: Settings | None = None) -> WorkflowContext:
    resolved_settings = settings or Settings.from_env()
    artifact_store = ArtifactStore(resolved_settings.experiments_dir)
    artifact_store.ensure_layout()
    manifest_store = RunManifestStore(artifact_store)
    factor_validation_adapter = FactorValidationAdapter(
        artifact_store,
        config_path=resolved_settings.workspace_dir / "configs" / "policies" / "factor_validation.json",
    )
    return WorkflowContext(
        settings=resolved_settings,
        artifact_store=artifact_store,
        manifest_store=manifest_store,
        alpha_adapter=AlphaAgentAdapter(resolved_settings, artifact_store),
        pandera_adapter=PanderaAdapter(artifact_store),
        qlib_adapter=QlibAdapter(artifact_store),
        alphalens_adapter=AlphalensAdapter(artifact_store),
        quantstats_adapter=QuantStatsAdapter(artifact_store),
        mlflow_adapter=MLflowAdapter(artifact_store, resolved_settings.mlflow_tracking_uri),
        factor_validation_adapter=factor_validation_adapter,
        report_builder=ReportBuilder(artifact_store, manifest_store=manifest_store),
        strategy_composer=StrategyComposer(
            artifact_store,
            config_path=resolved_settings.workspace_dir / "configs" / "strategy_modules" / "phase1_pool.json",
            validator=factor_validation_adapter,
        ),
        market_loader=MarketDataLoader(),
    )

