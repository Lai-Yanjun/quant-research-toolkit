from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


TaskType = Literal[
    "download_market_data",
    "generate_factor_candidates",
    "validate_market_data",
    "run_backtest",
    "evaluate_factor",
    "evaluate_strategy",
    "validate_factor_on_market",
    "screen_factor_pool",
    "stress_test_factor",
    "build_factor_validation_report",
    "compose_overlay_strategy",
    "build_report",
    "compare_runs",
    "compare_combo_structures",
    "optimize_combo_ga",
    "record_task",
]


class MarketScope(BaseModel):
    primary: str
    future_targets: list[str] = Field(default_factory=list)


class HoldingPeriod(BaseModel):
    bar_frequency: str
    expected_holding_days: int


class RiskConstraints(BaseModel):
    target: str
    max_turnover_hint: float | None = None
    max_drawdown_preference: str | None = None


class AcceptanceCriteria(BaseModel):
    must_have_backtest: bool = True
    must_have_alphalens_report: bool = True
    must_be_tracked_in_mlflow: bool = True


class RegimeWindow(BaseModel):
    start: str
    end: str


class RegimeFilter(BaseModel):
    name: str = "manual_bull_windows"
    windows: list[RegimeWindow] = Field(default_factory=list)
    screening_scope: Literal["full_sample", "regime"] = "regime"


class ResearchGoal(BaseModel):
    research_goal: str
    market_scope: MarketScope
    holding_period: HoldingPeriod
    risk_constraints: RiskConstraints
    acceptance_criteria: AcceptanceCriteria
    regime_filter: RegimeFilter | None = None
    candidate_roles: list[str] = Field(default_factory=list)


class SignalPostprocessConfig(BaseModel):
    mode: Literal["top_quantile_trigger"] = "top_quantile_trigger"
    lookback: int = 60
    quantile: float = 0.9
    cooldown_bars: int = 12
    min_periods: int | None = None
    exclude_current_bar: bool = True
    output_value: float = 1.0
    inactive_value: float = 0.0


class FactorProposal(BaseModel):
    factor_id: str
    hypothesis: str
    qlib_expression: str
    required_features: list[str]
    expected_direction: str
    rebalance_frequency: str
    strategy_type: str
    notes: str
    role: str = "alpha_misc"
    signal_postprocess: SignalPostprocessConfig | None = None


class ExposureTransformConfig(BaseModel):
    rolling_window: int = 60
    min_periods: int = 20
    center_exposure: float = 0.5
    scale: float = 0.25
    z_clip: float = 2.0
    exposure_floor: float = 0.0
    exposure_cap: float = 1.0


class ComboStructureConfig(BaseModel):
    name: str
    description: str
    composition_mode: Literal["legacy_gate", "breakout_upgrade", "reentry_lock_upgrade"] = "legacy_gate"
    anchor_factor_id: str
    soft_gate_factor_ids: list[str] = Field(default_factory=list)
    brake_factor_id: str | None = None
    anchor_scale: float = 1.0
    soft_floor: float = 0.2
    brake_floor: float = 0.1
    soft_power: float = 1.0
    brake_power: float = 1.0
    portfolio_floor: float = 0.0
    portfolio_cap: float = 1.0
    hysteresis_threshold: float = 0.10
    exposure_transform: ExposureTransformConfig = Field(default_factory=ExposureTransformConfig)
    beta_factor_id: str | None = None
    reentry_factor_id: str | None = None
    breakout_factor_id: str | None = None
    divergence_factor_id: str | None = None
    beta_bull_exposure: float = 0.5
    beta_bear_exposure: float = 0.1
    beta_fast_window: int = 50
    beta_slow_window: int = 100
    reentry_scale: float = 1.0
    breakout_scale: float = 1.0
    divergence_scale: float = 1.0
    brake_scale: float = 1.0
    reentry_trigger_threshold: float = 0.1
    reentry_hold_bars: int = 6


class FailedCheck(BaseModel):
    code: str
    message: str


class DataValidationResult(BaseModel):
    dataset_id: str
    schema_version: str
    status: Literal["passed", "failed"]
    failed_checks: list[FailedCheck] = Field(default_factory=list)
    repair_hint: str | None = None


class BacktestResult(BaseModel):
    factor_id: str
    execution_mode: Literal["proxy", "local", "qlib", "unavailable"]
    metrics: dict[str, float | str]
    workflow_path: str
    factor_values_path: str | None = None
    strategy_returns_path: str | None = None
    benchmark_returns_path: str | None = None
    requested_provider: str = "qlib"
    resolved_provider: str = "proxy"
    provider_message: str | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class EvaluationResult(BaseModel):
    factor_id: str
    ic_mean: float
    ic_ir: float
    turnover: float
    quantile_spread: float
    stability_flag: Literal["pass", "weak_pass", "reject"]
    reject_reason: str | None = None
    evaluation_provider: Literal["alphalens", "fallback"] = "fallback"
    provider_message: str | None = None


class StressWindowResult(BaseModel):
    name: str
    start: str
    end: str
    sample_count: int
    factor_ic_by_horizon: dict[str, float] = Field(default_factory=dict)
    strategy_return: float = 0.0
    benchmark_return: float = 0.0
    strategy_max_drawdown: float = 0.0
    benchmark_max_drawdown: float = 0.0


class FactorValidationResult(BaseModel):
    factor_id: str
    dataset_id: str
    instrument: str
    horizons: list[int] = Field(default_factory=list)
    screening_scope: str = "full_sample"
    regime_name: str | None = None
    regime_windows: list[RegimeWindow] = Field(default_factory=list)
    ic_by_horizon: dict[str, float] = Field(default_factory=dict)
    icir_by_horizon: dict[str, float] = Field(default_factory=dict)
    top_quantile_return_by_horizon: dict[str, float] = Field(default_factory=dict)
    bottom_quantile_return_by_horizon: dict[str, float] = Field(default_factory=dict)
    quantile_spread_by_horizon: dict[str, float] = Field(default_factory=dict)
    full_sample_ic_by_horizon: dict[str, float] = Field(default_factory=dict)
    full_sample_icir_by_horizon: dict[str, float] = Field(default_factory=dict)
    full_sample_quantile_spread_by_horizon: dict[str, float] = Field(default_factory=dict)
    sample_count: int = 0
    regime_sample_count: int = 0
    regime_sample_ratio: float = 0.0
    signal_flip_rate: float = 0.0
    stress_windows: list[StressWindowResult] = Field(default_factory=list)
    verdict: Literal["pass", "weak_pass", "reject"] = "reject"
    reject_reasons: list[str] = Field(default_factory=list)
    score: float = 0.0


class FactorPoolScreenResult(BaseModel):
    dataset_id: str
    instrument: str
    screening_scope: str = "full_sample"
    regime_name: str | None = None
    regime_windows: list[RegimeWindow] = Field(default_factory=list)
    regime_sample_ratio: float = 0.0
    evaluated_factors: list[str] = Field(default_factory=list)
    whitelist: list[str] = Field(default_factory=list)
    selected_factors: list[str] = Field(default_factory=list)
    factor_scores: dict[str, float] = Field(default_factory=dict)
    role_map: dict[str, str] = Field(default_factory=dict)
    orthogonality_matrix: dict[str, dict[str, float]] = Field(default_factory=dict)
    summary: str


class StrategyEvaluationResult(BaseModel):
    factor_id: str
    report_provider: Literal["quantstats", "fallback"]
    report_path: str | None = None
    metrics: dict[str, float]
    benchmark_metrics: dict[str, float]
    summary: str
    provider_message: str | None = None


class StrategyCompositionResult(BaseModel):
    dataset_id: str
    instrument: str
    combo_name: str | None = None
    combo_config: dict[str, Any] = Field(default_factory=dict)
    selected_factors: list[str] = Field(default_factory=list)
    selected_roles: dict[str, str] = Field(default_factory=dict)
    weights: dict[str, float] = Field(default_factory=dict)
    exposure_path: str | None = None
    strategy_returns_path: str | None = None
    benchmark_returns_path: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    regime_metrics: dict[str, float] = Field(default_factory=dict)
    benchmark_metrics: dict[str, float] = Field(default_factory=dict)
    orthogonality_matrix: dict[str, dict[str, float]] = Field(default_factory=dict)
    summary: str


class ComboComparisonEntry(BaseModel):
    combo_name: str
    combo_config: dict[str, Any] = Field(default_factory=dict)
    selected_factors: list[str] = Field(default_factory=list)
    selected_roles: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    regime_metrics: dict[str, float] = Field(default_factory=dict)
    orthogonality_matrix: dict[str, dict[str, float]] = Field(default_factory=dict)
    artifact_paths: list[str] = Field(default_factory=list)
    summary: str


class ComboComparisonResult(BaseModel):
    dataset_id: str
    instrument: str
    module_pool: list[str] = Field(default_factory=list)
    compared_combos: list[ComboComparisonEntry] = Field(default_factory=list)
    best_combo_name: str | None = None
    summary: str


class GAOptimizationResult(BaseModel):
    dataset_id: str
    instrument: str
    combo_name: str
    generations: int
    population_size: int
    best_fitness: float
    best_config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    regime_metrics: dict[str, float] = Field(default_factory=dict)
    stress_penalty: float = 0.0
    history: list[dict[str, Any]] = Field(default_factory=list)
    summary: str


class TaskRequest(BaseModel):
    task_type: TaskType
    run_id: str
    payload: dict[str, Any] = Field(default_factory=dict)


class TaskResult(BaseModel):
    task_type: TaskType
    run_id: str
    status: Literal["completed", "failed"]
    summary: str
    artifact_paths: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)


class SessionReport(BaseModel):
    run_id: str
    title: str
    summary: str
    highlights: list[str] = Field(default_factory=list)
    key_metrics: dict[str, Any] = Field(default_factory=dict)
    completed_tasks: list[str] = Field(default_factory=list)
    artifact_paths: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CompareRunsResult(BaseModel):
    left_run_id: str
    right_run_id: str
    metrics_diff: dict[str, Any] = Field(default_factory=dict)
    summary: str


class ArtifactRecord(BaseModel):
    run_id: str
    task_type: TaskType
    artifact_dir: Path
    report_path: Path | None = None
