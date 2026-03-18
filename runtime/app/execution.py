from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
import io
import os
from pathlib import Path
import sys
import traceback
import uuid
import shutil

import numpy as np
import pandas as pd

from app.contracts import ExposureTransformConfig, FactorProposal, SignalPostprocessConfig
from app.crypto_execution import compute_single_asset_net_returns
from app.expression_engine import ExpressionEngine
from app.returns_analysis import compute_core_metrics


@dataclass(slots=True)
class ExecutionResult:
    mode: str
    backtest_metrics: dict[str, float | str]
    factor_series: pd.Series
    strategy_returns: pd.Series
    baseline_returns: pd.Series
    prices: pd.DataFrame
    workflow_path: Path
    provider_details: dict[str, object] = field(default_factory=dict)


class ExecutionEngine:
    """Build factor series and execute a proxy backtest with explicit diagnostics."""

    def __init__(self) -> None:
        self.expression_engine = ExpressionEngine()

    def build_factor_series(self, market_df: pd.DataFrame, proposal: FactorProposal) -> pd.Series:
        diagnostics: dict[str, object] = {
            "expression_source": "qlib_expression" if proposal.qlib_expression.strip() else "legacy_template",
            "fallback_used": False,
        }
        expression = proposal.qlib_expression.strip()
        if expression:
            try:
                factor = self.expression_engine.evaluate(expression, market_df)
                factor.attrs["build_diagnostics"] = diagnostics
                return self._apply_signal_postprocess(factor, proposal)
            except Exception as exc:
                diagnostics.update(
                    {
                        "fallback_used": True,
                        "fallback_reason": "expression_evaluation_error",
                        "expression_error": str(exc),
                    }
                )

        factor = self._build_legacy_proxy_factor(market_df, proposal)
        factor.attrs["build_diagnostics"] = diagnostics
        return self._apply_signal_postprocess(factor, proposal)

    def run(
        self,
        market_df: pd.DataFrame,
        proposal: FactorProposal,
        workflow_path: Path,
        provider_uri: str,
        qlib_ready: bool,
        working_directory: Path,
    ) -> ExecutionResult:
        prices = market_df["close"].unstack("instrument")
        factor_series = self.build_factor_series(market_df, proposal)
        strategy_returns, baseline_returns, proxy_metrics = self._build_proxy_returns_and_metrics(
            factor_series, prices, market_df, proposal
        )

        provider_details = {
            "requested_provider": "qlib",
            "resolved_provider": "proxy",
            "provider_uri": provider_uri,
            "build_diagnostics": factor_series.attrs.get("build_diagnostics", {}),
        }
        resolved_mode = "proxy"
        if prices.shape[1] == 1:
            strategy_returns, baseline_returns, proxy_metrics, cost_diagnostics = (
                self._build_single_asset_overlay_returns_and_metrics(factor_series, prices, market_df, proposal)
            )
            provider_details.update(
                {
                    "requested_provider": "local_single_asset",
                    "resolved_provider": "local",
                    "provider_message": (
                        "Single-asset market data uses the local signal-driven backtest path. "
                        "Qlib is not invoked for BTC/crypto intraday runs."
                    ),
                    "cost_diagnostics": cost_diagnostics,
                }
            )
            resolved_mode = "local"
        elif qlib_ready:
            qlib_probe = self._probe_qlib(workflow_path, working_directory, provider_uri)
            provider_details["qlib_probe"] = qlib_probe
            if qlib_probe.get("status") == "success":
                try:
                    parsed_payload = self._load_qlib_backtest_payload(workflow_path, working_directory)
                except Exception as exc:
                    provider_details["qlib_parse"] = {
                        "status": "error",
                        "message": str(exc),
                        "traceback_tail": traceback.format_exc()[-2000:],
                    }
                    provider_details["provider_message"] = (
                        "Qlib workflow completed, but parsing Qlib portfolio artifacts failed. "
                        "Proxy returns remain the source of truth."
                    )
                else:
                    strategy_returns = parsed_payload["strategy_returns"]
                    baseline_returns = parsed_payload["baseline_returns"]
                    proxy_metrics = parsed_payload["metrics"]
                    provider_details["resolved_provider"] = "qlib"
                    provider_details["qlib_parse"] = {
                        "status": "success",
                        "artifact_root": str(parsed_payload["artifact_root"]),
                        "report_path": str(parsed_payload["report_path"]),
                    }
                    provider_details["provider_message"] = (
                        "Qlib workflow completed successfully and Qlib portfolio artifacts were parsed "
                        "into toolkit backtest results."
                    )
                    resolved_mode = "qlib"
            else:
                provider_details["provider_message"] = (
                    "Qlib workflow failed, so proxy returns remain the source of truth."
                )
        else:
            provider_details["qlib_probe"] = {
                "status": "unavailable",
                "message": "Qlib import or provider path is unavailable in the current environment.",
            }
            provider_details["provider_message"] = (
                "Falling back to proxy execution because Qlib is unavailable."
            )

        return ExecutionResult(
            mode=resolved_mode,
            backtest_metrics=proxy_metrics,
            factor_series=factor_series,
            strategy_returns=strategy_returns,
            baseline_returns=baseline_returns,
            prices=prices,
            workflow_path=workflow_path,
            provider_details=provider_details,
        )

    def _build_proxy_returns_and_metrics(
        self,
        factor_series: pd.Series,
        prices: pd.DataFrame,
        market_df: pd.DataFrame,
        proposal: FactorProposal,
    ) -> tuple[pd.Series, pd.Series, dict[str, float]]:
        if prices.shape[1] == 1 or proposal.strategy_type == "dynamic_exposure_overlay":
            strategy_returns, baseline_returns, metrics, _ = self._build_single_asset_overlay_returns_and_metrics(
                factor_series, prices, market_df, proposal
            )
            return strategy_returns, baseline_returns, metrics

        factor_frame = factor_series.unstack("instrument").reindex(prices.index)
        ranks = factor_frame.rank(axis=1, pct=True)
        long_mask = (ranks >= 0.7).astype(float)
        scaled_weights = long_mask.div(long_mask.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

        future_returns = prices.pct_change().shift(-1)
        strategy_returns = (scaled_weights * future_returns).sum(axis=1).fillna(0.0)
        baseline_returns = future_returns.mean(axis=1).fillna(0.0)
        metrics = self._compute_metrics(strategy_returns, baseline_returns)
        return strategy_returns, baseline_returns, metrics

    def _build_single_asset_overlay_returns_and_metrics(
        self,
        factor_series: pd.Series,
        prices: pd.DataFrame,
        market_df: pd.DataFrame,
        proposal: FactorProposal,
    ) -> tuple[pd.Series, pd.Series, dict[str, float], dict[str, object]]:
        factor_frame = factor_series.unstack("instrument").reindex(prices.index)
        factor_ts = factor_frame.iloc[:, 0].astype(float)
        aligned_factor = self.align_factor_direction(factor_ts, proposal.expected_direction)
        exposure = self.factor_to_exposure(aligned_factor)
        execution = compute_single_asset_net_returns(market_df, exposure)
        strategy_returns = execution.strategy_returns
        baseline_returns = execution.benchmark_returns
        metrics = self.compute_metrics(strategy_returns, baseline_returns)
        metrics["avg_exposure"] = float(exposure.mean())
        return strategy_returns, baseline_returns, metrics, execution.diagnostics

    def compute_metrics(self, strategy_returns: pd.Series, baseline_returns: pd.Series) -> dict[str, float]:
        return self._compute_metrics(strategy_returns, baseline_returns)

    def _compute_metrics(self, strategy_returns: pd.Series, baseline_returns: pd.Series) -> dict[str, float]:
        return compute_core_metrics(strategy_returns, baseline_returns)

    def factor_to_exposure(
        self,
        factor_ts: pd.Series,
        config: ExposureTransformConfig | None = None,
    ) -> pd.Series:
        cfg = config or ExposureTransformConfig()
        min_periods = min(cfg.min_periods, cfg.rolling_window)
        rolling_mean = factor_ts.rolling(cfg.rolling_window, min_periods=min_periods).mean()
        rolling_std = factor_ts.rolling(cfg.rolling_window, min_periods=min_periods).std().replace(0, np.nan)
        z_score = ((factor_ts - rolling_mean) / rolling_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        exposure = cfg.center_exposure + cfg.scale * z_score.clip(-cfg.z_clip, cfg.z_clip)
        return exposure.clip(cfg.exposure_floor, cfg.exposure_cap).rename("target_exposure")

    def align_factor_direction(self, factor_ts: pd.Series, expected_direction: str) -> pd.Series:
        negative_labels = {"negative", "down", "short", "reduce", "risk_off"}
        if expected_direction.strip().lower() in negative_labels:
            return -factor_ts
        return factor_ts

    def _apply_signal_postprocess(self, factor_series: pd.Series, proposal: FactorProposal) -> pd.Series:
        config = proposal.signal_postprocess
        if config is None:
            return factor_series

        wide = factor_series.unstack("instrument").sort_index()
        if config.mode == "top_quantile_trigger":
            trigger = self._rolling_top_quantile_trigger(wide, config)
            cooled = self._apply_cooldown_hold(trigger, config.cooldown_bars)
            result = self._restack_factor_frame(cooled)
            result.attrs["build_diagnostics"] = factor_series.attrs.get("build_diagnostics", {})
            return result
        return factor_series

    def _rolling_top_quantile_trigger(
        self,
        frame: pd.DataFrame,
        config: SignalPostprocessConfig,
    ) -> pd.DataFrame:
        lookback = max(int(config.lookback), 1)
        min_periods = config.min_periods or max(5, lookback // 3)
        history = frame.shift(1) if config.exclude_current_bar else frame
        threshold = history.rolling(lookback, min_periods=min(min_periods, lookback)).quantile(config.quantile)
        trigger = frame.ge(threshold).fillna(False)
        return (
            trigger.astype(float) * config.output_value + (~trigger).astype(float) * config.inactive_value
        ).astype(float)

    def _apply_cooldown_hold(self, trigger_frame: pd.DataFrame, cooldown_bars: int) -> pd.DataFrame:
        hold = max(int(cooldown_bars), 1)
        cooled = trigger_frame.rolling(hold, min_periods=1).max()
        return cooled.astype(float)

    def _restack_factor_frame(self, frame: pd.DataFrame) -> pd.Series:
        result = frame.stack().rename("factor").dropna()
        result.index.names = ["datetime", "instrument"]
        return result

    def _build_legacy_proxy_factor(self, market_df: pd.DataFrame, proposal: FactorProposal) -> pd.Series:
        close = market_df["close"].unstack("instrument")
        if "dynamic_beta_base" in proposal.factor_id:
            fast = close.rolling(50, min_periods=25).mean()
            slow = close.rolling(100, min_periods=50).mean()
            factor = ((fast > slow) & (close > fast)).astype(float)
        elif "boll" in proposal.factor_id and "combo" not in proposal.factor_id:
            factor = (close - close.rolling(20, min_periods=10).mean()) / close.rolling(20, min_periods=10).std()
        elif "rsi" in proposal.factor_id and "combo" not in proposal.factor_id:
            delta = close.diff()
            up = delta.clip(lower=0).rolling(14, min_periods=7).mean()
            down = (-delta.clip(upper=0)).rolling(14, min_periods=7).mean().replace(0, np.nan)
            rs = up / down
            factor = 100 - (100 / (1 + rs))
        else:
            z_score = (close - close.rolling(20, min_periods=10).mean()) / close.rolling(20, min_periods=10).std().replace(0, np.nan)
            delta = close.diff()
            up = delta.clip(lower=0).rolling(14, min_periods=7).mean()
            down = (-delta.clip(upper=0)).rolling(14, min_periods=7).mean().replace(0, np.nan)
            rs = up / down
            rsi = 100 - (100 / (1 + rs))
            trend = close.pct_change(20)
            factor = trend - z_score.abs() * 0.25 - ((rsi - 50).abs() / 100)

        result = factor.stack().rename("factor").dropna()
        result.index.names = ["datetime", "instrument"]
        return result

    def _probe_qlib(self, workflow_path: Path, working_directory: Path, provider_uri: str) -> dict[str, object]:
        try:
            temp_root = working_directory / ".runtime" / "tmp" / "qlib_probe"
            temp_root.mkdir(parents=True, exist_ok=True)
            artifact_tmp_root = temp_root / "artifacts"
            artifact_tmp_root.mkdir(parents=True, exist_ok=True)
            mlruns_dir = working_directory / ".runtime" / "experiments" / "mlruns"
            mlruns_dir.mkdir(parents=True, exist_ok=True)

            from qlib.cli.run import workflow as qlib_workflow
            from qlib.utils.serial import Serializable
            from qlib.workflow.recorder import MLflowRecorder

            original_save_objects = MLflowRecorder.save_objects
            original_load_object = MLflowRecorder.load_object
            original_env = {key: os.environ.get(key) for key in ("QLIB_PROVIDER_URI", "TMP", "TEMP")}
            saved_objects_cache: dict[tuple[str, str], object] = {}

            def _patched_save_objects(recorder, local_path=None, artifact_path=None, **kwargs):
                assert recorder.uri is not None, "Please start the experiment and recorder first before using recorder directly."
                if local_path is not None:
                    path = Path(local_path)
                    if path.is_dir():
                        recorder.client.log_artifacts(recorder.id, local_path, artifact_path)
                    else:
                        recorder.client.log_artifact(recorder.id, local_path, artifact_path)
                    return

                temp_dir = artifact_tmp_root / f"qlib_artifact_{uuid.uuid4().hex}"
                temp_dir.mkdir(parents=True, exist_ok=True)
                try:
                    for name, data in kwargs.items():
                        cache_key = f"{artifact_path}/{name}" if artifact_path else name
                        saved_objects_cache[(str(recorder.id), cache_key)] = data
                        path = temp_dir / name
                        Serializable.general_dump(data, path)
                        recorder.client.log_artifact(recorder.id, path, artifact_path)
                finally:
                    shutil.rmtree(temp_dir, ignore_errors=True)

            def _patched_load_object(recorder, name, unpickler=None):
                cache_key = (str(recorder.id), name)
                if cache_key in saved_objects_cache:
                    return saved_objects_cache[cache_key]
                artifact_uri = str(getattr(recorder, "uri", ""))
                if artifact_uri.startswith("file:"):
                    artifact_root = Path(artifact_uri.removeprefix("file:"))
                    candidate = artifact_root / name
                    if candidate.exists():
                        import pickle

                        loader = unpickler or pickle.Unpickler
                        with candidate.open("rb") as handle:
                            return loader(handle).load()
                return original_load_object(recorder, name, unpickler=unpickler)

            MLflowRecorder.save_objects = _patched_save_objects
            MLflowRecorder.load_object = _patched_load_object
            os.environ["QLIB_PROVIDER_URI"] = provider_uri
            os.environ["TMP"] = str(temp_root)
            os.environ["TEMP"] = str(temp_root)
            stdout_buffer = io.StringIO()
            stderr_buffer = io.StringIO()
            try:
                with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
                    qlib_workflow(
                        str(workflow_path),
                        experiment_name=f"quant_toolkit_probe_{workflow_path.stem}",
                        uri_folder=".runtime/experiments/mlruns",
                    )
            finally:
                MLflowRecorder.save_objects = original_save_objects
                MLflowRecorder.load_object = original_load_object
                for key, value in original_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value

            return {
                "status": "success",
                "return_code": 0,
                "stdout_tail": stdout_buffer.getvalue()[-1000:],
                "stderr_tail": stderr_buffer.getvalue()[-1000:],
            }
        except Exception as exc:
            return {
                "status": "error",
                "message": str(exc),
                "traceback_tail": traceback.format_exc()[-2000:],
            }

    def _load_qlib_backtest_payload(
        self,
        workflow_path: Path,
        working_directory: Path,
    ) -> dict[str, object]:
        artifact_root = self._locate_latest_qlib_artifact_root(workflow_path, working_directory)
        report_path = artifact_root / "portfolio_analysis" / "report_normal_1day.pkl"
        if not report_path.exists():
            raise FileNotFoundError(f"Qlib portfolio report artifact is missing: {report_path}")

        report = pd.read_pickle(report_path)
        if not isinstance(report, pd.DataFrame):
            raise TypeError(f"Unexpected Qlib report type: {type(report)!r}")

        required_columns = {"return", "bench"}
        missing_columns = required_columns - set(report.columns)
        if missing_columns:
            raise KeyError(f"Qlib report is missing columns: {sorted(missing_columns)}")

        cost_series = report["cost"] if "cost" in report.columns else pd.Series(0.0, index=report.index)
        strategy_returns = (report["return"] - cost_series).astype(float).fillna(0.0)
        baseline_returns = report["bench"].astype(float).fillna(0.0)
        strategy_returns.index = pd.to_datetime(strategy_returns.index)
        baseline_returns.index = pd.to_datetime(baseline_returns.index)
        strategy_returns = strategy_returns.rename("strategy_returns")
        baseline_returns = baseline_returns.rename("benchmark_returns")

        return {
            "strategy_returns": strategy_returns,
            "baseline_returns": baseline_returns,
            "metrics": self._compute_metrics(strategy_returns, baseline_returns),
            "artifact_root": artifact_root,
            "report_path": report_path,
        }

    def _locate_latest_qlib_artifact_root(self, workflow_path: Path, working_directory: Path) -> Path:
        run_id = workflow_path.parent.parent.name
        experiment_name = f"quant_toolkit_{run_id}"
        mlruns_dir = working_directory / ".runtime" / "experiments" / "mlruns"
        if not mlruns_dir.exists():
            raise FileNotFoundError(f"Qlib mlruns directory is missing: {mlruns_dir}")

        experiment_dir: Path | None = None
        for candidate in mlruns_dir.iterdir():
            meta_path = candidate / "meta.yaml"
            if not meta_path.exists():
                continue
            meta_text = meta_path.read_text(encoding="utf-8", errors="ignore")
            if f"name: {experiment_name}" in meta_text:
                experiment_dir = candidate
                break

        if experiment_dir is None:
            raise FileNotFoundError(f"Qlib experiment `{experiment_name}` was not found in {mlruns_dir}")

        latest_run_dir: Path | None = None
        latest_start_time = -1
        for candidate in experiment_dir.iterdir():
            meta_path = candidate / "meta.yaml"
            if not meta_path.exists():
                continue
            start_time = self._read_mlflow_start_time(meta_path)
            if start_time >= latest_start_time:
                latest_start_time = start_time
                latest_run_dir = candidate

        if latest_run_dir is None:
            raise FileNotFoundError(f"No Qlib runs were found under experiment `{experiment_name}`")

        return latest_run_dir / "artifacts"

    def _read_mlflow_start_time(self, meta_path: Path) -> int:
        for line in meta_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("start_time:"):
                _, _, raw_value = line.partition(":")
                raw_value = raw_value.strip()
                if raw_value and raw_value != "null":
                    try:
                        return int(raw_value)
                    except ValueError:
                        return -1
        return -1
