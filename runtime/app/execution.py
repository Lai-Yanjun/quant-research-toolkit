from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from app.contracts import ExposureTransformConfig, FactorProposal, SignalPostprocessConfig
from app.expression_engine import ExpressionEngine


@dataclass(slots=True)
class ExecutionResult:
    mode: str
    backtest_metrics: dict[str, float | str]
    factor_series: pd.Series
    strategy_returns: pd.Series
    baseline_returns: pd.Series
    prices: pd.DataFrame
    workflow_path: Path


class ExecutionEngine:
    """Execute factors through Qlib when available, otherwise use a proxy research engine."""

    def __init__(self) -> None:
        self.expression_engine = ExpressionEngine()

    def build_factor_series(self, market_df: pd.DataFrame, proposal: FactorProposal) -> pd.Series:
        expression = proposal.qlib_expression.strip()
        if expression:
            try:
                factor = self.expression_engine.evaluate(expression, market_df)
                return self._apply_signal_postprocess(factor, proposal)
            except Exception:
                pass
        factor = self._build_legacy_proxy_factor(market_df, proposal)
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
        close = market_df["close"].unstack("instrument")
        prices = close
        factor_series = self.build_factor_series(market_df, proposal)
        strategy_returns, baseline_returns, proxy_metrics = self._build_proxy_returns_and_metrics(
            factor_series, prices, proposal
        )

        if qlib_ready:
            qlib_metrics = self._try_run_qlib(workflow_path, working_directory)
            merged_metrics = {**proxy_metrics, **qlib_metrics}
            return ExecutionResult(
                mode="qlib",
                backtest_metrics=merged_metrics,
                factor_series=factor_series,
                strategy_returns=strategy_returns,
                baseline_returns=baseline_returns,
                prices=prices,
                workflow_path=workflow_path,
            )

        return self._run_proxy_backtest(
            workflow_path=workflow_path,
            provider_uri=provider_uri,
            factor_series=factor_series,
            prices=prices,
            strategy_returns=strategy_returns,
            baseline_returns=baseline_returns,
            metrics=proxy_metrics,
        )

    def _run_proxy_backtest(
        self,
        workflow_path: Path,
        provider_uri: str,
        factor_series: pd.Series,
        prices: pd.DataFrame,
        strategy_returns: pd.Series,
        baseline_returns: pd.Series,
        metrics: dict[str, float],
    ) -> ExecutionResult:
        metrics["provider_uri"] = provider_uri
        return ExecutionResult(
            mode="proxy",
            backtest_metrics=metrics,
            factor_series=factor_series,
            strategy_returns=strategy_returns,
            baseline_returns=baseline_returns,
            prices=prices,
            workflow_path=workflow_path,
        )

    def _build_proxy_returns_and_metrics(
        self,
        factor_series: pd.Series,
        prices: pd.DataFrame,
        proposal: FactorProposal,
    ) -> tuple[pd.Series, pd.Series, dict[str, float]]:
        if prices.shape[1] == 1 or proposal.strategy_type == "dynamic_exposure_overlay":
            return self._build_single_asset_overlay_returns_and_metrics(factor_series, prices, proposal)
        factor_frame = factor_series.unstack("instrument").reindex(prices.index)
        ranks = factor_frame.rank(axis=1, pct=True)
        long_mask = (ranks >= 0.7).astype(float)
        scaled_weights = long_mask.div(long_mask.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

        future_returns = prices.pct_change().shift(-1)
        strategy_returns = (scaled_weights * future_returns).sum(axis=1).fillna(0)
        baseline_returns = future_returns.mean(axis=1).fillna(0)
        metrics = self._compute_metrics(strategy_returns, baseline_returns)
        return strategy_returns, baseline_returns, metrics

    def _build_single_asset_overlay_returns_and_metrics(
        self,
        factor_series: pd.Series,
        prices: pd.DataFrame,
        proposal: FactorProposal,
    ) -> tuple[pd.Series, pd.Series, dict[str, float]]:
        factor_frame = factor_series.unstack("instrument").reindex(prices.index)
        factor_ts = factor_frame.iloc[:, 0].astype(float)
        price_ts = prices.iloc[:, 0].astype(float)
        aligned_factor = self.align_factor_direction(factor_ts, proposal.expected_direction)
        exposure = self.factor_to_exposure(aligned_factor)
        future_returns = price_ts.pct_change().shift(-1).fillna(0.0)
        strategy_returns = (exposure * future_returns).rename("strategy_returns")
        baseline_returns = future_returns.rename("benchmark_returns")
        metrics = self.compute_metrics(strategy_returns, baseline_returns)
        metrics["avg_exposure"] = float(exposure.mean())
        return strategy_returns, baseline_returns, metrics

    def compute_metrics(
        self, strategy_returns: pd.Series, baseline_returns: pd.Series
    ) -> dict[str, float]:
        return self._compute_metrics(strategy_returns, baseline_returns)

    def _compute_metrics(
        self, strategy_returns: pd.Series, baseline_returns: pd.Series
    ) -> dict[str, float]:
        strategy_nav = (1 + strategy_returns).cumprod()
        baseline_nav = (1 + baseline_returns).cumprod()
        max_drawdown = float((strategy_nav / strategy_nav.cummax() - 1).min())
        baseline_drawdown = float((baseline_nav / baseline_nav.cummax() - 1).min())
        annual_return = float(strategy_nav.iloc[-1] ** (252 / max(len(strategy_nav), 1)) - 1)
        baseline_return = float(baseline_nav.iloc[-1] ** (252 / max(len(baseline_nav), 1)) - 1)
        std = float(strategy_returns.std())
        sharpe = float((strategy_returns.mean() / std) * np.sqrt(252)) if std > 0 else 0.0
        return {
            "annual_return": annual_return,
            "baseline_annual_return": baseline_return,
            "max_drawdown": max_drawdown,
            "baseline_max_drawdown": baseline_drawdown,
            "sharpe": sharpe,
        }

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
            return self._restack_factor_frame(cooled)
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
            factor = (close - close.rolling(20, min_periods=10).mean()) / close.rolling(
                20, min_periods=10
            ).std()
        elif "rsi" in proposal.factor_id and "combo" not in proposal.factor_id:
            delta = close.diff()
            up = delta.clip(lower=0).rolling(14, min_periods=7).mean()
            down = (-delta.clip(upper=0)).rolling(14, min_periods=7).mean().replace(0, np.nan)
            rs = up / down
            factor = 100 - (100 / (1 + rs))
        else:
            z_score = (close - close.rolling(20, min_periods=10).mean()) / close.rolling(
                20, min_periods=10
            ).std().replace(0, np.nan)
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

    def _try_run_qlib(self, workflow_path: Path, working_directory: Path) -> dict[str, float | str]:
        try:
            proc = subprocess.run(
                ["python", "-m", "qlib.cli.run", str(workflow_path)],
                cwd=str(working_directory),
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            return {
                "annual_return": 0.0,
                "baseline_annual_return": 0.0,
                "max_drawdown": 0.0,
                "baseline_max_drawdown": 0.0,
                "sharpe": 0.0,
                "qlib_return_code": float(proc.returncode),
                "qlib_mode": "executed",
            }
        except Exception as exc:
            return {
                "annual_return": 0.0,
                "baseline_annual_return": 0.0,
                "max_drawdown": 0.0,
                "baseline_max_drawdown": 0.0,
                "sharpe": 0.0,
                "qlib_mode": f"failed:{exc}",
            }
