from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


SECONDS_PER_YEAR = 365.25 * 24 * 60 * 60


@dataclass(frozen=True, slots=True)
class AnnualizationProfile:
    periods_per_year: float
    elapsed_years: float


def normalize_datetime_index(index: pd.Index) -> pd.DatetimeIndex:
    dt_index = pd.DatetimeIndex(pd.to_datetime(index))
    if dt_index.tz is not None:
        dt_index = dt_index.tz_convert(None)
    return dt_index.sort_values()


def build_annualization_profile(index: pd.Index) -> AnnualizationProfile:
    dt_index = normalize_datetime_index(index)
    if len(dt_index) < 2:
        return AnnualizationProfile(periods_per_year=252.0, elapsed_years=1 / 252.0)

    diffs = pd.Series(dt_index).diff().dropna()
    positive_diffs = diffs[diffs > pd.Timedelta(0)]
    if positive_diffs.empty:
        return AnnualizationProfile(periods_per_year=252.0, elapsed_years=1 / 252.0)

    median_diff = positive_diffs.median()
    seconds = max(median_diff.total_seconds(), 1.0)
    periods_per_year = SECONDS_PER_YEAR / seconds

    if median_diff >= pd.Timedelta(days=1):
        weekend_ratio = _weekend_ratio(dt_index)
        if weekend_ratio < 0.05:
            periods_per_year = min(periods_per_year, 252.0)

    elapsed_seconds = max((dt_index[-1] - dt_index[0]).total_seconds(), seconds)
    elapsed_years = max(elapsed_seconds / SECONDS_PER_YEAR, 1.0 / periods_per_year)
    return AnnualizationProfile(periods_per_year=periods_per_year, elapsed_years=elapsed_years)


def compute_core_metrics(strategy_returns: pd.Series, baseline_returns: pd.Series) -> dict[str, float]:
    normalized_strategy = pd.to_numeric(strategy_returns, errors="coerce").fillna(0.0)
    normalized_baseline = pd.to_numeric(baseline_returns, errors="coerce").fillna(0.0)
    if not isinstance(normalized_strategy.index, pd.DatetimeIndex):
        normalized_strategy.index = pd.to_datetime(normalized_strategy.index)
    if not isinstance(normalized_baseline.index, pd.DatetimeIndex):
        normalized_baseline.index = pd.to_datetime(normalized_baseline.index)
    profile = build_annualization_profile(normalized_strategy.index)

    strategy_nav = (1.0 + normalized_strategy).cumprod()
    baseline_nav = (1.0 + normalized_baseline).cumprod()
    max_drawdown = float((strategy_nav / strategy_nav.cummax() - 1.0).min()) if not strategy_nav.empty else 0.0
    baseline_drawdown = (
        float((baseline_nav / baseline_nav.cummax() - 1.0).min()) if not baseline_nav.empty else 0.0
    )
    annual_return = _annual_return(strategy_nav, profile.elapsed_years)
    baseline_return = _annual_return(baseline_nav, profile.elapsed_years)
    std = float(normalized_strategy.std())
    sharpe = float((normalized_strategy.mean() / std) * np.sqrt(profile.periods_per_year)) if std > 0 else 0.0
    return {
        "annual_return": annual_return,
        "baseline_annual_return": baseline_return,
        "max_drawdown": max_drawdown,
        "baseline_max_drawdown": baseline_drawdown,
        "sharpe": sharpe,
    }


def compute_extended_metrics(returns: pd.Series) -> dict[str, float]:
    normalized = pd.to_numeric(returns, errors="coerce").fillna(0.0)
    if not isinstance(normalized.index, pd.DatetimeIndex):
        normalized.index = pd.to_datetime(normalized.index)
    profile = build_annualization_profile(normalized.index)
    nav = (1.0 + normalized).cumprod()
    max_drawdown = float((nav / nav.cummax() - 1.0).min()) if not nav.empty else 0.0
    annual_return = _annual_return(nav, profile.elapsed_years)
    std = float(normalized.std())
    downside_std = float(normalized.clip(upper=0).std())
    sharpe = float((normalized.mean() / std) * np.sqrt(profile.periods_per_year)) if std > 0 else 0.0
    sortino = float((normalized.mean() / downside_std) * np.sqrt(profile.periods_per_year)) if downside_std > 0 else 0.0
    calmar = float(annual_return / abs(max_drawdown)) if max_drawdown < 0 else 0.0
    volatility = float(std * np.sqrt(profile.periods_per_year))
    return {
        "cagr": annual_return,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_drawdown,
        "volatility": volatility,
        "periods_per_year": float(profile.periods_per_year),
        "elapsed_years": float(profile.elapsed_years),
    }


def _annual_return(nav: pd.Series, elapsed_years: float) -> float:
    if nav.empty:
        return 0.0
    final_nav = float(nav.iloc[-1])
    if final_nav <= 0:
        return -1.0
    return float(final_nav ** (1.0 / max(elapsed_years, 1e-9)) - 1.0)


def _weekend_ratio(index: pd.DatetimeIndex) -> float:
    if len(index) == 0:
        return 0.0
    weekdays = pd.Series(index.weekday, index=index)
    return float((weekdays >= 5).mean())
