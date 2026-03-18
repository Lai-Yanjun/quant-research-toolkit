from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


DEFAULT_TAKER_FEE_RATE = 0.0005
DEFAULT_MAKER_FEE_RATE = 0.0002
DEFAULT_SLIPPAGE_BPS = 1.0


@dataclass(frozen=True, slots=True)
class SingleAssetExecutionDetails:
    strategy_returns: pd.Series
    benchmark_returns: pd.Series
    gross_strategy_returns: pd.Series
    turnover: pd.Series
    trading_costs: pd.Series
    funding_costs: pd.Series
    diagnostics: dict[str, float | str]


def compute_single_asset_net_returns(
    market_df: pd.DataFrame,
    exposure: pd.Series,
    fee_side: str = "taker",
) -> SingleAssetExecutionDetails:
    prices = market_df["close"].unstack("instrument").sort_index().iloc[:, 0].astype(float)
    aligned_exposure = pd.to_numeric(exposure, errors="coerce").reindex(prices.index).fillna(0.0).clip(-1.0, 1.0)
    benchmark_returns = prices.pct_change().shift(-1).fillna(0.0).rename("benchmark_returns")
    gross_strategy_returns = (aligned_exposure * benchmark_returns).rename("gross_strategy_returns")

    turnover = aligned_exposure.diff().abs().fillna(aligned_exposure.abs()).rename("turnover")
    fee_rate = _load_fee_rate(market_df, prices.index, fee_side=fee_side)
    slippage_rate = _load_slippage_rate(market_df, prices.index)
    funding_rate = _load_series(market_df, "funding_rate", prices.index).fillna(0.0)

    trading_costs = (turnover * (fee_rate + slippage_rate)).rename("trading_costs")
    funding_costs = (aligned_exposure * funding_rate).rename("funding_costs")
    strategy_returns = (gross_strategy_returns - trading_costs - funding_costs).rename("strategy_returns")

    diagnostics = {
        "avg_exposure": float(aligned_exposure.mean()),
        "avg_turnover": float(turnover.mean()),
        "total_turnover": float(turnover.sum()),
        "total_trading_cost": float(trading_costs.sum()),
        "total_funding_cost": float(funding_costs.sum()),
        "fee_side": fee_side,
        "default_taker_fee_rate": DEFAULT_TAKER_FEE_RATE,
        "default_maker_fee_rate": DEFAULT_MAKER_FEE_RATE,
        "default_slippage_bps": DEFAULT_SLIPPAGE_BPS,
    }
    return SingleAssetExecutionDetails(
        strategy_returns=strategy_returns,
        benchmark_returns=benchmark_returns,
        gross_strategy_returns=gross_strategy_returns,
        turnover=turnover,
        trading_costs=trading_costs,
        funding_costs=funding_costs,
        diagnostics=diagnostics,
    )


def _load_fee_rate(market_df: pd.DataFrame, index: pd.Index, fee_side: str) -> pd.Series:
    explicit_trade_fee = _load_series(market_df, "trade_fee_rate", index)
    if explicit_trade_fee.notna().any():
        return explicit_trade_fee.ffill().bfill().fillna(DEFAULT_TAKER_FEE_RATE)

    preferred_column = "maker_fee_rate" if fee_side == "maker" else "taker_fee_rate"
    fallback_value = DEFAULT_MAKER_FEE_RATE if fee_side == "maker" else DEFAULT_TAKER_FEE_RATE
    fee_rate = _load_series(market_df, preferred_column, index)
    return fee_rate.ffill().bfill().fillna(fallback_value)


def _load_slippage_rate(market_df: pd.DataFrame, index: pd.Index) -> pd.Series:
    slippage_rate = _load_series(market_df, "slippage_rate", index)
    if slippage_rate.notna().any():
        return slippage_rate.ffill().bfill().fillna(DEFAULT_SLIPPAGE_BPS / 10000.0)

    slippage_bps = _load_series(market_df, "slippage_bps", index)
    if slippage_bps.notna().any():
        return (slippage_bps / 10000.0).ffill().bfill().fillna(DEFAULT_SLIPPAGE_BPS / 10000.0)
    return pd.Series(DEFAULT_SLIPPAGE_BPS / 10000.0, index=index, dtype=float)


def _load_series(market_df: pd.DataFrame, column: str, index: pd.Index) -> pd.Series:
    if column not in market_df.columns:
        return pd.Series(index=index, dtype=float)
    wide = market_df[column].unstack("instrument").sort_index()
    series = wide.iloc[:, 0] if wide.shape[1] else pd.Series(index=wide.index, dtype=float)
    return pd.to_numeric(series.reindex(index), errors="coerce")
