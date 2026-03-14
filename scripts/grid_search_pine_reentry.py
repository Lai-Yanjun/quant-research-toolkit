# -*- coding: utf-8 -*-
"""
Pine Script「单因子 1: 纯进攻 (Alpha Reentry)」参数网格搜索
完全对照 TradingView Pine Script 逻辑：
  - 牛市: SMA(ma_short) > SMA(ma_long)
  - 买入: bull_regime AND z_score < z_thresh
  - 卖出: z_score > 0 OR not bull_regime
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ============ 配置 ============
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "btc_usdt_swap_1h_okx_from_2024.csv"
START_DATE = "2025-03-01"
END_DATE = "2025-06-30"
COST_PER_TRADE = 0.0005  # 0.05% 与 Pine commission_value 一致

# Pine Script 参数网格
MA_SHORT = [40, 50, 60]
MA_LONG = [80, 100, 120]
Z_LEN = [12, 20, 24, 48]
Z_THRESH = [-1.5, -2.0, -2.5, -3.0]
Z_EXIT = 0.0  # Pine: 反弹回均线 z_score > 0 就卖，固定


def load_and_slice(df: pd.DataFrame) -> pd.DataFrame:
    col = "datetime" if "datetime" in df.columns else df.columns[0]
    df = df.copy()
    df[col] = pd.to_datetime(df[col])
    df = df.set_index(col).sort_index()
    mask = (df.index >= START_DATE) & (df.index <= END_DATE)
    return df.loc[mask]


def backtest_pine(
    df: pd.DataFrame,
    ma_short: int,
    ma_long: int,
    z_len: int,
    z_thresh: float,
    cost: float = COST_PER_TRADE,
) -> dict:
    """
    完全对照 Pine Script 逻辑:
    - bull_regime = ta.sma(close, ma_short) > ta.sma(close, ma_long)
    - buy_signal = bull_regime and (z_score < z_thresh)
    - sell_signal = (z_score > 0) or not bull_regime
    """
    close = df["close"].astype(float)
    sma_short = close.rolling(ma_short, min_periods=ma_short).mean()
    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()
    bull_regime = sma_short > sma_long

    price_mean = close.rolling(z_len, min_periods=z_len).mean()
    price_std = close.rolling(z_len, min_periods=z_len).std().replace(0, np.nan).bfill().fillna(1e-9)
    z_score = (close - price_mean) / price_std

    buy_signal = bull_regime & (z_score < z_thresh)
    sell_signal = (z_score > Z_EXIT) | (~bull_regime)

    exposure = pd.Series(0.0, index=df.index)
    prev = 0.0
    warmup = max(ma_short, ma_long, z_len)
    for i in range(len(df)):
        if i < warmup or not (buy_signal.iloc[i] | sell_signal.iloc[i] | (prev > 0)):
            exposure.iloc[i] = prev
            if prev > 0 and sell_signal.iloc[i]:
                exposure.iloc[i] = 0.0
                prev = 0.0
            continue
        if buy_signal.iloc[i] and prev == 0:
            exposure.iloc[i] = 1.0
            prev = 1.0
        elif sell_signal.iloc[i] and prev > 0:
            exposure.iloc[i] = 0.0
            prev = 0.0
        else:
            exposure.iloc[i] = prev

    ret = close.pct_change().shift(-1).fillna(0)
    strategy_ret = exposure * ret
    trade_mask = exposure.diff().abs() > 1e-9
    strategy_ret = strategy_ret - (trade_mask.astype(float) * cost)

    n_trades = int(trade_mask.sum())
    nav = (1 + strategy_ret).cumprod()
    net_profit = float(nav.iloc[-1] - 1) if len(nav) > 0 else 0
    peak = nav.cummax()
    max_dd = float((nav / peak - 1).min()) if len(nav) > 0 else 0
    ann = 365 * 24
    sharpe = (strategy_ret.mean() / strategy_ret.std() * np.sqrt(ann)) if strategy_ret.std() > 1e-12 else 0.0

    return {
        "ma_short": ma_short,
        "ma_long": ma_long,
        "z_len": z_len,
        "z_thresh": z_thresh,
        "net_profit": net_profit,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "n_trades": n_trades,
    }


def main():
    if not DATA_PATH.exists():
        print(f"数据文件不存在: {DATA_PATH}")
        return
    raw = pd.read_csv(DATA_PATH)
    col_map = {c.lower(): c for c in raw.columns}
    for t in ["datetime", "close"]:
        if t not in raw.columns and t in col_map:
            raw = raw.rename(columns={col_map[t]: t})
    df = load_and_slice(raw)
    if df.empty:
        print(f"日期范围 {START_DATE}~{END_DATE} 无数据")
        return

    results = []
    for ma_short, ma_long, z_len, z_thresh in itertools.product(MA_SHORT, MA_LONG, Z_LEN, Z_THRESH):
        if ma_long <= ma_short:
            continue
        r = backtest_pine(df, ma_short, ma_long, z_len, z_thresh)
        results.append(r)

    results = sorted(results, key=lambda x: x["net_profit"], reverse=True)
    top5 = results[:5]
    print(f"数据: {df.index.min()} ~ {df.index.max()}, {len(df)} 根K线")
    print("=" * 72)
    print("Pine Script [单因子1: 纯进攻 Alpha Reentry] 网格搜索 Top 5")
    print("=" * 72)
    for i, r in enumerate(top5, 1):
        print(f"\n#{i}  ma_short={r['ma_short']}, ma_long={r['ma_long']}, z_len={r['z_len']}, z_thresh={r['z_thresh']}")
        print(f"    Net Profit: {r['net_profit']:.2%}  |  Sharpe: {r['sharpe']:.3f}  |  MaxDD: {r['max_drawdown']:.2%}  |  交易: {r['n_trades']}")
    print("\n" + "=" * 72)


if __name__ == "__main__":
    main()
