# -*- coding: utf-8 -*-
"""
Alpha Reentry（超跌抄底）单因子策略 - 参数网格搜索
针对 2025-03-01 至 2025-06-30 寻找爆发力最强的参数组合
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# ============ 配置 ============
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "btc_usdt_swap_1h_okx_from_2024.csv"
START_DATE = "2025-03-01"
END_DATE = "2025-06-30"
COST_PER_TRADE = 0.0015  # 0.15% 手续费+滑点

# 参数网格
Z_LEN = [12, 20, 24, 48]
Z_ENTRY = [-1.5, -2.0, -2.5, -3.0]
Z_EXIT = [0.0, 0.5, 1.0, 1.5]
SMA_BULL = 200


def load_and_slice(df: pd.DataFrame) -> pd.DataFrame:
    """加载并切片到指定日期范围"""
    df = df.copy()
    if "datetime" not in df.columns and df.index.name == "datetime":
        df = df.reset_index()
    col = "datetime" if "datetime" in df.columns else df.columns[0]
    df[col] = pd.to_datetime(df[col])
    df = df.set_index(col).sort_index()
    mask = (df.index >= START_DATE) & (df.index <= END_DATE)
    return df.loc[mask]


def compute_zscore(close: pd.Series, n: int) -> pd.Series:
    """Z-Score = (close - SMA(n)) / std(n)"""
    sma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std().replace(0, np.nan).bfill().fillna(1e-9)
    return (close - sma) / std


def backtest_single(
    df: pd.DataFrame,
    z_len: int,
    z_entry: float,
    z_exit: float,
    cost: float = COST_PER_TRADE,
) -> dict:
    """
    单次回测逻辑:
    - 牛市: close > SMA(200)，底仓 0（激进型）
    - 当 Z-Score < z_entry 且在牛市时 → 满仓做多 (Exposure = 1.0)
    - 当 Z-Score > z_exit 时 → 平仓 (Exposure = 0.0)
    """
    close = df["close"].astype(float)
    sma200 = close.rolling(SMA_BULL, min_periods=SMA_BULL).mean()
    bull = close > sma200

    z = compute_zscore(close, z_len)
    z_valid = z.notna()

    exposure = pd.Series(0.0, index=df.index)
    prev = 0.0
    for i in range(len(df)):
        if not z_valid.iloc[i] or not bull.iloc[i]:
            exposure.iloc[i] = prev
            continue
        zi = z.iloc[i]
        if prev == 0:
            if zi < z_entry:
                exposure.iloc[i] = 1.0
            else:
                exposure.iloc[i] = 0.0
        else:
            if zi > z_exit:
                exposure.iloc[i] = 0.0
            else:
                exposure.iloc[i] = 1.0
        prev = exposure.iloc[i]

    # 收益率 = 持仓 × 价格涨跌幅
    ret = close.pct_change().shift(-1).fillna(0)  # 当前bar持有，获得下一bar收益
    strategy_ret = exposure * ret

    # 交易成本：每次开平仓变化扣除 0.15%
    trade_mask = exposure.diff().abs() > 1e-9
    strategy_ret = strategy_ret - (trade_mask.astype(float) * cost)

    # 指标
    n_trades = int(trade_mask.sum())
    nav = (1 + strategy_ret).cumprod()
    net_profit = float(nav.iloc[-1] - 1) if len(nav) > 0 else 0
    peak = nav.cummax()
    dd = nav / peak - 1
    max_dd = float(dd.min()) if len(dd) > 0 else 0
    ann_factor = 365 * 24  # 1H 数据年化
    sharpe = (
        float(strategy_ret.mean() / strategy_ret.std() * np.sqrt(ann_factor))
        if strategy_ret.std() > 1e-12
        else 0.0
    )

    return {
        "z_len": z_len,
        "z_entry": z_entry,
        "z_exit": z_exit,
        "net_profit": net_profit,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "n_trades": n_trades,
    }


def main():
    # 读取数据
    path = DATA_PATH
    if not path.exists():
        print(f"数据文件不存在: {path}")
        print("请将脚本中的 DATA_PATH 指向正确的 BTC 1H CSV 文件")
        return

    raw = pd.read_csv(path)
    # 兼容多种列名
    col_map = {c.lower(): c for c in raw.columns}
    for target in ["datetime", "open", "high", "low", "close"]:
        if target not in raw.columns and target in col_map:
            raw = raw.rename(columns={col_map[target]: target})

    df = load_and_slice(raw)
    if df.empty:
        print(f"警告: 日期范围 {START_DATE} ~ {END_DATE} 内无数据，请确认数据是否包含 2025 年")
        return

    print(f"数据区间: {df.index.min()} ~ {df.index.max()}, 共 {len(df)} 根 K 线\n")

    # 网格搜索
    results = []
    for z_len, z_entry, z_exit in itertools.product(Z_LEN, Z_ENTRY, Z_EXIT):
        r = backtest_single(df, z_len, z_entry, z_exit)
        results.append(r)

    # 按净利润降序
    results = sorted(results, key=lambda x: x["net_profit"], reverse=True)
    top5 = results[:5]

    print("=" * 70)
    print("Alpha Reentry 网格搜索结果 - Top 5（按 Net Profit 降序）")
    print("=" * 70)
    for i, r in enumerate(top5, 1):
        print(
            f"\n#{i}  z_len={r['z_len']}, z_entry={r['z_entry']}, z_exit={r['z_exit']}"
        )
        print(
            f"    Net Profit: {r['net_profit']:.2%}  |  Sharpe: {r['sharpe']:.3f}  |  "
            f"MaxDD: {r['max_drawdown']:.2%}  |  交易次数: {r['n_trades']}"
        )
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
