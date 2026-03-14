# -*- coding: utf-8 -*-
"""
圣杯单因子策略：全仓梭哈 + 死叉强制清仓
- 1H 数据，过去一年回测
- 参数网格搜索
- 止损比例分析（消除过大亏损）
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

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "btc_usdt_swap_1h_okx_from_2024.csv"
LOOKBACK_DAYS = 365  # 过去一年
COST_PER_TRADE = 0.0005  # 0.05%

# 参数网格
MA_S_LIST = [50, 60, 70]
MA_L_LIST = [100, 120, 150]
CONF_BARS_LIST = [2, 3, 5]
Z_LEN_LIST = [20, 24, 48]
Z_ENTRY_LIST = [-1.5, -2.0, -2.5]
Z_EXIT_LIST = [0.5, 1.0, 1.5]
STOP_LOSS_PCT = [0, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15]  # 0=无止损, 5%=5%止损


def load_last_year(df: pd.DataFrame) -> pd.DataFrame:
    col = "datetime" if "datetime" in df.columns else df.columns[0]
    df = df.copy()
    df[col] = pd.to_datetime(df[col])
    df = df.set_index(col).sort_index()
    cutoff = df.index.max() - pd.Timedelta(days=LOOKBACK_DAYS)
    return df.loc[df.index >= cutoff]


def build_macro_regime(
    df_1h: pd.DataFrame,
    ma_s_len: int,
    ma_l_len: int,
    conf_bars: int,
) -> pd.Series:
    """日线宏观均线 + 确认逻辑，下发到 1H"""
    daily = df_1h["close"].resample("D").last().dropna()
    m_ma_s = daily.rolling(ma_s_len, min_periods=ma_s_len).mean()
    m_ma_l = daily.rolling(ma_l_len, min_periods=ma_l_len).mean()
    macro_bull_raw = m_ma_s > m_ma_l

    bull_conf_cnt = pd.Series(0.0, index=daily.index)
    cnt = 0
    for i in range(len(daily)):
        if macro_bull_raw.iloc[i]:
            cnt += 1
        else:
            cnt = 0
        bull_conf_cnt.iloc[i] = cnt
    bull_regime_d = bull_conf_cnt >= conf_bars
    bull_regime_1h = bull_regime_d.reindex(df_1h.index, method="ffill").fillna(False)
    return bull_regime_1h


def backtest_shengbei(
    df: pd.DataFrame,
    ma_s_len: int,
    ma_l_len: int,
    conf_bars: int,
    z_len: int,
    z_entry: float,
    z_exit: float,
    stop_loss_pct: float,
    cost: float = COST_PER_TRADE,
) -> dict:
    """
    圣杯策略逻辑:
    - 入场: bull_regime AND z_val < z_entry
    - 出场: z_val > z_exit OR not bull_regime
    - 止损: 从入场价跌幅超过 stop_loss_pct 时强制清仓
    """
    close = df["close"].astype(float)
    bull_regime = build_macro_regime(df, ma_s_len, ma_l_len, conf_bars)
    p_mean = close.rolling(z_len, min_periods=z_len).mean()
    p_std = close.rolling(z_len, min_periods=z_len).std().replace(0, np.nan).bfill().fillna(1e-9)
    z_val = (close - p_mean) / p_std

    warmup = max(ma_l_len, z_len)  # 日线 ma_l 需要 ma_l_len 天
    warmup_bars = warmup * 24  # 粗略：1 天约 24 根 1H

    exposure = pd.Series(0.0, index=df.index)
    entry_price = np.nan
    prev = 0.0

    for i in range(len(df)):
        if i < warmup_bars:
            exposure.iloc[i] = prev
            continue

        br = bull_regime.iloc[i]
        zv = z_val.iloc[i] if not np.isnan(z_val.iloc[i]) else None
        pr = close.iloc[i]

        if prev == 0:
            if br and zv is not None and zv < z_entry:
                exposure.iloc[i] = 1.0
                entry_price = pr
                prev = 1.0
            else:
                exposure.iloc[i] = 0.0
        else:
            exit_signal = False
            if zv is not None and zv > z_exit:
                exit_signal = True
            if not br:
                exit_signal = True
            if stop_loss_pct > 0 and not np.isnan(entry_price) and pr <= entry_price * (1 - stop_loss_pct):
                exit_signal = True
            if exit_signal:
                exposure.iloc[i] = 0.0
                entry_price = np.nan
                prev = 0.0
            else:
                exposure.iloc[i] = 1.0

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
        "ma_s": ma_s_len,
        "ma_l": ma_l_len,
        "conf_bars": conf_bars,
        "z_len": z_len,
        "z_entry": z_entry,
        "z_exit": z_exit,
        "stop_loss_pct": stop_loss_pct,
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

    df = load_last_year(raw)
    if df.empty or len(df) < 500:
        print(f"过去 {LOOKBACK_DAYS} 天数据不足")
        return

    print(f"数据区间: {df.index.min()} ~ {df.index.max()}, 共 {len(df)} 根 1H K 线")
    print("=" * 80)

    # 1. 先跑默认参数 + 不同止损的对比
    print("\n【止损分析】固定参数(ma_s=60, ma_l=100, conf=3, z_len=24, z_entry=-2, z_exit=1.5)")
    print("-" * 80)
    base = {"ma_s": 60, "ma_l": 100, "conf_bars": 3, "z_len": 24, "z_entry": -2.0, "z_exit": 1.5}
    stop_results = []
    for sl in STOP_LOSS_PCT:
        r = backtest_shengbei(df, base["ma_s"], base["ma_l"], base["conf_bars"],
                              base["z_len"], base["z_entry"], base["z_exit"], sl)
        stop_results.append(r)
    print(f"{'止损%':>8}  {'NetProfit':>12}  {'Sharpe':>8}  {'MaxDD':>10}  {'交易次数':>8}")
    for r in stop_results:
        sl_str = "无" if r["stop_loss_pct"] == 0 else f"{r['stop_loss_pct']:.0%}"
        print(f"{sl_str:>8}  {r['net_profit']:>11.2%}  {r['sharpe']:>8.3f}  {r['max_drawdown']:>9.2%}  {r['n_trades']:>8}")

    best_stop = max(stop_results, key=lambda x: (x["net_profit"], -abs(x["max_drawdown"])))
    print(f"\n综合表现最优止损: {best_stop['stop_loss_pct']:.0%}" if best_stop["stop_loss_pct"] > 0 else "\n综合表现最优: 无止损")

    # 2. 精简参数网格（加止损后组合太多，只扫核心参数）
    print("\n" + "=" * 80)
    print("【参数网格搜索】z_len, z_entry, z_exit + 止损=5% (减少过大亏损)")
    print("-" * 80)
    grid = list(itertools.product(
        [60], [100], [3],           # ma_s, ma_l, conf 固定
        Z_LEN_LIST,
        Z_ENTRY_LIST,
        Z_EXIT_LIST,
        [0.05],  # 5% 止损
    ))
    results = []
    for g in grid:
        r = backtest_shengbei(df, g[0], g[1], g[2], g[3], g[4], g[5], g[6])
        results.append(r)

    results = sorted(results, key=lambda x: x["net_profit"], reverse=True)
    top5 = results[:5]
    for i, r in enumerate(top5, 1):
        print(f"\n#{i}  z_len={r['z_len']}, z_entry={r['z_entry']}, z_exit={r['z_exit']}, 止损=5%")
        print(f"    Net Profit: {r['net_profit']:.2%}  |  Sharpe: {r['sharpe']:.3f}  |  MaxDD: {r['max_drawdown']:.2%}  |  交易: {r['n_trades']}")

    # 3. 无止损完整网格（取最优参数）
    print("\n" + "=" * 80)
    print("【无止损 完整参数网格 Top 5】")
    print("-" * 80)
    grid_full = list(itertools.product(
        MA_S_LIST, MA_L_LIST, CONF_BARS_LIST,
        Z_LEN_LIST, Z_ENTRY_LIST, Z_EXIT_LIST,
        [0],  # 无止损
    ))
    results_full = []
    for g in grid_full:
        if g[1] <= g[0]:
            continue
        r = backtest_shengbei(df, g[0], g[1], g[2], g[3], g[4], g[5], g[6])
        results_full.append(r)
    results_full = sorted(results_full, key=lambda x: x["net_profit"], reverse=True)[:5]
    for i, r in enumerate(results_full, 1):
        print(f"\n#{i}  ma_s={r['ma_s']}, ma_l={r['ma_l']}, conf={r['conf_bars']}, z_len={r['z_len']}, z_entry={r['z_entry']}, z_exit={r['z_exit']}")
        print(f"    Net Profit: {r['net_profit']:.2%}  |  Sharpe: {r['sharpe']:.3f}  |  MaxDD: {r['max_drawdown']:.2%}  |  交易: {r['n_trades']}")

    # 4. 无止损 vs 5% 止损 对比
    print("\n" + "=" * 80)
    print("【无止损 vs 5%止损】最优参数对比")
    best_params = results_full[0]
    r_none = backtest_shengbei(df, best_params["ma_s"], best_params["ma_l"], best_params["conf_bars"],
                               best_params["z_len"], best_params["z_entry"], best_params["z_exit"], 0)
    r_5pct = backtest_shengbei(df, best_params["ma_s"], best_params["ma_l"], best_params["conf_bars"],
                               best_params["z_len"], best_params["z_entry"], best_params["z_exit"], 0.05)
    print(f"无止损: NetProfit={r_none['net_profit']:.2%}, MaxDD={r_none['max_drawdown']:.2%}")
    print(f"5%止损: NetProfit={r_5pct['net_profit']:.2%}, MaxDD={r_5pct['max_drawdown']:.2%}")
    print("=" * 80)


if __name__ == "__main__":
    main()
