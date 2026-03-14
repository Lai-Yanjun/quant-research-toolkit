from __future__ import annotations

import math

import numpy as np
import pandas as pd


def generate_sample_market_data(
    n_assets: int = 6,
    n_days: int = 180,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    instruments = [f"ASSET{i:02d}" for i in range(1, n_assets + 1)]

    rows: list[dict] = []
    for asset_idx, instrument in enumerate(instruments):
        drift = 0.0006 + asset_idx * 0.00008
        seasonal = np.array(
            [0.003 * math.sin(i / 12 + asset_idx / 3) for i in range(n_days)],
            dtype=float,
        )
        shocks = rng.normal(0.0, 0.012, size=n_days)
        returns = drift + seasonal + shocks
        close = 100 * np.cumprod(1 + returns)
        open_ = close * (1 + rng.normal(0, 0.003, size=n_days))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.005, 0.003, size=n_days)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.005, 0.003, size=n_days)))
        volume = 1_000_000 * (1 + rng.normal(0, 0.2, size=n_days)).clip(min=0.1)

        for idx, dt in enumerate(dates):
            rows.append(
                {
                    "datetime": dt,
                    "instrument": instrument,
                    "open": float(open_[idx]),
                    "high": float(high[idx]),
                    "low": float(low[idx]),
                    "close": float(close[idx]),
                    "volume": float(volume[idx]),
                }
            )

    df = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    return df
