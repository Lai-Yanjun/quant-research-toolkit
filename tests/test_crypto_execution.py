from __future__ import annotations

import unittest

import pandas as pd

from app.crypto_execution import compute_single_asset_net_returns


class CryptoExecutionTests(unittest.TestCase):
    def test_costs_and_funding_reduce_strategy_returns(self) -> None:
        index = pd.MultiIndex.from_tuples(
            [
                (pd.Timestamp("2024-01-01 00:00:00"), "BTC-USDT-SWAP"),
                (pd.Timestamp("2024-01-01 01:00:00"), "BTC-USDT-SWAP"),
                (pd.Timestamp("2024-01-01 02:00:00"), "BTC-USDT-SWAP"),
            ],
            names=["datetime", "instrument"],
        )
        market_df = pd.DataFrame(
            {
                "open": [100.0, 102.0, 101.0],
                "high": [103.0, 103.0, 104.0],
                "low": [99.0, 100.0, 100.0],
                "close": [102.0, 101.0, 104.0],
                "volume": [1_000.0, 1_100.0, 1_050.0],
                "funding_rate": [0.0, 0.001, 0.0],
                "taker_fee_rate": [0.001, 0.001, 0.001],
                "slippage_bps": [10.0, 10.0, 10.0],
            },
            index=index,
        )
        exposure = pd.Series(
            [0.0, 1.0, 1.0],
            index=pd.DatetimeIndex(
                [
                    pd.Timestamp("2024-01-01 00:00:00"),
                    pd.Timestamp("2024-01-01 01:00:00"),
                    pd.Timestamp("2024-01-01 02:00:00"),
                ]
            ),
        )

        result = compute_single_asset_net_returns(market_df, exposure)

        self.assertGreater(result.trading_costs.sum(), 0.0)
        self.assertGreater(result.funding_costs.sum(), 0.0)
        self.assertTrue((result.strategy_returns <= result.gross_strategy_returns + 1e-12).all())


if __name__ == "__main__":
    unittest.main()
