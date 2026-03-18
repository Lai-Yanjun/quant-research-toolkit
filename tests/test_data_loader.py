from __future__ import annotations

import shutil
import unittest
from pathlib import Path
import uuid

import pandas as pd

from app.data_loader import MarketDataLoader


class MarketDataLoaderTests(unittest.TestCase):
    def test_load_normalizes_okx_style_columns(self) -> None:
        tmp_root = Path(".runtime") / "test_tmp" / f"loader_{uuid.uuid4().hex}"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: tmp_root.exists() and shutil.rmtree(tmp_root, ignore_errors=True))
        csv_path = tmp_root / "okx_btc_1h.csv"
        frame = pd.DataFrame(
            [
                {
                    "ts": 1711929600000,
                    "instId": "BTC-USDT-SWAP",
                    "o": "70000",
                    "h": "70500",
                    "l": "69800",
                    "c": "70400",
                    "volCcyQuote": "1234567.8",
                },
                {
                    "ts": 1711933200000,
                    "instId": "BTC-USDT-SWAP",
                    "o": "70400",
                    "h": "70600",
                    "l": "70100",
                    "c": "70250",
                    "volCcyQuote": "2345678.9",
                },
            ]
        )
        frame.to_csv(csv_path, index=False, encoding="utf-8")

        market_df, dataset_id = MarketDataLoader().load(dataset=str(csv_path))

        self.assertEqual(dataset_id, "okx_btc_1h")
        self.assertEqual(list(market_df.index.names), ["datetime", "instrument"])
        self.assertEqual(list(market_df.columns), ["open", "high", "low", "close", "volume"])
        self.assertEqual(str(market_df.index.get_level_values("instrument")[0]), "BTC-USDT-SWAP")
        self.assertAlmostEqual(float(market_df.iloc[0]["volume"]), 1234567.8)


if __name__ == "__main__":
    unittest.main()
