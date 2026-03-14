from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.sample_data import generate_sample_market_data


class MarketDataLoader:
    """Load sample or local market data into the toolkit's canonical format."""

    COLUMN_ALIASES = {
        "timestamp": "datetime",
        "date": "datetime",
        "time": "datetime",
        "symbol": "instrument",
        "ticker": "instrument",
        "asset": "instrument",
    }

    REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]

    def load(
        self,
        dataset: str = "sample",
        market_data_path: Path | None = None,
        instrument: str | None = None,
    ) -> tuple[pd.DataFrame, str]:
        if market_data_path is None and dataset == "sample":
            return generate_sample_market_data(), "sample"

        if market_data_path is None:
            candidate = Path(dataset)
            if candidate.exists():
                market_data_path = candidate
            else:
                raise ValueError(f"Unsupported dataset: {dataset}")

        market_data_path = Path(market_data_path)
        if not market_data_path.exists():
            raise FileNotFoundError(f"Market data file not found: {market_data_path}")

        frame = self._read_path(market_data_path)
        normalized = self._normalize(frame, instrument=instrument)
        dataset_id = market_data_path.stem
        return normalized, dataset_id

    def _read_path(self, path: Path) -> pd.DataFrame:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in {".parquet", ".pq"}:
            return pd.read_parquet(path)
        raise ValueError(f"Unsupported market data format: {path.suffix}")

    def _normalize(self, frame: pd.DataFrame, instrument: str | None) -> pd.DataFrame:
        renamed = frame.rename(columns={col: self.COLUMN_ALIASES.get(col.lower(), col.lower()) for col in frame.columns})

        if "datetime" not in renamed.columns:
            raise ValueError("Market data must include a datetime-like column")

        if "instrument" not in renamed.columns:
            default_instrument = instrument or "BTCUSDT"
            renamed["instrument"] = default_instrument
        elif instrument is not None:
            renamed["instrument"] = instrument

        missing_columns = [col for col in self.REQUIRED_COLUMNS if col not in renamed.columns]
        if missing_columns:
            raise ValueError(f"Market data missing required columns: {', '.join(missing_columns)}")

        normalized = renamed[["datetime", "instrument", *self.REQUIRED_COLUMNS]].copy()
        normalized["datetime"] = pd.to_datetime(normalized["datetime"], utc=False)
        for column in self.REQUIRED_COLUMNS:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

        normalized = (
            normalized.dropna(subset=["datetime", "instrument", "close"])
            .sort_values(["datetime", "instrument"])
            .set_index(["datetime", "instrument"])
        )
        normalized.index.names = ["datetime", "instrument"]
        return normalized
