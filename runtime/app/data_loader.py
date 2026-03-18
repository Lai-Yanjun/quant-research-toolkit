from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.sample_data import generate_sample_market_data


class MarketDataLoader:
    """Load sample or local market data into the toolkit's canonical format."""

    COLUMN_ALIASES = {
        "timestamp": "datetime",
        "ts": "datetime",
        "date": "datetime",
        "time": "datetime",
        "symbol": "instrument",
        "instid": "instrument",
        "ticker": "instrument",
        "asset": "instrument",
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
    }

    REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]
    OPTIONAL_COLUMNS = [
        "funding_rate",
        "trade_fee_rate",
        "taker_fee_rate",
        "maker_fee_rate",
        "slippage_bps",
        "slippage_rate",
    ]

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
        renamed = self._normalize_volume_columns(renamed)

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

        preserved_columns = [col for col in self.OPTIONAL_COLUMNS if col in renamed.columns]
        normalized = renamed[["datetime", "instrument", *self.REQUIRED_COLUMNS, *preserved_columns]].copy()
        normalized["datetime"] = self._parse_datetime_column(normalized["datetime"])
        for column in [*self.REQUIRED_COLUMNS, *preserved_columns]:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

        normalized = (
            normalized.dropna(subset=["datetime", "instrument", "close"])
            .sort_values(["datetime", "instrument"])
            .set_index(["datetime", "instrument"])
        )
        normalized.index.names = ["datetime", "instrument"]
        return normalized

    def _normalize_volume_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        if "volume" not in frame.columns:
            for candidate in ("volccyquote", "volccy", "vol"):
                if candidate in frame.columns:
                    frame = frame.copy()
                    frame["volume"] = frame[candidate]
                    break
        return frame

    def _parse_datetime_column(self, series: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().all():
            parsed = pd.to_datetime(numeric.astype("int64"), unit="ms", utc=True)
        else:
            parsed = pd.to_datetime(series, utc=True, errors="coerce")
        if isinstance(parsed, pd.Series):
            converted = parsed.dt.tz_convert(None)
            return converted
        return pd.Series(parsed.tz_convert(None), index=series.index)
