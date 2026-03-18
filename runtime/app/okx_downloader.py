from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from app.crypto_execution import DEFAULT_MAKER_FEE_RATE, DEFAULT_SLIPPAGE_BPS, DEFAULT_TAKER_FEE_RATE


OKX_HISTORY_CANDLES_URL = "https://www.okx.com/api/v5/market/history-candles"
OKX_FUNDING_RATE_HISTORY_URL = "https://www.okx.com/api/v5/public/funding-rate-history"


@dataclass(frozen=True, slots=True)
class OKXDownloadResult:
    output_path: Path
    row_count: int
    start_time: str
    end_time: str
    instrument: str
    bar: str


class OKXDownloader:
    def download_candles(
        self,
        output_path: Path,
        inst_id: str = "BTC-USDT-SWAP",
        bar: str = "1H",
        start: str | None = None,
        end: str | None = None,
        limit: int = 100,
        include_funding: bool = True,
        taker_fee_rate: float = DEFAULT_TAKER_FEE_RATE,
        maker_fee_rate: float = DEFAULT_MAKER_FEE_RATE,
        slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    ) -> OKXDownloadResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        start_ms = _to_millis(start) if start else None
        end_ms = _to_millis(end) if end else None
        raw_rows = self._fetch_history(inst_id=inst_id, bar=bar, start_ms=start_ms, end_ms=end_ms, limit=limit)
        frame = self._normalize_rows(raw_rows, inst_id=inst_id)
        if include_funding and "-SWAP" in inst_id.upper():
            funding_frame = self._fetch_funding_frame(inst_id=inst_id, start_ms=start_ms, end_ms=end_ms)
            if not funding_frame.empty:
                frame = frame.merge(funding_frame, on=["datetime", "instrument"], how="left")
        if "funding_rate" not in frame.columns:
            frame["funding_rate"] = 0.0
        frame["taker_fee_rate"] = float(taker_fee_rate)
        frame["maker_fee_rate"] = float(maker_fee_rate)
        frame["slippage_bps"] = float(slippage_bps)
        if start_ms is not None:
            frame = frame.loc[frame["datetime"] >= pd.to_datetime(start_ms, unit="ms", utc=True).tz_convert(None)]
        if end_ms is not None:
            frame = frame.loc[frame["datetime"] <= pd.to_datetime(end_ms, unit="ms", utc=True).tz_convert(None)]
        frame.to_csv(output_path, index=False, encoding="utf-8")
        if frame.empty:
            return OKXDownloadResult(
                output_path=output_path,
                row_count=0,
                start_time="",
                end_time="",
                instrument=inst_id,
                bar=bar,
            )
        return OKXDownloadResult(
            output_path=output_path,
            row_count=int(len(frame)),
            start_time=str(frame["datetime"].min()),
            end_time=str(frame["datetime"].max()),
            instrument=inst_id,
            bar=bar,
        )

    def _fetch_history(
        self,
        inst_id: str,
        bar: str,
        start_ms: int | None,
        end_ms: int | None,
        limit: int,
    ) -> list[list[str]]:
        after: int | None = None
        rows: list[list[str]] = []
        while True:
            params = {
                "instId": inst_id,
                "bar": bar,
                "limit": str(min(max(limit, 1), 100)),
            }
            if after is not None:
                params["after"] = str(after)
            elif end_ms is not None:
                params["before"] = str(end_ms)

            payload = self._request_json(params)
            batch = payload.get("data", [])
            if not batch:
                break

            rows.extend(batch)
            oldest_ts = min(int(item[0]) for item in batch)
            if start_ms is not None and oldest_ts <= start_ms:
                break
            if len(batch) < int(params["limit"]):
                break
            after = oldest_ts
        return rows

    def _request_json(self, params: dict[str, str]) -> dict[str, Any]:
        return self._request_json_from_url(OKX_HISTORY_CANDLES_URL, params)

    def _request_json_from_url(self, url: str, params: dict[str, str]) -> dict[str, Any]:
        request = Request(
            f"{url}?{urlencode(params)}",
            headers={
                "User-Agent": "quant-research-toolkit/1.0",
                "Accept": "application/json",
            },
        )
        with urlopen(request, timeout=30) as response:  # noqa: S310 - official public market data endpoint
            payload = json.loads(response.read().decode("utf-8"))
        if payload.get("code") not in {"0", 0, None}:
            raise RuntimeError(f"OKX API error: {payload.get('code')} {payload.get('msg', '')}".strip())
        return payload

    def _fetch_funding_frame(self, inst_id: str, start_ms: int | None, end_ms: int | None) -> pd.DataFrame:
        before: int | None = end_ms
        rows: list[dict[str, Any]] = []
        while True:
            params = {"instId": inst_id, "limit": "100"}
            if before is not None:
                params["before"] = str(before)
            payload = self._request_json_from_url(OKX_FUNDING_RATE_HISTORY_URL, params)
            batch = payload.get("data", [])
            if not batch:
                break
            rows.extend(batch)
            oldest_ts = min(int(item["fundingTime"]) for item in batch if item.get("fundingTime"))
            if start_ms is not None and oldest_ts <= start_ms:
                break
            if len(batch) < 100:
                break
            before = oldest_ts

        if not rows:
            return pd.DataFrame(columns=["datetime", "instrument", "funding_rate"])

        frame = pd.DataFrame(rows)
        frame["datetime"] = pd.to_datetime(pd.to_numeric(frame["fundingTime"]), unit="ms", utc=True).dt.tz_convert(None)
        frame["instrument"] = inst_id
        frame["funding_rate"] = pd.to_numeric(frame["fundingRate"], errors="coerce").fillna(0.0)
        if start_ms is not None:
            frame = frame.loc[frame["datetime"] >= pd.to_datetime(start_ms, unit="ms", utc=True).tz_convert(None)]
        if end_ms is not None:
            frame = frame.loc[frame["datetime"] <= pd.to_datetime(end_ms, unit="ms", utc=True).tz_convert(None)]
        return frame[["datetime", "instrument", "funding_rate"]].drop_duplicates(
            subset=["datetime", "instrument"], keep="last"
        )

    def _normalize_rows(self, rows: list[list[str]], inst_id: str) -> pd.DataFrame:
        columns = [
            "ts",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "volume_ccy",
            "volume_quote",
            "confirm",
        ]
        frame = pd.DataFrame(rows, columns=columns[: len(rows[0])] if rows else columns)
        if frame.empty:
            return pd.DataFrame(columns=["datetime", "instrument", "open", "high", "low", "close", "volume"])

        frame["datetime"] = pd.to_datetime(pd.to_numeric(frame["ts"]), unit="ms", utc=True).dt.tz_convert(None)
        frame["instrument"] = inst_id
        for column in ("open", "high", "low", "close", "volume"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if "confirm" in frame.columns:
            frame = frame.loc[frame["confirm"].astype(str) == "1"]
        frame = frame.sort_values("datetime").drop_duplicates(subset=["datetime", "instrument"], keep="last")
        return frame[["datetime", "instrument", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _to_millis(value: str) -> int:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(UTC)
    else:
        timestamp = timestamp.tz_convert(UTC)
    return int(timestamp.timestamp() * 1000)
