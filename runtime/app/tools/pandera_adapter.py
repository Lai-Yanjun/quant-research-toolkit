from __future__ import annotations

import json
from importlib.util import find_spec
from pathlib import Path

import pandas as pd

from app.artifact_store import ArtifactStore
from app.contracts import DataValidationResult, FailedCheck, TaskResult

try:
    import pandera.pandas as pa
except Exception:  # pragma: no cover
    pa = None


class PanderaAdapter:
    schema_version = "market_data_v2"

    def __init__(self, artifact_store: ArtifactStore) -> None:
        self.artifact_store = artifact_store

    def validate_market_data(self, df: pd.DataFrame, run_id: str, dataset_id: str) -> TaskResult:
        result = self._validate_dataframe(df, dataset_id)
        task_dir = self.artifact_store.task_dir(run_id, "validate_market_data")
        output_path = task_dir / "validation_result.json"
        output_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            task_type="validate_market_data",
            run_id=run_id,
            status="completed" if result.status == "passed" else "failed",
            summary=f"Market data validation status: {result.status}",
            artifact_paths=[str(output_path)],
            payload=result.model_dump(),
        )

    def qlib_runtime_available(self, provider_uri: str) -> bool:
        return bool(find_spec("qlib")) and Path(provider_uri).exists()

    def _validate_dataframe(self, df: pd.DataFrame, dataset_id: str) -> DataValidationResult:
        failed_checks: list[FailedCheck] = []
        expected_columns = {"open", "high", "low", "close", "volume"}
        missing_columns = sorted(expected_columns - set(df.columns))
        if missing_columns:
            failed_checks.append(
                FailedCheck(code="PD_MISSING_COLUMN", message=f"missing columns: {', '.join(missing_columns)}")
            )

        numeric_columns = expected_columns & set(df.columns)
        for col in sorted(numeric_columns):
            if not pd.api.types.is_numeric_dtype(df[col]):
                failed_checks.append(
                    FailedCheck(code="PD_INVALID_DTYPE", message=f"{col} column must be numeric")
                )
        for col in sorted({"funding_rate", "trade_fee_rate", "taker_fee_rate", "maker_fee_rate", "slippage_bps", "slippage_rate"} & set(df.columns)):
            if not pd.api.types.is_numeric_dtype(df[col]):
                failed_checks.append(
                    FailedCheck(code="PD_INVALID_DTYPE", message=f"{col} column must be numeric")
                )

        if not isinstance(df.index, pd.MultiIndex):
            failed_checks.append(
                FailedCheck(
                    code="PD_INVALID_DTYPE",
                    message="dataframe index must be a MultiIndex of (datetime, instrument)",
                )
            )
        else:
            if list(df.index.names) != ["datetime", "instrument"]:
                failed_checks.append(
                    FailedCheck(
                        code="PD_INVALID_DTYPE",
                        message="multi-index names must be ['datetime', 'instrument']",
                    )
                )
            if not df.index.is_monotonic_increasing:
                failed_checks.append(FailedCheck(code="PD_UNSORTED_DATETIME", message="multi-index is not sorted"))
            if not df.index.is_unique:
                failed_checks.append(FailedCheck(code="PD_DUPLICATE_INDEX", message="multi-index contains duplicates"))

        if "close" in df.columns:
            null_ratio = float(df["close"].isna().mean())
            if null_ratio > 0.05:
                failed_checks.append(
                    FailedCheck(code="PD_EXCESSIVE_NULL_RATIO", message=f"close null ratio too high: {null_ratio:.2%}")
                )

        if pa is not None:
            try:
                schema = pa.DataFrameSchema(
                    columns={
                        "open": pa.Column(float, nullable=False, coerce=True),
                        "high": pa.Column(float, nullable=False, coerce=True),
                        "low": pa.Column(float, nullable=False, coerce=True),
                        "close": pa.Column(float, nullable=False, coerce=True),
                        "volume": pa.Column(float, nullable=False, coerce=True),
                    },
                    coerce=True,
                    strict=False,
                )
                schema.validate(df.reset_index(drop=False))
            except Exception as exc:  # pragma: no cover
                failed_checks.append(FailedCheck(code="PD_INVALID_DTYPE", message=f"pandera validation failed: {exc}"))

        return DataValidationResult(
            dataset_id=dataset_id,
            schema_version=self.schema_version,
            status="failed" if failed_checks else "passed",
            failed_checks=failed_checks,
            repair_hint=(
                "drop invalid rows or normalize indexes before continuing"
                if failed_checks
                else "data checks passed"
            ),
        )
