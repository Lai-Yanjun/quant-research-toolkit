from __future__ import annotations

import ast
import re
from collections.abc import Callable

import numpy as np
import pandas as pd


class ExpressionEngine:
    """Evaluate a constrained subset of Qlib-like expressions on OHLCV data."""

    _FIELD_PATTERN = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
    _ALLOWED_NAMES = {"FIELD", "Mean", "Std", "Ref", "Abs", "Max", "Min", "TsMax"}
    _ALLOWED_NODES = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.USub,
        ast.UAdd,
    )

    def evaluate(self, expression: str, market_df: pd.DataFrame) -> pd.Series:
        wide_frames = {
            column: market_df[column].unstack("instrument").sort_index()
            for column in market_df.columns
            if column in {"open", "high", "low", "close", "volume"}
        }
        prepared = self._FIELD_PATTERN.sub(r'FIELD("\1")', expression)
        parsed = ast.parse(prepared, mode="eval")
        self._validate_ast(parsed)
        result = eval(  # noqa: S307 - constrained by _validate_ast and safe globals
            compile(parsed, "<factor_expression>", "eval"),
            {"__builtins__": {}},
            self._env(wide_frames),
        )
        if isinstance(result, pd.Series):
            result = result.to_frame()
        if not isinstance(result, pd.DataFrame):
            raise TypeError("Expression must evaluate to a pandas DataFrame or Series")
        factor = result.stack().rename("factor").dropna()
        factor.index.names = ["datetime", "instrument"]
        return factor

    def _validate_ast(self, node: ast.AST) -> None:
        for child in ast.walk(node):
            if not isinstance(child, self._ALLOWED_NODES):
                raise ValueError(f"Unsupported syntax in expression: {child.__class__.__name__}")
            if isinstance(child, ast.Name) and child.id not in self._ALLOWED_NAMES:
                raise ValueError(f"Unsupported function in expression: {child.id}")
            if isinstance(child, ast.Call) and not isinstance(child.func, ast.Name):
                raise ValueError("Only direct function calls are supported")

    def _env(self, frames: dict[str, pd.DataFrame]) -> dict[str, Callable[..., pd.DataFrame]]:
        def field(name: str) -> pd.DataFrame:
            if name not in frames:
                raise ValueError(f"Unknown field referenced in expression: {name}")
            return frames[name]

        def mean(frame: pd.DataFrame, window: int | float) -> pd.DataFrame:
            win = max(int(window), 1)
            return frame.rolling(win, min_periods=max(1, win // 2)).mean()

        def std(frame: pd.DataFrame, window: int | float) -> pd.DataFrame:
            win = max(int(window), 1)
            return frame.rolling(win, min_periods=max(1, win // 2)).std()

        def ref(frame: pd.DataFrame, periods: int | float) -> pd.DataFrame:
            return frame.shift(int(periods))

        def abs_fn(frame: pd.DataFrame) -> pd.DataFrame:
            return frame.abs()

        def max_fn(left: pd.DataFrame, right: pd.DataFrame | float | int) -> pd.DataFrame:
            return np.maximum(left, right)

        def min_fn(left: pd.DataFrame, right: pd.DataFrame | float | int) -> pd.DataFrame:
            return np.minimum(left, right)

        def ts_max(frame: pd.DataFrame, window: int | float) -> pd.DataFrame:
            win = max(int(window), 1)
            return frame.rolling(win, min_periods=max(1, win // 2)).max()

        return {
            "FIELD": field,
            "Mean": mean,
            "Std": std,
            "Ref": ref,
            "Abs": abs_fn,
            "Max": max_fn,
            "Min": min_fn,
            "TsMax": ts_max,
        }
