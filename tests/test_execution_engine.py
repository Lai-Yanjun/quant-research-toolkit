from __future__ import annotations

import unittest
from pathlib import Path

from app.contracts import FactorProposal
from app.execution import ExecutionEngine
from app.sample_data import generate_sample_market_data


class ExecutionEngineTests(unittest.TestCase):
    def test_invalid_expression_uses_explicit_fallback(self) -> None:
        market_df = generate_sample_market_data(n_assets=1, n_days=40)
        proposal = FactorProposal(
            factor_id="invalid_factor",
            hypothesis="fallback test",
            qlib_expression="Bogus($close)",
            required_features=["$close"],
            expected_direction="positive",
            rebalance_frequency="1d",
            strategy_type="dynamic_exposure_overlay",
            notes="",
        )
        engine = ExecutionEngine()

        factor_series = engine.build_factor_series(market_df, proposal)

        self.assertFalse(factor_series.empty)
        self.assertTrue(factor_series.attrs["build_diagnostics"]["fallback_used"])
        self.assertEqual(
            factor_series.attrs["build_diagnostics"]["fallback_reason"],
            "expression_evaluation_error",
        )

    def test_single_asset_run_uses_local_provider_details(self) -> None:
        market_df = generate_sample_market_data(n_assets=1, n_days=40)
        proposal = FactorProposal(
            factor_id="simple_factor",
            hypothesis="proxy execution",
            qlib_expression="Mean($close, 5)",
            required_features=["$close"],
            expected_direction="positive",
            rebalance_frequency="1d",
            strategy_type="dynamic_exposure_overlay",
            notes="",
        )
        engine = ExecutionEngine()

        result = engine.run(
            market_df=market_df,
            proposal=proposal,
            workflow_path=Path("dummy.yaml"),
            provider_uri="data/qlib",
            qlib_ready=True,
            working_directory=Path("."),
        )

        self.assertEqual(result.mode, "local")
        self.assertEqual(result.provider_details["resolved_provider"], "local")
        self.assertIn("provider_message", result.provider_details)

    def test_multi_asset_run_keeps_proxy_without_qlib(self) -> None:
        market_df = generate_sample_market_data(n_assets=3, n_days=40)
        proposal = FactorProposal(
            factor_id="cross_section_factor",
            hypothesis="proxy execution",
            qlib_expression="Mean($close, 5)",
            required_features=["$close"],
            expected_direction="positive",
            rebalance_frequency="1d",
            strategy_type="cross_sectional_long_only",
            notes="",
        )
        engine = ExecutionEngine()

        result = engine.run(
            market_df=market_df,
            proposal=proposal,
            workflow_path=Path("dummy.yaml"),
            provider_uri="data/qlib",
            qlib_ready=False,
            working_directory=Path("."),
        )

        self.assertEqual(result.mode, "proxy")
        self.assertEqual(result.provider_details["resolved_provider"], "proxy")


if __name__ == "__main__":
    unittest.main()
