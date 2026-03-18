from __future__ import annotations

import shutil
import unittest
from pathlib import Path

from app.artifact_store import ArtifactStore
from app.sample_data import generate_sample_market_data
from app.tools.factor_validation_adapter import FactorValidationAdapter
from app.tools.strategy_composer_runtime import StrategyComposer


class StrategyComposerRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base_dir = Path("tests/.tmp_strategy")
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_store = ArtifactStore(self.base_dir)
        self.artifact_store.ensure_layout()

    def tearDown(self) -> None:
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir)

    def test_phase1_config_is_loaded_from_json(self) -> None:
        validator = FactorValidationAdapter(
            self.artifact_store,
            config_path=Path("configs/policies/factor_validation.json"),
        )
        composer = StrategyComposer(
            self.artifact_store,
            config_path=Path("configs/strategy_modules/phase1_pool.json"),
            validator=validator,
        )

        proposals = composer.frozen_phase1_module_pool()
        combo_configs = composer.phase1_combo_configs()

        self.assertEqual(len(proposals), 3)
        self.assertEqual(len(combo_configs), 1)

    def test_compose_configured_overlay_strategy_runs(self) -> None:
        validator = FactorValidationAdapter(
            self.artifact_store,
            config_path=Path("configs/policies/factor_validation.json"),
        )
        composer = StrategyComposer(
            self.artifact_store,
            config_path=Path("configs/strategy_modules/phase1_pool.json"),
            validator=validator,
        )
        proposals = composer.frozen_phase1_module_pool()
        combo_config = composer.phase1_combo_configs()[0]
        market_df = generate_sample_market_data(n_assets=1, n_days=80)
        factor_map = composer.build_factor_series_map(market_df, proposals)
        prices = market_df["close"].unstack("instrument")

        result = composer.compose_configured_overlay_strategy(
            run_id="strategy_run",
            combo_config=combo_config,
            proposals=proposals,
            factor_series_map=factor_map,
            market_df=market_df,
            prices=prices,
            dataset_id="sample",
        )

        self.assertEqual(result.status, "completed")
        self.assertIn("strategy_returns_path", result.payload)


if __name__ == "__main__":
    unittest.main()
