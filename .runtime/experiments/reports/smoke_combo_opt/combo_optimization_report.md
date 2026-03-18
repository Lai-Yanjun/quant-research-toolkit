# Combo Optimization Report: smoke_combo_opt

## Overview
- Title: 在单边趋势中通过布林带与RSI做动态仓位调节，目标是在风险更低的前提下优于简单买入持有
- Combo: `volume_divergence_hysteresis`
- Generations: `2`
- Population: `4`
- Best Fitness: -3.105801978869079

## Best Config
- `{"name": "volume_divergence_hysteresis", "description": "Baseline legacy gate with hysteresis on a divergence challenger.", "composition_mode": "legacy_gate", "anchor_factor_id": "phase1_alpha_reentry_core", "soft_gate_factor_ids": ["phase1_volume_divergence_core"], "brake_factor_id": "phase1_vol_brake_wick", "anchor_scale": 0.8424875068032547, "soft_floor": 0.5080739284374338, "brake_floor": 0.19919948804784476, "soft_power": 1.0468770512708776, "brake_power": 1.2572933588514694, "portfolio_floor": 0.009418346245998471, "portfolio_cap": 0.7649002924915582, "hysteresis_threshold": 0.1, "exposure_transform": {"rolling_window": 60, "min_periods": 20, "center_exposure": 0.5, "scale": 0.25, "z_clip": 2.0, "exposure_floor": 0.0, "exposure_cap": 1.0}, "beta_factor_id": null, "reentry_factor_id": null, "breakout_factor_id": null, "divergence_factor_id": null, "beta_bull_exposure": 0.5, "beta_bear_exposure": 0.1, "beta_fast_window": 50, "beta_slow_window": 100, "reentry_scale": 1.0, "breakout_scale": 1.0, "divergence_scale": 1.0, "brake_scale": 1.0, "reentry_trigger_threshold": 0.1, "reentry_hold_bars": 6, "ga_seed": 7}`
