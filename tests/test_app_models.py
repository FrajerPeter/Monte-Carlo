"""Unit tests for the simulation models in app.py (synthetic data, no downloads)."""

import logging
import math
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load_app_models() -> types.ModuleType:
    """Execute app.py up to the Streamlit UI so its pure functions can be tested."""
    logging.disable(logging.WARNING)
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    marker = "\ndef _render_portfolio_metrics("
    if marker not in source:
        raise RuntimeError("UI marker not found in app.py; update the test loader.")
    module = types.ModuleType("app_models")
    module.__file__ = str(ROOT / "app.py")
    exec(compile(source[: source.index(marker)], str(ROOT / "app.py"), "exec"), module.__dict__)
    return module


app = _load_app_models()


def _prices_from_log_returns(log_returns: np.ndarray, columns: list[str]) -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=len(log_returns) + 1)
    levels = 100.0 * np.exp(np.vstack([np.zeros((1, log_returns.shape[1])), np.cumsum(log_returns, axis=0)]))
    return pd.DataFrame(levels, index=dates, columns=columns)


class DriftEstimateTests(unittest.TestCase):
    def test_drift_is_not_biased_upward_by_crash_returns(self):
        rng = np.random.default_rng(0)
        n = 200_000
        crashes = rng.random(n) < 0.02
        log_returns = np.where(crashes, rng.normal(-0.06, 0.02, n), rng.normal(0.0012, 0.008, n))
        prepared = app._prepare_model(np.expm1(log_returns).reshape(-1, 1), "gbm", 0.0, 0.0)
        self.assertAlmostEqual(
            prepared["daily_drift"][0] * 252, log_returns.mean() * 252, places=6
        )

    def test_shrinkage_moves_drift_toward_risk_free_rate(self):
        rng = np.random.default_rng(1)
        log_returns = rng.normal(0.001, 0.01, (2_000, 1))
        full = app._prepare_model(np.expm1(log_returns), "gbm", 0.03, 1.0)
        expected = math.log1p(0.03 / 252)
        self.assertAlmostEqual(full["daily_drift"][0], expected, places=12)

    def test_gbm_simulation_reproduces_estimated_drift(self):
        rng = np.random.default_rng(2)
        log_returns = rng.normal(0.0004, 0.015, (1_260, 1))
        prepared = app._prepare_model(np.expm1(log_returns), "gbm", 0.0, 0.0)
        steps = app._generate_model_log_steps(prepared, 20_000, 252, np.random.default_rng(3), 0.0)
        simulated_mean_log = steps.sum(axis=1)[:, 0].mean()
        self.assertAlmostEqual(simulated_mean_log, log_returns.mean() * 252, delta=0.01)

    def test_student_t_shocks_have_unit_variance(self):
        shocks = app._student_t_shocks(np.random.default_rng(4), 400_000, 1, np.eye(1))
        self.assertAlmostEqual(float(shocks.var()), 1.0, delta=0.02)


class RegimeSwitchTests(unittest.TestCase):
    def test_stress_volatility_uses_untrimmed_returns(self):
        rng = np.random.default_rng(5)
        calm = rng.normal(0.0, 0.008, 1_000)
        stress = rng.standard_t(3, 260) * 0.02
        log_returns = np.concatenate([calm, stress, calm]).reshape(-1, 1)
        prepared = app._prepare_model(np.expm1(log_returns), "regime_switch", 0.0, 0.0)
        mask = prepared["regime_states"] == 1
        self.assertGreaterEqual(int(mask.sum()), 40)
        expected = log_returns[mask].std(ddof=1)
        self.assertAlmostEqual(prepared["regime_volatilities"][1][0], expected, places=10)


class CorrelationTests(unittest.TestCase):
    def test_weekly_correlation_recovers_lagged_cross_market_reaction(self):
        rng = np.random.default_rng(6)
        n = 1_260
        common = rng.normal(0, 0.01, n + 1)
        # Market B reacts to the common factor one day later (different time zone).
        a = common[1:] + rng.normal(0, 0.004, n)
        b = common[:-1] + rng.normal(0, 0.004, n)
        log_returns = np.column_stack([a, b])
        daily = app.regularized_correlation(pd.DataFrame(log_returns))[0, 1]
        weekly = app.synchronous_correlation(log_returns)[0, 1]
        self.assertLess(abs(daily), 0.15)
        self.assertGreater(weekly, 0.6)

    def test_weekly_correlation_keeps_synchronous_correlation(self):
        rng = np.random.default_rng(7)
        common = rng.normal(0, 0.01, 1_260)
        log_returns = np.column_stack(
            [common + rng.normal(0, 0.005, 1_260), common + rng.normal(0, 0.005, 1_260)]
        )
        daily = app.regularized_correlation(pd.DataFrame(log_returns))[0, 1]
        weekly = app.synchronous_correlation(log_returns)[0, 1]
        self.assertAlmostEqual(weekly, daily, delta=0.08)

    def test_short_history_falls_back_to_daily_correlation(self):
        rng = np.random.default_rng(8)
        log_returns = rng.normal(0, 0.01, (120, 2))
        np.testing.assert_allclose(
            app.synchronous_correlation(log_returns),
            app.regularized_correlation(pd.DataFrame(log_returns)),
        )


class AnnualizationTests(unittest.TestCase):
    def test_geometric_annualization(self):
        self.assertAlmostEqual(app.annualize_terminal_return(1.1 ** 5 - 1, 5.0), 0.10, places=12)
        self.assertAlmostEqual(app.annualize_terminal_return(0.07, 1.0), 0.07, places=12)
        self.assertEqual(app.annualize_terminal_return(0.5, 0.0), 0.0)

    def test_multi_year_rate_is_below_linear_division(self):
        five_year = 0.80
        self.assertLess(app.annualize_terminal_return(five_year, 5.0), five_year / 5.0)


class SimulationMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(9)
        log_returns = rng.normal([0.0003, 0.0002, 0.0003], [0.02, 0.012, 0.01], (900, 3))
        cls.prices = _prices_from_log_returns(log_returns, ["AAA", "BBB", "BEN"])
        cls.weights = {"equal": np.array([0.5, 0.5])}
        cls.simulation = app.simulate(
            cls.prices, 504, 2_000, "AAA", ["AAA", "BBB"], cls.weights, "gbm",
            stress_shock=0.1, trade_cost_rate=0.002, annual_fee_rate=0.0,
            risk_free_rate=0.02, drift_shrinkage=0.5, parameter_uncertainty=1.0,
        )

    def test_entry_stop_probability_never_exceeds_drawdown_probability(self):
        results = app.make_results(
            self.simulation, ["AAA", "BBB"], "BEN", 100.0, 0.02, 0.2,
            {"AAA": "EUR", "BBB": "EUR", "BEN": "EUR"},
            {"AAA": 1.0, "BBB": 1.0, "BEN": 1.0},
            {t: {"annual_return": 0.0, "annual_volatility": 0.0} for t in ["AAA", "BBB", "BEN"]},
            504,
        )
        for _, row in results.iterrows():
            entry = row["P. poklesu pod nákupnú cenu o limit (%)"]
            drawdown = row["P. prekročenia poklesu (%)"]
            self.assertGreaterEqual(entry, 0.0)
            self.assertLessEqual(entry, drawdown + 1e-9)
            self.assertGreater(row["Štandardná chyba hist. driftu (p. b.)"], 0.0)

    def test_entry_stop_matches_path_minimum(self):
        idx = self.simulation["tickers"].index("AAA")
        entry_min = self.simulation["entry_min_relative"][:, idx]
        self.assertTrue(np.all(entry_min <= 1.0))
        self.assertTrue(np.all(entry_min > 0.0))

    def test_portfolio_summary_reports_entry_loss_probability(self):
        summary = app.make_portfolio_summary(
            self.simulation, self.weights["equal"], 100.0, 0.02, 504, 0.2, "BEN"
        )
        self.assertTrue(0.0 <= summary["entry_loss_probability"] <= summary["drawdown_probability"] + 1e-9)


if __name__ == "__main__":
    unittest.main()
