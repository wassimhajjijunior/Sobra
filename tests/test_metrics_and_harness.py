import time

import numpy as np

from sobria.measure.harness import run_for_min_duration
from sobria.metrics import diebold_mariano, scores


def test_scores_basic() -> None:
    y = np.array([[100.0, 200.0]])
    s = scores(y, y + np.array([[10.0, -10.0]]))
    assert s["mae_mw"] == 10.0
    assert s["bias_mw"] == 0.0
    assert np.isclose(s["mape_pct"], (10 / 100 + 10 / 200) / 2 * 100)


def test_dm_detects_clearly_better_model() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(50_000, 5_000, (400, 48))
    good = y + rng.normal(0, 500, y.shape)
    bad = y + rng.normal(0, 1_500, y.shape)
    r = diebold_mariano(y, bad, good)
    assert r["p_value"] < 1e-6 and r["dm_stat"] > 0


def test_dm_does_not_reject_equal_models() -> None:
    rng = np.random.default_rng(1)
    y = rng.normal(50_000, 5_000, (400, 48))
    a = y + rng.normal(0, 1_000, y.shape)
    b = y + rng.normal(0, 1_000, y.shape)
    assert diebold_mariano(y, a, b)["p_value"] > 0.01


def test_run_for_min_duration_repeats_short_calls() -> None:
    result, calls = run_for_min_duration(lambda: time.sleep(0.01) or 42, 0.1)
    assert result == 42 and calls >= 5


def test_run_for_min_duration_runs_long_call_once() -> None:
    _, calls = run_for_min_duration(lambda: time.sleep(0.05), 0.0)
    assert calls == 1
