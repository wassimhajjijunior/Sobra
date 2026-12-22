import numpy as np
import pandas as pd
import pytest

from sobria.data.calendar import french_holidays, holiday_flags
from sobria.data.features import (
    CUTOFF_SLOT,
    FEATURES,
    MIN_LAG_DAYS,
    SLOTS,
    day_matrices,
    sequences,
    split_mask,
    tabular,
)

N_DAYS = 40


def _clean(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-03-01", periods=N_DAYS * SLOTS, freq="30min")
    return pd.DataFrame(
        {
            "load_mw": rng.normal(50_000, 5_000, len(idx)),
            "rte_j1_mw": rng.normal(50_000, 5_000, len(idx)),
            "co2_g_per_kwh": rng.normal(50, 10, len(idx)),
            "temp_c": rng.normal(12, 5, len(idx)),
        },
        index=idx,
    )


def _perturb_after_cutoff(clean: pd.DataFrame, target_day: int) -> pd.DataFrame:
    """Change every load value the forecaster may NOT know when forecasting `target_day`."""
    changed = clean.copy()
    first_unknown = (target_day - 1) * SLOTS + CUTOFF_SLOT + 1
    col = changed.columns.get_loc("load_mw")
    changed.iloc[first_unknown:, col] = changed.iloc[first_unknown:, col] + 9_999.0
    temp_col = changed.columns.get_loc("temp_c")
    changed.iloc[(target_day + 1) * SLOTS :, temp_col] += 30.0  # beyond day D: unknown too
    return changed


@pytest.mark.parametrize("target_day", [MIN_LAG_DAYS, 25, N_DAYS - 1])
def test_tabular_features_do_not_leak(target_day: int) -> None:
    clean = _clean()
    base = tabular(day_matrices(clean))
    pert = tabular(day_matrices(_perturb_after_cutoff(clean, target_day)))
    day = clean.index[target_day * SLOTS].normalize()
    a = base.loc[base["day"] == day, FEATURES].to_numpy()
    b = pert.loc[pert["day"] == day, FEATURES].to_numpy()
    np.testing.assert_allclose(a, b)
    assert not np.allclose(base.loc[base["day"] == day, "y"], pert.loc[pert["day"] == day, "y"])


@pytest.mark.parametrize("target_day", [MIN_LAG_DAYS, 25, N_DAYS - 1])
def test_sequence_inputs_do_not_leak(target_day: int) -> None:
    clean = _clean()
    base = sequences(day_matrices(clean))
    pert = sequences(day_matrices(_perturb_after_cutoff(clean, target_day)))
    i = target_day - MIN_LAG_DAYS
    for key in ("past_load", "past_temp", "future_temp", "calendar"):
        np.testing.assert_allclose(base[key][i], pert[key][i], err_msg=key)


def test_sequence_window_ends_at_cutoff() -> None:
    clean = _clean()
    seq = sequences(day_matrices(clean))
    last_known = clean["load_mw"].to_numpy()[(MIN_LAG_DAYS - 1) * SLOTS + CUTOFF_SLOT]
    assert seq["past_load"][0, -1] == pytest.approx(last_known, rel=1e-6)
    assert seq["past_load"].shape[1] == 7 * SLOTS


def test_tabular_shape_and_target_alignment() -> None:
    clean = _clean()
    tab = tabular(day_matrices(clean))
    assert len(tab) == (N_DAYS - MIN_LAG_DAYS) * SLOTS
    loads = clean["load_mw"].to_numpy()
    np.testing.assert_allclose(tab["y"].to_numpy(), loads[MIN_LAG_DAYS * SLOTS :])
    expected_naive = loads[(MIN_LAG_DAYS - 7) * SLOTS : -7 * SLOTS]
    np.testing.assert_allclose(tab["naive_d7"].to_numpy(), expected_naive)


def test_splits_are_disjoint_and_ordered() -> None:
    days = pd.Series(pd.date_range("2011-12-01", "2026-12-31", freq="D"))
    masks = {s: split_mask(days, s) for s in ("train", "val", "test", "holdout")}
    total = sum(m.astype(int) for m in masks.values())
    assert total.max() == 1
    assert days[masks["train"]].max() < days[masks["val"]].min() < days[masks["test"]].min()
    assert days[masks["test"]].max() < days[masks["holdout"]].min()


def test_french_holidays_2024() -> None:
    hol = french_holidays(2024)
    assert pd.Timestamp("2024-04-01").date() in hol  # Easter Monday
    assert pd.Timestamp("2024-05-09").date() in hol  # Ascension
    assert pd.Timestamp("2024-05-20").date() in hol  # Whit Monday
    assert len(hol) == 11


def test_bridge_day_after_ascension() -> None:
    days = pd.date_range("2024-05-06", "2024-05-12", freq="D")
    flags = holiday_flags(days)
    assert flags.loc["2024-05-10", "is_bridge"] == 1  # Friday after Ascension Thursday
    assert flags["is_bridge"].sum() == 1
