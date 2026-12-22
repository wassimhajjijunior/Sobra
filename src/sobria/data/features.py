"""Forecasting datasets for the day-ahead task.

Task: at day D-1 12:00 local time, forecast the 48 half-hourly loads of day D.
Information set (identical for every model):
  * load observed up to day D-1, slot 23 (11:00-11:30 local), the last value published before noon;
  * 2 m temperature: past values and day D (observed ERA5 used as a perfect forecast, see docs);
  * calendar of day D (holidays, bridges, Christmas period).

Two views of the same information:
  * tabular: one row per (day, slot) for Ridge / trees / boosting / MLP;
  * sequence: one sample per day (past 7 days of load + temperature, day-D temperature) for
    sequence models.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sobria.data.calendar import holiday_flags
from sobria.paths import DATA_PROCESSED

log = logging.getLogger(__name__)

SLOTS = 48
CUTOFF_SLOT = 23  # last observed slot on D-1 (11:00-11:30)
HISTORY_DAYS = 7
MIN_LAG_DAYS = 14  # first usable target day index
TEMP_EWM_HALFLIFE_SLOTS = 48  # ~1 day of thermal inertia

SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2012-01-01", "2021-12-31"),
    "val": ("2022-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2024-12-31"),
    "holdout": ("2025-01-01", "2026-12-31"),  # untouched until the lifecycle experiment
}


@dataclass(frozen=True)
class DayMatrices:
    days: pd.DatetimeIndex  # one entry per local day
    load: np.ndarray  # (n_days, 48) MW
    temp: np.ndarray  # (n_days, 48) degC
    temp_ewm: np.ndarray  # (n_days, 48) degC, exponentially smoothed
    rte_j1: np.ndarray  # (n_days, 48) MW, RTE official day-ahead forecast
    co2: np.ndarray  # (n_days, 48) gCO2/kWh of the French grid
    calendar: pd.DataFrame  # per-day flags


def day_matrices(clean: pd.DataFrame) -> DayMatrices:
    n_days = len(clean) // SLOTS
    days = pd.DatetimeIndex(clean.index[::SLOTS])

    def mat(col: pd.Series) -> np.ndarray:
        return col.to_numpy(dtype="float64").reshape(n_days, SLOTS)

    temp_ewm = clean["temp_c"].ewm(halflife=TEMP_EWM_HALFLIFE_SLOTS).mean()
    return DayMatrices(
        days=days,
        load=mat(clean["load_mw"]),
        temp=mat(clean["temp_c"]),
        temp_ewm=mat(temp_ewm),
        rte_j1=mat(clean["rte_j1_mw"]),
        co2=mat(clean["co2_g_per_kwh"]),
        calendar=holiday_flags(days),
    )


def _rep(per_day: np.ndarray) -> np.ndarray:
    """(n,) per-day value -> (n, 48) repeated across slots."""
    return np.repeat(per_day[:, None], SLOTS, axis=1)


def tabular(m: DayMatrices) -> pd.DataFrame:
    """One row per (target day, slot). Targets: `y`. Baselines: `naive_d7`, `rte_j1`."""
    d = np.arange(MIN_LAG_DAYS, len(m.days))
    slot = np.tile(np.arange(SLOTS), (len(d), 1))
    days = m.days[d]
    cal = m.calendar.iloc[d]
    cal_lag2 = m.calendar.iloc[d - 2]
    cal_lag7 = m.calendar.iloc[d - 7]
    doy = 2 * np.pi * days.day_of_year.to_numpy() / 365.25
    t_mean = m.temp[d].mean(axis=1)
    morning = slice(0, CUTOFF_SLOT + 1)
    known = slot <= CUTOFF_SLOT
    # Same slot yesterday is only published for morning slots; afternoon slots get D-2 shifted by
    # the observed morning level change (uses known information only).
    level_shift = m.load[d - 1, morning].mean(axis=1) - m.load[d - 2, morning].mean(axis=1)
    load_lag1 = np.where(known, m.load[d - 1], m.load[d - 2] + level_shift[:, None])
    cal_lag1 = m.calendar.iloc[d - 1]
    flat = m.load.reshape(-1)
    end = (d - 1) * SLOTS + CUTOFF_SLOT + 1
    window = flat[end[:, None] - HISTORY_DAYS * SLOTS + np.arange(HISTORY_DAYS * SLOTS)[None, :]]

    cols: dict[str, np.ndarray] = {
        "slot": slot,
        "slot_sin": np.sin(2 * np.pi * slot / SLOTS),
        "slot_cos": np.cos(2 * np.pi * slot / SLOTS),
        "dow": _rep(days.day_of_week.to_numpy()),
        "doy_sin": _rep(np.sin(doy)),
        "doy_cos": _rep(np.cos(doy)),
        "is_holiday": _rep(cal["is_holiday"].to_numpy()),
        "is_bridge": _rep(cal["is_bridge"].to_numpy()),
        "is_christmas_period": _rep(cal["is_christmas_period"].to_numpy()),
        "holiday_lag2": _rep(cal_lag2["is_holiday"].to_numpy()),
        "holiday_lag7": _rep(cal_lag7["is_holiday"].to_numpy()),
        "temp": m.temp[d],
        "temp_ewm": m.temp_ewm[d],
        "temp_mean_d": _rep(t_mean),
        "temp_min_d": _rep(m.temp[d].min(axis=1)),
        "temp_max_d": _rep(m.temp[d].max(axis=1)),
        "hdd_d": _rep(np.maximum(0.0, 15.0 - t_mean)),
        "cdd_d": _rep(np.maximum(0.0, t_mean - 20.0)),
        "temp_lag2": m.temp[d - 2],
        "temp_lag7": m.temp[d - 7],
        "holiday_lag1": _rep(cal_lag1["is_holiday"].to_numpy()),
        "load_lag1": load_lag1,
        "lag1_is_known": known.astype("int16"),
        "load_lag2": m.load[d - 2],
        "load_lag7": m.load[d - 7],
        "load_lag14": m.load[d - 14],
        "load_last_known": _rep(m.load[d - 1, CUTOFF_SLOT]),
        "load_d1_morning_mean": _rep(m.load[d - 1, morning].mean(axis=1)),
        "load_d2_mean": _rep(m.load[d - 2].mean(axis=1)),
        "load_level_7d": _rep(window.mean(axis=1)),
        "y": m.load[d],
        "naive_d7": m.load[d - 7],
        "rte_j1": m.rte_j1[d],
        "co2_g_per_kwh": m.co2[d],
    }
    frame = pd.DataFrame({k: v.reshape(-1) for k, v in cols.items()})
    frame.insert(0, "day", np.repeat(days.to_numpy(), SLOTS))
    int_cols = ["slot", "dow", "is_holiday", "is_bridge", "is_christmas_period",
                "holiday_lag1", "holiday_lag2", "holiday_lag7", "lag1_is_known"]
    frame[int_cols] = frame[int_cols].astype("int16")
    return frame


FEATURES: list[str] = [
    "slot", "slot_sin", "slot_cos", "dow", "doy_sin", "doy_cos", "is_holiday", "is_bridge",
    "is_christmas_period", "holiday_lag1", "holiday_lag2", "holiday_lag7", "temp", "temp_ewm",
    "temp_mean_d", "temp_min_d", "temp_max_d", "hdd_d", "cdd_d", "temp_lag2", "temp_lag7",
    "load_lag1", "lag1_is_known", "load_lag2", "load_lag7", "load_lag14", "load_last_known",
    "load_d1_morning_mean", "load_d2_mean", "load_level_7d",
]
LOAD_FEATURES: list[str] = [f for f in FEATURES if f.startswith("load_")]
LEVEL = "load_level_7d"


def sequences(m: DayMatrices) -> dict[str, np.ndarray]:
    """One sample per target day.

    past_load / past_temp: (n, 336) from D-7 slot 24 to D-1 slot 23 (inclusive).
    future_temp: (n, 48) temperature of day D.  calendar: (n, 13) day-D features.  y: (n, 48).
    """
    d = np.arange(MIN_LAG_DAYS, len(m.days))
    flat_load = m.load.reshape(-1)
    flat_temp = m.temp.reshape(-1)
    end = (d - 1) * SLOTS + CUTOFF_SLOT + 1  # exclusive end in the flat array
    window = HISTORY_DAYS * SLOTS
    idx = end[:, None] - window + np.arange(window)[None, :]
    days = m.days[d]
    cal = m.calendar.iloc[d]
    doy = 2 * np.pi * days.day_of_year.to_numpy() / 365.25
    dow_onehot = np.eye(7)[days.day_of_week.to_numpy()]
    calendar = np.column_stack([
        dow_onehot, np.sin(doy), np.cos(doy), cal["is_holiday"].to_numpy(),
        cal["is_bridge"].to_numpy(), cal["is_christmas_period"].to_numpy(),
        m.calendar["is_holiday"].to_numpy()[d - 1],
    ]).astype("float32")
    return {
        "day": days.to_numpy().astype("datetime64[D]"),
        "past_load": flat_load[idx].astype("float32"),
        "past_temp": flat_temp[idx].astype("float32"),
        "future_temp": m.temp[d].astype("float32"),
        "calendar": calendar,
        "y": m.load[d].astype("float32"),
    }


def split_mask(days: pd.Series | np.ndarray, split: str) -> np.ndarray:
    start, end = SPLITS[split]
    values = pd.to_datetime(np.asarray(days))
    return np.asarray((values >= pd.Timestamp(start)) & (values <= pd.Timestamp(end)))


def build() -> None:
    clean = pd.read_parquet(DATA_PROCESSED / "halfhourly_local.parquet")
    m = day_matrices(clean)
    tab = tabular(m)
    tab.to_parquet(DATA_PROCESSED / "tabular.parquet", index=False)
    np.savez_compressed(DATA_PROCESSED / "sequences.npz", **sequences(m))
    counts = {s: int(split_mask(tab["day"], s).sum() // SLOTS) for s in SPLITS}
    log.info("tabular: %d rows; days per split: %s", len(tab), counts)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build()
